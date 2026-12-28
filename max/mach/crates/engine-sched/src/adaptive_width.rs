//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! The verify-width seam: what one finished step reports, and the per-step
//! width choice over a boot-timed cost curve.

use std::collections::HashMap;

use smallvec::SmallVec;

use crate::spec_budget::{
    greedy_order_valued, order_prefix_sum, raw_survival_matrix, survival_matrix,
};

/// One finished verify step, as the acceptance model sees it.
#[derive(Clone, Debug, Default)]
pub struct StepObservation {
    /// The width the step verified.
    pub width: usize,
    /// Rows that accepted at least `position + 1` drafts, per verified
    /// position, `[width]`.
    pub accepted_per_position: Vec<usize>,
    /// Rows the step verified; rows carrying placeholder drafts do not
    /// count.
    pub num_verifications: usize,
}

/// The inputs of one width choice: rows per replica, and on a per-row
/// export the stored scores the step is about to verify with, grouped by
/// the same replica map that counts the rows. Under overlap the choice
/// runs before the preceding step retires, so it reads the previous
/// generation's stored scores while the graph allocates with the
/// preceding step's output scores; the host cannot have the newer
/// generation without serializing behind the step in flight, so the
/// one-generation lag is structural, an approximation the graph's
/// allocation does not share.
pub struct WidthStepInputs {
    /// Whether every row's width data is known (scores stored, no drafts
    /// still in flight); unknown data keeps the widest width.
    pub every_row_scored: bool,
    /// Whether a replica-mapped row holds K drafts with no read-back
    /// scores: the lost readback the unscored metric counts, never a
    /// join whose step is still in flight.
    pub lost_readback: bool,
    /// Rows each DP replica carries; one entry without data parallelism.
    pub replica_rows: SmallVec<[usize; 4]>,
    /// Each replica's rows' head-free draft scores, `[replica][row][K]`,
    /// aligned with the K proposals; `None` on a score-free export.
    pub draft_scores: Option<SmallVec<[engine_core::ready_batch::DraftScoreRows; 4]>>,
    /// The calibrator's coefficients the scores map through, `[omega,
    /// beta_0 .. beta_{K-1}]`; `None` on a score-free export, which
    /// carries no scores either.
    pub draft_score_coeffs: Option<SmallVec<[f32; 8]>>,
    /// The calibrator's prior intercept, the bit-exact mark of a
    /// never-labeled position; `None` on a score-free export.
    pub prior_beta: Option<f32>,
    /// Each replica's rows' stored draft-prefix lengths, in `draft_scores`
    /// row order; `None` on a score-free export, whose steps carry no
    /// per-row selection.
    pub stored_prefix_lens: Option<SmallVec<[SmallVec<[usize; 32]>; 4]>>,
}

/// Measured acceptance: one moving average per draft position.
pub struct EmaAcceptance {
    /// Acceptance share per draft position.
    accepted: Vec<f64>,
    /// Observations each position stays measured for; 0 extrapolates it.
    fresh_for: Vec<usize>,
    /// Unmeasured, no decay: extrapolation then favors the widest width.
    ratio: f64,
    alpha: f64,
    update_interval: usize,
    /// Steps between probes at the widest width; a probe re-measures the
    /// positions past the chosen width.
    probe_interval: usize,
    probe_countdown: usize,
}

impl EmaAcceptance {
    /// Builds the source over the `widest` draft positions.
    #[must_use]
    pub fn new(widest: usize, alpha: f64, update_interval: usize, probe_interval: usize) -> Self {
        let probe_interval = probe_interval.max(1);
        Self {
            accepted: vec![0.0; widest],
            fresh_for: vec![0; widest],
            ratio: 1.0,
            alpha,
            update_interval: update_interval.max(1),
            probe_interval,
            probe_countdown: probe_interval,
        }
    }

    /// Whether the next choice should probe the widest width: only a
    /// score-free source extrapolates its unmeasured positions, so only it
    /// needs to re-measure them.
    #[must_use]
    pub fn take_probe(&mut self) -> bool {
        self.probe_countdown -= 1;
        if self.probe_countdown == 0 {
            self.probe_countdown = self.probe_interval;
            true
        } else {
            false
        }
    }

    fn observe(&mut self, step: &StepObservation) {
        debug_assert!(
            step.num_verifications > 0,
            "an unverified step trains nothing"
        );
        debug_assert!(step.accepted_per_position.len() >= step.width);
        debug_assert!(step.width <= self.accepted.len());
        for left in &mut self.fresh_for {
            *left = left.saturating_sub(1);
        }
        let prior = self.shares();
        for (((ema, fresh), accepted_count), prior) in self
            .accepted
            .iter_mut()
            .zip(&mut self.fresh_for)
            .zip(&step.accepted_per_position)
            .zip(&prior)
            .take(step.width)
        {
            let share = count_f64(*accepted_count) / count_f64(step.num_verifications);
            *ema = self.alpha * share + (1.0 - self.alpha) * *prior;
            *fresh = self.update_interval;
        }
        // A width-0 step verifies nothing, so no draft was reached.
        let reached: usize = if step.width > 0 {
            step.accepted_per_position[..step.width - 1].iter().sum()
        } else {
            0
        };
        if reached > 0 {
            let tail: usize = step.accepted_per_position[1..step.width].iter().sum();
            let ratio = count_f64(tail) / count_f64(reached);
            self.ratio = self.alpha * ratio + (1.0 - self.alpha) * self.ratio;
        }
    }

    /// Returns `p[1..=K]`, extrapolating stale positions.
    fn shares(&self) -> Vec<f64> {
        let ratio = self.ratio.min(1.0);
        let mut shares = Vec::with_capacity(self.accepted.len());
        let mut previous = 1.0;
        for (&accepted, &fresh) in self.accepted.iter().zip(&self.fresh_for) {
            previous = if fresh > 0 {
                accepted
            } else {
                previous * ratio
            };
            shares.push(previous);
        }
        shares
    }
}

/// Converts a count to `f64` exactly for any real row count; saturates.
pub(crate) fn count_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// The knob set of [`AdaptiveVerifyWidth`]; `Default` holds the tuned
/// values.
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveVerifyWidthParams {
    /// Weight of the newest observation in each average.
    pub ema_alpha: f64,
    /// Observations between acceptance refreshes; a draft position not
    /// measured within this many observations is extrapolated.
    pub update_interval: usize,
    /// Steps between probes at the widest width.
    pub probe_interval: usize,
    /// Smallest widest-replica row count that may verify below K; smaller
    /// batches keep the widest.
    pub min_batch_size: usize,
    /// How much a narrower rung's rate must beat the wider one's, as a
    /// fraction of the wider one's rate, before the choice narrows.
    pub margin: f64,
    /// Live samples a cell's ring keeps, newest last.
    pub live_ring_len: usize,
    /// Live samples a cell needs before its median may correct the boot
    /// cost.
    pub live_min_samples: usize,
    /// How far a cell's live median must leave its boot cost, as a
    /// fraction of the boot cost, before the median replaces it.
    pub live_drift_band: f64,
}

impl Default for AdaptiveVerifyWidthParams {
    fn default() -> Self {
        Self {
            ema_alpha: 0.2,
            update_interval: 5,
            probe_interval: 50,
            min_batch_size: 1,
            margin: 0.02,
            live_ring_len: 16,
            live_min_samples: 8,
            live_drift_band: 0.15,
        }
    }
}

/// Picks the verify width with the most expected tokens per second.
///
/// Every decode step chooses `argmax_w E(w) / cost(w)` over the candidate
/// widths, where `cost(w)` is the boot-timed replay of the graph at `w` for
/// the step's rows. A per-row export computes `E(w)` from the calibrated
/// survival of the drafts it is about to verify; a score-free export from
/// the acceptance shares. Ties go to the wider width.
pub struct AdaptiveVerifyWidth {
    /// The widths this may choose, ascending and distinct.
    candidates: Vec<usize>,
    /// The score-free acceptance model; `None` on a per-row export, whose
    /// expectation reads the previous generation's stored scores under
    /// overlap (see [`WidthStepInputs`]).
    acceptance: Option<EmaAcceptance>,
    min_batch_size: usize,
    margin: f64,
    /// Boot-timed replay costs keyed per (width, rows, cache length);
    /// `None` is a graph the replay refused to time.
    costs: HashMap<(usize, usize, usize), Option<f64>>,
    /// The live cost overlay; the boot entries above stay pristine.
    live: crate::live_cost::LiveCostTable,
}

impl AdaptiveVerifyWidth {
    /// Builds a controller over `candidates`, ascending and distinct.
    #[must_use]
    pub fn new(candidates: &[usize], per_row: bool, params: AdaptiveVerifyWidthParams) -> Self {
        let widest = candidates[candidates.len() - 1];
        let acceptance = (!per_row).then(|| {
            EmaAcceptance::new(
                widest,
                params.ema_alpha,
                params.update_interval,
                params.probe_interval,
            )
        });
        Self {
            candidates: candidates.to_vec(),
            acceptance,
            min_batch_size: params.min_batch_size,
            margin: params.margin,
            costs: HashMap::new(),
            live: crate::live_cost::LiveCostTable::new(params),
        }
    }

    /// The widest candidate: the cold-start, floor and probe width.
    fn widest(&self) -> usize {
        self.candidates[self.candidates.len() - 1]
    }

    /// Loads the boot cost curve: one replay time per captured
    /// (width, rows, cache length).
    pub fn set_cost_table(&mut self, costs: &[engine_core::CapturedVerifyCost]) {
        self.costs.clear();
        for cost in costs {
            let time = engine_core::usable_step_time(cost.step_time_s);
            self.costs
                .insert((cost.width, cost.rows, cost.cache_length), time);
        }
    }

    /// Whether no boot replay timed the widest candidate: the choice then
    /// can only name it, never compare a narrower width against it.
    #[must_use]
    pub fn untimed_widest(&self) -> bool {
        let widest = self.widest();
        !self
            .costs
            .iter()
            .any(|(&(w, _, _), time)| w == widest && time.is_some())
    }

    /// The candidates below the widest that no boot replay timed: the
    /// choice can never pick them.
    #[must_use]
    pub fn untimed_narrow_widths(&self) -> Vec<usize> {
        let widest = self.widest();
        self.candidates
            .iter()
            .copied()
            .filter(|&width| {
                width < widest
                    && !self
                        .costs
                        .iter()
                        .any(|(&(w, _, _), time)| w == width && time.is_some())
            })
            .collect()
    }

    /// The covering rows for `width` at a step of `rows`: the smallest
    /// captured rows at or above `rows`.
    fn covering_rows(&self, width: usize, rows: usize) -> Option<usize> {
        self.costs
            .keys()
            .filter(|&&(w, r, _)| w == width && r >= rows)
            .map(|&(_, r, _)| r)
            .min()
    }

    /// Skip widths with no timed entry at their covering rows. If the
    /// remaining widths share no timed cache length, the step verifies K.
    fn shared_lengths(&self, rows: usize, candidates: &[usize]) -> Vec<usize> {
        let mut shared: Option<Vec<usize>> = None;
        for &width in candidates {
            // A candidate without a covering entry is not compared.
            let Some(at) = self.covering_rows(width, rows) else {
                continue;
            };
            let lengths: Vec<usize> = self
                .costs
                .iter()
                .filter(|&(&(w, r, _), time)| w == width && r == at && time.is_some())
                .map(|(&(_, _, len), _)| len)
                .collect();
            // An untimed candidate is never chosen, so its lengths must not
            // narrow the others' comparison.
            if lengths.is_empty() {
                continue;
            }
            shared = Some(match shared {
                None => lengths,
                // The intersection keeps the comparison like for like.
                Some(common) => common
                    .into_iter()
                    .filter(|len| lengths.contains(len))
                    .collect(),
            });
        }
        shared.unwrap_or_default()
    }

    /// The median replay time of `width` at `rows` over `lengths`, read
    /// through the live overlay; a width with no timed entry is not a
    /// candidate.
    fn cost_at(&self, width: usize, rows: usize, lengths: &[usize]) -> Option<f64> {
        let boot = self.boot_cost(width, rows, lengths)?;
        Some(
            boot + self
                .live
                .correction(width, rows, boot, |w, r| self.boot_cost(w, r, lengths)),
        )
    }

    /// The boot cost of `width` at `rows` over `lengths`, the overlay's
    /// transfer source of truth.
    fn boot_cost(&self, width: usize, rows: usize, lengths: &[usize]) -> Option<f64> {
        let mut times: Vec<f64> = lengths
            .iter()
            .filter_map(|&len| self.costs.get(&(width, rows, len)).copied().flatten())
            .collect();
        if times.is_empty() {
            return None;
        }
        times.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        Some(times[times.len() / 2])
    }

    /// Expected committed tokens one step at `width` produces, per the
    /// graph's own budget rule: each replica spends `live_rows * width`
    /// slots on its best prefixes. A K-long stored prefix counts as live here,
    /// so all-MAGIC proposals can make this budget exceed the graph's.
    fn expected_tokens(
        &self,
        inputs: &WidthStepInputs,
        orders: &[Vec<(f32, usize, usize)>],
        width: usize,
    ) -> f64 {
        if self.acceptance.is_some() {
            let shares = self
                .acceptance
                .as_ref()
                .map_or(vec![], EmaAcceptance::shares);
            let rows: usize = inputs.replica_rows.iter().sum();
            let mut tokens = count_f64(rows);
            for share in shares.iter().take(width) {
                tokens += count_f64(rows) * share;
            }
            return tokens;
        }
        // A row without a K-long prefix rides as the sentinel and its
        // slots become filler, so only the covered rows hold budget.
        let k = self.widest();
        let mut expected = 0.0;
        for (replica, (&replica_rows, order)) in inputs.replica_rows.iter().zip(orders).enumerate()
        {
            let live = inputs
                .stored_prefix_lens
                .as_ref()
                .map_or(replica_rows, |lens| {
                    lens[replica].iter().filter(|&&len| len >= k).count()
                });
            expected += count_f64(replica_rows) + order_prefix_sum(order, live * width);
        }
        expected
    }

    /// Each replica's greedy slot order over its stored scores, the part of
    /// the expectation no candidate width changes.
    fn greedy_orders(&self, inputs: &WidthStepInputs) -> SmallVec<[Vec<(f32, usize, usize)>; 4]> {
        let Some((scores, coeffs)) = inputs
            .draft_scores
            .as_ref()
            .zip(inputs.draft_score_coeffs.as_ref())
        else {
            return SmallVec::new();
        };
        let Some(prior_beta) = inputs.prior_beta else {
            return SmallVec::new();
        };
        let positions = coeffs.len().saturating_sub(1);
        let k = self.widest();
        inputs
            .replica_rows
            .iter()
            .enumerate()
            .map(|(replica, &replica_rows)| {
                let flat: SmallVec<[f32; 32]> = scores[replica].iter().flatten().copied().collect();
                // The graph ranks slots on the raw coefficients, so the order
                // does too; the censored lift only values the slots it picks.
                let mut raw = raw_survival_matrix(&flat, coeffs, replica_rows, positions);
                let lifted = survival_matrix(&flat, coeffs, prior_beta, replica_rows, positions);
                // A draftless slot must rank below even a real underflowed slot.
                if let Some(lens) = &inputs.stored_prefix_lens {
                    for (row, &len) in lens[replica].iter().enumerate() {
                        if len < k {
                            raw[row * positions..(row + 1) * positions].fill(-1.0);
                        }
                    }
                }
                greedy_order_valued(&raw, &lifted, replica_rows, positions)
            })
            .collect()
    }

    /// Returns the width to verify for the next decode step.
    ///
    /// Call once per step. A row count below the floor keeps the widest
    /// width, and so does a score-free source whose probe is due.
    #[must_use]
    pub fn next_step_width(&mut self, inputs: &WidthStepInputs) -> usize {
        let started = tracing::enabled!(tracing::Level::DEBUG).then(std::time::Instant::now);
        // Replay cost is priced by the captured shape, so the cost lookup
        // keeps the padded row count, not the live one.
        let rows = inputs.replica_rows.iter().copied().max().unwrap_or(0);
        let choice = self.choose_width(inputs, rows);
        if let Some(started) = started {
            let lengths = self.shared_lengths(rows, &self.candidates);
            let orders = self.greedy_orders(inputs);
            let rates = self
                .candidates
                .iter()
                .filter_map(|&width| {
                    let at = self.covering_rows(width, rows)?;
                    let cost = self.cost_at(width, at, &lengths)?;
                    Some((width, self.expected_tokens(inputs, &orders, width) / cost))
                })
                .collect::<Vec<(usize, f64)>>();
            self.log_width_choice(
                &inputs.replica_rows,
                rows,
                inputs.every_row_scored,
                choice,
                &rates,
                started,
            );
        }
        choice.0
    }

    fn log_width_choice(
        &self,
        replica_rows: &[usize],
        rows: usize,
        every_row_scored: bool,
        (chosen, reason, covered_cap): (usize, &'static str, usize),
        rates: &[(usize, f64)],
        started: std::time::Instant,
    ) {
        tracing::debug!(
            replica_rows = ?replica_rows,
            widest_replica_rows = rows,
            every_row_scored,
            floor = self.min_batch_size,
            margin = self.margin,
            covered_cap,
            candidates = ?rates,
            chosen,
            reason,
            choice_us = started.elapsed().as_secs_f64() * 1e6,
            "adaptive verify width choice"
        );
    }

    /// The widest candidate at or below `cap`, or 0 when none fits.
    fn at_most(&self, cap: usize) -> usize {
        self.candidates
            .iter()
            .rev()
            .copied()
            .find(|&width| width <= cap)
            .unwrap_or(0)
    }

    fn choose_width(
        &mut self,
        inputs: &WidthStepInputs,
        rows: usize,
    ) -> (usize, &'static str, usize) {
        let widest = self.widest();
        let cap = match &inputs.stored_prefix_lens {
            Some(lens) if !lens.iter().flatten().any(|&len| len >= widest) => 0,
            _ => widest,
        };
        if rows < self.min_batch_size {
            // Below the floor the plan captured only K, so the choice names
            // K rather than a rung no graph holds.
            return (widest, "floor", cap);
        }
        if !inputs.every_row_scored {
            // A row without usable scores (lost readback, or drafts still in
            // flight) would rank as a certain reject, which would pick the
            // cheapest rung on missing data; keep the widest.
            return (widest, "unscored", cap);
        }
        if self
            .acceptance
            .as_mut()
            .is_some_and(EmaAcceptance::take_probe)
        {
            return (self.at_most(cap), "probe", cap);
        }
        let allowed: Vec<usize> = self
            .candidates
            .iter()
            .copied()
            .filter(|&width| width <= cap)
            .collect();
        if allowed.is_empty() {
            return (0, "no_spend", cap);
        }
        let lengths = self.shared_lengths(rows, &allowed);
        if lengths.is_empty() {
            return (self.at_most(cap), "untimed", cap);
        }
        // A narrow width wins only by a comparison against K, so an unpriced
        // K leaves the choice at K.
        let widest_priced = self
            .covering_rows(widest, rows)
            .is_some_and(|at| self.cost_at(widest, at, &lengths).is_some());
        if !widest_priced {
            return (widest, "untimed", cap);
        }
        let orders = self.greedy_orders(inputs);
        // The widest is priced and within the cap, so it is the fallback
        // when no rate qualifies.
        let mut best = widest;
        let mut best_rate = f64::NEG_INFINITY;
        for &width in &allowed {
            let Some(at) = self.covering_rows(width, rows) else {
                continue;
            };
            let Some(cost) = self.cost_at(width, at, &lengths) else {
                continue;
            };
            let rate = self.expected_tokens(inputs, &orders, width) / cost;
            // Ascending scan with `>=` keeps the wider rung within the
            // margin of the best rate; the division form assumes non-negative rates.
            if rate >= best_rate / (1.0 + self.margin) {
                best = width;
            }
            best_rate = best_rate.max(rate);
        }
        (best, "rated", cap)
    }

    /// Folds one verified decode step into the acceptance model. A per-row
    /// controller trains nothing: under overlap its expectation reads the
    /// previous generation's stored scores (see [`WidthStepInputs`]).
    pub fn record_step(&mut self, step: &StepObservation) {
        if let Some(acceptance) = self.acceptance.as_mut() {
            acceptance.observe(step);
        }
    }

    /// Folds one retired step's live timing into the cost overlay. The
    /// only writer of the overlay: the choice and its debug line read a
    /// stable table, never one that moves under them. The gate's boot
    /// basis is the full candidate set, like the debug re-derivation's;
    /// it deliberately does not move to the choice's capped basis, so
    /// the update-timing invariant holds.
    pub fn record_timing(&mut self, timing: &engine_core::StepTiming) {
        // Key the sample at the covering rung, the cell the choice
        // probes: a padded step's raw rows land in a cell no reader probes.
        let Some(at) = self.covering_rows(timing.width, timing.rows) else {
            return;
        };
        // The before/after table only feeds the debug line, so a release
        // build with DEBUG off pays neither scan.
        let debug_before = tracing::enabled!(tracing::Level::DEBUG).then(|| {
            let lengths = self.shared_lengths(timing.rows, &self.candidates);
            let before: Vec<(usize, usize, f64)> = self
                .candidates
                .iter()
                .filter_map(|&width| {
                    let at = self.covering_rows(width, timing.rows)?;
                    let boot = self.boot_cost(width, at, &lengths)?;
                    let effective = boot
                        + self
                            .live
                            .correction(width, at, boot, |w, r| self.boot_cost(w, r, &lengths));
                    Some((width, at, effective))
                })
                .collect();
            (lengths, before)
        });
        self.live.record(&engine_core::StepTiming {
            rows: at,
            ..*timing
        });
        let Some((lengths, before)) = debug_before else {
            return;
        };
        for &(width, rows, was) in &before {
            let Some(boot) = self.boot_cost(width, rows, &lengths) else {
                continue;
            };
            let now = boot
                + self
                    .live
                    .correction(width, rows, boot, |w, r| self.boot_cost(w, r, &lengths));
            if now.to_bits() == was.to_bits() {
                continue;
            }
            let kind = if self.live.gated_live_median(width, rows, boot).is_some() {
                "gate"
            } else {
                "transfer"
            };
            tracing::debug!(
                width,
                rows,
                boot_cost_s = boot,
                live_estimate_s = now,
                kind,
                "adaptive verify width live cost correction"
            );
        }
    }

    /// Whether `record_step` trains anything: a per-row controller reads
    /// the stored scores, so its steps need no observation.
    #[must_use]
    pub fn trains_from_counts(&self) -> bool {
        self.acceptance.is_some()
    }
}

#[cfg(test)]
mod tests {
    use smallvec::smallvec;

    use super::*;

    fn cost(
        width: usize,
        rows: usize,
        cache_length: usize,
        step_time_s: f64,
    ) -> engine_core::CapturedVerifyCost {
        engine_core::CapturedVerifyCost {
            width,
            rows,
            cache_length,
            step_time_s: Some(step_time_s),
        }
    }

    /// A record whose replay the warmup could not time.
    fn untimed(width: usize, rows: usize) -> engine_core::CapturedVerifyCost {
        engine_core::CapturedVerifyCost {
            width,
            rows,
            cache_length: 64,
            step_time_s: None,
        }
    }

    /// Four rows, two holding K-long prefixes and two draftless.
    fn two_covered_two_draftless() -> WidthStepInputs {
        WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![4],
            draft_scores: Some(smallvec![smallvec![
                smallvec![10.0; 5],
                smallvec![10.0; 5],
                smallvec![-64.0; 5],
                smallvec![-64.0; 5],
            ]]),
            draft_score_coeffs: Some(smallvec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![5, 5, 0, 0]]),
        }
    }

    /// A score-free controller over candidates [1, 5] with a cost table.
    fn controller(costs: &[engine_core::CapturedVerifyCost]) -> AdaptiveVerifyWidth {
        let mut policy =
            AdaptiveVerifyWidth::new(&[1, 5], false, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(costs);
        policy
    }

    /// The score-free inputs of a step of `rows` rows.
    fn plain_inputs(rows: usize) -> WidthStepInputs {
        WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![rows],
            draft_scores: None,
            draft_score_coeffs: None,
            prior_beta: None,
            stored_prefix_lens: None,
        }
    }

    /// Trains the shares to zero acceptance, so E(w) = rows for every
    /// width and the comparison reads the costs alone.
    fn train_zero_acceptance(policy: &mut AdaptiveVerifyWidth) {
        for _ in 0..30 {
            policy.record_step(&StepObservation {
                width: 5,
                accepted_per_position: vec![0; 5],
                num_verifications: 2,
            });
        }
    }

    /// A captured step timing of `seconds` at (`width`, `rows`).
    fn timing(width: usize, rows: usize, seconds: f64) -> engine_core::StepTiming {
        engine_core::StepTiming {
            width,
            rows,
            captured: true,
            seconds,
        }
    }

    /// The choice maximizes expected tokens per second over the table.
    #[test]
    fn choice_picks_max_expected_tokens_per_cost() {
        // Zero acceptance: E(w) = rows for every width, so the 2.5-times
        // costlier wide graph loses.
        let mut policy = controller(&[cost(1, 2, 64, 1.0), cost(5, 2, 64, 2.5)]);
        train_zero_acceptance(&mut policy);
        assert_eq!(policy.next_step_width(&plain_inputs(2)), 1);
        // A real tie: one zero-acceptance observation at `ema_alpha` 1.0
        // leaves the shares exactly 0.0, so both rates are equal and the
        // wider width wins.
        let mut policy = AdaptiveVerifyWidth::new(
            &[1, 5],
            false,
            AdaptiveVerifyWidthParams {
                ema_alpha: 1.0,
                ..AdaptiveVerifyWidthParams::default()
            },
        );
        policy.set_cost_table(&[cost(1, 2, 64, 1.0), cost(5, 2, 64, 1.0)]);
        policy.record_step(&StepObservation {
            width: 5,
            accepted_per_position: vec![0; 5],
            num_verifications: 2,
        });
        assert_eq!(policy.next_step_width(&plain_inputs(2)), 5);
    }

    /// A width whose replay was never timed is not a candidate: a
    /// missing time must not read as a free step.
    #[test]
    fn an_untimed_width_is_never_picked() {
        let mut policy = controller(&[cost(5, 2, 64, 100.0), untimed(1, 2)]);
        train_zero_acceptance(&mut policy);
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            5,
            "the untimed narrow graph is not a candidate"
        );
    }

    /// A width with no covering entry drops out alone; the covered
    /// candidates still compare.
    #[test]
    fn an_uncovered_width_drops_out_alone() {
        // Candidates [1, 3, 5] at two rows: 3 covers only one row, so
        // it drops out and 1 wins on rate.
        let mut policy =
            AdaptiveVerifyWidth::new(&[1, 3, 5], false, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&[
            cost(1, 2, 64, 1.0),
            cost(3, 1, 64, 1.0),
            cost(5, 2, 64, 2.5),
        ]);
        train_zero_acceptance(&mut policy);
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            1,
            "the uncovered 3 drops out; 1 beats 5 on rate"
        );
    }

    /// A width with no covering entry is not a candidate; no entry at all
    /// keeps the widest.
    #[test]
    fn a_width_without_a_covering_cost_is_not_a_candidate() {
        let mut policy = controller(&[cost(5, 2, 64, 10.0)]);
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            5,
            "the only covered width wins however slow"
        );
        let mut policy = controller(&[]);
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            5,
            "no table keeps the widest"
        );
        // Rows past every capture of the narrow width drop it.
        let mut policy = controller(&[cost(1, 2, 64, 1.0), cost(5, 8, 64, 1.0)]);
        assert_eq!(policy.next_step_width(&plain_inputs(4)), 5);
    }

    /// A narrow width never wins against a widest nobody timed: the choice
    /// names K as untimed, and the table reports the missing widest.
    #[test]
    fn an_untimed_widest_keeps_k_over_a_priced_narrow_width() {
        let mut policy =
            AdaptiveVerifyWidth::new(&[3, 5], false, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&[cost(3, 4, 64, 0.5), untimed(5, 4)]);
        assert!(policy.untimed_widest());
        assert_eq!(policy.next_step_width(&plain_inputs(4)), 5);
        policy.set_cost_table(&[cost(3, 4, 64, 0.5), cost(5, 4, 64, 1.0)]);
        assert!(!policy.untimed_widest());
    }

    /// A zero or non-finite boot time is untimed: it must not rate a width
    /// as infinitely fast.
    #[test]
    fn a_non_positive_or_non_finite_boot_time_is_untimed() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut policy =
                AdaptiveVerifyWidth::new(&[3, 5], false, AdaptiveVerifyWidthParams::default());
            policy.set_cost_table(&[cost(3, 4, 64, bad), cost(5, 4, 64, 1.0)]);
            assert_eq!(policy.untimed_narrow_widths(), vec![3], "time {bad}");
            assert_eq!(policy.next_step_width(&plain_inputs(4)), 5, "time {bad}");
        }
    }

    /// A narrow width with no timed entry is named, even when another
    /// record of it was refused; a timed one and the widest are not.
    #[test]
    fn untimed_narrow_widths_name_the_widths_no_replay_timed() {
        let mut policy =
            AdaptiveVerifyWidth::new(&[1, 2, 3, 5], false, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&[
            cost(2, 2, 64, 1.0),
            untimed(3, 2),
            untimed(5, 2),
            cost(5, 8, 64, 1.0),
        ]);
        assert_eq!(policy.untimed_narrow_widths(), vec![1, 3]);
    }

    /// A table whose every entry is untimed keeps the widest: no width is
    /// a candidate, the same fallback as no table at all.
    #[test]
    fn an_all_untimed_table_keeps_the_widest() {
        let mut policy = controller(&[untimed(1, 2), untimed(5, 2)]);
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            5,
            "no timed entry leaves no candidate"
        );
    }

    /// A step below the floor takes the widest width and consumes no
    /// probe; a step at the floor takes the priced width.
    #[test]
    fn a_step_below_the_floor_keeps_the_widest_and_no_probe() {
        let params = AdaptiveVerifyWidthParams {
            min_batch_size: 4,
            probe_interval: 2,
            ..AdaptiveVerifyWidthParams::default()
        };
        let mut policy = AdaptiveVerifyWidth::new(&[1, 5], false, params);
        policy.set_cost_table(&[cost(1, 4, 64, 0.1), cost(5, 4, 64, 1.0)]);
        // Below the floor: the widest, and the probe countdown is intact.
        assert_eq!(policy.next_step_width(&plain_inputs(3)), 5);
        assert_eq!(policy.next_step_width(&plain_inputs(3)), 5);
        // At the floor: the priced narrow width, and the probe fires on
        // its own cadence, not the floor's.
        assert_eq!(policy.next_step_width(&plain_inputs(4)), 1);
        assert_eq!(policy.next_step_width(&plain_inputs(4)), 5, "the probe");
    }

    /// Below the floor the choice names K directly: the plan captured only
    /// K there, so any other rung is a width no graph holds.
    #[test]
    fn a_below_floor_choice_names_k_directly() {
        // Three rows below a floor of four, one covered.
        let inputs = WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![3],
            draft_scores: Some(smallvec![smallvec![
                smallvec![10.0; 5],
                smallvec![-64.0; 5],
                smallvec![-64.0; 5],
            ]]),
            draft_score_coeffs: Some(smallvec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![5, 0, 0]]),
        };
        let mut policy = AdaptiveVerifyWidth::new(
            &[3, 5],
            true,
            AdaptiveVerifyWidthParams {
                min_batch_size: 4,
                ..AdaptiveVerifyWidthParams::default()
            },
        );
        assert_eq!(
            policy.next_step_width(&inputs),
            5,
            "below the floor the choice names K, not a narrower rung"
        );
    }

    /// The scores are grouped per replica, not by batch order: rows that
    /// alternate replicas (0,1,0,1) read their own replica's scores, so
    /// each replica's budget picks its own rows' top scores.
    #[test]
    fn per_replica_scores_group_by_replica() {
        // Two rows per replica, interleaved in batch order: replica 0's
        // rows are batch rows 0 and 2, replica 1's are 1 and 3. Replica 0
        // holds the strong scores, replica 1 the weak ones.
        let inputs = WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![2, 2],
            draft_scores: Some(smallvec![
                smallvec![smallvec![10.0; 5], smallvec![9.0; 5]],
                smallvec![smallvec![-10.0; 5], smallvec![-9.0; 5]],
            ]),
            draft_score_coeffs: Some(smallvec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![5, 5], smallvec![5, 5]]),
        };
        let mut policy =
            AdaptiveVerifyWidth::new(&[2, 5], true, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&[cost(2, 4, 64, 1.0), cost(5, 4, 64, 1.2)]);
        assert_eq!(
            policy.next_step_width(&inputs),
            5,
            "the grouped expectation keeps the wide width"
        );
        // Batch-order grouping would hand replica 0 rows 0 and 1 (one
        // strong, one weak) and replica 1 rows 2 and 3: the weak half
        // drags replica 0's expectation down and the narrow width wins.
        let batch_order = WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![2, 2],
            draft_scores: Some(smallvec![
                smallvec![smallvec![10.0; 5], smallvec![-10.0; 5]],
                smallvec![smallvec![9.0; 5], smallvec![-9.0; 5]],
            ]),
            draft_score_coeffs: Some(smallvec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![5, 5], smallvec![5, 5]]),
        };
        let mut policy =
            AdaptiveVerifyWidth::new(&[2, 5], true, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&[cost(2, 4, 64, 1.0), cost(5, 4, 64, 1.2)]);
        assert_eq!(
            policy.next_step_width(&batch_order),
            2,
            "batch-order scores lose the strong replica's expectation"
        );
    }

    /// The probe runs only on the score-free path: a per-row controller
    /// never returns the probe width.
    #[test]
    fn the_probe_runs_only_on_the_score_free_path() {
        let params = AdaptiveVerifyWidthParams {
            probe_interval: 2,
            ..AdaptiveVerifyWidthParams::default()
        };
        // Score-free: every second choice probes the widest.
        let mut policy = AdaptiveVerifyWidth::new(&[1, 5], false, params);
        policy.set_cost_table(&[cost(1, 2, 64, 1.0), cost(5, 2, 64, 100.0)]);
        let inputs = plain_inputs(2);
        assert_eq!(policy.next_step_width(&inputs), 1);
        assert_eq!(policy.next_step_width(&inputs), 5, "the probe");
        // Per-row: no probe, the choice keeps reading the table.
        let mut policy = AdaptiveVerifyWidth::new(&[1, 5], true, params);
        policy.set_cost_table(&[cost(1, 2, 64, 1.0), cost(5, 2, 64, 100.0)]);
        let inputs = WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![2],
            draft_scores: Some(smallvec![smallvec![smallvec![0.0; 5], smallvec![0.0; 5],]]),
            draft_score_coeffs: Some(smallvec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![5, 5]]),
        };
        for _ in 0..4 {
            assert_eq!(policy.next_step_width(&inputs), 1);
        }
    }

    #[test]
    fn costs_compare_only_over_shared_cache_lengths() {
        // Width 1's fast short-length times must not win: only the
        // shared length 64 compares, where width 1 is the slower one.
        let mut policy = controller(&[
            cost(1, 2, 16, 0.1),
            cost(1, 2, 32, 0.2),
            cost(1, 2, 64, 3.0),
            cost(5, 2, 64, 1.0),
        ]);
        train_zero_acceptance(&mut policy);
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            5,
            "the shared length 64 is the only fair comparison"
        );
        // Both captured at 16 as well: width 1's median over the shared
        // lengths beats width 5's.
        let mut policy = controller(&[
            cost(1, 2, 16, 0.1),
            cost(1, 2, 64, 0.5),
            cost(5, 2, 16, 1.0),
            cost(5, 2, 64, 1.0),
        ]);
        train_zero_acceptance(&mut policy);
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            1,
            "the median over the shared lengths favors width 1"
        );
    }

    /// Disjoint covering lengths keep K: no shared timed cache length
    /// means no like-for-like cost comparison.
    #[test]
    fn a_step_with_no_shared_timed_length_verifies_k() {
        let mut policy =
            AdaptiveVerifyWidth::new(&[1, 3, 5], false, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&[
            cost(1, 2, 64, 1.0),
            cost(3, 4, 32, 1.0),
            cost(5, 2, 64, 2.5),
        ]);
        train_zero_acceptance(&mut policy);
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            5,
            "no shared timed length keeps K"
        );
    }

    /// A transient dip narrows, then the probe's full-acceptance steps
    /// re-measure the stale positions and the width recovers to K: a
    /// frozen or unextrapolated tail would keep the run narrow forever.
    #[test]
    fn a_narrowed_controller_recovers_through_the_probe() {
        let params = AdaptiveVerifyWidthParams {
            probe_interval: 2,
            ..AdaptiveVerifyWidthParams::default()
        };
        let mut policy = AdaptiveVerifyWidth::new(&[1, 5], false, params);
        policy.set_cost_table(&[cost(1, 2, 64, 0.5), cost(5, 2, 64, 1.0)]);
        let inputs = plain_inputs(2);
        // The dip: zero acceptance narrows to width 1.
        for _ in 0..30 {
            policy.record_step(&StepObservation {
                width: 5,
                accepted_per_position: vec![0; 5],
                num_verifications: 2,
            });
        }
        assert_eq!(policy.next_step_width(&inputs), 1);
        // Positions past the verified width extrapolate rather than
        // freeze: with the ratio untrained by the zero-acceptance dip,
        // each stale share carries the measured one forward.
        let shares = policy.acceptance.as_ref().expect("score-free").shares();
        assert!(
            shares[1..].iter().all(|&share| share > 0.0),
            "stale positions extrapolate, not zero: {shares:?}"
        );
        // The probe re-measures: full-acceptance steps at the widest
        // width, whose choices the probe cadence drives, train the
        // shares back up until the priced choice widens again.
        assert_eq!(policy.next_step_width(&inputs), 5, "the probe");
        for _ in 0..8 {
            policy.record_step(&StepObservation {
                width: 5,
                accepted_per_position: vec![2; 5],
                num_verifications: 2,
            });
            // The probe cadence advances inside the call; the width it
            // prices is re-checked after the loop.
            let _ = policy.next_step_width(&inputs);
        }
        assert_eq!(
            policy.next_step_width(&inputs),
            5,
            "the re-measured shares widen the priced choice back to K"
        );
    }

    /// A narrow step trains the positions it verified and ages the rest,
    /// so the estimator keeps learning from steps below K.
    #[test]
    fn a_narrow_step_trains_the_acceptance_shares() {
        let params = AdaptiveVerifyWidthParams {
            ema_alpha: 1.0,
            update_interval: 1,
            ..AdaptiveVerifyWidthParams::default()
        };
        let mut policy = AdaptiveVerifyWidth::new(&[2, 5], false, params);
        policy.record_step(&StepObservation {
            width: 5,
            accepted_per_position: vec![4, 3, 2, 1, 0],
            num_verifications: 4,
        });
        policy.record_step(&StepObservation {
            width: 2,
            accepted_per_position: vec![2, 1],
            num_verifications: 4,
        });
        let shares = policy.acceptance.as_ref().expect("score-free").shares();
        assert_eq!(shares[0], 0.5, "the narrow step re-measures position 0");
        assert_eq!(shares[1], 0.25, "the narrow step re-measures position 1");
        assert_eq!(shares[2], 0.125, "the stale tail extrapolates");
        assert_eq!(shares[3], 0.0625, "the stale tail extrapolates");
        assert_eq!(shares[4], 0.03125, "the stale tail extrapolates");
    }

    /// The host reference of the graph's per-replica split: greedy by
    /// value, then position, then row, so a row's takes are a prefix.
    fn top_t_lengths(survival: &[f32], rows: usize, positions: usize, budget: usize) -> Vec<u32> {
        let order = crate::spec_budget::greedy_order(survival, rows, positions);
        let mut lengths = vec![0u32; rows];
        let take = budget.min(rows * positions);
        for &(_, _, row) in &order[..take] {
            lengths[row] += 1;
        }
        lengths
    }

    /// The uneven-DP budget the graph executes: replica rows [1, 4],
    /// K=5, one strong row in the thin replica. At width 1 each replica
    /// spends its own live rows' slots, so the strong row takes 1, not
    /// the widest replica's 4.
    #[test]
    fn uneven_dp_budgets_each_replicas_live_rows() {
        let inputs = WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![1, 4],
            draft_scores: Some(smallvec![
                smallvec![smallvec![10.0; 5]],
                smallvec![
                    smallvec![-10.0; 5],
                    smallvec![-10.0; 5],
                    smallvec![-10.0; 5],
                    smallvec![-10.0; 5],
                ],
            ]),
            draft_score_coeffs: Some(smallvec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![5], smallvec![5, 5, 5, 5]]),
        };
        let policy = AdaptiveVerifyWidth::new(&[1, 5], true, AdaptiveVerifyWidthParams::default());
        let orders = policy.greedy_orders(&inputs);
        let expected = policy.expected_tokens(&inputs, &orders, 1);
        // Each replica's budget is its own live rows x width: the thin
        // replica's row takes 1 slot, the wide one's rows 1 each.
        let strong = crate::spec_budget::survival_matrix(
            &inputs.draft_scores.as_ref().expect("per-row")[0]
                .iter()
                .flatten()
                .copied()
                .collect::<SmallVec<[f32; 32]>>(),
            inputs.draft_score_coeffs.as_ref().expect("per-row"),
            inputs.prior_beta.expect("per-row"),
            1,
            5,
        );
        let weak = crate::spec_budget::survival_matrix(
            &inputs.draft_scores.as_ref().expect("per-row")[1]
                .iter()
                .flatten()
                .copied()
                .collect::<SmallVec<[f32; 32]>>(),
            inputs.draft_score_coeffs.as_ref().expect("per-row"),
            inputs.prior_beta.expect("per-row"),
            4,
            5,
        );
        let live = count_f64(5) + f64::from(strong[0]) + 4.0 * f64::from(weak[0]);
        assert!(
            (expected - live).abs() < 1e-5,
            "expected {expected}, want the live allocation {live}"
        );
    }

    /// Padding rows choose the same width as the same live rows with no
    /// padding: the budget counts only rows holding a K-long prefix, so
    /// the draftless rows' slots are not takes the narrow rung can win on.
    #[test]
    fn padding_rows_choose_the_width_the_live_rows_choose() {
        // Two live rows with strong scores.
        let live = WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![2],
            draft_scores: Some(smallvec![
                smallvec![smallvec![10.0; 5], smallvec![10.0; 5],]
            ]),
            draft_score_coeffs: Some(smallvec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![5, 5]]),
        };
        // The same live rows plus two draftless padding rows.
        let padded = WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![4],
            draft_scores: Some(smallvec![smallvec![
                smallvec![10.0; 5],
                smallvec![10.0; 5],
                smallvec![-64.0; 5],
                smallvec![-64.0; 5],
            ]]),
            draft_score_coeffs: Some(smallvec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![5, 5, 0, 0]]),
        };
        let mut policy =
            AdaptiveVerifyWidth::new(&[1, 5], true, AdaptiveVerifyWidthParams::default());
        // The padded allocation would hand the live rows the padding rows'
        // slots at width 1; the live budget counts no such takes.
        policy.set_cost_table(&[cost(1, 4, 64, 0.5), cost(5, 4, 64, 1.0)]);
        assert_eq!(policy.next_step_width(&live), 5);
        assert_eq!(
            policy.next_step_width(&padded),
            5,
            "padding rows add no budget, so the width matches the live rows'"
        );
    }

    /// Cross-layer twin: on the same survival matrix, the graph's
    /// allocation (`top_t_lengths` over each replica's live-rows budget)
    /// and the fixed `expected_tokens` agree on the kept entries. The
    /// fixture holds no censored position; on a censored fit the host
    /// keeps the graph's raw order and only values the slots with the
    /// lift (see `a_censored_fit_keeps_the_graphs_slot_order`).
    #[test]
    fn the_graph_allocation_and_the_host_expectation_agree() {
        // Replica rows [1, 4], K=5: the same matrix the uneven test
        // uses.
        let inputs = WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![1, 4],
            draft_scores: Some(smallvec![
                smallvec![smallvec![10.0; 5]],
                smallvec![
                    smallvec![-10.0; 5],
                    smallvec![-10.0; 5],
                    smallvec![-10.0; 5],
                    smallvec![-10.0; 5],
                ],
            ]),
            draft_score_coeffs: Some(smallvec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![5], smallvec![5, 5, 5, 5]]),
        };
        let policy = AdaptiveVerifyWidth::new(&[1, 5], true, AdaptiveVerifyWidthParams::default());
        let orders = policy.greedy_orders(&inputs);
        let positions = inputs.draft_score_coeffs.as_ref().expect("per-row").len() - 1;
        for width in [1usize, 5] {
            // Every row in this fixture holds K proposals, so every row contributes budget.
            let mut graph_kept = 0.0;
            for (replica, &replica_rows) in inputs.replica_rows.iter().enumerate() {
                let flat: SmallVec<[f32; 32]> = inputs.draft_scores.as_ref().expect("per-row")
                    [replica]
                    .iter()
                    .flatten()
                    .copied()
                    .collect();
                let live = crate::spec_budget::survival_matrix(
                    &flat,
                    inputs.draft_score_coeffs.as_ref().expect("per-row"),
                    inputs.prior_beta.expect("per-row"),
                    replica_rows,
                    positions,
                );
                let lengths = top_t_lengths(&live, replica_rows, positions, replica_rows * width);
                for (row, &length) in lengths.iter().enumerate() {
                    graph_kept += live[row * positions..row * positions + length as usize]
                        .iter()
                        .map(|&value| f64::from(value))
                        .sum::<f64>();
                }
            }
            // The host's expectation over the same matrix: the live
            // budget per replica.
            let host = policy.expected_tokens(&inputs, &orders, width)
                - count_f64(inputs.replica_rows.iter().sum::<usize>());
            assert!(
                (host - graph_kept).abs() < 1e-5,
                "width {width}: host {host} vs graph {graph_kept}"
            );
        }
    }

    /// On a fully censored fit the host's slot order is the graph's raw
    /// one, so the slots it values are the slots the graph verifies; only
    /// the values carry the cold-start lift.
    #[test]
    fn a_censored_fit_keeps_the_graphs_slot_order() {
        // Both intercepts sit at the prior, so every position is
        // censored; row 0's deep score is strong, row 1's are weak.
        let inputs = WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![2],
            draft_scores: Some(smallvec![smallvec![
                smallvec![0.0, 4.0],
                smallvec![-0.1, -0.1],
            ]]),
            draft_score_coeffs: Some(smallvec![0.5, -0.2, -0.2]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![2, 2]]),
        };
        let take = |order: &[(f32, usize, usize)]| {
            order
                .iter()
                .map(|&(_, position, row)| (position, row))
                .collect::<Vec<_>>()
        };
        let flat = [0.0f32, 4.0, -0.1, -0.1];
        let coeffs = [0.5f32, -0.2, -0.2];
        let raw = crate::spec_budget::raw_survival_matrix(&flat, &coeffs, 2, 2);
        let graph = crate::spec_budget::greedy_order(&raw, 2, 2);
        let policy = AdaptiveVerifyWidth::new(&[1, 2], true, AdaptiveVerifyWidthParams::default());
        let host = policy.greedy_orders(&inputs);
        assert_eq!(
            take(&host[0]),
            take(&graph),
            "the host ranks slots as the graph does"
        );
        assert_eq!(
            take(&host[0]),
            vec![(0, 0), (0, 1), (1, 0), (1, 1)],
            "row 1's shallow slot outranks row 0's lifted deep slot"
        );
        let lifted = crate::spec_budget::survival_matrix(&flat, &coeffs, -0.2, 2, 2);
        for &(value, position, row) in &host[0] {
            assert_eq!(value, lifted[row * 2 + position], "values carry the lift");
        }
    }

    #[test]
    fn a_real_zero_survival_slot_outranks_a_draftless_slot() {
        let inputs = WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![2],
            draft_scores: Some(smallvec![smallvec![
                smallvec![-64.0; 2],
                smallvec![-64.0; 2],
            ]]),
            draft_score_coeffs: Some(smallvec![1.0, 0.0, 0.0]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![2, 0]]),
        };
        let policy = AdaptiveVerifyWidth::new(&[1, 2], true, AdaptiveVerifyWidthParams::default());

        let orders = policy.greedy_orders(&inputs);

        assert_eq!(orders[0][1], (0.0, 1, 0));
    }

    #[test]
    fn debug_tracing_reports_the_cap_used_by_selection() {
        let mut inputs = sure_accept_inputs();
        inputs.every_row_scored = false;
        inputs.stored_prefix_lens = Some(smallvec![smallvec![0; 4]]);
        let mut policy =
            AdaptiveVerifyWidth::new(&[1, 5], true, AdaptiveVerifyWidthParams::default());
        let debug = engine_core::test_logs::captured_logs(tracing::Level::DEBUG, || {
            assert_eq!(policy.next_step_width(&inputs), 5);
        });

        assert!(debug.contains("adaptive verify width choice"));
        assert!(debug.contains("covered_cap=0"));
    }

    #[test]
    fn debug_tracing_reports_the_covered_cap_when_selection_narrows() {
        let inputs = two_covered_two_draftless();
        let mut policy =
            AdaptiveVerifyWidth::new(&[3, 5], true, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&[cost(3, 4, 64, 1.0), cost(5, 4, 64, 3.0)]);
        let debug = engine_core::test_logs::captured_logs(tracing::Level::DEBUG, || {
            assert_eq!(policy.next_step_width(&inputs), 3);
        });

        assert!(debug.contains("covered_cap=5"), "{debug}");
    }

    #[test]
    fn disabled_debug_tracing_does_not_allocate_for_an_unscored_choice() {
        let mut inputs = sure_accept_inputs();
        inputs.every_row_scored = false;
        let costs = [cost(1, 4, 64, 0.5), cost(5, 4, 64, 1.0)];
        let mut policy =
            AdaptiveVerifyWidth::new(&[1, 5], true, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&costs);
        let quiet = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
            assert_eq!(policy.next_step_width(&inputs), 5);
            let allocations = crate::test_allocations::count_allocations(|| {
                assert_eq!(policy.next_step_width(&inputs), 5);
            });
            assert_eq!(allocations, 0);
        });

        assert!(!quiet.contains("adaptive verify width choice"));
    }

    /// The per-row inputs of a batch whose every position accepts
    /// surely: the costs alone set the rates.
    fn sure_accept_inputs() -> WidthStepInputs {
        WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![4],
            draft_scores: Some(smallvec![smallvec![smallvec![0.0; 5]; 4]]),
            draft_score_coeffs: Some(smallvec![0.0, 100.0, 100.0, 100.0, 100.0, 100.0]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![5; 4]]),
        }
    }

    /// A narrow edge inside the margin keeps the wider rung; past it the
    /// narrow rung wins, and a zero margin reduces to the tie-to-wide scan.
    #[test]
    fn the_margin_keeps_the_wide_rung_until_the_rate_win_is_clear() {
        // The costs put width 1's rate 1 percent above width 5's: inside
        // the 2 percent margin, the wider rung stays.
        let mut policy =
            AdaptiveVerifyWidth::new(&[1, 5], true, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&[cost(1, 4, 64, 1.0), cost(5, 4, 64, 3.03)]);
        assert_eq!(
            policy.next_step_width(&sure_accept_inputs()),
            5,
            "an edge inside the margin keeps the wider rung"
        );
        // A 3 percent edge is past the margin, so the rate win is clear.
        policy.set_cost_table(&[cost(1, 4, 64, 1.0), cost(5, 4, 64, 3.09)]);
        assert_eq!(
            policy.next_step_width(&sure_accept_inputs()),
            1,
            "an edge beyond the margin keeps the narrow rung"
        );
        // A zero margin keeps the tie-to-wide scan: only an exact tie holds
        // the wider rung, any narrow edge narrows.
        let params = AdaptiveVerifyWidthParams {
            margin: 0.0,
            ..AdaptiveVerifyWidthParams::default()
        };
        let mut policy = AdaptiveVerifyWidth::new(&[1, 5], true, params);
        policy.set_cost_table(&[cost(1, 4, 64, 1.0), cost(5, 4, 64, 3.0)]);
        assert_eq!(
            policy.next_step_width(&sure_accept_inputs()),
            5,
            "a zero margin keeps the tie-to-wide scan"
        );
        policy.set_cost_table(&[cost(1, 4, 64, 1.0), cost(5, 4, 64, 3.03)]);
        assert_eq!(
            policy.next_step_width(&sure_accept_inputs()),
            1,
            "a zero margin lets any narrow edge win"
        );
    }

    /// The max-rate comparison prevents the cascade: a within-margin
    /// ladder cannot walk the pick below the best rate's rung.
    #[test]
    fn the_max_rate_comparison_prevents_the_cascade() {
        // Each rung sits within the margin of its narrower neighbor, so
        // an incumbent-only comparison would walk the pick to 5.
        let mut policy =
            AdaptiveVerifyWidth::new(&[1, 3, 5], true, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&[
            cost(1, 4, 64, 8.0),
            cost(3, 4, 64, 16.2),
            cost(5, 4, 64, 24.6),
        ]);
        assert_eq!(
            policy.next_step_width(&sure_accept_inputs()),
            3,
            "the pick stops at the widest rung within the margin of the best rate"
        );
    }

    /// Above the floor a draftless row rides as a sentinel scoring about 0
    /// expected tokens, so the rates alone pick the wide rung.
    #[test]
    fn a_draftless_row_lets_the_rates_pick_the_wide_rung() {
        let mut policy =
            AdaptiveVerifyWidth::new(&[3, 5], true, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&[cost(3, 4, 64, 1.0), cost(5, 4, 64, 1.0)]);
        assert_eq!(
            policy.next_step_width(&two_covered_two_draftless()),
            5,
            "the draftless rows spend nothing and the rates pick width 5"
        );
    }

    /// Every rule that makes a choice names itself: `rated` above the
    /// floor, `floor` below it, `untimed` without a priced widest,
    /// `probe` when one is due, `no_spend` with nothing to spend.
    #[test]
    fn the_choice_names_the_rule_that_made_it() {
        type Case<'a> = (
            &'a str,
            AdaptiveVerifyWidth,
            &'a WidthStepInputs,
            usize,
            (usize, &'static str, usize),
        );
        let scored = WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![4],
            draft_scores: Some(smallvec![smallvec![smallvec![10.0; 5]; 4]]),
            draft_score_coeffs: Some(smallvec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![5; 4]]),
        };
        let nothing_to_spend = WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            stored_prefix_lens: Some(smallvec![smallvec![0, 0]]),
            ..plain_inputs(2)
        };
        let mut rated =
            AdaptiveVerifyWidth::new(&[3, 5], true, AdaptiveVerifyWidthParams::default());
        rated.set_cost_table(&[cost(3, 4, 64, 1.0), cost(5, 4, 64, 1.0)]);
        let floored = AdaptiveVerifyWidth::new(
            &[3, 5],
            true,
            AdaptiveVerifyWidthParams {
                min_batch_size: 8,
                ..AdaptiveVerifyWidthParams::default()
            },
        );
        let mut probing = AdaptiveVerifyWidth::new(
            &[1, 5],
            false,
            AdaptiveVerifyWidthParams {
                probe_interval: 1,
                ..AdaptiveVerifyWidthParams::default()
            },
        );
        probing.set_cost_table(&[cost(1, 2, 64, 1.0), cost(5, 2, 64, 1.0)]);
        // The reason also reaches the debug line, not just the tuple.
        let logs = engine_core::test_logs::captured_logs(tracing::Level::DEBUG, || {
            let _ = rated.next_step_width(&scored);
        });
        assert!(
            logs.contains("reason=\"rated\""),
            "a rated pick names its rule: {logs}"
        );

        let cases: [Case<'_>; 6] = [
            (
                "a priced comparison rates the pick",
                rated,
                &scored,
                4,
                (5, "rated", 5),
            ),
            (
                "a below-floor pick names the floor rule",
                floored,
                &scored,
                4,
                (5, "floor", 5),
            ),
            (
                "no priced width names the widest",
                controller(&[]),
                &plain_inputs(2),
                2,
                (5, "untimed", 5),
            ),
            (
                "a priced narrow width cannot beat an unpriced widest",
                controller(&[cost(1, 2, 64, 1.0)]),
                &plain_inputs(2),
                2,
                (5, "untimed", 5),
            ),
            (
                "a due probe names the widest",
                probing,
                &plain_inputs(2),
                2,
                (5, "probe", 5),
            ),
            (
                "no covered row means no verify",
                controller(&[cost(1, 2, 64, 1.0), cost(5, 2, 64, 1.0)]),
                &nothing_to_spend,
                2,
                (0, "no_spend", 0),
            ),
        ];
        for (name, mut policy, inputs, rows, expected) in cases {
            assert_eq!(policy.choose_width(inputs, rows), expected, "{name}");
        }
    }

    /// With no row holding a stored prefix the budget has no spender, so the
    /// choice takes the context step rather than any verify width.
    #[test]
    fn a_batch_of_stateless_rows_verifies_nothing() {
        let inputs = WidthStepInputs {
            every_row_scored: true,
            lost_readback: false,
            replica_rows: smallvec![2],
            draft_scores: Some(smallvec![smallvec![
                smallvec![-64.0; 5],
                smallvec![-64.0; 5],
            ]]),
            draft_score_coeffs: Some(smallvec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![0, 0]]),
        };
        let mut policy =
            AdaptiveVerifyWidth::new(&[2, 5], true, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&[cost(2, 2, 64, 1.0), cost(5, 2, 64, 1.0)]);
        assert_eq!(
            policy.next_step_width(&inputs),
            0,
            "a context step is the only width this batch can spend"
        );
    }

    /// A row holding K drafts with no stored scores lost its readback, so
    /// the choice keeps the widest width rather than rank it a certain
    /// reject and pick the cheapest rung on missing data.
    #[test]
    fn a_row_without_scores_keeps_the_widest_width() {
        let inputs = WidthStepInputs {
            every_row_scored: false,
            lost_readback: true,
            replica_rows: smallvec![2],
            draft_scores: Some(smallvec![smallvec![
                smallvec![10.0; 5],
                smallvec![-64.0; 5],
            ]]),
            draft_score_coeffs: Some(smallvec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            prior_beta: Some(-0.2),
            stored_prefix_lens: Some(smallvec![smallvec![5, 5]]),
        };
        let mut policy =
            AdaptiveVerifyWidth::new(&[1, 5], true, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&[cost(1, 2, 64, 1.0), cost(5, 2, 64, 1.0)]);
        assert_eq!(
            policy.next_step_width(&inputs),
            5,
            "the missing scores keep the widest width"
        );
        assert_eq!(
            policy.choose_width(&inputs, 2),
            (5, "unscored", 5),
            "the rule names itself"
        );
    }

    /// A score-free export carries no stored prefixes, so its choice keeps
    /// the width it priced: the spendable rule belongs to the per-row
    /// selection alone.
    #[test]
    fn a_score_free_choice_ignores_the_stored_prefixes() {
        let mut policy =
            AdaptiveVerifyWidth::new(&[2, 5], false, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&[cost(2, 4, 64, 1.2), cost(5, 4, 64, 1.0)]);
        train_zero_acceptance(&mut policy);
        assert_eq!(
            policy.next_step_width(&plain_inputs(4)),
            5,
            "equal expectations let the cheaper wide width win as before"
        );
    }

    /// A live median past the band replaces the boot cost, and the median
    /// holds inside the band against one wild sample.
    #[test]
    fn the_live_gate_fires_past_the_band_and_the_median_holds_inside_it() {
        // Width 1's live median drifts to 1.2 s, past the band; width
        // 5's own samples confirm its boot cost, so the choice flips.
        let mut policy = controller(&[cost(1, 2, 64, 0.5), cost(5, 2, 64, 1.0)]);
        train_zero_acceptance(&mut policy);
        assert_eq!(policy.next_step_width(&plain_inputs(2)), 1);
        for _ in 0..8 {
            policy.record_timing(&timing(1, 2, 1.2));
            policy.record_timing(&timing(5, 2, 1.0));
        }
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            5,
            "the drifted live median flips the effective cost"
        );

        // 0.56 s is 12 percent off the 0.5 s boot cost, inside the 15
        // percent band: the gate holds and the choice does not move.
        let mut policy = controller(&[cost(1, 2, 64, 0.5), cost(5, 2, 64, 1.0)]);
        train_zero_acceptance(&mut policy);
        for _ in 0..8 {
            policy.record_timing(&timing(1, 2, 0.56));
        }
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            1,
            "a median inside the band leaves the boot cost in force"
        );

        // Seven in-band samples and one wild one: the median stays at
        // 0.5 s, so the gate never fires.
        let mut policy = controller(&[cost(1, 2, 64, 0.5), cost(5, 2, 64, 1.0)]);
        train_zero_acceptance(&mut policy);
        for _ in 0..7 {
            policy.record_timing(&timing(1, 2, 0.5));
        }
        policy.record_timing(&timing(1, 2, 5.0));
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            1,
            "the median holds against one wild sample"
        );
    }

    /// A padded step's sample lands at the covering rung, the cell the
    /// choice probes: keyed on the raw served rows the sample would
    /// land in a cell no reader probes, the gate would never fire, and
    /// the live overlay would be dead weight on every padded step.
    #[test]
    fn a_padded_step_sample_gates_the_covering_rung() {
        // The boot rung sits at rows 4; the step serves 3 rows and pads
        // up to it. Width 1's live median drifts past the band.
        let mut policy = controller(&[cost(1, 4, 64, 0.5), cost(5, 4, 64, 1.0)]);
        train_zero_acceptance(&mut policy);
        assert_eq!(policy.next_step_width(&plain_inputs(3)), 1);
        for _ in 0..8 {
            policy.record_timing(&timing(1, 3, 1.2));
            policy.record_timing(&timing(5, 3, 1.0));
        }
        assert_eq!(
            policy.next_step_width(&plain_inputs(3)),
            5,
            "the padded step's drifted sample gates the rung cell it pads to"
        );
    }

    /// An unsampled width at a rows cell takes the gated sibling's
    /// additive correction; with no gated sibling there is no transfer.
    #[test]
    fn the_additive_transfer_corrects_an_unsampled_sibling() {
        // Untrained shares keep E(5) above E(1), so the boot costs pick
        // width 5; the transferred -0.4 s flips the choice to width 1.
        let mut policy = controller(&[cost(1, 2, 64, 0.5), cost(5, 2, 64, 1.0)]);
        assert_eq!(policy.next_step_width(&plain_inputs(2)), 5);
        for _ in 0..8 {
            policy.record_timing(&timing(5, 2, 0.6));
        }
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            1,
            "the sibling's correction transfers to the unsampled width"
        );
        // No gated sibling at the rows cell: the boot costs stand.
        let mut policy = controller(&[cost(1, 2, 64, 0.5), cost(5, 2, 64, 1.0)]);
        for _ in 0..8 {
            policy.record_timing(&timing(5, 4, 0.6));
        }
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            5,
            "a rows cell with no gated sibling keeps the boot costs"
        );
    }

    /// Three widths at one rows cell: the unsampled middle width takes the
    /// gated sibling with the most live samples, and equal counts tie to the
    /// narrower sibling.
    #[test]
    fn the_transfer_takes_the_most_sampled_gated_sibling() {
        let costs = [
            cost(1, 2, 64, 1.0),
            cost(5, 2, 64, 1.1),
            cost(7, 2, 64, 2.0),
        ];
        let mut policy =
            AdaptiveVerifyWidth::new(&[1, 5, 7], false, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&costs);
        train_zero_acceptance(&mut policy);
        // Width 7's -0.5 s correction carries 12 samples against width 1's
        // 8, so width 5 takes it and its rate beats width 1's.
        for _ in 0..8 {
            policy.record_timing(&timing(1, 2, 0.8));
        }
        for _ in 0..12 {
            policy.record_timing(&timing(7, 2, 1.5));
        }
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            5,
            "the unsampled width takes the most-sampled sibling's correction"
        );
        // Equal counts tie to the narrower sibling: width 5 takes width 1's
        // -0.2 s correction and stays behind width 1.
        let mut policy =
            AdaptiveVerifyWidth::new(&[1, 5, 7], false, AdaptiveVerifyWidthParams::default());
        policy.set_cost_table(&costs);
        train_zero_acceptance(&mut policy);
        for _ in 0..8 {
            policy.record_timing(&timing(1, 2, 0.8));
            policy.record_timing(&timing(7, 2, 1.5));
        }
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            1,
            "equal counts tie to the narrower sibling"
        );
    }

    /// A step timing whose step ran eager (captured false) collects
    /// nothing: the ring stays empty and the boot cost stands.
    #[test]
    fn an_uncaptured_step_timing_is_ignored() {
        let mut policy = controller(&[cost(1, 2, 64, 0.5), cost(5, 2, 64, 1.0)]);
        train_zero_acceptance(&mut policy);
        for _ in 0..8 {
            policy.record_timing(&engine_core::StepTiming {
                width: 1,
                rows: 2,
                captured: false,
                seconds: 5.0,
            });
        }
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            1,
            "an eager step's timing never enters the live estimate"
        );
    }

    /// The debug line names the corrected cell, its boot cost and the
    /// live estimate, and the choice's own re-derivation reads the same
    /// overlay, so the logged rates and the choice agree.
    #[test]
    fn the_debug_line_names_the_corrected_cell() {
        let mut policy = controller(&[cost(1, 2, 64, 0.5), cost(5, 2, 64, 1.0)]);
        train_zero_acceptance(&mut policy);
        // Seven samples: below the minimum, so nothing logs yet.
        for _ in 0..7 {
            policy.record_timing(&timing(1, 2, 1.2));
            policy.record_timing(&timing(5, 2, 1.0));
        }
        let quiet = engine_core::test_logs::captured_logs(tracing::Level::DEBUG, || {
            policy.record_timing(&timing(5, 2, 1.0));
        });
        assert!(
            !quiet.contains("live cost correction"),
            "an in-band sample changes no effective cost: {quiet}"
        );
        // The drifted cell's eighth sample crosses the minimum count and
        // the band, so the gate flips and the line names the cell.
        let logs = engine_core::test_logs::captured_logs(tracing::Level::DEBUG, || {
            policy.record_timing(&timing(1, 2, 1.2));
        });
        assert!(
            logs.contains("width=1") && logs.contains("rows=2") && logs.contains("gate"),
            "the correction log names the cell and the kind: {logs}"
        );
        // The choice reads the same overlay the log named.
        assert_eq!(policy.next_step_width(&plain_inputs(2)), 5);
    }

    /// One live sample of a cell: the minimum count has not been met, so
    /// the boot cost stands.
    #[test]
    fn a_cell_below_the_minimum_sample_count_keeps_the_boot_cost() {
        let mut policy = controller(&[cost(1, 2, 64, 0.5), cost(5, 2, 64, 1.0)]);
        train_zero_acceptance(&mut policy);
        for _ in 0..7 {
            policy.record_timing(&timing(1, 2, 5.0));
        }
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            1,
            "seven samples sit below the minimum count of eight"
        );
    }

    /// Eight zero-second samples at a width the boot table did not
    /// choose leave that choice unchanged: a zero reading is no live
    /// cost, so the gate must not price the cell at zero.
    #[test]
    fn a_zero_live_median_keeps_the_boot_choice() {
        // Untrained shares keep E(5) above E(1), so the boot costs pick
        // width 5; a zero median at width 1 must not flip the choice.
        let mut policy = controller(&[cost(1, 2, 64, 0.5), cost(5, 2, 64, 1.0)]);
        assert_eq!(policy.next_step_width(&plain_inputs(2)), 5);
        for _ in 0..8 {
            policy.record_timing(&timing(1, 2, 0.0));
        }
        assert_eq!(
            policy.next_step_width(&plain_inputs(2)),
            5,
            "a zero median keeps the boot cost in force"
        );
    }
}
