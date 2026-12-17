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
//! Calibrates draft scores to per-position acceptance probabilities:
//! `p_i(x) = sigmoid(omega * x + beta_i)`, one shared slope, one
//! intercept per position, fitted online from verify's labels.

use smallvec::SmallVec;
use tracing::debug;

/// Tunable knobs of the online fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpecCalibratorParams {
    /// Observe calls between Newton refits of the logistic fit.
    pub refit_interval: u32,
    /// A refit also needs this many labels in its window; a short
    /// window's Newton step is noise, so the window keeps growing.
    pub min_refit_labels: u32,
    /// Damping constant `c`: a coefficient's step shrinks by
    /// `n / (n + c)` where `n` is its label count in the refit's window.
    pub damping_labels: f64,
    /// The slope a cold fit starts and restarts from.
    pub prior_omega: f64,
    /// The intercept every position starts and restarts from.
    pub prior_beta: f64,
}

impl Default for SpecCalibratorParams {
    fn default() -> Self {
        Self {
            refit_interval: 16,
            min_refit_labels: 400,
            damping_labels: 50.0,
            prior_omega: 0.5,
            prior_beta: -0.2,
        }
    }
}

/// The online logistic fit over draft scores. See module docs.
#[derive(Clone, Debug)]
pub struct SpecCalibrator {
    params: SpecCalibratorParams,
    /// Draft positions per block (K).
    positions: usize,
    /// The shared slope omega.
    omega: f64,
    /// The per-position intercepts `beta_i`.
    beta: Vec<f64>,
    /// Accumulated gradient of the log-likelihood since the last
    /// refit: `[omega, beta_0, ..., beta_{K-1}]`.
    grad: Vec<f64>,
    /// Accumulated curvature (the negative Hessian, Fisher-style) since
    /// the last refit, `(K+1)^2` row-major.
    curvature: Vec<f64>,
    /// Labels per position since the last refit attempt; damp that
    /// position's intercept, so a few-label window barely moves it.
    window_position_labels: Vec<u64>,
    /// Observe calls since the last refit.
    steps: u32,
    /// Labels over all positions since the last refit attempt; gate the
    /// refit and damp the shared slope.
    window_labels: u64,
}

/// One step's verify results, as the calibrator consumes them.
///
/// The pairing contract: `scores` are step N's readback and
/// `accepted`/`verified` are the counts observed at step N+1 — the
/// scores a draft was proposed with pair with the counts its verify
/// produced, one step later under overlap.
/// Scores may be infinite (a very confident drafter); the fit bounds
/// them, and a NaN score's position is skipped.
pub struct Observation<'a> {
    /// The step's rows flat (`rows * K`, the contract's `[B, next_k]`
    /// readback).
    pub scores: &'a [f32],
    /// The per-row accepted counts of the step after the scores.
    pub accepted: &'a [u32],
    /// The drafts each row verified: the step's width, or the row's own
    /// length on a per-row step.
    pub verified: &'a [u32],
}

impl SpecCalibrator {
    /// A cold fit at the params' prior.
    #[must_use]
    pub fn new(positions: usize, params: SpecCalibratorParams) -> Self {
        assert!(positions > 0, "a draft block has at least one position");
        // A -0.0 prior flips bit patterns under the zero-label
        // zero-add and would silently disable the censored lift.
        debug_assert!(
            params.prior_beta.to_bits() != (-0.0f64).to_bits(),
            "prior_beta must not be negative zero"
        );
        let n = positions + 1;
        Self {
            params: SpecCalibratorParams {
                refit_interval: params.refit_interval.max(1),
                ..params
            },
            positions,
            omega: params.prior_omega,
            beta: vec![params.prior_beta; positions],
            grad: vec![0.0; n],
            curvature: vec![0.0; n * n],
            window_position_labels: vec![0; positions],
            steps: 0,
            window_labels: 0,
        }
    }

    /// Feed one step's verify results. See [`Observation`] for the
    /// pairing contract.
    pub fn observe(&mut self, step: &Observation<'_>) {
        let Observation {
            scores,
            accepted,
            verified,
        } = *step;
        let positions = self.positions;
        debug_assert_eq!(scores.len(), accepted.len() * positions);
        debug_assert_eq!(accepted.len(), verified.len());
        let coeff_count = positions + 1;
        for (row, (&row_accepted, &row_verified)) in
            accepted.iter().zip(verified.iter()).enumerate()
        {
            for position in 0..positions {
                let Some(accept) = position_label(row_accepted, row_verified, position) else {
                    continue;
                };
                let score = bounded_score(scores[row * positions + position]);
                if score.is_nan() {
                    continue;
                }
                let probability = sigmoid(self.omega * score + self.beta[position]);
                let residual = if accept {
                    1.0 - probability
                } else {
                    -probability
                };
                let weight = probability * (1.0 - probability);
                self.grad[0] += residual * score;
                self.grad[1 + position] += residual;
                self.curvature[0] += weight * score * score;
                self.curvature[1 + position] += weight * score;
                self.curvature[(1 + position) * coeff_count] += weight * score;
                self.curvature[(1 + position) * coeff_count + 1 + position] += weight;
                self.window_position_labels[position] += 1;
                self.window_labels += 1;
            }
        }
        self.steps += 1;
        if self.steps >= self.params.refit_interval
            && self.window_labels >= u64::from(self.params.min_refit_labels)
        {
            self.steps = 0;
            self.refit();
            self.grad.fill(0.0);
            self.curvature.fill(0.0);
            self.window_position_labels.fill(0);
            self.window_labels = 0;
        }
    }

    /// The current fit as the graph's coefficient input:
    /// `[omega, beta_0, ..., beta_{K-1}]`, float32.
    #[must_use]
    pub fn coeffs(&self) -> SmallVec<[f32; 8]> {
        let mut coeffs = SmallVec::with_capacity(self.positions + 1);
        coeffs.push(graph_f32(self.omega));
        coeffs.extend(self.beta.iter().map(|&intercept| graph_f32(intercept)));
        coeffs
    }

    /// The prior intercept as the graph's float32 input: the mark a
    /// never-labeled position's survival lift reads.
    #[must_use]
    pub fn prior_beta(&self) -> f32 {
        graph_f32(self.params.prior_beta)
    }

    /// One damped Newton step from the window's sums, then the caller
    /// resets them. Each coefficient is damped by its own window's label
    /// count, so a window with a few labels at a position cannot sink its
    /// intercept. A step is bounded and an out-of-range fit restarts cold.
    fn refit(&mut self) {
        // A saturated window's Fisher matrix is zero: the ridge would
        // set the step, so the fit restarts cold instead.
        if self.window_labels > 0 && self.mean_fisher_weight() < 1e-6 {
            debug!(
                omega = self.omega,
                "spec score calibrator restarts cold: window saturated"
            );
            self.clear_fit();
            return;
        }
        let coeff_count = self.positions + 1;
        // A tiny ridge keeps never-labeled coefficients solvable at 0.
        let mut hessian = self.curvature.clone();
        for index in 0..coeff_count {
            hessian[index * coeff_count + index] += 1e-9;
        }
        let Some(step) = solve(&hessian, &self.grad) else {
            return;
        };
        for (index, delta) in step.iter().enumerate() {
            let labels = if index == 0 {
                self.window_labels
            } else {
                self.window_position_labels[index - 1]
            };
            let labels =
                crate::adaptive_width::count_f64(usize::try_from(labels).unwrap_or(usize::MAX));
            // A coefficient with no labels has no information; the
            // ratio would be 0/0 when c is 0.
            let damping = if labels == 0.0 {
                0.0
            } else {
                labels / (labels + self.params.damping_labels)
            };
            // A window of few rows is often separable, where Newton steps grow
            // without bound; the clamp bounds each refit.
            let delta = (delta * damping).clamp(-MAX_REFIT_STEP, MAX_REFIT_STEP);
            if index == 0 {
                // A negative slope would rank low scores above high ones.
                if self.omega + delta >= 0.0 {
                    self.omega += delta;
                }
            } else {
                self.beta[index - 1] += delta;
            }
        }
        if !self.omega.is_finite()
            || self.omega.abs() > COEFF_LIMIT
            || self
                .beta
                .iter()
                .any(|&intercept| !intercept.is_finite() || intercept.abs() > COEFF_LIMIT)
        {
            debug!(
                omega = self.omega,
                "spec score calibrator restarts cold: fit out of range"
            );
            self.clear_fit();
            return;
        }
        debug!(omega = self.omega, beta = ?self.beta, "spec score calibrator refit");
    }

    /// Mean Fisher weight of the window's labels: the diagonal beta
    /// curvatures over the window's label count.
    fn mean_fisher_weight(&self) -> f64 {
        let coeff_count = self.positions + 1;
        let beta_curvature = (0..self.positions)
            .map(|position| self.curvature[(1 + position) * coeff_count + 1 + position])
            .sum::<f64>();
        let labels = crate::adaptive_width::count_f64(
            usize::try_from(self.window_labels).unwrap_or(usize::MAX),
        );
        beta_curvature / labels
    }

    /// Back to the prior, with every window sum cleared.
    fn clear_fit(&mut self) {
        self.omega = self.params.prior_omega;
        self.beta.fill(self.params.prior_beta);
        self.grad.fill(0.0);
        self.curvature.fill(0.0);
        self.window_position_labels.fill(0);
        self.steps = 0;
        self.window_labels = 0;
    }
}

/// The label for position `i` of a row that verified `verified` drafts
/// and accepted `accepted`: accept when the row accepted past `i`,
/// reject at the row's first reject, unlabeled after it or beyond what
/// the row verified (a row that accepted all it verified at
/// `verified < K` labels no reject).
fn position_label(accepted: u32, verified: u32, position: usize) -> Option<bool> {
    let (row_accepted, row_verified) = (accepted as usize, verified as usize);
    if position >= row_verified {
        None
    } else if row_accepted > position {
        Some(true)
    } else if row_accepted == position {
        Some(false)
    } else {
        None
    }
}

/// Survival of the draft at position i: the probability it is accepted,
/// `prod_{j<=i} p_j` with `p_j = sigmoid(coeffs[0] * x_j +
/// coeffs[1 + j])`. The values are decreasing in i, so a budget that
/// keeps the highest-survival positions keeps a per-row prefix.
///
/// A position whose intercept still equals `prior_beta` has never been
/// labeled; there the score is its only evidence, so the factor takes
/// the score's own logit when it is the more confident one. The lift
/// is a value estimate only: the graph ranks slots on
/// [`raw_survival_from_coeffs`].
pub fn survival_from_coeffs(scores_row: &[f32], coeffs: &[f32], prior_beta: f32, out: &mut [f32]) {
    survival_with_lift(scores_row, coeffs, Some(prior_beta), out);
}

/// Survival on the raw coefficients, the quantity the graph's in-graph
/// slot selection ranks.
pub fn raw_survival_from_coeffs(scores_row: &[f32], coeffs: &[f32], out: &mut [f32]) {
    survival_with_lift(scores_row, coeffs, None, out);
}

fn survival_with_lift(
    scores_row: &[f32],
    coeffs: &[f32],
    prior_beta: Option<f32>,
    out: &mut [f32],
) {
    debug_assert!(coeffs.len() > out.len());
    debug_assert!(scores_row.len() >= out.len());
    let mut survival = 1.0f32;
    for (position, slot) in out.iter_mut().enumerate() {
        // The graph's clamp maps a NaN score to the low bound; the
        // survival must rank it there, not as NaN.
        let x = survival_score(scores_row[position]);
        let mut logit = f64::from(coeffs[0]) * x + f64::from(coeffs[1 + position]);
        // A never-labeled position sits at the prior bit-exactly; the
        // max keeps the imputation one-sided.
        if prior_beta.is_some_and(|prior| coeffs[1 + position].to_bits() == prior.to_bits()) {
            logit = logit.max(x);
        }
        survival *= graph_f32(sigmoid(logit));
        *slot = survival;
    }
}

/// Past this magnitude the logistic saturates in float32, so the bound
/// loses no rank and keeps an infinite score out of the fit.
pub const SCORE_LIMIT: f32 = 64.0;
/// The most one refit may move one coefficient; a separable window's
/// Newton step grows without bound.
const MAX_REFIT_STEP: f64 = 4.0;
/// Past this magnitude the survival ranking falls below f32 resolution.
const COEFF_LIMIT: f64 = 16.0;

const SCORE_LIMIT_F64: f64 = SCORE_LIMIT as f64;

/// A score clamped to `SCORE_LIMIT`; a NaN stays NaN, so the fit can
/// skip it.
fn bounded_score(score: f32) -> f64 {
    f64::from(score).clamp(-SCORE_LIMIT_F64, SCORE_LIMIT_F64)
}

/// A score clamped to `SCORE_LIMIT` the way the graph's clamp does: a
/// NaN reads as the low bound.
fn survival_score(score: f32) -> f64 {
    if score.is_nan() {
        -SCORE_LIMIT_F64
    } else {
        bounded_score(score)
    }
}

/// A fit value narrowed for the graph input, which is float32.
#[allow(clippy::cast_possible_truncation)] // The graph input is f32.
fn graph_f32(value: f64) -> f32 {
    value as f32
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// Solves `matrix * solution = rhs` for a small dense system, `None` on
/// a vanishing pivot. `matrix` is `rhs.len()` squared, row-major.
fn solve(matrix: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
    let size = rhs.len();
    debug_assert_eq!(matrix.len(), size * size);
    let mut system = matrix.to_vec();
    let mut rhs_work = rhs.to_vec();
    for col in 0..size {
        // Partial pivoting keeps the elimination stable.
        let pivot = (col..size).max_by(|&candidate, &other| {
            system[candidate * size + col]
                .abs()
                .total_cmp(&system[other * size + col].abs())
        })?;
        if system[pivot * size + col].abs() < 1e-12 {
            return None;
        }
        for index in 0..size {
            system.swap(col * size + index, pivot * size + index);
        }
        rhs_work.swap(col, pivot);
        for row in (col + 1)..size {
            let factor = system[row * size + col] / system[col * size + col];
            if factor != 0.0 {
                for index in col..size {
                    system[row * size + index] -= factor * system[col * size + index];
                }
                rhs_work[row] -= factor * rhs_work[col];
            }
        }
    }
    let mut solution = vec![0.0; size];
    for row in (0..size).rev() {
        let mut sum = rhs_work[row];
        for index in (row + 1)..size {
            sum -= system[row * size + index] * solution[index];
        }
        solution[row] = sum / system[row * size + row];
    }
    Some(solution)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Seeded xorshift, the controller test module's pattern: every
    /// test asserts a property, not a fixed sequence.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        #[allow(clippy::cast_precision_loss)] // Test RNG.
        fn unit(&mut self) -> f64 {
            let bits = (self.next() >> 11) as f64;
            bits / (1u64 << 53) as f64
        }

        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.unit()
        }
    }

    /// Feeds the rows in sixteen-row calls, like decode steps.
    fn observe_rows_in_decode_steps(
        cal: &mut SpecCalibrator,
        positions: usize,
        scores: &[f32],
        accepted: &[u32],
        verified: &[u32],
    ) {
        for start in (0..accepted.len()).step_by(16) {
            let end = (start + 16).min(accepted.len());
            cal.observe(&Observation {
                scores: &scores[start * positions..end * positions],
                accepted: &accepted[start..end],
                verified: &verified[start..end],
            });
        }
    }

    /// The recovered map must land back on the true one within the
    /// tolerances both fit tests share.
    fn assert_coeffs_recover_the_map(coeffs: &[f32], omega: f64, beta: &[f64]) {
        let omega_hat = f64::from(coeffs[0]);
        assert!(
            (omega_hat - omega).abs() < 0.35,
            "omega_hat {omega_hat} vs {omega}"
        );
        for (position, beta_hat) in coeffs[1..].iter().enumerate() {
            let beta_hat = f64::from(*beta_hat);
            assert!(
                (beta_hat - beta[position]).abs() < 0.5,
                "beta[{position}] {beta_hat} vs {}",
                beta[position]
            );
        }
    }

    #[test]
    fn fit_recovers_a_known_logistic_map() {
        // Rows walk the block with the true probabilities, so later
        // positions see censored labels.
        let positions = 5;
        let omega = 1.5;
        let beta: Vec<f64> = [0.8f64, 0.75, 0.7, 0.65, 0.6]
            .iter()
            .map(|&p| (p / (1.0 - p)).ln())
            .collect();
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut cal = SpecCalibrator::new(
            positions,
            SpecCalibratorParams {
                refit_interval: 32,
                ..SpecCalibratorParams::default()
            },
        );
        let rows = 6000;
        let mut scores = vec![0.0f32; rows * positions];
        let mut accepted = vec![0u32; rows];
        #[allow(clippy::cast_possible_truncation)] // usize fits u32 here.
        let verified = vec![positions as u32; rows];
        for row in 0..rows {
            let mut row_accepted = 0u32;
            for position in 0..positions {
                #[allow(clippy::cast_possible_truncation)] // The scores are f32.
                let score = rng.range(-3.0, 3.0) as f32;
                scores[row * positions + position] = score;
                let probability = sigmoid(omega * f64::from(score) + beta[position]);
                if rng.unit() < probability {
                    row_accepted += 1;
                } else {
                    break;
                }
            }
            accepted[row] = row_accepted;
        }
        observe_rows_in_decode_steps(&mut cal, positions, &scores, &accepted, &verified);
        assert_coeffs_recover_the_map(&cal.coeffs(), omega, &beta);
    }

    /// Under per-row verify the extent itself is chosen by score, so the
    /// labels are censored by the same signal the fit regresses on; the
    /// recovered map must stay unbiased by that selection.
    #[test]
    fn fit_recovers_the_map_under_per_row_verify_extents() {
        // The same true map as `fit_recovers_a_known_logistic_map`.
        let positions = 5;
        let omega = 1.5;
        let beta: Vec<f64> = [0.8f64, 0.75, 0.7, 0.65, 0.6]
            .iter()
            .map(|&p| (p / (1.0 - p)).ln())
            .collect();
        let mut rng = Rng(0x0DD_BA11_5EED_C0DE);
        let mut cal = SpecCalibrator::new(
            positions,
            SpecCalibratorParams {
                refit_interval: 256,
                ..SpecCalibratorParams::default()
            },
        );
        // The fit's noise follows the labels per refit window, and the score-chosen
        // extents thin the deep positions, so a longer window keeps them inside tolerances.
        let rows = 32_000;
        let mut scores = vec![0.0f32; rows * positions];
        let mut accepted = vec![0u32; rows];
        let mut verified = vec![0u32; rows];
        for row in 0..rows {
            let threshold = rng.range(-3.0, 3.0);
            for position in 0..positions {
                #[allow(clippy::cast_possible_truncation)] // The scores are f32.
                let score = rng.range(-3.0, 3.0) as f32;
                scores[row * positions + position] = score;
            }
            let score_at = |position: usize| f64::from(scores[row * positions + position]);
            // The extent the per-row budget would pick: the leading run of
            // positions whose score clears the row's threshold.
            let mut extent = 0usize;
            while extent < positions && score_at(extent) > threshold {
                extent += 1;
            }
            let mut row_accepted = 0u32;
            for (position, bias) in beta.iter().copied().enumerate().take(extent) {
                let probability = sigmoid(omega * score_at(position) + bias);
                if rng.unit() < probability {
                    row_accepted += 1;
                } else {
                    break;
                }
            }
            accepted[row] = row_accepted;
            #[allow(clippy::cast_possible_truncation)] // usize fits u32 here.
            let row_verified = extent as u32;
            verified[row] = row_verified;
        }
        observe_rows_in_decode_steps(&mut cal, positions, &scores, &accepted, &verified);
        assert_coeffs_recover_the_map(&cal.coeffs(), omega, &beta);
    }

    #[test]
    fn damping_keeps_a_few_label_position_near_the_prior() {
        // Most rows reject at position 0, so the deep positions see few
        // labels: damped they stay near the prior, undamped they move.
        let positions = 5;
        let mut scores = vec![0.0f32; 303 * positions];
        let mut accepted = vec![0u32; 303];
        #[allow(clippy::cast_possible_truncation)] // usize fits u32 here.
        let verified = vec![positions as u32; 303];
        for row in 0..300 {
            for position in 0..positions {
                scores[row * positions + position] = -3.0;
            }
            accepted[row] = 0;
        }
        #[allow(clippy::cast_possible_truncation)] // usize fits u32 here.
        let full_block = positions as u32;
        for (walked, row) in (300..303).enumerate() {
            for position in 0..positions {
                #[allow(clippy::cast_precision_loss)] // usize fits f32 here.
                let rising = (2 + walked + position) as f32;
                scores[row * positions + position] = rising;
            }
            accepted[row] = full_block;
        }
        let run = |damping: f64| {
            let mut cal = SpecCalibrator::new(
                positions,
                SpecCalibratorParams {
                    refit_interval: 1,
                    min_refit_labels: 1,
                    damping_labels: damping,
                    ..SpecCalibratorParams::default()
                },
            );
            cal.observe(&Observation {
                scores: &scores,
                accepted: &accepted,
                verified: &verified,
            });
            cal.coeffs()
        };
        let prior = f64::from(graph_f32(SpecCalibratorParams::default().prior_beta));
        let damped = run(50.0);
        let free = run(0.0);
        for position in 1..positions {
            let free_step = f64::from(free[1 + position]) - prior;
            let damped_step = f64::from(damped[1 + position]) - prior;
            assert!(
                free_step.abs() > 0.1,
                "free beta[{position}] step {free_step} should follow its 3 labels"
            );
            assert!(
                damped_step.abs() < 0.3,
                "damped beta[{position}] step {damped_step} should stay near the prior"
            );
            // Damping scales the same Newton step by n / (n + c).
            let damped_share = 3.0 / 53.0;
            let ratio = damped_step / free_step;
            assert!(
                (ratio - damped_share).abs() < 1e-3,
                "beta[{position}] ratio {ratio} vs {damped_share} (3 labels, c = 50)"
            );
        }
    }

    #[test]
    fn survival_is_monotone_in_position() {
        let coeffs = [0.5f32, -1.0, -1.2, -1.4, -1.6, -1.8];
        let scores = [0.3f32, -0.2, 0.1, 0.4, -0.1];
        let mut survival = [0.0f32; 5];
        survival_from_coeffs(&scores, &coeffs, -0.2, &mut survival);
        // out[0] is p_0 itself, not the empty product.
        let p0 = sigmoid(f64::from(coeffs[0]) * f64::from(scores[0]) + f64::from(coeffs[1]));
        assert!((f64::from(survival[0]) - p0).abs() < 1e-6);
        for position in 1..5 {
            assert!(
                survival[position] <= survival[position - 1] + 1e-6,
                "survival rose at {position}"
            );
        }
    }

    #[test]
    fn expected_accepted_matches_the_reach_sum() {
        // A(k) = sum_{i<k} prod_{j<=i} p_j must equal the independent
        // form sum_{m=1..k} P(accepted >= m), P = prod_{j<m} p_j.
        let coeffs = [0.7f32, -0.3, -0.5, -0.9, -1.1, -1.3];
        let scores = [0.2f32, -0.4, 0.6, 0.1, -0.2];
        let mut survival = [0.0f32; 5];
        survival_from_coeffs(&scores, &coeffs, -0.2, &mut survival);
        for width in 0..=5usize {
            let expected = crate::spec_budget::expected_accepted(&survival, 1, 5, width);
            let mut reach = 1.0f64;
            let mut brute = 0.0f64;
            for reach_count in 1..=width {
                let probability = sigmoid(
                    f64::from(coeffs[0]) * f64::from(scores[reach_count - 1])
                        + f64::from(coeffs[reach_count]),
                );
                reach *= probability;
                brute += reach;
            }
            assert!(
                (expected - brute).abs() < 1e-5,
                "width {width}: {expected} vs {brute}"
            );
        }
    }

    #[test]
    fn labels_follow_the_first_reject() {
        // accepted = 0: position 0 rejects, the rest are unlabeled.
        assert_eq!(position_label(0, 5, 0), Some(false));
        assert_eq!(position_label(0, 5, 1), None);
        // accepted = 2: accept, accept, reject, then unlabeled.
        assert_eq!(position_label(2, 5, 0), Some(true));
        assert_eq!(position_label(2, 5, 1), Some(true));
        assert_eq!(position_label(2, 5, 2), Some(false));
        assert_eq!(position_label(2, 5, 3), None);
        // A full block accepts everywhere.
        assert_eq!(position_label(5, 5, 4), Some(true));
        // A row that accepted all it verified at k_r < K labels no
        // phantom reject at or past k_r.
        assert_eq!(position_label(3, 3, 2), Some(true));
        assert_eq!(position_label(3, 3, 3), None);
        assert_eq!(position_label(3, 3, 4), None);
    }

    #[test]
    fn zero_labels_stay_finite_without_damping() {
        // c = 0 with positions that never label: the damping ratio
        // would be 0/0; the guard keeps the coefficients finite.
        let mut cal = SpecCalibrator::new(
            3,
            SpecCalibratorParams {
                refit_interval: 1,
                min_refit_labels: 1,
                damping_labels: 0.0,
                ..SpecCalibratorParams::default()
            },
        );
        // The row rejects at position 0, so positions 1 and 2 never
        // label.
        cal.observe(&Observation {
            scores: &[1.0, 1.0, 1.0],
            accepted: &[0],
            verified: &[3],
        });
        assert!(cal.coeffs().iter().all(|coeff| coeff.is_finite()));
    }

    /// The censoring test's premise: a position no window ever labels
    /// keeps its intercept bit-equal to the prior across refits, so
    /// reading censoring off the coefficients is exact.
    #[test]
    fn never_labeled_positions_stay_bit_equal_to_the_prior() {
        for damping in [50.0f64, 0.0] {
            let mut cal = SpecCalibrator::new(
                3,
                SpecCalibratorParams {
                    refit_interval: 1,
                    min_refit_labels: 1,
                    damping_labels: damping,
                    ..SpecCalibratorParams::default()
                },
            );
            // Every row rejects at position 0: positions 1 and 2 never
            // label, while each observe still refits on position 0.
            for _ in 0..5 {
                cal.observe(&Observation {
                    scores: &[1.0, 1.0, 1.0],
                    accepted: &[0],
                    verified: &[3],
                });
            }
            let prior = graph_f32(SpecCalibratorParams::default().prior_beta);
            for position in 1..3 {
                assert_eq!(
                    cal.coeffs()[1 + position].to_bits(),
                    prior.to_bits(),
                    "damping {damping}: position {position} left the prior"
                );
            }
        }
    }

    #[test]
    #[allow(clippy::cast_possible_truncation)] // The scores are f32.
    fn an_infinite_score_keeps_the_fit_finite() {
        // A cold fit multiplies an infinite score into NaN gradients;
        // the bound keeps every refit finite.
        let positions = 3;
        let rows = 32;
        let mut rng = Rng(0x0B0F_1E2D_3C4B_5A69);
        let mut scores = vec![0.0f32; rows * positions];
        for slot in &mut scores {
            *slot = rng.range(-3.0, 3.0) as f32;
        }
        scores[0] = f32::INFINITY;
        scores[4] = f32::NEG_INFINITY;
        scores[7] = f32::INFINITY;
        let mut accepted = vec![0u32; rows];
        let mut verified = vec![0u32; rows];
        #[allow(clippy::cast_possible_truncation)] // usize fits u32 here.
        let block = positions as u32;
        for row in 0..rows {
            let mut row_accepted = 0u32;
            for position in 0..positions {
                let probability = sigmoid(f64::from(scores[row * positions + position]));
                if rng.unit() < probability {
                    row_accepted += 1;
                } else {
                    break;
                }
            }
            accepted[row] = row_accepted;
            verified[row] = block;
        }
        let mut cal = SpecCalibrator::new(
            positions,
            SpecCalibratorParams {
                refit_interval: 4,
                ..SpecCalibratorParams::default()
            },
        );
        for start in (0..rows).step_by(8) {
            let end = (start + 8).min(rows);
            cal.observe(&Observation {
                scores: &scores[start * positions..end * positions],
                accepted: &accepted[start..end],
                verified: &verified[start..end],
            });
        }
        assert!(cal.coeffs().iter().all(|coeff| coeff.is_finite()));
    }

    #[test]
    fn survival_bounds_an_infinite_score() {
        // omega 0: the raw product 0 * inf is NaN; the bound keeps the
        // survival finite and monotone.
        let coeffs = [0.0f32, -0.5, -1.0, -1.5];
        let scores = [f32::INFINITY, 0.5, -0.5, 1.0];
        let mut survival = [0.0f32; 3];
        survival_from_coeffs(&scores, &coeffs, -0.2, &mut survival);
        for (position, &value) in survival.iter().enumerate() {
            assert!(
                (0.0..=1.0).contains(&value),
                "survival[{position}] {value} outside [0, 1]"
            );
            if position > 0 {
                assert!(
                    survival[position] <= survival[position - 1],
                    "survival rose at {position}"
                );
            }
        }
    }

    #[test]
    fn a_nan_score_adds_no_label() {
        // A NaN score carries no information, so its position must
        // stay unlabeled.
        let mut cal = SpecCalibrator::new(
            2,
            SpecCalibratorParams {
                refit_interval: 1,
                ..SpecCalibratorParams::default()
            },
        );
        cal.observe(&Observation {
            scores: &[f32::NAN, 1.0],
            accepted: &[2],
            verified: &[2],
        });
        assert_eq!(cal.window_position_labels, vec![0, 1]);
        assert_eq!(cal.window_labels, 1);
    }

    #[test]
    fn a_nan_score_ranks_as_the_lower_bound() {
        // The graph's clamp maps a NaN score to the low bound, so the
        // host survival must rank it there, not as NaN.
        let coeffs = [1.0f32, -0.5, -1.0, -1.5];
        let mut nan_row = [0.0f32; 3];
        survival_from_coeffs(&[f32::NAN, f32::NAN, f32::NAN], &coeffs, -0.2, &mut nan_row);
        let mut bound_row = [0.0f32; 3];
        survival_from_coeffs(&[-SCORE_LIMIT; 3], &coeffs, -0.2, &mut bound_row);
        assert_eq!(nan_row, bound_row);
        assert!(nan_row.iter().all(|value| value.is_finite()));
    }

    /// The lift reads the score through the low-bound clamp, so a NaN row
    /// cannot poison the max.
    #[test]
    fn a_nan_score_stays_at_the_low_bound_under_the_lift() {
        let prior_beta = -0.2f32;
        let coeffs = [1.0f32, prior_beta, prior_beta, prior_beta];
        let mut nan_row = [0.0f32; 3];
        survival_from_coeffs(&[f32::NAN; 3], &coeffs, prior_beta, &mut nan_row);
        let mut bound_row = [0.0f32; 3];
        survival_from_coeffs(&[-SCORE_LIMIT; 3], &coeffs, prior_beta, &mut bound_row);
        assert_eq!(nan_row, bound_row);
        assert!(nan_row.iter().all(|value| value.is_finite()));
    }

    /// The lift is one-sided: at a censored position the score can only
    /// raise the factor above the prior-based value, never lower it, and
    /// a NaN score reads through the low-bound clamp, not as NaN.
    #[test]
    fn a_censored_position_never_lowers_the_factor() {
        let prior_beta = -0.2f32;
        let coeffs = [0.5f32, prior_beta, prior_beta, prior_beta];
        for score in [-10.0f32, -3.0, -0.5, 0.0, 1.0, 4.0, 10.0] {
            let scores = [score; 3];
            let mut lifted = [0.0f32; 3];
            survival_from_coeffs(&scores, &coeffs, prior_beta, &mut lifted);
            // A prior no intercept matches turns the lift off, which is
            // the prior-based value.
            let mut raw = [0.0f32; 3];
            survival_from_coeffs(&scores, &coeffs, 1.0, &mut raw);
            for (position, (&lifted, &prior_based)) in lifted.iter().zip(raw.iter()).enumerate() {
                assert!(
                    lifted >= prior_based,
                    "score {score}: survival[{position}] {lifted} below the prior-based \
                     {prior_based}"
                );
            }
            // A low score sits below the prior logit, so the factor
            // keeps the prior-based value exactly.
            if score <= -0.4 {
                assert_eq!(lifted, raw, "score {score} must not move the factor");
            }
        }
        // A NaN score reads through the low-bound clamp, so the lift's max
        // cannot poison it either.
        let coeffs = [1.0f32, prior_beta, prior_beta, prior_beta];
        let mut nan_row = [0.0f32; 3];
        survival_from_coeffs(&[f32::NAN; 3], &coeffs, prior_beta, &mut nan_row);
        let mut bound_row = [0.0f32; 3];
        survival_from_coeffs(&[-SCORE_LIMIT; 3], &coeffs, prior_beta, &mut bound_row);
        assert_eq!(nan_row, bound_row);
        assert!(nan_row.iter().all(|value| value.is_finite()));
    }

    /// The lift is censored-only: a position whose intercept moved off
    /// the prior keeps the fit's factor whatever the score says.
    #[test]
    fn a_labeled_position_is_untouched_by_the_lift() {
        let prior_beta = -0.2f32;
        // Position 0 labeled (intercept 0.4), position 1 censored.
        let coeffs = [0.5f32, 0.4, prior_beta];
        let scores = [3.0f32, 3.0];
        let mut lifted = [0.0f32; 2];
        survival_from_coeffs(&scores, &coeffs, prior_beta, &mut lifted);
        let mut raw = [0.0f32; 2];
        survival_from_coeffs(&scores, &coeffs, 1.0, &mut raw);
        assert_eq!(
            lifted[0], raw[0],
            "the labeled position keeps the fit's factor"
        );
        assert!(
            lifted[1] > raw[1],
            "the censored position lifts: {} vs {}",
            lifted[1],
            raw[1]
        );
    }

    /// A draining batch's late windows are separable, where the
    /// unbounded Newton step runs away; the fit must stay bounded.
    #[test]
    #[allow(clippy::cast_possible_truncation)] // The scores are f32.
    fn a_draining_batch_keeps_the_fit_bounded() {
        let positions = 7;
        let mut rng = Rng(0x5EED_1D5C_0FF5_0DD5);
        let mut cal = SpecCalibrator::new(positions, SpecCalibratorParams::default());
        let limit = COEFF_LIMIT as f32;
        let mut step = 0;
        for (rows, steps) in [(64, 1500), (4, 1000), (1, 1500)] {
            for _ in 0..steps {
                let mut scores = vec![0.0f32; rows * positions];
                let mut accepted = vec![0u32; rows];
                for row in 0..rows {
                    let mut row_accepted = 0u32;
                    for position in 0..positions {
                        let score = rng.range(-4.0, 4.0);
                        scores[row * positions + position] = score as f32;
                        if rng.unit() < sigmoid(0.5 * score + 1.0) {
                            row_accepted += 1;
                        } else {
                            break;
                        }
                    }
                    accepted[row] = row_accepted;
                }
                let verified = vec![positions as u32; rows];
                cal.observe(&Observation {
                    scores: &scores,
                    accepted: &accepted,
                    verified: &verified,
                });
                step += 1;
                for (index, &coeff) in cal.coeffs().iter().enumerate() {
                    assert!(
                        coeff.is_finite() && coeff.abs() <= limit,
                        "step {step}: coeff[{index}] {coeff} left the useful range"
                    );
                }
            }
            if rows == 64 {
                let omega_hat = f64::from(cal.coeffs()[0]);
                assert!(
                    (omega_hat - 0.5).abs() < 0.35,
                    "the guard must not stop a healthy fit: omega_hat {omega_hat} vs 0.5"
                );
            }
        }
    }

    #[test]
    fn an_out_of_range_fit_restarts_cold() {
        for broken in [1.0e6, f64::NAN] {
            let mut cal = SpecCalibrator::new(
                2,
                SpecCalibratorParams {
                    refit_interval: 1,
                    min_refit_labels: 1,
                    ..SpecCalibratorParams::default()
                },
            );
            cal.omega = broken;
            cal.observe(&Observation {
                scores: &[1.0, 1.0],
                accepted: &[2],
                verified: &[2],
            });
            assert_eq!(
                cal.coeffs(),
                SpecCalibrator::new(2, SpecCalibratorParams::default()).coeffs(),
                "omega {broken}: the out-of-range fit must restart at the prior"
            );
            assert_eq!(cal.window_labels, 0);
        }
    }

    /// A tapped stream's steps, as the fixture stores them: each row
    /// `[accepted, verified, [K scores]]`, one step per observe call.
    struct Fixture {
        positions: usize,
        accepted: Vec<Vec<u32>>,
        verified: Vec<Vec<u32>>,
        scores: Vec<Vec<f32>>,
    }

    impl Fixture {
        /// Parses a tap fixture (`{"source", "positions", "steps"}`).
        #[allow(clippy::cast_possible_truncation)] // The fixture's counts fit u32.
        fn parse(json: &str) -> Self {
            let value: serde_json::Value =
                serde_json::from_str(json).expect("the fixture is valid JSON");
            let positions = value["positions"].as_u64().expect("positions") as usize;
            assert_eq!(positions, 7, "both taps hold K = 7");
            let mut accepted = Vec::new();
            let mut verified = Vec::new();
            let mut scores = Vec::new();
            for step in value["steps"].as_array().expect("steps") {
                let mut step_accepted = Vec::new();
                let mut step_verified = Vec::new();
                let mut step_scores = Vec::new();
                for row in step.as_array().expect("a step's rows") {
                    let row = row.as_array().expect("a row");
                    step_accepted.push(row[0].as_u64().expect("accepted") as u32);
                    #[allow(clippy::cast_possible_truncation)] // The fixture's counts fit u32.
                    let verified = row[1].as_u64().expect("verified") as u32;
                    step_verified.push(verified);
                    let verified = verified as usize;
                    // A per-row step stores only the row's own scores;
                    // the flat contract wants K per row, so the tail
                    // past the row's length pads with the low bound.
                    for position in 0..positions {
                        let score = if position < verified {
                            row[2].as_array().expect("the row's scores")[position]
                                .as_f64()
                                .expect("a score")
                        } else {
                            -f64::from(SCORE_LIMIT)
                        };
                        // The fit consumes f32 scores; the fixture's 4
                        // decimals round-trip through f32 exactly.
                        #[allow(clippy::cast_possible_truncation)] // The scores are f32.
                        let score = score as f32;
                        step_scores.push(score);
                    }
                }
                accepted.push(step_accepted);
                verified.push(step_verified);
                scores.push(step_scores);
            }
            Self {
                positions,
                accepted,
                verified,
                scores,
            }
        }
    }
    /// The omega after each refit, recorded by a test-only wrapper
    /// around the real `observe` loop.
    fn replay_omega_trace(fixture: &Fixture, params: SpecCalibratorParams) -> Vec<f64> {
        let mut cal = SpecCalibrator::new(fixture.positions, params);
        let mut trace = Vec::new();
        for step in 0..fixture.accepted.len() {
            let before = cal.omega;
            cal.observe(&Observation {
                scores: &fixture.scores[step],
                accepted: &fixture.accepted[step],
                verified: &fixture.verified[step],
            });
            if cal.omega.total_cmp(&before).is_ne() {
                trace.push(cal.omega);
            }
        }
        trace
    }

    const CODING_FIXTURE: &str = include_str!("../tests/fixtures/calibrator_tap_coding_tail.json");
    const INSTRUCT_FIXTURE: &str =
        include_str!("../tests/fixtures/calibrator_tap_instruct_c64.json");

    /// The coding tap's drained tail: every gated refit keeps omega
    /// positive.
    #[test]
    fn the_coding_tail_keeps_every_refit_positive() {
        let fixture = Fixture::parse(CODING_FIXTURE);
        let trace = replay_omega_trace(&fixture, SpecCalibratorParams::default());
        assert!(!trace.is_empty(), "the gated windows refit");
        assert!(
            trace.iter().all(|&omega| omega > 0.0),
            "every refit keeps omega positive: {trace:?}"
        );
    }

    /// The same tail ungated (one label per refit): short windows' noisy
    /// Newton steps push omega down, and the slope guard holds it at zero
    /// or above.
    #[test]
    fn the_coding_tail_without_the_label_gate_stays_non_negative() {
        let fixture = Fixture::parse(CODING_FIXTURE);
        let trace = replay_omega_trace(
            &fixture,
            SpecCalibratorParams {
                min_refit_labels: 1,
                ..SpecCalibratorParams::default()
            },
        );
        assert!(trace.len() > 5, "the ungated replay refits every window");
        assert!(
            trace.iter().all(|&omega| omega >= 0.0),
            "the slope guard keeps omega non-negative: {trace:?}"
        );
    }

    /// The instruct tap's healthy windows: the gate never binds, so the
    /// trace equals the ungated fit exactly.
    #[test]
    fn the_instruct_stream_matches_the_ungated_trace() {
        let fixture = Fixture::parse(INSTRUCT_FIXTURE);
        let trace = replay_omega_trace(&fixture, SpecCalibratorParams::default());
        let ungated = replay_omega_trace(
            &fixture,
            SpecCalibratorParams {
                min_refit_labels: 1,
                ..SpecCalibratorParams::default()
            },
        );
        assert!(!trace.is_empty(), "the healthy windows refit");
        assert_eq!(trace, ungated);
    }

    /// A saturated window (every prediction at its extreme) carries no
    /// Fisher information: the fit restarts cold, not a Newton step.
    #[test]
    fn a_saturated_window_restarts_the_fit_cold() {
        let positions = 3;
        let mut cal = SpecCalibrator::new(
            positions,
            SpecCalibratorParams {
                refit_interval: 1,
                min_refit_labels: 1,
                ..SpecCalibratorParams::default()
            },
        );
        // A first healthy window moves the fit off the prior.
        cal.observe(&Observation {
            scores: &[
                0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
                0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
            ],
            accepted: &[3, 0, 3, 0, 3, 0, 3, 0, 3, 0],
            verified: &[3; 10],
        });
        let prior_omega = SpecCalibratorParams::default().prior_omega;
        assert!(
            cal.omega > prior_omega,
            "the healthy window must move omega"
        );
        // Scores past the bound with a positive omega saturate every
        // prediction, so the window's Fisher weights are zero.
        cal.observe(&Observation {
            scores: &[64.0, 64.0, 64.0, 64.0, 64.0, 64.0],
            accepted: &[3, 3],
            verified: &[3, 3],
        });
        assert_eq!(
            cal.omega, prior_omega,
            "the saturated window must restart the fit at the prior"
        );
        assert_eq!(cal.window_labels, 0);
    }

    /// A cold fit and a cold restart both start from the prior.
    #[test]
    fn a_cold_fit_starts_at_the_prior() {
        let params = SpecCalibratorParams::default();
        assert_eq!((params.prior_omega, params.prior_beta), (0.5, -0.2));
        let cal = SpecCalibrator::new(3, params);
        assert_eq!(cal.coeffs().as_slice(), [0.5f32, -0.2, -0.2, -0.2]);
    }

    /// Rows whose drafts walk `true_beta` at `true_omega`, every row
    /// verifying all K positions.
    #[allow(clippy::cast_possible_truncation)] // The scores are f32.
    fn walked_rows(
        rng: &mut Rng,
        rows: usize,
        true_omega: f64,
        true_beta: &[f64],
    ) -> (Vec<f32>, Vec<u32>, Vec<u32>) {
        let positions = true_beta.len();
        let mut scores = vec![0.0f32; rows * positions];
        let mut accepted = vec![0u32; rows];
        for row in 0..rows {
            let mut row_accepted = 0u32;
            for (position, &bias) in true_beta.iter().enumerate() {
                let score = rng.range(-3.0, 3.0);
                scores[row * positions + position] = score as f32;
                if rng.unit() < sigmoid(true_omega * score + bias) {
                    row_accepted += 1;
                } else {
                    break;
                }
            }
            accepted[row] = row_accepted;
        }
        let verified = vec![positions as u32; rows];
        (scores, accepted, verified)
    }

    /// After many well-labeled windows, a window with only 3 labels at the
    /// last position moves its intercept by that window's damping,
    /// 3 / (3 + c), not by the near-1 damping of the cumulative count.
    #[test]
    fn a_few_label_window_is_damped_by_its_own_count() {
        let positions = 5;
        let last = positions - 1;
        let params = SpecCalibratorParams {
            refit_interval: 1,
            min_refit_labels: 1,
            ..SpecCalibratorParams::default()
        };
        let mut cal = SpecCalibrator::new(positions, params);
        let mut rng = Rng(0x00C0_FFEE_D00D_F00D);
        for _ in 0..50 {
            let (scores, accepted, verified) = walked_rows(&mut rng, 64, 1.0, &[1.5; 5]);
            cal.observe(&Observation {
                scores: &scores,
                accepted: &accepted,
                verified: &verified,
            });
        }
        // Rows stopping before the last position, plus 3 labeled there: two
        // rejects and an accept at a mid score, so the Newton step stays finite.
        let (mut scores, mut accepted, mut verified) = walked_rows(&mut rng, 64, 1.0, &[0.0; 4]);
        let mut padded = Vec::with_capacity(67 * positions);
        for row in scores.chunks(4) {
            padded.extend_from_slice(row);
            padded.push(0.0);
        }
        scores = padded;
        verified.fill(4);
        for row_accepted in [4, 4, 5] {
            scores.extend_from_slice(&[-1.5; 5]);
            accepted.push(row_accepted);
            verified.push(5);
        }
        let window = Observation {
            scores: &scores,
            accepted: &accepted,
            verified: &verified,
        };
        let before = cal.beta[last];
        let mut free = cal.clone();
        free.params.damping_labels = 0.0;
        cal.observe(&window);
        free.observe(&window);
        let damped_step = cal.beta[last] - before;
        let free_step = free.beta[last] - before;
        assert!(
            free_step.abs() > 0.1 && free_step.abs() < MAX_REFIT_STEP,
            "the undamped Newton step {free_step} must be real and unclamped"
        );
        let ratio = damped_step / free_step;
        let window_share = 3.0 / 53.0;
        assert!(
            (ratio - window_share).abs() < 1e-6,
            "beta[{last}] moved {ratio} of its Newton step; its window's damping is {window_share}"
        );
    }

    /// A window whose labels favor low scores asks for a negative slope;
    /// the slope step is dropped while the intercepts still move.
    #[test]
    fn a_slope_step_below_zero_is_dropped() {
        let positions = 2;
        let params = SpecCalibratorParams {
            refit_interval: 1,
            min_refit_labels: 1,
            ..SpecCalibratorParams::default()
        };
        let mut cal = SpecCalibrator::new(positions, params);
        let mut rng = Rng(0x0BAD_5107_E5EE_D001);
        let (scores, accepted, verified) = walked_rows(&mut rng, 2000, -2.0, &[0.0, 0.0]);
        cal.observe(&Observation {
            scores: &scores,
            accepted: &accepted,
            verified: &verified,
        });
        assert_eq!(
            cal.omega, params.prior_omega,
            "the negative slope step is dropped"
        );
        assert!(
            (cal.beta[0] - params.prior_beta).abs() > 1e-3,
            "the intercepts still take their step"
        );
    }
}
