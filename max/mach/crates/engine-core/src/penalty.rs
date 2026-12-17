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
//! Chat-completion `presence_penalty`, `frequency_penalty` and
//! `repetition_penalty`.
//!
//! A request keeps a count of every token it has generated, and each step the
//! executor lowers a candidate's logit by `frequency * count + presence` for
//! every token with a non-zero count, and divides a positive logit (multiplies
//! a non-positive one) by `repetition` for every token the request has seen.
//! Frequency and presence read the generated tokens alone, matching the
//! chat-completion API and MAX (`_build_token_frequency_csr(include_prompt=False)`);
//! repetition also reads the prompt, as MAX does
//! (`_build_token_frequency_csr(include_prompt=True)`).
//! A speculative verify window also counts, at each position, the drafts ahead
//! of it, since they are generated tokens once accepted.

use std::{collections::HashMap, sync::Arc};

/// Largest magnitude the chat-completion API accepts for presence or
/// frequency. Repetition has no upper bound, only "finite and positive".
pub const MAX_PENALTY: f32 = 2.0;

/// A request's penalties. Only built when at least one differs from its no-op
/// value (`1` for repetition), so a row without one never reaches the penalty
/// path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Penalties {
    pub presence: f32,
    pub frequency: f32,
    /// `1` is none; values must be finite and greater than 0.
    pub repetition: f32,
}

impl Penalties {
    /// `None` when both overrides are absent or zero and `repetition` is `1`.
    #[must_use]
    #[allow(clippy::float_cmp)] // The no-op values are exact API sentinels.
    pub fn from_overrides(
        presence: Option<f32>,
        frequency: Option<f32>,
        repetition: f32,
    ) -> Option<Self> {
        let presence = presence.unwrap_or(0.0);
        let frequency = frequency.unwrap_or(0.0);
        (presence != 0.0 || frequency != 0.0 || repetition != 1.0).then_some(Self {
            presence,
            frequency,
            repetition,
        })
    }

    /// True when every penalty is at the API's no-op value, so the kernel
    /// would change no logit.
    #[must_use]
    #[allow(clippy::float_cmp)] // The no-op values are exact API sentinels.
    pub fn is_no_op(&self) -> bool {
        self.presence == 0.0 && self.frequency == 0.0 && self.repetition == 1.0
    }

    /// True when presence and frequency are finite and within
    /// `[-MAX_PENALTY, MAX_PENALTY]`, and repetition is finite and positive.
    #[must_use]
    pub fn in_range(&self) -> bool {
        [self.presence, self.frequency]
            .iter()
            .all(|v| v.is_finite() && v.abs() <= MAX_PENALTY)
            && self.repetition.is_finite()
            && self.repetition > 0.0
    }
}

/// Per-token counts of a request's generated tokens, in first-seen order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TokenCounts {
    /// `[token, count]` rows, the layout the penalty kernel reads.
    entries: Vec<[i32; 2]>,
    index: HashMap<i32, usize>,
}

impl TokenCounts {
    pub fn add(&mut self, token: i64) {
        let Ok(token) = i32::try_from(token) else {
            return;
        };
        if token < 0 {
            return;
        }
        if let Some(&i) = self.index.get(&token) {
            self.entries[i][1] += 1;
        } else {
            self.index.insert(token, self.entries.len());
            self.entries.push([token, 1]);
        }
    }

    #[must_use]
    pub fn entries(&self) -> &[[i32; 2]] {
        &self.entries
    }

    #[must_use]
    pub fn position(&self, token: i32) -> Option<usize> {
        self.index.get(&token).copied()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// A penalized request's unique prompt tokens, in first-seen order. The
/// repetition penalty counts them too, so they are captured once at admission
/// and shared with every step's [`RowPenalty`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PromptTokens {
    ids: Vec<i32>,
    /// The same tokens in the CSR's `[token, 1]` layout, built once so a step
    /// copies them instead of rebuilding the pairs for every decode step.
    entries: Vec<[i32; 2]>,
    index: HashMap<i32, usize>,
}

impl PromptTokens {
    /// The unique, non-negative prompt tokens. Ids that do not fit in `i32` are
    /// skipped, as counts skip them.
    #[must_use]
    pub fn from_prompt(tokens: &[i64]) -> Self {
        let mut this = Self::default();
        for &token in tokens {
            let Ok(token) = i32::try_from(token) else {
                continue;
            };
            if token < 0 || this.index.contains_key(&token) {
                continue;
            }
            this.index.insert(token, this.ids.len());
            this.ids.push(token);
            this.entries.push([token, 1]);
        }
        this
    }

    #[must_use]
    pub fn ids(&self) -> &[i32] {
        &self.ids
    }

    /// The unique tokens in the penalty CSR's `[token, count]` layout.
    #[must_use]
    pub fn entries(&self) -> &[[i32; 2]] {
        &self.entries
    }

    #[must_use]
    pub fn contains(&self, token: i32) -> bool {
        self.index.contains_key(&token)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// A penalized request's penalties and generated-token counts. The counts are
/// shared with the step's [`RowPenalty`] so building a batch costs a refcount
/// bump rather than a copy. The prompt set is immutable after admission and is
/// empty unless the repetition penalty is non-default.
#[derive(Clone, Debug, PartialEq)]
pub struct PenaltyState {
    pub penalties: Penalties,
    pub counts: Arc<TokenCounts>,
    pub prompt: Arc<PromptTokens>,
}

impl PenaltyState {
    #[must_use]
    pub fn new(penalties: Penalties) -> Self {
        Self {
            penalties,
            counts: Arc::new(TokenCounts::default()),
            prompt: Arc::new(PromptTokens::default()),
        }
    }

    pub fn add(&mut self, token: i64) {
        Arc::make_mut(&mut self.counts).add(token);
    }

    pub fn clear(&mut self) {
        self.counts = Arc::new(TokenCounts::default());
    }

    /// Capture the prompt's unique tokens for the repetition penalty. A no-op
    /// when repetition is `1`, so an unpenalized request pays nothing.
    #[allow(clippy::float_cmp)] // `1` is the exact no-op sentinel.
    pub fn seed_prompt(&mut self, tokens: &[i64]) {
        if self.penalties.repetition == 1.0 {
            return;
        }
        self.prompt = Arc::new(PromptTokens::from_prompt(tokens));
    }

    #[must_use]
    pub fn row(&self) -> RowPenalty {
        RowPenalty {
            penalties: self.penalties,
            counts: Arc::clone(&self.counts),
            prompt: Arc::clone(&self.prompt),
        }
    }
}

/// One step's view of a penalized row: the request's penalties, its counts as
/// of the tokens fed this step, and its prompt tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct RowPenalty {
    pub penalties: Penalties,
    pub counts: Arc<TokenCounts>,
    pub prompt: Arc<PromptTokens>,
}

/// Penalty inputs for one step in the kernel's CSR layout: `data` holds
/// `[token, count]` rows, logit row `i` owns `data[offsets[i]..offsets[i+1]]`,
/// and `frequency`/`presence`/`repetition` are per logit row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PenaltyCsr {
    pub data: Vec<[i32; 2]>,
    pub offsets: Vec<u32>,
    pub frequency: Vec<f32>,
    pub presence: Vec<f32>,
    pub repetition: Vec<f32>,
}

impl PenaltyCsr {
    /// True when no row carries a penalty, so the kernel would touch nothing.
    #[must_use]
    pub fn is_inert(&self) -> bool {
        self.data.is_empty()
    }

    /// One logit row per entry of `rows`, holding the counts as they stand.
    #[must_use]
    pub fn per_row<'a>(rows: impl ExactSizeIterator<Item = Option<&'a RowPenalty>>) -> Self {
        let mut csr = Self::with_rows(rows.len());
        for row in rows {
            csr.push_row(row, &[]);
        }
        csr
    }

    /// The repetition pass's CSR: one row per entry of `rows`, holding the
    /// row's prompt tokens followed by its generated tokens that the prompt
    /// does not already carry, so the kernel applies the penalty once per
    /// token. `frequency`/`presence` stay zero: the graph's repetition pass
    /// compiles them as constants.
    #[must_use]
    #[allow(clippy::float_cmp)] // `1` is the exact no-op sentinel.
    pub fn per_row_repetition<'a>(
        rows: impl ExactSizeIterator<Item = Option<&'a RowPenalty>>,
    ) -> Self {
        let mut csr = Self::with_rows(rows.len());
        for row in rows {
            if let Some(row) = row
                && row.penalties.repetition != 1.0
            {
                csr.data.extend_from_slice(row.prompt.entries());
                csr.data.extend(
                    row.counts
                        .entries()
                        .iter()
                        .filter(|entry| !row.prompt.contains(entry[0])),
                );
                csr.repetition.push(row.penalties.repetition);
            } else {
                csr.repetition.push(1.0);
            }
            csr.offsets
                .push(u32::try_from(csr.data.len()).expect("penalty entries fit in u32"));
        }
        csr
    }

    /// `width` logit rows per batch row, for a verify window: logit row `j` of
    /// a batch row is drawn after its first `j` drafts, so those count too.
    #[must_use]
    pub fn per_window<'a>(
        rows: impl ExactSizeIterator<Item = (Option<&'a RowPenalty>, &'a [i64])>,
        width: usize,
    ) -> Self {
        let mut csr = Self::with_rows(rows.len() * width);
        for (row, drafts) in rows {
            for j in 0..width {
                csr.push_row(row, &drafts[..j.min(drafts.len())]);
            }
        }
        csr
    }

    fn with_rows(n: usize) -> Self {
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        Self {
            data: Vec::new(),
            offsets,
            frequency: Vec::with_capacity(n),
            presence: Vec::with_capacity(n),
            repetition: Vec::with_capacity(n),
        }
    }

    #[allow(clippy::float_cmp)] // Presence/frequency zero is an exact sentinel.
    fn push_row(&mut self, row: Option<&RowPenalty>, drafts: &[i64]) {
        let start = self.data.len();
        let mut counts_len = 0;
        if let Some(row) = row {
            if row.penalties.presence != 0.0 || row.penalties.frequency != 0.0 {
                self.data.extend_from_slice(row.counts.entries());
                counts_len = self.data.len() - start;
            }
            for &draft in drafts {
                let Ok(token) = i32::try_from(draft) else {
                    continue;
                };
                if token < 0 {
                    continue;
                }
                let existing = row
                    .counts
                    .position(token)
                    .filter(|&i| i < counts_len)
                    .map(|i| start + i)
                    .or_else(|| {
                        self.data[start + counts_len..]
                            .iter()
                            .position(|e| e[0] == token)
                            .map(|i| start + counts_len + i)
                    });
                match existing {
                    Some(i) => self.data[i][1] += 1,
                    None => self.data.push([token, 1]),
                }
            }
            self.frequency.push(row.penalties.frequency);
            self.presence.push(row.penalties.presence);
            self.repetition.push(row.penalties.repetition);
        } else {
            self.frequency.push(0.0);
            self.presence.push(0.0);
            self.repetition.push(1.0);
        }
        self.offsets
            .push(u32::try_from(self.data.len()).expect("penalty entries fit in u32"));
    }

    /// Pad `data` to `capacity` rows of `[-1, 0]`, which the kernel skips, and
    /// stretch the last offset over them so every row index stays in range.
    /// `false` (and unchanged) when the entries do not fit.
    pub fn pad_to(&mut self, capacity: usize) -> bool {
        if self.data.len() > capacity {
            return false;
        }
        self.data.resize(capacity, [-1, 0]);
        if let Some(last) = self.offsets.last_mut() {
            *last = u32::try_from(capacity).expect("penalty capacity fits in u32");
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row_with(tokens: &[i64], presence: f32, frequency: f32, repetition: f32) -> RowPenalty {
        let mut state = PenaltyState::new(Penalties {
            presence,
            frequency,
            repetition,
        });
        for &t in tokens {
            state.add(t);
        }
        state.row()
    }

    fn row(tokens: &[i64], presence: f32, frequency: f32) -> RowPenalty {
        row_with(tokens, presence, frequency, 1.0)
    }

    #[test]
    fn zero_or_absent_penalties_build_nothing() {
        assert_eq!(Penalties::from_overrides(None, None, 1.0), None);
        assert_eq!(Penalties::from_overrides(Some(0.0), Some(0.0), 1.0), None);
        assert!(Penalties::from_overrides(Some(0.5), None, 1.0).is_some());
        assert!(Penalties::from_overrides(None, Some(-0.5), 1.0).is_some());
        assert!(Penalties::from_overrides(None, None, 1.05).is_some());
    }

    #[test]
    fn range_is_openai_s() {
        assert!(
            Penalties {
                presence: 2.0,
                frequency: -2.0,
                repetition: 1.05,
            }
            .in_range()
        );
        assert!(
            !Penalties {
                presence: 2.1,
                frequency: 0.0,
                repetition: 1.0,
            }
            .in_range()
        );
        assert!(
            !Penalties {
                presence: f32::NAN,
                frequency: 0.0,
                repetition: 1.0,
            }
            .in_range()
        );
    }

    /// Repetition has no upper bound, only "finite and positive".
    #[test]
    fn repetition_range_is_finite_and_positive() {
        for (repetition, ok) in [
            (f32::MIN_POSITIVE, true),
            (1.0, true),
            (100.0, true),
            (0.0, false),
            (-1.0, false),
            (f32::NAN, false),
            (f32::INFINITY, false),
        ] {
            assert_eq!(
                Penalties {
                    presence: 0.0,
                    frequency: 0.0,
                    repetition,
                }
                .in_range(),
                ok,
                "repetition {repetition}"
            );
        }
    }

    #[test]
    fn prompt_tokens_are_unique_and_skip_invalid() {
        let prompt = PromptTokens::from_prompt(&[7, 7, -1, 9, i64::MAX, 7]);
        assert_eq!(prompt.ids(), &[7, 9]);
        assert_eq!(prompt.len(), 2);
        assert!(prompt.contains(7));
        assert!(!prompt.contains(8));
        assert!(PromptTokens::default().is_empty());
    }

    #[test]
    fn seed_prompt_is_a_no_op_at_one() {
        let mut state = PenaltyState::new(Penalties {
            presence: 0.5,
            frequency: 0.0,
            repetition: 1.0,
        });
        state.seed_prompt(&[3, 4]);
        assert!(state.prompt.is_empty());
        assert!(state.row().prompt.is_empty());
    }

    #[test]
    fn row_sees_the_prompt_after_seeding() {
        let mut state = PenaltyState::new(Penalties {
            presence: 0.0,
            frequency: 0.0,
            repetition: 1.05,
        });
        state.seed_prompt(&[3, 4, 3]);
        state.add(9);
        let row = state.row();
        assert_eq!(row.prompt.ids(), &[3, 4]);
        assert_eq!(row.counts.entries(), &[[9, 1]]);
        // A restart drops generated counts but keeps the prompt.
        state.clear();
        assert_eq!(state.row().counts.entries(), &[] as &[[i32; 2]]);
        assert_eq!(state.row().prompt.ids(), &[3, 4]);
    }

    #[test]
    fn counts_accumulate_in_first_seen_order() {
        let r = row(&[5, 7, 5, 5, -1], 0.5, 0.1);
        assert_eq!(r.counts.entries(), &[[5, 3], [7, 1]]);
    }

    #[test]
    fn per_row_lays_out_offsets_and_skips_unpenalized_rows() {
        let a = row(&[3, 3], 1.0, 0.5);
        let csr = PenaltyCsr::per_row([Some(&a), None].into_iter());
        assert_eq!(csr.data, vec![[3, 2]]);
        assert_eq!(csr.offsets, vec![0, 1, 1]);
        assert_eq!(csr.presence, vec![1.0, 0.0]);
        assert_eq!(csr.frequency, vec![0.5, 0.0]);
        assert_eq!(csr.repetition, vec![1.0, 1.0]);
    }

    /// A repetition-only row carries no entries in the frequency pass, and its
    /// counts never reach that pass.
    #[test]
    fn per_row_skips_counts_for_a_repetition_only_row() {
        let a = row_with(&[3, 3], 0.0, 0.0, 1.05);
        let csr = PenaltyCsr::per_row([Some(&a)].into_iter());
        assert!(csr.is_inert());
        assert_eq!(csr.offsets, vec![0, 0]);
        assert_eq!(csr.repetition, vec![1.05]);
    }

    #[test]
    fn per_row_repetition_carries_the_prompt_once() {
        let mut state = PenaltyState::new(Penalties {
            presence: 0.0,
            frequency: 0.0,
            repetition: 1.05,
        });
        state.seed_prompt(&[3, 4]);
        for token in [4_i64, 9, 9] {
            state.add(token);
        }
        let a = state.row();
        let csr = PenaltyCsr::per_row_repetition([Some(&a), None].into_iter());
        // Prompt tokens first, then generated tokens the prompt lacks.
        assert_eq!(csr.data, vec![[3, 1], [4, 1], [9, 2]]);
        assert_eq!(csr.offsets, vec![0, 3, 3]);
        assert_eq!(csr.repetition, vec![1.05, 1.0]);
        // The frequency views stay empty: the graph compiles them to zero.
        assert!(csr.presence.is_empty());
        assert!(csr.frequency.is_empty());

        // A row with only presence/frequency carries nothing in this pass.
        let frequency_only = row(&[7], 1.0, 0.5);
        let csr = PenaltyCsr::per_row_repetition([Some(&frequency_only)].into_iter());
        assert!(csr.is_inert());
        assert_eq!(csr.repetition, vec![1.0]);
    }

    #[test]
    fn a_window_counts_the_drafts_ahead_of_each_position() {
        let a = row(&[3], 1.0, 1.0);
        let drafts = [3_i64, 9, 9];
        let csr = PenaltyCsr::per_window([(Some(&a), &drafts[..])].into_iter(), 4);
        let rows: Vec<&[[i32; 2]]> = csr
            .offsets
            .windows(2)
            .map(|w| &csr.data[w[0] as usize..w[1] as usize])
            .collect();
        assert_eq!(rows[0], &[[3, 1]]);
        assert_eq!(rows[1], &[[3, 2]]);
        assert_eq!(rows[2], &[[3, 2], [9, 1]]);
        assert_eq!(rows[3], &[[3, 2], [9, 2]]);
    }

    #[test]
    fn an_unpenalized_window_row_ignores_its_drafts() {
        let drafts = [4_i64, 4];
        let csr = PenaltyCsr::per_window([(None, &drafts[..])].into_iter(), 3);
        assert!(csr.is_inert());
        assert_eq!(csr.offsets, vec![0, 0, 0, 0]);
    }

    #[test]
    fn padding_is_skipped_and_kept_in_range() {
        let a = row(&[1], 1.0, 0.0);
        let mut csr = PenaltyCsr::per_row([Some(&a), None].into_iter());
        assert!(csr.pad_to(4));
        assert_eq!(csr.data, vec![[1, 1], [-1, 0], [-1, 0], [-1, 0]]);
        assert_eq!(csr.offsets, vec![0, 1, 4]);
        assert!(!csr.pad_to(2));
    }
}
