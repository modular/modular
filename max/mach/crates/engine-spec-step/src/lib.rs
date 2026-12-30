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
//! Data contract and Rust-side validation for one logical speculative-decoding
//! step at the `mach` ↔ MAX boundary.
//!
//! `mach` (Rust host) owns request lifecycle, batching, KV reserve, and token
//! commit. MAX owns draft generation, verify, acceptance sampling, and
//! next-draft generation. The scheduler-facing contract is one logical call:
//! `spec_step(inputs) -> { num_accepted, next_tokens, next_draft_tokens }`.
//!
//! This crate defines [`SpecStepInputs`], [`SpecStepOutputs`], and
//! [`SpecStepError`] — the validated surface the executor passes to and
//! receives from a fused spec graph's adapter.

use smallvec::SmallVec;

/// Per-row, per-draft confidence scores: `rows[i][j]` scores row `i`'s
/// draft `j`.
pub type DraftScoreRows = SmallVec<[SmallVec<[f32; 4]>; 32]>;

// --- Input metadata types ---

/// Per-step sampling parameters for the spec step.
/// `per_row_*` are length `batch_size`; scalars apply to all rows.
#[derive(Clone, Debug)]
pub struct SpecSamplingParams {
    /// Per-row seeds (u64) for deterministic acceptance sampling.
    pub per_row_seed: SmallVec<[u64; 32]>,
    /// Per-row temperature.
    pub per_row_temperature: SmallVec<[f32; 32]>,
    /// Per-row top-k.
    pub per_row_top_k: SmallVec<[i64; 32]>,
    /// Per-row top-p.
    pub per_row_top_p: SmallVec<[f32; 32]>,
    /// Maximum effective top-k across all rows, -1 if any row has no limit.
    pub max_k: i64,
    /// Minimum top-p across all rows.
    pub min_top_p: f32,
}

// --- Inputs ---

/// The per-row verify data a step carries when the graph chooses each row's
/// verified prefix on the device.
#[derive(Clone, Debug, PartialEq)]
pub struct PerRowVerify {
    /// The scores the graph ranks to choose each row's verified prefix,
    /// row-aligned with `draft_tokens`.
    pub draft_scores: DraftScoreRows,
    /// The calibrator's coefficients, `[omega, beta_0 .. beta_{K-1}]`.
    pub score_coeffs: SmallVec<[f32; 8]>,
}

/// Scheduler-facing inputs for one speculative-decoding step.
#[derive(Clone, Debug)]
pub struct SpecStepInputs {
    /// Number of active sequences in this batch.
    pub batch_size: usize,
    /// Drafts the step verifies per row: 0 on a context step, the average
    /// verify width on a per-row step.
    pub k: usize,
    /// Drafts the step proposes per row for the next verify: the export's
    /// width, on a context step too.
    pub next_k: usize,
    /// Draft token candidates: `draft_tokens[i]` has length `k`, or
    /// `next_k` on a per-row step.
    pub draft_tokens: SmallVec<[SmallVec<[i64; 4]>; 32]>,
    /// Per-row sampling parameters (seed, temperature, `top_k`, `top_p`) plus
    /// scalars (`max_k`, `min_top_p`). Assembled by the runtime-specific adapter
    /// from each batch row's resolved sampling configuration.
    pub sampling: SpecSamplingParams,
    /// Set on a per-row verify step, and zeroed on a per-row layout's
    /// context step: each draft and score row holds the `next_k`
    /// proposals and `k` is the average verify width. Boxed so a
    /// flag-off step's frame stays small.
    pub per_row: Option<Box<PerRowVerify>>,
}

impl SpecStepInputs {
    /// The drafts each row carries: the proposal width on a per-row
    /// step, the verify width otherwise.
    #[must_use]
    pub fn drafts_width(&self) -> usize {
        if self.per_row.is_some() {
            self.next_k
        } else {
            self.k
        }
    }

    /// One past the drafts the step verifies: a per-row graph reads it as
    /// its packed budget, while its staged proposals stay K wide.
    #[must_use]
    pub fn verify_slots(&self) -> usize {
        self.k + 1
    }

    /// One past the drafts the step stages, so a graph whose step dim is its
    /// staged width requests a logit per staged draft and the bonus.
    ///
    /// # Panics
    /// On a per-row step, whose graph needs [`Self::verify_slots`] instead.
    #[must_use]
    pub fn logits_slots(&self) -> usize {
        assert!(
            self.per_row.is_none(),
            "a per-row step stages verify_slots, not its proposal width"
        );
        self.drafts_width() + 1
    }

    /// Validate structural invariants before passing to MAX.
    pub fn validate(&self) -> Result<(), SpecStepError> {
        if self.batch_size == 0 {
            return Err(SpecStepError::EmptyBatch);
        }
        if self.draft_tokens.len() != self.batch_size {
            return Err(SpecStepError::BatchSizeMismatch {
                expected: self.batch_size,
                got: self.draft_tokens.len(),
            });
        }
        let row_k = match &self.per_row {
            // A per-row step binds every proposal: the graph picks the
            // verified prefix on the device.
            Some(per_row) => {
                if self.k > self.next_k {
                    return Err(SpecStepError::PerRowWidthOutOfRange {
                        k: self.k,
                        next_k: self.next_k,
                    });
                }
                if per_row.draft_scores.len() != self.batch_size {
                    return Err(SpecStepError::BatchSizeMismatch {
                        expected: self.batch_size,
                        got: per_row.draft_scores.len(),
                    });
                }
                if per_row.score_coeffs.len() != self.next_k + 1 {
                    return Err(SpecStepError::ScoreCoeffsMismatch {
                        expected: self.next_k + 1,
                        got: per_row.score_coeffs.len(),
                    });
                }
                self.next_k
            }
            None => self.k,
        };
        for (i, row) in self.draft_tokens.iter().enumerate() {
            if row.len() != row_k {
                return Err(SpecStepError::DraftTokenKMismatch {
                    field: "draft_tokens",
                    row: i,
                    expected_k: row_k,
                    got: row.len(),
                });
            }
        }
        if let Some(per_row) = &self.per_row {
            for (i, row) in per_row.draft_scores.iter().enumerate() {
                if row.len() != self.next_k {
                    return Err(SpecStepError::DraftTokenKMismatch {
                        field: "draft_scores",
                        row: i,
                        expected_k: self.next_k,
                        got: row.len(),
                    });
                }
            }
        }
        let b = self.batch_size;
        for (field, got) in [
            ("sampling.per_row_seed", self.sampling.per_row_seed.len()),
            (
                "sampling.per_row_temperature",
                self.sampling.per_row_temperature.len(),
            ),
            ("sampling.per_row_top_k", self.sampling.per_row_top_k.len()),
            ("sampling.per_row_top_p", self.sampling.per_row_top_p.len()),
        ] {
            if got != b {
                return Err(SpecStepError::SamplingShapeMismatch {
                    field,
                    expected: b,
                    got,
                });
            }
        }
        Ok(())
    }
}

// --- Outputs ---

/// Scheduler-facing outputs returned by one speculative-decoding step.
///
/// MAX's fused spec graph returns three tensors (`UnifiedEagleOutputs`) by
/// default (`num_accepted`, `next_tokens`, `next_draft_tokens`), a score-on
/// graph four, and a per-row verify export one more.
#[derive(Clone, Debug, PartialEq)]
pub struct SpecStepOutputs {
    /// Per-row accepted count; each value is in `0..=k`, the drafts the
    /// row verifies — up to the proposal width on a per-row step — so 0
    /// on a context step.
    pub num_accepted: SmallVec<[u32; 32]>,
    /// Recovery/bonus token id per batch row.
    pub next_tokens: SmallVec<[i64; 32]>,
    /// Next-round draft candidates: `next_draft_tokens[i]` has length
    /// `next_k`.
    pub next_draft_tokens: SmallVec<[SmallVec<[i64; 4]>; 32]>,
    /// Per-position confidence scores for the next round's drafts:
    /// `next_draft_scores[i]` has length `next_k`, row-aligned with
    /// `next_draft_tokens`. `None` when the boot emits no scores.
    /// Boxed so a flag-off step's frame stays small.
    pub next_draft_scores: Option<Box<DraftScoreRows>>,
    /// The per-row verified lengths a `per_row_verify` export's graph
    /// chose on the device: one value per row, each in `0..=next_k`.
    /// `None` when the boot's export returns no lengths.
    pub verify_lengths: Option<SmallVec<[u32; 32]>>,
    /// Whether a captured graph served the step: set at each adapter's
    /// replay branch, so the live cost feed can tell a replayed step from
    /// an eager one. `false` on a context step and an eager forward.
    pub replayed_captured: bool,
}

impl SpecStepOutputs {
    /// Tags the step with the launch's answer to whether a captured graph
    /// served it.
    #[must_use]
    pub fn captured(mut self, captured: bool) -> Self {
        self.replayed_captured = captured;
        self
    }

    /// Validate structural invariants after receiving from MAX, for a step
    /// that verified `k` drafts per row and proposed `next_k`. With
    /// per-row lengths, each row's accepted count stays within its own
    /// length, so within its draft row's length.
    pub fn validate(
        &self,
        batch_size: usize,
        k: usize,
        next_k: usize,
    ) -> Result<(), SpecStepError> {
        if self.num_accepted.len() != batch_size {
            return Err(SpecStepError::OutputLenMismatch {
                field: "num_accepted",
                expected: batch_size,
                got: self.num_accepted.len(),
            });
        }
        if self.next_tokens.len() != batch_size {
            return Err(SpecStepError::OutputLenMismatch {
                field: "next_tokens",
                expected: batch_size,
                got: self.next_tokens.len(),
            });
        }
        if self.next_draft_tokens.len() != batch_size {
            return Err(SpecStepError::OutputLenMismatch {
                field: "next_draft_tokens",
                expected: batch_size,
                got: self.next_draft_tokens.len(),
            });
        }
        for (i, row) in self.next_draft_tokens.iter().enumerate() {
            if row.len() != next_k {
                return Err(SpecStepError::DraftTokenKMismatch {
                    field: "next_draft_tokens",
                    row: i,
                    expected_k: next_k,
                    got: row.len(),
                });
            }
        }
        // The scores carry one value per proposal, so they validate
        // exactly as the draft rows do; a score-free step checks nothing.
        if let Some(values) = &self.next_draft_scores {
            if values.len() != batch_size {
                return Err(SpecStepError::OutputLenMismatch {
                    field: "next_draft_scores",
                    expected: batch_size,
                    got: values.len(),
                });
            }
            for (i, row) in values.iter().enumerate() {
                if row.len() != next_k {
                    return Err(SpecStepError::DraftTokenKMismatch {
                        field: "next_draft_scores",
                        row: i,
                        expected_k: next_k,
                        got: row.len(),
                    });
                }
            }
        }
        // Per-row: `k` is the average width, so bound by the row's own
        // length; without lengths, the uniform `k` bound.
        if let Some(lengths) = &self.verify_lengths {
            if lengths.len() != batch_size {
                return Err(SpecStepError::OutputLenMismatch {
                    field: "verify_lengths",
                    expected: batch_size,
                    got: lengths.len(),
                });
            }
            for (i, (&length, &accepted)) in lengths.iter().zip(&self.num_accepted).enumerate() {
                if length as usize > next_k {
                    return Err(SpecStepError::VerifyLengthExceedsWidth {
                        row: i,
                        length,
                        width: next_k,
                    });
                }
                if accepted > length {
                    return Err(SpecStepError::NumAcceptedExceedsK {
                        row: i,
                        num_accepted: accepted,
                        k: length as usize,
                    });
                }
            }
        } else {
            for (i, &n) in self.num_accepted.iter().enumerate() {
                if n as usize > k {
                    return Err(SpecStepError::NumAcceptedExceedsK {
                        row: i,
                        num_accepted: n,
                        k,
                    });
                }
            }
        }
        Ok(())
    }
}

// --- Error ---

/// Reason a [`SpecStepInputs::validate`] or [`SpecStepOutputs::validate`]
/// check failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecStepError {
    /// `batch_size` is zero; there is nothing to execute.
    EmptyBatch,
    /// `draft_tokens.len()` does not equal `batch_size`.
    BatchSizeMismatch { expected: usize, got: usize },
    /// Row `row` of the field `field` names (`draft_tokens`,
    /// `next_draft_tokens`, `next_draft_scores`)
    /// has the wrong number of entries.
    DraftTokenKMismatch {
        field: &'static str,
        row: usize,
        expected_k: usize,
        got: usize,
    },
    /// An output tensor's length does not match `batch_size`.
    OutputLenMismatch {
        field: &'static str,
        expected: usize,
        got: usize,
    },
    /// `num_accepted[row]` exceeds the configured draft length `k`.
    NumAcceptedExceedsK {
        row: usize,
        num_accepted: u32,
        k: usize,
    },
    /// A per-row step's `verify_lengths[row]` exceeds the drafts each row
    /// holds.
    VerifyLengthExceedsWidth {
        row: usize,
        length: u32,
        width: usize,
    },
    /// The adapter's graph is not loaded, or the adapter refused the batch. A
    /// synchronous step that hits it is fatal: a spec boot has no other
    /// forward.
    BackendUnavailable,
    /// A per-row sampling vector (`per_row_seed`, etc.) has the wrong length,
    /// which would cause a shape mismatch in the MAX input map. `expected` is
    /// the correct count; `got` is what was found.
    SamplingShapeMismatch {
        field: &'static str,
        expected: usize,
        got: usize,
    },
    /// A per-row step's average verify width `k` exceeds the proposal
    /// width `next_k`.
    PerRowWidthOutOfRange { k: usize, next_k: usize },
    /// A per-row step's calibrator coefficients do not hold one entry per
    /// proposal plus the slope.
    ScoreCoeffsMismatch { expected: usize, got: usize },
    /// A step's verify width falls outside what its export serves: the next
    /// draft width is not the export's, or the verified drafts exceed it.
    VerifyWidthOutsideExport {
        k: usize,
        next_k: usize,
        export_k: usize,
    },
}

impl std::fmt::Display for SpecStepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyBatch => f.write_str("batch_size is 0"),
            Self::BatchSizeMismatch { expected, got } => {
                write!(f, "length {got} does not match batch_size {expected}")
            }
            Self::DraftTokenKMismatch {
                field,
                row,
                expected_k,
                got,
            } => write!(
                f,
                "row {row}: {field} count {got} does not match expected {expected_k}"
            ),
            Self::OutputLenMismatch {
                field,
                expected,
                got,
            } => write!(
                f,
                "output `{field}` length {got} does not match batch_size {expected}"
            ),
            Self::NumAcceptedExceedsK {
                row,
                num_accepted,
                k,
            } => write!(f, "row {row}: num_accepted={num_accepted} exceeds k={k}"),
            Self::VerifyLengthExceedsWidth { row, length, width } => write!(
                f,
                "row {row}: verify length {length} exceeds the {width} drafts it holds"
            ),
            Self::BackendUnavailable => f.write_str("spec step backend not available"),
            Self::SamplingShapeMismatch {
                field,
                expected,
                got,
            } => write!(
                f,
                "sampling shape mismatch on `{field}`: expected {expected}, got {got}"
            ),
            Self::PerRowWidthOutOfRange { k, next_k } => {
                write!(f, "per-row verify width {k} exceeds next_k={next_k}")
            }
            Self::ScoreCoeffsMismatch { expected, got } => write!(
                f,
                "draft_score_coeffs length {got} does not match next_k+1={expected}"
            ),
            Self::VerifyWidthOutsideExport {
                k,
                next_k,
                export_k,
            } => write!(
                f,
                "verify width {k} of next draft width {next_k} is outside the export's width \
                 {export_k}"
            ),
        }
    }
}

impl std::error::Error for SpecStepError {}

// --- Committed-token assembly ---

/// Assemble the committed tokens for each batch row from one spec step:
/// `committed[i] = draft_tokens[i][0..num_accepted[i]] + [next_tokens[i]]`.
///
/// Cross-validates `outputs` against `inputs` (`batch_size` / `k`) before
/// assembling, so a mismatched output set can't be applied to the wrong
/// batch. Returns one row per sequence; row `i` has `num_accepted[i] + 1`
/// tokens.
pub fn assemble_committed_tokens(
    inputs: &SpecStepInputs,
    outputs: &SpecStepOutputs,
) -> Result<SmallVec<[SmallVec<[i64; 8]>; 32]>, SpecStepError> {
    inputs.validate()?;
    outputs.validate(inputs.batch_size, inputs.k, inputs.next_k)?;

    let result: SmallVec<[SmallVec<[i64; 8]>; 32]> = inputs
        .draft_tokens
        .iter()
        .zip(outputs.num_accepted.iter())
        .zip(outputs.next_tokens.iter())
        .enumerate()
        .map(|(row, ((draft_row, &n_accepted), &next_token))| {
            // The per-row bound lets a row accept past the average
            // width, so the slice is checked against the row it holds.
            let accepted =
                draft_row
                    .get(..n_accepted as usize)
                    .ok_or(SpecStepError::NumAcceptedExceedsK {
                        row,
                        num_accepted: n_accepted,
                        k: draft_row.len(),
                    })?;
            let mut row: SmallVec<[i64; 8]> = accepted.into();
            row.push(next_token);
            Ok(row)
        })
        .collect::<Result<_, _>>()?;

    // Diagnostic tap for the spec distribution gate: emits the per-step record
    // (k, num_accepted, verified drafts, producing path) the gate needs to prove
    // a tested position came from a K>0 speculative commit rather than the K=0
    // prefill/bonus path. Env-gated, off by default.
    if std::env::var_os("MACH_SPEC_PROVENANCE").is_some_and(|v| v == "1") {
        let step = SPEC_PROV_STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        for (row_idx, ((draft_row, &n_accepted), committed)) in inputs
            .draft_tokens
            .iter()
            .zip(outputs.num_accepted.iter())
            .zip(result.iter())
            .enumerate()
        {
            // A per-row step's `k` is the average width, so the row's own
            // length decides the path and the prefix it verified.
            let verified = outputs
                .verify_lengths
                .as_ref()
                .and_then(|lengths| lengths.get(row_idx))
                .map_or(inputs.k, |&len| len as usize);
            let last_path = if n_accepted as usize >= verified {
                "bonus"
            } else {
                "residual"
            };
            eprintln!(
                "SPECPROV step={step} row={row_idx} k={} num_accepted={n_accepted} \
                 verified_drafts={:?} next_token={} committed={committed:?} \
                 last_verify_slot={n_accepted} last_path={last_path}",
                inputs.k,
                &draft_row[..verified],
                committed.last().copied().unwrap_or(-1),
            );
        }
    }

    Ok(result)
}

/// Monotonic step id for the `MACH_SPEC_PROVENANCE` diagnostic tap.
static SPEC_PROV_STEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// --- Metrics ---

/// Host-side (executor) observation of speculative-step activity. NOT part of
/// the spec-step backend contract — it is accumulated by `engine_rt::Executor`
/// as it drives the spec path. Lives here only to sit alongside the spec types.
#[derive(Clone, Debug, Default)]
pub struct SpecMetrics {
    /// Decode-containing batches observed while spec was enabled. Includes
    /// mixed prefill+decode batches, which run a context step unless mixed
    /// verify is in effect.
    pub decode_batches: u64,
    /// Verify steps attempted, counted before the step runs.
    pub attempted_batches: u64,
    /// Spec steps that completed successfully (validated + committed).
    pub committed_batches: u64,
    /// Sequence-rows across successful spec steps.
    pub committed_rows: u64,
    /// Sum of `num_accepted` across successful spec rows (drafts accepted).
    pub accepted_draft_tokens: u64,
    /// Committed spec steps that verified a mixed prefill+decode batch
    /// (mixed verify); a subset of `committed_batches`.
    pub mixed_verify_batches: u64,
}

impl SpecMetrics {
    /// Records one decode-containing batch observed while spec was enabled.
    pub fn record_decode_batch(&mut self) {
        self.decode_batches += 1;
    }

    /// Record that a spec step was attempted (call once at the start of the
    /// attempt, before execution). Counts failures too.
    pub fn record_attempt(&mut self) {
        self.attempted_batches += 1;
    }

    /// Record a SUCCESSFUL spec step's per-row accepted counts (call only after
    /// the outputs are validated and committed).
    pub fn record_success(&mut self, num_accepted: &[u32]) {
        self.committed_batches += 1;
        self.committed_rows += num_accepted.len() as u64;
        self.accepted_draft_tokens += num_accepted.iter().map(|&n| u64::from(n)).sum::<u64>();
    }

    /// Records one committed mixed verify step, after [`Self::record_success`].
    pub fn record_mixed_verify(&mut self) {
        self.mixed_verify_batches += 1;
    }

    /// Average accepted draft length per committed row (0.0 if none yet).
    #[must_use]
    #[allow(clippy::cast_precision_loss)] // counts are tiny in practice
    pub fn avg_accepted_len(&self) -> f64 {
        if self.committed_rows == 0 {
            0.0
        } else {
            self.accepted_draft_tokens as f64 / self.committed_rows as f64
        }
    }

    /// Verify steps that did not commit: overlapped launches and retires that
    /// failed. A failed launch's batch then runs synchronously (a second
    /// attempt); a failed retire fails its rows. A failed synchronous step is
    /// fatal.
    #[must_use]
    pub fn fallback_count(&self) -> u64 {
        self.attempted_batches
            .saturating_sub(self.committed_batches)
    }

    /// Fraction of decode-containing batches that actually attempted spec.
    #[must_use]
    #[allow(clippy::cast_precision_loss)] // counts are tiny in practice
    pub fn engagement_rate(&self) -> f64 {
        if self.decode_batches == 0 {
            0.0
        } else {
            self.attempted_batches as f64 / self.decode_batches as f64
        }
    }
}

// --- Tests ---

#[cfg(test)]
mod tests {
    // Test fixtures cast tiny loop indices between integer widths and compare
    // exact float literals they just set; neither is a real hazard here.
    #![allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        clippy::float_cmp
    )]
    use smallvec::smallvec;

    use super::*;

    fn greedy_sampling(batch_size: usize) -> SpecSamplingParams {
        SpecSamplingParams {
            per_row_seed: (0..batch_size as u64).collect(),
            per_row_temperature: (0..batch_size).map(|_| 0.0).collect(),
            per_row_top_k: (0..batch_size).map(|_| 1).collect(),
            per_row_top_p: (0..batch_size).map(|_| 1.0).collect(),
            max_k: 1,
            min_top_p: 1.0,
        }
    }

    fn make_inputs(batch_size: usize, k: usize) -> SpecStepInputs {
        let draft_tokens = (0..batch_size)
            .map(|_| (0..k).map(|j| j as i64).collect())
            .collect();
        SpecStepInputs {
            batch_size,
            k,
            next_k: k,
            draft_tokens,
            sampling: greedy_sampling(batch_size),
            per_row: None,
        }
    }

    fn make_outputs(batch_size: usize, k: usize) -> SpecStepOutputs {
        SpecStepOutputs {
            num_accepted: (0..batch_size).map(|i| (i % (k + 1)) as u32).collect(),
            next_tokens: (0..batch_size).map(|i| i as i64 + 100).collect(),
            next_draft_tokens: (0..batch_size)
                .map(|_| (0..k).map(|j| j as i64).collect())
                .collect(),
            next_draft_scores: None,
            verify_lengths: None,
            replayed_captured: false,
        }
    }

    // --- Input validation ---

    #[test]
    fn valid_inputs_pass() {
        assert!(make_inputs(4, 3).validate().is_ok());
        assert!(make_inputs(1, 1).validate().is_ok());
    }

    #[test]
    fn empty_batch_rejected() {
        let err = make_inputs(0, 3).validate().unwrap_err();
        assert!(matches!(err, SpecStepError::EmptyBatch));
    }

    #[test]
    fn batch_size_mismatch_rejected() {
        let mut inputs = make_inputs(4, 3);
        // remove one row so draft_tokens.len() == 3 but batch_size == 4
        inputs.draft_tokens.pop();
        let err = inputs.validate().unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::BatchSizeMismatch {
                expected: 4,
                got: 3
            }
        ));
    }

    #[test]
    fn draft_token_k_mismatch_rejected() {
        let mut inputs = make_inputs(4, 3);
        // corrupt row 2 to have 2 tokens instead of 3
        inputs.draft_tokens[2] = smallvec![0, 1];
        let err = inputs.validate().unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::DraftTokenKMismatch {
                field: "draft_tokens",
                row: 2,
                expected_k: 3,
                got: 2
            }
        ));
    }

    // --- Per-row verify validation ---

    /// A per-row step: `k` is the average verify width, every draft and
    /// score row holds all `next_k` proposals, the coefficients hold one
    /// entry per proposal plus the slope.
    fn make_per_row_inputs(batch_size: usize, k: usize, next_k: usize) -> SpecStepInputs {
        SpecStepInputs {
            batch_size,
            k,
            next_k,
            draft_tokens: (0..batch_size)
                .map(|row| (0..next_k).map(|pos| (row * 10 + pos) as i64).collect())
                .collect(),
            sampling: greedy_sampling(batch_size),
            per_row: Some(Box::new(PerRowVerify {
                draft_scores: (0..batch_size)
                    .map(|row| {
                        (0..next_k)
                            .map(|pos| (row * 10 + pos) as f32 * 0.5)
                            .collect()
                    })
                    .collect(),
                score_coeffs: (0..=next_k).map(|i| i as f32 * 0.25).collect(),
            })),
        }
    }

    #[test]
    fn per_row_step_passes() {
        assert!(make_per_row_inputs(3, 2, 5).validate().is_ok());
        assert!(make_per_row_inputs(1, 5, 5).validate().is_ok());
    }

    #[test]
    fn per_row_draft_row_of_k_is_rejected() {
        let mut inputs = make_per_row_inputs(3, 2, 5);
        inputs.draft_tokens[1] = (0..2).map(i64::from).collect();
        let err = inputs.validate().unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::DraftTokenKMismatch {
                field: "draft_tokens",
                row: 1,
                expected_k: 5,
                got: 2
            }
        ));
    }

    #[test]
    fn per_row_score_row_mismatch_rejected() {
        let mut inputs = make_per_row_inputs(3, 2, 5);
        inputs.per_row.as_mut().unwrap().draft_scores[2] = (0..4).map(|p| p as f32).collect();
        let err = inputs.validate().unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::DraftTokenKMismatch {
                field: "draft_scores",
                row: 2,
                expected_k: 5,
                got: 4
            }
        ));
    }

    #[test]
    fn per_row_score_row_count_rejected() {
        let mut inputs = make_per_row_inputs(3, 2, 5);
        inputs.per_row.as_mut().unwrap().draft_scores.pop();
        let err = inputs.validate().unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::BatchSizeMismatch {
                expected: 3,
                got: 2
            }
        ));
    }

    #[test]
    fn per_row_coeffs_mismatch_rejected() {
        let mut inputs = make_per_row_inputs(3, 2, 5);
        inputs.per_row.as_mut().unwrap().score_coeffs.pop();
        let err = inputs.validate().unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::ScoreCoeffsMismatch {
                expected: 6,
                got: 5
            }
        ));
    }

    #[test]
    fn per_row_width_out_of_range_rejected() {
        let over = make_per_row_inputs(3, 6, 5).validate().unwrap_err();
        assert!(matches!(
            over,
            SpecStepError::PerRowWidthOutOfRange { k: 6, next_k: 5 }
        ));
    }

    /// A per-row layout's context step carries the carrier at `k` 0.
    #[test]
    fn a_per_row_context_step_passes() {
        assert!(make_per_row_inputs(3, 0, 5).validate().is_ok());
    }

    /// A per-row step requests the logits of the width it verifies, not of
    /// the proposals it stages; a flag-off step requests the same either way.
    #[test]
    fn verify_slots_follow_the_verified_width() {
        assert_eq!(make_per_row_inputs(3, 2, 5).verify_slots(), 3);
        assert_eq!(make_per_row_inputs(3, 0, 5).verify_slots(), 1);
        assert_eq!(make_per_row_inputs(3, 5, 5).verify_slots(), 6);
        for k in [0, 2, 5] {
            let inputs = make_inputs(3, k);
            assert_eq!(inputs.verify_slots(), k + 1);
            assert_eq!(inputs.verify_slots(), inputs.logits_slots());
        }
    }

    /// An executor without a per-row graph cannot stage a per-row step.
    #[test]
    #[should_panic(expected = "a per-row step stages verify_slots")]
    fn logits_slots_refuse_a_per_row_step() {
        let _ = make_per_row_inputs(3, 2, 5).logits_slots();
    }

    /// Without the per-row carrier, rows longer than `k` stay refused:
    /// the uniform rule is unchanged.
    #[test]
    fn uniform_step_still_refuses_rows_longer_than_k() {
        let mut inputs = make_inputs(3, 2);
        inputs.next_k = 5;
        inputs.draft_tokens[1] = (0..5).map(i64::from).collect();
        let err = inputs.validate().unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::DraftTokenKMismatch {
                field: "draft_tokens",
                row: 1,
                expected_k: 2,
                got: 5
            }
        ));
    }

    // --- Output validation ---

    #[test]
    fn valid_outputs_pass() {
        assert!(make_outputs(4, 3).validate(4, 3, 3).is_ok());
        assert!(make_outputs(1, 1).validate(1, 1, 1).is_ok());
    }

    #[test]
    fn output_num_accepted_len_mismatch_rejected() {
        let mut out = make_outputs(4, 3);
        out.num_accepted.pop();
        let err = out.validate(4, 3, 3).unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::OutputLenMismatch {
                field: "num_accepted",
                expected: 4,
                got: 3
            }
        ));
    }

    #[test]
    fn output_next_tokens_len_mismatch_rejected() {
        let mut out = make_outputs(4, 3);
        out.next_tokens.pop();
        let err = out.validate(4, 3, 3).unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::OutputLenMismatch {
                field: "next_tokens",
                expected: 4,
                got: 3
            }
        ));
    }

    #[test]
    fn output_next_draft_tokens_len_mismatch_rejected() {
        let mut out = make_outputs(4, 3);
        out.next_draft_tokens.pop();
        let err = out.validate(4, 3, 3).unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::OutputLenMismatch {
                field: "next_draft_tokens",
                expected: 4,
                got: 3
            }
        ));
    }

    #[test]
    fn num_accepted_exceeds_k_rejected() {
        let mut out = make_outputs(4, 3);
        out.num_accepted[1] = 4; // k=3, so 4 > k
        let err = out.validate(4, 3, 3).unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::NumAcceptedExceedsK {
                row: 1,
                num_accepted: 4,
                k: 3
            }
        ));
    }

    #[test]
    fn output_draft_token_k_mismatch_rejected() {
        let mut out = make_outputs(4, 3);
        out.next_draft_tokens[2] = smallvec![0, 1]; // 2 != k=3
        let err = out.validate(4, 3, 3).unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::DraftTokenKMismatch {
                field: "next_draft_tokens",
                row: 2,
                expected_k: 3,
                got: 2
            }
        ));
    }

    // --- Confidence-output validation ---

    /// Confidence rows for `batch_size` rows of `k` scores each.
    fn confidence_rows(batch_size: usize, k: usize) -> DraftScoreRows {
        (0..batch_size)
            .map(|row| (0..k).map(|pos| row as f32 + pos as f32 / 10.0).collect())
            .collect()
    }

    /// The scores validate exactly as the draft rows do, and a score-free
    /// step (`None`) checks nothing.
    #[test]
    fn confidence_outputs_validate_like_the_drafts() {
        let mut out = make_outputs(4, 3);
        out.next_draft_scores = Some(Box::new(confidence_rows(4, 3)));
        assert!(out.validate(4, 3, 3).is_ok());
        assert!(make_outputs(4, 3).validate(4, 3, 3).is_ok());
    }

    /// A score row set of the wrong length or the wrong row width refuses
    /// with the drafts' own errors — the scores are row-aligned with
    /// `next_draft_tokens`, so anything else would misalign the scheduler.
    #[test]
    fn confidence_output_len_and_k_mismatches_rejected() {
        let mut out = make_outputs(4, 3);
        out.next_draft_scores = Some(Box::new(confidence_rows(3, 3)));
        let err = out.validate(4, 3, 3).unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::OutputLenMismatch {
                field: "next_draft_scores",
                expected: 4,
                got: 3
            }
        ));

        let mut out = make_outputs(4, 3);
        out.next_draft_scores = Some(Box::new(confidence_rows(4, 3)));
        out.next_draft_scores.as_mut().unwrap()[2] = smallvec![0.5; 2];
        let err = out.validate(4, 3, 3).unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::DraftTokenKMismatch {
                field: "next_draft_scores",
                row: 2,
                expected_k: 3,
                got: 2
            }
        ));
    }

    // --- Per-row verify-length validation ---

    /// A lengths vector of the wrong length refuses, and a length above
    /// the drafts its row holds refuses.
    #[test]
    fn verify_lengths_len_and_next_k_mismatches_rejected() {
        let mut out = make_outputs(4, 3);
        out.verify_lengths = Some(smallvec![0, 1, 2]);
        let err = out.validate(4, 3, 3).unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::OutputLenMismatch {
                field: "verify_lengths",
                expected: 4,
                got: 3
            }
        ));

        let mut out = make_outputs(2, 3);
        out.verify_lengths = Some(smallvec![4, 0]);
        let err = out.validate(2, 3, 3).unwrap_err();
        assert_eq!(
            err,
            SpecStepError::VerifyLengthExceedsWidth {
                row: 0,
                length: 4,
                width: 3
            }
        );
        assert_eq!(
            err.to_string(),
            "row 0: verify length 4 exceeds the 3 drafts it holds"
        );
    }

    /// On a per-row step `k` is the average verify width, so a row may
    /// verify past it, up to the drafts its row holds; the accepted
    /// count stays within the row's own length.
    #[test]
    fn verify_lengths_bound_each_row_not_the_average_width() {
        let mut out = make_outputs(2, 2);
        out.next_draft_tokens = (0..2).map(|_| (0..5).map(i64::from).collect()).collect();
        out.num_accepted = smallvec![3, 0];
        out.verify_lengths = Some(smallvec![4, 0]);
        assert!(out.validate(2, 2, 5).is_ok());

        // An accepted count above its row's own length refuses.
        let mut out = out.clone();
        out.num_accepted = smallvec![5, 0];
        let err = out.validate(2, 2, 5).unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::NumAcceptedExceedsK {
                row: 0,
                num_accepted: 5,
                k: 4
            }
        ));
    }

    /// A per-row step commits each row's accepted drafts plus its bonus:
    /// row 0 verifies 4 of its 5 drafts and accepts 3, row 1 none. The
    /// carrier widens the draft rows to `next_k`, so `k` is the average
    /// width and a row may accept past it, within its own length.
    #[test]
    fn assemble_commits_a_rows_accepted_drafts_within_its_length() {
        let mut inputs = make_inputs(2, 5);
        inputs.k = 2;
        inputs.per_row = Some(Box::new(PerRowVerify {
            draft_scores: smallvec![smallvec![0.5; 5], smallvec![0.25; 5]],
            score_coeffs: smallvec![0.0; 6],
        }));
        let mut outputs = make_outputs(2, 5);
        outputs.num_accepted = smallvec![3, 0];
        outputs.verify_lengths = Some(smallvec![4, 0]);
        let committed = assemble_committed_tokens(&inputs, &outputs).unwrap();
        // Draft row 0 is [0, 1, 2, 3, 4]; the first 3 accepted, then
        // the bonus. Row 1 accepts none, so it commits its bonus alone.
        assert_eq!(committed[0].as_slice(), &[0_i64, 1, 2, 100]);
        assert_eq!(committed[1].as_slice(), &[101_i64]);
    }

    /// A row that accepts more drafts than its draft row holds is an
    /// error, not a panic: the per-row bound is the row the drafts
    /// describe, not a width the average names.
    #[test]
    fn assemble_refuses_an_accepted_count_past_the_draft_row() {
        let mut inputs = make_inputs(1, 2);
        inputs.next_k = 5;
        let mut outputs = make_outputs(1, 2);
        outputs.next_draft_tokens = smallvec![smallvec![0, 1, 2, 3, 4]];
        outputs.num_accepted = smallvec![3];
        outputs.verify_lengths = Some(smallvec![4]);
        let err = assemble_committed_tokens(&inputs, &outputs).unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::NumAcceptedExceedsK {
                row: 0,
                num_accepted: 3,
                k: 2
            }
        ));
    }

    /// The provenance tap labels each row by its own verify length, not the
    /// average width: a row that accepts the average count and then rejects
    /// inside its verified prefix is a residual path, and the printed
    /// verified drafts are the selected prefix, not every proposal.
    #[test]
    fn the_provenance_tap_reads_each_rows_own_verify_length() {
        const CHILD_ENV: &str = "MACH_SPEC_PROV_TAP_CHILD";
        if std::env::var_os(CHILD_ENV).is_some() {
            let mut inputs = make_inputs(2, 5);
            inputs.k = 2;
            inputs.per_row = Some(Box::new(PerRowVerify {
                draft_scores: smallvec![smallvec![0.5; 5], smallvec![0.25; 5]],
                score_coeffs: smallvec![0.0; 6],
            }));
            let mut outputs = make_outputs(2, 5);
            outputs.num_accepted = smallvec![2, 0];
            outputs.verify_lengths = Some(smallvec![4, 0]);
            assemble_committed_tokens(&inputs, &outputs).expect("the child's assemble");
            return;
        }
        let child =
            std::process::Command::new(std::env::current_exe().expect("the test binary path"))
                .args([
                    "--exact",
                    "tests::the_provenance_tap_reads_each_rows_own_verify_length",
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .env("MACH_SPEC_PROVENANCE", "1")
                .output()
                .expect("re-exec the test binary");
        assert!(child.status.success(), "the child's assemble failed");
        let stderr = String::from_utf8_lossy(&child.stderr);
        let row = |n: &str| tap_row(&stderr, n);
        let row0 = row("0");
        assert!(
            row0.contains("verified_drafts=[0, 1, 2, 3]"),
            "row 0 prints its 4-draft verified prefix, not all 5 proposals: {stderr}"
        );
        assert!(
            row0.contains("last_path=residual"),
            "row 0 accepts 2 of its own 4, so the bonus token is a residual: {stderr}"
        );
        let row1 = row("1");
        assert!(
            row1.contains("verified_drafts=[]"),
            "row 1 verified no drafts, so it prints an empty prefix: {stderr}"
        );
        assert!(
            row1.contains("last_path=bonus"),
            "row 1 accepted nothing, so its only token is the bonus: {stderr}"
        );
    }

    /// Without verify lengths the tap reads the uniform `k`: the path and
    /// the printed prefix come from the average width.
    #[test]
    fn the_provenance_tap_reads_k_when_no_verify_lengths() {
        const CHILD_ENV: &str = "MACH_SPEC_PROV_TAP_UNIFORM_CHILD";
        if std::env::var_os(CHILD_ENV).is_some() {
            let inputs = make_inputs(2, 2);
            let mut outputs = make_outputs(2, 2);
            outputs.num_accepted = smallvec![1, 2];
            assemble_committed_tokens(&inputs, &outputs).expect("the child's assemble");
            return;
        }
        let child =
            std::process::Command::new(std::env::current_exe().expect("the test binary path"))
                .args([
                    "--exact",
                    "tests::the_provenance_tap_reads_k_when_no_verify_lengths",
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .env("MACH_SPEC_PROVENANCE", "1")
                .output()
                .expect("re-exec the test binary");
        assert!(child.status.success(), "the child's assemble failed");
        let stderr = String::from_utf8_lossy(&child.stderr);
        let row = |n: &str| tap_row(&stderr, n);
        let row0 = row("0");
        assert!(
            row0.contains("k=2 num_accepted=1 verified_drafts=[0, 1]"),
            "row 0 prints the k=2 prefix the uniform step verified: {stderr}"
        );
        assert!(
            row0.contains("last_path=residual"),
            "row 0 accepts 1 of the 2 verified, so the bonus token is a residual: {stderr}"
        );
        let row1 = row("1");
        assert!(
            row1.contains("k=2 num_accepted=2 verified_drafts=[0, 1]"),
            "row 1 prints the k=2 prefix the uniform step verified: {stderr}"
        );
        assert!(
            row1.contains("last_path=bonus"),
            "row 1 accepts all 2 verified, so its extra token is a bonus: {stderr}"
        );
    }

    /// The tap line for `row`, or the empty string when the child printed
    /// none.
    fn tap_row(stderr: &str, row: &str) -> String {
        stderr
            .lines()
            .find(|l| l.contains(&format!("row={row} ")))
            .unwrap_or_default()
            .to_owned()
    }

    // --- assemble_committed_tokens ---

    /// Build inputs/outputs with explicit `num_accepted` per row.
    fn make_inputs_outputs_with_accepted(
        k: usize,
        next_tokens: &[i64],
        num_accepted: &[u32],
    ) -> (SpecStepInputs, SpecStepOutputs) {
        let batch_size = next_tokens.len();
        assert_eq!(batch_size, num_accepted.len());
        let inputs = SpecStepInputs {
            batch_size,
            k,
            next_k: k,
            draft_tokens: (0..batch_size)
                .map(|i| (0..k).map(|j| (i * 10 + j) as i64).collect())
                .collect(),
            sampling: greedy_sampling(batch_size),
            per_row: None,
        };
        let outputs = SpecStepOutputs {
            num_accepted: num_accepted.iter().copied().collect(),
            next_tokens: next_tokens.iter().copied().collect(),
            next_draft_tokens: (0..batch_size)
                .map(|_| (0..k).map(|j| j as i64).collect())
                .collect(),
            next_draft_scores: None,
            verify_lengths: None,
            replayed_captured: false,
        };
        (inputs, outputs)
    }

    #[test]
    fn assemble_num_accepted_zero() {
        // num_accepted=0: committed row == [next_token] (len 1)
        let (inputs, outputs) = make_inputs_outputs_with_accepted(3, &[99], &[0]);
        let committed = assemble_committed_tokens(&inputs, &outputs).unwrap();
        assert_eq!(committed.len(), 1);
        assert_eq!(committed[0].as_slice(), &[99_i64]);
    }

    #[test]
    fn assemble_middle_acceptance() {
        // k=3, num_accepted=2: committed row == first 2 draft tokens + next_token (len 3)
        let (inputs, outputs) = make_inputs_outputs_with_accepted(3, &[42], &[2]);
        let committed = assemble_committed_tokens(&inputs, &outputs).unwrap();
        assert_eq!(committed.len(), 1);
        // draft row 0 is [0, 1, 2]; take first 2, then append next_token=42
        assert_eq!(committed[0].as_slice(), &[0_i64, 1, 42]);
    }

    #[test]
    fn assemble_all_accepted() {
        // num_accepted=K: committed row == all K draft tokens + next_token (len K+1)
        let k = 3;
        let (inputs, outputs) = make_inputs_outputs_with_accepted(k, &[77], &[k as u32]);
        let committed = assemble_committed_tokens(&inputs, &outputs).unwrap();
        assert_eq!(committed.len(), 1);
        // draft row 0 is [0, 1, 2]; take all 3, then append next_token=77
        assert_eq!(committed[0].as_slice(), &[0_i64, 1, 2, 77]);
        assert_eq!(committed[0].len(), k + 1);
    }

    #[test]
    fn assemble_invalid_num_accepted_exceeds_k_returns_err() {
        // invalid num_accepted > K -> Err(NumAcceptedExceedsK)
        let (inputs, mut outputs) = make_inputs_outputs_with_accepted(3, &[10, 20], &[1, 1]);
        outputs.num_accepted[1] = 4; // k=3, 4 > k
        let err = assemble_committed_tokens(&inputs, &outputs).unwrap_err();
        assert!(matches!(
            err,
            SpecStepError::NumAcceptedExceedsK {
                row: 1,
                num_accepted: 4,
                k: 3
            }
        ));
    }

    /// A context step verifies nothing, so each row commits its next token
    /// alone, while still proposing the full next width.
    #[test]
    fn assemble_a_context_step() {
        let (mut inputs, mut outputs) =
            make_inputs_outputs_with_accepted(0, &[10, 20, 30], &[0, 0, 0]);
        inputs.next_k = 3;
        outputs.next_draft_tokens = (0..3).map(|_| smallvec![1, 2, 3]).collect();
        let committed = assemble_committed_tokens(&inputs, &outputs).unwrap();
        assert_eq!(committed.len(), 3);
        assert_eq!(committed[0].as_slice(), &[10_i64]);
        assert_eq!(committed[1].as_slice(), &[20_i64]);
        assert_eq!(committed[2].as_slice(), &[30_i64]);
    }

    #[test]
    fn assemble_multi_row_varying_accepted() {
        // multi-row batch: each row length == num_accepted[i] + 1
        let k = 4;
        // row 0: num_accepted=0, row 1: num_accepted=2, row 2: num_accepted=4
        let (inputs, outputs) = make_inputs_outputs_with_accepted(k, &[100, 200, 300], &[0, 2, 4]);
        let committed = assemble_committed_tokens(&inputs, &outputs).unwrap();
        assert_eq!(committed.len(), 3);
        // row 0: draft=[0,10,20,30]; take 0 + [100] => [100]
        assert_eq!(committed[0].len(), 1);
        assert_eq!(committed[0].as_slice(), &[100_i64]);
        // row 1: draft=[10,11,12,13]; take first 2 + [200] => [10,11,200]
        assert_eq!(committed[1].len(), 3);
        assert_eq!(committed[1].as_slice(), &[10_i64, 11, 200]);
        // row 2: draft=[20,21,22,23]; take all 4 + [300] => [20,21,22,23,300]
        assert_eq!(committed[2].len(), 5);
        assert_eq!(committed[2].as_slice(), &[20_i64, 21, 22, 23, 300]);
    }

    // --- SpecMetrics ---

    #[test]
    fn spec_metrics_default_is_zero() {
        let m = SpecMetrics::default();
        assert_eq!(m.decode_batches, 0);
        assert_eq!(m.attempted_batches, 0);
        assert_eq!(m.committed_batches, 0);
        assert_eq!(m.committed_rows, 0);
        assert_eq!(m.accepted_draft_tokens, 0);
        assert_eq!(m.avg_accepted_len(), 0.0);
        assert_eq!(m.fallback_count(), 0);
        assert_eq!(m.engagement_rate(), 0.0);
    }

    #[test]
    fn spec_metrics_attempt_without_success_is_fallback() {
        let mut m = SpecMetrics::default();
        // Two attempts, zero successes → both are fallbacks.
        m.record_attempt();
        m.record_attempt();
        assert_eq!(m.attempted_batches, 2);
        assert_eq!(m.committed_batches, 0);
        assert_eq!(m.committed_rows, 0);
        assert_eq!(m.accepted_draft_tokens, 0);
        assert_eq!(m.fallback_count(), 2);
        assert_eq!(m.avg_accepted_len(), 0.0);
    }

    #[test]
    fn spec_metrics_record_success_accumulates() {
        let mut m = SpecMetrics::default();
        // Step 1: attempt + succeed with 2 rows, 3 accepted each.
        m.record_attempt();
        m.record_success(&[3, 3]);
        assert_eq!(m.attempted_batches, 1);
        assert_eq!(m.committed_batches, 1);
        assert_eq!(m.committed_rows, 2);
        assert_eq!(m.accepted_draft_tokens, 6);
        assert_eq!(m.fallback_count(), 0);

        // Step 2: attempt + succeed with 3 rows, 1 accepted each.
        m.record_attempt();
        m.record_success(&[1, 1, 1]);
        assert_eq!(m.attempted_batches, 2);
        assert_eq!(m.committed_batches, 2);
        assert_eq!(m.committed_rows, 5);
        assert_eq!(m.accepted_draft_tokens, 9);
        assert_eq!(m.fallback_count(), 0);
    }

    #[test]
    fn spec_metrics_mixed_attempt_and_fallback() {
        let mut m = SpecMetrics::default();
        // Attempt 1: succeeds.
        m.record_attempt();
        m.record_success(&[2, 2]);
        // Attempt 2: errors (no record_success call).
        m.record_attempt();
        // Attempt 3: succeeds.
        m.record_attempt();
        m.record_success(&[1]);

        assert_eq!(m.attempted_batches, 3);
        assert_eq!(m.committed_batches, 2);
        assert_eq!(m.committed_rows, 3); // 2 rows + 1 row
        assert_eq!(m.accepted_draft_tokens, 5); // 4 + 1
        assert_eq!(m.fallback_count(), 1);
    }

    #[test]
    fn spec_metrics_avg_accepted_len() {
        let mut m = SpecMetrics::default();
        // Two successful steps: 2 rows accepting k=2 each → avg = 2.0.
        m.record_attempt();
        m.record_success(&[2, 2]);
        m.record_attempt();
        m.record_success(&[2, 2]);
        assert_eq!(m.committed_rows, 4);
        assert_eq!(m.accepted_draft_tokens, 8);
        assert!((m.avg_accepted_len() - 2.0).abs() < f64::EPSILON);
    }

    #[test]
    fn spec_metrics_avg_accepted_len_over_committed_rows_only() {
        let mut m = SpecMetrics::default();
        // 1 successful row accepts 0, then 1 successful row accepts 4 → avg = 2.0.
        m.record_attempt();
        m.record_success(&[0]);
        m.record_attempt();
        m.record_success(&[4]);
        assert_eq!(m.committed_rows, 2);
        assert!((m.avg_accepted_len() - 2.0).abs() < f64::EPSILON);
    }

    #[test]
    fn spec_metrics_fallback_does_not_affect_avg() {
        let mut m = SpecMetrics::default();
        // One success then one failure: avg is only over committed rows.
        m.record_attempt();
        m.record_success(&[4]);
        m.record_attempt(); // fallback — no record_success
        assert_eq!(m.committed_rows, 1);
        assert_eq!(m.accepted_draft_tokens, 4);
        assert!((m.avg_accepted_len() - 4.0).abs() < f64::EPSILON);
        assert_eq!(m.fallback_count(), 1);
    }

    #[test]
    fn spec_metrics_engagement_rate_uses_decode_batches() {
        let mut m = SpecMetrics::default();
        m.record_decode_batch();
        m.record_decode_batch();
        m.record_attempt();

        assert_eq!(m.decode_batches, 2);
        assert_eq!(m.attempted_batches, 1);
        assert!((m.engagement_rate() - 0.5).abs() < f64::EPSILON);
    }

    // --- SamplingShapeMismatch validation ---

    fn make_inputs_with_real_sampling(batch_size: usize, k: usize) -> SpecStepInputs {
        SpecStepInputs {
            batch_size,
            k,
            next_k: k,
            draft_tokens: (0..batch_size)
                .map(|_| (0..k).map(|j| j as i64).collect())
                .collect(),
            sampling: SpecSamplingParams {
                per_row_seed: (0..batch_size).map(|_| 42u64).collect(),
                per_row_temperature: (0..batch_size).map(|_| 1.0f32).collect(),
                per_row_top_k: (0..batch_size).map(|_| 50i64).collect(),
                per_row_top_p: (0..batch_size).map(|_| 1.0f32).collect(),
                max_k: k as i64,
                min_top_p: 0.0,
            },
            per_row: None,
        }
    }

    #[test]
    fn per_row_sampling_len_mismatch_rejected() {
        let mut inputs = make_inputs_with_real_sampling(4, 2);
        // Wrong length: per_row_seed has 3 entries for batch_size=4.
        inputs.sampling.per_row_seed = smallvec![1u64, 2, 3];
        let err = inputs.validate().unwrap_err();
        assert!(
            matches!(
                err,
                SpecStepError::SamplingShapeMismatch {
                    field: "sampling.per_row_seed",
                    expected: 4,
                    got: 3
                }
            ),
            "expected SamplingShapeMismatch for per_row_seed, got: {err}"
        );
    }

    #[test]
    fn populated_max_k_is_independent_of_draft_width() {
        let mut inputs = make_inputs_with_real_sampling(2, 2);
        // max_k bounds top-k sampling and is unrelated to speculative draft k.
        inputs.sampling.max_k = 5;
        inputs
            .validate()
            .expect("top-k bound may exceed draft width");
    }
}
