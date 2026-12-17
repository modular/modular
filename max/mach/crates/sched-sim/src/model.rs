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
//! Everything the simulator knows about the model: how long a forward over a
//! batch takes, and how many tokens a speculative verify step commits.

use std::time::Duration;

use engine_core::{
    SampledToken,
    ready_batch::{ExecutionResult, ReadyBatch, ReplicaLoad, SpecStepPlan},
};
use serde::Deserialize;
use smallvec::SmallVec;

use crate::tier::TierLinks;

/// Simulated output is drawn from `OUTPUT_BASE..OUTPUT_BASE + OUTPUT_RANGE`,
/// below the trace's prompt tokens, so no prompt ever continues a generated
/// page: as in a replayed benchmark, output is not reused as a prefix.
const OUTPUT_BASE: u64 = 100;
const OUTPUT_RANGE: u64 = 800;

/// The cost of one forward on one replica, linear in what the replica runs,
/// its [`ReplicaLoad`]:
///
/// `fixed_ms + row_ms * rows + token_ms * tokens + pair_ms * pairs / 1e6`
// The unit is part of each name in the configuration file.
#[allow(clippy::struct_field_names)]
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct StepCost {
    pub(crate) fixed_ms: f64,
    pub(crate) row_ms: f64,
    pub(crate) token_ms: f64,
    /// Per million token-context pairs.
    pub(crate) pair_ms: f64,
    /// The largest replica the costs were fitted on. A larger one is priced
    /// by extrapolation, which the report then says.
    pub(crate) fitted_to: Option<FittedTo>,
}

/// The most rows, tokens and pairs any replica ran in the steps a
/// [`StepCost`] was fitted on.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FittedTo {
    rows: usize,
    tokens: usize,
    pairs: u64,
}

/// The fitted step-time model: one cost for a decode step, one for a step
/// that carries prompt tokens, and what the KV copies off the compute stream
/// cost.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StepTime {
    pub(crate) decode: StepCost,
    pub(crate) prefill: StepCost,
    /// A batch of cross-replica prefix copies on one destination device's
    /// copy stream, by the bytes it moves to that device.
    #[serde(default = "Link::peer_copy")]
    pub(crate) peer_copy: Link,
    /// The host and disk tier's transfers, by the bytes each moves.
    #[serde(default)]
    pub(crate) host_tier: TierLinks,
}

/// What moving bytes over one link costs: a batch takes
/// `fixed_us + bytes / gib_per_s`, and a link runs one batch at a time.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Link {
    pub(crate) fixed_us: f64,
    pub(crate) gib_per_s: f64,
}

impl Link {
    /// The default peer copy: B200 GPUs link at 900 GB/s a direction,
    /// derated here for batches of page-sized pieces, and `fixed_us` stands for a
    /// batch's launch and fence. Both are placeholders until a copy's
    /// completion is measured on B200.
    pub(crate) fn peer_copy() -> Self {
        Self {
            fixed_us: 30.0,
            gib_per_s: 300.0,
        }
    }

    /// How long a batch of `bytes` takes on this link, in nanoseconds.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // validated positive
    #[allow(clippy::cast_precision_loss)] // bytes stay far below 2^53
    pub(crate) fn ns(&self, bytes: u64) -> u64 {
        let seconds = self.fixed_us / 1e6 + bytes as f64 / (self.gib_per_s * GIB);
        (seconds * 1e9).round() as u64
    }

    /// Refuses a link that moves nothing or takes negative time.
    pub(crate) fn validate(&self, name: &str) -> Result<(), String> {
        (self.fixed_us.is_finite()
            && self.fixed_us >= 0.0
            && self.gib_per_s.is_finite()
            && self.gib_per_s > 0.0)
            .then_some(())
            .ok_or(format!(
                "{name}: `gib_per_s` must be positive and `fixed_us` non-negative"
            ))
    }
}

const GIB: f64 = 1_073_741_824.0;

impl StepTime {
    /// The cost that prices `batch`.
    pub(crate) fn cost(&self, batch: &ReadyBatch) -> &StepCost {
        if batch.is_decode() {
            &self.decode
        } else {
            &self.prefill
        }
    }

    /// The device time of one forward over `batch`, and whether a replica
    /// runs more than the cost was fitted on. Data-parallel replicas run in
    /// one forward, which takes as long as the slowest.
    pub(crate) fn of(&self, batch: &ReadyBatch) -> (Duration, bool) {
        let cost = self.cost(batch);
        let loads = batch.replica_loads();
        let took = (self.replica_times(batch).into_iter()).fold(Duration::ZERO, Duration::max);
        let extrapolated = cost.fitted_to.is_some_and(|fitted| {
            (loads.iter()).any(|load| {
                load.rows > fitted.rows || load.tokens > fitted.tokens || load.pairs > fitted.pairs
            })
        });
        (took, extrapolated)
    }

    /// How long each replica's own share of `batch` takes, in replica order:
    /// the step lasts as long as the longest, and the others stall for the
    /// difference.
    pub(crate) fn replica_times(&self, batch: &ReadyBatch) -> SmallVec<[Duration; 8]> {
        let cost = self.cost(batch);
        (batch.replica_loads().iter())
            .map(|load| Duration::from_secs_f64(cost.ms(load) / 1e3))
            .collect()
    }
}

impl StepCost {
    /// Whether every step costs a positive, finite time.
    pub(crate) fn takes_time(&self) -> bool {
        let coefficients = [self.fixed_ms, self.row_ms, self.token_ms, self.pair_ms];
        coefficients.iter().all(|c| c.is_finite() && *c >= 0.0)
            && self.fixed_ms + self.row_ms + self.token_ms > 0.0
    }

    #[allow(clippy::cast_precision_loss)] // pairs stay far below 2^53
    fn ms(&self, load: &ReplicaLoad) -> f64 {
        self.fixed_ms
            + self.row_ms * to_f64(load.rows)
            + self.token_ms * to_f64(load.tokens)
            + self.pair_ms * load.pairs as f64 / 1e6
    }
}

// Token and row counts are far below 2^53.
#[allow(clippy::cast_precision_loss)]
fn to_f64(n: usize) -> f64 {
    n as f64
}

/// A speculative decoder the simulator stands in for: the scheduler runs
/// plain decode, and the simulator prices a decode step as a verify step of
/// `k` drafts a row and commits `accept_len` tokens a row on average, the
/// fractional part spread deterministically over rows and steps. Without
/// `mixed_verify`, a step that carries prompt tokens verifies nothing, as a
/// served speculative step without mixed verify runs at K = 0.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpecSim {
    /// Drafts a row a verify step.
    pub k: usize,
    /// Tokens a row commits a verify step, on average: accepted drafts plus
    /// the bonus token, from 1 to `k + 1`.
    pub accept_len: f64,
    #[serde(default)]
    pub mixed_verify: bool,
}

impl SpecSim {
    /// Refuses a draft count of 0 and an acceptance length outside
    /// `1..=k + 1`.
    ///
    /// # Errors
    /// The out-of-range field.
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.k == 0 {
            return Err("spec.k: a verify step needs at least one draft".into());
        }
        let most = to_f64(self.k + 1);
        if !(self.accept_len.is_finite() && (1.0..=most).contains(&self.accept_len)) {
            return Err(format!(
                "spec.accept_len: {} is outside 1..={most}",
                self.accept_len
            ));
        }
        Ok(())
    }

    /// Whether `batch` verifies drafts: it has decode rows, and no prompt
    /// tokens unless verify mixes with them.
    pub(crate) fn verifies(&self, batch: &ReadyBatch) -> bool {
        let prompts = batch.sequences.iter().any(|r| r.is_prefilling);
        let decodes = batch.sequences.iter().any(|r| !r.is_prefilling);
        decodes && (!prompts || self.mixed_verify)
    }

    /// `batch` as the device runs it: a verify step feeds each row its drafts.
    pub(crate) fn priced(&self, batch: &ReadyBatch) -> Option<ReadyBatch> {
        self.verifies(batch).then(|| {
            let mut verify = batch.clone();
            verify.spec_plan = SpecStepPlan::Verify { k: self.k };
            verify
        })
    }

    /// Tokens row `id` commits on verify step `step`: the floor of
    /// `accept_len`, plus one on the share of row-steps its fraction sets.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )] // small counts
    fn tokens(&self, id: u64, step: u64) -> usize {
        let base = self.accept_len.floor();
        let frac = self.accept_len - base;
        let n = id.wrapping_mul(7).wrapping_add(step) as f64;
        let up = ((n + 1.0) * frac).floor() > (n * frac).floor();
        (base as usize + usize::from(up)).clamp(1, self.k + 1)
    }
}

/// The forward pass over `batch`, with no model behind it: one token a
/// prefill or decode row, or what a
/// verify step commits when `verify` gives the speculative model and the
/// step's number.
pub(crate) fn forward(batch: ReadyBatch, verify: Option<(SpecSim, u64)>) -> ExecutionResult {
    let sampled_tokens = batch
        .sequences
        .iter()
        .map(|row| {
            let tokens = match verify {
                _ if row.is_prefilling => 1,
                Some((spec, step)) => spec.tokens(row.id.0, step),
                None => 1,
            };
            let id = OUTPUT_BASE + row.id.0 % OUTPUT_RANGE;
            let token = SampledToken::new(i64::try_from(id).expect("a small id"));
            SmallVec::from_elem(token, tokens)
        })
        .collect();
    ExecutionResult {
        batch,
        sampled_tokens,
        request_errors: Vec::new(),
        spec_next_draft_tokens: None,
        spec_next_draft_scores: None,
        spec_verify_lengths: None,
        step_timing: None,
    }
}

#[cfg(test)]
mod tests {
    use engine_core::{
        ready_batch::{SequenceInfo, SpecStepPlan},
        request::RequestId,
    };

    use super::*;

    fn row(active: usize, cached: usize, prefilling: bool) -> SequenceInfo {
        SequenceInfo {
            id: RequestId(1),
            active_tokens: (0..i64::try_from(active).unwrap()).collect(),
            cached_token_count: cached,
            is_prefilling: prefilling,
            ..SequenceInfo::default()
        }
    }

    /// A step costs what its slowest replica costs, and a verify step feeds
    /// each row its drafts as well.
    #[test]
    fn a_step_takes_as_long_as_its_slowest_replica() {
        let model = StepTime {
            decode: StepCost {
                fixed_ms: 10.0,
                row_ms: 1.0,
                token_ms: 0.5,
                pair_ms: 1.0,
                fitted_to: None,
            },
            prefill: StepCost::default(),
            peer_copy: Link::peer_copy(),
            host_tier: TierLinks::default(),
        };
        let mut batch = ReadyBatch::default();
        batch.sequences.push(row(1, 1_000_000, false));
        batch.sequences.push(row(1, 0, false));
        batch.sequences.push(row(1, 0, false));
        // One replica: 10 + 3 rows + 1.5 tokens + ~1 M pairs.
        let ms = |batch: &ReadyBatch| model.of(batch).0.as_secs_f64() * 1e3;
        let one = ms(&batch);
        assert!((one - 15.5).abs() < 1e-3, "{one}");
        // Two replicas of rows [0] and [1, 2]: 12.5 and 13, so the second.
        batch.data_parallel_splits = [0, 1, 3].into_iter().collect();
        let two = ms(&batch);
        assert!((two - 13.0).abs() < 1e-3, "{two}");
        // Verifying 7 drafts feeds 8 tokens a row, and the long context wins.
        batch.spec_plan = SpecStepPlan::Verify { k: 7 };
        let verify = ms(&batch);
        assert!((verify - (10.0 + 1.0 + 4.0 + 8.0)).abs() < 1e-2, "{verify}");
    }

    /// A simulated forward commits one token a decode row and reports
    /// no draft work. The simulator prices verify steps and models no
    /// acceptance.
    #[test]
    fn a_simulated_forward_reports_no_draft_work() {
        let mut batch = ReadyBatch::default();
        batch.sequences.push(row(1, 64, false));
        batch.spec_plan = SpecStepPlan::Verify { k: 7 };
        let result = forward(batch, None);
        assert_eq!(result.sampled_tokens[0].len(), 1);
        assert!(result.spec_next_draft_tokens.is_none());
        assert!(result.spec_next_draft_scores.is_none());
        assert!(result.spec_verify_lengths.is_none());
    }
}
