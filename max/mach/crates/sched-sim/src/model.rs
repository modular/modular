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
//! Everything the simulator knows about the model: what a step over a batch
//! costs the host and the device, and how many tokens a speculative verify
//! step commits.

use std::{collections::HashMap, time::Duration};

use engine_core::{
    SampledToken,
    ready_batch::{ExecutionResult, ReadyBatch, ReplicaLoad, SequenceInfo, SpecStepPlan},
};
use serde::Deserialize;
use smallvec::SmallVec;

use crate::{config::Positions, rng::Rng, tier::TierLinks, trace};

/// Simulated output is drawn from `OUTPUT_BASE..OUTPUT_BASE + OUTPUT_RANGE`,
/// below the trace's prompt tokens, so no prompt ever continues a generated
/// page: as in a replayed benchmark, output is not reused as a prefix.
const OUTPUT_BASE: u64 = 100;
const OUTPUT_RANGE: u64 = 800;

/// The cost of one forward on one replica, from what the replica runs, its
/// [`ReplicaLoad`]. Linear in it:
///
/// `fixed_ms + row_ms * rows + token_ms * tokens + pair_ms * pairs / 1e6`
///
/// or, with a `table`, measured at a few row or token counts.
// The unit is part of each name in the configuration file.
#[allow(clippy::struct_field_names)]
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct StepCost {
    pub(crate) fixed_ms: f64,
    pub(crate) row_ms: f64,
    pub(crate) token_ms: f64,
    /// Per million token-context pairs.
    pub(crate) pair_ms: f64,
    /// Costs measured at a few row or token counts, for a model whose step
    /// time is not linear in either.
    pub(crate) table: Option<Table>,
    /// The largest replica the costs were fitted on. A larger one is priced
    /// by extrapolation, which the report then says.
    pub(crate) fitted_to: Option<FittedTo>,
}

/// A step's cost measured at a few values of one dimension of its load:
/// `fixed_ms + pair_ms * pairs / 1e6` of the point at the step's value,
/// interpolated linearly between the two points around it at the step's
/// pairs. Outside the points, the nearest one prices the step.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Table {
    pub(crate) by: TableKey,
    /// Ascending in `at`.
    pub(crate) points: Vec<TablePoint>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TableKey {
    Rows,
    Tokens,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct TablePoint {
    /// The rows or tokens it was measured at.
    pub(crate) at: usize,
    pub(crate) fixed_ms: f64,
    /// Per million token-context pairs, over the step's rows.
    pub(crate) pair_ms: f64,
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

/// The step-time model: what a step costs the device, by its kind, or by the
/// measured shapes around it; what it costs the host; and what the KV copies
/// off the compute stream cost.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StepTime {
    /// A step's device time. Left out when `shapes` prices the steps.
    #[serde(default)]
    pub(crate) decode: StepCost,
    #[serde(default)]
    pub(crate) prefill: StepCost,
    /// Measured step shapes, which price a step's device time, launch call
    /// and kernels in place of `decode` and `prefill`. Left out, a launch
    /// takes no time and submits one kernel.
    #[serde(default)]
    pub(crate) shapes: Option<Shapes>,
    /// The host's work before each launch, by the launched step's kind: the
    /// commit of the step before and the construct of this one.
    #[serde(default)]
    pub(crate) host_ms: HostMs,
    /// Kernels the driver queues on a device before a launch blocks on the
    /// next one; left out, the queue never fills.
    #[serde(default)]
    pub(crate) launch_queue: Option<f64>,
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

/// The host's work before a launch, by the launched step's kind.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct HostMs {
    pub(crate) decode: f64,
    pub(crate) prefill: f64,
}

/// Measured step shapes by kind: decode by rows, prefill by tokens.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Shapes {
    pub(crate) decode: Vec<Shape>,
    pub(crate) prefill: Vec<Shape>,
}

/// One measured step: `at` decode rows or prefill tokens, each row on
/// `cached` tokens of context.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Shape {
    pub(crate) at: usize,
    pub(crate) cached: usize,
    /// The device's busy time over the step.
    pub(crate) device_ms: f64,
    /// Entries its launch adds to the driver's queue: one a kernel, one a
    /// captured graph.
    pub(crate) kernels: f64,
    /// Its launch call when the queue has room.
    pub(crate) launch_ms: f64,
}

/// What one step costs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Priced {
    /// The host's work before its launch.
    pub(crate) host: Duration,
    /// Its launch call when the queue has room.
    pub(crate) launch: Duration,
    pub(crate) kernels: f64,
    /// The device's busy time, on the slowest replica.
    pub(crate) device: Duration,
    /// Whether a replica runs outside what the costs were measured or fitted on.
    pub(crate) extrapolated: bool,
}

impl Shapes {
    pub(crate) fn validate(&self, name: &str) -> Result<(), String> {
        for (kind, shapes) in [("decode", &self.decode), ("prefill", &self.prefill)] {
            if shapes.is_empty() {
                return Err(format!("{name}.{kind}: no shapes"));
            }
            for s in shapes {
                let fine = |v: f64| v.is_finite() && v >= 0.0;
                if !(fine(s.device_ms)
                    && s.device_ms > 0.0
                    && fine(s.launch_ms)
                    && s.kernels >= 1.0)
                {
                    return Err(format!(
                        "{name}.{kind}[at {}, cached {}]: `device_ms` must be positive, \
                         `launch_ms` non-negative and `kernels` at least 1",
                        s.at, s.cached
                    ));
                }
            }
        }
        Ok(())
    }

    /// The shape fields `field` at `load`, and whether it lies outside the
    /// shapes: linear in `at` along each of the two measured contexts around
    /// the load's, then linear in the context between them; the nearest past
    /// any end. Each context keeps its own range of `at`, so a context
    /// measured to fewer rows prices a step past them at its last one.
    fn at(&self, decode: bool, load: &ReplicaLoad, field: fn(&Shape) -> f64) -> (f64, bool) {
        let shapes = if decode { &self.decode } else { &self.prefill };
        let at = to_f64(if decode { load.rows } else { load.tokens });
        let cached = mean_cached(load);
        let mut contexts: SmallVec<[usize; 8]> = shapes.iter().map(|s| s.cached).collect();
        contexts.sort_unstable();
        contexts.dedup();
        let i = contexts.partition_point(|&c| to_f64(c) < cached);
        let around = &contexts[i.saturating_sub(1)..contexts.len().min(i + 1)];
        let along = |context: usize| {
            let mut points: SmallVec<[(f64, f64); 16]> = (shapes.iter())
                .filter(|s| s.cached == context)
                .map(|s| (to_f64(s.at), field(s)))
                .collect();
            points.sort_by(|a, b| a.0.total_cmp(&b.0));
            lerp(&points, at)
        };
        let mut outside = false;
        let points: SmallVec<[(f64, f64); 2]> = (around.iter())
            .map(|&c| {
                let (value, out) = along(c);
                outside |= out;
                (to_f64(c), value)
            })
            .collect();
        let (value, out) = lerp(&points, cached);
        (value, outside || out)
    }
}

/// The value at `x` along `points`, ascending in their first field: linear
/// between the two around it, the nearest past either end, which counts as
/// outside.
fn lerp(points: &[(f64, f64)], x: f64) -> (f64, bool) {
    let i = points.partition_point(|p| p.0 < x);
    match (i.checked_sub(1).map(|i| points[i]), points.get(i)) {
        (Some((x0, y0)), Some(&(x1, y1))) => (y0 + (y1 - y0) * (x - x0) / (x1 - x0), false),
        (None, Some(&(x1, y1))) => (y1, x < x1),
        (Some((_, y0)), None) => (y0, true),
        (None, None) => unreachable!("validated: every kind has shapes"),
    }
}

/// A replica's mean cached tokens a row, with its tokens spread evenly over
/// its rows: its pairs count each fed token's context, `cached` and the fed
/// tokens before it.
#[allow(clippy::cast_precision_loss)] // pairs stay far below 2^53
fn mean_cached(load: &ReplicaLoad) -> f64 {
    let (rows, tokens) = (to_f64(load.rows.max(1)), to_f64(load.tokens.max(1)));
    (load.pairs as f64 / tokens - f64::midpoint(tokens / rows, 1.0)).max(0.0)
}

impl StepTime {
    /// The cost that prices `batch` without shapes.
    pub(crate) fn cost(&self, batch: &ReadyBatch) -> &StepCost {
        if batch.is_decode() {
            &self.decode
        } else {
            &self.prefill
        }
    }

    /// Whether the model knows the steps it was measured or fitted on, so
    /// it can tell an extrapolated step from `cost`'s kind.
    pub(crate) fn bounded(&self, cost: &StepCost) -> bool {
        self.shapes.is_some() || cost.fitted_to.is_some()
    }

    /// Refuses a model that cannot price every step.
    pub(crate) fn validate(&self) -> Result<(), String> {
        if let Some(shapes) = &self.shapes {
            if !(self.decode.is_unset() && self.prefill.is_unset()) {
                return Err(
                    "step_time.shapes prices every step: leave out `decode` and \
                            `prefill`"
                        .into(),
                );
            }
            shapes.validate("step_time.shapes")?;
        } else {
            self.decode.validate("step_time.decode")?;
            self.prefill.validate("step_time.prefill")?;
        }
        let host = [self.host_ms.decode, self.host_ms.prefill];
        if !host.iter().all(|ms| ms.is_finite() && *ms >= 0.0) {
            return Err("step_time.host_ms: must be non-negative".into());
        }
        if self
            .launch_queue
            .is_some_and(|q| !(q.is_finite() && q >= 1.0))
        {
            return Err("step_time.launch_queue: at least one kernel".into());
        }
        self.peer_copy.validate("step_time.peer_copy")?;
        self.host_tier.validate("step_time.host_tier")
    }

    /// What `batch` costs the host and the device. Data-parallel replicas
    /// run in one launch and one forward, which take as long as the slowest.
    pub(crate) fn price(&self, batch: &ReadyBatch) -> Priced {
        let decode = batch.is_decode();
        let host = if decode {
            self.host_ms.decode
        } else {
            self.host_ms.prefill
        };
        let (mut launch, mut kernels, mut extrapolated) = (0.0_f64, 1.0_f64, false);
        if let Some(shapes) = &self.shapes {
            // An idle replica sits below every shape; only the busy ones price.
            for load in batch.replica_loads().into_iter().filter(|l| l.rows > 0) {
                let (l, out_l) = shapes.at(decode, &load, |s| s.launch_ms);
                let (k, out_k) = shapes.at(decode, &load, |s| s.kernels);
                launch = launch.max(l);
                kernels = kernels.max(k);
                extrapolated |= out_l || out_k;
            }
        }
        let (device, outside) = self.of(batch);
        Priced {
            host: Duration::from_secs_f64(host / 1e3),
            launch: Duration::from_secs_f64(launch / 1e3),
            kernels,
            device,
            extrapolated: extrapolated || outside,
        }
    }

    /// The device time of one forward over `batch`, and whether a replica
    /// runs more than the cost was fitted on. Data-parallel replicas run in
    /// one forward, which takes as long as the slowest.
    pub(crate) fn of(&self, batch: &ReadyBatch) -> (Duration, bool) {
        let cost = self.cost(batch);
        let loads = batch.replica_loads();
        let took = (self.replica_times(batch).into_iter()).fold(Duration::ZERO, Duration::max);
        if let Some(shapes) = &self.shapes {
            let decode = batch.is_decode();
            let outside = (loads.iter())
                .any(|load| load.rows > 0 && shapes.at(decode, load, |s| s.device_ms).1);
            return (took, outside);
        }
        let extrapolated = (loads.iter()).any(|load| {
            cost.outside_table(load)
                || cost.fitted_to.is_some_and(|fitted| {
                    load.rows > fitted.rows
                        || load.tokens > fitted.tokens
                        || load.pairs > fitted.pairs
                })
        });
        (took, extrapolated)
    }

    /// How long each replica's own share of `batch` takes, in replica order:
    /// the step lasts as long as the longest, and the others stall for the
    /// difference.
    pub(crate) fn replica_times(&self, batch: &ReadyBatch) -> SmallVec<[Duration; 8]> {
        let cost = self.cost(batch);
        let decode = batch.is_decode();
        (batch.replica_loads().iter())
            .map(|load| {
                let ms = match &self.shapes {
                    Some(shapes) => shapes.at(decode, load, |s| s.device_ms).0,
                    None => cost.ms(load),
                };
                Duration::from_secs_f64(ms / 1e3)
            })
            .collect()
    }
}

impl StepCost {
    /// Whether the configuration left this cost out.
    fn is_unset(&self) -> bool {
        self.table.is_none()
            && self.fitted_to.is_none()
            && [self.fixed_ms, self.row_ms, self.token_ms, self.pair_ms]
                .iter()
                .all(|c| *c == 0.0)
    }

    /// Refuses a cost that can price a step at no time or a negative one.
    pub(crate) fn validate(&self, name: &str) -> Result<(), String> {
        let linear = [self.fixed_ms, self.row_ms, self.token_ms, self.pair_ms];
        let non_negative = |c: f64| c.is_finite() && c >= 0.0;
        if !linear.into_iter().all(non_negative) {
            return Err(format!("{name}: no coefficient may be negative"));
        }
        let Some(table) = &self.table else {
            return (self.fixed_ms + self.row_ms + self.token_ms > 0.0)
                .then_some(())
                .ok_or(format!("{name}: a step must take time"));
        };
        if linear.iter().any(|c| *c != 0.0) {
            return Err(format!(
                "{name}: a table prices the step alone; leave the linear coefficients out"
            ));
        }
        if table.points.is_empty() {
            return Err(format!("{name}.table: no points"));
        }
        for (i, point) in table.points.iter().enumerate() {
            if !(non_negative(point.pair_ms) && point.fixed_ms.is_finite() && point.fixed_ms > 0.0)
            {
                return Err(format!(
                    "{name}.table.points[{i}]: `fixed_ms` must be positive and `pair_ms` \
                     non-negative"
                ));
            }
            if i > 0 && table.points[i - 1].at >= point.at {
                return Err(format!("{name}.table.points: `at` must ascend"));
            }
        }
        Ok(())
    }

    /// Whether `load` lies outside the points the table measured, so the
    /// nearest one prices it.
    fn outside_table(&self, load: &ReplicaLoad) -> bool {
        let Some(table) = &self.table else {
            return false;
        };
        let at = table.key(load);
        let (first, last) = (&table.points[0], &table.points[table.points.len() - 1]);
        at < first.at || at > last.at
    }

    #[allow(clippy::cast_precision_loss)] // pairs stay far below 2^53
    pub(crate) fn ms(&self, load: &ReplicaLoad) -> f64 {
        let pairs = load.pairs as f64 / 1e6;
        if let Some(table) = &self.table {
            return table.ms(table.key(load), pairs);
        }
        self.fixed_ms
            + self.row_ms * to_f64(load.rows)
            + self.token_ms * to_f64(load.tokens)
            + self.pair_ms * pairs
    }
}

impl Table {
    fn key(&self, load: &ReplicaLoad) -> usize {
        match self.by {
            TableKey::Rows => load.rows,
            TableKey::Tokens => load.tokens,
        }
    }

    fn ms(&self, at: usize, pairs: f64) -> f64 {
        let cost = |point: &TablePoint| point.fixed_ms + point.pair_ms * pairs;
        let points = &self.points;
        match points.iter().position(|point| point.at >= at) {
            None => cost(&points[points.len() - 1]),
            Some(0) => cost(&points[0]),
            Some(i) if points[i].at == at => cost(&points[i]),
            Some(i) => {
                let (lo, hi) = (&points[i - 1], &points[i]);
                let along = to_f64(at - lo.at) / to_f64(hi.at - lo.at);
                cost(lo) + (cost(hi) - cost(lo)) * along
            }
        }
    }
}

// Token and row counts are far below 2^53.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn to_f64(n: usize) -> f64 {
    n as f64
}

/// What a speculative-decoding forward accepts: the measured share of verify
/// rows that accept each draft position, drawn per row from a seeded stream.
/// A model with random weights accepts no drafts, so the shares come from a
/// run of the real model.
#[derive(Debug)]
pub(crate) struct Acceptance {
    /// Per span of a request's verify steps, the step it ends before and
    /// `shares`, where `shares[j]` is the share of verify rows whose first
    /// `j + 1` drafts were accepted, non-increasing in `j`.
    positions: Positions,
    /// Per request id, the verify steps it has taken.
    steps: HashMap<u64, usize>,
    rng: Rng,
}

impl Acceptance {
    pub(crate) fn new(positions: Positions, seed: u64) -> Self {
        Self {
            positions,
            steps: HashMap::new(),
            rng: Rng(seed),
        }
    }

    /// Drafts a row that verifies `width` of them accepts. One draw against
    /// the non-increasing shares accepts position `j` with probability
    /// `shares[j]`, and every position before it.
    fn accepted(&mut self, id: u64, width: usize) -> usize {
        let u = self.rng.unit();
        let step = self.steps.entry(id).or_default();
        let (_, shares) = (self.positions.iter())
            .find(|(before, _)| before.is_none_or(|before| *step < before))
            .expect("the last span takes every step");
        *step += 1;
        (shares.iter().take(width))
            .take_while(|&&share| u < share)
            .count()
    }

    /// Drafts the speculative graph proposes after each step.
    fn k(&self) -> usize {
        self.positions[0].1.len()
    }
}

/// The content a request's output takes, so a later prompt that sends the reply back hits its KV as a real client's
/// does: output token `i` is `token(stream, start + i)` of a request of
/// `prompt_len` prompt tokens.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reply {
    pub(crate) stream: u64,
    pub(crate) start: u64,
    pub(crate) prompt_len: usize,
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
/// prefill or decode row (or what a
/// verify step commits when `verify` gives the speculative model and the
/// step's number), and, with speculative decoding, its accepted drafts plus
/// one for each verify row and the next drafts for every row.
pub(crate) fn forward(
    batch: ReadyBatch,
    acceptance: Option<&mut Acceptance>,
    verify: Option<(SpecSim, u64)>,
    replies: &HashMap<u64, Reply>,
) -> ExecutionResult {
    let verified = match batch.spec_plan {
        SpecStepPlan::Verify { k } => Some(k),
        SpecStepPlan::Plain | SpecStepPlan::Context => None,
    };
    let token = |row: &SequenceInfo| {
        let id = OUTPUT_BASE + row.id.0 % OUTPUT_RANGE;
        SampledToken::new(i64::try_from(id).expect("a small id"))
    };
    // A row's first new token sits right after its fed tokens: output index
    // `cached + fed - prompt_len`, where a decode row feeds its last token.
    let output = |row: &SequenceInfo, n: usize| -> SmallVec<[SampledToken; 4]> {
        let Some(reply) = replies.get(&row.id.0) else {
            return SmallVec::from_elem(token(row), n);
        };
        let fed = if row.is_prefilling {
            row.active_tokens.len()
        } else {
            1
        };
        let first = (row.cached_token_count + fed).saturating_sub(reply.prompt_len) as u64;
        (first..first + n as u64)
            .map(|i| SampledToken::new(trace::token(reply.stream, reply.start + i)))
            .collect()
    };
    let mut acceptance = acceptance;
    let sampled_tokens = (batch.sequences.iter())
        .map(|row| {
            let tokens = match (&mut acceptance, verified) {
                _ if row.is_prefilling => 1,
                (Some(acceptance), Some(width)) => acceptance.accepted(row.id.0, width) + 1,
                _ => verify.map_or(1, |(spec, step)| spec.tokens(row.id.0, step)),
            };
            output(row, tokens)
        })
        .collect();
    let spec_next_draft_tokens = acceptance.map(|acceptance| {
        (batch.sequences.iter())
            .map(|row| SmallVec::from_elem(token(row).get().unwrap_or_default(), acceptance.k()))
            .collect()
    });
    ExecutionResult {
        batch,
        sampled_tokens,
        request_errors: Vec::new(),
        spec_next_draft_tokens,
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
                table: None,
                fitted_to: None,
            },
            prefill: StepCost::default(),
            shapes: None,
            host_ms: HostMs::default(),
            launch_queue: None,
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

    /// Measured shapes price a step linear in its rows (or tokens) along
    /// each measured context, then linear in its context between the two
    /// around it; past every shape, the nearest, which counts as
    /// extrapolated.
    #[test]
    fn shapes_price_a_step_between_the_measured_ones() {
        let shape = |at, cached, device_ms, launch_ms| Shape {
            at,
            cached,
            device_ms,
            kernels: 1.0,
            launch_ms,
        };
        let model = StepTime {
            decode: StepCost::default(),
            prefill: StepCost::default(),
            shapes: Some(Shapes {
                decode: vec![
                    shape(8, 1000, 10.0, 2.0),
                    shape(16, 1000, 14.0, 2.0),
                    shape(8, 3000, 12.0, 4.0),
                    shape(16, 3000, 20.0, 4.0),
                    shape(8, 5000, 30.0, 6.0),
                ],
                prefill: vec![shape(64, 0, 30.0, 25.0)],
            }),
            host_ms: HostMs {
                decode: 0.2,
                prefill: 1.0,
            },
            launch_queue: None,
            peer_copy: Link::peer_copy(),
            host_tier: TierLinks::default(),
        };
        model.validate().expect("valid");
        let decode = |rows: usize, cached: usize| {
            let mut batch = ReadyBatch::default();
            for _ in 0..rows {
                batch.sequences.push(row(1, cached, false));
            }
            let p = model.price(&batch);
            let ms = |d: Duration| (d.as_secs_f64() * 1e6).round() / 1e3;
            (ms(p.device), ms(p.launch), ms(p.host), p.extrapolated)
        };
        assert_eq!(decode(8, 1000), (10.0, 2.0, 0.2, false));
        // Halfway in rows and in context: (12 + 16) / 2.
        assert_eq!(decode(12, 2000), (14.0, 3.0, 0.2, false));
        assert_eq!(decode(32, 3000), (20.0, 4.0, 0.2, true));
        // A context measured to fewer rows bounds only the steps beside it.
        assert_eq!(decode(16, 3000), (20.0, 4.0, 0.2, false));
        assert_eq!(decode(16, 4000), (25.0, 5.0, 0.2, true));
        let mut prompt = ReadyBatch::default();
        prompt.sequences.push(row(64, 0, true));
        let p = model.price(&prompt);
        assert_eq!(p.host, Duration::from_millis(1));
        assert!(!p.extrapolated);
        let both = StepTime {
            decode: StepCost {
                fixed_ms: 1.0,
                ..StepCost::default()
            },
            ..model.clone()
        };
        assert!(both.validate().is_err(), "shapes and a decode cost");
    }

    /// A simulated forward commits one token a decode row and reports no
    /// draft work without speculative decoding.
    #[test]
    fn a_simulated_forward_reports_no_draft_work() {
        let mut batch = ReadyBatch::default();
        batch.sequences.push(row(1, 64, false));
        batch.spec_plan = SpecStepPlan::Verify { k: 7 };
        let result = forward(batch, None, None, &HashMap::new());
        assert_eq!(result.sampled_tokens[0].len(), 1);
        assert!(result.spec_next_draft_tokens.is_none());
        assert!(result.spec_next_draft_scores.is_none());
        assert!(result.spec_verify_lengths.is_none());
    }

    fn table(by: TableKey, points: &[(usize, f64, f64)]) -> StepCost {
        StepCost {
            table: Some(Table {
                by,
                points: (points.iter())
                    .map(|&(at, fixed_ms, pair_ms)| TablePoint {
                        at,
                        fixed_ms,
                        pair_ms,
                    })
                    .collect(),
            }),
            ..StepCost::default()
        }
    }

    fn load(rows: usize, tokens: usize, pairs: u64) -> ReplicaLoad {
        ReplicaLoad {
            rows,
            tokens,
            pairs,
        }
    }

    /// A table prices a measured row count from its own point, one between
    /// two points along the line between them at the step's pairs, and one
    /// outside every point from the nearest, which counts as extrapolated.
    #[test]
    fn a_table_interpolates_between_its_points() {
        let cost = table(
            TableKey::Rows,
            &[(1, 8.0, 0.0), (8, 12.0, 0.01), (16, 15.0, 0.02)],
        );
        let ms = |rows, pairs| cost.ms(&load(rows, rows, pairs));
        assert!((ms(8, 100_000_000) - 13.0).abs() < 1e-9);
        // Halfway from 8 to 16 rows at 100 M pairs: (13 + 17) / 2.
        assert!((ms(12, 100_000_000) - 15.0).abs() < 1e-9);
        assert!((ms(32, 0) - 15.0).abs() < 1e-9);
        assert!(!cost.outside_table(&load(12, 12, 0)));
        assert!(cost.outside_table(&load(32, 32, 0)));
        let prefill = table(TableKey::Tokens, &[(64, 28.0, 0.016), (8000, 117.0, 0.016)]);
        let halfway = prefill.ms(&load(1, 4032, 0));
        assert!((halfway - 72.5).abs() < 1e-9, "{halfway}");
    }

    /// A table prices the step alone, ascends, and takes time at every point.
    #[test]
    fn a_table_is_refused_unless_it_prices_every_step() {
        let ok = table(TableKey::Rows, &[(1, 8.0, 0.0), (8, 12.0, 0.01)]);
        assert_eq!(ok.validate("c"), Ok(()));
        let unsorted = table(TableKey::Rows, &[(8, 12.0, 0.0), (1, 8.0, 0.0)]);
        assert!(unsorted.validate("c").is_err());
        let free = table(TableKey::Tokens, &[(64, 0.0, 0.0)]);
        assert!(free.validate("c").is_err());
        let mixed = StepCost {
            fixed_ms: 1.0,
            ..ok
        };
        assert!(mixed.validate("c").is_err());
    }

    /// A verify row returns its accepted drafts and one more token, at the
    /// measured share per position, and every row its next drafts.
    #[test]
    fn a_verify_row_accepts_drafts_at_the_measured_shares() {
        let shares = vec![0.8, 0.6, 0.4, 0.2, 0.1];
        let mut acceptance = Acceptance::new(vec![(None, shares.clone())], 7);
        let mut at_least = [0_u32; 6];
        let rows = 20_000;
        for _ in 0..rows / 4 {
            let mut batch = ReadyBatch::default();
            for _ in 0..4 {
                batch.sequences.push(row(1, 64, false));
            }
            batch.spec_plan = SpecStepPlan::Verify { k: 5 };
            let result = forward(batch, Some(&mut acceptance), None, &HashMap::new());
            let drafts = result.spec_next_draft_tokens.expect("next drafts");
            assert!(drafts.iter().all(|row| row.len() == 5));
            for tokens in &result.sampled_tokens {
                assert!((1..=6).contains(&tokens.len()));
                for count in &mut at_least[..tokens.len()] {
                    *count += 1;
                }
            }
        }
        for (j, share) in shares.iter().enumerate() {
            let measured = f64::from(at_least[j + 1]) / f64::from(rows);
            assert!((measured - share).abs() < 0.01, "position {j}: {measured}");
        }
        // A prefill row takes one token whatever the plan.
        let mut batch = ReadyBatch::default();
        batch.sequences.push(row(64, 0, true));
        batch.spec_plan = SpecStepPlan::Context;
        let result = forward(batch, Some(&mut acceptance), None, &HashMap::new());
        assert_eq!(result.sampled_tokens[0].len(), 1);
        assert_eq!(result.spec_next_draft_tokens.expect("drafts")[0].len(), 5);
    }
}
