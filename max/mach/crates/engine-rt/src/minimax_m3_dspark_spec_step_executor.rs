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
//! MiniMax-M3.1's fused `DSpark` graph (`dspark_minimax_m3_graph`): verify
//! `K + 1` tokens per row on the target, accept, write the drafter's context
//! from the target's taps, and draft the next 7-wide block, in one launch.
//!
//! The input layout is [`DsparkSlots`], checked against the export's sidecar
//! before the adapter exists and staged by
//! [`DsparkInputMap`](crate::minimax_m3_dspark_input_map::DsparkInputMap).
//! What differs from the block adapter:
//!
//! - The target's MSA groups take M3's device-resident dispatch record
//!   `[batch_size, max_cache_valid_len]`, not the host split-K record.
//! - Their host `max_cache_length` is one per-deployment ceiling on every
//!   step, never the batch's reach. The MSA indexer sizes its top-k chunking
//!   from that scalar and ties resolve differently at different bounds, so a
//!   bound that follows the batch makes a request's tokens depend on what it
//!   is batched with. The ceiling is `max_seq_len + K + 1`, the furthest a
//!   verify row reaches, which the spec MEF's score scratch covers.
//! - The indexer score scratch is the spec MEF's own, sized for
//!   `max_batch_size x (K + 1)` scored rows. An export sized for one row per
//!   request, as a base graph's is, would be overrun by a verify step.
//!
//! A stochastic export takes sampled rows, each with its own seed,
//! temperature, top-k and top-p, which the acceptance reads per row; a greedy
//! export, kept for parity runs, refuses them. A sampled-proposal export
//! draws each draft from the drafter's distribution and keeps that
//! distribution per request for the next verify.
//!
//! Width-one decode replays captured graphs, keyed by [`DsparkShape`]. With
//! overlap, a launch stages host state into the captured map, the M3 DP
//! helper feeds the in-flight step's tokens, drafts and accepted counts in
//! place, and the replay follows on the same stream. Context forwards run
//! eagerly.
//!
//! Captured steps pad all replicas, including DP2, to a shared row bucket.
//! Inert padding rows claim no KV and never feed or return outputs.
//!
//! `Executor::initialize_minimax_m3_dspark_spec` loads it, binding the
//! adapted target checkpoint and drafter host-origin.

use std::{any::Any, cell::Cell, sync::Arc};

use engine_core::{
    CompiledModelHandle, Dtype, ModelHandle, ReadyBatch, RuntimeBridge, TensorHandle,
    TensorMapHandle,
    minimax_m3_dspark_contract::{
        DRAFT_KV_GROUP, DsparkSlots, PACKED_KV_DTYPE, check_inputs, counts_expert_load,
    },
    mixed_step_split::MixedStepSplitInputs,
    phase,
    phase::Phase,
    request::RequestId,
    sampled_proposals::ProbsLayout,
};
use engine_safetensors::WeightLoader;
use engine_spec_step::{SpecStepError, SpecStepInputs, SpecStepOutputs};

use crate::{
    WarmupCapture,
    dp_spec::{self, ReplicaPadding, padded_mapping},
    ep_init::EpHandshake,
    gemma_mtp_spec_step_executor::{
        SpecCapturedReadback, SpecPrevOutputs, SpecReadback, stage_readback,
    },
    graph_input_stager::{Input, Sent, stage_fresh},
    kv_leaves::{KvSrc, UnifiedKv},
    minimax_m3_dspark_input_map::{
        DsparkConstants, DsparkInputMap, DsparkShape, DsparkStepPlan, kv_layer_partitions,
    },
    overlap_executor::OverlapRefusals,
    pinned_host::BitmaskFill,
    spec_capture::{
        self, Attempt, Candidate, CaptureCtx, CaptureShape, Eviction, LegacyPolicy, PadSupport,
        SpecCaptureAdapter, SpecCaptureManager, UnitKey,
    },
    spec_context_overlap::{ContextMapStaging, run_context_step},
    spec_probability_store::{
        FIRST_DISTRIBUTIONS_OUTPUT, ProposalStores, SAVE_HEADROOM_BYTES, SpecProbabilityStore,
    },
    spec_runtime::{
        ConfidenceReadback, ConfidenceReadbackStaged, ConfidenceStep, ContextFeed, ContextStaging,
        ContextSubmit, PromptRows, RuntimeSpecStepExecutor, SpecContextForward, SpecOverlapHelpers,
        SpecPredecessor, per_row_context_inputs,
    },
};

/// Capture keys this adapter mints, distinct from other adapters' ordinals.
const CAPTURE_KEY_TAG: u64 = 0x4d33_d500_0000_0000;

/// The env var that overrides replica padding for this adapter.
const PAD_REPLICAS_ENV: &str = "MACH_M3_DSPARK_PAD_REPLICAS";

/// Replica `replica`'s padding row id. Warmup's synthetic ids start at
/// `u64::MAX - 1000`; the scheduler's count up from zero.
fn pad_scratch_id(replica: usize) -> RequestId {
    dp_spec::pad_scratch_id(replica)
}

fn pad_replicas_from_env(data_parallel_degree: usize) -> bool {
    data_parallel_degree > 1 && std::env::var(PAD_REPLICAS_ENV).as_deref() != Ok("0")
}

/// A width-one decode step with every replica grown to the same row count.
struct ReplicaPadded {
    batch: ReadyBatch,
    inputs: SpecStepInputs,
    /// Each real row's padded row, in the real batch's order.
    rows: Vec<usize>,
    /// Proposal-store keys per padded row: a real row keeps its request's
    /// id, a padding row gets a placeholder.
    store_ids: Vec<RequestId>,
}

/// Pads to a shared bucket and keeps padding proposals separate from real requests.
/// The null-page rows claim no KV ([`dp_spec::pad_replicas_to`]).
fn pad_replicas(
    batch: &ReadyBatch,
    inputs: &SpecStepInputs,
    scratch: &[RequestId],
    unified: Option<&UnifiedKv>,
    width: usize,
) -> ReplicaPadded {
    let padded = dp_spec::pad_replicas_to(batch, inputs, scratch, unified, width);
    let mut real = vec![false; padded.batch.batch_size()];
    for &row in &padded.rows {
        real[row] = true;
    }
    let store_ids = padded
        .batch
        .sequences
        .iter()
        .zip(&real)
        .enumerate()
        .map(|(row, (seq, &real))| {
            if real {
                seq.id
            } else {
                SpecProbabilityStore::unheld_id(row)
            }
        })
        .collect();
    ReplicaPadded {
        batch: padded.batch,
        inputs: padded.inputs,
        rows: padded.rows,
        store_ids,
    }
}
/// The outputs of the real rows, which sit at `rows` of a padded step.
fn real_outputs(outputs: &SpecStepOutputs, rows: &[usize]) -> SpecStepOutputs {
    dp_spec::real_spec_outputs(outputs, rows)
}

/// Logs why a step was refused; the error itself names no reason.
fn refused(reason: &str) -> SpecStepError {
    tracing::error!(reason, "MiniMax-M3 DSpark step refused");
    SpecStepError::BackendUnavailable
}

/// What the export fixes and the adapter must agree with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DsparkExport {
    pub n_devices: usize,
    pub data_parallel_degree: usize,
    pub expert_parallel: bool,
    /// The target's main KV cache dtype (MAX spelling, e.g. `float8_e4m3fn`).
    pub target_kv_dtype: &'static str,
    /// K: drafts verified per step, equal to the drafter's anchor block.
    pub spec_k: usize,
    pub max_batch_size: usize,
    pub max_seq_len: usize,
    pub hidden_size: usize,
    pub max_image_embedding_rows: usize,
}

/// One captured shape's own state. Consecutive overlap steps of the same
/// shape share it: every input a replay reads is written in stream order
/// behind the step in flight (see `minimax_m3_dspark_input_map`).
struct CapturedStep {
    inputs: DsparkInputMap,
    outputs: TensorMapHandle,
}

/// A replay needs its exact shape captured: the shape holds the split-K
/// count, not the length, so one capture per count covers its band.
impl UnitKey for DsparkShape {}

struct InFlight {
    /// This launch's entry in the capture manager's in-flight set, which
    /// spares `key` from eviction until the step retires.
    seq: u64,
    event: crate::spec_capture::OverlapEvent,
    /// The capture this step replayed, spared by eviction while the next
    /// feed reads its outputs. `None` for a step that ran eager.
    key: Option<u64>,
    outputs: SpecPrevOutputs,
    readback: SpecCapturedReadback,
    /// The confidence outputs this launch staged, `None` per output the
    /// boot's sidecar pairing did not admit.
    confidence: ConfidenceReadbackStaged,
    /// The real rows' inputs.
    inputs: SpecStepInputs,
    /// The real rows' map from the step before.
    mapping: Vec<i64>,
    /// Each real row's row in the launched step, and that step's row count.
    rows: Vec<usize>,
    launched_rows: usize,
    fed: bool,
    _feed_map: Option<TensorMapHandle>,
    /// The eager arm's staged inputs, which the forward reads.
    _eager_inputs: Option<DsparkInputMap>,
    tensors: Vec<TensorHandle>,
    _splits: Vec<i64>,
}

impl SpecPredecessor for InFlight {
    fn view(&self) -> crate::spec_runtime::PredecessorView<'_> {
        crate::spec_runtime::PredecessorView {
            num_accepted: &self.outputs.num_accepted,
            next_tokens: &self.outputs.next_tokens,
            next_draft: &self.outputs.next_draft,
            rows: Some(&self.rows),
            launched_rows: self.launched_rows,
            capture_key: self.key,
        }
    }
}

/// The step an overlapped launch feeds from.
enum Fed<'a, 'c> {
    /// This adapter's verify step in flight.
    Own(&'a InFlight),
    /// A context step in flight on the shared chain.
    Context(&'a ContextFeed<'c>),
}

impl Fed<'_, '_> {
    fn own(&self) -> Option<&InFlight> {
        match self {
            Self::Own(step) => Some(*step),
            Self::Context(_) => None,
        }
    }

    fn view(&self) -> crate::spec_runtime::PredecessorView<'_> {
        match self {
            Self::Own(step) => step.view(),
            Self::Context(context) => context.view(),
        }
    }
}

/// Overlap launches that run eager because no capture serves their shape.
/// The shapes whose capture failed, which run eager from then on, are the
/// capture manager's failed keys.
#[derive(Default)]
struct EagerLaunches {
    /// Launches that ran eager, for the power-of-two log.
    count: u64,
}

/// The widest replica a capture may still try, in rows.
///
/// Every capture holds the eager room free while it records, so a record that
/// runs out of memory ran out above that floor. What it allocated before it
/// failed stays on MLRT's graph free list, which never returns it to eager
/// allocations, and neither does releasing captured graphs. So each retry of a
/// shape at least that wide takes room from eager forwards and can never
/// succeed: a capture's workspaces only grow with its rows. On a loaded M3.1
/// `DSpark` EP8/DP2 server the boot capture stopped near 59 rows a replica, and
/// serving retried 60, 61, 62 and 64 rows until an eager step had no room.
///
/// The ceiling is the narrowest replica whose record failed. Shapes at or past
/// it run eager without a capture attempt; narrower ones keep capturing, from
/// the retained pool the boot sized.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct CaptureRowCeiling(Option<usize>);

impl CaptureRowCeiling {
    fn widest(shape: &DsparkShape) -> usize {
        shape.rows.iter().copied().max().unwrap_or(0)
    }

    /// Whether `shape` may try a capture.
    fn admits(self, shape: &DsparkShape) -> bool {
        self.0.is_none_or(|ceiling| Self::widest(shape) < ceiling)
    }

    /// A record of `shape` failed: nothing as wide is tried again.
    fn failed(&mut self, shape: &DsparkShape) {
        let widest = Self::widest(shape);
        self.0 = Some(self.0.map_or(widest, |ceiling| ceiling.min(widest)));
    }
}

/// The adapter. Field order is drop order: the captures and the model before
/// the compiled program, all before the drafter's mmap the model reads at
/// execute time.
pub struct MiniMaxM3DsparkSpecStepExecutor {
    captures: SpecCaptureManager<DsparkShape, CapturedStep>,
    model: Option<ModelHandle>,
    compiled: Option<CompiledModelHandle>,
    export: DsparkExport,
    slots: DsparkSlots,
    /// Whether the graph declares the mixed-step split records and whether steps
    /// fill them.
    mixed_step_split: MixedStepSplitInputs,
    /// `[index heads per device, rows, blocks]`, as the export declares it.
    scratch_shape: [i64; 3],
    signal_bytes: i64,
    /// One EP counter buffer's bytes, on an EP export.
    ep_counter_bytes: Option<u64>,
    /// Each EPLB expert-load tally's declared shape, on an export that counts.
    expert_load_shape: Option<Vec<i64>>,
    /// The target groups' host `max_cache_length` on every step.
    indexer_max_cache_length: u32,
    /// Whether the graph's acceptance samples each row with its own seed,
    /// temperature, top-k and top-p (a stochastic export); a greedy one
    /// verifies by argmax and must not take sampled rows.
    samples_rows: bool,
    boot: crate::spec_runtime::BootSwitches,
    /// The per-row score pair's declared width, which a per-row export's
    /// every step stages at; `None` on a plain export.
    score_width: Option<usize>,
    constants: Option<DsparkConstants>,
    /// Each live request's last proposal distribution, for a sampled export.
    probabilities: Option<ProposalStores>,
    vocab_size: usize,
    sampleable_vocab: usize,
    /// Shapes this wide or wider run eager: a record that wide failed.
    capture_rows: CaptureRowCeiling,
    padding: ReplicaPadding,
    /// What a request without its own sampling resolves to; boot captures key on it.
    capture_sampling: engine_core::config::SamplerConfig,
    readbacks: [SpecReadback; 2],
    launch_parity: usize,
    readback_fallback_warned: bool,
    /// The paired outputs determine which confidence tensors a verify step reads.
    confidence_outputs: engine_core::config::ConfidenceOutputs,
    /// Keeps confidence copies alive until overlap retirement.
    confidence: ConfidenceReadback,
    /// How often each reason has sent an overlap launch back to a sync step.
    overlap_refusals: OverlapRefusals,
    eager: EagerLaunches,
    previous_drafts: Option<SpecStepOutputs>,
    /// The target's and drafter's mmaps, and the adaptations' owned bytes,
    /// which the model reads for its life.
    weight_loaders: Vec<WeightLoader>,
    owned_weights: Vec<Vec<u8>>,
    /// The unified KV cache, when the executor was built over it
    /// ([`RuntimeSpecStepExecutor::set_unified_kv`]).
    unified: Option<UnifiedKv>,
    /// Tokens of the padding rows `padded` added since the EPLB sampler last
    /// took them ([`RuntimeSpecStepExecutor::take_padding_tokens`]).
    padding_tokens: Cell<u64>,
    /// What a synchronous context step stages from; an overlapped one stages
    /// from the executor's.
    context_staging: ContextStaging,
    /// The next overlap launch's in-flight sequence number.
    next_launch: u64,
    dropped_overlap: crate::spec_capture::DroppedOverlap,
}

/// What a context step's forward reads, and the rows and replica bounds its
/// proposals save under.
struct DsparkContext {
    _map: DsparkInputMap,
    ids: Vec<RequestId>,
    splits: Vec<usize>,
}

fn static_shape(manifest: &serde_json::Value, slot: usize) -> Option<Vec<i64>> {
    manifest["inputs"]
        .as_array()?
        .iter()
        .find(|i| i["index"].as_u64() == u64::try_from(slot).ok())?["shape"]
        .as_array()?
        .iter()
        .map(serde_json::Value::as_i64)
        .collect()
}

/// Checks the static width so every step can stage the declared score pair.
fn declared_score_width(
    manifest: &serde_json::Value,
    scores: Option<usize>,
) -> Result<Option<usize>, String> {
    let Some(scores) = scores else {
        return Ok(None);
    };
    let shape = |slot: usize| {
        manifest["inputs"]
            .as_array()
            .and_then(|inputs| {
                inputs
                    .iter()
                    .find(|i| i["index"].as_u64() == u64::try_from(slot).ok())
            })
            .and_then(|i| i["shape"].as_array())
            .cloned()
    };
    let width = shape(scores)
        .and_then(|shape| match shape.as_slice() {
            [_, width] => width.as_i64(),
            _ => None,
        })
        .filter(|width| *width > 0)
        .and_then(|width| usize::try_from(width).ok())
        .ok_or_else(|| {
            "the per-row spec MEF declares its draft_scores at no static width: \
             a per-row verify's scores sit at [rows, width], the width its \
             export fixed"
                .to_owned()
        })?;
    let coeffs = shape(scores + 1)
        .and_then(|shape| match shape.as_slice() {
            [coeffs] => coeffs.as_i64(),
            _ => None,
        })
        .filter(|coeffs| *coeffs > 0)
        .and_then(|coeffs| usize::try_from(coeffs).ok())
        .ok_or_else(|| {
            "the per-row spec MEF declares its draft_score_coeffs at no static \
             width: a per-row verify's coefficients sit at [width + 1] beside \
             its scores"
                .to_owned()
        })?;
    if coeffs != width + 1 {
        return Err(format!(
            "the per-row spec MEF declares its draft_score_coeffs at \
             [{coeffs}], not one past its scores' width {width}"
        ));
    }
    Ok(Some(width))
}

/// One int32 EP counter buffer's bytes, which an EP export declares
/// statically; `None` for an export without EP inputs.
fn ep_counter_bytes(
    manifest: &serde_json::Value,
    slot: Option<usize>,
) -> Result<Option<u64>, String> {
    slot.map(|slot| {
        static_shape(manifest, slot)
            .and_then(|s| match s.as_slice() {
                [elems] if *elems > 0 => Some(*elems),
                _ => None,
            })
            .and_then(|elems| u64::try_from(elems).ok())
            .map(|elems| elems * 4)
            .ok_or_else(|| "the spec MEF does not size its EP counters statically".to_owned())
    })
    .transpose()
}

/// Checks an EP export's DP split against the parallel contract its sidecar
/// records; DP without EP is refused.
fn check_parallel_layout(
    export: &DsparkExport,
    manifest: &serde_json::Value,
) -> Result<(), String> {
    let n = export.n_devices;
    if export.expert_parallel {
        let dp = export.data_parallel_degree;
        if n != 8 || dp < 2 || !n.is_multiple_of(dp) {
            return Err(format!(
                "M3.1 DSpark EP needs eight devices split into DP replicas, not {n} at DP{dp}"
            ));
        }
        let contract = manifest
            .get("m31_dspark_contract")
            .ok_or("missing M3.1 DSpark parallel contract")?;
        for (key, expected) in [
            ("data_parallel_degree", dp),
            ("tensor_parallel_degree", n / dp),
        ] {
            if contract.get(key).and_then(serde_json::Value::as_u64) != u64::try_from(expected).ok()
            {
                return Err(format!("M3.1 DSpark EP8 DP{dp} requires {key}={expected}"));
            }
        }
        // Experts may span nodes: each node exports its eight devices' share.
        let ep_size = contract.get("ep_size").and_then(serde_json::Value::as_u64);
        if !ep_size.is_some_and(|ep| ep >= 8 && ep % 8 == 0) {
            return Err(format!(
                "M3.1 DSpark EP8 DP{dp} requires ep_size a multiple of 8"
            ));
        }
    } else if export.data_parallel_degree != 1 {
        return Err("DSpark DP requires EP".into());
    }
    Ok(())
}

/// Fills the split records an export's KV leaves declare, unless
/// `MODULAR_MIXED_STEP_SPLIT=0`.
fn mixed_step_split_mode(slots: &DsparkSlots) -> MixedStepSplitInputs {
    let mode = MixedStepSplitInputs::from_env(slots.kv_mixed_step_split);
    tracing::info!(mixed_step_split = ?mode, "M3.1 DSpark mixed-step split inputs");
    mode
}

/// The shape every device's EPLB expert-load tally declares, from the first
/// of `n_devices` slots at `first`; `None` on an export that does not count.
fn expert_load_shape(
    manifest: &serde_json::Value,
    first: Option<usize>,
    n_devices: usize,
) -> Result<Option<Vec<i64>>, String> {
    first
        .map(|first| {
            let shape = static_shape(manifest, first)
                .filter(|s| s.len() == 2 && s.iter().all(|&d| d > 0))
                .ok_or("the spec MEF does not size its expert-load tallies statically")?;
            match (1..n_devices)
                .find(|d| static_shape(manifest, first + d).as_ref() != Some(&shape))
            {
                Some(d) => Err(format!("the spec MEF's tally {d} is not {shape:?}")),
                None => Ok(shape),
            }
        })
        .transpose()
}

/// Captured shapes retained at once. Each holds its own transient memory, so
/// the bound trades recapture latency against device memory.
fn capture_limit_from_env(max_rows: usize) -> usize {
    dp_spec::capture_limit(
        "MACH_M3_DSPARK_CAPTURE_LIMIT",
        // Boot targets average about four split-K counts per rung; the rest is
        // on-demand headroom.
        (5 * dp_spec::m3_capture_row_ladder(max_rows).len()).max(32),
    )
}

impl DsparkExport {
    /// Where the sidecar keeps the proposal distributions, once it agrees with
    /// this engine's replicas. The slot arity alone cannot tell one replica
    /// count from another.
    fn probs_layout(&self, manifest: &serde_json::Value) -> Result<Option<ProbsLayout>, String> {
        let layout = engine_core::minimax_m3_dspark_contract::declared_probs_layout(
            manifest,
            self.n_devices,
        )
        .map_err(|err| err.to_string())?;
        if let Some(ProbsLayout::PerReplica { replicas }) = layout
            && replicas != self.data_parallel_degree
        {
            return Err(format!(
                "the spec MEF keeps proposal distributions on {replicas} replicas; this engine \
                 runs DP{}",
                self.data_parallel_degree
            ));
        }
        Ok(layout)
    }
}

impl MiniMaxM3DsparkSpecStepExecutor {
    /// Builds the adapter once the export's sidecar is known to describe the
    /// graph it wires, with a score scratch sized for this deployment's
    /// verify steps.
    ///
    /// # Errors
    /// Another graph, layout or KV dtype; a scratch or signal buffer the
    /// manifest does not size statically; or a scratch with fewer rows than
    /// `max_batch_size x (K + 1)`.
    #[allow(clippy::too_many_lines)]
    pub fn new(export: DsparkExport, manifest: &serde_json::Value) -> Result<Self, String> {
        let n = export.n_devices;
        check_inputs(manifest, n, export.target_kv_dtype).map_err(|e| e.to_string())?;
        check_parallel_layout(&export, manifest)?;
        let probs_layout = export.probs_layout(manifest)?;
        let packed = export.target_kv_dtype == PACKED_KV_DTYPE;
        let slots = DsparkSlots::with_expert_load(
            n,
            export.expert_parallel,
            probs_layout,
            packed,
            counts_expert_load(manifest),
        )
        .with_declared_mixed_step_split(manifest)
        .with_declared_per_row_verify(manifest);
        let scratch: [i64; 3] = static_shape(manifest, slots.indexer_score_scratch)
            .and_then(|s| s.try_into().ok())
            .ok_or("the spec MEF does not size its indexer score scratch statically")?;
        let rows =
            export.max_batch_size.div_ceil(export.data_parallel_degree) * (export.spec_k + 1);
        if scratch.iter().any(|&d| d <= 0) || usize::try_from(scratch[1]).ok() != Some(rows) {
            return Err(format!(
                "the spec MEF's indexer score scratch {scratch:?} does not hold \
                 max_batch_size x (K + 1) = {rows} scored rows"
            ));
        }
        let signal_bytes = static_shape(manifest, slots.signal_buffer)
            .and_then(|s| (s.len() == 1 && s[0] > 0).then_some(s[0]))
            .ok_or("the spec MEF does not size its signal buffers statically")?;
        let ep_counter_bytes = ep_counter_bytes(manifest, slots.ep_atomic_counters)?;
        let expert_load_shape = expert_load_shape(manifest, slots.eplb_expert_load, n)?;
        let indexer_max_cache_length = u32::try_from(export.max_seq_len + export.spec_k + 1)
            .map_err(|_| "max_seq_len + K + 1 does not fit u32".to_owned())?;
        let per_row = manifest
            .get("per_row_sampling_acceptance")
            .and_then(serde_json::Value::as_bool)
            == Some(true);
        let samples_rows = match manifest.get("acceptance_mode").and_then(|v| v.as_str()) {
            Some("greedy") => false,
            Some("stochastic") if per_row => true,
            other => {
                return Err(format!(
                    "the spec MEF declares acceptance {other:?} (per-row sampling: {per_row}); \
                     the adapter takes a greedy export or a per-row stochastic one"
                ));
            }
        };
        if slots.draft_probs.is_some() && !samples_rows {
            return Err("sampled draft proposals require stochastic acceptance".to_owned());
        }
        let score_width = declared_score_width(manifest, slots.draft_scores)?;
        if let Some(width) = score_width
            && width != export.spec_k
        {
            // The pair stages at the exported K; a different declared
            // width is an artifact mismatch.
            return Err(format!(
                "the per-row spec MEF declares its draft_scores {width} wide; this route stages \
                 the pair at the exported K={}, the width its drafter proposes",
                export.spec_k
            ));
        }
        let pad_replicas =
            export.expert_parallel && pad_replicas_from_env(export.data_parallel_degree);
        let capture_limit =
            capture_limit_from_env(export.max_batch_size.div_ceil(export.data_parallel_degree));
        Ok(Self {
            captures: SpecCaptureManager::new(LegacyPolicy::new(capture_limit)),
            model: None,
            compiled: None,
            export,
            mixed_step_split: mixed_step_split_mode(&slots),
            slots,
            scratch_shape: scratch,
            signal_bytes,
            ep_counter_bytes,
            expert_load_shape,
            indexer_max_cache_length,
            samples_rows,
            boot: crate::spec_runtime::BootSwitches::default(),
            score_width,
            constants: None,
            probabilities: None,
            vocab_size: 0,
            sampleable_vocab: 0,
            capture_rows: CaptureRowCeiling::default(),
            capture_sampling: engine_core::config::SamplerConfig::default(),
            padding: if pad_replicas {
                ReplicaPadding::Unreserved
            } else {
                ReplicaPadding::Off
            },
            readbacks: [SpecReadback::new(), SpecReadback::new()],
            launch_parity: 0,
            readback_fallback_warned: false,
            confidence_outputs: engine_core::config::ConfidenceOutputs::default(),
            confidence: ConfidenceReadback::new(),
            overlap_refusals: OverlapRefusals::default(),
            eager: EagerLaunches::default(),
            previous_drafts: None,
            weight_loaders: Vec::new(),
            owned_weights: Vec::new(),
            unified: None,
            context_staging: ContextStaging::default(),
            padding_tokens: Cell::new(0),
            next_launch: 0,
            dropped_overlap: crate::spec_capture::DroppedOverlap::default(),
        })
    }

    /// Keeps the weight memory the model reads alive for its lifetime.
    pub fn retain_weight_storage(&mut self, loaders: Vec<WeightLoader>, owned: Vec<Vec<u8>>) {
        self.weight_loaders = loaders;
        self.owned_weights = owned;
    }

    /// Lets width-one decode replay captured graphs, and so take overlap.
    pub fn enable_capture(&mut self, enabled: bool) {
        self.boot.capture = enabled;
    }

    /// The engine's default sampling, which picks the boot captures' bucket.
    pub fn set_capture_sampling(&mut self, sampling: engine_core::config::SamplerConfig) {
        self.capture_sampling = sampling;
    }

    /// Whether the boot serves an adaptive verify-width list.
    pub fn set_adaptive_width(&mut self, adaptive_width: bool) {
        self.boot.adaptive_width = adaptive_width;
    }

    /// Uses the declarations validated during boot to drive confidence readback.
    pub fn set_confidence_outputs(&mut self, outputs: engine_core::config::ConfidenceOutputs) {
        self.confidence_outputs = outputs;
    }

    /// Why `batch` cannot take the overlapped launch, or `None` if it can.
    fn overlap_refusal(&self, batch: &ReadyBatch, k: usize) -> Option<&'static str> {
        if !self.boot.capture {
            Some("graph capture is off")
        } else if !batch.is_width_one_decode() {
            Some("the batch is not width-one decode")
        } else if !self.width_admitted(k) {
            Some("the verify width is not the exported K or a narrowed prefix of it")
        } else {
            None
        }
    }

    fn refuse_overlap(&mut self, reason: &'static str) -> SpecStepError {
        self.overlap_refusals.refuse("MiniMax-M3 DSpark", reason)
    }

    /// The input slots the export's graph declares.
    #[must_use]
    pub fn slots(&self) -> &DsparkSlots {
        &self.slots
    }

    /// Whether the export draws drafts from the drafter's distribution.
    #[must_use]
    pub fn samples_proposals(&self) -> bool {
        self.slots.draft_probs.is_some()
    }

    /// Device bytes the adapter allocates beyond the KV pools: the score
    /// scratch and the signal buffers, per device. KV sizing must reserve
    /// them.
    #[must_use]
    pub fn reserved_bytes_per_device(&self) -> u64 {
        let scratch: i64 = self.scratch_shape.iter().product::<i64>() * 4;
        u64::try_from(scratch + self.signal_bytes).expect("positive extents")
    }

    /// Per device, the inputs every captured map shares
    /// ([`DsparkConstants`]): the proposal distributions and device 0's
    /// bitmask scratch at the largest captured batch.
    fn shared_input_bytes(&self) -> Vec<usize> {
        let n = self.export.n_devices;
        let dp = self.export.data_parallel_degree.max(1);
        let rows = dp_spec::capture_replica_rows(self.export.max_batch_size, dp) * dp;
        let k = self.export.spec_k;
        let row_probabilities = k * self.vocab_size * 4;
        let mut bytes = vec![0; n];
        match self.slots.probs_layout {
            None => {}
            Some(ProbsLayout::Device0) => bytes[0] += rows * row_probabilities,
            Some(ProbsLayout::PerReplica { .. }) => {
                for r in 0..dp {
                    bytes[r * (n / dp)] += rows.div_ceil(dp) * row_probabilities;
                }
            }
        }
        bytes[0] += rows * (k + 1) * self.sampleable_vocab.div_ceil(32) * 4;
        bytes
    }

    pub fn initialize_runtime(&mut self, rt: &mut dyn RuntimeBridge) -> Result<(), String> {
        if self.constants.is_none() {
            self.constants = Some(DsparkConstants::new(
                rt,
                self.export.n_devices,
                &self.scratch_shape,
                self.signal_bytes,
                self.export.hidden_size,
                self.export.max_image_embedding_rows,
                dp_spec::capture_replica_rows(
                    self.export.max_batch_size,
                    self.export.data_parallel_degree,
                ) * self.export.data_parallel_degree,
            )?);
        }
        Ok(())
    }

    /// Whether a verify width can engage this adapter: the exported K, or a
    /// narrowed prefix of it under adaptive widths.
    fn width_admitted(&self, k: usize) -> bool {
        k == self.export.spec_k
            || (self.boot.adaptive_width && (1..self.export.spec_k).contains(&k))
    }

    fn validate_batch(&self, batch: &ReadyBatch, k: usize) -> Result<(), SpecStepError> {
        let b = batch.batch_size();
        if b == 0 {
            return Err(SpecStepError::EmptyBatch);
        }
        if b > self.export.max_batch_size {
            return Err(refused("batch exceeds the score scratch's rows"));
        }
        // One record per pool leaf: the target's two groups, their scales
        // leaves under a packed cache, and the drafter's.
        if batch.kv_inputs.per_group_dispatch_metadata.len() != self.slots.pool_leaves()
            || batch.kv_inputs.class0().cache_lengths.len() != b
        {
            return Err(refused(
                "the batch carries other KV groups than the target's two, their scales and \
                 the drafter's",
            ));
        }
        // A mixed verify step's prompt rows carry its chunk. An adaptive
        // boot verifies a narrowed prefix of the exported K.
        let width_ok = self.width_admitted(k);
        if k != 0
            && (!width_ok
                || batch
                    .sequences
                    .iter()
                    .any(|s| !s.is_prefilling && s.active_tokens.len() != 1))
        {
            return Err(refused(
                "a verify step needs the exported K or a narrowed prefix of it, \
                 and one anchor token per decode row",
            ));
        }
        if batch.row_offsets.len() != b + 1
            || batch.row_offsets.first().copied() != Some(0)
            || batch.sequences.iter().enumerate().any(|(r, seq)| {
                usize::try_from(batch.row_offsets[r + 1].wrapping_sub(batch.row_offsets[r])).ok()
                    != Some(seq.active_tokens.len())
            })
            || usize::try_from(batch.row_offsets[b]).ok() != Some(batch.tokens.len())
        {
            return Err(refused("row offsets disagree with the batch tokens"));
        }
        if self.export.data_parallel_degree > 1
            && !dp_spec::replica_row_bounds_valid(
                &batch.data_parallel_splits,
                b,
                self.export.data_parallel_degree,
                self.export.max_batch_size,
            )
        {
            return Err(refused("DSpark batch has invalid replica row bounds"));
        }
        let ceiling = u64::from(self.indexer_max_cache_length);
        let past = batch
            .kv_inputs
            .class0()
            .cache_lengths
            .iter()
            .zip(&batch.sequences)
            .any(|(&cached, seq)| {
                u64::from(cached) + u64::try_from(seq.active_tokens.len() + k).expect("fits")
                    > ceiling
            });
        if past {
            return Err(refused(
                "a row reaches past the indexer ceiling the score scratch is sized for",
            ));
        }
        // A greedy export verifies by argmax; a sampled row must not ride it.
        if !self.samples_rows
            && batch
                .sequences
                .iter()
                .any(|s| s.sampling.temperature != 0.0)
        {
            return Err(refused("a row samples at nonzero temperature"));
        }
        Ok(())
    }

    fn ready(&self, inputs: &SpecStepInputs, batch: &ReadyBatch) -> Result<(), SpecStepError> {
        inputs.validate()?;
        self.validate_batch(batch, inputs.k)?;
        if self.model.is_none() || self.compiled.is_none() || self.constants.is_none() {
            return Err(SpecStepError::BackendUnavailable);
        }
        if inputs.batch_size != batch.batch_size() {
            return Err(refused("step inputs disagree with the batch"));
        }
        Ok(())
    }

    /// `padded` steps size the drafter's split-K uniformly across replicas
    /// (see [`DsparkStepPlan::new`]).
    fn plan(
        &self,
        batch: &ReadyBatch,
        k: usize,
        extra: u32,
        kv: KvSrc<'_>,
        padded: bool,
    ) -> DsparkStepPlan {
        let draft_group = self.slots.pool_leaf(DRAFT_KV_GROUP);
        DsparkStepPlan::new(
            batch,
            k,
            self.export.spec_k,
            extra,
            |rows, width, reach| kv_layer_partitions(kv, draft_group, rows, width, reach),
            padded,
        )
    }

    /// The drafter split-K counts `rows` rows of `width` queries reach over a
    /// prefix of at most `max_len` tokens, each with the shortest prefix that
    /// reaches it. A step reads `past_cache` keys past its prefix, so the
    /// count is the KV layer's at that exact reach.
    fn split_k_lengths(
        &self,
        kv: KvSrc<'_>,
        rows: usize,
        width: usize,
        past_cache: usize,
        max_len: usize,
    ) -> Vec<(usize, usize)> {
        let draft_group = self.slots.pool_leaf(DRAFT_KV_GROUP);
        dp_spec::split_k_lengths_by(max_len, |len| {
            let reach = u32::try_from(len + past_cache).expect("reach fits u32");
            kv_layer_partitions(kv, draft_group, rows.max(1), width, reach)
        })
    }

    fn can_pad(&self, batch: &ReadyBatch) -> bool {
        matches!(&self.padding, ReplicaPadding::On(scratch)
            if batch.data_parallel_splits.len() == scratch.len() + 1)
    }

    fn stand_in_uniform_plan(&self, kv: KvSrc<'_>, batch: &ReadyBatch, k: usize) -> bool {
        kv.unified().is_stand_in() && k > 0 && self.can_pad(batch)
    }

    /// `batch` with every replica grown to equal rows, when padding is on.
    fn padded(&self, batch: &ReadyBatch, inputs: &SpecStepInputs) -> Option<ReplicaPadded> {
        match &self.padding {
            ReplicaPadding::On(scratch) if self.can_pad(batch) => {
                let widest = batch
                    .data_parallel_splits
                    .windows(2)
                    .map(|w| w[1] - w[0])
                    .max()
                    .unwrap_or(0);
                let width = dp_spec::capture_row_bucket(
                    widest,
                    dp_spec::capture_replica_rows(self.export.max_batch_size, scratch.len()),
                );
                let padded = pad_replicas(batch, inputs, scratch, self.unified.as_ref(), width);
                let rows = (padded.batch.batch_size() - batch.batch_size()) as u64;
                engine_telemetry::metrics::record_graph_capture_padded_rows("spec", rows);
                self.padding_tokens
                    .set(self.padding_tokens.get() + rows * (1 + inputs.k as u64));
                Some(padded)
            }
            _ => None,
        }
    }

    /// Estimates per-device map allocations before staging can exhaust eager memory.
    /// Captured maps view the shared proposals and bitmask buffers.
    fn map_bytes(
        &self,
        batch: &ReadyBatch,
        drafts_width: usize,
        lut_width: usize,
        captured: bool,
    ) -> Vec<usize> {
        let n = self.export.n_devices;
        let dp = self.export.data_parallel_degree.max(1);
        let rows = batch.batch_size();
        let splits = &batch.data_parallel_splits;
        let local = |d: usize| {
            if dp > 1 && splits.len() == dp + 1 {
                let r = d / (n / dp);
                splits[r + 1] - splits[r]
            } else {
                rows
            }
        };
        let row_probabilities = if captured {
            0
        } else {
            drafts_width * self.vocab_size * 4
        };
        let (global_probabilities, leader_probabilities) = match self.slots.probs_layout {
            None => (0, 0),
            Some(ProbsLayout::Device0) => (rows * row_probabilities, 0),
            Some(ProbsLayout::PerReplica { .. }) => (0, row_probabilities),
        };
        let global = rows * (drafts_width + 4) * 8
            + global_probabilities
            + if captured {
                0
            } else {
                rows * (drafts_width + 1) * self.sampleable_vocab.div_ceil(32) * 4
            };
        let per_replica = n / dp;
        (0..n)
            .map(|d| {
                let leader = if d.is_multiple_of(per_replica) {
                    local(d) * leader_probabilities
                } else {
                    0
                };
                local(d) * self.slots.pool_leaves() * (lut_width + 8) * 4
                    + leader
                    + if d == 0 { global } else { 0 }
            })
            .collect()
    }

    /// Makes room for `need` bytes on each device before they allocate, since
    /// a failed allocation aborts. A freed buffer returns to the pool only
    /// once the stream has passed it and the allocator polls, so a device
    /// short of room first synchronizes; `drain` synchronizes regardless, for
    /// a new shape whose capture waits for the devices anyway. A device still
    /// short then releases the retained captures no step in flight holds.
    fn make_room(&mut self, rt: &mut dyn RuntimeBridge, need: &[usize], drain: bool) {
        let short = |rt: &dyn RuntimeBridge| {
            need.iter()
                .enumerate()
                .any(|(d, &bytes)| rt.free_gpu_memory_bytes_on(d) < bytes + SAVE_HEADROOM_BYTES)
        };
        if drain || short(rt) {
            phase!(Phase::ExecGpuWait);
            phase!(Phase::ExecDeviceSync);
            rt.synchronize_devices();
        }
        if short(rt) {
            self.release_captures(rt);
        }
    }

    /// [`Self::make_room`] for a map staging `batch` at `drafts_width`-wide
    /// draft rows.
    fn make_room_for_map(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        batch: &ReadyBatch,
        drafts_width: usize,
        drain: bool,
    ) {
        let mut need = self.map_bytes(batch, drafts_width, kv.effective_lut_width(), drain);
        // The first captured map allocates the shared inputs at full size.
        if drain
            && !self
                .constants
                .as_ref()
                .is_some_and(DsparkConstants::shared_allocated)
        {
            for (need, shared) in need.iter_mut().zip(self.shared_input_bytes()) {
                *need += shared;
            }
        }
        self.make_room(rt, &need, drain);
    }

    /// A map staged for `batch`, not yet signalled, its staging's [`Sent`] and
    /// any late bitmask fill. `retained` maps back a capture and outlive their
    /// steps, so their device inputs are stable and their bitmask pinned.
    fn staged_map(
        &self,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
        plan: &DsparkStepPlan,
        retained: bool,
    ) -> (DsparkInputMap, Sent, Option<BitmaskFill>) {
        self.staged_map_with(rt, kv, batch, inputs, plan, retained, None)
    }

    /// [`Self::staged_map`], for a context step's map staged from its own
    /// leases when `context` holds them.
    #[allow(clippy::too_many_arguments)]
    fn staged_map_with(
        &self,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
        plan: &DsparkStepPlan,
        retained: bool,
        context: Option<ContextMapStaging>,
    ) -> (DsparkInputMap, Sent, Option<BitmaskFill>) {
        let mut map = DsparkInputMap::new(
            rt,
            &self.slots,
            plan.splits,
            self.export.data_parallel_degree,
            inputs.k,
            self.vocab_size,
            self.sampleable_vocab,
        )
        .with_pinned_host(retained)
        .with_mixed_step_split_inputs(self.mixed_step_split)
        .with_context(context)
        .with_score_width(self.score_width);
        let (sent, late) = self.stage(rt, kv, batch, inputs, plan, &mut map);
        (map, sent, late)
    }

    fn stage(
        &self,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
        plan: &DsparkStepPlan,
        map: &mut DsparkInputMap,
    ) -> (Sent, Option<BitmaskFill>) {
        let (sent, fill) = map.stage(
            rt,
            kv,
            batch,
            inputs,
            plan,
            self.export.spec_k,
            self.indexer_max_cache_length,
            self.constants.as_ref().expect("checked by ready"),
            self.probabilities.as_ref(),
            false,
        );
        debug_assert!(
            fill.as_ref().is_none_or(|fill| fill.late().is_some()),
            "a map no step uses writes in place"
        );
        (sent, fill)
    }

    /// Stages `batch` into retained capture `index`'s own map, behind
    /// `previous` if that step is still running on it.
    #[allow(clippy::too_many_arguments)]
    fn restage(
        &mut self,
        index: usize,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
        plan: &DsparkStepPlan,
        previous: Option<&InFlight>,
    ) -> (Sent, Option<BitmaskFill>) {
        let previous = previous.filter(|p| p.key == Some(self.captures[index].graph));
        let Self {
            captures,
            constants,
            probabilities,
            export,
            indexer_max_cache_length,
            ..
        } = self;
        let constants = constants.as_ref().expect("checked by ready");
        let (sent, fill) = captures[index].payload.inputs.stage(
            rt,
            kv,
            batch,
            inputs,
            plan,
            export.spec_k,
            *indexer_max_cache_length,
            constants,
            probabilities.as_ref(),
            previous.is_some(),
        );
        let Some(fill) = fill else {
            return (sent, None);
        };
        if fill.late().is_some() {
            return (sent, Some(fill));
        }
        let previous = previous.expect("only a map in flight defers its bitmask");
        if let Err(fill) = constants.defer(rt, fill) {
            phase!(Phase::ExecGpuWait);
            phase!(Phase::ExecBitmaskWait);
            rt.event_synchronize(&previous.event);
            fill();
        }
        (sent, None)
    }

    /// Queues gated masks for their mapped rows, or writes the baseline inline.
    fn defer_late(
        &self,
        rt: &mut dyn RuntimeBridge,
        mut fill: BitmaskFill,
        rows: Vec<usize>,
        previous: Option<&InFlight>,
    ) {
        fill.set_rows(Arc::from(rows));
        let late = Arc::clone(fill.late().expect("a gated fill"));
        let constants = self.constants.as_ref().expect("checked by ready");
        if let Err(write) = constants.defer(rt, fill) {
            late.abandon();
            if let Some(previous) = previous {
                phase!(Phase::ExecGpuWait);
                phase!(Phase::ExecBitmaskWait);
                rt.event_synchronize(&previous.event);
            }
            write();
        }
    }

    fn release_finished_probabilities(&mut self, kv: KvSrc<'_>, batch: &ReadyBatch) {
        if let Some(store) = self.probabilities.as_mut() {
            store.release_finished(kv, batch);
        }
    }

    fn save_probabilities(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        ids: &[RequestId],
        splits: &[usize],
        outputs: &mut TensorMapHandle,
        decode: bool,
    ) -> Result<(), SpecStepError> {
        let Some(store) = self.probabilities.as_mut() else {
            return Ok(());
        };
        store
            .save_outputs(rt, ids, splits, outputs, decode, FIRST_DISTRIBUTIONS_OUTPUT)
            .map_err(|_| refused("a sampled-proposal step returned no distributions"))
    }

    fn prepare_probability_save(
        &self,
        rt: &mut dyn RuntimeBridge,
        ids: &[RequestId],
        splits: &[usize],
        decode: bool,
    ) {
        if let Some(store) = &self.probabilities {
            store.prepare_save(rt, ids, splits, decode);
        }
    }

    fn capture_index(&self, shape: DsparkShape) -> Option<usize> {
        self.captures.find(&shape)
    }

    /// Whether `shape`'s capture failed for the process, so its steps run
    /// eager.
    fn capture_failed_for_good(&self, shape: &DsparkShape) -> bool {
        self.captures.hard_declined(shape)
    }

    /// A capture of `shape` failed in the record, not refused for the eager
    /// room: the shape runs eager for the process.
    fn capture_failed(&mut self, shape: &DsparkShape) {
        tracing::warn!(?shape, "M3.1 DSpark capture failed; the shape runs eager");
        self.captures.record(shape, false, Attempt::Failed);
    }

    /// Trims to the count cap and the memory floor, sparing every capture a
    /// step in flight replayed.
    fn trim_captures(&mut self, rt: &mut dyn RuntimeBridge) {
        self.dropped_overlap.drain(rt, self.captures.in_flight());
        // Evicting releases memory only once the devices drain, so a short
        // pool syncs before each check. The floor is read live: serving lowers
        // it after bring-up.
        let floor = rt.capture_headroom().to_vec();
        let model = &self.model;
        self.captures.evict_to_policy(
            rt,
            |rt| {
                if floor.iter().all(|&bytes| bytes == 0) {
                    return false;
                }
                rt.synchronize_devices();
                dp_spec::below_capture_floor(rt, &floor)
            },
            |rt, capture, short| {
                let model = model.as_ref().expect("captured model loaded");
                rt.release_captured_graph(model, capture.graph);
                engine_telemetry::metrics::record_graph_capture_event("spec", "evicted");
                tracing::info!(
                    key = capture.graph,
                    shape = ?capture.shape,
                    below_memory_floor = short,
                    "M3.1 DSpark least-recently-used capture released"
                );
            },
        );
    }

    /// Releases every retained capture no step in flight holds, then drains
    /// the devices so their transient memory returns to the pool: the last
    /// resort of [`Self::make_room`], since retained shapes are a cache and each
    /// holds its own staged buffers. A capture that failed in the record does
    /// not come here: what it took is on the graph free list, which no release
    /// returns (see [`CaptureRowCeiling`]).
    fn release_captures(&mut self, rt: &mut dyn RuntimeBridge) -> usize {
        let model = self.model.as_ref().expect("captured model loaded");
        let released = self
            .captures
            .evict(
                rt,
                Eviction::ReleaseAll,
                |_| false,
                |rt, capture, _| {
                    rt.release_captured_graph(model, capture.graph);
                    engine_telemetry::metrics::record_graph_capture_event("spec", "evicted");
                },
            )
            .released;
        {
            phase!(Phase::ExecGpuWait);
            phase!(Phase::ExecDeviceSync);
            rt.synchronize_devices();
        }
        engine_telemetry::metrics::record_graph_captured_count("spec", self.captures.len() as u64);
        tracing::warn!(
            released,
            retained = self.captures.len(),
            "M3.1 DSpark capture did not fit; released retained captures"
        );
        released
    }

    /// Captures `map` under a fresh key. Capture needs private allocations,
    /// so the devices drain first and release what the previous steps freed.
    /// A `pinned` capture is never evicted and holds no count cap room.
    fn capture(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        shape: DsparkShape,
        mut inputs: DsparkInputMap,
        pinned: bool,
    ) -> Result<usize, SpecStepError> {
        {
            phase!(Phase::ExecGpuWait);
            phase!(Phase::ExecDeviceSync);
            rt.synchronize_devices();
        }
        let key = self.captures.mint_graph_key(CAPTURE_KEY_TAG);
        let model = self
            .model
            .as_ref()
            .ok_or(SpecStepError::BackendUnavailable)?;
        let outputs = rt.capture_graph_with(batch.batch_id, model, key, &mut inputs.map);
        if outputs.is_null() {
            if !rt.capture_refused() {
                self.capture_rows.failed(&shape);
            }
            return Err(refused("graph capture failed"));
        }
        let captured = CapturedStep { inputs, outputs };
        let index = if pinned {
            self.captures.insert_pinned(shape, key, captured)
        } else {
            self.captures.insert(shape, key, captured)
        };
        self.captures.record(&shape, false, Attempt::Captured);
        engine_telemetry::metrics::record_graph_captured_count("spec", self.captures.len() as u64);
        engine_telemetry::metrics::record_graph_capture_event("spec", "captured");
        tracing::info!(
            key,
            ?shape,
            retained = self.captures.len(),
            "M3.1 DSpark decode shape captured"
        );
        Ok(index)
    }

    fn touch(&mut self, index: usize) -> u64 {
        self.captures.touch(index)
    }

    fn run_eager(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
    ) -> TensorMapHandle {
        // The stand-in decode measures the padded capture's partition plan.
        let uniform = self.stand_in_uniform_plan(kv, batch, inputs.k);
        // A per-row step's drafter computes the exported K proposals
        // whatever the rung, so the plan rides at the staged drafts width.
        let plan = self.plan(batch, inputs.drafts_width(), 0, kv, uniform);
        if kv.unified().is_stand_in() {
            tracing::info!(splits = ?plan.splits, partitions = ?plan.partitions,
                draft_reach = ?plan.draft_reach, target_width = ?plan.target_width,
                "DSpark eager decode warmup plan");
        }
        self.make_room_for_map(rt, kv, batch, inputs.drafts_width(), false);
        let (mut map, _sent, late) = self.staged_map(rt, kv, batch, inputs, &plan, false);
        debug_assert!(
            late.is_none(),
            "a synchronous step abandons its gated masks"
        );
        let model = self.model.as_ref().expect("checked by ready");
        rt.execute_model_with(batch.batch_id, model, &mut map.map)
    }

    /// The fused verify step without a captured graph. `ids` key each row's
    /// saved proposal distribution.
    fn decode_eager(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
        ids: &[RequestId],
    ) -> Result<SpecStepOutputs, SpecStepError> {
        // A per-row layout binds the score pair on every step; a step
        // with no scores to rank takes the zeroed carrier here too.
        let inputs = per_row_context_inputs(self.slots.draft_scores.is_some(), inputs);
        let inputs = inputs.as_ref();
        let mut output = self.run_eager(rt, kv, batch, inputs);
        // The readback carries the per-row lengths and scores the overlap
        // retire does: each row is bounded by its own length.
        let parsed = crate::spec_runtime::parse_sync_spec_outputs(
            rt,
            &mut output,
            self.confidence_outputs,
            inputs.batch_size,
            inputs.k,
            inputs.next_k,
        );
        self.prepare_probability_save(rt, ids, &batch.data_parallel_splits, true);
        self.save_probabilities(rt, ids, &batch.data_parallel_splits, &mut output, true)?;
        parsed
    }

    /// A width-one verify step on a captured graph, padded to equal replica
    /// rows when padding is on. Returns the real rows' outputs.
    fn decode_captured<const REPLAY_ONLY: bool>(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        if let Some(padded) = self.padded(batch, inputs) {
            self.decode_captured_rows::<REPLAY_ONLY>(
                rt,
                kv,
                &padded.batch,
                &padded.inputs,
                &padded.store_ids,
                true,
            )
            .map(|outputs| real_outputs(&outputs, &padded.rows))
        } else {
            let ids: Vec<_> = batch.sequences.iter().map(|s| s.id).collect();
            self.decode_captured_rows::<REPLAY_ONLY>(rt, kv, batch, inputs, &ids, false)
        }
    }

    fn decode_captured_rows<const REPLAY_ONLY: bool>(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: KvSrc<'_>,
        batch: &ReadyBatch,
        inputs: &SpecStepInputs,
        ids: &[RequestId],
        padded: bool,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        // The plan rides at the staged drafts width; the shape key still
        // reads the rung, so each width keys its own capture.
        let plan = self.plan(batch, inputs.drafts_width(), 0, kv, padded);
        let shape = plan.shape(inputs);
        let existing = self.capture_index(shape);
        engine_telemetry::metrics::record_graph_capture_replay_outcome("spec", existing.is_some());
        let index = if let Some(index) = existing {
            let (_sent, late) = self.restage(index, rt, kv, batch, inputs, &plan, None);
            debug_assert!(
                late.is_none(),
                "a synchronous step abandons its gated masks"
            );
            index
        } else if REPLAY_ONLY {
            return Err(SpecStepError::BackendUnavailable);
        } else if self.capture_failed_for_good(&shape) || !self.capture_rows.admits(&shape) {
            return self.decode_eager(rt, kv, batch, inputs, ids);
        } else {
            self.trim_captures(rt);
            self.make_room_for_map(rt, kv, batch, inputs.drafts_width(), true);
            let (map, _, _) = self.staged_map(rt, kv, batch, inputs, &plan, true);
            match self.capture(rt, batch, shape, map, false) {
                Ok(index) => index,
                // Releasing graphs returns no eager room, so a refusal for it
                // keeps them, and the step runs eager: a spec boot has no other
                // forward.
                Err(_) if rt.capture_refused() => {
                    tracing::warn!(
                        ?shape,
                        "M3.1 DSpark capture refused for the eager room; the shape runs eager"
                    );
                    self.captures.record(&shape, false, Attempt::Failed);
                    return self.decode_eager(rt, kv, batch, inputs, ids);
                }
                // A record that ran out of memory left what it took on the
                // graph free list; releasing graphs returns none of it to
                // eager forwards, so the shape runs eager and nothing as wide
                // tries again (`capture` set the ceiling).
                Err(_) => {
                    self.capture_failed(&shape);
                    return self.decode_eager(rt, kv, batch, inputs, ids);
                }
            }
        };
        let key = self.touch(index);
        let model = self.model.as_ref().expect("checked by ready");
        rt.replay_graph_with(
            batch.batch_id,
            model,
            key,
            &mut self.captures[index].payload.inputs.map,
        );
        let mut outputs = std::mem::take(&mut self.captures[index].payload.outputs);
        // The captured replay shares the eager step's readback, so a
        // per-row export's lengths and scores ride it the same way.
        let parsed = crate::spec_runtime::parse_sync_spec_outputs(
            rt,
            &mut outputs,
            self.confidence_outputs,
            batch.batch_size(),
            inputs.k,
            inputs.next_k,
        );
        self.prepare_probability_save(rt, ids, &batch.data_parallel_splits, true);
        let saved =
            self.save_probabilities(rt, ids, &batch.data_parallel_splits, &mut outputs, true);
        self.captures[index].payload.outputs = outputs;
        saved?;
        parsed.map(|outputs| outputs.captured(true))
    }
}

impl SpecContextForward for MiniMaxM3DsparkSpecStepExecutor {
    /// The fused graph's context step, prefill chunks and decode rows with no
    /// drafts to verify, on a fresh map with its own flag and pinned bitmask.
    /// The export's fourth output is the draft scores, which the next
    /// step's feed scatters beside their drafts.
    fn context_output_names(&self) -> crate::step_chain::ContextOutputs {
        let mut names = crate::step_chain::ContextOutputs::positional();
        if self.score_width.is_some() {
            names.draft_scores = Some(
                crate::spec_runtime::ConfidenceOutput::Scores
                    .name()
                    .to_owned(),
            );
        }
        names
    }

    fn submit(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        staging: &mut ContextStaging,
    ) -> Result<ContextSubmit, SpecStepError> {
        // The scheduler gives gated masks to verify steps only.
        if let Some(late) = &batch.grammar_mask_gate {
            late.abandon();
        }
        if inputs.k != 0 || inputs.next_k != self.export.spec_k {
            return Err(refused("a context step proposes the exported K"));
        }
        // A per-row layout binds the score pair on every step, so a
        // context step, which verifies nothing, feeds the zeroed carrier.
        let inputs = per_row_context_inputs(self.slots.draft_scores.is_some(), inputs);
        let inputs = inputs.as_ref();
        let unified = self
            .unified
            .clone()
            .ok_or(SpecStepError::BackendUnavailable)?;
        let kv = KvSrc::new(&unified);
        self.ready(inputs, batch)?;
        self.release_finished_probabilities(kv, batch);
        self.make_room_for_map(rt, kv, batch, inputs.drafts_width(), false);
        // The drafter still computes the exported K proposals here, so the
        // plan rides at the staged drafts width, not the zero verify width.
        let plan = self.plan(batch, inputs.drafts_width(), 0, kv, false);
        let context = staging.map(rt);
        let (mut map, _sent, late) =
            self.staged_map_with(rt, kv, batch, inputs, &plan, false, Some(context));
        debug_assert!(late.is_none(), "a context step takes no gated masks");
        let model = self.model.as_ref().expect("checked by ready");
        let forward = rt.execute_model_async_with(model, &mut map.map);
        Ok(ContextSubmit {
            forward,
            keep: Box::new(DsparkContext {
                _map: map,
                ids: batch.sequences.iter().map(|s| s.id).collect(),
                splits: batch.data_parallel_splits.to_vec(),
            }),
            rows: batch.batch_size(),
        })
    }

    /// Saves each row's proposal distribution behind the forward. The room
    /// check for the save, which may sync, runs here, before the next launch
    /// queues a mask-gate gate a sync would wait on.
    fn after_submit(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        outputs: &mut TensorMapHandle,
        keep: &mut (dyn Any + Send),
    ) {
        let context = keep
            .downcast_ref::<DsparkContext>()
            .expect("an M3.1 DSpark context step keeps its own");
        self.prepare_probability_save(rt, &context.ids, &context.splits, false);
        if let Err(err) = self.save_probabilities(rt, &context.ids, &context.splits, outputs, false)
        {
            // The verify step saves the same outputs and refuses on this.
            tracing::warn!(?err, "M3.1 DSpark context step saved no proposals");
        }
    }
}

impl MiniMaxM3DsparkSpecStepExecutor {
    /// The overlapped launch, fed from `prev` when a step is in flight: this
    /// adapter's verify step, or a context step on the shared chain.
    #[allow(clippy::too_many_lines)]
    fn launch_fed(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        helpers: &SpecOverlapHelpers<'_>,
        prev: Option<&Fed<'_, '_>>,
        mapping: &[i64],
    ) -> Result<InFlight, SpecStepError> {
        self.dropped_overlap.drain(rt, self.captures.in_flight());
        let Some(unified) = self.unified.clone() else {
            return Err(self.refuse_overlap("no unified KV cache"));
        };
        let kv_cache = KvSrc::new(&unified);
        if let Some(reason) = self.overlap_refusal(batch, inputs.k) {
            return Err(self.refuse_overlap(reason));
        }
        self.ready(inputs, batch)?;
        let Some(feed_model) = helpers.spec_realize_inplace else {
            return Err(self.refuse_overlap("no in-place realize helper"));
        };
        // A context step in flight keeps no capture of this adapter's, and its
        // map is its own: only this adapter's verify step shares either.
        let own = prev.and_then(Fed::own);
        // A score slot with no previous scores refuses the launch: the
        // destinations were fixed at build time.
        let (scores_extra, score_source) = match prev {
            Some(Fed::Own(step)) => crate::spec_runtime::previous_score_source(
                self.slots.draft_scores.is_some(),
                &step.outputs,
            )?,
            Some(Fed::Context(context)) => {
                match (self.slots.draft_scores.is_some(), context.draft_scores()) {
                    (true, Some(scores)) => (1, Some(scores)),
                    (true, None) => {
                        return Err(self.refuse_overlap(
                            "a per-row layout's feed needs the previous step's draft \
                             scores, which the context step in flight scattered none",
                        ));
                    }
                    (false, _) => (0, None),
                }
            }
            None => (0, None),
        };
        let seq = self.next_launch;
        self.release_finished_probabilities(kv_cache, batch);
        let real_inputs = inputs;
        let padded = self.padded(batch, inputs);
        let (batch, inputs, rows, ids) = match &padded {
            Some(padded) => (
                &padded.batch,
                &padded.inputs,
                padded.rows.clone(),
                padded.store_ids.clone(),
            ),
            None => (
                batch,
                inputs,
                (0..batch.batch_size()).collect(),
                batch.sequences.iter().map(|s| s.id).collect(),
            ),
        };
        let parity = self.launch_parity % 2;
        // Host cache lengths lag the in-flight step's commit by up to K + 1
        // tokens; the exported K covers every rung the ladder takes.
        let extra = if prev.is_some() {
            u32::try_from(self.export.spec_k + 1).expect("draft width fits u32")
        } else {
            0
        };
        // The plan rides at the staged drafts width; the shape key still
        // reads the rung from `inputs.k`, so each width keys its own capture.
        let plan = self.plan(
            batch,
            inputs.drafts_width(),
            extra,
            kv_cache,
            padded.is_some(),
        );
        let shape = plan.shape(inputs);
        let existing = self.capture_index(shape);
        // A synchronous fallback cannot run a batch whose rows are in flight,
        // so a shape whose capture failed runs eager on a fresh map, fed like
        // a replay.
        let mut eager = existing.is_none()
            && (self.capture_failed_for_good(&shape) || !self.capture_rows.admits(&shape));
        engine_telemetry::metrics::record_graph_capture_replay_outcome("spec", existing.is_some());
        let stage_scope = phase::PhaseScope::new(Phase::ExecSpecStage);
        let late;
        let sent;
        let mut eager_inputs = None;
        let mut index = if let Some(index) = existing {
            // Restaging the captured map: the weights, the KV metadata and
            // the proposal distribution go back into the map the graph
            // already holds.
            phase!(Phase::ExecSpecStageMap);
            let (restaged, fill) = self.restage(index, rt, kv_cache, batch, inputs, &plan, own);
            sent = restaged;
            late = fill;
            Some(index)
        } else {
            // Making room for the map and its capture: the old captures are
            // released, which can poll deferred frees. An eager step captures
            // nothing, so it neither evicts nor drains.
            {
                phase!(Phase::ExecSpecStageRoom);
                if !eager {
                    self.trim_captures(rt);
                }
                self.make_room_for_map(rt, kv_cache, batch, inputs.drafts_width(), !eager);
            }
            let (map, staged, fill) = {
                phase!(Phase::ExecSpecStageMap);
                self.staged_map(rt, kv_cache, batch, inputs, &plan, true)
            };
            sent = staged;
            late = fill;
            if eager {
                eager_inputs = Some(map);
                None
            } else {
                let key = self.captures.mint_graph_key(CAPTURE_KEY_TAG);
                // The fed inputs live in this capture's map, so the launch
                // holds it from here: a release before its capture keeps it.
                self.captures.in_flight().launched(seq, key, None);
                Some(self.captures.insert(
                    shape,
                    key,
                    CapturedStep {
                        inputs: map,
                        outputs: TensorMapHandle::default(),
                    },
                ))
            }
        };
        drop(stage_scope);
        let mut feed_map = None;
        let mut splits = Vec::new();
        let mut tensors = Vec::new();
        if let Some(previous) = prev {
            phase!(Phase::ExecSpecFeed);
            let view = previous.view();
            let identity: Vec<usize>;
            let previous_rows = if let Some(rows) = view.rows {
                rows
            } else {
                identity = (0..view.launched_rows).collect();
                &identity
            };
            let dests = match (index, eager_inputs.as_ref()) {
                (Some(index), _) => self.captures[index].payload.inputs.feed_destinations(&sent),
                (None, Some(map)) => map.feed_destinations(&sent),
                (None, None) => unreachable!("one arm above staged a map"),
            };
            let mapping = padded_mapping(
                mapping,
                previous_rows,
                view.launched_rows,
                &rows,
                batch.batch_size(),
            );
            let p2c = stage_fresh(rt, "_m3_dspark_mapping", &[Input::new((), &[0], &mapping)]);
            let tails = dests.len();
            let dp = self.export.expert_parallel;
            let mut map = rt.create_input_map(tails + 4 + scores_extra + usize::from(dp));
            let mut flat_scores = None;
            for (slot, tensor) in dests.iter().enumerate() {
                if score_source.is_some() && slot == crate::spec_feed::SPEC_FEED_SCORES_DESTINATION
                {
                    // The helper's store vectorizes; a flat destination
                    // keeps its vectors aligned whatever the width is.
                    let width = self.score_width.expect("a per-row feed's score width");
                    let view = crate::spec_runtime::flat_scores_view(
                        rt,
                        tensor,
                        batch.batch_size(),
                        width,
                    );
                    rt.wire_slot(&mut map, slot, &view);
                    flat_scores = Some(view);
                    continue;
                }
                rt.wire_slot(&mut map, slot, tensor);
            }
            rt.wire_slot(&mut map, tails, view.num_accepted);
            rt.wire_slot(&mut map, tails + 1, view.next_tokens);
            rt.wire_slot(&mut map, tails + 2, view.next_draft);
            if let Some(scores) = score_source {
                rt.wire_slot(&mut map, tails + 3, scores);
            }
            rt.wire_slot(&mut map, tails + 3 + scores_extra, &p2c[0]);
            if dp {
                splits = plan.splits[..=self.export.data_parallel_degree]
                    .iter()
                    .map(|&v| i64::try_from(v).expect("split fits i64"))
                    .collect();
                // SAFETY: the in-flight state retains the replica splits.
                unsafe {
                    rt.wire_scalar_slot(
                        &mut map,
                        tails + 4 + scores_extra,
                        splits.as_mut_ptr().cast(),
                        &[i64::try_from(splits.len()).expect("replicas fit i64")],
                        Dtype::Int64,
                    );
                }
            }
            let feed = rt.execute_model_async_with(feed_model, &mut map);
            let _ = rt.await_async_results(feed);
            feed_map = Some(map);
            tensors.extend(p2c);
            tensors.extend(flat_scores);
        }
        if existing.is_none() && !eager {
            phase!(Phase::ExecSpecCapture);
            {
                phase!(Phase::ExecGpuWait);
                phase!(Phase::ExecDeviceSync);
                rt.synchronize_devices();
            }
            let at = index.expect("a capture staged its map");
            let model = self.model.as_ref().expect("checked by ready");
            let capture = &mut self.captures[at];
            capture.payload.outputs = rt.capture_graph_with(
                batch.batch_id,
                model,
                capture.graph,
                &mut capture.payload.inputs.map,
            );
            let key = capture.graph;
            if self.captures[at].payload.outputs.is_null() && !rt.capture_refused() {
                // No release and retry: see `CaptureRowCeiling`.
                self.capture_rows.failed(&shape);
            }
            if self.captures[at].payload.outputs.is_null() {
                // The feed may have written this map, so it runs eager as is
                // rather than restage.
                let failed = self.captures.remove(at);
                self.captures.in_flight().retired(seq);
                if rt.capture_refused() {
                    tracing::warn!(
                        ?shape,
                        "M3.1 DSpark capture refused for the eager room; the shape runs eager"
                    );
                    self.captures.record(&shape, false, Attempt::Failed);
                } else {
                    self.capture_failed(&shape);
                }
                eager_inputs = Some(failed.payload.inputs);
                eager = true;
                index = None;
            } else {
                engine_telemetry::metrics::record_graph_captured_count(
                    "spec",
                    self.captures.len() as u64,
                );
                engine_telemetry::metrics::record_graph_capture_event("spec", "captured");
                tracing::info!(
                    key,
                    ?shape,
                    retained = self.captures.len(),
                    "M3.1 DSpark decode shape captured"
                );
                self.captures.record(&shape, false, Attempt::Captured);
                index = Some(at);
            }
        }
        if eager {
            self.eager.count += 1;
            if self.eager.count.is_power_of_two() {
                tracing::info!(
                    eager_launches = self.eager.count,
                    ?shape,
                    "M3.1 DSpark overlap launch ran eager: its shape's capture failed"
                );
            }
        }
        let key = index.map(|index| self.touch(index));
        self.prepare_probability_save(rt, &ids, &batch.data_parallel_splits, true);
        if let Some(fill) = late {
            // Behind the feed and the step in flight: the worker starts once
            // that step is done, and the graph waits for it at acceptance.
            self.defer_late(rt, fill, rows.clone(), own);
        }
        let model = self.model.as_ref().expect("checked by ready");
        let mut output_map = if let (Some(index), Some(key)) = (index, key) {
            phase!(Phase::ExecGraphReplay);
            rt.replay_graph_with(
                batch.batch_id,
                model,
                key,
                &mut self.captures[index].payload.inputs.map,
            );
            // The replay runs on the device from here, so the capture joins
            // the in-flight set before any fallible staging follows.
            self.captures.in_flight().launched(seq, key, None);
            std::mem::take(&mut self.captures[index].payload.outputs)
        } else {
            let map = eager_inputs.as_mut().expect("an eager launch staged a map");
            rt.execute_model_with(batch.batch_id, model, &mut map.map)
        };
        let readback_scope = phase::PhaseScope::new(Phase::ExecSpecReadback);
        let num_accepted = rt.get_tensor_from_map(&mut output_map, "output0");
        let next_tokens = rt.get_tensor_from_map(&mut output_map, "output1");
        let next_draft = rt.get_tensor_from_map(&mut output_map, "output2");
        // The export's fourth output is the draft scores; save them before
        // the map moves into the capture, whose next replay overwrites it.
        let next_draft_scores = self
            .score_width
            .map(|_| {
                rt.get_tensor_from_map(
                    &mut output_map,
                    crate::spec_runtime::ConfidenceOutput::Scores.name(),
                )
            })
            .filter(|tensor| !tensor.is_null());
        // The export's fifth output is the per-row verified length; stage it
        // before the map moves back into the capture, whose replay overwrites it.
        let confidence_staged = match self.confidence.stage(
            rt,
            &mut output_map,
            self.confidence_outputs,
            ConfidenceStep {
                parity,
                rows: batch.batch_size(),
                k: real_inputs.k,
                width: real_inputs.next_k,
            },
        ) {
            Ok(staged) => staged,
            Err(err) => {
                // The sync fallback replays this capture, and the mask-gate
                // worker may still write the eager map's pinned slot, so leak it.
                if let Some(index) = index {
                    self.captures[index].payload.outputs = output_map;
                } else {
                    std::mem::forget(eager_inputs);
                }
                self.captures.in_flight().retired(seq);
                return Err(err);
            }
        };
        drop(readback_scope);
        let saved = {
            phase!(Phase::ExecSpecStageStore);
            self.save_probabilities(rt, &ids, &batch.data_parallel_splits, &mut output_map, true)
        };
        let eager_outputs = match index {
            Some(index) => {
                self.captures[index].payload.outputs = output_map;
                None
            }
            None => Some(output_map),
        };
        if let Err(e) = saved {
            // The mask-gate worker and the forward may still write the eager
            // map's pinned bitmask slot, and this error exits the engine, so
            // leak the map rather than free memory they still reference.
            std::mem::forget(eager_inputs);
            self.captures.in_flight().retired(seq);
            return Err(e);
        }
        let outputs = SpecPrevOutputs {
            num_accepted,
            next_tokens,
            next_draft,
            next_draft_scores,
            _map: eager_outputs,
        };
        let readback_scope = phase::PhaseScope::new(Phase::ExecSpecReadback);
        // The graph's proposals are always `next_k` wide, whatever the
        // step verified, so the readback chunks at that width.
        let readback = stage_readback(
            rt,
            &mut self.readbacks[parity],
            parity,
            &outputs,
            inputs.batch_size,
            inputs.next_k,
            batch.grammar_mask_gate.as_deref(),
        );
        if matches!(readback, SpecCapturedReadback::Host(_)) && !self.readback_fallback_warned {
            self.readback_fallback_warned = true;
            tracing::warn!(
                "M3.1 DSpark readback is blocking because pinned output copies are \
                 unavailable; overlap does not hide GPU wait"
            );
        }
        let event = rt.event_create();
        rt.event_record(&event);
        drop(readback_scope);
        self.launch_parity = self.launch_parity.wrapping_add(1);
        self.next_launch = self.next_launch.wrapping_add(1);
        Ok(InFlight {
            seq,
            event: self.dropped_overlap.track(seq, event),
            key,
            outputs,
            readback,
            confidence: confidence_staged,
            inputs: real_inputs.clone(),
            mapping: mapping.to_vec(),
            rows,
            launched_rows: inputs.batch_size,
            fed: prev.is_some(),
            _feed_map: feed_map,
            _eager_inputs: eager_inputs,
            tensors,
            _splits: splits,
        })
    }
}

impl RuntimeSpecStepExecutor for MiniMaxM3DsparkSpecStepExecutor {
    fn prompt_rows(_: &engine_core::ModelParams) -> PromptRows {
        PromptRows::Taken
    }

    fn take_padding_tokens(&mut self) -> u64 {
        self.padding_tokens.take()
    }

    /// Declared before artifacts load: the driver's
    /// `spec_overlap_capable` consults this at init, and the runtime gate
    /// (`Executor::spec_overlap_capable`) still requires the realize
    /// helpers to be wired before a Verify batch can ride the launch path.
    fn supports_overlap() -> bool {
        true
    }

    fn release_weight_pages(&self) -> usize {
        self.weight_loaders
            .iter()
            .map(WeightLoader::release_all_pages)
            .sum()
    }

    fn overlap_capable(&self) -> bool {
        self.boot.capture
    }

    fn context_forward(&mut self) -> Option<&mut dyn SpecContextForward> {
        Some(self)
    }

    /// Lets the context chain size its readback pads before a launch.
    fn context_confidence_outputs(&self) -> bool {
        self.score_width.is_some()
    }

    fn grammar_mask_gate(&self) -> bool {
        self.boot.capture
    }

    fn ep_counter_bytes(&self) -> Option<u64> {
        self.ep_counter_bytes
    }

    fn configure_ep(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        ep: Option<&EpHandshake>,
    ) -> Result<(), String> {
        if !self.export.expert_parallel {
            return Ok(());
        }
        let ep = ep.ok_or("an EP DSpark export needs the EP handshake's buffers")?;
        dp_spec::ep_handshake_covers_tail(ep, self.export.n_devices)?;
        let constants = self
            .constants
            .as_mut()
            .ok_or("the DSpark runtime buffers are not allocated")?;
        constants.counters = dp_spec::ep_counter_views(rt, ep);
        constants.pointers = ep.pointer_tables.to_vec();
        if let Some(shape) = &self.expert_load_shape {
            constants.expert_load =
                dp_spec::expert_load_views(rt, ep, shape, self.export.n_devices)?;
        }
        Ok(())
    }

    fn set_handles(
        &mut self,
        compiled: CompiledModelHandle,
        model: ModelHandle,
        vocab_size: usize,
        sampleable_vocab: usize,
        _hidden_size: usize,
        n_devices: usize,
    ) {
        assert_eq!(
            n_devices, self.export.n_devices,
            "MiniMax-M3 DSpark degree disagrees with the export"
        );
        self.vocab_size = vocab_size;
        self.sampleable_vocab = sampleable_vocab;
        self.probabilities = self.slots.probs_layout.map(|layout| match layout {
            ProbsLayout::Device0 => {
                ProposalStores::on_device0(self.export.spec_k, vocab_size, Dtype::Float32)
            }
            ProbsLayout::PerReplica { replicas } => {
                let leaders: Vec<_> = (0..replicas).map(|r| layout.leader(r, n_devices)).collect();
                ProposalStores::per_replica(
                    self.export.spec_k,
                    vocab_size,
                    Dtype::Float32,
                    &leaders,
                )
            }
        });
        self.model = Some(model);
        self.compiled = Some(compiled);
    }

    fn replay_boot_probe(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        let unified = self
            .unified
            .clone()
            .ok_or(SpecStepError::BackendUnavailable)?;
        let kv = KvSrc::new(&unified);
        self.release_finished_probabilities(kv, batch);
        self.decode_captured::<true>(rt, kv, batch, inputs)
    }

    fn execute_step(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
    ) -> Result<SpecStepOutputs, SpecStepError> {
        // Its masks would be published after this call returns, so the step
        // runs without them and the scheduler discards its grammar rows.
        if let Some(late) = &batch.grammar_mask_gate {
            late.abandon();
        }
        let unified = self
            .unified
            .clone()
            .ok_or(SpecStepError::BackendUnavailable)?;
        let kv_cache = KvSrc::new(&unified);
        if inputs.next_k != self.export.spec_k {
            return Err(refused("the next draft width is not the exported K"));
        }
        if inputs.k == 0 {
            let mut staging = std::mem::take(&mut self.context_staging);
            let outputs = run_context_step(self, inputs, batch, rt, &mut staging);
            self.context_staging = staging;
            return outputs;
        }
        self.ready(inputs, batch)?;
        self.release_finished_probabilities(kv_cache, batch);
        if self.boot.capture && batch.is_width_one_decode() && self.width_admitted(inputs.k) {
            return self.decode_captured::<false>(rt, kv_cache, batch, inputs);
        }
        let ids: Vec<_> = batch.sequences.iter().map(|s| s.id).collect();
        if !batch.is_decode() {
            // A mixed step allocates the context step's transient buffers.
            phase!(Phase::ExecGpuWait);
            phase!(Phase::ExecDeviceSync);
            rt.synchronize_devices();
        }
        self.decode_eager(rt, kv_cache, batch, inputs, &ids)
    }

    fn launch_overlap_with(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        helpers: &SpecOverlapHelpers<'_>,
        prev: Option<&(dyn Any + Send)>,
        mapping: &[i64],
    ) -> Result<(Box<dyn Any + Send>, bool), SpecStepError> {
        let Ok(prev) = crate::spec_runtime::own_predecessor::<InFlight>(prev) else {
            return Err(self.refuse_overlap("the previous step is not this adapter's"));
        };
        let prev = prev.map(Fed::Own);
        let launched = self.launch_fed(inputs, batch, rt, helpers, prev.as_ref(), mapping)?;
        let replayed = launched.key.is_some();
        Ok((Box::new(launched), replayed))
    }

    /// Its context step pads no replica, so the context step's rows are its
    /// batch's, and the DP feed reads its outputs as it reads a verify
    /// step's.
    fn feeds_verify_from_context_steps(&self) -> bool {
        true
    }

    fn launch_overlap_behind_context(
        &mut self,
        inputs: &SpecStepInputs,
        batch: &ReadyBatch,
        rt: &mut dyn RuntimeBridge,
        helpers: &SpecOverlapHelpers<'_>,
        context: ContextFeed<'_>,
        mapping: &[i64],
    ) -> Result<Box<dyn Any + Send>, SpecStepError> {
        let mut launched = self.launch_fed(
            inputs,
            batch,
            rt,
            helpers,
            Some(&Fed::Context(&context)),
            mapping,
        )?;
        launched.tensors.extend(context.into_keepalive());
        Ok(Box::new(launched))
    }

    /// The fed verify step behind it verified these drafts. Without them
    /// (the retire failed) that step's retire fails rather than commit the
    /// host's placeholders.
    fn context_step_retired(&mut self, outputs: Option<&SpecStepOutputs>) {
        self.previous_drafts = outputs.cloned();
    }

    fn retire_overlap(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        inflight: Box<dyn Any + Send>,
    ) -> Result<(SpecStepOutputs, SpecStepInputs), SpecStepError> {
        let mut inflight = inflight
            .downcast::<InFlight>()
            .map_err(|_| SpecStepError::BackendUnavailable)?;
        self.captures.in_flight().retired(inflight.seq);
        {
            phase!(Phase::ExecGpuWait);
            rt.event_synchronize(&inflight.event);
            inflight.event.retire();
        }
        let mut launched = match inflight.readback {
            SpecCapturedReadback::Pad(parity) => self.readbacks[parity]
                .decode_outputs(inflight.launched_rows, inflight.inputs.next_k),
            SpecCapturedReadback::Host(result) => result.map(|outputs| *outputs),
        }?;
        // The readback constructors leave the captured flag false; the
        // launch's own answer is what the retire reports.
        launched.replayed_captured = inflight.key.is_some();
        // A staged set means the step verified: decode the per-row scores and
        // lengths before the DP unpadding slices the real rows out.
        let ConfidenceReadbackStaged { scores, lengths } = inflight.confidence;
        if let Some(staged) = scores {
            launched.next_draft_scores = Some(Box::new(self.confidence.staged_rows(
                staged,
                inflight.launched_rows,
                inflight.inputs.next_k,
            )?));
        }
        if let Some(staged) = lengths {
            launched.verify_lengths = Some(
                self.confidence
                    .staged_lengths(staged, inflight.launched_rows)?,
            );
        }
        let outputs = if inflight.rows.len() == inflight.launched_rows {
            launched
        } else {
            real_outputs(&launched, &inflight.rows)
        };
        let mut inputs = inflight.inputs;
        if inflight.fed {
            // The step verified the drafts the feed scattered from the
            // previous step's outputs, not the host's placeholders.
            let previous = self
                .previous_drafts
                .as_ref()
                .ok_or(SpecStepError::BackendUnavailable)?;
            crate::spec_runtime::feed_verified_drafts(
                &previous.next_draft_tokens,
                &inflight.mapping,
                &mut inputs,
            );
        }
        self.previous_drafts = Some(outputs.clone());
        Ok((outputs, inputs))
    }

    fn boot_capture_sampling(&self) -> Option<Vec<(i64, f32)>> {
        Some(self.sampling_buckets())
    }

    /// Widest rows first. Captures share the graph pool, and what one frees
    /// stays on its free list for the next: in ascending order each capture
    /// asks for blocks a little wider than the ones before left, so the pool
    /// fragments and grows (19.5 GB on the drafter's device against 1.3 GB on
    /// the others), and on some boots a capture's record fails short of the
    /// eager room. Narrower captures fit in what the widest left. Each row
    /// count keeps its lengths in order, which their run starts key on.
    fn boot_capture_plan(&self, ctx: &CaptureCtx) -> Option<Vec<Candidate<()>>> {
        let mut plan = spec_capture::boot_runs(self.captures.plan(self, ctx));
        plan.sort_by_key(|c| std::cmp::Reverse(c.rows));
        Some(plan)
    }

    fn warmup_eager_decode(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        k: usize,
    ) -> bool {
        let Some(unified) = self.unified.clone() else {
            return false;
        };
        if !unified.is_stand_in() || k != self.export.spec_k || !batch.is_width_one_decode() {
            return false;
        }
        let mut warmup = batch.clone();
        if !self.samples_rows {
            for seq in &mut warmup.sequences {
                seq.sampling.temperature = 0.0;
            }
        }
        let batch = &warmup;
        let inputs = SpecStepInputs {
            batch_size: batch.batch_size(),
            k,
            next_k: k,
            draft_tokens: (0..batch.batch_size())
                .map(|_| smallvec::smallvec![0; k])
                .collect(),
            sampling: crate::GemmaMtpSpecStepExecutor::sampling_params_from_batch(batch),
            per_row: None,
        };
        if self.ready(&inputs, batch).is_err() {
            return false;
        }
        let padded = self.padded(batch, &inputs);
        let (batch, inputs) = padded
            .as_ref()
            .map_or((batch, &inputs), |p| (&p.batch, &p.inputs));
        let ids: Vec<_> = batch.sequences.iter().map(|seq| seq.id).collect();
        match self.decode_eager(rt, KvSrc::new(&unified), batch, inputs, &ids) {
            Ok(_) => true,
            Err(err) => {
                tracing::warn!(?err, "DSpark eager decode warmup failed");
                false
            }
        }
    }

    fn warmup_spec_capture(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        k: usize,
    ) -> WarmupCapture {
        let Some(unified) = self.unified.clone() else {
            return WarmupCapture::Refused;
        };
        if !self.boot.capture || !self.width_admitted(k) || !batch.is_width_one_decode() {
            return WarmupCapture::Refused;
        }
        let mut warmup = batch.clone();
        if !self.samples_rows {
            for seq in &mut warmup.sequences {
                seq.sampling.temperature = 0.0;
            }
        }
        let batch = &warmup;
        // A per-row step stages its drafts at the exported K whatever the
        // rung verifies; a uniform export stages them at the rung itself.
        let per_row = self.slots.draft_scores.is_some();
        let (draft_tokens, per_row) = if per_row {
            let (drafts, carrier) =
                crate::spec_runtime::zeroed_per_row(batch.batch_size(), self.export.spec_k);
            (drafts, Some(Box::new(carrier)))
        } else {
            (
                (0..batch.batch_size())
                    .map(|_| smallvec::smallvec![0; k])
                    .collect(),
                None,
            )
        };
        let inputs = SpecStepInputs {
            batch_size: batch.batch_size(),
            k,
            next_k: self.export.spec_k,
            draft_tokens,
            sampling: crate::GemmaMtpSpecStepExecutor::sampling_params_from_batch(batch),
            per_row,
        };
        if self.ready(&inputs, batch).is_err() {
            return WarmupCapture::Refused;
        }
        let padded = self.padded(batch, &inputs);
        let (batch, inputs) = padded
            .as_ref()
            .map_or((batch, &inputs), |p| (&p.batch, &p.inputs));
        let kv = KvSrc::new(&unified);
        let plan = self.plan(batch, inputs.drafts_width(), 0, kv, padded.is_some());
        let shape = plan.shape(inputs);
        if self.capture_index(shape).is_some() {
            return WarmupCapture::Engaged;
        }
        let pinned = self.boot.adaptive_width;
        if !pinned && !self.captures.admits_capture() {
            return WarmupCapture::Refused;
        }
        if !self.capture_rows.admits(&shape) {
            return if pinned {
                WarmupCapture::Failed
            } else {
                WarmupCapture::Refused
            };
        }
        let (map, _, _) = self.staged_map(rt, kv, batch, inputs, &plan, true);
        match self.capture(rt, batch, shape, map, pinned) {
            Ok(_) => WarmupCapture::Engaged,
            Err(_) => WarmupCapture::Failed,
        }
    }

    fn spec_captured_count(&self) -> usize {
        self.captures.len()
    }

    fn set_unified_kv(&mut self, kv: UnifiedKv) -> bool {
        self.unified = Some(kv);
        if matches!(self.padding, ReplicaPadding::Unreserved) {
            // Padded rows of the unified cache are inert by construction (each
            // leaf's null page): nothing is claimed for them.
            let ids = (0..self.export.data_parallel_degree)
                .map(pad_scratch_id)
                .collect();
            self.padding = ReplicaPadding::On(ids);
            tracing::info!("M3.1 DSpark captured steps pad replicas to equal rows");
        }
        true
    }
}

impl MiniMaxM3DsparkSpecStepExecutor {
    /// What this adapter can capture: its replicas, padding and parities.
    pub(crate) fn capture_shape(&self) -> CaptureShape {
        let dp = self.export.data_parallel_degree;
        CaptureShape {
            replicas: dp,
            pad: if matches!(self.padding, ReplicaPadding::Off) {
                PadSupport::Exact
            } else {
                PadSupport::Rows
            },
            parities: 1,
        }
    }
}

impl SpecCaptureAdapter for MiniMaxM3DsparkSpecStepExecutor {
    /// The drafter's split-K partition count.
    type Exact = usize;

    /// Each split-K count captures at its run's first length and covers the whole run.
    /// A length-independent key can then serve the intervening probe lengths.
    fn candidates(&self, ctx: &CaptureCtx) -> Vec<Candidate<usize>> {
        let shape = self.capture_shape();
        // Unpadded steps capture lazily; only a cost sweep needs them at boot.
        if !self.boot.capture || (shape.pad == PadSupport::Exact && !self.boot.adaptive_width) {
            return Vec::new();
        }
        debug_assert!(
            self.unified.is_some(),
            "boot hands the unified cache over before it plans capture"
        );
        let Some(unified) = self.unified.as_ref() else {
            return Vec::new();
        };
        let kv = KvSrc::new(unified);
        // The curve is the cache's, sized for its own SM count.
        debug_assert_eq!(ctx.sm_count, kv.gpu_sm_count(), "a plan for another device");
        let dp = shape.replicas;
        // `DsparkStepPlan::new`: the query token, the staged drafts and the next
        // block; a per-row step stages `spec_k`, a uniform export the rung.
        let drafts = if self.slots.draft_scores.is_some() {
            self.export.spec_k
        } else {
            ctx.k
        };
        let past_cache = 1 + drafts + self.export.spec_k;
        let max_len = ctx
            .max_cache_len
            .min(self.export.max_seq_len.saturating_sub(past_cache));
        dp_spec::m3_capture_row_ladder(dp_spec::capture_replica_rows(ctx.max_batch, dp))
            .into_iter()
            .flat_map(|rows| {
                let counts = self.split_k_lengths(kv, rows, 1 + drafts, past_cache, max_len);
                let rows = (rows * dp).min(ctx.max_batch);
                let runs: Vec<_> = counts
                    .iter()
                    .enumerate()
                    .map(|(i, &(count, run_start))| Candidate {
                        exact: count,
                        rows,
                        // Only a cost sweep reads the run's end; flag-off keeps
                        // main's bound, which FailureRule compares.
                        bound: if self.boot.adaptive_width {
                            counts
                                .get(i + 1)
                                .map_or(max_len, |&(_, next)| next.saturating_sub(1))
                        } else {
                            run_start
                        },
                        run_start,
                        claim: run_start,
                    })
                    .collect();
                runs
            })
            .collect()
    }

    fn sampling_buckets(&self) -> Vec<(i64, f32)> {
        if !self.samples_rows {
            return vec![(1, 1.0)];
        }
        dp_spec::spec_warm_sampling(&self.capture_sampling)
    }
}

#[cfg(test)]
mod tests {

    use engine_core::{ready_batch::SequenceInfo, request::RequestId, test_util::FakeBridge};
    use engine_spec_step::SpecSamplingParams;
    use serde_json::json;
    use smallvec::{SmallVec, smallvec};

    use super::*;
    use crate::GemmaMtpSpecStepExecutor;

    const BS: usize = 4;
    const MAX_SEQ_LEN: usize = 1024;

    fn dp2_shape(rows: usize, partitions: usize) -> DsparkShape {
        let mut shape = DsparkShape {
            rows: [0; crate::dp_spec::MAX_REPLICAS],
            k: K,
            partitions: [1; crate::dp_spec::MAX_REPLICAS],
            max_k: 65_536,
            min_top_p_bits: 0,
        };
        shape.rows[..2].fill(rows);
        shape.partitions[..2].fill(partitions);
        shape
    }

    /// The Bfix crash: boot capture failed at 59 rows a replica, and serving
    /// retried 60, 61, 62 and 64, each growing the graph free list into the
    /// eager room. After the first failed record nothing as wide is tried,
    /// whatever its split-K partitions, and narrower shapes still capture.
    #[test]
    fn a_failed_record_bounds_every_later_capture_below_its_rows() {
        let mut ceiling = CaptureRowCeiling::default();
        for rows in [1, 59, 64, 128] {
            assert!(
                ceiling.admits(&dp2_shape(rows, 2)),
                "{rows} rows before any failure"
            );
        }
        ceiling.failed(&dp2_shape(59, 1));
        for rows in [59, 60, 61, 62, 64] {
            assert!(
                !ceiling.admits(&dp2_shape(rows, 2)),
                "{rows} rows past the ceiling"
            );
        }
        assert!(ceiling.admits(&dp2_shape(58, 2)));
        assert!(ceiling.admits(&dp2_shape(1, 1)));
        // A wider failure never raises it; a narrower one lowers it.
        ceiling.failed(&dp2_shape(64, 2));
        assert_eq!(ceiling, CaptureRowCeiling(Some(59)));
        ceiling.failed(&dp2_shape(40, 2));
        assert!(!ceiling.admits(&dp2_shape(40, 1)));
        assert!(ceiling.admits(&dp2_shape(39, 1)));
        // One full replica is as wide as two.
        let mut lopsided = dp2_shape(0, 1);
        lopsided.rows[0] = 45;
        assert!(!ceiling.admits(&lopsided));
    }
    const K: usize = 7;

    fn export(n_devices: usize) -> DsparkExport {
        DsparkExport {
            n_devices,
            data_parallel_degree: 1,
            expert_parallel: false,
            target_kv_dtype: "float8_e4m3fn",
            spec_k: K,
            max_batch_size: BS,
            max_seq_len: MAX_SEQ_LEN,
            hidden_size: 6144,
            max_image_embedding_rows: 4096,
        }
    }

    /// A sidecar as `gen_mef` writes it for this graph: every slot's dtype, and
    /// the static shapes the adapter sizes its buffers from.
    fn manifest(n_devices: usize, scratch_rows: usize) -> serde_json::Value {
        manifest_with(n_devices, scratch_rows, "greedy", false)
    }

    fn manifest_with(
        n_devices: usize,
        scratch_rows: usize,
        acceptance: &str,
        per_row: bool,
    ) -> serde_json::Value {
        let slots = if per_row {
            DsparkSlots::new(n_devices).with_per_row_verify()
        } else {
            DsparkSlots::new(n_devices)
        };
        let inputs: Vec<_> = slots
            .expected_inputs("float8_e4m3fn")
            .iter()
            .enumerate()
            .map(|(i, input)| {
                let shape = if (slots.indexer_score_scratch
                    ..slots.indexer_score_scratch + n_devices)
                    .contains(&i)
                {
                    json!([4 / n_devices, scratch_rows, 9])
                } else if (slots.signal_buffer..slots.signal_buffer + n_devices).contains(&i) {
                    json!([1024])
                } else if Some(i) == slots.draft_scores {
                    // The export writes dynamic rows over its fixed K, plus
                    // one coefficient past it.
                    json!([null, K])
                } else if Some(i) == slots.draft_scores.map(|slot| slot + 1) {
                    json!([K + 1])
                } else {
                    json!([])
                };
                json!({"index": i, "dtype": format!("DType.{}", input.dtype), "shape": shape})
            })
            .collect();
        json!({
            "submodel": "dspark_minimax_m3_graph",
            "num_inputs": inputs.len(),
            "inputs": inputs,
            "acceptance_mode": acceptance,
            "per_row_sampling_acceptance": per_row,
            "per_row_verify": per_row,
        })
    }

    fn adapter(n_devices: usize) -> MiniMaxM3DsparkSpecStepExecutor {
        let mut ex =
            MiniMaxM3DsparkSpecStepExecutor::new(export(n_devices), &manifest(n_devices, BS * 8))
                .expect("valid export");
        ex.set_handles(
            CompiledModelHandle::test_sentinel(1),
            ModelHandle::test_sentinel(2),
            200_064,
            200_061,
            6144,
            n_devices,
        );
        ex
    }

    /// Models the score pair and marker declared by a per-row sidecar.
    fn per_row_adapter(n_devices: usize) -> MiniMaxM3DsparkSpecStepExecutor {
        let mut ex = MiniMaxM3DsparkSpecStepExecutor::new(
            export(n_devices),
            &manifest_with(n_devices, BS * 8, "stochastic", true),
        )
        .expect("valid per-row export");
        ex.set_handles(
            CompiledModelHandle::test_sentinel(1),
            ModelHandle::test_sentinel(2),
            200_064,
            200_061,
            6144,
            n_devices,
        );
        ex
    }

    /// Checks that the forward binder and per-row sidecar agree on the slot count.
    #[test]
    fn a_per_row_export_binds_the_score_pair_at_its_declared_width() {
        let per_row = per_row_adapter(2);
        let slots = per_row.slots();
        let scores = slots.draft_scores.expect("the per-row pair binds");
        assert_eq!(per_row.score_width, Some(K));
        let merged_rows = slots.merged_rows.expect("the merged-rows marker binds");
        assert_eq!(merged_rows, scores + 5);
        let plain = adapter(2);
        assert!(plain.slots().draft_scores.is_none());
        assert!(plain.slots().merged_rows.is_none());
        assert_eq!(plain.score_width, None);
    }

    /// Rejects widths the runtime cannot stage before it creates a forward map.
    #[test]
    fn a_per_row_export_without_a_static_score_width_refuses() {
        let mut manifest = manifest_with(2, BS * 8, "stochastic", true);
        let scores = DsparkSlots::new(2)
            .with_per_row_verify()
            .draft_scores
            .expect("the per-row pair binds");
        manifest["inputs"][scores]["shape"] = json!([]);
        let err = MiniMaxM3DsparkSpecStepExecutor::new(export(2), &manifest)
            .err()
            .expect("a dynamic score width refuses");
        assert!(err.contains("no static width"), "{err}");

        let mut manifest = manifest_with(2, BS * 8, "stochastic", true);
        manifest["inputs"][scores]["shape"] = json!([-1, K + 1]);
        manifest["inputs"][scores + 1]["shape"] = json!([K + 2]);
        let err = MiniMaxM3DsparkSpecStepExecutor::new(export(2), &manifest)
            .err()
            .expect("a score width past K refuses");
        assert!(err.contains(&format!("{} wide", K + 1)), "{err}");
    }

    /// Hands `adapter` a unified cache of the M3.1 EP8 layout at `dp`
    /// replicas, sized for the 148 SMs its boot plans were recorded on: the
    /// drafter's split-K curve, which the boot plan reads, is the cache's.
    /// DP4 stands in at DP2 with the drafter's KV heads doubled: two heads
    /// per device, the operand its golden plan was recorded with.
    fn attach_capture_cache(adapter: &mut MiniMaxM3DsparkSpecStepExecutor, dp: usize) {
        let id = "modular/MiniMax-M3.1-preview-ep8-dp8";
        let mut model = engine_core::model_registry::params_for_id(id).expect("registered");
        if dp != 8 {
            model.data_parallel = 2;
        }
        model.apply_kv_cache_dtype_override(Dtype::Float8E4M3fn);
        let mut drafter = engine_core::model_registry::spec_draft_kv_group(
            id,
            engine_core::SpecAlgorithm::Dspark,
        )
        .expect("declared");
        if dp == 4 {
            drafter.num_kv_heads *= 2;
        }
        model.kv_cache_configs.push(drafter);
        let config = engine_core::Config {
            device_ordinals: (0..8).collect(),
            max_batch_size: 16,
            max_seq_len: 32_768,
            ..engine_core::Config::default()
        };
        let cache = engine_kv::UnifiedKvCache::new(&config, &model, 256 << 30, 148)
            .expect("the fixture plans");
        cache
            .allocate(&mut FakeBridge::new())
            .expect("the fake arena allocates");
        adapter.unified = Some(UnifiedKv::new(cache));
    }

    #[test]
    fn uneven_batch_limit_warms_the_serving_top_bucket() {
        for dp in [2, 4, 8] {
            let max_batch = 17;
            let mut adapter = ep8_adapter(dp, max_batch);
            attach_capture_cache(&mut adapter, dp);
            adapter.enable_capture(true);
            adapter.padding = ReplicaPadding::On((0..dp).map(pad_scratch_id).collect());
            let targets =
                crate::unified_test_rig::planned_targets(&adapter, max_batch, 148, K, 512).unwrap();
            assert!(targets.iter().all(|&(rows, _)| rows <= max_batch));
            assert!(
                targets.iter().any(|&(rows, _)| rows == max_batch),
                "the serving top bucket keeps a target: {targets:?}"
            );
            // The padding below runs over a synthetic batch no cache seats.
            adapter.unified = None;
            let mut batch = crate::graph_capture_manager::build_synthetic_batch(max_batch, 0);
            batch.data_parallel_splits = (0..=dp).map(|r| r * max_batch / dp).collect();
            batch.kv_inputs.class0_mut().cache_lengths = smallvec::smallvec![0; max_batch];
            let inputs = SpecStepInputs {
                batch_size: max_batch,
                k: K,
                next_k: K,
                draft_tokens: (0..max_batch).map(|_| smallvec::smallvec![0; K]).collect(),
                sampling: GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch),
                per_row: None,
            };
            let padded = adapter.padded(&batch, &inputs).unwrap();
            assert!(
                padded
                    .batch
                    .data_parallel_splits
                    .windows(2)
                    .all(|w| w[1] - w[0] == max_batch.div_ceil(dp))
            );
            assert_eq!(padded.rows.len(), max_batch);
            let padding_rows = (padded.batch.batch_size() - max_batch) as u64;
            assert!(padding_rows > 0 || max_batch.is_multiple_of(dp));
            assert_eq!(adapter.take_padding_tokens(), padding_rows * (1 + K as u64));
            assert_eq!(adapter.take_padding_tokens(), 0);
        }
    }

    #[test]
    fn a_per_row_export_plans_on_the_staged_drafts_curve() {
        let mut adapter = super::unified_tests::per_row_ep8_adapter(2, 256);
        attach_capture_cache(&mut adapter, 2);
        adapter.export.max_seq_len = 131_072;
        adapter.enable_capture(true);
        let targets_for = |k| {
            crate::unified_test_rig::planned_targets(&adapter, 256, 148, k, 65_536)
                .expect("captures are on")
        };
        let full = targets_for(K);
        // Two replicas of 8 rows reach split-K count 4 at 1521, and keep it
        // until count 8 at 2545; the capture claims the band's start.
        for k in [3, K] {
            let targets = targets_for(k);
            assert!(targets.contains(&(16, 1521)), "width {k}: {targets:?}");
            assert_eq!(targets, full, "width {k} plans the width-{K} curve");
        }
        // The cost coverage rule gives all three widths the cost length
        // 1524 at rows 16; the plain export's rungs overlap at that length.
        for per_row in [true, false] {
            let mut adapter = if per_row {
                super::unified_tests::per_row_ep8_adapter(2, 256)
            } else {
                super::unified_tests::ep8_adapter(2, 256)
            };
            attach_capture_cache(&mut adapter, 2);
            adapter.export.max_seq_len = 131_072;
            adapter.enable_capture(true);
            adapter.set_adaptive_width(true);
            let mut runs = Vec::new();
            for width in [7, 5, 3] {
                let ctx = CaptureCtx {
                    max_batch: 256,
                    sm_count: 148,
                    k: width,
                    max_cache_len: 65_536,
                };
                let plan = adapter.boot_capture_plan(&ctx).expect("captures are on");
                runs.extend(plan.into_iter().filter(|c| c.rows == 16).map(|c| {
                    engine_core::WidthRun {
                        width,
                        run_start: c.run_start,
                        bound: c.bound,
                    }
                }));
            }
            let shared = engine_core::shared_cost_length(true, 1524, 131_072, 131_072, 0, runs);
            assert_eq!(shared.length, Some(1524), "one length all widths cover");
            assert!(shared.uncovered.is_empty(), "{shared:?}");
        }
    }

    #[test]
    fn boot_targets_cover_every_split_k_count_per_row_bucket() {
        let mut adapter = super::unified_tests::per_row_ep8_adapter(2, 256);
        attach_capture_cache(&mut adapter, 2);
        adapter.enable_capture(true);
        let past_cache = 1 + 2 * K;
        let max_len = MAX_SEQ_LEN - past_cache;
        let targets =
            crate::unified_test_rig::planned_targets(&adapter, 256, 148, K, 65_536).unwrap();
        let ladder = dp_spec::m3_capture_row_ladder(128);
        let counts_for = |rows| dp_spec::split_k_lengths(rows, max_len, past_cache, 1, 148);
        // Widest rows first; the key holds no cache length, so each split-K
        // count's run captures at its shortest length.
        let expected: Vec<_> = ladder
            .iter()
            .copied()
            .rev()
            .flat_map(|rows| {
                counts_for(rows)
                    .into_iter()
                    .map(move |(_, start)| (2 * rows, start))
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(targets, expected);
        assert!(adapter.captures.policy().count_cap >= targets.len());
        let ctx = CaptureCtx {
            max_batch: 256,
            sm_count: 148,
            k: K,
            max_cache_len: 65_536,
        };
        let plan = adapter.boot_capture_plan(&ctx).expect("captures are on");
        // Flag-off keeps main's bound, the run's shortest length.
        assert!(plan.iter().all(|c| c.bound == c.run_start), "{plan:?}");
        assert!(plan.iter().all(|c| c.claim == c.run_start), "{plan:?}");
        // On an adaptive boot each run reaches one short of the next count's
        // shortest length, the last to the longest reachable length.
        adapter.set_adaptive_width(true);
        let plan = adapter.boot_capture_plan(&ctx).expect("captures are on");
        let bounds: Vec<_> = plan.iter().map(|c| c.bound).collect();
        let expected_bounds: Vec<_> = ladder
            .iter()
            .copied()
            .rev()
            .flat_map(|rows| {
                let counts = counts_for(rows);
                (0..counts.len())
                    .map(move |i| counts.get(i + 1).map_or(max_len, |&(_, next)| next - 1))
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(bounds, expected_bounds);
        assert!(bounds.iter().any(|&bound| bound > 512));
        assert!(plan.iter().all(|c| c.claim == c.run_start), "{plan:?}");
        adapter.set_adaptive_width(false);
        // Without replica padding only a cost sweep plans boot captures, at
        // the exact rows.
        adapter.padding = ReplicaPadding::Off;
        let planned = crate::unified_test_rig::planned_targets;
        assert_eq!(planned(&adapter, 256, 148, K, 65_536), Some(Vec::new()));
        adapter.set_adaptive_width(true);
        assert_eq!(planned(&adapter, 256, 148, K, 65_536), Some(targets));
    }

    /// The adaptive ladder times every width at one rung at one shared cost
    /// length; the per-rung sweep is covered cell-wise by the warmup test.
    #[test]
    fn every_adaptive_rung_plans_every_width_at_one_cost_length() {
        // DP2 EP8, K=7, the deployed widths, at the ladder's floor rung.
        let mut adapter = super::unified_tests::per_row_ep8_adapter(2, 128);
        attach_capture_cache(&mut adapter, 2);
        adapter.export.max_seq_len = 1 << 20;
        adapter.enable_capture(true);
        adapter.set_adaptive_width(true);
        let rung = 8;
        let mut captures = Vec::new();
        for width in [3, 5, 7] {
            let ctx = CaptureCtx {
                max_batch: 128,
                sm_count: 148,
                k: width,
                max_cache_len: 1 << 20,
            };
            let plan = adapter.boot_capture_plan(&ctx).expect("captures are on");
            assert!(
                plan.iter().any(|c| c.rows == 2 * rung),
                "width {width} plans no capture at {rung} rows"
            );
            captures.extend(plan.into_iter().filter(|c| c.rows == 2 * rung).map(|c| {
                engine_core::WidthRun {
                    width,
                    run_start: c.run_start,
                    bound: c.bound,
                }
            }));
        }
        let shared = engine_core::shared_cost_length(true, 1524, 1 << 20, 1 << 20, 0, captures);
        assert!(
            shared.length.is_some_and(|length| length > 0),
            "rows {rung}: {shared:?}"
        );
    }

    #[test]
    fn release_weight_pages_covers_the_retained_mappings() {
        let fixture = crate::spec_runtime::tests::WeightFixture::new("m31-draft");
        let mut adapter = adapter(1);
        assert_eq!(adapter.release_weight_pages(), 0);
        adapter.retain_weight_storage(vec![fixture.load()], Vec::new());
        assert_eq!(adapter.release_weight_pages(), fixture.mapped_bytes);
        assert_eq!(adapter.release_weight_pages(), fixture.mapped_bytes);
    }

    fn batch(prefill: bool, cache_lengths: [u32; 2]) -> ReadyBatch {
        let rows: &[&[i64]] = if prefill {
            &[&[11, 12, 13], &[21, 22]]
        } else {
            &[&[11], &[21]]
        };
        let mut batch = ReadyBatch::default();
        batch.row_offsets.push(0);
        for (i, tokens) in rows.iter().enumerate() {
            batch.sequences.push(SequenceInfo {
                id: RequestId(u64::try_from(i).unwrap() + 1),
                active_tokens: SmallVec::from_slice(tokens),
                cached_token_count: usize::try_from(cache_lengths[i]).unwrap(),
                is_prefilling: prefill,
                ..Default::default()
            });
            batch.tokens.extend(tokens.iter().copied());
            batch
                .row_offsets
                .push(u32::try_from(batch.tokens.len()).unwrap());
        }
        batch.kv_inputs.class0_mut().cache_lengths = smallvec![cache_lengths[0], cache_lengths[1]];
        // The target's two MSA groups carry M3's device record; the drafter's
        // the split-K one.
        batch.kv_inputs.per_group_dispatch_metadata =
            smallvec![smallvec![2, 40], smallvec![2, 40], smallvec![2, 1, 1, 40]];
        batch
    }

    fn step(batch: &ReadyBatch, k: usize) -> SpecStepInputs {
        SpecStepInputs {
            batch_size: 2,
            k,
            next_k: k,
            draft_tokens: (0..2)
                .map(|_| (0..k).map(|x| i64::try_from(x).unwrap()).collect())
                .collect(),
            sampling: GemmaMtpSpecStepExecutor::sampling_params_from_batch(batch),
            per_row: None,
        }
    }

    fn ep8_dp2_adapter_with_batch(max_batch_size: usize) -> MiniMaxM3DsparkSpecStepExecutor {
        ep8_adapter(2, max_batch_size)
    }

    /// An EP8 adapter at `dp` replicas. The recorded EP8/DP2 layout serves
    /// every degree: DP changes shapes, not the input list.
    fn ep8_adapter(dp: usize, max_batch_size: usize) -> MiniMaxM3DsparkSpecStepExecutor {
        let recorded: serde_json::Value = serde_json::from_str(include_str!(
            "../../engine-core/tests/testdata/m31_dspark_contract.json"
        ))
        .unwrap();
        let slots = DsparkSlots::with_ep(8, true);
        // An export from before the leaf split record: the recorded inputs
        // without those entries, renumbered.
        let mut inputs: Vec<serde_json::Value> = recorded["layouts"]["ep8_dp2"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|input| {
                !input["name"]
                    .as_str()
                    .unwrap()
                    .ends_with(".mixed_step_split")
            })
            .cloned()
            .collect();
        for (slot, input) in inputs.iter_mut().enumerate() {
            input["index"] = slot.into();
        }
        let mut inputs = serde_json::Value::from(inputs);
        for d in 0..8 {
            inputs[d]["shape"] = json!([4 / (8 / dp), max_batch_size.div_ceil(dp) * (K + 1), 9]);
            inputs[slots.signal_buffer + d]["shape"] = json!([16]);
        }
        let manifest = json!({"submodel": engine_core::minimax_m3_dspark_contract::SUBMODEL,
            "num_inputs": 270, "inputs": inputs, "acceptance_mode": "greedy",
            "m31_dspark_contract": {"ep_size": 8, "data_parallel_degree": dp,
                "tensor_parallel_degree": 8 / dp}});
        let mut config = export(8);
        config.data_parallel_degree = dp;
        config.expert_parallel = true;
        config.max_batch_size = max_batch_size;
        let mut ex = MiniMaxM3DsparkSpecStepExecutor::new(config, &manifest).unwrap();
        ex.set_handles(
            CompiledModelHandle::test_sentinel(1),
            ModelHandle::test_sentinel(2),
            200_064,
            200_061,
            6144,
            8,
        );
        ex
    }

    #[test]
    fn dspark_mixed_prompt_rows_are_taken_on_tp_and_dp() {
        for (id, dp) in [
            ("modular/MiniMax-M3.1-preview-tp", 1),
            ("modular/MiniMax-M3.1-preview-ep8-dp8", 2),
            ("modular/MiniMax-M3.1-preview-ep8-dp8", 8),
        ] {
            let mut model = engine_core::model_registry::params_for_id(id).expect("registered");
            model.data_parallel = dp;
            assert_eq!(
                MiniMaxM3DsparkSpecStepExecutor::prompt_rows(&model),
                PromptRows::Taken,
                "{id} DP{dp}"
            );
        }
    }

    #[test]
    fn dspark_late_grammar_masks_require_capture_on_tp_and_dp() {
        for (mut ex, expected) in [(adapter(1), true), (ep8_adapter(2, BS), true)] {
            assert!(!ex.grammar_mask_gate());
            ex.enable_capture(true);
            assert_eq!(ex.grammar_mask_gate(), expected);
        }
    }

    #[test]
    fn an_overlap_refusal_names_its_reason() {
        let mut ex = adapter(1);
        let decode = batch(false, [40, 300]);
        assert_eq!(ex.overlap_refusal(&decode, K), Some("graph capture is off"));
        ex.enable_capture(true);
        assert_eq!(ex.overlap_refusal(&decode, K), None);
        assert_eq!(
            ex.overlap_refusal(&batch(true, [40, 300]), K),
            Some("the batch is not width-one decode")
        );
        assert_eq!(
            ex.overlap_refusal(&decode, 0),
            Some("the verify width is not the exported K or a narrowed prefix of it")
        );
        // A narrowed width refuses without the adaptive flag and takes the
        // launch with it.
        assert_eq!(
            ex.overlap_refusal(&decode, 3),
            Some("the verify width is not the exported K or a narrowed prefix of it")
        );
        ex.set_adaptive_width(true);
        assert_eq!(ex.overlap_refusal(&decode, 3), None);
        ex.set_adaptive_width(false);
        assert_eq!(
            ex.overlap_refusal(&decode, 3),
            Some("the verify width is not the exported K or a narrowed prefix of it")
        );
        // The contract: whatever the flag, the widths the overlap launch
        // accepts are the widths the sync path accepts.
        for adaptive in [false, true] {
            ex.set_adaptive_width(adaptive);
            for w in 0..=K + 1 {
                assert_eq!(
                    ex.overlap_refusal(&decode, w).is_none(),
                    ex.width_admitted(w),
                    "width {w} under overlap matches sync"
                );
            }
        }
        for _ in 0..3 {
            ex.refuse_overlap("graph capture is off");
        }
        assert_eq!(ex.overlap_refusals.count("graph capture is off"), 3);
    }

    #[test]
    fn an_ep_contract_may_span_nodes() {
        let mut config = export(8);
        config.data_parallel_degree = 8;
        config.expert_parallel = true;
        let manifest = |ep_size| {
            json!({"m31_dspark_contract": {"ep_size": ep_size,
                "data_parallel_degree": 8, "tensor_parallel_degree": 1}})
        };

        assert!(check_parallel_layout(&config, &manifest(16)).is_ok());
        assert!(check_parallel_layout(&config, &manifest(12)).is_err());
    }

    #[test]
    fn exports_the_adapter_cannot_serve_are_refused() {
        // A score scratch sized for one row per request (the base MEF's).
        let Err(err) = MiniMaxM3DsparkSpecStepExecutor::new(export(2), &manifest(2, BS)) else {
            panic!("a base-sized score scratch was accepted");
        };
        assert!(err.contains("scored rows"), "{err}");
        // A TP1 export at TP2.
        assert!(MiniMaxM3DsparkSpecStepExecutor::new(export(2), &manifest(1, BS * 8)).is_err());
        let mut other = manifest(2, BS * 8);
        other["submodel"] = "unified_dflash_other".into();
        assert!(MiniMaxM3DsparkSpecStepExecutor::new(export(2), &other).is_err());
    }

    #[test]
    fn odd_global_batch_uses_the_compiled_replica_capacity() {
        let ex = ep8_dp2_adapter_with_batch(5);
        let mut b = batch(false, [40, 300]);
        while b.sequences.len() < 5 {
            let mut row = b.sequences[0].clone();
            row.id = RequestId(u64::try_from(b.sequences.len()).unwrap() + 1);
            b.sequences.push(row);
        }
        b.tokens = smallvec![11; 5];
        b.row_offsets = smallvec![0, 1, 2, 3, 4, 5];
        b.kv_inputs.class0_mut().cache_lengths = smallvec![40; 5];
        b.data_parallel_splits = smallvec![0, 3, 5];
        assert!(ex.validate_batch(&b, K).is_ok());
        b.data_parallel_splits = smallvec![0, 4, 5];
        assert!(ex.validate_batch(&b, K).is_err());
    }

    /// A retire that fails does so only after the step's event synchronized:
    /// the scheduler frees the abandoned rows' pages once it returns.
    #[test]
    fn a_failed_retire_comes_after_the_sync() {
        let mut rt = FakeBridge::new().with_execute_recording();
        let mut ex = adapter(2);
        let b = batch(false, [40, 300]);
        let event = rt.event_create();
        rt.event_record(&event);
        let state = InFlight {
            seq: 0,
            event: ex.dropped_overlap.track(0, event),
            key: Some(1),
            outputs: SpecPrevOutputs {
                num_accepted: TensorHandle::default(),
                next_tokens: TensorHandle::default(),
                next_draft: TensorHandle::default(),
                next_draft_scores: None,
                _map: None,
            },
            readback: SpecCapturedReadback::Host(Err(SpecStepError::BackendUnavailable)),
            confidence: ConfidenceReadbackStaged::default(),
            inputs: step(&b, K),
            mapping: vec![0, 1],
            rows: vec![0, 1],
            launched_rows: 2,
            fed: false,
            _feed_map: None,
            _eager_inputs: None,
            tensors: Vec::new(),
            _splits: Vec::new(),
        };
        assert!(ex.retire_overlap(&mut rt, Box::new(state)).is_err());
        assert_eq!(rt.execution_order(), ["record", "synchronize"]);
    }

    #[test]
    fn overlap_retire_reports_the_drafts_the_feed_verified() {
        let mut rt = FakeBridge::new().with_execute_recording();
        let mut ex = adapter(2);
        let outputs = SpecStepOutputs {
            num_accepted: smallvec![1, 2],
            next_tokens: smallvec![40, 50],
            next_draft_tokens: smallvec![
                (10..17).collect::<SmallVec<_>>(),
                (20..27).collect::<SmallVec<_>>()
            ],
            next_draft_scores: None,
            verify_lengths: None,
            replayed_captured: false,
        };
        ex.previous_drafts = Some(outputs.clone());
        let b = batch(false, [40, 300]);
        let event = rt.event_create();
        rt.event_record(&event);
        let state = InFlight {
            seq: 0,
            event: ex.dropped_overlap.track(0, event),
            key: Some(1),
            outputs: SpecPrevOutputs {
                num_accepted: TensorHandle::default(),
                next_tokens: TensorHandle::default(),
                next_draft: TensorHandle::default(),
                next_draft_scores: None,
                _map: None,
            },
            readback: SpecCapturedReadback::Host(Ok(Box::new(outputs))),
            confidence: ConfidenceReadbackStaged::default(),
            inputs: step(&b, K),
            mapping: vec![1, 0],
            rows: vec![0, 1],
            launched_rows: 2,
            fed: true,
            _feed_map: None,
            _eager_inputs: None,
            tensors: Vec::new(),
            _splits: Vec::new(),
        };
        let (_, verified) = ex.retire_overlap(&mut rt, Box::new(state)).unwrap();
        assert_eq!(
            verified.draft_tokens[0].as_slice(),
            (20..27).collect::<Vec<_>>()
        );
        assert_eq!(
            verified.draft_tokens[1].as_slice(),
            (10..17).collect::<Vec<_>>()
        );
    }

    /// Two real rows on replicas 0 and 5 of eight, sampling non-greedily with
    /// a grammar mask on the second.
    fn dp8_step() -> (ReadyBatch, SpecStepInputs) {
        let mut b = batch(false, [40, 300]);
        b.data_parallel_splits = SmallVec::from_slice(&[0, 1, 1, 1, 1, 1, 2, 2, 2]);
        b.spec_bitmasks = Some(vec![vec![None; K + 1], vec![Some(vec![0b101]); K + 1]]);
        let mut inputs = step(&b, K);
        inputs.sampling = SpecSamplingParams {
            per_row_seed: smallvec![7, 8],
            per_row_temperature: smallvec![0.7, 1.0],
            per_row_top_k: smallvec![40, 20],
            per_row_top_p: smallvec![0.9, 0.95],
            max_k: 40,
            min_top_p: 0.9,
        };
        (b, inputs)
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn padding_grows_every_replica_to_the_widest_with_inert_rows() {
        let (mut b, mut inputs) = dp8_step();
        // A second row on replica 5 makes it the widest, at two rows.
        b.sequences.push(SequenceInfo {
            id: RequestId(3),
            active_tokens: smallvec![31],
            cached_token_count: 77,
            ..Default::default()
        });
        b.tokens.push(31);
        b.row_offsets.push(3);
        b.kv_inputs.class0_mut().cache_lengths.push(77);
        b.data_parallel_splits = SmallVec::from_slice(&[0, 1, 1, 1, 1, 1, 3, 3, 3]);
        b.spec_bitmasks.as_mut().unwrap().push(vec![None; K + 1]);
        inputs.batch_size = 3;
        inputs.draft_tokens.push((50..57).collect());
        inputs.sampling.per_row_seed.push(9);
        inputs.sampling.per_row_temperature.push(0.5);
        inputs.sampling.per_row_top_k.push(10);
        inputs.sampling.per_row_top_p.push(0.99);
        let scratch: Vec<_> = (0..8).map(pad_scratch_id).collect();
        let padded = pad_replicas(&b, &inputs, &scratch, None, 4);
        let p = &padded.batch;
        assert_eq!(padded.rows, [0, 20, 21]);
        assert_eq!(p.batch_size(), 32);
        assert_eq!(
            p.data_parallel_splits.as_slice(),
            [0, 4, 8, 12, 16, 20, 24, 28, 32]
        );
        assert_eq!(p.row_offsets.as_slice(), (0..=32).collect::<Vec<u32>>());
        assert!(p.is_width_one_decode());
        padded.inputs.validate().unwrap();
        for (row, seq) in p.sequences.iter().enumerate() {
            if let Some(i) = padded.rows.iter().position(|&r| r == row) {
                assert!(!seq.is_padding);
                assert_eq!(seq.id, b.sequences[i].id);
                assert_eq!(p.tokens[row], b.tokens[i]);
                assert_eq!(
                    p.kv_inputs.class0().cache_lengths[row],
                    b.kv_inputs.class0().cache_lengths[i]
                );
                assert_eq!(padded.inputs.draft_tokens[row], inputs.draft_tokens[i]);
                assert_eq!(
                    padded.inputs.sampling.per_row_top_k[row],
                    inputs.sampling.per_row_top_k[i]
                );
                assert_eq!(
                    p.spec_bitmasks.as_ref().unwrap()[row],
                    b.spec_bitmasks.as_ref().unwrap()[i]
                );
                assert_eq!(padded.store_ids[row], b.sequences[i].id);
            } else {
                // The padding row reads and writes its replica's scratch.
                assert!(seq.is_padding);
                assert_eq!(seq.id, scratch[row / 4]);
                assert_eq!(p.tokens[row], 0);
                assert_eq!(p.kv_inputs.class0().cache_lengths[row], 0);
                assert_eq!(padded.inputs.draft_tokens[row].as_slice(), [0; K]);
                assert_eq!(padded.inputs.sampling.per_row_temperature[row], 0.0);
                assert_eq!(padded.inputs.sampling.per_row_top_k[row], 1);
                assert_eq!(padded.inputs.sampling.per_row_top_p[row], 1.0);
                assert_eq!(p.spec_bitmasks.as_ref().unwrap()[row], vec![None; K + 1]);
                assert!(b.sequences.iter().all(|s| s.id != padded.store_ids[row]));
            }
        }
        // Padding rows widen neither sampling bound the graph bakes.
        assert_eq!(padded.inputs.sampling.max_k, 40);
        assert_eq!(padded.inputs.sampling.min_top_p, 0.9);
        let ids: std::collections::HashSet<_> = padded.store_ids.iter().collect();
        assert_eq!(ids.len(), 32, "the proposal store needs distinct keys");
        // Every class carries the same padded lengths.
        assert!(
            p.kv_inputs
                .classes
                .iter()
                .all(|c| c.cache_lengths == p.kv_inputs.class0().cache_lengths)
        );
    }

    /// Over the unified cache each replica pool grows its own step with inert
    /// rows: the padding rows hold the null page everywhere and no scratch claim
    /// exists (the unified `reserve_pad_scratch` claims nothing).
    #[test]
    fn unified_padding_grows_each_replicas_step_with_null_rows() {
        use engine_core::{BatchRow, BatchView, KvAdmit, StepPhase};
        use engine_kv::{UnifiedKvCache, pool::testing::TestSpec};

        let ts = TestSpec::new().full("g0", 1).full("g1", 2).max_batch(4);
        let mut spec = ts.spec();
        spec.dp_degree = 2;
        let kv = UnifiedKv::new(UnifiedKvCache::for_test(spec, ts.pool_bytes(40)));
        let seat = |id: u64, replica: u32| {
            let tokens = vec![0u32; 32];
            kv.cache()
                .admit(&KvAdmit {
                    id: RequestId(id),
                    tokens: &tokens,
                    media: &[],
                    through: 32,
                    replica,
                    tier: None,
                    hint: None,
                })
                .expect("admit");
            kv.cache().grow(RequestId(id), 40, 0).expect("grow");
        };
        seat(1, 0);
        seat(2, 1);
        seat(3, 1);
        let step_of = |replica: u32, ids: &[u64]| {
            let rows: Vec<BatchRow> = ids
                .iter()
                .map(|id| BatchRow {
                    id: RequestId(*id),
                    cache_len: 32,
                    query_len: 1,
                    phase: StepPhase::Decode,
                    speculative: true,
                    discarded_tail: 0,
                })
                .collect();
            kv.cache().build_step_for(
                replica,
                &BatchView {
                    forward: 1,
                    rows: &rows,
                    pad_to: rows.len(),
                    decode_width: 1,
                },
            )
        };
        let (mut b, mut inputs) = dp8_step();
        b.sequences.push(SequenceInfo {
            id: RequestId(3),
            active_tokens: smallvec![31],
            cached_token_count: 32,
            ..Default::default()
        });
        b.sequences[0].id = RequestId(1);
        b.sequences[1].id = RequestId(2);
        b.tokens.push(31);
        b.row_offsets.push(3);
        b.data_parallel_splits = SmallVec::from_slice(&[0, 1, 3]);
        b.spec_bitmasks.as_mut().unwrap().push(vec![None; K + 1]);
        b.attach_kv_steps([step_of(0, &[1]), step_of(1, &[2, 3])], kv.bindings());
        inputs.batch_size = 3;
        inputs.draft_tokens.push((50..57).collect());
        inputs.sampling.per_row_seed.push(9);
        inputs.sampling.per_row_temperature.push(0.5);
        inputs.sampling.per_row_top_k.push(10);
        inputs.sampling.per_row_top_p.push(0.99);
        let scratch: Vec<_> = (0..2).map(pad_scratch_id).collect();
        let padded = pad_replicas(&b, &inputs, &scratch, Some(&kv), 2);
        let p = &padded.batch;
        assert_eq!(p.batch_size(), 4);
        assert_eq!(p.kv_steps.len(), 2, "one padded step per replica pool");
        let w = p.kv_steps[0].lut_width as usize;
        // Replica 0 had one real row: its second row is the padding row.
        let s0 = &p.kv_steps[0];
        assert_eq!(s0.cache_lengths.as_slice()[1], 0);
        // Replica 1's two rows are untouched.
        assert_eq!(p.kv_steps[1].rows_total(), 2);
        // The per-group view the adapter reads concatenates them in batch order.
        for (g, class) in p.kv_inputs.classes.iter().enumerate() {
            let null = kv.bindings()[usize::from(kv.group_leaf(g).0)].null_id;
            assert_eq!(class.lookup_table.len(), 4 * w, "group {g}");
            assert!(
                class.lookup_table[..w].iter().any(|&v| v != null),
                "the real row keeps its pages"
            );
            assert!(
                class.lookup_table[w..2 * w].iter().all(|&v| v == null),
                "null page"
            );
            assert_eq!(class.cache_lengths.as_slice()[1], 0);
        }
        assert_ne!(
            p.kv_inputs.classes[0].lookup_table,
            p.kv_inputs.classes[1].lookup_table
        );
    }

    #[test]
    fn padded_rows_drop_their_outputs_and_take_no_feed() {
        let outputs = SpecStepOutputs {
            num_accepted: (0..16).collect(),
            next_tokens: (100..116).collect(),
            next_draft_tokens: (0..16).map(|r| smallvec![r; K]).collect(),
            next_draft_scores: None,
            verify_lengths: None,
            replayed_captured: false,
        };
        let real = real_outputs(&outputs, &[0, 10, 11]);
        assert_eq!(real.num_accepted.as_slice(), [0, 10, 11]);
        assert_eq!(real.next_tokens.as_slice(), [100, 110, 111]);
        assert_eq!(real.next_draft_tokens[2].as_slice(), [11; K]);
        // The previous step's real rows sat at 0, 10 and 11 of 16. This step
        // has three rows at width 1, at 1, 3 and 5 of 8; the first request
        // finished (mapped to 3, none) and the other two kept their order.
        let mapping = padded_mapping(&[3, 1, 2], &[0, 10, 11], 16, &[1, 3, 5], 8);
        assert_eq!(mapping.len(), 16);
        assert_eq!(mapping[10], 3);
        assert_eq!(mapping[11], 5);
        // The finished row and every padding row map to none, so the feed
        // bumps no padding row's cache length.
        for (previous, &current) in mapping.iter().enumerate() {
            if previous != 10 && previous != 11 {
                assert_eq!(current, 8, "row {previous}");
            }
        }
        // Without padding the map is the engine's own.
        assert_eq!(padded_mapping(&[1, 2], &[0, 1], 2, &[0, 1], 2), [1, 2]);
    }

    #[test]
    fn padded_retire_keeps_only_real_rows() {
        let mut rt = FakeBridge::new().with_execute_recording();
        let mut ex = adapter(2);
        let padded = SpecStepOutputs {
            num_accepted: smallvec![1, 0, 0, 2],
            next_tokens: smallvec![40, 0, 0, 50],
            next_draft_tokens: (0..4).map(|r| smallvec![r; K]).collect(),
            next_draft_scores: None,
            verify_lengths: None,
            replayed_captured: false,
        };
        let b = batch(false, [40, 300]);
        let event = rt.event_create();
        rt.event_record(&event);
        let state = InFlight {
            seq: 0,
            event: ex.dropped_overlap.track(0, event),
            key: Some(1),
            outputs: SpecPrevOutputs {
                num_accepted: TensorHandle::default(),
                next_tokens: TensorHandle::default(),
                next_draft: TensorHandle::default(),
                next_draft_scores: None,
                _map: None,
            },
            readback: SpecCapturedReadback::Host(Ok(Box::new(padded))),
            confidence: ConfidenceReadbackStaged::default(),
            inputs: step(&b, K),
            mapping: vec![2],
            rows: vec![0, 3],
            launched_rows: 4,
            fed: false,
            _feed_map: None,
            _eager_inputs: None,
            tensors: Vec::new(),
            _splits: Vec::new(),
        };
        let (outputs, _) = ex.retire_overlap(&mut rt, Box::new(state)).unwrap();
        assert_eq!(outputs.num_accepted.as_slice(), [1, 2]);
        assert_eq!(outputs.next_tokens.as_slice(), [40, 50]);
        assert_eq!(outputs.next_draft_tokens[1].as_slice(), [3; K]);
        // The next step's fed drafts come from these real rows.
        assert_eq!(ex.previous_drafts.as_ref().unwrap().next_tokens.len(), 2);
    }

    /// `(dp, max_batch, k, max_cache_len, max_seq_len)` per golden config.
    const GOLDEN_CONFIGS: [(usize, usize, usize, usize, usize); 12] = [
        (2, 8, 7, 512, 1024),
        (2, 17, 7, 512, 1024),
        (2, 64, 3, 65_536, 1024),
        (2, 256, 7, 65_536, 1024),
        (2, 256, 7, 65_536, 131_072),
        (2, 40, 7, 131_072, 196_608),
        (4, 96, 7, 65_536, 131_072),
        (8, 8, 7, 512, 1024),
        (8, 17, 3, 512, 1024),
        (8, 64, 7, 65_536, 131_072),
        (8, 256, 7, 65_536, 131_072),
        (8, 256, 3, 4096, 32_768),
    ];

    fn golden_targets(cfg: (usize, usize, usize, usize, usize)) -> Vec<(usize, usize)> {
        let (dp, max_batch, k, max_cache_len, max_seq_len) = cfg;
        let mut adapter = ep8_adapter(dp, max_batch);
        attach_capture_cache(&mut adapter, dp);
        adapter.export.max_seq_len = max_seq_len;
        adapter.enable_capture(true);
        let mut targets =
            crate::unified_test_rig::planned_targets(&adapter, max_batch, 148, k, max_cache_len)
                .unwrap();
        // Boot captures widest rows first; the goldens are main's
        // narrowest-first order, which each row count's lengths keep.
        assert!(targets.is_sorted_by(|a, b| a.0 >= b.0), "{cfg:?}");
        targets.sort_by_key(|&(rows, _)| rows);
        targets
    }

    /// Golden boot plan and retention cap, recorded from main at
    /// `bfda973d719` before the capture manager: each config's target count,
    /// the fingerprint of the ordered list, and the count cap.
    #[test]
    fn golden_boot_targets_and_capture_limit_match_main() {
        const GOLDEN: [(usize, u64, usize); 12] = [
            (4, 0x35a5_6d79_6d4d_ea2d, 32),
            (9, 0x9a4d_1491_ef6f_de24, 45),
            (64, 0xee31_3196_613b_1ca5, 160),
            (202, 0x31aa_fa08_0cfe_f678, 640),
            (304, 0x8b69_a99a_b683_42f4, 640),
            (104, 0xe71b_fc71_6b1a_dda5, 100),
            (98, 0x5ce4_506e_b5da_3611, 120),
            (1, 0x0010_cdf9_f9a8_266d, 32),
            (3, 0xff16_a555_a912_08ac, 32),
            (37, 0x9dd2_60da_2f63_2373, 40),
            (75, 0x58cf_f5c1_51bd_d7b8, 160),
            (69, 0x550a_5f4d_fca9_a504, 160),
        ];
        for (cfg, (len, fingerprint, limit)) in GOLDEN_CONFIGS.into_iter().zip(GOLDEN) {
            let targets = golden_targets(cfg);
            assert_eq!(targets.len(), len, "{cfg:?}");
            assert_eq!(
                dp_spec::target_fingerprint(&targets),
                fingerprint,
                "{cfg:?}"
            );
            assert_eq!(
                ep8_adapter(cfg.0, cfg.1).captures.policy().count_cap,
                limit,
                "{cfg:?}"
            );
        }
        assert_eq!(
            golden_targets(GOLDEN_CONFIGS[0]),
            [(2, 0), (4, 0), (6, 0), (8, 0)]
        );
        assert_eq!(
            golden_targets(GOLDEN_CONFIGS[8]),
            [(8, 0), (16, 0), (17, 0)]
        );
        assert_eq!(
            golden_targets(GOLDEN_CONFIGS[2])[..6],
            [(2, 0), (2, 1013), (4, 0), (4, 1013), (6, 0), (6, 1013)]
        );
        // A greedy export bakes one bucket; capture off plans nothing.
        assert_eq!(adapter(1).boot_capture_sampling(), Some(vec![(1, 1.0)]));
        let off = ep8_adapter(8, 64);
        assert_eq!(
            crate::unified_test_rig::planned_targets(&off, 64, 148, K, 512),
            Some(Vec::new())
        );
    }
}

#[cfg(test)]
#[path = "minimax_m3_dspark_unified_tests.rs"]
mod unified_tests;
