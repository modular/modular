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
//! Forward-pass executor for Mach batches.
//!
//! The scheduler owns request state and hands the executor one `ReadyBatch` at a
//! time. The executor owns model input wiring, optional graph replay, sampling,
//! and the MAX-backed speculative decoding path.

// The executor carries a few eligibility flags as bools and has long
// execute/initialize routines that wire the forward pass end to end; these are
// intentional for this layer. Token/batch-length -> i64 casts for the MAX C ABI
// are annotated per function so a stray cast elsewhere still lints.
#![allow(
    clippy::too_many_lines,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools,
    clippy::struct_field_names,
    clippy::unnecessary_wraps,
    clippy::trivially_copy_pass_by_ref
)]

use std::{
    collections::{BTreeMap, HashMap, HashSet, hash_map::Entry},
    fmt::Write as _,
    sync::Arc,
    time::Instant,
};

use engine_core::{
    Config, ContextStepMode, ExecutionResult, ExtraInputKind, LaunchedBatch, ModelParams,
    OverlapError, ReadyBatch, RetireResult, RuntimeBridge, SampledToken, Sampler, SamplerSource,
    StepOverlap, TensorHandle, TensorSide, VisionFamily, WeightAdaptation, phase, phase::Phase,
    pipeline_artifact::WeightTransform, ready_batch::SpecStepPlan, scope, vision_plan::VisionPlan,
};
use engine_safetensors::WeightLoader;
use smallvec::{SmallVec, smallvec};
use tracing::{debug, error, info, warn};

use crate::{
    graph_capture_manager::{DecodeReplay, GraphCaptureManager, prefill_warmup_requested},
    kv_leaves::UnifiedKv,
    overlap_executor::{
        OverlapGpuState, SpecFeedGeometry, spec_feed_extra_inputs, spec_feed_geometry,
        spec_mixed_feed_submodel_name,
    },
    persistent_input_map::PersistentInputMap,
    registry_launch_gate::LaunchGate,
    sampler::{ArgmaxSampler, GPUSampler, SamplerPlacement},
    spec_capture::{CaptureOutcome, FailureRule, SizeClass},
    spec_context_overlap::{ContextInFlight, SpecContextOverlap},
    spec_feed::{FeedRefusal, SPEC_FEED_FIXED_INPUTS, SpecFeed, derive_prev_to_curr_map},
    step_chain::{ChainStep, Images, Outputs, Retired, Step, run_synchronously, tokens_result},
};

/// A spec adapter's launched step: its own in-flight state, which the retire
/// hands back to the adapter.
pub(crate) struct OverlapLaunch(Box<dyn std::any::Any + Send>);

impl OverlapLaunch {
    pub(crate) fn into_launched(self, batch: ReadyBatch) -> LaunchedBatch {
        let mut launched = LaunchedBatch::new(batch);
        launched.pinned_result = Some(self.0);
        launched
    }
}

/// Forward-pass executor. Construct with [`new`](Self::new); call
/// [`initialize`](engine_core::Executor::initialize) before any other
/// method.
///
/// Field declaration order matches the C++ destructor order
/// (graph capture → sampler → input map): Rust drops fields top-to-
/// bottom, so declaring `graph_capture` first ensures captured graphs
/// release their tensor references before the persistent input map
/// (whose tensors they reference) is torn down.
pub struct Executor {
    config: Config,
    model: ModelParams,

    /// Captured graphs hold output `TensorMapHandle`s that reference the
    /// persistent input map's wired tensors; drops first.
    graph_capture: Option<GraphCaptureManager>,
    /// Sampler owns its own MEF handles and (for [`GPUSampler`]) a
    /// persistent input map of its own; independent of `input_map`.
    sampler: Option<Box<dyn Sampler>>,
    /// The device-backed spec adapter.
    max_spec_executor: Option<Box<dyn crate::spec_runtime::RuntimeSpecStepExecutor>>,
    /// Whether that adapter has a `context_forward`, read when it is
    /// installed: the accessor borrows the adapter mutably, and
    /// `launches_prefill_async` holds `&self`.
    spec_context_forward: bool,
    /// The spec context steps launched behind the step in flight.
    spec_context: SpecContextOverlap,
    /// Whether an eager spec launch behind a step in flight syncs first.
    launch_gate: LaunchGate,
    /// MAX-backed vision encoder, loaded from `Config::vision_mef_path` at
    /// `initialize` and selected by the model's `vision_family`. `Some` only
    /// on a vision-serving engine; the executor runs it in the prefill path
    /// for batches whose scheduler set `ReadyBatch::vision`.
    vision_executor: Option<Box<dyn crate::vision_executor::VisionEncoder>>,
    /// Vision registry payloads borrow this checkpoint mmap at execute time.
    vision_weight_loader: Option<WeightLoader>,
    /// Vision weights an adaptation materialized (MiniMax-M3's narrowed patch
    /// embedding), which registry payloads point into like the mmap above.
    vision_weight_storage: Vec<Vec<u8>>,
    /// Ref-counted LRU of encoded image embeddings, shared with the scheduler
    /// (which manages per-request entry lifetime via
    /// `ExecutorFacts::vision_cache`). Constructed with the vision path;
    /// `None` on a text-only engine.
    vision_cache: Option<std::sync::Arc<std::sync::Mutex<engine_core::VisionEmbeddingCache>>>,
    /// What `load_vision` captured of the vision MEF's weight-registry
    /// contract, or `Unrecorded` on a text engine or a sidecar-less
    /// export. The driver folds it into the dKV store hash's identity,
    /// which must key on the contract the load verified rather than
    /// re-hash the vision MEF.
    vision_checkpoint_identity: engine_core::CheckpointIdentity,
    /// What a spec adapter's load captured of the resident spec MEF's
    /// weight-registry contract (registry, recorded checkpoint shard
    /// digests, MEF binding hash) — or `Unrecorded` on a base boot
    /// (the bridge's load owns the identity there) or an adapter that
    /// verifies no contract. The driver folds it into the dKV store
    /// hash's identity.
    target_checkpoint_identity: engine_core::CheckpointIdentity,
    /// Accumulates spec-decode counters. Observation-only; no behavior change.
    spec_metrics: engine_spec_step::SpecMetrics,
    /// The row kinds the fused spec graph serves, from the config's one
    /// capability snapshot, which admission and the scheduler read too.
    spec_caps: engine_core::config::SpecCapabilities,
    /// The one capability snapshot `spec_caps` was derived from; each
    /// adapter's load in `load_spec_model` re-verifies its hash binding.
    spec_mef_caps: std::sync::Arc<engine_core::config::SpecMefCapabilities>,
    /// Overlap-scheduling GPU state: the helper MEF handles.
    /// `None` when `overlap_enabled = false`. `pub(crate)` so the adapter
    /// test rigs can arm it over the fake bridge, as the executor's own
    /// tests do.
    pub(crate) overlap: Option<OverlapGpuState>,
    /// Drops last so the captured-graph and sampler tensors can release
    /// their references first.
    input_map: Option<PersistentInputMap>,
    /// The unified KV cache the executor runs over, handed over by
    /// [`Executor::with_unified_kv`] or `attach_unified_kv`. The arena holds
    /// the paged KV, the conv, state and ring pools and the PLE windows as
    /// leaves, and each batch carries its step inputs in `kv_steps`.
    unified: Option<UnifiedKv>,
    /// Where image rows live in the arena's embedding leaf, and the leaf's
    /// view on every device. `None` and empty without the leaf.
    image_layout: Option<engine_core::kv_manager::KvImageLayout>,
    embedding_views: Vec<TensorHandle>,
    /// EP init-handshake result (counters + symmetric-heap pointers). Declared
    /// after `input_map`, which borrows its counter tensors, so the map drops
    /// first. `None` unless `Config::ep_enabled`.
    ep_handshake: Option<crate::ep_init::EpHandshake>,
    /// Reads the EPLB expert-load tallies back; `None` unless the graph counts.
    expert_load_sampler: Option<crate::expert_load_sampler::ExpertLoadSampler>,
    /// Each captured verify graph's boot timing; the scheduler's width
    /// round-up and cost choice read it.
    captured_verify_costs: Vec<engine_core::CapturedVerifyCost>,
    /// The live cost feed: brackets a captured verify step's device work
    /// and resolves the elapsed by polling, at the next step's launch on
    /// the fused route and at the step's own retire on the overlap
    /// routes.
    step_timing: engine_core::StepTimingFeed,
}

/// The one input a mixed step's feed declares past the decode feed's: each
/// row's bonus-token offset.
const MIXED_FEED_EXTRA_INPUTS: usize = 1;

/// The feed identity a per-row verify boot demands: `Ok(per_row_in_effect)`,
/// or an error naming `rebuild` when the boot's feed scatters no draft
/// scores. The loaded feed is looked up by `probe` under the geometry's
/// own submodel name, the `_scores` build a per-row boot demands.
fn spec_feed_per_row_verify(
    per_row_in_effect: bool,
    probe: impl Fn(&str) -> Option<usize>,
    geometry: &SpecFeedGeometry,
) -> Result<bool, String> {
    if per_row_in_effect && probe(&geometry.submodel).is_none() {
        return Err(format!(
            "per-row verify is in effect, but this boot's in-place feed scatters \
             no draft scores, so the scores that choose each row's verified \
             prefix would never reach the graph; rebuild it with {}",
            geometry.rebuild
        ));
    }
    Ok(per_row_in_effect)
}

// SAFETY: every field is `Send`; `CAPIHandle` (transitively held by
// `PersistentInputMap`, `Sampler`, and `GraphCaptureManager`) is `!Sync`
// by design. `Executor` is constructed and then handed off to a single
// dedicated executor `std::thread` that owns it for its entire serving
// lifetime; the scheduler/tokio side never aliases it. The trait's
// `Sync` bound is honored by the same opt-in convention `RuntimeBridge`
// / `KVCacheManager` / `GPUSampler` already use: documented single-
// thread-of-ownership invariant, no shared `&self` calls that obtain
// raw pointers.
unsafe impl Sync for Executor {}

impl Executor {
    /// Build an empty executor. No GPU state is allocated until
    /// [`initialize`](engine_core::Executor::initialize) runs.
    #[must_use]
    pub fn new(config: &Config, model: &ModelParams) -> Self {
        // One snapshot per config, shared with the scheduler's clone, so the
        // two spec gates cannot resolve from different file bytes.
        let spec_caps = config.spec_capabilities(model);
        let spec_mef_caps = config.spec_mef_capabilities();
        Self {
            config: config.clone(),
            model: model.clone(),
            graph_capture: None,
            sampler: None,
            max_spec_executor: None,
            spec_context_forward: false,
            spec_context: SpecContextOverlap::default(),
            launch_gate: LaunchGate::default(),
            vision_executor: None,
            vision_weight_loader: None,
            vision_weight_storage: Vec::new(),
            vision_cache: (!config.vision_mef_path.is_empty()).then(|| {
                std::sync::Arc::new(std::sync::Mutex::new(
                    engine_core::VisionEmbeddingCache::new(config.max_vision_cache_bytes),
                ))
            }),
            vision_checkpoint_identity: engine_core::CheckpointIdentity::Unrecorded,
            target_checkpoint_identity: engine_core::CheckpointIdentity::Unrecorded,
            spec_metrics: engine_spec_step::SpecMetrics::default(),
            spec_caps,
            spec_mef_caps,
            overlap: None,
            input_map: None,
            unified: None,
            image_layout: None,
            embedding_views: Vec::new(),
            ep_handshake: None,
            expert_load_sampler: None,
            captured_verify_costs: Vec::new(),
            step_timing: engine_core::StepTimingFeed::new(),
        }
    }

    /// Build the executor over the unified KV cache. The arena is allocated by
    /// `initialize` (when the engine has not already), the persistent input
    /// map is wired per leaf, and spec adapters read their pools and rings
    /// from the same leaves.
    #[must_use]
    pub fn with_unified_kv(mut self, kv: UnifiedKv) -> Self {
        self.unified = Some(kv);
        self
    }

    /// The prefill warmup over the unified cache: a reserved request admitted
    /// against the pool for the whole chunk, then released.
    ///
    /// `images` ride on the row as a served multimodal prefill's do (their
    /// placeholder positions inside the row's window): the step encodes them
    /// before the forward, as [`engine_core::Executor::execute`] does.
    fn warmup_prefill_unified(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
        shape: crate::unified_warmup::PrefillShape,
        images: &[engine_core::RequestImage],
    ) -> bool {
        let dp = self.model.data_parallel_degree().max(1);
        crate::unified_warmup::prefill(rt, kv, shape, dp, images, |rt, batch| {
            self.fill_vision(rt, batch);
            if self.config.executable_load().loads_base() {
                let input_map = self.input_map.as_mut().expect("initialize ran");
                input_map.update(rt, batch);
                drop(rt.execute_model(batch.batch_id, input_map.map()));
                true
            } else {
                // Both owners run `initialize` before warmup and exit the
                // process on a failed adapter load, so a missing executor is a
                // startup bug. Falling back would hit a base handle a
                // spec-only load never realizes.
                let spec = self
                    .max_spec_executor
                    .as_mut()
                    .expect("the fused spec graph must be initialized before prefill warmup");
                let inputs = crate::spec_runtime::spec_step_inputs(batch, 0, self.config.spec.k)
                    .expect("a context step needs no drafts");
                match spec.execute_step(&inputs, batch, rt) {
                    Ok(_) => true,
                    Err(err) => {
                        warn!(?err, "fused spec prefill warmup failed");
                        false
                    }
                }
            }
        })
    }

    /// A warmup context step through the spec adapter, as a served one runs
    /// when it cannot launch behind the step in flight.
    fn warm_context_step(&mut self, rt: &mut dyn RuntimeBridge, batch: &ReadyBatch) -> bool {
        let (Some(spec), Some(inputs)) = (
            self.max_spec_executor.as_mut(),
            crate::spec_runtime::spec_step_inputs(batch, 0, self.config.spec.k),
        ) else {
            return false;
        };
        match spec.execute_step(&inputs, batch, rt) {
            Ok(_) => true,
            Err(err) => {
                warn!(?err, "launch gate warmup context step failed");
                false
            }
        }
    }

    /// Decode capture warmup over the unified cache. Spec-owned capture is
    /// wired with the spec adapters.
    fn warmup_graph_capture_unified(&mut self, rt: &mut dyn RuntimeBridge, kv: &UnifiedKv) {
        if self.spec_owns_capture() {
            self.warmup_spec_graph_capture(rt, kv);
            if let Some(spec) = self.max_spec_executor.as_ref() {
                engine_telemetry::metrics::record_graph_captured_count(
                    "spec",
                    spec.spec_captured_count() as u64,
                );
            }
            return;
        }
        let Self {
            graph_capture,
            input_map,
            ..
        } = self;
        let Some(gc) = graph_capture.as_mut() else {
            return;
        };
        let pim = input_map
            .as_mut()
            .expect("Executor::warmup_graph_capture called before initialize");
        gc.warmup(rt, pim, kv);
    }

    /// Installs a spec adapter, for a test driving a fake one: the executor
    /// builds the real adapter itself in `load_spec_model`.
    pub fn set_max_spec_executor(
        &mut self,
        executor: impl crate::spec_runtime::RuntimeSpecStepExecutor + 'static,
    ) {
        self.max_spec_executor = Some(Box::new(executor));
        self.note_spec_context_forward();
    }

    /// Arms the live cost feed at the end of the spec warmup. Without the
    /// ladder, or a timed boot cost to compare against, no controller reads
    /// a live cost, so no step pays the events.
    pub(crate) fn arm_live_cost_feed(&mut self, rt: &mut dyn RuntimeBridge) {
        if self.config.spec.adaptive_widths.is_some()
            && engine_core::has_timed_cost(&self.captured_verify_costs)
        {
            self.step_timing.arm(rt, self.config.adaptive_width_floor());
        }
    }

    fn note_spec_context_forward(&mut self) {
        self.spec_context_forward = self
            .max_spec_executor
            .as_mut()
            .is_some_and(|adapter| adapter.context_forward().is_some());
    }

    /// The plain-decode overlap chains, loaded when overlap is on without
    /// speculative decoding.
    fn plain_overlap(&self) -> Option<&crate::overlap_executor::PlainChain> {
        self.overlap.as_ref()?.plain.as_ref()
    }

    /// Accumulated speculative-decoding metrics. Read-only; no behavior change.
    #[must_use]
    pub fn spec_metrics(&self) -> &engine_spec_step::SpecMetrics {
        &self.spec_metrics
    }

    /// Fills `batch`'s image embedding rows: every image on its prefilling
    /// rows is served from the embedding cache or encoded by the vision
    /// submodel (see `fill_batch_vision`). A no-op without images. Reaching
    /// here with vision inputs but no vision executor is a wiring bug:
    /// media-bearing submissions are gated on `Config::vision_mef_path`, whose
    /// load either succeeded in `initialize` or aborted the process.
    fn fill_vision(&mut self, rt: &mut dyn RuntimeBridge, batch: &mut ReadyBatch) {
        if batch.vision.is_none() {
            return;
        }
        let vision_executor = self.vision_executor.as_mut().expect(
            "batch carries vision inputs but no vision executor is loaded \
             (submit_with_media must be gated on Config::vision_mef_path)",
        );
        let cache = self
            .vision_cache
            .as_ref()
            .expect("vision executor constructed without its embedding cache");
        let unified = &self.unified;
        let mut ready = |id: engine_core::RequestId, key: i64| {
            if let Some(kv) = unified {
                kv.cache().image_ready(id, key);
            }
        };
        let mut arena = self
            .image_layout
            .map(|layout| crate::vision_executor::ArenaImages {
                layout,
                views: &self.embedding_views,
                ready: &mut ready,
            });
        crate::vision_executor::fill_batch_vision_in_arena(
            rt,
            vision_executor.as_mut(),
            cache,
            arena.as_mut(),
            self.model.hidden_size,
            batch,
        );
    }

    /// Whether `launch` runs a spec context step behind the step in flight,
    /// on the executor's path ([`Self::launch_context_step`]).
    ///
    /// The context step needs no feed, so it needs only the overlap loop, not a
    /// verify step the chain can take: an adapter that overlaps its verify
    /// steps only under capture still launches its context steps whenever
    /// the loop overlaps.
    fn context_overlap_eligible(&self, batch: &ReadyBatch) -> bool {
        matches!(batch.spec_plan, SpecStepPlan::Context)
            && batch.vision.is_none()
            && self.spec_context_steps_async()
    }

    /// Launches a context step behind the step in flight: the adapter submits
    /// a forward over inputs of its own, so the step in flight's are never
    /// written. A verify step behind it is fed from it only through an adapter
    /// that takes that feed ([`launch_behind_context`]). `None` falls back to the
    /// synchronous step, as a refused spec-overlap launch does.
    fn launch_context_step(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
    ) -> Option<OverlapLaunch> {
        if let Some(kv) = &self.unified {
            kv.apply_step_ops(rt, &batch.kv_steps);
        }
        let inputs = crate::spec_runtime::spec_step_inputs(batch, 0, self.config.spec.k)?;
        let adapter = self.max_spec_executor.as_mut()?.context_forward()?;
        match self.spec_context.launch(adapter, rt, inputs, batch) {
            Ok(step) => Some(OverlapLaunch(Box::new(step))),
            Err(e) => {
                warn!("spec context launch failed ({e:?}); falling back to sync execute");
                None
            }
        }
    }

    /// Settles a context step [`Self::launch_context_step`] launched, which
    /// returns before the device workers have submitted its forward. The loop
    /// gets here through `sample_after_masks`, once the step before it has retired;
    /// the next launch gets here first if nothing else did.
    fn settle_context_step(&mut self, rt: &mut dyn RuntimeBridge, launched: &LaunchedBatch) {
        let Some(step) = (launched.pinned_result.as_ref())
            .and_then(|state| state.downcast_ref::<ContextInFlight>())
        else {
            return;
        };
        let Some(adapter) = (self.max_spec_executor.as_mut()).and_then(|e| e.context_forward())
        else {
            return;
        };
        self.spec_context.settle(adapter, rt, step);
    }

    /// The result of a spec step an overlap chain retired: each row's committed
    /// tokens and the drafts it proposed for the next step.
    fn spec_step_result(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
        outputs: &engine_spec_step::SpecStepOutputs,
        inputs: &engine_spec_step::SpecStepInputs,
    ) -> RetireResult {
        if inputs.k > 0 {
            crate::spec_runtime::record_committed_verify(
                &mut self.spec_metrics,
                &batch,
                &outputs.num_accepted,
            );
        }
        let next_draft: SmallVec<[SmallVec<[i64; 4]>; 32]> = outputs
            .next_draft_tokens
            .iter()
            .map(|row| row.iter().copied().collect())
            .collect();
        let committed = engine_spec_step::assemble_committed_tokens(inputs, outputs)
            .map_err(|e| OverlapError(format!("spec-overlap assemble: {e:?}")))?;
        let sampled_tokens: SmallVec<[SmallVec<[SampledToken; 4]>; 32]> = committed
            .into_iter()
            .map(|row| row.into_iter().map(SampledToken::new).collect())
            .collect();
        // An inert step serves no request, so its retire takes no
        // sample: a resolved real pair waits for the next real retire.
        let timed = !batch.inert && self.step_timing.is_armed();
        // This retire's sync covers only pairs older than its step: the
        // step's own end event may follow its readback.
        if timed {
            self.step_timing.poll_at_retire(rt);
        }
        Ok(ExecutionResult {
            batch,
            sampled_tokens,
            request_errors: Vec::new(),
            spec_next_draft_tokens: Some(next_draft),
            spec_next_draft_scores: outputs.next_draft_scores.clone(),
            spec_verify_lengths: outputs.verify_lengths.clone(),
            step_timing: timed.then(|| self.step_timing.observe(rt)).flatten(),
        })
    }

    /// Launch a spec decode batch under overlap. Builds the spec-step inputs,
    /// matches the previous spec batch by request identity, and hands the realize
    /// helpers + previous in-flight handle to the spec adapter's async launch.
    /// Returns `None` (caller falls back to synchronous `execute()`) when the
    /// spec adapter is absent or the launch errors — `Err` is never produced
    /// here.
    // Draft/batch counts cast to i64 for the MAX C ABI's int64 shapes.
    #[allow(clippy::cast_possible_wrap)]
    fn launch_spec_overlap(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        prev: Option<&LaunchedBatch>,
    ) -> Option<OverlapLaunch> {
        // Decode batches never carry vision (scheduler invariant), and the
        // spec feed has no image inputs.
        debug_assert!(
            batch.vision.is_none(),
            "vision batches are not supported on the spec-overlap async chain",
        );
        if let Some(kv) = &self.unified {
            kv.apply_step_ops(rt, &batch.kv_steps);
        }
        let Self {
            max_spec_executor,
            overlap,
            config,
            spec_metrics,
            step_timing,
            ..
        } = self;
        let max_spec = max_spec_executor.as_mut()?;
        let overlap = overlap.as_ref()?;
        // A mixed step's rows pack more than one token, so its feed goes by
        // offset.
        let feed = if batch.is_mixed() {
            overlap.spec_realize_mixed_inplace.as_ref()
        } else {
            overlap.spec_realize_inplace.as_ref()
        };
        let helpers = crate::spec_runtime::SpecOverlapHelpers {
            update_cache_lengths: overlap.update_cache_lengths.as_ref()?,
            realize_spec_tokens: overlap.realize_spec_tokens.as_ref()?,
            realize_drafts: overlap.realize_drafts.as_ref()?,
            spec_realize_inplace: feed,
        };

        let SpecStepPlan::Verify { k } = batch.spec_plan else {
            unreachable!("only a verify step rides the spec-overlap chain");
        };
        let batch_size = batch.batch_size();
        let inputs = crate::spec_runtime::spec_step_inputs(batch, k, config.spec.k)?;

        if k > 0 {
            spec_metrics.record_decode_batch();
            spec_metrics.record_attempt();
        }
        // A context step on the shared chain feeds the rows whose prompt it
        // finishes, when the adapter takes that feed.
        if let Some(p) = prev
            && matches!(p.batch.spec_plan, SpecStepPlan::Context)
            && batch.shares_a_row_with(&p.batch)
            && let Some(context) =
                (p.pinned_result.as_ref()).and_then(|state| state.downcast_ref::<ContextInFlight>())
        {
            let adapter = &mut **max_spec;
            return launch_behind_context(adapter, rt, batch, p, context, &inputs, &helpers);
        }
        // A step that ran synchronously (a context step, or a verify step that
        // fell back) left no device outputs to feed, so this launch has no
        // previous step, as the plain realize treats it. The adapter would
        // refuse its result as another's state and send the launch down the
        // synchronous path too. A row of that step, still a step behind on the
        // host, waits for its commit (`mark_synchronous`); one that arrives
        // anyway is refused in `launch`. A context step this launch does not
        // feed from leaves its rows waiting for its commit.
        let prev = match prev {
            Some(p)
                if matches!(p.batch.spec_plan, SpecStepPlan::Context)
                    || p.pinned_result
                        .as_ref()
                        .is_some_and(|r| r.is::<ExecutionResult>()) =>
            {
                if batch.shares_a_row_with(&p.batch) {
                    return None;
                }
                None
            }
            prev => prev,
        };
        // Match the previous spec batch by request identity (same key the plain
        // realize uses; slots are reused LIFO so identity is the safe key).
        let prev_inflight =
            prev.and_then(|p| p.pinned_result.as_ref().map(|inf| (inf.as_ref(), &p.batch)));
        let prev_to_curr: Vec<i64> = match prev_inflight {
            Some((_, prev_batch)) => {
                let prev_ids: Vec<_> = prev_batch.sequences.iter().map(|s| s.id).collect();
                let curr_ids: Vec<_> = batch.sequences.iter().map(|s| s.id).collect();
                derive_prev_to_curr_map(&prev_ids, &curr_ids)
            }
            None => vec![batch_size as i64],
        };

        // An inert step (an idle engine's null probe) skips the feed
        // entirely, so the pending real pair survives its launch.
        let timed = !batch.inert && step_timing.is_armed();
        // Staging sits inside the bracket, the readback outside; mixed and
        // width-0 steps open none, and only the stride's sample is timed.
        let bracket = timed && inputs.k > 0 && !batch.is_mixed();
        let rows = if bracket {
            batch.widest_replica_row_count()
        } else {
            0
        };
        let sampled = bracket && step_timing.take_sample(rows);
        if sampled {
            step_timing.open(rt);
        }
        let launched = max_spec.launch_overlap_with(
            &inputs,
            batch,
            rt,
            &helpers,
            prev_inflight.map(|(inf, _)| inf),
            &prev_to_curr,
        );
        match launched {
            Ok((inflight, replayed)) => {
                if sampled {
                    step_timing.close(rt, inputs.k, rows, replayed);
                }
                Some(OverlapLaunch(inflight))
            }
            Err(e) => {
                // A failed launch closes no bracket: an unanswered pair
                // would wedge the feed, so the open one is abandoned.
                if bracket {
                    step_timing.abandon(sampled);
                }
                warn!("spec-overlap launch failed ({e:?}); falling back to sync execute");
                None
            }
        }
    }

    /// True in fused-spec-capture mode (spec + graph capture + a MAX spec
    /// executor on an algorithm that captures): warmup captures the spec
    /// adapter's graphs. A spec boot builds no main-model
    /// `GraphCaptureManager`, so this is the only capture it has.
    fn spec_owns_capture(&self) -> bool {
        self.config.spec.enabled
            && self.config.enable_graph_capture
            && self.max_spec_executor.is_some()
    }

    /// Checks the registry's slot map against the compiled graph, and expands
    /// it to the device-major layout the graph consumes. Exits on a mismatch.
    fn check_slot_map(&mut self, rt: &mut dyn RuntimeBridge, n_devices: usize) {
        // The base executable's sidecar decides whether the paged leaves end
        // with the split record; a spec-only boot widens in its own adapter.
        // Read once: the layout, the width binding and the dtype check below
        // reuse it.
        let loads_base = self.config.executable_load().loads_base();
        let manifest = loads_base
            .then(|| engine_core::config::read_input_spec_manifest(&self.config.model_path))
            .flatten();
        if manifest.is_none()
            && loads_base
            && engine_core::config::input_spec_exists(&self.config.model_path)
        {
            error!(
                model = %self.model.name,
                sidecar = %engine_core::config::input_spec_path(&self.config.model_path).display(),
                "cannot read the input-spec sidecar; re-export the MEF with gen_mef --input-spec"
            );
            engine_core::exit_now(1);
        }
        if manifest.is_none() && loads_base {
            // A base MEF without a sidecar predates the decode view; bind
            // each decode-view group's dispatch record to the width the
            // pre-view record declares.
            self.model.bind_pre_decode_view_dispatch();
        }
        // Which MAX pipeline module API built the MEF the executor serves,
        // read from the base MEF's input-spec sidecar (`module_api`) rather
        // than an operator flag. A value that is neither "v2" nor "v3" is
        // fatal here (the reader names the sidecar).
        let module_api = match engine_core::config::read_module_api(&self.config.model_path) {
            Ok(api) => api,
            Err(e) => {
                error!(model = %self.model.name, "{e}");
                engine_core::exit_now(1);
            }
        };
        self.model.input_slots =
            match self
                .model
                .consumed_input_slots(manifest.as_ref(), module_api, n_devices)
            {
                Ok(slots) => slots,
                Err(e) => {
                    error!(
                        error = %e,
                        model = %self.model.name,
                        n_devices,
                        "cannot build the input-slot layout the MEF consumes"
                    );
                    engine_core::exit_now(1);
                }
            };

        // Bind each MLA group's dispatch record to the width its MEF
        // declares, read from the sidecar's rows through the expanded map;
        // every sizing and staging site below reads the schema this sets.
        if let Some(manifest) = &manifest {
            match engine_core::slot_map_check::dispatch_metadata_for_sidecar(&self.model, manifest)
            {
                Ok(schemas) => {
                    for (g, schema) in schemas.into_iter().enumerate() {
                        self.model.kv_cache_configs[g].dispatch_metadata = schema;
                    }
                }
                Err(e) => {
                    error!(model = %self.model.name, mef = %self.config.model_path, "{e}");
                    engine_core::exit_now(1);
                }
            }
        }

        // Arity gate: the MEF's declared input count must match the slot map,
        // or MLRT SIGABRTs during graph-capture warmup ("incorrect number of
        // argument to an invokable" — the invokable arity runs 5 past the
        // input-spec count, but the SPEC count is what model_input_count
        // reads and what the map must match). This turns that C++ abort into
        // an init-time diagnostic naming the model and both counts. Scoped to
        // maps declaring the M-RoPE input — the drift class that motivated it
        // (a MEF exported before the position input was wired lacks [3, None]) —
        // because reaching the count today means re-deserializing the MEF
        // (the bridge's main compiled handle is private, and probing
        // input_size_bytes at an in-range symbolic slot aborts).
        // TODO(DISTINF): widen to every model once the bridge exposes the
        // main model's input count directly.
        let slots = &self.model.input_slots;
        if self.config.executable_load().loads_base()
            && slots
                .extra_input_of_kind(ExtraInputKind::DecoderPositionIds)
                .is_some()
            && let Some(expected) = slots.total_slots(n_devices)
        {
            let compiled = rt.load_mef(&self.config.model_path);
            if let Some(actual) = rt.model_input_count(&compiled)
                && actual != expected
            {
                error!(
                    model = %self.model.name,
                    mef_inputs = actual,
                    slot_map_inputs = expected,
                    n_devices,
                    "the language MEF's input count does not match the input-slot \
                     map; was the MEF exported against an older graph (for \
                     example, one from before the M-RoPE position input was wired)?"
                );
                engine_core::exit_now(1);
            }
        }

        // The arity check above compares counts, which a field reorder inside
        // MAX does not change: both sides of the two reorders that shipped
        // declared 18 inputs. Compare the dtype the graph declares at each
        // slot this crate computes, which they did change. A mismatch is fatal
        // rather than a warning -- the run would serve fluent, wrong output.
        if let Some(manifest) = manifest {
            let expectations =
                engine_core::slot_map_check::base_slot_expectations(&self.model, n_devices);
            if let Err(e) = engine_core::slot_map_check::check_slot_map(&manifest, &expectations) {
                error!(
                    model = %self.model.name,
                    mef = %self.config.model_path,
                    "{e}",
                );
                engine_core::exit_now(1);
            }
            if let Err(e) =
                engine_core::slot_map_check::check_kv_group_axes(&manifest, &self.model, n_devices)
            {
                error!(model = %self.model.name, mef = %self.config.model_path, "{e}");
                engine_core::exit_now(1);
            }
            // The axis check above is silent on dtype; this one compares each
            // wired kv_blocks record's dtype against its group's, so a pinned
            // fp32 state leaf exported bf16 is refused here, not misread later.
            if let Err(e) = engine_core::slot_map_check::check_kv_block_shapes(
                &manifest,
                &self.model,
                n_devices,
            ) {
                error!(model = %self.model.name, mef = %self.config.model_path, "{e}");
                engine_core::exit_now(1);
            }
            debug!(
                slots = expectations.len(),
                "language MEF slot map confirmed against its input-spec sidecar",
            );
            // A graph that appends its signal buffers after every declared
            // input shifts the signal run, not any dtype the check above
            // compares, when its layout is off by one input. Compare the count.
            if engine_core::model_registry::signal_buffers_after_inputs(&self.model.name)
                && let Some(expected) = self.model.input_slots.total_slots(n_devices)
                && let Some(declared) = manifest
                    .get("num_inputs")
                    .and_then(serde_json::Value::as_u64)
                && usize::try_from(declared).ok() != Some(expected)
            {
                error!(
                    model = %self.model.name,
                    mef = %self.config.model_path,
                    mef_inputs = declared,
                    slot_map_inputs = expected,
                    n_devices,
                    "the MEF's declared input count does not match the expanded \
                     input-slot map; was it exported at another device count or \
                     against another graph revision?"
                );
                engine_core::exit_now(1);
            }
        }
    }

    /// Folds the tallies through a [`engine_core::eplb::LoadCollector`] at
    /// the `--eplb` stat interval. `None` without `--eplb`, or for an export
    /// that installed a placement the engine cannot read yet: the graph still
    /// counts into the tallies, nothing reads them. Exits on any other
    /// refusal.
    fn expert_load_sampler_for(
        &self,
        shape: engine_core::eplb::ExpertLoadShape,
    ) -> Option<crate::expert_load_sampler::ExpertLoadSampler> {
        let Some(eplb) = &self.config.eplb else {
            info!("the graph counts EPLB expert load; serve with --eplb to read it back");
            return None;
        };
        let spec = match engine_core::eplb::EplbSpec::read(self.config.eplb_mef_path()) {
            Ok(spec) => spec,
            Err(e) => {
                error!("{e}");
                engine_core::exit_now(1);
            }
        };
        match engine_core::eplb::LoadWindow::new(&spec, &eplb.runtime) {
            Ok(window) => Some(crate::expert_load_sampler::ExpertLoadSampler::new(
                eplb.runtime.stat_interval_steps,
                shape,
                engine_core::eplb::LoadCollector::spawn(window),
            )),
            Err(e @ engine_core::eplb::CollectorError::PlacementUnknown) => {
                warn!("{e}; the graph counts expert load but nothing reads it back");
                None
            }
            Err(e) => {
                error!("{e}");
                engine_core::exit_now(1);
            }
        }
    }

    /// A registry slot map has no shape of its own for the tally, so the
    /// compiled graph's declared size must be the sidecar's.
    fn check_registry_tally(
        &self,
        rt: &dyn RuntimeBridge,
        n_devices: usize,
        shape: engine_core::eplb::ExpertLoadShape,
    ) {
        // A spec-only load's fused graph sizes its own tallies, which its
        // adapter checks.
        if !self.config.executable_load().loads_base() {
            return;
        }
        let slots = &self.model.input_slots;
        let Some((idx, _)) = slots.extra_input_of_kind(engine_core::ExtraInputKind::EplbExpertLoad)
        else {
            error!("the EPLB sidecar says the export counts, but the model declares no tally");
            engine_core::exit_now(1);
        };
        let base = slots.extra_input_slot(idx, n_devices);
        for slot in base..base + n_devices {
            let declared = rt.input_size_bytes(slot);
            if declared.is_some_and(|bytes| bytes != shape.bytes()) {
                error!(
                    slot,
                    ?declared,
                    expected = shape.bytes(),
                    "the graph's expert-load tally is not the EPLB sidecar's {:?} uint64",
                    shape.dims()
                );
                engine_core::exit_now(1);
            }
        }
    }

    /// Reads the tallies back after a serving forward is enqueued.
    fn sample_expert_load(&mut self, rt: &mut dyn RuntimeBridge, batch: &ReadyBatch) {
        if let (Some(sampler), Some(ep)) = (&mut self.expert_load_sampler, &self.ep_handshake) {
            let mut mix = routed_token_mix(batch);
            if let Some(spec) = &mut self.max_spec_executor {
                mix.padding_tokens = spec.take_padding_tokens();
            }
            sampler.after_forward(rt, &ep.expert_load, mix);
        }
    }

    /// The byte size of one EP atomic-counter buffer, the compiled graph's
    /// declared input.
    fn ep_counter_bytes(&self, rt: &mut dyn RuntimeBridge, n_devices: usize) -> Option<u64> {
        let slots = &self.model.input_slots;
        let (counters_idx, _) = slots
            .extra_input_of_kind(engine_core::ExtraInputKind::EpAtomicCounters)
            .unwrap_or_else(|| {
                error!("--ep requires a model whose input map declares EP atomic counters");
                engine_core::exit_now(1);
            });
        rt.input_size_bytes(slots.extra_input_slot(counters_idx, n_devices))
    }

    /// Refuses a helper feed MEF built for another geometry: it writes a
    /// correct-looking subset of the destinations and leaves the rest stale.
    fn check_feed_arity(
        label: &str,
        declared: Option<usize>,
        expected: usize,
        submodel: &str,
        rebuild: &str,
        n_devices: usize,
        kv_groups: usize,
    ) -> Result<(), String> {
        match declared {
            Some(declared) if declared == expected => Ok(()),
            _ => Err(format!(
                "{label} MEF is built for another geometry (declared {declared:?} inputs, \
                 expected {expected}, submodel {submodel}, {n_devices} devices, {kv_groups} KV \
                 groups); rebuild it with {rebuild}"
            )),
        }
    }

    /// Checks the spec feeds the overlap state loaded against the geometry
    /// this boot serves.
    ///
    /// # Errors
    /// Why a loaded feed is not this boot's.
    fn check_spec_feeds(&self, n_devices: usize) -> Result<(), String> {
        // The in-place feed's destinations are fixed at MEF build time by `--tp`
        // / `--kv-groups`, and a mismatch is silent: a `--tp 1` graph run at TP2
        // bumps device 0's `cache_lengths` and leaves the other shard at the
        // host's unbumped value, which reads as a subtly wrong answer rather than
        // an error.
        //
        // The match is on the submodel NAME, not the input count. TP and the
        // KV-group count enter the input list only as a product, so `--tp 2
        // --kv-groups 1` and `--tp 1 --kv-groups 2` are the same arity with the
        // cache destinations on different devices — an arity check alone passes
        // helpers it should reject. The count is still asserted afterwards, to
        // catch a graph carrying the right name and the wrong body.
        let Some(overlap) = self.overlap.as_ref() else {
            return Ok(());
        };
        if overlap.spec_realize_inplace.is_some() {
            // A per-row verify boot's feed must scatter the previous step's
            // draft scores; a feed that scatters none cannot serve it. The
            // geometry's own name is the `_scores` build's, whatever fused
            // backend the boot serves.
            let wanted_per_row = self.config.per_row_verify_in_effect();
            let geometry = spec_feed_geometry(&self.config, &self.model, n_devices, wanted_per_row);
            let kv_groups = geometry.kv_groups;
            let per_row = spec_feed_per_row_verify(
                wanted_per_row,
                |name| overlap.spec_realize_named_input_count(name),
                &geometry,
            )?;
            debug_assert_eq!(
                per_row, wanted_per_row,
                "the gate passes only the flag it was given"
            );
            let feed = SpecFeed::from(geometry);
            // A helper built before the `_narrow` ABI ties the previous step's
            // draft width to this one's, so it serves only an engine that verifies
            // every proposed draft.
            let narrows = self.config.narrows_decode_verify();
            match feed.check(|name| overlap.spec_realize_named_input_count(name), narrows) {
                Ok(()) => {}
                Err(FeedRefusal::Predates { legacy }) => {
                    return Err(format!(
                        "the spec_realize_inplace MEF ({legacy}) predates the feed that trims \
                         the previous step's drafts, which \
                         --num-speculative-tokens-per-batch-size or a width list in \
                         --num-speculative-tokens needs under overlap; rebuild it with {}",
                        feed.rebuild,
                    ));
                }
                Err(FeedRefusal::Geometry { declared }) => Self::check_feed_arity(
                    "spec_realize_inplace",
                    declared,
                    feed.expected_inputs,
                    &feed.submodel,
                    &feed.rebuild,
                    n_devices,
                    kv_groups,
                )?,
            }
        }
        // A loaded mixed-chain helper must match the int32-draft mixed feed.
        if overlap.spec_realize_mixed_inplace.is_some() {
            let kv_groups = self.model.kv_cache_configs.len();
            let dp = self.model.data_parallel_degree();
            // A per-row verify boot's mixed feed scatters the scores too,
            // so it demands the `_scores` build of the mixed helper.
            let per_row = self.config.per_row_verify_in_effect();
            let submodel = spec_mixed_feed_submodel_name(per_row, dp, kv_groups);
            Self::check_feed_arity(
                "spec_realize_mixed_inplace",
                overlap.spec_realize_mixed_named_input_count(&submodel),
                SPEC_FEED_FIXED_INPUTS
                    + kv_groups * n_devices
                    + 1
                    + MIXED_FEED_EXTRA_INPUTS
                    + spec_feed_extra_inputs(per_row),
                &submodel,
                &format!(
                    "gen_overlap_helpers --dp {dp} --tp {n_devices} --kv-groups {kv_groups} \
                     --next-draft-dtype int32{}",
                    if per_row { " --draft-scores" } else { "" }
                ),
                n_devices,
                kv_groups,
            )?;
        }
        Ok(())
    }

    /// Pairs the sidecar's confidence declarations against the registered
    /// drafter before the graph loads.
    fn pair_confidence_outputs(&self) -> Result<engine_core::config::ConfidenceOutputs, String> {
        engine_core::config::spec_confidence_outputs(
            &self.model.name,
            self.config.spec.algorithm,
            &self.spec_mef_caps,
        )
    }
}

/// The tokens each `MoE` layer routes for `batch`, by role: a verify step runs
/// every row's drafts through the target beside its own tokens, so its routed
/// tokens exceed the committed positions by the drafts.
fn routed_token_mix(batch: &ReadyBatch) -> engine_core::eplb::BatchMix {
    let drafts = match batch.spec_plan {
        SpecStepPlan::Verify { k } => batch.batch_size() * k,
        SpecStepPlan::Plain | SpecStepPlan::Context => 0,
    };
    engine_core::eplb::BatchMix {
        prefill_tokens: batch.prefill_token_count() as u64,
        decode_tokens: batch.decode_token_count() as u64,
        draft_tokens: drafts as u64,
        padding_tokens: 0,
    }
}

impl Executor {
    #[must_use]
    pub fn overlap_capable(&self) -> bool {
        self.overlap.is_some()
    }

    #[must_use]
    pub fn supports_grammar_mask_gate(&self) -> bool {
        if !self.config.spec.enabled {
            return self.overlap.is_some();
        }
        self.spec_mef_caps.bitmask_acceptance
            && self.spec_overlap_capable()
            && self
                .max_spec_executor
                .as_ref()
                .is_some_and(|adapter| adapter.grammar_mask_gate())
    }

    /// Whether the chain takes a mixed verify step: the adapter says so (it
    /// gates `--overlap-mixed-batches` on capture and a data-parallel export)
    /// and the boot loaded the mixed feed.
    #[must_use]
    pub fn spec_overlap_takes_mixed_batches(&self) -> bool {
        self.spec_overlap_capable()
            && self
                .overlap
                .as_ref()
                .is_some_and(|overlap| overlap.spec_realize_mixed_inplace.is_some())
            && self
                .max_spec_executor
                .as_ref()
                .is_some_and(|adapter| adapter.spec_overlap_takes_mixed_batches())
    }

    /// Whether spec batches can actually take the overlap path.
    ///
    /// Reporting this wrongly is not a missed speedup, it is wrong output: the
    /// scheduler stops bumping `cache_lengths` host-side as soon as overlap is
    /// active for a spec batch, leaving the variable `num_accepted + 1` bump to
    /// the device feed. Under tensor parallelism the eager chain feeds device 0
    /// only, so it would leave every other shard's cache short and the forward
    /// would attend over a truncated KV window. Only the in-place feed is
    /// device-major, so under TP that one is the requirement, as it is at any
    /// degree for an adapter that has no other feed.
    #[must_use]
    pub fn spec_overlap_capable(&self) -> bool {
        let Some(overlap) = self.overlap.as_ref() else {
            return false;
        };
        let Some(adapter) = self.max_spec_executor.as_ref() else {
            return false;
        };
        if !adapter.overlap_capable()
            || overlap.realize_spec_tokens.is_none()
            || overlap.update_cache_lengths.is_none()
            || overlap.realize_drafts.is_none()
        {
            return false;
        }
        if self.config.effective_device_ordinals().len() > 1 || adapter.feeds_in_place_only() {
            return overlap.spec_realize_inplace.is_some();
        }
        true
    }

    /// The capability `context_overlap_eligible` reads: it needs the overlap
    /// state, not a verify step the chain can take.
    #[must_use]
    pub fn spec_context_steps_async(&self) -> bool {
        self.spec_context_forward && self.overlap.is_some()
    }

    /// A verify step behind a context step launches fed from it when verify
    /// steps overlap and the adapter takes that feed.
    #[must_use]
    pub fn spec_verify_feeds_from_context_steps(&self) -> bool {
        self.spec_context_steps_async()
            && self.spec_overlap_capable()
            && (self.max_spec_executor.as_ref())
                .is_some_and(|adapter| adapter.feeds_verify_from_context_steps())
    }

    /// Whether the overlap loop takes the spec adapter's context steps but
    /// not its verify steps.
    #[must_use]
    pub fn overlaps_context_steps_only(&self) -> bool {
        self.spec_context_steps_async() && !self.spec_overlap_capable()
    }

    fn step_overlap(&self) -> StepOverlap {
        if !self.overlap_capable() {
            StepOverlap::Off
        } else if self.spec_overlap_capable() {
            StepOverlap::Spec {
                context_steps: if !self.spec_context_steps_async() {
                    ContextStepMode::Sync
                } else if self.spec_verify_feeds_from_context_steps() {
                    ContextStepMode::FeedsVerify
                } else {
                    ContextStepMode::Async
                },
                mixed_batches: self.spec_overlap_takes_mixed_batches(),
                grammar_mask_gate: self.supports_grammar_mask_gate(),
            }
        } else if self.spec_context_steps_async() {
            StepOverlap::ContextStepsOnly
        } else {
            StepOverlap::Plain {
                grammar_mask_gate: self.supports_grammar_mask_gate(),
            }
        }
    }
}

impl engine_core::Executor for Executor {
    fn attach_unified_kv(&mut self, kv: &dyn std::any::Any) -> bool {
        match kv.downcast_ref::<UnifiedKv>() {
            Some(kv) => {
                self.unified = Some(kv.clone());
                true
            }
            None => false,
        }
    }

    fn initialize(&mut self, rt: &mut dyn RuntimeBridge) {
        crate::vision_landing::init(rt, &self.config);
        if let Some(kv) = &self.unified {
            // The engine allocates the arena itself, right before the executor
            // initializes, when it decides when to measure memory around it.
            if !kv.cache().is_allocated()
                && let Err(e) = kv.cache().allocate(rt)
            {
                error!(error = %e, "unified KV arena allocation failed");
                engine_core::exit_now(1);
            }
        }

        let n_devices = self.config.effective_device_ordinals().len();
        // Image rows the scheduler places in the arena's embedding leaf are
        // copied from the leaf's view on each device.
        if let Some(kv) = &self.unified
            && let Some(layout) = engine_kv::UnifiedKvCache::image_layout(kv.cache())
        {
            let binding = kv.cache().leaf_binding(layout.leaf);
            // One set of views for the copies `copy_rows` reads, one for the
            // writes this executor issues: a handle is not shared.
            let views = || -> Vec<TensorHandle> {
                (0..n_devices)
                    .map(|device| {
                        rt.create_view(
                            kv.cache().leaf_view(layout.leaf, device),
                            &binding.shape,
                            binding.dtype,
                        )
                    })
                    .collect()
            };
            crate::vision_landing::publish_embedding_views(views());
            self.embedding_views = views();
            self.image_layout = Some(layout);
        }
        self.check_slot_map(rt, n_devices);

        // EP gate — enforce here too (not just in the driver) so a direct
        // embedder cannot bypass it.
        if let Err(e) = self.config.validate_ep_compatibility(&self.model) {
            error!(error = %e, "expert-parallel configuration rejected");
            engine_core::exit_now(1);
        }
        // EP init handshake (max/mach/docs/expert-parallelism.md, contract 1): allocate the
        // zero-filled counters, run the ep-init MEF once, and capture the
        // symmetric-heap pointer tables the forward re-reads every step. Runs
        // BEFORE PersistentInputMap::new, which wires the counters and tables.
        // The counter size is MEF-declared (EPLocalSyncCounters is a function
        // of the expert count, which Mach does not model).
        self.ep_handshake = if self.config.ep_enabled {
            if let Err(error) = engine_core::config::check_ep_init_binding(
                &self.config.ep_init_mef_path,
                self.config.ep_init_forward_mef_path(),
            ) {
                error!(model = %self.model.name, "{error}");
                engine_core::exit_now(1);
            }
            // A spec-only load compiles no base executable, so the fused graph
            // declares the counter size.
            let counter_bytes = if self.config.executable_load().loads_base() {
                self.ep_counter_bytes(rt, n_devices)
            } else {
                self.max_spec_executor
                    .as_ref()
                    .and_then(|spec| spec.ep_counter_bytes())
            };
            let Some(counter_bytes) = counter_bytes else {
                error!(
                    "cannot introspect the EP counter size from the MEF \
                     (was it compiled with gen_mef --ep-size?)"
                );
                engine_core::exit_now(1);
            };
            // Counters are int32: a zero-sized or non-4-multiple slot means the
            // MEF lacks the EP tail (or a schema mismatch). Fail with an
            // actionable error rather than panicking in run_ep_init's
            // `counter_elems >= 1` assert.
            if counter_bytes == 0 || counter_bytes % 4 != 0 {
                error!(
                    counter_bytes,
                    "EP counter slot is not a non-empty int32 buffer \
                     (was the MEF compiled with gen_mef --ep-size?)"
                );
                engine_core::exit_now(1);
            }
            let Ok(counter_elems) = usize::try_from(counter_bytes / 4) else {
                error!(
                    counter_bytes,
                    "EP counter element count does not fit in usize"
                );
                engine_core::exit_now(1);
            };
            match crate::ep_init::run_ep_init(
                rt,
                &self.config.ep_init_mef_path,
                n_devices,
                counter_elems,
            ) {
                Ok(mut handshake) => {
                    if let Some(shape) = self.config.eplb_expert_load {
                        self.check_registry_tally(rt, n_devices, shape);
                        handshake.alloc_expert_load(rt, n_devices, shape);
                        self.expert_load_sampler = self.expert_load_sampler_for(shape);
                    }
                    Some(handshake)
                }
                Err(e) => {
                    error!(error = %e, "EP init handshake failed");
                    engine_core::exit_now(1);
                }
            }
        } else {
            None
        };

        if let Some(adapter) = self.max_spec_executor.as_mut()
            && let Err(error) = adapter.configure_ep(rt, self.ep_handshake.as_ref())
        {
            error!(%error, "speculative EP input setup failed");
            engine_core::exit_now(1);
        }

        if self.config.executable_load().loads_base() {
            if let Err(e) =
                crate::persistent_input_map::indexer_scratch_shape(&self.config, &self.model, rt)
            {
                error!(model = %self.model.name, "{e}");
                engine_core::exit_now(1);
            }

            let Some(kv) = self.unified.as_ref() else {
                error!("Executor::initialize needs the unified KV cache (with_unified_kv)");
                engine_core::exit_now(1);
            };
            self.input_map = Some(PersistentInputMap::new(
                &self.config,
                &self.model,
                rt,
                kv,
                self.ep_handshake.as_ref(),
            ));
        }

        // The fused spec graph samples every row and owns capture, so a spec
        // boot builds neither a sampler nor the base capture manager.
        let loads_base = self.config.executable_load().loads_base();
        if loads_base {
            self.sampler = Some(match &self.config.sampler_source {
                SamplerSource::HostArgmax => {
                    info!(
                        vocab_size = self.model.vocab_size,
                        sampleable_vocab = self.model.sampleable_vocab(),
                        "sampler: host argmax"
                    );
                    Box::new(ArgmaxSampler::new(
                        self.model.vocab_size,
                        self.model.sampleable_vocab(),
                    )) as Box<dyn Sampler>
                }
                SamplerSource::Mef(path) => {
                    info!(sampler_path = %path, "loading sampler MEF");
                    let sampler = GPUSampler::new(
                        self.model.vocab_size,
                        self.model.sampleable_vocab(),
                        self.config.max_batch_size,
                        rt,
                        path,
                        &self.config.sampler,
                        SamplerPlacement::Device,
                        None,
                    );
                    if let Some(refusal) = engine_core::config::padding_bound_refusal(
                        &self.model,
                        engine_core::model_registry::requires_strict_load(&self.model.name),
                        sampler.bitmask_capable(),
                    ) {
                        error!(%refusal, sampler_path = %path, "sampler MEF refused");
                        engine_core::exit_now(1);
                    }
                    info!(
                        vocab_size = self.model.vocab_size,
                        sampleable_vocab = self.model.sampleable_vocab(),
                        temperature = self.config.sampler.temperature,
                        top_k = self.config.sampler.top_k,
                        top_p = self.config.sampler.top_p,
                        "sampler: GPU MEF",
                    );
                    Box::new(sampler)
                }
            });
        }

        if self.config.enable_graph_capture && loads_base {
            if let Some(why) = self.model.decode_capture_blocker() {
                warn!("graph capture requested but {why}; running eager decode");
            } else {
                self.graph_capture = Some(GraphCaptureManager::new(&self.config, &self.model));
            }
        }

        // Hand the unified cache to the spec adapter, which then reads its
        // tensors, lookup tables and row-id tables from the leaves.
        if let Some(kv) = self.unified.clone()
            && let Some(spec) = self.max_spec_executor.as_mut()
            && !spec.set_unified_kv(kv)
        {
            error!("the speculative adapter cannot run over the unified KV cache");
            engine_core::exit_now(1);
        }

        // Normally loaded by `load_vision_model` before the KV pool; a direct
        // embedder that skipped that call still gets the encoder here.
        if self.vision_executor.is_none() {
            self.load_vision(rt);
        }

        // ---- Overlap scheduling GPU state -----------------------------------
        //
        // Must be last in initialize() so sampler and PIM are already set up
        // (we need to know whether the GPU sampler is active).
        if let Err(err) = self.config.validate_spec_overlap_capability(
            self.max_spec_executor
                .as_ref()
                .is_some_and(|adapter| adapter.overlap_capable()),
        ) {
            error!("{err}");
            engine_core::exit_now(1);
        }

        self.arm_overlap(rt);

        // Only a boot that can arm the mixed feed loads it; every other boot
        // keeps the serialized mixed step, so an unset path is not an error.
        let mixed_feed = self.config.mixed_verify_in_effect(&self.model)
            && self
                .max_spec_executor
                .as_ref()
                .is_some_and(|adapter| adapter.spec_overlap_takes_mixed_batches());
        if mixed_feed
            && let Some(state) = self.overlap.as_mut()
            && let Err(msg) = state.load_mixed_spec_feed(&self.config, rt)
        {
            if !self.config.overlap_defaulted {
                error!("overlap scheduling init error: {msg}");
                engine_core::exit_now(1);
            }
            self.step_aside_from_overlap(&msg);
        }

        // Before the capability check, so a defaulted overlap that steps aside
        // here is checked as a synchronous boot.
        self.arm_spec_feeds(n_devices);

        if let Err(err) = self
            .config
            .validate_spec_overlap_capability(self.spec_overlap_capable())
        {
            error!("{err}");
            engine_core::exit_now(1);
        }

        // Spec + overlap + capture now compose through the in-place feed, so say
        // once which shape the flags selected rather than leave it to be
        // inferred from three unrelated log lines.
        if self.overlap.is_some() && self.config.spec.enabled {
            let captured_feed = self
                .overlap
                .as_ref()
                .is_some_and(|o| o.spec_realize_inplace.is_some());
            info!(
                tensor_parallel = n_devices > 1,
                graph_capture = self.config.enable_graph_capture,
                captured_feed,
                spec_overlap_capable = self.spec_overlap_capable(),
                context_steps_only = self.overlaps_context_steps_only(),
                context_steps_async = self.spec_context_steps_async(),
                verify_fed_from_context_steps = self.spec_verify_feeds_from_context_steps(),
                mixed_batches = self.spec_overlap_takes_mixed_batches(),
                "spec overlap mode selected",
            );
        }

        if self.config.release_weight_pages {
            self.release_checkpoint_pages(rt);
        }

        info!("executor initialized");
    }

    fn load_spec_model(&mut self, rt: &mut dyn RuntimeBridge) {
        // A test's fake, installed before boot, stands in for the load.
        if self.max_spec_executor.is_some() {
            return;
        }
        let adapter = match self.spec_adapter_to_load() {
            Ok(Some(adapter)) => adapter,
            Ok(None) => return,
            Err(reason) => {
                error!(model = %self.model.name, "{reason}");
                engine_core::exit_now(1);
            }
        };
        match adapter {
            SpecAdapter::MiniMaxM3Dspark => self.load_minimax_m3_dspark(rt),
            SpecAdapter::Block => self.initialize_block_spec(rt),
            SpecAdapter::GemmaMtp => self.load_gemma_mtp_spec(rt),
        }
        self.note_spec_context_forward();
    }

    fn load_vision_model(&mut self, rt: &mut dyn RuntimeBridge) {
        if self.vision_executor.is_none() {
            self.load_vision(rt);
        }
    }

    fn idle_step(&mut self, rt: &mut dyn RuntimeBridge) -> bool {
        let Some(kv) = self.unified.clone() else {
            return false;
        };
        let width = if self.config.spec.enabled {
            self.config.spec.k
        } else {
            0
        };
        // One row on every data-parallel replica: a DP step carries a row
        // bound per replica, and every replica joins the EP collectives.
        let counts = vec![1; kv.replicas()];
        let batch =
            crate::unified_warmup::null_probe(&kv, &counts, 0, width, self.config.spec.enabled);
        let spec_metrics = self.spec_metrics.clone();
        let _ = self.execute(rt, batch);
        self.spec_metrics = spec_metrics;
        true
    }

    fn execute(&mut self, rt: &mut dyn RuntimeBridge, mut batch: ReadyBatch) -> ExecutionResult {
        scope!(Phase::ExecExecute);
        // Advance the profiler's per-iteration step counter (drives its
        // warmup/active window, mirroring MAX's step() at end of Model::execute).
        // No-op unless a capture is armed.
        max_sys_internal::profiling::step();
        // Lazily start/stop the on-demand CUPTI capture on this (CUDA-context)
        // thread to match the armed state: the admin thread that flips the arm
        // flag cannot start the trace (no CUDA context bound there), so the
        // engine loop reconciles it once per iteration (cheap when steady), and
        // the shutdown path reconciles once more through the same helper.
        crate::reconcile_capture();
        // Names this NVTX window after the batch it runs, so a profiler
        // timeline attributes every kernel launched below (and, on the eager
        // prefill path, the compiler-generated per-op stub ranges nested inside
        // it) to this exact batch, and while a capture records the sampled
        // batch groups them under its annotation: kernels → batch → request.
        // RAII: the window closes on every return path below.
        let _trace = crate::batch_trace::BatchTrace::begin(&batch);
        let batch_size = batch.batch_size();

        // Recurrent-state slot work on the execution stream: snapshots of the
        // state the previous forward produced, then the wipes and restores that
        // prepare newly claimed slots for this one. Issuing it here rather than
        // at claim time on the scheduler thread is what orders each against the
        // forward it belongs with.
        if let Some(kv) = &self.unified {
            assert!(
                batch.is_unified_kv(),
                "an executor over the unified KV cache needs the batch's KV step inputs",
            );
            kv.apply_step_ops(rt, &batch.kv_steps);
        }

        if self.config.spec.enabled && !batch.is_prefill() {
            self.spec_metrics.record_decode_batch();
        }

        // Vision encode runs before either forward, the fused spec graph's
        // context step or the base input map update, so both inject real
        // embedding rows.
        self.fill_vision(rt, &mut batch);

        // The scheduler's plan is the dispatch: a spec boot has no other
        // forward to fall back to, so a plan the fused graph cannot run is an
        // invariant violation rather than a reason to pick another path. A
        // verify step may return up to `k + 1` committed tokens per row: the
        // scheduler has already populated each row's drafts, reserved `k + 1`
        // target KV positions, and will store the returned next-round drafts.
        match batch.spec_plan {
            SpecStepPlan::Verify { k } => {
                let mixed_width = self
                    .spec_caps
                    .mixed_verify
                    .then(|| self.config.spec_mixed_width());
                let narrow_decode = self.config.narrows_decode_verify();
                assert!(
                    verify_plan_fits_the_graph(
                        &batch,
                        k,
                        self.config.spec.k,
                        narrow_decode,
                        mixed_width
                    ),
                    "a verify plan at width {k} needs a width-one decode batch at the \
                     exported width {} (or a scheduled or adaptive width below it), or \
                     under mixed verify a mixed batch at the mixed width {mixed_width:?}, \
                     without images or widened decode rows",
                    self.config.spec.k
                );
                let result = self.run_fused_step(batch, k, rt);
                self.sample_expert_load(rt, &result.batch);
                return result;
            }
            SpecStepPlan::Context => {
                let result = self.run_fused_step(batch, 0, rt);
                self.sample_expert_load(rt, &result.batch);
                return result;
            }
            SpecStepPlan::Plain => {}
        }
        assert!(
            !self.config.spec.enabled,
            "a spec-only load has no base forward for a {:?} batch",
            batch.spec_plan
        );

        // Split-borrow the three sub-component fields so the borrow
        // checker tracks them independently across the replay / eager
        // branches below.
        let Self {
            graph_capture,
            sampler,
            input_map,
            ..
        } = self;
        let input_map = input_map
            .as_mut()
            .expect("Executor::execute called before initialize");

        {
            phase!(Phase::ExecBuildInputs);
            input_map.update(rt, &batch);
        }

        // Try graph-replay first for decode-only batches. On hit, the
        // returned `&mut TensorMapHandle` borrows from the captured unit in
        // `graph_capture`'s store; on miss (or non-decode), fall through
        // to eager `execute_model`.
        let captured_output = if batch.is_decode() {
            graph_capture.as_mut().and_then(|gc| {
                phase!(Phase::ExecLaunch);
                // `exec.launch` covers two unrelated things — this replay on
                // the decode path and the eager `execute_model` below — so a
                // shift in either is invisible in the total. The detail splits
                // them: eager cost is `exec.launch` minus this. It is the only
                // host region large enough to hide a few-hundred-microsecond
                // regression, and until now nothing could see inside it.
                phase!(Phase::ExecGraphReplay);
                // `input_map.update` above staged the input set the graph
                // replays against.
                gc.try_replay(rt, input_map, &batch)
            })
        } else {
            None
        };

        let sampler = sampler
            .as_mut()
            .expect("Executor::execute called before initialize");
        // Keep `output_map`'s lifetime contained within the branch that
        // produces it — captured replay returns a borrow into
        // `graph_capture`'s store, eager produces a fresh stack-owned
        // `TensorMapHandle`. Inlining the sample call into both branches
        // avoids holding a hybrid lifetime across the call.
        let flat_tokens: SmallVec<[SampledToken; 32]> = if let Some(map_ref) = captured_output {
            phase!(Phase::ExecSample);
            sampler.sample(rt, map_ref, &batch)
        } else {
            let mut eager_output = {
                // `execute_model` blocks until the forward completes, so this
                // region is device wait rather than enqueue cost, and
                // `exec.forward` is flagged blocking to match.
                phase!(Phase::ExecForward);
                rt.execute_model(batch.batch_id, input_map.map())
            };
            phase!(Phase::ExecSample);
            // A decode replay (the branch above) never holds a scoring row.
            if batch.has_label_scoring() {
                sampler.score_labels(rt, &mut eager_output, &batch);
            }
            sampler.sample(rt, &mut eager_output, &batch)
        };

        // Sampler trait contract is "parallel to batch.sequences" — every
        // current impl already pads short results itself, but defend in depth.
        let mut padded: SmallVec<[SampledToken; 32]> = flat_tokens;
        if padded.len() != batch_size {
            warn!(
                returned = padded.len(),
                batch_size, "sampler token count mismatch; failing the unsampled rows",
            );
            padded.resize(batch_size, SampledToken::unusable());
        }

        let sampled_tokens: SmallVec<[SmallVec<[SampledToken; 4]>; 32]> =
            padded.into_iter().map(|tok| smallvec![tok]).collect();

        if let Some(vision) = &mut batch.vision {
            vision.device_embeddings = None;
        }
        self.sample_expert_load(rt, &batch);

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

    /// Launch phase of the overlap two-phase API (DISTINF-136).
    ///
    /// The driver's dispatch-before-commit loop calls `launch(batch_N)` then
    /// `retire(prev)`. A spec decode batch dispatches on the spec adapter's
    /// chain and any other on the plain [`crate::step_chain`] that takes it; each
    /// leaves an in-flight record for `retire()` to wait on. A batch neither
    /// takes runs `execute()` synchronously here and stashes its
    /// `ExecutionResult` for `retire()` to hand back.
    ///
    /// The overlap arms move the batch into the `LaunchedBatch`, which carries
    /// it to the retire. Only the synchronous
    /// fallback clones it (pure data — no GPU handles), because `execute()`
    /// consumes the original.
    fn launch(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
        prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        phase!(Phase::ExecLaunch);
        // Before the launch gate reads free memory, so the figure counts what
        // that step's submission allocates.
        if let Some(prev) = prev {
            self.settle_context_step(rt, prev);
        }
        // The overlap arms return without `execute()`, so they open the batch's
        // trace range themselves; the sync fallback below drops it first, as
        // `execute()` opens its own.
        let trace = crate::batch_trace::BatchTrace::begin(&batch);
        // A context step behind a step in flight, and any spec step behind a
        // context step, allocates an eager forward's transients while that
        // step may still be on the device.
        if self.spec_context_forward
            && prev.is_some_and(|prev| {
                matches!(batch.spec_plan, SpecStepPlan::Context)
                    || matches!(prev.batch.spec_plan, SpecStepPlan::Context)
            })
        {
            self.launch_gate.admit(rt);
        }
        // Spec-overlap: dispatch-before-commit for the fused spec forward,
        // feeding the previous step's device outputs through the realize helpers.
        // Engages whenever overlap and the spec realize helpers are operational
        // and the batch is a spec decode batch.
        let context = self.context_overlap_eligible(&batch)
            && !prev.is_some_and(|prev| batch.shares_a_row_with(&prev.batch));
        if context && let Some(launched) = self.launch_context_step(rt, &batch) {
            return Ok(launched.into_launched(batch).with_inputs_released());
        }
        if self.spec_overlap_capable()
            && rides_the_spec_overlap_chain(&batch, self.spec_overlap_takes_mixed_batches())
            && let Some(launched) = self.launch_spec_overlap(rt, &batch, prev)
        {
            self.sample_expert_load(rt, &batch);
            let launched = launched.into_launched(batch);
            // An adapter that takes a context step submits every kernel of a
            // step before its launch returns, so a context step may launch
            // behind it.
            return Ok(if self.spec_context_forward {
                launched.with_inputs_released()
            } else {
                launched
            });
        }
        let Self {
            sampler,
            input_map,
            overlap,
            graph_capture,
            unified,
            vision_executor,
            vision_cache,
            model,
            image_layout,
            embedding_views,
            ..
        } = self;
        // A prompt's next chunk behind its chunk in flight rides the chain;
        // a prefill carrying another row of the step in flight does not.
        let takes = |batch: &ReadyBatch| {
            !batch.is_prefill()
                || !prev.is_some_and(|prev| batch.shares_a_fed_row_with(&prev.batch))
        };
        if let Some(plain) = overlap.as_mut().and_then(|o| o.plain.as_mut())
            && takes(&batch)
        {
            let mut batch = batch;
            let mut ready = |id: engine_core::RequestId, key: i64| {
                if let Some(kv) = unified.as_ref() {
                    kv.cache().image_ready(id, key);
                }
            };
            let mut images = (vision_executor.as_deref_mut())
                .zip(vision_cache.as_deref())
                .map(|(encoder, cache)| Images {
                    encoder,
                    cache,
                    hidden: model.hidden_size,
                    arena: image_layout.map(|layout| crate::vision_executor::ArenaImages {
                        layout,
                        views: embedding_views,
                        ready: &mut ready,
                    }),
                });
            crate::step_chain::fill_images(images.as_mut(), rt, &mut batch)?;
            if let Some(kv) = unified.as_ref() {
                kv.apply_step_ops(rt, &batch.kv_steps);
            }
            let step = Step {
                forward: input_map.as_mut().expect("launch before initialize"),
                feed: Some(&plain.feed),
                capture: (graph_capture.as_mut()).map(|capture| capture as &mut dyn DecodeReplay),
                outputs: Outputs::Sampled(
                    sampler.as_deref_mut().expect("launch before initialize"),
                ),
                forward_batch: None,
            };
            let launched = (plain.chain)
                .launch(rt, &batch, prev.and_then(ChainStep::of), step)?
                .into_launched(batch)
                .with_inputs_released();
            self.sample_expert_load(rt, &launched.batch);
            return Ok(launched);
        }
        drop(trace);
        run_synchronously(batch, prev, |batch| self.execute(rt, batch))
    }

    fn sample_after_masks(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        launched: &mut LaunchedBatch,
    ) -> Result<(), OverlapError> {
        self.settle_context_step(rt, launched);
        match self.overlap.as_mut().and_then(|o| o.plain.as_mut()) {
            Some(plain) => plain.chain.finish(
                rt,
                launched,
                Outputs::Sampled(
                    self.sampler
                        .as_deref_mut()
                        .expect("launch before initialize"),
                ),
                self.graph_capture
                    .as_mut()
                    .map(|capture| capture as &mut dyn DecodeReplay),
            ),
            None => Ok(()),
        }
    }

    /// Retire a launched batch: a plain chain's through
    /// [`crate::step_chain::StepChain::retire`], a context step's through the context chain
    /// ([`SpecContextOverlap::retire`]), a synchronous step's stashed
    /// `ExecutionResult` as it is, and any other through the spec adapter
    /// that launched it.
    fn retire(&mut self, rt: &mut dyn RuntimeBridge, mut launched: LaunchedBatch) -> RetireResult {
        if let Some(plain) = self.overlap.as_mut().and_then(|o| o.plain.as_mut())
            && ChainStep::of(&launched).is_some()
        {
            let retired = plain.chain.retire(
                rt,
                launched,
                Outputs::Sampled(
                    self.sampler
                        .as_deref_mut()
                        .expect("launch before initialize"),
                ),
                self.graph_capture
                    .as_mut()
                    .map(|capture| capture as &mut dyn DecodeReplay),
                0,
            )?;
            return match retired.outputs {
                Ok(Retired::Tokens(tokens)) => Ok(tokens_result(retired.batch, tokens)),
                Ok(Retired::Spec(_)) | Err(_) => Err(OverlapError(
                    "a plain chain step retired without its sampled tokens".into(),
                )),
            };
        }
        phase!(Phase::ExecRetire);
        if SpecContextOverlap::launched(&launched) {
            let step = (launched.pinned_result.take())
                .and_then(|state| state.downcast::<ContextInFlight>().ok())
                .expect("a context step");
            let adapter = (self.max_spec_executor.as_mut())
                .and_then(|max_spec| max_spec.context_forward())
                .expect("a context step retires on the adapter that launched it");
            let retired = self.spec_context.retire(adapter, rt, *step);
            if let Some(max_spec) = self.max_spec_executor.as_mut() {
                max_spec.context_step_retired(retired.as_ref().ok().map(|(outputs, _)| outputs));
            }
            let (outputs, inputs) =
                retired.map_err(|e| OverlapError(format!("spec context retire: {e:?}")))?;
            return self.spec_step_result(rt, launched.batch, &outputs, &inputs);
        }
        if let Some(any) = launched.pinned_result.take() {
            // The synchronous fallback stashes its `ExecutionResult` in the
            // same slot (every prefill, plus any batch the overlap paths
            // declined), so claim that before handing the box to the spec
            // adapter — which would otherwise refuse a result it never
            // launched and fail the batch.
            match any.downcast::<ExecutionResult>() {
                Ok(result) => return Ok(*result),
                Err(any) => match self.max_spec_executor.as_mut() {
                    Some(max_spec) => {
                        let (outputs, inputs) = max_spec
                            .retire_overlap(rt, any)
                            .map_err(|e| OverlapError(format!("spec-overlap retire: {e:?}")))?;
                        return self.spec_step_result(rt, launched.batch, &outputs, &inputs);
                    }
                    None => launched.pinned_result = Some(any),
                },
            }
        }
        launched
            .__take_retire_result()
            .ok_or_else(|| OverlapError("retire: nothing launched to retire".into()))
    }

    fn warmup_prefill(&mut self, rt: &mut dyn RuntimeBridge, prefill_cap: Option<usize>) -> bool {
        let Some(kv) = self.unified.clone() else {
            warn!("prefill warmup skipped: no unified KV cache");
            return false;
        };
        if !self.warms_prefill(&kv) {
            info!(
                "prefill warmup skipped: this spec adapter warms no context \
                 step on a sized pool, so its first one backs the workspaces"
            );
            return false;
        }
        scope!(Phase::CaptureWarmup);
        let requested = self.prefill_warmup_width(prefill_cap);
        let max_rows = crate::unified_warmup::max_rows_per_replica(&kv);
        let mut shapes =
            crate::unified_warmup::widest_shapes(requested, self.config.max_seq_len, max_rows);
        if self.model.prefill_context_parallel
            && let Some(shape) = crate::unified_warmup::pcp_widest_context(
                requested,
                self.config.max_seq_len,
                max_rows,
                self.model.page_size,
                &engine_core::kv_sizing::PCP,
            )
            && !shapes.contains(&shape)
        {
            shapes.push(shape);
        }
        let mut ran = true;
        for shape in shapes {
            // A chunk's workspaces also grow with the context it attends over
            // (MLA latent conversion, split-K partials, indexer scores), so the
            // memory ledger also measures the widest chunk at the tail of the
            // longest sequence. Only on a stand-in cache: its rows hold no
            // pages, where a sized pool may not hold a whole sequence.
            if shape.cache_len > 0 && !kv.is_stand_in() {
                continue;
            }
            ran &= self.warmup_prefill_unified(rt, &kv, shape, &[]);
        }
        ran
    }

    fn warmup_vision(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        prefill_cap: Option<usize>,
        image: &engine_core::RequestImage,
    ) -> bool {
        if self.vision_executor.is_none() {
            info!("vision warmup skipped: no vision encoder is loaded");
            return false;
        }
        let Some(kv) = self.unified.clone() else {
            warn!("vision warmup skipped: no unified KV cache");
            return false;
        };
        if !kv.is_stand_in() {
            // Only a stand-in holds the widest chunk at the longest context.
            return false;
        }
        if !self.warms_prefill(&kv) {
            info!("vision warmup skipped: no forward to warm");
            return false;
        }
        scope!(Phase::CaptureWarmup);
        let width = self.prefill_warmup_width(prefill_cap);
        let tail = self.config.max_seq_len.saturating_sub(width);
        let Some(images) =
            vision_warmup_images(image, self.config.max_image_embedding_rows, tail, width)
        else {
            warn!(
                item_rows = image.num_tokens,
                width,
                max_image_embedding_rows = self.config.max_image_embedding_rows,
                "vision warmup skipped: no vision rows fit a prefill step"
            );
            return false;
        };
        let ran = self.warmup_prefill_unified(
            rt,
            &kv,
            crate::unified_warmup::PrefillShape::row(width, tail),
            &images,
        );
        // The warmup's rows are zero pixels' embeddings under a key no request
        // carries; nothing may serve them.
        if let Some(cache) = &self.vision_cache {
            cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
        }
        ran
    }

    fn warmup_decode(&mut self, rt: &mut dyn RuntimeBridge) -> bool {
        let Some(kv) = self.unified.clone() else {
            warn!("decode warmup skipped: no unified KV cache");
            return false;
        };
        if !kv.is_stand_in() {
            // A sized pool cannot hold the widest batch at the longest context.
            return false;
        }
        if self.spec_graph_owns_text_forward() {
            return self.warmup_spec_eager_decode(rt, &kv);
        }
        if !self.config.executable_load().loads_base() {
            info!("decode warmup skipped: no base executable");
            return false;
        }
        scope!(Phase::CaptureWarmup);
        let rows = self.config.max_batch_size.max(1);
        // The batch bound is global: spread it over the replicas.
        let steps =
            crate::unified_warmup::decode_warmup_counts(rows, self.model.data_parallel_degree());
        let cache_len = self.config.max_seq_len.saturating_sub(1).max(1);
        if !self.eager_decode_step(rt, &kv, &steps[0], cache_len) {
            warn!(rows, cache_len, "decode warmup skipped: KV claim failed");
            return false;
        }
        for counts in &steps[1..] {
            self.eager_decode_step(rt, &kv, counts, cache_len);
        }
        true
    }

    fn rewire_kv(&mut self, rt: &mut dyn RuntimeBridge) -> Result<(), String> {
        // The base forward's inputs wire the KV views once, at initialize.
        if let Some(map) = self.input_map.as_mut() {
            map.rewire_kv(rt);
        }
        // Each spec adapter rewires what it still holds from before sizing.
        // The vision encoder, the overlap state and the sampler keep no KV
        // view.
        if let Some(spec) = self.max_spec_executor.as_mut() {
            spec.rewire_kv(rt)?;
        }
        Ok(())
    }

    fn warmup_graph_capture(&mut self, rt: &mut dyn RuntimeBridge) {
        if let Some(kv) = self.unified.clone() {
            self.warmup_graph_capture_unified(rt, &kv);
            // The free figure the launch gate reads counts what capture's
            // pools keep, which only a replay reuses. Every capture held the
            // capture floor free on each device.
            let devices = self.config.effective_device_ordinals().len().max(1);
            self.launch_gate.hold(&*rt, devices, rt.capture_headroom());
        }
    }

    /// Measures the widest context step through the adapter for the launch
    /// gate.
    fn warmup_launch_gate(&mut self, rt: &mut dyn RuntimeBridge, prefill_cap: Option<usize>) {
        if !self.spec_context_forward || self.overlap.is_none() {
            return;
        }
        let Some(kv) = self.unified.clone() else {
            return;
        };
        scope!(Phase::CaptureWarmup);
        let devices = self.config.effective_device_ordinals().len().max(1);
        let width = self.prefill_warmup_width(prefill_cap);
        let max_seq_len = self.config.max_seq_len;
        let peaks =
            LaunchGate::measure_widest(rt, &kv, devices, width, max_seq_len, |rt, batch| {
                self.warm_context_step(rt, batch)
            });
        self.launch_gate.need(peaks);
    }

    fn shutdown(&mut self) {
        if std::env::var_os("MACH_ENGINE_SPEC_STATS").is_some()
            && self.spec_metrics.decode_batches > 0
        {
            info!(
                target: "engine::spec_stats",
                decode_batches = self.spec_metrics.decode_batches,
                attempted_batches = self.spec_metrics.attempted_batches,
                committed_batches = self.spec_metrics.committed_batches,
                fallback_batches = self.spec_metrics.fallback_count(),
                committed_rows = self.spec_metrics.committed_rows,
                accepted_draft_tokens = self.spec_metrics.accepted_draft_tokens,
                mixed_verify_batches = self.spec_metrics.mixed_verify_batches,
                avg_accepted_len = self.spec_metrics.avg_accepted_len(),
                engagement_rate = self.spec_metrics.engagement_rate(),
                "spec decode",
            );
        }
        // Keep `spec_metrics` intact after releasing GPU state so callers can
        // still inspect final counters around shutdown.
        // Mirror the C++ shutdown sequence: graph capture first, then
        // sampler, then input map. Rust would drop the struct fields in
        // the same order at end-of-scope; calling shutdown explicitly
        // releases GPU memory before the owning `Engine` proceeds.
        self.graph_capture = None;
        self.sampler = None;
        self.max_spec_executor = None;
        self.vision_executor = None;
        // Release the registry payload owner only after the initialized model
        // and its compiled handle have been destroyed.
        self.vision_weight_loader = None;
        self.vision_weight_storage = Vec::new();
        // The cache Arc is shared with the scheduler, so dropping this
        // handle would not free the cached embeddings — clear them.
        if let Some(cache) = &self.vision_cache {
            cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
        }
        self.input_map = None;
    }

    fn graph_captured_count(&self) -> usize {
        // A spec boot has no main manager; its graphs are the spec buckets.
        self.graph_capture
            .as_ref()
            .map_or(0, GraphCaptureManager::captured_count)
            + self
                .max_spec_executor
                .as_ref()
                .map_or(0, |spec| spec.spec_captured_count())
    }

    fn captured_verify_costs(&self) -> Vec<engine_core::CapturedVerifyCost> {
        self.captured_verify_costs.clone()
    }

    /// Pre-pays the sampler MEF's one-time device init, ~0.4s that would
    /// otherwise land on the first request. Goes through a real forward because
    /// the compiled sampler does not expose the logits dtype.
    fn warmup_sampler(&mut self, rt: &mut dyn RuntimeBridge) {
        if self.config.sampler_source == SamplerSource::HostArgmax {
            return;
        }
        // A spec-only load has no base sampler to warm: every sampled row
        // comes from the fused spec graph (`facts().sampler` reports its
        // exported capabilities), so the base executable this warmup drives
        // does not exist. Keying on the resolved load (not on `input_map`
        // being None) keeps a genuine initialize bug panicking.
        if !self.config.executable_load().loads_base() {
            info!(
                "sampler warmup skipped: spec-only load samples every row in \
                 the fused spec graph"
            );
            return;
        }
        // Warm every attention replica while keeping the bootstrap batch small.
        let warmup_rows = self.model.data_parallel_degree();
        let Some(kv) = self.unified.clone() else {
            warn!("sampler warmup: no unified KV cache; the first request pays the init");
            return;
        };
        let counts = sampler_warmup_counts(warmup_rows);
        let Some((batch, held)) = crate::unified_warmup::claim_decode(&kv, &counts, 1) else {
            warn!("sampler warmup: no KV to claim; the first request pays the init");
            return;
        };
        kv.apply_step_ops(rt, &batch.kv_steps);
        // Same reason as the capture warmup: this stages inputs and samples
        // without opening `exec.build_inputs` or `exec.sample`, so its samples
        // would outnumber the parents they belong to.
        scope!(Phase::SamplerWarmup);
        let started = Instant::now();
        let input_map = self.input_map.as_mut().expect("initialize ran");
        input_map.update(rt, &batch);
        let mut output = rt.execute_model(batch.batch_id, input_map.map());
        self.sampler
            .as_mut()
            .expect("initialize ran")
            .sample(rt, &mut output, &batch);
        crate::unified_warmup::release(&kv, &held);
        info!(
            secs = started.elapsed().as_secs_f64(),
            "sampler warmup complete"
        );
    }

    fn warmup_token_pads(&mut self, rt: &mut dyn RuntimeBridge) {
        let max_tokens = self.config.max_batch_size;
        if let Some(plain) = self.overlap.as_mut().and_then(|o| o.plain.as_mut()) {
            plain.chain.warmup_token_pads(rt, max_tokens);
        }
        if self.spec_context_steps_async() {
            let k = self.config.spec.k;
            let confidence = self
                .max_spec_executor
                .as_ref()
                .is_some_and(|adapter| adapter.context_confidence_outputs());
            self.spec_context
                .warmup_pads(rt, self.config.max_batch_size, k, confidence);
        }
    }

    fn spec_metrics_snapshot(&self) -> Option<engine_core::SpecMetricsSnapshot> {
        Some(engine_core::SpecMetricsSnapshot {
            decode_batches: self.spec_metrics.decode_batches,
            attempted_batches: self.spec_metrics.attempted_batches,
            committed_batches: self.spec_metrics.committed_batches,
            committed_rows: self.spec_metrics.committed_rows,
            accepted_draft_tokens: self.spec_metrics.accepted_draft_tokens,
            mixed_verify_batches: self.spec_metrics.mixed_verify_batches,
        })
    }

    fn prestage_kv_ops(&mut self, rt: &mut dyn RuntimeBridge, batch: &mut ReadyBatch) {
        let Some(kv) = &self.unified else {
            return;
        };
        if !batch.is_unified_kv() || !kv.has_pending_ops() {
            return;
        }
        kv.apply_step_ops(rt, &batch.kv_steps);
    }

    fn launches_prefill_async(&self, batch: &ReadyBatch) -> bool {
        self.plain_overlap().is_some() && batch.has_prefill()
            || self.context_overlap_eligible(batch)
    }

    fn vision_checkpoint_identity(&self) -> engine_core::CheckpointIdentity {
        self.vision_checkpoint_identity.clone()
    }

    fn target_checkpoint_identity(&self) -> engine_core::CheckpointIdentity {
        self.target_checkpoint_identity.clone()
    }

    fn facts(&self) -> engine_core::ExecutorFacts {
        // A spec boot builds no sampler: every row is served by the fused spec
        // graph. Report what that graph will do, from the capability snapshot
        // the scheduler plans from, so admission cannot disagree with
        // execution.
        let sampler = if self.config.executable_load().loads_base() {
            self.sampler
                .as_ref()
                .map_or_else(engine_core::SamplerCapabilities::none, |s| s.capabilities())
        } else {
            engine_core::SamplerCapabilities {
                sampling_params: self.spec_caps.sampled_rows,
                grammar_masks: self.spec_caps.grammar_rows,
                min_tokens_mask: false,
            }
        };
        engine_core::ExecutorFacts {
            step_overlap: self.step_overlap(),
            // The plain prefill chain takes a prompt's next chunk behind its
            // chunk in flight. The spec adapters' chains are not taught to.
            takes_prompt_continuations: self.plain_overlap().is_some()
                && self.max_spec_executor.is_none(),
            sampler,
            // The sync, prefill-overlap and late-sampling paths score before
            // they sample; a spec boot runs the fused graph, which has no
            // logits to read.
            label_scoring: self.sampler.is_some() && !self.config.spec.enabled,
            vision_cache: self.vision_cache.clone(),
            device_images: self.image_layout.filter(|_| {
                self.vision_executor
                    .as_ref()
                    .is_some_and(|encoder| encoder.launches_on_device())
            }),
            ..engine_core::ExecutorFacts::default()
        }
    }
}

/// The sampler warmup's rows per attention replica: one each. At DP > 1 the
/// input map needs every replica's row bounds, which `claim_decode` sets only
/// when the counts span the replicas.
fn sampler_warmup_counts(dp_degree: usize) -> Vec<usize> {
    vec![1; dp_degree.max(1)]
}

#[cfg(test)]
mod sampler_warmup_dp_tests {
    use super::*;

    /// At DP 8 the warmup claims one row per replica, so its batch carries all
    /// nine row bounds the input map asserts on (it used to put every row on
    /// replica 0 and set none).
    #[test]
    fn sampler_warmup_claims_one_row_per_replica_beyond_dp2() {
        let model =
            engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8")
                .unwrap();
        let dp = model.data_parallel_degree();
        assert_eq!(dp, 8);
        let config = Config {
            ep_enabled: true,
            device_ordinals: (0..8).collect(),
            max_batch_size: 16,
            max_seq_len: 256,
            ..Config::default()
        };
        let (kv, _rt) = crate::kv_leaves::test_models::unified_for(&config, &model, 64 << 30);
        let counts = sampler_warmup_counts(dp);
        let (batch, held) =
            crate::unified_warmup::claim_decode(&kv, &counts, 1).expect("one row per replica fits");
        assert_eq!(batch.batch_size(), dp);
        assert_eq!(
            batch.data_parallel_splits.as_slice(),
            (0..=dp).collect::<Vec<_>>().as_slice(),
            "one row per replica, every replica bounded"
        );
        crate::unified_warmup::release(&kv, &held);
    }
}

/// Largest decode batch the fused-spec warmup considers, unless
/// `MACH_SPEC_CAPTURE_MAX_BATCH` narrows it. Every batch size up to this is a
/// candidate, and [`spec_capture_targets`] decides which candidates the budget
/// buys. Narrowing it concentrates the same budget on a shorter range.
fn spec_capture_max_batch(max_batch_size: usize) -> usize {
    std::env::var("MACH_SPEC_CAPTURE_MAX_BATCH")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(max_batch_size, |v| v.min(max_batch_size))
}

/// The batch sizes the fused-spec warmup considers.
///
/// The budget buys a handful of graphs out of a space spanning every seat
/// count, so this list decides which batch sizes a loaded engine can replay at
/// all. Sweeping `1..=max_batch` spends the budget on the cheapest end and
/// reaches batch 7; the batches a saturated engine decodes at are then
/// uncapturable by construction, whatever the sweep order does.
///
/// With row padding (`padded`), a batch replays a captured graph up to the
/// padding cap above its size, so an off-rung batch costs the padding rows'
/// compute instead of an eager step, and the ladder is
/// [`padded_batch_ladder`]. Padding is the default only for an adapter that
/// replays padded, which no registry adapter does today.
///
/// Without padding -- any other adapter, Gemma MTP's and the block adapter's
/// included, or any model under `MACH_SPEC_CAPTURE_PAD=0` -- the replay key
/// matches the batch size EXACTLY, and the ladder is every batch size up to
/// [`SPEC_CAPTURE_DENSE_BATCHES`], then doubling to the seat count
/// ([`batch_ladder`]). Dense at the bottom because the rungs there are nearly
/// free -- batches 1 to 4 cost ten of a measured forty-six batch-row budget and
/// each is a distinct shape list -- and geometric above it because the first
/// doubling that skips a batch size (4 to 8) costs eighteen rows to fill in and
/// the next costs thirty-six. Measured on Qwen3.8-27B-NVFP4, dropping batch 3
/// alone costs 17% of the replay share at eight concurrent requests, and
/// dropping the batch-8 rung costs 79% at sixteen.
///
/// Without padding and with `fill`, warmup then fills in the batch sizes the
/// ladder skips, as a second tier swept after the ladder's end runs: see
/// [`spec_capture_fill_batches`] and [`join_capture_tiers`].
///
/// `MACH_SPEC_CAPTURE_BATCHES` replaces the ladder with an explicit
/// comma-separated list for an operator who knows the traffic shape, and
/// turns the fill tier off. Entries outside `1..=max_batch` are dropped and
/// duplicates collapse.
///
/// Returns the ladder and the fill tier.
fn spec_capture_batch_targets(
    max_batch: usize,
    padded: bool,
    fill: bool,
) -> (Vec<usize>, Vec<usize>) {
    if let Some(list) = std::env::var("MACH_SPEC_CAPTURE_BATCHES")
        .ok()
        .map(|spec| parse_batch_targets(&spec, max_batch))
        .filter(|list| !list.is_empty())
    {
        return (list, Vec::new());
    }
    if padded {
        return (padded_batch_ladder(max_batch), Vec::new());
    }
    let ladder = batch_ladder(max_batch);
    let fill = if fill {
        spec_capture_fill_batches(max_batch, &ladder)
    } else {
        Vec::new()
    };
    (ladder, fill)
}

/// The batch sizes up to `max_batch` that `ladder` skips.
///
/// An unpadded graph replays only its exact batch size, so every batch off the
/// ladder -- 5 to 7, 9 to 15 and so on -- decodes eager, and a loaded engine's
/// batch size wanders across them as requests start and finish. Measured on
/// Gemma4 31B NVFP4 with MTP on one B200, the ladder replayed 10-44% of spec
/// steps at 5 to 32 concurrent requests, and these fill-ins (47 shapes, about
/// 4.3 GiB) raised it to 100% and output throughput by 3.5-5%. Their end runs
/// are swept after the ladder's, so a tight budget still buys the ladder's
/// large rungs first.
fn spec_capture_fill_batches(max_batch: usize, ladder: &[usize]) -> Vec<usize> {
    (1..=max_batch).filter(|b| !ladder.contains(b)).collect()
}

/// Whether the unpadded warmup fills in the batch sizes its ladder skips. On
/// unless `MACH_SPEC_CAPTURE_FILL=0`, which keeps the ladder alone for
/// comparison.
fn spec_capture_fill_enabled() -> bool {
    std::env::var("MACH_SPEC_CAPTURE_FILL").map_or(true, |v| v.trim() != "0")
}

/// Whether a batch with no exact capture may replay a larger captured graph
/// padded with inert rows. On unless `MACH_SPEC_CAPTURE_PAD=0`, which keeps
/// the exact-match replay for comparison; padded rows are inert by
/// construction either way.
fn spec_capture_pad_enabled() -> bool {
    std::env::var("MACH_SPEC_CAPTURE_PAD").map_or(true, |v| v.trim() != "0")
}

/// Batch sizes below this are all candidates; above it the ladder doubles.
const SPEC_CAPTURE_DENSE_BATCHES: usize = 4;

/// The ladder under row padding: `1, 2, 4, 8, 12, 16, 24, 32, 48, ...` up to
/// and including `max_batch`.
///
/// Below 8 rows doubling is cheap -- a padding row there costs little next to
/// the weight reads -- so batch 3 rides batch 4's graph rather than owning one.
/// Above it the rungs step by 1.5x then 4/3x, so no batch pads by more than half
/// its own rows: every padding row is a full row of verify compute, and at the
/// batch sizes a loaded engine decodes at that compute is no longer free.
fn padded_batch_ladder(max_batch: usize) -> Vec<usize> {
    crate::dp_spec::capture_row_ladder(max_batch)
}

/// `1, 2, 3, 4, 8, 16, ...` up to and including `max_batch`.
fn batch_ladder(max_batch: usize) -> Vec<usize> {
    let mut rungs: Vec<usize> = (1..=SPEC_CAPTURE_DENSE_BATCHES.min(max_batch)).collect();
    let mut rung = SPEC_CAPTURE_DENSE_BATCHES;
    while rung < max_batch {
        rung *= 2;
        rungs.push(rung.min(max_batch));
    }
    rungs.dedup();
    rungs
}

/// The `MACH_SPEC_CAPTURE_BATCHES` grammar: batch sizes separated by commas,
/// out-of-range entries dropped, duplicates collapsed, order preserved.
fn parse_batch_targets(spec: &str, max_batch: usize) -> Vec<usize> {
    let mut seen = HashSet::new();
    spec.split(',')
        .filter_map(|t| t.trim().parse::<usize>().ok())
        .filter(|&b| b >= 1 && b <= max_batch)
        .filter(|&b| seen.insert(b))
        .collect()
}

/// Claim KV for one fused-spec warmup shape of `batch_size` rows and build its
/// batch, or `None`, holding nothing, when the pool refuses a claim.
///
/// Only each non-empty replica's first row is claimed at the shape's length,
/// `tokens.len()`; the rest hold a page each. What the graph bakes is the
/// batch's maximum -- the partition count and `absolute_max_cache_len` both
/// come from it -- so at dp 1 one long row records the same graph as
/// `batch_size` of them, and the short rows keep the pool from being asked
/// for `batch_size` full contexts, which clamped every large batch's reach.
/// At dp > 1 the long rows put every replica's split-K at the reach the
/// shape names, where a row-0-only claim would key the other replicas at a
/// one-page reach no serving step matches.
pub(crate) fn claim_spec_capture_batch(
    kv: &UnifiedKv,
    batch_size: usize,
    cache_length: usize,
) -> Option<(ReadyBatch, crate::unified_warmup::Claim)> {
    use crate::{
        graph_capture_manager::{build_synthetic_batch_nongreedy, fake_request_id},
        unified_warmup::{WarmRow, claim},
    };

    let ids: Vec<engine_core::request::RequestId> = (0..batch_size)
        .map(|i| fake_request_id(batch_size, i))
        .collect();
    // One long row per replica sets the mint's split-K reach without filling the pool.
    let dp = kv.replicas();
    let counts: Vec<usize> = (0..dp)
        .map(|r| batch_size / dp + usize::from(r < batch_size % dp))
        .collect();
    let mut long_row = vec![false; batch_size];
    let mut at = 0;
    for &n in &counts {
        if n > 0 {
            long_row[at] = true;
        }
        at += n;
    }
    let rows: Vec<WarmRow> = counts
        .iter()
        .enumerate()
        .flat_map(|(replica, &n)| std::iter::repeat_n(replica, n))
        .enumerate()
        .map(|(i, replica)| WarmRow {
            replica: u32::try_from(replica).expect("replica fits u32"),
            cache_len: if long_row[i] { cache_length } else { 1 },
            query_len: 1,
            prefill: false,
        })
        .collect();
    let (held, steps) = claim(kv, &ids, &rows)?;
    let mut batch = build_synthetic_batch_nongreedy(batch_size, cache_length);
    for (i, (seq, id)) in batch.sequences.iter_mut().zip(&ids).enumerate() {
        seq.id = *id;
        if !long_row[i] {
            seq.cached_token_count = 1;
        }
    }
    if dp > 1 {
        let mut bounds = SmallVec::with_capacity(dp + 1);
        bounds.push(0);
        for &n in &counts {
            bounds.push(bounds.last().unwrap() + n);
        }
        batch.data_parallel_splits = bounds;
    }
    batch.fill_decoder_position_ids();
    batch.attach_kv_steps(steps, kv.bindings());
    Some((batch, held))
}

/// One shape warmup may capture, priced so the sweep can spend a budget that
/// covers a fraction of the space on the shapes most likely to be asked for.
struct SpecCaptureTarget {
    batch_size: usize,
    /// The shape's per-KV-group partition counts -- the other half of the
    /// replay key.
    per_group_np: SmallVec<[usize; 6]>,
    /// Length the graph is built and its dummy batch claimed at, already
    /// clamped to what the operator asked for and what the KV pool can serve.
    cache_length: usize,
    /// The shortest cache length that keys this graph.
    run_start: usize,
    /// The verify width the graph is built at; part of the replay key.
    width: usize,
    /// Position in its own batch's priority order; 0 is that batch's best.
    rank: usize,
    /// Sweep order, ascending. See [`spec_capture_targets`].
    price: usize,
}

#[derive(Clone, Debug)]
struct AdapterTarget {
    rows: usize,
    cache_length: usize,
    claim: usize,
    width_runs: SmallVec<[(usize, usize); 1]>,
}

/// Every shape warmup could capture, in sweep order.
///
/// Warmup gets a few tens of graphs out of a space with one entry per (batch
/// size, partition shape) pair -- 107 of them at bs64/262144 -- and stops at
/// the free-memory floor, so the order IS the allocation policy. Sweeping
/// 1, 2, 3, ... spends everything below batch 5 and leaves every batch a
/// loaded engine decodes at running eager: measured on Qwen3.8-27B-NVFP4 at
/// 64 seats, warmup reached batch 4 and the replay share fell to ~20% once
/// the client ran 16 requests at a time.
///
/// A shape's cost and its worth set the order.
///
/// A shape's cost is its batch size: a captured graph's workspace grows with
/// its rows, and one batch-64 graph draws 5.9 GB where a batch-1 graph draws
/// under 100 MB. Cheapest-first is not a preference, it is what makes the top
/// of the range reachable at all -- a descending sweep spends the whole budget
/// on its first graph.
///
/// A shape's worth is the span of KV reach it serves, and a batch's shape list
/// has exactly two spans open at an end: `num_partitions = 1`, which every
/// sequence occupies from its first decoded token, and the top run, the only
/// one reaching `max_seq_len`. The runs between them are bounded bands about
/// half an octave wide that a sequence merely transits. Measured on
/// Qwen3.8-27B-NVFP4 under mixed vision and text load, every shape decode
/// asked for was one of its batch's two end runs and never a band, so every
/// batch's pair is bought before any batch's first band.
///
/// Within a tier the price is the batch size plus half a batch size per rank
/// below the best, so a batch's second choice is bought before the first
/// choice of a batch half again as large. Half, not double: the two end runs
/// of one batch carry about the same share of that batch's steps (measured
/// 42/52 at batch 4 and 37/40 at batch 8), so pricing the second a whole
/// batch-doubling away loses a batch's long-context half to buy a larger
/// batch's short-context half. Coverage then thins in both axes at once
/// instead of truncating in one.
///
/// Under row padding (`padded`) a shape's worth is also the batch sizes it
/// newly serves: batch `b` serves every batch between the next smaller rung
/// and itself, padded. So the price divides by that span, and a wide rung high
/// on the ladder is bought ahead of the second shape of a narrow one below it.
/// It matters most at the top: past about 19 rows at 4 KV heads on 148 SMs the
/// split-K fan-out is 1 at every length, so one graph there serves every batch
/// within its padding cap at every context, where a small rung needs a shape
/// per band.
#[cfg(test)]
fn spec_capture_targets(
    config: &Config,
    model: &ModelParams,
    sm_count: usize,
    max_cache_len: usize,
    pool_pages: usize,
    batch_targets: &[usize],
    padded: bool,
) -> Vec<SpecCaptureTarget> {
    spec_capture_targets_split(
        config,
        model,
        sm_count,
        max_cache_len,
        pool_pages,
        batch_targets,
        padded,
        &|_, _, _| SmallVec::new(),
    )
}

/// [`spec_capture_targets`] with each reachable run cut where
/// `split(batch_size, cache_length, width)` changes: the adapter's key
/// carries those fields, so each part needs its own graph, built at its
/// own top. Each allowed width at the batch size is its own target set.
#[allow(clippy::too_many_arguments)]
fn spec_capture_targets_split(
    config: &Config,
    model: &ModelParams,
    sm_count: usize,
    max_cache_len: usize,
    pool_pages: usize,
    batch_targets: &[usize],
    padded: bool,
    split: &dyn Fn(usize, usize, usize) -> SmallVec<[usize; 3]>,
) -> Vec<SpecCaptureTarget> {
    let dp = model.data_parallel_degree().max(1);
    let mut sorted_targets = batch_targets.to_vec();
    sorted_targets.sort_unstable();
    let span_of = |batch_size: usize| -> usize {
        if !padded {
            return 1;
        }
        let below = sorted_targets
            .iter()
            .rev()
            .find(|&&b| b < batch_size)
            .copied()
            .unwrap_or(0);
        batch_size - below
    };
    let mut targets = Vec::new();
    for &batch_size in batch_targets {
        // Warmup claims one row at the shape's length and every other row at
        // a single page (see `warmup_spec_graph_capture`), so the pool has to
        // hold that one long row, not `batch_size` of them.
        let pool_cache_len =
            pool_pages.saturating_sub(batch_size.saturating_sub(1)) * model.page_size;
        let span = span_of(batch_size);
        for &width in
            &warmup_verify_widths(config, crate::dp_spec::capture_replica_rows(batch_size, dp))
        {
            let mut shapes: Vec<(engine_kv::PartitionShape, usize)> =
                engine_kv::CaptureGeometry::from_registry(config, model)
                    .reachable_partition_shapes(sm_count, batch_size)
                    .into_iter()
                    .flat_map(|shape| {
                        let cache_length = shape
                            .max_cache_length
                            .min(max_cache_len)
                            .min(pool_cache_len)
                            .max(1);
                        // Shortening past the run's own start would build a
                        // DIFFERENT partition shape under a key this one does not
                        // own, so a pool that cannot reach the run drops it.
                        if cache_length < shape.cache_length {
                            warn!(
                                batch_size,
                                np = ?shape.per_group_np,
                                run_start = shape.cache_length,
                                pool_cache_len,
                                "spec graph capture: the KV pool cannot hold this shape's \
                                 shortest dummy batch; decode will run it eager"
                            );
                            return Vec::new();
                        }
                        let mut parts = vec![(shape.clone(), cache_length)];
                        let mut fields = split(batch_size, shape.cache_length, width);
                        if fields.is_empty() {
                            return parts;
                        }
                        for len in shape.cache_length + 1..=cache_length {
                            let next = split(batch_size, len, width);
                            if next != fields {
                                let (part, built) = parts.last_mut().expect("one part per run");
                                *built = len - 1;
                                part.max_cache_length = len - 1;
                                let mut part = part.clone();
                                part.cache_length = len;
                                part.max_cache_length = shape.max_cache_length;
                                parts.push((part, cache_length));
                                fields = next;
                            }
                        }
                        parts
                    })
                    .collect();
            // The open-ended runs first, then the bands widest ratio first: the
            // reach distribution is multiplicative, so a band's span is a ratio.
            let mut ends: Vec<_> = Vec::with_capacity(2);
            if !shapes.is_empty() {
                ends.push(shapes.remove(0));
            }
            if !shapes.is_empty() {
                ends.push(shapes.pop().expect("non-empty"));
            }
            // Scaled, because the bands' ratios all live between 1 and 2 and
            // integer division would flatten them to the same key.
            shapes.sort_by_key(|(shape, built)| {
                std::cmp::Reverse((built * RUN_RATIO_SCALE) / shape.cache_length.max(1))
            });
            let shapes: Vec<_> = ends.into_iter().chain(shapes).collect();
            targets.extend(
                shapes
                    .into_iter()
                    .enumerate()
                    .map(|(rank, (shape, built))| SpecCaptureTarget {
                        batch_size,
                        per_group_np: shape.per_group_np,
                        cache_length: built,
                        run_start: shape.cache_length,
                        width,
                        rank,
                        price: batch_size * (rank + RANK_PRICE_OFFSET) * SPAN_PRICE_SCALE / span,
                    }),
            );
        }
    }
    // K first at each batch, so a stop keeps K among the graphs it captured.
    targets.sort_by_key(|t| {
        (
            t.rank >= END_RUNS_PER_BATCH,
            t.price,
            t.batch_size,
            std::cmp::Reverse(t.width),
            t.rank,
        )
    });
    targets
}

/// The ladder's targets and the fill tier's as one sweep: every end run, the
/// ladder's then the fill's, before any bounded band.
///
/// Appending the fill tier whole would put the ladder's bands ahead of the
/// fill's end runs, and the sweep stops at the first band once the floor has
/// turned any end run away -- so a ladder end run priced out would leave the
/// fill tier unswept.
fn join_capture_tiers(
    mut ladder: Vec<SpecCaptureTarget>,
    fill: Vec<SpecCaptureTarget>,
) -> Vec<SpecCaptureTarget> {
    ladder.extend(fill);
    // Stable, so each tier keeps its price order within each group. K first
    // within a group, so the floor stop keeps K among the graphs captured.
    ladder.sort_by_key(|t| (t.rank >= END_RUNS_PER_BATCH, std::cmp::Reverse(t.width)));
    ladder
}

/// Makes a rank step cost HALF a batch size rather than a whole one:
/// `batch_size * (rank + 2)` is `batch_size * (1 + rank / 2)` doubled, which
/// keeps the price in integers. See [`spec_capture_targets`].
const RANK_PRICE_OFFSET: usize = 2;

/// Fixed-point scale for the padded price's division by a rung's span, which
/// would otherwise round distinct prices together.
const SPAN_PRICE_SCALE: usize = 1024;

/// Shapes per batch that are open at an end of the reach axis, and so are
/// swept before any batch's bounded bands. See [`spec_capture_targets`].
const END_RUNS_PER_BATCH: usize = 2;

/// Fixed-point scale for a run's reach ratio. The bands between a batch's two
/// open-ended runs span 1.5x to 1.9x, which integer division alone rounds to
/// one key.
const RUN_RATIO_SCALE: usize = 1024;

/// Failed captures in a row that end the sweep. One says the graph pool is
/// out of room for THAT shape, and the price order can hand a cheaper one
/// next; a run of them says the pool is out of room.
const SPEC_CAPTURE_MAX_CONSECUTIVE_FAILURES: usize = 3;

/// `"b1:6 b2:6 b3:5"` -- what warmup covered, batch by batch, for the
/// completion log. A bare `captured=N` cannot show which batch sizes a loaded
/// engine will find eager.
fn format_capture_coverage(per_batch: &BTreeMap<usize, usize>) -> String {
    let mut out = String::new();
    for (batch_size, shapes) in per_batch {
        if !out.is_empty() {
            out.push(' ');
        }
        let _ = write!(out, "b{batch_size}:{shapes}");
    }
    out
}

/// Cache-length ceiling for the fused-spec warmup's builds and synthetic KV
/// claims, from `MACH_SPEC_CAPTURE_MAX_CACHE_LEN` (0/unset = uncapped); the
/// replay reach gate sends past-the-bound batches to the eager path. See
/// docs/speculative-decoding.md.
fn spec_capture_max_cache_len(max_seq_len: usize) -> usize {
    std::env::var("MACH_SPEC_CAPTURE_MAX_CACHE_LEN")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .map_or(max_seq_len, |v| v.min(max_seq_len))
}

/// The images of the vision warmup step, whose window is `window_len` prompt
/// positions from `window_start` and holds at most `capacity` embedding rows:
/// as many copies of `image` as fit, their placeholder runs laid end to end
/// from the window's start. An item longer than that is admitted as a served
/// one is, spanning chunks: one copy whose first rows fill the end of the
/// window, which the step encodes whole as the chunk that first reaches it
/// does. `None` for an empty image or window.
#[must_use]
pub fn vision_warmup_images(
    image: &engine_core::RequestImage,
    capacity: usize,
    window_start: usize,
    window_len: usize,
) -> Option<Vec<engine_core::RequestImage>> {
    let rows = image.num_tokens as usize;
    let capacity = capacity.min(window_len);
    if rows == 0 || capacity == 0 {
        return None;
    }
    let at = |first: usize| engine_core::RequestImage {
        image_token_indices: (first..first + rows)
            .map(|p| i32::try_from(p).expect("prompt positions fit in i32"))
            .collect(),
        ..image.clone()
    };
    if rows > capacity {
        return Some(vec![at(window_start + window_len - capacity)]);
    }
    Some(
        (0..capacity / rows)
            .map(|i| at(window_start + i * rows))
            .collect(),
    )
}

#[cfg(test)]
mod vision_warmup_image_tests {
    use super::*;

    fn image(rows: u32) -> engine_core::RequestImage {
        engine_core::RequestImage {
            content_key: 0,
            image_token_indices: smallvec::SmallVec::new(),
            num_tokens: rows,
            source: engine_core::EmbeddingSource::HostBytes(std::sync::Arc::from(Vec::new())),
            grid: engine_core::request::MediaGrid::Unknown,
            positions: None,
        }
    }

    /// The step holds as many copies as fit the capacity, their runs end to
    /// end from the row's first query position; an item past the capacity is
    /// one copy reaching into the window's end.
    #[test]
    fn the_vision_step_fills_the_capacity_from_the_window_start() {
        let images = vision_warmup_images(&image(280), 8192, 1000, 8192).unwrap();
        assert_eq!(images.len(), 29);
        assert_eq!(images[0].image_token_indices.first(), Some(&1000));
        assert_eq!(
            images[28].image_token_indices.last(),
            Some(&(1000 + 29 * 280 - 1))
        );
        assert!(images.iter().all(|i| i.image_token_indices.len() == 280));
        // A clip longer than the chunk: one copy, its first rows ending the
        // window, so the step carries exactly the capacity and encodes the
        // whole clip.
        let clip = vision_warmup_images(&image(24_576), 8192, 0, 1024).unwrap();
        assert_eq!(clip.len(), 1);
        assert_eq!(clip[0].active_rows(0, 1024), 0..1024);
        let clip = vision_warmup_images(&image(24_576), 512, 0, 1024).unwrap();
        assert_eq!(clip[0].active_rows(0, 1024), 0..512);
        assert!(vision_warmup_images(&image(0), 8192, 0, 8192).is_none());
    }
}

/// Keeps host weight buffers alive until after the encoder model drops.
pub struct LoadedVisionEncoder {
    encoder: Box<dyn crate::vision_executor::VisionEncoder>,
    loader: WeightLoader,
    storage: Vec<Vec<u8>>,
    /// What the load captured of the vision MEF's weight-registry
    /// contract — the encoder identity — or `Unrecorded` when the
    /// export ships no sidecar. The dKV store hash folds it, so any
    /// revised encoder export rekeys the share instead of reattaching
    /// image pages the old embeddings computed: a graph-only fix or new
    /// weight values at an unchanged registry, a pure recompile included.
    checkpoint_identity: engine_core::CheckpointIdentity,
}

impl LoadedVisionEncoder {
    /// Borrows the encoder while its host weight owners remain alive.
    pub fn encoder_mut(&mut self) -> &mut dyn crate::vision_executor::VisionEncoder {
        self.encoder.as_mut()
    }
}

/// Loads the same vision tower and host-origin weights used by the executor:
/// bound from `plan`, a pipeline artifact's plan of its vision graph, when
/// there is one, else from the model family's encoder for a bare vision MEF.
/// The model's registry renames and adaptation name the weights.
pub fn load_vision_encoder(
    rt: &mut dyn RuntimeBridge,
    config: &Config,
    model_params: &ModelParams,
    plan: Option<&Arc<VisionPlan>>,
) -> LoadedVisionEncoder {
    load_vision_encoder_named(rt, config, VisionSource::Registry { model_params, plan })
}

/// [`load_vision_encoder`] for a pipeline artifact's vision graph, `plan`,
/// whose weight entry, `naming`, names the checkpoint's weights as the graph
/// declares them, as `engine-executor` binds them: as stored. The artifact
/// states everything the graph needs, so no registry entry is read.
pub fn load_artifact_vision_encoder(
    rt: &mut dyn RuntimeBridge,
    config: &Config,
    plan: &Arc<VisionPlan>,
    naming: &WeightTransform,
) -> LoadedVisionEncoder {
    load_vision_encoder_named(rt, config, VisionSource::Artifact { plan, naming })
}

/// What a vision MEF is bound by: its weights' names, and its plan when its
/// graph names its inputs.
#[derive(Clone, Copy)]
enum VisionSource<'a> {
    /// The model's registry entry, with its renames, adaptation and family
    /// encoder.
    Registry {
        model_params: &'a ModelParams,
        plan: Option<&'a Arc<VisionPlan>>,
    },
    /// A pipeline artifact's planned vision graph and its weight entry.
    Artifact {
        plan: &'a Arc<VisionPlan>,
        naming: &'a WeightTransform,
    },
}

fn load_vision_encoder_named(
    rt: &mut dyn RuntimeBridge,
    config: &Config,
    source: VisionSource<'_>,
) -> LoadedVisionEncoder {
    let plan = match source {
        VisionSource::Registry { plan, .. } => plan,
        VisionSource::Artifact { plan, .. } => Some(plan),
    };
    // M3's preprocessing hardcodes the tower geometry, so a checkpoint
    // stating another one is refused before anything loads.
    if let VisionSource::Registry { model_params, .. } = source
        && model_params.vision_family == VisionFamily::MiniMaxM3
        && let Err(err) = engine_core::minimax_m3_vision_config::check_minimax_m3_vision_checkpoint(
            &config.weights_path,
        )
    {
        error!(%err, "refusing the MiniMax-M3 vision checkpoint");
        engine_core::exit_now(1);
    }
    info!(
        vision_mef_path = %config.vision_mef_path,
        planned = plan.is_some(),
        "loading vision encoder MEF",
    );
    let compiled = rt.load_mef(&config.vision_mef_path);
    if let Some(plan) = plan {
        let declared = |side| rt.submodel_tensors(&compiled, None, side);
        let (Some(inputs), Some(outputs)) =
            (declared(TensorSide::Inputs), declared(TensorSide::Outputs))
        else {
            error!(
                "the runtime cannot read the vision graph's signature, so the artifact's \
                 vision tree cannot be checked against it"
            );
            engine_core::exit_now(1);
        };
        if let Err(e) = plan.check_signature(&inputs, &outputs) {
            error!("the artifact's vision tree does not match its compiled graph: {e}");
            engine_core::exit_now(1);
        }
    }
    let (loader, adaptation) = match source {
        VisionSource::Artifact { naming, .. } => (
            artifact_vision_weights(config, naming),
            &WeightAdaptation::Standard,
        ),
        VisionSource::Registry { model_params, .. } => (
            load_vision_weights(config, model_params),
            &model_params.weight_adaptation,
        ),
    };
    let binding = crate::vision_weights::bind_vision_weights(
        &loader,
        adaptation,
        &config.vision_mef_path,
        std::path::Path::new(&config.weights_path),
        // The dKV gate: only a boot whose tier attaches pays the shard
        // hash; `mach-encoder` and every other endpoint-less boot keep
        // main's exact behavior.
        config.attached_dkv_endpoint().is_ok(),
    )
    .unwrap_or_else(|err| {
        error!(%err, vision_mef_path = %config.vision_mef_path, "refusing the vision weights");
        engine_core::exit_now(1);
    });
    if let Some(checked) = binding.checked {
        info!(
            checked,
            "vision weights match the vision MEF's weight registry by name, dtype and shape",
        );
    } else {
        info!(
            sidecar = %engine_safetensors::weight_contract_path(&config.vision_mef_path).display(),
            "vision MEF declares no weight-registry contract, so vision weight names, \
             dtypes and shapes are unchecked",
        );
    }
    let weight_name_refs: Vec<&str> = binding.names.iter().map(String::as_str).collect();
    let encoder = match source {
        VisionSource::Artifact { plan, .. }
        | VisionSource::Registry {
            plan: Some(plan), ..
        } => {
            // An artifact role's MEF holds only its graph.
            // SAFETY: `loader` and `binding.owned` own the host pointers; the
            // returned owner retains both until after the encoder model drops.
            let model =
                unsafe { rt.init_mef_with_weights(&compiled, &weight_name_refs, &binding.ptrs) };
            Box::new(crate::vision_executor::PlannedVisionEncoder::new(
                rt,
                compiled,
                model,
                Arc::clone(plan),
            )) as Box<dyn crate::vision_executor::VisionEncoder>
        }
        // SAFETY: as above, `loader` and `binding.owned` own the host
        // pointers and outlive the encoder.
        VisionSource::Registry {
            model_params,
            plan: None,
        } => unsafe {
            family_vision_encoder(
                rt,
                config,
                model_params,
                compiled,
                &weight_name_refs,
                &binding.ptrs,
            )
        },
    };
    info!(
        weights = binding.names.len(),
        "vision encoder: MAX MEF ready"
    );
    LoadedVisionEncoder {
        encoder,
        loader,
        storage: binding.owned,
        checkpoint_identity: binding.checkpoint_identity,
    }
}

/// The model family's encoder over a bare vision MEF, whose inputs it binds
/// by its own slot layout.
///
/// # Safety
/// Each of `weight_data` must point at its weight's bytes, and they must stay
/// valid until the returned encoder's model drops, as for
/// [`RuntimeBridge::init_mef_with_weights_named`].
unsafe fn family_vision_encoder(
    rt: &mut dyn RuntimeBridge,
    config: &Config,
    model_params: &ModelParams,
    compiled: engine_core::CompiledModelHandle,
    weight_names: &[&str],
    weight_data: &[*const u8],
) -> Box<dyn crate::vision_executor::VisionEncoder> {
    let family = model_params.vision_family;
    let submodel = match family {
        VisionFamily::Gemma4 => crate::vision_executor::GEMMA4_VISION_SUBMODEL_NAME,
        VisionFamily::Qwen3_5 => crate::vision_executor::QWEN3_5_VISION_SUBMODEL_NAME,
        VisionFamily::MiniMaxM3 => crate::vision_executor::MINIMAX_M3_VISION_SUBMODEL_NAME,
    };
    // Select by name because a MEF can bundle extra graphs.
    // SAFETY: the caller keeps the host pointers alive past the encoder model.
    let model =
        unsafe { rt.init_mef_with_weights_named(&compiled, submodel, weight_names, weight_data) };
    match family {
        VisionFamily::Gemma4 => {
            Box::new(crate::vision_executor::Gemma4Encoder::new(compiled, model))
        }
        VisionFamily::Qwen3_5 => Box::new(crate::vision_executor::Qwen3_5Encoder::new(
            rt, compiled, model,
        )),
        VisionFamily::MiniMaxM3 => Box::new(
            crate::vision_executor::MiniMaxM3Encoder::new(
                rt,
                compiled,
                model,
                model_params.hidden_size,
            )
            .unwrap_or_else(|err| {
                error!(
                    %err,
                    vision_mef_path = %config.vision_mef_path,
                    "refusing the vision MEF",
                );
                engine_core::exit_now(1);
            }),
        ),
    }
}

impl Executor {
    /// Runs one eager decode step of `counts` rows per replica at `cache_len`,
    /// or returns false when the KV claim fails.
    fn eager_decode_step(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
        counts: &[usize],
        cache_len: usize,
    ) -> bool {
        let Some((batch, held)) = crate::unified_warmup::claim_decode(kv, counts, cache_len) else {
            return false;
        };
        kv.apply_step_ops(rt, &batch.kv_steps);
        let started = Instant::now();
        let input_map = self.input_map.as_mut().expect("initialize ran");
        input_map.update(rt, &batch);
        drop(rt.execute_model(batch.batch_id, input_map.map()));
        crate::unified_warmup::release(kv, &held);
        info!(
            rows = counts.iter().sum::<usize>(),
            cache_len,
            secs = started.elapsed().as_secs_f64(),
            "decode warmup complete"
        );
        true
    }

    /// Load the vision encoder MEF, bind its weights, and build the family's
    /// encoder. A no-op without `--vision-mef-path`. The MEF is a device-0
    /// submodel even in a multi-device runtime -- the inject path fans its
    /// output out to every rank -- and `Config::validate_for_model` already
    /// rejected multi-device boots for models without a verified TP ABI. The
    /// vision-tower weights come host-origin from the same checkpoint as the
    /// language weights, selected by the model's weight adaptation and
    /// checked against the vision MEF's weight-registry sidecar when it has
    /// one; the verified contract's identity digest — the registry plus the
    /// MEF binding — is retained so the dKV identity folds what this load
    /// checked rather than re-reading the MEF.
    /// When the path is empty the text path is byte-identical to before
    /// vision support.
    fn load_vision(&mut self, rt: &mut dyn RuntimeBridge) {
        if self.config.vision_mef_path.is_empty() {
            return;
        }
        let loaded = load_vision_encoder(rt, &self.config, &self.model, None);
        self.vision_executor = Some(loaded.encoder);
        self.vision_weight_loader = Some(loaded.loader);
        self.vision_weight_storage = loaded.storage;
        self.vision_checkpoint_identity = loaded.checkpoint_identity;
    }

    /// Drop the resident pages of the checkpoint mmaps the models borrow, once
    /// every model is initialized. The mappings stay, so the host pointers the
    /// registries hold stay valid; the device weights were copied out at
    /// initialization, and the host-side scalar scales a step reads fault back
    /// in, a few pages. The vision loader stays resident: its registry reads the
    /// checkpoint at execute time.
    fn release_checkpoint_pages(&self, rt: &dyn RuntimeBridge) {
        let base_bytes = rt.release_weight_pages();
        let spec_bytes = self
            .max_spec_executor
            .as_ref()
            .map_or(0, |adapter| adapter.release_weight_pages());
        info!(
            base_bytes,
            spec_bytes, "checkpoint pages released from the host (mappings kept)",
        );
    }

    /// The model's input-slot map. After [`initialize`](engine_core::Executor::initialize)
    /// this is the device-major-expanded layout the executor wired; used by tests
    /// to assert the transform's exact output.
    #[must_use]
    pub fn input_slots(&self) -> &engine_core::InputSlotMap {
        &self.model.input_slots
    }

    fn timing_reserve(&self) -> usize {
        self.config.spec.k + self.config.speculation(&self.model).draft_reach()
    }

    /// Times a minted graph on distinct pages to match served attention reads.
    fn time_captured_step(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
        capture: &ReadyBatch,
        width: usize,
        cache_length: usize,
    ) -> Option<f64> {
        let rows = capture.widest_replica_row_count();
        if !engine_core::replay_needed(
            self.config.spec.adaptive_widths.is_some(),
            self.config.adaptive_width_floor(),
            &self.captured_verify_costs,
            width,
            rows,
            cache_length,
        ) {
            return None;
        }
        let k = self.config.spec.k;
        // An export that cannot sample rows refuses sampled rows and serves
        // none, so its replay is timed on greedy rows.
        let greedy = !self.config.spec_mef_capabilities().samples_rows();
        let per_row_verify = self.config.per_row_verify_in_effect();
        if kv.is_stand_in() {
            return None;
        }
        let drafts = if per_row_verify { k } else { width };
        let reserve = self.timing_reserve() - drafts;
        let counts: Vec<_> = capture
            .kv_steps
            .iter()
            .map(|step| step.rows_total())
            .collect();
        let adapter = self.max_spec_executor.as_deref_mut()?;
        let (mut batch, held) = crate::unified_warmup::claim_verify_rows(
            kv,
            &counts,
            cache_length,
            drafts,
            reserve,
            None,
        )?;
        batch.spec_plan = SpecStepPlan::Verify { k: width };
        kv.apply_step_ops(rt, &batch.kv_steps);
        for (seq, captured) in batch.sequences.iter_mut().zip(&capture.sequences) {
            seq.sampling = captured.sampling.clone();
            if greedy {
                seq.sampling.temperature = 0.0;
            }
        }
        if per_row_verify {
            let scores = crate::spec_runtime::zeroed_scores(batch.batch_size(), k);
            batch
                .set_spec_per_row_verify(scores.draft_scores, k, scores.score_coeffs)
                .expect("one score per synthetic proposal");
        }
        let inputs = crate::spec_runtime::spec_step_inputs(&batch, width, k)
            .expect("a claimed verify batch carries its drafts");
        let timed = Self::replay_captured_step(adapter, rt, &inputs, &batch);
        crate::unified_warmup::release(kv, &held);
        let median = timed?;
        debug!(
            width,
            rows,
            cache_length,
            cost_us = median * 1e6,
            replays = engine_core::COST_REPLAYS,
            "adaptive verify cost entry"
        );
        Some(median)
    }

    /// Excludes the first replay so one-time setup does not enter the median.
    fn replay_captured_step(
        adapter: &mut dyn crate::spec_runtime::RuntimeSpecStepExecutor,
        rt: &mut dyn RuntimeBridge,
        inputs: &engine_spec_step::SpecStepInputs,
        batch: &ReadyBatch,
    ) -> Option<f64> {
        engine_core::replay_median(|| {
            engine_core::time_by_events(rt, |rt| {
                adapter
                    .replay_boot_probe(inputs, batch, rt)
                    .ok()
                    .map(|_| ())
            })
        })
    }

    /// Capture the fused spec graph at as many of the decode shapes a replay
    /// can ask for as the budget buys, cheapest-and-widest first
    /// ([`spec_capture_targets`]).
    ///
    /// Both axes are part of the replay key, and the fused graph pads neither,
    /// so a shape that is not captured runs eager. Capturing one cache length
    /// per shape is enough because the key only carries `num_partitions`, but it
    /// has to be the shape's LARGEST cache length: the graph bakes
    /// `absolute_max_cache_len` into its dispatch metadata, and a replay whose
    /// real KV reach exceeds the baked bound would attend over a short window.
    /// `MACH_SPEC_CAPTURE_MAX_CACHE_LEN` can cap that build length and the KV
    /// pool caps it again; the replay reach gate then routes past-the-bound
    /// batches to the eager path.
    ///
    /// Coverage is logged batch by batch against `max_batch`, because the
    /// budget runs out long before the shape space does and a bare count
    /// cannot show the gap.
    /// Capture the adapter's own boot targets in order
    /// ([`RuntimeSpecStepExecutor::boot_capture_plan`]), stopping where no
    /// free memory is left above the eager room or as the [`FailureRule`]
    /// says. Each target is a batch admitted through the unified pool and
    /// released after its capture.
    fn warmup_adapter_capture_targets(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
        targets: &[AdapterTarget],
        room_bytes: &dyn Fn(&dyn RuntimeBridge) -> usize,
    ) {
        let started = Instant::now();
        let room_at_start = room_bytes(rt);
        let mut captured = 0_usize;
        // Engagements that found the shape already captured: covered, but
        // nothing was spent on them.
        let mut shape_hits = 0_usize;
        let mut skipped_kv = 0_usize;
        let mut failed = FailureRule::new(
            sweeps_several_widths(
                &self.config,
                targets.iter().map(|target| target.rows),
                kv.replicas(),
            ),
            SPEC_CAPTURE_MAX_CONSECUTIVE_FAILURES,
        );
        let mut skipped_failed_size = 0_usize;
        let mut stopped_for_memory = false;
        let mut spent_bytes = 0_usize;
        let mut spent_rows = 0_usize;
        let mut skipped_floor = 0_usize;
        // Costs at different cache lengths are not comparable, so every
        // width at a row count times at a length all their captured runs cover.
        let mut shared_by_rows = HashMap::<usize, usize>::new();
        // Per (width, rows): the length the plan asks for and the length a
        // capture covers; a short width is left untimed, as it runs eager.
        let mut planned_to = HashMap::<(usize, usize), usize>::new();
        let mut covered_to = HashMap::<(usize, usize), usize>::new();
        // The targets behind each widest-replica row count, skipped ones
        // included: the cost table keeps one entry per count.
        let mut targets_of_rows = HashMap::<usize, Vec<usize>>::new();
        for target in targets {
            let owners = targets_of_rows
                .entry(target.rows.div_ceil(kv.replicas()))
                .or_default();
            if !owners.contains(&target.rows) {
                owners.push(target.rows);
            }
            for &(width, _) in &target.width_runs {
                let longest = planned_to.entry((width, target.rows)).or_default();
                *longest = (*longest).max(target.cache_length);
            }
        }
        if self.config.spec.adaptive_widths.is_some() {
            let mut runs_by_rows = HashMap::<usize, Vec<engine_core::WidthRun>>::new();
            for target in targets {
                for &(width, run_start) in &target.width_runs {
                    runs_by_rows
                        .entry(target.rows)
                        .or_default()
                        .push(engine_core::WidthRun {
                            width,
                            run_start,
                            bound: target.cache_length,
                        });
                }
            }
            for (rows, runs) in runs_by_rows {
                let shared = engine_core::shared_cost_length(
                    true,
                    self.config.adaptive_cost_context_length(),
                    self.config.max_seq_len,
                    kv.cache().plan().max_seq_len as usize,
                    self.timing_reserve(),
                    runs,
                );
                if let Some(cost_length) = shared.length {
                    shared_by_rows.insert(rows, cost_length);
                } else {
                    // Disjoint runs share no covered length; report the miss.
                    warn!(
                        rows,
                        uncovered = ?shared.uncovered,
                        "spec graph capture: no cache length at or below the cost length cap is covered by every width's captured run; each width at these rows is timed at its own length"
                    );
                }
            }
        }
        let buckets = self
            .max_spec_executor
            .as_ref()
            .and_then(|adapter| adapter.boot_capture_sampling())
            .map_or_else(
                || vec![None],
                |buckets| buckets.into_iter().map(Some).collect(),
            );
        for bucket in buckets {
            let captured_at_start = captured;
            let hits_at_start = shape_hits;
            let mut sampling_key = bucket.map(|(k, p)| (k, p.to_bits()));
            for target in targets {
                let batch_size = target.rows;
                let cache_length = target.cache_length;
                let room = room_bytes(rt);
                if room == 0 {
                    info!(
                        batch_size,
                        captured, "spec graph capture: stopping at the eager room's floor"
                    );
                    stopped_for_memory = true;
                    break;
                }
                if let Some(per_row) = spent_bytes.checked_div(spent_rows)
                    && room < batch_size.saturating_mul(per_row)
                {
                    skipped_floor += 1;
                    continue;
                }
                let claimed = claim_spec_capture_batch(kv, batch_size, target.claim)
                    .inspect(|(batch, _)| kv.apply_step_ops(rt, &batch.kv_steps));
                let Some((mut batch, held)) = claimed else {
                    skipped_kv += 1;
                    continue;
                };
                if let Some(bucket) = bucket {
                    crate::dp_spec::set_warm_sampling(&mut batch, bucket);
                }
                sampling_key = Some(crate::dp_spec::capture_sampling(
                    &crate::GemmaMtpSpecStepExecutor::sampling_params_from_batch(&batch),
                ));
                let rows = batch.widest_replica_row_count();
                let mut widths_to_time = self
                    .config
                    .spec
                    .adaptive_widths
                    .is_some()
                    .then(SmallVec::<[(usize, usize); 4]>::new);
                for (i, &(width, run_start)) in target.width_runs.iter().enumerate() {
                    let size = SizeClass {
                        rows: batch_size,
                        bound: cache_length,
                        width,
                    };
                    if failed.skips(size) {
                        skipped_failed_size += 1;
                        continue;
                    }
                    // The first width keeps the target-level checks above, so
                    // a single-width boot takes the base path exactly.
                    if i > 0 {
                        let room = room_bytes(rt);
                        if room == 0 {
                            info!(
                                batch_size,
                                captured, "spec graph capture: stopping at the eager room's floor"
                            );
                            stopped_for_memory = true;
                            break;
                        }
                        if let Some(per_row) = spent_bytes.checked_div(spent_rows)
                            && room < batch_size.saturating_mul(per_row)
                        {
                            skipped_floor += 1;
                            continue;
                        }
                    }
                    let room_before_capture = room_bytes(rt);
                    let captured_before = self
                        .max_spec_executor
                        .as_ref()
                        .map_or(0, |spec| spec.spec_captured_count());
                    let outcome = self
                        .max_spec_executor
                        .as_mut()
                        .expect("the spec adapter owns capture")
                        .warmup_spec_capture(rt, &batch, width);
                    let drawn = room_before_capture.saturating_sub(room_bytes(rt));
                    // A shape the adapter already holds engages without allocating,
                    // so it counts as coverage, not as a capture.
                    let minted = self
                        .max_spec_executor
                        .as_ref()
                        .is_some_and(|spec| spec.spec_captured_count() > captured_before);
                    if minted {
                        captured += 1;
                        // Exclude the first capture's one-time adapter allocations;
                        // hits and failures must not dilute the cost of a captured row.
                        if captured > 1 {
                            spent_rows += batch_size;
                            spent_bytes += drawn;
                        }
                        let covered = covered_to.entry((width, batch_size)).or_default();
                        *covered = (*covered).max(cache_length);
                        if let Some(widths) = &mut widths_to_time {
                            widths.push((width, run_start));
                        } else {
                            engine_core::record_captured_width(
                                &mut self.captured_verify_costs,
                                width,
                                rows,
                                cache_length,
                                None,
                            );
                        }
                        failed.record(CaptureOutcome::Captured, size);
                    } else if outcome.engaged() {
                        shape_hits += 1;
                        let covered = covered_to.entry((width, batch_size)).or_default();
                        *covered = (*covered).max(cache_length);
                        // A hit is the right graph to price too: the
                        // covering capture restages its budget per width.
                        if let Some(widths) = &mut widths_to_time {
                            widths.push((width, run_start));
                        }
                        failed.record(CaptureOutcome::Hit, size);
                    } else {
                        let stopped = failed.record(outcome.capture_outcome(), size);
                        warn!(
                            batch_size,
                            cache_length,
                            captured,
                            ?outcome,
                            consecutive_failures = failed.consecutive_failures(),
                            "spec graph capture shape did not engage"
                        );
                        if stopped {
                            break;
                        }
                    }
                }
                crate::unified_warmup::release(kv, &held);
                // Timing needs the seats held by the mint at the largest batch.
                if let Some(widths) = widths_to_time {
                    for (width, run_start) in widths {
                        let cost_length =
                            shared_by_rows.get(&batch_size).copied().unwrap_or_else(|| {
                                engine_core::cost_length(
                                    self.config.spec.adaptive_widths.is_some(),
                                    self.config.adaptive_cost_context_length(),
                                    self.config.max_seq_len,
                                    kv.cache().plan().max_seq_len as usize,
                                    self.timing_reserve(),
                                    cache_length,
                                )
                            });
                        let step_time_s = (cost_length >= run_start)
                            .then(|| self.time_captured_step(rt, kv, &batch, width, cost_length))
                            .flatten();
                        engine_core::record_captured_width(
                            &mut self.captured_verify_costs,
                            width,
                            rows,
                            cost_length,
                            step_time_s,
                        );
                    }
                }
                if stopped_for_memory || failed.stopped() {
                    break;
                }
            }
            info!(
                max_k = sampling_key.map(|key| key.0),
                min_top_p = sampling_key.map(|key| f32::from_bits(key.1)),
                captured = captured - captured_at_start,
                shape_hits = shape_hits - hits_at_start,
                "spec graph capture sampling bucket warmup complete"
            );
            if stopped_for_memory || failed.stopped() {
                break;
            }
        }
        let mut short = Vec::new();
        for cost in &mut self.captured_verify_costs {
            let alone = [cost.rows];
            let owners = targets_of_rows
                .get(&cost.rows)
                .map_or(&alone[..], Vec::as_slice);
            let short_at = owners.iter().map(|&rows| (cost.width, rows)).find(|key| {
                covered_to.get(key).copied().unwrap_or(0)
                    < planned_to.get(key).copied().unwrap_or(0)
            });
            if cost.step_time_s.is_some()
                && let Some(key) = short_at
            {
                cost.step_time_s = None;
                short.push(key);
            }
        }
        if !short.is_empty() {
            warn!(
                ?short,
                "spec graph capture: these (width, rows) captures stop short of the cache length the plan asked for, so their steps past it would run eager; left untimed"
            );
        }
        let room = room_bytes(rt);
        info!(
            captured,
            shape_hits,
            targets = targets.len(),
            skipped_kv,
            skipped_floor,
            skipped_failed_size,
            stopped_for_memory,
            drawn_mb = room_at_start.saturating_sub(room) / (1024 * 1024),
            room_mb = room / (1024 * 1024),
            warmup_secs = started.elapsed().as_secs_f64(),
            "spec graph capture warmup complete (adapter targets)"
        );

        // This path returns before the base path's arm runs.
        self.report_captured_costs(kv);
        self.arm_live_cost_feed(rt);
    }

    /// The cost table in the artifact route's boot-log format, so a MEF
    /// boot's log carries its cost curve too, with the warnings that say
    /// where it is not comparable.
    fn report_captured_costs(&self, kv: &UnifiedKv) {
        if self.config.spec.adaptive_widths.is_none() || self.captured_verify_costs.is_empty() {
            return;
        }
        engine_core::log_captured_verify_costs(&self.captured_verify_costs);
        engine_core::warn_short_cost_lengths(
            &self.captured_verify_costs,
            self.config.adaptive_cost_context_length(),
            self.config.max_seq_len,
            kv.cache().plan().max_seq_len as usize,
            self.timing_reserve(),
        );
        engine_core::warn_mixed_cost_lengths(&self.captured_verify_costs);
    }

    fn warmup_spec_eager_decode(&mut self, rt: &mut dyn RuntimeBridge, kv: &UnifiedKv) -> bool {
        let Some(adapter) = self.max_spec_executor.as_ref() else {
            info!("decode warmup skipped: no spec adapter");
            return false;
        };
        let rows = spec_capture_max_batch(self.config.max_batch_size)
            .min(adapter.max_capture_batch(kv.cache().sm_count()));
        let k = self.config.spec.k;
        // The query and both draft blocks must fit, as in boot capture targets.
        let cache_len = spec_capture_max_cache_len(self.config.max_seq_len)
            .min(self.config.max_seq_len.saturating_sub(1 + 2 * k));
        let dp = kv.replicas();
        let counts: Vec<_> = (0..dp)
            .map(|r| rows / dp + usize::from(r < rows % dp))
            .collect();
        let Some((mut batch, held)) = crate::unified_warmup::claim_decode(kv, &counts, cache_len)
        else {
            warn!(rows, cache_len, "decode warmup skipped: KV claim failed");
            return false;
        };
        // Top-k controls sampling workspace; top-p filtering uses that bucket.
        if let Some(bucket) = adapter.boot_capture_sampling().and_then(|buckets| {
            buckets
                .into_iter()
                .max_by_key(|&(k, p)| (if k < 0 { i64::MAX } else { k }, p > 0.0 && p < 1.0))
        }) {
            crate::dp_spec::set_warm_sampling(&mut batch, bucket);
        }
        kv.apply_step_ops(rt, &batch.kv_steps);
        // Eager includes probability workspace and sampling bitmask zeroed in captured maps.
        // GPU capture still peaked slightly higher, so keep the measured eager share.
        let ran = self
            .max_spec_executor
            .as_mut()
            .expect("adapter checked")
            .warmup_eager_decode(rt, &batch, k);
        crate::unified_warmup::release(kv, &held);
        if ran {
            info!(
                rows,
                ?counts,
                cache_len,
                k,
                "spec eager decode warmup complete"
            );
        } else {
            info!("decode warmup skipped: spec adapter did not run eager warmup");
        }
        ran
    }

    // TODO(DISTINF-814): This engine ladder still plans Qwen MTP, Gemma MTP
    // and the block adapter at one replica (priced bands, floor projection,
    // end-run cutoff). It moves into the capture manager with the eager spec
    // measurement, after which their boot-target hooks can go.
    fn warmup_spec_graph_capture(&mut self, rt: &mut dyn RuntimeBridge, kv: &UnifiedKv) {
        let sm_count = kv.cache().sm_count();
        // The graph is bounded by `max_batch_size`, the most rows a step holds,
        // and by the largest batch the adapter can capture at all.
        let max_batch = spec_capture_max_batch(self.config.max_batch_size).min(
            self.max_spec_executor
                .as_ref()
                .map_or(usize::MAX, |spec| spec.max_capture_batch(sm_count)),
        );
        let max_cache_len = spec_capture_max_cache_len(self.config.max_seq_len);

        // The pool as built, since device sizing may have replaced the ask.
        let (total_pages, bytes_per_page, kv_bytes) = kv.pool_capacity();
        info!(
            total_num_pages = total_pages,
            bytes_per_page,
            kv_total_mb = kv_bytes / (1024 * 1024),
            max_batch,
            max_cache_len,
            "spec-capture: KV sizing at warmup",
        );
        if self.config.spec.adaptive_widths.is_some() {
            info!(
                cost_context_length = self.config.adaptive_cost_context_length(),
                "adaptive verify cost replays run every row at this cache length, \
                 bounded by the capture length and available context"
            );
        }

        let warmup_start = Instant::now();
        // The bridge holds the eager room the KV sizing kept free across every
        // capture; an adapter that captures on demand evicts down to the
        // bridge's floor as it stands then.
        let floor = rt.capture_headroom().to_vec();
        let n_devices = self.config.effective_device_ordinals().len().max(1);
        // Free memory above the floor on the tightest device. VMM counts the
        // graph pool's blocks as free, so this only prices targets; the claim
        // is what keeps capture out of the floor.
        let room_bytes = |rt: &dyn RuntimeBridge| -> usize {
            (0..n_devices)
                .map(|d| {
                    rt.free_gpu_memory_bytes_on(d)
                        .saturating_sub(floor.get(d).copied().unwrap_or(0))
                })
                .min()
                .unwrap_or(0)
        };
        if let Some(targets) = self.max_spec_executor.as_deref().and_then(|adapter| {
            scheduled_boot_targets(
                adapter,
                &self.config,
                kv.replicas(),
                max_batch,
                sm_count,
                max_cache_len,
            )
        }) {
            self.warmup_adapter_capture_targets(rt, kv, &targets, &room_bytes);
            return;
        }
        let mut captured = 0_usize;
        // Engagements that found the shape already captured: covered, but
        // nothing was spent on them.
        let mut shape_hits = 0_usize;
        let mut skipped_kv = 0_usize;
        let mut skipped_floor = 0_usize;
        let mut stopped_for_memory = false;
        // Padded rows are inert by construction (zero lookup rows, little id
        // 0), so padding needs no scratch claim or slot, only an adapter that
        // replays padded. Any other adapter replays exact batch sizes alone,
        // and the padded ladder would leave its off-rung batches eager.
        let padded = spec_capture_pad_enabled()
            && self
                .max_spec_executor
                .as_ref()
                .is_some_and(|spec| spec.supports_capture_padding());
        let fill = spec_capture_fill_enabled();
        let (batch_targets, fill_targets) = spec_capture_batch_targets(max_batch, padded, fill);
        let split = |batch_size: usize, cache_length: usize, width: usize| {
            self.max_spec_executor
                .as_ref()
                .map(|spec| spec.capture_split_at(batch_size, cache_length, width, sm_count))
                .unwrap_or_default()
        };
        let targets = join_capture_tiers(
            spec_capture_targets_split(
                &self.config,
                &self.model,
                sm_count,
                max_cache_len,
                total_pages,
                &batch_targets,
                padded,
                &split,
            ),
            spec_capture_targets_split(
                &self.config,
                &self.model,
                sm_count,
                max_cache_len,
                total_pages,
                &fill_targets,
                false,
                &split,
            ),
        );
        let mut per_batch: BTreeMap<usize, usize> = BTreeMap::new();
        let mut failed = FailureRule::new(
            sweeps_several_widths(
                &self.config,
                targets.iter().map(|target| target.batch_size),
                self.model.data_parallel_degree().max(1),
            ),
            SPEC_CAPTURE_MAX_CONSECUTIVE_FAILURES,
        );
        let mut skipped_failed_size = 0_usize;
        // Running cost of a captured row, to price the NEXT target before
        // buying it. The floor check alone only notices a breach after the
        // fact, and it overshoots by the size of whatever it just captured --
        // which the ladder makes large, since its rungs double.
        //
        // The FIRST capture is excluded: it also pays for the signal buffers,
        // completion flag and shadow state pools the adapter allocates once,
        // and charging those to one row prices every later target off the
        // board.
        let mut spent_bytes = 0_usize;
        let mut spent_rows = 0_usize;
        let mut end_run_skipped = false;
        for target in &targets {
            let (batch_size, cache_length) = (target.batch_size, target.cache_length);
            let room = room_bytes(rt);
            if let Some(per_row) = spent_bytes.checked_div(spent_rows) {
                let projected = batch_size * per_row;
                if room < projected {
                    // A cheaper target may still fit, and on a doubling ladder
                    // the next one often is.
                    debug!(
                        batch_size,
                        projected_mb = projected / (1024 * 1024),
                        room_mb = room / (1024 * 1024),
                        "spec graph capture: skipping a shape that would breach the floor"
                    );
                    skipped_floor += 1;
                    end_run_skipped |= target.rank < END_RUNS_PER_BATCH;
                    continue;
                }
            }
            let size = SizeClass {
                rows: batch_size,
                bound: cache_length,
                width: target.width,
            };
            if failed.skips(size) {
                skipped_failed_size += 1;
                continue;
            }
            // A bounded band is worth less than any end run, so once the
            // budget has turned one of those away there is nothing left worth
            // spending it on -- buying cheap bands instead would fill the pool
            // with shapes the measured demand never asks for.
            if end_run_skipped && target.rank >= END_RUNS_PER_BATCH {
                break;
            }
            if room == 0 {
                info!(
                    batch_size,
                    captured,
                    price = target.price,
                    next_np = ?target.per_group_np,
                    "spec graph capture: stopping at the eager room's floor"
                );
                stopped_for_memory = true;
                break;
            }

            // The row's forward reads one token past its cache, so a shape at
            // the context bound claims one token short of it.
            let claim_length = cache_length.min(self.config.max_seq_len.saturating_sub(1));
            let claimed = claim_spec_capture_batch(kv, batch_size, claim_length)
                .inspect(|(batch, _)| kv.apply_step_ops(rt, &batch.kv_steps));
            let Some((batch, held)) = claimed else {
                skipped_kv += 1;
                continue;
            };

            let room_before_capture = room_bytes(rt);
            let captured_before = self
                .max_spec_executor
                .as_ref()
                .map_or(0, |spec| spec.spec_captured_count());
            let outcome = self
                .max_spec_executor
                .as_mut()
                .expect("the spec adapter owns capture")
                .warmup_spec_capture(rt, &batch, target.width);
            let drawn = room_before_capture.saturating_sub(room_bytes(rt));

            let minted = self
                .max_spec_executor
                .as_ref()
                .is_some_and(|spec| spec.spec_captured_count() > captured_before);
            crate::unified_warmup::release(kv, &held);
            // Below its run's start the replay would key another shape's graph.
            let cost_length = engine_core::cost_length(
                self.config.spec.adaptive_widths.is_some(),
                self.config.adaptive_cost_context_length(),
                self.config.max_seq_len,
                kv.cache().plan().max_seq_len as usize,
                self.timing_reserve(),
                claim_length,
            );
            let step_time_s = (minted && cost_length >= target.run_start)
                .then(|| self.time_captured_step(rt, kv, &batch, target.width, cost_length))
                .flatten();

            // A shape the adapter already holds engages without allocating,
            // so it covers its batch but must not be priced: charging it
            // `batch_size` rows of near-zero bytes would dilute the per-row
            // projection until the floor stops binding.
            if minted {
                captured += 1;
                if captured > 1 {
                    spent_rows += batch_size;
                    spent_bytes += drawn;
                }

                engine_core::record_captured_width(
                    &mut self.captured_verify_costs,
                    target.width,
                    batch.widest_replica_row_count(),
                    cost_length,
                    step_time_s,
                );
                failed.record(CaptureOutcome::Captured, size);
                *per_batch.entry(batch_size).or_default() += 1;
            } else if outcome.engaged() {
                shape_hits += 1;
                failed.record(CaptureOutcome::Hit, size);
                *per_batch.entry(batch_size).or_default() += 1;
            } else {
                // Graph-pool pressure: price is not monotone in batch size, so
                // a later target may still fit and the failure rule decides.
                let stopped = failed.record(outcome.capture_outcome(), size);
                warn!(
                    batch_size,
                    cache_length,
                    captured,
                    ?outcome,
                    consecutive_failures = failed.consecutive_failures(),
                    "spec graph capture shape did not engage"
                );
                if stopped {
                    break;
                }
            }
        }

        let padding = captured > 0 && padded;
        if padding && let Some(spec) = self.max_spec_executor.as_mut() {
            spec.enable_capture_padding();
        }

        info!(
            captured,
            shape_hits,
            max_batch,
            padding,
            covered_batches = per_batch.len(),
            candidate_shapes = targets.len(),
            coverage = %format_capture_coverage(&per_batch),
            skipped_kv,
            skipped_floor,
            skipped_failed_size,
            stopped_for_memory,
            room_mb = room_bytes(rt) / (1024 * 1024),
            warmup_secs = warmup_start.elapsed().as_secs_f64(),
            "spec graph capture warmup complete"
        );
        self.report_captured_costs(kv);
        self.arm_live_cost_feed(rt);
    }

    /// The first adapter whose predicate holds; the order settles overlaps.
    fn selected_spec_adapter(&self) -> Option<SpecAdapter> {
        if self.loads_minimax_m3_dspark() {
            Some(SpecAdapter::MiniMaxM3Dspark)
        } else if self.loads_block_spec() {
            Some(SpecAdapter::Block)
        } else if self.config.loads_gemma_mtp(&self.model) {
            Some(SpecAdapter::GemmaMtp)
        } else {
            None
        }
    }

    /// The spec adapter to load, refused before its artifact loads when mixed
    /// verify is in effect and its graph refuses prompt rows.
    fn spec_adapter_to_load(&self) -> Result<Option<SpecAdapter>, String> {
        let Some(adapter) = self.selected_spec_adapter() else {
            return Ok(None);
        };
        self.check_mixed_verify_adapter(adapter)?;
        Ok(Some(adapter))
    }

    fn check_mixed_verify_adapter(&self, adapter: SpecAdapter) -> Result<(), String> {
        if !self.config.mixed_verify_in_effect(&self.model) {
            return Ok(());
        }
        match adapter.prompt_rows(&self.model) {
            crate::spec_runtime::PromptRows::Taken => {
                info!(
                    ?adapter,
                    algorithm = %self.config.spec.algorithm,
                    "mixed verify in effect: the spec adapter takes prompt rows in a verify step"
                );
                Ok(())
            }
            crate::spec_runtime::PromptRows::Refused(reason) => Err(format!(
                "--enable-spec-decode-mixed-batches: the {adapter:?} spec adapter refuses \
                 prompt rows in a verify step: {reason}"
            )),
        }
    }

    /// Loads the overlap helpers. A named overlap whose helpers do not load,
    /// or are other graphs, ends the process; a defaulted one steps aside.
    fn arm_overlap(&mut self, rt: &mut dyn RuntimeBridge) {
        match OverlapGpuState::new(&self.config, rt) {
            Ok(state) => {
                self.overlap = state;
                if self.overlap.is_some() {
                    info!("overlap scheduling: GPU state ready (helper MEFs loaded)");
                }
                // No "enabled but not loaded" branch: OverlapGpuState::new
                // hard-errors when overlap is enabled without the realize
                // helper MEF, so a returned state is always operational.
            }
            Err(msg) if self.config.overlap_defaulted => self.step_aside_from_overlap(&msg),
            Err(msg) => {
                // Hard incompatibility: abort the process so the operator
                // knows immediately rather than silently re-serializing.
                error!("overlap scheduling init error: {msg}");
                engine_core::exit_now(1);
            }
        }
    }

    /// Keeps the loaded spec feeds only if they are this boot's geometry. A
    /// named overlap with another geometry's feed ends the process; a
    /// defaulted one steps aside.
    fn arm_spec_feeds(&mut self, n_devices: usize) {
        let checked = self.check_spec_feeds(n_devices);
        self.settle_spec_feeds(checked);
    }

    fn settle_spec_feeds(&mut self, checked: Result<(), String>) {
        match checked {
            Ok(()) => {}
            Err(msg) if self.config.overlap_defaulted => self.step_aside_from_overlap(&msg),
            Err(msg) => {
                error!("overlap scheduling init error: {msg}");
                engine_core::exit_now(1);
            }
        }
    }

    /// Drops a defaulted overlap whose helpers do not load or are not this
    /// boot's, so the engine runs every step synchronously, as it did before
    /// overlap was on by default.
    fn step_aside_from_overlap(&mut self, why: &str) {
        warn!(
            why,
            "overlap scheduling is on by default but this boot cannot use its helpers; every \
             step runs synchronously"
        );
        self.overlap = None;
        self.config.overlap_enabled = false;
        self.config.overlap_defaulted = false;
    }

    /// Whether a MAX-backed spec path is missing an artifact it needs.
    ///
    /// `--spec-model-path` is a precondition only for a draft that lives in a
    /// SEPARATE checkpoint. A self-draft model's MTP adapter loads `mtp.*`
    /// out of the target weights, so demanding the flag would make it fall
    /// back to eager unless the operator passed a path naming nothing; the
    /// exemption is MTP's alone — a `DFlash2` drafter is always its own
    /// checkpoint (mirrors `validate_spec_compatibility`).
    fn spec_artifact_paths_missing(&self) -> bool {
        self.config.spec.spec_mef_path.is_empty()
            || (self.config.spec.spec_model_path.is_empty()
                && self.config.needs_spec_model_path(&self.model))
    }

    /// Loads the Gemma MTP adapter. A failure is fatal: its fused graph
    /// serves every forward, so no base executable stands behind it.
    fn load_gemma_mtp_spec(&mut self, rt: &mut dyn RuntimeBridge) {
        if let Err(err) = self.initialize_gemma_mtp_spec(rt) {
            error!(%err, "Gemma MTP spec initialization failed");
            engine_core::exit_now(1);
        }
    }

    fn initialize_gemma_mtp_spec(&mut self, rt: &mut dyn RuntimeBridge) -> Result<(), String> {
        if self.spec_artifact_paths_missing() {
            return Err("the spec MEF or the draft weights path is missing".to_owned());
        }
        crate::gemma_mtp_spec_step_executor::validate_gemma_mtp_adapter_config(
            self.model.kv_cache_configs.len(),
            self.config.spec.k,
        )?;
        // Hash and load THROUGH a link taken before verifying, so an atomic
        // rename cannot swap the bytes; no hash, nothing to pin.
        let (_staged, load_path) = stage_spec_mef(
            &self.config.spec.spec_mef_path,
            self.spec_mef_caps.mef_sha256.is_some(),
        );
        // Running these bytes under capabilities resolved from other bytes is
        // silently wrong sampling.
        self.spec_mef_caps
            .verify_binding_at(&load_path)
            .map_err(|err| {
                format!("fused spec MEF does not match its resolved capability record: {err}")
            })?;
        self.pair_confidence_outputs()?;
        // PoC bootstrap: Rust assembles the fused MTP weight registry
        // directly. Production should move this model-specific bootstrap
        // behind a MAX-owned spec API.
        info!(
            spec_mef_path = %self.config.spec.spec_mef_path,
            draft_weights_path = %self.config.spec.spec_model_path,
            "loading fused speculative MEF",
        );
        let compiled = rt.load_mef(&load_path);
        // Validate the compiled MEF's declared inputs against the adapter's
        // hard-coded slot layout + SPEC_SIGNAL_BYTES (eng-8dj.9) before any
        // expensive work (safetensors weight loading + GPU init).
        crate::gemma_mtp_spec_step_executor::validate_graph_inputs(
            rt,
            &compiled,
            self.config.effective_device_ordinals().len(),
            false,
            engine_core::mixed_step_split::MixedStepSplitInputs::for_kv_leaves(
                self.spec_mef_caps.mixed_step_split,
            ),
        )?;
        let target_loader = load_target_spec_weights(&self.config, &self.model);
        let draft_loader = load_draft_spec_weights(&self.config);
        let mut weight_names = Vec::new();
        let mut weight_data = Vec::new();
        collect_weight_pointers(&target_loader, &mut weight_names, &mut weight_data);
        collect_weight_pointers(&draft_loader, &mut weight_names, &mut weight_data);
        validate_spec_registry(&weight_names, &weight_data)
            .unwrap_or_else(|msg| panic!("fused-spec weight registry invalid: {msg}"));
        let weight_name_refs: Vec<&str> = weight_names.iter().map(String::as_str).collect();
        // SAFETY: `weight_data` points into `target_loader` and `draft_loader`,
        // which move into the adapter below and outlive the spec model.
        let model = unsafe {
            rt.init_mef_with_weights_named(
                &compiled,
                crate::gemma_mtp_spec_step_executor::GEMMA_MTP_SPEC_MODEL_NAME,
                &weight_name_refs,
                &weight_data,
            )
        };
        let mut adapter = crate::GemmaMtpSpecStepExecutor::new_unavailable();
        // Before `set_handles`, which reads the layout.
        adapter.set_kv_mixed_step_split(self.spec_mef_caps.mixed_step_split);
        crate::spec_runtime::RuntimeSpecStepExecutor::set_handles(
            &mut adapter,
            compiled,
            model,
            self.model.vocab_size,
            self.model.sampleable_vocab(),
            self.model.hidden_size,
            self.config.effective_device_ordinals().len(),
        );
        adapter.retain_weight_storage(vec![target_loader, draft_loader]);
        adapter.capture_for_fed_steps(self.config.overlap_enabled);
        self.max_spec_executor = Some(Box::new(adapter));
        info!(
            weights = weight_names.len(),
            "spec-step executor: MAX fused MEF ready",
        );
        self.capture_spec_contract_identity();
        Ok(())
    }

    /// Captures what the spec MEF's weight contract keys for the adapters
    /// that check their registries outside it (Gemma MTP — DISTINF-815). An ungated boot never reads the
    /// sidecar: these adapters did not read it before DISTINF-815, so
    /// main's exact behavior — no MEF hash — is the contract, and no
    /// fold reads the term without the tier anyway. On a gated boot the
    /// contract is optional — a sidecar-less export captures nothing and
    /// the target term folds the unrecorded marker — but one that exists
    /// must describe the staged snapshot, its recorded checkpoint shard
    /// digests verify against the bytes the adapter loaded, and an
    /// unusable sidecar or a disagreement refuses the TIER (the same
    /// binding and gate GLM MTP asserts and the `DSpark` adapters
    /// share), never the boot.
    fn capture_spec_contract_identity(&mut self) {
        if self.config.attached_dkv_endpoint().is_err() {
            self.target_checkpoint_identity = engine_core::CheckpointIdentity::Unrecorded;
            return;
        }
        self.target_checkpoint_identity =
            match engine_safetensors::read_weight_contract(&self.config.spec.spec_mef_path) {
                Ok(None) => engine_core::CheckpointIdentity::Unrecorded,
                Ok(Some(contract)) => crate::runtime_bridge::bound_spec_identity(
                    &self.config.spec.spec_mef_path,
                    &contract,
                    &self.config,
                ),
                Err(err) => {
                    warn!(
                        %err,
                        "the spec MEF's weight contract is not usable; keying no target \
                         identity — the dKV tier skips this boot"
                    );
                    engine_core::CheckpointIdentity::Refused(err)
                }
            };
    }

    /// Check and wire the generic block adapter (`SpecBackend::Block`) for
    /// the target's [`block::BlockSpecModel`]. A failure is fatal: the fused
    /// graph alone writes the drafter's context, so no other executable could
    /// serve in its place.
    ///
    /// The fused graph binds the adapted target checkpoint under `target.`
    /// and the drafter's tensors, all host-origin.
    fn initialize_block_spec(&mut self, rt: &mut dyn RuntimeBridge) {
        use crate::block_spec_step_executor as block;

        let graph = match self.check_block_spec_preconditions() {
            Ok(graph) => graph,
            Err(err) => self.reject_block_spec(&err),
        };
        let spec_mef_path = self.config.spec.spec_mef_path.clone();
        let n_devices = self.config.effective_device_ordinals().len().max(1);
        let mut shape =
            block::BlockGraphShape::of(graph, n_devices, self.config.ep_enabled, &self.model)
                .with_kv_mixed_step_split(
                    engine_core::mixed_step_split::MixedStepSplitInputs::for_kv_leaves(
                        self.spec_mef_caps.mixed_step_split,
                    ),
                );
        let Some(manifest) = engine_core::config::read_input_spec_manifest(&spec_mef_path) else {
            self.reject_block_spec("the spec MEF has no readable input-spec sidecar");
        };
        // The layout checks run before the width binds, because the bind reads
        // the sidecar's rows at the slots this shape puts them at: an export
        // built at another TP degree, or one whose EP tail the two sides
        // disagree on, would have the bind read some other input's row and
        // report its width as a dispatch record's. Neither check moves a slot,
        // an arity or a `width()`, and the bind moves none of them either, so
        // the order only decides which refusal an operator reads.
        if let Err(err) = block::check_block_spec_inputs(&manifest, &shape) {
            self.reject_block_spec(&err.to_string());
        }
        if let Err(err) = block::check_block_spec_kv_axes(&manifest, &shape, &self.model) {
            self.reject_block_spec(&err.to_string());
        }
        // A spec-only boot loads no base MEF, so the width each record is
        // staged at comes from this MEF's own sidecar.
        if let Err(err) = block::bind_block_spec_dispatch_schemas(&manifest, &mut shape) {
            self.reject_block_spec(&err);
        }
        let ep_counter_bytes = block::block_spec_ep_counter_bytes(&manifest, &shape)
            .unwrap_or_else(|err| self.reject_block_spec(&err));
        let (_staged, load_path) =
            stage_spec_mef(&spec_mef_path, self.spec_mef_caps.mef_sha256.is_some());
        if let Err(err) = self.spec_mef_caps.verify_binding_at(&load_path) {
            error!(
                %err,
                spec_mef_path,
                "fused spec MEF does not match its resolved capability record"
            );
            engine_core::exit_now(1);
        }
        if let Err(err) = self.pair_confidence_outputs() {
            self.reject_block_spec(&err);
        }
        info!(
            spec_mef_path,
            graph = graph.graph_name,
            "loading fused speculative MEF (block drafter)"
        );
        let compiled = rt.load_mef(&load_path);
        let (probe_slot, signals) = block::block_spec_probe_slot(&shape);
        let declared = rt.named_submodel_input_info(&compiled, graph.graph_name, probe_slot);
        let Some((num_inputs, signal_bytes)) = declared.filter(|&(n, bytes)| {
            Some(n as u64) == manifest["num_inputs"].as_u64() && (!signals || bytes > 0)
        }) else {
            self.reject_block_spec(&format!(
                "the compiled spec MEF's {:?} submodel does not declare its sidecar's \
                 inputs with a sized signal buffer: {declared:?}",
                graph.graph_name,
            ));
        };

        let target = crate::runtime_bridge::load_target_checkpoint(&self.config, &self.model)
            .unwrap_or_else(|err| self.reject_block_spec(&err));
        let draft_loader = (graph.load_draft)(&self.config);
        let (weight_names, weight_data, owned, target_checkpoint_identity) = {
            let adapted = target.adapt(&self.model.weight_adaptation);
            let (names, data, mut owned, identity) =
                match (graph.spec_weights)(&spec_mef_path, &adapted, &draft_loader, &self.config) {
                    Ok(registry) => registry,
                    Err(err) => self.reject_block_spec(&err),
                };
            owned.extend(crate::runtime_bridge::owned_bytes(adapted));
            (names, data, owned, identity)
        };
        self.target_checkpoint_identity = target_checkpoint_identity;
        validate_spec_registry(&weight_names, &weight_data)
            .unwrap_or_else(|msg| panic!("fused-spec weight registry invalid: {msg}"));
        let weight_name_refs: Vec<&str> = weight_names.iter().map(String::as_str).collect();
        let free_before: Vec<usize> = (0..n_devices)
            .map(|d| rt.free_gpu_memory_bytes_on(d))
            .collect();
        // SAFETY: the pointers point into `target`'s and `draft_loader`'s
        // mmaps and into `owned`, which move into the adapter below and
        // outlive the model.
        let model = unsafe {
            rt.init_mef_with_weights_named(
                &compiled,
                graph.graph_name,
                &weight_name_refs,
                &weight_data,
            )
        };
        for (d, before) in free_before.iter().enumerate() {
            let after = rt.free_gpu_memory_bytes_on(d);
            info!(
                device = d,
                spec_mef_bytes = before.saturating_sub(after),
                free_after_bytes = after,
                "block spec MEF resident",
            );
        }

        let mut adapter = block::BlockSpecStepExecutor::new_unavailable();
        crate::spec_runtime::RuntimeSpecStepExecutor::set_handles(
            &mut adapter,
            compiled,
            model,
            self.model.vocab_size,
            self.model.sampleable_vocab(),
            self.model.hidden_size,
            n_devices,
        );
        let block_width = engine_core::model_registry::spec_draft_block_size(
            &self.model.name,
            self.config.spec.algorithm,
        )
        .expect("checked by check_block_spec_preconditions");
        // The drafter's KV heads over the TP degree, not the device count: at
        // DP8/TP1 a replica's one device holds all of them, where dividing
        // by the devices would leave it one.
        let drafter_kv_heads = shape
            .kv_heads
            .last()
            .copied()
            .expect("the drafter's group is appended under spec");
        adapter.configure(
            block_width,
            drafter_kv_heads,
            i64::try_from(signal_bytes).expect("signal buffer size fits i64"),
            shape,
            self.config.max_batch_size,
            ep_counter_bytes,
        );
        adapter.pin_captured_inputs(self.config.overlap_enabled);
        adapter.capture_for_fed_steps(self.config.overlap_enabled);
        adapter.set_proposal_width(self.config.spec.k);
        adapter.retain_weight_storage(vec![target, draft_loader], owned);
        self.max_spec_executor = Some(Box::new(adapter));
        info!(
            weights = weight_names.len(),
            num_inputs,
            graph = graph.graph_name,
            "spec-step executor: MAX fused MEF ready (block drafter)",
        );
    }

    fn check_block_spec_preconditions(
        &self,
    ) -> Result<&'static crate::block_spec_step_executor::BlockSpecModel, String> {
        if self.spec_artifact_paths_missing() {
            return Err("the spec MEF or the drafter's weights path is missing".to_owned());
        }
        let model = crate::block_spec_step_executor::BlockSpecModel::for_model(&self.model)
            .ok_or_else(|| format!("{} exports no fused block spec graph", self.model.name))?;
        crate::block_spec_step_executor::validate_block_spec_adapter_config(
            model,
            self.model.kv_cache_configs.len(),
            self.config.spec.k,
            engine_core::model_registry::spec_draft_block_size(
                &self.model.name,
                self.config.spec.algorithm,
            ),
            engine_core::model_registry::spec_draft_samples_from_anchor(
                &self.model.name,
                self.config.spec.algorithm,
            ),
            self.model.state_pool.is_some(),
        )?;
        // A DP block export declares its replica split, and only the EP
        // layout ships one, so DP needs EP at a degree that divides the
        // devices — the MiniMax-M3.1 `DSpark` adapter's rule.
        let dp = self.model.data_parallel_degree().max(1);
        if dp > 1 {
            let n_devices = self.config.effective_device_ordinals().len().max(1);
            if !self.config.ep_enabled || !n_devices.is_multiple_of(dp) {
                let ep = if self.config.ep_enabled {
                    "with EP"
                } else {
                    "without EP"
                };
                return Err(format!(
                    "the {} block graph serves data-parallel attention only under EP, at \
                     a degree dividing the devices: DP{dp} at {n_devices} device(s), \
                     {ep}",
                    self.model.name,
                ));
            }
        }
        Ok(model)
    }

    /// The block adapter's init reads nothing the KV pool or the state pools
    /// set up, so it runs before the pool is sized.
    fn loads_block_spec(&self) -> bool {
        self.config.spec.enabled
            && self.config.spec_capabilities(&self.model).backend()
                == engine_core::model_registry::SpecBackend::Block
    }

    fn loads_minimax_m3_dspark(&self) -> bool {
        self.config.spec_capabilities(&self.model).backend()
            == engine_core::model_registry::SpecBackend::MiniMaxM3Dspark
    }

    /// Whether prefill warmup runs through the fused speculative graph: the
    /// M3.1 `DSpark` adapter warms its context forward, while other spec-only
    /// loads skip the warmup.
    fn spec_graph_owns_text_forward(&self) -> bool {
        self.loads_minimax_m3_dspark()
    }

    /// Whether this load has a prefill forward to warm on `kv`. A spec-only
    /// load has no base prefill: every context step runs in the fused spec
    /// graph. On a stand-in cache every adapter warms it there, so the memory
    /// ledger measures the widest context step. On a sized pool only the M3
    /// MTP and M3.1 `DSpark` adapters warm it; the others back their
    /// workspaces on their first context step. Keying on the resolved load
    /// (not on `input_map` being None) keeps a genuine initialize bug
    /// panicking.
    fn warms_prefill(&self, kv: &UnifiedKv) -> bool {
        if self.config.executable_load().loads_base() || kv.is_stand_in() {
            return true;
        }
        self.spec_graph_owns_text_forward()
    }

    /// The widest prefill forward a served step can run. The scheduler's
    /// per-forward bound (the policy's chunk budget when chunked prefill is
    /// on) decides it; `ring_prefill_width` is only a windowed-ring cap, and
    /// for a non-windowed model it does not bound the forward at all. The
    /// global budget splits evenly across DP replicas, and a step fills every
    /// replica's share at once, so this is the width of each replica's part.
    fn prefill_warmup_width(&self, prefill_cap: Option<usize>) -> usize {
        let dp = self.model.data_parallel_degree().max(1);
        prefill_warmup_requested(prefill_cap.map(|cap| cap / dp), self.config.max_seq_len)
    }

    /// Loads the M3.1 `DSpark` adapter once. A failure is fatal: the
    /// registry admitted the pair, and serving without it would drop the
    /// drafter's context the spec MEF expects every target forward to write.
    fn load_minimax_m3_dspark(&mut self, rt: &mut dyn RuntimeBridge) {
        if let Err(err) = self.initialize_minimax_m3_dspark_spec(rt) {
            error!(%err, "MiniMax-M3.1 DSpark initialization failed");
            engine_core::exit_now(1);
        }
    }

    /// Wires `MiniMaxM3DsparkSpecStepExecutor`: the export's sidecar checked
    /// against the contract, and the spec MEF bound to the adapted target
    /// checkpoint under `target.` and the drafter's adapted weights under
    /// `draft.`, all host-origin.
    fn initialize_minimax_m3_dspark_spec(
        &mut self,
        rt: &mut dyn RuntimeBridge,
    ) -> Result<(), String> {
        use engine_core::minimax_m3_dspark_contract::SUBMODEL;

        use crate::{
            RuntimeSpecStepExecutor,
            minimax_m3_dspark_spec_step_executor::{DsparkExport, MiniMaxM3DsparkSpecStepExecutor},
        };

        if self.spec_artifact_paths_missing() {
            return Err(
                "MiniMax-M3.1 DSpark needs the spec MEF and the drafter's weights".to_owned(),
            );
        }
        if !matches!(
            self.model.weight_adaptation,
            WeightAdaptation::MiniMaxM3 { .. }
        ) {
            return Err("MiniMax-M3.1 DSpark needs a MiniMax-M3 target adaptation".to_owned());
        }
        let n_devices = self.config.effective_device_ordinals().len().max(1);
        let target_kv_dtype = self
            .model
            .kv_cache_configs
            .first()
            .and_then(|c| c.dtype.max_dtype_name())
            .ok_or("the target's KV dtype has no MAX spelling")?;
        let mef = self.config.spec.spec_mef_path.clone();
        let manifest = engine_core::config::read_input_spec_manifest(&mef)
            .ok_or("the spec MEF has no readable input-spec sidecar")?;
        let data_parallel_degree = self.model.data_parallel_degree().max(1);
        let mut adapter = MiniMaxM3DsparkSpecStepExecutor::new(
            DsparkExport {
                n_devices,
                data_parallel_degree,
                expert_parallel: self.config.ep_enabled,
                target_kv_dtype,
                spec_k: self.config.spec.k,
                max_batch_size: self.config.max_batch_size,
                max_seq_len: self.config.max_seq_len,
                hidden_size: self.model.hidden_size,
                max_image_embedding_rows: self.config.max_image_embedding_rows,
            },
            &manifest,
        )?;
        adapter.enable_capture(self.config.enable_graph_capture);
        adapter.set_capture_sampling(self.config.sampler.clone());
        adapter.set_adaptive_width(self.config.spec.adaptive_widths.is_some());
        let staged =
            engine_core::config::StagedMef::stage(&mef).ok_or("cannot pin the spec MEF's bytes")?;
        self.spec_mef_caps.verify_binding_at(staged.path())?;
        let confidence = self.pair_confidence_outputs()?;
        adapter.set_confidence_outputs(confidence);
        let slots = adapter.slots().clone();
        let compiled = rt.load_mef(staged.path());
        let declared = rt.named_submodel_input_info(&compiled, SUBMODEL, slots.signal_buffer);
        if declared.map(|(n, _)| n) != Some(slots.total) {
            return Err(format!(
                "the compiled spec MEF's {SUBMODEL} submodel declares {declared:?}, not {} inputs",
                slots.total
            ));
        }
        let target = crate::runtime_bridge::load_target_checkpoint(&self.config, &self.model)?;
        let draft = WeightLoader::load(&self.config.spec.spec_model_path, str::to_owned)
            .map_err(|err| format!("the DSpark drafter's weights: {err}"))?;
        // The drafter's group, appended under spec, holds one layer per
        // drafter block.
        let draft_layers = self
            .model
            .kv_cache_configs
            .last()
            .map_or(0, |c| c.num_layers);
        let (names, pointers, owned, target_identity) = {
            let target_weights = target.adapt(&self.model.weight_adaptation);
            let draft_weights = draft.adapt_minimax_m3_dspark_draft(draft_layers);
            let (names, pointers, identity) =
                crate::runtime_bridge::minimax_m3_dspark_spec_weights(
                    &mef,
                    &target_weights,
                    &draft_weights,
                    &self.config,
                )?;
            // The inverted NVFP4 globals are the only owned bytes.
            let owned =
                crate::runtime_bridge::owned_bytes(target_weights.into_iter().chain(draft_weights));
            (names, pointers, owned, identity)
        };
        self.target_checkpoint_identity = target_identity;
        validate_spec_registry(&names, &pointers)?;
        let references: Vec<&str> = names.iter().map(String::as_str).collect();
        // SAFETY: the pointers point into `target`'s and `draft`'s mmaps and
        // into `owned`, which move into the adapter below and outlive its
        // model.
        let model =
            unsafe { rt.init_mef_with_weights_named(&compiled, SUBMODEL, &references, &pointers) };
        adapter.set_handles(
            compiled,
            model,
            self.model.vocab_size,
            self.model.sampleable_vocab(),
            self.model.hidden_size,
            n_devices,
        );
        adapter.retain_weight_storage(vec![target, draft], owned);
        // Before the pool is sized: this runs in `load_spec_model`, so the
        // scratch and signal buffers are resident when free memory is read,
        // like the spec MEF's weights, rather than allocated by the first
        // step out of the headroom the pool leaves.
        adapter.initialize_runtime(rt)?;
        let reserved_bytes_per_device = adapter.reserved_bytes_per_device();
        self.max_spec_executor = Some(Box::new(adapter));
        info!(
            weights = names.len(),
            inputs = slots.total,
            graph_capture = self.config.enable_graph_capture,
            sampled_proposals = slots.draft_probs.is_some(),
            reserved_bytes_per_device,
            "spec-step executor: MiniMax-M3.1 DSpark adapter ready"
        );
        Ok(())
    }

    fn reject_block_spec(&self, err: &str) -> ! {
        error!(
            %err,
            model = %self.model.name,
            "block spec init failed; refusing to serve without the drafter's context writer"
        );
        engine_core::exit_now(1);
    }

    /// One fused step that verifies `k` drafts per row (none on a context
    /// step), returning each row's committed tokens and next drafts. A spec
    /// boot has no other forward, so a failed step is fatal.
    pub(crate) fn run_fused_step(
        &mut self,
        mut batch: ReadyBatch,
        k: usize,
        rt: &mut dyn RuntimeBridge,
    ) -> ExecutionResult {
        let step = if k > 0 { "verify" } else { "context" };
        // An inert step (an idle engine's null probe) skips the feed
        // entirely, poll included, so the pending real pair survives.
        let timed = !batch.inert && self.step_timing.is_armed();
        // Only a sampled decode verify step opens a new bracket.
        let bracket = timed && k > 0 && !batch.is_mixed();
        let rows = if bracket {
            batch.widest_replica_row_count()
        } else {
            0
        };
        let sampled = bracket && self.step_timing.take_sample(rows);
        if sampled {
            self.step_timing.open(rt);
        }
        if k > 0 {
            self.spec_metrics.record_attempt();
        }
        let inputs = crate::spec_runtime::spec_step_inputs(&batch, k, self.config.spec.k)
            .expect("a verify plan carries every row's drafts");
        let outputs = self
            .max_spec_executor
            .as_mut()
            .expect("a spec boot has its fused adapter")
            .execute_step(&inputs, &batch, rt)
            .and_then(|outputs| {
                engine_spec_step::assemble_committed_tokens(&inputs, &outputs)
                    .map(|committed| (committed, outputs))
            });
        let (committed, outputs) =
            outputs.unwrap_or_else(|reason| panic!("fused spec {step} step failed: {reason}"));
        // The readback drained the stream, so the poll reads only finished
        // pairs, before this step's own pair is queued.
        if timed {
            self.step_timing.poll(rt);
        }
        if sampled {
            self.step_timing
                .close(rt, k, rows, outputs.replayed_captured);
        }
        if k > 0 {
            crate::spec_runtime::record_committed_verify(
                &mut self.spec_metrics,
                &batch,
                &outputs.num_accepted,
            );
        }
        // A context step has read the encoder output, as the base path has by
        // its end.
        if let Some(vision) = &mut batch.vision {
            vision.device_embeddings = None;
        }
        ExecutionResult {
            batch,
            sampled_tokens: committed
                .into_iter()
                .map(|row| row.into_iter().map(SampledToken::new).collect())
                .collect(),
            request_errors: Vec::new(),
            spec_next_draft_tokens: Some(outputs.next_draft_tokens),
            spec_next_draft_scores: outputs.next_draft_scores,
            spec_verify_lengths: outputs.verify_lengths,
            step_timing: timed.then(|| self.step_timing.observe(rt)).flatten(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpecAdapter {
    MiniMaxM3Dspark,
    Block,
    GemmaMtp,
}

impl SpecAdapter {
    fn prompt_rows(self, model: &ModelParams) -> crate::spec_runtime::PromptRows {
        use crate::{
            BlockSpecStepExecutor as Block, GemmaMtpSpecStepExecutor as Gemma,
            MiniMaxM3DsparkSpecStepExecutor as M3Dspark,
            spec_runtime::RuntimeSpecStepExecutor as Adapter,
        };
        match self {
            Self::MiniMaxM3Dspark => <M3Dspark as Adapter>::prompt_rows(model),
            Self::Block => <Block as Adapter>::prompt_rows(model),
            Self::GemmaMtp => <Gemma as Adapter>::prompt_rows(model),
        }
    }
}

fn stage_spec_mef(
    spec_mef_path: &str,
    hash_bound: bool,
) -> (Option<engine_core::config::StagedMef>, String) {
    let staged = hash_bound
        .then(|| engine_core::config::StagedMef::stage(spec_mef_path))
        .flatten();
    if hash_bound && staged.is_none() {
        warn!(
            spec_mef_path,
            "spec MEF not pinned; verifying and loading the published path directly"
        );
    }
    let load_path = staged
        .as_ref()
        .map_or_else(|| spec_mef_path.to_owned(), |link| link.path().to_owned());
    (staged, load_path)
}

fn scheduled_boot_targets(
    adapter: &dyn crate::spec_runtime::RuntimeSpecStepExecutor,
    config: &Config,
    dp: usize,
    max_batch: usize,
    sm_count: usize,
    max_cache_len: usize,
) -> Option<Vec<AdapterTarget>> {
    let plan_at = |width| {
        let ctx = crate::spec_capture::CaptureCtx {
            max_batch,
            sm_count,
            k: width,
            max_cache_len,
        };
        Some(
            adapter
                .boot_capture_plan(&ctx)?
                .into_iter()
                .map(|c| AdapterTarget {
                    rows: c.rows,
                    cache_length: c.bound,
                    claim: c.claim,
                    width_runs: smallvec![(width, c.run_start)],
                })
                .collect::<Vec<_>>(),
        )
    };
    if !config.narrows_decode_verify() || max_batch == 0 {
        return plan_at(config.spec.k);
    }

    let mut rows_by_width = BTreeMap::<_, HashSet<_>>::new();
    for rows in 1..=max_batch {
        let widest = crate::dp_spec::capture_replica_rows(rows, dp);
        for width in config.allowed_decode_verify_widths(widest) {
            rows_by_width.entry(width).or_default().insert(rows);
        }
    }
    if rows_by_width.len() == 1 {
        return plan_at(*rows_by_width.keys().next()?);
    }

    let mut targets: Vec<AdapterTarget> = Vec::new();
    let mut seen = HashMap::new();
    // Cold starts use the widest width and the memory floor can end a row sweep early.
    for (width, rows) in rows_by_width.into_iter().rev() {
        for target in plan_at(width)? {
            if !rows.contains(&target.rows) {
                continue;
            }
            match seen.entry((target.rows, target.cache_length)) {
                Entry::Occupied(at) => {
                    let kept: &mut AdapterTarget = &mut targets[*at.get()];
                    // Both graphs need a claim within their coverage runs.
                    kept.claim = kept.claim.max(target.claim);
                    let (_, start) = target.width_runs[0];
                    if let Some((last_width, last_start)) = kept.width_runs.last_mut()
                        && *last_width == width
                    {
                        *last_start = (*last_start).max(start);
                    } else {
                        kept.width_runs.push((width, start));
                    }
                }
                Entry::Vacant(slot) => {
                    slot.insert(targets.len());
                    targets.push(target);
                }
            }
        }
    }
    targets.sort_by_key(|target| target.rows);
    Some(targets)
}

/// The widths a decode verify of `per_replica_rows` rows may run, which its
/// captures key on: widest (K) first, so a floor stop keeps K among the
/// graphs captured.
fn warmup_verify_widths(config: &Config, per_replica_rows: usize) -> Vec<usize> {
    let mut widths = config.allowed_decode_verify_widths(per_replica_rows);
    widths.reverse();
    widths
}

/// Whether a sweep over `batch_sizes` captures more than one verify width at
/// some target, the one case a refused size is skipped rather than counted.
fn sweeps_several_widths(
    config: &Config,
    batch_sizes: impl IntoIterator<Item = usize>,
    replicas: usize,
) -> bool {
    batch_sizes.into_iter().any(|batch_size| {
        let rows = crate::dp_spec::capture_replica_rows(batch_size, replicas);
        config.allowed_decode_verify_widths(rows).len() > 1
    })
}

/// Launches the verify step `batch` behind `prev`, a context step in flight
/// on the shared chain, through the adapter's feed from it. `None` when the
/// adapter refuses or the context step left no outputs, and the caller runs
/// the step synchronously; the scheduler seats a row of a context step only
/// when the adapter takes this feed
/// (`Executor::spec_verify_feeds_from_context_steps`).
fn launch_behind_context(
    adapter: &mut dyn crate::spec_runtime::RuntimeSpecStepExecutor,
    rt: &mut dyn RuntimeBridge,
    batch: &ReadyBatch,
    prev: &LaunchedBatch,
    context: &ContextInFlight,
    inputs: &engine_spec_step::SpecStepInputs,
    helpers: &crate::spec_runtime::SpecOverlapHelpers<'_>,
) -> Option<OverlapLaunch> {
    if !adapter.feeds_verify_from_context_steps() {
        return None;
    }
    let prev_ids: Vec<_> = prev.batch.sequences.iter().map(|s| s.id).collect();
    let curr_ids: Vec<_> = batch.sequences.iter().map(|s| s.id).collect();
    let prev_to_curr = derive_prev_to_curr_map(&prev_ids, &curr_ids);
    let launched = context.with_outputs(|tokens, drafts, scores, rows| {
        // A forward that padded its rows lays its outputs out in an order of
        // the adapter's own.
        if rows != prev_ids.len() {
            return Err(engine_spec_step::SpecStepError::BackendUnavailable);
        }
        let feed = crate::spec_runtime::ContextFeed::new(rt, tokens, drafts, scores, rows);
        adapter.launch_overlap_behind_context(inputs, batch, rt, helpers, feed, &prev_to_curr)
    });
    match launched {
        Some(Ok(inflight)) => Some(OverlapLaunch(inflight)),
        Some(Err(e)) => {
            warn!("spec launch behind a context step failed ({e:?}); running it synchronously");
            None
        }
        None => None,
    }
}

/// Whether `batch` launches on the spec-overlap chain: a decode verify, or a
/// mixed verify once the adapter arms the mixed feed.
#[must_use]
pub fn rides_the_spec_overlap_chain(batch: &ReadyBatch, mixed: bool) -> bool {
    matches!(batch.spec_plan, SpecStepPlan::Verify { .. })
        && (batch.is_width_one_decode() || (mixed && batch.is_mixed()))
}

/// Whether the fused graph can verify `batch` at width `k`: a width-one decode batch at the
/// exported width (or, with `narrow_decode`, any width up to it), or a mixed batch at
/// `mixed_width`. Widened rows and images never verify.
pub(crate) fn verify_plan_fits_the_graph(
    batch: &ReadyBatch,
    k: usize,
    export_k: usize,
    narrow_decode: bool,
    mixed_width: Option<usize>,
) -> bool {
    if batch.vision.is_some() {
        return false;
    }
    if batch.is_width_one_decode() {
        return k == export_k
            || narrow_decode && crate::spec_runtime::verify_width_in_range(k, export_k);
    }
    mixed_width == Some(k) && batch.is_mixed() && !batch.has_widened_decode_row()
}

/// The target checkpoint under the fused spec graph's `target.` names
/// ([`target_spec_name`]); exits when it does not load.
fn load_target_spec_weights(config: &Config, model: &ModelParams) -> WeightLoader {
    WeightLoader::load(&config.weights_path, target_spec_name(model)).unwrap_or_else(|err| {
        error!(
            weights_path = %config.weights_path,
            %err,
            "failed to load target weights for spec MEF",
        );
        engine_core::exit_now(1);
    })
}

/// The target checkpoint at `path` under the fused spec graph's `target.`
/// names.
pub(crate) fn target_spec_weights(path: &str, model: &ModelParams) -> Result<WeightLoader, String> {
    WeightLoader::load(path, target_spec_name(model)).map_err(|err| err.to_string())
}

/// The registry entry's name for a target weight in the fused spec graph: its
/// renamed name under `target.`.
fn target_spec_name(model: &ModelParams) -> impl Fn(&str) -> String + use<> {
    let prefixes = model.weight_name_prefixes.clone();
    let replacements = model.weight_name_replacements.clone();
    move |name: &str| {
        let replaced = crate::runtime_bridge::transform_weight_name(name, &prefixes, &replacements);
        format!("target.{replaced}")
    }
}

/// Load the vision-tower weights for the vision MEF from the same checkpoint
/// as the language weights (`config.weights_path`). Applies the model
/// registry's prefix-strip + replacement transform — the Gemma 4 entry strips
/// `model.vision_tower.` and replaces `.linear.` with `.`, producing the names
/// the vision graph expects. The loader returns every weight in the checkpoint
/// renamed; for the rename-only families the MEF's weight registry consumes
/// only the vision-tower-named ones, exactly as the main language load does.
/// MiniMax-M3 adapts from the checkpoint names instead
/// (`crate::vision_weights::bind_vision_weights`).
fn load_vision_weights(config: &Config, model: &ModelParams) -> WeightLoader {
    let prefixes = model.weight_name_prefixes.clone();
    let replacements = model.weight_name_replacements.clone();
    let transform = move |name: &str| {
        crate::runtime_bridge::transform_weight_name(name, &prefixes, &replacements)
    };
    WeightLoader::load(&config.weights_path, transform).unwrap_or_else(|err| {
        error!(
            weights_path = %config.weights_path,
            %err,
            "failed to load vision-tower weights for vision MEF",
        );
        engine_core::exit_now(1);
    })
}

/// The checkpoint at `config.weights_path` under the names a pipeline
/// artifact's weight entry gives its vision graph, as `engine-executor` loads
/// it; exits when it does not load.
fn artifact_vision_weights(config: &Config, naming: &WeightTransform) -> WeightLoader {
    WeightLoader::load_with_transform(&config.weights_path, naming).unwrap_or_else(|err| {
        error!(
            weights_path = %config.weights_path,
            %err,
            "failed to load the artifact vision graph's weights",
        );
        engine_core::exit_now(1);
    })
}

pub(crate) fn load_draft_spec_weights(config: &Config) -> WeightLoader {
    load_draft_checkpoint(config, gemma_mtp_draft_name)
}

/// The Gemma MTP assistant checkpoint at `path` under the fused spec graph's
/// `draft.` names.
pub(crate) fn draft_spec_weights(path: &str) -> Result<WeightLoader, String> {
    WeightLoader::load(path, gemma_mtp_draft_name).map_err(|err| err.to_string())
}

fn gemma_mtp_draft_name(name: &str) -> String {
    let stripped = name.strip_prefix("model.").unwrap_or(name);
    let renamed = stripped.strip_prefix("embed_tokens.").map_or_else(
        || stripped.to_owned(),
        |suffix| format!("draft_embed_tokens.{suffix}"),
    );
    format!("draft.{renamed}")
}

/// The drafter checkpoint under `--spec-model-path`, named by `transform`;
/// exits when it does not load.
pub(crate) fn load_draft_checkpoint(
    config: &Config,
    transform: impl Fn(&str) -> String,
) -> WeightLoader {
    WeightLoader::load(&config.spec.spec_model_path, transform).unwrap_or_else(|err| {
        error!(
            weights_path = %config.spec.spec_model_path,
            %err,
            "failed to load draft weights for spec MEF",
        );
        engine_core::exit_now(1);
    })
}

pub(crate) fn collect_weight_pointers(
    loader: &WeightLoader,
    names: &mut Vec<String>,
    data: &mut Vec<*const u8>,
) {
    for (name, bytes) in loader.iter() {
        names.push(name.to_owned());
        data.push(bytes.as_ptr());
    }
}

/// Enforce the fused-spec weight registry contract before it crosses the unsafe
/// FFI init boundary. The registry composes the target's `target.*` and the
/// drafter's `draft.*`, so a name collision or a null pointer would otherwise
/// reach `init_mef_with_weights_named` and silently corrupt logits at serve
/// time. Returns the offending entry in the error so a mismatch fails loud at
/// init.
pub(crate) fn validate_spec_registry(names: &[String], ptrs: &[*const u8]) -> Result<(), String> {
    if names.len() != ptrs.len() {
        return Err(format!(
            "length mismatch: {} names vs {} pointers",
            names.len(),
            ptrs.len()
        ));
    }
    let mut seen = std::collections::HashSet::with_capacity(names.len());
    for (name, ptr) in names.iter().zip(ptrs.iter()) {
        if ptr.is_null() {
            return Err(format!("null pointer for weight {name:?}"));
        }
        if !seen.insert(name.as_str()) {
            return Err(format!("duplicate weight name {name:?}"));
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    // Test fixtures build i64 draft-token shapes from small usize loop indices.
    #![allow(clippy::cast_possible_wrap)]

    use engine_core::{
        Dtype, TensorHandle, TensorMapHandle, capi_handle::ModelHandle, disagg::DisaggRole,
        ready_batch::SequenceInfo, request::RequestId,
    };
    use smallvec::smallvec;

    use super::*;
    use crate::{
        WarmupCapture, kv_leaves::test_models, overlap_executor::spec_feed_submodel_name,
        spec_capture::CaptureOutcome,
    };

    /// The startup check's feed identity: a per-row verify boot demands
    /// the `_scores` build and two more inputs; every other boot none.
    #[test]
    fn the_spec_feed_identity_follows_per_row_verify() {
        assert_eq!(
            spec_feed_submodel_name(true, 4, 6),
            "spec_realize_inplace_dp4_kv6_i32drafts_scores_narrow"
        );
        assert_eq!(spec_feed_extra_inputs(true), 2);
        assert_eq!(
            spec_feed_submodel_name(false, 4, 6),
            "spec_realize_inplace_dp4_kv6_i32drafts_narrow"
        );
        assert_eq!(spec_feed_extra_inputs(false), 0);
    }

    /// The mixed feed's identity follows the same per-row flag as the
    /// in-place feed's, over the mixed helper's own name pair.
    #[test]
    fn the_spec_mixed_feed_identity_follows_per_row_verify() {
        assert_eq!(
            spec_mixed_feed_submodel_name(true, 4, 6),
            crate::overlap_executor::spec_realize_mixed_inplace_dp_i32drafts_scores_submodel_name(
                4, 6
            )
        );
        assert_eq!(
            spec_mixed_feed_submodel_name(false, 4, 6),
            crate::overlap_executor::spec_realize_mixed_inplace_dp_i32drafts_submodel_name(4, 6)
        );
    }

    #[test]
    fn synchronous_fallback_rejects_mixed_in_flight_rows() {
        use engine_core::{KVCacheConfig, test_util::FakeBridge};

        let config = Config {
            max_batch_size: 2,
            max_seq_len: 64,
            ..Config::default()
        };
        let model = ModelParams {
            page_size: 16,
            kv_cache_configs: smallvec![KVCacheConfig {
                num_layers: 1,
                num_kv_heads: 1,
                head_dim: 32,
                ..KVCacheConfig::default()
            }],
            ..ModelParams::default()
        };
        let mut rt = FakeBridge::new();
        let mut executor = Executor::new(&config, &model);
        let mut batch = ReadyBatch::default();
        batch.sequences.push(SequenceInfo {
            id: RequestId(1),
            active_tokens: smallvec![7],
            ..SequenceInfo::default()
        });
        let prev = LaunchedBatch::new(batch.clone());
        batch.sequences.push(SequenceInfo {
            id: RequestId(2),
            active_tokens: smallvec![8, 9],
            is_prefilling: true,
            ..SequenceInfo::default()
        });
        assert!(!batch.is_decode());
        assert!(engine_core::Executor::launch(&mut executor, &mut rt, batch, Some(&prev)).is_err());
        assert!(rt.graph_calls().is_empty());
    }

    /// Writes a spec MEF plus the sidecar manifest `SpecMefCapabilities`
    /// resolves from, and returns the published path.
    fn spec_mef_with_manifest(tag: &str, per_row: bool) -> String {
        spec_mef_declaring(
            tag,
            &format!(
                r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": {per_row}"#
            ),
        )
    }

    /// Publishes a spec MEF whose sidecar manifest declares `fields`.
    pub(crate) fn spec_mef_declaring(tag: &str, fields: &str) -> String {
        let dir = std::env::temp_dir().join(format!("mach-rt-mef-{tag}"));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let mef = dir.join("spec.mef");
        std::fs::write(&mef, tag.as_bytes()).expect("write mef");
        let path = mef.to_str().expect("utf8 temp path").to_owned();
        let hash = engine_core::mef_hash::mef_sha256(&path).expect("hash mef");
        std::fs::write(
            mef.with_extension("input-spec.json"),
            format!(r#"{{"mef_sha256": "{hash}", {fields}}}"#),
        )
        .expect("write sidecar");
        path
    }

    /// Runs the Gemma MTP init over `spec_mef_path` and returns the paths it
    /// loaded. The fake bridge declares no spec inputs, so the init stops
    /// right after the load.
    fn gemma_mtp_load_paths(spec_mef_path: String) -> Vec<String> {
        let mut config = Config::default();
        config.spec.enabled = true;
        config.spec.spec_mef_path = spec_mef_path;
        config.spec.spec_model_path = "draft".to_owned();
        let _ = config.spec_mef_capabilities();
        let group = engine_core::KVCacheConfig::default();
        let model = ModelParams {
            kv_cache_configs: smallvec![group.clone(), group],
            mtp_drafter: engine_core::model_registry::MtpDrafter::Generic,
            ..ModelParams::default()
        };
        assert!(config.loads_gemma_mtp(&model));
        let mut ex = Executor::new(&config, &model);
        let mut rt = engine_core::test_util::FakeBridge::new();
        let err = ex
            .initialize_gemma_mtp_spec(&mut rt)
            .expect_err("the fake bridge declares no spec inputs");
        assert!(err.contains("could not introspect"), "{err}");
        rt.load_mef_calls()
    }

    /// The staged hardlink is what gets hashed AND loaded: loading the
    /// published path instead reopens the verified-A/loaded-B window the
    /// staging closes. A greedy boot resolves the hash too.
    #[test]
    fn gemma_mtp_init_loads_a_hash_bound_spec_mef_through_a_staged_link() {
        for (tag, mode) in [
            ("gemma-staged-stochastic", "stochastic"),
            ("gemma-staged-greedy", "greedy"),
        ] {
            let mef = spec_mef_declaring(tag, &format!(r#""acceptance_mode": "{mode}""#));
            let loaded = gemma_mtp_load_paths(mef.clone());
            assert_eq!(loaded.len(), 1, "{mode}");
            assert_ne!(
                loaded[0], mef,
                "{mode}: the published path must not be loaded"
            );
            assert!(
                loaded[0].contains(".staged."),
                "{mode}: expected a staged link, got {}",
                loaded[0]
            );
        }
    }

    /// Without a hash there is nothing to bind, so staging is skipped: a MEF
    /// whose sidecar cannot be trusted must not cost a link on the shared
    /// volume.
    #[test]
    fn gemma_mtp_init_loads_an_unbound_spec_mef_directly() {
        let mef = std::env::temp_dir()
            .join("mach-rt-gemma-unbound/spec.mef")
            .to_str()
            .expect("utf8 temp path")
            .to_owned();
        assert_eq!(gemma_mtp_load_paths(mef.clone()), [mef]);
    }

    #[test]
    fn standalone_spec_initialization_does_not_allocate_base_inputs() {
        let mut config = Config {
            model_path: spec_mef_declaring("standalone-unused-base", r#""inputs": []"#),
            ..Config::default()
        };
        config.spec.enabled = true;
        config.spec.algorithm = engine_core::config::SpecAlgorithm::Dflash;
        let model = engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
            .expect("registered M3 target layout");
        // No `load_spec_model`: this covers the executor's own allocation
        // without requiring a MEF or accelerator.
        let mut ex = Executor::new(&config, &model);
        let mut rt = engine_core::test_util::FakeBridge::new();
        engine_core::Executor::initialize(&mut ex, &mut rt);
        assert!(ex.input_map.is_none());
    }

    /// A spec boot builds no sampler, because the fused graph samples every
    /// row, so a config that still names a sampler MEF must not load it.
    #[test]
    fn spec_only_load_ignores_the_sampler_mef_of_a_stochastic_export() {
        let mef = spec_mef_declaring(
            "ignored-sampler",
            r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": true,
               "bitmask_acceptance": true"#,
        );
        let mut config = Config {
            model_path: mef.clone(),
            sampler_source: SamplerSource::Mef("sampler.mef".to_owned()),
            ..Config::default()
        };
        config.spec.enabled = true;
        config.spec.algorithm = engine_core::config::SpecAlgorithm::Dflash;
        config.spec.spec_mef_path = mef;
        config.spec.spec_model_path = "draft".to_owned();
        let _ = config.spec_mef_capabilities();
        let model = engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
            .expect("registered M3 target layout");
        assert_eq!(
            config.executable_load(),
            engine_core::config::ExecutableLoad::SpecOnly
        );
        let mut ex = Executor::new(&config, &model);
        let mut rt = engine_core::test_util::FakeBridge::new();
        engine_core::Executor::initialize(&mut ex, &mut rt);
        assert!(
            !rt.load_mef_calls().iter().any(|p| p == "sampler.mef"),
            "the ignored sampler MEF must not be loaded: {:?}",
            rt.load_mef_calls()
        );
    }

    /// `facts().sampler` answers what the engine will actually sample
    /// with. A spec-only boot builds no sampler: every sampled row comes
    /// from the fused spec graph, and admission must be reported
    /// from that graph's exported capabilities -- the same
    /// `spec_capabilities` snapshot the scheduler plans from, so a request
    /// `enqueue_request` admits is one the fused graph runs.
    /// The MEF sidecar (not a hand-set bit) decides, and the resolver is
    /// primed from a real file on disk before startup reads it.
    #[test]
    fn spec_only_sampler_capabilities_track_the_fused_export() {
        fn capabilities_of(decl: &str) -> engine_core::SamplerCapabilities {
            let mef = spec_mef_declaring("sampler-caps", decl);
            let config = Config {
                model_path: mef.clone(),
                spec: engine_core::config::SpecDecodeConfig {
                    enabled: true,
                    algorithm: engine_core::config::SpecAlgorithm::Dflash,
                    k: 7,
                    spec_mef_path: mef.clone(),
                    ..engine_core::config::SpecDecodeConfig::default()
                },
                ..Config::default()
            };
            // `executable_load` must resolve to `SpecOnly` (no base consumer:
            // no vision, no capture, no EP, no diffusion) and the sidecar
            // decides every bit below, so prime the resolver from the real
            // file before `Executor::new` snapshots the spec capabilities.
            let _ = config.spec_mef_capabilities();
            let model =
                engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
                    .expect("registered M3 target layout");
            let mut ex = Executor::new(&config, &model);
            engine_core::Executor::initialize(
                &mut ex,
                &mut engine_core::test_util::FakeBridge::new(),
            );
            // Sidecar correctness is not this test's business; the standalone
            // initialization test above owns the real loader side of init.
            engine_core::Executor::facts(&ex).sampler
        }

        // Stochastic acceptance with per-row sampling and bitmask grammar:
        // the exported `temperature > 0` rows run in the fused graph, and
        // masked rows ride the graph's bitmask slots.
        let sampled = capabilities_of(
            r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": true,
               "bitmask_acceptance": true"#,
        );
        assert_eq!(
            sampled,
            engine_core::SamplerCapabilities {
                sampling_params: true,
                grammar_masks: true,
                min_tokens_mask: false,
            }
        );

        // Greedy acceptance: `temperature > 0` rows have no support in the
        // export, so they must keep being refused even though grammar bitmasks
        // are advertised.
        let greedy = capabilities_of(
            r#""acceptance_mode": "greedy", "per_row_sampling_acceptance": true,
               "bitmask_acceptance": true"#,
        );
        assert_eq!(
            greedy,
            engine_core::SamplerCapabilities {
                sampling_params: false,
                grammar_masks: true,
                min_tokens_mask: false,
            }
        );

        // A non-bitmask export cannot mask grammar rows, so grammar must
        // keep being refused even when sampling is advertised.
        let unmasked = capabilities_of(
            r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": true,
               "bitmask_acceptance": false"#,
        );
        assert_eq!(
            unmasked,
            engine_core::SamplerCapabilities {
                sampling_params: true,
                grammar_masks: false,
                min_tokens_mask: false,
            }
        );
    }

    /// The manifest -> `Executor::new` derivation itself, off real manifest
    /// bytes: a per-row stochastic export serves sampled rows, and one
    /// without per-row acceptance serves none.
    #[test]
    fn executor_derives_sampled_rows_from_the_mef_manifest() {
        for (tag, per_row) in [("exec-per-row", true), ("exec-no-per-row", false)] {
            let config = Config {
                spec: engine_core::config::SpecDecodeConfig {
                    enabled: true,
                    k: 3,
                    algorithm: engine_core::config::SpecAlgorithm::Mtp,
                    spec_model_path: "draft".into(),
                    spec_mef_path: spec_mef_with_manifest(tag, per_row),
                    ring_rollback: false,
                    adaptive_widths: None,
                },
                ..Config::default()
            };
            // Primes the config's one capability record, as startup does.
            let _ = config.spec_mef_capabilities();
            let ex = Executor::new(&config, &ModelParams::default());
            assert_eq!(ex.spec_caps.sampled_rows, per_row, "{tag}");
        }
    }

    #[test]
    fn spec_overlap_capability_requires_device_major_helpers_at_tp2() {
        // An adapter that feeds only in place needs that helper at TP1 too.
        for (devices, inplace, in_place_only, expected) in [
            (1, false, false, true),
            (2, false, false, false),
            (2, true, false, true),
            (1, false, true, false),
            (1, true, true, true),
        ] {
            let config = Config {
                device_ordinals: (0..devices).collect(),
                overlap_enabled: true,
                overlap_update_cache_lengths_mef_path: "/fake/cache".into(),
                overlap_realize_drafts_mef_path: "/fake/drafts".into(),
                overlap_realize_spec_tokens_mef_path: "/fake/tokens".into(),
                overlap_spec_realize_inplace_mef_path: if inplace {
                    "/fake/inplace".into()
                } else {
                    String::new()
                },
                spec: engine_core::SpecDecodeConfig {
                    enabled: true,
                    k: 3,
                    ..engine_core::SpecDecodeConfig::default()
                },
                ..Config::default()
            };
            let mut rt = engine_core::test_util::FakeBridge::new();
            let mut exec = Executor::new(&config, &ModelParams::default());
            exec.overlap = OverlapGpuState::new(&config, &mut rt).expect("helpers");
            assert!(
                exec.plain_overlap().is_none(),
                "a spec run never takes a plain chain"
            );
            assert!(
                !exec.spec_overlap_capable(),
                "helpers alone are insufficient"
            );
            exec.set_max_spec_executor(AbortingSpec {
                capable: true,
                in_place_only,
            });
            assert_eq!(
                exec.spec_overlap_capable(),
                expected,
                "{devices} devices, in-place helper {inplace}, in-place only {in_place_only}"
            );
            assert_eq!(
                rt.load_mef_calls().iter().any(|p| p == "/fake/inplace"),
                inplace
            );
            exec.overlap.as_mut().unwrap().realize_drafts = None;
            assert!(!exec.spec_overlap_capable(), "all feeds must be present");
        }
    }

    /// Aborts every step: the fused backend is not what is under test. The
    /// flags are what `overlap_capable` and `feeds_in_place_only` report.
    #[derive(Default)]
    struct AbortingSpec {
        capable: bool,
        in_place_only: bool,
    }

    impl crate::spec_runtime::RuntimeSpecStepExecutor for AbortingSpec {
        fn overlap_capable(&self) -> bool {
            self.capable
        }

        fn feeds_in_place_only(&self) -> bool {
            self.in_place_only
        }

        fn set_handles(
            &mut self,
            _: engine_core::CompiledModelHandle,
            _: ModelHandle,
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) {
        }

        fn execute_step(
            &mut self,
            _: &engine_spec_step::SpecStepInputs,
            _: &ReadyBatch,
            _: &mut dyn RuntimeBridge,
        ) -> Result<engine_spec_step::SpecStepOutputs, engine_spec_step::SpecStepError> {
            Err(engine_spec_step::SpecStepError::BackendUnavailable)
        }

        fn warmup_spec_capture(
            &mut self,
            _: &mut dyn RuntimeBridge,
            _: &ReadyBatch,
            _: usize,
        ) -> WarmupCapture {
            WarmupCapture::Refused
        }

        fn spec_captured_count(&self) -> usize {
            0
        }
    }

    /// An adapter that launches every verify step on the async chain and,
    /// like the `DFlash` block adapter, refuses a previous step that is not
    /// its own. Records whether each launch chained off a previous step.
    struct ChainingSpec {
        chained: std::sync::Arc<std::sync::Mutex<Vec<bool>>>,
        takes_mixed: bool,
        /// Whether a launched verify step replayed, so a test can pin the
        /// captured flag the retire notes.
        replays: bool,
    }

    struct ChainedStep {
        inputs: engine_spec_step::SpecStepInputs,
        outputs: engine_spec_step::SpecStepOutputs,
    }

    impl crate::spec_runtime::RuntimeSpecStepExecutor for ChainingSpec {
        fn overlap_capable(&self) -> bool {
            true
        }

        fn spec_overlap_takes_mixed_batches(&self) -> bool {
            self.takes_mixed
        }

        fn context_forward(&mut self) -> Option<&mut dyn crate::spec_runtime::SpecContextForward> {
            Some(self)
        }

        fn set_handles(
            &mut self,
            _: engine_core::CompiledModelHandle,
            _: ModelHandle,
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) {
        }

        fn execute_step(
            &mut self,
            _: &engine_spec_step::SpecStepInputs,
            _: &ReadyBatch,
            _: &mut dyn RuntimeBridge,
        ) -> Result<engine_spec_step::SpecStepOutputs, engine_spec_step::SpecStepError> {
            Err(engine_spec_step::SpecStepError::BackendUnavailable)
        }

        fn launch_overlap_with(
            &mut self,
            inputs: &engine_spec_step::SpecStepInputs,
            batch: &ReadyBatch,
            _: &mut dyn RuntimeBridge,
            _: &crate::spec_runtime::SpecOverlapHelpers<'_>,
            prev: Option<&(dyn std::any::Any + Send)>,
            _: &[i64],
        ) -> Result<(Box<dyn std::any::Any + Send>, bool), engine_spec_step::SpecStepError>
        {
            if prev.is_some_and(|p| !p.is::<ChainedStep>()) {
                return Err(engine_spec_step::SpecStepError::BackendUnavailable);
            }
            self.chained.lock().unwrap().push(prev.is_some());
            let rows = 0..batch.batch_size();
            // The outputs mimic the production readback constructors: the
            // captured flag stays false, so only the launch's answer tags.
            Ok((
                Box::new(ChainedStep {
                    inputs: inputs.clone(),
                    outputs: engine_spec_step::SpecStepOutputs {
                        num_accepted: batch
                            .sequences
                            .iter()
                            .map(|seq| u32::from(!seq.is_prefilling))
                            .collect(),
                        next_tokens: rows
                            .clone()
                            .map(|row| 900 + i64::try_from(row).expect("a small row index"))
                            .collect(),
                        next_draft_tokens: rows
                            .map(|_| (0..inputs.next_k).map(|i| i as i64).collect())
                            .collect(),
                        next_draft_scores: None,
                        verify_lengths: None,
                        replayed_captured: false,
                    },
                }),
                self.replays,
            ))
        }

        fn retire_overlap(
            &mut self,
            _: &mut dyn RuntimeBridge,
            inflight: Box<dyn std::any::Any + Send>,
        ) -> Result<
            (
                engine_spec_step::SpecStepOutputs,
                engine_spec_step::SpecStepInputs,
            ),
            engine_spec_step::SpecStepError,
        > {
            let step = inflight
                .downcast::<ChainedStep>()
                .map_err(|_| engine_spec_step::SpecStepError::BackendUnavailable)?;
            Ok((step.outputs, step.inputs))
        }

        fn warmup_spec_capture(
            &mut self,
            _: &mut dyn RuntimeBridge,
            _: &ReadyBatch,
            _: usize,
        ) -> WarmupCapture {
            WarmupCapture::Refused
        }

        fn spec_captured_count(&self) -> usize {
            0
        }
    }

    impl crate::spec_runtime::SpecContextForward for ChainingSpec {
        fn submit(
            &mut self,
            inputs: &engine_spec_step::SpecStepInputs,
            _: &ReadyBatch,
            rt: &mut dyn RuntimeBridge,
            _: &mut crate::spec_runtime::ContextStaging,
        ) -> Result<crate::spec_runtime::ContextSubmit, engine_spec_step::SpecStepError> {
            let mut map = rt.create_input_map(0);
            let forward = rt.execute_model_async_with(&ModelHandle::test_sentinel(7000), &mut map);
            Ok(crate::spec_runtime::ContextSubmit {
                forward,
                keep: Box::new(map),
                rows: inputs.batch_size,
            })
        }
    }

    /// Accepts every draft of every row it is handed and proposes `next_k`
    /// zeros per row, so a test can see which rows the executor counts.
    pub(super) struct AcceptingSpec;

    impl crate::spec_runtime::RuntimeSpecStepExecutor for AcceptingSpec {
        fn set_handles(
            &mut self,
            _: engine_core::CompiledModelHandle,
            _: ModelHandle,
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) {
        }

        fn execute_step(
            &mut self,
            inputs: &engine_spec_step::SpecStepInputs,
            _: &ReadyBatch,
            _: &mut dyn RuntimeBridge,
        ) -> Result<engine_spec_step::SpecStepOutputs, engine_spec_step::SpecStepError> {
            let k = u32::try_from(inputs.k).expect("small k");
            Ok(engine_spec_step::SpecStepOutputs {
                num_accepted: (0..inputs.batch_size).map(|_| k).collect(),
                next_tokens: (0..inputs.batch_size).map(|_| 0).collect(),
                next_draft_tokens: (0..inputs.batch_size)
                    .map(|_| smallvec![0; inputs.next_k])
                    .collect(),
                next_draft_scores: None,
                verify_lengths: None,
                replayed_captured: true,
            })
        }

        fn warmup_spec_capture(
            &mut self,
            _: &mut dyn RuntimeBridge,
            _: &ReadyBatch,
            _: usize,
        ) -> WarmupCapture {
            WarmupCapture::Refused
        }

        fn spec_captured_count(&self) -> usize {
            0
        }
    }

    fn decode_rows_with_drafts(ids: &[u64], k: usize) -> ReadyBatch {
        let mut batch = decode_batch(ids.len(), true, k);
        for (seq, &id) in batch.sequences.iter_mut().zip(ids) {
            seq.id = RequestId(id);
        }
        batch
    }

    /// An adapter that never replays: its outputs leave the captured flag
    /// false, the eager branch's marker.
    struct EagerSpec;

    impl crate::spec_runtime::RuntimeSpecStepExecutor for EagerSpec {
        fn set_handles(
            &mut self,
            _: engine_core::CompiledModelHandle,
            _: ModelHandle,
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) {
        }

        fn execute_step(
            &mut self,
            inputs: &engine_spec_step::SpecStepInputs,
            _: &ReadyBatch,
            _: &mut dyn RuntimeBridge,
        ) -> Result<engine_spec_step::SpecStepOutputs, engine_spec_step::SpecStepError> {
            Ok(engine_spec_step::SpecStepOutputs {
                num_accepted: smallvec![0; inputs.batch_size],
                next_tokens: smallvec![0; inputs.batch_size],
                next_draft_tokens: smallvec![smallvec![0; inputs.next_k]; inputs.batch_size],
                next_draft_scores: None,
                verify_lengths: None,
                replayed_captured: false,
            })
        }

        fn warmup_spec_capture(
            &mut self,
            _: &mut dyn RuntimeBridge,
            _: &ReadyBatch,
            _: usize,
        ) -> WarmupCapture {
            WarmupCapture::Refused
        }

        fn spec_captured_count(&self) -> usize {
            0
        }
    }

    /// An adapter whose every overlap launch refuses, so the executor falls
    /// back to its synchronous step: the shape a failed launch leaves behind.
    struct RefusingSpec;

    impl crate::spec_runtime::RuntimeSpecStepExecutor for RefusingSpec {
        fn overlap_capable(&self) -> bool {
            true
        }

        fn set_handles(
            &mut self,
            _: engine_core::CompiledModelHandle,
            _: ModelHandle,
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) {
        }

        fn execute_step(
            &mut self,
            inputs: &engine_spec_step::SpecStepInputs,
            _: &ReadyBatch,
            _: &mut dyn RuntimeBridge,
        ) -> Result<engine_spec_step::SpecStepOutputs, engine_spec_step::SpecStepError> {
            Ok(engine_spec_step::SpecStepOutputs {
                num_accepted: smallvec![0; inputs.batch_size],
                next_tokens: smallvec![0; inputs.batch_size],
                next_draft_tokens: (0..inputs.batch_size)
                    .map(|_| smallvec![0; inputs.next_k])
                    .collect(),
                next_draft_scores: None,
                verify_lengths: None,
                replayed_captured: false,
            })
        }

        fn launch_overlap_with(
            &mut self,
            _: &engine_spec_step::SpecStepInputs,
            _: &ReadyBatch,
            _: &mut dyn RuntimeBridge,
            _: &crate::spec_runtime::SpecOverlapHelpers<'_>,
            _: Option<&(dyn std::any::Any + Send)>,
            _: &[i64],
        ) -> Result<(Box<dyn std::any::Any + Send>, bool), engine_spec_step::SpecStepError>
        {
            Err(engine_spec_step::SpecStepError::BackendUnavailable)
        }

        fn warmup_spec_capture(
            &mut self,
            _: &mut dyn RuntimeBridge,
            _: &ReadyBatch,
            _: usize,
        ) -> WarmupCapture {
            WarmupCapture::Refused
        }

        fn spec_captured_count(&self) -> usize {
            0
        }
    }

    /// A verify step launched behind a step that ran synchronously (here a
    /// context step) has no device outputs to chain off: it rides the async
    /// chain without a previous step, rather than falling back to a
    /// synchronous run that the next verify step re-dispatching its rows
    /// cannot launch behind. One that carries a row of the synchronous step is
    /// refused, because that row's host state is a step behind.
    #[test]
    fn a_verify_step_behind_a_synchronous_step_launches_without_chaining_off_it() {
        // The engine loop runs launches on a 16 MiB stack; a debug launch
        // outgrows a test thread's default 2 MiB.
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(verify_behind_a_synchronous_step)
            .unwrap()
            .join()
            .unwrap();
    }

    fn verify_behind_a_synchronous_step() {
        use engine_core::Executor as _;

        let config = Config {
            overlap_enabled: true,
            overlap_update_cache_lengths_mef_path: "/fake/cache".into(),
            overlap_realize_drafts_mef_path: "/fake/drafts".into(),
            overlap_realize_spec_tokens_mef_path: "/fake/tokens".into(),
            overlap_spec_realize_inplace_mef_path: "/fake/inplace".into(),
            spec: engine_core::SpecDecodeConfig {
                enabled: true,
                k: 3,
                ..engine_core::SpecDecodeConfig::default()
            },
            ..Config::default()
        };
        let mut rt = engine_core::test_util::FakeBridge::new();
        let mut ex = Executor::new(&config, &ModelParams::default());
        ex.overlap = OverlapGpuState::new(&config, &mut rt).expect("helpers");
        let chained = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        ex.set_max_spec_executor(ChainingSpec {
            chained: std::sync::Arc::clone(&chained),
            takes_mixed: false,
            replays: false,
        });
        assert!(ex.spec_overlap_capable());

        let mut context = decode_rows_with_drafts(&[2, 3], 3);
        context.spec_plan = SpecStepPlan::Context;
        let context = LaunchedBatch::new(context.clone()).__retire_result(ExecutionResult {
            batch: context,
            ..ExecutionResult::default()
        });

        let verify = ex
            .launch(&mut rt, decode_rows_with_drafts(&[1], 3), Some(&context))
            .expect("a verify step of other rows launches");
        assert!(
            verify
                .pinned_result
                .as_ref()
                .is_some_and(|r| r.is::<ChainedStep>()),
            "the verify step ran synchronously behind the context step"
        );
        let next = ex
            .launch(
                &mut rt,
                decode_rows_with_drafts(&[1, 2, 3], 3),
                Some(&verify),
            )
            .expect("a verify step re-dispatching the async step's row launches");
        assert!(
            next.pinned_result
                .as_ref()
                .is_some_and(|r| r.is::<ChainedStep>())
        );
        assert_eq!(*chained.lock().unwrap(), [false, true]);

        let refused = ex.launch(&mut rt, decode_rows_with_drafts(&[2], 3), Some(&context));
        assert!(
            matches!(refused, Err(OverlapError(_))),
            "a row of the synchronous step launched from stale host state"
        );
        assert_eq!(chained.lock().unwrap().len(), 2);
    }

    /// A non-spec engine and an adapter whose verify steps overlap, as the
    /// block adapter's do, overlap every step they run on an export engine.
    #[test]
    fn neither_a_plain_nor_a_block_adapter_export_engine_overlaps_context_steps_only() {
        for spec in [false, true] {
            let mut config = Config {
                overlap_enabled: true,
                overlap_realize_inplace_mef_path: "/fake/realize-inplace".into(),
                overlap_update_cache_lengths_mef_path: "/fake/cache".into(),
                overlap_realize_drafts_mef_path: "/fake/drafts".into(),
                overlap_realize_spec_tokens_mef_path: "/fake/tokens".into(),
                overlap_spec_realize_inplace_mef_path: "/fake/inplace".into(),
                sampler_source: SamplerSource::Mef("sampler.mef".into()),
                spec: engine_core::SpecDecodeConfig {
                    enabled: spec,
                    k: 3,
                    ..engine_core::SpecDecodeConfig::default()
                },
                ..Config::default()
            };
            config.disagg.role = Some(DisaggRole::Export);
            let mut rt = engine_core::test_util::FakeBridge::new();
            let mut ex = Executor::new(&config, &ModelParams::default());
            ex.overlap = OverlapGpuState::new(&config, &mut rt).expect("helpers");
            if spec {
                ex.set_max_spec_executor(AbortingSpec {
                    capable: true,
                    ..AbortingSpec::default()
                });
                assert!(ex.spec_overlap_capable(), "the block adapter overlaps");
            } else {
                assert!(ex.overlap_capable(), "the plain engine overlaps");
            }
            assert!(!ex.overlaps_context_steps_only(), "spec {spec}");
        }
    }

    /// Launches its context steps on the executor's path but refuses every
    /// verify launch, as MiniMax-M3.1 `DSpark` does without capture.
    struct UncapturedContextSpec;

    impl crate::spec_runtime::SpecContextForward for UncapturedContextSpec {
        fn submit(
            &mut self,
            inputs: &engine_spec_step::SpecStepInputs,
            _: &ReadyBatch,
            rt: &mut dyn RuntimeBridge,
            _: &mut crate::spec_runtime::ContextStaging,
        ) -> Result<crate::spec_runtime::ContextSubmit, engine_spec_step::SpecStepError> {
            let mut map = rt.create_input_map(0);
            let forward = rt.execute_model_async_with(&ModelHandle::test_sentinel(7000), &mut map);
            Ok(crate::spec_runtime::ContextSubmit {
                forward,
                keep: Box::new(map),
                rows: inputs.batch_size,
            })
        }
    }

    impl crate::spec_runtime::RuntimeSpecStepExecutor for UncapturedContextSpec {
        fn context_forward(&mut self) -> Option<&mut dyn crate::spec_runtime::SpecContextForward> {
            Some(self)
        }

        fn set_handles(
            &mut self,
            _: engine_core::CompiledModelHandle,
            _: ModelHandle,
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) {
        }

        fn execute_step(
            &mut self,
            inputs: &engine_spec_step::SpecStepInputs,
            batch: &ReadyBatch,
            rt: &mut dyn RuntimeBridge,
        ) -> Result<engine_spec_step::SpecStepOutputs, engine_spec_step::SpecStepError> {
            if inputs.k > 0 {
                return Ok(engine_spec_step::SpecStepOutputs {
                    num_accepted: smallvec![0; inputs.batch_size],
                    next_tokens: smallvec![0; inputs.batch_size],
                    next_draft_tokens: (0..inputs.batch_size)
                        .map(|_| smallvec![0; inputs.next_k])
                        .collect(),
                    next_draft_scores: None,
                    verify_lengths: None,
                    replayed_captured: false,
                });
            }
            crate::spec_context_overlap::run_context_step(
                self,
                inputs,
                batch,
                rt,
                &mut crate::spec_runtime::ContextStaging::default(),
            )
        }

        fn warmup_spec_capture(
            &mut self,
            _: &mut dyn RuntimeBridge,
            _: &ReadyBatch,
            _: usize,
        ) -> WarmupCapture {
            WarmupCapture::Refused
        }

        fn spec_captured_count(&self) -> usize {
            0
        }
    }

    /// An adapter on the executor's context path whose verify steps overlap
    /// only under capture launches its context steps whenever the loop
    /// overlaps: its context steps need no spec-overlap chain. Without
    /// capture the engine overlaps context steps only, whatever its role,
    /// and a verify step runs synchronously.
    #[test]
    fn an_uncaptured_adapter_on_the_context_path_overlaps_context_steps_only() {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(uncaptured_context_path)
            .unwrap()
            .join()
            .unwrap();
    }

    fn uncaptured_context_path() {
        use engine_core::{Executor as _, test_util::FakeTensorMeta};

        for role in [
            None,
            Some(DisaggRole::Import),
            Some(DisaggRole::Both),
            Some(DisaggRole::Export),
        ] {
            let mut config = Config {
                overlap_enabled: true,
                overlap_update_cache_lengths_mef_path: "/fake/cache".into(),
                overlap_realize_drafts_mef_path: "/fake/drafts".into(),
                overlap_realize_spec_tokens_mef_path: "/fake/tokens".into(),
                overlap_spec_realize_inplace_mef_path: "/fake/inplace".into(),
                spec: engine_core::SpecDecodeConfig {
                    enabled: true,
                    k: 3,
                    ..engine_core::SpecDecodeConfig::default()
                },
                ..Config::default()
            };
            config.disagg.role = role;
            let mut rt = engine_core::test_util::FakeBridge::new()
                .with_execute_recording()
                .with_host_pad_copies();
            let mut ex = Executor::new(&config, &ModelParams::default());
            ex.overlap = OverlapGpuState::new(&config, &mut rt).expect("helpers");
            ex.set_max_spec_executor(UncapturedContextSpec);
            for (name, values) in [
                ("output0", vec![0_i64, 0]),
                ("output1", vec![900, 901]),
                ("output2", vec![0; 6]),
            ] {
                let tensor = rt.alloc_gpu_tensor(name, &[values.len() as i64], Dtype::Int64);
                let id = rt.sentinel_id_of(&tensor).unwrap();
                rt.set_tensor_meta(
                    id,
                    FakeTensorMeta {
                        dtype: Dtype::Int64,
                        num_elements: values.len(),
                        data: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
                    },
                );
                rt.set_map_lookup(name, id);
            }
            assert!(!ex.spec_overlap_capable(), "{role:?}");
            assert!(ex.overlaps_context_steps_only(), "{role:?}");
            assert!(ex.spec_context_steps_async(), "{role:?}");
            let context = prefill_batch(2, false, 3);
            assert!(ex.launches_prefill_async(&context), "{role:?}");
            let launched = ex
                .launch(&mut rt, context, None)
                .expect("a context step launches");
            assert!(!launched.is_synchronous(), "{role:?}");
            let retired = ex.retire(&mut rt, launched).expect("and retires");
            let tokens: Vec<Option<i64>> = retired
                .sampled_tokens
                .iter()
                .map(|row| row[0].get())
                .collect();
            assert_eq!(tokens, [Some(900), Some(901)], "{role:?}");
            let verify = ex
                .launch(&mut rt, decode_rows_with_drafts(&[5], 3), None)
                .expect("a verify step runs");
            assert!(verify.is_synchronous(), "{role:?}");
        }
    }

    /// A context step that carries images stays off the executor's context
    /// path on every role: `launches_prefill_async` refuses it, so the loop
    /// drains the step in flight, and `launch` runs it synchronously, where
    /// `execute` encodes its rows before the forward reads them.
    #[test]
    fn an_image_context_step_stays_off_the_context_path() {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(image_context_step_runs_synchronously)
            .unwrap()
            .join()
            .unwrap();
    }

    fn image_context_step_runs_synchronously() {
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering::SeqCst},
        };

        use engine_core::{
            EmbeddingSource, Executor as _, RequestImage, VisionBatchInputs,
            test_util::FakeTensorMeta,
        };

        struct Encoder(Arc<AtomicUsize>);

        impl crate::vision_executor::VisionEncoder for Encoder {
            fn encode_misses(
                &mut self,
                _: &mut dyn RuntimeBridge,
                _: u64,
                sources: &[&EmbeddingSource],
            ) -> crate::vision_executor::EncodedMisses {
                self.0.fetch_add(sources.len(), SeqCst);
                crate::vision_executor::EncodedMisses {
                    per_image: sources.iter().map(|_| Arc::from(vec![7; 8])).collect(),
                    device_output: None,
                }
            }
        }

        for role in [
            None,
            Some(DisaggRole::Import),
            Some(DisaggRole::Both),
            Some(DisaggRole::Export),
        ] {
            let mut config = Config {
                overlap_enabled: true,
                overlap_update_cache_lengths_mef_path: "/fake/cache".into(),
                overlap_realize_drafts_mef_path: "/fake/drafts".into(),
                overlap_realize_spec_tokens_mef_path: "/fake/tokens".into(),
                overlap_spec_realize_inplace_mef_path: "/fake/inplace".into(),
                spec: engine_core::SpecDecodeConfig {
                    enabled: true,
                    k: 3,
                    ..engine_core::SpecDecodeConfig::default()
                },
                ..Config::default()
            };
            config.disagg.role = role;
            let mut rt = engine_core::test_util::FakeBridge::new()
                .with_execute_recording()
                .with_host_pad_copies();
            let model = ModelParams {
                hidden_size: 4,
                ..ModelParams::default()
            };
            let mut ex = Executor::new(&config, &model);
            ex.overlap = OverlapGpuState::new(&config, &mut rt).expect("helpers");
            ex.set_max_spec_executor(UncapturedContextSpec);
            let encodes = Arc::new(AtomicUsize::new(0));
            ex.vision_executor = Some(Box::new(Encoder(Arc::clone(&encodes))));
            ex.vision_cache = Some(Arc::new(Mutex::new(
                engine_core::VisionEmbeddingCache::new(0),
            )));
            for (name, values) in [("output1", vec![900_i64]), ("output2", vec![0; 3])] {
                let tensor = rt.alloc_gpu_tensor(name, &[values.len() as i64], Dtype::Int64);
                let id = rt.sentinel_id_of(&tensor).unwrap();
                rt.set_tensor_meta(
                    id,
                    FakeTensorMeta {
                        dtype: Dtype::Int64,
                        num_elements: values.len(),
                        data: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
                    },
                );
                rt.set_map_lookup(name, id);
            }
            let text = prefill_batch(1, false, 3);
            assert!(ex.launches_prefill_async(&text), "{role:?}");
            let mut image = prefill_batch(1, false, 3);
            image.sequences[0].images.push(RequestImage {
                content_key: 1,
                image_token_indices: smallvec![0],
                num_tokens: 1,
                source: EmbeddingSource::Inputs(Arc::new(
                    engine_core::vision_plan::VisionInputs::from(
                        &vision_preprocess::M3VisionInputs::from_grid(
                            vec![0; 4 * vision_preprocess::minimax::PATCH_DIM],
                            [1, 2, 2],
                        )
                        .unwrap(),
                    ),
                )),
                grid: engine_core::request::MediaGrid::Image { h: 1, w: 1 },
                positions: None,
            });
            image.vision = Some(VisionBatchInputs {
                rows: 1,
                image_token_indices: smallvec![0],
                ..Default::default()
            });
            assert!(!ex.context_overlap_eligible(&image), "{role:?}");
            assert!(!ex.launches_prefill_async(&image), "{role:?}");

            let order = rt.execution_order().len();
            let launched = ex
                .launch(&mut rt, image, None)
                .expect("the image context step runs");
            assert!(launched.is_synchronous(), "{role:?}");
            assert_eq!(encodes.load(SeqCst), 1, "{role:?}");
            assert_eq!(
                rt.execution_order()[order..],
                ["execute", "await"],
                "{role:?}: the forward finished before the launch returned"
            );
            let retired = ex.retire(&mut rt, launched).expect("and retires");
            assert_eq!(retired.sampled_tokens[0][0].get(), Some(900), "{role:?}");
            let vision = retired.batch.vision.expect("the step kept its rows");
            assert_eq!(vision.host_embeddings().as_ref(), [7; 8], "{role:?}");
        }
    }

    /// Launches its context steps on the executor's path, as the block
    /// adapter does: a forward over an input tensor of its own, whose outputs
    /// `output1` and `output2` name. Its verify launch writes `input_set`, as a
    /// replay's shared inputs are written.
    struct ContextForwardSpec {
        input_set: TensorHandle,
        /// The input each context step's finish got back.
        finished: std::sync::Arc<std::sync::Mutex<Vec<TensorHandle>>>,
        after_submits: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        /// Takes a verify step fed from the context step in flight.
        feeds_from_context: bool,
        /// Each launch behind a context step: its row map, the context step's
        /// launched rows and the accepted counts its feed staged.
        behind_context: std::sync::Arc<std::sync::Mutex<Vec<ContextFeedSeen>>>,
        /// Each retired context step's row count, `None` for a failed one.
        context_retires: std::sync::Arc<std::sync::Mutex<Vec<Option<usize>>>>,
    }

    /// What [`ContextForwardSpec`] saw of a launch behind a context step.
    type ContextFeedSeen = (Vec<i64>, usize, Vec<TensorHandle>);

    impl ContextForwardSpec {
        fn new(input_set: TensorHandle, feeds_from_context: bool) -> Self {
            Self {
                input_set,
                finished: std::sync::Arc::default(),
                after_submits: std::sync::Arc::default(),
                feeds_from_context,
                behind_context: std::sync::Arc::default(),
                context_retires: std::sync::Arc::default(),
            }
        }
    }

    impl crate::spec_runtime::SpecContextForward for ContextForwardSpec {
        fn submit(
            &mut self,
            inputs: &engine_spec_step::SpecStepInputs,
            _: &ReadyBatch,
            rt: &mut dyn RuntimeBridge,
            _: &mut crate::spec_runtime::ContextStaging,
        ) -> Result<crate::spec_runtime::ContextSubmit, engine_spec_step::SpecStepError> {
            let rows = vec![0_i64; inputs.batch_size];
            let own = rt.upload_to_gpu(
                "context_input",
                crate::graph_input_stager::as_bytes(&rows),
                &[i64::try_from(rows.len()).unwrap()],
                Dtype::Int64,
            );
            let mut map = rt.create_input_map(1);
            rt.wire_slot(&mut map, 0, &own);
            let forward = rt.execute_model_async_with(&ModelHandle::test_sentinel(7000), &mut map);
            Ok(crate::spec_runtime::ContextSubmit {
                forward,
                keep: Box::new((own, map)),
                rows: inputs.batch_size,
            })
        }

        fn after_submit(
            &mut self,
            _: &mut dyn RuntimeBridge,
            _: &mut TensorMapHandle,
            _: &mut (dyn std::any::Any + Send),
        ) {
            self.after_submits
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }

        fn finish(
            &mut self,
            keep: Box<dyn std::any::Any + Send>,
            _: &mut engine_spec_step::SpecStepOutputs,
        ) -> Result<(), engine_spec_step::SpecStepError> {
            let (own, _map) = *keep
                .downcast::<(TensorHandle, TensorMapHandle)>()
                .expect("the step's own inputs");
            self.finished.lock().unwrap().push(own);
            Ok(())
        }
    }

    impl crate::spec_runtime::RuntimeSpecStepExecutor for ContextForwardSpec {
        fn overlap_capable(&self) -> bool {
            true
        }

        fn context_forward(&mut self) -> Option<&mut dyn crate::spec_runtime::SpecContextForward> {
            Some(self)
        }

        fn feeds_verify_from_context_steps(&self) -> bool {
            self.feeds_from_context
        }

        fn launch_overlap_behind_context(
            &mut self,
            inputs: &engine_spec_step::SpecStepInputs,
            batch: &ReadyBatch,
            rt: &mut dyn RuntimeBridge,
            helpers: &crate::spec_runtime::SpecOverlapHelpers<'_>,
            context: crate::spec_runtime::ContextFeed<'_>,
            prev_to_curr: &[i64],
        ) -> Result<Box<dyn std::any::Any + Send>, engine_spec_step::SpecStepError> {
            let rows = crate::spec_runtime::SpecPredecessor::view(&context).launched_rows;
            self.behind_context.lock().unwrap().push((
                prev_to_curr.to_vec(),
                rows,
                context.into_keepalive(),
            ));
            self.launch_overlap_with(inputs, batch, rt, helpers, None, prev_to_curr)
                .map(|(inflight, _)| inflight)
        }

        fn context_step_retired(&mut self, outputs: Option<&engine_spec_step::SpecStepOutputs>) {
            self.context_retires
                .lock()
                .unwrap()
                .push(outputs.map(|o| o.next_tokens.len()));
        }

        fn set_handles(
            &mut self,
            _: engine_core::CompiledModelHandle,
            _: ModelHandle,
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) {
        }

        fn execute_step(
            &mut self,
            inputs: &engine_spec_step::SpecStepInputs,
            batch: &ReadyBatch,
            rt: &mut dyn RuntimeBridge,
        ) -> Result<engine_spec_step::SpecStepOutputs, engine_spec_step::SpecStepError> {
            assert_eq!(inputs.k, 0, "only context steps run synchronously here");
            crate::spec_context_overlap::run_context_step(
                self,
                inputs,
                batch,
                rt,
                &mut crate::spec_runtime::ContextStaging::default(),
            )
        }

        fn launch_overlap_with(
            &mut self,
            inputs: &engine_spec_step::SpecStepInputs,
            batch: &ReadyBatch,
            rt: &mut dyn RuntimeBridge,
            _: &crate::spec_runtime::SpecOverlapHelpers<'_>,
            _: Option<&(dyn std::any::Any + Send)>,
            _: &[i64],
        ) -> Result<(Box<dyn std::any::Any + Send>, bool), engine_spec_step::SpecStepError>
        {
            assert!(
                inputs.k > 0,
                "a context step launches on the executor's path"
            );
            let tokens = vec![0_i64; batch.batch_size()];
            rt.copy_to_tensor(
                &self.input_set,
                crate::graph_input_stager::as_bytes(&tokens),
            );
            Ok((
                Box::new(ChainedStep {
                    inputs: inputs.clone(),
                    outputs: engine_spec_step::SpecStepOutputs {
                        num_accepted: smallvec![0; batch.batch_size()],
                        next_tokens: smallvec![0; batch.batch_size()],
                        next_draft_tokens: (0..batch.batch_size())
                            .map(|_| smallvec![0; inputs.next_k])
                            .collect(),
                        next_draft_scores: None,
                        verify_lengths: None,
                        replayed_captured: false,
                    },
                }),
                false,
            ))
        }

        fn retire_overlap(
            &mut self,
            _: &mut dyn RuntimeBridge,
            inflight: Box<dyn std::any::Any + Send>,
        ) -> Result<
            (
                engine_spec_step::SpecStepOutputs,
                engine_spec_step::SpecStepInputs,
            ),
            engine_spec_step::SpecStepError,
        > {
            let step = inflight
                .downcast::<ChainedStep>()
                .map_err(|_| engine_spec_step::SpecStepError::BackendUnavailable)?;
            Ok((step.outputs, step.inputs))
        }

        fn warmup_spec_capture(
            &mut self,
            _: &mut dyn RuntimeBridge,
            _: &ReadyBatch,
            _: usize,
        ) -> WarmupCapture {
            WarmupCapture::Refused
        }

        fn spec_captured_count(&self) -> usize {
            0
        }
    }

    /// A context step of an adapter with a `context_forward` launches behind
    /// the verify step in flight without writing that step's inputs, returns
    /// before its submission settles, holds its own inputs until it retires,
    /// and retires with the synchronous step's tokens and drafts.
    #[test]
    fn a_context_step_launches_behind_the_step_in_flight_on_inputs_of_its_own() {
        // The engine loop runs launches on a 16 MiB stack; a debug launch
        // outgrows a test thread's default 2 MiB.
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(context_step_behind_a_verify_step)
            .unwrap()
            .join()
            .unwrap();
    }

    fn context_step_behind_a_verify_step() {
        use std::sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering::SeqCst},
        };

        use engine_core::{Executor as _, test_util::FakeTensorMeta};

        let config = Config {
            overlap_enabled: true,
            overlap_update_cache_lengths_mef_path: "/fake/cache".into(),
            overlap_realize_drafts_mef_path: "/fake/drafts".into(),
            overlap_realize_spec_tokens_mef_path: "/fake/tokens".into(),
            overlap_spec_realize_inplace_mef_path: "/fake/inplace".into(),
            spec: engine_core::SpecDecodeConfig {
                enabled: true,
                k: 3,
                ..engine_core::SpecDecodeConfig::default()
            },
            ..Config::default()
        };
        let mut rt = engine_core::test_util::FakeBridge::new()
            .with_execute_recording()
            .with_host_pad_copies();
        let mut ex = Executor::new(&config, &ModelParams::default());
        ex.overlap = OverlapGpuState::new(&config, &mut rt).expect("helpers");
        let input_set = rt.alloc_gpu_tensor("input_set", &[1], Dtype::Int64);
        let input_set_id = rt.sentinel_id_of(&input_set);
        let finished = Arc::new(Mutex::new(Vec::new()));
        let after_submits = Arc::new(AtomicUsize::new(0));
        let mut adapter = ContextForwardSpec::new(input_set, false);
        adapter.finished = Arc::clone(&finished);
        adapter.after_submits = Arc::clone(&after_submits);
        ex.set_max_spec_executor(adapter);
        // Two context rows: next tokens 900 and 901, drafts 0, 1, 2 each.
        // A context step's graph reports no accepted drafts per row.
        for (name, values) in [
            ("output0", vec![0_i64, 0]),
            ("output1", vec![900, 901]),
            ("output2", vec![0, 1, 2, 0, 1, 2]),
        ] {
            let tensor = rt.alloc_gpu_tensor(name, &[values.len() as i64], Dtype::Int64);
            let id = rt.sentinel_id_of(&tensor).unwrap();
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype: Dtype::Int64,
                    num_elements: values.len(),
                    data: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
                },
            );
            rt.set_map_lookup(name, id);
        }
        let context_batch = || {
            let mut batch = prefill_batch(2, false, 3);
            for (seq, id) in batch.sequences.iter_mut().zip([2, 3]) {
                seq.id = RequestId(id);
            }
            batch
        };

        let verify = ex
            .launch(&mut rt, decode_rows_with_drafts(&[1], 3), None)
            .expect("a verify step launches");
        assert!(
            verify.inputs_released(),
            "a verify launch submits every kernel"
        );
        assert!(ex.launches_prefill_async(&context_batch()));
        let writes_before = rt.copy_to_tensor_calls().len();
        let order_before = rt.execution_order().len();
        let mut context = ex
            .launch(&mut rt, context_batch(), Some(&verify))
            .expect("the context step launches behind the verify step");
        assert!(!context.is_synchronous() && context.inputs_released());
        assert!(
            rt.copy_to_tensor_calls()[writes_before..]
                .iter()
                .all(|write| write.tensor_id != input_set_id),
            "the context step wrote the step in flight's inputs"
        );
        assert_eq!(
            rt.execution_order()[order_before..],
            ["execute"],
            "the launch returns before the forward's submission settles"
        );
        assert_eq!(after_submits.load(SeqCst), 0);

        // The verify step commits without waiting for the context step's
        // submission, which settles once it has.
        ex.retire(&mut rt, verify).expect("the verify step retires");
        assert!(
            !rt.execution_order()[order_before..].contains(&"await"),
            "the verify step's retire left the context step unsettled"
        );
        let settle_before = rt.execution_order().len();
        ex.sample_after_masks(&mut rt, &mut context)
            .expect("the context step settles");
        assert_eq!(
            rt.execution_order()[settle_before..],
            ["await", "record"],
            "the settle awaits the submission, then records the readback's event"
        );
        assert_eq!(after_submits.load(SeqCst), 1);
        ex.sample_after_masks(&mut rt, &mut context)
            .expect("a settled step settles once");
        assert_eq!(rt.execution_order().len(), settle_before + 2);
        assert!(
            finished.lock().unwrap().is_empty(),
            "inputs released before retire"
        );

        let launched = ex
            .retire(&mut rt, context)
            .expect("the context step retires");
        let own = std::mem::take(&mut *finished.lock().unwrap());
        assert_eq!(own.len(), 1);
        assert_eq!(
            rt.sentinel_id_of(&own[0]),
            rt.upload_to_gpu_calls().last().unwrap().tensor_id,
            "finish got back the context step's own inputs"
        );
        let synchronous = ex.run_fused_step(context_batch(), 0, &mut rt);
        let tokens = |r: &ExecutionResult| -> Vec<Vec<Option<i64>>> {
            r.sampled_tokens
                .iter()
                .map(|row| row.iter().map(|t| t.get()).collect())
                .collect()
        };
        assert_eq!(tokens(&launched), [[Some(900)], [Some(901)]]);
        assert_eq!(tokens(&launched), tokens(&synchronous));
        assert_eq!(
            launched.spec_next_draft_tokens,
            synchronous.spec_next_draft_tokens
        );
    }

    /// The executor over [`ContextForwardSpec`] with the overlap helpers and a
    /// launch gate measured at 1 GiB, whose context steps commit tokens 900
    /// and 901.
    fn gated_executor(rt: &mut engine_core::test_util::FakeBridge) -> Executor {
        use engine_core::test_util::FakeTensorMeta;

        let config = Config {
            overlap_enabled: true,
            overlap_update_cache_lengths_mef_path: "/fake/cache".into(),
            overlap_realize_drafts_mef_path: "/fake/drafts".into(),
            overlap_realize_spec_tokens_mef_path: "/fake/tokens".into(),
            overlap_spec_realize_inplace_mef_path: "/fake/inplace".into(),
            spec: engine_core::SpecDecodeConfig {
                enabled: true,
                k: 3,
                ..engine_core::SpecDecodeConfig::default()
            },
            ..Config::default()
        };
        let mut ex = Executor::new(&config, &ModelParams::default());
        ex.overlap = OverlapGpuState::new(&config, rt).expect("helpers");
        let input_set = rt.alloc_gpu_tensor("input_set", &[1], Dtype::Int64);
        ex.set_max_spec_executor(ContextForwardSpec::new(input_set, false));
        for (name, values) in [
            ("output0", vec![0_i64, 0]),
            ("output1", vec![900, 901]),
            ("output2", vec![0; 6]),
        ] {
            let tensor = rt.alloc_gpu_tensor(name, &[values.len() as i64], Dtype::Int64);
            let id = rt.sentinel_id_of(&tensor).unwrap();
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype: Dtype::Int64,
                    num_elements: values.len(),
                    data: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
                },
            );
            rt.set_map_lookup(name, id);
        }
        ex.launch_gate.need(Some(vec![1 << 30]));
        ex
    }

    /// A context step of the two requests `ids`.
    fn context_rows(ids: [u64; 2]) -> ReadyBatch {
        let mut batch = prefill_batch(2, false, 3);
        for (seq, id) in batch.sequences.iter_mut().zip(ids) {
            seq.id = RequestId(id);
        }
        batch
    }

    /// Free device memory that holds the gate's need, and memory that does
    /// not.
    const ROOMY: (usize, usize) = (80 << 30, 60 << 30);
    const SHORT: (usize, usize) = (80 << 30, 256 << 20);

    /// A context step behind a step in flight passes the launch gate: it
    /// syncs the devices only when the device is short of the widest launch's
    /// need, and reads free memory only once the step in flight has settled.
    /// One with nothing in flight launches without the gate.
    #[test]
    fn a_context_step_behind_a_step_in_flight_syncs_only_when_short() {
        use engine_core::Executor as _;

        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(|| {
                let mut rt = engine_core::test_util::FakeBridge::new()
                    .with_execute_recording()
                    .with_host_pad_copies();
                let mut ex = gated_executor(&mut rt);
                rt.set_device_memory(vec![SHORT]);
                let first = ex.launch(&mut rt, context_rows([2, 3]), None).unwrap();
                assert_eq!(rt.synchronize_devices_calls(), 0, "nothing in flight");
                for (memory, syncs) in [(SHORT, 1), (ROOMY, 0)] {
                    rt.set_device_memory(vec![memory]);
                    let before = rt.synchronize_devices_calls();
                    let order = rt.execution_order().len();
                    let second = ex
                        .launch(&mut rt, context_rows([4, 5]), Some(&first))
                        .expect("a context step launches behind one in flight");
                    assert!(!second.is_synchronous());
                    assert_eq!(rt.synchronize_devices_calls() - before, syncs, "{memory:?}");
                    if syncs > 0 {
                        let settled = rt.execution_order()[order..]
                            .iter()
                            .position(|&op| op == "await")
                            .expect("the launch settles the step in flight");
                        assert!(
                            rt.device_sync_positions()
                                .last()
                                .is_some_and(|&at| at > order + settled),
                            "the gate syncs after the step in flight settles: {:?}",
                            &rt.execution_order()[order..]
                        );
                    }
                    ex.retire(&mut rt, second).expect("it retires");
                }
                ex.retire(&mut rt, first).expect("the first retires");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    /// A verify step behind a context step in flight passes the launch gate
    /// too: replayed or eager, it allocates from the room the context step's
    /// transients draw on.
    #[test]
    fn a_verify_step_behind_a_context_step_syncs_only_when_short() {
        use engine_core::Executor as _;

        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(|| {
                let mut rt = engine_core::test_util::FakeBridge::new()
                    .with_execute_recording()
                    .with_host_pad_copies();
                let mut ex = gated_executor(&mut rt);
                let context = ex.launch(&mut rt, context_rows([2, 3]), None).unwrap();
                for (memory, syncs) in [(ROOMY, 0), (SHORT, 1)] {
                    rt.set_device_memory(vec![memory]);
                    let before = rt.synchronize_devices_calls();
                    let verify = ex
                        .launch(&mut rt, decode_rows_with_drafts(&[1], 3), Some(&context))
                        .expect("a verify step launches behind the context step");
                    assert!(!verify.is_synchronous());
                    assert_eq!(rt.synchronize_devices_calls() - before, syncs, "{memory:?}");
                    ex.retire(&mut rt, verify).expect("it retires");
                }
                ex.retire(&mut rt, context)
                    .expect("the context step retires");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    /// With an adapter that takes the feed, a verify step that carries a row
    /// of the context step in flight launches fed from it: the adapter gets
    /// the row map from the context step's rows and an accepted count of -1
    /// per launched row, and the context step's retire hands it what that step
    /// committed. Without the feed the executor reports none, and the launch
    /// is refused as before: the scheduler never builds that step.
    #[test]
    fn a_verify_step_sharing_a_row_with_a_context_step_is_fed_from_it() {
        use engine_core::Executor as _;

        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(|| {
                for feeds in [true, false] {
                    let mut rt = engine_core::test_util::FakeBridge::new()
                        .with_execute_recording()
                        .with_host_pad_copies();
                    let mut ex = gated_executor(&mut rt);
                    let input_set = rt.alloc_gpu_tensor("input_set", &[1], Dtype::Int64);
                    let adapter = ContextForwardSpec::new(input_set, feeds);
                    let behind = std::sync::Arc::clone(&adapter.behind_context);
                    let retires = std::sync::Arc::clone(&adapter.context_retires);
                    ex.set_max_spec_executor(adapter);
                    rt.set_device_memory(vec![ROOMY]);
                    assert_eq!(ex.spec_verify_feeds_from_context_steps(), feeds);
                    let context = ex.launch(&mut rt, context_rows([2, 3]), None).unwrap();
                    // Request 3 finished its prompt and joins; 1 was decoding.
                    let verify =
                        ex.launch(&mut rt, decode_rows_with_drafts(&[1, 3], 3), Some(&context));
                    if feeds {
                        let verify = verify.expect("the verify step launches fed");
                        assert!(!verify.is_synchronous());
                        {
                            let behind = behind.lock().unwrap();
                            let (map, rows, accepted) = &behind[0];
                            assert_eq!(map, &[2, 1], "2 is not in the step; 3 is row 1");
                            assert_eq!(*rows, 2);
                            let id = rt.sentinel_id_of(&accepted[0]).expect("staged");
                            let staged: Vec<i64> = rt
                                .device_bytes_id(id)
                                .as_chunks::<8>()
                                .0
                                .iter()
                                .map(|c| i64::from_ne_bytes(*c))
                                .collect();
                            assert_eq!(staged, [-1, -1]);
                        }
                        ex.retire(&mut rt, context)
                            .expect("the context step retires");
                        ex.retire(&mut rt, verify).expect("the verify step retires");
                    } else {
                        assert!(verify.is_err(), "a shared row cannot run synchronously");
                        assert!(behind.lock().unwrap().is_empty());
                        ex.retire(&mut rt, context)
                            .expect("the context step retires");
                    }
                    assert_eq!(*retires.lock().unwrap(), [Some(2)]);
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }

    /// A mixed verify step rides the spec-overlap chain only when the adapter
    /// armed the mixed feed: with the flag and the feed in place, the adapter's
    /// answer alone decides.
    #[test]
    fn a_mixed_step_rides_the_chain_only_when_the_adapter_arms_it() {
        let config = Config {
            overlap_enabled: true,
            overlap_mixed_batches: true,
            overlap_update_cache_lengths_mef_path: "/fake/cache".into(),
            overlap_realize_drafts_mef_path: "/fake/drafts".into(),
            overlap_realize_spec_tokens_mef_path: "/fake/tokens".into(),
            overlap_spec_realize_inplace_mef_path: "/fake/inplace".into(),
            overlap_spec_realize_mixed_inplace_mef_path: "/fake/mixed".into(),
            spec: engine_core::SpecDecodeConfig {
                enabled: true,
                k: 3,
                ..engine_core::SpecDecodeConfig::default()
            },
            ..Config::default()
        };
        let mut rt = engine_core::test_util::FakeBridge::new();
        let mut ex = Executor::new(&config, &ModelParams::default());
        ex.overlap = OverlapGpuState::new(&config, &mut rt).expect("helpers");
        ex.overlap
            .as_mut()
            .expect("overlap state")
            .load_mixed_spec_feed(&config, &mut rt)
            .expect("the mixed feed loads");

        let mut mixed = decode_batch(2, true, 3);
        mixed.sequences[1].is_prefilling = true;
        assert!(mixed.is_mixed(), "the fixture is a mixed batch");
        let adapter = |takes_mixed| ChainingSpec {
            chained: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
            takes_mixed,
            replays: false,
        };
        ex.set_max_spec_executor(adapter(false));
        assert!(
            ex.spec_overlap_capable(),
            "every decode-feed helper is in place and the adapter takes the chain"
        );
        assert!(
            !ex.spec_overlap_takes_mixed_batches(),
            "an adapter that never armed the feed keeps a mixed step off the chain, \
             whatever the boot flags say"
        );
        assert!(!rides_the_spec_overlap_chain(
            &mixed,
            ex.spec_overlap_takes_mixed_batches()
        ));
        ex.set_max_spec_executor(adapter(true));
        assert!(ex.spec_overlap_takes_mixed_batches());
        assert!(rides_the_spec_overlap_chain(
            &mixed,
            ex.spec_overlap_takes_mixed_batches()
        ));
    }

    /// A verify step routes each row's drafts through the target as well as
    /// its anchor, which the hardware tally showed: K + 1 tokens a decode row.
    #[test]
    fn a_verify_steps_routed_tokens_include_its_drafts() {
        let mix = |p: usize, d: usize, k: usize| engine_core::eplb::BatchMix {
            prefill_tokens: p as u64,
            decode_tokens: d as u64,
            draft_tokens: k as u64,
            padding_tokens: 0,
        };
        let verify = decode_batch(2, true, 7);
        assert_eq!(
            routed_token_mix(&verify),
            mix(0, verify.decode_token_count(), 2 * 7)
        );
        let plain = decode_batch(2, false, 0);
        assert_eq!(
            routed_token_mix(&plain),
            mix(0, plain.decode_token_count(), 0)
        );
        let context = prefill_batch(2, false, 0);
        assert_eq!(
            routed_token_mix(&context),
            mix(
                context.prefill_token_count(),
                context.decode_token_count(),
                0
            )
        );
    }

    /// A fused spec step reads the tallies back like a base forward: three
    /// verify steps at a one-step interval fill a two-row window.
    #[test]
    fn a_fused_spec_step_reads_the_expert_load_back() {
        use engine_core::{
            eplb::{
                EplbSpec, ExpertLoadShape, LoadCollector, LoadWindow, RuntimeConfig, StatsFile,
            },
            test_util::FakeTensorMeta,
        };

        let config = Config {
            spec: engine_core::config::SpecDecodeConfig {
                enabled: true,
                k: 3,
                ..engine_core::config::SpecDecodeConfig::default()
            },
            ..Config::default()
        };
        let model = ModelParams {
            kv_cache_configs: smallvec![engine_core::KVCacheConfig::default()],
            ..ModelParams::default()
        };
        let mut ex = Executor::new(&config, &model);
        ex.set_max_spec_executor(AcceptingSpec);
        let mut rt = engine_core::test_util::FakeBridge::new();

        // One GPU, one MoE layer of two experts, top-1.
        let spec = EplbSpec::parse(
            &serde_json::json!({
                "format": "mach-eplb-spec", "version": 1, "mef_sha256": "h",
                "export": {"redundant_experts_per_gpu": 0},
                "ep_size": 1, "redundant_experts_per_gpu": 0, "slots_per_gpu": 2,
                "max_replicas": 1, "counters": true, "num_layers": 1,
                "moe_layer_indices": [0], "num_logical_experts": 2,
                "num_experts_per_token": 1,
            })
            .to_string(),
        )
        .unwrap();
        let shape = spec.expert_load_shape().unwrap();
        assert_eq!(
            shape,
            ExpertLoadShape {
                rows: 1,
                slots_per_gpu: 2
            }
        );
        let dir = std::env::temp_dir().join(format!("eplb-spec-step-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let stats_path = dir.join("stats.json");
        let _ = std::fs::remove_file(&stats_path);
        let mut runtime = RuntimeConfig {
            window_steps: 2,
            interval_steps: 2,
            stat_interval_steps: 1,
            ..RuntimeConfig::default()
        };
        runtime.debug.dump_stats_path = Some(stats_path.clone());

        let tally = rt.alloc_zeroed_gpu_tensor_on("tally", &shape.dims(), Dtype::Uint64, 0);
        let tally_id = rt.alloc_calls()[0].id;
        ex.ep_handshake = Some(crate::ep_init::EpHandshake {
            atomic_counters: Vec::new(),
            pointer_tables: smallvec::SmallVec::new(),
            expert_load: vec![tally],
        });
        ex.expert_load_sampler = Some(crate::expert_load_sampler::ExpertLoadSampler::new(
            1,
            shape,
            LoadCollector::spawn(LoadWindow::new(&spec, &runtime).unwrap()),
        ));

        // Each verify step routes 2 anchors and 2 x 3 drafts: 8 tokens.
        for n in [0u64, 1, 2] {
            rt.set_tensor_meta(
                tally_id,
                FakeTensorMeta {
                    dtype: Dtype::Uint64,
                    num_elements: 2,
                    data: [3 * n, 5 * n]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                },
            );
            engine_core::Executor::execute(&mut ex, &mut rt, decode_batch(2, true, 3));
        }
        drop(ex);
        let stats = StatsFile::read(&stats_path).expect("the spec steps filled the window");
        assert_eq!(stats.load, [vec![6, 10]]);
        assert_eq!(stats.total_routed_tokens, 16);
        assert_eq!(stats.non_draft_tokens, Some(4));
        assert_eq!(stats.draft_candidate_tokens, Some(12));
    }

    /// A mixed verify step counts only its decode rows' accepts; a decode verify is not one.
    #[test]
    fn a_mixed_verify_step_counts_decode_rows_only() {
        let config = Config {
            spec: engine_core::config::SpecDecodeConfig {
                enabled: true,
                k: 3,
                ..engine_core::config::SpecDecodeConfig::default()
            },
            ..Config::default()
        };
        let model = ModelParams {
            kv_cache_configs: smallvec![engine_core::KVCacheConfig::default()],
            ..ModelParams::default()
        };
        let mut ex = Executor::new(&config, &model);
        ex.set_max_spec_executor(AcceptingSpec);
        let mut rt = engine_core::test_util::FakeBridge::new();

        let mut mixed = decode_batch(3, true, 3);
        mixed.sequences[1].is_prefilling = true;
        ex.run_fused_step(mixed, 3, &mut rt);
        assert_eq!(
            ex.spec_metrics.committed_rows, 2,
            "the prompt row is left out"
        );
        assert_eq!(ex.spec_metrics.accepted_draft_tokens, 6);
        assert_eq!(ex.spec_metrics.mixed_verify_batches, 1);

        ex.run_fused_step(decode_batch(2, true, 3), 3, &mut rt);
        assert_eq!(ex.spec_metrics.committed_rows, 4);
        assert_eq!(ex.spec_metrics.mixed_verify_batches, 1);
    }

    /// A chained mixed verify step's retire records what the fused path records.
    #[test]
    fn a_chained_mixed_step_retires_with_decode_rows_only() {
        use engine_core::Executor as _;

        let config = Config {
            overlap_enabled: true,
            overlap_mixed_batches: true,
            overlap_update_cache_lengths_mef_path: "/fake/cache".into(),
            overlap_realize_drafts_mef_path: "/fake/drafts".into(),
            overlap_realize_spec_tokens_mef_path: "/fake/tokens".into(),
            overlap_spec_realize_inplace_mef_path: "/fake/inplace".into(),
            overlap_spec_realize_mixed_inplace_mef_path: "/fake/mixed".into(),
            spec: engine_core::SpecDecodeConfig {
                enabled: true,
                k: 3,
                ..engine_core::SpecDecodeConfig::default()
            },
            ..Config::default()
        };
        let mut rt = engine_core::test_util::FakeBridge::new();
        let mut ex = Executor::new(&config, &ModelParams::default());
        ex.overlap = OverlapGpuState::new(&config, &mut rt).expect("helpers");
        ex.overlap
            .as_mut()
            .expect("overlap state")
            .load_mixed_spec_feed(&config, &mut rt)
            .expect("the mixed feed loads");
        ex.set_max_spec_executor(ChainingSpec {
            chained: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
            takes_mixed: true,
            replays: false,
        });

        let mut mixed = decode_batch(3, true, 3);
        mixed.sequences[0].is_prefilling = true;
        let launched = ex
            .launch(&mut rt, mixed, None)
            .expect("the mixed step launches on the chain");
        ex.retire(&mut rt, launched)
            .expect("the mixed step retires");
        assert_eq!(ex.spec_metrics.mixed_verify_batches, 1);
        assert_eq!(
            ex.spec_metrics.committed_rows, 2,
            "the prompt row is left out"
        );
    }

    /// A mixed step through the chain route opens no timing bracket: the
    /// bracket predicate at the chain launch excludes mixed batches, so an
    /// armed feed records no event for them.
    #[test]
    fn a_mixed_overlap_step_records_no_feed_events() {
        use engine_core::Executor as _;

        let config = Config {
            overlap_enabled: true,
            overlap_mixed_batches: true,
            overlap_update_cache_lengths_mef_path: "/fake/cache".into(),
            overlap_realize_drafts_mef_path: "/fake/drafts".into(),
            overlap_realize_spec_tokens_mef_path: "/fake/tokens".into(),
            overlap_spec_realize_inplace_mef_path: "/fake/inplace".into(),
            overlap_spec_realize_mixed_inplace_mef_path: "/fake/mixed".into(),
            spec: engine_core::SpecDecodeConfig {
                enabled: true,
                k: 3,
                adaptive_widths: Some(vec![1, 3]),
                ..engine_core::SpecDecodeConfig::default()
            },
            ..Config::default()
        };
        let mut rt = engine_core::test_util::FakeBridge::new();
        let mut ex = Executor::new(&config, &ModelParams::default());
        ex.overlap = OverlapGpuState::new(&config, &mut rt).expect("helpers");
        ex.overlap
            .as_mut()
            .expect("overlap state")
            .load_mixed_spec_feed(&config, &mut rt)
            .expect("the mixed feed loads");
        ex.set_max_spec_executor(ChainingSpec {
            chained: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
            takes_mixed: true,
            replays: true,
        });
        seed_timed_cost(&mut ex);
        ex.arm_live_cost_feed(&mut rt);
        let mut mixed = decode_batch(3, true, 3);
        mixed.sequences[0].is_prefilling = true;
        let events_before = rt.recorded_event_ids().len();
        let launched = ex
            .launch(&mut rt, mixed, None)
            .expect("the mixed step launches on the chain");
        assert_eq!(
            rt.recorded_event_ids().len(),
            events_before,
            "a mixed overlap step opens no bracket"
        );
        ex.retire(&mut rt, launched)
            .expect("the mixed step retires");
    }

    /// A spec executor with the adaptive ladder on, whose adapter replays:
    /// the shape the timing feed's tests arm and bracket.
    fn timing_feed_executor(adaptive: bool) -> (Executor, engine_core::test_util::FakeBridge) {
        let mut config = Config {
            spec: engine_core::config::SpecDecodeConfig {
                enabled: true,
                k: 3,
                ..engine_core::config::SpecDecodeConfig::default()
            },
            ..Config::default()
        };
        if adaptive {
            config.spec.adaptive_widths = Some(vec![1, 3]);
        }
        let mut ex = Executor::new(&config, &ModelParams::default());
        ex.set_max_spec_executor(AcceptingSpec);
        if adaptive {
            seed_timed_cost(&mut ex);
        }
        (ex, engine_core::test_util::FakeBridge::new())
    }

    /// The feed arms only against a timed boot cost.
    pub(crate) fn seed_timed_cost(ex: &mut Executor) {
        ex.captured_verify_costs = vec![engine_core::CapturedVerifyCost {
            width: 3,
            rows: 2,
            cache_length: 64,
            step_time_s: Some(0.01),
        }];
    }

    /// A boot that timed no entry leaves the feed unarmed: no timed event is
    /// created and a verify step records none. A refused timed event does
    /// the same, without failing the step.
    #[test]
    fn the_feed_stays_off_without_a_timed_cost_or_a_timed_event() {
        let (mut ex, mut rt) = timing_feed_executor(true);
        ex.captured_verify_costs.clear();
        ex.arm_live_cost_feed(&mut rt);
        ex.run_fused_step(decode_batch(2, true, 3), 3, &mut rt);
        assert!(rt.created_timed_event_ids().is_empty(), "no event created");
        assert!(rt.recorded_event_ids().is_empty(), "no event recorded");

        let (mut ex, mut rt) = timing_feed_executor(true);
        rt.fail_timed_event_create();
        ex.arm_live_cost_feed(&mut rt);
        ex.run_fused_step(decode_batch(2, true, 3), 3, &mut rt);
        assert!(
            rt.recorded_event_ids().is_empty(),
            "a refused event times nothing"
        );
    }

    /// The feed brackets only a captured decode verify step: two timed
    /// events per verify step, none for a context step, a mixed step, a
    /// below-floor step or an unarmed boot.
    #[test]
    fn the_feed_brackets_only_captured_decode_verify_steps() {
        let (mut ex, mut rt) = timing_feed_executor(true);
        ex.arm_live_cost_feed(&mut rt);
        ex.run_fused_step(decode_batch(2, true, 3), 3, &mut rt);
        assert_eq!(
            rt.recorded_event_ids().len(),
            2,
            "a verify step records a start and an end event"
        );

        let (mut ex, mut rt) = timing_feed_executor(true);
        ex.arm_live_cost_feed(&mut rt);
        ex.run_fused_step(prefill_batch(2, false, 0), 0, &mut rt);
        assert!(
            rt.recorded_event_ids().is_empty(),
            "a context step records no events"
        );

        let (mut ex, mut rt) = timing_feed_executor(true);
        ex.arm_live_cost_feed(&mut rt);
        let mut mixed = decode_batch(3, true, 3);
        mixed.sequences[1].is_prefilling = true;
        ex.run_fused_step(mixed, 3, &mut rt);
        assert!(
            rt.recorded_event_ids().is_empty(),
            "a mixed step records no events"
        );

        let (mut ex, mut rt) = timing_feed_executor(true);
        ex.config.adaptive_speculative_min_batch_size = Some(3);
        ex.arm_live_cost_feed(&mut rt);
        let created_before = rt.created_timed_event_ids().len();
        ex.run_fused_step(decode_batch(2, true, 3), 3, &mut rt);
        assert_eq!(
            rt.created_timed_event_ids().len(),
            created_before,
            "a below-floor step creates no event"
        );
        assert!(
            rt.recorded_event_ids().is_empty(),
            "a below-floor step records no event"
        );
        assert!(
            rt.queried_event_ids().is_empty(),
            "a below-floor step polls no event"
        );

        let (mut ex, mut rt) = timing_feed_executor(false);
        ex.run_fused_step(decode_batch(2, true, 3), 3, &mut rt);
        assert!(
            rt.recorded_event_ids().is_empty(),
            "an unarmed boot records no events"
        );
    }

    /// The elapsed time resolves one step late, by polling: the first
    /// verify step's observation rides the second step's result, the feed
    /// never synchronizes its events, and the step's own sync count is
    /// unchanged.
    #[test]
    fn the_feed_resolves_one_step_late_and_never_synchronizes() {
        let (mut ex, mut rt) = timing_feed_executor(true);
        ex.arm_live_cost_feed(&mut rt);
        let first = ex.run_fused_step(decode_batch(2, true, 3), 3, &mut rt);
        assert!(
            first.step_timing.is_none(),
            "the first step's own result carries no observation yet"
        );
        assert!(
            rt.synchronized_event_ids().is_empty(),
            "the feed's events are never synchronized"
        );
        assert_eq!(
            rt.synchronize_devices_calls(),
            0,
            "the step's own sync count is unchanged by the feed"
        );

        rt.set_next_event_elapsed_ms(7.0);
        let second = ex.run_fused_step(decode_batch(2, true, 3), 3, &mut rt);
        let timing = second.step_timing.expect("the first step's observation");
        assert_eq!(timing.width, 3, "the width comes from the step's plan");
        assert_eq!(timing.rows, 2, "the rows the graph ran");
        assert!(timing.captured, "the adapter replayed");
        assert!(
            (timing.seconds - 0.007).abs() < 1e-9,
            "the scripted elapsed"
        );
    }

    /// The synchronous poll follows the step's device work and precedes its
    /// close: a sampled step behind a pending pair starts its bracket first.
    #[test]
    fn the_synchronous_poll_follows_the_steps_device_work() {
        let (mut ex, mut rt) = timing_feed_executor(true);
        ex.arm_live_cost_feed(&mut rt);
        rt.set_events_not_ready();
        for _ in 0..8 {
            ex.run_fused_step(decode_batch(2, true, 3), 3, &mut rt);
        }
        rt.set_events_ready();
        let from = rt.execution_order().len();
        ex.run_fused_step(decode_batch(2, true, 3), 3, &mut rt);
        let feed_calls: Vec<&str> = (rt.execution_order()[from..].iter())
            .copied()
            .filter(|tag| matches!(*tag, "record" | "query"))
            .collect();
        assert_eq!(
            feed_calls,
            ["record", "query", "query", "record"],
            "the start record, the pending pair's queries, then the close"
        );
    }

    /// The adapter boot arms the live cost feed and logs the cost table; a
    /// ladderless boot logs none.
    #[test]
    fn an_adapter_boot_with_the_ladder_arms_the_feed_and_logs_the_table() {
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                boot_targets: Some(vec![(2, 16)]),
                engage: true,
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.config.spec.k = 3;
        ex.config.spec.adaptive_widths = Some(vec![1, 3]);
        let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
            ex.warmup_spec_graph_capture(&mut rt, &kv);
        });
        assert!(
            !engine_core::Executor::captured_verify_costs(&ex).is_empty(),
            "the adapter sweep minted and timed its targets"
        );
        assert!(
            logs.contains("adaptive verify cost table"),
            "the table's headline: {logs}"
        );
        for (width, rows) in engine_core::Executor::captured_verify_costs(&ex)
            .iter()
            .map(|cost| (cost.width, cost.rows))
        {
            assert!(
                logs.contains(&format!("width={width} rows={rows}")),
                "an entry per recorded (width, rows): {logs}"
            );
        }
        let boot_events = rt.recorded_event_ids().len();
        ex.run_fused_step(decode_batch(2, true, 3), 3, &mut rt);
        assert_eq!(
            rt.recorded_event_ids().len() - boot_events,
            2,
            "a verify step after the adapter warmup records a start and an end event"
        );

        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                boot_targets: Some(vec![(2, 16)]),
                engage: true,
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.config.spec.k = 3;
        let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
            ex.warmup_spec_graph_capture(&mut rt, &kv);
        });
        assert!(
            !logs.contains("adaptive verify cost table"),
            "a ladderless boot logs no table: {logs}"
        );
    }

    /// A width run whose warmup engaged by a hit, not a mint, still
    /// records a cost entry: a candidate set that ignores the width
    /// mints one graph and hits for every later rung, and each rung
    /// still needs its price.
    #[test]
    fn an_engaged_hit_rung_still_records_a_cost_entry() {
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                boot_targets: Some(vec![(2, 16)]),
                engage: true,
                hold_shapes: true,
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.config.spec.k = 4;
        ex.config.spec.adaptive_widths = Some(vec![1, 2, 3, 4]);
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        let recorded = engine_core::Executor::captured_verify_costs(&ex);
        for width in [1, 2, 3, 4] {
            assert!(
                recorded.iter().any(|cost| cost.width == width),
                "the hit rung {width} still records a cost entry: {recorded:?}"
            );
        }
        assert_eq!(kv.cache().stats().seated, 0, "every claim is released");
    }

    /// A width whose longest planned capture is refused is left untimed, so
    /// the choice never picks a width whose longer steps would run eager.
    #[test]
    fn a_width_captured_short_of_its_plan_stays_untimed() {
        use CaptureOutcome::{Captured as C, Failed as F};
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                script: Some(std::sync::Arc::new(std::sync::Mutex::new(
                    [C, C, C, F].into_iter().collect(),
                ))),
                ..WarmupRecorder::default()
            },
            8,
            128,
        );
        ex.config.spec.adaptive_widths = Some(vec![1, 2]);
        let room = |_: &dyn RuntimeBridge| usize::MAX;
        let targets = [(2, 64), (2, 96)];
        ex.warmup_adapter_capture_targets(&mut rt, &kv, &from_zero(&[2, 1], &targets), &room);
        let recorded = engine_core::Executor::captured_verify_costs(&ex);
        assert!(
            recorded
                .iter()
                .any(|cost| cost.width == 2 && cost.step_time_s.is_some()),
            "the fully covered width stays timed: {recorded:?}"
        );
        assert!(
            recorded
                .iter()
                .all(|cost| cost.width != 1 || cost.step_time_s.is_none()),
            "the short width is untimed: {recorded:?}"
        );
    }

    /// Widths whose captures land at different cache lengths still time at
    /// one length, so the choice can compare them instead of verifying K.
    #[test]
    fn widths_with_different_capture_lengths_time_at_one_shared_length() {
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                boot_targets_by_width: BTreeMap::from([
                    (7, vec![(8, 96)]),
                    (5, vec![(8, 80)]),
                    (3, vec![(8, 64)]),
                ]),
                boot_run_starts: BTreeMap::from([(7, vec![32]), (5, vec![32]), (3, vec![32])]),
                engage: true,
                ..WarmupRecorder::default()
            },
            8,
            256,
        );
        ex.config.spec.k = 7;
        ex.config.spec.adaptive_widths = Some(vec![3, 5, 7]);
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        let recorded = engine_core::Executor::captured_verify_costs(&ex);
        for width in [3, 5, 7] {
            assert!(
                recorded.iter().any(|cost| cost.width == width),
                "width {width} is timed: {recorded:?}"
            );
        }
        let rows = recorded
            .iter()
            .map(|cost| cost.rows)
            .max()
            .expect("a timed entry");
        let lengths: std::collections::BTreeSet<usize> = recorded
            .iter()
            .filter(|cost| cost.rows == rows)
            .map(|cost| cost.cache_length)
            .collect();
        assert_eq!(
            lengths.len(),
            1,
            "one shared cache length per row count: {recorded:?}"
        );

        let mut controller = engine_sched::adaptive_width::AdaptiveVerifyWidth::new(
            &[3, 5, 7],
            false,
            engine_sched::adaptive_width::AdaptiveVerifyWidthParams::default(),
        );
        controller.set_cost_table(&recorded);
        let inputs = engine_sched::adaptive_width::WidthStepInputs {
            every_row_scored: true,
            replica_rows: smallvec![rows],
            draft_scores: None,
            draft_score_coeffs: None,
            prior_beta: None,
            stored_prefix_lens: None,
        };
        let mut chosen = 0;
        let logs = engine_core::test_logs::captured_logs(tracing::Level::DEBUG, || {
            chosen = controller.next_step_width(&inputs);
        });
        assert!(
            [3, 5, 7].contains(&chosen),
            "the choice is a candidate width: {chosen}"
        );
        for width in [3, 5, 7] {
            assert!(
                logs.contains(&format!("({width}, ")),
                "the choice rates width {width}: {logs}"
            );
        }
    }

    /// A per-row step's timing is keyed by the verify budget the graph
    /// computes (the plan's k), not the K-wide drafts it stages.
    #[test]
    fn a_per_row_step_times_at_its_budget_width() {
        let (mut ex, mut rt) = timing_feed_executor(true);
        ex.arm_live_cost_feed(&mut rt);
        let mut narrowed = decode_batch(2, true, 1);
        narrowed.spec_plan = SpecStepPlan::Verify { k: 1 };
        let (drafts, per_row) = crate::spec_runtime::zeroed_per_row(2, 3);
        narrowed
            .set_spec_draft_tokens(drafts, 3)
            .expect("the narrowed step stages its drafts");
        narrowed
            .set_spec_per_row_verify(per_row.draft_scores, 3, per_row.score_coeffs)
            .expect("the narrowed step stages its per-row verify");
        ex.run_fused_step(narrowed, 1, &mut rt);
        rt.set_next_event_elapsed_ms(7.0);
        let second = ex.run_fused_step(decode_batch(2, true, 3), 3, &mut rt);
        let timing = second.step_timing.expect("the narrowed step's observation");
        assert_eq!(
            timing.width, 1,
            "the verify budget the graph computes, not the staged 3"
        );
        assert_eq!(timing.rows, 2, "the rows the graph ran");
    }

    /// An eager step is tagged captured=false: the adapter's eager branch
    /// leaves the flag false, and the observation carries it.
    #[test]
    fn an_eager_registry_step_is_tagged_not_captured() {
        let (mut ex, mut rt) = timing_feed_executor(true);
        ex.set_max_spec_executor(EagerSpec);
        ex.arm_live_cost_feed(&mut rt);
        ex.run_fused_step(decode_batch(2, true, 3), 3, &mut rt);
        rt.set_next_event_elapsed_ms(1.0);
        let second = ex.run_fused_step(decode_batch(2, true, 3), 3, &mut rt);
        let timing = second.step_timing.expect("the first step's observation");
        assert!(!timing.captured, "the eager branch left the flag false");
    }

    /// The overlap executor and bridge the registry overlap feed's tests
    /// arm: the realize helpers loaded, a chaining adapter that replays, and
    /// the feed armed as the warmup arms it.
    fn overlap_timing_executor() -> (Executor, engine_core::test_util::FakeBridge) {
        let config = Config {
            overlap_enabled: true,
            overlap_update_cache_lengths_mef_path: "/fake/cache".into(),
            overlap_realize_drafts_mef_path: "/fake/drafts".into(),
            overlap_realize_spec_tokens_mef_path: "/fake/tokens".into(),
            overlap_spec_realize_inplace_mef_path: "/fake/inplace".into(),
            spec: engine_core::SpecDecodeConfig {
                enabled: true,
                k: 3,
                adaptive_widths: Some(vec![1, 3]),
                ..engine_core::SpecDecodeConfig::default()
            },
            ..Config::default()
        };
        let mut rt = engine_core::test_util::FakeBridge::new()
            .with_execute_recording()
            .with_host_pad_copies();
        let mut ex = Executor::new(&config, &ModelParams::default());
        ex.overlap = OverlapGpuState::new(&config, &mut rt).expect("helpers");
        ex.set_max_spec_executor(ChainingSpec {
            chained: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
            takes_mixed: false,
            replays: true,
        });
        seed_timed_cost(&mut ex);
        ex.arm_live_cost_feed(&mut rt);
        (ex, rt)
    }

    /// The registry overlap route's bracket closes with the replay answer at
    /// launch, not from the retire's parsed outputs: a fixture whose retire
    /// mimics the production readback constructors (which leave the captured
    /// flag false) still yields captured=true, because the flag came from the
    /// launch. The pair keys the plan's verify budget, not the staged drafts.
    #[test]
    fn the_overlap_bracket_closes_with_the_launch_replay_answer() {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(overlap_bracket_closes_with_the_launch_replay_answer)
            .expect("the big-stack thread spawns")
            .join()
            .expect("the test body does not panic");
    }

    fn overlap_bracket_closes_with_the_launch_replay_answer() {
        use engine_core::Executor as _;

        let (mut ex, mut rt) = overlap_timing_executor();
        let mut narrowed = decode_rows_with_drafts(&[1], 1);
        narrowed.spec_plan = SpecStepPlan::Verify { k: 1 };
        let (drafts, per_row) = crate::spec_runtime::zeroed_per_row(1, 3);
        narrowed
            .set_spec_draft_tokens(drafts, 3)
            .expect("the narrowed step stages its drafts");
        narrowed
            .set_spec_per_row_verify(per_row.draft_scores, 3, per_row.score_coeffs)
            .expect("the narrowed step stages its per-row verify");
        let first = ex
            .launch(&mut rt, narrowed, None)
            .expect("the narrowed verify step launches");
        let second = ex
            .launch(&mut rt, decode_rows_with_drafts(&[2], 3), Some(&first))
            .expect("the second verify step launches");
        ex.retire(&mut rt, first).expect("the first retires");
        let third = ex
            .launch(&mut rt, decode_rows_with_drafts(&[3], 3), Some(&second))
            .expect("the third verify step launches");
        rt.set_next_event_elapsed_ms(5.0);
        let retired_second = ex.retire(&mut rt, second).expect("the second retires");
        let timing = retired_second
            .step_timing
            .expect("the first step's observation, emitted at the next retire");
        assert!(
            timing.captured,
            "the launch's replay answer reached the pair, not the retire's parsed outputs"
        );
        assert_eq!(
            timing.width, 1,
            "the verify budget the graph computes, not the staged 3"
        );
        assert_eq!(timing.rows, 1, "the rows the graph ran");
        ex.retire(&mut rt, third).expect("the third retires");
    }

    /// A saturated overlap sequence loses no samples: readiness false at
    /// every launch (the device still holds earlier steps), true at each
    /// retire, driving the faithful launch(N+1)-before-retire(N) ordering.
    /// The stride's sampled pair resolves at the next step's retire, and the
    /// unsampled steps record and observe nothing.
    #[test]
    fn a_saturated_overlap_sequence_loses_no_samples() {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(saturated_overlap_sequence_loses_no_samples)
            .expect("the big-stack thread spawns")
            .join()
            .expect("the test body does not panic");
    }

    fn saturated_overlap_sequence_loses_no_samples() {
        use engine_core::Executor as _;

        let (mut ex, mut rt) = overlap_timing_executor();
        // The loop's faithful ordering: launch(N+1) runs before retire(N),
        // and the device still holds every launched step at each launch.
        rt.set_events_not_ready();
        let records_before = rt.recorded_timed_event_count();
        let first = ex
            .launch(&mut rt, decode_rows_with_drafts(&[1], 3), None)
            .expect("the first verify step launches");
        let second = ex
            .launch(&mut rt, decode_rows_with_drafts(&[2], 3), Some(&first))
            .expect("the second verify step launches");
        assert_eq!(
            rt.recorded_timed_event_count() - records_before,
            2,
            "only the stride's sampled launch records a pair"
        );
        rt.set_events_ready();
        let retired = ex.retire(&mut rt, first).expect("the first retires");
        assert!(
            retired.step_timing.is_none(),
            "the step's own retire reads nothing"
        );
        rt.set_events_not_ready();
        let third = ex
            .launch(&mut rt, decode_rows_with_drafts(&[3], 3), Some(&second))
            .expect("the third verify step launches");
        rt.set_events_ready();
        rt.set_next_event_elapsed_ms(1.0);
        let retired = ex.retire(&mut rt, second).expect("the second retires");
        let timing = retired
            .step_timing
            .expect("the sampled pair resolves at the next step's retire");
        assert_eq!((timing.width, timing.rows), (3, 1), "the first step's");
        assert!(
            (timing.seconds - 0.001).abs() < 1e-9,
            "the scripted elapsed"
        );
        rt.set_events_not_ready();
        let fourth = ex
            .launch(&mut rt, decode_rows_with_drafts(&[4], 3), Some(&third))
            .expect("the fourth verify step launches");
        rt.set_events_ready();
        for step in vec![third, fourth].into_boxed_slice() {
            let retired = ex.retire(&mut rt, step).expect("the step retires");
            assert!(
                retired.step_timing.is_none(),
                "an unsampled step feeds nothing"
            );
        }
        assert_eq!(
            rt.recorded_timed_event_count() - records_before,
            2,
            "the unsampled launches recorded no pair"
        );
    }

    /// The never-synchronizes invariant holds at the new poll site: across
    /// the overlap launches and retires the feed's events are never
    /// synchronized, and the device sync count is unchanged by the feed.
    #[test]
    fn the_retire_side_poll_never_synchronizes() {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(retire_side_poll_never_synchronizes)
            .expect("the big-stack thread spawns")
            .join()
            .expect("the test body does not panic");
    }

    fn retire_side_poll_never_synchronizes() {
        use engine_core::Executor as _;

        let (mut ex, mut rt) = overlap_timing_executor();
        let first = ex
            .launch(&mut rt, decode_rows_with_drafts(&[1], 3), None)
            .expect("the first verify step launches");
        let second = ex
            .launch(&mut rt, decode_rows_with_drafts(&[2], 3), Some(&first))
            .expect("the second verify step launches");
        assert!(
            rt.synchronized_event_ids().is_empty(),
            "the feed's events are never synchronized"
        );
        ex.retire(&mut rt, first).expect("the first retires");
        let third = ex
            .launch(&mut rt, decode_rows_with_drafts(&[3], 3), Some(&second))
            .expect("the third verify step launches");
        let syncs_before_retire = rt.synchronize_devices_calls();
        rt.set_next_event_elapsed_ms(5.0);
        let retired_second = ex.retire(&mut rt, second).expect("the second retires");
        assert!(
            retired_second.step_timing.is_some(),
            "the retire-side poll resolved the pair"
        );
        assert!(
            rt.synchronized_event_ids().is_empty(),
            "the retire-side poll never synchronizes the feed's events"
        );
        assert_eq!(
            rt.synchronize_devices_calls(),
            syncs_before_retire,
            "the retire-side poll adds no device sync"
        );
        ex.retire(&mut rt, third).expect("the third retires");
        assert!(
            rt.synchronized_event_ids().is_empty(),
            "no path through the feed synchronizes"
        );
    }

    /// A failed overlap launch abandons its open bracket instead of closing
    /// it: the step keeps its stride slot, and the pair after it still
    /// resolves and observes, so a failed launch cannot wedge the feed.
    #[test]
    fn a_failed_overlap_launch_leaves_the_feed_observable() {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(failed_overlap_launch_leaves_the_feed_observable)
            .expect("the big-stack thread spawns")
            .join()
            .expect("the test body does not panic");
    }

    fn failed_overlap_launch_leaves_the_feed_observable() {
        use engine_core::Executor as _;

        let (mut ex, mut rt) = overlap_timing_executor();
        ex.set_max_spec_executor(RefusingSpec);
        let failed = ex
            .launch(&mut rt, decode_rows_with_drafts(&[1], 3), None)
            .expect("the failed launch falls back to a synchronous step");
        ex.retire(&mut rt, failed)
            .expect("the fallback step retires");

        ex.set_max_spec_executor(ChainingSpec {
            chained: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
            takes_mixed: false,
            replays: true,
        });
        let first = ex
            .launch(&mut rt, decode_rows_with_drafts(&[2], 3), None)
            .expect("the next verify step launches");
        let second = ex
            .launch(&mut rt, decode_rows_with_drafts(&[3], 3), Some(&first))
            .expect("the step after it launches");
        rt.set_next_event_elapsed_ms(5.0);
        let retired_first = ex.retire(&mut rt, first).expect("the first retires");
        let timing = retired_first
            .step_timing
            .expect("the pair after the failed launch still resolves");
        assert!(
            !timing.captured,
            "the observation is the fallback step's own eager sample"
        );
        let retired_second = ex.retire(&mut rt, second).expect("the second retires");
        assert!(
            retired_second.step_timing.is_none(),
            "the unsampled step after it feeds nothing"
        );
    }

    /// An inert step on the overlap chain skips the feed at both ends: its
    /// launch brackets nothing, its retire polls and observes nothing, and
    /// the real pair lands at a later real retire with the real rows.
    #[test]
    fn an_inert_overlap_step_skips_the_step_timing_feed() {
        std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(inert_overlap_step_skips_the_step_timing_feed)
            .expect("the big-stack thread spawns")
            .join()
            .expect("the test body does not panic");
    }

    fn inert_overlap_step_skips_the_step_timing_feed() {
        use engine_core::Executor as _;

        let (mut ex, mut rt) = overlap_timing_executor();
        let first = ex
            .launch(&mut rt, decode_rows_with_drafts(&[1, 4], 3), None)
            .expect("the first verify step launches");
        let mut probe = decode_rows_with_drafts(&[2], 3);
        probe.inert = true;
        let events_before_probe = rt.recorded_event_ids().len();
        let probe = ex
            .launch(&mut rt, probe, Some(&first))
            .expect("the inert step launches on the chain");
        assert_eq!(
            rt.recorded_event_ids().len(),
            events_before_probe,
            "the inert launch records no feed events"
        );
        let retired_first = ex.retire(&mut rt, first).expect("the first retires");
        assert!(
            retired_first.step_timing.is_none(),
            "the step's own retire reads nothing"
        );
        let events_before_second = rt.recorded_event_ids().len();
        let second = ex
            .launch(&mut rt, decode_rows_with_drafts(&[3, 5], 3), Some(&probe))
            .expect("the real step after the inert one launches");
        assert_eq!(
            rt.recorded_event_ids().len(),
            events_before_second,
            "an unsampled real step records no feed events"
        );
        let retired_probe = ex.retire(&mut rt, probe).expect("the inert step retires");
        assert!(
            retired_probe.step_timing.is_none(),
            "the inert retire observes nothing"
        );
        let third = ex
            .launch(&mut rt, decode_rows_with_drafts(&[6], 3), Some(&second))
            .expect("the next real step launches");
        rt.set_next_event_elapsed_ms(5.0);
        let retired_second = ex.retire(&mut rt, second).expect("the second retires");
        let timing = retired_second
            .step_timing
            .expect("the first step's sample, at a later real retire");
        assert_eq!(timing.width, 3, "the real step's plan width");
        assert_eq!(
            timing.rows, 2,
            "the real step's rows, not the probe's single row"
        );
        assert!(timing.captured, "the adapter replayed");
        assert!(
            (timing.seconds - 0.005).abs() < 1e-9,
            "the scripted elapsed"
        );
        ex.retire(&mut rt, third).expect("the third retires");
    }

    /// A config with spec, the mixed verify flag and `algorithm`.
    fn mixed_verify_config(algorithm: engine_core::SpecAlgorithm) -> Config {
        let mut config = Config {
            enable_spec_decode_mixed_batches: true,
            ..Config::default()
        };
        config.spec.enabled = true;
        config.spec.algorithm = algorithm;
        config
    }

    /// Mixed verify selects an adapter that takes prompt rows.
    #[test]
    fn a_mixed_verify_boot_selects_an_adapter_that_takes_prompt_rows() {
        use engine_core::SpecAlgorithm;

        let taking = ModelParams {
            name: "fixture/generic-mtp".into(),
            spec_mixed_verify: &[SpecAlgorithm::Mtp],
            mtp_drafter: engine_core::model_registry::MtpDrafter::Generic,
            ..ModelParams::default()
        };
        let ex = Executor::new(&mixed_verify_config(SpecAlgorithm::Mtp), &taking);
        assert_eq!(ex.spec_adapter_to_load(), Ok(Some(SpecAdapter::GemmaMtp)));
    }

    /// Every mixed verify algorithm an entry lists is one it serves and selects an adapter that
    /// takes prompt rows; the MTP adapter also passes its boot check.
    #[test]
    fn every_mixed_verify_algorithm_selects_an_adapter_that_takes_prompt_rows() {
        let mut checked = 0;
        for id in engine_core::model_registry::registered_ids() {
            let model = engine_core::model_registry::params_for_id(id).expect("registered");
            for &algorithm in model.spec_mixed_verify {
                assert!(
                    engine_core::model_registry::model_supports_spec_algorithm(id, algorithm),
                    "{id} lists {algorithm} for mixed verify but does not serve it"
                );
                let config = mixed_verify_config(algorithm);
                let ex = Executor::new(&config, &model);
                let adapter = ex
                    .selected_spec_adapter()
                    .unwrap_or_else(|| panic!("{id} {algorithm}: no spec adapter"));
                assert_eq!(
                    adapter.prompt_rows(&model),
                    crate::spec_runtime::PromptRows::Taken,
                    "{id} {algorithm}: {adapter:?}"
                );
                if adapter == SpecAdapter::GemmaMtp {
                    crate::gemma_mtp_spec_step_executor::validate_gemma_mtp_adapter_config(
                        model.kv_cache_configs.len(),
                        config.spec.k,
                    )
                    .unwrap_or_else(|err| panic!("{id} {algorithm}: {err}"));
                }
                checked += 1;
            }
        }
        assert!(checked > 0, "no registry entry lists mixed verify");
    }

    /// Each adapter's declaration, through the executor's dispatch.
    #[test]
    fn each_spec_adapter_declares_whether_it_takes_prompt_rows() {
        use crate::spec_runtime::PromptRows;

        let model = ModelParams::default();
        // The default model has no state pool, so the block adapter takes them.
        for adapter in [
            SpecAdapter::GemmaMtp,
            SpecAdapter::MiniMaxM3Dspark,
            SpecAdapter::Block,
        ] {
            assert_eq!(
                adapter.prompt_rows(&model),
                PromptRows::Taken,
                "{adapter:?}"
            );
        }
    }

    /// Each spec adapter is selected for a registry entry and algorithm that
    /// serve it, or, for one row, an entry whose drafter serves it, and is
    /// selected, not refused, with the mixed verify flag off or on; an entry
    /// without a drafter selects none.
    #[test]
    fn each_spec_adapter_is_selected_from_its_registry_entry() {
        use engine_core::SpecAlgorithm::{Dflash, Dspark, Mtp};

        for (id, algorithm, expected) in [
            (
                "modular/MiniMax-M3.1-preview-tp",
                Dspark,
                Some(SpecAdapter::MiniMaxM3Dspark),
            ),
            (
                "modular/MiniMax-M3.1-preview-tp",
                Dflash,
                Some(SpecAdapter::MiniMaxM3Dspark),
            ),
            (
                "modular/MiniMax-M3.1-preview-ep8-dp8",
                Dspark,
                Some(SpecAdapter::MiniMaxM3Dspark),
            ),
            ("modular/MiniMax-M3.1-preview-tp", Mtp, None),
        ] {
            let model = engine_core::model_registry::params_for_id(id).expect("registered");
            for flag in [false, true] {
                let mut config = mixed_verify_config(algorithm);
                config.enable_spec_decode_mixed_batches = flag;
                let ex = Executor::new(&config, &model);
                assert_eq!(
                    ex.spec_adapter_to_load(),
                    Ok(expected),
                    "{id} {algorithm} flag={flag}"
                );
            }
        }
    }

    /// An executor serving MiniMax-M3.1's `DSpark` pair over an aborting adapter, whose
    /// spec MEF declares `declares` (see [`spec_mef_declaring`]).
    fn minimax_m3_dspark_executor(tag: &str, declares: &str) -> Executor {
        let model = engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
            .expect("registered");
        let config = Config {
            spec: engine_core::config::SpecDecodeConfig {
                enabled: true,
                k: 7,
                algorithm: engine_core::config::SpecAlgorithm::Dflash,
                spec_model_path: "draft".into(),
                spec_mef_path: spec_mef_declaring(tag, declares),
                ring_rollback: false,
                adaptive_widths: None,
            },
            ..Config::default()
        };
        let _ = config.spec_mef_capabilities();
        let mut ex = Executor::new(&config, &model);
        assert!(ex.loads_minimax_m3_dspark());
        ex.set_max_spec_executor(AbortingSpec::default());
        ex
    }

    /// A helper that does not load fails a named overlap's arming, and a
    /// defaulted overlap steps aside: the boot goes on with every step
    /// synchronous.
    #[test]
    fn a_defaulted_overlap_whose_helper_does_not_load_steps_aside() {
        let config = Config {
            overlap_enabled: true,
            overlap_update_cache_lengths_mef_path: "/fake/cache".into(),
            overlap_realize_drafts_mef_path: "/fake/drafts".into(),
            overlap_realize_spec_tokens_mef_path: "/fake/tokens".into(),
            overlap_spec_realize_inplace_mef_path: "/fake/inplace".into(),
            spec: engine_core::SpecDecodeConfig {
                enabled: true,
                k: 3,
                ..engine_core::SpecDecodeConfig::default()
            },
            ..Config::default()
        };
        let rt = || {
            let rt = engine_core::test_util::FakeBridge::new();
            rt.set_unloadable_mef("/fake/drafts");
            rt
        };
        let Err(err) = OverlapGpuState::new(&config, &mut rt()) else {
            panic!("the drafts helper does not load");
        };
        assert!(err.contains("/fake/drafts"), "{err}");

        let defaulted = Config {
            overlap_defaulted: true,
            ..config
        };
        let mut ex = Executor::new(&defaulted, &ModelParams::default());
        ex.arm_overlap(&mut rt());
        assert!(ex.overlap.is_none());
        assert!(!ex.config.overlap_enabled);
        assert!(!ex.config.overlap_defaulted);
    }

    /// A file under the realize helper's name that loads but is another graph
    /// (here the sampler's signature) is a load error naming the file: a
    /// named overlap refuses it at startup, a defaulted one steps aside.
    #[test]
    fn a_realize_helper_of_another_signature_is_a_load_error() {
        use engine_core::{DeclaredTensor, Dtype, TensorSide};
        let tensor = |dtype, rank| DeclaredTensor {
            dtype,
            shape: Some(vec![None; rank]),
            device: None,
        };
        let config = Config {
            overlap_enabled: true,
            overlap_realize_inplace_mef_path: "/fake/realize-inplace".into(),
            sampler_source: SamplerSource::Mef("/fake/sampler".into()),
            ..Config::default()
        };
        let rt = |inputs: Vec<DeclaredTensor>| {
            let rt = engine_core::test_util::FakeBridge::new();
            rt.set_submodel_tensors("", TensorSide::Inputs, inputs);
            rt.set_submodel_tensors("", TensorSide::Outputs, vec![tensor(Dtype::Int64, 1)]);
            rt
        };
        let sampler = || {
            vec![
                tensor(Dtype::Float32, 2),
                tensor(Dtype::Int64, 1),
                tensor(Dtype::Int64, 1),
            ]
        };

        let helper = vec![tensor(Dtype::Int64, 1); 3];
        let state = OverlapGpuState::new(&config, &mut rt(helper)).expect("the helper loads");
        assert!(state.is_some_and(|state| state.plain.is_some()));

        let Err(err) = OverlapGpuState::new(&config, &mut rt(sampler())) else {
            panic!("a sampler graph is not a realize helper");
        };
        assert!(
            err.contains("/fake/realize")
                && err.contains("realize_future_tokens_inplace")
                && err.contains("input 0 is Float32 of rank 2"),
            "{err}"
        );

        let defaulted = Config {
            overlap_defaulted: true,
            ..config
        };
        let mut ex = Executor::new(&defaulted, &ModelParams::default());
        ex.arm_overlap(&mut rt(sampler()));
        assert!(ex.overlap.is_none());
        assert!(!ex.config.overlap_enabled);
    }

    /// A defaulted overlap steps aside from a spec feed of another geometry
    /// ([`Executor::check_spec_feeds`]); a named one ends the process on it.
    /// The feed's input count is read through the shim, which the fake bridge
    /// cannot serve, so the refusal is given here.
    #[test]
    fn a_defaulted_overlap_steps_aside_from_a_spec_feed_of_another_geometry() {
        let config = Config {
            overlap_enabled: true,
            overlap_defaulted: true,
            overlap_update_cache_lengths_mef_path: "/fake/cache".into(),
            overlap_realize_drafts_mef_path: "/fake/drafts".into(),
            overlap_realize_spec_tokens_mef_path: "/fake/tokens".into(),
            overlap_spec_realize_inplace_mef_path: "/fake/inplace".into(),
            spec: engine_core::SpecDecodeConfig {
                enabled: true,
                k: 3,
                ..engine_core::SpecDecodeConfig::default()
            },
            ..Config::default()
        };
        let mut rt = engine_core::test_util::FakeBridge::new();
        let mut ex = Executor::new(&config, &ModelParams::default());
        ex.arm_overlap(&mut rt);
        assert!(ex.overlap.is_some());
        ex.settle_spec_feeds(Ok(()));
        assert!(ex.overlap.is_some());
        let refusal = Executor::check_feed_arity(
            "spec_realize_inplace",
            Some(9),
            11,
            "spec_realize_inplace_tp2_kv2_narrow",
            "gen_overlap_helpers --tp 2 --kv-groups 2",
            2,
            2,
        );
        assert!(
            refusal
                .as_ref()
                .is_err_and(|why| why.contains("another geometry"))
        );
        ex.settle_spec_feeds(refusal);
        assert!(ex.overlap.is_none());
        assert!(!ex.config.overlap_enabled);
    }

    /// A spec-only load has no base path to fall back to, so a failed fused
    /// step is fatal.
    #[test]
    #[should_panic(expected = "fused spec verify step failed")]
    fn a_failed_minimax_m3_dspark_decode_step_is_fatal() {
        use engine_core::Executor as _;
        let mut ex =
            minimax_m3_dspark_executor("m3-fatal-decode", r#""acceptance_mode": "greedy""#);
        let mut rt = engine_core::test_util::FakeBridge::new();
        ex.execute(&mut rt, decode_batch(2, true, 7));
    }

    #[test]
    #[should_panic(expected = "fused spec context step failed")]
    fn a_failed_minimax_m3_dspark_prefill_is_fatal() {
        use engine_core::Executor as _;
        let mut ex =
            minimax_m3_dspark_executor("m3-fatal-prefill", r#""acceptance_mode": "greedy""#);
        let mut rt = engine_core::test_util::FakeBridge::new();
        ex.execute(&mut rt, prefill_batch(2, false, 0));
    }

    /// A widened decode row owes more than one token;
    /// the fused graph's replay key does not carry the query width, so such a
    /// row on the verify graph would attend over KV nobody wrote.
    #[test]
    #[should_panic(expected = "width-one decode batch")]
    fn a_verify_plan_with_a_widened_row_is_refused() {
        use engine_core::Executor as _;
        let mut ex =
            minimax_m3_dspark_executor("m3-widened-verify", r#""acceptance_mode": "greedy""#);
        let mut batch = decode_batch(2, true, 7);
        batch.sequences[0].active_tokens.push(99);
        let mut rt = engine_core::test_util::FakeBridge::new();
        ex.execute(&mut rt, batch);
    }

    #[test]
    #[should_panic(expected = "a spec-only load has no base forward")]
    fn a_plain_plan_on_a_spec_boot_is_refused() {
        use engine_core::Executor as _;
        let mut ex =
            minimax_m3_dspark_executor("m3-planned-base", r#""acceptance_mode": "greedy""#);
        let mut batch = decode_batch(2, true, 7);
        batch.spec_plan = SpecStepPlan::Plain;
        let mut rt = engine_core::test_util::FakeBridge::new();
        ex.execute(&mut rt, batch);
    }

    /// M3.1 serves sampled rows exactly when its export is per-row
    /// stochastic; a greedy export serves none.
    #[test]
    fn minimax_m3_dspark_sampled_rows_follow_its_export() {
        for (tag, declares, per_row) in [
            ("m3-gates-greedy", r#""acceptance_mode": "greedy""#, false),
            (
                "m3-gates-per-row",
                r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": true"#,
                true,
            ),
        ] {
            let ex = minimax_m3_dspark_executor(tag, declares);
            assert_eq!(ex.spec_caps.sampled_rows, per_row, "{tag}");
        }
    }

    fn make_seq(id: u64, is_prefilling: bool) -> SequenceInfo {
        SequenceInfo {
            id: RequestId(id),
            active_tokens: smallvec![1],
            cached_token_count: 0,
            page_ids: smallvec![],
            is_prefilling,
            token_mask: None,
            images: smallvec![],
            ..Default::default()
        }
    }

    /// Build a `ReadyBatch` with `n` sequences. When `prefill` is true all
    /// sequences are prefilling; when false all are decoding. Optionally
    /// attaches `k`-length draft tokens via `set_spec_draft_tokens`.
    fn decode_batch(n: usize, with_drafts: bool, k: usize) -> ReadyBatch {
        let mut b = ReadyBatch::default();
        if with_drafts {
            b.spec_plan = SpecStepPlan::Verify { k };
        }
        for i in 0..n {
            b.sequences.push(make_seq(i as u64 + 1, false));
        }
        if with_drafts && n > 0 {
            let tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..n)
                .map(|i| (0..k).map(|j| (i * 10 + j) as i64).collect())
                .collect();
            b.set_spec_draft_tokens(tokens, k).unwrap();
        }
        b
    }

    fn prefill_batch(n: usize, with_drafts: bool, k: usize) -> ReadyBatch {
        let mut b = ReadyBatch {
            spec_plan: SpecStepPlan::Context,
            ..Default::default()
        };
        for i in 0..n {
            b.sequences.push(make_seq(i as u64 + 1, true));
        }
        if with_drafts && n > 0 {
            let tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> = (0..n)
                .map(|i| (0..k).map(|j| (i * 10 + j) as i64).collect())
                .collect();
            b.set_spec_draft_tokens(tokens, k).unwrap();
        }
        b
    }

    #[test]
    fn spec_step_inputs_derive_sampling_from_decode_rows() {
        let mut batch = decode_batch(2, true, 2);
        batch.sequences[0].sampling = engine_core::SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 0.0,
            top_k: 100,
            top_p: 0.9,
            min_p: 0.0,
            seed: 10,
            thinking_temperature: None,
        };
        batch.sequences[1].sampling = engine_core::SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 0.8,
            top_k: 7,
            top_p: 0.6,
            min_p: 0.0,
            seed: 20,
            thinking_temperature: None,
        };

        let inputs =
            crate::spec_runtime::spec_step_inputs(&batch, 2, 2).expect("draft carrier exists");
        assert_eq!(inputs.batch_size, 2);
        assert_eq!(inputs.sampling.per_row_seed.as_slice(), &[10, 20]);
        assert_eq!(inputs.sampling.per_row_top_k.as_slice(), &[1, 7]);
        assert_eq!(inputs.sampling.max_k, 7);
        assert!((inputs.sampling.min_top_p - 0.6).abs() < f32::EPSILON);
        assert!(inputs.validate().is_ok());
    }

    struct Probe {
        kv: engine_core::ready_batch::KVClassInputs,
        budget: usize,
    }

    type ReplayLog = std::sync::Arc<std::sync::Mutex<Vec<Probe>>>;

    fn assert_distinct_timing_pages(
        replay: &engine_core::ready_batch::KVClassInputs,
        page_size: usize,
        reserve: usize,
    ) {
        let mut pages = HashSet::new();
        assert_eq!(
            replay.lookup_table.len(),
            replay.cache_lengths.len() * replay.lut_width
        );
        let rows = replay.lookup_table.chunks_exact(replay.lut_width);
        for (&cached, row) in replay.cache_lengths.iter().zip(rows) {
            let extent = (cached as usize + reserve + 1).div_ceil(page_size);
            for &page in &row[..extent] {
                assert_ne!(page, 0, "a cost replay reads real pages");
                assert!(pages.insert(page), "a cost replay repeats page {page}");
            }
        }
    }

    /// Records the batches capture warmup hands the spec adapter and how often
    /// it is offered capture padding.
    #[derive(Default)]
    struct WarmupRecorder {
        eager: bool,
        eager_batches: std::sync::Arc<std::sync::Mutex<Vec<(ReadyBatch, usize)>>>,
        temperatures: std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
        /// Each shape's per-row `cached_token_count`, in capture order.
        cached_lengths: std::sync::Arc<std::sync::Mutex<Vec<Vec<usize>>>>,
        /// The verify width each `warmup_spec_capture` call ran at, in order.
        widths_seen: std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
        padding_offers: std::sync::Arc<std::sync::Mutex<usize>>,
        /// Shapes engaged so far, as a real adapter's captured graphs grow.
        mints: std::sync::Arc<std::sync::Mutex<usize>>,
        /// Serve `boot_targets` from [`Self::boot_capture_plan`], taking
        /// the adapter-targets warmup path instead of the engine ladder.
        boot_targets: Option<Vec<(usize, usize)>>,
        boot_targets_by_width: BTreeMap<usize, Vec<(usize, usize)>>,
        planned_widths: Arc<std::sync::Mutex<Vec<usize>>>,
        boot_run_starts: BTreeMap<usize, Vec<usize>>,
        boot_claims: BTreeMap<usize, Vec<usize>>,
        sampling_buckets: Option<Vec<(i64, f32)>>,
        sampling_seen: std::sync::Arc<std::sync::Mutex<Vec<(i64, u32)>>>,
        /// Engage a re-offered shape without minting it, as an adapter that
        /// already holds the shape does. Keyed by the claim's rows and its
        /// first row's `cached_token_count`.
        hold_shapes: bool,
        held: std::sync::Arc<std::sync::Mutex<Vec<(usize, usize)>>>,
        /// Report every shape captured instead of stopping the loop early.
        engage: bool,
        /// Answer each capture offer with the next scripted outcome instead,
        /// and fail once the script runs out.
        script:
            Option<std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<CaptureOutcome>>>>,
        accept_padding: bool,
        /// Refuse batches above this, as the block adapter refuses a full
        /// drafter wave.
        capture_limit: Option<usize>,
        prefill_succeeds: bool,
        stage_and_capture: bool,
        vision_events: Option<std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>>,
        /// Load this MEF on every capture, dropping free memory as a real
        /// capture's workspace would.
        drop_free_mef: Option<&'static str>,
        refuse_replays_after: Option<usize>,
        replay_calls: std::sync::Arc<std::sync::Mutex<usize>>,
        /// Refuse a replay with a sampled row, as a greedy export does, and
        /// record every replayed row's temperature.
        refuse_sampled_replays: bool,
        replay_temperatures: std::sync::Arc<std::sync::Mutex<Vec<f32>>>,
        replays: ReplayLog,
    }

    impl crate::spec_runtime::RuntimeSpecStepExecutor for WarmupRecorder {
        fn warmup_eager_decode(
            &mut self,
            _: &mut dyn RuntimeBridge,
            batch: &ReadyBatch,
            k: usize,
        ) -> bool {
            if self.eager {
                self.eager_batches.lock().unwrap().push((batch.clone(), k));
            }
            self.eager
        }

        fn set_handles(
            &mut self,
            _: engine_core::CompiledModelHandle,
            _: ModelHandle,
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) {
            unimplemented!("warmup test wires no handles")
        }
        fn replay_boot_probe(
            &mut self,
            inputs: &engine_spec_step::SpecStepInputs,
            batch: &ReadyBatch,
            rt: &mut dyn RuntimeBridge,
        ) -> Result<engine_spec_step::SpecStepOutputs, engine_spec_step::SpecStepError> {
            inputs.validate()?;
            assert_eq!(batch.spec_plan, SpecStepPlan::Verify { k: inputs.k });
            assert_eq!(
                usize::try_from(batch.kv_inputs.class0().max_lengths[0]).expect("query width"),
                1 + inputs.drafts_width()
            );
            if let Some(limit) = self.refuse_replays_after {
                let mut calls = self.replay_calls.lock().expect("uncontended");
                *calls += 1;
                if *calls > limit {
                    return Err(engine_spec_step::SpecStepError::BackendUnavailable);
                }
            }
            self.execute_step(inputs, batch, rt)
        }

        fn execute_step(
            &mut self,
            inputs: &engine_spec_step::SpecStepInputs,
            batch: &ReadyBatch,
            rt: &mut dyn RuntimeBridge,
        ) -> Result<engine_spec_step::SpecStepOutputs, engine_spec_step::SpecStepError> {
            if inputs.k > 0 {
                if self.stage_and_capture {
                    let mut map = rt.create_input_map(0);
                    rt.replay_graph(batch.batch_id, 0, &mut map);
                }
                let kv = batch.kv_inputs.class0();
                self.replays.lock().expect("uncontended").push(Probe {
                    kv: kv.clone(),
                    budget: inputs.k,
                });
                let temperatures = &inputs.sampling.per_row_temperature;
                self.replay_temperatures
                    .lock()
                    .unwrap()
                    .extend(temperatures.iter().copied());
                if self.refuse_sampled_replays && temperatures.iter().any(|&t| t != 0.0) {
                    return Err(engine_spec_step::SpecStepError::BackendUnavailable);
                }
                return Ok(engine_spec_step::SpecStepOutputs {
                    num_accepted: smallvec::smallvec![0; inputs.batch_size],
                    next_tokens: smallvec::smallvec![0; inputs.batch_size],
                    next_draft_tokens: smallvec::smallvec![
                        smallvec::smallvec![0; inputs.next_k];
                        inputs.batch_size
                    ],
                    next_draft_scores: None,
                    verify_lengths: None,
                    replayed_captured: false,
                });
            }
            if let Some(events) = &self.vision_events {
                let vision = batch.vision.as_ref().expect("context carries images");
                assert!(vision.device_embeddings.is_some());
                assert_eq!(vision.embeddings, vec![7; vision.hidden as usize * 2]);
                let mut events = events.lock().unwrap();
                assert_eq!(*events, ["encode"]);
                events.push("prefill");
            }
            if self.prefill_succeeds {
                Ok(engine_spec_step::SpecStepOutputs {
                    num_accepted: smallvec::smallvec![0; inputs.batch_size],
                    next_tokens: smallvec::smallvec![0; inputs.batch_size],
                    next_draft_tokens: smallvec::smallvec![
                        smallvec::smallvec![0; inputs.next_k];
                        inputs.batch_size
                    ],
                    next_draft_scores: None,
                    verify_lengths: None,
                    replayed_captured: false,
                })
            } else {
                Err(engine_spec_step::SpecStepError::BackendUnavailable)
            }
        }
        fn warmup_spec_capture(
            &mut self,
            rt: &mut dyn RuntimeBridge,
            batch: &ReadyBatch,
            width: usize,
        ) -> WarmupCapture {
            self.widths_seen.lock().expect("uncontended").push(width);
            if let Some(path) = self.drop_free_mef {
                let _ = rt.load_mef(path);
            }
            self.sampling_seen
                .lock()
                .unwrap()
                .push(crate::dp_spec::capture_sampling(
                    &crate::GemmaMtpSpecStepExecutor::sampling_params_from_batch(batch),
                ));
            self.temperatures
                .lock()
                .expect("uncontended")
                .extend(batch.sequences.iter().map(|s| s.sampling.temperature));
            self.cached_lengths.lock().expect("uncontended").push(
                batch
                    .sequences
                    .iter()
                    .map(|s| s.cached_token_count)
                    .collect(),
            );
            if self.stage_and_capture {
                let _scratch = rt.alloc_gpu_tensor("capture_scratch", &[16], Dtype::Uint8);
                let model = ModelHandle::test_sentinel(901);
                let mut inputs = rt.create_input_map(0);
                if rt
                    .capture_graph_with(batch.batch_id, &model, 0, &mut inputs)
                    .is_null()
                {
                    return WarmupCapture::Failed;
                }
            }
            if let Some(script) = &self.script {
                let outcome = script.lock().expect("uncontended").pop_front();
                if outcome == Some(CaptureOutcome::Captured) {
                    *self.mints.lock().expect("uncontended") += 1;
                }
                return match outcome {
                    Some(CaptureOutcome::Captured | CaptureOutcome::Hit) => WarmupCapture::Engaged,
                    Some(CaptureOutcome::Refused) => WarmupCapture::Refused,
                    Some(CaptureOutcome::Failed) | None => WarmupCapture::Failed,
                };
            }
            // A run of "did not engage" stops the shape loop early.
            let engage = self.engage
                && self
                    .capture_limit
                    .is_none_or(|limit| batch.batch_size() <= limit);
            if engage {
                // A held shape engages without minting, the hit the
                // executor's accounting must tell apart from a capture.
                let shape = (
                    batch.batch_size(),
                    batch.sequences.first().map_or(0, |s| s.cached_token_count),
                );
                let mut held = self.held.lock().expect("uncontended");
                if !(self.hold_shapes && held.contains(&shape)) {
                    held.push(shape);
                    *self.mints.lock().expect("uncontended") += 1;
                }
            }
            if engage {
                WarmupCapture::Engaged
            } else {
                WarmupCapture::Failed
            }
        }
        fn boot_capture_plan(
            &self,
            ctx: &crate::spec_capture::CaptureCtx,
        ) -> Option<Vec<crate::spec_capture::Candidate<()>>> {
            let k = ctx.k;
            self.planned_widths.lock().expect("uncontended").push(k);
            let targets = self
                .boot_targets_by_width
                .get(&k)
                .or(self.boot_targets.as_ref())?;
            Some(
                targets
                    .iter()
                    .enumerate()
                    .map(|(i, &(rows, bound))| crate::spec_capture::Candidate {
                        exact: (),
                        rows,
                        bound,
                        run_start: self.boot_run_starts.get(&k).map_or(0, |starts| starts[i]),
                        claim: self.boot_claims.get(&k).map_or(bound, |claims| claims[i]),
                    })
                    .collect(),
            )
        }
        fn boot_capture_sampling(&self) -> Option<Vec<(i64, f32)>> {
            self.sampling_buckets.clone()
        }
        fn spec_captured_count(&self) -> usize {
            *self.mints.lock().expect("uncontended")
        }
        fn max_capture_batch(&self, _: usize) -> usize {
            self.capture_limit.unwrap_or(usize::MAX)
        }
        fn supports_capture_padding(&self) -> bool {
            self.accept_padding
        }
        fn enable_capture_padding(&mut self) {
            *self.padding_offers.lock().expect("uncontended") += 1;
        }
    }

    #[test]
    fn dspark_context_encodes_once_before_prefill_and_releases_device_embeddings() {
        use std::sync::{Arc, Mutex};

        use engine_core::{EmbeddingSource, Executor as _, RequestImage, VisionBatchInputs};

        struct Encoder {
            events: Arc<Mutex<Vec<&'static str>>>,
            hidden: usize,
        }

        impl crate::vision_executor::VisionEncoder for Encoder {
            fn encode_misses(
                &mut self,
                _: &mut dyn RuntimeBridge,
                _: u64,
                sources: &[&EmbeddingSource],
            ) -> crate::vision_executor::EncodedMisses {
                assert_eq!(sources.len(), 1);
                self.events.lock().unwrap().push("encode");
                crate::vision_executor::EncodedMisses {
                    per_image: vec![Arc::from(vec![7; self.hidden * 2])],
                    device_output: Some(TensorHandle::test_sentinel(7001)),
                }
            }
        }

        let mut config = Config::default();
        config.spec.enabled = true;
        config.spec.algorithm = engine_core::config::SpecAlgorithm::Dspark;
        config.ep_enabled = true;
        config.device_ordinals = (0..8).collect();
        let mut model =
            engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8")
                .unwrap();
        model.data_parallel = 2;
        let mut ex = Executor::new(&config, &model);
        let events = Arc::new(Mutex::new(Vec::new()));
        ex.max_spec_executor = Some(Box::new(WarmupRecorder {
            prefill_succeeds: true,
            vision_events: Some(Arc::clone(&events)),
            ..Default::default()
        }));
        ex.vision_executor = Some(Box::new(Encoder {
            events: Arc::clone(&events),
            hidden: model.hidden_size,
        }));
        ex.vision_cache = Some(Arc::new(Mutex::new(
            engine_core::VisionEmbeddingCache::new(0),
        )));
        assert!(ex.loads_minimax_m3_dspark());
        let mut batch = prefill_batch(1, false, 0);
        batch.sequences[0].sampling.temperature = 0.0;
        batch.sequences[0].images.push(RequestImage {
            content_key: 1,
            image_token_indices: smallvec![0],
            num_tokens: 1,
            source: EmbeddingSource::Inputs(Arc::new(
                engine_core::vision_plan::VisionInputs::from(
                    &vision_preprocess::M3VisionInputs::from_grid(
                        vec![0; 4 * vision_preprocess::minimax::PATCH_DIM],
                        [1, 2, 2],
                    )
                    .unwrap(),
                ),
            )),
            grid: engine_core::request::MediaGrid::Image { h: 1, w: 1 },
            positions: None,
        });
        batch.vision = Some(VisionBatchInputs {
            rows: 1,
            image_token_indices: smallvec![0],
            ..Default::default()
        });
        let result = ex.execute(&mut engine_core::test_util::FakeBridge::new(), batch);
        assert_eq!(*events.lock().unwrap(), ["encode", "prefill"]);
        assert!(result.spec_next_draft_tokens.is_some());
        assert!(result.batch.vision.unwrap().device_embeddings.is_none());
    }

    #[test]
    fn dspark_prefill_warmup_reports_failure_after_releasing_kv() {
        for succeeds in [false, true] {
            let mut config = Config::default();
            config.spec.enabled = true;
            config.ep_enabled = true;
            config.device_ordinals = (0..8).collect();
            config.spec.algorithm = engine_core::config::SpecAlgorithm::Dspark;
            let mut model =
                engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8")
                    .unwrap();
            model.data_parallel = 2;
            let (kv, mut rt) =
                crate::kv_leaves::test_models::unified_for(&config, &model, 512 << 20);
            let mut ex = Executor::new(&config, &model);
            ex.max_spec_executor = Some(Box::new(WarmupRecorder {
                prefill_succeeds: succeeds,
                ..Default::default()
            }));
            ex.unified = Some(kv.clone());
            let seated = kv.cache().stats().seated;
            assert_eq!(
                engine_core::Executor::warmup_prefill(&mut ex, &mut rt, Some(256)),
                succeeds
            );
            assert_eq!(kv.cache().stats().seated, seated, "the claim is released");
        }
    }

    #[test]
    #[should_panic(expected = "the fused spec graph must be initialized before prefill warmup")]
    fn dspark_prefill_warmup_before_initialize_is_a_startup_bug() {
        let mut config = Config::default();
        config.spec.enabled = true;
        config.ep_enabled = true;
        config.device_ordinals = (0..8).collect();
        config.spec.algorithm = engine_core::config::SpecAlgorithm::Dspark;
        let mut model =
            engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8")
                .unwrap();
        model.data_parallel = 2;
        let mut ex = Executor::new(&config, &model);
        let (kv, mut rt) =
            crate::kv_leaves::test_models::unified_for(&ex.config, &ex.model, 512 << 20);
        ex.unified = Some(kv);
        engine_core::Executor::warmup_prefill(&mut ex, &mut rt, Some(256));
    }

    /// `(rows, cache_length)` boot targets whose graphs serve every shorter
    /// length.
    fn from_zero(widths: &[usize], targets: &[(usize, usize)]) -> Vec<AdapterTarget> {
        targets
            .iter()
            .map(|&(rows, cache_length)| AdapterTarget {
                rows,
                cache_length,
                claim: cache_length,
                width_runs: widths.iter().map(|&width| (width, 0)).collect(),
            })
            .collect()
    }

    /// An executor under spec and capture at `max_batch` seats and
    /// `max_seq_len` tokens, whose spec adapter is `recorder`, over a unified
    /// cache that holds the warmup claims.
    fn warmup_executor(
        recorder: WarmupRecorder,
        max_batch: usize,
        max_seq_len: usize,
    ) -> (Executor, UnifiedKv, engine_core::test_util::FakeBridge) {
        let model = ModelParams {
            name: "pooled-hybrid".into(),
            kv_cache_configs: smallvec![engine_core::KVCacheConfig {
                num_layers: 2,
                num_kv_heads: 4,
                head_dim: 32,
                ..Default::default()
            }],
            page_size: 16,
            state_pool: Some(engine_core::StatePoolConfig {
                num_layers: 2,
                conv_dim: 64,
                conv_span: 3,
                num_heads: 2,
                head_dim: 16,
                state_dim: 16,
                dtype: engine_core::Dtype::Float32,
                ring: None,
                tail: None,
            }),
            ..ModelParams::default()
        };
        warmup_executor_for_model(recorder, max_batch, max_seq_len, &model)
    }

    fn warmup_executor_for_model(
        recorder: WarmupRecorder,
        max_batch: usize,
        max_seq_len: usize,
        model: &ModelParams,
    ) -> (Executor, UnifiedKv, engine_core::test_util::FakeBridge) {
        let mut config = Config {
            enable_graph_capture: true,
            device_ordinals: (0..model.data_parallel_degree()).collect(),
            max_batch_size: max_batch,
            max_seq_len,
            ..Config::default()
        };
        config.spec.enabled = true;
        config.spec.k = 2;
        let (kv, rt) = test_models::unified_for(&config, model, 64 << 20);
        let mut ex = Executor::new(&config, model);
        ex.max_spec_executor = Some(Box::new(recorder));
        (ex, kv, rt)
    }

    /// [`warmup_executor`] over a stand-in cache, as a measuring boot runs its
    /// warmups before sizing.
    fn stand_in_warmup_executor(
        recorder: WarmupRecorder,
    ) -> (Executor, UnifiedKv, engine_core::test_util::FakeBridge) {
        let (mut ex, _, mut rt) = warmup_executor(recorder, 4, 128);
        let cache = engine_kv::UnifiedKvCache::stand_in(
            &ex.config,
            &ex.model,
            64 << 20,
            engine_core::test_util::FakeBridge::SM_COUNT,
        )
        .expect("the fixture plans");
        cache.allocate(&mut rt).expect("the fake arena allocates");
        let kv = UnifiedKv::new(cache);
        ex.unified = Some(kv.clone());
        (ex, kv, rt)
    }

    #[test]
    fn spec_eager_warmup_measures_the_widest_stand_in_shape() {
        use engine_core::Executor as _;
        let batches = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = stand_in_warmup_executor(WarmupRecorder {
            eager: true,
            eager_batches: std::sync::Arc::clone(&batches),
            sampling_buckets: Some(vec![(1, 1.0), (-1, 0.9), (128, 0.9)]),
            ..Default::default()
        });
        let model =
            engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp").unwrap();
        let mut config = Config {
            max_batch_size: 4,
            max_seq_len: 128,
            ..Default::default()
        };
        config.spec.enabled = true;
        config.spec.k = 2;
        config.spec.algorithm = engine_core::SpecAlgorithm::Dspark;
        let recorder = ex.max_spec_executor.take();
        let mut ex = Executor::new(&config, &model);
        ex.max_spec_executor = recorder;
        ex.unified = Some(kv.clone());
        assert!(ex.spec_graph_owns_text_forward());
        assert!(ex.warmup_decode(&mut rt));
        let batches = batches.lock().unwrap();
        let (batch, k) = &batches[0];
        assert_eq!(*k, 2);
        assert_eq!(batch.batch_size(), 4);
        assert!(batch.sequences.iter().all(|s| s.cached_token_count == 123));
        assert!(batch.sequences.iter().all(|s| s.sampling.top_k == -1));
        assert_eq!(ex.graph_captured_count(), 0);
        assert_eq!(kv.cache().stats().seated, 0);
    }

    #[test]
    fn spec_eager_warmup_spreads_odd_rows_and_selects_the_widest_sampling_bucket() {
        use engine_core::Executor as _;

        let mut config = Config {
            ep_enabled: true,
            device_ordinals: (0..8).collect(),
            max_batch_size: 5,
            max_seq_len: 128,
            ..Config::default()
        };
        config.spec.enabled = true;
        config.spec.k = 2;
        config.spec.algorithm = engine_core::SpecAlgorithm::Dspark;
        let mut model =
            engine_core::model_registry::params_for_id("modular/MiniMax-M3.1-preview-ep8-dp8")
                .unwrap();
        model.data_parallel = 2;
        let mut ex = Executor::new(&config, &model);
        let batches = std::sync::Arc::default();
        ex.max_spec_executor = Some(Box::new(WarmupRecorder {
            eager: true,
            eager_batches: std::sync::Arc::clone(&batches),
            sampling_buckets: Some(vec![(-1, 1.0), (128, 0.9), (-1, 0.9), (256, 0.5)]),
            ..Default::default()
        }));
        let mut rt = engine_core::test_util::FakeBridge::new();
        let cache = engine_kv::UnifiedKvCache::stand_in(
            &config,
            &model,
            512 << 20,
            engine_core::test_util::FakeBridge::SM_COUNT,
        )
        .unwrap();
        cache.allocate(&mut rt).unwrap();
        let kv = UnifiedKv::new(cache);
        assert_eq!(kv.replicas(), 2);
        ex.unified = Some(kv.clone());
        assert!(ex.warmup_decode(&mut rt));
        let batches = batches.lock().unwrap();
        assert_eq!(batches.len(), 1);
        let (batch, k) = &batches[0];
        assert_eq!(*k, 2);
        assert_eq!(batch.batch_size(), 5);
        assert_eq!(batch.data_parallel_splits.as_slice(), [0, 3, 5]);
        assert!(batch.sequences.iter().all(|s| s.sampling.top_k == -1));
        assert!(
            batch
                .sequences
                .iter()
                .all(|s| s.sampling.top_p.to_bits() == 0.9_f32.to_bits())
        );
        assert_eq!(kv.cache().stats().seated, 0);
    }

    #[test]
    fn spec_eager_warmup_requires_support_and_a_stand_in() {
        use engine_core::Executor as _;
        let (mut ex, kv, mut rt) = stand_in_warmup_executor(WarmupRecorder::default());
        assert!(!ex.warmup_spec_eager_decode(&mut rt, &kv));
        assert_eq!(kv.cache().stats().seated, 0);
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                eager: true,
                ..Default::default()
            },
            4,
            128,
        );
        ex.unified = Some(kv);
        assert!(!ex.warmup_decode(&mut rt));
    }

    /// The plain decode warmup runs the widest batch, then one row, so a
    /// graph that branches on its rows has launched both arms before
    /// capture; at one row the widest step is the narrow one.
    #[test]
    fn plain_decode_warmup_runs_the_widest_batch_then_one_row() {
        use engine_core::Executor as _;

        use crate::kv_leaves::test_models::{Shape, config, model};
        for (max_batch_size, rows) in [(4, vec![4, 1]), (1, vec![1])] {
            let config = Config {
                max_batch_size,
                ..config(Shape::default())
            };
            let model = model(Shape::default());
            let mut rt = engine_core::test_util::FakeBridge::new().with_execute_recording();
            let cache = engine_kv::UnifiedKvCache::stand_in(
                &config,
                &model,
                64 << 20,
                engine_core::test_util::FakeBridge::SM_COUNT,
            )
            .expect("the fixture plans");
            cache.allocate(&mut rt).expect("the fake arena allocates");
            let kv = UnifiedKv::new(cache);
            let mut ex = Executor::new(&config, &model).with_unified_kv(kv.clone());
            ex.input_map = Some(PersistentInputMap::new(&config, &model, &mut rt, &kv, None));
            assert!(ex.warmup_decode(&mut rt));
            assert_eq!(rt.execute_model_with_calls().len(), rows.len());
            // Each launch wires the token slot to a view of its rows.
            let views = rt.create_view_at_calls();
            let launched: Vec<i64> = (rt.wire_slot_calls().into_iter())
                .filter(|wire| wire.slot_idx == model.input_slots.tokens)
                .filter_map(|wire| views.iter().find(|v| Some(v.view_id) == wire.tensor_id))
                .map(|view| view.new_shape[0])
                .collect();
            assert_eq!(launched, rows);
            assert_eq!(kv.cache().stats().seated, 0);
        }
    }

    /// The graph bakes only the batch maximum, so a warmup shape claims its
    /// length for row 0 alone and one token for every other row, and each
    /// row's batch entry says what its claim holds.
    #[test]
    fn capture_warmup_claims_one_long_row_per_shape() {
        let cached_lengths = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                cached_lengths: std::sync::Arc::clone(&cached_lengths),
                engage: true,
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.warmup_spec_graph_capture(&mut rt, &kv);

        let shapes = cached_lengths.lock().expect("uncontended");
        assert!(
            shapes.iter().any(|rows| rows.len() > 1),
            "no multi-row shape was captured: {shapes:?}",
        );
        for rows in shapes.iter() {
            assert!(rows[0] > 1, "row 0 carries the shape's length: {rows:?}");
            assert!(
                rows[1..].iter().all(|&c| c == 1),
                "rows past 0 hold one token: {rows:?}",
            );
        }
        assert_eq!(kv.cache().stats().seated, 0, "every claim is released");
    }

    /// The ladder hands each claimed batch the schedule's width for its
    /// widest replica, not K.
    #[test]
    fn ladder_capture_hands_each_batch_the_scheduled_width() {
        let widths = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                widths_seen: std::sync::Arc::clone(&widths),
                engage: true,
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.config.num_speculative_tokens_per_batch_size = Some(
            r#"[{"batch_start":1,"batch_end":1,"num_tokens":2},
                {"batch_start":2,"batch_end":4,"num_tokens":1}]"#
                .parse()
                .expect("a valid schedule"),
        );
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        let seen = widths.lock().expect("uncontended");
        assert_eq!(
            seen.as_slice(),
            [2, 1, 1, 1],
            "the schedule's width at each claimed batch's widest replica",
        );
        assert_eq!(kv.cache().stats().seated, 0, "every claim is released");
    }

    /// A width list buys one target per allowed width at each batch, K
    /// first; no list keeps today's one target per batch.
    #[test]
    fn ladder_targets_per_width_k_first() {
        let (model, config, pool_pages) = qwen38_bs64();
        let mut config = config;
        config.spec.k = 5;
        let ladder = [1_usize, 2];
        let shapes = |config: &Config| {
            spec_capture_targets(
                config,
                &model,
                148,
                config.max_seq_len,
                pool_pages,
                &ladder,
                false,
            )
            .into_iter()
            .map(|t| (t.batch_size, t.width, t.rank, t.cache_length))
            .collect::<Vec<_>>()
        };
        let base = shapes(&config);
        assert!(
            base.iter().all(|&(_, w, _, _)| w == 5),
            "no list: one width, K: {base:?}"
        );
        config.spec.adaptive_widths = Some(vec![2, 5]);
        let split = shapes(&config);
        assert_eq!(split.len(), base.len() * 2, "one target per width");
        let k_half: Vec<(usize, usize, usize)> = split
            .iter()
            .filter(|&&(_, w, _, _)| w == 5)
            .map(|&(b, _, r, len)| (b, r, len))
            .collect();
        assert_eq!(
            k_half,
            base.iter()
                .map(|&(b, _, r, len)| (b, r, len))
                .collect::<Vec<(usize, usize, usize)>>(),
            "the K half of the split list is the base list, same order"
        );
        // K first at each (batch, rank): the sort's Reverse(width) puts the
        // K target of a rank ahead of the same rank's narrow target.
        let per_rank: BTreeMap<(usize, usize), Vec<usize>> =
            split
                .iter()
                .fold(BTreeMap::new(), |mut acc, &(b, w, r, _)| {
                    acc.entry((b, r)).or_default().push(w);
                    acc
                });
        for ((batch, rank), widths) in &per_rank {
            assert_eq!(
                widths,
                &vec![5, 2],
                "batch {batch} rank {rank}: K bought before the narrow width"
            );
        }
    }

    /// A width list captures each adapter boot target at each allowed
    /// width, widest first, and the completion log counts the graphs
    /// minted, not the batches claimed.
    #[test]
    fn adapter_targets_capture_each_allowed_width() {
        let widths = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                widths_seen: std::sync::Arc::clone(&widths),
                boot_targets: Some(vec![(2, 16), (4, 16)]),
                engage: true,
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.config.spec.k = 5;
        ex.config.spec.adaptive_widths = Some(vec![2, 3, 5]);
        let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
            ex.warmup_spec_graph_capture(&mut rt, &kv);
        });
        let seen = widths.lock().expect("uncontended");
        assert_eq!(
            seen.as_slice(),
            [5, 3, 2, 5, 3, 2],
            "each target captured at each allowed width, widest first"
        );
        let done = logs
            .lines()
            .find(|line| line.contains("spec graph capture warmup complete (adapter targets)"))
            .expect("the completion line");
        assert!(
            done.contains("captured=6"),
            "the log counts graphs minted, not batches: {done}"
        );
        assert!(
            done.contains("shape_hits=0") && done.contains("skipped_floor=0"),
            "no hit and no price skip: {done}"
        );
        let recorded = engine_core::Executor::captured_verify_costs(&ex);
        // Two targets, three widths each: one record per (width, rows,
        // length), in the sweep's order.
        let keyed: Vec<(usize, usize)> = recorded
            .iter()
            .map(|cost| (cost.width, cost.rows))
            .collect();
        assert_eq!(
            keyed,
            vec![(5, 2), (3, 2), (2, 2), (5, 4), (3, 4), (2, 4)],
            "one timed record per minted (width, rows)"
        );
        // The fake's replays are instant, so the proof the timing ran is
        // the device syncs it ends with.
        assert!(
            rt.synchronize_devices_calls() > 0,
            "the minted graphs were replayed for timing"
        );
        assert_eq!(kv.cache().stats().seated, 0, "every claim is released");
    }

    /// The width timing replays an export that cannot sample rows on greedy
    /// rows, which it accepts, and one that can on the capture batch's own.
    #[test]
    fn width_timing_replays_the_rows_the_export_serves() {
        let boot = |mef: Option<String>, samples_rows: bool| {
            let temperatures = std::sync::Arc::default();
            let (mut ex, kv, mut rt) = warmup_executor(
                WarmupRecorder {
                    boot_targets: Some(vec![(2, 16)]),
                    engage: true,
                    refuse_sampled_replays: !samples_rows,
                    replay_temperatures: std::sync::Arc::clone(&temperatures),
                    ..WarmupRecorder::default()
                },
                4,
                128,
            );
            if let Some(mef) = mef {
                ex.config.spec_mef_caps = engine_core::config::SpecMefCapabilitiesCache::default();
                ex.config.spec.spec_mef_path = mef;
            }
            ex.config.spec.k = 5;
            ex.config.spec.adaptive_widths = Some(vec![2, 5]);
            ex.warmup_spec_graph_capture(&mut rt, &kv);
            let costs = engine_core::Executor::captured_verify_costs(&ex);
            let temperatures = temperatures.lock().expect("uncontended").clone();
            (costs, temperatures)
        };

        let shared_sampling = spec_mef_declaring(
            "timed-shared-sampling",
            r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": false"#,
        );
        for mef in [None, Some(shared_sampling)] {
            let (costs, temperatures) = boot(mef, false);
            assert_eq!(costs.len(), 2, "both widths minted");
            assert!(
                costs.iter().all(|cost| cost.step_time_s.is_some()),
                "an export that cannot sample rows times every width: {costs:?}"
            );
            assert!(temperatures.iter().all(|&t| t == 0.0), "{temperatures:?}");
        }

        let mef = spec_mef_declaring(
            "timed-stochastic",
            r#""acceptance_mode": "stochastic", "per_row_sampling_acceptance": true"#,
        );
        let (costs, temperatures) = boot(Some(mef), true);
        assert!(costs.iter().all(|cost| cost.step_time_s.is_some()));
        assert!(
            temperatures.iter().any(|&t| t != 0.0),
            "a stochastic export keeps the batch's sampled rows: {temperatures:?}"
        );
    }

    /// The engine ladder (no adapter boot targets) captures each batch
    /// target at every allowed width, K first, and records each width.
    #[test]
    fn ladder_targets_capture_each_allowed_width() {
        let replays = std::sync::Arc::default();
        let widths = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                replays: std::sync::Arc::clone(&replays),
                widths_seen: std::sync::Arc::clone(&widths),
                engage: true,
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.config.spec.k = 5;
        ex.config.spec.adaptive_widths = Some(vec![2, 5]);
        ex.config.adaptive_speculative_cost_context_length = Some(31);
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        let seen = widths.lock().expect("uncontended");
        assert!(!seen.is_empty(), "the ladder captured at least one width");
        assert_eq!(seen[0], 5, "K is captured first");
        let at = |width: usize| seen.iter().filter(|&&w| w == width).count();
        assert!(
            seen.contains(&5) && seen.contains(&2),
            "both widths: {seen:?}"
        );
        assert_eq!(at(5), at(2), "each batch target captured at each width");
        let recorded = engine_core::Executor::captured_verify_costs(&ex);
        for width in [5, 2] {
            assert!(
                recorded
                    .iter()
                    .any(|cost| cost.width == width && cost.rows > 0),
                "width {width} recorded with rows: {recorded:?}"
            );
        }
        let replays = replays.lock().unwrap();
        assert!(
            replays
                .iter()
                .any(|r| r.kv.cache_lengths.as_slice() == [31, 31]),
            "two rows cross the page boundary during verify"
        );
        for replay in replays.iter() {
            assert_distinct_timing_pages(&replay.kv, ex.model.page_size, ex.config.spec.k);
        }
        assert_eq!(kv.cache().stats().seated, 0, "every claim is released");
    }

    /// A width list times every minted graph and records one cost per
    /// (width, rows, cache length); no list times nothing.
    #[test]
    fn warmup_times_each_minted_graph_only_with_a_width_list() {
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                boot_targets: Some(vec![(2, 16), (4, 16)]),
                engage: true,
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.config.spec.k = 5;
        // The cost length is read only with a width list.
        ex.config.adaptive_speculative_cost_context_length = Some(8);
        let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
            ex.warmup_spec_graph_capture(&mut rt, &kv);
        });
        assert!(
            !logs.contains("adaptive verify cost replays"),
            "no cost line without a width list: {logs}"
        );
        // No width list: mints happen, but no replay is timed.
        let recorded = engine_core::Executor::captured_verify_costs(&ex);
        assert!(
            recorded.iter().all(|cost| cost.cache_length == 16),
            "without a list each record keeps its capture length: {recorded:?}"
        );
        assert!(
            !recorded.is_empty(),
            "the minted graphs are recorded without a list"
        );
        assert!(
            recorded.iter().all(|cost| cost.step_time_s.is_none()),
            "no replay is timed without a width list: {recorded:?}"
        );
        assert_eq!(
            rt.synchronize_devices_calls(),
            0,
            "no replay is timed without a width list"
        );

        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                boot_targets: Some(vec![(2, 16), (4, 16)]),
                engage: true,
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.config.spec.k = 5;
        ex.config.spec.adaptive_widths = Some(vec![2, 5]);
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        let recorded = engine_core::Executor::captured_verify_costs(&ex);
        assert!(!recorded.is_empty(), "the width list mints graphs to time");
        // The fake's replays are instant, so the device syncs prove
        // the timing ran: one warm-up and three replays per graph.
        assert!(
            rt.synchronize_devices_calls() >= 4 * recorded.len(),
            "each minted graph was replayed for timing: {} syncs for {} graphs",
            rt.synchronize_devices_calls(),
            recorded.len()
        );
        assert!(
            recorded.iter().all(|cost| cost.step_time_s.is_some()),
            "each minted graph was timed: {recorded:?}"
        );
        assert!(
            recorded.iter().all(|cost| cost.cache_length > 0),
            "each record carries its claim's length: {recorded:?}"
        );
        assert_eq!(kv.cache().stats().seated, 0, "every claim is released");
    }

    /// A floor times no minted graph below it and every one at or above it:
    /// below the floor the scheduler runs one width, so its timing is never
    /// read.
    #[test]
    fn width_timing_skips_rows_below_the_adaptive_floor() {
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                boot_targets: Some(vec![(2, 16), (4, 16)]),
                engage: true,
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.config.spec.k = 5;
        ex.config.spec.adaptive_widths = Some(vec![2, 5]);
        ex.config.adaptive_speculative_min_batch_size = Some(3);
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        let recorded = engine_core::Executor::captured_verify_costs(&ex);
        assert!(!recorded.is_empty(), "the sweep minted graphs");
        for cost in &recorded {
            if cost.rows < 3 {
                assert!(
                    cost.step_time_s.is_none(),
                    "a below-floor entry is never timed: {cost:?}"
                );
            } else {
                assert!(
                    cost.step_time_s.is_some(),
                    "an at-or-above-floor entry is timed: {cost:?}"
                );
            }
        }
        assert_eq!(kv.cache().stats().seated, 0, "every claim is released");
    }

    /// A refused replay in a later sampling bucket does not erase the
    /// timing an earlier bucket recorded at the same key: the first timed
    /// value wins.
    #[test]
    fn a_refused_replay_keeps_the_first_buckets_timing() {
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                boot_targets: Some(vec![(2, 16)]),
                engage: true,
                sampling_buckets: Some(vec![(1, 1.0), (-1, 0.9)]),
                // The first bucket's warm-up and replays succeed (four
                // calls per width); every replay of the second bucket is
                // refused.
                refuse_replays_after: Some(8),
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.config.spec.k = 5;
        ex.config.spec.adaptive_widths = Some(vec![2, 5]);
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        let recorded = engine_core::Executor::captured_verify_costs(&ex);
        assert!(
            recorded.iter().all(|cost| cost.step_time_s.is_some()),
            "the refused second bucket kept the first bucket's timing: {recorded:?}"
        );
        assert_eq!(kv.cache().stats().seated, 0, "every claim is released");
    }

    #[test]
    fn width_timing_runs_at_the_cost_length_clamped_to_each_capture() {
        let replays = std::sync::Arc::default();
        let cached_lengths = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                boot_targets: Some(vec![(2, 16), (2, 64), (4, 16)]),
                engage: true,
                replays: std::sync::Arc::clone(&replays),
                cached_lengths: std::sync::Arc::clone(&cached_lengths),
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.config.spec.k = 5;
        ex.config.spec.adaptive_widths = Some(vec![2, 5]);
        ex.config.adaptive_speculative_cost_context_length = Some(32);
        let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
            ex.warmup_spec_graph_capture(&mut rt, &kv);
        });
        let line = logs
            .lines()
            .find(|line| line.contains("adaptive verify cost replays"))
            .expect("one boot line names the cost length");
        assert!(line.contains("cost_context_length=32"), "{line}");
        let captured: Vec<usize> = cached_lengths
            .lock()
            .expect("uncontended")
            .iter()
            .map(|rows| rows[0])
            .collect();
        assert_eq!(
            captured,
            [16, 16, 64, 64, 16, 16],
            "capture keeps its lengths"
        );
        let costs = engine_core::Executor::captured_verify_costs(&ex);
        assert!(
            costs.iter().all(|cost| cost.step_time_s.is_some()),
            "every entry is timed: {costs:?}"
        );
        let keyed: Vec<(usize, usize, usize)> = costs
            .iter()
            .map(|cost| (cost.width, cost.rows, cost.cache_length))
            .collect();
        assert_eq!(
            keyed,
            [(5, 2, 32), (2, 2, 32), (5, 4, 16), (2, 4, 16)],
            "one entry per (width, rows) at the clamped cost length"
        );
        let replays = replays.lock().expect("uncontended");
        assert!(
            replays
                .iter()
                .any(|r| r.kv.cache_lengths.as_slice() == [32, 32]),
            "two full contexts replay on one replica"
        );
        for replay in replays.iter() {
            let lengths = &replay.kv.cache_lengths;
            assert!(
                lengths.iter().all(|&len| len == lengths[0]) && [16, 32].contains(&lengths[0]),
                "every row has the clamped cost length: {lengths:?}"
            );
            assert_distinct_timing_pages(&replay.kv, ex.model.page_size, ex.config.spec.k);
        }
        assert_eq!(kv.cache().stats().seated, 0, "every claim is released");
    }

    #[test]
    fn a_refused_timing_replay_releases_its_claim() {
        let calls = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                boot_targets: Some(vec![(2, 32)]),
                engage: true,
                refuse_replays_after: Some(1),
                replay_calls: std::sync::Arc::clone(&calls),
                ..WarmupRecorder::default()
            },
            2,
            64,
        );
        ex.config.spec.adaptive_widths = Some(vec![1, 2]);
        let cache = kv.cache().clone();
        rt.set_device_wait_hook(move |_| assert_eq!(cache.stats().seated, 2));
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        assert_eq!(*calls.lock().unwrap(), 3);
        assert_eq!(rt.synchronize_devices_calls(), 3);
        let costs = engine_core::Executor::captured_verify_costs(&ex);
        assert_eq!(costs.len(), 2);
        assert!(costs.iter().all(|cost| cost.step_time_s.is_none()));
        assert_eq!(kv.cache().stats().seated, 0);
    }

    #[test]
    fn timing_zeros_fresh_pages_before_the_first_verify() {
        use engine_core::test_util::FakeBridge;
        use engine_kv::{UnifiedKvCache, pool::testing::TestSpec};

        let spec = TestSpec::new()
            .full("kv", 1)
            .zero_fresh()
            .page_size(16)
            .max_seq_len(32)
            .max_batch(1);
        let cache = UnifiedKvCache::for_test(spec.spec(), spec.pool_bytes(4));
        let mut rt = FakeBridge::new()
            .with_graph_recording()
            .with_copy_ordering();
        cache.allocate(&mut rt).unwrap();
        let kv = UnifiedKv::new(cache);
        let mut config = Config {
            enable_graph_capture: true,
            max_batch_size: 1,
            max_seq_len: 32,
            ..Config::default()
        };
        config.spec.enabled = true;
        config.spec.adaptive_widths = Some(vec![config.spec.k]);
        let mut ex = Executor::new(&config, &ModelParams::default());
        let replays = Arc::default();
        ex.max_spec_executor = Some(Box::new(WarmupRecorder {
            replays: Arc::clone(&replays),
            boot_targets: Some(vec![(1, 15)]),
            engage: true,
            stage_and_capture: true,
            ..WarmupRecorder::default()
        }));
        ex.warmup_spec_graph_capture(&mut rt, &kv);

        let order = rt.execution_order();
        let zeros_before = |event| {
            let at = order.iter().position(|&op| op == event).unwrap();
            order[..at].iter().filter(|&&op| op == "zero").count()
        };
        let ranges = rt.zero_tensor_range_calls();
        let timing = &ranges[zeros_before("capture")..zeros_before("replay")];
        let leaf = kv.group_leaf(0);
        let page_bytes = usize::try_from(kv.cache().leaf_binding(leaf).page_bytes).unwrap();
        let plan = kv.cache().plan();
        let leaf = engine_kv::pool::LeafId(leaf.0);
        for &page in &replays.lock().unwrap()[0].kv.lookup_table[..2] {
            let start = usize::try_from(plan.block_offset(leaf, page).expect("layout")).unwrap();
            assert!(
                timing.iter().any(|range| range.byte_offset <= start
                    && start + page_bytes <= range.byte_offset + range.byte_len),
                "timing page {page} was not zeroed before verify"
            );
        }
    }

    #[test]
    fn a_refused_timing_claim_leaves_both_widths_untimed() {
        let replays = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                boot_targets: Some(vec![(4, 30_000)]),
                engage: true,
                replays: std::sync::Arc::clone(&replays),
                ..WarmupRecorder::default()
            },
            4,
            32_768,
        );
        ex.config.spec.adaptive_widths = Some(vec![1, 2]);
        ex.config.adaptive_speculative_cost_context_length = Some(30_000);
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        let costs = engine_core::Executor::captured_verify_costs(&ex);
        assert_eq!(costs.len(), 2);
        for width in [1, 2] {
            assert!(costs.iter().any(|cost| cost.width == width
                && cost.cache_length == 30_000
                && cost.step_time_s.is_none()));
        }
        assert!(replays.lock().unwrap().is_empty());
        assert_eq!(kv.cache().stats().seated, 0);
    }

    /// The per-width price check skips a later width whose capture would
    /// breach the floor, and the completion log carries the skip.
    #[test]
    fn adapter_sweep_price_skips_a_width_from_the_log() {
        let widths = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                widths_seen: std::sync::Arc::clone(&widths),
                boot_targets: Some(vec![(2, 16), (4, 16)]),
                engage: true,
                drop_free_mef: Some("warmup_price"),
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.config.spec.k = 5;
        ex.config.spec.adaptive_widths = Some(vec![2, 5]);
        // Every capture makes the same MEF resident, so the running per-row
        // cost prices the second target's narrow width out.
        let floor = rt.capture_headroom().first().copied().unwrap_or(0);
        rt.set_device_memory(vec![(1 << 30, floor + 16384)]);
        rt.set_mef_resident_bytes("warmup_price", 4096);
        let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
            ex.warmup_spec_graph_capture(&mut rt, &kv);
        });
        let seen = widths.lock().expect("uncontended");
        assert_eq!(
            seen.as_slice(),
            [5, 2, 5],
            "the price check skipped the second target's narrow width"
        );
        let done = logs
            .lines()
            .find(|line| line.contains("spec graph capture warmup complete (adapter targets)"))
            .expect("the completion line");
        assert!(
            done.contains("skipped_floor=1"),
            "the log carries the price skip: {done}"
        );
        assert!(
            done.contains("stopped_for_memory=false"),
            "the floor itself never tripped: {done}"
        );
        assert_eq!(kv.cache().stats().seated, 0, "the claim is released");
    }

    /// The free-memory floor stops the sweep between two widths of one
    /// batch, and the completion log reports the stop and the mints.
    #[test]
    fn the_floor_stops_the_sweep_between_widths_of_one_batch() {
        let widths = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                widths_seen: std::sync::Arc::clone(&widths),
                boot_targets: Some(vec![(2, 16)]),
                engage: true,
                drop_free_mef: Some("warmup_floor"),
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.config.spec.k = 5;
        ex.config.spec.adaptive_widths = Some(vec![2, 5]);
        // The first width's capture makes a MEF resident that drops the room
        // to zero, so the second width stops the sweep.
        let floor = rt.capture_headroom().first().copied().unwrap_or(0);
        rt.set_device_memory(vec![(1 << 30, floor + 4096)]);
        rt.set_mef_resident_bytes("warmup_floor", 8192);
        let logs = engine_core::test_logs::captured_logs(tracing::Level::INFO, || {
            ex.warmup_spec_graph_capture(&mut rt, &kv);
        });
        let seen = widths.lock().expect("uncontended");
        assert_eq!(seen.as_slice(), [5], "the floor stopped before width 2");
        let done = logs
            .lines()
            .find(|line| line.contains("spec graph capture warmup complete (adapter targets)"))
            .expect("the completion line");
        assert!(
            done.contains("stopped_for_memory=true"),
            "the log reports the floor stop: {done}"
        );
        assert!(
            done.contains("captured=1"),
            "the log counts the one mint: {done}"
        );
        assert_eq!(kv.cache().stats().seated, 0, "the claim is released");
    }

    /// A padded replay looks up the key of its records re-derived at the
    /// padded size, so on a real KV cache that key must be the one warmup
    /// captured the padded size under when its row 0 reaches as far.
    #[test]
    fn a_padded_batch_keys_as_the_warmup_shape_it_pads_to() {
        use crate::{
            gemma_mtp_spec_step_executor::{spec_capture_key, spec_capture_key_for},
            kv_leaves::KvSrc,
            unified_warmup::{WarmRow, claim},
        };

        let config = Config {
            max_batch_size: 32,
            max_seq_len: 8192,
            ..Config::default()
        };
        let model = ModelParams {
            kv_cache_configs: smallvec![engine_core::KVCacheConfig {
                num_layers: 2,
                num_kv_heads: 4,
                head_dim: 32,
                ..Default::default()
            }],
            page_size: 16,
            ..ModelParams::default()
        };
        let (kv, _) = crate::kv_leaves::test_models::unified_for(&config, &model, 256 << 20);

        // Two live rows, one reaching 4000 keys and one 10.
        let ids = [RequestId(1), RequestId(2)];
        let rows = [4000_usize, 10].map(|cache_len| WarmRow {
            replica: 0,
            cache_len,
            query_len: 1,
            prefill: false,
        });
        let (_held, steps) = claim(&kv, &ids, &rows).expect("the pool holds the rows");
        let mut real = ReadyBatch::default();
        for (id, row) in ids.iter().zip(&rows) {
            real.sequences.push(SequenceInfo {
                id: *id,
                active_tokens: smallvec![0],
                cached_token_count: row.cache_len,
                ..Default::default()
            });
        }
        real.attach_kv_steps(steps, kv.bindings());

        // At 4000 keys the fan-out is 8 at 2 rows, 4 at 8, and 1 at any
        // size for a short row 0, so both halves of the key are exercised.
        let size = 8;
        let (warmup, _warm_held) =
            claim_spec_capture_batch(&kv, size, 4000).expect("the pool holds the shape");
        let src = KvSrc::new(&kv);
        let real_rows: Vec<(u32, u32)> = rows
            .iter()
            .map(|row| (1, u32::try_from(row.cache_len).expect("fits u32")))
            .collect();
        let padded = src.padded_dispatch_metadata(&real_rows, size, 1);
        // The KV layer's records over the padded rows are the ones re-derived
        // from the real step's bounds at the padded size.
        let ml = &real.kv_inputs.classes[0].max_lengths;
        assert_eq!(padded, kv.group_dispatch_at([ml[0], ml[1]], size));
        let padded_key = spec_capture_key_for(src, &padded, size).expect("keyed");
        assert_eq!(
            Some(padded_key.clone()),
            spec_capture_key(&warmup, size, src)
        );
        assert_ne!(
            spec_capture_key(&real, size, src),
            Some(padded_key),
            "the fixture must move the fan-out between 2 and 8 rows",
        );
    }

    /// A DP engine's capture claim spreads its rows across the replicas the
    /// scheduler's way — the remainder one row each on the early replicas —
    /// and stamps the `data_parallel_splits` the block adapter's padding
    /// then leans on (`batch.data_parallel_splits.len() == scratch.len() + 1`),
    /// including when the batch is smaller than the replica count and the
    /// later replicas hold nothing. The shape's length sits on every
    /// non-empty replica's first row, so each replica's keyed split-K reads
    /// the reach the shape names.
    #[test]
    fn a_dp8_capture_claim_spreads_and_splits_like_a_serving_batch() {
        let config = Config {
            device_ordinals: (0..8).collect(),
            max_batch_size: 64,
            max_seq_len: 8192,
            ..Config::default()
        };
        let model = ModelParams {
            data_parallel: 8,
            kv_cache_configs: smallvec![engine_core::KVCacheConfig {
                num_layers: 2,
                num_kv_heads: 4,
                head_dim: 32,
                ..Default::default()
            }],
            page_size: 16,
            ..ModelParams::default()
        };
        let (kv, _rt) = crate::kv_leaves::test_models::unified_for(&config, &model, 1 << 30);
        assert_eq!(kv.replicas(), 8);

        let spread = |batch_size: usize| {
            let (batch, held) =
                claim_spec_capture_batch(&kv, batch_size, 4000).expect("the pool holds the rows");
            crate::unified_warmup::release(&kv, &held);
            batch
        };
        let batch = spread(11);
        assert_eq!(batch.batch_size(), 11);
        // 11 rows over 8 replicas: one row each, the remainder 3 one row
        // each on replicas 0-2.
        assert_eq!(
            batch.data_parallel_splits.as_slice(),
            [0, 2, 4, 6, 7, 8, 9, 10, 11],
            "the remainder lands on the early replicas",
        );
        assert!(crate::dp_spec::replica_row_bounds_valid(
            &batch.data_parallel_splits,
            11,
            8,
            64,
        ));
        for bounds in batch.data_parallel_splits.windows(2) {
            for row in bounds[0]..bounds[1] {
                let expect = if row == bounds[0] { 4000 } else { 1 };
                assert_eq!(
                    batch.sequences[row].cached_token_count, expect,
                    "the replica's first row holds the shape's length",
                );
            }
        }
        // A batch smaller than the replica count: one row on each early
        // replica, the later replicas empty.
        let small = spread(3);
        assert_eq!(
            small.data_parallel_splits.as_slice(),
            [0, 1, 2, 3, 3, 3, 3, 3, 3],
        );

        let counts: Vec<_> = batch
            .kv_steps
            .iter()
            .map(|step| step.rows_total())
            .collect();
        let (mut timing, held) =
            crate::unified_warmup::claim_verify_rows(&kv, &counts, 32, 2, 0, None).unwrap();
        assert_eq!(timing.data_parallel_splits, batch.data_parallel_splits);
        let inputs = crate::mixed_verify_conformance::verify_inputs(&mut timing, 2, 2);
        let scratch: Vec<_> = (0..kv.replicas())
            .map(crate::dp_spec::pad_scratch_id)
            .collect();
        let padded = crate::dp_spec::pad_replicas(&timing, &inputs, &scratch, Some(&kv));
        let class = padded.batch.kv_inputs.class0();
        let null = kv.bindings()[usize::from(kv.group_leaf(0).0)].null_id;
        assert_eq!(class.cache_lengths.len(), 16);
        for (i, row) in class.lookup_table.chunks_exact(class.lut_width).enumerate() {
            if padded.rows.contains(&i) {
                assert_eq!(class.cache_lengths[i], 32);
                assert!(row[..3].iter().all(|&page| page != null));
            } else {
                assert_eq!(class.cache_lengths[i], 0);
                assert!(row.iter().all(|&page| page == null));
            }
        }
        crate::unified_warmup::release(&kv, &held);
        assert_eq!(kv.cache().stats().seated, 0);
    }

    /// Padding is offered to the adapter only once a capture engaged.
    #[test]
    fn capture_padding_is_offered_only_after_a_capture_engages() {
        let run = |engage: bool, accept_padding: bool| {
            let offers = std::sync::Arc::default();
            let (mut ex, kv, mut rt) = warmup_executor(
                WarmupRecorder {
                    padding_offers: std::sync::Arc::clone(&offers),
                    engage,
                    accept_padding,
                    ..WarmupRecorder::default()
                },
                4,
                128,
            );
            ex.warmup_spec_graph_capture(&mut rt, &kv);
            *std::sync::Mutex::lock(&offers).expect("uncontended")
        };
        assert_eq!(run(true, true), 1, "armed once after the sweep");
        assert_eq!(
            run(true, false),
            0,
            "an adapter that cannot pad is never offered"
        );
        assert_eq!(run(false, true), 0, "nothing captured: nothing to pad to");
    }

    /// The batch sizes a warmup over `max_batch` seats hands the adapter.
    fn warmup_batch_sizes(
        accept_padding: bool,
        max_batch: usize,
    ) -> std::collections::BTreeSet<usize> {
        let cached_lengths = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                cached_lengths: std::sync::Arc::clone(&cached_lengths),
                engage: true,
                accept_padding,
                ..WarmupRecorder::default()
            },
            max_batch,
            128,
        );
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        let shapes = cached_lengths.lock().expect("uncontended");
        shapes.iter().map(Vec::len).collect()
    }

    /// An adapter that replays only exact batch sizes, such as the block
    /// adapter, must be offered every batch size: on the padded
    /// ladder, batches of 3, 5, 6 and 7 at 8 seats would all decode eager.
    /// The model's own state pool does not decide it -- the fixture has one.
    #[test]
    fn an_adapter_that_cannot_pad_captures_every_batch_size() {
        assert_eq!(
            warmup_batch_sizes(false, 8),
            (1..=8).collect::<std::collections::BTreeSet<_>>(),
        );
        assert_eq!(
            warmup_batch_sizes(true, 8),
            std::collections::BTreeSet::from([1, 2, 4, 8]),
            "a padding adapter keeps the sparse ladder",
        );
    }

    /// Capture warmup must hand the adapter NON-GREEDY rows: greedy ones bake
    /// `nn/topk.mojo`'s allocating branch into the captured graph.
    #[test]
    #[allow(clippy::float_cmp)] // Exact match on the literal the builder sets.
    fn capture_warmup_hands_the_adapter_nongreedy_rows() {
        let mut config = Config {
            enable_graph_capture: true,
            max_batch_size: 2,
            max_seq_len: 128,
            ..Config::default()
        };
        config.spec.enabled = true;
        config.spec.k = 2;
        let model = ModelParams {
            name: "google/gemma-4-31B-it".into(),
            kv_cache_configs: smallvec![engine_core::KVCacheConfig {
                num_layers: 2,
                num_kv_heads: 4,
                head_dim: 32,
                ..Default::default()
            }],
            page_size: 16,
            ..ModelParams::default()
        };

        let temperatures = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut ex = Executor::new(&config, &model);
        ex.max_spec_executor = Some(Box::new(WarmupRecorder {
            temperatures: std::sync::Arc::clone(&temperatures),
            ..WarmupRecorder::default()
        }));

        let (kv, mut rt) = crate::kv_leaves::test_models::unified_for(&config, &model, 64 << 20);
        ex.warmup_spec_graph_capture(&mut rt, &kv);

        let seen = temperatures.lock().expect("uncontended");
        assert!(!seen.is_empty(), "warmup captured no shape");
        assert!(
            seen.iter().all(|t| *t == 1.0),
            "capture warmup handed greedy rows: {seen:?}",
        );
    }

    /// An executor with no spec adapter wired has no graph to capture, so it
    /// must not claim capture.
    #[test]
    fn spec_owns_capture_needs_a_wired_adapter() {
        let mut config = Config {
            enable_graph_capture: true,
            ..Config::default()
        };
        config.spec.enabled = true;
        let model = ModelParams {
            name: "google/gemma-4-31B-it".into(),
            ..ModelParams::default()
        };

        assert!(
            !Executor::new(&config, &model).spec_owns_capture(),
            "no adapter is wired, so there is nothing to own capture with",
        );

        let mut ex = Executor::new(&config, &model);
        ex.max_spec_executor = Some(Box::new(
            crate::gemma_mtp_spec_step_executor::GemmaMtpSpecStepExecutor::new_unavailable(),
        ));
        assert!(ex.spec_owns_capture());
    }

    /// An adapter that refuses batches above a limit is never offered them:
    /// the exact ladder sweeps its largest end runs last and back to back, so
    /// refusals there would read as a full graph pool and end the sweep
    /// before batch 1's bands.
    #[test]
    fn warmup_stops_at_the_adapters_capture_limit() {
        let max_seq_len = 8192;
        let cached_lengths = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                cached_lengths: std::sync::Arc::clone(&cached_lengths),
                engage: true,
                capture_limit: Some(4),
                ..WarmupRecorder::default()
            },
            8,
            max_seq_len,
        );
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        let shapes = cached_lengths.lock().expect("uncontended");
        let offered = |batch: usize| shapes.iter().filter(|rows| rows.len() == batch).count();

        assert!(
            shapes.iter().all(|rows| rows.len() <= 4),
            "offered a batch above the limit"
        );
        let batch_1_shapes = engine_kv::CaptureGeometry::from_registry(&ex.config, &ex.model)
            .reachable_partition_shapes(kv.cache().sm_count(), 1)
            .len();
        assert!(batch_1_shapes > 2, "the fixture must give batch 1 bands");
        assert_eq!(offered(1), batch_1_shapes, "batch 1 keeps its bands");
    }

    /// The adapter-targets sweep must tell a hit from a capture: a boot
    /// target naming a shape the adapter already holds engages without
    /// minting, so it covers its batch but must not grow the captured
    /// count -- and it still claims, engages and releases like any target.
    #[test]
    fn adapter_boot_targets_count_a_held_shape_as_covered_not_captured() {
        let mints = std::sync::Arc::default();
        let cached_lengths = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                mints: std::sync::Arc::clone(&mints),
                cached_lengths: std::sync::Arc::clone(&cached_lengths),
                boot_targets: Some(vec![(2, 64), (2, 64), (1, 64)]),
                hold_shapes: true,
                engage: true,
                ..WarmupRecorder::default()
            },
            4,
            128,
        );
        ex.warmup_spec_graph_capture(&mut rt, &kv);

        assert_eq!(
            *mints.lock().expect("uncontended"),
            2,
            "the re-offered shape hit; only the two distinct targets minted",
        );
        assert_eq!(
            cached_lengths.lock().expect("uncontended").len(),
            3,
            "a hit is still claimed and handed to the adapter",
        );
        assert_eq!(kv.cache().stats().seated, 0, "every claim is released");
    }

    /// Boot capture hands the adapter the allowed widths per claimed batch:
    /// K with no schedule, the schedule's width at its widest replica with one.
    #[test]
    fn boot_capture_hands_the_adapter_the_allowed_verify_widths() {
        for (schedule, expected) in [
            (None, [2, 2, 2]),
            (
                Some(
                    r#"[{"batch_start":1,"batch_end":1,"num_tokens":2},
                        {"batch_start":2,"batch_end":4,"num_tokens":1}]"#,
                ),
                [2, 1, 1],
            ),
        ] {
            let widths = std::sync::Arc::default();
            let (mut ex, kv, mut rt) = warmup_executor(
                WarmupRecorder {
                    widths_seen: std::sync::Arc::clone(&widths),
                    boot_targets: Some(vec![(1, 64), (2, 64), (2, 32)]),
                    engage: true,
                    ..WarmupRecorder::default()
                },
                4,
                128,
            );
            ex.config.num_speculative_tokens_per_batch_size =
                schedule.map(|json| json.parse().expect("a valid schedule"));
            ex.warmup_spec_graph_capture(&mut rt, &kv);
            assert_eq!(
                *widths.lock().expect("uncontended"),
                expected,
                "{schedule:?}",
            );
        }
    }

    #[test]
    fn boot_planning_asks_the_adapter_at_each_scheduled_width() {
        let wide = vec![(4, 32), (1, 16), (2, 32), (2, 32), (3, 32)];
        let recorder = WarmupRecorder {
            boot_targets_by_width: BTreeMap::from([
                (
                    1,
                    vec![(1, 64), (2, 64), (2, 48), (2, 64), (3, 64), (4, 64)],
                ),
                (2, wide.clone()),
            ]),
            engage: true,
            ..WarmupRecorder::default()
        };
        let planned = Arc::clone(&recorder.planned_widths);
        let captured = Arc::clone(&recorder.held);
        let widths = Arc::clone(&recorder.widths_seen);
        let (mut ex, kv, mut rt) = warmup_executor(recorder, 4, 128);
        ex.config.num_speculative_tokens_per_batch_size = Some(
            r#"[{"batch_start":1,"batch_end":1,"num_tokens":2},
                {"batch_start":2,"batch_end":4,"num_tokens":1}]"#
                .parse()
                .expect("a valid schedule"),
        );
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        assert_eq!(*planned.lock().expect("uncontended"), [2, 1]);
        assert_eq!(
            *captured.lock().expect("uncontended"),
            [(1, 16), (2, 64), (2, 48), (3, 64), (4, 64)]
        );
        assert_eq!(*widths.lock().expect("uncontended"), [2, 1, 1, 1, 1]);

        planned.lock().expect("uncontended").clear();
        captured.lock().expect("uncontended").clear();
        ex.config.num_speculative_tokens_per_batch_size = None;
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        assert_eq!(*planned.lock().expect("uncontended"), [ex.config.spec.k]);
        assert_eq!(*captured.lock().expect("uncontended"), wide);
    }

    #[test]
    fn boot_planning_asks_the_adapter_at_each_adaptive_width() {
        let recorder = WarmupRecorder {
            boot_targets: Some(Vec::new()),
            ..WarmupRecorder::default()
        };
        let planned = Arc::clone(&recorder.planned_widths);
        let (mut ex, kv, mut rt) = warmup_executor(recorder, 1, 128);
        ex.config.spec.adaptive_widths = Some(vec![1, 2]);
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        assert_eq!(*planned.lock().expect("uncontended"), [2, 1]);
    }

    #[test]
    fn a_replay_miss_leaves_the_minted_width_untimed() {
        let recorder = WarmupRecorder {
            boot_targets: Some(vec![(1, 64)]),
            refuse_replays_after: Some(0),
            engage: true,
            ..WarmupRecorder::default()
        };
        let (mut ex, kv, mut rt) = warmup_executor(recorder, 1, 128);
        ex.config.spec.adaptive_widths = Some(vec![2]);
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        let costs = engine_core::Executor::captured_verify_costs(&ex);
        assert_eq!(costs.len(), 1);
        assert!(costs[0].step_time_s.is_none());
    }

    #[test]
    fn per_row_cost_probes_keep_the_full_proposals_at_a_narrow_budget() {
        let recorder = WarmupRecorder {
            boot_targets: Some(vec![(1, 64)]),
            engage: true,
            ..WarmupRecorder::default()
        };
        let probes = Arc::clone(&recorder.replays);
        let (mut ex, kv, mut rt) = warmup_executor(recorder, 1, 128);
        ex.config.spec_mef_caps = engine_core::config::SpecMefCapabilitiesCache::default();
        ex.config.spec.spec_mef_path = spec_mef_declaring(
            "per-row-cost-width",
            r#""acceptance_mode": "stochastic", "per_row_verify": true"#,
        );
        ex.config.spec.adaptive_widths = Some(vec![1, 2]);
        assert!(ex.config.per_row_verify_in_effect());
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        assert!(
            probes
                .lock()
                .expect("uncontended")
                .iter()
                .any(|p| p.budget == 1 && p.kv.max_lengths[0] == 3)
        );
        let costs = engine_core::Executor::captured_verify_costs(&ex);
        assert!(
            costs
                .iter()
                .any(|c| c.width == 1 && c.step_time_s.is_some())
        );
    }

    #[test]
    fn a_memory_floor_keeps_the_cold_start_width_at_the_adaptive_floor() {
        let recorder = WarmupRecorder {
            boot_targets_by_width: BTreeMap::from([(1, vec![(4, 125)]), (5, vec![(4, 121)])]),
            engage: true,
            drop_free_mef: Some("warmup_floor"),
            ..WarmupRecorder::default()
        };
        let widths = Arc::clone(&recorder.widths_seen);
        let (mut ex, kv, mut rt) = warmup_executor(recorder, 4, 256);
        ex.config.spec.k = 5;
        ex.config.spec.adaptive_widths = Some(vec![1, 5]);
        ex.config.adaptive_speculative_min_batch_size = Some(4);
        let floor = rt.capture_headroom().first().copied().unwrap_or(0);
        rt.set_device_memory(vec![(1 << 30, floor + 4096)]);
        rt.set_mef_resident_bytes("warmup_floor", 8192);
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        assert_eq!(*widths.lock().unwrap(), [5]);
        assert_eq!(kv.cache().stats().seated, 0);
    }

    #[test]
    fn shared_claims_keep_each_planned_width_and_its_run_start() {
        let recorder = WarmupRecorder {
            boot_targets_by_width: BTreeMap::from([
                (1, vec![(2, 16), (2, 64)]),
                (2, vec![(2, 64), (2, 96)]),
            ]),
            boot_run_starts: BTreeMap::from([(1, vec![0, 16]), (2, vec![40, 64])]),
            boot_claims: BTreeMap::from([(2, vec![40, 64])]),
            engage: true,
            ..WarmupRecorder::default()
        };
        let widths = Arc::clone(&recorder.widths_seen);
        let claims = Arc::clone(&recorder.held);
        let (mut ex, kv, mut rt) = warmup_executor(recorder, 2, 128);
        ex.config.spec.adaptive_widths = Some(vec![1, 2]);
        ex.config.adaptive_speculative_cost_context_length = Some(32);
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        assert_eq!(
            *claims.lock().expect("uncontended"),
            [(2, 64), (2, 64), (2, 64), (2, 16)]
        );
        assert_eq!(*widths.lock().expect("uncontended"), [2, 1, 2, 1]);
        let costs = engine_core::Executor::captured_verify_costs(&ex);
        let timed: Vec<_> = costs
            .iter()
            .map(|c| (c.width, c.cache_length, c.step_time_s.is_some()))
            .collect();
        assert_eq!(timed, [(2, 32, false), (1, 32, true)]);
    }

    /// Four rows over two replicas leave the widest replica two rows, so the
    /// schedule's one-to-two-row width covers every batch and the plan keeps
    /// that one width, not the wider one the whole batch would pick.
    #[test]
    fn one_scheduled_width_keeps_the_plan_for_the_widest_replica() {
        let targets = vec![(4, 64), (1, 16), (4, 64)];
        let recorder = WarmupRecorder {
            boot_targets: Some(targets.clone()),
            engage: true,
            ..WarmupRecorder::default()
        };
        let planned = Arc::clone(&recorder.planned_widths);
        let captured = Arc::clone(&recorder.held);
        let widths = Arc::clone(&recorder.widths_seen);
        let model = ModelParams {
            data_parallel: 2,
            ..test_models::model(test_models::Shape::default())
        };
        let (mut ex, kv, mut rt) = warmup_executor_for_model(recorder, 4, 128, &model);
        assert_eq!(kv.replicas(), 2);
        ex.config.num_speculative_tokens_per_batch_size = Some(
            r#"[{"batch_start":1,"batch_end":2,"num_tokens":1},
                {"batch_start":3,"batch_end":4,"num_tokens":2}]"#
                .parse()
                .expect("a valid schedule"),
        );
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        assert_eq!(*planned.lock().expect("uncontended"), [1]);
        assert_eq!(*captured.lock().expect("uncontended"), targets);
        assert_eq!(*widths.lock().expect("uncontended"), [1, 1, 1]);
    }

    /// Under DP a skipped target still owns its widest-replica row count: a
    /// timed cost at that count is untimed when any target behind it is short.
    #[test]
    fn a_skipped_target_sharing_a_widest_replica_count_leaves_its_cost_untimed() {
        let recorder = WarmupRecorder {
            engage: true,
            ..WarmupRecorder::default()
        };
        let mints = Arc::clone(&recorder.mints);
        let model = ModelParams {
            data_parallel: 2,
            ..test_models::model(test_models::Shape::default())
        };
        let (mut ex, kv, mut rt) = warmup_executor_for_model(recorder, 4, 128, &model);
        assert_eq!(kv.replicas(), 2);
        ex.config.spec.adaptive_widths = Some(vec![2]);
        // Two rows and one row both put one row on the widest replica; the
        // memory floor stops the sweep after the first capture.
        let room = |_: &dyn RuntimeBridge| usize::from(*mints.lock().expect("uncontended") == 0);
        let targets = from_zero(&[2], &[(2, 64), (1, 16)]);
        ex.warmup_adapter_capture_targets(&mut rt, &kv, &targets, &room);
        let captured_costs = engine_core::Executor::captured_verify_costs(&ex);
        assert!(
            !captured_costs.is_empty(),
            "the captured target records a cost"
        );
        assert!(
            captured_costs.iter().all(|cost| cost.step_time_s.is_none()),
            "the skipped target's uncovered plan leaves the shared count untimed: {captured_costs:?}"
        );
    }

    #[test]
    fn adapter_projection_excludes_initialization_and_hits_and_skips_large_rungs() {
        let recorder = WarmupRecorder {
            engage: true,
            hold_shapes: true,
            ..Default::default()
        };
        let held = recorder.held.clone();
        let offered = recorder.cached_lengths.clone();
        let (mut ex, kv, mut rt) = warmup_executor(recorder, 32, 128);
        let free = |_: &dyn RuntimeBridge| {
            let held = held.lock().unwrap();
            1000 - if held.is_empty() { 0 } else { 400 }
                - held
                    .iter()
                    .skip(1)
                    .map(|(rows, _)| rows * 10)
                    .sum::<usize>()
        };
        // A 300-byte floor: warmup spends only the room above it.
        let room = |rt: &dyn RuntimeBridge| free(rt).saturating_sub(300);
        ex.warmup_adapter_capture_targets(
            &mut rt,
            &kv,
            &from_zero(&[2], &[(1, 0), (2, 0), (2, 0), (32, 0), (4, 0)]),
            &room,
        );
        assert_eq!(
            offered
                .lock()
                .unwrap()
                .iter()
                .map(Vec::len)
                .collect::<Vec<_>>(),
            [1, 2, 2, 4]
        );
        assert_eq!(free(&rt), 540);
        assert_eq!(kv.cache().stats().seated, 0);
    }

    #[test]
    fn adapter_sampling_buckets_share_one_projection_and_budget_in_order() {
        let recorder = WarmupRecorder {
            engage: true,
            sampling_buckets: Some(vec![(-1, 1.0), (-1, 0.9), (1, 1.0)]),
            ..Default::default()
        };
        let held = recorder.held.clone();
        let seen = recorder.sampling_seen.clone();
        let (mut ex, kv, mut rt) = warmup_executor(recorder, 8, 128);
        let free = |_: &dyn RuntimeBridge| {
            let held = held.lock().unwrap();
            1000 - if held.is_empty() { 0 } else { 400 }
                - held
                    .iter()
                    .skip(1)
                    .map(|(rows, _)| rows * 10)
                    .sum::<usize>()
        };
        let room = |rt: &dyn RuntimeBridge| free(rt).saturating_sub(480);
        let targets = from_zero(&[2], &[(1, 0), (2, 0), (8, 0)]);
        ex.warmup_adapter_capture_targets(&mut rt, &kv, &targets, &room);
        assert_eq!(
            *seen.lock().unwrap(),
            [
                (-1, 1.0_f32.to_bits()),
                (-1, 1.0_f32.to_bits()),
                (-1, 1.0_f32.to_bits()),
                (-1, 0.9_f32.to_bits()),
                (1, 1.0_f32.to_bits())
            ]
        );
        assert_eq!(free(&rt), 480);
        assert_eq!(kv.cache().stats().seated, 0);
    }

    /// The adapter-targets sweep keeps the failure run: a stretch of
    /// targets that do not engage ends it, exactly as on the engine ladder,
    /// instead of walking every boot target for none.
    #[test]
    fn adapter_boot_targets_stop_at_the_failure_run() {
        let cached_lengths = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                cached_lengths: std::sync::Arc::clone(&cached_lengths),
                boot_targets: Some((1..=5).map(|rows| (rows, 64)).collect()),
                ..WarmupRecorder::default()
            },
            8,
            128,
        );
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        assert_eq!(
            cached_lengths.lock().expect("uncontended").len(),
            SPEC_CAPTURE_MAX_CONSECUTIVE_FAILURES,
            "the sweep ends at the run of failed captures",
        );
    }

    /// With several verify widths the adapter-targets sweep skips a refused
    /// size and goes on: a refusal at a target's K width rules out the wider
    /// rows at K, and every narrow width, at any rows, is still bought.
    #[test]
    fn several_widths_skip_a_refused_size_and_buy_the_smaller_ones() {
        use CaptureOutcome::{Captured as C, Failed as F};
        let cached_lengths = std::sync::Arc::default();
        let widths = std::sync::Arc::default();
        let mints = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                mints: std::sync::Arc::clone(&mints),
                cached_lengths: std::sync::Arc::clone(&cached_lengths),
                widths_seen: std::sync::Arc::clone(&widths),
                script: Some(std::sync::Arc::new(std::sync::Mutex::new(
                    [C, C, F, C, C, C, C, C, C].into_iter().collect(),
                ))),
                ..WarmupRecorder::default()
            },
            8,
            128,
        );
        ex.config.spec.adaptive_widths = Some(vec![1, 2]);
        let room = |_: &dyn RuntimeBridge| usize::MAX;
        let targets = [(1, 64), (2, 64), (3, 64), (1, 96), (2, 96), (3, 96)];
        ex.warmup_adapter_capture_targets(&mut rt, &kv, &from_zero(&[2, 1], &targets), &room);
        let offered: Vec<(usize, usize, usize)> = cached_lengths
            .lock()
            .expect("uncontended")
            .iter()
            .zip(widths.lock().expect("uncontended").iter())
            .map(|(lengths, &width)| (lengths.len(), lengths[0], width))
            .collect();
        assert_eq!(
            offered,
            [
                (1, 64, 2),
                (1, 64, 1),
                (2, 64, 2),
                (2, 64, 1),
                (3, 64, 1),
                (1, 96, 2),
                (1, 96, 1),
                (2, 96, 1),
                (3, 96, 1),
            ],
            "the refusal at two rows rules out K at two rows and more; the rest is bought",
        );
        assert_eq!(*mints.lock().expect("uncontended"), 8);
    }

    /// With several widths, refusals at the smallest target's every width
    /// rule out every target, so the sweep still ends.
    #[test]
    fn several_widths_end_when_the_smallest_shape_is_refused() {
        use CaptureOutcome::Failed as F;
        let cached_lengths = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                cached_lengths: std::sync::Arc::clone(&cached_lengths),
                script: Some(std::sync::Arc::new(std::sync::Mutex::new(
                    [F; 10].into_iter().collect(),
                ))),
                ..WarmupRecorder::default()
            },
            8,
            128,
        );
        ex.config.spec.adaptive_widths = Some(vec![1, 2]);
        let room = |_: &dyn RuntimeBridge| usize::MAX;
        let targets: Vec<(usize, usize)> = (1..=5).map(|rows| (rows, 64)).collect();
        ex.warmup_adapter_capture_targets(&mut rt, &kv, &from_zero(&[2, 1], &targets), &room);
        assert_eq!(
            cached_lengths.lock().expect("uncontended").len(),
            2,
            "the smallest target's two refusals rule out every later target",
        );
    }

    /// Offers one scripted outcome per capture and returns how many offers
    /// the warmup made and how many of them minted.
    fn scripted_warmup(
        boot_targets: Option<Vec<(usize, usize)>>,
        sampling_buckets: Option<Vec<(i64, f32)>>,
        script: &[CaptureOutcome],
    ) -> (usize, usize) {
        let mints = std::sync::Arc::default();
        let cached_lengths = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                mints: std::sync::Arc::clone(&mints),
                cached_lengths: std::sync::Arc::clone(&cached_lengths),
                boot_targets,
                sampling_buckets,
                script: Some(std::sync::Arc::new(std::sync::Mutex::new(
                    script.iter().copied().collect(),
                ))),
                ..WarmupRecorder::default()
            },
            16,
            128,
        );
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        assert_eq!(kv.cache().stats().seated, 0, "every claim is released");
        let offered = cached_lengths.lock().expect("uncontended").len();
        let minted = *mints.lock().expect("uncontended");
        (offered, minted)
    }

    /// Golden stop predicate, recorded at `55503c6b0d2` before V4.1 `DSpark`
    /// and K3 `DSpark` move onto the capture manager: on both warmup paths a
    /// sweep ends at the third failure in a row, a hit or a capture resets
    /// the run, and on the adapter-targets path the run carries across
    /// sampling buckets. Each case is `(script, offers, mints)`.
    #[test]
    fn golden_warmup_stop_predicate_over_scripted_outcomes() {
        use CaptureOutcome::{Captured as C, Failed as F, Hit as H};

        let targets = Some((1..=10).map(|rows| (rows, 64)).collect::<Vec<_>>());
        let cases: [(&[CaptureOutcome], usize, usize); 5] = [
            (&[F, F, H, F, C, F, F, F, C, C], 8, 1),
            (&[C, H, F, F, C, F, F, H, F, F], 10, 2),
            (&[H, H, F, F, F, C], 5, 0),
            (&[F, F, F, C], 3, 0),
            (&[C, C, C, C, C, C, C, C, C, C], 10, 10),
        ];
        for (script, offers, mints) in cases {
            assert_eq!(
                scripted_warmup(targets.clone(), None, script),
                (offers, mints),
                "adapter targets {script:?}"
            );
        }

        let three = Some(vec![(1, 64), (2, 64), (3, 64)]);
        let buckets = Some(vec![(-1, 1.0), (1, 1.0)]);
        assert_eq!(
            scripted_warmup(three.clone(), buckets.clone(), &[C, F, F, F, C, C]),
            (4, 1),
            "the failure run carries into the next bucket"
        );
        assert_eq!(
            scripted_warmup(three, buckets, &[C, F, F, H, F, F]),
            (6, 1),
            "a hit in the next bucket resets the run"
        );

        let ladder_cases: [(&[CaptureOutcome], usize, usize); 3] = [
            (&[H, F, F, C, F, F, F, C], 7, 1),
            (&[C, F, F, H, F, F, F], 7, 1),
            (&[F, F, F], 3, 0),
        ];
        for (script, offers, mints) in ladder_cases {
            assert_eq!(
                scripted_warmup(None, None, script),
                (offers, mints),
                "engine ladder {script:?}"
            );
        }
        let ladder = scripted_warmup(None, None, &[C; 64]);
        assert_eq!(ladder, (16, 16), "every ladder target captures");
    }

    /// The engine ladder with several widths shares the skip: its cheapest
    /// targets are the smallest batch at the tightest reach, so refusals
    /// there rule out the rest of the ladder and the sweep ends.
    #[test]
    fn several_widths_end_the_ladder_when_its_smallest_target_is_refused() {
        use CaptureOutcome::Failed as F;

        let cached_lengths = std::sync::Arc::default();
        let (mut ex, kv, mut rt) = warmup_executor(
            WarmupRecorder {
                cached_lengths: std::sync::Arc::clone(&cached_lengths),
                script: Some(std::sync::Arc::new(std::sync::Mutex::new(
                    [F; 32].into_iter().collect(),
                ))),
                ..WarmupRecorder::default()
            },
            16,
            128,
        );
        ex.config.spec.adaptive_widths = Some(vec![1, 2]);
        ex.warmup_spec_graph_capture(&mut rt, &kv);
        assert_eq!(
            cached_lengths.lock().expect("uncontended").len(),
            2,
            "one refusal per width at the smallest target ends the ladder",
        );
        assert_eq!(kv.cache().stats().seated, 0, "every claim is released");
    }

    /// Warmup picks its ladder from this answer, so an adapter that replays
    /// only exact batch sizes must say so.
    #[test]
    fn the_block_and_gemma_adapters_capture_exact_batch_sizes() {
        use crate::spec_runtime::RuntimeSpecStepExecutor as _;

        assert!(
            !crate::block_spec_step_executor::BlockSpecStepExecutor::new_unavailable()
                .supports_capture_padding()
        );
        assert!(
            !crate::gemma_mtp_spec_step_executor::GemmaMtpSpecStepExecutor::new_unavailable()
                .supports_capture_padding()
        );
    }

    /// Decode verifies at the exported width, or below it under a verify-width schedule, and a
    /// mixed batch only at the mixed width; a prefill-only batch, a widened row or an image
    /// never verifies.
    #[test]
    fn a_verify_plan_fits_the_graph_only_in_the_shapes_it_runs() {
        let decode = decode_batch(2, true, 3);
        assert!(verify_plan_fits_the_graph(&decode, 3, 3, false, None));
        assert!(
            !verify_plan_fits_the_graph(&decode, 2, 3, false, Some(2)),
            "decode at the mixed width"
        );
        assert!(
            verify_plan_fits_the_graph(&decode, 2, 3, true, None),
            "decode at a scheduled narrower width"
        );
        assert!(!verify_plan_fits_the_graph(&decode, 4, 3, true, None));
        assert!(!verify_plan_fits_the_graph(&decode, 0, 3, true, None));

        let mut mixed = decode_batch(2, true, 3);
        mixed.sequences[1].is_prefilling = true;
        mixed.sequences[1].active_tokens.extend([2, 3]);
        assert!(
            !verify_plan_fits_the_graph(&mixed, 3, 3, false, None),
            "no mixed verify"
        );
        assert!(verify_plan_fits_the_graph(&mixed, 3, 3, false, Some(3)));
        assert!(
            !verify_plan_fits_the_graph(&mixed, 3, 3, false, Some(1)),
            "not the mixed width"
        );

        let prefill = prefill_batch(2, false, 3);
        assert!(!verify_plan_fits_the_graph(&prefill, 3, 3, false, Some(3)));
        let mut widened = mixed.clone();
        widened.sequences[0].active_tokens.push(9);
        assert!(!verify_plan_fits_the_graph(&widened, 3, 3, false, Some(3)));
        let mut image = mixed.clone();
        image.vision = Some(engine_core::VisionBatchInputs::default());
        assert!(!verify_plan_fits_the_graph(&image, 3, 3, false, Some(3)));

        assert!(rides_the_spec_overlap_chain(&decode, false));
        assert!(rides_the_spec_overlap_chain(&decode, true));
        assert!(
            !rides_the_spec_overlap_chain(&mixed, false),
            "a mixed verify runs synchronously unless the mixed feed is armed"
        );
        assert!(
            rides_the_spec_overlap_chain(&mixed, true),
            "--overlap-mixed-batches puts the mixed step on the chain"
        );
        assert!(
            !rides_the_spec_overlap_chain(&decode_batch(2, false, 3), true),
            "not a verify"
        );
    }

    /// An adaptive width list admits a below-K plan through the same
    /// predicate the dispatch reads.
    #[test]
    fn an_adaptive_width_list_admits_a_narrow_verify_plan() {
        let mut config = Config::default();
        config.spec.k = 5;
        config.spec.adaptive_widths = Some(vec![2, 5]);
        let decode = decode_batch(2, true, 5);
        assert!(
            verify_plan_fits_the_graph(&decode, 2, 5, config.narrows_decode_verify(), None),
            "the controller's narrowest candidate verifies"
        );
    }

    /// An image prefill takes the async prefill chain, and a mixed step with
    /// an image the plain chain; either launch fills the embedding rows first.
    #[test]
    fn an_image_step_launches_asynchronously() {
        let mut rt = engine_core::test_util::FakeBridge::new();
        let config = Config {
            overlap_enabled: true,
            overlap_realize_inplace_mef_path: "/fake/realize-inplace".into(),
            sampler_source: SamplerSource::Mef("sampler.mef".into()),
            ..Config::default()
        };
        let mut ex = Executor::new(&config, &ModelParams::default());
        ex.overlap =
            crate::overlap_executor::OverlapGpuState::new(&config, &mut rt).expect("helpers");
        let mut prefill = prefill_batch(2, false, 2);
        prefill.vision = Some(engine_core::VisionBatchInputs::default());
        assert!(engine_core::Executor::launches_prefill_async(&ex, &prefill));
        let mut mixed = decode_batch(2, false, 2);
        mixed.sequences[1].is_prefilling = true;
        mixed.vision = Some(engine_core::VisionBatchInputs::default());
        assert!(engine_core::Executor::launches_prefill_async(&ex, &mixed));
    }

    #[test]
    fn validate_spec_registry_accepts_unique_non_null() {
        let (a, b) = (1u8, 2u8);
        let names = vec!["target.x".to_owned(), "draft.y".to_owned()];
        let ptrs = vec![&raw const a, &raw const b];
        assert!(validate_spec_registry(&names, &ptrs).is_ok());
    }

    #[test]
    fn validate_spec_registry_rejects_duplicate_name() {
        let (a, b) = (1u8, 2u8);
        let names = vec!["target.dup".to_owned(), "target.dup".to_owned()];
        let ptrs = vec![&raw const a, &raw const b];
        let err = validate_spec_registry(&names, &ptrs).unwrap_err();
        assert!(err.contains("duplicate"), "{err}");
    }

    #[test]
    fn validate_spec_registry_rejects_null_pointer() {
        let a = 1u8;
        let names = vec!["target.x".to_owned(), "target.y".to_owned()];
        let ptrs = vec![&raw const a, std::ptr::null()];
        let err = validate_spec_registry(&names, &ptrs).unwrap_err();
        assert!(err.contains("null"), "{err}");
    }

    #[test]
    fn spec_capture_shapes_are_built_at_the_top_of_their_partition_run() {
        // A sliding and a full group at TP2 on 148 SMs; decode reads
        // `cache_length + 1` keys.
        const SM: usize = 148;
        let model = engine_core::test_models::windowed_full_hybrid();
        let config = Config {
            max_batch_size: 64,
            max_seq_len: 2048,
            device_ordinals: vec![0, 1],
            ..Config::default()
        };
        let heads: Vec<usize> = model
            .kv_cache_configs
            .iter()
            .map(|kv| kv.kv_heads_per_device(2))
            .collect();
        let np_at = |batch_size: usize, cache_length: usize| -> Vec<usize> {
            heads
                .iter()
                .map(|&h| {
                    engine_kv::dispatch::compute_num_partitions(batch_size, cache_length + 1, h, SM)
                })
                .collect()
        };

        // Low batch reaches more than one shape, which is exactly what a
        // single-shape warmup used to miss: the short-context shape.
        assert!(
            engine_kv::CaptureGeometry::from_registry(&config, &model)
                .reachable_partition_shapes(SM, 4)
                .len()
                > 1
        );

        for batch_size in [1_usize, 4, 16, 64] {
            let shapes = engine_kv::CaptureGeometry::from_registry(&config, &model)
                .reachable_partition_shapes(SM, batch_size);
            for shape in &shapes {
                let np: Vec<usize> = shape.per_group_np.iter().copied().collect();
                assert!(shape.max_cache_length >= shape.cache_length);
                assert_eq!(
                    np_at(batch_size, shape.max_cache_length),
                    np,
                    "batch {batch_size}: capture cache length {} is not in its own run",
                    shape.max_cache_length,
                );
                // Top of the run: one key further either leaves the run or
                // leaves the sequence-length domain entirely.
                if shape.max_cache_length < config.max_seq_len {
                    assert_ne!(
                        np_at(batch_size, shape.max_cache_length + 1),
                        np,
                        "batch {batch_size}: cache length {} is not the top of its run",
                        shape.max_cache_length,
                    );
                }
            }
        }
    }
    /// Geometry of the deployment DISTINF-617 was filed against: Qwen3.8-27B
    /// NVFP4 on one B200 (16 full-attention layers of 4 KV heads at head dim
    /// 256), 64 seats, 262144 max length, 256-token pages, and a KV pool
    /// device sizing settled on 5326 pages.
    fn qwen38_bs64() -> (ModelParams, Config, usize) {
        let model = ModelParams {
            name: "qwen38-27b-attention".into(),
            kv_cache_configs: smallvec![engine_core::KVCacheConfig {
                num_layers: 16,
                num_kv_heads: 4,
                head_dim: 256,
                ..Default::default()
            }],
            page_size: 256,
            ..ModelParams::default()
        };
        let config = Config {
            max_batch_size: 64,
            max_seq_len: 262_144,
            device_ordinals: vec![0],
            ..Config::default()
        };
        (model, config, 5326)
    }

    /// A run whose adapter key changes inside it is captured once per part,
    /// each built at its own top, and the shortest part leads: otherwise every
    /// short-context step would look for a key only its band's top carries.
    #[test]
    fn spec_capture_splits_a_run_where_the_adapter_key_changes() {
        let model = engine_core::test_models::windowed_full_hybrid();
        let config = Config {
            max_batch_size: 1,
            max_seq_len: 2_048,
            ..Config::default()
        };
        let edge = |_: usize, len: usize, _: usize| -> SmallVec<[usize; 3]> {
            smallvec![usize::from(len < 760)]
        };
        let built = |split: &dyn Fn(usize, usize, usize) -> SmallVec<[usize; 3]>| {
            let mut parts: Vec<(usize, usize)> = spec_capture_targets_split(
                &config,
                &model,
                148,
                2_048,
                1 << 20,
                &[1],
                false,
                split,
            )
            .iter()
            .map(|t| (t.rank, t.cache_length))
            .collect();
            parts.sort_unstable();
            parts.into_iter().map(|(_, len)| len).collect::<Vec<_>>()
        };
        let whole = built(&|_, _, _| SmallVec::new());
        assert_eq!(whole[0], 1_022, "one np=1 run up to 1,022");
        let split = built(&edge);
        assert_eq!(split.len(), whole.len() + 1);
        assert_eq!(split[0], 759, "the short part leads, built at its own top");
        assert!(split.contains(&1_022));
    }

    /// Golden engine-ladder plans from main's pre-refactor planner
    /// (DISTINF-814), checked at `2c6216de16f`, on Laguna S-2.1's hybrid
    /// layout. Pins the ordered `(batch rows, cache length)` targets as a
    /// count and fingerprint: TP2, exact with the fill tier.
    #[test]
    fn golden_engine_ladder_plans_match_main() {
        let plan = |model: &ModelParams,
                    devices: usize,
                    max_batch: usize,
                    max_seq_len: usize,
                    padded: bool| {
            let config = Config {
                max_batch_size: max_batch,
                max_seq_len,
                device_ordinals: (0..devices).collect(),
                ..Config::default()
            };
            let (ladder, fill) = if padded {
                (padded_batch_ladder(max_batch), Vec::new())
            } else {
                let ladder = batch_ladder(max_batch);
                let fill = spec_capture_fill_batches(max_batch, &ladder);
                (ladder, fill)
            };
            let tier = |batches: &[usize], padded: bool| {
                spec_capture_targets_split(
                    &config,
                    model,
                    148,
                    max_seq_len,
                    1 << 20,
                    batches,
                    padded,
                    &|_, _, _| SmallVec::new(),
                )
            };
            let targets: Vec<(usize, usize)> =
                join_capture_tiers(tier(&ladder, padded), tier(&fill, false))
                    .iter()
                    .map(|t| (t.batch_size, t.cache_length))
                    .collect();
            (targets.len(), crate::dp_spec::target_fingerprint(&targets))
        };
        assert_eq!(
            plan(
                &engine_core::test_models::windowed_full_hybrid(),
                2,
                32,
                65_536,
                false
            ),
            (75, 0x83ab_c95f_a3b4_a990)
        );
    }

    /// A schedule's band split keys on the schedule's width, not on K: the
    /// band edge moves with the width the graph is built at.
    #[test]
    fn the_schedule_band_split_follows_the_scheduled_width() {
        let model = engine_core::test_models::windowed_full_hybrid();
        let mut config = Config {
            max_batch_size: 1,
            max_seq_len: 2_048,
            ..Config::default()
        };
        config.spec.k = 5;
        config.num_speculative_tokens_per_batch_size = Some(
            r#"[{"batch_start":1,"batch_end":1,"num_tokens":2}]"#
                .parse()
                .expect("a valid schedule"),
        );
        let built = |split: &dyn Fn(usize, usize, usize) -> SmallVec<[usize; 3]>| {
            spec_capture_targets_split(&config, &model, 148, 2_048, 1 << 20, &[1], false, split)
                .iter()
                .map(|t| (t.width, t.cache_length))
                .collect::<Vec<(usize, usize)>>()
        };
        let edge = |_: usize, len: usize, width: usize| -> SmallVec<[usize; 3]> {
            smallvec![usize::from(len < 700 + width)]
        };
        let targets = built(&edge);
        assert!(
            targets.iter().all(|&(width, _)| width == 2),
            "the schedule's width, not K: {targets:?}"
        );
        let lens: Vec<usize> = targets.iter().map(|&(_, len)| len).collect();
        assert!(
            lens.contains(&701),
            "the band edge sits at the schedule width's 701: {lens:?}"
        );
        let at_k = built(&|_, len, _| smallvec![usize::from(len < 705)]);
        let lens_at_k: Vec<usize> = at_k.iter().map(|&(_, len)| len).collect();
        assert!(
            lens_at_k.contains(&704) && !lens_at_k.contains(&701),
            "a K-keyed edge would sit at 704 instead: {lens_at_k:?}"
        );
    }

    #[test]
    fn spec_capture_buys_a_batchs_best_shape_before_any_batchs_second() {
        let (model, config, pool_pages) = qwen38_bs64();
        let batches: Vec<usize> = (1..=64).collect();
        let targets = spec_capture_targets(
            &config,
            &model,
            148,
            config.max_seq_len,
            pool_pages,
            &batches,
            false,
        );

        let key = |t: &SpecCaptureTarget| (t.rank >= END_RUNS_PER_BATCH, t.price);
        assert!(
            targets.windows(2).all(|w| key(&w[0]) <= key(&w[1])),
            "end runs come first, and within a tier the cheapest shape leads",
        );
        // The ascending sweep bought 22 graphs here before it hit the floor,
        // every one of them at batches 1 to 4. The same prefix of the priced
        // order has to span further than that to be worth anything.
        let covered: Vec<usize> = targets
            .iter()
            .take(22)
            .map(|t| t.batch_size)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        assert!(
            covered.contains(&8) && covered.len() > 4,
            "the first 22 shapes should span past batch 4 and reach batch 8; \
             covered {covered:?}",
        );
        // A batch's second end run is bought before a 1.5x larger batch's
        // first, so a batch a lightly-loaded engine decodes at keeps both of
        // its ends rather than losing the long-context one to a larger batch.
        let ranks_at_4: Vec<usize> = targets
            .iter()
            .take(12)
            .filter(|t| t.batch_size == 4)
            .map(|t| t.rank)
            .collect();
        assert_eq!(ranks_at_4, vec![0, 1], "batch 4 keeps both end runs");
    }

    #[test]
    fn spec_capture_ranks_the_widest_reach_span_first() {
        let (model, config, pool_pages) = qwen38_bs64();
        let targets = spec_capture_targets(
            &config,
            &model,
            148,
            config.max_seq_len,
            pool_pages,
            &[1],
            false,
        );
        // Batch 1 reaches six shapes. `num_partitions = 1` serves every reach
        // up to 1023 keys and the open-ended top shape serves 8703 up to
        // `max_seq_len`; the four between them are each half an octave wide,
        // so they are what a truncated budget should drop.
        assert_eq!(targets.len(), 6);
        let np: Vec<usize> = targets.iter().map(|t| t.per_group_np[0]).collect();
        assert_eq!(
            np,
            vec![1, 32, 16, 8, 4, 2],
            "the two end runs come first, then the bands widest ratio first",
        );
    }

    #[test]
    fn spec_capture_fits_the_dummy_claim_inside_the_kv_pool() {
        let (model, config, pool_pages) = qwen38_bs64();
        let batches: Vec<usize> = (1..=64).collect();
        let targets = spec_capture_targets(
            &config,
            &model,
            148,
            config.max_seq_len,
            pool_pages,
            &batches,
            false,
        );
        for t in &targets {
            // One row at the shape's length, every other row at one page.
            let pages = t.cache_length.div_ceil(model.page_size) + t.batch_size - 1;
            assert!(
                pages <= pool_pages,
                "batch {} np {:?} claims {pages} pages of {pool_pages}",
                t.batch_size,
                t.per_group_np,
            );
        }
        // Claiming one long row instead of `batch_size` of them keeps every
        // batch's top shape at the full `max_seq_len` on this pool: when every
        // row was claimed long, batch 64's reach was clamped to 21k keys.
        for batch_size in [6_usize, 16, 64] {
            let reach = targets
                .iter()
                .filter(|t| t.batch_size == batch_size)
                .map(|t| t.cache_length)
                .max();
            assert_eq!(
                reach,
                Some(config.max_seq_len),
                "batch {batch_size}'s widest shape lost reach to the pool clamp"
            );
        }
    }

    #[test]
    fn spec_capture_batches_env_list_drops_out_of_range_and_duplicates() {
        assert_eq!(parse_batch_targets("8, 1,8,0,999, 4", 64), vec![8, 1, 4]);
        assert!(parse_batch_targets("nonsense", 64).is_empty());
    }

    #[test]
    fn the_batch_ladder_is_dense_below_four_and_doubles_above() {
        assert_eq!(batch_ladder(64), vec![1, 2, 3, 4, 8, 16, 32, 64]);
        assert_eq!(batch_ladder(128), vec![1, 2, 3, 4, 8, 16, 32, 64, 128]);
        assert_eq!(batch_ladder(32), vec![1, 2, 3, 4, 8, 16, 32]);
        // A seat count off the ladder still gets its own rung, because a
        // saturated engine decodes at exactly that batch size and the key
        // matches it exactly.
        assert_eq!(batch_ladder(48), vec![1, 2, 3, 4, 8, 16, 32, 48]);
        assert_eq!(batch_ladder(3), vec![1, 2, 3]);
        assert_eq!(batch_ladder(1), vec![1]);
    }

    #[test]
    fn the_fill_tier_is_every_batch_the_ladder_skips() {
        let fill = spec_capture_fill_batches(32, &batch_ladder(32));
        assert_eq!(fill.len(), 32 - 7);
        assert_eq!(fill[..4], [5, 6, 7, 9]);
        assert_eq!(fill.last(), Some(&31));
        assert!(spec_capture_fill_batches(4, &batch_ladder(4)).is_empty());
    }

    #[test]
    fn the_fill_tier_follows_its_switch_and_only_without_padding() {
        let ladder = batch_ladder(32);
        let fill = spec_capture_fill_batches(32, &ladder);
        assert_eq!(
            spec_capture_batch_targets(32, false, true),
            (ladder.clone(), fill)
        );
        assert_eq!(
            spec_capture_batch_targets(32, false, false),
            (ladder, Vec::new()),
            "switched off, the ladder stands alone",
        );
        assert!(
            spec_capture_batch_targets(32, true, true).1.is_empty(),
            "padding serves the off-rung batches instead",
        );
    }

    #[test]
    fn the_fill_tiers_end_runs_come_before_the_ladders_bands() {
        let (model, mut config, pool_pages) = qwen38_bs64();
        config.spec.k = 5;
        config.spec.adaptive_widths = Some(vec![2, 5]);
        let ladder = batch_ladder(32);
        let fill = spec_capture_fill_batches(32, &ladder);
        let tier = |batches: &[usize]| {
            spec_capture_targets(
                &config,
                &model,
                148,
                config.max_seq_len,
                pool_pages,
                batches,
                false,
            )
        };
        let targets = join_capture_tiers(tier(&ladder), tier(&fill));

        let is_band = |t: &SpecCaptureTarget| t.rank >= END_RUNS_PER_BATCH;
        let first_band = targets
            .iter()
            .position(is_band)
            .expect("the fixture reaches bands");
        assert!(
            targets[first_band..].iter().all(is_band),
            "every end run, of either tier, precedes every band",
        );
        let in_fill = |t: &SpecCaptureTarget| fill.contains(&t.batch_size);
        // The join is K-first inside the end-run group, so the fill tier's
        // runs are contiguous only per width, not across widths.
        let mut widths: Vec<_> = targets[..first_band].iter().map(|t| t.width).collect();
        widths.sort_unstable();
        widths.dedup();
        for width in widths {
            let at_width = |t: &SpecCaptureTarget| in_fill(t) && t.width == width;
            let first_fill = targets
                .iter()
                .position(at_width)
                .expect("the fill tier has targets");
            assert!(
                first_fill < first_band,
                "a fill end run of width {width} is swept before the ladder's first band",
            );
            assert!(
                targets[first_fill..first_band]
                    .iter()
                    .all(|t| t.width != width || in_fill(t)),
                "every ladder end run of width {width} is swept before the fill tier's",
            );
        }
        // The join re-sorts width-major inside each group, so every width-K
        // target of a batch precedes that batch's narrow ones.
        for group in [&targets[..first_band], &targets[first_band..]] {
            let mut seen_narrow = false;
            for t in group {
                if t.width < 5 {
                    seen_narrow = true;
                } else {
                    assert!(
                        !seen_narrow,
                        "a width-{} target follows a narrow one in this group",
                        t.width
                    );
                }
            }
        }
    }

    #[test]
    fn capture_headroom_requires_a_claim_on_every_device() {
        let mut rt = engine_core::test_util::FakeBridge::new().with_reservable_devices(&[0, 2]);
        let claim = engine_core::traits::claim_capture_headroom;
        assert!(claim(&mut rt, &[1024; 3]).is_none());
        // A device with no floor claims nothing.
        assert_eq!(claim(&mut rt, &[1024, 0, 1024]).unwrap().len(), 2);
        assert!(claim(&mut rt, &[]).unwrap().is_empty());
        let mut rt = rt.with_reservable_devices(&[0, 1, 2]);
        assert_eq!(claim(&mut rt, &[1024; 3]).unwrap().len(), 3);
    }

    #[test]
    fn capture_headroom_is_claimed_after_staging_and_refusal_skips_the_target() {
        for adapter_targets in [false, true] {
            for remaining in [0, 8] {
                let (mut ex, kv, rt) = warmup_executor(
                    WarmupRecorder {
                        stage_and_capture: true,
                        engage: true,
                        boot_targets: adapter_targets.then(|| vec![(1, 16)]),
                        ..WarmupRecorder::default()
                    },
                    1,
                    32,
                );
                let floor = 4 << 30;
                let mut rt = rt
                    .with_reservable_devices(&[0])
                    .with_reservation_budget(floor + remaining)
                    .with_graph_recording();
                rt.set_capture_headroom(&[floor]);
                // A sweep-long claim would succeed but leave less than the
                // first map's 16-byte scratch requirement.
                assert!(rt.try_reserve_device_bytes(floor, 0).is_some());
                ex.warmup_spec_graph_capture(&mut rt, &kv);
                assert!(rt.alloc_calls().iter().any(|a| a.name == "capture_scratch"));
                assert_eq!(
                    ex.max_spec_executor.as_ref().unwrap().spec_captured_count(),
                    0
                );
                assert!(
                    rt.graph_calls().is_empty(),
                    "a refused floor never captures"
                );
                assert_eq!(kv.cache().stats().seated, 0);
                // The floor outlives warmup: an on-demand capture holds it
                // too, and captures once it is lifted.
                let mut inputs = rt.create_input_map(0);
                let model = ModelHandle::test_sentinel(901);
                rt.capture_graph_with(0, &model, 99, &mut inputs);
                assert!(rt.graph_calls().is_empty());
                rt.set_capture_headroom(&[]);
                rt.capture_graph_with(0, &model, 99, &mut inputs);
                assert_eq!(rt.graph_calls(), vec![("capture", 99)]);
            }
        }
    }

    #[test]
    fn spec_capture_ladder_keeps_both_end_runs_of_every_rung_it_reaches() {
        let (model, config, pool_pages) = qwen38_bs64();
        let ladder = batch_ladder(64);
        let targets = spec_capture_targets(
            &config,
            &model,
            148,
            config.max_seq_len,
            pool_pages,
            &ladder,
            false,
        );
        // 46 batch-rows is the budget this deployment measured. Within it the
        // ladder must not leave a rung holding one end run and the other
        // eager: a half-covered batch replays about half its steps.
        let mut rows = 0;
        let mut per_batch: BTreeMap<usize, usize> = BTreeMap::new();
        for t in &targets {
            if rows + t.batch_size > 46 {
                break;
            }
            rows += t.batch_size;
            *per_batch.entry(t.batch_size).or_default() += 1;
        }
        assert_eq!(
            per_batch.keys().copied().collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 8],
            "the budget should reach the batch-8 rung",
        );
        for (&batch_size, &shapes) in &per_batch {
            assert_eq!(shapes, 2, "batch {batch_size} kept only {shapes} shape(s)");
        }
    }

    #[test]
    fn the_padded_ladder_never_pads_a_batch_by_more_than_half_above_eight() {
        assert_eq!(padded_batch_ladder(32), vec![1, 2, 4, 8, 12, 16, 24, 32]);
        assert_eq!(
            padded_batch_ladder(128),
            vec![1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
        );
        // The seat count is always a rung: it is the one graph that can serve
        // a saturated engine.
        assert_eq!(padded_batch_ladder(20), vec![1, 2, 4, 8, 12, 16, 20]);
        assert_eq!(padded_batch_ladder(3), vec![1, 2, 3]);
        assert_eq!(padded_batch_ladder(1), vec![1]);
        let ladder = padded_batch_ladder(128);
        for w in ladder.windows(2).filter(|w| w[0] >= 8) {
            assert!(
                (w[1] - w[0]) * 2 <= w[1],
                "{} pads to {}, more than half its rows",
                w[0] + 1,
                w[1]
            );
        }
    }

    /// The budget the prod Qwen3.8 deployment measured is about 80 captured
    /// rows. Under padding it must reach a rung past 19 rows, where the
    /// fan-out is 1 at every length and one graph serves every batch within its
    /// padding cap, rather than spending itself on the small rungs' second
    /// shapes.
    #[test]
    fn padded_pricing_reaches_a_single_shape_rung_within_the_prod_budget() {
        let (model, mut config, pool_pages) = qwen38_bs64();
        config.max_batch_size = 32;
        let ladder = padded_batch_ladder(32);
        let targets = spec_capture_targets(
            &config,
            &model,
            148,
            config.max_seq_len,
            pool_pages,
            &ladder,
            true,
        );
        let single_shape_rungs: Vec<usize> = ladder
            .iter()
            .copied()
            .filter(|&b| targets.iter().filter(|t| t.batch_size == b).count() == 1)
            .filter(|&b| b > 1)
            .collect();
        assert!(single_shape_rungs.contains(&24) && single_shape_rungs.contains(&32));

        let mut rows = 0;
        let mut bought: BTreeMap<usize, usize> = BTreeMap::new();
        for t in &targets {
            if rows + t.batch_size > 80 {
                continue;
            }
            rows += t.batch_size;
            *bought.entry(t.batch_size).or_default() += 1;
        }
        assert!(
            bought.keys().any(|&b| b >= 24),
            "the padded sweep never reached a single-shape rung: {bought:?}",
        );
        // The exact-match pricing on the same budget stops at batch 16.
        let exact = spec_capture_targets(
            &config,
            &model,
            148,
            config.max_seq_len,
            pool_pages,
            &batch_ladder(32),
            false,
        );
        let mut rows = 0;
        let mut top = 0;
        for t in &exact {
            if rows + t.batch_size > 80 {
                continue;
            }
            rows += t.batch_size;
            top = top.max(t.batch_size);
        }
        assert!(top < 24, "exact pricing reached batch {top}");
    }
}

#[cfg(test)]
#[path = "executor_unified_tests.rs"]
mod unified_tests;

#[cfg(test)]
#[path = "executor_label_scoring_tests.rs"]
mod label_scoring_tests;
