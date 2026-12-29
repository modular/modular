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
//! Continuous-batching scheduler.
//!
//! The scheduler owns request state, KV admission, batch construction, and
//! result advancement. Requests already dispatched to the executor stay in
//! `in_flight`, so pipelined scheduling can prepare the next batch without
//! double-scheduling a request from a still-running batch.

use std::{
    borrow::Cow,
    fmt::Write as _,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use engine_core::{
    GrammarMaskGate, KvRelease, SampledToken, SchedulingDecision, SchedulingState, StreamError,
    VisionEmbeddingCache,
    config::Speculation,
    disagg::{DisaggConfig, ImportOutcome, ImportOutputReserve, KvExport, KvTransferError},
    mrope::{MRopeError, compute_mrope_positions, image_runs},
    phase::SCHED_CONSTRUCT_PARTS,
    ready_batch::{BatchType, ExecutionResult, ReadyBatch, SequenceInfo, SpecStepPlan},
    request::{PrefixCachePolicy, Request, RequestId},
    token::streamable_ids,
    verify_width::VerifyWidthSchedule,
};
use engine_kv::UnifiedKvCache;
use engine_telemetry::{
    kernel_export::KernelTraceLevel,
    metrics::{
        GrammarCompileFailureClass, GrammarFailurePosition, GrammarFailureStage,
        GrammarFillPosition, GrammarRequestOutcome, GrammarSizeBucket, GrammarWalkMode,
        RequestFinishReason, StreamTerminationReason, record_grammar_mask_fill,
        record_grammar_spec_walk,
    },
    probe::{self as claim_probe, Probe},
};
use formatspec_engine::{
    CompileRejectReason, Gate, GrammarAdmissionError, MatcherSession, TokenId, VocabInfo,
};
use formatspec_xgrammar::XgrammarBackend;
use hashbrown::{HashMap, HashSet};

mod admission;
mod data_parallel;
mod extend_oom;
pub(crate) mod kv_observability;
mod recompute_wait;
mod stages;
#[cfg(test)]
mod test_hooks;
mod unified;
use opentelemetry::trace::{SpanContext, TraceContextExt as _};
use smallvec::SmallVec;
use tracing::{debug, info, info_span, warn};
use tracing_opentelemetry::OpenTelemetrySpanExt as _;

use crate::{
    adaptive_width::{
        AdaptiveVerifyWidth, AdaptiveVerifyWidthParams, StepObservation, WidthStepInputs,
    },
    clock::Clock,
    default_scheduling_policy::DefaultSchedulingPolicy,
    grammar_cache::{GrammarCache, Readiness},
    grammar_counters::GrammarCounters,
    request_manager::RequestManager,
    requests::Requests,
    terminations::TerminationCounters,
    watchdog::Watchdog,
};

/// Per-request speculative state owned by the scheduler: the draft tokens to
/// verify on the next spec step. `advance` refreshes it from every spec
/// forward's `next_draft_tokens` flow-back, and it is cleared when the row
/// leaves (termination, preemption, a recycled prefill chunk).
#[derive(Clone, Debug, Default)]
struct SpecState {
    draft_tokens_to_verify: SmallVec<[i64; 4]>,
    /// The confidence scores of `draft_tokens_to_verify`, position-aligned
    /// with it, when the boot's drafter emits them; `None` when the boot
    /// emits no scores. Refreshed with the drafts each spec forward.
    confidence_scores: Option<SmallVec<[f32; 4]>>,
    /// Whether the host replaced this step's drafts, so the stored scores
    /// no longer describe them.
    drafts_replaced: bool,
}

/// Scheduler state kept per request on its [`Entry`](crate::requests::Entry), so it
/// leaves with the request instead of needing a clear at every exit.
#[derive(Debug, Default)]
pub(crate) struct EntryState {
    /// The tokens LAUNCHED-but-not-yet-committed plain-decode steps fed
    /// (overlap only): one per step. A re-dispatched row's GPU-visible KV
    /// position is `cached_token_count + inflight_decodes`, including steps
    /// launched under dispatch-before-commit whose `advance()` has not run:
    /// the forward's `cache_lengths` and the row's KV extent. A COUNT, not the
    /// `in_flight` record, which a sibling step's `advance()` clears while
    /// another launched step is still un-committed (a duplicate cache position
    /// that corrupted the KV). Each dispatch adds the tokens it feeds, its
    /// advance or withdrawal subtracts them, and a preemption zeroes it.
    /// Spec rows are excluded (their cache bump is the `update_cache_lengths`
    /// device helper, keyed on the device `num_accepted`).
    inflight_decodes: u32,
    /// The drafts the row verifies next. Production refreshes this from every
    /// spec forward's `ExecutionResult::spec_next_draft_tokens`; tests can
    /// inject drafts with `set_spec_draft_tokens`. A preemption clears it.
    spec: Option<SpecState>,
    /// Consecutive extend-OOM self-preempts with no intervening successful
    /// extend (`unified_alone_and_stuck`). Cleared on a successful
    /// extend; past `MAX_EXTEND_OOM_SELF_PREEMPTS` the request is force-failed
    /// instead of preempted again, so a request whose footprint can never fit
    /// the current KV working set fails loudly instead of spinning the
    /// scheduler forever (`reason=extend_oom_self` livelock).
    extend_oom_self_preempts: u32,
    /// Lifetime victim preemptions under incremental output reserve's cost
    /// order.
    extend_oom_victim_preempts: u32,
    /// When an import fell back to a local prefill, so a step that prefills
    /// it is attributed to the fallback.
    pub(crate) import_fallback_at: Option<Instant>,
}

#[derive(Debug, PartialEq, Eq)]
struct PendingWidthMetrics {
    width: usize,
    unscored: bool,
}

/// The scratch `advance` collects one step's per-row verify observation in,
/// cleared per step so the buffers reuse their allocations.
#[derive(Default)]
struct SpecObservationBuffers {
    scores: Vec<f32>,
    accepted: Vec<u32>,
    verified: Vec<u32>,
}

/// What the speculative acceptance metric has sampled: one sample per spec
/// decode batch that committed at least one row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecAcceptanceCounters {
    pub samples: u64,
    pub rows: u64,
    pub accepted_drafts: u64,
}

impl SpecAcceptanceCounters {
    fn record(&mut self, rows: u64, accepted_drafts: u64) {
        self.samples += 1;
        self.rows += rows;
        self.accepted_drafts += accepted_drafts;
        #[allow(clippy::cast_precision_loss)] // row/token counts are far below 2^52
        engine_telemetry::metrics::record_spec_acceptance_length(
            accepted_drafts as f64 / rows as f64,
        );
    }
}

fn bound_mla_prefill_entries(
    state: &SchedulingState,
    decision: &mut SchedulingDecision,
    room: &mut [usize],
    replica_of: impl Fn(RequestId) -> usize,
    page_size: usize,
) {
    decision.prefill_requests.retain_mut(|entry| {
        let Some(view) = state.prefill_queue.iter().find(|view| view.id == entry.id) else {
            return false;
        };
        if entry.token_count == 0 {
            return false;
        }
        let remaining = &mut room[replica_of(entry.id)];
        let available_context = *remaining / page_size * page_size;
        let tokens = entry
            .token_count
            .min(available_context.saturating_sub(view.cached_token_count));
        if tokens == 0 {
            return false;
        }
        entry.token_count = tokens;
        *remaining -= (view.cached_token_count + tokens).div_ceil(page_size) * page_size;
        true
    });
}

/// The settings the scheduler reads: the boot builds it from its flags and
/// what it resolves about the model.
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)] // independent boot flags
pub struct SchedulerConfig {
    /// Rows a step holds.
    pub max_batch_size: usize,
    /// Tokens a row may hold, prompt and output.
    pub max_seq_len: usize,
    /// Caps each replica's page-aligned prefill context, cached plus active:
    /// the one-shot window a decoder's MLA prefill decompresses into. A mixed
    /// step's decode rows count against it; a decode-only step is capped only
    /// around a widened row. `None` leaves it unbounded.
    pub max_batch_total_tokens: Option<usize>,
    /// Image-embedding rows a step may carry.
    pub max_image_embedding_rows: usize,
    /// An encoder-only engine: an image that still needs the vision tower
    /// fails its request at prefill admission instead of being encoded.
    pub encoder_pulls_required: bool,
    /// Reuse KV pages across requests that share a prefix.
    pub enable_prefix_caching: bool,
    /// Tokens of sliding-window state a prefix hit recomputes so a private
    /// window rebuilds its tail, or `None` when every window's pages are
    /// shared (the cache's `prefix_replay_window`).
    pub prefix_replay_window: Option<usize>,
    /// The DP prefill hold's ceiling in microseconds; `0` turns the hold off
    /// (`--dp-prefill-max-hold-us`).
    pub dp_prefill_max_hold_us: u64,
    /// How even the replicas' prompt work must be for a held DP prefill to
    /// run before its deadline (`--dp-prefill-balance-threshold`).
    pub dp_prefill_balance_threshold: f64,
    /// KV-pressure threshold: percent of the pool requests hold
    /// (`--decode-priority-kv-pct`).
    pub decode_priority_kv_pct: f64,
    /// Fails a request whose grammar has not compiled in this long; `0`
    /// disables it.
    pub grammar_park_timeout_secs: u64,
    /// Fails an active decoder that produces no token in this long; `0`
    /// disables it.
    pub decode_stall_timeout_secs: u64,
    /// Prefill/decode disaggregation: the role and its lease, deadline and
    /// capacity knobs.
    pub disagg: DisaggConfig,
    pub speculation: Speculation,
    /// Drafts a decode verify step checks by per-replica row count; `None`
    /// verifies K at every size.
    pub decode_verify_widths: Option<VerifyWidthSchedule>,
    /// Candidate verify widths for adaptive width, ascending; `None`
    /// keeps one width per step.
    pub adaptive_verify_widths: Option<Vec<usize>>,
    /// Smallest widest-replica row count that may verify below K; 1 is
    /// no floor.
    pub adaptive_verify_min_batch_size: usize,
    /// DP replicas the rows split across.
    pub data_parallel_degree: usize,
    /// Block-diffusion parameters, from the artifact's `block_diffusion`
    /// section. `None` on a token engine. The canvas width prices a
    /// block-diffusion row's KV reservation and query.
    pub block_diffusion: Option<engine_core::block_diffusion::BlockDiffusionParams>,
}

impl SchedulerConfig {
    /// Whether any decode batch size verifies fewer drafts than K, so a
    /// width choice exists at all.
    #[must_use]
    pub fn narrows_decode_verify(&self) -> bool {
        engine_core::verify_width::narrows_below_k(
            self.decode_verify_widths.as_ref(),
            self.adaptive_verify_widths.as_deref(),
            self.speculation.k,
        )
    }
}

/// What the scheduler reads about the decoder the executor runs: the per-row
/// inputs it builds for it and the ids its sampler may emit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // independent decoder inputs
pub struct Decoder {
    /// Takes per-token M-RoPE position ids.
    pub position_ids: bool,
    /// Takes the Engram lookback, which the host builds from tokens it must
    /// already know, so a step cannot launch before the previous one is read
    /// back.
    pub lookback: bool,
    /// Reads each position's successor token (a fused MTP drafter), so a
    /// prefill chunk or prefix-cache boundary replays its last cached token.
    pub successor_replay: bool,
    /// Exclusive upper bound on the token ids its sampler may emit.
    pub sampleable_vocab: usize,
}

/// The grammar backend the boot builds from the tokenizer side.
pub struct Grammar {
    /// `None` when the vocabulary cannot be recovered byte-exactly or the
    /// backend refuses it.
    pub cache: Option<GrammarCache>,
    /// Fingerprint of the vocabulary the backend indexes; `Some` even when the
    /// backend refused it.
    pub vocab_fingerprint: Option<Vec<u8>>,
    /// The ids that end a turn, which the backend was built with; empty when
    /// the model declares none.
    pub stop_tokens: Vec<u32>,
}

impl Grammar {
    /// No backend: requests that carry a grammar are refused.
    #[must_use]
    pub fn none() -> Self {
        Self {
            cache: None,
            vocab_fingerprint: None,
            stop_tokens: Vec::new(),
        }
    }

    /// Builds the backend over `model_id`'s vocabulary (an installed family
    /// table, else the `tokenizer.json` beside `weights_path`), stopping on
    /// `eos_token_ids`. `max_bytes` bounds the compiled templates (`0` bounds
    /// by count alone).
    #[must_use]
    pub fn load(
        model_id: &str,
        weights_path: &str,
        eos_token_ids: &[i64],
        max_bytes: usize,
    ) -> Self {
        let weights_dir = crate::formatspec_vocab::weights_dir(weights_path);
        let (cache, vocab_fingerprint) = load_grammar_cache(
            model_id,
            weights_dir.as_deref(),
            &grammar_eos_tokens(eos_token_ids),
            max_bytes,
        );
        Self {
            cache,
            vocab_fingerprint,
            stop_tokens: eos_token_ids
                .iter()
                .filter_map(|&t| u32::try_from(t).ok())
                .collect(),
        }
    }
}

/// What a driver about to park reads from [`Scheduler::poll_idle`].
#[derive(Clone, Copy, Debug)]
#[allow(clippy::struct_excessive_bools)] // independent wake reasons
pub struct IdleState {
    /// Time left before the earliest request under any bound overruns it.
    pub watchdog_deadline: Option<Duration>,
    /// Requests are queued or running.
    pub has_work: bool,
    /// KV saves or loads are still pending after the poll.
    pub saves_pending: bool,
    /// An import transfer or a side-stream cross-replica copy is in flight,
    /// so the driver polls for its landing at a short interval.
    pub imports_in_flight: bool,
    /// When a lone stuck head stops waiting for pins and leases to drain and
    /// preempts itself, if one is waiting.
    pub kv_wait_deadline: Option<Duration>,
}

/// What the scheduler takes from the executor the driver adopts, handed over
/// once by [`Scheduler::wire_executor`].
#[derive(Default)]
pub struct ExecutorWiring {
    /// The executor's shared vision embedding cache, which admission pins per
    /// request while the executor encodes into it. `None` on a text-only
    /// engine: the executor's cache then runs plain LRU with no pinning.
    pub vision_cache: Option<Arc<Mutex<VisionEmbeddingCache>>>,
    /// The KV cache has an embedding leaf and the vision encoder writes its
    /// misses on the device: the scheduler claims each image's rows in the
    /// arena and releases them once the prompt has consumed them.
    pub device_images: bool,
    /// The boot capture sweep's timed verify graphs, for the width choice.
    pub captured_verify_costs: Vec<engine_core::CapturedVerifyCost>,
    /// Wakes the driver loop when an off-thread grammar compile finishes;
    /// unused when no grammar vocabulary is loaded.
    pub grammar_compile_wake: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// A construction this slow logs its phases (`slow batch build`).
const SLOW_BUILD_MS: f64 = 100.0;

/// Each [`SCHED_CONSTRUCT_PARTS`] phase's total, the unit
/// [`Scheduler::log_slow_build`] subtracts two readings of.
type PartTotals = [u64; SCHED_CONSTRUCT_PARTS.len()];

/// Continuous-batching scheduler.
#[allow(clippy::struct_excessive_bools)] // independent runtime state flags
pub struct Scheduler {
    config: SchedulerConfig,
    decoder: Decoder,
    /// The unified KV manager: admission by demand, growth, preemption, the
    /// per-step KV inputs.
    unified: unified::UnifiedKv,
    /// Requests keep their attention replica until terminal release: their
    /// physical KV pages contain data only on that replica's TP group.
    dp_replicas: HashMap<RequestId, usize>,
    /// How DP prefill steps paired across replicas; see [`Self::hold_prefill`].
    pair_stats: data_parallel::PairStats,
    /// The step being built ran its prefill past a held prompt's deadline;
    /// counted with the step's pairing once its batch forms.
    pending_expired: bool,
    /// The DP prefill hold's online estimates and per-prompt deadlines.
    dp_hold: data_parallel::DpHold,
    request_mgr: Arc<RequestManager>,
    /// Every drained request and its phase. Scheduler-thread only.
    requests: Requests,
    policy: DefaultSchedulingPolicy,

    /// Requests in a dispatched batch awaiting results, with what that batch
    /// owes each ([`InFlight`]). Excluded from the policy snapshot so batches
    /// built while earlier batches are still in flight don't double-schedule
    /// a request. A commit, an exit or a withdrawn construct drops the record.
    in_flight: HashMap<RequestId, InFlight>,
    /// Bumped per `construct_batch`; the spec walk only reuses a live mask
    /// stamped with the current value.
    mask_epoch: u64,
    /// Source of `ReadyBatch::batch_id`. Incremented once per successfully
    /// constructed batch (the scheduler's single `construct_batch` success
    /// path), so ids start at `1` — `0` stays reserved for
    /// `ReadyBatch::default()`'s "unassigned" value. `&mut self` access to
    /// `construct_batch` means this never needs to be atomic.
    next_batch_id: u64,

    /// True only when the run loop driving this scheduler is *actively* running
    /// the overlap dispatch-before-commit pipeline (launch/retire). Set per run
    /// loop by the driver — NOT from executor capability alone — so it is true
    /// only for a loop that really defers the token commit. The overlap-specific
    /// batch mutations below (`cached_token_count` bump, the rows a step in
    /// flight lets the next one chain, [`Self::step_feed`]) are valid ONLY
    /// then: they assume the
    /// previous step's token was written to the GPU KV but not yet committed
    /// host-side. Under a synchronous loop (`execute()` then `advance()` commits
    /// each token before the next batch is built) applying the bump would
    /// double-count and push `cache_lengths` one slot past valid KV (OOB read →
    /// CUDA fault). Gate on this flag, never on the boot's overlap request
    /// or executor capability (could-run) alone.
    overlap_active: bool,

    /// The row kinds the fused spec graph serves, from the config's one
    /// capability snapshot, which admission and the executor read too.
    spec_caps: engine_core::config::SpecCapabilities,

    /// Test hook: plan every spec batch as a context step, as a batch the
    /// fused graph cannot verify is.
    #[cfg(test)]
    spec_off_for_test: bool,

    /// Positions the drafter writes past the verify ([`Speculation::draft_reach`]).
    /// Every KV reserve before a spec forward includes it, or the writes land
    /// on the null page.
    spec_draft_reach: usize,
    /// [`Speculation::k_draft_reach`], which the decode reserve prices.
    k_draft_reach: usize,
    /// The block part of `spec_draft_reach` ([`Speculation::block_reach`]); the
    /// rest is `k_draft_reach`.
    spec_block_reach: usize,

    /// The online fit over the per-row verify scores; `None` unless the
    /// boot's export verifies per row. Owned here because the scheduler
    /// thread both feeds and learns from the steps.
    spec_calibrator: Option<crate::spec_calibrator::SpecCalibrator>,
    /// The per-row scores, accepted counts and verified lengths one step
    /// collected, reused across steps so `advance` allocates nothing per
    /// step.
    spec_observation: SpecObservationBuffers,

    /// Compiled-grammar cache built from the model tokenizer. `None` when
    /// the tokenizer could not be loaded or grammar enforcement is not
    /// available. Compilation runs off the batch-construction path; the
    /// per-request matcher state is forked from a cached template.
    grammar_cache: Option<GrammarCache>,
    /// Fingerprint of the vocabulary the grammar backend indexes, captured from
    /// the read that built it so `GetModelInfo` and enforcement cannot report two
    /// different reads. `Some` even when the backend refused the vocabulary: it
    /// describes the tokenizer, not the backend's opinion of it.
    grammar_vocab_fingerprint: Option<Vec<u8>>,
    /// The ids that end a turn, which the grammar backend was built with;
    /// empty when the model declares none.
    grammar_stop_tokens: Vec<u32>,
    /// Cache generation at which a request was last told `Compiling`. Presence is
    /// the answer, which avoids re-reading the request's frame (a JSON document
    /// that can run to megabytes) to reach a result already held. Pruned to the
    /// queue each sweep.
    grammar_park_generation: HashMap<RequestId, u64>,
    /// When admission first found a request's template evicted, kept until a
    /// session is claimed. The park watchdog forgets a request the tick it reads
    /// `Ready`, so without this a request whose template keeps being evicted
    /// before admission recompiles forever. Removed by
    /// [`Self::clear_grammar_state`].
    grammar_evicted_since: HashMap<RequestId, Instant>,
    /// Requests a mask pass proved reached an accepting dead state, including
    /// released `ignore_eos` grammars. Retained until termination so clearing
    /// the request's grammar cannot erase its outcome.
    grammar_completed: HashSet<RequestId>,
    /// Per-request grammar constraint state, removed at termination. Entries
    /// survive preemption: a preempted grammar row recomputes against the very
    /// tokens its matcher already accepted, so the matcher must stay put.
    grammar_constraints: HashMap<RequestId, GrammarConstraint>,
    /// Dedicated thread pool for batch-parallel grammar mask computation.
    /// `Some` only when grammar enforcement is available (a cache is loaded)
    /// and the pool built successfully; `None` falls back to inline serial
    /// compute. Sized from `MACH_ENGINE_GRAMMAR_MASK_THREADS` or the host's
    /// available parallelism, capped at 16.
    grammar_mask_pool: Option<rayon::ThreadPool>,

    /// Non-normal stream terminations by reason (DISTINF-200).
    terminations: TerminationCounters,
    grammar_counters: GrammarCounters,
    spec_acceptance: SpecAcceptanceCounters,
    /// Adaptive verify width; `None` with the flag off, so the choice costs
    /// nothing then.
    adaptive_width: Option<AdaptiveVerifyWidth>,
    /// The width chosen for the step under construction; `verify_width`
    /// reads it, so one construct makes one choice.
    next_verify_width: Option<usize>,
    /// The previous adaptive step's width, so a change counts as a switch.
    last_adaptive_width: Option<usize>,
    /// The choice awaiting a constructed step, emitted only when the
    /// construct succeeds; a `None` construct drops it.
    pending_width_metrics: Option<PendingWidthMetrics>,
    /// Whether the lost-scores warning has fired; repeats only count.
    warned_unscored_choice: bool,

    /// Release every releasable sparse-offload page each step
    /// (`MACH_HISPARSE_FORCE_RELEASE=1`, read once at construction): a smoke
    /// test switch that exercises the hot-buffer path without real memory
    /// pressure. It releases, never adds pressure.
    hisparse_force_release: bool,
    /// See [`PendingMasks`]. Published by [`Self::publish_grammar_masks`]
    /// once the predecessor commits; the step's commit reads them back from
    /// its gate.
    pending_masks: Option<PendingMasks>,
    /// Grammar rows whose step ran without its gated masks, or was fed past
    /// a window tail its masks dropped, by that step's batch id. `advance`
    /// drops the step's tokens; until then the row sits out, since a
    /// successor would be fed from them.
    unmasked_discard: HashMap<RequestId, u64>,
    /// [`PartTotals`] at the end of the last construction, so the next one can
    /// log what it alone spent ([`Self::log_slow_build`]).
    phase_baseline: PartTotals,
    /// Prompts the last construction's claim round refused, with why: the ids
    /// and prompt lengths a slow-build line reports.
    claim_refusals: SmallVec<[(u64, usize, &'static str); 8]>,

    /// Shared vision embedding cache, cloned from the executor's when the
    /// in-engine vision path is active (see
    /// `ExecutorFacts::vision_cache`). The scheduler only manages entry
    /// lifetime through request pins and dispatched-batch leases; the executor
    /// does lookups/inserts at encode time. `None` on a text-only engine.
    vision_cache: Option<Arc<Mutex<VisionEmbeddingCache>>>,

    /// The engine's KV cache has an embedding leaf and its vision encoder
    /// writes misses on the device, so the scheduler claims each image's
    /// rows in the arena itself.
    device_images: bool,

    /// How grants hold an import's output: [`SchedulerConfig::disagg`]'s `output_reserve`
    /// at startup, `full` once a runtime downgrade applies.
    output_reserve: ImportOutputReserve,
    /// Set by a runtime downgrade until no grant or request priced
    /// incrementally remains; meanwhile grants still leave the waiters'
    /// demand.
    output_reserve_draining: bool,
    /// Extend-OOM victims in cost order (incremental output reserve, and
    /// after a downgrade until its drain ends), else the youngest.
    incremental_victims: bool,
    /// Each data-parallel replica's oldest recompute waiter this tick, or
    /// empty when no replica has one (incremental output reserve only).
    replica_waiters: Vec<Option<recompute_wait::ReplicaWaiter>>,
    /// [`SchedulerConfig::grammar_park_timeout_secs`]: waiting on a grammar compile.
    grammar_park: Watchdog,

    /// [`SchedulerConfig::decode_stall_timeout_secs`]: the gap between decode tokens.
    /// Assumes the policy gives every decode-mode request a turn well inside
    /// the bound; one that can starve a decoder must exclude starved rows from
    /// [`Requests::active_decode_progress`].
    decode_stall: Watchdog,

    /// Brings the kernel capture in line with its armed state, run by
    /// [`Self::construct_batch`] between draining submitted requests and
    /// emitting the batch span. See [`Self::set_capture_reconcile`].
    capture_reconcile: Option<Box<dyn FnMut() + Send + Sync>>,

    /// The imports this scheduler is driving, by request: planned and waiting
    /// for pages, reading, or landed and waiting on a grammar compile. The
    /// requests wait in the request manager's import queue until they join
    /// decode or fall back to a local prefill.
    imports: HashMap<RequestId, ImportState>,
    reservations: HashMap<RequestId, admission::Reservation>,
    expired_reservations: HashMap<RequestId, admission::ExpiredReservation>,
    preclaimed_imports: HashSet<RequestId>,
    kv_gauges: kv_observability::KvGauges,
    refusal_log: kv_observability::LogThrottle,
    /// Throttles [`log_slow_grammar_mask`] to one line a second per pass.
    slow_mask_log: kv_observability::LogThrottle,
    /// When retained proofs are next swept for ones past their lease window.
    next_proof_sweep: Instant,
    /// The clock every scheduling decision reads (see [`crate::clock`]).
    /// Telemetry keeps the host clock: it measures real time on purpose.
    clock: Arc<dyn Clock>,
}

/// Where a request's import stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ImportPhase {
    /// The handle validated; the request waits for pages and a decode seat.
    Planned,
    /// Pages are claimed and the transfer into them is in flight.
    Reading,
    /// The pages landed; the request joins decode once its grammar compiles.
    Landed,
}

#[derive(Clone, Copy, Debug)]
struct ImportState {
    phase: ImportPhase,
    /// Prompt tokens the import delivers: all but the last.
    tokens: usize,
    /// Prompt tokens claimed from the decoder's prefix cache.
    reused: usize,
    /// When the request entered its current phase.
    since: Instant,
    /// When the service received the request, for the queue-wait metric; when
    /// it was first planned if it carries no tracker.
    arrived: Instant,
    /// What kept the last start attempt from claiming pages, for the expiry
    /// counter.
    held_by: Option<&'static str>,
}

/// Bound on [`EntryState::extend_oom_self_preempts`] — see its doc comment.
const MAX_EXTEND_OOM_SELF_PREEMPTS: u32 = 5;

/// Cached blocks evicted per launch at most to keep a tier load's landing
/// pages free: about 1 ms of eviction on M3.1-Flash, where one load lands
/// some 1,000 blocks and a load comes every three to four steps at c48.
const RECLAIM_AHEAD_BLOCKS: usize = 512;

/// `max.spec_decode.eligibility_count` label for a batch that WILL run spec.
/// Compared by value in [`Scheduler::spec_decode_eligible`], so it must stay in
/// sync with the eligible arm of [`Scheduler::spec_eligibility`].
const SPEC_ELIGIBLE: &str = "eligible";

/// Per-row spec grammar masks. A final empty mask marks early completion.
use engine_core::SpecBitmaskRows;

/// Releases every releasable sparse-offload page on every step when set to
/// `1` (Hybrid `HiSparse`, smoke tests only).
const HISPARSE_FORCE_RELEASE_ENV: &str = "MACH_HISPARSE_FORCE_RELEASE";

/// The launched step whose grammar masks wait for its predecessor's commit.
struct PendingMasks {
    batch_id: u64,
    k: usize,
    /// The step's rows, in its row order.
    rows: Vec<RequestId>,
    /// Which rows prefill. A prompt row's matcher moves only at the commit of
    /// the chunk that ends its prompt, so its mask is the live matcher's like
    /// any row's, and its drafts are the MAGIC placeholders it carried.
    prefilling: Vec<bool>,
    /// Which prompt rows run the chunk that ends their prompt: the token they
    /// sample is their first, which their mask constrains.
    ends_prompt: Vec<bool>,
    /// The drafts each row carried at construct: what the device verifies
    /// for a row it does not feed from the step in flight.
    carried: Vec<SmallVec<[i64; 4]>>,
    masks: Arc<GrammarMaskGate>,
}

struct SpecRowWork<'a> {
    row: usize,
    /// The batch's carrier for this row.
    drafts: &'a [i64],
    constraint: &'a mut GrammarConstraint,
    /// This tick's apply-pass mask for the live state, reused as position 0.
    position0: Option<Vec<u32>>,
    /// Fill the window positions in parallel, each on its own fork.
    split: bool,
    /// One slot per window position, written by whichever thread fills it.
    fills: Vec<Option<TimedFill>>,
}

/// Up to `k+1` masks (`Ok`) or a position-0 failure (`Err`).
struct SpecRowResult {
    row: usize,
    walk: Result<SpecWalk, String>,
    /// `None` when the walk was settled without walking.
    timing: Option<MaskTiming>,
    /// The mid-window dead end the walk all-allowed past, for the log
    /// [`Scheduler::log_grammar_dead_end`] emits. `None` on every other exit.
    dead_end: Option<WindowDeadEnd>,
}

/// Retains a mid-window failure after its masks become all-allowed.
struct WindowDeadEnd {
    position: usize,
    error: String,
}

/// A window position's fill outcome, how long it took and when it landed.
struct TimedFill {
    outcome: MaskOutcome,
    took: Duration,
    landed: Instant,
}

/// Where one row's mask work went, for `max.grammar.spec_walk_duration` and
/// [`log_slow_grammar_mask`].
#[derive(Clone, Copy, Debug)]
struct MaskTiming {
    /// Start to the last landed fill: what the step waits on for this row.
    total: Duration,
    fork: Duration,
    /// Feeding drafts to the speculative session.
    feed: Duration,
    /// Every fill summed. A split row's fills overlap, so this can exceed
    /// `total`.
    fill: Duration,
    slowest_fill: Duration,
    slowest_position: usize,
    fills: usize,
    /// `None` for the apply pass, which fills position 0 alone.
    walk: Option<GrammarWalkMode>,
}

impl MaskTiming {
    /// The apply pass's one live-state fill.
    fn live(fill: Duration) -> Self {
        Self {
            total: fill,
            fork: Duration::ZERO,
            feed: Duration::ZERO,
            fill,
            slowest_fill: fill,
            slowest_position: 0,
            fills: 1,
            walk: None,
        }
    }

    fn is_slow(&self) -> bool {
        self.total >= SLOW_GRAMMAR_MASK || self.slowest_fill >= SLOW_GRAMMAR_MASK
    }
}

/// A row whose mask work, or any one fill of it, takes this long is logged by
/// [`log_slow_grammar_mask`]: the step waits on its slowest row, so this is the
/// tail worth joining to a grammar.
const SLOW_GRAMMAR_MASK: Duration = Duration::from_millis(10);

/// Log the request, grammar and time split behind a slow row's mask work, at
/// most once a second per pass. Callers pass the step's slowest row.
fn log_slow_grammar_mask(
    throttle: &kv_observability::LogThrottle,
    id: RequestId,
    constraint: &GrammarConstraint,
    timing: &MaskTiming,
) {
    if !timing.is_slow() {
        return;
    }
    let (key, pass) = match timing.walk {
        None => ("grammar_mask_live", "live"),
        Some(walk) => ("grammar_mask_walk", walk.label()),
    };
    let Some(suppressed) = throttle.admit(key, Instant::now()) else {
        return;
    };
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    warn!(
        request_id = id.0,
        grammar_id = constraint.grammar_id,
        grammar_bytes = constraint.grammar_bytes,
        gate = if constraint.gate.is_immediate() {
            "immediate"
        } else {
            "triggered"
        },
        pass,
        total_ms = ms(timing.total),
        fork_ms = ms(timing.fork),
        feed_ms = ms(timing.feed),
        fill_ms = ms(timing.fill),
        slowest_fill_ms = ms(timing.slowest_fill),
        slowest_position = timing.slowest_position,
        fills = timing.fills,
        suppressed,
        "slow grammar mask"
    );
}

/// Fill cost from which a row's window fills are spread across the pool. Below
/// it the per-position fork and task cost more than they save.
// TODO(anikitin): a fixed line, set from one devcontainer measurement; derive
// it from the measured fork and wake cost if rows near it flap.
const SPLIT_WINDOW_FILL: Duration = Duration::from_micros(200);

/// An import step on the scheduler thread that takes this long is logged: a
/// per-request step with its prompt length, since it costs time linear in the
/// prompt, and the connector poll with its outcome count. Either stalls every
/// row's decode until it finishes.
const SLOW_IMPORT_STEP: Duration = Duration::from_millis(100);

/// True iff every draft is the no-proposal sentinel `drafts_for_row` binds
/// for a row with none: the mask walk must not enter such a row.
fn is_sentinel_carrier(drafts: &[i64]) -> bool {
    drafts
        .iter()
        .all(|&token| token == engine_core::MAGIC_DRAFT_TOKEN_ID)
}

/// The scores a row without stored ones binds: the lowest bound, so it
/// ranks last.
fn unscored_row(k: usize) -> SmallVec<[f32; 4]> {
    smallvec::smallvec![-crate::spec_calibrator::SCORE_LIMIT; k]
}

/// Walk every row's window, from two rows (or one split row) on in parallel on
/// `pool`: `fan_out`'s shape, with the scope handed to each row so a split row
/// spawns its fills into it. Walks come back in work order.
fn walk_rows(pool: Option<&rayon::ThreadPool>, work: &mut [SpecRowWork<'_>]) -> Vec<WindowWalk> {
    match pool {
        Some(pool) if work.len() >= 2 || work.iter().any(|w| w.split) => {
            let mut walks: Vec<Option<WindowWalk>> = work.iter().map(|_| None).collect();
            pool.in_place_scope(|scope| {
                let mut rows = work.iter_mut().zip(walks.iter_mut());
                let first = rows.next();
                for (row, walk) in rows {
                    scope.spawn(move |scope| *walk = Some(row.walk(Some(scope))));
                }
                if let Some((row, walk)) = first {
                    *walk = Some(row.walk(Some(scope)));
                }
            });
            walks
                .into_iter()
                .map(|w| w.expect("in_place_scope joins every spawn"))
                .collect()
        }
        _ => work.iter_mut().map(|row| row.walk(None)).collect(),
    }
}

impl SpecRowWork<'_> {
    /// Walk this row's drafts, filling its window positions inline or, for a
    /// split row with a pool, spawned into `scope`. Every fill has landed once
    /// the scope (if any) joins; [`Self::finish`] reads them.
    fn walk<'s>(&'s mut self, scope: Option<&rayon::Scope<'s>>) -> WindowWalk {
        let fill = match scope {
            Some(scope) if self.split => WindowFill::Spawned(scope),
            _ => WindowFill::Inline,
        };
        walk_window(
            self.constraint,
            self.drafts,
            self.position0.take(),
            &mut self.fills,
            fill,
        )
    }

    fn finish(&mut self, walk: WindowWalk) -> SpecRowResult {
        let timing = walk.timing(&self.fills);
        if let Some(timing) = &timing {
            record_grammar_spec_walk(
                timing.total,
                self.constraint.grammar_size,
                timing.walk.unwrap_or(GrammarWalkMode::Inline),
            );
        }
        let mut dead_end = None;
        let walk = walk.finish(&mut self.fills, self.drafts.len(), &mut dead_end);
        SpecRowResult {
            row: self.row,
            walk,
            timing,
            dead_end,
        }
    }
}

/// Build the grammar mask thread pool, sized from
/// `MACH_ENGINE_GRAMMAR_MASK_THREADS` (clamped to >0) or host parallelism
/// capped at 16. Returns `None` when no grammar cache is present (nothing to
/// parallelize) or the pool fails to build (logged; callers fall back to
/// inline compute).
///
/// Public so `grammar_step_bench` sweeps the pool the engine runs on rather than
/// one built to the same recipe.
pub fn build_grammar_mask_pool(grammar_cache: Option<&GrammarCache>) -> Option<rayon::ThreadPool> {
    grammar_cache?;
    let num_threads = std::env::var("MACH_ENGINE_GRAMMAR_MASK_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(8, std::num::NonZero::get)
                .min(16)
        });
    match rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .thread_name(|i| format!("grammar-mask-{i}"))
        .build()
    {
        Ok(pool) => Some(pool),
        Err(err) => {
            warn!("failed to build grammar mask thread pool, using inline compute: {err}");
            None
        }
    }
}

/// Bounded number of distinct compiled grammars kept in the cache. Sized
/// for the handful of distinct schemas a serving deployment typically
/// cycles through; LRU eviction handles overflow.
const GRAMMAR_CACHE_CAPACITY: usize = 128;

/// Gating state of one grammar-constrained request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateState {
    /// Free-form generation: no token mask, tokens not fed to the matcher.
    /// Watching for a suspend or trigger token to switch to `Enforcing`.
    /// A request that hits EOS while suspended completes freely with no
    /// enforcement error.
    Suspended,
    /// Grammar active: masks are computed and every sampled token is fed
    /// to the matcher.
    Enforcing,
}

/// What a dispatched, uncommitted batch owes one request
/// ([`Scheduler::in_flight`]).
#[derive(Clone, Copy, Default)]
struct InFlight {
    /// The dispatched work is a prompt chunk.
    prompt: bool,
    /// The chunk's length when it still leaves prompt tokens: the row holds
    /// its replica's next prompt step.
    continuing: Option<usize>,
    /// The length of an earlier chunk still in flight when this one was
    /// dispatched (overlap only). This chunk was built from where that one
    /// ends. The earlier step's commit advances the prompt by its own chunk
    /// and leaves the request running and in flight, owned by the later step.
    /// At most one earlier chunk per row: the overlap loop commits a step
    /// before it builds the one after next.
    requeued: Option<usize>,
    /// The construct under way may re-dispatch the continuing chunk's
    /// prompt while that chunk is in flight ([`Scheduler::requeue_prefill_view`]):
    /// the claim round prices and cuts its next chunk from where the chunk in
    /// flight ends. Reset at every construct.
    requeue_candidate: bool,
    /// The sampling offset of a decode row before the construct that last
    /// dispatched it reserved a seed, which a withdrawal restores.
    seed: u64,
    /// The tokens that construct added to `EntryState::inflight_decodes`.
    fed: u32,
}
/// Grammar matcher plus the gating FSM that decides when it applies, driven by
/// the [`Gate`] the request's grammar frame carries.
#[allow(clippy::struct_excessive_bools)] // independent per-row facts, not a state machine
struct GrammarConstraint {
    session: MatcherSession,
    state: GateState,
    gate: Gate,
    /// FNV-1a of the wire frame: the join key between this request's log line
    /// and the compile-rejection line for the same schema.
    grammar_id: u64,
    /// The compiled grammar's host bytes as the backend reports them (zero
    /// when it cannot tell), read once at registration, and their bucket.
    grammar_bytes: usize,
    grammar_size: GrammarSizeBucket,
    /// Steps a mask was installed on. Zero means the grammar compiled and then
    /// constrained nothing.
    masked_steps: u64,
    /// The request keeps generating past a completed grammar instead of
    /// stopping, so benchmark lengths hold. Read once here rather than per step.
    ignore_eos: bool,
    /// Last apply-pass mask for the live state and the
    /// [`Scheduler::mask_epoch`] it was filled in.
    live_mask: Option<Vec<u32>>,
    live_mask_epoch: u64,
    /// How long the apply pass took to fill `live_mask`: its window fills
    /// cost about the same, which decides whether the spec walk splits them.
    fill_cost: Duration,
}

/// What a terminal path already knows about a request, read from the lock it
/// was already holding: [`Scheduler::finish_grammar_request`] runs on every
/// termination including grammar-free traffic, so it must not take one of its
/// own (the same reason `apply_grammar_masks` returns early on an empty map).
#[derive(Clone, Copy, Default)]
struct GrammarFinish {
    has_grammar: bool,
    /// The client is already gone: the document was abandoned mid-stream, so
    /// probing whether it could have ended here says nothing about the schema.
    cancelled: bool,
}

fn gates_on(ids: &[TokenId], tok: i64) -> bool {
    u32::try_from(tok).is_ok_and(|tok| ids.contains(&TokenId(tok)))
}

// Parallel mask computation moves `&mut GrammarConstraint` (and its
// `MatcherSession`) across rayon worker threads. Statically assert both are
// `Send` so a future upstream change that breaks this fails to compile here
// rather than at the rayon call site with a noisier error.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<MatcherSession>();
    assert_send::<GrammarConstraint>();
};
use engine_core::{phase, phase::Phase};

/// Outcome of computing one sequence's grammar mask. `Failed` carries the
/// diagnostic that [`Scheduler::fail_request`] surfaces on the token stream.
enum MaskOutcome {
    Mask(Vec<u32>),
    /// The grammar allows no further token from an accepting state: the
    /// constrained output is complete.
    Complete,
    Failed(String),
}

/// Compute the allowed-token mask for one already-`Enforcing` session.
/// Free function so it can run on a rayon worker thread without borrowing
/// `&self`. The gate check lives in the caller's filter; this assumes the
/// gate is `Enforcing`.
///
/// A dead state splits on whether the matcher accepts: from an accepting state
/// there is simply nothing left to generate (`Complete`), which is a stop
/// condition and outranks `ignore_eos` unless the caller releases the grammar
/// (see [`Scheduler::release_completed_grammar`]); from a non-accepting one the output is
/// truncated mid-grammar and the request `Failed`.
fn compute_mask_for(session: &mut MatcherSession) -> MaskOutcome {
    let terminated = session.fill();
    if let Some(error) = session.error() {
        return MaskOutcome::Failed(format!("grammar mask computation failed: {error}"));
    }
    if !session.mask().any_allowed() {
        let complete = if terminated {
            true
        } else {
            match session.is_complete_without_stop_token() {
                Ok(complete) => complete,
                Err(error) => {
                    return MaskOutcome::Failed(format!(
                        "grammar completion query failed: {error}"
                    ));
                }
            }
        };
        if complete {
            return MaskOutcome::Complete;
        }
        return MaskOutcome::Failed(
            "grammar reached a dead state: no token allowed (accepting: false)".to_string(),
        );
    }
    // Emit the matcher's packed words verbatim (LSB-first, set bit = allowed).
    MaskOutcome::Mask(session.mask().words().to_vec())
}

/// [`compute_mask_for`] at window `position`, timed and recorded to
/// `max.grammar.mask_fill_duration` on the calling thread.
fn timed_fill(session: &mut MatcherSession, position: usize, size: GrammarSizeBucket) -> TimedFill {
    let start = Instant::now();
    let outcome = compute_mask_for(session);
    let landed = Instant::now();
    let took = landed.duration_since(start);
    let position = if position == 0 {
        GrammarFillPosition::First
    } else {
        GrammarFillPosition::Window
    };
    record_grammar_mask_fill(took, position, size);
    TimedFill {
        outcome,
        took,
        landed,
    }
}

/// Fan a grammar work set out to `pool` in one submit-and-join, with the
/// calling thread running one item itself: it starts at t=0 while the pool's
/// parked workers wake, instead of waiting out that wake on `install`. Public
/// so `tests/grammar_step_bench.rs` measures the fan-out the engine runs, not
/// a copy of it. Results come back in work order, so callers that scatter by
/// row index see byte-identical output to the serial path.
pub fn fan_out<T, R, F>(pool: &rayon::ThreadPool, work: &mut [T], compute: F) -> Vec<R>
where
    T: Send,
    R: Send,
    F: Fn(&mut T) -> R + Copy + Send,
{
    if work.len() < 2 {
        return work.iter_mut().map(compute).collect();
    }
    let (first, rest) = work.split_first_mut().expect("len checked above");
    let mut slots: Vec<Option<R>> = (0..rest.len()).map(|_| None).collect();
    let own = pool.in_place_scope(|scope| {
        for (slot, item) in slots.iter_mut().zip(rest) {
            scope.spawn(move |_| *slot = Some(compute(item)));
        }
        compute(first)
    });
    std::iter::once(own)
        .chain(
            slots
                .into_iter()
                .map(|r| r.expect("in_place_scope joins every spawn")),
        )
        .collect()
}

struct SpecWalk {
    /// One entry per masked position, up to `k + 1`.
    masks: Vec<Option<Vec<u32>>>,
}

/// [`walk_window`] with every fill inline, then [`WindowWalk::finish`]: one
/// row's window on the calling thread.
#[cfg(test)]
fn compute_spec_masks_for(
    constraint: &mut GrammarConstraint,
    draft_tokens: &[i64],
    position0: Option<Vec<u32>>,
) -> Result<SpecWalk, String> {
    let mut fills = window_fill_slots(draft_tokens.len());
    let walk = walk_window(
        constraint,
        draft_tokens,
        position0,
        &mut fills,
        WindowFill::Inline,
    );
    walk.finish(&mut fills, draft_tokens.len(), &mut None)
}

fn window_fill_slots(k: usize) -> Vec<Option<TimedFill>> {
    (0..=k).map(|_| None).collect()
}

/// Where [`walk_window`] fills the positions it does not seed.
#[derive(Clone, Copy)]
enum WindowFill<'a, 's> {
    /// On the walk's session, in position order, stopping at the first
    /// position that is not a mask: the row costs its fills back to back.
    Inline,
    /// Each on a fork of its own, spawned while the walk feeds the next draft:
    /// the row costs its draft chain plus one fill, at a fork per position.
    Spawned(&'a rayon::Scope<'s>),
}

/// A window position as the draft walk left it.
enum WindowPosition {
    /// Suspended here: all-allowed, nothing to fill.
    Free,
    /// The apply pass's mask for the live state.
    Seeded(Vec<u32>),
    /// Its outcome is in the matching fill slot.
    Filled,
}

/// Why the draft walk stopped feeding drafts, at the position whose mask the
/// stop follows.
enum WalkEnd {
    /// Every draft fed, or an inline fill that was not a mask.
    Window,
    /// The grammar refused the draft at this position.
    Refused(usize),
}

/// A speculative window walked along its drafts, its fills possibly still in
/// flight. [`Self::finish`] reads them once they have landed.
enum WindowWalk {
    /// Decided without a usable walk, including a failed rollback.
    Settled(Result<SpecWalk, String>),
    Walked {
        positions: Vec<WindowPosition>,
        end: WalkEnd,
        clock: WalkClock,
        /// The row outlives a completed grammar, so completion closes no window.
        ignore_eos: bool,
    },
}

/// Where a draft walk spent its own thread's time. Its fills carry their own.
#[derive(Clone, Copy)]
struct WalkClock {
    started: Instant,
    /// When the walk returned; a split walk's fills may land after it.
    walked: Instant,
    /// A split walk's fork per filled position.
    fork: Duration,
    feed: Duration,
    walk: GrammarWalkMode,
}

/// Per-position grammar masks for a fused MTP spec step, walked speculatively over
/// the request's matcher.
///
/// The fused step verifies `k+1` positions at once, but the mask at position
/// `i+1` depends on the token chosen at `i`. The accepted trajectory is unknown
/// pre-step; the draft trajectory is not, so position 0 masks from the live
/// state and position `i>0` after consuming drafts `0..i`. A mask
/// is stale only past the first draft divergence, which the on-device acceptance
/// sampler discards, and `advance_decode_sequence` re-validates every committed
/// token against the live matcher as the unconditional fail-closed backstop.
///
/// Feeding a draft is cheap and filling a mask is not, so the walk only feeds:
/// each fill runs where `fill` says, and [`WindowWalk::finish`] reads the
/// outcomes in position order, so an inline and a spawned walk return the same
/// window. A spawned walk feeds past a position that turns out to end the
/// window; `finish` drops what it filled there.
///
/// `position0` is this tick's apply-pass mask for the live state; `None`
/// fills position 0 from the speculative session.
#[allow(clippy::too_many_lines)] // Keep the speculative walk and its unwind in one scope.
fn walk_window<'s>(
    constraint: &mut GrammarConstraint,
    draft_tokens: &[i64],
    mut position0: Option<Vec<u32>>,
    fills: &'s mut [Option<TimedFill>],
    fill: WindowFill<'_, 's>,
) -> WindowWalk {
    // Beyond this depth, copying parser history costs more than inline fills.
    const INLINE_DEPTH: usize = 1000;
    let fill = if constraint.session.consumed_tokens() >= INLINE_DEPTH {
        WindowFill::Inline
    } else {
        fill
    };
    let start = Instant::now();
    let mut clock = WalkClock {
        started: start,
        walked: start,
        fork: Duration::ZERO,
        feed: Duration::ZERO,
        walk: match fill {
            WindowFill::Inline => GrammarWalkMode::Inline,
            WindowFill::Spawned(_) => GrammarWalkMode::Split,
        },
    };
    let size = constraint.grammar_size;
    let mut state = constraint.state;
    let gate = &constraint.gate;
    let k = draft_tokens.len();
    let mut window = Vec::with_capacity(k + 1);
    let mut slots = fills.iter_mut();
    let mut end = WalkEnd::Window;

    let walk = |session: &mut MatcherSession| {
        for i in 0..=k {
            let slot = slots.next().expect("one fill slot per window position");
            // Mask at position i (the bonus position is i == k).
            match state {
                GateState::Suspended => window.push(WindowPosition::Free), // no matcher touch
                GateState::Enforcing => {
                    if let Some(words) = (i == 0).then(|| position0.take()).flatten() {
                        window.push(WindowPosition::Seeded(words));
                    } else {
                        window.push(WindowPosition::Filled);
                        if !fill_position(session, slot, fill, &mut clock, i, size) {
                            break;
                        }
                    }
                }
            }
            let Some(&draft) = draft_tokens.get(i) else {
                break;
            };

            let feed_start = Instant::now();
            let stop = match state {
                GateState::Enforcing => {
                    let refused = consume_grammar_token(session, draft).is_some();
                    if refused {
                        end = WalkEnd::Refused(i);
                    }
                    refused
                }
                GateState::Suspended => {
                    if let Some(fed) = suspended_flip(gate, draft) {
                        state = GateState::Enforcing;
                        if fed {
                            let _ = consume_grammar_token(session, draft);
                        }
                    }
                    false
                }
            };
            clock.feed += feed_start.elapsed();
            if stop {
                break;
            }
        }
    };
    if let Err(error) = constraint.session.speculate(walk) {
        return WindowWalk::Settled(Err(format!("grammar speculative walk failed: {error}")));
    }
    clock.walked = Instant::now();
    WindowWalk::Walked {
        positions: window,
        end,
        clock,
        ignore_eos: constraint.ignore_eos,
    }
}

/// Fill window position `i` from `session`'s state, where `fill` says. `false`
/// when an inline fill was not a mask, which ends the window there.
fn fill_position<'s>(
    session: &mut MatcherSession,
    slot: &'s mut Option<TimedFill>,
    fill: WindowFill<'_, 's>,
    clock: &mut WalkClock,
    i: usize,
    size: GrammarSizeBucket,
) -> bool {
    let spawned = match fill {
        WindowFill::Spawned(scope) => {
            let start = Instant::now();
            let fork = session.fork();
            clock.fork += start.elapsed();
            fork.map(|fork| (scope, fork))
        }
        WindowFill::Inline => None,
    };
    // A failed fork fills here instead, as an inline walk would.
    if let Some((scope, mut fork)) = spawned {
        scope.spawn(move |_| *slot = Some(timed_fill(&mut fork, i, size)));
        return true;
    }
    let filled = timed_fill(session, i, size);
    let masked = matches!(filled.outcome, MaskOutcome::Mask(_));
    *slot = Some(filled);
    masked
}

impl WindowWalk {
    /// Where the row's time went, once every fill has landed. Counts fills
    /// [`Self::finish`] drops, since the row waited for them all the same.
    fn timing(&self, fills: &[Option<TimedFill>]) -> Option<MaskTiming> {
        let Self::Walked { clock, .. } = self else {
            return None;
        };
        let mut timing = MaskTiming {
            total: Duration::ZERO,
            fork: clock.fork,
            feed: clock.feed,
            fill: Duration::ZERO,
            slowest_fill: Duration::ZERO,
            slowest_position: 0,
            fills: 0,
            walk: Some(clock.walk),
        };
        let mut last = clock.walked;
        for (position, filled) in fills.iter().enumerate() {
            let Some(filled) = filled else { continue };
            timing.fill += filled.took;
            timing.fills += 1;
            if filled.took > timing.slowest_fill {
                timing.slowest_fill = filled.took;
                timing.slowest_position = position;
            }
            last = last.max(filled.landed);
        }
        timing.total = last.duration_since(clock.started);
        Some(timing)
    }

    /// The window's masks, read from `fills` in position order. Returns up to
    /// `k+1` entries: `None` all-allowed, `Some(mask)` the matcher's allowlist,
    /// and an empty mask closing a row whose grammar is complete. `Err` is
    /// reserved for a position-0 failure, which `apply_grammar_masks` has
    /// already caught for every row it could; it stays as the backstop.
    fn finish(
        self,
        fills: &mut [Option<TimedFill>],
        k: usize,
        dead_end: &mut Option<WindowDeadEnd>,
    ) -> Result<SpecWalk, String> {
        let (positions, end, ignore_eos) = match self {
            Self::Settled(walk) => return walk,
            Self::Walked {
                positions,
                end,
                ignore_eos,
                ..
            } => (positions, end, ignore_eos),
        };
        let mut masks: Vec<Option<Vec<u32>>> = Vec::with_capacity(k + 1);
        for (i, position) in positions.into_iter().enumerate() {
            let mask = match position {
                WindowPosition::Free => None,
                WindowPosition::Seeded(words) => Some(words),
                WindowPosition::Filled => match fills[i]
                    .take()
                    .expect("a filled position's outcome lands before finish")
                    .outcome
                {
                    MaskOutcome::Mask(v) => Some(v),
                    MaskOutcome::Complete if ignore_eos => {
                        // The matcher is spent, so the rest of the window is
                        // free; `advance` releases the constraint at the token
                        // that completed it.
                        masks.resize(k + 1, None);
                        return Ok(SpecWalk { masks });
                    }
                    MaskOutcome::Complete => {
                        // Accepting, so nothing from here on is legal. Left
                        // all-allowed, the on-device bonus would commit a token
                        // the live matcher rejects, surfacing a clean stop as
                        // `grammar_enforcement_failed`.
                        masks.push(Some(Vec::new()));
                        return Ok(SpecWalk { masks });
                    }
                    MaskOutcome::Failed(e) => {
                        if i == 0 {
                            // Real dead state on the live matcher — fail the
                            // request, same as the non-spec masked path would.
                            return Err(e);
                        }
                        // The device discards rejected draft positions.
                        // The host backstop covers the all-allowed tail.
                        *dead_end = Some(WindowDeadEnd {
                            position: i,
                            error: e,
                        });
                        masks.push(None);
                        masks.resize(k + 1, None);
                        return Ok(SpecWalk { masks });
                    }
                },
            };
            masks.push(mask);
            // Draft i is grammar-illegal: the on-device mask at i forbids it,
            // so it is rejected and positions i+1..k are discarded. Remaining
            // masks are all-allowed (never commit).
            if matches!(end, WalkEnd::Refused(at) if at == i) {
                masks.resize(k + 1, None);
                return Ok(SpecWalk { masks });
            }
        }
        debug_assert_eq!(masks.len(), k + 1, "an unbroken walk masks every position");
        Ok(SpecWalk { masks })
    }
}

/// The position where row `row`'s grammar completed, if the committed window
/// reached it, so the caller can drop the on-device bonus one past it.
///
/// [`WindowWalk::finish`]'s `Complete` arm marks that position with a
/// zero-length mask, which nothing else emits: [`compute_mask_for`] returns
/// `Mask` only when `any_allowed()` holds, and those words span the vocab. The
/// window reached the mark only when it is one token longer — a draft rejected
/// earlier leaves the bonus at a still-legal position.
fn spec_completion_boundary(
    masks: Option<&SpecBitmaskRows>,
    row: usize,
    committed_len: usize,
) -> Option<usize> {
    let row_masks = masks?.get(row)?;
    let boundary = row_masks
        .iter()
        .position(|m| matches!(m, Some(v) if v.is_empty()))?;
    (committed_len == boundary + 1).then_some(boundary)
}

#[cfg(any(test, feature = "test-util"))]
impl Default for SchedulerConfig {
    /// A test schedule: 32 rows of 2048 tokens, one replica, no prefix
    /// caching, speculation or disaggregation, and the boot flags' defaults.
    fn default() -> Self {
        Self {
            max_batch_size: 32,
            max_seq_len: 2048,
            max_batch_total_tokens: None,
            max_image_embedding_rows: 0,
            encoder_pulls_required: false,
            enable_prefix_caching: false,
            prefix_replay_window: None,
            dp_prefill_max_hold_us: 0,
            dp_prefill_balance_threshold: engine_core::config::DEFAULT_DP_PREFILL_BALANCE_THRESHOLD,
            decode_priority_kv_pct: engine_core::config::DEFAULT_DECODE_PRIORITY_KV_PCT,
            grammar_park_timeout_secs: 30,
            decode_stall_timeout_secs: 300,
            disagg: DisaggConfig::default(),
            speculation: Speculation::default(),
            decode_verify_widths: None,
            adaptive_verify_widths: None,
            adaptive_verify_min_batch_size: 1,
            data_parallel_degree: 1,
            block_diffusion: None,
        }
    }
}

/// Initial gate state at constraint creation: a gate naming any token means the
/// request begins in a free region, an empty one means the grammar is enforced
/// from the first generated token. The prompt is deliberately not consulted —
/// the plan already decided whether the request resumes inside a free region.
fn initial_gate_state(gate: &Gate) -> GateState {
    if gate.is_immediate() {
        GateState::Enforcing
    } else {
        GateState::Suspended
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        self.request_mgr.close_import_controls();
    }
}

impl Scheduler {
    /// A test scheduler over `kv` under `config`: no grammar backend, a
    /// decoder whose sampler emits ids below `sampleable_vocab`, deciding on
    /// the system clock.
    #[cfg(any(test, feature = "test-util"))]
    #[must_use]
    pub fn for_test(
        config: SchedulerConfig,
        kv: Arc<UnifiedKvCache>,
        policy: Option<DefaultSchedulingPolicy>,
        sampleable_vocab: usize,
    ) -> Self {
        Self::serving(
            config,
            kv,
            Grammar::none(),
            Decoder {
                position_ids: false,
                lookback: false,
                successor_replay: false,
                sampleable_vocab,
            },
            policy,
            Arc::new(crate::clock::SystemClock),
        )
    }

    /// A scheduler over the unified KV manager: admission by demand, the 3.13
    /// victim rule, recompute preemption with prefix-cache resume, one KV step
    /// per DP replica pool, deciding on `clock`.
    #[must_use]
    pub fn serving(
        config: SchedulerConfig,
        kv: Arc<UnifiedKvCache>,
        grammar: Grammar,
        decoder: Decoder,
        policy: Option<DefaultSchedulingPolicy>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        let unified = unified::UnifiedKv::new(kv, config.max_batch_size, Arc::clone(&clock));
        let replicas = unified.replicas;
        let serves_imports = config
            .disagg
            .role
            .is_some_and(engine_core::disagg::DisaggRole::imports);
        // The page gauges' `class` label is a leaf index.
        engine_telemetry::metrics::register_series_at_zero(
            replicas.max(1),
            unified.bindings.len().max(1),
            serves_imports,
        );
        Self::build(config, grammar, decoder, unified, policy, clock)
    }

    #[allow(clippy::too_many_lines)] // one field initializer per scheduler map
    fn build(
        config: SchedulerConfig,
        grammar: Grammar,
        decoder: Decoder,
        unified: unified::UnifiedKv,
        policy: Option<DefaultSchedulingPolicy>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        let serves_imports = config
            .disagg
            .role
            .is_some_and(engine_core::disagg::DisaggRole::imports);
        let output_reserve = config.disagg.output_reserve;
        engine_telemetry::metrics::record_disagg_output_reserve_mode(
            output_reserve == ImportOutputReserve::Incremental,
            config.disagg.startup_output_reserve().label(),
        );
        let Grammar {
            cache: grammar_cache,
            vocab_fingerprint: grammar_vocab_fingerprint,
            stop_tokens: grammar_stop_tokens,
        } = grammar;
        // Captured before the struct literal moves `config`.
        let decode_seats = serves_imports.then_some(config.max_batch_size);
        let grammar_park = Watchdog::from_secs(config.grammar_park_timeout_secs);
        let decode_stall = Watchdog::from_secs(config.decode_stall_timeout_secs);
        let spec_caps = config.speculation.capabilities;
        let spec_draft_reach = config.speculation.draft_reach();
        let k_draft_reach = config.speculation.k_draft_reach;
        let spec_block_reach = config.speculation.block_reach;
        // The calibrator only pays off when a step can narrow; at full
        // budget its coefficients never change which drafts run.
        let spec_calibrator = (config.speculation.per_row_verify && config.narrows_decode_verify())
            .then(|| {
                crate::spec_calibrator::SpecCalibrator::new(
                    config.speculation.k,
                    crate::spec_calibrator::SpecCalibratorParams::default(),
                )
            });
        let policy = policy.unwrap_or_default();
        let adaptive_width = config.adaptive_verify_widths.as_ref().map(|widths| {
            let params = AdaptiveVerifyWidthParams {
                min_batch_size: config.adaptive_verify_min_batch_size,
                ..AdaptiveVerifyWidthParams::default()
            };
            AdaptiveVerifyWidth::new(widths, config.speculation.per_row_verify, params)
        });
        // The floor compares against the widest replica's rows, so a floor
        // above what any replica can hold narrows nothing.
        if let Some(widths) = &config.adaptive_verify_widths {
            let widest_replica_rows = config.max_batch_size.div_ceil(config.data_parallel_degree);
            if config.adaptive_verify_min_batch_size > widest_replica_rows {
                warn!(
                    floor = config.adaptive_verify_min_batch_size,
                    widest_replica_rows,
                    widths = ?widths,
                    "the adaptive floor exceeds the widest replica's max rows; \
                     every step verifies K"
                );
            }
        }
        let replicas = unified.replicas;
        if replicas > 1 {
            assert!(
                policy
                    .max_prefill_tokens_per_sequence()
                    .is_some_and(|budget| budget >= replicas && budget.is_multiple_of(replicas)),
                "data parallel scheduling requires chunked prefill with an even, nonzero global token budget",
            );
        }
        let request_mgr = Arc::new(
            RequestManager::new()
                .with_clock(Arc::clone(&clock))
                .counting_served_whole(serves_imports)
                .pricing_incremental_output(output_reserve == ImportOutputReserve::Incremental)
                .publishing_decode_seats(decode_seats),
        );
        let mut sched = Self {
            config,
            decoder,
            unified,
            dp_replicas: HashMap::new(),
            pair_stats: data_parallel::PairStats::default(),
            pending_expired: false,
            dp_hold: data_parallel::DpHold::default(),
            spec_calibrator,
            spec_observation: SpecObservationBuffers::default(),
            mask_epoch: 0,
            requests: Requests::new(Arc::clone(&request_mgr)),
            request_mgr,
            policy,
            in_flight: HashMap::new(),
            next_batch_id: 0,
            overlap_active: false,
            spec_caps,
            #[cfg(test)]
            spec_off_for_test: false,
            spec_draft_reach,
            k_draft_reach,
            spec_block_reach,
            grammar_cache: None,
            grammar_vocab_fingerprint,
            grammar_stop_tokens,
            grammar_park_generation: HashMap::new(),
            grammar_evicted_since: HashMap::new(),
            grammar_completed: HashSet::new(),
            grammar_constraints: HashMap::new(),
            grammar_mask_pool: None,
            terminations: TerminationCounters::default(),
            grammar_counters: GrammarCounters::default(),
            spec_acceptance: SpecAcceptanceCounters::default(),
            adaptive_width,
            next_verify_width: None,
            last_adaptive_width: None,
            pending_width_metrics: None,
            warned_unscored_choice: false,
            hisparse_force_release: std::env::var_os(HISPARSE_FORCE_RELEASE_ENV)
                .is_some_and(|v| v == "1"),
            pending_masks: None,
            unmasked_discard: HashMap::new(),
            phase_baseline: [0; SCHED_CONSTRUCT_PARTS.len()],
            claim_refusals: SmallVec::new(),
            vision_cache: None,
            device_images: false,
            output_reserve,
            output_reserve_draining: false,
            incremental_victims: output_reserve == ImportOutputReserve::Incremental,
            replica_waiters: Vec::new(),
            grammar_park,
            decode_stall,
            capture_reconcile: None,
            imports: HashMap::new(),
            reservations: HashMap::new(),
            expired_reservations: HashMap::new(),
            preclaimed_imports: HashSet::new(),
            kv_gauges: kv_observability::KvGauges::default(),
            refusal_log: kv_observability::LogThrottle::default(),
            slow_mask_log: kv_observability::LogThrottle::default(),
            next_proof_sweep: clock.now(),
            clock,
        };
        sched.install_grammar_cache(grammar_cache);
        sched.log_dp_prefill_hold();
        sched
    }

    /// Set whether the active run loop is running overlap (launch/retire,
    /// dispatch-before-commit). Called by the driver when it starts the loop,
    /// with the truth for that run — `true` only when the token commit is
    /// deferred (`Engine::run`'s overlap branch, taken when the executor is
    /// overlap-capable), `false` for the plain branch and for `Engine::step`
    /// even when the executor is capable. Until set true, the overlap-specific
    /// batch mutations stay off and the scheduler behaves as the synchronous
    /// path — so asking for overlap without an active overlap loop runs
    /// safely as plain decode rather than corrupting cache metadata.
    pub fn set_overlap_active(&mut self, active: bool) {
        self.overlap_active = active;
    }

    /// Run `reconcile` inside every [`Self::construct_batch`], after submitted
    /// requests are drained and before the batch span is emitted.
    ///
    /// A traced request arms the kernel capture before it is enqueued, so any
    /// request this construct drains has already armed it. Reconciling here,
    /// rather than before the construct, means a request submitted from another
    /// thread while the construct runs still finds the capture recording when
    /// its batch span is emitted, so the batch registers with the kernel export
    /// instead of exporting as an orphan. The driver wires this on the thread
    /// that owns the CUDA context, which is the thread that calls
    /// `construct_batch`.
    pub fn set_capture_reconcile(&mut self, reconcile: impl FnMut() + Send + Sync + 'static) {
        self.capture_reconcile = Some(Box::new(reconcile));
    }

    /// Hands the scheduler what it takes from the executor the driver
    /// adopted. The driver calls this once, before the first construct.
    pub fn wire_executor(&mut self, wiring: ExecutorWiring) {
        let ExecutorWiring {
            vision_cache,
            device_images,
            captured_verify_costs,
            grammar_compile_wake,
        } = wiring;
        self.set_vision_cache(vision_cache);
        self.set_device_images(device_images);
        self.set_captured_verify_costs(&captured_verify_costs);
        if let (Some(cache), Some(wake)) = (&self.grammar_cache, grammar_compile_wake) {
            cache.set_compile_wake(wake);
        }
    }

    /// Wire the shared vision embedding cache (the executor's, cloned by the
    /// driver at initialize). Enables the scheduler-side lifetime management:
    /// acquire for active images, release after their final prefill use.
    /// Without it the scheduler still builds vision batches; the executor's cache then runs
    /// plain LRU with no request pinning.
    fn set_vision_cache(&mut self, cache: Option<Arc<Mutex<VisionEmbeddingCache>>>) {
        self.vision_cache = cache;
    }

    /// The engine turns this on when its KV cache has an embedding leaf and
    /// its vision encoder writes misses on the device: the scheduler then
    /// claims each image's rows in the arena and releases them once the
    /// prompt has consumed them.
    fn set_device_images(&mut self, on: bool) {
        self.device_images = on;
    }

    /// Hands the boot capture sweep's timed graphs to the width choice.
    fn set_captured_verify_costs(&mut self, costs: &[engine_core::CapturedVerifyCost]) {
        if let Some(controller) = self.adaptive_width.as_mut() {
            controller.set_cost_table(costs);
            // An untimed width is never chosen, so a boot that timed none
            // would serve without narrowing; say which widths dropped.
            let untimed = controller.untimed_narrow_widths();
            if !untimed.is_empty() {
                warn!(
                    ?untimed,
                    "no boot replay timed these adaptive widths; the choice drops them"
                );
            }
            if controller.untimed_widest() {
                warn!("no boot replay timed the widest adaptive width; the choice keeps it");
            }
        }
    }

    /// Pins images selected for this chunk; future images are acquired only
    /// when reached. Repeated content keys remain idempotent per request.
    fn acquire_vision_refs(&self, seq: &SequenceInfo) {
        let Some(cache) = &self.vision_cache else {
            return;
        };
        if seq.images.is_empty() {
            return;
        }
        let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
        for image in &seq.images {
            cache.acquire(seq.id.0, image.content_key);
        }
    }

    /// Claim each row's reached images in the KV arena's embedding leaf: an
    /// image another request already allocated is claimed, a miss is
    /// allocated for this request alone until the executor writes it. A key
    /// the leaf indexes with other rows gets no hold, so the image takes the
    /// host path, which handles the conflict. So does an image the host cache
    /// already holds: pages for it would only encode it again.
    fn claim_device_images(&self, batch: &mut ReadyBatch) {
        if !self.device_images {
            return;
        }
        for seq in &mut batch.sequences {
            if seq.images.is_empty() {
                continue;
            }
            // Read the host cache before taking the KV lock, so the two locks
            // are never held at once.
            let in_host: Vec<bool> = match &self.vision_cache {
                Some(cache) => {
                    let cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
                    seq.images
                        .iter()
                        .map(|image| cache.holds(image.content_key, image.num_tokens))
                        .collect()
                }
                None => vec![false; seq.images.len()],
            };
            let id = seq.id;
            seq.device_images = seq
                .images
                .iter()
                .zip(in_host)
                .map(|(image, in_host)| {
                    // Rows that came with the request (pulled or inline) are
                    // never encoded here, so only an encoder input takes
                    // pages it would leave unwritten.
                    self.unified
                        .kv
                        .image_claim(id, image.content_key, image.num_tokens)
                        .or_else(|| {
                            (image.source.needs_encoder() && !in_host).then(|| {
                                self.unified
                                    .kv
                                    .image_alloc(id, image.content_key, image.num_tokens)
                            })?
                        })
                })
                .collect();
        }
    }

    /// Called only after a prefill forward commits. A key stays retained until
    /// its last occurrence, including repeated images later in the prompt.
    /// The device holds release runs even without the host cache.
    fn release_completed_vision_refs(&self, id: RequestId, processed: usize) {
        if self.vision_cache.is_none() && !self.device_images {
            return;
        }
        let remaining = self
            .requests
            .get(id)
            .map(|req| {
                req.images
                    .iter()
                    .filter(|image| {
                        !image
                            .active_rows(processed, req.prompt_tokens.len())
                            .is_empty()
                    })
                    .map(|image| image.content_key)
                    .collect::<std::collections::HashSet<_>>()
            })
            .unwrap_or_default();
        if let Some(cache) = &self.vision_cache {
            cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .retain_request_keys(id.0, &remaining);
        }
        if self.device_images {
            let keep: SmallVec<[i64; 4]> = remaining.iter().copied().collect();
            self.unified.kv.image_retain(id, &keep);
        }
    }

    /// Per-request vision checks for one prefill chunk's just-built sequence,
    /// run at admission where a failure can still be a clean per-request
    /// rejection instead of an executor-side process abort.
    ///
    /// Four conditions fail the request:
    /// - On an encoder-only engine, an image whose source still needs the
    ///   vision tower ([`StreamError::MediaUnpulled`]). Ingest refuses those
    ///   at call open, so this is a backstop that the tower never runs.
    /// - An image sourced from [`EmbeddingSource::Pull`], which the executor
    ///   cannot resolve (the disaggregated pull path is declared but not
    ///   implemented). Unreachable from the wire — media ingest never produces
    ///   it — so this guards in-process submitters; the executor-side
    ///   alternative is `fill_batch_vision`'s panic on the runtime thread
    ///   ([`StreamError::EmbeddingPullUnsupported`]).
    /// - A resident vision-cache entry under one of this chunk's content keys
    ///   whose row count disagrees with the image's placeholder run
    ///   ([`StreamError::MediaContentKeyMismatch`]). Media ingest verifies
    ///   wire keys against the item's own bytes, so this is defense-in-depth
    ///   for an in-process submit that bypasses ingest or an xxh3 collision.
    ///   `fill_batch_vision` also tolerates the same mismatch (re-encoding
    ///   instead of trusting the hit) for entries inserted by a batch still
    ///   in flight when this check ran.
    /// - The chunk's own active image rows
    ///   exceed the executor's persistent inject capacity, so no batch
    ///   containing it could ever run
    ///   ([`StreamError::VisionRowsExceedCapacity`]).
    fn vision_admission_error(&self, seq: &SequenceInfo) -> Option<StreamError> {
        if seq.images.is_empty() {
            return None;
        }
        if self.config.encoder_pulls_required
            && let Some(img) = seq.images.iter().find(|img| img.source.needs_encoder())
        {
            engine_telemetry::metrics::record_vision_unavailable();
            return Some(StreamError::MediaUnpulled(format!(
                "media content_key {} reached prefill without pulled rows on an \
                 encoder-only engine",
                img.content_key,
            )));
        }
        for img in &seq.images {
            if let engine_core::EmbeddingSource::Pull(handle) = &img.source {
                return Some(StreamError::EmbeddingPullUnsupported(format!(
                    "media content_key {}: EmbeddingSource::Pull is not \
                     implemented; this engine can only serve Inputs (in-engine \
                     encode) and HostBytes (precomputed rows)",
                    handle.content_key,
                )));
            }
        }
        if let Some(cache) = &self.vision_cache {
            let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
            for img in &seq.images {
                if let Some(hit) = cache.lookup(img.content_key)
                    && hit.rows != img.num_tokens
                {
                    return Some(StreamError::MediaContentKeyMismatch(format!(
                        "content_key {} is cached with {} embedding rows but \
                         this request's placeholder run expects {}; a content \
                         key must be unique to one image's bytes",
                        img.content_key, hit.rows, img.num_tokens,
                    )));
                }
            }
        }
        let capacity = self.config.max_image_embedding_rows;
        if capacity > 0 {
            let rows = Self::seq_vision_rows(seq);
            if rows > capacity {
                return Some(StreamError::VisionRowsExceedCapacity(format!(
                    "one prefill chunk carries {rows} image embedding rows but \
                     the engine's inject capacity (max_image_embedding_rows) \
                     is {capacity}",
                )));
            }
        }
        None
    }

    /// Shortens a boundary-replaying prefill chunk whose rows overflow the
    /// inject capacity only because of the replayed position's image row. The
    /// chunk budget sizes active tokens, so a chunk of nothing but image rows
    /// at exactly the capacity would otherwise fail rather than continue.
    fn trim_replay_to_vision_capacity(&mut self, id: RequestId, seq: SequenceInfo) -> SequenceInfo {
        let capacity = self.config.max_image_embedding_rows;
        let rows = Self::seq_vision_rows(&seq);
        if !seq.replays_boundary || capacity == 0 || rows <= capacity {
            return seq;
        }
        let excess = rows - capacity;
        let Some(token_count) = seq
            .active_tokens
            .len()
            .checked_sub(excess)
            .filter(|&n| n > 0)
        else {
            return seq;
        };
        let lookback = self.decoder.lookback;
        self.requests
            .get_mut(id)
            .map(|req| make_sequence_info(req, token_count, true, true, lookback))
            .expect("just-activated request not found")
    }

    /// Image-embedding rows this sequence contributes to a batch's
    /// [`VisionBatchInputs::rows`](engine_core::ready_batch::VisionBatchInputs::rows),
    /// matching [`ReadyBatch::build_vision`].
    fn seq_vision_rows(seq: &SequenceInfo) -> usize {
        let window = seq.vision_window();
        seq.images
            .iter()
            .map(|img| img.active_rows(window.start, window.end).len())
            .sum()
    }

    /// Releases scheduler-owned refs on termination, preemption, or a failed
    /// launch. Any dispatched batch independently retains its lease.
    fn release_vision_refs(&self, id: RequestId) {
        if let Some(cache) = &self.vision_cache {
            cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .release_request(id.0);
        }
    }

    /// One dispatched decode step for `id`, which fed `fed` tokens, has been
    /// retired (advance) or withdrawn before it built: take them off its
    /// in-flight count. Saturating, so a spec/never-counted row is a safe
    /// no-op.
    fn decrement_inflight_decode(&mut self, id: RequestId, fed: u32) {
        if let Some(s) = self.requests.state_mut(id) {
            s.inflight_decodes = s.inflight_decodes.saturating_sub(fed);
        }
    }

    /// The request gave back its KV (preempt or release): drop its in-flight
    /// decode count outright. Any still-launched overrun step for it is
    /// discarded at retire, never advance-decremented, so a resumed row
    /// starts from its committed length.
    fn clear_inflight_decode(&mut self, id: RequestId) {
        if let Some(s) = self.requests.state_mut(id) {
            s.inflight_decodes = 0;
        }
    }

    /// Shared handle to the request manager, for the submitter side.
    #[must_use]
    pub fn request_manager(&self) -> Arc<RequestManager> {
        Arc::clone(&self.request_mgr)
    }

    /// Every request this scheduler has drained, with its phase.
    #[must_use]
    pub fn requests(&self) -> &Requests {
        &self.requests
    }

    /// Thread-safe (delegates to `RequestManager`).
    pub fn enqueue(&self, request: Request) {
        self.request_mgr.enqueue(request);
    }

    /// Requests admitted to the scheduler but not yet activated into a
    /// running batch: the prefill (CE) queue, plus imports waiting on their KV,
    /// which hold pages and a decode seat before they run. Intended to be
    /// sampled once per scheduler iteration for the
    /// `max.scheduler.num_requests_queued` metric.
    #[must_use]
    pub fn num_requests_queued(&self) -> usize {
        self.requests.prefill_queue_len() + self.requests.import_count()
    }

    /// Records the queue gauges: `max.scheduler.num_requests_queued`,
    /// `max.scheduler.num_requests_running` (requests activated into the
    /// running set, prefilling or decoding) and, when a grammar vocabulary is
    /// loaded, the grammar cache's host memory. The driver samples them once
    /// per loop iteration.
    pub fn record_queue_gauges(&self) {
        engine_telemetry::metrics::record_num_requests_queued(self.num_requests_queued() as u64);
        engine_telemetry::metrics::record_num_requests_running(
            self.requests.running_request_count() as u64,
        );
        if let Some(cache) = &self.grammar_cache {
            engine_telemetry::metrics::record_grammar_cache_memory(cache.memory());
        }
    }

    /// Fail any active decoder past [`SchedulerConfig::decode_stall_timeout_secs`].
    ///
    /// Runs at the top of every [`Self::construct_batch`], which a driver
    /// parked on [`Self::next_watchdog_deadline`] calls when it wakes.
    fn sweep_stalled_decoders(&mut self) {
        if !self.decode_stall.is_enabled() {
            return;
        }
        let timeout_secs = self.config.decode_stall_timeout_secs;
        for id in self
            .decode_stall
            .observe(self.requests.active_decode_progress(), self.clock.now())
        {
            tracing::error!(
                target: "engine::decode_stall",
                request_id = id.0,
                timeout_secs,
                "active decoder produced no token within the stall bound; abandoning it"
            );
            self.fail_request(
                id,
                StreamError::DecodeStalled(format!("no token produced in {timeout_secs}s")),
            );
        }
    }

    /// Drop a request's spec state, as a preemption resume does: its next
    /// step holds no drafts, so it rides as a placeholder row.
    fn clear_spec_state(&mut self, id: RequestId) {
        if let Some(s) = self.requests.state_mut(id) {
            s.spec = None;
        }
    }

    /// [`Self::clear_spec_state`] for the metric tests in `tests/`, which
    /// need a process of their own.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn clear_spec_state_for_test(&mut self, id: RequestId) {
        self.clear_spec_state(id);
    }

    /// True iff this batch verifies drafts: a decode-only batch, or under
    /// mixed verify a mixed one. It reserves k+1 KV and gets a draft carrier; every other batch on
    /// a spec boot runs a K = 0 context step.
    ///
    /// A decode-only batch is eligible even if some rows lack a stored
    /// `SpecState`: stateless rows get placeholder drafts (see
    /// `draft_tokens_to_verify_for`), so one row without drafts does not turn
    /// the whole batch into a context step.
    ///
    /// A grammar row's window masks come from walking its live matcher along
    /// the drafts and rolling it back. (Admission refuses grammar rows on a
    /// MEF without `bitmask_acceptance`.)
    fn spec_decode_eligible(&self, batch: &ReadyBatch) -> bool {
        self.spec_eligibility(batch) == SPEC_ELIGIBLE
    }

    /// Under overlap, whether the chain feeds `batch`'s re-dispatched rows
    /// the token and cache length their in-flight step produces, on device.
    /// With spec off, any decode or mixed batch, images included: the
    /// overlap feed places each row's token at its token offset, so a prompt
    /// chunk ahead of a row shifts it without misplacing it. On a spec
    /// engine, a decode-only batch, or a mixed one where the engine
    /// schedules mixed verify steps. A prefilling row is never fed.
    fn feeds_rows_on_device(&self, batch: &ReadyBatch) -> bool {
        if self.config.speculation.enabled {
            batch.is_decode() || (self.spec_caps.mixed_verify && batch.is_mixed())
        } else {
            !batch.is_prefill()
        }
    }

    /// Whether `batch`, under overlap, carries a row of an unretired step
    /// that the chain does not feed ([`Self::feeds_rows_on_device`]): that
    /// row's tokens exist only on the device. A requeued prompt row is not
    /// one: it needs nothing its step in flight samples, only the KV that
    /// step writes ahead of it on the stream. No construct builds such a
    /// batch: the prefill stage holds a prompt an unretired step carries,
    /// and a spec engine without mixed verify mixes nothing under overlap
    /// (the boot refuses in-flight batching there). A debug build asserts that;
    /// release withdraws such a construct rather than launch it.
    fn unfed_batch_carries_an_in_flight_row(&self, batch: &ReadyBatch) -> bool {
        self.overlap_active
            && !self.feeds_rows_on_device(batch)
            && (batch.sequences.iter())
                .any(|s| self.unified_row_in_flight(s.id) && self.requeued(s.id).is_none())
    }

    /// What `batch` feeds the next construct while it is in flight: the rows
    /// that construct may re-dispatch, and whether the step may end a row.
    ///
    /// A prefill the executor launches asynchronously leaves its sampled
    /// tokens on device too, so the rows whose prompt it finishes may join the
    /// next decode; see [`Self::joining_prefill_view`].
    fn device_feed(&self, batch: &ReadyBatch) -> unified::StepFeed {
        // A prompt step's finished rows may join the next step; a spec verify
        // step re-dispatches its one-token rows.
        let joins_prompts = self.prefill_feeds_next_decode(batch);
        let mut feed = unified::StepFeed {
            chains: HashSet::new(),
            ends_rows: matches!(batch.spec_plan, SpecStepPlan::Verify { .. })
                || (batch.is_mixed() && joins_prompts),
            redispatches: cfg!(debug_assertions)
                && (batch.sequences.iter()).any(|seq| self.unified_row_in_flight(seq.id)),
        };
        feed.chains.extend(
            batch
                .sequences
                .iter()
                .filter(|seq| {
                    !seq.is_prefilling || (joins_prompts && self.continuing(seq.id).is_none())
                })
                .map(|seq| seq.id),
        );
        feed
    }

    /// Whether `batch` runs on a plain async chain that samples its prompt
    /// rows on device (the prefill chain for a pure prefill, the decode chain
    /// for a mixed batch, images included either way), so the next decode's
    /// realize feed can read their tokens by request id. On a spec engine
    /// under overlap, a context step, whose token and drafts the next verify
    /// step's feed reads, and a mixed verify step on the chain: its prompt
    /// rows report no accepted draft, so the rows whose prompt it finishes
    /// join the next verify step at the prompt's end.
    fn prefill_feeds_next_decode(&self, batch: &ReadyBatch) -> bool {
        if self.config.speculation.enabled {
            return self.overlap_active
                && match batch.spec_plan {
                    SpecStepPlan::Context => batch.is_prefill() || batch.is_mixed(),
                    SpecStepPlan::Verify { .. } => batch.is_mixed() && self.spec_caps.mixed_verify,
                    SpecStepPlan::Plain => false,
                };
        }
        batch.has_prefill()
    }

    /// The decode view of `id` when its prompt-finishing prefill is the step
    /// in flight and the next decode may seat it: the feed writes the prefill's sampled
    /// token into the row, which starts at the prompt's end. On a spec engine
    /// the decode's feed also writes the drafts the prompt's step proposed
    /// and advances the row's cache length to the prompt's end. Only under
    /// overlap does a prompt-finishing step stay in flight.
    ///
    /// Rows whose first commit can rewrite what the decode was fed stay out
    /// and join a step later: a grammar row whose masks cannot wait for that
    /// commit ([`Self::grammar_row_chains`]). An engram lookback is not
    /// among them: the window behind the prompt's end is prompt tokens, and
    /// the executor reads it from the host for a row the step in flight
    /// prefilled. Under gated masks a
    /// grammar row joins: its decode masks are published from the matcher
    /// the prefill's token advanced, and a token the matcher vetoes ends the
    /// request, which drops the decode. So do rows whose decode
    /// inputs the plain chain does not carry (a diffusion job). An imported
    /// KV handle is not among them: a request prefills only once its import
    /// landed or fell back, and landed pages are ordinary KV. M-RoPE positions are not among them: a row's positions follow
    /// from the prompt and its cache length, both host-known. Images are not among them: they live in
    /// KV once the prefill runs, and a decode row carries none. A row the
    /// prefill's token ends (`max_new_tokens` or `max_seq_len` reached) never
    /// joins: its decode would be dropped at commit.
    fn joining_prefill_view(&self, id: RequestId) -> Option<engine_core::RequestView> {
        if !self.in_flight_prompt(id)
            || self.continuing(id).is_some()
            || !self.grammar_row_chains(id)
        {
            return None;
        }
        let max_seq_len = self.config.max_seq_len;
        self.requests.get(id).and_then(|req| {
            (!req.cancelled
                && req.generated_tokens.len() + 1 < req.max_new_tokens
                && req.prompt_tokens.len() + req.generated_tokens.len() + 1 < max_seq_len
                && req.diffusion.is_none())
            .then(|| engine_core::RequestView {
                id,
                prompt_token_count: req.prompt_tokens.len(),
                remaining_prefill_tokens: 0,
                cached_token_count: req.prefill_target_len(),
                decode_token_count: 1,
                max_new_tokens: req.max_new_tokens,
                generated_token_count: req.generated_tokens.len(),
                incremental_output: req.incremental_output,
                recompute: req.recompute,
                has_started_prefill: true,
                cancelled: false,
                prefix_keys: None,
                resident_prefix_pages: 0,
            })
        })
    }

    /// The prefill view of `id` when its chunk in flight leaves prompt tokens
    /// and the next step may carry its next chunk. The view starts where the
    /// chunk in flight ends: that chunk samples nothing the prompt keeps, and
    /// the next one needs only the KV it writes, which the next forward reads
    /// behind it on the same stream.
    ///
    /// A prompt chunk's lookback and replay-window bounds read only host
    /// state: the prompt tokens before it and the bounds its first claim set.
    /// Its images keep their vision refs and arena holds: the chunk in
    /// flight's commit releases only the images that end before it ends
    /// (`release_completed_vision_refs`), and the next chunk's construct
    /// acquires its own.
    /// A grammar row's matcher advances only at the commit of the chunk that
    /// ends its prompt, so a chunk in flight leaves it as it is.
    ///
    /// Rows whose next chunk reads what the commit writes stay out and continue
    /// a step later: a recompute resume and a diffusion job. An engine that
    /// diffuses blocks never runs overlap. A chunk on an engine that replays
    /// the boundary token carries it from the prompt (`prefill_replay_token`),
    /// which the chunk in flight does not change.
    fn requeue_prefill_view(&self, id: RequestId) -> Option<engine_core::RequestView> {
        let chunk = self.continuing(id)?;
        // A preemption drops the row's step in flight along with its seat;
        // only a request that ended or was cancelled keeps the step past it.
        debug_assert!(
            self.unified_seated(id) || self.requests.get(id).is_none_or(|r| r.cancelled),
            "request {} has a chunk in flight but no seat",
            id.0
        );
        if !self.overlap_active || self.requeued(id).is_some() {
            return None;
        }
        self.requests.get(id).and_then(|req| {
            let progress = req.processed_prompt_tokens + chunk;
            let left = req.prefill_target_len().saturating_sub(progress);
            (left > 0 && !req.cancelled && !req.recompute && req.diffusion.is_none()).then(|| {
                engine_core::RequestView {
                    id,
                    prompt_token_count: req.prompt_tokens.len(),
                    remaining_prefill_tokens: left,
                    cached_token_count: progress,
                    decode_token_count: 0,
                    max_new_tokens: req.max_new_tokens,
                    generated_token_count: req.generated_tokens.len(),
                    incremental_output: req.incremental_output,
                    recompute: false,
                    has_started_prefill: true,
                    cancelled: false,
                    prefix_keys: req.prefix_keys.clone(),
                    resident_prefix_pages: 0,
                }
            })
        })
    }

    /// The prompt tokens of `id` a chunk built now starts past without their
    /// commit: the chunk in flight of a requeued prompt, else none.
    fn prefill_offset(&self, id: RequestId) -> usize {
        self.requeued(id)
            .or_else(|| self.requeue_candidate(id))
            .unwrap_or(0)
    }

    /// The chunk in flight of `id` if this construct may requeue its prompt
    /// ([`InFlight::requeue_candidate`]).
    fn requeue_candidate(&self, id: RequestId) -> Option<usize> {
        let f = self.in_flight.get(&id)?;
        if f.requeue_candidate {
            f.continuing
        } else {
            None
        }
    }

    fn in_flight_prompt(&self, id: RequestId) -> bool {
        self.in_flight.get(&id).is_some_and(|f| f.prompt)
    }

    /// [`InFlight::continuing`] of `id`.
    fn continuing(&self, id: RequestId) -> Option<usize> {
        self.in_flight.get(&id)?.continuing
    }

    /// [`InFlight::requeued`] of `id`.
    fn requeued(&self, id: RequestId) -> Option<usize> {
        self.in_flight.get(&id)?.requeued
    }

    /// Undoes what this construct did to dispatch row `id` (a decode row if
    /// `decodes`), from its in-flight record. A requeued prompt's chunk in
    /// flight is again its latest, and the row stays running and in flight,
    /// owned by that step. A decode row gets its sampling offset and its
    /// in-flight token count back. A joining decode row's record belongs to
    /// the prefill in flight, which keeps it; so does one the step in flight
    /// chains where `chained_stay` (a single dropped row: the row is still in
    /// flight from that step). Any other row leaves flight. Returns whether
    /// it was a prompt that leaves flight.
    fn undo_dispatch(&mut self, id: RequestId, decodes: bool, chained_stay: bool) -> bool {
        let stays = chained_stay && self.overlap_active && self.chains(id);
        let Some(f) = self.in_flight.get_mut(&id) else {
            return false;
        };
        if decodes {
            let (seed, fed, joins) = (f.seed, std::mem::take(&mut f.fed), f.prompt);
            if let Some(req) = self.requests.get_mut(id) {
                req.sampling_seed_offset = seed;
            }
            self.decrement_inflight_decode(id, fed);
            if !(joins || stays) {
                self.in_flight.remove(&id);
            }
            return false;
        }
        if let Some(chunk) = f.requeued.take() {
            f.continuing = Some(chunk);
            return false;
        }
        if stays {
            *f = InFlight::default();
            return false;
        }
        self.in_flight.remove(&id).is_some_and(|f| f.prompt)
    }

    /// Whether the verify step in flight is certain to end `view`. The step
    /// commits at least one token per row, so it ends a row with at most one
    /// token of budget left. A row with more left may run on, so it is not held: a
    /// hold would delay it a step whenever the step in flight left it running.
    fn in_flight_step_ends(&self, view: &engine_core::RequestView) -> bool {
        self.commit_ends(
            view.prompt_token_count,
            view.generated_token_count,
            view.max_new_tokens,
            1,
        ) && self.unified_row_in_flight(view.id)
    }

    /// Why `batch` is (or is not) eligible for speculative decode, as a static
    /// metric label. Sole source of truth for [`Self::spec_decode_eligible`],
    /// so a reported reason can never drift from the decision itself.
    ///
    /// The first failing condition wins, so a batch blocked several ways is
    /// attributed to the outermost one.
    fn spec_eligibility(&self, batch: &ReadyBatch) -> &'static str {
        if !self.config.speculation.enabled {
            return "spec_disabled";
        }
        #[cfg(test)]
        if self.spec_off_for_test {
            return "test_spec_off";
        }
        // Every part of the spec path is sized for one token per row: the
        // `k + 1` reserve and the `k + 1` bitmasks.
        // Nothing widens a decode row on a spec boot today (a block-diffusion
        // engine has no spec), so this only keeps such a row from reaching a
        // verify step.
        if batch.has_widened_decode_row() {
            return "wide_decode";
        }
        if !batch.is_decode()
            && let Some(blocker) = self.mixed_verify_blocker(batch)
        {
            return blocker;
        }
        if batch.sequences.is_empty() {
            return "empty_batch";
        }
        SPEC_ELIGIBLE
    }

    /// Why a batch with prompt rows cannot verify, or `None` when it may: only
    /// a mixed batch under mixed verify, with no grammar row unless the entry
    /// masks a prompt row's first sampled position
    /// ([`Self::compute_spec_bitmasks`]), and no image row under per-row
    /// verify. Off per-row, every row merges the same drafts, so staging
    /// moves an image's scatter indices into the merged window; a per-row
    /// graph picks each row's draft count on the device.
    fn mixed_verify_blocker(&self, batch: &ReadyBatch) -> Option<&'static str> {
        if !self.spec_caps.mixed_verify || batch.is_prefill() {
            return Some("not_decode");
        }
        if self.per_row_verify()
            && (batch.vision.is_some() || batch.sequences.iter().any(|s| !s.images.is_empty()))
        {
            return Some("mixed_vision");
        }
        if !self.spec_caps.mixed_verify_grammar
            && batch
                .sequences
                .iter()
                .any(|s| self.request_has_grammar(s.id))
        {
            return Some("mixed_grammar");
        }
        None
    }

    fn plan_spec_step(&self, batch: &ReadyBatch) -> SpecStepPlan {
        if !self.config.speculation.enabled || batch.sequences.is_empty() {
            return SpecStepPlan::Plain;
        }
        assert!(
            self.context_rows_supported(batch),
            "admission let in a row the fused spec graph cannot serve"
        );
        if self.spec_decode_eligible(batch) {
            // A width of 0 has no verify slot to spend, and the executor's
            // gate refuses a width-0 verify plan, so the step is a context step.
            let k = self.verify_width(batch);
            if k == 0 {
                SpecStepPlan::Context
            } else {
                SpecStepPlan::Verify { k }
            }
        } else {
            SpecStepPlan::Context
        }
    }

    /// Drafts a verify step on `batch` carries: the mixed width for prompt rows
    /// unless it follows the schedule, else the choice, the spendable schedule, K.
    fn verify_width(&self, batch: &ReadyBatch) -> usize {
        let speculation = &self.config.speculation;
        if !batch.is_decode() && !speculation.mixed_follows_schedule {
            return speculation.mixed_width;
        }
        let width = self
            .config
            .decode_verify_widths
            .as_ref()
            .map_or(speculation.k, |schedule| {
                schedule.width_for(self.replica_rows_of(batch).into_iter().max().unwrap_or(0))
            });
        if batch.is_decode() {
            if let Some(width) = self.next_verify_width {
                return width;
            }
            self.spendable_scheduled_width(batch, width, || {
                Cow::Owned(self.captured_union_widths())
            })
        } else {
            width.min(speculation.mixed_width)
        }
    }

    /// The widths the capture plan recorded above the floor: the ladder's
    /// rungs plus the schedule's widths on a ladder boot, the schedule's
    /// widths alone without one, ascending and distinct: the union the
    /// fallback and the ladderless arm snap their scheduled width
    /// through.
    fn captured_union_widths(&self) -> Vec<usize> {
        let mut widths = self
            .config
            .adaptive_verify_widths
            .clone()
            .unwrap_or_default();
        if let Some(schedule) = &self.config.decode_verify_widths {
            widths.extend(schedule.widths());
        }
        widths.sort_unstable();
        widths.dedup();
        widths
    }

    /// The scheduled width snapped to a width the capture plan recorded, since any other runs
    /// eager, or 0 when no row can spend; a non-per-row boot keeps its width.
    fn spendable_scheduled_width<'a>(
        &self,
        batch: &ReadyBatch,
        width: usize,
        captured: impl FnOnce() -> Cow<'a, [usize]>,
    ) -> usize {
        if !self.per_row_verify() {
            return width;
        }
        let stored_prefix_lens = self.prefix_lens_by_replica(batch);
        let k = self.config.speculation.k;
        // Only a batch with nothing covered spends nothing; a row whose
        // drafts an in-flight prefill writes is covered (fed on device).
        let any_covered = stored_prefix_lens.iter().flatten().any(|&len| len >= k)
            || batch.sequences.iter().any(|seq| self.drafts_pending(seq));
        // Below the floor only K was captured, so the question is whether
        // anything can spend; sentinel rows spend nothing.
        if self.floor_width(batch).is_some() {
            return if any_covered { k } else { 0 };
        }
        if !any_covered {
            return 0;
        }
        // Without a cached choice, the schedule can use widths outside the ladder.
        captured()
            .iter()
            .rev()
            .copied()
            .find(|&recorded| recorded <= width)
            .unwrap_or_else(|| {
                if self.config.adaptive_verify_widths.is_some() {
                    0
                } else {
                    width.min(k)
                }
            })
    }

    /// The replica a row's step runs on: replica 0 without data parallelism,
    /// else the lifetime map, which the counts read as authoritative.
    fn replica_of(&self, seq: &SequenceInfo) -> Option<usize> {
        if self.config.data_parallel_degree <= 1 {
            Some(0)
        } else {
            self.dp_replicas.get(&seq.id).copied()
        }
    }

    /// Each replica's rows' stored draft-prefix lengths, the read the width
    /// choice takes. A row the replica map does not name is counted nowhere.
    fn prefix_lens_by_replica(&self, batch: &ReadyBatch) -> SmallVec<[SmallVec<[usize; 32]>; 4]> {
        let mut lens = SmallVec::<[SmallVec<[usize; 32]>; 4]>::new();
        lens.resize(self.config.data_parallel_degree, SmallVec::new());
        for seq in &batch.sequences {
            if let Some(replica) = self.replica_of(seq) {
                lens[replica].push(self.stored_prefix_len(seq));
            }
        }
        lens
    }

    /// Re-filters the cached choice over the batch's current rows: the
    /// spendable width a removal lowers, then the adaptive floor it can
    /// raise. Never a second choice, so no probe is consumed.
    /// `true` when the width moved.
    fn refilter_chosen_width(&mut self, batch: &ReadyBatch) -> bool {
        let Some(chosen) = self.next_verify_width else {
            return false;
        };
        // The re-filter conforms the cached width to the ladder's rungs;
        // below the floor the spendable width is K or 0, so that branch goes first.
        let rungs = self.config.adaptive_verify_widths.as_deref().unwrap_or(&[]);
        let width = match self.floor_width(batch) {
            Some(widest) => self.spendable_scheduled_width(batch, widest, || Cow::Borrowed(rungs)),
            None => self.spendable_scheduled_width(batch, chosen, || Cow::Borrowed(rungs)),
        };
        if width == chosen {
            return false;
        }
        self.next_verify_width = Some(width);
        // The value is the width the step runs, so the histogram and the
        // switch count read it; the choice's timing is unchanged.
        if let Some(pending) = &mut self.pending_width_metrics {
            pending.width = width;
        }
        true
    }

    /// The width the adaptive floor takes when the widest replica sits below
    /// it: the widest candidate.
    fn floor_width(&self, batch: &ReadyBatch) -> Option<usize> {
        let widths = self.config.adaptive_verify_widths.as_ref()?;
        let widest_rows = self.replica_rows_of(batch).into_iter().max().unwrap_or(0);
        if widest_rows >= self.config.adaptive_verify_min_batch_size {
            return None;
        }
        Some(*widths.last().expect("the adaptive widths end at K"))
    }

    /// Rows each DP replica holds in `batch`, read from the lifetime
    /// replica map so it holds before
    /// [`Self::order_data_parallel_rows`] stamps the splits.
    fn replica_rows_of(&self, batch: &ReadyBatch) -> SmallVec<[usize; 4]> {
        let degree = self.config.data_parallel_degree;
        let mut rows = SmallVec::new();
        rows.resize(degree, 0);
        if degree <= 1 {
            rows[0] = batch.sequences.len();
            return rows;
        }
        for seq in &batch.sequences {
            if let Some(&replica) = self.dp_replicas.get(&seq.id) {
                rows[replica] += 1;
            }
        }
        rows
    }

    /// The width choice's inputs for `batch`: rows per replica, and on a
    /// per-row export the stored scores the step is about to verify with.
    /// Under overlap the choice runs before the preceding step retires, so
    /// those are the previous generation's scores, while the graph allocates
    /// with the preceding step's output scores: structural, an approximation
    /// the graph's allocation does not share.
    /// The counts are the group lengths, so a row the replica map skips
    /// is counted and scored nowhere.
    fn width_inputs(&self, batch: &ReadyBatch) -> WidthStepInputs {
        let k = self.config.speculation.k;
        if !self.per_row_verify() {
            return WidthStepInputs {
                every_row_scored: true,
                lost_readback: false,
                replica_rows: self.replica_rows_of(batch),
                draft_scores: None,
                draft_score_coeffs: None,
                prior_beta: None,
                stored_prefix_lens: None,
            };
        }
        let stored_prefix_lens = self.prefix_lens_by_replica(batch);
        let replica_rows = stored_prefix_lens
            .iter()
            .map(SmallVec::len)
            .collect::<SmallVec<[usize; 4]>>();
        let mut grouped = SmallVec::<[SmallVec<[SmallVec<[f32; 4]>; 32]>; 4]>::new();
        grouped.resize(self.config.data_parallel_degree, SmallVec::new());
        let mut every_row_scored = true;
        let mut lost_readback = false;
        for seq in &batch.sequences {
            if let Some(replica) = self.replica_of(seq) {
                let scores = self.stored_scores_for(seq, k);
                // A row whose drafts are still in flight has no scores
                // either; keep the widest, as for a lost readback.
                let lost = self.lost_draft_scores(seq, k) && scores.is_none();
                every_row_scored &= !self.drafts_pending(seq) && !lost;
                lost_readback |= lost;
                grouped[replica].push(scores.unwrap_or_else(|| unscored_row(k)));
            }
        }
        WidthStepInputs {
            every_row_scored,
            lost_readback,
            replica_rows,
            draft_scores: Some(grouped),
            draft_score_coeffs: self
                .spec_calibrator
                .as_ref()
                .map(crate::spec_calibrator::SpecCalibrator::coeffs),
            prior_beta: self
                .spec_calibrator
                .as_ref()
                .map(crate::spec_calibrator::SpecCalibrator::prior_beta),
            stored_prefix_lens: Some(stored_prefix_lens),
        }
    }

    /// The drafts `drafts_for_row` will bind for `seq`, read from the same
    /// state at the same point: fewer than K means the row takes the sentinel.
    fn stored_prefix_len(&self, seq: &SequenceInfo) -> usize {
        self.requests
            .state(seq.id)
            .and_then(|s| s.spec.as_ref())
            .map_or(0, |state| state.draft_tokens_to_verify.len())
    }

    /// Whether `seq`'s drafts are still unwritten: a decode row joining
    /// its prefill in flight, which that step's output feeds on device.
    fn drafts_pending(&self, seq: &SequenceInfo) -> bool {
        !seq.is_prefilling
            && self.in_flight_prompt(seq.id)
            && self
                .requests
                .state(seq.id)
                .and_then(|s| s.spec.as_ref())
                .is_none()
    }

    fn context_rows_supported(&self, batch: &ReadyBatch) -> bool {
        let caps = self.spec_caps;
        (caps.sampled_rows
            || batch
                .sequences
                .iter()
                .all(|seq| seq.sampling.temperature == 0.0))
            && (caps.grammar_rows
                || (!self.batch_has_enforcing_grammar(batch)
                    && batch.sequences.iter().all(|seq| seq.token_mask.is_none())))
            && (caps.vision_rows
                || batch.vision.is_none()
                    && batch.sequences.iter().all(|seq| seq.images.is_empty()))
    }

    fn spec_reserve_width(&self, plan: SpecStepPlan) -> usize {
        match plan {
            SpecStepPlan::Verify { k } => {
                // A per-row step may verify up to K drafts of a row, so its
                // span is the export's width, not the average the plan names.
                let step = if self.per_row_verify() {
                    self.config.speculation.k + 1
                } else {
                    k + 1
                };
                // An overlapped verify step writes its own span and the one its
                // re-dispatched rows still have in flight, up to K.
                let verify = if self.overlap_active {
                    self.config.speculation.k + 1 + step
                } else {
                    step
                };
                verify + self.spec_draft_reach
            }
            // A context step runs the same fused graph, drafter included.
            SpecStepPlan::Context => 1 + self.spec_draft_reach,
            SpecStepPlan::Plain => 1,
        }
    }

    /// A prompt row's reserve past its chunk: the drafter's reach, and under mixed verify room for
    /// `k` MAGIC drafts. Every prompt row pays it, since the plan is set after the grow.
    fn prompt_row_reach(&self) -> usize {
        if self.spec_caps.mixed_verify {
            let draft_loop = self.spec_draft_reach - self.spec_block_reach;
            // A per-row step binds K MAGIC drafts to every prompt row,
            // whatever the mixed width the plan names.
            self.spec_block_reach
                + self
                    .config
                    .speculation
                    .mixed_width
                    .max(draft_loop)
                    .max(self.per_row_draft_width())
        } else {
            self.spec_draft_reach
        }
    }

    /// True iff any sequence in the batch carries a grammar constraint whose
    /// gate is currently `Enforcing`. Whether the row then takes the masked
    /// single-token path or a `k+1`-position speculative window — which masks
    /// every position — is [`Self::spec_eligibility`]'s call, not this one's.
    fn batch_has_enforcing_grammar(&self, batch: &ReadyBatch) -> bool {
        batch.sequences.iter().any(|s| self.gate_is_enforcing(s.id))
    }

    /// True iff `id` carries a grammar at all, including before its constraint
    /// (built lazily at first decode) exists; the overlap drain gate must not
    /// depend on gate state, which can flip while the row is in flight.
    ///
    /// A re-dispatch would mask the next step from a matcher its in-flight
    /// step has not been fed to yet.
    fn request_has_grammar(&self, id: RequestId) -> bool {
        self.grammar_constraints.contains_key(&id)
            || self
                .requests
                .get(id)
                .is_some_and(|req| req.grammar.is_some())
    }

    /// Whether row `id` may ride a step launched before its step in flight
    /// commits: a plain row always, a grammar row once its constraint exists,
    /// since its masks wait for that commit.
    pub(super) fn grammar_row_chains(&self, id: RequestId) -> bool {
        self.grammar_constraints.contains_key(&id) || !self.request_has_grammar(id)
    }

    /// Evict cached KV pages ahead of the next tier load's landing pages. The
    /// overlap loop calls it after a launch, while the GPU runs the step before
    /// it, so an admission's landing takes free pages instead of evicting one
    /// block per page on the engine thread's critical path.
    pub fn reclaim_kv_ahead(&self) {
        self.unified.kv.reclaim_ahead(RECLAIM_AHEAD_BLOCKS);
    }

    /// Publishes the masks of the step launched last, if it waits for them,
    /// now that its predecessor has committed: the same masks a construct
    /// after that commit would compute, walked over the drafts the device fed
    /// the step. Returns whether its gate took them; `None` when no step
    /// waits.
    ///
    /// A request the walk fails is failed here; the step's row for it is
    /// discarded with the request.
    pub fn publish_grammar_masks(&mut self) -> Option<bool> {
        let pending = self.pending_masks.take()?;
        let masks = self.grammar_masks_for(&pending);
        let published = pending.masks.publish(masks);
        if !published {
            self.discard_unmasked_rows(&pending);
        }
        Some(published)
    }

    /// The masks of `pending`'s rows from their live matchers: the two passes
    /// of mask work, over the rows that still carry a grammar. Position-0
    /// masks, which also end a row whose grammar completed or failed (its row
    /// then allows nothing), then on a verify step the window walk seeded from
    /// them.
    fn grammar_masks_for(&mut self, pending: &PendingMasks) -> SpecBitmaskRows {
        let k = pending.k;
        let ids: Vec<RequestId> = (pending.rows.iter())
            .filter(|id| self.grammar_constraints.contains_key(*id))
            .copied()
            .collect();
        let row_of = |id: RequestId| pending.rows.iter().position(|&r| r == id);
        let mut walk = ReadyBatch {
            sequences: ids
                .iter()
                .map(|&id| SequenceInfo {
                    id,
                    is_prefilling: row_of(id).is_some_and(|row| pending.prefilling[row]),
                    ..SequenceInfo::default()
                })
                .collect(),
            ..ReadyBatch::default()
        };
        self.apply_grammar_masks(&mut walk, &ids);
        let mut masks: SpecBitmaskRows = vec![vec![None; k + 1]; pending.rows.len()];
        // A row that just ended keeps nothing of this step; fail it closed.
        for &id in &ids {
            if !walk.sequences.iter().any(|seq| seq.id == id)
                && let Some(row) = row_of(id)
            {
                masks[row] = vec![Some(Vec::new()); k + 1];
            }
        }
        if k == 0 {
            for seq in &walk.sequences {
                if let Some(row) = row_of(seq.id) {
                    masks[row] = vec![seq.token_mask.clone()];
                }
            }
            return masks;
        }
        // A fed row verifies the drafts its predecessor's commit just stored;
        // a row with none stored (its first decode step) verifies the ones it
        // carried, which the device was not fed over. A prompt row verifies
        // its placeholders, which are never walked.
        let drafts: SmallVec<[SmallVec<[i64; 4]>; 32]> = walk
            .sequences
            .iter()
            .map(|seq| {
                let carried = || row_of(seq.id).and_then(|row| pending.carried.get(row).cloned());
                if seq.is_prefilling {
                    return carried().unwrap_or_else(|| self.draft_tokens_to_verify_for(seq, k));
                }
                self.requests
                    .state(seq.id)
                    .and_then(|s| s.spec.as_ref())
                    .and_then(|state| state.draft_tokens_to_verify.get(..k))
                    .map(|drafts| drafts.iter().copied().collect())
                    .or_else(carried)
                    .unwrap_or_else(|| self.draft_tokens_to_verify_for(seq, k))
            })
            .collect();
        if walk.sequences.is_empty() || walk.set_spec_draft_tokens(drafts, k).is_err() {
            return masks;
        }
        let (rows, failures) = self.compute_spec_bitmasks(&walk);
        for (i, seq) in walk.sequences.iter().enumerate() {
            let Some(row) = row_of(seq.id) else { continue };
            if let Some(rows) = &rows {
                masks[row].clone_from(&rows[i]);
            }
        }
        for (id, msg) in failures {
            warn!(
                request_id = id.0,
                "grammar mask walk failed for a gated window; failing the row"
            );
            if let Some(row) = row_of(id) {
                masks[row] = vec![Some(Vec::new()); k + 1];
            }
            self.fail_request(id, StreamError::GrammarEnforcementFailed(msg));
        }
        masks
    }

    /// Lets the step launched last run without its masks, if it waits for
    /// them; its grammar rows' tokens are discarded at its commit. Call before
    /// anything that waits for the device, which would otherwise wait on that
    /// step's gate.
    pub fn abandon_grammar_masks(&mut self) {
        if let Some(pending) = self.pending_masks.take() {
            self.abandon_pending(&pending);
        }
    }

    fn abandon_pending(&mut self, pending: &PendingMasks) {
        pending.masks.abandon();
        self.discard_unmasked_rows(pending);
    }

    /// Marks `id`'s step in flight, if any, for `advance` to drop, and holds
    /// the row out until it does: the step was fed from tokens the commit just
    /// dropped.
    fn discard_unmasked_step_in_flight(&mut self, id: RequestId) {
        if let Some(forward) = self.unified_last_flight_of(id) {
            self.unmasked_discard.insert(id, forward);
        }
    }

    fn discard_unmasked_rows(&mut self, pending: &PendingMasks) {
        let rows = (pending.rows.iter()).zip(pending.prefilling.iter().zip(&pending.ends_prompt));
        for (&id, (&prefilling, &ends_prompt)) in rows {
            if (!prefilling || ends_prompt) && self.grammar_constraints.contains_key(&id) {
                self.unmasked_discard.insert(id, pending.batch_id);
            }
        }
    }

    /// Whether row `seq` of a step samples a token its grammar constrains: a
    /// decode row, or a prompt row whose chunk ends its prompt. Read before
    /// the step's commit advances the prompt.
    fn samples_under_grammar(&self, seq: &SequenceInfo) -> bool {
        self.grammar_constraints.contains_key(&seq.id)
            && (!seq.is_prefilling
                || (self.requests).get(seq.id).is_some_and(|req| {
                    req.processed_prompt_tokens + seq.active_tokens.len()
                        >= req.prefill_target_len()
                }))
    }

    fn gate_is_enforcing(&self, id: RequestId) -> bool {
        self.grammar_constraints
            .get(&id)
            .is_some_and(|c| c.state == GateState::Enforcing)
    }

    /// `Suspended` is the reasoning / free phase, with no mask applied.
    fn gate_is_suspended(&self, id: RequestId) -> bool {
        self.grammar_constraints
            .get(&id)
            .is_some_and(|c| c.state == GateState::Suspended)
    }

    /// Drafts to verify for one decode row, and whether they are placeholders
    /// (no acceptance to measure): the leading `k` of its stored `SpecState`,
    /// else `k` MAGIC drafts, the sentinel the per-row graph reads as no
    /// proposal. Such a row verifies nothing and commits its one real token,
    /// re-seeding `SpecState` from the step's fresh MTP drafts and rejoining
    /// spec next step. The fused graph already computes all k+1 positions per
    /// row, so a placeholder row costs no extra compute. A prompt row carries
    /// the same `k` MAGIC drafts, so it also commits one token.
    fn drafts_for_row(&self, seq: &SequenceInfo, k: usize) -> (SmallVec<[i64; 4]>, bool) {
        if seq.is_prefilling {
            return (
                smallvec::smallvec![engine_core::MAGIC_DRAFT_TOKEN_ID; k],
                true,
            );
        }
        // A mixed step verifies the leading `k` of the K drafts flow-back
        // stored; a shorter state is stale and takes the sentinel below.
        if let Some(state) = self.requests.state(seq.id).and_then(|s| s.spec.as_ref())
            && let Some(drafts) = state.draft_tokens_to_verify.get(..k)
        {
            return (drafts.iter().copied().collect(), false);
        }
        (
            smallvec::smallvec![engine_core::MAGIC_DRAFT_TOKEN_ID; k],
            true,
        )
    }

    /// The drafts alone, for the mask walk that never marks.
    fn draft_tokens_to_verify_for(&self, seq: &SequenceInfo, k: usize) -> SmallVec<[i64; 4]> {
        self.drafts_for_row(seq, k).0
    }

    /// True when a per-row verify export is paired and in effect.
    fn per_row_verify(&self) -> bool {
        self.config.speculation.per_row_verify
    }

    /// The drafts a verify row binds: every proposal on a per-row step,
    /// the plan's width otherwise.
    fn per_row_draft_width(&self) -> usize {
        if self.per_row_verify() {
            self.config.speculation.k
        } else {
            0
        }
    }

    /// The scores a per-row verify row binds: its stored K when present,
    /// the lowest bound score for a row with none (a prefill row, a new
    /// row, stale state), so a row the drafter did not score ranks last.
    /// Under overlap the stored K is the previous generation's, read before
    /// the preceding step retires, while the graph allocates with that step's
    /// output scores: structural, an approximation the graph's allocation
    /// does not share.
    fn per_row_scores_for(&self, seq: &SequenceInfo, k: usize) -> SmallVec<[f32; 4]> {
        self.stored_scores_for(seq, k)
            .unwrap_or_else(|| unscored_row(k))
    }

    /// Whether `seq` holds K drafts the drafter proposed but no scores for
    /// them: a dropped score readback, not a new, stateless or corrected row.
    fn lost_draft_scores(&self, seq: &SequenceInfo, k: usize) -> bool {
        self.requests
            .state(seq.id)
            .and_then(|s| s.spec.as_ref())
            .is_some_and(|state| !state.drafts_replaced && state.draft_tokens_to_verify.len() >= k)
    }

    /// The scores a per-row verify row stored, `None` when it has none (a
    /// prefill row, a new row, stale state).
    fn stored_scores_for(&self, seq: &SequenceInfo, k: usize) -> Option<SmallVec<[f32; 4]>> {
        self.requests
            .state(seq.id)
            .and_then(|s| s.spec.as_ref())
            .and_then(|state| state.confidence_scores.as_ref())
            .filter(|scores| scores.len() == k)
            .map(|scores| scores.iter().copied().collect())
    }

    /// Bounds MLA decompression by each replica's page-aligned context under
    /// `max_batch_total_tokens`: a mixed step's decode rows count first, and the prompt rows take
    /// the room left. Decode rows wait only to make room for a widened row
    /// ([`Self::bound_mla_decode_window`]). Returns each replica's room before
    /// the prompt rows, which the claim round checks again.
    fn bound_mla_context(
        &self,
        state: &SchedulingState,
        decision: &mut SchedulingDecision,
    ) -> Option<SmallVec<[usize; 8]>> {
        let budget = self.config.max_batch_total_tokens?;
        self.bound_mla_decode_window(state, budget, &mut decision.decode_requests);
        let page = self.unified.page_size;
        let mut room: SmallVec<[usize; 8]> = smallvec::smallvec![budget; self.unified.replicas];
        if decision.allow_mixed_batch {
            for id in &decision.decode_requests {
                let Some(view) = state.active_decode_requests.iter().find(|v| v.id == *id) else {
                    continue;
                };
                let (context, _) = self.decode_row_reach(view);
                let left = &mut room[self.unified_replica_of(*id) as usize];
                *left = left.saturating_sub(context.div_ceil(page) * page);
            }
        }
        bound_mla_prefill_entries(
            state,
            decision,
            &mut room.clone(),
            |id| self.unified_replica_of(id) as usize,
            page,
        );
        Some(room)
    }

    /// The context decode row `view` reaches this step, and whether it feeds
    /// more than one token. The allow-set survives advance, so only the
    /// launches still uncommitted count: a row re-dispatched behind its step
    /// in flight feeds one placeholder past the tokens that step fed.
    fn decode_row_reach(&self, view: &engine_core::RequestView) -> (usize, bool) {
        let in_flight = if self.overlap_active {
            self.requests
                .state(view.id)
                .map_or(0, |s| s.inflight_decodes) as usize
        } else {
            0
        };
        let fed = if in_flight > 0 {
            in_flight + 1
        } else {
            view.decode_token_count
        };
        (
            view.cached_token_count.saturating_add(fed),
            in_flight == 0 && view.decode_token_count > 1,
        )
    }

    /// Holds `window` room for the first widened decode row of
    /// `decode_requests`, deferring the width-one rows that would crowd it out
    /// to the next step ([`Self::bound_mla_context`]).
    fn bound_mla_decode_window(
        &self,
        state: &SchedulingState,
        window: usize,
        decode_requests: &mut SmallVec<[RequestId; 32]>,
    ) {
        let aligned_context = |id: &RequestId| {
            let view = state.active_decode_requests.iter().find(|v| v.id == *id)?;
            let (context, widened) = self.decode_row_reach(view);
            let aligned = context
                .div_ceil(self.unified.page_size)
                .saturating_mul(self.unified.page_size);
            // Deferring a widened row that can never fit would stall it
            // forever, so this must stay unreachable.
            debug_assert!(
                !widened || aligned <= window,
                "widened MLA decode row needs {aligned} page-aligned context tokens, \
                 past the {window}-token window, which must hold max_seq_len rounded \
                 up to a page",
            );
            Some((aligned, widened))
        };
        let Some((first_widened, mut reserved)) =
            decode_requests
                .iter()
                .find_map(|id| match aligned_context(id) {
                    Some((aligned, true)) => Some((*id, aligned)),
                    _ => None,
                })
        else {
            // No widened row: the decode cohort needs no window reserve.
            return;
        };
        // A widened tail stays widened until it runs, so width-one rows ahead
        // of it could fill the window on every step. Hold room for the first
        // widened row; deferred width-one rows run on the next step.
        let mut used = 0usize;
        decode_requests.retain(|id| {
            let Some((aligned, _)) = aligned_context(id) else {
                return false;
            };
            if *id == first_widened {
                reserved = 0;
            }
            if aligned > window.saturating_sub(used + reserved) {
                return false;
            }
            used += aligned;
            true
        });
    }

    /// Ask the policy to construct a batch. Returns `None` if no work or a drain is needed.
    ///
    /// The prefix runs reservation and recompute progress, intake,
    /// cancellations, the dispatch-bookkeeping reset, the stalled-row sweep
    /// and import posting; the tail polls KV, snapshots, selects, masks and
    /// shapes the batch.
    #[must_use]
    pub fn construct_batch(&mut self) -> Option<ReadyBatch> {
        let construct_leaf = phase::PhaseScope::new(Phase::SchedConstruct);
        let wall_started = Instant::now();
        let span = phase::PhaseScope::new(Phase::SchedReservations);
        self.drive_recompute_waiters();
        self.drive_import_reservations();
        drop(span);
        let span = phase::PhaseScope::new(Phase::SchedIntake);
        self.requests.drain_incoming();
        if let Some(reconcile) = self.capture_reconcile.as_mut() {
            reconcile();
        }
        // Apply cancellations after the drain so a just-submitted request is
        // caught wherever it now lives (DISTINF-199).
        self.process_cancellations();
        self.admit_whole_arrivals();
        for f in self.in_flight.values_mut() {
            f.requeue_candidate = false;
        }
        self.mask_epoch += 1;
        self.debug_assert_stamped_rows_hold_no_seat();

        // Ahead of the counts below, so a wedged row's pages read as free.
        self.sweep_stalled_decoders();
        drop(span);

        // Ahead of the snapshot, so a landed import is a decode row this tick.
        self.drive_imports();
        let batch = self.construct_batch_inner(wall_started);
        // The views hold only this step's answers; the records keep the
        // lookups.
        self.unified.views.clear();
        self.unified_note_tick(batch.is_some());
        self.log_slow_build(wall_started.elapsed(), batch.as_ref());
        self.publish_decode_seats();
        drop(construct_leaf);
        batch
    }

    /// [`SCHED_CONSTRUCT_PARTS`]' totals now, one relaxed load a part.
    ///
    /// This runs every step, so it takes no [`engine_core::phase::snapshot`]:
    /// that copies every phase's histogram, and only a slow build reads the
    /// result.
    fn part_totals() -> PartTotals {
        let mut totals = [0; SCHED_CONSTRUCT_PARTS.len()];
        for (total, part) in totals.iter_mut().zip(SCHED_CONSTRUCT_PARTS) {
            *total = phase::total_ns(*part);
        }
        totals
    }

    /// What each part of a construction spent between `baseline` and `now`, as
    /// `id=ms` pairs in declaration order, skipping the parts that spent
    /// nothing.
    ///
    /// A part whose total went backwards (a recorder reset, another thread's
    /// scope) reads as nothing spent rather than as a huge negative.
    fn spent_parts(baseline: &PartTotals, now: &PartTotals) -> String {
        let mut text = String::new();
        for ((&now, &seen), part) in now.iter().zip(baseline).zip(SCHED_CONSTRUCT_PARTS) {
            let spent = now.saturating_sub(seen);
            if spent == 0 {
                continue;
            }
            if !text.is_empty() {
                text.push(' ');
            }
            let ms = Duration::from_nanos(spent).as_secs_f64() * 1e3;
            write!(&mut text, "{}={:.1}", part.id(), ms)
                .expect("appending to a String cannot fail");
        }
        text
    }

    /// Logs one `slow batch build` line when a construction took
    /// [`SLOW_BUILD_MS`] or more, with what each part of it cost.
    ///
    /// The part times are the delta of two readings of the per-phase totals, so
    /// no call site carries a second timer. Both readings happen every step and
    /// a line does not, so the fast path takes only the totals and allocates
    /// nothing; the admitted rows are collected inside the logged branch.
    fn log_slow_build(&mut self, total: Duration, batch: Option<&ReadyBatch>) {
        let now = Self::part_totals();
        let total_ms = total.as_secs_f64() * 1e3;
        if total_ms >= SLOW_BUILD_MS {
            let phases = Self::spent_parts(&self.phase_baseline, &now);
            let rows = batch.map_or(0, |b| b.sequences.len());
            let admitted: SmallVec<[engine_core::RequestId; 32]> = match batch {
                Some(batch) => batch.sequences.iter().map(|s| s.id).collect(),
                None => SmallVec::new(),
            };
            let refusals = self
                .claim_refusals
                .iter()
                .map(|&(id, tokens, reason)| format!("{id}:{tokens}:{reason}"))
                .collect::<Vec<_>>()
                .join(",");
            info!(
                target: "engine::sched",
                total_ms = format_args!("{total_ms:.1}"),
                rows,
                phases,
                admitted = format_args!("{admitted:?}"),
                refused = refusals,
                "slow batch build"
            );
        }
        self.phase_baseline = now;
        self.claim_refusals.clear();
    }

    #[allow(clippy::too_many_lines)]
    fn construct_batch_inner(&mut self, wall_started: Instant) -> Option<ReadyBatch> {
        let span = phase::PhaseScope::new(Phase::SchedKvPoll);
        self.unified_prologue();
        drop(span);

        // Each page hashed once per request: at its first appearance in the
        // queue, and over its generated tokens when it is requeued. The
        // prefix refresh below looks every priced request up by them.
        let prefix_aware = self.config.enable_prefix_caching;
        if self.config.enable_prefix_caching {
            phase!(Phase::SchedPrefixKeys);
            self.requests.ensure_prefix_keys(self.unified.page_size);
        }
        let span = phase::PhaseScope::new(Phase::SchedSnapshot);
        let mut state = self
            .requests
            .snapshot(self.config.max_batch_size, self.unified.page_size);
        // Every priced request's prefix, looked up once under one lock:
        // DP placement and the prefill stages read the views.
        {
            let _span = phase::PhaseScope::new(Phase::SchedPrefixRefresh);
            self.unified_refresh_prefix_views(&state);
        }
        {
            let _span = phase::PhaseScope::new(Phase::SchedDpBind);
            self.bind_data_parallel_requests(&state);
        }
        self.note_dp_hold_pass(&state);
        state.reserved_import_seats = self.reserved_import_seats();
        // The decode rows the admission reserve prices, before the in-flight
        // filter below.
        self.unified_note_running(&state.active_decode_requests);
        self.record_replica_gauges(wall_started);
        // Only prompts ready to compute stay candidates: grammar compiled,
        // tier lookup answered, any tier or peer load landed. The pass starts
        // the lookups and loads, and `held` tallies what the loads' claims
        // held, as it does the claim round's below.
        let mut held = self.held_rows();
        self.advance_prefill_stages(&mut state, &mut held);

        // Only running rows ready to step stay candidates: under overlap a
        // row of the step in flight chains behind it, and the prompts that
        // step finishes join them.
        let decode_holds = self.advance_decode_stages(&mut state);

        state.max_seq_len = self.config.max_seq_len;
        drop(span);
        if prefix_aware {
            phase!(Phase::SchedPrefixLookup);
            // A dispatched chunk leaves the queue, but its pages are not
            // committed until it retires: the policy must still see it as a
            // leader.
            state.in_flight_prefills = (self.in_flight.iter())
                .filter(|(_, f)| f.prompt)
                .filter_map(|(&id, _)| {
                    self.requests.get(id).map(|req| engine_core::RequestView {
                        id,
                        prompt_token_count: req.prompt_tokens.len(),
                        has_started_prefill: true,
                        cancelled: req.cancelled,
                        recompute: req.recompute,
                        prefix_keys: req.prefix_keys.clone(),
                        ..engine_core::RequestView::default()
                    })
                })
                .collect();
        }

        let span = phase::PhaseScope::new(Phase::SchedPolicy);
        let mut decision = self.schedule_data_parallel(&state, &decode_holds.rows)?;
        if !decision.prefix_deferred.is_empty() {
            self.requests
                .note_prefix_deferred(&decision.prefix_deferred);
        }
        let mla_context_room = self.bound_mla_context(&state, &mut decision);

        // Mixed verify keeps the arrival-order holds even under the
        // shortest-first fill.
        let arrival_order_step = (self.spec_caps.mixed_verify
            || self.policy.fills_prefill_in_arrival_order())
            && decision.allow_mixed_batch;
        // A row whose chunk ends its prompt needs no more budget, so only
        // a row with prompt tokens left holds its replica's queued prompts.
        // The shortest-first fill keeps no arrival order to hold for: its
        // partial row takes the head share again once its chunk commits, so
        // the prompts behind it take the replica's share meanwhile. Holding
        // them would leave that replica out of every other step. The row
        // still holds them where its replica fills in queue order (a queued
        // recompute resume) or where the free pages cannot cover its next
        // chunk, which a prompt started now would take. A row the queue took
        // back ([`Self::requeue_prefill_view`]) holds nothing: it is at the
        // head of its replica's queue, so the fill and the claim round keep
        // the order behind it.
        if arrival_order_step {
            let shortest_first = self.policy.fills_prefill_shortest_first();
            let busy: SmallVec<[u32; 8]> = (self.in_flight.iter())
                .filter_map(|(&id, f)| Some((id, f.continuing?)))
                .filter(|(id, _)| self.requeue_candidate(*id).is_none())
                .filter_map(|(id, chunk)| {
                    let replica = self.unified_replica_of(id);
                    let holds = !shortest_first
                        || state
                            .prefill_queue
                            .iter()
                            .any(|v| v.recompute && self.unified_replica_of(v.id) == replica)
                        || !self.unified_next_chunk_fits(id, chunk);
                    holds.then_some(replica)
                })
                .collect();
            if !busy.is_empty() {
                decision
                    .prefill_requests
                    .retain(|entry| !busy.contains(&self.unified_replica_of(entry.id)));
                if decision.prefill_requests.is_empty() && decision.decode_requests.is_empty() {
                    return None;
                }
            }
        }
        drop(span);

        let span = phase::PhaseScope::new(Phase::SchedClaim);
        let claim_total = claim_probe::time(Probe::Claim);
        let mut batch = ReadyBatch::default();

        let mut prefill_ids: Vec<RequestId> = Vec::new();
        // Image-embedding rows claimed into this batch so far. The executor's
        // persistent inject buffer holds at most
        // `config.max_image_embedding_rows` active rows per step, so
        // a multi-request vision prefill can exceed the capacity even though
        // each request fits alone — the over-capacity claim is deferred to the
        // next tick below instead of overflowing the inject buffer.
        let mut batch_vision_rows = 0usize;
        // Claim grammars before anything else, so a miss (an evicted template
        // still recompiling) leaves the request queued.
        let grammar_claim = claim_probe::time(Probe::ClaimGrammarClaim);
        let prefill_requests: Vec<engine_core::PrefillEntry> = decision
            .prefill_requests
            .iter()
            .copied()
            .filter(|entry| self.claim_grammar_constraint(entry.id))
            .collect();
        drop(grammar_claim);
        // Claim through the manager: pages, prefix hit, tier load.
        let claim_round = claim_probe::time(Probe::ClaimRound);
        let (admitted, _) =
            self.unified_claim_round(&prefill_requests, arrival_order_step, &mut held);
        drop(claim_round);
        self.record_admission_held(held);

        let mut mla_context_room = mla_context_room;
        for (id, token_count) in admitted {
            let prefill_queue_len = self.requests.prefill_queue_len();
            // A requeued prompt's next chunk starts past its chunk in flight,
            // and the request stays running, owned by that step.
            let requeue = self.requeue_candidate(id);
            let offset = requeue.unwrap_or(0);
            // A claim can discover a local or external prefix after the policy
            // snapshot. Reapply the context bound to that actual cached depth.
            let token_count = if let Some(room) = mla_context_room.as_mut() {
                let remaining = &mut room[self.unified_replica_of(id) as usize];
                let (cached, active) = self
                    .requests
                    .get_mut(id)
                    .map(|req| {
                        (
                            req.cached_token_count() + offset,
                            req.active_tokens().len().saturating_sub(offset),
                        )
                    })
                    .expect("just-activated request not found");
                let requested = token_count.min(active);
                let page_capacity = *remaining / self.unified.page_size * self.unified.page_size;
                let count = requested.min(page_capacity.saturating_sub(cached));
                if count == 0 {
                    if requeue.is_none() {
                        self.requests.recycle_to_prefill(id);
                        self.clear_spec_state(id);
                    }
                    continue;
                }
                *remaining = remaining.saturating_sub(
                    (cached + count).div_ceil(self.unified.page_size) * self.unified.page_size,
                );
                count
            } else {
                token_count
            };
            let token_count = self.unified_chunk_hint(id, token_count);
            let needs_mrope = self.decoder.position_ids;
            let replays_boundary = self.decoder.successor_replay;
            let prefix_caching = self.config.enable_prefix_caching;
            let sequence_info = claim_probe::time(Probe::ClaimSequenceInfo);
            let (seq, grammar, mrope_err) = self
                .requests
                .get_mut(id)
                .map(|req| {
                    if let Some(t) = &req.tracker
                        && t.begin_prefill_phase()
                    {
                        if prefix_caching && req.prefix_cache_policy == PrefixCachePolicy::Shared {
                            engine_telemetry::metrics::record_request_prefix_coverage(
                                req.processed_prompt_tokens,
                                req.prompt_tokens.len(),
                            );
                        }
                        // Target and message both name prefill_wait, not
                        // queue: the field is `prefill_wait_time_ms`, which
                        // is anchored at arrival and so contains the whole
                        // pre-admission media decode on a vision request.
                        // This is the line an engineer greps when TTFT is
                        // bad, and reading it as queue latency is the
                        // misreading the metric's own description exists to
                        // kill.
                        tracing::debug!(
                            target: "max.prefill_wait",
                            parent: t.parent_span_id(),
                            request_id = id.0,
                            prefill_queue_len,
                            wait_ms = t.prefill_wait_time_ms().unwrap_or_default(),
                            "received to prefill start (scheduler queue plus \
                             any pre-admission media decode)"
                        );
                    }
                    // Before make_sequence_info so the first chunk's
                    // SequenceInfo already carries the positions.
                    let mrope_err = if needs_mrope {
                        ensure_request_mrope(req)
                    } else {
                        None
                    };
                    // Built from where the chunk in flight ends; the host
                    // progress stays at the commit, which advances it.
                    req.processed_prompt_tokens += offset;
                    let seq = make_sequence_info(
                        req,
                        token_count,
                        true,
                        replays_boundary,
                        self.decoder.lookback,
                    );
                    req.processed_prompt_tokens -= offset;
                    (seq, req.grammar.clone(), mrope_err)
                })
                .expect("just-activated request not found");
            drop(sequence_info);
            let vision_trim = claim_probe::time(Probe::ClaimVision);
            let seq = self.trim_replay_to_vision_capacity(id, seq);
            drop(vision_trim);
            // M-RoPE rejection: like the vision checks below, fail at
            // admission where it is one clean request error rather than a
            // wrong position array feeding the forward.
            if let Some(err) = mrope_err {
                self.fail_request(id, err);
                continue;
            }
            // Per-request vision rejections (key/rows mismatch, chunk rows
            // over the inject capacity) — fail here, where it is one clean
            // request error, not in the executor where it would abort the
            // process.
            let vision_err = {
                let _vision = claim_probe::time(Probe::ClaimVision);
                self.vision_admission_error(&seq)
            };
            if let Some(err) = vision_err {
                self.fail_request(id, err);
                continue;
            }
            // This chunk fits alone but not alongside the vision rows already
            // claimed this step: run it next tick (it returns to the FRONT of
            // the prefill queue, so it is first in line and fits then).
            let seq_vision_rows = Self::seq_vision_rows(&seq);
            let vision_capacity = self.config.max_image_embedding_rows;
            if vision_capacity > 0 && batch_vision_rows + seq_vision_rows > vision_capacity {
                tracing::debug!(
                    target: "engine::vision_admission",
                    request_id = id.0,
                    seq_vision_rows,
                    batch_vision_rows,
                    vision_capacity,
                    "vision rows would overflow the inject capacity; deferring \
                     the claim to the next tick"
                );
                self.requests.recycle_to_prefill(id);
                self.clear_spec_state(id);
                continue;
            }
            batch_vision_rows += seq_vision_rows;
            {
                let _vision = claim_probe::time(Probe::ClaimVision);
                self.acquire_vision_refs(&seq);
            }
            // Created during prefill; the frame carries the gate's initial
            // state.
            if !self.ensure_grammar_constraint(
                id,
                grammar.as_deref(),
                Some(Probe::ClaimGrammarCreate),
            ) {
                continue;
            }
            let mut seq = seq;
            // The step's masks are published after launch
            // (`publish_grammar_masks`); leave the mask unset here.
            seq.token_mask = None;
            // The hold reads this; the chunk is the exact size commit
            // advances by.
            let prompt_left = self
                .requests
                .get(id)
                .map(|req| {
                    req.prefill_target_len().saturating_sub(
                        req.processed_prompt_tokens + offset + seq.active_tokens.len(),
                    )
                })
                .expect("just-activated request not found");
            // A requeued row's in-flight marks belong to the step in flight
            // until its commit, so a withdrawn construct leaves them; it only
            // restores the chunk that step dispatched as the row's latest.
            let f = self.in_flight.entry(id).or_default();
            f.prompt = true;
            if let Some(chunk) = requeue {
                debug_assert_eq!(
                    f.continuing,
                    Some(chunk),
                    "a requeued row continues the chunk in flight",
                );
                f.requeued = Some(chunk);
            }
            f.continuing = (prompt_left > 0).then_some(seq.active_tokens.len());
            batch.sequences.push(seq);
            prefill_ids.push(id);
        }
        drop(span);
        drop(claim_total);
        claim_probe::maybe_report();

        // Only prompt rows are seated so far.
        let any_prefill_claimed = !batch.sequences.is_empty();

        // `allow_mixed_batch = true`  → always include decode alongside prefill.
        // `allow_mixed_batch = false` →
        //    - some prefill succeeded: prefill-only batch, skip decode;
        //    - all prefill failed / none requested: decode-only fallback.
        let include_decode = decision.allow_mixed_batch
            || !any_prefill_claimed
            || decision.prefill_requests.is_empty();
        // Recorded on the success path: the rows dropped between here and
        // there, and a construct that ends up empty, stalled nothing.
        let stalls_decode = !include_decode && !decision.decode_requests.is_empty();

        let span = phase::PhaseScope::new(Phase::SchedDecodeRows);
        if include_decode {
            for id in &decision.decode_requests {
                // A row of the prefill in flight (`joining_prefill_view`).
                let joins_prefill = self.in_flight_prompt(*id);
                let (mut seq, grammar, previous_sampling_offset) = self
                    .requests
                    .get_mut(*id)
                    .map(|req| {
                        let previous_sampling_offset = req.sampling_seed_offset;
                        let seq = if joins_prefill {
                            make_joining_decode_sequence_info(req, self.decoder.lookback)
                        } else {
                            make_decode_sequence_info_and_reserve_seed(req, self.decoder.lookback)
                        };
                        (seq, req.grammar.clone(), previous_sampling_offset)
                    })
                    .expect("decode request not found in active requests");
                // A speculative artifact's step in flight reports a prompt row
                // as accepting no drafts, so the feed advances the row by the
                // one token every row it ran commits: the row starts one short
                // of its prompt's end, and lands there once fed.
                if joins_prefill && self.config.speculation.enabled {
                    seq.cached_token_count -= 1;
                }
                // A row that skipped prefill admission creates it here.
                if !self.ensure_grammar_constraint(*id, grammar.as_deref(), None) {
                    continue;
                }
                // The step's masks are published after launch
                // (`publish_grammar_masks`); leave the mask unset.
                seq.token_mask = None;
                // Overlap plain-decode cache accounting: add the count of this
                // request's launched-but-uncommitted decode steps (the true
                // GPU-visible KV depth), then record THIS dispatch as another
                // in-flight step. Tracking a COUNT (not the `in_flight` boolean)
                // is what prevents the duplicate-position decode at the
                // re-inclusion→drain transition. The update is deferred until
                // after grammar filtering, when batch-wide spec eligibility is
                // final.
                // A joining row's in-flight record is its prefill's, which a
                // withdrawn construct leaves in place.
                let f = self.in_flight.entry(*id).or_default();
                f.seed = previous_sampling_offset;
                f.fed = 0;
                batch.sequences.push(seq);
            }
        }
        drop(span);

        // Every row's masks, prompt rows' included, are published once the
        // step is launched: after the step in flight commits, or right after
        // the launch when none is. A batch with no grammar row has none to
        // wait for.
        let gated = (batch.sequences.iter()).any(|seq| self.request_has_grammar(seq.id));

        if batch.sequences.is_empty() {
            return None;
        }

        // Under overlap, a request whose previous decode step is still in
        // flight has GPU-visible KV that `advance()` has not committed
        // host-side. A non-verify batch counts it here, in its lengths too.
        // A speculative engine counts nothing on the host, whatever the batch
        // is, because its device feed already adds the variable
        // `num_accepted + 1` to `cache_lengths`. A fallback batch on it, a
        // context step, would count the step twice.
        if self.overlap_active && !self.config.speculation.enabled {
            for sequence in &mut batch.sequences {
                if sequence.is_prefilling {
                    continue;
                }
                let inflight = self
                    .requests
                    .state(sequence.id)
                    .map_or(0, |s| s.inflight_decodes);
                // A re-dispatched row feeds one placeholder past the tokens
                // its step in flight fed, which the feed overwrites with that
                // step's sampled token.
                sequence.cached_token_count += inflight as usize;
                let fed =
                    u32::try_from(sequence.active_tokens.len()).expect("a decode row's width");
                if let Some(s) = self.requests.state_mut(sequence.id) {
                    s.inflight_decodes += fed;
                }
                if let Some(f) = self.in_flight.get_mut(&sequence.id) {
                    f.fed = fed;
                }
            }
        }

        // Grow the rows crossing a page boundary this step; a row that cannot
        // grow follows the 3.13 rules (`unified_grow_loop`).
        //
        // Spec decode commits up to k+1 tokens in one step, so reserve
        // k+1 target KV positions. No physical rollback.
        //
        // Under overlap, this step's writes start at the cache position the
        // device helper bumps to (host + the in-flight step's committed
        // num_accepted+1, up to K+1 whatever width it verified), so they land
        // at host + (K+1) .. host + (K+1) + (k+1). Reserve that so those writes
        // hit claimed pages; reserving only k+1 would write into unclaimed
        // pages and corrupt the KV.
        //
        // A block drafter drafts after the verify, at the committed tail, so
        // its block adds `spec_draft_reach` past the verify's writes, as a
        // drafter whose K sets its draft writes adds `k_draft_reach`.
        //
        // A block drafter's context step drafts the same block past the row's
        // committed token.
        // One width choice per construct; the re-plan loop below and the
        // reserve read the cached width.
        let decode_eligible =
            self.adaptive_width.is_some() && batch.is_decode() && self.spec_decode_eligible(&batch);
        let width_inputs = decode_eligible.then(|| self.width_inputs(&batch));
        let next_verify_width = match self.adaptive_width.as_mut() {
            Some(controller) if decode_eligible => {
                let inputs = width_inputs.as_ref().expect("eligible");
                let chosen = controller.next_step_width(inputs);
                // Emitted only when the construct succeeds; a `None`
                // construct is no step, so it must not count. The metric
                // counts a lost readback only: a join still in flight has
                // unknown data, not missing scores.
                self.pending_width_metrics = Some(PendingWidthMetrics {
                    width: chosen,
                    unscored: inputs.lost_readback,
                });
                Some(chosen)
            }
            _ => None,
        };
        self.next_verify_width = next_verify_width;
        let mut reserve_width = self.spec_reserve_width(self.plan_spec_step(&batch));
        // A block-diffusion row's denoiser writes a whole canvas past the
        // row's commit, so its pages must be claimed before the forward —
        // the same reason a verify step reserves k+1. The canvas is written
        // uncommitted and overwritten every denoise step, then committed by
        // the next step's encoder pass.
        if let Some(params) = &self.config.block_diffusion {
            // The decode arm below reserves `width + active - 1`, and a
            // decode row's denoiser writes through `active + canvas`
            // positions — the width counts the last active token, as a
            // verify step's `k + 1` does.
            let canvas = params.contract.canvas_length as usize + 1;
            reserve_width = reserve_width.max(canvas);
        }
        // Reclaim the absolute head before extending the tail. Windowed
        // prefills rely on this order to keep their resident page count bounded
        // while their logical LUT grows across chunks.
        //
        // A re-dispatched row reclaims its window from the query of its step
        // still in flight, not from its own (`unified_row_extent`), and its
        // `inflight_decodes` drops only at that step's advance, after the
        // retire. So no reclaim frees a page an unretired forward reads,
        // whoever claims the page next (docs/kv-cache.md, sliding-window
        // attention).
        self.grow_rows(&mut batch, reserve_width);
        self.rows_remain(&batch)?;
        // The per-row side vectors below (the draft
        // carrier) are indexed by row, so rows take their replica order first.
        self.order_data_parallel_rows(&mut batch);

        loop {
            // Rows leave after the choice ran, so the spendable width and
            // the floor re-filter it before each plan reads it.
            self.refilter_chosen_width(&batch);
            if !self.replan_reserve(&mut batch, &mut reserve_width)? {
                break;
            }
        }
        // A batch the chain does not feed cannot carry a row whose step is
        // still in flight: that row would be neither bumped nor fed its
        // in-flight token. With nothing to launch the loop retires the step,
        // and the next construct seats every row from committed state.
        if self.unfed_batch_carries_an_in_flight_row(&batch) {
            debug_assert!(
                false,
                "construct built an unfed batch carrying an in-flight row: \
                 rows {:?}",
                batch.sequences.iter().map(|s| s.id).collect::<Vec<_>>()
            );
            self.withdraw_construct(&batch);
            self.abandon_width_choice();
            return None;
        }
        if gated {
            batch.grammar_mask_gate = Some(Arc::new(GrammarMaskGate::default()));
        }

        // For a planned verify, populate the draft tokens. A planned verify is
        // a decode-only batch, or under mixed verify a mixed one whose prompt
        // rows carry MAGIC drafts. Every row gets `k` drafts — its stored
        // SpecState, or placeholder drafts for stateless rows (see
        // `draft_tokens_to_verify_for`, approach A) — so the carrier is always
        // uniform width `k`. A per-row verify step binds all K drafts per
        // row instead, with their scores and the calibrator's coefficients.
        //
        // NOTE: `k` here is the DRAFT length (carrier row width). The KV
        // reserve width is `k+1`, or the export width `K+1` on a per-row
        // step (handled via `reserve_width` above). The two are intentionally
        // distinct.
        if let SpecStepPlan::Verify { k } = batch.spec_plan {
            let drafted = {
                phase!(Phase::SchedSpecDrafts);
                let row_k = self.per_row_draft_width().max(k);
                // Adaptive width drops placeholder rows from acceptance,
                // so it needs the marking; without it nothing reads it.
                let mark_placeholders = self.adaptive_width.is_some();
                let mut placeholder_rows = if mark_placeholders {
                    SmallVec::with_capacity(batch.sequences.len())
                } else {
                    SmallVec::new()
                };
                let tokens: SmallVec<[SmallVec<[i64; 4]>; 32]> = batch
                    .sequences
                    .iter()
                    .map(|seq| {
                        let (drafts, placeholder) = self.drafts_for_row(seq, row_k);
                        if mark_placeholders {
                            placeholder_rows.push(placeholder);
                        }
                        drafts
                    })
                    .collect();
                let drafted = batch.set_spec_draft_tokens(tokens, row_k);
                if drafted.is_ok() && mark_placeholders {
                    batch.spec_placeholder_rows = placeholder_rows;
                }
                // The scores pair with the drafts, so rows that fail the drafts'
                // shape check skip the carrier; a fed row's stale scores get replaced.
                if let (true, Some(calibrator)) = (drafted.is_ok(), self.spec_calibrator.as_ref()) {
                    let scores: SmallVec<[SmallVec<[f32; 4]>; 32]> = batch
                        .sequences
                        .iter()
                        .map(|seq| self.per_row_scores_for(seq, row_k))
                        .collect();
                    let coeffs = calibrator.coeffs();
                    let set = batch.set_spec_per_row_verify(scores, row_k, coeffs);
                    // A rejected carrier must not leave the drafts
                    // behind: the pair goes or stays together.
                    if set.is_err() {
                        batch.spec_draft_tokens = None;
                    }
                    set
                } else {
                    drafted
                }
            };
            if let Err(e) = drafted {
                // Every row gets `k` drafts above, so this is a scheduler
                // bug: a verify step without its drafts is not served.
                tracing::error!(
                    "spec draft token shape error: {e}; to serve without speculative \
                     decoding, drop --spec or serve a non-speculative export"
                );
                engine_telemetry::shutdown();
                engine_core::exit_now(1);
            }
        }

        // A claim or allocation spends pool capacity the step's growth
        // grants counted, so it must follow the last of them.
        self.claim_device_images(&mut batch);
        let span = phase::PhaseScope::new(Phase::SchedInputs);
        self.prepare_batch_inputs(&mut batch);
        batch.build_vision();
        if let (Some(vision), Some(cache)) = (&mut batch.vision, &self.vision_cache) {
            vision.cache_lease = Some(VisionEmbeddingCache::lease(
                Arc::clone(cache),
                batch
                    .sequences
                    .iter()
                    .flat_map(|seq| seq.images.iter().map(|image| image.content_key)),
            ));
        }
        drop(span);

        // Mint this batch's identity at the single construct success path,
        // so every driver loop gets exactly one id per batch and no id is
        // burned on an aborted (`None`-returning) construct above.
        self.next_batch_id += 1;
        batch.batch_id = self.next_batch_id;
        self.note_prefill_pairing(&batch);
        if let Some(masks) = &batch.grammar_mask_gate {
            let k = match batch.spec_plan {
                SpecStepPlan::Verify { k } => self.per_row_draft_width().max(k),
                SpecStepPlan::Plain | SpecStepPlan::Context => 0,
            };
            let pending = PendingMasks {
                batch_id: batch.batch_id,
                k,
                rows: batch.sequences.iter().map(|seq| seq.id).collect(),
                prefilling: batch
                    .sequences
                    .iter()
                    .map(|seq| seq.is_prefilling)
                    .collect(),
                ends_prompt: batch
                    .sequences
                    .iter()
                    .map(|seq| seq.is_prefilling && self.continuing(seq.id).is_none())
                    .collect(),
                carried: batch
                    .spec_draft_tokens
                    .as_ref()
                    .map(|d| d.iter().cloned().collect())
                    .unwrap_or_default(),
                masks: Arc::clone(masks),
            };
            if let Some(unpublished) = self.pending_masks.replace(pending) {
                debug_assert!(false, "a mask-gate step was never published");
                self.abandon_pending(&unpublished);
            }
        }

        // Full build time = `max.batch.creation_time`.
        let construct_ms = wall_started.elapsed().as_secs_f64() * 1000.0;
        let span = phase::PhaseScope::new(Phase::SchedTelemetry);

        // Per-batch shape metrics, emitted from the scheduler's single
        // construct success path so every driver loop is covered uniformly.
        engine_telemetry::metrics::record_batch_constructed(
            batch.batch_size() as u64,
            batch.input_token_count() as u64,
            batch.context_token_count() as u64,
            construct_ms,
            batch.batch_type().into(),
        );

        if stalls_decode {
            let ran: Vec<RequestId> = batch
                .sequences
                .iter()
                .map(|seq| seq.id)
                .filter(|id| prefill_ids.contains(id))
                .collect();
            self.record_decode_stall(&ran);
        }

        self.emit_batch_span(&mut batch, construct_ms);

        // KV-cache occupancy sampled once per constructed batch, reflecting the
        // pages just claimed for this batch: `max.cache.num_used_blocks` /
        // `num_total_blocks` / `used_kv_pct`.
        let (free_blocks, total_blocks) = self.unified_record_usage();

        let phase = match batch.batch_type() {
            BatchType::PrefillOnly => "prefill",
            BatchType::DecodeOnly => "decode",
            BatchType::Mixed => "mixed",
        };
        let batch_size = batch.batch_size();
        let plan = match batch.spec_plan {
            SpecStepPlan::Plain => engine_telemetry::metrics::SpecStepKind::Plain,
            SpecStepPlan::Verify { .. } => engine_telemetry::metrics::SpecStepKind::Verify,
            SpecStepPlan::Context => engine_telemetry::metrics::SpecStepKind::Context,
        };
        engine_telemetry::metrics::record_spec_step_plan(plan);
        if let Some(PendingWidthMetrics { width, unscored }) = self.pending_width_metrics.take() {
            engine_telemetry::metrics::record_spec_verify_width(width);
            if self.last_adaptive_width.is_some_and(|w| w != width) {
                engine_telemetry::metrics::record_spec_width_switch();
            }
            self.last_adaptive_width = Some(width);
            if unscored {
                engine_telemetry::metrics::record_spec_unscored_choice();
                if !std::mem::replace(&mut self.warned_unscored_choice, true) {
                    tracing::warn!(
                        "adaptive verify width: a row holds K drafts but no scores, so the \
                         step keeps the widest width; max.spec_decode.unscored_choice_count \
                         counts repeats"
                    );
                }
            }
        }
        let spec_eligibility = self.spec_eligibility(&batch);
        let spec_decode = spec_eligibility == SPEC_ELIGIBLE;
        engine_telemetry::metrics::record_spec_eligibility(spec_eligibility);
        // Decode batches only: on a prefill batch the sampling mix says nothing
        // about spec, and would dilute the decode distribution.
        if batch.is_decode() && !batch.sequences.is_empty() {
            let nongreedy = batch
                .sequences
                .iter()
                .filter(|s| s.sampling.temperature != 0.0)
                .count();
            let enforcing = batch
                .sequences
                .iter()
                .filter(|s| self.gate_is_enforcing(s.id))
                .count();
            #[allow(clippy::cast_precision_loss)] // Row counts are small.
            let rows = batch.sequences.len() as f64;
            #[allow(clippy::cast_precision_loss)]
            let nongreedy_pct = (nongreedy as f64 / rows) * 100.0;
            #[allow(clippy::cast_precision_loss)]
            let enforcing_pct = (enforcing as f64 / rows) * 100.0;
            engine_telemetry::metrics::record_spec_nongreedy_rows_pct(nongreedy_pct);
            engine_telemetry::metrics::record_spec_enforcing_rows_pct(enforcing_pct);
        }
        // Fan-in attachment: also surface this batch's formation INSIDE each
        // participating request's distributed trace.
        for seq in &batch.sequences {
            let parent_span_id = self
                .requests
                .get(seq.id)
                .and_then(|req| req.tracker.as_ref().and_then(|t| t.parent_span_id()));
            tracing::debug!(
                target: "max.scheduler.construct_batch",
                parent: parent_span_id,
                request_id = seq.id.0,
                batch_size,
                phase,
                free_blocks,
                total_pages = total_blocks,
                spec_decode,
                "request placed into batch"
            );
        }
        drop(span);
        // One KV step per replica pool, stamped with this batch's forward.
        {
            phase!(Phase::SchedKvSteps);
            self.unified_build_steps(&mut batch);
        }

        Some(batch)
    }

    /// Emit the `max.batch.construct` span for a just-constructed batch,
    /// linking it to the `max.generate` span of every member request — the
    /// request→batch join edge. Batches are deliberately never *parent* spans
    /// (that is the fan-in problem); they *link* to the requests they serve.
    ///
    /// Volume-gated: `construct_batch` runs once per forward step, so the span
    /// (a span allocation + export) is created only when at least one
    /// member request's trace is sampled. On the untraced / unsampled path the
    /// single lookup pass finds no span contexts and returns without allocating.
    fn emit_batch_span(&self, batch: &mut ReadyBatch, construct_ms: f64) {
        let default_level = engine_telemetry::kernel_export::default_level();
        let mut member_ctxs: Vec<SpanContext> = Vec::new();
        // Client request ids (`x-request-id`) of this batch's members, so the
        // exporter can write a per-request downloadable Chrome-trace file.
        let mut member_request_ids: Vec<String> = Vec::new();
        // Effective kernel-trace level for this batch = max over member requests
        // of (their `x-mach-trace-level` header, or the engine default when the
        // member is head-sampled). Drives what the exporter emits for this batch.
        let mut batch_level = KernelTraceLevel::Off;
        for seq in &batch.sequences {
            let member = self.requests.get(seq.id).and_then(|req| {
                req.tracker.as_ref().map(|t| {
                    let level = t.kernel_trace_level();
                    // Only a header-traced member's id is kept below; copying
                    // every member's would allocate per row per step.
                    let client_id = if level.is_on() {
                        t.client_request_id().map(str::to_string)
                    } else {
                        None
                    };
                    (t.span_context(), level, client_id)
                })
            });
            let Some((sc_opt, hdr_level, client_id)) = member else {
                continue;
            };
            let head_sampled = sc_opt
                .as_ref()
                .is_some_and(opentelemetry::trace::SpanContext::is_sampled);
            let eff = hdr_level.max(if head_sampled {
                default_level
            } else {
                KernelTraceLevel::Off
            });
            batch_level = batch_level.max(eff);
            // Link the batch span to every member that is head-sampled OR
            // explicitly kernel-traced by header (so a header-forced request
            // still joins its batch).
            if let Some(sc) = sc_opt
                && sc.is_valid()
                && (head_sampled || hdr_level.is_on())
            {
                member_ctxs.push(sc);
            }
            // Only header-traced members are downloadable by request id (a
            // head-sampled-only member may not have set an `x-request-id`, and
            // we only want to index requests that asked to be traced).
            if hdr_level.is_on()
                && let Some(id) = client_id
            {
                member_request_ids.push(id);
            }
        }
        // The executor reads `batch.sampled` to decide whether to push this
        // batch's id as the kineto correlation id — needed only when the batch
        // will be kernel-exported, so gate it on the effective level being on.
        batch.sampled = batch_level.is_on();
        if member_ctxs.is_empty() {
            return;
        }

        let kind = if batch.is_prefill() {
            "prefill"
        } else if batch.is_decode() {
            "decode"
        } else {
            "mixed"
        };
        // `i64` casts: the OTel bridge stringifies u64/usize but maps i64
        // natively, so batch id/size stay numeric/aggregatable.
        let span = info_span!(
            "max.batch.construct",
            max.batch.id = i64::try_from(batch.batch_id).unwrap_or(-1),
            max.batch.size = i64::try_from(batch.batch_size()).unwrap_or(-1),
            max.batch.type = kind,
            max.batch.creation_time_ms = construct_ms,
        );
        for sc in member_ctxs {
            span.add_link(sc);
        }

        // While a capture is recording, stash this batch's span context AND its
        // effective level, so the kineto→OTLP exporter parents the batch's kernel
        // spans under this trace and emits them at the level its members asked
        // for. Gated on a relaxed atomic, so it is a no-op during normal serving.
        if batch_level.is_on() && engine_telemetry::kernel_export::is_capture_recording() {
            let sc = span.context().span().span_context().clone();
            if sc.is_valid() {
                engine_telemetry::kernel_export::record_sampled_batch(
                    batch.batch_id,
                    sc,
                    batch_level,
                    member_request_ids,
                );
            }
        }
    }

    /// Per-row, per-position grammar bitmasks for a spec step,
    /// shape `[batch_size][positions]`. Returns `None` when no row carries a
    /// grammar constraint, so the executor takes the all-allowed fast path.
    ///
    /// Works for both decode and prefill. Decode rows normally carry `k+1`
    /// positions; an accepting completion ends a row early with an empty
    /// fail-closed mask. A prompt row and a stateless decode row carry the
    /// MAGIC sentinel: their drafts are never walked, and their one sampled
    /// position is masked from the live state. Suspended positions yield `None`
    /// (all-allowed). Position-0 failures are returned for removal before
    /// dispatch.
    ///
    /// The per-row `k+1` walks are independent across rows (each clones its own
    /// matcher; see [`walk_window`]), so from two grammar rows on
    /// they run in parallel on [`Self::grammar_mask_pool`] — a suspended row's
    /// gate can flip mid-window and fill every position after it, so suspended
    /// rows count as work too. A single row (or no pool) computes inline on the
    /// scheduler thread. The pool and the two-row rule are the non-spec
    /// [`Self::apply_grammar_masks`] path's. Results scatter back by row
    /// index, so the output is identical to the serial fallback regardless of
    /// worker completion order. Returns `(bitmasks, failures)`; a non-empty
    /// failure list makes the masks unusable until the caller removes those
    /// rows and recomputes.
    fn compute_spec_bitmasks(
        &mut self,
        batch: &ReadyBatch,
    ) -> (Option<SpecBitmaskRows>, Vec<(RequestId, String)>) {
        if self.grammar_constraints.is_empty() {
            return (None, Vec::new());
        }
        phase!(Phase::SchedGrammarMask);
        // `drafts.len() + 1` is the number of positions a spec step masks for
        // that row (the all-allowed placeholder width for non-grammar rows).
        let row_widths: Vec<usize> = (0..batch.sequences.len())
            .map(|i| {
                batch
                    .spec_draft_tokens
                    .as_ref()
                    .and_then(|d| d.get(i))
                    .map_or(0, SmallVec::len)
            })
            .collect();

        // Map each row's request id to its index so the parallel computes can
        // scatter results back deterministically (worker push order is not
        // stable).
        let row_of: HashMap<RequestId, usize> = batch
            .sequences
            .iter()
            .enumerate()
            .map(|(i, s)| (s.id, i))
            .collect();
        let sentinel_masks = self.sentinel_row_masks(batch);

        let results = self.spec_row_results(batch, &row_of);

        // No row carried a grammar constraint: executor takes the all-allowed
        // fast path.
        if results.is_empty() && sentinel_masks.is_empty() {
            return (None, Vec::new());
        }
        self.log_slowest_spec_walk(batch, &results);

        // Scatter by row index; a failed row is reported for pre-dispatch
        // removal, never left all-allowed.
        let mut rows: SpecBitmaskRows = row_widths
            .iter()
            .map(|&width| vec![None; width + 1])
            .collect();
        let mut failures: Vec<(RequestId, String)> = Vec::new();
        for result in results {
            if let Some(dead_end) = result.dead_end.as_ref() {
                let drafts: &[i64] = batch
                    .spec_draft_tokens
                    .as_ref()
                    .and_then(|d| d.get(result.row))
                    .map_or(&[], SmallVec::as_slice);
                self.log_grammar_dead_end(batch.sequences[result.row].id, dead_end, drafts);
            }
            match result.walk {
                Ok(walk) => rows[result.row] = walk.masks,
                Err(e) => failures.push((batch.sequences[result.row].id, e)),
            }
        }
        for (row, mask) in sentinel_masks {
            rows[row][0] = Some(mask);
        }
        (Some(rows), failures)
    }

    /// The walked result for every grammar row the batch carries, slowest
    /// first. Builds the work set like `apply_grammar_masks`: one entry per
    /// grammar-constrained row present in the batch, carrying its index, its
    /// drafts, and `&mut GrammarConstraint` (the proven-`Send` shape). Scoped so the
    /// `grammar_constraints` borrow ends before the caller's scatter touches
    /// `self`.
    fn spec_row_results(
        &mut self,
        batch: &ReadyBatch,
        row_of: &HashMap<RequestId, usize>,
    ) -> Vec<SpecRowResult> {
        let pool = self.grammar_mask_pool.as_ref();
        let carriers = batch.spec_draft_tokens.as_ref();
        let mask_epoch = self.mask_epoch;
        let mut work: Vec<SpecRowWork<'_>> = self
            .grammar_constraints
            .iter_mut()
            .filter_map(|(id, c)| {
                let &i = row_of.get(id)?;
                let carrier: &[i64] = carriers
                    .and_then(|d| d.get(i))
                    .map_or(&[], SmallVec::as_slice);
                // A prompt or stateless row's sentinel drafts must not be
                // walked; its position-0 mask comes from below.
                if batch.sequences[i].is_prefilling || is_sentinel_carrier(carrier) {
                    return None;
                }
                let fresh = c.live_mask_epoch == mask_epoch;
                let position0 = fresh.then(|| c.live_mask.take()).flatten();
                Some(SpecRowWork {
                    row: i,
                    drafts: carrier,
                    split: fresh && c.fill_cost >= SPLIT_WINDOW_FILL,
                    fills: window_fill_slots(carrier.len()),
                    constraint: c,
                    position0,
                })
            })
            .collect();
        // Slowest first: the step waits on its slowest row, so it starts
        // before the pool is busy with cheap ones.
        work.sort_by_key(|w| std::cmp::Reverse(w.constraint.fill_cost));

        let walks = walk_rows(pool, &mut work);
        work.iter_mut()
            .zip(walks)
            .map(|(row, walk)| row.finish(walk))
            .collect()
    }

    /// Each grammar row the spec walk must not enter, with its position-0
    /// mask. A prompt row and a stateless decode row both carry the MAGIC
    /// sentinel: walking it would mask positions no sample reads.
    /// Each samples one token, at position 0, from the live state the apply
    /// pass masked; a row that pass left unmasked stays all-allowed.
    fn sentinel_row_masks(&self, batch: &ReadyBatch) -> Vec<(usize, Vec<u32>)> {
        let carriers = batch.spec_draft_tokens.as_ref();
        batch
            .sequences
            .iter()
            .enumerate()
            .filter(|(i, s)| {
                s.is_prefilling
                    || is_sentinel_carrier(
                        carriers
                            .and_then(|d| d.get(*i))
                            .map_or(&[], SmallVec::as_slice),
                    )
            })
            .filter(|(_, s)| self.grammar_constraints.contains_key(&s.id))
            .filter_map(|(i, s)| s.token_mask.clone().map(|m| (i, m)))
            .collect()
    }

    /// [`log_slow_grammar_mask`] for the step's slowest spec walk, if slow.
    fn log_slowest_spec_walk(&self, batch: &ReadyBatch, results: &[SpecRowResult]) {
        let Some((row, timing)) = results
            .iter()
            .filter_map(|r| r.timing.map(|t| (r.row, t)))
            .max_by_key(|(_, t)| t.total)
            .filter(|(_, t)| t.is_slow())
        else {
            return;
        };
        let id = batch.sequences[row].id;
        if let Some(c) = self.grammar_constraints.get(&id) {
            log_slow_grammar_mask(&self.slow_mask_log, id, c, &timing);
        }
    }

    /// Records the prefix and first dead position to diagnose grammar failures.
    fn log_grammar_dead_end(&self, id: RequestId, dead_end: &WindowDeadEnd, drafts: &[i64]) {
        let Some(constraint) = self.grammar_constraints.get(&id) else {
            return;
        };
        // The grammar's definition is not reachable from the matcher
        // session, so the id and byte size stand in for it.
        let history = self
            .requests
            .get(id)
            .map(|req| req.generated_tokens.to_vec())
            .unwrap_or_default();
        warn!(
            request_id = id.0,
            grammar_id = constraint.grammar_id,
            grammar_bytes = constraint.grammar_bytes,
            position = dead_end.position,
            matcher_consumed = constraint.session.consumed_tokens(),
            masked_steps = constraint.masked_steps,
            window_drafts = ?drafts,
            committed_history = ?history,
            error = %dead_end.error,
            "grammar spec walk hit a mid-window dead state; the position and the rest stay all-allowed (host backstop covers)"
        );
    }

    /// [`Self::fail_request`] for a failure whose termination reason the
    /// error cannot name: one `StreamError` can end a row for more than one
    /// reason, so the failing site passes `reason`.
    pub(super) fn fail_request_with_reason(
        &mut self,
        id: RequestId,
        err: StreamError,
        reason: StreamTerminationReason,
    ) {
        warn!(request_id = id.0, "terminating request: {err}");
        self.terminations.record(reason);
        self.release_request(id, Some(err));
    }

    /// Force-fail a single request: deliver `err` on its token stream,
    /// then run the full termination path (mark done, release KV pages
    /// and request state, drop grammar state). Other requests in the
    /// same batch are unaffected.
    fn fail_request(&mut self, id: RequestId, err: StreamError) {
        warn!(request_id = id.0, "terminating request: {err}");
        // The only variant with a termination reason of its own: every other
        // caller must stay out of `closed` and the rest of the taxonomy.
        if matches!(err, StreamError::GrammarEnforcementFailed(_)) {
            self.terminations
                .record(StreamTerminationReason::GrammarEnforcementFailed);
        }
        self.release_request(id, Some(err));
    }

    /// Finish a single request cleanly from outside the `advance` path: close
    /// its token stream with no error, then release its state exactly as
    /// [`Self::fail_request`] does. The client sees a normal stop.
    fn complete_request(&mut self, id: RequestId) {
        debug!(
            request_id = id.0,
            "grammar complete: no token allowed from an accepting state"
        );
        if let Some(t) = self.requests.get(id).and_then(|req| req.tracker.as_ref()) {
            t.record_finish_reason(RequestFinishReason::Stop);
        }
        self.release_request(id, None);
    }

    /// Shared terminal path for failure and grammar completion. A clean stop
    /// finalizes reusable state only after prefill has completed; a pre-dispatch
    /// prefill has not written KV.
    fn release_request(&mut self, id: RequestId, err: Option<StreamError>) {
        let (stream, tracker, osl, ctx, prefill_complete) = self.requests.get_mut(id).map_or(
            (None, None, 0, GrammarFinish::default(), false),
            |req| {
                (
                    req.stream.clone(),
                    req.tracker.clone(),
                    req.generated_tokens.len(),
                    GrammarFinish {
                        has_grammar: req.grammar.is_some(),
                        cancelled: req.cancelled,
                    },
                    !req.needs_prefill(),
                )
            },
        );
        self.finish_grammar_request(id, err.as_ref(), ctx);
        // Finalize the tracker before waking the stream consumer: the
        // service task calls `record_metrics()` as soon as it observes the
        // stream done, so recording after `stream.fail()` would race it
        // (same ordering `finish_sequence` uses for the success path).
        let success = err.is_none();
        if let Some(t) = tracker {
            t.record_osl(osl);
            t.finish_request();
        }
        self.publish_export(id, success && !ctx.cancelled && prefill_complete);
        self.unified_open_lease_window(id);
        if let Some(stream) = stream {
            match err {
                Some(err) => stream.fail(err),
                None => stream.mark_done(),
            }
        }
        // Both read state the releases below drop, so they precede them.
        if success && prefill_complete {
            self.commit_decode_to_prefix_cache(id);
        }
        self.in_flight.remove(&id);
        self.requests.mark_done(id);
        let why = if ctx.cancelled {
            KvRelease::Cancel
        } else if success {
            KvRelease::Finish
        } else {
            KvRelease::Error
        };
        self.unified_release(id, why);
        // Every queue exit forgets the request's prefix record: its watches
        // go, residency logging stops with the last record, and its tier
        // lookup is dropped, which aborts it if it is still out, so a reused
        // id never reads an answer its predecessor was asked. A record left
        // behind is a leak the next refresh asserts on.
        self.unified_forget_queued(id);
        self.unified_settle_lease_window();
        self.requests.release(id);
        self.clear_grammar_state(id);
        self.dp_replicas.remove(&id);
        self.release_vision_refs(id);
    }

    /// Build the constraint of a request about to be admitted from the cache's
    /// template, in the same step that reads it. `false` means it was not
    /// admitted: the template was ready when the tick began, but a compile
    /// landing on a worker thread since can evict it from a full cache. The
    /// compile is re-requested and the request stays queued, parked like any
    /// other waiting on a compile, whose completion wakes the driver. A grammar
    /// that now fails to compile is rejected here, since no completion would
    /// wake the loop for it.
    /// So is one whose template has been found evicted for the whole park
    /// budget, which bounds the recompile cycle.
    ///
    /// A request with no grammar, one already holding a constraint, and an
    /// engine with no grammar vocabulary all return `true`: the last is failed
    /// by [`Self::ensure_grammar_constraint`] later in admission.
    fn claim_grammar_constraint(&mut self, id: RequestId) -> bool {
        if self.grammar_cache.is_none()
            || !self.requests.has_queued_grammars()
            || self.grammar_constraints.contains_key(&id)
        {
            return true;
        }
        let Some(grammar) = self
            .requests
            .get_queued(id)
            .and_then(|req| req.grammar.clone())
        else {
            return true;
        };
        if let Some((session, gate)) = self.claim_grammar_session(&grammar) {
            self.register_grammar_constraint(id, &grammar, session, gate);
            self.grammar_evicted_since.remove(&id);
            return true;
        }
        let since = *self
            .grammar_evicted_since
            .entry(id)
            .or_insert_with(|| self.clock.now());
        let timeout_secs = self.config.grammar_park_timeout_secs;
        let error = match self.grammar_ready(&grammar) {
            Readiness::Failed(error) => {
                self.grammar_counters
                    .record_compile_failure(compile_failure_class(&error));
                Some(grammar_stream_error(&error))
            }
            _ if timeout_secs > 0
                && self.clock.now().saturating_duration_since(since)
                    >= Duration::from_secs(timeout_secs) =>
            {
                self.grammar_counters
                    .record_compile_failure(GrammarCompileFailureClass::Timeout);
                Some(StreamError::GrammarCompileTimeout(timeout_secs))
            }
            _ => None,
        };
        if let Some(error) = error {
            self.reject_prefill_request(id, error, grammar_id(&grammar));
        }
        false
    }

    /// A session for `grammar` from the cache: its template, or a one-shot
    /// oversized compile. `None` when neither is resident.
    fn claim_grammar_session(&self, grammar: &str) -> Option<(MatcherSession, Gate)> {
        self.grammar_cache.as_ref()?.session(grammar)
    }

    /// Registers a grammar constraint for `id`, when it has a grammar and none
    /// yet, from the cache's compiled template. Admission claims the constraint
    /// first ([`Self::claim_grammar_constraint`]), so this fails only with no
    /// vocabulary loaded, or for a request that reaches decode without passing
    /// through prefill admission. Returns `false` after failing the request.
    /// `probe` times the creation only, not the failure handling.
    fn ensure_grammar_constraint(
        &mut self,
        id: RequestId,
        grammar: Option<&str>,
        probe: Option<Probe>,
    ) -> bool {
        let Some(grammar_str) = grammar else {
            return true;
        };
        if self.grammar_constraints.contains_key(&id) {
            return true;
        }
        let create = probe.map(claim_probe::time);
        let session = match self.grammar_cache.clone() {
            None => Err("grammar enforcement unavailable: no grammar vocabulary loaded"),
            Some(cache) => cache
                .session(grammar_str)
                .ok_or("grammar template evicted before constraint creation"),
        };
        let (session, gate) = match session {
            Ok(pair) => pair,
            Err(msg) => {
                drop(create);
                self.count_grammar_enforcement_failure(
                    id,
                    GrammarFailureStage::ConstraintCreate,
                    GrammarFailurePosition::None,
                );
                self.fail_request(id, StreamError::GrammarEnforcementFailed(msg.to_string()));
                return false;
            }
        };
        self.register_grammar_constraint(id, grammar_str, session, gate);
        true
    }

    fn register_grammar_constraint(
        &mut self,
        id: RequestId,
        grammar_str: &str,
        mut session: MatcherSession,
        gate: Gate,
    ) {
        let state = initial_gate_state(&gate);
        let grammar_bytes = session.memory_bytes();
        let ignore_eos = self
            .requests
            .get(id)
            .map(|req| req.ignore_eos)
            .or_else(|| self.requests.get_queued(id).map(|req| req.ignore_eos))
            .unwrap_or(false);
        self.grammar_constraints.insert(
            id,
            GrammarConstraint {
                session,
                state,
                gate,
                grammar_id: grammar_id(grammar_str),
                grammar_bytes,
                grammar_size: GrammarSizeBucket::of(grammar_bytes),
                masked_steps: 0,
                ignore_eos,
                live_mask: None,
                live_mask_epoch: 0,
                fill_cost: Duration::ZERO,
            },
        );
    }

    /// Whether the grammar for a constrained request is ready to use this
    /// tick. On a miss this kicks off off-thread compilation and returns
    /// `Compiling`, so the caller parks the request; on a remembered failure
    /// it returns `Failed` and the caller fails the request fast.
    fn grammar_ready(&self, grammar_str: &str) -> Readiness {
        match &self.grammar_cache {
            Some(cache) => cache.ensure_compiled(grammar_str),
            // No cache: enforcement unavailable. Report Ready so the
            // normal admission path runs ensure_grammar_constraint, which
            // produces the canonical "no grammar vocabulary loaded" failure.
            None => Readiness::Ready,
        }
    }

    /// The prefill candidates in the grammar stage: those whose grammar is
    /// still compiling off-thread (parked for a later tick) and those failed
    /// here because their grammar is negative-cached or timed out.
    /// Unconstrained and grammar-ready requests are never in it, so a slow
    /// compile delays nothing else. Requests already past prefill carry a
    /// constraint and are never inspected. Empty when no grammar vocabulary
    /// is loaded.
    pub(super) fn prompts_awaiting_grammar(
        &mut self,
        state: &engine_core::SchedulingState,
    ) -> HashSet<RequestId> {
        let Some(cache) = &self.grammar_cache else {
            return HashSet::new();
        };
        let generation = cache.generation();
        // O(1): grammar-free traffic must not pay a pass over the queue.
        if !self.requests.has_queued_grammars() {
            self.grammar_park.clear();
            self.grammar_park_generation.clear();
            self.release_orphaned_grammar_handoffs(&HashMap::new(), &HashSet::new());
            return HashSet::new();
        }
        // Collect first: `fail_request` takes `&mut self`, so drop the queue borrow.
        let queued: HashMap<RequestId, Arc<str>> = self
            .requests
            .queued_request_grammars()
            .into_iter()
            .collect();
        let mut park: HashSet<RequestId> = HashSet::new();
        let mut fail: Vec<(RequestId, StreamError)> = Vec::new();
        for view in &state.prefill_queue {
            let Some(grammar) = queued.get(&view.id) else {
                continue;
            };
            if self.grammar_constraints.contains_key(&view.id) {
                continue;
            }
            if self.grammar_park_generation.get(&view.id) == Some(&generation) {
                park.insert(view.id);
                continue;
            }
            match self.grammar_ready(grammar) {
                Readiness::Ready => {
                    // Fork a parked oversized compile now: the sweep below
                    // frees it once no unclaimed request wants it.
                    if let Some((session, gate)) = self
                        .grammar_cache
                        .as_ref()
                        .and_then(|cache| cache.take_handoff(grammar))
                    {
                        self.register_grammar_constraint(view.id, grammar, session, gate);
                    }
                }
                Readiness::Compiling => {
                    park.insert(view.id);
                    self.grammar_park_generation.insert(view.id, generation);
                }
                Readiness::Failed(error) => {
                    self.grammar_counters
                        .record_compile_failure(compile_failure_class(&error));
                    fail.push((view.id, grammar_stream_error(&error)));
                }
            }
        }
        self.grammar_park_generation
            .retain(|id, _| queued.contains_key(id));

        // A compile has no partial progress, so the marker is constant.
        let timeout_secs = self.config.grammar_park_timeout_secs;
        for id in self
            .grammar_park
            .observe(park.iter().map(|&id| (id, 0)), self.clock.now())
        {
            park.remove(&id);
            self.grammar_counters
                .record_compile_failure(GrammarCompileFailureClass::Timeout);
            fail.push((id, StreamError::GrammarCompileTimeout(timeout_secs)));
        }

        let failed: HashSet<RequestId> = fail.iter().map(|(id, _)| *id).collect();
        for (id, error) in fail {
            let id_hash = queued.get(&id).map_or(0, |g| grammar_id(g));
            self.reject_prefill_request(id, error, id_hash);
        }
        self.release_orphaned_grammar_handoffs(&queued, &failed);
        park.extend(failed);
        park
    }

    /// Free the parked oversized compiles no queued request or waiting import
    /// will claim. Every request waiting on one forks it, and one that timed
    /// out, was cancelled or was rejected while its compile ran never does, so
    /// this is the only release; each holds more than the whole template budget.
    fn release_orphaned_grammar_handoffs(
        &self,
        queued: &HashMap<RequestId, Arc<str>>,
        failed: &HashSet<RequestId>,
    ) {
        let Some(cache) = &self.grammar_cache else {
            return;
        };
        if !cache.has_handoffs() {
            return;
        }
        let imports = self.requests.import_request_grammars();
        // Imports first: a queued request claims its compile in the park loop
        // before this runs, so an import waiting on its KV is the taker a parked
        // compile usually has, and the walk stops at its frame. A
        // request holding a matcher never claims another, though it can sit
        // queued for KV or between prefill chunks for as long as it likes.
        let wanted = imports.iter().map(AsRef::as_ref).chain(
            queued
                .iter()
                .filter(|(id, _)| {
                    !failed.contains(*id) && !self.grammar_constraints.contains_key(*id)
                })
                .map(|(_, grammar)| grammar.as_ref()),
        );
        // A granted reservation started its grammar's compile for an import
        // that has not arrived yet.
        let reserved = self.reservations.values().filter_map(|grant| grant.grammar);
        let released = cache.release_handoffs_unless(reserved, wanted);
        if released > 0 {
            tracing::info!(
                target: "engine::grammar",
                released,
                "grammar: released oversized compiles no request will claim"
            );
        }
    }

    /// Reject a request still queued for prefill: deliver `err` on its
    /// stream and record an empty result. Unlike [`Self::fail_request`],
    /// this touches no KV cache or active-request state because the
    /// request was never admitted.
    fn reject_prefill_request(&mut self, id: RequestId, err: StreamError, grammar_id: u64) {
        warn!(
            request_id = id.0,
            grammar_id, "rejecting queued request: {err}"
        );
        if self.drop_queued_request(id, err) {
            self.grammar_counters
                .record_request_outcome(GrammarRequestOutcome::Rejected);
        }
    }

    /// End a request still queued for prefill with `err`. Returns `false`
    /// when it was no longer queued (a cancel drained it first).
    fn drop_queued_request(&mut self, id: RequestId, err: StreamError) -> bool {
        let export = self
            .requests
            .get_queued(id)
            .and_then(|req| req.kv_export().cloned());
        // A queued request can already hold a matcher: it claims an oversized
        // compile before admission. Dropped here, or nothing ever frees it.
        // So can a preempted one waiting to recompute.
        self.clear_grammar_state(id);
        // Counted here rather than at the call site: a cancel draining the
        // request first must not leave a rejection counted against nothing.
        let Some((stream, tracker)) = self.requests.remove_from_prefill_queue(id) else {
            return false;
        };
        // A seated request between chunks gives back its KV; a preempted one
        // its arrival order.
        self.unified_release(id, KvRelease::Error);
        // Forget its prefix record (watches, and the tier lookup, which
        // aborts if still out); a record left behind is a leak the next
        // refresh asserts on.
        self.unified_forget_queued(id);
        self.dp_replicas.remove(&id);
        // Finalize before waking the stream consumer — see `fail_request`.
        if let Some(t) = tracker {
            t.record_osl(0);
            t.finish_request();
        }
        Self::publish_unexported(export.as_ref());
        if let Some(stream) = stream {
            stream.fail(err);
            stream.mark_done();
        }
        true
    }

    /// Whether a whole prefill of `need` prompt tokens fits beside `backlog`
    /// already queued. One always fits when none is queued, so a prompt
    /// longer than the budget is served rather than shed forever.
    fn whole_prefill_fits(&self, backlog: usize, need: usize) -> bool {
        let budget = self.config.disagg.whole_prefill_budget_tokens;
        budget == 0 || backlog == 0 || backlog + need <= budget
    }

    fn whole_prefill_overload(&self, need: usize, backlog: usize) -> StreamError {
        StreamError::KvPressureOverloaded(format!(
            "a {need}-token whole prefill would pass the {}-token budget \
             ({backlog} queued)",
            self.config.disagg.whole_prefill_budget_tokens
        ))
    }

    /// Judge the whole requests drained this tick against the whole-prefill
    /// budget, in arrival order, ending those that do not fit.
    fn admit_whole_arrivals(&mut self) {
        let arrivals = self.requests.take_whole_arrivals();
        if arrivals.is_empty() || self.config.disagg.whole_prefill_budget_tokens == 0 {
            return;
        }
        let mut backlog = self.requests.whole_prefill_backlog(&arrivals);
        for id in arrivals {
            let Some(need) = self
                .requests
                .get_queued(id)
                .map(|req| req.prompt_tokens.len())
            else {
                continue;
            };
            if self.whole_prefill_fits(backlog, need) {
                backlog += need;
                continue;
            }
            let err = self.whole_prefill_overload(need, backlog);
            warn!(request_id = id.0, "shedding a request served whole: {err}");
            let reason = err.termination_reason();
            if self.drop_queued_request(id, err) {
                self.terminations.record(reason);
                engine_telemetry::metrics::record_disagg_whole_prefill_shed("served_whole");
            }
        }
    }

    /// Advance every waiting import, in arrival order: validate new handles,
    /// take the connector's outcomes, move landed imports into decode, and
    /// claim pages for planned ones while decode seats remain. Any import that
    /// cannot finish computes its prompt locally instead, so a transfer fault
    /// never fails a request.
    fn drive_imports(&mut self) {
        if self.imports.is_empty() && self.requests.import_count() == 0 {
            // Held exports settle only when the connector is polled, and an
            // export engine has no import to poll it and never parks while busy.
            let _poll = phase::PhaseScope::new(Phase::SchedImportsPoll);
            let _ = self.poll_import_transfers();
            return;
        }
        let now = self.clock.now();
        let queued = self.requests.import_ids();
        let span = phase::PhaseScope::new(Phase::SchedImportsPlan);
        self.plan_new_imports(&queued, now);
        drop(span);
        let span = phase::PhaseScope::new(Phase::SchedImportsPoll);
        self.take_import_outcomes(now);
        drop(span);
        let span = phase::PhaseScope::new(Phase::SchedImportsActivate);
        for &id in &queued {
            if self
                .imports
                .get(&id)
                .is_some_and(|state| state.phase == ImportPhase::Landed)
            {
                let tokens = self.imports.get(&id).map_or(0, |state| state.tokens);
                let activate_began = Instant::now();
                self.activate_landed_import(id, now);
                Self::note_slow_import("activate", id, tokens, activate_began);
            }
        }
        drop(span);
        let _span = phase::PhaseScope::new(Phase::SchedImportsAdmit);
        self.admit_planned_imports(&queued, now);
    }

    /// Log an import step that held the scheduler thread for
    /// [`SLOW_IMPORT_STEP`] or longer.
    fn note_slow_import(step: &str, id: RequestId, tokens: usize, started: Instant) {
        let took = started.elapsed();
        if took >= SLOW_IMPORT_STEP {
            info!(
                request_id = id.0,
                step,
                tokens,
                took_ms = took.as_secs_f64() * 1e3,
                "slow KV import step on the scheduler thread"
            );
        }
    }

    /// Validate the handle of every import not seen before.
    fn plan_new_imports(&mut self, queued: &[RequestId], now: Instant) {
        for &id in queued {
            if self.imports.contains_key(&id) {
                continue;
            }
            let Some((handle, tokens, images, grammar, arrived)) =
                self.requests.get_importing(id).map(|req| {
                    (
                        req.kv_import().map(|import| Arc::clone(&import.handle)),
                        req.prompt_tokens.to_vec(),
                        req.images.clone(),
                        req.grammar.clone(),
                        req.tracker
                            .as_ref()
                            .map_or(now, |tracker| tracker.request_received()),
                    )
                })
            else {
                continue;
            };
            // Starts an off-thread compile on a miss, so it overlaps the read.
            if let Some(grammar) = &grammar {
                let _ = self.grammar_ready(grammar);
            }
            let plan_started = Instant::now();
            let planned = handle
                .ok_or(KvTransferError::Unsupported)
                .and_then(|handle| self.unified_plan_import(id, &handle, &tokens, &images));
            Self::note_slow_import("plan", id, tokens.len(), plan_started);
            match planned {
                Ok(tokens) => {
                    self.imports.insert(
                        id,
                        ImportState {
                            phase: ImportPhase::Planned,
                            tokens,
                            reused: 0,
                            since: now,
                            arrived,
                            held_by: None,
                        },
                    );
                }
                Err(err) => {
                    if self.preclaimed_imports.remove(&id) {
                        self.drop_import_claim(id);
                    }
                    self.fall_back_import(id, &err);
                }
            }
        }
    }

    /// Progress the transfer connector and take the imports that finished.
    fn poll_import_transfers(&self) -> Vec<(RequestId, ImportOutcome)> {
        let started = Instant::now();
        let outcomes = self.unified_poll_transfers();
        let took = started.elapsed();
        // One poll serves every import, so it names no request.
        if took >= SLOW_IMPORT_STEP {
            info!(
                step = "poll",
                outcomes = outcomes.len(),
                imports = self.imports.len(),
                took_ms = took.as_secs_f64() * 1e3,
                "slow KV import step on the scheduler thread"
            );
        }
        outcomes
    }

    /// Give back what an import claimed before it started reading: the
    /// request's seat.
    pub(super) fn drop_import_claim(&mut self, id: RequestId) {
        self.unified_release(id, KvRelease::Cancel);
        self.dp_replicas.remove(&id);
    }

    fn abort_import_transfer(&self, id: RequestId) {
        self.unified_abort_import(id);
    }

    /// Apply what the transfer connector reports: a landing readies the import
    /// for decode, a failure sends it to a local prefill.
    fn take_import_outcomes(&mut self, now: Instant) {
        for (id, outcome) in self.poll_import_transfers() {
            let Some(state) = self.imports.get_mut(&id) else {
                continue;
            };
            match outcome {
                ImportOutcome::Landed => {
                    engine_telemetry::metrics::record_disagg_import_land(
                        now.duration_since(state.since).as_secs_f64() * 1e3,
                    );
                    state.phase = ImportPhase::Landed;
                    state.since = now;
                }
                ImportOutcome::Failed(err) => {
                    self.imports.remove(&id);
                    // The connector holds the pages until no transfer writes
                    // them; the local prefill claims fresh ones.
                    self.drop_import_claim(id);
                    self.fall_back_import(id, &err);
                }
            }
        }
    }

    /// Claim pages and start the transfer for planned imports, in arrival
    /// order, while decode seats remain; give up on any that waited too long.
    fn admit_planned_imports(&mut self, queued: &[RequestId], now: Instant) {
        // A seat per row that holds or will take one, imports past planning
        // included, so landing never pushes decode past the batch. A queued
        // prefill that has not started holds none: the policy admits it only
        // into a seat no import reserved.
        let busy = self.busy_decode_seats();
        let mut seats = self.config.max_batch_size.saturating_sub(busy);
        let admission_wait = self.config.disagg.admission_wait;
        let mut blocked = false;
        for &id in queued {
            let Some(state) = self.imports.get(&id).copied() else {
                continue;
            };
            if state.phase != ImportPhase::Planned {
                continue;
            }
            // Shedding gives an import past its wait one more try this pass,
            // so room freed in the step it ran out still takes it.
            let expired = now.duration_since(state.since) >= admission_wait;
            if expired && !self.config.disagg.import_shed {
                Self::note_import_expiry(&state);
                self.imports.remove(&id);
                self.abort_import_transfer(id);
                if self.preclaimed_imports.remove(&id) {
                    self.drop_import_claim(id);
                }
                self.fall_back_import(id, &KvTransferError::NoCapacity);
                continue;
            }
            // Arrival order: a later import never takes the pages an earlier
            // one is waiting for.
            let preclaimed = self.preclaimed_imports.contains(&id);
            if !preclaimed && (blocked || seats == 0) {
                let held_by = if blocked {
                    "head_of_line"
                } else {
                    "no_decode_seat"
                };
                engine_telemetry::metrics::record_disagg_import_refusal(None, held_by);
                if !blocked {
                    self.log_no_decode_seat(id, state.tokens);
                }
                self.hold_import(id, held_by);
                if expired {
                    self.shed_import(id, if blocked { "KV pages" } else { "decode seat" });
                }
                continue;
            }
            if self.requests.get_importing(id).is_none() {
                continue;
            }
            // Each replica's free seats and pages decide; one that cannot take
            // it may leave room on another.
            let start_began = Instant::now();
            let started = self.unified_start_import(id, state.tokens);
            Self::note_slow_import("start", id, state.tokens, start_began);
            match started {
                Ok((reused, reason)) => {
                    if !self.preclaimed_imports.remove(&id) {
                        seats -= 1;
                    }
                    engine_telemetry::metrics::record_disagg_import_queue_wait(
                        now.duration_since(state.arrived).as_secs_f64() * 1e3,
                    );
                    engine_telemetry::metrics::record_disagg_import_reuse_decision(reason);
                    self.imports.insert(
                        id,
                        ImportState {
                            phase: ImportPhase::Reading,
                            reused,
                            since: now,
                            ..state
                        },
                    );
                }
                Err(KvTransferError::NoCapacity) => {
                    blocked = true;
                    let check = self.unified.import_refusal.map(unified::ImportCheck::label);
                    self.hold_import(id, check.unwrap_or("no_capacity"));
                    if expired {
                        self.shed_import(id, "KV pages");
                    }
                }
                Err(err) => {
                    self.preclaimed_imports.remove(&id);
                    self.imports.remove(&id);
                    self.abort_import_transfer(id);
                    self.fall_back_import(id, &err);
                }
            }
        }
    }

    /// Log, at most once a second, what holds the decode seats while an import
    /// waits for one.
    fn log_no_decode_seat(&self, id: RequestId, tokens: usize) {
        let Some(suppressed) = self
            .refusal_log
            .admit("import_no_decode_seat", Instant::now())
        else {
            return;
        };
        let in_phase = |phase| self.imports.values().filter(|s| s.phase == phase).count();
        info!(
            target: "engine::kv",
            request_id = id.0,
            tokens,
            max_batch_size = self.config.max_batch_size,
            seated_requests = self.requests.seated_request_count(),
            grants = self.reservations.len(),
            preclaimed_imports = self.preclaimed_imports.len(),
            imports_planned = in_phase(ImportPhase::Planned),
            imports_reading = in_phase(ImportPhase::Reading),
            imports_landed = in_phase(ImportPhase::Landed),
            suppressed,
            "import held: no decode seat"
        );
    }

    /// Keep the cause an import was not started this pass, which its expiry
    /// is counted under.
    fn hold_import(&mut self, id: RequestId, held_by: &'static str) {
        if let Some(state) = self.imports.get_mut(&id) {
            state.held_by = Some(held_by);
        }
    }

    /// Count an import that waited out the admission wait, by what held it.
    fn note_import_expiry(state: &ImportState) {
        engine_telemetry::metrics::record_disagg_import_expiry(
            state.held_by.unwrap_or("never_held"),
        );
    }

    /// End an import that found no `what` within the admission wait with the
    /// overload the orchestrator answers 429.
    fn shed_import(&mut self, id: RequestId, what: &str) {
        if let Some(state) = self.imports.get(&id).copied() {
            Self::note_import_expiry(&state);
        }
        let wait = self.config.disagg.admission_wait.as_millis();
        self.fail_waiting_import(
            id,
            StreamError::KvPressureOverloaded(format!("no {what} for the import within {wait} ms")),
        );
    }

    /// Decode seats held by imports reading or landed, which join decode
    /// without passing the policy.
    fn reserved_import_seats(&self) -> usize {
        self.reservations.len()
            + self.preclaimed_imports.len()
            + self
                .imports
                .values()
                .filter(|state| state.phase != ImportPhase::Planned)
                .count()
    }

    /// Move a landed import into decode, once its grammar (if any) compiled.
    fn activate_landed_import(&mut self, id: RequestId, now: Instant) {
        let Some(state) = self.imports.get(&id).copied() else {
            return;
        };
        let Some((grammar, tracker)) = self
            .requests
            .get_importing(id)
            .map(|req| (req.grammar.clone(), req.tracker.clone()))
        else {
            return;
        };
        let mut claimed = None;
        // Without a cache nothing can be claimed or compiled: join decode, where
        // `ensure_grammar_constraint` fails the request as unavailable.
        if let Some(grammar) = &grammar
            && self.grammar_cache.is_some()
        {
            let mut readiness = self.grammar_ready(grammar);
            if readiness == Readiness::Ready {
                claimed = self.claim_grammar_session(grammar);
                if claimed.is_none() {
                    // Evicted since the check: ask again, which restarts the compile.
                    readiness = self.grammar_ready(grammar);
                    if readiness == Readiness::Ready {
                        claimed = self.claim_grammar_session(grammar);
                    }
                }
            }
            match readiness {
                Readiness::Ready if claimed.is_some() => {}
                Readiness::Ready | Readiness::Compiling => {
                    // `0` disables the bound, as it does for a queued request.
                    let timeout_secs = self.config.grammar_park_timeout_secs;
                    if timeout_secs == 0
                        || now.duration_since(state.since) < Duration::from_secs(timeout_secs)
                    {
                        return;
                    }
                    self.grammar_counters
                        .record_compile_failure(GrammarCompileFailureClass::Timeout);
                    self.fail_waiting_import(id, StreamError::GrammarCompileTimeout(timeout_secs));
                    return;
                }
                Readiness::Failed(error) => {
                    self.grammar_counters
                        .record_compile_failure(compile_failure_class(&error));
                    self.fail_waiting_import(id, grammar_stream_error(&error));
                    return;
                }
            }
        }
        self.imports.remove(&id);
        if !self.unified_commit_import(id, state.tokens) {
            // The pages are not the request's any more: compute locally.
            self.drop_import_claim(id);
            self.fall_back_import(id, &KvTransferError::NotResident);
            return;
        }
        if let Some(tracker) = tracker {
            tracker.record_cached_prompt_tokens(state.reused);
            tracker.record_imported_prompt_tokens(state.tokens - state.reused);
        }
        engine_telemetry::metrics::record_disagg_import_tokens(
            state.tokens - state.reused,
            state.reused,
        );
        self.requests.activate_import(id);
        if let Some((session, gate)) = claimed
            && let Some(grammar) = &grammar
        {
            self.register_grammar_constraint(id, grammar, session, gate);
        }
        engine_telemetry::metrics::record_disagg_import_outcome("landed");
        debug!(
            request_id = id.0,
            tokens = state.tokens,
            "imported KV landed; the request joins decode"
        );
    }

    /// Serve an import that cannot finish as an ordinary local prefill.
    fn fall_back_import(&mut self, id: RequestId, err: &KvTransferError) {
        let need = self
            .requests
            .get_importing(id)
            .map_or(0, |req| req.prompt_tokens.len());
        let backlog = self.requests.whole_prefill_backlog(&[]);
        if !self.whole_prefill_fits(backlog, need) {
            warn!(
                request_id = id.0,
                reason = err.label(),
                "KV import failed and the whole-prefill budget is spent: {err}"
            );
            engine_telemetry::metrics::record_disagg_whole_prefill_shed("import_fallback");
            self.fail_waiting_import(id, self.whole_prefill_overload(need, backlog));
            return;
        }
        engine_telemetry::metrics::record_disagg_import_outcome(err.label());
        warn!(
            request_id = id.0,
            reason = err.label(),
            "KV import failed, computing the prompt locally: {err}"
        );
        if self.requests.fall_back_import(id) {
            let now = self.clock.now();
            self.requests
                .state_mut(id)
                .expect("fallen-back import")
                .import_fallback_at = Some(now);
        }
    }

    /// Fail a request still waiting on its import (landed or not): give the
    /// transfer and the pages back, and end its stream with `err`.
    fn fail_waiting_import(&mut self, id: RequestId, err: StreamError) {
        warn!(request_id = id.0, "terminating importing request: {err}");
        engine_telemetry::metrics::record_disagg_import_outcome(match err {
            StreamError::Cancelled => "cancelled",
            StreamError::KvPressureOverloaded(_) => "shed",
            _ => "failed_request",
        });
        if self.imports.remove(&id).is_some() {
            self.preclaimed_imports.remove(&id);
            self.abort_import_transfer(id);
            self.drop_import_claim(id);
        }
        let Some((stream, tracker)) = self.requests.remove_from_import_queue(id) else {
            return;
        };
        if let Some(t) = tracker {
            t.record_osl(0);
            t.finish_request();
        }
        if let Some(stream) = stream {
            self.terminations.record(err.termination_reason());
            // A waiting import has delivered nothing.
            if matches!(err, StreamError::Cancelled) {
                engine_telemetry::metrics::record_cancelled_before_first_token(
                    engine_telemetry::metrics::RequestOrigin::Import,
                );
            }
            stream.fail(err);
            stream.mark_done();
        }
    }

    /// Whether an import transfer or a side-stream cross-replica copy is in
    /// flight, so an idle driver polls for its landing at a short interval
    /// (the poll interval is on the waiting request's TTFT).
    fn imports_in_flight(&self) -> bool {
        (self
            .imports
            .values()
            .any(|state| state.phase == ImportPhase::Reading)
            && self.unified_imports_in_flight())
            || self.unified_peer_copies_in_flight()
    }

    /// Hold the pages of `id`'s export for a reader and publish the handle on
    /// its export slot, or publish why there is none. Must run before the
    /// stream completes (the service reads the slot once it has) and while
    /// the request still owns its pages (the release that follows hands the
    /// transfer connector its hold).
    fn publish_export(&self, id: RequestId, clean: bool) {
        let Some((export, tokens, images)) = self.requests.get(id).and_then(|req| {
            req.kv_export().map(|export| {
                (
                    Arc::clone(export),
                    req.prompt_tokens.to_vec(),
                    req.images.clone(),
                )
            })
        }) else {
            return;
        };
        let result = if clean {
            self.unified_export_handle(id, &tokens, export.lease, &images)
        } else {
            Err(KvTransferError::Cancelled)
        };
        if let Err(err) = &result {
            warn!(
                request_id = id.0,
                reason = err.label(),
                "KV export failed: {err}"
            );
        }
        export.publish(result);
    }

    /// Publish that an export ends without a handle, for the paths that end
    /// its stream before any release reaches [`Self::publish_export`]: the
    /// slot must be set before the stream signals. A later publish is a no-op.
    fn publish_unexported(export: Option<&Arc<KvExport>>) {
        if let Some(export) = export {
            export.publish(Err(KvTransferError::Cancelled));
        }
    }

    /// Drain and apply pending cancellations (DISTINF-199). Loop-thread only.
    /// Called inside `construct_batch`, after `drain_incoming`, so a cancel is
    /// caught wherever the request now lives and a cancelled in-flight row
    /// terminates on the forward already launched for it rather than getting
    /// another. Idempotent.
    ///
    /// Safe before the incoming queue is drained: `submit` enqueues a request
    /// before its stream exists, so a cancel cannot outrun its own request.
    fn process_cancellations(&mut self) {
        for id in self.request_mgr.drain_cancellations() {
            self.cancel_request(id);
        }
    }

    /// Cancel one request wherever it currently lives. Safe under overlap: an
    /// EXECUTED request is never released based on `in_flight` absence — it is
    /// flagged `cancelled` and released through its own next retirement via the
    /// normal termination path (see the `req.cancelled` termination checks).
    /// Only never-executed queued requests are removed synchronously.
    fn cancel_request(&mut self, id: RequestId) {
        if self.preclaimed_imports.remove(&id) || self.reservations.remove(&id).is_some() {
            self.drop_import_claim(id);
        }
        // Incoming: not yet admitted, holds no GPU resources.
        if let Some(req) = self.request_mgr.remove_from_incoming(id) {
            // The request is off the manager now, so the grammar flag has to
            // ride in from here or the outcome partition loses it entirely.
            let ctx = GrammarFinish {
                has_grammar: req.grammar.is_some(),
                cancelled: true,
            };
            self.finish_grammar_request(id, Some(&StreamError::Cancelled), ctx);
            if let Some(t) = &req.tracker {
                t.record_osl(req.generated_tokens.len());
                t.finish_request();
            }
            Self::publish_unexported(req.kv_export());
            if let Some(s) = &req.stream {
                s.fail(StreamError::Cancelled);
                s.mark_done();
                // Count only stream-backed cancellations: a request with no
                // stream is not a stream termination (DISTINF-200).
                self.terminations.record(StreamTerminationReason::Cancelled);
                engine_telemetry::metrics::record_cancelled_before_first_token(
                    crate::request_manager::request_origin(&req),
                );
            }
            return;
        }
        // Active (in-flight OR idle): flag it and fail its stream now. The
        // termination checks retire it at its next forward through the normal
        // release path — no early GPU-resource release. A cancelled in-flight
        // row is excluded from overlap re-inclusion (see the snapshot retain),
        // so it is never re-dispatched; an idle request takes one more forward,
        // then terminates. Safe-quiesce only: immediate in-flight KV reclaim is
        // deferred (needs per-request outstanding-forward accounting).
        let outcome = self.requests.get_mut(id).map(|req| {
            // A cancelled active request lingers in `active_requests` until its
            // own retirement, so a repeated cancel would land here again. Only
            // the false->true transition is a real termination event; gate the
            // stream-fail and the counter on it so one request counts once.
            let newly_cancelled = !req.cancelled;
            req.cancelled = true;
            (
                newly_cancelled,
                req.stream.clone(),
                req.tracker.clone(),
                req.generated_tokens.len(),
                req.kv_export().cloned(),
                (req.streamed_count == 0).then(|| crate::request_manager::request_origin(req)),
            )
        });
        if let Some((newly_cancelled, stream, tracker, osl, export, tokenless)) = outcome {
            if newly_cancelled {
                // Finalize the tracker BEFORE signaling the stream, matching the
                // ordering `finish_sequence_with_error` documents. Failing the
                // stream unblocks the service's deferred-metrics drain, which
                // must not observe an unfinalized tracker (no duration/TPOT).
                if let Some(t) = &tracker {
                    t.record_osl(osl);
                    t.finish_request();
                }
                // Its retirement publishes too late: the stream fails now.
                Self::publish_unexported(export.as_ref());
                if let Some(s) = &stream {
                    s.fail(StreamError::Cancelled);
                    // Stream-backed cancellations only (see incoming branch).
                    self.terminations.record(StreamTerminationReason::Cancelled);
                    if let Some(origin) = tokenless {
                        engine_telemetry::metrics::record_cancelled_before_first_token(origin);
                    }
                }
            }
            return;
        }
        // Prefill queue (waiting; incl. grammar-parked and recycled chunked
        // prefill, which may already hold KV pages + an overlap slot).
        self.cancel_prefill_queued(
            id,
            StreamError::Cancelled,
            StreamTerminationReason::Cancelled,
        );
        // Import queue: no forward ever ran, so it goes now, its pages held
        // by the connector until no transfer writes them.
        if self.requests.get_importing(id).is_some() {
            self.fail_waiting_import(id, StreamError::Cancelled);
        }
        // Otherwise terminal/unknown → no-op (idempotent).
    }

    /// End a request still waiting in the prefill queue: fail its stream with
    /// `err` and count the termination as `reason`. Unlike
    /// [`Self::reject_prefill_request`] (whose contract is "never admitted /
    /// no KV"), a recycled chunked prefill here may hold KV pages and an
    /// overlap slot, so release both when present. Records OSL from any tokens
    /// already generated (a preempted-recompute request carries output).
    ///
    /// `reason` is passed rather than derived from `err`, because one error
    /// ends rows for different reasons: a client cancel passes
    /// `(Cancelled, Cancelled)`.
    pub(super) fn cancel_prefill_queued(
        &mut self,
        id: RequestId,
        err: StreamError,
        reason: StreamTerminationReason,
    ) {
        let Some((osl, has_grammar, export, recompute_stamp, tokenless)) =
            self.requests.get_queued(id).map(|req| {
                (
                    req.generated_tokens.len(),
                    req.grammar.is_some(),
                    req.kv_export().cloned(),
                    req.preempted_at,
                    (req.streamed_count == 0).then(|| crate::request_manager::request_origin(req)),
                )
            })
        else {
            return; // not in the prefill queue
        };
        // A cancelled request never completed: drop it without a terminal
        // delivery.
        let Some((stream, tracker)) = self.requests.remove_from_prefill_queue(id) else {
            return;
        };
        // A waiting prefill request has no in-flight forward, so releasing its
        // KV/slot now is safe. Unconditional: a preempted request is unseated
        // but keeps its arrival order, which only the release drops.
        self.unified_release(id, KvRelease::Cancel);
        // Forget its prefix record (watches, and the tier lookup, which
        // aborts if still out); a record left behind is a leak the next
        // refresh asserts on.
        self.unified_forget_queued(id);
        // Grammar-parked requests wait here on an off-thread compile, so this
        // is the cancel path most of the constrained traffic leaves through.
        let client_cancel = matches!(err, StreamError::Cancelled);
        let ctx = GrammarFinish {
            has_grammar,
            cancelled: client_cancel,
        };
        self.finish_grammar_request(id, Some(&err), ctx);
        self.clear_grammar_state(id);
        self.dp_replicas.remove(&id);
        self.release_vision_refs(id);
        if let Some(t) = tracker {
            t.record_osl(osl);
            t.finish_request();
        }
        Self::publish_unexported(export.as_ref());
        extend_oom::end_recompute_wait(
            recompute_stamp,
            if reason == StreamTerminationReason::KvRecomputeDeadline {
                engine_telemetry::metrics::RecomputeWaitOutcome::Deadline
            } else {
                engine_telemetry::metrics::RecomputeWaitOutcome::Cancelled
            },
        );
        if let Some(stream) = stream {
            stream.fail(err);
            stream.mark_done();
            // Stream-backed cancellations only (see the incoming branch).
            self.terminations.record(reason);
            if let (true, Some(origin)) = (client_cancel, tokenless) {
                engine_telemetry::metrics::record_cancelled_before_first_token(origin);
            }
        }
    }

    /// Compute and apply grammar masks for the `Enforcing` constraints among
    /// `candidate_ids`, writing each mask onto its sequence in `batch`.
    ///
    /// Mask computation over the independent per-request matchers runs in
    /// parallel on [`Self::grammar_mask_pool`] from two enforcing rows on;
    /// a lone one (or no pool) runs inline.
    ///
    /// Suspended constraints and unconstrained sequences are skipped (their
    /// `token_mask` stays `None`). A request whose grammar can go no further
    /// leaves `batch`: an accepting state finishes it via
    /// [`Self::complete_request`], anything else fails it via
    /// [`Self::fail_request`]. Other sequences are unaffected.
    fn apply_grammar_masks(&mut self, batch: &mut ReadyBatch, candidate_ids: &[RequestId]) {
        // Grammar-free traffic must not pay for this pass: it builds two sets
        // sized by the batch.
        if self.grammar_constraints.is_empty() {
            return;
        }
        phase!(Phase::SchedGrammarMask);
        let cand: HashSet<RequestId> = candidate_ids.iter().copied().collect();

        // Scope the `grammar_constraints` borrow so it ends before we touch
        // `self` again below. `grammar_mask_pool` is a disjoint field, so
        // binding it first keeps the borrow checker happy while `work`
        // mutably borrows `grammar_constraints`.
        let results: Vec<(RequestId, MaskOutcome, Duration)> = {
            let pool = self.grammar_mask_pool.as_ref();
            let mut work: Vec<(RequestId, &mut GrammarConstraint)> = self
                .grammar_constraints
                .iter_mut()
                .filter(|(id, c)| cand.contains(*id) && c.state == GateState::Enforcing)
                .map(|(id, c)| (*id, c))
                .collect();
            let timed = |(id, c): &mut (RequestId, &mut GrammarConstraint)| {
                let filled = timed_fill(&mut c.session, 0, c.grammar_size);
                c.fill_cost = filled.took;
                (*id, filled.outcome, filled.took)
            };

            match pool {
                Some(pool) if work.len() >= 2 => fan_out(pool, &mut work, timed),
                _ => work.iter_mut().map(timed).collect(),
            }
        };

        if results.is_empty() {
            return;
        }
        if let Some((id, timing)) = results
            .iter()
            .map(|(id, _, took)| (*id, MaskTiming::live(*took)))
            .max_by_key(|(_, t)| t.total)
            .filter(|(_, t)| t.is_slow())
            && let Some(c) = self.grammar_constraints.get(&id)
        {
            log_slow_grammar_mask(&self.slow_mask_log, id, c, &timing);
        }
        let pos: HashMap<RequestId, usize> = batch
            .sequences
            .iter()
            .enumerate()
            .map(|(i, s)| (s.id, i))
            .collect();
        // `None` = the grammar completed, `Some(msg)` = enforcement failed. Both
        // leave the batch; only the second reaches the client as an error.
        let mut terminal: Vec<(RequestId, Option<String>)> = Vec::new();
        let mut masked_rows = 0u64;
        for (id, outcome, _) in results {
            match outcome {
                MaskOutcome::Mask(m) => {
                    // The spec walk's position 0 is this same state.
                    if let Some(c) = self.grammar_constraints.get_mut(&id) {
                        c.live_mask = Some(m.clone());
                        c.live_mask_epoch = self.mask_epoch;
                    }
                    if let Some(&i) = pos.get(&id) {
                        batch.sequences[i].token_mask = Some(m);
                        masked_rows += 1;
                        if let Some(c) = self.grammar_constraints.get_mut(&id) {
                            c.masked_steps += 1;
                        }
                    }
                }
                MaskOutcome::Complete
                    if self
                        .grammar_constraints
                        .get(&id)
                        .is_some_and(|c| c.ignore_eos) =>
                {
                    self.release_completed_grammar(id);
                }
                MaskOutcome::Complete => terminal.push((id, None)),
                MaskOutcome::Failed(msg) => terminal.push((id, Some(msg))),
            }
        }
        self.grammar_counters.record_masked_rows(masked_rows);
        if terminal.is_empty() {
            return;
        }
        let mut removed: HashSet<RequestId> = HashSet::new();
        for (id, failure) in terminal {
            if failure.is_none() {
                self.grammar_completed.insert(id);
            }
            match failure {
                Some(msg) => {
                    self.count_grammar_enforcement_failure(
                        id,
                        GrammarFailureStage::MaskCompute,
                        GrammarFailurePosition::None,
                    );
                    self.fail_request(id, StreamError::GrammarEnforcementFailed(msg));
                }
                None => self.complete_request(id),
            }
            removed.insert(id);
        }
        batch.sequences.retain(|s| !removed.contains(&s.id));
    }

    /// Record how one grammar-carrying request ended, and emit the single line
    /// that says a constrained request worked — without it a healthy
    /// deployment is silent, which reads the same as no grammar traffic.
    /// Call from every terminal path before the constraint is dropped.
    fn finish_grammar_request(
        &mut self,
        id: RequestId,
        err: Option<&StreamError>,
        ctx: GrammarFinish,
    ) {
        let completed = self.grammar_completed.remove(&id);
        if !ctx.has_grammar && !completed {
            return;
        }
        // The backend got a placeholder id when the model declares none, so
        // "the mask still allows EOS" would ask about a token the model never
        // emits.
        let eos_declared = !self.grammar_stop_tokens.is_empty();
        // No `rejected` arm: a request whose grammar never compiled is counted by
        // `reject_prefill_request` and never reaches a terminal path.
        let outcome = match err {
            Some(StreamError::GrammarEnforcementFailed(_)) => {
                GrammarRequestOutcome::EnforcementFailed
            }
            Some(_) => GrammarRequestOutcome::Aborted,
            // A cancelled request retires error-free through `finish_sequence`,
            // so without this the probe below files a client disconnect as a
            // verdict on the schema.
            None if ctx.cancelled => GrammarRequestOutcome::Aborted,
            // Proved complete by a mask pass; the probe below needs an EOS the
            // model may not declare.
            None if completed => GrammarRequestOutcome::Satisfied,
            None => match self.grammar_constraints.get_mut(&id) {
                None => GrammarRequestOutcome::Aborted,
                Some(c) if c.state == GateState::Suspended => GrammarRequestOutcome::NeverEnforced,
                Some(c) if !eos_declared => {
                    if c.ignore_eos && constraint_is_spent(&mut c.session, c.grammar_size) {
                        GrammarRequestOutcome::Satisfied
                    } else {
                        GrammarRequestOutcome::Aborted
                    }
                }
                // `terminated` follows stop-token handling: a stop token named
                // as a structural grammar edge may complete the root without
                // setting it. First check termination and EOS allowance, then
                // ask the backend's separate root-completion query.
                Some(c) => {
                    let terminated = c.session.fill();
                    if c.session.error().is_some() {
                        // A faulted fill clears the mask to disallow-all, so
                        // reading it would file an engine fault as a client-side
                        // truncation.
                        GrammarRequestOutcome::Aborted
                    } else if terminated
                        || self
                            .grammar_stop_tokens
                            .iter()
                            .any(|&e| c.session.mask().is_allowed(TokenId(e)))
                    {
                        GrammarRequestOutcome::Satisfied
                    } else {
                        match c.session.is_complete_without_stop_token() {
                            Ok(true) => GrammarRequestOutcome::Satisfied,
                            Ok(false) => GrammarRequestOutcome::Unsatisfied,
                            Err(error) => {
                                warn!(
                                    request_id = id.0,
                                    %error,
                                    "grammar: completion query failed"
                                );
                                GrammarRequestOutcome::Aborted
                            }
                        }
                    }
                }
            },
        };
        let (grammar_id, masked_steps) = self
            .grammar_constraints
            .get(&id)
            .map_or((0, 0), |c| (c.grammar_id, c.masked_steps));
        self.grammar_counters.record_request_outcome(outcome);
        info!(
            request_id = id.0,
            grammar_id,
            masked_steps,
            outcome = outcome.label(),
            "grammar request finished"
        );
    }

    /// Count one grammar-enforcement failure that tears down through
    /// [`Self::fail_request`], which records the matching termination reason.
    fn count_grammar_enforcement_failure(
        &mut self,
        id: RequestId,
        stage: GrammarFailureStage,
        position: GrammarFailurePosition,
    ) {
        // Labelled like the metric so a failure is greppable and joins to the
        // request's other grammar lines on `grammar_id`.
        let grammar_id = self
            .grammar_constraints
            .get(&id)
            .map_or(0, |c| c.grammar_id);
        warn!(
            request_id = id.0,
            grammar_id,
            stage = stage.label(),
            position = position.label(),
            "grammar enforcement failed"
        );
        self.grammar_counters
            .record_enforcement_failure(stage, position);
    }

    /// Advance the gating FSM and grammar matcher with one sampled token.
    ///
    /// While enforcing, every token is fed to the matcher. While suspended,
    /// tokens are free-form: a trigger token activates enforcement and is
    /// itself the first token fed; a suspend delimiter activates
    /// enforcement without being fed, but only when no trigger list is
    /// present. With both lists set (auto tool choice with thinking) the
    /// suspend delimiter merely ends the reasoning region — generation
    /// stays free and only a trigger token enforces, matching MAX's
    /// `GrammarEnforcementState`. Returns a failure message when the
    /// grammar rejects the token; no-op without a constraint.
    fn advance_grammar_state(&mut self, id: RequestId, tok: i64) -> Option<String> {
        let constraint = self.grammar_constraints.get_mut(&id)?;
        let failure = advance_constraint(constraint, tok);
        // The regular mask pass handles completion before sampling. Only an
        // unmasked speculative suffix can try a token against a spent matcher.
        if failure.is_some()
            && constraint.ignore_eos
            && constraint.state == GateState::Enforcing
            && constraint_is_spent(&mut constraint.session, constraint.grammar_size)
        {
            self.release_completed_grammar(id);
            return None;
        }
        failure
    }

    fn clear_grammar_state(&mut self, id: RequestId) {
        self.grammar_constraints.remove(&id);
        self.grammar_evicted_since.remove(&id);
        self.unmasked_discard.remove(&id);
    }

    /// Stop enforcing a grammar that completed under `ignore_eos`: the request
    /// runs on, unconstrained, to `max_new_tokens`. The request's grammar goes
    /// too, or decode would rebuild the constraint from the start.
    fn release_completed_grammar(&mut self, id: RequestId) {
        self.grammar_completed.insert(id);
        self.clear_grammar_state(id);
        if let Some(req) = self.requests.get_mut(id) {
            req.grammar = None;
        }
    }

    /// Whether `id` sits out the next step: a step of its that ran without
    /// its gated masks still has to be dropped.
    fn awaits_discarded_step(&self, id: RequestId) -> bool {
        self.unmasked_discard.contains_key(&id)
    }

    /// Whether request `id` has a watermark: state that only its committed
    /// tokens can rebuild, once a step whose tokens are dropped advanced it.
    fn is_watermarked(&self, id: RequestId) -> bool {
        (self.requests.get(id)).is_some_and(|req| req.watermark.is_some())
    }

    /// A dropped plain decode step was fed the row's last committed token,
    /// which stands. Its KV and any recurrent state it advanced are kept:
    /// feeding that token again would advance a recurrent state over it
    /// twice. A spec verify step was fed past the window, so nothing of it
    /// is kept.
    fn keep_dropped_steps_context(&mut self, seq: &SequenceInfo) {
        let fed = seq.active_tokens.len();
        let kept = self.requests.get_mut(seq.id).map(|req| {
            if !req.needs_prefill() {
                req.mark_tail_computed(fed);
            }
        });
        if kept.is_some() {
            self.unified_commit_row(seq.id);
        }
    }

    /// Whether row `id` of the retiring `forward` is a step to be dropped.
    /// Answers once: the mark goes with the step.
    fn takes_discarded_step(&mut self, id: RequestId, forward: u64) -> bool {
        let discarded = self.unmasked_discard.get(&id) == Some(&forward);
        if discarded {
            self.unmasked_discard.remove(&id);
        }
        discarded
    }

    /// Process execution results: advance request state, check EOS,
    /// release completed requests.
    #[allow(clippy::too_many_lines)] // one linear pass over batch results
    pub fn advance(&mut self, result: &ExecutionResult) {
        phase!(Phase::SchedAdvance);
        assert_eq!(
            result.sampled_tokens.len(),
            result.batch.sequences.len(),
            "token count mismatch: {} sampled rows vs {} sequences",
            result.sampled_tokens.len(),
            result.batch.sequences.len(),
        );

        // Flush GPU-resource releases deferred by the PREVIOUS overlap step:
        // its in-flight forward has now retired (this `advance` follows that
        // step's `retire`), so the terminated request's KV pages / slot are
        // finally safe to free and reuse.
        self.flush_deferred_kv_releases();
        // The forward whose retirement this advance commits; it and every
        // earlier one no longer reads anything.
        self.unified.forward = Some(result.batch.batch_id);
        self.unified.retired(result.batch.batch_id);

        self.clear_in_flight_for_result(result);
        let late_masks =
            (result.batch.grammar_mask_gate.as_ref()).and_then(|gate| gate.take_published());
        // A gated step that sampled before its masks were published sampled its
        // decode grammar rows unmasked, whichever side gave up on the masks.
        if late_masks.is_none() && result.batch.grammar_mask_gate.is_some() {
            match self.pending_masks.take() {
                Some(pending) if pending.batch_id == result.batch.batch_id => {
                    self.abandon_pending(&pending);
                }
                other => {
                    self.pending_masks = other;
                    for seq in &result.batch.sequences {
                        if self.samples_under_grammar(seq) {
                            self.unmasked_discard
                                .entry(seq.id)
                                .or_insert(result.batch.batch_id);
                        }
                    }
                }
            }
        }
        let spec_attempted = result.batch.spec_draft_tokens.is_some();
        self.check_spec_flow_back(result);

        // Terminations this step, for `max.batch.terminated_reqs`.
        let mut terminated_this_step: usize = 0;
        // Rows whose request left the active set after dispatch (ended, or
        // preempted to recompute), or whose step ran without its gated masks;
        // advance drops their tokens, so they are not acceptance either.
        let mut overrun_rows: SmallVec<[usize; 4]> = SmallVec::new();
        for (i, seq) in result.batch.sequences.iter().enumerate() {
            if self.takes_discarded_step(seq.id, result.batch.batch_id) {
                if seq.is_prefilling || self.is_watermarked(seq.id) {
                    // Replay the prompt to resample its first token or rebuild
                    // a watermark the device advanced past discarded tokens.
                    self.unified_preempt_for_recompute(seq.id);
                } else if self.config.speculation.enabled {
                    // The step wrote its next proposal's distributions over the
                    // last one's; its matching drafts must survive the discard.
                    if self.requests.get(seq.id).is_some() {
                        self.refresh_spec_state_after_advance(result, i, seq);
                    }
                } else {
                    self.keep_dropped_steps_context(seq);
                }
                overrun_rows.push(i);
                continue;
            }

            let Some(lifecycle) = self
                .requests
                .get_mut(seq.id)
                .map(|req| req_snapshot_for_advance(req))
            else {
                // EOS-overrun discard: this request terminated (EOS / max
                // tokens) in an earlier overlapped step's advance() while its
                // next token was already in flight, or its grammar ended or
                // failed when this step's masks were published. The extra
                // token is discarded — the request is gone. In synchronous
                // mode only publication ends a row before its commit, and it
                // leaves the row a fail-closed mask.
                let closed_at_publication = (late_masks.as_ref())
                    .and_then(|masks| masks.get(i))
                    .is_some_and(|row| {
                        !row.is_empty() && row.iter().all(|m| m.as_ref().is_some_and(Vec::is_empty))
                    });
                assert!(
                    self.overlap_active || closed_at_publication,
                    "request {} not found in advance (synchronous mode: this is a bug)",
                    seq.id.0
                );
                overrun_rows.push(i);
                continue;
            };

            if let Some((_, error)) = result.request_errors.iter().find(|(id, _)| *id == seq.id) {
                self.terminate_with(
                    seq.id,
                    lifecycle.stream.as_ref(),
                    error.clone(),
                    result.batch.spec_plan,
                );
                terminated_this_step += 1;
                continue;
            }
            let tokens = &result.sampled_tokens[i];
            // A label-scoring step samples no token: its retire published the
            // scores of each row whose prompt it ends. A block-diffusion
            // prompt chunk that leaves prompt tokens denoises no canvas.
            if tokens.is_empty() {
                if matches!(
                    self.advance_unsampled_prompt(seq, &lifecycle),
                    AdvanceOutcome::Terminated
                ) {
                    terminated_this_step += 1;
                    self.finish_sequence(seq.id, lifecycle.stream.as_ref());
                } else {
                    self.unified_commit_row(seq.id);
                }
                continue;
            }

            // A bonus sampled past a completed grammar would fail the host
            // matcher at its accepting state, so it is dropped unstreamed. It
            // is drawn from a fully masked row, which spans the whole logit
            // width, so cut it before the vocabulary check below.
            let completion_boundary = if seq.is_prefilling {
                None
            } else {
                spec_completion_boundary(late_masks.as_ref(), i, tokens.len())
            };
            let tokens = completion_boundary.map_or(&tokens[..], |boundary| &tokens[..boundary]);

            // Bounded by the sampleable range, not the logit width: an id in
            // the lm_head padding tail decodes to nothing, so streaming it
            // would stall the client silently. Every sampler path already
            // excludes the tail; this crossing fails loudly if one slips.
            let ids = match streamable_ids(tokens, self.decoder.sampleable_vocab) {
                Ok(ids) => ids,
                Err(why) => {
                    self.terminate_with(
                        seq.id,
                        lifecycle.stream.as_ref(),
                        StreamError::NumericalError(why.to_string()),
                        result.batch.spec_plan,
                    );
                    terminated_this_step += 1;
                    continue;
                }
            };

            // Tokens the device consumed in this step's window: every sampled
            // token but the last is fed as an input. A window the advance
            // cuts short (a stop token, the output cap) leaves the
            // recurrent state past the committed tokens.
            let sampled = result.sampled_tokens[i].len();
            let generated_before = if seq.is_prefilling || sampled < 2 {
                None
            } else {
                self.requests.get(seq.id).map(|r| r.generated_tokens.len())
            };
            let outcome = if self.config.block_diffusion.is_some() {
                // A block-diffusion row returns its whole accepted canvas:
                // every token is appended (EOS/max/capacity checked per
                // token), and the canvas stays the row's uncomputed tail so
                // the next step's encoder forward commits it.
                self.advance_block_diffusion_sequence(seq, &ids, &lifecycle)
            } else if seq.is_prefilling {
                self.advance_prefill_sequence(seq, &ids, &lifecycle)
            } else {
                let grammar_completed = completion_boundary.is_some();
                let window_masks = late_masks
                    .as_ref()
                    .and_then(|m| m.get(i))
                    .map(Vec::as_slice);
                let outcome = self.advance_decode_sequence(seq, &ids, window_masks, &lifecycle);
                if grammar_completed && matches!(outcome, AdvanceOutcome::Active) {
                    self.grammar_completed.insert(seq.id);
                    if let Some(t) = self
                        .requests
                        .get(seq.id)
                        .and_then(|req| req.tracker.as_ref())
                    {
                        t.record_finish_reason(RequestFinishReason::Stop);
                    }
                    AdvanceOutcome::Terminated
                } else {
                    outcome
                }
            };

            // A speculative window arrives together. Observe it before
            // terminal handling removes the request.
            if lifecycle.stream.is_some()
                && let Some(req) = self.requests.get(seq.id)
                && let Some(tracker) = &req.tracker
                && let Some(ms) = tracker.record_streamed_chunk(req.streamed_count)
            {
                engine_telemetry::metrics::record_request_itl_ms(ms);
            }

            // The calibrator learns from the stored pair before the refresh
            // overwrites the scores.
            if matches!(outcome, AdvanceOutcome::Active | AdvanceOutcome::Terminated)
                && self.spec_calibrator.is_some()
                && spec_attempted
                && !seq.is_prefilling
                && let Some(lengths) = &result.spec_verify_lengths
                && let Some(&row_verified) = lengths.get(i)
            {
                let k = self.config.speculation.k;
                if let Some(scores) = self
                    .requests
                    .state(seq.id)
                    .and_then(|s| s.spec.as_ref())
                    .and_then(|state| state.confidence_scores.as_ref())
                    .filter(|scores| scores.len() == k)
                {
                    self.spec_observation.scores.extend_from_slice(scores);
                    self.spec_observation.accepted.push(
                        u32::try_from(Self::accepted_draft_count(&result.sampled_tokens[i]))
                            .unwrap_or(u32::MAX),
                    );
                    self.spec_observation.verified.push(row_verified);
                }
            }

            match outcome {
                AdvanceOutcome::Recycled => self.unified_commit_row(seq.id),
                AdvanceOutcome::Recompute => self.unified_preempt_for_recompute(seq.id),
                AdvanceOutcome::Terminated => {
                    terminated_this_step += 1;
                    if let Some(before) = generated_before {
                        let kept = self
                            .requests
                            .get(seq.id)
                            .map(|r| r.generated_tokens.len())
                            .map_or(0, |after| after.saturating_sub(before));
                        if kept < sampled {
                            // Sampled token `j` sits one past the pre-step
                            // committed depth plus `j`, and every one but the
                            // bonus was an input: the state consumed
                            // `sampled[..sampled - 1]`, the commit holds
                            // `sampled[..kept - 1]`. A stop token accepted as a
                            // draft leaves just that token past the commit.
                            let extra: SmallVec<[u32; 8]> = if kept == 0 {
                                SmallVec::new()
                            } else {
                                ids.get(kept - 1..sampled - 1)
                                    .map(|t| {
                                        t.iter().filter_map(|&id| u32::try_from(id).ok()).collect()
                                    })
                                    .unwrap_or_default()
                            };
                            self.unified_consumed_past_commit(seq.id, &extra);
                        }
                    }
                    self.finish_sequence(seq.id, lifecycle.stream.as_ref());
                }
                AdvanceOutcome::GrammarFailed { detail, position } => {
                    // A grammar matcher rejected the sampled token: the
                    // sequence must never continue unconstrained.
                    self.count_grammar_enforcement_failure(
                        seq.id,
                        GrammarFailureStage::TokenRejected,
                        position,
                    );
                    terminated_this_step += 1;
                    self.terminate_with(
                        seq.id,
                        lifecycle.stream.as_ref(),
                        StreamError::GrammarEnforcementFailed(detail),
                        result.batch.spec_plan,
                    );
                }
                AdvanceOutcome::StreamFailed(err) => {
                    // Explicit error beats a silent gap in the stream.
                    self.terminate_with(
                        seq.id,
                        lifecycle.stream.as_ref(),
                        err,
                        result.batch.spec_plan,
                    );
                    terminated_this_step += 1;
                }
                AdvanceOutcome::Active => {
                    // The forward retired: its full pages publish and its
                    // recurrent rungs retire.
                    self.unified_commit_row(seq.id);
                    self.refresh_spec_state_after_advance(result, i, seq);
                }
            }
        }

        // The graph's own per-row lengths are what ran, not the plan width;
        // prefill, padding, and overrun rows verify nothing and are skipped.
        if self.adaptive_width.is_some()
            && matches!(result.batch.spec_plan, SpecStepPlan::Verify { .. })
            && let Some(lengths) = &result.spec_verify_lengths
        {
            let mut sum = 0_u32;
            let mut rows = 0_u32;
            for (i, seq) in result.batch.sequences.iter().enumerate() {
                if overrun_rows.contains(&i)
                    || seq.is_prefilling
                    || result
                        .batch
                        .spec_placeholder_rows
                        .get(i)
                        .copied()
                        .unwrap_or(false)
                {
                    continue;
                }
                let Some(&len) = lengths.get(i) else {
                    continue;
                };
                engine_telemetry::metrics::record_spec_row_verify_length(u64::from(len));
                sum = sum.saturating_add(len);
                rows += 1;
            }
            if rows > 0 {
                let width = f64::from(sum) / f64::from(rows);
                engine_telemetry::metrics::record_spec_executed_verify_width(width);
            }
        }

        if let Some(calibrator) = &mut self.spec_calibrator
            && self.config.speculation.per_row_verify
            && !self.spec_observation.accepted.is_empty()
        {
            calibrator.observe(&crate::spec_calibrator::Observation {
                scores: &self.spec_observation.scores,
                accepted: &self.spec_observation.accepted,
                verified: &self.spec_observation.verified,
            });
        }
        self.spec_observation.scores.clear();
        self.spec_observation.accepted.clear();
        self.spec_observation.verified.clear();

        // Record acceptance. A committed spec row's sampled tokens are
        // `num_accepted + 1`, so `len - 1` is the accepted-draft count per row,
        // summed across the batch. A mixed batch counts only when it verified,
        // and only through its decode rows: prompt rows' MAGIC drafts are never
        // accepted.
        //
        // Only committed rows count: under overlap a step launched behind a
        // request's final step still verifies drafts for it, and sync never
        // runs that step.
        if spec_attempted {
            let placeholders: &[bool] = if self.adaptive_width.is_some() {
                &result.batch.spec_placeholder_rows
            } else {
                &[]
            };
            let committed = || {
                result
                    .sampled_tokens
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| {
                        !overrun_rows.contains(i)
                            && !result.batch.sequences[*i].is_prefilling
                            && !placeholders.get(*i).copied().unwrap_or(false)
                    })
                    .map(|(i, t)| (i, Self::accepted_draft_count(t)))
            };
            let rows = committed().count() as u64;
            let accepted = committed().map(|(_, n)| n).sum();

            #[allow(clippy::cast_precision_loss)] // row/token counts are far below 2^52
            if rows > 0 {
                self.spec_acceptance.record(rows, accepted);
                // Per-position acceptance counts: under greedy verification a
                // row accepts a prefix of its drafts, so the numerator counts
                // each accepted position without inspecting verify lengths.
                if let Some(drafts) = &result.batch.spec_draft_tokens {
                    let k = drafts.first().map_or(0, smallvec::SmallVec::len);
                    let mut accepted_per_position: SmallVec<[usize; 16]> =
                        smallvec::smallvec![0_usize; k];
                    // A per-row step's row never had an opportunity at a
                    // position its own verify length does not cover.
                    let mut verified_per_position: SmallVec<[usize; 16]> =
                        smallvec::smallvec![0_usize; k];
                    // The plan width is the fallback when no verify length
                    // is reported: a per-row step carries K-wide drafts
                    // whatever the rung.
                    let plan_k = result.batch.spec_plan.verify_width().min(k);
                    for (i, n) in committed() {
                        let accepted = usize::try_from(n).unwrap_or(usize::MAX);
                        let verified = result
                            .spec_verify_lengths
                            .as_ref()
                            .and_then(|lengths| lengths.get(i))
                            .and_then(|&len| usize::try_from(len).ok())
                            .unwrap_or(plan_k);
                        for count in verified_per_position.iter_mut().take(verified.min(k)) {
                            *count += 1;
                        }
                        for count in accepted_per_position.iter_mut().take(accepted) {
                            *count += 1;
                        }
                    }
                    for (position, (&accepted_at, &verified_at)) in accepted_per_position
                        .iter()
                        .zip(verified_per_position.iter())
                        .enumerate()
                    {
                        if verified_at == 0 {
                            continue;
                        }
                        engine_telemetry::metrics::record_spec_acceptance_rate_at_position(
                            position,
                            accepted_at as f64 / verified_at as f64 * 100.0,
                        );
                    }
                    let width = k;
                    if let Some(controller) = self.adaptive_width.as_mut()
                        && controller.trains_from_counts()
                        && result.batch.is_decode()
                    {
                        controller.record_step(&StepObservation {
                            width,
                            accepted_per_position: accepted_per_position[..width].to_vec(),
                            num_verifications: usize::try_from(rows).unwrap_or(usize::MAX),
                        });
                    }
                }
            }
        }
        // The live cost overlay: the timing the feed resolved one step
        // late. The pair carries its own step, so any retire delivers it.
        if let (Some(controller), Some(timing)) =
            (self.adaptive_width.as_mut(), result.step_timing.as_ref())
        {
            controller.record_timing(timing);
        }

        // `max.batch.terminated_reqs`: one sample per advanced batch (including
        // zero) — advance is the single point where requests retire.
        engine_telemetry::metrics::record_batch_terminated_reqs(terminated_this_step as u64);

        // The commits above staged their saves; the next tick's prologue
        // flushes them (`unified_prologue`).
        self.unified.forward = None;
        self.publish_decode_seats();
    }

    /// Drop the leases an earlier terminate or preempt handed over: by now the
    /// forward that read their pages has retired.
    fn flush_deferred_kv_releases(&mut self) {
        // Dropping a lease frees its pages (outside any KV lock).
        drop(std::mem::take(&mut self.unified.leases));
        self.unified.lease_window.store(false, Ordering::Release);
    }

    /// Undo the dispatch of `batch`, a construct that withdraws itself before
    /// it builds its step ([`Self::undo_dispatch`]): its rows leave
    /// `in_flight` so the next construct can select them again. No step was
    /// built, so the KV pool has nothing to undo.
    fn withdraw_construct(&mut self, batch: &ReadyBatch) {
        // Its gate, if enqueued, must open. Nothing of the step commits, so
        // there is nothing to discard.
        if let Some(pending) = self.pending_masks.take() {
            pending.masks.abandon();
        }
        for seq in &batch.sequences {
            if self.undo_dispatch(seq.id, !seq.is_prefilling, false) {
                self.release_vision_refs(seq.id);
                // Active prefills are absent from policy snapshots until requeued.
                self.requests.recycle_to_prefill(seq.id);
            }
        }
        // The step in flight's rows wait for its commit, and the next
        // re-dispatch may follow it (the depth-1 tripwire).
        if let Some(feed) = self.unchain_step_in_flight() {
            feed.redispatches = false;
        }
    }

    /// Fail rows that executed but whose result is lost; their KV and tokens are
    /// unknown, so they cannot be re-queued.
    ///
    /// Touches only the rows named, and no step: their pages stay leased while
    /// an unretired step holds the rows. A failed retire goes through
    /// [`Self::fail_retire`], which also retires the batch's step. The newest
    /// step's feed usually describes a *different* batch, since a retire
    /// failure abandons the previous one while the batch just constructed is
    /// live and still owed a launch; clearing it here would discard that
    /// batch's dispatch record.
    ///
    /// `in_flight` alone does not decide which rows are ours. A row leaves
    /// `in_flight` while the lost step is still outstanding when the batch
    /// before it commits (overlap re-dispatched the row into the lost batch),
    /// or when its re-dispatch out of the lost batch is withdrawn (a construct
    /// that withdraws itself). Left running, that row
    /// would keep the lost step in its cache length and stream every later
    /// token one position ahead (DISTINF-755).
    fn abandon_dispatch(&mut self, ids: &[RequestId], reason: impl std::fmt::Display) {
        let reason = reason.to_string();
        for &id in ids {
            let live = self.requests.get(id).map(|req| req.stream.clone());
            // Not in flight and not running: the request already exited, or a
            // preemption sent it back to rebuild from its committed tokens.
            if self.in_flight.remove(&id).is_none() && live.is_none() {
                continue;
            }
            let stream = live.flatten();
            self.terminations
                .record(engine_telemetry::metrics::StreamTerminationReason::Closed);
            self.finish_sequence_with_error(
                id,
                stream.as_ref(),
                Some(StreamError::ExecutionFailed(reason.clone())),
            );
        }
    }

    /// The retire of batch `batch_id` failed: fail its rows `ids` as
    /// [`Self::abandon_dispatch`] does, and retire its step, since no `advance`
    /// will. One call, so a failed retire cannot abandon the rows and leave the
    /// step on the books, where it would hold the rows' leases until some later
    /// batch advances.
    pub fn fail_retire(
        &mut self,
        ids: &[RequestId],
        batch_id: u64,
        reason: impl std::fmt::Display,
    ) {
        self.abandon_dispatch(ids, reason);
        self.forget_launch(batch_id);
    }

    /// Batch `batch_id` and every earlier step are over. Only those: a later
    /// step that re-dispatched the batch's rows is still in flight and keeps
    /// their leases (DISTINF-768).
    fn forget_launch(&mut self, batch_id: u64) {
        self.unmasked_discard
            .retain(|_, forward| *forward != batch_id);
        self.unified.retired(batch_id);
    }

    /// Whether a grammar backend built for this model, so a constrained request
    /// can actually be enforced. `GetModelInfo` reads this rather than resolving
    /// the model again, so it advertises the object a request will meet.
    #[must_use]
    pub fn grammar_backend_loaded(&self) -> bool {
        self.grammar_cache.is_some()
    }

    /// Fingerprint of the vocabulary grammar enforcement indexes. `None` when the
    /// model has none.
    #[must_use]
    pub fn grammar_vocab_fingerprint(&self) -> Option<&[u8]> {
        self.grammar_vocab_fingerprint.as_deref()
    }

    /// Installs `cache` everywhere it is read: the mask pool sized for it, and
    /// the request manager, which screens a reservation's grammar with it.
    fn install_grammar_cache(&mut self, cache: Option<GrammarCache>) {
        self.grammar_mask_pool = build_grammar_mask_pool(cache.as_ref());
        self.request_mgr.set_grammar_cache(cache.clone());
        self.grammar_cache = cache;
    }

    #[must_use]
    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    /// What a driver about to park reads, in this order: it polls the
    /// pending KV saves and loads first, which can settle them
    /// (`construct_batch` returns `None` before its own per-step poll, so
    /// without this the tail of a burst never retires).
    #[must_use]
    pub fn poll_idle(&self) -> IdleState {
        let saves_pending = self.unified_poll_pending();
        IdleState {
            watchdog_deadline: self.next_watchdog_deadline(),
            has_work: self.has_work(),
            saves_pending,
            imports_in_flight: self.imports_in_flight(),
            kv_wait_deadline: self.kv_wait_deadline(),
        }
    }

    /// Time left before the earliest request under any bound overruns it. A
    /// driver that idles past this without sweeping lets the bound slip.
    fn next_watchdog_deadline(&self) -> Option<Duration> {
        let now = self.clock.now();
        [
            self.grammar_park.next_deadline(now),
            self.decode_stall.next_deadline(now),
            self.reservations
                .values()
                .map(|grant| grant.deadline.saturating_duration_since(now))
                .min(),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    fn has_work(&self) -> bool {
        self.requests.has_work()
    }

    /// Whether committing `tokens` more tokens ends a request at the
    /// boundaries `append_one_with_termination` enforces: its output budget or
    /// `max_seq_len`.
    fn commit_ends(
        &self,
        prompt_tokens: usize,
        generated_tokens: usize,
        max_new_tokens: usize,
        tokens: usize,
    ) -> bool {
        let post_commit = generated_tokens + tokens;
        post_commit >= max_new_tokens || prompt_tokens + post_commit >= self.config.max_seq_len
    }

    /// Drops a construct's width choice: a `None` construct is no step, so
    /// neither its pending metrics nor its cached width may survive it —
    /// a stale `next_verify_width` would attribute a width to a construct
    /// that emitted no step.
    fn abandon_width_choice(&mut self) {
        self.pending_width_metrics = None;
        self.next_verify_width = None;
    }

    /// `Some(())` while the batch has rows. Once the construct has lost every
    /// row, abandons the width choice ([`Self::abandon_width_choice`]) and
    /// returns `None`, so `?` ends the construct.
    fn rows_remain(&mut self, batch: &ReadyBatch) -> Option<()> {
        if batch.sequences.is_empty() {
            self.abandon_width_choice();
            return None;
        }
        Some(())
    }

    /// Re-plans the spec step over the batch's rows and grows them to a wider
    /// reserve: dropping a row can turn Context into Verify, and the surviving
    /// rows must own that wider step before drafts are built. `Some(true)`
    /// when the reserve widened, `None` when growth preempted every row.
    fn replan_reserve(
        &mut self,
        batch: &mut ReadyBatch,
        reserve_width: &mut usize,
    ) -> Option<bool> {
        batch.spec_plan = self.plan_spec_step(batch);
        let final_reserve = self.spec_reserve_width(batch.spec_plan);
        if final_reserve <= *reserve_width {
            return Some(false);
        }
        self.grow_rows(batch, final_reserve);
        self.rows_remain(batch)?;
        *reserve_width = final_reserve;
        Some(true)
    }

    /// Append a single sampled token and report the outcome: keep going, hit a
    /// clean termination boundary (EOS, max tokens, or KV/LUT capacity), or fail
    /// delivery to the stream. Both advance walks commit one token at a time so
    /// the grammar matcher can veto each one; that also stops a window exactly at
    /// its termination boundary.
    ///
    /// Delivery is secured before the high-water mark advances: the checked
    /// `push_token` runs under the request lock and `streamed_count` is
    /// committed only on success, so a full or closed ring terminates the
    /// request rather than silently dropping the token (DISTINF-200).
    fn append_one_with_termination(
        &mut self,
        seq_id: RequestId,
        tok: i64,
        stream: Option<&Arc<engine_core::async_token_stream::AsyncTokenStream>>,
    ) -> AppendOutcome {
        use engine_core::async_token_stream::PushTokenError;
        let max_seq_len = self.config.max_seq_len;
        self.requests
            .get_mut(seq_id)
            .map(|req| {
                // A cancelled request discards its landing token: don't append
                // it (so generated length / tracker OSL are not inflated) and
                // terminate now through the normal release path (DISTINF-199).
                if req.cancelled {
                    return AppendOutcome::Discarded;
                }
                // The append is inlined here (rather than a separate
                // `append_token` lock) so it can be gated on `!cancelled` and
                // paired with the checked push below.
                req.append_sampled(tok);
                let hit_eos = !req.ignore_eos && req.eos_token_ids.contains(&tok);
                let hit_max = req.generated_tokens.len() >= req.max_new_tokens;
                // Stop before the sequence outgrows the KV/LUT geometry.
                // Pages and lookup-table width are sized for `max_seq_len`
                // tokens (`max_seq_len / page_size` logical pages); letting
                // `prompt + generated` exceed it makes the paged-attention
                // kernel index a logical page with no lookup-table slot,
                // an out-of-bounds GPU access.
                let hit_capacity =
                    req.prompt_tokens.len() + req.generated_tokens.len() >= max_seq_len;
                let terminated = hit_eos || hit_max || hit_capacity;
                // Record the reason before the push: a stream reader that
                // stops at its own token budget reads it on the last token.
                if terminated && let Some(t) = &req.tracker {
                    t.record_finish_reason(if hit_eos {
                        RequestFinishReason::Stop
                    } else {
                        RequestFinishReason::Length
                    });
                }
                // Stream only tokens past the high-water mark (eng-n5n), so a
                // preemption that cleared `generated_tokens` cannot re-emit the
                // prefix it already delivered. Rows under KV pressure recompute,
                // which preserves `generated_tokens`, so this is a safety net.
                let len = req.generated_tokens.len();
                let should_stream = len > req.streamed_count;
                if should_stream {
                    if let Some(s) = stream {
                        // Secure delivery BEFORE advancing the high-water mark:
                        // a failed push must not count as delivered. `push_token`
                        // is a lock-free SPSC ring op (scheduler-thread-only), so
                        // holding the request lock across it is brief and safe.
                        match s.push_token(tok) {
                            Ok(()) => {}
                            // Delivery failed: discard the undelivered token so it
                            // is not counted as generated output (OSL), matching
                            // the cancelled-token discard above.
                            Err(PushTokenError::Full) => {
                                req.undo_last_generated();
                                return AppendOutcome::DeliveryFailed(StreamError::SlowConsumer);
                            }
                            // The consumer closed the ring — client is gone.
                            Err(PushTokenError::Closed) => {
                                req.undo_last_generated();
                                return AppendOutcome::DeliveryFailed(StreamError::Cancelled);
                            }
                        }
                    }
                    // Delivered (or a request with no stream): commit the
                    // high-water mark and record the first-token metric.
                    let is_first_streamed = req.streamed_count == 0;
                    req.streamed_count = len;
                    if is_first_streamed && let Some(t) = &req.tracker {
                        t.begin_decode_phase();
                    }
                }
                req.sampling_seed_offset = req
                    .sampling_seed_offset
                    .max((req.prompt_tokens.len() + req.generated_tokens.len()) as u64);
                if terminated {
                    AppendOutcome::Terminated
                } else {
                    AppendOutcome::Continue
                }
            })
            .expect("request gone during token append")
    }

    fn clear_in_flight_for_result(&mut self, result: &ExecutionResult) {
        for seq in &result.batch.sequences {
            // A prompt whose next chunk was requeued behind this one stays in
            // flight: those marks are the later step's.
            if seq.is_prefilling && self.requeued(seq.id).is_some() {
                continue;
            }
            self.in_flight.remove(&seq.id);
            // A launched decode step for this row is now retired — decrement its
            // in-flight count (no-op for prefill / spec / never-counted rows).
            if !seq.is_prefilling {
                let fed = u32::try_from(seq.active_tokens.len()).unwrap_or(u32::MAX);
                self.decrement_inflight_decode(seq.id, fed);
            }
        }
    }

    /// Every forward of a spec boot runs the fused graph, which proposes `k`
    /// next drafts for every row whether it verified or only took context; an
    /// executor that returns anything else broke that contract, and verifying
    /// whatever it left would be verifying stale drafts.
    fn check_spec_flow_back(&self, result: &ExecutionResult) {
        if !self.config.speculation.enabled {
            return;
        }
        let drafts = result
            .spec_next_draft_tokens
            .as_ref()
            .expect("a spec forward returns every row's next drafts");
        assert!(
            drafts.len() == result.batch.sequences.len()
                && drafts
                    .iter()
                    .all(|row| row.len() == self.config.speculation.k),
            "a spec forward returned {} draft rows for {} sequences, or a row not {} wide",
            drafts.len(),
            result.batch.sequences.len(),
            self.config.speculation.k,
        );
        // The scores ride the flow-back row-aligned with the drafts, or not at
        // all; a short row would store a score-free row instead of refusing.
        if let Some(rows) = &result.spec_next_draft_scores {
            assert!(
                rows.len() == drafts.len()
                    && rows
                        .iter()
                        .all(|row| row.len() == self.config.speculation.k),
                "a spec forward returned scores rows of {} for {} draft rows, or a row not {} wide",
                rows.len(),
                drafts.len(),
                self.config.speculation.k,
            );
        }
    }

    fn advance_prefill_sequence(
        &mut self,
        seq: &SequenceInfo,
        tokens: &[i64],
        lifecycle: &AdvanceLifecycle,
    ) -> AdvanceOutcome {
        if let Some(outcome) = self.advance_prompt_chunk(seq, lifecycle) {
            return outcome;
        }
        // A prefill row commits exactly one token (mixed verify never accepts its MAGIC
        // drafts), and the matcher vetoes it before the append, as in
        // `advance_decode_sequence`. It may close a thought the prompt opened, or be the first
        // response token that activates the grammar.
        let &tok = tokens
            .first()
            .expect("an empty window is committed by advance_unsampled_prompt");
        if let Some(detail) = self.advance_grammar_state(seq.id, tok) {
            return AdvanceOutcome::GrammarFailed {
                detail: format!("window position 0 (prefill output): {detail}"),
                position: GrammarFailurePosition::Eager,
            };
        }
        let append = self.append_one_with_termination(seq.id, tok, lifecycle.stream.as_ref());
        if let AppendOutcome::DeliveryFailed(err) = append {
            return AdvanceOutcome::StreamFailed(err);
        }
        if matches!(append, AppendOutcome::Terminated | AppendOutcome::Discarded) {
            AdvanceOutcome::Terminated
        } else {
            AdvanceOutcome::Active
        }
    }

    /// A prompt row that samples no token: a label-scoring row, or a
    /// block-diffusion chunk that leaves prompt tokens. A chunk that leaves
    /// prompt tokens recycles, and the chunk that ends a scored prompt ends
    /// the request, whose answer is the scores the step published.
    fn advance_unsampled_prompt(
        &mut self,
        seq: &SequenceInfo,
        lifecycle: &AdvanceLifecycle,
    ) -> AdvanceOutcome {
        // An empty window anywhere else is an executor bug, not the request's
        // end.
        let block_diffusion = self.config.block_diffusion.is_some();
        assert!(
            seq.is_prefilling
                && (block_diffusion
                    || (self.requests.get(seq.id)).is_some_and(|req| req.label_scoring.is_some())),
            "no tokens sampled for sequence {}",
            seq.id.0
        );
        if let Some(outcome) = self.advance_prompt_chunk(seq, lifecycle) {
            return outcome;
        }
        assert!(
            !block_diffusion,
            "the chunk that ends sequence {}'s prompt denoised no canvas",
            seq.id.0
        );
        if let Some(tracker) = (self.requests.get(seq.id)).and_then(|req| req.tracker.as_ref()) {
            tracker.record_finish_reason(RequestFinishReason::Stop);
        }
        AdvanceOutcome::Terminated
    }

    /// Commits a prompt row's chunk. A chunk that leaves prompt tokens
    /// recycles the row to prefill, or ends it if cancelled; `None` once the
    /// chunk ends the prompt, which is then marked complete.
    fn advance_prompt_chunk(
        &mut self,
        seq: &SequenceInfo,
        lifecycle: &AdvanceLifecycle,
    ) -> Option<AdvanceOutcome> {
        let tokens_processed = seq.active_tokens.len();
        let new_processed = lifecycle.processed_prompt_tokens + tokens_processed;
        // This chunk's next one was built from where it ends and is in flight,
        // so the commit advances the prompt by this chunk alone and leaves the
        // request running, owned by that step.
        let requeued = (self.in_flight.get_mut(&seq.id)).and_then(|f| f.requeued.take());
        debug_assert!(
            requeued.is_none_or(
                |chunk| chunk == tokens_processed && new_processed < lifecycle.prompt_len
            ),
            "a requeued row commits the chunk its next one was built past",
        );
        if new_processed < lifecycle.prompt_len {
            // A cancelled chunked prefill must not keep prefilling — terminate
            // it now instead of recycling (the caller runs `finish_sequence`
            // for `Terminated`). Its stream was already failed at cancel time.
            // DISTINF-199.
            if self.requests.get(seq.id).is_some_and(|req| req.cancelled) {
                return Some(AdvanceOutcome::Terminated);
            }
            self.requests
                .mark_chunked_progress(seq.id, tokens_processed);
            self.release_completed_vision_refs(seq.id, new_processed);
            if requeued.is_none() {
                self.requests.recycle_to_prefill(seq.id);
            }
            self.clear_spec_state(seq.id);
            return Some(AdvanceOutcome::Recycled);
        }

        self.requests.mark_prefill_complete(seq.id);
        self.release_completed_vision_refs(seq.id, new_processed);
        None
    }

    fn advance_decode_sequence(
        &mut self,
        seq: &SequenceInfo,
        tokens: &[i64],
        window_masks: Option<&[Option<Vec<u32>>]>,
        lifecycle: &AdvanceLifecycle,
    ) -> AdvanceOutcome {
        // The matcher vetoes each token before the append: `AsyncTokenStream`
        // publishes a token as its own response and cannot recall it, so a token
        // streamed and then rejected is already at the client. A `Suspended` row
        // is sampled with no mask, which is what makes a refusable token
        // reachable at all.
        //
        // A multi-token window means spec rode an `Enforcing` row on a
        // bitmask-acceptance MEF, so every position was masked by a speculative
        // walk of the live matcher. This walk is the backstop that confirms
        // those masks held.
        for (idx, &tok) in tokens.iter().enumerate() {
            // Capture the gate before advancing so we can detect a flip caused
            // by THIS token (Suspended -> Enforcing), as opposed to a row that
            // was already Enforcing for the whole window.
            let was_suspended = self.gate_is_suspended(seq.id);
            if let Some(detail) = self.advance_grammar_state(seq.id, tok) {
                // The position is the diagnosis: 0 was masked from the live
                // matcher, `i > 0` from the walk along the drafts.
                return AdvanceOutcome::GrammarFailed {
                    detail: format!("window position {idx} of {}: {detail}", tokens.len()),
                    position: if idx == 0 {
                        GrammarFailurePosition::Eager
                    } else {
                        GrammarFailurePosition::Speculative
                    },
                };
            }
            match self.append_one_with_termination(seq.id, tok, lifecycle.stream.as_ref()) {
                AppendOutcome::Continue => {}
                AppendOutcome::Terminated | AppendOutcome::Discarded => {
                    return AdvanceOutcome::Terminated;
                }
                AppendOutcome::DeliveryFailed(err) => return AdvanceOutcome::StreamFailed(err),
            }
            // A flip Suspended -> Enforcing mid-window keeps the tokens after
            // it when the step masked them: a spec walk masks every position
            // after the flip, and the device has already fed them, so a
            // recurrent state (no rewind) holds them. A window that ran them
            // unmasked drops them.
            let flipped = was_suspended && self.gate_is_enforcing(seq.id);
            if idx + 1 < tokens.len() {
                let masked_after = window_masks
                    .and_then(|m| m.get(idx + 1))
                    .is_some_and(Option::is_some);
                if flipped && !masked_after {
                    // A step already fed on the device from this window (late
                    // grammar masks re-dispatch grammar rows) ran past the tail
                    // dropped here, so none of it stands.
                    self.discard_unmasked_step_in_flight(seq.id);
                    // A step in flight triggers replay when it retires.
                    if self.is_watermarked(seq.id) && !self.awaits_discarded_step(seq.id) {
                        return AdvanceOutcome::Recompute;
                    }
                    break;
                }
            }
        }
        AdvanceOutcome::Active
    }

    /// Appends a block-diffusion row's accepted canvas.
    ///
    /// The window is the canvas the executor's denoise loop accepted, whole:
    /// every token streams and counts against the request's bounds, EOS
    /// included, and the canvas stays the row's uncomputed tail so the next
    /// step's encoder forward commits its keys and values. Grammar does not
    /// apply: a block-diffusion engine refuses it at boot.
    fn advance_block_diffusion_sequence(
        &mut self,
        seq: &SequenceInfo,
        tokens: &[i64],
        lifecycle: &AdvanceLifecycle,
    ) -> AdvanceOutcome {
        use engine_core::async_token_stream::PushTokenError;
        // The row's forward committed the prompt's last chunk (a prefill row)
        // or the previous canvas (a decode row) before it denoised; both are
        // done now. Only the chunk that ends the prompt denoises.
        if seq.is_prefilling {
            let chunk = self.advance_prompt_chunk(seq, lifecycle);
            debug_assert!(
                chunk.is_none(),
                "a prompt chunk of sequence {} that leaves prompt tokens denoised a canvas",
                seq.id.0
            );
            if let Some(outcome) = chunk {
                return outcome;
            }
        }
        // The whole accepted canvas becomes the row's uncomputed tail in one
        // append, so the next step's encoder forward commits exactly it.
        // The window is cut at the first termination boundary (EOS, max
        // tokens, capacity) — the tokens past it are dropped, never
        // generated.
        let max_seq_len = self.config.max_seq_len;
        let outcome = self
            .requests
            .get_mut(seq.id)
            .map_or(AppendOutcome::Discarded, |req| {
                if req.cancelled {
                    return AppendOutcome::Discarded;
                }
                let mut window: SmallVec<[i64; 8]> = SmallVec::new();
                let mut finish = None;
                for &tok in tokens {
                    window.push(tok);
                    let hit_eos = !req.ignore_eos && req.eos_token_ids.contains(&tok);
                    let hit_max = req.generated_tokens.len() + window.len() >= req.max_new_tokens;
                    let hit_capacity =
                        req.prompt_tokens.len() + req.generated_tokens.len() + window.len()
                            >= max_seq_len;
                    if hit_eos {
                        finish = Some(RequestFinishReason::Stop);
                    } else if hit_max || hit_capacity {
                        finish = Some(RequestFinishReason::Length);
                    }
                    if finish.is_some() {
                        break;
                    }
                }
                req.append_canvas(&window);
                if let (Some(reason), Some(t)) = (finish, &req.tracker) {
                    t.record_finish_reason(reason);
                }
                // Stream the appended window past the high-water mark,
                // securing each delivery before the mark advances.
                if let Some(s) = lifecycle.stream.as_ref() {
                    for &tok in &window {
                        if let Err(err) = s.push_token(tok) {
                            let stream_err = match err {
                                PushTokenError::Full => StreamError::SlowConsumer,
                                PushTokenError::Closed => StreamError::Cancelled,
                            };
                            return AppendOutcome::DeliveryFailed(stream_err);
                        }
                    }
                }
                let len = req.generated_tokens.len();
                let is_first_streamed = req.streamed_count == 0;
                req.streamed_count = len;
                if is_first_streamed && let Some(t) = &req.tracker {
                    t.begin_decode_phase();
                }
                req.sampling_seed_offset = req
                    .sampling_seed_offset
                    .max((req.prompt_tokens.len() + len) as u64);
                if finish.is_some() {
                    AppendOutcome::Terminated
                } else {
                    AppendOutcome::Continue
                }
            });
        match outcome {
            AppendOutcome::Continue => AdvanceOutcome::Active,
            AppendOutcome::Terminated | AppendOutcome::Discarded => AdvanceOutcome::Terminated,
            AppendOutcome::DeliveryFailed(err) => AdvanceOutcome::StreamFailed(err),
        }
    }

    /// Normal termination only: an errored sequence's tail is not something a
    /// future request should reuse.
    fn commit_decode_to_prefix_cache(&mut self, id: RequestId) {
        // A request that ends: publish what its last forward computed.
        self.unified_commit_row(id);
    }

    /// One call, so the log line, the counter and the terminal error cannot
    /// disagree about why a request died (DISTINF-200). `plan` is the step
    /// the dying row rode, so the line names the rung a grammar death
    /// happened at: a narrowed rung with a device-chosen acceptance past it
    /// is the pinned staging class, and this line is where a recurrence is
    /// read first.
    fn terminate_with(
        &mut self,
        id: RequestId,
        stream: Option<&Arc<engine_core::async_token_stream::AsyncTokenStream>>,
        err: StreamError,
        plan: SpecStepPlan,
    ) {
        // The verify width the failing step ran at: the ladder's rung on an
        // adaptive deployment. `None`: the step verified no drafts.
        let rung = match plan {
            SpecStepPlan::Verify { k } => Some(k),
            SpecStepPlan::Plain | SpecStepPlan::Context => None,
        };
        warn!(request_id = id.0, rung = ?rung, "terminating sequence: {err}");
        self.terminations.record(err.termination_reason());
        self.finish_sequence_with_error(id, stream, Some(err));
    }

    /// Finish a sequence normally. Equivalent to
    /// [`Self::finish_sequence_with_error`] with no terminal error.
    fn finish_sequence(
        &mut self,
        id: RequestId,
        stream: Option<&Arc<engine_core::async_token_stream::AsyncTokenStream>>,
    ) {
        self.finish_sequence_with_error(id, stream, None);
    }

    /// Terminate a sequence: finalize the tracker, then signal the stream,
    /// then release state. Order matters — signaling first races the
    /// service's metrics recording.
    fn finish_sequence_with_error(
        &mut self,
        id: RequestId,
        stream: Option<&Arc<engine_core::async_token_stream::AsyncTokenStream>>,
        err: Option<StreamError>,
    ) {
        let terminated_by_error = err.is_some();
        let finished = self.requests.get_mut(id).map(|req| {
            (
                req.tracker.clone(),
                req.generated_tokens.len(),
                GrammarFinish {
                    has_grammar: req.grammar.is_some(),
                    cancelled: req.cancelled,
                },
            )
        });
        let ctx = finished
            .as_ref()
            .map_or_else(GrammarFinish::default, |f| f.2);
        self.finish_grammar_request(id, err.as_ref(), ctx);
        if let Some((Some(t), osl, _)) = finished {
            t.record_osl(osl);
            t.finish_request();
        }
        // Before the stream completes, and while the request owns its pages.
        self.publish_export(id, !terminated_by_error && !ctx.cancelled);
        self.unified_open_lease_window(id);
        if let Some(stream) = stream {
            match err {
                Some(err) => stream.fail(err),
                None => stream.mark_done(),
            }
        }
        // Must precede the release below, which drops the page assignment.
        // The checkpoint park reads the pages the commit just registered, so
        // the order between these two is load-bearing as well.
        if !terminated_by_error {
            self.commit_decode_to_prefix_cache(id);
        }
        // Host-side bookkeeping is always immediate — it does not affect any
        // in-flight GPU forward, and `requests.release` is what makes the
        // EOS-overrun discard recognize a now-gone request.
        self.requests.mark_done(id);
        self.requests.release(id);
        // A prompt that ends at the commit of a chunk with its next chunk
        // requeued behind it: that commit kept the row's in-flight marks for
        // the later step, which will find the request gone and never clear
        // them. Clear them now; the KV lease follows the unified flights.
        if self.requeued(id).is_some() {
            self.in_flight.remove(&id);
        }
        self.clear_grammar_state(id);
        self.dp_replicas.remove(&id);
        self.release_vision_refs(id);

        let why = if ctx.cancelled {
            KvRelease::Cancel
        } else if terminated_by_error {
            KvRelease::Error
        } else {
            KvRelease::Finish
        };
        self.unified_release(id, why);
        self.unified_settle_lease_window();
    }

    /// Flush overlap-deferred GPU-resource releases now, after the final
    /// shutdown-drain `retire`: no forward is in flight.
    pub fn flush_overlap_deferred_releases(&mut self) {
        self.flush_deferred_kv_releases();
    }

    /// True while a finished request's pages may still sit on a lease. A
    /// prefix-cache reset that reads it false can run off the loop thread.
    #[must_use]
    pub fn prefix_lease_window(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.unified.lease_window)
    }

    /// Drop every cached page no request holds and return how many. Call it
    /// with no forward in flight: it first drops the deferred leases, so the
    /// pages of a request that just finished are dropped too.
    pub fn reset_prefix_cache(&mut self) -> usize {
        debug_assert!(
            !self.unified_step_in_flight(),
            "a prefix-cache reset with a forward in flight"
        );
        self.flush_deferred_kv_releases();
        engine_kv::UnifiedKvCache::reset_prefix_cache(self.unified.kv.as_ref())
    }

    fn refresh_spec_state_after_advance(
        &mut self,
        result: &ExecutionResult,
        row: usize,
        seq: &SequenceInfo,
    ) {
        // No grammar case to handle: an enforcing row's spec step was masked
        // on-device, and next step's masks are walked along whatever drafts
        // this stores, so stale drafts only cost acceptance. A context forward
        // refreshes drafts without verifying any.
        if self.config.speculation.enabled {
            self.seed_spec_state_from_flow_back(result, row, seq.id);
        }
    }

    /// A committed row's sampled tokens are its accepted drafts plus the
    /// bonus token, so `len - 1` is the accepted-draft count.
    fn accepted_draft_count(tokens: &SmallVec<[SampledToken; 4]>) -> u64 {
        (tokens.len() as u64).saturating_sub(1)
    }

    fn seed_spec_state_from_flow_back(
        &mut self,
        result: &ExecutionResult,
        row: usize,
        id: RequestId,
    ) {
        let drafts = result
            .spec_next_draft_tokens
            .as_ref()
            .expect("checked at the top of advance");
        // The scores ride the same flow-back, row-aligned with the drafts;
        // a score-free forward returns `None` and stores `None`. The
        // overwrite is unconditional, so a row that stops carrying scores
        // cannot keep stale ones.
        let scores = result
            .spec_next_draft_scores
            .as_ref()
            .and_then(|rows| rows.get(row).cloned());
        let Some(s) = self.requests.state_mut(id) else {
            return;
        };
        let state = s.spec.get_or_insert_default();
        state.draft_tokens_to_verify.clone_from(&drafts[row]);
        state.confidence_scores = scores;
    }

    /// Pre-compute ragged tokens, row offsets, and KV cache metadata
    /// so the batch is fully ready for the executor.
    fn prepare_batch_inputs(&mut self, batch: &mut ReadyBatch) {
        // Rows are already in replica order; this recounts the splits after
        // any row a later step removed.
        self.order_data_parallel_rows(batch);
        batch.tokens.clear();
        batch.row_offsets.clear();
        batch.row_offsets.push(0);

        for seq in &mut batch.sequences {
            self.unified.stamp_seat(seq);
            seq.initial_state =
                (self.requests.get(seq.id)).and_then(|req| unified::initial_state(req, seq));
            batch.tokens.extend_from_slice(&seq.active_tokens);
            batch
                .row_offsets
                .push(u32::try_from(batch.tokens.len()).expect("token count fits in u32"));
        }

        // M-RoPE positions, only for a model whose graph declares the input —
        // every other model's batches keep the field empty (byte-identical).
        // After the token loop above so the row order matches `tokens`.
        if self.decoder.position_ids {
            batch.fill_decoder_position_ids();
        }
    }
}

/// Computes and memoizes an image-bearing request's whole-prompt M-RoPE
/// positions on first prefill admission ([`Request::mrope`]). Chunk
/// continuations and preemption resumes see the memoized value — the prompt
/// does not change, so neither do its positions. `None` on success or for a
/// text-only request (whose flat positions need no precompute); `Some(err)` fails the request.
///
/// The two rejection arms guard items with no layout: a sampled video
/// frame, which no M-RoPE family lays out, and external embedding rows with
/// no grid. A wrong position array is silent output corruption, a rejection
/// is not. The `StreamError` variants are reused rather than minted:
/// `EmbeddingPullUnsupported` already means "this engine cannot serve this
/// image's source form" (UNIMPLEMENTED), and a run/position mismatch after
/// ingest's own validation is engine drift, hence `ExecutionFailed`.
fn ensure_request_mrope(req: &mut Request) -> Option<StreamError> {
    if req.mrope.is_some() || req.images.is_empty() {
        return None;
    }
    let positions = image_runs(&req.images)
        .and_then(|runs| compute_mrope_positions(req.prompt_tokens.len(), &runs));
    match positions {
        Ok(m) => {
            req.mrope = Some(Arc::new(m));
            None
        }
        Err(err @ (MRopeError::VideoUnsupported { .. } | MRopeError::MissingGrid { .. })) => {
            Some(StreamError::EmbeddingPullUnsupported(err.to_string()))
        }
        Err(err) => Some(StreamError::ExecutionFailed(format!(
            "M-RoPE positions: {err}"
        ))),
    }
}

fn logical_context_tokens(req: &Request) -> u64 {
    (req.prompt_tokens.len() + req.generated_tokens.len()) as u64
}

fn make_decode_sequence_info_and_reserve_seed(
    req: &mut Request,
    uses_lookback: bool,
) -> SequenceInfo {
    let seq = make_sequence_info(req, 0, false, false, uses_lookback);
    req.sampling_seed_offset = req
        .sampling_seed_offset
        .max(logical_context_tokens(req))
        .saturating_add(1);
    seq
}

/// The first decode row of a request whose prompt-finishing prefill is still
/// in flight. It starts at the prompt's end and feeds a placeholder, the last
/// prefill token, which the overlap realize feed overwrites with the token the
/// prefill samples. The prefill drew at the context length, so this step takes
/// the draw after it, as the step after a committed prefill would.
fn make_joining_decode_sequence_info(req: &mut Request, uses_lookback: bool) -> SequenceInfo {
    let context = logical_context_tokens(req);
    req.sampling_seed_offset = req.sampling_seed_offset.max(context + 1);
    let mut seq = make_sequence_info(req, 0, false, false, false);
    seq.cached_token_count = req.prefill_target_len();
    // The window behind the prompt's end is prompt tokens: the host reads
    // it as the synchronous decode would after the prefill's commit.
    if uses_lookback {
        (seq.lookback, seq.lookback_dead) = req.lookback(seq.cached_token_count);
    }
    seq.active_tokens.clear();
    seq.active_tokens.push(
        seq.cached_token_count
            .checked_sub(1)
            .and_then(|i| req.logical_token_at(i))
            .unwrap_or(0),
    );
    req.sampling_seed_offset = req.sampling_seed_offset.saturating_add(1);
    seq
}

/// Starts a request at its prefix hit, or a replay window before it when a
/// private windowed group must rebuild its tail. The window layers read the
/// replayed rows, and the shared compressed pages below the hit stay untouched
/// through `global_write_floor`. The window reads clip at `swa_begin` because
/// the pages below the restart may be gone. A hit within one window starts at
/// 0, so it recomputes the whole prefix but never rewrites the shared pages.
/// Re-run at every first claim, so a re-claim after preemption recomputes both
/// bounds from its own hit.
pub(crate) fn rewind_to_replay_floor(req: &mut Request, hit: usize, replay_window: Option<usize>) {
    if let Some(window) = replay_window.filter(|_| hit > 0) {
        req.processed_prompt_tokens = hit - window.min(hit);
        req.swa_begin = req.processed_prompt_tokens;
        req.global_write_floor = hit;
    } else {
        req.processed_prompt_tokens = hit;
        req.swa_begin = 0;
        req.global_write_floor = 0;
    }
}

/// A replay bound as the graph's int32 input; decode rows carry 0 so a captured
/// decode graph keys on nothing here.
fn bound_to_i32(prefilling: bool, bound: usize) -> i32 {
    if prefilling {
        i32::try_from(bound).expect("replay bound fits in i32")
    } else {
        0
    }
}

/// `replays_boundary` marks a forward that recomputes the last cached token
/// (a successor-replay drafter's boundary replay); see
/// [`SequenceInfo::vision_window`].
fn make_sequence_info(
    req: &Request,
    token_count: usize,
    prefilling: bool,
    replays_boundary: bool,
    uses_lookback: bool,
) -> SequenceInfo {
    // Effective per-step seed: use the request's logical context length, but
    // honor any decode seed offset already reserved by dispatch. The reservation
    // matters under overlap, where a later step can be launched before the
    // previous one retires and extends `generated_tokens`.
    //
    // Under spec overlap the offset lags sync's: the context is one step
    // behind, so a fed step can take the previous step's offset plus one
    // where sync takes its context length. Sampled output therefore differs
    // from sync (greedy does not), but no two draws a request keeps share a
    // key: dispatch reserves past every offset it hands out and a commit only
    // raises the reservation, so offsets strictly increase and each stays
    // below the context length its step commits to. Inside a step the graph
    // spaces its draws by the golden gamma off this seed (`_seed_offset` in
    // `nn/_graph_ops/sampling.py`), which a small strictly increasing offset
    // cannot reach.
    let seed_offset = if prefilling {
        logical_context_tokens(req)
    } else {
        req.sampling_seed_offset.max(logical_context_tokens(req))
    };
    let mut sampling = req.sampling.at_context(seed_offset);
    if let Some(t) = req
        .sampling
        .thinking_temperature
        .filter(|_| req.in_reasoning)
    {
        sampling.temperature = t;
    }
    let cached_token_count = req.cached_token_count();
    let (lookback, lookback_dead) = if uses_lookback {
        req.lookback(cached_token_count)
    } else {
        ([-1; 3], [0; 3])
    };
    let mut seq = SequenceInfo {
        id: req.id,
        active_tokens: SmallVec::new(),
        cached_token_count,
        lookback,
        lookback_dead,
        swa_begin: bound_to_i32(prefilling, req.swa_begin),
        global_write_floor: bound_to_i32(prefilling, req.global_write_floor),
        prefill_replay_token: prefilling
            .then(|| {
                cached_token_count
                    .checked_sub(1)
                    .and_then(|i| req.logical_token_at(i))
            })
            .flatten(),
        replays_boundary: prefilling && replays_boundary && req.cached_token_count() > 0,
        page_ids: SmallVec::new(),
        is_prefilling: prefilling,
        ends_prompt: false,
        token_mask: None,
        is_padding: false,
        images: SmallVec::new(),
        device_images: Vec::new(),
        sampling,
        penalty: req
            .penalty
            .as_ref()
            .map(|p| Arc::new(engine_core::penalty::PenaltyState::row(p))),
        // The step samples generated token `seed_offset - prompt`.
        blocks_eos: seed_offset < (req.prompt_tokens.len() + req.min_new_tokens) as u64,
        // Rides every step of an image-generation request (prefill = text
        // encode, each decode = one denoise step); an `Arc` bump for
        // diffusion, `None` untouched for tokens.
        diffusion: req.diffusion.clone(),
        // `Arc` bump; `None` for text-only requests and non-M-RoPE models.
        mrope: req.mrope.clone(),
        label_scoring: None,
        // `prepare_batch_inputs` fills these on the batch's final rows.
        seat: 0,
        first_in_seat: false,
        initial_state: None,
    };
    let active = req.active_tokens();
    if prefilling {
        let count = token_count.min(active.len());
        seq.active_tokens.extend_from_slice(&active[..count]);
        let ends_prompt = cached_token_count + count >= req.prefill_target_len();
        seq.ends_prompt = ends_prompt;
        // A scorer reads the row that ends the prompt, once: an earlier chunk
        // has no last-position logits worth scoring, and a resume that
        // replays generated tokens ends on one of them, not on the prompt.
        seq.label_scoring =
            (req.label_scoring.clone()).filter(|_| ends_prompt && req.generated_tokens.is_empty());
        // Copy only the images whose placeholder run intersects this step's
        // vision window: an image entirely ahead of it belongs to a later
        // chunk (that chunk encodes it), one entirely behind is already in KV.
        // Keep full image metadata for encoding and cache identity; assembly
        // slices the window's rows. Each copied image is Arc-backed (see
        // `EmbeddingSource`).
        if !req.images.is_empty() {
            let window = seq.vision_window();
            for img in &req.images {
                if !img.active_rows(window.start, window.end).is_empty() {
                    seq.images.push(img.clone());
                }
            }
        }
    } else {
        seq.active_tokens.extend_from_slice(&active);
    }
    seq
}

/// The EOS token ids grammar enforcement answers for. Every id the request can
/// terminate on must be here: a stop token missing from the grammar's alphabet is
/// permitted at every position, so the turn can end mid-document. None of them
/// is part of the vocab fingerprint, which hashes the vocabulary surface only.
#[must_use]
pub fn grammar_eos_tokens(eos_token_ids: &[i64]) -> Vec<u32> {
    let ids: Vec<u32> = eos_token_ids
        .iter()
        .filter_map(|&t| u32::try_from(t).ok())
        .collect();
    if ids.is_empty() { vec![0] } else { ids }
}

/// The grammar cache a weights directory gives a scheduler, or `None` when the
/// vocabulary cannot be recovered byte-exactly. That `None` is deliberately fatal
/// to enforcement: a mask over guessed token bytes would allow tokens the grammar
/// forbids, which is worse than refusing to enforce.
fn load_grammar_cache(
    model: &str,
    weights_dir: Option<&std::path::Path>,
    eos_tokens: &[u32],
    max_bytes: usize,
) -> (Option<GrammarCache>, Option<Vec<u8>>) {
    let Some(vocab) = load_grammar_vocab(model, weights_dir, eos_tokens) else {
        return (None, None);
    };
    let fingerprint = Some(formatspec_engine::vocab_fingerprint(&vocab).to_vec());
    let cache = grammar_cache_with_budget(&vocab, GRAMMAR_CACHE_CAPACITY, max_bytes);
    if cache.is_some() {
        tracing::info!(
            capacity = GRAMMAR_CACHE_CAPACITY,
            max_bytes,
            "grammar: template cache bounds (max_bytes 0 is count-only)"
        );
    }
    (cache, fingerprint)
}

#[must_use]
pub fn grammar_cache_for(vocab: &VocabInfo, capacity: usize) -> Option<GrammarCache> {
    grammar_cache_with_budget(vocab, capacity, 0)
}

/// [`grammar_cache_for`], also evicting templates until their compiled grammars
/// fit in `max_bytes`; `0` bounds by count alone.
#[must_use]
pub fn grammar_cache_with_budget(
    vocab: &VocabInfo,
    capacity: usize,
    max_bytes: usize,
) -> Option<GrammarCache> {
    let backend = build_grammar_backend(vocab)?;
    Some(GrammarCache::with_limits(backend, capacity, max_bytes))
}

/// Read the vocabulary a grammar backend indexes, or warn and give up.
fn load_grammar_vocab(
    model: &str,
    weights_dir: Option<&std::path::Path>,
    eos_tokens: &[u32],
) -> Option<VocabInfo> {
    if model.is_empty() {
        return None;
    }
    match crate::formatspec_vocab::load_vocab(model, weights_dir, eos_tokens) {
        Ok(vocab) => Some(vocab),
        Err(error) => {
            tracing::warn!("grammar: no vocabulary for enforcement: {error:#}");
            None
        }
    }
}

fn build_grammar_backend(vocab: &VocabInfo) -> Option<Arc<dyn formatspec_engine::GrammarBackend>> {
    let vocab_size = vocab.vocab_size.get();
    match XgrammarBackend::try_new(vocab) {
        Ok(backend) => {
            tracing::info!(vocab_size, "grammar: backend ready");
            Some(Arc::new(backend))
        }
        Err(error) => {
            tracing::warn!("grammar: failed to build the grammar backend: {error}");
            None
        }
    }
}

/// Compute the vocab fingerprint for `model`'s vocabulary, resolving the model
/// itself — for tests and tooling holding a model name and no engine. A running
/// engine reports [`Scheduler::grammar_vocab_fingerprint`], and grammar
/// capability is [`Scheduler::grammar_backend_loaded`].
#[must_use]
pub fn vocab_fingerprint(model: &str, eos_tokens: &[u32]) -> Option<Vec<u8>> {
    // Name-only, so only installed family tables answer; a running engine
    // also reads the weights directory (see `load_grammar_cache`).
    vocab_fingerprint_in(model, None, eos_tokens)
}

/// As [`vocab_fingerprint`], also reading `weights_dir`'s tokenizer for a
/// model no installed family table answers, as a running engine does.
#[must_use]
pub fn vocab_fingerprint_in(
    model: &str,
    weights_dir: Option<&std::path::Path>,
    eos_tokens: &[u32],
) -> Option<Vec<u8>> {
    if model.is_empty() {
        return None;
    }
    match crate::formatspec_vocab::load_vocab(model, weights_dir, eos_tokens) {
        Ok(vocab) => Some(formatspec_engine::vocab_fingerprint(&vocab).to_vec()),
        Err(e) => {
            tracing::info!("grammar: no vocab fingerprint for {model}: {e:#}");
            None
        }
    }
}

/// Route a grammar-admission failure by its class, not its text: only a request
/// the client can fix becomes `invalid_argument`. A wire disagreement is a
/// deployment fault and an engine fault is ours, so both end the stream
/// `internal`.
fn grammar_stream_error(error: &GrammarAdmissionError) -> StreamError {
    match error {
        GrammarAdmissionError::Reject(_) => StreamError::InvalidGrammar(error.to_string()),
        _ => StreamError::GrammarEnforcementFailed(error.to_string()),
    }
}

/// A stable 64-bit name for a grammar's wire frame (FNV-1a), so a request's
/// finish line and the rejection line for the same schema join on one key.
fn grammar_id(grammar: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in grammar.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    hash
}

/// The metric class for an admission failure, from the error's routing class
/// so it cannot drift from the status the client sees.
fn compile_failure_class(error: &GrammarAdmissionError) -> GrammarCompileFailureClass {
    match error {
        GrammarAdmissionError::Reject(CompileRejectReason::TooLarge { .. }) => {
            GrammarCompileFailureClass::TooLarge
        }
        GrammarAdmissionError::Reject(_) => GrammarCompileFailureClass::Uncompilable,
        GrammarAdmissionError::Protocol(_) => GrammarCompileFailureClass::Protocol,
        // `GrammarAdmissionError` is `non_exhaustive`; a class added later is
        // ours to notice, not a client's.
        _ => GrammarCompileFailureClass::Internal,
    }
}

/// How a suspended gate reacts to `tok`: `None` leaves the row free, `Some(fed)`
/// flips it to enforcing, feeding the token to the matcher when `fed`. The live
/// walk and the speculative one both read this, so they cannot drift.
fn suspended_flip(gate: &Gate, tok: i64) -> Option<bool> {
    if gates_on(&gate.trigger, tok) {
        Some(true)
    } else if gate.trigger.is_empty() && gates_on(&gate.suspend_until, tok) {
        Some(false)
    } else {
        None
    }
}

/// Whether the matcher has nothing legal left to accept: the grammar completed
/// and no token, EOS included, extends it.
fn constraint_is_spent(session: &mut MatcherSession, size: GrammarSizeBucket) -> bool {
    // Refusal can also mean the sampled token violated a still-live grammar.
    // A completed root with a legal continuation must remain enforced.
    matches!(session.is_complete_without_stop_token(), Ok(true))
        && matches!(timed_fill(session, 0, size).outcome, MaskOutcome::Complete)
}

fn advance_constraint(constraint: &mut GrammarConstraint, tok: i64) -> Option<String> {
    match constraint.state {
        GateState::Enforcing => consume_grammar_token(&mut constraint.session, tok),
        GateState::Suspended => match suspended_flip(&constraint.gate, tok) {
            Some(fed) => {
                constraint.state = GateState::Enforcing;
                fed.then(|| consume_grammar_token(&mut constraint.session, tok))
                    .flatten()
            }
            None => None,
        },
    }
}

/// Feed one sampled token to the matcher. Returns a failure message when
/// the grammar rejects the token.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "sampled token ids are non-negative and fit in u32"
)]
fn consume_grammar_token(session: &mut MatcherSession, tok: i64) -> Option<String> {
    if session.try_consume_tokens(&[TokenId(tok as u32)]) == 1 {
        return None;
    }
    let detail = session.error().map_or_else(
        || "not allowed at this state".to_string(),
        ToString::to_string,
    );
    Some(format!("grammar rejected token {tok}: {detail}"))
}

/// State snapshot taken under a single `RequestManager` lock for use in
/// `advance`. Holds only what the rest of the loop needs to read; all
/// further mutations go back through the manager.
struct AdvanceLifecycle {
    processed_prompt_tokens: usize,
    prompt_len: usize,
    stream: Option<Arc<engine_core::async_token_stream::AsyncTokenStream>>,
}

enum AdvanceOutcome {
    Active,
    Recycled,
    /// The device consumed a suffix the request did not commit.
    Recompute,
    Terminated,
    /// A grammar matcher rejected the sampled token. The sequence must be
    /// force-terminated with a `GrammarEnforcementFailed` error rather than
    /// continuing unconstrained. Carries the failure detail for the stream.
    GrammarFailed {
        detail: String,
        position: GrammarFailurePosition,
    },
    /// Streaming a committed token failed terminally (the consumer's bounded
    /// ring filled, or it closed the stream). The sequence is terminated with
    /// this error rather than silently dropping the token (DISTINF-200).
    StreamFailed(StreamError),
}

/// Result of appending one committed token in [`Scheduler::append_one_with_termination`].
/// Distinguishes a clean termination boundary from a terminal delivery
/// failure so the multi-token commit walk stops at the first failure and the
/// stream is finalized with the right finish reason (DISTINF-200).
enum AppendOutcome {
    /// Token committed (and streamed if past the high-water mark); keep going.
    Continue,
    /// Appended and hit a clean boundary (EOS, max tokens, KV/LUT capacity).
    Terminated,
    /// Nothing was appended: finalizes like [`Self::Terminated`], but a walk
    /// counting commits must skip it (DISTINF-199).
    Discarded,
    /// Delivery to the stream failed terminally; finalize with this error.
    DeliveryFailed(StreamError),
}

fn req_snapshot_for_advance(req: &Request) -> AdvanceLifecycle {
    AdvanceLifecycle {
        processed_prompt_tokens: req.processed_prompt_tokens,
        // Prefill completes at the recompute-aware target: prompt length, or
        // prompt + generated for a recompute resume.
        prompt_len: req.prefill_target_len(),
        stream: req.stream.clone(),
    }
}

#[cfg(test)]
#[path = "scheduler/api_tests.rs"]
mod api_tests;
#[cfg(test)]
#[path = "scheduler/clock_seam_tests.rs"]
mod clock_seam_tests;
#[cfg(test)]
#[path = "scheduler/construct_snapshot_bench.rs"]
mod construct_snapshot_bench;
#[cfg(test)]
#[path = "scheduler/import_reservation_grammar_tests.rs"]
mod import_reservation_grammar_tests;
#[cfg(test)]
#[path = "scheduler_tests.rs"]
mod tests;
