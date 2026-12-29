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
//! Request ownership and completion-driven scheduling for a pipeline replica.
//!
//! The coordinator owns page ids through one `engine_kv::pool::Engine` built
//! from the stages' agreed plan: it admits, grows, commits and releases
//! requests in the pool, and sends each stage the little page ids of every
//! leaf. It needs no device. With `--dkv-endpoint` it also drives the stages'
//! dKV tiers ([`tier`]).

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use engine_core::{
    AsyncTokenStream, CapacitySnapshot, EngineError, EngineHandle, GrammarSpec, KvStats,
    PrefillRefusal, PrefillRefusalReason, RequestId, RequestTracker, SamplerConfig,
    SamplerOverrides, StreamError, SubmitKind,
    disagg::{Disaggregation, KvExport, KvTransferError},
    engine_handle::{DisaggRoles, ExportRelease, KvExportHandle},
    media_ingest::PreparedMedia,
    request::{EmbeddingSource, RequestImage, media_hash_spans},
};
use engine_kv::pool::{
    Admit, Demand, Engine, EngineConfig, Event, LeafId, LeafKind, LittleId, LoadId, LoadOutcome,
    Oom, Plan, Refusal, Release, ReqId, RungSaves, SaveId, TierPresence,
    accounting::huge_pages_needed,
    ops::Op,
    recurrent::{Phase, Stamp},
    request::GrowError,
    window_start_page,
};
use engine_pp::{
    client::WorkerClients,
    coordinator::Coordinator,
    tier::{TierCall, TierClient, TierReply},
};
use engine_proto::v1::{
    PipelineIdentity, PipelineKvOp, PipelinePageTable, PipelineRow, PipelineSampling,
};
use engine_rt::{PipelineMedia, PipelineMediaGuard};
use engine_telemetry::metrics::{
    PipelineBacklog, PipelinePredictionOutcome, PipelineRefusal, PrefixTierTokens,
    record_pipeline_admission_refusal,
};
use page_hash::{MediaHashSpan, PageKey};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

mod admission;
pub mod agreement;
pub mod export;
mod retention;
#[cfg(feature = "dkv")]
pub mod stage_gather;
pub mod stage_tier;
pub mod startup;
pub mod tier;

use admission::{ActiveSeat, Drains, Gauges, LOAD_DELAY_MARGIN, LookupMissShare, QueueSlot};

/// A request's fixed cost in prompt-token equivalents (scheduling it, its last
/// chunk's trip through the stages, minting its export) when the deployment
/// gives none: MiniMax-M3.1 on eight stages, about 15 ms of pod time a request
/// at 178K tokens/s, as the DI admission simulation fitted it.
pub const DEFAULT_REQUEST_OVERHEAD_TOKENS: u64 = 2_700;
/// The largest fixed cost startup takes: a million tokens of compute per
/// request is a misfit, not a per-request cost.
pub const MAX_REQUEST_OVERHEAD_TOKENS: u64 = 1 << 20;
/// Full chunks past its committed length that a request's tickets in flight
/// may reach on a plan with a window leaf. Admission reserves each window
/// leaf for its window plus that span, so this bounds what overlapping
/// chunks cost there; a full leaf reserves the whole context either way.
const WINDOW_SPAN_CHUNKS: usize = 4;
use tier::{CoordinatorTier, TierEvent};

/// A stage tier ([`tier`], [`stage_tier`]) and a disaggregation export
/// ([`export`]) are PP-only paths over the unified pool. The export and a dKV
/// tier need the `dkv` build. The in-process host/disk tier
/// (`--host-offload-max-gb`) is served by each stage over its own arena, driven
/// through the same calls as a dKV tier, and the two exclude each other: one
/// tier serves a cache. Refused at boot so no run silently serves without what
/// it asked for.
///
/// # Errors
/// Names the flag that asked for the export or a tier.
pub fn tier_and_export_refusal(
    disagg_export: bool,
    dkv_endpoint: Option<&str>,
    host_tier: bool,
) -> Result<(), String> {
    if disagg_export && !cfg!(feature = "dkv") {
        return Err("--disagg-export needs a pipeline binary built with the `dkv` feature".into());
    }
    if host_tier && dkv_endpoint.is_some() {
        return Err(
            "--host-offload-max-gb and --dkv-endpoint are mutually exclusive: one tier serves a \
             cache"
                .into(),
        );
    }
    if dkv_endpoint.is_some() && !cfg!(feature = "dkv") {
        return Err("--dkv-endpoint needs a pipeline binary built with the `dkv` feature".into());
    }
    Ok(())
}

/// What the coordinator reads of a pipeline's stages: their count, the
/// capacities they were compiled for, the KV leaves they share, and how the
/// last stage speculates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineShape {
    pub stages: usize,
    /// The rows one ticket holds at most.
    pub max_rows: usize,
    /// The tokens one ticket holds at most.
    pub max_tokens: usize,
    /// The tokens one request holds at most.
    pub max_context: usize,
    pub page_size: usize,
    /// The pipeline's KV leaves, which lead the agreed plan: every leaf any
    /// stage holds, a KV group's ring among them, but the verify ring a
    /// self-drafting last stage appends, a scratch leaf the hand-off never
    /// carries.
    pub leaves: usize,
    /// `None` without speculation on the last stage.
    pub speculation: Option<ShapeSpeculation>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeSpeculation {
    /// Drafts the last stage verifies per row.
    pub draft_width: usize,
    /// Acceptance rejection-samples each draft, so sampled requests serve;
    /// otherwise it takes the target's argmax.
    pub stochastic: bool,
    /// The last stage's draft head reads each position's successor token, so
    /// a prompt chunk that starts after cached tokens replays the last cached
    /// position.
    pub replays_successors: bool,
    /// A stage before the last holds recurrent state, which advances over
    /// every draft with no ring to roll a rejected one back, so the drafts
    /// serve only a decoder, which verifies them with its own ring.
    pub drafts_for_decoder: bool,
}

impl PipelineShape {
    /// Drafts the last stage verifies per row; zero without speculation.
    #[must_use]
    pub fn draft_width(&self) -> usize {
        self.speculation.map_or(0, |spec| spec.draft_width)
    }

    fn drafts_for_decoder(&self) -> bool {
        self.speculation.is_some_and(|spec| spec.drafts_for_decoder)
    }
}

#[allow(
    clippy::struct_excessive_bools,
    reason = "independent serving capabilities"
)]
pub struct PipelineServingConfig {
    pub identity: PipelineIdentity,
    pub shape: PipelineShape,
    /// The agreed plan: one leaf per KV group (ratios), the agreed `M`, the
    /// prefix-caching flag and the seated cap (the compiled row capacity).
    pub plan: Plan,
    pub window: usize,
    /// Requests that wait for a seat and pages instead of failing at once.
    /// Zero refuses every request that does not fit when it arrives.
    pub admission_queue: usize,
    /// The most requests loading, computing or minting their export at once
    /// (`--pp-active-seats`); a published export a decoder has yet to read
    /// does not count. Zero uses the compiled seat count.
    pub active_seats: usize,
    /// The longest a request's predicted load delay may be
    /// (`--pp-max-load-delay-ms`): one predicted past it is refused, before a
    /// stream when the work ahead alone is too much, else once its
    /// arrival-time lookup priced it. `None` predicts but refuses nothing.
    pub max_load_delay: Option<Duration>,
    /// A request's fixed cost in prompt-token equivalents
    /// (`--pp-request-overhead-tokens`), added to its uncached tokens
    /// wherever the load-delay prediction prices work. Fit per model: pod
    /// time per request over pod time per token.
    pub request_overhead_tokens: u64,
    /// The work per second (`--pp-nominal-drain-tps`) predictions price at
    /// before the coordinator has seen its ticket window full, and the least
    /// they price at after. `None` refuses nothing on prediction until then.
    pub nominal_drain_tps: Option<u64>,
    pub microbatch_rows: usize,
    /// Tokens per work ticket, at most the compiled `max_tokens`; 0 uses it.
    pub token_budget: usize,
    /// A prompt's next chunk takes a ticket while its earlier ones are in
    /// flight (`--pp-overlap-prompt-chunks`), so a long prompt's chunks run on
    /// several stages at once, within its share of the window.
    pub overlap_prompt_chunks: bool,
    pub vocab_size: usize,
    pub eos: Vec<i64>,
    pub progress_timeout: Duration,
    /// Timeout for polling reader notices.
    pub export_call_timeout: Duration,
    /// How long a dKV load, save or poll call waits for a stage's answer
    /// (`--pp-tier-call-timeout-secs`). A stage past it faults the tier.
    pub tier_call_timeout: Duration,
    /// One-token prefill: every request ends at its first sampled token and
    /// is charged no KV for it.
    pub prefill_only: bool,
    /// Every stage hosts a dKV tier (`--dkv-endpoint`): the pool looks up,
    /// loads and saves prefixes through them ([`tier`]).
    pub dkv: bool,
    /// Writes the pages a hinted dKV peer filled back to every stage's own
    /// share (`--dkv-offload-peer-loads`). Off, those pages publish as pages
    /// the stages' own shares served do, saved and restored, and nothing past
    /// them waits for a write-back.
    pub peer_writeback: bool,
    /// Every stage hosts the in-process host/disk tier over its own arena
    /// (`--host-offload-max-gb`), driven through the same calls as the dKV
    /// tier. Unlike dKV it holds recurrent leaves' rungs, so the pool plans
    /// them too.
    pub host_tier: bool,
    /// The model names the tokens that open and close a reasoning span. It
    /// selects the refusal message for a thinking temperature.
    pub reasoning: bool,
    /// The sampling a request that sets none takes: the supervisor's sampling
    /// flags, else the artifact's `sampling_defaults`. Its seed starts the
    /// seeds that unseeded requests get, one each.
    pub sampler: SamplerConfig,
    /// Exports each prompt's pages to a complete decoder (`--disagg-export`).
    pub export: Option<export::PipelineExportConfig>,
    /// Where the first stage, which encodes images with the artifact's
    /// vision graph, reads each request's. `None` refuses requests with media.
    pub media: Option<Arc<PipelineMedia>>,
}

impl PipelineServingConfig {
    /// Whether every stage hosts a tier the pool plans through: dKV or the
    /// in-process host tier.
    #[must_use]
    pub fn tiered(&self) -> bool {
        self.dkv || self.host_tier
    }

    /// Drafts the last stage verifies per row; zero without speculation.
    fn draft_width(&self) -> usize {
        self.shape.draft_width()
    }

    fn seats(&self) -> usize {
        self.plan.max_batch_size as usize
    }

    /// The active-seat cap in force.
    fn active_cap(&self) -> usize {
        if self.active_seats == 0 {
            self.seats()
        } else {
            self.active_seats
        }
    }

    /// The most tickets one prompt keeps in flight: the window when its
    /// chunks overlap, else one.
    fn prompt_tickets(&self) -> usize {
        if self.overlap_prompt_chunks {
            self.window
        } else {
            1
        }
    }

    /// Tokens one ticket takes of a request.
    fn chunk(&self) -> usize {
        if self.token_budget == 0 {
            self.shape.max_tokens
        } else {
            self.token_budget
        }
    }

    /// See [`ShapeSpeculation::replays_successors`].
    fn replays_successors(&self) -> bool {
        self.shape
            .speculation
            .is_some_and(|spec| spec.replays_successors)
    }
}

struct Submission {
    /// Counts channel, waiting, and resident requests until their pages retire.
    _admission: OwnedSemaphorePermit,
    /// Counts channel, waiting and active requests against the active-seat
    /// cap; admission moves it into the request's [`ActiveSeat`].
    cap_permit: Option<OwnedSemaphorePermit>,
    /// Arrival at the engine, before the submission queue.
    submitted_at: Instant,
    /// The load delay predicted for it as it joined the waiting list; `None`
    /// when no rate priced it.
    predicted: Option<Duration>,
    key: u64,
    /// The prompt token where a test makes this request's `grow` come up
    /// short ([`PipelineEngine::short_grow_next_for_test`]).
    #[cfg(any(test, feature = "test-util"))]
    short_grow_at: Option<usize>,
    /// The prompt and then each generated token, checked against the
    /// vocabulary and converted once at submission: the pool keys its prefix
    /// chain on them, and stage 0 embeds them.
    tokens: Vec<u32>,
    /// The most pages the request can hold at once, per leaf, and whether
    /// that is more than the pool holds; sized once, on arrival.
    peak: Demand,
    never_fits: bool,
    /// The most tokens it can hold KV for, which sized `peak`: a window
    /// leaf keeps every page its last query reads until the request ends.
    held_tokens: u32,
    max_new_tokens: usize,
    ignore_eos: bool,
    /// Resolved base parameters; each sampled step advances the seed.
    sampling: SamplerConfig,
    tracker: Option<Arc<RequestTracker>>,
    stream: Arc<AsyncTokenStream>,
    /// Every stage's answer to the tier lookup, once it arrived.
    presence: Option<TierPresence>,
    /// The request exports its prompt's pages instead of sampling.
    export: Option<Arc<KvExport>>,
    /// Its share of the queue gauges until it is seated.
    queued: Option<QueueSlot>,
    /// With a tier: the device-resident prefix when the request arrived,
    /// in pages. Any of it outside the hit at seating lost a page to eviction
    /// while the request waited.
    arrival_device_pages: Option<u32>,
    /// The lookup's chain keys, kept to price the presence it returns and to
    /// measure it against the device again at seating.
    lookup_keys: Option<Arc<[PageKey]>>,
    /// The tier could add nothing on arrival, so the request queued without a
    /// lookup. [`admit_waiting`] sends one if the request has to wait.
    lookup_deferred: bool,
    /// The router's dKV cache hint, which every stage's tier lookup and load
    /// reads to find pages its own dKV lacks.
    dkv_cache_hint: Option<Arc<[u8]>>,
    /// Each image's first placeholder position and content key, which salt
    /// the prefix chain as a complete engine's pool salts it.
    media: Vec<MediaHashSpan>,
    /// Keeps the request's images where the first stage reads them until
    /// the request retires, after its last ticket.
    images: Option<PipelineMediaGuard>,
}

impl Submission {
    /// The tier's answer, when it reaches past what the device holds now, so
    /// admission plans a load from it. Asked at seating, because a page the
    /// device held at arrival may have been evicted since. Otherwise admission
    /// takes the device alone: a presence makes the pool skip the exact-end
    /// tail a hybrid's next turn resumes from, and a tier that adds nothing is
    /// not worth that.
    fn useful_presence(&self, pool: &KvPool) -> Option<&TierPresence> {
        let presence = self.presence.as_ref()?;
        let keys = self.lookup_keys.as_deref()?;
        let len = self.tokens.len();
        let device = pool.engine.resident_prefix_pages(keys, len);
        let joint = pool.engine.joint_hit_pages(keys, len, Some(presence));
        (pool.resume_at(joint) > pool.resume_at(device)).then_some(presence)
    }

    /// Its uncached prompt tokens, as its queue slot last priced them.
    fn uncached(&self) -> u64 {
        self.queued
            .as_ref()
            .map_or(self.tokens.len() as u64, QueueSlot::uncached)
    }

    /// Its uncached prompt tokens past `start`, where its prefill resumes.
    fn uncached_past(&self, start: usize) -> u64 {
        let prompt = self.tokens.len();
        (prompt - start.min(prompt)) as u64
    }

    fn price(&mut self, uncached: u64) {
        if let Some(queued) = &mut self.queued {
            queued.set_uncached(uncached);
        }
    }

    /// Revises its queued uncached tokens to what resuming at `start` leaves.
    fn price_from(&mut self, start: usize) {
        self.price(self.uncached_past(start));
    }

    fn fail(&self, error: StreamError) {
        if let Some(export) = &self.export {
            export.publish(Err(KvTransferError::Cancelled));
        }
        finish_stream(&self.stream, self.tracker.as_ref(), Some(error));
    }
    fn finish(&self) {
        finish_stream(&self.stream, self.tracker.as_ref(), None);
    }
}

fn finish_stream(
    stream: &AsyncTokenStream,
    tracker: Option<&Arc<RequestTracker>>,
    error: Option<StreamError>,
) {
    if !stream.is_done()
        && let Some(tracker) = tracker
    {
        tracker.finish_request();
    }
    if let Some(error) = error {
        stream.fail(error);
    } else {
        stream.mark_done();
    }
}

#[allow(clippy::struct_excessive_bools, reason = "independent request phases")]
struct RequestState {
    submission: Submission,
    /// The seat it holds until it retires, which names its row in the state
    /// the last stage's graph keeps (`PipelineRow.seat`).
    seat: u32,
    /// Held until the request's export is published (or abandoned) and only
    /// its pages remain, or until it retires.
    active: Option<ActiveSeat>,
    /// Prompt pages the request read from the pool's prefix cache.
    hit_pages: usize,
    cached: usize,
    /// Its request-private windows rebuild below the hit
    /// (`Admitted::replays_window`).
    replays: bool,
    /// The hit a replay resumes below and where it resumed, which its prefill
    /// rows carry as their `write_floor` and `window_start`; 0 when it does
    /// not replay.
    write_floor: usize,
    window_start: usize,
    /// Chain page indices of `cached` the stages' tiers load, not the pool's
    /// prefix cache, deduplicated across leaves.
    tier_pages: Vec<u32>,
    /// The drafts the last stage proposed for this request's next step;
    /// empty until a step under speculation proposes them.
    drafts: Vec<i64>,
    /// The step its next ticket carries.
    step: u64,
    generated: usize,
    /// Its tickets in flight.
    in_flight: usize,
    /// Where its newest ticket's chunk ends; read only while `in_flight > 0`.
    dispatched: usize,
    done: bool,
    /// Its prefix is loading from the stages' tiers: not dispatchable yet.
    loading: bool,
    /// The published handle pins the request pages until its readers settle.
    hold: Option<retention::ExportHold>,
    /// Device ops the pool queued for the request's recurrent rows (a fresh
    /// row's zero, a prefix hit's restore) that its next ticket carries to
    /// the stages.
    kv_ops: Vec<PipelineKvOp>,
    /// The forwards its tickets in flight were stamped as, oldest first; each
    /// commit retires the oldest.
    forwards: VecDeque<u64>,
    admitted_at: Instant,
    first_dispatch: Option<Instant>,
    prefill_ready_at: Option<Instant>,
}

struct PrefillTiming {
    ttft: Duration,
    execution: Option<Duration>,
}

impl RequestState {
    /// Returns false if this row failed and dispatch should skip it.
    ///
    /// `outstanding` is [`KvPool::outstanding`] over every seated request,
    /// this one included, no lower than the pool stands. The grow keeps it
    /// so. It may be `None` for a grow that takes no page.
    fn grow(
        &mut self,
        pool: &mut KvPool,
        end: usize,
        oldest_query: usize,
        outstanding: Option<&mut Demand>,
    ) -> Result<bool, String> {
        #[cfg(any(test, feature = "test-util"))]
        let forced_short = self.submission.short_grow_at == Some(self.next_start());
        #[cfg(not(any(test, feature = "test-util")))]
        let forced_short = false;
        let grown = if forced_short {
            Err(GrowError::Oom(Oom {
                leaf: LeafId(0),
                deficit: 1,
            }))
        } else {
            pool.engine.grow_reserved(
                ReqId(self.submission.key),
                u32::try_from(end).map_err(|e| e.to_string())?,
                u32::try_from(oldest_query).map_err(|e| e.to_string())?,
                outstanding,
            )
        };
        match grown {
            Ok(()) => Ok(true),
            Err(GrowError::Oom(short)) => {
                tracing::error!(request = self.submission.key, %short, "pipeline KV reservation exhausted");
                record_pipeline_admission_refusal(PipelineRefusal::GrowShortfall);
                // Earlier chunks may still be running. Normal retirement waits
                // until every stage has stopped using the request's pages.
                self.done = true;
                self.submission.fail(StreamError::KvAdmissionExhausted);
                Ok(false)
            }
            Err(error) => Err(format!("reserved KV pages were not available: {error}")),
        }
    }

    /// Where its next chunk starts: past its tickets in flight, or at the
    /// committed length.
    fn next_start(&self) -> usize {
        if self.in_flight > 0 {
            self.dispatched
        } else {
            self.cached
        }
    }

    /// Whether it may take another ticket now: one with nothing in flight,
    /// or the next chunk of its prompt while under `cap` tickets and short of
    /// `span` tokens past its committed length. A chunk that reaches the
    /// prompt's end samples or exports, so nothing follows it until it
    /// commits.
    fn dispatchable(&self, cap: usize, span: usize) -> bool {
        self.in_flight == 0
            || (self.in_flight < cap
                && self.dispatched < self.submission.tokens.len().min(self.cached + span))
    }

    /// Whether its prompt still has chunks to send, so it counts toward the
    /// prompts sharing the window.
    fn has_chunks_left(&self) -> bool {
        !self.done
            && !self.loading
            && self.generated == 0
            && self.next_start() < self.submission.tokens.len()
    }

    /// Marks a dispatch at `now`, returning the request's realized load delay
    /// (arrival to first dispatch) on its first.
    fn observe_dispatch(&mut self, now: Instant) -> Option<Duration> {
        if self.first_dispatch.is_some() {
            return None;
        }
        self.first_dispatch = Some(now);
        Some(now.duration_since(self.submission.submitted_at))
    }

    /// Ends the request's tier load at `now`, returning how long it took since
    /// admission posted it; `None` when it had nothing to load.
    fn observe_loaded(&mut self, now: Instant) -> Option<Duration> {
        std::mem::take(&mut self.loading).then(|| now.duration_since(self.admitted_at))
    }

    fn observe_prefill_ready(&mut self, now: Instant) -> Option<PrefillTiming> {
        if self.done
            || self.submission.export.is_none()
            || self.cached != self.submission.tokens.len()
            || self.prefill_ready_at.is_some()
        {
            return None;
        }
        let received = self
            .submission
            .tracker
            .as_ref()
            .map_or(self.submission.submitted_at, |tracker| {
                tracker.request_received()
            });
        self.prefill_ready_at = Some(now);
        Some(PrefillTiming {
            ttft: now.duration_since(received),
            execution: self.first_dispatch.map(|start| now.duration_since(start)),
        })
    }
}

#[derive(Default)]
struct CancelState {
    // Includes submissions in the channel, waiting for a seat or looking up dKV.
    active: BTreeMap<u64, Option<Arc<KvExport>>>,
    canceled: BTreeSet<u64>,
}

#[derive(Default)]
struct ShutdownState {
    stopped: AtomicBool,
    notify: Notify,
    error: Mutex<Option<String>>,
}

/// Prefix-cache resets for the loop to run, each with its reply.
type PrefixCacheResets = mpsc::UnboundedReceiver<oneshot::Sender<usize>>;

/// The coordinator's pool: admission is gated on the worst case of every
/// request it seats, so a seated request's later `grow` should not run out of
/// pages (nothing preempts in a pipeline). If it does, `dispatch` fails that
/// request alone with `KvAdmissionExhausted`.
struct KvPool {
    engine: Engine,
}

impl KvPool {
    /// Reads the connector-only prefix-hit mode from the environment, as a
    /// complete engine's pool does, so one recipe forces the same hits
    /// through the tier on either.
    fn new(plan: Plan) -> Self {
        Self::with_env(plan, &EngineConfig::from_env())
    }

    /// Takes only the connector-only prefix-hit mode from `env`. Exact-end
    /// tails keep the plan's default: a tail hit resumes inside a page the
    /// pool copies into the request's own, and admission drops that copy
    /// because no stage runs it.
    ///
    /// Huge-page compaction is off: a move is a device copy each stage would
    /// have to run on its own shard before the coordinator switches the page
    /// ids it sends, and no stage runs the coordinator's ops, so the stages'
    /// page placement would diverge from the ids they are sent.
    fn with_env(plan: Plan, env: &EngineConfig) -> Self {
        let config = EngineConfig {
            only_tier_hits: env.only_tier_hits,
            max_huge_blocks_compacted_per_step: 0,
            ..EngineConfig::default()
        };
        if config.only_tier_hits {
            tracing::info!(
                env = "MODULAR_ONLY_USE_KV_CONNECTOR_LAST_LEVEL_CACHE",
                "PP connector-only prefix hits: a device-resident page serves no hit, \
                 so every prefix hit comes through the stages' dKV tier"
            );
        }
        Self {
            engine: Engine::new(plan, config),
        }
    }

    fn plan(&self) -> &Plan {
        self.engine.plan()
    }

    /// Exports the pool as `max.kv.*`, the series a complete engine's pool
    /// exports: gauges as sampled, counters as the delta since `prev`, which
    /// this snapshot replaces. Stages 1+ run no exporter, and every stage's
    /// pages are the ids this pool hands out, so this is the pipeline's view.
    fn record_metrics(&self, prev: &mut Option<KvStats>) {
        let stats = engine_kv::engine_stats(&self.engine);
        stats.record_metrics(prev.as_ref());
        *prev = Some(stats);
    }

    /// Where a prompt resumes on a hit of `hit_pages`, as admission seats it:
    /// a hit that replays a window it rebuilds resumes that window below
    /// itself.
    fn resume_at(&self, hit_pages: u32) -> usize {
        let hit = hit_pages as usize * self.plan().page_size as usize;
        if self.engine.hit_replays_window(hit_pages) {
            replay_floor(self.plan(), hit)
        } else {
            hit
        }
    }

    /// Tokens past its committed length that a request's tickets in flight
    /// may reach: the ticket cap's worth of chunks, at most
    /// [`WINDOW_SPAN_CHUNKS`] of them when a window leaf must be reserved
    /// for the span.
    fn in_flight_span(&self, config: &PipelineServingConfig) -> usize {
        let windowed = self
            .plan()
            .leaves
            .iter()
            .any(|leaf| matches!(leaf.class.kind(), LeafKind::Window { .. }));
        let tickets = config.prompt_tickets();
        config.chunk()
            * if windowed {
                tickets.min(WINDOW_SPAN_CHUNKS)
            } else {
                tickets
            }
    }

    /// Pages a request of `held_tokens` can hold at once when its tickets in
    /// flight cover at most `in_flight_tokens`: every page of a full leaf,
    /// and of a window leaf the window plus those tokens (the pages the oldest
    /// chunk's first query reads through the newest chunk's last).
    fn peak(&self, held_tokens: usize, in_flight_tokens: usize) -> Demand {
        let plan = self.plan();
        let page = plan.page_size as usize;
        let total = held_tokens.div_ceil(page);
        let mut demand = Demand::zeros(plan.leaves.len());
        for leaf in &plan.leaves {
            let pages = match leaf.class.kind() {
                LeafKind::Window { tokens } => {
                    total.min((tokens as usize + in_flight_tokens).div_ceil(page) + 2)
                }
                _ => total,
            };
            demand.add(leaf.id, u32::try_from(pages).unwrap_or(u32::MAX));
        }
        demand
    }

    /// What the seated requests may still take: their worst case less what
    /// they hold now.
    fn outstanding(&self, requests: &BTreeMap<u64, RequestState>) -> Demand {
        let mut out = Demand::zeros(self.plan().leaves.len());
        let page = self.plan().page_size;
        for (key, request) in requests {
            let held = self.engine.request(ReqId(*key));
            let held_tokens = request.submission.held_tokens;
            for leaf in &self.plan().leaves {
                // A window releases the pages behind its last query's window as
                // it slides, and a released page frees a slot only when no
                // other request reads it. Pages it keeps to the end free
                // nothing before it finishes, so they count for every reader.
                let have = held.map_or(0, |r| {
                    let slots = &r.slots[leaf.id.index()];
                    let LeafKind::Window { tokens: window } = leaf.class.kind() else {
                        return slots.held().count();
                    };
                    let keep_from = if request.next_start() >= held_tokens as usize {
                        // Every chunk is dispatched, so no grow slides it.
                        0
                    } else {
                        window_start_page(window, held_tokens.saturating_sub(1), page)
                    };
                    // Slots below `reclaimed` are null.
                    slots
                        .pages
                        .iter()
                        .enumerate()
                        .skip(slots.reclaimed as usize)
                        .filter(|&(p, id)| {
                            !id.is_null()
                                && (p >= keep_from as usize
                                    || self.engine.pool().meta(leaf.id, *id).refcnt == 1)
                        })
                        .count()
                });
                let mut left = request
                    .submission
                    .peak
                    .get(leaf.id)
                    .saturating_sub(u32::try_from(have).unwrap_or(u32::MAX));
                if matches!(leaf.class.kind(), LeafKind::Window { .. }) {
                    // A window allocates only the holes it may still fill and
                    // the pages past its top.
                    let (top, holes) = held.map_or((0, 0), |r| {
                        let slots = &r.slots[leaf.id.index()];
                        let from = slots.lo.max(slots.reclaimed) as usize;
                        let holes = slots.pages.iter().skip(from).filter(|id| id.is_null());
                        (slots.pages.len(), holes.count())
                    });
                    let to_reach = usize::try_from(held_tokens.div_ceil(page))
                        .unwrap_or(usize::MAX)
                        .saturating_sub(top)
                        + holes;
                    left = left.min(u32::try_from(to_reach).unwrap_or(u32::MAX));
                }
                out.add(leaf.id, left);
            }
        }
        out
    }

    /// The demand to grow request `key` through `end` against, or `None` for a
    /// grow inside its reach, which takes no page.
    ///
    /// `ticket` holds [`Self::outstanding`] for the rows of one ticket.
    /// Pricing walks every seated request's window pages, so a ticket does it
    /// once, for its first row that takes a page. Each grow then keeps the
    /// demand no lower than what its own row may still take, and another row's
    /// grow never raises what a request may take.
    fn price_grow<'a>(
        &self,
        requests: &BTreeMap<u64, RequestState>,
        key: u64,
        end: usize,
        oldest_query: usize,
        ticket: &'a mut Option<Demand>,
    ) -> Option<&'a mut Demand> {
        let within_reach = self.engine.grow_reach(ReqId(key)).is_some_and(|reach| {
            reach.covers(
                u32::try_from(end).unwrap_or(u32::MAX),
                u32::try_from(oldest_query).unwrap_or(u32::MAX),
            )
        });
        if within_reach {
            return None;
        }
        Some(ticket.get_or_insert_with(|| self.outstanding(requests)))
    }

    /// Evicts every cached page no request holds and returns how many. Pages
    /// a live request holds stay until it releases them.
    fn reset_prefix_cache(&mut self) -> usize {
        let dropped = self.engine.reset_prefix_cache();
        tracing::info!(pages_dropped = dropped, "pp prefix cache reset");
        dropped
    }

    /// One page table per leaf for a row computing `[cached, end)`: a full
    /// leaf from page 0, a window leaf from the first page the chunk's first
    /// query reads (absolute columns; the head the window left behind is not
    /// sent, so a stage maps it to the null page). A request-private window
    /// holds nothing below its replay start, and a replayed window (a
    /// `DSpark` draft's) nothing below the pages its prompt end reads, so
    /// their tables start at their first held page.
    fn page_tables(
        &self,
        id: ReqId,
        cached: usize,
        end: usize,
    ) -> Result<Vec<PipelinePageTable>, String> {
        let plan = self.plan();
        let page = plan.page_size;
        let request = self
            .engine
            .request(id)
            .ok_or("pool lost a seated request")?;
        let page_end = u32::try_from(end)
            .map_err(|e| e.to_string())?
            .div_ceil(page);
        let cached = u32::try_from(cached).map_err(|e| e.to_string())?;
        plan.leaves
            .iter()
            .map(|leaf| {
                if leaf.class.kind() == LeafKind::Recurrent {
                    // A recurrent leaf has no pages over positions: its table
                    // is the request's one live row, which the stage's graph
                    // reads and writes whatever the chunk's positions.
                    let live = self
                        .engine
                        .live_row(id, leaf.id)
                        .ok_or_else(|| format!("leaf {} holds no live row", leaf.name))?;
                    return Ok(PipelinePageTable {
                        cache_class: u32::from(leaf.id.0),
                        pages: vec![live.0],
                        start_position: 0,
                    });
                }
                let slots = &request.slots[leaf.id.index()].pages;
                if leaf.class.kind() == LeafKind::Scratch {
                    // A scratch leaf (a verify ring) is one page a request,
                    // whatever its positions.
                    let scratch = slots
                        .first()
                        .filter(|p| !p.is_null())
                        .map(|p| p.0)
                        .ok_or_else(|| format!("leaf {} holds no scratch page", leaf.name))?;
                    return Ok(PipelinePageTable {
                        cache_class: u32::from(leaf.id.0),
                        pages: vec![scratch],
                        start_position: 0,
                    });
                }
                let begin = match leaf.class.kind() {
                    LeafKind::Window { tokens } => window_start_page(tokens, cached, page),
                    _ => 0,
                };
                let begin = if leaf.class.cacheable() && !leaf.class.replayed_window() {
                    begin
                } else {
                    (begin..page_end)
                        .find(|&slot| slots.get(slot as usize).is_some_and(|p| !p.is_null()))
                        .unwrap_or(page_end)
                };
                let pages = (begin..page_end)
                    .map(|slot| {
                        slots
                            .get(slot as usize)
                            .filter(|p| !p.is_null())
                            .map(|p| p.0)
                            .ok_or_else(|| format!("leaf {} slot {slot} holds no page", leaf.name))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(PipelinePageTable {
                    cache_class: u32::from(leaf.id.0),
                    pages,
                    start_position: begin * page,
                })
            })
            .collect()
    }
}

#[allow(
    clippy::struct_excessive_bools,
    reason = "independent facts the submit path checks per request"
)]
pub struct PipelineEngine {
    submissions: mpsc::Sender<Submission>,
    /// Compiled seats plus the queue, over every request the loop holds.
    admission: Arc<Semaphore>,
    /// The active-seat cap plus the queue, over queued and active requests.
    active_admission: Arc<Semaphore>,
    gauges: Arc<Gauges>,
    canceled: Arc<Mutex<CancelState>>,
    live: Arc<AtomicBool>,
    next_request: AtomicU64,
    /// Where the next submitted request's `grow` comes up short, armed by a
    /// test; `usize::MAX` when unarmed.
    #[cfg(any(test, feature = "test-util"))]
    next_short_grow: std::sync::atomic::AtomicUsize,
    shutdown: Arc<ShutdownState>,
    vocab_size: usize,
    max_context: usize,
    prefill_only: bool,
    reasoning: bool,
    /// What a request's unset sampling fields resolve to.
    sampler: SamplerConfig,
    /// The next unseeded request's seed counter.
    next_seed: AtomicU64,
    /// The last stage speculates, accepting a draft only when it is the
    /// target's argmax.
    greedy_speculation: bool,
    /// The last stage speculates over a dKV tier, so a request that is not
    /// exported may not decode past its first token.
    drafts_for_decoder_only: bool,
    /// Reaches the loop that owns the prefix cache, `None` without one.
    prefix_cache_resets: Option<mpsc::UnboundedSender<oneshot::Sender<usize>>>,
    export: Option<export::PipelineExportConfig>,
    /// Handles (or 24-byte reservations) to release, each with whether it was
    /// never sent to a decoder.
    release_exports: ExportReleaseQueue,
    export_seats: usize,
    media: Option<Arc<PipelineMedia>>,
}

type ExportReleaseQueue = Arc<Mutex<Vec<Vec<u8>>>>;

impl PipelineEngine {
    /// `token` as the pool keys it, or `None` outside the vocabulary.
    fn vocabulary_id(&self, token: i64) -> Option<u32> {
        u32::try_from(token)
            .ok()
            .filter(|&t| (t as usize) < self.vocab_size)
    }

    /// `tokens` as the pool keys them, with room for `generated` more, or
    /// `None` when one lies outside the vocabulary.
    fn vocabulary_tokens(&self, tokens: &[i64], generated: usize) -> Option<Vec<u32>> {
        let mut out = Vec::with_capacity(tokens.len().saturating_add(generated));
        for &token in tokens {
            out.push(self.vocabulary_id(token)?);
        }
        Some(out)
    }

    /// The refusal for a full queue, with the coordinator's capacity and its
    /// estimate of when it has room.
    fn queue_full(&self) -> EngineError {
        record_pipeline_admission_refusal(PipelineRefusal::QueueFull);
        let capacity = self.gauges.snapshot();
        EngineError::PrefillRefused(PrefillRefusal {
            reason: PrefillRefusalReason::QueueFull,
            retry_after: admission::retry_after(&capacity),
            capacity,
        })
    }

    /// The refusal for a request the work already ahead of it puts past the
    /// load-delay budget, before its own share of the window is known.
    fn over_budget(&self) -> Option<EngineError> {
        let predicted = self
            .gauges
            .predict_load_delay(self.gauges.work_ahead(), 0)?;
        let retry_after = self.gauges.over_budget(predicted)?;
        record_pipeline_admission_refusal(PipelineRefusal::OverBudget);
        Some(EngineError::PrefillRefused(
            self.gauges
                .refusal(PrefillRefusalReason::OverBudget, retry_after),
        ))
    }

    /// Queues a never-sent export (its handle or reservation) for the loop to
    /// retire at the coordinator.
    fn queue_release(&self, bytes: Vec<u8>) -> bool {
        let mut queue = self
            .release_exports
            .lock()
            .expect("pipeline export release lock");
        if queue.contains(&bytes) {
            return true;
        }
        if queue.len() >= self.export_seats.saturating_mul(2) {
            return false;
        }
        queue.push(bytes);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_request(
        &self,
        tokens: &[i64],
        max_new_tokens: usize,
        ignore_eos: bool,
        grammar: Option<&GrammarSpec>,
        tracker: Option<Arc<RequestTracker>>,
        sampling: &SamplerOverrides,
        media: PreparedMedia,
        cache_salt: Option<&str>,
        export: Option<Arc<KvExport>>,
        dkv_cache_hint: Option<Arc<[u8]>>,
    ) -> Result<Arc<AsyncTokenStream>, EngineError> {
        if !self.live.load(Ordering::Acquire) {
            return Err(EngineError::EngineLoopStopped);
        }
        if grammar.is_some() {
            return Err(EngineError::RequestNotSupported(
                "PP constrained sampling".into(),
            ));
        }
        if export.is_none() && sampling.thinking_temperature.is_some() {
            return Err(EngineError::RequestNotSupported(if self.reasoning {
                "PP thinking_temperature".into()
            } else {
                "thinking_temperature on a model that names no reasoning tokens".into()
            }));
        }
        if export.is_none() && self.drafts_for_decoder_only && max_new_tokens > 1 {
            return Err(EngineError::RequestNotSupported(
                "PP decoding under speculation reserved for a decoder (a dKV tier, or \
                 GLM-5.3-Flash stages)"
                    .into(),
            ));
        }
        let mut overrides = sampling.clone();
        overrides.seed.get_or_insert_with(|| {
            crate::random_seed(self.next_seed.fetch_add(1, Ordering::Relaxed))
        });
        let parameters = overrides
            .resolve(&self.sampler)
            .map_err(EngineError::InvalidSampling)?;
        // Greedy acceptance keeps a draft only when it is the argmax, which
        // would serve a sampled request greedily.
        if parameters.temperature != 0.0 && self.greedy_speculation {
            return Err(EngineError::RequestNotSupported(
                "PP stochastic sampling under greedy speculation".into(),
            ));
        }
        // The tail's sampler sees one plan, not the request's history, so it
        // cannot count tokens. Only a penalty the request itself asks for is
        // refused: the boot drops the artifact's default (MXSERV-1186 tracks
        // carrying the history instead).
        if sampling.requests_penalty() {
            return Err(EngineError::RequestNotSupported(
                "PP sampling penalties".into(),
            ));
        }
        // `PipelineSampling` carries no min_p, so the tail cannot apply it.
        // Argmax keeps the top token whatever the threshold.
        if parameters.temperature != 0.0 && parameters.min_p > 0.0 {
            return Err(EngineError::RequestNotSupported("PP min_p".into()));
        }
        let id = self
            .next_request
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| EngineError::EngineShuttingDown)?;
        let stream = Arc::new(AsyncTokenStream::new(RequestId(id)));
        let unservable = |stream: Arc<AsyncTokenStream>| {
            finish_stream(
                &stream,
                tracker.as_ref(),
                Some(StreamError::KvFootprintUnservable(
                    "PP request exceeds compiled token/context bounds".into(),
                )),
            );
            Ok(stream)
        };
        let decode_tokens = if self.prefill_only { 0 } else { max_new_tokens };
        if tokens.is_empty()
            || tokens
                .len()
                .checked_add(decode_tokens)
                .is_none_or(|n| n > self.max_context)
        {
            return unservable(stream);
        }
        if max_new_tokens == 0 {
            if tokens.iter().any(|&t| self.vocabulary_id(t).is_none()) {
                return unservable(stream);
            }
            finish_stream(&stream, tracker.as_ref(), None);
            return Ok(stream);
        }
        // Before any per-token work and before the caller has a stream: a
        // request over budget or a full queue fails the RPC itself, so a
        // router can place the request elsewhere or answer 429 at once.
        if let Some(refusal) = self.over_budget() {
            return Err(refusal);
        }
        let (Ok(admission), Ok(cap_permit)) = (
            self.admission.clone().try_acquire_owned(),
            self.active_admission.clone().try_acquire_owned(),
        ) else {
            return Err(self.queue_full());
        };
        // One-token prefill holds no decode capacity: the request ends at the
        // token the prompt's last chunk samples.
        let budget = if self.prefill_only { 1 } else { max_new_tokens };
        let Some(converted) = self.vocabulary_tokens(tokens, budget) else {
            return unservable(stream);
        };
        let (mut media, images) = self.attach_media(id, media)?;
        media.extend(
            cache_salt
                .and_then(engine_core::cache_salt_key)
                .map(MediaHashSpan::cache_salt),
        );
        let queued = QueueSlot::new(&self.gauges, converted.len());
        let request = Submission {
            _admission: admission,
            cap_permit: Some(cap_permit),
            submitted_at: Instant::now(),
            predicted: None,
            key: id,
            #[cfg(any(test, feature = "test-util"))]
            short_grow_at: Some(self.next_short_grow.swap(usize::MAX, Ordering::Relaxed))
                .filter(|&start| start != usize::MAX),
            tokens: converted,
            peak: Demand::default(),
            never_fits: false,
            held_tokens: 0,
            max_new_tokens: budget,
            ignore_eos,
            sampling: parameters,
            tracker,
            stream: stream.clone(),
            presence: None,
            export,
            queued: Some(queued),
            arrival_device_pages: None,
            lookup_keys: None,
            lookup_deferred: false,
            dkv_cache_hint,
            media,
            images,
        };
        self.canceled
            .lock()
            .expect("cancel lock")
            .active
            .insert(id, request.export.clone());
        match self.submissions.try_send(request) {
            Ok(()) => Ok(stream),
            // Unreachable while every queued submission holds a permit of a
            // semaphore no larger than the channel; refused the same way.
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.canceled
                    .lock()
                    .expect("cancel lock")
                    .active
                    .remove(&id);
                Err(self.queue_full())
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                self.canceled
                    .lock()
                    .expect("cancel lock")
                    .active
                    .remove(&id);
                Err(EngineError::EngineLoopStopped)
            }
        }
    }

    /// The prefix-chain spans of `media`'s images, and the guard that keeps
    /// them where the first stage reads them while request `id` lives.
    fn attach_media(
        &self,
        id: u64,
        media: PreparedMedia,
    ) -> Result<(Vec<MediaHashSpan>, Option<PipelineMediaGuard>), EngineError> {
        if media.images.is_empty() && media.content_keys.is_empty() {
            return Ok((Vec::new(), None));
        }
        let Some(registry) = &self.media else {
            return Err(EngineError::MediaNotSupported);
        };
        if media
            .images
            .iter()
            .any(|image| matches!(image.source, EmbeddingSource::Pull(_)))
        {
            return Err(EngineError::RequestNotSupported(
                "PP embedding pulls".into(),
            ));
        }
        if registry.is_encoder_only() {
            let unpulled: Vec<(i64, &'static str)> = media
                .images
                .iter()
                .filter(|image| image.source.needs_encoder())
                .map(|image| (image.content_key, "unusable"))
                .collect();
            if !unpulled.is_empty() {
                for _ in &unpulled {
                    engine_telemetry::metrics::record_vision_unavailable();
                }
                return Err(EngineError::MediaUnpulled(unpulled));
            }
        }
        let spans = media_hash_spans(&media.images);
        // Every item must salt the chain. A complete engine serves a request
        // with an unsalted item outside its prefix cache, which the pool here
        // has no per-request way to do.
        if spans.len() < media.images.len().max(media.content_keys.len()) {
            return Err(EngineError::RequestNotSupported(
                "PP media items without placeholder tokens".into(),
            ));
        }
        let images: Arc<[RequestImage]> = media.images.into_iter().collect();
        Ok((spans.into_vec(), Some(registry.attach(id, images))))
    }

    /// Stops admission and cancels every request. The stages drain once the
    /// last request has left them.
    pub fn stop(&self) {
        self.live.store(false, Ordering::Release);
    }

    pub async fn wait_for_shutdown(&self, timeout: Duration) -> Result<(), String> {
        tokio::time::timeout(timeout, async {
            loop {
                let notified = self.shutdown.notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if self.shutdown.stopped.load(Ordering::Acquire) {
                    return self
                        .shutdown
                        .error
                        .lock()
                        .expect("shutdown error lock")
                        .clone()
                        .map_or(Ok(()), Err);
                }
                notified.await;
            }
        })
        .await
        .map_err(|_| "pipeline shutdown deadline exceeded".to_string())?
    }

    /// Starts the coordinator after every stage has completed startup.
    pub fn start(
        config: PipelineServingConfig,
        mut clients: WorkerClients,
    ) -> Result<Arc<Self>, String> {
        // One-token prefill samples no draft. A dKV tier moves a prompt's
        // pages, not a verify step's, so a speculating pipeline keeps one only
        // when it exports, and then refuses every request that would verify.
        if config.draft_width() > 0
            && (config.prefill_only || (config.tiered() && config.export.is_none()))
        {
            return Err(
                "pipeline speculation runs without one-token prefill, and with a stage tier only when it exports"
                    .into(),
            );
        }
        if config.shape.drafts_for_decoder() && config.export.is_none() {
            return Err(
                "a stage before the last holds recurrent state, so the pipeline's drafts \
                 serve only a decoder: serve it with --disagg-export"
                    .into(),
            );
        }
        // A verify row takes its last token and every draft in one ticket, so a
        // smaller ticket would leave each decoder waiting for one forever.
        if config.draft_width() > 0 && config.chunk() <= config.draft_width() {
            return Err(format!(
                "a pipeline ticket of {} tokens cannot verify {} drafts and the token before them",
                config.chunk(),
                config.draft_width()
            ));
        }
        if !serves_leaves(&config.plan, config.shape.leaves)
            || config.plan.huge_pages == 0
            || config.plan.page_size as usize != config.shape.page_size
            || config.plan.max_batch_size == 0
            || config.microbatch_rows == 0
            || config.microbatch_rows > config.shape.max_rows
            || config.token_budget > config.shape.max_tokens
            || config.vocab_size == 0
        {
            return Err("invalid pipeline serving capacity".into());
        }
        let coordinator =
            Coordinator::new(config.identity.clone(), config.shape.stages, config.window)?
                .with_draft_width(config.draft_width());
        if config
            .max_load_delay
            .is_some_and(|budget| budget <= LOAD_DELAY_MARGIN)
        {
            return Err(format!(
                "--pp-max-load-delay-ms must exceed the {} ms prediction margin",
                LOAD_DELAY_MARGIN.as_millis()
            ));
        }
        if config.request_overhead_tokens > MAX_REQUEST_OVERHEAD_TOKENS {
            return Err(format!(
                "--pp-request-overhead-tokens {} exceeds {MAX_REQUEST_OVERHEAD_TOKENS}: a \
                 request's fixed cost is pod time per request over pod time per token, \
                 milliseconds of a pipeline that computes a million tokens in seconds",
                config.request_overhead_tokens
            ));
        }
        if config.active_seats > config.seats() {
            return Err(format!(
                "--pp-active-seats {} exceeds the {} seats the stages were compiled for",
                config.active_seats,
                config.seats()
            ));
        }
        if !config.overlap_prompt_chunks
            && config.active_seats > 0
            && config.active_seats < config.window
        {
            tracing::warn!(
                active_seats = config.active_seats,
                window = config.window,
                "--pp-active-seats is below --window: each request has at most one ticket in \
                 flight, so the active requests cannot fill the ticket window"
            );
        }
        let capacity = config
            .seats()
            .checked_add(config.admission_queue)
            .filter(|&capacity| capacity <= Semaphore::MAX_PERMITS)
            .ok_or("invalid pipeline admission capacity")?;
        // At most `capacity`: the active cap is at most the seat count.
        let active_capacity = config.active_cap() + config.admission_queue;
        let (submissions, queue) = mpsc::channel(capacity);
        let (prefix_cache_resets, resets) = mpsc::unbounded_channel();
        let gauges = Gauges::new(
            config.active_cap(),
            config.window,
            config.max_load_delay,
            config.request_overhead_tokens,
            config.nominal_drain_tps,
        );
        let descriptors = export::Descriptor::initialize(
            std::mem::take(&mut clients.export_descriptors),
            &config,
        )?;
        let engine = Arc::new(Self {
            submissions,
            admission: Arc::new(Semaphore::new(capacity)),
            active_admission: Arc::new(Semaphore::new(active_capacity)),
            gauges: gauges.clone(),
            canceled: Arc::new(Mutex::new(CancelState::default())),
            live: Arc::new(AtomicBool::new(true)),
            next_request: AtomicU64::new(1),
            #[cfg(any(test, feature = "test-util"))]
            next_short_grow: std::sync::atomic::AtomicUsize::new(usize::MAX),
            shutdown: Arc::new(ShutdownState::default()),
            vocab_size: config.vocab_size,
            max_context: config.shape.max_context,
            prefill_only: config.prefill_only,
            reasoning: config.reasoning,
            sampler: config.sampler.clone(),
            next_seed: AtomicU64::new(config.sampler.seed),
            greedy_speculation: config
                .shape
                .speculation
                .is_some_and(|spec| !spec.stochastic),
            drafts_for_decoder_only: config.draft_width() > 0
                && (config.tiered() || config.shape.drafts_for_decoder()),
            prefix_cache_resets: config.plan.prefix_caching.then_some(prefix_cache_resets),
            export: config.export.clone(),
            release_exports: Arc::new(Mutex::new(Vec::new())),
            export_seats: config.seats(),
            media: config.media.clone(),
        });
        tokio::spawn(run(
            config,
            coordinator,
            clients,
            descriptors,
            queue,
            resets,
            engine.canceled.clone(),
            engine.live.clone(),
            engine.shutdown.clone(),
            engine.release_exports.clone(),
            gauges,
        ));
        Ok(engine)
    }
}

impl EngineHandle for PipelineEngine {
    fn submit(
        &self,
        request: engine_core::Submission<'_>,
    ) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let SubmitKind::Text(text) = request.kind else {
            return Err(request.kind.unsupported());
        };
        let export = match text.disaggregation {
            None => None,
            Some(Disaggregation::Export(export)) if self.export.is_some() => Some(export),
            Some(_) => return Err(EngineError::DisaggregationNotSupported),
        };
        if export.is_none()
            && matches!(
                text.watermark,
                Some(engine_core::watermark::WatermarkRequest::Parameters(_))
            )
        {
            return Err(EngineError::RequestNotSupported(
                "PP watermark parameters".into(),
            ));
        }
        self.submit_request(
            request.tokens,
            text.max_new_tokens,
            text.ignore_eos,
            text.grammar.as_ref(),
            request.tracker,
            &text.sampling,
            text.media,
            text.cache_salt.as_deref(),
            export,
            text.dkv_cache_hint,
        )
    }

    fn cancel(&self, id: RequestId) {
        let mut state = self.canceled.lock().expect("pipeline cancel lock poisoned");
        if state.active.contains_key(&id.0) {
            state.canceled.insert(id.0);
        }
    }
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }
    fn max_seq_len(&self) -> usize {
        self.max_context
    }
    fn is_serving(&self) -> bool {
        // A coordinator panic drops the receiver before it can clear live.
        self.live.load(Ordering::Acquire) && !self.submissions.is_closed()
    }

    fn reset_prefix_cache(&self) -> Option<oneshot::Receiver<usize>> {
        let resets = self.prefix_cache_resets.as_ref()?;
        let (reply, dropped) = oneshot::channel();
        // A stopped loop drops the reply, which closes the receiver.
        let _ = resets.send(reply);
        Some(dropped)
    }
}

impl PipelineEngine {
    /// Makes the next request the engine accepts come up short when it grows
    /// the chunk starting at prompt token `start`, as if admission had
    /// under-reserved, so a test reaches the shortfall path without packing
    /// the pool. A submission refused at validation leaves it armed.
    #[cfg(any(test, feature = "test-util"))]
    pub fn short_grow_next_for_test(&self, start: usize) {
        self.next_short_grow.store(start, Ordering::Relaxed);
    }

    /// The export role this coordinator serves, for the service; `None` when
    /// it was booted without `--disagg-export`.
    #[must_use]
    pub fn disagg_roles(self: &Arc<Self>) -> Option<DisaggRoles> {
        let config = self.export.as_ref()?;
        Some(DisaggRoles {
            capabilities: config.capabilities.clone(),
            export: Some(Arc::clone(self) as Arc<dyn KvExportHandle>),
            import: None,
        })
    }
}

impl KvExportHandle for PipelineEngine {
    fn release_kv_export(&self, release: ExportRelease<'_>) -> bool {
        let Some(config) = &self.export else {
            return false;
        };
        match release {
            // Only an unsent pipeline export is released here.
            ExportRelease::Sent(_) => false,
            ExportRelease::Unsent(bytes) => {
                let Ok(handle) = engine_disagg::pipeline::PipelineKvHandle::decode_checked(bytes)
                else {
                    return false;
                };
                if handle.contract_digest != config.contract.digest
                    || handle.compat_digest != config.capabilities.compat_digest
                    || handle.stages.len() != config.contract.layers.len()
                {
                    return false;
                }
                self.queue_release(bytes.to_vec())
            }
            ExportRelease::UnsentReservation(reservation) => {
                if reservation.len() != 24 {
                    return false;
                }
                // The same lock guards publication. If cancellation wins, no
                // lease can appear. Otherwise the coordinator owns the hold.
                let mut state = self.canceled.lock().expect("pipeline cancel lock poisoned");
                let Some((&id, Some(export))) = state.active.iter().find(|(_, export)| {
                    export
                        .as_ref()
                        .is_some_and(|e| e.reservation == reservation)
                }) else {
                    return false;
                };
                if export.result().is_none() {
                    state.canceled.insert(id);
                    return true;
                }
                drop(state);
                self.queue_release(reservation.to_vec())
            }
        }
    }

    fn capacity_snapshot(&self) -> Option<CapacitySnapshot> {
        Some(self.gauges.snapshot())
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "the loop owns all request and worker channels"
)]
async fn run(
    config: PipelineServingConfig,
    mut coordinator: Coordinator,
    mut clients: WorkerClients,
    descriptors: Vec<export::Descriptor>,
    mut submissions: mpsc::Receiver<Submission>,
    mut resets: PrefixCacheResets,
    canceled: Arc<Mutex<CancelState>>,
    live: Arc<AtomicBool>,
    completion: Arc<ShutdownState>,
    release_exports: ExportReleaseQueue,
    gauges: Arc<Gauges>,
) {
    let mut requests = BTreeMap::<u64, RequestState>::new();
    let tier_client = clients.tier_client(config.identity.clone());
    let mut export_poll = None::<PollTask>;
    let mut last_export_poll = Instant::now();
    let mut ready = VecDeque::new();
    let mut pool = KvPool::new(config.plan.clone());
    let mut tier = config.tiered().then(|| {
        pool.engine.set_tier(true, true);
        // The host tier checkpoints recurrent state; dKV never holds a rung.
        pool.engine.set_tier_rung_saves(if config.host_tier {
            RungSaves::Every
        } else {
            RungSaves::None
        });
        // The stages' host tiers hold only what this coordinator saved, so a
        // prompt whose pages were never saved skips the lookup round; dKV
        // may hold what another engine saved.
        pool.engine.set_tier_asks_saved_only(config.host_tier);
        engine_telemetry::metrics::record_pipeline_tier_saves_paused(false);
        CoordinatorTier::start(tier_client.clone(), config.tier_call_timeout)
    });
    // Arrived requests waiting for every stage's tier lookup, by request id.
    let mut looking_up = BTreeMap::<u64, Submission>::new();
    // What answered lookups left uncached, to price the ones in flight.
    let mut lookup_misses = LookupMissShare::default();
    let started = Instant::now();
    let mut tick = tokio::time::interval(Duration::from_millis(2));
    let diagnostics = std::env::var_os("MACH_PP_DIAGNOSTICS").is_some();
    let mut snapshot = Instant::now();
    let mut kv_stats = None;
    let mut drains = Drains::new(snapshot);
    // Arrived requests waiting for a seat and pages, oldest first.
    let mut waiting = VecDeque::<Submission>::new();
    // Verify rows committed, and the drafts they accepted.
    let mut verified_rows = 0_u64;
    let mut accepted_drafts = 0_u64;
    let result: Result<(), String> = async {
        loop {
            if !live.load(Ordering::Acquire) {
                submissions.close();
                coordinator.drain();
                for request in requests.values_mut() {
                    request.done = true;
                    request.submission.fail(StreamError::Cancelled);
                }
                for submission in waiting.drain(..).chain(std::mem::take(&mut looking_up).into_values()) {
                    submission.fail(StreamError::Cancelled);
                }
                while let Ok(submission) = submissions.try_recv() {
                    submission.fail(StreamError::Cancelled);
                }
                // Keep polling readers and watching worker streams during graceful shutdown.
                if coordinator.in_flight() == 0 && !requests.values().any(|r| r.hold.is_some()) {
                    break;
                }
            }
            let canceled_ids = canceled.lock().map_err(|e|e.to_string())?.canceled.clone();
            // Most passes carry no cancellation; walking every seat for none is waste.
            if !canceled_ids.is_empty() {
                for (key, request) in &mut requests {
                    if canceled_ids.contains(key) {
                        request.done = true;
                        request.submission.fail(StreamError::Cancelled);
                    }
                }
            }
            if config.export.is_some() {
                poll_exports(&config, &tier_client, &descriptors, &mut export_poll, &mut last_export_poll, &mut requests, &release_exports).await?;
            }
            for id in canceled_ids.iter().filter(|id| looking_up.contains_key(*id)).copied().collect::<Vec<_>>() {
                let submission = looking_up.remove(&id).expect("looking up");
                submission.fail(StreamError::Cancelled);
                let mut state=canceled.lock().map_err(|e|e.to_string())?;
                state.active.remove(&id);
                state.canceled.remove(&id);
            }
            let waiters = if canceled_ids.is_empty() { VecDeque::new() } else { std::mem::take(&mut waiting) };
            for submission in waiters {
                if canceled_ids.contains(&submission.key) {
                    submission.fail(StreamError::Cancelled);
                    let mut state=canceled.lock().map_err(|e|e.to_string())?;
                    state.active.remove(&submission.key);
                    state.canceled.remove(&submission.key);
                } else {
                    waiting.push_back(submission);
                }
            }
            for _ in 0..submissions.max_capacity() {
                let Ok(submission) = submissions.try_recv() else { break; };
                if canceled_ids.contains(&submission.key) {
                    submission.fail(StreamError::Cancelled);
                    let mut state=canceled.lock().map_err(|e|e.to_string())?;
                    state.active.remove(&submission.key);
                    state.canceled.remove(&submission.key);
                } else {
                    arrive(&config, tier.as_ref(), &pool, &mut looking_up, &mut waiting, &canceled, &gauges, &lookup_misses, submission)?;
                    admit_waiting(&config, &mut requests, &mut ready, &mut pool, &mut waiting, &canceled, tier.as_ref(), &gauges)?;
                }
            }
            while let Ok(event) = clients.events.try_recv() { coordinator.event(&event?, Instant::now())?; }
            if let Some(tier) = &mut tier {
                while let Ok(event) = tier.events.try_recv() {
                    match event {
                        TierEvent::Presence { request, presence } => {
                            if let Some(mut submission) = looking_up.remove(&request) {
                                let keys = submission.lookup_keys.clone().unwrap_or_default();
                                let local = submission.arrival_device_pages.unwrap_or(0);
                                // Its device-only price, which the answer is measured against.
                                let device = submission.uncached_past(pool.resume_at(local));
                                let hit = pool.engine.joint_hit_pages(&keys, submission.tokens.len(), Some(&presence));
                                submission.price_from(pool.resume_at(hit));
                                let joint = submission.uncached();
                                lookup_misses.observe(device, joint);
                                engine_telemetry::metrics::record_pipeline_lookup_uncached_tokens(device, joint);
                                submission.presence = Some(presence);
                                enqueue(&gauges, &mut waiting, &canceled, submission)?;
                            } else if let Some(submission) = waiting.iter_mut().find(|s| s.key == request) {
                                // A deferred lookup. The price stays: the
                                // device covered what the tier could add.
                                submission.presence = Some(presence);
                            }
                        }
                        TierEvent::Done(done) if done.load => {
                            let remote = if config.peer_writeback {
                                done.remote
                                    .into_iter()
                                    .map(|(leaf, pages)| {
                                        (LeafId(leaf), pages.into_iter().map(LittleId).collect())
                                    })
                                    .collect()
                            } else {
                                Vec::new()
                            };
                            pool.engine.load_finished(
                                LoadId(done.id),
                                LoadOutcome {
                                    ok: done.ok,
                                    landed: done.landed.into_iter().map(|(leaf, n)| (LeafId(leaf), n)).collect(),
                                    remote,
                                },
                            );
                        }
                        TierEvent::Done(done) => pool.engine.save_done(SaveId(done.id), done.ok),
                        TierEvent::Fault(reason) => {
                            // What is in flight stays pinned.
                            let pause = tier.saves.fault(Instant::now());
                            tracing::warn!(%reason, pause_secs = pause.as_secs(), "PP tier fault; saves pause");
                            pool.engine.set_tier(true, false);
                            engine_telemetry::metrics::record_pipeline_tier_saves_paused(true);
                        }
                    }
                }
                if tier.saves.resume_due(Instant::now()) {
                    tracing::info!("PP tier saves resume");
                    pool.engine.set_tier(true, true);
                    engine_telemetry::metrics::record_pipeline_tier_saves_paused(false);
                }
                pool.engine.tier_tick(started.elapsed().as_secs());
                for event in pool.engine.take_events() {
                    let (id, rolled_back) = match event {
                        Event::LoadLanded { req } => (req.0, None),
                        Event::LoadFailed { req, cached_tokens } => (req.0, Some(cached_tokens as usize)),
                    };
                    if let Some(request) = requests.get_mut(&id) {
                        loaded(&config, &mut ready, id, request, rolled_back);
                    }
                }
                tier.record_writebacks(pool.engine.stats());
            }
            let committed_at = Instant::now();
            // Requests whose commits may stage write-through saves.
            let mut committed = Vec::new();
            let (mut step_verified_rows, mut step_accepted_drafts) = (0_u64, 0_u64);
            for commit in coordinator.take_commits() {
                let commit_cancelled = { canceled.lock().map_err(|e|e.to_string())?.canceled.contains(&commit.request) };
                let request = requests.get_mut(&commit.request).ok_or("result for missing request")?;
                request.in_flight = request.in_flight.checked_sub(1).ok_or("commit for a request with no ticket in flight")?;
                // An earlier commit of this batch canceled it.
                if request.done { continue; }
                if commit_cancelled {
                    request.done = true;
                    request.submission.fail(StreamError::Cancelled);
                }
                let prompt = request.submission.tokens.len() - request.generated;
                let computed = ((commit.cached_length as usize).min(prompt).saturating_sub(request.cached.min(prompt))) as u64;
                let completes = request.cached < prompt && commit.cached_length as usize >= prompt;
                drains.add(computed, computed + if completes { gauges.overhead() } else { 0 });
                request.cached = commit.cached_length as usize;
                if let Some(seat) = &mut request.active { seat.set_remaining(prompt, request.cached); }
                if commit.verified > 0 {
                    step_verified_rows += 1;
                    step_accepted_drafts += commit.tokens.len().saturating_sub(1) as u64;
                }
                let was_live = !request.done;
                if let Some(timing) = request.observe_prefill_ready(committed_at) {
                    engine_telemetry::metrics::record_pipeline_prefill_ready(timing.ttft, timing.execution);
                }
                if diagnostics && config.prefill_only && !request.done && request.cached == request.submission.tokens.len() {
                    let dispatched = request.first_dispatch.unwrap_or(committed_at);
                    tracing::info!(
                        tokens = request.submission.tokens.len(),
                        shared = request.hit_pages * config.shape.page_size,
                        steps = request.step,
                        wait_us = (request.admitted_at - request.submission.submitted_at).as_micros(),
                        queue_us = (dispatched - request.admitted_at).as_micros(),
                        compute_us = (committed_at - dispatched).as_micros(),
                        ttft_us = (committed_at - request.submission.submitted_at).as_micros(),
                        predicted_us = request.submission.predicted.map(|predicted| predicted.as_micros()),
                        in_flight = coordinator.in_flight(),
                        "pp.request"
                    );
                }
                for &token in &commit.tokens {
                    if request.done {
                        break;
                    }
                    let Some(id) = u32::try_from(token).ok().filter(|&t| (t as usize) < config.vocab_size) else {
                        return Err("tail produced token outside the vocabulary".into());
                    };
                    request.generated += 1;
                    if let Some(tracker) = &request.submission.tracker { tracker.begin_decode_phase(); }
                    request.submission.tokens.push(id);
                    if request.submission.stream.push_token(token).is_err() {
                        request.submission.fail(StreamError::SlowConsumer);
                        request.done = true;
                    }
                    if request.generated == request.submission.max_new_tokens
                        || (!request.submission.ignore_eos && config.eos.contains(&token)) {
                        request.done = true;
                        request.submission.finish();
                    }
                }
                // Stage 0 embeds the drafts as next step's tokens.
                if commit.drafts.iter().any(|&d| d < 0 || usize::try_from(d).map_or(true, |d| d >= config.vocab_size)) {
                    return Err("tail proposed a draft outside the vocabulary".into());
                }
                request.drafts.clone_from(&commit.drafts);
                if was_live {
                    // Every stage computed through `cached`, and the request's
                    // tokens now reach past it: its full pages join the prefix
                    // cache, and the forward the ticket was stamped as retires,
                    // publishing any recurrent rung it scheduled.
                    let computed = u32::try_from(request.cached).map_err(|e| e.to_string())?;
                    match request.forwards.pop_front() {
                        Some(forward) => pool.engine.retire(ReqId(commit.request), forward, &request.submission.tokens, computed),
                        None if config.plan.prefix_caching => pool.engine.commit(ReqId(commit.request), &request.submission.tokens, computed),
                        None => {}
                    }
                    if config.plan.prefix_caching {
                        committed.push(commit.request);
                    }
                }
                if !request.done && request.cached == request.submission.tokens.len()
                    && let Some(export) = &request.submission.export {
                    // The final commit fixes the page IDs. Asking stages for them again
                    // would queue this handoff behind unrelated forwards.
                    let tables = pool.page_tables(ReqId(commit.request), prompt, prompt)?;
                    let settings = config.export.as_ref().ok_or("missing export config")?;
                    engine_telemetry::metrics::record_pipeline_minting(true);
                    let result = mint(&request.submission, export, tables, &descriptors, settings);
                    engine_telemetry::metrics::record_pipeline_minting(false);
                    request.active = None;
                    request.done = true;
                    let (handle, expiry) = match result {
                        Ok(value) => value,
                        Err(KvTransferError::NoCapacity) => {
                            export.publish(Err(KvTransferError::NoCapacity));
                            finish_stream(&request.submission.stream, request.submission.tracker.as_ref(),
                                Some(StreamError::KvFootprintUnservable("pipeline handle exceeds wire limit".into())));
                            continue;
                        }
                        Err(error) => return Err(error.to_string()),
                    };
                    // Serialize publication with cancellation. Only published pages need a hold.
                    let guard = canceled.lock().map_err(|e| e.to_string())?;
                    if !live.load(Ordering::Acquire) || guard.canceled.contains(&commit.request) {
                        drop(guard);
                        engine_telemetry::metrics::record_pipeline_export_hold(
                            engine_telemetry::metrics::ExportHoldOutcome::Abandoned, Duration::ZERO);
                        request.submission.fail(StreamError::Cancelled);
                    } else {
                        request.hold = Some(retention::ExportHold::new(Instant::now(), expiry, descriptors.len()));
                        export.publish(Ok(handle));
                        drop(guard);
                        engine_telemetry::metrics::record_pipeline_export_after_commit(committed_at.elapsed());
                        request.submission.finish();
                    }
                }
                // Dispatch holds it to its share of the window.
                if !request.done
                    && request.dispatchable(config.prompt_tickets(), pool.in_flight_span(&config))
                    && !ready.contains(&commit.request) {
                    ready.push_back(commit.request);
                }
            }
            if step_verified_rows > 0 {
                verified_rows += step_verified_rows;
                accepted_drafts += step_accepted_drafts;
                // Per committed step.
                #[allow(clippy::cast_precision_loss, reason = "a recorded ratio")]
                engine_telemetry::metrics::record_spec_acceptance_length(
                    step_accepted_drafts as f64 / step_verified_rows as f64,
                );
            }
            if let Some(tier) = &tier {
                // Write-through of the pages these commits completed: every
                // stage has run the steps that wrote them.
                tier.save(pool.engine.take_saves(), std::mem::take(&mut committed));
                tier.touch(pool.engine.take_touches());
            }
            let finished: Vec<_> = requests.iter().filter_map(|(key,r)| (r.done && !r.loading && r.hold.is_none()).then_some(*key)).collect();
            for key in finished {
                if !coordinator.carries(key) {
                    requests.remove(&key).expect("live request");
                    let mut state=canceled.lock().map_err(|e|e.to_string())?;
                    state.active.remove(&key);
                    state.canceled.remove(&key);
                    drop(state);
                    // Every stage retired the request's last ticket (`forget_request`
                    // succeeded), so its pages may return to the pool at once.
                    if let Some(lease) = pool.engine.release(ReqId(key), Release::Finish) {
                        pool.engine.drop_lease(lease);
                    }
                    pool.engine.take_ops();
                    ready.retain(|candidate| *candidate != key);
                }
            }
            while let Ok(reply) = resets.try_recv() {
                let _ = reply.send(pool.reset_prefix_cache());
            }
            if snapshot.elapsed() >= Duration::from_secs(1) {
                engine_telemetry::metrics::record_num_requests_running(requests.len() as u64);
                engine_telemetry::metrics::record_num_requests_queued((waiting.len() + looking_up.len() + submissions.len()) as u64);
                engine_telemetry::metrics::record_pipeline_held_seats(
                    requests.values().filter(|r| r.hold.is_some()).count() as u64);
                retention::record(&requests, config.shape.stages, Instant::now());
                pool.record_metrics(&mut kv_stats);
                record_backlog(&gauges, &mut drains, coordinator.in_flight(), &requests, &waiting, &looking_up);
                if diagnostics {
                    let state = canceled.lock().map_err(|e| e.to_string())?;
                    let usage = pool.engine.usage();
                    tracing::info!(requests = requests.len(), tickets = coordinator.in_flight(),
                        ready = ready.len(), queued = submissions.len(), active = state.active.len(),
                        canceled = state.canceled.len(), seated = pool.engine.seated(),
                        pristine_huge_pages = usage.pristine,
                        evictable_huge_pages = usage.evictable,
                        "pp.resources");
                }
                snapshot = Instant::now();
            }
            coordinator.check_deadlines(Instant::now(), config.progress_timeout)?;
            while live.load(Ordering::Acquire) && coordinator.in_flight() < config.window && !ready.is_empty() {
                let cancel_state = canceled.lock().map_err(|e|e.to_string())?;
                if !cancel_state.canceled.is_empty() {
                    for (key, request) in &mut requests {
                        if cancel_state.canceled.contains(key) {
                            request.done = true;
                            request.submission.fail(StreamError::Cancelled);
                        }
                    }
                }
                drop(cancel_state);
                if !dispatch(&config, &mut coordinator, &clients, &mut requests, &mut ready, &mut pool)? { break; }
            }
            // Pages freed this pass may seat the oldest waiting request.
            admit_waiting(&config, &mut requests, &mut ready, &mut pool, &mut waiting, &canceled, tier.as_ref(), &gauges)?;
            // Tickets start and retire only inside a pass, so this holds until the next one.
            drains.set_window(Instant::now(), coordinator.in_flight(), config.window);
            tokio::select! {
                event = clients.events.recv() => {
                    coordinator.event(&event.ok_or("all worker event streams closed")??, Instant::now())?;
                }
                submission = submissions.recv(), if live.load(Ordering::Acquire) => {
                    if let Some(submission) = submission {
                        let key=submission.key;
                        if canceled.lock().map_err(|e|e.to_string())?.canceled.contains(&key) {
                            submission.fail(StreamError::Cancelled);
                            let mut state=canceled.lock().map_err(|e|e.to_string())?;
                            state.active.remove(&key);
                            state.canceled.remove(&key);
                        } else {
                            arrive(&config, tier.as_ref(), &pool, &mut looking_up, &mut waiting, &canceled, &gauges, &lookup_misses, submission)?;
                            admit_waiting(&config, &mut requests, &mut ready, &mut pool, &mut waiting, &canceled, tier.as_ref(), &gauges)?;
                        }
                    } else {
                        coordinator.drain();
                        if requests.is_empty() && looking_up.is_empty() && coordinator.in_flight() == 0 { break; }
                    }
                }
                Some(reply) = resets.recv() => {
                    let _ = reply.send(pool.reset_prefix_cache());
                }
                _ = tick.tick() => {}
            }
        }
        Ok(())
    }.await;
    if config.draft_width() > 0 {
        #[allow(clippy::cast_precision_loss, reason = "a logged ratio")]
        let avg_accepted_len = accepted_drafts as f64 / verified_rows.max(1) as f64;
        tracing::info!(
            verified_rows,
            accepted_drafts,
            avg_accepted_len,
            "pipeline speculation acceptance"
        );
    }
    submissions.close();
    live.store(false, Ordering::Release);
    if let Err(reason) = &result {
        coordinator.fail(reason.clone());
        tracing::error!(%reason, "pipeline replica failed");
        for request in requests.values() {
            request
                .submission
                .fail(StreamError::ExecutionFailed(reason.clone()));
        }
        for request in waiting.drain(..).chain(looking_up.into_values()) {
            request.fail(StreamError::ExecutionFailed(reason.clone()));
        }
        while let Ok(request) = submissions.try_recv() {
            request.fail(StreamError::ExecutionFailed(reason.clone()));
        }
    }
    // A failed exporter cannot certify that readers have finished. Closing
    // the streams without Drain keeps stage memory pinned until process exit.
    let result = if result.is_err() && config.export.is_some() {
        result
    } else {
        clients
            .drain(config.identity)
            .await
            .inspect_err(|error| {
                tracing::error!(%error, "pipeline drain failed; process teardown required");
            })
            .and(result)
    };
    *completion.error.lock().expect("shutdown error lock") = result.err();
    completion.stopped.store(true, Ordering::Release);
    completion.notify.notify_waiters();
}

/// Sets the admission-backlog gauges. Called once a second, since it walks the
/// queue for its oldest request and the seats for undispatched ones, and it
/// closes the drain meters' window.
fn record_backlog(
    gauges: &Gauges,
    drains: &mut Drains,
    tickets_in_flight: usize,
    requests: &BTreeMap<u64, RequestState>,
    waiting: &VecDeque<Submission>,
    looking_up: &BTreeMap<u64, Submission>,
) {
    let now = Instant::now();
    let oldest = waiting
        .iter()
        .chain(looking_up.values())
        .map(|submission| submission.submitted_at)
        .min()
        .map_or(Duration::ZERO, |at| now.saturating_duration_since(at));
    let undispatched = requests
        .values()
        .filter(|r| r.active.is_some() && r.first_dispatch.is_none())
        .count();
    let (drain_rate, saturated) = drains.tick(now, gauges);
    let capacity = gauges.snapshot();
    engine_telemetry::metrics::record_pipeline_backlog(&PipelineBacklog {
        active_seats: capacity.active,
        active_seat_cap: capacity.cap,
        queued_requests: capacity.queued,
        queued_tokens: capacity.queued_tokens,
        queued_uncached_tokens: capacity.queued_uncached,
        queued_oldest_age: oldest,
        undispatched_seats: undispatched as u64,
        drain_rate,
        saturated_drain_rate: saturated.unwrap_or(0.0),
        tickets_in_flight: tickets_in_flight as u64,
    });
}

/// Seats `submission` if a seat and the active-seat cap are free and its worst
/// case fits beside every seated request's, else hands it back to wait (or
/// fails it, when nothing may wait or it can never fit).
fn admit(
    config: &PipelineServingConfig,
    requests: &mut BTreeMap<u64, RequestState>,
    ready: &mut VecDeque<u64>,
    pool: &mut KvPool,
    mut submission: Submission,
    tier: Option<&CoordinatorTier>,
    gauges: &Arc<Gauges>,
) -> Result<Option<Submission>, String> {
    let page_size = config.shape.page_size;
    // Seats first: this runs for the head of the queue on every loop pass, and
    // a full house must not pay for the walk over every seated request.
    let admitted = if requests.len() >= config.seats() || !gauges.below_cap() {
        None
    } else {
        let outstanding = pool.outstanding(requests);
        let mut need = outstanding.clone();
        need.merge(&submission.peak);
        if pool.engine.can_satisfy(&need) {
            let first_chunk = u32::try_from(submission.tokens.len().min(config.chunk()))
                .map_err(|e| e.to_string())?;
            let adm = Admit {
                id: ReqId(submission.key),
                tokens: &submission.tokens,
                media: &submission.media,
                through: first_chunk,
                presence: submission.useful_presence(pool),
                peer: None,
            };
            match pool.engine.try_admit_with_peak(
                &adm,
                &submission.peak,
                &outstanding,
                submission.held_tokens,
            ) {
                Ok(admitted) => Some(admitted),
                Err(Refusal::NoRoom | Refusal::Seats) => None,
                Err(error) => {
                    submission.fail(StreamError::ExecutionFailed(error.to_string()));
                    return Ok(None);
                }
            }
        } else {
            None
        }
    };
    let Some(admitted) = admitted else {
        if config.admission_queue == 0 || submission.never_fits {
            record_pipeline_admission_refusal(if submission.never_fits {
                PipelineRefusal::NeverFits
            } else {
                PipelineRefusal::QueueOverflow
            });
            submission.fail(StreamError::KvAdmissionExhausted);
            return Ok(None);
        }
        return Ok(Some(submission));
    };
    let kv_ops = wire_ops(pool.engine.take_ops());
    let hit = admitted.cached_tokens as usize;
    let replays = admitted.replays_window;
    let key = submission.key;
    let loading = admitted.load.is_some();
    let mut tier_pages: Vec<u32> = admitted
        .load
        .iter()
        .flat_map(|plan| plan.items.iter().map(|item| item.page_index))
        .collect();
    tier_pages.sort_unstable();
    tier_pages.dedup();
    match (admitted.load, tier) {
        // Dispatched only once every stage's load landed (`loaded`).
        (Some(plan), Some(tier)) => tier.load(plan, submission.dkv_cache_hint.clone()),
        (Some(plan), None) => pool.engine.load_done(plan.id, false),
        (None, _) => {}
    }
    if let Some(device) = submission.arrival_device_pages {
        let lost = device.saturating_sub(u32::try_from(hit / page_size).unwrap_or(u32::MAX));
        if lost > 0 {
            engine_telemetry::metrics::record_pipeline_queued_eviction(u64::from(lost));
        }
    }
    let active = ActiveSeat::new(
        submission.cap_permit.take(),
        gauges,
        submission.tokens.len(),
        replay_start(config, hit, replays),
    );
    submission.queued = None;
    // The lowest seat no request holds is one of the compiled seats, which
    // outnumber the requests.
    let held: BTreeSet<u32> = requests.values().map(|request| request.seat).collect();
    let mut seat = 1;
    while held.contains(&seat) {
        seat += 1;
    }
    requests.insert(
        key,
        RequestState {
            seat,
            admitted_at: Instant::now(),
            first_dispatch: None,
            prefill_ready_at: None,
            hit_pages: hit / page_size,
            active: Some(active),
            submission,
            cached: hit,
            replays,
            write_floor: 0,
            window_start: 0,
            tier_pages,
            drafts: Vec::new(),
            step: 0,
            generated: 0,
            in_flight: 0,
            dispatched: 0,
            done: false,
            loading,
            kv_ops,
            forwards: VecDeque::new(),
            hold: None,
        },
    );
    if !loading {
        let request = requests.get_mut(&key).expect("just admitted");
        loaded(config, ready, key, request, None);
    }
    Ok(None)
}

/// Where a request with a prefix hit of `hit` tokens resumes: its replay
/// floor when the hit `replays` the window it rebuilds.
fn replay_start(config: &PipelineServingConfig, hit: usize, replays: bool) -> usize {
    if replays {
        replay_floor(&config.plan, hit)
    } else {
        hit
    }
}

/// Where a hit of `hit` tokens that replays the windows it rebuilds
/// resumes: the replay window ([`Plan::prefix_replay_window`]) below it.
fn replay_floor(plan: &Plan, hit: usize) -> usize {
    let window = plan.prefix_replay_window().map_or(0, |w| w as usize);
    hit - window.min(hit)
}

/// `request`'s prefix is resident: it starts at its cached length, which a
/// short, failed or timed-out load (`rolled_back`) settled at what is resident,
/// less the replay window ([`Plan::prefix_replay_window`]).
fn loaded(
    config: &PipelineServingConfig,
    ready: &mut VecDeque<u64>,
    key: u64,
    request: &mut RequestState,
    rolled_back: Option<usize>,
) {
    if let Some(wait) = request.observe_loaded(Instant::now()) {
        engine_telemetry::metrics::record_pipeline_prefix_load_wait(wait);
    }
    if request.done {
        return;
    }
    // A load that settled below the hit dropped any window it claimed there.
    let lost = rolled_back.is_some_and(|cached| cached < request.cached);
    if let Some(cached) = rolled_back {
        request.cached = cached;
        request.hit_pages = cached / config.shape.page_size;
    }
    // A request-private window rebuilds its pages by recomputing the window
    // below the hit, after a hit or after a failed load dropped the window it
    // claimed, so the request resumes there.
    let hit = request.cached;
    request.cached = replay_start(config, hit, request.replays || lost);
    (request.write_floor, request.window_start) = if request.cached < hit {
        (hit, request.cached)
    } else {
        (0, 0)
    };
    if let Some(seat) = &mut request.active {
        seat.set_remaining(request.submission.tokens.len(), request.cached);
    }
    if let Some(tracker) = &request.submission.tracker {
        tracker.record_cached_prompt_tokens(hit);
        if config.plan.prefix_caching {
            engine_telemetry::metrics::record_request_prefix_coverage(
                hit,
                request.submission.tokens.len(),
            );
        }
    }
    // Once per request, here: stages 1+ run in other processes with no exporter,
    // and a failed tier load has just settled `cached` at what is resident, so
    // only the tier pages under it count.
    let tier_pages = request
        .tier_pages
        .iter()
        .filter(|&&p| (p as usize) < request.hit_pages)
        .count();
    engine_telemetry::metrics::record_prefix_cache_admission(
        PrefixTierTokens::from_admission(hit, tier_pages, config.shape.page_size),
        request.submission.tokens.len() as u64,
    );
    ready.push_back(key);
}

/// Sizes `submission`'s worst case, then parks it until every stage answered
/// its tier lookup, or queues it at once when there is no tier or the tier
/// could add nothing to what the device holds.
#[allow(clippy::too_many_arguments, reason = "the loop's request state")]
fn arrive(
    config: &PipelineServingConfig,
    tier: Option<&CoordinatorTier>,
    pool: &KvPool,
    looking_up: &mut BTreeMap<u64, Submission>,
    waiting: &mut VecDeque<Submission>,
    canceled: &Mutex<CancelState>,
    gauges: &Gauges,
    lookup_misses: &LookupMissShare,
    mut submission: Submission,
) -> Result<(), String> {
    // A one-token request's sampled token is never written to KV, and an
    // exporting one samples none.
    // A verify step writes its drafts' KV past the tokens it keeps, but never
    // at or past the context limit: a row that close steps one token at a time.
    let held_tokens = (submission.tokens.len()
        + if config.prefill_only || submission.export.is_some() {
            0
        } else {
            submission.max_new_tokens + config.draft_width()
        })
    .min(config.shape.max_context);
    submission.peak = pool.peak(held_tokens, pool.in_flight_span(config));
    submission.held_tokens = u32::try_from(held_tokens).map_err(|e| e.to_string())?;
    submission.never_fits =
        huge_pages_needed(pool.plan(), &submission.peak) > u64::from(pool.plan().huge_pages);
    if let Some(tier) = tier {
        // The prompt's chain keys up to the deepest hit, hashed once for the
        // device walk, the query and the answer's pricing.
        let len = submission.tokens.len();
        let cap = len.saturating_sub(1) / pool.engine.plan().page_size.max(1) as usize;
        let keys: Arc<[PageKey]> = pool
            .engine
            .chain_keys(
                &submission.tokens,
                &submission.media,
                u32::try_from(cap).unwrap_or(u32::MAX),
            )
            .into();
        let device = pool.engine.resident_prefix_pages(&keys, len);
        submission.price_from(pool.resume_at(device));
        submission.arrival_device_pages = Some(device);
        if !pool.engine.tier_query(&keys, len).asks.is_empty() {
            // Device pages are asked for too: one may be evicted while the
            // request waits for a seat, and a hit ends at its first missing
            // page.
            let query = pool.engine.tier_query_whole(&keys, len);
            // Until the stages answer, the queue counts what such lookups
            // have left uncached.
            submission.price(lookup_misses.expected(submission.uncached()));
            submission.lookup_keys = Some(keys);
            tier.lookup(submission.key, query, submission.dkv_cache_hint.clone());
            looking_up.insert(submission.key, submission);
            return Ok(());
        }
        submission.lookup_keys = Some(keys);
        submission.lookup_deferred = true;
    }
    enqueue(gauges, waiting, canceled, submission)
}

/// Queues `submission` behind everything waiting, its arrival-time hit now
/// priced. Past the load-delay budget (elapsed time, the work ahead, plus its
/// own work for every active request it would share the ticket window with)
/// it ends here, before any compute, with the refusal on its stream.
fn enqueue(
    gauges: &Gauges,
    waiting: &mut VecDeque<Submission>,
    canceled: &Mutex<CancelState>,
    mut submission: Submission,
) -> Result<(), String> {
    let ahead = waiting
        .iter()
        .map(|waiter| gauges.request_work(waiter.uncached()))
        .fold(gauges.active_work(), u64::saturating_add);
    let own = gauges.request_work(submission.uncached());
    if let Some(predicted) = gauges.predict_load_delay(ahead, own) {
        let predicted = submission.submitted_at.elapsed().saturating_add(predicted);
        let refused = gauges.over_budget(predicted);
        engine_telemetry::metrics::record_pipeline_predicted_load_delay(
            predicted,
            if refused.is_some() {
                PipelinePredictionOutcome::Refused
            } else {
                PipelinePredictionOutcome::Queued
            },
        );
        if let Some(retry_after) = refused {
            record_pipeline_admission_refusal(PipelineRefusal::OverBudgetAfterLookup);
            submission.fail(StreamError::PrefillRefused(
                gauges.refusal(PrefillRefusalReason::OverBudget, retry_after),
            ));
            let mut state = canceled.lock().map_err(|e| e.to_string())?;
            state.active.remove(&submission.key);
            state.canceled.remove(&submission.key);
            return Ok(());
        }
        submission.predicted = Some(predicted);
    }
    waiting.push_back(submission);
    Ok(())
}

/// Admits waiting requests oldest first, until one has to keep waiting, then
/// sends the deferred lookups of those left.
#[allow(clippy::too_many_arguments, reason = "the loop's request state")]
fn admit_waiting(
    config: &PipelineServingConfig,
    requests: &mut BTreeMap<u64, RequestState>,
    ready: &mut VecDeque<u64>,
    pool: &mut KvPool,
    waiting: &mut VecDeque<Submission>,
    canceled: &Mutex<CancelState>,
    tier: Option<&CoordinatorTier>,
    gauges: &Arc<Gauges>,
) -> Result<(), String> {
    while let Some(submission) = waiting.pop_front() {
        let key = submission.key;
        if let Some(submission) = admit(config, requests, ready, pool, submission, tier, gauges)? {
            waiting.push_front(submission);
            break;
        }
        if !requests.contains_key(&key) {
            canceled
                .lock()
                .map_err(|e| e.to_string())?
                .active
                .remove(&key);
        }
    }
    while waiting.len() > config.admission_queue {
        let submission = waiting.pop_back().expect("waiting queue exceeds capacity");
        record_pipeline_admission_refusal(PipelineRefusal::QueueOverflow);
        submission.fail(StreamError::KvAdmissionExhausted);
        canceled
            .lock()
            .map_err(|e| e.to_string())?
            .active
            .remove(&submission.key);
    }
    let Some(tier) = tier else {
        return Ok(());
    };
    // A page the device held on arrival may be evicted before these are seated.
    // None waits for the answer: seated before it, a request recomputes what it
    // lost.
    for submission in waiting.iter_mut().filter(|s| s.lookup_deferred) {
        submission.lookup_deferred = false;
        let Some(keys) = &submission.lookup_keys else {
            continue;
        };
        let query = pool.engine.tier_query_whole(keys, submission.tokens.len());
        if !query.asks.is_empty() {
            tier.lookup(submission.key, query, submission.dkv_cache_hint.clone());
        }
    }
    Ok(())
}

fn dispatch(
    config: &PipelineServingConfig,
    coordinator: &mut Coordinator,
    clients: &WorkerClients,
    requests: &mut BTreeMap<u64, RequestState>,
    ready: &mut VecDeque<u64>,
    pool: &mut KvPool,
) -> Result<bool, String> {
    let mut selected = vec![];
    let mut rows = vec![];
    let mut tokens = vec![];
    let mut offsets = vec![0];
    // The pool's device ops the ticket carries to the stages, in order. Each
    // row is stamped as the work id the reservation below assigns, before
    // its page tables are read: a rung due at the row's end moves its live
    // row onto successor pages, which the forward must then write.
    let mut kv_ops = vec![];
    let forward = coordinator.next_work_id();
    // Each request takes as much of the remaining token budget as it can use,
    // so a long prompt fills one ticket and the next ready request starts
    // another. Prefilling requests trade queue positions among themselves to
    // run oldest first (keys are issued in submission order): a prompt with
    // chunks left re-enters as soon as one is dispatched, up to its ticket
    // cap, ahead of a younger prompt instead of time-sharing with it.
    // Decoding requests keep their FIFO rotation; ordering them by age would
    // let the oldest decoders shape every ticket and stall the rest.
    let prefilling = |key: &u64| requests.get(key).is_some_and(|r| r.generated == 0);
    let mut oldest_first: Vec<_> = ready.iter().copied().filter(prefilling).collect();
    oldest_first.sort_unstable();
    for (slot, key) in ready
        .iter_mut()
        .filter(|key| prefilling(key))
        .zip(oldest_first)
    {
        *slot = key;
    }
    let candidates = ready.len();
    // A prompt keeps at most its share of the window, so two long prompts
    // cannot hold every ticket while a younger one waits. The share counts
    // prompts at their cap too, which are off the ready queue until a commit.
    let prompts = requests.values().filter(|r| r.has_chunks_left()).count();
    let cap = config
        .prompt_tickets()
        .min(config.window.div_ceil(prompts.max(1)));
    let span = pool.in_flight_span(config);
    let mut budget = config.chunk();
    let draft_width = config.draft_width();
    // Under speculation a ticket verifies every row's drafts or carries none,
    // as its first row decides: decoders with drafts wait for a verify ticket
    // rather than lose them to a prompt chunk's.
    let mut verifies = None;
    let mut outstanding: Option<Demand> = None;
    for _ in 0..candidates {
        let key = ready.pop_front().expect("candidate count");
        let request = requests
            .get_mut(&key)
            .ok_or("ready queue references missing request")?;
        if request.done || !request.dispatchable(cap, span) {
            continue;
        }
        let verify = draft_width > 0
            && request.in_flight == 0
            && request.drafts.len() == draft_width
            && request.cached + 1 == request.submission.tokens.len()
            && request.cached + 1 + draft_width <= config.shape.max_context;
        let decoding = verify || request.generated > 0;
        // A self-drafting tail reads each position's successor token, so a
        // prompt chunk that starts after computed tokens replays the last of
        // them: the row starts a token earlier and carries one more, at the
        // same end.
        let next = request.next_start();
        let replay = !verify
            && next > 0
            && next < request.submission.tokens.len()
            && config.replays_successors();
        let start = next - usize::from(replay);
        let end = if verify {
            request.cached + 1 + draft_width
        } else {
            request
                .submission
                .tokens
                .len()
                .min(start + budget)
                .min(request.cached + span)
        };
        let count = end - start;
        // An exporting request hands its last token to the decoder unsampled.
        let sample = verify
            || (end == request.submission.tokens.len() && request.submission.export.is_none());
        if count <= usize::from(replay)
            || count > budget
            || rows.len() >= config.microbatch_rows
            || verifies.is_some_and(|mode| mode != verify)
        {
            ready.push_back(key);
            continue;
        }
        // Admission reserves this growth; a short grow fails only this
        // request, below. The replayed position's page is already there, so
        // the first query of the request's oldest chunk in flight, not the
        // committed length, prices the window it keeps. That chunk started
        // at the committed length, a token earlier if it replayed.
        let oldest_query = if request.in_flight > 0 {
            request.cached - usize::from(config.replays_successors() && request.cached > 0)
        } else {
            start
        };
        let priced = pool.price_grow(requests, key, end, oldest_query, &mut outstanding);
        let request = requests
            .get_mut(&key)
            .ok_or("ready queue references missing request")?;
        if !request.grow(pool, end, oldest_query, priced)? {
            continue;
        }
        verifies = Some(verify);
        budget -= count;
        // The row's first ticket carries the ops its admission queued; a
        // paged leaf's fresh pages the stages zero themselves. The stamp's
        // rung copy rides the same plan, ahead of the forward.
        kv_ops.append(&mut request.kv_ops);
        kv_ops.extend(wire_ops(pool.engine.take_ops()));
        pool.engine.stamp(&Stamp {
            id: ReqId(key),
            forward,
            start_tokens: u32::try_from(start).map_err(|e| e.to_string())?,
            end_tokens: u32::try_from(end).map_err(|e| e.to_string())?,
            phase: if decoding {
                Phase::Decode
            } else {
                Phase::Prefill
            },
            speculative: verify,
        });
        kv_ops.extend(wire_ops(pool.engine.take_ops()));
        let page_tables = pool.page_tables(ReqId(key), start, end)?;
        // Every chunk of a replaying prefill carries its bounds: a later chunk
        // must still leave the shared pages below the hit alone.
        let (write_floor, window_start) = if decoding {
            (0, 0)
        } else {
            (request.write_floor, request.window_start)
        };
        rows.push(PipelineRow {
            request_id: key,
            step_id: request.step,
            cached_length: u32::try_from(start).map_err(|e| e.to_string())?,
            chunk_end: u32::try_from(end).map_err(|e| e.to_string())?,
            sample,
            page_tables,
            sampling: (sample && request.submission.sampling.temperature != 0.0).then(|| {
                // The request's whole context, without a verify row's drafts:
                // the length a single engine advances the seed by for this
                // step.
                let step = request
                    .submission
                    .sampling
                    .at_context(request.submission.tokens.len() as u64);
                PipelineSampling {
                    seed: step.seed,
                    temperature: step.temperature,
                    top_k: step.top_k,
                    top_p: step.top_p,
                }
            }),
            draft_tokens: if verify {
                u32::try_from(draft_width).map_err(|e| e.to_string())?
            } else {
                0
            },
            write_floor: u32::try_from(write_floor).map_err(|e| e.to_string())?,
            window_start: u32::try_from(window_start).map_err(|e| e.to_string())?,
            seat: request.seat,
        });
        if verify {
            tokens.push(i64::from(request.submission.tokens[request.cached]));
            tokens.extend_from_slice(&request.drafts);
        } else {
            tokens.extend(
                request.submission.tokens[start..end]
                    .iter()
                    .map(|&t| i64::from(t)),
            );
        }
        offsets.push(u32::try_from(tokens.len()).map_err(|e| e.to_string())?);
        selected.push((key, end));
    }
    if rows.is_empty() {
        return Ok(false);
    }
    let mut plan = coordinator.reserve(rows, tokens, offsets, Instant::now())?;
    if plan.work_id != forward {
        return Err("the reserved plan is not the work the rows were stamped as".into());
    }
    plan.kv_ops = kv_ops;
    if !clients.publish(coordinator, &plan)? {
        coordinator.rollback(plan.work_id)?;
        for (key, _) in selected {
            ready.push_back(key);
        }
        tracing::debug!("pipeline worker queues backpressured");
        return Ok(false);
    }
    let dispatched = Instant::now();
    for (key, end) in selected {
        let request = requests.get_mut(&key).expect("selected request");
        if let Some(tracker) = &request.submission.tracker {
            tracker.begin_prefill_phase();
        }
        request.in_flight += 1;
        request.dispatched = end;
        request.forwards.push_back(forward);
        request.step += 1;
        if request.dispatchable(cap, span) {
            ready.push_back(key);
        }
        if let Some(delay) = request.observe_dispatch(dispatched) {
            engine_telemetry::metrics::record_pipeline_load_delay(delay);
        }
    }
    Ok(true)
}

/// How often the coordinator drains reader notifications.
const EXPORT_POLL_PERIOD: Duration = Duration::from_millis(20);

type PollTask = tokio::task::JoinHandle<Vec<Result<TierReply, String>>>;

/// The pool's queued device ops as a plan carries them to the stages: a
/// zero is a copy from the leaf's null page 0. A peer copy never arises, since
/// a pipeline's pool has one replica.
fn wire_ops(ops: Vec<Op>) -> Vec<PipelineKvOp> {
    ops.into_iter()
        .filter_map(|op| match op {
            Op::Zero { leaf, id } => Some(PipelineKvOp {
                leaf: u32::from(leaf.0),
                src: 0,
                dst: id.0,
            }),
            Op::Copy { leaf, src, dst, .. } => Some(PipelineKvOp {
                leaf: u32::from(leaf.0),
                src: src.0,
                dst: dst.0,
            }),
            Op::PeerCopy { .. } => None,
        })
        .collect()
}

/// A request's tokens as the stages' wire and the handle digest carry them.
fn wire_tokens(tokens: &[u32]) -> Vec<i64> {
    tokens.iter().map(|&t| i64::from(t)).collect()
}

/// Request data shared by every stage fragment, including one lease deadline.
struct ExportInput<'a> {
    request: u64,
    num_tokens: usize,
    tables: Vec<PipelinePageTable>,
    reservation: &'a [u8],
    media_digest: Vec<u8>,
    deadline: u64,
    digest: u64,
}

/// Builds a handle from committed pages and the stage registrations cached at startup.
/// The caller installs the hold only if publication wins the race with cancellation.
fn mint(
    submission: &Submission,
    export: &KvExport,
    tables: Vec<PipelinePageTable>,
    stages: &[export::Descriptor],
    config: &export::PipelineExportConfig,
) -> Result<(Arc<[u8]>, Instant), KvTransferError> {
    use engine_disagg::{Clock, SystemClock};
    let lease = engine_core::disagg::DisaggConfig::default()
        .lease_for(export.lease.filter(|d| d.as_millis() != 0));
    let tokens = wire_tokens(&submission.tokens);
    let expiry = Instant::now() + lease + export::UNREAD_EXPORT_GRACE;
    let input = ExportInput {
        request: submission.key,
        num_tokens: tokens.len(),
        tables,
        reservation: &export.reservation,
        media_digest: submission.images.as_ref().map_or_else(Vec::new, |images| {
            engine_disagg::handle::media_digest(images.images())
        }),
        deadline: SystemClock
            .unix_ms()
            .saturating_add(u64::try_from(lease.as_millis()).unwrap_or(u64::MAX)),
        digest: engine_disagg::handle::token_digest(&tokens),
    };
    let fragments = stages
        .iter()
        .map(|stage| stage.fragment(&input))
        .collect::<Result<_, _>>()
        .map_err(KvTransferError::InvalidHandle)?;
    let mut handle = engine_disagg::pipeline::PipelineKvHandle::join(
        &config.contract,
        config.capabilities.compat_digest.clone(),
        fragments,
        &tokens,
    )?;
    handle.reservation.clone_from(&export.reservation);
    let bytes = handle.encode_to_bytes();
    let limit = engine_disagg::handle::MAX_HANDLE_BYTES;
    #[cfg(feature = "test-util")]
    let limit = limit.min((config.handle_limit)(submission.key));
    if bytes.len() > limit {
        return Err(KvTransferError::NoCapacity);
    }
    Ok((Arc::from(bytes), expiry))
}

/// Only a notice from the registered incarnation of a stage can settle it.
async fn poll_exports(
    config: &PipelineServingConfig,
    client: &TierClient,
    stages: &[export::Descriptor],
    export_poll: &mut Option<PollTask>,
    last_poll: &mut Instant,
    requests: &mut BTreeMap<u64, RequestState>,
    release_exports: &ExportReleaseQueue,
) -> Result<(), String> {
    if export_poll
        .as_ref()
        .is_some_and(tokio::task::JoinHandle::is_finished)
    {
        let replies = export_poll
            .take()
            .expect("finished poll")
            .await
            .map_err(|e| e.to_string())?;
        for (stage, reply) in replies.into_iter().enumerate() {
            let descriptor = &stages[stage].template;
            match reply {
                Ok(TierReply::ExportNotices { instance, messages })
                    if instance == descriptor.source_instance =>
                {
                    for message in messages {
                        retention::notice(requests, stage, descriptor.devices.len(), &message);
                    }
                }
                Ok(_) => return Err(format!("invalid export registration on stage {stage}")),
                Err(error) => tracing::warn!(stage,%error,"PP export notification poll failed"),
            }
        }
    }
    let mut queue = release_exports.lock().map_err(|e| e.to_string())?;
    for bytes in queue.drain(..) {
        retention::release(requests, &bytes);
    }
    drop(queue);
    retention::settle(requests, Instant::now());
    if export_poll.is_none()
        && last_poll.elapsed() >= EXPORT_POLL_PERIOD
        && requests.values().any(|r| r.hold.is_some())
    {
        let client = client.clone();
        let budget = config.export_call_timeout;
        *export_poll = Some(tokio::spawn(async move {
            client.call_all(&TierCall::PollExports, budget).await
        }));
        *last_poll = Instant::now();
    }
    Ok(())
}

/// Whether `plan` holds the pipeline's `declared` leaves first, each one a
/// stage serves, and after them only scratch leaves, the verify ring a
/// self-drafting last stage appends. The agreement folds every scratch leaf
/// into one class: a KV group's per-request ring, which is one of the
/// pipeline's leaves and sits among them in cache order (before a `DSpark`
/// draft's leaf), and the verify ring after them. So a scratch leaf may sit
/// anywhere.
pub(crate) fn serves_leaves(plan: &Plan, declared: usize) -> bool {
    plan.leaves.len() >= declared
        && (plan.leaves.iter().enumerate()).all(|(i, leaf)| match leaf.class.kind() {
            LeafKind::Full | LeafKind::Recurrent => i < declared,
            LeafKind::Window { tokens } => i < declared && tokens > 0,
            LeafKind::Scratch => true,
            LeafKind::Embedding => false,
        })
}

#[cfg(test)]
mod enqueue_tests {
    use super::*;
    use crate::pipeline::prefill_timing_tests::request;

    #[test]
    fn elapsed_time_and_remaining_work_share_one_budget() {
        let gauges = Gauges::new(4, 2, Some(Duration::from_secs(2)), 1_000, Some(1_000));
        let mut ahead = request(Instant::now(), None).submission;
        ahead.key = 2;
        let mut waiting = VecDeque::from([ahead]);
        let canceled = Mutex::new(CancelState::default());
        let submitted = Instant::now().checked_sub(Duration::from_secs(1)).unwrap();
        let submission = request(submitted, None).submission;
        let stream = submission.stream.clone();

        enqueue(&gauges, &mut waiting, &canceled, submission).unwrap();

        assert_eq!(waiting.len(), 1);
        assert!(matches!(
            stream.error(),
            Some(StreamError::PrefillRefused(PrefillRefusal {
                reason: PrefillRefusalReason::OverBudget,
                ..
            }))
        ));
    }

    #[test]
    fn a_queued_request_keeps_its_prediction_only_when_a_rate_prices_it() {
        for (nominal, priced) in [(Some(1_000), true), (None, false)] {
            let gauges = Gauges::new(4, 2, None, 1_000, nominal);
            let mut ahead = request(Instant::now(), None).submission;
            ahead.key = 2;
            let mut waiting = VecDeque::from([ahead]);
            let canceled = Mutex::new(CancelState::default());
            let submitted = Instant::now().checked_sub(Duration::from_secs(1)).unwrap();

            enqueue(
                &gauges,
                &mut waiting,
                &canceled,
                request(submitted, None).submission,
            )
            .unwrap();

            assert_eq!(waiting.len(), 2);
            // The second already waited, then 1,002 work ahead at 1,000 a second.
            let predicted = waiting.back().unwrap().predicted;
            assert_eq!(
                predicted.is_some_and(|p| p >= Duration::from_millis(2_002)),
                priced,
                "{predicted:?}"
            );
        }
    }

    #[test]
    fn budget_refusal_retires_requests_even_when_canceled_after_the_loop_snapshot() {
        for cancel_after_snapshot in [false, true] {
            let gauges = Gauges::new(4, 2, Some(Duration::from_secs(1)), 1_000, Some(1_000));
            let mut ahead = request(Instant::now(), None).submission;
            ahead.key = 2;
            let mut waiting = VecDeque::from([ahead]);
            let submission = request(Instant::now(), None).submission;
            let id = submission.key;
            let stream = submission.stream.clone();
            let canceled = Mutex::new(CancelState {
                active: BTreeMap::from([(id, None), (99, None)]),
                canceled: BTreeSet::from([99]),
            });
            let canceled_ids = canceled.lock().unwrap().canceled.clone();
            assert!(!canceled_ids.contains(&id));
            if cancel_after_snapshot {
                canceled.lock().unwrap().canceled.insert(id);
            }

            enqueue(&gauges, &mut waiting, &canceled, submission).unwrap();

            assert_eq!(waiting.len(), 1);
            assert!(matches!(
                stream.error(),
                Some(StreamError::PrefillRefused(_))
            ));
            let state = canceled.lock().unwrap();
            assert!(state.active.keys().copied().eq([99]));
            assert_eq!(state.canceled, BTreeSet::from([99]));
        }
    }
}

#[cfg(test)]
mod prefill_timing_tests {
    use super::*;

    pub(super) fn request(
        submitted_at: Instant,
        tracker: Option<Arc<RequestTracker>>,
    ) -> RequestState {
        RequestState {
            submission: Submission {
                _admission: Arc::new(tokio::sync::Semaphore::new(1))
                    .try_acquire_owned()
                    .unwrap(),
                cap_permit: None,
                submitted_at,
                predicted: None,
                key: 1,
                short_grow_at: None,
                tokens: vec![1, 2],
                peak: Demand::default(),
                never_fits: false,
                held_tokens: 2,
                max_new_tokens: 1,
                ignore_eos: true,
                sampling: SamplerConfig::default(),
                tracker,
                stream: Arc::new(AsyncTokenStream::new(RequestId(1))),
                presence: None,
                export: Some(Arc::new(KvExport::new(None))),
                queued: None,
                arrival_device_pages: None,
                lookup_keys: None,
                lookup_deferred: false,
                dkv_cache_hint: None,
                media: Vec::new(),
                images: None,
            },
            seat: 1,
            active: None,
            hit_pages: 0,
            cached: 0,
            replays: false,
            write_floor: 0,
            window_start: 0,
            tier_pages: Vec::new(),
            drafts: Vec::new(),
            step: 0,
            generated: 0,
            in_flight: 0,
            dispatched: 0,
            done: false,
            loading: false,
            kv_ops: Vec::new(),
            forwards: VecDeque::new(),
            hold: None,
            admitted_at: submitted_at,
            first_dispatch: None,
            prefill_ready_at: None,
        }
    }

    #[test]
    fn readiness_uses_receipt_and_first_dispatch_and_records_once() {
        let received = Instant::now();
        let tracker = Arc::new(RequestTracker::new_at(received));
        let mut request = request(received + Duration::from_secs(2), Some(tracker.clone()));
        request.admitted_at = received + Duration::from_secs(4);
        request.first_dispatch = Some(received + Duration::from_secs(7));
        let ready = received + Duration::from_secs(37);
        request.cached = 1;
        assert!(request.observe_prefill_ready(ready).is_none());
        request.cached = 2;
        let timing = request.observe_prefill_ready(ready).unwrap();
        assert_eq!(timing.ttft, Duration::from_secs(37));
        assert_eq!(timing.execution, Some(Duration::from_secs(30)));
        assert!(
            request
                .observe_prefill_ready(ready + Duration::from_secs(5))
                .is_none()
        );
        request.done = true;
        assert!(
            request
                .observe_prefill_ready(ready + Duration::from_secs(10))
                .is_none()
        );
        assert_eq!(request.prefill_ready_at, Some(ready));
        assert!(tracker.ttft_ms().is_none());
        assert!(tracker.prefill_time_ms().is_none());
        assert!(tracker.tpot_ms().is_none());
        assert_eq!(tracker.osl_tokens(), 0);
    }

    #[test]
    fn load_delay_runs_from_submission_to_the_first_dispatch_only() {
        let submitted = Instant::now();
        let mut request = request(submitted, None);
        request.admitted_at = submitted + Duration::from_secs(2);
        let first = submitted + Duration::from_secs(5);
        assert_eq!(
            request.observe_dispatch(first),
            Some(Duration::from_secs(5))
        );
        assert_eq!(
            request.observe_dispatch(first + Duration::from_secs(3)),
            None
        );
        assert_eq!(request.first_dispatch, Some(first));
    }

    #[test]
    fn load_wait_runs_from_admission_and_only_for_a_request_that_loaded() {
        let submitted = Instant::now();
        let mut request = request(submitted, None);
        request.admitted_at = submitted + Duration::from_secs(2);
        assert_eq!(
            request.observe_loaded(submitted + Duration::from_secs(3)),
            None
        );
        request.loading = true;
        assert_eq!(
            request.observe_loaded(submitted + Duration::from_secs(6)),
            Some(Duration::from_secs(4))
        );
        assert!(!request.loading);
        assert_eq!(
            request.observe_loaded(submitted + Duration::from_secs(9)),
            None
        );
    }

    #[test]
    fn trackerless_readiness_uses_submission_without_inventing_execution() {
        let submitted = Instant::now();
        let mut request = request(submitted, None);
        request.cached = 2;
        let timing = request
            .observe_prefill_ready(submitted + Duration::from_secs(12))
            .unwrap();
        assert_eq!(timing.ttft, Duration::from_secs(12));
        assert_eq!(timing.execution, None);
    }

    #[test]
    fn canceled_and_generating_requests_do_not_record_readiness() {
        let now = Instant::now();
        let mut request = request(now, None);
        request.cached = 2;
        request.done = true;
        assert!(request.observe_prefill_ready(now).is_none());
        assert!(request.prefill_ready_at.is_none());
        request.done = false;
        request.submission.export = None;
        assert!(request.observe_prefill_ready(now).is_none());
        assert!(request.prefill_ready_at.is_none());
    }
}

#[cfg(test)]
mod kv_pool_tests {
    use engine_kv::pool::AdmitCtx;

    use super::*;
    use crate::pipeline::agreement::{
        PoolShape, ProposalLeaf, ProposalRows, StageProposal, agree_stages,
    };

    /// A full-attention plan with 16-token pages and prefix caching.
    fn plan() -> Plan {
        let proposal = StageProposal {
            leaves: vec![ProposalLeaf {
                name: "g0.full".into(),
                window_tokens: None,
                ratio: 1,
                replayed_window: false,
                private_pages: false,
                rows: ProposalRows::Paged,
            }],
            huge_bytes: 1 << 20,
            huge_pages: 32,
        };
        let shape = PoolShape {
            page_size: 16,
            max_seq_len: 128,
            max_batch_size: 2,
            prefix_caching: true,
        };
        agree_stages(&[proposal], &shape).unwrap().1
    }

    #[test]
    fn a_short_grow_keeps_the_failed_rows_pages_until_retirement() {
        let mut plan = plan();
        plan.huge_pages = 9;
        let mut pool = KvPool::with_env(plan, &EngineConfig::default());
        let mut request = prefill_timing_tests::request(Instant::now(), None);
        request.submission.tokens = vec![1; 128];
        // Bypass coordinator admission to force a shortfall even when
        // reservations are correct. Only eight pages are usable.
        for id in [1, 2] {
            let adm = Admit {
                id: ReqId(id),
                tokens: &request.submission.tokens,
                media: &[],
                through: 16,
                presence: None,
                peer: None,
            };
            pool.engine.try_admit(&adm, AdmitCtx::default()).unwrap();
        }
        request.in_flight = 1;
        assert!(!request.grow(&mut pool, 128, 0, None).unwrap());
        assert!(request.done);
        assert!(matches!(
            request.submission.stream.error(),
            Some(StreamError::KvAdmissionExhausted)
        ));
        assert_eq!(pool.engine.seated(), 2);
        assert!(pool.engine.request(ReqId(1)).is_some());
    }

    /// Finishes a 53-token request, then admits a 70-token continuation of
    /// it and returns the continuation's cached tokens.
    fn continuation_hit(engine: &mut Engine) -> u32 {
        let first: Vec<u32> = (1..=53).collect();
        let next: Vec<u32> = (1..=70).collect();
        let adm = Admit {
            id: ReqId(1),
            tokens: &first,
            media: &[],
            through: 53,
            presence: None,
            peer: None,
        };
        engine.try_admit(&adm, AdmitCtx::default()).unwrap();
        engine.commit(ReqId(1), &first, 53);
        if let Some(lease) = engine.release(ReqId(1), Release::Finish) {
            engine.drop_lease(lease);
        }
        engine.take_ops();
        let adm = Admit {
            id: ReqId(2),
            tokens: &next,
            media: &[],
            through: 70,
            presence: None,
            peer: None,
        };
        let admitted = engine.try_admit(&adm, AdmitCtx::default()).unwrap();
        admitted.cached_tokens
    }

    /// The coordinator's pool exports the `max.kv.*` series a complete
    /// engine's pool does, by the plan's leaf names, its counters as deltas.
    #[test]
    fn the_pool_exports_the_kv_series_by_leaf() {
        let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
        let registry = telemetry.registry().clone();
        let sample = |name: &str, label: (&str, &str)| -> f64 {
            registry
                .gather()
                .iter()
                .filter(|f| f.name() == name)
                .flat_map(|f| f.get_metric().iter())
                .filter(|m| {
                    m.get_label()
                        .iter()
                        .any(|l| l.name() == label.0 && l.value() == label.1)
                })
                .map(|m| m.get_counter().value() + m.get_gauge().value())
                .sum()
        };
        let mut pool = KvPool::with_env(plan(), &EngineConfig::default());
        let mut prev = None;
        assert_eq!(continuation_hit(&mut pool.engine), 48);
        pool.record_metrics(&mut prev);
        // A second snapshot with nothing new adds nothing.
        pool.record_metrics(&mut prev);
        assert_eq!(sample("max_kv_events_total", ("event", "admits")), 2.0);
        assert_eq!(
            sample("max_kv_prefix_hit_tokens_total", ("source", "local")),
            48.0
        );
        assert!(sample("max_kv_leaf_pages", ("leaf", "g0.full")) > 0.0);
    }

    #[test]
    fn the_pool_keeps_exact_end_tails_off_when_the_environment_turns_them_on() {
        let env = EngineConfig {
            exact_end_tails: Some(true),
            ..EngineConfig::default()
        };
        // With tails on, the continuation resumes inside the fourth page.
        let mut tails = Engine::new(plan(), env.clone());
        assert_eq!(continuation_hit(&mut tails), 53);

        let mut pool = KvPool::with_env(plan(), &env);
        assert_eq!(continuation_hit(&mut pool.engine), 48);
    }

    #[test]
    fn the_pool_takes_the_connector_only_mode_from_the_environment() {
        let env = EngineConfig {
            only_tier_hits: true,
            ..EngineConfig::default()
        };
        assert!(
            KvPool::with_env(plan(), &env)
                .engine
                .config()
                .only_tier_hits
        );
    }

    /// No stage runs the coordinator's ops, so a compaction move would leave
    /// the stages' bytes behind the page ids they are sent: it stays off
    /// whatever the environment asks.
    #[test]
    fn the_pool_never_compacts_huge_pages() {
        let env = EngineConfig {
            max_huge_blocks_compacted_per_step: 4,
            ..EngineConfig::default()
        };
        let pool = KvPool::with_env(plan(), &env);
        assert_eq!(pool.engine.config().max_huge_blocks_compacted_per_step, 0);
    }
}

/// Seeded admission and growth over the coordinator's own pool, peak and
/// outstanding demand, with the leaf ratios of a 16-stage prefill whose last
/// stage holds a one-page-per-huge-page draft window. Each case checks that
/// no grow comes up short and that the seated requests' remaining demand
/// still fits after every admission and grow.
#[cfg(test)]
mod reservation_pressure_tests {
    use super::{
        agreement::{PoolShape, ProposalLeaf, ProposalRows, StageProposal, agree_stages},
        *,
    };

    #[derive(Debug, Default, PartialEq, Eq)]
    struct Outcome {
        admitted: usize,
        /// Admissions after which the seated requests' demand no longer fits.
        broken: usize,
        /// Successful non-final grows after which it no longer fits.
        lost: usize,
        /// Grows that came up short.
        short: usize,
        /// Grows that left the ticket's demand below a fresh walk's for a
        /// window leaf, or off it for any other.
        stale: usize,
        /// Grows that left the ticket's demand too high to fit.
        high: usize,
        /// Grows priced against a demand an earlier row of the ticket spent.
        repriced: usize,
        /// Grows inside the row's reach, which are not priced.
        unpriced: usize,
    }

    #[derive(Debug, Clone, Copy)]
    enum Window {
        Shared,
        Replayed,
        Private,
    }

    #[derive(Debug, Clone, Copy)]
    struct Case {
        window: Window,
        window_tokens: u32,
        /// Window pages in a huge page.
        window_ratio: u32,
        huge_pages: u32,
        chunk: usize,
        /// Rows a ticket grows before any of them commits.
        rows: usize,
    }

    fn pool(case: Case) -> KvPool {
        let Case {
            window,
            window_tokens,
            window_ratio,
            huge_pages,
            ..
        } = case;
        let leaves: Vec<_> = [5, 80, 640, 40, 2560, window_ratio]
            .into_iter()
            .enumerate()
            .map(|(i, ratio)| ProposalLeaf {
                name: format!("g{i}.leaf"),
                ratio,
                window_tokens: (i == 5).then_some(window_tokens),
                replayed_window: i == 5 && matches!(window, Window::Replayed),
                private_pages: i == 5 && matches!(window, Window::Private),
                rows: if i == 3 || i == 4 {
                    ProposalRows::Scratch { zeroed: false }
                } else {
                    ProposalRows::Paged
                },
            })
            .collect();
        let stages: Vec<_> = (0..16)
            .map(|i| StageProposal {
                leaves: leaves[..if i == 15 { 6 } else { 5 }].to_vec(),
                huge_bytes: 655_360,
                huge_pages,
            })
            .collect();
        let shape = PoolShape {
            page_size: 128,
            max_seq_len: 20_480,
            max_batch_size: 32,
            prefix_caching: true,
        };
        KvPool::with_env(
            agree_stages(&stages, &shape).unwrap().1,
            &EngineConfig::default(),
        )
    }

    /// [`run_tickets`] with one row a ticket and one window page a huge page.
    fn run(
        window: Window,
        seed: u64,
        chunk: usize,
        window_tokens: u32,
        huge_pages: u32,
        ticks: u64,
    ) -> Outcome {
        let case = Case {
            window,
            window_tokens,
            window_ratio: 1,
            huge_pages,
            chunk,
            rows: 1,
        };
        run_tickets(case, seed, ticks)
    }

    /// Admits prompts from 12 shared-prefix families while seats and pages
    /// allow, and each tick grows `rows` seated requests from a random one on
    /// by one chunk, against one demand as a ticket does, then commits them.
    fn run_tickets(case: Case, seed: u64, ticks: u64) -> Outcome {
        let Case { chunk, rows, .. } = case;
        let mut pool = pool(case);
        let mut rng = seed;
        let mut rand = || {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            usize::try_from(rng >> 32).unwrap()
        };
        let mut live = BTreeMap::new();
        let mut out = Outcome::default();
        for tick in 1..=ticks {
            let family = u32::try_from(rand() % 12 + 1).unwrap();
            let n = 128 * (1 + rand() % 144) + rand() % 128;
            let shared = (rand() % 130 + 1) * 128;
            let mut tokens = vec![family; n];
            if shared < n {
                tokens[shared..].fill(u32::try_from(tick).unwrap() + 100);
            }
            if live.len() < 32 {
                let peak = pool.peak(n, chunk);
                let outstanding = pool.outstanding(&live);
                let mut need = outstanding.clone();
                need.merge(&peak);
                if pool.engine.can_satisfy(&need) {
                    let adm = Admit {
                        id: ReqId(tick),
                        tokens: &tokens,
                        media: &[],
                        through: u32::try_from(n.min(chunk)).unwrap(),
                        presence: None,
                        peer: None,
                    };
                    let held = u32::try_from(n).unwrap();
                    match pool
                        .engine
                        .try_admit_with_peak(&adm, &peak, &outstanding, held)
                    {
                        Ok(admitted) => {
                            out.admitted += 1;
                            let mut request = prefill_timing_tests::request(Instant::now(), None);
                            request.submission.key = tick;
                            request.submission.tokens = tokens;
                            request.submission.peak = peak;
                            request.submission.held_tokens = held;
                            let hit = admitted.cached_tokens as usize;
                            request.cached = if admitted.replays_window {
                                replay_floor(pool.plan(), hit)
                            } else {
                                hit
                            };
                            live.insert(tick, request);
                            if !pool.engine.can_satisfy(&pool.outstanding(&live)) {
                                out.broken += 1;
                            }
                        }
                        Err(Refusal::NoRoom) => {}
                        Err(error) => panic!("{error:?}"),
                    }
                    pool.engine.take_ops();
                }
            }
            if live.is_empty() {
                continue;
            }
            let first = rand() % live.len();
            let keys: Vec<u64> = live.keys().copied().collect();
            let mut ticket = None;
            let mut spent = false;
            let mut ended = vec![];
            let mut grown = vec![];
            for key in keys.iter().cycle().skip(first).take(rows.min(keys.len())) {
                let request = &live[key];
                let start = request.cached;
                let end = (start + chunk).min(request.submission.tokens.len());
                let before = pool.engine.usage();
                let priced = pool.price_grow(&live, *key, end, start, &mut ticket);
                let unpriced = priced.is_none();
                let result = pool.engine.grow_reserved(
                    ReqId(*key),
                    u32::try_from(end).unwrap(),
                    u32::try_from(start).unwrap(),
                    priced,
                );
                match result {
                    Ok(()) => {
                        let request = live.get_mut(key).unwrap();
                        request.in_flight = 1;
                        request.dispatched = end;
                        grown.push((*key, end));
                    }
                    Err(GrowError::Oom(_)) => {
                        out.short += 1;
                        ended.push(*key);
                        continue;
                    }
                    Err(error) => panic!("{error:?}"),
                }
                let fresh = pool.outstanding(&live);
                if !pool.engine.can_satisfy(&fresh) {
                    out.lost += 1;
                }
                if unpriced {
                    out.unpriced += 1;
                    assert_eq!(pool.engine.usage(), before, "an unpriced grow took a page");
                    continue;
                }
                out.repriced += usize::from(std::mem::replace(&mut spent, true));
                let kept = ticket.as_ref().unwrap();
                out.high += usize::from(!pool.engine.can_satisfy(kept));
                out.stale += usize::from(pool.plan().leaves.iter().any(|leaf| {
                    let (kept, fresh) = (kept.get(leaf.id), fresh.get(leaf.id));
                    match leaf.class.kind() {
                        LeafKind::Window { .. } => kept < fresh,
                        _ => kept != fresh,
                    }
                }));
            }
            for (key, end) in grown {
                let request = live.get_mut(&key).unwrap();
                pool.engine.commit(
                    ReqId(key),
                    &request.submission.tokens,
                    u32::try_from(end).unwrap(),
                );
                request.cached = end;
                request.in_flight = 0;
                if end == request.submission.tokens.len() {
                    ended.push(key);
                }
            }
            for key in ended {
                live.remove(&key);
                if let Some(lease) = pool.engine.release(ReqId(key), Release::Finish) {
                    pool.engine.drop_lease(lease);
                }
            }
            if !pool.engine.can_satisfy(&pool.outstanding(&live)) {
                out.lost += 1;
            }
            pool.engine.take_ops();
        }
        out
    }

    /// A chunk's grow leaves the shared huge pages that other seated requests'
    /// later chunks need for the draft window.
    #[test]
    fn a_grow_leaves_the_pages_later_chunks_reserved() {
        let out = run(Window::Private, 8, 511, 8192, 145, 200);
        assert!(out.admitted > 0);
        assert_eq!((out.broken, out.lost, out.short), (0, 0, 0), "{out:?}");
    }

    /// The same pressure on a draft window that a prefix hit rebuilds by
    /// replay.
    #[test]
    fn a_replayed_window_keeps_its_reservation() {
        let out = run(Window::Replayed, 8, 511, 8192, 145, 200);
        assert!(out.admitted > 0);
        assert_eq!((out.broken, out.lost, out.short), (0, 0, 0), "{out:?}");
    }

    /// A shared window page counts for every reader that keeps it to the end,
    /// and a newcomer pays for the page it takes from a reader that would
    /// have slid past it. These seeds broke the reservation or came up short
    /// when either rule was missing.
    #[test]
    fn a_shared_window_page_counts_for_every_reader_that_keeps_it() {
        for (seed, chunk, huge_pages) in [
            (1, 1024, 180),
            (17, 1024, 180),
            (89, 511, 180),
            (218, 1024, 150),
            (218, 511, 180),
        ] {
            let out = run(Window::Shared, seed, chunk, 4096, huge_pages, 400);
            assert!(out.admitted > 0);
            assert_eq!(
                (out.broken, out.lost, out.short),
                (0, 0, 0),
                "seed {seed}: {out:?}"
            );
        }
    }

    /// A ticket prices the seated requests once, and each row's grow keeps
    /// that demand at or above a fresh walk's, for the pages it took and the
    /// window pages it slid out.
    #[test]
    fn a_ticket_keeps_its_demand_current_across_rows() {
        for window in [Window::Private, Window::Replayed, Window::Shared] {
            for (window_tokens, huge_pages, chunk) in [(8192, 145, 511), (2048, 120, 300)] {
                let case = Case {
                    window,
                    window_tokens,
                    window_ratio: 1,
                    huge_pages,
                    chunk,
                    rows: 4,
                };
                let out = run_tickets(case, 8, 200);
                assert!(out.repriced > 0 && out.unpriced > 0, "{case:?}: {out:?}");
                assert_eq!(
                    (out.broken, out.lost, out.short, out.stale, out.high),
                    (0, 0, 0, 0, 0),
                    "{case:?}: {out:?}"
                );
            }
        }
    }

    /// A page a row slides past while another request reads it frees nothing,
    /// so the ticket's demand does not add it back. These seeds left the
    /// demand too high to fit when it did, and then broke the reservation.
    #[test]
    fn a_slid_page_another_request_reads_is_not_promised_again() {
        for (seed, window_ratio, window_tokens, huge_pages, chunk, rows) in [
            (54, 2, 4096, 180, 1024, 4),
            (26, 4, 2048, 100, 511, 4),
            (40, 16, 8192, 145, 511, 1),
        ] {
            let case = Case {
                window: Window::Shared,
                window_tokens,
                window_ratio,
                huge_pages,
                chunk,
                rows,
            };
            let out = run_tickets(case, seed, 200);
            assert_eq!(
                (out.broken, out.lost, out.short, out.stale, out.high),
                (0, 0, 0, 0, 0),
                "seed {seed}, {case:?}: {out:?}"
            );
        }
    }
}
