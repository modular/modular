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
//! The engine's phase vocabulary and host-time recorder.
//!
//! One enum is the source of truth for four planes: the profiler range name an
//! external tool shows, the OTLP span name, the metric attribute, and the digest
//! key. They match by string equality, so correlating a timeline against a
//! trace against a log needs no translation table.
//!
//! Identifiers are dotted and lowercase, with the first segment naming the
//! component. Dot depth is hierarchy, so detail rolls up into its parent by
//! prefix and a report can group a component's phases by sorting.
//!
//! # Accounting
//!
//! Only [`Kind::Leaf`] phases are summed against wall clock. The distinction
//! matters because the annotations nest — the executor's outer execute window
//! contains input-build, launch, and sample; the host-to-device copies sit
//! inside input-build — so summing every annotated range would exceed wall
//! clock and make the closed-book check meaningless.
//!
//! Every phase is recorded from the one engine loop thread, so the leaves form a
//! single book that closes against the window. That is why a container must be a
//! [`Kind::Scope`] and a nested measurement a [`Kind::Detail`]. The one nesting
//! the guard in `engine_core::phase` allows is a leaf inside an accounted phase,
//! typically a device wait in the middle of host work: it carves the inner
//! leaf's span out of the phases around it, so the sum stays honest. A detail
//! inside a detail is not carved out: the outer detail's total contains the
//! inner one, so a report subtracts a detail's children from it by dot depth
//! rather than adding both.

use std::{
    ffi::CStr,
    marker::PhantomData,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

/// What role a phase plays in time accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Summed against wall clock. Mutually exclusive with every other leaf: the
    /// engine runs one loop on one thread, so leaves partition its time.
    Leaf,
    /// Recorded and reported, but nested inside a leaf, so excluded from the
    /// sum. Rolls up to its parent by dot prefix.
    Detail,
    /// A container or identity marker. Emits a profiler range but is never
    /// timed, because it overlaps the leaves inside it.
    Scope,
}

macro_rules! phases {
    ($( $variant:ident => $id:literal, $cname:literal, $kind:expr, $color:expr );* $(;)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum Phase {
            $($variant),*
        }

        impl Phase {
            /// Every phase, in declaration order.
            pub const ALL: &'static [Phase] = &[$(Phase::$variant),*];

            /// The canonical dotted identifier. Used verbatim as the profiler
            /// range name, the metric attribute, and the digest key; the OTLP
            /// span name is this with a `max.` prefix.
            #[must_use]
            pub const fn id(self) -> &'static str {
                match self { $(Phase::$variant => $id),* }
            }

            /// The identifier as a C string, for the profiler shim.
            #[must_use]
            pub const fn cname(self) -> &'static CStr {
                match self { $(Phase::$variant => $cname),* }
            }

            #[must_use]
            pub const fn kind(self) -> Kind {
                match self { $(Phase::$variant => $kind),* }
            }

            #[must_use]
            pub const fn color(self) -> u32 {
                match self { $(Phase::$variant => $color),* }
            }
        }
    };
}

mod hue {
    pub const ENGINE: u32 = 0xFF66_CCFF;
    pub const ENGINE_LOOP: u32 = 0xFF88_DDFF;
    pub const EXEC: u32 = 0xFFFF_8800;
    pub const EXEC_FORWARD: u32 = 0xFFFF_AA33;
    pub const EXEC_SAMPLE: u32 = 0xFFFF_CC66;
    pub const SCHED: u32 = 0xFF00_AA44;
    pub const SCHED_ADVANCE: u32 = 0xFF00_DD66;
    pub const SAMPLER: u32 = 0xFF88_44CC;
    pub const SPEC_BUILD: u32 = 0xFF00_CCAA;
    pub const SPEC_EXEC: u32 = 0xFF00_AA88;
    pub const SPEC_PARSE: u32 = 0xFF33_DDBB;
    pub const SPEC_TEARDOWN: u32 = 0xFF00_8866;
    pub const KV: u32 = 0xFFCC_4488;
    pub const OVERLAP: u32 = 0xFFB5_BAF5;
}

phases! {
    // ---- Scopes: containers and identity markers, never timed -------------
    EngineStep    => "engine.step",    c"engine.step",    Kind::Scope, hue::ENGINE;
    EngineLoop    => "engine.loop",    c"engine.loop",    Kind::Scope, hue::ENGINE_LOOP;
    ExecExecute   => "exec.execute",   c"exec.execute",   Kind::Scope, hue::EXEC;
    CaptureWarmup => "capture.warmup", c"capture.warmup", Kind::Scope, hue::EXEC;
    SamplerWarmup => "sampler.warmup", c"sampler.warmup", Kind::Scope, hue::SAMPLER;

    // ---- Scheduler ---------------------------------------------------------
    SchedConstruct => "sched.construct", c"sched.construct", Kind::Leaf, hue::SCHED;
    SchedAdvance   => "sched.advance",   c"sched.advance",   Kind::Leaf, hue::SCHED_ADVANCE;
    SchedIdle      => "sched.idle",      c"sched.idle",      Kind::Leaf, hue::SCHED;

    // Detail inside sched.construct. Both run within batch construction, so a
    // leaf would double count against `sched.construct`.
    SchedKvExtend    => "sched.construct.kv_extend",    c"sched.construct.kv_extend",    Kind::Detail, hue::KV;
    SchedGrammarMask => "sched.construct.grammar_mask", c"sched.construct.grammar_mask", Kind::Detail, hue::SCHED;
    // The rest of batch construction, in program order, so the details together
    // cover nearly all of `sched.construct`. None encloses another detail: the
    // grow loop and the grammar passes stay `kv_extend` and `grammar_mask`.
    SchedReservations => "sched.construct.reservations", c"sched.construct.reservations", Kind::Detail, hue::SCHED;
    SchedIntake       => "sched.construct.intake",       c"sched.construct.intake",       Kind::Detail, hue::SCHED;
    // Disaggregated imports, in program order: validate new handles, poll the
    // transfer connector, activate the landed, then claim pages and post the
    // reads. Four siblings, not one phase with children, since a detail rolls
    // up into a leaf and none encloses another.
    SchedImportsPlan     => "sched.construct.imports_plan",     c"sched.construct.imports_plan",     Kind::Detail, hue::KV;
    SchedImportsPoll     => "sched.construct.imports_poll",     c"sched.construct.imports_poll",     Kind::Detail, hue::KV;
    SchedImportsActivate => "sched.construct.imports_activate", c"sched.construct.imports_activate", Kind::Detail, hue::KV;
    SchedImportsAdmit    => "sched.construct.imports_admit",    c"sched.construct.imports_admit",    Kind::Detail, hue::KV;
    SchedKvPoll       => "sched.construct.kv_poll",      c"sched.construct.kv_poll",      Kind::Detail, hue::KV;
    SchedPrefixKeys   => "sched.construct.prefix_keys",  c"sched.construct.prefix_keys",  Kind::Detail, hue::SCHED;
    SchedSnapshot     => "sched.construct.snapshot",     c"sched.construct.snapshot",     Kind::Detail, hue::SCHED;
    // The snapshot window's own split, in program order: the prefix refresh,
    // binding queued rows to DP replicas, the tier lookups the stage pass
    // starts, and the stage walk with the loads, ready-keeping and requeuing
    // it ends in. Children of `snapshot` by dot depth, so a detail is not
    // carved out of its parent detail: `snapshot`'s total contains all of
    // them, and only the leaf's one-level residual sum excludes them.
    SchedPrefixRefresh => "sched.construct.snapshot.prefix_refresh",  c"sched.construct.snapshot.prefix_refresh",  Kind::Detail, hue::KV;
    SchedDpBind        => "sched.construct.snapshot.dp_bind",        c"sched.construct.snapshot.dp_bind",        Kind::Detail, hue::SCHED;
    SchedTierPrefetch  => "sched.construct.snapshot.tier_prefetch",  c"sched.construct.snapshot.tier_prefetch",  Kind::Detail, hue::KV;
    SchedPrefillStages => "sched.construct.snapshot.prefill_stages", c"sched.construct.snapshot.prefill_stages", Kind::Detail, hue::SCHED;
    SchedPrefixLookup => "sched.construct.prefix_lookup", c"sched.construct.prefix_lookup", Kind::Detail, hue::KV;
    SchedPolicy       => "sched.construct.policy",       c"sched.construct.policy",       Kind::Detail, hue::SCHED;
    SchedClaim        => "sched.construct.claim",        c"sched.construct.claim",        Kind::Detail, hue::KV;
    SchedDecodeRows   => "sched.construct.decode_rows",  c"sched.construct.decode_rows",  Kind::Detail, hue::SCHED;
    SchedSpecDrafts   => "sched.construct.spec_drafts",  c"sched.construct.spec_drafts",  Kind::Detail, hue::SPEC_BUILD;
    SchedInputs       => "sched.construct.inputs",       c"sched.construct.inputs",       Kind::Detail, hue::SCHED;
    SchedTelemetry    => "sched.construct.telemetry",    c"sched.construct.telemetry",    Kind::Detail, hue::SCHED;
    SchedKvSteps      => "sched.construct.kv_steps",     c"sched.construct.kv_steps",     Kind::Detail, hue::KV;

    // The idle loop's dKV offload poll. A detail, not a leaf: leaves partition
    // wall clock and this one re-covers `sched.idle`.
    SchedIdleDkvPoll => "sched.idle.dkv_poll", c"sched.idle.dkv_poll", Kind::Detail, hue::KV;

    // ---- Executor ----------------------------------------------------------
    ExecBuildInputs => "exec.build_inputs", c"exec.build_inputs", Kind::Leaf, hue::EXEC;
    ExecLaunch      => "exec.launch",       c"exec.launch",       Kind::Leaf, hue::EXEC_FORWARD;
    // The synchronous eager forward: one blocking `execute_model_with`, which is
    // enqueue plus the wait for the device to finish it. Blocking, and separate
    // from `exec.launch` for exactly that reason — billing it to launch reads a
    // device-bound engine as host-bound, since the digest sums non-blocking
    // leaves as removable host work. The async path splits the same work into
    // `exec.launch` (enqueue) and `exec.gpu_wait` (the await) itself.
    ExecForward     => "exec.forward",      c"exec.forward",      Kind::Leaf, hue::EXEC_FORWARD;
    ExecGpuWait     => "exec.gpu_wait",     c"exec.gpu_wait",     Kind::Leaf, hue::EXEC_FORWARD;
    ExecSample      => "exec.sample",       c"exec.sample",       Kind::Leaf, hue::EXEC_SAMPLE;
    // A block-diffusion step's whole denoise loop: every canvas's steps,
    // their launches and blocking D2H reads. A leaf, like exec.sample: in
    // the synchronous loop it overlaps no other leaf, and its device waits
    // are the loop's own.
    ExecDenoise     => "exec.denoise",      c"exec.denoise",      Kind::Leaf, hue::EXEC_SAMPLE;
    ExecRetire      => "exec.retire",       c"exec.retire",       Kind::Leaf, hue::EXEC;
    // One cache-miss image's vision-encoder forward (uploads, execute,
    // blocking D2H), recorded inside `VisionExecutor::encode`. A leaf: in the
    // synchronous engine loop it overlaps no other leaf; on the overlap
    // loop's sync-fallback path it nests inside `exec.launch` and inflates it
    // there, like `exec.build_inputs` and `exec.sample`.
    ExecVisionEncode => "exec.vision_encode", c"exec.vision_encode", Kind::Leaf, hue::EXEC_FORWARD;
    // CPU launch packing; a leaf because no accounted phase encloses it
    // in the synchronous path, as with exec.vision_encode.
    ExecVisionPack => "exec.vision_pack", c"exec.vision_pack", Kind::Leaf, hue::EXEC_FORWARD;
    // CPU output splitting; a leaf because the encoder phase has ended
    // and input-build has not started in the synchronous path.
    ExecVisionSplit => "exec.vision_split", c"exec.vision_split", Kind::Leaf, hue::EXEC_FORWARD;
    // Per-miss embedding copy and cache insert; a leaf because no accounted
    // phase encloses this loop in the synchronous path.
    ExecVisionCommit => "exec.vision_commit", c"exec.vision_commit", Kind::Leaf, hue::EXEC_FORWARD;

    // Detail inside exec.build_inputs / exec.launch / exec.sample / exec.retire.
    ExecH2dTokens       => "exec.build_inputs.h2d_tokens",       c"exec.build_inputs.h2d_tokens",       Kind::Detail, hue::EXEC;
    ExecH2dRowOffsets   => "exec.build_inputs.h2d_row_offsets",  c"exec.build_inputs.h2d_row_offsets",  Kind::Detail, hue::EXEC;
    ExecH2dCacheLengths => "exec.build_inputs.h2d_cache_lengths", c"exec.build_inputs.h2d_cache_lengths", Kind::Detail, hue::EXEC;
    ExecH2dLookupTable  => "exec.build_inputs.h2d_lookup_table", c"exec.build_inputs.h2d_lookup_table", Kind::Detail, hue::EXEC;
    ExecH2dImageEmbeds  => "exec.build_inputs.h2d_image_embeddings", c"exec.build_inputs.h2d_image_embeddings", Kind::Detail, hue::EXEC;
    // The graph input stager's send: every copy the step staged, issued at
    // once. The `h2d_*` details above cover writing host staging only.
    ExecH2dSend         => "exec.build_inputs.h2d_send",         c"exec.build_inputs.h2d_send",         Kind::Detail, hue::EXEC;
    ExecGraphReplay     => "exec.launch.graph_replay",           c"exec.launch.graph_replay",           Kind::Detail, hue::EXEC_FORWARD;
    SamplerSample       => "exec.sample.sampler",                c"exec.sample.sampler",                Kind::Detail, hue::SAMPLER;
    // The share of `exec.retire` that ran before the next launch instead of
    // behind it. Detail, not a leaf: it re-covers its parent's window.
    ExecRetireDrain     => "exec.retire.drain",                  c"exec.retire.drain",                  Kind::Detail, hue::OVERLAP;
    // The overlap launch waiting for its sampler to reach the stream, so the
    // token readback can be enqueued behind it. Submission, not completion: a
    // long tail here means the runtime worker is stalled, not the device.
    ExecSamplerSubmit   => "exec.launch.sampler_submit",         c"exec.launch.sampler_submit",         Kind::Detail, hue::OVERLAP;
    // The overlap retire's wait for the step's token readback to land: the
    // device time still left in the step when the host gets to it.
    ExecTokenReadbackWait => "exec.gpu_wait.token_readback",     c"exec.gpu_wait.token_readback",       Kind::Detail, hue::OVERLAP;
    // A full device synchronize, which polls deferred frees: making room for a
    // map or a capture, saving proposal distributions, a context step.
    ExecDeviceSync => "exec.gpu_wait.device_sync", c"exec.gpu_wait.device_sync", Kind::Detail, hue::OVERLAP;
    // The captured spec overlap launch's parts: staging host state into the
    // captured map, the device feed from the in-flight step (submission
    // awaited), an on-demand capture, and enqueueing the output readback.
    ExecSpecStage    => "exec.launch.spec_stage",    c"exec.launch.spec_stage",    Kind::Detail, hue::SPEC_BUILD;
    ExecSpecFeed     => "exec.launch.spec_feed",     c"exec.launch.spec_feed",     Kind::Detail, hue::OVERLAP;
    ExecSpecCapture  => "exec.launch.spec_capture",  c"exec.launch.spec_capture",  Kind::Detail, hue::SPEC_EXEC;
    ExecSpecReadback => "exec.launch.spec_readback", c"exec.launch.spec_readback", Kind::Detail, hue::OVERLAP;
    // Room and map break down spec_stage; proposal saving sits outside it and
    // readback. Details group under the nearest leaf, so these are siblings
    // of spec_stage under exec.launch in the digest.
    ExecSpecStageMap    => "exec.launch.spec_stage_map",    c"exec.launch.spec_stage_map",    Kind::Detail, hue::SPEC_BUILD;
    ExecSpecStageRoom   => "exec.launch.spec_stage_room",   c"exec.launch.spec_stage_room",   Kind::Detail, hue::SPEC_BUILD;
    ExecSpecStageStore  => "exec.launch.spec_stage_store",  c"exec.launch.spec_stage_store",  Kind::Detail, hue::SPEC_BUILD;

    // ---- Speculative decode ------------------------------------------------
    // Replaces the executor's build/launch/sample leaves on the spec path: the
    // fused step returns before reaching them, so they never overlap.
    SpecBuildInput  => "spec.build_input",  c"spec.build_input",  Kind::Leaf, hue::SPEC_BUILD;
    SpecExecute     => "spec.execute",      c"spec.execute",      Kind::Leaf, hue::SPEC_EXEC;
    SpecParseOutput => "spec.parse_output", c"spec.parse_output", Kind::Leaf, hue::SPEC_PARSE;
    SpecTeardown    => "spec.teardown",     c"spec.teardown",     Kind::Leaf, hue::SPEC_TEARDOWN;
}

impl Phase {
    /// Whether this phase's time is spent waiting rather than doing removable
    /// host work — on the device, on the scheduler, or on a client.
    ///
    /// Not every wait has its own range. On the main decode path the blocking
    /// D2H that waits for graph completion happens inside the sampler, so
    /// `exec.sample` is wall time the host cannot shorten by being faster; the
    /// same is true of the spec step's output parse, and of the vision encode,
    /// whose D2H synchronizes on the encoder forward. Counting those as host
    /// work would classify a device-bound engine as host-bound, which is the
    /// single most expensive wrong answer this classifier can give.
    #[must_use]
    pub const fn is_blocking(self) -> bool {
        matches!(
            self,
            Self::ExecForward
                | Self::ExecGpuWait
                | Self::ExecSample
                | Self::ExecDenoise
                | Self::ExecVisionEncode
                | Self::SchedIdle
                | Self::SpecExecute
                | Self::SpecParseOutput
        )
    }

    /// Whether this phase is the engine having nothing to do, as distinct from
    /// waiting on the device for work it already issued.
    #[must_use]
    pub const fn is_starvation(self) -> bool {
        matches!(self, Self::SchedIdle)
    }

    /// The parent phase id for a [`Kind::Detail`] phase, by dot prefix.
    #[must_use]
    pub fn parent_id(self) -> Option<&'static str> {
        if self.kind() != Kind::Detail {
            return None;
        }
        let id = self.id();
        id.rfind('.').map(|i| &id[..i])
    }

    #[must_use]
    pub fn is_accounted(self) -> bool {
        self.kind() == Kind::Leaf
    }

    /// Whether opening this phase suppresses recording for its duration.
    ///
    /// Startup warmup drives the step's own code paths, so it emits the same
    /// phases while belonging to no measured window — and emits them
    /// asymmetrically, staging inputs without opening their parent leaves. The
    /// property lives on the phase rather than at the call site: a warmup path
    /// that forgets to suppress produces detail counts that outnumber their
    /// parents, which is not obvious in review.
    #[must_use]
    pub const fn suppresses_recording(self) -> bool {
        matches!(self, Self::CaptureWarmup | Self::SamplerWarmup)
    }
}

impl std::fmt::Display for Phase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.id())
    }
}

// ---- Recorder --------------------------------------------------------------

/// Log2-spaced duration buckets, in microseconds: bucket `i` holds durations in
/// `[2^i, 2^(i+1))` us, so the resolved range runs from 1 us to ~16.8 s. The top
/// bucket is open-ended — a longer occurrence saturates into it and its
/// percentile reads as ~12.6 s, with `max_ns` carrying the true tail. Enough
/// resolution for a percentile estimate at a fixed, allocation-free cost.
const BUCKETS: usize = 24;

#[derive(Default)]
struct Slot {
    count: AtomicU64,
    total_ns: AtomicU64,
    max_ns: AtomicU64,
    buckets: [AtomicU64; BUCKETS],
}

impl Slot {
    const fn new() -> Self {
        #[allow(clippy::declare_interior_mutable_const)] // Per-slot init value.
        const ZERO: AtomicU64 = AtomicU64::new(0);
        Self {
            count: ZERO,
            total_ns: ZERO,
            max_ns: ZERO,
            buckets: [ZERO; BUCKETS],
        }
    }
}

/// The accumulated phase totals and the phase in flight.
///
/// The process has one, [`GLOBAL`]. A test scope ([`crate::test_scope`]) owns
/// another, so its totals see only what its own threads record.
pub(crate) struct PhaseRecorder {
    /// One slot per phase, indexed by the enum's discriminant.
    slots: [Slot; Phase::ALL.len()],
    /// The unbounded phase the engine loop is inside right now, if any.
    ///
    /// [`record`] books a phase when it ends, which costs a reader at most one
    /// occurrence for a phase that ends promptly. `sched.idle` need not end: with no
    /// watchdog deadline and no queued work the loop blocks on a notification, and
    /// nothing about a digest scrape wakes it. So a server that served a burst and
    /// then parked has an idle span that is minutes long and wholly unrecorded, and
    /// a digest built there reports the burst as though it were current — hiding the
    /// one condition `idle_starved` exists to name.
    ///
    /// One word rather than a pair, so no reader can see a phase joined to another
    /// span's start: the high 8 bits are the phase's discriminant, the low 56 are
    /// nanoseconds since [`OPEN_EPOCH`], which is 833 days of range.
    open: AtomicU64,
}

impl PhaseRecorder {
    pub(crate) const fn new() -> Self {
        #[allow(clippy::declare_interior_mutable_const)]
        const EMPTY: Slot = Slot::new();
        Self {
            slots: [EMPTY; Phase::ALL.len()],
            open: AtomicU64::new(OPEN_NONE),
        }
    }
}

impl std::fmt::Debug for PhaseRecorder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhaseRecorder").finish_non_exhaustive()
    }
}

/// The process's recorder, used whenever no test scope is active.
static GLOBAL: PhaseRecorder = PhaseRecorder::new();

/// The process's recorder, whatever this thread is bound to.
pub(crate) fn global_recorder() -> &'static PhaseRecorder {
    &GLOBAL
}

/// The recorder this thread writes to and reads from.
fn recorder() -> &'static PhaseRecorder {
    crate::context::current().map_or(&GLOBAL, |ctx| ctx.phases)
}

fn bucket_of(micros: u64) -> usize {
    // `ilog2` of 0 is undefined, so 0 and 1 us both land in bucket 0.
    let idx = if micros < 2 {
        0
    } else {
        micros.ilog2() as usize
    };
    idx.min(BUCKETS - 1)
}

thread_local! {
    /// Suppression depth for this thread. See [`suppress`].
    static SUPPRESSED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Stop recording phase samples on this thread until the guard drops.
///
/// The mechanism behind [`Phase::suppresses_recording`]. Prefer opening a warmup
/// scope, which takes one of these for you; reach for this directly only where
/// there is no scope to hang it on.
#[must_use = "recording resumes as soon as the guard is dropped"]
pub fn suppress() -> Suppressed {
    SUPPRESSED.with(|d| d.set(d.get().saturating_add(1)));
    Suppressed(PhantomData)
}

/// Guard returned by [`suppress`]; restores recording on drop.
///
/// The field is private so the guard cannot be forged: a `Suppressed` that was
/// never paired with a [`suppress`] call would decrement on drop and re-enable
/// recording inside an outer suppression. The raw-pointer marker makes it
/// neither `Send` nor `Sync`, because the depth it decrements is thread-local —
/// moving a guard to another thread would leave the source thread suppressed
/// forever and decrement a count it never incremented.
#[derive(Debug)]
pub struct Suppressed(PhantomData<*const ()>);

impl Drop for Suppressed {
    fn drop(&mut self) {
        SUPPRESSED.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

fn suppressed() -> bool {
    SUPPRESSED.with(std::cell::Cell::get) > 0
}

/// Record one occurrence of `phase`. Three relaxed atomic adds; safe to call
/// from any thread, including the executor's hot loop.
///
/// [`Kind::Scope`] phases are ignored: they overlap the leaves inside them, so
/// recording them would break the closed-book check. Samples taken while this
/// thread holds a [`suppress`] guard are ignored too.
pub fn record(phase: Phase, elapsed: Duration) {
    recorder().record(phase, elapsed);
}

impl PhaseRecorder {
    /// [`record`] into this recorder, which an open phase's guard uses to book
    /// where it was published.
    fn record(&self, phase: Phase, elapsed: Duration) {
        if phase.kind() == Kind::Scope || suppressed() {
            return;
        }
        self.book(phase, elapsed);
    }

    fn book(&self, phase: Phase, elapsed: Duration) {
        let slot = &self.slots[phase as usize];
        let ns = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        slot.count.fetch_add(1, Ordering::Relaxed);
        slot.total_ns.fetch_add(ns, Ordering::Relaxed);
        slot.buckets[bucket_of(elapsed.as_micros().try_into().unwrap_or(u64::MAX))]
            .fetch_add(1, Ordering::Relaxed);
        slot.max_ns.fetch_max(ns, Ordering::Relaxed);
    }
}

// ---- The phase in flight ---------------------------------------------------

/// Sentinel for "no phase in flight". A discriminant of 0xFF cannot collide
/// with a real one, which the assertion below keeps true as phases are added.
const OPEN_NONE: u64 = u64::MAX;
const OPEN_NS_BITS: u32 = 56;
const OPEN_NS_MASK: u64 = (1 << OPEN_NS_BITS) - 1;

const _: () = assert!(
    Phase::ALL.len() < 0xFF,
    "the packed open-phase word gives the discriminant 8 bits, and 0xFF is the empty sentinel"
);

/// Monotonic base for [`PhaseRecorder::open`]. Its own, rather than the digest's process start:
/// this must be set by the time the first phase opens, whether or not a metrics
/// provider was ever installed.
static OPEN_EPOCH: OnceLock<Instant> = OnceLock::new();

fn open_epoch_ns() -> u64 {
    u64::try_from(OPEN_EPOCH.get_or_init(Instant::now).elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Publish `phase` as in flight, and record it when the guard drops.
///
/// For a phase that can run unbounded — see [`PhaseRecorder::open`]. Everything else should use
/// `engine_core::phase!`, which costs three atomic adds at the end and nothing
/// at the start; this additionally publishes the span, so a digest built while
/// it is still open sees the time it has already taken.
#[must_use = "the span is only published while the guard is held"]
pub fn open(phase: Phase) -> OpenPhase {
    // A suppressed or scope phase will not be recorded on close, so publishing
    // it would leak time into a window that excludes it.
    let published = phase.kind() != Kind::Scope && !suppressed();
    let recorder = recorder();
    if published {
        recorder.open.store(
            ((phase as u64) << OPEN_NS_BITS) | (open_epoch_ns() & OPEN_NS_MASK),
            Ordering::SeqCst,
        );
    }
    OpenPhase {
        phase,
        start: Instant::now(),
        published,
        recorder,
    }
}

/// Guard from [`open`]: withdraws the published span and records the phase.
#[derive(Debug)]
pub struct OpenPhase {
    phase: Phase,
    start: Instant,
    published: bool,
    /// Where the span was published and is booked on close, even if this guard
    /// drops on a thread bound to another recorder.
    recorder: &'static PhaseRecorder,
}

impl Drop for OpenPhase {
    fn drop(&mut self) {
        // Withdraw before booking, never after. A reader caught between the two
        // sees neither the open span nor the completed one and under-reports by
        // this one occurrence; the other order would show it in both and read as
        // the engine spending more time than the process has been alive.
        if self.published {
            self.recorder.open.store(OPEN_NONE, Ordering::SeqCst);
        }
        self.recorder.record(self.phase, self.start.elapsed());
    }
}

fn decode_open(word: u64) -> Option<Phase> {
    usize::try_from(word >> OPEN_NS_BITS)
        .ok()
        .and_then(|i| Phase::ALL.get(i))
        .copied()
}

#[derive(Debug, Clone)]
pub struct PhaseAggregate {
    pub phase: Phase,
    pub count: u64,
    pub total_ns: u64,
    pub max_ns: u64,
    /// Log2-microsecond histogram, for percentile estimation.
    pub buckets: [u64; BUCKETS],
}

impl PhaseAggregate {
    /// Calls that took at least `2^first_bucket` microseconds, from the log2
    /// buckets. Bucket 14 starts at 16.4 ms and bucket 16 at 65.5 ms, the two
    /// tail thresholds exported as `max.phase.slow_calls`.
    #[must_use]
    pub fn calls_in_buckets_from(&self, first_bucket: usize) -> u64 {
        self.buckets.iter().skip(first_bucket).sum()
    }

    /// Bucket-interpolated quantile in microseconds. An estimate over log2
    /// buckets, so it is coarse in the tail by construction — reported with its
    /// method for that reason.
    #[must_use]
    pub fn quantile_us(&self, q: f64) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let rank = q * self.count as f64;
        let mut cumulative = 0u64;
        for (i, &n) in self.buckets.iter().enumerate() {
            cumulative += n;
            #[allow(clippy::cast_precision_loss)]
            if cumulative as f64 >= rank {
                // Bucket i covers [2^i, 2^(i+1)) us; report its midpoint, which
                // is the least-wrong single value for a log-spaced bucket.
                let lo = if i == 0 { 0.0 } else { (1u64 << i) as f64 };
                let hi = (1u64 << (i + 1)) as f64;
                return f64::midpoint(lo, hi);
            }
        }
        #[allow(clippy::cast_precision_loss)]
        {
            self.max_ns as f64 / 1000.0
        }
    }
}

/// Read every phase that has been recorded at least once, plus the time already
/// spent in the phase currently in flight.
///
/// Live totals, cumulative from process start. That is the same span
/// [`crate::digest`] divides them by, so the book closes without any baseline to
/// subtract: the shares that decide `bound` are taken against the accounted
/// total rather than against wall clock.
///
/// An in-flight span contributes its elapsed time but not an occurrence: its
/// duration is not final, so it has no bucket and cannot move a quantile. A
/// phase whose first occurrence is still running therefore reports `count` 0
/// against a real `total_ns`, which is the honest reading — no sample has
/// completed, and the time has still been spent.
#[must_use]
pub fn snapshot() -> Vec<PhaseAggregate> {
    recorder().snapshot()
}

/// The live total of one phase, cumulative from process start, or 0 when it has
/// no sample.
///
/// One relaxed load: no histogram copy and no open-span adjustment, so a reader
/// that runs every step can pay for it. [`snapshot`] is the whole-recorder
/// read, and it copies every phase's histogram.
#[must_use]
pub fn total_ns(phase: Phase) -> u64 {
    recorder().total_ns(phase)
}

/// The phases one batch construction books, in declaration order: the direct
/// children of [`Phase::SchedConstruct`].
///
/// A fixed list, so a per-step reader can hold their totals in an array and
/// read each with [`total_ns`] instead of copying the whole recorder.
pub const SCHED_CONSTRUCT_PARTS: &[Phase] = &[
    Phase::SchedKvExtend,
    Phase::SchedGrammarMask,
    Phase::SchedReservations,
    Phase::SchedIntake,
    Phase::SchedImportsPlan,
    Phase::SchedImportsPoll,
    Phase::SchedImportsActivate,
    Phase::SchedImportsAdmit,
    Phase::SchedKvPoll,
    Phase::SchedPrefixKeys,
    Phase::SchedSnapshot,
    Phase::SchedPrefixLookup,
    Phase::SchedPolicy,
    Phase::SchedClaim,
    Phase::SchedDecodeRows,
    Phase::SchedSpecDrafts,
    Phase::SchedInputs,
    Phase::SchedTelemetry,
    Phase::SchedKvSteps,
];

impl PhaseRecorder {
    /// [`total_ns`] from this recorder, which a test scope's reader uses.
    fn total_ns(&self, phase: Phase) -> u64 {
        self.slots[phase as usize].total_ns.load(Ordering::Relaxed)
    }

    /// Totals and the open span of this recorder, regardless of what the calling
    /// thread is bound to. The metric callbacks read their own recorder this way,
    /// since a scrape can run on a thread bound to none.
    pub(crate) fn snapshot(&self) -> Vec<PhaseAggregate> {
        // The open word brackets the totals, and only a bracket that closes on the
        // same value is used. The open word and the slots are separate locations, so
        // a span that closes mid-read would otherwise be counted twice — once from
        // the word, once from the total its close just booked. A reopened span
        // cannot forge the same word either: the low 56 bits are its start in
        // nanoseconds.
        let before = self.open.load(Ordering::SeqCst);
        let mut out: Vec<PhaseAggregate> = Phase::ALL
            .iter()
            .filter_map(|&phase| {
                let slot = &self.slots[phase as usize];
                let count = slot.count.load(Ordering::Relaxed);
                if count == 0 {
                    return None;
                }
                let mut buckets = [0u64; BUCKETS];
                for (dst, src) in buckets.iter_mut().zip(slot.buckets.iter()) {
                    *dst = src.load(Ordering::Relaxed);
                }
                Some(PhaseAggregate {
                    phase,
                    count,
                    total_ns: slot.total_ns.load(Ordering::Relaxed),
                    max_ns: slot.max_ns.load(Ordering::Relaxed),
                    buckets,
                })
            })
            .collect();

        if before == OPEN_NONE || self.open.load(Ordering::SeqCst) != before {
            return out;
        }
        let Some(phase) = decode_open(before) else {
            return out;
        };
        let elapsed = open_epoch_ns().saturating_sub(before & OPEN_NS_MASK);
        match out.iter_mut().find(|a| a.phase == phase) {
            Some(a) => a.total_ns = a.total_ns.saturating_add(elapsed),
            None => out.push(PhaseAggregate {
                phase,
                count: 0,
                total_ns: elapsed,
                max_ns: 0,
                buckets: [0; BUCKETS],
            }),
        }
        out
    }
}

/// True once any phase has been recorded, so the digest can tell "accounting is
/// not compiled in" from "accounting is on but the engine is idle".
#[must_use]
pub fn is_recording() -> bool {
    let recorder = recorder();
    Phase::ALL
        .iter()
        .any(|&p| recorder.slots[p as usize].count.load(Ordering::Relaxed) > 0)
}

/// How many phases can produce a sample, i.e. all but [`Kind::Scope`].
/// The denominator [`unobserved`]'s length is measured against.
#[must_use]
pub fn recordable_count() -> usize {
    Phase::ALL
        .iter()
        .filter(|p| p.kind() != Kind::Scope)
        .count()
}

/// Declared phases with no sample in this process, in declaration order.
///
/// [`Kind::Scope`] phases are excluded, since [`record`] discards them by
/// design and they would always appear here.
///
/// Two very different situations produce the same silence: the code path did not
/// run (overlap off, spec off), or the phase has no emitter at all. From inside
/// the process they are indistinguishable, so the digest discloses the list
/// rather than judging it.
#[must_use]
pub fn unobserved() -> Vec<Phase> {
    let recorder = recorder();
    Phase::ALL
        .iter()
        .copied()
        .filter(|p| p.kind() != Kind::Scope)
        .filter(|p| recorder.slots[*p as usize].count.load(Ordering::Relaxed) == 0)
        .collect()
}

/// Serializes tests that touch the process-global recorder, and resets it on
/// acquisition. Cargo runs a crate's tests concurrently in one binary, so any
/// test asserting on totals must hold this for its duration.
#[cfg(test)]
pub(crate) fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static RECORDER: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = RECORDER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_for_test();
    guard
}

/// Clear every slot. Test-only: the recorder is process-global and additive,
/// so a test that asserts on totals must start from a known state.
#[cfg(test)]
pub(crate) fn reset_for_test() {
    GLOBAL.open.store(OPEN_NONE, Ordering::SeqCst);
    for slot in &GLOBAL.slots {
        slot.count.store(0, Ordering::Relaxed);
        slot.total_ns.store(0, Ordering::Relaxed);
        slot.max_ns.store(0, Ordering::Relaxed);
        for b in &slot.buckets {
            b.store(0, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{test_lock as exclusive, *};

    #[test]
    fn identifiers_are_unique_dotted_and_match_their_c_names() {
        let mut seen = std::collections::BTreeSet::new();
        for &p in Phase::ALL {
            assert!(seen.insert(p.id()), "duplicate phase id {}", p.id());
            assert!(
                p.id().contains('.'),
                "{} must be dotted so hierarchy works",
                p.id()
            );
            assert_eq!(
                p.cname().to_str().unwrap(),
                p.id(),
                "the C name is what an external profiler shows; it must equal the id"
            );
            assert!(
                p.id()
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '.' || c == '_'),
                "{} must be lowercase snake_case segments",
                p.id()
            );
        }
    }

    #[test]
    fn every_detail_phase_rolls_up_into_a_real_leaf() {
        let leaves: Vec<&str> = Phase::ALL
            .iter()
            .filter(|p| p.kind() == Kind::Leaf)
            .map(|p| p.id())
            .collect();
        let ids: Vec<&str> = Phase::ALL.iter().map(|p| p.id()).collect();
        for &p in Phase::ALL.iter().filter(|p| p.kind() == Kind::Detail) {
            // A detail may nest in another detail by dot depth; walking the
            // parent chain must still reach a leaf, and every step must be a
            // real phase, or the detail's time would be orphaned.
            let mut parent = p.parent_id().expect("a detail phase must have a parent");
            while !leaves.contains(&parent) {
                assert!(
                    ids.contains(&parent),
                    "{} rolls up through {parent}, which is not a phase",
                    p.id()
                );
                parent = Phase::ALL
                    .iter()
                    .find(|q| q.id() == parent)
                    .and_then(|q| q.parent_id())
                    .unwrap_or_else(|| {
                        panic!("{} nests in {parent}, which is not a detail", p.id())
                    });
            }
        }
    }

    /// The stager's send is part of building the forward's inputs, so it rolls
    /// up into `exec.build_inputs` like the per-input staging details.
    #[test]
    fn the_input_send_is_a_detail_of_exec_build_inputs() {
        assert_eq!(Phase::ExecH2dSend.kind(), Kind::Detail);
        assert_eq!(Phase::ExecH2dSend.parent_id(), Some("exec.build_inputs"));
        assert!(!Phase::ExecH2dSend.is_accounted());
    }

    /// Both overlap token-readback waits re-cover a leaf the step already
    /// books, so a leaf for either would double count it.
    #[test]
    fn the_overlap_token_readback_waits_are_details() {
        assert_eq!(
            Phase::ExecSamplerSubmit.parent_id(),
            Some("exec.launch"),
            "the submission wait runs inside the launch"
        );
        assert_eq!(
            Phase::ExecTokenReadbackWait.parent_id(),
            Some("exec.gpu_wait"),
            "the readback wait is device time, so it rolls up into the blocking leaf"
        );
        for p in [Phase::ExecSamplerSubmit, Phase::ExecTokenReadbackWait] {
            assert_eq!(p.kind(), Kind::Detail, "{p}");
            assert!(!p.is_accounted(), "{p}");
        }
    }

    /// Leaves partition wall clock, so a leaf here would double count the
    /// `sched.idle` window this poll runs inside.
    #[test]
    fn the_idle_dkv_poll_is_a_detail_of_sched_idle() {
        assert_eq!(Phase::SchedIdleDkvPoll.kind(), Kind::Detail);
        assert_eq!(Phase::SchedIdleDkvPoll.parent_id(), Some("sched.idle"));
        assert!(!Phase::SchedIdleDkvPoll.is_accounted());
    }

    /// Why the driver records that detail instead of opening it: `open` holds
    /// one in-flight slot, and dropping a nested guard does not give it back.
    #[test]
    fn recording_a_detail_keeps_its_parent_in_flight_but_nesting_open_does_not() {
        let _guard = exclusive();
        let _idle = open(Phase::SchedIdle);
        std::thread::sleep(Duration::from_millis(5));

        record(Phase::SchedIdleDkvPoll, Duration::from_millis(1));
        let parked = snapshot()
            .into_iter()
            .find(|a| a.phase == Phase::SchedIdle)
            .expect("the park is still running, so it must still be visible");
        assert_eq!(parked.count, 0, "the park has not ended");
        assert!(u128::from(parked.total_ns) >= Duration::from_millis(4).as_nanos());

        drop(open(Phase::SpecTeardown));
        assert!(
            !snapshot().iter().any(|a| a.phase == Phase::SchedIdle),
            "a nested open withdraws the park's span, and dropping it does not \
             restore it"
        );
    }

    /// An idle park waits for a client request, so charging it to the device
    /// would report a host-starved engine as gpu-bound — `classify` splits the
    /// window on exactly this pair of predicates.
    #[test]
    fn waiting_for_a_client_counts_as_starvation_not_device_wait() {
        assert!(Phase::SchedIdle.is_blocking());
        assert!(Phase::SchedIdle.is_starvation());
        for &p in &[
            Phase::ExecGpuWait,
            Phase::ExecSample,
            Phase::ExecVisionEncode,
            Phase::SpecExecute,
        ] {
            assert!(p.is_blocking() && !p.is_starvation(), "{p} is device wait");
        }
    }

    #[test]
    fn unobserved_lists_silent_leaves_and_never_scopes() {
        let _guard = exclusive();
        let silent = unobserved();
        assert!(
            silent.contains(&Phase::SpecTeardown),
            "nothing was recorded, so every non-scope phase is silent"
        );
        assert!(
            !silent.iter().any(|p| p.kind() == Kind::Scope),
            "`record` discards scopes by design, so they would always read as silent"
        );

        record(Phase::SpecTeardown, Duration::from_micros(10));
        assert!(!unobserved().contains(&Phase::SpecTeardown));
    }

    #[test]
    fn scopes_are_never_recorded_so_the_sum_stays_a_partition() {
        let _guard = exclusive();
        record(Phase::ExecExecute, Duration::from_millis(10));
        record(Phase::EngineStep, Duration::from_millis(10));
        assert!(
            snapshot().is_empty(),
            "a scope overlaps the leaves inside it; recording it would break the sum"
        );

        record(Phase::ExecGpuWait, Duration::from_millis(10));
        assert_eq!(snapshot().len(), 1);
    }

    #[test]
    fn totals_and_counts_accumulate() {
        let _guard = exclusive();
        for _ in 0..10 {
            record(Phase::SchedConstruct, Duration::from_micros(500));
        }
        let snap = snapshot();
        let agg = snap
            .iter()
            .find(|a| a.phase == Phase::SchedConstruct)
            .unwrap();
        assert_eq!(agg.count, 10);
        assert_eq!(agg.total_ns, 10 * 500_000);
        assert_eq!(agg.max_ns, 500_000);
    }

    #[test]
    fn vision_host_leaves_accumulate_each_occurrence() {
        let _guard = exclusive();
        for phase in [
            Phase::ExecVisionPack,
            Phase::ExecVisionSplit,
            Phase::ExecVisionCommit,
        ] {
            assert!(phase.is_accounted());
            assert!(!phase.is_blocking());
            record(phase, Duration::from_micros(100));
            record(phase, Duration::from_micros(200));
            let agg = snapshot().into_iter().find(|a| a.phase == phase).unwrap();
            assert_eq!(agg.count, 2);
            assert_eq!(agg.total_ns, 300_000);
            assert_eq!(agg.max_ns, 200_000);
        }
    }

    /// The failure this exists to catch: the engine loop parks on a
    /// notification with no deadline, so an idle server's `sched.idle` never
    /// ends and a phase booked only on completion is invisible for as long as
    /// the server stays idle — which is exactly when someone scrapes it to ask
    /// why nothing is happening.
    #[test]
    fn a_phase_still_in_flight_is_visible_with_the_time_it_has_taken() {
        let _guard = exclusive();

        let in_flight = open(Phase::SchedIdle);
        std::thread::sleep(Duration::from_millis(5));

        let snap = snapshot();
        let agg = snap
            .iter()
            .find(|a| a.phase == Phase::SchedIdle)
            .expect("an open span must appear before it ends");
        assert_eq!(
            agg.count, 0,
            "no occurrence has completed, so it contributes time but not a sample"
        );
        assert!(
            u128::from(agg.total_ns) >= Duration::from_millis(4).as_nanos(),
            "the time already spent parked must be reported, got {} ns",
            agg.total_ns
        );

        drop(in_flight);
        let closed = snapshot();
        let agg = closed
            .iter()
            .find(|a| a.phase == Phase::SchedIdle)
            .expect("the completed span must still be there");
        assert_eq!(agg.count, 1, "closing books exactly one occurrence");
        assert!(
            u128::from(agg.total_ns) < Duration::from_millis(500).as_nanos(),
            "the span must not be booked twice, once from the open word and once \
             from the close: {} ns",
            agg.total_ns
        );
    }

    /// An open span is time, not a sample: folding it into the buckets would
    /// give a duration that is still growing a fixed place in the histogram.
    #[test]
    fn an_open_span_leaves_the_quantiles_to_completed_occurrences() {
        let _guard = exclusive();
        for _ in 0..10 {
            record(Phase::SchedIdle, Duration::from_micros(100));
        }
        let before = snapshot()
            .into_iter()
            .find(|a| a.phase == Phase::SchedIdle)
            .unwrap();

        let _in_flight = open(Phase::SchedIdle);
        std::thread::sleep(Duration::from_millis(5));
        let during = snapshot()
            .into_iter()
            .find(|a| a.phase == Phase::SchedIdle)
            .unwrap();

        assert_eq!(during.count, before.count, "still ten completed samples");
        assert_eq!(
            during.buckets, before.buckets,
            "an unfinished duration has no bucket"
        );
        assert!(
            during.total_ns > before.total_ns,
            "the time spent so far is real and must be reported"
        );
    }

    #[test]
    fn quantiles_land_in_the_right_order_of_magnitude() {
        let _guard = exclusive();
        // 95 samples near 100 us and 5 at 100 ms: p50 must stay small while p99
        // reaches into the tail, which is why both are reported. (With only one
        // outlier in 100 the true p99 is still the small value — the estimator
        // is not wrong there, so the fixture has to put >1% in the tail.)
        for _ in 0..95 {
            record(Phase::ExecGpuWait, Duration::from_micros(100));
        }
        for _ in 0..5 {
            record(Phase::ExecGpuWait, Duration::from_millis(100));
        }

        let snap = snapshot();
        let agg = snap.iter().find(|a| a.phase == Phase::ExecGpuWait).unwrap();
        let p50 = agg.quantile_us(0.50);
        let p99 = agg.quantile_us(0.99);
        assert!(
            (64.0..=192.0).contains(&p50),
            "p50 {p50} should be near 100 us"
        );
        assert!(
            p99 > 50_000.0,
            "p99 {p99} must reach the 100 ms tail, not report the body"
        );
        reset_for_test();
    }

    #[test]
    fn an_untouched_recorder_reports_nothing_rather_than_zeroes() {
        let _guard = exclusive();
        assert!(!is_recording());
        assert!(snapshot().is_empty());
        record(Phase::SchedIdle, Duration::from_micros(1));
        assert!(is_recording());
    }

    /// Warmup runs the step's code paths without belonging to any measured
    /// window, and it runs them asymmetrically — staging inputs without opening
    /// `exec.build_inputs`. Recording that put samples in a detail counter its
    /// parent leaf never saw, so the detail could exceed its own parent.
    #[test]
    fn a_suppressed_region_records_nothing_and_recording_resumes_after_it() {
        let _guard = exclusive();

        {
            let _unrecorded = suppress();
            record(Phase::ExecH2dTokens, Duration::from_micros(100));
            record(Phase::ExecBuildInputs, Duration::from_micros(100));
            // Nested guards must not resume recording when the inner one drops.
            {
                let _inner = suppress();
                record(Phase::ExecH2dTokens, Duration::from_micros(100));
            }
            record(Phase::ExecH2dTokens, Duration::from_micros(100));
        }
        assert!(
            snapshot().is_empty(),
            "a suppressed region must leave the recorder untouched"
        );

        record(Phase::ExecH2dTokens, Duration::from_micros(100));
        let after = snapshot();
        let detail = after
            .iter()
            .find(|a| a.phase == Phase::ExecH2dTokens)
            .expect("recording must resume once the guard drops");
        assert_eq!(detail.count, 1);
        reset_for_test();
    }

    /// A detail phase must never carry more samples than the leaf that contains
    /// it. Warmup that stages inputs without opening the parent leaf breaks it.
    #[test]
    fn a_detail_never_outnumbers_its_parent_leaf() {
        let _guard = exclusive();

        for _ in 0..3 {
            {
                let _unrecorded = suppress();
                record(Phase::ExecH2dTokens, Duration::from_micros(50));
            }
            record(Phase::ExecBuildInputs, Duration::from_micros(50));
            record(Phase::ExecH2dTokens, Duration::from_micros(10));
        }

        let after = snapshot();
        let count = |p: Phase| after.iter().find(|a| a.phase == p).map_or(0, |a| a.count);
        assert_eq!(count(Phase::ExecH2dTokens), 3);
        assert_eq!(count(Phase::ExecBuildInputs), 3);
        assert!(count(Phase::ExecH2dTokens) <= count(Phase::ExecBuildInputs));
        reset_for_test();
    }

    /// The synchronous eager forward is a blocking wait, not removable host
    /// work: `execute_model_with` returns only once the device is done, so the digest
    /// must not sum it as host time.
    #[test]
    fn the_eager_forward_is_a_blocking_leaf() {
        assert!(Phase::ExecForward.is_blocking());
        assert!(!Phase::ExecForward.is_starvation());
        assert_eq!(Phase::ExecForward.kind(), Kind::Leaf);
        // The enqueue-only phase stays host work; the two must not be conflated.
        assert!(!Phase::ExecLaunch.is_blocking());
    }
}
