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
//! Process-global OpenTelemetry instruments for the Mach engine.
//!
//! [`Metrics`] groups the instruments by subsystem ([`RequestMetrics`],
//! [`SchedulerMetrics`]), created once off a single [`Meter`] and reused for the
//! process life. Each subsystem is declared as an `instruments!` table, and the
//! public `record_*` functions at the bottom resolve the global registry and
//! emit to its instruments.
//!
//! Per-request *state* lives separately in [`crate::timing::RequestTracker`];
//! this module only reads a finished tracker to emit its metrics.

/// Declares a struct of cumulative dKV totals with `plus` (merge two owners)
/// and `delta_from` (the growth since `prev`, for feeding OpenTelemetry
/// counters), each field by its rule. `count` and `ms` sum and diff
/// (saturating, a total that went backwards contributing zero); `level` sums
/// and ships its new value; `max` takes the larger and ships its new value;
/// `groups`, `reasons` and `nodes` apply the count rule per key, where a key
/// missing from `prev` diffs against zero.
macro_rules! dkv_totals {
    (
        $(#[$attr:meta])*
        pub struct $name:ident {
            $($(#[$fattr:meta])* $field:ident: $ty:ty => $rule:ident,)*
        }
    ) => {
        $(#[$attr])*
        pub struct $name {
            $($(#[$fattr])* pub $field: $ty,)*
        }

        impl $name {
            /// The process total of two owners' totals.
            #[must_use]
            pub fn plus(&self, other: &Self) -> Self {
                Self { $($field: dkv_totals!(@plus $rule, &self.$field, &other.$field),)* }
            }

            /// The per-field growth since `prev`; levels and maxima carry
            /// their new value.
            #[must_use]
            pub fn delta_from(&self, prev: &Self) -> Self {
                Self { $($field: dkv_totals!(@delta $rule, &self.$field, &prev.$field),)* }
            }
        }
    };
    (@plus count, $a:expr, $b:expr) => { (*$a).saturating_add(*$b) };
    (@plus level, $a:expr, $b:expr) => { (*$a).saturating_add(*$b) };
    (@plus ms, $a:expr, $b:expr) => { *$a + *$b };
    (@plus max, $a:expr, $b:expr) => { (*$a).max(*$b) };
    (@plus groups, $a:expr, $b:expr) => { plus_per_group($a, $b, |x, y| x.plus(y)) };
    (@plus reasons, $a:expr, $b:expr) => { plus_per_group($a, $b, |x, y| x.saturating_add(*y)) };
    (@plus nodes, $a:expr, $b:expr) => { plus_per_node($a, $b) };
    (@delta count, $n:expr, $p:expr) => { (*$n).saturating_sub(*$p) };
    (@delta ms, $n:expr, $p:expr) => { sub_ms(*$n, *$p) };
    (@delta level, $n:expr, $p:expr) => { *$n };
    (@delta max, $n:expr, $p:expr) => { *$n };
    (@delta groups, $n:expr, $p:expr) => { delta_per_group($n, $p, |x, y| x.delta_from(y)) };
    (@delta reasons, $n:expr, $p:expr) => { delta_per_group($n, $p, |x, y| x.saturating_sub(*y)) };
    (@delta nodes, $n:expr, $p:expr) => { delta_per_node($n, $p) };
}

use std::{
    collections::BTreeMap,
    sync::{
        LazyLock, Mutex, OnceLock, PoisonError,
        atomic::{AtomicI64, Ordering},
    },
    time::Duration,
};

use opentelemetry::{
    KeyValue,
    metrics::{Counter, Gauge, Histogram, Meter, ObservableCounter, UpDownCounter},
};

use crate::{
    phase::{self, Kind},
    timing::RequestTracker,
};

/// Declares a struct of instruments and its `new(meter)`, one row per
/// instrument: `field: kind("name", unit: "u", bounds: expr) "description",`
/// where `kind` is the `Meter` builder method and `unit`/`bounds` are optional.
macro_rules! instruments {
    (
        $(#[$attr:meta])*
        struct $name:ident {
            $($field:ident: $kind:ident(
                $metric:literal $(, unit: $unit:literal)? $(, bounds: $bounds:expr)?
            ) $desc:literal,)*
        }
    ) => {
        $(#[$attr])*
        struct $name {
            $($field: instruments!(@ty $kind),)*
        }

        impl $name {
            fn new(meter: &Meter) -> Self {
                Self {
                    $($field: meter
                        .$kind($metric)
                        $(.with_unit($unit))?
                        .with_description($desc)
                        $(.with_boundaries($bounds))?
                        .build(),)*
                }
            }
        }
    };
    (@ty u64_counter) => { Counter<u64> };
    (@ty f64_counter) => { Counter<f64> };
    (@ty i64_up_down_counter) => { UpDownCounter<i64> };
    (@ty u64_gauge) => { Gauge<u64> };
    (@ty f64_gauge) => { Gauge<f64> };
    (@ty u64_histogram) => { Histogram<u64> };
    (@ty f64_histogram) => { Histogram<f64> };
}

/// Declares a fieldless enum whose variants each carry a stable metric label,
/// with `label()` and `ALL` (declaration order).
macro_rules! labels {
    (
        $(#[$attr:meta])*
        $vis:vis enum $name:ident {
            $($(#[$vattr:meta])* $variant:ident = $label:literal,)*
        }
    ) => {
        $(#[$attr])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        $vis enum $name {
            $($(#[$vattr])* $variant,)*
        }

        impl $name {
            /// Every variant, in declaration order.
            #[allow(dead_code)]
            $vis const ALL: [Self; [$($label),*].len()] = [$(Self::$variant),*];

            /// The stable metric attribute value.
            #[must_use]
            $vis fn label(self) -> &'static str {
                match self {
                    $(Self::$variant => $label,)*
                }
            }
        }
    };
}

/// Instrumentation scope name for engine metrics.
const METRICS_SCOPE: &str = "mach-engine";

/// Process-global metrics registry, grouping the OpenTelemetry instruments by
/// subsystem. Created once (off a single [`Meter`]) and reused for the process
/// life via [`metrics`].
struct Metrics {
    /// Per-request lifecycle instruments (counts, tokens, latencies).
    request: RequestMetrics,
    /// Scheduler-loop instruments (queue depths, etc.).
    scheduler: SchedulerMetrics,
    /// Per-batch instruments (shape and cost of one forward pass).
    batch: BatchMetrics,
    /// KV-cache occupancy and prefix-cache effectiveness instruments.
    cache: CacheMetrics,
    /// Speculative-decoding acceptance instruments.
    spec_decode: SpecDecodeMetrics,
    /// Grammar (`FormatSpec`) compile and enforcement failure instruments.
    grammar: GrammarMetrics,
    /// Device graph capture/replay instruments.
    graph_capture: GraphCaptureMetrics,
    /// Vision encoder cache and encode instruments.
    vision: VisionMetrics,
    /// Media ingress and preprocess-pool instruments.
    media: MediaMetrics,
    /// External dKV cache-connector transfer instruments.
    dkv_connector: DkvConnectorMetrics,
    /// dKV tier attach state, recorded at boot and as a deferred replica attaches.
    dkv_tier: DkvTierMetrics,
    /// Prefill/decode disaggregation: export leases and imports.
    disagg: DisaggMetrics,
    /// Expert-parallel load balance, from the EPLB expert-load window.
    eplb: EplbMetrics,
    /// Host phase timers, read from the phase recorder at scrape time.
    /// `None` unless [`PHASE_ENV`] opts in.
    #[allow(dead_code)] // Held so the observable callbacks stay registered.
    phase: Option<PhaseMetrics>,
}

impl Metrics {
    fn new() -> Self {
        let meter = crate::meter(METRICS_SCOPE);
        Self {
            request: RequestMetrics::new(&meter),
            scheduler: SchedulerMetrics::new(&meter),
            batch: BatchMetrics::new(&meter),
            cache: CacheMetrics::new(&meter),
            spec_decode: SpecDecodeMetrics::new(&meter),
            grammar: GrammarMetrics::new(&meter),
            graph_capture: GraphCaptureMetrics::new(&meter),
            vision: VisionMetrics::new(&meter),
            media: MediaMetrics::new(&meter),
            dkv_connector: DkvConnectorMetrics::new(&crate::meter("dkv-connector")),
            dkv_tier: DkvTierMetrics::new(&meter),
            disagg: DisaggMetrics::new(&meter),
            eplb: EplbMetrics::new(&meter),
            phase: PhaseExport::from_env().map(|export| PhaseMetrics::new(&meter, export)),
        }
    }
}

/// First log2-microsecond bucket of the two `slow_calls` thresholds: bucket `i`
/// starts at `2^i` us, so 14 is 16.4 ms and 16 is 65.5 ms.
const SLOW_CALL_BUCKETS: [(usize, &str); 2] = [(14, "16.4"), (16, "65.5")];

/// Opt-in env var for the phase timers. Each exported phase costs four series
/// per pod and Datadog bills them as custom metrics, so nothing is exported
/// unless it is set: `leaf` (or `1`, `true`, `yes`) for the leaf phases, which
/// partition engine wall time, `detail` for the nested detail phases as well.
const PHASE_ENV: &str = "MACH_PHASE_METRICS";

/// Which phases the opt-in exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PhaseExport {
    Leaf,
    Detail,
}

impl PhaseExport {
    /// `None` (export nothing) for an unset, empty or unrecognized value.
    fn parse(value: Option<&str>) -> Option<Self> {
        match value?.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "leaf" => Some(Self::Leaf),
            "detail" => Some(Self::Detail),
            _ => None,
        }
    }

    fn from_env() -> Option<Self> {
        Self::parse(std::env::var(PHASE_ENV).ok().as_deref())
    }
}

/// Host phase timers exported as observable counters. The hot path is untouched:
/// [`phase::record`] already keeps lock-free totals and buckets, and each scrape
/// reads them. Series are cumulative since process start; chart them with a
/// rate.
///
/// Each instrument takes its own [`phase::snapshot`], so one scrape can see
/// `time` and `calls` a few records apart. The 0.32 SDK has no multi-instrument
/// callback to share one snapshot, and the skew is far below a scrape interval.
struct PhaseMetrics {
    _time: ObservableCounter<f64>,
    _calls: ObservableCounter<u64>,
    _slow_calls: ObservableCounter<u64>,
}

/// The `kind` attribute value, or `None` for a phase that is not exported:
/// scopes are never timed, and details only under [`PhaseExport::Detail`].
fn phase_kind_label(kind: Kind, export: PhaseExport) -> Option<&'static str> {
    match kind {
        Kind::Leaf => Some("leaf"),
        Kind::Detail if export == PhaseExport::Detail => Some("detail"),
        Kind::Detail | Kind::Scope => None,
    }
}

impl PhaseMetrics {
    fn new(meter: &Meter, export: PhaseExport) -> Self {
        Self {
            _time: meter
                .f64_observable_counter("max.phase.time")
                .with_unit("ms")
                .with_description(
                    "Host time spent in each engine phase, cumulative \
                     milliseconds, tagged by phase id and kind. Sum leaf \
                     phases only: detail phases (opt-in) nest inside a leaf.",
                )
                .with_callback(move |observer| {
                    for agg in phase::snapshot() {
                        let Some(kind) = phase_kind_label(agg.phase.kind(), export) else {
                            continue;
                        };
                        #[allow(clippy::cast_precision_loss)]
                        observer.observe(
                            agg.total_ns as f64 / 1e6,
                            &[
                                KeyValue::new("phase", agg.phase.id()),
                                KeyValue::new("kind", kind),
                            ],
                        );
                    }
                })
                .build(),
            _calls: meter
                .u64_observable_counter("max.phase.calls")
                .with_description(
                    "Completed occurrences of each engine phase, cumulative, \
                     tagged by phase id and kind.",
                )
                .with_callback(move |observer| {
                    for agg in phase::snapshot() {
                        let Some(kind) = phase_kind_label(agg.phase.kind(), export) else {
                            continue;
                        };
                        // A first occurrence still in flight has time but no
                        // call yet; skip it so the series starts at a real one.
                        if agg.count == 0 {
                            continue;
                        }
                        observer.observe(
                            agg.count,
                            &[
                                KeyValue::new("phase", agg.phase.id()),
                                KeyValue::new("kind", kind),
                            ],
                        );
                    }
                })
                .build(),
            _slow_calls: meter
                .u64_observable_counter("max.phase.slow_calls")
                .with_description(
                    "Occurrences of each engine phase that took at least \
                     over_ms milliseconds (log2 buckets, so the thresholds \
                     are 16.4 and 65.5), cumulative. Makes the tail visible \
                     where the mean hides it.",
                )
                .with_callback(move |observer| {
                    for agg in phase::snapshot() {
                        if phase_kind_label(agg.phase.kind(), export).is_none() || agg.count == 0 {
                            continue;
                        }
                        for (bucket, over_ms) in SLOW_CALL_BUCKETS {
                            observer.observe(
                                agg.calls_in_buckets_from(bucket),
                                &[
                                    KeyValue::new("phase", agg.phase.id()),
                                    KeyValue::new("over_ms", over_ms),
                                ],
                            );
                        }
                    }
                })
                .build(),
        }
    }
}

instruments! {
    /// Prefill/decode disaggregation instruments. An export engine reports its
    /// leases, an import engine its imports; an engine with no role reports none.
    struct DisaggMetrics {
        export_leases: u64_gauge("max.disagg.export_leases")
            "KV exports holding pages for a reader right now.",
        pipeline_held_seats: u64_gauge("max.pipeline.held_seats")
            "Pipeline seats whose request finished computing but whose \
             stages still hold its pages for a KV reader or a dKV store.",
        pipeline_minting_exports: u64_gauge("max.pipeline.minting_exports")
            "Exports the stages are still minting: dispatched, no joined \
             handle yet. Held exports (`held_seats`) start once it exists.",
        pipeline_held_oldest_age_ms: f64_gauge("max.pipeline.held_oldest_age", unit: "ms")
            "Age of the oldest published export some stage still holds, \
             0 when none. Counted from the joined handle's publication; \
             rises while a stage stalls, with no settlement samples.",
        pipeline_held_stage_requests: u64_gauge("max.pipeline.held_stage_requests")
            "Published exports a pipeline stage still holds, label `stage`. \
             Read from the coordinator's release polls, so every stage \
             reports without exporting metrics itself.",
        pipeline_held_tokens: u64_gauge("max.pipeline.held_tokens")
            "Prompt tokens of the published exports some stage still holds. \
             A logical count: shared prefix pages are not deduplicated and \
             it is not the pinned KV bytes.",
        pipeline_export_hold_ms: f64_histogram("max.pipeline.export_hold",
            unit: "ms", bounds: latency_ms_boundaries())
            "From an export's publication to the last stage releasing it, \
             label `outcome`: `published` (handed to the router) or \
             `abandoned` (the request was cancelled first). A lease that \
             expires at a stage shows as a long `published` hold.",
        pipeline_prefill_ttft_ms: f64_histogram("max.pipeline.prefill_ttft",
            unit: "ms", bounds: latency_ms_boundaries())
            "Engine receipt to the coordinator observing complete prompt KV \
             across all pipeline stages, before export-handle creation. \
             Recorded once per ready KV-export request; trackerless callers \
             start at submission. No token is generated.",
        pipeline_prefill_execution_ms: f64_histogram("max.pipeline.prefill_execution",
            unit: "ms", bounds: latency_ms_boundaries())
            "First successful pipeline dispatch to complete prompt KV, \
             including communication and gaps between chunks. Recorded \
             once per ready KV-export request with a dispatch timestamp, \
             before export-handle creation.",
        pipeline_active_seats: u64_gauge("max.pipeline.active_seats")
            "Pipeline requests counted against the active-seat cap: \
             loading their prefix, computing, or minting their export. \
             Published exports a decoder has yet to read are not counted.",
        pipeline_active_seat_cap: u64_gauge("max.pipeline.active_seat_cap")
            "The pipeline's active-seat cap (`--pp-active-seats`, or the \
             compiled seat count when unset).",
        pipeline_queued_requests: u64_gauge("max.pipeline.queued_requests")
            "Pipeline requests accepted and not yet seated: in the \
             submission channel, awaiting the stages' dKV lookup, or \
             waiting for a seat. They hold no KV pages.",
        pipeline_queued_tokens: u64_gauge("max.pipeline.queued_tokens", unit: "tokens")
            "Prompt tokens of the queued pipeline requests.",
        pipeline_queued_uncached_tokens: u64_gauge("max.pipeline.queued_uncached_tokens",
            unit: "tokens")
            "Prompt tokens of the queued pipeline requests past their \
             arrival-time prefix hit (device pages, plus dKV pages once \
             the stages answered the lookup; an expected count while \
             it is in flight): the work they would add.",
        pipeline_queued_oldest_age_ms: f64_gauge("max.pipeline.queued_oldest_age", unit: "ms")
            "Age of the oldest queued pipeline request, from submission; \
             0 when none is queued.",
        pipeline_undispatched_seats: u64_gauge("max.pipeline.undispatched_seats")
            "Active pipeline requests with no ticket dispatched yet, \
             loading their prefix included.",
        pipeline_drain_rate: f64_gauge("max.pipeline.drain_rate", unit: "tokens/s")
            "Prompt tokens the pipeline computes per second it has a \
             ticket in flight, a 10 s moving average over the chunks it \
             commits; cached and loaded tokens are not counted. Idle \
             time neither counts nor lowers it; 0 until the first chunk \
             commits.",
        pipeline_saturated_drain_rate: f64_gauge("max.pipeline.saturated_drain_rate",
            unit: "tokens/s")
            "Work the pipeline computes per second its ticket window is \
             full (uncached prompt tokens plus each request's \
             overhead): its capacity, which load-delay predictions \
             price at. Held between saturations, decaying slowly \
             toward the busy-second rate; 0 until the window first \
             fills.",
        pipeline_tickets_in_flight: u64_gauge("max.pipeline.tickets_in_flight")
            "Work tickets in flight across the pipeline, at most \
             `--window`; a full window is what the saturated drain \
             rate measures.",
        pipeline_decoder_share_lookups: u64_counter("max.pipeline.decoder_share_lookups",
            unit: "lookups")
            "Leaf lookups a pipeline stage asked of a decoder's dKV \
             share (--dkv-decoder-share), tagged by whether the share \
             answered (outcome=answered|unanswered). A share that \
             never attaches, such as one whose hash went stale when \
             the decoder was rebuilt, counts only unanswered.",
        pipeline_queued_evicted_pages: u64_counter("max.pipeline.queued_evicted_pages",
            unit: "pages")
            "Prefix pages that were device hits when a pipeline request \
             arrived, so its dKV lookup skipped them, and fell outside \
             its hit by seating because one of them was evicted \
             meanwhile: it recomputes them. Counted at seating, in \
             prefix-chain pages; dKV pages past them, recomputed too, \
             are not counted.",
        pipeline_queued_evicted_requests: u64_counter("max.pipeline.queued_evicted_requests")
            "Seated pipeline requests that lost a prefix page to \
             eviction while they waited.",
        pipeline_admission_refusals: u64_counter("max.pipeline.admission_refusals")
            "Pipeline requests refused for capacity, label `reason`: \
             `queue_full` and `over_budget` (at submission), \
             `over_budget_after_lookup` (once the arrival-time lookup \
             priced it, before any compute), `queue_overflow` \
             (accepted, then refused when the waiting list overflowed), \
             `never_fits` (more pages than the pool holds).",
        pipeline_predicted_load_delay_ms: f64_histogram("max.pipeline.predicted_load_delay",
            unit: "ms", bounds: latency_ms_boundaries())
            "A pipeline request's predicted load delay as it reaches \
             the waiting list: the work ahead over the drain rate plus \
             its share of the ticket window, label `outcome`: `queued` \
             (it joined the list) or `refused` (over the budget, it \
             ended there). Recorded once the drain rate has an \
             estimate, with or without a budget; requests refused at \
             submission are not recorded.",
        pipeline_load_delay_ms: f64_histogram("max.pipeline.load_delay",
            unit: "ms", bounds: latency_ms_boundaries())
            "A pipeline request's realized load delay: its arrival at \
             the engine to its first dispatch. Recorded once per \
             dispatched request; the measured counterpart of the \
             `queued` predictions.",
        pipeline_lookup_uncached_tokens: u64_counter("max.pipeline.lookup_uncached_tokens",
            unit: "tokens")
            "Uncached prompt tokens of pipeline requests whose dKV \
             lookup answered, label `price`: `device` (past the \
             device-resident prefix alone, as found on arrival) or \
             `joint` (repriced with the stages' dKV presence). Both \
             counted when the answer arrives; `joint` over `device` \
             is the fraction of the device-only tokens left after it.",
        pipeline_prefix_load_wait_ms: f64_histogram("max.pipeline.prefix_load_wait",
            unit: "ms", bounds: latency_ms_boundaries())
            "From a seated pipeline request posting its prefix load \
             to the stages' dKV tiers to the load settling, landed or \
             rolled back. Recorded once per request that loaded; a \
             request with nothing to load records none.",
        pipeline_tier_lookup_pages: u64_counter("max.pipeline.tier_lookup_pages", unit: "pages")
            "Leaf pages of PP dKV lookups, by price: asked, held by \
             every stage (joint, what the pool admits with) and held \
             by the stage holding the most (best_stage). best_stage \
             less joint is what needing every stage cost; asked less \
             best_stage is what no stage held.",
        pipeline_tier_lookup_stage_pages: u64_counter("max.pipeline.tier_lookup_stage_pages",
            unit: "pages")
            "Leaf pages of PP dKV lookups per stage: those the stage \
             held (answer=held), and those of lookups it did not \
             answer in time (answer=unanswered), which count as \
             held by no stage.",
        pipeline_tier_load_pages: u64_counter("max.pipeline.tier_load_pages", unit: "pages")
            "Leaf pages of the PP dKV loads the coordinator posted to \
             every stage.",
        pipeline_tier_load_stage_pages: u64_counter("max.pipeline.tier_load_stage_pages",
            unit: "pages")
            "Leaf pages of PP dKV loads per stage, as the stage \
             reported them: landed, or short (pages of a failed load \
             it did not land). tier_load_pages less a stage's landed \
             and short is what that stage has not reported: loads \
             still in flight, and loads it never reports (its load \
             call failed, or it stalled past the pool's cordon \
             deadline). A stage's landed is its own run; per leaf, \
             the shortest run across stages decides how far the load \
             lands.",
        pipeline_tier_saves_paused: u64_gauge("max.pipeline.tier_saves_paused")
            "1 while a PP coordinator has paused staging dKV saves \
             after a stage faulted a tier call, 0 while saves run. \
             Lookups and loads continue while paused.",
        pipeline_tier_lookup_round_ms: f64_histogram("max.pipeline.tier_lookup_round",
            unit: "ms", bounds: latency_ms_boundaries())
            "A PP dKV lookup round: from the coordinator sending a \
             request's lookup to every stage to the last stage's \
             answer, or the lookup timeout.",
        pipeline_tier_load_round_ms: f64_histogram("max.pipeline.tier_load_round",
            unit: "ms", bounds: latency_ms_boundaries())
            "A PP dKV load round: from the coordinator posting a load \
             to every stage to the last stage accepting it.",
        pipeline_tier_load_settle_ms: f64_histogram("max.pipeline.tier_load_settle",
            unit: "ms", bounds: latency_ms_boundaries())
            "A PP dKV load from its post to the poll round that \
             reports it terminal on every stage. A load no stage \
             reports is not recorded.",
        export_outcomes: u64_counter("max.disagg.export_lease_outcome")
            "Settled KV export leases, tagged by how: every device's read \
             (released_read), a reader that gave up (released_drop), the \
             router (released_rpc), or the deadline (expired).",
        import_outcomes: u64_counter("max.disagg.import_outcome")
            "Finished KV imports, tagged by outcome: landed, or the failure \
             that sent the request to a local prefill.",
        import_bytes: u64_counter("max.disagg.import_bytes", unit: "By")
            "KV bytes landed by imports, summed over devices.",
        import_tokens: u64_counter("max.disagg.import_tokens", unit: "tokens")
            "Prompt tokens transferred on landed imports.",
        import_reused_tokens: u64_counter("max.disagg.import_reused_tokens", unit: "tokens")
            "Prompt tokens reused from decoder-resident KV on landed imports.",
        import_reuse_decisions: u64_counter("max.disagg.import_reuse_decision")
            "Started imports by prefix-reuse decision.",
        import_refusals: u64_counter("max.disagg.import_refusals")
            "Import start attempts a replica refused, by the check that \
             refused. Attempts the scheduler never made are labelled \
             replica \"none\".",
        import_expiries: u64_counter("max.disagg.import_expiries")
            "Imports that waited out the admission wait, by the last thing \
             that held them.",
        import_read_ms: f64_histogram("max.disagg.import_read_duration",
            unit: "ms", bounds: latency_ms_boundaries())
            "From posting an import's reads to their landing.",
        import_queue_wait_ms: f64_histogram("max.disagg.import_queue_wait",
            unit: "ms", bounds: latency_ms_boundaries())
            "From an import's arrival to posting its reads: validation, pages \
             and a decode seat.",
        import_land_ms: f64_histogram("max.disagg.import_land_duration",
            unit: "ms", bounds: latency_ms_boundaries())
            "From an import starting (pages claimed, reads queued) to its \
             reads landing: the queue wait behind other posts, the posts \
             and the wire.",
        post_queue_wait_ms: f64_histogram("max.disagg.post_queue_wait",
            unit: "ms", bounds: latency_ms_boundaries())
            "From queueing one device's KV read to its worker starting to \
             post it: the wait behind earlier posts on that device.",
        post_ms: f64_histogram("max.disagg.post_duration",
            unit: "ms", bounds: latency_ms_boundaries())
            "A device worker's time to cut and post one KV read, off the \
             engine loop.",
        post_descs: f64_histogram("max.disagg.post_descriptors", bounds: log2_boundaries(6, 22))
            "Descriptors in one posted device read, after region cuts.",
        post_queue_depth: u64_gauge("max.disagg.post_queue_depth")
            "KV reads queued for a device's post worker, per device.",
        peer_attach_ms: f64_histogram("max.disagg.peer_attach_duration",
            unit: "ms", bounds: latency_ms_boundaries())
            "Attaching an exporter on the engine loop, tagged warm when an \
             idle attachment was revived and cold when its agents reloaded.",
        handle_bytes: f64_histogram("max.disagg.handle_bytes",
            unit: "By", bounds: log2_boundaries(6, 20))
            "Size of each minted KV handle.",
        reservation_outcomes: u64_counter("max.disagg.reservation_outcome")
            "Decoder answers to import reservations, tagged by outcome: \
             granted, or the refusal reason the RESOURCE_EXHAUSTED \
             message names (no_seat, no_kv_budget, no_kv_pages, \
             replica_closed, queue_full, proof_cap, duplicate), or \
             invalid for an ask the engine cannot serve.",
        reservation_fast_refusals: u64_counter("max.disagg.reservation_fast_refusal")
            "Import reservations a decoder refused no_seat on the RPC \
             thread from its published seat count, without queueing the \
             ask to the scheduler. Each is also counted under \
             max.disagg.reservation_outcome.",
        served_whole_admitted: u64_counter("max.disagg.served_whole_admitted")
            "Whole requests (plain generates, not imports) entering an \
             import-role engine's scheduler. An import that falls back \
             to a local prefill is not counted.",
        whole_prefill_shed: u64_counter("max.disagg.whole_prefill_shed")
            "Whole prefills an import-role engine ended with \
             RESOURCE_EXHAUSTED because they would pass \
             --disagg-whole-prefill-budget-tokens, tagged by source: \
             served_whole or import_fallback.",
        live_reservations: u64_gauge("max.disagg.live_reservations")
            "Import reservations granted and not yet consumed, released \
             or expired, per data-parallel replica.",
        reservation_terminals: u64_counter("max.disagg.reservation_terminal")
            "Issued decoder grants by how they ended: consumed by an \
             import, released (explicit release or unused-grant \
             retirement), or expired at their lease deadline. One per \
             grant; a late consume of an expired grant adds none.",
        reservation_lifetime_ms: f64_histogram("max.disagg.reservation_lifetime",
            unit: "ms", bounds: latency_ms_boundaries())
            "From a grant's issue to its end, by outcome. `consumed` ends \
             at the import's admission, before its KV read starts, not at \
             KV landing. `expired` ends at the lease deadline.",
        unconsumed_grants: u64_gauge("max.disagg.unconsumed_grants")
            "Grants issued and not yet consumed, released or expired, for \
             the whole engine. Unlike `live_reservations` it carries no \
             replica: a grant has none until its import starts.",
        oldest_grant_age_ms: f64_gauge("max.disagg.oldest_grant_age", unit: "ms")
            "Age of the oldest unconsumed grant, 0 when there is none. \
             Rises while grants stall, when no lifetime samples arrive.",
        pending_imports: u64_gauge("max.disagg.pending_imports")
            "Imports the decoder holds before generation, one phase each: \
             `grant` (granted, not consumed), `queued` (consumed, waiting \
             to plan or for pages and a seat), `reading` (KV transfer in \
             flight), `landed` (KV landed, waiting to activate).",
        pending_import_tokens: u64_gauge("max.disagg.pending_import_tokens")
            "Prompt tokens the pending imports of a phase deliver (all but \
             the last of each prompt). Logical demand, not allocated or \
             pinned KV bytes, and it excludes output pricing.",
        pending_import_oldest_age_ms: f64_gauge("max.disagg.pending_import_oldest_age", unit: "ms")
            "Time the longest-waiting import of a phase has spent in it, \
             0 when the phase is empty. A `queued` import that was consumed \
             but not yet planned has no stamp and does not age.",
        reserved_import_seats: u64_gauge("max.disagg.reserved_import_seats")
            "Decode seats held by imports: granted, consumed and waiting, \
             reading or landed. The scheduler's own admission count, so \
             it is the seats admission will not give a local request.",
        output_reserve_mode: u64_gauge("max.disagg.output_reserve_mode")
            "How decoder grants hold an import's output right now: 0 = \
             full, the whole max_new_tokens; 1 = incremental, one \
             decode step and a flat output budget. Tagged with the mode \
             the engine started in (startup_mode), so a runtime \
             downgrade shows as a value below it.",
    }
}

static METRICS: OnceLock<Metrics> = OnceLock::new();

fn metrics() -> &'static Metrics {
    METRICS.get_or_init(Metrics::new)
}

/// Common attribute set stamped on per-request instruments so fleet
/// dashboards can slice by model. One model per engine process, so this is
/// set once at startup ([`set_model`]) and read on every emission. Empty
/// (no `model` dimension) until set — never panics if a caller forgot.
static MODEL_ATTRS: OnceLock<Vec<KeyValue>> = OnceLock::new();

/// Record the served model id (e.g. the `--model-id` registry name), attached
/// as the `model` attribute on per-request metrics. First-write-wins; call
/// once at startup before serving.
pub fn set_model(model: impl Into<String>) {
    let _ = MODEL_ATTRS.set(vec![KeyValue::new("model", model.into())]);
}

/// The per-request metric attribute set (`[model=...]`, or empty if unset).
fn model_attrs() -> &'static [KeyValue] {
    MODEL_ATTRS.get().map_or(&[], Vec::as_slice)
}

/// [`model_attrs`] plus one more dimension. Materialised per call rather than
/// cached per label value: the media instruments fire once per request or
/// once per media item, never per token, so a two-element `Vec` is noise next
/// to the decode it sits beside.
fn model_attrs_with(extra: KeyValue) -> Vec<KeyValue> {
    let mut attrs = model_attrs().to_vec();
    attrs.push(extra);
    attrs
}

/// Power-of-two boundaries spanning `2^lo ..= 2^hi`.
///
/// The SDK defaults top out at 10k. Anything that can exceed that piles into
/// `+Inf`, and every quantile derived from it collapses to the top finite
/// bound — a 30 s p50 reads as 10 s, with nothing in the exposition saying so.
/// A shared log2 ladder also keeps related instruments directly comparable.
fn log2_boundaries(lo: i32, hi: i32) -> Vec<f64> {
    (lo..=hi).map(|i| 2f64.powi(i)).collect()
}

/// Latency SLO metrics: eighth-octave (~9%) steps over the same 0.5 ms ..
/// ~17 min span, so a p50 moves when a few ms move. Power-of-two buckets put
/// every TPOT from 16 to 32 ms in one bucket.
fn latency_ms_boundaries() -> Vec<f64> {
    (-8..=160).map(|i| 2f64.powf(f64::from(i) / 8.0)).collect()
}

/// Per-request token counts: 1 .. 1048576, the longest context a deployment
/// compiles (1M on M3.1). The old 262144 top let longer prompts pile into the
/// last bucket, so an ISL max or p99 read 263k while gateway usage showed 1M.
fn sequence_length_boundaries() -> Vec<f64> {
    log2_boundaries(0, 20)
}

/// Resident context summed over a batch's rows: up to `--max-batch-size` rows
/// of `--max-length` each, so 128 rows of 1M tokens reach 2^27.
fn batch_context_token_boundaries() -> Vec<f64> {
    log2_boundaries(0, 27)
}

/// Durations: 0.5 ms .. ~17 min. Long-context multi-turn requests run to
/// minutes, far past the SDK's 10 s ceiling.
fn duration_ms_boundaries() -> Vec<f64> {
    log2_boundaries(-1, 20)
}

/// Per-second rates: 1 .. ~1M. Prefill throughput on one B200 is tens of
/// thousands of tokens/s.
fn rate_boundaries() -> Vec<f64> {
    log2_boundaries(0, 20)
}

/// Recompute waits: the duration ladder plus exact bounds at 30 s and 120 s,
/// the waits the KV safety guards and the recompute deadline are set at. The
/// log2 ladder steps from 16.4 s to 32.8 s and from 65.5 s to 131 s, so a
/// share above either would otherwise be interpolated.
fn recompute_wait_ms_boundaries() -> Vec<f64> {
    let mut bounds = duration_ms_boundaries();
    bounds.extend([30_000.0, 120_000.0]);
    bounds.sort_by(f64::total_cmp);
    bounds
}

/// Small linear token counts: 0 .. 16, generous headroom for 0..K (the draft
/// width, an unconstrained CLI flag with no enforced cap -- revisit if K>16).
/// At today's K=2 default, the SDK default's second bucket, (0, 5], collapses
/// nearly all nonzero values.
fn small_token_count_boundaries() -> Vec<f64> {
    (0..=16).map(f64::from).collect()
}

/// Media items on one request: exact through the default 16-item cap, then
/// coarse up past MiniMax-M3's 200-image cap, so an at-cap request and an
/// over-cap one land in different buckets.
fn media_items_per_request_boundaries() -> Vec<f64> {
    let mut bounds = small_token_count_boundaries();
    bounds.extend([32.0, 64.0, 128.0, 200.0, 256.0]);
    bounds
}

/// Discrete counts: exact integers through common batch caps, then a bounded
/// 10% ladder for large batches, queued requests, and prefix-defer steps.
fn discrete_count_boundaries() -> Vec<f64> {
    let mut bounds: Vec<_> = (0..=128).map(f64::from).collect();
    let mut bound = 128.0_f64;
    while bound < 16_384.0 {
        bound = (bound * 1.1).min(16_384.0);
        bounds.push(bound);
    }
    bounds
}

/// Percentages: 0 .. 100 in steps of 10. Unlike
/// `small_token_count_boundaries`, the SDK default doesn't collapse this
/// range -- it just resolves it unevenly (0,5,10,25,50,75,100).
fn percent_boundaries() -> Vec<f64> {
    (0..=100).step_by(10).map(f64::from).collect()
}

instruments! {
    /// Per-request lifecycle instruments. Emitted once per terminal request via
    /// [`record_request_metrics`].
    struct RequestMetrics {
        requests: u64_counter("max.request.count")
            "Total terminal inference requests (completed, failed, or disconnected).",
        rejections: u64_counter("max.request.rejected_count")
            "Requests rejected at ingress before engine admission, tagged by reason.",
        finishes: u64_counter("max.request.finish_count")
            "Terminal requests tagged by finish reason.",
        modality_finishes: u64_counter("max.request.modality_finish_count")
            "Terminal requests tagged by input modality (text, image, video, or mixed).",
        client_disconnect_cancellations: u64_counter("max.request.client_disconnect_cancellations")
            "Requests cancelled on client disconnect, split by phase: before_response \
             before the first successful token or image-progress send, during_response \
             thereafter. Both phases are exported at zero from startup.",
        oversized_cache_hints: u64_counter("max.request.oversized_cache_hints")
            "Requests whose dKV cache hint exceeded the accepted size \
             and was dropped. The request is still served without the \
             hint, so this surfaces as reduced prefix reuse rather \
             than as an error.",
        input_tokens: u64_counter("max.request.input_tokens")
            "Total input (prompt) tokens across requests.",
        output_tokens: u64_counter("max.request.output_tokens")
            "Total generated (output) tokens across requests, tagged by finish reason.",
        input_sequence_length: u64_histogram("max.request.input_sequence_length",
            unit: "tokens", bounds: sequence_length_boundaries())
            "Per-request input (prompt) length in tokens (ISL distribution).",
        output_sequence_length: u64_histogram("max.request.output_sequence_length",
            unit: "tokens", bounds: sequence_length_boundaries())
            "Per-request generated-output length in tokens (OSL distribution), \
             tagged by finish reason; \
             zero-output requests (cancelled or failed before the first token) \
             are included.",
        requested_output_tokens: u64_histogram("max.request.requested_output_tokens",
            unit: "tokens", bounds: sequence_length_boundaries())
            "Client's explicit output-token budget before remaining-context clamping, \
             or the effective budget when the client sets no cap.",
        effective_output_tokens: u64_histogram("max.request.effective_output_tokens",
            unit: "tokens", bounds: sequence_length_boundaries())
            "Effective per-request output-token budget after remaining-context clamping.",
        clamped_output_tokens: u64_histogram("max.request.clamped_output_tokens",
            unit: "tokens", bounds: sequence_length_boundaries())
            "Explicitly requested output tokens removed by remaining-context clamping; \
             zero when the client sets no cap.",
        output_clamps: u64_counter("max.request.max_new_tokens_clamped_count")
            "Accepted requests whose explicit client output-token cap was clamped \
             to the remaining context.",
        ttft_ms: f64_histogram("max.request.ttft", unit: "ms", bounds: latency_ms_boundaries())
            "Time to first token, in milliseconds. Tagged by input \
             modality (text / image / video / mixed), which gives a \
             deployment its own text-only control for the media share.",
        prefill_wait_ms: f64_histogram("max.request.prefill_wait",
            unit: "ms", bounds: latency_ms_boundaries())
            "Request received to prefill start, in milliseconds: \
             everything before the forward pass. That is metadata \
             parse, validation, the WHOLE media decode and \
             preprocess (which runs before scheduler admission), and \
             then the scheduler queue -- not queue time alone. Size \
             the media share by ADDING \
             'max.media.request_preprocess_time' and \
             'max.media.queue_wait' at the same modality: a job \
             waits and then runs, so their means total that \
             modality's media contribution. The populations differ at \
             the margin (an abandoned job is in the queue timer only, \
             the spawn_blocking fallback the reverse). The anchor is \
             the request's arrival rather than admission because that \
             is what makes prefill_wait + prefill == ttft.",
        prefill_ms: f64_histogram("max.request.prefill",
            unit: "ms", bounds: latency_ms_boundaries())
            "Prefill start to first token (the prefill-execution portion \
             of TTFT: build + forward + first-token sample), in \
             milliseconds.",
        duration_ms: f64_histogram("max.request.duration",
            unit: "ms", bounds: duration_ms_boundaries())
            "Total request time, in milliseconds.",
        tpot_ms: f64_histogram("max.request.tpot", unit: "ms", bounds: latency_ms_boundaries())
            "Request-level time per output token, excluding the first: \
             (finish - first_token) / (output_tokens - 1), in ms. \
             Matches vLLM/SGLang/MAX; skipped for outputs under two tokens.",
        itl_ms: f64_histogram("max.itl", unit: "ms", bounds: latency_ms_boundaries())
            "Gap between consecutive streamed output commits, in milliseconds.",
        stream_terminations: u64_counter("max.stream.termination_count")
            "Requests terminated for a non-normal stream reason, tagged \
             by reason: backpressure = ring filled (consumer too slow); \
             closed = consumer gone at push; cancelled = client \
             disconnect or output-cap cancellation (may precede any \
             delivery); grammar_enforcement_failed = the grammar \
             could not be enforced for a row; kv_admission_exhausted \
             = the extend bound failed a row that kept losing its KV; \
             kv_recompute_deadline = a preempted row waited past its \
             recompute deadline.",
        cancelled_before_first_token: u64_counter("max.request.cancelled_before_first_token")
            "Client cancels of requests that had delivered no token, \
             tagged by origin: import = the request's KV arrives by a \
             disaggregated import; local = computed here. A per-pod \
             proxy for client timeouts before the first token; divide \
             by max.request.count.",
    }
}

labels! {
    /// Stable reason labels for ingress rejections before engine admission.
    pub enum RequestRejectionReason {
        EmptyInput = "empty_input",
        NegativeMaxNewTokens = "negative_max_new_tokens",
        TokenOutOfVocab = "token_out_of_vocab",
        InputTooLong = "input_too_long",
        GrammarUnavailable = "grammar_unavailable",
        MultimodalUnavailable = "multimodal_unavailable",
        InvalidMedia = "invalid_media",
        MediaOverloaded = "media_overloaded",
        /// A media preprocess job never answered — the pool worker was lost, in
        /// practice a decoder panic caught by the pool's unwind guard. An engine
        /// defect, and the one media failure with no other series of its own.
        MediaWorkerLost = "media_worker_lost",
        /// An encoder-only engine could not pull an image's rows and refused the
        /// request rather than encode it; the router re-ensures and retries.
        MediaUnpulled = "media_unpulled",
        /// The server failed to preprocess media it accepted: a preprocessing
        /// graph that did not load or run, or returned what the encoder does
        /// not take. An engine defect, not a fact about the media.
        MediaPreprocessFailed = "media_preprocess_failed",
        /// An image or audio-video request outside the served bundle's geometry,
        /// step or duration bounds, or with non-finite guidance. Prompt length,
        /// empty prompts and invalid tokens have their own rejection reasons.
        InvalidDiffusionBounds = "invalid_diffusion_bounds",
        /// An image request on a text replica (no diffusion bundle loaded).
        ImageGenerationUnavailable = "image_generation_unavailable",
        /// An audio-video request on a replica without full-video support: text,
        /// schema v1 image, or schema v2 with a placeholder video decoder.
        AudioVideoGenerationUnavailable = "audio_video_generation_unavailable",
        /// An audio-video request carrying keyframe conditions on a replica that
        /// serves none: its bundle declares no vision and keyframe stages, or its
        /// manifest no `image_presentation` and `image_preprocess`.
        KeyframesUnsupported = "keyframes_unsupported",
        /// An audio-video request whose conditions break the served model's
        /// keyframe rules (kind, role, frame index set, data, params, media type).
        InvalidCondition = "invalid_condition",
        /// A text request on a diffusion replica (image or audio-video).
        TextGenerationUnavailable = "text_generation_unavailable",
        /// A KV export or import on a replica whose disaggregation role does not
        /// serve it, or one carrying media.
        DisaggregationUnavailable = "disaggregation_unavailable",
        /// A request refused because `--max-queue-size` requests were already
        /// waiting for admission.
        QueueFull = "queue_full",
        /// A KV import with an empty or oversized handle.
        InvalidKvHandle = "invalid_kv_handle",
    }
}

labels! {
    /// Whether the service successfully sent a token or image-progress response
    /// before it cancelled a disconnected request.
    pub enum ClientDisconnectPhase {
        BeforeResponse = "before_response",
        DuringResponse = "during_response",
    }
}

labels! {
    /// Stable terminal labels for request outcomes.
    pub enum RequestFinishReason {
        Stop = "stop",
        Length = "length",
        Cancelled = "cancelled",
        Error = "error",
    }
}

labels! {
    /// Input-modality classification of a request, derived from its media items'
    /// declared modalities. A video item counts once regardless of how many
    /// frames ingest expands it to.
    pub enum RequestModality {
        /// No media items (text-only prompt).
        Text = "text",
        /// Image items only.
        Image = "image",
        /// Video items only.
        Video = "video",
        /// Both image and video items in one request.
        Mixed = "mixed",
    }
}

impl RequestModality {
    /// Classify from per-modality media-item counts.
    #[must_use]
    pub fn from_counts(image_items: usize, video_items: usize) -> Self {
        match (image_items > 0, video_items > 0) {
            (false, false) => Self::Text,
            (true, false) => Self::Image,
            (false, true) => Self::Video,
            (true, true) => Self::Mixed,
        }
    }
}

labels! {
    /// Batch classification for the `batch_type` attribute on
    /// `max.scheduler.batch_pending_reqs`, owning the stable wire labels.
    ///
    /// This mirrors engine-core's `BatchType`, but is redefined here so
    /// engine-telemetry stays free of an engine-core dependency (engine-core
    /// already depends on engine-telemetry, so the reverse edge would be a cycle).
    /// Callers map their domain type onto this at the emission site.
    pub enum BatchKind {
        Prefill = "prefill",
        Decode = "decode",
        Mixed = "mixed",
    }
}

labels! {
    /// Why a request was terminated for a non-normal stream reason, for the
    /// `reason` attribute on `max.stream.termination_count`. `Backpressure` and
    /// `Closed` are delivery failures; `Cancelled` may precede any delivery
    /// (DISTINF-200).
    pub enum StreamTerminationReason {
        /// The consumer's bounded ring filled (it drained too slowly).
        Backpressure = "backpressure",
        /// The consumer closed the ring at push time (client gone).
        Closed = "closed",
        /// The request was cancelled (client disconnect or output-cap close).
        Cancelled = "cancelled",
        /// The sampler produced nothing streamable for a row.
        Numerical = "numerical",
        /// A grammar matcher rejected a token, or no mask could be produced for an
        /// enforcing row. The engine terminated rather than generate unconstrained.
        GrammarEnforcementFailed = "grammar_enforcement_failed",
        /// The extend bound failed a row that kept losing its KV. Passed by the
        /// failing site, never derived from the error: the same
        /// `KvAdmissionExhausted` error also ends a row at its recompute deadline.
        KvAdmissionExhausted = "kv_admission_exhausted",
        /// A preempted row waited past its recompute deadline.
        KvRecomputeDeadline = "kv_recompute_deadline",
    }
}

instruments! {
    /// Scheduler-loop instruments, sampled once per scheduler iteration. Unlike
    /// [`RequestMetrics`], these describe the *aggregate* state of the scheduler
    /// (queue depths, etc.) rather than any single request, and are recorded by the
    /// driver's scheduler loop.
    struct SchedulerMetrics {
        num_requests_queued: u64_gauge("max.scheduler.num_requests_queued")
            "Requests admitted to the scheduler but not yet activated into a \
             running batch: the prefill (CE) queue plus imports waiting on \
             their KV. Sampled once per scheduler iteration.",
        num_requests_running: i64_up_down_counter("max.scheduler.num_requests_running")
            "Count of requests currently being processed: activated into a \
             running batch (prefilling or decoding), excluding the queued \
             backlog. Sampled once per scheduler iteration.",
        batch_pending_reqs: u64_histogram("max.scheduler.batch_pending_reqs",
            unit: "reqs", bounds: discrete_count_boundaries())
            "Distribution of the queued backlog (requests admitted but not \
             yet running), sampled once per constructed batch and \
             tagged with the batch type (prefill / decode / mixed).",
        decode_stall_steps: u64_counter("max.scheduler.decode_stall_steps")
            "Prefill-only steps while decode rows were runnable. A step \
             counts once, under the first cause among its prefill rows \
             in the order recompute, import_fallback, served_whole, \
             other; paired = the prefill ran on two or more \
             data-parallel replicas. As a share of steps, divide by the \
             count of max.scheduler.batch_pending_reqs, which samples \
             once per constructed batch.",
        admission_held: u64_gauge("max.scheduler.admission_held")
            "Queued rows not admitted this tick, per data-parallel \
             replica and the first gate that held them: pending_import, \
             fresh_waiter, budget, replica_closed, extend_oom_blockers. \
             Set at every scheduling snapshot.",
    }
}

/// Last absolute running count reported, used to derive the delta handed to
/// the `num_requests_running` up/down counter. Only ever touched by the single
/// active scheduler loop.
static LAST_RUNNING: AtomicI64 = AtomicI64::new(0);

impl SchedulerMetrics {
    fn add_decode_stall_steps(&self, n: u64, cause: DecodeStallCause, paired: bool) {
        self.decode_stall_steps.add(
            n,
            &[
                KeyValue::new("cause", cause.label()),
                KeyValue::new("paired", if paired { "true" } else { "false" }),
            ],
        );
    }
}

instruments! {
    /// Per-batch instruments, recorded once per constructed / executed / advanced
    /// batch. Where [`SchedulerMetrics`] describes the *aggregate* scheduler state,
    /// these describe the *shape and cost of a single forward pass*: how many rows
    /// and tokens it carried, how long it took to build and run, and how many
    /// requests it retired.
    ///
    /// The three lifecycle phases are recorded from their natural single choke
    /// points: construction ([`record_batch_constructed`]) and termination
    /// ([`record_batch_terminated_reqs`]) from the scheduler, execution
    /// ([`record_batch_executed`], including the derived throughputs) from the driver's
    /// executor site where the forward-pass duration is measured.
    struct BatchMetrics {
        size: u64_histogram("max.batch.size", unit: "reqs", bounds: discrete_count_boundaries())
            "Rows (sequences) per constructed batch, tagged by batch \
             type (prefill / decode / mixed).",
        input_tokens: u64_histogram("max.batch.input_tokens",
            unit: "tokens", bounds: sequence_length_boundaries())
            "Active prompt/prefill tokens processed per batch (the \
             token-count view of the batch's forward work).",
        context_tokens: u64_histogram("max.batch.context_tokens",
            unit: "tokens", bounds: batch_context_token_boundaries())
            "Accumulated KV-cache context tokens already resident \
             across the batch's sequences.",
        execution_time: f64_histogram("max.batch.execution_time",
            unit: "ms", bounds: duration_ms_boundaries())
            "Host executor service time per batch, in milliseconds, tagged by \
             batch type (prefill / decode / mixed).",
        creation_time: f64_histogram("max.batch.creation_time",
            unit: "ms", bounds: duration_ms_boundaries())
            "Scheduler time to build a batch (construct_batch), in \
             milliseconds.",
        generation_throughput: f64_histogram("max.batch.generation_throughput",
            unit: "tokens/s", bounds: rate_boundaries())
            "Per-batch decode rate (decode tokens divided by that \
             batch's executor service time), in tokens/second. This is a \
             distribution of per-batch rates: its mean is NOT engine \
             throughput, because every batch weighs the same \
             regardless of size. For throughput divide \
             max.batch.executed_decode_tokens by \
             max.batch.executed_time.",
        prompt_throughput: f64_histogram("max.batch.prompt_throughput",
            unit: "tokens/s", bounds: rate_boundaries())
            "Per-batch prefill rate (prompt tokens divided by that \
             batch's executor service time), in tokens/second. This is a \
             distribution of per-batch rates: its mean is NOT engine \
             throughput, because a small chunked-prefill tail chunk \
             weighs the same as a full one. For throughput divide \
             max.batch.executed_prefill_tokens by \
             max.batch.executed_time.",
        executed_prefill_tokens: u64_counter("max.batch.executed_prefill_tokens", unit: "tokens")
            "Prompt/prefill tokens executed, cumulative, tagged by \
             batch type. Numerator for aggregate prefill throughput.",
        executed_decode_tokens: u64_counter("max.batch.executed_decode_tokens", unit: "tokens")
            "Decode tokens executed, cumulative, tagged by batch \
             type. Numerator for aggregate decode throughput.",
        executed_time: f64_counter("max.batch.executed_time", unit: "ms")
            "Host executor service time, cumulative milliseconds, tagged by \
             batch type. Denominator for aggregate throughput.",
        terminated_reqs: u64_histogram("max.batch.terminated_reqs",
            unit: "reqs", bounds: discrete_count_boundaries())
            "Requests finishing (EOS / length / grammar failure) in a \
             batch's advance step.",
    }
}

instruments! {
    /// Vision encoder instruments, recorded once per vision-carrying batch.
    struct VisionMetrics {
        items_total: u64_counter("max.vision.items", unit: "items")
            "Media embedding items referenced by vision-carrying batches \
             (cache hits plus cache misses). A video counts one item per \
             sampled frame (gemma4) or one per clip (qwen3_5).",
        items_encoded: u64_counter("max.vision.items_encoded", unit: "items")
            "Media embedding items run through the vision encoder \
             (embedding-cache misses), tagged modality (image / video). \
             A video counts one item per sampled frame (gemma4) or one \
             per clip (qwen3_5).",
        items_cached: u64_counter("max.vision.items_cached", unit: "items")
            "Media embedding items served from the vision embedding cache.",
        items_passthrough: u64_counter("max.vision.items_passthrough", unit: "items")
            "Media embedding items supplied as precomputed host rows \
             instead of using the in-engine vision encoder or cache.",
        tokens_encoded: u64_counter("max.vision.tokens_encoded", unit: "tokens")
            "Merged vision embedding rows produced by the vision encoder \
             for cache misses.",
        encoding_time: f64_histogram("max.vision.encoding_time",
            unit: "ms", bounds: duration_ms_boundaries())
            "Per-batch wall-clock time spent encoding vision cache misses.",
    }
}

/// Vision items encoded in one batch, split by the modality they came from,
/// so image figures can be read apart from sampled video frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodedItems {
    /// Still images.
    pub images: u64,
    /// Video items: sampled frames or whole clips, as the encoder runs them.
    pub video: u64,
}

labels! {
    /// Modality of one media item as it arrived on the wire, for the `modality`
    /// attribute on the ingress media instruments. Only the two values a single
    /// item can carry; the request-level [`RequestModality`] additionally has
    /// `text` and `mixed`, neither of which describes an item.
    pub enum MediaItemModality {
        /// A still image.
        Image = "image",
        /// A video clip, however many frames it expands to.
        Video = "video",
    }
}

labels! {
    /// The container a decoded image arrived in, for the `format` attribute on
    /// the per-format decode counters.
    ///
    /// Redefined here rather than taken from `multimodal` so engine-telemetry
    /// stays free of a domain dependency, the same way [`BatchKind`] mirrors
    /// engine-core's `BatchType`. Callers map their domain value onto this at the
    /// emission site, and the six values are `multimodal`'s allow-list: a format
    /// off it never reaches a decode.
    pub enum MediaImageFormat {
        /// JFIF/EXIF JPEG.
        Jpeg = "jpeg",
        /// PNG.
        Png = "png",
        /// GIF, first frame only.
        Gif = "gif",
        /// WebP, lossy or lossless.
        Webp = "webp",
        /// Windows BMP.
        Bmp = "bmp",
        /// Baseline TIFF.
        Tiff = "tiff",
    }
}

labels! {
    /// Why media ingestion rejected a request, for the `reason` attribute on
    /// `max.media.ingest_error_count`.
    ///
    /// Covers the failures engine-core raises while reading an item's own bytes —
    /// the population this counter is about, a payload the engine could not use.
    /// The run-accounting mismatches (prompt runs vs claimed runs, run modality,
    /// zero frame count) are deliberately not represented: those describe a
    /// prompt the router spliced wrongly rather than a fact about the media, and
    /// `max.request.rejected_count{reason="invalid_media"}` already counts them.
    /// `FrameCountMismatch` is the exception, because the count it disagrees
    /// with came out of the engine's own demuxer rather than off the wire.
    pub enum MediaIngestErrorReason {
        /// The wire `content_key` disagreed with the key recomputed from the
        /// item's bytes.
        ContentKeyMismatch = "content_key_mismatch",
        /// The router's declared soft-token count disagreed with the count
        /// computed from the decoded pixels.
        TokenCountMismatch = "token_count_mismatch",
        /// The prompt's placeholder run was a different length than the computed
        /// soft-token count.
        RunLengthMismatch = "run_length_mismatch",
        /// The preprocessor's merged grid did not factor its own soft-token count.
        GridMismatch = "grid_mismatch",
        /// A video item arrived for a model with no video preprocessor bound.
        VideoUnsupported = "video_unsupported",
        /// The engine's decoder produced a different number of temporal units
        /// (clip `grid_t`, or sampled frames) than the prompt's runs claim.
        FrameCountMismatch = "frame_count_mismatch",
        /// The header declared more pixels than the decompression-bomb guard
        /// admits, so nothing was decoded. Kept apart from `DecodeFailed` so a
        /// bomb stays distinguishable from a corrupt file.
        PixelBudgetExceeded = "pixel_budget_exceeded",
        /// The container or codec is not one the engine decodes.
        UnsupportedFormat = "unsupported_format",
        /// The codec rejected the bytes.
        DecodeFailed = "decode_failed",
        /// The geometry was rejected by the layout or resize stage, or the bound
        /// preprocessor config disagreed with the served profile.
        LayoutFailed = "layout_failed",
    }
}

labels! {
    /// Why the gRPC surface refused a request's media items before ingestion ever
    /// saw them, for the `reason` attribute on `max.media.ingress_reject_count`.
    ///
    /// A separate counter from [`MediaIngestErrorReason`] because these are
    /// `Status` errors raised while converting wire items, at a point where no
    /// `MediaIngestError` exists and no item has been read.
    pub enum MediaIngressRejectReason {
        /// More media items than the per-request cap admits.
        TooManyItems = "too_many_items",
        /// A `url` payload, which the engine does not fetch.
        UrlUnimplemented = "url_unimplemented",
        /// An unspecified or unrecognized modality.
        UnknownModality = "unknown_modality",
        /// An item carrying neither inline bytes nor a url.
        MissingPayload = "missing_payload",
    }
}

labels! {
    /// Outcome of one image item that named a disaggregated encoder. Only
    /// `used` and `local_hit` skip the local tower; every other outcome encodes
    /// the image locally.
    pub enum EncoderPullOutcome {
        /// Rows arrived and ingest used them in place of the local tower.
        Used = "used",
        /// The engine's own cache already held the key, so no pull ran.
        LocalHit = "local_hit",
        /// Rows arrived but ingest could not use them for this item.
        Unusable = "unusable",
        /// Another item of the same request pulls the same key.
        Deduped = "deduped",
        /// Not pullable here: a video, or an image whose declared count
        /// disagrees with its header.
        Skipped = "skipped",
        /// Every pull slot was busy.
        NoSlot = "no_slot",
        /// The encoder's breaker is open after repeated failures.
        BreakerOpen = "breaker_open",
        /// The request went away while its pulls were in flight.
        Cancelled = "cancelled",
        /// The encoder serves another model, tower or checkpoint.
        Incompatible = "incompatible",
        /// The encoder did not hold the key, or its encode failed.
        Refused = "refused",
        /// The rows arrived with a shape the item cannot use.
        BadShape = "bad_shape",
        /// The pull did not finish within the engine's deadline.
        Timeout = "timeout",
        /// An item that cannot encode locally waited out the engine's deadline
        /// for a pull slot.
        SlotTimeout = "slot_timeout",
        /// Connecting to or reading from the encoder failed, or the encoder
        /// speaks another protocol version.
        Io = "io",
        /// The item's media handle did not match the request or this engine, or
        /// its lease was about to end; the rows are pulled by endpoint.
        HandleRefused = "handle_refused",
        /// The media handle's encoder was not warm yet; the rows are pulled by
        /// endpoint while it warms.
        Warming = "warming",
        /// The rows were READ through the item's media handle, so its endpoint
        /// was not pulled. Counted beside the item's own outcome.
        HandleRead = "handle_read",
        /// The media handle was dropped unread because the engine's RDMA landing
        /// had no memory free; the rows are pulled by endpoint, usually over TCP.
        /// A steady rate means `--encoder-pull-rdma-landing-bytes` is too small.
        HandleLandingFull = "handle_landing_full",
        /// The media handle's READ failed, timed out or landed too late; the rows
        /// are pulled by endpoint.
        HandleUnread = "handle_unread",
    }
}

instruments! {
    /// Media ingress and preprocess-pool instruments.
    ///
    /// This window — wire items in, preprocessed embeddings out — runs before
    /// scheduler admission, so it is inside every request's TTFT and outside
    /// every scheduler gate. `max.request.prefill_wait` contains all of it (see
    /// that metric's description), and these instruments are what break it down.
    ///
    /// Two separately named per-item timers rather than one with a `modality`
    /// attribute: ingest reaches the image preprocessor only on the image arm, so
    /// a labelled timer would be permanently `image` and would silently exclude
    /// every video decode.
    struct MediaMetrics {
        items: u64_counter("max.media.items", unit: "items")
            "Media items that arrived on the wire and passed \
             wire-item conversion, tagged by the modality the wire \
             declared. Recorded before the preprocess call, so items \
             ingest then rejects and items on shed requests are \
             included. The denominator for the per-item media panels, \
             which therefore read 'per item that arrived' rather than \
             'per item that decoded'.",
        item_size: f64_histogram("max.media.item_size", unit: "By", bounds: log2_boundaries(10, 30))
            "Encoded bytes of one media item as it arrived, tagged by \
             wire modality. Pre-decode: the decoded pixel buffer is \
             larger by the codec's compression ratio.",
        items_per_request: u64_histogram("max.media.items_per_request",
            unit: "items", bounds: media_items_per_request_boundaries())
            "Media items carried by one request, recorded BEFORE the \
             per-request cap is checked so a request refused for \
             carrying too many is still in this distribution.",
        image_prepare_time: f64_histogram("max.media.image_prepare_time",
            unit: "ms", bounds: duration_ms_boundaries())
            "Per-image decode and preprocess on the media pool: codec \
             decode, resize, patchify and the family's layout work. \
             Includes an image that FAILED -- a truncated payload is \
             charged for the work it consumed before the codec gave \
             up. Untagged by format on purpose -- it is dominated by \
             the pixel count rather than the container, so a \
             per-format split would rank codecs by the sizes of the \
             images that use them. 'max.media.image_decode_ms' is \
             the per-format signal.",
        video_prepare_time: f64_histogram("max.media.video_prepare_time",
            unit: "ms", bounds: duration_ms_boundaries())
            "Per-video-item decode and preprocess on the media pool: \
             demux, frame decode and the family's per-frame or \
             per-clip layout work. Includes an item that FAILED -- a \
             demux that dies partway is the most expensive thing the \
             pool does. Named separately from the image timer rather \
             than sharing it under a 'modality' tag, because ingest \
             reaches the two through different arms.",
        request_preprocess_time: f64_histogram("max.media.request_preprocess_time",
            unit: "ms", bounds: duration_ms_boundaries())
            "One request's whole media preprocess job, measured on the \
             pool worker: every item, plus the prompt run scan and the \
             cross-checks. Excludes the wait for a worker, which is \
             'max.media.queue_wait'. Tagged with the request's input \
             'modality', matching 'max.request.prefill_wait': a job \
             waits and then runs, so mean(queue_wait) + \
             mean(request_preprocess_time) at one modality is that \
             modality's mean media contribution to prefill_wait.",
        queue_wait: f64_histogram("max.media.queue_wait",
            unit: "ms", bounds: duration_ms_boundaries())
            "Time a media preprocess job spent queued for a pool \
             worker, tagged with the request's input 'modality'. For \
             pool OCCUPANCY read the average against a worker count \
             of 'max.media.pool_threads': the maximum is one \
             pathological job, not a rate. For one request's LATENCY \
             it adds to 'max.media.request_preprocess_time'. Absent \
             on the spawn_blocking fallback, which has no pool to \
             queue on.",
        queue_abandoned: u64_counter("max.media.queue_abandoned")
            "Queued preprocess jobs skipped unrun because the client \
             had already dropped the response. Their queue wait is \
             still recorded -- it is the longest wait the pool sees.",
        pool_threads: u64_gauge("max.media.pool_threads")
            "Workers in the media preprocess pool, the denominator for \
             queue-wait saturation. Exported as 0 -- a value the \
             clamped sizing can never produce -- when the pool failed \
             to build and preprocessing fell back to the tokio \
             blocking pool, where the queue instruments do not exist.",
        ingest_error_count: u64_counter("max.media.ingest_error_count")
            "Requests rejected by media ingestion, tagged by reason. \
             'pixel_budget_exceeded' is a decompression bomb refused \
             on its header; 'decode_failed' is a corrupt or truncated \
             payload; 'frame_count_mismatch' is the engine's own \
             decoder disagreeing with the prompt's frame runs, which \
             a frame-sampler change can turn on fleet-wide; the other \
             '*_mismatch' reasons are router/engine drift rather than \
             a bad payload.",
        ingress_reject_count: u64_counter("max.media.ingress_reject_count")
            "Requests whose media the gRPC surface refused before \
             ingestion, tagged by reason. Separate from \
             'max.media.ingest_error_count' because these are \
             conversion failures on the wire items themselves.",
        image_decodes: u64_counter("max.media.image_decodes")
            "Images whose pixels the codec actually decoded, tagged \
             by 'format'. The denominator of the per-format decode \
             cost, whose numerator is 'max.media.image_decode_ms'.",
        image_decode_ms: f64_counter("max.media.image_decode_ms")
            "Cumulative milliseconds of image codec decode, tagged by \
             'format'. The window is the codec call and nothing else: \
             it excludes the RGBA white-composite and every later \
             pixel stage, which follow the pixel count rather than \
             the container -- including them would rank codecs by the \
             sizes of the images that happen to use them. Carries \
             milliseconds in its name rather than a declared unit: \
             with unit='ms' the exporter would publish \
             'max_media_image_decode_ms_milliseconds_total', which \
             Datadog spells '..._milliseconds.count' -- \
             indistinguishable from the '.count' it appends to \
             'max.media.image_decodes' beside it, while carrying \
             milliseconds instead of a count.",
        encoder_pulls: u64_counter("max.media.encoder_pulls")
            "Image items that named a disaggregated encoder, by \
             outcome. Anything other than 'used' or 'local_hit' \
             encoded on the engine's own vision tower, so a rising \
             'timeout', 'io' or 'breaker_open' share is encode work \
             returning to this GPU, and any 'incompatible' is a \
             misconfigured encoder.",
        encoder_pull_time: f64_histogram("max.media.encoder_pull_time",
            unit: "ms", bounds: duration_ms_boundaries())
            "Wall time of one embedding pull that returned usable \
             rows, including any wait for the encode itself to \
             finish, by transport ('tcp', 'rdma' for a READ into \
             host memory, or 'rdma_gpu' for one into GPU memory). \
             Runs before preprocessing, so it adds to \
             'max.request.prefill_wait'.",
        encoder_compat_info: u64_gauge("max.media.encoder_compat_info")
            "Always 1. Its 'digest' label is the vision compat digest \
             this engine requires of pulled rows, the same value an \
             encoder publishes as 'mach_encoder_compat_info', so \
             joining the two on 'digest' shows a mismatched encoder \
             before its pulls are counted 'incompatible'.",
        encoder_pulls_required: u64_gauge("max.media.encoder_pulls_required")
            "1 when this engine serves images only from rows the \
             encoder pool produced (--encoder-pull-mode required), \
             0 when it may encode an image itself.",
        vision_unavailable: u64_counter("max.vision.unavailable")
            "Images an encoder-only engine refused at prefill because \
             they still needed its vision tower. Ingest refuses an \
             unpulled image before it reaches the scheduler, so any \
             increment is a path that bypassed that check: a bug.",
        encoder_landing: u64_gauge("max.media.encoder_landing", unit: "By")
            "Landing memory encoder-pull READs land rows in, by \
             'memory' ('host' or 'gpu') and 'state': 'capacity', \
             'in_use' (READs in flight, warm-ups, GPU-landed rows \
             requests hold, the two states below, and leaked spans: \
             READs still pending past quarantine, which never return), \
             'quarantined' \
             (READs past their deadline the NIC may still write), \
             'kept_failed' (failed READs' spans, reserved for the life \
             of the process) and 'largest_free' (the longest free run: \
             the largest READ that can land now). Sampled every 100 ms \
             while a transport is attached.",
        encoder_landing_leaked: u64_counter("max.media.encoder_landing_leaked", unit: "By")
            "Landing bytes of READs that stayed pending past their \
             quarantine and have since ended, by 'memory'. Their spans \
             are never reused and no longer count as 'quarantined'.",
        encoder_landing_refused_size: f64_histogram("max.media.encoder_landing_refused_size",
            unit: "By", bounds: log2_boundaries(10, 32))
            "Bytes one encoder-pull READ asked for when no free run of \
             the landing was long enough, by the 'memory' it tried \
             first. Read against the 'largest_free' state of \
             'max.media.encoder_landing' to tell fragmentation from a \
             full landing.",
        encoder_landing_copy_out_time: f64_histogram("max.media.encoder_landing_copy_out_time",
            unit: "ms", bounds: duration_ms_boundaries())
            "Copying one completed READ's rows out of the host landing \
             into memory the request owns, which frees the span. Part \
             of 'max.media.encoder_pull_time' for transport 'rdma'.",
    }
}

instruments! {
    /// KV-cache instruments: paged-cache occupancy plus prefix-cache
    /// effectiveness. Occupancy ([`record_kv_cache_usage`]) is sampled once per
    /// constructed batch; the prefix-cache counters/histogram
    /// ([`record_prefix_cache_admission`]) fire once per newly-claimed prefill
    /// request at admission.
    struct CacheMetrics {
        num_used_blocks: u64_gauge("max.cache.num_used_blocks", unit: "blocks")
            "KV-cache pages currently in use, sampled once per \
             constructed batch.",
        num_total_blocks: u64_gauge("max.cache.num_total_blocks", unit: "blocks")
            "Total KV-cache pages available on the device.",
        used_kv_pct: f64_histogram("max.cache.used_kv_pct",
            unit: "percent", bounds: percent_boundaries())
            "Percent of device KV-cache pages in use, sampled once per \
             constructed batch.",
        hits: u64_counter("max.cache.hits", unit: "tokens")
            "Prompt tokens served from the prefix cache, tagged with the \
             tier that served them (`tier`: g0 the device pool, \
             external the off-device tier, dKV or the host tier). The \
             tiers sum to the untagged total. Counted at most once per \
             request: at admission, or for a request loading from the \
             external tier or a peer replica once its load settles. A \
             load that fails or lands short counts only the prefix it \
             kept.",
        misses: u64_counter("max.cache.misses", unit: "tokens")
            "Prompt tokens missed by the prefix cache. Counted with \
             `hits`, at most once per request.",
        hit_rate: f64_histogram("max.cache.hit_rate", unit: "percent", bounds: percent_boundaries())
            "Per-request prefix-cache hit rate: cached-prefix tokens \
             divided by prompt tokens, in percent. Recorded with \
             `hits`, at most once per request.",
        request_prefix_coverage: f64_histogram("max.cache.request_prefix_coverage",
            unit: "%", bounds: percent_boundaries())
            "Resident cached-prefix tokens at initial admission, \
             including external tiers, divided by original prompt tokens, in percent.",
        extend_oom: u64_counter("max.cache.extend_oom_count")
            "KV extend-OOM events, tagged by reason: self = the \
             extending request preempted itself; victim = it evicted \
             another decode row; fatal = it exhausted its retry bound \
             and was failed; claim_recycle = admission claim did not \
             fit and the request returned to the prefill queue; \
             backpressure_reject/backpressure_reject_recompute = hard \
             rejected under sustained KV pressure. fatal and both \
             backpressure_reject* reasons are user-visible failures; \
             self, victim, and claim_recycle are retries.",
        extend_oom_legacy: u64_gauge("max.cache.extend_oom_legacy")
            "Extend-OOM preemption path, set at startup: 1 = legacy, \
             victims taken from the whole batch; 0 = change P (the \
             unified pool's only path): victims taken only from \
             the extending row's data-parallel replica and, on \
             overlap engines, the KV release rule, pre-dispatch \
             claim pass and holds.",
        kv_release: u64_counter("max.cache.kv_release")
            "KV pages removed from a preempted, failed or completed \
             row's page table, or from a live row's out-of-window \
             head by windowed reclaim, summed over classes, tagged \
             by path: \
             immediate = freed at once; leased = held until no \
             launched forward can read them; idle_flush = freed with \
             the leases dropped at the top of a construct that found \
             nothing launched. Shared prefix pages count too, so this \
             is not the number of pages returned to the free list.",
        fault_injection_ppm: u64_gauge("max.cache.fault_injection_ppm")
            "Extend-OOM fault-injection rate in parts per million; \
             0 when off. The unified pool has no fault injection.",
        fault_injections: u64_counter("max.cache.fault_injections")
            "Decode-row extend attempts fault injection failed. Each \
             then takes the real shortfall path: hold, victims or \
             self-preemption.",
        kv_page_audit_pins: u64_counter("max.cache.kv_page_audit_pins")
            "KV pages the page-lifetime audit pinned for launched \
             batches. Stays 0 with the audit off, so read it beside \
             the violations: zero violations mean nothing unless \
             pins grew.",
        kv_page_audit_violations: u64_counter("max.cache.kv_page_audit_violations")
            "KV pages freed or handed out fresh while a launched, \
             unadvanced batch still read them, as the page-lifetime \
             audit saw. Any nonzero value is a KV corruption bug.",
        kv_holds: u64_counter("max.cache.kv_holds")
            "Change P decode-row holds, tagged by outcome: claimed = a \
             row whose extend failed was held out of the batch against \
             pages a launched batch's leases will free; escalated = a \
             row held twice running took at most one victim instead.",
        kv_preemption_victims: u64_histogram("max.cache.kv_preemption_victims_per_event",
            unit: "victims", bounds: vec![0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0])
            "Decode rows preempted as victims per KV extend failure; \
             the sample count is the number of failures.",
        recompute_wait_ms: f64_histogram("max.cache.recompute_wait",
            unit: "ms", bounds: recompute_wait_ms_boundaries())
            "From a recompute preemption to the preempted row leaving \
             the prefill queue, tagged by outcome: admitted = its KV \
             claim succeeded; rejected = a backpressure gate failed \
             it; cancelled = the client cancelled it; deadline = it \
             waited past its recompute deadline. One sample per \
             preemption.",
        recompute_tokens: u64_counter("max.cache.recompute_tokens")
            "Prompt plus generated tokens of rows preempted for \
             recompute: what their resume prefill re-prefills, before \
             any prefix-cache hit, so an upper bound for local rows. \
             Tagged by kind: import = the row's KV first arrived by a \
             disaggregated import; local = computed here.",
        prefix_defer: u64_counter("max.cache.prefix_defer_count")
            "Scheduling steps on which a fresh prefill was held back \
             because an earlier request sharing its long prompt prefix \
             was still computing it, tagged by reason: in_flight_leader \
             = the leader's chunk is dispatched; queued_leader = the \
             leader is between chunks; same_step_leader = the leader is \
             admitted in this very step. One request is counted once per \
             step it waits.",
        prefix_defer_saved_tokens: u64_counter("max.cache.prefix_defer_saved_tokens",
            unit: "tokens")
            "Prompt tokens served from the prefix cache at the claim of \
             a request that had been deferred behind a leader. Observed \
             reuse, not incremental savings; also counted in \
             max.cache.hits.",
        prefix_defer_wait_steps: u64_histogram("max.cache.prefix_defer_wait_steps",
            unit: "steps", bounds: discrete_count_boundaries())
            "Scheduling steps a deferred request waited behind its \
             leader before it was claimed, one sample per deferred \
             request.",
        class_used_blocks: u64_gauge("max.cache.class_used_blocks", unit: "blocks")
            "KV-cache pages in use per allocation class, sampled once \
             per constructed batch.",
        class_total_blocks: u64_gauge("max.cache.class_total_blocks", unit: "blocks")
            "Total KV-cache pages per allocation class.",
        replica_used_blocks: u64_gauge("max.cache.replica_used_blocks", unit: "blocks")
            "KV-cache pages in use per data-parallel replica and \
             allocation class, as admission counts them: the class's \
             pages less the replica's free ones.",
        replica_budget_pages: u64_gauge("max.cache.replica_budget_pages", unit: "pages")
            "Request-KV admission headroom per data-parallel replica and \
             allocation class: free pages less every resident row's \
             protected growth, before the tick admits anything. Zero \
             without request-KV admission.",
        reserved_unwritten_pages: u64_gauge("max.cache.reserved_unwritten_pages", unit: "pages")
            "KV-cache pages claimed beyond each row's written length, \
             summed per data-parallel replica and allocation class: \
             grants and imports not yet landed count whole.",
        kv_pool_bytes: u64_gauge("max.kv.pool_bytes", unit: "By")
            "Bytes of the unified KV pool, all replicas.",
        kv_huge_pages: u64_gauge("max.kv.huge_pages")
            "Huge pages of the unified KV pool by state: pristine, evictable, \
             active, typed (evictable plus active), typed_not_full.",
        kv_leaf_pages: u64_gauge("max.kv.leaf_pages")
            "Little pages per KV leaf by state: pristine, active, evictable.",
        kv_leaf_huge_pages: u64_gauge("max.kv.leaf_huge_pages")
            "Huge pages typed to a KV leaf.",
        kv_leaf_evictable_huge_blocks: u64_gauge("max.kv.leaf_evictable_huge_blocks")
            "Evictable huge pages of a KV leaf: typed to it, no active page, \
             only cache. What a fixed-size leaf can take over.",
        kv_leaf_active_density: f64_gauge("max.kv.leaf_active_density")
            "Active pages of a KV leaf over the slots of its active huge pages \
             (at least one page active). Low means active pages are scattered \
             over many huge pages and few become evictable.",
        kv_missing_free_huge_blocks: u64_gauge("max.kv.missing_free_huge_blocks")
            "Free (pristine or evictable) huge blocks the admissions turned away \
             in the last step lacked for the KV leaves short of room; \
             compaction empties huge blocks for them. 0 while every admission \
             fits.",
        kv_fragmentation: f64_gauge("max.kv.fragmentation")
            "Typed huge pages that are not full over typed huge pages.",
        kv_pressure: f64_gauge("max.kv.pressure", unit: "percent")
            "How much of a replica's KV-pool headroom is gone, as the \
             KV-pressure relief valve reads it: how many more copies of the \
             pool's joint demand units the pool can serve, each against the \
             same pristine pool. Sampled while the valve is armed.",
        kv_seated: u64_gauge("max.kv.seated")
            "Requests seated in the unified KV pool.",
        kv_evictions: u64_counter("max.kv.evictions")
            "KV page evictions by leaf and bucket.",
        kv_retypes: u64_counter("max.kv.retypes")
            "Huge pages retyped between KV leaves.",
        kv_prefix_hit_tokens: u64_counter("max.kv.prefix_hit_tokens")
            "Prompt tokens served from the prefix cache by source.",
        kv_cross_replica_pages_copied: u64_counter("max.kv.cross_replica_pages_copied",
            unit: "pages")
            "KV little pages copied from a peer data-parallel replica at admission.",
        kv_cross_replica_bytes_copied: u64_counter("max.kv.cross_replica_bytes_copied", unit: "By")
            "Bytes of KV copied from peer data-parallel replicas, all shards.",
        kv_events: u64_counter("max.kv.events")
            "Unified KV pool events: admits, refusals, preempts, dead_sweep_pages, \
             rungs_published, rungs_restored, rungs_evicted, images_evicted, \
             tier_load_failures, tier_loads_short, tier_landed_pages_dropped, \
             tier_lookups_cordoned, tier_lookups_deferred, \
             tier_lookups_reasked, tier_lookups_given_up, \
             compaction_moved_small_blocks, compaction_moved_huge_blocks, \
             compaction_switched_small_blocks, compaction_abandoned_small_blocks, \
             compaction_released_small_blocks, compaction_emptied_huge_blocks, \
             compaction_scans, compaction_scans_with_no_candidates.",
        kv_tier_bytes: u64_counter("max.kv.tier_bytes", unit: "By")
            "Bytes posted to the external KV tier, by op (save, load).",
        dkv_peer_writeback_blocks: u64_counter("max.dkv.peer_writeback_blocks")
            "Pages a hinted dKV peer filled whose save back to this node's dKV \
             was staged, per leaf, as their load landed or by save-before-evict, \
             with twins written back in their place. A staged save can still \
             fail. Read against max.dkv.peer_writeback_blocks_dropped for what \
             the write-back misses.",
        dkv_peer_writeback_blocks_evicted: u64_counter("max.dkv.peer_writeback_blocks_evicted")
            "Pages a hinted dKV peer filled that stayed private because another \
             request had published the same page first, which this node's dKV \
             normally holds or is saving, so this is not a lost write-back.",
        dkv_peer_writeback_blocks_dropped: u64_counter("max.dkv.peer_writeback_blocks_dropped")
            "Pages a hinted dKV peer filled for a request released before its \
             load landed that could not publish, because the pages before them \
             were evicted first. Nobody wrote these back. A short or doomed load \
             counts none: its request recomputes those pages and saves them.",
        dkv_peer_writeback_hold_expired: u64_counter("max.dkv.peer_writeback_hold_expired")
            "Runs whose hold behind a peer write-back ended with their own copy \
             still out, a write-back's or a held save's, once across leaves. They \
             then stop holding back the saves past them, so dKV may briefly \
             register one of those ahead of the pages the peer filled.",
        dkv_peer_writeback_held_offloads: u64_counter("max.dkv.peer_writeback_held_offloads")
            "Runs of saves released from a hold behind a peer write-back, once \
             across leaves: saves whose pages follow the pages a hinted peer \
             filled, directly or behind another held save. The runs \
             max.dkv.peer_writeback_hold_latency averages over.",
        dkv_peer_writeback_hold_latency_ms: f64_histogram("max.dkv.peer_writeback_hold_latency",
            unit: "ms", bounds: latency_ms_boundaries())
            "Mean time the runs released from a hold behind a peer write-back \
             were held, one sample per metrics interval that released any.",
        kv_hisparse_host_pages_in_use: u64_gauge("max.kv.hisparse_host_pages_in_use", unit: "pages")
            "Sparse-offload host mirror pages handed out per data-parallel \
             replica, sampled once per constructed batch. Zero without a \
             sparse-offload leaf.",
        kv_hisparse_mirrored_pages: u64_gauge("max.kv.hisparse_mirrored_pages", unit: "pages")
            "Sparse-offload pages whose device-to-host copy landed per \
             data-parallel replica, sampled once per constructed batch.",
        kv_hisparse_hot_regions: u64_gauge("max.kv.hisparse_hot_regions", unit: "regions")
            "Sparse-offload hot regions that decoding requests hold per \
             data-parallel replica, sampled once per constructed batch.",
        kv_hisparse_reclaim_calls: u64_counter("max.kv.hisparse_reclaim_calls")
            "Sparse-offload reclaims per data-parallel replica: what a KV \
             grow that came up short, or the forced-release debug \
             switch, handed back to the pool before preempting a row. \
             Counted as a delta at the same sampling point as the \
             gauges, so a plan without a sparse-offload leaf stays at \
             zero.",
        kv_hisparse_released_pages: u64_counter("max.kv.hisparse_released_pages", unit: "pages")
            "Sparse-offload pages a reclaim released to the host mirror \
             per data-parallel replica, as a delta at the gauges' \
             sampling point. A page counts once, when it leaves the \
             device: a page a launched forward still reads counts at \
             the reclaim that gave it up, and the retirement it waits \
             for only frees the page.",
        kv_hisparse_mirror_bytes: u64_counter("max.kv.hisparse_mirror_bytes", unit: "By")
            "Bytes device-to-host mirror copies landed per \
             data-parallel replica, as a delta at the gauges' sampling \
             point. A failed copy moves nothing and counts nothing.",
        default_bucket_evictions: u64_counter("max.cache.default_bucket_evictions", unit: "pages")
            "Evictions of committed KV pages from the default priority \
             bucket, tagged by allocation class.",
        h2d_bytes_copied: u64_counter("max.cache.h2d_bytes_copied", unit: "bytes")
            "Cumulative KV bytes the host tier copied from pinned host \
             memory to the device.",
        d2h_bytes_copied: u64_counter("max.cache.d2h_bytes_copied", unit: "bytes")
            "Cumulative KV bytes the host tier copied from the device to \
             pinned host memory.",
        disk_bytes_read: u64_counter("max.cache.disk_bytes_read", unit: "bytes")
            "Cumulative KV bytes read from the disk cache tier.",
        disk_bytes_written: u64_counter("max.cache.disk_bytes_written", unit: "bytes")
            "Cumulative KV bytes written to the disk cache tier.",
    }
}

labels! {
    /// Stable reason labels for `max.cache.extend_oom_count`, mirroring the
    /// `reason` field on the `engine::kv_preempt` log target.
    pub enum KvPreemptReason {
        /// The extending request preempted itself (no eligible victim).
        ExtendOomSelf = "extend_oom_self",
        /// The extending request evicted another decode row.
        ExtendOomVictim = "extend_oom_victim",
        /// The request exhausted its self-preempt bound and was failed.
        ExtendOomFatal = "extend_oom_fatal",
        /// An admission claim did not fit; the request returned to the queue.
        ClaimRecycle = "claim_recycle",
        /// Head-of-queue hard reject under KV-pressure backpressure.
        BackpressureReject = "backpressure_reject",
        /// A recompute (preempted-then-resumed) request recycled too many
        /// consecutive times under sustained pressure and was hard-failed
        /// instead of resuming indefinitely.
        BackpressureRejectRecompute = "backpressure_reject_recompute",
        /// A recompute (preempted-then-resumed) request recycled too many total
        /// times within one pressure episode -- possibly across several
        /// consecutive-streak resets from transient pressure dips -- and was
        /// hard-failed instead of resuming indefinitely.
        BackpressureRejectRecomputeTotal = "backpressure_reject_recompute_total",
        /// A decode row held twice running escalated: at most one victim, then a
        /// final hold or a self-preemption (change P only).
        ExtendOomEscalation = "extend_oom_escalation",
    }
}

labels! {
    /// The kind of row an extend-OOM event cost, the `victim_kind` attribute on
    /// `max.cache.extend_oom_count`: the victim, the self-preempting or failed
    /// extender, or the recycled or rejected request.
    pub enum VictimKind {
        /// Its KV arrived by a disaggregated import.
        Import = "import",
        /// Its KV was computed here.
        Local = "local",
        /// It lost its KV to a preemption before, whatever its origin.
        Recompute = "recompute",
    }
}

labels! {
    /// How a change P hold ended up, the `outcome` attribute on
    /// `max.cache.kv_holds`.
    pub enum KvHoldOutcome {
        /// The row was held against the pending-free ledger.
        Claimed = "claimed",
        /// The row, held twice running, escalated.
        Escalated = "escalated",
        /// The row was held because sparse-offload pages it needs are still read
        /// by a launched forward and free when it retires.
        SparseRetire = "sparse_retire",
    }
}

labels! {
    /// How a release disposed of a row's KV pages, the `path` attribute on
    /// `max.cache.kv_release`.
    pub enum KvReleasePath {
        /// Freed at once: no launched, unretired forward reads the row.
        Immediate = "immediate",
        /// Detached into a lease that frees them once no launched forward reads
        /// them.
        Leased = "leased",
        /// Freed by the leases an idle construct dropped.
        IdleFlush = "idle_flush",
    }
}

labels! {
    /// Where a request's KV comes from: the `origin` attribute on
    /// `max.request.cancelled_before_first_token` and the `kind` attribute on
    /// `max.cache.recompute_tokens`.
    pub enum RequestOrigin {
        /// By a disaggregated import.
        Import = "import",
        /// Computed here.
        Local = "local",
    }
}

labels! {
    /// How a recompute-preempted row left the prefill queue, the `outcome`
    /// attribute on `max.cache.recompute_wait`.
    pub enum RecomputeWaitOutcome {
        /// Its KV claim succeeded.
        Admitted = "admitted",
        /// It waited past its recompute deadline.
        Deadline = "deadline",
        /// A backpressure gate failed it.
        Rejected = "rejected",
        /// The client cancelled it.
        Cancelled = "cancelled",
    }
}

labels! {
    /// Why prefix-aware admission held a fresh prefill back, the `reason` attribute
    /// on `max.cache.prefix_defer_count`.
    pub enum PrefixDeferReason {
        /// The leader's chunk is dispatched and has not retired.
        InFlightLeader = "in_flight_leader",
        /// The leader is a queued continuation, between chunks.
        QueuedLeader = "queued_leader",
        /// The leader is an earlier request admitted in the same step.
        SameStepLeader = "same_step_leader",
    }
}

labels! {
    /// How a decoder answered one import reservation, the `outcome` attribute on
    /// `max.disagg.reservation_outcome`. Every refusal but `Invalid` reaches the
    /// router as `RESOURCE_EXHAUSTED`, with this label in the message.
    pub enum ReservationOutcome {
        Granted = "granted",
        /// No decode seat: the engine's, or every replica's, seats are taken.
        NoSeat = "no_seat",
        /// The admission budget cannot cover the grant (incremental mode only).
        NoKvBudget = "no_kv_budget",
        /// No replica with a seat had the pages for the grant's claim.
        NoKvPages = "no_kv_pages",
        /// Every replica with a seat is closed by a recompute wait (incremental
        /// mode only).
        ReplicaClosed = "replica_closed",
        /// The scheduler's control queue was full.
        QueueFull = "queue_full",
        /// The decoder retains too many reservation proofs to issue another.
        ProofCap = "proof_cap",
        /// The request id already holds a grant, a proof or an import.
        Duplicate = "duplicate",
        /// The ask was malformed, or this engine's role takes no imports.
        Invalid = "invalid",
    }
}

labels! {
    /// How an issued decoder grant ended, the `outcome` attribute on
    /// `max.disagg.reservation_terminal` and `max.disagg.reservation_lifetime`.
    pub enum GrantEnd {
        /// An import presented the token and was admitted.
        Consumed = "consumed",
        /// The router released the grant, or retired it unused.
        Released = "released",
        /// The lease deadline passed first.
        Expired = "expired",
    }
}

labels! {
    /// Where a pending import stands, the `phase` attribute on the
    /// `max.disagg.pending_import*` gauges. Exclusive: a request is in one.
    pub enum PendingImportPhase {
        /// Granted and not yet consumed by an import.
        Grant = "grant",
        /// Consumed; waiting to plan, or for pages and a decode seat.
        Queued = "queued",
        /// Pages claimed, KV transfer in flight.
        Reading = "reading",
        /// KV landed; waiting for its grammar and to join decode.
        Landed = "landed",
    }
}

impl PendingImportPhase {
    #[must_use]
    pub fn index(self) -> usize {
        self as usize
    }
}

labels! {
    /// How a published pipeline export was handed off, the `outcome` attribute on
    /// `max.pipeline.export_hold`.
    pub enum ExportHoldOutcome {
        /// The joined handle went to the router.
        Published = "published",
        /// The request was cancelled first; the handle was released unused.
        Abandoned = "abandoned",
    }
}

labels! {
    /// Why a pipeline coordinator refused a request for capacity, the `reason`
    /// attribute on `max.pipeline.admission_refusals`.
    pub enum PipelineRefusal {
        /// At submission, before a response stream exists: the queue was full.
        QueueFull = "queue_full",
        /// Accepted, then refused when the waiting list overflowed the queue
        /// bound (or, with no queue, found no room).
        QueueOverflow = "queue_overflow",
        /// Its worst case needs more pages than the pool holds.
        NeverFits = "never_fits",
        /// At submission, before a response stream exists: the work already
        /// ahead put it past the load-delay budget.
        OverBudget = "over_budget",
        /// Once its arrival-time lookup priced it, before any compute: the work
        /// ahead and its own share of the ticket window put it past the budget.
        OverBudgetAfterLookup = "over_budget_after_lookup",
    }
}

labels! {
    /// What became of a pipeline request at its prediction, the `outcome`
    /// attribute on `max.pipeline.predicted_load_delay`.
    pub enum PipelinePredictionOutcome {
        /// Within the budget, or with none set: it joined the waiting list.
        Queued = "queued",
        /// Past the load-delay budget: it ended before any compute.
        Refused = "refused",
    }
}

/// The pipeline coordinator's admission backlog, as one sample of its gauges.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PipelineBacklog {
    pub active_seats: u64,
    pub active_seat_cap: u64,
    pub queued_requests: u64,
    pub queued_tokens: u64,
    pub queued_uncached_tokens: u64,
    pub queued_oldest_age: Duration,
    pub undispatched_seats: u64,
    /// Prompt tokens computed per second.
    pub drain_rate: f64,
    /// Work computed per second the ticket window is full; 0 until it fills.
    pub saturated_drain_rate: f64,
    pub tickets_in_flight: u64,
}

labels! {
    /// What a prefill-only step that left decode rows waiting was spent on, the
    /// `cause` attribute on `max.scheduler.decode_stall_steps`. Declared in
    /// precedence order, so a step mixing rows counts under the least of its rows'
    /// causes.
    #[derive(PartialOrd, Ord)]
    pub enum DecodeStallCause {
        /// A preempted request rebuilding its KV.
        Recompute = "recompute",
        /// An import that failed and is computing its prompt locally.
        ImportFallback = "import_fallback",
        /// A whole request served on an import-role engine.
        ServedWhole = "served_whole",
        Other = "other",
    }
}

labels! {
    /// The first gate that kept a queued row out of a tick's admission, the
    /// `reason` attribute on `max.scheduler.admission_held`.
    pub enum AdmissionHeldReason {
        /// An import holds or awaits a seat on the row's replica.
        PendingImport = "pending_import",
        /// An older fresh row on the replica did not fit this tick.
        FreshWaiter = "fresh_waiter",
        /// The row's own demand exceeds the replica's admission budget.
        Budget = "budget",
        /// A recompute wait closed the row's replica (incremental mode only).
        ReplicaClosed = "replica_closed",
        /// The row recycled on an extend failure and waits for the decoders that
        /// blocked it to release their KV.
        ExtendOomBlockers = "extend_oom_blockers",
        /// Every seat of the row's replica is taken (by running rows, a seated
        /// prefill between chunks, or a tier load still landing).
        Seats = "seats",
    }
}

impl AdmissionHeldReason {
    /// Position in [`Self::ALL`], for per-reason tallies.
    #[must_use]
    pub fn index(self) -> usize {
        self as usize
    }
}

/// The per-replica, per-class page gauges of request-KV admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplicaPageGauge {
    /// `max.cache.replica_used_blocks`.
    Used,
    /// `max.cache.replica_budget_pages`.
    Budget,
    /// `max.cache.reserved_unwritten_pages`.
    ReservedUnwritten,
}

impl ReplicaPageGauge {
    /// Every gauge, in [`Self::index`] order.
    pub const ALL: [Self; 3] = [Self::Used, Self::Budget, Self::ReservedUnwritten];

    /// Position in [`Self::ALL`].
    #[must_use]
    pub fn index(self) -> usize {
        self as usize
    }
}

labels! {
    /// Which cache tier served a reused prefix token. The `tier` attribute on
    /// `max.cache.hits`, sharing the tier vocabulary with MAX Serve's `maxserve.cache.hits` so one
    /// dashboard panel covers both engines (CLIN-1785).
    pub(crate) enum CacheTier {
        /// The on-device (GPU) prefix cache.
        G0 = "g0",
        /// dKV's host DRAM slab.
        G1 = "g1",
        /// dKV's disk tier.
        G2 = "g2",
        /// Served off-device, but the tier was not attributable. Never a stand-in
        /// for a tier the engine could have resolved.
        External = "external",
    }
}

/// One admission's cached prefix in tokens, split by the tier that served it.
///
/// The fields partition the request's cached prefix exactly: their sum is the
/// hit total, so tagging cannot change what the untagged counter reports.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixTierTokens {
    /// Tokens served from the on-device prefix cache.
    pub g0: u64,
    /// Tokens served from dKV's host DRAM slab.
    pub g1: u64,
    /// Tokens served from dKV's disk tier.
    pub g2: u64,
    /// Tokens served off-device whose tier was not attributable.
    pub external: u64,
}

impl PrefixTierTokens {
    /// Splits one admission's `cached_tokens` across the tiers that served it.
    ///
    /// `tier_pages` is the number of pages the external tier (dKV) loads into
    /// the request, `0` when none. Everything the tier did not serve came from
    /// the device prefix cache, so G0 is the remainder: both numbers are
    /// produced in the same admission step, which is what makes the subtraction
    /// safe here where the old dashboard-side one across services was not.
    #[must_use]
    pub fn from_admission(cached_tokens: usize, tier_pages: usize, page_size: usize) -> Self {
        let external = (tier_pages * page_size) as u64;
        let cached = cached_tokens as u64;
        debug_assert!(
            external <= cached,
            "external prefix {external} tokens exceeds the cached prefix {cached}",
        );
        // Saturating rather than wrapping: a tier that over-reports must not
        // mint a huge phantom G0, which is the negative-share failure this
        // split replaced.
        Self {
            g0: cached.saturating_sub(external),
            g1: 0,
            g2: 0,
            external,
        }
    }

    /// Total cached-prefix tokens across every tier.
    #[must_use]
    pub fn total(self) -> u64 {
        self.g0 + self.g1 + self.g2 + self.external
    }

    /// The per-tier pairs, in tier order.
    fn per_tier(self) -> [(CacheTier, u64); 4] {
        [
            (CacheTier::G0, self.g0),
            (CacheTier::G1, self.g1),
            (CacheTier::G2, self.g2),
            (CacheTier::External, self.external),
        ]
    }
}

labels! {
    /// A constructed batch's speculative execution plan.
    pub enum SpecStepKind {
        Plain = "plain",
        Verify = "verify",
        Context = "context",
    }
}

instruments! {
    /// Speculative-decoding plans, eligibility, and acceptance instruments.
    /// Acceptance is derived per attempted decode batch from the sampled tokens
    /// (a committed spec row samples `accepted + 1` tokens).
    struct SpecDecodeMetrics {
        avg_acceptance_length: f64_histogram("max.spec_decode.avg_acceptance_length",
            unit: "tokens", bounds: small_token_count_boundaries())
            "Mean accepted draft length per row for a speculative \
             decode batch.",
        acceptance_rate_per_position: f64_histogram("max.spec_decode.acceptance_rate_per_position",
            unit: "percent", bounds: percent_boundaries())
            "Per-position draft acceptance rate for a speculative \
             decode batch (percent of rows accepting the draft at \
             `position`).",
        eligibility: u64_counter("max.spec_decode.eligibility_count")
            "Constructed batches by speculative-decode eligibility \
             (label `reason`; `eligible` means spec ran).",
        planned_steps: u64_counter("max.spec_decode.planned_step_count")
            "Constructed batches by speculative step plan (label `plan`); \
             includes batches later rolled back or failed.",
        nongreedy_rows_pct: f64_histogram("max.spec_decode.nongreedy_rows_pct",
            unit: "percent", bounds: percent_boundaries())
            "Percent of a decode batch's rows sampling non-greedily.",
        enforcing_rows_pct: f64_histogram("max.spec_decode.enforcing_rows_pct",
            unit: "percent", bounds: percent_boundaries())
            "Percent of a decode batch's rows enforcing a grammar.",
        store_rows: u64_counter("max.spec_decode.store_row_count")
            "Real decode rows restored from the speculative probability \
             store, by `outcome` (`hit` held the draft distribution, \
             `miss` restored zeros). Prefill and padding are excluded.",
        store_padding_rows: u64_counter("max.spec_decode.store_padding_row_count")
            "Inert replica-padding rows restored as zeros, excluded \
             from decode hits and misses.",
        store_prefill_rows: u64_counter("max.spec_decode.store_prefill_row_count")
            "Real prefill rows restored as zeros for speculative verification; \
             excluded from decode hits and misses.",
        verify_width: u64_histogram("max.spec_decode.verify_width",
            unit: "drafts", bounds: small_token_count_boundaries())
            "The verify width one constructed adaptive step was \
             planned at, one sample per step.",
        width_switches: u64_counter("max.spec_decode.width_switch_count")
            "Adaptive verify steps whose width differs from the previous step's.",
        unscored_choices: u64_counter("max.spec_decode.unscored_choice_count")
            "Adaptive verify steps a row with K drafts but no \
             stored scores kept at the widest width.",
        executed_verify_width: f64_histogram("max.spec_decode.executed_verify_width",
            unit: "drafts", bounds: small_token_count_boundaries())
            "The per-row verified length an adaptive verify step's graph \
             ran, averaged over its committed verify rows; prefill and \
             padding rows are excluded.",
        row_verify_length: u64_histogram("max.spec_decode.row_verify_length",
            unit: "drafts", bounds: small_token_count_boundaries())
            "A per-row verified length an adaptive verify step's graph \
             chose on device, one sample per committed verify row.",
    }
}

labels! {
    /// Where grammar enforcement failed, for the `stage` attribute on
    /// `max.grammar.enforcement_failure_count`.
    pub enum GrammarFailureStage {
        /// The matcher could not produce a mask for an enforcing row (matcher
        /// error, or a dead state with no allowed token).
        MaskCompute = "mask_compute",
        /// An enforcing row reached dispatch with no mask at all — the one place
        /// enforcement could fail open. Always an engine defect.
        UnmaskedDispatch = "unmasked_dispatch",
        /// The matcher rejected a token the model had already committed.
        TokenRejected = "token_rejected",
        /// A compiled grammar could not be turned into a per-request constraint:
        /// no vocabulary loaded, or the template was evicted before admission.
        ConstraintCreate = "constraint_create",
    }
}

labels! {
    /// Which position of a committed window the failure landed on, for the
    /// `position` attribute on `max.grammar.enforcement_failure_count`. This is
    /// what separates "the grammar is wrong" from "the speculative path broke
    /// masking": only Mach knows it, because only Mach applies the mask.
    pub enum GrammarFailurePosition {
        /// Position 0 of the committed window: masked from the live matcher state.
        Eager = "eager",
        /// Position `i > 0` of a multi-token window: masked from a fork walked
        /// along the drafts, so a failure here implicates the speculative path.
        Speculative = "speculative",
        /// The failure is not tied to a window position.
        None = "none",
    }
}

labels! {
    /// Why a grammar never became enforceable, for the `class` attribute on
    /// `max.grammar.compile_failure_count`. Taken from the admission error's own
    /// routing class, never from a parse of its text.
    pub enum GrammarCompileFailureClass {
        /// The grammar compiler refused the schema. A client error.
        Uncompilable = "uncompilable",
        /// The serialized payload exceeded the engine's wire bound. A client error.
        TooLarge = "too_large",
        /// A host/engine disagreement about the wire: malformed frame, unknown
        /// schema version, or a form this backend does not implement.
        Protocol = "protocol",
        /// The backend faulted while compiling. An engine defect.
        Internal = "internal",
        /// The compile did not land within the engine's park budget.
        Timeout = "timeout",
    }
}

labels! {
    /// How a request that arrived carrying a grammar ended, for the `outcome`
    /// attribute on `max.grammar.request_count`. The values partition every such
    /// request, so their sum is how much of the traffic is constrained at all —
    /// which is what tells a dashboard of zeros apart from no grammar traffic.
    pub enum GrammarRequestOutcome {
        /// Finished with the matcher in an accepting state: the output is a
        /// complete document under its grammar.
        Satisfied = "satisfied",
        /// Finished (stop token or output cap) with the matcher mid-document — a
        /// structurally truncated result, not an engine failure.
        Unsatisfied = "unsatisfied",
        /// Finished without enforcement ever starting: the gate's trigger never
        /// appeared, so the model answered free-form (no tool call).
        NeverEnforced = "never_enforced",
        /// The grammar never compiled, so the request never ran. Broken out by
        /// `max.grammar.compile_failure_count`.
        Rejected = "rejected",
        /// Enforcement failed mid-generation. Broken out by
        /// `max.grammar.enforcement_failure_count`.
        EnforcementFailed = "enforcement_failed",
        /// No satisfaction verdict is available: terminated for a reason unrelated
        /// to its grammar, or the matcher could not be asked (cancelled, no declared
        /// EOS, a faulted probe). Not preemption: a grammar row recomputes and keeps
        /// its matcher, so a resumed request still reaches a real verdict.
        Aborted = "aborted",
    }
}

labels! {
    /// Which window position a grammar mask fill served, for the `position`
    /// attribute on `max.grammar.mask_fill_duration`.
    pub enum GrammarFillPosition {
        /// Position 0: the live matcher state.
        First = "first",
        /// A draft position `i > 0` of a speculative window, filled on a fork.
        Window = "window",
    }
}

labels! {
    /// The compiled grammar's host size, in power-of-four buckets, for the
    /// `grammar_size` attribute on the mask timing histograms. A fill walks the
    /// grammar's per-state token masks, so size is the cheap bounded proxy for
    /// which grammars are slow; the grammar itself is unbounded as a label.
    pub enum GrammarSizeBucket {
        /// The backend reports no size.
        Unknown = "unknown",
        Under16MiB = "lt_16mib",
        Under64MiB = "lt_64mib",
        Under256MiB = "lt_256mib",
        Under1GiB = "lt_1gib",
        AtLeast1GiB = "ge_1gib",
    }
}

impl GrammarSizeBucket {
    /// The bucket of a grammar the backend reports at `bytes`; zero means it
    /// cannot tell.
    #[must_use]
    pub fn of(bytes: usize) -> Self {
        const MIB: usize = 1 << 20;
        match bytes {
            0 => Self::Unknown,
            b if b < 16 * MIB => Self::Under16MiB,
            b if b < 64 * MIB => Self::Under64MiB,
            b if b < 256 * MIB => Self::Under256MiB,
            b if b < 1024 * MIB => Self::Under1GiB,
            _ => Self::AtLeast1GiB,
        }
    }
}

labels! {
    /// How one row's speculative window was walked, for the `walk` attribute on
    /// `max.grammar.spec_walk_duration`.
    pub enum GrammarWalkMode {
        /// Every fill on the walking thread, back to back.
        Inline = "inline",
        /// Each window fill on its own fork, spread across the mask pool.
        Split = "split",
    }
}

instruments! {
    /// Grammar (`FormatSpec`) failure instruments. `max.stream.termination_count`
    /// says a request died to enforcement; these say where and why, which is the
    /// difference between a bad schema and a broken masking path.
    struct GrammarMetrics {
        requests: u64_counter("max.grammar.request_count")
            "Requests that arrived carrying a grammar, tagged \
             `outcome`. The values partition every such request, so \
             the sum is how much traffic is constrained at all.",
        masked_rows: u64_counter("max.grammar.masked_rows_count")
            "Rows a grammar mask was installed on. Non-zero is the \
             positive evidence that enforcement is doing real work.",
        enforcement_failures: u64_counter("max.grammar.enforcement_failure_count")
            "Grammar enforcement failures, tagged `stage` (where it \
             failed) and `position` (eager = position 0 of the \
             committed window, speculative = a fork-walked position).",
        compile_failures: u64_counter("max.grammar.compile_failure_count")
            "Requests whose grammar never became enforceable, tagged \
             `class` (the admission error's routing class, or \
             `timeout` for a compile past the park budget).",
        cache_bytes: u64_gauge("max.grammar.cache_size", unit: "By")
            "Host bytes of compiled grammars the grammar cache holds, \
             as the backend reports them, tagged `kind`: `template` is \
             the reusable cache `--grammar-cache-max-bytes` bounds, \
             `handoff` is grammars larger than that whole budget, \
             parked while a queued request still waits on one. A \
             grammar a request already holds is not included.",
        cache_entries: u64_gauge("max.grammar.cache_entries")
            "Compiled grammars the grammar cache holds, tagged `kind` \
             as on `max.grammar.cache_size`. A grammar a request \
             already holds is not included.",
        compile_queue: u64_gauge("max.grammar.compile_queue")
            "Grammar compiles, tagged `state`: `in_flight` on a worker, \
             `pending` waiting for one.",
        mask_fill_ms: f64_histogram("max.grammar.mask_fill_duration",
            unit: "ms", bounds: log2_boundaries(-6, 9))
            "Time to fill one grammar mask, tagged `position` (`first` \
             = the live state, once per enforcing row per step; \
             `window` = a speculative draft position) and \
             `grammar_size` (the compiled grammar's size bucket).",
        spec_walk_ms: f64_histogram("max.grammar.spec_walk_duration",
            unit: "ms", bounds: log2_boundaries(-6, 9))
            "Time one row's speculative window walk took, from its \
             fork to its last landed fill: the fork, every draft fed \
             and every fill. The step waits on its slowest row. Tagged \
             `grammar_size` and `walk` (`inline` or `split`).",
        cache_evictions: u64_counter("max.grammar.cache_eviction_count")
            "Compiled-grammar templates the cache evicted, tagged \
             `reason`: `entries` (the cache held its entry capacity) \
             or `bytes` (to fit `--grammar-cache-max-bytes`).",
        cache_recompiles: u64_counter("max.grammar.cache_recompile_count")
            "Compiles of a grammar the cache had held as a template \
             and evicted: the cost of thrashing. Read beside \
             `max.grammar.cache_eviction_count`.",
    }
}

instruments! {
    /// EPLB load balance. Low cardinality on purpose: the per-layer detail goes
    /// to the log once per window, not to one series per layer per pod.
    struct EplbMetrics {
        balancedness: f64_gauge("max.eplb.balancedness")
            "Mean over MoE layers of mean-over-max routed tokens per GPU \
             in the EPLB load window, in (0, 1]; 1 is an even spread.",
        max_gpu_imbalance: f64_gauge("max.eplb.max_gpu_imbalance")
            "The worst MoE layer's max-over-mean routed tokens per GPU in \
             the EPLB load window.",
        max_expert_imbalance: f64_gauge("max.eplb.max_expert_imbalance")
            "The worst MoE layer's max-over-mean routed tokens per logical \
             expert in the EPLB load window: the skew placement absorbs.",
        window_rows: u64_gauge("max.eplb.window_rows", unit: "intervals")
            "Stat intervals the EPLB load window holds.",
        window_routed_tokens: u64_gauge("max.eplb.window_routed_tokens", unit: "tokens")
            "Tokens routed through the EPLB load window.",
        dropped: u64_counter("max.eplb.readings_dropped")
            "Expert-load tally readings the EPLB window never received, \
             tagged reason (queue_full/device/invalid).",
    }
}

instruments! {
    /// Device graph capture/replay instruments. Both are tagged `path` in
    /// {"main","spec"}: fused-spec-capture mode makes the main-model
    /// `GraphCaptureManager` dormant and moves capture/replay into the spec
    /// executor's own fused-graph path (see `Executor::spec_owns_capture`), so a
    /// deployment running spec decode + graph capture together (mach's Gemma4
    /// production shape) only ever emits `path="spec"` here — instrumenting only
    /// the main-model site would silently produce no signal for that
    /// configuration. See the SWA review doc, follow-up item 1.
    struct GraphCaptureMetrics {
        replay_outcome: u64_counter("max.graph_capture.replay_outcome_count")
            "Device graph capture/replay attempts, tagged path \
             (main/spec) and outcome (hit/miss). Only recorded when \
             a replay was actually eligible this step.",
        padded_rows: u64_counter("max.graph_capture.padded_rows", unit: "rows")
            "Inert rows replayed to pad a decode batch up to a larger \
             captured graph, tagged path (main/spec).",
        captured_count: u64_gauge("max.graph_capture.captured_count", unit: "graphs")
            "Retained captured graphs, tagged path (main/spec). \
             Updated after warmup and native DP2 on-demand capture.",
        lifecycle: u64_counter("max.graph_capture.lifecycle_count")
            "On-demand graph captures and evictions, tagged path \
             (main/spec) and event (captured/evicted).",
    }
}

labels! {
    /// How a dKV transfer moved its bytes, mirrored from the connector's
    /// `TransferRoute` so this leaf crate needs no connector dependency. The route
    /// decides what a transfer's duration measures, so a rate only means something
    /// within one route.
    pub enum DkvTransferRoute {
        /// A copy over the co-located dKV's mapped slab, timed from CUDA events.
        SameHost = "same_host",
        /// NIXL to or from the connector's own dKV, timed from post to settle.
        /// Usually on the same node; a pipeline stage's reader reaches the decode
        /// nodes' dKV this way.
        OwnerNixl = "owner_nixl",
        /// A NIXL read from a hint-routed peer's dKV, timed from post to settle.
        PeerNixl = "peer_nixl",
    }
}

dkv_totals! {
    /// One KV class's cumulative transfers through one route.
    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    pub struct DkvRouteTransfers {
        /// Blocks read from dKV into device memory (confirmed landed).
        read_blocks: u64 => count,
        /// Bytes read from dKV into device memory.
        read_bytes: u64 => count,
        /// Sum of READ-transfer durations, in milliseconds.
        read_latency_total_ms: f64 => ms,
        /// READ transfers timed into `read_latency_total_ms`.
        read_latency_count: u64 => count,
        /// Blocks written from device memory into dKV.
        write_blocks: u64 => count,
        /// Bytes written from device memory into dKV.
        write_bytes: u64 => count,
        /// Sum of WRITE-transfer durations, in milliseconds.
        write_latency_total_ms: f64 => ms,
        /// WRITE transfers timed into `write_latency_total_ms`.
        write_latency_count: u64 => count,
    }
}

impl std::ops::AddAssign for DkvRouteTransfers {
    fn add_assign(&mut self, other: Self) {
        *self = self.plus(&other);
    }
}

/// One KV class's cumulative transfers, split by route. Per-group block sizes
/// differ, so block counts compare within a class and bytes compare across
/// them.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DkvGroupTransfers {
    /// Transfers by route, indexed as [`DkvTransferRoute::ALL`].
    pub routes: [DkvRouteTransfers; DkvTransferRoute::ALL.len()],
    /// Offload rounds dropped because dKV's G1 tier had no room for them.
    pub offload_capacity_refused: u64,
}

impl DkvGroupTransfers {
    /// The transfers `route` carried.
    #[must_use]
    pub fn via(&self, route: DkvTransferRoute) -> &DkvRouteTransfers {
        &self.routes[route as usize]
    }

    /// The transfers `route` carried, for an emitter to fill.
    pub fn via_mut(&mut self, route: DkvTransferRoute) -> &mut DkvRouteTransfers {
        &mut self.routes[route as usize]
    }

    fn plus(&self, other: &Self) -> Self {
        Self {
            routes: std::array::from_fn(|i| self.routes[i].plus(&other.routes[i])),
            offload_capacity_refused: self
                .offload_capacity_refused
                .saturating_add(other.offload_capacity_refused),
        }
    }

    fn delta_from(&self, prev: &Self) -> Self {
        Self {
            routes: std::array::from_fn(|i| self.routes[i].delta_from(&prev.routes[i])),
            offload_capacity_refused: self
                .offload_capacity_refused
                .saturating_sub(prev.offload_capacity_refused),
        }
    }
}

dkv_totals! {
    /// One KV class's cumulative round work as the ENGINE submitted it. Read
    /// against [`DkvGroupTransfers`]: submitted rising while written stays flat is
    /// an outage, both flat is no traffic.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct DkvGroupSubmitted {
        /// Block keys submitted for a best-effort recency touch.
        touch_keys: u64 => count,
        /// Blocks submitted for offload (posted, not necessarily landed).
        offload_blocks: u64 => count,
    }
}

dkv_totals! {
    /// Lifetime-cumulative dKV connector counters plus mach's own round and
    /// load-breaker counters, mirrored here so this leaf crate needs no connector
    /// dependency. Each field's rule says how it merges and diffs: the `level`
    /// and `max` fields are not monotonic (`load_round_max_ms` is a max over one
    /// export interval, `prepare_load_max_keys` a high-water mark).
    #[derive(Debug, Clone, Default, PartialEq)]
    pub struct DkvConnectorSnapshot {
        /// Transfer volume keyed by KV class. An emitter must keep its key set fixed:
        /// [`Self::delta_from`] diffs by key, so a vanished key re-ships its total.
        transfers_per_group: BTreeMap<&'static str, DkvGroupTransfers> => groups,
        /// Round work the engine submitted, keyed by KV class. Same fixed key-set
        /// rule as [`Self::transfers_per_group`].
        submitted_per_group: BTreeMap<&'static str, DkvGroupSubmitted> => groups,
        /// Bytes offloaded, keyed by the source GPU's NUMA node. Pairs rather than
        /// a map: flattened from a `HashMap`, so the keys are unique by construction.
        bytes_offloaded_per_node: Vec<(i32, u64)> => nodes,
        /// Offloaded blocks the server landed off the source GPU's socket.
        cross_socket_copies: u64 => count,
        /// `prepare_load` calls that failed open on connector degradation.
        prepare_load_degraded: u64 => count,
        /// Presence queries that failed open on connector degradation.
        presence_degraded: u64 => count,
        /// Fused `load` calls that failed open on connector degradation.
        load_degraded: u64 => count,
        /// `load_with_plan` calls that failed open on connector degradation.
        load_with_plan_degraded: u64 => count,
        /// `load_with_plan` calls whose plan expired and was released as a miss.
        load_with_plan_expired: u64 => count,
        /// `offload` calls refused because the shards span several GPUs while the
        /// same-host path is unavailable.
        offload_refused_device_span: u64 => count,
        /// Round touches skipped because the group's connector mutex was
        /// contended (touch never queues behind the data plane).
        touch_skipped_contended: u64 => count,
        /// Round touches dropped because the connector was degraded.
        touch_degraded: u64 => count,
        /// Step lookup calls declined before locking a degraded connector.
        step_lookup_degraded: u64 => count,
        /// Step load calls declined before locking a degraded connector.
        step_load_degraded: u64 => count,
        /// Step save calls declined before locking a degraded connector.
        step_save_degraded: u64 => count,
        /// Step save calls that found their connector busy and began on the dKV
        /// store's runtime, so their copy's gate was recorded late.
        step_save_queued: u64 => count,
        /// Step load posts that posted only a leading run of their pages.
        step_load_short: u64 => count,
        /// Tier lookups whose presence query the co-located dKV shed under load,
        /// each a miss that leaves the load breaker alone.
        presence_shed: u64 => count,
        /// Tier lookups that asked again after a shed presence query.
        presence_shed_retried: u64 => count,
        /// Tier lookups that missed because the co-located dKV predates presence.
        presence_unsupported: u64 => count,
        /// Unfinished background settle jobs, summed over connectors.
        settle_queue_depth: u64 => level,
        /// Age of the oldest unfinished settle job across connectors.
        settle_queue_oldest_age_ms: f64 => max,
        /// Background settle jobs finished, including failed jobs.
        settle_jobs_finished: u64 => count,
        /// Deferred dKV releases and aborts a drain sent again and dKV took.
        orphan_cleanups_reissued: u64 => count,
        /// Deferred cleanups left to dKV's sweep because their instance was gone.
        orphan_cleanups_abandoned: u64 => count,
        /// Deferred cleanups dropped to keep the orphan queue under its cap.
        orphan_cleanups_dropped: u64 => count,
        /// Deferred cleanups dKV refused, dropped rather than sent again.
        orphan_cleanups_refused: u64 => count,
        /// Deferred cleanups dropped once dKV's sweep had freed what they named.
        orphan_cleanups_expired: u64 => count,
        /// Deferred cleanups queued or being reissued now, summed over connectors.
        /// A LEVEL.
        orphan_queue_depth: u64 => level,
        /// Peer reads the connector has given up on but cannot yet prove over,
        /// whose landing pages stay pinned until the transport ends them or the
        /// peer is proven restarted, summed over connectors. A LEVEL.
        quarantined_reads: u64 => level,
        /// Tier transfers still pending or lost 30 s after they posted (owner
        /// loads, saves and same-host copies the transport has not ended, and loads
        /// or saves whose post task panicked), whose pages stay pinned because
        /// nothing has ended them. A peer read is doomed by its own timeout, at
        /// most 30 s, and once doomed counts as quarantined instead. A LEVEL.
        transfers_past_deadline: u64 => level,
        /// Successful source recency RPCs.
        source_touches_sent: u64 => count,
        /// Source dispatches that failed, including missing handshake/dialer configuration.
        source_touches_failed: u64 => count,
        /// Control-only connection attempts for source recency.
        source_touch_dials: u64 => count,
        /// Control-only dials for routes retained in the bounded recent-dial history.
        source_touch_redials: u64 => count,
        /// Source routes retired after replacement, failure, or capacity eviction.
        source_touch_evictions: u64 => count,
        /// Source batches skipped by busy routes, cold-lock waits, budget, or backoff.
        source_touches_skipped: u64 => count,
        /// GROUP LOOKUPS mach's load path gave up waiting for. A round issues one
        /// per non-empty KV group, so this is not a request count.
        load_timed_out: u64 => count,
        /// Tier lookups whose presence query the co-located dKV never looked at:
        /// it timed out at the connector's presence bound, met `NotReady`, or
        /// never received it. Each degrades the load breaker's round.
        presence_unanswered: u64 => count,
        /// GROUP LOOKUPS whose task died without a plan — a mach-side bug, kept
        /// apart from a timeout so a panic loop cannot read as a dKV stall.
        load_lookups_lost: u64 => count,
        /// REQUESTS whose round skipped dKV because the load breaker was open.
        load_breaker_skipped_requests: u64 => count,
        /// Load-breaker trips (a run of degraded rounds opened it).
        load_breaker_trips: u64 => count,
        /// Rounds admitted to probe dKV after the breaker's cooldown.
        load_breaker_probes: u64 => count,
        /// Probes that succeeded and closed the breaker.
        load_breaker_closes: u64 => count,
        /// Whether the load breaker is open right now (`0`/`1`). A level: inferring
        /// it as `trips - closes` is wrong the moment an export is missed.
        load_breaker_open: u64 => max,
        /// Slowest load round, in milliseconds, in which every group answered,
        /// since the previous export. What `--dkv-load-timeout-ms` is tuned against.
        /// Millisecond truncation folds the sub-millisecond rounds into `0`, so `0`
        /// means no answered round reached 1 ms — including none answered at all.
        load_round_max_ms: u64 => max,
        /// High-water mark of block keys in a single batched `prepare_load` round.
        prepare_load_max_keys: u64 => max,
        /// Remote peers attached from cache hints.
        peer_attaches: u64 => count,
        /// Peer attaches that failed at any stage.
        peer_attach_failures: u64 => count,
        /// Remote peers dropped (replaced, evicted, or torn down).
        peers_dropped: u64 => count,
        /// Loads served from a hint-routed peer.
        peer_loads: u64 => count,
        /// Hinted peer loads that fell through to the next source.
        peer_load_failures: u64 => count,
        /// Hint-routed peer leases whose NIXL READ failed to build, post or
        /// complete. The failure is charged to the peer, which is skipped and
        /// marked stale, rather than degrading the connector.
        peer_transfer_failures: u64 => count,
        /// Lookup rounds that found the co-located dKV down and still leased from
        /// a hinted peer.
        peer_rounds_while_degraded: u64 => count,
        /// Hinted entries whose co-located run ended before the run the hint
        /// credited it with, so their peer was asked from where that run ends.
        own_runs_short_of_hint: u64 => count,
        /// Entries whose tail posted from a hinted peer behind a head posted from
        /// the co-located dKV.
        split_loads: u64 => count,
        /// Peer lookups begun alongside the co-located lookup rather than after
        /// it, under `--dkv-overlap-peer-lookups`.
        overlapped_peer_lookups: u64 => count,
        /// Hinted entries whose overlapped peer lookup started later, or not at
        /// all, because the presence probe found a longer co-located run than the
        /// hint credited it with.
        overlap_reads_moved_by_probe: u64 => count,
        /// The blocks those overlapped peer lookups no longer asked a peer for.
        overlap_blocks_moved_by_probe: u64 => count,
        /// Entries whose co-located run ended before the longer run the presence
        /// probe found, counting only a probed run longer than the hint's credit.
        /// Under `--dkv-overlap-peer-lookups` each asks its peer in a serial pass.
        own_runs_short_of_probe: u64 => count,
        /// The blocks past the hint's credit those runs fell short of the probe's.
        own_run_blocks_short_of_probe: u64 => count,
        /// Lookup rounds in which some entry routed to an attached peer.
        hinted_lookups: u64 => count,
        /// Wall time of the rounds `hinted_lookups` counts, in milliseconds.
        hinted_lookup_ms_total: f64 => ms,
        /// Stale peers whose NIXL metadata was reloaded in place.
        peer_metadata_refreshes: u64 => count,
        /// In-place metadata reloads NIXL refused, each stranding its peer for the
        /// life of the process.
        peer_metadata_refresh_failures: u64 => count,
        /// Hints that were present but unusable, keyed by reason. Same fixed
        /// key-set rule as [`Self::transfers_per_group`].
        hints_rejected_by_reason: BTreeMap<&'static str, u64> => reasons,
        /// Hints that agreed with the request but could not serve it, keyed by
        /// reason. Normal traffic, never counted as rejected. Same key-set rule.
        hints_unused_by_reason: BTreeMap<&'static str, u64> => reasons,
        /// Batched lookups that stopped starting peer round trips because they had
        /// spent their wall-clock budget, serving the rest from the co-located
        /// dKV. Hit rate given up to keep the round moving, so a rising rate means
        /// the hinted peers answer too slowly to be worth the round rather than
        /// that the hints are wrong.
        peer_lookups_over_budget: u64 => count,
        /// Negotiations that gave up waiting for another connector in the process
        /// to release a dKV slab region. The connector then refuses NIXL to its
        /// co-located dKV and stays degraded while it re-maps its slab on a
        /// backoff, and each re-map that loses again counts here.
        shared_mapping_wait_expired: u64 => count,
        /// dKV slab regions mapped and pinned right now, summed over the process's
        /// per-group connectors. A LEVEL. `docs/instrumentation.md` says how to
        /// read it with the two `same_host_*` levels.
        shared_regions_mapped: u64 => level,
        /// Per-group connectors configured to attempt dKV's same-host fast path,
        /// because their endpoint is `ipc://`. A LEVEL.
        same_host_configured: u64 => level,
        /// Per-group connectors on dKV's same-host fast path right now, per the
        /// connector's own offload gate. A LEVEL.
        same_host_fast_path: u64 => level,
        /// Per-request cache hints the engine is holding right now. A LEVEL, like
        /// [`Self::shared_regions_mapped`].
        ///
        /// A hint is stamped only on a successful claim and dropped when the
        /// request finishes, so this tracks the resident hinted requests and
        /// returns to zero when the engine drains. A floor that climbs across idle
        /// periods says a hint was stamped for a request that never reaches
        /// `request_finished`, which the engine holds for the life of the process.
        hints_held: u64 => level,
        /// Whether any connector's owner release halt is up (`0`/`1`). A LEVEL,
        /// like [`Self::load_breaker_open`]. While it is up the owner's failing
        /// cleanups wait on the orphan queue and its drain backs off.
        owner_releases_halted: u64 => level,
    }
}

/// The growth of a cumulative millisecond sum, floored at zero.
fn sub_ms(next: f64, prev: f64) -> f64 {
    (next - prev).max(0.0)
}

/// Per-node saturating delta of the cumulative offload-bytes list. A node
/// missing from `prev` deltas against zero, so a node first seen this tick
/// ships its total.
fn delta_per_node(next: &[(i32, u64)], prev: &[(i32, u64)]) -> Vec<(i32, u64)> {
    next.iter()
        .map(|&(node, bytes)| {
            let before = prev.iter().find(|(n, _)| *n == node).map_or(0, |&(_, b)| b);
            (node, bytes.saturating_sub(before))
        })
        .collect()
}

/// Per-node sum of two cumulative offload-bytes lists.
fn plus_per_node(a: &[(i32, u64)], b: &[(i32, u64)]) -> Vec<(i32, u64)> {
    let mut sum: BTreeMap<i32, u64> = a.iter().copied().collect();
    for &(node, bytes) in b {
        let total = sum.entry(node).or_default();
        *total = total.saturating_add(bytes);
    }
    sum.into_iter().collect()
}

/// Per-key sum of two cumulative per-class maps.
fn plus_per_group<V: Copy + Default>(
    a: &BTreeMap<&'static str, V>,
    b: &BTreeMap<&'static str, V>,
    add: impl Fn(&V, &V) -> V,
) -> BTreeMap<&'static str, V> {
    let mut sum = a.clone();
    for (&group, n) in b {
        let total = sum.entry(group).or_default();
        *total = add(total, n);
    }
    sum
}

/// Per-key saturating delta of one cumulative per-class map. A key missing from
/// `prev` deltas against zero, so a class first seen this tick ships its total.
fn delta_per_group<V: Copy + Default>(
    next: &BTreeMap<&'static str, V>,
    prev: &BTreeMap<&'static str, V>,
    sub: impl Fn(&V, &V) -> V,
) -> BTreeMap<&'static str, V> {
    next.iter()
        .map(|(&group, n)| (group, sub(n, &prev.get(group).copied().unwrap_or_default())))
        .collect()
}

/// What a dKV tier bring-up ended as, for [`record_dkv_tier_bring_up`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DkvTierOutcome {
    /// The tier attached; the cache serves through it.
    Attached,
    /// dKV had no room for `replica` at boot: at least one of its connectors
    /// deferred. It serves without the tier until its connectors' reconnects
    /// admit it, recorded then as `AttachedLate`. A boot that defers any
    /// replica records no `Attached`, not even for the replicas that attached.
    Deferred { replica: u32 },
    /// A replica the boot deferred attached; `every_replica` when it was the
    /// last one waiting. Only that one raises the level, so it never drops.
    AttachedLate { replica: u32, every_replica: bool },
    /// A config gate refused the tier before any connector was built.
    Refused(DkvTierRefusal),
    /// Building the connector failed; the engine serves without the tier.
    Failed(DkvTierFailure),
}

labels! {
    /// The gate that refused the tier: a config precondition, or a boot that got
    /// as far as bring-up with nothing to attach to.
    pub enum DkvTierRefusal {
        /// `--dkv-endpoint` with prefix caching off.
        PrefixCachingOff = "prefix-caching-off",
        /// The boot's checkpoint record could not be keyed for the share.
        UnkeyedIdentity = "unkeyed-identity",
        /// Bring-up ran before the unified KV pool was sized, so there was no cache
        /// to attach the tier to.
        NoUnifiedCache = "no-unified-cache",
    }
}

/// The step of the bring-up that failed, carrying the replica when the step
/// belonged to one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DkvTierFailure {
    /// An arena's driver buffer could not be handed to dKV.
    ArenaMemory,
    /// The replicas' dKV store shard counts could not be derived from their
    /// device ranges and the decode context parallel degree.
    StoreShards,
    /// The replica's fabric buffer descriptors could not be built from the
    /// arena layout.
    ReplicaBuffers { replica: u32 },
    /// The replica's decode-context-parallel mirror plan could not be built.
    ReplicaMirrors { replica: u32 },
    /// The shared fabric could not be brought up.
    Fabric,
    /// The connectors' owner handshake failed, over every replica at once.
    Handshake,
    /// Mirrored groups need a side-stream peer copy engine, and this host has
    /// none. The owners had already attached to dKV.
    MirrorCopier,
    /// The store could not take the mirrors. The owners had already attached
    /// to dKV.
    Mirrors,
    /// A pipeline stage's own bring-up failed. The stage then misses every
    /// lookup, so the coordinator recomputes rather than serve from a tier
    /// some stage lacks.
    PipelineStage,
}

impl DkvTierFailure {
    fn label(self) -> &'static str {
        match self {
            Self::ArenaMemory => "arena-memory",
            Self::StoreShards => "store-shards",
            Self::ReplicaBuffers { .. } => "replica-buffers",
            Self::ReplicaMirrors { .. } => "replica-mirrors",
            Self::Fabric => "fabric",
            Self::Handshake => "handshake",
            Self::MirrorCopier => "mirror-copier",
            Self::Mirrors => "mirrors",
            Self::PipelineStage => "pipeline-stage",
        }
    }

    fn replica(self) -> Option<u32> {
        match self {
            Self::ReplicaBuffers { replica } | Self::ReplicaMirrors { replica } => Some(replica),
            Self::ArenaMemory
            | Self::StoreShards
            | Self::Fabric
            | Self::Handshake
            | Self::MirrorCopier
            | Self::Mirrors
            | Self::PipelineStage => None,
        }
    }
}

instruments! {
    /// dKV tier attach state, recorded at boot and as each deferred replica
    /// attaches. A refused or failed bring-up serves without the tier, and
    /// otherwise looks like a pod that never asked for one.
    ///
    /// A boot that never configured `--dkv-endpoint` records nothing, so the gauge
    /// is absent rather than zero for pods that never wanted dKV.
    struct DkvTierMetrics {
        attached: u64_gauge("max.dkv.tier.attached")
            "1 when this boot attached the external dKV KV tier on every replica, 0 \
             when it asked for the tier and some replica serves without it, \
             including while a deferred replica waits for dKV's admission. Absent \
             when no dKV endpoint was configured. The tier is best-effort, so a 0 \
             here with a healthy pod is the only sign that a share lost its cache.",
        bring_up: u64_counter("max.dkv.tier.bring_up")
            "dKV tier bring-up attempts by outcome (attached, deferred, refused, \
             failed) and the gate or step that decided it. A refused tier names a \
             config gate and never built a connector; a failed one broke partway and \
             left the engine serving without the tier. A deferred one is counted per \
             replica dKV had no room for, which serves without the tier until it \
             attaches in the background, counted as attached with reason late and \
             the replica.",
    }
}

/// Records how this boot's dKV tier bring-up ended: the `max.dkv.tier.attached`
/// level and one `max.dkv.tier.bring_up` count naming the gate or step.
///
/// Called once per boot from the one place that brings the tier up, or once
/// per replica a boot deferred, and once more per such replica as it attaches,
/// so the deployable series are bounded by the number of gates and replicas
/// rather than by traffic.
pub fn record_dkv_tier_bring_up(outcome: DkvTierOutcome) {
    // `None` leaves the level as it is: a late attach that is not the last
    // must not lower a level an earlier record raised
    let (outcome, reason, replica, attached) = match outcome {
        DkvTierOutcome::Attached => ("attached", "attached", None, Some(true)),
        DkvTierOutcome::Deferred { replica } => {
            ("deferred", "not-admitted", Some(replica), Some(false))
        }
        DkvTierOutcome::AttachedLate {
            replica,
            every_replica,
        } => (
            "attached",
            "late",
            Some(replica),
            every_replica.then_some(true),
        ),
        DkvTierOutcome::Refused(refusal) => ("refused", refusal.label(), None, Some(false)),
        DkvTierOutcome::Failed(failure) => {
            ("failed", failure.label(), failure.replica(), Some(false))
        }
    };
    let mut attrs = vec![
        KeyValue::new("outcome", outcome),
        KeyValue::new("reason", reason),
    ];
    if let Some(replica) = replica {
        attrs.push(KeyValue::new("replica", replica.to_string()));
    }
    let metrics = metrics();
    metrics.dkv_tier.bring_up.add(1, &attrs);
    if let Some(attached) = attached {
        metrics.dkv_tier.attached.record(u64::from(attached), &[]);
    }
}

/// The process's dKV connector totals, built from every connector owner's
/// latest cumulative snapshot. A process can hold several owners, such as a
/// pipeline stage's own store and the reader of a decoder's share, each with
/// its own exporter. Diffing one owner's totals against another's would emit
/// a whole lifetime total on every export, so each owner's snapshot is kept
/// and the sum of all of them is what the next export diffs against.
#[derive(Debug, Default)]
pub struct DkvConnectorTotals {
    per_owner: BTreeMap<u64, DkvConnectorSnapshot>,
    last: DkvConnectorSnapshot,
}

impl DkvConnectorTotals {
    /// Takes `owner`'s latest cumulative snapshot and returns what the process
    /// total gained since the previous call, with levels at their new value.
    /// An owner that stops reporting keeps its last snapshot in the total, so
    /// the counters it reported never go backwards.
    pub fn advance(&mut self, owner: u64, next: DkvConnectorSnapshot) -> DkvConnectorSnapshot {
        self.per_owner.insert(owner, next);
        let total = (self.per_owner.values())
            .fold(DkvConnectorSnapshot::default(), |sum, owner| {
                sum.plus(owner)
            });
        let delta = total.delta_from(&self.last);
        self.last = total;
        delta
    }
}

instruments! {
    /// External dKV cache-connector transfer instruments, fed by periodic
    /// cumulative [`DkvConnectorSnapshot`]s from the engine's connector owners
    /// (engine-dkv) via [`record_dkv_connector_metrics`].
    ///
    /// Deliberately namespaced `dkv.connector.*` (own scope, no `max.` prefix or
    /// `model` attribute): the connector is its own domain, shared with non-mach
    /// consumers, and dashboards correlate it with `max.*` series by pod
    /// (DISTINF-485). Counters are emitted as deltas of the process total across
    /// every connector owner ([`DkvConnectorTotals`]).
    struct DkvConnectorMetrics {
        read_blocks: u64_counter("dkv.connector.read_blocks", unit: "blocks")
            "KV blocks read (loaded) from dKV into device memory, \
             confirmed landed, tagged by the KV class of the group \
             that read them (full_attention / sliding_window / ...) \
             and by route (same_host / owner_nixl / peer_nixl).",
        read_bytes: u64_counter("dkv.connector.read_bytes")
            "Bytes read (loaded) from dKV into device memory, tagged \
             by the KV class of the group that read them and by \
             route. peer_nixl is the RDMA traffic from other nodes.",
        touch_keys: u64_counter("dkv.connector.touch_keys", unit: "keys")
            "Block keys submitted for a best-effort recency touch, \
             tagged by the KV class of the group that submitted them. \
             A class flat at zero while it reads and writes is \
             touching nothing, so its blocks are the coldest the \
             engine owns and evict first.",
        offload_blocks_submitted: u64_counter("dkv.connector.offload_blocks_submitted",
            unit: "blocks")
            "KV blocks the engine SUBMITTED for offload, tagged by \
             the KV class of the group that submitted them. Against \
             write_blocks: submitted rising while written stays flat \
             is a degraded connector failing open, which otherwise \
             looks exactly like no traffic.",
        write_blocks: u64_counter("dkv.connector.write_blocks", unit: "blocks")
            "KV blocks written (offloaded) from device memory into \
             dKV, tagged by the KV class of the group that wrote them \
             (full_attention / sliding_window / ...) and by route.",
        write_bytes: u64_counter("dkv.connector.write_bytes")
            "Bytes written (offloaded) from device memory into dKV, \
             tagged by the KV class of the group that wrote them and \
             by route. The bytes, not the blocks, are what compare \
             across classes.",
        offload_capacity_refused: u64_counter("dkv.connector.offload_capacity_refused")
            "Offload rounds dropped because dKV's G1 tier had no room \
             for them even after eviction, tagged by the KV class of \
             the group that offloaded. Negotiated typed capacity \
             refusals leave the connector serving instead of \
             degrading. The blocks are simply not cached.",
        transfer_latency: f64_counter("dkv.connector.transfer_latency", unit: "ms")
            "Summed transfer durations, tagged by direction (read / \
             write) and route. same_host: device copy time; \
             owner_nixl and peer_nixl: post-to-drain. Divide by \
             transfer_count for the mean, and divide read_bytes or \
             write_bytes of the same route by it for the achieved \
             rate while moving data.",
        transfer_count: u64_counter("dkv.connector.transfer_count")
            "Completed timed transfers, tagged by direction (read / \
             write) and route. Denominator for the mean transfer \
             latency.",
        offloaded_bytes_per_node: u64_counter("dkv.connector.offloaded_bytes")
            "Bytes offloaded, tagged by the source GPU's numa_node — \
             the per-node split source-matched placement produces.",
        cross_socket_copies: u64_counter("dkv.connector.cross_socket_copy_count")
            "Offloaded blocks the dKV server landed off the source \
             GPU's socket (no NUMA-local region was free). Near zero \
             for unique blocks is the goal.",
        source_touch_activity: u64_counter("dkv.connector.source_touch_activity_count")
            "Source recency activity tagged by event: sent = successful RPC; \
             failed = dispatch failed, including missing configuration; \
             dial = control-only connection attempt; redial = attempt for a \
             route retained in bounded recent-dial history; eviction = route retired; \
             skipped = source batch shed by busy routes, expired cold-lock \
             waits, shared budget, or failure backoff.",
        fail_open: u64_counter("dkv.connector.fail_open_count")
            "Reuse opportunities served as a plain cache miss \
             instead of an error — a call that failed open, or one \
             mach never made — tagged by kind: \
             prepare_load_degraded / presence_degraded / \
             load_degraded / load_with_plan_degraded = the connector \
             was degraded at that entrypoint; \
             load_with_plan_expired = a load plan \
             sat past its TTL; offload_refused_device_span = an \
             offload spanned several GPUs without the same-host \
             path; touch_skipped_contended / touch_degraded = a \
             best-effort recency touch was dropped; step_lookup_degraded / \
             step_load_degraded / step_save_degraded = \
             Mach declined a group call before locking a degraded connector; \
             step_load_short = dKV posted only a leading run of a \
             step load's pages; load_timed_out = \
             mach's own load-path deadline expired before dKV \
             answered (counted per GROUP LOOKUP); \
             presence_unanswered = the co-located dKV never looked \
             at a tier lookup's presence query, which gives up at \
             the connector's presence bound; presence_shed = the \
             co-located dKV shed that query under load, a miss that \
             leaves the load breaker alone; presence_unsupported = \
             the co-located dKV predates presence, so the tier \
             lookup missed; load_lookup_lost = \
             a lookup task died without a plan (a mach bug); \
             load_breaker_skipped = the load breaker was open, so \
             the request never called dKV (counted per REQUEST). A \
             rising rate is a dKV outage hiding in the hit/miss \
             ratio.",
        prepare_load_max_keys: u64_gauge("dkv.connector.prepare_load_max_keys")
            "High-water mark of block keys in a single batched \
             prepare_load round (before chunking) — sizes \
             MAX_KEYS_PER_READ against real traffic.",
        peer_attach: u64_counter("dkv.connector.peer_attach_count")
            "Remote peer attaches from cache hints, tagged by \
             outcome (success / failure). Rising failures with flat \
             successes is a remote pull silently degrading to \
             all-misses.",
        peer_drops: u64_counter("dkv.connector.peer_drop_count")
            "Remote peers dropped, whether replaced after a restart, \
             evicted over the table cap, or torn down by the caller.",
        peer_load: u64_counter("dkv.connector.peer_load_count")
            "Loads routed to a hinted peer, tagged by outcome: \
             success = served by the peer; failure = fell through to \
             the next source or the co-located dKV. Rising failures \
             with flat successes means the hints are consistently \
             stale or misdirected.",
        peer_transfer_failures: u64_counter("dkv.connector.peer_transfer_failure_count")
            "Hint-routed peer leases whose NIXL READ failed to build, \
             post or complete. The failure is the peer's alone: the \
             connector stays healthy, and the peer is skipped for the \
             failure memo window, so later rounds lease from the \
             co-located dKV, and marked stale so its metadata is \
             reloaded. The usual cause of a failed post is a peer that \
             registered memory after this connector loaded its \
             metadata.",
        peer_rounds_while_degraded: u64_counter("dkv.connector.peer_round_while_degraded_count")
            "Load rounds that found the co-located dKV down and \
             still leased from a hinted peer; the tier lookup asks \
             presence instead and is not counted. Read with the \
             prepare_load_degraded and presence_degraded fail-open \
             kinds, which count the load rounds and tier lookups \
             that left entries to the co-located dKV, to see how \
             much of a dKV restart the peers covered.",
        own_runs_short_of_hint: u64_counter("dkv.connector.own_run_short_of_hint_count")
            "Hinted entries whose co-located run ended before the run \
             the hint credited the co-located dKV with, counted only \
             while the connector is healthy. Each asks its peer from \
             where the co-located run ends, so a rising rate means \
             hints overstate what the co-located dKV holds, usually \
             through eviction since the hint was built.",
        split_loads: u64_counter("dkv.connector.split_load_count")
            "Entries whose tail posted from a hinted peer behind a \
             head posted from the co-located dKV, counted once the \
             tail's transfer is posted.",
        step_save_queued: u64_counter("dkv.connector.step_save_queued_count")
            "Step save posts that found their connector busy, so they \
             began on the dKV store's runtime and gated their copy \
             after later work than the engine's enqueue point.",
        presence_shed_retried: u64_counter("dkv.connector.presence_shed_retry_count")
            "Tier lookups that asked the co-located dKV again after it \
             shed their presence query. Those not shed again are \
             this less fail_open_count{kind=presence_shed}. Zero \
             unless lookups retry a shed query.",
        overlapped_peer_lookups: u64_counter("dkv.connector.overlapped_peer_lookup_count")
            "Peer lookups begun alongside the co-located lookup rather \
             than after it, at most one per round, under \
             --dkv-overlap-peer-lookups. Zero with the flag off; read \
             against hinted_lookup_count for how often it fires.",
        overlap_reads_moved_by_probe: u64_counter("dkv.connector.probe_moved_overlap_count")
            "Hinted entries whose overlapped peer lookup started \
             later, or not at all, because the presence probe found a \
             longer co-located run than the hint credited it with. A \
             high rate means the router cannot see what the co-located \
             dKV holds.",
        overlap_blocks_moved_by_probe: u64_counter("dkv.connector.probe_moved_overlap_block_count")
            "The blocks overlapped peer lookups no longer asked a peer \
             for, counted with probe_moved_overlap_count.",
        own_runs_short_of_probe: u64_counter("dkv.connector.own_run_short_of_probe_count")
            "Entries whose co-located run ended before the longer run \
             the presence probe found, counting only a probed run \
             longer than the hint's credit. Under \
             --dkv-overlap-peer-lookups each asks its peer in a serial \
             pass, so a rising rate means probed runs go stale before \
             their lease runs.",
        own_run_blocks_short_of_probe: u64_counter("dkv.connector.own_block_short_of_probe_count")
            "The blocks past the hint's credit those co-located runs \
             fell short of the probe's run by, counted with \
             own_run_short_of_probe_count.",
        hinted_lookup_count: u64_counter("dkv.connector.hinted_lookup_count")
            "Lookup rounds in which some entry routed to an attached \
             peer. Denominator for the mean hinted lookup latency.",
        hinted_lookup_latency: f64_counter("dkv.connector.hinted_lookup_latency", unit: "ms")
            "Summed wall time of the rounds hinted_lookup_count \
             counts, from routing to the assembled plan, connector \
             lock waits included. Divide by hinted_lookup_count for \
             the mean.",
        peer_metadata_refresh: u64_counter("dkv.connector.peer_metadata_refresh_count")
            "In-place reloads of a stale peer's NIXL metadata, tagged \
             by outcome: success = the peer is routed to again; \
             failure = NIXL refused the reload, which strands the \
             peer: it is never routed to or dialed again for the life \
             of the process. Each failure also counts as a \
             peer_attach_count failure.",
        load_breaker_transitions: u64_counter("dkv.connector.load_breaker_transition_count")
            "Mach load-breaker state changes, tagged by transition: \
             trip = a run of degraded rounds opened it (dKV loads \
             now skip); probe = a round tested dKV after the \
             cooldown; close = a probe succeeded and dKV is back. \
             Without these, a tripped breaker looks exactly like a \
             cold dKV on the hit rate.",
        load_breaker_open: u64_gauge("dkv.connector.load_breaker_open")
            "1 while mach's load breaker is open (dKV loads are \
             served as plain misses), 0 while it is closed. A level \
             rather than a count, so a missed export cannot leave a \
             dashboard reading the wrong state.",
        load_round_max_ms: u64_gauge("dkv.connector.load_round_max_ms")
            "Slowest dKV load round, in milliseconds, in which every \
             group answered, since the previous export. 0 means no \
             answered round reached 1 ms, including an interval in \
             which none was answered. The signal --dkv-load-timeout-ms \
             is tuned against: a round that hit the deadline waited it \
             out by construction, so a rising load_timed_out with this \
             well under the budget is dKV stalling, not a budget set \
             too tight.",
        hints_rejected: u64_counter("dkv.connector.hint_rejected_count")
            "Cache hints that were present but unusable, by `reason`: \
             unparseable, no_group_entry, chain_mismatch (the hint \
             and the request disagree on a block both name) or \
             invalid_source.",
        hints_unused: u64_counter("dkv.connector.hint_unused_count")
            "Cache hints that agreed with the request but could not \
             serve it, by `reason`: past_end, gapped, window_ahead or \
             window_unaligned. Normal traffic, never in \
             hint_rejected_count.",
        peer_lookups_over_budget: u64_counter("dkv.connector.peer_lookup_over_budget_count")
            "Batched lookups that stopped starting peer round trips \
             because they had spent their wall-clock budget, serving \
             their remaining entries from the co-located dKV. Hit rate \
             given up to keep the scheduling round moving; read it \
             against peer_load_failure, which is a stale or wrong hint \
             rather than a slow one.",
        shared_mapping_wait_expired: u64_counter("dkv.connector.shared_mapping_wait_expired_count")
            "Handshakes, reconnects or slab re-maps that gave up \
             waiting for another connector in this process to release \
             a dKV slab region. Any non-zero value is a replica that \
             LOST the same-host fast path in the window, though it may \
             since have recovered: while it is lost, the replica \
             refuses NIXL to its co-located dKV and serves cache \
             misses while it re-maps its slab on a backoff, counting \
             here on each retry that loses the race. A rate that keeps climbing on one pod points \
             at a holder that never lets go rather than at ordinary \
             contention -- a region's lock covers the first \
             cuMemHostRegister as well as the last \
             cuMemHostUnregister, so it does not say which; the \
             connector's own log names the region and carries the \
             per-region count.",
        settle_queue_depth: u64_gauge("dkv.connector.settle_queue_depth")
            "Unfinished background settle jobs, summed over connectors.",
        settle_queue_oldest_age_ms: f64_gauge("dkv.connector.settle_queue_oldest_age_ms")
            "Oldest unfinished settle job age across connectors; zero when empty.",
        settle_jobs_finished: u64_counter("dkv.connector.settle_jobs_finished")
            "Background settle jobs finished, including failed jobs.",
        orphan_cleanups_reissued: u64_counter("dkv.connector.orphan_cleanups_reissued")
            "Deferred dKV releases and aborts a drain sent again and dKV took.",
        orphan_cleanups_abandoned: u64_counter("dkv.connector.orphan_cleanups_abandoned")
            "Deferred dKV releases and aborts left to dKV's own sweep because the \
             instance that held them was gone.",
        orphan_cleanups_dropped: u64_counter("dkv.connector.orphan_cleanups_dropped")
            "Deferred dKV releases and aborts dropped to keep the orphan queue under \
             its cap. Should be zero.",
        orphan_cleanups_refused: u64_counter("dkv.connector.orphan_cleanups_refused")
            "Deferred dKV releases and aborts that dKV refused, dropped rather than \
             sent again.",
        orphan_cleanups_expired: u64_counter("dkv.connector.orphan_cleanups_expired")
            "Deferred dKV releases and aborts dropped once dKV's own sweep had freed \
             what they named.",
        orphan_queue_depth: u64_gauge("dkv.connector.orphan_queue_depth")
            "Deferred dKV releases and aborts queued or being reissued now, summed over connectors.",
        quarantined_reads: u64_gauge("dkv.connector.quarantined_reads")
            "Peer reads given up on but not yet proven over, whose landing pages stay pinned, \
             summed over connectors.",
        transfers_past_deadline: u64_gauge("dkv.connector.transfers_past_deadline")
            "Tier transfers still pending or lost 30 s after they posted (the transport \
             has not ended them, or their post task panicked), whose pages stay pinned, \
             summed over data-parallel replicas.",
        shared_regions_mapped: u64_gauge("dkv.connector.shared_regions_mapped")
            "dKV slab regions this process has mapped and pinned \
             right now, summed over its per-group connectors. A \
             level.",
        same_host_configured: u64_gauge("dkv.connector.same_host_configured")
            "Per-group dKV connectors configured to attempt the \
             same-host fast path (an ipc:// endpoint). A level.",
        same_host_fast_path: u64_gauge("dkv.connector.same_host_fast_path")
            "Per-group dKV connectors on the same-host fast path \
             right now (the connector's offload gate). A level.",
        hints_held: u64_gauge("dkv.connector.hints_held")
            "Per-request dKV cache hints this process is holding \
             right now. A level: a hint is stamped on a successful \
             claim and dropped when the request finishes, so this \
             tracks the resident hinted requests and returns to zero \
             when the engine drains. A floor that climbs across idle \
             periods is a hint stamped for a request that never \
             reaches request_finished, which is held for the life of \
             the process.",
        owner_releases_halted: u64_gauge("dkv.connector.owner_releases_halted")
            "Whether any dKV connector's owner release halt is up \
             right now (0 or 1). A level. While it is up the owner's \
             failing cleanups wait on the orphan queue and its drain \
             backs off.",
    }
}

/// Every dKV connector owner's latest snapshot and the total the next
/// emission diffs against.
static DKV_TOTALS: LazyLock<Mutex<DkvConnectorTotals>> = LazyLock::new(Mutex::default);

impl DkvConnectorMetrics {
    /// Emit the increase since the previous snapshot to the counters and the
    /// current high-water mark to the gauge, then keep `next` as the new
    /// baseline. Zero deltas are still added so every series (including each
    /// tagged variant) exists from the first emission, which keeps `rate()`
    /// well-defined on dashboards before the first transfer.
    #[allow(clippy::too_many_lines)] // Flat one-call-per-recorder list.
    fn record(&self, owner: u64, next: &DkvConnectorSnapshot) {
        let delta = DKV_TOTALS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .advance(owner, next.clone());
        for (group, transfers) in &delta.transfers_per_group {
            self.offload_capacity_refused.add(
                transfers.offload_capacity_refused,
                &[KeyValue::new("group", *group)],
            );
            for route in DkvTransferRoute::ALL {
                let moved = transfers.via(route);
                let tag = [
                    KeyValue::new("group", *group),
                    KeyValue::new("route", route.label()),
                ];
                self.read_blocks.add(moved.read_blocks, &tag);
                self.read_bytes.add(moved.read_bytes, &tag);
                self.write_blocks.add(moved.write_blocks, &tag);
                self.write_bytes.add(moved.write_bytes, &tag);
            }
        }
        // The timing pair is read per route, not per KV class, so it sums the
        // classes and exists before any class reports.
        let all_classes = delta
            .transfers_per_group
            .values()
            .fold(DkvGroupTransfers::default(), |sum, class| sum.plus(class));
        for route in DkvTransferRoute::ALL {
            let moved = all_classes.via(route);
            for (direction, latency_ms, count) in [
                (
                    "read",
                    moved.read_latency_total_ms,
                    moved.read_latency_count,
                ),
                (
                    "write",
                    moved.write_latency_total_ms,
                    moved.write_latency_count,
                ),
            ] {
                let tag = [
                    KeyValue::new("direction", direction),
                    KeyValue::new("route", route.label()),
                ];
                self.transfer_latency.add(latency_ms, &tag);
                self.transfer_count.add(count, &tag);
            }
        }
        for (group, work) in &delta.submitted_per_group {
            let tag = [KeyValue::new("group", *group)];
            self.touch_keys.add(work.touch_keys, &tag);
            self.offload_blocks_submitted.add(work.offload_blocks, &tag);
        }
        for (node, bytes) in delta.bytes_offloaded_per_node {
            self.offloaded_bytes_per_node
                .add(bytes, &[KeyValue::new("numa_node", i64::from(node))]);
        }
        for (event, n) in [
            ("sent", delta.source_touches_sent),
            ("failed", delta.source_touches_failed),
            ("dial", delta.source_touch_dials),
            ("redial", delta.source_touch_redials),
            ("eviction", delta.source_touch_evictions),
            ("skipped", delta.source_touches_skipped),
        ] {
            self.source_touch_activity
                .add(n, &[KeyValue::new("event", event)]);
        }
        self.cross_socket_copies.add(delta.cross_socket_copies, &[]);
        for (kind, n) in [
            ("prepare_load_degraded", delta.prepare_load_degraded),
            ("presence_degraded", delta.presence_degraded),
            ("load_degraded", delta.load_degraded),
            ("load_with_plan_degraded", delta.load_with_plan_degraded),
            ("load_with_plan_expired", delta.load_with_plan_expired),
            (
                "offload_refused_device_span",
                delta.offload_refused_device_span,
            ),
            ("touch_skipped_contended", delta.touch_skipped_contended),
            ("touch_degraded", delta.touch_degraded),
            ("step_lookup_degraded", delta.step_lookup_degraded),
            ("step_load_degraded", delta.step_load_degraded),
            ("step_save_degraded", delta.step_save_degraded),
            ("step_load_short", delta.step_load_short),
            ("load_timed_out", delta.load_timed_out),
            ("presence_unanswered", delta.presence_unanswered),
            ("presence_shed", delta.presence_shed),
            ("presence_unsupported", delta.presence_unsupported),
            ("load_lookup_lost", delta.load_lookups_lost),
            ("load_breaker_skipped", delta.load_breaker_skipped_requests),
        ] {
            self.fail_open.add(n, &[KeyValue::new("kind", kind)]);
        }
        for (transition, n) in [
            ("trip", delta.load_breaker_trips),
            ("probe", delta.load_breaker_probes),
            ("close", delta.load_breaker_closes),
        ] {
            self.load_breaker_transitions
                .add(n, &[KeyValue::new("transition", transition)]);
        }
        self.load_breaker_open.record(delta.load_breaker_open, &[]);
        self.shared_regions_mapped
            .record(delta.shared_regions_mapped, &[]);
        self.same_host_configured
            .record(delta.same_host_configured, &[]);
        self.same_host_fast_path
            .record(delta.same_host_fast_path, &[]);
        self.hints_held.record(delta.hints_held, &[]);
        self.owner_releases_halted
            .record(delta.owner_releases_halted, &[]);
        self.load_round_max_ms.record(delta.load_round_max_ms, &[]);
        self.settle_queue_depth
            .record(delta.settle_queue_depth, &[]);
        self.settle_queue_oldest_age_ms
            .record(delta.settle_queue_oldest_age_ms, &[]);
        self.settle_jobs_finished
            .add(delta.settle_jobs_finished, &[]);
        self.orphan_cleanups_reissued
            .add(delta.orphan_cleanups_reissued, &[]);
        self.orphan_cleanups_abandoned
            .add(delta.orphan_cleanups_abandoned, &[]);
        self.orphan_cleanups_dropped
            .add(delta.orphan_cleanups_dropped, &[]);
        self.orphan_cleanups_refused
            .add(delta.orphan_cleanups_refused, &[]);
        self.orphan_cleanups_expired
            .add(delta.orphan_cleanups_expired, &[]);
        self.orphan_queue_depth
            .record(delta.orphan_queue_depth, &[]);
        self.quarantined_reads.record(delta.quarantined_reads, &[]);
        self.transfers_past_deadline
            .record(delta.transfers_past_deadline, &[]);
        self.prepare_load_max_keys
            .record(delta.prepare_load_max_keys, &[]);
        for (outcome, attaches, loads, refreshes) in [
            (
                "success",
                delta.peer_attaches,
                delta.peer_loads,
                delta.peer_metadata_refreshes,
            ),
            (
                "failure",
                delta.peer_attach_failures,
                delta.peer_load_failures,
                delta.peer_metadata_refresh_failures,
            ),
        ] {
            let tag = [KeyValue::new("outcome", outcome)];
            self.peer_attach.add(attaches, &tag);
            self.peer_load.add(loads, &tag);
            self.peer_metadata_refresh.add(refreshes, &tag);
        }
        self.peer_drops.add(delta.peers_dropped, &[]);
        self.peer_transfer_failures
            .add(delta.peer_transfer_failures, &[]);
        self.peer_rounds_while_degraded
            .add(delta.peer_rounds_while_degraded, &[]);
        self.own_runs_short_of_hint
            .add(delta.own_runs_short_of_hint, &[]);
        self.split_loads.add(delta.split_loads, &[]);
        self.step_save_queued.add(delta.step_save_queued, &[]);
        self.presence_shed_retried
            .add(delta.presence_shed_retried, &[]);
        self.overlapped_peer_lookups
            .add(delta.overlapped_peer_lookups, &[]);
        self.overlap_reads_moved_by_probe
            .add(delta.overlap_reads_moved_by_probe, &[]);
        self.overlap_blocks_moved_by_probe
            .add(delta.overlap_blocks_moved_by_probe, &[]);
        self.own_runs_short_of_probe
            .add(delta.own_runs_short_of_probe, &[]);
        self.own_run_blocks_short_of_probe
            .add(delta.own_run_blocks_short_of_probe, &[]);
        self.hinted_lookup_count.add(delta.hinted_lookups, &[]);
        self.hinted_lookup_latency
            .add(delta.hinted_lookup_ms_total, &[]);
        for (reason, &rejected) in &delta.hints_rejected_by_reason {
            self.hints_rejected
                .add(rejected, &[KeyValue::new("reason", *reason)]);
        }
        for (reason, &unused) in &delta.hints_unused_by_reason {
            self.hints_unused
                .add(unused, &[KeyValue::new("reason", *reason)]);
        }
        self.peer_lookups_over_budget
            .add(delta.peer_lookups_over_budget, &[]);
        self.shared_mapping_wait_expired
            .add(delta.shared_mapping_wait_expired, &[]);
    }
}

/// Emit a finished request's metrics to the global registry.
///
/// Call once per request after its terminal state is set (`record_osl` +
/// `finish_request` on the tracker). Use the same reason as
/// [`record_request_finish`] so output-token metrics share its labels.
///
/// Histograms are skipped for timings the tracker never recorded.
pub fn record_request_metrics(tracker: &RequestTracker, reason: RequestFinishReason) {
    let m = &metrics().request;
    let attrs = model_attrs();
    m.requests.add(1, attrs);
    let modality = tracker.modality();
    m.modality_finishes
        .add(1, &[KeyValue::new("modality", modality.label())]);
    if let Some(isl) = tracker.isl_tokens() {
        m.input_tokens.add(isl as u64, attrs);
        m.input_sequence_length.record(isl as u64, attrs);
    }
    let output_attrs = model_attrs_with(KeyValue::new("reason", reason.label()));
    m.output_tokens.add(tracker.osl_tokens(), &output_attrs);
    m.output_sequence_length
        .record(tracker.osl_tokens(), &output_attrs);
    // First-token latency and its pre-prefill half carry `modality`, so a
    // deployment answers "how much of a multimodal request's TTFT is
    // media" against its own text-only traffic instead of against another
    // model on other hardware.
    let latency_attrs = model_attrs_with(KeyValue::new("modality", modality.label()));
    if let Some(ttft) = tracker.ttft_ms() {
        m.ttft_ms.record(ttft, &latency_attrs);
    }
    if let Some(wait) = tracker.prefill_wait_time_ms() {
        m.prefill_wait_ms.record(wait, &latency_attrs);
    }
    if let Some(prefill) = tracker.prefill_time_ms() {
        m.prefill_ms.record(prefill, attrs);
    }
    if let Some(total) = tracker.total_time_ms() {
        m.duration_ms.record(total, attrs);
    }
    if let Some(tpot) = tracker.tpot_ms() {
        m.tpot_ms.record(tpot, attrs);
    }
}

/// Records one gap between output commits, excluding the first chunk.
pub fn record_request_itl_ms(ms: f64) {
    metrics().request.itl_ms.record(ms, model_attrs());
}

/// Record that a request's client disconnected before completion.
pub fn record_client_disconnect_cancellations(phase: ClientDisconnectPhase) {
    metrics()
        .request
        .client_disconnect_cancellations
        .add(1, &[KeyValue::new("phase", phase.label())]);
}

/// Record a request whose dKV cache hint was dropped for exceeding the
/// accepted size. Not a rejection: the request is served without the hint.
pub fn record_oversized_cache_hint() {
    metrics().request.oversized_cache_hints.add(1, &[]);
}

/// Record a request rejected before engine admission, tagged by stable reason.
pub fn record_request_rejection(reason: RequestRejectionReason) {
    metrics()
        .request
        .rejections
        .add(1, &[KeyValue::new("reason", reason.label())]);
}

/// Record an accepted request's requested and effective output-token budgets.
/// `requested` is the client's explicit cap, or `None` when unset. An unset
/// cap records the effective budget and contributes no clamped tokens.
pub fn record_request_output_budget(requested: Option<usize>, effective: usize) {
    let m = &metrics().request;
    let requested = requested.unwrap_or(effective) as u64;
    let effective = effective as u64;
    m.requested_output_tokens.record(requested, &[]);
    m.effective_output_tokens.record(effective, &[]);
    let clamped = requested.saturating_sub(effective);
    m.clamped_output_tokens.record(clamped, &[]);
    if clamped > 0 {
        m.output_clamps.add(1, &[]);
    }
}

/// Record a terminal request outcome, tagged by stable finish reason and, for
/// an error, by the stream error's low-cardinality kind (`invalid_grammar`,
/// `grammar_compile_timeout`, ...; the span's `error_kind`).
pub fn record_request_finish(reason: RequestFinishReason, error_kind: Option<&'static str>) {
    let reason = KeyValue::new("reason", reason.label());
    let finishes = &metrics().request.finishes;
    match error_kind {
        Some(kind) => finishes.add(1, &[reason, KeyValue::new("error_kind", kind)]),
        None => finishes.add(1, &[reason]),
    }
}

/// Record the current count of queued requests (the prefill queue plus waiting
/// imports) to the global registry.
///
/// Call once per scheduler iteration, after draining newly-submitted requests
/// into the prefill queue, so the gauge reflects the up-to-date backlog.
pub fn record_num_requests_queued(n: u64) {
    metrics().scheduler.num_requests_queued.record(n, &[]);
}

/// Record the current count of running (activated) requests to the global
/// registry. Call once per scheduler iteration, at the same point as
/// [`record_num_requests_queued`], with the count of requests currently in a
/// running batch.
///
/// The instrument is an up/down counter, so we emit the signed delta from the
/// previously reported value; the cumulative sum of those deltas reconstructs
/// the live count. Each sample re-syncs to the true count, so a missed
/// transition can never let the series drift. A zero delta emits nothing.
#[allow(clippy::cast_possible_wrap)] // Live request count never exceeds i64::MAX.
pub fn record_num_requests_running(n: u64) {
    let m = &metrics().scheduler;
    let current = n as i64;
    let prev = LAST_RUNNING.swap(current, Ordering::Relaxed);
    let delta = current - prev;
    if delta != 0 {
        m.num_requests_running.add(delta, &[]);
    }
}

/// Record the prefill-queue backlog for a freshly constructed batch to the
/// global registry. Call once per batch returned by `construct_batch`, passing
/// the residual queue depth and the batch's [`BatchKind`].
pub fn record_batch_pending_reqs(n: u64, kind: BatchKind) {
    metrics()
        .scheduler
        .batch_pending_reqs
        .record(n, &[KeyValue::new("batch_type", kind.label())]);
}

/// Record a freshly constructed batch's shape to the global registry. Call once
/// per batch returned by `construct_batch`, with the row count, prompt/context
/// token views, the `construct_batch` build time (ms), and the batch kind.
pub fn record_batch_constructed(
    size: u64,
    input_tokens: u64,
    context_tokens: u64,
    creation_ms: f64,
    kind: BatchKind,
) {
    let m = &metrics().batch;
    let batch_type = [KeyValue::new("batch_type", kind.label())];
    m.size.record(size, &batch_type);
    m.input_tokens.record(input_tokens, &[]);
    m.context_tokens.record(context_tokens, &[]);
    m.creation_time.record(creation_ms, &[]);
}

/// Record an executed batch's executor service time and derived throughputs to the
/// global registry. Call once per executed batch at the driver's executor site,
/// passing the measured executor service interval (ms) and the batch's prefill / decode
/// token counts.
///
/// The rate histograms need a positive duration to be meaningful, and each
/// is emitted only for batches that actually carried that kind of work, so
/// a pure-decode batch emits only generation rate and vice versa. The
/// counters carry no such condition: they must accumulate every executed
/// token and every millisecond spent, or the derived ratio understates
/// throughput the same way averaging the histograms does.
#[allow(clippy::cast_precision_loss)] // Token counts for throughput; precision loss irrelevant.
pub fn record_batch_executed(
    kind: BatchKind,
    execution_ms: f64,
    prefill_tokens: u64,
    decode_tokens: u64,
) {
    let m = &metrics().batch;
    let batch_type = [KeyValue::new("batch_type", kind.label())];
    m.execution_time.record(execution_ms, &batch_type);
    m.executed_prefill_tokens.add(prefill_tokens, &batch_type);
    m.executed_decode_tokens.add(decode_tokens, &batch_type);
    m.executed_time.add(execution_ms, &batch_type);
    if execution_ms > 0.0 {
        let secs = execution_ms / 1000.0;
        if prefill_tokens > 0 {
            m.prompt_throughput
                .record(prefill_tokens as f64 / secs, &[]);
        }
        if decode_tokens > 0 {
            m.generation_throughput
                .record(decode_tokens as f64 / secs, &[]);
        }
    }
}

/// Record how many requests a batch retired to the global registry. Call once
/// per advanced batch (including zero) from the scheduler's `advance`.
pub fn record_batch_terminated_reqs(n: u64) {
    metrics().batch.terminated_reqs.record(n, &[]);
}

/// Record one vision-carrying batch's embedding-cache and encoder work.
///
/// `total_items` counts all media embedding items referenced by the batch
/// (cache hits, cache misses, and pass-through precomputed embeddings). A video
/// counts one item per sampled frame (gemma4) or one per clip (`qwen3_5`).
/// `encoded` and `encoded_tokens` count only cache misses that ran through the
/// vision encoder; `cached_items` counts cache hits; `passthrough_items` counts
/// precomputed rows supplied by an external encoder.
pub fn record_vision_encoder_batch(
    total_items: u64,
    encoded: EncodedItems,
    cached_items: u64,
    passthrough_items: u64,
    encoded_tokens: u64,
    encoding_ms: f64,
) {
    let m = &metrics().vision;
    if total_items == 0 {
        return;
    }
    let attrs = model_attrs();
    m.items_total.add(total_items, attrs);
    for (modality, count) in [
        (MediaItemModality::Image, encoded.images),
        (MediaItemModality::Video, encoded.video),
    ] {
        if count > 0 {
            m.items_encoded.add(
                count,
                &model_attrs_with(KeyValue::new("modality", modality.label())),
            );
        }
    }
    m.items_cached.add(cached_items, attrs);
    m.items_passthrough.add(passthrough_items, attrs);
    m.tokens_encoded.add(encoded_tokens, attrs);
    if encoded.images + encoded.video > 0 {
        m.encoding_time.record(encoding_ms, attrs);
    }
}

/// Count media items accepted at ingress for one modality. Call once per
/// modality per request, with the wire item count; a zero count records
/// nothing, so the series exist only for modalities the deployment sees.
pub fn record_media_items(modality: MediaItemModality, count: u64) {
    if count == 0 {
        return;
    }
    metrics().media.items.add(
        count,
        &model_attrs_with(KeyValue::new("modality", modality.label())),
    );
}

/// Record one media item's encoded size. Call once per wire item, before any
/// decode.
pub fn record_media_item_size(modality: MediaItemModality, bytes: u64) {
    #[allow(clippy::cast_precision_loss)] // Byte counts are far below 2^53.
    metrics().media.item_size.record(
        bytes as f64,
        &model_attrs_with(KeyValue::new("modality", modality.label())),
    );
}

/// Record how many media items one request carried. Call once per
/// media-bearing request, *before* the per-request cap is enforced, so an
/// over-cap request lands in the distribution instead of vanishing from it.
pub fn record_media_items_per_request(items: u64) {
    metrics()
        .media
        .items_per_request
        .record(items, model_attrs());
}

/// Record one image item's decode-and-preprocess time (ms).
pub fn record_media_image_prepare_time(ms: f64) {
    metrics().media.image_prepare_time.record(ms, model_attrs());
}

/// Record one video item's decode-and-preprocess time (ms).
pub fn record_media_video_prepare_time(ms: f64) {
    metrics().media.video_prepare_time.record(ms, model_attrs());
}

/// Record one request's whole media preprocess job (ms), measured on the pool
/// worker that ran it, tagged with the request's input modality so it
/// subtracts against `max.request.prefill_wait{modality=...}`.
pub fn record_media_request_preprocess_time(ms: f64, modality: RequestModality) {
    metrics().media.request_preprocess_time.record(
        ms,
        &model_attrs_with(KeyValue::new("modality", modality.label())),
    );
}

/// Record how long a media preprocess job waited for a pool worker (ms),
/// tagged with the request's input modality. Call from the worker, before
/// checking whether the client is still there, so the longest waits are the
/// ones that are counted.
pub fn record_media_queue_wait(ms: f64, modality: RequestModality) {
    metrics().media.queue_wait.record(
        ms,
        &model_attrs_with(KeyValue::new("modality", modality.label())),
    );
}

/// Record a queued media job skipped unrun because its client had gone.
pub fn record_media_queue_abandoned() {
    metrics().media.queue_abandoned.add(1, model_attrs());
}

/// Publish the media preprocess pool's worker count. Call once at pool
/// construction, passing 0 when the pool failed to build and preprocessing
/// runs on the tokio blocking pool instead.
pub fn record_media_pool_threads(threads: u64) {
    metrics().media.pool_threads.record(threads, model_attrs());
}

/// Count a request rejected by media ingestion, by stable reason.
pub fn record_media_ingest_error(reason: MediaIngestErrorReason) {
    metrics().media.ingest_error_count.add(
        1,
        &model_attrs_with(KeyValue::new("reason", reason.label())),
    );
}

/// Count one image item that named a disaggregated encoder, by outcome.
pub fn record_media_encoder_pull(outcome: EncoderPullOutcome) {
    metrics().media.encoder_pulls.add(
        1,
        &model_attrs_with(KeyValue::new("outcome", outcome.label())),
    );
}

/// Publish whether this engine serves images only from the encoder pool.
/// Call once, when its media path is built.
pub fn record_media_encoder_pulls_required(required: bool) {
    metrics()
        .media
        .encoder_pulls_required
        .record(u64::from(required), model_attrs());
}

/// Count an image an encoder-only engine refused at prefill admission
/// because it still needed the vision tower.
pub fn record_vision_unavailable() {
    metrics().media.vision_unavailable.add(1, model_attrs());
}

/// One encoder-pull landing's bytes, as [`record_media_encoder_landing`]
/// publishes them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncoderLanding {
    pub capacity: u64,
    /// Every byte handed out, including the spans counted below.
    pub in_use: u64,
    /// Spans of READs past their deadline that may still be written.
    pub quarantined: u64,
    /// Spans of failed READs, reserved for the life of the process.
    pub kept_failed: u64,
    /// The longest free run: the largest READ that can land now.
    pub largest_free: u64,
}

/// Publish one encoder-pull landing's bytes; `memory` is `host` or `gpu`.
pub fn record_media_encoder_landing(memory: &'static str, landing: &EncoderLanding) {
    for (state, bytes) in [
        ("capacity", landing.capacity),
        ("in_use", landing.in_use),
        ("quarantined", landing.quarantined),
        ("kept_failed", landing.kept_failed),
        ("largest_free", landing.largest_free),
    ] {
        let mut attrs = model_attrs_with(KeyValue::new("memory", memory));
        attrs.push(KeyValue::new("state", state));
        metrics().media.encoder_landing.record(bytes, &attrs);
    }
}

/// Count the landing bytes of a READ that stayed pending past its quarantine
/// and then ended: its span is lost for good. `memory` is `host` or `gpu`.
pub fn record_media_encoder_landing_leaked(memory: &'static str, bytes: u64) {
    metrics()
        .media
        .encoder_landing_leaked
        .add(bytes, &model_attrs_with(KeyValue::new("memory", memory)));
}

/// Record the size of a READ no free landing run was long enough for, by the
/// `memory` (`host` or `gpu`) it tried first.
#[allow(clippy::cast_precision_loss, reason = "a histogram sample")]
pub fn record_media_encoder_landing_refused(memory: &'static str, bytes: usize) {
    metrics().media.encoder_landing_refused_size.record(
        bytes as f64,
        &model_attrs_with(KeyValue::new("memory", memory)),
    );
}

/// Record the time to copy one completed READ's rows out of the host landing.
pub fn record_media_encoder_landing_copy_out(ms: f64) {
    metrics()
        .media
        .encoder_landing_copy_out_time
        .record(ms, model_attrs());
}

/// Record the wall time of one pull that returned usable rows, by the
/// transport its bytes took (`tcp`, `rdma` or `rdma_gpu`).
pub fn record_media_encoder_pull_time(ms: f64, transport: &'static str) {
    metrics()
        .media
        .encoder_pull_time
        .record(ms, &model_attrs_with(KeyValue::new("transport", transport)));
}

/// Publish the vision compat digest this engine requires of encoder rows.
/// Call once, when encoder pulls are configured.
pub fn record_media_encoder_compat(digest: &[u8; 32]) {
    use std::fmt::Write as _;

    let hex = digest.iter().fold(String::new(), |mut hex, b| {
        let _ = write!(hex, "{b:02x}");
        hex
    });
    metrics()
        .media
        .encoder_compat_info
        .record(1, &model_attrs_with(KeyValue::new("digest", hex)));
}

/// Count a request whose media the gRPC surface refused before ingestion, by
/// stable reason.
pub fn record_media_ingress_reject(reason: MediaIngressRejectReason) {
    metrics().media.ingress_reject_count.add(
        1,
        &model_attrs_with(KeyValue::new("reason", reason.label())),
    );
}

/// Record one decoded image's codec cost against its format: one increment of
/// `max.media.image_decodes` and `decode_ms` added to
/// `max.media.image_decode_ms`. Emitted as a pair from one call so the two
/// series cannot drift apart; their quotient is the per-image mean and either
/// is usable alone.
pub fn record_media_image_decode(format: MediaImageFormat, decode_ms: f64) {
    let m = &metrics().media;
    let attrs = model_attrs_with(KeyValue::new("format", format.label()));
    m.image_decodes.add(1, &attrs);
    m.image_decode_ms.add(decode_ms, &attrs);
}

/// Add the bytes the host/disk tier moved since the last call.
pub fn record_host_tier_transfer_bytes(h2d: u64, d2h: u64, disk_read: u64, disk_write: u64) {
    let cache = &metrics().cache;
    cache.h2d_bytes_copied.add(h2d, &[]);
    cache.d2h_bytes_copied.add(d2h, &[]);
    cache.disk_bytes_read.add(disk_read, &[]);
    cache.disk_bytes_written.add(disk_write, &[]);
}

/// Sample KV-cache occupancy to the global registry. Call once per constructed
/// batch with the used and total page counts and the used-percent.
pub fn record_kv_cache_usage(used_blocks: u64, total_blocks: u64, used_pct: f64) {
    let m = &metrics().cache;
    m.num_used_blocks.record(used_blocks, &[]);
    m.num_total_blocks.record(total_blocks, &[]);
    m.used_kv_pct.record(used_pct, &[]);
}

/// One KV leaf's page counts for [`record_kv_pool`].
#[derive(Debug, Clone, Copy)]
pub struct KvLeafSample<'a> {
    pub name: &'a str,
    pub pristine: u64,
    pub active: u64,
    pub evictable: u64,
    pub huge_pages: u64,
    pub evictable_huge_blocks: u64,
    /// Small-block slots in the leaf's active huge blocks (at least one active
    /// page).
    pub small_blocks_in_active_huge_blocks: u64,
}

impl KvLeafSample<'_> {
    /// Active pages over the slots of the active huge blocks
    /// (`max.kv.leaf_active_density`). No active huge block means no active
    /// page: 0, so the gauge reads 0 through an idle gap rather than keeping
    /// the last density.
    #[must_use]
    #[allow(clippy::cast_precision_loss)] // A ratio of page counts.
    pub fn active_density(&self) -> f64 {
        if self.small_blocks_in_active_huge_blocks == 0 {
            return 0.0;
        }
        self.active as f64 / self.small_blocks_in_active_huge_blocks as f64
    }
}

/// A sample of the unified KV pool for [`record_kv_pool`].
#[derive(Debug, Clone, Copy)]
pub struct KvPoolSample<'a> {
    pub pool_bytes: u64,
    pub pristine: u64,
    pub evictable: u64,
    pub typed: u64,
    pub typed_not_full: u64,
    pub fragmentation: f64,
    pub missing_free_huge_blocks: u64,
    pub seated: u64,
    pub leaves: &'a [KvLeafSample<'a>],
}

/// One DP replica's sparse-offload (Hybrid `HiSparse`) sample for
/// [`record_hisparse`]: the gauges as read, and the reclaim counters as
/// deltas since the previous read.
#[derive(Debug, Clone, Copy, Default)]
pub struct KvSparseSample {
    pub host_pages_in_use: u64,
    pub mirrored_pages: u64,
    pub hot_regions: u64,
    pub reclaim_calls: u64,
    pub released_pages: u64,
    pub mirror_bytes: u64,
}

/// Set sparse-offload `replica`'s gauges and count its reclaims
/// (`max.kv.hisparse_*`), sampled with the KV occupancy gauges.
pub fn record_hisparse(replica: usize, s: &KvSparseSample) {
    let m = &metrics().cache;
    let attrs = [KeyValue::new("replica", replica.to_string())];
    m.kv_hisparse_host_pages_in_use
        .record(s.host_pages_in_use, &attrs);
    m.kv_hisparse_mirrored_pages
        .record(s.mirrored_pages, &attrs);
    m.kv_hisparse_hot_regions.record(s.hot_regions, &attrs);
    m.kv_hisparse_reclaim_calls.add(s.reclaim_calls, &attrs);
    m.kv_hisparse_released_pages.add(s.released_pages, &attrs);
    m.kv_hisparse_mirror_bytes.add(s.mirror_bytes, &attrs);
}

/// Sample the unified KV pool's gauges (`max.kv.*`): bytes, huge pages by
/// state, little pages per leaf, fragmentation and seats.
pub fn record_kv_pool(s: &KvPoolSample<'_>) {
    let m = &metrics().cache;
    m.kv_pool_bytes.record(s.pool_bytes, &[]);
    for (state, n) in [
        ("pristine", s.pristine),
        ("evictable", s.evictable),
        ("active", s.typed.saturating_sub(s.evictable)),
        ("typed", s.typed),
        ("typed_not_full", s.typed_not_full),
    ] {
        m.kv_huge_pages.record(n, &[KeyValue::new("state", state)]);
    }
    m.kv_fragmentation.record(s.fragmentation, &[]);
    m.kv_missing_free_huge_blocks
        .record(s.missing_free_huge_blocks, &[]);
    m.kv_seated.record(s.seated, &[]);
    for l in s.leaves {
        let leaf = || KeyValue::new("leaf", l.name.to_owned());
        for (state, n) in [
            ("pristine", l.pristine),
            ("active", l.active),
            ("evictable", l.evictable),
        ] {
            m.kv_leaf_pages
                .record(n, &[leaf(), KeyValue::new("state", state)]);
        }
        m.kv_leaf_huge_pages.record(l.huge_pages, &[leaf()]);
        m.kv_leaf_evictable_huge_blocks
            .record(l.evictable_huge_blocks, &[leaf()]);
        m.kv_leaf_active_density
            .record(l.active_density(), &[leaf()]);
    }
}

/// Sample the joint KV-pool pressure one replica's relief valve reads
/// (`max.kv.pressure`), in percent: how much of the pool's headroom is gone
/// as MAX's `pressure_pct` measures it. Sampled while the valve is armed.
pub fn record_kv_pressure(replica: usize, pct: f64) {
    metrics()
        .cache
        .kv_pressure
        .record(pct, &[KeyValue::new("replica", replica.to_string())]);
}

/// Add `n` evictions of `leaf`'s pages from `bucket` (`max.kv.evictions`).
pub fn add_kv_leaf_evictions(leaf: &str, bucket: &str, n: u64) {
    metrics().cache.kv_evictions.add(
        n,
        &[
            KeyValue::new("leaf", leaf.to_owned()),
            KeyValue::new("bucket", bucket.to_owned()),
        ],
    );
}

/// Add `n` huge pages retyped `from` a leaf (`"none"` for an empty one) `to`
/// another (`max.kv.retypes`).
pub fn add_kv_retypes(from: &str, to: &str, n: u64) {
    metrics().cache.kv_retypes.add(
        n,
        &[
            KeyValue::new("from", from.to_owned()),
            KeyValue::new("to", to.to_owned()),
        ],
    );
}

/// Add `n` prompt tokens served from `source` (`local`, `peer` or `tier`).
pub fn add_kv_prefix_hit_tokens(source: &str, n: u64) {
    metrics()
        .cache
        .kv_prefix_hit_tokens
        .add(n, &[KeyValue::new("source", source.to_owned())]);
}

/// Add pages and bytes copied between DP replicas
/// (`max.kv.cross_replica_pages_copied`, `max.kv.cross_replica_bytes_copied`).
pub fn add_kv_cross_replica_copy(pages: u64, bytes: u64) {
    let cache = &metrics().cache;
    cache.kv_cross_replica_pages_copied.add(pages, &[]);
    cache.kv_cross_replica_bytes_copied.add(bytes, &[]);
}

/// Add `n` occurrences of a unified KV pool event (`max.kv.events`).
pub fn add_kv_event(event: &str, n: u64) {
    metrics()
        .cache
        .kv_events
        .add(n, &[KeyValue::new("event", event.to_owned())]);
}

/// One interval of the peer write-back counters (`max.dkv.peer_writeback_*`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PeerWritebackSample {
    pub blocks: u64,
    pub blocks_evicted: u64,
    pub blocks_dropped: u64,
    pub hold_expired: u64,
    pub held_offloads: u64,
    /// How long the `held_offloads` were held, in milliseconds.
    pub held_ms: f64,
}

/// Add one interval of the peer write-back counters, and the mean hold of the
/// saves it released.
pub fn add_dkv_peer_writeback(sample: &PeerWritebackSample) {
    let cache = &metrics().cache;
    cache.dkv_peer_writeback_blocks.add(sample.blocks, &[]);
    cache
        .dkv_peer_writeback_blocks_evicted
        .add(sample.blocks_evicted, &[]);
    cache
        .dkv_peer_writeback_blocks_dropped
        .add(sample.blocks_dropped, &[]);
    cache
        .dkv_peer_writeback_hold_expired
        .add(sample.hold_expired, &[]);
    cache
        .dkv_peer_writeback_held_offloads
        .add(sample.held_offloads, &[]);
    if sample.held_offloads > 0 {
        #[allow(clippy::cast_precision_loss)]
        let mean = sample.held_ms / sample.held_offloads as f64;
        cache.dkv_peer_writeback_hold_latency_ms.record(mean, &[]);
    }
}

/// Add `n` bytes posted to the external tier by `op` (`save` or `load`).
pub fn add_kv_tier_bytes(op: &str, n: u64) {
    metrics()
        .cache
        .kv_tier_bytes
        .add(n, &[KeyValue::new("op", op.to_owned())]);
}

/// Sample one allocation class's KV occupancy to the global registry.
///
/// Hybrid models (windowed + full attention) size their classes independently,
/// and `used_kv_pct` — the max across classes — says one of them is saturating
/// without saying which.
pub fn record_kv_class_usage(class: usize, used_blocks: u64, total_blocks: u64) {
    let m = &metrics().cache;
    let attrs = [KeyValue::new("class", class.to_string())];
    m.class_used_blocks.record(used_blocks, &attrs);
    m.class_total_blocks.record(total_blocks, &attrs);
}

/// Add one allocation class's default-priority committed-page eviction delta.
pub fn record_default_bucket_evictions(class: usize, evictions: u64) {
    metrics()
        .cache
        .default_bucket_evictions
        .add(evictions, &[KeyValue::new("class", class.to_string())]);
}

/// Record one newly-admitted prefill request's prefix-cache outcome to the
/// global registry: `tiers` of `total_tokens` looked up were cached, tagged with
/// the tier that served each.
/// Splits into the hit/miss counters and the per-request hit-rate
/// distribution.
///
/// Every hit point carries a `tier` attribute, so the tiers sum to the
/// counter's untagged total and a query that does not group by `tier` reads
/// exactly what it read before the attribute existed. Misses are untagged: a
/// missed token was served by no tier.
#[allow(clippy::cast_precision_loss)] // Token counts for a hit-rate percentage.
pub fn record_prefix_cache_admission(tiers: PrefixTierTokens, total_tokens: u64) {
    let m = &metrics().cache;
    let hit_tokens = tiers.total();
    for (tier, tokens) in tiers.per_tier() {
        // `g0` always fires, even at zero, so the counter exists from the
        // first admission: before the `tier` attribute a full miss recorded
        // `0` and an ungrouped query read `0` rather than no-data. The other
        // tiers are skipped when empty, so a deployment with no external
        // tier never mints idle g1/g2/external series.
        if tokens > 0 || tier == CacheTier::G0 {
            m.hits.add(tokens, &[KeyValue::new("tier", tier.label())]);
        }
    }
    m.misses.add(total_tokens.saturating_sub(hit_tokens), &[]);
    if total_tokens > 0 {
        m.hit_rate
            .record(hit_tokens as f64 / total_tokens as f64 * 100.0, &[]);
    }
}

/// Records one request's resident prefix coverage at initial admission.
/// Later chunks and recomputation must not call this again for that request.
#[allow(clippy::cast_precision_loss)] // Prompt lengths are well below 2^52.
pub fn record_request_prefix_coverage(cached_tokens: usize, prompt_tokens: usize) {
    if prompt_tokens > 0 {
        metrics().cache.request_prefix_coverage.record(
            cached_tokens as f64 / prompt_tokens as f64 * 100.0,
            model_attrs(),
        );
    }
}

fn as_u64(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// Record one KV extend-OOM / claim-recycle event to the global registry. Call
/// beside the matching `engine::kv_preempt` log line so the two cannot drift.
pub fn record_extend_oom(reason: KvPreemptReason, kind: VictimKind) {
    metrics().cache.extend_oom.add(
        1,
        &[
            KeyValue::new("reason", reason.label()),
            KeyValue::new("victim_kind", kind.label()),
        ],
    );
}

/// Count one change P hold or escalation.
pub fn record_kv_hold(outcome: KvHoldOutcome) {
    metrics()
        .cache
        .kv_holds
        .add(1, &[KeyValue::new("outcome", outcome.label())]);
}

/// Record the victims one extend failure (or failure episode) took.
pub fn record_kv_preemption_victims(victims: usize) {
    metrics()
        .cache
        .kv_preemption_victims
        .record(as_u64(victims), &[]);
}

/// Record how long a recompute-preempted row waited before it left the
/// prefill queue, and how it left.
pub fn record_recompute_wait(outcome: RecomputeWaitOutcome, wait: Duration) {
    metrics().cache.recompute_wait_ms.record(
        wait.as_secs_f64() * 1000.0,
        &[KeyValue::new("outcome", outcome.label())],
    );
}

/// Count the `tokens` a recompute preemption will prefill again.
pub fn record_recompute_tokens(kind: RequestOrigin, tokens: usize) {
    metrics()
        .cache
        .recompute_tokens
        .add(as_u64(tokens), &[KeyValue::new("kind", kind.label())]);
}

/// Count a client cancel of a request that had delivered no token.
pub fn record_cancelled_before_first_token(origin: RequestOrigin) {
    metrics().request.cancelled_before_first_token.add(
        1,
        &model_attrs_with(KeyValue::new("origin", origin.label())),
    );
}

/// Report which extend-OOM path the scheduler runs. Call once at startup,
/// after [`set_model`].
pub fn record_extend_oom_legacy(legacy: bool) {
    metrics()
        .cache
        .extend_oom_legacy
        .record(u64::from(legacy), model_attrs());
}

/// Report the extend-OOM fault-injection rate in effect, 0 when off.
pub fn record_fault_injection_ppm(ppm: u32) {
    metrics()
        .cache
        .fault_injection_ppm
        .record(u64::from(ppm), model_attrs());
}

/// Count one extend attempt fault injection failed.
pub fn record_fault_injection() {
    metrics().cache.fault_injections.add(1, &[]);
}

/// Count `pages` pages the page-lifetime audit pinned for one launch.
pub fn record_kv_page_audit_pins(pages: u64) {
    metrics().cache.kv_page_audit_pins.add(pages, &[]);
}

/// Count one pinned page the page-lifetime audit saw freed or handed out.
pub fn record_kv_page_audit_violation() {
    metrics().cache.kv_page_audit_violations.add(1, &[]);
}

/// Count `pages` KV pages a release disposed of along `path`.
pub fn record_kv_release(path: KvReleasePath, pages: usize) {
    metrics()
        .cache
        .kv_release
        .add(as_u64(pages), &[KeyValue::new("path", path.label())]);
}

/// Record one fresh prefill held back this step by prefix-aware admission.
pub fn record_prefix_defer(reason: PrefixDeferReason) {
    metrics()
        .cache
        .prefix_defer
        .add(1, &[KeyValue::new("reason", reason.label())]);
}

/// Record the claim of a request that had been deferred: the prompt tokens it
/// then served from the cache, and how many steps it waited.
pub fn record_prefix_defer_claim(saved_tokens: usize, wait_steps: u32) {
    let m = &metrics().cache;
    m.prefix_defer_saved_tokens.add(as_u64(saved_tokens), &[]);
    m.prefix_defer_wait_steps.record(u64::from(wait_steps), &[]);
}

/// How many KV exports hold pages for a reader right now.
pub fn record_disagg_export_leases(held: u64) {
    metrics().disagg.export_leases.record(held, model_attrs());
}

/// How many pipeline seats only wait for their stages to release pages.
pub fn record_pipeline_held_seats(held: u64) {
    metrics()
        .disagg
        .pipeline_held_seats
        .record(held, model_attrs());
}

/// Sets the pipeline coordinator's admission-backlog gauges.
pub fn record_pipeline_backlog(backlog: &PipelineBacklog) {
    let disagg = &metrics().disagg;
    let attrs = model_attrs();
    disagg
        .pipeline_active_seats
        .record(backlog.active_seats, attrs);
    disagg
        .pipeline_active_seat_cap
        .record(backlog.active_seat_cap, attrs);
    disagg
        .pipeline_queued_requests
        .record(backlog.queued_requests, attrs);
    disagg
        .pipeline_queued_tokens
        .record(backlog.queued_tokens, attrs);
    disagg
        .pipeline_queued_uncached_tokens
        .record(backlog.queued_uncached_tokens, attrs);
    disagg
        .pipeline_queued_oldest_age_ms
        .record(backlog.queued_oldest_age.as_secs_f64() * 1e3, attrs);
    disagg
        .pipeline_undispatched_seats
        .record(backlog.undispatched_seats, attrs);
    disagg.pipeline_drain_rate.record(backlog.drain_rate, attrs);
    disagg
        .pipeline_saturated_drain_rate
        .record(backlog.saturated_drain_rate, attrs);
    disagg
        .pipeline_tickets_in_flight
        .record(backlog.tickets_in_flight, attrs);
}

/// Counts a pipeline stage's leaf lookups of a decoder's dKV share, by whether
/// the share answered them.
pub fn record_pipeline_decoder_share_lookups(answered: u64, unanswered: u64) {
    let lookups = &metrics().disagg.pipeline_decoder_share_lookups;
    for (outcome, n) in [("answered", answered), ("unanswered", unanswered)] {
        if n > 0 {
            lookups.add(n, &[KeyValue::new("outcome", outcome)]);
        }
    }
}

/// Counts one seated pipeline request that lost `pages` prefix pages to
/// eviction while it waited.
pub fn record_pipeline_queued_eviction(pages: u64) {
    let disagg = &metrics().disagg;
    disagg
        .pipeline_queued_evicted_pages
        .add(pages, model_attrs());
    disagg
        .pipeline_queued_evicted_requests
        .add(1, model_attrs());
}

/// Records a pipeline request's predicted load delay, and whether it joined
/// the waiting list or was refused on it.
pub fn record_pipeline_predicted_load_delay(delay: Duration, outcome: PipelinePredictionOutcome) {
    metrics().disagg.pipeline_predicted_load_delay_ms.record(
        delay.as_secs_f64() * 1e3,
        &model_attrs_with(KeyValue::new("outcome", outcome.label())),
    );
}

/// Records a pipeline request's realized load delay, from its arrival to its
/// first dispatch.
pub fn record_pipeline_load_delay(delay: Duration) {
    metrics()
        .disagg
        .pipeline_load_delay_ms
        .record(delay.as_secs_f64() * 1e3, model_attrs());
}

/// Counts a pipeline request's uncached prompt tokens past its
/// device-resident prefix (`device`) and once its dKV lookup answered
/// (`joint`).
pub fn record_pipeline_lookup_uncached_tokens(device: u64, joint: u64) {
    let counter = &metrics().disagg.pipeline_lookup_uncached_tokens;
    counter.add(device, &model_attrs_with(KeyValue::new("price", "device")));
    counter.add(joint, &model_attrs_with(KeyValue::new("price", "joint")));
}

/// Records how long a pipeline request waited for its prefix to load from the
/// stages' dKV tiers.
pub fn record_pipeline_prefix_load_wait(wait: Duration) {
    metrics()
        .disagg
        .pipeline_prefix_load_wait_ms
        .record(wait.as_secs_f64() * 1e3, model_attrs());
}

/// A PP dKV tier round the coordinator timed, for
/// [`record_pipeline_tier_round`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineTierRound {
    /// A lookup sent to every stage until the last answer.
    Lookup,
    /// A load posted to every stage until the last acceptance.
    Load,
    /// A load posted until a poll round reports it terminal on every stage.
    LoadSettle,
}

/// Records how long one PP dKV tier round took.
pub fn record_pipeline_tier_round(round: PipelineTierRound, elapsed: Duration) {
    let disagg = &metrics().disagg;
    let histogram = match round {
        PipelineTierRound::Lookup => &disagg.pipeline_tier_lookup_round_ms,
        PipelineTierRound::Load => &disagg.pipeline_tier_load_round_ms,
        PipelineTierRound::LoadSettle => &disagg.pipeline_tier_load_settle_ms,
    };
    histogram.record(elapsed.as_secs_f64() * 1e3, model_attrs());
}

/// Counts the leaf pages one PP dKV lookup asked about, how many every stage
/// held (`joint`), how many the stage holding the most held (`best_stage`),
/// and per stage what it held, or `None` for a stage that did not answer.
pub fn record_pipeline_tier_lookup_pages(
    asked: u64,
    joint: u64,
    best_stage: u64,
    stages: &[Option<u64>],
) {
    let disagg = &metrics().disagg;
    for (price, n) in [
        ("asked", asked),
        ("joint", joint),
        ("best_stage", best_stage),
    ] {
        disagg
            .pipeline_tier_lookup_pages
            .add(n, &model_attrs_with(KeyValue::new("price", price)));
    }
    for (stage, held) in stages.iter().enumerate() {
        let (answer, n) = match held {
            Some(held) => ("held", *held),
            None => ("unanswered", asked),
        };
        let mut attrs = model_attrs_with(KeyValue::new("answer", answer));
        attrs.push(KeyValue::new("stage", stage.to_string()));
        disagg.pipeline_tier_lookup_stage_pages.add(n, &attrs);
    }
}

/// Counts the leaf pages of one PP dKV load posted to every stage.
pub fn record_pipeline_tier_load_pages(pages: u64) {
    metrics()
        .disagg
        .pipeline_tier_load_pages
        .add(pages, model_attrs());
}

/// Counts what `stage` reported of one PP dKV load of `pages` leaf pages: the
/// `landed` ones, and the rest as short.
pub fn record_pipeline_tier_load_stage_pages(stage: usize, pages: u64, landed: u64) {
    let disagg = &metrics().disagg;
    for (outcome, n) in [("landed", landed), ("short", pages.saturating_sub(landed))] {
        let mut attrs = model_attrs_with(KeyValue::new("outcome", outcome));
        attrs.push(KeyValue::new("stage", stage.to_string()));
        disagg.pipeline_tier_load_stage_pages.add(n, &attrs);
    }
}

/// Records whether a PP coordinator has paused staging dKV saves.
pub fn record_pipeline_tier_saves_paused(paused: bool) {
    metrics()
        .disagg
        .pipeline_tier_saves_paused
        .record(u64::from(paused), model_attrs());
}

/// Counts one pipeline request refused for capacity.
pub fn record_pipeline_admission_refusal(reason: PipelineRefusal) {
    metrics().disagg.pipeline_admission_refusals.add(
        1,
        &model_attrs_with(KeyValue::new("reason", reason.label())),
    );
}

/// Records one pipeline export's prompt readiness, before handle creation.
/// Execution is absent when readiness required no forward dispatch.
pub fn record_pipeline_prefill_ready(ttft: Duration, execution: Option<Duration>) {
    let disagg = &metrics().disagg;
    let attrs = model_attrs();
    disagg
        .pipeline_prefill_ttft_ms
        .record(ttft.as_secs_f64() * 1000.0, attrs);
    if let Some(execution) = execution {
        disagg
            .pipeline_prefill_execution_ms
            .record(execution.as_secs_f64() * 1000.0, attrs);
    }
}

/// Count one settled export lease, tagged by how it settled.
pub fn record_disagg_export_outcome(outcome: &'static str) {
    metrics()
        .disagg
        .export_outcomes
        .add(1, &model_attrs_with(KeyValue::new("outcome", outcome)));
}

/// Count one finished import: `landed`, or the failure label.
pub fn record_disagg_import_outcome(outcome: &'static str) {
    metrics()
        .disagg
        .import_outcomes
        .add(1, &model_attrs_with(KeyValue::new("outcome", outcome)));
}

/// Record a landed import's bytes and how long its reads took.
pub fn record_disagg_import_read(bytes: u64, read_ms: f64) {
    let disagg = &metrics().disagg;
    disagg.import_bytes.add(bytes, model_attrs());
    disagg.import_read_ms.record(read_ms, model_attrs());
}

/// Count transferred and reused prompt tokens on a landed import.
pub fn record_disagg_import_tokens(imported: usize, reused: usize) {
    let disagg = &metrics().disagg;
    disagg.import_tokens.add(imported as u64, model_attrs());
    disagg
        .import_reused_tokens
        .add(reused as u64, model_attrs());
}

/// Count a started import's prefix-reuse decision.
pub fn record_disagg_import_reuse_decision(reason: &'static str) {
    metrics()
        .disagg
        .import_reuse_decisions
        .add(1, &model_attrs_with(KeyValue::new("reason", reason)));
}

/// Count one import start attempt that `check` refused on `replica` (`None`
/// when the attempt was never made on one).
pub fn record_disagg_import_refusal(replica: Option<u32>, check: &'static str) {
    let replica = match replica {
        Some(r) => KeyValue::new("replica", r.to_string()),
        None => KeyValue::new("replica", "none"),
    };
    let mut attrs = model_attrs_with(replica);
    attrs.push(KeyValue::new("check", check));
    metrics().disagg.import_refusals.add(1, &attrs);
}

/// Count one import that waited out the admission wait, held last by `cause`.
pub fn record_disagg_import_expiry(cause: &'static str) {
    metrics()
        .disagg
        .import_expiries
        .add(1, &model_attrs_with(KeyValue::new("cause", cause)));
}

/// Record how long an import waited before its reads were posted.
pub fn record_disagg_import_queue_wait(wait_ms: f64) {
    metrics()
        .disagg
        .import_queue_wait_ms
        .record(wait_ms, model_attrs());
}

/// Record how long a landed import took from starting to landing.
pub fn record_disagg_import_land(land_ms: f64) {
    metrics()
        .disagg
        .import_land_ms
        .record(land_ms, model_attrs());
}

/// Record one device read's wait in a post worker's queue, its post time and
/// its descriptor count, under its traffic `class` (`kv` or `media`).
pub fn record_disagg_post(class: &'static str, queue_wait_ms: f64, post_ms: f64, descs: usize) {
    let disagg = &metrics().disagg;
    let attrs = model_attrs_with(KeyValue::new("class", class));
    disagg.post_queue_wait_ms.record(queue_wait_ms, &attrs);
    disagg.post_ms.record(post_ms, &attrs);
    #[allow(clippy::cast_precision_loss)] // descriptor counts stay far below 2^52
    disagg.post_descs.record(descs as f64, &attrs);
}

/// Set how many reads wait in `device`'s post queue.
pub fn record_disagg_post_queue_depth(device: usize, depth: u64) {
    metrics().disagg.post_queue_depth.record(
        depth,
        &model_attrs_with(KeyValue::new("device", device.to_string())),
    );
}

/// Record how long attaching an exporter took, whether it was warm, and its
/// traffic `class` (`kv` or `media`).
pub fn record_disagg_peer_attach(class: &'static str, attach_ms: f64, warm: bool) {
    let mut attrs = model_attrs_with(KeyValue::new("warm", warm));
    attrs.push(KeyValue::new("class", class));
    metrics().disagg.peer_attach_ms.record(attach_ms, &attrs);
}

/// Record a minted handle's size.
pub fn record_disagg_handle_bytes(bytes: usize) {
    #[allow(clippy::cast_precision_loss)] // handles are at most 1 MiB
    metrics()
        .disagg
        .handle_bytes
        .record(bytes as f64, model_attrs());
}

/// Count one decoder answer to an import reservation, at the site that
/// decided it.
pub fn record_disagg_reservation_outcome(outcome: ReservationOutcome) {
    metrics().disagg.reservation_outcomes.add(
        1,
        &model_attrs_with(KeyValue::new("outcome", outcome.label())),
    );
}

/// Count one grant's end and record how long it lived, at the site that ended it.
pub fn record_disagg_grant_end(end: GrantEnd, lifetime: std::time::Duration) {
    let attrs = model_attrs_with(KeyValue::new("outcome", end.label()));
    let m = metrics();
    m.disagg.reservation_terminals.add(1, &attrs);
    m.disagg
        .reservation_lifetime_ms
        .record(lifetime.as_secs_f64() * 1e3, &attrs);
}

/// Set the engine-wide count of unconsumed grants and the age of the oldest.
pub fn record_disagg_unconsumed_grants(n: u64, oldest_age: std::time::Duration) {
    let m = metrics();
    m.disagg.unconsumed_grants.record(n, model_attrs());
    m.disagg
        .oldest_grant_age_ms
        .record(oldest_age.as_secs_f64() * 1e3, model_attrs());
}

/// Set one phase's pending-import count, prompt-token demand and oldest age.
pub fn record_disagg_pending_imports(
    phase: PendingImportPhase,
    n: u64,
    tokens: u64,
    oldest_age: std::time::Duration,
) {
    let m = metrics();
    let attrs = model_attrs_with(KeyValue::new("phase", phase.label()));
    m.disagg.pending_imports.record(n, &attrs);
    m.disagg.pending_import_tokens.record(tokens, &attrs);
    m.disagg
        .pending_import_oldest_age_ms
        .record(oldest_age.as_secs_f64() * 1e3, &attrs);
}

/// Set how many decode seats imports hold.
pub fn record_disagg_reserved_import_seats(n: u64) {
    metrics()
        .disagg
        .reserved_import_seats
        .record(n, model_attrs());
}

/// Set the pipeline coordinator's export-retention gauges. `stage_requests`
/// holds one count per stage, in stage order.
pub fn record_pipeline_export_retention(
    minting: u64,
    oldest_age: std::time::Duration,
    stage_requests: &[u64],
    held_tokens: u64,
) {
    let m = metrics();
    m.disagg
        .pipeline_minting_exports
        .record(minting, model_attrs());
    m.disagg
        .pipeline_held_oldest_age_ms
        .record(oldest_age.as_secs_f64() * 1e3, model_attrs());
    for (stage, &n) in stage_requests.iter().enumerate() {
        m.disagg.pipeline_held_stage_requests.record(
            n,
            &model_attrs_with(KeyValue::new("stage", stage.to_string())),
        );
    }
    m.disagg
        .pipeline_held_tokens
        .record(held_tokens, model_attrs());
}

/// Record how long a published export was held before its last stage released
/// it.
pub fn record_pipeline_export_hold(outcome: ExportHoldOutcome, held: std::time::Duration) {
    metrics().disagg.pipeline_export_hold_ms.record(
        held.as_secs_f64() * 1e3,
        &model_attrs_with(KeyValue::new("outcome", outcome.label())),
    );
}

/// Count one reservation a decoder refused before its scheduler saw it.
pub fn record_disagg_reservation_fast_refusal() {
    metrics()
        .disagg
        .reservation_fast_refusals
        .add(1, model_attrs());
}

/// Count `n` whole requests entering an import-role engine's scheduler.
pub fn record_disagg_served_whole_admitted(n: u64) {
    metrics().disagg.served_whole_admitted.add(n, model_attrs());
}

/// Whole prefills that `--disagg-whole-prefill-budget-tokens` turns away.
pub const WHOLE_PREFILL_SOURCES: [&str; 2] = ["served_whole", "import_fallback"];

/// Count one whole prefill shed over its budget; `source` is one of
/// [`WHOLE_PREFILL_SOURCES`].
pub fn record_disagg_whole_prefill_shed(source: &'static str) {
    metrics()
        .disagg
        .whole_prefill_shed
        .add(1, &model_attrs_with(KeyValue::new("source", source)));
}

/// Set how many unconsumed import reservations data-parallel `replica` holds.
pub fn record_disagg_live_reservations(replica: usize, n: u64) {
    metrics().disagg.live_reservations.record(
        n,
        &model_attrs_with(KeyValue::new("replica", replica.to_string())),
    );
}

/// Report the output-reserve mode decoder grants run under, and the
/// `startup_mode` label the engine started with. Call at startup, after
/// [`set_model`], and again whenever the runtime mode changes.
pub fn record_disagg_output_reserve_mode(incremental: bool, startup_mode: &'static str) {
    metrics().disagg.output_reserve_mode.record(
        u64::from(incremental),
        &model_attrs_with(KeyValue::new("startup_mode", startup_mode)),
    );
}

/// Set one of data-parallel `replica`'s per-class page gauges.
pub fn record_replica_kv_pages(gauge: ReplicaPageGauge, replica: usize, class: usize, pages: u64) {
    let m = &metrics().cache;
    let gauge = match gauge {
        ReplicaPageGauge::Used => &m.replica_used_blocks,
        ReplicaPageGauge::Budget => &m.replica_budget_pages,
        ReplicaPageGauge::ReservedUnwritten => &m.reserved_unwritten_pages,
    };
    gauge.record(
        pages,
        &[
            KeyValue::new("replica", replica.to_string()),
            KeyValue::new("class", class.to_string()),
        ],
    );
}

/// Count one prefill-only step that left runnable decode rows waiting.
pub fn record_decode_stall_step(cause: DecodeStallCause, paired: bool) {
    metrics().scheduler.add_decode_stall_steps(1, cause, paired);
}

/// Set how many queued rows `reason` held out of this tick's admission on
/// data-parallel `replica`.
pub fn record_admission_held(reason: AdmissionHeldReason, replica: usize, rows: u64) {
    metrics().scheduler.admission_held.record(
        rows,
        &[
            KeyValue::new("reason", reason.label()),
            KeyValue::new("replica", replica.to_string()),
        ],
    );
}

/// Register at zero every series the KV safety guards and the phase 0 baseline
/// read, for `replicas` data-parallel replicas of `classes` allocation classes.
/// The reservation series exist only on an engine that `imports`.
///
/// A counter has no series until its first increment, so a guard on a rare
/// event (`extend_oom_fatal`) would find nothing at all: Datadog reads a
/// missing series as no data, and a truncated scrape looks the same. Call once
/// at startup, after [`set_model`].
pub fn register_series_at_zero(replicas: usize, classes: usize, imports: bool) {
    let m = metrics();
    for phase in ClientDisconnectPhase::ALL {
        m.request
            .client_disconnect_cancellations
            .add(0, &[KeyValue::new("phase", phase.label())]);
    }
    if imports {
        for outcome in ReservationOutcome::ALL {
            m.disagg.reservation_outcomes.add(
                0,
                &model_attrs_with(KeyValue::new("outcome", outcome.label())),
            );
        }
        m.disagg.reservation_fast_refusals.add(0, model_attrs());
        m.disagg.served_whole_admitted.add(0, model_attrs());
        for source in WHOLE_PREFILL_SOURCES {
            m.disagg
                .whole_prefill_shed
                .add(0, &model_attrs_with(KeyValue::new("source", source)));
        }
        for end in GrantEnd::ALL {
            m.disagg
                .reservation_terminals
                .add(0, &model_attrs_with(KeyValue::new("outcome", end.label())));
        }
        record_disagg_unconsumed_grants(0, std::time::Duration::ZERO);
        for phase in PendingImportPhase::ALL {
            record_disagg_pending_imports(phase, 0, 0, std::time::Duration::ZERO);
        }
        record_disagg_reserved_import_seats(0);
    }
    for replica in 0..replicas {
        if imports {
            record_disagg_live_reservations(replica, 0);
        }
        for class in 0..classes {
            for gauge in ReplicaPageGauge::ALL {
                record_replica_kv_pages(gauge, replica, class, 0);
            }
        }
        for reason in AdmissionHeldReason::ALL {
            record_admission_held(reason, replica, 0);
        }
        record_hisparse(replica, &KvSparseSample::default());
    }
    for cause in DecodeStallCause::ALL {
        for paired in [false, true] {
            m.scheduler.add_decode_stall_steps(0, cause, paired);
        }
    }
    for reason in KvPreemptReason::ALL {
        for kind in VictimKind::ALL {
            m.cache.extend_oom.add(
                0,
                &[
                    KeyValue::new("reason", reason.label()),
                    KeyValue::new("victim_kind", kind.label()),
                ],
            );
        }
    }
    for outcome in KvHoldOutcome::ALL {
        m.cache
            .kv_holds
            .add(0, &[KeyValue::new("outcome", outcome.label())]);
    }
    for path in KvReleasePath::ALL {
        m.cache
            .kv_release
            .add(0, &[KeyValue::new("path", path.label())]);
    }
    m.cache.fault_injections.add(0, &[]);
    m.cache.kv_page_audit_pins.add(0, &[]);
    m.cache.kv_page_audit_violations.add(0, &[]);
    for origin in RequestOrigin::ALL {
        m.cache
            .recompute_tokens
            .add(0, &[KeyValue::new("kind", origin.label())]);
        m.request.cancelled_before_first_token.add(
            0,
            &model_attrs_with(KeyValue::new("origin", origin.label())),
        );
    }
    m.request.requests.add(0, model_attrs());
    for reason in RequestFinishReason::ALL {
        m.request
            .finishes
            .add(0, &[KeyValue::new("reason", reason.label())]);
    }
    for reason in StreamTerminationReason::ALL {
        m.request
            .stream_terminations
            .add(0, &[KeyValue::new("reason", reason.label())]);
    }
}

/// Record one non-normal stream termination to the global registry. Call at
/// the scheduler's delivery-failure and cancellation choke points (DISTINF-200).
pub fn record_stream_termination(reason: StreamTerminationReason) {
    metrics()
        .request
        .stream_terminations
        .add(1, &[KeyValue::new("reason", reason.label())]);
}

/// Record how one grammar-carrying request ended to the global registry. Call
/// exactly once per such request, at whichever path finishes it.
pub fn record_grammar_request_outcome(outcome: GrammarRequestOutcome) {
    metrics()
        .grammar
        .requests
        .add(1, &[KeyValue::new("outcome", outcome.label())]);
}

/// Record `rows` grammar masks installed to the global registry. Call once per
/// batch with the number of rows masked, not once per row.
pub fn record_grammar_masked_rows(rows: u64) {
    metrics().grammar.masked_rows.add(rows, &[]);
}

/// Record how long one grammar mask fill took. Safe from any thread: the mask
/// pool's workers record their own fills.
pub fn record_grammar_mask_fill(
    elapsed: Duration,
    position: GrammarFillPosition,
    size: GrammarSizeBucket,
) {
    metrics().grammar.mask_fill_ms.record(
        elapsed.as_secs_f64() * 1e3,
        &[
            KeyValue::new("position", position.label()),
            KeyValue::new("grammar_size", size.label()),
        ],
    );
}

/// Record how long one row's speculative window walk took, from its fork to
/// its last landed fill.
pub fn record_grammar_spec_walk(elapsed: Duration, size: GrammarSizeBucket, walk: GrammarWalkMode) {
    metrics().grammar.spec_walk_ms.record(
        elapsed.as_secs_f64() * 1e3,
        &[
            KeyValue::new("grammar_size", size.label()),
            KeyValue::new("walk", walk.label()),
        ],
    );
}

/// What one compile landing did to the grammar cache, for
/// `max.grammar.cache_eviction_count` and `max.grammar.cache_recompile_count`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GrammarCacheChurn {
    pub evicted_for_entries: u64,
    pub evicted_for_bytes: u64,
    /// The compile was of a grammar the cache had held as a template.
    pub recompiled: bool,
}

/// Record the evictions and recompile one compile landing caused.
pub fn record_grammar_cache_churn(churn: GrammarCacheChurn) {
    let m = &metrics().grammar;
    if churn.evicted_for_entries > 0 {
        m.cache_evictions.add(
            churn.evicted_for_entries,
            &[KeyValue::new("reason", "entries")],
        );
    }
    if churn.evicted_for_bytes > 0 {
        m.cache_evictions
            .add(churn.evicted_for_bytes, &[KeyValue::new("reason", "bytes")]);
    }
    if churn.recompiled {
        m.cache_recompiles.add(1, &[]);
    }
}

/// Record one grammar-enforcement failure to the global registry. Call beside
/// the `StreamError::GrammarEnforcementFailed` that ends the request, so the
/// termination counter and the stage/position breakdown cannot disagree.
pub fn record_grammar_enforcement_failure(
    stage: GrammarFailureStage,
    position: GrammarFailurePosition,
) {
    metrics().grammar.enforcement_failures.add(
        1,
        &[
            KeyValue::new("stage", stage.label()),
            KeyValue::new("position", position.label()),
        ],
    );
}

/// Record one request whose grammar never became enforceable to the global
/// registry. Call where the request is rejected, not where the compile fails:
/// a shared compile failure is charged to every request that asked for it.
pub fn record_grammar_compile_failure(class: GrammarCompileFailureClass) {
    metrics()
        .grammar
        .compile_failures
        .add(1, &[KeyValue::new("class", class.label())]);
}

/// A snapshot of the grammar cache for the `max.grammar.cache_*` and
/// `max.grammar.compile_queue` gauges.
#[derive(Debug, Clone, Copy, Default)]
pub struct GrammarCacheGauges {
    pub templates: u64,
    pub template_bytes: u64,
    pub handoffs: u64,
    pub handoff_bytes: u64,
    pub compiles_in_flight: u64,
    pub compiles_pending: u64,
}

/// Record the grammar cache's resident memory and compile backlog to the global
/// registry. Cheap enough to call once per engine-loop iteration.
pub fn record_grammar_cache_memory(memory: GrammarCacheGauges) {
    let m = &metrics().grammar;
    let kind = |k: &'static str| [KeyValue::new("kind", k)];
    m.cache_bytes
        .record(memory.template_bytes, &kind("template"));
    m.cache_bytes.record(memory.handoff_bytes, &kind("handoff"));
    m.cache_entries.record(memory.templates, &kind("template"));
    m.cache_entries.record(memory.handoffs, &kind("handoff"));
    let state = |s: &'static str| [KeyValue::new("state", s)];
    m.compile_queue
        .record(memory.compiles_in_flight, &state("in_flight"));
    m.compile_queue
        .record(memory.compiles_pending, &state("pending"));
}

/// Record a spec batch's mean accepted draft length (per row) to the global
/// registry. Call once per attempted spec decode batch from `advance`.
pub fn record_spec_acceptance_length(len: f64) {
    metrics().spec_decode.avg_acceptance_length.record(len, &[]);
}

/// Record the verify width one adaptive spec step ran. Call once per
/// constructed adaptive step.
pub fn record_spec_verify_width(width: usize) {
    metrics().spec_decode.verify_width.record(width as u64, &[]);
}

/// Record the width an adaptive verify step actually ran: the mean of the
/// graph's per-row verify lengths over the step's committed verify rows. Call
/// once per committed verify step whose result carries those lengths.
pub fn record_spec_executed_verify_width(width: f64) {
    metrics()
        .spec_decode
        .executed_verify_width
        .record(width, &[]);
}

/// Record one committed verify row's length, from the graph's per-row output.
/// Call once per committed verify row of a step whose result carries lengths.
pub fn record_spec_row_verify_length(len: u64) {
    metrics().spec_decode.row_verify_length.record(len, &[]);
}

/// Record one adaptive spec step whose width differs from the previous
/// step's. Call once per constructed adaptive step.
pub fn record_spec_width_switch() {
    metrics().spec_decode.width_switches.add(1, &[]);
}

/// Record one adaptive spec step a row with K drafts but no stored scores
/// kept at the widest width. Call once per such constructed step.
pub fn record_spec_unscored_choice() {
    metrics().spec_decode.unscored_choices.add(1, &[]);
}

/// Record the draft acceptance rate at `position` (percent of rows accepting
/// the draft there) to the global registry. Call once per position per
/// attempted spec decode batch from `advance`.
#[allow(clippy::cast_possible_wrap)] // Spec position is a small index.
pub fn record_spec_acceptance_rate_at_position(position: usize, rate_pct: f64) {
    metrics()
        .spec_decode
        .acceptance_rate_per_position
        .record(rate_pct, &[KeyValue::new("position", position as i64)]);
}

/// Record why a constructed batch was (in)eligible for speculative decode.
/// Call once per constructed batch from `construct_batch`.
pub fn record_spec_eligibility(reason: &'static str) {
    metrics()
        .spec_decode
        .eligibility
        .add(1, &[KeyValue::new("reason", reason)]);
}

/// Records the final plan once per successfully constructed batch.
pub fn record_spec_step_plan(plan: SpecStepKind) {
    metrics()
        .spec_decode
        .planned_steps
        .add(1, &[KeyValue::new("plan", plan.label())]);
}

/// Record what percent of a decode batch's rows sample non-greedily. Call once
/// per constructed decode batch from `construct_batch`.
pub fn record_spec_nongreedy_rows_pct(pct: f64) {
    metrics().spec_decode.nongreedy_rows_pct.record(pct, &[]);
}

/// Record what percent of a decode batch's rows are enforcing a grammar. Call
/// once per constructed decode batch from `construct_batch`.
pub fn record_spec_enforcing_rows_pct(pct: f64) {
    metrics().spec_decode.enforcing_rows_pct.record(pct, &[]);
}

/// Records how many real decode rows the store held (`hit`) and did not
/// (`miss`). A missed row is restored as zeros, which the accept test reads as
/// "no proposal", so the row cannot contribute a drafted token.
/// Call once per restore from the store.
pub fn record_spec_store_rows(hit: u64, miss: u64) {
    for (outcome, n) in [("hit", hit), ("miss", miss)] {
        if n > 0 {
            (metrics().spec_decode.store_rows).add(n, &[KeyValue::new("outcome", outcome)]);
        }
    }
}

/// Records inert replica-padding rows separately from real request rows.
pub fn record_spec_store_padding_rows(count: u64) {
    if count > 0 {
        metrics().spec_decode.store_padding_rows.add(count, &[]);
    }
}

/// Records real prefill rows, whose MAGIC drafts have no proposal distribution.
pub fn record_spec_store_prefill_rows(count: u64) {
    if count > 0 {
        metrics().spec_decode.store_prefill_rows.add(count, &[]);
    }
}

/// One EPLB load window, summed over the `MoE` layers only: dense layers count
/// nothing and would read as perfectly balanced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EplbWindowSample {
    /// Mean over layers of mean-over-max tokens per GPU, in (0, 1].
    pub balancedness: f64,
    /// The worst layer's max-over-mean tokens per GPU.
    pub max_gpu_imbalance: f64,
    /// The worst layer's max-over-mean tokens per logical expert.
    pub max_expert_imbalance: f64,
    /// Stat intervals the window holds.
    pub rows: u64,
    /// Tokens routed through the window.
    pub routed_tokens: u64,
}

/// Record the EPLB load window after a row lands in it.
pub fn record_eplb_window(sample: EplbWindowSample) {
    let m = &metrics().eplb;
    m.balancedness.record(sample.balancedness, &[]);
    m.max_gpu_imbalance.record(sample.max_gpu_imbalance, &[]);
    m.max_expert_imbalance
        .record(sample.max_expert_imbalance, &[]);
    m.window_rows.record(sample.rows, &[]);
    m.window_routed_tokens.record(sample.routed_tokens, &[]);
}

/// Every `reason` of [`record_eplb_reading_dropped`].
pub const EPLB_READING_DROP_REASONS: [&str; 3] = ["queue_full", "device", "invalid"];

/// Record a tally reading the EPLB window never received. `reason` is one of
/// [`EPLB_READING_DROP_REASONS`].
pub fn record_eplb_reading_dropped(reason: &'static str) {
    metrics()
        .eplb
        .dropped
        .add(1, &[KeyValue::new("reason", reason)]);
}

/// Register `max.eplb.readings_dropped` at zero for every reason, so a
/// healthy collector reads as a flat zero in Datadog rather than as the
/// missing series a broken scrape leaves (see [`register_series_at_zero`]).
/// Call once when the EPLB load collector starts: an engine that does not
/// profile expert load exports no EPLB series. The gauges stay absent until
/// the first row lands, since zero is not a load balance.
pub fn register_eplb_series_at_zero() {
    let dropped = &metrics().eplb.dropped;
    for reason in EPLB_READING_DROP_REASONS {
        dropped.add(0, &[KeyValue::new("reason", reason)]);
    }
}

/// Record one device-graph-capture replay attempt to the global registry.
/// `path` is `"main"` or `"spec"` (see [`GraphCaptureMetrics`]); `hit` is
/// whether a captured graph matched this step's shape. Call only when a
/// replay was actually eligible (a decode batch with a live capture manager
/// for that path).
pub fn record_graph_capture_replay_outcome(path: &'static str, hit: bool) {
    metrics().graph_capture.replay_outcome.add(
        1,
        &[
            KeyValue::new("path", path),
            KeyValue::new("outcome", if hit { "hit" } else { "miss" }),
        ],
    );
}

/// Record `rows` inert rows replayed to pad a batch to a captured graph's
/// size. `path` as in [`record_graph_capture_replay_outcome`].
pub fn record_graph_capture_padded_rows(path: &'static str, rows: u64) {
    metrics()
        .graph_capture
        .padded_rows
        .add(rows, &[KeyValue::new("path", path)]);
}

/// Record the number of graphs captured at warmup to the global registry.
/// `path` is `"main"` or `"spec"`. Call once, immediately after that path's
/// warmup completes.
pub fn record_graph_captured_count(path: &'static str, count: u64) {
    metrics()
        .graph_capture
        .captured_count
        .record(count, &[KeyValue::new("path", path)]);
}

/// Record one on-demand capture (`event = "captured"`) or eviction
/// (`"evicted"`) of a retained graph. `path` as in
/// [`record_graph_capture_replay_outcome`].
pub fn record_graph_capture_event(path: &'static str, event: &'static str) {
    metrics().graph_capture.lifecycle.add(
        1,
        &[KeyValue::new("path", path), KeyValue::new("event", event)],
    );
}

/// Emit a connector owner's cumulative dKV snapshot to the global registry,
/// as deltas of the process total across every owner (see
/// [`DkvConnectorTotals`]). Call periodically from each owner with its current
/// lifetime totals, under an `owner` id unique in the process.
pub fn record_dkv_connector_metrics(owner: u64, snapshot: &DkvConnectorSnapshot) {
    metrics().dkv_connector.record(owner, snapshot);
}

#[cfg(test)]
mod tests {
    use super::{GrammarSizeBucket, KvLeafSample, PhaseExport, PrefixTierTokens};

    /// A KV class whose transfers all went over `route`.
    fn via(route: DkvTransferRoute, moved: DkvRouteTransfers) -> DkvGroupTransfers {
        let mut transfers = DkvGroupTransfers::default();
        *transfers.via_mut(route) = moved;
        transfers
    }

    /// `via` indexes the route array by discriminant, so `ALL` must list the
    /// routes in declaration order.
    #[test]
    fn dkv_transfer_routes_list_in_index_order() {
        for (i, route) in DkvTransferRoute::ALL.into_iter().enumerate() {
            assert_eq!(route as usize, i, "{}", route.label());
        }
    }

    /// A leaf with no active huge block reads 0, not a stale density.
    #[test]
    fn active_density_is_zero_without_active_huge_blocks() {
        let leaf = |active, slots| KvLeafSample {
            name: "kv",
            pristine: 0,
            active,
            evictable: 0,
            huge_pages: 0,
            evictable_huge_blocks: 0,
            small_blocks_in_active_huge_blocks: slots,
        };
        assert!((leaf(3, 12).active_density() - 0.25).abs() < 1e-12);
        assert!(leaf(0, 0).active_density().abs() < 1e-12, "0 and not NaN");
    }

    /// Two connector owners in one process, such as a pipeline stage's own
    /// store and the reader of a decoder's share, export the sum of what each
    /// did, not one owner's lifetime total again on every export.
    #[test]
    fn two_connector_owners_export_their_sum_once() {
        use std::collections::BTreeMap;

        use super::{DkvConnectorSnapshot, DkvConnectorTotals};

        let wrote = |write_blocks, load_breaker_open| DkvConnectorSnapshot {
            transfers_per_group: BTreeMap::from([(
                "full_attention",
                via(
                    DkvTransferRoute::SameHost,
                    DkvRouteTransfers {
                        write_blocks,
                        ..DkvRouteTransfers::default()
                    },
                ),
            )]),
            load_breaker_open,
            ..DkvConnectorSnapshot::default()
        };
        let written = |delta: &DkvConnectorSnapshot| {
            (delta.transfers_per_group.get("full_attention"))
                .map_or(0, |t| t.via(DkvTransferRoute::SameHost).write_blocks)
        };
        let mut totals = DkvConnectorTotals::default();
        assert_eq!(written(&totals.advance(1, wrote(10, 1))), 10);
        assert_eq!(
            written(&totals.advance(2, wrote(0, 0))),
            0,
            "the reader wrote nothing"
        );
        assert_eq!(
            written(&totals.advance(1, wrote(10, 1))),
            0,
            "nothing new since"
        );
        assert_eq!(written(&totals.advance(1, wrote(15, 0))), 5);
        let delta = totals.advance(2, wrote(3, 1));
        assert_eq!(written(&delta), 3);
        assert_eq!(delta.load_breaker_open, 1, "open while either owner's is");
    }

    #[test]
    fn grammar_size_buckets_are_lower_inclusive() {
        const MIB: usize = 1 << 20;
        let cases = [
            (0, "unknown"),
            (1, "lt_16mib"),
            (16 * MIB - 1, "lt_16mib"),
            (16 * MIB, "lt_64mib"),
            (64 * MIB, "lt_256mib"),
            (256 * MIB, "lt_1gib"),
            (1024 * MIB - 1, "lt_1gib"),
            (1024 * MIB, "ge_1gib"),
            (usize::MAX, "ge_1gib"),
        ];
        for (bytes, label) in cases {
            assert_eq!(GrammarSizeBucket::of(bytes).label(), label, "{bytes}");
        }
    }

    #[test]
    fn phase_export_is_off_unless_opted_in() {
        assert_eq!(PhaseExport::parse(None), None);
        for off in ["", "0", "false", "no", "all"] {
            assert_eq!(PhaseExport::parse(Some(off)), None, "{off:?}");
        }
        for leaf in ["1", "true", " TRUE ", "Yes", "leaf"] {
            assert_eq!(
                PhaseExport::parse(Some(leaf)),
                Some(PhaseExport::Leaf),
                "{leaf:?}"
            );
        }
        assert_eq!(
            PhaseExport::parse(Some("Detail")),
            Some(PhaseExport::Detail)
        );
    }

    /// This is the one place the two number systems meet — pages from the tier,
    /// tokens from the pool — and the subtraction between them is what the
    /// per-tier split rests on. Every case must leave
    /// `g0 + external == cached_tokens`, because that identity is what keeps an
    /// ungrouped query reading the same total it always did.
    #[test]
    fn the_split_partitions_the_cached_prefix() {
        // Pages scale by page size and g0 is the remainder.
        let split = PrefixTierTokens::from_admission(1024, 4, 128);
        assert_eq!(split.external, 512);
        assert_eq!((split.g1, split.g2), (0, 0));
        assert_eq!(split.g0, 512);
        assert_eq!(split.total(), 1024);

        // No external lookup ran: every cached token came from the device.
        let split = PrefixTierTokens::from_admission(768, 0, 128);
        assert_eq!(split.g0, 768);
        assert_eq!((split.g1, split.g2, split.external), (0, 0, 0));
        assert_eq!(split.total(), 768);

        // A page size of 1 would hide a missing multiply, so pin a real one.
        let split = PrefixTierTokens::from_admission(96, 3, 16);
        assert_eq!(split.external, 48);
        assert_eq!(split.g0, 48);
        assert_eq!(split.total(), 96);
    }

    /// A whole-device prefix and a whole-external one are both edges of the
    /// same subtraction; neither may leave a stray token in the other tier.
    #[test]
    fn the_extremes_leave_no_stray_tokens() {
        let all_external = PrefixTierTokens::from_admission(512, 4, 128);
        assert_eq!(all_external.g0, 0);
        assert_eq!(all_external.external, 512);

        let nothing_cached = PrefixTierTokens::from_admission(0, 0, 128);
        assert_eq!(nothing_cached.total(), 0);
    }

    use super::*;
    use crate::timing::RequestTracker;

    #[test]
    fn step_declines_and_settles_delta_and_reset() {
        let prev = DkvConnectorSnapshot {
            step_lookup_degraded: 10,
            step_load_degraded: 10,
            step_save_degraded: 10,
            step_save_queued: 10,
            step_load_short: 10,
            settle_jobs_finished: 10,
            ..Default::default()
        };
        let next = DkvConnectorSnapshot {
            step_lookup_degraded: 13,
            step_load_degraded: 13,
            step_save_degraded: 13,
            step_save_queued: 13,
            step_load_short: 13,
            settle_jobs_finished: 13,
            ..Default::default()
        };
        let delta = next.delta_from(&prev);
        let reset = prev.delta_from(&next);
        assert_eq!(delta.step_lookup_degraded, 3);
        assert_eq!(reset.step_lookup_degraded, 0);
        assert_eq!(delta.step_load_degraded, 3);
        assert_eq!(reset.step_load_degraded, 0);
        assert_eq!(delta.step_save_degraded, 3);
        assert_eq!(reset.step_save_degraded, 0);
        assert_eq!(delta.step_save_queued, 3);
        assert_eq!(reset.step_save_queued, 0);
        assert_eq!(delta.step_load_short, 3);
        assert_eq!(reset.step_load_short, 0);
        assert_eq!(delta.settle_jobs_finished, 3);
        assert_eq!(reset.settle_jobs_finished, 0);
    }

    /// Counter deltas between cumulative snapshots must saturate (a reset
    /// contributes zero, never a wrap), merge per-node offload bytes by node,
    /// and carry the high-water mark through as an absolute value.
    #[test]
    #[allow(clippy::too_many_lines)] // One populated snapshot field per case.
    fn dkv_snapshot_delta_saturates_and_keeps_high_water_absolute() {
        let prev = DkvConnectorSnapshot {
            transfers_per_group: BTreeMap::from([(
                "full_attention",
                DkvGroupTransfers {
                    routes: [
                        DkvRouteTransfers {
                            read_blocks: 10,
                            read_bytes: 1000,
                            read_latency_total_ms: 5.0,
                            // Nonzero so a cross-class lookup would answer 4,
                            // not 7.
                            write_blocks: 3,
                            ..Default::default()
                        },
                        DkvRouteTransfers::default(),
                        DkvRouteTransfers {
                            read_bytes: 100,
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                },
            )]),
            bytes_offloaded_per_node: vec![(0, 100), (1, 50)],
            prepare_load_max_keys: 32,
            source_touches_sent: 5,
            source_touches_failed: 3,
            source_touch_dials: 4,
            source_touch_redials: 2,
            source_touch_evictions: 2,
            source_touches_skipped: 3,
            peer_loads: 5,
            shared_regions_mapped: 8,
            same_host_configured: 2,
            same_host_fast_path: 2,
            hints_held: 6,
            owner_releases_halted: 1,
            ..Default::default()
        };
        let next = DkvConnectorSnapshot {
            transfers_per_group: BTreeMap::from([
                (
                    "full_attention",
                    DkvGroupTransfers {
                        routes: [
                            DkvRouteTransfers {
                                read_blocks: 15,
                                // Went backwards (connector reset): must clamp
                                // to zero.
                                read_bytes: 400,
                                read_latency_total_ms: 4.0,
                                write_blocks: 3,
                                ..Default::default()
                            },
                            DkvRouteTransfers::default(),
                            // Each route diffs against its own previous value,
                            // so a mixed-up route would not answer 200.
                            DkvRouteTransfers {
                                read_bytes: 300,
                                ..Default::default()
                            },
                        ],
                        ..Default::default()
                    },
                ),
                // A class prev never saw diffs against zero, not against
                // whatever another class had.
                (
                    "sliding_window",
                    via(
                        DkvTransferRoute::SameHost,
                        DkvRouteTransfers {
                            write_blocks: 7,
                            ..Default::default()
                        },
                    ),
                ),
            ]),
            // Node 1 unchanged; node 2 is new since prev.
            bytes_offloaded_per_node: vec![(0, 160), (1, 50), (2, 30)],
            prepare_load_max_keys: 16,
            source_touches_sent: 7,
            source_touches_failed: 1,
            source_touch_dials: 6,
            source_touch_redials: 3,
            source_touch_evictions: 3,
            source_touches_skipped: 4,
            peer_loads: 7,
            // A replica that lost half its mappings since the last export.
            shared_regions_mapped: 4,
            // One of the two configured connectors left the fast path. Down to
            // 1 rather than 0, because a saturating diff and an omitted arm
            // would both also read 0.
            same_host_configured: 2,
            same_host_fast_path: 1,
            // Fewer hinted requests resident than at the last export.
            hints_held: 2,
            // A halt that has stayed up since the last export, which a diff
            // would read as zero.
            owner_releases_halted: 1,
            ..Default::default()
        };

        let delta = next.delta_from(&prev);

        assert_eq!(
            delta.transfers_per_group["full_attention"],
            DkvGroupTransfers {
                routes: [
                    DkvRouteTransfers {
                        read_blocks: 5,
                        ..Default::default()
                    },
                    DkvRouteTransfers::default(),
                    DkvRouteTransfers {
                        read_bytes: 200,
                        ..Default::default()
                    },
                ],
                offload_capacity_refused: 0,
            },
            "the read time went backwards too, so it clamps to zero"
        );
        assert_eq!(
            delta.transfers_per_group["sliding_window"],
            via(
                DkvTransferRoute::SameHost,
                DkvRouteTransfers {
                    write_blocks: 7,
                    ..Default::default()
                },
            )
        );
        assert_eq!(
            delta.bytes_offloaded_per_node,
            vec![(0, 60), (1, 0), (2, 30)]
        );
        // Gauge value, not a delta: the new absolute high-water mark.
        assert_eq!(delta.prepare_load_max_keys, 16);
        // A level too, and one that only ever goes DOWN in the case it exists
        // for: a saturating diff would report 0 and read as "healthy".
        assert_eq!(delta.shared_regions_mapped, 4);
        // The same-host pair are levels as well. An unchanged denominator
        // must not diff to zero, and a numerator that steps down must not
        // saturate to zero.
        assert_eq!(delta.same_host_configured, 2);
        assert_eq!(delta.same_host_fast_path, 1);
        // Same: a level, carried through absolute so a drain reads as a drain
        // rather than as a saturated zero.
        assert_eq!(delta.hints_held, 2);
        assert_eq!(delta.owner_releases_halted, 1);
        assert_eq!(delta.peer_loads, 2);
        assert_eq!(delta.source_touches_sent, 2);
        assert_eq!(delta.source_touches_failed, 0);
        assert_eq!(delta.source_touch_dials, 2);
        assert_eq!(delta.source_touch_redials, 1);
        assert_eq!(delta.source_touch_evictions, 1);
        assert_eq!(delta.source_touches_skipped, 1);
        // Untouched fields are zero.
        assert!(delta.hints_rejected_by_reason.is_empty());
    }

    /// Each hint outcome diffs against its own reason's earlier total.
    #[test]
    fn dkv_snapshot_delta_diffs_hint_outcomes_by_reason() {
        let prev = DkvConnectorSnapshot {
            hints_rejected_by_reason: BTreeMap::from([("chain_mismatch", 2), ("unparseable", 1)]),
            hints_unused_by_reason: BTreeMap::from([("past_end", 5)]),
            ..Default::default()
        };
        let next = DkvConnectorSnapshot {
            hints_rejected_by_reason: BTreeMap::from([("chain_mismatch", 3), ("unparseable", 1)]),
            hints_unused_by_reason: BTreeMap::from([("past_end", 9)]),
            ..Default::default()
        };

        let delta = next.delta_from(&prev);

        assert_eq!(
            delta.hints_rejected_by_reason,
            BTreeMap::from([("chain_mismatch", 1), ("unparseable", 0)])
        );
        assert_eq!(
            delta.hints_unused_by_reason,
            BTreeMap::from([("past_end", 4)])
        );
    }

    /// The orphan outcome counts diff like any counter, and the queue depth is
    /// a level carried through absolute, so a drain reads as a drain.
    #[test]
    fn dkv_snapshot_delta_diffs_orphan_counts_and_keeps_the_depth_absolute() {
        let prev = DkvConnectorSnapshot {
            orphan_cleanups_refused: 3,
            orphan_queue_depth: 5,
            quarantined_reads: 4,
            transfers_past_deadline: 3,
            ..Default::default()
        };
        let next = DkvConnectorSnapshot {
            orphan_cleanups_refused: 7,
            orphan_queue_depth: 2,
            quarantined_reads: 1,
            transfers_past_deadline: 2,
            ..Default::default()
        };

        let delta = next.delta_from(&prev);

        assert_eq!(delta.orphan_cleanups_refused, 4);
        assert_eq!(delta.orphan_queue_depth, 2);
        assert_eq!(
            delta.quarantined_reads, 1,
            "a level ships its value, not a diff"
        );
        assert_eq!(
            delta.transfers_past_deadline, 2,
            "a level ships its value, not a diff"
        );
    }

    #[test]
    fn request_modality_classifies_from_item_counts() {
        assert_eq!(RequestModality::from_counts(0, 0), RequestModality::Text);
        assert_eq!(RequestModality::from_counts(3, 0), RequestModality::Image);
        assert_eq!(RequestModality::from_counts(0, 2), RequestModality::Video);
        assert_eq!(RequestModality::from_counts(1, 1), RequestModality::Mixed);
    }

    #[test]
    fn request_modality_labels_are_stable() {
        // Dashboard queries key on these exact strings.
        assert_eq!(RequestModality::Text.label(), "text");
        assert_eq!(RequestModality::Image.label(), "image");
        assert_eq!(RequestModality::Video.label(), "video");
        assert_eq!(RequestModality::Mixed.label(), "mixed");
    }

    /// One property, one test: every recorder must be safe to call before a
    /// meter provider is installed, because the engine records during startup
    /// and the provider is process-global. Without one the global meter is a
    /// no-op, so there is nothing to assert here beyond "does not panic" —
    /// exported *values* are asserted against a real registry in
    /// `tests/batch_throughput_test.rs`, which installs a provider before
    /// anything touches the registry.
    ///
    /// The arguments are not arbitrary: each call picks a branch inside its
    /// recorder that a plain zero would skip.
    #[test]
    #[allow(clippy::cast_precision_loss)] // Tiny test loop index.
    #[allow(clippy::too_many_lines)] // Flat one-call-per-recorder list.
    fn every_recorder_is_safe_before_a_meter_provider_exists() {
        let full = RequestTracker::new();
        full.record_isl(10);
        full.begin_prefill_phase();
        full.begin_decode_phase();
        full.record_osl(5);
        full.finish_request();
        record_request_metrics(&full, RequestFinishReason::Stop);
        record_request_itl_ms(12.0);
        record_request_prefix_coverage(128, 256);
        record_request_prefix_coverage(0, 0);
        // Nothing recorded: the counters fire, the histograms are skipped.
        record_request_metrics(&RequestTracker::new(), RequestFinishReason::Cancelled);

        for reason in [
            RequestRejectionReason::EmptyInput,
            RequestRejectionReason::NegativeMaxNewTokens,
            RequestRejectionReason::TokenOutOfVocab,
            RequestRejectionReason::InputTooLong,
            RequestRejectionReason::GrammarUnavailable,
            RequestRejectionReason::MultimodalUnavailable,
            RequestRejectionReason::InvalidMedia,
            RequestRejectionReason::MediaOverloaded,
            RequestRejectionReason::MediaWorkerLost,
            RequestRejectionReason::MediaUnpulled,
            RequestRejectionReason::QueueFull,
            RequestRejectionReason::MediaPreprocessFailed,
        ] {
            record_request_rejection(reason);
        }
        record_request_output_budget(Some(128), 128);
        record_request_output_budget(Some(128), 32); // clamped
        record_request_output_budget(None, 32);
        for reason in [
            RequestFinishReason::Stop,
            RequestFinishReason::Length,
            RequestFinishReason::Cancelled,
            RequestFinishReason::Error,
        ] {
            record_request_finish(reason, None);
        }
        record_request_finish(RequestFinishReason::Error, Some("invalid_grammar"));
        record_client_disconnect_cancellations(ClientDisconnectPhase::BeforeResponse);

        // Non-default modality: exercises the tagged branch of the
        // per-request modality counter inside record_request_metrics.
        let media = RequestTracker::new();
        media.record_modality(RequestModality::Mixed);
        record_request_metrics(&media, RequestFinishReason::Stop);

        record_num_requests_queued(0);
        record_num_requests_queued(7);
        // Rising, unchanged, and falling all reach different delta branches.
        for depth in [0, 3, 3, 1, 0] {
            record_num_requests_running(depth);
        }

        record_batch_pending_reqs(0, BatchKind::Prefill);
        record_batch_pending_reqs(5, BatchKind::Decode);
        record_batch_pending_reqs(2, BatchKind::Mixed);
        record_batch_constructed(8, 512, 1024, 0.42, BatchKind::Prefill);
        record_batch_constructed(16, 16, 4096, 0.05, BatchKind::Decode);
        record_batch_constructed(0, 0, 0, 0.0, BatchKind::Mixed);
        record_batch_terminated_reqs(0);
        record_batch_terminated_reqs(3);
        for plan in [
            SpecStepKind::Plain,
            SpecStepKind::Verify,
            SpecStepKind::Context,
        ] {
            record_spec_step_plan(plan);
        }

        record_batch_executed(BatchKind::Prefill, 5.0, 512, 0);
        record_batch_executed(BatchKind::Decode, 2.0, 0, 16);
        record_batch_executed(BatchKind::Mixed, 3.0, 64, 8);
        // Zero duration: both rate histograms skipped, the counters still fire.
        record_batch_executed(BatchKind::Decode, 0.0, 0, 16);
        // Chunked prefill: full budget chunk then a small tail chunk.
        record_batch_executed(BatchKind::Prefill, 210.0, 8192, 0);
        record_batch_executed(BatchKind::Prefill, 20.0, 100, 0);

        record_kv_cache_usage(0, 1024, 0.0);
        record_kv_cache_usage(1024, 1024, 100.0);
        record_kv_class_usage(0, 0, 2048);
        record_kv_class_usage(1, 176, 176); // windowed class fully saturated
        record_default_bucket_evictions(0, 3);
        record_default_bucket_evictions(1, 5);
        // Full hit, all from device.
        record_prefix_cache_admission(
            PrefixTierTokens {
                g0: 100,
                ..Default::default()
            },
            100,
        );
        record_prefix_cache_admission(PrefixTierTokens::default(), 100); // full miss
        // Partial hit spread across every tier, including the unattributed one.
        record_prefix_cache_admission(
            PrefixTierTokens {
                g0: 10,
                g1: 10,
                g2: 10,
                external: 10,
            },
            100,
        );
        record_prefix_cache_admission(PrefixTierTokens::default(), 0); // zero lookup: rate skipped
        for reason in [
            KvPreemptReason::ExtendOomSelf,
            KvPreemptReason::ExtendOomVictim,
            KvPreemptReason::ExtendOomFatal,
            KvPreemptReason::ClaimRecycle,
            KvPreemptReason::BackpressureReject,
            KvPreemptReason::BackpressureRejectRecompute,
            KvPreemptReason::BackpressureRejectRecomputeTotal,
            KvPreemptReason::ExtendOomEscalation,
        ] {
            for kind in VictimKind::ALL {
                record_extend_oom(reason, kind);
            }
        }
        for outcome in KvHoldOutcome::ALL {
            record_kv_hold(outcome);
        }
        record_kv_preemption_victims(0);
        record_kv_preemption_victims(18);
        for reason in [
            PrefixDeferReason::InFlightLeader,
            PrefixDeferReason::QueuedLeader,
            PrefixDeferReason::SameStepLeader,
        ] {
            record_prefix_defer(reason);
        }
        record_prefix_defer_claim(8192, 3);
        register_series_at_zero(2, 2, true);
        record_extend_oom_legacy(false);
        for path in KvReleasePath::ALL {
            record_kv_release(path, 3);
        }
        record_fault_injection_ppm(2_000);
        record_fault_injection();
        record_kv_page_audit_pins(5);
        record_kv_page_audit_violation();
        for outcome in ReservationOutcome::ALL {
            record_disagg_reservation_outcome(outcome);
        }
        record_disagg_reservation_fast_refusal();
        record_disagg_served_whole_admitted(3);
        record_disagg_live_reservations(1, 4);
        for end in GrantEnd::ALL {
            record_disagg_grant_end(end, std::time::Duration::from_millis(7));
        }
        record_disagg_unconsumed_grants(2, std::time::Duration::from_millis(30));
        for phase in PendingImportPhase::ALL {
            record_disagg_pending_imports(phase, 1, 64, std::time::Duration::from_millis(5));
        }
        record_disagg_reserved_import_seats(3);
        for gauge in ReplicaPageGauge::ALL {
            record_replica_kv_pages(gauge, 1, 0, 64);
        }
        for cause in DecodeStallCause::ALL {
            record_decode_stall_step(cause, true);
        }
        for reason in AdmissionHeldReason::ALL {
            record_admission_held(reason, 1, 2);
        }

        // Media ingress and the preprocess pool: every reason arm, both
        // per-item timers, and the fallback pool size.
        for modality in [MediaItemModality::Image, MediaItemModality::Video] {
            record_media_items(modality, 2);
            record_media_item_size(modality, 4096);
        }
        record_media_items(MediaItemModality::Image, 0); // skipped, not recorded
        record_media_items_per_request(17);
        record_media_image_prepare_time(12.5);
        record_media_video_prepare_time(250.0);
        record_media_request_preprocess_time(300.0, RequestModality::Image);
        record_media_queue_wait(0.25, RequestModality::Video);
        record_media_queue_abandoned();
        record_media_pool_threads(0);
        record_media_pool_threads(8);
        record_media_encoder_compat(&[0xab; 32]);
        for reason in [
            MediaIngestErrorReason::ContentKeyMismatch,
            MediaIngestErrorReason::TokenCountMismatch,
            MediaIngestErrorReason::RunLengthMismatch,
            MediaIngestErrorReason::GridMismatch,
            MediaIngestErrorReason::VideoUnsupported,
            MediaIngestErrorReason::FrameCountMismatch,
            MediaIngestErrorReason::PixelBudgetExceeded,
            MediaIngestErrorReason::UnsupportedFormat,
            MediaIngestErrorReason::DecodeFailed,
            MediaIngestErrorReason::LayoutFailed,
        ] {
            record_media_ingest_error(reason);
        }
        for reason in [
            MediaIngressRejectReason::TooManyItems,
            MediaIngressRejectReason::UrlUnimplemented,
            MediaIngressRejectReason::UnknownModality,
            MediaIngressRejectReason::MissingPayload,
        ] {
            record_media_ingress_reject(reason);
        }
        for format in [
            MediaImageFormat::Jpeg,
            MediaImageFormat::Png,
            MediaImageFormat::Gif,
            MediaImageFormat::Webp,
            MediaImageFormat::Bmp,
            MediaImageFormat::Tiff,
        ] {
            record_media_image_decode(format, 1.5);
        }

        record_spec_acceptance_length(0.0);
        record_spec_acceptance_length(2.5);
        for position in 0..4 {
            record_spec_acceptance_rate_at_position(position, 25.0 * position as f64);
        }
        record_spec_verify_width(3);
        record_spec_verify_width(5);
        record_spec_executed_verify_width(3.0);
        record_spec_row_verify_length(2);
        record_spec_row_verify_length(4);
        record_spec_width_switch();

        // Zero baseline, then a populated snapshot (exercises every tagged
        // emission branch), then the same snapshot again (all-zero deltas).
        record_dkv_connector_metrics(0, &DkvConnectorSnapshot::default());
        let snapshot = DkvConnectorSnapshot {
            transfers_per_group: BTreeMap::from([(
                "full_attention",
                DkvGroupTransfers {
                    routes: [DkvRouteTransfers {
                        read_blocks: 4,
                        read_bytes: 1024,
                        read_latency_total_ms: 3.5,
                        read_latency_count: 2,
                        write_blocks: 2,
                        write_bytes: 512,
                        write_latency_total_ms: 1.0,
                        write_latency_count: 1,
                    }; DkvTransferRoute::ALL.len()],
                    offload_capacity_refused: 1,
                },
            )]),
            submitted_per_group: BTreeMap::from([(
                "full_attention",
                DkvGroupSubmitted {
                    touch_keys: 6,
                    offload_blocks: 2,
                },
            )]),
            bytes_offloaded_per_node: vec![(0, 256), (1, 256)],
            cross_socket_copies: 1,
            prepare_load_degraded: 1,
            presence_degraded: 1,
            load_degraded: 1,
            load_with_plan_degraded: 1,
            load_with_plan_expired: 1,
            offload_refused_device_span: 1,
            touch_skipped_contended: 1,
            touch_degraded: 1,
            step_lookup_degraded: 1,
            step_load_degraded: 1,
            step_save_degraded: 1,
            step_save_queued: 1,
            step_load_short: 1,
            presence_shed: 1,
            presence_shed_retried: 1,
            presence_unsupported: 1,
            settle_queue_depth: 2,
            settle_queue_oldest_age_ms: 3.0,
            settle_jobs_finished: 4,
            orphan_cleanups_reissued: 1,
            orphan_cleanups_abandoned: 1,
            orphan_cleanups_dropped: 1,
            orphan_cleanups_refused: 1,
            orphan_cleanups_expired: 1,
            orphan_queue_depth: 2,
            quarantined_reads: 1,
            transfers_past_deadline: 1,
            source_touches_sent: 1,
            source_touches_failed: 1,
            source_touch_dials: 1,
            source_touch_redials: 1,
            source_touch_evictions: 1,
            source_touches_skipped: 1,
            load_timed_out: 1,
            presence_unanswered: 1,
            load_lookups_lost: 1,
            load_breaker_skipped_requests: 4,
            load_breaker_trips: 1,
            load_breaker_probes: 1,
            load_breaker_closes: 1,
            load_breaker_open: 1,
            load_round_max_ms: 7,
            prepare_load_max_keys: 64,
            peer_attaches: 2,
            peer_attach_failures: 1,
            peers_dropped: 1,
            peer_loads: 3,
            peer_load_failures: 1,
            peer_transfer_failures: 1,
            peer_rounds_while_degraded: 1,
            own_runs_short_of_hint: 1,
            split_loads: 1,
            overlapped_peer_lookups: 1,
            overlap_reads_moved_by_probe: 1,
            overlap_blocks_moved_by_probe: 1,
            own_runs_short_of_probe: 1,
            own_run_blocks_short_of_probe: 1,
            hinted_lookups: 2,
            hinted_lookup_ms_total: 3.5,
            peer_metadata_refreshes: 1,
            peer_metadata_refresh_failures: 1,
            hints_rejected_by_reason: BTreeMap::from([("chain_mismatch", 1)]),
            hints_unused_by_reason: BTreeMap::from([("past_end", 1)]),
            peer_lookups_over_budget: 1,
            shared_mapping_wait_expired: 1,
            shared_regions_mapped: 4,
            same_host_configured: 2,
            same_host_fast_path: 1,
            hints_held: 2,
            owner_releases_halted: 1,
        };
        record_dkv_connector_metrics(0, &snapshot);
        record_dkv_connector_metrics(0, &snapshot);
    }

    /// The SDK default ladder stops at 10k. Every instrument that can exceed it
    /// needs its own, or its quantiles silently collapse to that bound — a 30 s
    /// request p50 reported as exactly 10 s, with `n` intact and nothing marked.
    #[test]
    fn ladders_cover_the_magnitudes_their_instruments_actually_reach() {
        let top = |b: Vec<f64>| *b.last().expect("non-empty ladder");

        // A long-context multi-turn request runs to minutes, not seconds.
        assert!(
            top(duration_ms_boundaries()) >= 600_000.0,
            "duration ladder must reach ten minutes"
        );
        // Sub-millisecond batch phases must not all land in one bucket.
        assert!(duration_ms_boundaries()[0] <= 0.5);
        // Prefill on one B200 is tens of thousands of tokens/s.
        assert!(top(rate_boundaries()) >= 100_000.0);
        // Token counts are bounded by the max context.
        assert!(top(sequence_length_boundaries()) >= 1_048_576.0);
        // A batch sums the context of every row, each up to the max context.
        assert!(top(batch_context_token_boundaries()) >= 128.0 * 1_048_576.0);
        // Percentages must cover the full 0..100 range.
        assert!(top(percent_boundaries()) >= 100.0);

        for ladder in [
            sequence_length_boundaries(),
            batch_context_token_boundaries(),
            duration_ms_boundaries(),
            rate_boundaries(),
            small_token_count_boundaries(),
            percent_boundaries(),
        ] {
            assert!(
                ladder.windows(2).all(|w| w[0] < w[1]),
                "boundaries must be strictly ascending or the SDK rejects them"
            );
        }
    }
}
