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
//! Runtime owner of a mach engine's dKV connectors plus the Tokio runtime that
//! drives their async load/offload plane from mach's synchronous engine thread.
//! The multi-group mechanics live in [`GroupConnectors`](crate::groups); this
//! module owns the runtime, the sync↔async bridge ([`block_on_unnested`]), and
//! the in-flight handle bookkeeping. Gated behind the `dkv` feature.

use std::{
    collections::BTreeMap,
    future::Future,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use dkv_connector::{CallMetrics, ConnectorMetrics, HintRejection, HintUnused, TransferRoute};
use engine_core::nvtx;
use engine_telemetry::metrics::{
    DkvConnectorSnapshot, DkvGroupSubmitted, DkvGroupTransfers, DkvRouteTransfers, DkvTransferRoute,
};
use tokio_util::sync::CancellationToken;

use crate::{
    BreakerCounters,
    groups::{GroupConnectors, LabelledConnector, RoundCounters},
};

/// How often the background exporter (spawned at connector bring-up)
/// snapshots the connectors' cumulative transfer
/// metrics into the OpenTelemetry instruments. Runs on the owned runtime, so
/// the series stay live while the engine idles between requests. Well under
/// the Prometheus endpoint's 2s snapshot cache would be wasted work, and each
/// export briefly locks every group's connector.
const METRICS_EXPORT_INTERVAL: Duration = Duration::from_secs(5);

/// Names each exporter in the process to telemetry, which keeps one snapshot
/// per owner, because a process can hold several stores.
static NEXT_EXPORTER: AtomicU64 = AtomicU64::new(0);

/// How often a parked engine releases the dKV pins of a lookup that landed after
/// mach stopped waiting for it.
const ORPHAN_DRAIN_INTERVAL: Duration = Duration::from_secs(5);

/// Spawn the periodic task that exports the connectors' cumulative transfer
/// metrics to the engine's OpenTelemetry instruments (the `dkv.connector.*`
/// series) every [`METRICS_EXPORT_INTERVAL`]. A task on the owned runtime
/// rather than a scheduler-step hook: the engine loops park while idle, so a
/// step-driven export would freeze the series (and drop the tail of a burst)
/// whenever no requests are in flight. The first tick fires immediately,
/// registering every series (at zero) at bring-up. `cancel` stops the task; the
/// delta bookkeeping lives in engine-telemetry, so each export just hands over
/// the current lifetime totals, split by the KV class of the group that moved
/// them. One exporter reads every data-parallel replica of a store and reports
/// them under one owner id, and each replica's set tracks it under
/// `Teardown::Release`, so that teardown can abort a tick waiting on a
/// connector lock.
pub(crate) fn spawn_metrics_exporter(
    runtime: &tokio::runtime::Runtime,
    replicas: &[GroupConnectors],
    hints_held: &Arc<AtomicU64>,
    past_deadline: &Arc<AtomicU64>,
    cancel: &CancellationToken,
) {
    let stop = cancel.clone();
    let sources: Vec<ReplicaSources> = replicas
        .iter()
        .map(|groups| ReplicaSources {
            handles: groups.labelled_connectors(),
            round: groups.round_counters(),
            breaker: groups.breaker_counters(),
        })
        .collect();
    let hints_held = Arc::clone(hints_held);
    let past_deadline = Arc::clone(past_deadline);
    let owner = NEXT_EXPORTER.fetch_add(1, Ordering::Relaxed);

    let exporter = runtime.spawn(async move {
        run_ticker(METRICS_EXPORT_INTERVAL, stop, move || {
            let sources = sources.clone();
            let hints_held = Arc::clone(&hints_held);
            let past_deadline = Arc::clone(&past_deadline);
            async move {
                // Summed over the group connectors, which each map the same
                // regions and share one endpoint, so `configured` counts the
                // connectors and `configured - fast_path` the ones off the
                // fast path.
                let mut levels = SameHostLevels::default();
                let mut hints = HintCounts::default();
                let mut ticks = Vec::with_capacity(sources.len());
                for source in &sources {
                    // Key set fixed at bring-up, as `DkvConnectorSnapshot::transfers_per_group`
                    // requires, because a key that drops for a tick spikes its counter on
                    // return.
                    let mut per_group = Vec::with_capacity(source.handles.len());
                    for (label, connector) in &source.handles {
                        let mut connector = connector.lock().await;
                        levels.regions += connector.shared_region_count() as u64;
                        levels.configured += u64::from(connector.same_host_configured());
                        levels.fast_path += u64::from(connector.same_host_offload_path());
                        per_group.push((*label, connector.metrics()));
                        // Never taken, so these stay cumulative like `metrics()`.
                        hints.add(&connector.call_metrics());
                    }
                    ticks.push(ReplicaTick {
                        round: &source.round,
                        breaker: &source.breaker,
                        per_group,
                    });
                }
                engine_telemetry::metrics::record_dkv_connector_metrics(
                    owner,
                    &to_telemetry_snapshot(
                        &ticks,
                        levels,
                        hints_held.load(Ordering::Relaxed),
                        past_deadline.load(Ordering::Relaxed),
                        &hints,
                    ),
                );
            }
        })
        .await;
    });

    for groups in replicas {
        groups.track_detached(&exporter);
    }
}

/// What the exporter reads from one data-parallel replica's connectors.
#[derive(Clone)]
struct ReplicaSources {
    handles: Vec<LabelledConnector>,
    round: Arc<RoundCounters>,
    breaker: Arc<BreakerCounters>,
}

/// One replica's reading in one export, its counters and each group
/// connector's cumulative metrics, labelled by KV class.
struct ReplicaTick<'a> {
    round: &'a RoundCounters,
    breaker: &'a BreakerCounters,
    per_group: Vec<(&'static str, ConnectorMetrics)>,
}

/// Spawn the task that queues each connector's load-barrier drain every
/// [`ORPHAN_DRAIN_INTERVAL`], releasing the dKV pins of a lookup that landed
/// after mach stopped waiting for it (see `groups::BarrierPumps`). Its own task
/// rather than a hook on the metrics export: the engine loops park while idle so
/// the step cannot own this, and a later change to the export would otherwise be
/// free to disable a parked engine's only pin-release path. `groups` tracks the
/// task as it does the drains each tick queues, under `Teardown::Release` only.
pub(crate) fn spawn_orphan_drainer(
    runtime: &tokio::runtime::Runtime,
    groups: &GroupConnectors,
    cancel: &CancellationToken,
) {
    let stop = cancel.clone();
    let pumps = groups.load_barrier_pumps();

    let drainer = runtime.spawn(async move {
        run_ticker(ORPHAN_DRAIN_INTERVAL, stop, move || {
            pumps.drive();
            std::future::ready(())
        })
        .await;
    });

    groups.track_detached(&drainer);
}

/// Key each group's transfers by the KV class it serves, split by route. Every
/// group contributes an entry with every route, so an idle class's `rate()` is
/// zero from bring-up, not undefined.
fn transfers_by_class(
    per_group: &[(&'static str, ConnectorMetrics)],
) -> BTreeMap<&'static str, DkvGroupTransfers> {
    let mut by_class: BTreeMap<&'static str, DkvGroupTransfers> = BTreeMap::new();
    for (label, m) in per_group {
        let class = by_class.entry(label).or_default();
        for route in TransferRoute::ALL {
            let (reads, writes) = (m.reads_via(route), m.writes_via(route));
            *class.via_mut(telemetry_route(route)) += DkvRouteTransfers {
                read_blocks: reads.blocks,
                read_bytes: reads.bytes,
                read_latency_total_ms: reads.latency_total_ms,
                read_latency_count: reads.latency_count,
                write_blocks: writes.blocks,
                write_bytes: writes.bytes,
                write_latency_total_ms: writes.latency_total_ms,
                write_latency_count: writes.latency_count,
            };
        }
        class.offload_capacity_refused = class
            .offload_capacity_refused
            .saturating_add(m.offload_capacity_refused);
    }
    by_class
}

/// The telemetry mirror of a connector transfer route.
fn telemetry_route(route: TransferRoute) -> DkvTransferRoute {
    match route {
        TransferRoute::SameHost => DkvTransferRoute::SameHost,
        TransferRoute::OwnerNixl => DkvTransferRoute::OwnerNixl,
        TransferRoute::PeerNixl => DkvTransferRoute::PeerNixl,
    }
}

/// Key each group's engine-submitted round work by the KV class it serves, like
/// [`transfers_by_class`]. `round`'s per-group vectors are indexed by group
/// index, in the same order as `per_group`.
fn submitted_by_class(
    round: &RoundCounters,
    per_group: &[(&'static str, ConnectorMetrics)],
) -> BTreeMap<&'static str, DkvGroupSubmitted> {
    let load =
        |counters: &[AtomicU64], i: usize| counters.get(i).map_or(0, |n| n.load(Ordering::Relaxed));
    let mut by_class: BTreeMap<&'static str, DkvGroupSubmitted> = BTreeMap::new();
    for (group_index, (label, _)) in per_group.iter().enumerate() {
        let work = by_class.entry(label).or_default();
        work.touch_keys += load(&round.touch_keys, group_index);
        work.offload_blocks += load(&round.offload_blocks, group_index);
    }
    by_class
}

/// Tick `on_tick` once immediately, then every `interval`, until `stop`.
/// `MissedTickBehavior::Delay` skips catch-up bursts after a slow tick.
/// Cancel is `biased` over a due tick so teardown does not race one last tick.
async fn run_ticker<F, Fut>(interval: Duration, stop: CancellationToken, mut on_tick: F)
where
    F: FnMut() -> Fut + Send,
    Fut: Future<Output = ()> + Send,
{
    let mut ticker = tokio::time::interval(interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            biased;
            () = stop.cancelled() => break,
            _ = ticker.tick() => on_tick().await,
        }
    }
}

/// Same-host levels summed over the group connectors.
#[derive(Debug, Clone, Copy, Default)]
struct SameHostLevels {
    /// Slab regions mapped and pinned.
    regions: u64,
    /// Connectors configured to attempt the same-host fast path.
    configured: u64,
    /// Connectors whose offload gate is true.
    fast_path: u64,
}

/// Hint outcomes by reason, summed over the group connectors.
#[derive(Debug, Default)]
struct HintCounts {
    rejected: [u64; HintRejection::ALL.len()],
    unused: [u64; HintUnused::ALL.len()],
}

impl HintCounts {
    fn add(&mut self, calls: &CallMetrics) {
        for (total, count) in self.rejected.iter_mut().zip(calls.hints_rejected) {
            *total += count;
        }
        for (total, count) in self.unused.iter_mut().zip(calls.hints_unused) {
            *total += count;
        }
    }

    /// Every reason, zero included, since the snapshot's key set must not
    /// change between exports.
    fn rejected_by_reason(&self) -> BTreeMap<&'static str, u64> {
        HintRejection::ALL
            .iter()
            .zip(self.rejected)
            .map(|(reason, count)| (reason.name(), count))
            .collect()
    }

    /// As [`rejected_by_reason`](Self::rejected_by_reason).
    fn unused_by_reason(&self) -> BTreeMap<&'static str, u64> {
        HintUnused::ALL
            .iter()
            .zip(self.unused)
            .map(|(reason, count)| (reason.name(), count))
            .collect()
    }
}

/// Every replica's group metrics, merged, listed and keyed by class.
struct Folded {
    /// Every group's metrics merged into one.
    metrics: ConnectorMetrics,
    /// Every replica's groups, in replica order, for [`transfers_by_class`].
    per_group: Vec<(&'static str, ConnectorMetrics)>,
    /// Engine-submitted round work summed over the replicas, keyed by class.
    submitted_per_group: BTreeMap<&'static str, DkvGroupSubmitted>,
    /// `1` when any replica's breaker is open, a 0/1 level.
    load_breaker_open: u64,
    /// The largest replica's round max, each one cleared as it is read.
    load_round_max_ms: u64,
}

/// Fold the replicas' group metrics for one export. Each replica's round
/// counters are indexed by its own group order, so submitted work is keyed by
/// class per replica and then summed.
fn fold_replicas(replicas: &[ReplicaTick<'_>]) -> Folded {
    let mut metrics = ConnectorMetrics::default();
    let mut per_group = Vec::new();
    let mut submitted_per_group: BTreeMap<&'static str, DkvGroupSubmitted> = BTreeMap::new();

    for replica in replicas {
        for (_, group) in &replica.per_group {
            metrics.merge(group);
        }
        per_group.extend_from_slice(&replica.per_group);
        for (label, work) in submitted_by_class(replica.round, &replica.per_group) {
            let total = submitted_per_group.entry(label).or_default();
            total.touch_keys += work.touch_keys;
            total.offload_blocks += work.offload_blocks;
        }
    }

    let load_breaker_open = replicas
        .iter()
        .map(|r| r.breaker.open.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    // Reset, not read, because a lifetime max is pinned by one early spike, and
    // this gauge exists to size the budget against the CURRENT workload.
    let load_round_max_ms = replicas
        .iter()
        .map(|r| r.breaker.load_round_max_ms.swap(0, Ordering::Relaxed))
        .max()
        .unwrap_or(0);

    Folded {
        metrics,
        per_group,
        submitted_per_group,
        load_breaker_open,
        load_round_max_ms,
    }
}

/// One snapshot of every data-parallel replica's connectors for telemetry,
/// which diffs it against the process's previous one. Counters and levels sum
/// over replicas and maxima take the largest. Call it once per export, because
/// it clears the round-max gauge it reads.
#[allow(clippy::too_many_lines)] // One field per mirrored counter.
fn to_telemetry_snapshot(
    replicas: &[ReplicaTick<'_>],
    levels: SameHostLevels,
    hints_held: u64,
    past_deadline: u64,
    hints: &HintCounts,
) -> DkvConnectorSnapshot {
    let Folded {
        metrics: m,
        per_group,
        submitted_per_group,
        load_breaker_open,
        load_round_max_ms,
    } = fold_replicas(replicas);
    let round = |counter: fn(&RoundCounters) -> &AtomicU64| -> u64 {
        replicas
            .iter()
            .map(|r| counter(r.round).load(Ordering::Relaxed))
            .sum()
    };
    let breaker = |counter: fn(&BreakerCounters) -> &AtomicU64| -> u64 {
        replicas
            .iter()
            .map(|r| counter(r.breaker).load(Ordering::Relaxed))
            .sum()
    };

    DkvConnectorSnapshot {
        transfers_per_group: transfers_by_class(&per_group),
        submitted_per_group,
        touch_skipped_contended: round(|r| &r.skipped_contended),
        touch_degraded: round(|r| &r.degraded),
        step_lookup_degraded: round(|r| &r.step_lookup_degraded),
        step_load_degraded: round(|r| &r.step_load_degraded),
        step_save_degraded: round(|r| &r.step_save_degraded),
        step_save_queued: round(|r| &r.step_save_queued),
        step_load_short: round(|r| &r.step_load_short),
        presence_shed: round(|r| &r.presence_shed),
        presence_shed_retried: round(|r| &r.presence_shed_retried),
        presence_unsupported: round(|r| &r.presence_unsupported),
        settle_queue_depth: m.settle_queue_depth,
        settle_queue_oldest_age_ms: m.settle_queue_oldest_age_ms,
        settle_jobs_finished: m.settle_jobs_finished,
        orphan_cleanups_reissued: m.orphan_cleanups_reissued,
        orphan_cleanups_abandoned: m.orphan_cleanups_abandoned,
        orphan_cleanups_dropped: m.orphan_cleanups_dropped,
        orphan_cleanups_refused: m.orphan_cleanups_refused,
        orphan_cleanups_expired: m.orphan_cleanups_expired,
        orphan_queue_depth: m.orphan_queue_depth,
        quarantined_reads: m.quarantined_reads,
        transfers_past_deadline: past_deadline,
        load_timed_out: breaker(|b| &b.load_timed_out),
        presence_unanswered: breaker(|b| &b.presence_unanswered),
        load_lookups_lost: breaker(|b| &b.lookups_lost),
        load_breaker_skipped_requests: breaker(|b| &b.skipped_requests),
        load_breaker_trips: breaker(|b| &b.trips),
        load_breaker_probes: breaker(|b| &b.probes),
        load_breaker_closes: breaker(|b| &b.closes),
        load_breaker_open,
        load_round_max_ms,
        bytes_offloaded_per_node: m
            .bytes_offloaded_per_node
            .iter()
            .map(|(&node, &bytes)| (node, bytes))
            .collect(),
        cross_socket_copies: m.cross_socket_copies,
        prepare_load_degraded: m.prepare_load_degraded,
        presence_degraded: m.presence_degraded,
        load_degraded: m.load_degraded,
        load_with_plan_degraded: m.load_with_plan_degraded,
        load_with_plan_expired: m.load_with_plan_expired,
        offload_refused_device_span: m.offload_refused_device_span,
        prepare_load_max_keys: m.prepare_load_max_keys,
        peer_attaches: m.peer_attaches,
        peer_attach_failures: m.peer_attach_failures,
        peers_dropped: m.peers_dropped,
        peer_loads: m.peer_loads,
        peer_load_failures: m.peer_load_failures,
        peer_transfer_failures: m.peer_transfer_failures,
        peer_rounds_while_degraded: m.peer_rounds_while_degraded,
        own_runs_short_of_hint: m.own_runs_short_of_hint,
        // TODO(CLIN-2158): `hints_received` and the hint block counts
        // (`own_run_blocks_short_of_hint`, `peer_blocks_short_of_hint`,
        // `hint_blocks_unserved` and the forgone blocks by reason) are not
        // mirrored, so Mach's dashboards cannot rank the blocks lost to hints.
        // Mirror them once a Mach P2P rollout needs that ranking, and count
        // `hint_blocks_unserved` on the presence path first, which leaves it
        // zero today.
        split_loads: m.split_loads,
        overlapped_peer_lookups: m.overlapped_peer_lookups,
        overlap_reads_moved_by_probe: m.overlap_reads_moved_by_probe,
        overlap_blocks_moved_by_probe: m.overlap_blocks_moved_by_probe,
        own_runs_short_of_probe: m.own_runs_short_of_probe,
        own_run_blocks_short_of_probe: m.own_run_blocks_short_of_probe,
        hinted_lookups: m.hinted_lookups,
        hinted_lookup_ms_total: m.hinted_lookup_ms_total,
        peer_metadata_refreshes: m.peer_metadata_refreshes,
        peer_metadata_refresh_failures: m.peer_metadata_refresh_failures,
        source_touches_sent: m.source_touches_sent,
        source_touches_failed: m.source_touches_failed,
        source_touch_dials: m.source_touch_dials,
        source_touch_redials: m.source_touch_redials,
        source_touch_evictions: m.source_touch_evictions,
        source_touches_skipped: m.source_touches_skipped,
        hints_rejected_by_reason: hints.rejected_by_reason(),
        hints_unused_by_reason: hints.unused_by_reason(),
        peer_lookups_over_budget: m.peer_lookups_over_budget,
        shared_mapping_wait_expired: m.shared_mapping_wait_expired,
        // Not on `ConnectorMetrics`: levels read live off the connector and
        // off this manager, not counters the merge could fold in.
        shared_regions_mapped: levels.regions,
        same_host_configured: levels.configured,
        same_host_fast_path: levels.fast_path,
        hints_held,
        owner_releases_halted: u64::from(m.owner_releases_halted),
    }
}

/// Rate limit for one site's "Mach step waited on dKV" warning, so a slow but
/// answering dKV cannot log on every step.
struct SlowWarning {
    next_ms: AtomicU64,
    suppressed: AtomicU64,
}

impl SlowWarning {
    const fn new() -> Self {
        Self {
            next_ms: AtomicU64::new(0),
            suppressed: AtomicU64::new(0),
        }
    }

    fn admit(&self, now_ms: u64) -> Option<u64> {
        if self
            .next_ms
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                (now_ms >= next).then(|| now_ms.saturating_add(1000))
            })
            .is_ok()
        {
            Some(self.suppressed.swap(0, Ordering::Relaxed))
        } else {
            self.suppressed.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

/// Drive a `block_on` barrier on the owned runtime without nesting. mach's
/// synchronous executor (`run_sync`) calls the data plane from a plain
/// thread, where a direct `block_on` is fine; the async executor (`run`)
/// calls it from a Tokio worker, where nesting a `block_on` panics ("cannot
/// start a runtime from within a runtime"). When already inside a runtime,
/// run the barrier on a dedicated OS thread instead — the owned `Runtime`
/// and connectors are `Send`, and a scoped thread keeps the borrow of the
/// caller's fields sound.
///
/// The spawn only happens on the async `run` path: under mach's synchronous
/// `run_sync` executor `Handle::try_current()` is `Err`, so this runs `f()`
/// inline. On the async path every lookup, post and poll spawns one; if that
/// path becomes hot, use one long-lived worker thread or run the work as tasks
/// on the owned runtime.
///
/// The wait is an NVTX range `dkv.<site> <args>` on the calling thread, so a
/// thread blocked on dKV shows in nsys as a named range rather than an idle
/// gap. `args` and `outcome` run whenever annotations are on, which engine
/// startup turns on whether or not a tool is attached.
pub(crate) fn block_on_unnested<T: Send>(
    site: &'static str,
    args: impl FnOnce() -> String,
    outcome: impl FnOnce(&T) -> String,
    f: impl FnOnce() -> T + Send,
) -> T {
    let _range =
        nvtx::Range::with_dynamic_name(|| format!("dkv.{site} {}", args()), nvtx::color::KV_EXTEND);
    let started = std::time::Instant::now();
    let result = if tokio::runtime::Handle::try_current().is_ok() {
        // TODO(dkv-overlap): this spawns a scoped OS thread per call. dKV runs
        // under overlap too; if that path makes
        // this hot, replace it with one long-lived worker (channel) or run the
        // work as tasks on the owned runtime.
        std::thread::scope(|scope| {
            scope
                .spawn(f)
                .join()
                .expect("dKV data-plane barrier thread panicked")
        })
    } else {
        f()
    };
    // A range's name is fixed when it opens, so what the call returned goes on
    // an empty child range at the end of the wait.
    drop(nvtx::Range::with_dynamic_name(
        || format!("dkv.{site}.result {}", outcome(&result)),
        nvtx::color::KV_EXTEND,
    ));
    let elapsed = started.elapsed();
    if elapsed >= std::time::Duration::from_millis(100) {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        static SITES: [(&str, SlowWarning); 4] = [
            ("poll", SlowWarning::new()),
            ("lookup", SlowWarning::new()),
            ("load_post", SlowWarning::new()),
            ("save_post", SlowWarning::new()),
        ];
        let now = u64::try_from(
            START
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_millis(),
        )
        .unwrap_or(u64::MAX);
        let limiter = SITES.iter().find(|(name, _)| *name == site);
        if let Some(suppressed) = limiter.map_or(Some(0), |(_, l)| l.admit(now)) {
            tracing::warn!(
                site,
                suppressed,
                elapsed_ms = elapsed.as_millis(),
                "Mach step waited on dKV"
            );
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use dkv_connector::RouteTransfers;

    use super::*;

    fn route(blocks: u64, bytes: u64, latency_total_ms: f64, latency_count: u64) -> RouteTransfers {
        RouteTransfers {
            blocks,
            bytes,
            latency_total_ms,
            latency_count,
        }
    }

    #[test]
    fn slow_warnings_are_limited_per_site_and_report_suppressed() {
        let lookup = SlowWarning::new();
        let save = SlowWarning::new();
        assert_eq!(lookup.admit(0), Some(0));
        assert_eq!(lookup.admit(0), None);
        assert_eq!(lookup.admit(999), None);
        assert_eq!(save.admit(999), Some(0));
        assert_eq!(lookup.admit(1000), Some(2));
        assert_eq!(lookup.admit(2000), Some(0));
    }

    /// With annotations off, neither closure runs.
    #[test]
    fn wait_range_names_are_not_built_while_profiling_is_off() {
        nvtx::set_enabled(false);
        let value = block_on_unnested(
            "lookup",
            || unreachable!("range args built with profiling off"),
            |_: &u32| unreachable!("range outcome built with profiling off"),
            || 7_u32,
        );
        assert_eq!(value, 7);
    }

    /// The telemetry mirror must carry every counter across unchanged — a
    /// field silently defaulted here would export as a frozen series, which
    /// dashboards read as "healthy and idle". The transfers must additionally
    /// land under the group's own class label, each under its own route.
    #[test]
    #[allow(clippy::too_many_lines)] // Exhaustive by design: every field must be set.
    fn telemetry_snapshot_mirrors_every_field_and_splits_transfers_by_class() {
        let m = ConnectorMetrics {
            // Not mirrored: the route split below carries the same transfers.
            read_blocks: 1,
            read_bytes: 2,
            write_blocks: 3,
            write_bytes: 4,
            read_transfer_latency_total_ms: 5.0,
            read_transfer_latency_count: 6,
            write_transfer_latency_total_ms: 7.0,
            write_transfer_latency_count: 8,
            // Distinct per route and per field, so a swapped route or field
            // fails here.
            reads_by_route: [
                route(201, 202, 203.0, 204),
                route(209, 210, 211.0, 212),
                route(217, 218, 219.0, 220),
            ],
            writes_by_route: [
                route(205, 206, 207.0, 208),
                route(213, 214, 215.0, 216),
                RouteTransfers::default(),
            ],
            bytes_offloaded_per_node: HashMap::from([(0, 9), (1, 10)]),
            cross_socket_copies: 11,
            prepare_load_degraded: 12,
            load_degraded: 13,
            presence_degraded: 62,
            load_with_plan_degraded: 14,
            offload_refused_device_span: 15,
            offload_capacity_refused: 88,
            // Not mirrored: it counts rounds a dKV older than the connector
            // refused, a rollout-skew signal the connector already warns about.
            offload_refused_missing_addr: 44,
            // Not mirrored: the condition is fixed at the handshake and the
            // connector already warns about it.
            load_refused_unfilled_shards: 45,
            load_with_plan_expired: 16,
            prepare_load_max_keys: 17,
            peer_attaches: 18,
            peer_attach_failures: 19,
            peers_dropped: 20,
            // Not mirrored: the connector logs each redundant install, which
            // only an install outside the attach pump's queue can produce.
            peer_attaches_redundant: 45,
            peer_metadata_refreshes: 46,
            peer_metadata_refresh_failures: 47,
            peer_loads: 21,
            peer_load_failures: 22,
            peer_transfer_failures: 48,
            peer_rounds_while_degraded: 91,
            own_runs_short_of_hint: 92,
            split_loads: 93,
            overlapped_peer_lookups: 94,
            overlap_reads_moved_by_probe: 97,
            overlap_blocks_moved_by_probe: 98,
            own_runs_short_of_probe: 121,
            own_run_blocks_short_of_probe: 122,
            hinted_lookups: 95,
            hinted_lookup_ms_total: 96.0,
            // Not mirrored: Mach's lookups run under the connector lock and
            // never wait for an attach, so these stay zero.
            hinted_attach_waits: 114,
            hinted_attach_wait_ms_total: 115.0,
            hinted_attach_wait_timeouts: 116,
            source_touches_sent: 51,
            source_touches_failed: 52,
            source_touch_dials: 53,
            source_touch_redials: 56,
            source_touch_evictions: 54,
            source_touches_skipped: 55,
            // Not mirrored, since Mach never builds the `Toucher` that counts it.
            touches_deduplicated: 57,
            // Not mirrored: the per-reason call counters carry hint outcomes.
            hints_rejected: 23,
            hints_unused: 24,
            // Not mirrored yet, see the TODO(CLIN-2158) in `to_telemetry_snapshot`.
            hints_received: 97,
            own_run_blocks_short_of_hint: 98,
            peer_blocks_short_of_hint: 99,
            hint_blocks_unserved: 96,
            peer_lookups_over_budget: 40,
            shared_mapping_wait_expired: 39,
            orphan_cleanups_reissued: 35,
            orphan_cleanups_abandoned: 36,
            orphan_cleanups_dropped: 37,
            orphan_cleanups_refused: 88,
            orphan_cleanups_expired: 89,
            // Not mirrored: a lifetime high-water mark, which `delta_from`
            // cannot window. `orphan_queue_depth` is the level exported.
            orphan_cleanups_max_depth: 38,
            orphan_queue_depth: 90,
            quarantined_reads: 113,
            // Read tail and lookup round trips, consumed today only by MAX's
            // scheduler, and not mirrored here yet: this snapshot exports
            // per-window deltas, and the peak cannot go through `delta_from`
            // because the difference of two peaks is not a peak. It needs the
            // absolute-value gauge treatment `prepare_load_max_keys` gets, and
            // the two pairs belong with it rather than half-exported ahead of it.
            // TODO(CLIN-1859): export all five on the mach meter.
            read_transfer_latency_max_ms: 39.0,
            rpc_read_latency_total_ms: 40.0,
            rpc_read_latency_count: 41,
            rpc_acquire_latency_total_ms: 42.0,
            rpc_acquire_latency_count: 43,
            // Background settles must remain visible while step polls return.
            settle_queue_depth: 81,
            settle_queue_oldest_age_ms: 82.0,
            settle_jobs_finished: 83,
            // Mirrored as a 0 or 1 level, since Mach's inline orphan drain
            // can raise it.
            owner_releases_halted: true,
        };
        let round = RoundCounters::new(2);
        round.skipped_contended.store(24, Ordering::Relaxed);
        round.degraded.store(25, Ordering::Relaxed);
        round.step_lookup_degraded.store(84, Ordering::Relaxed);
        round.step_load_degraded.store(85, Ordering::Relaxed);
        round.step_save_degraded.store(86, Ordering::Relaxed);
        round.step_save_queued.store(67, Ordering::Relaxed);
        round.step_load_short.store(87, Ordering::Relaxed);
        round.presence_shed.store(65, Ordering::Relaxed);
        round.presence_unsupported.store(66, Ordering::Relaxed);
        round.presence_shed_retried.store(68, Ordering::Relaxed);
        round.touch_keys[1].store(33, Ordering::Relaxed);
        round.offload_blocks[1].store(34, Ordering::Relaxed);
        let breaker = BreakerCounters::default();
        breaker.load_timed_out.store(26, Ordering::Relaxed);
        breaker.presence_unanswered.store(64, Ordering::Relaxed);
        breaker.lookups_lost.store(31, Ordering::Relaxed);
        breaker.skipped_requests.store(27, Ordering::Relaxed);
        breaker.trips.store(28, Ordering::Relaxed);
        breaker.probes.store(29, Ordering::Relaxed);
        breaker.closes.store(30, Ordering::Relaxed);
        breaker.open.store(1, Ordering::Relaxed);
        breaker.load_round_max_ms.store(32, Ordering::Relaxed);

        // A second group carrying transfer volume plus one merged field, so a
        // replicated total and a first-group-wins merge both fail here.
        let mut sliding = ConnectorMetrics {
            peer_loads: 50,
            settle_queue_depth: 2,
            settle_queue_oldest_age_ms: 90.0,
            settle_jobs_finished: 3,
            orphan_cleanups_refused: 2,
            orphan_queue_depth: 4,
            ..Default::default()
        };
        sliding.reads_by_route[TransferRoute::SameHost as usize] = route(100, 200, 0.0, 0);
        sliding.writes_by_route[TransferRoute::SameHost as usize] = route(300, 400, 0.0, 0);
        let per_group = [("full_attention", m), ("sliding_window", sliding)];

        // 47 rather than a count that matches a group or region index, so a
        // wiring that read the wrong thing cannot land on it by accident. 61
        // and 58 for the same reason, since no other literal in this test is
        // either.
        let levels = SameHostLevels {
            regions: 47,
            configured: 61,
            fast_path: 58,
        };
        let hints = HintCounts {
            rejected: [91, 92, 93, 94],
            unused: [95, 96, 97, 98],
        };
        let mut s = to_telemetry_snapshot(
            &[ReplicaTick {
                round: &round,
                breaker: &breaker,
                per_group: per_group.to_vec(),
            }],
            levels,
            3,
            5,
            &hints,
        );
        s.bytes_offloaded_per_node.sort_unstable();

        assert_eq!(
            s,
            DkvConnectorSnapshot {
                transfers_per_group: BTreeMap::from([
                    (
                        "full_attention",
                        DkvGroupTransfers {
                            routes: [
                                DkvRouteTransfers {
                                    read_blocks: 201,
                                    read_bytes: 202,
                                    read_latency_total_ms: 203.0,
                                    read_latency_count: 204,
                                    write_blocks: 205,
                                    write_bytes: 206,
                                    write_latency_total_ms: 207.0,
                                    write_latency_count: 208,
                                },
                                DkvRouteTransfers {
                                    read_blocks: 209,
                                    read_bytes: 210,
                                    read_latency_total_ms: 211.0,
                                    read_latency_count: 212,
                                    write_blocks: 213,
                                    write_bytes: 214,
                                    write_latency_total_ms: 215.0,
                                    write_latency_count: 216,
                                },
                                DkvRouteTransfers {
                                    read_blocks: 217,
                                    read_bytes: 218,
                                    read_latency_total_ms: 219.0,
                                    read_latency_count: 220,
                                    ..Default::default()
                                },
                            ],
                            offload_capacity_refused: 88,
                        },
                    ),
                    (
                        "sliding_window",
                        DkvGroupTransfers {
                            routes: [
                                DkvRouteTransfers {
                                    read_blocks: 100,
                                    read_bytes: 200,
                                    write_blocks: 300,
                                    write_bytes: 400,
                                    ..Default::default()
                                },
                                DkvRouteTransfers::default(),
                                DkvRouteTransfers::default(),
                            ],
                            offload_capacity_refused: 0,
                        },
                    ),
                ]),
                submitted_per_group: BTreeMap::from([
                    ("full_attention", DkvGroupSubmitted::default()),
                    (
                        "sliding_window",
                        DkvGroupSubmitted {
                            touch_keys: 33,
                            offload_blocks: 34,
                        },
                    ),
                ]),
                bytes_offloaded_per_node: vec![(0, 9), (1, 10)],
                cross_socket_copies: 11,
                prepare_load_degraded: 12,
                presence_degraded: 62,
                load_degraded: 13,
                load_with_plan_degraded: 14,
                load_with_plan_expired: 16,
                offload_refused_device_span: 15,
                prepare_load_max_keys: 17,
                peer_attaches: 18,
                peer_attach_failures: 19,
                peers_dropped: 20,
                peer_loads: 71,
                peer_load_failures: 22,
                peer_transfer_failures: 48,
                peer_rounds_while_degraded: 91,
                own_runs_short_of_hint: 92,
                split_loads: 93,
                overlapped_peer_lookups: 94,
                overlap_reads_moved_by_probe: 97,
                overlap_blocks_moved_by_probe: 98,
                own_runs_short_of_probe: 121,
                own_run_blocks_short_of_probe: 122,
                hinted_lookups: 95,
                hinted_lookup_ms_total: 96.0,
                peer_metadata_refreshes: 46,
                peer_metadata_refresh_failures: 47,
                source_touches_sent: 51,
                source_touches_failed: 52,
                source_touch_dials: 53,
                source_touch_redials: 56,
                source_touch_evictions: 54,
                source_touches_skipped: 55,
                hints_rejected_by_reason: BTreeMap::from([
                    ("unparseable", 91),
                    ("no_group_entry", 92),
                    ("chain_mismatch", 93),
                    ("invalid_source", 94),
                ]),
                hints_unused_by_reason: BTreeMap::from([
                    ("past_end", 95),
                    ("gapped", 96),
                    ("window_ahead", 97),
                    ("window_unaligned", 98),
                ]),
                peer_lookups_over_budget: 40,
                shared_mapping_wait_expired: 39,
                touch_skipped_contended: 24,
                touch_degraded: 25,
                step_lookup_degraded: 84,
                step_load_degraded: 85,
                step_save_degraded: 86,
                step_save_queued: 67,
                step_load_short: 87,
                presence_shed: 65,
                presence_shed_retried: 68,
                presence_unsupported: 66,
                settle_queue_depth: 83,
                settle_queue_oldest_age_ms: 90.0,
                settle_jobs_finished: 86,
                orphan_cleanups_reissued: 35,
                orphan_cleanups_abandoned: 36,
                orphan_cleanups_dropped: 37,
                orphan_cleanups_refused: 90,
                orphan_cleanups_expired: 89,
                orphan_queue_depth: 94,
                quarantined_reads: 113,
                transfers_past_deadline: 5,
                load_timed_out: 26,
                presence_unanswered: 64,
                load_lookups_lost: 31,
                load_breaker_skipped_requests: 27,
                load_breaker_trips: 28,
                load_breaker_probes: 29,
                load_breaker_closes: 30,
                load_breaker_open: 1,
                load_round_max_ms: 32,
                shared_regions_mapped: 47,
                same_host_configured: 61,
                same_host_fast_path: 58,
                hints_held: 3,
                owner_releases_halted: 1,
            }
        );
    }

    /// Hint outcomes sum over every group connector, reason by reason.
    #[test]
    fn hint_counts_sum_every_group_by_reason() {
        let mut hints = HintCounts::default();
        hints.add(&CallMetrics {
            hints_rejected: [1, 0, 2, 0],
            hints_unused: [3, 0, 0, 4],
            ..Default::default()
        });
        hints.add(&CallMetrics {
            hints_rejected: [0, 5, 2, 0],
            hints_unused: [6, 7, 0, 0],
            ..Default::default()
        });

        assert_eq!(hints.rejected_by_reason()["chain_mismatch"], 4);
        assert_eq!(hints.rejected_by_reason()["no_group_entry"], 5);
        assert_eq!(hints.unused_by_reason()["past_end"], 9);
        assert_eq!(hints.unused_by_reason()["window_unaligned"], 4);
    }

    /// The round max is taken, not read: the next export reports the next
    /// interval's rounds, not one early spike for the life of the process.
    #[test]
    fn the_round_max_gauge_is_cleared_by_the_export_that_reads_it() {
        let round = RoundCounters::new(1);
        let breaker = BreakerCounters::default();
        breaker.load_round_max_ms.store(32, Ordering::Relaxed);
        let per_group = [("full_attention", ConnectorMetrics::default())];

        let levels = SameHostLevels::default();
        assert_eq!(
            to_telemetry_snapshot(
                &[ReplicaTick {
                    round: &round,
                    breaker: &breaker,
                    per_group: per_group.to_vec(),
                }],
                levels,
                0,
                0,
                &HintCounts::default()
            )
            .load_round_max_ms,
            32
        );
        assert_eq!(breaker.load_round_max_ms.load(Ordering::Relaxed), 0);
        assert_eq!(
            to_telemetry_snapshot(
                &[ReplicaTick {
                    round: &round,
                    breaker: &breaker,
                    per_group: per_group.to_vec(),
                }],
                levels,
                0,
                0,
                &HintCounts::default()
            )
            .load_round_max_ms,
            0
        );
    }

    /// One data-parallel replica's counters, each set from `base` so a
    /// replica's totals are told apart from the other's.
    fn replica_counters(base: u64) -> (RoundCounters, BreakerCounters) {
        let round = RoundCounters::new(1);
        round.skipped_contended.store(base + 1, Ordering::Relaxed);
        round.presence_shed.store(base + 2, Ordering::Relaxed);
        round.touch_keys[0].store(base + 3, Ordering::Relaxed);
        round.offload_blocks[0].store(base + 4, Ordering::Relaxed);

        let breaker = BreakerCounters::default();
        breaker.load_timed_out.store(base + 5, Ordering::Relaxed);
        breaker.trips.store(base + 6, Ordering::Relaxed);
        breaker.open.store(1, Ordering::Relaxed);
        breaker.load_round_max_ms.store(base + 7, Ordering::Relaxed);

        (round, breaker)
    }

    /// One replica's connector metrics, scaled by `base`.
    fn replica_metrics(base: u64) -> ConnectorMetrics {
        let mut m = ConnectorMetrics {
            peer_loads: base + 14,
            prepare_load_max_keys: base + 15,
            ..Default::default()
        };
        m.reads_by_route[TransferRoute::PeerNixl as usize] =
            route(base + 10, (base + 11) << 20, 0.0, 0);
        m.writes_by_route[TransferRoute::SameHost as usize] =
            route(base + 12, (base + 13) << 20, 0.0, 0);
        m
    }

    /// Two data-parallel replicas export one snapshot, where counters and levels
    /// are summed, transfers stay keyed by class, and the round max is the
    /// larger replica's.
    #[test]
    fn two_replicas_export_one_summed_snapshot() {
        let (round_a, breaker_a) = replica_counters(100);
        let (round_b, breaker_b) = replica_counters(1000);

        let s = to_telemetry_snapshot(
            &[
                ReplicaTick {
                    round: &round_a,
                    breaker: &breaker_a,
                    per_group: vec![("full_attention", replica_metrics(100))],
                },
                ReplicaTick {
                    round: &round_b,
                    breaker: &breaker_b,
                    per_group: vec![("full_attention", replica_metrics(1000))],
                },
            ],
            SameHostLevels::default(),
            0,
            0,
            &HintCounts::default(),
        );

        let full = s.transfers_per_group["full_attention"];
        assert_eq!(
            *full.via(DkvTransferRoute::PeerNixl),
            DkvRouteTransfers {
                read_blocks: 110 + 1010,
                read_bytes: (111 + 1011) << 20,
                ..Default::default()
            }
        );
        assert_eq!(
            *full.via(DkvTransferRoute::SameHost),
            DkvRouteTransfers {
                write_blocks: 112 + 1012,
                write_bytes: (113 + 1013) << 20,
                ..Default::default()
            }
        );
        assert_eq!(
            s.submitted_per_group["full_attention"],
            DkvGroupSubmitted {
                touch_keys: 103 + 1003,
                offload_blocks: 104 + 1004,
            }
        );
        assert_eq!(s.touch_skipped_contended, 101 + 1001);
        assert_eq!(s.presence_shed, 102 + 1002);
        assert_eq!(s.load_timed_out, 105 + 1005);
        assert_eq!(s.load_breaker_trips, 106 + 1006);
        assert_eq!(
            s.load_breaker_open, 1,
            "a 0/1 level, open when any replica's is"
        );
        assert_eq!(
            s.prepare_load_max_keys, 1015,
            "the larger replica's high-water mark"
        );
        assert_eq!(s.load_round_max_ms, 1007, "the larger replica's max");
        assert_eq!(s.peer_loads, 114 + 1014);
        assert_eq!(
            breaker_a.load_round_max_ms.load(Ordering::Relaxed),
            0,
            "every replica's round max is cleared by the export"
        );
        assert_eq!(breaker_b.load_round_max_ms.load(Ordering::Relaxed), 0);
    }

    /// With two replicas and no transfers, consecutive exports are identical,
    /// so the process-wide delta telemetry takes between them is zero. One
    /// snapshot per replica instead alternates between the replicas' totals,
    /// so every counter grows by their difference each tick with nothing
    /// moving.
    #[test]
    fn idle_replicas_export_identical_consecutive_snapshots() {
        let (round_a, breaker_a) = replica_counters(100);
        let (round_b, breaker_b) = replica_counters(1000);
        let export = || {
            to_telemetry_snapshot(
                &[
                    ReplicaTick {
                        round: &round_a,
                        breaker: &breaker_a,
                        per_group: vec![("full_attention", replica_metrics(100))],
                    },
                    ReplicaTick {
                        round: &round_b,
                        breaker: &breaker_b,
                        per_group: vec![("full_attention", replica_metrics(1000))],
                    },
                ],
                SameHostLevels::default(),
                0,
                0,
                &HintCounts::default(),
            )
        };

        // telemetry diffs each export against the one before it, so the bytes
        // it reports are the sum of these deltas
        let reported_read_bytes = |exports: &[DkvConnectorSnapshot]| -> u64 {
            exports
                .windows(2)
                .map(|pair| {
                    pair[1].delta_from(&pair[0]).transfers_per_group["full_attention"]
                        .via(DkvTransferRoute::PeerNixl)
                        .read_bytes
                })
                .sum()
        };

        let summed: Vec<_> = (0..4).map(|_| export()).collect();
        assert_eq!(
            reported_read_bytes(&summed),
            0,
            "no transfer moved, so no read bytes are reported"
        );

        // one snapshot per replica, each diffed against the other's
        let one_replica = |round: &RoundCounters, breaker: &BreakerCounters, base: u64| {
            to_telemetry_snapshot(
                &[ReplicaTick {
                    round,
                    breaker,
                    per_group: vec![("full_attention", replica_metrics(base))],
                }],
                SameHostLevels::default(),
                0,
                0,
                &HintCounts::default(),
            )
        };
        let alternating = [
            one_replica(&round_a, &breaker_a, 100),
            one_replica(&round_b, &breaker_b, 1000),
            one_replica(&round_a, &breaker_a, 100),
            one_replica(&round_b, &breaker_b, 1000),
        ];
        assert_eq!(
            reported_read_bytes(&alternating),
            2 * ((1011 - 111) << 20),
            "alternating replicas report their difference on every other tick"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn ticker_ticks_immediately_then_periodically_until_cancelled() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        let ticks = Arc::new(AtomicUsize::new(0));
        let stop = CancellationToken::new();
        let task_ticks = Arc::clone(&ticks);
        let task_stop = stop.clone();
        let task = tokio::spawn(async move {
            run_ticker(METRICS_EXPORT_INTERVAL, task_stop, move || {
                task_ticks.fetch_add(1, Ordering::SeqCst);
                std::future::ready(())
            })
            .await;
        });

        tokio::task::yield_now().await;
        assert_eq!(
            ticks.load(Ordering::SeqCst),
            1,
            "first tick fires immediately"
        );

        tokio::time::advance(METRICS_EXPORT_INTERVAL).await;
        tokio::task::yield_now().await;
        assert_eq!(
            ticks.load(Ordering::SeqCst),
            2,
            "ticks continue while the scheduler is idle"
        );

        stop.cancel();
        tokio::time::advance(METRICS_EXPORT_INTERVAL).await;
        tokio::task::yield_now().await;
        assert_eq!(
            ticks.load(Ordering::SeqCst),
            2,
            "cancellation stops further ticks"
        );
        task.await.expect("ticker task");
    }

    #[tokio::test(start_paused = true)]
    async fn ticker_cancel_before_first_poll_ticks_nothing() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        let ticks = Arc::new(AtomicUsize::new(0));
        let stop = CancellationToken::new();
        stop.cancel();
        run_ticker(METRICS_EXPORT_INTERVAL, stop, || {
            ticks.fetch_add(1, Ordering::SeqCst);
            std::future::ready(())
        })
        .await;
        assert_eq!(ticks.load(Ordering::SeqCst), 0);
    }

    /// The route labels Mach exports are the connector's own route names.
    #[test]
    fn telemetry_routes_carry_the_connector_route_names() {
        for route in TransferRoute::ALL {
            assert_eq!(telemetry_route(route).label(), route.name());
        }
    }

    #[test]
    fn every_group_gets_an_entry_even_with_no_transfers() {
        let idle = ConnectorMetrics::default();
        let mut busy = ConnectorMetrics::default();
        busy.writes_by_route[TransferRoute::SameHost as usize] = route(4, 400, 0.0, 0);
        let by_class = transfers_by_class(&[("full_attention", idle), ("sliding_window", busy)]);

        assert_eq!(
            by_class["full_attention"],
            DkvGroupTransfers::default(),
            "an idle class registers at zero rather than dropping out"
        );
        assert_eq!(
            by_class["sliding_window"]
                .via(DkvTransferRoute::SameHost)
                .write_blocks,
            4
        );
    }

    /// A windowed group that offloads while touching nothing is the state the
    /// per-class split exists to make readable; both counters must survive the
    /// group-index-to-class mapping.
    #[test]
    fn submitted_work_keys_by_class_including_an_empty_touch_set() {
        let counters = RoundCounters {
            touch_keys: vec![AtomicU64::new(40), AtomicU64::new(0)],
            offload_blocks: vec![AtomicU64::new(38), AtomicU64::new(48)],
            ..RoundCounters::default()
        };
        let by_class = submitted_by_class(
            &counters,
            &[
                ("full_attention", ConnectorMetrics::default()),
                ("sliding_window", ConnectorMetrics::default()),
            ],
        );

        assert_eq!(by_class["full_attention"].touch_keys, 40);
        assert_eq!(by_class["sliding_window"].touch_keys, 0);
        assert_eq!(by_class["sliding_window"].offload_blocks, 48);
    }
}
