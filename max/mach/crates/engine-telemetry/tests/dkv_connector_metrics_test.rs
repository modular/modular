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
//! dKV connector snapshot export, scraped from a real registry.

use std::collections::BTreeMap;

use engine_telemetry::metrics::{
    DkvConnectorSnapshot, DkvGroupSubmitted, DkvGroupTransfers, DkvRouteTransfers,
    DkvTransferRoute, record_dkv_connector_metrics,
};

/// The recorder receives CUMULATIVE snapshots but the instruments are
/// counters, so consecutive snapshots must export the lifetime totals once —
/// not once per emission. Feeding the same snapshot twice and then a grown one
/// pins the delta bookkeeping, the Prometheus name mangling (dots to
/// underscores, `ms` to `_milliseconds`, `_total` on counters), and the
/// direction/outcome/group/route label fan-out.
#[tokio::test]
#[allow(clippy::too_many_lines)] // Flat populate-then-assert-every-series list.
async fn cumulative_snapshots_export_totals_once() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry();

    // Exported value for the sample whose metric name is exactly `name` and
    // whose label set contains `label` (empty matches any), via the text
    // exposition — exact matching so a wrong name cannot hide behind a
    // substring (see batch_throughput_test.rs).
    let sample_with = |name: &str, labels: &[&str]| -> Option<f64> {
        let mut buf = String::new();
        prometheus::TextEncoder::new()
            .encode_utf8(&registry.gather(), &mut buf)
            .unwrap();
        buf.lines()
            .filter(|line| !line.starts_with('#'))
            .find(|line| {
                line.split(['{', ' ']).next() == Some(name)
                    && labels.iter().all(|label| line.contains(label))
            })
            .and_then(|line| line.rsplit_once(' '))
            .and_then(|(_, value)| value.parse::<f64>().ok())
    };
    let sample = |name: &str, label: &str| sample_with(name, &[label]);
    // A KV class whose transfers all went over the same-host route.
    let same_host = |moved: DkvRouteTransfers| {
        let mut transfers = DkvGroupTransfers::default();
        *transfers.via_mut(DkvTransferRoute::SameHost) = moved;
        transfers
    };

    // Before any KV class reports, the timing pair already exports every
    // route at zero, so its rate() is defined from bring-up.
    record_dkv_connector_metrics(0, &DkvConnectorSnapshot::default());
    for route in DkvTransferRoute::ALL {
        let route = format!("route=\"{}\"", route.label());
        for direction in ["direction=\"read\"", "direction=\"write\""] {
            assert_eq!(
                sample_with("dkv_connector_transfer_count_total", &[direction, &route]),
                Some(0.0),
                "{direction} {route} before any class reports"
            );
        }
    }

    // Every field nonzero except `load_degraded`, which pins that an
    // untouched label variant still exports (at zero). A field left at zero
    // here could hide a misspelled instrument name or a dropped emission.
    let first = DkvConnectorSnapshot {
        transfers_per_group: BTreeMap::from([
            (
                "full_attention",
                DkvGroupTransfers {
                    routes: [
                        DkvRouteTransfers {
                            read_blocks: 8,
                            read_bytes: 4096,
                            read_latency_total_ms: 10.0,
                            read_latency_count: 4,
                            write_blocks: 3,
                            write_bytes: 1024,
                            write_latency_total_ms: 6.5,
                            write_latency_count: 2,
                        },
                        DkvRouteTransfers::default(),
                        DkvRouteTransfers {
                            read_blocks: 2,
                            read_bytes: 1024,
                            read_latency_total_ms: 4.0,
                            read_latency_count: 1,
                            ..Default::default()
                        },
                    ],
                    offload_capacity_refused: 6,
                },
            ),
            // A class that has moved nothing yet.
            ("sliding_window", DkvGroupTransfers::default()),
            // A class that never moves anything.
            ("mla", DkvGroupTransfers::default()),
        ]),
        submitted_per_group: BTreeMap::from([
            (
                "full_attention",
                DkvGroupSubmitted {
                    touch_keys: 40,
                    offload_blocks: 3,
                },
            ),
            // The class this split exists for: it writes but touches nothing.
            (
                "sliding_window",
                DkvGroupSubmitted {
                    touch_keys: 0,
                    offload_blocks: 48,
                },
            ),
            ("mla", DkvGroupSubmitted::default()),
        ]),
        bytes_offloaded_per_node: vec![(0, 1024)],
        cross_socket_copies: 5,
        prepare_load_degraded: 1,
        presence_degraded: 19,
        load_degraded: 0,
        load_with_plan_degraded: 2,
        load_with_plan_expired: 3,
        offload_refused_device_span: 4,
        touch_skipped_contended: 10,
        touch_degraded: 11,
        step_lookup_degraded: 15,
        step_load_degraded: 16,
        step_save_degraded: 17,
        step_save_queued: 3,
        step_load_short: 18,
        presence_shed: 22,
        presence_shed_retried: 24,
        presence_unsupported: 23,
        settle_queue_depth: 9,
        settle_queue_oldest_age_ms: 20.5,
        settle_jobs_finished: 30,
        orphan_cleanups_reissued: 3,
        orphan_cleanups_abandoned: 1,
        orphan_cleanups_dropped: 0,
        orphan_cleanups_refused: 2,
        orphan_cleanups_expired: 1,
        expired_leases_released: 2,
        expired_lease_keys_released: 300,
        orphan_queue_depth: 6,
        quarantined_reads: 3,
        transfers_past_deadline: 4,
        source_touches_sent: 2,
        source_touches_failed: 3,
        source_touch_dials: 4,
        source_touch_redials: 2,
        source_touch_evictions: 5,
        source_touches_skipped: 6,
        load_timed_out: 12,
        presence_unanswered: 21,
        load_lookups_lost: 14,
        load_breaker_skipped_requests: 13,
        load_breaker_trips: 1,
        load_breaker_probes: 2,
        load_breaker_closes: 0,
        load_breaker_open: 1,
        load_round_max_ms: 41,
        prepare_load_max_keys: 32,
        peer_attaches: 6,
        peer_attach_failures: 7,
        peers_dropped: 8,
        peer_loads: 2,
        peer_load_failures: 1,
        peer_transfer_failures: 4,
        peer_rounds_while_degraded: 3,
        own_runs_short_of_hint: 2,
        split_loads: 5,
        overlapped_peer_lookups: 4,
        overlap_reads_moved_by_probe: 2,
        overlap_blocks_moved_by_probe: 5,
        own_runs_short_of_probe: 1,
        own_run_blocks_short_of_probe: 3,
        hinted_lookups: 6,
        hinted_lookup_ms_total: 9.5,
        peer_metadata_refreshes: 6,
        peer_metadata_refresh_failures: 1,
        hints_rejected_by_reason: BTreeMap::from([("chain_mismatch", 9), ("unparseable", 2)]),
        hints_unused_by_reason: BTreeMap::from([("past_end", 4), ("gapped", 1)]),
        peer_lookups_over_budget: 3,
        shared_mapping_wait_expired: 2,
        shared_regions_mapped: 8,
        same_host_configured: 2,
        same_host_fast_path: 2,
        hints_held: 5,
        owner_releases_halted: 1,
    };
    record_dkv_connector_metrics(0, &first);
    // Unchanged totals: must add nothing.
    record_dkv_connector_metrics(0, &first);
    // Growth: only the increase lands.
    let mut second = first.clone();
    second.bytes_offloaded_per_node = vec![(0, 1024), (1, 512)];
    second.prepare_load_max_keys = 48;
    second.settle_queue_depth = 4;
    second.settle_queue_oldest_age_ms = 10.5;
    second.settle_jobs_finished = 35;
    second.orphan_cleanups_reissued = 8;
    second.orphan_cleanups_abandoned = 2;
    second.orphan_cleanups_dropped = 1;
    second.orphan_cleanups_refused = 5;
    second.orphan_cleanups_expired = 4;
    second.expired_leases_released = 5;
    second.expired_lease_keys_released = 700;
    // A level that drained between exports, so a diff would read 0.
    second.orphan_queue_depth = 2;
    second.quarantined_reads = 1;
    second.transfers_past_deadline = 2;
    second.source_touches_sent = 7;
    second.source_touches_failed = 8;
    second.source_touch_dials = 9;
    second.source_touch_redials = 5;
    second.source_touch_evictions = 10;
    second.source_touches_skipped = 11;
    second.shared_mapping_wait_expired = 5;
    second.peer_lookups_over_budget = 11;
    second.hints_unused_by_reason = BTreeMap::from([("past_end", 6), ("gapped", 1)]);
    second.peer_transfer_failures = 7;
    second.peer_rounds_while_degraded = 8;
    second.own_runs_short_of_hint = 7;
    second.split_loads = 12;
    second.step_save_queued = 8;
    second.presence_shed_retried = 26;
    second.overlapped_peer_lookups = 9;
    second.overlap_reads_moved_by_probe = 6;
    second.overlap_blocks_moved_by_probe = 13;
    second.own_runs_short_of_probe = 4;
    second.own_run_blocks_short_of_probe = 11;
    second.hinted_lookups = 10;
    second.hinted_lookup_ms_total = 15.25;
    // The level goes DOWN: one of the process's group connectors lost its
    // mappings between exports. Deliberately not zero -- a saturating diff of
    // 0 against 8 is also zero, and would export a "correct" value for the
    // wrong reason.
    second.shared_regions_mapped = 4;
    // One of the two connectors configured for the same-host fast path left
    // it, again stepping to 1 rather than 0 so that only the carried absolute
    // can produce the expected value. The denominator does not move, so it
    // must not diff to zero either.
    second.same_host_fast_path = 1;
    // Same reasoning for the hint level: the engine drained some of its hinted
    // requests between exports, and a saturating diff would report 0 and read
    // as "nothing held".
    second.hints_held = 2;
    second.transfers_per_group = BTreeMap::from([
        (
            "full_attention",
            DkvGroupTransfers {
                routes: [
                    DkvRouteTransfers {
                        read_blocks: 11,
                        read_bytes: 6144,
                        read_latency_total_ms: 12.0,
                        read_latency_count: 5,
                        write_blocks: 3,
                        write_bytes: 1024,
                        write_latency_total_ms: 6.5,
                        write_latency_count: 2,
                    },
                    DkvRouteTransfers::default(),
                    DkvRouteTransfers {
                        read_blocks: 4,
                        read_bytes: 2048,
                        read_latency_total_ms: 9.0,
                        read_latency_count: 2,
                        ..Default::default()
                    },
                ],
                offload_capacity_refused: 9,
            },
        ),
        (
            "sliding_window",
            same_host(DkvRouteTransfers {
                write_blocks: 5,
                write_bytes: 2048,
                write_latency_total_ms: 2.0,
                write_latency_count: 1,
                ..Default::default()
            }),
        ),
        ("mla", DkvGroupTransfers::default()),
    ]);
    second.submitted_per_group = BTreeMap::from([
        (
            "full_attention",
            DkvGroupSubmitted {
                touch_keys: 40,
                offload_blocks: 3,
            },
        ),
        (
            "sliding_window",
            DkvGroupSubmitted {
                touch_keys: 11,
                offload_blocks: 59,
            },
        ),
        ("mla", DkvGroupSubmitted::default()),
    ]);
    record_dkv_connector_metrics(0, &second);

    for (event, expected) in [
        ("sent", 7.0),
        ("failed", 8.0),
        ("dial", 9.0),
        ("redial", 5.0),
        ("eviction", 10.0),
        ("skipped", 11.0),
    ] {
        assert_eq!(
            sample(
                "dkv_connector_source_touch_activity_count_total",
                &format!("event=\"{event}\"")
            ),
            Some(expected)
        );
    }
    assert_eq!(sample("dkv_connector_settle_queue_depth", ""), Some(4.0));
    assert_eq!(
        sample("dkv_connector_settle_queue_oldest_age_ms", ""),
        Some(10.5)
    );
    assert_eq!(
        sample("dkv_connector_settle_jobs_finished_total", ""),
        Some(35.0)
    );
    for (outcome, expected) in [
        ("reissued", 8.0),
        ("abandoned", 2.0),
        ("dropped", 1.0),
        ("refused", 5.0),
        ("expired", 4.0),
    ] {
        assert_eq!(
            sample(
                &format!("dkv_connector_orphan_cleanups_{outcome}_total"),
                ""
            ),
            Some(expected),
            "{outcome}"
        );
    }
    assert_eq!(
        sample("dkv_connector_expired_leases_released_total", ""),
        Some(5.0)
    );
    assert_eq!(
        sample("dkv_connector_expired_lease_keys_released_total", ""),
        Some(700.0)
    );
    assert_eq!(sample("dkv_connector_orphan_queue_depth", ""), Some(2.0));
    assert_eq!(sample("dkv_connector_quarantined_reads", ""), Some(1.0));
    assert_eq!(
        sample("dkv_connector_transfers_past_deadline", ""),
        Some(2.0)
    );
    let full = "group=\"full_attention\"";
    let windowed = "group=\"sliding_window\"";
    let on_same_host = "route=\"same_host\"";
    let on_peer = "route=\"peer_nixl\"";
    assert_eq!(
        sample_with("dkv_connector_read_blocks_total", &[full, on_same_host]),
        Some(11.0),
        "cumulative total exported once, not once per emission"
    );
    assert_eq!(
        sample_with("dkv_connector_read_bytes_total", &[full, on_same_host]),
        Some(6144.0)
    );
    assert_eq!(
        sample_with("dkv_connector_read_blocks_total", &[full, on_peer]),
        Some(4.0),
        "each route exports its own volume"
    );
    assert_eq!(
        sample_with("dkv_connector_read_bytes_total", &[full, on_peer]),
        Some(2048.0)
    );
    assert_eq!(
        sample_with("dkv_connector_write_blocks_total", &[full, on_same_host]),
        Some(3.0)
    );
    assert_eq!(
        sample_with("dkv_connector_write_bytes_total", &[full, on_same_host]),
        Some(1024.0)
    );
    assert_eq!(
        sample("dkv_connector_offload_capacity_refused_total", full),
        Some(9.0)
    );
    assert_eq!(
        sample("dkv_connector_touch_keys_total", windowed),
        Some(11.0),
        "a windowed class that starts touching must be visible without a redeploy",
    );
    assert_eq!(
        sample("dkv_connector_offload_blocks_submitted_total", windowed),
        Some(59.0),
        "what the engine submitted is counted even when nothing landed",
    );
    // The windowed class: the write share the split exists to expose.
    assert_eq!(
        sample_with(
            "dkv_connector_write_blocks_total",
            &[windowed, on_same_host]
        ),
        Some(5.0),
        "write volume splits by KV class, so the windowed share is visible"
    );
    assert_eq!(
        sample_with("dkv_connector_write_bytes_total", &[windowed, on_same_host]),
        Some(2048.0),
        "bytes split too: per-class block sizes differ, so blocks alone do not compare"
    );
    assert_eq!(
        sample_with("dkv_connector_read_blocks_total", &[windowed, on_same_host]),
        Some(0.0)
    );
    assert_eq!(
        sample_with("dkv_connector_read_bytes_total", &[windowed, on_same_host]),
        Some(0.0)
    );
    // The always-idle class and the unused route: still every series, all
    // zero.
    for name in [
        "dkv_connector_read_blocks_total",
        "dkv_connector_read_bytes_total",
        "dkv_connector_write_blocks_total",
        "dkv_connector_write_bytes_total",
    ] {
        for route in DkvTransferRoute::ALL {
            let route = format!("route=\"{}\"", route.label());
            assert_eq!(
                sample_with(name, &["group=\"mla\"", &route]),
                Some(0.0),
                "{name} for mla {route}"
            );
        }
        assert_eq!(
            sample_with(name, &[full, "route=\"owner_nixl\""]),
            Some(0.0),
            "{name} for the unused route"
        );
    }
    assert_eq!(
        sample(
            "dkv_connector_offload_capacity_refused_total",
            "group=\"mla\""
        ),
        Some(0.0)
    );
    // The timing pair sums over the KV classes within each route.
    for (direction, route, latency_ms, count) in [
        ("read", "same_host", 12.0, 5.0),
        ("read", "peer_nixl", 9.0, 2.0),
        ("read", "owner_nixl", 0.0, 0.0),
        ("write", "same_host", 8.5, 3.0),
        ("write", "peer_nixl", 0.0, 0.0),
    ] {
        let direction_label = format!("direction=\"{direction}\"");
        let route_label = format!("route=\"{route}\"");
        let labels = [direction_label.as_str(), route_label.as_str()];
        assert_eq!(
            sample_with("dkv_connector_transfer_latency_milliseconds_total", &labels),
            Some(latency_ms),
            "{direction} latency via {route}"
        );
        assert_eq!(
            sample_with("dkv_connector_transfer_count_total", &labels),
            Some(count),
            "{direction} count via {route}"
        );
    }
    assert_eq!(
        sample("dkv_connector_offloaded_bytes_total", "numa_node=\"0\""),
        Some(1024.0)
    );
    assert_eq!(
        sample("dkv_connector_offloaded_bytes_total", "numa_node=\"1\""),
        Some(512.0)
    );
    // Gauge: last absolute value, not a sum.
    assert_eq!(
        sample("dkv_connector_prepare_load_max_keys", ""),
        Some(48.0)
    );
    assert_eq!(
        sample("dkv_connector_cross_socket_copy_count_total", ""),
        Some(5.0)
    );
    assert_eq!(
        sample("dkv_connector_peer_load_count_total", "outcome=\"success\""),
        Some(2.0)
    );
    assert_eq!(
        sample("dkv_connector_peer_load_count_total", "outcome=\"failure\""),
        Some(1.0)
    );
    assert_eq!(
        sample(
            "dkv_connector_peer_attach_count_total",
            "outcome=\"success\""
        ),
        Some(6.0)
    );
    assert_eq!(
        sample(
            "dkv_connector_peer_attach_count_total",
            "outcome=\"failure\""
        ),
        Some(7.0)
    );
    assert_eq!(sample("dkv_connector_peer_drop_count_total", ""), Some(8.0));
    // A stale peer fails its own reads and is refreshed instead of degrading
    // the connector, so these are the only trace it leaves. 4 then 7, so the
    // export is the delta and not the sum of the two totals.
    assert_eq!(
        sample("dkv_connector_peer_transfer_failure_count_total", ""),
        Some(7.0)
    );
    // 3 then 8, so the export is the delta and not the sum of the totals.
    assert_eq!(
        sample("dkv_connector_peer_round_while_degraded_count_total", ""),
        Some(8.0)
    );
    // The overlapped lookup's counters, each grown between exports, so the
    // export is the later total and not the sum of the two.
    assert_eq!(
        sample("dkv_connector_own_run_short_of_hint_count_total", ""),
        Some(7.0)
    );
    assert_eq!(
        sample("dkv_connector_split_load_count_total", ""),
        Some(12.0)
    );
    assert_eq!(
        sample("dkv_connector_step_save_queued_count_total", ""),
        Some(8.0)
    );
    assert_eq!(
        sample("dkv_connector_presence_shed_retry_count_total", ""),
        Some(26.0)
    );
    assert_eq!(
        sample("dkv_connector_overlapped_peer_lookup_count_total", ""),
        Some(9.0)
    );
    assert_eq!(
        sample("dkv_connector_probe_moved_overlap_count_total", ""),
        Some(6.0)
    );
    assert_eq!(
        sample("dkv_connector_probe_moved_overlap_block_count_total", ""),
        Some(13.0)
    );
    assert_eq!(
        sample("dkv_connector_own_run_short_of_probe_count_total", ""),
        Some(4.0)
    );
    assert_eq!(
        sample("dkv_connector_own_block_short_of_probe_count_total", ""),
        Some(11.0)
    );
    assert_eq!(
        sample("dkv_connector_hinted_lookup_count_total", ""),
        Some(10.0)
    );
    assert_eq!(
        sample("dkv_connector_hinted_lookup_latency_milliseconds_total", ""),
        Some(15.25)
    );
    assert_eq!(
        sample(
            "dkv_connector_peer_metadata_refresh_count_total",
            "outcome=\"success\""
        ),
        Some(6.0)
    );
    assert_eq!(
        sample(
            "dkv_connector_peer_metadata_refresh_count_total",
            "outcome=\"failure\""
        ),
        Some(1.0),
        "a refused reload strands the peer, so it needs its own series"
    );
    assert_eq!(
        sample(
            "dkv_connector_hint_rejected_count_total",
            "reason=\"chain_mismatch\""
        ),
        Some(9.0)
    );
    // Normal traffic: its own family, and a series per reason.
    assert_eq!(
        sample(
            "dkv_connector_hint_unused_count_total",
            "reason=\"past_end\""
        ),
        Some(6.0)
    );
    assert_eq!(
        sample("dkv_connector_hint_unused_count_total", "reason=\"gapped\""),
        Some(1.0)
    );
    // Slow peers, not wrong hints: the round gave up its remaining peer
    // lookups to stay inside the engine's budget. 3 then 11, so the export is
    // the delta and not the later total.
    assert_eq!(
        sample("dkv_connector_peer_lookup_over_budget_count_total", ""),
        Some(11.0)
    );
    // A replica that lost the same-host fast path: its own series, because a
    // fail-open count says only that the replica served misses, not that a
    // lost mapping race is why.
    assert_eq!(
        sample("dkv_connector_shared_mapping_wait_expired_count_total", ""),
        Some(5.0)
    );
    // The level, which the counter cannot stand in for: it reports the CURRENT
    // state, so it must follow the snapshot down rather than diff to zero and
    // read as unchanged.
    assert_eq!(
        sample("dkv_connector_shared_regions_mapped", ""),
        Some(4.0),
        "the same-host mapping level is a level, not a delta"
    );
    // The same-host pair, by exact name. Nothing else catches a forgotten
    // `.record`, since the snapshot literals only force the field and the
    // instrument to exist.
    assert_eq!(
        sample("dkv_connector_same_host_configured", ""),
        Some(2.0),
        "the configured level is a level, not a delta"
    );
    assert_eq!(
        sample("dkv_connector_same_host_fast_path", ""),
        Some(1.0),
        "the fast-path level is a level, not a delta"
    );
    // The hint level, for the same reason: it is the release-build signature of
    // a hint stamped for a request that never reaches `request_finished`, so it
    // has to follow the snapshot down as well as up.
    assert_eq!(
        sample("dkv_connector_hints_held", ""),
        Some(2.0),
        "the held-hint level is a level, not a delta"
    );
    // The halt stays up across both exports, so only the carried absolute
    // reads 1 here. A diff would read 0 and look healthy.
    assert_eq!(
        sample("dkv_connector_owner_releases_halted", ""),
        Some(1.0),
        "the owner release halt is a level, not a delta"
    );
    // The complete fail-open kind fan-out, including one kind never
    // incremented: its series must still exist (at zero) so rate() is
    // well-defined before the first fail-open.
    for (kind, expected) in [
        ("prepare_load_degraded", 1.0),
        ("presence_degraded", 19.0),
        ("load_degraded", 0.0),
        ("load_with_plan_degraded", 2.0),
        ("load_with_plan_expired", 3.0),
        ("offload_refused_device_span", 4.0),
        ("touch_skipped_contended", 10.0),
        ("touch_degraded", 11.0),
        ("step_lookup_degraded", 15.0),
        ("step_load_degraded", 16.0),
        ("step_save_degraded", 17.0),
        ("step_load_short", 18.0),
        ("load_timed_out", 12.0),
        ("presence_unanswered", 21.0),
        ("presence_shed", 22.0),
        ("presence_unsupported", 23.0),
        ("load_lookup_lost", 14.0),
        ("load_breaker_skipped", 13.0),
    ] {
        assert_eq!(
            sample(
                "dkv_connector_fail_open_count_total",
                &format!("kind=\"{kind}\"")
            ),
            Some(expected),
            "fail-open kind {kind}"
        );
    }
    assert_eq!(
        sample("dkv_connector_load_breaker_open", ""),
        Some(1.0),
        "the breaker's current state is a level, not trips minus closes"
    );
    assert_eq!(
        sample("dkv_connector_load_round_max_ms", ""),
        Some(41.0),
        "the round high-water is a level too, not a per-interval delta"
    );
    // `close` never fired here, so its series must still exist at zero.
    for (transition, expected) in [("trip", 1.0), ("probe", 2.0), ("close", 0.0)] {
        assert_eq!(
            sample(
                "dkv_connector_load_breaker_transition_count_total",
                &format!("transition=\"{transition}\"")
            ),
            Some(expected),
            "breaker transition {transition}"
        );
    }
}
