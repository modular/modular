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

// The shared fixture also supports generation and startup tests.
#![allow(dead_code, unused_imports)]

use engine_core::{
    Submission, SubmitKind, TextSubmit,
    engine_handle::{ExportRelease, KvExportHandle},
};
include!("pipeline/support.rs");

use engine_core::disagg::{Disaggregation, KvExport};
use engine_kv::KvTransferConnector as _;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Snapshot {
    ttft_count: u64,
    ttft_sum: f64,
    execution_count: u64,
    execution_sum: f64,
}

async fn until(mut ready: impl FnMut() -> bool) {
    tokio::time::timeout(TIMEOUT, async {
        while !ready() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("controlled worker transition must arrive");
}

fn submit_export(
    harness: &Harness,
    prompt: &[i64],
    tracker: Option<Arc<RequestTracker>>,
) -> (Arc<AsyncTokenStream>, Arc<KvExport>) {
    submit_reserved_export(harness, prompt, tracker, Vec::new())
}

fn submit_reserved_export(
    harness: &Harness,
    prompt: &[i64],
    tracker: Option<Arc<RequestTracker>>,
    reservation: Vec<u8>,
) -> (Arc<AsyncTokenStream>, Arc<KvExport>) {
    let mut export = KvExport::new(None);
    export.reservation = reservation;
    let export = Arc::new(export);
    let stream = harness
        .engine
        .submit(Submission {
            tokens: prompt,
            tracker,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                disaggregation: Some(Disaggregation::Export(export.clone())),
                ..TextSubmit::default()
            }),
        })
        .unwrap();
    (stream, export)
}

fn release(harness: &Harness, export: &KvExport) {
    let handle = export.result().unwrap().as_ref().unwrap();
    assert!(
        harness
            .engine
            .release_kv_export(ExportRelease::Unsent(handle))
    );
}

async fn finish_exports(harness: Harness) {
    assert!(harness.exports.iter().all(|e| !e.connector.pending()));
    harness.shutdown().await;
}

#[tokio::test]
async fn reservation_release_while_waiting() {
    early_reservation_release(false).await;
}

#[tokio::test]
async fn reservation_release_during_dkv_lookup() {
    early_reservation_release(true).await;
}

async fn early_reservation_release(dkv: bool) {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            seats: 1,
            admission_queue: 4,
            export: true,
            dkv,
            prefix_caching: dkv,
            max_tokens: 16,
            ..BatchGeometry::default()
        },
    )
    .await;
    let blocker = if dkv {
        harness.tiers[1]
            .store()
            .lookup_delay_ms
            .store(500, Ordering::Release);
        None
    } else {
        harness.tail_hold.store(1, Ordering::Release);
        let blocker = submit_reserved_export(&harness, &[3, 4], None, vec![8; 24]);
        until(|| harness.tail_hold.load(Ordering::Acquire) == 2).await;
        Some(blocker)
    };
    let prompt: Vec<i64> = (10..50).collect();
    let (stream, export) = submit_reserved_export(&harness, &prompt, None, vec![7; 24]);
    let queued = || harness.engine.capacity_snapshot().unwrap().queued;
    until(|| queued() == 1).await;
    if dkv {
        until(|| !harness.tiers[0].store().lookups.lock().unwrap().is_empty()).await;
        assert!(harness.tiers[1].store().lookups.lock().unwrap().is_empty());
    } else {
        // Once the next submission leaves the FIFO, the blocked seat
        // guarantees that our request is in the waiting queue.
        let (next, _) = submit_export(&harness, &[5, 6], None);
        harness.engine.cancel(next.id());
        assert!(tokens(&next).await.is_empty());
        until(|| queued() == 1).await;
    }
    assert!(
        harness
            .engine
            .release_kv_export(ExportRelease::UnsentReservation(&export.reservation))
    );
    assert!(tokens(&stream).await.is_empty());
    assert!(matches!(stream.error(), Some(StreamError::Cancelled)));
    assert!(matches!(
        export.result(),
        Some(Err(engine_core::disagg::KvTransferError::Cancelled))
    ));
    until(|| queued() == 0).await;
    if let Some((other, published)) = blocker {
        harness.tail_hold.store(3, Ordering::Release);
        assert!(tokens(&other).await.is_empty());
        assert!(published.result().unwrap().is_ok());
        assert!(
            harness
                .engine
                .release_kv_export(ExportRelease::UnsentReservation(&published.reservation))
        );
    } else {
        until(|| !harness.tiers[1].store().lookups.lock().unwrap().is_empty()).await;
    }
    for plans in &harness.plans {
        assert!(
            plans
                .lock()
                .unwrap()
                .iter()
                .flat_map(|plan| &plan.rows)
                .all(|row| row.request_id != stream.id().0)
        );
    }
    finish_exports(harness).await;
}

async fn pp8_readiness_precedes_export_and_includes_wait(
    snapshot: impl Fn() -> Snapshot + Send + Clone + 'static,
) {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            stages: 8,
            seats: 1,
            admission_queue: 4,
            export: true,
            max_tokens: 16,
            ..BatchGeometry::default()
        },
    )
    .await;
    assert_eq!(
        harness.descriptors.load(Ordering::Acquire),
        8,
        "all registrations arrive before the first request"
    );
    harness.tail_hold_step.store(2, Ordering::Release);
    harness.tail_hold.store(1, Ordering::Release);
    let tracker = Arc::new(RequestTracker::new_at(
        Instant::now().checked_sub(Duration::from_secs(5)).unwrap(),
    ));
    let prompt: Vec<i64> = (10..50).collect();
    let before = snapshot();
    let (stream, export) = submit_export(&harness, &prompt, Some(tracker.clone()));
    until(|| harness.tail_hold.load(Ordering::Acquire) == 2).await;
    assert_eq!(rows_of(&harness, 7, stream.id().0).len(), 3);
    assert_eq!(
        snapshot(),
        before,
        "earlier chunks and seven stages cannot finish the prompt"
    );

    let queued_tracker = Arc::new(RequestTracker::new());
    let (queued, queued_export) = submit_export(&harness, &[3, 4], Some(queued_tracker.clone()));
    let (tx, rx) = tokio::sync::oneshot::channel();
    let observe = snapshot.clone();
    let pending = stream.clone();
    let unpublished = export.clone();
    let waiting = queued_tracker.clone();
    let active = tracker.clone();
    *harness.on_mint.lock().unwrap() = Some(Box::new(move || {
        assert!(!pending.is_done());
        assert!(unpublished.result().is_none());
        assert!(active.total_time_ms().is_none());
        assert!(waiting.prefill_wait_time_ms().is_none());
        tx.send(observe()).unwrap();
    }));
    harness.tail_hold.store(3, Ordering::Release);
    let ready = rx.await.unwrap();
    assert_eq!(ready.ttft_count, before.ttft_count + 1);
    assert_eq!(ready.execution_count, before.execution_count + 1);
    assert!(ready.ttft_sum - before.ttft_sum >= 5000.0);
    assert!(ready.ttft_sum - before.ttft_sum > ready.execution_sum - before.execution_sum);
    assert!(tracker.ttft_ms().is_none());
    assert!(tracker.prefill_time_ms().is_none());
    assert!(tracker.tpot_ms().is_none());
    assert_eq!(tracker.osl_tokens(), 0);

    assert!(tokens(&stream).await.is_empty());
    assert!(stream.error().is_none());
    assert_eq!(snapshot(), ready, "export completion does not record again");
    assert!(tracker.total_time_ms().unwrap() >= ready.ttft_sum - before.ttft_sum);
    let handle = export.result().unwrap().as_ref().unwrap();
    assert_eq!(
        engine_disagg::pipeline::PipelineKvHandle::decode_checked(handle)
            .unwrap()
            .stages
            .len(),
        8
    );
    release(&harness, &export);
    assert!(tokens(&queued).await.is_empty());
    assert!(queued.error().is_none());
    let after = snapshot();
    assert_eq!(after.ttft_count, before.ttft_count + 2);
    assert_eq!(after.execution_count, before.execution_count + 2);
    let queued_wait = queued_tracker.prefill_wait_time_ms().unwrap();
    let measured_wait =
        (after.ttft_sum - ready.ttft_sum) - (after.execution_sum - ready.execution_sum);
    assert!(queued_wait > 0.0);
    assert!(measured_wait > 0.0);
    assert!(measured_wait <= queued_tracker.total_time_ms().unwrap());
    assert_eq!(
        harness.descriptors.load(Ordering::Acquire),
        8,
        "one descriptor per stage across both requests"
    );
    release(&harness, &queued_export);
    finish_exports(harness).await;
    assert_eq!(snapshot(), after, "retirement does not record again");
}

async fn cancellation_preserves_only_ready_observations(snapshot: &impl Fn() -> Snapshot) {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            export: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    harness.tail_hold.store(1, Ordering::Release);
    let before = snapshot();
    let (stream, _) = submit_export(&harness, &[3, 4], None);
    until(|| harness.tail_hold.load(Ordering::Acquire) == 2).await;
    harness.engine.cancel(stream.id());
    assert!(tokens(&stream).await.is_empty());
    assert!(matches!(stream.error(), Some(StreamError::Cancelled)));
    assert_eq!(snapshot(), before);
    harness.tail_hold.store(3, Ordering::Release);
    finish_exports(harness).await;
    assert_eq!(snapshot(), before);

    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            export: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let (stream, cancelled) = submit_export(&harness, &[3, 4], None);
    let engine = harness.engine.clone();
    let id = stream.id();
    *harness.on_mint.lock().unwrap() = Some(Box::new(move || engine.cancel(id)));
    assert!(tokens(&stream).await.is_empty());
    assert!(matches!(stream.error(), Some(StreamError::Cancelled)));
    assert!(matches!(
        cancelled.result(),
        Some(Err(engine_core::disagg::KvTransferError::Cancelled))
    ));
    let ready = snapshot();
    assert_eq!(ready.ttft_count, before.ttft_count + 1);
    finish_exports(harness).await;
    assert_eq!(snapshot(), ready);
}

async fn failures_record_only_completed_prefill(snapshot: &impl Fn() -> Snapshot) {
    for before_ready in [true, false] {
        let harness = Harness::start_with_geometry(
            1,
            false,
            before_ready,
            false,
            64,
            vec![9],
            BatchGeometry {
                export: true,
                ..BatchGeometry::default()
            },
        )
        .await;
        let before = snapshot();
        let (stream, export) = submit_export(&harness, &[3, 4], None);
        if !before_ready {
            harness.fail_export.store(stream.id().0, Ordering::Release);
        }
        assert!(tokens(&stream).await.is_empty());
        assert!(stream.error().is_some());
        if before_ready {
            harness.engine.wait_for_shutdown(TIMEOUT).await.unwrap_err();
        } else {
            assert!(matches!(
                export.result(),
                Some(Err(engine_core::disagg::KvTransferError::NoCapacity))
            ));
            assert!(harness.engine.is_serving());
            harness.engine.stop();
            harness.engine.wait_for_shutdown(TIMEOUT).await.unwrap();
        }
        assert!(matches!(export.result(), Some(Err(_))));
        assert!(
            harness
                .exports
                .iter()
                .all(|stage| !stage.connector.pending())
        );
        harness.close_servers().await;
        let after = snapshot();
        let observations = u64::from(!before_ready);
        assert_eq!(after.ttft_count, before.ttft_count + observations);
        assert_eq!(after.execution_count, before.execution_count + observations);
    }
}

async fn cache_restore_and_recompute_record_once(snapshot: &impl Fn() -> Snapshot) {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            export: true,
            dkv: true,
            prefix_caching: true,
            max_tokens: 16,
            ..BatchGeometry::default()
        },
    )
    .await;
    let before = snapshot();
    let prompt: Vec<i64> = (10..50).collect();
    for iteration in 0..4 {
        if iteration >= 2 {
            tokio::time::timeout(TIMEOUT, async {
                while harness.engine.reset_prefix_cache().unwrap().await.unwrap() == 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("released prefix pages become reclaimable");
        }
        if iteration == 3 {
            *harness.tiers[1].store().short_loads.lock().unwrap() = Some(Vec::new());
        }
        let (stream, export) = submit_export(&harness, &prompt, None);
        assert!(tokens(&stream).await.is_empty());
        assert!(stream.error().is_none(), "{:?}", stream.error());
        let expected_cached = if iteration == 1 || iteration == 2 {
            32
        } else {
            0
        };
        assert_eq!(
            rows_of(&harness, 1, stream.id().0)[0].cached_length,
            expected_cached
        );
        let after = snapshot();
        assert_eq!(after.ttft_count, before.ttft_count + iteration + 1);
        assert_eq!(
            after.execution_count,
            before.execution_count + iteration + 1
        );
        release(&harness, &export);
    }
    finish_exports(harness).await;
}

/// A short load keeps the pages every stage landed, and the prefix it serves
/// from them counts as dKV's in `max.cache.hits`, not the device cache's.
async fn a_short_load_counts_its_landed_pages_as_tier_hits(
    hits: &impl Fn() -> (f64, f64),
    pages: &impl Fn(&str, &[(&str, &str)]) -> f64,
) {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            huge_pages: 64,
            admission_queue: 4,
            prefill_only: true,
            prefix_caching: true,
            full_attention: true,
            dkv: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let prompt: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    let run = || async {
        let stream = harness
            .engine
            .submit(Submission::text(&prompt, 1, true))
            .unwrap();
        assert_eq!(tokens(&stream).await.len(), 1);
        assert!(stream.error().is_none(), "{:?}", stream.error());
        stream.id().0
    };
    run().await;
    // Three full pages of each of the two leaves, each saved on every stage.
    until(|| {
        harness
            .tiers
            .iter()
            .all(|tier| tier.store().saves.lock().unwrap().len() >= 6)
    })
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    harness.engine.reset_prefix_cache().unwrap().await.unwrap();
    // Stage 1 lands leaf 0 whole and only the first page of leaf 1.
    let short = [
        (engine_kv::pool::LeafId(0), 2),
        (engine_kv::pool::LeafId(1), 1),
    ];
    *harness.tiers[1].store().short_loads.lock().unwrap() = Some(short.to_vec());
    let stage_pages = |stage: &str, outcome: &str| {
        pages(
            "max_pipeline_tier_load_stage_pages",
            &[("stage", stage), ("outcome", outcome)],
        )
    };
    let counted = || {
        [
            pages("max_pipeline_tier_load_pages", &[]),
            stage_pages("0", "landed"),
            stage_pages("0", "short"),
            stage_pages("1", "landed"),
            stage_pages("1", "short"),
        ]
    };
    let loads_before = harness.tiers[1].store().loads.lock().unwrap().len();
    let (before, counted_before) = (hits(), counted());
    let warm = run().await;
    assert_eq!(rows_of(&harness, 0, warm)[0].cached_length, 16);
    let (g0, external) = hits();
    assert_eq!(
        (g0 - before.0, external - before.1),
        (0.0, 16.0),
        "the kept page came from dKV, not the device cache"
    );
    // Stage 1's report is counted once and under its own stage, before the
    // join keeps only the shortest run.
    let (mut total, mut landed) = (0.0, 0.0);
    for load in &harness.tiers[1].store().loads.lock().unwrap()[loads_before..] {
        for (leaf, run) in short {
            let items: usize = load
                .iter()
                .filter(|(l, _, _)| *l == leaf)
                .map(|(_, blocks, _)| blocks.len())
                .sum();
            landed += f64::from(u32::try_from(items).unwrap().min(run));
        }
        let items: usize = load.iter().map(|(_, blocks, _)| blocks.len()).sum();
        total += f64::from(u32::try_from(items).unwrap());
    }
    assert!(
        total > landed,
        "the warm run loaded past stage 1's short runs"
    );
    let delta: Vec<f64> = counted()
        .iter()
        .zip(counted_before)
        .map(|(after, before)| after - before)
        .collect();
    assert_eq!(delta, [total, total, 0.0, landed, total - landed]);
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn pipeline_export_readiness_lifecycle_without_diagnostics() {
    assert!(std::env::var_os("MACH_PP_DIAGNOSTICS").is_none());
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();
    engine_telemetry::metrics::set_model("pipeline-prefill-lifecycle");
    let metrics_registry = registry.clone();
    let snapshot = move || {
        let mut result = Snapshot::default();
        for family in metrics_registry.gather() {
            for metric in family.get_metric() {
                let histogram = metric.get_histogram();
                match family.name() {
                    "max_pipeline_prefill_ttft_milliseconds" => {
                        result.ttft_count += histogram.get_sample_count();
                        result.ttft_sum += histogram.get_sample_sum();
                    }
                    "max_pipeline_prefill_execution_milliseconds" => {
                        result.execution_count += histogram.get_sample_count();
                        result.execution_sum += histogram.get_sample_sum();
                    }
                    _ => {}
                }
            }
        }
        result
    };
    pp8_readiness_precedes_export_and_includes_wait(snapshot.clone()).await;
    cancellation_preserves_only_ready_observations(&snapshot).await;
    failures_record_only_completed_prefill(&snapshot).await;
    cache_restore_and_recompute_record_once(&snapshot).await;
    let hits = || {
        let (mut g0, mut external) = (0.0, 0.0);
        for family in registry.gather() {
            if !family.name().starts_with("max_cache_hits") {
                continue;
            }
            for metric in family.get_metric() {
                let value = metric.get_counter().value();
                if let Some(tier) = metric.get_label().iter().find(|l| l.name() == "tier") {
                    match tier.value() {
                        "g0" => g0 += value,
                        "external" => external += value,
                        _ => {}
                    }
                }
            }
        }
        (g0, external)
    };
    let pages = |name: &str, labels: &[(&str, &str)]| -> f64 {
        let mut total = 0.0;
        for family in registry.gather() {
            if family.name() != name && family.name() != format!("{name}_total") {
                continue;
            }
            for metric in family.get_metric() {
                let labelled = labels.iter().all(|(key, value)| {
                    metric
                        .get_label()
                        .iter()
                        .any(|l| l.name() == *key && l.value() == *value)
                });
                if labelled {
                    total += metric.get_counter().value();
                }
            }
        }
        total
    };
    a_short_load_counts_its_landed_pages_as_tier_hits(&hits, &pages).await;

    let before = snapshot();
    for prefill_only in [false, true] {
        let harness = Harness::start_with_geometry(
            1,
            false,
            false,
            false,
            64,
            vec![9],
            BatchGeometry {
                prefill_only,
                ..BatchGeometry::default()
            },
        )
        .await;
        let tracker = Arc::new(RequestTracker::new());
        let stream = harness
            .engine
            .submit(Submission {
                tracker: Some(tracker.clone()),
                ..Submission::text(&[3, 4], 2, true)
            })
            .unwrap();
        assert_eq!(
            tokens(&stream).await.len(),
            if prefill_only { 1 } else { 2 }
        );
        assert!(tracker.ttft_ms().is_some());
        finish_exports(harness).await;
        assert_eq!(snapshot(), before);
    }
}

#[tokio::test]
async fn export_failure_mid_read_exits_before_releasing_kv() {
    use engine_disagg::{Desc, KvTransport, PeerSpec, ReadPart, TransferState};

    let Ok(fault) = std::env::var(EXIT_PROBE) else {
        for fault in ["disconnect", "worker", "coordinator"] {
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "pipeline_prefill_metrics_test::export_failure_mid_read_exits_before_releasing_kv",
                    "--nocapture",
                ])
                .env(EXIT_PROBE, fault)
                .output()
                .unwrap();
            let log = String::from_utf8_lossy(&child.stderr);
            assert!(log.contains("read pending"), "{fault}: {log}");
            assert_eq!(child.status.code(), Some(1), "{fault}: {log}");
            assert!(!log.contains("stage dropped"), "{fault}: {log}");
            if fault != "disconnect" {
                assert!(log.contains(&format!("injected {fault} panic")), "{log}");
            }
        }
        return;
    };
    // A stuck worker or a swallowed panic must fail the test, not hang it.
    std::thread::spawn(|| {
        std::thread::sleep(TIMEOUT * 3);
        engine_core::exit_now(42);
    });
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            export: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let (first, export) = submit_export(&harness, &[3, 4], None);
    assert!(tokens(&first).await.is_empty());
    let handle = export.result().unwrap().as_ref().unwrap();
    let joined = engine_disagg::pipeline::PipelineKvHandle::decode_checked(handle).unwrap();
    let fragment = engine_disagg::KvHandle::decode_checked(&joined.stages[0]).unwrap();
    let reader = harness.exports[1].transport.clone();
    let peer = reader
        .attach(&PeerSpec {
            instance: &fragment.source_instance,
            devices: &fragment.devices,
        })
        .unwrap();
    let group = &fragment.groups[0];
    let remote = group.base_addrs[0] + u64::from(group.page_ids[0]) * group.page_bytes;
    let mut byte = Box::new(0xff_u8);
    let part = ReadPart {
        local_device: 0,
        remote_device: 0,
        descs: vec![Desc {
            local: std::ptr::from_mut(&mut *byte) as usize,
            remote: usize::try_from(remote).unwrap(),
            len: 1,
        }],
    };
    reader.hold_reads(true);
    let read = reader
        .post_read(peer, vec![part], vec![], Instant::now() + TIMEOUT)
        .unwrap();
    assert_eq!(reader.state(read), TransferState::Pending);

    eprintln!("read pending");
    if fault == "coordinator" {
        *harness.on_mint.lock().unwrap() = Some(Box::new(|| panic!("injected coordinator panic")));
    } else {
        harness.fail.store(true, Ordering::Release);
    }
    let _next = submit_export(&harness, &[5, 6], None);
    // The coordinator drops the streams on failure. No Drain may run
    // while the loopback transfer still references the first handle.
    std::future::pending::<()>().await;
}

#[tokio::test(flavor = "current_thread")]
async fn pipeline_exports_in_one_commit_release_independently() {
    shared_commit(false).await;
}

#[tokio::test(flavor = "current_thread")]
async fn pipeline_export_capacity_failure_is_local_to_one_row() {
    shared_commit(true).await;
}

async fn shared_commit(fail_first: bool) {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            seats: 3,
            admission_queue: 1,
            max_rows: 2,
            microbatch_rows: 2,
            max_tokens: 16,
            export: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    // Fill the only ticket so both prompts are ready for the next plan.
    harness.tail_hold.store(1, Ordering::Release);
    let (blocker, initial) = submit_export(&harness, &[1, 2], None);
    until(|| harness.tail_hold.load(Ordering::Acquire) == 2).await;
    let (a, first) = submit_export(&harness, &[3, 4], None);
    let (b, second) = submit_export(&harness, &[5, 6], None);
    until(|| {
        harness
            .engine
            .capacity_snapshot()
            .is_some_and(|c| c.active == 3)
    })
    .await;
    harness.tail_hold.store(3, Ordering::Release);
    if fail_first {
        harness.fail_export.store(a.id().0, Ordering::Release);
    }
    for stream in [&blocker, &b] {
        assert!(tokens(stream).await.is_empty());
        assert!(stream.error().is_none());
    }
    assert_eq!(harness.plans[0].lock().unwrap()[1].rows.len(), 2);
    assert!(tokens(&a).await.is_empty());
    if fail_first {
        assert!(matches!(
            a.error(),
            Some(StreamError::KvFootprintUnservable(_))
        ));
        assert!(matches!(
            first.result(),
            Some(Err(engine_core::disagg::KvTransferError::NoCapacity))
        ));
    } else {
        assert!(a.error().is_none());
        release(&harness, &first);
    }
    // A must give back its seat while the initial export and B remain held.
    let (next, next_export) = submit_export(&harness, &[7, 8], None);
    assert!(tokens(&next).await.is_empty());
    assert!(next.error().is_none());
    release(&harness, &second);
    release(&harness, &initial);
    release(&harness, &next_export);
    finish_exports(harness).await;
}
