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
//! The coordinator's admission-backlog telemetry, scraped from its Prometheus
//! registry.

// The shared fixture also supports generation, export and startup tests.
#![allow(dead_code, unused_imports)]

use engine_core::{
    Submission, SubmitKind, TextSubmit,
    engine_handle::{ExportRelease, KvExportHandle},
};
include!("pipeline/support.rs");

async fn until(mut ready: impl FnMut() -> bool, what: &str) {
    tokio::time::timeout(TIMEOUT, async {
        while !ready() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

/// With the cap full, the gauges count what waits behind it: two queued
/// prompts of 30 and 20 tokens, none of them cached, the oldest aging, and
/// the active request already dispatched. A third waiter is refused at
/// submission, and the committed chunks give a drain rate.
async fn queued_requests_show_in_the_backlog_gauges(value: &impl Fn(&str, Option<&str>) -> f64) {
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            seats: 4,
            admission_queue: 2,
            active_seats: 1,
            prefill_only: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    // Its last chunk (tokens 4 and 5) is the third ticket (step 2).
    harness.tail_hold_step.store(2, Ordering::Release);
    harness.tail_hold.store(1, Ordering::Release);
    let first = harness
        .engine
        .submit(Submission::text(&[10, 11, 12, 13, 14, 15], 1, true))
        .unwrap();
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2,
        "the first request's last chunk in the tail",
    )
    .await;
    let waiting: Vec<_> = [30, 20]
        .into_iter()
        .map(|n| {
            harness
                .engine
                .submit(Submission::text(&vec![7; n], 1, true))
                .unwrap()
        })
        .collect();
    let refused_before = value("max_pipeline_admission_refusals_total", Some("queue_full"));
    assert!(matches!(
        harness.engine.submit(Submission::text(&[8, 8], 1, true)),
        Err(engine_core::EngineError::PrefillRefused(
            engine_core::PrefillRefusal {
                reason: engine_core::PrefillRefusalReason::QueueFull,
                ..
            }
        ))
    ));
    assert!(
        (value("max_pipeline_admission_refusals_total", Some("queue_full")) - refused_before - 1.0)
            .abs()
            < f64::EPSILON
    );
    until(
        || {
            (value("max_pipeline_queued_requests", None) - 2.0).abs() < f64::EPSILON
                && value("max_pipeline_queued_oldest_age_milliseconds", None) > 0.0
        },
        "the queue gauges",
    )
    .await;
    for (family, expected) in [
        ("max_pipeline_active_seats", 1.0),
        ("max_pipeline_active_seat_cap", 1.0),
        ("max_pipeline_queued_tokens", 50.0),
        ("max_pipeline_queued_uncached_tokens", 50.0),
        ("max_pipeline_undispatched_seats", 0.0),
    ] {
        assert!(
            (value(family, None) - expected).abs() < f64::EPSILON,
            "{family}: {}",
            value(family, None)
        );
    }
    assert!(
        value("max_pipeline_drain_rate_per_second", None) > 0.0,
        "two committed chunks give a rate"
    );
    harness.tail_hold.store(3, Ordering::Release);
    assert_eq!(tokens(&first).await, vec![16]);
    for stream in &waiting {
        assert_eq!(tokens(stream).await, vec![8]);
    }
    until(
        || value("max_pipeline_queued_requests", None) == 0.0,
        "an empty queue",
    )
    .await;
    harness.shutdown().await;
}

/// The device holds a queued request's whole prefix when it arrives, so the
/// queue counts only the uncached tail of its prompt, and loses it while the
/// request waits (here by a prefix-cache reset). With `tier_holds`, the lookup
/// sent while it waited found the two pages, so seating loads them and counts
/// no loss. Otherwise they are neither a device hit nor a tier hit: the request
/// recomputes its prompt and the two lost pages are counted.
async fn pages_evicted_while_queued_load_or_are_counted_at_seating(
    value: &impl Fn(&str, Option<&str>) -> f64,
    tier_holds: bool,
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
            active_seats: 1,
            prefill_only: true,
            prefix_caching: true,
            full_attention: true,
            dkv: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let prompt: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    let warm = harness
        .engine
        .submit(Submission::text(&prompt, 1, true))
        .unwrap();
    assert_eq!(tokens(&warm).await.len(), 1);
    // Saves pin their pages, so a reset would keep them until they land.
    until(
        || {
            harness
                .tiers
                .iter()
                .all(|t| t.store().saves.lock().unwrap().len() >= 6)
        },
        "every stage to save the prompt's pages",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    if !tier_holds {
        for tier in &harness.tiers {
            tier.store().blocks.lock().unwrap().clear();
        }
    }
    let pages_before = value("max_pipeline_queued_evicted_pages_total", None);
    let requests_before = value("max_pipeline_queued_evicted_requests_total", None);
    harness.tail_hold.store(1, Ordering::Release);
    let blocker = harness
        .engine
        .submit(Submission::text(&[3, 4], 1, true))
        .unwrap();
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2,
        "the blocker in the tail",
    )
    .await;
    let rounds = || value("max_pipeline_tier_lookup_round_milliseconds_count", None);
    let rounds_before = rounds();
    let queued = harness
        .engine
        .submit(Submission::text(&prompt, 1, true))
        .unwrap();
    // 48 tokens: the last page is always computed, so 32 are cached.
    until(
        || (value("max_pipeline_queued_uncached_tokens", None) - 16.0).abs() < 1e-9,
        "the queued request priced at its device hit",
    )
    .await;
    // Seated before the answer, the request would recompute either way. The
    // wait ends at the lookup timeout, so that an engine that sends no lookup
    // fails on the pages it recomputed.
    let _ = tokio::time::timeout(Duration::from_secs(2), async {
        while rounds() <= rounds_before {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    assert!(harness.engine.reset_prefix_cache().unwrap().await.unwrap() > 0);
    harness.tail_hold.store(3, Ordering::Release);
    assert_eq!(tokens(&blocker).await, vec![5]);
    assert_eq!(tokens(&queued).await.len(), 1);
    let (cached, loads, lost_pages, lost_requests) = if tier_holds {
        (32, 1, 0.0, 0.0)
    } else {
        (0, 0, 2.0, 1.0)
    };
    assert_eq!(rows_of(&harness, 0, queued.id().0)[0].cached_length, cached);
    for tier in &harness.tiers {
        assert_eq!(tier.store().loads.lock().unwrap().len(), loads);
    }
    let pages = value("max_pipeline_queued_evicted_pages_total", None) - pages_before;
    let requests = value("max_pipeline_queued_evicted_requests_total", None) - requests_before;
    assert!((pages - lost_pages).abs() < f64::EPSILON);
    assert!((requests - lost_requests).abs() < f64::EPSILON);
    harness.shutdown().await;
}

/// A cold 48-token prompt is priced whole before and after its lookup, loads
/// nothing, and is dispatched once. After a reset the stages' tiers still hold
/// its first two pages: the lookup reprices it from 48 uncached tokens to the
/// last page's 16, and the load it waits for is timed.
async fn a_tier_hit_is_repriced_and_its_load_and_dispatch_are_timed(
    value: &impl Fn(&str, Option<&str>) -> f64,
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
    // Device-priced and joint-priced tokens, timed loads, first dispatches.
    let read = || {
        [
            value("max_pipeline_lookup_uncached_tokens_total", Some("device")),
            value("max_pipeline_lookup_uncached_tokens_total", Some("joint")),
            value("max_pipeline_prefix_load_wait_milliseconds_count", None),
            value("max_pipeline_load_delay_milliseconds_count", None),
        ]
    };
    let moved = |before: [f64; 4], by: [f64; 4]| {
        let now = read();
        assert!(
            (0..4).all(|i| (now[i] - before[i] - by[i]).abs() < f64::EPSILON),
            "{before:?} to {now:?}, expected {by:?}"
        );
        now
    };
    let before = read();
    let prompt: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    let cold = harness
        .engine
        .submit(Submission::text(&prompt, 1, true))
        .unwrap();
    assert_eq!(tokens(&cold).await.len(), 1);
    assert!(
        rows_of(&harness, 0, cold.id().0).len() > 1,
        "many chunks, one first dispatch"
    );
    let after_cold = moved(before, [48.0, 48.0, 0.0, 1.0]);
    // Saves pin their pages, so a reset would keep them until they land.
    until(
        || {
            harness
                .tiers
                .iter()
                .all(|t| t.store().saves.lock().unwrap().len() >= 6)
        },
        "every stage to save the prompt's pages",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(harness.engine.reset_prefix_cache().unwrap().await.unwrap() > 0);
    let warm = harness
        .engine
        .submit(Submission::text(&prompt, 1, true))
        .unwrap();
    assert_eq!(tokens(&warm).await.len(), 1);
    assert_eq!(rows_of(&harness, 0, warm.id().0)[0].cached_length, 32);
    moved(after_cold, [48.0, 16.0, 1.0, 1.0]);
    harness.shutdown().await;
}

/// A request accepted into a coordinator with no queue that finds no room is
/// refused in the loop, after its stream exists, and one whose worst case is
/// more than the pool holds is refused as never fitting. 11 huge pages hold
/// one 84-token request (6 full and 4 window pages) but not two, and never a
/// 113-token one (8 full and 4 window pages).
async fn loop_refusals_name_their_reason(value: &impl Fn(&str, Option<&str>) -> f64) {
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            huge_pages: 11,
            ..BatchGeometry::default()
        },
    )
    .await;
    let refusals = |reason| value("max_pipeline_admission_refusals_total", Some(reason));
    let (overflow_before, never_before) = (refusals("queue_overflow"), refusals("never_fits"));
    harness.tail_hold.store(1, Ordering::Release);
    let first = harness
        .engine
        .submit(Submission::text(&[3; 64], 20, true))
        .unwrap();
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2,
        "the first request in the tail",
    )
    .await;
    let refused = harness
        .engine
        .submit(Submission::text(&[3; 64], 20, true))
        .unwrap();
    assert!(tokens(&refused).await.is_empty());
    assert!(matches!(
        refused.error(),
        Some(StreamError::KvAdmissionExhausted)
    ));
    harness.tail_hold.store(3, Ordering::Release);
    assert_eq!(tokens(&first).await.len(), 20);
    let huge = harness
        .engine
        .submit(Submission::text(&[3; 112], 1, true))
        .unwrap();
    assert!(tokens(&huge).await.is_empty());
    assert!(matches!(
        huge.error(),
        Some(StreamError::KvAdmissionExhausted)
    ));
    assert!((refusals("queue_overflow") - overflow_before - 1.0).abs() < f64::EPSILON);
    assert!((refusals("never_fits") - never_before - 1.0).abs() < f64::EPSILON);
    harness.shutdown().await;
}

/// A load-delay budget refuses on prediction only once the ticket window has
/// been full, then in two stages. The tail holds a request with its prompt and
/// overhead left (about 2.7K work, a quarter second or more at this warm-up's
/// saturated drain): past the 50 ms the 550 ms budget leaves after its margin,
/// so the next request is refused before any stream; at light load the same
/// backlog was admitted. A request whose prompt is done and whose export is
/// still minting leaves no work ahead, so the next export passes submission;
/// once seen in the loop, sharing the window with it puts that export past the
/// budget, and its stream ends with the refusal.
#[allow(
    clippy::too_many_lines,
    reason = "one scenario, light load to both refusals"
)]
async fn a_load_delay_budget_refuses_at_submission_and_after_the_lookup(
    value: &impl Fn(&str, Option<&str>) -> f64,
) {
    use engine_core::{
        EngineError, PrefillRefusal, PrefillRefusalReason,
        disagg::{Disaggregation, KvExport},
    };
    use engine_kv::KvTransferConnector as _;

    let budget = Duration::from_millis(550);
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            huge_pages: 64,
            admission_queue: 4,
            prefix_caching: true,
            export: true,
            max_load_delay: Some(budget),
            ..BatchGeometry::default()
        },
    )
    .await;
    let refusals = |reason| value("max_pipeline_admission_refusals_total", Some(reason));
    let early = refusals("over_budget");
    let late = refusals("over_budget_after_lookup");
    let predicted = value("max_pipeline_predicted_load_delay_milliseconds_count", None);
    let predictions = |outcome| {
        value(
            "max_pipeline_predicted_load_delay_milliseconds_count",
            Some(outcome),
        )
    };
    let (queued, refused_after_lookup) = (predictions("queued"), predictions("refused"));
    let export = |prompt: &[i64]| {
        let mut kv = KvExport::new(None);
        kv.reservation = vec![3; 24];
        let kv = Arc::new(kv);
        let stream = harness
            .engine
            .submit(Submission {
                tokens: prompt,
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 1,
                    ignore_eos: true,
                    disaggregation: Some(Disaggregation::Export(kv.clone())),
                    ..TextSubmit::default()
                }),
            })
            .unwrap();
        (stream, kv)
    };

    // Light load: one request at a time never fills the two-ticket window, so
    // its busy-second rate prices nothing, and the same backlog that is
    // refused below, once the window has been full, is admitted here.
    let saturated = || value("max_pipeline_saturated_drain_rate_per_second", None);
    harness.tail_hold.store(1, Ordering::Release);
    let warm = harness
        .engine
        .submit(Submission::text(&[10, 11], 1, true))
        .unwrap();
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2,
        "the warm-up in the tail",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(1200)).await;
    harness.tail_hold.store(3, Ordering::Release);
    assert_eq!(tokens(&warm).await, vec![12]);
    until(
        || {
            harness
                .engine
                .capacity_snapshot()
                .is_some_and(|c| c.drain_tps > 0)
        },
        "a busy-second drain estimate",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert!(saturated().abs() < f64::EPSILON, "the window never filled");
    harness.tail_hold.store(1, Ordering::Release);
    let light = harness
        .engine
        .submit(Submission::text(&[15, 16], 1, true))
        .unwrap();
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2,
        "the light-load blocker in the tail",
    )
    .await;
    let admitted = harness
        .engine
        .submit(Submission::text(&[17, 18], 1, true))
        .expect("light load prices no backlog");
    harness.tail_hold.store(3, Ordering::Release);
    assert_eq!(tokens(&light).await, vec![17]);
    assert_eq!(tokens(&admitted).await, vec![19]);

    // Saturated: two requests fill the window while the tail holds the first.
    harness.tail_hold.store(1, Ordering::Release);
    let first = harness
        .engine
        .submit(Submission::text(&[20, 21], 1, true))
        .unwrap();
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2,
        "the first of two in the tail",
    )
    .await;
    let second = harness
        .engine
        .submit(Submission::text(&[22, 23], 1, true))
        .unwrap();
    tokio::time::sleep(Duration::from_millis(1200)).await;
    harness.tail_hold.store(3, Ordering::Release);
    assert_eq!(tokens(&first).await, vec![22]);
    assert_eq!(tokens(&second).await, vec![24]);
    until(|| saturated() > 0.0, "a saturated drain estimate").await;

    // At submission: the held request's work alone is over the budget.
    harness.tail_hold.store(1, Ordering::Release);
    let blocker = harness
        .engine
        .submit(Submission::text(&[30, 31], 1, true))
        .unwrap();
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2,
        "the blocker in the tail",
    )
    .await;
    let refused = harness.engine.submit(Submission::text(&[40, 41], 1, true));
    assert!(
        matches!(
            refused,
            Err(EngineError::PrefillRefused(PrefillRefusal {
                reason: PrefillRefusalReason::OverBudget,
                retry_after,
                capacity,
            })) if retry_after == budget && capacity.active == 1
        ),
        "{refused:?}"
    );
    harness.tail_hold.store(3, Ordering::Release);
    assert_eq!(tokens(&blocker).await, vec![32]);

    // After the lookup: nothing ahead, but the export still minting shares
    // the window.
    harness.export_hold.store(1, Ordering::Release);
    let (minting, minting_export) = export(&[50, 51]);
    until(
        || harness.export_hold.load(Ordering::Acquire) == 2,
        "the first export minting",
    )
    .await;
    let (late_refused, _) = export(&[60, 61]);
    assert!(tokens(&late_refused).await.is_empty());
    assert!(
        matches!(
            late_refused.error(),
            Some(StreamError::PrefillRefused(PrefillRefusal {
                reason: PrefillRefusalReason::OverBudget,
                capacity,
                ..
            })) if capacity.active == 1
        ),
        "{:?}",
        late_refused.error()
    );
    harness.export_hold.store(3, Ordering::Release);
    assert!(tokens(&minting).await.is_empty());
    let handle = minting_export.result().unwrap().clone().unwrap();
    assert!(
        harness
            .engine
            .release_kv_export(ExportRelease::Unsent(&handle))
    );
    until(
        || harness.exports.iter().all(|e| !e.connector.pending()),
        "every stage to release the export",
    )
    .await;

    assert!((refusals("over_budget") - early - 1.0).abs() < f64::EPSILON);
    assert!((refusals("over_budget_after_lookup") - late - 1.0).abs() < f64::EPSILON);
    assert!(
        value("max_pipeline_predicted_load_delay_milliseconds_count", None) - predicted >= 3.0,
        "the blocker, the minting export and the refused one were predicted"
    );
    assert!(
        predictions("queued") - queued >= 2.0,
        "the blocker and the minting export joined the waiting list"
    );
    assert!(
        (predictions("refused") - refused_after_lookup - 1.0).abs() < f64::EPSILON,
        "a refusal at submission records no prediction"
    );
    harness.shutdown().await;
}

/// A nominal drain rate prices a cold start: with no saturation seen yet, the
/// held request's work at 1,000 a second is past the budget.
async fn a_nominal_drain_rate_prices_a_cold_start(value: &impl Fn(&str, Option<&str>) -> f64) {
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            admission_queue: 4,
            max_load_delay: Some(Duration::from_millis(550)),
            nominal_drain_tps: Some(1_000),
            ..BatchGeometry::default()
        },
    )
    .await;
    let early = value("max_pipeline_admission_refusals_total", Some("over_budget"));
    harness.tail_hold.store(1, Ordering::Release);
    let blocker = harness
        .engine
        .submit(Submission::text(&[30, 31], 1, true))
        .unwrap();
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2,
        "the blocker in the tail",
    )
    .await;
    assert!(matches!(
        harness.engine.submit(Submission::text(&[40, 41], 1, true)),
        Err(engine_core::EngineError::PrefillRefused(
            engine_core::PrefillRefusal {
                reason: engine_core::PrefillRefusalReason::OverBudget,
                ..
            }
        ))
    ));
    harness.tail_hold.store(3, Ordering::Release);
    assert_eq!(tokens(&blocker).await, vec![32]);
    assert!(
        (value("max_pipeline_admission_refusals_total", Some("over_budget")) - early - 1.0).abs()
            < f64::EPSILON
    );
    harness.shutdown().await;
}

async fn a_slow_lookup_consumes_the_load_delay_budget(value: &impl Fn(&str, Option<&str>) -> f64) {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            admission_queue: 4,
            prefill_only: true,
            prefix_caching: true,
            full_attention: true,
            dkv: true,
            max_load_delay: Some(Duration::from_secs(1)),
            nominal_drain_tps: Some(1_000),
            ..BatchGeometry::default()
        },
    )
    .await;
    harness.tiers[1]
        .store()
        .lookup_delay_ms
        .store(1_500, Ordering::Release);
    let refused_before = value(
        "max_pipeline_admission_refusals_total",
        Some("over_budget_after_lookup"),
    );
    let predicted_before = value("max_pipeline_predicted_load_delay_milliseconds_sum", None);
    let stream = harness
        .engine
        .submit(Submission::text(&[7; 32], 1, true))
        .unwrap();

    assert!(tokens(&stream).await.is_empty());
    assert!(matches!(
        stream.error(),
        Some(StreamError::PrefillRefused(engine_core::PrefillRefusal {
            reason: engine_core::PrefillRefusalReason::OverBudget,
            ..
        }))
    ));
    assert!(
        harness
            .plans
            .iter()
            .all(|plans| plans.lock().unwrap().is_empty())
    );
    assert!(
        harness
            .tiers
            .iter()
            .all(|tier| tier.store().loads.lock().unwrap().is_empty())
    );
    assert!(
        (value(
            "max_pipeline_admission_refusals_total",
            Some("over_budget_after_lookup"),
        ) - refused_before
            - 1.0)
            .abs()
            < f64::EPSILON
    );
    assert!(
        value("max_pipeline_predicted_load_delay_milliseconds_sum", None) - predicted_before
            >= 1_500.0
    );
    harness.shutdown().await;
}

/// Serves `prompt` to its one token and waits for the request to retire, so
/// nothing holds its pages.
async fn serve(harness: &Harness, prompt: &[i64]) -> u64 {
    let stream = harness
        .engine
        .submit(Submission::text(prompt, 1, true))
        .unwrap();
    assert_eq!(tokens(&stream).await.len(), 1);
    until(
        || {
            harness
                .engine
                .capacity_snapshot()
                .is_some_and(|c| c.active == 0)
        },
        "the request to retire",
    )
    .await;
    stream.id().0
}

/// A prompt the device covers is seated without asking any stage's dKV when a
/// seat is free.
async fn a_prompt_the_device_covers_is_seated_without_a_lookup() {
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
    let lookups = || -> Vec<usize> {
        harness
            .tiers
            .iter()
            .map(|tier| tier.store().lookups.lock().unwrap().len())
            .collect()
    };
    let prompt: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    serve(&harness, &prompt).await;
    assert_eq!(lookups(), [1, 1], "the cold prompt asks each stage");
    let warm = serve(&harness, &prompt).await;
    assert_eq!(rows_of(&harness, 0, warm)[0].cached_length, 32);
    assert_eq!(lookups(), [1, 1], "the warm one asks none");
    harness.shutdown().await;
}

/// A request whose dKV lookup is in flight is priced at what answered lookups
/// left uncached, not at its device-only tokens. One miss and three tier hits
/// that left 8 of a 120-token prompt teach a miss share near 0.3, so the next
/// lookup is priced at 35 tokens. At 40 work a second its device-only 120
/// would put any arrival 3 s out, past the 2.5 s the budget leaves; at 35 a
/// second request is accepted. A request cancelled in its lookup, and one
/// whose lookup finds nothing, leave no tokens in the queue.
async fn a_lookup_in_flight_is_priced_at_its_expected_uncached_tokens(
    value: &impl Fn(&str, Option<&str>) -> f64,
) {
    // One request never fills two tickets, so no saturated rate replaces the
    // nominal one.
    let harness = Harness::start_with_geometry(
        2,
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
            max_load_delay: Some(Duration::from_secs(3)),
            request_overhead_tokens: 0,
            nominal_drain_tps: Some(40),
            ..BatchGeometry::default()
        },
    )
    .await;
    let capacity = || harness.engine.capacity_snapshot().unwrap();
    let queue = || (capacity().queued, capacity().queued_uncached);
    let looking_up_at = |uncached| move || queue() == (1, uncached);
    // Off the device, the prompt's seven pages on both leaves; the tiers keep
    // theirs.
    let evict = async || assert!(harness.engine.reset_prefix_cache().unwrap().await.unwrap() > 0);
    let counted = |price| value("max_pipeline_lookup_uncached_tokens_total", Some(price));
    let refusals = || value("max_pipeline_admission_refusals_total", Some("over_budget"));

    // Seven pages and 8 tokens: the tail never fills a page to save.
    let prompt: Vec<i64> = (0..120).map(|i| 10 + i % 50).collect();
    serve(&harness, &prompt).await;
    // Saves pin their pages, so a reset would keep them until they land.
    until(
        || {
            harness
                .tiers
                .iter()
                .all(|t| t.store().saves.lock().unwrap().len() >= 14)
        },
        "every stage to save the prompt's pages",
    )
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    for _ in 0..3 {
        evict().await;
        let warm = serve(&harness, &prompt).await;
        assert_eq!(rows_of(&harness, 0, warm)[0].cached_length, 112);
    }

    evict().await;
    harness.tiers[1]
        .store()
        .lookup_delay_ms
        .store(500, Ordering::Release);
    let (device, joint, refused) = (counted("device"), counted("joint"), refusals());
    let first = harness
        .engine
        .submit(Submission::text(&prompt, 1, true))
        .unwrap();
    until(
        looking_up_at(35),
        "the lookup priced at its expected tokens",
    )
    .await;
    let second = harness
        .engine
        .submit(Submission::text(&[3, 4], 1, true))
        .expect("the expected price leaves the budget room for an arrival");
    assert_eq!(tokens(&second).await, vec![5]);
    assert_eq!(tokens(&first).await.len(), 1);
    assert_eq!(rows_of(&harness, 0, first.id().0)[0].cached_length, 112);
    assert!((refusals() - refused).abs() < f64::EPSILON);
    assert!((counted("device") - device - 120.0).abs() < f64::EPSILON);
    assert!((counted("joint") - joint - 8.0).abs() < f64::EPSILON);

    until(|| capacity().active == 0, "both requests to retire").await;
    evict().await;
    let cancelled = harness
        .engine
        .submit(Submission::text(&prompt, 1, true))
        .unwrap();
    until(looking_up_at(30), "the lookup of the request to cancel").await;
    harness.engine.cancel(cancelled.id());
    assert!(tokens(&cancelled).await.is_empty());
    assert_eq!(queue(), (0, 0), "its expected price left with it");

    harness.tiers[1]
        .store()
        .lookup_delay_ms
        .store(0, Ordering::Release);
    let unseen: Vec<i64> = (0..40).map(|i| 20 + i).collect();
    let cold = serve(&harness, &unseen).await;
    assert_eq!(rows_of(&harness, 0, cold)[0].cached_length, 0);
    assert_eq!(queue(), (0, 0), "repriced to its whole prompt, then seated");
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn pipeline_admission_backlog_telemetry() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();
    engine_telemetry::metrics::set_model("pipeline-admission");
    // The summed value of every sample of `family` (those whose `reason`,
    // `outcome` or `price` label is the given one), as the exporter renders
    // it; histograms expose counts and sums.
    let value = |family: &str, label: Option<&str>| -> f64 {
        let histogram = family
            .strip_suffix("_count")
            .or_else(|| family.strip_suffix("_sum"));
        registry
            .gather()
            .iter()
            .filter(|f| f.name() == family || Some(f.name()) == histogram)
            .flat_map(|f| f.get_metric().iter())
            .filter(|m| {
                label.is_none_or(|label| {
                    m.get_label().iter().any(|l| {
                        matches!(l.name(), "reason" | "outcome" | "price") && l.value() == label
                    })
                })
            })
            .map(|m| {
                if histogram.is_some() && family.ends_with("_sum") {
                    m.get_histogram().get_sample_sum()
                } else if histogram.is_some() {
                    #[allow(clippy::cast_precision_loss, reason = "a small test count")]
                    let count = m.get_histogram().get_sample_count() as f64;
                    count
                } else if family.ends_with("_total") {
                    m.get_counter().value()
                } else {
                    m.get_gauge().value()
                }
            })
            .sum()
    };
    queued_requests_show_in_the_backlog_gauges(&value).await;
    for tier_holds in [false, true] {
        pages_evicted_while_queued_load_or_are_counted_at_seating(&value, tier_holds).await;
    }
    a_prompt_the_device_covers_is_seated_without_a_lookup().await;
    loop_refusals_name_their_reason(&value).await;
    a_load_delay_budget_refuses_at_submission_and_after_the_lookup(&value).await;
    a_nominal_drain_rate_prices_a_cold_start(&value).await;
    a_slow_lookup_consumes_the_load_delay_budget(&value).await;
    a_tier_hit_is_repriced_and_its_load_and_dispatch_are_timed(&value).await;
    a_lookup_in_flight_is_priced_at_its_expected_uncached_tokens(&value).await;
}
