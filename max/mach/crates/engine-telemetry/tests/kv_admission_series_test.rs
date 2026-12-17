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
//! The phase 0 KV-admission series and the series the KV safety guards read
//! exist at zero from startup, under the exact exported names and tags that
//! `max/mach/docs/instrumentation.md` and `max/mach/tools/kv-safety-guards/guards.yaml`
//! name.
//!
//! Its own binary: `install_meter_provider` is process-global, so a second test
//! here would read this one's samples.

#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::time::Duration;

use engine_telemetry::metrics::{
    AdmissionHeldReason, DecodeStallCause, KvHoldOutcome, KvPreemptReason, KvReleasePath,
    RecomputeWaitOutcome, ReplicaPageGauge, RequestOrigin, ReservationOutcome,
    StreamTerminationReason, VictimKind, record_admission_held,
    record_cancelled_before_first_token, record_decode_stall_step, record_disagg_live_reservations,
    record_disagg_output_reserve_mode, record_disagg_reservation_outcome,
    record_disagg_served_whole_admitted, record_extend_oom, record_extend_oom_legacy,
    record_fault_injection, record_fault_injection_ppm, record_kv_hold, record_kv_page_audit_pins,
    record_kv_page_audit_violation, record_kv_preemption_victims, record_kv_release,
    record_recompute_tokens, record_recompute_wait, record_replica_kv_pages,
    record_stream_termination, register_series_at_zero,
};

mod common;

use common::exposition;

/// The value of the one sample of `name` carrying every tag in `tags`.
fn sample(registry: &prometheus::Registry, name: &str, tags: &[(&str, &str)]) -> Option<u64> {
    exposition(registry)
        .lines()
        .filter(|line| !line.starts_with('#'))
        .find(|line| {
            line.split(['{', ' ']).next() == Some(name)
                && tags
                    .iter()
                    .all(|(k, v)| line.contains(&format!("{k}=\"{v}\"")))
        })
        .and_then(|line| line.rsplit_once(' '))
        .and_then(|(_, value)| value.parse::<f64>().ok())
        .map(|value| value as u64)
}

#[tokio::test]
#[allow(clippy::too_many_lines)] // One flat assertion per registered series.
async fn every_guarded_series_exists_at_zero_then_counts_under_its_own_tags() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();
    engine_telemetry::metrics::set_model("test/model");
    register_series_at_zero(2, 2, true);

    for outcome in [
        "granted",
        "no_seat",
        "no_kv_budget",
        "no_kv_pages",
        "replica_closed",
        "queue_full",
        "proof_cap",
        "duplicate",
        "invalid",
    ] {
        assert_eq!(
            sample(
                &registry,
                "max_disagg_reservation_outcome_total",
                &[("outcome", outcome)]
            ),
            Some(0),
            "{outcome}"
        );
    }
    assert_eq!(
        sample(&registry, "max_disagg_served_whole_admitted_total", &[]),
        Some(0)
    );
    for replica in ["0", "1"] {
        assert_eq!(
            sample(
                &registry,
                "max_disagg_live_reservations",
                &[("replica", replica)]
            ),
            Some(0)
        );
        for class in ["0", "1"] {
            for name in [
                "max_cache_replica_used_blocks",
                "max_cache_replica_budget_pages",
                "max_cache_reserved_unwritten_pages",
            ] {
                assert_eq!(
                    sample(&registry, name, &[("replica", replica), ("class", class)]),
                    Some(0),
                    "{name} replica {replica} class {class}"
                );
            }
        }
        for reason in [
            "pending_import",
            "fresh_waiter",
            "budget",
            "replica_closed",
            "extend_oom_blockers",
        ] {
            assert_eq!(
                sample(
                    &registry,
                    "max_scheduler_admission_held",
                    &[("reason", reason), ("replica", replica)]
                ),
                Some(0),
                "{reason} replica {replica}"
            );
        }
    }
    for cause in ["recompute", "import_fallback", "served_whole", "other"] {
        for paired in ["true", "false"] {
            assert_eq!(
                sample(
                    &registry,
                    "max_scheduler_decode_stall_steps_total",
                    &[("cause", cause), ("paired", paired)]
                ),
                Some(0),
                "{cause} paired={paired}"
            );
        }
    }
    // What `guards.yaml` reads: the fatal-extend guard needs its series before
    // the first fatal extend, and every rate guard needs its denominator.
    for reason in ["extend_oom_self", "extend_oom_victim", "extend_oom_fatal"] {
        assert_eq!(
            sample(
                &registry,
                "max_cache_extend_oom_count_total",
                &[("reason", reason)]
            ),
            Some(0),
            "{reason}"
        );
    }
    assert_eq!(
        sample(
            &registry,
            "max_request_count_total",
            &[("model", "test/model")]
        ),
        Some(0)
    );
    for reason in ["stop", "length", "cancelled", "error"] {
        assert_eq!(
            sample(
                &registry,
                "max_request_finish_count_total",
                &[("reason", reason)]
            ),
            Some(0),
            "{reason}"
        );
    }
    for reason in [
        "grammar_enforcement_failed",
        "kv_admission_exhausted",
        "kv_recompute_deadline",
    ] {
        assert_eq!(
            sample(
                &registry,
                "max_stream_termination_count_total",
                &[("reason", reason)]
            ),
            Some(0),
            "{reason}"
        );
    }
    // Change P's recompute bookkeeping. The cancel guard divides by
    // `max.request.count`, so both carry the model.
    for origin in ["import", "local"] {
        assert_eq!(
            sample(
                &registry,
                "max_request_cancelled_before_first_token_total",
                &[("origin", origin), ("model", "test/model")]
            ),
            Some(0),
            "{origin}"
        );
        assert_eq!(
            sample(
                &registry,
                "max_cache_recompute_tokens_total",
                &[("kind", origin)]
            ),
            Some(0),
            "{origin}"
        );
    }
    // Change P's holds and escalations, and every extend-OOM reason under
    // every victim kind, before any extend fails.
    for outcome in ["claimed", "escalated"] {
        assert_eq!(
            sample(
                &registry,
                "max_cache_kv_holds_total",
                &[("outcome", outcome)]
            ),
            Some(0),
            "{outcome}"
        );
    }
    for reason in [
        "extend_oom_self",
        "extend_oom_victim",
        "extend_oom_fatal",
        "extend_oom_escalation",
        "claim_recycle",
    ] {
        for kind in ["import", "local", "recompute"] {
            assert_eq!(
                sample(
                    &registry,
                    "max_cache_extend_oom_count_total",
                    &[("reason", reason), ("victim_kind", kind)]
                ),
                Some(0),
                "{reason} {kind}"
            );
        }
    }
    // Every release path, `idle_flush` included, before any release.
    for path in ["immediate", "leased", "idle_flush"] {
        assert_eq!(
            sample(&registry, "max_cache_kv_release_total", &[("path", path)]),
            Some(0),
            "{path}"
        );
    }

    // Fault injection and the page audit, so an engine with neither on
    // still reports zero pins beside zero violations.
    for counter in [
        "max_cache_fault_injections_total",
        "max_cache_kv_page_audit_pins_total",
        "max_cache_kv_page_audit_violations_total",
    ] {
        assert_eq!(sample(&registry, counter, &[]), Some(0), "{counter}");
    }

    // Distinct multiplicities, so two swapped labels cannot pass.
    for _ in 0..2 {
        record_disagg_reservation_outcome(ReservationOutcome::NoSeat);
    }
    record_disagg_reservation_outcome(ReservationOutcome::Granted);
    record_disagg_served_whole_admitted(3);
    record_disagg_live_reservations(1, 4);
    record_replica_kv_pages(ReplicaPageGauge::Used, 1, 0, 5);
    record_replica_kv_pages(ReplicaPageGauge::Budget, 1, 0, 6);
    record_replica_kv_pages(ReplicaPageGauge::ReservedUnwritten, 0, 1, 7);
    for _ in 0..3 {
        record_decode_stall_step(DecodeStallCause::ImportFallback, true);
    }
    record_decode_stall_step(DecodeStallCause::Recompute, false);
    record_admission_held(AdmissionHeldReason::FreshWaiter, 1, 8);
    record_kv_release(KvReleasePath::Immediate, 9);
    record_kv_release(KvReleasePath::Leased, 10);
    record_kv_release(KvReleasePath::IdleFlush, 11);

    let outcome = |o| {
        sample(
            &registry,
            "max_disagg_reservation_outcome_total",
            &[("outcome", o)],
        )
    };
    assert_eq!(
        (
            outcome("no_seat"),
            outcome("granted"),
            outcome("no_kv_pages")
        ),
        (Some(2), Some(1), Some(0))
    );
    assert_eq!(
        sample(&registry, "max_disagg_served_whole_admitted_total", &[]),
        Some(3)
    );
    assert_eq!(
        sample(
            &registry,
            "max_disagg_live_reservations",
            &[("replica", "1")]
        ),
        Some(4)
    );
    let pages =
        |name, replica, class| sample(&registry, name, &[("replica", replica), ("class", class)]);
    assert_eq!(pages("max_cache_replica_used_blocks", "1", "0"), Some(5));
    assert_eq!(pages("max_cache_replica_budget_pages", "1", "0"), Some(6));
    assert_eq!(
        pages("max_cache_reserved_unwritten_pages", "0", "1"),
        Some(7)
    );
    assert_eq!(
        pages("max_cache_reserved_unwritten_pages", "1", "0"),
        Some(0)
    );
    let stalls = |cause, paired| {
        sample(
            &registry,
            "max_scheduler_decode_stall_steps_total",
            &[("cause", cause), ("paired", paired)],
        )
    };
    assert_eq!(stalls("import_fallback", "true"), Some(3));
    assert_eq!(stalls("import_fallback", "false"), Some(0));
    assert_eq!(stalls("recompute", "false"), Some(1));
    assert_eq!(
        sample(
            &registry,
            "max_scheduler_admission_held",
            &[("reason", "fresh_waiter"), ("replica", "1")]
        ),
        Some(8)
    );

    let released = |path| sample(&registry, "max_cache_kv_release_total", &[("path", path)]);
    assert_eq!(
        (
            released("immediate"),
            released("leased"),
            released("idle_flush")
        ),
        (Some(9), Some(10), Some(11))
    );

    record_extend_oom(KvPreemptReason::ExtendOomVictim, VictimKind::Import);
    for _ in 0..2 {
        record_extend_oom(KvPreemptReason::ExtendOomEscalation, VictimKind::Recompute);
    }
    let extend_oom = |reason, kind| {
        sample(
            &registry,
            "max_cache_extend_oom_count_total",
            &[("reason", reason), ("victim_kind", kind)],
        )
    };
    assert_eq!(extend_oom("extend_oom_victim", "import"), Some(1));
    assert_eq!(extend_oom("extend_oom_victim", "local"), Some(0));
    assert_eq!(extend_oom("extend_oom_escalation", "recompute"), Some(2));
    record_kv_hold(KvHoldOutcome::Claimed);
    for _ in 0..3 {
        record_kv_hold(KvHoldOutcome::Escalated);
    }
    let holds = |outcome| {
        sample(
            &registry,
            "max_cache_kv_holds_total",
            &[("outcome", outcome)],
        )
    };
    assert_eq!((holds("claimed"), holds("escalated")), (Some(1), Some(3)));
    record_kv_preemption_victims(0);
    record_kv_preemption_victims(18);
    let victims = |series| sample(&registry, series, &[]);
    assert_eq!(
        (
            victims("max_cache_kv_preemption_victims_per_event_count"),
            victims("max_cache_kv_preemption_victims_per_event_sum"),
        ),
        (Some(2), Some(18))
    );

    record_stream_termination(StreamTerminationReason::KvAdmissionExhausted);
    for _ in 0..2 {
        record_stream_termination(StreamTerminationReason::KvRecomputeDeadline);
    }
    let terminations = |reason| {
        sample(
            &registry,
            "max_stream_termination_count_total",
            &[("reason", reason)],
        )
    };
    assert_eq!(
        (
            terminations("kv_admission_exhausted"),
            terminations("kv_recompute_deadline"),
            terminations("closed"),
        ),
        (Some(1), Some(2), Some(0))
    );
    record_cancelled_before_first_token(RequestOrigin::Import);
    for _ in 0..2 {
        record_recompute_tokens(RequestOrigin::Local, 300);
    }
    assert_eq!(
        (
            sample(
                &registry,
                "max_request_cancelled_before_first_token_total",
                &[("origin", "import")]
            ),
            sample(
                &registry,
                "max_request_cancelled_before_first_token_total",
                &[("origin", "local")]
            ),
            sample(
                &registry,
                "max_cache_recompute_tokens_total",
                &[("kind", "local")]
            ),
        ),
        (Some(1), Some(0), Some(600))
    );

    // The guards read waits above 30 s, and the recompute deadline defaults
    // to 120 s, so both are exact bucket bounds. A recompute_wait sample in
    // milliseconds lands on the right side of each.
    record_recompute_wait(RecomputeWaitOutcome::Admitted, Duration::from_secs(30));
    record_recompute_wait(RecomputeWaitOutcome::Admitted, Duration::from_secs(31));
    record_recompute_wait(RecomputeWaitOutcome::Rejected, Duration::from_secs(121));
    let waits = |outcome, le| {
        sample(
            &registry,
            "max_cache_recompute_wait_milliseconds_bucket",
            &[("outcome", outcome), ("le", le)],
        )
    };
    assert_eq!(
        (
            waits("admitted", "30000"),
            waits("admitted", "120000"),
            waits("rejected", "120000"),
            waits("rejected", "+Inf"),
        ),
        (Some(1), Some(2), Some(0), Some(1))
    );

    let legacy = || {
        sample(
            &registry,
            "max_cache_extend_oom_legacy",
            &[("model", "test/model")],
        )
    };
    record_extend_oom_legacy(true);
    assert_eq!(legacy(), Some(1));
    record_extend_oom_legacy(false);
    assert_eq!(legacy(), Some(0));

    let mode = |startup: &str| {
        sample(
            &registry,
            "max_disagg_output_reserve_mode",
            &[("model", "test/model"), ("startup_mode", startup)],
        )
    };
    record_disagg_output_reserve_mode(true, "incremental");
    assert_eq!(mode("incremental"), Some(1));
    record_disagg_output_reserve_mode(false, "incremental");
    assert_eq!(
        mode("incremental"),
        Some(0),
        "a downgrade keeps its startup tag"
    );

    let ppm = || {
        sample(
            &registry,
            "max_cache_fault_injection_ppm",
            &[("model", "test/model")],
        )
    };
    record_fault_injection_ppm(1_900);
    assert_eq!(ppm(), Some(1_900));
    record_fault_injection_ppm(0);
    assert_eq!(ppm(), Some(0));
    for _ in 0..2 {
        record_fault_injection();
    }
    record_kv_page_audit_pins(7);
    record_kv_page_audit_violation();
    assert_eq!(
        (
            sample(&registry, "max_cache_fault_injections_total", &[]),
            sample(&registry, "max_cache_kv_page_audit_pins_total", &[]),
            sample(&registry, "max_cache_kv_page_audit_violations_total", &[]),
        ),
        (Some(2), Some(7), Some(1))
    );
}
