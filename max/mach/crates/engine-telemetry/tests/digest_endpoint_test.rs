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
//! The digest served over HTTP, built from a real registry.
//!
//! Lives in its own integration binary for the same reason as
//! `batch_throughput_test`: `install_meter_provider` is process-global, so the
//! provider must be installed before anything touches the registry. One test
//! per binary; a second would bind to the first's provider.

use std::time::Duration;

use engine_telemetry::{
    digest,
    metrics::{
        BatchKind, KvPreemptReason, VictimKind, record_batch_executed, record_extend_oom,
        record_spec_eligibility,
    },
    phase::{Phase, record},
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

async fn get(addr: std::net::SocketAddr, path: &str) -> String {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    stream
        .write_all(
            format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                .as_bytes(),
        )
        .await
        .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).await.unwrap();
    response
}

fn body_of(response: &str) -> &str {
    response
        .split_once("\r\n\r\n")
        .map_or(response, |(_, body)| body)
}

/// Drives the endpoints end to end and asserts the three properties the digest
/// exists to guarantee: it reports the *aggregate* throughput rather than the
/// mean-of-rates that read 6.9x low in production, it surfaces a ranked finding
/// for a condition the raw counters only imply, and it declares the layers this
/// build cannot measure instead of leaving them silently absent.
#[tokio::test]
#[allow(clippy::too_many_lines)] // One end-to-end path, asserted section by section.
async fn digest_endpoint_reports_derived_statistics_findings_and_limits() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();

    // The chunked-prefill shape: one full budget chunk plus small tails. The
    // mean of the per-batch rates badly understates the true aggregate.
    let prefills = [(8192u64, 210.0f64), (100, 20.0), (100, 20.0), (100, 20.0)];
    for (tokens, ms) in prefills {
        record_batch_executed(BatchKind::Prefill, ms, tokens, 0);
    }

    // Spec is configured but a whole-batch veto keeps it off almost always.
    for _ in 0..8 {
        record_spec_eligibility("eligible");
    }
    for _ in 0..192 {
        record_spec_eligibility("enforcing_grammar_no_fork");
    }
    for _ in 0..4 {
        record_extend_oom(KvPreemptReason::ExtendOomSelf, VictimKind::Local);
    }

    // Host phases, as the engine's scope guards would record them: a
    // device-blocked executor, real host work, nested detail, and a
    // concurrently-running scheduler.
    //
    // Paired with the batch they belong to, in the engine's order: a step's
    // phases accrue before its completion is recorded.
    for _ in 0..200 {
        record(Phase::ExecGpuWait, Duration::from_millis(4));
        record(Phase::ExecBuildInputs, Duration::from_micros(400));
        record(Phase::ExecH2dTokens, Duration::from_micros(150));
        record(Phase::ExecRetire, Duration::from_micros(100));
        record(Phase::SchedConstruct, Duration::from_micros(200));
        record_batch_executed(BatchKind::Decode, 5.0, 0, 16);
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = engine_telemetry::prometheus::serve(listener, registry).await;
    });

    // ---- JSON digest ------------------------------------------------------
    let response = get(addr, "/debug/profile/digest").await;
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    assert!(response.contains("application/json"), "{response}");

    let body = body_of(&response);
    assert!(
        body.len() <= digest::MAX_DIGEST_BYTES,
        "digest must respect its size cap, got {} bytes",
        body.len()
    );

    let parsed: digest::Digest = serde_json::from_str(body).expect("digest must deserialize");
    assert_eq!(parsed.schema_version, digest::SCHEMA_VERSION);

    // Aggregate, not mean-of-rates. The mean here is roughly 3,900 tok/s; the
    // true aggregate is roughly 31,000.
    let prefill = parsed
        .serving
        .prefill_throughput
        .as_ref()
        .expect("prefill throughput must be derived from the executed counters");
    let expected_tokens: u64 = prefills.iter().map(|(t, _)| t).sum();
    let expected_ms: f64 = prefills.iter().map(|(_, m)| m).sum();
    let expected = f64::from(u32::try_from(expected_tokens).unwrap()) / (expected_ms / 1000.0);
    assert!(
        (prefill.value - expected).abs() < 1.0,
        "expected aggregate {expected}, got {}",
        prefill.value
    );
    assert!(
        prefill.method.contains("aggregate"),
        "the method must say how the number was derived: {}",
        prefill.method
    );

    // Every reported number carries its denominator, and for a rate that
    // denominator is the contributing batches — not the tokens they carried,
    // which would read 8,492 here and imply far more evidence than exists.
    assert_eq!(
        prefill.n,
        u64::try_from(prefills.len()).unwrap(),
        "n must count the batches behind the ratio"
    );
    assert_eq!(parsed.window.batches.decode, 200);

    // Engagement is computed against decode-containing batches, which is the
    // only denominator that distinguishes "spec is off" from "spec rarely
    // accepts". The acceptance histograms alone cannot.
    let engagement = parsed
        .spec_decode
        .engagement_rate_pct
        .as_ref()
        .expect("engagement must be computed");
    assert!(
        (engagement.value - 4.0).abs() < 0.01,
        "8 eligible of 200 decode batches is 4%, got {}",
        engagement.value
    );

    // ---- Findings ---------------------------------------------------------
    let spec_finding = parsed
        .findings
        .iter()
        .find(|f| f.id == "spec-engagement-low")
        .expect("low engagement must be surfaced as a ranked finding");
    assert!(
        spec_finding.next_step.contains("enforcing_grammar_no_fork"),
        "the finding must name the dominant skip reason: {}",
        spec_finding.next_step
    );
    assert!(
        spec_finding
            .gates
            .iter()
            .any(|g| g.name == "sample_sufficient" && g.passed)
    );
    assert!(
        parsed.findings.iter().any(|f| f.id == "kv-pressure"),
        "KV extend-OOM retries must be surfaced"
    );
    // Ranked most-severe first.
    assert!(
        parsed
            .findings
            .windows(2)
            .all(|w| w[0].severity >= w[1].severity),
        "findings must be ranked by severity"
    );

    // ---- Honesty about what is missing ------------------------------------
    assert!(
        parsed.time_accounting.gpu_busy_pct.is_none(),
        "this build cannot measure device busy time and must not invent it"
    );
    // The stand-in must never stand alone: either it is labelled as not being
    // device busy time, or — as here, where synthetic forward times far exceed
    // the few milliseconds of real wall clock — it is labelled impossible and
    // the accounting finding fires. An unqualified percentage is the failure.
    let forward = parsed
        .time_accounting
        .forward_window_pct
        .as_ref()
        .expect("the host-measured stand-in should be present");
    if forward.value > 105.0 {
        assert!(
            forward.method.contains("IMPLAUSIBLE"),
            "an impossible ratio must be labelled: {}",
            forward.method
        );
        assert!(
            parsed
                .findings
                .iter()
                .any(|f| f.id == "time-accounting-implausible"),
            "an impossible ratio must also raise a finding, not just a label"
        );
    } else {
        assert!(
            forward.method.contains("NOT device busy"),
            "the stand-in must be labelled so it is never read as GPU utilization: {}",
            forward.method
        );
    }
    // Layers still unimplemented must be declared. Host phase accounting is no
    // longer among them — it is asserted as present below instead.
    assert!(
        parsed
            .provenance
            .known_limitations
            .iter()
            .any(|l| l.starts_with("gpu_kernel_digest")),
        "an unimplemented layer must be declared as a known limitation"
    );

    // ---- Host phase accounting -------------------------------------------
    // Recorded above via the phase recorder; assert the whole path from the
    // recorder through the single accounting book to the bound verdict.
    let phases = &parsed.time_accounting.host_phases;
    assert!(!phases.is_empty(), "recorded phases must reach the digest");
    assert!(
        phases.windows(2).all(|w| w[0].total_ms >= w[1].total_ms),
        "phases must be ranked by cost"
    );

    let gpu_wait = phases
        .iter()
        .find(|p| p.phase == "exec.gpu_wait")
        .expect("exec.gpu_wait must be present");
    assert_eq!(gpu_wait.kind, "leaf");
    assert!(gpu_wait.blocking, "device wait must be marked blocking");

    let h2d = phases
        .iter()
        .find(|p| p.phase == "exec.build_inputs.h2d_tokens")
        .expect("detail phases must be reported");
    assert_eq!(h2d.kind, "detail");

    // Detail time is nested inside its leaf, so it must not inflate the book.
    let accounted_ms = parsed
        .time_accounting
        .accounted_ms
        .expect("the accounting book must close");
    let leaf_sum: f64 = phases
        .iter()
        .filter(|p| p.kind == "leaf")
        .map(|p| p.total_ms)
        .sum();
    assert!(
        (accounted_ms - leaf_sum).abs() < 0.01,
        "accounted {accounted_ms} must equal the leaf sum {leaf_sum}, excluding detail"
    );

    assert_ne!(
        parsed.time_accounting.bound,
        Some(digest::schema::Bound::Unknown),
        "with phases recorded the window must be classified"
    );

    // ---- CPU sampling ------------------------------------------------------
    // Burn CPU on a named thread so the capture has something to find, then
    // assert the profile reaches both its own endpoint and the digest.
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let burner = {
        let stop = stop.clone();
        std::thread::Builder::new()
            .name("engine:loop".into())
            .spawn(move || {
                let mut acc = 1u64;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    for i in 0..50_000u64 {
                        acc = acc.wrapping_mul(3).wrapping_add(i);
                    }
                }
                acc
            })
            .unwrap()
    };

    let cpu_resp = get(addr, "/debug/profile/cpu?seconds=0.7").await;
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = burner.join();
    assert!(cpu_resp.starts_with("HTTP/1.1 200"), "{cpu_resp}");
    let cpu: digest::schema::CpuProfile =
        serde_json::from_str(body_of(&cpu_resp)).expect("cpu profile must deserialize");
    assert!(cpu.sampling.samples > 0, "the capture must find samples");
    assert_eq!(cpu.sampling.unwinder, "framehop");
    // pprof names a sampled thread only on gnu targets; elsewhere the name is
    // its numeric pthread id, and macOS delivers `ITIMER_PROF` unevenly.
    #[cfg(target_os = "linux")]
    assert!(
        cpu.threads.iter().any(|t| t.name == "engine:loop"),
        "the sampler must reach threads other than the HTTP handler's: {:?}",
        cpu.threads
    );
    assert!(
        cpu.sampling.method.contains("on-CPU"),
        "the on-CPU limitation must travel with the profile"
    );

    // The digest embeds the most recent capture, and the preflight flips.
    let after = get(addr, "/debug/profile/digest").await;
    let after: digest::Digest = serde_json::from_str(body_of(&after)).unwrap();
    let embedded = after.cpu.expect("the digest must embed the last capture");
    assert_eq!(embedded.sampling.samples, cpu.sampling.samples);
    assert!(
        after
            .provenance
            .capabilities
            .iter()
            .any(|c| c.name == "cpu_sampling"
                && c.status == digest::schema::CapabilityStatus::Available),
        "once a capture exists the preflight must report cpu_sampling available"
    );

    // ---- Markdown rendering ----------------------------------------------
    let md = get(addr, "/debug/profile/digest?format=md").await;
    assert!(md.contains("text/markdown"), "{md}");
    let md_body = body_of(&md);
    assert!(md_body.contains("# Mach profile digest"));
    assert!(md_body.contains("Speculative decode engaged on only"));
    let findings_at = md_body.find("## Findings").unwrap();
    let serving_at = md_body.find("## Serving").unwrap();
    assert!(findings_at < serving_at, "the conclusion must lead");

    // ---- Preflight --------------------------------------------------------
    let doctor = get(addr, "/debug/profile/doctor").await;
    assert!(doctor.starts_with("HTTP/1.1 200"), "{doctor}");
    let report: digest::Doctor = serde_json::from_str(body_of(&doctor)).unwrap();
    assert!(
        report
            .capabilities
            .iter()
            .any(|c| c.name == "kernel_capture"),
        "the preflight must state whether kernel capture will record"
    );
    for capability in &report.capabilities {
        if capability.status != engine_telemetry::digest::schema::CapabilityStatus::Available {
            assert!(
                capability.remedy.is_some(),
                "{} is not available and must say how to fix it",
                capability.name
            );
        }
    }

    // Methods are rejected rather than silently treated as GET.
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    stream
        .write_all(b"POST /debug/profile/digest HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut post = String::new();
    stream.read_to_string(&mut post).await.unwrap();
    assert!(post.starts_with("HTTP/1.1 405"), "{post}");
}
