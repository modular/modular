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
//! Ingesting a libkineto capture and summarizing it.
//!
//! Uses a hand-built trace in the format libkineto emits, so the parse, the
//! batch grouping, and every derived statistic are exercised on realistic
//! input rather than on internal structs.

use engine_telemetry::{digest::schema::GpuProfile, gpu};

/// The widest window a kernel can carry past the real B200
/// `baseTimeNanoseconds` — (`i64::MAX` − base) / 1000 µs. Enough same-op copies
/// of it overflow i64.
const MAX_DUR_US: i64 = 7_440_404_248_854_775;
const BASE_NS: i64 = 1_782_967_788_000_000_000;

/// A batch-1 kernel event, the shape every adversarial capture below uses.
fn kernel_event(name: &str, ts: i64, dur: i64, stream: i64) -> String {
    format!(
        r#"{{"name":"{name}","cat":"kernel","ph":"X","ts":{ts},"dur":{dur},"pid":0,"tid":0,
           "args":{{"stream":{stream},"device":0,"External id":1}}}}"#
    )
}

fn batch_annotation() -> String {
    r#"{"name":"batch id=1 type=decode n=1","cat":"gpu_user_annotation","ph":"X","ts":0,"dur":5000,"pid":0,"tid":0,"args":{}}"#
        .to_string()
}

fn ingest(name: &str, events: &[String]) -> GpuProfile {
    let dir = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("trace.json");
    std::fs::write(
        &path,
        format!(
            r#"{{"baseTimeNanoseconds":{BASE_NS},"traceEvents":[{}]}}"#,
            events.join(",")
        ),
    )
    .unwrap();
    gpu::ingest_trace_file(&path).expect("a representable capture must digest")
}

/// A capture with two decode batches on one device: a fast norm and a slow
/// GEMM on stream 7, a concurrent collective on stream 8 that overlaps them,
/// and a deliberate idle stretch before the GEMM.
fn trace() -> String {
    fn kernel(name: &str, ts: i64, dur: i64, stream: i64, ext: u64) -> String {
        format!(
            r#"{{"name":"{name}","cat":"kernel","ph":"X","ts":{ts},"dur":{dur},"pid":0,"tid":0,
               "args":{{"stream":{stream},"device":0,"External id":{ext},
                        "est. achieved occupancy %":24}}}}"#
        )
    }

    let mut events: Vec<String> = Vec::new();

    for (batch, base) in [(1u64, 0i64), (2, 10_000)] {
        // The batch window annotation the engine emits; kernels join to it.
        events.push(format!(
            r#"{{"name":"batch id={batch} type=decode n=8","cat":"gpu_user_annotation",
               "ph":"X","ts":{base},"dur":5000,"pid":0,"tid":0,"args":{{}}}}"#
        ));
        // Stream 7: norm, then 900us of device idle, then a long GEMM.
        events.push(kernel("rms_norm_kernel", base + 100, 100, 7, batch));
        events.push(kernel(
            "cutlass::gemm::device_kernel<float>(Params)",
            base + 1100,
            2000,
            7,
            batch,
        ));
        // Stream 8 overlaps the whole span, so a naive sum would double-count.
        events.push(kernel("nccl_all_reduce", base + 100, 2900, 8, batch));
    }

    format!(r#"{{"traceEvents":[{}]}}"#, events.join(","))
}

#[test]
fn a_kineto_capture_becomes_a_bounded_device_summary() {
    let _telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let dir = std::env::temp_dir().join("mach-gpu-ingest-test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("trace.json");
    std::fs::write(&path, trace()).unwrap();

    let p = gpu::ingest_trace_file(&path).expect("a well-formed capture must ingest");

    // ---- Coverage ---------------------------------------------------------
    assert_eq!(p.coverage.captured_batches, 2);
    assert_eq!(p.coverage.kernels, 6);
    assert_eq!(p.coverage.devices, 1);
    assert!(
        p.coverage.method.contains("captured window"),
        "percentages must declare their denominator: {}",
        p.coverage.method
    );

    // ---- Busy is a union --------------------------------------------------
    // Per batch the device is continuously busy from t+100 (norm and collective
    // both start) to t+3100 (the GEMM ends): a 3000us union, 6000us across two
    // batches. Summing the six kernels instead gives 10_000us, which is both
    // wrong and larger than the window.
    assert_eq!(p.busy.len(), 1, "one device");
    assert!(
        (p.busy[0].busy_ms - 6.0).abs() < 0.01,
        "expected a 6.0 ms union, got {} ms — a sum would give 10.0",
        p.busy[0].busy_ms
    );
    assert!(
        p.busy[0].busy_pct <= 100.0,
        "a union cannot exceed the window, got {}%",
        p.busy[0].busy_pct
    );
    assert!((p.busiest_device_pct - p.busy[0].busy_pct).abs() < f64::EPSILON);

    // ---- Launch gaps, per stream, inside a batch --------------------------
    // Stream 7 idles 900us before the GEMM in each batch. Stream 8 runs
    // straight through and contributes nothing. The inter-batch stretch is
    // outside both batch windows and must not be counted.
    assert!(
        (p.launch_gaps.total_ms - 1.8).abs() < 0.01,
        "expected 2 x 900us of per-stream idle, got {} ms",
        p.launch_gaps.total_ms
    );
    let top = p
        .launch_gaps
        .top_between
        .first()
        .expect("the bracketing pair must be named");
    assert_eq!(top.after, "rms_norm_kernel");
    assert_eq!(top.before, "device_kernel", "template noise is stripped");
    assert_eq!(top.count, 2);

    // ---- Kernel ranking ---------------------------------------------------
    let gemm = p
        .kernels_top
        .iter()
        .find(|k| k.op == "device_kernel")
        .expect("the GEMM must be ranked");
    assert_eq!(gemm.count, 2);
    assert!((gemm.total_ms - 4.0).abs() < 0.01);
    assert!((gemm.median_us - 2000.0).abs() < 1.0);
    assert_eq!(gemm.occupancy_pct, Some(24.0));
    assert!(
        p.kernels_top
            .windows(2)
            .all(|w| w[0].total_ms >= w[1].total_ms),
        "kernels must be ranked by cost"
    );

    // Every kernel here is steady, and none has been through a kernel
    // profiler, so no roofline verdict may be implied.
    assert!(
        p.kernels_top.iter().all(|k| k.sol_pct.is_none()),
        "sol_pct must stay absent until the kernel-profiler layer runs"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// `baseTimeNanoseconds` anchors the capture to wall-clock time only. The
/// digest's numbers are offsets from the capture's own window, so carrying a
/// base must not move any of them.
#[test]
fn carrying_base_time_nanoseconds_leaves_the_digest_unchanged() {
    let _telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let dir = std::env::temp_dir().join("mach-gpu-ingest-base");
    std::fs::create_dir_all(&dir).unwrap();

    let without = dir.join("without.json");
    let with = dir.join("with.json");
    std::fs::write(&without, trace()).unwrap();
    // The same events; only the clock anchor differs.
    let anchored = trace().replacen(
        r#"{"traceEvents":"#,
        r#"{"baseTimeNanoseconds":1782967788000000000,"traceEvents":"#,
        1,
    );
    std::fs::write(&with, anchored).unwrap();

    let plain = gpu::ingest_trace_file(&without).expect("ingest");
    let based = gpu::ingest_trace_file(&with).expect("ingest");
    assert_eq!(
        serde_json::to_string(&plain).unwrap(),
        serde_json::to_string(&based).unwrap(),
        "the digest is window-relative, so a clock anchor must not move it"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_capture_with_no_batch_annotations_is_rejected_with_a_reason() {
    let _telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let dir = std::env::temp_dir().join("mach-gpu-ingest-empty");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("trace.json");
    // Kernels with no enclosing batch window cannot be attributed.
    std::fs::write(
        &path,
        r#"{"traceEvents":[{"name":"k","cat":"kernel","ph":"X","ts":0,"dur":10,"pid":0,"tid":0}]}"#,
    )
    .unwrap();

    let err = gpu::ingest_trace_file(&path).expect_err("must not report an empty summary");
    assert!(
        err.contains("no batch-grouped kernels"),
        "the reason must be actionable: {err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every kernel in this capture is individually representable, but the same-op
/// duration total and the launch-gap sums each accumulate past `i64::MAX`: the
/// digest must saturate them instead of panicking. 1,240 is the smallest count
/// of max-representable durations that overflows the per-op total.
#[test]
fn duration_sums_saturate_instead_of_panicking() {
    const COUNT: i64 = 1240;
    let _telemetry = engine_telemetry::test_scope::TestTelemetry::install();

    let mut events = vec![batch_annotation()];
    for _ in 0..COUNT {
        events.push(kernel_event("big_kernel", 0, MAX_DUR_US, 7));
    }
    // One full-width idle gap per stream; the gaps across the overlapping
    // streams — and the one (gap_a, gap_b) pair they share — sum past
    // `i64::MAX` the same way.
    for stream in 0..COUNT {
        events.push(kernel_event("gap_a", 0, 0, stream));
        events.push(kernel_event("gap_b", MAX_DUR_US, 0, stream));
    }

    let p = ingest("mach-gpu-ingest-overflow", &events);

    // The saturated bound itself is the expectation; both sides compute it
    // the same way, so the tolerance only guards against regressions.
    #[allow(clippy::cast_precision_loss)]
    let saturated_ms = i64::MAX as f64 / 1000.0;
    let big = p
        .kernels_top
        .iter()
        .find(|k| k.op == "big_kernel")
        .expect("the big op must be in the digest");
    assert_eq!(big.count, COUNT as u64);
    assert!((big.total_ms - saturated_ms).abs() < 1e-9);
    assert!((p.launch_gaps.total_ms - saturated_ms).abs() < 1e-9);
    // Derived statistics divide the exact sum: the mean stays the true
    // average and the share stays 100% once the exported total clamps.
    #[allow(clippy::cast_precision_loss)] // the pinned duration is the expectation
    let expected_mean_us = MAX_DUR_US as f64;
    assert!((big.mean_us - expected_mean_us).abs() < 2.0);
    assert!((big.pct_kernel_time - 100.0).abs() < 1e-9);
    // The window share divides the exact gap total too: the capture's 1,240
    // full-width gaps are 1,240× the window, not whatever the clamp leaves.
    assert!((p.launch_gaps.pct_of_window - 124_000.0).abs() < 1e-6);
    let pair = p
        .launch_gaps
        .top_between
        .iter()
        .find(|g| g.after == "gap_a" && g.before == "gap_b")
        .expect("the gap pair must be in the digest");
    assert_eq!(pair.count, COUNT as u64);
    assert!((pair.total_ms - saturated_ms).abs() < 1e-9);
}

/// More pairs than `TOP_GAP_PAIRS` can overflow i64, and clamped totals tie:
/// ranking must use the exact totals, clamping only what is exported. The
/// largest pair is alphabetically last, so a tie would drop it.
#[test]
fn top_between_ranks_on_exact_totals_before_clamping() {
    const STREAMS_PER_PAIR: usize = 1240; // enough full-width gaps to overflow i64
    const PAIRS: usize = 9; // one more than TOP_GAP_PAIRS
    let _telemetry = engine_telemetry::test_scope::TestTelemetry::install();

    let mut events = vec![batch_annotation()];
    let mut stream = 0i64;
    for pair in 0..PAIRS {
        // The last pair is the largest: one extra stream tips its exact
        // total above the eight that merely tie at the clamp.
        let streams = STREAMS_PER_PAIR + usize::from(pair == PAIRS - 1);
        for _ in 0..streams {
            let a = format!("pr{pair}a");
            let b = format!("pr{pair}b");
            events.push(kernel_event(&a, 0, 0, stream));
            events.push(kernel_event(&b, MAX_DUR_US, 0, stream));
            stream += 1;
        }
    }

    let p = ingest("mach-gpu-ingest-gap-rank", &events);
    assert_eq!(p.launch_gaps.top_between.len(), 8);
    let top = &p.launch_gaps.top_between[0];
    assert_eq!((top.after.as_str(), top.before.as_str()), ("pr8a", "pr8b"));
    assert_eq!(top.count, (STREAMS_PER_PAIR + 1) as u64);
}

/// `kernels_top` faces the same tie: more ops than `TOP_KERNELS` can overflow
/// i64, so the ranking uses the exact totals and clamps only the retained ops.
#[test]
fn kernels_top_ranks_on_exact_totals_before_clamping() {
    const KERNELS_PER_OP: usize = 1240; // enough max durations to overflow i64
    const OPS: usize = 21; // one more than TOP_KERNELS
    let _telemetry = engine_telemetry::test_scope::TestTelemetry::install();

    let mut events = vec![batch_annotation()];
    for op in 0..OPS {
        // The largest op is alphabetically last, so a clamped tie would drop it.
        let name = if op == OPS - 1 { "zz_big" } else { "aa_op" };
        let kernels = KERNELS_PER_OP + usize::from(op == OPS - 1);
        for _ in 0..kernels {
            events.push(kernel_event(&format!("{name}{op}"), 0, MAX_DUR_US, 7));
        }
    }

    let p = ingest("mach-gpu-ingest-kernel-rank", &events);
    assert_eq!(p.kernels_top.len(), 20);
    let top = &p.kernels_top[0];
    assert_eq!(top.op, "zz_big20");
    assert_eq!(top.count, (KERNELS_PER_OP + 1) as u64);
}
