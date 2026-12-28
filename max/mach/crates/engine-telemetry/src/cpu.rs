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
//! On-demand CPU sampling profiler.
//!
//! Answers the question the phase accounting cannot: *which code* burns host
//! CPU. The phase table says a region is expensive; this says what inside it is.
//!
//! # What it measures, and what it does not
//!
//! Sampling is driven by `ITIMER_PROF`, which advances with **CPU time**, so a
//! thread blocked waiting for the device receives no samples. That is a feature
//! here rather than a gap: the digest's most useful CPU view is "host work that
//! was not waiting", and a CPU-time profiler produces exactly that without any
//! filtering. It does mean off-CPU time is invisible — read it against the
//! phase table, which measures wall time including the blocking phases.
//!
//! The one way this misleads is a spin-waiting device sync, which burns CPU
//! while semantically waiting. [`summarize`] flags that rather than letting it
//! masquerade as host work.
//!
//! # Unwinder choice
//!
//! Uses framehop, which resolves unwind info from pre-loaded module data rather
//! than calling into libunwind from the signal handler, so the handler stays off
//! libunwind's locks. The frame-pointer unwinder yields no leaf symbols in this
//! workspace, even built with `-C force-frame-pointers=yes`.

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    path::PathBuf,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use crate::digest::schema::{CpuArtifacts, CpuProfile, CpuSampling, HotFrame, ThreadCpu};

/// Default sampling rate. Prime, to avoid aliasing with a periodic engine loop.
pub const DEFAULT_HZ: i32 = 199;

/// Longest capture a caller may request. A sampling profiler holds a global
/// signal handler for its whole window, so an unbounded request would arm the
/// process indefinitely.
pub const MAX_CAPTURE_SECONDS: u64 = 120;

/// Symbols retained in the digest. The full profile is on disk; this is the
/// ranked head a reader can act on.
const TOP_FRAMES: usize = 25;

/// Frames whose share of samples is below this are noise at any realistic
/// capture length.
const MIN_FRAME_PCT: f64 = 0.5;

/// Unwinding into these is where a signal-handler profiler deadlocks.
const BLOCKLIST: &[&str] = &["libc", "libgcc", "pthread", "vdso", "libdl"];

/// Substrings identifying a device synchronization frame. A spin-waiting sync
/// burns CPU while semantically waiting, so samples landing here are reported
/// separately instead of counting as host work.
const DEVICE_SYNC_MARKERS: &[&str] = &[
    "cuStreamSynchronize",
    "cuEventSynchronize",
    "cuCtxSynchronize",
    "cudaStreamSynchronize",
    "cudaDeviceSynchronize",
    "hipStreamSynchronize",
    "hipDeviceSynchronize",
];

static ACTIVE: AtomicBool = AtomicBool::new(false);
static LAST: Mutex<Option<CpuProfile>> = Mutex::new(None);
static ARTIFACT_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Override where collapsed-stack artifacts are written. Idempotent.
pub fn set_artifact_dir(dir: PathBuf) {
    let _ = ARTIFACT_DIR.set(dir);
}

fn artifact_dir() -> PathBuf {
    ARTIFACT_DIR
        .get()
        .cloned()
        .unwrap_or_else(|| std::env::temp_dir().join("mach-profile"))
}

pub(crate) fn last_cell() -> &'static Mutex<Option<CpuProfile>> {
    crate::context::current().map_or(&LAST, |ctx| &ctx.last_cpu)
}

/// The most recent completed capture, for the digest to embed.
#[must_use]
pub fn last() -> Option<CpuProfile> {
    last_cell()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// True while a capture is armed, so a second request is refused rather than
/// silently returning the first one's data.
#[must_use]
pub fn is_capturing() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Clears the armed flag on every exit path, including a panic mid-capture.
struct ActiveGuard;
impl Drop for ActiveGuard {
    fn drop(&mut self) {
        ACTIVE.store(false, Ordering::Release);
    }
}

/// Arm the profiler, sample for `seconds`, and summarize.
///
/// Blocks for the requested duration. `seconds` is clamped to
/// [`MAX_CAPTURE_SECONDS`].
///
/// # Errors
///
/// Returns an error when `seconds` is not finite, a capture is already
/// running, or the profiler cannot be started.
pub fn capture(seconds: f64, hz: i32) -> Result<CpuProfile, String> {
    // `f64::clamp` propagates NaN, and `Duration::from_secs_f64` panics on it.
    if !seconds.is_finite() {
        return Err(format!(
            "capture seconds must be a finite number, got {seconds}"
        ));
    }

    if ACTIVE.swap(true, Ordering::AcqRel) {
        return Err("a CPU capture is already running".to_string());
    }
    let _active = ActiveGuard;

    // The cap is a small integer count of seconds, exactly representable in f64.
    #[allow(clippy::cast_precision_loss)]
    let seconds = seconds.clamp(0.1, MAX_CAPTURE_SECONDS as f64);
    let hz = hz.clamp(1, 1000);

    let guard = pprof::ProfilerGuardBuilder::default()
        .frequency(hz)
        .blocklist(BLOCKLIST)
        .build()
        .map_err(|e| format!("could not start the CPU profiler: {e}"))?;

    std::thread::sleep(Duration::from_secs_f64(seconds));

    let report = guard
        .report()
        .build()
        .map_err(|e| format!("could not build the CPU report: {e}"))?;

    let profile = summarize(&report, hz, seconds);
    *last_cell()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(profile.clone());
    Ok(profile)
}

/// Percentage of `total`, or zero when nothing was sampled.
fn pct(n: u64, total: u64) -> f64 {
    if total == 0 {
        0.0
    } else {
        #[allow(clippy::cast_precision_loss)]
        {
            n as f64 / total as f64 * 100.0
        }
    }
}

/// Best-effort crate attribution from a Rust symbol's leading path segment.
///
/// Deliberately conservative: a wrong crate name sends a reader to the wrong
/// code, which is worse than no name. Rust crate names are lowercase
/// `snake_case`, so anything with a capital — a C++ namespace like `M::Profiling`,
/// a driver symbol like `cuStreamSynchronize` — is rejected rather than guessed
/// at.
fn crate_of(symbol: &str) -> Option<String> {
    let head = symbol.split("::").next()?.trim_start_matches(['<', '&']);
    let is_crate_ident = !head.is_empty()
        && head.starts_with(|c: char| c.is_ascii_lowercase())
        && head
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
    is_crate_ident.then(|| head.replace('_', "-"))
}

fn is_device_sync(symbol: &str) -> bool {
    DEVICE_SYNC_MARKERS.iter().any(|m| symbol.contains(m))
}

/// Reduce a pprof report to the bounded, ranked form the digest carries.
fn summarize(report: &pprof::Report, hz: i32, seconds: f64) -> CpuProfile {
    let mut total: u64 = 0;
    let mut per_thread: BTreeMap<String, u64> = BTreeMap::new();
    // Self = the leaf frame the sample landed in; total = anywhere on the stack.
    let mut self_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut total_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut device_sync: u64 = 0;
    let mut collapsed = String::new();

    for (frames, count) in &report.data {
        let count = u64::try_from(*count).unwrap_or(0);
        if count == 0 {
            continue;
        }
        total += count;
        *per_thread.entry(frames.thread_name.clone()).or_default() += count;

        // pprof orders frames innermost-first.
        let names: Vec<String> = frames
            .frames
            .iter()
            .map(|f| {
                f.first()
                    .map_or_else(|| "<unknown>".to_string(), ToString::to_string)
            })
            .collect();

        if let Some(leaf) = names.first() {
            *self_counts.entry(leaf.clone()).or_default() += count;
        }
        if names.iter().any(|n| is_device_sync(n)) {
            device_sync += count;
        }
        // A recursive stack must not count once per occurrence.
        let mut seen = std::collections::BTreeSet::new();
        for n in &names {
            if seen.insert(n.as_str()) {
                *total_counts.entry(n.clone()).or_default() += count;
            }
        }

        // Collapsed-stack line: outermost-first, semicolon-separated.
        let _ = write!(collapsed, "{}", frames.thread_name);
        for n in names.iter().rev() {
            let _ = write!(collapsed, ";{}", n.replace(';', ":"));
        }
        let _ = writeln!(collapsed, " {count}");
    }

    let mut threads: Vec<ThreadCpu> = per_thread
        .into_iter()
        .map(|(name, samples)| ThreadCpu {
            name,
            samples,
            pct: pct(samples, total),
        })
        .collect();
    threads.sort_by(|a, b| b.samples.cmp(&a.samples).then_with(|| a.name.cmp(&b.name)));

    let mut hot_frames: Vec<HotFrame> = self_counts
        .into_iter()
        .map(|(symbol, self_samples)| {
            let total_samples = total_counts.get(&symbol).copied().unwrap_or(self_samples);
            HotFrame {
                crate_name: crate_of(&symbol),
                device_sync: is_device_sync(&symbol),
                symbol,
                self_pct: pct(self_samples, total),
                total_pct: pct(total_samples, total),
                self_samples,
            }
        })
        .filter(|f| f.self_pct >= MIN_FRAME_PCT)
        .collect();
    hot_frames.sort_by(|a, b| {
        b.self_samples
            .cmp(&a.self_samples)
            .then_with(|| a.symbol.cmp(&b.symbol))
    });
    let dropped = hot_frames.len().saturating_sub(TOP_FRAMES);
    hot_frames.truncate(TOP_FRAMES);

    let collapsed_path = write_collapsed(&collapsed);

    CpuProfile {
        sampling: CpuSampling {
            hz: u32::try_from(hz).unwrap_or(0),
            duration_ms: seconds * 1000.0,
            samples: total,
            unwinder: "framehop".to_string(),
            method: "ITIMER_PROF / SIGPROF; on-CPU time only, so time blocked waiting for \
                     the device is invisible here — read it against time_accounting"
                .to_string(),
        },
        threads,
        hot_frames,
        frames_below_threshold: dropped,
        device_sync_pct: pct(device_sync, total),
        artifacts: CpuArtifacts {
            collapsed: collapsed_path,
        },
    }
}

/// Write the folded-stack artifact, the format flamegraph tools read. Returns
/// the path, or `None` when it could not be written — a missing artifact must
/// not fail the capture whose summary is already computed.
fn write_collapsed(body: &str) -> Option<String> {
    if body.is_empty() {
        return None;
    }
    let dir = artifact_dir();
    if let Err(e) = std::fs::create_dir_all(&dir) {
        tracing::warn!("engine-telemetry: cannot create {}: {e}", dir.display());
        return None;
    }
    let path = dir.join("cpu.folded");
    match std::fs::write(&path, body) {
        Ok(()) => Some(path.display().to_string()),
        Err(e) => {
            tracing::warn!("engine-telemetry: cannot write {}: {e}", path.display());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ACTIVE` admits one capture per process, so tests that capture would
    /// otherwise refuse each other at random when cargo runs them in parallel.
    static CAPTURING: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn capture_serially() -> std::sync::MutexGuard<'static, ()> {
        CAPTURING
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[test]
    fn a_short_capture_returns_samples_with_thread_names() {
        let _serial = capture_serially();
        let dir = std::env::temp_dir().join("mach-profile-test");
        set_artifact_dir(dir.clone());

        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let worker = {
            let stop = stop.clone();
            std::thread::Builder::new()
                .name("engine:loop".into())
                .spawn(move || {
                    let mut acc = 1u64;
                    while !stop.load(Ordering::Relaxed) {
                        for i in 0..50_000u64 {
                            acc = acc.wrapping_mul(3).wrapping_add(i);
                        }
                    }
                    acc
                })
                .unwrap()
        };

        let profile = capture(0.6, DEFAULT_HZ).expect("capture must succeed");
        stop.store(true, Ordering::Relaxed);
        let _ = worker.join();

        assert!(profile.sampling.samples > 0, "a busy process must sample");
        // pprof names a sampled thread only on gnu targets; elsewhere the name
        // is its numeric pthread id, and macOS delivers `ITIMER_PROF` unevenly.
        #[cfg(target_os = "linux")]
        assert!(
            profile.threads.iter().any(|t| t.name == "engine:loop"),
            "the sampler must cover threads other than the caller's: {:?}",
            profile.threads
        );
        assert!(
            profile.sampling.method.contains("on-CPU time only"),
            "the on-CPU limitation must travel with the numbers"
        );
        // Percentages are shares of the same total, so they cannot exceed 100.
        let thread_pct: f64 = profile.threads.iter().map(|t| t.pct).sum();
        assert!(
            thread_pct <= 100.5,
            "thread shares must sum to the whole, got {thread_pct}"
        );
    }

    #[test]
    fn a_second_concurrent_capture_is_refused_rather_than_racing() {
        let _serial = capture_serially();
        // Long enough that the refusal below lands while it is still sampling.
        let running = std::thread::spawn(|| capture(1.5, DEFAULT_HZ));

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !is_capturing() {
            assert!(
                std::time::Instant::now() < deadline,
                "the background capture never armed"
            );
            std::thread::yield_now();
        }

        let err = capture(0.1, DEFAULT_HZ).expect_err("must refuse");
        assert!(err.contains("already running"), "{err}");

        running.join().expect("capture thread").expect("capture");
        assert!(!is_capturing(), "the flag must clear when the capture ends");
    }

    #[test]
    fn a_non_finite_capture_window_is_refused_rather_than_panicking() {
        let _serial = capture_serially();
        // `f64` query parameters accept these, and `Duration::from_secs_f64`
        // panics on NaN rather than returning an error.
        for seconds in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = capture(seconds, DEFAULT_HZ).expect_err("must refuse");
            assert!(err.contains("finite"), "{err}");
        }
        assert!(
            !is_capturing(),
            "a refused capture must not arm the profiler"
        );
    }

    #[test]
    fn crate_attribution_reads_the_leading_path_segment() {
        assert_eq!(
            crate_of("engine_sched::grammar::compute"),
            Some("engine-sched".to_string())
        );
        assert_eq!(crate_of("<unknown>"), None);
        // C++ frames from MAX and driver symbols name no Rust crate, and
        // guessing one would point a reader at code that does not exist.
        assert_eq!(crate_of("M::Profiling::enable()"), None);
        assert_eq!(crate_of("cuStreamSynchronize"), None);
    }

    #[test]
    fn device_sync_frames_are_recognised_so_they_are_not_read_as_host_work() {
        assert!(is_device_sync("cuStreamSynchronize"));
        assert!(is_device_sync("libcuda.so!cudaDeviceSynchronize"));
        assert!(!is_device_sync("engine_rt::executor::build_inputs"));
    }
}
