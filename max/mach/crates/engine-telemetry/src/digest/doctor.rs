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
//! Preflight: what this process can and cannot measure, and how to fix it.
//!
//! The failure mode this exists to kill is a ten-minute profiling run that
//! produces silence because one of several independent switches was off. Every
//! capability is checked up front and reported with the exact remedy, so a
//! missing precondition costs seconds instead of a run.

use std::sync::OnceLock;

use super::schema::{Capability, CapabilityStatus, Doctor};
use crate::kernel_export;

/// Probe for the kernel-capture backend, injected by the binary. This leaf crate
/// cannot depend on the MAX runtime shim, so the same fn-pointer seam the
/// capture arm/disarm hooks use applies here.
static CAPTURE_BACKEND_PROBE: OnceLock<fn() -> bool> = OnceLock::new();

/// Register the kernel-capture backend probe. Idempotent (first set wins).
/// Without it the capture row reports `unknown` rather than claiming absence.
pub fn set_capture_backend_probe(probe: fn() -> bool) {
    let _ = CAPTURE_BACKEND_PROBE.set(probe);
}

/// Probe for the vendor annotation shim, which decides whether NVTX/roctx
/// ranges reach an external profiler. Same injection seam as above.
static ANNOTATION_PROBE: OnceLock<fn() -> bool> = OnceLock::new();

/// Register the annotation-shim probe. Idempotent (first set wins).
pub fn set_annotation_probe(probe: fn() -> bool) {
    let _ = ANNOTATION_PROBE.set(probe);
}

fn annotations() -> Capability {
    match ANNOTATION_PROBE.get().map(|p| p()) {
        Some(true) => cap(
            "nvtx_annotations",
            CapabilityStatus::Available,
            "annotation shim resolved; ranges reach nsys / rocprof",
            None,
        ),
        Some(false) => cap(
            "nvtx_annotations",
            CapabilityStatus::Unavailable,
            "annotation shim did not resolve; profiler ranges are no-ops",
            Some(
                "build the profiler shim target and ensure it is on the loader path, or an \
                 external profile will show kernels with no phase context",
            ),
        ),
        None => cap(
            "nvtx_annotations",
            CapabilityStatus::Unknown,
            "annotation probe not registered by the binary",
            Some("the engine binary should call digest::set_annotation_probe at startup"),
        ),
    }
}

fn cap(name: &str, status: CapabilityStatus, detail: &str, remedy: Option<&str>) -> Capability {
    Capability {
        name: name.to_string(),
        status,
        detail: detail.to_string(),
        remedy: remedy.map(ToString::to_string),
    }
}

/// Which declared phases produced no sample, disclosed rather than judged.
///
/// Always `Available`: an unexercised path is a fact about the workload, not a
/// fault, so this row never gates readiness or adds noise to a healthy run.
fn phase_coverage() -> Capability {
    let silent = crate::phase::unobserved();
    if silent.is_empty() {
        return cap(
            "phase_coverage",
            CapabilityStatus::Available,
            "every declared phase produced at least one sample",
            None,
        );
    }
    let names: Vec<&str> = silent.iter().map(|p| p.id()).collect();
    cap(
        "phase_coverage",
        CapabilityStatus::Available,
        &format!(
            "{} of {} phases have no sample in this run: {}. Expected for a path this run \
             did not take (overlap off, spec off); if the path did run, the phase has no \
             emitter and its time is unattributed",
            silent.len(),
            crate::phase::recordable_count(),
            names.join(", ")
        ),
        None,
    )
}

fn build_profile() -> Capability {
    // A debug build aborts at GPU weight upload and its timings are not
    // comparable to anything, so this is a hard gate rather than a note.
    if cfg!(debug_assertions) {
        cap(
            "build_profile",
            CapabilityStatus::Degraded,
            "engine built with debug assertions",
            Some("rebuild with --config=release; debug timings are not comparable"),
        )
    } else {
        cap(
            "build_profile",
            CapabilityStatus::Available,
            "release build",
            None,
        )
    }
}

fn otel_export() -> Capability {
    #[cfg(not(feature = "otel"))]
    {
        cap(
            "otlp_export",
            CapabilityStatus::Unavailable,
            "built without the otel feature; spans are created but go nowhere",
            Some("rebuild with --features otel if you need spans in a collector"),
        )
    }
    #[cfg(feature = "otel")]
    match crate::otel::traces_endpoint() {
        None => cap(
            "otlp_export",
            CapabilityStatus::Degraded,
            "no OTLP traces endpoint configured \
             (OTEL_EXPORTER_OTLP_TRACES_ENDPOINT / OTEL_EXPORTER_OTLP_ENDPOINT unset, \
             or OTEL_SDK_DISABLED=true)",
            Some(
                "set OTEL_EXPORTER_OTLP_ENDPOINT (or OTEL_EXPORTER_OTLP_TRACES_ENDPOINT) \
                 to a reachable collector, and ensure OTEL_SDK_DISABLED is not true",
            ),
        ),
        Some(endpoint) => cap(
            "otlp_export",
            CapabilityStatus::Available,
            &format!("exporting to {endpoint}"),
            None,
        ),
    }
}

fn metrics(populated: bool) -> Capability {
    if populated {
        cap(
            "metrics_registry",
            CapabilityStatus::Available,
            "mach instruments present in the registry",
            None,
        )
    } else {
        cap(
            "metrics_registry",
            CapabilityStatus::Unavailable,
            "no mach instruments in the registry",
            Some(
                "the meter provider was not installed, or no traffic has been served yet; \
                 drive one request and retry",
            ),
        )
    }
}

/// Whether `MODULAR_MACH_ENABLE_KINETO` opts the plugin load in.
///
/// Must match the shim's gate exactly (`optIn[0] == '1'` in
/// `max-sys-internal/cpp/shim.cpp`). A looser reading here would report the
/// gate open for `true` or `yes` while the plugin load is still skipped, and
/// preflight claiming a capture will record when it cannot is the one failure
/// this endpoint exists to prevent. Public for the same reason: a second reading
/// of the variable elsewhere is a second chance to disagree with the shim.
#[must_use]
pub fn kineto_opt_in(value: &str) -> bool {
    value.starts_with('1')
}

/// Whether the environment opts the plugin load in at all.
#[must_use]
pub fn kineto_enabled_by_env() -> bool {
    std::env::var("MODULAR_MACH_ENABLE_KINETO").is_ok_and(|v| kineto_opt_in(&v))
}

fn kernel_capture() -> Capability {
    let backend = CAPTURE_BACKEND_PROBE.get().map(|p| p());
    let kineto_env = kineto_enabled_by_env();
    let export_configured = kernel_export::default_level() != kernel_export::KernelTraceLevel::Off
        || kernel_export::headers_allowed();

    match (backend, kineto_env) {
        (Some(false), _) => cap(
            "kernel_capture",
            CapabilityStatus::Unavailable,
            "the profiler plugin carrying the libkineto backend did not load",
            Some(
                "build //max/internal/profiler:MAXProfilerPlugin and name it with \
                 MODULAR_PROFILER_PLUGIN (or place it beside the engine libraries); \
                 without it an armed capture records nothing",
            ),
        ),
        (_, false) => cap(
            "kernel_capture",
            CapabilityStatus::Unavailable,
            "MODULAR_MACH_ENABLE_KINETO is not set, so arming a capture is a no-op",
            Some("set MODULAR_MACH_ENABLE_KINETO=1 and restart the engine"),
        ),
        (Some(true), true) if export_configured => cap(
            "kernel_capture",
            CapabilityStatus::Available,
            "profiler plugin loaded and capture reachable",
            None,
        ),
        (Some(true), true) => cap(
            "kernel_capture",
            CapabilityStatus::Degraded,
            "profiler plugin loaded but no export level or header path is enabled",
            Some(
                "pass --kernel-trace-level, or leave --kernel-trace-headers on and send \
                  an x-mach-trace-level header",
            ),
        ),
        // Whether the profiler plugin actually loaded is not observable from
        // Rust: the shim exposes arm/disarm and a recording flag, but no "is the
        // plugin loaded" query. Saying so beats guessing either way.
        (None, true) => cap(
            "kernel_capture",
            CapabilityStatus::Unknown,
            "capture is armable, but whether the profiler plugin loaded cannot be \
             determined from inside the process",
            Some(
                "arm a capture and confirm a trace file appears; no trace means the plugin \
                 is absent — build //max/internal/profiler:MAXProfilerPlugin and name it \
                 with MODULAR_PROFILER_PLUGIN",
            ),
        ),
    }
}

/// Layers of the design that are not implemented in this build. Reported as
/// capabilities so a consumer sees the gap explicitly rather than inferring it
/// from a missing digest section.
fn unimplemented_layers() -> Vec<Capability> {
    vec![
        if crate::phase::is_recording() {
            cap(
                "host_phase_accounting",
                CapabilityStatus::Available,
                "per-phase host time is being recorded",
                None,
            )
        } else {
            cap(
                "host_phase_accounting",
                CapabilityStatus::Degraded,
                "no host phases recorded yet",
                Some(
                    "drive a workload; until a batch runs, host_phases is empty and `bound` \
                     stays unknown",
                ),
            )
        },
        if crate::cpu::last().is_some() {
            cap(
                "cpu_sampling",
                CapabilityStatus::Available,
                "a CPU capture has been taken and is embedded in the digest",
                None,
            )
        } else {
            cap(
                "cpu_sampling",
                CapabilityStatus::Degraded,
                "sampling profiler is compiled in but no capture has been taken",
                Some(
                    "GET /debug/profile/cpu?seconds=10 to capture; the digest embeds the \
                     most recent one",
                ),
            )
        },
        if crate::gpu::last().is_some() {
            cap(
                "gpu_kernel_digest",
                CapabilityStatus::Available,
                "a kernel capture has been summarized into the digest",
                None,
            )
        } else {
            cap(
                "gpu_kernel_digest",
                CapabilityStatus::Degraded,
                "no kernel capture has been summarized yet",
                Some(
                    "arm a capture (see kernel_capture above), or ingest an existing kineto \
                     trace; without one there is no device busy time or kernel ranking",
                ),
            )
        },
    ]
}

/// Run the in-process preflight. Host-level checks that need to shell out —
/// profiler binaries, SM clock state, free device memory — belong to the
/// driving script, which merges its rows into this report.
#[must_use]
pub(super) fn run(metrics_populated: bool) -> Doctor {
    let mut capabilities = vec![
        build_profile(),
        metrics(metrics_populated),
        otel_export(),
        kernel_capture(),
        annotations(),
        phase_coverage(),
    ];
    capabilities.extend(unimplemented_layers());

    // "Ready" means the digest's implemented sections can be filled, not that
    // every future layer is present; otherwise it would read false forever.
    let ready = capabilities
        .iter()
        .filter(|c| matches!(c.name.as_str(), "build_profile" | "metrics_registry"))
        .all(|c| c.status == CapabilityStatus::Available);

    Doctor {
        capabilities,
        ready,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shim skips the plugin load unless the value starts with '1', so a
    /// doctor that accepts more would promise a capture the engine never arms.
    #[test]
    fn the_kineto_gate_reads_exactly_what_the_shim_reads() {
        for on in ["1", "1x"] {
            assert!(kineto_opt_in(on), "{on:?} opts in at shim.cpp");
        }
        for off in ["", "0", "true", "yes", "on", "01", " 1"] {
            assert!(!kineto_opt_in(off), "{off:?} does not opt in at shim.cpp");
        }
    }

    #[test]
    fn missing_metrics_blocks_readiness_and_says_why() {
        let doctor = run(false);
        assert!(!doctor.ready);
        let row = doctor
            .capabilities
            .iter()
            .find(|c| c.name == "metrics_registry")
            .expect("metrics row");
        assert_eq!(row.status, CapabilityStatus::Unavailable);
        assert!(
            row.remedy.is_some(),
            "an unavailable row must carry a remedy"
        );
    }

    #[test]
    fn every_non_available_capability_carries_a_remedy() {
        for row in run(true).capabilities {
            if row.status == CapabilityStatus::Available {
                continue;
            }
            assert!(
                row.remedy.is_some(),
                "{} is {:?} with no remedy, which leaves a reader stuck",
                row.name,
                row.status
            );
        }
    }

    #[test]
    fn unimplemented_layers_are_declared_rather_than_silently_absent() {
        let doctor = run(true);
        for name in ["host_phase_accounting", "cpu_sampling", "gpu_kernel_digest"] {
            assert!(
                doctor.capabilities.iter().any(|c| c.name == name),
                "{name} must appear so its absence is explicit"
            );
        }
    }

    #[test]
    fn silent_phases_are_named_and_never_gate_readiness() {
        // The recorder is process-global, so without this guard a concurrent
        // test's sample decides the outcome.
        let _guard = crate::phase::test_lock();
        let doctor = run(true);
        let row = doctor
            .capabilities
            .iter()
            .find(|c| c.name == "phase_coverage")
            .expect("phase coverage must be reported");
        assert_eq!(
            row.status,
            CapabilityStatus::Available,
            "an unexercised path is a fact about the workload, not a fault, so this row \
             stays available and cannot reach the readiness filter"
        );
        assert!(
            row.detail.contains("spec.teardown"),
            "a silent phase must be named, not just counted: {}",
            row.detail
        );
    }
}
