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
//! Measurements reported without a verdict.
//!
//! The finding rules only fire for shapes somebody anticipated, so a digest made
//! of findings alone is *confidently silent* about everything else — and a
//! confidently silent diagnostic is a worse failure than a noisy one. This
//! module emits the headline of each measured dimension whatever its value,
//! carrying the threshold a rule declined to cross so the distance to the line
//! is visible rather than implied by absence.
//!
//! Observations deliberately have no severity, no gate, and no next step. They
//! are raw material for a reader who can notice a pattern the rules do not
//! encode; the moment one acquires a recommendation it belongs in
//! [`super::findings`], where it can be tested.

use super::{
    findings::thresholds,
    schema::{Digest, Observation},
};

/// Headline observations are capped so the section stays skimmable; the ranked
/// tables they summarize are already in the digest.
const MAX_OBSERVATIONS: usize = 10;

fn obs(id: &str, statement: String, metric: &str, value: f64, unit: &str, n: u64) -> Observation {
    Observation {
        id: id.to_string(),
        statement,
        metric: metric.to_string(),
        value,
        unit: unit.to_string(),
        n,
        below_threshold: None,
    }
}

fn reported(digest: &Digest, id: &str) -> bool {
    digest.findings.iter().any(|f| f.id == id)
}

/// The largest non-blocking executor phase, whether or not it cleared the bar,
/// plus whatever the engine is actually waiting on.
fn host_phases(digest: &Digest, out: &mut Vec<Observation>) {
    // A 9% phase says as much about where host time goes as an 11% one.
    if !reported(digest, "host-phase-dominant")
        && let Some(p) = digest
            .time_accounting
            .host_phases
            .iter()
            .filter(|p| p.kind == "leaf" && !p.blocking)
            .max_by(|a, b| a.pct_wall.total_cmp(&b.pct_wall))
    {
        {
            let mut o = obs(
                "top-host-phase",
                format!(
                    "`{}` is the largest non-blocking phase at {:.1}% of wall",
                    p.phase, p.pct_wall
                ),
                &format!("time_accounting.host_phases[{}].pct_wall", p.phase),
                p.pct_wall,
                "percent",
                p.n,
            );
            o.below_threshold = Some(thresholds::host_phase_dominant());
            out.push(o);
        }
    }

    // The largest blocking phase names what the engine is actually waiting on,
    // which no finding reports because waiting is not itself a defect.
    if let Some(p) = digest
        .time_accounting
        .host_phases
        .iter()
        .filter(|p| p.kind == "leaf" && p.blocking)
        .max_by(|a, b| a.pct_wall.total_cmp(&b.pct_wall))
    {
        out.push(obs(
            "top-blocking-phase",
            format!(
                "`{}` is the largest wait at {:.1}% of wall — time the host cannot shorten",
                p.phase, p.pct_wall
            ),
            &format!("time_accounting.host_phases[{}].pct_wall", p.phase),
            p.pct_wall,
            "percent",
            p.n,
        ));
    }
}

fn cpu(digest: &Digest, out: &mut Vec<Observation>) {
    let Some(cpu) = &digest.cpu else { return };
    {
        if !reported(digest, "cpu-hot-frame")
            && let Some(f) = cpu.hot_frames.iter().find(|f| !f.device_sync)
        {
            {
                let mut o = obs(
                    "top-cpu-frame",
                    format!(
                        "`{}` is the largest CPU consumer at {:.1}%",
                        f.symbol, f.self_pct
                    ),
                    "cpu.hot_frames[0].self_pct",
                    f.self_pct,
                    "percent",
                    cpu.sampling.samples,
                );
                o.below_threshold = Some(thresholds::cpu_hot_frame());
                out.push(o);
            }
        }
        if cpu.device_sync_pct > 0.0 {
            out.push(obs(
                "cpu-in-device-sync",
                format!(
                    "{:.1}% of CPU samples are inside a device synchronization call — \
                     spin-waiting, not host work",
                    cpu.device_sync_pct
                ),
                "cpu.device_sync_pct",
                cpu.device_sync_pct,
                "percent",
                cpu.sampling.samples,
            ));
        }
    }
}

fn device(digest: &Digest, out: &mut Vec<Observation>) {
    let Some(gpu) = &digest.gpu else { return };
    {
        if let Some(d) = gpu
            .busy
            .iter()
            .max_by(|a, b| a.busy_pct.total_cmp(&b.busy_pct))
        {
            out.push(obs(
                "device-busy",
                format!(
                    "device {} was busy {:.1}% of the captured window",
                    d.device, d.busy_pct
                ),
                "gpu.busiest_device_pct",
                d.busy_pct,
                "percent",
                gpu.coverage.kernels,
            ));
        }
        if let Some(k) = gpu.kernels_top.first() {
            out.push(obs(
                "top-kernel",
                format!(
                    "`{}` is {:.1}% of kernel time across {} launches, {} at a {:.0} us median",
                    k.op, k.pct_kernel_time, k.count, k.variance_class, k.median_us
                ),
                &format!("gpu.kernels_top[{}].pct_kernel_time", k.op),
                k.pct_kernel_time,
                "percent",
                k.count,
            ));
        }
        if !reported(digest, "launch-gap-stall") && gpu.launch_gaps.pct_of_window > 0.0 {
            let mut o = obs(
                "launch-gaps",
                format!(
                    "the device idled between kernels for {:.1}% of the captured window",
                    gpu.launch_gaps.pct_of_window
                ),
                "gpu.launch_gaps.pct_of_window",
                gpu.launch_gaps.pct_of_window,
                "percent",
                gpu.coverage.kernels,
            );
            o.below_threshold = Some(thresholds::launch_gap());
            out.push(o);
        }
    }
}

fn serving(digest: &Digest, out: &mut Vec<Observation>) {
    if let Some(t) = &digest.serving.tpot {
        out.push(obs(
            "tpot",
            format!("TPOT p50 {:.1} ms, p99 {:.1} ms", t.p50, t.p99),
            "serving.tpot.p50",
            t.p50,
            "ms",
            t.n,
        ));
    }
    if let Some(hit) = digest
        .pressure
        .prefix_cache_hit_rate_pct
        .as_ref()
        .filter(|_| digest.run.flags.prefix_caching)
    {
        {
            out.push(obs(
                "prefix-cache-hit-rate",
                format!("prefix cache served {:.1}% of prompt tokens", hit.value),
                "pressure.prefix_cache_hit_rate_pct",
                hit.value,
                "percent",
                hit.n,
            ));
        }
    }
    // Gated on `enabled` for the same reason the finding is: with spec off,
    // every batch records `spec_disabled` and the rate is a structural 0. The
    // threshold note would then read as a near-miss on a rule that never
    // applied, inviting "spec is configured and failing" — the opposite of what
    // an observation is for.
    if digest.spec_decode.enabled
        && !reported(digest, "spec-engagement-low")
        && let Some(rate) = &digest.spec_decode.engagement_rate_pct
    {
        {
            let mut o = obs(
                "spec-engagement",
                format!(
                    "speculative decode engaged on {:.1}% of decode batches",
                    rate.value
                ),
                "spec_decode.engagement_rate_pct",
                rate.value,
                "percent",
                rate.n,
            );
            o.below_threshold = Some(thresholds::spec_engagement());
            out.push(o);
        }
    }
}

/// Collect the headline of each measured dimension.
pub(super) fn observe(digest: &Digest) -> Vec<Observation> {
    let mut out = Vec::new();
    host_phases(digest, &mut out);
    cpu(digest, &mut out);
    device(digest, &mut out);
    serving(digest, &mut out);
    out.truncate(MAX_OBSERVATIONS);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digest::schema::{CpuProfile, CpuSampling, HotFrame, PhaseStat};

    fn phase(name: &str, pct: f64, blocking: bool) -> PhaseStat {
        PhaseStat {
            phase: name.to_string(),
            kind: "leaf".to_string(),
            blocking,
            total_ms: pct,
            pct_wall: pct,
            p50_us: 1.0,
            p99_us: 1.0,
            n: 500,
        }
    }

    /// The recall fix: a phase just under the bar still gets reported, with the
    /// line it missed, instead of vanishing into silence.
    #[test]
    fn a_near_miss_is_reported_with_the_line_it_did_not_cross() {
        let mut d = Digest::default();
        d.time_accounting.host_phases = vec![phase("exec.build_inputs", 9.2, false)];

        let o = observe(&d);
        let top = o
            .iter()
            .find(|o| o.id == "top-host-phase")
            .expect("must report");
        assert!((top.value - 9.2).abs() < 0.01);
        let t = top
            .below_threshold
            .as_ref()
            .expect("a near-miss must carry the line it missed");
        assert!((t.value - 10.0).abs() < f64::EPSILON);
        assert!(
            t.basis.contains("not calibrated"),
            "an uncalibrated line must admit it: {}",
            t.basis
        );
    }

    /// No duplication: once a rule has judged something, the observation for it
    /// is redundant and would read as a second, weaker opinion.
    #[test]
    fn an_already_reported_dimension_is_not_observed_again() {
        let mut d = Digest::default();
        d.time_accounting.host_phases = vec![phase("exec.build_inputs", 30.0, false)];
        d.findings = vec![crate::digest::schema::Finding {
            id: "host-phase-dominant".to_string(),
            title: String::new(),
            severity: crate::digest::schema::Severity::High,
            layer: crate::digest::schema::Layer::Serving,
            confidence: crate::digest::schema::Confidence::High,
            evidence: crate::digest::schema::Evidence {
                metric: String::new(),
                value: 30.0,
                unit: String::new(),
                n: 1,
                method: String::new(),
                threshold: None,
            },
            gates: Vec::new(),
            source_hint: None,
            next_step: String::new(),
        }];
        assert!(observe(&d).iter().all(|o| o.id != "top-host-phase"));
    }

    /// Waiting is not a defect, so no rule reports it — but what the engine
    /// waits on is exactly what a reader needs to orient.
    #[test]
    fn the_largest_wait_is_always_named_even_though_no_rule_judges_it() {
        let mut d = Digest::default();
        d.time_accounting.host_phases = vec![
            phase("exec.gpu_wait", 62.0, true),
            phase("exec.retire", 3.0, false),
        ];

        let o = observe(&d);
        let wait = o
            .iter()
            .find(|o| o.id == "top-blocking-phase")
            .expect("must report");
        assert!(wait.statement.contains("exec.gpu_wait"));
        assert!(
            wait.below_threshold.is_none(),
            "a wait has no line to cross"
        );
    }

    #[test]
    fn a_device_sync_frame_is_not_offered_as_the_top_cpu_consumer() {
        let d = Digest {
            cpu: Some(CpuProfile {
                sampling: CpuSampling {
                    hz: 199,
                    duration_ms: 1000.0,
                    samples: 100,
                    unwinder: "framehop".to_string(),
                    method: "m".to_string(),
                },
                hot_frames: vec![
                    HotFrame {
                        symbol: "cuStreamSynchronize".to_string(),
                        self_pct: 80.0,
                        total_pct: 80.0,
                        self_samples: 80,
                        crate_name: None,
                        device_sync: true,
                    },
                    HotFrame {
                        symbol: "engine_rt::real_work".to_string(),
                        self_pct: 5.0,
                        total_pct: 5.0,
                        self_samples: 5,
                        crate_name: Some("engine-rt".to_string()),
                        device_sync: false,
                    },
                ],
                device_sync_pct: 80.0,
                ..CpuProfile::default()
            }),
            ..Digest::default()
        };

        let o = observe(&d);
        let top = o
            .iter()
            .find(|o| o.id == "top-cpu-frame")
            .expect("must report");
        assert!(top.statement.contains("real_work"), "{}", top.statement);
        assert!(
            o.iter().any(|o| o.id == "cpu-in-device-sync"),
            "the spin-wait share is still worth stating separately"
        );
    }

    #[test]
    fn an_empty_digest_observes_nothing_rather_than_zeroes() {
        assert!(observe(&Digest::default()).is_empty());
    }

    /// With spec off every batch records `spec_disabled`, so the rate is a
    /// structural 0 rather than a measurement. Reporting it against the
    /// "fires below 50%" line reads as a rule that should have fired — i.e. as
    /// spec being configured and failing — which is the inverse of the truth.
    #[test]
    fn engagement_is_not_observed_when_spec_is_switched_off() {
        let mut d = Digest::default();
        d.spec_decode.enabled = false;
        d.spec_decode.engagement_rate_pct = Some(crate::digest::schema::Scalar {
            value: 0.0,
            n: 8345,
            unit: "percent".to_string(),
            method: "test".to_string(),
        });

        assert!(observe(&d).iter().all(|o| o.id != "spec-engagement"));
    }

    /// The counterpart: with spec on, a healthy rate is exactly the kind of
    /// unjudged headline observations exist to carry.
    #[test]
    fn engagement_is_observed_when_spec_is_actually_running() {
        let mut d = Digest::default();
        d.spec_decode.enabled = true;
        d.spec_decode.engagement_rate_pct = Some(crate::digest::schema::Scalar {
            value: 92.0,
            n: 8345,
            unit: "percent".to_string(),
            method: "test".to_string(),
        });

        let o = observe(&d);
        let e = o
            .iter()
            .find(|o| o.id == "spec-engagement")
            .expect("must report");
        assert!(e.below_threshold.is_some(), "a rule looked and declined");
    }
}
