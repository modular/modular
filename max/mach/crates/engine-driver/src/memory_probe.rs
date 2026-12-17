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
//! How a boot measures its memory before sizing the KV pool: on a stand-in
//! cache, one eager warmup shape at a time. See [`engine_core::memory_ledger`].

use engine_core::{
    Config, RuntimeBridge,
    memory_ledger::{self, AllocStats, ClaimSource, DeviceProbe, Ledger, Measurement},
};
use tracing::{info, warn};

/// Why a boot cannot measure its warmups, or `None` when every device's
/// memory manager is on and reporting: a disabled one reports zero live bytes
/// even with the weights resident. The registry and pipeline-stage boots
/// refuse with it; the artifact boot claims [`fallback_ledger`] instead.
#[must_use]
pub fn unmeasurable(rt: &dyn RuntimeBridge, n_devices: usize) -> Option<String> {
    let measurable = (0..n_devices).all(|i| rt.alloc_stats_on(i).is_some_and(|s| s.live_bytes > 0));
    (!measurable).then(|| {
        "memory ledger: the runtime reports no allocation statistics, so the KV pool cannot \
         be sized from a measurement; either MLRT's device memory manager is off \
         (MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE or \
         MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT is 0), or libmax was built with \
         the HAL device context, which keeps no allocation statistics"
            .to_owned()
    })
}

/// The [`ledger`] in place of a measurement: `eager_peak_bytes` and
/// the margin on every device as fallback claims, and
/// `vision_encoder_reserve_bytes` on device 0.
#[must_use]
pub fn fallback_ledger(
    n_devices: usize,
    eager_peak_bytes: u64,
    vision_encoder_reserve_bytes: u64,
) -> Ledger {
    let mut ledger = Ledger::new(n_devices);
    ledger.claim(
        "fallback eager peak (--fallback-eager-peak-bytes)",
        None,
        eager_peak_bytes,
        ClaimSource::Fallback,
    );
    if vision_encoder_reserve_bytes > 0 {
        ledger.claim(
            "vision encoder activations (--vision-encoder-reserve-bytes)",
            Some(0),
            vision_encoder_reserve_bytes,
            ClaimSource::Engine,
        );
    }
    ledger.claim(
        "margin",
        None,
        memory_ledger::margin_bytes(),
        ClaimSource::Fallback,
    );
    ledger
}

/// The smallest max single allocation across the first `n_devices`
/// devices, or `None` when none reports one.
#[must_use]
pub fn smallest_max_single_allocation_bytes(
    rt: &dyn RuntimeBridge,
    n_devices: usize,
) -> Option<u64> {
    (0..n_devices)
        .filter_map(|i| rt.max_single_allocation_bytes_on(i))
        .min()
}

/// `pool_bytes` capped at [`smallest_max_single_allocation_bytes`], logging
/// the cap and whether it bound: for the sized pool, where the cap can bind.
/// The stand-in's reference offer goes through [`cap_pool_bytes_silently`],
/// so a boot does not warn "capped" and then log "fits".
#[must_use]
pub fn cap_pool_bytes(rt: &dyn RuntimeBridge, n_devices: usize, pool_bytes: u64) -> u64 {
    let Some(cap) = smallest_max_single_allocation_bytes(rt, n_devices) else {
        return pool_bytes;
    };
    let bound = pool_bytes > cap;
    if bound {
        warn!(
            cap_gib = gib(cap),
            pool_gib = gib(pool_bytes),
            "memory ledger: the KV arena is capped at the devices' smallest max single \
             allocation, below the pool the offer left"
        );
    } else {
        info!(
            cap_gib = gib(cap),
            pool_gib = gib(pool_bytes),
            "memory ledger: the KV arena fits the devices' smallest max single allocation"
        );
    }
    pool_bytes.min(cap)
}

/// [`cap_pool_bytes`] without the log: the stand-in's reference offer, whose
/// cap the sized pool's own line reports.
#[must_use]
pub fn cap_pool_bytes_silently(rt: &dyn RuntimeBridge, n_devices: usize, pool_bytes: u64) -> u64 {
    smallest_max_single_allocation_bytes(rt, n_devices)
        .map_or(pool_bytes, |cap| pool_bytes.min(cap))
}

/// Why `measurement` cannot size a pool, or `None`: at least one eager
/// forward must have run, or the forward's transients and capture's pool went
/// unmeasured and nothing would hold room for them.
#[must_use]
pub fn unmeasured_forward(forward_ran: bool) -> Option<String> {
    (!forward_ran).then(|| {
        "memory ledger: no eager forward warmup ran on the stand-in KV cache, so the \
         forward's transients are unmeasured and the KV pool cannot be sized; the warmup \
         log above names the step that failed"
            .to_owned()
    })
}

/// Restarts every device's allocation peaks and returns the statistics at
/// that moment: the mark the next work is measured from.
#[must_use]
pub fn mark(rt: &dyn RuntimeBridge, n_devices: usize) -> Vec<AllocStats> {
    (0..n_devices)
        .filter_map(|i| {
            rt.reset_alloc_peaks_on(i);
            rt.alloc_stats_on(i)
        })
        .collect()
}

/// What each device allocated since `at` ([`mark`]).
#[must_use]
pub fn measure(rt: &dyn RuntimeBridge, at: &[AllocStats]) -> Vec<DeviceProbe> {
    at.iter()
        .enumerate()
        .map(|(i, base)| {
            let end = rt.alloc_stats_on(i).unwrap_or_default();
            DeviceProbe::from_stats(base, &end)
        })
        .collect()
}

/// Each device's [`RuntimeBridge::allocator_headroom_on`] now: the mark
/// [`measure_capture`] compares against.
#[must_use]
pub fn headroom(rt: &dyn RuntimeBridge, n_devices: usize) -> Vec<Option<u64>> {
    (0..n_devices)
        .map(|i| rt.allocator_headroom_on(i))
        .collect()
}

/// What graph capture holds on each device since `at` ([`mark`]) and
/// `headroom_at` ([`headroom`]). Captured graphs keep the blocks they drew
/// on a free list that never releases them, which can hold more than the
/// most capture had live at once, so a device's peak is raised to the
/// headroom capture took. Where headroom is unknown, the peak stands.
#[must_use]
pub fn measure_capture(
    rt: &dyn RuntimeBridge,
    at: &[AllocStats],
    headroom_at: &[Option<u64>],
) -> Vec<DeviceProbe> {
    let now = headroom(rt, at.len());
    (measure(rt, at).into_iter().zip(headroom_at.iter().zip(now)))
        .enumerate()
        .map(|(device, (probe, (&before, after)))| {
            let live_peak_bytes = probe.after_arena_peak_bytes;
            let held = held_by_capture(probe, before, after);
            if held.after_arena_peak_bytes > live_peak_bytes {
                info!(
                    device,
                    live_peak_gib = gib(live_peak_bytes),
                    held_gib = gib(held.after_arena_peak_bytes),
                    "memory ledger: graph capture holds more than its live peak; claiming what \
                     it holds"
                );
            }
            held
        })
        .collect()
}

fn held_by_capture(mut probe: DeviceProbe, before: Option<u64>, after: Option<u64>) -> DeviceProbe {
    if let (Some(before), Some(after)) = (before, after) {
        let taken = before.saturating_sub(after);
        probe.after_arena_peak_bytes = probe.after_arena_peak_bytes.max(taken);
    }
    probe
}

/// Logs one warmup shape's measurement, and warns about driver fallbacks.
pub fn log_shape(shape: &str, probes: &[DeviceProbe]) {
    for (device, p) in probes.iter().enumerate() {
        info!(
            shape,
            device,
            peak_gib = gib(p.after_arena_peak_bytes),
            resident_gib = gib(p.after_arena_resident_bytes),
            max_request_gib = gib(p.max_request_bytes),
            driver_fallbacks = p.driver_fallbacks,
            "memory ledger: warmup measured"
        );
        if p.driver_fallbacks > 0 {
            warn!(
                shape,
                device,
                driver_fallbacks = p.driver_fallbacks,
                "memory ledger: allocations fell back to the device driver with almost all of \
                 the offer left free; the ledger counts their bytes"
            );
        }
    }
}

/// Measured on Qwen3.8-27B-NVFP4, one B200 at TP1, bs64, against video
/// requests of 11660 embedding rows: a launch draws 4682 MiB with one request
/// in flight and 5300 MiB at 8 and 16. The engine encodes one launch at a
/// time, so this is a per-launch cost; 6 GiB is that rounded up, the figure
/// the fixed spec capture floor added for an encoder.
pub const UNMEASURED_ENCODER_CAPTURE_BYTES: u64 = 6 << 30;

/// The encoder term of device 0's capture floor
/// ([`UNMEASURED_ENCODER_CAPTURE_BYTES`]) on a boot whose spec adapter owns
/// capture, as the fixed spec floor held it. Zero on plain capture, without
/// an encoder, when the boot measured it, or when
/// `--vision-encoder-reserve-bytes` sized it, which the ledger then claims.
#[must_use]
pub fn unmeasured_encoder_capture_bytes(config: &Config, encoder_measured: bool) -> u64 {
    if !(config.spec.enabled && config.enable_graph_capture)
        || config.vision_mef_path.is_empty()
        || encoder_measured
        || config.vision_encoder_reserve_bytes.is_some()
    {
        0
    } else {
        UNMEASURED_ENCODER_CAPTURE_BYTES
    }
}

/// The eager room every graph capture holds free, per device
/// (`RuntimeBridge::set_capture_headroom`): what the boot's [`ledger`]
/// claims there less capture's own share and the persistent inputs the
/// warmups left allocated, that is the widest eager peak's transients and the
/// margin. `encoder_bytes` is held on device 0 on top
/// ([`unmeasured_encoder_capture_bytes`]).
#[must_use]
pub fn capture_floor(
    measurement: &Measurement,
    n_devices: usize,
    vision_encoder_reserve_bytes: u64,
    encoder_bytes: u64,
) -> Vec<usize> {
    floor(
        &ledger(measurement, n_devices, vision_encoder_reserve_bytes),
        measurement,
        n_devices,
        encoder_bytes,
    )
}

/// [`capture_floor`] of a boot sized from [`fallback_ledger`]: the fallback
/// eager peak and the margin.
#[must_use]
pub fn fallback_capture_floor(n_devices: usize, eager_peak_bytes: u64) -> Vec<usize> {
    floor(
        &fallback_ledger(n_devices, eager_peak_bytes, 0),
        &Measurement::default(),
        n_devices,
        0,
    )
}

fn floor(
    ledger: &Ledger,
    measurement: &Measurement,
    n_devices: usize,
    encoder_bytes: u64,
) -> Vec<usize> {
    (0..n_devices)
        .map(|device| {
            // Capture's measured pool, when it ran before sizing, is already
            // allocated when the floor is held, as the persistent inputs are.
            let allocated = measurement
                .capture_share_bytes
                .get(device)
                .copied()
                .unwrap_or(0)
                + measurement
                    .capture_pool_bytes
                    .get(device)
                    .copied()
                    .unwrap_or(0)
                + measurement.resident_bytes.get(device).copied().unwrap_or(0);
            let encoder = if device == 0 { encoder_bytes } else { 0 };
            let floor = ledger
                .claimed_on(device)
                .saturating_sub(allocated)
                .saturating_add(encoder);
            usize::try_from(floor).unwrap_or(usize::MAX)
        })
        .collect()
}

/// The floor captures on demand hold once serving starts: [`capture_floor`]
/// less the ledger's margin. The sampler warmup and the dKV, host tier and
/// P/D bring-up spend that margin by design, so holding it would refuse every
/// capture after them while the eager room itself is still free.
#[must_use]
pub fn serving_capture_floor(floor: &[usize]) -> Vec<usize> {
    let margin = usize::try_from(memory_ledger::margin_bytes()).unwrap_or(usize::MAX);
    floor
        .iter()
        .map(|&bytes| bytes.saturating_sub(margin))
        .collect()
}

/// Logs, per device, the graphs capture kept, the floor it held and the free
/// memory left. On a real device (`check`) the floor is claimed once more,
/// which proves the eager room is still free.
pub fn log_capture(rt: &mut dyn RuntimeBridge, captured: usize, floor: &[usize], check: bool) {
    for (device, &floor_bytes) in floor.iter().enumerate() {
        let free = rt.free_gpu_memory_bytes_on(device) as u64;
        let held = check.then(|| {
            floor_bytes == 0
                || engine_core::traits::claim_device_headroom(rt, floor_bytes, device).is_some()
        });
        info!(
            device,
            captured,
            floor_gib = gib(floor_bytes as u64),
            free_gib = gib(free),
            eager_room_held = held,
            "memory ledger: graph capture kept its graphs above the eager room"
        );
        if held == Some(false) {
            warn!(
                device,
                floor_gib = gib(floor_bytes as u64),
                "memory ledger: the eager room is no longer free after graph capture"
            );
        }
    }
}

/// After sizing on a boot with graph capture off: the ledger claimed no
/// capture share, so what the warmups after sizing allocate (the sampler
/// warmup's eager forward and its MEF's first init; the token pads are host
/// memory) is held to the eager claim instead, which covers an eager forward
/// at the widest batch. Past that claim and the margin, or on a driver
/// fallback, it warns and the boot goes on: the sampler's own init is not in
/// any claim, so the overrun is a hint to raise the margin, not proof the
/// pool is too large.
pub fn check_without_capture(kept: &[DeviceProbe], measurement: &Measurement) {
    log_shape("warmups after sizing (graph capture off)", kept);
    let overruns = eager_overruns(
        kept,
        &measurement.eager_peak_bytes,
        memory_ledger::margin_bytes(),
    );
    if overruns.is_empty() {
        info!(
            "memory ledger: graph capture is off; the warmups after sizing stayed inside the eager claim"
        );
        return;
    }
    warn!(
        "memory ledger: graph capture is off, and the warmups after sizing went past the \
         eager claim: {}. Eager forwards may fall back to the device driver while serving; \
         raise {} or lower --device-memory-utilization",
        overruns.join("; "),
        memory_ledger::MARGIN_ENV
    );
}

/// One message per device whose peak since the sized arena (`kept`) went
/// past its eager claim (`claim`) and `margin`, or that fell back to the
/// driver. Empty when every device fit.
fn eager_overruns(kept: &[DeviceProbe], claim: &[u64], margin: u64) -> Vec<String> {
    let mut out = Vec::new();
    for (device, k) in kept.iter().enumerate() {
        let claim = claim.get(device).copied().unwrap_or(0);
        if k.after_arena_peak_bytes > claim.saturating_add(margin) {
            out.push(format!(
                "device {device} peaked at {:.2} GiB above the sized arena, past its {:.2} GiB \
                 eager claim and the {:.2} GiB margin",
                gib(k.after_arena_peak_bytes),
                gib(claim),
                gib(margin)
            ));
        }
        if k.driver_fallbacks > 0 {
            out.push(format!(
                "device {device}: {} allocations ({:.2} GiB) fell back to the device driver",
                k.driver_fallbacks,
                gib(k.driver_fallback_bytes)
            ));
        }
    }
    out
}

/// The ledger of a boot: its measured claims and the margin.
/// `vision_encoder_reserve_bytes` is held on device 0, where the encoder
/// runs, by a boot whose vision warmup did not measure the encoder
/// (`Config::unmeasured_vision_reserve_bytes`); a boot whose did passes zero,
/// its encoder peak being one of `measurement`'s eager shapes.
#[must_use]
pub fn ledger(
    measurement: &Measurement,
    n_devices: usize,
    vision_encoder_reserve_bytes: u64,
) -> Ledger {
    let mut ledger = Ledger::from_measurement(measurement, n_devices);
    if vision_encoder_reserve_bytes > 0 {
        ledger.claim(
            "vision encoder activations (--vision-encoder-reserve-bytes)",
            Some(0),
            vision_encoder_reserve_bytes,
            ClaimSource::Engine,
        );
    }
    ledger
}

/// Per device, the bytes the driver reports in use grew by from `before` to
/// `after`: what a step after KV sizing allocated, inside MLRT or outside it
/// (UCX and NIXL allocate with the CUDA driver directly).
#[must_use]
pub fn grown_bytes(
    before: &[engine_core::kv_sizing::DeviceMemory],
    after: &[engine_core::kv_sizing::DeviceMemory],
) -> Vec<u64> {
    before
        .iter()
        .zip(after)
        .map(|(b, a)| (a.resident_bytes() as u64).saturating_sub(b.resident_bytes() as u64))
        .collect()
}

/// Logs what `step`, run after the KV pool was sized, took on each device.
/// The ledger never saw it, so it comes out of the margin and the
/// utilization headroom; past the margin, a later forward's transients can
/// run out of memory. Returns the devices past the margin.
pub fn check_after_sizing(step: &str, grown: &[u64], margin: u64) -> Vec<usize> {
    let mut over = Vec::new();
    for (device, &bytes) in grown.iter().enumerate() {
        if bytes == 0 {
            continue;
        }
        if bytes > margin {
            warn!(
                device,
                gib = gib(bytes),
                margin_gib = gib(margin),
                "memory ledger: {step} took more device memory after KV sizing than the \
                 ledger's margin; raise {} or lower --device-memory-utilization",
                memory_ledger::MARGIN_ENV,
            );
            over.push(device);
        } else {
            info!(
                device,
                gib = gib(bytes),
                margin_gib = gib(margin),
                "memory ledger: {step} took device memory after KV sizing, within the margin"
            );
        }
    }
    over
}

#[allow(clippy::cast_precision_loss)]
fn gib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1_u32 << 30)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn device(free: u64) -> engine_core::kv_sizing::DeviceMemory {
        engine_core::kv_sizing::DeviceMemory {
            free_bytes: usize::try_from(free).unwrap(),
            total_bytes: usize::try_from(180 * GIB).unwrap(),
        }
    }

    #[test]
    fn grown_bytes_is_what_each_device_lost_and_never_negative() {
        let before = [device(10 * GIB), device(10 * GIB)];
        let after = [device(9 * GIB), device(11 * GIB)];
        assert_eq!(grown_bytes(&before, &after), vec![GIB, 0]);
    }

    #[test]
    fn a_step_past_the_margin_is_named() {
        assert_eq!(
            check_after_sizing("dKV", &[GIB / 2, 2 * GIB, 0], GIB),
            vec![1]
        );
        assert!(check_after_sizing("dKV", &[GIB, 0], GIB).is_empty());
    }

    fn kept(peak: u64, fallbacks: u64) -> DeviceProbe {
        DeviceProbe {
            after_arena_peak_bytes: peak,
            driver_fallbacks: fallbacks,
            ..Default::default()
        }
    }

    /// With capture off, a device is held to its eager claim and the margin:
    /// within them it is fine, past them or on a driver fallback it is named.
    #[test]
    fn warmups_without_capture_are_held_to_the_eager_claim() {
        let claim = [2 * GIB, 2 * GIB, 2 * GIB];
        let over = eager_overruns(
            &[kept(3 * GIB, 0), kept(3 * GIB + 1, 0), kept(0, 2)],
            &claim,
            GIB,
        );
        assert_eq!(over.len(), 2, "{over:?}");
        assert!(over[0].starts_with("device 1 peaked"), "{over:?}");
        assert!(over[1].starts_with("device 2: 2 allocations"), "{over:?}");
    }

    /// Capture's free list can keep twice its live peak (a model with 256
    /// experts: 2.6 GiB live, 5.2 GiB kept on some devices). The claim is
    /// what it keeps, never less than the peak, and the peak where headroom is
    /// unknown.
    #[test]
    fn capture_claims_the_headroom_it_took_when_that_beats_its_live_peak() {
        let peak = 2_616 * (GIB / 1024);
        let held = 5_242 * (GIB / 1024);
        let before = 12 * GIB;
        let claim = |b, a| held_by_capture(kept(peak, 0), b, a).after_arena_peak_bytes;
        assert_eq!(claim(Some(before), Some(before - held)), held);
        assert_eq!(claim(Some(before), Some(before - GIB)), peak);
        assert_eq!(claim(Some(before), Some(before + GIB)), peak);
        assert_eq!(claim(None, Some(0)), peak);
        assert_eq!(claim(Some(before), None), peak);
    }

    /// The reserve and the margin are fallback claims on every device; the
    /// encoder's reserve is on device 0 only.
    #[test]
    fn a_fallback_ledger_claims_the_eager_peak_and_the_margin() {
        let margin = memory_ledger::margin_bytes();
        let l = fallback_ledger(2, 3 * GIB, 2 * GIB);
        assert_eq!(l.claimed_on(0), 3 * GIB + 2 * GIB + margin);
        assert_eq!(l.claimed_on(1), 3 * GIB + margin);
        let table = l.table();
        let claim = table
            .lines()
            .find(|l| l.contains("fallback eager peak"))
            .unwrap_or_else(|| panic!("no fallback claim in:\n{table}"));
        assert_eq!(claim.split_whitespace().last(), Some("fallback"), "{claim}");
        assert!(
            fallback_ledger(1, memory_ledger::DEFAULT_FALLBACK_EAGER_PEAK_BYTES, 0)
                .table()
                .contains("6.00 GiB")
        );
    }

    /// The cap is the smallest max single allocation across the devices that
    /// report one, and it clamps only a pool above it.
    #[test]
    fn the_arena_cap_is_the_smallest_reported_max_allocation() {
        let rt = engine_core::test_util::FakeBridge::new();
        assert_eq!(
            smallest_max_single_allocation_bytes(&rt, 2),
            None,
            "nothing is reported"
        );
        rt.set_max_single_allocation_bytes(&[10 * GIB, 4 * GIB]);
        assert_eq!(smallest_max_single_allocation_bytes(&rt, 2), Some(4 * GIB));
        assert_eq!(cap_pool_bytes(&rt, 2, 3 * GIB), 3 * GIB);
        assert_eq!(cap_pool_bytes(&rt, 2, 9 * GIB), 4 * GIB);
    }

    #[test]
    fn a_boot_that_ran_no_forward_or_cannot_measure_is_refused() {
        assert!(unmeasured_forward(false).is_some());
        assert!(unmeasured_forward(true).is_none());
        let rt = engine_core::test_util::FakeBridge::new();
        assert!(unmeasurable(&rt, 1).is_some(), "no statistics");
        rt.set_alloc_stats(engine_core::test_util::FakeAllocStats::new(&[GIB]));
        assert!(unmeasurable(&rt, 1).is_none());
    }

    #[test]
    fn vision_reserve_is_claimed_on_device_zero_only() {
        let m = Measurement::new(&[vec![kept(GIB, 0), kept(GIB, 0)]], None);
        let l = ledger(&m, 2, 3 * GIB);
        let margin = memory_ledger::margin_bytes();
        assert_eq!(l.claimed_on(0), GIB + margin + 3 * GIB);
        assert_eq!(l.claimed_on(1), GIB + margin);
    }

    /// A vision boot whose warmup measured the encoder claims its image
    /// step as the eager peak and no fixed encoder reserve.
    #[test]
    fn a_measured_vision_step_is_the_eager_claim() {
        let prefill = vec![DeviceProbe {
            after_arena_peak_bytes: 7 * GIB,
            ..DeviceProbe::default()
        }];
        let vision = vec![DeviceProbe {
            after_arena_peak_bytes: 11 * GIB,
            ..DeviceProbe::default()
        }];
        let m = Measurement::new(&[prefill, vision], None);
        let l = ledger(&m, 1, 0);
        assert_eq!(l.claimed_on(0), 11 * GIB + memory_ledger::margin_bytes());
        assert!(!l.table().contains("vision encoder activations"));
    }

    #[test]
    fn a_measured_ledger_claims_the_measurement_and_the_margin() {
        let m = Measurement {
            eager_peak_bytes: vec![7 * GIB],
            capture_share_bytes: vec![2 * GIB],
            ..Measurement::default()
        };
        let l = ledger(&m, 1, 0);
        assert_eq!(l.claimed_on(0), 9 * GIB + memory_ledger::margin_bytes());
    }

    /// Capture holds every claim but its own share, less the persistent
    /// inputs already allocated: the eager peak's transients and the margin,
    /// and on device 0 the encoder term.
    #[test]
    fn the_capture_floor_is_every_claim_but_captures_share() {
        let margin = usize::try_from(memory_ledger::margin_bytes()).unwrap();
        let gib = usize::try_from(GIB).unwrap();
        let m = Measurement {
            eager_peak_bytes: vec![7 * GIB, 5 * GIB],
            capture_share_bytes: vec![2 * GIB, 3 * GIB],
            resident_bytes: vec![GIB, 0],
            ..Measurement::default()
        };
        assert_eq!(
            capture_floor(&m, 2, GIB, 0),
            vec![7 * gib + margin, 5 * gib + margin]
        );
        assert_eq!(
            capture_floor(&m, 2, GIB, 6 * GIB),
            vec![13 * gib + margin, 5 * gib + margin]
        );
    }

    /// Capture's pool, measured before sizing, is allocated when the floor is
    /// held, so the floor is the same eager transients and margin as a boot
    /// that claimed the eager decode's share.
    #[test]
    fn a_capture_pool_measured_before_sizing_is_not_held_again() {
        let margin = usize::try_from(memory_ledger::margin_bytes()).unwrap();
        let gib = usize::try_from(GIB).unwrap();
        let m = Measurement {
            eager_peak_bytes: vec![7 * GIB, 5 * GIB],
            capture_share_bytes: Vec::new(),
            resident_bytes: vec![GIB, 0],
            capture_pool_bytes: vec![2 * GIB, 3 * GIB],
            ..Measurement::default()
        };
        assert_eq!(
            capture_floor(&m, 2, GIB, 0),
            vec![7 * gib + margin, 5 * gib + margin]
        );
    }

    /// With a fallback eager peak, the capture floor is that peak and the
    /// margin.
    #[test]
    fn an_unmeasured_boot_holds_its_fallback_eager_peak_in_the_capture_floor() {
        let margin = usize::try_from(memory_ledger::margin_bytes()).unwrap();
        assert_eq!(
            fallback_capture_floor(1, 3 * GIB),
            vec![3 * GIB as usize + margin]
        );
        // An empty measurement: the margin alone.
        assert_eq!(
            capture_floor(&Measurement::default(), 1, 0, 0),
            vec![margin]
        );
    }

    /// Serving drops the margin the floor kept, and only that.
    #[test]
    fn serving_captures_hold_the_floor_without_the_margin() {
        let gib = usize::try_from(GIB).unwrap();
        let m = Measurement {
            eager_peak_bytes: vec![7 * GIB, 5 * GIB],
            capture_share_bytes: vec![2 * GIB, 3 * GIB],
            resident_bytes: vec![GIB, 0],
            ..Measurement::default()
        };
        let floor = capture_floor(&m, 2, GIB, 0);
        assert_eq!(serving_capture_floor(&floor), vec![7 * gib, 5 * gib]);
    }

    /// Only a loaded encoder that neither a measurement nor
    /// `--vision-encoder-reserve-bytes` sized adds its term to the floor, and
    /// only when spec owns capture.
    #[test]
    fn an_unmeasured_encoder_holds_its_room_in_the_capture_floor() {
        let plain = Config {
            vision_mef_path: "/mefs/vision.mef".to_owned(),
            enable_graph_capture: true,
            ..Config::default()
        };
        let vision = Config {
            spec: engine_core::config::SpecDecodeConfig {
                enabled: true,
                ..Default::default()
            },
            ..plain.clone()
        };
        assert_eq!(unmeasured_encoder_capture_bytes(&plain, false), 0);
        assert_eq!(
            unmeasured_encoder_capture_bytes(&vision, false),
            UNMEASURED_ENCODER_CAPTURE_BYTES
        );
        assert_eq!(unmeasured_encoder_capture_bytes(&vision, true), 0);
        let sized = Config {
            vision_encoder_reserve_bytes: Some(1 << 30),
            ..vision
        };
        assert_eq!(unmeasured_encoder_capture_bytes(&sized, false), 0);
        assert_eq!(
            unmeasured_encoder_capture_bytes(&Config::default(), false),
            0
        );
    }
}
