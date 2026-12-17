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
//! The registry boot's launch gate: whether an eager speculative launch may
//! go behind a step still on the device, or synchronizes the devices first.
//!
//! Registry boot only. The artifact executor has no gate: its boot leaves
//! each device's eager room free when serving starts (engine-executor
//! `boot::check_eager_room`), and an eager launch behind a step in flight
//! relies on that room alone. This module goes with the registry boot.
//!
//! An eager launch allocates its inputs and transients from the memory manager
//! as it is submitted. Without waiting on device work, it can use the root's
//! free memory and the blocks its own stream freed, which the manager remaps
//! together with the root's. It cannot use what graph capture's pools keep,
//! which only a replay reuses, or a block another stream freed behind work
//! still running. The manager's free figure
//! ([`RuntimeBridge::free_gpu_memory_bytes_on`], the allocatable bytes of the
//! driver's `M_DriverDeviceAllocatorMemoryInfo`) is the budget less the pages
//! under live allocations, so it counts both. No figure of what is allocatable
//! without waiting reaches Mach.
//!
//! The room the engine owns is the capture floor: the eager room the memory
//! ledger kept free on each device, which every capture, at boot or on first
//! use, claims ([`RuntimeBridge::capture_headroom`]). When the boot's capture
//! ends its pools keep at most what the free figure counts above the floor.
//! The gate reads that retention once, then, and subtracts it: a launch's
//! room is the floor less what was allocated since. A capture on first use
//! takes its pools from above the same floor. A device with no floor has no
//! room. The gate leaves another stream's frees to the memory ledger's margin.
//!
//! TODO(MAX-1055): the retention ([`LaunchGate::hold`]) is uncapped: where
//! capture stopped short of the eager room, it also counts the free memory
//! capture left above that room, so the gate syncs launches that would fit
//! there.
//!
//! What a launch needs is measured: the most the widest context steps
//! allocate above what is live when they start (a replica's budget over the
//! most rows from an empty cache, one row at the tail of the longest
//! sequence, and the most rows sharing that tail, on every replica), read
//! once at warmup from the allocator statistics the memory ledger reads, plus
//! the ledger's margin. An eager verify step behind a context step is held to
//! the same bound: it runs the spec graph over at most
//! `max_batch_size × (K + 1)` tokens, fewer than the widest context step's.
//!
//! A launch goes ahead without a sync when every device has that much. Any
//! other launch synchronizes the devices first, as every context step once
//! did. Until the gate is measured, every launch syncs.

use engine_core::{
    ReadyBatch, RuntimeBridge,
    memory_ledger::{self, AllocStats, DeviceProbe},
    phase,
    phase::Phase,
};
use tracing::{info, warn};

use crate::{kv_leaves::UnifiedKv, unified_warmup};

/// What an eager speculative launch needs free on each device, and what the
/// free figure counts that no eager launch can use.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LaunchGate {
    /// Per device: the widest eager launch's measured peak plus the ledger's
    /// margin. Empty until measured.
    need: Vec<usize>,
    /// Per device: what the free figure counts that graph capture's pools
    /// keep, at most: the free figure when capture ended less the eager room
    /// every capture held free. Empty when nothing was captured.
    held: Vec<usize>,
}

impl LaunchGate {
    /// Runs `work`, and returns its result with what it allocated on each of
    /// `devices` above the bytes live when it started: the allocator's peak
    /// from a reset at its start, as the memory ledger measures a warmup
    /// shape. `None` when a device reports no statistics, or reports no live
    /// bytes, as a disabled memory manager does.
    pub fn measure<R>(
        rt: &mut dyn RuntimeBridge,
        devices: usize,
        work: impl FnOnce(&mut dyn RuntimeBridge) -> R,
    ) -> (R, Option<Vec<usize>>) {
        let marks: Option<Vec<AllocStats>> = (0..devices)
            .map(|d| {
                rt.reset_alloc_peaks_on(d);
                rt.alloc_stats_on(d).filter(|s| s.live_bytes > 0)
            })
            .collect();
        let out = work(rt);
        let peaks = marks.and_then(|marks| {
            (marks.iter().enumerate())
                .map(|(d, at)| {
                    let end = rt.alloc_stats_on(d)?;
                    let peak = DeviceProbe::from_stats(at, &end).after_arena_peak_bytes;
                    Some(usize::try_from(peak).unwrap_or(usize::MAX))
                })
                .collect()
        });
        (out, peaks)
    }

    /// Measures what `step` allocates over each of the widest prefills of
    /// `width` tokens a replica ([`unified_warmup::widest_shapes`]), on null
    /// pages ([`unified_warmup::null_prefill`]), and returns the largest peak
    /// on each device: the widest launch's. Synchronizes the devices after.
    /// `None` when a step did not run or a device reports no statistics.
    pub fn measure_widest(
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
        devices: usize,
        width: usize,
        max_seq_len: usize,
        mut step: impl FnMut(&mut dyn RuntimeBridge, &mut ReadyBatch) -> bool,
    ) -> Option<Vec<usize>> {
        let replicas = kv.replicas().max(1);
        let max_rows = unified_warmup::max_rows_per_replica(kv);
        let mut peaks = Some(vec![0; devices]);
        for shape in unified_warmup::widest_shapes(width, max_seq_len, max_rows) {
            let (ran, measured) = Self::measure(rt, devices, |rt| {
                unified_warmup::null_prefill(rt, kv, shape, replicas, &mut step)
            });
            peaks = peaks
                .zip(measured.filter(|_| ran))
                .map(|(peaks, measured)| {
                    peaks.iter().zip(measured).map(|(&a, b)| a.max(b)).collect()
                });
        }
        rt.synchronize_devices();
        peaks
    }

    /// Records what graph capture's pools keep on each of `devices`, once
    /// capture has ended: the free figure less `room`, the eager room every
    /// capture held free there ([`RuntimeBridge::capture_headroom`]).
    pub fn hold(&mut self, rt: &dyn RuntimeBridge, devices: usize, room: &[usize]) {
        self.held = (0..devices)
            .map(|d| {
                let room = room.get(d).copied().unwrap_or(0);
                rt.free_gpu_memory_bytes_on(d).saturating_sub(room)
            })
            .collect();
        info!(held = ?self.held, "launch gate: what graph capture's pools keep");
    }

    /// Records the widest eager launch's peak on each device, plus the memory
    /// ledger's margin. Without peaks, every launch syncs.
    pub fn need(&mut self, peaks: Option<Vec<usize>>) {
        let Some(peaks) = peaks else {
            warn!(
                "launch gate: the widest eager launch was not measured, so every eager spec \
                 launch behind a step in flight synchronizes the devices first"
            );
            return;
        };
        let margin = usize::try_from(memory_ledger::margin_bytes()).unwrap_or(usize::MAX);
        self.need = peaks.iter().map(|p| p.saturating_add(margin)).collect();
        info!(need = ?self.need, held = ?self.held, "launch gate: widest eager launch's need");
    }

    /// Synchronizes the devices before an eager launch, unless every device
    /// has room for the widest one: free memory, less what graph capture's
    /// pools keep, of at least its need. Returns whether it synchronized.
    pub fn admit(&self, rt: &mut dyn RuntimeBridge) -> bool {
        let room = !self.need.is_empty()
            && self.need.iter().enumerate().all(|(d, &need)| {
                let held = self.held.get(d).copied().unwrap_or(0);
                rt.free_gpu_memory_bytes_on(d).saturating_sub(held) >= need
            });
        if !room {
            phase!(Phase::ExecGpuWait);
            phase!(Phase::ExecDeviceSync);
            rt.synchronize_devices();
        }
        !room
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use engine_core::test_util::{FakeAllocStats, FakeBridge};

    use super::*;

    const GIB: usize = 1 << 30;

    /// A gate whose widest launch allocates `peak` on device 0 and half of it
    /// on device 1, after graph capture ended with `free` on each device
    /// while holding `room` free there.
    fn measured(rt: &mut FakeBridge, peak: usize, free_at_end: usize, room: usize) -> LaunchGate {
        let stats = FakeAllocStats::new(&[8 << 30, 8 << 30]);
        rt.set_alloc_stats(Arc::clone(&stats));
        let mut gate = LaunchGate::default();
        free(rt, [free_at_end; 2]);
        gate.hold(rt, 2, &[room, room]);
        let ((), peaks) = LaunchGate::measure(rt, 2, |_| {
            stats.transient(0, peak as u64);
            stats.transient(1, peak as u64 / 2);
        });
        gate.need(peaks);
        gate
    }

    fn free(rt: &FakeBridge, free: [usize; 2]) {
        rt.set_device_memory(free.iter().map(|&f| (80 * GIB, f)).collect());
    }

    #[test]
    fn an_unmeasured_gate_syncs_every_launch() {
        let mut rt = FakeBridge::new();
        free(&rt, [80 * GIB; 2]);
        let gate = LaunchGate::default();
        assert!(gate.admit(&mut rt));
        assert!(gate.admit(&mut rt));
        assert_eq!(rt.synchronize_devices_calls(), 2);
    }

    #[test]
    fn a_runtime_without_statistics_measures_nothing() {
        let mut rt = FakeBridge::new();
        let (ran, peaks) = LaunchGate::measure(&mut rt, 2, |_| true);
        assert!(ran);
        assert_eq!(peaks, None);
        rt.set_alloc_stats(FakeAllocStats::new(&[0, 0]));
        assert_eq!(
            LaunchGate::measure(&mut rt, 2, |_| ()).1,
            None,
            "a disabled manager"
        );
    }

    /// The need is the measured peak plus the ledger's margin. The room is
    /// the eager room capture held free, less what was allocated since.
    #[test]
    fn a_launch_syncs_only_when_a_device_is_short_of_its_need() {
        let mut rt = FakeBridge::new();
        let margin = usize::try_from(memory_ledger::margin_bytes()).unwrap();
        let room = 6 * GIB + margin;
        let gate = measured(&mut rt, 4 * GIB, 40 * GIB, room);
        let kept = 40 * GIB - room;

        free(&rt, [kept + 4 * GIB + margin, kept + 2 * GIB + margin]);
        assert!(!gate.admit(&mut rt), "every device has room");
        free(&rt, [40 * GIB; 2]);
        assert!(!gate.admit(&mut rt), "nothing allocated since capture");
        assert_eq!(rt.synchronize_devices_calls(), 0);

        free(&rt, [kept + 4 * GIB + margin - 1, 40 * GIB]);
        assert!(gate.admit(&mut rt), "device 0 is a byte short");
        free(&rt, [40 * GIB, kept + 2 * GIB]);
        assert!(gate.admit(&mut rt), "device 1 has no margin left");
        assert_eq!(rt.synchronize_devices_calls(), 2);
    }

    /// Captures that each carve blocks of their own keep far more than one
    /// capture's peak, and the free figure counts all of it. The gate counts
    /// only the eager room capture held free.
    #[test]
    fn free_memory_capture_keeps_is_no_room() {
        let mut rt = FakeBridge::new();
        let margin = usize::try_from(memory_ledger::margin_bytes()).unwrap();
        let gate = measured(&mut rt, 3 * GIB, 39 * GIB, 3 * GIB + margin);

        free(&rt, [37 * GIB, 39 * GIB]);
        assert!(
            gate.admit(&mut rt),
            "37 GiB free, but 2 GiB of the eager room is in use"
        );
        assert_eq!(rt.synchronize_devices_calls(), 1);
    }

    /// A capture that held no eager room free leaves the gate no room on
    /// that device, whatever the free figure says.
    #[test]
    fn a_device_without_held_room_syncs_every_launch() {
        let mut rt = FakeBridge::new();
        let stats = FakeAllocStats::new(&[8 << 30, 8 << 30]);
        rt.set_alloc_stats(Arc::clone(&stats));
        free(&rt, [40 * GIB; 2]);
        let mut gate = LaunchGate::default();
        gate.hold(&rt, 2, &[]);
        let ((), peaks) = LaunchGate::measure(&mut rt, 2, |_| stats.transient(0, GIB as u64));
        gate.need(peaks);
        assert!(gate.admit(&mut rt));
        assert_eq!(rt.synchronize_devices_calls(), 1);
    }

    /// Without graph capture nothing is kept, so the free figure is the room.
    #[test]
    fn without_capture_the_free_figure_is_the_room() {
        let mut rt = FakeBridge::new();
        let margin = usize::try_from(memory_ledger::margin_bytes()).unwrap();
        let stats = FakeAllocStats::new(&[8 << 30, 8 << 30]);
        rt.set_alloc_stats(Arc::clone(&stats));
        let mut gate = LaunchGate::default();
        let ((), peaks) = LaunchGate::measure(&mut rt, 2, |_| stats.transient(0, GIB as u64));
        gate.need(peaks);
        free(&rt, [GIB + margin, margin]);
        assert!(!gate.admit(&mut rt));
        assert_eq!(rt.synchronize_devices_calls(), 0);
    }
}
