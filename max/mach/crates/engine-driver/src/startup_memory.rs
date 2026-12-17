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
//! Per-device startup observations, independent of transient-profile reuse.
//! Internal allocator occupancy is distinct from externally committed physical
//! memory. These phase samples are not a continuous peak or a reserve proposal.

use engine_core::{Config, RuntimeBridge};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Memory {
    total: usize,
    free: usize,
}

impl Memory {
    fn used(self) -> Option<usize> {
        (self.total > 0 && self.free <= self.total).then(|| self.total - self.free)
    }

    fn beyond_resident_and_kv(self, resident: Self, kv_bytes: Option<usize>) -> Option<usize> {
        // A changed allocator budget invalidates the subtraction, and unknown
        // KV accounting must not silently appear as a zero-byte allocation.
        if self.total != resident.total {
            return None;
        }
        self.used()?
            .checked_sub(resident.used()?)?
            .checked_sub(kv_bytes?)
    }
}

pub(crate) fn snapshot(rt: &dyn RuntimeBridge, count: usize) -> Vec<Memory> {
    (0..count)
        .map(|index| Memory {
            total: rt.total_gpu_memory_bytes_on(index),
            free: rt.free_gpu_memory_bytes_on(index),
        })
        .collect()
}

/// Renders the executor's overlap capability for the phase line. The
/// executor does not exist before `executor_allocated`, and its capability
/// (helper MEFs loaded, adapter overlap support) is only resolved once it is
/// allocated — a pre-executor phase must publish "unresolved", never a
/// hard-coded `false` that reads as "overlap was refused".
pub(crate) fn overlap_capability_field(capable: Option<bool>) -> &'static str {
    match capable {
        Some(true) => "true",
        Some(false) => "false",
        None => "unresolved",
    }
}

pub(crate) fn log(
    phase: &str,
    config: &Config,
    memory: &[Memory],
    resident: &[Memory],
    kv_bytes: Option<usize>,
    captured_graphs: usize,
    overlap_capable: Option<bool>,
) {
    let ordinals = config.effective_device_ordinals();
    for (index, (&sample, &baseline)) in memory.iter().zip(resident).enumerate() {
        tracing::info!(
            target: "max.engine.memory",
            phase,
            device_index = index,
            device_ordinal = ordinals.get(index).copied(),
            allocator_total_bytes = sample.total,
            allocator_free_bytes = sample.free,
            allocator_used_bytes = ?sample.used(),
            resident_allocator_used_bytes = ?baseline.used(),
            kv_bytes_per_device = ?kv_bytes,
            bytes_beyond_resident_and_kv = ?sample.beyond_resident_and_kv(baseline, kv_bytes),
            operational_batch_size = config.max_batch_size,
            max_seq_len = config.max_seq_len,
            ring_prefill_width = config.ring_prefill_width,
            capture_requested = config.enable_graph_capture,
            captured_graphs,
            overlap_requested = config.overlap_enabled,
            overlap_capable = overlap_capability_field(overlap_capable),
            "per-device startup allocator observation (phase sample, not physical backing or peak)",
        );
    }
}

#[cfg(test)]
mod tests {
    use engine_core::test_util::FakeBridge;

    use super::snapshot;

    #[test]
    fn pre_executor_overlap_capability_is_unresolved_not_false() {
        use super::overlap_capability_field;
        // A phase line logged before the executor exists must not claim the
        // engine is overlap-incapable: capability resolves only after the
        // executor allocates and loads its helper MEFs.
        assert_eq!(overlap_capability_field(None), "unresolved");
        assert_eq!(overlap_capability_field(Some(true)), "true");
        assert_eq!(overlap_capability_field(Some(false)), "false");
    }

    #[test]
    fn asymmetric_devices_keep_their_own_resident_and_kv_accounting() {
        let rt = FakeBridge::new();
        rt.set_device_memory(vec![(1000, 600), (1000, 700)]);
        let resident = snapshot(&rt, 2);
        rt.set_device_memory(vec![(1000, 450), (1000, 420)]);
        let allocated = snapshot(&rt, 2);
        // The secondary needs more workspace even though it began less full.
        // Reusing device0's query or resident baseline under-reports its need.
        assert_eq!(
            allocated[0].beyond_resident_and_kv(resident[0], Some(100)),
            Some(50)
        );
        assert_eq!(
            allocated[1].beyond_resident_and_kv(resident[1], Some(100)),
            Some(180)
        );
        rt.set_device_memory(vec![(1000, 400), (1000, 390)]);
        let warm = snapshot(&rt, 2);
        assert_eq!(
            warm[0].beyond_resident_and_kv(resident[0], Some(100)),
            Some(100)
        );
        assert_eq!(
            warm[1].beyond_resident_and_kv(resident[1], Some(100)),
            Some(210)
        );
        assert_eq!(warm[1].beyond_resident_and_kv(resident[1], None), None);
        assert_eq!(
            warm[1].beyond_resident_and_kv(resident[1], Some(1000)),
            None
        );
    }

    #[test]
    fn unknown_or_changed_allocator_budgets_do_not_produce_a_footprint() {
        let rt = FakeBridge::new();
        let unknown = snapshot(&rt, 2);
        rt.set_device_memory(vec![(1000, 400), (2000, 1900)]);
        let known = snapshot(&rt, 2);
        assert_eq!(known[0].beyond_resident_and_kv(unknown[0], Some(100)), None);
        assert_eq!(known[1].beyond_resident_and_kv(known[0], Some(100)), None);
        rt.set_device_memory(vec![(1000, 1001)]);
        assert_eq!(snapshot(&rt, 1)[0].used(), None);
    }
}
