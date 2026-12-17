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
//! What a device reports about its memory, which the KV pool is sized from.
//!
//! The pool is what the memory ledger leaves ([`crate::memory_ledger`]):
//! `total * utilization - resident - claimed`, where every claim is measured
//! by the boot that makes it. The utilization fraction applies to TOTAL
//! memory, not free: against free memory it over-budgets by
//! `resident * (1 - util)` and OOMs the pool.

use crate::pipeline_artifact::PrefillContextParallel;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceMemory {
    pub free_bytes: usize,
    pub total_bytes: usize,
}

impl DeviceMemory {
    /// Bytes held before the pool exists: weights, runtime, anything resident.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.total_bytes.saturating_sub(self.free_bytes)
    }
}

/// `at_arena`, each device's memory right after a reserved stand-in KV
/// arena, with the pages the stand-in backs (`backed_bytes` a device) free
/// again. Sizing in place backs the pool under those pages, so they are part
/// of the pool the ledger sizes, not resident beside it. A device is
/// credited only what its free reading fell by from `at_load`, taken before
/// the arena.
#[must_use]
pub fn without_backed_pages(
    at_load: &[DeviceMemory],
    at_arena: &[DeviceMemory],
    backed_bytes: u64,
) -> Vec<DeviceMemory> {
    let backed = usize::try_from(backed_bytes).unwrap_or(usize::MAX);
    (at_load.iter().zip(at_arena))
        .map(|(before, after)| DeviceMemory {
            free_bytes: after.free_bytes
                + backed.min(before.free_bytes.saturating_sub(after.free_bytes)),
            total_bytes: after.total_bytes,
        })
        .collect()
}

// TODO(HWB-1202): remove once the runtime's free-memory reading reflects its
// allocations.
/// The free figure `--device-resident-bytes` substitutes for the driver's:
/// `total` less `resident`, or the driver's own reading without one.
#[must_use]
pub fn overridden_free_bytes(
    total_bytes: usize,
    driver_free_bytes: usize,
    resident_bytes: Option<u64>,
) -> usize {
    resident_bytes.map_or(driver_free_bytes, |resident| {
        total_bytes.saturating_sub(usize::try_from(resident).unwrap_or(usize::MAX))
    })
}

/// The rows per request a step must average more than to take prefill
/// context parallelism (`PCP_MIN_ROWS_PER_REQUEST` in MAX's
/// `prefill_context_parallel.py`). A captured decode or verify graph replays
/// the row split it was captured with, every row on the DCP path, so every
/// captured shape must stay at or below it: width-one decode captures hold
/// one row per request, and `DCP_MAX_CAPTURED_VERIFY_ROW` (`config.rs`)
/// bounds the verify captures.
pub const PCP_MIN_ROWS_PER_REQUEST: usize = 8;

/// The fewest tokens a step takes prefill context parallelism with
/// (`PCP_MIN_STEP_TOKENS` in MAX's `prefill_context_parallel.py`).
pub const PCP_MIN_STEP_TOKENS: usize = 7168;

/// The page-aligned summed context past which MAX keeps a step off prefill
/// context parallelism (`PCP_MAX_BATCH_CONTEXT` in MAX's
/// `prefill_context_parallel.py`). PCP's whole-context scratch grows with a
/// step's summed context up to it, so the memory ledger measures a prefill
/// at it.
pub const PCP_MAX_BATCH_CONTEXT: usize = 262_144;

/// MAX's PCP predicate as the registry boot copies it; a pipeline artifact
/// records its own (`engine_config.prefill_context_parallel`).
pub const PCP: PrefillContextParallel = PrefillContextParallel {
    min_step_tokens: PCP_MIN_STEP_TOKENS,
    min_rows_per_request: PCP_MIN_ROWS_PER_REQUEST,
    max_batch_context: PCP_MAX_BATCH_CONTEXT,
};

#[cfg(test)]
mod tests {
    use super::{DeviceMemory, overridden_free_bytes, without_backed_pages};
    use crate::memory_ledger::Ledger;

    const GIB: u64 = 1 << 30;

    /// A reserved stand-in's backed pages are not resident beside the pool:
    /// sizing in place backs the pool over them, so the ledger sizes against
    /// memory that counts them free. A device whose free reading fell by
    /// less (`--device-resident-bytes` holds it still) is credited its fall.
    #[test]
    fn in_place_sizing_counts_the_stand_ins_pages_free() {
        let memory = |free: u64| DeviceMemory {
            free_bytes: usize::try_from(free).unwrap(),
            total_bytes: usize::try_from(180 * GIB).unwrap(),
        };
        let at_load = [memory(79 * GIB), memory(79 * GIB), memory(79 * GIB)];
        let at_arena = [memory(46 * GIB), memory(79 * GIB), memory(69 * GIB)];
        let credited = without_backed_pages(&at_load, &at_arena, 33 * GIB);
        assert_eq!(credited, at_load);
        // Seven leaves' pinned 4.72 GiB huge pages, as DeepSeek-V4-Flash-0731
        // plans them: a pool sized beside them holds no more huge pages than
        // the leaves pin.
        let huge_pages = |devices: &[DeviceMemory]| {
            Ledger::new(1)
                .budget(devices, 0.95)
                .expect("the offer has room")
                .pool_bytes
                / 5_064_622_080
        };
        assert_eq!(huge_pages(&at_arena[..1]), 7);
        assert_eq!(huge_pages(&credited[..1]), 14);
    }

    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// The override holds `resident` bytes: free reads `total - resident`,
    /// whatever the driver said; without it the driver's reading stands.
    #[test]
    fn overridden_free_holds_the_resident_figure() {
        assert_eq!(overridden_free_bytes(180, 150, Some(30)), 150);
        // The driver's zero-free reading is replaced, not trusted.
        assert_eq!(overridden_free_bytes(180, 0, Some(30)), 150);
        // A resident figure past the total saturates to no free memory.
        assert_eq!(overridden_free_bytes(180, 150, Some(400)), 0);
        assert_eq!(overridden_free_bytes(180, 150, None), 150);
    }
}
