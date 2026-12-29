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
//! The in-process host/disk tier's bring-up, shared by the complete engine
//! and each pipeline stage: its disk level, pinned staging and store.

use std::{
    path::Path,
    time::{Duration, Instant},
};

use engine_core::{HostRegionToken, HostStagingAlloc, HostTierConfig, RuntimeBridge};
use engine_host_tier::{HostDevice, HostTierStore, OffloadDir, ReplicaShape};
use engine_kv::FabricLayout;
use tracing::{info, warn};

/// A brought-up host tier. `region` and `offload_dir` back the store, so the
/// caller keeps both for the tier's life.
pub(crate) struct HostTierParts {
    pub(crate) store: HostTierStore,
    pub(crate) region: HostRegionToken,
    pub(crate) offload_dir: Option<OffloadDir>,
    disk_bytes: Option<usize>,
    /// Bytes of pinned staging the runtime allocated.
    pub(crate) staged: usize,
}

impl HostTierParts {
    /// The disk last level's directory and byte cap, `None` with the level off.
    pub(crate) fn disk(&self) -> Option<(&Path, usize)> {
        self.offload_dir
            .as_ref()
            .zip(self.disk_bytes)
            .map(|(dir, bytes)| (dir.path(), bytes))
    }
}

/// Brings `tier` up over `layout` and `devices`: the disk level under
/// `disk_dir` (a temp directory when `None`), the pinned staging `rt`
/// allocates, and one store over them that reports its transfer bytes.
///
/// # Errors
/// A budget the machine cannot hold, a disk directory the tier cannot take, a
/// runtime that cannot pin host memory, or a store that cannot come up.
pub(crate) fn bring_up(
    rt: &mut dyn RuntimeBridge,
    layout: &FabricLayout,
    tier: &HostTierConfig,
    devices: &[HostDevice],
    replica: ReplicaShape,
    disk_dir: Option<&Path>,
) -> Result<HostTierParts, String> {
    // The disk level is on unless its cap is 0; an unset cap is twice the
    // device page pool.
    let disk_bytes = match tier.disk_max_bytes {
        Some(0) => None,
        Some(bytes) => Some(bytes),
        None => Some(2 * engine_host_tier::device_pool_bytes(layout)),
    };
    let direct_io = tier.disk_direct_io;
    if direct_io && disk_bytes.is_none() {
        return Err("disk direct I/O is set with no disk level to apply it to".to_owned());
    }
    let offload_dir = disk_bytes
        .map(|_| OffloadDir::acquire(disk_dir))
        .transpose()?;
    let disk = offload_dir
        .as_ref()
        .zip(disk_bytes)
        .map(|(dir, bytes)| (dir.path(), bytes));
    let alloc = tier.staging_alloc;
    engine_host_tier::check_capacity(tier.host_bytes, disk, alloc == HostStagingAlloc::Driver)?;
    let geometry =
        engine_host_tier::staging_geometry(layout, devices, replica, tier.host_bytes, direct_io)?;
    // Not the runtime's pinned pool: its 256-byte-aligned suballocations
    // cannot take O_DIRECT.
    let mlock = tier.staging_mlock;
    if mlock && crate::compact_unevictable_allowed() == Some(true) {
        warn!(
            "--host-staging-mlock locks the staging pages, but with \
             vm.compact_unevictable_allowed=1 (the kernel default) compaction \
             still migrates them; set it to 0 on the node for the lock to \
             protect the region"
        );
    }
    let staged = geometry.bytes();
    info!(
        staged_bytes = staged,
        ?alloc,
        mlock,
        "allocating the host KV cache staging region"
    );
    let started = Instant::now();
    let chunk_bytes = match alloc {
        HostStagingAlloc::Registered => 0,
        HostStagingAlloc::Driver => engine_host_tier::DRIVER_STAGING_CHUNK_BYTES,
    };
    let (region, placed) = rt
        .alloc_host_region(
            staged,
            geometry.huge_block_bytes,
            chunk_bytes,
            0,
            alloc,
            mlock,
        )
        .map_err(|e| format!("the runtime cannot allocate pinned host memory: {e}"))?;
    let chunks = engine_host_tier::staging_chunks(geometry, &placed.bases, placed.chunk_bytes);
    let elapsed = started.elapsed().as_secs_f64();
    info!(
        staged_bytes = staged,
        chunks = placed.bases.len(),
        chunk_bytes = placed.chunk_bytes,
        elapsed_s = format!("{elapsed:.1}"),
        gib_per_s = format!("{:.2}", crate::gib(staged) / elapsed.max(1e-9)),
        "allocated the host KV cache staging region"
    );
    // Connector-only mode reads every hit from the last level, as MAX Serve
    // does, which is the disk when there is one. Without one the host is the
    // last level and keeps serving.
    let only_tier_hits = engine_kv::pool::EngineConfig::from_env().only_tier_hits;
    if only_tier_hits && disk.is_none() {
        info!("connector-only prefix hits with no disk level: the host tier serves them");
    }
    let store = HostTierStore::bring_up(
        layout,
        devices,
        replica,
        &chunks,
        disk,
        engine_host_tier::TierOptions {
            direct_io,
            encrypt: tier.disk_encryption,
            only_last_level: only_tier_hits && disk.is_some(),
            onload_lanes: tier
                .onload_lanes
                .unwrap_or(engine_host_tier::DEFAULT_ONLOAD_LANES),
            disk_workers: tier
                .disk_workers
                .unwrap_or(engine_host_tier::DEFAULT_DISK_WORKERS),
        },
    )
    .map_err(|e| {
        if direct_io && alloc == HostStagingAlloc::Driver {
            format!(
                "{e} (driver-allocated staging is GTT memory on AMD, which refuses \
                 O_DIRECT; use --host-staging-alloc=registered to keep direct I/O)"
            )
        } else {
            e
        }
    })?;
    store.report_transfer_bytes(Duration::from_secs(5), |(h2d, d2h, read, write)| {
        engine_telemetry::metrics::record_host_tier_transfer_bytes(h2d, d2h, read, write);
    });
    Ok(HostTierParts {
        store,
        region,
        offload_dir,
        disk_bytes,
        staged,
    })
}
