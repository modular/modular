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
//! Construction: the tiered connector's inputs, derived from the cache's
//! [`FabricLayout`] and the plain pointers the driver resolves for it.
//!
//! | Input | Source |
//! |---|---|
//! | Arena base per device | `rt.tensor_data(cache.arena_tensor(d))` |
//! | MAX compute stream per device | `RuntimeBridge::compute_stream_handle(d)` |
//! | Pinned host staging, sized by [`staging_geometry`] | `RuntimeBridge::alloc_host_region` (the caller keeps it alive as long as the tier) |
//!
//! Geometry: mach sizes a leaf per *device* (`page_bytes` is one device's
//! slice of a little page), so the connector's block for a leaf sharded over
//! TP is every device's slice together, while a leaf replicated across TP
//! holds one copy. The host huge block is therefore the device huge page
//! (`page_bytes * ratio`, the same for every leaf) scaled by TP.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use engine_core::LeafDeclKind;
use engine_kv::{FabricLayout, FabricLeaf};
use kv_tier_connector::{
    connector::{LeafRecency, TieredConnector},
    copy_engine::{CopyEngine, LeafMem, Unit},
    disk_tier::{DIRECT_IO_ALIGN, DiskTier, check_direct_io_leaf_sizes, probe_direct_io_at},
    host_region::HostRegion,
};

use crate::store::HostTierStore;

/// Chunk size of driver-allocated staging, one driver call per chunk.
pub const DRIVER_STAGING_CHUNK_BYTES: usize = 4 << 30;
/// Disk-tier worker threads, the pyo3 connector's default.
pub const DEFAULT_DISK_WORKERS: usize = 32;
/// Concurrent H2D copies per device; 1 runs them in FIFO order.
pub const DEFAULT_ONLOAD_LANES: usize = 1;

/// How [`HostTierStore::bring_up`] runs the connector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierOptions {
    /// Open the disk level with `O_DIRECT`.
    pub direct_io: bool,
    /// Encrypt every block the disk level writes (AES-256-GCM, in-memory key).
    pub encrypt: bool,
    /// Keep no host prefix cache, so every hit is read from the last level.
    pub only_last_level: bool,
    /// Concurrent host-to-device onload copies, each on its own aux stream.
    pub onload_lanes: usize,
    /// Disk-level I/O worker threads.
    pub disk_workers: usize,
}

impl Default for TierOptions {
    fn default() -> Self {
        Self {
            direct_io: false,
            encrypt: false,
            only_last_level: false,
            onload_lanes: DEFAULT_ONLOAD_LANES,
            disk_workers: DEFAULT_DISK_WORKERS,
        }
    }
}

/// One device of a replica, in the replica's device order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostDevice {
    pub ordinal: u64,
    pub arena_base: usize,
    /// The connector orders its copies after this stream's forward pass; 0
    /// (unknown) is refused.
    pub compute_stream: u64,
}

/// The tier's recency policy for a leaf, `None` for scratch and embedding:
/// neither is ever hashed, so neither has a chain key to offload under.
/// Recurrent leaves are served, as dKV serves them only under
/// `--dkv-recurrent-state`: the pool's rungs are ordinary cached pages. A
/// request-private or replayed window (a paged leaf the fabric marks not
/// cacheable) is not served either: a prefix hit without the window rebuilds
/// it by replay, so the pool never saves or asks for its pages, and host rows
/// for it would only shrink the tier.
fn recency(leaf: &FabricLeaf, page_size: u32) -> Option<LeafRecency> {
    match leaf.kind {
        LeafDeclKind::Full | LeafDeclKind::Window { .. } if !leaf.cacheable => None,
        LeafDeclKind::Full => Some(LeafRecency::FullSequence),
        LeafDeclKind::Window { .. } => Some(LeafRecency::SlidingWindow {
            blocks: (leaf.window_tokens as usize).div_ceil(page_size.max(1) as usize),
        }),
        LeafDeclKind::Recurrent => Some(LeafRecency::Recurrent),
        LeafDeclKind::Scratch | LeafDeclKind::Embedding => None,
    }
}

/// Per pool leaf: whether the tier serves it.
#[must_use]
pub fn served_mask(layout: &FabricLayout) -> Vec<bool> {
    layout
        .leaves
        .iter()
        .map(|l| recency(l, layout.page_size).is_some())
        .collect()
}

/// Per pool leaf: the order the tier refreshes its blocks in, `None` where
/// it does not serve the leaf.
#[must_use]
pub fn leaf_recency(layout: &FabricLayout) -> Vec<Option<LeafRecency>> {
    layout
        .leaves
        .iter()
        .map(|l| recency(l, layout.page_size))
        .collect()
}

fn usize_of(v: u64) -> usize {
    usize::try_from(v).expect("a byte count fits in usize")
}

/// The replica's devices and how its leaves split across them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplicaShape {
    /// Devices per replica, the attention TP degree.
    pub devices: usize,
    /// Ranks of a decode context parallel group, 1 without DCP. Under DCP
    /// every KV leaf splits its positions within a group, and with a group
    /// smaller than TP the replica's `devices / dcp_size` groups each hold a
    /// copy of the leaf: the tier stores one copy, a DCP rank's slice per
    /// rank, and an onload fans each slice out to the other groups.
    pub dcp_size: usize,
}

impl ReplicaShape {
    /// A replica of `devices` without decode context parallelism.
    #[must_use]
    pub fn tp(devices: usize) -> Self {
        Self {
            devices,
            dcp_size: 1,
        }
    }

    fn check(self) -> Result<(), String> {
        if self.devices == 0 || self.dcp_size == 0 || !self.devices.is_multiple_of(self.dcp_size) {
            return Err(format!(
                "a decode context parallel group of {} must divide a replica's {} devices",
                self.dcp_size, self.devices
            ));
        }
        Ok(())
    }
}

/// Devices holding a distinct slice of a leaf's block: one for a leaf
/// replicated across TP, a DCP group's ranks under decode context
/// parallelism, else every device of the replica.
fn shards(leaf: &FabricLeaf, replica: ReplicaShape) -> usize {
    if leaf.replicated_across_tp {
        1
    } else if replica.dcp_size > 1 {
        replica.dcp_size
    } else {
        replica.devices
    }
}

/// A served leaf's host row: its block's bytes across the replica's shards,
/// padded under direct I/O to a whole number of [`DIRECT_IO_ALIGN`] so the
/// disk level reads and writes the row in place. The device block keeps its
/// size; the copies move only its bytes.
fn host_row_bytes(leaf: &FabricLeaf, replica: ReplicaShape, direct_io: bool) -> usize {
    let bytes = usize_of(leaf.page_bytes) * shards(leaf, replica);
    if direct_io {
        bytes.next_multiple_of(DIRECT_IO_ALIGN)
    } else {
        bytes
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The host huge block: the device's huge block across the replica's
/// devices, unless direct I/O pads a row, in which case the smallest block
/// every padded row tiles, as MAX's `compute_jenga_ratios` sizes it.
fn host_huge_block_bytes(layout: &FabricLayout, replica: ReplicaShape, direct_io: bool) -> usize {
    let served = || {
        layout
            .leaves
            .iter()
            .filter(|l| recency(l, layout.page_size).is_some())
    };
    if direct_io
        && served().any(|l| host_row_bytes(l, replica, true) != host_row_bytes(l, replica, false))
    {
        return served()
            .map(|l| host_row_bytes(l, replica, true))
            .fold(1, |huge, row| huge / gcd(huge, row) * row);
    }
    served().next().map_or(0, |l| {
        usize_of(l.page_bytes) * l.ratio as usize * replica.devices
    })
}

fn check_streams(devices: &[HostDevice]) -> Result<(), String> {
    match devices.iter().find(|d| d.compute_stream == 0) {
        Some(d) => Err(format!(
            "device {} has no MAX compute stream handle; the tier's copies must be \
             ordered after the forward pass",
            d.ordinal
        )),
        None => Ok(()),
    }
}

/// One device's page pool in bytes: its huge pages. 0 for a layout that
/// serves no leaf.
#[must_use]
pub fn device_pool_bytes(layout: &FabricLayout) -> usize {
    layout
        .leaves
        .iter()
        .find(|l| recency(l, layout.page_size).is_some())
        .map_or(0, |l| {
            let ratio = u64::from(l.ratio.max(1));
            let huge_pages = l.blocks / ratio;
            usize_of(huge_pages * l.page_bytes * ratio)
        })
}

/// Refuses a tier the machine cannot hold, before any of it is allocated: a
/// host budget above what may still be pinned, or a disk cap above the free
/// space at the disk level's directory. The connector aborts the process on
/// a failed disk write, so a disk that fills would take serving down mid-run
/// rather than at boot. A bound that cannot be read is not checked.
///
/// `driver_staging` on AMD draws from the node's GTT pool rather than this
/// process's cgroup, so it is checked against free GTT.
///
/// # Errors
/// Either budget is larger than what is available.
pub fn check_capacity(
    host_bytes: usize,
    disk: Option<(&Path, usize)>,
    driver_staging: bool,
) -> Result<(), String> {
    match driver_staging.then(read_gtt_usage).flatten() {
        Some((total, used)) => {
            let headroom = total.saturating_sub(used);
            if host_bytes > headroom {
                return Err(format!(
                    "the host tier requests {host_bytes} bytes of GPU driver pinned (GTT) \
                     memory (--host-staging-alloc=driver), but only {headroom} of the node's \
                     {total}-byte GTT pool is free. GTT is a node-wide limit shared by every \
                     process on the node, so another process may be the one consuming it. \
                     Reduce --host-offload-max-gb, or check what else on the node holds GTT \
                     (/sys/class/drm/card*/device/mem_info_gtt_used)"
                ));
            }
        }
        None => {
            if let Some(available) = available_host_memory()
                && host_bytes > available
            {
                return Err(format!(
                    "the host tier needs {host_bytes} bytes of pinned host memory but only \
                     {available} are available to this process (free host memory, bounded by \
                     its cgroup memory limit where one is set). Reduce --host-offload-max-gb, \
                     raise the container's memory limit, or provision more host memory"
                ));
            }
        }
    }
    if let Some((dir, max_bytes)) = disk
        && let Some(free) = free_disk_bytes(dir)
        && max_bytes > free
    {
        return Err(format!(
            "the disk level may use {max_bytes} bytes but only {free} are free at {}",
            dir.display()
        ));
    }
    Ok(())
}

/// The node's GTT pool as `(total, used)` bytes from amdgpu's sysfs; `None`
/// off AMD.
fn read_gtt_usage() -> Option<(usize, usize)> {
    let mut cards: Vec<_> = std::fs::read_dir("/sys/class/drm")
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("card") && !n.contains('-'))
        })
        .collect();
    cards.sort();
    let number = |path: PathBuf| {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
    };
    cards.into_iter().find_map(|card| {
        let device = card.join("device");
        Some((
            number(device.join("mem_info_gtt_total"))?,
            number(device.join("mem_info_gtt_used"))?,
        ))
    })
}

/// The host memory this process may still allocate: the smaller of the
/// machine's available memory and its cgroup v2 headroom, as MAX Serve
/// bounds it. `None` when neither can be read.
fn available_host_memory() -> Option<usize> {
    let read = |path: &str| std::fs::read_to_string(path).ok();
    let machine = read("/proc/meminfo").and_then(|info| {
        let kib = info.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
        kib.trim()
            .trim_end_matches("kB")
            .trim()
            .parse::<usize>()
            .ok()
    });
    let number = |path: &str| read(path).and_then(|s| s.trim().parse::<usize>().ok());
    let cgroup = number("/sys/fs/cgroup/memory.max")
        .zip(number("/sys/fs/cgroup/memory.current"))
        .map(|(max, current)| max.saturating_sub(current));
    [machine.map(|kib| kib.saturating_mul(1024)), cgroup]
        .into_iter()
        .flatten()
        .min()
}

/// Free bytes an unprivileged writer may use on the filesystem that holds
/// `dir`, or its nearest existing ancestor (the disk tier creates the
/// directory itself).
fn free_disk_bytes(dir: &Path) -> Option<usize> {
    let existing = dir.ancestors().find(|p| p.exists())?;
    let stat = nix::sys::statvfs::statvfs(existing).ok()?;
    #[allow(
        clippy::unnecessary_cast,
        clippy::cast_lossless,
        reason = "statvfs field widths differ between platforms"
    )]
    let free = (stat.blocks_available() as u64).saturating_mul(stat.fragment_size() as u64);
    usize::try_from(free).ok()
}

/// The host staging a byte budget buys: whole host huge blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingGeometry {
    /// One host huge block, the staging region's row.
    pub huge_block_bytes: usize,
    pub num_huge_blocks: usize,
}

impl StagingGeometry {
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.huge_block_bytes * self.num_huge_blocks
    }
}

/// The staging `host_bytes` buys over `layout`, with rows padded for
/// `direct_io` as [`connector_inputs`] pads them. Refuses before anything is
/// allocated what [`connector_inputs`] would refuse after.
///
/// # Errors
/// A device without a compute stream, a layout that serves no leaf, or a
/// budget below one huge block.
pub fn staging_geometry(
    layout: &FabricLayout,
    devices: &[HostDevice],
    replica: ReplicaShape,
    host_bytes: usize,
    direct_io: bool,
) -> Result<StagingGeometry, String> {
    check_streams(devices)?;
    replica.check()?;
    let huge = host_huge_block_bytes(layout, replica, direct_io);
    if huge == 0 {
        return Err("the tier serves no leaf".to_owned());
    }
    let blocks = host_bytes / huge;
    if blocks == 0 {
        let padded = if direct_io {
            " (with every host row padded to a multiple of 4096 bytes for direct I/O)"
        } else {
            ""
        };
        return Err(format!(
            "the host tier needs at least one {huge}-byte huge block{padded}; the budget is {host_bytes}"
        ));
    }
    Ok(StagingGeometry {
        huge_block_bytes: huge,
        num_huge_blocks: blocks,
    })
}

/// The chunks the connector sees, as `(base address, bytes)`: one per chunk
/// of `chunk_bytes`, the last holding the rest.
///
/// A registered region is one mapping, but the driver pins it a chunk at a
/// time and refuses a copy whose host side spans two pins. The connector
/// keeps each coalesced copy inside one chunk, so it must see every chunk.
#[must_use]
pub fn staging_chunks(
    geometry: StagingGeometry,
    bases: &[usize],
    chunk_bytes: usize,
) -> Vec<(usize, usize)> {
    let total = geometry.bytes();
    bases
        .iter()
        .enumerate()
        .map(|(i, &b)| (b, chunk_bytes.min(total - i * chunk_bytes)))
        .collect()
}

/// What the connector's constructors take.
pub struct ConnectorInputs {
    pub bytes_per_leaf: Vec<usize>,
    pub cache_ratios: Vec<usize>,
    pub recency: Vec<LeafRecency>,
    /// Per replica, per served leaf: the device units the copy engine DMAs
    /// against.
    pub replicas: Vec<Vec<LeafMem>>,
    pub device_ids: Vec<u64>,
    pub device_to_stream: HashMap<u64, u64>,
    pub host: HostRegion,
    pub num_huge_blocks: usize,
}

/// The connector's inputs for `layout` over `devices` (replica-major,
/// `replica.devices` to a replica) and the pinned `chunks` from
/// [`staging_chunks`], as `(base address, bytes)` in order. Under
/// `direct_io` each leaf's host row is padded to a multiple of
/// [`DIRECT_IO_ALIGN`] (see [`host_row_bytes`]).
///
/// # Errors
/// A device without a compute stream, or a host region the connector refuses.
pub fn connector_inputs(
    layout: &FabricLayout,
    devices: &[HostDevice],
    replica: ReplicaShape,
    chunks: &[(usize, usize)],
    direct_io: bool,
) -> Result<ConnectorInputs, String> {
    check_streams(devices)?;
    replica.check()?;
    let tp = replica.devices;
    let served: Vec<(&FabricLeaf, LeafRecency)> = layout
        .leaves
        .iter()
        .filter_map(|l| recency(l, layout.page_size).map(|r| (l, r)))
        .collect();
    let huge = host_huge_block_bytes(layout, replica, direct_io);
    let bytes_per_leaf: Vec<usize> = served
        .iter()
        .map(|(l, _)| host_row_bytes(l, replica, direct_io))
        .collect();
    let cache_ratios = bytes_per_leaf.iter().map(|b| huge / b).collect::<Vec<_>>();
    let num_huge_blocks = chunks.iter().map(|(_, bytes)| bytes).sum::<usize>() / huge.max(1);
    let rows_per_chunk = chunks.first().map_or(0, |(_, bytes)| bytes / huge.max(1));
    let host = HostRegion::new(
        chunks.iter().map(|(base, _)| *base).collect(),
        rows_per_chunk,
        num_huge_blocks,
        &bytes_per_leaf,
        &cache_ratios,
    )
    .map_err(|e| e.to_string())?;
    let replicas = devices
        .chunks(tp)
        .map(|replica_devices| {
            served
                .iter()
                .map(|(l, _)| LeafMem {
                    units: replica_devices
                        .iter()
                        .map(|d| Unit {
                            device_id: d.ordinal,
                            ptr: d.arena_base + usize_of(l.offset),
                            bytes: usize_of(l.page_bytes),
                            len: usize_of(l.len),
                        })
                        .collect(),
                    shards: shards(l, replica),
                })
                .collect()
        })
        .collect();
    Ok(ConnectorInputs {
        bytes_per_leaf,
        cache_ratios,
        recency: served.iter().map(|(_, r)| *r).collect(),
        replicas,
        device_ids: devices.iter().map(|d| d.ordinal).collect(),
        device_to_stream: devices
            .iter()
            .map(|d| (d.ordinal, d.compute_stream))
            .collect(),
        host,
        num_huge_blocks,
    })
}

/// Proves `O_DIRECT` works through the real pinned staging before the disk
/// level opens, as the pyo3 connector does.
fn probe_direct_io(inputs: &ConnectorInputs, dir: &Path) -> Result<(), String> {
    check_direct_io_leaf_sizes(&inputs.bytes_per_leaf).map_err(|e| e.to_string())?;
    inputs.host.check_direct_io().map_err(|e| e.to_string())?;
    let last = *inputs
        .host
        .chunk_bases()
        .last()
        .ok_or("direct I/O has no host staging to probe: the region has no chunks")?;
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("create the disk level's directory {}: {e}", dir.display()))?;
    // SAFETY: after the checks above, `last` is the aligned base of a chunk
    // at least `DIRECT_IO_ALIGN` bytes long, pinned by the caller for the
    // tier's life. No offload has started, so nothing else touches the span.
    unsafe { probe_direct_io_at(last, dir) }
        .map_err(|e| format!("direct I/O probe under {}: {e}", dir.display()))
}

impl HostTierStore {
    /// Bring the tier up over `layout`: its disk last level (`disk` is the
    /// directory and byte cap), copy engine and connector. With
    /// `options.only_last_level` and a disk level, the connector keeps no host
    /// prefix cache, so every hit is read from disk, as MAX Serve does under
    /// the same connector-only mode.
    ///
    /// # Errors
    /// Bad options or inputs, a disk directory or staging the disk level
    /// cannot take, or no GPU driver runtime to bind the copy engine to.
    pub fn bring_up(
        layout: &FabricLayout,
        devices: &[HostDevice],
        replica: ReplicaShape,
        chunks: &[(usize, usize)],
        disk: Option<(&Path, usize)>,
        options: TierOptions,
    ) -> Result<Self, String> {
        let TierOptions {
            direct_io,
            encrypt,
            only_last_level,
            onload_lanes,
            disk_workers,
        } = options;
        if onload_lanes == 0 || disk_workers == 0 {
            return Err("the tier needs at least one onload lane and one disk worker".to_owned());
        }
        let inputs = connector_inputs(layout, devices, replica, chunks, direct_io)?;
        let disk = Arc::new(match disk {
            Some((dir, max_bytes)) => {
                if direct_io {
                    probe_direct_io(&inputs, dir)?;
                }
                DiskTier::new(
                    &dir.to_string_lossy(),
                    &inputs.bytes_per_leaf,
                    max_bytes,
                    disk_workers,
                    direct_io,
                )
                .and_then(|tier| {
                    if encrypt {
                        tier.with_encryption()
                    } else {
                        Ok(tier)
                    }
                })
                .map_err(|e| e.to_string())?
            }
            None if direct_io || encrypt => {
                return Err(
                    "direct I/O or encryption was asked for with no disk level to apply it to"
                        .to_owned(),
                );
            }
            None => DiskTier::disabled(),
        });
        let engine = Arc::new(
            CopyEngine::new(
                inputs.host,
                &inputs.bytes_per_leaf,
                inputs.replicas,
                &inputs.device_ids,
                &inputs.device_to_stream,
                onload_lanes,
                &inputs.cache_ratios,
            )
            .map_err(|e| e.to_string())?,
        );
        let connector = TieredConnector::new(
            inputs.num_huge_blocks,
            inputs.cache_ratios,
            disk,
            engine,
            inputs.bytes_per_leaf,
            only_last_level,
            onload_lanes,
            inputs.recency,
        )
        .map_err(|e| e.to_string())?;
        Ok(Self::new(
            connector,
            served_mask(layout),
            devices.len() / replica.devices,
        ))
    }
}

#[cfg(test)]
mod tests {
    use engine_core::{Dtype, LeafDeclKind, LeafId as PoolLeafId};
    use engine_kv::{FabricLayout, FabricLeaf};

    use super::*;

    fn leaf(
        id: u16,
        kind: LeafDeclKind,
        page_bytes: u64,
        ratio: u32,
        replicated: bool,
    ) -> FabricLeaf {
        let blocks = 512_u64;
        FabricLeaf {
            leaf: PoolLeafId(id),
            name: format!("leaf{id}"),
            kind,
            carries_state: false,
            cacheable: !matches!(kind, LeafDeclKind::Scratch | LeafDeclKind::Recurrent),
            replicated_across_tp: replicated,
            page_bytes,
            data_bytes: page_bytes,
            blocks,
            offset: u64::from(id) * 0x1_0000,
            len: blocks * page_bytes,
            ratio,
            row_bytes: 0,
            rows_per_page: 1,
            dtype: Dtype::Bfloat16,
            window_tokens: if matches!(kind, LeafDeclKind::Window { .. }) {
                40
            } else {
                0
            },
        }
    }

    /// A hybrid over a 4096-byte device huge page: full, window, recurrent
    /// (replicated across TP) and scratch.
    fn layout() -> FabricLayout {
        FabricLayout {
            arena_len: 1 << 22,
            page_size: 16,
            leaves: vec![
                leaf(0, LeafDeclKind::Full, 2048, 2, false),
                leaf(1, LeafDeclKind::Window { tokens: 40 }, 2048, 2, false),
                leaf(2, LeafDeclKind::Recurrent, 4096, 1, true),
                leaf(3, LeafDeclKind::Scratch, 1024, 4, false),
            ],
        }
    }

    /// Two replicas of two devices each.
    fn devices() -> Vec<HostDevice> {
        (0..4_usize)
            .map(|i| HostDevice {
                ordinal: i as u64,
                arena_base: 0x1000_0000 * (i + 1),
                compute_stream: 0x10 + i as u64,
            })
            .collect()
    }

    fn inputs() -> ConnectorInputs {
        connector_inputs(
            &layout(),
            &devices(),
            ReplicaShape::tp(2),
            &[(0x7000_0000, 4 * 8192)],
            false,
        )
        .expect("the layout describes a tier")
    }

    #[test]
    fn every_leaf_but_scratch_is_served_with_its_recency() {
        assert_eq!(served_mask(&layout()), vec![true, true, true, false]);
        assert_eq!(
            inputs().recency,
            vec![
                LeafRecency::FullSequence,
                LeafRecency::SlidingWindow { blocks: 3 },
                LeafRecency::Recurrent,
            ]
        );
    }

    /// A request-private window rebuilds on a hit: the tier holds no row
    /// for it, so the connector's leaves are the full and recurrent ones.
    #[test]
    fn a_request_private_window_is_not_served() {
        let mut layout = layout();
        layout.leaves[1].cacheable = false;
        assert_eq!(served_mask(&layout), vec![true, false, true, false]);
        let inputs = connector_inputs(
            &layout,
            &devices(),
            ReplicaShape::tp(2),
            &[(0x7000_0000, 4 * 8192)],
            false,
        )
        .expect("the layout describes a tier");
        assert_eq!(
            inputs.recency,
            vec![LeafRecency::FullSequence, LeafRecency::Recurrent]
        );
        assert_eq!(inputs.bytes_per_leaf, vec![4096, 4096]);
    }

    #[test]
    fn a_sharded_leaf_block_spans_the_replica_and_a_replicated_one_does_not() {
        let inputs = inputs();
        assert_eq!(inputs.bytes_per_leaf, vec![4096, 4096, 4096]);
        // Every leaf's (block, ratio) tiles the 8192-byte host huge block.
        assert_eq!(inputs.cache_ratios, vec![2, 2, 2]);
        assert_eq!(inputs.num_huge_blocks, 4);
        let unit = |r: usize, l: usize, d: usize| {
            let u = inputs.replicas[r][l].units[d];
            (u.device_id, u.ptr, u.bytes, u.len)
        };
        // Replica-major: replica 1 is devices 2 and 3, each unit at its
        // arena base plus the leaf's offset, one device's slice wide, and
        // spanning the leaf's whole unit.
        assert_eq!(unit(1, 1, 0), (2, 0x3000_0000 + 0x1_0000, 2048, 512 * 2048));
        assert_eq!(unit(1, 1, 1), (3, 0x4000_0000 + 0x1_0000, 2048, 512 * 2048));
        assert_eq!(inputs.replicas[0][0].shards, 2);
        // A replicated leaf still names every device (the copy engine fans
        // out to them) but its block is one copy.
        assert_eq!(inputs.replicas[0][2].shards, 1);
        assert_eq!(inputs.replicas[0][2].units.len(), 2);
        assert_eq!(inputs.device_ids, vec![0, 1, 2, 3]);
        assert_eq!(inputs.device_to_stream[&3], 0x13);
    }

    /// TP4 x DCP2: a full leaf split by position within each group of two
    /// ranks and copied by both groups. The tier's row holds one copy, a
    /// rank's slice per rank of the first group, and the second group's
    /// units mirror the first's; a group of four keeps every slice.
    #[test]
    fn a_dcp_leaf_stores_one_copy_per_dcp_rank() {
        let layout = FabricLayout {
            arena_len: 1 << 22,
            page_size: 16,
            leaves: vec![leaf(0, LeafDeclKind::Full, 2048, 2, false)],
        };
        let devices = &devices()[..4];
        let half = ReplicaShape {
            devices: 4,
            dcp_size: 2,
        };
        let inputs = connector_inputs(&layout, devices, half, &[(0x7000_0000, 4 * 16384)], false)
            .expect("a DCP group of two tiles four devices");
        assert_eq!(inputs.bytes_per_leaf, vec![2 * 2048]);
        let leaf = &inputs.replicas[0][0];
        assert_eq!(leaf.units.len(), 4);
        assert_eq!(leaf.shards, 2);
        assert_eq!(leaf.logical_row_bytes(), 2 * 2048);
        let whole = ReplicaShape {
            devices: 4,
            dcp_size: 4,
        };
        let inputs = connector_inputs(&layout, devices, whole, &[(0x7000_0000, 4 * 16384)], false)
            .expect("a DCP group spanning TP");
        assert_eq!(inputs.bytes_per_leaf, vec![4 * 2048]);
        assert_eq!(inputs.replicas[0][0].shards, 4);
        let ragged = ReplicaShape {
            devices: 4,
            dcp_size: 3,
        };
        let Err(err) = connector_inputs(&layout, devices, ragged, &[(0x7000_0000, 16384)], false)
        else {
            panic!("a group of three does not tile four devices");
        };
        assert!(err.contains("must divide"), "{err}");
    }

    /// DSv4.1-like rows that are not 4 KiB multiples: a 13056-byte full block
    /// and a 4352-byte window block across the replica's two shards, and a
    /// 4352-byte recurrent block replicated across them. Unpadded, every row
    /// divides the device's 13056-byte huge block across the replica.
    fn unaligned_layout() -> FabricLayout {
        FabricLayout {
            arena_len: 1 << 22,
            page_size: 16,
            leaves: vec![
                leaf(0, LeafDeclKind::Full, 6528, 1, false),
                leaf(1, LeafDeclKind::Window { tokens: 40 }, 2176, 3, false),
                leaf(2, LeafDeclKind::Recurrent, 4352, 3, true),
            ],
        }
    }

    #[test]
    fn direct_io_pads_each_host_row_and_tiles_the_padded_rows() {
        let layout = unaligned_layout();
        let geometry = staging_geometry(
            &layout,
            &devices(),
            ReplicaShape::tp(2),
            3 * 16384 + 1,
            true,
        )
        .expect("three blocks");
        // 13056 -> 16384 and 4352 -> 8192: the huge block is their least
        // common multiple.
        assert_eq!(
            geometry,
            StagingGeometry {
                huge_block_bytes: 16384,
                num_huge_blocks: 3
            }
        );
        let inputs = connector_inputs(
            &layout,
            &devices(),
            ReplicaShape::tp(2),
            &[(0x7000_0000, geometry.bytes())],
            true,
        )
        .expect("the padded rows tile the staging");
        assert_eq!(inputs.bytes_per_leaf, vec![16384, 8192, 8192]);
        assert_eq!(inputs.cache_ratios, vec![1, 2, 2]);
        assert_eq!(inputs.num_huge_blocks, 3);
        check_direct_io_leaf_sizes(&inputs.bytes_per_leaf).expect("every row is aligned");
        // The device units keep their own, unpadded block size.
        let bytes = |l: usize| {
            inputs.replicas[0][l]
                .units
                .iter()
                .map(|u| u.bytes)
                .collect::<Vec<_>>()
        };
        assert_eq!(bytes(0), vec![6528, 6528]);
        assert_eq!(bytes(1), vec![2176, 2176]);
        assert_eq!(bytes(2), vec![4352, 4352]);
        assert_eq!(inputs.replicas[0][0].logical_row_bytes(), 13056);
        assert_eq!(inputs.replicas[0][2].logical_row_bytes(), 4352);
    }

    #[test]
    fn direct_io_leaves_aligned_rows_and_buffered_rows_alone() {
        // Already aligned: direct I/O changes nothing.
        let aligned = staging_geometry(&layout(), &devices(), ReplicaShape::tp(2), 1 << 20, true)
            .expect("fits");
        assert_eq!(aligned.huge_block_bytes, 8192);
        // Buffered: the unaligned rows keep their size and the device's huge
        // block across the replica (6528 x 1 x 2).
        let buffered = staging_geometry(
            &unaligned_layout(),
            &devices(),
            ReplicaShape::tp(2),
            1 << 20,
            false,
        )
        .expect("fits");
        assert_eq!(buffered.huge_block_bytes, 13056);
        let inputs = connector_inputs(
            &unaligned_layout(),
            &devices(),
            ReplicaShape::tp(2),
            &[(0x7000_0000, buffered.bytes())],
            false,
        )
        .expect("the unpadded rows tile the staging");
        assert_eq!(inputs.bytes_per_leaf, vec![13056, 4352, 4352]);
    }

    #[test]
    fn a_budget_below_one_padded_huge_block_names_the_padding() {
        let err = staging_geometry(
            &unaligned_layout(),
            &devices(),
            ReplicaShape::tp(2),
            16383,
            true,
        )
        .expect_err("below one padded huge block");
        assert!(err.contains("padded"), "{err}");
    }

    #[test]
    fn a_device_without_a_compute_stream_is_refused() {
        let mut no_stream = devices();
        no_stream[1].compute_stream = 0;
        let Err(err) = connector_inputs(
            &layout(),
            &no_stream,
            ReplicaShape::tp(2),
            &[(0x7000_0000, 8192)],
            false,
        ) else {
            panic!("the copies could not be ordered");
        };
        assert!(err.contains("device 1"), "{err}");
        // Refused before any pinned memory is sized for it, too.
        assert!(
            staging_geometry(&layout(), &no_stream, ReplicaShape::tp(2), 1 << 20, false)
                .is_err_and(|e| e.contains("device 1"))
        );
    }

    #[test]
    fn a_budget_buys_whole_huge_blocks() {
        let layout = layout();
        let geometry = staging_geometry(
            &layout,
            &devices(),
            ReplicaShape::tp(2),
            5 * 8192 + 1,
            false,
        )
        .expect("five blocks");
        assert_eq!(
            geometry,
            StagingGeometry {
                huge_block_bytes: 8192,
                num_huge_blocks: 5
            }
        );
        assert_eq!(geometry.bytes(), 5 * 8192);
        assert!(
            staging_geometry(&layout, &devices(), ReplicaShape::tp(2), 8191, false)
                .is_err_and(|e| e.contains("at least one"))
        );
    }

    #[test]
    fn the_device_pool_is_its_huge_pages() {
        // 512 little pages at ratio 2: 256 huge pages of 2 * 2048 bytes each.
        assert_eq!(device_pool_bytes(&layout()), 256 * 4096);
        let mut scratch_only = layout();
        scratch_only
            .leaves
            .retain(|l| l.kind == LeafDeclKind::Scratch);
        assert_eq!(device_pool_bytes(&scratch_only), 0);
    }

    #[test]
    fn every_chunk_reaches_the_connector_and_the_last_ends_short() {
        let geometry = StagingGeometry {
            huge_block_bytes: 8192,
            num_huge_blocks: 5,
        };
        assert_eq!(
            staging_chunks(geometry, &[0x1000, 0x9_0000], 4 * 8192),
            vec![(0x1000, 4 * 8192), (0x9_0000, 8192)]
        );
    }

    /// A registered region is one mapping, pinned a chunk at a time, and the
    /// driver refuses a copy that spans two pins. So a coalesced run ends
    /// where its chunk does, though the next chunk starts right after it.
    #[test]
    fn a_run_in_a_registered_region_ends_at_its_chunk() {
        let base = 0x7000_0000;
        let chunk = 2 * 8192;
        let geometry = StagingGeometry {
            huge_block_bytes: 8192,
            num_huge_blocks: 5,
        };
        let chunks = staging_chunks(geometry, &[base, base + chunk, base + 2 * chunk], chunk);
        let inputs = connector_inputs(&layout(), &devices(), ReplicaShape::tp(2), &chunks, false)
            .expect("the layout describes a tier");
        for &row in &inputs.bytes_per_leaf {
            assert_eq!(inputs.host.room_from(chunk - row), row);
            assert_eq!(inputs.host.addr(chunk, row), base + chunk);
        }
    }

    // The host bound reads /proc/meminfo.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_tier_the_machine_cannot_hold_is_refused_before_it_is_allocated() {
        let dir = std::env::temp_dir();
        assert_eq!(
            check_capacity(1 << 20, Some((&dir, 1 << 20)), false),
            Ok(())
        );
        assert!(
            check_capacity(usize::MAX, None, false)
                .is_err_and(|e| e.contains("pinned host memory"))
        );
        // A directory the disk tier has yet to create is checked on the
        // filesystem that will hold it.
        let unborn = dir.join("mach-host-tier-not-yet-created/disk");
        assert!(
            check_capacity(1 << 20, Some((&unborn, usize::MAX)), false)
                .is_err_and(|e| e.contains("free at"))
        );
    }

    #[test]
    fn a_layout_that_serves_no_leaf_stages_nothing() {
        let mut scratch_only = layout();
        scratch_only
            .leaves
            .retain(|l| l.kind == LeafDeclKind::Scratch);
        assert!(
            staging_geometry(
                &scratch_only,
                &devices(),
                ReplicaShape::tp(2),
                1 << 20,
                false
            )
            .is_err_and(|e| e.contains("no leaf"))
        );
    }
}
