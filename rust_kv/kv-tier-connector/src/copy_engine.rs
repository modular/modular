//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! Pinned-host <-> device copy engine (full-duplex).
//!
//! The Rust equivalent of `BlockOffloadEngine`. MAX allocates the pinned host
//! buffer (`Buffer` with `Usage.STAGING`) and passes its base address plus each leaf's
//! row width (`bytes_per_leaf`); this engine does the per-block H2D/D2H copies
//! against it and fans an MLA-replicated block out to its peer devices with
//! p2p copies (instead of the NVLink broadcast). It drives the GPU through the
//! vendor-agnostic [`crate::gpu`] shim, so it works on both NVIDIA (CUDA) and
//! AMD (HIP).
//!
//! Duplex: each device has TWO aux streams — an onload (H2D) stream and an
//! offload (D2H) stream — so the onload and offload lanes each own their own
//! stream. They never enqueue on a shared stream (no lock needed), and because
//! the copy engines / PCIe are full-duplex the H2D and D2H overlap on the GPU.
//!
//! A leaf's block `bid` lives at region byte offset
//! `bid * bytes_per_leaf[leaf_idx]`, which [`HostRegion`] resolves to a host
//! address in whichever chunk holds it; within that row each device
//! unit occupies `[offset, offset + stride)` and maps to byte offset
//! `bid * stride` of the unit's buffer, where `stride` is that unit's own
//! `bytes`.
//!
//! The host row can be longer than the units it holds: with direct disk I/O,
//! MAX pads every row to a whole number of 4 KiB so the disk tier can read and
//! write it in place. The copies move only the units' bytes; the padding goes
//! to disk and back but never reaches a device.

use std::{collections::HashMap, sync::Arc};

use itertools::Itertools as _;
use tracing::error;

use crate::{
    error::{ConnectorError, Result},
    gpu::{self, DeviceBuffer, DeviceCtx, Event, Stream},
    host_region::HostRegion,
};

/// One device-resident KV unit (a TP shard's buffer, or an MLA replica's copy).
#[derive(Clone, Copy)]
pub struct Unit {
    pub device_id: u64,
    /// Device base pointer of the unit's buffer.
    pub ptr: usize,
    /// This unit's per-block byte stride (`KVCacheMemory.bytes_per_page` on
    /// the Python side, which built it from the caller's own buffer shapes).
    pub bytes: usize,
    /// Bytes of the unit's buffer from `ptr`, every block included. The
    /// engine wraps exactly `[ptr, ptr + len)`: the driver cannot report a
    /// VMM-backed buffer's extent, since it sees one page mapping at a time.
    pub len: usize,
}

impl Unit {
    /// Byte offset of block `bid` from `ptr`.
    fn block_offset(&self, bid: usize) -> usize {
        bid * self.bytes
    }
}

pub struct LeafMem {
    pub units: Vec<Unit>,
    /// How many of `units` hold distinct bytes: the first `shards`, of which
    /// unit `i` mirrors unit `i % shards`. 1 for a leaf replicated across the
    /// replica (an MLA latent), every unit for a sharded one, and a DCP
    /// group's size for a leaf that decode context parallelism splits by
    /// position within each of the replica's `units / shards` groups. A block
    /// moves to or from the host through the distinct units only, and an
    /// onload fans each one out to its mirrors.
    pub shards: usize,
}

/// One unit's copy of a block: its span of the block's host row, and the
/// block's byte offset in that unit's buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UnitSpan {
    host_offset: usize,
    dev_offset: usize,
    len: usize,
}

impl LeafMem {
    /// A leaf whose every unit holds the whole block.
    #[must_use]
    pub fn replicated(units: Vec<Unit>) -> Self {
        Self { units, shards: 1 }
    }

    /// A leaf whose units hold distinct slices of the block.
    #[must_use]
    pub fn sharded(units: Vec<Unit>) -> Self {
        let shards = units.len();
        Self { units, shards }
    }

    /// The units that hold distinct bytes; the rest mirror them.
    fn distinct(&self) -> &[Unit] {
        &self.units[..self.shards.min(self.units.len())]
    }

    /// The bytes of one block the devices hold between their distinct units:
    /// a replicated leaf's one unit holds the whole block, a sharded leaf's
    /// units hold it between them.
    #[must_use]
    pub fn logical_row_bytes(&self) -> usize {
        self.distinct().iter().map(|unit| unit.bytes).sum()
    }

    /// Checks the leaf's units fit a host row of `stride` bytes.
    fn check_row(&self, leaf_idx: usize, stride: usize) -> Result<()> {
        let config = |msg: String| Err(ConnectorError::Config(msg));
        if self.units.is_empty() {
            return config(format!("leaf {leaf_idx} has no device units"));
        }
        if self.shards == 0 || !self.units.len().is_multiple_of(self.shards) {
            return config(format!(
                "leaf {leaf_idx}'s {} units do not split into mirrors of {} shards",
                self.units.len(),
                self.shards
            ));
        }
        if self
            .units
            .iter()
            .enumerate()
            .any(|(i, unit)| unit.bytes != self.units[i % self.shards].bytes)
        {
            return config(format!(
                "leaf {leaf_idx}'s mirrored units disagree on the block size"
            ));
        }
        if self.units.iter().any(|unit| unit.len < unit.bytes) {
            return config(format!(
                "leaf {leaf_idx} has a unit whose buffer cannot hold one block"
            ));
        }
        let logical = self.logical_row_bytes();
        if logical == 0 || logical > stride {
            return config(format!(
                "leaf {leaf_idx}'s {logical}-byte block does not fit its {stride}-byte host row"
            ));
        }
        Ok(())
    }

    /// The copies that move block `dev_bid` to or from the host row of block
    /// `host_bid`, `stride` bytes apart, one per distinct unit. A replicated
    /// leaf copies through its first unit only, which then fans out to its
    /// peers; a mirrored one through its first `shards`. Each unit's device
    /// offset steps by its own `bytes`, never by the (possibly padded)
    /// stride.
    fn spans(
        &self,
        stride: usize,
        host_bid: usize,
        dev_bid: usize,
    ) -> impl Iterator<Item = UnitSpan> + '_ {
        self.distinct()
            .iter()
            .scan(host_bid * stride, move |offset, unit| {
                let span = UnitSpan {
                    host_offset: *offset,
                    dev_offset: unit.block_offset(dev_bid),
                    len: unit.bytes,
                };
                *offset += unit.bytes;
                Some(span)
            })
    }
}

pub struct DeviceState {
    device_id: u64,
    /// One H2D aux stream per onload lane. Lane `i` uses `onload[i]` so two
    /// in-flight host hits do not enqueue on the same stream.
    onload: Vec<Stream>,
    offload: Stream,
    /// MAX's own compute stream for this device (not one of our aux streams):
    /// the gate records its event here, so the connector's copies wait on the
    /// forward pass rather than on themselves.
    compute_stream: Stream,
    /// Declared last so the streams above drop before the device handle.
    ctx: DeviceCtx,
}

/// Compute-stream events (one per used device) recorded on the *main* thread in
/// `load`/`offload`; the lane's aux copies wait on them so a D2H reads only what
/// the forward wrote and an H2D does not race prior use of the destination — all
/// without touching MAX's compute stream from a lane thread. The gate borrows
/// each event from the engine's pool and hands it back when it drops (on
/// whichever lane thread finishes the transfer last), so the steady state
/// creates and releases no driver events.
pub struct ComputeGate {
    /// Empty until armed: the lane arm records on the copy lane instead.
    events: std::sync::Mutex<Vec<Event>>,
    /// The `(replica, device)` pool slot each event came from, so the drop
    /// hands it back rather than destroying it.
    slots: Vec<usize>,
    /// What a lane-side arm needs to record: the context and compute stream a
    /// device's event belongs to.
    devs: Vec<(DeviceCtx, Stream)>,
    armed: std::sync::atomic::AtomicBool,
    pool: Arc<std::sync::Mutex<Vec<Vec<Event>>>>,
}

impl ComputeGate {
    /// Records at the snapshot point, which is what orders the copy against the
    /// forwards enqueued so far. If `defer` is set the gate is armed later, by
    /// whichever lane picks the job up (`MACH_TIER_GATE_ON_LANE=1`).
    pub fn record(
        devices: &[DeviceState],
        pool: &Arc<std::sync::Mutex<Vec<Vec<Event>>>>,
        base: usize,
        defer: bool,
    ) -> Self {
        /// A gate this slow logs the part of `record_compute_event` that waited.
        const SLOW_GATE: std::time::Duration = std::time::Duration::from_millis(5);
        let started = std::time::Instant::now();
        let mut events = Vec::new();
        let mut slots = Vec::new();
        let mut devs = Vec::with_capacity(devices.len());
        let mut create = std::time::Duration::ZERO;
        let mut record = std::time::Duration::ZERO;
        for (i, device) in devices.iter().enumerate() {
            let slot = base + i;
            // A borrowed event skips the create, and the return on drop skips
            // the destroy: both bind a context, and a return needs none.
            let borrowed = pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get_mut(slot)
                .and_then(Vec::pop);
            let (ev, parts) =
                gpu::record_compute_event_parts(&device.ctx, &device.compute_stream, borrowed);
            create += parts.0;
            record += parts.1;
            events.push(ev);
            slots.push(slot);
            devs.push((device.ctx.clone(), device.compute_stream.clone()));
        }
        let total = started.elapsed();
        if total >= SLOW_GATE {
            let ms = |d: std::time::Duration| format!("{:.1}", d.as_secs_f64() * 1e3);
            tracing::info!(
                target: "engine::kv_poll",
                total_ms = %ms(total),
                event_create_ms = %ms(create),
                event_record_ms = %ms(record),
                devices = devices.len(),
                "slow compute gate"
            );
        }
        ComputeGate {
            events: std::sync::Mutex::new(if defer { Vec::new() } else { events }),
            slots,
            devs,
            armed: std::sync::atomic::AtomicBool::new(!defer),
            pool: Arc::clone(pool),
        }
    }

    /// Records the events now, on whichever thread calls this. Used by the lane
    /// arm; a no-op once armed.
    pub fn arm(&self) {
        use std::sync::atomic::Ordering as O;
        // The lock first, then the flag: a lane that saw the flag set must find
        // the events already recorded, or `wait`'s zip would read an empty vec
        // and wait on nothing.
        let mut events = self
            .events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.armed.swap(true, O::AcqRel) {
            return;
        }
        for (i, (ctx, stream)) in self.devs.iter().enumerate() {
            let borrowed = self
                .pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get_mut(self.slots[i])
                .and_then(Vec::pop);
            let (ev, _) = gpu::record_compute_event_parts(ctx, stream, borrowed);
            events.push(ev);
        }
    }
    /// Orders each stream's later copies after its device's compute event.
    /// On ROCm this blocks the calling thread; see [`gpu::order_after_event`].
    pub fn wait(&self, streams: &[&Stream]) {
        self.arm();
        // Copy the handles out: on ROCm the wait blocks, and other lanes
        // sharing this gate shouldn't queue on the lock meanwhile. A clone
        // shares the driver event, which the gate keeps until it drops.
        let events = self
            .events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        for (stream, event) in streams.iter().zip_eq(events.iter()) {
            gpu::order_after_event(stream, event);
        }
    }
}

impl Drop for ComputeGate {
    fn drop(&mut self) {
        /// A gate this slow to drop logs it. A pooled gate only hands its
        /// events back, so this should not be slow again.
        const SLOW_DROP: std::time::Duration = std::time::Duration::from_millis(5);
        let started = std::time::Instant::now();
        {
            let mut pool = self
                .pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut events = self
                .events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // A deferred gate no lane picked up holds slots but no events, so
            // pair only what it recorded rather than refusing the lengths.
            for (slot, ev) in self.slots.iter().zip(events.drain(..)) {
                pool[*slot].push(ev);
            }
        }
        let total = started.elapsed();
        if total >= SLOW_DROP {
            tracing::info!(
                target: "engine::kv_poll",
                total_ms = format_args!("{:.1}", total.as_secs_f64() * 1e3),
                devices = self.slots.len(),
                "slow gate drop"
            );
        }
    }
}

/// How many blocks of `block` bytes one copy may hold, from the configured
/// block cap, the byte cap and the blocks `range` leaves room for. `0` lifts
/// the block or byte cap; `usize::MAX` when no bound applies.
///
/// The byte cap is what keeps a copy off the driver's own limits: a c16 serve
/// died on one H2D of 22,364,160 bytes, exactly a huge page of the device KV
/// arena, which is why the default is 4 MiB.
#[must_use]
fn run_blocks_capped(
    max_run_blocks: usize,
    max_run_bytes: usize,
    block: usize,
    range: Option<usize>,
) -> usize {
    let mut cap = usize::MAX;
    if max_run_blocks > 0 {
        cap = cap.min(max_run_blocks);
    }
    if max_run_bytes > 0 && block > 0 {
        cap = cap.min((max_run_bytes / block).max(1));
    }
    if let Some(blocks) = range {
        cap = cap.min(blocks.max(1));
    }
    cap
}

/// Whether `count` consecutive blocks of `leaf` move as a single copy at host
/// stride `stride`.
///
/// The device side always steps by a unit's own bytes, so a run of blocks is
/// contiguous there. The host side steps by the leaf's row `stride`, which
/// equals the unit's bytes only when the row carries no padding, so a padded
/// leaf (or a sharded one, whose units interleave) keeps the per-block path.
#[must_use]
fn run_coalesces(leaf: &LeafMem, stride: usize) -> bool {
    leaf.distinct().len() == 1 && stride == leaf.logical_row_bytes()
}

/// A run of `count` consecutive blocks of one leaf, `host_bid..` on the host and
/// `dst_bid..` on the device. A run is copied as one span a unit, which is only
/// contiguous when the leaf's host row is unpadded (`run_coalesces`).
#[derive(Clone, Copy)]
pub struct BlockRun {
    pub host_bid: usize,
    pub dst_bid: usize,
    pub count: usize,
}

/// Default cap on one coalesced copy: 4 MiB. A c16 serve died on copies of
/// exactly one huge page (22,364,160 B) with `CUDA_ERROR_INVALID_VALUE`, while
/// single blocks of 3.19 MB moved fine, so the safe side of the limit is well
/// under a page. `MODULAR_ONLOAD_MAX_RUN_BYTES=0` lifts the cap.
const DEFAULT_MAX_RUN_BYTES: usize = 4 << 20;

/// The per-replica copy engine.
pub struct CopyEngine {
    host: HostRegion,
    /// Longest byte range one coalesced copy may move. `0` removes the cap.
    /// The driver refuses a D2H/H2D that reaches past what it reports for the
    /// destination (`gpu::bytes_to_allocation_end`), and past the end of the unit's
    /// wrapped buffer, so runs are also split there; this cap is the belt for
    /// a range the driver reports too generously.
    max_run_bytes: usize,
    /// Blocks a run may hold, from `MODULAR_ONLOAD_MAX_RUN_BLOCKS` (`0`: no
    /// limit). For A/B-ing run lengths in a serve without a rebuild.
    max_run_blocks: usize,
    /// `MODULAR_ONLOAD_VERIFY_COPIES=1` logs every coalesced copy with the
    /// driver's own range for both ends before issuing it.
    verify_copies: bool,
    /// Events a compute gate borrows, per `(replica, device)`, so a gate
    /// creates no driver event once the pool is warm; a hand-back is a push.
    gate_events: Arc<std::sync::Mutex<Vec<Vec<Event>>>>,
    /// Blocks a huge page holds, per leaf: the pool's own ratio.
    blocks_per_page: Vec<usize>,
    bytes_per_leaf: Vec<usize>,
    replicas: Vec<Vec<LeafMem>>,
    /// Per-replica, per-leaf, per-unit borrowed driver buffers, each
    /// `[unit.ptr, unit.ptr + unit.len)`. Declared before `devices` so buffer
    /// handles drop before device handles.
    unit_buffers: Vec<Vec<Vec<DeviceBuffer>>>,
    devices: Vec<Vec<DeviceState>>,
}

impl CopyEngine {
    /// Builds the engine, retaining a primary context + onload/offload streams
    /// per device and enabling peer access for every MLA peer pair.
    ///
    /// `host` is MAX's `_ChunkedStagingRegion`, which already page-locks /
    /// registers (or driver-allocates) every chunk for the device, so the
    /// engine does no host register of its own -- it just DMAs against it.
    ///
    /// `num_h2d_onload_lanes` is the number of concurrent H2D copies (and
    /// matching aux streams) per device. 1 is the historical single-copy FIFO.
    ///
    /// `device_to_stream` maps every device in `device_ids` to the vendor
    /// handle of MAX's compute stream on it, which the engine records the
    /// events its copies wait on.
    pub fn new(
        host: HostRegion,
        bytes_per_leaf: &[usize],
        replicas: Vec<Vec<LeafMem>>,
        device_ids: &[u64],
        device_to_stream: &HashMap<u64, u64>,
        num_h2d_onload_lanes: usize,
        blocks_per_page: &[usize],
    ) -> Result<Self> {
        if num_h2d_onload_lanes == 0 {
            return Err(ConnectorError::Config(
                "num_h2d_onload_lanes must be at least 1".to_owned(),
            ));
        }
        let num_replicas = replicas.len();
        assert!(!device_ids.is_empty(), "must have at least one device");
        assert!(!replicas.is_empty(), "must have at least one replica");
        let devices_per_replica = device_ids.len() / num_replicas;

        for leaves in &replicas {
            if leaves.len() != bytes_per_leaf.len() {
                return Err(ConnectorError::Config(format!(
                    "a replica has {} leaves, but bytes_per_leaf names {}",
                    leaves.len(),
                    bytes_per_leaf.len()
                )));
            }
            for (leaf_idx, (leaf, &stride)) in leaves.iter().zip(bytes_per_leaf).enumerate() {
                leaf.check_row(leaf_idx, stride)?;
                if leaf.units.len() != devices_per_replica {
                    return Err(ConnectorError::Config(format!(
                        "leaf {leaf_idx} has {} device units for {devices_per_replica} devices per replica",
                        leaf.units.len()
                    )));
                }
            }
        }

        let mut devices = Vec::new();
        for i in 0..num_replicas {
            let mut replica_devices = Vec::new();
            for j in 0..devices_per_replica {
                let did = device_ids[i * devices_per_replica + j];
                let ctx = gpu::retain_primary_context(did)?;
                let mut onload = Vec::with_capacity(num_h2d_onload_lanes);
                for _ in 0..num_h2d_onload_lanes {
                    onload.push(gpu::new_copy_stream(&ctx)?);
                }
                let offload = gpu::new_copy_stream(&ctx)?;
                let Some(&native) = device_to_stream.get(&did) else {
                    return Err(ConnectorError::Config(format!(
                        "no compute stream for device {did}"
                    )));
                };
                let compute_stream = gpu::compute_stream(&ctx, native)?;
                replica_devices.push(DeviceState {
                    device_id: did,
                    onload,
                    offload,
                    compute_stream,
                    ctx,
                });
            }
            devices.push(replica_devices);
        }

        // Wrap each unit's live device buffer as a borrowed driver buffer once
        // at setup so the copy hot path never allocates driver handles.
        let mut unit_buffers = Vec::with_capacity(num_replicas);
        for (leaves, replica_devices) in replicas.iter().zip_eq(devices.iter()) {
            let mut leaf_buffers = Vec::with_capacity(leaves.len());
            for leaf in leaves {
                let mut bufs = Vec::with_capacity(leaf.units.len());
                for (unit, device) in leaf.units.iter().zip_eq(replica_devices.iter()) {
                    bufs.push(gpu::wrap_device_buffer(
                        &device.ctx,
                        unit.ptr as u64,
                        unit.len as u64,
                    )?);
                }
                leaf_buffers.push(bufs);
            }
            unit_buffers.push(leaf_buffers);
        }

        // Enable peer access for MLA fan-out pairs.
        for replica_devices in &devices {
            for a in replica_devices {
                for b in replica_devices {
                    if a.device_id == b.device_id {
                        continue;
                    }
                    if gpu::can_access_peer(&a.ctx, &b.ctx).unwrap_or(false) {
                        drop(gpu::enable_peer_access(&a.ctx, &b.ctx));
                    }
                }
            }
        }

        let max_run_bytes = std::env::var("MODULAR_ONLOAD_MAX_RUN_BYTES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_RUN_BYTES);
        let max_run_blocks = std::env::var("MODULAR_ONLOAD_MAX_RUN_BLOCKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let verify_copies = std::env::var("MODULAR_ONLOAD_VERIFY_COPIES").is_ok_and(|v| v == "1");
        let engine = CopyEngine {
            host,
            gate_events: Arc::new(std::sync::Mutex::new(vec![
                Vec::new();
                num_replicas
                    * devices_per_replica
            ])),
            blocks_per_page: blocks_per_page.to_vec(),
            max_run_bytes,
            max_run_blocks,
            verify_copies,
            bytes_per_leaf: bytes_per_leaf.to_vec(),
            replicas,
            unit_buffers,
            devices,
        };
        Ok(engine)
    }

    /// Records a compute-stream gate for `replica_idx` on the CURRENT thread
    /// (must be the scheduler thread). The lane's copies wait on it so a D2H
    /// reads only KV the forward wrote and an H2D does not race prior use of the
    /// destination — without a lane thread touching the compute stream.
    pub fn snapshot_compute(&self, replica_idx: usize) -> ComputeGate {
        let base = replica_idx * self.devices[replica_idx].len();
        // `MACH_TIER_GATE_ON_LANE=1` records on the copy lane instead, so one
        // build can serve both arms of the A/B.
        let defer = std::env::var_os("MACH_TIER_GATE_ON_LANE").is_some_and(|v| v == "1");
        ComputeGate::record(&self.devices[replica_idx], &self.gate_events, base, defer)
    }

    /// H2D of `host_bid` -> device `dst_bid` for `replica_idx` (plus MLA p2p
    /// fan-out to peers), then **blocks the calling (lane) thread** until the
    /// copies land — no events, no polling. Called on onload lane `lane_idx`,
    /// so that lane keeps exactly one H2D in flight on its own stream
    /// (memcpy; sync; memcpy; sync ...). Other lanes can copy at the same
    /// time. Each stream still yields between its own blocks so one lane
    /// never monopolizes the copy engine against the forward's tiny I/O.
    pub fn h2d_sync(
        &self,
        replica_idx: usize,
        leaf_idx: usize,
        dst_bid: usize,
        host_bid: usize,
        lane_idx: usize,
        gate: &ComputeGate,
    ) {
        let leaf = &self.replicas[replica_idx][leaf_idx];
        let leaf_bufs = &self.unit_buffers[replica_idx][leaf_idx];
        let devices = &self.devices[replica_idx];
        let stride = self.bytes_per_leaf[leaf_idx];
        assert!(
            devices
                .first()
                .is_some_and(|device| lane_idx < device.onload.len()),
            "onload lane {lane_idx} is out of range"
        );

        let all_streams = devices
            .iter()
            .map(|device| &device.onload[lane_idx])
            .collect::<Vec<_>>();
        gate.wait(&all_streams);

        // Each distinct unit's slice from its own host span.
        for ((span, device), unit_buf) in leaf
            .spans(stride, host_bid, dst_bid)
            .zip(devices.iter())
            .zip(leaf_bufs.iter())
        {
            let stream = &device.onload[lane_idx];
            let host_ptr = self.host.addr(span.host_offset, span.len);

            gpu::memcpy_htod_async(stream, unit_buf, span.dev_offset as u64, host_ptr, span.len);
        }
        let shards = leaf.distinct().len();
        for device in &devices[..shards] {
            gpu::sync_stream(&device.onload[lane_idx]);
        }
        if shards == leaf.units.len() {
            return;
        }
        // Then each mirror from the distinct unit it copies, peer to peer: a
        // replicated leaf's first unit, or the same rank of the first DCP
        // group.
        for (i, ((peer_unit, peer_device), peer_buf)) in leaf
            .units
            .iter()
            .zip(devices.iter())
            .zip(leaf_bufs.iter())
            .enumerate()
        {
            if i < shards {
                continue;
            }
            let (src_unit, src_buf) = (&leaf.units[i % shards], &leaf_bufs[i % shards]);
            gpu::memcpy_peer_async(
                &peer_device.onload[lane_idx],
                peer_buf,
                peer_unit.block_offset(dst_bid) as u64,
                src_buf,
                src_unit.block_offset(dst_bid) as u64,
                peer_unit.bytes,
            );
        }
        for peer_device in &devices[shards..] {
            gpu::sync_stream(&peer_device.onload[lane_idx]);
        }
    }

    /// How many blocks of `leaf_idx` one copy may hold: the configured caps,
    /// the leaf's block bytes, and the driver's own range for the destination
    /// starting at `dst_bid`. `usize::MAX` when no bound applies.
    ///
    /// The driver's range starts at the first block of the run this is asked
    /// for, so a caller asks it once a run, not once a block.
    #[must_use]
    pub fn run_blocks_capped(&self, replica_idx: usize, leaf_idx: usize, dst_bid: usize) -> usize {
        let units = self.replicas[replica_idx][leaf_idx].distinct();
        let Some(first) = units.first() else {
            return usize::MAX;
        };
        // The copy may not run past the end of the driver allocation, nor past
        // the end of the buffer the engine wrapped for the unit.
        let offset = first.block_offset(dst_bid);
        let driver = self.unit_buffers[replica_idx][leaf_idx]
            .first()
            .and_then(|buf| gpu::bytes_to_allocation_end(buf, offset as u64));
        let wrapped = first.len.saturating_sub(offset);
        let room = driver.map_or(wrapped, |driver| driver.min(wrapped));
        let range = Some(room / first.bytes.max(1));
        run_blocks_capped(self.max_run_blocks, self.max_run_bytes, first.bytes, range)
    }

    /// Whether a run of `leaf_idx`'s blocks moves as one copy at host stride
    /// `stride`. See [`run_coalesces`] for when it does.
    #[must_use]
    pub fn run_coalesces(&self, replica_idx: usize, leaf_idx: usize, stride: usize) -> bool {
        run_coalesces(&self.replicas[replica_idx][leaf_idx], stride)
    }

    /// Blocks of `leaf_idx` a coalesced run may hold from `host_bid`: the host
    /// side must stay inside one staging chunk, or `HostRegion::addr` refuses
    /// the span.
    #[must_use]
    pub fn run_blocks_that_fit(&self, leaf_idx: usize, host_bid: usize) -> usize {
        let stride = self.bytes_per_leaf[leaf_idx];
        self.host.room_from(host_bid * stride) / stride
    }

    /// H2D of `count` consecutive blocks `host_bid..` -> `dst_bid..` for
    /// `replica_idx`, in one copy per distinct unit and one peer fan-out per
    /// peer, then **blocks the calling (lane) thread** until the copies land.
    ///
    /// This is [`Self::h2d_sync`] with the per-block fixed cost paid once:
    /// one gate wait, one memcpy a unit, one sync a unit, and one peer memcpy a
    /// peer. The per-block path costs eight stream waits, one H2D, one sync,
    /// seven peer copies and seven syncs for *every* block, which is what makes
    /// a 512-byte leaf block as expensive as a 3 MB one.
    ///
    /// Only call this where [`Self::run_coalesces`] holds. Like `h2d_sync`, it
    /// keeps one copy in flight on this lane's streams, never touches MAX's
    /// compute stream, and aborts inside the copy on failure.
    pub fn h2d_batch_sync(
        &self,
        replica_idx: usize,
        leaf_idx: usize,
        run: BlockRun,
        lane_idx: usize,
        gate: &ComputeGate,
    ) {
        let BlockRun {
            host_bid,
            dst_bid,
            count,
        } = run;
        if count == 0 {
            return;
        }
        let leaf = &self.replicas[replica_idx][leaf_idx];
        let leaf_bufs = &self.unit_buffers[replica_idx][leaf_idx];
        let devices = &self.devices[replica_idx];
        let stride = self.bytes_per_leaf[leaf_idx];
        assert!(
            self.run_coalesces(replica_idx, leaf_idx, stride),
            "leaf {leaf_idx} cannot move {count} blocks as one copy"
        );

        let all_streams = devices
            .iter()
            .map(|device| &device.onload[lane_idx])
            .collect::<Vec<_>>();

        if self.verify_copies {
            let offset = leaf
                .distinct()
                .first()
                .map_or(0, |unit| unit.block_offset(dst_bid));
            let dst = leaf
                .distinct()
                .first()
                .map_or(0, |unit| (unit.ptr + offset) as u64);
            let len = count * leaf.logical_row_bytes();
            let room = leaf_bufs
                .first()
                .and_then(|buf| gpu::bytes_to_allocation_end(buf, offset as u64));
            let host_ptr = self.host.addr(host_bid * stride, count * stride);
            error!(
                leaf = leaf_idx,
                dst_bid,
                count,
                block_bytes = stride,
                blocks_per_page = self.blocks_per_page.get(leaf_idx).copied().unwrap_or(0),
                dst = format_args!("{dst:#x}"),
                len,
                allocation_room = format_args!("{room:?}"),
                one_allocation = room.is_some_and(|room| room >= len),
                host_ptr = format_args!("{host_ptr:#x}"),
                host_chunk_offset = self.host.offset_in_chunk(host_ptr),
                host_chunk_room = self.host.room_from(host_bid * stride),
                "coalesced onload copy"
            );
        }

        gate.wait(&all_streams);

        // A run is contiguous on both sides, so each distinct unit's `count`
        // blocks are one span of `count * unit.bytes` at the unit's stride.
        let mut unit_offset = 0usize;
        for ((unit, device), unit_buf) in leaf
            .distinct()
            .iter()
            .zip(devices.iter())
            .zip(leaf_bufs.iter())
        {
            let stream = &device.onload[lane_idx];
            let host_ptr = self
                .host
                .addr(host_bid * stride + unit_offset, count * unit.bytes);
            gpu::memcpy_htod_async(
                stream,
                unit_buf,
                unit.block_offset(dst_bid) as u64,
                host_ptr,
                count * unit.bytes,
            );
            unit_offset += unit.bytes;
        }
        let shards = leaf.distinct().len();
        for device in &devices[..shards] {
            gpu::sync_stream(&device.onload[lane_idx]);
        }
        if shards == leaf.units.len() {
            return;
        }
        for (i, ((peer_unit, peer_device), peer_buf)) in leaf
            .units
            .iter()
            .zip(devices.iter())
            .zip(leaf_bufs.iter())
            .enumerate()
        {
            if i < shards {
                continue;
            }
            let (src_unit, src_buf) = (&leaf.units[i % shards], &leaf_bufs[i % shards]);
            gpu::memcpy_peer_async(
                &peer_device.onload[lane_idx],
                peer_buf,
                peer_unit.block_offset(dst_bid) as u64,
                src_buf,
                src_unit.block_offset(dst_bid) as u64,
                count * peer_unit.bytes,
            );
        }
        for peer_device in &devices[shards..] {
            gpu::sync_stream(&peer_device.onload[lane_idx]);
        }
    }

    /// D2H of device `src_bid` -> host `host_bid` for `replica_idx`, then
    /// **blocks the calling (lane) thread** until the copies land — no events,
    /// no polling. Called on the offload lane thread, so it keeps exactly one
    /// D2H in flight per offload stream (memcpy; sync; memcpy; sync ...). That
    /// idles the D2H engine between copies, so the connector's offload never
    /// monopolizes it against the forward pass's own D2H, and it drops the
    /// event-bundle machinery for the offload path.
    pub fn d2h_sync(
        &self,
        replica_idx: usize,
        leaf_idx: usize,
        host_bid: usize,
        src_bid: usize,
        gate: &ComputeGate,
    ) {
        let leaf = &self.replicas[replica_idx][leaf_idx];
        let leaf_bufs = &self.unit_buffers[replica_idx][leaf_idx];
        let devices = &self.devices[replica_idx];
        let stride = self.bytes_per_leaf[leaf_idx];

        let all_streams = devices
            .iter()
            .map(|device| &device.offload)
            .collect::<Vec<_>>();
        gate.wait(&all_streams);

        // `spans` covers the distinct units alone, so a replicated leaf reads
        // the block from one device and a mirrored one from one DCP group.
        for ((span, device), unit_buf) in leaf
            .spans(stride, host_bid, src_bid)
            .zip(devices.iter())
            .zip(leaf_bufs.iter())
        {
            let host_ptr = self.host.addr(span.host_offset, span.len);

            gpu::memcpy_dtoh_async(
                &device.offload,
                host_ptr,
                unit_buf,
                span.dev_offset as u64,
                span.len,
            );
        }

        for device in devices.iter() {
            gpu::sync_stream(&device.offload);
        }
    }

    /// The host address of `host_bid`'s whole row, padding included: the span
    /// the disk tier reads and writes.
    pub fn host_ptr(&self, leaf_idx: usize, host_bid: usize) -> usize {
        let bytes = self.bytes_per_leaf[leaf_idx];
        self.host.addr(host_bid * bytes, bytes)
    }

    /// The bytes of one `leaf_idx` block an H2D or D2H moves, without the host
    /// row's padding.
    #[must_use]
    pub fn logical_row_bytes(&self, leaf_idx: usize) -> usize {
        self.replicas[0][leaf_idx].logical_row_bytes()
    }
}

impl Drop for CopyEngine {
    fn drop(&mut self) {
        // Drain in-flight copies before MAX frees the pinned host buffer and
        // before the pooled events, borrowed device buffers, streams and
        // devices release their driver handles.
        for replica_devices in &self.devices {
            for device in replica_devices {
                for stream in &device.onload {
                    gpu::sync_stream(stream);
                }
                gpu::sync_stream(&device.offload);
            }
        }
        // The pooled events go first, while the devices they belong to are
        // still open; the fields then drop in declaration order.
        drop(std::mem::take(
            &mut *self
                .gate_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        ));
        // We neither registered nor own the host buffer: MAX's DeviceContext
        // fast pinned allocator page-locked it and unregisters + frees it, so
        // there is nothing to unregister here.
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex, atomic::AtomicBool};

    use super::{
        ComputeGate, DEFAULT_MAX_RUN_BYTES, LeafMem, Unit, UnitSpan, run_blocks_capped,
        run_coalesces,
    };

    fn unit(ptr: usize, bytes: usize) -> Unit {
        Unit {
            device_id: 0,
            ptr,
            bytes,
            len: 64 * bytes,
        }
    }

    #[test]
    fn a_run_coalesces_only_when_the_row_is_unpadded_and_single_unit() {
        let leaf = |units: Vec<Unit>, shards: usize| LeafMem { units, shards };
        // Unpadded and replicated: the host stride is the block's own bytes, so
        // consecutive blocks are one contiguous span on both sides.
        let unpadded = leaf(vec![unit(0, 13056)], 1);
        assert!(run_coalesces(&unpadded, 13056));
        // Padded: the host row is 16384 but the device block is 13056, so the
        // host side steps by more than the copy and the run stays per block.
        assert!(!run_coalesces(&unpadded, 16384));
        // Sharded: units interleave within the row, so no run is contiguous.
        let sharded = leaf(vec![unit(0, 64), unit(0, 64)], 2);
        assert!(!run_coalesces(&sharded, sharded.logical_row_bytes()));
    }

    #[test]
    fn the_byte_cap_keeps_a_huge_page_a_single_block_a_copy() {
        // The c16 serve died on one 22,364,160-byte H2D: a huge page of the
        // device arena, seven 3,194,880-byte blocks, every one of them inside
        // the range the driver reported. The byte cap is what splits it: one
        // block a copy, whatever range the driver allows.
        const BLOCK: usize = 3_194_880;
        assert_eq!(run_blocks_capped(0, DEFAULT_MAX_RUN_BYTES, BLOCK, None), 1);
        assert_eq!(
            run_blocks_capped(0, DEFAULT_MAX_RUN_BYTES, BLOCK, Some(7)),
            1,
            "the driver's seven blocks must not become a seven-block copy"
        );
        // `0` lifts a cap, so only the other bound applies.
        assert_eq!(run_blocks_capped(0, 0, BLOCK, Some(7)), 7);
        assert_eq!(run_blocks_capped(0, 0, BLOCK, None), usize::MAX);
        // The block cap binds on its own, and the byte cap rounds down but
        // never refuses the block a run starts with.
        assert_eq!(run_blocks_capped(3, 0, 64, None), 3);
        assert_eq!(run_blocks_capped(0, 100, 64, None), 1);
    }

    #[test]
    fn a_gate_dropped_before_any_lane_arms_it_hands_nothing_back() {
        // A deferred gate records nothing until a lane picks the job up. A job
        // no lane picks up drops with slots but no events, and the drop must
        // hand back nothing rather than refuse the lengths.
        let pool = Arc::new(Mutex::new(vec![Vec::new()]));
        let gate = ComputeGate {
            events: Mutex::new(Vec::new()),
            slots: vec![0],
            devs: Vec::new(),
            armed: AtomicBool::new(false),
            pool: Arc::clone(&pool),
        };
        drop(gate);
        let pool = pool.lock().expect("a test pool");
        assert!(
            pool[0].is_empty(),
            "nothing was recorded, so nothing returns"
        );
    }

    #[test]
    fn a_padded_replicated_row_keeps_the_device_stride() {
        // DSv4.1's idx_c2a: 13056 bytes padded to a 16384-byte host row. The
        // device block must step by 13056, or the H2D lands in the next block.
        let leaf = LeafMem {
            units: vec![unit(0x1000_0000, 13056), unit(0x2000_0000, 13056)],
            shards: 1,
        };
        assert_eq!(leaf.logical_row_bytes(), 13056);
        let spans: Vec<UnitSpan> = leaf.spans(16384, 3, 5).collect();
        assert_eq!(
            spans,
            vec![UnitSpan {
                host_offset: 3 * 16384,
                dev_offset: 5 * 13056,
                len: 13056,
            }]
        );
    }

    #[test]
    fn a_padded_sharded_row_packs_its_units_and_pads_the_tail() {
        let leaf = LeafMem {
            units: vec![unit(0x1000_0000, 4352), unit(0x2000_0000, 4352)],
            shards: 2,
        };
        assert_eq!(leaf.logical_row_bytes(), 8704);
        let spans: Vec<UnitSpan> = leaf.spans(12288, 2, 7).collect();
        assert_eq!(
            spans,
            vec![
                UnitSpan {
                    host_offset: 2 * 12288,
                    dev_offset: 7 * 4352,
                    len: 4352,
                },
                UnitSpan {
                    host_offset: 2 * 12288 + 4352,
                    dev_offset: 7 * 4352,
                    len: 4352,
                },
            ]
        );
    }

    #[test]
    fn an_unpadded_row_is_unchanged() {
        let leaf = LeafMem {
            units: vec![unit(0x1000_0000, 8192)],
            shards: 1,
        };
        let spans: Vec<UnitSpan> = leaf.spans(8192, 4, 4).collect();
        assert_eq!(
            spans,
            vec![UnitSpan {
                host_offset: 4 * 8192,
                dev_offset: 4 * 8192,
                len: 8192,
            }]
        );
    }

    #[test]
    fn a_row_its_units_overflow_is_refused() {
        let sharded = LeafMem::sharded(vec![unit(0, 4096), unit(0, 4096)]);
        sharded.check_row(0, 8192).expect("an exact fit is fine");
        sharded.check_row(0, 12288).expect("padding is fine");
        let err = sharded.check_row(1, 4096).unwrap_err().to_string();
        assert!(err.contains("leaf 1"), "{err}");

        let mismatched = LeafMem::replicated(vec![unit(0, 4096), unit(0, 2048)]);
        assert!(mismatched.check_row(0, 4096).is_err());

        let empty = LeafMem::sharded(Vec::new());
        assert!(empty.check_row(0, 4096).is_err());

        // Three units cannot mirror two shards.
        let ragged = LeafMem {
            units: vec![unit(0, 4096); 3],
            shards: 2,
        };
        assert!(ragged.check_row(0, 8192).is_err());

        let short = LeafMem::replicated(vec![
            unit(0, 4096),
            Unit {
                len: 2048,
                ..unit(0, 4096)
            },
        ]);
        let err = short.check_row(2, 4096).unwrap_err().to_string();
        assert!(err.contains("cannot hold one block"), "{err}");
    }

    #[test]
    fn a_mirrored_row_moves_through_its_first_group_only() {
        // TP4 x DCP2: two groups of two ranks, each group a copy of the
        // block. The host row holds one group's two slices; the second
        // group's units mirror the first's.
        let leaf = LeafMem {
            units: vec![
                unit(0x1000_0000, 4096),
                unit(0x2000_0000, 4096),
                unit(0x3000_0000, 4096),
                unit(0x4000_0000, 4096),
            ],
            shards: 2,
        };
        leaf.check_row(0, 8192).expect("one group fills the row");
        assert!(leaf.check_row(0, 4096).is_err());
        assert_eq!(leaf.logical_row_bytes(), 8192);
        let spans: Vec<UnitSpan> = leaf.spans(8192, 1, 3).collect();
        assert_eq!(
            spans,
            vec![
                UnitSpan {
                    host_offset: 8192,
                    dev_offset: 3 * 4096,
                    len: 4096,
                },
                UnitSpan {
                    host_offset: 8192 + 4096,
                    dev_offset: 3 * 4096,
                    len: 4096,
                },
            ]
        );
    }
}
