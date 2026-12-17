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
//! The host and disk KV tier (`--host-offload-max-gb`), in virtual time.
//!
//! The engine serves the tier through `engine_kv::LeafTier` over
//! `engine_host_tier::HostTierStore`, whose connector holds pinned host
//! blocks and a disk last level and DMAs between them and the arenas. The
//! simulator keeps everything the scheduler sees: the pool's tier planning
//! (lookups, load and save plans, the cordon, the `Loading` state) and the
//! `LeafTier` seam are the engine's own. Only the byte-moving store below the
//! seam is simulated: [`SimTierStore`] keeps the connector's residency (one
//! pool of host blocks and a disk level, keyed by leaf and chain key and
//! shared by every replica, each evicting its least recently used block) and
//! prices each transfer by its bytes over the links of
//! `step_time.host_tier`.
//!
//! What the connector does, the store does the same way:
//!
//! - a lookup counts a block once its save has landed, on either level;
//! - a load is all or nothing; a disk hit is read into a host block first,
//!   and a load the host pool cannot fit for its in-flight transfers fails;
//! - a save skips a block the tier already holds, drops one it has no room
//!   for, and writes through to disk once its copy has landed: the disk
//!   block is reserved as the write starts (or the write is declined), and
//!   the host block stays pinned until it lands;
//! - a touch refreshes a released request's blocks on both levels, each
//!   leaf in its own recency order.

use std::{
    collections::{BTreeSet, BinaryHeap, HashMap},
    sync::{Arc, Mutex, MutexGuard, atomic::Ordering},
};

use engine_host_tier::LeafRecency;
use engine_kv::{
    DkvSource, FabricLayout, HandleState, LeafStore, LeafTier, PostFailure, RungSaves, StoreHandle,
    TierBackend, TierCompletion, TouchSources,
    leaf_tier::TierClock,
    pool::{LeafId, LoadId, LoadPlan, ReqId, SaveItem, TierPresence, TierQuery, TouchItem},
};
use serde::Deserialize;

use crate::{model::Link, transfer::Now};

/// The links a tier transfer moves over. Each runs one batch at a time.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct TierLinks {
    /// Host to device, a link per device: an onload.
    pub(crate) h2d: Link,
    /// Device to host, a link per device: an offload.
    pub(crate) d2h: Link,
    /// The disk level's reads, one for the node.
    pub(crate) disk_read: Link,
    /// The disk level's writes, one for the node.
    pub(crate) disk_write: Link,
}

impl Default for TierLinks {
    /// B200 over `PCIe` 5: the host tier moved 10.77 GiB in 55.5 ms over four
    /// GPUs in the 2026-09 dKV and host-tier A/B on llama3.1-8B, ~48 GiB/s a
    /// GPU each way. The disk: 27 GB/s from eight streams of `O_DIRECT` on
    /// that node's `NVMe`. Placeholders until the tier's own transfers are
    /// measured on B200.
    fn default() -> Self {
        let pcie = Link {
            fixed_us: 20.0,
            gib_per_s: 48.0,
        };
        let disk = Link {
            fixed_us: 100.0,
            gib_per_s: 25.0,
        };
        Self {
            h2d: pcie,
            d2h: pcie,
            disk_read: disk,
            disk_write: disk,
        }
    }
}

impl TierLinks {
    pub(crate) fn validate(&self, name: &str) -> Result<(), String> {
        self.h2d.validate(&format!("{name}.h2d"))?;
        self.d2h.validate(&format!("{name}.d2h"))?;
        self.disk_read.validate(&format!("{name}.disk_read"))?;
        self.disk_write.validate(&format!("{name}.disk_write"))
    }
}

/// What a run moved through the tier.
#[derive(Clone, Copy, Debug, Default)]
pub struct TierStats {
    /// Loads that ended, one per load plan however many leaves it spans, and
    /// those that failed: a leaf the store refused fails its whole plan.
    pub loads: u64,
    pub failed_loads: u64,
    /// Bytes onloaded host to device, summed over the devices.
    pub onload_bytes: u64,
    /// Bytes offloaded device to host, summed over the devices.
    pub offload_bytes: u64,
    /// Bytes the disk level read and wrote.
    pub disk_read_bytes: u64,
    pub disk_write_bytes: u64,
    /// Blocks a save had no host room for.
    pub dropped_saves: u64,
}

/// One request's loads from the tier.
#[derive(Clone, Copy, Debug, Default)]
pub struct RequestTier {
    /// Prompt tokens its landed loads covered.
    pub tokens: usize,
    /// Loads it waited on, and nanoseconds from each one's start to the
    /// poll that saw it end, summed.
    pub loads: u32,
    pub wait_ns: u64,
}

/// A block of one leaf, by the pool's chain key.
type Key = (u16, u64);

#[derive(Debug)]
struct Block {
    bytes: u64,
    stamp: u64,
    /// In-flight transfers that read or write it: never evicted while pinned.
    pins: u32,
    /// Its bytes have landed: a lookup sees it.
    committed: bool,
}

/// One level of the tier: blocks up to `cap` bytes, the least recently used
/// unpinned one evicted to make room.
#[derive(Debug, Default)]
struct Level {
    blocks: HashMap<Key, Block>,
    /// Every block by `(stamp, key)`: blocks may share a stamp.
    by_stamp: BTreeSet<(u64, Key)>,
    used: u64,
    cap: u64,
}

impl Level {
    fn new(cap: u64) -> Self {
        Self {
            cap,
            ..Self::default()
        }
    }

    fn has(&self, key: Key) -> bool {
        self.blocks.get(&key).is_some_and(|b| b.committed)
    }

    fn touch(&mut self, key: Key, stamp: u64) {
        if let Some(block) = self.blocks.get_mut(&key) {
            self.by_stamp.remove(&(block.stamp, key));
            block.stamp = stamp;
            self.by_stamp.insert((stamp, key));
        }
    }

    fn pin(&mut self, key: Key) {
        if let Some(block) = self.blocks.get_mut(&key) {
            block.pins += 1;
        }
    }

    fn unpin(&mut self, key: Key) {
        if let Some(block) = self.blocks.get_mut(&key) {
            block.pins = block.pins.saturating_sub(1);
        }
    }

    /// A pinned, uncommitted block for `key`, evicting the least recently
    /// used unpinned blocks to make room; `false` when they do not make
    /// enough.
    fn alloc(&mut self, key: Key, bytes: u64, stamp: u64) -> bool {
        // A block already here, landed or not, is not allocated twice.
        if bytes > self.cap || self.blocks.contains_key(&key) {
            return false;
        }
        while self.used + bytes > self.cap {
            let Some(&(old, victim)) = (self.by_stamp.iter())
                .find(|(_, key)| self.blocks.get(key).is_some_and(|b| b.pins == 0))
            else {
                return false;
            };
            self.by_stamp.remove(&(old, victim));
            let gone = self.blocks.remove(&victim).expect("indexed");
            self.used -= gone.bytes;
        }
        self.used += bytes;
        self.blocks.insert(
            key,
            Block {
                bytes,
                stamp,
                pins: 1,
                committed: false,
            },
        );
        self.by_stamp.insert((stamp, key));
        true
    }

    /// Drops an uncommitted block whose transfer was abandoned.
    fn free(&mut self, key: Key) {
        if let Some(block) = self.blocks.remove(&key) {
            self.by_stamp.remove(&(block.stamp, key));
            self.used -= block.bytes;
        }
    }

    /// Its bytes have landed: a lookup sees it. It stays pinned.
    fn publish(&mut self, key: Key) {
        if let Some(block) = self.blocks.get_mut(&key) {
            block.committed = true;
        }
    }

    /// Publishes it and drops the pin of the transfer that filled it.
    fn commit(&mut self, key: Key) {
        self.publish(key);
        self.unpin(key);
    }

    fn clear(&mut self) {
        self.blocks.clear();
        self.by_stamp.clear();
        self.used = 0;
    }
}

/// Something the store does once the clock reaches it.
#[derive(Debug, PartialEq, Eq)]
enum Work {
    /// A save's copy to the host landed: its blocks publish, then start
    /// their write-through.
    Saved { blocks: Vec<(Key, u64)> },
    /// The disk write of these blocks landed: they publish on disk and
    /// release their host blocks.
    Written { blocks: Vec<(Key, u64)> },
    /// A load's copies landed: its host blocks unpin, the ones it read from
    /// disk commit.
    Loaded { host: Vec<Key>, promoted: Vec<Key> },
}

/// Work due at `at`, in the order it was queued among equal times.
#[derive(Debug, PartialEq, Eq)]
struct Due {
    at: u64,
    seq: u64,
    work: Work,
}

impl Ord for Due {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // The earliest first, out of a max-heap.
        (other.at, other.seq).cmp(&(self.at, self.seq))
    }
}

impl PartialOrd for Due {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

struct State {
    host: Level,
    disk: Option<Level>,
    /// When each device's host-to-device and device-to-host links, and the
    /// disk's read and write links, are free again.
    h2d_free: Vec<u64>,
    d2h_free: Vec<u64>,
    disk_read_free: u64,
    disk_write_free: u64,
    due: BinaryHeap<Due>,
    seq: u64,
    stamp: u64,
    stats: TierStats,
}

/// The connector below `LeafTier`: see the module documentation.
pub(crate) struct SimTierStore {
    now: Now,
    links: TierLinks,
    /// Per pool leaf: bytes of one page on one device, and on the host for a
    /// whole replica (every device's shard, a replicated leaf's once).
    device_bytes: Vec<u64>,
    host_bytes: Vec<u64>,
    devices_per_replica: usize,
    /// Per pool leaf: the order a touch refreshes its blocks in.
    recency: Vec<Option<LeafRecency>>,
    state: Mutex<State>,
}

impl SimTierStore {
    /// A tier of `host_bytes` of host blocks over a disk level of
    /// `disk_bytes` (`None`: no disk level), for the cache `layout` lays out
    /// on `devices` devices in `replicas` replicas.
    pub(crate) fn new(
        now: Now,
        links: TierLinks,
        layout: &FabricLayout,
        (devices, replicas): (usize, usize),
        host_bytes: u64,
        disk_bytes: Option<u64>,
    ) -> Self {
        let per = (devices / replicas.max(1)).max(1);
        let device_bytes: Vec<u64> = layout.leaves.iter().map(|l| l.page_bytes).collect();
        let host: Vec<u64> = (layout.leaves.iter())
            .map(|l| {
                if l.replicated_across_tp {
                    l.page_bytes
                } else {
                    l.page_bytes * per as u64
                }
            })
            .collect();
        Self::with_blocks(
            now,
            links,
            (device_bytes, host, engine_host_tier::leaf_recency(layout)),
            (devices, per),
            host_bytes,
            disk_bytes,
        )
    }

    /// The store over leaves whose blocks take `device_bytes` on a device
    /// and `host_bytes` on the host and refresh in `recency` order, for
    /// `devices` devices of `per` a replica.
    fn with_blocks(
        now: Now,
        links: TierLinks,
        (device_bytes, host_bytes, recency): (Vec<u64>, Vec<u64>, Vec<Option<LeafRecency>>),
        (devices, per): (usize, usize),
        host_cap: u64,
        disk_cap: Option<u64>,
    ) -> Self {
        Self {
            now,
            links,
            device_bytes,
            host_bytes,
            devices_per_replica: per,
            recency,
            state: Mutex::new(State {
                host: Level::new(host_cap),
                disk: disk_cap.map(Level::new),
                h2d_free: vec![0; devices.max(1)],
                d2h_free: vec![0; devices.max(1)],
                disk_read_free: 0,
                disk_write_free: 0,
                due: BinaryHeap::new(),
                seq: 0,
                stamp: 0,
                stats: TierStats::default(),
            }),
        }
    }

    pub(crate) fn stats(&self) -> TierStats {
        self.state().stats
    }

    fn now(&self) -> u64 {
        self.now.load(Ordering::Relaxed)
    }

    /// The state with every transfer due by now applied, in order: what the
    /// connector's `reclaim` drains before it answers.
    fn state(&self) -> MutexGuard<'_, State> {
        let mut state = self.state.lock().expect("tier state");
        let now = self.now();
        while state.due.peek().is_some_and(|d| d.at <= now) {
            let Due { at, work, .. } = state.due.pop().expect("peeked");
            self.apply(&mut state, at, work);
        }
        state
    }

    fn apply(&self, state: &mut State, at: u64, work: Work) {
        match work {
            Work::Saved { blocks } => {
                // The write-through reserves its disk block as it starts and
                // reads the host block until it lands, so that block stays
                // pinned. A write the disk declines (it holds the block, or
                // has no unpinned room) releases the host block at once.
                let mut written = Vec::new();
                for (key, bytes) in blocks {
                    state.stamp += 1;
                    let stamp = state.stamp;
                    let accepted =
                        (state.disk.as_mut()).is_some_and(|disk| disk.alloc(key, bytes, stamp));
                    if accepted {
                        state.host.publish(key);
                        written.push((key, bytes));
                    } else {
                        state.host.commit(key);
                    }
                }
                if !written.is_empty() {
                    let bytes = written.iter().map(|(_, b)| b).sum();
                    let start = at.max(state.disk_write_free);
                    let done = start + self.links.disk_write.ns(bytes);
                    state.disk_write_free = done;
                    state.stats.disk_write_bytes += bytes;
                    queue(state, done, Work::Written { blocks: written });
                }
            }
            Work::Written { blocks } => {
                let disk = state.disk.as_mut().expect("written to a disk level");
                for &(key, _) in &blocks {
                    disk.commit(key);
                }
                for (key, _) in blocks {
                    state.host.unpin(key);
                }
            }
            Work::Loaded { host, promoted } => {
                for key in host {
                    state.host.unpin(key);
                }
                for key in promoted {
                    state.host.commit(key);
                    if let Some(disk) = state.disk.as_mut() {
                        disk.unpin(key);
                    }
                }
            }
        }
    }

    /// The devices of `replica`.
    fn devices(&self, replica: u32) -> std::ops::Range<usize> {
        let first = replica as usize * self.devices_per_replica;
        first..first + self.devices_per_replica
    }

    /// When a batch of `bytes` a device, ready at `ready`, has crossed every
    /// device link of `replica`.
    fn over_devices(
        free: &mut [u64],
        devices: std::ops::Range<usize>,
        ready: u64,
        link: &Link,
        bytes: u64,
    ) -> u64 {
        let mut done = ready;
        for d in devices {
            let end = free[d].max(ready) + link.ns(bytes);
            free[d] = end;
            done = done.max(end);
        }
        done
    }

    fn handle(&self, done: u64) -> Box<dyn StoreHandle> {
        Box::new(SimHandle {
            now: Arc::clone(&self.now),
            done,
        })
    }
}

/// `hashes` in the order a leaf of `recency` refreshes them, each becoming
/// the most recently used: `kv_tier_connector`'s `touch_order`. A full
/// sequence goes tail first, so its shared head is evicted last; a window
/// refreshes only its last blocks; a recurrent leaf goes in order, so its
/// latest state is evicted last.
fn touch_order(recency: LeafRecency, hashes: &[u64]) -> Vec<u64> {
    match recency {
        LeafRecency::FullSequence => hashes.iter().rev().copied().collect(),
        LeafRecency::SlidingWindow { blocks } => {
            hashes[hashes.len().saturating_sub(blocks)..].to_vec()
        }
        LeafRecency::Recurrent => hashes.to_vec(),
    }
}

fn queue(state: &mut State, at: u64, work: Work) {
    state.seq += 1;
    let seq = state.seq;
    state.due.push(Due { at, seq, work });
}

impl LeafStore for SimTierStore {
    fn rung_saves(&self) -> RungSaves {
        RungSaves::Every
    }

    fn lookup(&self, _replica: u32, leaf: LeafId, hashes: &[u64]) -> Option<Vec<bool>> {
        let state = self.state();
        let l = leaf.0;
        Some(
            (hashes.iter())
                .map(|&h| {
                    state.host.has((l, h)) || state.disk.as_ref().is_some_and(|d| d.has((l, h)))
                })
                .collect(),
        )
    }

    fn post_load(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        _dst: &[u32],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        let now = self.now();
        let mut state = self.state();
        let state = &mut *state;
        let refuse = |reason: &str| {
            Err(PostFailure {
                reason: reason.to_owned(),
                posted: 0,
                in_flight: None,
            })
        };
        let l = leaf.0;
        if !(hashes.iter())
            .all(|&h| state.host.has((l, h)) || state.disk.as_ref().is_some_and(|d| d.has((l, h))))
        {
            return refuse("a block is resident on neither level any more");
        }
        let bytes = self.host_bytes[usize::from(l)];
        let (mut host, mut promoted, mut saving) = (Vec::new(), Vec::new(), Vec::new());
        for &h in hashes {
            if state.host.has((l, h)) {
                state.host.pin((l, h));
                host.push((l, h));
            } else if state.host.blocks.contains_key(&(l, h)) {
                // On disk, and a save of it to the host is still in flight:
                // the disk read lands in that block, which the save already
                // holds, so it is pinned rather than allocated a second time.
                state.host.pin((l, h));
                saving.push((l, h));
            } else {
                promoted.push((l, h));
            }
        }
        // The disk reads land in fresh host blocks, allocated once every host
        // hit is pinned, so they cannot evict a block this load needs.
        for (i, &key) in promoted.iter().enumerate() {
            state.stamp += 1;
            if !state.host.alloc(key, bytes, state.stamp) {
                for &k in host.iter().chain(&saving) {
                    state.host.unpin(k);
                }
                for &k in &promoted[..i] {
                    state.host.free(k);
                }
                return refuse("the host pool is saturated by in-flight transfers");
            }
        }
        promoted.extend(saving);
        state.stamp += 1;
        let stamp = state.stamp;
        for &key in &host {
            state.host.touch(key, stamp);
        }
        let mut ready = now;
        if let Some(disk) = state.disk.as_mut()
            && !promoted.is_empty()
        {
            for &key in &promoted {
                disk.pin(key);
                disk.touch(key, stamp);
            }
            let read = bytes * promoted.len() as u64;
            ready = state.disk_read_free.max(now) + self.links.disk_read.ns(read);
            state.disk_read_free = ready;
            state.stats.disk_read_bytes += read;
        }
        let per_device = self.device_bytes[usize::from(l)] * hashes.len() as u64;
        let done = Self::over_devices(
            &mut state.h2d_free,
            self.devices(replica),
            ready,
            &self.links.h2d,
            per_device,
        );
        state.stats.onload_bytes += per_device * self.devices_per_replica as u64;
        queue(state, done, Work::Loaded { host, promoted });
        Ok(self.handle(done))
    }

    fn post_save(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        _src: &[u32],
        // One host region holds every block, so no placement is kept.
        _placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        let now = self.now();
        let mut state = self.state();
        let state = &mut *state;
        let l = leaf.0;
        let bytes = self.host_bytes[usize::from(l)];
        let (mut taken, mut held, mut dropped) = (Vec::new(), 0, 0);
        for &h in hashes {
            state.stamp += 1;
            let stamp = state.stamp;
            if state.host.blocks.contains_key(&(l, h)) {
                state.host.touch((l, h), stamp);
                held += 1;
            } else if state.host.alloc((l, h), bytes, stamp) {
                taken.push(((l, h), bytes));
            } else {
                dropped += 1;
            }
        }
        let per_device = self.device_bytes[usize::from(l)] * taken.len() as u64;
        let done = if taken.is_empty() {
            now
        } else {
            Self::over_devices(
                &mut state.d2h_free,
                self.devices(replica),
                now,
                &self.links.d2h,
                per_device,
            )
        };
        state.stats.offload_bytes += per_device * self.devices_per_replica as u64;
        state.stats.dropped_saves += dropped;
        let took = taken.len();
        if took > 0 {
            queue(state, done, Work::Saved { blocks: taken });
        }
        if dropped == 0 {
            return Ok(self.handle(done));
        }
        Err(PostFailure {
            reason: format!(
                "the host tier dropped {dropped} of {} save blocks (took {took}, already held \
                 {held})",
                hashes.len()
            ),
            posted: 0,
            in_flight: (took > 0).then(|| self.handle(done)),
        })
    }

    fn touch(&self, _replica: u32, _leaf: LeafId, hashes: &[u64], _sources: &[Arc<DkvSource>]) {
        let mut state = self.state();
        let state = &mut *state;
        // Leaf by leaf, each in its own order, on both levels: the
        // connector's `touch_plan` applied by `touch_run`.
        for (leaf, recency) in self.recency.iter().enumerate() {
            let Some(recency) = *recency else {
                continue;
            };
            let l = u16::try_from(leaf).expect("a leaf index");
            for h in touch_order(recency, hashes) {
                state.stamp += 1;
                let stamp = state.stamp;
                state.host.touch((l, h), stamp);
                if let Some(disk) = state.disk.as_mut() {
                    disk.touch((l, h), stamp);
                }
            }
        }
    }

    fn touch_refreshes_every_leaf(&self) -> bool {
        true
    }

    fn reset_prefix_cache(&self) {
        let mut state = self.state();
        state.host.clear();
        if let Some(disk) = state.disk.as_mut() {
            disk.clear();
        }
    }
}

/// Landed once the virtual clock reaches `done`.
struct SimHandle {
    now: Now,
    done: u64,
}

impl StoreHandle for SimHandle {
    fn poll(&mut self) -> HandleState {
        if self.now.load(Ordering::Relaxed) >= self.done {
            HandleState::Landed
        } else {
            HandleState::Pending
        }
    }
}

/// A load in flight: its request, when it started (virtual ns), its tokens.
type Started = (ReqId, u64, usize);

/// The engine's `LeafTier` over [`SimTierStore`], which also notes each
/// request's loads for the report: what it loaded and how long it waited.
pub(crate) struct SimTier {
    inner: LeafTier<SimTierStore>,
    now: Now,
    /// Prompt tokens a page covers.
    page_tokens: usize,
    started: Mutex<HashMap<(u32, LoadId), Started>>,
    requests: Mutex<HashMap<u64, RequestTier>>,
    /// Load plans that ended, and those that failed.
    loads: Mutex<(u64, u64)>,
}

impl SimTier {
    /// `clock` is the run's virtual clock as an `Instant`, which the
    /// `LeafTier` ages its prefetched lookups and save holds on.
    pub(crate) fn new(
        store: SimTierStore,
        served: Vec<bool>,
        page_tokens: usize,
        clock: TierClock,
    ) -> Self {
        let now = Arc::clone(&store.now);
        Self {
            inner: LeafTier::new(store, served).with_clock(clock),
            now,
            page_tokens,
            started: Mutex::default(),
            requests: Mutex::default(),
            loads: Mutex::default(),
        }
    }

    pub(crate) fn stats(&self) -> TierStats {
        let (loads, failed_loads) = *self.loads.lock().expect("tier load counts");
        TierStats {
            loads,
            failed_loads,
            ..self.inner.store().stats()
        }
    }

    /// What request `id` has loaded from the tier so far.
    pub(crate) fn request(&self, id: u64) -> RequestTier {
        (self.requests.lock().expect("tier requests"))
            .get(&id)
            .copied()
            .unwrap_or_default()
    }

    /// Takes what request `id` loaded from the tier.
    pub(crate) fn take_request(&self, id: u64) -> RequestTier {
        (self.requests.lock().expect("tier requests"))
            .remove(&id)
            .unwrap_or_default()
    }
}

impl TierBackend for SimTier {
    fn rung_saves(&self) -> RungSaves {
        self.inner.rung_saves()
    }

    fn lookup(&self, replica: u32, query: &TierQuery) -> TierPresence {
        self.inner.lookup(replica, query)
    }

    fn lookup_hinted(&self, replica: u32, query: &TierQuery, hint: Option<&[u8]>) -> TierPresence {
        self.inner.lookup_hinted(replica, query, hint)
    }

    fn prefetch(&self, replica: u32, req: ReqId, query: &TierQuery, hint: Option<&[u8]>) {
        self.inner.prefetch(replica, req, query, hint);
    }

    fn lookup_for(
        &self,
        replica: u32,
        req: ReqId,
        query: &TierQuery,
        hint: Option<&[u8]>,
    ) -> TierPresence {
        self.inner.lookup_for(replica, req, query, hint)
    }

    fn prefetched_hit_pages(
        &self,
        replica: u32,
        req: ReqId,
        keys: &[engine_core::PageKey],
    ) -> Option<u32> {
        self.inner.prefetched_hit_pages(replica, req, keys)
    }

    fn prefetch_ready(&self, replica: u32, req: ReqId) -> bool {
        self.inner.prefetch_ready(replica, req)
    }

    fn prefetch_stale(&self, replica: u32, req: ReqId) -> bool {
        self.inner.prefetch_stale(replica, req)
    }

    fn pending_prefetch_lookups(&self, replica: u32) -> usize {
        self.inner.pending_prefetch_lookups(replica)
    }

    fn set_lookup_bound(&self, bound: usize) {
        self.inner.set_lookup_bound(bound);
    }

    fn forget_prefetch(&self, req: ReqId) {
        self.inner.forget_prefetch(req);
    }

    fn start_load(&self, replica: u32, plan: &LoadPlan) {
        self.start_load_hinted(replica, plan, None);
    }

    fn start_load_hinted(&self, replica: u32, plan: &LoadPlan, hint: Option<&[u8]>) {
        let mut pages: Vec<u32> = plan.items.iter().map(|it| it.page_index).collect();
        pages.sort_unstable();
        pages.dedup();
        (self.started.lock().expect("tier loads")).insert(
            (replica, plan.id),
            (
                plan.req,
                self.now.load(Ordering::Relaxed),
                pages.len() * self.page_tokens,
            ),
        );
        self.inner.start_load_hinted(replica, plan, hint);
    }

    fn start_save(&self, replica: u32, item: &SaveItem) {
        self.inner.start_save(replica, item);
    }

    fn flush_saves(&self, replica: u32) {
        self.inner.flush_saves(replica);
    }

    fn poll(&self) -> Vec<TierCompletion> {
        let completions = self.inner.poll();
        let now = self.now.load(Ordering::Relaxed);
        let mut started = self.started.lock().expect("tier loads");
        let mut requests = self.requests.lock().expect("tier requests");
        let mut loads = self.loads.lock().expect("tier load counts");
        for completion in &completions {
            let TierCompletion::Load {
                replica, id, ok, ..
            } = completion
            else {
                continue;
            };
            loads.0 += 1;
            loads.1 += u64::from(!*ok);
            if let Some((req, at, tokens)) = started.remove(&(*replica, *id)) {
                let r = requests.entry(req.0).or_default();
                r.loads += 1;
                r.wait_ns += now - at;
                if *ok {
                    r.tokens += tokens;
                }
            }
        }
        completions
    }

    fn take_doomed(&self) -> Vec<(u32, LoadId)> {
        self.inner.take_doomed()
    }

    fn touch(&self, replica: u32, touch: &TouchItem, sources: &TouchSources) {
        self.inner.touch(replica, touch, sources);
    }

    fn reset_prefix_cache(&self) {
        self.inner.reset_prefix_cache();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;

    use super::*;

    const LEAF: LeafId = LeafId(0);

    /// A one-leaf store of one-byte blocks on one device: a host copy takes
    /// 1 us each way, a disk read or write 10 us, whatever its size.
    fn store(host_blocks: u64, disk_blocks: Option<u64>) -> SimTierStore {
        store_with(LeafRecency::FullSequence, 1, host_blocks, disk_blocks)
    }

    /// [`store`] with the leaf's `recency`, over `devices` replicas of one
    /// device.
    fn store_with(
        recency: LeafRecency,
        devices: usize,
        host_blocks: u64,
        disk_blocks: Option<u64>,
    ) -> SimTierStore {
        let link = |fixed_us| Link {
            fixed_us,
            gib_per_s: 1e9,
        };
        let links = TierLinks {
            h2d: link(1.0),
            d2h: link(1.0),
            disk_read: link(10.0),
            disk_write: link(10.0),
        };
        SimTierStore::with_blocks(
            Arc::new(AtomicU64::new(0)),
            links,
            (vec![1], vec![1], vec![Some(recency)]),
            (devices, 1),
            host_blocks,
            disk_blocks,
        )
    }

    fn at(s: &SimTierStore, ns: u64) {
        s.now.store(ns, Ordering::Relaxed);
    }

    fn held(s: &SimTierStore, hashes: &[u64]) -> Vec<bool> {
        s.lookup(0, LEAF, hashes).expect("an answer")
    }

    fn on_host(s: &SimTierStore, h: u64) -> bool {
        s.state().host.has((0, h))
    }

    fn on_disk(s: &SimTierStore, h: u64) -> bool {
        s.state().disk.as_ref().expect("a disk").has((0, h))
    }

    fn pins(s: &SimTierStore, h: u64) -> u32 {
        s.state().host.blocks[&(0, h)].pins
    }

    fn save(s: &SimTierStore, hashes: &[u64]) -> Result<Box<dyn StoreHandle>, PostFailure> {
        s.post_save(0, LEAF, hashes, &[], &[])
    }

    fn load(s: &SimTierStore, hashes: &[u64]) -> Result<Box<dyn StoreHandle>, PostFailure> {
        s.post_load(0, LEAF, hashes, &[])
    }

    fn posted(post: Result<Box<dyn StoreHandle>, PostFailure>) -> Box<dyn StoreHandle> {
        match post {
            Ok(handle) => handle,
            Err(failure) => panic!("refused: {}", failure.reason),
        }
    }

    fn refused(post: Result<Box<dyn StoreHandle>, PostFailure>) -> PostFailure {
        match post {
            Ok(_) => panic!("posted"),
            Err(failure) => failure,
        }
    }

    fn landed(handle: &mut dyn StoreHandle) -> bool {
        matches!(handle.poll(), HandleState::Landed)
    }

    #[test]
    fn a_lookup_misses_a_block_until_its_save_lands_then_it_writes_through() {
        let s = store(2, Some(8));
        let mut saved = posted(save(&s, &[1]));
        assert_eq!(held(&s, &[1]), [false]);
        assert!(!landed(saved.as_mut()));
        at(&s, 1_000);
        assert!(landed(saved.as_mut()));
        assert_eq!(held(&s, &[1]), [true]);
        assert!(!on_disk(&s, 1));
        // The write-through reads the host block until it lands.
        assert_eq!(pins(&s, 1), 1);
        at(&s, 11_000);
        assert!(on_disk(&s, 1));
        assert_eq!(pins(&s, 1), 0);
    }

    #[test]
    fn a_load_the_tier_cannot_serve_whole_is_refused_and_pins_nothing() {
        let s = store(1, Some(8));
        posted(save(&s, &[1]));
        at(&s, 11_000);
        // 2 evicts 1 from the host, which only the disk holds now.
        posted(save(&s, &[2]));
        at(&s, 22_000);
        assert!(on_host(&s, 2) && !on_host(&s, 1));
        // 1 needs a host block, and the only one is 2's, pinned by this load.
        let failure = refused(load(&s, &[2, 1]));
        assert!(failure.reason.contains("saturated"), "{}", failure.reason);
        assert_eq!(pins(&s, 2), 0, "the host hit is unpinned");
        assert!(!s.state().host.blocks.contains_key(&(0, 1)));
        // A block on neither level fails the load before it pins anything.
        let failure = refused(load(&s, &[2, 3]));
        assert!(failure.reason.contains("neither"), "{}", failure.reason);
        assert_eq!(pins(&s, 2), 0);
    }

    #[test]
    fn a_disk_hit_is_promoted_and_commits_on_the_host_when_its_load_lands() {
        let s = store(1, Some(8));
        posted(save(&s, &[1]));
        at(&s, 11_000);
        posted(save(&s, &[2]));
        at(&s, 22_000);
        let mut loaded = posted(load(&s, &[1]));
        // The disk read, then the onload: 10 us and 1 us.
        assert!(!on_host(&s, 1));
        assert!(!on_host(&s, 2), "evicted for the read");
        at(&s, 32_999);
        assert!(!landed(loaded.as_mut()) && !on_host(&s, 1));
        at(&s, 33_000);
        assert!(landed(loaded.as_mut()));
        assert!(on_host(&s, 1));
        assert_eq!(pins(&s, 1), 0);
        assert_eq!(
            s.state().disk.as_ref().expect("a disk").blocks[&(0, 1)].pins,
            0
        );
    }

    #[test]
    fn a_load_of_a_disk_block_whose_host_save_is_in_flight_reads_into_that_block() {
        let s = store(1, Some(8));
        posted(save(&s, &[1]));
        at(&s, 11_000);
        posted(save(&s, &[2]));
        at(&s, 22_000);
        // 1 is on disk only; a new save of it takes the host block back.
        let mut saved = posted(save(&s, &[1]));
        assert_eq!(held(&s, &[1]), [true], "the disk holds it");
        let mut loaded = posted(load(&s, &[1]));
        at(&s, 23_000);
        assert!(landed(saved.as_mut()) && !landed(loaded.as_mut()));
        assert_eq!(pins(&s, 1), 1, "the load still reads into it");
        at(&s, 33_000);
        assert!(landed(loaded.as_mut()));
        assert!(on_host(&s, 1));
        assert_eq!(pins(&s, 1), 0);
    }

    #[test]
    fn a_save_with_no_room_drops_blocks_and_returns_the_part_it_took() {
        let s = store(2, None);
        // 1 is pinned until its copy lands, so it is never the victim.
        posted(save(&s, &[1]));
        let dropped = refused(save(&s, &[2, 3]));
        assert!(
            dropped.reason.contains("dropped 1 of 2"),
            "{}",
            dropped.reason
        );
        let mut took = dropped.in_flight.expect("2 was taken");
        assert_eq!(s.stats().dropped_saves, 1);
        // Saving a block the tier holds, landed or not, takes nothing.
        assert!(save(&s, &[1, 2]).is_ok());
        // 2's copy queues behind 1's on the link.
        at(&s, 1_000);
        assert!(!landed(took.as_mut()));
        at(&s, 2_000);
        assert!(landed(took.as_mut()));
        assert_eq!(held(&s, &[1, 2, 3]), [true, true, false]);
    }

    #[test]
    fn a_touch_moves_a_block_to_the_back_of_the_eviction_order() {
        let s = store(2, None);
        posted(save(&s, &[1, 2]));
        at(&s, 1_000);
        s.touch(0, LEAF, &[1], &[]);
        posted(save(&s, &[3]));
        at(&s, 2_000);
        assert_eq!(held(&s, &[1, 2, 3]), [true, false, true]);
    }

    #[test]
    fn blocks_that_share_a_stamp_all_stay_in_the_eviction_order() {
        let s = store(3, None);
        posted(save(&s, &[1, 2, 3]));
        at(&s, 1_000);
        // A load refreshes its host hits under one stamp.
        posted(load(&s, &[1, 2]));
        at(&s, 2_000);
        for (h, t) in [(4, 3_000), (5, 4_000), (6, 5_000)] {
            posted(save(&s, &[h]));
            at(&s, t);
        }
        assert_eq!(
            held(&s, &[1, 2, 3, 4, 5, 6]),
            [false, false, false, true, true, true]
        );
    }

    #[test]
    fn a_write_through_keeps_its_host_block_until_the_disk_write_lands() {
        let s = store(1, Some(8));
        posted(save(&s, &[1]));
        at(&s, 1_000);
        // 1 is published but its disk write still reads it: no room for 2.
        assert!(refused(save(&s, &[2])).reason.contains("dropped 1 of 1"));
        at(&s, 11_000);
        assert!(save(&s, &[2]).is_ok());
    }

    #[test]
    fn a_write_through_reserves_its_disk_block_at_the_start_and_charges_only_writes_it_takes() {
        // One disk block: 1's pending write holds it, so 2's is declined.
        let s = store(2, Some(1));
        posted(save(&s, &[1]));
        at(&s, 1_000);
        posted(save(&s, &[2]));
        at(&s, 2_000);
        assert_eq!(s.stats().disk_write_bytes, 1);
        assert_eq!(pins(&s, 2), 0, "a declined write releases its host block");
        at(&s, 11_000);
        assert!(on_disk(&s, 1) && !on_disk(&s, 2));
        // A block the disk already holds is not written again.
        let s = store(1, Some(8));
        posted(save(&s, &[1]));
        at(&s, 11_000);
        posted(save(&s, &[2]));
        at(&s, 22_000);
        posted(save(&s, &[1]));
        at(&s, 23_000);
        assert_eq!(s.stats().disk_write_bytes, 2);
        assert_eq!(pins(&s, 1), 0);
    }

    #[test]
    fn two_replicas_loading_the_same_disk_block_both_land() {
        let s = store_with(LeafRecency::FullSequence, 2, 2, Some(8));
        posted(save(&s, &[1]));
        at(&s, 11_000);
        posted(save(&s, &[2, 3]));
        at(&s, 22_000);
        assert!(!on_host(&s, 1) && on_disk(&s, 1));
        let mut first = posted(s.post_load(0, LEAF, &[1], &[]));
        let mut second = posted(s.post_load(1, LEAF, &[1], &[]));
        at(&s, 43_000);
        assert!(landed(first.as_mut()) && landed(second.as_mut()));
        assert!(on_host(&s, 1));
        assert_eq!(pins(&s, 1), 0);
        assert_eq!(
            s.state().disk.as_ref().expect("a disk").blocks[&(0, 1)].pins,
            0
        );
    }

    #[test]
    fn a_window_leaf_touches_only_its_trailing_blocks() {
        let s = store_with(LeafRecency::SlidingWindow { blocks: 1 }, 1, 3, None);
        // Saved oldest first: 3, then 2, then 1.
        posted(save(&s, &[3, 2, 1]));
        at(&s, 1_000);
        // Only 3 is in the window: 2 is now the oldest. A full sequence would
        // have refreshed 3, 2, 1 in that order and left 3 the oldest.
        s.touch(0, LEAF, &[1, 2, 3], &[]);
        posted(save(&s, &[4]));
        at(&s, 2_000);
        assert_eq!(held(&s, &[1, 2, 3, 4]), [true, false, true, true]);
    }

    #[test]
    fn a_touch_refreshes_the_disk_level_too() {
        let s = store(1, Some(2));
        posted(save(&s, &[1]));
        at(&s, 11_000);
        posted(save(&s, &[2]));
        at(&s, 22_000);
        // 1 is on disk only, and the oldest there until the touch.
        s.touch(0, LEAF, &[1], &[]);
        posted(save(&s, &[3]));
        at(&s, 33_000);
        assert!(on_disk(&s, 1) && !on_disk(&s, 2) && on_disk(&s, 3));
    }
}
