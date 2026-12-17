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
//! The host/disk tier as a [`LeafStore`] (design 4.1 to 4.4).
//!
//! The pool plans; this module maps and polls. A lookup is one local probe per
//! leaf, a load is one H2D batch into the plan's pinned landing pages, a save
//! is one D2H batch per leaf per step, and each becomes a [`HostHandle`]: the
//! connector's lanes mark a plain counter as every block passes its device
//! gate, so `poll` is an atomic read and the engine thread never waits.
//!
//! The plane is shared by every replica: replicas mint identical chain keys,
//! so a block one replica offloads is a hit another reloads, and the tier
//! holds one copy.
//!
//! A released request's touch refreshes every block it held in every leaf,
//! thousands of refreshes for a long context, so the engine thread only queues
//! it: a worker thread applies it a leaf at a time and yields the plane to the
//! engine thread between leaves.

use std::{
    panic::AssertUnwindSafe,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc::{Receiver, SyncSender, TrySendError, sync_channel},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use engine_kv::{
    DkvSource, HandleState, LeafStore, PostFailure, RungSaves, StoreHandle, pool::LeafId,
};
use kv_tier_connector::{transfer::Counter, utils::BlockHash};

use crate::plane::{PlaneTransfer, TierPlane};

/// Released requests' touches queued for the worker before the store drops
/// new ones.
const TOUCH_QUEUE: usize = 256;

/// How often a full touch queue may log. The counter counts every drop.
const SKIP_LOG_INTERVAL: Duration = Duration::from_secs(10);

/// Mach's `u64` chain key as the connector's canonical block hash: the same
/// 8-byte little-endian packing MAX's ahash64-family keys get, so the key is
/// neither remapped nor repacked on its way to the host and disk tiers.
fn block_hash(key: u64) -> BlockHash {
    BlockHash::try_from(key.to_le_bytes().as_slice()).expect("a u64 packs as 8 bytes")
}

fn block_hashes(keys: &[u64]) -> Vec<BlockHash> {
    keys.iter().map(|&k| block_hash(k)).collect()
}

/// Little-page ids as the connector's device block ids: every leaf's unit
/// starts at the arena base with one block per page stride (pad included,
/// `FabricLeaf::page_bytes`), so little page `i` of any leaf is block `i`.
fn block_ids(ids: &[u32]) -> Vec<usize> {
    ids.iter().map(|&id| id as usize).collect()
}

/// One in-flight connector transfer. `poll` never blocks and never fails: the
/// connector aborts the process on a copy error, and a hash that vanished
/// between lookup and load is refused at post time instead.
struct HostHandle {
    counter: Counter,
}

impl StoreHandle for HostHandle {
    fn poll(&mut self) -> HandleState {
        if self.counter.is_complete() {
            HandleState::Landed
        } else {
            HandleState::Pending
        }
    }
}

fn refuse(reason: impl Into<String>) -> PostFailure {
    PostFailure {
        reason: reason.into(),
        posted: 0,
        in_flight: None,
    }
}

/// A posted transfer as the pool's post contract wants it: a complete post is
/// a tracked handle, a partial one is a failure whose in-flight part is still
/// tracked (its copies read or write real pages), and a post that took nothing
/// is a plain refusal. `already_held` blocks are not drops: the tier already
/// holds their bytes, so the save of each is done without a copy.
fn settle(
    posted: PlaneTransfer,
    asked: usize,
    already_held: usize,
    what: &str,
) -> Result<Box<dyn StoreHandle>, PostFailure> {
    let taken = posted.taken.min(asked);
    let dropped = asked
        .saturating_sub(taken)
        .saturating_sub(already_held.min(asked));
    if dropped == 0 {
        return Ok(Box::new(HostHandle {
            counter: posted.counter,
        }));
    }
    Err(PostFailure {
        reason: format!(
            "the host tier dropped {dropped} of {asked} {what} blocks \
             (took {taken}, already held {})",
            already_held.min(asked)
        ),
        // A host load is all-or-nothing, so a short one keeps nothing.
        posted: 0,
        in_flight: (taken > 0).then(|| {
            Box::new(HostHandle {
                counter: posted.counter,
            }) as Box<dyn StoreHandle>
        }),
    })
}

/// The plane, as the engine thread and the touch worker share it.
struct Shared<P> {
    /// One plane for every replica: `load`/`offload` reclaim host blocks on
    /// the calling thread, so the connector is behind a mutex rather than a
    /// lock-free probe like dKV's.
    plane: Mutex<P>,
    /// Callers other than the touch worker that are waiting for `plane`. The
    /// worker lets them all through before each leaf it refreshes, so none
    /// waits behind more than one leaf.
    wanted: AtomicUsize,
    /// Set as the store drops, so the worker abandons what it still holds.
    closing: AtomicBool,
}

impl<P> Shared<P> {
    /// The plane for any caller but the touch worker.
    fn lock(&self) -> MutexGuard<'_, P> {
        self.wanted.fetch_add(1, Ordering::SeqCst);
        let plane = self.plane.lock().unwrap_or_else(PoisonError::into_inner);
        self.wanted.fetch_sub(1, Ordering::SeqCst);
        plane
    }

    /// The plane for one leaf of the touch worker, once no other caller is
    /// waiting for it. Those callers are between asking and taking the lock,
    /// a short window, so this yields rather than sleeps.
    fn lock_for_touch(&self) -> MutexGuard<'_, P> {
        while self.wanted.load(Ordering::SeqCst) > 0 {
            std::thread::yield_now();
        }
        self.plane.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Applies each queued touch until the store drops.
fn touch_worker<P: TierPlane>(shared: &Shared<P>, touches: &Receiver<Vec<u64>>) {
    for keys in touches {
        let hashes = block_hashes(&keys);
        let plan = shared.lock_for_touch().touch_plan(&hashes);
        // A leaf's refreshes take one hold: a full-sequence leaf refreshes its
        // tail first, so an offload partway through a leaf would evict the
        // head the rest of the touch was about to refresh and strand the tail.
        // Leaves keep separate recency, so stopping between them leaves each
        // one's order whole.
        for (leaf, ordered) in plan.into_iter().filter(|(_, o)| !o.is_empty()) {
            if shared.closing.load(Ordering::Relaxed) {
                return;
            }
            shared.lock_for_touch().touch_leaf(leaf, &ordered);
        }
    }
}

/// The host/disk tier of the unified cache, one plane behind the
/// [`LeafStore`] seam.
///
/// `P` is the connector the store drives ([`TieredConnector`](kv_tier_connector::connector::TieredConnector)
/// outside tests, a fake inside them); the pool holds the resulting
/// `LeafTier<HostTierStore>`, never the store itself.
pub struct HostTierStore<P: TierPlane = kv_tier_connector::connector::TieredConnector> {
    shared: Arc<Shared<P>>,
    /// Released requests' chain keys, for the touch worker. Taken as the
    /// store drops, which ends the worker.
    touches: Option<SyncSender<Vec<u64>>>,
    worker: Option<JoinHandle<()>>,
    /// Touches dropped because the worker's queue was full, since boot: the
    /// host tier's twin of dKV's `touch_skipped_contended`.
    touch_skipped_queue_full: AtomicU64,
    /// When a dropped touch last logged.
    skip_logged_at: Mutex<Option<Instant>>,
    /// Connector leaf index of each pool leaf (`None`: never served, so every
    /// ask is a miss and every post a refusal).
    leaf_of: Vec<Option<usize>>,
    replicas: usize,
    /// The metrics reporter, joined before the connector shuts down.
    reporter: Mutex<Option<(Arc<AtomicBool>, JoinHandle<()>)>>,
}

impl<P: TierPlane> HostTierStore<P> {
    /// `cacheable[l]` says whether pool leaf `l` is in the tier; its connector
    /// leaf index is its rank among the cacheable leaves, the order
    /// [`crate::layout::connector_inputs`] lists them in.
    #[must_use]
    pub fn new(plane: P, cacheable: Vec<bool>, replicas: usize) -> Self {
        let mut leaf_of = Vec::with_capacity(cacheable.len());
        let mut next = 0;
        for cacheable in cacheable {
            leaf_of.push(cacheable.then_some(next));
            next += usize::from(cacheable);
        }
        let shared = Arc::new(Shared {
            plane: Mutex::new(plane),
            wanted: AtomicUsize::new(0),
            closing: AtomicBool::new(false),
        });
        let (touches, queued) = sync_channel(TOUCH_QUEUE);
        let worker = {
            let shared = Arc::clone(&shared);
            std::thread::Builder::new()
                .name("kv-host-touch".to_owned())
                .spawn(move || {
                    let applied = std::panic::catch_unwind(AssertUnwindSafe(|| {
                        touch_worker(&shared, &queued);
                    }));
                    // A panic mid-refresh leaves the pool the engine thread
                    // loads from half updated: stop rather than serve from it.
                    if applied.is_err() {
                        std::process::abort();
                    }
                })
                .expect("spawn the host tier's touch worker")
        };
        Self {
            shared,
            touches: Some(touches),
            worker: Some(worker),
            touch_skipped_queue_full: AtomicU64::new(0),
            skip_logged_at: Mutex::new(None),
            leaf_of,
            replicas,
            reporter: Mutex::new(None),
        }
    }

    /// Hands `report` the connector's `(h2d, d2h, disk_read, disk_write)`
    /// bytes every `interval` on its own thread until the store drops.
    pub fn report_transfer_bytes(
        &self,
        interval: Duration,
        report: impl Fn((u64, u64, u64, u64)) + Send + 'static,
    ) where
        P: Send + 'static,
    {
        let mut slot = self
            .reporter
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.is_some() {
            return;
        }
        let shared = Arc::clone(&self.shared);
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = Arc::clone(&stop);
        let spawned = std::thread::Builder::new()
            .name("host-tier-metrics".to_owned())
            .spawn(move || {
                while !stopping.load(Ordering::Acquire) {
                    std::thread::park_timeout(interval);
                    let bytes = shared.lock().take_transfer_bytes();
                    report(bytes);
                }
            });
        if let Ok(handle) = spawned {
            *slot = Some((stop, handle));
        }
    }

    /// The connector leaf index of a pool leaf the tier serves.
    fn slot(&self, leaf: LeafId) -> Option<usize> {
        self.leaf_of.get(leaf.index()).copied().flatten()
    }

    fn replica(&self, replica: u32) -> Option<()> {
        (usize::try_from(replica).is_ok_and(|r| r < self.replicas)).then_some(())
    }

    fn lock(&self) -> MutexGuard<'_, P> {
        self.shared.lock()
    }

    /// Touches dropped because the worker's queue was full, since boot. A
    /// steady climb means releases outpace the worker, so their blocks age out
    /// sooner than their use says they should.
    #[must_use]
    pub fn touch_skipped_queue_full(&self) -> u64 {
        self.touch_skipped_queue_full.load(Ordering::Relaxed)
    }

    /// Counts a dropped touch and logs at most once per [`SKIP_LOG_INTERVAL`].
    fn skip_touch(&self) {
        let skipped = self
            .touch_skipped_queue_full
            .fetch_add(1, Ordering::Relaxed)
            + 1;
        // Never waits: a caller already logging is enough.
        let Ok(mut logged_at) = self.skip_logged_at.try_lock() else {
            return;
        };
        let now = Instant::now();
        if logged_at.is_some_and(|at| now.duration_since(at) < SKIP_LOG_INTERVAL) {
            return;
        }
        *logged_at = Some(now);
        tracing::warn!(
            touch_skipped_queue_full = skipped,
            "the host tier's touch queue is full, so released requests' blocks age out sooner"
        );
    }
}

impl<P: TierPlane> LeafStore for HostTierStore<P> {
    fn rung_saves(&self) -> RungSaves {
        // A rung is an ordinary page of the pool this tier mirrors, sized and
        // evicted like a KV page, so it takes every one as it publishes.
        RungSaves::Every
    }

    fn lookup(&self, replica: u32, leaf: LeafId, hashes: &[u64]) -> Option<Vec<bool>> {
        self.replica(replica)?;
        let slot = self.slot(leaf)?;
        let mask = self.lock().lookup(slot, &block_hashes(hashes));
        // A wrong-shaped answer is a miss, exactly as dKV treats one.
        (mask.len() == hashes.len()).then_some(mask)
    }

    fn post_load(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        dst: &[u32],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        let Some(slot) = self.slot(leaf) else {
            return Err(refuse("the leaf is not in the host tier"));
        };
        self.replica(replica)
            .ok_or_else(|| refuse("no such replica"))?;
        let posted = self
            .lock()
            .load(
                usize::try_from(replica).expect("checked above"),
                slot,
                &block_hashes(hashes),
                &block_ids(dst),
            )
            .map_err(|reason| PostFailure {
                reason,
                posted: 0,
                in_flight: None,
            })?;
        // A load is all-or-nothing: nothing the tier did not take is ever
        // "already held" on the way in.
        settle(posted, hashes.len(), 0, "load")
    }

    fn post_save(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        src: &[u32],
        placement_keys: &[u64],
    ) -> Result<Box<dyn StoreHandle>, PostFailure> {
        // The host tier is one pool with no regions to keep a sequence in.
        let _ = placement_keys;
        let Some(slot) = self.slot(leaf) else {
            return Err(refuse("the leaf is not in the host tier"));
        };
        self.replica(replica)
            .ok_or_else(|| refuse("no such replica"))?;
        let posted = self
            .lock()
            .offload(
                usize::try_from(replica).expect("checked above"),
                slot,
                &block_hashes(hashes),
                &block_ids(src),
            )
            .map_err(|reason| PostFailure {
                reason,
                posted: 0,
                in_flight: None,
            })?;
        // An offload is best effort per block: one the host tier already holds
        // needs no copy, and one it had no room for is a drop the pool must
        // hear about rather than a page it will never save again.
        let already_held = posted.already_held;
        settle(posted, hashes.len(), already_held, "save")
    }

    fn touch(&self, _replica: u32, leaf: LeafId, hashes: &[u64], sources: &[Arc<DkvSource>]) {
        // The tier is in-process: no peer instance can hold a block, so a
        // granted load names no source and a touch carries none.
        let _ = sources;
        if self.slot(leaf).is_none() || hashes.is_empty() {
            return;
        }
        // Never waits: the worker applies the touch, and a full queue drops
        // it, as a busy dKV connector does. A late or dropped touch only lets
        // the blocks age out sooner.
        if let Some(touches) = &self.touches
            && let Err(TrySendError::Full(_)) = touches.try_send(hashes.to_vec())
        {
            self.skip_touch();
        }
    }

    fn touch_refreshes_every_leaf(&self) -> bool {
        // The connector refreshes every leaf it serves, each in its own
        // recency order, and skips the hashes it does not hold, so one call
        // covers the chain keys every leaf of a released request shares.
        true
    }

    fn reset_prefix_cache(&self) {
        self.lock().reset_prefix_cache();
    }
}

/// The store owns the connector's shutdown, as MAX Serve's Python path calls
/// it explicitly: a connector dropped without it tears its lanes down in
/// field order — onload before the disk reads chained onto it — and never
/// closes the disk tier's files. Dropping the store runs it while the store
/// still owns everything it moved bytes against, so the engine can free its
/// pinned host pads right after.
impl<P: TierPlane> Drop for HostTierStore<P> {
    fn drop(&mut self) {
        let reporter = self
            .reporter
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some((stop, handle)) = reporter {
            stop.store(true, Ordering::Release);
            handle.thread().unpark();
            let _ = handle.join();
        }
        // The worker stops before the connector shuts down, abandoning what it
        // still holds: a touch only orders eviction, and nothing evicts once
        // the tier is gone.
        self.shared.closing.store(true, Ordering::Relaxed);
        drop(self.touches.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        self.lock().shutdown();
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashSet,
        time::{Duration, Instant},
    };

    use page_hash::PageKey;

    use super::*;

    /// A plane that records its calls and lands every transfer only once the
    /// test marks it.
    #[allow(clippy::type_complexity)] // the fake records its calls verbatim
    struct FakePlane {
        /// The width the real connector would have been built with: one leaf
        /// per list its load and offload plan over, so a call outside it is
        /// refused exactly as the connector refuses a wrong-shaped one.
        num_leaves: usize,
        /// The events of the plane's lifetime, shared with the test so the
        /// order survives the plane's own drop. Each lookup and the start of
        /// each leaf touch is one, so the test can see how they interleave.
        log: Arc<Mutex<Vec<&'static str>>>,
        resident: HashSet<BlockHash>,
        lookups: Mutex<Vec<(usize, Vec<BlockHash>)>>,
        loads: Mutex<Vec<(usize, Vec<BlockHash>, Vec<usize>)>>,
        offloads: Mutex<Vec<(usize, Vec<BlockHash>, Vec<usize>)>>,
        /// The hashes of every touch the plane was asked to plan, shared with
        /// the test, which reads them while the worker holds the plane.
        plans: Arc<Mutex<Vec<Vec<BlockHash>>>>,
        /// Every leaf touch applied, as `(leaf, hashes)`.
        touched: Arc<Mutex<Vec<(usize, Vec<BlockHash>)>>>,
        /// How long each leaf touch holds the plane.
        touch_time: Duration,
        /// Leaf 0's cached blocks, least recently used first, when the test
        /// models eviction: a leaf touch moves each block it names to the back,
        /// in order, and every offload first evicts the front block.
        recency: Vec<BlockHash>,
        /// The blocks offloads evicted, in order.
        evicted: Vec<BlockHash>,
        /// How many leading blocks a load posts; `None` posts them all, `Some(0)`
        /// abandons the load (the host pool is saturated).
        load_room: Option<usize>,
        /// How many blocks an offload takes; `None` takes everything it is
        /// asked for that it does not already hold.
        offload_room: Option<usize>,
        /// Hashes an offload reports as already held, so it takes nothing for
        /// them and drops none.
        held: HashSet<BlockHash>,
        in_flight: Mutex<Vec<Counter>>,
    }

    impl Default for FakePlane {
        /// A single-leaf plane, the width a one-leaf cache builds.
        fn default() -> Self {
            Self::new(1)
        }
    }

    impl FakePlane {
        /// A plane of `num_leaves` leaves, everything else at its default.
        fn new(num_leaves: usize) -> Self {
            Self {
                num_leaves,
                log: Arc::new(Mutex::new(Vec::new())),
                resident: HashSet::new(),
                lookups: Mutex::new(Vec::new()),
                loads: Mutex::new(Vec::new()),
                offloads: Mutex::new(Vec::new()),
                plans: Arc::new(Mutex::new(Vec::new())),
                touched: Arc::new(Mutex::new(Vec::new())),
                touch_time: Duration::ZERO,
                recency: Vec::new(),
                evicted: Vec::new(),
                load_room: None,
                offload_room: None,
                held: HashSet::new(),
                in_flight: Mutex::new(Vec::new()),
            }
        }

        fn post(&self, taken: usize) -> PlaneTransfer {
            let counter = Counter::new(taken);
            self.in_flight
                .lock()
                .expect("fake counters poisoned")
                .push(counter.clone());
            PlaneTransfer {
                counter,
                taken,
                already_held: 0,
            }
        }

        /// Marks every posted transfer complete.
        fn land_all(&self) {
            let counters = self
                .in_flight
                .lock()
                .expect("fake counters poisoned")
                .clone();
            for counter in counters {
                while !counter.is_complete() {
                    counter.mark_one();
                }
            }
        }

        fn loads(&self) -> Vec<(usize, Vec<BlockHash>, Vec<usize>)> {
            self.loads.lock().expect("fake loads poisoned").clone()
        }
    }

    impl Drop for FakePlane {
        fn drop(&mut self) {
            self.log.lock().expect("fake log poisoned").push("dropped");
        }
    }

    impl TierPlane for FakePlane {
        fn lookup(&mut self, leaf: usize, hashes: &[BlockHash]) -> Vec<bool> {
            self.log.lock().expect("fake log poisoned").push("lookup");
            self.lookups
                .lock()
                .expect("fake lookups poisoned")
                .push((leaf, hashes.to_vec()));
            hashes.iter().map(|h| self.resident.contains(h)).collect()
        }

        fn load(
            &mut self,
            _replica: usize,
            leaf: usize,
            hashes: &[BlockHash],
            dst: &[usize],
        ) -> Result<PlaneTransfer, String> {
            // The connector's contract: the lists are one per leaf of a
            // `num_leaves`-wide plane, so a leaf outside it is refused.
            if crate::plane::per_leaf(self.num_leaves, leaf, hashes).is_none() {
                return Err(format!(
                    "load needs one hash list and one block list per leaf of {} leaves",
                    self.num_leaves
                ));
            }
            self.loads.lock().expect("fake loads poisoned").push((
                leaf,
                hashes.to_vec(),
                dst.to_vec(),
            ));
            let taken = self.load_room.unwrap_or(hashes.len()).min(hashes.len());
            if taken == 0 {
                return Err("the host pool is saturated by in-flight transfers".to_owned());
            }
            Ok(self.post(taken))
        }

        fn offload(
            &mut self,
            _replica: usize,
            leaf: usize,
            hashes: &[BlockHash],
            src: &[usize],
        ) -> Result<PlaneTransfer, String> {
            // The connector's contract, as `load`.
            if crate::plane::per_leaf(self.num_leaves, leaf, hashes).is_none() {
                return Err(format!(
                    "offload needs one hash list and one block list per leaf of {} leaves",
                    self.num_leaves
                ));
            }
            self.offloads.lock().expect("fake offloads poisoned").push((
                leaf,
                hashes.to_vec(),
                src.to_vec(),
            ));
            if !self.recency.is_empty() {
                let victim = self.recency.remove(0);
                self.evicted.push(victim);
            }
            let fresh = hashes.iter().filter(|h| !self.held.contains(*h)).count();
            let taken = self.offload_room.unwrap_or(fresh).min(fresh);
            let mut posted = self.post(taken);
            posted.already_held = hashes.len() - fresh;
            Ok(posted)
        }

        /// Leaf 0 refreshes the sequence last block first and every other
        /// leaf only its last three blocks, so the leaf touches show the store
        /// follows the plane's order rather than its own.
        fn touch_plan(&self, hashes: &[BlockHash]) -> Vec<(usize, Vec<BlockHash>)> {
            self.plans
                .lock()
                .expect("fake plans poisoned")
                .push(hashes.to_vec());
            (0..self.num_leaves)
                .map(|leaf| {
                    let ordered = if leaf == 0 {
                        hashes.iter().rev().copied().collect()
                    } else {
                        hashes[hashes.len().saturating_sub(3)..].to_vec()
                    };
                    (leaf, ordered)
                })
                .collect()
        }

        fn touch_leaf(&mut self, leaf: usize, ordered: &[BlockHash]) {
            self.log.lock().expect("fake log poisoned").push("leaf");
            std::thread::sleep(self.touch_time);
            if leaf == 0 {
                for hash in ordered {
                    if let Some(at) = self.recency.iter().position(|h| h == hash) {
                        let hash = self.recency.remove(at);
                        self.recency.push(hash);
                    }
                }
            }
            self.touched
                .lock()
                .expect("fake touched poisoned")
                .push((leaf, ordered.to_vec()));
        }

        fn reset_prefix_cache(&mut self) {
            self.log.lock().expect("fake log poisoned").push("reset");
        }

        fn shutdown(&mut self) {
            self.log.lock().expect("fake log poisoned").push("shutdown");
        }

        fn take_transfer_bytes(&mut self) -> (u64, u64, u64, u64) {
            self.log.lock().expect("fake log poisoned").push("take");
            (1, 2, 3, 4)
        }
    }

    impl HostTierStore<FakePlane> {
        /// The plane, held as an engine-thread call holds it.
        fn fake(&self) -> MutexGuard<'_, FakePlane> {
            self.shared.plane.lock().expect("fake plane poisoned")
        }
    }

    /// A store over pool leaves 0..3, of which 0 and 2 are in the tier (so
    /// connector leaf indexes 0 and 1), for 2 replicas.
    fn store() -> HostTierStore<FakePlane> {
        HostTierStore::new(FakePlane::new(2), vec![true, false, true, false], 2)
    }

    /// No take follows the plane's shutdown.
    #[test]
    fn transfer_bytes_are_reported_until_the_store_drops() {
        let plane = FakePlane::new(2);
        let log = plane.log.clone();
        let store = HostTierStore::new(plane, vec![true, false, true, false], 2);
        let (tx, rx) = std::sync::mpsc::channel();
        store.report_transfer_bytes(Duration::from_millis(1), move |bytes| {
            let _ = tx.send(bytes);
        });
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)), Ok((1, 2, 3, 4)));
        drop(store);
        let log = log.lock().expect("fake log poisoned");
        let shutdown = log
            .iter()
            .position(|e| *e == "shutdown")
            .expect("shut down");
        assert!(
            log[shutdown..].iter().all(|e| *e != "take"),
            "no take after shutdown: {log:?}"
        );
        assert!(log[..shutdown].contains(&"take"));
    }

    #[test]
    fn a_lookup_maps_keys_and_leaves_onto_the_plane_positionally() {
        let mut plane = FakePlane::new(2);
        plane.resident.insert(block_hash(7));
        // Leaf 2 is the second served leaf, so the plane sees index 1.
        let s = HostTierStore::new(plane, vec![true, false, true], 1);
        assert_eq!(
            LeafStore::lookup(&s, 0, LeafId(2), &[7, 8]).expect("an answer"),
            vec![true, false]
        );
        assert_eq!(
            s.fake()
                .lookups
                .lock()
                .expect("fake lookups poisoned")
                .clone(),
            vec![(1, vec![block_hash(7), block_hash(8)])]
        );
    }

    #[test]
    fn the_store_serves_the_pool_tier_behind_the_leaf_seam() {
        use engine_kv::{
            LeafTier, TierBackend,
            pool::{TierQuery, tier::LeafAsk},
        };
        let mut plane = FakePlane::new(2);
        plane.resident.insert(block_hash(7));
        let tier = LeafTier::new(
            HostTierStore::new(plane, vec![true, false], 1),
            vec![true, false],
        );
        let query = TierQuery {
            keys: vec![PageKey::from(7_u64), PageKey::from(8_u64)],
            asks: vec![LeafAsk {
                leaf: LeafId(0),
                pages: vec![0, 1],
            }],
        };
        let presence = TierBackend::lookup(&tier, 0, &query);
        assert!(presence.present(LeafId(0), 0));
        assert!(!presence.present(LeafId(0), 1));
    }

    #[test]
    fn the_tier_reports_it_holds_recurrent_state() {
        use engine_kv::{LeafTier, TierBackend};
        let tier = LeafTier::new(
            HostTierStore::new(FakePlane::default(), vec![true, false], 1),
            vec![true, false],
        );
        assert!(
            TierBackend::rung_saves(&tier).holds(),
            "the pool may plan rungs through this tier"
        );
    }

    #[test]
    fn dropping_the_store_shuts_the_plane_down_once_before_it_goes() {
        let plane = FakePlane::default();
        let log = plane.log.clone();
        let s = HostTierStore::new(plane, vec![true], 1);
        drop(s);
        // The store's Drop ran the shutdown while the store still owned the
        // plane, so the plane itself went after it — and only that once.
        assert_eq!(
            *log.lock().expect("fake log poisoned"),
            vec!["shutdown", "dropped"]
        );
    }

    #[test]
    fn a_prefix_cache_reset_clears_the_plane_through_the_tier() {
        use engine_kv::{LeafTier, TierBackend};
        let plane = FakePlane::default();
        let log = plane.log.clone();
        let tier = LeafTier::new(HostTierStore::new(plane, vec![true], 1), vec![true]);
        TierBackend::reset_prefix_cache(&tier);
        assert_eq!(*log.lock().expect("fake log poisoned"), vec!["reset"]);
    }

    #[test]
    fn a_lookup_of_an_unserved_leaf_or_replica_is_unknown() {
        let s = store();
        // Leaf 1 is not in the tier, leaf 9 does not exist, replica 2 neither.
        assert!(LeafStore::lookup(&s, 0, LeafId(1), &[7]).is_none());
        assert!(LeafStore::lookup(&s, 0, LeafId(9), &[7]).is_none());
        assert!(LeafStore::lookup(&s, 2, LeafId(0), &[7]).is_none());
    }

    #[test]
    fn a_load_posts_little_pages_as_blocks_and_lands_with_its_counter() {
        let s = store();
        let mut handle =
            LeafStore::post_load(&s, 1, LeafId(2), &[7, 8], &[3, 4]).expect("the load is posted");
        assert_eq!(handle.poll(), HandleState::Pending);
        assert_eq!(
            s.fake().loads(),
            vec![(1, vec![block_hash(7), block_hash(8)], vec![3, 4])]
        );
        s.fake().land_all();
        assert_eq!(handle.poll(), HandleState::Landed);
    }

    #[test]
    fn a_load_the_plane_abandoned_is_refused_with_nothing_in_flight() {
        let mut plane = FakePlane::default();
        plane.load_room = Some(0);
        let s = HostTierStore::new(plane, vec![true], 1);
        let Err(failure) = LeafStore::post_load(&s, 0, LeafId(0), &[7, 8], &[3, 4]) else {
            panic!("nothing was posted");
        };
        assert!(failure.in_flight.is_none());
        assert_eq!(s.fake().loads().len(), 1);
    }

    #[test]
    fn a_load_the_plane_posted_partly_keeps_its_in_flight_part_tracked() {
        let mut plane = FakePlane::default();
        plane.load_room = Some(1);
        let s = HostTierStore::new(plane, vec![true], 1);
        let Err(failure) = LeafStore::post_load(&s, 0, LeafId(0), &[7, 8], &[3, 4]) else {
            panic!("only part was posted");
        };
        let mut in_flight = failure
            .in_flight
            .expect("the posted part still reads pages");
        assert_eq!(in_flight.poll(), HandleState::Pending);
        s.fake().land_all();
        assert_eq!(in_flight.poll(), HandleState::Landed);
    }

    #[test]
    fn a_save_of_blocks_the_tier_already_holds_completes_without_a_copy() {
        let mut plane = FakePlane::default();
        plane.held.insert(block_hash(7));
        plane.held.insert(block_hash(8));
        let s = HostTierStore::new(plane, vec![true], 1);
        let mut handle = LeafStore::post_save(&s, 0, LeafId(0), &[7, 8], &[3, 4], &[1, 1])
            .expect("nothing needs copying");
        // No block was taken, so the completion is already reached.
        assert_eq!(handle.poll(), HandleState::Landed);
    }

    #[test]
    fn a_save_the_tier_had_no_room_for_reports_the_drop_once_it_lands() {
        let mut plane = FakePlane::default();
        plane.offload_room = Some(1);
        let s = HostTierStore::new(plane, vec![true], 1);
        let Err(failure) = LeafStore::post_save(&s, 0, LeafId(0), &[7, 8], &[3, 4], &[1, 1]) else {
            panic!("one block was dropped");
        };
        assert!(
            failure.reason.contains("dropped 1 of 2"),
            "the reason names the drop: {}",
            failure.reason
        );
        let mut in_flight = failure
            .in_flight
            .expect("the taken block's D2H is still in flight");
        assert_eq!(in_flight.poll(), HandleState::Pending);
        s.fake().land_all();
        assert_eq!(in_flight.poll(), HandleState::Landed);
    }

    #[test]
    fn a_save_and_a_load_reach_a_nonzero_leaf_of_a_three_leaf_plane() {
        // Three pool leaves, all served, so connector leaf indexes 0..3: the
        // per-leaf lists the connector plans over are three wide, and the
        // caller's blocks sit at its own leaf's index, nowhere else.
        let mut plane = FakePlane::new(3);
        plane.resident.insert(block_hash(7));
        let s = HostTierStore::new(plane, vec![true, true, true], 1);
        let mut save =
            LeafStore::post_save(&s, 0, LeafId(2), &[7], &[3], &[1]).expect("the save is posted");
        let mut load =
            LeafStore::post_load(&s, 0, LeafId(2), &[7], &[4]).expect("the load is posted");
        let plane = s.fake();
        assert_eq!(
            plane
                .offloads
                .lock()
                .expect("fake offloads poisoned")
                .clone(),
            vec![(2, vec![block_hash(7)], vec![3])],
            "the offload reaches connector leaf 2"
        );
        assert_eq!(
            plane.loads(),
            vec![(2, vec![block_hash(7)], vec![4])],
            "the load reaches connector leaf 2"
        );
        drop(plane);
        assert_eq!(save.poll(), HandleState::Pending);
        assert_eq!(load.poll(), HandleState::Pending);
        s.fake().land_all();
        assert_eq!(save.poll(), HandleState::Landed);
        assert_eq!(load.poll(), HandleState::Landed);
    }

    #[test]
    fn a_leaf_the_plane_does_not_have_is_refused() {
        // The store serves three leaves but the plane was built two wide, so
        // the third leaf's lists cannot be shaped: the post is refused with
        // nothing in flight, as the connector refuses a wrong-shaped call.
        let s = HostTierStore::new(FakePlane::new(2), vec![true, true, true], 1);
        let Err(failure) = LeafStore::post_save(&s, 0, LeafId(2), &[7], &[3], &[1]) else {
            panic!("the save is refused");
        };
        assert!(
            failure.reason.contains("per leaf of 2 leaves"),
            "the reason names the width: {}",
            failure.reason
        );
        assert!(failure.in_flight.is_none());
        let Err(failure) = LeafStore::post_load(&s, 0, LeafId(2), &[7], &[3]) else {
            panic!("the load is refused");
        };
        assert!(
            failure.reason.contains("per leaf of 2 leaves"),
            "the reason names the width: {}",
            failure.reason
        );
        assert!(failure.in_flight.is_none());
    }

    /// Polls `done` until it holds, failing the test after ten seconds.
    fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !done() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Waits until the worker has applied every touch queued so far: it
    /// takes them in order, so an empty one sent now is planned after them.
    fn settle(s: &HostTierStore<FakePlane>, planned: &Mutex<Vec<Vec<BlockHash>>>) {
        let markers = || {
            planned
                .lock()
                .expect("fake plans poisoned")
                .iter()
                .filter(|p| p.is_empty())
                .count()
        };
        let before = markers();
        s.touches
            .as_ref()
            .expect("a live store")
            .send(Vec::new())
            .expect("the worker is running");
        wait_for("the queued touches", || markers() > before);
    }

    fn count(log: &Mutex<Vec<&'static str>>, event: &str) -> usize {
        log.lock()
            .expect("fake log poisoned")
            .iter()
            .filter(|e| **e == event)
            .count()
    }

    #[test]
    fn a_touch_is_applied_off_the_calling_thread_even_while_the_plane_is_busy() {
        let plane = FakePlane::new(2);
        let planned = Arc::clone(&plane.plans);
        let s = HostTierStore::new(plane, vec![true, false, true, false], 2);
        let held = s.fake();
        // The plane is busy, yet the touch returns: the worker applies it.
        LeafStore::touch(
            &s,
            0,
            LeafId(2),
            &[7, 8],
            &[Arc::new(DkvSource {
                instance_name: "peer".to_owned(),
                ..DkvSource::default()
            })],
        );
        drop(held);
        settle(&s, &planned);
        assert_eq!(
            planned.lock().expect("fake plans poisoned")[0],
            vec![block_hash(7), block_hash(8)],
            "the hashes are forwarded, the dKV sources dropped"
        );
    }

    #[test]
    fn a_touch_reaches_the_plane_a_whole_leaf_at_a_time_in_plan_order() {
        let plane = FakePlane::new(2);
        let (planned, touched) = (Arc::clone(&plane.plans), Arc::clone(&plane.touched));
        let s = HostTierStore::new(plane, vec![true, true], 1);
        let keys: Vec<u64> = (0..150).collect();
        LeafStore::touch(&s, 0, LeafId(0), &keys, &[]);
        settle(&s, &planned);

        let hashes = block_hashes(&keys);
        assert_eq!(
            *touched.lock().expect("fake touched poisoned"),
            vec![
                (0, hashes.iter().rev().copied().collect()),
                (1, hashes[147..].to_vec()),
            ],
            "each leaf's plan in one call, leaf by leaf"
        );
    }

    #[test]
    fn an_offload_during_a_touch_never_evicts_the_head_it_has_yet_to_refresh() {
        let mut plane = FakePlane::default();
        let keys: Vec<u64> = (0..200).collect();
        // Saved head first, so before the touch the head is the coldest block.
        plane.recency = block_hashes(&keys);
        plane.touch_time = Duration::from_millis(20);
        let log = Arc::clone(&plane.log);
        let s = HostTierStore::new(plane, vec![true], 1);
        LeafStore::touch(&s, 0, LeafId(0), &keys, &[]);
        wait_for("the touch to start", || count(&log, "leaf") >= 1);

        // The save waits out the worker's hold, then evicts the coldest block.
        // Had the hold ended partway through the leaf, with the tail
        // refreshed and the head not yet, that block would be the head.
        assert!(LeafStore::post_save(&s, 0, LeafId(0), &[1000], &[0], &[1]).is_ok());
        assert_eq!(
            s.fake().evicted,
            vec![block_hash(199)],
            "the save evicted the tail the touch refreshed first"
        );
    }

    #[test]
    fn an_engine_call_waits_behind_at_most_one_leaf_of_a_touch() {
        const LEAVES: usize = 10;
        let mut plane = FakePlane::new(LEAVES);
        plane.touch_time = Duration::from_millis(20);
        let log = Arc::clone(&plane.log);
        let s = HostTierStore::new(plane, vec![true; LEAVES], 1);
        LeafStore::touch(&s, 0, LeafId(0), &[1, 2, 3], &[]);
        wait_for("the touch to start", || count(&log, "leaf") >= 1);

        let started = count(&log, "leaf");
        assert!(LeafStore::lookup(&s, 0, LeafId(0), &[7]).is_some());
        let events = log.lock().expect("fake log poisoned").clone();
        let at = events
            .iter()
            .position(|e| *e == "lookup")
            .expect("the lookup reached the plane");
        let started_first = events[..at].iter().filter(|e| **e == "leaf").count();
        // One more leaf may start between reading `started` and the lookup
        // registering as a waiter. None may start once it has.
        assert!(
            started_first <= started + 1,
            "{} leaves started ahead of the lookup, not at most one",
            started_first - started
        );
        assert!(
            started_first < LEAVES,
            "the lookup waited for the whole touch"
        );
    }

    #[test]
    fn a_full_queue_drops_and_counts_touches_rather_than_waiting() {
        const SENT: usize = TOUCH_QUEUE + 8;
        let plane = FakePlane::default();
        let planned = Arc::clone(&plane.plans);
        let s = HostTierStore::new(plane, vec![true], 1);
        let held = s.fake();
        // The worker holds at most one touch while it waits for the plane, so
        // a queue's worth and one more fit, and the rest are dropped.
        for key in 0..SENT as u64 {
            LeafStore::touch(&s, 0, LeafId(0), &[key], &[]);
        }
        drop(held);
        settle(&s, &planned);
        let applied = planned
            .lock()
            .expect("fake plans poisoned")
            .iter()
            .filter(|p| !p.is_empty())
            .count();
        assert!(
            (TOUCH_QUEUE..=TOUCH_QUEUE + 1).contains(&applied),
            "{applied} touches applied"
        );
        assert_eq!(
            s.touch_skipped_queue_full(),
            (SENT - applied) as u64,
            "every dropped touch is counted"
        );
    }

    #[test]
    fn dropping_the_store_abandons_queued_touches_and_then_shuts_down() {
        let plane = FakePlane::default();
        let log = Arc::clone(&plane.log);
        let s = HostTierStore::new(plane, vec![true], 1);
        let shared = Arc::clone(&s.shared);
        let held = shared.plane.lock().expect("fake plane poisoned");
        for key in 0..4 {
            LeafStore::touch(&s, 0, LeafId(0), &[key], &[]);
        }
        let dropping = std::thread::spawn(move || drop(s));
        wait_for("the store to start dropping", || {
            shared.closing.load(Ordering::Relaxed)
        });
        drop(held);
        dropping.join().expect("the store drops");
        assert_eq!(
            *log.lock().expect("fake log poisoned"),
            vec!["shutdown"],
            "no queued touch ran, and the plane shut down after the worker stopped"
        );
    }

    #[test]
    fn a_released_request_refreshes_the_plane_once_whatever_its_leaf_count() {
        use engine_kv::{
            LeafTier, TierBackend,
            pool::{ReqId, TouchItem},
        };
        let plane = FakePlane::new(2);
        let planned = Arc::clone(&plane.plans);
        let tier = LeafTier::new(
            HostTierStore::new(plane, vec![true, false, true, false], 2),
            vec![true, false, true, false],
        );
        let keys = vec![PageKey::from(7_u64), PageKey::from(8_u64)];
        TierBackend::touch(
            &tier,
            0,
            &TouchItem {
                req: ReqId(1),
                leaves: vec![(LeafId(0), keys.clone()), (LeafId(2), keys)],
            },
            &Vec::new(),
        );
        settle(tier.store(), &planned);
        assert_eq!(
            planned
                .lock()
                .expect("fake plans poisoned")
                .iter()
                .filter(|p| !p.is_empty())
                .count(),
            1,
            "one touch covers both served leaves"
        );
    }
}
