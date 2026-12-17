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
//! The dKV [`LeafStore`]: per-replica [`GroupConnectors`] with one connector
//! per leaf, driven from mach's synchronous engine thread through an owned
//! Tokio runtime (design 4.3).
//!
//! Bring-up order is the point of the arena layout: every replica's whole
//! arenas are registered on the shared fabric first, and only then does any
//! connector build and handshake, because a handshake publishes the fabric's
//! metadata and the leaf units overlap one another (a sub-range registered
//! before its container is rejected).

use std::{
    panic::AssertUnwindSafe,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use dkv_connector::{ConnectorError, KvTransferHandle, RealRpc, Result, TransferState};
use dkv_fabric::Fabric;
use engine_core::{
    ArenaCopy, DeviceFence, FenceState, PeerCopyEngine,
    probe::{self, Probe},
};
use engine_kv::{AnsweredLookup, DkvSource, PendingLookup, RungSaves, pool::LeafId};
use engine_telemetry::metrics::{DkvTierOutcome, record_dkv_tier_bring_up};
use tokio_util::sync::CancellationToken;

use crate::{
    DkvAgent, DkvBlockOp, DkvControlPlane, DkvDeviceBuffers, DkvGroupBlockOps, DkvGroupMirrors,
    HandleState, LeafLookup, LeafPost, LeafStore, PostFailure, StoreHandle,
    bridge::{Handshake, check_arena_bring_up, register_on_fabric},
    groups::{GroupConnectors, PostedLoad, ResidentAsk, ResidentLoad, Teardown},
    manager::{block_on_unnested, spawn_metrics_exporter, spawn_orphan_drainer},
};

/// How long a [`Teardown::Release`] teardown waits, after it has cancelled or
/// aborted every task that holds a connector clone, for those tasks to give
/// the clones back.
///
/// Waiting the tasks out instead could take about 10 s per RPC, and a lookup
/// can issue several, because a pinned read waits up to 5 s for the
/// connection's turn and then up to 5 s in flight (`on_turn` and
/// `SERVING_RPC_TIMEOUT` in `dkv-connector`). An aborted task gives its clones
/// back the next time the runtime polls it, which takes milliseconds unless
/// something holds every runtime worker.
///
/// The cap matters only when an abort cannot take effect at once. A peer
/// attach loads remote metadata inside `block_in_place`, which no abort
/// interrupts, and one re-keyed attach waits there up to 5 s for the old
/// remote's transfers to drain (`DRAIN_BUDGET` in `dkv-fabric`), so the cap
/// outlasts one such attach and teardown keeps its order. A reconnect or an
/// invalidate drains the copy lanes in `take_shared_memory` with a blocking
/// wait on a runtime worker, which stalls the aborted tasks that worker would
/// retire until each copy in flight lands. That drain has no bound, so no cap
/// is sure to outlast it, but each connector's own drop waits the same drain
/// out anyway. Past the cap the store's drop returns with a warning, and the
/// connectors still held drop on a worker as they did before this wait.
const RELEASE_WITHIN: Duration = Duration::from_secs(10);

/// Worker threads of the store's runtime. A load round's lease and post run
/// as tasks on it while the engine thread blocks on a lookup's presence query,
/// so with one worker the lookup waits for the round to yield.
const STORE_WORKERS: usize = 2;

/// How often the deferred-attach watch reads the deferred replicas' health: a
/// second, the poller's default interval. Only its reconnect admits them, so
/// polling faster buys nothing.
const ATTACH_WATCH_EVERY: Duration = Duration::from_secs(1);

/// How often the deferred-attach watch warns while a replica still waits.
const ATTACH_WAIT_WARN_EVERY: Duration = Duration::from_mins(5);

/// The Tokio runtime, shut down off-thread on drop (dropping a runtime inline
/// panics in an async context).
/// A presence lookup running as a task of the store's runtime, from
/// [`LeafStore::prefetch_leaves`].
struct SpawnedLookup {
    rt: Arc<Rt>,
    task: tokio::task::JoinHandle<Vec<Option<Vec<bool>>>>,
    /// The slot of the caller's asks each of the round's answers fills.
    slots: Vec<usize>,
    asks: usize,
}

impl PendingLookup for SpawnedLookup {
    fn ready(&self) -> bool {
        self.task.is_finished()
    }

    /// A lookup given up on (dropped without its answer read) aborts its
    /// task, so a hung dKV does not keep it on the store's runtime: without
    /// this, every lookup that times out into a miss leaves its task stuck,
    /// and the re-asks pile up on the workers.
    fn abort(&self) {
        self.task.abort();
    }

    fn wait(self: Box<Self>) -> Vec<Option<Vec<bool>>> {
        let Self {
            rt,
            task,
            slots,
            asks,
        } = *self;
        let masks = block_on_unnested(
            "lookup_wait",
            || format!("asks={asks}"),
            |masks: &Option<Vec<Option<Vec<bool>>>>| {
                if masks.is_some() { "answered" } else { "lost" }.to_owned()
            },
            || rt.get().block_on(task).ok(),
        );
        let mut out: Vec<Option<Vec<bool>>> = vec![None; asks];
        for (slot, mask) in slots.into_iter().zip(masks.unwrap_or_default()) {
            out[slot] = mask;
        }
        out
    }
}

struct Rt(Option<tokio::runtime::Runtime>);

impl Rt {
    fn get(&self) -> &tokio::runtime::Runtime {
        self.0.as_ref().expect("dKV runtime present until Drop")
    }
}

impl Drop for Rt {
    fn drop(&mut self) {
        if let Some(rt) = self.0.take() {
            rt.shutdown_background();
        }
    }
}

/// What a transfer reports once its wire handles were polled: `remaining`
/// handles still not terminal, whether any of them is doomed, and whether one
/// already failed. A transfer is terminal only once every handle is, so a
/// sibling that failed never frees pages a doomed one may still write.
fn transfer_state(remaining: usize, doomed: bool, failed: bool) -> HandleState {
    if remaining > 0 {
        if doomed {
            HandleState::Doomed
        } else {
            HandleState::Pending
        }
    } else if failed {
        HandleState::Failed
    } else {
        HandleState::Landed
    }
}

/// How long a tier transfer may stay unended, pending or lost with no task
/// left to report it, before it counts in the `transfers_past_deadline` gauge.
/// It is the pool's default cordon deadline, fixed here because the store
/// never sees the pool's configuration.
const TRANSFER_DEADLINE: Duration = Duration::from_secs(30);

/// Counts one transfer in the store's `transfers_past_deadline` gauge while it
/// is unended past [`TRANSFER_DEADLINE`]: still pending, or lost with no task
/// left to report it. Nothing forces such a transfer terminal, because the
/// transport could still write pages freed under it, so the gauge is what
/// makes one visible.
struct DeadlineCount {
    posted_at: Instant,
    gauge: Arc<AtomicU64>,
    counted: bool,
}

impl DeadlineCount {
    fn new(gauge: Arc<AtomicU64>) -> Self {
        Self {
            posted_at: Instant::now(),
            gauge,
            counted: false,
        }
    }

    /// Counts the transfer once it is unended at `now` past the deadline, and
    /// stops counting it once it has ended.
    fn observe(&mut self, unended: bool, now: Instant) {
        let late = unended && now.duration_since(self.posted_at) >= TRANSFER_DEADLINE;

        if late && !self.counted {
            self.gauge.fetch_add(1, Ordering::Relaxed);
            self.counted = true;
        } else if !late && self.counted {
            self.gauge.fetch_sub(1, Ordering::Relaxed);
            self.counted = false;
        }
    }
}

impl Drop for DeadlineCount {
    fn drop(&mut self) {
        self.observe(false, self.posted_at);
    }
}

/// The engine's side-stream copy engine, shared by every mirrored load.
type SharedCopier = Arc<Mutex<Box<dyn PeerCopyEngine>>>;

/// A mirrored load's device-to-device leg: once every wire handle landed on
/// the store shards, the copies to the mirrors (see [`DkvGroupMirrors`]) are
/// submitted, and the load lands only once each mirror's fence is done.
struct Fanout {
    copier: SharedCopier,
    /// Per destination device index, its copies.
    copies: Vec<(usize, Vec<ArenaCopy>)>,
    /// `None` until the copies are submitted.
    fences: Option<Vec<Box<dyn DeviceFence>>>,
    /// Pages and bytes the fan-out moves, counted into the store's gauges once
    /// it is submitted.
    pages: u64,
    bytes: u64,
    counters: Arc<MirrorCounters>,
}

impl Fanout {
    /// Advances the leg of a load whose wire handles all landed.
    fn poll(&mut self) -> HandleState {
        let Some(fences) = self.fences.as_mut() else {
            let mut copier = self.copier.lock().unwrap_or_else(PoisonError::into_inner);
            self.fences = Some(
                self.copies
                    .iter()
                    .map(|(device, copies)| copier.submit(*device, copies))
                    .collect(),
            );
            self.counters.record(self.pages, self.bytes);
            return HandleState::Pending;
        };
        // never settled on a partial answer: a failed fence on one device
        // says nothing about the copy still running on another
        let (mut pending, mut failed) = (false, false);
        for fence in fences {
            match fence.poll() {
                FenceState::Done => {}
                FenceState::Pending => pending = true,
                FenceState::Failed => failed = true,
            }
        }
        if pending {
            HandleState::Pending
        } else if failed {
            HandleState::Failed
        } else {
            HandleState::Landed
        }
    }
}

/// Cumulative mirror fan-out counts, logged at the first batch and at every
/// power of ten after it.
#[derive(Default)]
struct MirrorCounters {
    batches: AtomicU64,
    pages: AtomicU64,
    bytes: AtomicU64,
}

impl MirrorCounters {
    fn record(&self, pages: u64, bytes: u64) {
        let batches = self.batches.fetch_add(1, Ordering::Relaxed) + 1;
        let pages = self.pages.fetch_add(pages, Ordering::Relaxed) + pages;
        let bytes = self.bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        if batches
            .checked_ilog10()
            .is_some_and(|e| 10_u64.pow(e) == batches)
        {
            tracing::info!(
                batches,
                pages,
                bytes,
                "dKV DCP mirror fan-out: loads copied on to the replica's other DCP groups"
            );
        }
    }
}

/// The wire handles of one posted transfer.
struct DkvHandle {
    rt: Arc<Rt>,
    handles: Vec<KvTransferHandle<RealRpc, DkvAgent>>,
    failed: bool,
    source: Option<Arc<DkvSource>>,
    /// A load's landing pages a hinted peer filled, empty for a save.
    remote: Vec<u32>,
    deadline: DeadlineCount,
    /// A load's copies to the mirrors, `None` for a save and for a replica
    /// without mirrors.
    fanout: Option<Fanout>,
}

impl DkvHandle {
    fn new(
        rt: Arc<Rt>,
        handles: Vec<KvTransferHandle<RealRpc, DkvAgent>>,
        past_deadline: &Arc<AtomicU64>,
    ) -> Self {
        Self::counted_from(rt, handles, DeadlineCount::new(Arc::clone(past_deadline)))
    }

    /// A handle whose transfer counts against its deadline from when
    /// `deadline` started, not from now.
    fn counted_from(
        rt: Arc<Rt>,
        handles: Vec<KvTransferHandle<RealRpc, DkvAgent>>,
        deadline: DeadlineCount,
    ) -> Self {
        Self {
            rt,
            handles,
            failed: false,
            source: None,
            remote: Vec::new(),
            deadline,
            fanout: None,
        }
    }
}

/// Where a load round running on its own task leaves its posts, one per load
/// of the round.
enum RoundSlot {
    Running,
    Posted(Vec<Option<PostedLoad>>),
    /// The task ended without finishing the round: it panicked, or teardown
    /// aborted it.
    Lost,
}

/// Fills a round's slot when the round finishes. Dropped any other way, as
/// when its task panics or is aborted, it marks the round lost.
struct RoundFill(Arc<Mutex<RoundSlot>>);

impl RoundFill {
    fn finish(self, posted: Vec<PostedLoad>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) =
            RoundSlot::Posted(posted.into_iter().map(Some).collect());
    }
}

impl Drop for RoundFill {
    fn drop(&mut self) {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(*slot, RoundSlot::Running) {
            *slot = RoundSlot::Lost;
        }
    }
}

/// Where one leaf's deferred post stands.
enum Deferred {
    /// The round is still leasing and posting.
    Waiting(DeadlineCount),
    Posted(DkvHandle),
    /// The round posted nothing for this leaf.
    Unposted,
    /// The round's task ended without saying what it posted. Anything it
    /// posted may still be moving its pages, so the transfer stays doomed and
    /// never terminal, and its pages stay pinned. It keeps counting toward
    /// the deadline gauge, which is where those pinned pages show.
    Lost(DeadlineCount),
}

/// One leaf's load, returned before its round has leased or posted it. Until
/// the round finishes it is pending; after that it is the posted transfer.
struct DeferredLoad {
    round: Arc<Mutex<RoundSlot>>,
    /// This leaf's load in the round.
    index: usize,
    rt: Arc<Rt>,
    state: Deferred,
    /// The leading run posted, when shorter than asked.
    short: Option<usize>,
    /// The mirrors' fan-out of the landing pages. Only a complete load is ever
    /// used, so only a complete post carries it into its transfer.
    fanout: Option<Fanout>,
}

impl DeferredLoad {
    /// Takes this leaf's post once the round has finished.
    fn settle(&mut self) {
        let Deferred::Waiting(_) = self.state else {
            return;
        };
        let taken = match &mut *self.round.lock().unwrap_or_else(PoisonError::into_inner) {
            RoundSlot::Running => return,
            RoundSlot::Lost => None,
            RoundSlot::Posted(posts) => posts.get_mut(self.index).and_then(Option::take),
        };
        let Deferred::Waiting(deadline) = std::mem::replace(&mut self.state, Deferred::Unposted)
        else {
            return;
        };
        self.state = match taken {
            None => {
                tracing::error!(
                    "A dKV load round ended without reporting its posts; its landing pages stay pinned"
                );
                Deferred::Lost(deadline)
            }
            Some(posted) => {
                if !posted.complete {
                    self.short = Some(posted.posted);
                }
                if posted.handles.is_empty() {
                    Deferred::Unposted
                } else {
                    let mut handle =
                        DkvHandle::counted_from(Arc::clone(&self.rt), posted.handles, deadline);
                    handle.source = posted.source;
                    handle.remote = posted.remote;
                    if posted.complete {
                        handle.fanout = self.fanout.take();
                    }
                    Deferred::Posted(handle)
                }
            }
        };
    }
}

impl StoreHandle for DeferredLoad {
    fn poll(&mut self) -> HandleState {
        self.settle();
        match &mut self.state {
            Deferred::Waiting(deadline) => {
                deadline.observe(true, Instant::now());
                HandleState::Pending
            }
            Deferred::Posted(handle) => handle.poll(),
            Deferred::Unposted => HandleState::Failed,
            Deferred::Lost(deadline) => {
                deadline.observe(true, Instant::now());
                HandleState::Doomed
            }
        }
    }

    fn source(&self) -> Option<Arc<DkvSource>> {
        match &self.state {
            Deferred::Posted(handle) => handle.source.clone(),
            _ => None,
        }
    }

    fn posted(&self) -> Option<usize> {
        self.short
    }

    fn remote(&self) -> Vec<u32> {
        match &self.state {
            Deferred::Posted(handle) => handle.remote.clone(),
            _ => Vec::new(),
        }
    }
}

impl StoreHandle for DkvHandle {
    /// Advances every wire handle without waiting. A handle is dropped only
    /// once it is terminal, because a read the connector has doomed may still
    /// write its destination pages until the transport or a peer restart
    /// proves it over. A doomed handle makes the transfer report
    /// [`HandleState::Doomed`], so the pool rolls the request back now and
    /// keeps the pages pinned until a later poll reports it terminal.
    fn poll(&mut self) -> HandleState {
        let Self {
            rt,
            handles,
            failed,
            ..
        } = self;
        let polled = handles.len();
        let doomed = block_on_unnested(
            "poll",
            || format!("handles={polled}"),
            |(pending, doomed): &(usize, bool)| format!("pending={pending} doomed={doomed}"),
            || {
                rt.get().block_on(async {
                    let mut rest = Vec::with_capacity(handles.len());
                    let mut doomed = false;

                    for mut h in std::mem::take(handles) {
                        match h.poll_state() {
                            TransferState::Pending => rest.push(h),
                            TransferState::Doomed => {
                                doomed = true;
                                rest.push(h);
                            }
                            TransferState::Landed => {
                                *failed |= h.offload_was_declined();
                            }
                            TransferState::Failed(err) => {
                                *failed = true;
                                tracing::debug!(%err, "dKV leaf transfer failed");
                            }
                        }
                    }

                    *handles = rest;
                    (handles.len(), doomed)
                })
            },
        )
        .1;

        let mut state = transfer_state(self.handles.len(), doomed, self.failed);
        // the mirrors copy only what landed on the store shards
        if state == HandleState::Landed
            && let Some(fanout) = self.fanout.as_mut()
        {
            state = fanout.poll();
        }

        // a doomed peer read is already counted as quarantined
        self.deadline
            .observe(matches!(state, HandleState::Pending), Instant::now());

        state
    }

    fn source(&self) -> Option<Arc<DkvSource>> {
        self.source.clone()
    }

    fn remote(&self) -> Vec<u32> {
        self.remote.clone()
    }
}

/// Where a save running on its own task leaves its wire handles.
enum SaveSlot {
    Running,
    Posted(Vec<KvTransferHandle<RealRpc, DkvAgent>>),
    /// The task ended without finishing the post: it panicked, or teardown
    /// aborted it.
    Lost,
}

/// Fills a save's slot when its post finishes. Dropped any other way, it marks
/// the save lost.
struct SaveFill(Arc<Mutex<SaveSlot>>);

impl SaveFill {
    fn finish(self, handles: Vec<KvTransferHandle<RealRpc, DkvAgent>>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = SaveSlot::Posted(handles);
    }
}

impl Drop for SaveFill {
    fn drop(&mut self) {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(*slot, SaveSlot::Running) {
            *slot = SaveSlot::Lost;
        }
    }
}

/// One leaf's save, returned before its post has run. Pending until the post
/// finishes, then the posted transfer. A post that sent nothing fails the
/// save; a lost one keeps it doomed, so its source pages stay pinned.
struct DeferredSave {
    slot: Arc<Mutex<SaveSlot>>,
    rt: Arc<Rt>,
    state: Deferred,
}

impl DeferredSave {
    fn settle(&mut self) {
        let Deferred::Waiting(_) = self.state else {
            return;
        };
        let taken = match &mut *self.slot.lock().unwrap_or_else(PoisonError::into_inner) {
            SaveSlot::Running => return,
            SaveSlot::Lost => None,
            SaveSlot::Posted(handles) => Some(std::mem::take(handles)),
        };
        let Deferred::Waiting(deadline) = std::mem::replace(&mut self.state, Deferred::Unposted)
        else {
            return;
        };
        self.state = match taken {
            None => {
                tracing::error!(
                    "A dKV save ended without reporting its post; its source pages stay pinned"
                );
                Deferred::Lost(deadline)
            }
            Some(handles) if handles.is_empty() => Deferred::Unposted,
            Some(handles) => Deferred::Posted(DkvHandle::counted_from(
                Arc::clone(&self.rt),
                handles,
                deadline,
            )),
        };
    }
}

impl StoreHandle for DeferredSave {
    fn poll(&mut self) -> HandleState {
        self.settle();
        match &mut self.state {
            Deferred::Waiting(deadline) => {
                deadline.observe(true, Instant::now());
                HandleState::Pending
            }
            Deferred::Posted(handle) => handle.poll(),
            Deferred::Unposted => HandleState::Failed,
            Deferred::Lost(deadline) => {
                deadline.observe(true, Instant::now());
                HandleState::Doomed
            }
        }
    }
}

/// Per-replica per-leaf dKV connectors.
pub struct ConnectorStore {
    // Under `Teardown::Release`, emptied by `Drop`, which drops every connector
    // before the store's drop returns, while `rt` still runs the tasks that
    // hold clones of them. Otherwise declared before `rt` so the connectors'
    // pollers stop before the runtime that hosts them goes away.
    replicas: Vec<Mutex<GroupConnectors>>,
    /// Connector index of each pool leaf (`None`: scratch, never cached).
    group_of_leaf: Vec<Option<usize>>,
    /// Which rungs the store takes, from its control planes.
    rung_saves: RungSaves,
    rt: Arc<Rt>,
    cancel: CancellationToken,
    /// How the store's drop lets go of its connectors, from the device backend
    /// the process selected.
    teardown: Teardown,
    /// Transfers still pending past [`TRANSFER_DEADLINE`], exported as the
    /// `transfers_past_deadline` gauge.
    past_deadline: Arc<AtomicU64>,
    /// Per replica, per connector group: the devices a load copies on to
    /// under decode context parallelism smaller than TP. Empty without.
    mirrors: Vec<Vec<DkvGroupMirrors>>,
    /// The copy engine the mirrors' copies run on; set with `mirrors`.
    copier: Option<SharedCopier>,
    mirror_counters: Arc<MirrorCounters>,
    /// The replicas whose admission bring-up deferred.
    deferred: DeferredReplicas,
}

/// The replicas a bring-up deferred, and whether their attach watch is armed.
#[derive(Default)]
struct DeferredReplicas {
    replicas: Vec<u32>,
    watched: AtomicBool,
}

impl ConnectorStore {
    /// Bring up one connector per leaf for each replica: `(buffers, control
    /// plane)` per replica, built with [`crate::fabric_glue`]. An arena layout
    /// needs the shared `fabric`; the whole arenas are registered on it before
    /// any handshake.
    ///
    /// # Errors
    /// An arena layout without a fabric or with an unregistrable arena, a
    /// registration failure, or a connector that fails to build or handshake.
    pub fn bring_up(
        replicas: &[(DkvDeviceBuffers, DkvControlPlane)],
        n_pool_leaves: usize,
        fabric: Option<&Arc<Fabric>>,
    ) -> Result<Self> {
        // the selection is made once per process and kept, so asking here
        // returns what the connectors' own devices get
        let teardown = Teardown::for_backend(&dkv_device::backend());

        Self::bring_up_with(replicas, n_pool_leaves, fabric, teardown)
    }

    /// [`bring_up`](Self::bring_up) for an engine that serves while dKV has
    /// no room for it. The first refusal for room comes up degraded rather
    /// than waiting out the admission budget, and every group and replica
    /// after it comes up degraded without a handshake, so a full node costs
    /// the boot one refused handshake. Each degraded connector's heartbeat
    /// poller admits it later with a reconnect. The store keeps the replicas
    /// it deferred ([`deferred_replicas`](Self::deferred_replicas)) for
    /// [`watch_deferred_attach`](Self::watch_deferred_attach).
    ///
    /// # Errors
    /// As [`bring_up`](Self::bring_up). A dKV that is down or unreachable
    /// still fails once the admission budget runs out, provided the control
    /// client connects.
    pub fn bring_up_deferring(
        replicas: &[(DkvDeviceBuffers, DkvControlPlane)],
        n_pool_leaves: usize,
        fabric: Option<&Arc<Fabric>>,
    ) -> Result<Self> {
        let teardown = Teardown::for_backend(&dkv_device::backend());

        Self::bring_up_inner(replicas, n_pool_leaves, fabric, teardown, Handshake::Defer)
    }

    /// The replicas whose admission bring-up deferred, in replica order.
    #[must_use]
    pub fn deferred_replicas(&self) -> &[u32] {
        &self.deferred.replicas
    }

    /// [`bring_up`](Self::bring_up) with the teardown given rather than read
    /// from the selected backend, so a test can bring up either one.
    fn bring_up_with(
        replicas: &[(DkvDeviceBuffers, DkvControlPlane)],
        n_pool_leaves: usize,
        fabric: Option<&Arc<Fabric>>,
        teardown: Teardown,
    ) -> Result<Self> {
        Self::bring_up_inner(replicas, n_pool_leaves, fabric, teardown, Handshake::Wait)
    }

    fn bring_up_inner(
        replicas: &[(DkvDeviceBuffers, DkvControlPlane)],
        n_pool_leaves: usize,
        fabric: Option<&Arc<Fabric>>,
        teardown: Teardown,
        handshake: Handshake,
    ) -> Result<Self> {
        for (buffers, _) in replicas {
            check_arena_bring_up(buffers, fabric.is_some())?;
        }
        if let Some(fabric) = fabric {
            for (buffers, _) in replicas {
                register_on_fabric(fabric, buffers)?;
            }
        }
        let mut group_of_leaf = vec![None; n_pool_leaves];
        if let Some((_, cp)) = replicas.first() {
            for (gi, id) in cp.group_ids.iter().enumerate() {
                if let Some(slot) = usize::try_from(id - 1)
                    .ok()
                    .and_then(|l| group_of_leaf.get_mut(l))
                {
                    *slot = Some(gi);
                }
            }
        }
        // May run inside the caller's Tokio runtime: build and block on a
        // dedicated thread.
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    Self::bring_up_blocking(replicas, group_of_leaf, fabric, teardown, handshake)
                })
                .join()
                .map_err(|_| ConnectorError::Config("dKV bring-up thread panicked".to_owned()))?
        })
    }

    fn bring_up_blocking(
        replicas: &[(DkvDeviceBuffers, DkvControlPlane)],
        group_of_leaf: Vec<Option<usize>>,
        fabric: Option<&Arc<Fabric>>,
        teardown: Teardown,
        mut handshake: Handshake,
    ) -> Result<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(STORE_WORKERS)
            .enable_all()
            .build()
            .map_err(|e| {
                ConnectorError::Config(format!("failed to build dKV Tokio runtime: {e}"))
            })?;
        let cancel = CancellationToken::new();
        let mut planes = Vec::with_capacity(replicas.len());
        let mut deferred = Vec::new();
        for (replica, (buffers, cp)) in (0_u32..).zip(replicas) {
            let groups = runtime.block_on(GroupConnectors::bring_up(
                buffers,
                cp,
                fabric,
                teardown,
                &mut handshake,
            ))?;
            if handshake == Handshake::AlreadyDeferred {
                deferred.push(replica);
            }
            spawn_orphan_drainer(&runtime, &groups, &cancel);
            planes.push(groups);
        }

        // One exporter for every replica of this store. Telemetry keeps each
        // exporter's latest snapshot and diffs the sum of them all.
        let hints_held = Arc::new(AtomicU64::new(0));
        let past_deadline = Arc::new(AtomicU64::new(0));
        spawn_metrics_exporter(&runtime, &planes, &hints_held, &past_deadline, &cancel);

        Ok(Self {
            replicas: planes.into_iter().map(Mutex::new).collect(),
            group_of_leaf,
            rung_saves: replicas
                .iter()
                .map(|(_, cp)| cp.rung_saves())
                .find(|r| r.holds())
                .unwrap_or_default(),
            rt: Arc::new(Rt(Some(runtime))),
            cancel,
            teardown,
            past_deadline,
            mirrors: Vec::new(),
            copier: None,
            mirror_counters: Arc::new(MirrorCounters::default()),
            deferred: DeferredReplicas {
                replicas: deferred,
                watched: AtomicBool::new(false),
            },
        })
    }

    /// Watches the replicas [`bring_up_deferring`](Self::bring_up_deferring)
    /// deferred until each has attached: every one of its groups has been
    /// admitted once, which only the poller's reconnect does for a deferred
    /// connector. Each attach records `attached` with reason `late`, and the
    /// last one sets `max.dkv.tier.attached`. Called once the tier is in
    /// service, so a bring-up that fails after the store records nothing. Only
    /// the first call arms the watch. The watch holds only the health flags,
    /// and stops at the store's drop.
    pub fn watch_deferred_attach(&self) {
        self.watch_deferred_attach_recording(record_dkv_tier_bring_up);
    }

    /// [`watch_deferred_attach`](Self::watch_deferred_attach), handing each
    /// late attach to `record`.
    fn watch_deferred_attach_recording(&self, record: impl Fn(DkvTierOutcome) + Send + 'static) {
        if self.deferred.replicas.is_empty() || self.deferred.watched.swap(true, Ordering::AcqRel) {
            return;
        }

        let mut waiting = Vec::with_capacity(self.deferred.replicas.len());
        for &replica in &self.deferred.replicas {
            let Some(plane) = self.plane(replica) else {
                tracing::warn!(replica, "dKV deferred a replica the store does not hold");
                continue;
            };
            let healths = plane
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .health_handles();
            if healths.is_empty() {
                // all() over no groups is true, which would report an attach
                // with nothing serving
                tracing::warn!(
                    replica,
                    "dKV deferred a replica with no groups; not watching it"
                );
                continue;
            }
            waiting.push(WaitingReplica::new(replica, healths));
        }
        let Some(first) = waiting.first().and_then(|w| self.plane(w.replica)) else {
            tracing::warn!(
                deferred = ?self.deferred.replicas,
                "None of the deferred dKV replicas can be watched, so no late attach is recorded"
            );
            return;
        };

        let watch = self.rt.get().spawn(watch_attach(
            DeferredAttach { waiting },
            self.cancel.clone(),
            record,
        ));
        // any replica's set would do: each aborts its tracked tasks at teardown
        first
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .track_detached(&watch);
    }

    /// Copies every load on to `mirrors` (per replica, per connector group,
    /// from [`crate::fabric_glue::replica_mirrors`]) through `copier`, the
    /// engine's side-stream copy engine. A load then lands only once its
    /// mirrors' copies are done, so the pool never hands a DCP group a page
    /// another group's load left stale.
    ///
    /// # Errors
    /// `mirrors` does not name every replica and connector group.
    pub fn with_mirrors(
        mut self,
        mirrors: Vec<Vec<DkvGroupMirrors>>,
        copier: Box<dyn PeerCopyEngine>,
    ) -> Result<Self> {
        let groups = self.group_of_leaf.iter().flatten().count();
        if mirrors.len() != self.replicas.len() || mirrors.iter().any(|m| m.len() != groups) {
            return Err(ConnectorError::Config(format!(
                "dKV mirrors name {} replica(s) of {:?} group(s) for {} replica(s) of {groups}",
                mirrors.len(),
                mirrors.iter().map(Vec::len).collect::<Vec<_>>(),
                self.replicas.len(),
            )));
        }
        self.mirrors = mirrors;
        self.copier = Some(Arc::new(Mutex::new(copier)));
        Ok(self)
    }

    /// The copies that carry a landed load of `dst` on group `gi` of
    /// `replica` to its mirrors, `None` without any.
    fn fanout(&self, replica: u32, gi: usize, dst: &[u32]) -> Option<Fanout> {
        let mirrors = self.mirrors.get(replica as usize)?.get(gi)?;
        let engine = self.copier.as_ref()?;
        if mirrors.is_empty() || dst.is_empty() {
            return None;
        }
        let copies = mirrors.copies(dst);
        let pages = (dst.len() * mirrors.units.len()) as u64;
        Some(Fanout {
            copier: Arc::clone(engine),
            copies,
            fences: None,
            pages,
            bytes: pages * mirrors.page_bytes as u64,
            counters: Arc::clone(&self.mirror_counters),
        })
    }

    fn group(&self, leaf: LeafId) -> Option<usize> {
        self.group_of_leaf.get(leaf.index()).copied().flatten()
    }

    /// The store's asks for `asks`, with the slot of `asks` each answers; a
    /// leaf with no connector group is left out.
    fn resident_asks(&self, asks: &[LeafLookup<'_>]) -> (Vec<usize>, Vec<ResidentAsk>) {
        asks.iter()
            .enumerate()
            .filter_map(|(slot, ask)| {
                let group = self.group(ask.leaf)?;
                Some((
                    slot,
                    ResidentAsk {
                        group,
                        hashes: ask.hashes.to_vec(),
                        positions: chain_positions(ask.page_indices),
                    },
                ))
            })
            .unzip()
    }

    fn plane(&self, replica: u32) -> Option<&Mutex<GroupConnectors>> {
        self.replicas.get(replica as usize)
    }

    /// A posted load of group `gi` into `pages` as the [`LeafStore`] reports
    /// it: the handle when every page posted, else a failure that still
    /// carries any handle in flight.
    fn as_store_result(
        &self,
        posted: PostedLoad,
        replica: u32,
        gi: usize,
        pages: &[u32],
    ) -> std::result::Result<Box<dyn StoreHandle>, PostFailure> {
        // only a complete load is ever used, so only it is mirrored
        let fanout = if posted.complete {
            self.fanout(replica, gi, pages)
        } else {
            None
        };
        let handle = (!posted.handles.is_empty()).then(|| {
            let mut h = DkvHandle::new(Arc::clone(&self.rt), posted.handles, &self.past_deadline);
            h.source = posted.source;
            h.remote = posted.remote;
            h.fanout = fanout;
            Box::new(h) as Box<dyn StoreHandle>
        });
        match (posted.complete, handle) {
            (true, Some(h)) => Ok(h),
            (_, in_flight) => Err(PostFailure {
                reason: "dKV did not post every page of the load".to_owned(),
                posted: posted.posted,
                in_flight,
            }),
        }
    }

    /// Cancels or aborts every task that holds a connector clone, waits at
    /// most `within` for the runtime to give the clones back, and drops each
    /// connector it then holds alone before it returns. The store's drop calls
    /// this with [`RELEASE_WITHIN`] under [`Teardown::Release`], and a later
    /// call finds nothing left.
    fn release_connectors(&mut self, within: Duration) {
        self.cancel.cancel();

        // dropping each replica's set aborts the tasks that hold its connectors
        let connectors: Vec<_> = std::mem::take(&mut self.replicas)
            .into_iter()
            .flat_map(|plane| {
                plane
                    .into_inner()
                    .unwrap_or_else(PoisonError::into_inner)
                    .into_connectors()
            })
            .collect();

        // the wait and the drops run with no runtime entered, as the data
        // plane's calls do, although nothing in them needs that today (see
        // `on_plain_thread`). a panic is contained here as the runtime contained
        // one in a task, because unwinding out of a drop that runs during
        // another unwind aborts
        let released = std::panic::catch_unwind(AssertUnwindSafe(|| {
            on_plain_thread(move || {
                let Release { waited, stragglers } = release_when_sole_owner(connectors, within);

                // the stragglers drop with this closure, so only their count
                // reaches the caller's thread
                (waited, stragglers.len())
            })
        }));

        match released {
            Ok((_, 0)) => {}
            Ok((waited, stragglers)) => tracing::warn!(
                stragglers,
                waited_ms = waited.as_millis(),
                "Runtime tasks still held dKV connectors at teardown, so each drops when its last task ends"
            ),
            Err(_) => tracing::error!("Releasing the dKV connectors at teardown panicked"),
        }
    }
}

impl Drop for ConnectorStore {
    /// Under [`Teardown::Release`], drops every connector before the store's
    /// drop returns and before the runtime shuts down. Every task that holds a
    /// connector clone is cancelled or aborted first, and the runtime gives
    /// each clone back as it retires the task. A connector's own `Drop` drains
    /// its copy lanes and, for the last connector on a same-host slab, unpins
    /// and unmaps it, so that work finishes before `Engine::shutdown` releases
    /// the fabric and the device context. Left to a runtime worker, it would
    /// race that release, which on the driver backend aborts the process.
    /// [`RELEASE_WITHIN`] bounds only the wait for the clones, not those drops,
    /// and a connector a task still holds past it drops where that task ends.
    ///
    /// The drop must not run on a worker of `rt`, the store's own runtime.
    /// There the wait would hold a thread the aborted tasks retire on, and a
    /// task pinned to that worker would make teardown sit out the whole of
    /// [`RELEASE_WITHIN`] and leave its connector a straggler.
    /// `Engine::shutdown` drops the store from the engine thread.
    ///
    /// Under [`Teardown::Detach`] the drop only cancels the store's token, as
    /// it did before the driver backend, and each connector drops on the
    /// runtime worker where its last task ends.
    fn drop(&mut self) {
        match self.teardown {
            Teardown::Release => self.release_connectors(RELEASE_WITHIN),
            Teardown::Detach => self.cancel.cancel(),
        }
    }
}

/// A deferred replica the watch waits on: its groups' health flags, and which
/// of them have been healthy once.
struct WaitingReplica {
    replica: u32,
    healths: Vec<Arc<AtomicBool>>,
    admitted: Vec<bool>,
}

impl WaitingReplica {
    fn new(replica: u32, healths: Vec<Arc<AtomicBool>>) -> Self {
        let admitted = vec![false; healths.len()];
        Self {
            replica,
            healths,
            admitted,
        }
    }

    /// Notes the groups healthy now, and returns whether every group has been
    /// healthy once. A group admitted earlier that is degraded again, as after
    /// a dKV restart, stays admitted: its poller reconnects it as any other.
    fn attached(&mut self) -> bool {
        for (admitted, health) in self.admitted.iter_mut().zip(&self.healths) {
            *admitted |= health.load(Ordering::Acquire);
        }
        self.admitted.iter().all(|&admitted| admitted)
    }
}

/// The replicas a bring-up deferred that have not attached yet.
struct DeferredAttach {
    waiting: Vec<WaitingReplica>,
}

impl DeferredAttach {
    /// The replicas that attached since the last call, in replica order, each
    /// with whether it was the last one waiting.
    fn attached(&mut self) -> Vec<(u32, bool)> {
        let mut attached = Vec::new();
        self.waiting.retain_mut(|waiting| {
            let done = waiting.attached();
            if done {
                attached.push(waiting.replica);
            }
            !done
        });
        let last = attached.len();
        let none_left = self.waiting.is_empty();
        (1..)
            .zip(attached)
            .map(|(nth, replica)| (replica, none_left && nth == last))
            .collect()
    }

    fn waiting(&self) -> Vec<u32> {
        self.waiting.iter().map(|waiting| waiting.replica).collect()
    }
}

/// Hands each deferred replica's late attach to `record` as the poller's
/// reconnects admit them, until none is left or `cancel` fires.
async fn watch_attach(
    mut deferred: DeferredAttach,
    cancel: CancellationToken,
    record: impl Fn(DkvTierOutcome),
) {
    let started = tokio::time::Instant::now();
    let mut warned = started;

    while !deferred.waiting.is_empty() {
        tokio::select! {
            biased;
            () = cancel.cancelled() => return,
            () = tokio::time::sleep(ATTACH_WATCH_EVERY) => {}
        }

        for (replica, every_replica) in deferred.attached() {
            record(DkvTierOutcome::AttachedLate {
                replica,
                every_replica,
            });
            tracing::info!(
                replica,
                waited_s = started.elapsed().as_secs(),
                every_replica,
                "dKV admitted this replica; its tier attached without a restart"
            );
        }
        if !deferred.waiting.is_empty() && warned.elapsed() >= ATTACH_WAIT_WARN_EVERY {
            warned = tokio::time::Instant::now();
            tracing::warn!(
                waiting = ?deferred.waiting(),
                waited_s = started.elapsed().as_secs(),
                "dKV has not admitted these replicas yet; they serve without the tier until it does"
            );
        }
    }
}

/// How often [`release_when_sole_owner`] checks whether the other holders have
/// let go. Teardown runs once, so a short sleep costs nothing.
const RELEASE_POLL: Duration = Duration::from_millis(1);

/// What [`release_when_sole_owner`] left behind.
#[derive(Debug)]
struct Release<T> {
    /// Time spent waiting on the other holders, not counting the drops.
    waited: Duration,
    /// The values another holder still referenced when the wait ran out. Once
    /// the caller lets go, each drops wherever its last holder does.
    stragglers: Vec<Arc<T>>,
}

/// Drops each of `owned` on the calling thread as soon as it holds the last
/// strong reference, so the value's `Drop` runs and finishes before this
/// returns. It waits at most `wait` for the other holders to let go, and only
/// the waiting counts against it, so a slow `Drop` cannot use up the time the
/// other holders get.
fn release_when_sole_owner<T>(owned: Vec<Arc<T>>, wait: Duration) -> Release<T> {
    let mut held = owned;
    let mut waited = Duration::ZERO;

    loop {
        // `try_unwrap` succeeds only for the last strong reference and is atomic
        // against a `Weak` upgrade, so a value it hands out drops here and nowhere else
        let mut shared = Vec::with_capacity(held.len());
        for value in held {
            match Arc::try_unwrap(value) {
                Ok(sole) => drop(sole),
                Err(value) => shared.push(value),
            }
        }
        held = shared;

        if held.is_empty() || waited >= wait {
            return Release {
                waited,
                stragglers: held,
            };
        }

        let slept = Instant::now();
        std::thread::sleep(RELEASE_POLL);
        waited += slept.elapsed();
    }
}

/// Page indices as the chain positions the connector checks a hint against.
fn chain_positions(page_indices: &[u32]) -> Vec<usize> {
    page_indices.iter().map(|&index| index as usize).collect()
}

fn refuse(reason: &str) -> PostFailure {
    PostFailure {
        reason: reason.to_owned(),
        posted: 0,
        in_flight: None,
    }
}

impl LeafStore for ConnectorStore {
    fn rung_saves(&self) -> RungSaves {
        self.rung_saves
    }

    fn lookup(&self, replica: u32, leaf: LeafId, hashes: &[u64]) -> Option<Vec<bool>> {
        self.lookup_hinted(replica, leaf, hashes, &[], None)
    }

    fn lookup_hinted(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        page_indices: &[u32],
        hint: Option<&[u8]>,
    ) -> Option<Vec<bool>> {
        let gi = self.group(leaf)?;
        let plane = self.plane(replica)?;
        let hashes = hashes.to_vec();
        let positions = chain_positions(page_indices);
        let hint: Option<Arc<[u8]>> = hint.map(Arc::from);
        let keys = hashes.len();
        // The guard is taken inside the closure: it never crosses threads.
        block_on_unnested(
            "lookup",
            || format!("replica={replica} leaf={} keys={keys}", leaf.0),
            |present: &Option<Vec<bool>>| match present {
                Some(present) => format!("hits={}", present.iter().filter(|&&hit| hit).count()),
                None => "unavailable".to_owned(),
            },
            || {
                let locking = probe::time(Probe::DkvPlaneLock);
                let mut groups = plane.lock().ok()?;
                drop(locking);
                self.rt
                    .get()
                    .block_on(groups.lookup_resident(gi, hashes, positions, hint))
            },
        )
    }

    fn post_load(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        dst: &[u32],
    ) -> std::result::Result<Box<dyn StoreHandle>, PostFailure> {
        self.post_load_hinted(replica, leaf, hashes, &[], dst, None)
    }

    fn post_load_hinted(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        page_indices: &[u32],
        dst: &[u32],
        hint: Option<&[u8]>,
    ) -> std::result::Result<Box<dyn StoreHandle>, PostFailure> {
        let hint: Option<Arc<[u8]>> = hint.map(Arc::from);
        let gi = self
            .group(leaf)
            .ok_or_else(|| refuse("leaf has no connector"))?;
        let plane = self
            .plane(replica)
            .ok_or_else(|| refuse("no such replica"))?;
        let pages = dst;
        let (hashes, positions, dst) =
            (hashes.to_vec(), chain_positions(page_indices), dst.to_vec());
        let blocks = dst.len();
        let posted = block_on_unnested(
            "load_post",
            || format!("replica={replica} leaf={} blocks={blocks}", leaf.0),
            |posted: &Option<PostedLoad>| match posted {
                Some(posted) => format!(
                    "transfers={} complete={}",
                    posted.handles.len(),
                    posted.complete
                ),
                None => "lock_poisoned".to_owned(),
            },
            || {
                let locking = probe::time(Probe::DkvPlaneLock);
                let mut groups = plane.lock().ok()?;
                drop(locking);
                Some(self.rt.get().block_on(groups.post_resident_load(
                    gi,
                    hashes,
                    positions,
                    dst,
                    hint.clone(),
                )))
            },
        )
        .ok_or_else(|| refuse("connector lock poisoned"))?;
        self.as_store_result(posted, replica, gi, pages)
    }

    /// Asks every leaf at once: one presence round for the request, the
    /// leaves' queries in flight together, under one plane lock.
    fn lookup_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<Option<Vec<bool>>> {
        let mut out: Vec<Option<Vec<bool>>> = vec![None; asks.len()];
        let Some(plane) = self.plane(replica) else {
            return out;
        };
        let (slots, groups) = self.resident_asks(asks);
        if groups.is_empty() {
            return out;
        }
        let hint: Option<Arc<[u8]>> = hint.map(Arc::from);
        let leaves = groups.len();
        let keys: usize = groups.iter().map(|g| g.hashes.len()).sum();
        // The guard is taken inside the closure: it never crosses threads. It
        // covers only building the round, so posts are not held up behind the
        // presence RPCs.
        let masks = block_on_unnested(
            "lookup",
            || format!("replica={replica} leaves={leaves} keys={keys}"),
            |masks: &Option<Vec<Option<Vec<bool>>>>| match masks {
                Some(masks) => format!(
                    "hits={}",
                    masks
                        .iter()
                        .flatten()
                        .map(|m| m.iter().filter(|&&hit| hit).count())
                        .sum::<usize>()
                ),
                None => "lock_poisoned".to_owned(),
            },
            || {
                let locking = probe::time(Probe::DkvPlaneLock);
                let round = plane.lock().ok()?.lookup_round(groups, hint.as_ref());
                drop(locking);
                Some(self.rt.get().block_on(round))
            },
        );
        for (slot, mask) in slots.into_iter().zip(masks.unwrap_or_default()) {
            out[slot] = mask;
        }
        out
    }

    /// [`lookup_leaves`](LeafStore::lookup_leaves) run as a task of the
    /// store's runtime: the caller holds the plane's lock only to build the
    /// round, and reads the answer when it admits the request.
    fn prefetch_leaves(
        &self,
        replica: u32,
        asks: &[LeafLookup<'_>],
        hint: Option<&[u8]>,
    ) -> Box<dyn PendingLookup> {
        let missed =
            || -> Box<dyn PendingLookup> { Box::new(AnsweredLookup(vec![None; asks.len()])) };
        let Some(plane) = self.plane(replica) else {
            return missed();
        };
        let (slots, groups) = self.resident_asks(asks);
        if groups.is_empty() {
            return missed();
        }
        let hint: Option<Arc<[u8]>> = hint.map(Arc::from);
        let locking = probe::time(Probe::DkvPlaneLock);
        let built = plane
            .lock()
            .ok()
            .map(|plane| (plane.lookup_round(groups, hint.as_ref()), plane.tasks()));
        drop(locking);
        let Some((round, tasks)) = built else {
            return missed();
        };
        let task = self.rt.get().spawn(round);
        tasks.track_detached(&task);
        Box::new(SpawnedLookup {
            rt: Arc::clone(&self.rt),
            task,
            slots,
            asks: asks.len(),
        })
    }

    /// Posts every leaf at once without waiting: one lease round for the
    /// request, then each leased leaf's post over its own connector, run on a
    /// task of the store's runtime. Each leaf's handle stays pending until the
    /// round has posted it, then follows its transfer, and reports a short
    /// post through [`StoreHandle::posted`]. A leaf past a short sibling's
    /// reach still posts; the pool releases what lands past the joint depth.
    fn post_load_leaves(
        &self,
        replica: u32,
        loads: &[LeafPost<'_>],
        hint: Option<&[u8]>,
    ) -> Vec<std::result::Result<Box<dyn StoreHandle>, PostFailure>> {
        let Some(plane) = self.plane(replica) else {
            return loads
                .iter()
                .map(|_| Err(refuse("no such replica")))
                .collect();
        };
        let mut out: Vec<Option<std::result::Result<Box<dyn StoreHandle>, PostFailure>>> =
            loads.iter().map(|_| None).collect();
        let mut slots = Vec::with_capacity(loads.len());
        let mut groups = Vec::with_capacity(loads.len());
        let mut targets: Vec<(usize, &[u32])> = Vec::with_capacity(loads.len());
        for (slot, load) in loads.iter().enumerate() {
            let Some(group) = self.group(load.leaf) else {
                out[slot] = Some(Err(refuse("leaf has no connector")));
                continue;
            };
            slots.push(slot);
            targets.push((group, load.dst));
            groups.push(ResidentLoad {
                group,
                hashes: load.hashes.to_vec(),
                positions: chain_positions(load.page_indices),
                dst: load.dst.to_vec(),
            });
        }
        if !groups.is_empty() {
            let hint: Option<Arc<[u8]>> = hint.map(Arc::from);
            // The set's lock covers only building the round: the round itself
            // holds clones, so lookups and saves never wait behind its RPCs.
            let locking = probe::time(Probe::DkvPlaneLock);
            let built = plane
                .lock()
                .ok()
                .map(|plane| (plane.load_round(groups, hint.as_ref()), plane.tasks()));
            drop(locking);
            match built {
                Some((round, tasks)) => {
                    let slot = Arc::new(Mutex::new(RoundSlot::Running));
                    let fill = RoundFill(Arc::clone(&slot));
                    let task = self.rt.get().spawn(async move { fill.finish(round.await) });
                    tasks.track_detached(&task);
                    for (index, (at, (gi, pages))) in slots.into_iter().zip(targets).enumerate() {
                        out[at] = Some(Ok(Box::new(DeferredLoad {
                            round: Arc::clone(&slot),
                            index,
                            rt: Arc::clone(&self.rt),
                            state: Deferred::Waiting(DeadlineCount::new(Arc::clone(
                                &self.past_deadline,
                            ))),
                            short: None,
                            fanout: self.fanout(replica, gi, pages),
                        })));
                    }
                }
                None => {
                    for at in slots {
                        out[at] = Some(Err(refuse("connector lock poisoned")));
                    }
                }
            }
        }
        out.into_iter()
            .map(|r| r.unwrap_or_else(|| Err(refuse("dKV returned no post for the leaf"))))
            .collect()
    }

    fn post_save(
        &self,
        replica: u32,
        leaf: LeafId,
        hashes: &[u64],
        src: &[u32],
        placement_keys: &[u64],
    ) -> std::result::Result<Box<dyn StoreHandle>, PostFailure> {
        if src.len() != hashes.len() || placement_keys.len() != hashes.len() {
            return Err(refuse(
                "a save needs one source page and one placement key per block",
            ));
        }
        let gi = self
            .group(leaf)
            .ok_or_else(|| refuse("leaf has no connector"))?;
        let plane = self
            .plane(replica)
            .ok_or_else(|| refuse("no such replica"))?;
        let ops: Vec<DkvBlockOp> = src
            .iter()
            .zip(hashes)
            .zip(placement_keys)
            .map(|((&page, &block_key), &placement_key)| DkvBlockOp {
                page_id: page as usize,
                block_key,
                placement_key,
            })
            .collect();
        let work = [DkvGroupBlockOps {
            group_index: gi,
            ops,
            ..DkvGroupBlockOps::default()
        }];
        // The set's lock covers only building the post: the RPCs run on a task
        // of the store's runtime, so a save never blocks the engine loop.
        let locking = probe::time(Probe::DkvPlaneLock);
        let built = plane.lock().ok().map(|groups| {
            (
                groups.offload_round(&work, self.rt.get().handle()),
                groups.tasks(),
            )
        });
        drop(locking);
        let (round, tasks) = built.ok_or_else(|| refuse("connector lock poisoned"))?;
        let round = round.ok_or_else(|| refuse("dKV posted no offload"))?;
        let slot = Arc::new(Mutex::new(SaveSlot::Running));
        let fill = SaveFill(Arc::clone(&slot));
        let task = self.rt.get().spawn(async move { fill.finish(round.await) });
        tasks.track_detached(&task);
        Ok(Box::new(DeferredSave {
            slot,
            rt: Arc::clone(&self.rt),
            state: Deferred::Waiting(DeadlineCount::new(Arc::clone(&self.past_deadline))),
        }))
    }

    fn touch(&self, replica: u32, leaf: LeafId, hashes: &[u64], sources: &[Arc<DkvSource>]) {
        let (Some(gi), Some(plane)) = (self.group(leaf), self.plane(replica)) else {
            return;
        };
        // Never waits: a busy plane skips the touch, as a busy connector does.
        let Some(rpc) = plane
            .try_lock()
            .ok()
            .and_then(|g| g.touch(gi, hashes, sources))
        else {
            return;
        };
        self.rt.get().spawn(rpc);
    }
}

/// Runs `f` where no Tokio runtime is entered. That is the calling thread when
/// it is a plain one, and otherwise a scoped thread joined before this returns,
/// as [`block_on_unnested`] does for the data plane's calls. Nothing a
/// connector's drop runs today needs this, so it is defensive. A later
/// `block_on` or runtime drop inside that drop would otherwise panic when
/// `Engine::shutdown` drops the store inside its own `block_on`.
fn on_plain_thread<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    if tokio::runtime::Handle::try_current().is_err() {
        return f();
    }

    std::thread::scope(|scope| scope.spawn(f).join().expect("dKV teardown thread panicked"))
}

#[cfg(test)]
#[path = "reconnect_tests.rs"]
mod reconnect_tests;

#[cfg(test)]
mod tests {
    use std::{
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicU64, Ordering},
        },
        time::{Duration, Instant},
    };

    use super::{
        DeadlineCount, Deferred, DeferredAttach, DeferredLoad, DeferredSave, HandleState, Mutex,
        RoundFill, RoundSlot, Rt, SaveFill, SaveSlot, StoreHandle, TRANSFER_DEADLINE,
        WaitingReplica, release_when_sole_owner,
    };

    /// A deferred replica attaches once each of its groups has been healthy,
    /// even if not all at once, and only the last replica to attach says so.
    #[test]
    fn a_deferred_replica_attaches_once_every_group_was_healthy_once() {
        let flags = |n: usize| -> Vec<Arc<AtomicBool>> {
            (0..n).map(|_| Arc::new(AtomicBool::new(false))).collect()
        };
        let (first, second) = (flags(2), flags(1));
        let mut deferred = DeferredAttach {
            waiting: vec![
                WaitingReplica::new(1, first.clone()),
                WaitingReplica::new(3, second.clone()),
            ],
        };
        assert!(deferred.attached().is_empty());

        // one group admitted, then degraded again before its sibling is
        first[0].store(true, Ordering::Release);
        assert!(deferred.attached().is_empty());
        first[0].store(false, Ordering::Release);
        first[1].store(true, Ordering::Release);
        assert_eq!(deferred.attached(), [(1, false)], "replica 3 still waits");
        assert_eq!(deferred.waiting(), [3]);

        second[0].store(true, Ordering::Release);
        assert_eq!(deferred.attached(), [(3, true)]);
        assert!(
            deferred.attached().is_empty(),
            "each attach is reported once"
        );
    }

    /// Replicas that attach in the same pass are reported in order, and only
    /// the last says every replica is in.
    #[test]
    fn replicas_attaching_together_report_every_replica_once() {
        let healthy = || vec![Arc::new(AtomicBool::new(true))];
        let mut deferred = DeferredAttach {
            waiting: vec![
                WaitingReplica::new(0, healthy()),
                WaitingReplica::new(2, healthy()),
            ],
        };

        assert_eq!(deferred.attached(), [(0, false), (2, true)]);
    }

    /// A round whose task ends without finishing, as an aborted or panicking
    /// one does, leaves its leaves doomed for good: what it posted may still
    /// write their landing pages, so they never go terminal and stay pinned.
    /// Inside its deadline it does not count in the gauge yet.
    #[test]
    fn a_lost_round_leaves_its_loads_doomed_for_good() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let gauge = Arc::new(AtomicU64::new(0));
        let slot = Arc::new(Mutex::new(RoundSlot::Running));
        let mut load = DeferredLoad {
            round: Arc::clone(&slot),
            index: 0,
            rt: Arc::new(Rt(Some(runtime))),
            state: Deferred::Waiting(DeadlineCount::new(Arc::clone(&gauge))),
            short: None,
            fanout: None,
        };
        assert_eq!(load.poll(), HandleState::Pending, "the round is running");

        drop(RoundFill(Arc::clone(&slot)));

        for _ in 0..3 {
            assert_eq!(load.poll(), HandleState::Doomed);
        }
        assert_eq!(gauge.load(Ordering::Relaxed), 0, "inside its deadline");
    }

    #[test]
    fn a_lost_save_keeps_its_source_pages_pinned_for_good() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let gauge = Arc::new(AtomicU64::new(0));
        let slot = Arc::new(Mutex::new(SaveSlot::Running));
        let mut save = DeferredSave {
            slot: Arc::clone(&slot),
            rt: Arc::new(Rt(Some(runtime))),
            state: Deferred::Waiting(DeadlineCount::new(Arc::clone(&gauge))),
        };
        assert_eq!(save.poll(), HandleState::Pending);

        drop(SaveFill(slot));

        for _ in 0..3 {
            assert_eq!(save.poll(), HandleState::Doomed);
        }
        assert_eq!(gauge.load(Ordering::Relaxed), 0, "inside its deadline");
    }

    /// A transfer already counted while its task ran stays counted once, not
    /// twice, when the task turns out lost.
    #[test]
    fn a_transfer_counted_while_waiting_counts_once_when_lost() {
        let gauge = Arc::new(AtomicU64::new(0));
        let slot = Arc::new(Mutex::new(SaveSlot::Running));
        let mut save = DeferredSave {
            slot: Arc::clone(&slot),
            rt: Arc::new(Rt(Some(
                tokio::runtime::Builder::new_current_thread()
                    .build()
                    .unwrap(),
            ))),
            state: Deferred::Waiting(DeadlineCount {
                posted_at: Instant::now()
                    .checked_sub(TRANSFER_DEADLINE)
                    .expect("the monotonic clock has run past one deadline"),
                gauge: Arc::clone(&gauge),
                counted: false,
            }),
        };
        assert_eq!(save.poll(), HandleState::Pending);
        assert_eq!(gauge.load(Ordering::Relaxed), 1, "counted while waiting");

        drop(SaveFill(slot));

        assert_eq!(save.poll(), HandleState::Doomed);
        assert_eq!(save.poll(), HandleState::Doomed);
        assert_eq!(gauge.load(Ordering::Relaxed), 1, "still counted once");

        drop(save);
        assert_eq!(gauge.load(Ordering::Relaxed), 0);
    }

    /// A lost load or save never ends, so like a hung transfer it counts in
    /// the gauge once past its deadline, the only metric its pinned pages
    /// show up in, and stops counting when its handle is dropped.
    #[test]
    fn a_lost_transfer_counts_past_its_deadline() {
        let gauge = Arc::new(AtomicU64::new(0));
        let posted_long_ago = || DeadlineCount {
            posted_at: Instant::now()
                .checked_sub(TRANSFER_DEADLINE)
                .expect("the monotonic clock has run past one deadline"),
            gauge: Arc::clone(&gauge),
            counted: false,
        };
        let rt = || {
            Arc::new(Rt(Some(
                tokio::runtime::Builder::new_current_thread()
                    .build()
                    .unwrap(),
            )))
        };

        let round = Arc::new(Mutex::new(RoundSlot::Running));
        let mut load = DeferredLoad {
            round: Arc::clone(&round),
            index: 0,
            rt: rt(),
            state: Deferred::Waiting(posted_long_ago()),
            short: None,
            fanout: None,
        };
        drop(RoundFill(round));
        assert_eq!(load.poll(), HandleState::Doomed);
        assert_eq!(gauge.load(Ordering::Relaxed), 1, "the lost load counts");

        let slot = Arc::new(Mutex::new(SaveSlot::Running));
        let mut save = DeferredSave {
            slot: Arc::clone(&slot),
            rt: rt(),
            state: Deferred::Waiting(posted_long_ago()),
        };
        drop(SaveFill(slot));
        assert_eq!(save.poll(), HandleState::Doomed);
        assert_eq!(save.poll(), HandleState::Doomed);
        assert_eq!(gauge.load(Ordering::Relaxed), 2, "each counts once");

        drop((load, save));
        assert_eq!(gauge.load(Ordering::Relaxed), 0, "a drop stops counting");
    }

    /// A transfer that never ends counts in the gauge once it is pending past
    /// the deadline, once however often it is polled, and stops counting once
    /// it is terminal. One dropped while counted stops counting too.
    #[test]
    fn a_transfer_pending_past_its_deadline_counts_until_it_ends() {
        let gauge = Arc::new(AtomicU64::new(0));
        let mut hung = DeadlineCount::new(Arc::clone(&gauge));
        let posted = hung.posted_at;
        assert_eq!(TRANSFER_DEADLINE, Duration::from_secs(30));

        hung.observe(true, posted + Duration::from_millis(29_999));
        assert_eq!(gauge.load(Ordering::Relaxed), 0, "inside its deadline");

        hung.observe(true, posted + TRANSFER_DEADLINE);
        hung.observe(true, posted + TRANSFER_DEADLINE * 2);
        assert_eq!(gauge.load(Ordering::Relaxed), 1, "counted once");

        hung.observe(false, posted + TRANSFER_DEADLINE * 3);
        assert_eq!(gauge.load(Ordering::Relaxed), 0, "terminal stops counting");

        let mut dropped = DeadlineCount::new(Arc::clone(&gauge));
        let late = Instant::now() + TRANSFER_DEADLINE;
        dropped.observe(true, late);
        assert_eq!(gauge.load(Ordering::Relaxed), 1);

        drop(dropped);
        assert_eq!(gauge.load(Ordering::Relaxed), 0, "a drop stops counting");
    }

    /// The thread a [`DropSite`] dropped on, once it has.
    type Site = Arc<std::sync::Mutex<Option<std::thread::ThreadId>>>;

    /// Records the thread its `Drop` ran on.
    struct DropSite(Site);

    impl DropSite {
        fn watched() -> (Arc<Self>, Site) {
            let site = Site::default();
            (Arc::new(Self(Arc::clone(&site))), site)
        }
    }

    impl Drop for DropSite {
        fn drop(&mut self) {
            *self.0.lock().unwrap() = Some(std::thread::current().id());
        }
    }

    /// A clone a runtime task still holds is waited out, and the value then
    /// drops on the calling thread before the release returns. This is what
    /// keeps a connector's lane drain off the runtime worker at teardown.
    #[test]
    fn a_release_waits_out_a_task_clone_and_drops_on_the_calling_thread() {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_time()
            .build()
            .unwrap();
        let (owned, dropped_on) = DropSite::watched();
        let held_by_task = Arc::clone(&owned);
        runtime.spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            drop(held_by_task);
        });

        let released = release_when_sole_owner(vec![owned], Duration::from_secs(5));

        assert!(
            released.stragglers.is_empty(),
            "the task let go well inside the wait"
        );
        assert_eq!(
            *dropped_on.lock().unwrap(),
            Some(std::thread::current().id()),
            "the value must have dropped on the releasing thread by the time the release returns"
        );
    }

    /// Past the wait, a value something else still holds comes back undropped,
    /// while a value nothing else held still drops on the calling thread.
    #[test]
    fn a_release_hands_back_what_is_still_held_past_its_wait() {
        let (sole, sole_dropped_on) = DropSite::watched();
        let (shared, shared_dropped_on) = DropSite::watched();
        let held_elsewhere = Arc::clone(&shared);

        let released = release_when_sole_owner(vec![sole, shared], Duration::from_millis(20));

        assert_eq!(released.stragglers.len(), 1);
        assert!(Arc::ptr_eq(&released.stragglers[0], &held_elsewhere));
        assert!(released.waited >= Duration::from_millis(20));
        assert_eq!(
            *sole_dropped_on.lock().unwrap(),
            Some(std::thread::current().id())
        );
        assert!(
            shared_dropped_on.lock().unwrap().is_none(),
            "a straggler must not be dropped while another holder keeps it"
        );
    }

    /// Lets go of `other`, then sleeps in its `Drop`, as a connector
    /// unpinning a large slab does.
    struct SlowDrop {
        took: Duration,
        other: Option<Arc<SlowDrop>>,
    }

    impl Drop for SlowDrop {
        fn drop(&mut self) {
            self.other.take();
            std::thread::sleep(self.took);
        }
    }

    /// Only the waiting counts against the bound. A slow drop of one value must
    /// not use up the time another holder gets to let go of the next, and the
    /// time reported is the time spent waiting.
    #[test]
    fn a_slow_drop_does_not_use_up_the_wait() {
        let held = Arc::new(SlowDrop {
            took: Duration::ZERO,
            other: None,
        });
        let slow = Arc::new(SlowDrop {
            took: Duration::from_millis(300),
            other: Some(Arc::clone(&held)),
        });

        let released = release_when_sole_owner(vec![held, slow], Duration::from_millis(50));

        assert!(
            released.stragglers.is_empty(),
            "the other holder let go during the slow drop, inside the wait"
        );
        assert!(
            released.waited < Duration::from_millis(300),
            "waited {:?} counts the slow drop",
            released.waited
        );
    }
}
