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
//! What moves the bytes: one-sided reads from a peer's registered memory (KV
//! pages, or an encoder's embedding rows), plus small notifications between
//! engines.
//!
//! [`LoopbackTransport`] copies host memory between engines in one process, for
//! CPU tests of the whole hand-off. The NIXL transport (`nixl` feature) reads
//! VRAM across hosts through `dkv-fabric`.

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use crate::{
    handle::DeviceAgent,
    post::{PartPhase, PartSlot, aggregate},
};

/// Which memory one side of a read addresses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MemKind {
    /// GPU memory: every KV read, and an encoder's rows that never left its
    /// GPU.
    #[default]
    Vram,
    /// Host memory.
    Dram,
}

/// The memory every part of one read moves between.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadMemory {
    pub local: MemKind,
    pub remote: MemKind,
}

/// Which traffic a read or an attach carries. Both kinds can share one
/// transport's workers, so its metrics carry the class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TrafficClass {
    /// A prefill/decode KV hand-off.
    #[default]
    Kv,
    /// An encoder's embedding rows.
    Media,
}

impl TrafficClass {
    /// The `class` label on the `max.disagg.post_*` and attach metrics.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Kv => "kv",
            Self::Media => "media",
        }
    }
}

/// How a read posts, beyond its parts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadOptions {
    pub memory: ReadMemory,
    pub class: TrafficClass,
}

/// Memory only this engine's own reads write, such as the landing of an
/// encoder read. No peer addresses it, so it may register after this
/// engine's handles went out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalRegion {
    pub addr: usize,
    pub len: usize,
    pub mem: MemKind,
    /// The local device, as a [`ReadPart::local_device`] names it. Host
    /// memory registers with every device's agent whatever this says.
    pub device: usize,
}

/// One contiguous copy: `len` bytes from the peer's `remote` into `local`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Desc {
    pub local: usize,
    pub remote: usize,
    pub len: usize,
}

/// One local device's share of a read: `descs` copy from the peer's device
/// `remote_device` into this engine's device `local_device`. A data-parallel
/// decoder reads into one replica's devices only, so the two indices differ.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadPart {
    pub local_device: usize,
    pub remote_device: usize,
    pub descs: Vec<Desc>,
}

/// A peer a transport can read from, as its handle describes it.
#[derive(Clone, Copy, Debug)]
pub struct PeerSpec<'a> {
    /// The peer engine's per-process id: a restart under the same agent names
    /// is a different peer.
    pub instance: &'a [u8],
    /// One agent per peer device, in TP order.
    pub devices: &'a [DeviceAgent],
}

/// An attached peer, held while reads from it may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PeerId(pub u64);

/// A posted read, one request per device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TransferId(pub u64);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransferState {
    Pending,
    /// Every part completed.
    Done,
    /// Every part is terminal and at least one failed. Never reported while a
    /// part is still pending: posted RDMA cannot be cancelled, so a partial
    /// failure is not quiescence.
    Failed(String),
}

/// A transport backend. `&self` throughout: the connector shares it.
pub trait KvTransport: Send + Sync {
    /// The backend's name, which a handle carries and a reader must match.
    fn backend(&self) -> String;

    /// This engine's agents, one per device in TP order, for its handles.
    fn local_agents(&self) -> Vec<DeviceAgent>;

    /// Make `peer` reachable, reusing an attachment to the same instance.
    /// Every successful call must be paired with [`Self::detach`].
    ///
    /// # Errors
    /// A description of why the peer cannot be reached.
    fn attach(&self, peer: &PeerSpec<'_>) -> Result<PeerId, String>;

    /// Drop one reference to `peer`.
    fn detach(&self, peer: PeerId);

    /// Queue one read per part, and `notifications[i]` reaches the agent of
    /// `parts[i].remote_device` once that part's data has moved. An empty
    /// notification sends none.
    ///
    /// A transport may post from a worker thread of its own, so the engine
    /// loop never waits on the fabric: this returns once the read is queued,
    /// and anything that goes wrong after that surfaces as
    /// [`TransferState::Failed`] from [`Self::state`]. A part still queued
    /// once `post_by` has passed is failed without being posted.
    ///
    /// # Errors
    /// A description of why nothing was queued: a detached peer or an
    /// unknown device, which the transport can tell at once.
    fn post_read(
        &self,
        peer: PeerId,
        parts: Vec<ReadPart>,
        notifications: Vec<Vec<u8>>,
        post_by: Instant,
    ) -> Result<TransferId, String>;

    /// [`Self::attach`], counted under `class` in the attach metrics.
    ///
    /// # Errors
    /// As [`Self::attach`].
    fn attach_as(&self, peer: &PeerSpec<'_>, class: TrafficClass) -> Result<PeerId, String> {
        let _ = class;
        self.attach(peer)
    }

    /// [`Self::attach_as`] only when `peer` is still attached or held idle,
    /// so the call never pays a first contact. `None` when it would.
    fn attach_warm(&self, peer: &PeerSpec<'_>, class: TrafficClass) -> Option<PeerId> {
        self.attach_as(peer, class).ok()
    }

    /// [`Self::post_read`] with the memory kinds and the traffic class
    /// `options` names. A transport that reads device memory only refuses
    /// any other kind.
    ///
    /// # Errors
    /// As [`Self::post_read`], plus memory this transport cannot address.
    fn post_read_as(
        &self,
        peer: PeerId,
        parts: Vec<ReadPart>,
        notifications: Vec<Vec<u8>>,
        post_by: Instant,
        options: ReadOptions,
    ) -> Result<TransferId, String> {
        if options.memory != ReadMemory::default() {
            return Err("this transport reads device memory only".to_owned());
        }
        self.post_read(peer, parts, notifications, post_by)
    }

    /// Make `region` a place this engine's reads can land.
    ///
    /// # Errors
    /// A description of why the memory could not be registered.
    fn register_local(&self, region: LocalRegion) -> Result<(), String> {
        let _ = region;
        Ok(())
    }

    /// Where `transfer` stands once it leaves [`TransferState::Pending`], or
    /// at `until`, whichever comes first. Blocks the calling thread.
    fn wait(&self, transfer: TransferId, until: Instant) -> TransferState {
        loop {
            let state = self.state(transfer);
            if state != TransferState::Pending || Instant::now() >= until {
                return state;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    /// Stop `transfer` from posting any part a worker has not yet taken up.
    /// A part already posting stays pending until the fabric reports it
    /// terminal; callers still release pages only after [`Self::state`] leaves
    /// [`TransferState::Pending`]. A no-op for a transport that posts inline.
    fn cancel(&self, _transfer: TransferId) {}

    /// [`Self::cancel`], returning whether no part of `transfer` was ever
    /// posted, so nothing can write its local memory: the caller may reuse it
    /// at once. `false` when that cannot be told.
    fn cancel_unposted(&self, transfer: TransferId) -> bool {
        self.cancel(transfer);
        false
    }

    /// Where a posted read stands.
    fn state(&self, transfer: TransferId) -> TransferState;

    /// Drop a terminal transfer's bookkeeping.
    fn forget(&self, transfer: TransferId);

    /// Send `message` to the peer's device-0 agent, with no transfer attached.
    ///
    /// # Errors
    /// A description of why the message was not sent.
    fn notify(&self, peer: PeerId, message: &[u8]) -> Result<(), String>;

    /// Drain the messages peers sent this engine.
    fn take_notifications(&self) -> Vec<Vec<u8>>;
}

/// The in-process stand-in for a network: every [`LoopbackTransport`] built on
/// one fabric can reach the others by agent name.
#[derive(Default)]
pub struct LoopbackFabric {
    inboxes: Mutex<HashMap<String, Vec<Vec<u8>>>>,
}

impl LoopbackFabric {
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn deliver(&self, agent: &str, message: Vec<u8>) -> Result<(), String> {
        let mut inboxes = self.inboxes.lock().expect("loopback inboxes poisoned");
        let inbox = inboxes
            .get_mut(agent)
            .ok_or_else(|| format!("no loopback agent named {agent}"))?;
        inbox.push(message);
        Ok(())
    }
}

struct LoopbackRead {
    peer_agents: Vec<String>,
    parts: Vec<ReadPart>,
    notifications: Vec<Vec<u8>>,
    state: TransferState,
    /// Set when a worker thread posts the read, which then reports through it.
    slot: Option<Arc<PartSlot>>,
}

/// Copy a read's bytes and deliver its notifications, or fail it.
fn run_read(
    fabric: &LoopbackFabric,
    fail_next: &Mutex<bool>,
    copied: &Mutex<Vec<u64>>,
    read: &mut LoopbackRead,
) {
    if std::mem::take(&mut *fail_next.lock().expect("loopback knob poisoned")) {
        read.state = TransferState::Failed("injected loopback failure".into());
        return;
    }
    let mut copied = copied.lock().expect("loopback counter poisoned");
    for part in &read.parts {
        if let Some(total) = copied.get_mut(part.local_device) {
            *total += part.descs.iter().map(|desc| desc.len as u64).sum::<u64>();
        }
        for desc in &part.descs {
            // SAFETY: whoever built the transport took on `new`'s contract
            // for every range a posted `Desc` names.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    desc.remote as *const u8,
                    desc.local as *mut u8,
                    desc.len,
                );
            }
        }
    }
    for (part, message) in read.parts.iter().zip(&read.notifications) {
        if message.is_empty() {
            continue;
        }
        // A peer that went away cannot be told; the read itself succeeded.
        if let Some(agent) = read.peer_agents.get(part.remote_device) {
            let _ = fabric.deliver(agent, message.clone());
        }
    }
    read.state = TransferState::Done;
}

type LoopbackReads = Arc<Mutex<HashMap<TransferId, LoopbackRead>>>;

struct QueuedRead {
    transfer: TransferId,
    slot: Arc<PartSlot>,
    post_by: Instant,
}

#[derive(Default)]
struct PostQueue {
    jobs: VecDeque<QueuedRead>,
    /// Test knob: the worker takes nothing from the queue.
    paused: bool,
    /// Test knob: the worker holds a read it took up, before copying.
    hold_posting: bool,
    shutdown: bool,
}

/// The thread that stands in for NIXL's post workers on a loopback.
struct PostWorker {
    queue: Arc<(Mutex<PostQueue>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl PostWorker {
    fn spawn(
        fabric: Arc<LoopbackFabric>,
        reads: LoopbackReads,
        fail_next: Arc<Mutex<bool>>,
        copied: Arc<Mutex<Vec<u64>>>,
    ) -> Self {
        let queue = Arc::new((Mutex::new(PostQueue::default()), Condvar::new()));
        let shared = Arc::clone(&queue);
        let thread = std::thread::Builder::new()
            .name("loopback-post".to_owned())
            .spawn(move || {
                let (lock, wake) = &*shared;
                loop {
                    let job = {
                        let mut q = lock.lock().expect("loopback post queue poisoned");
                        loop {
                            if q.shutdown {
                                for job in q.jobs.drain(..) {
                                    job.slot.cancel();
                                }
                                return;
                            }
                            if !q.paused && !q.jobs.is_empty() {
                                break;
                            }
                            q = wake.wait(q).expect("loopback post queue poisoned");
                        }
                        q.jobs.pop_front().expect("checked non-empty")
                    };
                    if !job.slot.begin_post() {
                        continue;
                    }
                    if Instant::now() > job.post_by {
                        job.slot.expire();
                        continue;
                    }
                    {
                        let mut q = lock.lock().expect("loopback post queue poisoned");
                        while q.hold_posting && !q.shutdown {
                            q = wake.wait(q).expect("loopback post queue poisoned");
                        }
                    }
                    job.slot.posted();
                    let state = {
                        let mut reads = reads.lock().expect("loopback reads poisoned");
                        match reads.get_mut(&job.transfer) {
                            Some(read) => {
                                run_read(&fabric, &fail_next, &copied, read);
                                read.state.clone()
                            }
                            None => TransferState::Failed("the read was forgotten".into()),
                        }
                    };
                    match state {
                        TransferState::Done => job.slot.done(),
                        TransferState::Failed(why) => job.slot.fail(why),
                        TransferState::Pending => {}
                    }
                }
            })
            .expect("spawn the loopback post worker");
        Self {
            queue,
            thread: Some(thread),
        }
    }

    fn with_queue(&self, f: impl FnOnce(&mut PostQueue)) {
        let (lock, wake) = &*self.queue;
        f(&mut lock.lock().expect("loopback post queue poisoned"));
        wake.notify_all();
    }
}

impl Drop for PostWorker {
    fn drop(&mut self) {
        self.with_queue(|q| q.shutdown = true);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Copies host memory between engines in one process, for CPU tests only.
/// [`LoopbackTransport::new`] is `unsafe`: every read dereferences the raw
/// addresses its descriptors name.
pub struct LoopbackTransport {
    fabric: Arc<LoopbackFabric>,
    agents: Vec<String>,
    peers: Mutex<HashMap<PeerId, (Vec<String>, usize)>>,
    reads: LoopbackReads,
    next_id: AtomicU64,
    /// Test knob: leave posted reads pending until [`Self::complete_reads`].
    hold_reads: Mutex<bool>,
    /// Test knob: fail the next posted read once it runs.
    fail_next: Arc<Mutex<bool>>,
    /// Bytes reads copied into each local device, for tests.
    copied: Arc<Mutex<Vec<u64>>>,
    /// Posts from a thread instead of inline, like the NIXL transport.
    worker: Option<PostWorker>,
}

impl LoopbackTransport {
    /// A transport with one agent per device, registered on `fabric`.
    ///
    /// # Safety
    ///
    /// A read copies each [`Desc`] posted through this transport with
    /// `copy_nonoverlapping(remote, local, len)`. For as long as reads may run,
    /// the caller must keep every such `remote` range readable and every
    /// `local` range writable host memory, keep the two ranges of a `Desc`
    /// disjoint, and keep anything else from accessing a `local` range while a
    /// read runs.
    #[must_use]
    pub unsafe fn new(fabric: Arc<LoopbackFabric>, devices: usize) -> Self {
        // SAFETY: the caller took on this function's contract.
        unsafe { Self::build(fabric, devices, false) }
    }

    /// [`new`](Self::new), except reads copy on a worker thread, so a queued
    /// read is pending until the worker takes it up, as on NIXL. The
    /// [`hold_reads`](Self::hold_reads) knob does not apply; use
    /// [`pause_posting`](Self::pause_posting) and
    /// [`hold_posting`](Self::hold_posting).
    ///
    /// # Safety
    ///
    /// As [`new`](Self::new), with the copies running on another thread.
    #[must_use]
    pub unsafe fn new_async(fabric: Arc<LoopbackFabric>, devices: usize) -> Self {
        // SAFETY: the caller took on this function's contract.
        unsafe { Self::build(fabric, devices, true) }
    }

    unsafe fn build(fabric: Arc<LoopbackFabric>, devices: usize, asynchronous: bool) -> Self {
        let instance = uuid::Uuid::new_v4();
        let agents: Vec<String> = (0..devices)
            .map(|d| format!("loopback-{instance}-d{d}"))
            .collect();
        {
            let mut inboxes = fabric.inboxes.lock().expect("loopback inboxes poisoned");
            for agent in &agents {
                inboxes.insert(agent.clone(), Vec::new());
            }
        }
        let reads: LoopbackReads = Arc::new(Mutex::new(HashMap::new()));
        let fail_next = Arc::new(Mutex::new(false));
        let copied = Arc::new(Mutex::new(vec![0; devices]));
        let worker = asynchronous.then(|| {
            PostWorker::spawn(
                Arc::clone(&fabric),
                Arc::clone(&reads),
                Arc::clone(&fail_next),
                Arc::clone(&copied),
            )
        });
        Self {
            fabric,
            agents,
            peers: Mutex::new(HashMap::new()),
            reads,
            next_id: AtomicU64::new(1),
            hold_reads: Mutex::new(false),
            fail_next,
            copied,
            worker,
        }
    }

    /// Async mode: stop the worker from taking up queued reads until resumed.
    pub fn pause_posting(&self, paused: bool) {
        if let Some(worker) = &self.worker {
            worker.with_queue(|q| q.paused = paused);
        }
    }

    /// Async mode: have the worker hold each read it takes up, in `Posting`,
    /// before it copies, until released.
    pub fn hold_posting(&self, hold: bool) {
        if let Some(worker) = &self.worker {
            worker.with_queue(|q| q.hold_posting = hold);
        }
    }

    /// Leave reads posted from now on pending until [`Self::complete_reads`].
    pub fn hold_reads(&self, hold: bool) {
        *self.hold_reads.lock().expect("loopback knob poisoned") = hold;
    }

    /// Fail the next read when it runs; its notifications are not sent.
    pub fn fail_next_read(&self) {
        *self.fail_next.lock().expect("loopback knob poisoned") = true;
    }

    /// Reads posted and not yet forgotten.
    #[must_use]
    pub fn tracked_reads(&self) -> usize {
        self.reads.lock().expect("loopback reads poisoned").len()
    }

    /// Async mode: reads a worker has taken up and not finished.
    #[must_use]
    pub fn reads_posting(&self) -> usize {
        self.reads
            .lock()
            .expect("loopback reads poisoned")
            .values()
            .filter_map(|read| read.slot.as_ref())
            .filter(|slot| matches!(slot.phase(), PartPhase::Posting | PartPhase::InFlight))
            .count()
    }

    /// Peers attached and not yet detached.
    #[must_use]
    pub fn attached_peers(&self) -> usize {
        self.peers.lock().expect("loopback peers poisoned").len()
    }

    /// Bytes the reads that ran copied into each local device, by device.
    #[must_use]
    pub fn bytes_copied(&self) -> Vec<u64> {
        self.copied
            .lock()
            .expect("loopback counter poisoned")
            .clone()
    }

    /// Run every held read now.
    pub fn complete_reads(&self) {
        let mut reads = self.reads.lock().expect("loopback reads poisoned");
        for read in reads.values_mut() {
            if read.state == TransferState::Pending {
                run_read(&self.fabric, &self.fail_next, &self.copied, read);
            }
        }
    }

    /// Run the held read posted first.
    pub fn complete_oldest_read(&self) {
        let mut reads = self.reads.lock().expect("loopback reads poisoned");
        if let Some((_, read)) = reads
            .iter_mut()
            .filter(|(_, read)| read.state == TransferState::Pending)
            .min_by_key(|(id, _)| id.0)
        {
            run_read(&self.fabric, &self.fail_next, &self.copied, read);
        }
    }
}

impl KvTransport for LoopbackTransport {
    fn backend(&self) -> String {
        "loopback".to_owned()
    }

    fn local_agents(&self) -> Vec<DeviceAgent> {
        self.agents
            .iter()
            .zip(0u64..)
            .map(|(name, device_id)| DeviceAgent {
                name: name.clone(),
                metadata: name.as_bytes().to_vec(),
                device_id,
                region_starts: Vec::new(),
            })
            .collect()
    }

    fn attach(&self, peer: &PeerSpec<'_>) -> Result<PeerId, String> {
        let names: Vec<String> = peer.devices.iter().map(|d| d.name.clone()).collect();
        let mut peers = self.peers.lock().expect("loopback peers poisoned");
        if let Some((id, entry)) = peers.iter_mut().find(|(_, (n, _))| *n == names) {
            entry.1 += 1;
            return Ok(*id);
        }
        let id = PeerId(self.next_id.fetch_add(1, Ordering::Relaxed));
        peers.insert(id, (names, 1));
        Ok(id)
    }

    fn detach(&self, peer: PeerId) {
        let mut peers = self.peers.lock().expect("loopback peers poisoned");
        if let Some(entry) = peers.get_mut(&peer) {
            entry.1 -= 1;
            if entry.1 == 0 {
                peers.remove(&peer);
            }
        }
    }

    fn post_read(
        &self,
        peer: PeerId,
        parts: Vec<ReadPart>,
        notifications: Vec<Vec<u8>>,
        post_by: Instant,
    ) -> Result<TransferId, String> {
        let peer_agents = self
            .peers
            .lock()
            .expect("loopback peers poisoned")
            .get(&peer)
            .map(|(names, _)| names.clone())
            .ok_or_else(|| "read from a detached peer".to_owned())?;
        if parts.iter().any(|part| {
            part.local_device >= self.agents.len() || part.remote_device >= peer_agents.len()
        }) {
            return Err("a read names a device neither engine has".to_owned());
        }
        let slot = self.worker.is_some().then(PartSlot::new);
        let mut read = LoopbackRead {
            peer_agents,
            parts,
            notifications,
            state: TransferState::Pending,
            slot: slot.clone(),
        };
        if slot.is_none() && !*self.hold_reads.lock().expect("loopback knob poisoned") {
            run_read(&self.fabric, &self.fail_next, &self.copied, &mut read);
        }
        let id = TransferId(self.next_id.fetch_add(1, Ordering::Relaxed));
        self.reads
            .lock()
            .expect("loopback reads poisoned")
            .insert(id, read);
        if let (Some(worker), Some(slot)) = (&self.worker, slot) {
            worker.with_queue(|q| {
                q.jobs.push_back(QueuedRead {
                    transfer: id,
                    slot,
                    post_by,
                });
            });
        }
        Ok(id)
    }

    /// Host memory on both sides either way, so every kind copies alike.
    fn post_read_as(
        &self,
        peer: PeerId,
        parts: Vec<ReadPart>,
        notifications: Vec<Vec<u8>>,
        post_by: Instant,
        _options: ReadOptions,
    ) -> Result<TransferId, String> {
        self.post_read(peer, parts, notifications, post_by)
    }

    fn cancel_unposted(&self, transfer: TransferId) -> bool {
        let slot = self
            .reads
            .lock()
            .expect("loopback reads poisoned")
            .get(&transfer)
            .and_then(|read| read.slot.clone());
        slot.is_some_and(|slot| {
            slot.cancel();
            matches!(slot.phase(), PartPhase::Cancelled | PartPhase::Expired)
        })
    }

    fn wait(&self, transfer: TransferId, until: Instant) -> TransferState {
        let slot = self
            .reads
            .lock()
            .expect("loopback reads poisoned")
            .get(&transfer)
            .and_then(|read| read.slot.clone());
        match slot {
            Some(slot) => slot.bell().wait(std::slice::from_ref(&slot), until),
            // An inline read moves only when a test completes it.
            None => loop {
                let state = self.state(transfer);
                if state != TransferState::Pending || Instant::now() >= until {
                    return state;
                }
                std::thread::sleep(Duration::from_micros(50));
            },
        }
    }

    fn cancel(&self, transfer: TransferId) {
        if let Some(slot) = self
            .reads
            .lock()
            .expect("loopback reads poisoned")
            .get(&transfer)
            .and_then(|read| read.slot.clone())
        {
            slot.cancel();
        }
    }

    fn state(&self, transfer: TransferId) -> TransferState {
        let reads = self.reads.lock().expect("loopback reads poisoned");
        match reads.get(&transfer) {
            None => TransferState::Failed("unknown transfer".into()),
            Some(read) => read.slot.as_ref().map_or_else(
                || read.state.clone(),
                |slot| aggregate(std::slice::from_ref(slot)),
            ),
        }
    }

    fn forget(&self, transfer: TransferId) {
        self.reads
            .lock()
            .expect("loopback reads poisoned")
            .remove(&transfer);
    }

    fn notify(&self, peer: PeerId, message: &[u8]) -> Result<(), String> {
        let agent = self
            .peers
            .lock()
            .expect("loopback peers poisoned")
            .get(&peer)
            .and_then(|(names, _)| names.first().cloned())
            .ok_or_else(|| "notify a detached peer".to_owned())?;
        self.fabric.deliver(&agent, message.to_vec())
    }

    fn take_notifications(&self) -> Vec<Vec<u8>> {
        let mut inboxes = self
            .fabric
            .inboxes
            .lock()
            .expect("loopback inboxes poisoned");
        self.agents
            .iter()
            .filter_map(|agent| inboxes.get_mut(agent).map(std::mem::take))
            .flatten()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn far_future() -> Instant {
        Instant::now() + Duration::from_hours(1)
    }

    #[test]
    fn a_read_copies_and_notifies_each_device() {
        let fabric = LoopbackFabric::new();
        // SAFETY: the only read copies between `src` and `dst`, which outlive it.
        let (exporter, importer) = unsafe {
            (
                LoopbackTransport::new(fabric.clone(), 2),
                LoopbackTransport::new(fabric, 2),
            )
        };
        let src = [vec![1u8; 8], vec![2u8; 8]];
        let mut dst = [vec![0u8; 8], vec![0u8; 8]];
        let agents = exporter.local_agents();
        let peer = importer
            .attach(&PeerSpec {
                instance: b"x",
                devices: &agents,
            })
            .unwrap();
        let parts: Vec<ReadPart> = (0..2)
            .map(|d| ReadPart {
                local_device: d,
                remote_device: d,
                descs: vec![Desc {
                    local: dst[d].as_mut_ptr() as usize,
                    remote: src[d].as_ptr() as usize,
                    len: 8,
                }],
            })
            .collect();
        let id = importer
            .post_read(
                peer,
                parts,
                vec![b"d0".to_vec(), b"d1".to_vec()],
                far_future(),
            )
            .unwrap();
        assert_eq!(importer.state(id), TransferState::Done);
        assert_eq!(dst, src);
        let mut got = exporter.take_notifications();
        got.sort();
        assert_eq!(got, vec![b"d0".to_vec(), b"d1".to_vec()]);
    }

    #[test]
    fn a_held_read_stays_pending_and_a_failed_one_sends_nothing() {
        let fabric = LoopbackFabric::new();
        // SAFETY: no read here names an address.
        let (exporter, importer) = unsafe {
            (
                LoopbackTransport::new(fabric.clone(), 1),
                LoopbackTransport::new(fabric, 1),
            )
        };
        let agents = exporter.local_agents();
        let peer = importer
            .attach(&PeerSpec {
                instance: b"x",
                devices: &agents,
            })
            .unwrap();
        importer.hold_reads(true);
        let part = ReadPart {
            local_device: 0,
            remote_device: 0,
            descs: vec![],
        };
        let id = importer
            .post_read(peer, vec![part], vec![b"n".to_vec()], far_future())
            .unwrap();
        assert_eq!(importer.state(id), TransferState::Pending);
        importer.fail_next_read();
        importer.complete_reads();
        assert!(matches!(importer.state(id), TransferState::Failed(_)));
        assert!(exporter.take_notifications().is_empty());
    }

    #[test]
    fn attaching_the_same_peer_twice_shares_one_attachment() {
        let fabric = LoopbackFabric::new();
        // SAFETY: no read here names an address.
        let (exporter, importer) = unsafe {
            (
                LoopbackTransport::new(fabric.clone(), 1),
                LoopbackTransport::new(fabric, 1),
            )
        };
        let agents = exporter.local_agents();
        let spec = PeerSpec {
            instance: b"x",
            devices: &agents,
        };
        let a = importer.attach(&spec).unwrap();
        let b = importer.attach(&spec).unwrap();
        assert_eq!(a, b);
        importer.detach(a);
        assert!(importer.notify(b, b"still").is_ok());
        importer.detach(b);
        assert!(importer.notify(b, b"gone").is_err());
    }

    #[test]
    fn a_queued_read_is_pending_until_the_worker_posts_it() {
        let fabric = LoopbackFabric::new();
        // SAFETY: the one read copies between `src` and `dst`, which outlive it.
        let (exporter, importer) = unsafe {
            (
                LoopbackTransport::new(fabric.clone(), 1),
                LoopbackTransport::new_async(fabric, 1),
            )
        };
        let src = [5u8; 8];
        let mut dst = vec![0u8; 8];
        let agents = exporter.local_agents();
        let peer = importer
            .attach(&PeerSpec {
                instance: b"x",
                devices: &agents,
            })
            .unwrap();
        importer.pause_posting(true);
        let id = importer
            .post_read(
                peer,
                vec![ReadPart {
                    local_device: 0,
                    remote_device: 0,
                    descs: vec![Desc {
                        local: dst.as_mut_ptr() as usize,
                        remote: src.as_ptr() as usize,
                        len: 8,
                    }],
                }],
                vec![b"n".to_vec()],
                far_future(),
            )
            .unwrap();
        assert_eq!(importer.state(id), TransferState::Pending);
        importer.pause_posting(false);
        while importer.state(id) == TransferState::Pending {
            std::thread::yield_now();
        }
        assert_eq!(importer.state(id), TransferState::Done);
        assert_eq!(dst, src);
        assert_eq!(exporter.take_notifications(), vec![b"n".to_vec()]);
    }

    #[test]
    fn a_cancelled_queued_read_is_never_posted() {
        let fabric = LoopbackFabric::new();
        // SAFETY: a cancelled read copies nothing.
        let (exporter, importer) = unsafe {
            (
                LoopbackTransport::new(fabric.clone(), 1),
                LoopbackTransport::new_async(fabric, 1),
            )
        };
        let src = [5u8; 8];
        let mut dst = vec![0u8; 8];
        let agents = exporter.local_agents();
        let peer = importer
            .attach(&PeerSpec {
                instance: b"x",
                devices: &agents,
            })
            .unwrap();
        importer.pause_posting(true);
        let id = importer
            .post_read(
                peer,
                vec![ReadPart {
                    local_device: 0,
                    remote_device: 0,
                    descs: vec![Desc {
                        local: dst.as_mut_ptr() as usize,
                        remote: src.as_ptr() as usize,
                        len: 8,
                    }],
                }],
                vec![b"n".to_vec()],
                far_future(),
            )
            .unwrap();
        importer.cancel(id);
        assert!(matches!(importer.state(id), TransferState::Failed(_)));
        importer.pause_posting(false);
        // A second read behind it proves the worker went past the cancelled one.
        let second = importer
            .post_read(
                peer,
                vec![ReadPart {
                    local_device: 0,
                    remote_device: 0,
                    descs: vec![],
                }],
                vec![b"m".to_vec()],
                far_future(),
            )
            .unwrap();
        while importer.state(second) == TransferState::Pending {
            std::thread::yield_now();
        }
        assert!(dst.iter().all(|&b| b == 0));
        assert_eq!(exporter.take_notifications(), vec![b"m".to_vec()]);
    }

    #[test]
    fn a_host_to_host_read_copies_and_an_empty_notification_sends_nothing() {
        let fabric = LoopbackFabric::new();
        // SAFETY: the one read copies between `src` and `dst`, which outlive it.
        let (exporter, importer) = unsafe {
            (
                LoopbackTransport::new(fabric.clone(), 1),
                LoopbackTransport::new_async(fabric, 1),
            )
        };
        let src = [9u8; 16];
        let mut dst = vec![0u8; 16];
        let agents = exporter.local_agents();
        let peer = importer
            .attach_as(
                &PeerSpec {
                    instance: b"x",
                    devices: &agents,
                },
                TrafficClass::Media,
            )
            .unwrap();
        importer
            .register_local(LocalRegion {
                addr: dst.as_mut_ptr() as usize,
                len: dst.len(),
                mem: MemKind::Dram,
                device: 0,
            })
            .unwrap();
        let id = importer
            .post_read_as(
                peer,
                vec![ReadPart {
                    local_device: 0,
                    remote_device: 0,
                    descs: vec![Desc {
                        local: dst.as_mut_ptr() as usize,
                        remote: src.as_ptr() as usize,
                        len: 16,
                    }],
                }],
                vec![Vec::new()],
                far_future(),
                ReadOptions {
                    memory: ReadMemory {
                        local: MemKind::Dram,
                        remote: MemKind::Dram,
                    },
                    class: TrafficClass::Media,
                },
            )
            .unwrap();
        assert_eq!(importer.wait(id, far_future()), TransferState::Done);
        assert_eq!(dst, src);
        assert!(exporter.take_notifications().is_empty());
    }

    #[test]
    fn a_wait_returns_pending_at_its_deadline_and_wakes_on_cancel() {
        let fabric = LoopbackFabric::new();
        // SAFETY: neither read is ever posted, so neither copies.
        let (exporter, importer) = unsafe {
            (
                LoopbackTransport::new(fabric.clone(), 1),
                LoopbackTransport::new_async(fabric, 1),
            )
        };
        let agents = exporter.local_agents();
        let peer = importer
            .attach(&PeerSpec {
                instance: b"x",
                devices: &agents,
            })
            .unwrap();
        importer.pause_posting(true);
        let part = || ReadPart {
            local_device: 0,
            remote_device: 0,
            descs: vec![],
        };
        let id = importer
            .post_read(peer, vec![part()], vec![b"n".to_vec()], far_future())
            .unwrap();
        let soon = Instant::now() + Duration::from_millis(5);
        assert_eq!(importer.wait(id, soon), TransferState::Pending);
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| importer.wait(id, far_future()));
            std::thread::sleep(Duration::from_millis(5));
            importer.cancel(id);
            assert!(matches!(waiter.join().unwrap(), TransferState::Failed(_)));
        });
    }

    #[test]
    fn a_read_still_queued_past_post_by_fails_without_posting() {
        let fabric = LoopbackFabric::new();
        // SAFETY: an expired read copies nothing.
        let (exporter, importer) = unsafe {
            (
                LoopbackTransport::new(fabric.clone(), 1),
                LoopbackTransport::new_async(fabric, 1),
            )
        };
        let src = [5u8; 8];
        let mut dst = vec![0u8; 8];
        let agents = exporter.local_agents();
        let peer = importer
            .attach(&PeerSpec {
                instance: b"x",
                devices: &agents,
            })
            .unwrap();
        let id = importer
            .post_read(
                peer,
                vec![ReadPart {
                    local_device: 0,
                    remote_device: 0,
                    descs: vec![Desc {
                        local: dst.as_mut_ptr() as usize,
                        remote: src.as_ptr() as usize,
                        len: 8,
                    }],
                }],
                vec![b"n".to_vec()],
                Instant::now().checked_sub(Duration::from_secs(1)).unwrap(),
            )
            .unwrap();
        while importer.state(id) == TransferState::Pending {
            std::thread::yield_now();
        }
        assert!(matches!(importer.state(id), TransferState::Failed(_)));
        assert!(dst.iter().all(|&b| b == 0));
        assert!(exporter.take_notifications().is_empty());
    }
}
