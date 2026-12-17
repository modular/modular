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
//! CPU-only fake [`crate::RuntimeBridge`] for unit tests across the
//! engine crates.
//!
//! [`FakeBridge`] records the calls made by the component under test
//! and returns distinguishable [`crate::TensorHandle`] /
//! [`crate::TensorMapHandle`] values backed by tagged-sentinel pointers
//! (see [`crate::capi_handle::CAPIHandle::test_sentinel`]). Sentinel
//! handles survive `Drop` without invoking the MAX deleter, so tests
//! can store them in `PersistentInputMap` / scheduler state without a
//! real GPU.
//!
//! Lives in `engine-core` (below every other engine crate) so
//! `engine-kv`, `engine-rt`, and downstream test code can all share
//! the same fake without depending upward.

use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use crate::{
    CheckpointIdentity, CompiledModelHandle, DeclaredTensor, Dtype, HostRegionChunks,
    HostRegionToken, HostTask, ModelHandle, TensorHandle, TensorMapHandle, TensorSide,
};

/// What a fake pad's bytes read as once the driver would have recycled them.
pub const FAKE_PAD_POISON: u8 = 0xDB;

/// Free GPU memory the fake reports: arbitrary but stable, so a test that pins
/// against it means something.
const FAKE_FREE_GPU_MEMORY_BYTES: usize = 16 * 1024 * 1024 * 1024;

/// Backing bytes of one pinned host region from [`FakeBridge`]. The token owns
/// the box; a bound CPU input borrows its `bytes`, and the bridge keeps a weak
/// map of the base so a fake copy engine can land a device-to-host copy.
struct FakeHostRegion {
    _bytes: Arc<Mutex<Vec<u8>>>,
}

/// One host region the fake copy engine can write: its base address and the
/// bytes behind it.
struct FakeHostRegionMem {
    base: usize,
    bytes: Arc<Mutex<Vec<u8>>>,
}

unsafe fn fake_host_region_free(ptr: *mut std::ffi::c_void) {
    // SAFETY: `ptr` is the `Box<FakeHostRegion>` `alloc_host_region` leaked,
    // freed exactly once by the token's drop.
    drop(unsafe { Box::from_raw(ptr.cast::<FakeHostRegion>()) });
}

/// Host memory behind a pad from [`FakeBridge::with_host_pads`], shared by the
/// token and the bridge so the bridge can model MLRT's deferred host free.
///
/// Dropping the token does not free the bytes while a tracked copy (one made
/// through [`crate::RuntimeBridge::copy_host_pad_to_tensor_range`]) still has
/// to read them; once the token is gone and none is left, the bytes are
/// poisoned, as a recycled page would be. A copy that only took the pad's raw
/// host pointer is not tracked, so it reads the poison if it runs late.
struct FakePad {
    /// The words backing the pad; `u64` so the bytes are aligned for any
    /// element type, as page-locked memory is.
    words: *mut u64,
    ptr: *mut u8,
    len: usize,
    device: usize,
    freed: AtomicBool,
    pending: AtomicUsize,
}

// SAFETY: the bytes are owned by this value and only touched under the
// bridge's single-threaded test use (fills before copies, reads at drain).
unsafe impl Send for FakePad {}
// SAFETY: as above; the counters are atomics.
unsafe impl Sync for FakePad {}

impl FakePad {
    fn new(len: usize, device: usize) -> Self {
        let words = Box::into_raw(vec![0_u64; len.div_ceil(8)].into_boxed_slice()).cast::<u64>();
        Self {
            words,
            ptr: words.cast::<u8>(),
            len,
            device,
            freed: AtomicBool::new(false),
            pending: AtomicUsize::new(0),
        }
    }

    fn contains(&self, addr: usize, len: usize) -> bool {
        let base = self.ptr as usize;
        addr >= base
            && addr
                .checked_add(len)
                .is_some_and(|end| end <= base + self.len)
    }

    fn read(&self, offset: usize, len: usize) -> Vec<u8> {
        assert!(offset + len <= self.len, "fake pad read past its end");
        // SAFETY: in bounds of the live allocation; see the Sync note.
        unsafe { std::slice::from_raw_parts(self.ptr.add(offset), len) }.to_vec()
    }

    /// Poisons the bytes once the token is dropped and no tracked copy is left.
    fn release_if_idle(&self) {
        if self.freed.load(Ordering::Acquire) && self.pending.load(Ordering::Acquire) == 0 {
            // SAFETY: the allocation is live until `Drop`; see the Sync note.
            unsafe { std::ptr::write_bytes(self.ptr, FAKE_PAD_POISON, self.len) };
        }
    }
}

impl Drop for FakePad {
    fn drop(&mut self) {
        // SAFETY: `ptr` is the boxed word slice from `new`, freed once here.
        drop(unsafe {
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                self.words,
                self.len.div_ceil(8),
            ))
        });
    }
}
/// [`FakeBridge::run_host_tasks`] over the bridge's shared state.
fn run_host_tasks_on(state: &Mutex<State>) -> usize {
    let mut ran = 0;
    while let Some(signal) = run_host_task_until_signal_on(state) {
        signal();
        ran += 1;
    }
    ran
}

/// [`FakeBridge::run_host_task_until_signal`] over the bridge's shared state.
fn run_host_task_until_signal_on(state: &Mutex<State>) -> Option<HostTask> {
    let lock = || state.lock().expect("FakeBridge state mutex poisoned");
    let (task, flag, value) = {
        let mut st = lock();
        let &(flag, _, _) = st.host_tasks.front()?;
        let flag = Arc::clone(st.completion_flag_values.get(&flag).expect("allocated"));
        if flag.load(Ordering::Acquire) == 0 {
            return None;
        }
        let (_, value, task) = st.host_tasks.pop_front().expect("queued");
        flag.store(0, Ordering::Relaxed);
        (task, flag, value)
    };
    task();
    lock().execution_order.push("task_ran");
    Some(Box::new(move || flag.store(value, Ordering::Release)))
}

/// [`FakeBridge::context_sync_on_drop`]'s reference.
struct ContextSyncOnDrop(Option<Arc<Mutex<State>>>);

impl Drop for ContextSyncOnDrop {
    fn drop(&mut self) {
        if let Some(state) = self.0.take() {
            run_host_tasks_on(&state);
            (state.lock().expect("FakeBridge state mutex poisoned"))
                .execution_order
                .push("context_sync");
        }
    }
}

type DeviceWaitHook = Box<dyn Fn(&[&'static str]) + Send + Sync>;

type DeviceEventWaitHook = Box<dyn Fn() + Send + Sync>;

/// Releases a pad from [`FakeBridge::with_host_pads`].
///
/// # Safety
/// `ptr` must come from that allocation and be freed once.
unsafe fn free_fake_host_pad(ptr: *mut core::ffi::c_void) {
    // SAFETY: per the contract, `ptr` is the boxed `Arc`'s `Box::into_raw`.
    let pad = unsafe { Box::from_raw(ptr.cast::<Arc<FakePad>>()) };
    pad.freed.store(true, Ordering::Release);
    pad.release_if_idle();
}

/// Record of a single range copy into a device tensor:
/// [`crate::RuntimeBridge::copy_to_tensor_range`] or
/// [`crate::RuntimeBridge::copy_host_pad_to_tensor_range`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeCopyCall {
    /// Sentinel id of the destination handle (a root allocation or a view).
    pub dst_id: Option<u32>,
    /// The allocation the destination resolves to, and the device it is on.
    pub root_id: Option<u32>,
    pub device: usize,
    /// Offset into the destination handle, and into its root allocation.
    pub dst_offset: usize,
    pub root_offset: usize,
    pub byte_len: usize,
    /// Copied through the pad handle, so the pad's release waits for it.
    pub from_pad: bool,
    /// The bytes the source held at the call. A deferred copy from a pad
    /// lands what the pad holds when its queue runs, which a test that
    /// rewrites the pad early sees in [`FakeBridge::device_bytes`] instead.
    pub payload: Vec<u8>,
}

/// Where a queued copy reads its bytes when its device queue runs.
enum CopySource {
    /// Pageable memory: the driver snapshots it before the call returns.
    Snapshot(Vec<u8>),
    /// Page-locked memory, read when the copy runs. `tracked` copies went
    /// through the pad handle and hold off the pad's release.
    Pad {
        pad: Arc<FakePad>,
        offset: usize,
        tracked: bool,
    },
}

enum QueuedOp {
    Copy {
        root: u32,
        offset: usize,
        len: usize,
        source: CopySource,
    },
    Read {
        root: u32,
        offset: usize,
        len: usize,
        ticket: usize,
    },
}

/// What [`FakeBridge`]'s device memory holds after
/// [`RuntimeBridge::alloc_gpu_tensor_uninitialized_on`], so a test sees a byte
/// its caller neither wrote nor zeroed.
pub const UNINITIALIZED_BYTE: u8 = 0xA5;

/// Record of a single [`RuntimeBridge::alloc_gpu_tensor`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocCall {
    pub name: String,
    pub shape: Vec<i64>,
    pub dtype: Dtype,
    /// Accelerator registration index the tensor was requested on. `0` for the
    /// device-agnostic [`RuntimeBridge::alloc_gpu_tensor`] path; the requested
    /// index for [`RuntimeBridge::alloc_gpu_tensor_on`].
    pub device_index: usize,
    /// Sentinel id of the returned [`TensorHandle`].
    pub id: u32,
    /// Allocated by [`RuntimeBridge::alloc_gpu_tensor_zeroed_on`], whose zeros
    /// land on the stream rather than by a host upload.
    pub zeroed_on_stream: bool,
    /// Allocated by [`RuntimeBridge::alloc_gpu_tensor_uninitialized_on`].
    pub uninitialized: bool,
}

/// Record of a single [`RuntimeBridge::create_view`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreateViewCall {
    /// Sentinel id of the source tensor; `None` when the source was
    /// null (e.g. the first `update` against an unallocated view).
    pub src_id: Option<u32>,
    pub new_shape: Vec<i64>,
    pub dtype: Dtype,
    /// Sentinel id of the returned view.
    pub view_id: u32,
}

/// Record of a single [`RuntimeBridge::create_view_at`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreateViewAtCall {
    /// Sentinel id of the source tensor; `None` when the source was null.
    pub src_id: Option<u32>,
    pub byte_offset: usize,
    pub new_shape: Vec<i64>,
    pub dtype: Dtype,
    /// Sentinel id of the returned view.
    pub view_id: u32,
}

/// Record of a single [`RuntimeBridge::wire_slot`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireSlotCall {
    pub slot_idx: usize,
    /// Sentinel id of the wired tensor, or `None` when the wired
    /// handle was null.
    pub tensor_id: Option<u32>,
    /// The wired tensor's recorded shape, when the fake knows one:
    /// allocations record theirs, and a test may seed more with
    /// `set_tensor_shape`.
    pub shape: Option<Vec<i64>>,
}

/// Record of a single [`RuntimeBridge::wire_scalar_slot`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireScalarSlotCall {
    pub slot_idx: usize,
    /// Address of the borrowed CPU buffer (compared, never deref'd).
    pub ptr_addr: usize,
    pub shape: Vec<i64>,
    pub dtype: Dtype,
}

/// Element count of a fake-alloc'd shape; negative dims never reach the fake.
fn elem_product(shape: &[i64]) -> usize {
    shape
        .iter()
        .map(|&d| usize::try_from(d).expect("fake tensor shapes are non-negative"))
        .product()
}

/// Record of a single [`RuntimeBridge::copy_to_tensor`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyToTensorCall {
    pub tensor_id: Option<u32>,
    /// Address of the source buffer (compared, never deref'd beyond
    /// `src_prefix`).
    pub src_addr: usize,
    /// The first bytes of the copied payload (up to 16, bounded by the
    /// destination tensor's size), so tests can pin the VALUE a refresh
    /// carried — not just that a refresh happened. Empty when the
    /// destination's geometry is unknown to the fake.
    pub src_prefix: Vec<u8>,
}

/// Record of a single [`RuntimeBridge::upload_to_gpu`] call, carrying the
/// full payload the fake captured, so a test can pin what a launch staged —
/// not just that an upload happened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UploadToGpuCall {
    pub tensor_id: Option<u32>,
    /// The staged geometry: the alloc's shape and dtype.
    pub shape: Vec<i64>,
    pub dtype: Dtype,
    /// The uploaded payload, its shape's element count times its dtype's
    /// width, in bytes.
    pub src: Vec<u8>,
}

/// Record of a single [`RuntimeBridge::zero_tensor_range`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZeroTensorRangeCall {
    pub tensor_id: Option<u32>,
    pub byte_offset: usize,
    pub byte_len: usize,
}

/// Record of a single [`RuntimeBridge::copy_tensor_range`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyToTensorRangeCall {
    pub tensor_id: Option<u32>,
    pub byte_offset: usize,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyTensorRangeCall {
    pub dst_id: Option<u32>,
    pub dst_offset: usize,
    pub src_id: Option<u32>,
    pub src_offset: usize,
    pub byte_len: usize,
}

/// Per-handle metadata used to answer `tensor_dtype` /
/// `tensor_num_elements` / `tensor_data` for a given sentinel id.
#[derive(Debug, Clone)]
pub struct FakeTensorMeta {
    pub dtype: Dtype,
    pub num_elements: usize,
    /// CPU bytes backing this tensor. `tensor_data` returns
    /// `data.as_ptr()`; the slice must outlive the test scope.
    /// Stored as `Vec<u8>` so the bridge owns the memory.
    pub data: Vec<u8>,
}

/// Record of a single `init_mef_with_weights` call: the registry names, and the
/// payload address each was bound to. Two names at one address are one tensor
/// in memory — a mesh stage's replicated weight.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightBinding {
    pub names: Vec<String>,
    pub addresses: Vec<usize>,
}

impl WeightBinding {
    /// The address `name` bound to, if the call bound that name.
    #[must_use]
    pub fn address_of(&self, name: &str) -> Option<usize> {
        let pos = self.names.iter().position(|n| n.as_str() == name)?;
        self.addresses.get(pos).copied()
    }
}

/// Record of a single [`crate::RuntimeBridge::create_input_map`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreateInputMapCall {
    pub num_slots: usize,
    /// Sentinel id of the returned [`TensorMapHandle`].
    pub map_id: u32,
}

/// Record of a single [`crate::RuntimeBridge::execute_model_with`] call
/// (recorded only under [`FakeBridge::with_execute_recording`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecuteModelWithCall {
    pub batch_id: u64,
    /// Sentinel id of the secondary model handle executed against.
    pub model_id: Option<u32>,
    /// Sentinel id of the returned output [`TensorMapHandle`].
    pub output_map_id: u32,
}

/// One recorded chained launch, from `execute_chained_async_keep` or
/// `execute_chained_async_multi`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainedCall {
    /// Sentinel id of the model the priors feed.
    pub model_id: Option<u32>,
    /// The priors' outputs each thread reads, and the inputs they feed.
    pub threads: Vec<(String, String)>,
}

#[derive(Default)]
struct State {
    /// Models whose submissions load no kernel, so their awaits never wait
    /// behind a gate ([`FakeBridge::submits_without_gates`]).
    gate_free_models: std::collections::HashSet<u32>,
    /// Output maps of submissions of [`Self::gate_free_models`], not yet
    /// awaited.
    gate_free_outputs: std::collections::HashSet<u32>,
    next_id: u32,
    pub alloc_calls: Vec<AllocCall>,
    pub create_view_calls: Vec<CreateViewCall>,
    pub create_view_at_calls: Vec<CreateViewAtCall>,
    pub create_input_map_calls: Vec<CreateInputMapCall>,
    pub execute_model_with_calls: Vec<ExecuteModelWithCall>,
    pub chained_calls: Vec<ChainedCall>,
    pub execution_order: Vec<&'static str>,
    pub graph_calls: Vec<(&'static str, u64)>,
    /// Captures still to fail; see [`FakeBridge::fail_next_captures`].
    pub failing_captures: usize,
    /// Device-to-host copies still to fail, as a driver whose destination
    /// allocation or copy does.
    pub failing_tensor_copies: usize,
    /// Async copies into host pads still to fail, as a driver that cannot
    /// enqueue one does.
    pub failing_host_pad_copies: usize,
    pub wire_slot_calls: Vec<WireSlotCall>,
    pub wire_scalar_slot_calls: Vec<WireScalarSlotCall>,
    pub wire_scalar_slot_values: Vec<(usize, Vec<u8>)>,
    pub copy_to_tensor_calls: Vec<CopyToTensorCall>,
    pub upload_to_gpu_calls: Vec<UploadToGpuCall>,
    pub upload_to_gpu_on_calls: Vec<CopyToTensorCall>,
    pub zero_tensor_range_calls: Vec<ZeroTensorRangeCall>,
    pub copy_tensor_range_calls: Vec<CopyTensorRangeCall>,
    /// The size of every `copy_tensor_ranges` batch, in call order.
    pub copy_tensor_ranges_batches: Vec<usize>,
    pub copy_to_tensor_range_calls: Vec<CopyToTensorRangeCall>,
    pub copy_tensor_to_host_calls: Vec<u32>,
    /// Count of `copy_tensor_owned` calls.
    pub copy_tensor_owned_calls: usize,
    pub synchronize_devices_calls: usize,
    /// `execution_order`'s length at each `synchronize_devices`.
    pub device_sync_positions: Vec<usize>,
    /// Count of `free_gpu_memory_bytes_on` queries.
    pub free_gpu_memory_queries: usize,
    pub load_mef_calls: Vec<String>,
    pub init_mef_calls: usize,
    /// One entry per `init_mef_with_weights`, in call order: the registry names
    /// and the payload address each bound to, so a test can see that N names
    /// alias one buffer (no copy) as a mesh stage's replicated weights do.
    pub weight_bindings: Vec<WeightBinding>,
    pub get_tensor_from_map_probes: Vec<String>,
    /// Configured responses for `get_tensor_from_map(name)`. A
    /// missing key returns a null handle.
    pub map_lookup: HashMap<String, u32>,
    /// One-shot responses for `get_tensor_from_map(name)`, consumed in
    /// order before `map_lookup` answers.
    pub map_lookup_queue: HashMap<String, VecDeque<u32>>,
    /// Metadata table keyed by sentinel id.
    pub tensor_meta: HashMap<u32, FakeTensorMeta>,
    pub tensor_shapes: HashMap<u32, Vec<i64>>,
    /// Canned `named_submodel_input_info` responses, keyed by submodel name.
    /// A missing key returns `None` (introspection unavailable).
    pub named_input_info: HashMap<String, (usize, u64)>,
    /// Every `named_submodel_input_info` call, as (submodel, `size_slot`).
    pub named_input_probe_slots: Vec<(String, usize)>,
    /// Canned `submodel_tensors` responses, keyed by submodel name (empty
    /// for the first submodel) and side. A missing key returns `None`
    /// (introspection unavailable).
    pub submodel_tensors: HashMap<(String, TensorSide), Vec<DeclaredTensor>>,
    /// Canned `input_size_bytes` responses, keyed by input slot. A missing
    /// slot returns `None` (introspection unavailable).
    pub input_size_bytes: HashMap<usize, u64>,
    pub device_memory: Vec<(usize, usize)>,
    /// Device-0 bytes a `load_mef` of the path makes resident.
    pub mef_resident_bytes: Vec<(String, usize)>,
    /// MEF paths `try_load_mef` reports as not loading.
    pub unloadable_mefs: Vec<String>,
    /// Host bases of the pads handed out.
    pub host_pads: Vec<usize>,
    /// The device each pad was requested on, in allocation order.
    pub host_pad_devices: Vec<usize>,
    /// Every pad handed out, kept so a raw-pointer copy can be told apart from
    /// a pageable one and read at the time the driver would read it.
    pads: Vec<Arc<FakePad>>,
    /// Each handle's root allocation and byte offset into it.
    pub roots: HashMap<u32, (u32, usize)>,
    /// The device each root allocation is on.
    pub root_device: HashMap<u32, usize>,
    /// Bytes landed by range copies, per root allocation (unwritten bytes
    /// read as zero).
    pub device_mem: HashMap<u32, Vec<u8>>,
    pub range_copy_calls: Vec<RangeCopyCall>,
    /// Per-device stream queues under [`FakeBridge::with_deferred_copies`].
    queues: Vec<VecDeque<QueuedOp>>,
    /// Results of [`FakeBridge::queue_read`], by ticket.
    reads: Vec<Option<Vec<u8>>>,
    /// Gated tasks the stream has not reached yet.
    host_tasks: VecDeque<(usize, u64, HostTask)>,
    completion_flag_values: HashMap<usize, Arc<AtomicU64>>,
    /// Events recorded so far, so a synchronize can check that its event
    /// was recorded even when other work was enqueued after it.
    recorded_events: HashSet<usize>,
    /// Each event's record time, so an unscripted elapsed query reads the
    /// wall span between the two records.
    event_recorded_at: HashMap<usize, std::time::Instant>,
    /// What `alloc_stats_on` reports; `None` (the default) reports nothing,
    /// as a runtime with MLRT's memory manager off does.
    alloc_stats: Option<Arc<FakeAllocStats>>,
    /// Per device, what `max_single_allocation_bytes_on` reports; a device
    /// past the list, or a 0, reports `None`.
    max_single_allocation_bytes: Vec<u64>,
    /// Per device, the page a growable tensor rounds to, as MLRT's VMM page;
    /// a device past the end or at 0 cannot grow tensors.
    growable_page_bytes: Vec<u64>,
    /// Each reserved root allocation's total and committed bytes. A write
    /// past the committed bytes panics: it would touch address space no page
    /// backs.
    pub reserved: HashMap<u32, (u64, u64)>,
    /// Every commit: the root allocation and the bytes committed after it.
    pub grows: Vec<(u32, u64)>,
    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// What `set_device_resident_bytes` holds: every device's resident
    /// figure, replacing the free reading.
    device_resident_bytes: Option<u64>,
}

/// A fake device's allocation statistics (`RuntimeBridge::alloc_stats_on`),
/// shared with the test so the work it fakes can allocate: live bytes stay
/// fixed and [`Self::transient`] raises the peak a measured boot reads.
#[derive(Debug, Default)]
pub struct FakeAllocStats {
    /// Per device, `(live, peak since the last reset)`.
    devices: Mutex<Vec<(u64, u64)>>,
    /// Per device, the bytes served past the budget by the device driver.
    driver_fallback_bytes: Mutex<HashMap<usize, u64>>,
}

impl FakeAllocStats {
    /// Statistics for devices holding `live` bytes each.
    #[must_use]
    pub fn new(live: &[u64]) -> Arc<Self> {
        Arc::new(Self {
            devices: Mutex::new(live.iter().map(|&l| (l, l)).collect()),
            driver_fallback_bytes: Mutex::default(),
        })
    }

    /// Counts `bytes` the device driver served on `device` past the budget.
    pub fn driver_fallback(&self, device: usize, bytes: u64) {
        *self
            .driver_fallback_bytes
            .lock()
            .expect("alloc stats")
            .entry(device)
            .or_default() += bytes;
    }

    /// Allocates `bytes` on `device` and frees them again: its peak reaches
    /// at least its live bytes plus `bytes`.
    ///
    /// # Panics
    /// On a device the statistics do not cover.
    pub fn transient(&self, device: usize, bytes: u64) {
        let mut devices = self.devices.lock().expect("alloc stats");
        let (live, peak) = &mut devices[device];
        *peak = (*peak).max(*live + bytes);
    }

    fn stats(&self, device: usize) -> Option<crate::memory_ledger::AllocStats> {
        let devices = self.devices.lock().expect("alloc stats");
        devices
            .get(device)
            .map(|&(live, peak)| crate::memory_ledger::AllocStats {
                live_bytes: live,
                peak_live_bytes: peak,
                driver_fallback_bytes: self
                    .driver_fallback_bytes
                    .lock()
                    .expect("alloc stats")
                    .get(&device)
                    .copied()
                    .unwrap_or(0),
                ..crate::memory_ledger::AllocStats::default()
            })
    }

    fn reset(&self, device: usize) {
        if let Some((live, peak)) = self.devices.lock().expect("alloc stats").get_mut(device) {
            *peak = *live;
        }
    }
}

impl State {
    fn fresh_id(&mut self) -> u32 {
        self.next_id = self.next_id.checked_add(1).expect("ran out of fake ids");
        self.next_id
    }

    /// The root allocation and absolute offset of `byte_offset` into `id`.
    fn resolve(&self, id: u32, byte_offset: usize) -> (u32, usize) {
        let (root, base) = self.roots.get(&id).copied().unwrap_or((id, 0));
        (root, base + byte_offset)
    }

    fn tensor_bytes(&self, id: u32) -> Option<usize> {
        self.tensor_meta
            .get(&id)
            .map(|m| m.num_elements * m.dtype.size_bytes())
    }

    fn write(&mut self, root: u32, offset: usize, bytes: &[u8]) {
        if let Some(&(total, committed)) = self.reserved.get(&root) {
            assert!(
                (offset + bytes.len()) as u64 <= committed,
                "write of [{offset}, {}) into a reservation of {total} bytes backed only \
                 through {committed}",
                offset + bytes.len()
            );
        }
        let mem = self.device_mem.entry(root).or_default();
        if mem.len() < offset + bytes.len() {
            mem.resize(offset + bytes.len(), 0);
        }
        mem[offset..offset + bytes.len()].copy_from_slice(bytes);
    }

    fn read(&self, root: u32, offset: usize, len: usize) -> Vec<u8> {
        let mut out = vec![0_u8; len];
        if let Some(mem) = self.device_mem.get(&root) {
            let end = mem.len().min(offset + len);
            if end > offset {
                out[..end - offset].copy_from_slice(&mem[offset..end]);
            }
        }
        out
    }

    fn queue(&mut self, device: usize) -> &mut VecDeque<QueuedOp> {
        if self.queues.len() <= device {
            self.queues.resize_with(device + 1, VecDeque::new);
        }
        &mut self.queues[device]
    }

    /// Runs `device`'s queued operations in order.
    fn drain(&mut self, device: usize) {
        let ops: Vec<QueuedOp> = self.queue(device).drain(..).collect();
        for op in ops {
            match op {
                QueuedOp::Copy {
                    root,
                    offset,
                    len,
                    source,
                } => {
                    let bytes = match source {
                        CopySource::Snapshot(bytes) => bytes,
                        CopySource::Pad {
                            pad,
                            offset: src,
                            tracked,
                        } => {
                            let bytes = pad.read(src, len);
                            if tracked {
                                pad.pending.fetch_sub(1, Ordering::AcqRel);
                                pad.release_if_idle();
                            }
                            bytes
                        }
                    };
                    self.write(root, offset, &bytes);
                }
                QueuedOp::Read {
                    root,
                    offset,
                    len,
                    ticket,
                } => {
                    self.reads[ticket] = Some(self.read(root, offset, len));
                }
            }
        }
    }
}

/// The fake device's fence clock: fences are done at once unless held, and a
/// held fence completes when the test says so.
#[derive(Default)]
pub struct FenceGate {
    hold: std::sync::atomic::AtomicBool,
    recorded: std::sync::atomic::AtomicU64,
    completed: std::sync::atomic::AtomicU64,
    /// Fences report a device error.
    fail: std::sync::atomic::AtomicBool,
    /// Fences recorded on the device this holds plus one report a device error
    /// (`0`: none).
    fail_device: std::sync::atomic::AtomicUsize,
    devices: Mutex<Vec<usize>>,
}

struct FakeFence {
    gate: std::sync::Arc<FenceGate>,
    seq: u64,
    device: usize,
}

impl crate::DeviceFence for FakeFence {
    fn poll(&mut self) -> crate::FenceState {
        use std::sync::atomic::Ordering::SeqCst;
        if self.gate.fail.load(SeqCst) || self.gate.fail_device.load(SeqCst) == self.device + 1 {
            crate::FenceState::Failed
        } else if !self.gate.hold.load(SeqCst) || self.gate.completed.load(SeqCst) >= self.seq {
            crate::FenceState::Done
        } else {
            crate::FenceState::Pending
        }
    }
}

/// CPU-only fake [`RuntimeBridge`] for unit tests.
///
/// Records every call the component under test makes and returns
/// sentinel handles whose `Drop` is a no-op. Methods that would
/// require a live GPU (`execute_model`, `capture_graph`, `replay_graph`)
/// panic with `unimplemented!` so a regression that adds an
/// unexpected GPU call lights up loudly instead of silently passing.
#[allow(clippy::struct_excessive_bools)]
pub struct FakeBridge {
    state: std::sync::Arc<Mutex<State>>,
    /// Host regions registered so far, so a fake copy engine can land a
    /// device-to-host copy into one.
    host_region_mem: std::sync::Arc<Mutex<Vec<FakeHostRegionMem>>>,
    /// What [`gpu_sm_count`] reports: [`Self::SM_COUNT`].
    gpu_sm_count: usize,
    /// Opt-in: record `execute_model_with` calls and return a sentinel output
    /// map instead of panicking. Off by default so an unexpected GPU call in
    /// components that never execute still fails loudly.
    record_execute: bool,
    record_graph: bool,
    record_scalar_values: bool,
    /// What [`model_input_count`] reports.
    model_input_count: Option<usize>,
    /// Opt-in: device range copies and zero fills join
    /// [`Self::execution_order`].
    record_copy_order: bool,
    /// Value [`compute_stream_handle`] reports. `0` (the default) means "no
    /// stream", which same-stream assertions treat as not-applicable; set it to
    /// exercise a bridge that changes streams mid-run.
    compute_stream_handle: std::sync::atomic::AtomicU64,
    /// Hand out a non-null completion flag instead of the trait's null.
    completion_flags: bool,
    /// Fences [`RuntimeBridge::record_fence`] hands out.
    fences: std::sync::Arc<FenceGate>,
    /// Hand out host pads instead of the trait's `None`.
    host_pads: bool,
    /// Register host regions instead of refusing them. Off by default, as the
    /// trait's default refuses a backend that cannot register host memory.
    host_regions: bool,
    /// Pads the next [`RuntimeBridge::alloc_host_pad`] calls refuse, as an
    /// exhausted pinned pool does.
    refused_pads: usize,
    refused_pad_sizes: Vec<usize>,
    /// Queue range copies per device until the test drains them, instead of
    /// landing them at the call.
    deferred_copies: bool,
    /// Number of devices this fake has, when a test declares it: an
    /// allocation, pad or copy on any other device panics.
    devices: Option<usize>,
    /// What [`crate::traits::RuntimeBridge::target_checkpoint_identity`]
    /// reports: set it when a test fakes a base load that verified a
    /// weight-registry contract. `Unrecorded` (the default) is "the MEF
    /// shipped no sidecar".
    target_checkpoint_identity: CheckpointIdentity,
    /// Opt in: `tensor_data` answers for a tensor with no configured backing
    /// bytes, returning a distinct dummy address. For callers that only store
    /// the integer (an arena base handed to a fabric or a tier), where the
    /// default panic's guarantee — readable bytes — is not what is under test.
    tensor_addresses: bool,
    /// Keeps the payload of every [`crate::RuntimeBridge::upload_to_gpu`] as
    /// that tensor's backing bytes, so a read-back (a dump) of an uploaded
    /// tensor returns what was uploaded. Off by default: the upload is only
    /// recorded, which keeps a test that just asserts the call honest.
    upload_backing: bool,
    host_pad_copies: bool,
    /// Accept gated host tasks instead of handing them back.
    gated_host_tasks: bool,
    /// Every submission await first runs the gated host tasks the stream
    /// has reached ([`Self::with_submission_behind_gates`]).
    submission_behind_gates: bool,
    device_wait_hook: Option<DeviceWaitHook>,
    event_wait_hook: Option<DeviceEventWaitHook>,
    next_event_id: usize,
    recorded_event_ids: Vec<usize>,
    synchronized_event_ids: Vec<usize>,
    /// Timed events handed out, in creation order.
    created_timed_event_ids: Vec<usize>,
    /// Whether `event_create_timed` answers `None`, as a refused device event.
    fail_timed_event_create: bool,
    /// The events readiness polls queried, in query order.
    queried_event_ids: Vec<usize>,
    /// Whether `event_is_ready` answers false, as events still pending do.
    events_not_ready: bool,
    /// What `event_elapsed_ms` answers once, then `None` (a failed query).
    next_event_elapsed_ms: Option<f64>,
    /// What `event_elapsed_ms` answers whenever no one-shot answer is set;
    /// `None` by default, so an unscripted query reads the wall span
    /// between the two records.
    event_elapsed_ms: Option<f64>,
    /// Whether every `event_elapsed_ms` query fails, as a driver whose
    /// elapsed reads error do.
    fail_event_elapsed: bool,
    /// Hand out a side-stream copy engine whose submits are logged and fenced
    /// like [`Self::record_fence`]'s, instead of the trait's `None`.
    peer_copy_engine: bool,
    /// Report no peer access instead of the trait's default.
    no_peer_access: bool,
    /// Devices [`RuntimeBridge::try_reserve_device_bytes`] grants a claim on;
    /// every other device refuses, as the trait's default does.
    reservable_devices: Vec<usize>,
    reservation_budget: Option<(usize, usize)>,
    capture_headroom: Vec<usize>,
    /// Bytes each capture keeps on every reservable device; see
    /// [`Self::with_capture_cost`].
    capture_cost: usize,
    /// See [`Self::with_spilling_reservations`].
    spill_reservations: bool,
    /// Whether the last capture was refused for the floor.
    capture_refused: bool,
    peer_copies: std::sync::Arc<Mutex<Vec<FakePeerCopySubmit>>>,
}

/// One submit on the fake bridge's copy engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FakePeerCopySubmit {
    pub dst_device: usize,
    pub copies: Vec<crate::ArenaCopy>,
    /// Device-to-host copies ([`crate::PeerCopyEngine::submit_to_host`]),
    /// which skip the compute-stream wait.
    pub host_copies: Vec<crate::HostCopy>,
}

struct FakePeerCopyEngine {
    gate: std::sync::Arc<FenceGate>,
    log: std::sync::Arc<Mutex<Vec<FakePeerCopySubmit>>>,
    state: std::sync::Arc<Mutex<State>>,
    host_region_mem: std::sync::Arc<Mutex<Vec<FakeHostRegionMem>>>,
    /// Each device's arena, by sentinel id.
    arenas: Vec<Option<u32>>,
}

impl FakePeerCopyEngine {
    fn submit_logged(
        &mut self,
        dst_device: usize,
        copies: &[crate::ArenaCopy],
        host_copies: &[crate::HostCopy],
    ) -> Box<dyn crate::DeviceFence> {
        use std::sync::atomic::Ordering::SeqCst;
        for copy in host_copies {
            self.land_host_copy(dst_device, copy);
        }
        self.log.lock().expect("copy log").push(FakePeerCopySubmit {
            dst_device,
            copies: copies.to_vec(),
            host_copies: host_copies.to_vec(),
        });
        self.gate
            .devices
            .lock()
            .expect("fence log")
            .push(dst_device);
        let seq = self.gate.recorded.fetch_add(1, SeqCst) + 1;
        Box::new(FakeFence {
            gate: std::sync::Arc::clone(&self.gate),
            seq,
            device: dst_device,
        })
    }

    /// Lands a device-to-host copy in the host region the bridge registered,
    /// reading the source from `device`'s fake arena bytes.
    fn land_host_copy(&self, device: usize, copy: &crate::HostCopy) {
        let region = self
            .host_region_mem
            .lock()
            .expect("host region log")
            .iter()
            .find(|r| {
                let len = r.bytes.lock().expect("host region bytes").len();
                copy.dst_host >= r.base as u64
                    && copy.dst_host + copy.len as u64 <= (r.base + len) as u64
            })
            .map(|r| (r.base, std::sync::Arc::clone(&r.bytes)));
        let Some((base, bytes)) = region else {
            return;
        };
        let Some(Some(arena)) = self.arenas.get(device).copied() else {
            return;
        };
        let payload = {
            let st = self.state.lock().expect("FakeBridge state mutex poisoned");
            let offset = usize::try_from(copy.src_offset).expect("an arena offset fits usize");
            let (root, offset) = st.resolve(arena, offset);
            st.read(root, offset, copy.len)
        };
        let offset = usize::try_from(copy.dst_host - base as u64).expect("host offset fits usize");
        let mut bytes = bytes.lock().expect("host region bytes");
        if offset + copy.len <= bytes.len() {
            bytes[offset..offset + copy.len].copy_from_slice(&payload);
        }
    }
}

impl crate::PeerCopyEngine for FakePeerCopyEngine {
    fn submit(
        &mut self,
        dst_device: usize,
        copies: &[crate::ArenaCopy],
    ) -> Box<dyn crate::DeviceFence> {
        self.submit_logged(dst_device, copies, &[])
    }

    fn submit_to_host(
        &mut self,
        device: usize,
        copies: &[crate::HostCopy],
    ) -> Box<dyn crate::DeviceFence> {
        self.submit_logged(device, &[], copies)
    }
}

impl Default for FakeBridge {
    fn default() -> Self {
        Self {
            state: std::sync::Arc::new(Mutex::new(State::default())),
            host_region_mem: std::sync::Arc::default(),
            gpu_sm_count: Self::SM_COUNT,
            record_execute: false,
            record_copy_order: false,
            target_checkpoint_identity: CheckpointIdentity::Unrecorded,
            record_graph: false,
            record_scalar_values: false,
            model_input_count: None,
            compute_stream_handle: std::sync::atomic::AtomicU64::new(0),
            completion_flags: false,
            fences: std::sync::Arc::default(),
            tensor_addresses: false,
            upload_backing: false,
            host_pads: false,
            host_regions: false,
            refused_pads: 0,
            refused_pad_sizes: Vec::new(),
            deferred_copies: false,
            devices: None,
            host_pad_copies: false,
            gated_host_tasks: false,
            submission_behind_gates: false,
            device_wait_hook: None,
            event_wait_hook: None,
            next_event_id: 1,
            recorded_event_ids: Vec::new(),
            events_not_ready: false,
            next_event_elapsed_ms: None,
            event_elapsed_ms: None,
            fail_event_elapsed: false,
            synchronized_event_ids: Vec::new(),
            created_timed_event_ids: Vec::new(),
            fail_timed_event_create: false,
            queried_event_ids: Vec::new(),
            peer_copy_engine: false,
            no_peer_access: false,
            reservable_devices: Vec::new(),
            reservation_budget: None,
            capture_headroom: Vec::new(),
            capture_cost: 0,
            spill_reservations: false,
            capture_refused: false,
            peer_copies: std::sync::Arc::default(),
        }
    }
}

impl FakeBridge {
    /// Multiprocessors the fake device reports (an H100's). A cache that
    /// allocates on this bridge sizes its split-K dispatch for this count.
    pub const SM_COUNT: usize = 132;

    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Configure per-device `(total, free)` memory answers for CPU diagnostics tests.
    pub fn set_device_memory(&self, memory: Vec<(usize, usize)>) {
        self.lock().device_memory = memory;
    }

    /// Checks the submitted operations before a device sync or blocking read.
    pub fn set_device_wait_hook(&mut self, hook: impl Fn(&[&'static str]) + Send + Sync + 'static) {
        self.device_wait_hook = Some(Box::new(hook));
    }

    /// Runs at `event_synchronize` entry, before the state lock.
    pub fn set_event_wait_hook(&mut self, hook: impl Fn() + Send + Sync + 'static) {
        self.event_wait_hook = Some(Box::new(hook));
    }

    /// Event identities in record order.
    pub fn recorded_event_ids(&self) -> &[usize] {
        &self.recorded_event_ids
    }

    /// Event identities in synchronization order.
    pub fn synchronized_event_ids(&self) -> &[usize] {
        &self.synchronized_event_ids
    }

    /// Timed event identities in creation order.
    pub fn created_timed_event_ids(&self) -> &[usize] {
        &self.created_timed_event_ids
    }

    /// How many records landed on timed events: the live cost feed's own,
    /// not the chains' readback events.
    pub fn recorded_timed_event_count(&self) -> usize {
        (self.recorded_event_ids.iter())
            .filter(|id| self.created_timed_event_ids.contains(id))
            .count()
    }

    /// The events readiness polls queried, in query order.
    pub fn queried_event_ids(&self) -> &[usize] {
        &self.queried_event_ids
    }

    /// Makes `event_is_ready` answer false, as events still pending do.
    pub fn set_events_not_ready(&mut self) {
        self.events_not_ready = true;
    }

    /// Makes `event_is_ready` answer true again, as fired events do: a test
    /// scripts the device draining between two steps.
    pub fn set_events_ready(&mut self) {
        self.events_not_ready = false;
    }

    /// Makes every later `event_create_timed` answer `None`.
    pub fn fail_timed_event_create(&mut self) {
        self.fail_timed_event_create = true;
    }

    /// What `event_elapsed_ms` answers once, then `None` (a failed query).
    pub fn set_next_event_elapsed_ms(&mut self, ms: f64) {
        self.next_event_elapsed_ms = Some(ms);
    }

    /// Makes every `event_elapsed_ms` query fail unless a one-shot answer is
    /// set.
    pub fn fail_event_elapsed_ms(&mut self) {
        self.fail_event_elapsed = true;
    }

    /// Report `stats` as the devices' allocation statistics, so a boot
    /// measures its warmups on this bridge.
    pub fn set_alloc_stats(&self, stats: Arc<FakeAllocStats>) {
        self.lock().alloc_stats = Some(stats);
    }

    /// Sets the page growable tensors round to per device; devices given a
    /// non-zero page support them.
    pub fn set_growable_page_bytes(&self, bytes: &[u64]) {
        self.lock().growable_page_bytes = bytes.to_vec();
    }

    /// Each reserved root allocation's total and committed bytes.
    #[must_use]
    pub fn reservations(&self) -> HashMap<u32, (u64, u64)> {
        self.lock().reserved.clone()
    }

    /// Every commit of a reservation, in order: its root allocation and the
    /// bytes committed after it.
    #[must_use]
    pub fn grows(&self) -> Vec<(u32, u64)> {
        self.lock().grows.clone()
    }

    /// Sets what `max_single_allocation_bytes_on` reports per device.
    pub fn set_max_single_allocation_bytes(&self, bytes: &[u64]) {
        self.lock().max_single_allocation_bytes = bytes.to_vec();
    }

    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    /// Holds `bytes` as every device's resident figure, so the free
    /// reading reports `total - bytes` in place of the configured one.
    pub fn set_device_resident_bytes(&self, bytes: u64) {
        self.lock().device_resident_bytes = Some(bytes);
    }

    /// Make a `load_mef` of `path` take `bytes` of device 0's free memory, as
    /// a MEF's weights would.
    pub fn set_mef_resident_bytes(&self, path: &str, bytes: usize) {
        self.lock()
            .mef_resident_bytes
            .push((path.to_owned(), bytes));
    }

    /// Make a `try_load_mef` of `path` fail, as a corrupt helper's would.
    pub fn set_unloadable_mef(&self, path: &str) {
        self.lock().unloadable_mefs.push(path.to_owned());
    }

    /// Record `execute_model_with` calls (returning a fresh sentinel output
    /// map) instead of panicking. For components under test that legitimately
    /// execute a secondary model (e.g. the vision encoder).
    #[must_use]
    pub fn with_execute_recording(mut self) -> Self {
        self.record_execute = true;
        self
    }

    /// Records each `copy_tensor_range` as `"copy"` and each
    /// `zero_tensor_range` as `"zero"` in [`Self::execution_order`], beside the
    /// forwards they are stream-ordered against. The k-th `"copy"` is the k-th
    /// entry of [`Self::copy_tensor_range_calls`].
    #[must_use]
    pub fn with_copy_ordering(mut self) -> Self {
        self.record_copy_order = true;
        self
    }

    /// Reports a verified `identity` from
    /// [`crate::traits::RuntimeBridge::target_checkpoint_identity`]: the
    /// binding identity a faked base load "verified". The verified shard
    /// map stays empty — a fake's identity keys no import decision.
    #[must_use]
    pub fn with_target_checkpoint_identity(mut self, identity: &str) -> Self {
        self.target_checkpoint_identity = CheckpointIdentity::Verified {
            identity: identity.to_owned(),
            verified_shards: BTreeMap::new(),
        };
        self
    }

    /// Records capture and replay without executing device work.
    #[must_use]
    pub fn with_graph_recording(mut self) -> Self {
        self.record_graph = true;
        self
    }

    /// Allocates completion flags as a real bridge does, for components that
    /// refuse to run without one. The flag is never dereferenced.
    #[must_use]
    pub fn with_completion_flags(mut self) -> Self {
        self.completion_flags = true;
        self
    }

    /// Accepts gated host tasks as a real bridge does, holding each until
    /// [`Self::run_host_tasks`] plays the stream reaching it. Records
    /// `gated_task`, `task_ran` and every `signal` in
    /// [`Self::execution_order`].
    #[must_use]
    pub fn with_gated_host_tasks(mut self) -> Self {
        self.gated_host_tasks = true;
        self
    }

    /// Makes every submission await wait for the device to reach the
    /// awaited work, as a submission that loads a kernel module
    /// (`cuModuleLoadDataEx`) waits for the device to drain: each await
    /// first runs the gated host tasks the stream has reached, so a task
    /// that waits on its masks holds the await until they are published or
    /// its timeout expires.
    #[must_use]
    pub fn with_submission_behind_gates(mut self) -> Self {
        self.submission_behind_gates = true;
        self
    }

    /// Exempts `model`'s submissions from
    /// [`Self::with_submission_behind_gates`]: a graph whose kernels are
    /// already loaded, as the overlap feed's are after its first step.
    pub fn submits_without_gates(&self, model: &ModelHandle) {
        if let Some(id) = sentinel_id(model) {
            self.lock().gate_free_models.insert(id);
        }
    }

    /// Runs the queued gated tasks in order, as the stream reaching them
    /// would. Returns how many ran.
    pub fn run_host_tasks(&self) -> usize {
        run_host_tasks_on(&self.state)
    }

    /// Runs the next stream callback and its worker task, returning the
    /// worker's final gate signal separately. Returns `None` if no task is
    /// queued or the preceding graph is still waiting on the gate.
    pub fn run_host_task_until_signal(&self) -> Option<HostTask> {
        run_host_task_until_signal_on(&self.state)
    }

    /// A device reference whose release synchronizes the context, as a free
    /// the allocator hands back to the driver (`cuMemFree`, a reclaim's
    /// `cuMemUnmap`) does: dropping it first runs the gated host tasks the
    /// stream has reached, so a task that waits on its masks holds the drop
    /// until they are published or its timeout expires. Records
    /// `context_sync` in [`Self::execution_order`].
    #[must_use]
    pub fn context_sync_on_drop(&self) -> Box<dyn Send> {
        Box::new(ContextSyncOnDrop(Some(Arc::clone(&self.state))))
    }

    /// Reads a fake completion flag without dereferencing its sentinel address.
    #[must_use]
    pub fn completion_flag_value(&self, flag: *mut core::ffi::c_void) -> u64 {
        self.lock().completion_flag_values[&(flag as usize)].load(Ordering::Acquire)
    }

    /// Allocates host pads as a real bridge does: heap memory standing in for
    /// page-locked pages, whose addresses [`Self::host_pad_addrs`] reports.
    #[must_use]
    pub fn with_host_pads(mut self) -> Self {
        self.host_pads = true;
        self
    }

    /// Registers host regions as a bridge with pinned host memory does.
    #[must_use]
    pub fn with_host_regions(mut self) -> Self {
        self.host_regions = true;
        self
    }

    /// Grants [`RuntimeBridge::try_reserve_device_bytes`] claims on `devices`
    /// and refuses them everywhere else.
    #[must_use]
    pub fn with_reservable_devices(mut self, devices: &[usize]) -> Self {
        self.reservable_devices = devices.to_vec();
        self
    }

    /// Limits reservations to `bytes` minus device allocations recorded after
    /// this call, modeling input staging that consumes the available headroom.
    #[must_use]
    pub fn with_reservation_budget(mut self, bytes: usize) -> Self {
        let start = self.lock().alloc_calls.len();
        self.reservation_budget = Some((bytes, start));
        self
    }

    /// Makes every capture keep `bytes` on each reservable device, as MLRT's
    /// graph pool keeps what a capture allocated, out of the reservation
    /// budget. A capture whose cost does not fit above the held floor panics:
    /// the real bridge ends the process on one that runs out of memory.
    #[must_use]
    pub fn with_capture_cost(mut self, bytes: usize) -> Self {
        self.capture_cost = bytes;
        self
    }

    /// Grants a reservation past the reservation budget as MLRT does, from the
    /// device driver, counting it in the alloc stats' driver fallbacks.
    #[must_use]
    pub fn with_spilling_reservations(mut self) -> Self {
        self.spill_reservations = true;
        self
    }

    /// The reservation budget left on `device`: [`Self::with_reservation_budget`]
    /// less what was allocated there since; unbounded without a budget.
    fn reservation_room(&self, device: usize) -> usize {
        let Some((budget, start)) = self.reservation_budget else {
            return usize::MAX;
        };
        let staged: usize = self.lock().alloc_calls[start..]
            .iter()
            .filter(|call| call.device_index == device)
            .map(|call| elem_product(&call.shape) * call.dtype.size_bytes())
            .sum();
        budget.saturating_sub(staged)
    }

    /// Makes the next `n` host pad requests return `None`.
    pub fn refuse_host_pads(&mut self, n: usize) {
        self.refused_pads = n;
    }

    /// Refuses the next host pad allocation with this byte size.
    pub fn refuse_host_pad_size(&mut self, bytes: usize) {
        self.refused_pad_sizes.push(bytes);
    }

    /// Copies installed tensor bytes into fake host pads during readback.
    #[must_use]
    pub fn with_host_pad_copies(mut self) -> Self {
        self.host_pads = true;
        self.host_pad_copies = true;
        self
    }

    /// Answers `tensor_data` for tensors with no backing bytes, with a
    /// distinct dummy address per tensor.
    #[must_use]
    pub fn with_tensor_addresses(mut self) -> Self {
        self.tensor_addresses = true;
        self
    }

    /// Keeps the payload of every upload as the tensor's backing bytes, so a
    /// dump (or any other read-back) of an uploaded tensor sees the bytes it
    /// was uploaded with.
    #[must_use]
    pub fn with_upload_backing(mut self) -> Self {
        self.upload_backing = true;
        self
    }

    /// The host base of every pad handed out so far, in allocation order.
    #[must_use]
    pub fn host_pad_addrs(&self) -> Vec<usize> {
        self.lock().host_pads.clone()
    }

    /// The device each pad was requested on, in allocation order.
    #[must_use]
    pub fn host_pad_devices(&self) -> Vec<usize> {
        self.lock().host_pad_devices.clone()
    }

    /// Declares `n` devices: touching any other device index panics, as the
    /// real bridge's device lookup does.
    #[must_use]
    pub fn with_devices(mut self, n: usize) -> Self {
        self.devices = Some(n);
        self
    }

    /// Queues each range copy on its destination device instead of landing it
    /// at the call, as a stream would. A copy from pageable memory snapshots
    /// its source at the call; a copy from a pad reads the pad when the test
    /// runs that device's queue ([`Self::drain_device`], [`Self::drain_all`]).
    /// So a pad rewritten, or released untracked, before its copy runs is
    /// caught.
    #[must_use]
    pub fn with_deferred_copies(mut self) -> Self {
        self.deferred_copies = true;
        self
    }

    /// Runs every operation queued on `device`, in order.
    pub fn drain_device(&self, device: usize) {
        self.lock().drain(device);
    }

    /// Runs every device's queue.
    pub fn drain_all(&self) {
        let mut st = self.lock();
        for device in 0..st.queues.len() {
            st.drain(device);
        }
    }

    /// Operations still queued on `device`.
    #[must_use]
    pub fn queued_ops(&self, device: usize) -> usize {
        self.lock().queues.get(device).map_or(0, VecDeque::len)
    }

    /// Enqueues a read of `tensor`'s bytes on its device, as a forward reading
    /// the input would be: under deferred copies it sees only what landed by
    /// the time its queue runs. Returns a ticket for [`Self::read_result`].
    pub fn queue_read(&self, tensor: &TensorHandle) -> usize {
        let id = sentinel_id(tensor).expect("queue_read on a null handle");
        let mut st = self.lock();
        let (root, offset) = st.resolve(id, 0);
        let len = st
            .tensor_bytes(id)
            .expect("queue_read on a tensor of unknown size");
        let device = st.root_device.get(&root).copied().unwrap_or(0);
        let ticket = st.reads.len();
        if self.deferred_copies {
            st.reads.push(None);
            st.queue(device).push_back(QueuedOp::Read {
                root,
                offset,
                len,
                ticket,
            });
        } else {
            let bytes = st.read(root, offset, len);
            st.reads.push(Some(bytes));
        }
        ticket
    }

    /// The bytes a [`Self::queue_read`] saw, or `None` while still queued.
    #[must_use]
    pub fn read_result(&self, ticket: usize) -> Option<Vec<u8>> {
        self.lock().reads[ticket].clone()
    }

    /// `tensor`'s current device bytes as range copies left them (unwritten
    /// bytes read as zero). A view reads its own window of its root.
    #[must_use]
    pub fn device_bytes(&self, tensor: &TensorHandle) -> Vec<u8> {
        self.device_bytes_id(sentinel_id(tensor).expect("device_bytes on a null handle"))
    }

    /// [`Self::device_bytes`] by sentinel id, for a test that holds only the
    /// id a wire or view call recorded.
    #[must_use]
    pub fn device_bytes_id(&self, id: u32) -> Vec<u8> {
        let st = self.lock();
        let (root, offset) = st.resolve(id, 0);
        let len = st
            .tensor_bytes(id)
            .expect("device_bytes on a tensor of unknown size");
        st.read(root, offset, len)
    }

    /// Write device bytes at `offset` into the allocation `id` resolves to,
    /// so a test can give a copy engine a known page to read.
    pub fn write_device_bytes_id(&self, id: u32, offset: usize, bytes: &[u8]) {
        let mut st = self.lock();
        let (root, offset) = st.resolve(id, offset);
        st.write(root, offset, bytes);
    }

    /// Host-region bytes at `addr`, the destination a fake mirror copy wrote.
    #[must_use]
    pub fn host_region_bytes(&self, addr: usize, len: usize) -> Option<Vec<u8>> {
        let region = self
            .host_region_mem
            .lock()
            .expect("host region log")
            .iter()
            .find(|r| {
                let bytes = r.bytes.lock().expect("host region bytes");
                addr >= r.base && addr + len <= r.base + bytes.len()
            })
            .map(|r| (r.base, std::sync::Arc::clone(&r.bytes)))?;
        let offset = addr - region.0;
        let bytes = region.1.lock().expect("host region bytes");
        Some(bytes[offset..offset + len].to_vec())
    }

    /// [`Self::view_root`] by sentinel id.
    #[must_use]
    pub fn view_root_id(&self, id: u32) -> (u32, usize) {
        self.lock().resolve(id, 0)
    }

    /// The root allocation `tensor` resolves to, and its byte offset into it.
    #[must_use]
    pub fn view_root(&self, tensor: &TensorHandle) -> Option<(u32, usize)> {
        Some(self.view_root_id(sentinel_id(tensor)?))
    }

    /// Snapshot of every range copy so far, in issue order.
    #[must_use]
    pub fn range_copy_calls(&self) -> Vec<RangeCopyCall> {
        self.lock().range_copy_calls.clone()
    }

    fn check_device(&self, device: usize) {
        if let Some(n) = self.devices {
            assert!(
                device < n,
                "device {device} is outside this fake's {n} devices"
            );
        }
    }

    /// Lands or queues a range copy into `dst`, after the shim's bounds check.
    fn range_copy(
        &self,
        dst: &TensorHandle,
        dst_offset: usize,
        byte_len: usize,
        from_pad: bool,
        source: CopySource,
    ) {
        let dst_id = sentinel_id(dst);
        let mut st = self.lock();
        let (root, root_offset, device) = match dst_id {
            Some(id) => {
                if let Some(bytes) = st.tensor_bytes(id) {
                    assert!(
                        dst_offset <= bytes && byte_len <= bytes - dst_offset,
                        "range copy [{dst_offset}, {dst_offset}+{byte_len}) is outside the \
                         {bytes}-byte destination",
                    );
                }
                let (root, offset) = st.resolve(id, dst_offset);
                (
                    Some(root),
                    offset,
                    st.root_device.get(&root).copied().unwrap_or(0),
                )
            }
            None => (None, dst_offset, 0),
        };
        self.check_device(device);
        let payload = match &source {
            CopySource::Snapshot(bytes) => bytes.clone(),
            CopySource::Pad { pad, offset, .. } => pad.read(*offset, byte_len),
        };
        st.range_copy_calls.push(RangeCopyCall {
            dst_id,
            root_id: root,
            device,
            dst_offset,
            root_offset,
            byte_len,
            from_pad,
            payload,
        });
        let Some(root) = root else { return };
        if self.deferred_copies {
            if let CopySource::Pad {
                pad, tracked: true, ..
            } = &source
            {
                pad.pending.fetch_add(1, Ordering::AcqRel);
            }
            st.queue(device).push_back(QueuedOp::Copy {
                root,
                offset: root_offset,
                len: byte_len,
                source,
            });
        } else {
            let bytes = match source {
                CopySource::Snapshot(bytes) => bytes,
                CopySource::Pad { pad, offset, .. } => pad.read(offset, byte_len),
            };
            st.write(root, root_offset, &bytes);
        }
    }

    /// Fails the next `n` captures with a null output map that is no refusal.
    /// The real bridge ends the process on a failed capture instead; the
    /// registry boot's spec tests use this as the cheapest empty map.
    pub fn fail_next_captures(&self, n: usize) {
        self.lock().failing_captures = n;
    }

    /// Fails the next `n` device-to-host tensor copies with a null handle, as a
    /// driver does when the copy's destination allocation or the copy fails.
    pub fn fail_next_tensor_copies(&self, n: usize) {
        self.lock().failing_tensor_copies = n;
    }

    /// Fails the next `n` async copies into host pads, as a driver does when
    /// it cannot enqueue the copy.
    pub fn fail_next_host_pad_copies(&self, n: usize) {
        self.lock().failing_host_pad_copies = n;
    }

    /// Returns the capture and replay keys in submission order.
    #[must_use]
    pub fn graph_calls(&self) -> Vec<(&'static str, u64)> {
        self.lock().graph_calls.clone()
    }

    /// Copies scalar-slot payloads while their borrowed buffers are live.
    #[must_use]
    pub fn with_scalar_recording(mut self) -> Self {
        self.record_scalar_values = true;
        self
    }

    /// Report `count` inputs for every compiled model.
    #[must_use]
    pub fn with_model_input_count(mut self, count: usize) -> Self {
        self.model_input_count = Some(count);
        self
    }

    /// Set the handle [`compute_stream_handle`] reports from now on. Takes
    /// `&self` so a test can change it AFTER allocation, which is the case
    /// same-stream assertions exist to catch.
    pub fn set_compute_stream_handle(&self, handle: u64) {
        self.compute_stream_handle
            .store(handle, std::sync::atomic::Ordering::Relaxed);
    }

    /// Keep every fence recorded from now on pending until
    /// [`Self::complete_fences`] (`false` releases them all).
    pub fn hold_fences(&self, hold: bool) {
        self.fences
            .hold
            .store(hold, std::sync::atomic::Ordering::SeqCst);
    }

    /// Complete every fence recorded so far.
    pub fn complete_fences(&self) {
        use std::sync::atomic::Ordering::SeqCst;
        self.fences
            .completed
            .store(self.fences.recorded.load(SeqCst), SeqCst);
    }

    /// Make every fence report a device error (`false` clears it).
    pub fn fail_fences(&self, fail: bool) {
        self.fences
            .fail
            .store(fail, std::sync::atomic::Ordering::SeqCst);
    }

    /// Make the fences recorded on `device` report a device error, while the
    /// others follow [`Self::hold_fences`] (`None` clears it).
    pub fn fail_fences_on_device(&self, device: Option<usize>) {
        self.fences.fail_device.store(
            device.map_or(0, |d| d + 1),
            std::sync::atomic::Ordering::SeqCst,
        );
    }

    /// Hand out a side-stream copy engine
    /// ([`RuntimeBridge::peer_copy_engine`]). Its fences share
    /// [`Self::hold_fences`]' clock.
    #[must_use]
    pub fn with_peer_copy_engine(mut self) -> Self {
        self.peer_copy_engine = true;
        self
    }

    /// Report no peer access ([`RuntimeBridge::peer_access_available`]).
    #[must_use]
    pub fn with_no_peer_access(mut self) -> Self {
        self.no_peer_access = true;
        self
    }

    /// Every submit to the copy engine, in order.
    #[must_use]
    pub fn peer_copy_submits(&self) -> Vec<FakePeerCopySubmit> {
        self.peer_copies.lock().expect("copy log").clone()
    }

    /// The device of every fence recorded, in order.
    #[must_use]
    pub fn fence_devices(&self) -> Vec<usize> {
        self.fences.devices.lock().expect("fence log").clone()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().expect("FakeBridge state mutex poisoned")
    }

    /// Configure `get_tensor_from_map(name)` to return a handle with
    /// the given sentinel `id`. Calls without a configured key return
    /// a null handle.
    pub fn set_map_lookup(&self, name: &str, id: u32) {
        self.lock().map_lookup.insert(name.to_owned(), id);
    }

    /// Queue a one-shot `get_tensor_from_map(name)` answer: the next probe
    /// of `name` returns `id`, ahead of [`Self::set_map_lookup`]. Lets a test
    /// tell apart same-named outputs of different stages by dispatch order.
    pub fn queue_map_lookup(&self, name: &str, id: u32) {
        self.lock()
            .map_lookup_queue
            .entry(name.to_owned())
            .or_default()
            .push_back(id);
    }

    /// Install per-handle metadata for the given sentinel id.
    pub fn set_tensor_meta(&self, id: u32, meta: FakeTensorMeta) {
        self.lock().tensor_meta.insert(id, meta);
    }

    /// Sets concrete dimensions for a diagnostic tensor.
    pub fn set_tensor_shape(&self, id: u32, shape: Vec<i64>) {
        self.lock().tensor_shapes.insert(id, shape);
    }

    /// Drops a recorded tensor shape, so the next `wire` of that handle
    /// sees `tensor_shape` return `None` again -- the state a bridge is
    /// in for a handle it never reported, which allocations no longer
    /// leave behind.
    pub fn unset_tensor_shape(&self, id: u32) {
        self.lock().tensor_shapes.remove(&id);
    }

    /// Configure `named_submodel_input_info(model_name)` to report the given
    /// input count and size-slot byte size. Unset names return `None`, the
    /// non-introspectable default.
    pub fn set_named_submodel_input_info(&self, model_name: &str, num_inputs: usize, size: u64) {
        self.lock()
            .named_input_info
            .insert(model_name.to_owned(), (num_inputs, size));
    }

    /// Every `named_submodel_input_info` call so far, as (submodel, `size_slot`).
    #[must_use]
    pub fn named_input_probe_slots(&self) -> Vec<(String, usize)> {
        self.lock().named_input_probe_slots.clone()
    }

    /// Configure `submodel_tensors(model_name, side)` to report `tensors`;
    /// an empty `model_name` stands for the first submodel. Unset names
    /// return `None`, the non-introspectable default.
    pub fn set_submodel_tensors(
        &self,
        model_name: &str,
        side: TensorSide,
        tensors: Vec<DeclaredTensor>,
    ) {
        self.lock()
            .submodel_tensors
            .insert((model_name.to_owned(), side), tensors);
    }

    /// Configure `input_size_bytes(slot_idx)` to report `size` bytes, as a
    /// compiled model declares it. Unset slots return `None`, the
    /// non-introspectable default.
    pub fn set_input_size_bytes(&self, slot_idx: usize, size: u64) {
        self.lock().input_size_bytes.insert(slot_idx, size);
    }

    /// Snapshot of every recorded `alloc_gpu_tensor` call so far.
    #[must_use]
    pub fn alloc_calls(&self) -> Vec<AllocCall> {
        self.lock().alloc_calls.clone()
    }

    /// Snapshot of every recorded `create_view` call so far.
    #[must_use]
    pub fn create_view_calls(&self) -> Vec<CreateViewCall> {
        self.lock().create_view_calls.clone()
    }

    /// Snapshot of every recorded `create_view_at` call so far.
    #[must_use]
    pub fn create_view_at_calls(&self) -> Vec<CreateViewAtCall> {
        self.lock().create_view_at_calls.clone()
    }

    /// Snapshot of every recorded `create_input_map` call so far.
    #[must_use]
    pub fn create_input_map_calls(&self) -> Vec<CreateInputMapCall> {
        self.lock().create_input_map_calls.clone()
    }

    /// An in-flight handle on a fresh output map, recording `tag` in
    /// [`Self::execution_order`].
    fn async_output(&mut self, tag: &'static str) -> crate::AsyncExecToken {
        unsafe fn free_map(ptr: *mut std::ffi::c_void) {
            // SAFETY: the token owns the matching boxed map.
            unsafe { drop(Box::from_raw(ptr.cast::<TensorMapHandle>())) };
        }
        assert!(
            self.record_execute,
            "FakeBridge async execution: opt in via with_execute_recording()"
        );
        let mut st = self.lock();
        let id = st.fresh_id();
        st.execution_order.push(tag);
        drop(st);
        let ptr = Box::into_raw(Box::new(TensorMapHandle::test_sentinel(id)));
        // SAFETY: free_map releases this allocation if it is not awaited.
        unsafe { crate::AsyncExecToken::new(ptr.cast(), free_map) }
    }

    /// Snapshot of every recorded `execute_model_with` call so far (empty
    /// unless [`Self::with_execute_recording`] was set).
    #[must_use]
    pub fn execute_model_with_calls(&self) -> Vec<ExecuteModelWithCall> {
        self.lock().execute_model_with_calls.clone()
    }

    /// Snapshot of every recorded chained launch (`_keep` or `_multi`) so far.
    #[must_use]
    pub fn chained_calls(&self) -> Vec<ChainedCall> {
        self.lock().chained_calls.clone()
    }

    fn record_chain(&self, model_id: Option<u32>, outputs: &[&str], inputs: &[&str]) {
        self.lock().chained_calls.push(ChainedCall {
            model_id,
            threads: (outputs.iter().zip(inputs))
                .map(|(output, input)| ((*output).to_owned(), (*input).to_owned()))
                .collect(),
        });
    }

    /// Ordered forward and event operations for eager boundary-fence tests.
    #[must_use]
    pub fn execution_order(&self) -> Vec<&'static str> {
        self.lock().execution_order.clone()
    }

    /// Snapshot of every recorded `wire_slot` call so far.
    #[must_use]
    pub fn wire_slot_calls(&self) -> Vec<WireSlotCall> {
        self.lock().wire_slot_calls.clone()
    }

    /// Snapshot of every recorded `wire_scalar_slot` call so far.
    #[must_use]
    pub fn wire_scalar_slot_calls(&self) -> Vec<WireScalarSlotCall> {
        self.lock().wire_scalar_slot_calls.clone()
    }

    /// Returns the slot indices and copied payloads recorded at wiring time.
    #[must_use]
    pub fn wire_scalar_slot_values(&self) -> Vec<(usize, Vec<u8>)> {
        self.lock().wire_scalar_slot_values.clone()
    }

    /// Snapshot of every recorded `copy_to_tensor` call so far.
    #[must_use]
    pub fn copy_to_tensor_calls(&self) -> Vec<CopyToTensorCall> {
        self.lock().copy_to_tensor_calls.clone()
    }

    /// Snapshot of every recorded `upload_to_gpu` call so far, with the
    /// full uploaded payload. The upload itself is recorded as an alloc on
    /// device 0, as `upload_to_gpu_on`'s is on its device.
    #[must_use]
    pub fn upload_to_gpu_calls(&self) -> Vec<UploadToGpuCall> {
        self.lock().upload_to_gpu_calls.clone()
    }

    /// Snapshot of every `upload_to_gpu_on` call so far, with the uploaded
    /// payload's prefix. The upload itself is recorded as an alloc on its
    /// device, as `upload_to_gpu`'s is on device 0.
    #[must_use]
    pub fn upload_to_gpu_on_calls(&self) -> Vec<CopyToTensorCall> {
        self.lock().upload_to_gpu_on_calls.clone()
    }

    /// Snapshot of every recorded `zero_tensor_range` call, in issue order.
    #[must_use]
    pub fn zero_tensor_range_calls(&self) -> Vec<ZeroTensorRangeCall> {
        self.lock().zero_tensor_range_calls.clone()
    }

    /// Snapshot of every recorded `copy_tensor_range` call, in issue order.
    #[must_use]
    pub fn copy_tensor_range_calls(&self) -> Vec<CopyTensorRangeCall> {
        self.lock().copy_tensor_range_calls.clone()
    }

    /// The size of every batched `copy_tensor_ranges` call, in issue order (each
    /// range of a batch is also in [`Self::copy_tensor_range_calls`]).
    #[must_use]
    pub fn copy_tensor_ranges_batches(&self) -> Vec<usize> {
        self.lock().copy_tensor_ranges_batches.clone()
    }

    /// The sentinel id this fake gave `tensor`, to match recorded calls.
    #[must_use]
    pub fn sentinel_id_of(&self, tensor: &TensorHandle) -> Option<u32> {
        sentinel_id(tensor)
    }

    pub fn copy_to_tensor_range_calls(&self) -> Vec<CopyToTensorRangeCall> {
        self.lock().copy_to_tensor_range_calls.clone()
    }

    /// Ordered list of names probed via `get_tensor_from_map`.
    #[must_use]
    pub fn get_tensor_from_map_probes(&self) -> Vec<String> {
        self.lock().get_tensor_from_map_probes.clone()
    }

    /// Sentinel ids of the tensors `copy_tensor_to_host` ran on, in order.
    #[must_use]
    pub fn copy_tensor_to_host_ids(&self) -> Vec<u32> {
        self.lock().copy_tensor_to_host_calls.clone()
    }

    /// Count of `copy_tensor_to_host` calls.
    #[must_use]
    pub fn copy_tensor_to_host_calls(&self) -> usize {
        self.lock().copy_tensor_to_host_calls.len()
    }

    /// Count of `copy_tensor_owned` calls.
    #[must_use]
    pub fn copy_tensor_owned_calls(&self) -> usize {
        self.lock().copy_tensor_owned_calls
    }

    /// Count of `synchronize_devices` calls.
    #[must_use]
    pub fn synchronize_devices_calls(&self) -> usize {
        self.lock().synchronize_devices_calls
    }

    /// Count of `free_gpu_memory_bytes_on` queries, so a test can hold a
    /// step path to never asking the allocator what is free.
    #[must_use]
    pub fn free_gpu_memory_queries(&self) -> usize {
        self.lock().free_gpu_memory_queries
    }

    /// Where each `synchronize_devices` fell in [`Self::execution_order`]:
    /// the number of operations recorded before it.
    #[must_use]
    pub fn device_sync_positions(&self) -> Vec<usize> {
        self.lock().device_sync_positions.clone()
    }

    /// MEF paths passed to `load_mef`, in call order.
    #[must_use]
    pub fn load_mef_calls(&self) -> Vec<String> {
        self.lock().load_mef_calls.clone()
    }

    /// Count of `init_mef` calls.
    #[must_use]
    pub fn init_mef_calls(&self) -> usize {
        self.lock().init_mef_calls
    }

    /// Every `init_mef_with_weights` binding, in call order.
    #[must_use]
    pub fn weight_bindings(&self) -> Vec<WeightBinding> {
        self.lock().weight_bindings.clone()
    }
}

/// An in-flight handle whose await yields `output`, as a launch returns.
fn async_token(output: TensorMapHandle) -> crate::AsyncExecToken {
    unsafe fn free_map(ptr: *mut std::ffi::c_void) {
        // SAFETY: the token owns the matching boxed map.
        unsafe { drop(Box::from_raw(ptr.cast::<TensorMapHandle>())) };
    }
    let ptr = Box::into_raw(Box::new(output));
    // SAFETY: free_map releases this allocation if it is not awaited.
    unsafe { crate::AsyncExecToken::new(ptr.cast(), free_map) }
}

/// Extract the sentinel id from a handle's pointer, or `None` if the
/// handle is null. Panics if the pointer is not a tagged sentinel,
/// which would indicate a bridge mixing real and fake handles.
fn sentinel_id<T, D: crate::capi_handle::Deleter<T>>(
    handle: &crate::capi_handle::CAPIHandle<T, D>,
) -> Option<u32> {
    if handle.is_null() {
        return None;
    }
    let addr = handle.as_ptr() as usize;
    assert!(
        addr & 1 != 0,
        "FakeBridge received a non-sentinel pointer (mixing fakes with real handles?)",
    );
    Some(u32::try_from(addr >> 3).expect("sentinel id overflowed u32"))
}

impl crate::traits::RuntimeBridge for FakeBridge {
    fn target_checkpoint_identity(&self) -> CheckpointIdentity {
        self.target_checkpoint_identity.clone()
    }

    fn alloc_gpu_tensor(&mut self, name: &str, shape: &[i64], dtype: Dtype) -> TensorHandle {
        self.alloc_gpu_tensor_on(name, shape, dtype, 0)
    }

    fn alloc_gpu_tensor_on(
        &mut self,
        name: &str,
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
        self.check_device(device_index);
        let mut st = self.lock();
        let id = st.fresh_id();
        st.root_device.insert(id, device_index);
        st.alloc_calls.push(AllocCall {
            name: name.to_owned(),
            shape: shape.to_vec(),
            dtype,
            device_index,
            id,
            zeroed_on_stream: false,
            uninitialized: false,
        });
        st.tensor_shapes.insert(id, shape.to_vec());
        st.tensor_meta.insert(
            id,
            FakeTensorMeta {
                dtype,
                num_elements: elem_product(shape),
                data: vec![],
            },
        );
        TensorHandle::test_sentinel(id)
    }

    fn upload_to_gpu(
        &mut self,
        name: &str,
        bytes: &[u8],
        shape: &[i64],
        dtype: Dtype,
    ) -> TensorHandle {
        let elems = elem_product(shape);
        let tensor = self.alloc_gpu_tensor(name, shape, dtype);
        let src = bytes[..elems * dtype.size_bytes()].to_vec();
        let mut st = self.lock();
        if self.upload_backing
            && let Some(id) = sentinel_id(&tensor)
        {
            st.tensor_meta.insert(
                id,
                FakeTensorMeta {
                    dtype,
                    num_elements: elems,
                    data: src.clone(),
                },
            );
        }
        st.upload_to_gpu_calls.push(UploadToGpuCall {
            tensor_id: sentinel_id(&tensor),
            shape: shape.to_vec(),
            dtype,
            src,
        });
        tensor
    }

    fn upload_to_gpu_on(
        &mut self,
        name: &str,
        bytes: &[u8],
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
        let tensor = self.alloc_gpu_tensor_on(name, shape, dtype, device_index);
        let total = elem_product(shape) * dtype.size_bytes();
        let src_prefix = bytes[..total][..total.min(16)].to_vec();
        self.lock().upload_to_gpu_on_calls.push(CopyToTensorCall {
            tensor_id: sentinel_id(&tensor),
            src_addr: bytes.as_ptr() as usize,
            src_prefix,
        });
        tensor
    }

    fn create_view(&self, src: &TensorHandle, new_shape: &[i64], dtype: Dtype) -> TensorHandle {
        let mut st = self.lock();
        let id = st.fresh_id();
        if let Some(src_id) = sentinel_id(src) {
            let root = st.resolve(src_id, 0);
            st.roots.insert(id, root);
        }
        st.create_view_calls.push(CreateViewCall {
            src_id: sentinel_id(src),
            new_shape: new_shape.to_vec(),
            dtype,
            view_id: id,
        });
        st.tensor_meta.insert(
            id,
            FakeTensorMeta {
                dtype,
                num_elements: elem_product(new_shape),
                data: vec![],
            },
        );
        TensorHandle::test_sentinel(id)
    }

    fn create_view_at(
        &self,
        src: &TensorHandle,
        byte_offset: usize,
        new_shape: &[i64],
        dtype: Dtype,
    ) -> TensorHandle {
        let mut st = self.lock();
        let src_id = sentinel_id(src);
        // Mirror the real shim's bounds check when the source's size is known: a
        // view reaching past the buffer would alias whatever follows it.
        if let Some(meta) = src_id.and_then(|id| st.tensor_meta.get(&id)) {
            let src_bytes = meta.num_elements * meta.dtype.size_bytes();
            let view_bytes = elem_product(new_shape) * dtype.size_bytes();
            assert!(
                byte_offset <= src_bytes && view_bytes <= src_bytes - byte_offset,
                "create_view_at: range [{byte_offset}, {byte_offset}+{view_bytes}) is outside the {src_bytes}-byte source",
            );
        }
        let id = st.fresh_id();
        if let Some(src_id) = src_id {
            let root = st.resolve(src_id, byte_offset);
            st.roots.insert(id, root);
        }
        st.create_view_at_calls.push(CreateViewAtCall {
            src_id,
            byte_offset,
            new_shape: new_shape.to_vec(),
            dtype,
            view_id: id,
        });
        st.tensor_meta.insert(
            id,
            FakeTensorMeta {
                dtype,
                num_elements: elem_product(new_shape),
                data: vec![],
            },
        );
        TensorHandle::test_sentinel(id)
    }

    fn copy_to_tensor(&mut self, tensor: &TensorHandle, src: &[u8]) {
        let mut st = self.lock();
        let id = sentinel_id(tensor);
        // As on the real bridge, `src` must hold one destination tensor's
        // worth of bytes. The fake knows the destination's geometry from its
        // alloc record, or from the view record when it is a view over one.
        let geometry = id.and_then(|id| {
            st.alloc_calls
                .iter()
                .find(|c| c.id == id)
                .map(|c| (c.shape.clone(), c.dtype))
                .or_else(|| {
                    st.create_view_calls
                        .iter()
                        .find(|v| v.view_id == id)
                        .map(|v| (v.new_shape.clone(), v.dtype))
                })
                .or_else(|| {
                    st.create_view_at_calls
                        .iter()
                        .find(|v| v.view_id == id)
                        .map(|v| (v.new_shape.clone(), v.dtype))
                })
        });
        let src_prefix = geometry
            .map(|(shape, dtype)| {
                let bytes = elem_product(&shape) * dtype.size_bytes();
                src[..bytes][..bytes.min(16)].to_vec()
            })
            .unwrap_or_default();
        st.copy_to_tensor_calls.push(CopyToTensorCall {
            tensor_id: id,
            src_addr: src.as_ptr() as usize,
            src_prefix,
        });
    }

    unsafe fn copy_to_tensor_range(
        &mut self,
        dst: &TensorHandle,
        dst_offset: usize,
        src_data: *const u8,
        byte_len: usize,
    ) {
        // The call log of raw-pointer range copies, whatever the source.
        // SAFETY: the caller contract is `byte_len` readable bytes.
        let logged = unsafe { std::slice::from_raw_parts(src_data, byte_len) }.to_vec();
        self.lock()
            .copy_to_tensor_range_calls
            .push(CopyToTensorRangeCall {
                tensor_id: sentinel_id(dst),
                byte_offset: dst_offset,
                bytes: logged,
            });
        // A raw pointer into a pad is page-locked memory: the driver reads it
        // when the copy runs and records no use, so the pad's release does
        // not wait for it. Any other pointer is pageable and snapshotted now.
        let pad = self
            .lock()
            .pads
            .iter()
            .find(|p| p.contains(src_data as usize, byte_len))
            .cloned();
        let source = match pad {
            Some(pad) if self.deferred_copies => {
                let offset = src_data as usize - pad.ptr as usize;
                CopySource::Pad {
                    pad,
                    offset,
                    tracked: false,
                }
            }
            _ => CopySource::Snapshot(if byte_len == 0 {
                Vec::new()
            } else {
                // SAFETY: the caller contract is `byte_len` readable bytes.
                unsafe { std::slice::from_raw_parts(src_data, byte_len) }.to_vec()
            }),
        };
        self.range_copy(dst, dst_offset, byte_len, false, source);
    }

    fn copy_host_pad_to_tensor_range(
        &mut self,
        dst: &TensorHandle,
        dst_offset: usize,
        pad: &crate::HostPadToken,
        src_offset: usize,
        byte_len: usize,
    ) -> bool {
        assert!(
            src_offset <= pad.len() && byte_len <= pad.len() - src_offset,
            "pad copy [{src_offset}, {src_offset}+{byte_len}) is outside the {}-byte pad",
            pad.len(),
        );
        // SAFETY: every pad this fake hands out is a boxed `Arc<FakePad>`.
        let shared = unsafe { &*pad.as_raw().cast::<Arc<FakePad>>() }.clone();
        self.range_copy(
            dst,
            dst_offset,
            byte_len,
            true,
            CopySource::Pad {
                pad: shared,
                offset: src_offset,
                tracked: true,
            },
        );
        true
    }

    fn compute_stream_handle(&self, _device_index: usize) -> u64 {
        self.compute_stream_handle
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    fn zero_tensor_range(&mut self, tensor: &TensorHandle, byte_offset: usize, byte_len: usize) {
        let mut st = self.lock();
        if self.record_copy_order {
            st.execution_order.push("zero");
        }
        if let Some(meta) = sentinel_id(tensor).and_then(|id| st.tensor_meta.get_mut(&id))
            && !meta.data.is_empty()
        {
            meta.data[byte_offset..byte_offset + byte_len].fill(0);
        }
        // Device memory exists only where something wrote, and unwritten
        // bytes already read as zero.
        if let Some(id) = sentinel_id(tensor) {
            let (root, offset) = st.resolve(id, byte_offset);
            if st.device_mem.contains_key(&root) {
                st.write(root, offset, &vec![0; byte_len]);
            }
        }
        st.zero_tensor_range_calls.push(ZeroTensorRangeCall {
            tensor_id: sentinel_id(tensor),
            byte_offset,
            byte_len,
        });
    }

    fn copy_tensor_range(
        &mut self,
        dst: &TensorHandle,
        dst_offset: usize,
        src: &TensorHandle,
        src_offset: usize,
        byte_len: usize,
    ) {
        let mut st = self.lock();
        if self.record_copy_order {
            st.execution_order.push("copy");
        }
        // Materialize copies when the fixture supplied source bytes; ordinary
        // sentinel-only tests still record calls without allocating host data.
        let bytes = sentinel_id(src)
            .and_then(|id| st.tensor_meta.get(&id))
            .and_then(|meta| meta.data.get(src_offset..src_offset + byte_len))
            .map(<[u8]>::to_vec);
        if let Some(bytes) = bytes
            && let Some(meta) = sentinel_id(dst).and_then(|id| st.tensor_meta.get_mut(&id))
        {
            meta.data
                .resize(meta.num_elements * meta.dtype.size_bytes(), 0);
            meta.data[dst_offset..dst_offset + byte_len].copy_from_slice(&bytes);
        }
        if let (Some(src), Some(dst)) = (sentinel_id(src), sentinel_id(dst)) {
            let (source, source_offset) = st.resolve(src, src_offset);
            let (target, target_offset) = st.resolve(dst, dst_offset);
            if st.device_mem.contains_key(&source) {
                let bytes = st.read(source, source_offset, byte_len);
                st.write(target, target_offset, &bytes);
            }
        }
        st.copy_tensor_range_calls.push(CopyTensorRangeCall {
            dst_id: sentinel_id(dst),
            dst_offset,
            src_id: sentinel_id(src),
            src_offset,
            byte_len,
        });
    }

    fn copy_tensor_ranges(&mut self, copies: &[crate::TensorRangeCopy<'_>]) {
        if copies.is_empty() {
            return;
        }
        self.lock().copy_tensor_ranges_batches.push(copies.len());
        for c in copies {
            self.copy_tensor_range(c.dst, c.dst_offset, c.src, c.src_offset, c.byte_len);
        }
    }

    fn create_input_map(&mut self, num_slots: usize) -> TensorMapHandle {
        let mut st = self.lock();
        let id = st.fresh_id();
        st.create_input_map_calls.push(CreateInputMapCall {
            num_slots,
            map_id: id,
        });
        TensorMapHandle::test_sentinel(id)
    }

    /// The slots the map was created with, as the real bridge counts them.
    fn input_map_slot_count(&self, map: &TensorMapHandle) -> usize {
        let id = sentinel_id(map);
        self.lock()
            .create_input_map_calls
            .iter()
            .find(|c| Some(c.map_id) == id)
            .map_or(0, |c| c.num_slots)
    }

    fn wire_slot(&mut self, _map: &mut TensorMapHandle, slot_idx: usize, tensor: &TensorHandle) {
        let mut st = self.lock();
        let id = sentinel_id(tensor);
        let shape = id.and_then(|id| st.tensor_shapes.get(&id).cloned());
        st.wire_slot_calls.push(WireSlotCall {
            slot_idx,
            tensor_id: id,
            shape,
        });
    }

    unsafe fn wire_scalar_slot(
        &mut self,
        _map: &mut TensorMapHandle,
        slot_idx: usize,
        ptr: *mut u8,
        shape: &[i64],
        dtype: Dtype,
    ) {
        let mut st = self.lock();
        st.wire_scalar_slot_calls.push(WireScalarSlotCall {
            slot_idx,
            ptr_addr: ptr as usize,
            shape: shape.to_vec(),
            dtype,
        });
        if self.record_scalar_values {
            let bytes = elem_product(shape) * dtype.size_bytes();
            let payload = if bytes == 0 || ptr.is_null() {
                Vec::new()
            } else {
                // SAFETY: wire_scalar_slot's caller supplies this live buffer.
                unsafe { std::slice::from_raw_parts(ptr, bytes) }.to_vec()
            };
            st.wire_scalar_slot_values.push((slot_idx, payload));
        }
    }

    fn execute_model(&mut self, batch_id: u64, _: &mut TensorMapHandle) -> TensorMapHandle {
        if !self.record_execute {
            unimplemented!("FakeBridge::execute_model: opt in via with_execute_recording()")
        }
        let mut st = self.lock();
        let id = st.fresh_id();
        st.execution_order.push("execute");
        st.execute_model_with_calls.push(ExecuteModelWithCall {
            batch_id,
            model_id: None,
            output_map_id: id,
        });
        TensorMapHandle::test_sentinel(id)
    }

    fn execute_model_with(
        &mut self,
        batch_id: u64,
        model: &ModelHandle,
        _: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        if !self.record_execute {
            unimplemented!("FakeBridge::execute_model_with: opt in via with_execute_recording()")
        }
        let mut st = self.lock();
        let id = st.fresh_id();
        st.execution_order.push("execute");
        st.execute_model_with_calls.push(ExecuteModelWithCall {
            batch_id,
            model_id: sentinel_id(model),
            output_map_id: id,
        });
        TensorMapHandle::test_sentinel(id)
    }

    /// The main forward, enqueued without blocking: recorded as `execute`,
    /// like the synchronous one.
    fn execute_model_async(&mut self, input_map: &mut TensorMapHandle) -> crate::AsyncExecToken {
        let output = self.execute_model(0, input_map);
        async_token(output)
    }

    fn execute_model_async_with(
        &mut self,
        model: &ModelHandle,
        input_map: &mut TensorMapHandle,
    ) -> crate::AsyncExecToken {
        let output = self.execute_model_with(0, model, input_map);
        if let (Some(model), Some(output)) = (sentinel_id(model), sentinel_id(&output)) {
            let mut st = self.lock();
            if st.gate_free_models.contains(&model) {
                st.gate_free_outputs.insert(output);
            }
        }
        async_token(output)
    }

    /// A launch behind `after`, recorded as `execute_after`; `after` is
    /// consumed as the real launch does.
    fn execute_model_async_after(
        &mut self,
        model: &ModelHandle,
        input_map: &mut TensorMapHandle,
        after: crate::AsyncExecToken,
    ) -> crate::AsyncExecToken {
        drop(after);
        let token = self.execute_model_async_with(model, input_map);
        if let Some(last) = self.lock().execution_order.last_mut() {
            *last = "execute_after";
        }
        token
    }

    /// A sampler chained onto an in-flight forward without consuming it,
    /// recorded as `sampler_chain`.
    fn execute_chained_async_keep(
        &mut self,
        _prev: &crate::AsyncExecToken,
        model: &ModelHandle,
        _: &mut TensorMapHandle,
        prev_output_name: &str,
        input_name: &str,
    ) -> crate::AsyncExecToken {
        self.record_chain(sentinel_id(model), &[prev_output_name], &[input_name]);
        self.async_output("sampler_chain")
    }

    fn execute_chained_async_multi(
        &mut self,
        model: &ModelHandle,
        input_map: &mut TensorMapHandle,
        priors: Vec<crate::AsyncExecToken>,
        prior_output_names: &[&str],
        input_names: &[&str],
    ) -> crate::AsyncExecToken {
        drop(priors);
        self.record_chain(sentinel_id(model), prior_output_names, input_names);
        self.execute_model_async_with(model, input_map)
    }

    fn await_async_results(&mut self, handle: crate::AsyncExecToken) -> TensorMapHandle {
        // SAFETY: execute_model_async_with boxed this map; into_raw transfers ownership.
        let output = unsafe { *Box::from_raw(handle.into_raw().cast::<TensorMapHandle>()) };
        let gate_free =
            sentinel_id(&output).is_some_and(|id| self.lock().gate_free_outputs.remove(&id));
        if self.submission_behind_gates && !gate_free {
            self.run_host_tasks();
        }
        self.lock().execution_order.push("await");
        output
    }

    fn peer_access_available(&self) -> bool {
        !self.no_peer_access
    }

    fn peer_copy_engine(
        &mut self,
        arenas: &[&TensorHandle],
    ) -> Option<Box<dyn crate::PeerCopyEngine>> {
        self.peer_copy_engine.then(|| {
            Box::new(FakePeerCopyEngine {
                gate: std::sync::Arc::clone(&self.fences),
                log: std::sync::Arc::clone(&self.peer_copies),
                state: std::sync::Arc::clone(&self.state),
                host_region_mem: std::sync::Arc::clone(&self.host_region_mem),
                arenas: arenas.iter().map(|a| sentinel_id(a)).collect(),
            }) as Box<dyn crate::PeerCopyEngine>
        })
    }

    fn record_fence(&mut self, device_index: usize) -> Box<dyn crate::DeviceFence> {
        use std::sync::atomic::Ordering::SeqCst;
        self.fences
            .devices
            .lock()
            .expect("fence log")
            .push(device_index);
        let seq = self.fences.recorded.fetch_add(1, SeqCst) + 1;
        Box::new(FakeFence {
            gate: std::sync::Arc::clone(&self.fences),
            seq,
            device: device_index,
        })
    }

    fn synchronize_devices(&mut self) {
        if let Some(hook) = &self.device_wait_hook {
            hook(&self.execution_order());
        }
        let mut st = self.lock();
        st.synchronize_devices_calls += 1;
        let at = st.execution_order.len();
        st.device_sync_positions.push(at);
    }

    fn event_create(&mut self) -> crate::DeviceEventToken {
        unsafe fn free_event(_: *mut std::ffi::c_void) {}
        assert!(self.record_execute, "fake events require execute recording");
        let id = self.next_event_id;
        self.next_event_id = id.checked_add(1).expect("ran out of fake event ids");
        // SAFETY: this fake uses nonzero ids as opaque handles and never dereferences them.
        unsafe { crate::DeviceEventToken::new(id as *mut std::ffi::c_void, free_event) }
    }

    fn event_record(&mut self, event: &crate::DeviceEventToken) {
        let event_id = event.as_raw() as usize;
        self.recorded_event_ids.push(event_id);
        let mut st = self.lock();
        st.recorded_events.insert(event_id);
        st.event_recorded_at
            .insert(event_id, std::time::Instant::now());
        st.execution_order.push("record");
    }

    fn event_synchronize(&mut self, event: &crate::DeviceEventToken) {
        if let Some(hook) = &self.event_wait_hook {
            hook();
        }
        let event_id = event.as_raw() as usize;
        {
            let mut st = self.lock();
            assert!(
                st.recorded_events.contains(&event_id),
                "synchronized an event that was never recorded"
            );
            st.execution_order.push("synchronize");
        }
        self.synchronized_event_ids.push(event_id);
    }

    fn event_is_ready(&mut self, event: &crate::DeviceEventToken) -> bool {
        self.queried_event_ids.push(event.as_raw() as usize);
        self.lock().execution_order.push("query");
        !self.events_not_ready
    }

    fn event_create_timed(&mut self) -> Option<crate::DeviceEventToken> {
        // The live cost feed creates events on every armed step, not only a
        // bridge that records executions, so the guard does not apply.
        unsafe fn free_event(_: *mut std::ffi::c_void) {}
        if self.fail_timed_event_create {
            return None;
        }
        let id = self.next_event_id;
        self.next_event_id = id.checked_add(1).expect("ran out of fake event ids");
        self.created_timed_event_ids.push(id);
        // SAFETY: this fake uses nonzero ids as opaque handles and never dereferences them.
        Some(unsafe { crate::DeviceEventToken::new(id as *mut std::ffi::c_void, free_event) })
    }

    fn event_elapsed_ms(
        &mut self,
        start: &crate::DeviceEventToken,
        end: &crate::DeviceEventToken,
    ) -> Option<f64> {
        if self.fail_event_elapsed {
            return self.next_event_elapsed_ms.take();
        }
        if let Some(ms) = self.next_event_elapsed_ms.take() {
            return Some(ms);
        }
        if let Some(ms) = self.event_elapsed_ms {
            return Some(ms);
        }
        // Unscripted: wall time between the two records, as a device whose
        // events time the real span do.
        let st = self.lock();
        let started = st.event_recorded_at.get(&(start.as_raw() as usize))?;
        let ended = st.event_recorded_at.get(&(end.as_raw() as usize))?;
        Some(ended.duration_since(*started).as_secs_f64() * 1e3)
    }

    fn capture_graph_with(
        &mut self,
        batch_id: u64,
        _: &ModelHandle,
        key: u64,
        input_map: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        self.capture_graph(batch_id, key, input_map)
    }

    fn set_capture_headroom(&mut self, floor: &[usize]) {
        self.capture_headroom = floor.to_vec();
    }

    fn capture_headroom(&self) -> &[usize] {
        &self.capture_headroom
    }

    fn capture_refused(&self) -> bool {
        self.capture_refused
    }

    fn replay_graph_with(
        &mut self,
        batch_id: u64,
        _: &ModelHandle,
        key: u64,
        input_map: &mut TensorMapHandle,
    ) {
        self.replay_graph(batch_id, key, input_map);
    }

    fn signal_completion_flag(&mut self, flag: *mut core::ffi::c_void, value: u64) {
        let mut st = self.lock();
        if let Some(flag) = st.completion_flag_values.get(&(flag as usize)) {
            flag.store(value, Ordering::Release);
        }
        if self.gated_host_tasks {
            st.execution_order.push("signal");
        }
    }

    fn enqueue_gated_host_task(
        &mut self,
        flag: *mut core::ffi::c_void,
        value: u64,
        task: HostTask,
    ) -> Result<(), HostTask> {
        if !self.gated_host_tasks {
            return Err(task);
        }
        let mut st = self.lock();
        st.host_tasks.push_back((flag as usize, value, task));
        st.execution_order.push("gated_task");
        Ok(())
    }

    fn alloc_completion_flag(&mut self) -> *mut core::ffi::c_void {
        if self.completion_flags {
            let mut st = self.lock();
            let flag = 0x1000 + st.completion_flag_values.len() * 8;
            st.completion_flag_values.insert(flag, Arc::default());
            flag as *mut core::ffi::c_void
        } else {
            core::ptr::null_mut()
        }
    }

    fn try_reserve_device_bytes(
        &mut self,
        bytes: usize,
        device_index: usize,
    ) -> Option<TensorHandle> {
        if bytes > self.reservation_room(device_index) {
            if !self.spill_reservations {
                return None;
            }
            if let Some(stats) = &self.lock().alloc_stats {
                stats.driver_fallback(device_index, bytes as u64);
            }
        }
        self.reservable_devices.contains(&device_index).then(|| {
            TensorHandle::test_sentinel(u32::try_from(device_index).expect("device index"))
        })
    }

    fn alloc_gpu_tensor_zeroed_on(
        &mut self,
        name: &str,
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
        let tensor = self.alloc_gpu_tensor_on(name, shape, dtype, device_index);
        self.lock()
            .alloc_calls
            .last_mut()
            .expect("recorded above")
            .zeroed_on_stream = true;
        tensor
    }

    fn alloc_gpu_tensor_uninitialized_on(
        &mut self,
        name: &str,
        shape: &[i64],
        dtype: Dtype,
        device_index: usize,
    ) -> TensorHandle {
        let tensor = self.alloc_gpu_tensor_on(name, shape, dtype, device_index);
        let mut st = self.lock();
        let call = st.alloc_calls.last_mut().expect("recorded above");
        call.uninitialized = true;
        let id = call.id;
        st.write(
            id,
            0,
            &vec![UNINITIALIZED_BYTE; elem_product(shape) * dtype.size_bytes()],
        );
        tensor
    }

    fn alloc_host_region(
        &mut self,
        byte_size: usize,
        _row_bytes: usize,
        chunk_bytes: usize,
        device_index: usize,
        _alloc: crate::HostStagingAlloc,
        _mlock: bool,
    ) -> Result<(HostRegionToken, HostRegionChunks), String> {
        if !self.host_regions {
            return Err("this fake bridge does not register host memory".to_owned());
        }
        if self.devices.is_some_and(|n| device_index >= n) {
            return Err(format!("device {device_index} is not registered"));
        }
        if byte_size == 0 {
            return Err("a zero-byte host region".to_owned());
        }
        let bytes = std::sync::Arc::new(Mutex::new(vec![0_u8; byte_size]));
        let base = bytes.lock().expect("host region bytes").as_mut_ptr() as usize;
        self.host_region_mem
            .lock()
            .expect("host region log")
            .push(FakeHostRegionMem {
                base,
                bytes: std::sync::Arc::clone(&bytes),
            });
        let region = Box::new(FakeHostRegion { _bytes: bytes });
        let ptr = Box::into_raw(region).cast::<std::ffi::c_void>();
        // SAFETY: `ptr` is the live box above, freed exactly once by the token.
        let token = unsafe { HostRegionToken::new(ptr, byte_size, fake_host_region_free) };
        Ok((
            token,
            HostRegionChunks {
                bases: (0..byte_size.div_ceil(chunk_bytes))
                    .map(|i| base + i * chunk_bytes)
                    .collect(),
                chunk_bytes,
            },
        ))
    }

    fn alloc_host_pad(&mut self, len: usize, device: usize) -> Option<crate::HostPadToken> {
        if !self.host_pads || len == 0 {
            return None;
        }
        if let Some(index) = self.refused_pad_sizes.iter().position(|&size| size == len) {
            self.refused_pad_sizes.swap_remove(index);
            return None;
        }
        if self.refused_pads > 0 {
            self.refused_pads -= 1;
            return None;
        }
        self.check_device(device);
        let pad = Arc::new(FakePad::new(len, device));
        let host = pad.ptr;
        let mut st = self.lock();
        st.host_pads.push(host as usize);
        st.host_pad_devices.push(pad.device);
        st.pads.push(Arc::clone(&pad));
        drop(st);
        let raw = Box::into_raw(Box::new(pad)).cast::<core::ffi::c_void>();
        // SAFETY: `host` addresses `len` bytes kept alive by the `Arc`, and
        // `free_fake_host_pad` releases the box exactly once.
        Some(unsafe { crate::HostPadToken::new(raw, host, len, free_fake_host_pad) })
    }

    fn copy_tensor_to_host_pad_async(
        &mut self,
        tensor: &TensorHandle,
        pad: &crate::HostPadToken,
    ) -> bool {
        if !self.host_pad_copies {
            return false;
        }
        let mut state = self.lock();
        if state.failing_host_pad_copies > 0 {
            state.failing_host_pad_copies -= 1;
            return false;
        }
        let id = sentinel_id(tensor).expect("host-pad copy of a null tensor");
        let meta = &state.tensor_meta[&id];
        let bytes = meta.num_elements * meta.dtype.size_bytes();
        assert_eq!(meta.data.len(), bytes, "host-pad source must have data");
        assert!(bytes <= pad.len(), "host-pad copy exceeds its capacity");
        // SAFETY: the fake owns the source bytes and the pad holds at least
        // `bytes` live bytes at a distinct heap allocation.
        unsafe { std::ptr::copy_nonoverlapping(meta.data.as_ptr(), pad.host_ptr(), bytes) };
        true
    }

    fn release_captured_graph(&mut self, _: &ModelHandle, key: u64) {
        assert!(
            self.record_graph,
            "FakeBridge::release_captured_graph requires graph recording"
        );
        self.lock().graph_calls.push(("release", key));
    }

    fn capture_graph(&mut self, _: u64, key: u64, _: &mut TensorMapHandle) -> TensorMapHandle {
        assert!(
            self.record_graph,
            "FakeBridge::capture_graph requires graph recording"
        );
        let floor = self.capture_headroom.clone();
        let held = crate::traits::claim_capture_headroom(self, &floor);
        self.capture_refused = held.is_none();
        let Some(_headroom) = held else {
            return TensorMapHandle::default();
        };
        let cost = self.capture_cost;
        let devices = self.reservable_devices.clone();
        if cost > 0 {
            let fits = devices.iter().all(|&device| {
                let held = floor.get(device).copied().unwrap_or(0);
                self.reservation_room(device) >= cost.saturating_add(held)
            });
            assert!(
                fits,
                "a capture that runs out of room above the floor ends the real bridge's process"
            );
            let bytes = [i64::try_from(cost).expect("cost fits i64")];
            for device in devices {
                drop(self.alloc_gpu_tensor_on("graph pool", &bytes, Dtype::Uint8, device));
            }
        }
        let mut st = self.lock();
        if st.failing_captures > 0 {
            st.failing_captures -= 1;
            st.graph_calls.push(("capture_failed", key));
            return TensorMapHandle::default();
        }
        st.graph_calls.push(("capture", key));
        st.execution_order.push("capture");
        TensorMapHandle::test_sentinel(st.fresh_id())
    }

    fn replay_graph(&mut self, _: u64, key: u64, _: &mut TensorMapHandle) {
        assert!(
            self.record_graph,
            "FakeBridge::replay_graph requires graph recording"
        );
        let mut st = self.lock();
        st.graph_calls.push(("replay", key));
        st.execution_order.push("replay");
    }

    fn get_tensor_from_map(&mut self, _: &mut TensorMapHandle, name: &str) -> TensorHandle {
        let mut st = self.lock();
        st.get_tensor_from_map_probes.push(name.to_owned());
        let queued = st
            .map_lookup_queue
            .get_mut(name)
            .and_then(VecDeque::pop_front);
        match queued.or_else(|| st.map_lookup.get(name).copied()) {
            Some(id) => TensorHandle::test_sentinel(id),
            None => TensorHandle::null(),
        }
    }

    fn copy_tensor_to_host(&mut self, tensor: &TensorHandle) -> TensorHandle {
        if let Some(hook) = &self.device_wait_hook {
            hook(&self.execution_order());
        }
        let mut st = self.lock();
        st.copy_tensor_to_host_calls.extend(sentinel_id(tensor));
        if st.failing_tensor_copies > 0 {
            st.failing_tensor_copies -= 1;
            return TensorHandle::null();
        }
        // Reuse the source sentinel id so callers can look up
        // installed metadata for the same id.
        match sentinel_id(tensor) {
            Some(id) => TensorHandle::test_sentinel(id),
            None => TensorHandle::null(),
        }
    }

    fn copy_tensor_owned(&mut self, tensor: &TensorHandle) -> Option<TensorHandle> {
        self.lock().copy_tensor_owned_calls += 1;
        // The copy reads as the source: the same sentinel id, and so the same
        // installed metadata and bytes.
        sentinel_id(tensor).map(TensorHandle::test_sentinel)
    }

    fn tensor_dtype(&self, tensor: &TensorHandle) -> Dtype {
        let st = self.lock();
        let id = sentinel_id(tensor).expect("tensor_dtype on null handle");
        st.tensor_meta
            .get(&id)
            .unwrap_or_else(|| panic!("tensor_dtype: no metadata configured for sentinel id {id}"))
            .dtype
    }

    fn tensor_num_elements(&self, tensor: &TensorHandle) -> usize {
        let st = self.lock();
        let id = sentinel_id(tensor).expect("tensor_num_elements on null handle");
        st.tensor_meta
            .get(&id)
            .unwrap_or_else(|| {
                panic!("tensor_num_elements: no metadata configured for sentinel id {id}")
            })
            .num_elements
    }

    fn tensor_shape(&self, tensor: &TensorHandle) -> Option<Vec<i64>> {
        let id = sentinel_id(tensor)?;
        // As MAX's tensor spec reports it: a zero extent is an empty axis,
        // and only a negative (dynamic) one reads as unknown.
        self.lock()
            .tensor_shapes
            .get(&id)
            .filter(|dims| dims.iter().all(|&dim| dim >= 0))
            .cloned()
    }

    unsafe fn tensor_data(&self, tensor: &TensorHandle) -> *const u8 {
        let st = self.lock();
        let id = sentinel_id(tensor).expect("tensor_data on null handle");
        let meta = st
            .tensor_meta
            .get(&id)
            .unwrap_or_else(|| panic!("tensor_data: no metadata configured for sentinel id {id}"));
        if meta.data.len() < meta.num_elements * meta.dtype.size_bytes() {
            assert!(
                self.tensor_addresses,
                "tensor_data: fake tensor {id} requires configured backing bytes",
            );
            // An address, never bytes: distinct per tensor and non-null, so a
            // caller that only stores the integer cannot tell them apart.
            return (0x1_0000_0000_usize + id as usize * 0x10_0000) as *const u8;
        }
        meta.data.as_ptr()
    }

    fn load_mef(&mut self, mef_path: &str) -> CompiledModelHandle {
        let mut st = self.lock();
        let id = st.fresh_id();
        st.load_mef_calls.push(mef_path.to_owned());
        let resident: usize = st
            .mef_resident_bytes
            .iter()
            .filter(|(path, _)| path == mef_path)
            .map(|&(_, bytes)| bytes)
            .sum();
        if let Some((_, free)) = st.device_memory.first_mut() {
            *free = free.saturating_sub(resident);
        }
        CompiledModelHandle::test_sentinel(id)
    }

    fn init_mef(&mut self, _: &CompiledModelHandle) -> ModelHandle {
        let mut st = self.lock();
        let id = st.fresh_id();
        st.init_mef_calls += 1;
        ModelHandle::test_sentinel(id)
    }

    fn try_load_mef(&mut self, mef_path: &str) -> Result<CompiledModelHandle, String> {
        if self
            .lock()
            .unloadable_mefs
            .iter()
            .any(|path| path == mef_path)
        {
            return Err(format!("{mef_path} does not load"));
        }
        Ok(self.load_mef(mef_path))
    }

    unsafe fn init_mef_with_weights(
        &mut self,
        _: &CompiledModelHandle,
        names: &[&str],
        ptrs: &[*const u8],
    ) -> ModelHandle {
        let mut st = self.lock();
        let id = st.fresh_id();
        st.init_mef_calls += 1;
        st.weight_bindings.push(WeightBinding {
            names: names.iter().map(|n| (*n).to_owned()).collect(),
            // Addresses as integers: the fake records identity (which names
            // share one buffer), never dereferences them.
            addresses: ptrs.iter().map(|p| *p as usize).collect(),
        });
        ModelHandle::test_sentinel(id)
    }

    fn input_size_bytes(&self, slot_idx: usize) -> Option<u64> {
        self.lock().input_size_bytes.get(&slot_idx).copied()
    }

    fn named_submodel_input_info(
        &self,
        _compiled: &CompiledModelHandle,
        model_name: &str,
        size_slot: usize,
    ) -> Option<(usize, u64)> {
        let mut st = self.lock();
        st.named_input_probe_slots
            .push((model_name.to_owned(), size_slot));
        st.named_input_info.get(model_name).copied()
    }

    fn submodel_tensors(
        &self,
        _compiled: &CompiledModelHandle,
        model_name: Option<&str>,
        side: TensorSide,
    ) -> Option<Vec<DeclaredTensor>> {
        self.lock()
            .submodel_tensors
            .get(&(model_name.unwrap_or_default().to_owned(), side))
            .cloned()
    }

    fn gpu_sm_count(&self) -> usize {
        self.gpu_sm_count
    }

    fn model_input_count(&self, _compiled: &CompiledModelHandle) -> Option<usize> {
        self.model_input_count
    }

    fn alloc_stats_on(&self, index: usize) -> Option<crate::memory_ledger::AllocStats> {
        self.lock().alloc_stats.as_ref()?.stats(index)
    }

    fn reset_alloc_peaks_on(&self, index: usize) {
        if let Some(stats) = &self.lock().alloc_stats {
            stats.reset(index);
        }
    }

    fn max_single_allocation_bytes_on(&self, index: usize) -> Option<u64> {
        self.lock()
            .max_single_allocation_bytes
            .get(index)
            .copied()
            .filter(|&bytes| bytes > 0)
    }

    fn supports_growable_on(&self, index: usize) -> bool {
        self.lock()
            .growable_page_bytes
            .get(index)
            .is_some_and(|&bytes| bytes > 0)
    }

    fn alloc_gpu_tensor_growable_on(
        &mut self,
        name: &str,
        capacity_bytes: u64,
        size_bytes: u64,
        device_index: usize,
    ) -> Result<TensorHandle, String> {
        let page = (self.lock().growable_page_bytes.get(device_index).copied())
            .filter(|&bytes| bytes > 0)
            .ok_or_else(|| format!("{name}: device {device_index} cannot grow tensors"))?;
        let total = capacity_bytes.div_ceil(page) * page;
        let committed = (size_bytes.div_ceil(page) * page).min(total);
        let shape = [i64::try_from(capacity_bytes).map_err(|e| e.to_string())?];
        let tensor = self.alloc_gpu_tensor_zeroed_on(name, &shape, Dtype::Uint8, device_index);
        let id = sentinel_id(&tensor).expect("a fake tensor");
        self.lock().reserved.insert(id, (total, committed));
        Ok(tensor)
    }

    fn grow_tensor(
        &mut self,
        tensor: &TensorHandle,
        from_bytes: u64,
        committed_bytes: u64,
    ) -> Result<(), String> {
        let id = sentinel_id(tensor).ok_or("not a fake tensor")?;
        let mut st = self.lock();
        let device = st.root_device.get(&id).copied().unwrap_or(0);
        let page = st
            .growable_page_bytes
            .get(device)
            .copied()
            .filter(|&b| b > 0)
            .ok_or("the device cannot grow tensors")?;
        let entry = st.reserved.get_mut(&id).ok_or("not a growable tensor")?;
        let target = (committed_bytes.div_ceil(page) * page).min(entry.0);
        entry.1 = entry.1.max(target);
        let committed = entry.1;
        st.grows.push((id, committed));
        drop(st);
        if committed_bytes > from_bytes {
            let len = usize::try_from(committed_bytes.min(committed) - from_bytes)
                .map_err(|e| e.to_string())?;
            let from = usize::try_from(from_bytes).map_err(|e| e.to_string())?;
            crate::traits::RuntimeBridge::zero_tensor_range(self, tensor, from, len);
        }
        Ok(())
    }

    // TODO(HWB-1202): remove once the runtime's free-memory reading
    // reflects its allocations.
    fn set_device_resident_bytes(&mut self, resident_bytes: u64) {
        Self::set_device_resident_bytes(self, resident_bytes);
    }

    fn free_gpu_memory_bytes_on(&self, index: usize) -> usize {
        let mut st = self.lock();
        st.free_gpu_memory_queries += 1;
        let total = st.device_memory.get(index).map_or(0, |&(total, _)| total);
        let free = st
            .device_memory
            .get(index)
            .map_or(FAKE_FREE_GPU_MEMORY_BYTES, |&(_, free)| free);
        // TODO(HWB-1202): remove once the runtime's free-memory reading
        // reflects its allocations.
        crate::kv_sizing::overridden_free_bytes(total, free, st.device_resident_bytes)
    }

    fn total_gpu_memory_bytes_on(&self, index: usize) -> usize {
        self.lock()
            .device_memory
            .get(index)
            .map_or(0, |&(total, _)| total)
    }

    fn free_gpu_memory_bytes(&self) -> usize {
        self.free_gpu_memory_bytes_on(0)
    }
}

#[cfg(test)]
mod create_view_at_tests {
    use super::*;
    use crate::traits::RuntimeBridge;

    /// One arena, one view per leaf at `N - d_l`-style offsets: the fake records
    /// each call with its offset, shape and dtype, and hands back a fresh view.
    #[test]
    fn records_offset_views_of_an_arena() {
        let mut rt = FakeBridge::new();
        let arena = rt.alloc_gpu_tensor_on("arena", &[1 << 20], Dtype::Uint8, 0);
        let a = rt.create_view_at(&arena, 4096, &[16, 1024], Dtype::Uint8);
        let b = rt.create_view_at(&arena, 65_536, &[8, 256], Dtype::Float32);
        let calls = rt.create_view_at_calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].byte_offset, 4096);
        assert_eq!(calls[0].new_shape, vec![16, 1024]);
        assert_eq!(calls[1].byte_offset, 65_536);
        assert_eq!(calls[1].dtype, Dtype::Float32);
        assert_eq!(calls[0].src_id, calls[1].src_id);
        assert_ne!(calls[0].view_id, calls[1].view_id);
        assert_eq!(rt.tensor_num_elements(&a), 16 * 1024);
        assert_eq!(rt.tensor_num_elements(&b), 8 * 256);
        // A plain `create_view` is recorded separately.
        assert!(rt.create_view_calls().is_empty());
    }

    #[test]
    fn a_view_may_end_exactly_at_the_end_of_the_buffer() {
        let mut rt = FakeBridge::new();
        let arena = rt.alloc_gpu_tensor_on("arena", &[4096], Dtype::Uint8, 0);
        let _tail = rt.create_view_at(&arena, 4096 - 1024, &[1024], Dtype::Uint8);
        let _empty = rt.create_view_at(&arena, 4096, &[0], Dtype::Uint8);
    }

    #[test]
    #[should_panic(expected = "outside the 4096-byte source")]
    fn a_view_past_the_end_is_refused_like_the_real_shim() {
        let mut rt = FakeBridge::new();
        let arena = rt.alloc_gpu_tensor_on("arena", &[4096], Dtype::Uint8, 0);
        let _ = rt.create_view_at(&arena, 4096 - 1024, &[2048], Dtype::Uint8);
    }

    #[test]
    #[should_panic(expected = "outside the 4096-byte source")]
    fn an_offset_past_the_end_is_refused() {
        let mut rt = FakeBridge::new();
        let arena = rt.alloc_gpu_tensor_on("arena", &[4096], Dtype::Uint8, 0);
        let _ = rt.create_view_at(&arena, 5000, &[1], Dtype::Uint8);
    }
}

#[cfg(test)]
mod range_copy_tests {
    use super::*;
    use crate::traits::RuntimeBridge;

    /// A copy into a view lands at the view's offset in its root allocation,
    /// and every view over that root reads the same bytes.
    #[test]
    fn a_range_copy_into_a_view_lands_in_its_root() {
        let mut rt = FakeBridge::new();
        let arena = rt.alloc_gpu_tensor_on("arena", &[64], Dtype::Uint8, 0);
        let view = rt.create_view_at(&arena, 16, &[4], Dtype::Uint32);
        let data = [1_u8, 2, 3, 4];
        // SAFETY: `data` holds the four bytes copied.
        unsafe { rt.copy_to_tensor_range(&view, 4, data.as_ptr(), 4) };
        let calls = rt.range_copy_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].root_offset, 20);
        assert_eq!(rt.view_root(&view).map(|(_, off)| off), Some(16));
        assert_eq!(&rt.device_bytes(&arena)[20..24], &data);
        assert_eq!(&rt.device_bytes(&view)[4..8], &data);
        // A view of a view composes its offsets.
        let inner = rt.create_view_at(&view, 4, &[4], Dtype::Uint8);
        assert_eq!(rt.device_bytes(&inner), data);
    }

    #[test]
    #[should_panic(expected = "outside the 16-byte destination")]
    fn a_range_copy_past_the_destination_is_refused() {
        let mut rt = FakeBridge::new();
        let t = rt.alloc_gpu_tensor_on("t", &[4], Dtype::Uint32, 0);
        let data = [0_u8; 8];
        // SAFETY: `data` holds the eight bytes read.
        unsafe { rt.copy_to_tensor_range(&t, 12, data.as_ptr(), 8) };
    }

    #[test]
    #[should_panic(expected = "outside this fake's 2 devices")]
    fn a_declared_device_count_rejects_other_devices() {
        let mut rt = FakeBridge::new().with_devices(2);
        let _ = rt.alloc_gpu_tensor_on("t", &[4], Dtype::Uint32, 2);
    }

    /// Under deferred copies a pageable source is snapshotted at the call, so
    /// rewriting it before the queue runs changes nothing.
    #[test]
    fn a_deferred_pageable_copy_snapshots_its_source() {
        let mut rt = FakeBridge::new().with_deferred_copies();
        let t = rt.alloc_gpu_tensor_on("t", &[4], Dtype::Uint8, 1);
        let mut data = [7_u8; 4];
        // SAFETY: `data` holds the four bytes read.
        unsafe { rt.copy_to_tensor_range(&t, 0, data.as_ptr(), 4) };
        data.fill(9);
        assert_eq!(
            rt.device_bytes(&t),
            [0; 4],
            "nothing lands before the queue runs"
        );
        assert_eq!(rt.queued_ops(1), 1);
        rt.drain_device(1);
        assert_eq!(rt.device_bytes(&t), [7; 4]);
    }

    /// Mirrors MLRT's deferred host free: a copy through the pad handle keeps
    /// the pad's bytes until it runs, even after the token is dropped.
    #[test]
    fn a_tracked_pad_copy_outlives_the_dropped_token() {
        let mut rt = FakeBridge::new().with_host_pads().with_deferred_copies();
        let t = rt.alloc_gpu_tensor_on("t", &[4], Dtype::Uint8, 1);
        let pad = rt.alloc_host_pad(8, 0).expect("pads enabled");
        // SAFETY: the pad holds eight bytes.
        unsafe { std::ptr::copy_nonoverlapping([5_u8; 8].as_ptr(), pad.host_ptr(), 8) };
        assert!(rt.copy_host_pad_to_tensor_range(&t, 0, &pad, 4, 4));
        drop(pad);
        rt.drain_all();
        assert_eq!(rt.device_bytes(&t), [5; 4]);
        assert_eq!(rt.host_pad_devices(), vec![0]);
    }

    /// A copy that took only the pad's raw pointer records no use: dropping
    /// the token releases the pages under it, and it reads the poison.
    #[test]
    fn a_raw_pointer_copy_from_a_dropped_pad_reads_poison() {
        let mut rt = FakeBridge::new().with_host_pads().with_deferred_copies();
        let t = rt.alloc_gpu_tensor_on("t", &[4], Dtype::Uint8, 0);
        let pad = rt.alloc_host_pad(4, 0).expect("pads enabled");
        // SAFETY: the pad holds four bytes.
        unsafe {
            std::ptr::copy_nonoverlapping([5_u8; 4].as_ptr(), pad.host_ptr(), 4);
            rt.copy_to_tensor_range(&t, 0, pad.host_ptr(), 4);
        }
        drop(pad);
        rt.drain_all();
        assert_eq!(rt.device_bytes(&t), [FAKE_PAD_POISON; 4]);
    }

    /// A queued read sees only the copies queued on its device before it: a
    /// late submission reads whatever a later step already copied.
    #[test]
    fn a_queued_read_sees_only_what_was_queued_before_it() {
        let mut rt = FakeBridge::new().with_deferred_copies();
        let t = rt.alloc_gpu_tensor_on("t", &[2], Dtype::Uint8, 0);
        // SAFETY: each source holds the two bytes read.
        unsafe { rt.copy_to_tensor_range(&t, 0, [1_u8, 1].as_ptr(), 2) };
        let early = rt.queue_read(&t);
        unsafe { rt.copy_to_tensor_range(&t, 0, [2_u8, 2].as_ptr(), 2) };
        let late = rt.queue_read(&t);
        assert_eq!(rt.read_result(early), None);
        rt.drain_device(0);
        assert_eq!(rt.read_result(early), Some(vec![1, 1]));
        assert_eq!(rt.read_result(late), Some(vec![2, 2]));
    }
}
