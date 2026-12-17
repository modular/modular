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
//! Stages graph inputs into aligned device arenas and wires views into maps.
//! Staging uses the captured fixed shapes.

use std::{borrow::Cow, collections::HashMap, fmt::Debug, hash::Hash};

use engine_core::{
    Dtype, HostPadToken, RuntimeBridge, TensorHandle, TensorMapHandle, TensorRangeCopy,
};
use smallvec::SmallVec;
use zerocopy::{Immutable, IntoBytes};

/// Byte boundary of every arena region, on host and device: what a fresh
/// allocation gets, so vectorized loads see no difference.
pub(crate) const ALIGNMENT: usize = 256;

/// Inputs wider than this get an arena of their own. Shared arenas allocate
/// host staging whole, while captured sends copy only the staged runs.
pub(crate) const FUSE_MAX_BYTES: usize = 64 * 1024;

/// How the stager's device buffers are shared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StagingLayout {
    /// Inputs of at most [`FUSE_MAX_BYTES`] share an arena.
    #[default]
    Fused,
    /// Every input gets an arena of its own, so every view is made at offset
    /// 0. For devices whose views at a nonzero offset of a buffer that holds
    /// data do not alias the base.
    PerInput,
}

impl From<bool> for StagingLayout {
    fn from(per_input: bool) -> Self {
        if per_input {
            Self::PerInput
        } else {
            Self::Fused
        }
    }
}

// 64 KiB costs less PCIe time than the fixed overhead of another copy call.
const MERGE_GAP_BYTES: usize = 64 * 1024;

/// A view over a persistent buffer, recreated only when its shape changes.
/// Keyed on the full shape: `[16, 5]` and `[10, 8]` hold as many elements but
/// a reused view would read the table at the wrong row stride.
pub struct CachedGPUView {
    pub view: TensorHandle,
    /// Empty until the first view is created.
    pub cached_shape: SmallVec<[i64; 4]>,
}

impl CachedGPUView {
    #[must_use]
    pub fn new() -> Self {
        Self {
            view: TensorHandle::default(),
            cached_shape: SmallVec::new(),
        }
    }

    #[must_use]
    pub fn needs_recreate(&self, new_shape: &[i64]) -> bool {
        self.cached_shape.as_slice() != new_shape
    }

    /// The view, or `None` before the first is created.
    #[must_use]
    pub fn tensor(&self) -> Option<&TensorHandle> {
        (!self.cached_shape.is_empty()).then_some(&self.view)
    }
}

impl Default for CachedGPUView {
    fn default() -> Self {
        Self::new()
    }
}

mod sealed {
    pub trait Sealed {}
}

/// A plain number a staged input can be written as, and the dtype it stages
/// as by default.
pub trait Scalar: Copy + sealed::Sealed + IntoBytes + Immutable {
    const DTYPE: Dtype;
}

macro_rules! scalar {
    ($($t:ty => $dtype:ident),*) => {$(
        impl sealed::Sealed for $t {}
        impl Scalar for $t {
            const DTYPE: Dtype = Dtype::$dtype;
        }
    )*};
}
scalar!(u8 => Uint8, u16 => Bfloat16, i32 => Int32, u32 => Uint32, i64 => Int64, u64 => Uint64, f32 => Float32);

/// `v`'s storage as bytes.
pub fn as_bytes<T: Scalar>(v: &[T]) -> &[u8] {
    v.as_bytes()
}

/// One graph input a map can stage.
#[derive(Clone, Debug)]
pub struct InputDescriptor<Id> {
    pub id: Id,
    pub dtype: Dtype,
    /// The shape at the map's limits; staging more elements panics.
    pub max_shape: SmallVec<[i64; 4]>,
    /// Local device ordinals; host staging is allocated on the first.
    pub destinations: SmallVec<[usize; 2]>,
    /// Allocation name when the input has an arena of its own, suffixed
    /// `_d{device}` when it has more than one destination.
    pub name: String,
    packed: bool,
}

impl<Id> InputDescriptor<Id> {
    pub fn new(
        id: Id,
        dtype: Dtype,
        max_shape: &[i64],
        destinations: &[usize],
        name: &str,
    ) -> Self {
        Self {
            id,
            dtype,
            max_shape: SmallVec::from_slice(max_shape),
            destinations: SmallVec::from_slice(destinations),
            name: name.to_owned(),
            packed: false,
        }
    }

    /// Packs this input with other opted-in inputs on the same destinations,
    /// regardless of size. Optional inputs should remain separate so skipping
    /// them cannot split an always-staged run.
    #[must_use]
    pub fn packed(mut self) -> Self {
        self.packed = true;
        self
    }

    fn nbytes(&self) -> usize {
        elements(&self.max_shape) * self.dtype.size_bytes()
    }
}

/// One input of a step, with its bytes: 1-D at its data's length and
/// dtype unless [`Self::shaped`] or [`Self::typed`]. Its shape is also its
/// largest when it lays a stager out.
pub struct Input<'a, Id> {
    pub id: Id,
    pub dtype: Dtype,
    pub shape: SmallVec<[i64; 4]>,
    pub devices: SmallVec<[usize; 2]>,
    pub bytes: Cow<'a, [u8]>,
}

impl<'a, Id> Input<'a, Id> {
    pub fn new<T: Scalar>(id: Id, devices: &[usize], data: &'a [T]) -> Self {
        Self::with(id, devices, data, Cow::Borrowed(as_bytes(data)))
    }

    /// An input that owns a copy of `data`.
    pub fn copied<T: Scalar>(id: Id, devices: &[usize], data: &[T]) -> Self {
        Self::with(id, devices, data, Cow::Owned(as_bytes(data).to_vec()))
    }

    fn with<T: Scalar>(id: Id, devices: &[usize], data: &[T], bytes: Cow<'a, [u8]>) -> Self {
        let len = i64::try_from(data.len()).expect("input length fits i64");
        Self {
            id,
            dtype: T::DTYPE,
            shape: SmallVec::from_slice(&[len]),
            devices: SmallVec::from_slice(devices),
            bytes,
        }
    }

    /// Reshapes to `shape`; staging checks it covers the bytes.
    #[must_use]
    pub fn shaped(mut self, shape: &[i64]) -> Self {
        self.shape = SmallVec::from_slice(shape);
        self
    }

    /// Stages the bytes as a 1-D `dtype` input.
    #[must_use]
    pub fn typed(mut self, dtype: Dtype) -> Self {
        let len = self.bytes.len() / dtype.size_bytes();
        self.shape = SmallVec::from_slice(&[i64::try_from(len).expect("input length fits i64")]);
        self.dtype = dtype;
        self
    }
}

/// Sends `inputs` through `stager`, laid out from them on first use, and
/// wires each on each device at `slot(id, device)`.
pub(crate) fn send_inputs<Id: Copy + Eq + Hash + Debug>(
    stager: &mut Option<GraphInputStager<Id>>,
    rt: &mut dyn RuntimeBridge,
    label: &'static str,
    backing: DeviceBacking,
    map: &mut TensorMapHandle,
    inputs: &[Input<'_, Id>],
    slot: impl Fn(Id, usize) -> usize,
) -> Sent {
    let stager =
        stager.get_or_insert_with(|| GraphInputStager::for_inputs(rt, label, inputs, backing));
    let sent = stager.send(rt, inputs);
    stager.wire(rt, map, inputs, slot);
    sent
}

/// Sends `inputs` through a single-use `Fresh` stager and returns the step's
/// keepalives: each input's view on its first device, in order, then the
/// arenas.
pub(crate) fn stage_fresh<Id: Copy + Eq + Hash + Debug>(
    rt: &mut dyn RuntimeBridge,
    label: &'static str,
    inputs: &[Input<'_, Id>],
) -> Vec<TensorHandle> {
    let mut stager = GraphInputStager::for_inputs(rt, label, inputs, DeviceBacking::Fresh);
    let _sent = stager.send(rt, inputs);
    for i in inputs {
        let _ = stager.view(rt, i.id, i.devices[0]);
    }
    stager.into_keepalives()
}

/// [`stage_fresh`], wiring each input at its id, a slot of `map`.
pub(crate) fn stage_fresh_into(
    rt: &mut dyn RuntimeBridge,
    label: &'static str,
    map: &mut TensorMapHandle,
    inputs: &[Input<'_, usize>],
) -> Vec<TensorHandle> {
    let staged = stage_fresh(rt, label, inputs);
    for (input, view) in inputs.iter().zip(&staged) {
        rt.wire_slot(map, input.id, view);
    }
    staged
}

/// How a stager's device buffers live. See the module docs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceBacking {
    /// Allocated at construction and reused by every staging.
    Stable,
    /// Allocated by the stager's one staging.
    Fresh,
}

#[derive(Debug)]
struct Arena {
    destinations: SmallVec<[usize; 2]>,
    size: usize,
    /// Slot indices, smallest first.
    members: SmallVec<[usize; 4]>,
    /// One input wider than [`FUSE_MAX_BYTES`], or every input under
    /// [`StagingLayout::PerInput`].
    own: bool,
}

#[derive(Clone, Copy)]
struct StagingCopy {
    target: usize,
    arena: usize,
    destination: usize,
    start: usize,
    end: usize,
}

struct Slot<Id> {
    descriptor: InputDescriptor<Id>,
    arena: usize,
    offset: usize,
    /// Where the next member's region starts.
    region_end: usize,
    /// Index in the arena's layout order, including unstaged members.
    member_index: usize,
    /// One per destination.
    views: SmallVec<[CachedGPUView; 2]>,
    wired: SmallVec<[bool; 2]>,
    staged_shape: Option<SmallVec<[i64; 4]>>,
}

/// One arena's host staging for a step.
enum HostArena {
    Pinned(HostPadToken),
    /// Words, so every region is aligned for any [`Scalar`]; then the length.
    Pageable(Vec<u64>, usize),
}

impl HostArena {
    fn bytes_mut(&mut self) -> &mut [u8] {
        match self {
            // SAFETY: a pad holds `pad.len()` live bytes, and `&mut self` is
            // exclusive.
            Self::Pinned(pad) => unsafe {
                std::slice::from_raw_parts_mut(pad.host_ptr(), pad.len())
            },
            Self::Pageable(words, len) => &mut words.as_mut_bytes()[..*len],
        }
    }

    fn bytes(&self) -> &[u8] {
        match self {
            // SAFETY: a pad holds `pad.len()` live bytes for the borrow.
            Self::Pinned(pad) => unsafe { std::slice::from_raw_parts(pad.host_ptr(), pad.len()) },
            Self::Pageable(words, len) => &as_bytes(words)[..*len],
        }
    }
}

/// Proof that a staging was sent. A device feed that overwrites staged inputs
/// in place takes `&Sent`, so it cannot be enqueued before their copies.
#[must_use = "a device feed ordered after the send takes this token"]
#[derive(Debug)]
pub struct Sent(());

#[cfg(test)]
impl Sent {
    /// For a test inspecting a map whose staging was sent earlier.
    pub(crate) fn assume() -> Self {
        Self(())
    }
}

/// Device buffers and staging layout for one input map.
pub struct GraphInputStager<Id> {
    label: &'static str,
    slots: Vec<Slot<Id>>,
    index: HashMap<Id, usize>,
    arenas: Vec<Arena>,
    backing: DeviceBacking,
    /// `[arena][destination]`; empty until a `Fresh` stager stages.
    device: Vec<SmallVec<[TensorHandle; 2]>>,
    staging_copies: Vec<StagingCopy>,
    /// Learned from the first pad request: `Some(false)` for a bridge that
    /// hands out no pads. A bridge that handed one out and then cannot is out
    /// of pinned memory; that arena stages pageable, and the next step asks
    /// again.
    pinned: Option<bool>,
    staged: bool,
    peer_fanout: bool,
}

impl<Id: Copy + Eq + Hash + Debug> GraphInputStager<Id> {
    /// Lays `inputs` out into arenas and, when `Stable`, allocates them.
    pub fn new(
        rt: &mut dyn RuntimeBridge,
        label: &'static str,
        inputs: Vec<InputDescriptor<Id>>,
        backing: DeviceBacking,
    ) -> Self {
        Self::build(rt, label, inputs, backing, StagingLayout::Fused)
    }

    /// [`Self::new`] with an explicit [`StagingLayout`].
    pub fn with_layout(
        rt: &mut dyn RuntimeBridge,
        label: &'static str,
        inputs: Vec<InputDescriptor<Id>>,
        backing: DeviceBacking,
        layout: StagingLayout,
    ) -> Self {
        Self::build(rt, label, inputs, backing, layout)
    }

    /// Sends each arena to its first destination, then copies to its peers.
    /// The driver orders peer reads after the source upload and peer writes
    /// before forwards on each destination's execution stream.
    #[must_use]
    pub fn with_peer_fanout(mut self) -> Self {
        self.peer_fanout = true;
        self
    }

    fn build(
        rt: &mut dyn RuntimeBridge,
        label: &'static str,
        inputs: Vec<InputDescriptor<Id>>,
        backing: DeviceBacking,
        layout: StagingLayout,
    ) -> Self {
        let mut index = HashMap::with_capacity(inputs.len());
        let mut slots: Vec<Slot<Id>> = Vec::with_capacity(inputs.len());
        for descriptor in inputs {
            let id = descriptor.id;
            let dests = &descriptor.destinations;
            assert!(
                !dests.is_empty(),
                "graph input {id:?} needs at least one destination device"
            );
            for (i, d) in dests.iter().enumerate() {
                assert!(
                    !dests[..i].contains(d),
                    "graph input {id:?} lists device {d} twice"
                );
            }
            assert!(
                index.insert(id, slots.len()).is_none(),
                "graph input {id:?} is described twice"
            );
            slots.push(Slot {
                views: dests.iter().map(|_| CachedGPUView::new()).collect(),
                wired: dests.iter().map(|_| false).collect(),
                descriptor,
                arena: 0,
                offset: 0,
                region_end: 0,
                member_index: 0,
                staged_shape: None,
            });
        }
        let arenas = lay_out(&mut slots, layout);
        let mut stager = Self {
            label,
            slots,
            index,
            arenas,
            backing,
            device: Vec::new(),
            staging_copies: Vec::new(),
            pinned: None,
            staged: false,
            peer_fanout: false,
        };
        if backing == DeviceBacking::Stable {
            stager.allocate(rt);
        }
        stager
    }

    /// A stager laid out for `inputs`, each at its shape.
    pub(crate) fn for_inputs(
        rt: &mut dyn RuntimeBridge,
        label: &'static str,
        inputs: &[Input<'_, Id>],
        backing: DeviceBacking,
    ) -> Self {
        let descriptors = inputs
            .iter()
            .map(|i| InputDescriptor::new(i.id, i.dtype, &i.shape, &i.devices, label))
            .collect();
        Self::new(rt, label, descriptors, backing)
    }

    /// Stages and sends `inputs`, each at the shape it was laid out with,
    /// which a capture binds.
    pub(crate) fn send(&mut self, rt: &mut dyn RuntimeBridge, inputs: &[Input<'_, Id>]) -> Sent {
        self.stage(rt, inputs).send()
    }

    /// The host half of [`Self::send`], which writes `inputs` into this
    /// step's staging and issues no copy, for a caller that times the two
    /// apart.
    pub(crate) fn stage<'a>(
        &'a mut self,
        rt: &'a mut dyn RuntimeBridge,
        inputs: &[Input<'_, Id>],
    ) -> Staging<'a, Id> {
        for i in inputs {
            let declared = &self.slots[self.slot_index(i.id)].descriptor.max_shape;
            assert_eq!(
                declared, &i.shape,
                "{} input {:?} changed shape under a reused map",
                self.label, i.id
            );
        }
        let mut st = self.begin(rt);
        for i in inputs {
            st.put_bytes(i.id, &i.shape, &i.bytes);
        }
        st
    }

    /// Wires each of `inputs` on each of its devices at `slot(id, device)`.
    pub(crate) fn wire(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        map: &mut TensorMapHandle,
        inputs: &[Input<'_, Id>],
        slot: impl Fn(Id, usize) -> usize,
    ) {
        for i in inputs {
            for &device in &i.devices {
                let s = self.slot_index(i.id);
                let pos = self.position(s, device);
                let view = self.view(rt, i.id, device);
                rt.wire_slot(map, slot(i.id, device), view);
                self.slots[s].wired[pos] = true;
            }
        }
    }

    /// Allocates every arena on every destination. A `Stable` arena is zeroed
    /// by a memset on the stream, because a plain allocation uploads host
    /// zeros, which from pageable memory waits for the step in flight. A
    /// `Fresh` arena is left uninitialized, since its one staging writes or
    /// zeroes every byte ([`Staging::send`]).
    fn allocate(&mut self, rt: &mut dyn RuntimeBridge) {
        let fresh = self.backing == DeviceBacking::Fresh;
        let mut alloc = |name: &str, shape: &[i64], dtype: Dtype, d: usize| {
            if fresh {
                rt.alloc_gpu_tensor_uninitialized_on(name, shape, dtype, d)
            } else {
                rt.alloc_gpu_tensor_zeroed_on(name, shape, dtype, d)
            }
        };
        self.device = self
            .arenas
            .iter()
            .enumerate()
            .map(|(k, arena)| {
                let suffix = |d: usize| {
                    if arena.destinations.len() == 1 {
                        String::new()
                    } else {
                        format!("_d{d}")
                    }
                };
                arena
                    .destinations
                    .iter()
                    .map(|&d| {
                        if arena.own {
                            let desc = &self.slots[arena.members[0]].descriptor;
                            let name = format!("{}{}", desc.name, suffix(d));
                            alloc(&name, &desc.max_shape, desc.dtype, d)
                        } else {
                            let name = format!("{}_arena{k}{}", self.label, suffix(d));
                            let bytes = i64::try_from(arena.size).expect("arena fits i64");
                            alloc(&name, &[bytes], Dtype::Uint8, d)
                        }
                    })
                    .collect()
            })
            .collect();
    }

    fn host_staging(&mut self, rt: &mut dyn RuntimeBridge, len: usize, device: usize) -> HostArena {
        let pad = match self.pinned {
            Some(false) => None,
            _ if len == 0 => None,
            pinned => {
                let pad = rt.alloc_host_pad(len, device);
                match (pinned, pad.is_some()) {
                    (None, got) => self.pinned = Some(got),
                    (Some(true), false) => {
                        static WARNED: std::sync::Once = std::sync::Once::new();
                        WARNED.call_once(|| {
                            tracing::warn!(
                                label = self.label,
                                len,
                                device,
                                "out of pinned host memory: staging pageable; large copies now \
                                 wait for the stream"
                            );
                        });
                    }
                    _ => {}
                }
                pad
            }
        };
        match pad {
            Some(pad) => HostArena::Pinned(pad),
            None => HostArena::Pageable(vec![0; len.div_ceil(8)], len),
        }
    }

    /// Opens one step's staging. Dropping it unsent issues no copy.
    ///
    /// # Panics
    /// A second staging of a `Fresh` stager.
    pub fn begin<'a>(&'a mut self, rt: &'a mut dyn RuntimeBridge) -> Staging<'a, Id> {
        if self.backing == DeviceBacking::Fresh {
            assert!(!self.staged, "a Fresh stager ({}) stages once", self.label);
            self.allocate(rt);
        }
        self.staged = true;
        let (arenas, slots) = (self.arenas.len(), self.slots.len());
        Staging {
            stager: self,
            rt,
            hosts: (0..arenas).map(|_| None).collect(),
            ranges: (0..arenas).map(|_| SmallVec::new()).collect(),
            written: vec![false; slots],
        }
    }

    fn slot_index(&self, id: Id) -> usize {
        *self
            .index
            .get(&id)
            .unwrap_or_else(|| panic!("graph input {id:?} was never described to {}", self.label))
    }

    fn position(&self, slot: usize, device: usize) -> usize {
        let d = &self.slots[slot].descriptor;
        d.destinations
            .iter()
            .position(|&x| x == device)
            .unwrap_or_else(|| panic!("graph input {:?} is not copied to device {device}", d.id))
    }

    /// `id` on `device`, narrowed to the shape it was last staged at.
    pub fn view(&mut self, rt: &mut dyn RuntimeBridge, id: Id, device: usize) -> &TensorHandle {
        let s = self.slot_index(id);
        let pos = self.position(s, device);
        let arena = self.slots[s].arena;
        let own = self.arenas[arena].own;
        let offset = self.slots[s].offset;
        let dtype = self.slots[s].descriptor.dtype;
        let base = &self.device[arena][pos];
        let Slot {
            staged_shape,
            views,
            wired,
            ..
        } = &mut self.slots[s];
        let shape = staged_shape
            .as_ref()
            .unwrap_or_else(|| panic!("graph input {id:?} is wired before it was ever staged"));
        let cache = &mut views[pos];
        if cache.needs_recreate(shape) {
            cache.view = if own {
                rt.create_view(base, shape, dtype)
            } else {
                rt.create_view_at(base, offset, shape, dtype)
            };
            cache.cached_shape.clone_from(shape);
            wired[pos] = false;
        }
        &cache.view
    }

    /// `id` on `device` at its full shape, for an input wired once.
    pub(crate) fn view_full(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        id: Id,
        device: usize,
    ) -> &TensorHandle {
        let s = self.slot_index(id);
        let slot = &mut self.slots[s];
        slot.staged_shape = Some(slot.descriptor.max_shape.clone());
        self.view(rt, id, device)
    }

    /// The view last made for `id` on `device`, if any.
    #[must_use]
    pub fn staged_view(&self, id: Id, device: usize) -> Option<&TensorHandle> {
        let slot = &self.slots[*self.index.get(&id)?];
        let pos = slot
            .descriptor
            .destinations
            .iter()
            .position(|&x| x == device)?;
        slot.views[pos].tensor()
    }

    /// Whether `id` was described.
    #[must_use]
    pub fn has(&self, id: Id) -> bool {
        self.index.contains_key(&id)
    }

    /// Every view made and every device buffer, views first in declaration
    /// order, for a `Fresh` map whose step holds them until it retires.
    #[must_use]
    pub(crate) fn into_keepalives(self) -> Vec<TensorHandle> {
        let views = self
            .slots
            .into_iter()
            .flat_map(|s| s.views)
            .filter(|v| !v.cached_shape.is_empty())
            .map(|v| v.view);
        views.chain(self.device.into_iter().flatten()).collect()
    }

    /// The device buffer `id` lives in on `device`, and its byte offset.
    #[cfg(test)]
    pub(crate) fn backing(&self, id: Id, device: usize) -> (&TensorHandle, usize) {
        let s = self.slot_index(id);
        (
            &self.device[self.slots[s].arena][self.position(s, device)],
            self.slots[s].offset,
        )
    }

    #[cfg(test)]
    pub(crate) fn descriptor(&self, id: Id) -> (Dtype, Vec<i64>) {
        let d = &self.slots[self.slot_index(id)].descriptor;
        (d.dtype, d.max_shape.to_vec())
    }

    #[cfg(test)]
    pub(crate) fn destinations(&self, id: Id) -> Vec<usize> {
        self.slots[self.slot_index(id)]
            .descriptor
            .destinations
            .to_vec()
    }

    #[cfg(test)]
    fn layout(&self) -> Vec<(SmallVec<[usize; 2]>, usize, Vec<Id>)> {
        self.arenas
            .iter()
            .map(|a| {
                let ids = a
                    .members
                    .iter()
                    .map(|&i| self.slots[i].descriptor.id)
                    .collect();
                (a.destinations.clone(), a.size, ids)
            })
            .collect()
    }
}

/// One step's staging, from [`GraphInputStager::begin`].
pub struct Staging<'a, Id> {
    stager: &'a mut GraphInputStager<Id>,
    rt: &'a mut dyn RuntimeBridge,
    hosts: Vec<Option<HostArena>>,
    /// `(start, end, member_index)` of each member staged, per arena.
    ranges: Vec<StagedRanges>,
    written: Vec<bool>,
}

impl<Id: Copy + Eq + Hash + Debug> Staging<'_, Id> {
    /// Writes `data` as `id` at `shape`.
    pub(crate) fn put<T: Scalar>(&mut self, id: Id, shape: &[i64], data: &[T]) {
        self.put_bytes(id, shape, as_bytes(data));
    }

    /// Writes `data` as `id` at the shape it was described with.
    pub(crate) fn put_full<T: Scalar>(&mut self, id: Id, data: &[T]) {
        let shape = self.stager.slots[self.stager.slot_index(id)]
            .descriptor
            .max_shape
            .clone();
        self.put(id, &shape, data);
    }

    /// Writes `bytes` as `id` at `shape`. Staging an input twice in one step
    /// must repeat the same shape and bytes: one send carries one value.
    ///
    /// # Panics
    /// An undescribed `id`; more elements than its `max_shape`; `bytes` not
    /// `shape`'s size; or a second write that disagrees.
    pub fn put_bytes(&mut self, id: Id, shape: &[i64], bytes: &[u8]) {
        let s = self.stager.slot_index(id);
        let slot = &self.stager.slots[s];
        let (n, capacity) = (elements(shape), elements(&slot.descriptor.max_shape));
        assert_eq!(
            bytes.len(),
            n * slot.descriptor.dtype.size_bytes(),
            "graph input {id:?} at {shape:?}"
        );
        assert!(
            n <= capacity,
            "graph input {id:?} needs {n} elements (shape={shape:?}), more than its \
             max_shape={:?} allows ({capacity})",
            slot.descriptor.max_shape,
        );
        if self.written[s] {
            let staged = self.stager.slots[s]
                .staged_shape
                .as_deref()
                .expect("staged this step");
            assert_eq!(
                staged, shape,
                "graph input {id:?} was staged as {staged:?} and then as {shape:?} in one step"
            );
            let (start, a) = (self.stager.slots[s].offset, self.stager.slots[s].arena);
            let host = self.hosts[a].as_ref().expect("captured arena was staged");
            assert!(
                host.bytes()[start..start + bytes.len()] == *bytes,
                "graph input {id:?} was staged twice in one step with different values",
            );
            return;
        }
        self.written[s] = true;
        self.reserve(s, shape).copy_from_slice(bytes);
    }

    /// Claims slot `s`'s host region for `shape`.
    fn reserve(&mut self, s: usize, shape: &[i64]) -> &mut [u8] {
        let stager = &mut *self.stager;
        let slot = &mut stager.slots[s];
        let start = slot.offset;
        let end = start + elements(shape) * slot.descriptor.dtype.size_bytes();
        slot.staged_shape = Some(SmallVec::from_slice(shape));
        let (a, member_index, region_end) = (slot.arena, slot.member_index, slot.region_end);
        let arena = &stager.arenas[a];
        let (device, own) = (arena.destinations[0], arena.own);
        if self.hosts[a].is_none() {
            // A shared arena's staging covers it whole, since its members are
            // not known yet; an own arena's is trimmed to this step's bytes.
            let len = if own { end } else { arena.size };
            self.hosts[a] = Some(stager.host_staging(self.rt, len, device));
        }
        let host = self.hosts[a].as_mut().expect("allocated above").bytes_mut();
        // A fresh arena is uninitialized, so the copy also carries the
        // member's aligned tail as zeros.
        let copied_end = if stager.backing == DeviceBacking::Fresh && !own {
            let tail_end = region_end.min(end.next_multiple_of(ALIGNMENT));
            host[end..tail_end].fill(0);
            tail_end
        } else {
            end
        };
        self.ranges[a].push((start, copied_end, member_index));
        &mut host[start..end]
    }

    /// Issues every copy and releases the host staging. Per arena, staged
    /// ranges of consecutive arena members merge across gaps of at most
    /// 64 KiB. Unstaged members split runs. Host copies are
    /// device-major; with peer fan-out, all leaders
    /// upload first, then each follower receives one batch of peer copies.
    pub fn send(self) -> Sent {
        let Staging {
            stager,
            rt,
            hosts,
            mut ranges,
            ..
        } = self;
        if stager.backing == DeviceBacking::Fresh {
            for (a, arena) in stager.arenas.iter().enumerate() {
                let len = if arena.own {
                    stager.slots[arena.members[0]].descriptor.nbytes()
                } else {
                    arena.size
                };
                for (start, end) in unwritten(len, &ranges[a]) {
                    for tensor in &stager.device[a] {
                        rt.zero_tensor_range(tensor, start, end - start);
                    }
                }
            }
        }
        submit_ranges(
            stager.label,
            rt,
            &stager.arenas,
            &stager.device,
            &mut ranges,
            &hosts,
            &mut stager.staging_copies,
            stager.peer_fanout,
        );
        Sent(())
    }
}

type StagedRanges = SmallVec<[(usize, usize, usize); 4]>;

/// The byte ranges of `[0, len)` that no staged range covers.
fn unwritten(len: usize, staged: &[(usize, usize, usize)]) -> SmallVec<[(usize, usize); 2]> {
    let mut covered: SmallVec<[(usize, usize); 8]> =
        staged.iter().map(|&(s, e, _)| (s, e)).collect();
    covered.sort_unstable();
    let mut gaps = SmallVec::new();
    let mut at = 0;
    for (start, end) in covered {
        if start > at {
            gaps.push((at, start));
        }
        at = at.max(end);
    }
    if len > at {
        gaps.push((at, len));
    }
    gaps
}

#[allow(clippy::too_many_arguments)]
fn submit_ranges(
    label: &'static str,
    rt: &mut dyn RuntimeBridge,
    arenas: &[Arena],
    device: &[SmallVec<[TensorHandle; 2]>],
    ranges: &mut [StagedRanges],
    hosts: &[Option<HostArena>],
    copies: &mut Vec<StagingCopy>,
    peer_fanout: bool,
) {
    copies.clear();
    for (a, staged) in ranges.iter_mut().enumerate() {
        staged.sort_unstable();
        let mut runs = StagedRanges::new();
        for &(start, end, member_index) in staged.iter().filter(|r| r.1 > r.0) {
            match runs.last_mut() {
                Some(run)
                    if run.2 + 1 == member_index
                        && start.saturating_sub(run.1) <= MERGE_GAP_BYTES =>
                {
                    (run.1, run.2) = (end, member_index);
                }
                _ => runs.push((start, end, member_index)),
            }
        }
        for &(start, end, _) in &runs {
            for (pos, &target) in arenas[a].destinations.iter().enumerate() {
                copies.push(StagingCopy {
                    target,
                    arena: a,
                    destination: pos,
                    start,
                    end,
                });
            }
        }
    }
    copies.sort_unstable_by_key(|copy| (copy.target, copy.arena));
    for copy in copies.iter() {
        let StagingCopy {
            arena: a,
            destination: pos,
            start,
            end,
            ..
        } = *copy;
        if peer_fanout && pos > 0 {
            continue;
        }
        let host = hosts[a].as_ref().expect("a staged arena has host backing");
        let dst = &device[a][pos];
        match host {
            HostArena::Pinned(pad) => assert!(
                rt.copy_host_pad_to_tensor_range(dst, start, pad, start, end - start),
                "the bridge refused a {label} input copy",
            ),
            HostArena::Pageable(words, _) => {
                // SAFETY: the bridge snapshots pageable bytes before return.
                unsafe {
                    rt.copy_to_tensor_range(
                        dst,
                        start,
                        words.as_ptr().cast::<u8>().add(start),
                        end - start,
                    );
                }
            }
        }
    }
    if peer_fanout {
        // Upload every leader before the driver records source-stream events,
        // including leaders whose device IDs are higher than their followers'.
        let mut batch = Vec::new();
        for destination in copies.chunk_by(|a, b| a.target == b.target) {
            batch.clear();
            batch.extend(destination.iter().filter(|c| c.destination > 0).map(|c| {
                TensorRangeCopy {
                    dst: &device[c.arena][c.destination],
                    dst_offset: c.start,
                    src: &device[c.arena][0],
                    src_offset: c.start,
                    byte_len: c.end - c.start,
                }
            }));
            if !batch.is_empty() {
                rt.copy_tensor_ranges(&batch);
            }
        }
    }
}

/// Assigns each slot an arena and offset: per exact destination list, inputs
/// of at most [`FUSE_MAX_BYTES`] share one, smallest first (ties in
/// declaration order); a wider input gets its own. Opted-in packed inputs
/// use a separate arena per destination list, at any size.
/// [`StagingLayout::PerInput`] gives every input its own, even packed inputs.
/// Padding is unread: captured pinned staging retains whatever the pinned
/// pool held (pageable staging is zeroed).
fn lay_out<Id>(slots: &mut [Slot<Id>], layout: StagingLayout) -> Vec<Arena> {
    let mut order: Vec<usize> = (0..slots.len()).collect();
    order.sort_by_key(|&i| slots[i].descriptor.nbytes());
    let mut arenas: Vec<Arena> = Vec::new();
    let mut shared: HashMap<(SmallVec<[usize; 2]>, bool), usize> = HashMap::new();
    for i in order {
        let (nbytes, dests) = (
            slots[i].descriptor.nbytes(),
            &slots[i].descriptor.destinations,
        );
        let packed = slots[i].descriptor.packed;
        let own = layout == StagingLayout::PerInput || (!packed && nbytes > FUSE_MAX_BYTES);
        let mut new_arena = || {
            arenas.push(Arena {
                destinations: dests.clone(),
                size: 0,
                members: SmallVec::new(),
                own,
            });
            arenas.len() - 1
        };
        let a = if own {
            new_arena()
        } else {
            *shared
                .entry((dests.clone(), packed))
                .or_insert_with(new_arena)
        };
        let arena = &mut arenas[a];
        let offset = arena.size;
        arena.size += nbytes.next_multiple_of(ALIGNMENT);
        slots[i].member_index = arena.members.len();
        arena.members.push(i);
        (slots[i].arena, slots[i].offset, slots[i].region_end) = (a, offset, arena.size);
    }
    arenas
}

/// Elements in `shape`.
#[must_use]
pub fn elements(shape: &[i64]) -> usize {
    shape
        .iter()
        .map(|&d| usize::try_from(d).expect("graph input dims are non-negative"))
        .product()
}

#[cfg(test)]
#[path = "graph_input_stager_tests.rs"]
mod tests;
