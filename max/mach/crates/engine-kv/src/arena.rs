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
//! The arena: one `uint8` allocation per device holding every huge page, and
//! the leaf views over it (design 3.5):
//!
//! ```text
//!  0        H                         M*H
//!  | huge 0 | huge 1 | ... | huge M-1 |
//! ```
//!
//! Every leaf views the arena from byte 0, so `LittleId(i)` of leaf `l` is at
//! byte `i * stride_l` and huge page `h` holds ids `h * ratio_l .. (h + 1) *
//! ratio_l`. Each leaf pins one of the low huge pages for life; its first
//! little page is the leaf's null page ([`crate::pool::Plan::null_id`]). A
//! packed leaf's view has `page_stride = -1`; a padded leaf's pages sit `stride > data` bytes apart,
//! its view is the packed alias of `blocks` pages (`dim0 = len / stride`, which
//! the kernel's extent and block-validity check read) and `page_stride` is
//! the stride in elements. Views are created once, so captured graphs stay
//! valid.
//! Everything registered with a fabric (dKV, disagg) registers the whole
//! arena first ([`ArenaLayout`] gives the ranges), because the leaf ranges
//! overlap.

use std::sync::atomic::{AtomicU64, Ordering};

use engine_core::{
    Dtype, KvError, KvOp, LeafDeviceBinding, LeafGraph, LeafId, RuntimeBridge, TensorHandle,
    TensorRangeCopy,
};

use crate::{
    derive::{Derived, decl_kind, decl_role},
    pool::{Plan, spec::LeafBinding},
};

/// One leaf's range in the arena: where its view starts and how long it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeafRange {
    pub leaf: LeafId,
    /// Always 0: every leaf views the arena from its first byte.
    pub offset: u64,
    /// `M * ratio_l * stride_l = M * H`: the whole pool, pad
    /// included. Fabrics and tiers move `[len / stride, stride]` bytes.
    pub len: u64,
    /// Bytes between consecutive little pages (`d_l` when packed).
    pub stride: u64,
}

/// Byte layout of one device's arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaLayout {
    pub huge_bytes: u64,
    /// Huge pages `M`.
    pub huge_pages: u32,
    /// `M * H`.
    pub pool_bytes: u64,
    /// The single allocation: the pool.
    pub total_bytes: u64,
    pub leaves: Vec<LeafRange>,
}

impl ArenaLayout {
    /// The layout of `plan`.
    ///
    /// # Errors
    /// [`KvError::Geometry`] when the plan carries no byte layout.
    pub fn new(plan: &Plan) -> Result<Self, KvError> {
        if plan.leaves.is_empty() {
            return Ok(Self {
                huge_bytes: 0,
                huge_pages: 0,
                pool_bytes: 0,
                total_bytes: 0,
                leaves: Vec::new(),
            });
        }
        let layout = plan.layout.as_ref().ok_or_else(|| {
            KvError::Geometry("the plan has no byte layout (built from an agreed plan)".to_owned())
        })?;
        let pool_bytes = plan
            .pool_bytes()
            .ok_or_else(|| KvError::Geometry("the plan has no pool size".to_owned()))?;
        let leaves = plan
            .leaf_ids()
            .map(|id| {
                let stride = layout.leaves[id.index()].stride;
                LeafRange {
                    leaf: LeafId(id.0),
                    offset: 0,
                    len: plan.block_count(id) * stride,
                    stride,
                }
            })
            .collect();
        Ok(Self {
            huge_bytes: layout.huge_bytes,
            huge_pages: plan.huge_pages,
            pool_bytes,
            total_bytes: pool_bytes,
            leaves,
        })
    }

    /// Whether any device bytes are needed at all (a KV-less model has none).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.total_bytes == 0
    }
}

/// Every leaf's device binding, in leaf-id order.
#[must_use]
pub fn bindings(plan: &Plan, derived: &Derived, layout: &ArenaLayout) -> Vec<LeafDeviceBinding> {
    derived
        .leaves
        .iter()
        .zip(plan.leaves.iter())
        .zip(&layout.leaves)
        .map(|((dev, pl), range)| {
            let blocks = plan.block_count(pl.id);
            let elem = dtype_size(dev.dtype);
            // An unbound leaf's page is the stride the planner cut from the
            // huge page, which `derive` could only cap: the view is each
            // page's raw bytes, so it never runs past the arena the cap
            // might. Every other leaf views the pages it was declared with.
            let (shape, page_bytes) = match pl.class.binding() {
                LeafBinding::Unbound => (
                    vec![
                        i64::try_from(blocks).expect("view rows fit i64"),
                        i64::try_from(range.stride).expect("page bytes fit i64"),
                    ],
                    range.stride,
                ),
                _ => (dev.view_shape(blocks), dev.page_bytes),
            };
            LeafDeviceBinding {
                leaf: LeafId(pl.id.0),
                name: pl.name.to_owned(),
                kind: decl_kind(pl.class.kind()),
                role: decl_role(pl.role),
                graph: match pl.class.binding() {
                    LeafBinding::Paged { group_index, .. } => LeafGraph::Paged { group_index },
                    LeafBinding::RecurrentRows { layers, .. } => LeafGraph::Rows { layers },
                    // No graph input names an unbound leaf, so the binding
                    // carries no table for it: the pool never publishes one.
                    LeafBinding::Unbound => LeafGraph::Unbound,
                },
                dtype: dev.dtype,
                shape,
                page_stride: if range.stride == page_bytes {
                    -1
                } else {
                    i64::try_from(range.stride / elem).expect("page stride fits i64")
                },
                null_id: plan.null_id(pl.id).0,
                blocks,
                page_bytes,
                arena_offset: range.offset,
            }
        })
        .collect()
}

struct DeviceArena {
    tensor: TensorHandle,
    views: Vec<TensorHandle>,
}

/// The allocated arenas, one per device in registration order.
pub struct Arena {
    devices: Vec<DeviceArena>,
    /// For a reserved arena ([`Arena::allocate_growable`]), the bytes from
    /// its start that pages back on every device; `None` when the whole arena
    /// is one allocation.
    committed: Option<AtomicU64>,
}

// SAFETY: tensor handles are immutable after `allocate` (readers only take
// `&TensorHandle`), exactly the argument the old manager's `unsafe impl Sync`
// makes; `TensorHandle` is already `Send`.
unsafe impl Sync for Arena {}

fn dtype_size(d: Dtype) -> u64 {
    u64::try_from(d.size_bytes()).expect("dtype size")
}

impl Arena {
    /// Allocate one arena per device and create every leaf view over it.
    ///
    /// # Errors
    /// [`KvError::Device`] when a view would start unaligned or end outside
    /// the arena.
    pub fn allocate(
        rt: &mut dyn RuntimeBridge,
        layout: &ArenaLayout,
        bindings: &[LeafDeviceBinding],
        n_devices: usize,
    ) -> Result<Self, KvError> {
        Self::allocate_with(rt, layout, bindings, n_devices, None)
    }

    /// [`Self::allocate`] over a reservation: each device's arena takes
    /// address space for all of `layout` but pages only for its first
    /// `committed_bytes` (zeroed), and [`Self::commit`] backs more in place.
    /// Every view spans the whole layout from the start, so graphs captured
    /// against them stay valid while the arena grows; nothing may touch a
    /// page past the committed bytes.
    ///
    /// # Errors
    /// As [`Self::allocate`], and [`KvError::Device`] when a device cannot
    /// reserve.
    pub fn allocate_growable(
        rt: &mut dyn RuntimeBridge,
        layout: &ArenaLayout,
        bindings: &[LeafDeviceBinding],
        n_devices: usize,
        committed_bytes: u64,
    ) -> Result<Self, KvError> {
        Self::allocate_with(rt, layout, bindings, n_devices, Some(committed_bytes))
    }

    /// Backs every device's reserved arena through its first
    /// `committed_bytes` and zeroes what it newly backs. Grows only.
    ///
    /// # Errors
    /// [`KvError::Device`] when the arena is not reserved or a device cannot
    /// back that much.
    pub fn commit(&self, rt: &mut dyn RuntimeBridge, committed_bytes: u64) -> Result<(), KvError> {
        let committed = self
            .committed
            .as_ref()
            .ok_or_else(|| KvError::Device("the KV arena is not reserved".to_owned()))?;
        let before = committed.load(Ordering::Acquire);
        if committed_bytes <= before {
            return Ok(());
        }
        for (d, device) in self.devices.iter().enumerate() {
            rt.grow_tensor(&device.tensor, before, committed_bytes)
                .map_err(|e| {
                    KvError::Device(format!(
                        "committing {committed_bytes} bytes of the reserved KV arena on device \
                         {d}: {e}"
                    ))
                })?;
        }
        committed.store(committed_bytes, Ordering::Release);
        Ok(())
    }

    /// The bytes of a reserved arena that pages back, or `None` when the
    /// arena is one allocation.
    #[must_use]
    pub fn committed_bytes(&self) -> Option<u64> {
        self.committed.as_ref().map(|c| c.load(Ordering::Acquire))
    }

    fn allocate_with(
        rt: &mut dyn RuntimeBridge,
        layout: &ArenaLayout,
        bindings: &[LeafDeviceBinding],
        n_devices: usize,
        committed_bytes: Option<u64>,
    ) -> Result<Self, KvError> {
        if layout.is_empty() {
            return Ok(Self {
                devices: Vec::new(),
                committed: committed_bytes.map(|_| AtomicU64::new(0)),
            });
        }
        for b in bindings {
            let elems: u64 = b
                .shape
                .iter()
                .map(|d| u64::try_from(*d).expect("positive"))
                .product();
            let range = layout.leaves[b.leaf.index()];
            // The view is the packed alias of `blocks` pages; the range also
            // holds each page's pad.
            if elems * dtype_size(b.dtype) != b.blocks * b.page_bytes
                || range.len != b.blocks * range.stride
                || (b.page_stride > 0
                    && b.page_stride.unsigned_abs() * dtype_size(b.dtype) != range.stride)
            {
                return Err(KvError::Device(format!(
                    "leaf {}: view shape {:?} of {:?} is {} bytes for {} pages of {} bytes at \
                     stride {} (page_stride {}), the layout says {}",
                    b.name,
                    b.shape,
                    b.dtype,
                    elems * dtype_size(b.dtype),
                    b.blocks,
                    b.page_bytes,
                    range.stride,
                    b.page_stride,
                    range.len
                )));
            }
            if !range.offset.is_multiple_of(16) {
                return Err(KvError::Device(format!(
                    "leaf {}: view base {} is not 16-byte aligned",
                    b.name, range.offset
                )));
            }
        }
        let total = i64::try_from(layout.total_bytes)
            .map_err(|_| KvError::Device("the arena exceeds i64 bytes".to_owned()))?;
        let mut devices = Vec::with_capacity(n_devices);
        for d in 0..n_devices {
            let name = if n_devices == 1 {
                "kv_arena".to_owned()
            } else {
                format!("kv_arena_d{d}")
            };
            let tensor = match committed_bytes {
                None => rt.alloc_gpu_tensor_zeroed_on(&name, &[total], Dtype::Uint8, d),
                Some(committed) => rt
                    .alloc_gpu_tensor_growable_on(&name, layout.total_bytes, committed, d)
                    .map_err(|e| {
                        KvError::Device(format!("reserving the KV arena on device {d}: {e}"))
                    })?,
            };
            let views = bindings
                .iter()
                .map(|b| {
                    rt.create_view_at(
                        &tensor,
                        usize::try_from(b.arena_offset).expect("offset fits usize"),
                        &b.shape,
                        b.dtype,
                    )
                })
                .collect();
            devices.push(DeviceArena { tensor, views });
        }
        Ok(Self {
            devices,
            committed: committed_bytes.map(|c| AtomicU64::new(c.min(layout.total_bytes))),
        })
    }

    /// The whole arena on `device`: what a fabric registers first.
    #[must_use]
    pub fn tensor(&self, device: usize) -> &TensorHandle {
        &self.devices[device].tensor
    }

    #[must_use]
    pub fn view(&self, leaf: LeafId, device: usize) -> &TensorHandle {
        &self.devices[device].views[leaf.index()]
    }

    /// Execute `ops` in order on the devices of one replica (`devices`). A
    /// [`KvOp::PeerCopy`] reads the same leaf page from the devices of
    /// replica `src_replica` (shard `i` from shard `i`, `devices.len()`
    /// devices per replica) and writes it here, enqueued on the destination
    /// device's stream; the driver orders it against the source's stream.
    ///
    /// Every op is enqueued on the arena buffer's own device context (the
    /// stream the forward runs on), asynchronously and before the caller
    /// launches that forward. A run of consecutive page zeros is one memset
    /// per contiguous byte range rather than one per page: the zeros of a
    /// run commute (distinct pages, same phase), so they are sorted by
    /// offset and adjacent pages merge, which turns a fresh request's run of
    /// drafter pages, allocated side by side in a huge page, into one launch.
    pub fn apply_ops(
        &self,
        rt: &mut dyn RuntimeBridge,
        plan: &Plan,
        derived: &Derived,
        devices: std::ops::Range<usize>,
        ops: &[KvOp],
    ) {
        let zero_range = |leaf: LeafId, page: u32| {
            let pid = crate::pool::spec::LeafId(leaf.0);
            let off = plan.block_offset(pid, page).expect("layout");
            (off, derived.leaves[leaf.index()].page_bytes)
        };
        let mut i = 0;
        while i < ops.len() {
            let run = ops[i..]
                .iter()
                .take_while(|o| matches!(o, KvOp::Zero { .. }))
                .count();
            if run > 0 {
                let ranges = merged_ranges(ops[i..i + run].iter().map(|o| match *o {
                    KvOp::Zero { leaf, page } => zero_range(leaf, page),
                    _ => unreachable!("the run holds only page zeros"),
                }));
                for d in devices.clone() {
                    for &(off, len) in &ranges {
                        rt.zero_tensor_range(&self.devices[d].tensor, usz(off), usz(len));
                    }
                }
                i += run;
                continue;
            }
            // A run of peer copies is one batched submit per destination
            // device (`enqueueBatchCopy`): the copies of a step read pages the
            // peers hold, onto distinct pages here, so they commute.
            let run = ops[i..]
                .iter()
                .take_while(|o| matches!(o, KvOp::PeerCopy { .. }))
                .count();
            if run > 0 {
                for d in devices.clone() {
                    let copies: Vec<TensorRangeCopy<'_>> = ops[i..i + run]
                        .iter()
                        .map(|o| {
                            let KvOp::PeerCopy {
                                leaf,
                                src_replica,
                                src,
                                dst,
                            } = *o
                            else {
                                unreachable!("the run holds only peer copies")
                            };
                            let pid = crate::pool::spec::LeafId(leaf.0);
                            let src_dev =
                                src_replica as usize * devices.len() + (d - devices.start);
                            TensorRangeCopy {
                                dst: &self.devices[d].tensor,
                                dst_offset: usz(plan.block_offset(pid, dst).expect("layout")),
                                src: &self.devices[src_dev].tensor,
                                src_offset: usz(plan.block_offset(pid, src).expect("layout")),
                                byte_len: usz(derived.leaves[leaf.index()].page_bytes),
                            }
                        })
                        .collect();
                    rt.copy_tensor_ranges(&copies);
                }
                i += run;
                continue;
            }
            let op = &ops[i];
            i += 1;
            for d in devices.clone() {
                let dev = &self.devices[d];
                match *op {
                    KvOp::Zero { .. } => unreachable!("page zeros are applied as runs"),
                    KvOp::Copy { leaf, src, dst } => {
                        let pid = crate::pool::spec::LeafId(leaf.0);
                        let len = derived.leaves[leaf.index()].page_bytes;
                        let so = plan.block_offset(pid, src).expect("layout");
                        let dof = plan.block_offset(pid, dst).expect("layout");
                        rt.copy_tensor_range(&dev.tensor, usz(dof), &dev.tensor, usz(so), usz(len));
                    }
                    KvOp::PeerCopy { .. } => unreachable!("peer copies are applied as runs"),
                }
            }
        }
    }
}

fn usz(v: u64) -> usize {
    usize::try_from(v).expect("fits usize")
}

/// `(offset, len)` byte ranges sorted by offset, with touching or
/// overlapping ranges merged.
fn merged_ranges(ranges: impl Iterator<Item = (u64, u64)>) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = ranges.collect();
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for (off, len) in v {
        match out.last_mut() {
            Some((o, l)) if off <= *o + *l => *l = (*l).max(off + len - *o),
            _ => out.push((off, len)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use engine_core::test_util::FakeBridge;

    use super::{Arena, ArenaLayout, bindings, merged_ranges};
    use crate::pool;

    #[test]
    fn adjacent_pages_merge_and_gaps_stay_apart() {
        let pages = [(300, 100), (100, 100), (200, 100), (600, 100), (700, 50)];
        assert_eq!(
            merged_ranges(pages.into_iter()),
            vec![(100, 300), (600, 150)]
        );
        assert!(merged_ranges(std::iter::empty()).is_empty());
        assert_eq!(merged_ranges([(5, 10), (5, 10)].into_iter()), vec![(5, 10)]);
    }

    /// The unbound leaf's view is the raw bytes of each page it got, cut to
    /// the stride the planner picked: the cap the spec declared can exceed
    /// that stride, and a view of the cap would run past the arena.
    #[test]
    fn an_unbound_leaf_views_the_bytes_of_the_pages_it_got() {
        use crate::{
            pool::{
                spec::{KvSpec, LeafClass, LeafKind, LeafRole, LeafSpec, ScratchInit},
                testing::class_of,
            },
            test_util::opaque,
        };

        let full = LeafSpec {
            name: "g0.full",
            class: class_of(LeafKind::Full, 0, 1),
            role: LeafRole::Target,
            scratch_init: ScratchInit::None,
            data_bytes: 10_485_760,
            row_bytes: 4096,
            align_bytes: 16,
            stride_alignment: None,
            replicated_across_tp: false,
        };
        // 128 rows of 10,752 bytes: the cap (1,376,256) does not divide the
        // huge page the full leaf sets, so the planner hands it 1,310,720.
        let emb = LeafSpec {
            name: "img.embed",
            class: LeafClass::Embedding,
            role: LeafRole::Target,
            scratch_init: ScratchInit::None,
            data_bytes: 128 * 10_752,
            row_bytes: 10_752,
            align_bytes: 16,
            stride_alignment: None,
            replicated_across_tp: false,
        };
        let spec = KvSpec {
            page_size: 16,
            leaves: [full, emb].into_iter().collect(),
            max_seq_len: 256,
            max_batch_size: 4,
            prefix_caching: true,
            dp_degree: 1,
        };
        let derived = opaque(spec, 1);
        let plan = pool::geometry::plan(&derived.spec, 1 << 34).expect("the embedding leaf plans");
        let layout = ArenaLayout::new(&plan).unwrap();
        let bs = bindings(&plan, &derived, &layout);
        let emb = &bs[1];
        assert_eq!(emb.graph, engine_core::LeafGraph::Unbound);
        assert_eq!(emb.kind, engine_core::LeafDeclKind::Embedding);
        assert_eq!(
            emb.page_bytes, 1_310_720,
            "the stride, not the 1,376,256 cap"
        );
        assert_eq!(emb.page_stride, -1);
        assert_eq!(
            emb.shape,
            vec![
                i64::try_from(emb.blocks).expect("blocks fit i64"),
                1_310_720,
            ]
        );
        assert_eq!(emb.blocks * emb.page_bytes, layout.pool_bytes);

        let mut rt = FakeBridge::new();
        Arena::allocate(&mut rt, &layout, &bs, 1).expect("the arena allocates");
        assert_eq!(rt.create_view_at_calls().len(), bs.len());
    }
}
