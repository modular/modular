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
//! The unified KV cache as the executors see it: one view per leaf, wired to
//! the graph slot the leaf feeds.
//!
//! [`UnifiedKv`] is a cheap handle over a [`UnifiedKvCache`] plus the
//! classification of its leaves by what they feed:
//!
//! * a **paged leaf** per KV group: [`UnifiedKv::kv_blocks`] is the leaf's
//!   view, with the group's own lookup table in the step inputs;
//! * **row leaves**: recurrent state and scratch rings. Each is a pool view
//!   `[blocks * layers, ...row shape]` plus a `[layers, batch]` row-id table
//!   built by the manager from each request's own page ids, never from the
//!   batch position.
//!
//! Nothing here allocates: a scratch ring is a leaf of the one arena, not a
//! buffer an executor owns.

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, Ordering},
};

use engine_core::{
    KvOp, KvStepInputs, LeafDeclKind, LeafDeviceBinding, LeafGraph, LeafId, LeafRows,
    RuntimeBridge, SparseLuts, TensorHandle,
};
use engine_kv::UnifiedKvCache;
use smallvec::SmallVec;

/// Which leaf feeds which graph input, derived once from the device bindings.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LeafMap {
    /// The paged leaf of KV group `g`.
    groups: Vec<LeafId>,
    /// The recurrent leaves in leaf order, which is the order of the graph's
    /// pooled run.
    coupled: Vec<LeafId>,
}

impl LeafMap {
    fn of(cache: &UnifiedKvCache) -> Self {
        let mut groups: Vec<Option<LeafId>> = Vec::new();
        let mut coupled = Vec::new();
        for binding in cache.leaf_bindings() {
            match binding.graph {
                LeafGraph::Paged { group_index } => {
                    let group = group_index as usize;
                    if groups.len() <= group {
                        groups.resize(group + 1, None);
                    }
                    groups[group] = Some(binding.leaf);
                }
                // An unbound leaf feeds no graph input, so it maps to
                // nothing: no group, no couple.
                LeafGraph::Unbound => {}
                LeafGraph::Rows { .. } => {
                    if binding.kind == LeafDeclKind::Recurrent {
                        coupled.push(binding.leaf);
                    }
                }
            }
        }
        Self {
            groups: groups
                .into_iter()
                .enumerate()
                .map(|(g, l)| l.unwrap_or_else(|| panic!("KV group {g} has no leaf")))
                .collect(),
            coupled,
        }
    }
}

/// A handle to the engine's unified KV cache for the executors: clone it into
/// every executor that wires KV tensors. Views are created once by
/// [`UnifiedKvCache::allocate`] and never move, so captured graphs stay valid. A
/// handle built over a stand-in cache moves once, before any capture: after
/// [`UnifiedKv::size`] every clone reads the sized cache, whose views live in
/// a new arena, the executor rewires every input it wired from the
/// stand-in's views (`ModelExecutor::rewire_kv` in engine-driver), and then
/// [`UnifiedKv::release_stand_in`] frees the stand-in's arena.
#[derive(Clone)]
pub struct UnifiedKv {
    cache: UnifiedKvCache,
    /// The sized cache, once [`Self::size`] replaced the stand-in with it.
    /// Shared by every clone, so whatever an executor or adapter keeps reads
    /// the sized cache from then on.
    sized: Arc<OnceLock<UnifiedKvCache>>,
    /// Set while a pool built at its final size runs its boot warmups,
    /// which read and write the null page as a stand-in's do.
    warming: Arc<AtomicBool>,
    leaves: Arc<LeafMap>,
}

impl UnifiedKv {
    /// Classify the leaves of `cache`.
    ///
    /// # Panics
    /// When the leaves leave a gap in the KV group numbering.
    #[must_use]
    pub fn new(cache: UnifiedKvCache) -> Self {
        // The executors over this handle apply every step's page ops before
        // its forward ([`Self::apply_step_ops`]).
        cache.require_applied_ops();
        let leaves = Arc::new(LeafMap::of(&cache));
        Self {
            cache,
            sized: Arc::new(OnceLock::new()),
            warming: Arc::new(AtomicBool::new(false)),
            leaves,
        }
    }

    /// [`Self::new`] over a cache allocated at its final size, whose warmup
    /// rows read and write the null page until [`Self::settle`].
    #[must_use]
    pub fn warming(cache: UnifiedKvCache) -> Self {
        let kv = Self::new(cache);
        kv.warming.store(true, Ordering::Relaxed);
        kv
    }

    /// Ends the warmups of a [`Self::warming`] handle, for every clone.
    pub fn settle(&self) {
        self.warming.store(false, Ordering::Relaxed);
    }

    /// Runs warmups again on the sized cache, for every clone: their rows
    /// read and write the null page, as a stand-in's do, until
    /// [`Self::settle`]. For a boot that verifies the widest steps on the
    /// pool it allocated; nothing may be admitted meanwhile.
    pub fn rewarm(&self) {
        self.warming.store(true, Ordering::Relaxed);
    }

    /// The cache itself (admission, step build, ops, stats): the sized one
    /// once [`Self::size`] ran.
    #[must_use]
    pub fn cache(&self) -> &UnifiedKvCache {
        self.sized.get().unwrap_or(&self.cache)
    }

    /// Whether the cache is a stand-in (`UnifiedKvCache::stand_in`), or a
    /// [`Self::warming`] one not yet settled: warmup rows then hold no pages
    /// and read and write the null page.
    #[must_use]
    pub fn is_stand_in(&self) -> bool {
        self.warming.load(Ordering::Relaxed) || self.cache().is_stand_in()
    }

    /// Replaces the stand-in this handle was built over with `sized`, for
    /// every clone: allocates `sized`'s arena next to the stand-in's
    /// (`UnifiedKvCache::allocate_replacing`), and from then on every clone's
    /// views are the sized cache's. Inputs already wired from the stand-in's
    /// views still read the stand-in's arena until the executor rewires them
    /// (`ModelExecutor::rewire_kv` in engine-driver); then
    /// [`Self::release_stand_in`] frees it. Nothing may be in flight, and
    /// nothing may have been captured yet. `sized` is normally the stand-in's
    /// `UnifiedKvCache::sized`; a pipeline stage passes a cache it planned on
    /// its own at the agreed geometry, and checks itself that every group's
    /// `page_stride`, which is not rewired, came out the same.
    ///
    /// # Errors
    /// When this handle holds no stand-in or was sized already, the leaves
    /// classify differently, or the sized arena cannot be laid out.
    pub fn size(&self, rt: &mut dyn RuntimeBridge, sized: UnifiedKvCache) -> Result<(), String> {
        if !self.cache().is_stand_in() || self.sized.get().is_some() {
            return Err("only an unsized stand-in KV cache can be sized".to_owned());
        }
        if LeafMap::of(&sized) != *self.leaves {
            return Err("the sized KV cache classifies its leaves differently".to_owned());
        }
        sized.require_applied_ops();
        sized
            .allocate_replacing(rt, &self.cache)
            .map_err(|e| e.to_string())?;
        self.sized
            .set(sized)
            .map_err(|_| "the KV cache was sized twice".to_owned())
    }

    /// Sizes the reserved stand-in this handle was built over in place, for
    /// every clone (`UnifiedKvCache::sized_in_place`): pages now back a pool
    /// of `pool_bytes` under the stand-in's own views, so every input wired
    /// and every graph captured against them stays valid, and nothing is
    /// rewired or released. Returns the sized cache.
    ///
    /// # Errors
    /// When this handle holds no reserved stand-in or was sized already, the
    /// boot check fails at that size, or the devices cannot back the pool.
    pub fn size_in_place(
        &self,
        rt: &mut dyn RuntimeBridge,
        pool_bytes: u64,
        peer_copy: bool,
    ) -> Result<UnifiedKvCache, String> {
        if !self.cache().is_stand_in() || !self.cache.is_growable() || self.sized.get().is_some() {
            return Err("only an unsized reserved stand-in KV cache is sized in place".to_owned());
        }
        // SAFETY: no clone of this handle hands out a stand-in view after
        // sizing (`cache` reads the sized cache), callers keep no borrow of a
        // stand-in view across this call, and the devices are idle (the
        // caller synchronizes first).
        let sized = unsafe { self.cache.sized_in_place(rt, pool_bytes, peer_copy) }
            .map_err(|e| e.to_string())?;
        if LeafMap::of(&sized) != *self.leaves {
            return Err("the sized KV cache classifies its leaves differently".to_owned());
        }
        sized.require_applied_ops();
        self.sized
            .set(sized.clone())
            .map_err(|_| "the KV cache was sized twice".to_owned())?;
        Ok(sized)
    }

    /// Frees the arena of the stand-in [`Self::size`] replaced. No clone of
    /// this handle hands out a stand-in view after sizing, so this is the
    /// last use of it.
    ///
    /// # Safety
    /// Every input wired from a stand-in view must have been rewired
    /// (`ModelExecutor::rewire_kv` in engine-driver) and nothing may be in
    /// flight on it; no view taken from any clone of this handle before sizing may
    /// still be borrowed; and anything else holding the stand-in cache
    /// itself must not read its arena again.
    ///
    /// # Errors
    /// When this handle was not sized from a stand-in.
    pub unsafe fn release_stand_in(&self) -> Result<(), String> {
        if self.sized.get().is_none() || !self.cache.is_stand_in() {
            return Err("only a sized stand-in KV cache releases its stand-in".to_owned());
        }
        // SAFETY: the caller's contract is `release_arena`'s.
        unsafe { self.cache.release_arena() };
        Ok(())
    }

    /// Every leaf's device binding, in leaf-id order.
    #[must_use]
    pub fn bindings(&self) -> &[LeafDeviceBinding] {
        self.cache().leaf_bindings()
    }

    /// Devices of the run (registration order).
    #[must_use]
    pub fn n_devices(&self) -> usize {
        self.cache().derived().n_devices
    }

    /// DP replicas, each with its own pool.
    #[must_use]
    pub fn replicas(&self) -> usize {
        self.cache().replicas()
    }

    /// KV groups, draft groups included.
    #[must_use]
    pub fn n_groups(&self) -> usize {
        self.leaves.groups.len()
    }

    /// The paged leaf bound to KV group `group`.
    ///
    /// # Panics
    /// When the run has no such group.
    #[must_use]
    pub fn group_leaf(&self, group: usize) -> LeafId {
        self.leaves.groups[group]
    }

    /// The `page_stride` input of KV group `group`: `-1` for packed pages, else
    /// the elements between pages of a padded leaf (its binding's).
    #[must_use]
    pub fn group_page_stride(&self, group: usize) -> i64 {
        self.cache()
            .leaf_binding(self.group_leaf(group))
            .page_stride
    }

    /// Group `group`'s page stride, in elements of its dtype: `-1` when its
    /// pool is exact (pages packed), the padded stride the planner chose
    /// when it padded the leaf's pages. This is the value the group's
    /// `page_stride` graph input takes.
    #[must_use]
    pub fn page_stride(&self, group: usize) -> i64 {
        self.cache()
            .leaf_binding(self.group_leaf(group))
            .page_stride
    }

    /// The recurrent leaves, in the order of the graph's pooled run. Two or
    /// more are coupled.
    #[must_use]
    pub fn coupled(&self) -> &[LeafId] {
        &self.leaves.coupled
    }

    /// Every leaf a step stages a row-id table for: each row-bound leaf
    /// (recurrent state or scratch ring), in leaf order, as the KV layer's
    /// own step stages them.
    #[must_use]
    pub fn staged_row_leaves(&self) -> SmallVec<[LeafId; 8]> {
        self.bindings()
            .iter()
            .filter(|b| matches!(b.graph, LeafGraph::Rows { .. }))
            .map(|b| b.leaf)
            .collect()
    }

    /// The pool view of row leaf `leaf` on `device`.
    ///
    /// # Panics
    /// Before [`UnifiedKvCache::allocate`].
    #[must_use]
    pub fn leaf_pool(&self, leaf: LeafId, device: usize) -> &TensorHandle {
        self.cache().leaf_view(leaf, device)
    }

    /// Group `group`'s paged tensor on `device`:
    /// `[M * ratio, arity, layers, page, heads, head_dim]`, packed
    /// (`page_stride` -1 unless padded).
    ///
    /// # Panics
    /// Before [`UnifiedKvCache::allocate`].
    #[must_use]
    pub fn kv_blocks(&self, group: usize, device: usize) -> &TensorHandle {
        self.cache().leaf_view(self.group_leaf(group), device)
    }

    /// Layers per page of `leaf` (one row per layer), or 0 for a paged leaf.
    #[must_use]
    pub fn leaf_layers(&self, leaf: LeafId) -> usize {
        match self.cache().leaf_binding(leaf).graph {
            LeafGraph::Rows { layers } => layers as usize,
            LeafGraph::Paged { .. } | LeafGraph::Unbound => 0,
        }
    }

    /// The lookup width every paged leaf shares (`ceil8(max_pages) + 16`).
    #[must_use]
    pub fn lut_width(&self) -> usize {
        self.cache().lut_width() as usize
    }

    /// Run `ops` on the compute stream before the forward, on every device of
    /// `replica`, in the order the manager queued them (copies out of live
    /// pages, zeros, peer copies, copies into live pages). Cross-replica peer
    /// copies read the source replica's arena and are fenced: their pins end
    /// when the fence completes, not when they are enqueued. Applying the same
    /// ops twice enqueues each peer copy once.
    pub fn apply_ops(&self, rt: &mut dyn RuntimeBridge, replica: usize, ops: &[KvOp]) {
        self.cache()
            .apply_ops(rt, u32::try_from(replica).expect("replica"), ops);
    }

    /// Apply the page ops every replica of a batch still owes (each step built
    /// on it and not yet applied), before the batch's forward launches.
    ///
    /// The ops are read from the cache, not from `steps`, which only says
    /// which replicas the batch runs on: a step padded to a captured shape or
    /// otherwise rebuilt carries no ops to lose. Calling it again for the same
    /// batch applies nothing.
    pub fn apply_step_ops(&self, rt: &mut dyn RuntimeBridge, steps: &[Arc<KvStepInputs>]) {
        for replica in 0..steps.len() {
            self.cache()
                .apply_pending_ops(rt, u32::try_from(replica).expect("replica"));
        }
    }

    /// Whether a step built on any replica still owes page ops.
    #[must_use]
    pub fn has_pending_ops(&self) -> bool {
        self.cache().has_pending_ops()
    }

    /// Replica `replica`'s owed page ops, left in place (tests and tooling).
    #[must_use]
    pub fn pending_ops(&self, replica: usize) -> Vec<KvOp> {
        self.cache()
            .pending_ops(u32::try_from(replica).expect("replica"))
    }
}

/// `step` grown to `rows` rows with inert padding: padded rows have no cached
/// tokens and hold each leaf's null page (`bindings`' `null_id`) in every row
/// table. They can write only to the null write sink, never to a real
/// request's pages.
///
/// Neither the lookup tables nor the ops are carried (the ops belong to the
/// real step and run once), and the dispatch records are unchanged.
///
/// # Panics
/// When `rows` is below the step's rows.
#[must_use]
#[allow(clippy::similar_names)] // The plan names the two sparse tables host and hot.
pub fn pad_step_without_luts(
    step: &KvStepInputs,
    rows: usize,
    bindings: &[LeafDeviceBinding],
) -> KvStepInputs {
    let have = step.rows_total();
    assert!(rows >= have, "padding grows a step ({have} -> {rows} rows)");
    let row_tables = step
        .rows
        .iter()
        .map(|table| {
            let layers = table.layers as usize;
            // Padded rows are the null page's: `row(null, layer)`.
            let null = bindings[usize::from(table.leaf.0)].null_id * table.layers;
            let mut grown = vec![0u32; layers * rows];
            for layer in 0..layers {
                grown[layer * rows..layer * rows + have]
                    .copy_from_slice(&table.rows[layer * have..(layer + 1) * have]);
                let id = null + u32::try_from(layer).expect("layer");
                grown[layer * rows + have..(layer + 1) * rows].fill(id);
            }
            LeafRows {
                leaf: table.leaf,
                layers: table.layers,
                rows: grown,
            }
        })
        .collect();
    let mut cache_lengths = step.cache_lengths.clone();
    cache_lengths.resize(rows, 0);
    // A padded row checkpoints nothing: offsets -1, the null page's rows. A
    // plan with no checkpoint slots stages no offsets at all.
    let slots = step.checkpoint_slots;
    let mut checkpoint_tokens = step.checkpoint_tokens.clone();
    if slots > 0 {
        checkpoint_tokens.resize(rows * slots, -1);
    }
    let checkpoint_rows = step
        .checkpoint_rows
        .iter()
        .map(|table| {
            let null = bindings[usize::from(table.leaf.0)].null_id * table.layers;
            let (old, new) = (have * slots, rows * slots);
            let mut grown = vec![0u32; table.layers as usize * new];
            // By layer, not by chunk: an idle replica pads from zero rows.
            for layer in 0..table.layers {
                let (d, s) = (layer as usize * new, layer as usize * old);
                grown[d..d + old].copy_from_slice(&table.rows[s..s + old]);
                grown[d + old..d + new].fill(null + layer);
            }
            LeafRows {
                leaf: table.leaf,
                layers: table.layers,
                rows: grown,
            }
        })
        .collect();
    KvStepInputs {
        cache_lengths,
        max_lengths: step.max_lengths,
        mixed_step_split: step.mixed_step_split,
        lut_width: step.lut_width,
        luts: SmallVec::new(),
        rows: row_tables,
        checkpoint_slots: slots,
        // The sparse-offload tables ride along, grown like the row tables: a
        // padded row names no host page and leases no hot one, so a HiSparse
        // forward reads the same tables from a padded step as from the real
        // one.
        sparse: step.sparse.as_ref().map(|sparse| {
            let mut host = sparse.host.clone();
            host.resize(rows * sparse.host_width, -1);
            let mut hot = sparse.hot.clone();
            hot.resize(rows * sparse.hot_width, 0);
            SparseLuts {
                host,
                hot,
                host_width: sparse.host_width,
                hot_width: sparse.hot_width,
            }
        }),
        checkpoint_tokens,
        checkpoint_rows,
        per_group_dispatch: step.per_group_dispatch.clone(),
        per_group_draft_dispatch: step.per_group_draft_dispatch.clone(),
        real_rows: step.real_rows,
    }
}

#[cfg(test)]
pub(crate) mod test_models {
    //! Model-shaped caches over a `FakeBridge` for the wiring tests: real leaf
    //! geometry through the layout path, not opaque test bytes.

    use engine_core::{
        Dtype,
        pipeline_artifact::{
            KVCache, KVCacheLayout, KVPoolGroup, KVPoolLeaf, RecurrentStateCache, RegionCheckpoint,
            StateRegion, test_support::mha,
        },
        test_util::FakeBridge,
    };

    use super::*;

    pub(crate) const LAYERS: usize = 6;
    pub(crate) const PAGE: usize = 16;

    /// What the fixture declares.
    #[derive(Clone, Copy, Default)]
    #[allow(clippy::struct_excessive_bools)] // one switch per fixture feature
    pub(crate) struct Shape {
        /// A Qwen3.8-style verify ring (a `Scratch` leaf).
        pub ring: bool,
        /// A GLM-5.3-Flash-style tail ring over [`TAIL_LAYERS`] layers.
        pub tail: bool,
        /// [`LEAF_LAYERS`] declared recurrent leaves in place of the conv and
        /// state pools.
        pub leaves: bool,
    }

    /// Layers of each declared leaf: three leaves, no two neighbours alike,
    /// so a table built from the wrong leaf is the wrong size.
    pub(crate) const LEAF_LAYERS: [usize; 3] = [2, 5, 2];

    /// The tail ring's layer count, distinct from [`LAYERS`] so a table
    /// built from the wrong one is the wrong size.
    pub(crate) const TAIL_LAYERS: usize = 2;

    /// An MHA cache `g<i>` of `num_layers` layers of 4 KV heads at 32 on
    /// [`PAGE`]-token pages, windowed to `window` tokens when given.
    fn attention(i: usize, num_layers: usize, window: Option<usize>) -> KVCache {
        let mut cache = mha(&format!("g{i}"), num_layers);
        cache.n_kv_heads = 4;
        cache.head_dim = 32;
        cache.slots_per_page = PAGE;
        cache.window_size = window;
        let leaf = &mut cache.leaves[0];
        leaf.bytes_per_page = 2 * num_layers * PAGE * 4 * 32 * 2;
        leaf.leaf_id = format!("g{i}.full");
        if let Some(w) = window {
            leaf.leaf_id = format!("g{i}.window");
            leaf.group = KVPoolGroup::SlidingWindow;
            leaf.window_size = Some(w);
        }
        KVCache::Mha(cache)
    }

    /// Two attention caches with different geometry (a windowed one and a
    /// full one), then the recurrent state: a pooled conv/state pair or the
    /// declared leaves, the tail ring and the verify ring as `shape` asks.
    pub(crate) fn layout(shape: Shape) -> KVCacheLayout {
        let mut regions = Vec::new();
        let mut leaves = Vec::new();
        let mut region =
            |leaf_id: &str, num_layers: usize, row_shape: Vec<usize>, dtype: Dtype, scratch| {
                leaves.push(KVPoolLeaf {
                    leaf_id: leaf_id.into(),
                    group: if scratch {
                        KVPoolGroup::Scratch
                    } else {
                        KVPoolGroup::Recurrent
                    },
                    window_size: None,
                    bytes_per_page: num_layers
                        * row_shape.iter().product::<usize>()
                        * dtype.size_bytes(),
                    stride_alignment: None,
                    request_private: false,
                    replayed_window: false,
                    sparse_offload: false,
                });
                regions.push(StateRegion {
                    leaf_id: leaf_id.into(),
                    num_layers,
                    held_layers: None,
                    row_shape,
                    dtype: dtype.max_dtype_name().expect("a named dtype").into(),
                    scratch,
                    checkpoint: RegionCheckpoint::None,
                });
            };
        if shape.leaves {
            for (&num_layers, id) in
                LEAF_LAYERS
                    .iter()
                    .zip(["global/k", "global/attn_out", "local/k"])
            {
                region(
                    &format!("rec.{id}"),
                    num_layers,
                    vec![3, 32],
                    Dtype::Float32,
                    false,
                );
            }
        } else {
            region("rec.conv", LAYERS, vec![96, 3], Dtype::Bfloat16, false);
            region("rec.state", LAYERS, vec![4, 16, 16], Dtype::Bfloat16, false);
            if shape.tail {
                region(
                    "rec.tail",
                    TAIL_LAYERS,
                    vec![2, 4, 16],
                    Dtype::Bfloat16,
                    false,
                );
            }
            if shape.ring {
                region("rec.ring", LAYERS, vec![2, 4, 128], Dtype::Float32, true);
            }
        }
        KVCacheLayout {
            page_size: PAGE,
            caches: vec![
                attention(0, 2, Some(64)),
                attention(1, 3, None),
                KVCache::Recurrent(RecurrentStateCache {
                    name: "rec".into(),
                    regions,
                    leaves,
                    checkpoint_slots: 0,
                }),
            ],
        }
    }

    /// The fixture run's bounds: one device, four seats of 256 tokens.
    pub(crate) fn bounds() -> engine_kv::LayoutBounds {
        engine_kv::LayoutBounds::for_test(256, 4)
    }

    /// A cache over [`layout`] with `pool_bytes` of pool, allocated on a
    /// fresh bridge.
    pub(crate) fn unified(shape: Shape, pool_bytes: u64) -> (UnifiedKv, FakeBridge) {
        unified_for(&layout(shape), &bounds(), pool_bytes)
    }

    /// A cache over any `layout` and `bounds` with `pool_bytes` of pool,
    /// allocated on a fresh bridge.
    pub(crate) fn unified_for(
        layout: &KVCacheLayout,
        bounds: &engine_kv::LayoutBounds,
        pool_bytes: u64,
    ) -> (UnifiedKv, FakeBridge) {
        let mut rt = FakeBridge::new();
        let cache = UnifiedKvCache::from_layout(layout, bounds, pool_bytes, FakeBridge::SM_COUNT)
            .expect("the fixture plans");
        cache.allocate(&mut rt).expect("the fake arena allocates");
        (UnifiedKv::new(cache), rt)
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )]

    use engine_core::{LeafLut, test_util::FakeBridge};
    use smallvec::smallvec;

    use super::{
        test_models::{LAYERS, Shape, unified},
        *,
    };

    const POOL: u64 = 256 << 20;

    fn kv(shape: Shape) -> (UnifiedKv, FakeBridge) {
        unified(shape, POOL)
    }

    /// Sizing a stand-in moves every clone of the handle to the sized cache:
    /// its views are the sized arena's from then on, and the stand-in's arena
    /// is released only on request.
    #[test]
    fn sizing_a_stand_in_moves_every_clone_to_the_sized_cache() {
        let (layout, bounds) = (
            super::test_models::layout(Shape::default()),
            super::test_models::bounds(),
        );
        let mut rt = FakeBridge::new();
        let stand_in =
            UnifiedKvCache::stand_in_from_layout(&layout, &bounds, POOL, FakeBridge::SM_COUNT)
                .expect("the fixture plans");
        stand_in
            .allocate(&mut rt)
            .expect("the fake arena allocates");
        let kv = UnifiedKv::new(stand_in.clone());
        let held = kv.clone();
        assert!(held.is_stand_in());
        let pinned = held.cache().plan().leaves.len();
        assert_eq!(held.cache().plan().huge_pages as usize, pinned);
        let before = held.kv_blocks(0, 0).as_ptr();
        // SAFETY: nothing was sized yet, so this refuses without releasing.
        assert!(unsafe { kv.release_stand_in() }.is_err());

        let sized = stand_in.sized_for(POOL / 2).expect("one request fits");
        kv.size(&mut rt, sized).expect("the stand-in is sized");
        assert!(!held.is_stand_in(), "the clone reads the sized cache");
        assert!(held.cache().plan().huge_pages > 1);
        assert_ne!(
            held.kv_blocks(0, 0).as_ptr(),
            before,
            "the clone's views are the sized arena's"
        );
        assert!(stand_in.is_allocated(), "kept until the inputs are rewired");
        // SAFETY: nothing wired or borrows a stand-in view.
        unsafe { held.release_stand_in() }.expect("a sized stand-in releases");
        assert!(!stand_in.is_allocated());
        assert!(held.cache().is_allocated());
        let again = stand_in.sized_for(POOL / 2).expect("plans");
        assert!(kv.size(&mut rt, again).is_err(), "a stand-in is sized once");
    }

    /// A stage stages a row table for each row-bound leaf: the recurrent state
    /// rows and the scratch verify ring, in leaf order, and never a paged
    /// leaf. Only the recurrent leaf is in the couple.
    #[test]
    fn an_artifact_cache_stages_every_row_leaf() {
        let layout: engine_core::pipeline_artifact::KVCacheLayout =
            serde_json::from_value(serde_json::json!({
                "page_size": 128,
                "caches": [
                    engine_core::pipeline_artifact::test_support::mha_cache("", 2),
                    {"kind": "recurrent", "name": "linear_attn",
                     "checkpoint_slots": 0, "regions": [
                        {"leaf_id": "linear_attn/state", "num_layers": 3,
                         "row_shape": [64], "dtype": "bfloat16",
                           "scratch": false, "checkpoint": "none"},
                        {"leaf_id": "linear_attn/ring", "num_layers": 3,
                         "row_shape": [64], "dtype": "bfloat16",
                           "scratch": true, "checkpoint": "none"}],
                     "leaves": [
                        {"leaf_id": "linear_attn/state", "group": "recurrent",
                         "window_size": null, "bytes_per_page": 3 * 64 * 2,
                         "stride_alignment": null},
                        {"leaf_id": "linear_attn/ring", "group": "scratch",
                         "window_size": null, "bytes_per_page": 3 * 64 * 2,
                         "stride_alignment": null}]},
                ],
            }))
            .expect("layout");
        let bounds = engine_kv::LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 4,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let cache = UnifiedKvCache::stand_in_from_layout(&layout, &bounds, 64 << 20, 148)
            .expect("the layout plans");
        let kv = UnifiedKv::new(cache);
        let staged = kv.staged_row_leaves();
        assert_eq!(kv.coupled(), &staged[..1], "the ring is no recurrent leaf");
        let names: Vec<_> = staged
            .iter()
            .map(|&leaf| kv.cache().derived().spec.leaves[leaf.index()].name)
            .collect();
        assert_eq!(names, ["linear_attn/state", "linear_attn/ring"]);
        assert!(staged.iter().all(|&leaf| kv.leaf_layers(leaf) == 3));
    }

    /// Sizing a reserved stand-in in place moves every clone to the sized
    /// cache under the same views: nothing wired from the stand-in needs
    /// rewiring, and there is no stand-in arena left to release.
    #[test]
    fn sizing_a_reserved_stand_in_in_place_keeps_every_view() {
        let layout: engine_core::pipeline_artifact::KVCacheLayout =
            serde_json::from_value(serde_json::json!({
                "page_size": 128,
                "caches": [engine_core::pipeline_artifact::test_support::mha_cache("", 2)],
            }))
            .expect("layout");
        let bounds = engine_kv::LayoutBounds {
            n_devices: 1,
            data_parallel_degree: 1,
            max_seq_len: 1024,
            max_batch_size: 4,
            prefix_caching: true,
            image_row_bytes: None,
            draft_query_len: 0,
        };
        let mut rt = FakeBridge::new();
        rt.set_growable_page_bytes(&[4096]);
        let stand_in = UnifiedKvCache::growable_stand_in_from_layout(
            &layout,
            &bounds,
            64 << 20,
            FakeBridge::SM_COUNT,
        )
        .expect("the layout plans");
        stand_in.allocate(&mut rt).expect("the fake reservation");
        let kv = UnifiedKv::new(stand_in.clone());
        let held = kv.clone();
        let before = rt.sentinel_id_of(held.kv_blocks(0, 0));
        let huge = stand_in.arena_layout().huge_bytes;
        let pool = stand_in.min_pool_bytes().expect("a stand-in") + huge;

        kv.size_in_place(&mut rt, pool, false)
            .expect("sized in place");
        assert!(!held.is_stand_in(), "the clone reads the sized cache");
        assert_eq!(held.cache().arena_layout().pool_bytes, pool);
        assert_eq!(
            rt.sentinel_id_of(held.kv_blocks(0, 0)),
            before,
            "the clone's views are the stand-in's"
        );
        assert!(held.cache().is_allocated() && !stand_in.is_allocated());
        assert!(
            kv.size_in_place(&mut rt, pool, false).is_err(),
            "a stand-in is sized once"
        );
        // A plain stand-in is not sized in place.
        let plain = UnifiedKvCache::stand_in_from_layout(&layout, &bounds, 64 << 20, 148)
            .expect("the layout plans");
        plain.allocate(&mut rt).expect("the fake arena");
        assert!(
            UnifiedKv::new(plain)
                .size_in_place(&mut rt, pool, false)
                .is_err()
        );
    }

    #[test]
    fn leaves_are_classified_by_what_they_feed() {
        let (kv, _rt) = kv(Shape {
            ring: true,
            tail: false,
            leaves: false,
        });
        assert_eq!(kv.n_groups(), 2);
        assert_eq!(kv.group_leaf(0), LeafId(0));
        assert_eq!(kv.group_leaf(1), LeafId(1));
        // Conv and state are the couple; the ring is staged but no couple's.
        assert_eq!(kv.coupled(), &[LeafId(2), LeafId(3)]);
        assert_eq!(
            &kv.staged_row_leaves()[..],
            &[LeafId(2), LeafId(3), LeafId(4)]
        );
        for &leaf in &kv.staged_row_leaves() {
            let b = kv.cache().leaf_binding(leaf);
            assert!(matches!(b.graph, LeafGraph::Rows { layers } if layers as usize == LAYERS));
        }
    }

    /// A padded paged leaf feeds its group's `page_stride` input the stride in
    /// elements, and a packed one `-1`; the executors read it through
    /// `UnifiedKv::group_page_stride`.
    #[test]
    fn a_padded_group_hands_the_executors_its_stride() {
        use engine_kv::pool::testing::TestSpec;
        let ts = TestSpec::new()
            .full("packed", 5)
            .full_bytes("padded", 7_360_512)
            .stride_aligned()
            .padding(0.1)
            .max_batch(3);
        let cache = UnifiedKvCache::for_test_padded(ts.spec(), ts.pool_bytes(20), 0.1);
        let mut rt = FakeBridge::new();
        cache.allocate(&mut rt).expect("the fake arena allocates");
        let kv = UnifiedKv::new(cache);
        assert_eq!(kv.group_page_stride(0), -1);
        assert_eq!(kv.group_page_stride(1), 7_536_640);
    }

    /// A run that keeps its vision cache on the GPU declares the embedding
    /// leaf: `LeafMap::of` classifies the cache without panicking, and the
    /// leaf maps to nothing -- no group, no row table, no couple -- because
    /// it is no graph's input.
    #[test]
    fn a_cache_with_the_embedding_leaf_classifies_it() {
        use engine_core::Dtype;
        use test_models::{Shape, bounds, layout, unified_for};
        let bounds = engine_kv::LayoutBounds {
            image_row_bytes: Some(5_120 * 2),
            ..bounds()
        };
        let (kv, _rt) = unified_for(&layout(Shape::default()), &bounds, POOL);
        assert_eq!(kv.n_groups(), 2, "the leaf is no group's");
        assert!(!kv.coupled().contains(&LeafId(4)));
        assert!(!kv.staged_row_leaves().contains(&LeafId(4)));
        let emb = kv.cache().leaf_binding(LeafId(4));
        assert_eq!(emb.name, "img.embed");
        assert_eq!(emb.graph, LeafGraph::Unbound);
        assert_eq!(emb.kind, LeafDeclKind::Embedding);
        // The view is the raw bytes of each page the planner handed it.
        assert_eq!(emb.dtype, Dtype::Uint8);
        assert_eq!(emb.shape.len(), 2);
        assert_eq!(emb.page_stride, -1);
        assert_eq!(
            emb.blocks * emb.page_bytes,
            kv.cache().arena_layout().pool_bytes
        );
    }

    #[test]
    fn a_run_without_spec_declares_no_scratch_leaves() {
        let (kv, _rt) = kv(Shape::default());
        assert_eq!(kv.coupled().len(), 2, "conv and state");
        assert_eq!(&kv.staged_row_leaves()[..], kv.coupled(), "no ring");
    }

    #[test]
    fn views_start_at_arena_offset_zero_with_packed_strides() {
        let (kv, rt) = kv(Shape {
            ring: true,
            tail: false,
            leaves: false,
        });
        let calls = rt.create_view_at_calls();
        assert_eq!(calls.len(), kv.bindings().len());
        let layout = kv.cache().arena_layout().clone();
        for (i, b) in kv.bindings().iter().enumerate() {
            // Each leaf is viewed once, from arena byte 0, packed.
            assert_eq!(calls[i].byte_offset as u64, b.arena_offset, "{}", b.name);
            assert_eq!(b.arena_offset, 0, "{}", b.name);
            assert!(layout.huge_bytes >= b.page_bytes, "{}", b.name);
            let stride = layout.leaves[i].stride;
            let expected = if stride == b.page_bytes {
                -1
            } else {
                i64::try_from(stride / b.dtype.size_bytes() as u64).unwrap()
            };
            assert_eq!(b.page_stride, expected, "{}", b.name);
            // Leaf `i` pins huge page `i`: its null page is that page's first.
            let ratio = u32::try_from(layout.huge_bytes / layout.leaves[i].stride).unwrap();
            assert_eq!(b.null_id, i as u32 * ratio, "{}", b.name);
            assert_eq!(calls[i].new_shape, b.shape, "{}", b.name);
        }
        // A paged leaf is [blocks, arity, layers, page, heads, hd]; a row leaf
        // is [blocks * layers, ...row shape].
        let g0 = kv.cache().leaf_binding(kv.group_leaf(0));
        assert_eq!(&g0.shape[1..], &[2, 2, 16, 4, 32]);
        let conv = kv.cache().leaf_binding(kv.coupled()[0]);
        assert_eq!(conv.shape[0] as u64, conv.blocks * LAYERS as u64);
        assert_eq!(&conv.shape[1..], &[96, 3]);
        let ring_leaf = kv.staged_row_leaves()[2];
        let ring = kv.cache().leaf_binding(ring_leaf);
        assert_eq!(&ring.shape[1..], &[2, 4, 128]);
        // Distinct leaves are distinct tensors.
        assert_ne!(
            kv.kv_blocks(0, 0).as_ptr(),
            kv.kv_blocks(1, 0).as_ptr(),
            "one view per leaf"
        );
        assert_ne!(
            kv.leaf_pool(kv.coupled()[0], 0).as_ptr(),
            kv.leaf_pool(ring_leaf, 0).as_ptr()
        );
    }

    fn step(rows: usize, real: usize) -> KvStepInputs {
        let w = 3usize;
        KvStepInputs {
            cache_lengths: (0..rows).map(|i| if i < real { 7 } else { 0 }).collect(),
            max_lengths: [1, 8],
            mixed_step_split: [0; engine_core::mixed_step_split::MIXED_STEP_SPLIT_SIZE],
            lut_width: w as u32,
            luts: smallvec![LeafLut {
                leaf: LeafId(0),
                rows: (0..rows * w).map(|i| i as u32 + 1).collect(),
            }],
            rows: smallvec![LeafRows {
                leaf: LeafId(2),
                layers: 2,
                rows: (0..2 * rows).map(|i| i as u32 + 10).collect(),
            }],
            sparse: None,
            checkpoint_slots: 0,
            checkpoint_tokens: smallvec![],
            checkpoint_rows: smallvec![],
            per_group_dispatch: smallvec![],
            per_group_draft_dispatch: smallvec![],
            real_rows: real,
        }
    }

    /// Leaves 0 to 2 with null pages 4, 0 and 3.
    fn null_bindings() -> Vec<LeafDeviceBinding> {
        [4, 0, 3]
            .into_iter()
            .enumerate()
            .map(|(i, null_id)| LeafDeviceBinding {
                leaf: LeafId(i as u16),
                name: format!("leaf{i}"),
                kind: LeafDeclKind::Full,
                role: engine_core::kv_manager::LeafRole::Target,
                graph: LeafGraph::Paged {
                    group_index: i as u32,
                },
                dtype: engine_core::Dtype::Uint8,
                shape: vec![1],
                page_stride: -1,
                null_id,
                blocks: 8,
                page_bytes: 1,
                arena_offset: 0,
            })
            .collect()
    }

    #[test]
    fn padding_an_idle_replica_fills_its_checkpoint_tables_with_null_rows() {
        let mut s = step(0, 0);
        s.checkpoint_slots = 2;
        s.checkpoint_rows = smallvec![LeafRows {
            leaf: LeafId(2),
            layers: 2,
            rows: vec![],
        }];
        let p = pad_step_without_luts(&s, 2, &null_bindings());
        assert_eq!(p.checkpoint_tokens.as_slice(), &[-1; 4]);
        // Layer-major over 2 rows x 2 slots, each the null page's row.
        assert_eq!(p.checkpoint_rows[0].rows, vec![6, 6, 6, 6, 7, 7, 7, 7]);
    }

    #[test]
    fn padding_keeps_real_rows_and_makes_the_rest_inert() {
        let s = step(2, 2);
        let p = pad_step_without_luts(&s, 4, &null_bindings());
        assert_eq!(p.cache_lengths.as_slice(), &[7, 7, 0, 0]);
        assert!(p.luts.is_empty(), "the lookup tables are not carried");
        // Row tables stay layer-major over the grown batch: real rows keep
        // their ids, padded rows take the null page's row (`3 * 2 + layer`).
        assert_eq!(p.rows[0].rows, vec![10, 11, 6, 6, 12, 13, 7, 7]);
        assert_eq!(p.real_rows, 2);
    }

    /// A `HiSparse` forward reads the sparse tables of a padded step, so the
    /// padding grows them: a padded row names no host page and leases no hot
    /// one.
    #[test]
    fn padding_grows_the_sparse_tables_with_inert_rows() {
        let mut s = step(2, 2);
        s.sparse = Some(SparseLuts {
            host: vec![4, -1, -1, -1, 5, -1],
            hot: vec![1, 0, 0, 2, 0, 0],
            host_width: 3,
            hot_width: 3,
        });
        let p = pad_step_without_luts(&s, 4, &null_bindings());
        let sparse = p.sparse.expect("a padded step keeps its sparse tables");
        assert_eq!(
            sparse.host,
            vec![4, -1, -1, -1, 5, -1, -1, -1, -1, -1, -1, -1]
        );
        assert_eq!(sparse.hot, vec![1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!((sparse.host_width, sparse.hot_width), (3, 3));
    }

    #[test]
    fn padding_to_the_same_size_is_a_copy() {
        let s = step(3, 2);
        let p = pad_step_without_luts(&s, 3, &null_bindings());
        assert_eq!(p.cache_lengths, s.cache_lengths);
        assert_eq!(p.rows, s.rows);
    }

    #[test]
    #[should_panic(expected = "grows a step")]
    fn padding_never_shrinks() {
        let _ = pad_step_without_luts(&step(3, 3), 2, &null_bindings());
    }
}
