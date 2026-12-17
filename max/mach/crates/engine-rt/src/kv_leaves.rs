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
//! the graph slot the leaf feeds (design 3.5, 3.11, 3.16, 3.18).
//!
//! [`UnifiedKv`] is a cheap handle over a [`UnifiedKvCache`] plus the
//! classification of its leaves from the registry's declarations:
//!
//! * a **paged leaf** per KV group (target groups first, spec draft groups
//!   last): [`UnifiedKv::kv_blocks`] is the leaf's view where the old manager
//!   handed out `kv_blocks_tensor_on(group, device)`, with the group's own
//!   lookup table in the step inputs;
//! * **row leaves**: the live conv and recurrent-state pools and the spec
//!   verify ring. Each is a pool view `[blocks * layers, ...row shape]` plus a
//!   `[layers, batch]` row-id table built by the manager from each request's
//!   own page ids ([`UnifiedKv::rows`]), never from the batch position.
//!
//! Nothing here allocates: the spec ring is a leaf of the one arena, not a
//! buffer an executor owns.

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, Ordering},
};

use engine_core::{
    DispatchRecord, KvOp, KvStepInputs, LeafDeclKind, LeafDeviceBinding, LeafGraph, LeafId,
    LeafLut, LeafRows, LeafSource, RuntimeBridge, SparseLuts, TensorHandle,
};
use engine_kv::UnifiedKvCache;
use smallvec::SmallVec;

/// The graph-facing role of a row leaf (conv, state, ring or tail).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowLeaf {
    /// The live gated-DeltaNet convolution state (`rec.conv`).
    Conv,
    /// The live recurrent state (`rec.state`).
    State,
    /// The Qwen verify ring (`rec.ring`, a `Scratch` leaf).
    Ring,
    /// GLM-5.3-Flash's k-pool tail ring (`rec.tail`), coupled with the live
    /// pools but over the indexer's layers.
    Tail,
}

impl RowLeaf {
    /// Every row role.
    pub const ALL: [Self; 4] = [Self::Conv, Self::State, Self::Ring, Self::Tail];

    fn index(self) -> usize {
        match self {
            Self::Conv => 0,
            Self::State => 1,
            Self::Ring => 2,
            Self::Tail => 3,
        }
    }

    fn of_source(source: LeafSource) -> Option<Self> {
        match source {
            // An embedding leaf is no executor's: it feeds no row table.
            LeafSource::KvGroup { .. }
            | LeafSource::RecLeaf { .. }
            | LeafSource::ImageEmbeddings => None,
            LeafSource::RecConv => Some(Self::Conv),
            LeafSource::RecState => Some(Self::State),
            LeafSource::SpecRing => Some(Self::Ring),
            LeafSource::RecTail => Some(Self::Tail),
        }
    }
}

/// Which leaf feeds which graph input, derived once from the device bindings
/// and, for a registry model, the declarations it sized its leaves from.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LeafMap {
    /// The paged leaf of KV group `g`.
    groups: Vec<LeafId>,
    /// The row leaf of each [`RowLeaf`] role, when the run declares it.
    rows: [Option<LeafId>; RowLeaf::ALL.len()],
    /// The coupled recurrent leaves in declaration order, which is the order
    /// of the graph's pooled run.
    coupled: Vec<LeafId>,
}

impl LeafMap {
    fn of(cache: &UnifiedKvCache) -> Self {
        let decls = &cache.derived().decls;
        let mut groups: Vec<Option<LeafId>> = Vec::new();
        let mut rows = [None; RowLeaf::ALL.len()];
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
                // nothing: no group, no row role, no couple.
                LeafGraph::Unbound => {}
                // A pipeline artifact's cache declares no leaves: it feeds
                // its own inputs (`UnifiedKvCache::inputs`).
                LeafGraph::Rows { .. } => {
                    let Some(decl) = decls.get(binding.leaf.index()) else {
                        continue;
                    };
                    let role = RowLeaf::of_source(decl.source);
                    let recurrent = decl.shape.kind() == LeafDeclKind::Recurrent;
                    assert!(role.is_some() || recurrent, "{}: not a row leaf", decl.name);
                    if let Some(role) = role {
                        assert!(
                            rows[role.index()].replace(binding.leaf).is_none(),
                            "{}: two leaves for one row role",
                            decl.name
                        );
                    }
                    if recurrent {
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
            rows,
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
/// stand-in's views (`engine_core::Executor::rewire_kv`), and then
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
    /// When the leaves leave a gap in the KV group numbering or declare two
    /// leaves in one row role (the registry cannot).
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
    /// (`engine_core::Executor::rewire_kv`); then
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
    /// (`engine_core::Executor::rewire_kv`) and nothing may be in flight on
    /// it; no view taken from any clone of this handle before sizing may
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

    /// The row leaf in `role`, when the run declares one.
    #[must_use]
    pub fn row_leaf(&self, role: RowLeaf) -> Option<LeafId> {
        self.leaves.rows[role.index()]
    }

    /// The recurrent leaves, in the order of the graph's pooled run: the
    /// conv-only pool's lone leaf, conv, state and the tail ring, or the
    /// declared leaves. Two or more are coupled.
    #[must_use]
    pub fn coupled(&self) -> &[LeafId] {
        &self.leaves.coupled
    }

    /// Every leaf a step stages a row-id table for: the coupled recurrent
    /// leaves, then a verify ring outside them. A pipeline artifact's cache
    /// declares no roles, so each of its row-bound leaves (recurrent state or
    /// scratch ring), in leaf order, as the KV layer's own step stages them.
    #[must_use]
    pub fn staged_row_leaves(&self) -> SmallVec<[LeafId; 8]> {
        if self.cache().derived().decls.is_empty() {
            return self
                .bindings()
                .iter()
                .filter(|b| matches!(b.graph, LeafGraph::Rows { .. }))
                .map(|b| b.leaf)
                .collect();
        }
        let ring = self
            .row_leaf(RowLeaf::Ring)
            .filter(|ring| !self.coupled().contains(ring));
        self.coupled().iter().copied().chain(ring).collect()
    }

    /// The pool view of row leaf `leaf` on `device`.
    ///
    /// # Panics
    /// Before [`UnifiedKvCache::allocate`].
    #[must_use]
    pub fn leaf_pool(&self, leaf: LeafId, device: usize) -> &TensorHandle {
        self.cache().leaf_view(leaf, device)
    }

    /// Whether the run declares a row leaf in `role`.
    #[must_use]
    pub fn has(&self, role: RowLeaf) -> bool {
        self.row_leaf(role).is_some()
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

    /// The pool view of row leaf `role` on `device`
    /// (`[blocks * layers, ...row shape]`), when the run declares it.
    ///
    /// # Panics
    /// Before [`UnifiedKvCache::allocate`].
    #[must_use]
    pub fn pool(&self, role: RowLeaf, device: usize) -> Option<&TensorHandle> {
        self.row_leaf(role)
            .map(|leaf| self.cache().leaf_view(leaf, device))
    }

    /// The binding of row leaf `role`.
    #[must_use]
    pub fn row_binding(&self, role: RowLeaf) -> Option<&LeafDeviceBinding> {
        self.row_leaf(role).map(|l| self.cache().leaf_binding(l))
    }

    /// Layers per page of the recurrent pools (one row per layer), or 0
    /// without a state pool. The ring and shadows share it; the tail ring has
    /// its own ([`Self::layers_of`]).
    #[must_use]
    pub fn layers(&self) -> usize {
        self.layers_of(RowLeaf::Conv).unwrap_or(0)
    }

    /// Layers per page of row leaf `role`, when the run declares it.
    #[must_use]
    pub fn layers_of(&self, role: RowLeaf) -> Option<usize> {
        self.row_leaf(role).map(|leaf| self.leaf_layers(leaf))
    }

    /// Layers per page of `leaf` (one row per layer), or 0 for a paged leaf.
    #[must_use]
    pub fn leaf_layers(&self, leaf: LeafId) -> usize {
        match self.cache().leaf_binding(leaf).graph {
            LeafGraph::Rows { layers } => layers as usize,
            LeafGraph::Paged { .. } | LeafGraph::Unbound => 0,
        }
    }

    /// The row-id table of `role` in `step`, `[layers * rows]` layer-major:
    /// `row(id, layer) = id * layers + layer` over each request's own page.
    #[must_use]
    pub fn rows<'a>(&self, step: &'a KvStepInputs, role: RowLeaf) -> Option<&'a LeafRows> {
        step.rows_of(self.row_leaf(role)?)
    }

    /// The lookup width every paged leaf shares (`ceil8(max_pages) + 16`).
    #[must_use]
    pub fn lut_width(&self) -> usize {
        self.cache().lut_width() as usize
    }

    /// A pool-capacity estimate for capture planning: (pages of the joint paged
    /// leaves the pool can hold, bytes of one such page, pool bytes). The pool
    /// is fungible across leaves, so a page here is one page of every paged
    /// leaf (the sum of their page bytes), a lower bound on a long row's reach.
    #[must_use]
    pub fn pool_capacity(&self) -> (usize, usize, usize) {
        let layout = self.cache().arena_layout();
        let page_bytes: u64 = (0..self.n_groups())
            .map(|g| self.cache().leaf_binding(self.group_leaf(g)).page_bytes)
            .sum();
        let pages = layout.pool_bytes.checked_div(page_bytes).unwrap_or(0);
        let to = |v: u64| usize::try_from(v).unwrap_or(usize::MAX);
        (to(pages), to(page_bytes), to(layout.pool_bytes))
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

    /// The step's attention dispatch records re-derived as if the batch held
    /// `batch_size` rows, every other dimension unchanged.
    #[must_use]
    pub fn dispatch_at_batch_size(
        &self,
        step: &KvStepInputs,
        batch_size: usize,
    ) -> SmallVec<[DispatchRecord; 8]> {
        self.cache()
            .dispatch_at_batch_size(step.max_lengths, batch_size)
    }
}

/// The per-group form of [`UnifiedKv::dispatch_at_batch_size`]: group `g`'s
/// split-K record at `batch_size` rows, from the `[q_max, max_cache_valid_len]`
/// the derived per-group metadata carries.
impl UnifiedKv {
    #[must_use]
    pub fn group_dispatch_at(
        &self,
        max_lengths: [u32; 2],
        batch_size: usize,
    ) -> SmallVec<[engine_core::kv_manager::DispatchFields; 2]> {
        let records = self.cache().dispatch_at_batch_size(max_lengths, batch_size);
        (0..self.n_groups())
            .filter_map(|g| {
                let leaf = self.group_leaf(g);
                records
                    .iter()
                    .find(|r| r.leaf == leaf)
                    .map(|r| r.fields.clone())
            })
            .collect()
    }
}

/// Where a spec adapter reads its KV tensors and per-step metadata from: the
/// unified cache the executor was built over.
#[derive(Clone, Copy)]
pub struct KvSrc<'a> {
    unified: &'a UnifiedKv,
}

impl<'a> KvSrc<'a> {
    /// The source for one call at the trait boundary.
    #[must_use]
    pub fn new(unified: &'a UnifiedKv) -> Self {
        Self { unified }
    }

    /// The unified cache.
    #[must_use]
    pub fn unified(&self) -> &'a UnifiedKv {
        self.unified
    }

    /// Group `group`'s paged tensor on `device`: the leaf's view.
    #[must_use]
    pub fn kv_blocks_tensor_on(&self, group: usize, device: usize) -> &'a TensorHandle {
        self.unified.kv_blocks(group, device)
    }

    /// Group `group`'s `page_stride` input (see [`UnifiedKv::group_page_stride`]).
    #[must_use]
    pub fn page_stride(&self, group: usize) -> i64 {
        self.unified.group_page_stride(group)
    }

    /// SMs the split-K fan-out is sized for: the cache's count.
    #[must_use]
    pub fn gpu_sm_count(&self) -> usize {
        self.unified.cache().sm_count()
    }

    /// The one lookup width every group's table shares.
    #[must_use]
    pub fn effective_lut_width(&self) -> usize {
        self.unified.lut_width()
    }

    /// The per-group dispatch records of `rows` — each `(query_len,
    /// cache_len)` — grown to `batch_size` rows with inert padding rows that
    /// hold and read nothing, as the KV layer derives them
    /// ([`UnifiedKvCache::row_records`] at `decode_width`).
    ///
    /// Test-only: it pins the padded records the KV layer derives, which a
    /// padded replay stages through `aligned_row_records`.
    ///
    /// # Panics
    /// When `batch_size` is below the rows.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn padded_dispatch_metadata(
        self,
        rows: &[(u32, u32)],
        batch_size: usize,
        decode_width: u32,
    ) -> SmallVec<[engine_core::kv_manager::DispatchFields; 2]> {
        assert!(batch_size >= rows.len(), "padding never drops a row");
        let mut padded = rows.to_vec();
        padded.resize(batch_size, (0, 0));
        let records = self.unified.cache().row_records(&padded, decode_width);
        (0..self.unified.n_groups())
            .filter_map(|g| {
                let leaf = self.unified.group_leaf(g);
                (records.per_group_dispatch.iter())
                    .find(|record| record.leaf == leaf)
                    .map(|record| record.fields.clone())
            })
            .collect()
    }

    /// Whether request `id` still holds KV (a request paused out of a batch
    /// keeps its pages and so its per-request adapter state).
    #[must_use]
    pub fn holds_kv(&self, id: engine_core::RequestId) -> bool {
        self.unified.cache().holds(id)
    }
}

/// Where a spec adapter reads the recurrent pools, the verify ring and their
/// geometry from: the unified cache's row leaves. The row-id tables are the
/// step's, not the batch's slot numbers.
#[derive(Clone, Copy)]
pub struct StateSrc<'a>(&'a UnifiedKv);

impl<'a> StateSrc<'a> {
    /// The pools of one call at the trait boundary: the unified cache's row
    /// leaves (`None` when the model has no recurrent state).
    ///
    /// # Panics
    /// Panics on a run with a tail ring: the spec adapters wire only the conv
    /// and recurrent pools, so a tail-ring model would read an unwired input.
    #[must_use]
    pub fn of(unified: &'a UnifiedKv) -> Option<Self> {
        assert!(
            !unified.has(RowLeaf::Tail),
            "the spec adapters do not wire a k-pool tail ring",
        );
        unified.has(RowLeaf::State).then_some(Self(unified))
    }

    /// The unified cache the pools are leaves of.
    #[must_use]
    pub fn unified(&self) -> &'a UnifiedKv {
        self.0
    }

    /// Layers per page (one row per layer).
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.0.layers()
    }

    /// Devices the pools are sharded across.
    #[must_use]
    pub fn n_devices(&self) -> usize {
        self.0.n_devices()
    }

    /// Whether the run declares the verify ring.
    #[must_use]
    pub fn has_ring_pool(&self) -> bool {
        self.0.has(RowLeaf::Ring)
    }

    /// The whole conv pool on `device`.
    #[must_use]
    pub fn conv_pool_whole(&self, device: usize) -> &'a TensorHandle {
        self.0.pool(RowLeaf::Conv, device).expect("conv leaf")
    }

    /// The whole recurrent-state pool on `device`.
    #[must_use]
    pub fn state_pool_whole(&self, device: usize) -> &'a TensorHandle {
        self.0.pool(RowLeaf::State, device).expect("state leaf")
    }

    /// The whole verify ring on `device`.
    ///
    /// # Panics
    /// When the run declares no ring.
    #[must_use]
    pub fn ring_pool_whole(&self, device: usize) -> &'a TensorHandle {
        self.0.pool(RowLeaf::Ring, device).expect("ring leaf")
    }
}

/// Per-device geometry of the pooled conv and recurrent state, as a spec graph
/// export validates it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecGeometry {
    pub num_layers: usize,
    pub conv_dim: usize,
    pub conv_span: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub dtype: engine_core::Dtype,
    pub state_dtype: engine_core::Dtype,
}

impl StateSrc<'_> {
    /// The pooled geometry, or `None` when the conv or state leaf is missing.
    #[must_use]
    pub fn rec_geometry(&self) -> Option<RecGeometry> {
        let kv = self.0;
        let conv = kv.row_binding(RowLeaf::Conv)?;
        let state = kv.row_binding(RowLeaf::State)?;
        let dim = |b: &LeafDeviceBinding, i: usize| usize::try_from(b.shape[i]).ok();
        Some(RecGeometry {
            num_layers: kv.layers(),
            conv_dim: dim(conv, 1)?,
            conv_span: dim(conv, 2)?,
            num_heads: dim(state, 1)?,
            head_dim: dim(state, 2)?,
            dtype: conv.dtype,
            state_dtype: state.dtype,
        })
    }
}

/// `step` grown to `rows` rows with inert padding (design 3.5, decision
/// A-M3): padded rows have no cached tokens and hold each leaf's null page
/// (`bindings`' `null_id`) in every lookup row and row table. They can write
/// only to the null write sink, never to a real request's pages.
///
/// The ops are not carried (they belong to the real step and run once), and
/// the dispatch records are unchanged: re-derive them for the padded size with
/// [`UnifiedKv::dispatch_at_batch_size`].
///
/// # Panics
/// When `rows` is below the step's rows.
#[must_use]
pub fn pad_step(step: &KvStepInputs, rows: usize, bindings: &[LeafDeviceBinding]) -> KvStepInputs {
    let mut padded = pad_step_without_luts(step, rows, bindings);
    let width = step.lut_width as usize;
    padded.luts = step
        .luts
        .iter()
        .map(|lut| {
            let mut grown = Vec::with_capacity(rows * width);
            grown.extend_from_slice(&lut.rows);
            grown.resize(rows * width, bindings[usize::from(lut.leaf.0)].null_id);
            LeafLut {
                leaf: lut.leaf,
                rows: grown,
            }
        })
        .collect();
    padded
}

/// Pads row mappings without carrying lookup tables or operations.
///
/// # Panics
/// Requires `rows >= step.rows_total()`; padded rows carry no tables or ops.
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
    KvStepInputs {
        cache_lengths,
        max_lengths: step.max_lengths,
        mixed_step_split: step.mixed_step_split,
        lut_width: step.lut_width,
        luts: SmallVec::new(),
        rows: row_tables,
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
        per_group_dispatch: step.per_group_dispatch.clone(),
        per_group_draft_dispatch: step.per_group_draft_dispatch.clone(),
        real_rows: step.real_rows,
    }
}

#[cfg(test)]
pub(crate) mod test_models {
    #![allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )]

    //! Registry-shaped models over a `FakeBridge` for the wiring tests: real
    //! leaf geometry through `UnifiedKvCache::new`, not opaque test bytes.

    use engine_core::{
        Config, Dtype, InputSlotMap, KVCacheConfig, KvStorage, ModelParams, RecurrentLeafConfig,
        RingPoolConfig, StatePoolConfig, StatePoolSlots, TailRingConfig, config::SpecAlgorithm,
        test_util::FakeBridge,
    };
    use smallvec::SmallVec;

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

    /// Two KV groups with different geometry (a windowed one and a full one),
    /// a pooled conv/state pair or the declared leaves, and optionally the
    /// ring.
    pub(crate) fn model(shape: Shape) -> ModelParams {
        model_with_ring_key_heads(shape, 2)
    }

    /// [`model`] with `ring_key_heads` ring key heads, for a tensor-parallel
    /// split the default two heads do not divide.
    pub(crate) fn model_with_ring_key_heads(shape: Shape, ring_key_heads: usize) -> ModelParams {
        let base = conv_state_model(shape, ring_key_heads);
        if !shape.leaves {
            return base;
        }
        ModelParams {
            input_slots: InputSlotMap {
                state_pool: Some(StatePoolSlots::pooled_leaves_from_devices(
                    18,
                    LEAF_LAYERS.len(),
                    1,
                )),
                ..base.input_slots
            },
            state_pool: None,
            recurrent_leaves: LEAF_LAYERS
                .iter()
                .zip(["global/k", "global/attn_out", "local/k"])
                .map(|(&num_layers, id)| RecurrentLeafConfig {
                    id,
                    num_layers,
                    row_shape: smallvec::smallvec![3, 32],
                    dtype: Dtype::Float32,
                    // A residual site holds the whole row on every device.
                    tp_split_axis: (!id.ends_with("attn_out")).then_some(1),
                })
                .collect(),
            ..base
        }
    }

    fn conv_state_model(shape: Shape, ring_key_heads: usize) -> ModelParams {
        let mut kv_cache_configs: SmallVec<[KVCacheConfig; 2]> = SmallVec::new();
        kv_cache_configs.push(KVCacheConfig {
            num_layers: 2,
            num_kv_heads: 4,
            head_dim: 32,
            storage: KvStorage::window(64),
            ..Default::default()
        });
        kv_cache_configs.push(KVCacheConfig {
            num_layers: 3,
            num_kv_heads: 4,
            head_dim: 32,
            ..Default::default()
        });
        let slots = if shape.tail {
            StatePoolSlots::pooled_with_tail_from_devices(18, LAYERS, TAIL_LAYERS, 1)
        } else {
            StatePoolSlots::pooled_from_devices(18, LAYERS, 1)
        };
        ModelParams {
            name: "test/unified".to_string(),
            kv_cache_configs,
            input_slots: InputSlotMap {
                tokens: 0,
                row_offsets: 1,
                return_n_logits: 2,
                signal_buffer: 3,
                kv_cache_group_start: SmallVec::from_slice(&[4, 11]),
                state_pool: Some(slots),
                ..InputSlotMap::default()
            },
            state_pool: Some(StatePoolConfig {
                num_layers: LAYERS,
                conv_dim: 96,
                conv_span: 3,
                num_heads: 4,
                head_dim: 16,
                state_dim: 16,
                dtype: Dtype::Bfloat16,
                ring: shape.ring.then_some(RingPoolConfig {
                    num_key_heads: ring_key_heads,
                    kernels: engine_core::config::RingKernels::Kda,
                    ring_len: 4,
                    record_stride: 128,
                }),
                tail: shape.tail.then_some(TailRingConfig {
                    num_layers: TAIL_LAYERS,
                    kpool: 4,
                    head_dim: 16,
                    dtype: Dtype::Bfloat16,
                }),
            }),
            page_size: PAGE,
            ..ModelParams::default()
        }
    }

    pub(crate) fn config(shape: Shape) -> Config {
        let mut cfg = Config {
            max_batch_size: 4,
            max_seq_len: 256,
            ..Config::default()
        };
        if shape.ring {
            cfg.spec.enabled = true;
            cfg.spec.k = 3;
            cfg.spec.algorithm = SpecAlgorithm::Mtp;
            cfg.spec.ring_rollback = true;
        }
        cfg
    }

    /// A cache over [`model`] with `pool_bytes` of pool, allocated on a fresh
    /// bridge.
    pub(crate) fn unified(shape: Shape, pool_bytes: u64) -> (UnifiedKv, FakeBridge) {
        unified_for(&config(shape), &model(shape), pool_bytes)
    }

    /// A cache over any run (`config`, `model`) with `pool_bytes` of pool,
    /// allocated on a fresh bridge.
    pub(crate) fn unified_for(
        config: &Config,
        model: &ModelParams,
        pool_bytes: u64,
    ) -> (UnifiedKv, FakeBridge) {
        let mut rt = FakeBridge::new();
        let cache = UnifiedKvCache::new(config, model, pool_bytes, FakeBridge::SM_COUNT)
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

    use engine_core::test_util::FakeBridge;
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
        let shape = Shape::default();
        let (config, model) = (
            super::test_models::config(shape),
            super::test_models::model(shape),
        );
        let mut rt = FakeBridge::new();
        let stand_in = UnifiedKvCache::stand_in(&config, &model, POOL, FakeBridge::SM_COUNT)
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

        let sized = stand_in.sized(&config, POOL / 2).expect("one request fits");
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
        let again = stand_in.sized(&config, POOL / 2).expect("plans");
        assert!(kv.size(&mut rt, again).is_err(), "a stand-in is sized once");
    }

    /// A pipeline artifact's cache declares no row roles, so a stage stages a
    /// row table for each row-bound leaf: the recurrent state rows and the
    /// scratch verify ring, in leaf order, and never a paged leaf.
    #[test]
    fn an_artifact_cache_stages_every_row_leaf() {
        let layout: engine_core::pipeline_artifact::KVCacheLayout =
            serde_json::from_value(serde_json::json!({
                "page_size": 128,
                "caches": [
                    engine_core::pipeline_artifact::test_support::mha_cache("", 2),
                    {"kind": "recurrent", "name": "linear_attn",
                     "regions": [
                        {"leaf_id": "linear_attn/state", "num_layers": 3,
                         "row_shape": [64], "dtype": "bfloat16", "scratch": false},
                        {"leaf_id": "linear_attn/ring", "num_layers": 3,
                         "row_shape": [64], "dtype": "bfloat16", "scratch": true}],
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
        assert!(kv.cache().derived().decls.is_empty());
        assert!(kv.coupled().is_empty(), "an artifact declares no roles");
        let staged = kv.staged_row_leaves();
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
        for role in [RowLeaf::Conv, RowLeaf::State, RowLeaf::Ring] {
            let b = kv.row_binding(role).unwrap_or_else(|| panic!("{role:?}"));
            assert!(matches!(b.graph, LeafGraph::Rows { layers } if layers as usize == LAYERS));
        }
        assert!(!kv.has(RowLeaf::Tail), "the run declares no tail ring");
        assert_eq!(kv.layers(), LAYERS);
        // The roles name distinct leaves.
        let ids: Vec<_> = [RowLeaf::Conv, RowLeaf::State, RowLeaf::Ring]
            .iter()
            .map(|r| kv.row_leaf(*r).unwrap())
            .collect();
        assert_eq!(
            ids.iter().collect::<std::collections::HashSet<_>>().len(),
            3
        );
    }

    /// A padded paged leaf feeds its group's `page_stride` input the stride in
    /// elements, and a packed one `-1`; both executors read it through
    /// `KvSrc::page_stride`.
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
        let src = KvSrc::new(&kv);
        assert_eq!((kv.group_page_stride(0), src.page_stride(0)), (-1, -1));
        assert_eq!(kv.group_page_stride(1), 7_536_640);
        assert_eq!(src.page_stride(1), 7_536_640);
    }

    /// A run that keeps its vision cache on the GPU declares the embedding
    /// leaf: `LeafMap::of` classifies the cache without panicking, and the
    /// leaf maps to nothing -- no group, no row role, no couple -- because
    /// it is no graph's input.
    #[test]
    fn a_cache_with_the_embedding_leaf_classifies_it() {
        use engine_core::Dtype;
        use test_models::{Shape, config, model, unified_for};
        let mut cfg = config(Shape::default());
        cfg.device_vision_cache = true;
        cfg.vision_mef_path = "vision.mef".into();
        let mut m = model(Shape::default());
        m.hidden_size = 5_120;
        let (kv, _rt) = unified_for(&cfg, &m, POOL);
        assert_eq!(kv.n_groups(), 2, "the leaf is no group's");
        for role in RowLeaf::ALL {
            assert_ne!(kv.row_leaf(role), Some(LeafId(4)), "{role:?}");
        }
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
        assert!(kv.has(RowLeaf::Conv) && kv.has(RowLeaf::State));
        assert!(!kv.has(RowLeaf::Ring));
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
        let conv = kv.row_binding(RowLeaf::Conv).unwrap();
        assert_eq!(conv.shape[0] as u64, conv.blocks * LAYERS as u64);
        assert_eq!(&conv.shape[1..], &[96, 3]);
        let ring = kv.row_binding(RowLeaf::Ring).unwrap();
        assert_eq!(&ring.shape[1..], &[2, 4, 128]);
        // Distinct leaves are distinct tensors.
        assert_ne!(
            kv.kv_blocks(0, 0).as_ptr(),
            kv.kv_blocks(1, 0).as_ptr(),
            "one view per leaf"
        );
        assert_ne!(
            kv.pool(RowLeaf::Conv, 0).unwrap().as_ptr(),
            kv.pool(RowLeaf::Ring, 0).unwrap().as_ptr()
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
    fn padding_keeps_real_rows_and_makes_the_rest_inert() {
        let s = step(2, 2);
        let p = pad_step(&s, 4, &null_bindings());
        assert_eq!(p.cache_lengths.as_slice(), &[7, 7, 0, 0]);
        // The paged LUT keeps its rows and pads with its leaf's null page.
        assert_eq!(&p.luts[0].rows[..6], &s.luts[0].rows[..]);
        assert!(p.luts[0].rows[6..].iter().all(|&v| v == 4));
        assert_eq!(p.luts[0].rows.len(), 4 * 3);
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
        let p = pad_step(&s, 4, &null_bindings());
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
        let p = pad_step(&s, 3, &null_bindings());
        assert_eq!(p.cache_lengths, s.cache_lengths);
        assert_eq!(p.luts, s.luts);
        assert_eq!(p.rows, s.rows);
    }

    #[test]
    #[should_panic(expected = "grows a step")]
    fn padding_never_shrinks() {
        let _ = pad_step(&step(3, 3), 2, &null_bindings());
    }

    // ---- KvSrc (the Gemma/DFlash/M3 adapters) ------------------------------

    #[test]
    fn a_kv_src_reads_each_groups_own_view_and_table() {
        use engine_core::{
            BatchRow, BatchView, KvAdmit, RequestId, StepPhase, ready_batch::SequenceInfo,
        };
        use engine_spec_step::SpecSamplingParams;

        use crate::gemma_mtp_spec_step_executor::{RuntimeSpecInputs, make_spec_kv_metadata};

        let (kv, _) = kv(Shape::default());
        let src = KvSrc::new(&kv);
        // Tensors are the leaves' views.
        for g in 0..2 {
            assert_eq!(
                src.kv_blocks_tensor_on(g, 0).as_ptr(),
                kv.kv_blocks(g, 0).as_ptr()
            );
        }
        assert_eq!(src.effective_lut_width(), kv.lut_width());

        // 160 tokens: the window leaf has dropped its oldest pages, the full
        // leaf keeps them all.
        let tokens = vec![0u32; 10 * test_models::PAGE];
        kv.cache()
            .admit(&KvAdmit {
                id: RequestId(1),
                tokens: &tokens,
                media: &[],
                through: 160,
                replica: 0,
                tier: None,
                hint: None,
            })
            .expect("admit");
        kv.cache().grow(RequestId(1), 168, 0).expect("grow");
        let step = kv.cache().build_step(&BatchView {
            forward: 1,
            rows: &[BatchRow {
                id: RequestId(1),
                cache_len: 160,
                query_len: 4,
                phase: StepPhase::Decode,
                speculative: true,
                discarded_tail: 0,
            }],
            pad_to: 1,
            decode_width: 1,
        });
        let mut batch = engine_core::ReadyBatch::default();
        batch.sequences.push(SequenceInfo {
            id: RequestId(1),
            active_tokens: smallvec![1],
            cached_token_count: 160,
            ..SequenceInfo::default()
        });
        batch.attach_kv_steps([step], kv.bindings());
        let drafts = smallvec![smallvec![1, 2, 3]];
        let params = SpecSamplingParams {
            per_row_seed: smallvec![0],
            per_row_temperature: smallvec![0.0],
            per_row_top_k: smallvec![1],
            per_row_top_p: smallvec![1.0],
            max_k: 1,
            min_top_p: 1.0,
        };
        let inputs = RuntimeSpecInputs {
            batch_size: 1,
            draft_width: 3,
            next_draft_width: 3,
            draft_tokens: &drafts,
            sampling: &params,
        };
        let m0 = make_spec_kv_metadata(&batch, &inputs, src, 0);
        let m1 = make_spec_kv_metadata(&batch, &inputs, src, 1);
        let step = batch.kv_step(0).unwrap();
        assert_eq!(m0.lookup_table, step.lut_of(kv.group_leaf(0)).unwrap().rows);
        assert_eq!(m1.lookup_table, step.lut_of(kv.group_leaf(1)).unwrap().rows);
        assert_ne!(m0.lookup_table, m1.lookup_table, "no table is shared");
        assert_eq!(m0.lut_width, kv.lut_width());
        assert_eq!(m0.cache_lengths, vec![160]);
    }
}
