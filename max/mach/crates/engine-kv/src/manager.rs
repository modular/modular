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
//! `UnifiedKvCache`: the device adapter over [`pool::Engine`] (design 3.1,
//! 3.10, 3.14).
//!
//! One mutex guards every replica's engine plus the side state (request to
//! replica, the tier backend); device views live in a `OnceLock` outside it.
//! The adapter converts between the `engine-core` value types and the pool's
//! mirrors, stamps rows at `build_step`, retires at `commit`, and drives the
//! tier through [`TierBackend`].

use std::{
    cell::UnsafeCell,
    collections::{HashMap, VecDeque},
    ops::Range,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, Weak,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};

use engine_core::{
    Admitted, ArenaCopy, BatchView, BuiltKvSteps, CommitPhase, Config, DeviceFence, DispatchRecord,
    DpPrefixHits, FenceState, HostCopy, ImportOp, ImportPlacement, ImportResult, KvAdmit,
    KvAdmitCtx, KvDemand, KvDemandQuery, KvError, KvEvents, KvExport, KvGrowError, KvGrowReach,
    KvImageHold, KvImageLayout, KvLeafPages, KvLease, KvLeaseHandle, KvOom, KvOp, KvRefusal,
    KvRelease, KvSparseReclaim, KvSparseStats, KvStats, KvStepInputs, LeafDeviceBinding, LeafId,
    MediaHashSpan, ModelParams, PeerCopyEngine, RequestId, RuntimeBridge, TensorHandle,
    TransferPoll,
    disagg::{DisaggCapabilities, ImportOutcome, KvTransferError},
    kv_step_adapt::group_inputs_with,
    pipeline_artifact::{FixedKv, KVCacheLayout},
    ready_batch::LookupTable,
};
use smallvec::SmallVec;

use crate::{
    arena::{Arena, ArenaLayout, bindings},
    artifact::{InputSource, KvInput, LayoutBounds, derive_layout, fixed_plan},
    attn_dispatch::AttnDispatchResolver,
    derive::{DeriveInput, Derived, attention_geometry, derive},
    dispatch::AttentionGeometry,
    leaf_transfer::LeafTransfer,
    pool::{
        self, Admit, Engine, EngineConfig, LeaseId, PeerPage, Release, ReqId, TierPresence,
        metadata::{LutReuse, write_lut_row},
        request::GrowError,
        spec::LeafKind,
        window_start_page,
    },
    step,
    step_reuse::{StepReuse, StepTables},
    tier::{TierBackend, TierCompletion, TouchSources},
    transfer::{GroupPages, ImportTargets},
};

/// The page ops one built step owes before its forward reads its pages.
struct PendingOps {
    forward: u64,
    ops: Vec<KvOp>,
}

struct Core {
    engines: Vec<Engine>,
    /// Per replica, the ops of each step built and not yet applied, oldest
    /// first. The cache holds them, not the step: a step an executor pads or
    /// rebuilds still has its pages zeroed and copied when any forward on the
    /// replica launches ([`UnifiedKvCache::apply_pending_ops`]).
    pending_ops: Vec<VecDeque<PendingOps>>,
    replica_of: HashMap<u64, u32>,
    backend: Option<Arc<dyn TierBackend>>,
    /// The bound the scheduler enforces on unanswered tier lookups, set
    /// through [`UnifiedKvCache::set_tier_lookup_bound`] and forwarded to the
    /// backend as it is attached and as it is set, whichever comes second.
    tier_lookup_bound: usize,
    tier_lookup_events: [u64; 3],
    /// Whether the pages a remote dKV instance filled are written back to
    /// the tier ([`UnifiedKvCache::set_peer_writeback`]).
    peer_writeback: bool,
    /// The disaggregation connector, when a role is on.
    transfer: Option<Arc<dyn LeafTransfer>>,
    /// Bytes a save post landed in the tier since boot, by the save waiting
    /// for its completion: `max.kv.tier_bytes` counts what a post moved, so
    /// a refused post — nothing was taken, nothing lands — counts nothing.
    tier_saved_bytes: u64,
    pending_save_bytes: HashMap<(u32, pool::SaveId), u64>,
    tier_loaded_bytes: u64,
    started: Instant,
    /// The exporter's page origins of each started import, by request, applied
    /// when the import lands ([`UnifiedKvCache::import`]).
    import_origins: HashMap<u64, Vec<GroupPages>>,
    /// Instances that supplied each import's pages, per leaf, for its release
    /// touch.
    touch_sources: HashMap<u64, TouchSources>,
    /// Calls into the grow path (`grow`, `grow_reach`, `demand_for`,
    /// `begin_step`, `end_step`, `can_satisfy`), each under the lock: what the
    /// scheduler's decode fast path must not take.
    grow_path_calls: u64,
    /// Peer-copy batches enqueued on a device and not yet known to have
    /// executed: their pins hold until the fence completes.
    fences: Vec<PeerFence>,
    /// Pages and bytes copied between replicas since boot
    /// (`max.kv.cross_replica_*`).
    peer_pages_copied: u64,
    peer_bytes_copied: u64,
    /// `--enable-dp-cross-replica-prefix-copy`, and not the connector-only
    /// hit mode ([`peer_copy_off_reason`]).
    peer_copy: bool,
    /// Take a side-stream copy engine at [`UnifiedKvCache::allocate`] (on unless a
    /// test turns it off).
    peer_side_wanted: bool,
    /// The side-stream copy engine, opened on every device's arena once
    /// allocated with one: admissions' peer copies then run on it
    /// ([`UnifiedKvCache::issue_side_copies`]).
    copier: Option<Box<dyn PeerCopyEngine>>,
    /// Side-stream copy batches submitted since boot.
    peer_side_batches: u64,
    /// Per replica, sparse-offload reclaims since boot: calls, then the pages
    /// they released (`max.kv.hisparse_*`, counters as deltas).
    sparse_reclaims: Vec<(u64, u64)>,
    /// The host-mirror copy engine and the host region's numbering, once boot
    /// installed a sparse mirror and this bridge offered a side stream.
    mirror: Option<MirrorCopier>,
    /// Sparse mirror copies handed out and not yet polled done.
    mirror_fences: Vec<MirrorFence>,
    /// Per replica, bytes sparse mirror copies landed since boot
    /// (`max.kv.hisparse_mirror_bytes`, a counter delta).
    sparse_mirror_bytes: Vec<u64>,
}

/// Whether a cache with `replicas` DP pools probes its peers at admission:
/// the flag is on, there is a second replica to copy from, and prefix caching
/// publishes pages worth copying.
#[must_use]
pub fn peer_copy_active(flag: bool, replicas: usize, prefix_caching: bool) -> bool {
    flag && replicas > 1 && prefix_caching
}

/// Why a cache with `replicas` DP pools does not probe its peers, or `None`
/// when it does ([`peer_copy_active`], and not in the connector-only hit mode,
/// which serves every hit through the tier). Logged once at boot for a DP
/// engine, so a configuration the feature turns itself off for says so.
#[must_use]
pub fn peer_copy_off_reason(
    flag: bool,
    replicas: usize,
    prefix_caching: bool,
    only_tier_hits: bool,
) -> Option<&'static str> {
    if !flag {
        Some("disabled by --enable-dp-cross-replica-prefix-copy=false")
    } else if replicas < 2 {
        Some("only one replica")
    } else if !prefix_caching {
        Some("prefix caching is off")
    } else if only_tier_hits {
        Some("connector-only prefix hits serve every hit through the tier")
    } else {
        None
    }
}

/// One replica's peer copies of one step, covered by one fence per device of
/// the replica. Until every fence is done the destination pages are pending
/// ([`pool::peer`]) and the source pages read-pinned.
struct PeerFence {
    replica: usize,
    fences: Vec<Box<dyn DeviceFence>>,
    dsts: Vec<(pool::LeafId, pool::LittleId)>,
    srcs: Vec<(PeerPage, pool::LeafId)>,
}

/// The asynchronous device-to-host copies of completed sparse pages: a side
/// copy engine opened on every device's arena, and the pinned host region's
/// numbering.
struct MirrorCopier {
    engine: Box<dyn PeerCopyEngine>,
    host_addr: u64,
    page_bytes: u64,
}

/// One poll's sparse mirror copies out on `engine` for a replica, waiting for
/// their shared fence.
struct MirrorFence {
    replica: usize,
    jobs: Vec<pool::sparse::MirrorJob>,
    fence: Box<dyn DeviceFence>,
}

struct Shared {
    derived: Derived,
    plan: pool::Plan,
    layout: ArenaLayout,
    bindings: Vec<LeafDeviceBinding>,
    names: Vec<&'static str>,
    /// Sizes the attention dispatch records; `None` builds none.
    attention: Option<AttentionGeometry>,
    /// Multiprocessors on the device the split-K dispatch metadata is sized
    /// for. The engine reads it from the runtime and hands it in at
    /// construction, so every record the cache builds and every capture shape
    /// derived from the same count agree.
    sm_count: usize,
    /// Tokens a step's rows may reach past the host's cache lengths, which a
    /// feed from the step in flight advances on the device by what that step
    /// commits. Zero unless an overlapping engine arms it
    /// ([`UnifiedKvCache::set_fed_margin`]).
    fed_margin: AtomicU32,
    /// A device runtime applies every built step's page ops before its
    /// forward ([`UnifiedKvCache::require_applied_ops`]): a forward that
    /// retires with its ops still pending is a bug, not a host-only driver.
    ops_applied: AtomicBool,
    /// Per replica, its engine's [`Engine::compaction_flag`]: whether
    /// compaction has work this step, read without `core`'s lock on the
    /// scheduler's fast path ([`UnifiedKvCache::compaction_pending`]).
    compaction: Vec<Arc<AtomicBool>>,
    core: Mutex<Core>,
    /// Lookup tables of built steps, for later steps to write over
    /// ([`UnifiedKvCache::build_steps`]). Never locked with `core` held.
    step_reuse: Mutex<StepReuse>,
    /// Set once by [`UnifiedKvCache::allocate`]; taken only by
    /// [`UnifiedKvCache::release_arena`], whose contract is that no borrow of
    /// it is alive then or taken afterwards.
    arena: UnsafeCell<OnceLock<Arena>>,
    /// The plan a stand-in cache ([`UnifiedKvCache::stand_in`]) holds one
    /// huge page of: the geometry the real cache keeps when it is sized.
    /// `None` for a real cache.
    stands_in_for: Option<pool::Plan>,
    /// Whether the arena is a reservation whose views span the reference
    /// plan's extent (`stands_in_for`'s, or the stand-in's this cache was
    /// sized in place from) while pages back only `layout.pool_bytes`
    /// ([`UnifiedKvCache::growable_stand_in_from_layout`]).
    reserved: bool,
    /// Whether sizing this stand-in cuts `max_seq_len` to what the pool
    /// holds rather than refusing ([`UnifiedKvCache::stand_in_from_layout`]).
    fits_length: bool,
}

// SAFETY: see `Arena`; the only non-`Sync` field is the tensor handles in
// the arena cell, which are immutable after `allocate` until
// `release_arena`, whose caller guarantees nothing borrows them.
unsafe impl Sync for Shared {}

/// The unified KV cache of one engine: one pool engine per DP replica over
/// one arena allocation per device.
#[derive(Clone)]
pub struct UnifiedKvCache {
    shared: Arc<Shared>,
}

/// Pages detached from a released request; dropping the last clone frees them
/// under the manager's lock (design 3.14).
struct LeaseGuard {
    shared: Weak<Shared>,
    replica: usize,
    lease: LeaseId,
    pages: u64,
}

impl KvLeaseHandle for LeaseGuard {
    fn pages(&self) -> u64 {
        self.pages
    }
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.upgrade() {
            let mut core = shared.core.lock().expect("kv core lock");
            core.engines[self.replica].drop_lease(self.lease);
        }
    }
}

fn derive_for(config: &Config, model: &ModelParams) -> Result<Derived, KvError> {
    let force_pad = std::env::var("MACH_KV_JENGA_FORCE_PAD").map_or(Ok(0), |v| {
        pool::geometry::parse_force_pad(&v).ok_or_else(|| {
            KvError::Geometry(format!(
                "MACH_KV_JENGA_FORCE_PAD={v:?} is not a leaf bitmask (decimal or 0x hex)"
            ))
        })
    })?;
    Ok(Derived {
        bounds: pool::geometry::SearchBounds {
            max_padding_fraction: config.kv_jenga_max_padding_fraction,
            force_pad,
            ..Default::default()
        },
        ..derive(&DeriveInput::for_config(config, model))?
    })
}

impl UnifiedKvCache {
    /// A stand-in for the cache this run serves with, built before memory is
    /// measured: the geometry [`Self::new`] would plan for
    /// `reference_pool_bytes` (what the devices offer before anything is
    /// claimed), cut to the leaves' pinned huge pages. It admits nothing;
    /// every warmup row reads and writes the null page ([`Self::null_step_for`]), so any
    /// batch and context length fits. [`Self::sized`] then builds the real
    /// cache at the same geometry, and [`Self::allocate_replacing`] allocates
    /// its arena next to this one's.
    ///
    /// # Errors
    /// [`KvError::Geometry`] when the spec or the planner refuses, including
    /// when one maximum-length request cannot fit the whole offer.
    pub fn stand_in(
        config: &Config,
        model: &ModelParams,
        reference_pool_bytes: u64,
        sm_count: usize,
    ) -> Result<Self, KvError> {
        let derived = derive_for(config, model)?;
        let attention = attention_geometry(model, derived.n_devices);
        Self::stand_in_for(
            derived,
            attention,
            reference_pool_bytes,
            sm_count,
            false,
            false,
        )
    }

    /// [`Self::stand_in`] for an arena that grows in place, as
    /// [`Self::growable_stand_in_from_layout`] builds one over a layout.
    ///
    /// # Errors
    /// As [`Self::stand_in`].
    pub fn growable_stand_in(
        config: &Config,
        model: &ModelParams,
        reference_pool_bytes: u64,
        sm_count: usize,
    ) -> Result<Self, KvError> {
        let derived = derive_for(config, model)?;
        let attention = attention_geometry(model, derived.n_devices);
        Self::stand_in_for(
            derived,
            attention,
            reference_pool_bytes,
            sm_count,
            true,
            false,
        )
    }

    /// [`Self::stand_in`] over a pipeline artifact's KV layout, as
    /// [`Self::from_layout`] builds the cache it stands in for, except that a
    /// maximum-length request too long for the pool cuts `max_seq_len`
    /// ([`pool::Plan::fit_max_seq_len`]), here and when the stand-in is
    /// sized, instead of refusing.
    ///
    /// # Errors
    /// As [`Self::from_layout`], and when the whole offer holds not even one
    /// page per leaf.
    pub fn stand_in_from_layout(
        layout: &KVCacheLayout,
        bounds: &LayoutBounds,
        reference_pool_bytes: u64,
        sm_count: usize,
    ) -> Result<Self, KvError> {
        let (derived, attention) = derive_layout(layout, bounds)?;
        Self::stand_in_for(
            derived,
            attention,
            reference_pool_bytes,
            sm_count,
            false,
            true,
        )
    }

    /// [`Self::stand_in_from_layout`] for an arena that grows in place: its
    /// views span the whole reference plan from the start, and
    /// [`Self::allocate_growable`] backs only the pinned huge pages, the bytes
    /// the stand-in's warmups touch. Graphs can
    /// then be captured against the final addresses before the pool is sized,
    /// and [`Self::sized_in_place`] backs the sized pool under the same views.
    ///
    /// # Errors
    /// As [`Self::stand_in_from_layout`].
    pub fn growable_stand_in_from_layout(
        layout: &KVCacheLayout,
        bounds: &LayoutBounds,
        reference_pool_bytes: u64,
        sm_count: usize,
    ) -> Result<Self, KvError> {
        let (derived, attention) = derive_layout(layout, bounds)?;
        Self::stand_in_for(
            derived,
            attention,
            reference_pool_bytes,
            sm_count,
            true,
            true,
        )
    }

    /// The cache at exactly the block counts and lookup widths a graph's
    /// layouts pin ([`fixed_plan`]). The graph takes no other size, so
    /// nothing is planned from a budget.
    ///
    /// # Errors
    /// As [`Self::from_layout`], or when the fixed counts disagree with the
    /// layout or the context bound.
    pub fn from_layout_fixed(
        layout: &KVCacheLayout,
        bounds: &LayoutBounds,
        fixed: &FixedKv,
        sm_count: usize,
    ) -> Result<Self, KvError> {
        let (derived, attention) = derive_layout(layout, bounds)?;
        let plan = fixed_plan(&derived, bounds, fixed)?;
        let pool_bytes = plan.pool_bytes().unwrap_or(0);
        Self::from_plan(derived, Some(attention), plan, pool_bytes, sm_count)
    }

    fn stand_in_for(
        derived: Derived,
        attention: AttentionGeometry,
        reference_pool_bytes: u64,
        sm_count: usize,
        reserved: bool,
        fits_length: bool,
    ) -> Result<Self, KvError> {
        let plan = if fits_length {
            pool::geometry::plan_fitting_max_seq_len
        } else {
            pool::geometry::plan_with_bounds
        };
        let full = plan(&derived.spec, reference_pool_bytes, None, &derived.bounds)
            .map_err(|e| KvError::Geometry(e.to_string()))?;
        let mut cache = Self::from_plan_with_extent(
            derived,
            Some(attention),
            full.truncated(u32::try_from(full.leaves.len()).expect("leaf count fits u32")),
            reserved.then_some(&full),
            reference_pool_bytes,
            sm_count,
        )?;
        let shared =
            Arc::get_mut(&mut cache.shared).expect("a cache just built has no other handle");
        shared.stands_in_for = Some(full);
        shared.reserved = reserved;
        shared.fits_length = fits_length;
        Ok(cache)
    }

    /// Widens every later step's length bounds (`MaxCacheLength`, the
    /// dispatch and MLA partition records, the mixed-step split record) by
    /// `margin` tokens: the most a step in flight commits that the host has
    /// not counted, `k + 1` under speculative decoding. A bound is an upper
    /// bound, so a step that is not fed only pays for the slack.
    pub fn set_fed_margin(&self, margin: u32) {
        self.shared.fed_margin.store(margin, Ordering::Relaxed);
    }

    /// Declare that a device runtime launches this cache's steps and applies
    /// their page ops before each forward. From then on a forward that retires
    /// with ops built for it still pending panics in debug builds. Without it
    /// (a host-only scheduler, simulator or test) nothing runs the ops, so a
    /// retire drops its forward's pending ops instead of keeping them.
    pub fn require_applied_ops(&self) {
        self.shared.ops_applied.store(true, Ordering::Relaxed);
    }

    /// The margin [`Self::set_fed_margin`] set, `0` when no step is fed.
    #[must_use]
    pub fn fed_margin(&self) -> u32 {
        self.shared.fed_margin.load(Ordering::Relaxed)
    }

    /// Whether this is a stand-in ([`Self::stand_in`]): it holds the pinned
    /// huge pages and admits nothing.
    #[must_use]
    pub fn is_stand_in(&self) -> bool {
        self.shared.stands_in_for.is_some()
    }

    /// The cache a stand-in stood in for, sized for `pool_bytes`: the same
    /// huge page and leaf strides, with as many huge pages as `pool_bytes`
    /// holds (never more than the stand-in's reference planned), and the boot
    /// check that one maximum-length request fits.
    ///
    /// # Errors
    /// [`KvError::Geometry`] when this is not a stand-in or the boot check
    /// fails at that size.
    pub fn sized(&self, config: &Config, pool_bytes: u64) -> Result<Self, KvError> {
        let cache = self.sized_for(pool_bytes)?;
        cache.configure_cross_replica_prefix_copy(config.enable_dp_cross_replica_prefix_copy);
        Ok(cache)
    }

    /// [`Self::sized`] for a stand-in with no registry config, such as one
    /// [`Self::stand_in_from_layout`] built: cross-replica prefix copies stay
    /// as [`Self::from_layout`] leaves them.
    ///
    /// # Errors
    /// As [`Self::sized`].
    pub fn sized_for(&self, pool_bytes: u64) -> Result<Self, KvError> {
        let plan = self.sized_plan(pool_bytes)?;
        let derived = self.shared.derived.clone();
        Self::from_plan(
            derived,
            self.shared.attention.clone(),
            plan,
            pool_bytes,
            self.shared.sm_count,
        )
    }

    /// The plan of the cache this stand-in stood in for, cut to the huge
    /// pages `pool_bytes` holds, and its `max_seq_len` to what they hold
    /// when the stand-in fits the length: what [`Self::sized_for`] and
    /// [`Self::sized_in_place`] size to.
    fn sized_plan(&self, pool_bytes: u64) -> Result<pool::Plan, KvError> {
        let full =
            self.shared.stands_in_for.as_ref().ok_or_else(|| {
                KvError::Geometry("only a stand-in KV cache can be sized".to_owned())
            })?;
        let huge = full.layout.as_ref().map_or(0, |l| l.huge_bytes).max(1);
        let huge_pages = u32::try_from(pool_bytes / huge)
            .unwrap_or(u32::MAX)
            .min(full.huge_pages);
        let plan = full.truncated(huge_pages);
        let plan = if self.shared.fits_length {
            plan.fit_max_seq_len()
        } else {
            plan
        };
        pool::geometry::boot_checks(&plan, "sized plan")
            .map_err(|e| KvError::Geometry(e.to_string()))?;
        Ok(plan)
    }

    /// Whether the arena is a reservation that grows in place
    /// ([`Self::growable_stand_in_from_layout`], [`Self::sized_in_place`]).
    #[must_use]
    pub fn is_growable(&self) -> bool {
        self.shared.reserved
    }

    /// The smallest pool a stand-in sizes to at its full `max_seq_len`: the
    /// huge pages one maximum-length request needs, the boot check
    /// [`Self::sized`] runs. Below it, a stand-in that fits the length cuts
    /// `max_seq_len`; any other refuses. `None` for a cache that is not a
    /// stand-in.
    #[must_use]
    pub fn min_pool_bytes(&self) -> Option<u64> {
        let full = self.shared.stands_in_for.as_ref()?;
        let huge = full.layout.as_ref().map_or(0, |l| l.huge_bytes);
        if full.leaves.is_empty() {
            return Some(0);
        }
        let needed =
            pool::accounting::huge_pages_needed(full, &pool::accounting::max_request_demand(full));
        Some(needed.saturating_mul(huge))
    }

    /// The cache a reserved stand-in stood in for, sized for `pool_bytes` as
    /// [`Self::sized_for`] sizes it, under the stand-in's own arena: the same
    /// views at the same addresses, with pages now backing the sized pool
    /// (zeroed past what the stand-in held). Whatever was wired or captured
    /// against the stand-in's views reads the sized pool from here on, with
    /// nothing rewired. The stand-in keeps no arena afterwards; the fed margin
    /// carries over. `peer_copy` configures cross-replica prefix copies, as
    /// [`Self::configure_cross_replica_prefix_copy`] does.
    ///
    /// # Errors
    /// [`KvError::Geometry`] when this is not a reserved stand-in or the boot
    /// check fails at that size, [`KvError::Device`] when the devices cannot
    /// back the pool (the stand-in then keeps its arena).
    ///
    /// # Safety
    /// As [`Self::release_arena`] for the stand-in: no reference into its
    /// arena may be alive on any handle (views wired into input maps hold
    /// their own references and stay valid), and nothing may be in flight.
    pub unsafe fn sized_in_place(
        &self,
        rt: &mut dyn RuntimeBridge,
        pool_bytes: u64,
        peer_copy: bool,
    ) -> Result<Self, KvError> {
        if !self.shared.reserved {
            return Err(KvError::Geometry(
                "only a reserved stand-in KV cache is sized in place".to_owned(),
            ));
        }
        let plan = self.sized_plan(pool_bytes)?;
        let full = self
            .shared
            .stands_in_for
            .as_ref()
            .expect("sized_plan checked");
        let mut sized = Self::from_plan_with_extent(
            self.shared.derived.clone(),
            self.shared.attention.clone(),
            plan,
            Some(full),
            pool_bytes,
            self.shared.sm_count,
        )?;
        let shared =
            Arc::get_mut(&mut sized.shared).expect("a cache just built has no other handle");
        shared.reserved = true;
        shared
            .fed_margin
            .store(self.fed_margin(), Ordering::Relaxed);
        if self.shared.ops_applied.load(Ordering::Relaxed) {
            shared.ops_applied.store(true, Ordering::Relaxed);
        }
        if sized.shared.layout.leaves != self.shared.layout.leaves
            || sized.shared.bindings != self.shared.bindings
        {
            return Err(KvError::Device(
                "the sized KV cache does not view the stand-in's arena the same way".to_owned(),
            ));
        }
        self.arena().commit(rt, sized.shared.layout.pool_bytes)?;
        // SAFETY: the caller's contract is `release_arena`'s; the arena moves
        // whole, so every device address and view handle stays as it was.
        let arena = unsafe { (*self.shared.arena.get()).take() }
            .expect("a reserved stand-in is allocated before it is sized");
        assert!(
            sized.arena_cell().set(arena).is_ok(),
            "a cache just built has no arena"
        );
        // Before the copier attaches, which takes a side-stream copy engine
        // only while copies are on.
        sized.configure_cross_replica_prefix_copy(peer_copy);
        sized.attach_copier(rt);
        Ok(sized)
    }

    /// Allocates this cache's arena next to `stand_in`'s, for a cache sized
    /// from it ([`Self::sized`]): the two must lay out the same leaves on the
    /// same devices. Whatever the executor wired from the stand-in still reads
    /// the stand-in's arena until it is rewired; the stand-in's arena is
    /// released afterwards ([`Self::release_arena`]).
    ///
    /// # Errors
    /// [`KvError::Device`] when the layouts differ or the arena cannot be laid
    /// out.
    pub fn allocate_replacing(
        &self,
        rt: &mut dyn RuntimeBridge,
        stand_in: &Self,
    ) -> Result<(), KvError> {
        if self.shared.names != stand_in.shared.names
            || self.shared.derived.n_devices != stand_in.shared.derived.n_devices
        {
            return Err(KvError::Device(
                "the sized KV cache does not lay out the stand-in's leaves".to_owned(),
            ));
        }
        self.allocate(rt)
    }

    /// Frees this cache's arena: its tensor and every leaf view, on every
    /// device. A stand-in's, once every input that was wired from it has been
    /// rewired to the cache sized from it. Using the arena afterwards panics.
    ///
    /// # Safety
    /// No reference into this cache's arena may be alive, on this handle or
    /// any clone of it ([`Self::leaf_view`], [`Self::arena_tensor`] and
    /// whatever borrows them), and the device must no longer read it: nothing
    /// in flight, and no input map or captured graph still wired to a view.
    pub unsafe fn release_arena(&self) {
        // SAFETY: the caller guarantees no borrow of the cell's contents is
        // alive, so this is the only access.
        drop(unsafe { (*self.shared.arena.get()).take() });
    }

    /// Build the cache for a run: derive the spec from the registry's
    /// declarations, plan the geometry for `pool_bytes` (`N + M * H`, from
    /// [`engine_core::memory_budget`]) and create one engine per DP replica.
    /// `sm_count` is the device's multiprocessor count
    /// ([`RuntimeBridge::gpu_sm_count`]), which sizes the split-K dispatch
    /// records.
    ///
    /// # Errors
    /// [`KvError::Geometry`] when the spec or the planner refuses.
    pub fn new(
        config: &Config,
        model: &ModelParams,
        pool_bytes: u64,
        sm_count: usize,
    ) -> Result<Self, KvError> {
        let derived = derive_for(config, model)?;
        let attention = attention_geometry(model, derived.n_devices);
        let cache = Self::from_derived(derived, Some(attention), pool_bytes, sm_count)?;
        cache.configure_cross_replica_prefix_copy(config.enable_dp_cross_replica_prefix_copy);
        Ok(cache)
    }

    /// Applies the cross-replica prefix copy flag
    /// (`--enable-dp-cross-replica-prefix-copy`), and logs once whether a DP
    /// engine copies.
    pub fn configure_cross_replica_prefix_copy(&self, on: bool) {
        let cache = self;
        cache.set_cross_replica_prefix_copy(on);
        let replicas = cache.replicas();
        if replicas > 1 {
            match peer_copy_off_reason(
                on,
                replicas,
                cache.shared.plan.prefix_caching,
                EngineConfig::from_env().only_tier_hits,
            ) {
                None => tracing::info!(
                    replicas,
                    "cross-replica prefix copy: on; a prefix page a peer replica holds is \
                     copied GPU to GPU, for admissions and disaggregated imports (an import \
                     reuses no prefix in a pool with recurrent leaves)"
                ),
                Some(why) => tracing::info!("cross-replica prefix copy: off, {why}"),
            }
        }
    }

    /// Turn cross-replica prefix copies on or off (the flag; on by default).
    /// A no-op effect unless there is more than one replica and prefix caching,
    /// and always off in the connector-only hit mode: a device-resident page
    /// serves no hit there, so placement, first-chunk sizing and the probe
    /// would otherwise price a hit the admission cannot take.
    pub fn set_cross_replica_prefix_copy(&self, on: bool) {
        let mut core = self.core();
        core.peer_copy = on && !core.engines[0].config().only_tier_hits;
    }

    /// Whether to take a side-stream copy engine at [`Self::allocate`]
    /// (on by default); call before it. Off keeps every copy on the compute
    /// stream, for tests of that path.
    pub fn set_cross_replica_copy_side_stream(&self, on: bool) {
        self.core().peer_side_wanted = on;
    }

    /// Whether admissions' peer copies run on a side-stream copy engine.
    #[must_use]
    pub fn cross_replica_copy_side_stream(&self) -> bool {
        self.core().copier.is_some()
    }

    fn peer_active(&self, core: &Core) -> bool {
        peer_copy_active(
            core.peer_copy,
            core.engines.len(),
            self.shared.plan.prefix_caching,
        )
    }

    /// Whether admission probes the peer replicas for prefix pages.
    #[must_use]
    pub fn cross_replica_prefix_copy_active(&self) -> bool {
        self.peer_active(&self.core())
    }

    /// The chained page keys a prompt's hit may cover, hashed on `replica`.
    fn admit_keys(
        &self,
        core: &Core,
        replica: usize,
        tokens: &[u32],
        media: &[MediaHashSpan],
    ) -> Vec<page_hash::PageKey> {
        let page = self.shared.plan.page_size as usize;
        let cap = u32::try_from(tokens.len().saturating_sub(1) / page).unwrap_or(u32::MAX);
        core.engines[replica].chain_keys(tokens, media, cap)
    }

    /// Whether any graph-read leaf's pages sit at a stride past its data
    /// (padded).
    #[must_use]
    pub fn pads(&self) -> bool {
        pads_graph_leaves(&self.shared.plan)
    }

    /// Build from an already derived spec (`attention` sizes the attention
    /// dispatch records for `sm_count` multiprocessors; `None` skips them).
    ///
    /// # Errors
    /// [`KvError::Geometry`] when the planner refuses.
    pub fn from_derived(
        derived: Derived,
        attention: Option<AttentionGeometry>,
        pool_bytes: u64,
        sm_count: usize,
    ) -> Result<Self, KvError> {
        let plan =
            pool::geometry::plan_with_bounds(&derived.spec, pool_bytes, None, &derived.bounds)
                .map_err(|e| KvError::Geometry(e.to_string()))?;
        Self::from_plan(derived, attention, plan, pool_bytes, sm_count)
    }

    /// Build the cache over a pipeline artifact's KV layout, whatever kinds
    /// of cache it holds: each leaf as the layout records and lays it out,
    /// planned for `pool_bytes`. `sm_count` is as for [`Self::new`].
    ///
    /// # Errors
    /// [`KvError::Geometry`] when the layout records a cache the engine does
    /// not lay out yet, or the spec or the planner refuses.
    pub fn from_layout(
        layout: &KVCacheLayout,
        bounds: &LayoutBounds,
        pool_bytes: u64,
        sm_count: usize,
    ) -> Result<Self, KvError> {
        let (derived, attention) = derive_layout(layout, bounds)?;
        Self::from_derived(derived, Some(attention), pool_bytes, sm_count)
    }

    /// A pipeline stage's cache (design 3.15, "stage mode"): the stage plans
    /// its geometry for `pool_bytes` at the huge page `huge_bytes` the
    /// agreement gave it (its own LCM, or a multiple of it when a leaf only
    /// some stages hold needs one), then builds its arena and views at
    /// exactly the `huge_pages` every stage agreed on. The coordinator owns
    /// page ids and admission, so a stage never calls `admit`; it only binds
    /// views and renders the step inputs it is sent. `sm_count` is as for
    /// [`Self::new`].
    ///
    /// # Errors
    /// [`KvError::Geometry`] when the planner refuses, or `huge_pages` is
    /// above this stage's `M` at that `H` or fails the boot checks at that
    /// `M`.
    pub fn new_agreed(
        config: &Config,
        model: &ModelParams,
        pool_bytes: u64,
        huge_bytes: Option<u64>,
        huge_pages: u32,
        sm_count: usize,
    ) -> Result<Self, KvError> {
        let derived = derive_for(config, model)?;
        let plan = pool::geometry::plan_with_bounds(
            &derived.spec,
            pool_bytes,
            huge_bytes,
            &derived.bounds,
        )
        .and_then(|own| own.with_agreed_huge_pages(huge_pages))
        .map_err(|e| KvError::Geometry(e.to_string()))?;
        let attention = attention_geometry(model, derived.n_devices);
        let cache = Self::from_plan(derived, Some(attention), plan, pool_bytes, sm_count)?;
        cache.set_cross_replica_prefix_copy(config.enable_dp_cross_replica_prefix_copy);
        Ok(cache)
    }

    /// The cache of a pipeline stage's KV `layout`, laid out as
    /// [`Self::from_layout`] lays out a complete engine's, but planned at the
    /// huge page of `huge_bytes` the stages agreed on and holding exactly the
    /// agreed `huge_pages`.
    ///
    /// # Errors
    /// [`KvError::Geometry`] when the layout does not derive, or the plan
    /// cannot hold the agreed huge pages.
    pub fn from_layout_agreed(
        layout: &KVCacheLayout,
        bounds: &LayoutBounds,
        pool_bytes: u64,
        huge_bytes: u64,
        huge_pages: u32,
        sm_count: usize,
    ) -> Result<Self, KvError> {
        let (derived, attention) = derive_layout(layout, bounds)?;
        let plan = pool::geometry::plan_with_bounds(
            &derived.spec,
            pool_bytes,
            Some(huge_bytes),
            &derived.bounds,
        )
        .and_then(|own| own.with_agreed_huge_pages(huge_pages))
        .map_err(|e| KvError::Geometry(e.to_string()))?;
        Self::from_plan(derived, Some(attention), plan, pool_bytes, sm_count)
    }

    /// Build over an already planned (possibly agreed-and-truncated) plan
    /// made for a budget of `budget_bytes` (MAX's `B`). `sm_count` is as for
    /// [`Self::new`].
    ///
    /// # Errors
    /// [`KvError::Geometry`] when the arena layout refuses the plan.
    pub fn from_plan(
        derived: Derived,
        attention: Option<AttentionGeometry>,
        plan: pool::Plan,
        budget_bytes: u64,
        sm_count: usize,
    ) -> Result<Self, KvError> {
        Self::from_plan_with_extent(derived, attention, plan, None, budget_bytes, sm_count)
    }

    /// [`Self::from_plan`] whose arena views span `extent`, a plan of the same
    /// geometry with at least as many huge pages, while the pool holds
    /// `plan`'s: the layout's leaf ranges, the bindings and every view are
    /// `extent`'s, and its `huge_pages` and `pool_bytes` are `plan`'s, the
    /// bytes pages must back. `None` is `plan` itself.
    fn from_plan_with_extent(
        derived: Derived,
        attention: Option<AttentionGeometry>,
        plan: pool::Plan,
        extent: Option<&pool::Plan>,
        budget_bytes: u64,
        sm_count: usize,
    ) -> Result<Self, KvError> {
        let layout = match extent {
            None => ArenaLayout::new(&plan)?,
            Some(extent) => {
                let mut layout = ArenaLayout::new(extent)?;
                layout.huge_pages = plan.huge_pages;
                layout.pool_bytes = plan
                    .pool_bytes()
                    .ok_or_else(|| KvError::Geometry("the plan has no pool size".to_owned()))?;
                layout
            }
        };
        if let Some(l) = plan.layout.as_ref()
            && pool::geometry::stranding_exceeds(plan.leaves.len(), l.huge_bytes, budget_bytes)
        {
            let (culprit, prime_power) = pool::geometry::lcm_culprit(&derived.spec);
            // A padded huge page is not the LCM, so no leaf's prime power is to blame.
            let cause = if pads_graph_leaves(&plan) {
                "a padded huge page the planner chose".to_owned()
            } else {
                format!("leaf {culprit} contributes the largest prime power to the LCM")
            };
            tracing::warn!(
                huge_bytes = l.huge_bytes,
                huge_pages = plan.huge_pages,
                culprit,
                prime_power,
                "one pinned huge page per leaf strands over {:.0}% of the \
                 budget; {cause} (see --kv-jenga-max-padding-fraction)",
                pool::geometry::STRANDING_WARN_FRACTION * 100.0
            );
        }
        let bindings = bindings(extent.unwrap_or(&plan), &derived, &layout);
        let names = plan.leaves.iter().map(|l| l.name).collect();
        let cfg = EngineConfig::from_env();
        if cfg.only_tier_hits {
            tracing::info!(
                env = "MODULAR_ONLY_USE_KV_CONNECTOR_LAST_LEVEL_CACHE",
                "connector-only prefix hits: a device-resident page serves no hit, \
                 so every prefix hit comes through the attached tier"
            );
        }
        let replicas = derived.replicas;
        let engines: Vec<Engine> = (0..replicas)
            .map(|_| Engine::new(plan.clone(), cfg.clone()))
            .collect();
        let compaction = engines.iter().map(Engine::compaction_flag).collect();
        Ok(Self {
            shared: Arc::new(Shared {
                derived,
                plan,
                layout,
                bindings,
                names,
                attention,
                sm_count,
                core: Mutex::new(Core {
                    engines,
                    pending_ops: (0..replicas).map(|_| VecDeque::new()).collect(),
                    replica_of: HashMap::new(),
                    backend: None,
                    tier_lookup_bound: 0,
                    tier_lookup_events: [0; 3],
                    peer_writeback: true,
                    transfer: None,
                    tier_saved_bytes: 0,
                    pending_save_bytes: HashMap::new(),
                    tier_loaded_bytes: 0,
                    started: Instant::now(),
                    import_origins: HashMap::new(),
                    touch_sources: HashMap::new(),
                    grow_path_calls: 0,
                    fences: Vec::new(),
                    peer_pages_copied: 0,
                    peer_bytes_copied: 0,
                    peer_copy: !cfg.only_tier_hits,
                    peer_side_wanted: true,
                    copier: None,
                    peer_side_batches: 0,
                    sparse_reclaims: vec![(0, 0); replicas],
                    mirror: None,
                    mirror_fences: Vec::new(),
                    sparse_mirror_bytes: vec![0; replicas],
                }),
                step_reuse: Mutex::new(StepReuse::default()),
                arena: UnsafeCell::new(OnceLock::new()),
                fed_margin: AtomicU32::new(0),
                ops_applied: AtomicBool::new(false),
                compaction,
                stands_in_for: None,
                reserved: false,
                fits_length: false,
            }),
        })
    }

    fn core(&self) -> MutexGuard<'_, Core> {
        self.shared.core.lock().expect("kv core lock")
    }

    /// The planner's output, shared by every replica.
    #[must_use]
    pub fn plan(&self) -> &pool::Plan {
        &self.shared.plan
    }

    /// The tokens a prefix hit replays below itself to rebuild the
    /// request-private window leaves (`PlanLeaf::private_pages`), or
    /// `None` when every leaf shares its pages.
    #[must_use]
    pub fn prefix_replay_window(&self) -> Option<usize> {
        (self.plan().leaves.iter())
            .filter(|leaf| leaf.class.private_pages())
            .filter_map(|leaf| match leaf.class.kind() {
                LeafKind::Window { tokens } => Some(tokens as usize),
                _ => None,
            })
            .max()
    }

    /// The derived spec and device bindings.
    #[must_use]
    pub fn derived(&self) -> &Derived {
        &self.shared.derived
    }

    /// The graph inputs the cache feeds, in the order MAX's KV manager hands
    /// them over; empty for a registry model's cache, whose executors bind
    /// their own.
    #[must_use]
    pub fn inputs(&self) -> &[KvInput] {
        &self.shared.derived.inputs
    }

    /// Where each of [`Self::inputs`] comes from.
    #[must_use]
    pub fn input_sources(&self) -> &[InputSource] {
        &self.shared.derived.input_sources
    }

    /// The arena byte layout (the ranges a fabric registers, arena first).
    #[must_use]
    pub fn arena_layout(&self) -> &ArenaLayout {
        &self.shared.layout
    }

    /// The attention geometry the dispatch records are sized from, if any.
    #[must_use]
    pub fn attention(&self) -> Option<&AttentionGeometry> {
        self.shared.attention.as_ref()
    }

    /// Sizes the dispatch of every group the artifact describes from the
    /// attention kernels, through `resolver`, in place of the engine's own
    /// rules. For a cache just built, before anything shares it.
    ///
    /// # Errors
    /// The kernels' message for a described group they refuse.
    ///
    /// # Panics
    /// If the cache already has another handle.
    pub fn set_attn_dispatch_resolver(
        &mut self,
        resolver: Arc<dyn AttnDispatchResolver>,
    ) -> Result<(), String> {
        let shared =
            Arc::get_mut(&mut self.shared).expect("a cache just built has no other handle");
        match shared.attention.as_mut() {
            Some(attention) => attention.kernel.set_resolver(resolver),
            None => Ok(()),
        }
    }

    /// DP replicas, each with its own pool.
    #[must_use]
    pub fn replicas(&self) -> usize {
        self.shared.derived.replicas
    }

    /// The lookup-table width every paged leaf of every step shares
    /// (`ceil8(max_pages_per_seq) + 16`), fixed by the pool plan.
    #[must_use]
    pub fn lut_width(&self) -> u32 {
        self.with_engine(0, |e| e.lut_width())
    }

    /// The per-leaf attention dispatch records for a batch of `batch_size`
    /// rows whose `[q_max_seq_len, max_cache_valid_len]` is `max_lengths`, as
    /// [`KvStepInputs::per_group_dispatch`] carries them. Empty for a cache
    /// built without a model (the opaque test constructor).
    ///
    /// The split-K fan-out depends on the batch size, so an executor that
    /// grows a batch with inert padding rows re-derives the records here.
    #[must_use]
    pub fn dispatch_at_batch_size(
        &self,
        max_lengths: [u32; 2],
        batch_size: usize,
    ) -> SmallVec<[DispatchRecord; 8]> {
        // Re-derived for capture and the spec executors, which run without a
        // split.
        self.shared
            .attention
            .as_ref()
            .map_or_else(SmallVec::new, |attention| {
                step::dispatch_records(
                    &self.shared.plan,
                    attention,
                    self.shared.sm_count,
                    batch_size,
                    max_lengths,
                    None,
                )
            })
    }

    /// The row records of `rows` — each pair `(query_len, cache_len)` — at
    /// `decode_width`, for a forward whose rows differ from the step's.
    #[must_use]
    pub fn row_records(&self, rows: &[(u32, u32)], decode_width: u32) -> step::RowRecords {
        step::row_records(
            rows.len(),
            |row| rows[row],
            decode_width,
            &self.shared.plan,
            self.shared.attention.as_ref(),
            self.shared.sm_count,
            engine_core::mixed_step_split::enabled(),
            self.fed_margin(),
            None,
        )
    }

    /// The row records `rows` rows of `query_width` queries each stage when
    /// every one of them holds a `cache_bound`-token prefix: the records of a
    /// shape, from its characteristics rather than from the rows of any one
    /// batch.
    ///
    /// `cache_bound` is the prefix the rows already hold, so the row's own
    /// `query_width` queries are counted on top of it, as are the drafts a
    /// speculative step writes past them (read out of the cache's own
    /// geometry, as MAX's `cache_valid_length_for_context` counts them).
    #[must_use]
    pub fn aligned_row_records(
        &self,
        rows: usize,
        query_width: u32,
        cache_bound: u32,
    ) -> step::RowRecords {
        step::row_records(
            rows,
            |_| (query_width, cache_bound),
            query_width,
            &self.shared.plan,
            self.shared.attention.as_ref(),
            self.shared.sm_count,
            engine_core::mixed_step_split::enabled(),
            self.fed_margin(),
            None,
        )
    }

    /// The records of `rows` — each `(query_len, cache_len)` — for a step
    /// that binds no mixed-step split and writes no drafts past its rows,
    /// with no fed margin: a pipeline stage's step, whose rows already carry
    /// their drafts as queries and whose launch is the unsplit one.
    #[must_use]
    pub fn unsplit_row_records(&self, rows: &[(u32, u32)]) -> step::RowRecords {
        let undrafted;
        let attention = match self.shared.attention.as_ref() {
            Some(attention) if attention.drafts.is_some() => {
                undrafted = AttentionGeometry {
                    drafts: None,
                    ..attention.clone()
                };
                Some(&undrafted)
            }
            attention => attention,
        };
        let decode_width = rows
            .iter()
            .map(|&(query_len, _)| query_len)
            .max()
            .unwrap_or(1);
        step::row_records(
            rows.len(),
            |row| rows[row],
            decode_width,
            &self.shared.plan,
            attention,
            self.shared.sm_count,
            false,
            0,
            None,
        )
    }

    /// The `[q_max, max_cache_valid_len]` of `rows` — each pair
    /// `(query_len, cache_len)` — with the drafts' reach and the fed
    /// margin added, without deriving dispatch records.
    #[must_use]
    pub fn row_max_lengths(&self, rows: &[(u32, u32)]) -> [u32; 2] {
        let reach = step::draft_width(self.shared.attention.as_ref()).unwrap_or(0);
        let reach_fed = reach + self.fed_margin();
        step::row_max_lengths(rows.len(), |row| rows[row], reach_fed)
    }

    /// Multiprocessors on the device the split-K dispatch records are sized
    /// for: what the cache was built with.
    #[must_use]
    pub fn sm_count(&self) -> usize {
        self.shared.sm_count
    }

    /// Whether `id` is admitted (seated) in some replica pool.
    #[must_use]
    pub fn holds(&self, id: RequestId) -> bool {
        self.core().replica_of.contains_key(&id.0)
    }

    /// The prompt tokens a seated import reuses from its replica's prefix
    /// cache rather than reads, as [`Self::start_import`] returned them;
    /// the transfer writes slots from `import_reused_tokens / page` on. 0 for
    /// an unknown request.
    #[must_use]
    pub fn import_reused_tokens(&self, id: RequestId) -> u32 {
        let core = self.core();
        Self::reused_tokens(&core, self.shared.plan.page_size, id)
    }

    fn reused_tokens(core: &Core, page: u32, id: RequestId) -> u32 {
        Self::replica_of(core, id)
            .and_then(|r| core.engines[r].request(step::req(id)))
            .map_or(0, |req| req.hit_pages * page)
    }

    /// Devices of `replica`, in registration order.
    #[must_use]
    pub fn replica_devices(&self, replica: u32) -> Range<usize> {
        let per = self.shared.derived.n_devices / self.replicas();
        let r = replica as usize;
        r * per..(r + 1) * per
    }

    /// The whole arena on `device`: register it with a fabric before any leaf
    /// range (leaf ranges overlap one another).
    ///
    /// # Panics
    /// Before `allocate`.
    #[must_use]
    pub fn arena_tensor(&self, device: usize) -> &TensorHandle {
        self.arena().tensor(device)
    }

    /// Device `device`'s arena as a fabric or tier registers it: a view of
    /// the backed pool. The same bytes as [`Self::arena_tensor`], unless the
    /// cache was sized in place inside a larger reservation, whose tail is
    /// address space with nothing behind it.
    #[must_use]
    pub fn backed_arena_tensor(&self, rt: &dyn RuntimeBridge, device: usize) -> TensorHandle {
        let layout = &self.shared.layout;
        let bytes = i64::try_from(layout.pool_bytes.min(layout.total_bytes))
            .expect("an arena's bytes fit i64");
        rt.create_view(
            self.arena_tensor(device),
            &[bytes],
            engine_core::Dtype::Uint8,
        )
    }

    fn arena(&self) -> &Arena {
        self.arena_cell()
            .get()
            .expect("the KV arena is used before allocate() or after release_arena()")
    }

    fn arena_cell(&self) -> &OnceLock<Arena> {
        // SAFETY: the cell is mutated only by `release_arena`, whose caller
        // guarantees no borrow of it is alive.
        unsafe { &*self.shared.arena.get() }
    }

    /// Execute step ops on the compute stream before the forward: copies out
    /// of live pages, zeros, copies into live pages (the order the pool
    /// emitted), on every device of `replica`.
    ///
    /// Peer copies (cross-replica prefix hits) read the source replica's
    /// arena. Once they are enqueued, one fence per device of `replica` is
    /// recorded; the pins on both ends of the copies hold until
    /// [`Self::poll`] sees every fence done.
    ///
    /// Idempotent for peer copies: a copy is enqueued, fenced and released
    /// once, however many times the same step's ops are applied (an overlap
    /// launch that falls back to a synchronous one applies them again). Only a
    /// copy still pending and not yet enqueued is run; the rest of the ops are
    /// idempotent on their own.
    pub fn apply_ops(&self, rt: &mut dyn RuntimeBridge, replica: u32, ops: &[KvOp]) {
        self.apply_step_ops_inline(rt, replica, ops);
        // After the step's ops, before its forward: every step built before
        // this one is enqueued, so the copy stream's wait on the compute
        // stream orders the copies after every earlier user of their pages.
        self.issue_side_copies(Some(replica));
    }

    /// Apply, in build order, the page ops of every step built on `replica`
    /// and not applied yet ([`Self::apply_ops`]). Call it before launching any
    /// forward on the replica. The ops live here rather than on the step, so
    /// a launch applies them whatever form of the step it holds (padded to a
    /// captured shape, regrouped, or rebuilt), and a second call (an overlap
    /// launch that falls back to a synchronous one) finds nothing left.
    pub fn apply_pending_ops(&self, rt: &mut dyn RuntimeBridge, replica: u32) {
        let ops = self.take_pending_ops(replica);
        self.apply_ops(rt, replica, &ops);
    }

    /// Remove and return the page ops of every step built on `replica` and not
    /// applied yet, in build order. The caller now owes them before the next
    /// forward on the replica ([`Self::apply_ops`]).
    #[must_use]
    pub fn take_pending_ops(&self, replica: u32) -> Vec<KvOp> {
        let mut core = self.core();
        let pending = &mut core.pending_ops[replica as usize];
        let mut ops = Vec::with_capacity(pending.iter().map(|p| p.ops.len()).sum());
        for step in pending.drain(..) {
            ops.extend(step.ops);
        }
        ops
    }

    /// The page ops of every step built on `replica` and not applied yet, in
    /// build order, left in place (tests and tooling).
    #[must_use]
    pub fn pending_ops(&self, replica: u32) -> Vec<KvOp> {
        let core = self.core();
        core.pending_ops[replica as usize]
            .iter()
            .flat_map(|p| p.ops.iter().copied())
            .collect()
    }

    /// Whether a step built on any replica still owes page ops.
    #[must_use]
    pub fn has_pending_ops(&self) -> bool {
        self.core().pending_ops.iter().any(|p| !p.is_empty())
    }

    /// Forward `forward` retires on `replica`. Under a device runtime
    /// ([`Self::require_applied_ops`]) its page ops must have run: debug builds
    /// panic when any are still pending, since it read pages nobody zeroed or
    /// copied. Without one, nothing will run them, so they are dropped, and
    /// their peer copies settle as if the forward had run them.
    fn retire_pending_ops(&self, core: &mut Core, replica: usize, forward: u64) {
        let pending = &mut core.pending_ops[replica];
        if self.shared.ops_applied.load(Ordering::Relaxed) {
            debug_assert!(
                pending.iter().all(|p| p.forward != forward),
                "forward {forward} retired on replica {replica} before its page ops were \
                 applied: a launch path ran it without `apply_pending_ops`",
            );
            return;
        }
        let mut dropped: Vec<KvOp> = Vec::new();
        pending.retain(|p| {
            if p.forward != forward {
                return true;
            }
            dropped.extend_from_slice(&p.ops);
            false
        });
        self.settle_unapplied_peer_copies(core, replica, &dropped);
    }

    /// Without a device runtime, drop the page ops of every step built on
    /// `replica` and not applied yet, as [`Self::apply_pending_ops`] would
    /// have run them, settling their peer copies. For a simulator:
    /// [`Self::retire_pending_ops`] drops a forward's ops only on the replica
    /// of a row that commits it, so a replica with no committing row in that
    /// forward (none of its rows reached their commit reach) keeps them.
    pub fn drop_pending_ops_unapplied(&self, replica: u32) {
        debug_assert!(
            !self.shared.ops_applied.load(Ordering::Relaxed),
            "a device runtime applies its page ops"
        );
        let mut core = self.core();
        let ops: Vec<KvOp> = core.pending_ops[replica as usize]
            .drain(..)
            .flat_map(|p| p.ops)
            .collect();
        self.settle_unapplied_peer_copies(&mut core, replica as usize, &ops);
    }

    /// An inline peer copy pins its destination (`PEER_PENDING`) and its
    /// source (`PEER_READ`) until it is fenced. When no device runtime runs
    /// `ops`, end those pins as if the copies had run, or they would hold
    /// their pages for good. Counted as [`Self::apply_step_ops_inline`]
    /// counts the copies it runs.
    fn settle_unapplied_peer_copies(&self, core: &mut Core, replica: usize, ops: &[KvOp]) {
        let copies: Vec<(pool::LeafId, pool::LittleId)> = ops
            .iter()
            .filter_map(|op| match *op {
                KvOp::PeerCopy { leaf, dst, .. } => Some((step::leaf(leaf), pool::LittleId(dst))),
                _ => None,
            })
            .collect();
        if copies.is_empty() {
            return;
        }
        let claimed = core.engines[replica].claim_peer_copies(&copies);
        let dsts: Vec<_> = claimed.iter().map(|(l, d, _)| (*l, *d)).collect();
        core.engines[replica].peer_copies_done(&dsts);
        for &(leaf, _, src) in &claimed {
            core.engines[src.replica as usize].release_peer_read(leaf, src.id);
        }
        let per = (self.shared.derived.n_devices / self.replicas()) as u64;
        let bytes: u64 = claimed
            .iter()
            .map(|(leaf, _, _)| self.shared.derived.leaves[leaf.index()].page_bytes)
            .sum();
        core.peer_pages_copied += claimed.len() as u64;
        core.peer_bytes_copied += bytes * per;
    }

    /// Peer copies queued on any replica and not yet settled (tests and
    /// tooling).
    #[must_use]
    pub fn peer_copies_unsettled(&self) -> usize {
        self.core()
            .engines
            .iter()
            .map(Engine::peer_copies_pending)
            .sum()
    }

    fn apply_step_ops_inline(&self, rt: &mut dyn RuntimeBridge, replica: u32, ops: &[KvOp]) {
        if ops.is_empty() {
            return;
        }
        let wanted: Vec<(pool::LeafId, pool::LittleId)> = ops
            .iter()
            .filter_map(|op| match *op {
                KvOp::PeerCopy { leaf, dst, .. } => Some((step::leaf(leaf), pool::LittleId(dst))),
                _ => None,
            })
            .collect();
        let claimed = if wanted.is_empty() {
            Vec::new()
        } else {
            self.core().engines[replica as usize].claim_peer_copies(&wanted)
        };
        let runnable: Vec<KvOp>;
        let ops = if wanted.is_empty() {
            ops
        } else {
            runnable = ops
                .iter()
                .copied()
                .filter(|op| match *op {
                    KvOp::PeerCopy { leaf, dst, .. } => claimed
                        .iter()
                        .any(|(l, d, _)| *l == step::leaf(leaf) && d.0 == dst),
                    _ => true,
                })
                .collect();
            &runnable[..]
        };
        let devices = self.replica_devices(replica);
        let per = devices.len() as u64;
        self.arena().apply_ops(
            rt,
            &self.shared.plan,
            &self.shared.derived,
            devices.clone(),
            ops,
        );
        if claimed.is_empty() {
            return;
        }
        let bytes: u64 = claimed
            .iter()
            .map(|(leaf, _, _)| self.shared.derived.leaves[leaf.index()].page_bytes)
            .sum();
        let fences = devices.map(|d| rt.record_fence(d)).collect();
        let mut core = self.core();
        core.peer_pages_copied += claimed.len() as u64;
        core.peer_bytes_copied += bytes * per;
        let dsts = claimed.iter().map(|(l, d, _)| (*l, *d)).collect();
        let srcs = claimed.iter().map(|(l, _, s)| (*s, *l)).collect();
        core.fences.push(PeerFence {
            replica: replica as usize,
            fences,
            dsts,
            srcs,
        });
    }

    /// Submit the side-stream peer copies admissions queued on `replica`
    /// (every replica with `None`) to the copy engine, one batch per device
    /// of the replica, and fence them like inline copies: the pins on both
    /// ends hold, and the requests stay `Loading`, until [`Self::poll`]
    /// sees every fence done. Nothing on the device waits for the copies.
    ///
    /// The copy stream waits only for the work enqueued so far on the
    /// destination's compute stream, which may still read or write a landing
    /// page from before its reuse. So call it only where no step built before
    /// the copies were queued is still to be enqueued: after a replica's step
    /// ops ([`Self::apply_ops`]) or with nothing to launch
    /// ([`Self::issue_peer_copies`]). It never waits on the source
    /// replica: a published source page's writer has retired, and `PEER_READ`
    /// keeps every later writer off it until the fence.
    pub fn issue_side_copies(&self, replica: Option<u32>) {
        let mut core = self.core();
        let core = &mut *core;
        let Some(copier) = core.copier.as_mut() else {
            return;
        };
        let replicas = match replica {
            Some(r) => r as usize..r as usize + 1,
            None => 0..core.engines.len(),
        };
        for r in replicas {
            let claimed = core.engines[r].take_side_copies();
            if claimed.is_empty() {
                continue;
            }
            let devices = self.replica_devices(u32::try_from(r).expect("replica"));
            let per = devices.len();
            let mut fences = Vec::with_capacity(per);
            for d in devices.clone() {
                let shard = d - devices.start;
                let ranges: Vec<ArenaCopy> = claimed
                    .iter()
                    .map(|&(leaf, dst, src)| {
                        let off = |id| self.shared.plan.block_offset(leaf, id).expect("layout");
                        ArenaCopy {
                            dst_offset: off(dst.0),
                            src_device: src.replica as usize * per + shard,
                            src_offset: off(src.id.0),
                            len: usize::try_from(
                                self.shared.derived.leaves[leaf.index()].page_bytes,
                            )
                            .expect("page bytes fit usize"),
                        }
                    })
                    .collect();
                fences.push(copier.submit(d, &merge_copies(ranges)));
            }
            let bytes: u64 = claimed
                .iter()
                .map(|(leaf, _, _)| self.shared.derived.leaves[leaf.index()].page_bytes)
                .sum();
            core.peer_pages_copied += claimed.len() as u64;
            core.peer_bytes_copied += bytes * per as u64;
            core.peer_side_batches += 1;
            core.fences.push(PeerFence {
                replica: r,
                fences,
                dsts: claimed.iter().map(|(l, d, _)| (*l, *d)).collect(),
                srcs: claimed.iter().map(|(l, _, s)| (*s, *l)).collect(),
            });
        }
    }

    /// Take a side-stream copy engine from `rt` when copies between replicas
    /// can happen; without one (no peer access, or a bridge without side
    /// queues), copies stay on the compute stream.
    fn attach_copier(&self, rt: &mut dyn RuntimeBridge) {
        let mut core = self.core();
        if !core.peer_side_wanted || !self.peer_active(&core) || self.is_stand_in() {
            return;
        }
        let arena = self.arena();
        let arenas: Vec<&TensorHandle> = (0..self.shared.derived.n_devices)
            .map(|d| arena.tensor(d))
            .collect();
        let Some(copier) = rt.peer_copy_engine(&arenas) else {
            tracing::info!(
                "cross-replica prefix copy: on the compute stream (no side-stream copy engine: \
                 needs peer access, and a CUDA driver under the shim backend)"
            );
            return;
        };
        Self::install_copier(&mut core, copier);
        tracing::info!(
            "cross-replica prefix copy: on a side stream per GPU; a request waits for its own \
             copies as for a tier load"
        );
    }

    /// Run admissions' peer copies on `copier`, a side stream per device, as
    /// [`Self::allocate`] does with the runtime's copy engine: for a
    /// driver with no device, such as the scheduler simulator, whose copier
    /// settles each fence when its own clock says the copy ran. The driver
    /// hands the copies out once a step is built ([`Self::issue_side_copies`])
    /// and with nothing to launch ([`Self::issue_peer_copies`]). A no-op
    /// while copies are off.
    pub fn attach_peer_copy_engine(&self, copier: Box<dyn PeerCopyEngine>) {
        let mut core = self.core();
        if self.peer_active(&core) {
            Self::install_copier(&mut core, copier);
        }
    }

    fn install_copier(core: &mut Core, copier: Box<dyn PeerCopyEngine>) {
        core.copier = Some(copier);
        for e in &mut core.engines {
            e.set_peer_copy_side(true);
        }
    }

    /// Install the sparse host mirror's copy path: `host_addr` is the pinned
    /// region's base and `page_bytes` the sparse leaf's `data_bytes`. Uses the
    /// same side copy engine and fences as the cross-replica peer copies; a
    /// backend without one turns the pool engines' host mirror off and logs
    /// why. Boot calls this once, after the arena exists and before the first
    /// admission.
    pub fn attach_sparse_mirror(
        &self,
        rt: &mut dyn RuntimeBridge,
        host_addr: u64,
        page_bytes: u64,
    ) {
        if page_bytes == 0 {
            return;
        }
        let arena = self.arena();
        let arenas: Vec<&TensorHandle> = (0..self.shared.derived.n_devices)
            .map(|d| arena.tensor(d))
            .collect();
        let Some(engine) = rt.peer_copy_engine(&arenas) else {
            tracing::warn!(
                "HiSparse: no side copy engine for the host mirror (needs a CUDA driver with \
                 peer access); completed pages stay on the device"
            );
            // The pool engines took a host mirror when they were configured;
            // with no copier to drain it, its staged pages would stay pinned
            // and its job list would grow forever, so take the mirror back.
            let mut core = self.core();
            for e in &mut core.engines {
                e.clear_host_mirror();
            }
            return;
        };
        let mut core = self.core();
        if core.mirror.is_some() {
            return;
        }
        core.mirror = Some(MirrorCopier {
            engine,
            host_addr,
            page_bytes,
        });
        tracing::info!(
            page_bytes,
            "HiSparse: host mirror copies on a side stream per GPU"
        );
    }

    /// Drain every replica's completed sparse pages onto the side copy engine,
    /// then poll the copies already out and report them to the pool. Runs at
    /// the same cadence as the tier poll, so nothing waits on the host.
    ///
    /// A mirror job reads a page whose forward has already retired and which
    /// stays pinned (`MIRRORING`) until its fence reports, and writes the
    /// host region no device work touches. Its copy therefore needs no
    /// compute-stream gate of its own: every device's jobs from one poll go
    /// out as one ungated batch behind one fence.
    fn poll_sparse_mirrors(&self, core: &mut Core) {
        let Some(leaf) = self
            .shared
            .plan
            .leaves
            .iter()
            .find(|l| l.class.sparse_offload())
            .map(|l| l.id)
        else {
            return;
        };
        let Core {
            engines,
            mirror,
            mirror_fences,
            sparse_mirror_bytes,
            ..
        } = core;
        let Some(mirror) = mirror.as_mut() else {
            return;
        };
        let page_bytes = usize::try_from(mirror.page_bytes).expect("a sparse page fits usize");
        for (replica, engine) in engines.iter_mut().enumerate() {
            let jobs = engine.take_mirror_jobs();
            if jobs.is_empty() {
                continue;
            }
            let device = self
                .replica_devices(u32::try_from(replica).expect("replica index"))
                .start;
            let mut copies = Vec::with_capacity(jobs.len());
            let mut batched = Vec::with_capacity(jobs.len());
            for job in jobs {
                let Some(offset) = self.shared.plan.block_offset(leaf, job.src.0) else {
                    engine.mirror_done(job.req, job.page, false);
                    continue;
                };
                copies.push(HostCopy {
                    dst_host: mirror.host_addr + u64::from(job.host_page) * mirror.page_bytes,
                    src_offset: offset,
                    len: page_bytes,
                });
                batched.push(job);
            }
            if copies.is_empty() {
                continue;
            }
            // A host destination no device work touches and source pages
            // already retired and pinned: the copy stream need not wait on
            // the compute stream, and one fence covers the whole poll.
            let fence = mirror.engine.submit_to_host(device, &copies);
            mirror_fences.push(MirrorFence {
                replica,
                jobs: batched,
                fence,
            });
        }
        let mut i = 0;
        while i < mirror_fences.len() {
            let state = mirror_fences[i].fence.poll();
            if state == FenceState::Pending {
                i += 1;
                continue;
            }
            let done = mirror_fences.swap_remove(i);
            let ok = state == FenceState::Done;
            for job in done.jobs {
                engines[done.replica].mirror_done(job.req, job.page, ok);
                if ok {
                    sparse_mirror_bytes[done.replica] += mirror.page_bytes;
                }
            }
        }
    }

    /// Stop the sparse mirror before the pinned host region goes away: queued
    /// jobs are abandoned, and dropping the copy engine blocks until every
    /// stream it owns has finished, so no copy still writes the region. The
    /// copies then report into their (possibly gone) requests; the source
    /// pages stay pinned until this cache itself is dropped.
    pub fn detach_sparse_mirror(&self) {
        let mut core = self.core();
        let Core {
            engines,
            mirror,
            mirror_fences,
            ..
        } = &mut *core;
        let Some(mirror) = mirror.take() else {
            return;
        };
        drop(mirror);
        let fences = std::mem::take(mirror_fences);
        for mut done in fences {
            let ok = done.fence.poll() == FenceState::Done;
            let replica = done.replica;
            for job in done.jobs {
                engines[replica].mirror_done(job.req, job.page, ok);
            }
        }
        for engine in engines {
            for job in engine.take_mirror_jobs() {
                engine.mirror_done(job.req, job.page, false);
            }
        }
    }

    /// The state of one batch: pending while any of its fences is, else failed
    /// if any failed, else done. A batch is never settled on a partial answer:
    /// a failed fence on one device says nothing about the copy still running
    /// on another.
    fn batch_state(fences: &mut [Box<dyn DeviceFence>]) -> FenceState {
        let (mut pending, mut failed) = (false, false);
        for f in fences {
            match f.poll() {
                FenceState::Done => {}
                FenceState::Pending => pending = true,
                FenceState::Failed => failed = true,
            }
        }
        if pending {
            FenceState::Pending
        } else if failed {
            FenceState::Failed
        } else {
            FenceState::Done
        }
    }

    /// End a settled batch's pins. Returns whether it failed, in which case
    /// nothing is released: the caller exits the process.
    fn settle_batch(core: &mut Core, f: PeerFence, state: FenceState) -> bool {
        match state {
            FenceState::Done => {
                core.engines[f.replica].peer_copies_done(&f.dsts);
                for (src, leaf) in f.srcs {
                    core.engines[src.replica as usize].release_peer_read(leaf, src.id);
                }
                false
            }
            FenceState::Failed => true,
            FenceState::Pending => unreachable!("a pending batch is not settled"),
        }
    }

    /// Settle every peer-copy batch whose fences are all done, without
    /// exiting; returns how many failed (those batches are dropped, their
    /// pages and pins left as they are).
    fn settle_fences(core: &mut Core) -> usize {
        let mut failed = 0;
        let mut i = 0;
        while i < core.fences.len() {
            let state = Self::batch_state(&mut core.fences[i].fences);
            if state == FenceState::Pending {
                i += 1;
                continue;
            }
            let f = core.fences.swap_remove(i);
            failed += usize::from(Self::settle_batch(core, f, state));
        }
        failed
    }

    /// Fail-stop on a device error: see [`Self::fence_failed`].
    fn poll_fences(core: &mut Core) {
        let failed = Self::settle_fences(core);
        Self::fence_failed(failed);
    }

    /// A fence the device reports as failed is fatal, like a refused copy
    /// submit (`copy_tensor_ranges`): the destination pages hold garbage, the
    /// holders' forwards already ran on it (tokens may have streamed, deeper
    /// pages may be saved to dKV), and CUDA errors are sticky.
    fn fence_failed(failed: usize) {
        if failed > 0 {
            tracing::error!(
                batches = failed,
                "a cross-replica peer-copy fence failed on the device; aborting"
            );
            engine_core::exit_now(1);
        }
    }

    /// [`Self::poll`]'s fence settling without the fail-stop: how many
    /// batches failed. For tests, which cannot survive the exit.
    #[doc(hidden)]
    #[must_use]
    pub fn settle_peer_fences_for_test(&self) -> usize {
        Self::settle_fences(&mut self.core())
    }

    /// Whether [`Self::allocate`] ran.
    #[must_use]
    pub fn is_allocated(&self) -> bool {
        self.arena_cell().get().is_some()
    }

    /// Attach the external tier (dKV). Saves and loads flow through it from
    /// now on; a detached cache never saves and every lookup is a miss.
    pub fn attach_tier(&self, backend: Arc<dyn TierBackend>) {
        let rungs = backend.rung_saves();
        let mut core = self.core();
        for e in &mut core.engines {
            e.set_tier(true, true);
            e.set_tier_rung_saves(rungs);
        }
        backend.set_lookup_bound(core.tier_lookup_bound);
        core.backend = Some(backend);
    }

    /// Whether the pages a remote dKV instance filled for a load are written
    /// back to this node's tier as they land (`--dkv-offload-peer-loads`, on
    /// unless turned off). Off, they publish as pages this node's tier served
    /// do, saved and restored, and nothing past them waits for a write-back.
    pub fn set_peer_writeback(&self, on: bool) {
        self.core().peer_writeback = on;
    }

    /// Attach the disaggregation connector: exports mint handles through it,
    /// imports read through it, and every release lease passes through it.
    pub fn attach_transfer(&self, transfer: Arc<dyn LeafTransfer>) {
        self.core().transfer = Some(transfer);
    }

    /// Detach the connector (shutdown, after its pending transfers drained).
    pub fn detach_transfer(&self) {
        self.core().transfer = None;
    }

    fn transfer(&self) -> Option<Arc<dyn LeafTransfer>> {
        self.core().transfer.clone()
    }

    fn handoff_rows(
        eng: &pool::Engine,
        req: &pool::request::RequestKv,
    ) -> Option<Vec<(pool::spec::LeafId, u32)>> {
        eng.plan()
            .leaves
            .iter()
            .filter(|leaf| leaf.handoff_row())
            .map(|leaf| {
                let id = if leaf.class.kind() == pool::spec::LeafKind::Recurrent {
                    let (group, pos) = eng.rec_slot(leaf.id);
                    req.rec.get(group)?.live.get(pos)?
                } else {
                    req.slots[leaf.id.index()].pages.first()?
                };
                (!id.is_null()).then_some((leaf.id, id.0))
            })
            .collect()
    }

    /// The landing (or reading) pages of `id` as transfer groups, one per
    /// paged leaf in leaf order: slots `[max(first, read_from),
    /// ceil(tokens / page))`, where a window leaf's `first` is the window
    /// start of a reader at `tokens` and slots below `read_from` are a reused
    /// prefix the transfer leaves alone.
    fn transfer_groups(
        core: &Core,
        plan: &pool::Plan,
        replica: usize,
        id: RequestId,
        tokens: u32,
        read_from: usize,
    ) -> Option<Vec<GroupPages>> {
        let eng = &core.engines[replica];
        let req = eng.request(step::req(id))?;
        let page = plan.page_size;
        let end = tokens.div_ceil(page) as usize;
        let mut groups = Vec::new();
        for l in plan.leaves.iter().filter(|l| {
            matches!(
                l.class.kind(),
                pool::spec::LeafKind::Full | pool::spec::LeafKind::Window { .. }
            )
        }) {
            let first = match l.class.kind() {
                pool::spec::LeafKind::Window { tokens: w } => {
                    window_start_page(w, tokens, page) as usize
                }
                _ => 0,
            }
            .max(if l.class.private_pages() {
                0
            } else {
                read_from
            });
            let slots = &req.slots[l.id.index()].pages;
            let live = slots.get(first..end)?;
            if live.iter().any(|p| p.is_null()) {
                return None;
            }
            groups.push(GroupPages {
                group_index: groups.len(),
                first_slot: first,
                pages: live.iter().map(|p| p.0 as usize).collect(),
                // Import targets carry no origins; the connector reports the
                // exporter's (`LeafTransfer::import_origins`).
                origins: Vec::new(),
            });
        }
        for (_, row) in Self::handoff_rows(eng, req)? {
            groups.push(GroupPages {
                group_index: groups.len(),
                first_slot: 0,
                pages: vec![row as usize],
                origins: Vec::new(),
            });
        }
        Some(groups)
    }

    /// Mark the landed import's complete pages that its exporter restored from
    /// the tier, or could not vouch for, as restored, so they are never
    /// offloaded. A partial last page stays eligible: decode completes it here.
    /// A reused prefix page is a shared cached page the transfer never wrote:
    /// it keeps its own bits. Groups are the paged leaves in plan order, as in
    /// [`Self::transfer_groups`].
    fn apply_import_origins(&self, id: RequestId, imported: u32) {
        let mut core = self.core();
        let Some(origins) = core.import_origins.remove(&id.0) else {
            return;
        };
        let Some(r) = core.replica_of.get(&id.0).map(|&r| r as usize) else {
            return;
        };
        let page = self.shared.plan.page_size;
        let complete = (imported / page) as usize;
        let read_from = (Self::reused_tokens(&core, page, id) / page) as usize;
        let paged: Vec<pool::spec::LeafId> = self
            .shared
            .plan
            .leaves
            .iter()
            .filter(|l| {
                matches!(
                    l.class.kind(),
                    pool::spec::LeafKind::Full | pool::spec::LeafKind::Window { .. }
                )
            })
            .map(|l| l.id)
            .collect();
        let mut sources = Vec::new();
        let eng = &mut core.engines[r];
        for group in &origins {
            let Some(&leaf) = paged.get(group.group_index) else {
                continue;
            };
            if eng.plan().leaf(leaf).class.private_pages() {
                continue;
            }
            for (i, origin) in group.origins.iter().enumerate() {
                let slot = group.first_slot + i;
                if !(read_from..complete).contains(&slot) {
                    continue;
                }
                if origin.loaded_from_dkv || origin.unknown {
                    eng.mark_restored(step::req(id), leaf, slot);
                }
                for source in &origin.sources {
                    if !sources.iter().any(|(l, s)| *l == leaf && s == source) {
                        sources.push((leaf, Arc::clone(source)));
                    }
                }
            }
        }
        if !sources.is_empty() && core.backend.is_some() {
            core.touch_sources.insert(id.0, sources);
        }
    }

    /// Detach the tier at shutdown: lookups miss, no saves are staged, and
    /// window anchors fall back to the local stride.
    pub fn detach_tier(&self) {
        let mut core = self.core();
        for e in &mut core.engines {
            e.set_tier(false, false);
            e.set_tier_rung_saves(crate::RungSaves::None);
        }
        core.backend = None;
    }

    /// `build_step` for one replica's rows (the DP form: a batch holds the
    /// rows of one replica pool).
    #[must_use]
    pub fn build_step_for(&self, replica: u32, batch: &BatchView<'_>) -> KvStepInputs {
        self.build_pinned_step_for(replica, batch, None)
    }

    /// [`Self::build_step_for`] for a step a graph capture records, whose
    /// host cache bound (`max_lengths[1]`) the captured graph bakes in:
    /// `host_cache_bound` is staged as that bound when given. The dispatch
    /// records keep the rows' own lengths, which a capture key reads.
    #[must_use]
    pub fn build_pinned_step_for(
        &self,
        replica: u32,
        batch: &BatchView<'_>,
        host_cache_bound: Option<u32>,
    ) -> KvStepInputs {
        let mut core = self.core();
        self.stamp_and_build(&mut core, replica as usize, batch, None, host_cache_bound)
    }

    /// The step of `batch` on `replica` with no request admitted: every row
    /// keeps its cache and query lengths, so the forward and its dispatch
    /// records match a served batch of that shape, but every page it reads
    /// or writes is the null page. A stand-in cache's warmups run on it; their
    /// outputs are garbage.
    #[must_use]
    pub fn null_step_for(&self, replica: u32, batch: &BatchView<'_>) -> KvStepInputs {
        self.null_pinned_step_for(replica, batch, None)
    }

    /// [`Self::null_step_for`] with [`Self::build_pinned_step_for`]'s host
    /// cache bound.
    #[must_use]
    pub fn null_pinned_step_for(
        &self,
        replica: u32,
        batch: &BatchView<'_>,
        host_cache_bound: Option<u32>,
    ) -> KvStepInputs {
        let core = self.core();
        let lengths: Vec<u32> = batch.rows.iter().map(|r| r.cache_len).collect();
        let meta = core.engines[replica as usize].null_metadata(&lengths, batch.pad_to);
        let records = self.batch_row_records(batch, host_cache_bound);
        step::step_inputs(meta, records, &self.shared.plan)
    }

    /// Every replica's step and their per-group view, each lookup table
    /// written over a set of tables an earlier batch held and has dropped, so
    /// that a step costs its rows' pages rather than `rows * lut_width` (see
    /// `step_reuse`).
    ///
    /// # Panics
    /// When `batches` holds more batches than there are replicas.
    #[must_use]
    pub fn build_steps(
        &self,
        batches: &[BatchView<'_>],
        bindings: &[LeafDeviceBinding],
    ) -> BuiltKvSteps {
        let mut set = self.step_reuse().take();
        set.steps.truncate(batches.len());
        set.step_extents.resize_with(batches.len(), Vec::new);
        {
            let mut core = self.core();
            for (r, batch) in batches.iter().enumerate() {
                let mut reuse = LutReuse {
                    luts: set.steps.get_mut(r).map_or_else(Vec::new, |s| {
                        Arc::get_mut(s)
                            .expect("a free set")
                            .luts
                            .drain(..)
                            .map(|l| pool::metadata::LeafLut {
                                leaf: step::leaf(l.leaf),
                                rows: l.rows,
                            })
                            .collect()
                    }),
                    extents: std::mem::take(&mut set.step_extents[r]),
                };
                let step = self.stamp_and_build(&mut core, r, batch, Some(&mut reuse), None);
                set.step_extents[r] = reuse.extents;
                match set.steps.get_mut(r) {
                    Some(s) => *Arc::get_mut(s).expect("a free set") = step,
                    None => set.steps.push(Arc::new(step)),
                }
            }
        }
        let StepTables {
            steps,
            step_extents,
            tables,
            table_extents,
        } = &mut set;
        let inputs = group_inputs_with(steps, bindings, |g, leaf, luts| {
            if tables.len() <= g {
                tables.resize_with(g + 1, LookupTable::default);
                table_extents.resize_with(g + 1, Vec::new);
            }
            let width = steps[0].lut_width as usize;
            let n = luts.iter().map(|l| l.rows.len() / width).sum();
            let table = tables[g].unshared_mut().expect("a free set");
            let extents = &mut table_extents[g];
            let null = bindings[usize::from(leaf.0)].null_id;
            pool::metadata::size_lut(table, extents, n, width, null);
            let mut rows = table.chunks_exact_mut(width).zip(extents.iter_mut());
            for (lut, own) in luts.iter().zip(step_extents.iter()) {
                let (_, src) = own
                    .iter()
                    .find(|(l, _)| *l == step::leaf(leaf))
                    .expect("every table of a step has its extents");
                for (b, &used) in src.iter().enumerate() {
                    let (row, extent) = rows.next().expect("one row per step row");
                    let start = b * width;
                    write_lut_row(
                        row,
                        extent,
                        lut.rows[start..start + used as usize].iter().copied(),
                        null,
                    );
                }
            }
            tables[g].clone()
        });
        let built = BuiltKvSteps {
            steps: steps.iter().cloned().collect(),
            inputs,
        };
        self.step_reuse().keep(set);
        built
    }

    /// A `batch`'s row records, so the step build and the null step share
    /// one call.
    /// `batch`'s records, staging `host_cache_bound` as the host cache bound
    /// when given (see [`Self::build_pinned_step_for`]).
    fn batch_row_records(
        &self,
        batch: &BatchView<'_>,
        host_cache_bound: Option<u32>,
    ) -> step::RowRecords {
        step::row_records(
            batch.rows.len(),
            |row| (batch.rows[row].query_len, batch.rows[row].cache_len),
            batch.decode_width,
            &self.shared.plan,
            self.shared.attention.as_ref(),
            self.shared.sm_count,
            engine_core::mixed_step_split::enabled(),
            self.fed_margin(),
            host_cache_bound,
        )
    }

    /// Stamp `batch`'s rows on `replica` and build their step, the lookup
    /// tables written over `reuse` when given, staging `host_cache_bound` as
    /// the host cache bound when given. The page ops the step owes join the
    /// replica's pending ops.
    fn stamp_and_build(
        &self,
        core: &mut Core,
        replica: usize,
        batch: &BatchView<'_>,
        reuse: Option<&mut LutReuse>,
        host_cache_bound: Option<u32>,
    ) -> KvStepInputs {
        let eng = &mut core.engines[replica];
        for row in batch.rows {
            eng.stamp(&step::stamp(row, batch.forward));
        }
        let rows: Vec<(ReqId, u32)> = batch
            .rows
            .iter()
            .map(|r| (step::req(r.id), r.cache_len))
            .collect();
        let meta = match reuse {
            Some(reuse) => eng.step_metadata_reusing(&rows, batch.pad_to, reuse),
            None => eng.step_metadata(&rows, batch.pad_to),
        };
        // The ops run on the replica's stream before `batch.forward`, so its
        // retire tells compaction its copies have executed.
        let ops: Vec<KvOp> = eng
            .take_ops_carried_by(batch.forward)
            .into_iter()
            .map(step::op)
            .collect();
        if !ops.is_empty() {
            core.pending_ops[replica].push_back(PendingOps {
                forward: batch.forward,
                ops,
            });
        }
        let records = self.batch_row_records(batch, host_cache_bound);
        step::step_inputs(meta, records, &self.shared.plan)
    }

    fn step_reuse(&self) -> MutexGuard<'_, StepReuse> {
        self.shared.step_reuse.lock().expect("step reuse lock")
    }

    /// Declares the window-leaf KV of `tokens` unwritten by the forward the
    /// caller is about to launch for `id` (see
    /// [`Engine::skip_window_writes`]). A no-op for an unseated request.
    pub fn skip_window_writes(&self, id: RequestId, tokens: std::ops::Range<u32>) {
        let mut core = self.core();
        if let Some(r) = Self::replica_of(&core, id) {
            core.engines[r].skip_window_writes(step::req(id), tokens);
        }
    }

    /// The pages a request not admitted yet holds on `replica` once admitted
    /// through its first token and grown to `through` with queries from
    /// `min_q`, plus the successor page if `successor` (see
    /// [`Engine::demand_for_grown_admit`]).
    #[must_use]
    pub fn demand_for_grown_admit(
        &self,
        replica: u32,
        through: u32,
        min_q: u32,
        successor: bool,
    ) -> KvDemand {
        let core = self.core();
        step::demand(
            &core.engines[replica as usize].demand_for_grown_admit(through, min_q, successor),
        )
    }

    /// Calls into the grow path so far (`grow`, `grow_reach`, `demand_for`,
    /// `begin_step`, `end_step`, `can_satisfy`; tests and tooling).
    #[must_use]
    pub fn grow_path_calls(&self) -> u64 {
        self.core().grow_path_calls
    }

    /// Run `f` on the engine of `replica` (tests and tooling).
    pub fn with_engine<R>(&self, replica: u32, f: impl FnOnce(&mut Engine) -> R) -> R {
        let mut core = self.core();
        f(&mut core.engines[replica as usize])
    }

    /// `grow` under the held lock, returning the request's replica.
    fn grow_locked(
        core: &mut Core,
        id: RequestId,
        through_token: u32,
        min_q: u32,
    ) -> Result<usize, KvGrowError> {
        core.grow_path_calls += 1;
        let Some(r) = Self::replica_of(core, id) else {
            return Err(KvGrowError::Unknown(id));
        };
        core.engines[r]
            .grow(step::req(id), through_token, min_q)
            .map_err(|e| match e {
                GrowError::Oom(o) => KvGrowError::Oom(KvOom {
                    leaf: step::core_leaf(o.leaf),
                    deficit: o.deficit,
                }),
                GrowError::Unknown(_) => KvGrowError::Unknown(id),
                GrowError::Loading(_) => KvGrowError::Loading(id),
            })?;
        Ok(r)
    }

    /// Hand every replica's ready touches to the tier.
    fn send_touches(core: &mut Core) {
        let touches: Vec<(usize, pool::TouchItem)> = core
            .engines
            .iter_mut()
            .enumerate()
            .flat_map(|(r, e)| e.take_touches().into_iter().map(move |t| (r, t)))
            .collect();
        for (r, touch) in touches {
            let sources = core.touch_sources.remove(&touch.req.0).unwrap_or_default();
            if let Some(b) = &core.backend {
                b.touch(u32::try_from(r).expect("replica index"), &touch, &sources);
            }
        }
    }

    fn replica_of(core: &Core, id: RequestId) -> Option<usize> {
        core.replica_of.get(&id.0).map(|r| *r as usize)
    }

    /// Offer a release lease to the connector (outside the cache's lock: a
    /// connector may drop leases, which takes it) and return it for the
    /// caller's own hold.
    fn handed_to_transfer(
        id: RequestId,
        lease: KvLease,
        transfer: Option<Arc<dyn LeafTransfer>>,
    ) -> KvLease {
        if let Some(t) = transfer {
            t.on_release(id, lease.clone());
        }
        lease
    }

    fn lease(&self, replica: usize, lease: Option<LeaseId>) -> KvLease {
        match lease {
            Some(lease) => KvLease::new(Arc::new(LeaseGuard {
                shared: Arc::downgrade(&self.shared),
                replica,
                lease,
                pages: self.core().engines[replica]
                    .lease_pages(lease)
                    .map_or(0, |pages| pages.len() as u64),
            })),
            None => KvLease::noop(),
        }
    }
}

impl UnifiedKvCache {
    /// The hit, in pages, the scheduler sizes an admission's first chunk from
    /// ([`Self::admit_prefix_pages_keyed`]): the best of this replica's
    /// own hit and, with copies on, the union over every replica.
    fn assumed_hit(core: &Core, keys: &[page_hash::PageKey], tokens: usize, local: u32) -> u32 {
        let engines: Vec<&Engine> = core.engines.iter().collect();
        pool::union_hit_pages(&engines, keys, tokens).map_or(local, |u| u.max(local))
    }

    /// The source replicas whose decode reserves would no longer fit once the
    /// copy pins their cached pages. A pin is a reference: the page stops
    /// being evictable supply on the source until the copy's fence completes,
    /// and the source's rows (admitted or grown against that supply earlier in
    /// the tick) could then fail to grow and preempt. The pages pinned are the
    /// ones the admission copies ([`Engine::peer_pages_copied`]): its needed
    /// pages at the joint hit over local, peer and tier pages, which the tier
    /// can complete beyond what the peer alone reaches (a peer that kept the
    /// full-attention pages of a hybrid model, its window pages evicted to
    /// dKV). With no reserves for a source (the caller did not give any), the
    /// source is used as is.
    fn starved_sources(
        core: &Core,
        replica: usize,
        keys: &[page_hash::PageKey],
        peer: &pool::PeerPresence,
        presence: Option<&TierPresence>,
        source_reserves: &[Vec<KvDemand>],
    ) -> Vec<u32> {
        let copied = core.engines[replica].peer_pages_copied(keys, presence, peer);
        let mut starved: Vec<u32> = Vec::new();
        for (src, reserves) in source_reserves.iter().enumerate() {
            let Ok(s) = u32::try_from(src) else { continue };
            if src == replica || reserves.is_empty() || src >= core.engines.len() {
                continue;
            }
            let pins: Vec<(pool::LeafId, pool::LittleId)> = copied
                .iter()
                .filter(|(leaf, p)| {
                    p.replica == s && core.engines[src].page_is_evictable(*leaf, p.id)
                })
                .map(|(leaf, p)| (*leaf, p.id))
                .collect();
            if pins.is_empty() {
                continue;
            }
            let demand = step::pool_demand(reserves);
            if core.engines[src].plan_demand(&demand, &pins).is_none()
                && core.engines[src].plan_demand(&demand, &[]).is_some()
            {
                starved.push(s);
            }
        }
        starved
    }

    /// The pages of an import's prompt a peer replica holds that `replica`
    /// lacks, with the keys probed: only for an import that claims a prefix at
    /// all (`reuse`, off for a pool with recurrent leaves) while copies are
    /// active, and only up to the pages its hit may cover
    /// ([`Engine::import_hit_cap`]). `keys` are the prompt's prefix keys when
    /// the caller has them.
    fn probe_import_peers(
        &self,
        core: &Core,
        replica: usize,
        (tokens, media, through): (&[u32], &[MediaHashSpan], u32),
        keys: Option<&[page_hash::PageKey]>,
        reuse: bool,
    ) -> Option<(Vec<page_hash::PageKey>, pool::PeerPresence)> {
        if !self.peer_active(core) {
            return None;
        }
        let len = u32::try_from(tokens.len()).ok()?;
        let cap = core.engines[replica].import_hit_cap(len, through, reuse);
        if cap == 0 {
            return None;
        }
        let keys = match keys.and_then(|k| k.get(..cap as usize)) {
            Some(k) => k.to_vec(),
            None => core.engines[replica].chain_keys(tokens, media, cap),
        };
        let engines: Vec<&Engine> = core.engines.iter().collect();
        let peer = pool::probe_peers(&engines, replica, &keys);
        (!peer.is_empty()).then_some((keys, peer))
    }

    /// What the tier holds of `req`'s prompt, and (when peers are probed) the
    /// full query it would be asked: the peer's pages are withheld from the
    /// query, so the tier is asked only for the rest.
    fn tier_for(
        core: &Core,
        req: &KvAdmit<'_>,
        backend: Option<&Arc<dyn TierBackend>>,
        peer: Option<&pool::PeerPresence>,
    ) -> (Option<TierPresence>, Option<pool::TierQuery>) {
        match (req.tier, backend) {
            (Some(p), _) => (Some(step::presence(p)), None),
            (None, Some(b)) => {
                let mut q = core.engines[req.replica as usize].tier_query(req.tokens, req.media);
                let mut full_query = None;
                if let Some(peer) = peer {
                    full_query = Some(q.clone());
                    for ask in &mut q.asks {
                        ask.pages.retain(|p| !peer.present(ask.leaf, *p));
                    }
                    q.asks.retain(|a| !a.pages.is_empty());
                }
                (
                    (!q.asks.is_empty())
                        .then(|| b.lookup_for(req.replica, step::req(req.id), &q, req.hint)),
                    full_query,
                )
            }
            (None, None) => (None, None),
        }
    }
}

impl UnifiedKvCache {
    /// Tokens per page.
    #[must_use]
    pub fn page_size(&self) -> usize {
        self.shared.derived.spec.page_size as usize
    }

    /// Admission (design 3.13), under one lock: local, peer and tier probe,
    /// joint hit, atomic claim of the hit and the first chunk, and the
    /// request's scratch pages. Returns the admission and the request's
    /// decode reserve past its first chunk ([`KvDemandQuery::Decode`]), for
    /// later admissions to leave room for.
    ///
    /// With `ctx.reserves` non-empty it is refused [`KvRefusal::Reserves`]
    /// before the tier is asked unless its first chunk at its full local hit
    /// and its own decode reserve fit now beside the reserves (the hit's
    /// pages are its own, never evictable supply). Past that gate it
    /// allocates under the plan of its demand, its own decode reserve and the
    /// reserves together, so its slack never spends a page a reserve needs.
    ///
    /// # Errors
    /// [`KvRefusal::Seats`] when seated requests would exceed
    /// `max_batch_size`, [`KvRefusal::NoRoom`] or [`KvRefusal::Reserves`] to
    /// wait, `NeverFits` to fail.
    #[allow(clippy::too_many_lines)]
    pub fn try_admit(
        &self,
        req: &KvAdmit<'_>,
        ctx: &KvAdmitCtx<'_>,
    ) -> Result<(Admitted, KvDemand), KvRefusal> {
        let mut core = self.core();
        let r = req.replica as usize;
        assert!(r < core.engines.len(), "replica {r} does not exist");
        let backend = core.backend.clone();
        let peer_active = self.peer_active(&core);
        let page = self.shared.plan.page_size as usize;
        let len = req.tokens.len();
        let cap = len.saturating_sub(1) / page;
        // The prompt's chain keys up to the deepest hit, hashed at most once
        // (none without prefix caching): the hit the first chunk is sized
        // from, the peer probe, the gate and the admission all walk them.
        // A tier query the manager builds itself (`tier_for`) hashes its own.
        let hashed;
        let keys: &[page_hash::PageKey] = if !self.shared.plan.prefix_caching {
            &[]
        } else if let Some(keys) = ctx.keys.and_then(|k| k.get(..cap)) {
            keys
        } else {
            hashed = self.admit_keys(&core, r, req.tokens, req.media);
            &hashed
        };
        // The pages the request starts from: its own hit and, with copies on,
        // the union over every replica. A plan that drops the peer's pages
        // starts its first chunk at the hit it settles on.
        let local_hit = || {
            core.engines[r]
                .resident_prefix_pages_keyed(keys, len)
                .unwrap_or(0)
        };
        let assumed = peer_active.then(|| Self::assumed_hit(&core, keys, len, local_hit()));
        let hit = if ctx.from_hit {
            assumed.unwrap_or_else(local_hit)
        } else {
            0
        };
        let hit = hit.min(u32::try_from(cap).unwrap_or(u32::MAX)) as usize;
        let through =
            u32::try_from((hit * page + req.through as usize).min(len)).unwrap_or(u32::MAX);
        let req = &KvAdmit { through, ..*req };
        let demand = step::pool_demand(ctx.reserves);
        let mut actx = pool::AdmitCtx {
            reserves: Some(&demand),
            keys: Some(keys),
            assumed_hit: assumed,
            ..pool::AdmitCtx::default()
        };
        // Peer replicas first: a page one of them holds is copied GPU to GPU
        // and the request starts at once. Only the pages no peer holds go to
        // dKV, so the tier is asked for the rest.
        let probed = peer_active.then(|| {
            let engines: Vec<&Engine> = core.engines.iter().collect();
            pool::probe_peers(&engines, r, keys)
        });
        let local = Admit {
            id: step::req(req.id),
            tokens: req.tokens,
            media: req.media,
            through,
            presence: None,
            peer: None,
        };
        // The gate (design 3.13), beside running rows only: with nothing
        // running the pool's own check and its shallower-hit fallback decide.
        // A refused admission asks the tier nothing and claims nothing.
        let gate = Admit {
            peer: probed.as_ref(),
            ..local
        };
        if !ctx.reserves.is_empty() && !core.engines[r].admit_fits(&gate, &actx) {
            return Err(KvRefusal::Reserves);
        }
        let mut peer = probed.filter(|p| !p.is_empty());
        // The full tier query is kept when the peer's pages are withheld from
        // it: an admission that does not fit with the peer pages retries
        // without them and then asks the tier for those pages too.
        let (mut presence, mut full_query) =
            Self::tier_for(&core, req, backend.as_ref(), peer.as_ref());
        // A source whose decode reserves the copies would starve is not used.
        // Judged once the tier answered: the plan's source pages are those
        // below the joint hit over local, peer and tier pages.
        if let Some(p) = &peer {
            let starved =
                Self::starved_sources(&core, r, keys, p, presence.as_ref(), ctx.source_reserves);
            if !starved.is_empty() {
                peer = Some(p.without_replicas(&starved)).filter(|p| !p.is_empty());
                (presence, full_query) =
                    Self::tier_for(&core, req, backend.as_ref(), peer.as_ref());
            }
        }
        let mut tier_all = || match (&backend, &full_query) {
            (Some(b), Some(q)) if !q.asks.is_empty() => b.lookup_hinted(req.replica, q, req.hint),
            _ => TierPresence::default(),
        };
        let admit = Admit {
            presence: presence.as_ref(),
            peer: peer.as_ref(),
            ..local
        };
        if full_query.is_some() {
            actx.tier_all = Some(&mut tier_all);
        }
        let a = core.engines[r]
            .try_admit(&admit, actx)
            .map_err(|e| step::refusal(&e))?;
        // Each source page is read-pinned from here until the copy executed,
        // so the source replica cannot recycle it in between.
        for c in &a.peer_copies {
            core.engines[c.src.replica as usize].pin_peer_read(c.leaf, c.src.id);
        }
        if let Some(b) = &backend {
            b.forget_prefetch(step::req(req.id));
        }
        if let (Some(plan), Some(b)) = (&a.load, &backend) {
            b.start_load_hinted(req.replica, plan, req.hint);
            core.tier_loaded_bytes += plan
                .items
                .iter()
                .map(|i| self.shared.layout.leaves[i.leaf.index()].stride)
                .sum::<u64>();
        }
        core.replica_of.insert(req.id.0, req.replica);
        let q = KvDemandQuery::Decode {
            id: req.id,
            cache_len: through,
            spec: ctx.spec,
        };
        let admitted = Admitted {
            cached_tokens: a.cached_tokens,
            load: a.load.as_ref().map(step::load),
            replica: req.replica,
            peer_tokens: a.peer_tokens,
            peer_loading: a.peer_loading,
        };
        let reserve = step::demand(&core.engines[r].demand_for(&step::query(&q)));
        Ok((admitted, reserve))
    }

    /// Evict up to `max_blocks` cached blocks per replica so the next tier
    /// load's landing pages are free, for the caller to run while the GPU is
    /// busy. Returns the blocks evicted.
    #[allow(clippy::must_use_candidate)]
    pub fn reclaim_ahead(&self, max_blocks: usize) -> usize {
        let _reclaim = engine_core::probe::time(engine_core::probe::Probe::KvReclaimAhead);
        let mut core = self.core();
        core.engines
            .iter_mut()
            .map(|e| e.reclaim_ahead(max_blocks))
            .sum()
    }

    /// Start the tier lookup an admission of `req` would make, so the
    /// admission reads its answer instead of waiting on the tier. Only `id`,
    /// `tokens`, `media`, `replica` and `hint` are read. A manager without a
    /// tier ignores it.
    pub fn prefetch_tier(&self, req: &KvAdmit<'_>) {
        let core = self.core();
        let r = req.replica as usize;
        let Some(backend) = core.backend.clone() else {
            return;
        };
        if req.tier.is_some() || r >= core.engines.len() {
            return;
        }
        let query = core.engines[r].tier_query_whole(req.tokens, req.media);
        drop(core);
        if !query.asks.is_empty() {
            backend.prefetch(req.replica, step::req(req.id), &query, req.hint);
        }
    }

    /// Whether the tier lookup started ahead of `id`'s admission on
    /// `replica` has answered: `true` when none was started, so an admission
    /// that never asked proceeds as before, and `true` for one given up on as
    /// too old, which the admission serves as a miss. Lets the scheduler wait
    /// out an unanswered lookup instead of blocking the engine thread on it. A
    /// manager without a tier is always ready.
    #[must_use]
    pub fn prefetch_ready(&self, replica: u32, id: RequestId) -> bool {
        self.core()
            .backend
            .as_ref()
            .is_none_or(|b| b.prefetch_ready(replica, step::req(id)))
    }

    /// Leading pages of `keys` the tier's answered lookup for `id` holds on
    /// every leaf, from the chain root: what a claim made now could load into
    /// device KV without recomputing. `None` when no lookup has answered for
    /// `id` (never asked, still pending, stale) or there is no tier. No I/O and
    /// never blocks.
    #[must_use]
    pub fn prefetched_tier_pages(
        &self,
        replica: u32,
        id: RequestId,
        keys: &[page_hash::PageKey],
    ) -> Option<u32> {
        let backend = self.core().backend.clone();
        backend?.prefetched_hit_pages(replica, step::req(id), keys)
    }

    /// How many lookups started on `replica` are still unanswered, for the
    /// bound on how many may be in flight at once. A manager without a tier
    /// has none.
    #[must_use]
    pub fn pending_tier_lookups(&self, replica: u32) -> usize {
        self.core()
            .backend
            .as_ref()
            .map_or(0, |b| b.pending_prefetch_lookups(replica))
    }

    /// Whether the lookup started ahead of `id`'s admission on `replica`
    /// has answered but grown too old to answer it, so the caller asks
    /// again in the background rather than let the admission read the
    /// stale answer or block on a fresh lookup. A manager without a tier
    /// has nothing stale.
    #[must_use]
    pub fn prefetch_stale(&self, replica: u32, id: RequestId) -> bool {
        self.core()
            .backend
            .as_ref()
            .is_some_and(|b| b.prefetch_stale(replica, step::req(id)))
    }

    /// Record a pass's scheduler decisions, indexed by
    /// [`TierLookupEvent`](engine_core::kv_manager::TierLookupEvent).
    pub fn record_tier_lookup_events(&self, events: &[u64; 3]) {
        if events.iter().all(|&count| count == 0) {
            return;
        }
        let mut core = self.core();
        for (total, count) in core.tier_lookup_events.iter_mut().zip(events) {
            *total += count;
        }
    }

    /// Tell the manager the bound the scheduler enforces on unanswered
    /// tier lookups
    /// ([`Config::max_pending_tier_lookups`](engine_core::Config::max_pending_tier_lookups)):
    /// `0`, the default, is unbounded. The manager forwards it to its
    /// tier, whose give-up and asked miss rules apply only with a bound, so
    /// the default keeps today's admission behavior. Called once, before
    /// any pass runs.
    pub fn set_tier_lookup_bound(&self, bound: usize) {
        let mut core = self.core();
        core.tier_lookup_bound = bound;
        if let Some(b) = &core.backend {
            b.set_lookup_bound(bound);
        }
    }

    /// Drop the lookup started ahead of `id`'s admission: the request left
    /// the queue without admitting (cancelled, aborted or failed), so its
    /// answer will never be read and its slot in the replica's bound is
    /// freed for the next ask. A manager without a tier ignores it.
    pub fn forget_prefetch(&self, id: RequestId) {
        if let Some(b) = &self.core().backend {
            b.forget_prefetch(step::req(id));
        }
    }

    /// How much of `replica`'s pool headroom is gone, in percent, as MAX's
    /// KV-pressure valve reads it (its `jenga_cache_manager.pressure_pct`):
    /// every leaf's demand is charged against the same huge pages, so the
    /// leaves fill together or not at all, and the larger share gone wins.
    /// A manager without per-replica pools has no pressure.
    pub fn pressure_pct(&self, replica: u32) -> f64 {
        let core = self.core();
        core.engines
            .get(replica as usize)
            .map_or(0.0, Engine::pressure_pct)
    }

    /// Plan the merged grow demand of one step on `replica` once; until
    /// [`Self::end_step`] each `grow` there allocates under that one plan, so
    /// one row's slack never takes a page a later row of the step needs.
    /// Returns whether the merged demand fits (when it does not, each grow
    /// plans alone).
    #[allow(clippy::must_use_candidate)]
    pub fn begin_step(&self, replica: u32, demands: &[KvDemand]) -> bool {
        let mut core = self.core();
        core.grow_path_calls += 1;
        let r = replica as usize;
        assert!(r < core.engines.len(), "replica {r} does not exist");
        core.engines[r].begin_step(&step::pool_demand(demands))
    }

    /// Whether `replica`'s pool has compaction work this step: a refused
    /// admission asked for room, or a huge page is still being emptied. Read
    /// on the scheduler's fast path, so it must not take the manager's lock;
    /// O(1).
    #[must_use]
    pub fn compaction_pending(&self, replica: u32) -> bool {
        self.shared
            .compaction
            .get(replica as usize)
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }

    /// Run `replica`'s pending compaction work, for a step that plans no grow
    /// there ([`Self::begin_step`] runs it otherwise).
    pub fn service_compaction(&self, replica: u32) {
        let mut core = self.core();
        if let Some(e) = core.engines.get_mut(replica as usize) {
            e.service_compaction();
        }
    }

    /// End the step [`Self::begin_step`] opened on every replica.
    pub fn end_step(&self) {
        let mut core = self.core();
        core.grow_path_calls += 1;
        for e in &mut core.engines {
            e.end_step();
        }
    }

    /// Grow to cover `through_token` (exclusive) with active queries from
    /// `min_q`. All or nothing.
    ///
    /// # Errors
    /// [`KvGrowError`]: out of pages, unknown request, or still loading.
    pub fn grow(&self, id: RequestId, through_token: u32, min_q: u32) -> Result<(), KvGrowError> {
        let mut core = self.core();
        Self::grow_locked(&mut core, id, through_token, min_q).map(|_| ())
    }

    /// [`Self::grow`], then how far the request reaches before another grow
    /// would change anything ([`KvGrowReach`]), so a caller can skip the
    /// grows that reach already covers.
    ///
    /// # Errors
    /// As [`Self::grow`].
    pub fn grow_reach(
        &self,
        id: RequestId,
        through_token: u32,
        min_q: u32,
    ) -> Result<KvGrowReach, KvGrowError> {
        let mut core = self.core();
        let r = Self::grow_locked(&mut core, id, through_token, min_q)?;
        Ok(core.engines[r]
            .grow_reach(step::req(id))
            .map_or(KvGrowReach::NONE, |g| KvGrowReach {
                through: g.through,
                min_q_end: g.min_q_end,
            }))
    }

    /// Prefill chunk end for a chunk asked to run to `want_end`: cut at the
    /// last page boundary of a prompt that does not end on one, so its
    /// prompt-end rung lands; otherwise `want_end`.
    #[must_use]
    pub fn chunk_hint(&self, id: RequestId, want_end: u32) -> u32 {
        let core = self.core();
        Self::replica_of(&core, id).map_or(want_end, |r| {
            core.engines[r].chunk_hint(step::req(id), want_end)
        })
    }

    /// Pages whose every token is computed: retire the forward's rungs,
    /// publish full pages, stage offload.
    pub fn commit(&self, id: RequestId, tokens: &[u32], computed: u32, phase: CommitPhase) {
        let mut core = self.core();
        let Some(r) = Self::replica_of(&core, id) else {
            return;
        };
        if let CommitPhase::Retired { forward } = phase {
            self.retire_pending_ops(&mut core, r, forward);
        }
        let eng = &mut core.engines[r];
        match phase {
            CommitPhase::Retired { forward } => {
                eng.retire(step::req(id), forward, tokens, computed);
            }
            CommitPhase::Pages => eng.commit(step::req(id), tokens, computed),
        }
    }

    /// [`Self::commit`], then the depth (`computed`, capped at the token
    /// count) below which another commit of `id` would change nothing, so a
    /// caller may skip it: no page to publish, no rung to retire. 0 for a
    /// request the cache does not hold.
    #[must_use]
    pub fn commit_reach(
        &self,
        id: RequestId,
        tokens: &[u32],
        computed: u32,
        phase: CommitPhase,
    ) -> u32 {
        let mut core = self.core();
        let Some(r) = Self::replica_of(&core, id) else {
            return 0;
        };
        if let CommitPhase::Retired { forward } = phase {
            self.retire_pending_ops(&mut core, r, forward);
        }
        let eng = &mut core.engines[r];
        match phase {
            CommitPhase::Retired { forward } => {
                eng.retire(step::req(id), forward, tokens, computed);
            }
            CommitPhase::Pages => eng.commit(step::req(id), tokens, computed),
        }
        eng.commit_reach(step::req(id))
    }

    /// Release (finish, cancel, error). Returns a lease the caller drops after
    /// the in-flight forward retires.
    #[must_use]
    pub fn release(&self, id: RequestId, why: KvRelease) -> KvLease {
        let (replica, lease, transfer) = {
            let mut core = self.core();
            core.import_origins.remove(&id.0);
            let Some(r) = core.replica_of.remove(&id.0).map(|r| r as usize) else {
                return KvLease::noop();
            };
            let why = match why {
                KvRelease::Finish => Release::Finish,
                KvRelease::Cancel => Release::Cancel,
                KvRelease::Error => Release::Error,
            };
            let lease = core.engines[r].release(step::req(id), why);
            Self::send_touches(&mut core);
            (r, lease, core.transfer.clone())
        };
        Self::handed_to_transfer(id, self.lease(replica, lease), transfer)
    }

    /// Before a release: `id`'s last step consumed `extra` tokens past its
    /// committed depth (a speculative window cut at a stop token or the output
    /// cap, after the device fed it), so its recurrent state sits after them.
    /// An empty `extra` means they are not known. The pool checkpoints the
    /// exact end only where that state matches tokens it holds.
    pub fn consumed_past_commit(&self, id: RequestId, extra: &[u32]) {
        let mut core = self.core();
        if let Some(r) = core.replica_of.get(&id.0).map(|r| *r as usize) {
            core.engines[r].consumed_past_commit(step::req(id), extra);
        }
    }

    /// Recompute-only preemption: commits full pages into the prefix cache,
    /// frees the rest and returns the lease.
    #[must_use]
    pub fn preempt(&self, id: RequestId, tokens: &[u32], computed: u32) -> KvLease {
        let (replica, lease, transfer) = {
            let mut core = self.core();
            core.import_origins.remove(&id.0);
            let Some(r) = core.replica_of.remove(&id.0).map(|r| r as usize) else {
                return KvLease::noop();
            };
            let lease = core.engines[r].preempt(step::req(id), tokens, computed);
            Self::send_touches(&mut core);
            (r, lease, core.transfer.clone())
        };
        Self::handed_to_transfer(id, self.lease(replica, lease), transfer)
    }

    /// The request's hold on the image `key`'s `rows` rows, claiming pages
    /// another request already allocated: `None` when the key is not held
    /// with exactly these rows, or the run has no embedding leaf. A request
    /// that already holds the key gets its hold back unchanged, so a
    /// chunked prefill may ask once per chunk.
    #[must_use]
    pub fn image_claim(&self, id: RequestId, key: i64, rows: u32) -> Option<KvImageHold> {
        let mut core = self.core();
        let r = Self::replica_of(&core, id)?;
        core.engines[r]
            .image_claim(step::req(id), key, rows)
            .map(|h| KvImageHold {
                pages: h.pages.iter().map(|p| p.0).collect(),
                ready: h.ready,
            })
    }

    /// Allocate the image its own pages for `rows` rows no executor has
    /// written yet, held by the request alone until [`Self::image_ready`].
    /// Call after the step's last growth: the pages spend shared units the
    /// step's grant may have counted. `None` when the pages do not fit or
    /// the run has no embedding leaf.
    #[must_use]
    pub fn image_alloc(&self, id: RequestId, key: i64, rows: u32) -> Option<KvImageHold> {
        let mut core = self.core();
        let r = Self::replica_of(&core, id)?;
        // The pool never learns which device holds which rows, so the page
        // count is the manager's to compute from the plan.
        let l = self.image_layout()?;
        let pages = rows.div_ceil(l.rows_per_device * l.devices);
        core.engines[r]
            .image_alloc(step::req(id), key, rows, pages)
            .map(|h| KvImageHold {
                pages: h.pages.iter().map(|p| p.0).collect(),
                ready: h.ready,
            })
    }

    /// The executor has written the image's rows, so a later claim sees them
    /// ready and the pages cache through their image link once no request
    /// holds them. A missing key, or one already ready, is a no-op.
    pub fn image_ready(&self, id: RequestId, key: i64) {
        let mut core = self.core();
        if let Some(r) = Self::replica_of(&core, id) {
            core.engines[r].image_ready(key);
        }
    }

    /// Drop the request's hold on the image. A request that does not hold
    /// the key, or an unindexed key, is a no-op.
    pub fn image_release(&self, id: RequestId, key: i64) {
        let mut core = self.core();
        if let Some(r) = Self::replica_of(&core, id) {
            core.engines[r].image_release(step::req(id), key);
        }
    }

    /// Release every image the request holds whose key is not in `keep`, as
    /// [`Self::image_release`] does: a chunked prefill drops the images its
    /// remaining tokens no longer name.
    pub fn image_retain(&self, id: RequestId, keep: &[i64]) {
        let mut core = self.core();
        if let Some(r) = Self::replica_of(&core, id) {
            core.engines[r].image_retain(step::req(id), keep);
        }
    }

    /// Per-step device inputs and copy/zero ops for this batch. Stamps each
    /// row's forward on the recurrent rung machine. The split-K dispatch
    /// records are sized for the SM count the manager was built with.
    #[allow(clippy::must_use_candidate)]
    pub fn build_step(&self, batch: &BatchView<'_>) -> KvStepInputs {
        let replica = {
            let core = self.core();
            let mut replicas = batch
                .rows
                .iter()
                .filter_map(|r| Self::replica_of(&core, r.id));
            let first = replicas.next().unwrap_or(0);
            assert!(
                replicas.all(|r| r == first),
                "a batch holds the rows of one DP replica; use build_step_for per replica"
            );
            u32::try_from(first).expect("replica index")
        };
        UnifiedKvCache::build_step_for(self, replica, batch)
    }

    /// Whether a cross-replica copy fence is still outstanding: the cache has
    /// pins to release on a later [`Self::poll`], so a driver about to park
    /// must keep polling.
    #[must_use]
    pub fn peer_fences_outstanding(&self) -> bool {
        let core = self.core();
        !core.fences.is_empty()
            || !core.mirror_fences.is_empty()
            || core
                .engines
                .iter()
                .any(|e| Engine::side_copies_queued(e) || e.sparse_jobs_in_flight() > 0)
    }

    /// Submit the side-stream peer copies admissions queued, with no step to
    /// launch (an engine whose only work is waiting for them).
    pub fn issue_peer_copies(&self) {
        self.issue_side_copies(None);
    }

    /// Tier completions, failed loads (ids to recompute), finished offloads.
    #[allow(clippy::must_use_candidate)]
    pub fn poll(&self) -> KvEvents {
        let mut core = self.core();
        Self::poll_fences(&mut core);
        self.poll_sparse_mirrors(&mut core);
        if let Some(b) = core.backend.clone() {
            for c in b.poll() {
                match c {
                    TierCompletion::Load {
                        replica,
                        id,
                        ok,
                        landed,
                        remote,
                    } => {
                        let remote = if core.peer_writeback {
                            remote
                                .into_iter()
                                .map(|(leaf, ids)| {
                                    (leaf, ids.into_iter().map(pool::LittleId).collect())
                                })
                                .collect()
                        } else {
                            Vec::new()
                        };
                        core.engines[replica as usize]
                            .load_finished(id, pool::LoadOutcome { ok, landed, remote });
                    }
                    TierCompletion::Save { replica, id, ok } => {
                        let bytes = core.pending_save_bytes.remove(&(replica, id));
                        if ok {
                            core.tier_saved_bytes += bytes.unwrap_or(0);
                        }
                        core.engines[replica as usize].save_done(id, ok);
                    }
                }
            }
            // Before the tick, so a doomed load's request rolls back in this
            // poll rather than at its cordon deadline.
            for (replica, id) in b.take_doomed() {
                core.engines[replica as usize].load_doomed(id);
            }
            Self::send_touches(&mut core);
        }
        let now = core.started.elapsed().as_secs();
        let mut out = KvEvents::default();
        for e in &mut core.engines {
            e.tier_tick(now);
            for ev in e.take_events() {
                match ev {
                    pool::Event::LoadLanded { req } => out.landed.push(RequestId(req.0)),
                    pool::Event::LoadFailed { req, cached_tokens } => {
                        out.failed.push((RequestId(req.0), cached_tokens));
                    }
                }
            }
        }
        out
    }

    /// Flush staged saves to the tier (once per scheduler step).
    pub fn flush_saves(&self) {
        let mut core = self.core();
        let Some(b) = core.backend.clone() else {
            return;
        };
        let mut staged: Vec<(u32, Vec<pool::SaveItem>)> = Vec::new();
        for (r, e) in core.engines.iter_mut().enumerate() {
            e.save_before_evict();
            let replica = u32::try_from(r).expect("replica index");
            staged.push((replica, e.take_saves()));
        }
        for (replica, items) in &staged {
            for item in items {
                // The bytes count when the post lands, so they wait with the
                // save: a refused post completes having moved nothing.
                core.pending_save_bytes.insert(
                    (*replica, item.id),
                    self.shared.layout.leaves[item.leaf.index()].stride,
                );
                b.start_save(*replica, item);
            }
        }
        // Every replica's saves are staged before any replica flushes, so a
        // flush holds a save behind a write-back another replica staged in
        // this step.
        for (replica, _) in &staged {
            b.flush_saves(*replica);
        }
    }

    /// Whether every demand can be allocated now, one replica pool at a time.
    #[must_use]
    pub fn can_satisfy(&self, replica: u32, demand: &[KvDemand]) -> bool {
        let mut core = self.core();
        core.grow_path_calls += 1;
        core.engines[replica as usize].can_satisfy(&step::pool_demand(demand))
    }

    /// The import twin of the [`Self::try_admit`] gate: whether an import of
    /// the first `admit.through` tokens fits now on `admit.replica` with
    /// `reserves`. It prices the pages [`Self::start_import`] lands, past the
    /// prefix it claims with `reuse`, plus the import's own decode reserve.
    /// `keys` are the prompt's prefix page keys when the caller has them.
    /// `admit.tier` and `admit.hint` are ignored.
    #[must_use]
    pub fn can_admit_import(
        &self,
        admit: &KvAdmit<'_>,
        keys: Option<&[page_hash::PageKey]>,
        reuse: bool,
        reserves: &[KvDemand],
    ) -> bool {
        let core = self.core();
        let r = admit.replica as usize;
        assert!(r < core.engines.len(), "replica {r} does not exist");
        let demand = step::pool_demand(reserves);
        let prompt = (admit.tokens, admit.media, admit.through);
        let peer = self.probe_import_peers(&core, r, prompt, keys, reuse);
        let a = Admit {
            id: step::req(admit.id),
            tokens: admit.tokens,
            media: admit.media,
            through: admit.through,
            presence: None,
            peer: peer.as_ref().map(|(_, p)| p),
        };
        let ctx = pool::AdmitCtx {
            reserves: Some(&demand),
            keys,
            ..pool::AdmitCtx::import(reuse)
        };
        core.engines[r].admit_fits(&a, &ctx)
    }

    /// The pages `q` would take on `replica`.
    #[must_use]
    pub fn demand_for(&self, replica: u32, q: &KvDemandQuery) -> KvDemand {
        let mut core = self.core();
        core.grow_path_calls += 1;
        let pq = step::query(q);
        step::demand(&core.engines[replica as usize].demand_for(&pq))
    }

    #[must_use]
    pub fn stats(&self) -> KvStats {
        let core = self.core();
        let pool_bytes = self.shared.layout.pool_bytes;
        let mut stats = step::stats(&core.engines, &self.shared.names, pool_bytes);
        stats.tier_lookups_cordoned = core.tier_lookup_events[0];
        stats.tier_lookups_deferred = core.tier_lookup_events[1];
        stats.tier_lookups_reasked = core.tier_lookup_events[2];
        stats.tier_saved_bytes = core.tier_saved_bytes;
        stats.tier_loaded_bytes = core.tier_loaded_bytes;
        if let Some(backend) = &core.backend {
            stats.tier_lookups_given_up = backend.lookups_given_up();
            let holds = backend.writeback_holds();
            stats.peer_writeback_held_offloads = holds.held;
            stats.peer_writeback_hold_ms = holds.held_ms;
            stats.peer_writeback_hold_expired = holds.expired;
        }
        stats.cross_replica_pages_copied = core.peer_pages_copied;
        stats.cross_replica_bytes_copied = core.peer_bytes_copied;
        stats.cross_replica_side_batches = core.peer_side_batches;
        stats
    }

    /// `replica`'s pages per leaf after the decode reserves of `decoding`
    /// (each priced as [`Self::demand_for`] would, under the one lock this
    /// read takes, so a quiet step's gauges stay off the grow path), and with
    /// `unwritten` the held pages nothing has written yet. Telemetry only.
    #[must_use]
    pub fn replica_pages(
        &self,
        replica: u32,
        decoding: &[KvDemandQuery],
        unwritten: bool,
    ) -> engine_core::ReplicaPages {
        let core = self.core();
        let e = &core.engines[replica as usize];
        let reserves: Vec<KvDemand> = decoding
            .iter()
            .map(|q| step::demand(&e.demand_for(&step::query(q))))
            .collect();
        engine_core::ReplicaPages {
            used: e.usage().leaves.iter().map(|l| l.active).collect(),
            headroom: e.headroom(&step::pool_demand(&reserves)),
            unwritten: unwritten.then(|| e.unwritten_pages()),
        }
    }

    /// Whether `replica` has a free seat: an admission there would not be
    /// refused [`KvRefusal::Seats`]. Lets the scheduler skip an admission
    /// attempt (its prefix hash and fit checks) that can only be refused.
    #[must_use]
    pub fn seat_free(&self, replica: u32) -> bool {
        let core = self.core();
        let e = &core.engines[replica as usize];
        e.seated() < e.plan().max_batch_size as usize
    }

    /// Sparse offload (Hybrid `HiSparse`): lease a hot region to every decoding
    /// request of `replica` that can hold one, longest request first. Called
    /// once per step before the grow loop, so a lease may evict cached prefix
    /// pages but never competes with the step's own growth. Returns how many
    /// regions were leased. Without a sparse-offload leaf, this and the two
    /// calls below are no-ops.
    #[must_use]
    pub fn lease_sparse_hot_regions(&self, replica: u32) -> u32 {
        let mut core = self.core();
        core.engines[replica as usize].lease_sparse_hot_regions()
    }

    /// Sparse offload: give up cold device pages of `replica` from requests
    /// that already hold a hot region until `deficit_pages` are covered, so a
    /// grow that came up short can retry instead of preempting a row. Pages a
    /// launched, unretired forward still reads come back at its retirement
    /// and are reported in [`KvSparseReclaim::freed_at_retire`].
    #[must_use]
    pub fn reclaim_sparse(&self, replica: u32, deficit_pages: u32) -> KvSparseReclaim {
        let mut core = self.core();
        let freed = core.engines[replica as usize].reclaim_sparse(deficit_pages);
        let counts = &mut core.sparse_reclaims[replica as usize];
        counts.0 += 1;
        // A page counts at the reclaim that commits its release, not when it
        // later leaves the device: a reclaim that outlives a launched forward
        // commits its pages in `freed_at_retire` and they leave when the
        // reading forward retires, and each page is committed on exactly one
        // of the two paths, so their sum is every page this call released.
        counts.1 += u64::from(freed.freed_now) + u64::from(freed.freed_at_retire);
        KvSparseReclaim {
            freed_now: freed.freed_now,
            freed_at_retire: freed.freed_at_retire,
        }
    }

    /// Sparse offload usage of `replica`'s pool, for the per-replica gauges.
    #[must_use]
    pub fn sparse_stats(&self, replica: u32) -> KvSparseStats {
        let core = self.core();
        let r = replica as usize;
        let stats = core.engines[r].sparse_stats();
        let (reclaim_calls, released_pages) = core.sparse_reclaims[r];
        KvSparseStats {
            host_pages_in_use: stats.host_pages_in_use,
            mirrored_pages: stats.mirrored_pages,
            hot_regions: stats.hot_regions,
            reclaim_calls,
            released_pages,
            mirror_bytes: core.sparse_mirror_bytes[r],
        }
    }

    /// Tokens of `tokens` resident locally as one joint prefix.
    #[must_use]
    pub fn resident_prefix_pages(
        &self,
        replica: u32,
        tokens: &[u32],
        media: &[MediaHashSpan],
    ) -> u32 {
        let core = self.core();
        core.engines[replica as usize].resident_prefix_pages(tokens, media)
    }

    /// [`Self::resident_prefix_pages`] of a `tokens`-long sequence from its
    /// chained page keys (`page_hash::hash_pages_with_media` of the same
    /// tokens and media, e.g. a request's `prefix_keys`), so a caller that
    /// asks every tick for a queued request need not re-hash its prompt.
    /// `None` when the keys cannot answer it (too few for the sequence, or a
    /// manager without a keyed lookup): the caller then asks with the tokens.
    #[must_use]
    pub fn resident_prefix_pages_keyed(
        &self,
        replica: u32,
        keys: &[page_hash::PageKey],
        tokens: usize,
    ) -> Option<u32> {
        let core = self.core();
        core.engines[replica as usize].resident_prefix_pages_keyed(keys, tokens)
    }

    /// Pages of `tokens` an admission on `replica` starts from: the prefix it
    /// holds itself plus, with cross-replica copies on, the pages a peer
    /// copies in (the union of every replica's residency). The first chunk is
    /// sized from this, not from [`Self::resident_prefix_pages`], so a peer
    /// hit does not clamp the first step to one token.
    #[must_use]
    pub fn admit_prefix_pages(&self, replica: u32, tokens: &[u32], media: &[MediaHashSpan]) -> u32 {
        let core = self.core();
        if !self.peer_active(&core) {
            return core.engines[replica as usize].resident_prefix_pages(tokens, media);
        }
        let keys = self.admit_keys(&core, replica as usize, tokens, media);
        let local = core.engines[replica as usize]
            .resident_prefix_pages_keyed(&keys, tokens.len())
            .unwrap_or(0);
        Self::assumed_hit(&core, &keys, tokens.len(), local)
    }

    /// [`Self::admit_prefix_pages`] from chained page keys, as
    /// [`Self::resident_prefix_pages_keyed`].
    #[must_use]
    pub fn admit_prefix_pages_keyed(
        &self,
        replica: u32,
        keys: &[page_hash::PageKey],
        tokens: usize,
    ) -> Option<u32> {
        let core = self.core();
        let local = core.engines[replica as usize].resident_prefix_pages_keyed(keys, tokens)?;
        if !self.peer_active(&core) {
            return Some(local);
        }
        Some(Self::assumed_hit(&core, keys, tokens, local))
    }

    /// DP placement: how much of the prompt each of `degree` replicas could
    /// reuse: every replica's own prefix and, with cross-replica copies on,
    /// the union of their residency.
    #[must_use]
    pub fn dp_prefix_hits(
        &self,
        degree: usize,
        tokens: &[u32],
        media: &[MediaHashSpan],
    ) -> DpPrefixHits {
        let core = self.core();
        let n = degree.min(core.engines.len());
        // Hashed once for every replica.
        let keys = self.admit_keys(&core, 0, tokens, media);
        let local = (0..n)
            .map(|r| {
                core.engines[r]
                    .resident_prefix_pages_keyed(&keys, tokens.len())
                    .unwrap_or(0)
            })
            .collect();
        let union = self
            .peer_active(&core)
            .then(|| {
                let engines: Vec<&Engine> = core.engines.iter().collect();
                pool::union_hit_pages(&engines, &keys, tokens.len())
            })
            .flatten();
        DpPrefixHits { local, union }
    }

    /// [`Self::dp_prefix_hits`] of a `tokens`-long sequence from its chained
    /// page keys, as [`Self::resident_prefix_pages_keyed`]. Placement prices
    /// every queued request on every tick, so this spares it re-hashing each
    /// prompt. `None` when the keys cannot answer it: the caller then asks
    /// with the tokens.
    #[must_use]
    pub fn dp_prefix_hits_keyed(
        &self,
        degree: usize,
        keys: &[page_hash::PageKey],
        tokens: usize,
    ) -> Option<DpPrefixHits> {
        let core = self.core();
        let n = degree.min(core.engines.len());
        let local = (0..n)
            .map(|r| core.engines[r].resident_prefix_pages_keyed(keys, tokens))
            .collect::<Option<Vec<_>>>()?;
        let union = self
            .peer_active(&core)
            .then(|| {
                let engines: Vec<&Engine> = core.engines.iter().collect();
                pool::union_hit_pages(&engines, keys, tokens)
            })
            .flatten();
        Some(DpPrefixHits { local, union })
    }

    pub fn reset_prefix_cache(&self) -> usize {
        let (evicted, backend) = {
            let mut core = self.core();
            let evicted = core
                .engines
                .iter_mut()
                .map(Engine::reset_prefix_cache)
                .sum();
            (evicted, core.backend.clone())
        };
        // The tier's levels go too, or the next request reloads what the reset
        // dropped. Outside the core lock: a tier drains its in-flight
        // transfers before it clears.
        if let Some(backend) = backend {
            backend.reset_prefix_cache();
        }
        evicted
    }

    /// DP: huge pages `replica` could still retype, pristine or evictable.
    #[must_use]
    pub fn replica_free_huge_pages(&self, replica: u32) -> u64 {
        let u = self.core().engines[replica as usize].usage();
        u.pristine + u.evictable
    }

    /// DP: what placing an import of `through` tokens of `tokens` on
    /// `replica` would cost, claiming nothing: the resident prefix an import
    /// with `reuse` claims there, and [`Self::replica_free_huge_pages`] left
    /// once the import lands with that prefix claimed. `keys` are the
    /// prompt's prefix page keys when the caller has them. An import ranks
    /// replicas by it.
    #[must_use]
    pub fn import_placement(
        &self,
        replica: u32,
        tokens: &[u32],
        media: &[MediaHashSpan],
        keys: Option<&[page_hash::PageKey]>,
        through: u32,
        reuse: bool,
    ) -> ImportPlacement {
        let core = self.core();
        let r = replica as usize;
        // A peer's pages are priced as the copies they become: the same
        // joint hit an import admission claims.
        let peer = self.probe_import_peers(&core, r, (tokens, media, through), keys, reuse);
        let fit = core.engines[r].import_placement(
            &Admit {
                id: pool::spec::ReqId(u64::MAX),
                tokens,
                media,
                through,
                presence: None,
                peer: peer.as_ref().map(|(_, p)| p),
            },
            keys,
            reuse,
        );
        ImportPlacement {
            hit_pages: fit.hit,
            local_hit_pages: fit.local,
            free_huge_pages: fit.free_huge_pages,
        }
    }

    /// DP: the huge pages of `replica`'s pool.
    #[must_use]
    pub fn replica_huge_pages(&self, replica: u32) -> u64 {
        u64::from(self.core().engines[replica as usize].plan().huge_pages)
    }

    /// Disagg export: pinned pages charged to the request (design 3.14).
    /// `None` when unsupported.
    #[must_use]
    pub fn export(&self, id: RequestId, _tokens: &[u32]) -> Option<KvExport> {
        // A page still awaiting a peer copy is not exported (`pin_request`
        // refuses it) rather than handed out unwritten.
        let mut core = self.core();
        let r = Self::replica_of(&core, id)?;
        Self::poll_fences(&mut core);
        let eng = &mut core.engines[r];
        let lease = eng.pin_request(step::req(id))?;
        let req = eng.request(step::req(id))?;
        let leaves = eng
            .plan()
            .leaves
            .iter()
            .filter(|l| {
                matches!(
                    l.class.kind(),
                    pool::spec::LeafKind::Full | pool::spec::LeafKind::Window { .. }
                )
            })
            .map(|l| {
                // A window page the forward left unwritten goes out as the
                // null page, which keeps the slots aligned and fails an
                // export whose reader would read it (`snapshot_from_export`).
                let pages: Vec<u32> = (0..)
                    .zip(&req.slots[l.id.index()].pages)
                    .map(|(slot, p)| {
                        if eng.window_page_unwritten(step::req(id), l.id, slot) {
                            0
                        } else {
                            p.0
                        }
                    })
                    .collect();
                let restored = (0..pages.len())
                    .map(|p| eng.page_restored(step::req(id), l.id, p))
                    .collect();
                KvLeafPages {
                    leaf: step::core_leaf(l.id),
                    pages,
                    restored,
                }
            })
            .collect();
        let rows = Self::handoff_rows(eng, req)?;
        let mut leaves: Vec<KvLeafPages> = leaves;
        leaves.extend(rows.into_iter().map(|(leaf, row)| KvLeafPages {
            leaf: step::core_leaf(leaf),
            pages: vec![row],
            restored: vec![false],
        }));
        let keys = req.keys.clone();
        drop(core);
        Some(KvExport {
            replica: r,
            leaves,
            keys,
            lease: self.lease(r, Some(lease)),
        })
    }

    /// Disagg import: the transfer started by [`start_import`](Self::start_import)
    /// landed. Publishes the request's full pages to the prefix cache and
    /// reports its cached depth.
    #[allow(clippy::must_use_candidate)]
    pub fn import(&self, op: ImportOp<'_>) -> ImportResult {
        if !self.holds(op.id) {
            return ImportResult::Refused(format!("request {} is not seated", op.id.0));
        }
        let imported = op
            .imported
            .min(u32::try_from(op.tokens.len()).unwrap_or(u32::MAX));
        // The transfer wrote the pages: they count as computed, and the full
        // ones publish to the prefix cache under their chain keys, restored
        // ones marked first so write-through skips them.
        self.apply_import_origins(op.id, imported);
        self.commit(op.id, op.tokens, imported, CommitPhase::Pages);
        ImportResult::Imported {
            cached_tokens: imported,
        }
    }

    /// Progress the transfer connector (design 3.14): drop the leases of
    /// exports a reader released or whose lease ran out, renew pending
    /// imports' leases, and report the imports that finished.
    #[must_use]
    pub fn poll_transfers(&self) -> TransferPoll {
        let Some(transfer) = self.transfer() else {
            return TransferPoll::default();
        };
        let mut out = TransferPoll::default();
        for (id, outcome) in transfer.poll() {
            match outcome {
                ImportOutcome::Landed => out.completed.push(id),
                ImportOutcome::Failed(err) => out.failed.push((id, err)),
            }
        }
        out
    }

    /// What the attached transfer connector can do, for `GetModelInfo`.
    /// `None` without one.
    #[must_use]
    pub fn transfer_capabilities(&self) -> Option<DisaggCapabilities> {
        self.transfer().map(|t| t.capabilities())
    }

    /// Whether a new export may be taken. An export's pages are the exporting
    /// request's own (already in its demand), so the unified manager has no
    /// export cap and only reports whether a connector is attached.
    ///
    /// # Errors
    /// [`KvTransferError::Unsupported`] without a transfer connector.
    pub fn export_admission(&self) -> Result<(), KvTransferError> {
        self.transfer()
            .map(|_| ())
            .ok_or(KvTransferError::Unsupported)
    }

    /// Pin `id`'s pages for a reader and mint the handle it imports through,
    /// for the prompt `tokens`. Call once the prompt's KV is final and before
    /// the request is released; the release hands the connector its hold.
    ///
    /// # Errors
    /// [`KvTransferError`] when no handle can be minted; the router then
    /// serves the request locally.
    pub fn export_handle(
        &self,
        id: RequestId,
        tokens: &[i64],
        lease: Option<Duration>,
        images: &[engine_core::request::RequestImage],
    ) -> Result<Arc<[u8]>, KvTransferError> {
        let transfer = self.transfer().ok_or(KvTransferError::Unsupported)?;
        let export = self.export(id, &[]).ok_or(KvTransferError::NotResident)?;
        transfer.export(id, export, tokens, lease, images)
    }

    /// Release the export `handle` names before its lease runs out. Whether a
    /// held lease was dropped. Idempotent; callable from any thread.
    #[must_use]
    pub fn release_export(&self, handle: &[u8]) -> bool {
        self.transfer().is_some_and(|t| t.release_export(handle))
    }

    /// Validate `handle` against `tokens`, the importing request's whole
    /// prompt, and keep the exporter's lease alive while the request waits for
    /// pages. Returns how many prompt tokens the handle delivers.
    ///
    /// # Errors
    /// [`KvTransferError`] when the handle cannot serve this request.
    pub fn plan_import(
        &self,
        id: RequestId,
        handle: &[u8],
        tokens: &[i64],
        images: &[engine_core::request::RequestImage],
    ) -> Result<usize, KvTransferError> {
        let transfer = self.transfer().ok_or(KvTransferError::Unsupported)?;
        let imported = transfer.plan_import(id, handle, tokens, images)?;
        // The request decodes its last prompt token itself.
        if imported == 0 || imported >= tokens.len() {
            transfer.abort_import(id);
            return Err(KvTransferError::TokenMismatch);
        }
        Ok(imported)
    }

    /// Claim landing pages for a planned import of `imported` tokens of
    /// `tokens` on `replica` and start the transfer into them. The request is
    /// seated (it holds a seat and its pages) until it is released.
    ///
    /// With `reuse` (and a connector that reads a suffix of a handle), the
    /// request first claims the prefix its own device cache holds, at most
    /// all but the last imported page, and the transfer reads only the rest.
    /// With cross-replica prefix copies on, the pages a peer replica holds
    /// join that prefix: they are copied in, as for an admission, and
    /// `source_reserves` (the decode reserves of each replica) keep the
    /// copies from starving a source. Returns the prompt tokens reused that
    /// way, a multiple of the page size; 0 without `reuse`.
    ///
    /// The landing pages leave room for `reserves`, the decode reserves of
    /// the rows already running on `replica`, as
    /// [`try_admit`](Self::try_admit) does for an admission.
    ///
    /// # Errors
    /// [`KvTransferError::NoCapacity`]: nothing was claimed, retry later. Any
    /// other error leaves nothing claimed either.
    #[allow(clippy::too_many_arguments)]
    pub fn start_import(
        &self,
        id: RequestId,
        tokens: &[u32],
        media: &[MediaHashSpan],
        imported: u32,
        replica: u32,
        reuse: bool,
        reserves: &[KvDemand],
        source_reserves: &[Vec<KvDemand>],
    ) -> Result<u32, KvTransferError> {
        let transfer = self.transfer().ok_or(KvTransferError::Unsupported)?;
        // Reusing a prefix leaves the transfer a suffix of each group to read.
        let reuse = reuse && transfer.reads_suffix_for(id);
        let (reused, targets) = {
            let mut core = self.core();
            let r = replica as usize;
            assert!(r < core.engines.len(), "replica {r} does not exist");
            // The pages a peer holds are copied in and the transfer writes
            // only past them, as past a local hit. A source whose decode
            // reserves the pins would starve is not used.
            let mut peer =
                self.probe_import_peers(&core, r, (tokens, media, imported), None, reuse);
            if let Some((keys, p)) = &peer {
                let starved = Self::starved_sources(&core, r, keys, p, None, source_reserves);
                if !starved.is_empty() {
                    let kept = p.without_replicas(&starved);
                    peer = Some((keys.clone(), kept)).filter(|(_, p)| !p.is_empty());
                }
            }
            let adm = Admit {
                id: step::req(id),
                tokens,
                media,
                through: imported,
                presence: None,
                peer: peer.as_ref().map(|(_, p)| p),
            };
            let admitted = core.engines[r]
                .try_admit(
                    &adm,
                    pool::AdmitCtx {
                        reserves: Some(&step::pool_demand(reserves)),
                        ..pool::AdmitCtx::import(reuse)
                    },
                )
                .map_err(|_| KvTransferError::NoCapacity)?;
            // Each source page is read-pinned until its copy executed, as for
            // an admission.
            for c in &admitted.peer_copies {
                core.engines[c.src.replica as usize].pin_peer_read(c.leaf, c.src.id);
            }
            core.replica_of.insert(id.0, replica);
            let reused = admitted.cached_tokens;
            let read_from = (reused / self.shared.plan.page_size) as usize;
            let groups =
                Self::transfer_groups(&core, &self.shared.plan, r, id, imported, read_from);
            let targets = groups.map(|groups| ImportTargets {
                num_tokens: imported as usize,
                replica: r,
                groups,
            });
            (reused, targets)
        };
        let Some(targets) = targets else {
            drop(self.release(id, KvRelease::Cancel));
            return Err(KvTransferError::NoCapacity);
        };
        let origins = transfer.import_origins(id);
        if let Err(err) = transfer.start_import(id, &targets) {
            // Nothing was posted, so no transfer writes these pages.
            drop(self.release(id, KvRelease::Cancel));
            return Err(err);
        }
        // Slots the import leaves unwritten, a decoder-only group's (a drafter
        // with no context shipped) or the head below a window it ships, hold
        // no context for the imported tokens: zero them so the drafter reads
        // nothing rather than what an earlier request left there.
        let unwritten: Vec<(pool::spec::LeafId, usize)> = self
            .shared
            .plan
            .leaves
            .iter()
            .filter(|l| {
                matches!(
                    l.class.kind(),
                    pool::spec::LeafKind::Full | pool::spec::LeafKind::Window { .. }
                )
            })
            .enumerate()
            .filter_map(|(group, l)| match transfer.first_written_slot(id, group) {
                Some(0) => None,
                Some(first) => Some((l.id, first)),
                None => Some((l.id, usize::MAX)),
            })
            .collect();
        let mut core = self.core();
        for (leaf, below) in unwritten {
            core.engines[replica as usize].zero_leaf_pages(step::req(id), leaf, below);
        }
        core.import_origins.insert(id.0, origins);
        Ok(reused)
    }

    /// Whether the planned import's connector can read a suffix of its handle.
    #[must_use]
    pub fn can_reuse_import(&self, id: RequestId) -> bool {
        self.transfer().is_some_and(|t| t.reads_suffix_for(id))
    }

    /// Abandon `id`'s import, planned or in flight. The caller then releases
    /// the request; a transfer already posted keeps its pages held through
    /// the connector until it settles.
    pub fn abort_import(&self, id: RequestId) {
        self.core().import_origins.remove(&id.0);
        if let Some(t) = self.transfer() {
            t.abort_import(id);
        }
    }

    /// Whether an import transfer is in flight, so an idle driver polls at a
    /// short interval instead of parking.
    #[must_use]
    pub fn imports_in_flight(&self) -> bool {
        self.transfer().is_some_and(|t| t.imports_in_flight())
    }

    /// Whether anything is held or in flight at the transfer connector
    /// (exports a reader may still read, imports posted), so an idle engine
    /// keeps polling it.
    #[must_use]
    pub fn transfers_pending(&self) -> bool {
        self.transfer().is_some_and(|t| t.pending())
    }

    /// Whether a leaked read past its quarantine is still pending at the
    /// transfer connector. Not part of [`Self::transfers_pending`], so an idle
    /// engine still parks; the shutdown drain waits for it, since a NIC may
    /// still write its pages.
    #[must_use]
    pub fn transfers_settling(&self) -> bool {
        self.transfer().is_some_and(|t| t.settling())
    }

    /// [`Self::try_admit`] of the first chunk through `req.through`, with
    /// nothing reserved.
    ///
    /// # Errors
    /// As [`Self::try_admit`].
    pub fn admit(&self, req: &KvAdmit<'_>) -> Result<Admitted, KvRefusal> {
        self.try_admit(req, &KvAdmitCtx::default()).map(|(a, _)| a)
    }

    /// The depth a claim made now starts from: [`Self::admit_prefix_pages_keyed`]
    /// (the replica's own prefix and the pages a peer copies in) or, when
    /// deeper, the run an answered tier lookup for `id` would load. `None`
    /// when the keys cannot answer the resident run.
    ///
    /// Both runs are prefixes of the same key chain, so their union is the
    /// deeper one. The tier run is capped like the resident one: a claim
    /// computes at least one token.
    #[must_use]
    pub fn admit_prefix_pages_tiered(
        &self,
        replica: u32,
        id: RequestId,
        keys: &[page_hash::PageKey],
        tokens: usize,
    ) -> Option<u32> {
        let resident = self.admit_prefix_pages_keyed(replica, keys, tokens)?;
        let Some(tier) = self.prefetched_tier_pages(replica, id, keys) else {
            return Some(resident);
        };
        let page = self.page_size().max(1);
        let cap = u32::try_from(tokens.saturating_sub(1) / page).unwrap_or(u32::MAX);
        Some(resident.max(tier.min(cap)))
    }
}

impl UnifiedKvCache {
    /// Allocate one arena per device and create every leaf view
    /// (`create_view_at`). Calling twice is a bug and panics.
    ///
    /// # Errors
    /// [`KvError`] when the layout does not fit the arena.
    pub fn allocate(&self, rt: &mut dyn RuntimeBridge) -> Result<(), KvError> {
        let s = &self.shared;
        // A reserved arena backs only the pool; its views span the reference.
        let arena = if s.reserved {
            Arena::allocate_growable(
                rt,
                &s.layout,
                &s.bindings,
                s.derived.n_devices,
                s.layout.pool_bytes,
            )?
        } else {
            Arena::allocate(rt, &s.layout, &s.bindings, s.derived.n_devices)?
        };
        assert!(
            self.arena_cell().set(arena).is_ok(),
            "UnifiedKvCache::allocate called twice"
        );
        self.attach_copier(rt);
        Ok(())
    }

    /// The leaf's view on `device` (registration order).
    ///
    /// # Panics
    /// Before `allocate`.
    #[must_use]
    pub fn leaf_view(&self, leaf: LeafId, device: usize) -> &TensorHandle {
        self.arena().view(leaf, device)
    }

    /// Stride, rows per page and null id of the leaf's view.
    #[must_use]
    pub fn leaf_binding(&self, leaf: LeafId) -> &LeafDeviceBinding {
        &self.shared.bindings[leaf.index()]
    }

    /// Every leaf's binding, in leaf-id order.
    #[must_use]
    pub fn leaf_bindings(&self) -> &[LeafDeviceBinding] {
        &self.shared.bindings
    }

    /// Where an image's rows live in the embedding leaf: `None` without
    /// one. The leaf is no graph input, so the executor maps a hold's rows
    /// to device bytes through this.
    #[must_use]
    pub fn image_layout(&self) -> Option<KvImageLayout> {
        let s = &self.shared;
        let leaf = s
            .plan
            .leaves
            .iter()
            .find(|l| l.class.kind() == LeafKind::Embedding)?;
        let bytes = s.plan.layout.as_ref()?.leaves[leaf.id.index()];
        Some(KvImageLayout {
            leaf: LeafId(leaf.id.0),
            stride_bytes: bytes.stride,
            rows_per_device: u32::try_from(bytes.data_bytes / bytes.row_bytes).ok()?,
            // A DP replica's devices hold a page's rows in shards; the pool
            // itself never knows the split.
            devices: u32::try_from(s.derived.n_devices / s.derived.replicas).ok()?,
        })
    }
}

/// Whether a leaf a graph reads pages past its data. The embedding leaf
/// holds whole rows of its stride and no graph reads it, so its stride never
/// counts.
fn pads_graph_leaves(plan: &pool::Plan) -> bool {
    plan.layout.as_ref().is_some_and(|l| {
        plan.leaves
            .iter()
            .zip(&l.leaves)
            .any(|(leaf, b)| leaf.class.kind() != LeafKind::Embedding && b.stride != b.data_bytes)
    })
}

/// `copies` with each run that is contiguous in both the source and the
/// destination merged into one range: a request's landing pages sit side by
/// side in a huge page, and so often do the peer pages they copy.
fn merge_copies(mut copies: Vec<ArenaCopy>) -> Vec<ArenaCopy> {
    copies.sort_unstable_by_key(|c| c.dst_offset);
    let mut out: Vec<ArenaCopy> = Vec::with_capacity(copies.len());
    for c in copies {
        match out.last_mut() {
            Some(l)
                if l.src_device == c.src_device
                    && l.dst_offset + l.len as u64 == c.dst_offset
                    && l.src_offset + l.len as u64 == c.src_offset =>
            {
                l.len += c.len;
            }
            _ => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod merge_copies_tests {
    use engine_core::ArenaCopy;

    use super::merge_copies;

    fn copy(dst_offset: u64, src_device: usize, src_offset: u64) -> ArenaCopy {
        ArenaCopy {
            dst_offset,
            src_device,
            src_offset,
            len: 0x100,
        }
    }

    #[test]
    fn a_run_contiguous_on_both_sides_merges() {
        assert_eq!(
            merge_copies(vec![copy(0x100, 1, 0x900), copy(0, 1, 0x800)]),
            vec![ArenaCopy {
                len: 0x200,
                ..copy(0, 1, 0x800)
            }]
        );
    }

    #[test]
    fn the_same_offsets_on_another_source_device_stay_apart() {
        let copies = vec![copy(0, 1, 0x800), copy(0x100, 2, 0x900)];
        assert_eq!(merge_copies(copies.clone()), copies);
    }
}
