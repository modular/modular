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
//! The scheduler-facing surface of the unified (Jenga-style) KV memory
//! manager: the value types `engine-kv`'s `UnifiedKvCache` takes and
//! returns, leaf declarations and the memory budget (design
//! `docs/design/jenga_kv.md`, 3.1, 3.3, 3.10 to 3.12, 9.4 decision I1).
//!
//! Type ownership (decision I1): `engine-kv` depends on `engine-core`, so this
//! module never names `engine_kv::pool` types. `engine_kv::pool` has its own
//! pure mirrors (`LeafId`, `Demand`, `Refusal`, ...) with no `engine-core`
//! import, and the `engine-kv` adapter converts between the two sets.
//!
//! The registry declares leaves through [`LeafDecl`]: kind, role, window,
//! coupling and where the leaf's geometry lives in [`ModelParams`]
//! ([`LeafSource`]), but **no sizing**. Bytes, the planner and the
//! `KvSpec` derivation are adapter code (step 4).

use std::{fmt, num::NonZeroU32, sync::Arc};

use page_hash::{MediaHashSpan, PageKey};
use smallvec::SmallVec;

use crate::{
    Dtype, KvStorage, ModelParams, RequestId, config::Config, disagg::KvTransferError,
    ready_batch::KVCacheInputs,
};

// ---------------------------------------------------------------------------
// Leaves
// ---------------------------------------------------------------------------

/// Index of a leaf in a model's leaf list (declaration order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LeafId(pub u16);

impl LeafId {
    /// The leaf as an index into per-leaf tables.
    #[must_use]
    pub fn index(self) -> usize {
        usize::from(self.0)
    }
}

/// What a leaf holds, and therefore how it is demanded, reclaimed and hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafDeclKind {
    /// Full attention: every page of the sequence stays resident.
    Full,
    /// Sliding window of `tokens`: pages older than the window are reclaimed.
    Window { tokens: u32 },
    /// Recurrent conv or state: one live page per request plus checkpoints.
    Recurrent,
    /// Per-request scratch (spec ring): never cached or hashed.
    Scratch,
    /// Image embedding rows shared across requests by an i64 content key:
    /// never prefix-hashed, and its page is sized down from the huge page
    /// the other leaves set rather than pushing that page up.
    Embedding,
}

/// Whose cache the leaf is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafRole {
    Target,
    Draft,
}

/// Whether a page is zeroed when a request takes it: a scratch leaf's page
/// at admission, and every page a paged leaf allocates fresh (at admission
/// and on growth).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScratchInit {
    /// The graph writes before it reads (the default for the ring, and for
    /// target KV, which every forward writes).
    None,
    /// The graph may read first: zero the page when a request takes it.
    Zero,
}

/// Where the geometry of a leaf lives in [`ModelParams`]: the adapter sizes
/// the leaf from it, the declaration carries no bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafSource {
    /// `ModelParams::kv_cache_configs[group]`.
    KvGroup { group: usize },
    /// `ModelParams::state_pool` conv pool.
    RecConv,
    /// `ModelParams::state_pool` recurrent-state pool.
    RecState,
    /// `ModelParams::state_pool.tail`: GLM-5.3-Flash's k-pool tail ring.
    RecTail,
    /// `ModelParams::recurrent_leaves[leaf]`.
    RecLeaf { leaf: usize },
    /// `ModelParams::state_pool.ring`: the spec verify ring.
    SpecRing,
    /// `ModelParams::hidden_size`: the vision tower's bf16 output rows, one
    /// per image token, capped per page rather than sized by a group.
    ImageEmbeddings,
}

/// One leaf the registry declares for a model, without sizing (design 3.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafDecl {
    /// Diagnostic name: `g0.full`, `g1.window`, `draft0.window`, `rec.conv`,
    /// `rec.ring`, `img.embed`, ...
    pub name: String,
    pub shape: LeafShape,
    pub role: LeafRole,
    /// Scratch leaves, and the spec drafter's paged leaves (zeroed on every
    /// fresh page, see [`leaf_decls`]).
    pub scratch_init: ScratchInit,
    pub source: LeafSource,
}

/// A leaf's kind with the sharding, offload and coupling that kind allows.
///
/// `replicated`: one shard serves every device of the attention replica (the
/// MLA latent, or an MSA indexer's one key head;
/// [`crate::KVCacheConfig::replicated_across_tp`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafShape {
    /// `sparse_offload`: the leaf may hand its complete pages to a pinned host
    /// mirror, keeping only hot rows resident (Hybrid `HiSparse`). At most
    /// one leaf sets it.
    Full {
        sparse_offload: bool,
        replicated: bool,
    },
    Window {
        tokens: NonZeroU32,
        replicated: bool,
    },
    /// `couple`: leaves allocated, freed, published and evicted together (a
    /// state pool's conv and recurrent leaves, plus its tail ring when it
    /// declares one, or every declared recurrent leaf).
    Recurrent {
        couple: Option<u16>,
    },
    /// The spec ring, or a KV group's compressor ring: its op carries the
    /// ring's rows into the next forward, so only that one carries state.
    Scratch {
        carries_state: bool,
        replicated: bool,
    },
    Embedding,
}

impl LeafShape {
    #[must_use]
    pub fn kind(self) -> LeafDeclKind {
        match self {
            LeafShape::Full { .. } => LeafDeclKind::Full,
            LeafShape::Window { tokens, .. } => LeafDeclKind::Window {
                tokens: tokens.get(),
            },
            LeafShape::Recurrent { .. } => LeafDeclKind::Recurrent,
            LeafShape::Scratch { .. } => LeafDeclKind::Scratch,
            LeafShape::Embedding => LeafDeclKind::Embedding,
        }
    }
}

impl LeafDecl {
    #[must_use]
    pub fn replicated_across_tp(&self) -> bool {
        match self.shape {
            LeafShape::Full { replicated, .. }
            | LeafShape::Window { replicated, .. }
            | LeafShape::Scratch { replicated, .. } => replicated,
            LeafShape::Recurrent { .. } | LeafShape::Embedding => false,
        }
    }
}

/// Which spec scratch leaves a run needs (design 3.16): known at boot from
/// the spec configuration and the MEF sidecar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpecScratch {
    /// No speculation, or an algorithm that rolls back by moving a length.
    #[default]
    None,
    /// The Qwen3.5/3.8 verify ring (`rec.ring`); ring is its only rollback mode.
    Ring,
}

impl SpecScratch {
    /// The scratch leaves `model` needs. `ring_export` is whether the fused
    /// spec MEF was exported for the ring rollback (the sidecar's
    /// `recurrent_state_rollback`; the Qwen family refuses anything else).
    #[must_use]
    pub fn for_model(model: &ModelParams, ring_export: bool) -> Self {
        let Some(pool) = &model.state_pool else {
            return Self::None;
        };
        if ring_export && pool.ring.is_some() {
            Self::Ring
        } else {
            Self::None
        }
    }

    /// The scratch leaves of the run `config` describes.
    #[must_use]
    pub fn for_run(config: &Config, model: &ModelParams) -> Self {
        if !config.spec.enabled {
            return Self::None;
        }
        Self::for_model(model, config.spec.ring_rollback)
    }
}

/// What [`leaf_decls`] needs beyond the model: the run's device count, how
/// many trailing `kv_cache_configs` are spec draft groups, and the spec
/// scratch leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeafDeclCtx {
    pub n_devices: usize,
    /// Trailing groups of `kv_cache_configs` that are the spec drafter's
    /// (the caller appended them when spec is enabled).
    pub draft_groups: usize,
    pub scratch: SpecScratch,
    /// Whether the run declares the vision embedding leaf (`img.embed`):
    /// the GPU vision cache, which exists only for a vision model.
    pub image_embeddings: bool,
}

impl LeafDeclCtx {
    /// A plain run: one device, no speculation.
    #[must_use]
    pub fn plain(n_devices: usize) -> Self {
        Self {
            n_devices,
            draft_groups: 0,
            scratch: SpecScratch::None,
            image_embeddings: false,
        }
    }

    /// The run `config` describes: its devices, spec draft groups and
    /// scratch. `model` must already carry the appended draft groups.
    #[must_use]
    pub fn for_run(config: &Config, model: &ModelParams) -> Self {
        let spec_on = config.spec.enabled;
        let draft_groups = if spec_on {
            crate::model_registry::spec_draft_group_count(model, config.spec.algorithm)
                .min(model.kv_cache_configs.len())
        } else {
            0
        };
        Self {
            n_devices: config.effective_device_ordinals().len().max(1),
            draft_groups,
            scratch: SpecScratch::for_run(config, model),
            // The leaf holds the vision tower's rows, so it exists only for
            // a run that serves vision in-engine.
            image_embeddings: config.device_vision_cache && !config.vision_mef_path.is_empty(),
        }
    }
}

/// The recurrent leaves `model` carries, named and in leaf order. A model
/// declares a conv and state pool or its leaves one by one, never both
/// (`Config::validate_for_model_with`).
fn recurrent_members(model: &ModelParams) -> SmallVec<[(String, LeafSource); 8]> {
    let mut members: SmallVec<[(String, LeafSource); 8]> = SmallVec::new();
    if let Some(pool) = &model.state_pool {
        let state = pool
            .has_recurrence()
            .then_some(("rec.state", LeafSource::RecState));
        let tail = pool
            .tail
            .is_some()
            .then_some(("rec.tail", LeafSource::RecTail));
        members.extend(
            std::iter::once(("rec.conv", LeafSource::RecConv))
                .chain(state)
                .chain(tail)
                .map(|(name, source)| (name.to_owned(), source)),
        );
    }
    members.extend(
        model
            .recurrent_leaves
            .iter()
            .enumerate()
            .map(|(leaf, config)| (format!("rec.{}", config.id), LeafSource::RecLeaf { leaf })),
    );
    members
}

/// The leaves `model` declares under `ctx`, in leaf-id order (design 3.3):
/// every KV group is one paged leaf (a window gives [`LeafDeclKind::Window`]),
/// spec draft groups are draft leaves whose fresh pages are zeroed, a pooled
/// state pool is the coupled
/// pair `rec.conv` + `rec.state` (plus `rec.tail` when it declares a tail
/// ring), declared recurrent leaves are coupled `rec.<id>` leaves, and the
/// spec ring is a scratch leaf. A vision run that keeps its
/// embedding cache on the GPU declares `img.embed` last. A KV-less model
/// declares none.
#[must_use]
pub fn leaf_decls(model: &ModelParams, ctx: &LeafDeclCtx) -> Vec<LeafDecl> {
    let tp = model.attention_tp_degree(ctx.n_devices);
    let n = model.kv_cache_configs.len();
    let first_draft = n.saturating_sub(ctx.draft_groups);
    let mut out = Vec::new();
    for (group, kv) in model.kv_cache_configs.iter().enumerate() {
        let draft = group >= first_draft;
        let replicated = kv.replicated_across_tp(tp);
        let (shape, tag) = match kv.storage {
            // The per-request scratch ring (#105708): one block a request,
            // never published, hashed or evicted -- its op writes and
            // carries it (`attention.csa.compress.paged`), so it is demand-1
            // scratch like the spec ring, not a window over tokens.
            KvStorage::Ring { .. } => (
                LeafShape::Scratch {
                    carries_state: true,
                    replicated,
                },
                "ring",
            ),
            KvStorage::Window { tokens, .. } => (
                LeafShape::Window {
                    tokens: NonZeroU32::try_from(tokens).unwrap_or(NonZeroU32::MAX),
                    replicated,
                },
                "window",
            ),
            KvStorage::Full { sparse_offload, .. } => (
                LeafShape::Full {
                    sparse_offload,
                    replicated,
                },
                "full",
            ),
        };
        let name = if draft {
            format!("draft{}.{tag}", group - first_draft)
        } else {
            format!("g{group}.{tag}")
        };
        out.push(LeafDecl {
            name,
            shape,
            role: if draft {
                LeafRole::Draft
            } else {
                LeafRole::Target
            },
            // A forward that does not run the drafter (a base-graph prefill,
            // a chunk or prefix-hit prompt the fused graph does not take)
            // never writes the drafter's cache, yet the drafter's window
            // later reads those positions. A recycled page would hand it
            // another request's K/V, or another leaf's bytes, where the
            // per-class cache handed it never-written (zero) pages, so
            // fresh draft pages are zeroed.
            scratch_init: if draft {
                ScratchInit::Zero
            } else {
                ScratchInit::None
            },
            source: LeafSource::KvGroup { group },
        });
    }
    let members = recurrent_members(model);
    // A couple has at least two members; a conv-only pool's one leaf is the
    // whole state, so it stands alone.
    let couple = (members.len() > 1).then_some(0);
    for (name, source) in members {
        out.push(LeafDecl {
            name,
            shape: LeafShape::Recurrent { couple },
            role: LeafRole::Target,
            scratch_init: ScratchInit::None,
            source,
        });
    }
    let scratch: &[(&str, LeafSource)] = match ctx.scratch {
        SpecScratch::None => &[],
        SpecScratch::Ring => &[("rec.ring", LeafSource::SpecRing)],
    };
    if model.state_pool.is_some() {
        for (name, source) in scratch {
            out.push(LeafDecl {
                name: (*name).to_owned(),
                shape: LeafShape::Scratch {
                    carries_state: false,
                    replicated: false,
                },
                role: LeafRole::Target,
                scratch_init: ScratchInit::None,
                source: *source,
            });
        }
    }
    // Last, so nothing else's leaf id moves when the run declares it: the
    // rows are shared across requests by content key, not per request, so
    // the leaf stands alone -- no state to carry, no couple, and under
    // tensor parallelism each device holds its own shard of a page's rows,
    // which is not replication.
    if ctx.image_embeddings {
        out.push(LeafDecl {
            name: "img.embed".to_owned(),
            shape: LeafShape::Embedding,
            role: LeafRole::Target,
            scratch_init: ScratchInit::None,
            source: LeafSource::ImageEmbeddings,
        });
    }
    out
}

// ---------------------------------------------------------------------------
// Memory budget (design 3.12)
// ---------------------------------------------------------------------------

/// The one memory knob: `pool_bytes` is what the planner turns into huge
/// pages, and the arena is that pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvMemoryBudget {
    /// Index of the device that limits the pool.
    pub limiting_device: usize,
    pub pool_bytes: u64,
    /// Every device's safe pool bytes (its offer minus the ledger's claims),
    /// registration order: `pool_bytes` is the minimum. Carried so a boot
    /// can log each device's budget beside the pool the same pass sized,
    /// without recomputing it.
    pub device_safe_bytes: Vec<u64>,
}

// ---------------------------------------------------------------------------
// Admission, demand, refusal
// ---------------------------------------------------------------------------

/// Pages of headroom per running decode row (design 3.13, 9.4 decision I5):
/// one page for each `Full` leaf when its last page is full, one turnover page
/// per `Window` leaf, none for recurrent and scratch leaves. The pool prices
/// the reserve itself (`KvDemandQuery::Decode`); the scheduler needs the
/// constant to size its admission barrier ("grown by `DECODE_RESERVE_PAGES`
/// worth of pages"). `engine-kv` asserts it equals the pool's constant.
pub const DECODE_RESERVE_PAGES: u32 = 1;

/// Which pages of a prompt the external tier holds: bit `leaf` of
/// `page_masks[p]` is set when `leaf` has chain page `p` there.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KvTierPresence {
    pub page_masks: Vec<u64>,
}

/// One admission request.
#[derive(Debug, Clone, Copy)]
pub struct KvAdmit<'a> {
    pub id: RequestId,
    /// The whole prompt.
    pub tokens: &'a [u32],
    pub media: &'a [MediaHashSpan],
    /// End of the first compute chunk, in tokens (clamped to the prompt);
    /// its length past the hit with [`KvAdmitCtx::from_hit`].
    pub through: u32,
    /// DP replica pool the request is bound to.
    pub replica: u32,
    /// The answer of this tick's tier lookup round, if any.
    pub tier: Option<&'a KvTierPresence>,
    /// The request's opaque dKV cache hint (the instances that already hold
    /// its prefix), handed to the tier's lookup and load. `None` for a request
    /// without one.
    pub hint: Option<&'a [u8]>,
}

/// What `UnifiedKvCache::try_admit` is asked beyond the [`KvAdmit`].
#[derive(Debug, Clone, Copy, Default)]
pub struct KvAdmitCtx<'a> {
    /// The decode reserves of the rows running on the replica (and of the
    /// requests admitted there earlier in the same tick).
    pub reserves: &'a [KvDemand],
    /// For a manager with cross-replica prefix copies: `source_reserves[r]`
    /// is the decode reserves of the rows running on replica `r` (empty for
    /// the request's own). Copying a page out of a peer pins it there, which
    /// takes it out of that peer's evictable supply; a peer whose reserves
    /// would no longer fit is not copied from, so the pin never starves the
    /// rows it serves. Empty when copies are off.
    pub source_reserves: &'a [Vec<KvDemand>],
    /// The prompt's chained page keys, sparing a hash when they cover the hit.
    pub keys: Option<&'a [PageKey]>,
    /// `KvAdmit::through` counts past the pages the request starts from (its
    /// own hit and, with cross-replica copies on, the pages a peer copies in).
    pub from_hit: bool,
    /// The spec-decode width the returned decode reserve is priced for.
    pub spec: Option<KvSpecWidth>,
}

/// A page to load from the external tier into a pinned landing page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvLoadItem {
    pub leaf: LeafId,
    pub key: PageKey,
    pub page_index: u32,
    /// Little id of the landing page in `leaf`.
    pub dst: u32,
}

/// Pages to load before the request can run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvLoad {
    pub id: u64,
    pub items: Vec<KvLoadItem>,
}

/// An admission that fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Admitted {
    /// Prompt tokens already cached (local plus tier). May be fewer than
    /// `resident_prefix_pages` reports: the scheduler uses this value.
    pub cached_tokens: u32,
    /// Set when pages must be loaded from the tier first (`Loading`).
    pub load: Option<KvLoad>,
    pub replica: u32,
    /// Of `cached_tokens`, the tokens served by copying a peer replica's pages
    /// (they are device hits, as in MAX Python).
    pub peer_tokens: u32,
    /// The peer copies run off the compute stream: the request is held out of
    /// batches (`Loading`) until they land, as for a tier load.
    pub peer_loading: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvRefusal {
    /// Seated requests would exceed `max_batch_size` (design 3.12).
    Seats,
    /// Not enough pages now; wait.
    NoRoom,
    /// Admitting now would eat the running rows' decode reserves; wait.
    Reserves,
    /// The request can never fit the pool.
    NeverFits,
    Duplicate(RequestId),
    BadPrompt,
}

impl fmt::Display for KvRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Seats => write!(f, "seated requests would exceed max_batch_size"),
            Self::NoRoom => write!(f, "not enough KV pages for the request now"),
            Self::Reserves => write!(f, "admitting would eat the running rows' decode reserves"),
            Self::NeverFits => write!(f, "the request can never fit the KV pool"),
            Self::Duplicate(id) => write!(f, "request {id:?} is already admitted"),
            Self::BadPrompt => write!(f, "empty or over-long prompt"),
        }
    }
}

impl std::error::Error for KvRefusal {}

/// An allocation that could not be satisfied even after eviction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvOom {
    pub leaf: LeafId,
    /// Little pages of `leaf` the exact check says are missing.
    pub deficit: u32,
}

impl fmt::Display for KvOom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "out of KV pages in leaf {:?}: short by {}",
            self.leaf, self.deficit
        )
    }
}

impl std::error::Error for KvOom {}

/// Why `grow` did not allocate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvGrowError {
    Oom(KvOom),
    Unknown(RequestId),
    /// The request is still loading from the tier.
    Loading(RequestId),
}

impl fmt::Display for KvGrowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Oom(o) => o.fmt(f),
            Self::Unknown(id) => write!(f, "unknown request {id:?}"),
            Self::Loading(id) => write!(f, "request {id:?} is still loading"),
        }
    }
}

impl std::error::Error for KvGrowError {}

/// How far a request reaches with no further grow changing anything: a
/// `grow(id, through, min_q)` with `through <= self.through` and
/// `min_q < self.min_q_end` allocates no page and reclaims none, so the
/// scheduler may skip it (and its demand and step plan) outright. Valid until
/// the request's pages change other than by `grow` (a preempt, a release, a
/// failed tier load, a rollback).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvGrowReach {
    /// Tokens the request's paged leaves already cover.
    pub through: u32,
    /// The first `min_q` at which a window leaf would reclaim a page.
    pub min_q_end: u32,
}

impl KvGrowReach {
    /// Reaches nothing: every grow goes to the manager.
    pub const NONE: Self = Self {
        through: 0,
        min_q_end: 0,
    };

    /// Whether `grow(_, through, min_q)` would change nothing.
    #[must_use]
    pub fn covers(self, through: u32, min_q: u32) -> bool {
        through <= self.through && min_q < self.min_q_end
    }
}

/// One DP replica pool's pages per leaf, in leaf-id order, for the
/// per-replica gauges (`max.cache.replica_*`, `reserved_unwritten_pages`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReplicaPages {
    /// Little pages requests and leases hold.
    pub used: Vec<u64>,
    /// Little pages the leaf alone could still take after `reserves`: its
    /// pristine and evictable pages plus the pristine and evictable huge pages
    /// the other leaves' reserves leave, at its ratio, less its own reserve.
    pub headroom: Vec<u64>,
    /// Held little pages past each seated request's computed tokens: grants
    /// and imports still reading count whole. `None` unless asked for.
    pub unwritten: Option<Vec<u64>>,
}

/// What one `UnifiedKvCache::reclaim_sparse` call freed on a replica: pages the
/// pool has now, and pages a live forward still reads that free when it
/// retires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvSparseReclaim {
    pub freed_now: u32,
    pub freed_at_retire: u32,
}

/// One DP replica pool's sparse-offload (Hybrid `HiSparse`) usage, for the
/// per-replica gauges (as sampled) and counters (as deltas from the previous
/// read, like [`KvStats::record_metrics`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvSparseStats {
    /// Host mirror pages handed out.
    pub host_pages_in_use: u64,
    /// Sparse-leaf pages whose host copy has landed.
    pub mirrored_pages: u64,
    /// Requests holding a hot region.
    pub hot_regions: u64,
    /// `UnifiedKvCache::reclaim_sparse` calls since boot.
    pub reclaim_calls: u64,
    /// Pages those calls released to the host mirror, since boot: the ones the
    /// pool took back at once and the ones a live forward still read that left
    /// the device when it retired.
    pub released_pages: u64,
    /// Bytes device-to-host mirror copies landed since boot.
    pub mirror_bytes: u64,
}

/// What an import would claim and leave on one DP replica
/// (`UnifiedKvCache::import_placement`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ImportPlacement {
    /// Prompt pages the import would reuse there: resident on the replica or,
    /// with cross-replica copies on, copied in from a peer.
    pub hit_pages: u32,
    /// Of `hit_pages`, the pages resident on the replica itself.
    pub local_hit_pages: u32,
    /// Huge pages the replica could still retype once the import landed.
    pub free_huge_pages: u64,
}

/// Little pages a request needs, per leaf in leaf-id order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KvDemand {
    pub pages: SmallVec<[u32; 8]>,
}

impl KvDemand {
    #[must_use]
    pub fn get(&self, leaf: LeafId) -> u32 {
        self.pages.get(leaf.index()).copied().unwrap_or(0)
    }

    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.pages.iter().all(|n| *n == 0)
    }

    /// Add `other` to this demand.
    pub fn merge(&mut self, other: &KvDemand) {
        if self.pages.len() < other.pages.len() {
            self.pages.resize(other.pages.len(), 0);
        }
        for (a, b) in self.pages.iter_mut().zip(&other.pages) {
            *a += *b;
        }
    }
}

/// Speculative decode width for a decode-reserve query: `k` draft tokens, so
/// a verify of `k + 1` rows, doubled under overlap (design 9.4 decision I5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvSpecWidth {
    pub k: u32,
    pub overlap: bool,
    /// Positions the drafter writes past the verify.
    pub reach: u32,
}

/// What the scheduler asks `demand_for` (design 3.13).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDemandQuery {
    /// A new request: its first chunk through `through` after a hit of
    /// `hit_pages`; with `reserve`, plus the decode reserve of its first
    /// decode step.
    Admit {
        through: u32,
        hit_pages: u32,
        reserve: bool,
    },
    /// What `grow(id, through, min_q)` would allocate.
    Grow {
        id: RequestId,
        through: u32,
        min_q: u32,
    },
    /// The decode reserve of a running row at `cache_len` tokens: per `Full`
    /// leaf the pages its next step needs (one when the last page is full,
    /// `ceil((K+1+reach)/page)` under spec, `ceil((2(K+1)+reach)/page)` under
    /// overlap), one turnover page per `Window` leaf, none for recurrent and
    /// scratch leaves.
    Decode {
        id: RequestId,
        cache_len: u32,
        spec: Option<KvSpecWidth>,
    },
}

// ---------------------------------------------------------------------------
// Per-step inputs
// ---------------------------------------------------------------------------

/// What a row of a batch is doing, for the recurrent rung machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepPhase {
    Prefill,
    Decode,
}

/// One row of the batch `build_step` builds inputs for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchRow {
    pub id: RequestId,
    /// Tokens already in the cache before this forward.
    pub cache_len: u32,
    /// Query tokens this forward processes (a spec verify's width included).
    pub query_len: u32,
    pub phase: StepPhase,
    /// The row speculates: the accepted length is not known at stamp.
    pub speculative: bool,
    /// Trailing query tokens the row never keeps, as a prompt row's drafts in a
    /// mixed verify: its recurrent state ends before them.
    pub discarded_tail: u32,
}

/// The batch `build_step` is asked about.
#[derive(Debug, Clone, Copy)]
pub struct BatchView<'a> {
    /// Monotonic forward number: ties a stamp to the later `commit`.
    pub forward: u64,
    pub rows: &'a [BatchRow],
    /// Rows the batch is padded to (graph capture replay); padded rows are
    /// inert (design 3.5).
    pub pad_to: usize,
    /// Widest row the step runs as a decode row: 1, or `1 + K` under spec.
    /// The mixed-step split record puts these rows in its decode view.
    pub decode_width: u32,
}

/// One paged leaf's lookup table, `[batch * lut_width]` row-major.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafLut {
    pub leaf: LeafId,
    pub rows: Vec<u32>,
}

/// One recurrent or scratch leaf's row-id table, `[layers * batch]`
/// layer-major, `row(id, layer) = id * layers + layer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafRows {
    pub leaf: LeafId,
    pub layers: u32,
    pub rows: Vec<u32>,
}

/// The sparse-offload (Hybrid `HiSparse`) tables of one step, row-major and one
/// row per batch row in the lookup tables' order
/// (see "Sparse offload" in `max/mach/docs/kv-cache.md`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SparseLuts {
    /// Per row, per logical page of the sparse leaf: the page's host mirror
    /// id, or -1 when the page has no host copy. `host_width` wide.
    pub host: Vec<i32>,
    /// Per row, per hot slot: the hot page id, 0 for a slot the request does
    /// not lease. `hot_width` wide.
    pub hot: Vec<u32>,
    /// Columns of [`Self::host`] per row: the lookup table's width.
    pub host_width: usize,
    /// Columns of [`Self::hot`] per row: `hot_pages + 1`, the state page last.
    pub hot_width: usize,
}

/// One paged leaf's attention dispatch-metadata record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatchRecord {
    pub leaf: LeafId,
    pub fields: DispatchFields,
}

/// Holds the widest dispatch record inline, so no step allocates.
pub type DispatchFields = SmallVec<[i64; 6]>;

/// A device op the adapter queues in execution order (design 3.11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvOp {
    /// Zero a whole little page of a leaf.
    Zero { leaf: LeafId, page: u32 },
    /// Copy one little page onto another of the same leaf.
    Copy { leaf: LeafId, src: u32, dst: u32 },
    /// Copy one little page of `leaf` from DP replica `src_replica`'s arena
    /// onto page `dst` of the replica the step belongs to (a cross-replica
    /// prefix hit). Runs after the zeros and before the copies into live pages.
    PeerCopy {
        leaf: LeafId,
        src_replica: u32,
        src: u32,
        dst: u32,
    },
}

/// Per-step device inputs for one batch (design 3.11).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvStepInputs {
    /// One absolute value per row, shared by every leaf.
    pub cache_lengths: SmallVec<[u32; 64]>,
    /// `[q_max_seq_len, max_cache_valid_len]` of the batch.
    pub max_lengths: [u32; 2],
    /// The batch's mixed-step split record, which every paged leaf of an
    /// export that declares it reads; zeros when no split applies.
    pub mixed_step_split: crate::mixed_step_split::MixedStepSplitRecord,
    /// One width for every leaf: `ceil8(max_pages_per_seq) + 16`.
    pub lut_width: u32,
    pub luts: SmallVec<[LeafLut; 8]>,
    pub rows: SmallVec<[LeafRows; 4]>,
    /// The sparse-offload tables, when the plan has a sparse leaf.
    pub sparse: Option<SparseLuts>,
    pub per_group_dispatch: SmallVec<[DispatchRecord; 8]>,
    /// The records resolved for a speculative draft forward's query width,
    /// one per paged leaf; empty without speculative decoding.
    pub per_group_draft_dispatch: SmallVec<[DispatchRecord; 8]>,
    /// Real rows; the rest of the batch is padding.
    pub real_rows: usize,
}

/// The KV inputs of a data-parallel batch (`UnifiedKvCache::build_steps`): one
/// step per replica pool in replica order, and the per-group view derived
/// from them ([`group_inputs`]).
#[derive(Debug, Clone)]
pub struct BuiltKvSteps {
    pub steps: SmallVec<[Arc<KvStepInputs>; 1]>,
    pub inputs: KVCacheInputs,
}

/// What `commit` is committing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitPhase {
    /// The stamped `forward` retired: retire its recurrent rungs, then
    /// publish every full computed page.
    Retired { forward: u64 },
    /// Publish full computed pages only (no forward retired).
    Pages,
}

/// Why a request is released.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvRelease {
    Finish,
    Cancel,
    Error,
}

/// Tier completions, failed loads and finished offloads since the last poll.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KvEvents {
    /// Requests whose tier loads landed: now `Active`.
    pub landed: Vec<RequestId>,
    /// Requests whose load failed or hit the cordon deadline: rolled back to
    /// `cached_tokens` and must recompute from there.
    pub failed: Vec<(RequestId, u32)>,
}

/// Usage of one leaf, in little pages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvLeafStats {
    pub leaf: LeafId,
    pub name: String,
    pub pristine: u64,
    pub active: u64,
    pub evictable: u64,
    /// Huge pages typed to this leaf.
    pub huge_pages: u64,
    /// Of those, the evictable ones: no page held, only cache.
    pub evictable_huge_blocks: u64,
    /// Small-block slots in this leaf's active huge blocks (at least one page
    /// held); `active` over this is how densely active blocks are packed.
    pub small_blocks_in_active_huge_blocks: u64,
}

/// Evictions of one leaf's pages from one bucket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvEvictionStat {
    pub leaf: LeafId,
    /// `dead`, `demoted` or `default`.
    pub bucket: &'static str,
    pub count: u64,
}

/// Huge pages retyped `from` a leaf (`None`: an empty one) `to` another.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvRetypeStat {
    pub from: Option<LeafId>,
    pub to: LeafId,
    pub count: u64,
}

/// Indices of scheduler decisions in the bounded tier lookup counters.
#[derive(Clone, Copy)]
pub enum TierLookupEvent {
    Cordoned,
    Deferred,
    Reasked,
}

/// Pool statistics for metrics (design 3.19).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct KvStats {
    pub evictions_by: Vec<KvEvictionStat>,
    pub retypes_by: Vec<KvRetypeStat>,
    /// Bytes posted to the external tier since boot.
    pub tier_saved_bytes: u64,
    pub tier_loaded_bytes: u64,
    /// Tier loads that kept nothing past the local depth.
    pub tier_load_failures: u64,
    /// Tier loads that came back short but kept a deeper depth than local.
    pub tier_loads_short: u64,
    /// Landed pages a failed or short tier load released rather than kept.
    pub tier_landed_pages_dropped: u64,
    /// Unanswered candidates removed, once per request per scheduling pass.
    pub tier_lookups_cordoned: u64,
    /// Requests deferred by the bound or budget, once per scheduling pass.
    pub tier_lookups_deferred: u64,
    /// Stale lookups started again after passing the bound and budget.
    pub tier_lookups_reasked: u64,
    /// Unanswered lookups abandoned past freshness and consumed as misses.
    pub tier_lookups_given_up: u64,
    /// Pages a hinted dKV peer filled whose save back to this node's tier was
    /// staged (`max.dkv.peer_writeback_blocks`).
    pub peer_writeback_blocks: u64,
    /// Pages a hinted dKV peer filled that stayed private behind a published
    /// twin this node's tier normally holds (`_evicted`).
    pub peer_writeback_blocks_evicted: u64,
    /// Pages a hinted dKV peer filled for a request released before its load
    /// landed that could not publish (`_dropped`).
    pub peer_writeback_blocks_dropped: u64,
    /// Runs of saves released from a hold behind a write-back, once across
    /// leaves (`max.dkv.peer_writeback_held_offloads`).
    pub peer_writeback_held_offloads: u64,
    /// How long those runs were held, summed, in milliseconds.
    pub peer_writeback_hold_ms: f64,
    /// Runs whose hold ended with their own copy still out
    /// (`max.dkv.peer_writeback_hold_expired`).
    pub peer_writeback_hold_expired: u64,
    pub pool_bytes: u64,
    pub huge_pages: u64,
    pub pristine: u64,
    pub evictable: u64,
    pub typed: u64,
    pub typed_not_full: u64,
    /// Typed huge pages not full over typed huge pages.
    pub fragmentation: f64,
    pub leaves: Vec<KvLeafStats>,
    /// Free (pristine or evictable) huge blocks the admissions turned away in
    /// the last step lacked for the leaves short of room: what compaction
    /// empties huge blocks for. 0 while every admission fits.
    pub missing_free_huge_blocks: u64,
    pub seated: u64,
    pub evictions: u64,
    pub retypes: u64,
    pub dead_sweep_pages: u64,
    pub prefix_hit_tokens_local: u64,
    /// Tokens of prefix hits served by copying a peer DP replica's pages.
    /// With `prefix_hit_tokens_local` these are the device hits.
    pub prefix_hit_tokens_peer: u64,
    pub prefix_hit_tokens_tier: u64,
    /// Pages and bytes copied between DP replicas since boot
    /// (`max.kv.cross_replica_pages_copied`, `max.kv.cross_replica_bytes_copied`).
    pub cross_replica_pages_copied: u64,
    pub cross_replica_bytes_copied: u64,
    /// Batches of cross-replica copies submitted on the side stream
    /// (`max.kv.events{event="cross_replica_side_batches"}`).
    pub cross_replica_side_batches: u64,
    pub rungs_published: u64,
    pub rungs_restored: u64,
    pub rungs_evicted: u64,
    /// Whole images dropped because a page of theirs was evicted
    /// (`max.kv.events{event="images_evicted"}`).
    pub images_evicted: u64,
    pub preempts: u64,
    pub admits: u64,
    pub refusals: u64,
    /// Exact-end tail counters by event name (published, hits, and why a
    /// release or lookup used none), exported as `max.kv.events`.
    pub tail_events: Vec<(&'static str, u64)>,
}

/// The prefix pages of a prompt, per DP replica, for placing it
/// (`UnifiedKvCache::dp_prefix_hits`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DpPrefixHits {
    /// Per replica, the pages of the joint prefix hit it holds itself.
    pub local: Vec<u32>,
    /// With cross-replica prefix copies on: the pages of the joint hit over
    /// the per-(leaf, page) union of every replica's residency, which any
    /// replica reuses (by copy) at the same price as a local hit. This is not
    /// the largest of `local`: leaves can complete each other across replicas.
    /// `None` when copies are off or there is one replica.
    pub union: Option<u32>,
}

// ---------------------------------------------------------------------------
// Leases
// ---------------------------------------------------------------------------

/// Held by whoever must keep detached pages alive: dropping the last clone
/// frees the pages (design 3.14). The implementor frees under its own lock.
pub trait KvLeaseHandle: Send + Sync {
    /// Pages the lease detached, counted once at detach (telemetry:
    /// `max.cache.kv_release`). Shared prefix pages count too, so this is not
    /// what its drop returns to the free list. Default: none.
    fn pages(&self) -> u64 {
        0
    }
}

/// Pages detached from a released request, returned to the pool when the last
/// holder drops. Clones share the pages (overlap, dKV save and disagg export
/// all hold one).
#[derive(Clone)]
pub struct KvLease(Arc<dyn KvLeaseHandle>);

struct NoopLease;
impl KvLeaseHandle for NoopLease {}

impl KvLease {
    #[must_use]
    pub fn new(handle: Arc<dyn KvLeaseHandle>) -> Self {
        Self(handle)
    }

    /// Pages the lease detached ([`KvLeaseHandle::pages`]).
    #[must_use]
    pub fn pages(&self) -> u64 {
        self.0.pages()
    }

    /// A lease that holds nothing (a KV-less model, a request already gone).
    #[must_use]
    pub fn noop() -> Self {
        Self(Arc::new(NoopLease))
    }
}

impl fmt::Debug for KvLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "KvLease(holders={})", Arc::strong_count(&self.0))
    }
}

// ---------------------------------------------------------------------------
// Disaggregation (filled in by the disagg step; the seam exists now)
// ---------------------------------------------------------------------------

/// Little ids of one leaf, in chain-page order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvLeafPages {
    pub leaf: LeafId,
    pub pages: Vec<u32>,
    /// Per page, whether its bytes came from the external tier (restored, or
    /// imported without a computed origin): a reader must not offload them.
    pub restored: Vec<bool>,
}

/// Pinned pages of a running request, with the lease that keeps them.
#[derive(Debug, Clone)]
pub struct KvExport {
    /// Data-parallel replica that owns the exported pages.
    pub replica: usize,
    pub leaves: Vec<KvLeafPages>,
    /// Chain keys of the exported pages.
    pub keys: Vec<PageKey>,
    pub lease: KvLease,
}

/// A landed import: the transfer wrote `imported` tokens of KV into this
/// request's landing pages (`UnifiedKvCache::start_import`); `tokens` is its whole
/// prompt.
#[derive(Debug, Clone, Copy)]
pub struct ImportOp<'a> {
    pub id: RequestId,
    pub tokens: &'a [u32],
    pub media: &'a [MediaHashSpan],
    /// Prompt tokens whose KV the transfer delivered (all but the last).
    pub imported: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportResult {
    Imported { cached_tokens: u32 },
    Refused(String),
}

/// Imports that reached a terminal state since the last poll, each once.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TransferPoll {
    /// Every page landed: the request may `UnifiedKvCache::import`.
    pub completed: Vec<RequestId>,
    /// The transfer cannot complete: the caller releases the request's claim
    /// (its pages stay out of the pool until no transfer writes them) and
    /// computes the prompt locally.
    pub failed: Vec<(RequestId, KvTransferError)>,
}

// ---------------------------------------------------------------------------
// Images
// ---------------------------------------------------------------------------

/// A request's hold on an image's rows in the embedding leaf: its little
/// page ids in row order, and whether the rows are written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvImageHold {
    pub pages: SmallVec<[u32; 4]>,
    pub ready: bool,
}

/// Where an image's rows live: row `r` of a hold is on device
/// `(r / rows_per_device) % devices` of page
/// `pages[r / (rows_per_device * devices)]`, at byte
/// `page * stride_bytes + (r % rows_per_device) * row_bytes` of that
/// device's arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvImageLayout {
    pub leaf: LeafId,
    pub stride_bytes: u64,
    pub rows_per_device: u32,
    pub devices: u32,
}

// ---------------------------------------------------------------------------
// Traits
// ---------------------------------------------------------------------------

/// How the compiled graph binds a leaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafGraph {
    /// A paged tensor with a per-group lookup table (`group_index` into
    /// `ModelParams::kv_cache_configs`).
    Paged { group_index: u32 },
    /// A pooled row table: `row(id, layer) = id * layers + layer`.
    Rows { layers: u32 },
    /// Not a graph input: the leaf has no lookup table and no row table, so
    /// the pool never publishes one for it.
    Unbound,
}

/// What a graph input needs to know about a leaf's device view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafDeviceBinding {
    pub leaf: LeafId,
    pub name: String,
    pub kind: LeafDeclKind,
    pub role: LeafRole,
    pub graph: LeafGraph,
    pub dtype: Dtype,
    /// Shape of the view: `[blocks, ...page shape]` for a paged leaf,
    /// `[blocks * layers, ...row shape]` for a row leaf.
    pub shape: Vec<i64>,
    /// The `page_stride` graph input: `-1` for a packed leaf, else the distance
    /// between little pages in elements (a padded leaf, `stride / dtype`).
    pub page_stride: i64,
    /// Little id of the null page.
    pub null_id: u32,
    /// Little pages of the leaf: `M * ratio`.
    pub blocks: u64,
    /// Bytes of one little page on one device.
    pub page_bytes: u64,
    /// Byte offset of the view in the arena: always 0, every leaf views the
    /// arena from its first byte.
    pub arena_offset: u64,
}

/// Failure to build or allocate a KV manager.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvError {
    /// The spec or the planner refused (message names the leaf and the check).
    Geometry(String),
    /// A device-side precondition failed.
    Device(String),
    NotAllocated,
}

impl fmt::Display for KvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Geometry(m) => write!(f, "KV geometry: {m}"),
            Self::Device(m) => write!(f, "KV device: {m}"),
            Self::NotAllocated => write!(f, "the KV arena is not allocated yet"),
        }
    }
}

impl std::error::Error for KvError {}

impl KvStats {
    /// Export this snapshot as `max.kv.*` (design 3.19): gauges as they are,
    /// counters as the delta since `prev` (a restarted pool, whose counters
    /// went down, counts from zero).
    #[allow(clippy::too_many_lines)]
    pub fn record_metrics(&self, prev: Option<&Self>) {
        use engine_telemetry::metrics as m;
        let leaves: Vec<m::KvLeafSample<'_>> = self
            .leaves
            .iter()
            .map(|l| m::KvLeafSample {
                name: &l.name,
                pristine: l.pristine,
                active: l.active,
                evictable: l.evictable,
                huge_pages: l.huge_pages,
                evictable_huge_blocks: l.evictable_huge_blocks,
                small_blocks_in_active_huge_blocks: l.small_blocks_in_active_huge_blocks,
            })
            .collect();
        m::record_kv_pool(&m::KvPoolSample {
            pool_bytes: self.pool_bytes,
            pristine: self.pristine,
            evictable: self.evictable,
            typed: self.typed,
            typed_not_full: self.typed_not_full,
            fragmentation: self.fragmentation,
            missing_free_huge_blocks: self.missing_free_huge_blocks,
            seated: self.seated,
            leaves: &leaves,
        });
        let name = |leaf: LeafId| {
            self.leaves
                .get(leaf.index())
                .map_or("unknown", |l| l.name.as_str())
        };
        let delta = |now: u64, before: u64| now.saturating_sub(before);
        for e in &self.evictions_by {
            let before = prev.map_or(0, |p| {
                p.evictions_by
                    .iter()
                    .find(|q| q.leaf == e.leaf && q.bucket == e.bucket)
                    .map_or(0, |q| q.count)
            });
            if delta(e.count, before) > 0 {
                m::add_kv_leaf_evictions(name(e.leaf), e.bucket, delta(e.count, before));
            }
        }
        for r in &self.retypes_by {
            let before = prev.map_or(0, |p| {
                p.retypes_by
                    .iter()
                    .find(|q| q.from == r.from && q.to == r.to)
                    .map_or(0, |q| q.count)
            });
            if delta(r.count, before) > 0 {
                m::add_kv_retypes(
                    r.from.map_or("none", name),
                    name(r.to),
                    delta(r.count, before),
                );
            }
        }
        let p = prev.cloned().unwrap_or_default();
        for (event, now, before) in [
            (
                "tier_lookups_cordoned",
                self.tier_lookups_cordoned,
                p.tier_lookups_cordoned,
            ),
            (
                "tier_lookups_deferred",
                self.tier_lookups_deferred,
                p.tier_lookups_deferred,
            ),
            (
                "tier_lookups_reasked",
                self.tier_lookups_reasked,
                p.tier_lookups_reasked,
            ),
            (
                "tier_lookups_given_up",
                self.tier_lookups_given_up,
                p.tier_lookups_given_up,
            ),
            ("admits", self.admits, p.admits),
            ("refusals", self.refusals, p.refusals),
            ("preempts", self.preempts, p.preempts),
            (
                "dead_sweep_pages",
                self.dead_sweep_pages,
                p.dead_sweep_pages,
            ),
            ("rungs_published", self.rungs_published, p.rungs_published),
            ("rungs_restored", self.rungs_restored, p.rungs_restored),
            (
                "cross_replica_side_batches",
                self.cross_replica_side_batches,
                p.cross_replica_side_batches,
            ),
            ("rungs_evicted", self.rungs_evicted, p.rungs_evicted),
            ("images_evicted", self.images_evicted, p.images_evicted),
            (
                "tier_load_failures",
                self.tier_load_failures,
                p.tier_load_failures,
            ),
            (
                "tier_loads_short",
                self.tier_loads_short,
                p.tier_loads_short,
            ),
            (
                "tier_landed_pages_dropped",
                self.tier_landed_pages_dropped,
                p.tier_landed_pages_dropped,
            ),
        ] {
            if delta(now, before) > 0 {
                m::add_kv_event(event, delta(now, before));
            }
        }
        for &(event, now) in &self.tail_events {
            let before = p
                .tail_events
                .iter()
                .find(|(e, _)| *e == event)
                .map_or(0, |(_, n)| *n);
            if delta(now, before) > 0 {
                m::add_kv_event(event, delta(now, before));
            }
        }
        for (source, now, before) in [
            (
                "local",
                self.prefix_hit_tokens_local,
                p.prefix_hit_tokens_local,
            ),
            (
                "peer",
                self.prefix_hit_tokens_peer,
                p.prefix_hit_tokens_peer,
            ),
            (
                "tier",
                self.prefix_hit_tokens_tier,
                p.prefix_hit_tokens_tier,
            ),
        ] {
            if delta(now, before) > 0 {
                m::add_kv_prefix_hit_tokens(source, delta(now, before));
            }
        }
        let (pages, bytes) = (
            delta(
                self.cross_replica_pages_copied,
                p.cross_replica_pages_copied,
            ),
            delta(
                self.cross_replica_bytes_copied,
                p.cross_replica_bytes_copied,
            ),
        );
        if pages > 0 || bytes > 0 {
            m::add_kv_cross_replica_copy(pages, bytes);
        }
        let writeback = m::PeerWritebackSample {
            blocks: delta(self.peer_writeback_blocks, p.peer_writeback_blocks),
            blocks_evicted: delta(
                self.peer_writeback_blocks_evicted,
                p.peer_writeback_blocks_evicted,
            ),
            blocks_dropped: delta(
                self.peer_writeback_blocks_dropped,
                p.peer_writeback_blocks_dropped,
            ),
            hold_expired: delta(
                self.peer_writeback_hold_expired,
                p.peer_writeback_hold_expired,
            ),
            held_offloads: delta(
                self.peer_writeback_held_offloads,
                p.peer_writeback_held_offloads,
            ),
            held_ms: (self.peer_writeback_hold_ms - p.peer_writeback_hold_ms).max(0.0),
        };
        if writeback != m::PeerWritebackSample::default() {
            m::add_dkv_peer_writeback(&writeback);
        }
        for (op, now, before) in [
            ("save", self.tier_saved_bytes, p.tier_saved_bytes),
            ("load", self.tier_loaded_bytes, p.tier_loaded_bytes),
        ] {
            if delta(now, before) > 0 {
                m::add_kv_tier_bytes(op, delta(now, before));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Declared recurrent leaves are one coupled set after the KV groups, in
    /// the graph's leaf order, none of them replicated: a residual site holds
    /// full width on every device, but each device's partial sum differs.
    #[test]
    fn declared_recurrent_leaves_are_coupled_in_graph_order() {
        let m = crate::test_models::short_conv_hybrid();
        for n_devices in [1, 2] {
            let d = leaf_decls(&m, &LeafDeclCtx::plain(n_devices));
            let names: Vec<&str> = d.iter().map(|l| l.name.as_str()).collect();
            assert_eq!(&names[..2], ["g0.full", "g1.window"]);
            let want: Vec<String> = m
                .recurrent_leaves
                .iter()
                .map(|l| format!("rec.{}", l.id))
                .collect();
            assert_eq!(&names[2..], want);
            for (leaf, l) in d[2..].iter().enumerate() {
                assert_eq!(l.shape, LeafShape::Recurrent { couple: Some(0) });
                assert_eq!(l.source, LeafSource::RecLeaf { leaf });
                assert!(!l.replicated_across_tp());
            }
        }
    }

    /// The vision embedding leaf is declared last, and only for a run that
    /// keeps its vision cache on the GPU: no other leaf's id moves when it
    /// appears, and it stands alone -- no state, no couple, no replication,
    /// since under tensor parallelism each device holds its own shard of a
    /// page's rows.
    #[test]
    fn a_device_vision_run_declares_the_embedding_leaf_last() {
        let m = crate::model_registry::params_for_id("modular/MiniMax-M3.1-preview-tp")
            .expect("registered");
        let plain = leaf_decls(&m, &LeafDeclCtx::plain(1));
        let with = leaf_decls(
            &m,
            &LeafDeclCtx {
                n_devices: 1,
                draft_groups: 0,
                scratch: SpecScratch::None,
                image_embeddings: true,
            },
        );
        assert_eq!(&with[..plain.len()], &plain[..]);
        let emb = with.last().expect("the embedding leaf");
        assert_eq!(emb.name, "img.embed");
        assert_eq!(emb.shape, LeafShape::Embedding);
        assert_eq!(emb.source, LeafSource::ImageEmbeddings);
        assert_eq!(emb.role, LeafRole::Target);
        assert_eq!(emb.scratch_init, ScratchInit::None);
        assert!(!emb.replicated_across_tp());
    }

    /// GLM-5.3-Flash's fused MTP graph rolls its KDA state forward through a
    /// verify ring, so its spec boot declares the ring scratch leaf when the
    /// export records the rollback, and nothing when it does not.
    #[test]
    fn a_ring_model_resolves_its_own_spec_scratch() {
        let flash = crate::model_registry::params_for_id(
            crate::model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY,
        )
        .expect("registered");
        assert_eq!(SpecScratch::for_model(&flash, true), SpecScratch::Ring);
        assert_eq!(SpecScratch::for_model(&flash, false), SpecScratch::None);
    }

    #[test]
    fn demand_merges_and_reads_per_leaf() {
        let mut a = KvDemand {
            pages: SmallVec::from_slice(&[1, 2]),
        };
        a.merge(&KvDemand {
            pages: SmallVec::from_slice(&[0, 3, 4]),
        });
        assert_eq!(a.pages.as_slice(), &[1, 5, 4]);
        assert_eq!(a.get(LeafId(2)), 4);
        assert_eq!(a.get(LeafId(9)), 0);
        assert!(!a.is_zero());
    }

    #[test]
    fn a_lease_clone_shares_its_holders() {
        let l = KvLease::noop();
        let c = l.clone();
        assert!(format!("{l:?}").contains("holders=2"));
        drop(c);
        assert!(format!("{l:?}").contains("holders=1"));
    }
}
