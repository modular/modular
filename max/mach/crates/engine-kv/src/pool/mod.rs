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
#![forbid(unsafe_code)]
//! The pure, sans-IO bookkeeping of the unified Jenga-style KV pool
//!.
//!
//! No FFI, no `engine-core`, no Tokio, no `unsafe`: this tree only imports
//! `std`, `page-hash`, `smallvec` and `thiserror`, and a test
//! (`tests/pool_boundary.rs`) keeps it that way. [`Engine`] is the single
//! threaded `&mut` core the device adapter wraps in one mutex.
//!
//! ```text
//! spec        LeafSpec / KvSpec (validated input)
//! geometry    exact planner: H = lcm of leaf pages, ratios, pinned pages, boot checks
//! slab        huge pages, little pages, placement
//! prefix_index  PageKey -> entry (pages, parent/child links, leaf-block LRU)
//! images      content key -> entry (pages, ready, holders), the page owner link
//! hit         per-kind hit rules and the joint fixed point
//! evict       intrusive LRU queues and bounded eviction
//! request     per-request slots and the lifecycle (admit, grow, commit, release)
//! recurrent   live/successor pages, rungs, the stamp/retire machine
//! tier        presence masks, load/save plans, the cordon state machine
//! ops         zero and copy ops the adapter must execute
//! peer        cross-DP-replica prefix copies: presence, pending pages
//! metadata    LUT rows, row-id tables, padding rules
//! accounting  demand, can_satisfy, usage and counters
//! invariants  check_invariants(&Engine)
//! ```

pub mod accounting;
mod active_index;
mod compact;
pub mod demand;
pub mod evict;
mod free_list;
pub mod geometry;
pub mod hit;
mod hold;
pub mod images;
pub mod invariants;
pub mod metadata;
pub mod ops;
pub mod peer;
pub mod prefix_index;
pub mod recurrent;
pub mod request;
pub mod slab;
pub mod sparse;
pub mod spec;
pub mod tail;
pub mod tier;

#[cfg(any(test, feature = "testing"))]
pub mod testing;

#[cfg(test)]
mod tests_alloc;
#[cfg(test)]
mod tests_compact;
#[cfg(test)]
mod tests_engine;
#[cfg(test)]
mod tests_hold;
#[cfg(test)]
mod tests_images;
#[cfg(test)]
mod tests_import;
#[cfg(test)]
mod tests_import_tier;
#[cfg(test)]
mod tests_ops;
#[cfg(test)]
mod tests_parity;
#[cfg(test)]
mod tests_peer;
#[cfg(test)]
mod tests_peer_admit;
#[cfg(test)]
mod tests_peer_side;
#[cfg(test)]
mod tests_recurrent;
#[cfg(test)]
mod tests_scaling;
#[cfg(test)]
mod tests_tail;
#[cfg(test)]
mod tests_tier;
#[cfg(test)]
mod tests_window;

use std::collections::{BTreeMap, HashMap, HashSet};

pub use accounting::{Demand, Grant, Shortfall, Stats, Usage, can_satisfy};
pub use demand::{DemandQuery, SpecWidth};
pub use geometry::{Plan, plan};
use hit::{LeafRule, RuleKind};
use images::ImageIndex;
pub use invariants::{Violation, check_invariants};
pub use ops::{CopyDir, Op};
use page_hash::{MediaHashSpan, PageKey};
pub use peer::{
    PeerCopyPlan, PeerLoadId, PeerPage, PeerPresence, choose_holder, probe_peers, probe_peers_on,
    union_hit_pages, union_hit_pages_on,
};
use peer::{PeerPending, PeerReads};
use prefix_index::{ChainPath, NodeIdx, PrefixIndex, ResidencyChange};
use request::RequestKv;
pub use request::{Admit, AdmitCtx, Admitted, GrowReach, Refusal, Release};
use slab::{Decref, PageState, Pool};
use smallvec::SmallVec;
pub use sparse::SparseStats;
use sparse::{HostMirror, MirrorJob};
pub use spec::{KvSpec, LeafId, LeafKind, LeafSpec, LittleId, ReqId};
use thiserror::Error;
use tier::TierState;
pub use tier::{
    Event, LoadId, LoadOutcome, LoadPlan, RungSaves, SaveId, SaveItem, TierPresence, TierQuery,
    TouchItem,
};

/// Ticks after which an unfinished load is force-failed (the cordon
/// deadline); the unit is whatever `tier_tick` is fed.
const LOAD_DEADLINE: u64 = 30;

/// Starting value of the per-decode-row reserve: one page per `Full` leaf
/// when its last page is full, one turnover page per `Window` leaf, none for
/// recurrent and scratch leaves.
pub const DECODE_RESERVE_PAGES: u32 = 1;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Keep a log of publishes and evictions ([`Engine::take_page_events`]),
    /// for test oracles.
    #[cfg(any(test, feature = "testing"))]
    pub record_events: bool,
    /// Connector-only prefix hits: a device-resident page is still saved to
    /// the tier but never counts as one, so every prefix hit is served
    /// through the attached tier and the device cache proves nothing alone.
    /// [`EngineConfig::from_env`] reads MAX Serve's mode variable for it.
    pub only_tier_hits: bool,
    /// Cache a finished request's partial last page and exact-depth recurrent
    /// state as a tail entry, and resume a matching prompt there instead of
    /// at the page boundary below it (see `tail.rs`). `None` (the default)
    /// turns tails on for plans with recurrent state only: there a turn would
    /// otherwise resume at the last rung, and under speculative decoding at
    /// the previous prompt end. On sliding-window and full-attention plans
    /// the tail page competes with window pages for a gain of under a page.
    pub exact_end_tails: Option<bool>,
    /// Most active huge pages of full and window leaves one step empties by
    /// moving their held pages into other huge pages ([`Engine::compact`]). A
    /// step compacts only while an admission turned away since the last one
    /// lacks pristine or evictable huge pages for some leaf short of room, and
    /// stops once they cover it. 0 turns compaction off.
    pub max_huge_blocks_compacted_per_step: u32,
}

/// The connector-only prefix-hit mode's variable, the one MAX Serve reads
/// (`_common.py`): the smoke harness sets it for every KV-connector recipe,
/// so the same recipe served by either engine forces the same hits through
/// the connector.
const ENV_ONLY_TIER_HITS: &str = "MODULAR_ONLY_USE_KV_CONNECTOR_LAST_LEVEL_CACHE";

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            #[cfg(any(test, feature = "testing"))]
            record_events: false,
            only_tier_hits: false,
            exact_end_tails: None,
            max_huge_blocks_compacted_per_step: 1,
        }
    }
}

/// An on/off environment switch's value: "1", "true", "yes" or "y",
/// case-insensitive, is on; unset or anything else is off.
fn env_switch(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "y"))
}

impl EngineConfig {
    /// The default config with the connector-only prefix-hit mode resolved
    /// from the environment, exactly as MAX Serve resolves it ("1", "true",
    /// "yes" or "y", case-insensitive).
    #[must_use]
    pub fn from_env() -> Self {
        Self {
            only_tier_hits: env_switch(std::env::var(ENV_ONLY_TIER_HITS).ok().as_deref()),
            ..Self::default()
        }
    }
}

/// An allocation that could not be satisfied even after eviction. `deficit`
/// is the number of little pages of `leaf` the exact check says are missing
/// (1 for an allocation that ran dry after a "yes", which is a bug).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("out of KV pages in leaf {leaf:?}: short by {deficit}")]
pub struct Oom {
    pub leaf: LeafId,
    pub deficit: u32,
}

/// Pages detached from a released request, freed when the lease drops.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LeaseId(pub u64);

/// A publish or an eviction, for test oracles. `log_key` is the key the
/// residency log names the change under: the entry's own. `None` for a
/// tail, whose presence change the log does not carry.
#[cfg(any(test, feature = "testing"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageEvent {
    Published {
        leaf: LeafId,
        key: PageKey,
        page_index: u32,
        id: LittleId,
        log_key: Option<PageKey>,
    },
    Evicted {
        leaf: LeafId,
        key: PageKey,
        id: LittleId,
        log_key: Option<PageKey>,
    },
}

#[derive(Clone)]
pub struct Engine {
    plan: Plan,
    cfg: EngineConfig,
    pool: Pool,
    chain: PrefixIndex,
    /// The Embedding leaf's images, by content key; empty without the leaf.
    images: ImageIndex,
    reqs: BTreeMap<ReqId, RequestKv>,
    leases: BTreeMap<LeaseId, Vec<(LeafId, LittleId)>>,
    next_lease: u64,
    clock: u64,
    full_loss_epoch: u64,
    tier: TierState,
    ops: Vec<Op>,
    /// Pages named by a queued op, and those freed since with the queue
    /// length then: [`Engine::take_ops`] drops the older ops naming them.
    op_pages: HashSet<(LeafId, LittleId)>,
    freed_ops: HashMap<(LeafId, LittleId), usize>,
    events: Vec<Event>,
    #[cfg(any(test, feature = "testing"))]
    page_log: Vec<PageEvent>,
    stats: Stats,
    rules: Vec<LeafRule>,
    /// `rules` for a disaggregated import's hit: a recurrent leaf is
    /// `Always`. The transfer writes the live rows at the imported depth, so
    /// the import never resumes from a rung, and the paged prefix it reuses
    /// need not end on one.
    import_rules: Vec<LeafRule>,
    /// Leaves allocated, published and evicted together, per leaf (itself
    /// first); singletons for uncoupled leaves.
    couples: Vec<SmallVec<[LeafId; 8]>>,
    /// Recurrent leaf groups: each couple of recurrent leaves, or a singleton.
    rec_groups: Vec<SmallVec<[LeafId; 8]>>,
    /// The grant of this step's merged grow demand ([`Engine::begin_step`]):
    /// the step's grows allocate under it, so one row's slack never spends a
    /// shared unit a later row of the same step needs.
    step_grant: Option<Grant>,
    /// What the turned-away admissions asked [`Engine::compact`] for.
    compactor: compact::Compactor,
    /// The exact-end tail the admission in progress may resume from.
    admit_tail: Option<tail::TailHit>,
    /// [`EngineConfig::exact_end_tails`] resolved against the plan once, so
    /// the per-step commit path pays one branch for it.
    tails_on: bool,
    /// Running requests' prompt checkpoint holds, and the fewest prompt pages
    /// a request holds one from ([`hold::hold_min_pages`]).
    holds: BTreeMap<ReqId, hold::Hold>,
    hold_min_pages: u32,
    /// Destination pages of peer copies whose fence has not completed (queued,
    /// or enqueued and not yet known to have executed).
    peer_pending: Vec<PeerPending>,
    /// Pages a peer replica's copy reads until its fence completes, with their
    /// reader counts.
    peer_reads: PeerReads,
    /// Admissions queue their peer copies for the side stream
    /// ([`Engine::set_peer_copy_side`]) instead of as step ops.
    peer_side: bool,
    /// Side-stream peer loads not yet landed, by id.
    peer_loads: BTreeMap<PeerLoadId, peer::PeerLoad>,
    next_peer_load: u64,
    /// The window anchor stride, in pages, while no save can be staged
    /// ([`geometry::local_window_anchor_stride`]).
    local_anchor_stride: u32,
    /// The start multiple a prefill forward needs to checkpoint inside
    /// ([`Plan::checkpoint_granularity`]), taken once from the plan, which
    /// never changes, so no step walks the leaves for it.
    checkpoint_granularity: u32,
    /// Per cacheable window leaf and [`evict::WindowFill`], the huge page its
    /// allocations fill first and the slot to look at next
    /// ([`Engine::alloc_placed`]). A hint: checked against the huge page's
    /// current type on use.
    window_fill: Vec<[Option<(u32, u32)>; 2]>,
    /// The window anchor stride, in pages, while saves to a tier can be staged
    /// ([`geometry::tier_window_anchor_stride`]), or 0 without a cached window
    /// leaf ([`Engine::checkpoint_period`]). In a pipeline only the
    /// coordinator's engine anchors, from the stages' agreed plan.
    tier_anchor_stride: u32,
    /// Entries whose full-attention ancestor was lost, still to demote with
    /// their descendants a few per allocation ([`Engine::demote_lost`]).
    lost: std::collections::VecDeque<evict::Lost>,
    /// A maximum-length request's footprint plus one spare huge page per
    /// leaf: below it, allocation packs whenever pristine pages run short.
    pack_floor: u64,
    /// The pinned host region sparse-offload pages copy into
    /// ([`Engine::configure_sparse`]); `None` until a boot installs one.
    mirror: Option<HostMirror>,
    /// Pages of the hot region a sparse request leases: `hot_width - 1`.
    hot_pages: u32,
    /// Sparse-leaf pages a request must hold before it may lease a hot
    /// region: boot sets it to twice `hot_pages + 1`.
    lease_min_pages: u32,
    /// Host copies queued for the adapter, in queue order.
    sparse_outbox: Vec<MirrorJob>,
    /// Host copies handed to the adapter, awaiting [`Engine::mirror_done`].
    /// Their source pages stay pinned (`MIRRORING`).
    sparse_running: Vec<MirrorJob>,
    /// Per leaf, the most landing pages one tier load has taken: the free
    /// pages [`Engine::reclaim_ahead`] keeps ready for the next one.
    landing_high: Vec<u64>,
}

/// The hit rule of a leaf of `class` in a pool of `page`-token pages.
fn hit_rule(class: spec::LeafClass, page: u32) -> RuleKind {
    match class.kind() {
        // A leaf outside the prefix cache never hits nor blocks one.
        _ if !class.cacheable() => RuleKind::Always,
        LeafKind::Full => RuleKind::Full,
        // A drafter reads its window only from the prompt end on.
        LeafKind::Window { tokens } if class.replayed_window() => {
            RuleKind::PromptEndWindow { tokens, page }
        }
        LeafKind::Window { tokens } => RuleKind::Window {
            pages: spec::window_pages(tokens, page),
        },
        LeafKind::Recurrent => RuleKind::Recurrent,
        LeafKind::Scratch | LeafKind::Embedding => RuleKind::Always,
    }
}

/// `rules` for a disaggregated import's hit: a recurrent leaf is `Always`,
/// since the transfer writes its live row at the imported depth.
fn import_rules(rules: &[LeafRule]) -> Vec<LeafRule> {
    rules
        .iter()
        .map(|r| LeafRule {
            leaf: r.leaf,
            kind: match r.kind {
                RuleKind::Recurrent => RuleKind::Always,
                kind => kind,
            },
        })
        .collect()
}

impl Engine {
    #[must_use]
    pub fn new(plan: Plan, cfg: EngineConfig) -> Engine {
        let pool = Pool::new(&plan);
        let rules: Vec<LeafRule> = plan
            .leaves
            .iter()
            .map(|l| LeafRule {
                leaf: l.id,
                kind: hit_rule(l.class, plan.page_size),
            })
            .collect();
        let couples: Vec<SmallVec<[LeafId; 8]>> = plan
            .leaves
            .iter()
            .map(|l| match l.class.couple() {
                None => SmallVec::from_slice(&[l.id]),
                Some(c) => plan
                    .leaves
                    .iter()
                    .filter(|o| o.class.couple() == Some(c))
                    .map(|o| o.id)
                    .collect(),
            })
            .collect();
        // One group per couple (or uncoupled recurrent leaf), led by its first.
        let rec_groups: Vec<SmallVec<[LeafId; 8]>> = (plan.leaves.iter())
            .filter(|l| l.class.kind() == LeafKind::Recurrent && couples[l.id.index()][0] == l.id)
            .map(|l| couples[l.id.index()].clone())
            .collect();
        Engine {
            window_fill: vec![[None; 2]; plan.leaves.len()],
            checkpoint_granularity: plan.checkpoint_granularity(),
            local_anchor_stride: geometry::local_window_anchor_stride(&plan),
            tier_anchor_stride: geometry::tier_window_anchor_stride(&plan),
            lost: std::collections::VecDeque::new(),
            pack_floor: accounting::huge_pages_needed(
                &plan,
                &accounting::max_request_demand(&plan),
            ) + u64::try_from(plan.leaves.len()).expect("leaf count fits u64"),
            // An entry holds at least one page: size the index for all of
            // them at boot.
            chain: PrefixIndex::with_capacity(
                plan.leaves
                    .iter()
                    .map(|l| plan.huge_pages as usize * l.ratio as usize)
                    .sum(),
            ),
            // An image entry holds at least one page: size the index for all
            // of the Embedding leaf's pages at boot.
            images: plan
                .leaves
                .iter()
                .find(|l| l.class.kind() == LeafKind::Embedding)
                .map_or_else(ImageIndex::default, |l| {
                    ImageIndex::with_capacity(
                        usize::try_from(plan.block_count(l.id)).expect("block count fits usize"),
                    )
                }),
            reqs: BTreeMap::new(),
            leases: BTreeMap::new(),
            next_lease: 1,
            clock: 0,
            full_loss_epoch: 0,
            tier: TierState {
                healthy: true,
                ..TierState::default()
            },
            ops: Vec::new(),
            op_pages: HashSet::new(),
            freed_ops: HashMap::new(),
            events: Vec::new(),
            #[cfg(any(test, feature = "testing"))]
            page_log: Vec::new(),
            stats: Stats::default(),
            import_rules: import_rules(&rules),
            rules,
            couples,
            rec_groups,
            step_grant: None,
            compactor: compact::Compactor::new(&plan),
            admit_tail: None,
            tails_on: tail::tails_on(&plan, &cfg),
            holds: BTreeMap::new(),
            hold_min_pages: hold::hold_min_pages(&plan),
            peer_pending: Vec::new(),
            peer_reads: PeerReads::new(),
            peer_side: false,
            peer_loads: BTreeMap::new(),
            next_peer_load: 0,
            landing_high: vec![0; plan.leaves.len()],
            pool,
            cfg,
            plan,
            mirror: None,
            hot_pages: 0,
            lease_min_pages: 0,
            sparse_outbox: Vec::new(),
            sparse_running: Vec::new(),
        }
    }

    /// Test hook: write `id` into slot `p` of `leaf` of request `req`
    /// without touching refcounts, to prove the invariant checker notices.
    #[cfg(test)]
    pub(crate) fn corrupt_slot_for_test(&mut self, req: ReqId, leaf: usize, p: u32, id: LittleId) {
        if let Some(r) = self.reqs.get_mut(&req) {
            r.slots[leaf].set(p, id, false);
        }
    }

    // ---- read access ----------------------------------------------------------

    #[must_use]
    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    #[must_use]
    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    #[must_use]
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    #[must_use]
    pub fn chain(&self) -> &PrefixIndex {
        &self.chain
    }

    /// Record the prefix index's local presence changes from now on, or
    /// stop and forget them ([`PrefixIndex::watch_residency`]).
    pub fn watch_residency(&mut self, on: bool) {
        self.chain.watch_residency(on);
    }

    /// Move the prefix index's local presence changes since the last take to
    /// the end of `out` ([`PrefixIndex::take_residency_changes`]).
    pub fn take_residency_changes(&mut self, out: &mut Vec<ResidencyChange>) {
        self.chain.take_residency_changes(out);
    }

    #[must_use]
    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// The pool's usage, prompt-checkpoint holds counted as cached, as every
    /// fit check counts them (`hold.rs`).
    #[must_use]
    pub fn usage(&self) -> Usage {
        self.usage_holds_dropped()
    }

    /// How much of the pool requests hold, in percent, as the KV-pressure
    /// valve reads it ([`accounting::pressure_pct`]); holds count as cached.
    #[must_use]
    pub fn pressure_pct(&self) -> f64 {
        if self.holds.is_empty() {
            return accounting::pressure_pct(&self.plan, self.pool.usage_sums().0);
        }
        accounting::pressure_pct(&self.plan, &self.usage().leaves)
    }

    /// Per leaf, the little pages the leaf alone could still take once
    /// `reserve` is set aside: its free and cached pages, plus the pristine
    /// and evictable huge pages the other leaves' reserves leave, at its ratio,
    /// less its own reserve. A gauge, not a fit check: leaves share the
    /// pristine pages, so the entries do not add up.
    #[must_use]
    pub fn headroom(&self, reserve: &Demand) -> Vec<u64> {
        let u = self.usage();
        let spare = u.pristine + u.evictable;
        self.plan
            .leaves
            .iter()
            .map(|l| {
                let others: u64 = self
                    .plan
                    .leaves
                    .iter()
                    .filter(|o| o.id != l.id)
                    .map(|o| u64::from(reserve.get(o.id)).div_ceil(u64::from(o.ratio)))
                    .sum();
                let own = &u.leaves[l.id.index()];
                (own.pristine + own.evictable + spare.saturating_sub(others) * u64::from(l.ratio))
                    .saturating_sub(u64::from(reserve.get(l.id)))
            })
            .collect()
    }

    /// Per leaf, the little pages seated requests hold past the tokens they
    /// computed (an import still reading has computed none). Scans every
    /// seated request.
    #[must_use]
    pub fn unwritten_pages(&self) -> Vec<u64> {
        let page = self.plan.page_size.max(1);
        let mut out = vec![0u64; self.plan.leaves.len()];
        for r in self.reqs.values() {
            let written = r.computed.div_ceil(page);
            for (i, slots) in r.slots.iter().enumerate() {
                if !matches!(
                    self.plan.leaves[i].class.binding(),
                    spec::LeafBinding::Paged { .. }
                ) {
                    continue;
                }
                out[i] += slots.held().filter(|(p, _)| *p >= written).count() as u64;
            }
        }
        out
    }

    /// Seated requests: admitted and not yet released or preempted.
    #[must_use]
    pub fn seated(&self) -> usize {
        self.reqs.len()
    }

    #[must_use]
    pub fn request(&self, id: ReqId) -> Option<&RequestKv> {
        self.reqs.get(&id)
    }

    /// The live page of recurrent `leaf` the graph reads and writes for
    /// `id`: the page a hand-off of the request's state moves. `None` for an
    /// unknown request, a leaf that is not recurrent, or a request whose
    /// state is still landing.
    #[must_use]
    pub fn live_row(&self, id: ReqId, leaf: LeafId) -> Option<LittleId> {
        let req = self.reqs.get(&id)?;
        let (group, pos) = self
            .rec_groups
            .iter()
            .enumerate()
            .find_map(|(g, group)| group.iter().position(|l| *l == leaf).map(|pos| (g, pos)))?;
        let page = *req.rec.get(group)?.live.get(pos)?;
        (!page.is_null()).then_some(page)
    }

    pub fn requests(&self) -> impl Iterator<Item = &RequestKv> {
        self.reqs.values()
    }

    #[must_use]
    pub fn lease_pages(&self, lease: LeaseId) -> Option<&[(LeafId, LittleId)]> {
        self.leases.get(&lease).map(Vec::as_slice)
    }

    #[must_use]
    pub fn outstanding_leases(&self) -> usize {
        self.leases.len()
    }

    /// Ops queued since the last call, in execution order (copies out of
    /// live pages, zeros, peer copies, copies into live pages), without those
    /// of a page freed since they were queued: its owner is gone and the page
    /// may belong to someone else now. Compaction's copies are never
    /// dropped and lead their phase: both ends stay pinned until they have
    /// executed. O(ops), which one step's admissions bound.
    ///
    /// For a driver that runs the ops as it takes them (a device model, a
    /// benchmark): compaction counts its copies as executed. A driver that
    /// launches them with a forward uses [`Engine::take_ops_carried_by`].
    pub fn take_ops(&mut self) -> Vec<Op> {
        self.take_ops_as(compact::Carrier::Taken)
    }

    /// [`Engine::take_ops`] for ops that run on the replica's stream before
    /// forward `forward`: compaction counts its copies as executed once a
    /// forward at or past `forward` retires ([`Engine::retire`]).
    pub fn take_ops_carried_by(&mut self, forward: u64) -> Vec<Op> {
        self.take_ops_as(compact::Carrier::Forward(forward))
    }

    fn take_ops_as(&mut self, carrier: compact::Carrier) -> Vec<Op> {
        let mut ops = std::mem::take(&mut self.ops);
        self.op_pages.clear();
        if !self.freed_ops.is_empty() {
            let freed = std::mem::take(&mut self.freed_ops);
            let dead = |leaf, id, at| freed.get(&(leaf, id)).is_some_and(|n| at < *n);
            let mut at = 0;
            ops.retain(|op| {
                at += 1;
                match *op {
                    Op::Zero { leaf, id } => !dead(leaf, id, at - 1),
                    Op::Copy { leaf, src, dst, .. } => {
                        !dead(leaf, src, at - 1) && !dead(leaf, dst, at - 1)
                    }
                    // The source is another replica's page; only the
                    // destination's owner can be gone.
                    Op::PeerCopy { leaf, dst, .. } => !dead(leaf, dst, at - 1),
                }
            });
        }
        if !self.compactor.copies.is_empty() {
            ops.splice(0..0, self.compactor.copies.drain(..));
            self.compactor.handed_out(carrier);
        }
        ops::order_ops(&mut ops);
        ops
    }

    pub fn take_events(&mut self) -> Vec<Event> {
        std::mem::take(&mut self.events)
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn take_page_events(&mut self) -> Vec<PageEvent> {
        std::mem::take(&mut self.page_log)
    }

    /// The key a local presence change of entry `node` names in the
    /// residency log: the entry's own. `None` for a tail, whose change
    /// the log does not carry.
    #[cfg(any(test, feature = "testing"))]
    fn residency_log_key(&self, node: NodeIdx) -> Option<PageKey> {
        (self.chain.node(node).tail == 0).then(|| self.chain.node(node).key)
    }

    // ---- clock, references ----------------------------------------------------

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Queue a device op, remembering the pages it names.
    fn queue_op(&mut self, op: Op) {
        match op {
            Op::Zero { leaf, id } => {
                self.op_pages.insert((leaf, id));
            }
            Op::Copy { leaf, src, dst, .. } => {
                self.op_pages.extend([(leaf, src), (leaf, dst)]);
            }
            // The copy overwrites the whole destination page.
            Op::PeerCopy { leaf, dst, .. } => {
                self.op_pages.insert((leaf, dst));
            }
        }
        self.ops.push(op);
    }

    /// Take one reference on a page (a cached page leaves its LRU).
    fn claim_page(&mut self, leaf: LeafId, id: LittleId) {
        self.pool.incref(leaf, id);
    }

    /// Drop one reference; published pages enter the LRU, others free.
    /// Returns what the pool did with the page: a page another reference
    /// still holds ([`Decref::StillActive`]) leaves the pool with nothing.
    fn release_page(&mut self, leaf: LeafId, id: LittleId) -> Decref {
        let stamp = self.tick();
        let out = self.pool.decref(leaf, id, stamp);
        if out == Decref::Pristine {
            // The page's bytes are gone: so is any host copy of them.
            self.release_device_mirror(leaf, id);
            if self.op_pages.remove(&(leaf, id)) {
                // Its queued ops die with the owner, so the next owner zeroes the
                // page itself: the dropped zero is the one that cleared the mark.
                self.freed_ops.insert((leaf, id), self.ops.len());
                self.pool.mark_stale(leaf, id);
            }
        }
        self.relink_block(leaf, id);
        out
    }

    /// Drop a pin as [`Engine::release_page`] drops a reference. A save pin
    /// taken on a cached page returns the page, and its entry, to the head.
    fn unpin(&mut self, leaf: LeafId, id: LittleId, flag: tier::TierBits) {
        let in_place = self.pool.meta(leaf, id).refront;
        let stamp = self.tick();
        if self.pool.remove_pin(leaf, id, flag, stamp) == Decref::Pristine {
            self.release_device_mirror(leaf, id);
        }
        if in_place {
            self.refront_entry(leaf, id);
        } else {
            self.relink_block(leaf, id);
        }
    }

    /// After page `id` returned to the head of its bucket, return its entry
    /// to the head of the block LRU too, if it is an evictable leaf block.
    fn refront_entry(&mut self, leaf: LeafId, id: LittleId) {
        if let Some(n) = self.pool.meta(leaf, id).node
            && !self.chain.in_lru(n)
            && self.leaf_block(n)
        {
            self.chain.lru_push_front(n);
        }
    }

    // ---- demand and admission accounting -----------------------------------

    /// Whether `demand` can be allocated now. Exact: `true` iff
    /// allocating it succeeds, in any order of leaves; see [`accounting`].
    #[must_use]
    pub fn can_satisfy(&self, demand: &Demand) -> bool {
        self.fit(demand, &[]).is_ok()
    }

    /// Plan `demand`, the merged grow demand of one step, once: until
    /// [`Engine::end_step`], each grow allocates under that one grant instead
    /// of planning alone. Each plan alone is exact, but the slack it hands a
    /// leaf (a pristine page instead of evicting the leaf's own cached page)
    /// can spend a unit a later grow of the step needs; the merged plan budgets
    /// the whole step. Returns whether the merged demand fits; when it does
    /// not, every grow plans alone, as without a step.
    pub fn begin_step(&mut self, demand: &Demand) -> bool {
        self.compact();
        self.step_grant = self.room_for(demand, &[]).ok();
        self.step_grant.is_some()
    }

    pub fn end_step(&mut self) {
        self.step_grant = None;
    }

    /// Whether `demand` fits, with the holds counted as dropped
    /// ([`Engine::can_satisfy`]), and the shared-unit budgets it would
    /// allocate under; `None` if it does not fit. For schedulers that want
    /// more than a yes: the engine allocates under [`Engine::room_for`].
    #[must_use]
    pub fn plan_demand(&self, demand: &Demand, own_hit: &[(LeafId, LittleId)]) -> Option<Grant> {
        self.fit(demand, own_hit).ok()
    }

    /// Demand of a new request taking its first chunk through token
    /// `through` after a hit of `hit_pages`. `reserve` adds the
    /// decode reserve the scheduler gates on.
    #[must_use]
    pub fn demand_for_admit(&self, through: u32, hit_pages: u32, reserve: bool) -> Demand {
        let page = self.plan.page_size;
        let tp = through.div_ceil(page);
        let mut d = Demand::zeros(self.plan.leaves.len());
        for l in &self.plan.leaves {
            let n = match l.class.kind() {
                // A window leaf starts at the hit too: `ws(hit * page) <= hit`.
                LeafKind::Full | LeafKind::Window { .. } => {
                    tp.saturating_sub(hit_pages) + u32::from(reserve) * DECODE_RESERVE_PAGES
                }
                LeafKind::Recurrent => accounting::recurrent_pages(&self.plan),
                LeafKind::Scratch => 1,
                // No token demands an embedding page, so admission takes none.
                LeafKind::Embedding => 0,
            };
            d.add(l.id, n);
        }
        d
    }

    /// What a new request admitted through its first token, then grown to
    /// `through` with queries from `min_q`, holds: a window leaf only
    /// `[ws(min_q), tp)`, since the grow reclaims below that before it allocates,
    /// and a recurrent leaf only its live page. `successor` adds the rung
    /// pages admission gates on with prefix caching, which only a rung takes.
    #[must_use]
    pub fn demand_for_grown_admit(&self, through: u32, min_q: u32, successor: bool) -> Demand {
        let page = self.plan.page_size;
        let mut d = self.demand_for_admit(through.min(self.plan.max_seq_len), 0, false);
        for l in &self.plan.leaves {
            let i = l.id.index();
            match l.class.kind() {
                LeafKind::Window { tokens } => {
                    d.pages[i] = d.pages[i].saturating_sub(window_start_page(tokens, min_q, page));
                }
                LeafKind::Recurrent if !successor => d.pages[i] = 1,
                _ => {}
            }
        }
        d
    }

    // ---- leases -----------------------------------------------------------------

    fn new_lease(&mut self, pages: Vec<(LeafId, LittleId)>) -> LeaseId {
        let id = LeaseId(self.next_lease);
        self.next_lease += 1;
        self.leases.insert(id, pages);
        id
    }

    /// Drop a lease: its pages return to the free lists or the cache. They
    /// go back deepest first, so the pages of a published prefix are queued
    /// tail before head: eviction takes the least useful page of a released
    /// prefix first and its head stays hit-able the longest.
    pub fn drop_lease(&mut self, lease: LeaseId) {
        let Some(pages) = self.leases.remove(&lease) else {
            return;
        };
        // Release deepest first across every leaf, refreshing the cached
        // pages (rungs, anchor windows) published at the same depths, so a
        // page's recency follows its depth on the path. O(pages log pages).
        let depth = |e: &Self, leaf: LeafId, id: LittleId| {
            e.pool
                .meta(leaf, id)
                .node
                .map_or(u32::MAX, |n| e.chain.node(n).depth)
        };
        let mut order: Vec<(u32, LeafId, LittleId)> = pages
            .into_iter()
            .rev()
            .map(|(leaf, id)| (depth(self, leaf, id), leaf, id))
            .collect();
        order.sort_by_key(|o| std::cmp::Reverse(o.0));
        // Unpublished pages sort first; the walk starts at the deepest entry.
        let deepest = order
            .iter()
            .find_map(|(_, leaf, id)| self.pool.meta(*leaf, *id).node);
        // A lease holds one node per depth, so the pages of a node are adjacent.
        let mut prev = None;
        for (_, leaf, id) in order {
            let node = self.pool.meta(leaf, id).node;
            self.release_page(leaf, id);
            let Some(n) = node.filter(|n| self.chain.is_live(*n, self.chain.generation(*n))) else {
                continue;
            };
            if prev.replace(n) == Some(n) || self.chain.node(n).local().len() <= 1 {
                continue;
            }
            let cached: SmallVec<[(LeafId, LittleId); 4]> = self
                .chain
                .node(n)
                .local()
                .iter()
                .copied()
                .filter(|(l, p)| *l != leaf && self.pool.meta(*l, *p).state == PageState::Evictable)
                .collect();
            for (l, p) in cached {
                let (bucket, stamp) = (self.pool.meta(l, p).bucket, self.tick());
                self.pool.meta_mut(l, p).stamp = stamp;
                self.pool.requeue(l, p, bucket);
            }
        }
        if let Some(n) = deepest {
            self.kill_endless_tail(n);
        }
    }

    /// In a recurrent pool a hit must end at a rung, so the pages of a
    /// branch below its deepest rung serve nothing: walk up from the
    /// released request's deepest entry while it has no rung and no other
    /// branch, and demote what is cached there. O(entries walked), at most
    /// the request's pages.
    pub(super) fn kill_endless_tail(&mut self, mut n: NodeIdx) {
        if self.rec_groups.is_empty() {
            return;
        }
        let mut child: Option<NodeIdx> = None;
        loop {
            if !self.chain.is_live(n, self.chain.generation(n)) {
                return;
            }
            let node = self.chain.node(n);
            let rung = node
                .local()
                .iter()
                .any(|(l, _)| self.plan.leaf(*l).class.kind() == LeafKind::Recurrent);
            let kids: SmallVec<[NodeIdx; 2]> = self.chain.page_children(n).take(2).collect();
            if rung || kids.as_slice() != child.as_slice() {
                return;
            }
            let pages: SmallVec<[(LeafId, LittleId); 4]> = node.local().iter().copied().collect();
            for (l, p) in pages {
                let m = self.pool.meta(l, p);
                if m.state == PageState::Evictable && m.bucket != evict::Bucket::Dead {
                    self.pool.requeue(l, p, evict::Bucket::Dead);
                }
            }
            child = Some(n);
            let Some(p) = self.chain.parent(n) else {
                return;
            };
            n = p;
        }
    }

    // ---- prefix cache ------------------------------------------------------------

    /// Whether request `id`'s page `page` of `leaf` holds bytes that came from
    /// a tier, this node's ([`TierBits::RESTORED`](tier::TierBits::RESTORED))
    /// or a remote instance's ([`TierBits::REMOTE`](tier::TierBits::REMOTE)):
    /// an export tells its reader so, and the reader never offloads them.
    #[must_use]
    pub fn page_restored(&self, id: ReqId, leaf: LeafId, page: usize) -> bool {
        self.reqs
            .get(&id)
            .and_then(|r| r.slots.get(leaf.index()))
            .and_then(|s| s.pages.get(page))
            .is_some_and(|p| {
                if p.is_null() {
                    return false;
                }
                let bits = self.pool.meta(leaf, *p).tier;
                bits.contains(tier::TierBits::RESTORED) || bits.contains(tier::TierBits::REMOTE)
            })
    }

    /// Mark request `id`'s page `page` of `leaf` as restored: an imported page
    /// whose exporter restored it from the tier (or could not say). It is then
    /// never staged for a save, here or after a later export. A null or
    /// missing page is a no-op.
    pub fn mark_restored(&mut self, id: ReqId, leaf: LeafId, page: usize) {
        let Some(p) = self
            .reqs
            .get(&id)
            .and_then(|r| r.slots.get(leaf.index()))
            .and_then(|s| s.pages.get(page))
            .copied()
            .filter(|p| !p.is_null())
        else {
            return;
        };
        let m = self.pool.meta_mut(leaf, p);
        m.tier = m.tier.with(tier::TierBits::RESTORED);
    }

    /// Drop every cached page no request or lease holds, and the chain nodes
    /// left without a page. Pages a running request (or a lease, or an
    /// in-flight transfer pin) holds stay published and hit-able until their
    /// holder releases them: the same "drop every commit no request is
    /// holding" as MAX Python's `reset_prefix_cache`. Returns the number of
    /// cached pages evicted.
    ///
    /// Each hash entry is removed when its last local page goes away. Held
    /// pages retain their entries; a page only a compaction move or a prompt
    /// checkpoint hold holds is cache, and goes too. Joint-hit checks reject missing
    /// full-attention history even when later hash entries remain cached.
    ///
    /// Cached images stay. They are a vision cache, not a token prefix, and
    /// the host vision cache also survives a prefix-cache reset.
    pub fn reset_prefix_cache(&mut self) -> usize {
        self.drop_all_holds();
        let mut evicted = 0;
        let leaves: Vec<LeafId> = self
            .plan
            .leaves
            .iter()
            .filter(|l| l.class.kind() != LeafKind::Embedding)
            .map(|l| l.id)
            .collect();
        for leaf in leaves {
            let cached: Vec<LittleId> = self.pool.evictable_pages(leaf).map(|k| k.id).collect();
            for id in cached {
                // A coupled sibling may already have gone with an earlier page.
                if self.pool.meta(leaf, id).state == PageState::Evictable {
                    self.evict_cached(leaf, id);
                    evicted += 1;
                }
            }
        }
        self.drop_unheld_move_sources();
        evicted
    }

    /// Chain keys of the first `pages` full pages of `tokens`, media-salted
    ///.
    #[must_use]
    pub fn chain_keys(&self, tokens: &[u32], media: &[MediaHashSpan], pages: u32) -> Vec<PageKey> {
        chain_keys(
            self.plan.page_size,
            tokens,
            media,
            pages,
            PageKey::UNCOMMITTED,
            0,
        )
    }

    /// Siblings of a leaf that are published and evicted with it.
    fn couple_of(&self, leaf: LeafId) -> &[LeafId] {
        &self.couples[leaf.index()]
    }

    /// Whether `leaf` holds a resident little page for chain page `p`; a
    /// recurrent rung is present only when every coupled page is.
    fn local_resident<P: ChainPath + ?Sized>(&self, path: &P, leaf: LeafId, p: u32) -> bool {
        let Some(n) = path.node(p) else {
            return false;
        };
        let node = self.chain.node(n);
        self.couple_of(leaf)
            .iter()
            .all(|l| node.local_page(*l).is_some())
    }

    /// [`Engine::local_resident`] for a page no peer copy is still filling: a
    /// copy's destination holds garbage until its fence completes, so an
    /// import (whose reader may be exported or read off the replica's compute
    /// stream) never claims one.
    fn local_settled(&self, path: &[Option<NodeIdx>], leaf: LeafId, p: u32) -> bool {
        let Some(Some(n)) = path.get(p as usize) else {
            return false;
        };
        let node = self.chain.node(*n);
        self.couple_of(leaf).iter().all(|l| {
            node.local_page(*l).is_some_and(|id| {
                !self
                    .pool
                    .meta(*l, id)
                    .tier
                    .contains(tier::TierBits::PEER_PENDING)
            })
        })
    }

    /// Whether a page held here counts as a device hit: not in the
    /// connector-only mode, where a device-resident page is still saved to the
    /// tier but serves no hit, so every prefix hit comes through the tier.
    fn counts_as_device_hit<P: ChainPath + ?Sized>(&self, path: &P, leaf: LeafId, p: u32) -> bool {
        !self.cfg.only_tier_hits && self.local_resident(path, leaf, p)
    }

    /// `local OR peer OR tier` residency for a hit, with the same coupled-rung
    /// rule; in the connector-only mode the local term never counts (and no
    /// peer is probed), so the joint hit answers from the tier alone.
    fn present<P: ChainPath + ?Sized>(
        &self,
        path: &P,
        pres: Option<&TierPresence>,
        peer: Option<&PeerPresence>,
        leaf: LeafId,
        p: u32,
    ) -> bool {
        self.couple_of(leaf).iter().all(|l| {
            self.counts_as_device_hit(path, *l, p)
                || peer.is_some_and(|x| x.present(*l, p))
                || pres.is_some_and(|t| t.present(*l, p))
        })
    }

    /// The local joint hit for a prompt, in pages (capped by the "no 100% hit"
    /// rule), without claiming anything.
    #[must_use]
    pub fn hit_pages(&self, tokens: &[u32], media: &[MediaHashSpan]) -> u32 {
        self.hit_pages_with(tokens, media, None).0
    }

    /// `(local, joint)` hit pages, the joint one over `local OR presence`.
    #[must_use]
    pub fn hit_pages_with(
        &self,
        tokens: &[u32],
        media: &[MediaHashSpan],
        pres: Option<&TierPresence>,
    ) -> (u32, u32) {
        if !self.plan.prefix_caching || tokens.is_empty() {
            return (0, 0);
        }
        let cap =
            u32::try_from((tokens.len() - 1) / self.plan.page_size as usize).unwrap_or(u32::MAX);
        let len = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
        let keys = self.chain_keys(tokens, media, cap);
        let path = self.chain.path(&keys);
        let local = hit::joint_hit(&self.rules, cap, len, &|l, p| {
            self.counts_as_device_hit(&path, l, p)
        });
        let joint = match pres {
            None => local,
            Some(_) => hit::joint_hit(&self.rules, cap, len, &|l, p| {
                self.present(&path, pres, None, l, p)
            }),
        };
        (local, joint)
    }

    /// The local joint hit, in pages, of a `len`-token sequence whose chained
    /// page keys are `keys` (one per complete page, as [`chain_keys`] hashes
    /// them), without hashing. A hit never reaches past the keys.
    #[must_use]
    pub fn resident_prefix_pages(&self, keys: &[PageKey], len: usize) -> u32 {
        self.resident_prefix_pages_resolved(keys, len).0
    }

    /// [`Self::resident_prefix_pages`]'s answer with the chain depth its walk
    /// read, for a consumer that caches the answer until a page it read
    /// changes residency. A full-attention leaf bounds the hit at the first
    /// page it misses, so the walk reads one page past the hit and that
    /// page's key is what a lengthening change touches; a window or
    /// recurrent leaf reads every page below the cap.
    #[must_use]
    pub fn resident_prefix_pages_resolved(&self, keys: &[PageKey], len: usize) -> (u32, u32) {
        let keys = &keys[..self.hit_cap_of(keys, len) as usize];
        let path = self.chain.lazy_path(keys);
        let hit = self.local_hit_on(&path, keys.len(), len);
        let resolved = u32::try_from(path.resolved()).expect("the walk is bounded by the cap");
        (hit, resolved)
    }

    /// The chain entries of `keys` in this engine's prefix index, resolved
    /// once for an admission that reads them several times (its hit, peer
    /// probe, gate, claim and tier query).
    #[must_use]
    pub fn chain_path(&self, keys: &[PageKey]) -> Vec<Option<NodeIdx>> {
        self.chain.path(keys)
    }

    /// The local joint hit over the chain entries `path` already resolved,
    /// for a `len`-token sequence whose hit may cover `cap` pages.
    pub(crate) fn local_hit_on<P: ChainPath + ?Sized>(
        &self,
        path: &P,
        cap: usize,
        len: usize,
    ) -> u32 {
        let cap = u32::try_from(cap).unwrap_or(u32::MAX);
        let len = u32::try_from(len).unwrap_or(u32::MAX);
        hit::joint_hit(&self.rules, cap, len, &|l, p| {
            self.counts_as_device_hit(path, l, p)
        })
    }

    /// The pages a hit of a `len`-token sequence keyed `keys` may cover: one
    /// token is always left to compute, and a hit never reaches past the
    /// keys. Zero without prefix caching.
    #[must_use]
    pub fn hit_cap_of(&self, keys: &[PageKey], len: usize) -> u32 {
        if !self.plan.prefix_caching || len == 0 {
            return 0;
        }
        let cap = (len - 1) / self.plan.page_size as usize;
        u32::try_from(cap.min(keys.len())).unwrap_or(u32::MAX)
    }

    /// Whether a hit of `pages` replays a window it rebuilds, as its
    /// admission would decide ([`Admitted::replays_window`]): any hit, when
    /// the pool has a request-private window, which it never caches.
    #[must_use]
    pub fn hit_replays_window(&self, pages: u32) -> bool {
        self.plan.hit_replays_window(pages)
    }

    /// The joint hit of [`Engine::hit_pages_with`], over `local OR presence`,
    /// for a `len`-token sequence whose chained page keys are `keys` (a
    /// [`TierQuery`]'s), without hashing.
    #[must_use]
    pub fn joint_hit_pages(
        &self,
        keys: &[PageKey],
        len: usize,
        pres: Option<&TierPresence>,
    ) -> u32 {
        let cap = self.hit_cap_of(keys, len);
        let path = self.chain.lazy_path(&keys[..cap as usize]);
        let len = u32::try_from(len).unwrap_or(u32::MAX);
        hit::joint_hit(&self.rules, cap, len, &|l, p| {
            self.present(&path, pres, None, l, p)
        })
    }
}

/// Chained page keys for pages `from..pages` seeded at `parent`, ending where
/// [`page_hash::extend_pages_with_media`] ends a chain.
pub(crate) fn chain_keys(
    page_size: u32,
    tokens: &[u32],
    media: &[MediaHashSpan],
    pages: u32,
    parent: PageKey,
    from: u32,
) -> Vec<PageKey> {
    let ps = page_size as usize;
    let whole = tokens.len().checked_div(ps).unwrap_or(0);
    let end = (pages as usize).min(whole);
    let mut out = Vec::with_capacity(end.saturating_sub(from as usize));
    page_hash::extend_pages_with_media(&mut out, parent, from as usize..end, ps, media, |i| {
        tokens.get(i).map(|t| i64::from(*t))
    });
    out
}

/// First page a window leaf still needs for queries starting at `q`:
/// `floor((q - w + 1) / page)`, 0 while the window has not filled.
#[must_use]
pub fn window_start_page(window_tokens: u32, q: u32, page_size: u32) -> u32 {
    (q + 1).saturating_sub(window_tokens) / page_size
}

#[cfg(test)]
mod tests {
    use super::env_switch;

    /// The on/off parse behind every `EngineConfig` environment switch: on for the truthy
    /// spellings, case-insensitive, off for unset and anything else.
    #[test]
    fn env_switch_parses_the_truthy_spellings() {
        for on in ["1", "true", "yes", "y", "TRUE", "Yes"] {
            assert!(env_switch(Some(on)), "{on}");
        }
        for off in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some("n"),
            Some("on"),
        ] {
            assert!(!env_switch(off), "{off:?}");
        }
    }
}
