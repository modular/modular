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
//! Test support for the pool (feature `testing`, or `cfg(test)`): spec and
//! engine builders, a mock tier, a content-tag recorder that replays ops, and
//! a reference model of residency and hits.
//!
//! The recorder gives every little page a content tag (what a fake forward
//! "wrote"), so a stale publish or a use-after-free shows up as a page whose
//! tag does not match the chain key it is published under.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    num::NonZeroU32,
};

use page_hash::PageKey;
use smallvec::SmallVec;

use super::{
    Engine, EngineConfig, PageEvent,
    geometry::{Layout, Plan, PlanLeaf, SearchBounds, plan, plan_with_bounds},
    ops::Op,
    peer::PeerPage,
    slab::PageState,
    spec::{
        Caching, CoupleId, InForwardCheckpoint, KvSpec, LeafClass, LeafId, LeafKind, LeafRole,
        LeafSpec, LittleId, RowTable, ScratchInit,
    },
    tier::{TierPresence, TierQuery},
};

const MIB: u64 = 1 << 20;

/// Builds a [`KvSpec`] with leaf pages measured in MiB, so `H` is the LCM in
/// MiB and ratios are small integers.
#[derive(Debug, Clone)]
pub struct TestSpec {
    leaves: Vec<LeafSpec>,
    page_size: u32,
    max_seq_len: u32,
    max_batch: u32,
    prefix_caching: bool,
    next_couple: u16,
    /// The planner's pad budget ([`Self::padding`]).
    padding: f64,
}

impl Default for TestSpec {
    fn default() -> Self {
        Self::new()
    }
}

impl TestSpec {
    #[must_use]
    pub fn new() -> Self {
        TestSpec {
            leaves: Vec::new(),
            page_size: 16,
            max_seq_len: 256,
            max_batch: 8,
            prefix_caching: true,
            next_couple: 0,
            padding: 0.0,
        }
    }

    fn push(&mut self, name: &'static str, class: LeafClass, bytes: u64) -> &mut LeafSpec {
        self.leaves.push(LeafSpec {
            name,
            class,
            role: LeafRole::Target,
            scratch_init: ScratchInit::None,
            data_bytes: bytes,
            row_bytes: 4096,
            align_bytes: 16,
            stride_alignment: None,
            replicated_across_tp: false,
        });
        self.leaves.last_mut().expect("just pushed")
    }

    /// The next leaf's plainest class of `kind`, indexed by its position.
    fn next(&self, kind: LeafKind, layers: u32) -> LeafClass {
        class_of(
            kind,
            u32::try_from(self.leaves.len()).expect("leaf count"),
            layers,
        )
    }

    /// The last leaf's caching, which must be paged attention.
    fn set_caching(&mut self, to: Caching) {
        match &mut self.leaves.last_mut().expect("a leaf").class {
            LeafClass::Full { caching, .. } | LeafClass::Window { caching, .. } => *caching = to,
            other => panic!("{other:?} has no caching to set"),
        }
    }

    #[must_use]
    pub fn full(mut self, name: &'static str, mib: u64) -> Self {
        self.push(name, self.next(LeafKind::Full, 1), mib * MIB);
        self
    }

    /// A full leaf of exactly `bytes` per page.
    ///
    /// The row width fits the stride: the widest power-of-two row that divides
    /// it, at most 4 KiB and never below the 16-byte alignment. A registry
    /// stride such as MLA's 13,824 bytes is not a whole number of 4 KiB rows,
    /// and the planner only needs the row to divide the page.
    #[must_use]
    pub fn full_bytes(mut self, name: &'static str, bytes: u64) -> Self {
        self.push(name, self.next(LeafKind::Full, 1), bytes);
        self.fit_rows();
        self
    }

    /// The last leaf may pad: its page stride is a multiple of its rows.
    #[must_use]
    pub fn stride_aligned(mut self) -> Self {
        let leaf = self.leaves.last_mut().expect("a leaf to mark");
        leaf.stride_alignment = Some(leaf.row_bytes);
        self
    }

    /// Plan with this pad budget ([`SearchBounds::max_padding_fraction`]).
    #[must_use]
    pub fn padding(mut self, fraction: f64) -> Self {
        self.padding = fraction;
        self
    }

    /// The planner bounds [`Self::padding`] sets.
    #[must_use]
    pub fn bounds(&self) -> SearchBounds {
        SearchBounds {
            max_padding_fraction: self.padding,
            ..SearchBounds::default()
        }
    }

    /// An embedding leaf of `row`-byte rows capped at `rows` a page: its
    /// `data_bytes` is the cap, the largest page it may get.
    #[must_use]
    pub fn embedding(mut self, name: &'static str, row: u64, rows: u64) -> Self {
        self.push(name, LeafClass::Embedding, row * rows).row_bytes = row;
        self
    }

    #[must_use]
    pub fn window(mut self, name: &'static str, tokens: u32, mib: u64) -> Self {
        self.push(name, self.next(LeafKind::Window { tokens }, 1), mib * MIB);
        self
    }

    /// A window leaf of exactly `bytes` per page, for a stride that is not a
    /// whole number of MiB. The row width fits the stride as [`Self::full_bytes`]
    /// does.
    #[must_use]
    pub fn window_bytes(mut self, name: &'static str, tokens: u32, bytes: u64) -> Self {
        self.push(name, self.next(LeafKind::Window { tokens }, 1), bytes);
        self.fit_rows();
        self
    }

    /// Fits the last leaf's row width to its page stride.
    fn fit_rows(&mut self) {
        let leaf = self.leaves.last_mut().expect("a leaf to fit");
        // Start at the stride's own power of two, capped at 4 KiB: a sub-4 KiB
        // stride otherwise starts at itself, which is neither a power of two nor
        // 16-byte aligned, and the planner rejects it for alignment instead of
        // the assertion below naming the stride that does not divide.
        let mut row = 4096_u64.min(leaf.data_bytes.next_power_of_two());
        while row > leaf.align_bytes && !leaf.data_bytes.is_multiple_of(row) {
            row /= 2;
        }
        // The row must divide the page, or the planner would lay out a leaf's
        // pages at a width its stride cannot express. A stride that reaches the
        // 16-byte alignment without dividing is a spec the caller has to fix, so
        // it fails here rather than as a plan nobody can explain.
        debug_assert!(
            leaf.data_bytes.is_multiple_of(row),
            "a {}-byte page leaves a row of {row} bytes that does not divide it",
            leaf.data_bytes
        );
        leaf.row_bytes = row;
    }

    #[must_use]
    pub fn recurrent(mut self, name: &'static str, mib: u64) -> Self {
        self.push(name, self.next(LeafKind::Recurrent, 4), mib * MIB);
        self
    }

    /// A coupled conv + state pair, allocated, published and evicted together.
    #[must_use]
    pub fn recurrent_pair(
        self,
        conv: &'static str,
        conv_mib: u64,
        state: &'static str,
        state_mib: u64,
    ) -> Self {
        self.recurrent_group(&[(conv, conv_mib), (state, state_mib)])
    }

    /// Marks the named recurrent leaves as written at in-forward checkpoints,
    /// two a row, as a graph that writes them declares.
    #[must_use]
    pub fn checkpointing(self, names: &[&str]) -> Self {
        self.checkpoint(
            names,
            InForwardCheckpoint::Written {
                granularity: 1,
                slots: 2,
            },
        )
    }

    /// Declares what the named recurrent leaves hold at a page boundary
    /// inside a forward.
    #[must_use]
    pub fn checkpoint(mut self, names: &[&str], to: InForwardCheckpoint) -> Self {
        for leaf in &mut self.leaves {
            if let LeafClass::Recurrent { checkpoint, .. } = &mut leaf.class
                && names.contains(&leaf.name)
            {
                *checkpoint = to;
            }
        }
        self
    }

    /// Coupled recurrent leaves of any width, such as GLM-5.3-Flash's conv,
    /// state and k-pool tail ring.
    #[must_use]
    pub fn recurrent_group(self, leaves: &[(&'static str, u64)]) -> Self {
        let layered: Vec<_> = leaves.iter().map(|&(name, mib)| (name, mib, 4)).collect();
        self.recurrent_group_layered(&layered)
    }

    /// Coupled recurrent leaves that each stage their own layer count, such
    /// as Inkling's conv rings over its global and local layers.
    #[must_use]
    pub fn recurrent_group_layered(mut self, leaves: &[(&'static str, u64, u32)]) -> Self {
        let c = CoupleId(self.next_couple);
        self.next_couple += 1;
        for &(name, mib, layers) in leaves {
            let pool = u32::try_from(self.leaves.len()).expect("leaf count");
            let class = LeafClass::Recurrent {
                rows: Some(RowTable { pool, layers }),
                couple: Some(c),
                checkpoint: InForwardCheckpoint::None,
            };
            self.push(name, class, mib * MIB);
        }
        self
    }

    #[must_use]
    pub fn scratch(mut self, name: &'static str, mib: u64) -> Self {
        self.push(name, self.next(LeafKind::Scratch, 4), mib * MIB);
        self
    }

    /// A paged scratch leaf (the V4.1 compressor-state ring): one block a
    /// request, its own kernels addressing it through LUT column zero.
    #[must_use]
    pub fn paged_scratch(mut self, name: &'static str, mib: u64) -> Self {
        let group_index = u32::try_from(self.leaves.len()).expect("leaf count");
        self.push(name, LeafClass::PagedScratch { group_index }, mib * MIB);
        self
    }

    #[must_use]
    pub fn scratch_zeroed(mut self, name: &'static str, mib: u64) -> Self {
        self = self.scratch(name, mib);
        self.leaves.last_mut().expect("leaf").scratch_init = ScratchInit::Zero;
        self
    }

    /// Zero every page the last leaf allocates fresh (a drafter's leaf).
    #[must_use]
    pub fn zero_fresh(mut self) -> Self {
        self.leaves.last_mut().expect("a leaf to mark").scratch_init = ScratchInit::Zero;
        self
    }

    /// The last leaf, a window, is a drafter's: a prefix hit needs only the
    /// pages it reads from the prompt end on.
    #[must_use]
    pub fn replayed_window(mut self) -> Self {
        let leaf = self.leaves.last().expect("a leaf");
        assert!(matches!(leaf.class, LeafClass::Window { .. }));
        self.set_caching(Caching::Replayed);
        self
    }

    #[must_use]
    pub fn private_window(mut self) -> Self {
        let leaf = self.leaves.last().expect("a leaf");
        assert!(matches!(leaf.class, LeafClass::Window { .. }));
        self.set_caching(Caching::Private);
        self
    }

    #[must_use]
    pub fn draft(mut self) -> Self {
        self.leaves.last_mut().expect("a leaf to mark").role = LeafRole::Draft;
        self
    }

    #[must_use]
    pub fn page_size(mut self, n: u32) -> Self {
        self.page_size = n;
        self
    }

    #[must_use]
    pub fn max_seq_len(mut self, n: u32) -> Self {
        self.max_seq_len = n;
        self
    }

    #[must_use]
    pub fn max_batch(mut self, n: u32) -> Self {
        self.max_batch = n;
        self
    }

    #[must_use]
    pub fn prefix_caching(mut self, on: bool) -> Self {
        self.prefix_caching = on;
        self
    }

    #[must_use]
    pub fn spec(&self) -> KvSpec {
        KvSpec {
            page_size: self.page_size,
            leaves: self.leaves.iter().cloned().collect(),
            max_seq_len: self.max_seq_len,
            max_batch_size: self.max_batch,
            prefix_caching: self.prefix_caching,
            dp_degree: 1,
        }
    }

    /// The pool bytes of a pool with exactly `m` huge pages beside the one
    /// each leaf pins.
    #[must_use]
    pub fn pool_bytes(&self, m: u64) -> u64 {
        let spec = self.spec();
        let l = plan_with_bounds(&spec, 1 << 40, None, &self.bounds())
            .expect("spec plans")
            .layout
            .expect("layout");
        (m + spec.leaves.len() as u64) * l.huge_bytes
    }

    /// Plan a pool of exactly `m` huge pages beside the pinned ones.
    ///
    /// # Panics
    /// On a spec the planner refuses, or an `m` that fails the boot checks.
    #[must_use]
    pub fn plan(&self, m: u64) -> Plan {
        plan_with_bounds(&self.spec(), self.pool_bytes(m), None, &self.bounds())
            .unwrap_or_else(|e| panic!("plan: {e}"))
    }

    #[must_use]
    pub fn engine(&self, m: u64) -> Engine {
        self.engine_with(
            m,
            EngineConfig {
                record_events: true,
                ..EngineConfig::default()
            },
        )
    }

    #[must_use]
    pub fn engine_with(&self, m: u64, cfg: EngineConfig) -> Engine {
        Engine::new(self.plan(m), cfg)
    }
}

/// The plainest leaf class of `kind`: shared paged attention through group
/// `index`, or uncoupled rows in pool `index`, `layers` a page (recurrent
/// rows carry state, scratch rows do not).
#[must_use]
pub fn class_of(kind: LeafKind, index: u32, layers: u32) -> LeafClass {
    match kind {
        LeafKind::Full => LeafClass::Full {
            group_index: index,
            caching: Caching::Shared,
            sparse_offload: false,
        },
        LeafKind::Window { tokens } => LeafClass::Window {
            tokens: NonZeroU32::new(tokens).expect("a nonzero window"),
            group_index: index,
            caching: Caching::Shared,
        },
        LeafKind::Recurrent => LeafClass::Recurrent {
            rows: Some(RowTable {
                pool: index,
                layers,
            }),
            couple: None,
            checkpoint: InForwardCheckpoint::None,
        },
        LeafKind::Scratch => LeafClass::Scratch {
            rows: Some(RowTable {
                pool: index,
                layers,
            }),
            carries_state: false,
        },
        LeafKind::Embedding => LeafClass::Embedding,
    }
}

const NAMES: [&str; 16] = [
    "l0", "l1", "l2", "l3", "l4", "l5", "l6", "l7", "l8", "l9", "l10", "l11", "l12", "l13", "l14",
    "l15",
];

/// A plan of `Full` leaves with the given ratios and `m` huge pages, with no
/// byte layout and no boot checks: for pool-level tests.
#[must_use]
pub fn plan_with_huge(ratios: &[u32], m: u32) -> Plan {
    Plan {
        page_size: 16,
        leaves: ratios
            .iter()
            .enumerate()
            .map(|(i, r)| PlanLeaf {
                id: LeafId(u16::try_from(i).expect("leaf count")),
                name: NAMES[i],
                class: class_of(LeafKind::Full, u32::try_from(i).expect("leaf count"), 1),
                role: LeafRole::Target,
                scratch_init: ScratchInit::None,
                ratio: *r,
                replicated_across_tp: false,
            })
            .collect(),
        huge_pages: m,
        max_seq_len: 4096,
        max_batch_size: 8,
        prefix_caching: true,
        dp_degree: 1,
        rung_period_pages: 1,
        lut_width: None,
        layout: None::<Layout>,
    }
}

/// The content a fake forward leaves in a little page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tag {
    #[default]
    Empty,
    /// A fully computed KV page with this chain key.
    Page(PageKey),
    /// A partly computed KV page.
    Partial,
    /// A recurrent state after `tokens` tokens; `key` is the chain key of the
    /// last full page when `tokens` is a page boundary.
    State { tokens: u32, key: PageKey },
}

/// Replays ops over tagged little pages, standing in for the device.
#[derive(Debug, Default, Clone)]
pub struct Recorder {
    tags: HashMap<(LeafId, LittleId), Tag>,
}

impl Recorder {
    #[must_use]
    pub fn tag(&self, leaf: LeafId, id: LittleId) -> Tag {
        self.tags.get(&(leaf, id)).copied().unwrap_or_default()
    }

    pub fn write(&mut self, leaf: LeafId, id: LittleId, tag: Tag) {
        self.tags.insert((leaf, id), tag);
    }

    /// Execute ops in the order the engine hands them out.
    ///
    /// # Panics
    /// On a peer copy, which needs the source replica's memory: use
    /// [`Recorder::apply_with`] or [`PeerSim`].
    pub fn apply(&mut self, ops: &[Op]) {
        self.apply_with(ops, &|_, _, _| {
            panic!("a peer copy needs the source replica's memory: use PeerSim")
        });
    }

    /// [`Recorder::apply`] with `peer` reading the content of a page of
    /// another replica (replica, leaf, page) for the peer copies.
    pub fn apply_with(&mut self, ops: &[Op], peer: &dyn Fn(u32, LeafId, LittleId) -> Tag) {
        for op in ops {
            match *op {
                Op::Zero { leaf, id } => {
                    self.tags.insert((leaf, id), Tag::Empty);
                }
                Op::Copy { leaf, src, dst, .. } => {
                    let t = self.tag(leaf, src);
                    self.tags.insert((leaf, dst), t);
                }
                Op::PeerCopy {
                    leaf,
                    src_replica,
                    src,
                    dst,
                } => {
                    let t = peer(src_replica, leaf, src);
                    self.tags.insert((leaf, dst), t);
                }
            }
        }
    }
}

/// A mock tier: a store of saved pages with their content, and
/// transfers that complete only when the test says so.
#[derive(Debug, Default, Clone)]
pub struct MockTier {
    pub store: HashMap<(LeafId, PageKey), Tag>,
    /// Lookups answer "absent" while the breaker is open.
    pub breaker_open: bool,
}

impl MockTier {
    /// One batched lookup: presence masks for exactly what was asked.
    #[must_use]
    pub fn lookup(&self, q: &TierQuery) -> TierPresence {
        let mut out = TierPresence::default();
        if self.breaker_open {
            return out;
        }
        for ask in &q.asks {
            for p in &ask.pages {
                if let Some(k) = q.keys.get(*p as usize)
                    && self.store.contains_key(&(ask.leaf, *k))
                {
                    out.set(ask.leaf, *p);
                }
            }
        }
        out
    }
}

/// Slow reference model of residency and hits: `Vec`-free brute force over
/// every endpoint, fed by the engine's publish and evict events. A tail's
/// publish lands under the tail's own key, which no prompt queries; the
/// matching eviction removes it again.
#[derive(Debug, Default, Clone)]
pub struct RefModel {
    resident: HashSet<(LeafId, PageKey)>,
}

impl RefModel {
    pub fn apply(&mut self, events: &[super::PageEvent]) {
        for e in events {
            match *e {
                super::PageEvent::Published { leaf, key, .. } => {
                    self.resident.insert((leaf, key));
                }
                super::PageEvent::Evicted { leaf, key, .. } => {
                    self.resident.remove(&(leaf, key));
                }
            }
        }
    }

    #[must_use]
    pub fn has(&self, leaf: LeafId, key: PageKey) -> bool {
        self.resident.contains(&(leaf, key))
    }

    /// The deepest endpoint (in pages, at most `cap`) of a `len`-token
    /// prompt every leaf accepts, computed straight from the reserve rules by
    /// trying all of them.
    #[must_use]
    pub fn hit(
        &self,
        e: &Engine,
        keys: &[PageKey],
        cap: u32,
        len: u32,
        extra: &dyn Fn(LeafId, u32) -> bool,
    ) -> u32 {
        let present = |leaf: LeafId, p: u32| -> bool {
            keys.get(p as usize).is_some_and(|k| self.has(leaf, *k)) || extra(leaf, p)
        };
        (0..=cap)
            .rev()
            .find(|end| {
                e.plan().leaves.iter().all(|l| {
                    let group: SmallVec<[LeafId; 2]> = e.couple_of(l.id).iter().copied().collect();
                    match l.class.kind() {
                        _ if !l.class.cacheable() => true,
                        LeafKind::Full => (0..*end).all(|p| present(l.id, p)),
                        // The drafter reads from the window that ends at the
                        // prompt end, so only its pages below `end` count.
                        LeafKind::Window { tokens } if l.class.replayed_window() => {
                            let start = len.saturating_sub(tokens) / e.plan().page_size;
                            (start.min(*end)..*end).all(|p| present(l.id, p))
                        }
                        LeafKind::Window { tokens } => {
                            let w = super::spec::window_pages(tokens, e.plan().page_size);
                            (end.saturating_sub(w)..*end).all(|p| present(l.id, p))
                        }
                        LeafKind::Recurrent => {
                            *end == 0 || group.iter().all(|g| present(*g, end - 1))
                        }
                        LeafKind::Scratch | LeafKind::Embedding => true,
                    }
                })
            })
            .unwrap_or(0)
    }
}

// ---- workload driver -----------------------------------------------------------

use std::collections::VecDeque;

use page_hash::MediaHashSpan;

use super::{
    LeaseId,
    invariants::{Violation, check_invariants},
    peer::{PeerPresence, probe_peers},
    recurrent::{Phase, Stamp},
    request::{Admit, AdmitCtx, Admitted, GrowError, Refusal, Release},
    spec::ReqId,
    tier::{Event, LoadPlan, SaveItem},
};

/// Deterministic pseudo-random tokens (never 0).
#[must_use]
pub fn gen_tokens(seed: u64, n: usize) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            u32::try_from(x % 50_000).expect("bounded") + 1
        })
        .collect()
}

impl Engine {
    /// The chained page keys of every complete page of `tokens`, as a
    /// request's `prefix_keys` hold them, for tests that ask the keyed
    /// queries of a token prompt.
    #[must_use]
    pub fn keys_of(&self, tokens: &[u32], media: &[MediaHashSpan]) -> std::sync::Arc<[PageKey]> {
        let pages = tokens.len() / self.plan().page_size as usize;
        self.chain_keys(tokens, media, u32::try_from(pages).expect("pages fit u32"))
            .into()
    }
}

/// A prompt of `total` tokens whose first `shared` tokens are the same for
/// every prompt of `family`, then unique to `uniq`.
#[must_use]
pub fn family_prompt(family: u64, shared: usize, uniq: u64, total: usize) -> Vec<u32> {
    let mut t = gen_tokens(1_000 + family, shared.min(total));
    t.extend(gen_tokens(1_000_000 + uniq, total.saturating_sub(shared)));
    t
}

#[derive(Debug, Clone, Copy)]
struct Fwd {
    id: u64,
    end: u32,
}

#[derive(Debug, Clone)]
pub struct SimReq {
    pub tokens: Vec<u32>,
    pub prompt_len: usize,
    pub media: Vec<MediaHashSpan>,
    /// Tokens whose forward was stamped / retired.
    pub stamped: u32,
    pub retired: u32,
    inflight: VecDeque<Fwd>,
    /// A speculative-decode row (accepted length unknown at stamp).
    pub spec: bool,
}

/// An engine plus everything a device would do: tagged page contents, a
/// mock tier, and a reference model. Every call keeps them in step.
pub struct Sim {
    pub eng: Engine,
    pub mem: Recorder,
    pub tier: MockTier,
    pub model: RefModel,
    pub reqs: BTreeMap<ReqId, SimReq>,
    pub leases: Vec<LeaseId>,
    pub tier_attached: bool,
    fseq: u64,
    inflight_saves: Vec<SaveItem>,
    inflight_loads: Vec<LoadPlan>,
    probes: Vec<(Vec<u32>, Vec<MediaHashSpan>)>,
    /// Events the engine reported since the last `take_events`.
    pub events: Vec<Event>,
    /// Page events the engine reported since the last
    /// `take_page_events_seen`, kept past the reference model's apply —
    /// but only while [`Sim::retain_page_events`] is on — so an oracle
    /// can read every presence transition.
    pub page_events: Vec<PageEvent>,
    /// Whether `sync` keeps the page events for an oracle; off by default,
    /// so they do not grow without bound.
    retain_page_events: bool,
    gen_seed: u64,
    /// Ops from the first peer copy of a batch on, held for [`PeerSim`] to
    /// run once the source replica's memory is at hand.
    pub(crate) deferred: Vec<Op>,
    /// Every op the engine handed out, in the order it ran them.
    pub ops_seen: Vec<Op>,
    /// Every side-stream peer copy handed out, as an op, in order.
    pub side_seen: Vec<Op>,
}

impl Sim {
    /// Peer copies handed out and held back for [`PeerSim::apply_step`].
    #[must_use]
    pub fn deferred_peer_copies(&mut self) -> usize {
        self.sync();
        self.deferred
            .iter()
            .filter(|o| matches!(o, Op::PeerCopy { .. }))
            .count()
    }
}

impl Sim {
    #[must_use]
    pub fn new(ts: &TestSpec, m: u64) -> Sim {
        Sim::with_engine(ts.engine(m))
    }

    /// [`Sim::new`] with exact-end tails forced off, for tests of the rung
    /// ladder alone (a hybrid pool turns tails on by default).
    #[must_use]
    pub fn without_tails(ts: &TestSpec, m: u64) -> Sim {
        Sim::with_engine(ts.engine_with(
            m,
            EngineConfig {
                record_events: true,
                exact_end_tails: Some(false),
                ..EngineConfig::default()
            },
        ))
    }

    #[must_use]
    pub fn with_engine(eng: Engine) -> Sim {
        Sim {
            eng,
            mem: Recorder::default(),
            tier: MockTier::default(),
            model: RefModel::default(),
            reqs: BTreeMap::new(),
            leases: Vec::new(),
            tier_attached: false,
            fseq: 1,
            inflight_saves: Vec::new(),
            inflight_loads: Vec::new(),
            probes: Vec::new(),
            events: Vec::new(),
            page_events: Vec::new(),
            retain_page_events: false,
            gen_seed: 7,
            deferred: Vec::new(),
            ops_seen: Vec::new(),
            side_seen: Vec::new(),
        }
    }

    pub fn attach_tier(&mut self) {
        self.tier_attached = true;
        self.eng.set_tier(true, true);
    }

    /// Keep the page events past the reference model's apply, for an
    /// oracle that reads every presence transition; without this, `sync`
    /// drops them once the model has applied them.
    pub fn retain_page_events(&mut self) {
        self.retain_page_events = true;
    }

    /// Take the page events accumulated since the last call.
    pub fn take_page_events_seen(&mut self) -> Vec<PageEvent> {
        std::mem::take(&mut self.page_events)
    }

    /// Replay the engine's queued ops and events into the device model.
    pub fn sync(&mut self) {
        let pe = self.eng.take_page_events();
        self.model.apply(&pe);
        if self.retain_page_events {
            self.page_events.extend(pe);
        }
        let mut ops = self.eng.take_ops();
        let peer_here = ops.iter().any(|o| matches!(o, Op::PeerCopy { .. }));
        if peer_here || !self.deferred.is_empty() {
            // Everything from the peer copies on waits for the source
            // memory; the zeros before them run now, as on the device.
            let cut = ops.iter().position(|o| o.phase() >= 2).unwrap_or(ops.len());
            let held = ops.split_off(cut);
            self.deferred.extend(held);
        }
        self.ops_seen.extend(ops.iter().copied());
        self.mem.apply(&ops);
        let evs = self.eng.take_events();
        for e in &evs {
            if let Event::LoadFailed { req, cached_tokens } = e
                && let Some(r) = self.reqs.get_mut(req)
            {
                r.stamped = *cached_tokens;
                r.retired = *cached_tokens;
                r.inflight.clear();
            }
        }
        self.events.extend(evs);
        let saves = self.eng.take_saves();
        self.inflight_saves.extend(saves);
    }

    fn page(&self) -> u32 {
        self.eng.plan().page_size
    }

    /// Admit with the tier lookup round a real adapter would run first.
    pub fn admit(
        &mut self,
        id: ReqId,
        tokens: &[u32],
        media: &[MediaHashSpan],
        through: u32,
    ) -> Result<Admitted, Refusal> {
        self.admit_peer(id, tokens, media, through, None)
    }

    /// [`Sim::admit`] with the peer presence a probe of the other replicas
    /// found. The tier is asked only for the pages no peer holds.
    pub fn admit_peer(
        &mut self,
        id: ReqId,
        tokens: &[u32],
        media: &[MediaHashSpan],
        through: u32,
        peer: Option<&PeerPresence>,
    ) -> Result<Admitted, Refusal> {
        // As the adapter: the pages a peer holds are withheld from the tier
        // presence, and read only if the admission retries without the peer.
        let mut full = None;
        let presence = if self.tier_attached {
            let mut q = self
                .eng
                .tier_query(&self.eng.keys_of(tokens, media), tokens.len());
            if let Some(peer) = peer {
                full = Some(q.clone());
                for ask in &mut q.asks {
                    ask.pages.retain(|p| !peer.present(ask.leaf, *p));
                }
                q.asks.retain(|a| !a.pages.is_empty());
            }
            Some(self.tier.lookup(&q))
        } else {
            None
        };
        let admit = Admit {
            id,
            tokens,
            media,
            through,
            presence: presence.as_ref(),
            peer,
        };
        let ctx = AdmitCtx {
            tier_all: full.map(|q| self.tier.lookup(&q)),
            ..AdmitCtx::default()
        };
        let a = self.eng.try_admit(&admit, ctx)?;
        if let Some(l) = &a.load {
            self.inflight_loads.push(l.clone());
        }
        self.sync();
        self.reqs.insert(
            id,
            SimReq {
                tokens: tokens.to_vec(),
                prompt_len: tokens.len(),
                media: media.to_vec(),
                stamped: a.cached_tokens,
                retired: a.cached_tokens,
                inflight: VecDeque::new(),
                spec: false,
            },
        );
        self.probes.push((tokens.to_vec(), media.to_vec()));
        Ok(a)
    }

    /// A disaggregated import of `tokens[..through]` admitted with `reuse`
    /// (`Engine::try_admit` with `AdmitCtx::import`), its transfer landed and
    /// committed ([`Self::land_import`]). The request then decodes from
    /// `through` like any other.
    pub fn import_landed(
        &mut self,
        id: ReqId,
        tokens: &[u32],
        through: u32,
        reuse: bool,
    ) -> Result<Admitted, Refusal> {
        let a = self.eng.try_admit(
            &Admit {
                id,
                tokens,
                media: &[],
                through,
                presence: None,
                peer: None,
            },
            AdmitCtx::import(reuse),
        )?;
        self.sync();
        self.land_import(id, tokens, through);
        Ok(a)
    }

    /// A reusing import of `tokens[..through]` whose admission asks the
    /// attached tier for the pages of its prefix the device lacks, as the
    /// adapter does (`Engine::import_tier_query`, the pages `peer` holds
    /// withheld). A load it plans is in flight until [`Self::finish_loads`]
    /// (or a short or failed variant); the caller pins `peer`'s sources.
    pub fn import_from_tier(
        &mut self,
        id: ReqId,
        tokens: &[u32],
        through: u32,
        peer: Option<&PeerPresence>,
    ) -> Result<Admitted, Refusal> {
        let imported = &tokens[..through as usize];
        let query = self
            .eng
            .import_tier_query(&self.eng.keys_of(imported, &[]), imported.len());
        // One probe over every page asked, the peer's pages withheld from
        // its answer, as the manager derives it.
        let all = self.tier.lookup(&query);
        let presence = match peer {
            Some(peer) => all.withheld(&query, peer),
            None => Some(all),
        };
        let a = self.eng.try_admit(
            &Admit {
                id,
                tokens,
                media: &[],
                through,
                presence: presence.as_ref(),
                peer,
            },
            AdmitCtx::import(true),
        )?;
        if let Some(l) = &a.load {
            self.inflight_loads.push(l.clone());
        }
        self.sync();
        Ok(a)
    }

    /// The transfer of seated import `id` lands, as the adapter posts it: the
    /// device model gets what the exporter's pages hold — each paged slot
    /// from the request's hit on, and every recurrent leaf's live row, the
    /// state after `through` tokens — and the landed pages commit. Panics if
    /// a slot the read covers holds no page: the read would leave it
    /// unwritten.
    pub fn land_import(&mut self, id: ReqId, tokens: &[u32], through: u32) {
        let page = self.page();
        let keys = self.eng.chain_keys(tokens, &[], through / page);
        let req = self.eng.request(id).expect("the import is seated");
        let hit = req.hit_pages;
        let mut writes: Vec<(LeafId, LittleId, Tag)> = Vec::new();
        for l in &self.eng.plan().leaves {
            let first = match l.class.kind() {
                LeafKind::Full => 0,
                LeafKind::Window { tokens: w } => super::window_start_page(w, through, page),
                _ => continue,
            };
            let from = if l.class.private_pages() {
                first
            } else {
                first.max(hit)
            };
            let slots = &req.slots[l.id.index()].pages;
            for p in from..through.div_ceil(page) {
                let dst = slots
                    .get(p as usize)
                    .copied()
                    .filter(|i| !i.is_null())
                    .unwrap_or_else(|| panic!("{:?} slot {p} has no landing page", l.id));
                let tag = if (p + 1) * page <= through {
                    Tag::Page(keys[p as usize])
                } else {
                    Tag::Partial
                };
                writes.push((l.id, dst, tag));
            }
        }
        let key = if through.is_multiple_of(page) && through > 0 {
            keys[(through / page - 1) as usize]
        } else {
            PageKey::UNCOMMITTED
        };
        for (g, group) in self.eng.rec_groups.iter().enumerate() {
            for (leaf, live) in group.iter().zip(&req.rec[g].live) {
                writes.push((
                    *leaf,
                    *live,
                    Tag::State {
                        tokens: through,
                        key,
                    },
                ));
            }
        }
        for (leaf, dst, tag) in writes {
            self.mem.write(leaf, dst, tag);
        }
        self.eng.commit(id, tokens, through);
        self.sync();
        self.reqs.insert(
            id,
            SimReq {
                tokens: tokens.to_vec(),
                prompt_len: tokens.len(),
                media: Vec::new(),
                stamped: through,
                retired: through,
                inflight: VecDeque::new(),
                spec: false,
            },
        );
    }

    fn execute(&mut self, id: ReqId, forward: u64, start: u32, end: u32) {
        let page = self.page();
        let Some(st) = self.reqs.get(&id) else { return };
        let keys = self.eng.chain_keys(&st.tokens, &st.media, end / page);
        let Some(req) = self.eng.request(id) else {
            return;
        };
        let mut writes: Vec<(LeafId, LittleId, Tag)> = Vec::new();
        for l in &self.eng.plan().leaves {
            if matches!(l.class.kind(), LeafKind::Full | LeafKind::Window { .. }) {
                let slots = &req.slots[l.id.index()];
                for p in start / page..=(end - 1) / page {
                    let Some(id) = slots
                        .pages
                        .get(p as usize)
                        .copied()
                        .filter(|i| !i.is_null())
                    else {
                        continue;
                    };
                    let tag = if (p + 1) * page <= end {
                        Tag::Page(keys[p as usize])
                    } else {
                        Tag::Partial
                    };
                    writes.push((l.id, id, tag));
                }
            }
        }
        for (g, group) in self.eng.rec_groups.iter().enumerate() {
            let rec = &req.rec[g];
            for (i, leaf) in group.iter().enumerate() {
                if let Some(id) = rec.live.get(i) {
                    let key = if end.is_multiple_of(page) && end > 0 {
                        keys[(end / page - 1) as usize]
                    } else {
                        PageKey::UNCOMMITTED
                    };
                    writes.push((*leaf, *id, Tag::State { tokens: end, key }));
                }
            }
        }
        // The graph writes the state at each in-forward rung's depth into its
        // pages. A leaf empty at a page boundary was zeroed instead, which
        // there is its state too.
        let flat: Vec<LeafId> = self.eng.rec_groups.iter().flatten().copied().collect();
        for (depth, pages) in self.eng.inside_rungs(req, forward) {
            let key = keys[(depth / page - 1) as usize];
            for (leaf, id) in flat.iter().zip(&pages) {
                if let Some(id) = id {
                    writes.push((*leaf, *id, Tag::State { tokens: depth, key }));
                }
            }
        }
        for (l, id, t) in writes {
            self.mem.write(l, id, t);
        }
    }

    /// [`Self::forward_to`] with a prefill forward shortened to the deepest
    /// due rung boundary inside it, so the stamp/retire tests publish rungs at
    /// chosen depths. The scheduler never cuts a chunk (rungs publish only
    /// where a forward ends): this is a test driver's choice of chunks.
    pub fn forward(&mut self, id: ReqId, want_end: u32) -> Result<u32, GrowError> {
        let end = self.rung_landing(id, want_end);
        self.forward_to(id, end)
    }

    /// The deepest due rung boundary inside a prefill chunk ending at
    /// `want_end`, else `want_end` (capped at the prompt end).
    fn rung_landing(&self, id: ReqId, want_end: u32) -> u32 {
        let Some(req) = self.eng.reqs.get(&id) else {
            return want_end;
        };
        if self.eng.rec_groups.is_empty() || !self.eng.plan.prefix_caching {
            return want_end;
        }
        let page = self.eng.plan.page_size;
        let start = req.rec.first().map_or(0, |r| r.depth_tokens);
        if start >= req.prompt_len {
            return want_end;
        }
        let want_end = want_end.min(req.prompt_len);
        let lo = start / page + 1;
        let hi = want_end / page;
        (lo..=hi)
            .rev()
            .find(|b| self.eng.rung_due(req, *b))
            .map_or(want_end, |b| b * page)
    }

    /// Stamp and execute one forward taking the request to `want_end` tokens
    /// (a prefill forward stops at the prompt end). Returns the end.
    pub fn forward_to(&mut self, id: ReqId, want_end: u32) -> Result<u32, GrowError> {
        let (start, prompt_len, spec) = {
            let st = self.reqs.get_mut(&id).expect("known request");
            let need = want_end as usize;
            while st.tokens.len() < need {
                self.gen_seed += 1;
                st.tokens.extend(gen_tokens(self.gen_seed, 1));
            }
            (
                st.stamped,
                u32::try_from(st.prompt_len).expect("prompt fits"),
                st.spec,
            )
        };
        let prefill = start < prompt_len;
        let end = if prefill {
            want_end.min(prompt_len)
        } else {
            want_end
        };
        self.eng.grow(id, end, start)?;
        let fid = self.fseq;
        self.fseq += 1;
        self.eng.stamp(&Stamp {
            id,
            forward: fid,
            start_tokens: start,
            end_tokens: end,
            phase: if prefill {
                Phase::Prefill
            } else {
                Phase::Decode
            },
            speculative: spec,
        });
        self.sync();
        self.execute(id, fid, start, end);
        let st = self.reqs.get_mut(&id).expect("known request");
        st.inflight.push_back(Fwd { id: fid, end });
        st.stamped = end;
        Ok(end)
    }

    /// The id the next forward this driver stamps will carry.
    #[must_use]
    pub fn next_forward(&self) -> u64 {
        self.fseq
    }

    /// The oldest in-flight forward retires.
    pub fn retire(&mut self, id: ReqId) -> bool {
        let Some(st) = self.reqs.get_mut(&id) else {
            return false;
        };
        let Some(f) = st.inflight.pop_front() else {
            return false;
        };
        st.retired = f.end;
        let toks = st.tokens.clone();
        if let Some(mut req) = self.eng.reqs.remove(&id) {
            self.eng.stage_mirrors(&mut req, f.end);
            self.eng.reqs.insert(id, req);
        }
        self.eng.retire(id, f.id, &toks, f.end);
        self.sync();
        true
    }

    pub fn retire_all(&mut self, id: ReqId) {
        while self.retire(id) {}
    }

    /// Forwards in flight for a request.
    #[must_use]
    pub fn in_flight(&self, id: ReqId) -> usize {
        self.reqs.get(&id).map_or(0, |s| s.inflight.len())
    }

    /// Drive a request through its whole prompt, then retire everything.
    pub fn prefill(&mut self, id: ReqId, chunk: u32) -> Result<(), GrowError> {
        loop {
            let st = &self.reqs[&id];
            if st.stamped as usize >= st.prompt_len {
                break;
            }
            let want = (st.stamped + chunk).min(u32::try_from(st.prompt_len).expect("prompt fits"));
            self.forward(id, want)?;
            self.retire_all(id);
        }
        Ok(())
    }

    /// One decode step of `n` tokens, retired at once.
    pub fn decode(&mut self, id: ReqId, n: u32) -> Result<(), GrowError> {
        let want = self.reqs[&id].stamped + n;
        self.forward(id, want)?;
        self.retire_all(id);
        Ok(())
    }

    /// Release; the lease is kept until `drop_lease` or `drop_all_leases`.
    pub fn release(&mut self, id: ReqId, why: Release) -> Option<LeaseId> {
        let l = self.eng.release(id, why)?;
        self.reqs.remove(&id);
        self.leases.push(l);
        self.sync();
        Some(l)
    }

    /// Recompute-only preemption; returns the lease and the tokens to resubmit.
    pub fn preempt(&mut self, id: ReqId) -> Option<(LeaseId, Vec<u32>)> {
        let st = self.reqs.remove(&id)?;
        let l = self.eng.preempt(id, &st.tokens, st.retired)?;
        self.leases.push(l);
        self.sync();
        Some((l, st.tokens))
    }

    pub fn drop_lease(&mut self, i: usize) {
        if i < self.leases.len() {
            let l = self.leases.remove(i);
            self.eng.drop_lease(l);
            self.sync();
        }
    }

    pub fn drop_all_leases(&mut self) {
        while !self.leases.is_empty() {
            self.drop_lease(0);
        }
    }

    /// Complete every posted save: `ok = false` fails them.
    pub fn finish_saves(&mut self, ok: bool) {
        self.finish_saves_in_order(ok, false);
    }

    /// [`Sim::finish_saves`] for the posted saves `pick` selects only.
    pub fn finish_saves_if(&mut self, ok: bool, pick: impl Fn(&SaveItem) -> bool) {
        let (done, rest) = std::mem::take(&mut self.inflight_saves)
            .into_iter()
            .partition(|s| pick(s));
        self.inflight_saves = done;
        self.finish_saves(ok);
        self.inflight_saves.extend(rest);
    }

    /// [`Sim::finish_saves`], the last posted first with `reversed`.
    pub fn finish_saves_in_order(&mut self, ok: bool, reversed: bool) {
        let mut saves = std::mem::take(&mut self.inflight_saves);
        if reversed {
            saves.reverse();
        }
        for s in saves {
            if ok {
                let t = self.mem.tag(s.leaf, s.src);
                self.tier.store.insert((s.leaf, s.key), t);
            }
            self.eng.save_done(s.id, ok);
        }
        self.sync();
    }

    /// Complete every posted load: the data lands first, then the pool hears.
    pub fn finish_loads(&mut self, ok: bool) {
        for plan in std::mem::take(&mut self.inflight_loads) {
            if ok {
                for it in &plan.items {
                    let t = self
                        .tier
                        .store
                        .get(&(it.leaf, it.key))
                        .copied()
                        .unwrap_or_default();
                    self.mem.write(it.leaf, it.dst, t);
                }
            }
            self.eng.load_done(plan.id, ok);
            self.sync();
        }
    }

    /// [`Sim::finish_loads`] with every item landed, reporting the items
    /// `remote` picks as filled by a remote dKV instance.
    pub fn finish_loads_remote(&mut self, remote: impl Fn(&super::tier::LoadItem) -> bool) {
        for plan in std::mem::take(&mut self.inflight_loads) {
            let mut filled: Vec<(LeafId, Vec<LittleId>)> = Vec::new();
            for it in &plan.items {
                let t = self
                    .tier
                    .store
                    .get(&(it.leaf, it.key))
                    .copied()
                    .unwrap_or_default();
                self.mem.write(it.leaf, it.dst, t);
                if remote(it) {
                    match filled.iter_mut().find(|(leaf, _)| *leaf == it.leaf) {
                        Some((_, ids)) => ids.push(it.dst),
                        None => filled.push((it.leaf, vec![it.dst])),
                    }
                }
            }
            self.eng.load_finished(
                plan.id,
                super::tier::LoadOutcome {
                    ok: true,
                    landed: Vec::new(),
                    remote: filled,
                },
            );
            self.sync();
        }
    }

    /// Complete every posted load short: per leaf, the leading `landed` items
    /// land (a leaf left out lands none), then the pool hears a failed load.
    pub fn finish_loads_short(&mut self, landed: &[(LeafId, u32)]) {
        self.finish_loads_short_remote(landed, |_| false);
    }

    /// [`Sim::finish_loads_short`], reporting the items `remote` picks as
    /// filled by a remote dKV instance.
    pub fn finish_loads_short_remote(
        &mut self,
        landed: &[(LeafId, u32)],
        remote: impl Fn(&super::tier::LoadItem) -> bool,
    ) {
        for plan in std::mem::take(&mut self.inflight_loads) {
            let mut filled: Vec<(LeafId, Vec<LittleId>)> = Vec::new();
            for it in plan.items.iter().filter(|it| remote(it)) {
                match filled.iter_mut().find(|(leaf, _)| *leaf == it.leaf) {
                    Some((_, ids)) => ids.push(it.dst),
                    None => filled.push((it.leaf, vec![it.dst])),
                }
            }
            for &(leaf, n) in landed {
                for it in plan
                    .items
                    .iter()
                    .filter(|it| it.leaf == leaf)
                    .take(n as usize)
                {
                    let t = self
                        .tier
                        .store
                        .get(&(it.leaf, it.key))
                        .copied()
                        .unwrap_or_default();
                    self.mem.write(it.leaf, it.dst, t);
                }
            }
            self.eng.load_finished(
                plan.id,
                super::tier::LoadOutcome {
                    ok: false,
                    landed: landed.to_vec(),
                    remote: filled,
                },
            );
            self.sync();
        }
    }

    /// Tokens of `tokens` that may be resubmitted after a preempt: the prefix a
    /// retired forward covered (never empty, so the prompt stays valid).
    #[must_use]
    pub fn eng_prompt_cap(&self, tokens: &[u32]) -> usize {
        tokens
            .len()
            .clamp(1, self.eng.plan().max_seq_len as usize - 8)
    }

    /// Saves posted and not yet completed, in posting order.
    #[must_use]
    pub fn saves_in_flight(&self) -> &[SaveItem] {
        &self.inflight_saves
    }

    /// Loads posted and not yet completed, in posting order, each with the
    /// request it belongs to.
    #[must_use]
    pub fn loads_in_flight(&self) -> &[LoadPlan] {
        &self.inflight_loads
    }

    pub fn reset(&mut self) -> usize {
        let n = self.eng.reset_prefix_cache();
        self.sync();
        n
    }

    /// The invariant checker plus the oracles.
    pub fn check(&mut self) -> Result<(), Violation> {
        self.sync();
        check_invariants(&self.eng)?;
        let page = self.page();
        // Every published page carries the content its key promises.
        for (idx, node) in self.eng.chain().iter() {
            for (leaf, id) in node.local() {
                let tag = self.mem.tag(*leaf, *id);
                // An exact-end tail holds a partial page and the state at its
                // exact depth (`tail.rs`).
                let tail = u32::from(node.tail);
                let want = match self.eng.plan().leaf(*leaf).class.kind() {
                    LeafKind::Recurrent if tail > 0 => Tag::State {
                        tokens: (node.depth - 1) * page + tail,
                        key: PageKey::UNCOMMITTED,
                    },
                    LeafKind::Recurrent => Tag::State {
                        tokens: node.depth * page,
                        key: node.key,
                    },
                    _ if tail > 0 => Tag::Partial,
                    _ => Tag::Page(node.key),
                };
                if tag != want {
                    return Err(Violation(format!(
                        "node {idx:?} (depth {}): page {leaf:?}/{id:?} holds {tag:?}, key promises {want:?}",
                        node.depth
                    )));
                }
            }
        }
        // Hit depths agree with the slow reference model.
        for (tokens, media) in &self.probes {
            let cap = u32::try_from((tokens.len() - 1) / page as usize).unwrap_or(0);
            let keys = self.eng.chain_keys(tokens, media, cap);
            let len = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
            let want = if self.eng.plan().prefix_caching {
                self.model.hit(&self.eng, &keys, cap, len, &|_, _| false)
            } else {
                0
            };
            let got = self.eng.hit_pages(tokens, media);
            if want != got {
                return Err(Violation(format!(
                    "hit depth {got} but the reference model says {want}"
                )));
            }
        }
        // Bytes held never exceed the arena.
        let u = self.eng.usage();
        if u.pristine + u.typed != u64::from(self.eng.plan().huge_pages) {
            return Err(Violation("pristine + typed huge pages != M".into()));
        }
        Ok(())
    }
}

// ---- spec zoo -------------------------------------------------------------------

/// Small specs shaped like the leaf mixes real models have: plain paged,
/// sliding window + global (Gemma), hybrid recurrent (Qwen), hybrid with spec
/// scratch leaves and a draft leaf, and an MLA-like single
/// leaf. Pages are a few MiB so pools of tens of huge pages stay tiny.
#[must_use]
pub fn spec_zoo() -> Vec<(&'static str, TestSpec)> {
    vec![
        ("llama", TestSpec::new().full("kv", 2).max_seq_len(128)),
        (
            "two-full",
            TestSpec::new()
                .full("kv", 1)
                .full("pad", 2)
                .max_seq_len(128),
        ),
        (
            "gemma",
            TestSpec::new()
                .window("sliding", 32, 4)
                .full("global", 1)
                .max_seq_len(160),
        ),
        (
            "qwen",
            TestSpec::new()
                .full("kv", 1)
                .recurrent_pair("conv", 1, "state", 2)
                .max_seq_len(128),
        ),
        (
            "qwen-mtp",
            TestSpec::new()
                .full("kv", 1)
                .recurrent_pair("conv", 1, "state", 2)
                .scratch("ring", 2)
                .full("draft", 1)
                .draft()
                .max_batch(4)
                .max_seq_len(128),
        ),
        (
            "mimo",
            TestSpec::new()
                .window("w", 32, 3)
                .full("full", 1)
                .window("dflash", 48, 2)
                .draft()
                .max_seq_len(128),
        ),
        (
            "mimo-replayed",
            TestSpec::new()
                .window("w", 32, 3)
                .full("full", 1)
                .window("dflash", 48, 2)
                .replayed_window()
                .draft()
                .max_seq_len(128),
        ),
        (
            "qwen-dflash",
            TestSpec::new()
                .full("kv", 1)
                .recurrent_pair("conv", 1, "state", 2)
                .window("dflash", 48, 2)
                .replayed_window()
                .draft()
                .max_seq_len(128),
        ),
    ]
}

/// The smallest pool (in huge pages) that passes the boot checks.
#[must_use]
pub fn min_huge_pages(ts: &TestSpec) -> u64 {
    (1..400)
        .find(|m| plan(&ts.spec(), ts.pool_bytes(*m)).is_ok())
        .expect("some pool size passes the boot checks")
}

impl Sim {
    /// A human-readable dump of the pool layout and the seated requests, for
    /// debugging a failing workload.
    #[must_use]
    pub fn dump(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let e = &self.eng;
        for (h, info) in e.pool().huge.iter().enumerate() {
            match info.leaf {
                None => {
                    let _ = writeln!(out, "huge {h}: pristine");
                }
                Some(l) => {
                    let ratio = e.pool().ratio(l);
                    let mut cells = String::new();
                    for j in 0..ratio {
                        let id = e.pool().id_at(l, u32::try_from(h).expect("h"), j);
                        let m = e.pool().meta(l, id);
                        cells.push(match m.state {
                            super::slab::PageState::Pristine => '.',
                            super::slab::PageState::Active => 'H',
                            super::slab::PageState::Evictable => 'c',
                        });
                    }
                    let _ = writeln!(out, "huge {h}: {} [{cells}]", e.plan().leaf(l).name);
                }
            }
        }
        for r in e.requests() {
            let pages: Vec<String> = r
                .slots
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    format!(
                        "{}:{:?}",
                        e.plan().leaves[i].name,
                        s.held().map(|(_, id)| id.0).collect::<Vec<_>>()
                    )
                })
                .collect();
            let _ = writeln!(out, "req {:?} {:?}; rec {:?}", r.id, pages, r.rec);
        }
        out
    }
}

/// Allocate `d` on a clone of `e`, one page at a time in the leaf order
/// `order` (leaf `l` appears `d[l]` times), under the grant the clone's
/// `room_for` returns for `d`. `false` if there is no grant or an allocation
/// hits `Oom`: the oracle for "`can_satisfy` yes implies it succeeds".
#[must_use]
pub fn alloc_in_order(e: &Engine, d: &super::Demand, order: &[u16]) -> bool {
    let mut c = e.clone();
    let Ok(mut grant) = c.room_for(d, &[]) else {
        return false;
    };
    order
        .iter()
        .all(|l| c.alloc_granted(LeafId(*l), &mut grant).is_ok())
}

/// The spec-order and reverse-order allocation sequences of `d`.
#[must_use]
pub fn orders(d: &super::Demand) -> (Vec<u16>, Vec<u16>) {
    let spec: Vec<u16> = (0..u16::try_from(d.pages.len()).expect("leaves"))
        .flat_map(|l| std::iter::repeat_n(l, d.pages[l as usize] as usize))
        .collect();
    let mut rev = spec.clone();
    rev.reverse();
    (spec, rev)
}

/// A deterministic shuffle (xorshift) for interleaved allocation orders.
#[must_use]
pub fn shuffled(mut v: Vec<u16>, mut seed: u64) -> Vec<u16> {
    seed |= 1;
    for i in (1..v.len()).rev() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        v.swap(i, usize::try_from(seed % (i as u64 + 1)).expect("index"));
    }
    v
}

/// Per huge page `(typed leaf, held, cached, free)`, for brute-force oracles.
#[must_use]
pub fn huge_snapshot(e: &Engine) -> Vec<(Option<LeafId>, u32, u32, u32)> {
    e.pool
        .huge
        .iter()
        .map(|h| (h.leaf, h.active, h.evictable, h.pristine))
        .collect()
}

/// Every page request `id` holds, as `(leaf, slot, page)`; empty when it is
/// not seated. A step that runs the request reads these.
#[must_use]
pub fn active_pages(e: &Engine, id: ReqId) -> Vec<(LeafId, u32, LittleId)> {
    let Some(req) = e.request(id) else {
        return Vec::new();
    };
    req.slots
        .iter()
        .enumerate()
        .flat_map(|(leaf, slots)| {
            let leaf = LeafId(u16::try_from(leaf).expect("leaf index"));
            slots.held().map(move |(slot, page)| (leaf, slot, page))
        })
        .collect()
}

/// The seated requests that hold `page` of `leaf`: more than one when they
/// share it as a prefix page.
#[must_use]
pub fn holders(e: &Engine, leaf: LeafId, page: LittleId) -> Vec<ReqId> {
    e.requests()
        .filter(|r| r.slots[leaf.index()].held().any(|(_, p)| p == page))
        .map(|r| r.id)
        .collect()
}

/// Whether a request or a lease holds `page` of `leaf`. A page neither holds
/// is free, or cached and evictable, so an allocation may hand it out.
#[must_use]
pub fn is_active(e: &Engine, leaf: LeafId, page: LittleId) -> bool {
    e.pool().meta(leaf, page).state == PageState::Active
}

// ---- DP replicas ------------------------------------------------------------------

/// Several [`Sim`] replicas and the adapter between them: the probe, the source
/// choice, the source pins, and the device that runs the copies and their
/// fences. The fence of a step completes at once unless [`PeerSim::hold`].
pub struct PeerSim {
    pub sims: Vec<Sim>,
    /// Cross-replica copies on (the flag).
    pub enabled: bool,
    /// Keep fences pending until [`PeerSim::complete_fences`].
    pub hold: bool,
    /// Admissions' peer copies run on the side stream
    /// ([`PeerSim::with_side_stream`]).
    pub side: bool,
    fences: Vec<SimFence>,
}

struct SimFence {
    replica: usize,
    dsts: Vec<(LeafId, LittleId)>,
    srcs: Vec<(PeerPage, LeafId)>,
}

impl PeerSim {
    #[must_use]
    pub fn new(ts: &TestSpec, m: u64, replicas: usize) -> PeerSim {
        PeerSim {
            sims: (0..replicas).map(|_| Sim::new(ts, m)).collect(),
            enabled: true,
            hold: false,
            side: false,
            fences: Vec::new(),
        }
    }

    /// Run admissions' peer copies on the side stream: [`PeerSim::apply_step`]
    /// hands them out after the step's ops, as the adapter does.
    #[must_use]
    pub fn with_side_stream(mut self) -> Self {
        self.side = true;
        for s in &mut self.sims {
            s.eng.set_peer_copy_side(true);
        }
        self
    }

    /// The adapter's admission: probe the peers for the pages `replica`
    /// lacks, admit with them, pin the sources.
    pub fn admit(
        &mut self,
        replica: usize,
        id: ReqId,
        tokens: &[u32],
        media: &[MediaHashSpan],
        through: u32,
    ) -> Result<Admitted, Refusal> {
        let peer = (self.enabled && self.sims.len() > 1).then(|| {
            let e = &self.sims[replica].eng;
            let page = e.plan().page_size as usize;
            let cap = u32::try_from(tokens.len().saturating_sub(1) / page).unwrap_or(u32::MAX);
            let keys = e.chain_keys(tokens, media, cap);
            let engines: Vec<&Engine> = self.sims.iter().map(|s| &s.eng).collect();
            probe_peers(&engines, replica, &keys)
        });
        let peer = peer.filter(|p| !p.is_empty());
        let a = self.sims[replica].admit_peer(id, tokens, media, through, peer.as_ref())?;
        for c in &a.peer_copies {
            self.sims[c.src.replica as usize]
                .eng
                .pin_peer_read(c.leaf, c.src.id);
        }
        Ok(a)
    }

    /// The adapter's import admission with `reuse`: probe the peers for the
    /// pages the import's hit may cover, admit with them, pin the sources.
    pub fn admit_import(
        &mut self,
        replica: usize,
        id: ReqId,
        tokens: &[u32],
        through: u32,
        reuse: bool,
    ) -> Result<Admitted, Refusal> {
        let e = &self.sims[replica].eng;
        let peer = (self.enabled && self.sims.len() > 1)
            .then(|| {
                let len = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
                let cap = e.import_hit_cap(len, through, reuse);
                let keys = e.chain_keys(tokens, &[], cap);
                let engines: Vec<&Engine> = self.sims.iter().map(|s| &s.eng).collect();
                probe_peers(&engines, replica, &keys)
            })
            .filter(|p| !p.is_empty());
        let adm = Admit {
            id,
            tokens,
            media: &[],
            through,
            presence: None,
            peer: peer.as_ref(),
        };
        let a = self.sims[replica]
            .eng
            .try_admit(&adm, AdmitCtx::import(reuse))?;
        self.sims[replica].sync();
        for c in &a.peer_copies {
            self.sims[c.src.replica as usize]
                .eng
                .pin_peer_read(c.leaf, c.src.id);
        }
        Ok(a)
    }

    /// The step's ops reach the device: peer copies read the source replicas'
    /// memory, enqueue, and a fence covers them.
    ///
    /// With [`PeerSim::side`], the side-stream copies queued since go out
    /// after the ops and a fence covers them; their requests land when it
    /// completes. The copies' bytes are in place at once, which is all a
    /// reader can see: none reads them before the fence.
    pub fn apply_step(&mut self, replica: usize) {
        self.apply_step_ops(replica);
        if self.side {
            self.issue_side(replica);
        }
        if !self.hold {
            self.complete_fences();
        }
    }

    /// The adapter's side-stream issue for `replica`.
    pub fn issue_side(&mut self, replica: usize) {
        let claimed = self.sims[replica].eng.take_side_copies();
        if claimed.is_empty() {
            return;
        }
        let ops: Vec<Op> = claimed
            .iter()
            .map(|&(leaf, dst, src)| Op::PeerCopy {
                leaf,
                src_replica: src.replica,
                src: src.id,
                dst,
            })
            .collect();
        let tags: HashMap<(u32, LeafId, LittleId), Tag> = claimed
            .iter()
            .map(|&(l, _, s)| {
                (
                    (s.replica, l, s.id),
                    self.sims[s.replica as usize].mem.tag(l, s.id),
                )
            })
            .collect();
        self.sims[replica]
            .mem
            .apply_with(&ops, &|r, l, id| tags[&(r, l, id)]);
        self.sims[replica].side_seen.extend(ops.iter().copied());
        self.fences.push(SimFence {
            replica,
            dsts: claimed.iter().map(|(l, d, _)| (*l, *d)).collect(),
            srcs: claimed.iter().map(|(l, _, s)| (*s, *l)).collect(),
        });
    }

    fn apply_step_ops(&mut self, replica: usize) {
        self.sims[replica].sync();
        let ops = std::mem::take(&mut self.sims[replica].deferred);
        if ops.is_empty() {
            return;
        }
        self.sims[replica].ops_seen.extend(ops.iter().copied());
        let mut dsts = Vec::new();
        let mut srcs = Vec::new();
        for o in &ops {
            if let Op::PeerCopy {
                leaf,
                src_replica,
                src,
                dst,
            } = *o
            {
                dsts.push((leaf, dst));
                srcs.push((
                    PeerPage {
                        replica: src_replica,
                        id: src,
                    },
                    leaf,
                ));
            }
        }
        let tags: HashMap<(u32, LeafId, LittleId), Tag> = srcs
            .iter()
            .map(|(s, l)| {
                (
                    (s.replica, *l, s.id),
                    self.sims[s.replica as usize].mem.tag(*l, s.id),
                )
            })
            .collect();
        self.sims[replica]
            .mem
            .apply_with(&ops, &|r, l, id| tags[&(r, l, id)]);
        if !dsts.is_empty() {
            let claimed = self.sims[replica].eng.claim_peer_copies(&dsts);
            assert_eq!(claimed.len(), dsts.len(), "each copy is enqueued once");
            self.fences.push(SimFence {
                replica,
                dsts,
                srcs,
            });
        }
    }

    /// Every fence recorded so far completes: the pins end, and side-stream
    /// loads land (their restores and events reach the device model).
    pub fn complete_fences(&mut self) {
        for f in std::mem::take(&mut self.fences) {
            self.sims[f.replica].eng.peer_copies_done(&f.dsts);
            if self.side {
                self.sims[f.replica].sync();
            }
            for (src, leaf) in f.srcs {
                self.sims[src.replica as usize]
                    .eng
                    .release_peer_read(leaf, src.id);
            }
        }
    }

    /// Structural invariants plus the content oracle on every replica.
    pub fn check(&mut self) -> Result<(), Violation> {
        for s in &mut self.sims {
            s.check()?;
        }
        Ok(())
    }
}

// The assertion it checks is a debug_assert!.
#[cfg(all(test, debug_assertions))]
mod tests {
    use super::TestSpec;

    /// A stride with no fitting row is a spec the caller has to fix, and the
    /// assertion names it. 3,000 bytes has no power-of-two row at or above the
    /// 16-byte alignment, so every halving leaves a remainder: without the
    /// assertion the planner would reject the page for alignment instead.
    #[test]
    #[should_panic(expected = "a 3000-byte page leaves a row of 16 bytes that does not divide it")]
    fn a_stride_with_no_fitting_row_fails_the_assertion() {
        let _ = TestSpec::new().full_bytes("odd", 3000);
    }
}
