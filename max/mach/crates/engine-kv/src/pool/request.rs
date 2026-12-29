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
//! Per-request slots and the request lifecycle: `admit`,
//! `grow`, `commit`, `release`, `preempt`.
//!
//! ```text
//!        admit(local hit)                 grow / commit
//!  New ───────────────────▶ Active ◀───────────────┐
//!   │ admit(tier hit)         │  └──────────────────┘
//!   ▼                         │ preempt / release
//!  Loading ─ landed ─────────▶│        ▼
//!   │  └─ failed ─▶ Active    │   (removed; pages move to a lease)
//!   ▼ release (lease held; the in-flight load keeps its pins)
//! ```
//!
//! Only seated requests (`New`, `Active`, `Loading`) are in the table; a
//! released request is gone and its pages live on in a [`LeaseId`].

use std::ops::Range;

use page_hash::{MediaHashSpan, PageKey};
use smallvec::SmallVec;
use thiserror::Error;

use super::{
    Engine, LeaseId, Oom,
    accounting::{self, Demand, Grant},
    chain_keys,
    evict::{Bucket, WindowFill},
    hit::{self, RuleKind},
    images::ImageIdx,
    ops::{CopyDir, Op},
    peer::{PeerCopyPlan, PeerLoad, PeerLoadId, PeerPage, PeerPresence},
    prefix_index::NodeIdx,
    recurrent::RecState,
    sparse::SparseState,
    spec::{LeafId, LeafKind, LittleId, ReqId, ScratchInit, window_pages},
    tail::TailHit,
    tier::{self, LoadId, LoadItem, LoadPlan, LoadState, TierBits, TierPresence},
    window_start_page,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReqState {
    Active,
    Loading,
}

/// The shared huge pages a grow may open to keep cached pages.
enum Slack<'a> {
    /// Whatever the grow's own plan leaves over.
    Any,
    /// Only what the seated requests' outstanding demand leaves over, and
    /// none when that demand is not given.
    Unpromised(Option<&'a mut Demand>),
}

/// How far a request reaches before a grow would change anything; see
/// [`Engine::grow_reach`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrowReach {
    /// A grow through at most this many tokens finds no hole.
    pub through: u32,
    /// A grow with queries from below this reclaims no window page.
    pub min_q_end: u32,
}

impl GrowReach {
    /// Whether `grow(_, through, min_q)` would change nothing.
    #[must_use]
    pub fn covers(self, through: u32, min_q: u32) -> bool {
        through <= self.through && min_q < self.min_q_end
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Release {
    Finish,
    Cancel,
    Error,
}

/// One paged (or scratch) leaf's logical slots for a request. Window leaves
/// are absolute with a null head: reclaimed slots hold `LittleId(0)`.
#[derive(Debug, Clone, Default)]
pub struct LeafSlots {
    pub pages: Vec<LittleId>,
    /// Handled by `commit` (published, or a duplicate left private).
    pub published: Vec<bool>,
    /// Lowest index that may still be a hole to fill on `grow`.
    pub lo: u32,
    /// Window leaves: slots below this have been reclaimed.
    pub reclaimed: u32,
}

impl LeafSlots {
    fn ensure(&mut self, n: usize) {
        if self.pages.len() < n {
            self.pages.resize(n, LittleId::NULL);
            self.published.resize(n, false);
        }
    }

    pub(super) fn set(&mut self, p: u32, id: LittleId, published: bool) {
        self.ensure(p as usize + 1);
        self.pages[p as usize] = id;
        self.published[p as usize] = published;
    }

    /// Pages held, in index order, with their slot index.
    pub fn held(&self) -> impl Iterator<Item = (u32, LittleId)> + '_ {
        self.pages
            .iter()
            .enumerate()
            .filter(|(_, id)| !id.is_null())
            .map(|(p, id)| (u32::try_from(p).expect("page index"), *id))
    }
}

#[derive(Debug, Clone)]
pub struct RequestKv {
    pub id: ReqId,
    pub state: ReqState,
    pub prompt_len: u32,
    pub media: Vec<MediaHashSpan>,
    /// Chain keys of the full pages known so far.
    pub keys: Vec<PageKey>,
    /// Per leaf, in spec order. Recurrent leaves keep theirs in `rec`.
    pub slots: Vec<LeafSlots>,
    /// Tokens whose forward has retired.
    pub computed: u32,
    /// Pages already handled by `commit`.
    pub commit_lo: u32,
    private_pages: Vec<(LeafId, u32)>,
    /// Latest stamped forward; its already-built LUT may read private pages.
    pub(super) last_stamped_forward: Option<u64>,
    pub(super) retired_through: Option<u64>,
    /// Superseded private references, retained through their last queued reader.
    pub(super) deferred_pages: Vec<(u64, LeafId, LittleId)>,
    full_repair_epoch: u64,
    /// The pool's [`super::slab::Pool::evictable_epoch`] when the last retire
    /// dedup found every slot in `private_pages` floor-blocked
    /// ([`Engine::dedup_completed`]); cleared when the list changes.
    dedup_parked: Option<u64>,
    /// Rung pairing proved through this depth at this `Full`-loss epoch.
    pub(super) paired: (u32, u64),
    /// The joint hit the request started from, in pages.
    pub hit_pages: u32,
    /// Branch-point depth in pages to checkpoint, or 0.
    pub branch_pages: u32,
    /// Per recurrent group.
    pub rec: Vec<RecState>,
    /// The images the request holds, with their pages, so its references
    /// can be listed without the index.
    pub images: Vec<(ImageIdx, LeafId, SmallVec<[LittleId; 4]>)>,
    pub load: Option<LoadId>,
    /// Token ranges, sorted and disjoint, whose window-leaf KV a forward left
    /// unwritten ([`Engine::skip_window_writes`]); an export never hands a
    /// window page touching one to a reader.
    unwritten_windows: Vec<Range<u32>>,
    /// The side-stream peer load the request waits for
    /// ([`Engine::peer_copies_done`]).
    pub peer_load: Option<PeerLoadId>,
    /// With exact-end tails, the tokens of the partial page at `computed`
    /// (`tokens[computed / page * page..computed]`), as of the last commit.
    pub tail_tokens: Vec<u32>,
    /// The token index `tail_tokens` starts at (a page multiple).
    pub tail_lo: usize,
    /// The tokens the last step consumed past the committed depth
    /// ([`Engine::consumed_past_commit`]), applied at release, after the
    /// caller's final commit.
    pub past_commit: Option<SmallVec<[u32; 8]>>,
    /// The state sits past tokens no tail can take: no tail at release.
    pub state_past_tokens: bool,
    /// The sparse-offload host table, on a plan whose leaf declares
    /// `sparse_offload`; `None` otherwise.
    pub sparse: Option<SparseState>,
}

/// An admission that fits: the joint hit it claims and what it allocates.
struct AdmitPlan {
    l_pages: u32,
    p_pages: u32,
    t_pages: u32,
    /// The first chunk's end in tokens, as the plan clamped it.
    through: u32,
    tp: u32,
    entries: Vec<Vec<(u32, HitSrc)>>,
    /// What the plan fits, with `own_hit` claimed: the admission allocates
    /// under [`Engine::room_for`] of it.
    demand: Demand,
    own_hit: Vec<(LeafId, LittleId)>,
    tail: Option<TailHit>,
    /// The request recomputes its request-private windows from a window below
    /// the hit.
    replays: bool,
}

/// Where an admission gets one page of its hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HitSrc {
    /// Resident here: claimed.
    Local(LittleId),
    /// Resident on a peer replica: allocated here and copied.
    Peer(PeerPage),
    /// In the tier: allocated here and loaded.
    Tier,
}

/// The hit, the claims and the fresh demand of one admission, before any
/// feasibility check.
struct AdmitDemand {
    l_pages: u32,
    p_pages: u32,
    t_pages: u32,
    through: u32,
    tp: u32,
    entries: Vec<Vec<(u32, HitSrc)>>,
    demand: Demand,
    own_hit: Vec<(LeafId, LittleId)>,
    tail: Option<TailHit>,
    /// The request recomputes its request-private windows from a window below
    /// the hit.
    replays: bool,
}

/// [`Engine::import_placement`]: what an import would reuse and leave.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImportFit {
    /// Pages of the joint hit: held here or copied from a peer.
    pub hit: u32,
    /// Of `hit`, the pages held here.
    pub local: u32,
    /// Shared huge pages left once the import's landing pages are allocated.
    pub free_huge_pages: u64,
}

/// What [`Engine::dedup_slot`] did with one private slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dedup {
    /// The slot now holds the canonical page.
    Claimed,
    /// Kept private because the canonical page sits in an evictable huge page
    /// below the pack floor: only a change to an evictable huge page, or a
    /// pool above the floor, lets it through.
    FloorBlocked,
    /// Kept private for another reason; the next retire tries again.
    Kept,
}

/// What `admit` is asked to do. `tokens` is the whole prompt.
#[derive(Debug, Clone, Copy)]
pub struct Admit<'a> {
    pub id: ReqId,
    pub tokens: &'a [u32],
    pub media: &'a [MediaHashSpan],
    /// End of the first compute chunk, in tokens (clamped to the prompt).
    pub through: u32,
    /// The answer of this tick's tier lookup round, if any.
    pub presence: Option<&'a TierPresence>,
    /// Pages DP peer replicas hold that this one lacks, each with the source
    /// the adapter chose, if any. Served before the tier: the page is copied
    /// GPU to GPU and the request starts at once.
    pub peer: Option<&'a PeerPresence>,
}

/// What [`Engine::try_admit`] and [`Engine::admit_fits`] are asked beyond the
/// [`Admit`].
#[derive(Default)]
pub struct AdmitCtx<'a> {
    /// `Some(reuse)`: an import whose transfer writes the first
    /// `through` tokens. `None`: a computed prompt.
    pub import: Option<bool>,
    /// The decode reserves of the rows already running, to leave room for.
    pub reserves: Option<&'a Demand>,
    /// The prompt's chained page keys, sparing a hash when they cover the hit.
    pub keys: Option<&'a [PageKey]>,
    /// This engine's entries of `keys` up to the deepest hit the admission may
    /// claim ([`PrefixIndex::path`](super::prefix_index::PrefixIndex::path)),
    /// for a caller that resolved them once for every read of the admission.
    pub path: Option<&'a [Option<NodeIdx>]>,
    /// The hit, in pages, the caller sized `through` from: an admission that
    /// settles on a shallower hit starts its first chunk there instead of
    /// pricing pages the hit never covered.
    pub assumed_hit: Option<u32>,
    /// For a caller that withheld the pages a peer holds from its tier
    /// presence: the tier's answer over every page, which an admission that
    /// does not fit with the peer pages retries with, so the retry is never
    /// worse than an admission without a peer.
    pub tier_all: Option<TierPresence>,
}

impl AdmitCtx<'_> {
    /// An import with `reuse` and nothing else asked.
    #[must_use]
    pub fn import(reuse: bool) -> Self {
        Self {
            import: Some(reuse),
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Admitted {
    /// Prompt tokens already cached (local, peer and tier).
    pub cached_tokens: u32,
    /// Set when pages must be loaded from the tier first.
    pub load: Option<LoadPlan>,
    /// Peer copies the admission queued: the adapter pins each source page
    /// ([`Engine::pin_peer_read`]) before releasing the engine.
    pub peer_copies: Vec<PeerCopyPlan>,
    /// The peer copies run on the side stream: the request is `Loading`
    /// until they land ([`Engine::peer_copies_done`]).
    pub peer_loading: bool,
    /// Of `cached_tokens`, the tokens the peer copies serve.
    pub peer_tokens: u32,
    /// The request recomputes its request-private windows from a window
    /// below the hit, because the pool never caches them.
    pub replays_window: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Refusal {
    #[error("seated requests would exceed max_batch_size")]
    Seats,
    #[error("not enough KV pages for the request now")]
    NoRoom,
    #[error("the request can never fit the pool")]
    NeverFits,
    #[error("request {0:?} is already admitted")]
    Duplicate(ReqId),
    #[error("empty or over-long prompt")]
    BadPrompt,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GrowError {
    #[error(transparent)]
    Oom(#[from] Oom),
    #[error("unknown request {0:?}")]
    Unknown(ReqId),
    #[error("request {0:?} is still loading")]
    Loading(ReqId),
}

impl RequestKv {
    fn new(
        id: ReqId,
        prompt_len: u32,
        media: &[MediaHashSpan],
        keys: Vec<PageKey>,
        leaves: usize,
        groups: usize,
    ) -> Self {
        RequestKv {
            id,
            state: ReqState::Active,
            prompt_len,
            media: media.to_vec(),
            keys,
            slots: vec![LeafSlots::default(); leaves],
            computed: 0,
            commit_lo: 0,
            private_pages: Vec::new(),
            last_stamped_forward: None,
            retired_through: None,
            deferred_pages: Vec::new(),
            full_repair_epoch: 0,
            dedup_parked: None,
            paired: (0, 0),
            hit_pages: 0,
            branch_pages: 0,
            rec: vec![RecState::default(); groups],
            images: Vec::new(),
            load: None,
            unwritten_windows: Vec::new(),
            peer_load: None,
            tail_tokens: Vec::new(),
            tail_lo: 0,
            past_commit: None,
            state_past_tokens: false,
            sparse: None,
        }
    }

    /// Whether a forward skipped writing any token of page `p`.
    fn window_page_unwritten(&self, p: u32, page: u32) -> bool {
        let (lo, hi) = (p * page, (p + 1) * page);
        self.unwritten_windows
            .iter()
            .any(|hole| hole.start < hi && lo < hole.end)
    }

    pub(super) fn truncate_private_pages(&mut self, through: u32) {
        self.private_pages.retain(|&(_, p)| p < through);
        self.dedup_parked = None;
    }

    /// Every reference owned by the request, including old queued LUT IDs
    /// and the pages of the images it holds.
    pub fn for_each_ref(&self, mut f: impl FnMut(LeafId, LittleId)) {
        for &(_, leaf, id) in &self.deferred_pages {
            f(leaf, id);
        }
        for (_, leaf, pages) in &self.images {
            for &id in pages {
                f(*leaf, id);
            }
        }
        self.for_each_slot_ref(f);
    }

    /// The physical IDs used by newly built request metadata.
    fn for_each_slot_ref(&self, mut f: impl FnMut(LeafId, LittleId)) {
        for (i, s) in self.slots.iter().enumerate() {
            let leaf = LeafId(u16::try_from(i).expect("leaf index"));
            for (_, id) in s.held() {
                f(leaf, id);
            }
        }
        // A sparse request's hot region is its own reference, not a slot.
        if let Some(state) = &self.sparse {
            for &id in &state.hot {
                if !id.is_null() {
                    f(state.leaf, id);
                }
            }
        }
    }
}

impl Engine {
    /// The checkpoint period `C`, in pages: the one interval at which rungs
    /// and window anchors are both kept. A hit needs a rung and the window
    /// ending at the same endpoint, so a plan with a cached window leaf
    /// checkpoints on
    /// [`super::geometry::tier_window_anchor_stride`] while saves to a tier
    /// can be staged, else on the pool's
    /// [`super::geometry::local_window_anchor_stride`]; a plan without one
    /// uses the derived rung period `R`.
    pub(super) fn checkpoint_period(&self) -> u32 {
        if self.tier_anchor_stride == 0 {
            self.plan.rung_period_pages.max(1)
        } else if self.tier.can_save() {
            self.tier_anchor_stride
        } else {
            self.local_anchor_stride
        }
    }

    /// Whether a checkpoint of a request whose prompt is `prompt_len` tokens
    /// lies at a depth in `(lo, hi]`, in pages: a multiple
    /// of [`Self::checkpoint_period`], the prompt end (`prompt_end_pages`,
    /// what an identical resubmission hits), the whole prompt when it ends on
    /// a page boundary (what the next turn of a conversation extends), or the
    /// branch point. A rung lands at a checkpoint and a window leaf keeps the
    /// window ending at one, so a hit can end there in every leaf. O(1).
    pub(super) fn checkpoint_between(
        &self,
        prompt_len: u32,
        branch: u32,
        lo: u32,
        hi: u32,
    ) -> bool {
        let period = self.checkpoint_period();
        let within = |b: u32| lo < b && b <= hi;
        hi / period > lo / period || self.prompt_end_between(prompt_len, lo, hi) || within(branch)
    }

    /// Whether the prompt end of a request whose prompt is `prompt_len`
    /// tokens lies at a depth in `(lo, hi]`, in pages: the prompt-end
    /// checkpoints of [`Self::checkpoint_between`]. O(1).
    fn prompt_end_between(&self, prompt_len: u32, lo: u32, hi: u32) -> bool {
        let page = self.plan.page_size;
        let within = |b: u32| lo < b && b <= hi;
        within(self.prompt_end_pages(prompt_len))
            || (prompt_len.is_multiple_of(page) && within(prompt_len / page))
    }

    /// The bucket a cached page at slot `p` of `leaf` takes when it is
    /// published or restored. A replayed window keeps its prompt-end window
    /// like any cached page, but its other pages (its generation-end window)
    /// go before every `Default` page: losing one costs at most a window to
    /// recompute. O(1).
    fn cached_bucket(&self, leaf: LeafId, p: u32, prompt_len: u32, branch: u32) -> Bucket {
        if self.plan.leaf(leaf).class.replayed_window()
            && !self.window_anchor(leaf, p, prompt_len, branch)
        {
            Bucket::Demoted
        } else {
            Bucket::Default
        }
    }

    /// Whether page `p` of window leaf `leaf` lies in the window ending at a
    /// checkpoint ([`Self::checkpoint_between`]): an anchor window, which is
    /// released `Default` when it slides out. A replayed window anchors only
    /// at the prompt end: a hit elsewhere recomputes the part it reads.
    pub(super) fn window_anchor(&self, leaf: LeafId, p: u32, prompt_len: u32, branch: u32) -> bool {
        let class = self.plan.leaf(leaf).class;
        let LeafKind::Window { tokens } = class.kind() else {
            return false;
        };
        let w = window_pages(tokens, self.plan.page_size);
        if class.replayed_window() {
            return w > 0 && self.prompt_end_between(prompt_len, p, p + w);
        }
        w > 0 && self.checkpoint_between(prompt_len, branch, p, p + w)
    }

    /// Whether page `p` of window leaf `leaf` lies in the window ending at
    /// branch point `branch` (pages): the window a sibling branch resumes
    /// from. Never for a replayed window. O(1).
    pub(super) fn window_branch_anchor(&self, leaf: LeafId, p: u32, branch: u32) -> bool {
        let class = self.plan.leaf(leaf).class;
        let LeafKind::Window { tokens } = class.kind() else {
            return false;
        };
        let w = window_pages(tokens, self.plan.page_size);
        !class.replayed_window() && w > 0 && p < branch && branch <= p + w
    }

    /// Marconi's branch point: the depth where this prompt leaves a cached
    /// path whose full-attention pages are resident, when that is past the hit
    /// and short of the prompt end. A checkpoint there lets the next sibling
    /// branch resume; the ladder prune keeps it only while the chain branches
    /// there. Hybrid pools only; O(prompt pages), at admission.
    fn branch_point(
        &self,
        path: &[Option<super::prefix_index::NodeIdx>],
        hit: u32,
        cap: u32,
    ) -> u32 {
        let full: SmallVec<[LeafId; 4]> = self
            .plan
            .leaves
            .iter()
            .filter(|l| l.class.kind() == LeafKind::Full && l.class.cacheable())
            .map(|l| l.id)
            .collect();
        if self
            .plan
            .leaves
            .iter()
            .all(|l| matches!(l.class.kind(), LeafKind::Full | LeafKind::Scratch))
        {
            return 0;
        }
        let resident = path
            .iter()
            .take_while(|n| {
                n.is_some_and(|n| {
                    full.iter()
                        .all(|l| self.chain.node(n).local_page(*l).is_some())
                })
            })
            .count();
        let d = u32::try_from(resident).expect("page count fits u32");
        // Past the hit at all, not a rung period past it: a fork a few pages
        // past the last shared rung would otherwise recompute those pages on
        // every sibling, and its hit would never move beyond the shared rung.
        // Another branch continues past the divergence: a child other than
        // this prompt's own next entry, which may be there with only its
        // full-attention page gone. Two children decide it, whatever the
        // fanout.
        let own = path.get(d as usize).copied().flatten();
        let diverges = d > hit
            && d < cap
            && path[d as usize - 1]
                .is_some_and(|n| self.chain.page_children(n).take(2).any(|c| Some(c) != own));
        if diverges { d } else { 0 }
    }

    /// The hit, the claims and the fresh demand of an admission whose joint
    /// hit is capped at `cap_try` pages. Nothing is checked or claimed.
    #[allow(clippy::too_many_lines)]
    fn admit_demand(
        &self,
        a: &Admit<'_>,
        path: &[Option<NodeIdx>],
        len: u32,
        cap_try: u32,
        ctx: &AdmitCtx<'_>,
    ) -> AdmitDemand {
        let fresh = ctx.import.is_some();
        let page = self.plan.page_size;
        // An import's recurrent leaves neither bound its hit nor claim a rung:
        // the transfer writes their live rows at `through`.
        let rules = self.hit_rules(fresh);
        // An import never claims a page a peer copy is still filling (its own
        // or, through `local_settled`, anyone's); it copies from a peer as an
        // admission does.
        let here = |l: LeafId, p: u32| {
            if fresh {
                !self.cfg.only_tier_hits && self.local_settled(path, l, p)
            } else {
                self.counts_as_device_hit(path, l, p)
            }
        };
        // An exact-end tail at `pages` stands in for the recurrent rung there.
        let tail = self
            .admit_tail
            .as_ref()
            .filter(|t| !fresh && t.pages <= cap_try && a.peer.is_none() && a.presence.is_none());
        let rung_or_tail = |l: LeafId, p: u32| {
            here(l, p)
                || tail.is_some_and(|t| {
                    p + 1 == t.pages && self.plan.leaf(l).class.kind() == LeafKind::Recurrent
                })
        };
        let mut l_pages = hit::joint_hit(rules, cap_try, len, &|l, p| rung_or_tail(l, p));
        let tail = tail.filter(|t| l_pages == t.pages).cloned();
        if tail.is_none() {
            l_pages = hit::joint_hit(rules, cap_try, len, &|l, p| here(l, p));
        }
        let present = |pres: Option<&TierPresence>, l: LeafId, p: u32| {
            self.couple_of(l).iter().all(|c| {
                here(*c, p)
                    || a.peer.is_some_and(|x| x.present(*c, p))
                    || pres.is_some_and(|t| t.present(*c, p))
            })
        };
        let p_pages = match a.peer {
            Some(_) => hit::joint_hit(rules, cap_try, len, &|l, p| present(None, l, p)),
            None => l_pages,
        };
        let t_pages = match (a.presence, a.peer) {
            (None, None) => l_pages,
            _ => hit::joint_hit(rules, cap_try, len, &|l, p| present(a.presence, l, p)),
        };
        debug_assert!(t_pages >= p_pages && p_pages >= l_pages);
        // A caller that sized `through` (the end of the first chunk) from a
        // deeper hit than this admission settles on (a peer's pages that are
        // not copied after all) starts the chunk at the hit it got.
        let first = match ctx.assumed_hit {
            Some(h) if !fresh && h > t_pages && a.through < len && a.through > h * page => {
                a.through - (h - t_pages) * page
            }
            _ => a.through,
        };
        let resumed = tail.as_ref().map_or(t_pages * page, |t| t.tokens(page));
        let through = first.max(resumed + 1).min(len);
        let tp = through.div_ceil(page);
        let replays = !fresh && self.hit_replays_window(t_pages);

        // What to claim (resident pages), copy (peer pages) or land (tier
        // pages), per leaf.
        let mut entries: Vec<Vec<(u32, HitSrc)>> = vec![Vec::new(); rules.len()];
        for r in rules {
            if r.kind == RuleKind::Always {
                continue;
            }
            let nt = hit::needed_range(r.kind, t_pages, len);
            let np = hit::needed_range(r.kind, p_pages, len);
            // The local hit `l_pages <= p_pages` never needs a range of its
            // own: the load rollback falls back to `p_pages` (the deepest
            // depth with every page resident here or copied), and a local
            // rung below the peer's would be claimed and never stored.
            // An import's window leaf holds nothing below its reader's window
            // start, so it claims only the hit's `[ws(through), hit)`.
            let below = match self.plan.leaf(r.leaf).class.kind() {
                LeafKind::Window { tokens } if fresh => window_start_page(tokens, through, page),
                _ => 0,
            };
            let lo = nt.start.min(np.start).max(below);
            let hi = nt.end.max(np.end);
            for p in lo..hi {
                if !(nt.contains(&p) || np.contains(&p)) {
                    continue;
                }
                // A page the device already holds is claimed only outside
                // the connector-only mode: there a hit page is always landed
                // from the tier, so the hit is served through it, bytes and
                // all.
                let from_tail = tail.as_ref().and_then(|t| {
                    (r.kind == RuleKind::Recurrent && p + 1 == t.pages)
                        .then(|| t.src(r.leaf))
                        .flatten()
                });
                let local = from_tail.or_else(|| {
                    (!self.cfg.only_tier_hits)
                        .then(|| {
                            path.get(p as usize)
                                .and_then(|n| *n)
                                .and_then(|n| self.chain.node(n).local_page(r.leaf))
                        })
                        .flatten()
                });
                let peer = a.peer.and_then(|x| x.get(r.leaf, p));
                debug_assert!(
                    local.is_some()
                        || peer.is_some()
                        || a.presence.is_some_and(|t| t.present(r.leaf, p)),
                    "a hit page is resident, on a peer or tier-present"
                );
                let src = match (local, peer) {
                    (Some(id), _) => HitSrc::Local(id),
                    (None, Some(pp)) => HitSrc::Peer(pp),
                    (None, None) => HitSrc::Tier,
                };
                entries[r.leaf.index()].push((p, src));
            }
        }

        // Demand: landing pages, the first chunk, live and scratch pages.
        let mut demand = Demand::zeros(rules.len());
        let mut own_hit: Vec<(LeafId, LittleId)> = Vec::new();
        for r in rules {
            for (_, src) in &entries[r.leaf.index()] {
                match src {
                    HitSrc::Local(id) => own_hit.push((r.leaf, *id)),
                    HitSrc::Peer(_) | HitSrc::Tier => demand.add(r.leaf, 1),
                }
            }
        }
        // A tail's partial pages are copy sources the admission references.
        if let Some(t) = &tail {
            for (leaf, id) in &t.srcs {
                if self.plan.leaf(*leaf).class.kind() != LeafKind::Recurrent {
                    own_hit.push((*leaf, *id));
                }
            }
        }
        for l in &self.plan.leaves {
            match l.class.kind() {
                LeafKind::Full => demand.add(l.id, tp.saturating_sub(t_pages)),
                // A window leaf's first fresh page is the hit too: `ws(q) <= q / page`.
                // A transfer's landing pages are only the window the reader reads.
                LeafKind::Window { tokens } => {
                    let first = if fresh {
                        let start = window_start_page(tokens, through, page);
                        if l.class.private_pages() {
                            start
                        } else {
                            t_pages.max(start)
                        }
                    } else if l.class.private_pages() && replays {
                        t_pages.saturating_mul(page).saturating_sub(tokens) / page
                    } else {
                        t_pages
                    };
                    demand.add(l.id, tp.saturating_sub(first));
                }
                // The live page, plus a successor or the in-forward
                // checkpoint slots: the same count the scheduler's gate
                // and the boot check price.
                LeafKind::Recurrent => demand.add(l.id, accounting::recurrent_pages(&self.plan)),
                LeafKind::Scratch => demand.add(l.id, 1),
                // Content-keyed rows are never a request's to demand.
                LeafKind::Embedding => {}
            }
        }
        AdmitDemand {
            l_pages,
            p_pages,
            t_pages,
            through,
            tp,
            entries,
            demand,
            own_hit,
            tail,
            replays,
        }
    }

    /// The hit, demand and shared-unit grant of an admission whose joint hit is
    /// capped at `cap_try` pages, or the demand that did not fit. Nothing is
    /// claimed.
    fn plan_admit(
        &self,
        a: &Admit<'_>,
        path: &[Option<NodeIdx>],
        len: u32,
        cap_try: u32,
        ctx: &AdmitCtx<'_>,
    ) -> Result<AdmitPlan, Demand> {
        let rules = &self.rules;
        let AdmitDemand {
            l_pages,
            p_pages,
            t_pages,
            through,
            tp,
            entries,
            demand,
            own_hit,
            tail,
            replays,
        } = self.admit_demand(a, path, len, cap_try, ctx);
        // A request alone in the pool must be able to run to the maximum length
        // with this hit pinned: nothing else will ever free pages for it, and
        // the pool's boot check promised an empty pool fits it. Only the local
        // hit is already held; a tier landing page is a fresh allocation.
        let alone_ok = !self.reqs.is_empty() || {
            let mut max = accounting::max_request_demand(&self.plan);
            for r in rules {
                if matches!(
                    r.kind,
                    RuleKind::Full | RuleKind::Window { .. } | RuleKind::PromptEndWindow { .. }
                ) {
                    let held = entries[r.leaf.index()]
                        .iter()
                        .filter(|(_, src)| matches!(src, HitSrc::Local(_)))
                        .count();
                    let held = u32::try_from(held).expect("entries");
                    let n = max.get(r.leaf).saturating_sub(held);
                    max.pages[r.leaf.index()] = n;
                }
            }
            self.fit(&max, &own_hit).is_ok()
        };
        if !alone_ok {
            return Err(demand);
        }
        // With reserves to leave room for, the admission allocates under the
        // plan of its demand, its own decode reserve and those reserves
        // together: alone, its slack could spend a unit the reserves need.
        let planned = match ctx.reserves.filter(|d| !d.is_zero()) {
            Some(extra) => {
                let mut all = demand.clone();
                self.add_decode_reserve(&mut all);
                all.merge(extra);
                all
            }
            None => demand.clone(),
        };
        if self.fit(&planned, &own_hit).is_err() {
            return Err(demand);
        }
        Ok(AdmitPlan {
            l_pages,
            p_pages,
            t_pages,
            through,
            tp,
            entries,
            demand: planned,
            own_hit,
            tail,
            replays,
        })
    }

    /// A request's own decode reserve: a page on every `Full` and `Window`
    /// leaf.
    fn add_decode_reserve(&self, demand: &mut Demand) {
        for l in &self.plan.leaves {
            if matches!(l.class.kind(), LeafKind::Full | LeafKind::Window { .. }) {
                demand.add(l.id, super::DECODE_RESERVE_PAGES);
            }
        }
    }

    /// The deepest joint hit, in pages, an admission of a `len`-token prompt
    /// through `through` may claim. A computed prompt keeps its last token
    /// to run, and a reusing import its last page for the transfer to write.
    /// Without reuse or prefix caching nothing is claimed.
    fn hit_cap(&self, import: Option<bool>, len: u32, through: u32) -> u32 {
        let page = self.plan.page_size;
        match import {
            _ if !self.plan.prefix_caching => 0,
            None => len.saturating_sub(1) / page,
            Some(true) => through.min(len).saturating_sub(1) / page,
            Some(false) => 0,
        }
    }

    /// `a`'s first `cap` chained page keys: `keys` when they cover them.
    fn admit_keys(&self, a: &Admit<'_>, cap: u32, keys: Option<&[PageKey]>) -> Vec<PageKey> {
        let Some(keys) = keys.and_then(|k| k.get(..cap as usize)) else {
            return self.chain_keys(a.tokens, a.media, cap);
        };
        debug_assert_eq!(keys, self.chain_keys(a.tokens, a.media, cap));
        keys.to_vec()
    }

    /// What an admission of `a` would settle on at the deepest hit it may
    /// claim, with the tier unasked (`a.presence` is ignored), or `None` for a
    /// prompt no admission takes. Nothing is checked or claimed.
    fn demand_from(&self, a: &Admit<'_>, ctx: &AdmitCtx<'_>) -> Option<AdmitDemand> {
        let len = u32::try_from(a.tokens.len()).ok()?;
        if len == 0 || len > self.plan.max_seq_len {
            return None;
        }
        let cap = self.hit_cap(ctx.import, len, a.through);
        let resolved;
        let path: &[Option<NodeIdx>] = match ctx.path {
            _ if cap == 0 => &[],
            Some(path) => path,
            None => {
                resolved = self.chain.path(&self.admit_keys(a, cap, ctx.keys));
                &resolved
            }
        };
        let local = Admit {
            presence: None,
            ..*a
        };
        Some(self.admit_demand(&local, path, len, cap, ctx))
    }

    /// The gate of one plan of an admission of `a`: whether its demand, its
    /// own decode reserve and `ctx.reserves` fit now together.
    pub(super) fn fits_from(&self, a: &Admit<'_>, ctx: &AdmitCtx<'_>) -> bool {
        let Some(AdmitDemand {
            mut demand,
            own_hit,
            ..
        }) = self.demand_from(a, ctx)
        else {
            return false;
        };
        self.add_decode_reserve(&mut demand);
        // Compaction cannot make room for what never fits, as admission's
        // `NeverFits` refusal: the pages past the hit alone outgrow the pool.
        let never =
            accounting::huge_pages_needed(&self.plan, &demand) > u64::from(self.plan.huge_pages);
        if let Some(extra) = ctx.reserves {
            demand.merge(extra);
        }
        let fits = self.fit(&demand, &own_hit).is_ok();
        // A peer plan that does not fit is retried without the peer (the
        // gate passes if either fits), so only the local plan's "no" turns
        // the admission away.
        if !fits && a.peer.is_none() && !never {
            self.note_short(&demand, &own_hit);
        }
        fits
    }

    /// The exact admission gate: whether admitting `a` at its
    /// full local hit, with its first chunk and its decode reserve, fits now
    /// beside `ctx.reserves`, copying in `a.peer`'s pages or, as admission
    /// retries, without them. The hit's pages are the request's own, never
    /// evictable supply; tier pages are not priced. Nothing is claimed.
    #[must_use]
    pub fn admit_fits(&self, a: &Admit<'_>, ctx: &AdmitCtx<'_>) -> bool {
        let local = Admit { peer: None, ..*a };
        (a.peer.is_some_and(|p| !p.is_empty()) && self.fits_from(a, ctx))
            || self.fits_from(&local, ctx)
    }

    /// What [`Engine::admit_fits`] prices for an import before the reserves.
    #[cfg(test)]
    pub(super) fn import_gate_demand(&self, a: &Admit<'_>, reuse: bool) -> Demand {
        let ctx = AdmitCtx::import(reuse);
        let mut demand = self
            .demand_from(a, &ctx)
            .expect("a prompt an admission takes")
            .demand;
        self.add_decode_reserve(&mut demand);
        demand
    }

    /// The admission plan at the deepest joint hit that fits (see [`Engine::try_admit`]).
    fn choose_admit(
        &self,
        a: &Admit<'_>,
        path: &[Option<NodeIdx>],
        len: u32,
        cap: u32,
        ctx: &AdmitCtx<'_>,
    ) -> Option<AdmitPlan> {
        match self.plan_admit(a, path, len, cap, ctx) {
            Ok(p) => Some(p),
            Err(_) if cap > 0 && self.reqs.is_empty() => {
                // Bisect the hit depth: a shallower hit pins less, so
                // feasibility is monotone in it.
                let mut best = self.plan_admit(a, path, len, 0, ctx).ok();
                let (mut lo, mut hi) = (0, cap);
                while best.is_some() && hi - lo > 1 {
                    let mid = lo + (hi - lo) / 2;
                    if let Ok(p) = self.plan_admit(a, path, len, mid, ctx) {
                        lo = mid;
                        best = Some(p);
                    } else {
                        hi = mid;
                    }
                }
                best
            }
            Err(_) => None,
        }
    }

    /// The hit rules of an admission: an import's (`AdmitCtx::import`) when
    /// `import`, whose recurrent leaves are neutral, else the pool's.
    pub(super) fn hit_rules(&self, import: bool) -> &[hit::LeafRule] {
        if import {
            &self.import_rules
        } else {
            &self.rules
        }
    }

    /// The deepest hit, in pages, an import of the first `through` of `len`
    /// prompt tokens may claim with `reuse` asked. The adapter probes the
    /// peers for that many pages.
    #[must_use]
    pub fn import_hit_cap(&self, len: u32, through: u32, reuse: bool) -> u32 {
        self.hit_cap(Some(reuse), len, through)
    }

    /// What admitting an import of `a` here would leave, claiming nothing:
    /// the joint hit an import admission with `reuse` claims, in pages (the
    /// local settled pages and, with `a.peer`, the pages a peer copies in),
    /// of which the first `local` pages are held here, and the shared huge
    /// pages left once its landing pages are allocated with that hit claimed
    /// ([`accounting::shared_after`]). `keys` are `a`'s prefix page keys when
    /// the caller has them, sparing a hash of the prompt.
    #[must_use]
    pub fn import_placement(
        &self,
        a: &Admit<'_>,
        keys: Option<&[PageKey]>,
        reuse: bool,
    ) -> ImportFit {
        let ctx = AdmitCtx {
            keys,
            ..AdmitCtx::import(reuse)
        };
        let Some(AdmitDemand {
            l_pages,
            t_pages,
            demand,
            own_hit,
            ..
        }) = self.demand_from(a, &ctx)
        else {
            return ImportFit::default();
        };
        ImportFit {
            hit: t_pages,
            local: l_pages,
            free_huge_pages: accounting::shared_after(
                &self.pool,
                &demand,
                &own_hit,
                &self.held_supply(&own_hit),
            ),
        }
    }

    /// Reclassify only entries on a path already hashed for admission. A
    /// missing Full ancestor makes later entries unusable until recomputed;
    /// discovering that here avoids an eviction-time subtree walk.
    fn demote_orphaned_requested_path(
        &mut self,
        path: &[Option<super::prefix_index::NodeIdx>],
        presence: Option<&super::tier::TierPresence>,
        peer: Option<&PeerPresence>,
    ) {
        let full: SmallVec<[LeafId; 4]> = self
            .plan
            .leaves
            .iter()
            .filter(|leaf| leaf.class.kind() == LeafKind::Full && leaf.class.cacheable())
            .map(|leaf| leaf.id)
            .collect();
        let mut broken = false;
        for (index, node) in path.iter().copied().enumerate() {
            let page = u32::try_from(index).expect("page count fits u32");
            broken |= full.iter().any(|leaf| {
                !node.is_some_and(|node| {
                    let entry = self.chain.node(node);
                    entry.local_page(*leaf).is_some()
                }) && !presence.is_some_and(|tier| tier.present(*leaf, page))
                    && !peer.is_some_and(|x| x.present(*leaf, page))
            });
            if !broken {
                continue;
            }
            let Some(node) = node else {
                continue;
            };
            let pages: SmallVec<[(LeafId, LittleId); 4]> =
                self.chain.node(node).local().iter().copied().collect();
            for (leaf, id) in pages {
                let meta = self.pool.meta(leaf, id);
                match meta.state {
                    super::slab::PageState::Evictable if meta.bucket != Bucket::Dead => {
                        self.pool.requeue(leaf, id, Bucket::Dead);
                    }
                    // A held page's request may republish the missing
                    // ancestor from its own copy, so only cached pages go.
                    _ => {}
                }
            }
        }
    }

    /// Admission: probe local (peer and tier) residency, claim the joint hit,
    /// allocate the first chunk, the live recurrent pages and the scratch
    /// pages, all atomically or not at all.
    ///
    /// Pages a peer replica holds (`a.peer`) are allocated here and queued as
    /// peer copies, published at once; the request starts on them in the same
    /// step. If the plan with them does not fit, it is retried without them, so
    /// an admission is never refused for having a peer hit.
    ///
    /// Claiming the full joint hit pins its pages, which can leave too little
    /// room for the rest of the request. A request that is alone in the pool
    /// then falls back to the deepest shallower hit that fits (found by
    /// bisection; depth 0 always fits by boot check B). With other requests
    /// seated it is refused instead (`NoRoom`): they will free pages, and the
    /// scheduler should wait rather than trade cache for admission.
    ///
    /// With `ctx.reserves` it allocates under the plan of its demand, its own
    /// decode reserve and the reserves together (`NoRoom` when they do not fit).
    ///
    /// An import's landing pages are the request's own, unpublished until
    /// [`Engine::commit`] after the transfer landed, and a window leaf holds
    /// only `[ws(through), ceil(through / page))`. With reuse it first claims
    /// the joint hit `h`, capped at `(through - 1) / page` so the transfer
    /// writes the last page; landing pages then start at `h` and a window
    /// leaf claims only `[ws(through), h)` of its hit. Reuse is off without
    /// prefix caching. The tier answers through `a.presence`, as for a
    /// computed prompt: the hit then reaches past the device-resident pages
    /// to the ones the tier holds, which land in pinned landing pages through
    /// a [`LoadPlan`], and the request is `Loading` until
    /// [`Engine::load_finished`]. The landing pages past the hit are taken at
    /// admission, so the transfer may read into them while the load runs. A
    /// load that does not fully land settles the request at the depth it kept
    /// and releases only the load's own pages below the hit: the transfer's
    /// pages stay held.
    ///
    /// In a pool with recurrent leaves the hit is the paged leaves' alone
    /// (`Engine::hit_rules`): the transfer writes every recurrent leaf's
    /// live row, the state after all `through` tokens, so no rung at `h` is
    /// claimed, restored or needed, and the live rows are neither zeroed nor
    /// restored. Nothing publishes a rung for a depth the transfer wrote: a
    /// rung comes only from a forward or a release of this request, as for
    /// an import without reuse.
    pub fn try_admit(&mut self, a: &Admit<'_>, ctx: AdmitCtx<'_>) -> Result<Admitted, Refusal> {
        self.try_admit_inner(a, ctx, None)
    }

    /// Admits a computed prompt while reserving its peak and the remaining
    /// demand of seated requests. The peak already includes future decode,
    /// and `held_tokens` is the length it was sized for.
    ///
    /// # Errors
    /// The same refusals as [`Self::try_admit`], including [`Refusal::NoRoom`]
    /// when claiming the prefix would leave too little room for growth.
    pub fn try_admit_with_peak(
        &mut self,
        a: &Admit<'_>,
        peak: &Demand,
        outstanding: &Demand,
        held_tokens: u32,
    ) -> Result<Admitted, Refusal> {
        self.try_admit_inner(
            a,
            AdmitCtx::default(),
            Some((peak, outstanding, held_tokens)),
        )
    }

    #[allow(clippy::too_many_lines)]
    fn try_admit_inner(
        &mut self,
        a: &Admit<'_>,
        mut ctx: AdmitCtx<'_>,
        reservation: Option<(&Demand, &Demand, u32)>,
    ) -> Result<Admitted, Refusal> {
        let page = self.plan.page_size;
        let fresh = ctx.import.is_some();
        if self.reqs.contains_key(&a.id) {
            return Err(Refusal::Duplicate(a.id));
        }
        let len = u32::try_from(a.tokens.len()).map_err(|_| Refusal::BadPrompt)?;
        if len == 0 || len > self.plan.max_seq_len {
            return Err(Refusal::BadPrompt);
        }
        if self.reqs.len() >= self.plan.max_batch_size as usize {
            self.stats.refusals += 1;
            return Err(Refusal::Seats);
        }

        let cap = self.hit_cap(ctx.import, len, a.through);
        let keys = self.admit_keys(a, cap, ctx.keys);
        let path = match ctx.path {
            _ if cap == 0 => Vec::new(),
            Some(path) => path.to_vec(),
            None => self.chain.path(&keys),
        };
        debug_assert_eq!(path.len(), keys.len(), "the path is the admission's keys'");
        self.demote_orphaned_requested_path(&path, a.presence, a.peer);
        self.admit_tail = if fresh || a.peer.is_some() || a.presence.is_some() {
            None
        } else {
            let found = self.find_tail(a.tokens, a.media, &keys, &path, len);
            self.record_tail_lookup(&found);
            found.ok()
        };
        let mut chosen = self.choose_admit(a, &path, len, cap, &ctx);
        self.admit_tail = None;
        let mut no_peer = *a;
        let mut a = a;
        let all_tier: TierPresence;
        if chosen.is_none() && a.peer.is_some() {
            // Never less admissible than without the peer: price the plan
            // from what is here and in the tier alone before refusing.
            no_peer.peer = None;
            if let Some(all) = ctx.tier_all.take() {
                all_tier = all;
                no_peer.presence = Some(&all_tier);
            }
            a = &no_peer;
            chosen = self.choose_admit(a, &path, len, cap, &ctx);
        }
        let Some(AdmitPlan {
            l_pages,
            p_pages,
            t_pages,
            through,
            tp,
            entries,
            demand,
            own_hit,
            tail,
            replays,
        }) = chosen
        else {
            self.stats.refusals += 1;
            let short = self.plan_admit(a, &path, len, 0, &ctx).err();
            let never = short.as_ref().is_some_and(|d| {
                accounting::huge_pages_needed(&self.plan, d) > u64::from(self.plan.huge_pages)
            });
            // Compaction cannot make room for what never fits.
            if let Some(d) = short.as_ref().filter(|_| !never) {
                let mut all = d.clone();
                if let Some(extra) = ctx.reserves.filter(|d| !d.is_zero()) {
                    self.add_decode_reserve(&mut all);
                    all.merge(extra);
                }
                self.note_short(&all, &[]);
            }
            return Err(if never {
                Refusal::NeverFits
            } else {
                Refusal::NoRoom
            });
        };
        // Local hits count toward the peak but pin their huge pages. Tier
        // hits still need landing pages. Allocate under the combined grant
        // so the first chunk cannot spend another leaf's growth budget.
        let demand = if let Some((peak, outstanding, held_tokens)) = reservation {
            let mut all = outstanding.clone();
            for leaf in &self.plan.leaves {
                let id = leaf.id;
                let local = entries[id.index()]
                    .iter()
                    .filter(|(_, src)| match src {
                        // Outstanding demand already credits a live window
                        // page to its existing readers.
                        HitSrc::Local(page)
                            if matches!(leaf.class.kind(), LeafKind::Window { .. }) =>
                        {
                            let meta = self.pool.meta(id, *page);
                            meta.refcnt == 0 && meta.pins == 0
                        }
                        HitSrc::Local(_) => true,
                        _ => false,
                    })
                    .count();
                // A window page that its sole reader will slide past counts
                // toward that reader only while it is private. Sharing it, when
                // this request will not keep it either, takes that credit back.
                let debit = match leaf.class.kind() {
                    LeafKind::Window { tokens } => {
                        let keep_from =
                            window_start_page(tokens, held_tokens.saturating_sub(1), page);
                        entries[id.index()]
                            .iter()
                            .filter(|(p, src)| match src {
                                HitSrc::Local(little) => {
                                    *p < keep_from && self.pool.meta(id, *little).refcnt == 1
                                }
                                _ => false,
                            })
                            .count()
                    }
                    _ => 0,
                };
                let remaining = peak
                    .get(id)
                    .saturating_sub(u32::try_from(local).expect("entries"))
                    + u32::try_from(debit).expect("entries");
                all.add(id, remaining.max(demand.get(id)));
            }
            all
        } else {
            demand
        };
        // The plan counted the prompt-checkpoint holds as dropped: drop what
        // the allocation needs of them now, before anything is claimed.
        let Ok(mut grant) = self.room_for(&demand, &own_hit) else {
            self.stats.refusals += 1;
            return Err(Refusal::NoRoom);
        };
        // Count a held checkpoint's first hit only.
        let mut hold_hit = false;
        for (l, id) in &own_hit {
            let m = self.pool.meta_mut(*l, *id);
            hold_hit |= std::mem::take(&mut m.was_held);
        }
        if hold_hit {
            self.stats.checkpoint_hold_hits += 1;
        }
        // A tail stands in for a recurrent rung the rules would miss.
        if !fresh && tail.is_none() && t_pages < cap {
            self.count_hit_lost(a, &path, len, cap);
        }
        let rules = self.rules.clone();
        let branch = self.branch_point(&path, t_pages, cap);
        // The allocations below can evict and prune entries on `path`, and a
        // pruned entry's slot can be reused: nothing past here may read it.
        drop(path);

        let mut req = RequestKv::new(
            a.id,
            len,
            a.media,
            keys.clone(),
            rules.len(),
            self.rec_groups.len(),
        );
        req.hit_pages = t_pages;
        req.branch_pages = branch;
        req.sparse = self.new_sparse_state();
        let resumed = tail.as_ref().map_or(t_pages * page, |t| t.tokens(page));
        req.computed = resumed;
        req.commit_lo = t_pages;
        if tail.is_some() {
            req.tail_lo = (t_pages * page) as usize;
            req.tail_tokens = a.tokens[req.tail_lo..resumed as usize].to_vec();
        }
        let mut refs: Vec<(LeafId, LittleId)> = Vec::new();
        let mut pins: Vec<(LeafId, LittleId)> = Vec::new();
        let mut items: Vec<LoadItem> = Vec::new();
        // Recurrent restore targets and fallbacks, by group.
        let mut restore: Vec<SmallVec<[Option<LittleId>; 2]>> =
            vec![SmallVec::new(); self.rec_groups.len()];
        let mut fallback: Vec<SmallVec<[Option<LittleId>; 2]>> =
            vec![SmallVec::new(); self.rec_groups.len()];
        let rec_groups = self.rec_groups.clone();

        // Claim: every local hit page of every leaf is referenced before any
        // landing, fresh, scratch or live page is allocated, so an allocation
        // can never evict (or alias) the request's own hit.
        // `placed` is (leaf, page index, page, was local).
        let mut placed: Vec<(LeafId, u32, LittleId, bool)> = Vec::new();
        for r in &rules {
            for (p, src) in &entries[r.leaf.index()] {
                if let HitSrc::Local(id) = src {
                    self.claim_page(r.leaf, *id);
                    refs.push((r.leaf, *id));
                    placed.push((r.leaf, *p, *id, true));
                }
            }
        }
        // A tail's partial pages: referenced until the first retire, after
        // the copies into this request's own pages have run.
        let mut tail_copies: Vec<(LeafId, LittleId)> = Vec::new();
        if let Some(t) = &tail {
            for (leaf, id) in &t.srcs {
                if self.plan.leaf(*leaf).class.kind() != LeafKind::Recurrent {
                    self.claim_page(*leaf, *id);
                    refs.push((*leaf, *id));
                    tail_copies.push((*leaf, *id));
                }
            }
        }
        // Peer copies run off the compute stream, and the request waits for
        // them as for a tier load, unless the admission also loads from the
        // tier (that landing keeps its own rules, so the copies stay inline)
        // or is an import (its consuming step already waits on a transfer).
        let side = self.peer_side
            && !fresh
            && !rules.iter().any(|r| {
                entries[r.leaf.index()]
                    .iter()
                    .any(|(_, s)| matches!(s, HitSrc::Tier))
            });
        // Landing pages: copy targets for peer hits, load targets for tier hits.
        let mut failed = false;
        let mut peers: Vec<PeerCopyPlan> = Vec::new();
        let mut peer_pages: Vec<(LeafId, u32, LittleId)> = Vec::new();
        'land: for r in &rules {
            for (p, src) in &entries[r.leaf.index()] {
                if matches!(src, HitSrc::Local(_)) {
                    continue;
                }
                // A landed window page ends the hit: it stays cached.
                let Ok(id) = self.alloc_placed(r.leaf, &mut grant, WindowFill::Kept) else {
                    failed = true;
                    break 'land;
                };
                refs.push((r.leaf, id));
                if let HitSrc::Peer(from) = src {
                    self.queue_peer_copy(r.leaf, *from, id, side);
                    peers.push(PeerCopyPlan {
                        leaf: r.leaf,
                        src: *from,
                        dst: id,
                    });
                    peer_pages.push((r.leaf, *p, id));
                } else {
                    self.pool.add_pin(r.leaf, id, TierBits::LOADING);
                    pins.push((r.leaf, id));
                    items.push(LoadItem {
                        leaf: r.leaf,
                        key: keys[*p as usize],
                        page_index: *p,
                        dst: id,
                    });
                }
                placed.push((r.leaf, *p, id, false));
            }
        }
        if !failed {
            self.note_landing(&items);
        }
        for (leaf, p, id, local) in placed {
            if self.plan.leaf(leaf).class.kind() == LeafKind::Recurrent {
                let (g, pos) = self.rec_slot(leaf);
                if p + 1 == t_pages {
                    restore[g].resize(rec_groups[g].len(), None);
                    restore[g][pos] = Some(id);
                }
                if p + 1 == p_pages && t_pages > p_pages {
                    // The fallback holds its own reference when the page
                    // is also the restore target (it cannot be: T != P).
                    fallback[g].resize(rec_groups[g].len(), None);
                    fallback[g][pos] = Some(id);
                }
            } else {
                req.slots[leaf.index()].set(p, id, local);
            }
        }
        // Inline peer pages publish now, full leaves first so a window or
        // rung page finds its anchors: every reader of them runs on this
        // replica's compute stream, after the copy. Side-stream pages publish
        // when their copy lands ([`Engine::peer_copies_done`]).
        if !failed && !side {
            peer_pages.sort_by_key(|(leaf, p, _)| {
                (self.plan.leaf(*leaf).class.kind() != LeafKind::Full, *p)
            });
            for (leaf, p, id) in &peer_pages {
                let published = self.publish_peer_page(req.id, &keys, *leaf, *p, *id);
                if let Some(f) = req.slots[leaf.index()].published.get_mut(*p as usize) {
                    *f = published;
                }
            }
        }

        // Fresh pages for the first chunk.
        if !failed {
            'fresh: for l in self.plan.leaves.clone() {
                match l.class.kind() {
                    LeafKind::Full | LeafKind::Window { .. } => {
                        // A transfer lands only the reader's window; a reused
                        // hit holds the window's slots below `t_pages`.
                        let first = match l.class.kind() {
                            LeafKind::Window { tokens } if fresh => {
                                let ws = window_start_page(tokens, through, page);
                                req.slots[l.id.index()].reclaimed = ws.min(tp);
                                if l.class.private_pages() {
                                    ws
                                } else {
                                    t_pages.max(ws)
                                }
                            }
                            LeafKind::Window { tokens } if l.class.private_pages() && replays => {
                                let start =
                                    t_pages.saturating_mul(page).saturating_sub(tokens) / page;
                                req.slots[l.id.index()].reclaimed = start;
                                start
                            }
                            _ => t_pages,
                        };
                        for p in first..tp {
                            let fill = self.window_fill_of(l.id, p, len, branch);
                            let Ok(id) = self.alloc_placed(l.id, &mut grant, fill) else {
                                failed = true;
                                break 'fresh;
                            };
                            refs.push((l.id, id));
                            req.slots[l.id.index()].set(p, id, false);
                            // A transfer writes these pages before the first
                            // forward, which an Op::Zero would wipe. The stale
                            // mark stays, so a released page is zeroed when
                            // handed out again.
                            if !fresh {
                                let stale = self.pool.take_stale(l.id, id);
                                if stale || l.scratch_init == ScratchInit::Zero {
                                    self.queue_op(Op::Zero { leaf: l.id, id });
                                }
                            }
                        }
                        req.slots[l.id.index()].lo = tp;
                    }
                    LeafKind::Scratch => {
                        let Ok(id) = self.alloc_granted(l.id, &mut grant) else {
                            failed = true;
                            break 'fresh;
                        };
                        refs.push((l.id, id));
                        req.slots[l.id.index()].set(0, id, true);
                        // An imported row is overwritten by the transfer before decode.
                        if !(fresh && l.handoff_row()) {
                            let stale = self.pool.take_stale(l.id, id);
                            if stale || l.scratch_init == ScratchInit::Zero {
                                self.queue_op(Op::Zero { leaf: l.id, id });
                            }
                        }
                    }
                    LeafKind::Recurrent | LeafKind::Embedding => {}
                }
            }
        }
        if !failed {
            'live: for (g, group) in rec_groups.iter().enumerate() {
                for leaf in group {
                    let Ok(id) = self.alloc_granted(*leaf, &mut grant) else {
                        failed = true;
                        break 'live;
                    };
                    refs.push((*leaf, id));
                    req.rec[g].live.push(id);
                }
                req.rec[g].restore_from = non_empty(&restore[g]);
                req.rec[g].fallback = non_empty(&fallback[g]);
                req.rec[g].landing = fresh;
            }
        }
        if !failed && let Some(t) = &tail {
            for (leaf, src) in &tail_copies {
                let dst = req.slots[leaf.index()].pages[t.pages as usize];
                self.queue_op(Op::Copy {
                    leaf: *leaf,
                    src: *src,
                    dst,
                    dir: CopyDir::IntoLive,
                });
                req.deferred_pages.push((0, *leaf, *src));
            }
            // A consumed tail is superseded by whatever this request leaves
            // deeper; it stays a `Demoted` hit for a resubmission.
            for (leaf, id) in &t.srcs {
                let m = self.pool.meta_mut(*leaf, *id);
                if m.bucket == Bucket::Default {
                    m.bucket = Bucket::Demoted;
                }
            }
            self.stats.tail_hits += 1;
            self.stats.tail_hit_tokens += u64::from(t.len);
        }
        debug_assert!(!failed, "the exact plan promised this allocation");
        if failed {
            // The plan makes this unreachable; unwind rather than leak.
            for p in &peers {
                self.unqueue_peer_copy(p.leaf, p.dst);
            }
            for (leaf, id) in &pins {
                self.unpin(*leaf, *id, TierBits::LOADING);
            }
            for (leaf, id) in refs {
                self.release_page(leaf, id);
            }
            self.stats.refusals += 1;
            return Err(Refusal::NoRoom);
        }

        if !fresh {
            self.demote_passed_windows(&keys, t_pages, len);
        }

        // Reused window pages can be prompt-end anchors for this request even
        // when they were slid-out low-value pages for their previous owner.
        for r in &rules {
            if !matches!(
                r.kind,
                RuleKind::Window { .. } | RuleKind::PromptEndWindow { .. }
            ) {
                continue;
            }
            for (p, src) in &entries[r.leaf.index()] {
                if let HitSrc::Local(id) = src
                    && self.window_anchor(r.leaf, *p, len, branch)
                {
                    let wb = self.window_branch_anchor(r.leaf, *p, branch);
                    let m = self.pool.meta_mut(r.leaf, *id);
                    if m.bucket != Bucket::Dead && !m.dead_pending {
                        m.window_checkpoint = true;
                        m.window_branch |= wb;
                        if m.bucket == Bucket::Demoted {
                            m.bucket = Bucket::Default;
                        }
                    }
                }
            }
        }

        // Restore value only for local hits validated against every Full ancestor.
        for rule in &rules {
            for (page, src) in &entries[rule.leaf.index()] {
                if *page < l_pages
                    && let HitSrc::Local(id) = src
                {
                    let bucket = self.cached_bucket(rule.leaf, *page, len, branch);
                    let meta = self.pool.meta_mut(rule.leaf, *id);
                    if meta.bucket == Bucket::Dead || meta.dead_pending {
                        meta.bucket = bucket;
                        meta.dead_pending = false;
                    }
                }
            }
        }

        let peer_loading = side && !peers.is_empty();
        if peer_loading {
            let id = PeerLoadId(self.next_peer_load);
            self.next_peer_load += 1;
            for p in &mut self.peer_pending {
                if p.load.is_none() && peers.iter().any(|c| c.leaf == p.leaf && c.dst == p.dst) {
                    p.load = Some(id);
                }
            }
            req.peer_load = Some(id);
            self.peer_loads.insert(
                id,
                PeerLoad {
                    req: a.id,
                    keys: keys.clone(),
                    pages: peer_pages,
                    outstanding: peers.len(),
                    orphaned: false,
                },
            );
            req.state = ReqState::Loading;
        }
        let loading = !items.is_empty();
        let load = if loading {
            let id = LoadId(self.tier.next_load);
            self.tier.next_load += 1;
            self.tier.loads.insert(
                id,
                LoadState {
                    id,
                    req: a.id,
                    items: items.clone(),
                    keys: keys.clone(),
                    local_pages: p_pages,
                    target_pages: t_pages,
                    posted_at: self.tier.now,
                    orphaned: false,
                    timed_out: false,
                    doomed: false,
                },
            );
            req.state = ReqState::Loading;
            req.load = Some(id);
            self.stats.loads_posted += 1;
            Some(LoadPlan {
                id,
                req: a.id,
                items,
            })
        } else {
            None
        };
        for g in 0..rec_groups.len() {
            let depth = if loading { p_pages } else { t_pages };
            req.rec[g].depth_tokens = if fresh {
                a.through
            } else if loading {
                depth * page
            } else {
                resumed
            };
            req.rec[g].retired_tokens = req.rec[g].depth_tokens;
            req.rec[g].last_rung_pages = depth;
        }
        if !loading && !peer_loading {
            for g in 0..rec_groups.len() {
                self.emit_restore(&mut req, g);
            }
        }
        self.stats.admits += 1;
        if self.hold_eligible(req.prompt_len) {
            self.stats.hold_eligible_admits += 1;
        }
        self.stats.prefix_hit_tokens_local += u64::from(l_pages * page);
        self.stats.prefix_hit_tokens_peer += u64::from((p_pages - l_pages) * page);
        self.stats.prefix_hit_tokens_tier += u64::from((t_pages - p_pages) * page);
        self.reqs.insert(a.id, req);
        Ok(Admitted {
            cached_tokens: resumed,
            load,
            peer_copies: peers,
            peer_loading,
            peer_tokens: (p_pages - l_pages) * page,
            replays_window: replays,
        })
    }

    /// Charges the prompt tokens the joint hit of `a` lost to the one leaf
    /// that capped it below `cap` (`Stats::prefix_hit_tokens_lost`), over the
    /// residency the admission priced: here, on a peer or tier-present.
    fn count_hit_lost(&mut self, a: &Admit<'_>, path: &[Option<NodeIdx>], len: u32, cap: u32) {
        let present = |l: LeafId, p: u32| {
            self.couple_of(l).iter().all(|c| {
                self.counts_as_device_hit(path, *c, p)
                    || a.peer.is_some_and(|x| x.present(*c, p))
                    || a.presence.is_some_and(|t| t.present(*c, p))
            })
        };
        if let Some((leaf, pages)) = hit::capping_leaf(&self.rules, cap, len, &present) {
            *self.stats.prefix_hit_tokens_lost.entry(leaf).or_default() +=
                u64::from(pages) * u64::from(self.plan.page_size);
        }
    }

    /// Group index and position of a recurrent leaf.
    pub(crate) fn rec_slot(&self, leaf: LeafId) -> (usize, usize) {
        for (g, group) in self.rec_groups.iter().enumerate() {
            if let Some(pos) = group.iter().position(|l| *l == leaf) {
                return (g, pos);
            }
        }
        panic!("{leaf:?} is not a recurrent leaf");
    }

    /// Emit the first-forward ops of a group: restore the rung into the live
    /// pages, or zero them for a fresh request.
    pub(super) fn emit_restore(&mut self, req: &mut RequestKv, g: usize) {
        if req.rec[g].landing {
            req.rec[g].landing = false;
            return;
        }
        let group = self.rec_groups[g].clone();
        let rec = &req.rec[g];
        match &rec.restore_from {
            Some(src) => {
                for (i, leaf) in group.iter().enumerate() {
                    self.queue_op(Op::Copy {
                        leaf: *leaf,
                        src: src[i],
                        dst: rec.live[i],
                        dir: CopyDir::IntoLive,
                    });
                }
                self.stats.rungs_restored += 1;
                if let Some(kind) = self.pool.meta(group[0], src[0]).rung_kind {
                    self.stats.rungs_restored_by_kind[kind.index()] += 1;
                }
            }
            None => {
                for (i, leaf) in group.iter().enumerate() {
                    self.queue_op(Op::Zero {
                        leaf: *leaf,
                        id: rec.live[i],
                    });
                }
            }
        }
    }

    /// Grow to cover `through_token` (exclusive) with active queries from
    /// `min_q`. Reclaims out-of-window pages first, then allocates missing
    /// slots, all or nothing.
    pub fn grow(&mut self, id: ReqId, through_token: u32, min_q: u32) -> Result<(), GrowError> {
        self.grow_inner(id, through_token, min_q, Slack::Any)
    }

    /// Grows a pipeline row without spending shared pages reserved for
    /// later chunks. `outstanding` is what every seated request may still
    /// take, this row included. The grow keeps a cached page by opening a
    /// huge page only while the pool holds more than `outstanding` needs.
    /// Without it, the grow opens only the huge pages its leaves lack.
    ///
    /// The grow leaves `outstanding` no lower than what the seated requests
    /// may take after it: less the pages it allocated, plus the window pages
    /// it gave up, which the row may allocate again. A caller can so price
    /// its requests once and grow several rows against the same demand.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::grow`].
    pub fn grow_reserved(
        &mut self,
        id: ReqId,
        through_token: u32,
        min_q: u32,
        outstanding: Option<&mut Demand>,
    ) -> Result<(), GrowError> {
        self.grow_inner(id, through_token, min_q, Slack::Unpromised(outstanding))
    }

    fn grow_inner(
        &mut self,
        id: ReqId,
        through_token: u32,
        min_q: u32,
        slack: Slack<'_>,
    ) -> Result<(), GrowError> {
        let Some(mut req) = self.reqs.remove(&id) else {
            return Err(GrowError::Unknown(id));
        };
        if req.state == ReqState::Loading {
            self.reqs.insert(id, req);
            return Err(GrowError::Loading(id));
        }
        let out = self.grow_req(&mut req, through_token, min_q, slack);
        self.reqs.insert(id, req);
        out.map_err(GrowError::Oom)
    }

    /// How far `id` reaches before a [`Engine::grow`] would change anything:
    /// a grow through at most `through` tokens with queries from below
    /// `min_q_end` finds no hole in any full or window leaf and reclaims no
    /// window page. `None` for an unknown or loading request. A request's
    /// reach only moves when its slots change, so a scheduler can skip every
    /// grow it covers without asking (the decode fast path, design C).
    #[must_use]
    pub fn grow_reach(&self, id: ReqId) -> Option<GrowReach> {
        let req = self.reqs.get(&id)?;
        if req.state != ReqState::Active {
            return None;
        }
        let page = self.plan.page_size;
        let mut reach = GrowReach {
            through: u32::MAX,
            min_q_end: u32::MAX,
        };
        for l in &self.plan.leaves {
            let slots = &req.slots[l.id.index()];
            match l.class.kind() {
                LeafKind::Full => {}
                // `reclaim_windows` frees nothing while `ws(min_q)` stays at
                // or below `reclaimed`: `min_q < (reclaimed + 1) * page + w - 1`.
                LeafKind::Window { tokens } => {
                    let end = (slots.reclaimed.saturating_add(1))
                        .saturating_mul(page)
                        .saturating_add(tokens)
                        .saturating_sub(1);
                    reach.min_q_end = reach.min_q_end.min(end);
                }
                LeafKind::Recurrent | LeafKind::Scratch | LeafKind::Embedding => continue,
            }
            // `grow_holes` looks from `lo` up to `ceil(min(through, max) /
            // page)`: nothing while that is at most `lo`.
            let covered = slots.lo.saturating_mul(page);
            if covered < self.plan.max_seq_len {
                reach.through = reach.through.min(covered);
            }
        }
        Some(reach)
    }

    fn grow_req(
        &mut self,
        req: &mut RequestKv,
        through_token: u32,
        min_q: u32,
        mut slack: Slack<'_>,
    ) -> Result<(), Oom> {
        let page = self.plan.page_size;
        // The outstanding demand was priced before this grow slides the row's
        // windows. A page a window gives up it may allocate again, so each
        // one counts as still promised to the row. One that another request
        // reads frees nothing, and the demand never credited it to the row.
        let before = match slack {
            Slack::Unpromised(Some(_)) => self.sole_window_pages(req),
            _ => SmallVec::new(),
        };
        self.reclaim_windows(req, min_q);
        if let Slack::Unpromised(Some(outstanding)) = &mut slack {
            for ((leaf, was), (_, held)) in before.iter().zip(self.sole_window_pages(req)) {
                outstanding.add(*leaf, was.saturating_sub(held));
            }
        }
        let tp = through_token.min(self.plan.max_seq_len).div_ceil(page);
        let need = self.grow_holes(req, through_token, min_q);
        let mut demand = Demand::zeros(self.plan.leaves.len());
        for (leaf, holes) in &need {
            demand.add(*leaf, u32::try_from(holes.len()).expect("hole count"));
        }
        if demand.is_zero() {
            // Nothing to allocate: no plan (a scan of every huge page) and no
            // step grant to spend.
            for (leaf, _) in need {
                let slots = &mut req.slots[leaf.index()];
                slots.lo = slots.lo.max(tp);
            }
            return Ok(());
        }
        if let Err(short) = self.room_for(&demand, &[]) {
            return Err(Oom {
                leaf: short.leaf,
                deficit: short.pages,
            });
        }
        // Under a step grant the grow spends the step's merged budget. Should
        // that run dry (the step's rows grew past what it planned), the grant
        // is dropped and the grow plans alone, from the state it found.
        let mut stepped = None;
        if let Some(mut step) = self.step_grant.take()
            && let Ok(pages) = self.alloc_holes(&need, &mut step, req.prompt_len, req.branch_pages)
        {
            self.step_grant = Some(step);
            stepped = Some(pages);
        }
        let got = if let Some(pages) = stepped {
            pages
        } else {
            let mut grant = match self.room_for(&demand, &[]) {
                Ok(g) => g,
                Err(short) => {
                    return Err(Oom {
                        leaf: short.leaf,
                        deficit: short.pages,
                    });
                }
            };
            if let Slack::Unpromised(outstanding) = &slack {
                // The ordinary grant spends slack to keep cached pages. A
                // later chunk may need that slack for a different leaf.
                let promised = outstanding.as_deref().map(|outstanding| {
                    let mut promised = outstanding.clone();
                    for (leaf, _) in &need {
                        let short = demand.get(*leaf).saturating_sub(promised.get(*leaf));
                        promised.add(*leaf, short);
                    }
                    promised
                });
                accounting::keep_promised(&self.pool, &demand, promised.as_ref(), &mut grant);
            }
            let out = self.alloc_holes(&need, &mut grant, req.prompt_len, req.branch_pages);
            debug_assert!(out.is_ok(), "the exact plan promised this allocation");
            out?
        };
        for (leaf, p, id) in got {
            req.slots[leaf.index()].set(p, id, false);
            let stale = self.pool.take_stale(leaf, id);
            if stale || self.plan.leaf(leaf).scratch_init == ScratchInit::Zero {
                self.queue_op(Op::Zero { leaf, id });
            }
        }
        if let Slack::Unpromised(Some(outstanding)) = slack {
            for (leaf, holes) in &need {
                outstanding.take(*leaf, u32::try_from(holes.len()).expect("hole count"));
            }
        }
        for (leaf, _) in need {
            let slots = &mut req.slots[leaf.index()];
            slots.lo = slots.lo.max(tp);
        }
        Ok(())
    }

    /// The pages of each window leaf that only `req` holds.
    fn sole_window_pages(&self, req: &RequestKv) -> SmallVec<[(LeafId, u32); 8]> {
        self.plan
            .leaves
            .iter()
            .filter(|l| matches!(l.class.kind(), LeafKind::Window { .. }))
            .map(|l| {
                let slots = &req.slots[l.id.index()];
                // Slots below `reclaimed` are null.
                let live = slots.pages.iter().skip(slots.reclaimed as usize);
                let sole = |id: &&LittleId| !id.is_null() && self.pool.meta(l.id, **id).refcnt == 1;
                let pages = live.filter(sole).count();
                (l.id, u32::try_from(pages).expect("page count"))
            })
            .collect()
    }

    /// Allocate one page per hole of `need` under `grant`, all or nothing: on
    /// a failure every page taken is released. `prompt_len` and `branch` are
    /// the request's, which place its window pages.
    fn alloc_holes(
        &mut self,
        need: &[(LeafId, Vec<u32>)],
        grant: &mut Grant,
        prompt_len: u32,
        branch: u32,
    ) -> Result<Vec<(LeafId, u32, LittleId)>, Oom> {
        let mut got: Vec<(LeafId, u32, LittleId)> = Vec::new();
        for (leaf, holes) in need {
            for p in holes {
                let fill = self.window_fill_of(*leaf, *p, prompt_len, branch);
                match self.alloc_placed(*leaf, grant, fill) {
                    Ok(id) => got.push((*leaf, *p, id)),
                    Err(oom) => {
                        for (l, _, id) in got {
                            self.release_page(l, id);
                        }
                        return Err(oom);
                    }
                }
            }
        }
        Ok(got)
    }

    /// The page indices of each full and window leaf `req` still has to fill
    /// to cover `through_token` for queries from `min_q`, without changing
    /// anything: what `grow` allocates and what a demand query prices.
    pub(super) fn grow_holes(
        &self,
        req: &RequestKv,
        through_token: u32,
        min_q: u32,
    ) -> Vec<(LeafId, Vec<u32>)> {
        let page = self.plan.page_size;
        let tp = through_token.min(self.plan.max_seq_len).div_ceil(page);
        let mut need = Vec::new();
        for l in &self.plan.leaves {
            let start = match l.class.kind() {
                LeafKind::Full => 0,
                LeafKind::Window { tokens } => window_start_page(tokens, min_q, page),
                _ => continue,
            };
            let slots = &req.slots[l.id.index()];
            let from = start.max(slots.lo);
            let holes: Vec<u32> = (from..tp)
                .filter(|p| slots.pages.get(*p as usize).is_none_or(|id| id.is_null()))
                .collect();
            need.push((l.id, holes));
        }
        need
    }

    /// Recover a committed private duplicate without replacing its ID: a newer
    /// queued forward may still read that same page through an older LUT.
    fn repair_window_slot(&mut self, req: &mut RequestKv, leaf: LeafId, p: u32) {
        if !self.plan.prefix_caching
            || req.state != ReqState::Active
            || !self.plan.leaf(leaf).class.cacheable()
            || !matches!(self.plan.leaf(leaf).class.kind(), LeafKind::Window { .. })
            || p >= req.commit_lo
            || !req.slots[leaf.index()]
                .published
                .get(p as usize)
                .copied()
                .unwrap_or(false)
        {
            return;
        }
        let Some(&key) = req.keys.get(p as usize) else {
            return;
        };
        let Some(&id) = req.slots[leaf.index()].pages.get(p as usize) else {
            return;
        };
        if key.is_uncommitted() || id.is_null() {
            return;
        }
        let meta = self.pool.meta(leaf, id);
        if meta.node.is_some() || meta.tier.contains(TierBits::LOADING) {
            return;
        }
        if self
            .chain
            .lookup(key)
            .is_some_and(|n| self.chain.node(n).local_page(leaf).is_some())
        {
            return;
        }
        let node = self.ensure_node(req.id, &req.keys, p);
        self.publish_slot(req, leaf, p, node);
    }

    /// Only the unreclaimed window plus the last chunk can remain held.
    fn repair_window_tail(&mut self, req: &mut RequestKv) {
        for i in 0..self.plan.leaves.len() {
            let l = &self.plan.leaves[i];
            if !l.class.cacheable() || !matches!(l.class.kind(), LeafKind::Window { .. }) {
                continue;
            }
            let leaf = l.id;
            let slots = &req.slots[leaf.index()];
            let end = req
                .commit_lo
                .min(u32::try_from(slots.pages.len()).expect("page count"));
            for p in slots.reclaimed..end {
                self.repair_window_slot(req, leaf, p);
            }
        }
    }

    /// Release window slots below `ws(min_q)`: published pages stay in the
    /// cache (`Demoted` unless in an anchor window), others free.
    fn reclaim_windows(&mut self, req: &mut RequestKv, min_q: u32) {
        let page = self.plan.page_size;
        // The window leaves, copied out without a heap allocation: the loop
        // releases pages through `self`.
        let windows: SmallVec<[(LeafId, u32); 8]> = self
            .plan
            .leaves
            .iter()
            .filter_map(|l| match l.class.kind() {
                LeafKind::Window { tokens } => Some((l.id, tokens)),
                _ => None,
            })
            .collect();
        for (l, tokens) in windows {
            let ws = window_start_page(tokens, min_q, page);
            let from = req.slots[l.index()].reclaimed;
            let end = ws.min(u32::try_from(req.slots[l.index()].pages.len()).expect("page count"));
            // Released oldest first, so the FIFO low-value list evicts the
            // oldest slid-out page first.
            for p in from..end {
                let id = req.slots[l.index()].pages[p as usize];
                if id.is_null() {
                    continue;
                }
                self.repair_window_slot(req, l, p);
                let m = self.pool.meta(l, id);
                // An earlier request's checkpoint window stays `Default` when
                // this one slides past it. Where window pages fill huge pages
                // one at a time, only a branch point's window does: a
                // prompt-end window this turn resumed from and moved past
                // serves a resubmission of this turn alone, and keeping it
                // `Default` turn after turn crowds out the prefix cache. A
                // pool with recurrent state keeps only a branch point's window
                // too, whether or not it fills: there a window serves a hit
                // only beside the rung at its end, and this turn's prompt-end
                // rung demotes that rung unless it is a branch point
                // (`demote_dominated`). A replayed window has no branch
                // windows, so it keeps none.
                let kept = if self.fills_window(l)
                    || !self.rec_groups.is_empty()
                    || self.plan.leaf(l).class.replayed_window()
                {
                    m.window_checkpoint && m.window_branch
                } else {
                    m.window_checkpoint
                };
                // An unreachable page stays `Dead` (see `demote_range`).
                if m.node.is_some()
                    && m.bucket != Bucket::Dead
                    && !kept
                    && !self.window_anchor(l, p, req.prompt_len, req.branch_pages)
                {
                    self.pool.meta_mut(l, id).bucket = Bucket::Demoted;
                }
                req.slots[l.index()].pages[p as usize] = LittleId::NULL;
                // A parked dedup drops this slot at its next scan.
                req.dedup_parked = None;
                self.release_or_hold(req, l, id);
            }
            let slots = &mut req.slots[l.index()];
            slots.reclaimed = slots.reclaimed.max(ws);
        }
    }

    /// Pages whose every token is computed: publish them under their chain
    /// keys (full and window leaves) and, if the request is not mid-load,
    /// stage write-through saves. Call after the forward retires.
    pub fn commit(&mut self, id: ReqId, tokens: &[u32], computed: u32) {
        let Some(mut req) = self.reqs.remove(&id) else {
            return;
        };
        // Mirroring follows computation, not publication: a prefix hit's
        // pages are complete before `commit_req` starts at `commit_lo`.
        self.stage_mirrors(&mut req, computed);
        self.commit_req(&mut req, tokens, computed);
        self.reqs.insert(id, req);
    }

    /// The depth `min(computed, tokens)` below which another commit (or a
    /// retire) of `id` changes nothing but the computed depth, which only
    /// grows and which nothing reads back: every keyed page is published, so
    /// the next work is the page past them. 0 (always commit) for a pool with
    /// recurrent rungs to retire, a request that is not active, or one whose
    /// publication stopped at a hole. `u32::MAX` (never commit) for a request
    /// that publishes nothing — prefix caching off — unless it is sparse:
    /// a sparse request still mirrors page by page, so its next commit is the
    /// page boundary past its mirror cursor.
    #[must_use]
    pub fn commit_reach(&self, id: ReqId) -> u32 {
        let Some(req) = self.reqs.get(&id) else {
            return 0;
        };
        if !req.deferred_pages.is_empty()
            || !req.private_pages.is_empty()
            || !self.rec_groups.is_empty()
            || req.state != ReqState::Active
        {
            return 0;
        }
        if !self.plan.prefix_caching {
            return req.sparse.as_ref().map_or(u32::MAX, |state| {
                (state.mirror_lo + 1).saturating_mul(self.plan.page_size)
            });
        }
        let keyed = u32::try_from(req.keys.len()).expect("key count");
        if req.commit_lo < keyed {
            return 0;
        }
        (keyed + 1).saturating_mul(self.plan.page_size)
    }

    pub(super) fn commit_req(&mut self, req: &mut RequestKv, tokens: &[u32], computed: u32) {
        req.computed = req.computed.max(computed);
        if !self.plan.prefix_caching || req.state != ReqState::Active {
            return;
        }
        let page = self.plan.page_size;
        if self.tails_on {
            // The tokens past the last full page, appended as they commit:
            // O(new tokens) per step, reset when a page fills.
            let d = req.computed as usize;
            let lo = d / page as usize * page as usize;
            let have = req.tail_tokens.len();
            if req.tail_lo != lo || lo + have > d {
                req.tail_tokens.clear();
                req.tail_lo = lo;
            }
            let from = req.tail_lo + req.tail_tokens.len();
            if let Some(t) = tokens.get(from..d) {
                req.tail_tokens.extend_from_slice(t);
            }
        }
        let full = (computed / page).min(u32::try_from(tokens.len() / page as usize).unwrap_or(0));
        let have = u32::try_from(req.keys.len()).expect("key count");
        if full > have {
            let parent = req.keys.last().copied().unwrap_or(PageKey::UNCOMMITTED);
            let more = chain_keys(page, tokens, &req.media, full, parent, have);
            req.keys.extend(more);
        }
        let full = full.min(u32::try_from(req.keys.len()).expect("key count"));
        self.repair_private_pages(req);
        if full <= req.commit_lo {
            return;
        }
        let mut done = req.commit_lo;
        for p in req.commit_lo..full {
            // A missing hash stops publication; a later commit retries here.
            if req.keys[p as usize].is_uncommitted() {
                break;
            }
            let node = self.ensure_node(req.id, &req.keys, p);
            for i in 0..self.plan.leaves.len() {
                let l = &self.plan.leaves[i];
                if !matches!(l.class.kind(), LeafKind::Full | LeafKind::Window { .. })
                    || !l.class.cacheable()
                {
                    continue;
                }
                let leaf = l.id;
                // A replayed window publishes only its prompt-end window here,
                // and its generation-end window at release.
                if l.class.replayed_window()
                    && !self.window_anchor(leaf, p, req.prompt_len, req.branch_pages)
                {
                    continue;
                }
                self.publish_slot(req, leaf, p, node);
            }
            self.chain.prune(node);
            done = p + 1;
        }
        req.commit_lo = done;
    }

    /// Declares that the forward stamped for `id` leaves the window leaves'
    /// KV of `tokens` unwritten, as a replay that runs some layers on a row
    /// subset does. An export ships the pages those tokens touch as null
    /// pages. The window leaf must be request-private (`private_pages`) so
    /// that no later prefix hit reads them; the caller keeps that invariant,
    /// and no boot checks it.
    pub fn skip_window_writes(&mut self, id: ReqId, tokens: Range<u32>) {
        let Some(req) = self.reqs.get_mut(&id).filter(|_| !tokens.is_empty()) else {
            return;
        };
        let holes = &mut req.unwritten_windows;
        let at = holes.partition_point(|hole| hole.end < tokens.start);
        let mut merged = tokens;
        while let Some(hole) = holes.get(at).filter(|hole| hole.start <= merged.end) {
            merged = merged.start.min(hole.start)..merged.end.max(hole.end);
            holes.remove(at);
        }
        holes.insert(at, merged);
    }

    /// The token ranges [`Self::skip_window_writes`] recorded for `id`.
    #[must_use]
    pub fn unwritten_window_tokens(&self, id: ReqId) -> &[Range<u32>] {
        self.reqs
            .get(&id)
            .map_or(&[], |req| req.unwritten_windows.as_slice())
    }

    /// Whether page `page` of `leaf` is a window page of `id` that a forward
    /// left unwritten ([`Self::skip_window_writes`]), in whole or in part.
    #[must_use]
    pub fn window_page_unwritten(&self, id: ReqId, leaf: LeafId, page: u32) -> bool {
        matches!(self.plan.leaf(leaf).class.kind(), LeafKind::Window { .. })
            && self
                .reqs
                .get(&id)
                .is_some_and(|req| req.window_page_unwritten(page, self.plan.page_size))
    }

    pub(super) fn record_private_page(&self, req: &mut RequestKv, leaf: LeafId, p: u32) {
        if req.private_pages.is_empty() {
            req.full_repair_epoch = self.full_loss_epoch;
        }
        req.private_pages.push((leaf, p));
        req.dedup_parked = None;
    }

    /// Only duplicate slots can lose their canonical copy while this request
    /// holds its own page. Revisit those slots after an actual Full eviction.
    fn repair_private_pages(&mut self, req: &mut RequestKv) {
        if req.private_pages.is_empty() || req.full_repair_epoch == self.full_loss_epoch {
            return;
        }
        req.full_repair_epoch = self.full_loss_epoch;
        let mut pending = std::mem::take(&mut req.private_pages);
        pending.retain(|&(leaf, p)| {
            let slots = &req.slots[leaf.index()];
            if p >= req.commit_lo || !slots.published.get(p as usize).copied().unwrap_or(false) {
                return false;
            }
            let Some(&id) = slots.pages.get(p as usize) else {
                return false;
            };
            let Some(&key) = req.keys.get(p as usize) else {
                return false;
            };
            if id.is_null() || key.is_uncommitted() || self.pool.meta(leaf, id).node.is_some() {
                return false;
            }
            if let Some(node) = self.chain.lookup(key)
                && self.chain.node(node).local_page(leaf).is_some()
            {
                return true;
            }
            let node = self.ensure_node(req.id, &req.keys, p);
            self.publish_slot(req, leaf, p, node);
            false
        });
        req.private_pages = pending;
    }

    /// Republish held duplicates whose cached originals were evicted. Doing
    /// this once at release avoids rescanning the prefix on each decode page;
    /// hit resolution independently checks every full-leaf ancestor.
    fn repair_full_ancestors(&mut self, req: &mut RequestKv) {
        if !self.plan.prefix_caching || req.state != ReqState::Active {
            return;
        }
        for i in 0..self.plan.leaves.len() {
            let l = &self.plan.leaves[i];
            if l.class.kind() != LeafKind::Full || !l.class.cacheable() {
                continue;
            }
            let leaf = l.id;
            for q in 0..req.commit_lo {
                if req.slots[leaf.index()]
                    .pages
                    .get(q as usize)
                    .is_none_or(|id| id.is_null())
                {
                    continue;
                }
                let n = self.ensure_node(req.id, &req.keys, q);
                if self.chain.node(n).local_page(leaf).is_some() {
                    continue;
                }
                self.publish_slot(req, leaf, q, n);
            }
        }
    }

    /// Find or publish only this page's prefix-hash entry, a new one keyed
    /// for placement by `owner`, the request publishing it.
    pub(super) fn ensure_node(
        &mut self,
        owner: ReqId,
        keys: &[PageKey],
        p: u32,
    ) -> super::prefix_index::NodeIdx {
        let parent = p
            .checked_sub(1)
            .and_then(|q| self.chain.lookup(keys[q as usize]));
        self.chain
            .get_or_insert_under(keys[p as usize], p + 1, parent, owner.0)
    }

    fn retain_window_checkpoint(
        &mut self,
        leaf: LeafId,
        p: u32,
        prompt_len: u32,
        branch: u32,
        node: super::prefix_index::NodeIdx,
    ) {
        if !self.window_anchor(leaf, p, prompt_len, branch) {
            return;
        }
        let Some(id) = self.chain.node(node).local_page(leaf) else {
            return;
        };
        let meta = self.pool.meta(leaf, id);
        if meta.bucket == Bucket::Dead || meta.dead_pending {
            return;
        }
        let cached = meta.state == super::slab::PageState::Evictable;
        let demoted = meta.bucket == Bucket::Demoted;
        if cached && demoted {
            self.pool.requeue(leaf, id, Bucket::Default);
        }
        let wb = self.window_branch_anchor(leaf, p, branch);
        let meta = self.pool.meta_mut(leaf, id);
        meta.window_checkpoint = true;
        meta.window_branch |= wb;
        meta.bucket = Bucket::Default;
    }

    /// Attach the request's page at slot `p` of `leaf` to `node`, unless the
    /// node already has a page for the leaf (the duplicate stays private).
    /// Returns whether the node holds a page for the leaf afterwards.
    fn publish_slot(
        &mut self,
        req: &mut RequestKv,
        leaf: LeafId,
        p: u32,
        node: super::prefix_index::NodeIdx,
    ) -> bool {
        // A window page a forward left partly unwritten
        // (`Engine::skip_window_writes`) never serves a hit.
        if matches!(self.plan.leaf(leaf).class.kind(), LeafKind::Window { .. })
            && req.window_page_unwritten(p, self.plan.page_size)
        {
            return self.chain.node(node).local_page(leaf).is_some();
        }
        let slots = &mut req.slots[leaf.index()];
        let Some(&id) = slots.pages.get(p as usize) else {
            return self.chain.node(node).local_page(leaf).is_some();
        };
        if id.is_null() {
            return self.chain.node(node).local_page(leaf).is_some();
        }
        let handled = slots.published[p as usize];
        slots.published[p as usize] = true;
        self.retain_window_checkpoint(leaf, p, req.prompt_len, req.branch_pages, node);
        if self.pool.meta(leaf, id).node.is_some() {
            return self.chain.node(node).local_page(leaf).is_some();
        }
        if self.chain.node(node).local_page(leaf).is_some() {
            if !handled {
                self.record_private_page(req, leaf, p);
            }
            return true;
        }
        let stamp = self.tick();
        self.chain.attach(node, leaf, id);
        let checkpoint = self.window_anchor(leaf, p, req.prompt_len, req.branch_pages);
        let wb = self.window_branch_anchor(leaf, p, req.branch_pages);
        let bucket = self.cached_bucket(leaf, p, req.prompt_len, req.branch_pages);
        let m = self.pool.meta_mut(leaf, id);
        m.node = Some(node);
        m.bucket = bucket;
        m.window_checkpoint = checkpoint;
        m.window_branch = wb;
        m.stamp = stamp;
        #[cfg(any(test, feature = "testing"))]
        if self.cfg.record_events {
            self.page_log.push(super::PageEvent::Published {
                leaf,
                key: self.chain.node(node).key,
                page_index: p,
                id,
                log_key: self.residency_log_key(node),
            });
        }
        self.stage_write_through(leaf, node, p, id, req.prompt_len);
        true
    }

    /// Retirement is the deduplication boundary. Slots already queued with
    /// private IDs retain those references until their final reader retires.
    /// O(slots in `private_pages`) per retire, except that a scan whose every
    /// slot stayed private because the pool is below its pack floor
    /// ([`Self::dedup_slot`]) parks: the next retires cost O(1) until an
    /// evictable huge page changes, the pool leaves the floor, or the list
    /// changes. Nothing else can unblock those slots.
    pub(super) fn dedup_completed(&mut self, req: &mut RequestKv) {
        let epoch = self.pool.evictable_epoch();
        if req.dedup_parked == Some(epoch) && self.below_pack_floor() {
            return;
        }
        req.dedup_parked = None;
        let mut pending = std::mem::take(&mut req.private_pages);
        let mut parked = true;
        pending.retain(|&(leaf, p)| {
            let Some(&private) = req.slots[leaf.index()].pages.get(p as usize) else {
                return false;
            };
            if private.is_null()
                || p >= req.commit_lo
                || self.pool.meta(leaf, private).node.is_some()
            {
                return false;
            }
            let canonical = self
                .chain
                .lookup(req.keys[p as usize])
                .and_then(|node| self.chain.node(node).local_page(leaf));
            let Some(canonical) = canonical else {
                parked = false;
                return true;
            };
            match self.dedup_slot(req, leaf, p, canonical) {
                Dedup::Claimed => false,
                Dedup::FloorBlocked => true,
                Dedup::Kept => {
                    parked = false;
                    true
                }
            }
        });
        // The epoch from before the scan: a change during it rescans.
        if parked && !pending.is_empty() {
            req.dedup_parked = Some(epoch);
        }
        req.private_pages = pending;
    }

    /// Share immutable completed bytes while preserving LUTs already queued
    /// with the private physical ID.
    fn dedup_slot(
        &mut self,
        req: &mut RequestKv,
        leaf: LeafId,
        p: u32,
        canonical: LittleId,
    ) -> Dedup {
        if self
            .pool
            .meta(leaf, canonical)
            .tier
            .contains(TierBits::LOADING)
        {
            return Dedup::Kept;
        }
        let private = req.slots[leaf.index()].pages[p as usize];
        if private == canonical || self.pool.meta(leaf, private).node.is_some() {
            return Dedup::Kept;
        }
        // Below the pack floor, claiming a cached page of an evictable huge
        // page spends that whole huge page, unpriced by any grant, to save one
        // page: a lone request there then runs dry on another leaf
        // (SDLC-5540). Stay private; a later retire tries again once an
        // evictable huge page changes ([`Self::dedup_completed`]). The slot
        // stays in `private_pages` meanwhile, so `commit_reach` reads 0 and
        // the request commits every step until the dedup lands. Above the
        // floor the claim is worth it: it keeps the cached copy warm.
        if self.below_pack_floor() && self.pool.is_evictable(self.pool.locate(leaf, canonical).0) {
            return Dedup::FloorBlocked;
        }
        let last_reader = req
            .last_stamped_forward
            .filter(|f| req.retired_through.is_none_or(|retired| *f > retired));
        let checkpoint = self.window_anchor(leaf, p, req.prompt_len, req.branch_pages);
        let branch = self.window_branch_anchor(leaf, p, req.branch_pages);
        let restore = self.plan.leaf(leaf).class.kind() == LeafKind::Full
            || self.pool.meta(leaf, canonical).window_checkpoint
            || checkpoint;
        self.claim_page(leaf, canonical);
        if restore {
            let meta = self.pool.meta_mut(leaf, canonical);
            meta.bucket = Bucket::Default;
            meta.dead_pending = false;
            meta.window_checkpoint |= checkpoint;
            meta.window_branch |= branch;
        }
        req.slots[leaf.index()].pages[p as usize] = canonical;
        if let Some(last_reader) = last_reader {
            req.deferred_pages.push((last_reader, leaf, private));
        } else {
            self.release_page(leaf, private);
        }
        Dedup::Claimed
    }

    /// Queue an exact one-page zero, beside [`Self::zero_leaf_pages`]: the
    /// sparse hot region's state page needs one before its first forward.
    pub fn zero_leaf_page(&mut self, leaf: LeafId, page: LittleId) {
        self.pool.take_stale(leaf, page);
        self.queue_op(Op::Zero { leaf, id: page });
    }

    /// Zero the pages `id` holds in `leaf` at slots below `below`. An import
    /// skips the zero its fresh pages would get, since the transfer overwrites
    /// them; the slots of a leaf the transfer leaves unwritten (a drafter's,
    /// or the head below the window it ships) would otherwise read the bytes
    /// their pages held before.
    ///
    /// A published slot, a reused prefix-cache hit, is a shared cached page
    /// and is never zeroed, and neither is any slot below the request's hit:
    /// a reused, peer-copied or tier-loaded page holds the prefix's content.
    /// A zero still queued when its page is freed drops with it
    /// ([`Engine::take_ops`]), so it never reaches the next owner.
    pub fn zero_leaf_pages(&mut self, id: ReqId, leaf: LeafId, below: usize) {
        let Some(req) = self.reqs.get(&id) else {
            return;
        };
        let slots = &req.slots[leaf.index()];
        let hit = (req.hit_pages as usize).min(slots.pages.len());
        let end = below.min(slots.pages.len()).max(hit);
        let held: Vec<LittleId> = slots.pages[hit..end]
            .iter()
            .zip(&slots.published[hit..end])
            .filter(|(p, published)| !p.is_null() && !**published)
            .map(|(p, _)| *p)
            .collect();
        for page in held {
            self.pool.take_stale(leaf, page);
            self.queue_op(Op::Zero { leaf, id: page });
        }
    }

    /// Release (finish, cancel or error): the request stops counting as
    /// seated and its image holds end at once; its pages stay with the
    /// returned lease until it drops. `Finish` publishes a terminal rung when
    /// the live recurrent state sits on a page boundary.
    pub fn release(&mut self, id: ReqId, why: Release) -> Option<LeaseId> {
        let mut req = self.reqs.remove(&id)?;
        self.repair_full_ancestors(&mut req);
        self.repair_window_tail(&mut req);
        if why == Release::Finish {
            self.terminal_rung(&mut req);
            self.apply_past_commit(&mut req);
            self.publish_tail(&mut req);
            self.publish_generation_end(&mut req);
            self.demote_superseded_prompt_end(&req);
        }
        Some(self.detach_request(req, why == Release::Finish))
    }

    /// Demotes the cached pages of each replayed window, on the chain of
    /// `keys`, that a hit of `hit` pages on a `len`-token request passes: the
    /// pages of the window ending at the hit below the ones the request reads
    /// from its prompt end ([`RuleKind::PromptEndWindow`]). No forward of the
    /// request reads them, so they rank as the pages of a window it slid out
    /// of (`reclaim_windows`), and an unclaimed prompt-end window does not
    /// stay `Default` turn after turn. The pass costs O(window pages) per
    /// replayed leaf and admission, never O(pool).
    ///
    /// It runs after the admission's allocations, which can evict a passed
    /// page and prune its entry, so it looks each entry up by key rather than
    /// through a path resolved before them.
    fn demote_passed_windows(&mut self, keys: &[PageKey], hit: u32, len: u32) {
        let page = self.plan.page_size;
        for i in 0..self.rules.len() {
            let rule = self.rules[i];
            let RuleKind::PromptEndWindow { tokens, .. } = rule.kind else {
                continue;
            };
            let passed = hit.saturating_sub(window_pages(tokens, page))
                ..hit::needed_range(rule.kind, hit, len).start;
            for p in passed {
                let Some(n) = keys.get(p as usize).and_then(|k| self.chain.lookup(*k)) else {
                    continue;
                };
                let Some(id) = self.chain.node(n).local_page(rule.leaf) else {
                    continue;
                };
                let m = self.pool.meta(rule.leaf, id);
                if m.bucket != Bucket::Default || m.dead_pending {
                    continue;
                }
                match m.state {
                    super::slab::PageState::Evictable => {
                        self.pool.requeue(rule.leaf, id, Bucket::Demoted);
                    }
                    super::slab::PageState::Active => {
                        self.pool.meta_mut(rule.leaf, id).bucket = Bucket::Demoted;
                    }
                    super::slab::PageState::Pristine => {}
                }
            }
        }
    }

    /// Publishes each replayed window's generation-end window, the window
    /// ending at the request's last committed page: a next turn that resumes
    /// there restores it instead of recomputing it.
    fn publish_generation_end(&mut self, req: &mut RequestKv) {
        let page = self.plan.page_size;
        let end = req.commit_lo;
        for i in 0..self.plan.leaves.len() {
            let l = &self.plan.leaves[i];
            let LeafKind::Window { tokens } = l.class.kind() else {
                continue;
            };
            if !l.class.replayed_window() {
                continue;
            }
            let leaf = l.id;
            for p in end.saturating_sub(window_pages(tokens, page))..end {
                let node = self.ensure_node(req.id, &req.keys, p);
                self.publish_slot(req, leaf, p, node);
            }
        }
    }

    /// Recompute-only preemption: commit every full page into
    /// the prefix cache, then release the rest (a terminal rung is published
    /// when the live state sits on a boundary). Resume is a normal admission.
    pub fn preempt(&mut self, id: ReqId, tokens: &[u32], computed: u32) -> Option<LeaseId> {
        let mut req = self.reqs.remove(&id)?;
        self.commit_req(&mut req, tokens, computed);
        self.publish_generation_end(&mut req);
        self.repair_full_ancestors(&mut req);
        self.repair_window_tail(&mut req);
        self.terminal_rung(&mut req);
        self.stats.preempts += 1;
        Some(self.detach_request(req, false))
    }

    /// Move every reference of `req` into a lease and free its seat.
    /// `finished` is a [`Release::Finish`], whose reply supersedes its
    /// prompt-end rung.
    fn detach_request(&mut self, mut req: RequestKv, finished: bool) -> LeaseId {
        self.stage_release_rungs(&req, finished);
        self.queue_touch(&req);
        let hot_region = self.drop_sparse_state(&mut req);
        if let Some(lid) = req.load.take()
            && let Some(ls) = self.tier.loads.get_mut(&lid)
        {
            ls.orphaned = true;
        }
        // An in-flight peer load keeps its pins and publishes when it lands.
        if let Some(pid) = req.peer_load.take()
            && let Some(pl) = self.peer_loads.get_mut(&pid)
        {
            pl.orphaned = true;
        }
        // The request's image holds end with it: a pending entry nobody
        // else holds leaves the index, and its pages, still referenced
        // below, free when the lease drops; a ready entry's pages cache
        // through their link.
        for &(idx, _, _) in &req.images {
            let unindexed = {
                let entry = self.images.entry_mut(idx);
                entry.holders -= 1;
                !entry.ready && entry.holders == 0
            };
            if unindexed {
                self.images.remove(idx);
            }
        }
        let mut pages = Vec::new();
        req.for_each_ref(|l, id| pages.push((l, id)));
        self.rec_refs(&req, |l, id| pages.push((l, id)));
        // The prompt checkpoint goes with the chain it resumes: the lease
        // releases it at its depth, deepest first.
        pages.extend(self.take_hold(req.id));
        // The hot region left the request with its sparse state, so it
        // joins the lease here: a forward still writing its rows and its
        // state page keeps reading them until the lease drops.
        pages.extend(hot_region);
        self.new_lease(pages)
    }

    /// A lease over a running request's pages without releasing it: an export
    /// lease pins them until it drops.
    ///
    /// `None` while a page of the request awaits its peer copy: an export would
    /// hand out bytes that are not on the device yet.
    pub fn pin_request(&mut self, id: ReqId) -> Option<LeaseId> {
        let req = self.reqs.get(&id)?.clone();
        let mut pages = Vec::new();
        req.for_each_slot_ref(|l, p| pages.push((l, p)));
        self.rec_refs(&req, |l, p| pages.push((l, p)));
        if pages.iter().any(|(l, p)| {
            self.pool
                .meta(*l, *p)
                .tier
                .contains(tier::TierBits::PEER_PENDING)
        }) {
            return None;
        }
        for (l, p) in &pages {
            self.claim_page(*l, *p);
        }
        Some(self.new_lease(pages))
    }
}

fn non_empty(v: &SmallVec<[Option<LittleId>; 2]>) -> Option<SmallVec<[LittleId; 2]>> {
    if v.is_empty() || v.iter().any(Option::is_none) {
        return None;
    }
    Some(v.iter().map(|o| o.expect("checked")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::{
        slab::PageState,
        testing::{Sim, TestSpec, min_huge_pages},
        tests_engine::{prefill_unstamped, prompt, r},
    };

    #[test]
    fn dedup_keeps_queued_private_ids_until_their_last_reader_retires() {
        for window in [false, true] {
            let spec = if window {
                TestSpec::new().window("kv", 128, 1)
            } else {
                TestSpec::new().full("kv", 1)
            };
            let mut sim = Sim::new(&spec, 40);
            let tokens = prompt(991, 4, 0);
            sim.admit(r(1), &tokens, &[], 64).unwrap();
            sim.admit(r(2), &tokens, &[], 64).unwrap();
            sim.prefill(r(1), 64).unwrap();
            let canonical = sim.eng.reqs[&r(1)].slots[0].pages[0];
            let private = sim.eng.reqs[&r(2)].slots[0].pages[0];
            sim.forward_to(r(2), 32).unwrap();
            sim.forward_to(r(2), 64).unwrap();
            sim.retire(r(2));
            assert_eq!(sim.eng.reqs[&r(2)].slots[0].pages[0], canonical);
            assert_eq!(
                sim.eng.pool.meta(LeafId(0), private).state,
                PageState::Active
            );
            assert_eq!(sim.eng.commit_reach(r(2)), 0);
            assert!(!sim.eng.reqs[&r(2)].deferred_pages.is_empty());
            let export = sim.eng.pin_request(r(2)).unwrap();
            assert_eq!(sim.eng.pool.meta(LeafId(0), private).refcnt, 1);
            sim.retire(r(2));
            assert!(sim.eng.reqs[&r(2)].deferred_pages.is_empty());
            assert_eq!(
                sim.eng.pool.meta(LeafId(0), private).state,
                PageState::Pristine
            );
            if window {
                // Move past the shared prefix after its queued private readers
                // retire. Reclaim drops the slot, while the export lease and
                // the other request still retain the canonical page.
                sim.decode(r(2), 96).unwrap();
                sim.decode(r(2), 1).unwrap();
                assert!(sim.eng.reqs[&r(2)].slots[0].pages[0].is_null());
                assert_eq!(sim.eng.pool.meta(LeafId(0), canonical).refcnt, 2);
            }
            sim.eng.drop_lease(export);
            sim.check().unwrap();
        }
    }

    #[test]
    fn synchronous_dedup_shares_full_and_window_pages_and_revives_full() {
        for window in [false, true] {
            let spec = if window {
                TestSpec::new().window("kv", 32, 1)
            } else {
                TestSpec::new().full("kv", 1)
            };
            let mut sim = Sim::new(&spec, 40);
            let tokens = prompt(993, 2, 0);
            sim.admit(r(1), &tokens, &[], 32).unwrap();
            sim.admit(r(2), &tokens, &[], 32).unwrap();
            sim.prefill(r(1), 32).unwrap();
            let canonical = sim.eng.reqs[&r(1)].slots[0].pages[0];
            let private = sim.eng.reqs[&r(2)].slots[0].pages[0];
            if !window {
                let meta = sim.eng.pool.meta_mut(LeafId(0), canonical);
                meta.bucket = Bucket::Dead;
                meta.dead_pending = true;
            }
            sim.prefill(r(2), 32).unwrap();
            assert_eq!(sim.eng.reqs[&r(2)].slots[0].pages[0], canonical);
            assert_eq!(
                sim.eng.pool.meta(LeafId(0), private).state,
                PageState::Pristine
            );
            assert_eq!(
                sim.eng.pool.meta(LeafId(0), canonical).bucket,
                Bucket::Default
            );
            assert!(!sim.eng.pool.meta(LeafId(0), canonical).dead_pending);
            sim.check().unwrap();
        }
    }

    #[test]
    fn cancellation_leases_deferred_private_readers() {
        for window in [false, true] {
            let spec = if window {
                TestSpec::new().window("kv", 128, 1)
            } else {
                TestSpec::new().full("kv", 1)
            };
            let mut sim = Sim::new(&spec, 40);
            let tokens = prompt(994, 4, 0);
            sim.admit(r(1), &tokens, &[], 64).unwrap();
            sim.admit(r(2), &tokens, &[], 64).unwrap();
            sim.prefill(r(1), 64).unwrap();
            let private = sim.eng.reqs[&r(2)].slots[0].pages[0];
            sim.forward_to(r(2), 32).unwrap();
            sim.forward_to(r(2), 64).unwrap();
            sim.retire(r(2));
            let lease = sim.eng.release(r(2), Release::Cancel).unwrap();
            assert_eq!(
                sim.eng.pool.meta(LeafId(0), private).state,
                PageState::Active
            );
            sim.eng.drop_lease(lease);
            assert_eq!(
                sim.eng.pool.meta(LeafId(0), private).state,
                PageState::Pristine
            );
            sim.check().unwrap();
        }
    }

    #[test]
    fn cached_dedup_retains_private_ids_for_queued_readers_and_export_pins() {
        for export in [false, true] {
            let mut sim = Sim::new(&TestSpec::new().full("kv", 1), 40);
            let tokens = prompt(995, 4, 0);
            sim.admit(r(1), &tokens, &[], 64).unwrap();
            sim.admit(r(2), &tokens, &[], 64).unwrap();
            sim.prefill(r(1), 64).unwrap();
            let canonical = sim.eng.reqs[&r(1)].slots[0].pages[0];
            let private = sim.eng.reqs[&r(2)].slots[0].pages[0];
            sim.release(r(1), Release::Finish);
            sim.drop_all_leases();
            let pin = export.then(|| sim.eng.pin_request(r(2)).unwrap());
            sim.forward_to(r(2), 32).unwrap();
            sim.forward_to(r(2), 64).unwrap();
            sim.retire(r(2));
            assert_eq!(sim.eng.reqs[&r(2)].slots[0].pages[0], canonical);
            assert_eq!(
                sim.eng.pool.meta(LeafId(0), private).state,
                PageState::Active
            );
            sim.retire(r(2));
            if let Some(pin) = pin {
                assert_eq!(sim.eng.reqs[&r(2)].slots[0].pages[0], canonical);
                assert_eq!(
                    sim.eng.pool.meta(LeafId(0), private).state,
                    PageState::Active
                );
                sim.eng.drop_lease(pin);
            } else {
                assert_eq!(sim.eng.reqs[&r(2)].slots[0].pages[0], canonical);
                assert_eq!(
                    sim.eng.pool.meta(LeafId(0), private).state,
                    PageState::Pristine
                );
            }
            sim.check().unwrap();
        }
    }

    /// Below the pack floor, a cached canonical page in an evictable huge
    /// page is not claimed: that would spend a whole shared huge page,
    /// unpriced, to save one page (SDLC-5540). The slot stays private and the
    /// huge page evictable. A roomier pool still claims it.
    #[test]
    fn dedup_leaves_an_evictable_huge_page_alone_below_the_pack_floor() {
        let spec = TestSpec::new().full("kv", 1);
        for (huge_pages, claims) in [(min_huge_pages(&spec), false), (40, true)] {
            let mut sim = Sim::new(&spec, huge_pages);
            let tokens = prompt(997, 4, 0);
            sim.admit(r(1), &tokens, &[], 64).unwrap();
            sim.admit(r(2), &tokens, &[], 64).unwrap();
            sim.prefill(r(1), 64).unwrap();
            let canonical = sim.eng.reqs[&r(1)].slots[0].pages[0];
            let private = sim.eng.reqs[&r(2)].slots[0].pages[0];
            sim.release(r(1), Release::Finish);
            sim.drop_all_leases();
            let h = sim.eng.pool.locate(LeafId(0), canonical).0;
            assert!(sim.eng.pool.is_evictable(h), "{huge_pages} huge pages");
            sim.forward_to(r(2), 32).unwrap();
            sim.forward_to(r(2), 64).unwrap();
            sim.retire(r(2));
            let want = if claims { canonical } else { private };
            assert_eq!(
                sim.eng.reqs[&r(2)].slots[0].pages[0],
                want,
                "{huge_pages} huge pages"
            );
            assert_eq!(
                sim.eng.pool.is_evictable(h),
                !claims,
                "{huge_pages} huge pages"
            );
            sim.check().unwrap();
        }
    }

    /// A retire dedup that left every slot floor-blocked parks: the next
    /// retire reads no slot until an evictable huge page changes. Then it
    /// claims the canonical page, and the private one waits for the forward
    /// still in flight.
    #[test]
    fn floor_blocked_dedup_parks_until_an_evictable_huge_page_changes() {
        let spec = TestSpec::new().full("kv", 1);
        let mut sim = Sim::new(&spec, min_huge_pages(&spec));
        let tokens = prompt(997, 4, 0);
        sim.admit(r(1), &tokens, &[], 64).unwrap();
        sim.admit(r(2), &tokens, &[], 64).unwrap();
        sim.prefill(r(1), 64).unwrap();
        let canonical = sim.eng.reqs[&r(1)].slots[0].pages[0];
        let private = sim.eng.reqs[&r(2)].slots[0].pages[0];
        sim.release(r(1), Release::Finish);
        sim.drop_all_leases();
        assert!(sim.eng.below_pack_floor());
        sim.forward_to(r(2), 32).unwrap();
        sim.forward_to(r(2), 64).unwrap();
        sim.retire(r(2));
        let parked = sim.eng.reqs[&r(2)].dedup_parked;
        assert_eq!(parked, Some(sim.eng.pool.evictable_epoch()));
        assert_eq!(sim.eng.reqs[&r(2)].slots[0].pages[0], private);

        let mut req = sim.eng.reqs.remove(&r(2)).unwrap();
        let before = crate::pool::slab::meta_reads();
        sim.eng.dedup_completed(&mut req);
        assert_eq!(crate::pool::slab::meta_reads(), before, "parked scan");
        assert_eq!(req.slots[0].pages[0], private);

        // Another reference makes the canonical's huge page active.
        sim.eng.claim_page(LeafId(0), canonical);
        assert_ne!(sim.eng.pool.evictable_epoch(), parked.unwrap());
        sim.eng.dedup_completed(&mut req);
        assert_eq!(req.slots[0].pages[0], canonical);
        // The rescan ran: slots whose canonical copy sits in another
        // evictable huge page park again, at the new epoch.
        assert_ne!(req.dedup_parked, parked);
        assert!(
            req.deferred_pages
                .iter()
                .any(|&(_, l, id)| l == LeafId(0) && id == private),
            "the private page waits for its last reader"
        );
        sim.eng.reqs.insert(r(2), req);
        sim.eng.release_page(LeafId(0), canonical);
        sim.retire_all(r(2));
        sim.check().unwrap();
    }

    #[test]
    fn pending_loading_canonical_keeps_retirement_callbacks_enabled() {
        let mut sim = Sim::new(&TestSpec::new().full("kv", 1), 40);
        let tokens = prompt(996, 2, 0);
        sim.admit(r(1), &tokens, &[], 32).unwrap();
        sim.admit(r(2), &tokens, &[], 32).unwrap();
        sim.prefill(r(1), 32).unwrap();
        let canonical = sim.eng.reqs[&r(1)].slots[0].pages[0];
        let private = sim.eng.reqs[&r(2)].slots[0].pages[0];
        sim.eng
            .pool
            .add_pin(LeafId(0), canonical, TierBits::LOADING);
        sim.prefill(r(2), 32).unwrap();
        assert_eq!(sim.eng.reqs[&r(2)].slots[0].pages[0], private);
        assert!(sim.eng.reqs[&r(2)].deferred_pages.is_empty());
        assert_eq!(sim.eng.commit_reach(r(2)), 0);
        sim.eng
            .pool
            .remove_pin(LeafId(0), canonical, TierBits::LOADING, 0);
        sim.decode(r(2), 1).unwrap();
        assert_eq!(sim.eng.reqs[&r(2)].slots[0].pages[0], canonical);
        assert!(sim.eng.reqs[&r(2)].private_pages.is_empty());
        assert!(sim.eng.commit_reach(r(2)) > 32);
        sim.check().unwrap();
    }

    #[test]
    fn unstamped_commit_preserves_private_physical_ids() {
        let mut sim = Sim::new(&TestSpec::new().full("kv", 1), 40);
        let tokens = prompt(992, 2, 0);
        sim.admit(r(1), &tokens, &[], 32).unwrap();
        sim.admit(r(2), &tokens, &[], 32).unwrap();
        let private = sim.eng.reqs[&r(2)].slots[0].pages[0];
        prefill_unstamped(&mut sim, r(1), 32);
        prefill_unstamped(&mut sim, r(2), 32);
        assert_eq!(sim.eng.reqs[&r(2)].slots[0].pages[0], private);
        assert!(sim.eng.reqs[&r(2)].deferred_pages.is_empty());
        sim.check().unwrap();
    }

    #[test]
    fn window_reclaim_evicts_oldest_slid_out_pages_before_recent_tails() {
        let spec = TestSpec::new().window("window", 32, 1).max_seq_len(128);
        // Four pages are taken by hand below, past the one-request floor.
        let mut engine = spec.engine(crate::pool::testing::min_huge_pages(&spec) + 2);
        let window = LeafId(0);
        let owner = r(1);
        let keys: Vec<_> = (1u64..=3).map(PageKey::from).collect();
        let mut req = RequestKv::new(owner, 128, &[], keys.clone(), 1, 0);
        let mut slid_out = Vec::new();
        for (index, key) in keys.into_iter().enumerate() {
            let depth = u32::try_from(index + 1).expect("three pages");
            let id = engine.pool.alloc_pristine(window).unwrap();
            let node = engine.chain.get_or_insert(key, depth);
            engine.chain.attach(node, window, id);
            engine.pool.meta_mut(window, id).node = Some(node);
            req.slots[0].set(depth - 1, id, true);
            slid_out.push(id);
        }
        req.commit_lo = 3;
        req.computed = 48;
        let checkpoint = engine.pool.alloc_pristine(window).unwrap();
        let node = engine.chain.get_or_insert(PageKey::from(10u64), 10);
        engine.chain.attach(node, window, checkpoint);
        let meta = engine.pool.meta_mut(window, checkpoint);
        meta.node = Some(node);
        meta.window_checkpoint = true;
        engine.pool.decref(window, checkpoint, 1);

        engine.reclaim_windows(&mut req, 80);
        assert_eq!(req.slots[0].reclaimed, 3);
        assert!(req.slots[0].pages.iter().all(|id| id.is_null()));
        for id in &slid_out {
            assert_eq!(engine.pool.meta(window, *id).bucket, Bucket::Demoted);
        }
        // Remove fresh-capacity choices so allocations exercise cache pressure.
        while engine.pool.pristine_count() > 0 {
            engine.pool.alloc_pristine(window).unwrap();
        }
        for expected in slid_out {
            let mut grant = Grant {
                budget: [1].into_iter().collect(),
                ..Grant::default()
            };
            assert_eq!(engine.alloc_granted(window, &mut grant).unwrap(), expected);
            assert_eq!(
                engine.pool.meta(window, checkpoint).state,
                PageState::Evictable
            );
        }
    }

    #[test]
    fn private_pages_candidates_stay_bounded_when_a_suffix_is_rolled_back() {
        let mut sim = Sim::new(&TestSpec::new().full("kv", 1), 40);
        let tokens = prompt(77, 6, 1);
        sim.admit(r(1), &tokens, &[], 112).unwrap();
        sim.admit(r(2), &tokens, &[], 112).unwrap();
        prefill_unstamped(&mut sim, r(1), 112);
        prefill_unstamped(&mut sim, r(2), 112);
        let mut req = sim.eng.reqs.remove(&r(2)).unwrap();
        assert_eq!(req.private_pages.len(), 6);
        let ids = req.slots[0].pages.clone();
        let refs: Vec<_> = ids
            .iter()
            .map(|id| sim.eng.pool.meta(LeafId(0), *id).refcnt)
            .collect();
        req.truncate_private_pages(2);
        for _ in 0..128 {
            for p in 2..6 {
                sim.eng.record_private_page(&mut req, LeafId(0), p);
            }
            assert_eq!(req.private_pages.len(), 6);
            req.truncate_private_pages(2);
            assert_eq!(req.private_pages.len(), 2);
            assert_eq!(req.slots[0].pages, ids);
        }
        for (id, refs) in ids.iter().zip(refs) {
            let meta = sim.eng.pool.meta(LeafId(0), *id);
            assert_eq!(meta.state, PageState::Active);
            assert_eq!(meta.refcnt, refs);
        }
        sim.eng.reqs.insert(r(2), req);
        sim.check().unwrap();
    }
}
