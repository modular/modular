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
//! Tier (dKV) planning state machine.
//!
//! The pool never does IO. The adapter asks [`Engine::tier_query`] what is
//! worth looking up, runs one batched lookup per leaf against its
//! `LeafTier`, and hands the answer back as a [`TierPresence`]: per-page
//! presence masks, never depths. Admission reruns the joint fixed point over
//! `local OR present` (`hit`), allocates landing pages for what must be
//! loaded, and returns a [`LoadPlan`]. Everything after that is reported back
//! by id: [`Engine::load_done`], [`Engine::save_done`], [`Engine::tier_tick`].
//!
//! Invariants kept here: a page being filled is pinned (`LOADING`) and
//! unpublished until it lands (cordon, deferred publish); a load that does not
//! fully land keeps the joint depth of what landed, and the cordon deadline, or
//! the backend dooming the load, rolls the request back to its surviving local
//! depth; a load stays tracked until its handle is terminal, even if its
//! request is cancelled or rolled back; a pinned page is never evicted or
//! retyped, so in-flight transfers drain before a page is reused; every fault
//! degrades to a miss.

use std::sync::Arc;

use page_hash::PageKey;

use super::{
    peer::PeerPresence,
    spec::{LeafId, LeafMask, LittleId, ReqId},
};

/// Eviction saves staged per leaf per step: the budget
/// [`Engine::save_before_evict`] spends, and the per-tick drain a dkv-sim parity
/// fixture records so the two cannot drift.
pub const SAVE_BUDGET_PER_LEAF: usize = 8;

/// Tier state per page. `SAVING` and `LOADING` pin; `SAVED` lowers eviction
/// cost and keeps the pages below an evicted anchor live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TierBits(u16);

impl TierBits {
    pub const NONE: TierBits = TierBits(0);
    pub const SAVING: TierBits = TierBits(1);
    pub const SAVED: TierBits = TierBits(2);
    pub const LOADING: TierBits = TierBits(4);
    pub const FAILED: TierBits = TierBits(8);
    /// The bytes came from the tier (a load this node's tier served, or an
    /// import whose exporter had restored or could not vouch for them): never
    /// offloaded again, across local reuse and later exports. A landed load
    /// also sets `SAVED`; an import does not, as this replica's tier may not
    /// hold it.
    pub const RESTORED: TierBits = TierBits(16);
    /// A peer copy into this page is queued or enqueued but its fence has not
    /// completed: the page is pinned, so it is never evicted, saved, exported
    /// or offered to another replica until the fence completes (the copy has
    /// executed on the device).
    pub const PEER_PENDING: TierBits = TierBits(32);
    /// The bytes came from a DP peer replica: never eviction-saved (the peer or
    /// the tier already holds them).
    pub const FROM_PEER: TierBits = TierBits(64);
    /// A peer replica's queued or enqueued copy reads this page and its fence
    /// has not completed. The pin ends when the fence completes, not at the
    /// enqueue: the driver's cross-stream events order only the writes
    /// enqueued after the copy, so a write enqueued before it (a zero or a
    /// landing on a recycled page), or one on a stream that does not wait on
    /// the compute stream (a dKV load under overlap, a NIXL import), could
    /// overwrite the bytes the copy has yet to read.
    pub const PEER_READ: TierBits = TierBits(128);
    /// A device-to-host copy of this page into the sparse-offload host mirror
    /// is queued or running: the page is pinned, so it is never evicted or
    /// retyped before the copy has read it.
    pub const MIRRORING: TierBits = TierBits(256);
    /// A landed load's bytes came from a remote dKV instance (a hinted peer
    /// node), not from this node's tier, which therefore does not hold them.
    /// Set instead of `SAVED` and `RESTORED`, so the page is written back to
    /// this node's tier as it publishes. An export still reports it restored.
    /// Unrelated to `FROM_PEER`, which marks a DP replica's copy.
    pub const REMOTE: TierBits = TierBits(512);
    /// Compaction copies a held page into this private page, and the copy
    /// has not yet executed on the device ([`super::compact`]). The page is
    /// pinned, unpublished and in no request slot until the copy lands; then
    /// the moved page's holders and entry switch to it.
    pub const MOVE_PENDING: TierBits = TierBits(1024);
    /// A compaction copy reads this page. Pinned from the move until every
    /// forward that may still read it through an older lookup table has
    /// retired, so no writer of any kind (compute stream or not) recycles it
    /// and its huge page cannot park or be retyped while it may be read.
    pub const MOVE_SOURCE: TierBits = TierBits(2048);
    /// A rung that a [`RungSaves::PromptAndDeepestGenerated`] tier waits for
    /// release to take: never eviction-saved. Release saves a held-back rung
    /// that is still its request's deepest, or its prompt-end one unless
    /// superseded.
    pub const HELD_BACK: TierBits = TierBits(4096);
    /// A page of an exact-end tail, on every leaf: its key hangs off the
    /// tail slot, which no lookup asks a tier for, so it is never
    /// eviction-saved.
    pub const NEVER_ASKED: TierBits = TierBits(8192);

    #[must_use]
    pub fn contains(self, other: TierBits) -> bool {
        self.0 & other.0 == other.0 && other.0 != 0
    }

    #[must_use]
    pub fn with(self, other: TierBits) -> TierBits {
        TierBits(self.0 | other.0)
    }

    #[must_use]
    pub fn without(self, other: TierBits) -> TierBits {
        TierBits(self.0 & !other.0)
    }
}

/// Per-page presence masks from one lookup round: `masks[p]` has bit `l` when
/// the tier holds leaf `l`'s page for chain page index `p`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TierPresence {
    pub masks: Vec<LeafMask>,
}

impl TierPresence {
    #[must_use]
    pub fn present(&self, leaf: LeafId, page: u32) -> bool {
        self.masks
            .get(page as usize)
            .is_some_and(|m| m & leaf.bit() != 0)
    }

    pub fn set(&mut self, leaf: LeafId, page: u32) {
        let p = page as usize;
        if self.masks.len() <= p {
            self.masks.resize(p + 1, 0);
        }
        self.masks[p] |= leaf.bit();
    }

    /// This answer to `query` with the pages `peer` holds withheld, as a
    /// second lookup over the asks without them would answer: `None` when
    /// the peer holds every page asked, as such a lookup is never made.
    #[must_use]
    pub fn withheld(&self, query: &TierQuery, peer: &PeerPresence) -> Option<TierPresence> {
        let mut out = TierPresence::default();
        let mut asked = false;
        for ask in &query.asks {
            for &p in ask.pages.iter().filter(|p| !peer.present(ask.leaf, **p)) {
                asked = true;
                if self.present(ask.leaf, p) {
                    out.set(ask.leaf, p);
                }
            }
        }
        asked.then_some(out)
    }

    /// Reconcile the answers of several stages (pipeline parallelism): a leaf
    /// page is present only if every stage holds it.
    #[must_use]
    pub fn all_of(stages: &[TierPresence]) -> TierPresence {
        let n = stages.iter().map(|s| s.masks.len()).max().unwrap_or(0);
        let masks = (0..n)
            .map(|p| {
                stages
                    .iter()
                    .fold(!0u64, |m, s| m & s.masks.get(p).copied().unwrap_or(0))
            })
            .collect();
        TierPresence { masks }
    }
}

/// One leaf's lookup ask: chain page indices worth asking about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeafAsk {
    pub leaf: LeafId,
    pub pages: Vec<u32>,
}

/// What a lookup round should ask for one request: full leaves the whole chain,
/// window leaves their pages, recurrent leaves the depths that can hold a rung,
/// minus what is already local.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TierQuery {
    /// The sequence's chained page keys, shared with the request that holds
    /// them: they may run past the pages asked.
    pub keys: Arc<[PageKey]>,
    pub asks: Vec<LeafAsk>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LoadId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SaveId(pub u64);

/// One page to load into `dst` (a pinned, unpublished landing page).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadItem {
    pub leaf: LeafId,
    pub key: PageKey,
    pub page_index: u32,
    pub dst: LittleId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadPlan {
    pub id: LoadId,
    pub req: ReqId,
    pub items: Vec<LoadItem>,
}

/// One page to save from `src` (pinned `SAVING` until `save_done`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SaveItem {
    pub id: SaveId,
    pub leaf: LeafId,
    pub key: PageKey,
    pub page_index: u32,
    pub src: LittleId,
    /// The key of the page before this one in its chain, `None` at the root:
    /// a save whose parent's write-back has not landed waits for it.
    pub parent: Option<PageKey>,
    /// The page holds a remote instance's bytes ([`TierBits::REMOTE`]), so
    /// this save is its write-back, which the saves past it wait for.
    pub writeback: bool,
    /// Keeps one key's blocks together in the tier: the id of the request
    /// that first published the page, from its prefix entry.
    pub placement_key: u64,
}

/// A released request's recency touch (CLIN-1893): the keys of every
/// published page it held, root first per leaf. It is handed out only once the
/// saves it waited on have registered, since a save's register carries its own
/// recency over the run it stores: the last word on the sequence is the touch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TouchItem {
    pub req: ReqId,
    pub leaves: Vec<(LeafId, Vec<PageKey>)>,
}

/// How a load ended, as its backend reported it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadOutcome {
    pub ok: bool,
    /// Unless `ok`: per leaf, how many of its leading items landed. A leaf left
    /// out landed none.
    pub landed: Vec<(LeafId, u32)>,
    /// Per leaf, the landing pages a remote dKV instance filled rather than
    /// this node's tier.
    pub remote: Vec<(LeafId, Vec<LittleId>)>,
}

/// Decisions the pool reports back to the scheduler through `take_events`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// The request's loads landed; its pages are published.
    LoadLanded { req: ReqId },
    /// A load did not fully land or hit the cordon deadline: the request
    /// settled at the depth it kept, its surviving local depth or the joint
    /// depth a short load landed, and must recompute from `cached_tokens`.
    LoadFailed { req: ReqId, cached_tokens: u32 },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_bits_compose() {
        let b = TierBits::NONE.with(TierBits::SAVING).with(TierBits::SAVED);
        assert!(b.contains(TierBits::SAVING) && b.contains(TierBits::SAVED));
        let b = b.without(TierBits::SAVING);
        assert!(!b.contains(TierBits::SAVING) && b.contains(TierBits::SAVED));
        assert!(!TierBits::NONE.contains(TierBits::NONE));
        let p = TierBits::NONE
            .with(TierBits::PEER_PENDING)
            .with(TierBits::FROM_PEER);
        assert!(p.contains(TierBits::PEER_PENDING) && p.contains(TierBits::FROM_PEER));
        let p = p.without(TierBits::PEER_PENDING);
        assert!(!p.contains(TierBits::PEER_PENDING) && p.contains(TierBits::FROM_PEER));
    }

    /// The one answer with a peer's pages withheld: only the pages the peer
    /// lacks are kept, present or not, and a peer that holds every page asked
    /// leaves no answer at all.
    #[test]
    fn withheld_keeps_only_the_pages_the_peer_lacks() {
        use super::super::peer::{PeerPage, PeerPresence};
        let (kv, pad) = (LeafId(0), LeafId(1));
        let query = TierQuery {
            keys: Arc::from([]),
            asks: vec![
                LeafAsk {
                    leaf: kv,
                    pages: vec![0, 1, 2],
                },
                LeafAsk {
                    leaf: pad,
                    pages: vec![1, 2],
                },
            ],
        };
        // The tier holds kv 0..3 and pad 2.
        let mut all = TierPresence::default();
        for p in 0..3 {
            all.set(kv, p);
        }
        all.set(pad, 2);
        let src = PeerPage {
            replica: 1,
            id: LittleId(7),
        };
        // The peer holds kv 0, 1 and pad 1: kv 2 and pad 2 stay asked, both
        // present; kv 0, 1 are withheld though present.
        let mut peer = PeerPresence::default();
        peer.set(kv, 0, src);
        peer.set(kv, 1, src);
        peer.set(pad, 1, src);
        let w = all.withheld(&query, &peer).expect("pages stay asked");
        assert!(w.present(kv, 2) && w.present(pad, 2));
        assert!(!w.present(kv, 0) && !w.present(kv, 1) && !w.present(pad, 1));
        // A page the peer lacks and the tier lacks stays asked, absent.
        all.masks[2] = 0;
        let w = all
            .withheld(&query, &peer)
            .expect("kv 2 and pad 2 stay asked");
        assert!(!w.present(kv, 2) && !w.present(pad, 2) && !w.present(pad, 1));
        // The peer holds every page asked: no answer.
        peer.set(kv, 2, src);
        peer.set(pad, 2, src);
        assert_eq!(all.withheld(&query, &peer), None);
        // Nothing asked: nothing answered either.
        let empty = TierQuery::default();
        assert_eq!(all.withheld(&empty, &PeerPresence::default()), None);
    }

    #[test]
    fn presence_reconciles_across_stages_by_and() {
        let mut a = TierPresence::default();
        a.set(LeafId(0), 0);
        a.set(LeafId(0), 1);
        a.set(LeafId(1), 1);
        let mut b = TierPresence::default();
        b.set(LeafId(0), 0);
        b.set(LeafId(1), 1);
        let both = TierPresence::all_of(&[a, b]);
        assert!(both.present(LeafId(0), 0));
        assert!(!both.present(LeafId(0), 1));
        assert!(both.present(LeafId(1), 1));
    }
}

// ---- Engine-side tier state -------------------------------------------------

use std::collections::{BTreeMap, BTreeSet, HashSet};

/// A posted load, tracked until its handle is terminal.
#[derive(Debug, Clone)]
pub(super) struct LoadState {
    pub id: LoadId,
    pub req: ReqId,
    pub items: Vec<LoadItem>,
    /// The request's chain keys, so an orphaned load can still publish.
    pub keys: Vec<PageKey>,
    /// `L`: the local joint hit the request falls back to.
    pub local_pages: u32,
    /// `T`: the joint hit including the tier.
    pub target_pages: u32,
    pub posted_at: u64,
    /// The request was released while the load was in flight.
    pub orphaned: bool,
    /// The cordon deadline or a doom rolled the request back, and counted the
    /// failure.
    pub timed_out: bool,
    /// The backend doomed the load, so nothing it lands is kept.
    pub doomed: bool,
}

/// Which of a hybrid model's rungs a tier takes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum RungSaves {
    /// None: the tier is never asked for, saved or loaded a rung, so a
    /// hybrid's joint hit reaches only as deep as a device-resident rung.
    #[default]
    None,
    /// Every published rung, as it publishes. The host tier: a rung is an
    /// ordinary page of the pool it mirrors, so it costs what a KV page does.
    Every,
    /// The prompt's rungs as they publish, except a prompt-end rung that is
    /// neither a ladder anchor nor a branch point. At release, the request's
    /// deepest rung in generated tokens, which is what a next turn resumes
    /// from, and that prompt-end rung unless a finished reply superseded it.
    /// dKV: one rung can take the room of about a hundred KV pages or more,
    /// so a generated rung that only its own request's deeper one replaces
    /// is never sent. A ladder rung below the prompt end still writes
    /// through, though the prompt-end rung demotes it on the device.
    PromptAndDeepestGenerated,
}

impl RungSaves {
    /// Whether the tier holds any rung.
    #[must_use]
    pub fn holds(self) -> bool {
        self != Self::None
    }
}

#[derive(Debug, Default, Clone)]
pub(super) struct TierState {
    pub attached: bool,
    pub healthy: bool,
    /// Which rungs the attached tier takes
    /// ([`LeafTier::rung_saves`](crate::LeafTier::rung_saves)), read once
    /// at attachment.
    pub rungs: RungSaves,
    /// `Some`: a lookup asks only for these, each leaf's pages saved since
    /// attachment ([`Engine::set_tier_asks_saved_only`]); `None`: every
    /// page is asked. Per leaf, so a recurrent leaf is asked only at the
    /// depths a rung was saved. Reset to `None` past [`SAVED_KEYS_CAP`].
    pub saved_keys: Option<HashSet<(LeafId, PageKey)>>,
    pub loads: BTreeMap<LoadId, LoadState>,
    pub saves: BTreeMap<SaveId, SaveItem>,
    pub outbox: Vec<SaveItem>,
    /// Touches waiting for the saves of their request's pages to land.
    pub touches: Vec<(TouchItem, BTreeSet<SaveId>)>,
    pub touch_outbox: Vec<TouchItem>,
    pub next_load: u64,
    pub next_save: u64,
    /// The adapter's clock, fed by `tier_tick`.
    pub now: u64,
}

/// Saved keys remembered before a lookup asks for every page again: about
/// 130 MB of keys, past what a tier holds before it evicts.
const SAVED_KEYS_CAP: usize = 1 << 22;

impl TierState {
    /// Saves may be staged: a tier is attached and its breaker is closed.
    pub(super) fn can_save(&self) -> bool {
        self.attached && self.healthy
    }

    /// Whether a lookup may skip `leaf`'s page at `key`: the tier is asked
    /// only for saved pages and this one was never saved.
    fn never_saved(&self, leaf: LeafId, key: PageKey) -> bool {
        self.saved_keys
            .as_ref()
            .is_some_and(|keys| !keys.contains(&(leaf, key)))
    }

    fn record_saved(&mut self, leaf: LeafId, key: PageKey) {
        if let Some(keys) = &mut self.saved_keys {
            if keys.len() >= SAVED_KEYS_CAP {
                self.saved_keys = None;
            } else {
                keys.insert((leaf, key));
            }
        }
    }
}

// ---- Engine tier operations ---------------------------------------------------

use super::{
    Engine,
    evict::Bucket,
    hit::{RuleKind, joint_hit, needed_range},
    prefix_index::NodeIdx,
    recurrent::RungKind,
    request::{ReqState, RequestKv},
    spec::LeafKind,
};

impl Engine {
    /// Attach or detach a tier: `attached` with a closed breaker (`healthy`)
    /// allows saves; an open breaker means every lookup is a miss and no
    /// save is staged.
    pub fn set_tier(&mut self, attached: bool, healthy: bool) {
        self.tier.attached = attached;
        self.tier.healthy = healthy;
    }

    /// Which rungs the attached tier takes. Set from
    /// [`LeafTier::rung_saves`](crate::LeafTier::rung_saves) when the
    /// tier is attached; a tier that takes none never hears about a rung.
    pub fn set_tier_rung_saves(&mut self, rungs: RungSaves) {
        self.tier.rungs = rungs;
    }

    /// Which rungs the attached tier takes.
    #[must_use]
    pub fn tier_rung_saves(&self) -> RungSaves {
        self.tier.rungs
    }

    /// Whether a lookup asks the tier only for pages this pool saved to it.
    /// For a tier this pool alone fills, such as a pipeline's in-process host
    /// tier, a page never saved is never held, so a prompt the device already
    /// covers asks for nothing and skips the lookup round. A shared tier
    /// (dKV, which other engines fill) keeps asking for every page.
    pub fn set_tier_asks_saved_only(&mut self, only: bool) {
        self.tier.saved_keys = only.then(HashSet::new);
    }

    /// What one lookup round should ask for the `len`-token sequence whose
    /// chained page keys are `keys`, the pages already on the device withheld.
    #[must_use]
    pub fn tier_query(&self, keys: &Arc<[PageKey]>, len: usize) -> TierQuery {
        let cap = self.hit_cap_of(keys, len) as usize;
        let path = self.chain.path(&keys[..cap]);
        self.tier_query_on(keys, len, Some(&path))
    }

    /// [`tier_query`](Self::tier_query) over every chain page, the ones on
    /// the device too: for a lookup made ahead of an admission, by which
    /// time a page on the device now may have been evicted.
    #[must_use]
    pub fn tier_query_whole(&self, keys: &Arc<[PageKey]>, len: usize) -> TierQuery {
        self.tier_query_on(keys, len, None)
    }

    /// The query of [`tier_query`](Self::tier_query) when `device` holds the
    /// chain entries of the pages a hit may cover, which a page on the device
    /// is withheld by; with `device` `None`, of
    /// [`tier_query_whole`](Self::tier_query_whole).
    #[must_use]
    pub fn tier_query_on(
        &self,
        keys: &Arc<[PageKey]>,
        len: usize,
        device: Option<&[Option<NodeIdx>]>,
    ) -> TierQuery {
        self.tier_query_rules(keys, len, device, false)
    }

    /// [`tier_query`](Self::tier_query) for a disaggregated import whose
    /// imported tokens (all but the prompt's last) are the `len`-token
    /// sequence keyed `keys`: the pages its hit may cover, of the paged
    /// leaves alone (`Engine::hit_rules`). The transfer writes the recurrent
    /// leaves' live rows, so no rung is asked for.
    #[must_use]
    pub fn import_tier_query(&self, keys: &Arc<[PageKey]>, len: usize) -> TierQuery {
        let cap = self.hit_cap_of(keys, len) as usize;
        let path = self.chain.path(&keys[..cap]);
        self.tier_query_rules(keys, len, Some(&path), true)
    }

    /// [`tier_query_on`](Self::tier_query_on) under the hit rules of an
    /// admission: a disaggregated import's with `import`, else the pool's.
    fn tier_query_rules(
        &self,
        keys: &Arc<[PageKey]>,
        len: usize,
        device: Option<&[Option<NodeIdx>]>,
        import: bool,
    ) -> TierQuery {
        if !self.tier.attached {
            return TierQuery::default();
        }
        let cap = self.hit_cap_of(keys, len);
        let mut asks = Vec::new();
        for rule in self.hit_rules(import) {
            let pages: Vec<u32> = match rule.kind {
                // No tier holds a drafter's window (`LeafClass::tiered`).
                RuleKind::Always | RuleKind::PromptEndWindow { .. } => continue,
                // A tier that holds no recurrent state is never asked for a
                // rung, so a hybrid's joint hit reaches only as deep as a
                // device-resident rung.
                RuleKind::Recurrent if !self.tier.rungs.holds() => continue,
                // Every chain depth can hold a rung (a decode boundary or the
                // terminal rung), so asking only this prompt's `rung_due`
                // depths would miss the previous turn's state. A page counts
                // as device-held only outside the connector-only mode, so
                // there every chain page is asked, device-resident ones too.
                RuleKind::Recurrent | RuleKind::Full | RuleKind::Window { .. } => (0..cap)
                    .filter(|p| {
                        device.is_none_or(|path| !self.counts_as_device_hit(path, rule.leaf, *p))
                    })
                    .filter(|p| !self.tier.never_saved(rule.leaf, keys[*p as usize]))
                    .collect(),
            };
            if !pages.is_empty() {
                asks.push(LeafAsk {
                    leaf: rule.leaf,
                    pages,
                });
            }
        }
        TierQuery {
            keys: Arc::clone(keys),
            asks,
        }
    }

    /// Write-through at commit: every full page, the window pages of anchor
    /// windows (`window_anchor`, for a request of `prompt_len` tokens) and
    /// every published rung, both coupled pages; never scratch. A rung reaches
    /// only a tier that holds recurrent state, and one the tier waits for
    /// release to take never comes here (`Engine::rung_waits_for_release`).
    pub(super) fn stage_write_through(
        &mut self,
        leaf: LeafId,
        node: NodeIdx,
        p: u32,
        id: LittleId,
        prompt_len: u32,
    ) {
        if !self.tier.can_save() {
            return;
        }
        let l = self.plan.leaf(leaf);
        if !l.class.tiered() {
            return;
        }
        match l.class.kind() {
            LeafKind::Window { .. } => {
                if !self.window_anchor(leaf, p, prompt_len, 0) {
                    return;
                }
            }
            LeafKind::Recurrent if !self.tier.rungs.holds() => return,
            LeafKind::Full | LeafKind::Recurrent => {}
            // Content-keyed rows are invisible to a tier, like a scratch page.
            LeafKind::Scratch | LeafKind::Embedding => return,
        }
        self.stage_save(leaf, node, p, id);
    }

    /// The rungs a [`RungSaves::PromptAndDeepestGenerated`] tier waited for,
    /// saved as `req` leaves: its deepest rung in generated tokens, which a
    /// next turn of the conversation resumes from, and its prompt-end rung
    /// unless superseded. A `finished` reply's deepest rung supersedes it
    /// unless its entry has since become a branch point, and so does a rung
    /// `Engine::demote_superseded_prompt_end` demoted. Every other generated
    /// rung is superseded, and a rung evicted since it published leaves
    /// nothing to save. Runs before the release touch, so the touch waits for
    /// the saves.
    pub(super) fn stage_release_rungs(&mut self, req: &RequestKv, finished: bool) {
        if !self.tier.can_save() || self.tier.rungs != RungSaves::PromptAndDeepestGenerated {
            return;
        }
        let first = self.first_generated_depth(req.prompt_len);
        let prompt_end = self.prompt_end_pages(req.prompt_len).max(1)..first;
        let mut stage = Vec::new();
        for (g, rec) in req.rec.iter().enumerate() {
            let deepest = rec.deepest_published_pages;
            let generated = if deepest >= first {
                self.held_rung_pages(req, g, deepest)
            } else {
                Vec::new()
            };
            let superseded = finished && !generated.is_empty();
            for depth in prompt_end.clone() {
                let pages = self.held_rung_pages(req, g, depth);
                if let Some(&(_, node, _, _)) = pages.first()
                    && superseded
                    && !self.is_branch_point(req, node, depth)
                {
                    continue;
                }
                stage.extend(pages);
            }
            stage.extend(generated);
        }
        for (leaf, node, p, id) in stage {
            self.stage_save(leaf, node, p, id);
        }
    }

    /// The pages of group `g`'s rung at `depth` pages along `req`'s chain
    /// that the tier held back and still wants.
    fn held_rung_pages(
        &self,
        req: &RequestKv,
        g: usize,
        depth: u32,
    ) -> Vec<(LeafId, NodeIdx, u32, LittleId)> {
        let Some(node) = req
            .keys
            .get(depth as usize - 1)
            .and_then(|k| self.chain.lookup(*k))
        else {
            return Vec::new();
        };
        self.rec_groups[g]
            .iter()
            .filter_map(|leaf| {
                let id = self.chain.node(node).local_page(*leaf)?;
                (self.plan.leaf(*leaf).class.cacheable() && self.held_rung_still_wanted(*leaf, id))
                    .then_some((*leaf, node, depth - 1, id))
            })
            .collect()
    }

    /// Whether rung page `id` is one the tier waited for and still wants:
    /// held back, not saved yet, and not demoted as superseded.
    fn held_rung_still_wanted(&self, leaf: LeafId, id: LittleId) -> bool {
        let m = self.pool.meta(leaf, id);
        m.tier.contains(TierBits::HELD_BACK)
            && !m.tier.contains(TierBits::SAVED)
            && m.bucket != Bucket::Demoted
    }

    /// Pin the page for a save and queue it for the adapter, unless it is
    /// already saving or came from the tier. A page a remote instance filled
    /// is saved as a write-back.
    pub(super) fn stage_save(&mut self, leaf: LeafId, node: NodeIdx, p: u32, id: LittleId) -> bool {
        let writeback = self.pool.meta(leaf, id).tier.contains(TierBits::REMOTE);
        self.stage_save_as(leaf, node, p, id, writeback)
    }

    /// [`stage_save`](Self::stage_save), as a write-back if `writeback`: the
    /// saves past it in its chain wait for it.
    fn stage_save_as(
        &mut self,
        leaf: LeafId,
        node: NodeIdx,
        p: u32,
        id: LittleId,
        writeback: bool,
    ) -> bool {
        let tier = self.pool.meta(leaf, id).tier;
        // A peer-copied page is held by its source replica or the tier, and
        // one whose copy has not executed holds nothing worth saving yet.
        if tier.contains(TierBits::SAVING)
            || tier.contains(TierBits::RESTORED)
            || tier.contains(TierBits::FROM_PEER)
            || tier.contains(TierBits::PEER_PENDING)
        {
            return false;
        }
        if writeback {
            self.stats.peer_writeback_blocks += 1;
        }
        let entry = self.chain.node(node);
        let (key, placement_key) = (entry.key, entry.placement_key);
        let parent = self.chain.parent(node).map(|n| self.chain.node(n).key);
        let sid = SaveId(self.tier.next_save);
        self.tier.next_save += 1;
        self.pool.add_pin(leaf, id, TierBits::SAVING);
        let item = SaveItem {
            id: sid,
            leaf,
            key,
            page_index: p,
            src: id,
            parent,
            writeback,
            placement_key,
        };
        self.tier.saves.insert(sid, item);
        self.tier.outbox.push(item);
        self.tier.record_saved(leaf, key);
        self.stats.saves_posted += 1;
        true
    }

    /// The step's save-before-evict pass: the only place a scheduler step's
    /// pass is decided, and the budget it spends. `UnifiedKvCache::flush_saves`
    /// runs it from the scheduler prologue on each step, and again from the
    /// park and teardown drains; the dkv-sim parity driver replays this same
    /// call, so a gate here or a change to the budget is visible to the parity
    /// test. Whether production calls it is not: the driver models this
    /// decision, not `flush_saves`'s call graph. A gate on when or whether the
    /// pass runs belongs inside this function, where both see it. Returns the
    /// number of saves staged.
    pub fn save_before_evict(&mut self) -> usize {
        self.stage_eviction_saves(SAVE_BUDGET_PER_LEAF)
    }

    /// Save-before-evict, done ahead of eviction: pin up to `budget` of the
    /// next victims per leaf that are valuable (`Default` bucket), not yet
    /// saved and not failed, and queue them for the tier. Doing it as its own
    /// pass keeps `can_satisfy` exact: an allocation never pins the pages it is
    /// about to count on. Returns the number of saves staged.
    ///
    /// The budgeted primitive: callers modelling a scheduler step go through
    /// [`Engine::save_before_evict`], which is the step's own decision.
    ///
    /// Call contract: once per scheduler step, **before** the admission pass;
    /// never while the head request is alone and stuck (it would pin exactly
    /// the victims the head needs). The pinned pages are transient supply
    /// (3.13 rule 3).
    pub fn stage_eviction_saves(&mut self, budget: usize) -> usize {
        if !self.tier.can_save() {
            return 0;
        }
        let mut staged = 0;
        for leaf in self.plan.leaf_ids().collect::<Vec<_>>() {
            let l = self.plan.leaf(leaf);
            if !l.class.tiered()
                || (l.class.kind() == LeafKind::Recurrent && !self.tier.rungs.holds())
            {
                continue;
            }
            // The separate eligible list excludes low-value, saved and failed
            // pages, so staging work is bounded by the budget.
            let victims: Vec<LittleId> = self.pool.saveable(leaf).take(budget).collect();
            for id in victims {
                let Some(node) = self.pool.meta(leaf, id).node else {
                    continue;
                };
                let p = self.chain.node(node).depth - 1;
                if self.stage_save(leaf, node, p, id) {
                    staged += 1;
                }
            }
        }
        staged
    }

    /// Saves staged since the last call; the caller posts them to the tier.
    pub fn take_saves(&mut self) -> Vec<SaveItem> {
        std::mem::take(&mut self.tier.outbox)
    }

    /// A save reached a terminal state. On success the page is marked saved
    /// (cheaper to evict, keeps descendants live); either way the pin is
    /// released.
    pub fn save_done(&mut self, id: SaveId, ok: bool) {
        let Some(item) = self.tier.saves.remove(&id) else {
            return;
        };
        let (leaf, src) = (item.leaf, item.src);
        let m = self.pool.meta_mut(leaf, src);
        let flag = if ok {
            TierBits::SAVED
        } else {
            TierBits::FAILED
        };
        m.tier = m.tier.with(flag);
        self.unpin(leaf, src, TierBits::SAVING);
        for (_, waits) in &mut self.tier.touches {
            waits.remove(&id);
        }
        let (ready, waiting) = std::mem::take(&mut self.tier.touches)
            .into_iter()
            .partition(|(_, waits)| waits.is_empty());
        self.tier.touches = waiting;
        self.tier
            .touch_outbox
            .extend(ready.into_iter().map(|(t, _)| t));
    }

    /// Queue `req`'s touch as it is released: every chain key it knows, cache
    /// hits and new pages alike, for each paged cacheable leaf, and for a
    /// recurrent leaf only when the tier holds its rungs (a tier ignores the
    /// keys it does not hold; see [`rung_touch_keys`](Self::rung_touch_keys)
    /// for dKV), held until the in-flight saves of those keys land. Queued
    /// even when empty, so the backend drops the sources it recorded for
    /// `req`.
    pub(super) fn queue_touch(&mut self, req: &RequestKv) {
        if !self.tier.attached {
            return;
        }
        let keys: Vec<PageKey> = req
            .keys
            .iter()
            .copied()
            .filter(|k| !k.is_uncommitted())
            .collect();
        let leaves: Vec<(LeafId, Vec<PageKey>)> = if keys.is_empty() {
            Vec::new()
        } else {
            self.plan
                .leaves
                .iter()
                .filter_map(|l| match l.class.kind() {
                    LeafKind::Full | LeafKind::Window { .. } if l.class.tiered() => {
                        Some((l.id, keys.clone()))
                    }
                    // A recurrent leaf is touched only by a tier that holds
                    // its rungs; the keys it does not hold are ignored.
                    LeafKind::Recurrent => match self.tier.rungs {
                        RungSaves::None => None,
                        RungSaves::Every => Some((l.id, keys.clone())),
                        RungSaves::PromptAndDeepestGenerated => {
                            Some((l.id, self.rung_touch_keys(req, l.id)))
                                .filter(|(_, keys)| !keys.is_empty())
                        }
                    },
                    _ => None,
                })
                .collect()
        };
        let used: HashSet<(LeafId, PageKey)> = leaves
            .iter()
            .flat_map(|(leaf, keys)| keys.iter().map(|k| (*leaf, *k)))
            .collect();
        let waits: BTreeSet<SaveId> = self
            .tier
            .saves
            .iter()
            .filter(|(_, s)| used.contains(&(s.leaf, s.key)))
            .map(|(id, _)| *id)
            .collect();
        let touch = TouchItem {
            req: req.id,
            leaves,
        };
        if waits.is_empty() {
            self.tier.touch_outbox.push(touch);
        } else {
            self.tier.touches.push((touch, waits));
        }
    }

    /// The rung keys a release touches on recurrent leaf `leaf` when the tier
    /// takes [`RungSaves::PromptAndDeepestGenerated`]: the rung `req` started
    /// from and the rungs past it that the tier holds or is saving. An earlier
    /// turn's rungs below the hit are left to age out. Touching the whole
    /// chain would keep every superseded rung of a conversation warm, and
    /// since dKV walks a recurrent group's keys deepest first, the shallowest
    /// would end up most recent and the newest rung would age out first.
    fn rung_touch_keys(&self, req: &RequestKv, leaf: LeafId) -> Vec<PageKey> {
        let hit = req.hit_pages as usize;
        req.keys
            .iter()
            .enumerate()
            .skip(hit.saturating_sub(1))
            .filter(|(_, k)| !k.is_uncommitted())
            .filter(|&(i, k)| i + 1 == hit || self.rung_in_tier(leaf, *k))
            .map(|(_, k)| *k)
            .collect()
    }

    /// Whether `leaf` has a rung at chain key `key` that the tier holds or is
    /// saving.
    fn rung_in_tier(&self, leaf: LeafId, key: PageKey) -> bool {
        self.chain
            .lookup(key)
            .and_then(|node| self.chain.node(node).local_page(leaf))
            .is_some_and(|id| {
                let tier = self.pool.meta(leaf, id).tier;
                tier.contains(TierBits::SAVED) || tier.contains(TierBits::SAVING)
            })
    }

    /// Touches ready to send since the last call.
    pub fn take_touches(&mut self) -> Vec<TouchItem> {
        std::mem::take(&mut self.tier.touch_outbox)
    }

    /// A load reached a terminal state: on success its pages publish (deferred
    /// publish) and the request becomes `Active`; on failure the request rolls
    /// back to its surviving local depth and the scheduler is told to recompute
    /// from there.
    pub fn load_done(&mut self, id: LoadId, ok: bool) {
        self.load_finished(
            id,
            LoadOutcome {
                ok,
                ..LoadOutcome::default()
            },
        );
    }

    /// [`load_done`](Self::load_done) with the leading run each leaf landed: a
    /// load that did not fully land keeps the joint depth of what did, and
    /// the scheduler recomputes from there. A page a remote instance filled
    /// is written back to this node's tier as it publishes.
    pub fn load_finished(&mut self, id: LoadId, outcome: LoadOutcome) {
        let LoadOutcome { ok, landed, remote } = outcome;
        let Some(ls) = self.tier.loads.remove(&id) else {
            return;
        };
        let remote: HashSet<(LeafId, LittleId)> = remote
            .into_iter()
            .flat_map(|(leaf, ids)| ids.into_iter().map(move |id| (leaf, id)))
            .collect();
        // A doomed transfer's bytes are not trusted, whatever it reports.
        let (ok, landed) = if ls.doomed {
            (false, Vec::new())
        } else {
            (ok, landed)
        };
        let landed = if ok {
            Vec::new()
        } else {
            landed_items(&ls.items, &landed)
        };
        if ls.orphaned {
            // The request is gone; its pages sit in a lease. Landed content is
            // still valid, so publish it for the next request.
            let publish = if ok { &ls.items } else { &landed };
            let mut scan = PublishScan::with_remote(remote);
            for it in &self.landing_order(publish) {
                self.publish_landed(ls.req, &ls.keys, None, it, &mut scan);
            }
            if ok || !landed.is_empty() {
                // Its touch went out at release, before the backend recorded
                // this load's sources: an empty one drops them.
                self.tier.touch_outbox.push(TouchItem {
                    req: ls.req,
                    leaves: Vec::new(),
                });
            }
            for it in &ls.items {
                self.unpin(it.leaf, it.dst, TierBits::LOADING);
            }
            if !ok && landed.is_empty() && !ls.timed_out {
                self.stats.load_failures += 1;
            }
            return;
        }
        let Some(mut req) = self.reqs.remove(&ls.req) else {
            return;
        };
        debug_assert_eq!(req.state, ReqState::Loading);
        let page = self.plan.page_size;
        if ok {
            let mut scan = PublishScan::with_remote(remote);
            for it in &self.landing_order(&ls.items) {
                self.publish_landed(ls.req, &ls.keys, Some(&mut req), it, &mut scan);
            }
            for it in &ls.items {
                self.unpin(it.leaf, it.dst, TierBits::LOADING);
            }
            for g in 0..self.rec_groups.len() {
                if let Some(fb) = req.rec[g].fallback.take() {
                    let group = self.rec_groups[g].clone();
                    for (leaf, p) in group.iter().zip(fb) {
                        self.release_page(*leaf, p);
                    }
                }
                // An import's live rows hold the state at its imported depth,
                // which its transfer writes: the load moved paged leaves only.
                if !req.rec[g].landing {
                    req.rec[g].depth_tokens = ls.target_pages * page;
                    req.rec[g].retired_tokens = ls.target_pages * page;
                }
                req.rec[g].last_rung_pages = ls.target_pages;
            }
            req.state = ReqState::Active;
            req.load = None;
            for g in 0..self.rec_groups.len() {
                self.emit_restore(&mut req, g);
            }
            self.events.push(Event::LoadLanded { req: ls.req });
        } else {
            let k = self.landed_depth(&req, &ls, &landed);
            if k > ls.local_pages {
                self.stats.loads_short += 1;
            } else {
                self.stats.load_failures += 1;
            }
            let kept = self.settle_load(&mut req, &ls, k, false, PublishScan::with_remote(remote));
            debug_assert!(kept <= landed.len(), "only landed items are kept");
            self.stats.landed_pages_dropped += landed.len().saturating_sub(kept) as u64;
            self.events.push(Event::LoadFailed {
                req: ls.req,
                cached_tokens: k * page,
            });
        }
        self.reqs.insert(ls.req, req);
    }

    /// The depth `K` a load that did not fully land settles at, `P <= K <= T`:
    /// the joint hit over the pages the request holds, less the landing pages
    /// that did not land. A hybrid's request holds a rung only at `T` and `P`,
    /// so it keeps `P`.
    fn landed_depth(&self, req: &RequestKv, ls: &LoadState, landed: &[LoadItem]) -> u32 {
        if !self.rec_groups.is_empty() {
            return ls.local_pages;
        }
        let landed: HashSet<(LeafId, u32)> =
            landed.iter().map(|it| (it.leaf, it.page_index)).collect();
        let unlanded: HashSet<(LeafId, u32)> = ls
            .items
            .iter()
            .map(|it| (it.leaf, it.page_index))
            .filter(|at| !landed.contains(at))
            .collect();
        let resident = |leaf: LeafId, p: u32| {
            req.slots
                .get(leaf.index())
                .and_then(|s| s.pages.get(p as usize))
                .is_some_and(|id| !id.is_null())
                && !unlanded.contains(&(leaf, p))
        };
        joint_hit(&self.rules, ls.target_pages, req.prompt_len, &resident)
            .clamp(ls.local_pages, ls.target_pages)
    }

    /// Landing items, full leaves first: a window or rung page publishes only
    /// once the full leaves' pages under it are resident.
    fn landing_order(&self, items: &[LoadItem]) -> Vec<LoadItem> {
        let mut v = items.to_vec();
        v.sort_by_key(|it| u8::from(self.plan.leaf(it.leaf).class.kind() != LeafKind::Full));
        v
    }

    /// Publish one landed page under its key (deferred publish): a duplicate
    /// (someone published the same page meanwhile) stays private.
    fn publish_landed(
        &mut self,
        owner: ReqId,
        keys: &[PageKey],
        req: Option<&mut RequestKv>,
        it: &LoadItem,
        scan: &mut PublishScan,
    ) {
        // The pages a landed page's key promises must be there: its ancestors in
        // this leaf (full leaves), or the full leaves' pages through its depth.
        // An orphaned load may land after its ancestors were evicted; the page
        // then stays private and frees with its pin.
        let kind = self.plan.leaf(it.leaf).class.kind();
        let remote = scan.remote.contains(&(it.leaf, it.dst));
        let ok = if kind == LeafKind::Full {
            let proved = scan.full_mut(it.leaf);
            while *proved < it.page_index
                && keys
                    .get(*proved as usize)
                    .and_then(|k| self.chain.lookup(*k))
                    .is_some_and(|n| self.chain.node(n).local_page(it.leaf).is_some())
            {
                *proved += 1;
            }
            *proved >= it.page_index
        } else {
            let depth = it.page_index + 1;
            if scan.paired < depth {
                scan.paired = self.paired_prefix(keys, scan.paired, depth);
            }
            scan.paired >= depth
        };
        if !ok {
            // Nothing else holds these bytes here, so this node's tier never
            // gets them.
            if remote {
                self.stats.peer_writeback_blocks_dropped += 1;
            }
            return;
        }
        let node = self.ensure_node(owner, keys, it.page_index);
        // A landed rung is restored from even when it stays private as a
        // duplicate of a resident one: it carries its kind either way.
        if matches!(kind, LeafKind::Recurrent) {
            self.pool.meta_mut(it.leaf, it.dst).rung_kind = Some(RungKind::Loaded);
        }
        if self.chain.node(node).local_page(it.leaf).is_none() {
            let stamp = self.tick();
            self.chain.attach(node, it.leaf, it.dst);
            let m = self.pool.meta_mut(it.leaf, it.dst);
            m.node = Some(node);
            m.bucket = Bucket::Default;
            m.window_checkpoint = matches!(kind, LeafKind::Window { .. });
            m.window_branch = m.window_checkpoint;
            m.stamp = stamp;
            m.tier = if remote {
                m.tier.with(TierBits::REMOTE)
            } else {
                m.tier.with(TierBits::SAVED).with(TierBits::RESTORED)
            };
            #[cfg(any(test, feature = "testing"))]
            if self.cfg.record_events {
                self.page_log.push(super::PageEvent::Published {
                    leaf: it.leaf,
                    key: it.key,
                    page_index: it.page_index,
                    id: it.dst,
                    log_key: self.residency_log_key(node),
                });
            }
            // Written back now, so the save goes out with the first pages the
            // request computes past it, or ahead of them. A breaker open now
            // leaves the page unsaved for save-before-evict.
            if remote && self.tier.can_save() {
                self.stage_save(it.leaf, node, it.page_index, it.dst);
            }
        } else if remote {
            self.write_back_twin(node, it);
        }
        if let Some(r) = req
            && let Some(s) = r.slots.get_mut(it.leaf.index())
            && let Some(f) = s.published.get_mut(it.page_index as usize)
        {
            let handled = *f;
            *f = true;
            if !handled
                && matches!(kind, LeafKind::Full | LeafKind::Window { .. })
                && self.pool.meta(it.leaf, it.dst).node.is_none()
            {
                self.record_private_page(r, it.leaf, it.page_index);
            }
        }
    }

    /// A page a remote instance filled that landed under a key another page
    /// published first. That twin holds the same bytes, so it is written back
    /// in the landed page's place, unless this node's tier holds it or will.
    fn write_back_twin(&mut self, node: NodeIdx, it: &LoadItem) {
        let Some(twin) = self.chain.node(node).local_page(it.leaf) else {
            return;
        };
        let bits = self.pool.meta(it.leaf, twin).tier;
        // Saved here or by the replica it was copied from, or restored from
        // a tier: an import this node's tier may lack, but never saves.
        let held = [
            TierBits::SAVED,
            TierBits::SAVING,
            TierBits::FROM_PEER,
            TierBits::PEER_PENDING,
            TierBits::RESTORED,
        ]
        .into_iter()
        .any(|b| bits.contains(b));
        // A breaker open now leaves the twin unsaved for save-before-evict,
        // as it leaves every page computed past it.
        if held
            || !self.tier.can_save()
            || !self.stage_save_as(it.leaf, node, it.page_index, twin, true)
        {
            self.stats.peer_writeback_blocks_evicted += 1;
        }
    }

    /// Settle a load that did not fully land at depth `k` (`P <= k <= T`, `P`
    /// for a hybrid): the items under `k` publish through `scan`, every other
    /// page past `P` is released, and the request resumes from `k`. Returns
    /// how many items it kept. With `keep_pins` (the cordon deadline, `k ==
    /// P`: the transfer may still be running) the landing pages stay pinned so
    /// nothing reuses them before the load's handle is terminal
    /// (drain-before-free).
    fn settle_load(
        &mut self,
        req: &mut RequestKv,
        ls: &LoadState,
        k: u32,
        keep_pins: bool,
        mut scan: PublishScan,
    ) -> usize {
        debug_assert!(ls.local_pages <= k && k <= ls.target_pages);
        debug_assert!(k == ls.local_pages || (self.rec_groups.is_empty() && !keep_pins));
        let page = self.plan.page_size;
        // No item lies under `P`, so only a deeper `k` keeps any.
        let kept: Vec<LoadItem> = if k > ls.local_pages {
            ls.items
                .iter()
                .filter(|it| {
                    self.rules.iter().any(|r| {
                        r.leaf == it.leaf
                            && needed_range(r.kind, k, req.prompt_len).contains(&it.page_index)
                    })
                })
                .copied()
                .collect()
        } else {
            Vec::new()
        };
        for it in &self.landing_order(&kept) {
            self.publish_landed(ls.req, &ls.keys, Some(req), it, &mut scan);
        }
        for it in &ls.items {
            if !keep_pins {
                self.unpin(it.leaf, it.dst, TierBits::LOADING);
            }
        }
        for rule in self.rules.clone() {
            if rule.kind == RuleKind::Always
                && k < ls.target_pages
                && let LeafKind::Window { tokens } = self.plan.leaf(rule.leaf).class.kind()
            {
                // A window rebuilt on a hit loaded nothing. The recompute starts
                // a window below `k`, so grow fills, and the window later
                // reclaims, the pages from there.
                let floor = (k * page).saturating_sub(tokens) / page;
                let slots = &mut req.slots[rule.leaf.index()];
                slots.lo = slots.lo.min(floor);
                slots.reclaimed = slots.reclaimed.min(floor);
                continue;
            }
            if matches!(rule.kind, RuleKind::Always | RuleKind::Recurrent) {
                continue;
            }
            let nt = needed_range(rule.kind, ls.target_pages, req.prompt_len);
            let nk = needed_range(rule.kind, k, req.prompt_len);
            for p in nt {
                if nk.contains(&p) {
                    continue;
                }
                let slots = &mut req.slots[rule.leaf.index()];
                let Some(id) = slots.pages.get(p as usize).copied() else {
                    continue;
                };
                if id.is_null() {
                    continue;
                }
                slots.pages[p as usize] = LittleId::NULL;
                slots.published[p as usize] = false;
                self.release_page(rule.leaf, id);
            }
            let slots = &mut req.slots[rule.leaf.index()];
            slots.lo = slots.lo.min(k);
        }
        for g in 0..self.rec_groups.len() {
            let group = self.rec_groups[g].clone();
            if let Some(rf) = req.rec[g].restore_from.take() {
                for (leaf, p) in group.iter().zip(rf) {
                    self.release_page(*leaf, p);
                }
            }
            req.rec[g].restore_from = req.rec[g].fallback.take();
            // An import's live rows stay at its imported depth (see
            // `load_finished`).
            if !req.rec[g].landing {
                req.rec[g].depth_tokens = ls.local_pages * page;
                req.rec[g].retired_tokens = ls.local_pages * page;
            }
            req.rec[g].inflight.clear();
            req.rec[g].last_rung_pages = ls.local_pages;
        }
        req.truncate_private_pages(k);
        req.commit_lo = k;
        req.computed = k * page;
        req.hit_pages = k;
        req.state = ReqState::Active;
        req.load = None;
        for g in 0..self.rec_groups.len() {
            self.emit_restore(req, g);
        }
        kept.len()
    }

    /// Advance the tier clock and force-fail loads past the cordon deadline.
    pub fn tier_tick(&mut self, now: u64) {
        self.tier.now = now;
        let late: Vec<LoadId> = self
            .tier
            .loads
            .values()
            .filter(|l| !l.orphaned && now.saturating_sub(l.posted_at) >= super::LOAD_DEADLINE)
            .map(|l| l.id)
            .collect();
        for id in late {
            self.load_timeout(id);
        }
    }

    /// The tier doomed a load, as reported by
    /// [`LeafTier::take_doomed`](crate::LeafTier::take_doomed). It will not land usefully but may
    /// still write its landing pages, so the request rolls back at once as at
    /// the cordon deadline, and the load drains as an orphan that keeps
    /// nothing.
    pub fn load_doomed(&mut self, id: LoadId) {
        let Some(ls) = self.tier.loads.get_mut(&id) else {
            return;
        };
        ls.doomed = true;
        if !ls.orphaned {
            self.load_timeout(id);
        }
    }

    /// The cordon deadline passed or the load was doomed. The request rolls
    /// back to its surviving local depth and recomputes, but the load stays
    /// tracked, with its landing pages pinned, until the backend reports its
    /// handle terminal (then `load_done` drains it as an orphan).
    fn load_timeout(&mut self, id: LoadId) {
        let Some(ls) = self.tier.loads.get(&id).cloned() else {
            return;
        };
        let Some(mut req) = self.reqs.remove(&ls.req) else {
            return;
        };
        let page = self.plan.page_size;
        self.stats.load_failures += 1;
        // At the local depth it keeps no landing page, so it publishes nothing
        // a remote instance filled; the orphaned load publishes those, with
        // their remote ids, once it lands.
        self.settle_load(&mut req, &ls, ls.local_pages, true, PublishScan::default());
        if let Some(l) = self.tier.loads.get_mut(&id) {
            l.orphaned = true;
            l.timed_out = true;
        }
        self.events.push(Event::LoadFailed {
            req: ls.req,
            cached_tokens: ls.local_pages * page,
        });
        self.reqs.insert(ls.req, req);
    }

    /// Loads and saves still in flight (the retain-until-terminal set).
    #[must_use]
    pub fn tier_in_flight(&self) -> (usize, usize) {
        (self.tier.loads.len(), self.tier.saves.len())
    }
}

/// The items of a load that landed: each leaf's first `landed` items, in plan
/// order. Admission lists a leaf's items in page order, so they are a leading
/// run of that leaf's pages.
fn landed_items(items: &[LoadItem], landed: &[(LeafId, u32)]) -> Vec<LoadItem> {
    debug_assert!(
        items.iter().enumerate().all(|(i, it)| items[..i]
            .iter()
            .all(|e| e.leaf != it.leaf || e.page_index < it.page_index)),
        "a leaf's load items ascend in page order"
    );
    let mut left: Vec<(LeafId, u32)> = landed.to_vec();
    let mut out = Vec::new();
    for it in items {
        if let Some((_, n)) = left.iter_mut().find(|(l, n)| *l == it.leaf && *n > 0) {
            *n -= 1;
            out.push(*it);
        }
    }
    out
}

/// What one load's publish pass has already proved resident, so each landed
/// page checks only the chain pages past what the pass proved before it.
///
/// Publishing only adds pages, so a proved prefix stays proved for the whole
/// pass.
#[derive(Default)]
struct PublishScan {
    /// Per `Full` leaf, by leaf index: chain pages `0..n` hold a page of it.
    full: Vec<u32>,
    /// Chain pages `0..n` hold a page of every cached `Full` leaf.
    paired: u32,
    /// The landing pages a remote instance filled.
    remote: HashSet<(LeafId, LittleId)>,
}

impl PublishScan {
    fn with_remote(remote: HashSet<(LeafId, LittleId)>) -> Self {
        Self {
            remote,
            ..Self::default()
        }
    }

    fn full_mut(&mut self, leaf: LeafId) -> &mut u32 {
        if self.full.len() <= leaf.index() {
            self.full.resize(leaf.index() + 1, 0);
        }
        &mut self.full[leaf.index()]
    }
}
