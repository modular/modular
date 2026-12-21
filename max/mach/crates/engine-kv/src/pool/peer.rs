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
//! Cross-DP-replica prefix hits: the pool's half of the peer copy.
//!
//! The adapter owns every replica's engine, so a replica that lacks a prefix
//! page a peer holds can have it copied GPU to GPU instead of recomputed. The
//! pool never sees another engine: the adapter probes the peers
//! ([`Engine::resident_pages`]) and hands the answer to `admit` as a
//! [`PeerPresence`]. This module holds what `admit` and the adapter need to
//! keep such a copy safe:
//!
//! - a destination page is a request page claimed at admission, queued as an
//!   [`Op::PeerCopy`], and published at once (the copy is ordered before every
//!   reader of the page on its own device). It carries
//!   [`TierBits::PEER_PENDING`], a pin, until the copy has executed on the
//!   device ([`Engine::peer_copies_done`], on a completed fence): the page is
//!   never evicted, saved, exported or offered to another replica before;
//! - the source page carries [`TierBits::PEER_READ`] for the same span
//!   ([`Engine::pin_peer_read`]), so no writer of any kind (compute stream or
//!   not) can recycle it while the copy may still read it.

use std::collections::BTreeMap;

use page_hash::PageKey;

use super::{
    Engine,
    evict::Bucket,
    hit::RuleKind,
    ops::Op,
    prefix_index::NodeIdx,
    recurrent::RungKind,
    spec::{LeafId, LeafKind, LittleId, ReqId},
    tier::{TierBits, TierPresence},
};

/// One page a peer replica holds: which replica and the little id there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerPage {
    pub replica: u32,
    pub id: LittleId,
}

/// Per chain page and leaf, the peer page the adapter chose as the source of a
/// copy (one holder per page: the adapter spreads reads across holders).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PeerPresence {
    /// `pages[p][leaf]`.
    pages: Vec<Vec<Option<PeerPage>>>,
}

impl PeerPresence {
    #[must_use]
    pub fn get(&self, leaf: LeafId, page: u32) -> Option<PeerPage> {
        self.pages
            .get(page as usize)
            .and_then(|row| row.get(leaf.index()))
            .copied()
            .flatten()
    }

    #[must_use]
    pub fn present(&self, leaf: LeafId, page: u32) -> bool {
        self.get(leaf, page).is_some()
    }

    pub fn set(&mut self, leaf: LeafId, page: u32, src: PeerPage) {
        let (p, l) = (page as usize, leaf.index());
        if self.pages.len() <= p {
            self.pages.resize(p + 1, Vec::new());
        }
        let row = &mut self.pages[p];
        if row.len() <= l {
            row.resize(l + 1, None);
        }
        row[l] = Some(src);
    }

    /// This presence without the pages of the replicas in `drop`.
    #[must_use]
    pub fn without_replicas(&self, drop: &[u32]) -> Self {
        Self {
            pages: self
                .pages
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|s| s.filter(|p| !drop.contains(&p.replica)))
                        .collect()
                })
                .collect(),
        }
    }

    /// No page of any leaf is held by a peer.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pages.iter().all(|r| r.iter().all(Option::is_none))
    }
}

/// A peer copy an admission queued: the adapter pins the source, then the op
/// reaches the device with the step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerCopyPlan {
    pub leaf: LeafId,
    pub src: PeerPage,
    pub dst: LittleId,
}

/// A destination page whose copy has not completed: queued, or enqueued and
/// awaiting its fence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PeerPending {
    pub leaf: LeafId,
    pub dst: LittleId,
    pub src: PeerPage,
    /// The copy is enqueued on the device (a fence covers it).
    pub enqueued: bool,
    /// The copy runs on the side stream ([`Engine::take_side_copies`]), not
    /// as an [`Op::PeerCopy`] of the step.
    pub side: bool,
    /// The peer load the page lands for (side copies of an admission).
    pub load: Option<PeerLoadId>,
}

/// One admission's side-stream peer copies, landed together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PeerLoadId(pub u64);

/// The pages a side-stream peer load lands for its request, which is
/// `Loading` until every copy has executed ([`Engine::peer_copies_done`]):
/// then the pages publish, as a landed tier load's do (deferred publish), and
/// the request becomes `Active`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PeerLoad {
    pub req: super::spec::ReqId,
    /// The request's chain keys, so an orphaned load can still publish.
    pub keys: Vec<PageKey>,
    /// `(leaf, page index, destination)` per copy.
    pub pages: Vec<(LeafId, u32, LittleId)>,
    /// Copies not yet executed.
    pub outstanding: usize,
    /// The request was released or preempted: the pages sit in its lease,
    /// pinned until the copies execute, and publish for the next request.
    pub orphaned: bool,
}

impl Engine {
    /// Per leaf and chain page of `keys`, the little page this engine holds
    /// published, for a peer's admission to copy from. A page whose own copy
    /// has not executed yet is hidden (its bytes may not be on the device),
    /// and a coupled recurrent rung is offered only when every coupled page
    /// is. `result[leaf][page]`.
    #[must_use]
    pub fn resident_pages(&self, keys: &[PageKey]) -> Vec<Vec<Option<LittleId>>> {
        self.resident_pages_with(keys, true)
    }

    /// [`Engine::resident_pages`], optionally showing the pages whose own copy
    /// is pending too (what this replica itself already holds).
    #[must_use]
    pub fn resident_pages_with(
        &self,
        keys: &[PageKey],
        hide_pending: bool,
    ) -> Vec<Vec<Option<LittleId>>> {
        self.resident_pages_over(&self.chain.path(keys), hide_pending)
    }

    /// [`Engine::resident_pages_with`] of the chain entries `path` already
    /// resolved.
    fn resident_pages_over(
        &self,
        path: &[Option<NodeIdx>],
        hide_pending: bool,
    ) -> Vec<Vec<Option<LittleId>>> {
        let pages = path.len();
        let offered = |leaf: LeafId, p: usize| -> Option<LittleId> {
            let id = self.chain.node((*path.get(p)?)?).local_page(leaf)?;
            let pending = self
                .pool
                .meta(leaf, id)
                .tier
                .contains(TierBits::PEER_PENDING);
            (!(hide_pending && pending)).then_some(id)
        };
        self.plan
            .leaf_ids()
            .map(|leaf| {
                if self.rules[leaf.index()].kind == RuleKind::Always || !self.plan.prefix_caching {
                    return vec![None; pages];
                }
                (0..pages)
                    .map(|p| {
                        let id = offered(leaf, p)?;
                        self.couple_of(leaf)
                            .iter()
                            .all(|c| offered(*c, p).is_some())
                            .then_some(id)
                    })
                    .collect()
            })
            .collect()
    }

    /// The joint hit, in pages, an admission (a disaggregated import's, with
    /// `import`) of a `len`-token request would have over the pages held
    /// here, `peer`'s and the tier's `presence`: the depth up to which a
    /// peer's pages are copied. `path` holds the chain entries already
    /// resolved, one per page a hit may cover.
    fn hit_pages_on(
        &self,
        path: &[Option<NodeIdx>],
        len: u32,
        presence: Option<&TierPresence>,
        peer: &PeerPresence,
        import: bool,
    ) -> u32 {
        let cap = u32::try_from(path.len()).unwrap_or(u32::MAX);
        super::hit::joint_hit(self.hit_rules(import), cap, len, &|l, p| {
            self.present(path, presence, Some(peer), l, p)
        })
    }

    /// The peer pages an admission (a disaggregated import's, with `import`)
    /// of a `len`-token request over the pages here, `peer`'s and the tier's
    /// `presence` copies in: per leaf, the pages its rule reads at the joint
    /// hit (every page of a full leaf, the last window of a window leaf, the
    /// part below the hit of a replayed window's prompt-end window, the rung
    /// of a recurrent leaf, which an import never copies), and at the depth a
    /// peer alone reaches. `keys` are the chained page keys, at most the pages
    /// a hit may cover.
    #[must_use]
    pub fn peer_pages_copied(
        &self,
        keys: &[PageKey],
        len: u32,
        presence: Option<&TierPresence>,
        peer: &PeerPresence,
        import: bool,
    ) -> Vec<(LeafId, PeerPage)> {
        self.peer_pages_copied_on(&self.chain.path(keys), len, presence, peer, import)
    }

    /// [`Engine::peer_pages_copied`] of the chain entries `path` already
    /// resolved, one per page a hit may cover.
    #[must_use]
    pub fn peer_pages_copied_on(
        &self,
        path: &[Option<NodeIdx>],
        len: u32,
        presence: Option<&TierPresence>,
        peer: &PeerPresence,
        import: bool,
    ) -> Vec<(LeafId, PeerPage)> {
        let t_pages = self.hit_pages_on(path, len, presence, peer, import);
        let p_pages = match presence {
            Some(_) => self.hit_pages_on(path, len, None, peer, import),
            None => t_pages,
        };
        let mut out = Vec::new();
        for r in self
            .hit_rules(import)
            .iter()
            .filter(|r| r.kind != RuleKind::Always)
        {
            let (nt, np) = (
                super::hit::needed_range(r.kind, t_pages, len),
                super::hit::needed_range(r.kind, p_pages, len),
            );
            for page in nt.start.min(np.start)..nt.end.max(np.end) {
                if (nt.contains(&page) || np.contains(&page))
                    && let Some(src) = peer.get(r.leaf, page)
                {
                    out.push((r.leaf, src));
                }
            }
        }
        out
    }

    /// Whether `leaf`'s page `id` is cached (referenced by nobody): a read pin
    /// on it takes it out of this replica's evictable supply.
    #[must_use]
    pub fn page_is_evictable(&self, leaf: LeafId, id: LittleId) -> bool {
        self.pool.meta(leaf, id).state == super::slab::PageState::Evictable
    }

    /// Queue the copy of `src` onto `dst`, a page of `leaf` just allocated for
    /// the admitting request, and pin it until [`Engine::peer_copies_done`]. The
    /// copy overwrites the whole page, so no zero is queued for it. A `side`
    /// copy waits for [`Engine::take_side_copies`] instead of riding the
    /// step's ops onto the compute stream.
    pub fn queue_peer_copy(&mut self, leaf: LeafId, src: PeerPage, dst: LittleId, side: bool) {
        let _ = self.pool.take_stale(leaf, dst);
        self.pool.add_pin(leaf, dst, TierBits::PEER_PENDING);
        let m = self.pool.meta_mut(leaf, dst);
        m.tier = m.tier.with(TierBits::FROM_PEER);
        if !side {
            self.queue_op(Op::PeerCopy {
                leaf,
                src_replica: src.replica,
                src: src.id,
                dst,
            });
        }
        self.peer_pending.push(PeerPending {
            leaf,
            dst,
            src,
            enqueued: false,
            side,
            load: None,
        });
    }

    /// Undo [`Engine::queue_peer_copy`] for a copy that was never handed out
    /// (an admission that unwinds): the op, the record and the pin go.
    pub(super) fn unqueue_peer_copy(&mut self, leaf: LeafId, dst: LittleId) {
        self.ops.retain(
            |o| !matches!(o, Op::PeerCopy { leaf: l, dst: d, .. } if *l == leaf && *d == dst),
        );
        if let Some(pos) = self
            .peer_pending
            .iter()
            .position(|p| p.leaf == leaf && p.dst == dst)
        {
            self.peer_pending.swap_remove(pos);
            self.unpin(leaf, dst, TierBits::PEER_PENDING);
        }
    }

    /// Publish a peer copy's destination under its chain key, as a landed tier
    /// page does (deferred ancestors rule): `false` leaves the page private
    /// (its ancestors are not resident here, or the node already has a page).
    /// Full leaves go first so a window or rung page finds its anchors.
    pub fn publish_peer_page(
        &mut self,
        owner: ReqId,
        keys: &[PageKey],
        leaf: LeafId,
        page_index: u32,
        dst: LittleId,
    ) -> bool {
        let ok = match self.plan.leaf(leaf).class.kind() {
            LeafKind::Full => (0..page_index).all(|q| {
                keys.get(q as usize)
                    .and_then(|k| self.chain.lookup(*k))
                    .is_some_and(|n| self.chain.node(n).local_page(leaf).is_some())
            }),
            _ => self.pairing_ok(keys, page_index + 1),
        };
        if !ok || keys.len() <= page_index as usize {
            return false;
        }
        let node = self.ensure_node(owner, keys, page_index);
        let recurrent = self.plan.leaf(leaf).class.kind() == LeafKind::Recurrent;
        // A landed rung kept private as a duplicate is still restored from.
        if recurrent {
            self.pool.meta_mut(leaf, dst).rung_kind = Some(RungKind::Loaded);
        }
        if self.chain.node(node).local_page(leaf).is_some() {
            return false;
        }
        let stamp = self.tick();
        self.chain.attach(node, leaf, dst);
        let m = self.pool.meta_mut(leaf, dst);
        m.node = Some(node);
        m.bucket = Bucket::Default;
        m.stamp = stamp;
        #[cfg(any(test, feature = "testing"))]
        if self.cfg.record_events {
            self.page_log.push(super::PageEvent::Published {
                leaf,
                key: keys[page_index as usize],
                page_index,
                id: dst,
                log_key: self.residency_log_key(node),
            });
        }
        true
    }

    /// The adapter is about to enqueue the peer copies onto `dsts`. Returns the
    /// copies of `dsts` that were still pending and not yet enqueued, now marked
    /// so; the adapter enqueues those only. A second application of the same step's ops (an overlap
    /// launch that fell back to a synchronous one) gets none, so a copy is
    /// enqueued, fenced and released exactly once. The pins stay until
    /// [`Engine::peer_copies_done`].
    pub fn claim_peer_copies(
        &mut self,
        dsts: &[(LeafId, LittleId)],
    ) -> Vec<(LeafId, LittleId, PeerPage)> {
        let mut out = Vec::new();
        for p in &mut self.peer_pending {
            if !p.enqueued && !p.side && dsts.contains(&(p.leaf, p.dst)) {
                p.enqueued = true;
                out.push((p.leaf, p.dst, p.src));
            }
        }
        out
    }

    /// The side-stream copies not yet handed out, now marked enqueued: the
    /// adapter submits them all at once and fences them; the pins hold, and
    /// their requests stay `Loading`, until [`Engine::peer_copies_done`]. Each
    /// copy is handed out once. Nothing on the device waits for these copies:
    /// a request reads its pages only once the host has seen them land, so a
    /// long copy delays that request alone, never a step.
    pub fn take_side_copies(&mut self) -> Vec<(LeafId, LittleId, PeerPage)> {
        let mut out = Vec::new();
        for p in &mut self.peer_pending {
            if p.side && !p.enqueued {
                p.enqueued = true;
                out.push((p.leaf, p.dst, p.src));
            }
        }
        out
    }

    /// Whether a side-stream copy waits to be handed out.
    #[must_use]
    pub fn side_copies_queued(&self) -> bool {
        self.peer_pending.iter().any(|p| p.side && !p.enqueued)
    }

    /// The peer copies onto `dsts` have executed on the device (their fence
    /// completed): every later reader of the pages is ordered after the bytes
    /// and no writer can race them, so the pins end. Pages not pending are
    /// ignored. A side-stream load whose last copy this is lands: its pages
    /// publish, then unpin, and its request becomes `Active`.
    pub fn peer_copies_done(&mut self, dsts: &[(LeafId, LittleId)]) {
        let mut landed: Vec<PeerLoadId> = Vec::new();
        for (leaf, dst) in dsts {
            let Some(pos) = self
                .peer_pending
                .iter()
                .position(|p| p.leaf == *leaf && p.dst == *dst)
            else {
                continue;
            };
            let p = self.peer_pending.swap_remove(pos);
            match p
                .load
                .and_then(|id| Some((id, self.peer_loads.get_mut(&id)?)))
            {
                Some((id, pl)) => {
                    pl.outstanding -= 1;
                    if pl.outstanding == 0 {
                        landed.push(id);
                    }
                }
                None => self.unpin(*leaf, *dst, TierBits::PEER_PENDING),
            }
        }
        for id in landed {
            self.land_peer_load(id);
        }
    }

    /// Publish a side-stream load's pages (full leaves first, so a window or
    /// rung page finds its anchors), end their pins, and make its request
    /// `Active`. An orphaned load's request is gone: its pages publish for the
    /// next request and free with their lease.
    fn land_peer_load(&mut self, id: PeerLoadId) {
        let Some(mut pl) = self.peer_loads.remove(&id) else {
            return;
        };
        pl.pages
            .sort_by_key(|(leaf, p, _)| (self.plan.leaf(*leaf).class.kind() != LeafKind::Full, *p));
        let mut req = if pl.orphaned {
            None
        } else {
            self.reqs.remove(&pl.req)
        };
        debug_assert!(
            pl.orphaned || req.as_ref().is_some_and(|r| r.peer_load == Some(id)),
            "a live peer load's request holds it"
        );
        for &(leaf, p, dst) in &pl.pages {
            let published = self.publish_peer_page(pl.req, &pl.keys, leaf, p, dst);
            if let Some(r) = req.as_mut()
                && let Some(f) = r.slots[leaf.index()].published.get_mut(p as usize)
            {
                *f = published;
            }
        }
        for &(leaf, _, dst) in &pl.pages {
            self.unpin(leaf, dst, TierBits::PEER_PENDING);
        }
        self.stats.peer_loads_landed += 1;
        if let Some(mut r) = req {
            r.peer_load = None;
            if r.load.is_none() {
                r.state = super::request::ReqState::Active;
                for g in 0..self.rec_groups.len() {
                    self.emit_restore(&mut r, g);
                }
                self.events.push(super::Event::LoadLanded { req: pl.req });
            }
            self.reqs.insert(pl.req, r);
        }
    }

    /// Side-stream peer loads not yet landed (their requests are `Loading`,
    /// or gone and the pages still pinned).
    #[must_use]
    pub fn peer_loads_in_flight(&self) -> usize {
        self.peer_loads.len()
    }

    /// Run admissions' peer copies on the side stream from now on
    /// ([`Engine::take_side_copies`]) instead of as step ops.
    pub fn set_peer_copy_side(&mut self, side: bool) {
        self.peer_side = side;
    }

    /// Pin `leaf`'s page `id` as the source of a peer's queued copy.
    pub fn pin_peer_read(&mut self, leaf: LeafId, id: LittleId) {
        self.pool.add_pin(leaf, id, TierBits::PEER_READ);
        *self.peer_reads.entry((leaf, id)).or_default() += 1;
    }

    /// End one [`Engine::pin_peer_read`].
    pub fn release_peer_read(&mut self, leaf: LeafId, id: LittleId) {
        let Some(n) = self.peer_reads.get_mut(&(leaf, id)) else {
            return;
        };
        *n -= 1;
        let last = *n == 0;
        if last {
            self.peer_reads.remove(&(leaf, id));
        }
        self.unpin(leaf, id, TierBits::PEER_READ);
        if !last {
            // Other readers remain: the flag is per page, the pin per reader.
            let m = self.pool.meta_mut(leaf, id);
            m.tier = m.tier.with(TierBits::PEER_READ);
        }
    }

    /// Whether any destination page of this engine awaits its copy.
    #[must_use]
    pub fn peer_copies_pending(&self) -> usize {
        self.peer_pending.len()
    }
}

/// Peer reads pinned on this engine's pages, by page (the pin count per page).
pub(super) type PeerReads = BTreeMap<(LeafId, LittleId), u32>;

/// The peer that sources `key` for `replica` among the `holders` (replica
/// indices, none of them `replica`): `(key + replica) % holders`, so two
/// replicas wanting one page read from different holders instead of loading
/// the lowest-indexed one.
#[must_use]
pub fn choose_holder(key: PageKey, replica: u32, holders: &[u32]) -> Option<u32> {
    if holders.is_empty() {
        return None;
    }
    let n = holders.len() as u64;
    let at = key.as_u64().wrapping_add(u64::from(replica)) % n;
    holders.get(usize::try_from(at).ok()?).copied()
}

/// The pages of `keys` that `replica` lacks and a peer holds, each with the
/// source [`choose_holder`] picked. One walk of every peer's chain; nothing is
/// claimed.
#[must_use]
pub fn probe_peers(engines: &[&Engine], replica: usize, keys: &[PageKey]) -> PeerPresence {
    let paths: Vec<Vec<Option<NodeIdx>>> = engines.iter().map(|e| e.chain.path(keys)).collect();
    probe_peers_on(engines, replica, keys, &paths)
}

/// [`probe_peers`] over each engine's chain entries of `keys`, `paths[r]`
/// for engine `r`, already resolved.
#[must_use]
pub fn probe_peers_on(
    engines: &[&Engine],
    replica: usize,
    keys: &[PageKey],
    paths: &[Vec<Option<NodeIdx>>],
) -> PeerPresence {
    let mut out = PeerPresence::default();
    // The connector-only mode serves every hit through the tier: no peer copy.
    if engines.len() < 2 || keys.is_empty() || engines[replica].cfg.only_tier_hits {
        return out;
    }
    let local = engines[replica].resident_pages_over(&paths[replica], false);
    let theirs: Vec<(u32, Vec<Vec<Option<LittleId>>>)> = engines
        .iter()
        .enumerate()
        .filter(|(r, _)| *r != replica)
        .map(|(r, e)| {
            (
                u32::try_from(r).expect("replica"),
                e.resident_pages_over(&paths[r], true),
            )
        })
        .collect();
    let me = u32::try_from(replica).expect("replica");
    for leaf in engines[replica].plan.leaf_ids() {
        for (p, key) in keys.iter().enumerate() {
            if local[leaf.index()][p].is_some() {
                continue;
            }
            let holders: Vec<u32> = theirs
                .iter()
                .filter(|(_, pages)| pages[leaf.index()][p].is_some())
                .map(|(r, _)| *r)
                .collect();
            let Some(r) = choose_holder(*key, me, &holders) else {
                continue;
            };
            let id = theirs
                .iter()
                .find(|(x, _)| *x == r)
                .and_then(|(_, pages)| pages[leaf.index()][p])
                .expect("the chosen holder holds the page");
            out.set(
                leaf,
                u32::try_from(p).expect("page index"),
                PeerPage { replica: r, id },
            );
        }
    }
    out
}

/// The joint prefix hit, in pages, of a `len`-token sequence whose chained
/// page keys are `keys`, over the per-(leaf, page) union of every engine's
/// residency: what any replica reuses once a peer's pages are copied in. Not
/// the largest hit of any one engine, as the leaves of a hybrid model can
/// complete each other across replicas. The hit never reaches past `keys`.
/// `None` in the connector-only hit mode (no device-resident page serves a hit
/// there, see [`probe_peers`]).
#[must_use]
pub fn union_hit_pages(engines: &[&Engine], keys: &[PageKey], len: usize) -> Option<u32> {
    union_hit_pages_resolved(engines, keys, len).map(|(hit, _)| hit)
}

/// [`union_hit_pages`]'s answer with the deepest chain walk it read, max
/// over engines, for a consumer that caches the answer until a page it read
/// changes residency.
#[must_use]
pub fn union_hit_pages_resolved(
    engines: &[&Engine],
    keys: &[PageKey],
    len: usize,
) -> Option<(u32, u32)> {
    let first = engines.first()?;
    if first.cfg.only_tier_hits {
        return None;
    }
    if !first.plan.prefix_caching || len == 0 {
        return Some((0, 0));
    }
    let cap = first.hit_cap_of(keys, len);
    let keys = &keys[..cap as usize];
    let paths: Vec<_> = engines.iter().map(|e| e.chain.lazy_path(keys)).collect();
    let len = u32::try_from(len).unwrap_or(u32::MAX);
    let hit = super::hit::joint_hit(&first.rules, cap, len, &|l, p| {
        engines
            .iter()
            .zip(&paths)
            .any(|(e, path)| e.local_resident(path, l, p))
    });
    let resolved = paths
        .iter()
        .map(super::prefix_index::LazyPath::resolved)
        .max()
        .map_or(0, |r| {
            u32::try_from(r).expect("the walk is bounded by the cap")
        });
    Some((hit, resolved))
}

/// [`union_hit_pages`] of a `len`-token request over each engine's chain
/// entries, `paths[r]` for engine `r`, already resolved up to the pages a
/// hit may cover.
#[must_use]
pub fn union_hit_pages_on(
    engines: &[&Engine],
    paths: &[Vec<Option<NodeIdx>>],
    len: usize,
) -> Option<u32> {
    let first = engines.first()?;
    if first.cfg.only_tier_hits {
        return None;
    }
    let cap = u32::try_from(paths.first().map_or(0, Vec::len)).unwrap_or(u32::MAX);
    let len = u32::try_from(len).unwrap_or(u32::MAX);
    Some(super::hit::joint_hit(&first.rules, cap, len, &|l, p| {
        engines
            .iter()
            .zip(paths)
            .any(|(e, path)| e.local_resident(path, l, p))
    }))
}
