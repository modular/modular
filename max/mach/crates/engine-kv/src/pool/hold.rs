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
//! Prompt checkpoint holds: a running request keeps its prompt checkpoint
//! cached for the next turn of its conversation, in memory the pool would
//! otherwise spend on cache.
//!
//! The next turn of a chat or agent conversation resumes at, or just below,
//! the previous prompt's end. For a full-attention leaf that is free: the
//! running request references every page of its prompt. A recurrent leaf
//! resumes only from a rung, and a window leaf only from the window ending
//! there, and the request lets go of both while it decodes: the rung at its
//! prompt end once the next forward moves its live state on, each window page
//! once its window slides past it. Those pages become ordinary cache that a
//! long decode can see evicted, and the next turn then falls back pages lower,
//! or misses.
//!
//! So the request *holds* its prompt checkpoint: the pages a hit at
//! [`Engine::prompt_checkpoint_pages`] needs, the rung published there (one
//! page per leaf of each recurrent group) and the window pages ending there
//! ([`Engine::is_checkpoint_page`]). Where it would release one of them, it
//! keeps the reference instead ([`Engine::release_or_hold`]), counted in the
//! page's `holds`, so eviction cannot take the page. Requests sharing a page
//! (parallel samples, retries, a fan-out over one prompt) each hold it. At
//! release, preemption or cancel the held pages join the request's lease,
//! which releases them with the rest of its chain, deepest first, so they age
//! with the chain. A request holds only when the checkpoint is small next to
//! its prompt's KV ([`hold_min_pages`]).
//!
//! A hold is spare memory, priced exactly. Every fit check prices the pool
//! with the holds dropped: a page only holds reference (`refcnt == holds`,
//! kept per huge page by the pool) counts as cached ([`accounting::Held`]).
//! That covers admission, [`Engine::can_satisfy`], grows, the step plan and
//! the successor pages of a rung. An allocation that needs more than the
//! pool has as it stands drops holds first, one request's at a time, the
//! oldest whose pages bring it closer to fitting (else the oldest), until it
//! fits ([`Engine::room_for`]). A dropped hold's pages rejoin the cache as if
//! the request had let go of them when the hold began, at the evict-first
//! end, so the allocation takes them first. A request whose hold gave way
//! holds nothing more: holding again would only pin what the pool just
//! needed. So a hold never refuses, delays or shrinks an allocation the same
//! pool without holds would grant.
//!
//! A hold still outranks cached pages: while it lasts, an allocation evicts
//! other requests' cached prefixes before it, so holds can shorten their
//! hits. [`HOLD_SHARE`] bounds that: a hold costs at most a quarter of the
//! KV its own request pins anyway. A compaction drain drops the holds on the
//! pages of the huge page it empties rather than moving them, and a
//! prefix-cache reset drops them all. A page a drain is moving is never newly
//! held; a page a tier save pins is.

use std::borrow::Cow;

use smallvec::SmallVec;

use super::{
    Demand, Engine,
    accounting::{self, Grant, Held, Shortfall, Usage},
    evict::Bucket,
    geometry::Plan,
    request::{ReqState, RequestKv},
    slab::PageState,
    spec::{LeafId, LeafKind, LittleId, ReqId, window_pages},
    tier::TierBits,
};

/// How many times a checkpoint's bytes a prompt's full-attention KV must be
/// for its request to hold the checkpoint: the hold then adds at most a
/// quarter to what the request pins anyway.
pub(super) const HOLD_SHARE: u32 = 4;

/// The prompt checkpoint a running request holds. Empty `pages` once it gave
/// way: the request holds nothing more.
#[derive(Debug, Clone, Default)]
pub(super) struct Hold {
    /// The engine's clock at the first held page: holds give way oldest
    /// first, and their pages rejoin the cache as of then.
    since: u64,
    pub(super) pages: SmallVec<[(LeafId, LittleId); 4]>,
}

/// The fewest prompt pages from which a request holds its prompt checkpoint:
/// [`HOLD_SHARE`] times a checkpoint's bytes (a rung's page in every cached
/// recurrent leaf, a window in every cached shared window leaf) over one
/// page's `Full` KV bytes. A page's bytes go as `1 / ratio`. `u32::MAX`,
/// never, without `Full` leaves, without anything to hold or without prefix
/// caching.
pub(super) fn hold_min_pages(plan: &Plan) -> u32 {
    let (mut held, mut kv) = (0.0, 0.0);
    for l in plan.leaves.iter().filter(|l| l.class.cacheable()) {
        let bytes = 1.0 / f64::from(l.ratio);
        match l.class.kind() {
            LeafKind::Full => kv += bytes,
            LeafKind::Recurrent => held += bytes,
            LeafKind::Window { tokens } if !l.class.private_pages() => {
                held += f64::from(window_pages(tokens, plan.page_size)) * bytes;
            }
            _ => {}
        }
    }
    if !plan.prefix_caching || held == 0.0 || kv == 0.0 {
        return u32::MAX;
    }
    let pages = (f64::from(HOLD_SHARE) * held / kv).ceil();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let pages = pages.min(f64::from(u32::MAX)) as u32;
    pages.max(1)
}

impl Engine {
    /// Whether a `prompt_len`-token prompt's checkpoint is small enough to
    /// hold ([`hold_min_pages`]).
    pub(super) fn hold_eligible(&self, prompt_len: u32) -> bool {
        self.prompt_checkpoint_pages(prompt_len) >= self.hold_min_pages
    }

    /// Whether page `p` of `leaf` lies in the window a hit at the prompt
    /// checkpoint of a `prompt_len`-token prompt reads: a cached window leaf
    /// whose pages requests share. O(1).
    pub(super) fn in_checkpoint_window(&self, leaf: LeafId, p: u32, prompt_len: u32) -> bool {
        let class = self.plan.leaf(leaf).class;
        let LeafKind::Window { tokens } = class.kind() else {
            return false;
        };
        let c = self.prompt_checkpoint_pages(prompt_len);
        class.cacheable()
            && !class.private_pages()
            && p < c
            && c <= p + window_pages(tokens, self.plan.page_size)
    }

    /// Whether published page `id` of `leaf` belongs to `req`'s prompt
    /// checkpoint: a cached recurrent leaf's rung at the checkpoint depth,
    /// or a page of the window ending there. O(1).
    pub(super) fn is_checkpoint_page(&self, req: &RequestKv, leaf: LeafId, id: LittleId) -> bool {
        let Some(n) = self.pool.meta(leaf, id).node else {
            return false;
        };
        let node = self.chain.node(n);
        if node.tail != 0 || node.depth == 0 {
            return false;
        }
        let class = self.plan.leaf(leaf).class;
        match class.kind() {
            LeafKind::Recurrent => {
                class.cacheable() && node.depth == self.prompt_checkpoint_pages(req.prompt_len)
            }
            LeafKind::Window { .. } => {
                self.in_checkpoint_window(leaf, node.depth - 1, req.prompt_len)
            }
            _ => false,
        }
    }

    /// Drop `req`'s reference on page `id` of `leaf`, unless the page belongs
    /// to its prompt checkpoint and the request holds that: then the
    /// reference stays, as the hold. Only a page that still serves hits and
    /// that no compaction drain is moving is held: a tier save's pin (a
    /// write-through rung) does not stop it, and the page counts as
    /// reclaimable once the pin ends. A move source is left alone because a
    /// hold is a reference outside the request slots the move switches, which
    /// would stall the move until the hold ends. O(1).
    pub(super) fn release_or_hold(&mut self, req: &RequestKv, leaf: LeafId, id: LittleId) {
        let m = self.pool.meta(leaf, id);
        let holds = m.state == PageState::Active
            && !m.tier.contains(TierBits::MOVE_SOURCE)
            && m.bucket != Bucket::Dead
            && !m.dead_pending
            && req.state == ReqState::Active
            && self.hold_eligible(req.prompt_len)
            && !self.holds.get(&req.id).is_some_and(|h| h.pages.is_empty())
            && self.is_checkpoint_page(req, leaf, id);
        if !holds {
            self.release_page(leaf, id);
            return;
        }
        let now = self.clock;
        let hold = self.holds.entry(req.id).or_insert_with(|| Hold {
            since: now,
            ..Hold::default()
        });
        if hold.pages.is_empty() {
            self.stats.checkpoint_holds += 1;
        }
        hold.pages.push((leaf, id));
        self.pool.hold(leaf, id);
        self.pool.meta_mut(leaf, id).was_held = true;
    }

    /// The pages `id` holds, as plain references its lease releases.
    pub(super) fn take_hold(&mut self, id: ReqId) -> SmallVec<[(LeafId, LittleId); 4]> {
        let pages = self.holds.remove(&id).map(|h| h.pages).unwrap_or_default();
        for (leaf, page) in &pages {
            self.pool.unhold(*leaf, *page);
        }
        pages
    }

    /// Visit every held page with its request.
    pub(super) fn held_refs(&self, mut f: impl FnMut(ReqId, LeafId, LittleId)) {
        for (id, h) in &self.holds {
            for (leaf, page) in &h.pages {
                f(*id, *leaf, *page);
            }
        }
    }

    /// Held pages, counted once per hold: the `held_pages` gauge.
    #[must_use]
    pub fn held_pages(&self) -> u64 {
        self.holds.values().map(|h| h.pages.len() as u64).sum()
    }

    /// Per huge page, the pages only holds reference, so dropping every hold
    /// caches them; `own_hit` pages are not, since the admission claiming
    /// them keeps them held. Borrows the pool's count unless `own_hit` claims
    /// a held page: O(own hit), plus O(held huge pages) to copy it then.
    pub(super) fn held_supply(&self, own_hit: &[(LeafId, LittleId)]) -> Cow<'_, Held> {
        let all = self.pool.hold_only();
        if all.is_empty() || !own_hit.iter().any(|&(l, id)| self.pool.is_hold_only(l, id)) {
            return Cow::Borrowed(all);
        }
        let mut held = all.clone();
        for &(leaf, id) in own_hit {
            if self.pool.is_hold_only(leaf, id) {
                let h = self.pool.locate(leaf, id).0;
                if let Some(n) = held.get_mut(&h).filter(|n| **n > 0) {
                    *n -= 1;
                }
            }
        }
        held.retain(|_, n| *n > 0);
        Cow::Owned(held)
    }

    /// Per huge page, the pages dropping request `id`'s hold alone caches:
    /// those no other reference, hold or `own_hit` claim keeps.
    fn freed_by(&self, id: ReqId, own_hit: &[(LeafId, LittleId)]) -> Held {
        let mut freed = Held::new();
        for &(leaf, page) in self.holds.get(&id).map_or(&[][..], |h| &h.pages[..]) {
            if self.pool.meta(leaf, page).refcnt == 1 && !own_hit.contains(&(leaf, page)) {
                *freed.entry(self.pool.locate(leaf, page).0).or_default() += 1;
            }
        }
        freed
    }

    /// Whether `demand` fits with `own_hit` claimed, the holds counted as
    /// dropped, and the budgets it allocates under once [`Engine::room_for`]
    /// has dropped what it needs: the one verdict every fit check reads.
    pub(super) fn fit(
        &self,
        demand: &Demand,
        own_hit: &[(LeafId, LittleId)],
    ) -> Result<Grant, Shortfall> {
        accounting::plan(&self.pool, demand, own_hit, &self.held_supply(own_hit))
    }

    /// [`Engine::fit`], then drop holds until the pool fits `demand` as it
    /// stands ([`Engine::give_way`]): the grant to allocate under. Dropping
    /// every hold leaves the pool the verdict priced, so a "yes" always ends
    /// in a grant.
    pub(super) fn room_for(
        &mut self,
        demand: &Demand,
        own_hit: &[(LeafId, LittleId)],
    ) -> Result<Grant, Shortfall> {
        self.fit(demand, own_hit)?;
        loop {
            match accounting::plan(&self.pool, demand, own_hit, &Held::new()) {
                Ok(grant) => return Ok(grant),
                Err(short) => {
                    if !self.give_way(demand, own_hit) {
                        debug_assert!(false, "the verdict priced the holds as dropped");
                        return Err(short);
                    }
                }
            }
        }
    }

    /// Drop one request's hold for `demand`: the oldest whose pages bring it
    /// closer to fitting, else the oldest with a page only holds keep (a page
    /// two holds share frees only with both), else the oldest. Whether there
    /// was one. O(holds x held huge pages).
    fn give_way(&mut self, demand: &Demand, own_hit: &[(LeafId, LittleId)]) -> bool {
        let mut order: SmallVec<[(u64, ReqId); 16]> = self
            .holds
            .iter()
            .filter(|(_, h)| !h.pages.is_empty())
            .map(|(id, h)| (h.since, *id))
            .collect();
        order.sort_unstable();
        let Some(&(_, oldest)) = order.first() else {
            return false;
        };
        let now = accounting::shortage(&self.pool, demand, own_hit, &Held::new());
        let id = order
            .iter()
            .map(|(_, id)| *id)
            .find(|id| {
                let freed = self.freed_by(*id, own_hit);
                !freed.is_empty() && accounting::shortage(&self.pool, demand, own_hit, &freed) < now
            })
            .or_else(|| {
                order.iter().map(|(_, id)| *id).find(|id| {
                    self.holds[id].pages.iter().any(|(l, p)| {
                        self.pool.is_hold_only(*l, *p) && !own_hit.contains(&(*l, *p))
                    })
                })
            })
            .unwrap_or(oldest);
        self.drop_hold(id);
        self.stats.checkpoint_holds_given_way += 1;
        true
    }

    /// Release every page of request `id`'s hold, which holds nothing more.
    fn drop_hold(&mut self, id: ReqId) {
        let Some(hold) = self.holds.get_mut(&id) else {
            return;
        };
        let since = hold.since;
        let pages = std::mem::take(&mut hold.pages);
        for (leaf, page) in pages {
            self.drop_held(leaf, page, since);
        }
    }

    /// Drop every hold, as a prefix-cache reset does: the pool every fit
    /// check prices.
    pub fn drop_all_holds(&mut self) {
        let ids: Vec<ReqId> = self.holds.keys().copied().collect();
        for id in ids {
            self.drop_hold(id);
        }
    }

    /// Drop the holds of every request holding a page of `leaf` in huge page
    /// `h`, which a compaction drain empties: each such request lets go of
    /// its whole hold, as one that gives way does, so a coupled rung is never
    /// left half held. The pages they held, counted.
    pub(super) fn drop_holds_in(&mut self, leaf: LeafId, h: u32) -> u64 {
        let ids: SmallVec<[ReqId; 8]> = self
            .holds
            .iter()
            .filter(|(_, hold)| {
                hold.pages
                    .iter()
                    .any(|(l, p)| *l == leaf && self.pool.locate(*l, *p).0 == h)
            })
            .map(|(id, _)| *id)
            .collect();
        let mut n = 0;
        for id in ids {
            n += self.holds[&id].pages.len() as u64;
            self.drop_hold(id);
        }
        n
    }

    /// Every held page with its request.
    #[cfg(any(test, feature = "testing"))]
    #[must_use]
    pub fn held_list(&self) -> Vec<(ReqId, LeafId, LittleId)> {
        let mut out = Vec::new();
        self.held_refs(|r, l, p| out.push((r, l, p)));
        out
    }

    /// Drop a hold's reference on `id` as the request would have dropped it
    /// when the hold began, at `since`: a page that becomes cache keeps that
    /// stamp and goes to the evict-first end of its bucket, so the
    /// allocation that made the hold give way takes it before anything newer.
    fn drop_held(&mut self, leaf: LeafId, id: LittleId, since: u64) {
        self.pool.unhold(leaf, id);
        // A page its holds gave up was not kept by them: a later hit on it is
        // not a held hit.
        if self.pool.meta(leaf, id).holds == 0 {
            self.pool.meta_mut(leaf, id).was_held = false;
        }
        let m = self.pool.meta(leaf, id);
        if m.refcnt != 1 || m.node.is_none() {
            self.release_page(leaf, id);
            return;
        }
        let m = self.pool.meta_mut(leaf, id);
        m.refront = true;
        m.stamp = since;
        let stamp = self.tick();
        self.pool.decref(leaf, id, stamp);
        self.refront_entry(leaf, id);
    }

    /// The pool's usage with the holds counted as dropped, as every fit check
    /// counts them.
    pub(super) fn usage_holds_dropped(&self) -> Usage {
        accounting::usage(&self.pool, &self.held_supply(&[]))
    }
}
