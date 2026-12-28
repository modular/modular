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
//! Exact-end checkpoints ("tails"): a finished request that stopped inside a
//! page leaves that partial page, and its recurrent state at the exact end,
//! as a cached entry, so the next turn of the conversation resumes at the
//! previous turn's last token instead of the page boundary below it.
//!
//! A tail is an entry of the prefix index under the request's last full page,
//! keyed by the chained hash of the tail tokens plus a length sentinel (a key
//! no full page can have). It holds one page per `Full` and `Window` leaf
//! (the partial page) and, with recurrent groups, the live recurrent pages at
//! the request's exact depth. Its pages are ordinary cached pages: they age,
//! evict and die with a lost prefix like any other. Losing any one of them
//! makes the rest useless, so they go `Dead` together.
//!
//! A hit on a tail claims nothing of it but references: the next request
//! copies the partial pages into its own page for that index (`Op::Copy`,
//! after zeros) and restores the recurrent state from it as from a rung. The
//! index therefore never shares a page that a request appends to. The source
//! references are held until the request's first retire.
//!
//! Scope: local hits only. A plan with a tier or peer hit, an import, or a
//! private-page window leaf ignores tails and lands on the page boundary.

use page_hash::PageKey;
use smallvec::SmallVec;

use super::{
    Engine,
    evict::Bucket,
    prefix_index::NodeIdx,
    request::{ReqState, RequestKv},
    slab::PageState,
    spec::{LeafId, LeafKind, LittleId, ReqId},
    tier::TierBits,
};

/// Why [`Engine::find_tail`] found no tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TailMiss {
    /// Tails off, or no hit page to look under.
    NoProbe,
    NoSlot,
    PageShort,
    TooLong,
    Check,
    Pages,
}

impl Engine {
    /// Count a lookup's outcome in [`super::accounting::TailOutcomes`].
    pub(super) fn record_tail_lookup(&mut self, r: &Result<TailHit, TailMiss>) {
        let out = &mut self.stats.tail_outcomes;
        match r {
            Err(TailMiss::NoProbe) => return,
            Ok(_) => {}
            Err(TailMiss::NoSlot) => out.miss_no_slot += 1,
            Err(TailMiss::PageShort) => out.miss_page_short += 1,
            Err(TailMiss::TooLong) => out.miss_too_long += 1,
            Err(TailMiss::Check) => out.miss_check += 1,
            Err(TailMiss::Pages) => out.miss_pages += 1,
        }
        out.probes += 1;
    }
}

/// A tail a new request can resume from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TailHit {
    /// Full pages below the tail (the tail is page `pages` of the request).
    pub pages: u32,
    /// Tokens of the tail, `1..page_size`.
    pub len: u32,
    pub node: NodeIdx,
    /// The tail's page for every cacheable `Full`/`Window`/`Recurrent` leaf.
    pub srcs: SmallVec<[(LeafId, LittleId); 4]>,
}

impl TailHit {
    #[must_use]
    pub fn tokens(&self, page: u32) -> u32 {
        self.pages * page + self.len
    }
    #[must_use]
    pub fn src(&self, leaf: LeafId) -> Option<LittleId> {
        self.srcs
            .iter()
            .find(|(l, _)| *l == leaf)
            .map(|(_, id)| *id)
    }
}

/// The key of `parent`'s tail slot: a parent page holds at most one tail, so
/// admission finds it with one index probe, whatever the parent's fanout. The
/// lone sentinel token makes it a key no full page (always `page_size` real
/// tokens) has.
fn tail_slot_key(parent: PageKey, start: usize) -> PageKey {
    page_hash::hash_page_with_media(&[i64::MIN], start, &[], parent)
}

/// A tail's content hash: the page hash of its tokens chained on `parent`,
/// with a sentinel so the length is part of it. Stored on the entry and
/// compared at lookup; truncated to 64 bits, a false match needs a collision
/// within one parent's slot.
#[allow(clippy::cast_possible_truncation)]
fn tail_check(
    tokens: &[u32],
    start: usize,
    media: &[page_hash::MediaHashSpan],
    parent: PageKey,
) -> u64 {
    let mut toks: SmallVec<[i64; 64]> = tokens.iter().map(|t| i64::from(*t)).collect();
    toks.push(i64::MIN);
    page_hash::hash_page_with_media(&toks, start, media, parent).0 as u64
}

/// Whether tails serve this plan under this config (see
/// [`super::EngineConfig::exact_end_tails`]); resolved once per engine.
pub(super) fn tails_on(plan: &super::Plan, cfg: &super::EngineConfig) -> bool {
    let on = cfg.exact_end_tails.unwrap_or_else(|| {
        plan.leaves
            .iter()
            .any(|l| l.class.cacheable() && l.class.kind() == LeafKind::Recurrent)
    });
    on && plan.prefix_caching
        && !plan
            .leaves
            .iter()
            .any(|l| matches!(l.class.kind(), LeafKind::Window { .. }) && l.class.private_pages())
}

impl Engine {
    /// Leaves a tail must hold a page of: every cacheable `Full`, `Window` and
    /// `Recurrent` leaf.
    fn tail_leaves(&self) -> SmallVec<[LeafId; 8]> {
        self.plan
            .leaves
            .iter()
            .filter(|l| {
                l.class.cacheable()
                    && matches!(
                        l.class.kind(),
                        LeafKind::Full | LeafKind::Window { .. } | LeafKind::Recurrent
                    )
            })
            .map(|l| l.id)
            .collect()
    }

    /// Whether tails are on and can serve this plan.
    pub(super) fn tails_enabled(&self) -> bool {
        self.tails_on
    }

    /// Publish `req`'s partial last page and exact-depth recurrent state as a
    /// tail, at release of a finished request. Nothing happens unless every
    /// piece is there: full pages below published, a partial page held by
    /// every paged leaf, and recurrent state retired at exactly that depth.
    pub(super) fn publish_tail(&mut self, req: &mut RequestKv) {
        if !self.tails_enabled() {
            return;
        }
        if req.state != ReqState::Active {
            self.stats.tail_outcomes.skip_not_active += 1;
            return;
        }
        if req.state_past_tokens {
            self.stats.tail_outcomes.skip_truncated += 1;
            return;
        }
        let page = self.plan.page_size;
        let d = req.computed;
        let (f, len) = (d / page, d % page);
        let out = &mut self.stats.tail_outcomes;
        if f == 0 || len == 0 {
            out.skip_aligned += 1;
            return;
        }
        if req.tail_lo != (f * page) as usize || req.tail_lo + req.tail_tokens.len() != d as usize {
            out.skip_past_tokens += 1;
            return;
        }
        if req.keys.len() < f as usize
            || req.commit_lo < f
            || req.keys[f as usize - 1].is_uncommitted()
        {
            out.skip_keys += 1;
            return;
        }
        let Some(parent) = self.chain.lookup(req.keys[f as usize - 1]) else {
            out.skip_keys += 1;
            return;
        };
        let Some(srcs) = self.tail_sources(req, f, d) else {
            return;
        };
        let start = (f * page) as usize;
        let parent_key = req.keys[f as usize - 1];
        let key = tail_slot_key(parent_key, start);
        let check = tail_check(&req.tail_tokens, start, &req.media, parent_key);
        if let Some(old) = self.chain.lookup(key) {
            if self.chain.node(old).tail_check == check {
                // An identical tail is already cached.
                self.stats.tail_outcomes.skip_duplicate += 1;
                return;
            }
            // The newer tail takes the slot: the conversation that just
            // finished is the one most likely to come back.
            let pages: SmallVec<[(LeafId, LittleId); 4]> =
                self.chain.node(old).local().iter().copied().collect();
            for (leaf, id) in pages {
                self.drop_published(leaf, id);
            }
            if self.chain.lookup(key).is_some() {
                // Still held: leave it.
                self.stats.tail_outcomes.skip_slot_held += 1;
                return;
            }
            self.stats.tails_replaced += 1;
        }
        let node = self.chain.insert_tail(
            key,
            f + 1,
            parent,
            u16::try_from(len).expect("tail fits"),
            check,
            req.id.0,
        );
        for (leaf, id) in &srcs {
            let stamp = self.tick();
            self.chain.attach(node, *leaf, *id);
            let recurrent = self.plan.leaf(*leaf).class.kind() == LeafKind::Recurrent;
            let m = self.pool.meta_mut(*leaf, *id);
            m.node = Some(node);
            m.bucket = Bucket::Default;
            m.rung_kind = recurrent.then_some(super::recurrent::RungKind::Tail);
            m.stamp = stamp;
            m.tier = m.tier.with(TierBits::NEVER_ASKED);
        }
        // The slots now hold published pages: release caches them.
        for (leaf, _) in &srcs {
            if self.plan.leaf(*leaf).class.kind() != LeafKind::Recurrent
                && let Some(p) = req.slots[leaf.index()].published.get_mut(f as usize)
            {
                *p = true;
            }
        }
        req.truncate_private_pages(f);
        // The rungs below the tail keep their buckets: a released request's
        // pages are queued deepest first, so the tail's partial page is the
        // first of its chain to go, and the rung below is then what the next
        // turn falls back to.
        self.stats.tails_published += 1;
    }

    /// The pages a tail at depth `d` (`f` full pages) is cut from: each
    /// recurrent leaf's live state retired at exactly `d`, and each paged
    /// leaf's private partial page. `None` (with its skip counted) when one
    /// is missing.
    fn tail_sources(
        &mut self,
        req: &RequestKv,
        f: u32,
        d: u32,
    ) -> Option<SmallVec<[(LeafId, LittleId); 4]>> {
        let mut srcs = SmallVec::new();
        for leaf in self.tail_leaves() {
            if self.plan.leaf(leaf).class.kind() == LeafKind::Recurrent {
                let (g, pos) = self.rec_slot(leaf);
                let rec = &req.rec[g];
                // Under speculation the stamp's end is the query width; the
                // exact depth is what the caller committed then.
                let depth = if rec.speculative {
                    rec.spec_retired_tokens
                } else {
                    Some(rec.retired_tokens)
                };
                if rec.live.len() <= pos || depth != Some(d) {
                    self.stats.tail_outcomes.skip_rec_depth += 1;
                    return None;
                }
                if !rec.inflight.is_empty()
                    || rec
                        .pending
                        .iter()
                        .any(|p| p.pages == rec.live || !p.published)
                {
                    self.stats.tail_outcomes.skip_rec_busy += 1;
                    return None;
                }
                srcs.push((leaf, rec.live[pos]));
            } else {
                let slots = &req.slots[leaf.index()];
                let id = slots
                    .pages
                    .get(f as usize)
                    .copied()
                    .filter(|id| !id.is_null());
                let Some(id) = id.filter(|id| {
                    !slots.published.get(f as usize).copied().unwrap_or(false)
                        && self.pool.meta(leaf, *id).node.is_none()
                        && self.pool.meta(leaf, *id).refcnt == 1
                }) else {
                    self.stats.tail_outcomes.skip_page += 1;
                    return None;
                };
                srcs.push((leaf, id));
            }
        }
        Some(srcs)
    }

    /// The tail a `len`-token prompt can resume from: one cached under the
    /// prompt's deepest full page whose `Full` and `Window` pages are resident,
    /// whose tokens match the prompt and that leaves at least one token to
    /// compute. `path` covers the prompt's full pages (capped like a hit).
    pub(super) fn find_tail(
        &self,
        tokens: &[u32],
        media: &[page_hash::MediaHashSpan],
        keys: &[PageKey],
        path: &[Option<NodeIdx>],
        len: u32,
    ) -> Result<TailHit, TailMiss> {
        if !self.tails_enabled() || path.is_empty() {
            return Err(TailMiss::NoProbe);
        }
        let page = self.plan.page_size;
        let cap = u32::try_from(path.len()).expect("path");
        // The deepest depth every Full/Window leaf can hit at.
        let kv_rules: SmallVec<[_; 8]> = self
            .rules
            .iter()
            .copied()
            .filter(|r| self.plan.leaf(r.leaf).class.kind() != LeafKind::Recurrent)
            .collect();
        let f = super::hit::joint_hit(&kv_rules, cap, len, &|l, p| {
            self.counts_as_device_hit(path, l, p)
        });
        if f == 0 || path.get(f as usize - 1).copied().flatten().is_none() {
            return Err(TailMiss::NoProbe);
        }
        // One probe into the parent's tail slot, one hash of at most a page
        // of tokens: O(1) in the index size and the parent's fanout.
        let start = (f * page) as usize;
        let parent_key = keys[f as usize - 1];
        let Some(child) = self.chain.lookup(tail_slot_key(parent_key, start)) else {
            // One more O(1) probe, to tell a missing tail from a short hit.
            let deeper = keys.get(f as usize).is_some_and(|k| {
                self.chain
                    .lookup(tail_slot_key(*k, start + page as usize))
                    .is_some()
            });
            return Err(if deeper {
                TailMiss::PageShort
            } else {
                TailMiss::NoSlot
            });
        };
        let node = self.chain.node(child);
        let tl = u32::from(node.tail);
        if tl == 0 || f * page + tl >= len {
            return Err(TailMiss::TooLong);
        }
        if node.tail_check
            != tail_check(
                &tokens[start..start + tl as usize],
                start,
                media,
                parent_key,
            )
        {
            return Err(TailMiss::Check);
        }
        let mut srcs: SmallVec<[(LeafId, LittleId); 4]> = SmallVec::new();
        for leaf in self.tail_leaves() {
            let id = node.local_page(leaf).ok_or(TailMiss::Pages)?;
            let m = self.pool.meta(leaf, id);
            if m.state == PageState::Pristine || m.bucket == Bucket::Dead || m.dead_pending {
                return Err(TailMiss::Pages);
            }
            srcs.push((leaf, id));
        }
        Ok(TailHit {
            pages: f,
            len: tl,
            node: child,
            srcs,
        })
    }

    /// `id`'s last step consumed `extra` tokens past its committed depth (a
    /// speculative window the caller cut at a stop token or the output cap,
    /// after the device fed it). Recorded and applied at release, so it may
    /// come before or after the caller's final commit of that step; empty
    /// `extra` means not known. O(`extra`).
    pub fn consumed_past_commit(&mut self, id: ReqId, extra: &[u32]) {
        if let Some(req) = self.reqs.get_mut(&id) {
            req.past_commit = Some(extra.iter().copied().collect());
        }
    }

    /// At release, with the final commit in: when the tokens consumed past
    /// it stay inside the tail's page and the recurrent state retired
    /// speculatively at the committed depth, the tail takes them (the state,
    /// the paged leaves' KV, since the forward wrote every input, and the
    /// tokens then agree at the deeper end). Otherwise no tail publishes.
    pub(super) fn apply_past_commit(&mut self, req: &mut RequestKv) {
        let Some(extra) = req.past_commit.take() else {
            return;
        };
        let page = self.plan.page_size as usize;
        let d = req.computed as usize;
        let n = extra.len();
        let fits = n > 0
            && d % page + n < page
            && req.tail_lo == d / page * page
            && req.tail_lo + req.tail_tokens.len() == d
            && req
                .rec
                .iter()
                .all(|rec| rec.speculative && rec.spec_retired_tokens == Some(req.computed));
        if !fits {
            req.state_past_tokens = true;
            return;
        }
        let n = u32::try_from(n).expect("inside a page");
        req.tail_tokens.extend_from_slice(&extra);
        req.computed += n;
        for rec in &mut req.rec {
            rec.spec_retired_tokens = Some(req.computed);
        }
    }

    /// A page of a tail went: the tail cannot serve a hit without it, so its
    /// other pages go `Dead`.
    pub(super) fn tail_page_lost(&mut self, node: NodeIdx) {
        if self.chain.node(node).tail == 0 {
            return;
        }
        let rest: SmallVec<[(LeafId, LittleId); 4]> =
            self.chain.node(node).local().iter().copied().collect();
        for (leaf, id) in rest {
            let m = self.pool.meta(leaf, id);
            if m.state == PageState::Evictable {
                if m.bucket != Bucket::Dead {
                    self.pool.requeue(leaf, id, Bucket::Dead);
                }
            } else {
                self.pool.meta_mut(leaf, id).dead_pending = true;
            }
        }
    }
}
