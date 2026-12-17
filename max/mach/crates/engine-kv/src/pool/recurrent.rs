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
//! Recurrent state as pages: live and successor pages, checkpoint rungs, and
//! the two-phase stamp/retire machine (design 5.1, 5.2).
//!
//! A request holds one live page per leaf of a recurrent group (the coupled
//! conv and state leaves) plus, with prefix caching on, a successor page taken
//! lazily when a rung is first due. A rung is published at a page boundary
//! without copying the live page: at the stamp of the forward that lands on
//! the boundary the request records `pending = {A, depth, forward}`; at the
//! stamp of the *next* forward the live pages are redirected to the successor
//! `B` with a `Copy(A -> B)` ordered between the two forwards; and only at the
//! retire of the first forward is `A` published, as an immutable shared
//! cached page. A stamped forward always runs: a launch error exits the
//! engine. Under speculative decode a verify row commits only its accepted
//! prefix, so a speculative stamp's end is the row's query width, not the
//! depth the recurrence consumes, and it schedules no rung. A prompt row in
//! a verify batch is the exception: it is stamped non-speculatively and its
//! drafts come off in the stamp through `discarded_tail`, so its chunk end is a
//! real depth and publishes like any other prefill forward. A request
//! whose rows ran speculatively publishes no terminal rung at release:
//! under speculation the pool checkpoints only boundaries a
//! non-speculative forward produced.

use std::collections::VecDeque;

use smallvec::SmallVec;

use super::{
    Demand, Engine,
    evict::Bucket,
    ops::{CopyDir, Op},
    prefix_index::NodeIdx,
    request::{ReqState, RequestKv},
    slab::PageState,
    spec::{LeafId, LeafKind, LittleId, ReqId},
    tier::{RungSaves, TierBits},
};

/// A stamped-but-unretired rung (or a retired one awaiting its redirect).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingRung {
    /// The pages being published, one per leaf of the group.
    pub pages: SmallVec<[LittleId; 2]>,
    pub depth_pages: u32,
    pub forward: u64,
    /// `live` already moved off these pages; the request's reference on them
    /// is held here, until the rung publishes or is dropped.
    pub redirected: bool,
    /// Published at retire; the pages are still the live ones until the next
    /// stamp redirects.
    pub published: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecState {
    /// The pages the graph writes, one per leaf of the group.
    pub live: SmallVec<[LittleId; 2]>,
    /// The transfer writes this pair before its first forward.
    pub landing: bool,
    /// Priced in the admission demand, taken lazily when a rung is first due.
    pub successor: Option<SmallVec<[LittleId; 2]>>,
    pub pending: VecDeque<PendingRung>,
    /// The rung this request restored from; held until the first retire so
    /// the restore copy cannot race an eviction.
    pub restore_from: Option<SmallVec<[LittleId; 2]>>,
    /// While a tier load is in flight: the local rung to fall back to.
    pub fallback: Option<SmallVec<[LittleId; 2]>>,
    /// Tokens the live state has consumed once every stamped forward retires.
    pub depth_tokens: u32,
    /// Tokens the live state has consumed as of the last *retired* forward:
    /// the only depth a terminal rung may publish (design 5.1, 5.2).
    pub retired_tokens: u32,
    /// After the retire of a speculative last stamp with nothing else in
    /// flight: the depth the caller committed at that retire, which is what
    /// the live state consumed (a verify row commits its accepted prefix).
    /// The exact end an exact-end tail may checkpoint; `None` otherwise.
    pub spec_retired_tokens: Option<u32>,
    /// Whether the last stamped forward speculated. A speculative stamp's
    /// `end_tokens` is the row's full query width, not the depth the
    /// recurrence consumes (a verify row commits only its accepted
    /// prefix), so a rung whose depth is not known to be exact publishes
    /// nothing — not at stamp, and not from `retired_tokens` at release.
    /// A prompt row in a verify batch is stamped non-speculatively: its
    /// drafts come off in the stamp through `discarded_tail`, so its
    /// chunk end is exact and publishes.
    pub speculative: bool,
    /// Stamped forwards not yet retired, with the depth each ends at.
    pub inflight: VecDeque<(u64, u32)>,
    pub last_rung_pages: u32,
    /// The deepest rung this request published, in pages: the one a tier
    /// taking only the deepest generated rung saves at release. Unlike
    /// `last_rung_pages`, a terminal rung moves it and a skipped one does not.
    pub deepest_published_pages: u32,
    /// Generated-token rungs below this depth are already demoted, so each
    /// new one demotes only the depths since: O(new pages).
    pub demoted_through: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Prefill,
    Decode,
}

/// Forwards numbered from here are warmup forwards: boot warmup and graph
/// capture stamp the requests they claim with them, run them, and release
/// the claims without a retire. Served forwards number below it. What waits
/// for stamped forwards to retire (compaction) ignores these.
pub const WARMUP_FORWARD_BASE: u64 = 1 << 62;

/// One forward of one request, stamped at step build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stamp {
    pub id: ReqId,
    pub forward: u64,
    /// Tokens the live state will have consumed once this forward retires.
    pub end_tokens: u32,
    pub phase: Phase,
    /// The row speculates (the accepted length is not known at stamp).
    pub speculative: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StampOutcome {
    /// The forward's end is a rung boundary and a rung will publish at retire.
    pub rung_scheduled: bool,
    /// A rung was due but no successor page could be taken: skipped.
    pub rung_skipped: bool,
    /// The live pages were redirected to the successor.
    pub redirected: bool,
}

impl Engine {
    /// The shallowest rung depth, in pages, whose page holds a generated
    /// token: one past every page the prompt fills.
    pub(super) fn first_generated_depth(&self, prompt_len: u32) -> u32 {
        prompt_len / self.plan.page_size + 1
    }

    /// The deepest prompt-end boundary strictly below `prompt_len`, in pages.
    pub(super) fn prompt_end_pages(&self, prompt_len: u32) -> u32 {
        (prompt_len.saturating_sub(1)) / self.plan.page_size
    }

    /// Whether the rung policy wants a rung at page boundary `b` (design 5.2):
    /// a checkpoint of the request ([`Engine::checkpoint_between`]).
    ///
    /// A rung publishes only where a forward ends; [`Engine::chunk_hint`]
    /// cuts prefill only at the prompt end, so a ladder boundary a forward
    /// steps over publishes nothing.
    pub(super) fn rung_due(&self, req: &RequestKv, b: u32) -> bool {
        b > 0 && self.checkpoint_between(req.prompt_len, req.branch_pages, b - 1, b)
    }

    /// Prefill chunk end for request `id` asked to run to `want_end`, main's
    /// `clamp_prefill_to_state_boundary`: a prompt that does not end on a
    /// page boundary is cut once, at its last page boundary, so the forward
    /// ends there and the prompt-end rung lands; the tail runs in the next
    /// step. A page-aligned prompt is never cut (its rung is its full depth),
    /// nor is any chunk short of the boundary, nor one past a rung already at
    /// or beyond it (a restore). Ladder rungs never cut a chunk.
    #[must_use]
    pub fn chunk_hint(&self, id: ReqId, want_end: u32) -> u32 {
        let Some(req) = self.reqs.get(&id) else {
            return want_end;
        };
        let Some(rec) = req.rec.first() else {
            return want_end;
        };
        let page = self.plan.page_size;
        let branch = req.branch_pages * page;
        if self.plan.prefix_caching
            && branch > rec.depth_tokens
            && req.branch_pages > rec.last_rung_pages
            && want_end > branch
        {
            // End a forward at the branch point so its rung lands.
            return branch;
        }
        if !self.plan.prefix_caching || req.prompt_len.is_multiple_of(page) {
            return want_end;
        }
        let boundary = req.prompt_len / page * page;
        if boundary <= rec.depth_tokens
            || boundary / page <= rec.last_rung_pages
            || want_end <= boundary
        {
            return want_end;
        }
        boundary
    }

    /// Stamp one forward at step build (design 5.1). See the module docs for
    /// the machine; at most one rung is pending per forward in flight.
    pub fn stamp(&mut self, s: &Stamp) -> StampOutcome {
        let mut out = StampOutcome::default();
        self.compactor.stamped(s.forward);
        let Some(mut req) = self.reqs.remove(&s.id) else {
            return out;
        };
        if req.state != ReqState::Active {
            // A loading request is never stamped (design 4.4); ignore and count.
            self.stats.stamps_ignored += 1;
            self.reqs.insert(s.id, req);
            return out;
        }
        req.last_stamped_forward = Some(s.forward);
        let page = self.plan.page_size;
        for g in 0..self.rec_groups.len() {
            // Redirect off a pending (stamped or retired) rung's pages.
            if let Some(pos) = req.rec[g].pending.iter().position(|p| !p.redirected) {
                self.redirect(&mut req, g, pos);
                out.redirected = true;
            }
            req.rec[g].depth_tokens = s.end_tokens;
            req.rec[g].speculative = s.speculative;
            req.rec[g].spec_retired_tokens = None;
            req.rec[g].inflight.push_back((s.forward, s.end_tokens));
            let boundary = s.end_tokens.is_multiple_of(page) && s.end_tokens > 0;
            let depth_pages = s.end_tokens / page;
            // A speculative stamp's end is the row's query width, not the
            // depth its recurrence consumes: a verify row commits only its
            // accepted prefix. No rung is scheduled from an inexact depth —
            // the pairing invariant would drop it at retire anyway, after
            // the successor copy and the redirect have already been spent.
            let known_at_stamp = !s.speculative;
            // A non-speculative decode step that fills a page is a rung too
            // (decision I10): main snapshots every boundary its decode lands
            // on and publishes the deepest at termination, which is what the
            // next turn of a conversation extends.
            if boundary
                && known_at_stamp
                && self.plan.prefix_caching
                && depth_pages > req.rec[g].last_rung_pages
                && (s.phase == Phase::Decode || self.rung_due(&req, depth_pages))
            {
                if self.take_successor(&mut req, g) {
                    let pages = req.rec[g].live.clone();
                    req.rec[g].pending.push_back(PendingRung {
                        pages,
                        depth_pages,
                        forward: s.forward,
                        redirected: false,
                        published: false,
                    });
                    req.rec[g].last_rung_pages = depth_pages;
                    out.rung_scheduled = true;
                } else {
                    out.rung_skipped = true;
                }
            }
        }
        self.reqs.insert(s.id, req);
        out
    }

    /// Live := successor, with `Copy(A -> B)` between the forwards.
    fn redirect(&mut self, req: &mut RequestKv, g: usize, pos: usize) {
        let group = self.rec_groups[g].clone();
        let succ = req.rec[g]
            .successor
            .take()
            .expect("a pending rung holds its successor");
        let a = req.rec[g].live.clone();
        for (i, leaf) in group.iter().enumerate() {
            self.queue_op(Op::Copy {
                leaf: *leaf,
                src: a[i],
                dst: succ[i],
                dir: CopyDir::OutOfLive,
            });
        }
        req.rec[g].live = succ;
        let published = {
            let pend = &mut req.rec[g].pending[pos];
            pend.redirected = true;
            pend.published
        };
        if published {
            // Already a shared immutable page: the request lets go of it.
            let pend = req.rec[g].pending.remove(pos).expect("position is valid");
            for (i, leaf) in group.iter().enumerate() {
                self.release_page(*leaf, pend.pages[i]);
            }
        }
    }

    /// Take the successor pages of group `g` if absent. A failure (even after
    /// eviction) skips the rung and never preempts anything.
    fn take_successor(&mut self, req: &mut RequestKv, g: usize) -> bool {
        if req.rec[g].successor.is_some() {
            return true;
        }
        let group = self.rec_groups[g].clone();
        let mut d = Demand::zeros(self.plan.leaves.len());
        for leaf in &group {
            d.add(*leaf, 1);
        }
        let Some(mut grant) = self.plan_demand(&d, &[]) else {
            return false;
        };
        let mut got: SmallVec<[LittleId; 2]> = SmallVec::new();
        for leaf in &group {
            if let Ok(id) = self.alloc_granted(*leaf, &mut grant) {
                got.push(id);
            } else {
                debug_assert!(false, "the exact plan promised this allocation");
                for (l, id) in group.iter().zip(&got) {
                    self.release_page(*l, *id);
                }
                return false;
            }
        }
        req.rec[g].successor = Some(got);
        true
    }

    /// Every full leaf holds a resident page for chain pages `0..depth`
    /// (the pairing invariant: a rung is published only if the KV prefix it
    /// makes reusable is committed).
    pub(super) fn pairing_ok(&self, keys: &[page_hash::PageKey], depth: u32) -> bool {
        self.paired(keys, 0, depth)
    }

    /// [`Engine::pairing_ok`] for a request's rung, extending the depth it
    /// last proved paired: O(new pages) until a `Full` page anywhere is lost,
    /// which may have unpaired it, then O(depth) once.
    fn pairing_ok_for(&self, req: &mut RequestKv, depth: u32) -> bool {
        if req.paired.1 != self.full_loss_epoch {
            req.paired = (0, self.full_loss_epoch);
        }
        if !self.paired(&req.keys, req.paired.0.min(depth), depth) {
            return false;
        }
        req.paired.0 = req.paired.0.max(depth);
        true
    }

    /// Whether chain pages `lo..hi` hold a page of every cached `Full` leaf.
    pub(super) fn paired(&self, keys: &[page_hash::PageKey], lo: u32, hi: u32) -> bool {
        hi as usize <= keys.len() && self.paired_prefix(keys, lo, hi) == hi
    }

    /// The end of the paired run starting at `lo`, capped at `hi`. A failed
    /// check still proves the pages before the first missing `Full` page.
    pub(super) fn paired_prefix(&self, keys: &[page_hash::PageKey], lo: u32, hi: u32) -> u32 {
        let Some(run) = keys.get(lo as usize..hi as usize) else {
            return lo;
        };
        // Sparse window/recurrent-only pools need no older hash entries:
        // only Full leaves require every earlier page to remain resident.
        if self
            .plan
            .leaves
            .iter()
            .all(|l| l.class.kind() != LeafKind::Full || !l.class.cacheable())
        {
            return hi;
        }
        for (page, key) in (lo..hi).zip(run) {
            if !self.chain.lookup(*key).is_some_and(|n| {
                let node = self.chain.node(n);
                self.plan
                    .leaves
                    .iter()
                    .filter(|l| l.class.kind() == LeafKind::Full && l.class.cacheable())
                    .all(|l| node.local_page(l.id).is_some())
            }) {
                return page;
            }
        }
        hi
    }

    /// Publish `pages` as the rung at `depth` for group `g`. All-or-nothing:
    /// a duplicate (the node already holds a rung) leaves the pages private.
    fn publish_rung(
        &mut self,
        req: &mut RequestKv,
        g: usize,
        pages: &[LittleId],
        depth: u32,
    ) -> bool {
        if depth == 0
            || !self.pairing_ok_for(req, depth)
            || req.keys[depth as usize - 1].is_uncommitted()
        {
            return false;
        }
        let group = self.rec_groups[g].clone();
        let node = self.ensure_node(req.id, &req.keys, depth - 1);
        if group
            .iter()
            .any(|l| self.chain.node(node).local_page(*l).is_some())
        {
            self.chain.prune(node);
            return false;
        }
        let key = self.chain.node(node).key;
        for (i, leaf) in group.iter().enumerate() {
            let stamp = self.tick();
            self.chain.attach(node, *leaf, pages[i]);
            let m = self.pool.meta_mut(*leaf, pages[i]);
            m.node = Some(node);
            m.bucket = Bucket::Default;
            m.stamp = stamp;
            if self.cfg.record_events {
                self.page_log.push(super::PageEvent::Published {
                    leaf: *leaf,
                    key,
                    page_index: depth - 1,
                    id: pages[i],
                });
            }
        }
        self.stats.rungs_published += 1;
        req.rec[g].deepest_published_pages = req.rec[g].deepest_published_pages.max(depth);
        if depth == self.prompt_end_pages(req.prompt_len) {
            self.demote_dominated(req, g, depth);
        }
        // A rung in generated tokens supersedes the request's shallower ones
        // there (main keeps only its deepest decode snapshot); the prompt's
        // own rungs stay.
        let first = self.first_generated_depth(req.prompt_len);
        if depth > first {
            let lo = first.max(req.rec[g].demoted_through);
            self.demote_range(req, g, lo, depth, false);
            req.rec[g].demoted_through = depth;
        }
        let waits = self.rung_waits_for_release(req, node, depth);
        for (i, leaf) in group.iter().enumerate() {
            if waits {
                let m = self.pool.meta_mut(*leaf, pages[i]);
                debug_assert_eq!(m.state, PageState::Active, "a rung publishes active");
                m.tier = m.tier.with(TierBits::HELD_BACK);
            } else {
                self.stage_write_through(*leaf, node, depth - 1, pages[i], req.prompt_len);
            }
        }
        true
    }

    /// Whether a [`RungSaves::PromptAndDeepestGenerated`] tier waits for
    /// `req`'s release to take its rung at `depth` pages (entry `node`): one
    /// in generated tokens, of which it takes only the deepest, or the
    /// prompt-end one, which a deeper rung of the request usually
    /// supersedes. A ladder anchor or a branch point there is what other
    /// requests resume from, so it writes through.
    fn rung_waits_for_release(&self, req: &RequestKv, node: NodeIdx, depth: u32) -> bool {
        if self.tier.rungs != RungSaves::PromptAndDeepestGenerated {
            return false;
        }
        depth >= self.first_generated_depth(req.prompt_len)
            || (depth >= self.prompt_end_pages(req.prompt_len)
                && !self.is_ladder_anchor(depth)
                && !self.is_branch_point(req, node, depth))
    }

    /// Whether `depth` pages is a ladder anchor, a multiple of `4C` the
    /// ladder prune keeps (design 5.2).
    fn is_ladder_anchor(&self, depth: u32) -> bool {
        depth.is_multiple_of(4 * self.checkpoint_period())
    }

    /// Whether `req`'s entry `node`, `depth` pages deep, is a branch point:
    /// where it diverged from a cached prefix, or an entry with a second
    /// child. Another branch through it resumes from its rung.
    pub(super) fn is_branch_point(&self, req: &RequestKv, node: NodeIdx, depth: u32) -> bool {
        depth == req.branch_pages || self.chain.page_children(node).nth(1).is_some()
    }

    /// A prompt-end rung dominates the shallower rungs of its chain where the
    /// chain does not branch, except the anchors at multiples of `4C` (the
    /// ladder prune of design 5.2). A rung at a branch point stays: it is what
    /// another branch through it resumes from, such as a shared system
    /// prompt's, and no rung of this request serves that branch.
    fn demote_dominated(&mut self, req: &RequestKv, g: usize, depth: u32) {
        self.demote_range(req, g, 1, depth, true);
    }

    /// A finished request with a published checkpoint past its prompt leaves
    /// a deeper rung and window for the next turn to resume from. Where the
    /// chain does not branch, that supersedes the prompt-end checkpoint. Its rungs go
    /// `Demoted`, still a hit for an identical resubmission until evicted.
    /// With [`super::EngineConfig::evict_superseded_prompt_end_windows`], its
    /// anchor window is evicted outright: the slots stay free in the window
    /// leaf's huge pages for its next allocation, where `Demoted` pages would
    /// keep those huge pages evictable for the other leaves to retype. The
    /// `4C` anchors, the stride's anchor windows, the terminal window and the
    /// window of the deepest branch point or hit below the prompt end stay.
    /// O(window pages + groups).
    pub(super) fn demote_superseded_prompt_end(&mut self, req: &RequestKv) {
        let page = self.plan.page_size;
        let pe = self.prompt_end_pages(req.prompt_len);
        let top = req.prompt_len / page;
        if !self.plan.prefix_caching || pe == 0 || req.computed / page <= top + 1 {
            return;
        }
        let branches = |e: &Self, q: u32| {
            q == req.branch_pages
                || req
                    .keys
                    .get(q as usize - 1)
                    .and_then(|k| e.chain.lookup(*k))
                    .is_some_and(|n| e.is_branch_point(req, n, q))
        };
        if (pe..=top).any(|q| q > 0 && branches(self, q)) {
            return;
        }
        if self
            .rec_groups
            .iter()
            .enumerate()
            .any(|(g, _)| req.rec[g].demoted_through <= top + 1)
        {
            return;
        }
        for g in 0..self.rec_groups.len() {
            self.demote_range(req, g, pe, top + 1, true);
        }
        if !self.cfg.evict_superseded_prompt_end_windows {
            return;
        }
        let period = self.checkpoint_period();
        let computed_pages = req.computed / page;
        for i in 0..self.plan.leaves.len() {
            let spec = &self.plan.leaves[i];
            let LeafKind::Window { tokens } = spec.class.kind() else {
                continue;
            };
            if !spec.class.cacheable() {
                continue;
            }
            let (leaf, w) = (spec.id, super::spec::window_pages(tokens, page));
            // The terminal window, which a window wider than the turn's
            // output overlaps with the prompt-end one, stays, and so does the
            // window of the deepest branch point or hit below the prompt end,
            // which a short prompt tail overlaps.
            let terminal = computed_pages.saturating_sub(w);
            let lo = pe.saturating_sub(w);
            let kept = (lo.max(1)..pe)
                .rev()
                .find(|&q| q == req.hit_pages || branches(self, q))
                .unwrap_or(0);
            for p in lo.max(kept)..top.min(terminal) {
                if (p + w) / period > p / period {
                    continue;
                }
                let Some(n) = req.keys.get(p as usize).and_then(|k| self.chain.lookup(*k)) else {
                    continue;
                };
                let Some(id) = self.chain.node(n).local_page(leaf) else {
                    continue;
                };
                let m = self.pool.meta(leaf, id);
                if m.bucket != Bucket::Default || m.dead_pending {
                    continue;
                }
                match m.state {
                    PageState::Evictable => self.evict_cached(leaf, id),
                    PageState::Active => {
                        let m = self.pool.meta_mut(leaf, id);
                        m.bucket = Bucket::Demoted;
                        m.window_checkpoint = false;
                    }
                    PageState::Pristine => {}
                }
            }
        }
    }

    /// Demote the rungs of group `g` on `req`'s chain at depths `lo..hi`,
    /// except the anchors at multiples of `4C` and, with `keep_branches`, the
    /// rungs of entries with more than one child.
    fn demote_range(&mut self, req: &RequestKv, g: usize, lo: u32, hi: u32, keep_branches: bool) {
        let group = self.rec_groups[g].clone();
        for q in lo..hi {
            if self.is_ladder_anchor(q) || q == req.branch_pages {
                continue;
            }
            let Some(n) = req
                .keys
                .get(q as usize - 1)
                .and_then(|k| self.chain.lookup(*k))
            else {
                continue;
            };
            if keep_branches && self.chain.page_children(n).nth(1).is_some() {
                // An earlier prune may have demoted it while the entry still
                // had one child; it serves the other branches now.
                self.promote_rungs(n, &group);
                continue;
            }
            for leaf in &group {
                let Some(id) = self.chain.node(n).local_page(*leaf) else {
                    continue;
                };
                // An unreachable rung stays `Dead`: demoting it would
                // outvalue it and break a swept subtree's invariant.
                let m = self.pool.meta(*leaf, id);
                if m.bucket == Bucket::Dead {
                    continue;
                }
                match m.state {
                    PageState::Evictable => self.pool.requeue(*leaf, id, Bucket::Demoted),
                    PageState::Active => self.pool.meta_mut(*leaf, id).bucket = Bucket::Demoted,
                    PageState::Pristine => {}
                }
            }
        }
    }

    /// Return the Demoted rung pages of entry `n` to `Default`; a `Dead` one
    /// stays, as its prefix is unreachable.
    fn promote_rungs(&mut self, n: NodeIdx, group: &[LeafId]) {
        for leaf in group {
            let Some(id) = self.chain.node(n).local_page(*leaf) else {
                continue;
            };
            let m = self.pool.meta(*leaf, id);
            if m.bucket != Bucket::Demoted {
                continue;
            }
            match m.state {
                PageState::Evictable => self.pool.requeue(*leaf, id, Bucket::Default),
                PageState::Active => self.pool.meta_mut(*leaf, id).bucket = Bucket::Default,
                PageState::Pristine => {}
            }
        }
    }

    /// Retire of forward `forward` (after it succeeded): publish the KV pages
    /// it completed (`commit`) and its pending rung, and let go of any rung
    /// this request restored from.
    pub fn retire(&mut self, id: ReqId, forward: u64, tokens: &[u32], computed: u32) {
        self.compactor.retired(forward);
        let Some(mut req) = self.reqs.remove(&id) else {
            return;
        };
        req.retired_through = Some(forward);
        // A retired forward's complete pages are the ones a sparse mirror
        // copies; `commit_req` below publishes them.
        self.stage_mirrors(&mut req, computed);
        let deferred = std::mem::take(&mut req.deferred_pages);
        for (last_reader, leaf, page) in deferred {
            if last_reader <= forward {
                self.release_page(leaf, page);
            } else {
                req.deferred_pages.push((last_reader, leaf, page));
            }
        }
        self.commit_req(&mut req, tokens, computed);
        self.dedup_completed(&mut req);
        for g in 0..self.rec_groups.len() {
            let group = self.rec_groups[g].clone();
            while let Some(&(f, end)) = req.rec[g].inflight.front() {
                if f > forward {
                    break;
                }
                req.rec[g].inflight.pop_front();
                req.rec[g].retired_tokens = end;
            }
            if req.rec[g].speculative && req.rec[g].inflight.is_empty() {
                req.rec[g].spec_retired_tokens = Some(computed);
            }
            if let Some(src) = req.rec[g].restore_from.take() {
                for (leaf, id) in group.iter().zip(src) {
                    self.release_page(*leaf, id);
                }
            }
            let Some(pos) = req.rec[g].pending.iter().position(|p| p.forward == forward) else {
                continue;
            };
            let pend = req.rec[g].pending[pos].clone();
            let published = self.publish_rung(&mut req, g, &pend.pages, pend.depth_pages);
            if pend.redirected {
                req.rec[g].pending.remove(pos);
                for (leaf, p) in group.iter().zip(&pend.pages) {
                    self.release_page(*leaf, *p);
                }
            } else if published {
                req.rec[g].pending[pos].published = true;
            } else {
                // Not published (pairing failed or a duplicate): the live page
                // stays the request's own and needs no redirect.
                req.rec[g].pending.remove(pos);
            }
        }
        self.reqs.insert(id, req);
        // A forward retiring may land a compaction's copies or retire the
        // last reader of its sources: settle now, so a drained huge page
        // becomes evictable for this step's admissions. O(1) without a drain.
        self.settle_compaction();
    }

    /// Publish the live state as a terminal rung when it sits on a page
    /// boundary at the *retired* depth and no forward is in flight (design
    /// 5.2): a forward still in flight never contributes to a terminal rung.
    /// A request whose last stamp speculated publishes none: its
    /// `retired_tokens` is the row's query width, not the depth its
    /// recurrence consumed, so the live state sits at a depth the boundary
    /// check cannot name. Checkpointing decode-produced positions under
    /// speculation is out of the prefix-caching V1 scope; restoring them
    /// needs the verify ring's record at the boundary, which is V2.
    pub(super) fn terminal_rung(&mut self, req: &mut RequestKv) {
        if !self.plan.prefix_caching || req.state != ReqState::Active {
            return;
        }
        let page = self.plan.page_size;
        for g in 0..self.rec_groups.len() {
            let rec = &req.rec[g];
            if rec.live.is_empty() || rec.speculative {
                continue;
            }
            // Only a retired forward may publish: an unretired one is still
            // writing the live pages (design 5.1).
            let d = rec.retired_tokens;
            if !rec.inflight.is_empty()
                || d == 0
                || !d.is_multiple_of(page)
                || rec
                    .pending
                    .iter()
                    .any(|p| !p.published || p.pages == rec.live)
            {
                continue;
            }
            let live = rec.live.clone();
            self.publish_rung(req, g, &live, d / page);
        }
    }

    /// Visit every page reference the recurrent state of `req` owns.
    pub(super) fn rec_refs(&self, req: &RequestKv, mut f: impl FnMut(LeafId, LittleId)) {
        for (g, rec) in req.rec.iter().enumerate() {
            let group = &self.rec_groups[g];
            let mut each = |pages: &SmallVec<[LittleId; 2]>| {
                for (leaf, id) in group.iter().zip(pages) {
                    f(*leaf, *id);
                }
            };
            each(&rec.live);
            if let Some(s) = &rec.successor {
                each(s);
            }
            if let Some(s) = &rec.restore_from {
                each(s);
            }
            if let Some(s) = &rec.fallback {
                each(s);
            }
            for p in &rec.pending {
                if p.redirected && !p.published {
                    each(&p.pages);
                }
            }
        }
    }
}
