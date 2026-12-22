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
//! the two-phase stamp/retire machine.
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
//!
//! A plan whose recurrent groups write in-forward checkpoints
//! ([`Plan::checkpoint_slots`](super::geometry::Plan::checkpoint_slots))
//! also publishes rungs at page boundaries *inside* a prefill forward: its
//! branch point and its prompt's last page boundary, which a forward would
//! otherwise have to end on. The stamp takes a fresh page per leaf for each
//! such boundary and records it as a pending rung the request already holds
//! apart from its live pages; the graph writes the state as of the boundary
//! into the pages of a [`InForwardCheckpoint::Written`] leaf
//! (`checkpoint_tokens`, `checkpoint_row_ids`), and the pool zeroes those of
//! an [`InForwardCheckpoint::EmptyAtPageBoundary`] one; the forward's retire
//! publishes it like any rung. Only a forward whose start is a multiple of
//! every written leaf's granularity
//! ([`Plan::checkpoint_granularity`](super::geometry::Plan::checkpoint_granularity))
//! checkpoints inside, so every offset from the row's first token to a page
//! boundary is one each leaf can write: the spec checks that each
//! granularity divides the page. A granularity of 1 (a position-indexed conv
//! ring) lets a forward that resumes inside a page, from an exact-end tail,
//! checkpoint inside too.

use std::collections::VecDeque;

use smallvec::SmallVec;

use super::{
    Demand, Engine,
    evict::Bucket,
    ops::{CopyDir, Op},
    prefix_index::NodeIdx,
    request::{ReqState, RequestKv},
    slab::PageState,
    spec::{InForwardCheckpoint, LeafClass, LeafId, LeafKind, LittleId, ReqId},
    tier::{RungSaves, TierBits},
};

/// Why a rung was published, recorded on its pages so a restore can say
/// which checkpoints the next turns of a workload resume from
/// (`max.kv.events{event="rungs_restored_<kind>"}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RungKind {
    /// The deepest page boundary strictly below the prompt end.
    PromptEnd,
    /// The whole prompt, when it ends on a page boundary.
    AlignedPrompt,
    /// A branch point inside the prompt.
    Branch,
    /// A ladder rung on the checkpoint period inside the prompt.
    Ladder,
    /// A decode page boundary in generated tokens.
    Decode,
    /// The terminal rung published at release or preemption.
    Terminal,
    /// A rung landed from a tier or a peer replica, whose publisher's
    /// reason this pool does not know.
    Loaded,
    /// The recurrent state of an exact-end tail (`tail.rs`).
    Tail,
}

impl RungKind {
    pub const ALL: [RungKind; 8] = [
        RungKind::PromptEnd,
        RungKind::AlignedPrompt,
        RungKind::Branch,
        RungKind::Ladder,
        RungKind::Decode,
        RungKind::Terminal,
        RungKind::Loaded,
        RungKind::Tail,
    ];

    /// This kind's slot in `Stats::rungs_restored_by_kind`, its position in
    /// [`Self::ALL`]. Exhaustive, so a new kind must take a slot.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            RungKind::PromptEnd => 0,
            RungKind::AlignedPrompt => 1,
            RungKind::Branch => 2,
            RungKind::Ladder => 3,
            RungKind::Decode => 4,
            RungKind::Terminal => 5,
            RungKind::Loaded => 6,
            RungKind::Tail => 7,
        }
    }

    /// The `max.kv.events` name of a restore of this kind.
    #[must_use]
    pub const fn restored_event(self) -> &'static str {
        match self {
            RungKind::PromptEnd => "rungs_restored_prompt_end",
            RungKind::AlignedPrompt => "rungs_restored_aligned_prompt",
            RungKind::Branch => "rungs_restored_branch",
            RungKind::Ladder => "rungs_restored_ladder",
            RungKind::Decode => "rungs_restored_decode",
            RungKind::Terminal => "rungs_restored_terminal",
            RungKind::Loaded => "rungs_restored_loaded",
            RungKind::Tail => "rungs_restored_tail",
        }
    }
}

/// A rung a forward publishes from inside ([`Engine::inside_rungs`]): its
/// depth in tokens and, per leaf of every recurrent group in group order, its
/// page, `None` for a group that skipped it.
pub type InsideRung = (u32, SmallVec<[Option<LittleId>; 4]>);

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
    /// Fresh pages the forward writes the state into at a page boundary
    /// inside it; never the live ones, so `redirected` from the start.
    pub in_forward: bool,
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
    /// the only depth a terminal rung may publish.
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
    /// Tokens the live state has consumed when this forward starts.
    pub start_tokens: u32,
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
    /// Rungs scheduled at page boundaries inside the forward, per group.
    pub in_forward: u32,
    /// Rungs due inside the forward that a group took no pages for, per
    /// group: skipped.
    pub in_forward_skipped: u32,
    /// The live pages were redirected to the successor.
    pub redirected: bool,
}

impl Engine {
    /// The pages a `prompt_len`-token prompt fills: the depth of its prompt
    /// checkpoint, where the next turn of its conversation resumes. For a
    /// prompt that ends inside a page it is the boundary [`Engine::chunk_hint`]
    /// cuts the prefill at; for one that ends on a boundary, the whole prompt.
    /// The one page-boundary primitive the prompt-end depths below derive
    /// from.
    pub(super) fn prompt_checkpoint_pages(&self, prompt_len: u32) -> u32 {
        prompt_len / self.plan.page_size
    }

    /// The shallowest rung depth, in pages, whose page holds a generated
    /// token: one past every page the prompt fills.
    pub(super) fn first_generated_depth(&self, prompt_len: u32) -> u32 {
        self.prompt_checkpoint_pages(prompt_len) + 1
    }

    /// The deepest prompt-end boundary strictly below `prompt_len`, in pages:
    /// the deepest a resubmission of the same prompt can hit, as a hit leaves
    /// at least one token to compute. The prompt checkpoint for a prompt that
    /// ends inside a page, one page lower for one that ends on a boundary.
    pub(super) fn prompt_end_pages(&self, prompt_len: u32) -> u32 {
        self.prompt_checkpoint_pages(prompt_len.saturating_sub(1))
    }

    /// Whether the rung policy wants a rung at page boundary `b`:
    /// a checkpoint of the request ([`Engine::checkpoint_between`]).
    ///
    /// A rung publishes only where a forward ends; [`Engine::chunk_hint`]
    /// cuts prefill only at the prompt end, so a ladder boundary a forward
    /// steps over publishes nothing.
    pub(super) fn rung_due(&self, req: &RequestKv, b: u32) -> bool {
        b > 0 && self.checkpoint_between(req.prompt_len, req.branch_pages, b - 1, b)
    }

    /// Prefill chunk end for request `id` asked to run to `want_end`.
    ///
    /// Where its forward can checkpoint inside ([`Engine::checkpoints_inside`]),
    /// a chunk that stops short of the prompt end stops on a page boundary,
    /// so the next one starts on one and can checkpoint inside too; nothing
    /// is cut for a rung. Otherwise a prompt that does not end on a page
    /// boundary is cut once, at its last page boundary, so the forward ends
    /// there and the prompt-end rung lands; the tail runs in the next step. A
    /// page-aligned prompt is never cut (its rung is its full depth), nor is
    /// any chunk short of the boundary, nor one past a rung already at or
    /// beyond it (a restore). Ladder rungs never cut a chunk.
    #[must_use]
    pub fn chunk_hint(&self, id: ReqId, want_end: u32) -> u32 {
        let Some(req) = self.reqs.get(&id) else {
            return want_end;
        };
        let Some(rec) = req.rec.first() else {
            return want_end;
        };
        let page = self.plan.page_size;
        if self.checkpoints_inside(rec.depth_tokens) {
            let aligned = want_end / page * page;
            return if want_end < req.prompt_len && aligned > rec.depth_tokens {
                aligned
            } else {
                want_end
            };
        }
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
        let boundary = self.prompt_checkpoint_pages(req.prompt_len) * page;
        if boundary <= rec.depth_tokens
            || boundary / page <= rec.last_rung_pages
            || want_end <= boundary
        {
            return want_end;
        }
        boundary
    }

    /// Whether a prefill forward starting at depth `start` publishes the rungs
    /// due inside it from inside: the plan's recurrent groups write
    /// in-forward checkpoints, and `start` is a multiple of their
    /// granularity, so each offset to a page boundary is one they write.
    #[must_use]
    pub fn checkpoints_inside(&self, start: u32) -> bool {
        self.plan.prefix_caching
            && self.plan.checkpoint_slots() > 0
            && start.is_multiple_of(self.checkpoint_granularity)
    }

    /// Whether the graph writes `leaf`'s in-forward checkpoints into rows the
    /// step names.
    #[must_use]
    pub fn leaf_writes_checkpoints(&self, leaf: LeafId) -> bool {
        matches!(
            self.plan.leaf(leaf).class,
            LeafClass::Recurrent {
                checkpoint: InForwardCheckpoint::Written { .. },
                rows: Some(_),
                ..
            }
        )
    }

    /// The prompt's last page boundary and its branch point, in that order
    /// and in tokens, that lie in `(start, end]`, are due, and are deeper
    /// than every group's last rung.
    fn due_boundaries(&self, req: &RequestKv, start: u32, end: u32) -> SmallVec<[u32; 2]> {
        let page = self.plan.page_size;
        let prompt_end =
            (!req.prompt_len.is_multiple_of(page)).then(|| req.prompt_len / page * page);
        let branch = Some(req.branch_pages * page);
        let last = req.rec.iter().map(|r| r.last_rung_pages).max().unwrap_or(0);
        let mut out = SmallVec::new();
        for x in [prompt_end, branch].into_iter().flatten() {
            if start < x
                && x <= end
                && x / page > last
                && self.rung_due(req, x / page)
                && !out.contains(&x)
            {
                out.push(x);
            }
        }
        out
    }

    /// The page boundaries, in tokens and ascending, strictly inside the
    /// prefill forward `s` of `req` at which every group publishes a rung
    /// from inside: its branch point and its prompt's last page boundary,
    /// where due. With more due than the plan's checkpoint slots, the prompt
    /// end comes first, since the next turn of a conversation resumes there.
    fn inside_boundaries(&self, req: &RequestKv, s: &Stamp) -> SmallVec<[u32; 2]> {
        if s.phase != Phase::Prefill || s.speculative || !self.checkpoints_inside(s.start_tokens) {
            return SmallVec::new();
        }
        let mut out = self.due_boundaries(req, s.start_tokens, s.end_tokens);
        out.retain(|x| *x < s.end_tokens);
        out.truncate(self.plan.checkpoint_slots() as usize);
        out.sort_unstable();
        out
    }

    /// Whether the prefill forward `s` of `req`, in a plan that checkpoints
    /// inside forwards, starts off the checkpoint granularity with a rung due
    /// in it, so only the cut [`Engine::chunk_hint`] makes at the boundary
    /// lands it.
    fn falls_back_to_the_cut(&self, req: &RequestKv, s: &Stamp) -> bool {
        s.phase == Phase::Prefill
            && !s.speculative
            && self.plan.prefix_caching
            && self.plan.checkpoint_slots() > 0
            && !s.start_tokens.is_multiple_of(self.checkpoint_granularity)
            && !self
                .due_boundaries(req, s.start_tokens, s.end_tokens)
                .is_empty()
    }

    /// Stamp one forward at step build. See the module docs for the machine:
    /// at most one rung is pending per forward in flight at its end, and up
    /// to the plan's checkpoint slots more at page boundaries inside it.
    pub fn stamp(&mut self, s: &Stamp) -> StampOutcome {
        let mut out = StampOutcome::default();
        self.compactor.stamped(s.forward);
        let Some(mut req) = self.reqs.remove(&s.id) else {
            return out;
        };
        if req.state != ReqState::Active {
            // A loading request is never stamped; ignore and count.
            self.stats.stamps_ignored += 1;
            self.reqs.insert(s.id, req);
            return out;
        }
        req.last_stamped_forward = Some(s.forward);
        let page = self.plan.page_size;
        let inside = self.inside_boundaries(&req, s);
        if self.falls_back_to_the_cut(&req, s) {
            self.stats.in_forward_cut_fallbacks += 1;
        }
        for g in 0..self.rec_groups.len() {
            // Redirect off a pending (stamped or retired) rung's pages.
            if let Some(pos) = req.rec[g].pending.iter().position(|p| !p.redirected) {
                self.redirect(&mut req, g, pos);
                out.redirected = true;
            }
            for &x in &inside {
                if let Some(pages) = self.take_rung_pages(g) {
                    req.rec[g].pending.push_back(PendingRung {
                        pages,
                        depth_pages: x / page,
                        forward: s.forward,
                        redirected: true,
                        published: false,
                        in_forward: true,
                    });
                    req.rec[g].last_rung_pages = x / page;
                    self.stats.rungs_in_forward += 1;
                    out.in_forward += 1;
                } else {
                    self.stats.rungs_in_forward_skipped += 1;
                    out.in_forward_skipped += 1;
                }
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
            // A non-speculative decode step that fills a page is a rung too:
            // the deepest one is what the next turn of a
            // conversation extends.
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
                        in_forward: false,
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

    /// The rungs `forward` publishes of `req` from inside, ascending, each with
    /// its depth in tokens and, per leaf of every group in group order, its
    /// page; `None` for a group that skipped that rung.
    #[must_use]
    pub fn inside_rungs(&self, req: &RequestKv, forward: u64) -> SmallVec<[InsideRung; 2]> {
        let page = self.plan.page_size;
        let mut out: SmallVec<[InsideRung; 2]> = SmallVec::new();
        for (g, rec) in req.rec.iter().enumerate() {
            for p in rec
                .pending
                .iter()
                .filter(|p| p.in_forward && p.forward == forward)
            {
                let depth = p.depth_pages * page;
                let found = out.iter().position(|(d, _)| *d == depth);
                let at = found.unwrap_or_else(|| {
                    let width: usize = self.rec_groups.iter().map(SmallVec::len).sum();
                    out.push((depth, SmallVec::from_elem(None, width)));
                    out.len() - 1
                });
                let first: usize = self.rec_groups[..g].iter().map(SmallVec::len).sum();
                for (i, id) in p.pages.iter().enumerate() {
                    out[at].1[first + i] = Some(*id);
                }
            }
        }
        out.sort_unstable_by_key(|(d, _)| *d);
        out
    }

    /// Fresh pages for one in-forward rung of group `g`, one per leaf, the
    /// pages of a leaf empty at a page boundary zeroed. `None`, and nothing
    /// taken, when they cannot be had even after eviction; the rung is then
    /// skipped and nothing is preempted.
    fn take_rung_pages(&mut self, g: usize) -> Option<SmallVec<[LittleId; 2]>> {
        let got = self.take_group_pages(g)?;
        for (leaf, id) in self.rec_groups[g].clone().iter().zip(&got) {
            let checkpoint = self.plan.leaf(*leaf).class.checkpoint();
            if checkpoint == InForwardCheckpoint::EmptyAtPageBoundary {
                self.queue_op(Op::Zero {
                    leaf: *leaf,
                    id: *id,
                });
            }
        }
        Some(got)
    }

    /// A fresh page of each of group `g`'s leaves, or `None`, and nothing
    /// taken, when they cannot be had even after eviction.
    fn take_group_pages(&mut self, g: usize) -> Option<SmallVec<[LittleId; 2]>> {
        let group = self.rec_groups[g].clone();
        let mut d = Demand::zeros(self.plan.leaves.len());
        for leaf in &group {
            d.add(*leaf, 1);
        }
        let Ok(mut grant) = self.room_for(&d, &[]) else {
            return None;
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
                return None;
            }
        }
        Some(got)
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
            // Already a shared immutable page: the request lets go of it,
            // unless it is the prompt checkpoint's rung.
            let pend = req.rec[g].pending.remove(pos).expect("position is valid");
            for (i, leaf) in group.iter().enumerate() {
                self.release_or_hold(req, *leaf, pend.pages[i]);
            }
        }
    }

    /// Take the successor pages of group `g` if absent. A failure (even after
    /// eviction) skips the rung and never preempts anything.
    fn take_successor(&mut self, req: &mut RequestKv, g: usize) -> bool {
        if req.rec[g].successor.is_some() {
            return true;
        }
        let Some(got) = self.take_group_pages(g) else {
            return false;
        };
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
        terminal: bool,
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
        let kind = self.rung_kind(req, depth, terminal);
        for (i, leaf) in group.iter().enumerate() {
            let stamp = self.tick();
            self.chain.attach(node, *leaf, pages[i]);
            let m = self.pool.meta_mut(*leaf, pages[i]);
            m.node = Some(node);
            m.bucket = Bucket::Default;
            m.stamp = stamp;
            m.rung_kind = Some(kind);
            #[cfg(any(test, feature = "testing"))]
            if self.cfg.record_events {
                self.page_log.push(super::PageEvent::Published {
                    leaf: *leaf,
                    key: self.chain.node(node).key,
                    page_index: depth - 1,
                    id: pages[i],
                    log_key: self.residency_log_key(node),
                });
            }
        }
        self.stats.rungs_published += 1;
        req.rec[g].deepest_published_pages = req.rec[g].deepest_published_pages.max(depth);
        if depth == self.prompt_end_pages(req.prompt_len) {
            self.demote_dominated(req, g, depth);
        }
        // A rung in generated tokens supersedes the request's shallower ones
        // there; the prompt's own rungs stay.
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

    /// Why `req` publishes a rung at `depth` pages: `terminal` at release or
    /// preemption, else what [`Engine::checkpoint_between`] or a decode page
    /// boundary made it due for. O(1).
    fn rung_kind(&self, req: &RequestKv, depth: u32, terminal: bool) -> RungKind {
        let page = self.plan.page_size;
        if terminal {
            RungKind::Terminal
        } else if depth >= self.first_generated_depth(req.prompt_len) {
            RungKind::Decode
        } else if depth == self.prompt_end_pages(req.prompt_len) {
            RungKind::PromptEnd
        } else if req.prompt_len.is_multiple_of(page) && depth == req.prompt_len / page {
            RungKind::AlignedPrompt
        } else if depth == req.branch_pages {
            RungKind::Branch
        } else {
            RungKind::Ladder
        }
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
    /// ladder prune keeps.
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
    /// ladder prune). A rung at a branch point stays: it is what
    /// another branch through it resumes from, such as a shared system
    /// prompt's, and no rung of this request serves that branch.
    fn demote_dominated(&mut self, req: &RequestKv, g: usize, depth: u32) {
        self.demote_range(req, g, 1, depth, true);
    }

    /// A finished request with a published checkpoint past its prompt leaves
    /// a deeper rung and window for the next turn to resume from. Where the
    /// chain does not branch, that supersedes the prompt-end checkpoint. Its rungs go
    /// `Demoted`, still a hit for an identical resubmission until evicted.
    /// The range starts at [`Engine::prompt_end_pages`], one below the
    /// checkpoint for a page-aligned prompt, since that is where such a
    /// resubmission resumes. A checkpoint small enough to hold
    /// ([`Engine::hold_eligible`]) stays: the next turn resumes there when its
    /// history drops or rewrites the reply. O(groups).
    pub(super) fn demote_superseded_prompt_end(&mut self, req: &RequestKv) {
        let page = self.plan.page_size;
        let pe = self.prompt_end_pages(req.prompt_len);
        let top = self.prompt_checkpoint_pages(req.prompt_len);
        if !self.plan.prefix_caching || pe == 0 || req.computed / page <= top + 1 {
            return;
        }
        if self.hold_eligible(req.prompt_len) {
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
    /// it completed (`commit`) and its pending rungs, and let go of any rung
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
                // A restored prompt checkpoint (an identical resubmission's)
                // is held like one this request published.
                for (leaf, id) in group.iter().zip(src) {
                    self.release_or_hold(&req, *leaf, id);
                }
            }
            // The forward's in-forward rungs, then its end rung, shallowest
            // first: the order `stamp` queued them in.
            let mut pos = 0;
            while pos < req.rec[g].pending.len() {
                if req.rec[g].pending[pos].forward != forward {
                    pos += 1;
                    continue;
                }
                let pend = req.rec[g].pending[pos].clone();
                let published =
                    self.publish_rung(&mut req, g, &pend.pages, pend.depth_pages, false);
                if pend.redirected {
                    req.rec[g].pending.remove(pos);
                    for (leaf, p) in group.iter().zip(&pend.pages) {
                        self.release_or_hold(&req, *leaf, *p);
                    }
                } else if published {
                    req.rec[g].pending[pos].published = true;
                    pos += 1;
                } else {
                    // Not published (pairing failed or a duplicate): the live
                    // page stays the request's own and needs no redirect.
                    req.rec[g].pending.remove(pos);
                }
            }
        }
        self.reqs.insert(id, req);
        // A forward retiring may land a compaction's copies or retire the
        // last reader of its sources: settle now, so a drained huge page
        // becomes evictable for this step's admissions. O(1) without a drain.
        self.settle_compaction();
    }

    /// Publish the live state as a terminal rung when it sits on a page
    /// boundary at the *retired* depth and no forward is in flight: a
    /// forward still in flight never contributes to a terminal rung.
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
            // writing the live pages.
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
            self.publish_rung(req, g, &live, d / page, true);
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
