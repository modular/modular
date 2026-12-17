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
//! Counters, usage, demand and `can_satisfy` (design 3.6, 3.7, 3.19).
//!
//! `can_satisfy` is exact. Shared units are huge pages that any leaf may take:
//! pristine pages and evictable ones (no held page, at least one cached). A
//! leaf `l` first uses free slots and cached pages of active huge pages (at
//! least one page held), then needs `ceil(rest / ratio_l)` shared units,
//! because a unit yields at most `ratio_l` pages of `l`. Units are fungible
//! across leaves and each leaf's minimum is independent, so a demand fits iff
//! `sum_l ceil(max(0, n_l - free_l - evict_l) / ratio_l) <= pristine +
//! evictable`. [`plan`] returns that verdict together with per-leaf shared-unit
//! budgets (a [`Grant`]); the allocator never takes more units for a leaf than
//! its budget, which makes allocation order-independent.

use std::collections::{BTreeMap, HashMap};

use smallvec::{SmallVec, smallvec};

use super::{
    evict::Bucket,
    geometry::Plan,
    slab::{PageState, Pool},
    spec::{LeafId, LeafKind, LittleId, window_reservation},
};

/// Little pages a request still needs, per leaf in spec order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Demand {
    pub pages: SmallVec<[u32; 8]>,
}

impl Demand {
    #[must_use]
    pub fn zeros(n: usize) -> Self {
        Demand {
            pages: smallvec![0; n],
        }
    }

    #[must_use]
    pub fn get(&self, leaf: LeafId) -> u32 {
        self.pages.get(leaf.index()).copied().unwrap_or(0)
    }

    pub fn add(&mut self, leaf: LeafId, n: u32) {
        if self.pages.len() <= leaf.index() {
            self.pages.resize(leaf.index() + 1, 0);
        }
        self.pages[leaf.index()] += n;
    }

    pub fn merge(&mut self, other: &Demand) {
        for (i, n) in other.pages.iter().enumerate() {
            self.add(LeafId(u16::try_from(i).expect("leaf index")), *n);
        }
    }

    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.pages.iter().all(|n| *n == 0)
    }
}

/// What one maximum-length request needs at once: every leaf, full context,
/// a recurrent live (+ successor when caching) page and its scratch pages
/// (boot check B, design 3.4).
#[must_use]
pub fn max_request_demand(plan: &Plan) -> Demand {
    let full = plan.max_seq_len.div_ceil(plan.page_size);
    let mut d = Demand::zeros(plan.leaves.len());
    for l in &plan.leaves {
        let n = match l.class.kind() {
            LeafKind::Full => full,
            // `grow_req` keeps a chunk's first-query window beside the pages it
            // fills: one page past a decode step's reservation.
            LeafKind::Window { tokens } => full.min(window_reservation(tokens, plan.page_size) + 1),
            LeafKind::Recurrent => 1 + u32::from(plan.prefix_caching),
            LeafKind::Scratch => 1,
            // Keyed by content, not by request: no token ever grows it.
            LeafKind::Embedding => 0,
        };
        d.add(l.id, n);
    }
    d
}

/// Huge pages an empty pool needs to cover `demand`: each leaf types its own,
/// at least its pinned one, whose null page takes a slot.
#[must_use]
pub fn huge_pages_needed(plan: &Plan, demand: &Demand) -> u64 {
    plan.leaves
        .iter()
        .map(|l| (u64::from(demand.get(l.id)) + 1).div_ceil(u64::from(l.ratio)))
        .sum()
}

/// How much of the pool's headroom is gone, in percent, as MAX's
/// KV-pressure valve reads it (its `jenga_cache_manager.pressure_pct`):
/// how many more copies of the pool's joint demand units the pool can
/// serve, each against the same pristine pool. A huge page is carved for
/// exactly one leaf, so every leaf's demand is charged against the same
/// huge pages and the leaves fill together or not at all — a per-leaf ratio
/// would credit the same pristine pages to every leaf. Two units, as
/// MAX's: one little page per full leaf (demand that grows with the
/// sequence), and one maximum request's pages per plateau leaf (window,
/// recurrent, scratch). The larger share gone wins.
///
/// `usage` is the pool's kept sums and `evictable` its evictable huge pages'
/// part of them: an evictable page's free and cached slots are shared, not the
/// leaf's own supply.
#[must_use]
#[allow(clippy::cast_precision_loss)] // page counts stay far below 2^52
pub fn pressure_pct(plan: &Plan, usage: &Usage, evictable: &[LeafUsage]) -> f64 {
    let per_request = max_request_demand(plan);
    // One unit per leaf kind, each a full-length vector keyed by leaf id
    // (0 for the leaves outside it), as MAX's per-kind dicts are keyed by
    // leaf id: a compacted per-kind list would pair positionally with the
    // wrong leaves in [`joint_multiple`], charging a mixed plan's window or
    // recurrent demand to its full leaf and truncating the plateau leaf
    // away. Full leaves take a page a row, plateau leaves one maximum
    // request's worth.
    let mut units: [Vec<u64>; 2] = [vec![0; plan.leaves.len()], vec![0; plan.leaves.len()]];
    for (i, l) in plan.leaves.iter().enumerate() {
        let plateau = !matches!(l.class.kind(), LeafKind::Full);
        units[usize::from(plateau)][i] = if plateau {
            u64::from(per_request.get(l.id))
        } else {
            1
        };
    }
    // Per leaf, the free and cached pages of active huge pages: an evictable
    // page's slots are shared supply, counted once in `shared`.
    let supply: Vec<u64> = plan
        .leaves
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let own = usage.leaves.get(i).copied().unwrap_or_default();
            let evictable = evictable.get(i).copied().unwrap_or_default();
            own.pristine.saturating_sub(evictable.pristine)
                + own.evictable.saturating_sub(evictable.evictable)
        })
        .collect();
    let shared = usage.pristine + usage.evictable;
    let mut out = 0.0f64;
    for unit in &units {
        if unit.iter().all(|&pages| pages == 0) {
            continue;
        }
        let now = joint_multiple(plan, unit, &supply, shared, false);
        let pristine = joint_multiple(plan, unit, &supply, shared, true);
        #[allow(clippy::cast_precision_loss)] // page counts stay far below 2^52
        let pct = 100.0 * (1.0 - now as f64 / u64::max(pristine, 1) as f64);
        out = out.max(pct);
    }
    out
}

/// The largest `m` for which the pool can serve `m` times `unit`:
/// against the pool as it stands (`supply` free or cached pages per leaf
/// and `shared` pristine or evictable huge pages) or, `at_capacity`, against
/// the same pool pristine (every huge page, no page held). As MAX's
/// `max_satisfiable_multiple`, by binary search over the exact check.
fn joint_multiple(
    plan: &Plan,
    unit: &[u64],
    supply: &[u64],
    shared: u64,
    at_capacity: bool,
) -> u64 {
    let budget = if at_capacity {
        u64::from(plan.huge_pages)
    } else {
        shared
    };
    let Some(mut hi) = plan
        .leaves
        .iter()
        .zip(unit)
        .filter(|&(_, &pages)| pages > 0)
        .map(|(l, &pages)| {
            let own = if at_capacity {
                0
            } else {
                supply.get(l.id.index()).copied().unwrap_or(0)
            };
            budget
                .saturating_mul(u64::from(l.ratio))
                .saturating_add(own)
                / pages
        })
        .min()
    else {
        return 0; // the unit asks nothing
    };
    let fits = |m: u64| {
        let mut total = 0u64;
        for (l, &pages) in plan.leaves.iter().zip(unit) {
            let need = m.saturating_mul(pages).saturating_sub(if at_capacity {
                0
            } else {
                supply.get(l.id.index()).copied().unwrap_or(0)
            });
            total += need.div_ceil(u64::from(l.ratio));
            if total > budget {
                return false;
            }
        }
        total <= budget
    };
    let mut lo = 0;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Per-leaf shared-unit budgets for one demand: the most pristine or evictable
/// huge pages the allocator may take for each leaf while serving it. The sum
/// never exceeds what exists, so leaves cannot starve each other whatever the
/// order of their allocations.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Grant {
    pub budget: SmallVec<[u32; 8]>,
    /// Pages of each leaf the demand still has to allocate.
    pub remaining: SmallVec<[u32; 8]>,
}

impl Grant {
    /// Shared units still available to `leaf`.
    #[must_use]
    pub fn units(&self, leaf: LeafId) -> u32 {
        self.budget.get(leaf.index()).copied().unwrap_or(0)
    }

    /// Whether `leaf` needs every unit it has left: its remaining pages beyond
    /// the `active` free and cached pages of its active huge pages fill them.
    /// Allocation then packs into active huge pages, so a request never
    /// spreads over more huge pages than its grant priced.
    #[must_use]
    pub fn tight(&self, leaf: LeafId, active: u64, ratio: u32) -> bool {
        let remaining = u64::from(self.remaining.get(leaf.index()).copied().unwrap_or(0));
        u64::from(self.units(leaf)) <= remaining.saturating_sub(active).div_ceil(u64::from(ratio))
    }

    /// Count one page of `leaf` as allocated.
    pub(super) fn took(&mut self, leaf: LeafId) {
        if let Some(r) = self.remaining.get_mut(leaf.index()) {
            *r = r.saturating_sub(1);
        }
    }

    /// Spend one shared unit of `leaf`.
    pub(super) fn spend(&mut self, leaf: LeafId) {
        let b = &mut self.budget[leaf.index()];
        debug_assert!(*b > 0, "shared-unit budget of {leaf:?} overspent");
        *b = b.saturating_sub(1);
    }
}

/// Why a demand does not fit: the leaf that needs the most shared units and
/// how many little pages of it cannot be provided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shortfall {
    pub leaf: LeafId,
    pub pages: u32,
}

/// The exact feasibility check of design 3.6, with the allocator's budgets.
/// `own_hit` are the request's own cached hit pages: claiming them pins them,
/// so they are not evictable supply and a huge page holding one is not
/// evictable.
///
/// # Errors
/// A [`Shortfall`] when the demand cannot be allocated.
pub fn plan(
    pool: &Pool,
    demand: &Demand,
    own_hit: &[(LeafId, LittleId)],
) -> Result<Grant, Shortfall> {
    let n = pool.n_leaves();
    let claimed = claimed_per_huge(pool, own_hit);
    let s = supply(pool, &claimed);
    let Supply {
        pristine_open,
        evictable,
        shared,
    } = s;
    let mut min_units = vec![0u64; n];
    let mut total = 0u64;
    for (i, units) in min_units.iter_mut().enumerate() {
        let leaf = LeafId(u16::try_from(i).expect("leaf index"));
        let need = u64::from(demand.get(leaf)).saturating_sub(pristine_open[i] + evictable[i]);
        *units = need.div_ceil(u64::from(pool.ratio(leaf)));
        total += *units;
    }
    if total > shared {
        let (i, units) = min_units
            .iter()
            .enumerate()
            .max_by_key(|(i, u)| (**u, std::cmp::Reverse(*i)))
            .expect("at least one leaf");
        let leaf = LeafId(u16::try_from(i).expect("leaf index"));
        let short = (total - shared).min(*units);
        let pages = (short * u64::from(pool.ratio(leaf))).min(u64::from(demand.get(leaf)));
        return Err(Shortfall {
            leaf,
            pages: u32::try_from(pages.max(1)).expect("pages fit u32"),
        });
    }
    // Hand the slack out in spec order, at most one unit per page demanded.
    let mut slack = shared - total;
    let mut budget: SmallVec<[u32; 8]> = SmallVec::new();
    for (i, units) in min_units.iter().enumerate() {
        let leaf = LeafId(u16::try_from(i).expect("leaf index"));
        let room = u64::from(demand.get(leaf)).saturating_sub(*units);
        let extra = room.min(slack);
        slack -= extra;
        budget.push(u32::try_from(units + extra).expect("budget fits u32"));
    }
    let remaining = (0..n)
        .map(|i| demand.get(LeafId(u16::try_from(i).expect("leaf index"))))
        .collect();
    Ok(Grant { budget, remaining })
}

/// The shared huge pages (pristine or evictable) left once `demand` is
/// allocated with `own_hit` claimed, as the allocator spends [`plan`]'s
/// grant: a leaf takes the free pages of its active huge pages first, then
/// spends its granted units before it evicts a cached page there. Claiming a
/// page cached in an evictable huge page makes that huge page active, out of
/// the shared supply. 0 when the demand does not fit.
#[must_use]
pub fn shared_after(pool: &Pool, demand: &Demand, own_hit: &[(LeafId, LittleId)]) -> u64 {
    let Ok(grant) = plan(pool, demand, own_hit) else {
        return 0;
    };
    let s = supply(pool, &claimed_per_huge(pool, own_hit));
    let mut spent = 0u64;
    for i in 0..pool.n_leaves() {
        let leaf = LeafId(u16::try_from(i).expect("leaf index"));
        let beyond_free = u64::from(demand.get(leaf)).saturating_sub(s.pristine_open[i]);
        spent += beyond_free
            .div_ceil(u64::from(pool.ratio(leaf)))
            .min(u64::from(grant.units(leaf)));
    }
    s.shared - spent
}

/// The shared huge pages (pristine or evictable) `demand` lacks with `own_hit`
/// claimed, and the leaves that lack room, as a bit per leaf index (leaves
/// past 63 are not marked). A leaf lacks room when its demand exceeds the free
/// and cached slots of the huge pages it already has; it then needs whole
/// huge pages from the shared supply, whatever its kind. 0 and no leaves when
/// the demand fits. O(leaves + own hit).
///
/// Compaction can cover the count by emptying huge pages of the leaves that
/// are not marked. A marked leaf cannot help itself: emptying one of its huge
/// pages moves the held pages into the slots its other huge pages have, which
/// are the slots this count already used up.
#[must_use]
pub fn huge_short(pool: &Pool, demand: &Demand, own_hit: &[(LeafId, LittleId)]) -> (u64, u64) {
    let claimed = claimed_per_huge(pool, own_hit);
    let s = supply(pool, &claimed);
    let (mut total, mut short_leaves) = (0u64, 0u64);
    for i in 0..pool.n_leaves() {
        let leaf = LeafId(u16::try_from(i).expect("leaf index"));
        let need = u64::from(demand.get(leaf)).saturating_sub(s.pristine_open[i] + s.evictable[i]);
        let units = need.div_ceil(u64::from(pool.ratio(leaf)));
        total += units;
        if units > 0 && i < 64 {
            short_leaves |= 1 << i;
        }
    }
    let lack = total.saturating_sub(s.shared);
    if lack == 0 {
        return (0, 0);
    }
    (lack, short_leaves)
}

/// What a demand can draw on: per leaf, the free slots and the cached pages
/// of active huge pages, and the shared units (pristine and evictable pages).
#[derive(Debug, PartialEq, Eq)]
struct Supply {
    pristine_open: Vec<u64>,
    evictable: Vec<u64>,
    shared: u64,
}

/// Per huge page, how many of `own_hit`'s cached pages it holds: claiming
/// them makes them held.
fn claimed_per_huge(pool: &Pool, own_hit: &[(LeafId, LittleId)]) -> HashMap<u32, u32> {
    let mut claimed: HashMap<u32, u32> = HashMap::new();
    for (leaf, id) in own_hit {
        if pool.meta(*leaf, *id).state == PageState::Evictable {
            *claimed.entry(pool.locate(*leaf, *id).0).or_default() += 1;
        }
    }
    claimed
}

/// [`Supply`] from the pool's kept sums, then corrected for the huge pages
/// the claim touches: O(leaves + claimed pages), where a scan of every huge
/// page is O(pool) on every step's fit checks.
fn supply(pool: &Pool, claimed: &HashMap<u32, u32>) -> Supply {
    let (sums, _) = pool.usage_sums();
    let evictable_huge = pool.evictable_sums();
    let mut s = Supply {
        pristine_open: sums
            .iter()
            .zip(evictable_huge)
            .map(|(a, p)| a.pristine - p.pristine)
            .collect(),
        evictable: sums
            .iter()
            .zip(evictable_huge)
            .map(|(a, p)| a.evictable - p.evictable)
            .collect(),
        shared: (pool.pristine_count() + pool.evictable_count()) as u64,
    };
    for (&h, &k) in claimed {
        let info = &pool.huge[h as usize];
        let leaf = info
            .leaf
            .expect("a cached page's huge page is typed")
            .index();
        if info.active == 0 {
            // Evictable until the claim holds one of its pages: active instead.
            s.shared -= 1;
            s.pristine_open[leaf] += u64::from(info.pristine);
            s.evictable[leaf] += u64::from(info.evictable - k);
        } else {
            s.evictable[leaf] -= u64::from(k);
        }
    }
    s
}

/// [`supply`] by a scan of every huge page: the test-only reference.
#[cfg(test)]
fn supply_scan(pool: &Pool, claimed: &HashMap<u32, u32>) -> Supply {
    let n = pool.n_leaves();
    let mut s = Supply {
        pristine_open: vec![0; n],
        evictable: vec![0; n],
        shared: 0,
    };
    for (h, info) in pool.huge.iter().enumerate() {
        let Some(leaf) = info.leaf else {
            s.shared += 1;
            continue;
        };
        let k = claimed
            .get(&u32::try_from(h).expect("huge index"))
            .copied()
            .unwrap_or(0);
        let (held, cached) = (info.active + k, info.evictable - k);
        if held == 0 && cached > 0 {
            s.shared += 1;
        } else {
            s.pristine_open[leaf.index()] += u64::from(info.pristine);
            s.evictable[leaf.index()] += u64::from(cached);
        }
    }
    s
}

/// Whether `demand` can be allocated now (design 3.6): exact, see [`plan`].
#[must_use]
pub fn can_satisfy(pool: &Pool, demand: &Demand, own_hit: &[(LeafId, LittleId)]) -> bool {
    plan(pool, demand, own_hit).is_ok()
}

/// Exact-end tail outcomes at release (`skip_*`) and at lookup (`miss_*`),
/// exported as `max.kv.events{event="tail_<name>"}`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TailOutcomes {
    /// Releases of a request in another state than `Active` (tails on).
    pub skip_not_active: u64,
    /// The last speculative window was cut after the device consumed it,
    /// past what the tail's page can take.
    pub skip_truncated: u64,
    /// The finished depth is a page multiple, or inside the first page.
    pub skip_aligned: u64,
    /// The pool's depth is past the tokens the caller committed: under
    /// speculative decode, accepted drafts the stream cut at a stop token.
    pub skip_past_tokens: u64,
    pub skip_keys: u64,
    /// Recurrent state retired at another depth than the request's.
    pub skip_rec_depth: u64,
    /// Recurrent state still in flight or unpublished at release.
    pub skip_rec_busy: u64,
    pub skip_page: u64,
    pub skip_duplicate: u64,
    /// An older tail in the slot is still read by an admission.
    pub skip_slot_held: u64,
    /// Lookups under a hit page with a tail slot to probe.
    pub probes: u64,
    pub miss_no_slot: u64,
    /// No slot under the hit page, but one under the page after it: the
    /// tail is there and the last full page below it was not a hit.
    pub miss_page_short: u64,
    /// The cached tail reaches the prompt's end or past it.
    pub miss_too_long: u64,
    /// The slot's tail tokens differ from the prompt's.
    pub miss_check: u64,
    pub miss_pages: u64,
}

impl TailOutcomes {
    /// `(name, count)` pairs, for metrics.
    #[must_use]
    pub fn events(&self) -> [(&'static str, u64); 16] {
        [
            ("tail_skip_not_active", self.skip_not_active),
            ("tail_skip_truncated", self.skip_truncated),
            ("tail_skip_aligned", self.skip_aligned),
            ("tail_skip_past_tokens", self.skip_past_tokens),
            ("tail_skip_keys", self.skip_keys),
            ("tail_skip_rec_depth", self.skip_rec_depth),
            ("tail_skip_rec_busy", self.skip_rec_busy),
            ("tail_skip_page", self.skip_page),
            ("tail_skip_duplicate", self.skip_duplicate),
            ("tail_skip_slot_held", self.skip_slot_held),
            ("tail_probes", self.probes),
            ("tail_miss_no_slot", self.miss_no_slot),
            ("tail_miss_page_short", self.miss_page_short),
            ("tail_miss_too_long", self.miss_too_long),
            ("tail_miss_check", self.miss_check),
            ("tail_miss_pages", self.miss_pages),
        ]
    }
}

/// Live counters, exported as `max.kv.*` by the adapter (design 3.19).
#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub evictions: BTreeMap<(LeafId, Bucket), u64>,
    pub retypes: BTreeMap<(Option<LeafId>, LeafId), u64>,
    pub dead_sweep_pages: u64,
    /// Whole images dropped by eviction, beside the per-page counts above.
    pub images_evicted: u64,
    pub prefix_hit_tokens_local: u64,
    pub prefix_hit_tokens_tier: u64,
    /// Tokens of prefix hits served by a peer replica's copy.
    pub prefix_hit_tokens_peer: u64,
    /// Side-stream peer loads that landed (their copies ran off the compute
    /// stream).
    pub peer_loads_landed: u64,
    pub rungs_published: u64,
    pub rungs_restored: u64,
    pub rungs_evicted: u64,
    /// Exact-end tail entries published, and admissions that resumed on one.
    pub tails_published: u64,
    /// Tails that took a parent's slot from an older, different tail.
    pub tails_replaced: u64,
    pub tail_hits: u64,
    /// Prompt tokens a tail hit served past the page boundary below it.
    pub tail_hit_tokens: u64,
    /// Why releases and lookups did not publish or use a tail
    /// ([`TailOutcomes`]).
    pub tail_outcomes: TailOutcomes,
    pub preempts: u64,
    /// Stamps of a request that was not `Active` (a bug in the caller).
    pub stamps_ignored: u64,
    pub admits: u64,
    pub refusals: u64,
    pub saves_posted: u64,
    pub loads_posted: u64,
    /// Loads that kept nothing past the local depth: failed, short with no
    /// deeper joint depth, or past the cordon deadline.
    pub load_failures: u64,
    /// Loads that came back short but kept a deeper joint depth than local.
    pub loads_short: u64,
    /// Landed pages a failed or short load released rather than kept.
    pub landed_pages_dropped: u64,
    /// Pages a remote dKV instance filled that were staged for a save to this
    /// node's tier (MAX's `dkv_peer_writeback_blocks`).
    pub peer_writeback_blocks: u64,
    /// Pages a remote instance filled that stayed private because another
    /// request had published the same page first, which this node's tier
    /// normally holds or is saving.
    pub peer_writeback_blocks_evicted: u64,
    /// Pages a remote instance filled for a request released before its load
    /// landed that could not publish, so this node's tier never gets them.
    pub peer_writeback_blocks_dropped: u64,
    /// Held pages compaction began moving (copies queued), and the huge pages
    /// it began emptying of them ([`super::Engine::compact`]).
    pub compaction_moved_small_blocks: u64,
    pub compaction_moved_huge_blocks: u64,
    /// Of those pages, the ones whose holders switched to the copy once it
    /// executed, and the ones given up (their entry changed under the copy,
    /// or another holder outlasted it).
    pub compaction_switched_small_blocks: u64,
    pub compaction_abandoned_small_blocks: u64,
    /// Switched pages whose source freed once every older reader retired, and
    /// drains that ended with their huge page holding nothing of the leaf
    /// (evictable or pristine: free for any leaf to type).
    pub compaction_released_small_blocks: u64,
    pub compaction_emptied_huge_blocks: u64,
    /// Searches for a huge page to empty, and those that found none movable
    /// (each drops the step's ask; none runs again until the pool changes).
    pub compaction_scans: u64,
    pub compaction_scans_with_no_candidates: u64,
    /// Allocations served by evicting the least recently used leaf block,
    /// those that needed more than one pop, and those that fell back.
    pub block_allocs: u64,
    pub block_multi_pops: u64,
    pub block_fallbacks: u64,
}

/// Per-leaf page usage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LeafUsage {
    pub pristine: u64,
    pub active: u64,
    pub evictable: u64,
    pub huge_pages: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Usage {
    pub pristine: u64,
    pub evictable: u64,
    pub leaves: Vec<LeafUsage>,
    /// Typed huge pages that are not entirely held or cached.
    pub typed_not_full: u64,
    pub typed: u64,
}

impl Usage {
    /// Typed huge pages not full over typed huge pages (`max.kv.fragmentation`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn fragmentation(&self) -> f64 {
        if self.typed == 0 {
            0.0
        } else {
            self.typed_not_full as f64 / self.typed as f64
        }
    }
}

impl Pool {
    /// Usage snapshot, from the per-leaf sums the pool keeps: O(leaves).
    #[must_use]
    pub fn usage(&self) -> Usage {
        let (leaves, typed_not_full) = self.usage_sums();
        Usage {
            pristine: self.pristine_count() as u64,
            evictable: self.evictable_count() as u64,
            leaves: leaves.to_vec(),
            typed_not_full,
            typed: leaves.iter().map(|l| l.huge_pages).sum(),
        }
    }

    /// [`Pool::usage`] recomputed from every huge page's counters: the
    /// reference the invariant check holds the kept sums to.
    #[must_use]
    pub fn usage_scan(&self) -> Usage {
        let mut u = Usage {
            pristine: self.pristine_count() as u64,
            evictable: self.evictable_count() as u64,
            leaves: vec![LeafUsage::default(); self.n_leaves()],
            ..Usage::default()
        };
        for (h, info) in (0..).zip(&self.huge) {
            if let Some(leaf) = info.leaf {
                let lu = &mut u.leaves[leaf.index()];
                lu.pristine += u64::from(info.pristine);
                lu.active += u64::from(info.active - u32::from(self.is_pinned(h)));
                lu.evictable += u64::from(info.evictable);
                lu.huge_pages += 1;
                u.typed += 1;
                if info.pristine > 0 {
                    u.typed_not_full += 1;
                }
            }
        }
        u
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::{
        geometry::PlanLeaf,
        prefix_index::NodeIdx,
        spec::{LeafRole, ScratchInit},
        testing::{class_of, plan_with_huge},
    };

    fn pool(ratios: &[u32], m: u32) -> Pool {
        Pool::unpinned(&plan_with_huge(ratios, m))
    }

    fn demand(v: &[u32]) -> Demand {
        Demand {
            pages: v.iter().copied().collect(),
        }
    }

    fn cache_page(p: &mut Pool, leaf: LeafId, stamp: u64) -> LittleId {
        let id = p.alloc_cheap(leaf).unwrap();
        p.meta_mut(leaf, id).node = Some(NodeIdx(0));
        p.decref(leaf, id, stamp);
        id
    }

    /// MAX's joint pressure measure charges every leaf's demand against the
    /// same huge pages: two ratio-1 full leaves holding 460 little pages each
    /// out of a 1000-huge-page pool, 80 pristine, read 92% gone — the pool
    /// can serve 40 more rows now against 500 at capacity. A per-leaf ratio
    /// would credit the same 80 pristine pages to every leaf and read
    /// 460/(460+80) = 85.2%, below MAX's 90% threshold while the pool is
    /// past it.
    #[test]
    fn pressure_charges_every_leaf_against_the_same_huge_pages() {
        let plan = plan_with_huge(&[1, 1], 1_000);
        let usage = Usage {
            pristine: 80,
            evictable: 0,
            leaves: vec![
                LeafUsage {
                    pristine: 0,
                    active: 460,
                    evictable: 0,
                    huge_pages: 460,
                },
                LeafUsage {
                    pristine: 0,
                    active: 460,
                    evictable: 0,
                    huge_pages: 460,
                },
            ],
            ..Usage::default()
        };
        let evictable = vec![LeafUsage::default(); 2];
        let pct = pressure_pct(&plan, &usage, &evictable);
        assert!((pct - 92.0).abs() < 0.05, "joint pressure reads {pct}");
        // One leaf's own pages free again: 80 more rows fit (its free pages
        // serve its share, the 80 pristine the other leaf's), against 500 at
        // capacity, so 84% gone — not the 46% its held share alone suggests.
        let mut relieved = usage.clone();
        relieved.leaves[0].active = 0;
        relieved.leaves[0].pristine = 460;
        let pct = pressure_pct(&plan, &relieved, &evictable);
        assert!((pct - 84.0).abs() < 0.05, "half-held pool reads {pct}");
        // A pristine pool reads zero.
        let empty = Usage {
            pristine: 1_000,
            ..Usage::default()
        };
        assert!(pressure_pct(&plan, &empty, &evictable) <= 0.0);
    }

    /// A plan of the given leaf kinds and ratios, as [`testing::plan_with_huge`]
    /// builds one of full leaves, for pressure tests over mixed kinds.
    fn mixed_plan(leaves: &[(LeafKind, u32)], huge: u32) -> Plan {
        Plan {
            page_size: 16,
            leaves: leaves
                .iter()
                .enumerate()
                .map(|(i, &(kind, ratio))| PlanLeaf {
                    id: LeafId(u16::try_from(i).expect("leaf count")),
                    name: match i {
                        0 => "l0",
                        1 => "l1",
                        2 => "l2",
                        _ => "lx",
                    },
                    class: class_of(kind, u32::try_from(i).expect("leaf count"), 1),
                    role: LeafRole::Target,
                    scratch_init: ScratchInit::None,
                    ratio,
                    replicated_across_tp: false,
                })
                .collect(),
            huge_pages: huge,
            max_seq_len: 4096,
            max_batch_size: 8,
            prefix_caching: true,
            dp_degree: 1,
            rung_period_pages: 1,
            lut_width: None,
            layout: None,
        }
    }

    /// A window leaf of 64 tokens reserves 5 of this plan's 16-token pages.
    const WINDOW_64: LeafKind = LeafKind::Window { tokens: 64 };

    /// A mixed plan charges each unit to its own leaves: a `[Full, Window]`
    /// pool with the full leaf's 100 huge pages free (400 little pages of its
    /// own supply) and the window leaf's 460 held, 440 pristine, reads 56%
    /// gone — the window unit (5 pages a request, ratio 1) can run 88 more
    /// requests against 200 at capacity. Charging that unit to the full leaf
    /// instead, as a per-kind compacted list does, reads the full leaf's own
    /// supply as the window's and reports 46%, under MAX's 90% threshold
    /// while the window leaf is past it.
    #[test]
    fn pressure_of_a_full_window_plan_charges_each_leaf_of_its_unit() {
        let plan = mixed_plan(&[(LeafKind::Full, 4), (WINDOW_64, 1)], 1_000);
        let usage = Usage {
            pristine: 440,
            evictable: 0,
            leaves: vec![
                LeafUsage {
                    pristine: 400,
                    active: 0,
                    evictable: 0,
                    huge_pages: 100,
                },
                LeafUsage {
                    pristine: 0,
                    active: 460,
                    evictable: 0,
                    huge_pages: 460,
                },
            ],
            ..Usage::default()
        };
        let evictable = vec![LeafUsage::default(); 2];
        let pct = pressure_pct(&plan, &usage, &evictable);
        assert!((pct - 56.0).abs() < 0.05, "[Full, Window] reads {pct}");
    }

    /// The same plan with the kinds swapped: `[Window, Full]`, the window
    /// leaf's 100 huge pages free and the full leaf's 460 held. The full unit
    /// (a page a row, ratio 4) runs 1760 more rows against 4000 at capacity,
    /// 56% gone; charging it to the window leaf instead reads 46%.
    #[test]
    fn pressure_of_a_window_full_plan_charges_each_leaf_of_its_unit() {
        let plan = mixed_plan(&[(WINDOW_64, 1), (LeafKind::Full, 4)], 1_000);
        let usage = Usage {
            pristine: 440,
            evictable: 0,
            leaves: vec![
                LeafUsage {
                    pristine: 100,
                    active: 0,
                    evictable: 0,
                    huge_pages: 100,
                },
                LeafUsage {
                    pristine: 0,
                    active: 460,
                    evictable: 0,
                    huge_pages: 460,
                },
            ],
            ..Usage::default()
        };
        let evictable = vec![LeafUsage::default(); 2];
        let pct = pressure_pct(&plan, &usage, &evictable);
        assert!((pct - 56.0).abs() < 0.05, "[Window, Full] reads {pct}");
    }

    /// A three-leaf plan: `[Full, Window, Recurrent]`, ratios 4/2/1, the full
    /// leaf's 50 huge pages free, the other two held, 500 pristine of 1000.
    /// The plateau unit (5 window pages a request, 2 recurrent) runs 111 more
    /// requests against 222 at capacity — 50% gone — and the full unit 2200
    /// rows against 4000, 45%, so the plateau share wins. Compacted per kind,
    /// the plateau unit would charge the full and window leaves and read
    /// 47.6%, firing the valve late.
    #[test]
    fn pressure_of_a_three_leaf_plan_charges_each_leaf_of_its_unit() {
        let plan = mixed_plan(
            &[
                (LeafKind::Full, 4),
                (WINDOW_64, 2),
                (LeafKind::Recurrent, 1),
            ],
            1_000,
        );
        let usage = Usage {
            pristine: 500,
            evictable: 0,
            leaves: vec![
                LeafUsage {
                    pristine: 200,
                    active: 0,
                    evictable: 0,
                    huge_pages: 50,
                },
                LeafUsage {
                    pristine: 0,
                    active: 600,
                    evictable: 0,
                    huge_pages: 300,
                },
                LeafUsage {
                    pristine: 0,
                    active: 150,
                    evictable: 0,
                    huge_pages: 150,
                },
            ],
            ..Usage::default()
        };
        let evictable = vec![LeafUsage::default(); 3];
        let pct = pressure_pct(&plan, &usage, &evictable);
        assert!(
            (pct - 50.0).abs() < 0.05,
            "[Full, Window, Recurrent] reads {pct}"
        );
    }

    #[test]
    fn maintained_supply_matches_scan_through_pool_transitions() {
        let mut p = pool(&[4, 2], 8);
        let (a, b) = (LeafId(0), LeafId(1));
        let check = |p: &Pool, hits: &[(LeafId, LittleId)]| {
            let claimed = claimed_per_huge(p, hits);
            assert_eq!(supply(p, &claimed), supply_scan(p, &claimed));
        };
        check(&p, &[]);
        let a0 = p.alloc_pristine(a).unwrap();
        let a1 = p.alloc_open(a).unwrap();
        let b0 = p.alloc_pristine(b).unwrap();
        let b1 = p.alloc_open(b).unwrap();
        for (leaf, id) in [(a, a0), (a, a1), (b, b0), (b, b1)] {
            p.meta_mut(leaf, id).node = Some(NodeIdx(0));
        }
        check(&p, &[]);
        p.decref(a, a0, 1);
        p.decref(b, b0, 2);
        check(&p, &[(a, a0), (b, b0)]);
        p.decref(a, a1, 3);
        p.decref(b, b1, 4);
        check(&p, &[]);
        check(&p, &[(a, a0), (a, a1), (b, b0)]);
        p.incref(a, a0);
        p.add_pin(b, b0, crate::pool::tier::TierBits::SAVING);
        check(&p, &[(a, a1), (b, b1)]);
        p.make_evictable_pristine(a, a1);
        p.decref(a, a0, 5);
        check(&p, &[]);
        p.make_evictable_pristine(a, a0);
        check(&p, &[]);
        let _retyped = p.alloc_pristine(b).unwrap();
        check(&p, &[]);
    }

    #[test]
    fn empty_pool_supplies_ratio_pages_per_huge_page() {
        let p = pool(&[4, 1], 3);
        assert!(can_satisfy(&p, &demand(&[8, 1]), &[]));
        assert!(
            !can_satisfy(&p, &demand(&[9, 1]), &[]),
            "3 huge pages: 2 for leaf0 + 1 for leaf1 max"
        );
        assert!(can_satisfy(&p, &demand(&[4, 2]), &[]));
        assert!(!can_satisfy(&p, &demand(&[5, 2]), &[]));
    }

    #[test]
    fn free_slots_in_open_pages_count() {
        let mut p = pool(&[4], 1);
        let _held = p.alloc_cheap(LeafId(0)).unwrap(); // 3 free slots left
        assert!(can_satisfy(&p, &demand(&[3]), &[]));
        assert!(!can_satisfy(&p, &demand(&[4]), &[]));
    }

    #[test]
    fn evictable_page_counts_once_not_as_open_and_evictable() {
        // one huge page, ratio 4: a cached page and 3 free slots -> evictable
        // (active == 0).
        let mut p = pool(&[4], 1);
        let _ = cache_page(&mut p, LeafId(0), 1);
        assert_eq!(p.evictable_count(), 1);
        // counted once as evictable: yields 4, not 3 free + 1 cached + 4.
        assert!(can_satisfy(&p, &demand(&[4]), &[]));
        assert!(!can_satisfy(&p, &demand(&[5]), &[]));
    }

    #[test]
    fn evictable_page_is_shared_between_leaves_and_counted_once() {
        // leaf0 ratio 2, leaf1 ratio 2, one huge page evictable on leaf0.
        let mut p = pool(&[2, 2], 1);
        let _ = cache_page(&mut p, LeafId(0), 1);
        assert!(can_satisfy(&p, &demand(&[0, 2]), &[]), "retypable to leaf1");
        assert!(can_satisfy(&p, &demand(&[2, 0]), &[]));
        assert!(
            !can_satisfy(&p, &demand(&[1, 1]), &[]),
            "one huge page cannot serve two leaves"
        );
    }

    #[test]
    fn own_hit_pages_are_not_evictable_supply() {
        // ratio 2, two huge pages: page A has the request's own cached hit page
        // and a held neighbour so it is not evictable; evictable supply is
        // exactly that hit page.
        let mut p = pool(&[2], 2);
        let l = LeafId(0);
        let held = p.alloc_cheap(l).unwrap();
        let hit = cache_page(&mut p, l, 1);
        assert_eq!(p.locate(l, held).0, p.locate(l, hit).0);
        // fill the second huge page so nothing else is supply
        let _x = p.alloc_cheap(l).unwrap();
        let _y = p.alloc_cheap(l).unwrap();
        assert!(
            can_satisfy(&p, &demand(&[1]), &[]),
            "the cached page is evictable"
        );
        assert!(
            !can_satisfy(&p, &demand(&[1]), &[(l, hit)]),
            "the only evictable page is the request's own hit"
        );
    }

    #[test]
    fn pinned_and_held_pages_are_never_supply() {
        let mut p = pool(&[2], 1);
        let l = LeafId(0);
        let a = p.alloc_cheap(l).unwrap();
        p.meta_mut(l, a).node = Some(NodeIdx(0));
        p.add_pin(l, a, crate::pool::tier::TierBits::SAVING);
        p.decref(l, a, 1); // request ref gone, pin ref remains
        let b = p.alloc_cheap(l).unwrap();
        p.meta_mut(l, b).node = Some(NodeIdx(0));
        p.decref(l, b, 2);
        // a pinned -> page not evictable; b cached beside a held page: 1
        // evictable
        assert_eq!(p.evictable_count(), 0);
        assert!(can_satisfy(&p, &demand(&[1]), &[]));
        assert!(!can_satisfy(&p, &demand(&[2]), &[]));
    }

    #[test]
    fn a_demand_past_the_integer_width_is_refused_not_wrapped() {
        let p = pool(&[1, 10], 4);
        // Summed over leaves (and per leaf), the charge exceeds u32 and u64
        // headroom for naive arithmetic; it must read as "does not fit".
        assert!(!can_satisfy(&p, &demand(&[u32::MAX, u32::MAX]), &[]));
        assert!(!can_satisfy(&p, &demand(&[u32::MAX, 0]), &[]));
        assert!(!can_satisfy(&p, &demand(&[0, u32::MAX]), &[]));
        assert!(plan(&p, &demand(&[u32::MAX, u32::MAX]), &[]).is_err());
        assert!(can_satisfy(&p, &demand(&[1, 1]), &[]), "and small ones fit");
    }

    #[test]
    fn max_request_demand_counts_scratch_and_successor() {
        use crate::pool::testing::TestSpec;
        let plan = TestSpec::new()
            .full("kv", 4)
            .window("w", 64, 4)
            .recurrent("conv", 4)
            .recurrent("state", 2)
            .scratch("ring", 4)
            .max_seq_len(160)
            .page_size(16)
            .plan(40);
        let d = max_request_demand(&plan);
        // full 10 pages, window min(10, ceil(63/16) + 1 + 1 for a prefill
        // chunk = 6), rec 1+1 each, scratch 1
        assert_eq!(d.pages.to_vec(), vec![10, 6, 2, 2, 1]);
        // Each leaf's null page takes a slot of its pinned huge page, and the
        // chunk's window page tips the window leaf into one more.
        assert_eq!(huge_pages_needed(&plan, &d), 25);
    }

    #[test]
    fn usage_and_fragmentation() {
        let mut p = pool(&[4], 3);
        let _ = p.alloc_cheap(LeafId(0)).unwrap();
        let u = p.usage();
        assert_eq!(u.pristine, 2);
        assert_eq!(u.typed, 1);
        assert_eq!(u.leaves[0].active, 1);
        assert_eq!(u.leaves[0].pristine, 3);
        assert!((u.fragmentation() - 1.0).abs() < 1e-9);
    }
}
