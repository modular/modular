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
//! Counters, usage, demand and `can_satisfy`.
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
//!
//! Every check prices the pool as it would be with the prompt-checkpoint holds
//! dropped ([`Held`], see `hold.rs`): a page only a hold references counts as
//! the cached page it becomes, and a huge page whose active pages are all
//! such counts as an evictable one. [`supply`] makes that correction for the
//! fit checks and [`usage`] for the gauges; the two must agree.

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

    /// Takes `n` pages of `leaf` off the demand, down to zero.
    pub fn take(&mut self, leaf: LeafId, n: u32) {
        if let Some(pages) = self.pages.get_mut(leaf.index()) {
            *pages = pages.saturating_sub(n);
        }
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

/// The pages admission prices one request at for each recurrent leaf: its
/// live page and, with prefix caching, the pages its rungs are written into
/// before they publish: the successor, or one per checkpoint slot
/// ([`Plan::checkpoint_slots`]) where forwards checkpoint inside.
///
/// This is admission pricing, not a reservation. A forward can hold a page
/// for each in-forward rung and a successor for its end rung at once, and
/// overlapped forwards hold theirs together; a rung that then finds no free
/// page is skipped (`rungs_in_forward_skipped`), never a preemption.
#[must_use]
pub fn recurrent_pages(plan: &Plan) -> u32 {
    if !plan.prefix_caching {
        return 1;
    }
    1 + plan.checkpoint_slots().max(1)
}

/// What one maximum-length request needs at once: every leaf, full context,
/// the recurrent pages of [`recurrent_pages`] and its scratch pages (boot
/// check B).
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
            LeafKind::Recurrent => recurrent_pages(plan),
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

/// How much of the pool requests hold, in percent: each leaf's held little
/// pages in huge pages (a huge page holds `ratio` of the leaf's pages), summed
/// over the leaves and divided by what requests could hold, the pool's huge
/// pages less each leaf's null page. Free and cached pages count as room,
/// since a claim evicts cached ones. Like vLLM's `kv_cache_usage`, it ignores
/// where free pages sit: a leaf's free slots in a huge page carved for it
/// serve no other leaf, so a fragmented pool can run out of a leaf's pages a
/// little below 100.
#[must_use]
#[allow(clippy::cast_precision_loss)] // page counts stay far below 2^52
pub fn pressure_pct(plan: &Plan, leaves: &[LeafUsage]) -> f64 {
    let held: f64 = plan
        .leaves
        .iter()
        .zip(leaves)
        .map(|(l, u)| u.active as f64 / f64::from(l.ratio))
        .sum();
    let nulls: f64 = plan.leaves.iter().map(|l| 1.0 / f64::from(l.ratio)).sum();
    let room = f64::from(plan.huge_pages) - nulls;
    if room <= 0.0 {
        return 0.0;
    }
    100.0 * held / room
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

/// Per huge page, how many of its pages only a prompt-checkpoint hold
/// references: dropping the holds makes them cached. Empty prices the pool as
/// it stands.
pub type Held = HashMap<u32, u32>;

/// Per leaf, the huge pages `demand` needs beyond the leaf's open and
/// evictable little pages; their sum; and the little pages short of those.
fn needs(
    pool: &Pool,
    demand: &Demand,
    pristine_open: &[u64],
    evictable: &[u64],
) -> (Vec<u64>, u64, u64) {
    let mut min_units = vec![0u64; pool.n_leaves()];
    let (mut total, mut pages) = (0u64, 0u64);
    for (i, units) in min_units.iter_mut().enumerate() {
        let leaf = LeafId(u16::try_from(i).expect("leaf index"));
        let need = u64::from(demand.get(leaf)).saturating_sub(pristine_open[i] + evictable[i]);
        *units = need.div_ceil(u64::from(pool.ratio(leaf)));
        total += *units;
        pages += need;
    }
    (min_units, total, pages)
}

/// How far `demand` is from fitting with `held` pages cached: the huge
/// pages it lacks, then the little pages its leaves lack before reaching
/// for huge pages. `(0, _)` fits. Ordered, so a smaller value is closer.
#[must_use]
pub fn shortage(
    pool: &Pool,
    demand: &Demand,
    own_hit: &[(LeafId, LittleId)],
    held: &Held,
) -> (u64, u64) {
    let s = supply(pool, &claimed_per_huge(pool, own_hit), held);
    let (_, total, pages) = needs(pool, demand, &s.pristine_open, &s.evictable);
    (total.saturating_sub(s.shared), pages)
}

/// The exact feasibility check, with the allocator's budgets.
/// `own_hit` are the request's own cached hit pages: claiming them pins them,
/// so they are not evictable supply and a huge page holding one is not
/// evictable. `held` pages count as cached ([`Held`]).
///
/// # Errors
/// A [`Shortfall`] when the demand cannot be allocated.
pub fn plan(
    pool: &Pool,
    demand: &Demand,
    own_hit: &[(LeafId, LittleId)],
    held: &Held,
) -> Result<Grant, Shortfall> {
    let n = pool.n_leaves();
    let claimed = claimed_per_huge(pool, own_hit);
    let s = supply(pool, &claimed, held);
    let Supply {
        pristine_open,
        evictable,
        shared,
    } = s;
    let (min_units, total, _) = needs(pool, demand, &pristine_open, &evictable);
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

/// Trims `grant`, [`plan`]'s grant for `demand`, so that allocating under it
/// leaves the rest of `promised` allocatable. `promised` is at least what
/// every seated request may still take, `demand` included. `None`, or more
/// than the pool can hold, promises every shared unit, so each leaf keeps
/// only the units it lacks.
///
/// A unit beyond a leaf's minimum keeps one of the leaf's cached pages. The
/// leaf may take such a unit early when `promised` needs it for that leaf
/// anyway. Any other costs a huge page no later allocation gets back, so all
/// leaves together take at most the shared units `promised` leaves over.
pub fn keep_promised(pool: &Pool, demand: &Demand, promised: Option<&Demand>, grant: &mut Grant) {
    let s = supply(pool, &HashMap::new(), &Held::new());
    let (own, _, _) = needs(pool, demand, &s.pristine_open, &s.evictable);
    let fits = promised.and_then(|promised| {
        let (all, total, _) = needs(pool, promised, &s.pristine_open, &s.evictable);
        Some((all, s.shared.checked_sub(total)?))
    });
    let (all, mut spare) = fits.unwrap_or_else(|| (own.clone(), 0));
    for (i, budget) in grant.budget.iter_mut().enumerate() {
        let early = all[i].saturating_sub(own[i]);
        let extra = u64::from(*budget).saturating_sub(own[i]).min(early + spare);
        spare -= extra.saturating_sub(early);
        *budget = u32::try_from(own[i] + extra).expect("bounded by the grant");
    }
}

/// The shared huge pages (pristine or evictable) left once `demand` is
/// allocated with `own_hit` claimed, as the allocator spends [`plan`]'s
/// grant: a leaf takes the free pages of its active huge pages first, then
/// spends its granted units before it evicts a cached page there. Claiming a
/// page cached in an evictable huge page makes that huge page active, out of
/// the shared supply. 0 when the demand does not fit.
#[must_use]
pub fn shared_after(
    pool: &Pool,
    demand: &Demand,
    own_hit: &[(LeafId, LittleId)],
    held: &Held,
) -> u64 {
    let Ok(grant) = plan(pool, demand, own_hit, held) else {
        return 0;
    };
    let s = supply(pool, &claimed_per_huge(pool, own_hit), held);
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
pub fn huge_short(
    pool: &Pool,
    demand: &Demand,
    own_hit: &[(LeafId, LittleId)],
    held: &Held,
) -> (u64, u64) {
    let claimed = claimed_per_huge(pool, own_hit);
    let s = supply(pool, &claimed, held);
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

impl Supply {
    /// Add (`sign` 1) or take away (`sign` -1) what a huge page of `leaf`
    /// with these counts supplies: a shared unit when it holds cached pages
    /// and no held one, else its free and cached slots to `leaf` alone.
    #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
    fn count(&mut self, leaf: usize, active: u32, evictable: u32, pristine: u32, sign: i64) {
        let add = |v: &mut u64, n: u32| *v = (*v as i64 + sign * i64::from(n)) as u64;
        if active == 0 && evictable > 0 {
            add(&mut self.shared, 1);
        } else {
            add(&mut self.pristine_open[leaf], pristine);
            add(&mut self.evictable[leaf], evictable);
        }
    }
}

/// [`Supply`] from the pool's kept sums, then corrected for the huge pages
/// the claim and the holds touch: a claimed page is held, a page only a hold
/// references is cached. O(leaves + claimed pages + held huge pages), where a
/// scan of every huge page is O(pool) on every step's fit checks.
fn supply(pool: &Pool, claimed: &HashMap<u32, u32>, held: &Held) -> Supply {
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
    let touched = claimed
        .keys()
        .chain(held.keys().filter(|h| !claimed.contains_key(h)));
    for &h in touched {
        let info = &pool.huge[h as usize];
        let leaf = info
            .leaf
            .expect("a cached or held page's huge page is typed")
            .index();
        let c = claimed.get(&h).copied().unwrap_or(0);
        let k = held.get(&h).copied().unwrap_or(0);
        s.count(leaf, info.active, info.evictable, info.pristine, -1);
        s.count(
            leaf,
            info.active + c - k,
            info.evictable + k - c,
            info.pristine,
            1,
        );
    }
    s
}

/// [`Pool::usage`] with `held` pages counted as the cached pages they become
/// once their holds drop, as [`supply`] counts them: what the pressure gauges
/// read. O(leaves + held huge pages).
#[must_use]
pub fn usage(pool: &Pool, held: &Held) -> Usage {
    let mut u = pool.usage();
    for (&h, &k) in held {
        let info = &pool.huge[h as usize];
        let lu = &mut u.leaves[info.leaf.expect("a held page's huge page is typed").index()];
        lu.active -= u64::from(k);
        lu.evictable += u64::from(k);
        if info.active == k {
            u.evictable += 1;
            lu.evictable_huge_pages += 1;
        }
    }
    u
}

/// [`supply`] by a scan of every huge page: the test-only reference.
#[cfg(test)]
fn supply_scan(pool: &Pool, claimed: &HashMap<u32, u32>, held: &Held) -> Supply {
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
        let h = u32::try_from(h).expect("huge index");
        let k = claimed.get(&h).copied().unwrap_or(0);
        let dropped = held.get(&h).copied().unwrap_or(0);
        let (active, cached) = (info.active + k - dropped, info.evictable + dropped - k);
        if active == 0 && cached > 0 {
            s.shared += 1;
        } else {
            s.pristine_open[leaf.index()] += u64::from(info.pristine);
            s.evictable[leaf.index()] += u64::from(cached);
        }
    }
    s
}

/// Whether `demand` can be allocated now: exact, see [`plan`].
#[must_use]
pub fn can_satisfy(
    pool: &Pool,
    demand: &Demand,
    own_hit: &[(LeafId, LittleId)],
    held: &Held,
) -> bool {
    plan(pool, demand, own_hit, held).is_ok()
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

/// Live counters, exported as `max.kv.*` by the adapter.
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
    /// Prompt tokens an admission's joint hit lost to one leaf that lacked
    /// pages the others held, keyed by that leaf: how much deeper the hit
    /// would have reached had that leaf's rule accepted every page.
    pub prefix_hit_tokens_lost: BTreeMap<LeafId, u64>,
    /// Side-stream peer loads that landed (their copies ran off the compute
    /// stream).
    pub peer_loads_landed: u64,
    pub rungs_published: u64,
    /// Rungs a forward wrote at a page boundary inside it, and ones it could
    /// not because no page was free.
    pub rungs_in_forward: u64,
    pub rungs_in_forward_skipped: u64,
    /// Prefill forwards of a plan that checkpoints inside them that started
    /// off its checkpoint granularity with a rung due, which the old cut
    /// lands instead.
    pub in_forward_cut_fallbacks: u64,
    pub rungs_restored: u64,
    /// `rungs_restored` by why the rung was published, indexed as
    /// [`RungKind::ALL`](super::recurrent::RungKind::ALL).
    pub rungs_restored_by_kind: [u64; super::recurrent::RungKind::ALL.len()],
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
    /// Running requests that held their prompt checkpoint, and holds dropped
    /// to make room for an allocation (`hold.rs`).
    pub checkpoint_holds: u64,
    pub checkpoint_holds_given_way: u64,
    /// Admissions whose hit was the first to claim some page a checkpoint
    /// hold kept. Pages, not checkpoints, carry the mark, so a hit that
    /// claims only part of a held window counts too: a signal that holds
    /// are used, not an exact per-checkpoint count.
    pub checkpoint_hold_hits: u64,
    /// Held pages dropped with the holds of the requests that held a page in
    /// a huge page a compaction drain emptied (their whole holds, in every
    /// leaf).
    pub compaction_dropped_held_pages: u64,
    /// Admissions whose prompt is long enough to hold its checkpoint
    /// ([`Engine::hold_eligible`](super::Engine)); read against `admits`.
    pub hold_eligible_admits: u64,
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
    /// node's tier.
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
    /// Reclaimable huge pages, including hold-only pages in pressure snapshots.
    pub evictable_huge_pages: u64,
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
        let mut leaves = leaves.to_vec();
        for (leaf, evictable) in leaves.iter_mut().zip(self.evictable_sums()) {
            leaf.evictable_huge_pages = evictable.huge_pages;
        }
        Usage {
            pristine: self.pristine_count() as u64,
            evictable: self.evictable_count() as u64,
            typed_not_full,
            typed: leaves.iter().map(|l| l.huge_pages).sum(),
            leaves,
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
                lu.evictable_huge_pages += u64::from(info.active == 0);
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
            max_batch_size: 4_096,
            prefix_caching: true,
            dp_degree: 1,
            rung_period_pages: 1,
            lut_width: None,
            layout: None,
        }
    }

    /// A window leaf of 64 tokens reserves 5 of this plan's 16-token pages.
    const WINDOW_64: LeafKind = LeafKind::Window { tokens: 64 };

    fn leaf(active: u64, evictable: u64, huge_pages: u64) -> LeafUsage {
        LeafUsage {
            pristine: 0,
            active,
            evictable,
            huge_pages,
            evictable_huge_pages: 0,
        }
    }

    /// Two ratio-1 leaves holding 460 little pages each of a pool with 1000
    /// huge pages besides their null pages read 92%; with one leaf's pages
    /// released, 46%. A pristine pool reads zero.
    #[test]
    fn pressure_is_the_share_of_huge_pages_requests_hold() {
        let plan = plan_with_huge(&[1, 1], 1_002);
        let mut usage = Usage {
            pristine: 80,
            leaves: vec![leaf(460, 0, 460), leaf(460, 0, 460)],
            ..Usage::default()
        };
        assert!((pressure_pct(&plan, &usage.leaves) - 92.0).abs() < 1e-9);
        usage.leaves[0].active = 0;
        assert!((pressure_pct(&plan, &usage.leaves) - 46.0).abs() < 1e-9);
        let empty = Usage {
            pristine: 1_000,
            ..Usage::default()
        };
        assert!(pressure_pct(&plan, &empty.leaves).abs() < 1e-9);
    }

    /// Cached pages are room: a claim evicts them.
    #[test]
    fn pressure_counts_cached_pages_as_room() {
        let plan = plan_with_huge(&[1], 1_001);
        let usage = Usage {
            leaves: vec![leaf(300, 700, 1_000)],
            ..Usage::default()
        };
        assert!((pressure_pct(&plan, &usage.leaves) - 30.0).abs() < 1e-9);
    }

    /// Each leaf's held pages count in huge pages at its own ratio: 0 of a
    /// ratio-4 full leaf, 600 of a ratio-2 window leaf (300 huge pages) and
    /// 150 of a ratio-1 recurrent leaf (150) hold 450 of the 998.25 huge
    /// pages left once the null pages (1/4 + 1/2 + 1) are set aside.
    #[test]
    fn pressure_weighs_each_leaf_by_its_ratio() {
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
            leaves: vec![leaf(0, 0, 50), leaf(600, 0, 300), leaf(150, 0, 150)],
            ..Usage::default()
        };
        assert!((pressure_pct(&plan, &usage.leaves) - 100.0 * 450.0 / 998.25).abs() < 1e-9);
    }

    #[test]
    fn maintained_supply_matches_scan_through_pool_transitions() {
        let mut p = pool(&[4, 2], 8);
        let (a, b) = (LeafId(0), LeafId(1));
        let check = |p: &Pool, hits: &[(LeafId, LittleId)]| {
            let claimed = claimed_per_huge(p, hits);
            assert_eq!(
                supply(p, &claimed, &Held::new()),
                supply_scan(p, &claimed, &Held::new())
            );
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
        assert!(can_satisfy(&p, &demand(&[8, 1]), &[], &Held::new()));
        assert!(
            !can_satisfy(&p, &demand(&[9, 1]), &[], &Held::new()),
            "3 huge pages: 2 for leaf0 + 1 for leaf1 max"
        );
        assert!(can_satisfy(&p, &demand(&[4, 2]), &[], &Held::new()));
        assert!(!can_satisfy(&p, &demand(&[5, 2]), &[], &Held::new()));
    }

    #[test]
    fn free_slots_in_open_pages_count() {
        let mut p = pool(&[4], 1);
        let _held = p.alloc_cheap(LeafId(0)).unwrap(); // 3 free slots left
        assert!(can_satisfy(&p, &demand(&[3]), &[], &Held::new()));
        assert!(!can_satisfy(&p, &demand(&[4]), &[], &Held::new()));
    }

    #[test]
    fn evictable_page_counts_once_not_as_open_and_evictable() {
        // one huge page, ratio 4: a cached page and 3 free slots -> evictable
        // (active == 0).
        let mut p = pool(&[4], 1);
        let _ = cache_page(&mut p, LeafId(0), 1);
        assert_eq!(p.evictable_count(), 1);
        // counted once as evictable: yields 4, not 3 free + 1 cached + 4.
        assert!(can_satisfy(&p, &demand(&[4]), &[], &Held::new()));
        assert!(!can_satisfy(&p, &demand(&[5]), &[], &Held::new()));
    }

    #[test]
    fn evictable_page_is_shared_between_leaves_and_counted_once() {
        // leaf0 ratio 2, leaf1 ratio 2, one huge page evictable on leaf0.
        let mut p = pool(&[2, 2], 1);
        let _ = cache_page(&mut p, LeafId(0), 1);
        assert!(
            can_satisfy(&p, &demand(&[0, 2]), &[], &Held::new()),
            "retypable to leaf1"
        );
        assert!(can_satisfy(&p, &demand(&[2, 0]), &[], &Held::new()));
        assert!(
            !can_satisfy(&p, &demand(&[1, 1]), &[], &Held::new()),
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
            can_satisfy(&p, &demand(&[1]), &[], &Held::new()),
            "the cached page is evictable"
        );
        assert!(
            !can_satisfy(&p, &demand(&[1]), &[(l, hit)], &Held::new()),
            "the only evictable page is the request's own hit"
        );
    }

    /// Held pages price as the pool prices them once the holds drop: the
    /// maintained supply with `held` equals a scan of the pool after the
    /// decrefs, and so does the usage gauge. One held page beside a held
    /// request page adds a slot; two that are all their huge page holds make
    /// it an evictable (shared) huge page.
    #[test]
    fn held_pages_price_as_the_pool_after_the_holds_drop() {
        let mut p = pool(&[2, 2], 4);
        let (a, b) = (LeafId(0), LeafId(1));
        let a0 = p.alloc_pristine(a).unwrap();
        let a1 = p.alloc_open(a).unwrap();
        let b0 = p.alloc_pristine(b).unwrap();
        let b1 = p.alloc_open(b).unwrap();
        for (leaf, id) in [(a, a0), (a, a1), (b, b0), (b, b1)] {
            p.meta_mut(leaf, id).node = Some(NodeIdx(0));
        }
        // a0 and both b pages are held only by holds; a1 by a request.
        let ha = p.locate(a, a0).0;
        let hb = p.locate(b, b0).0;
        let held: Held = [(ha, 1), (hb, 2)].into_iter().collect();
        let priced = supply(&p, &HashMap::new(), &held);
        let gauge = usage(&p, &held);
        assert_eq!(priced, supply_scan(&p, &HashMap::new(), &held));
        for (leaf, id, t) in [(a, a0, 1), (b, b0, 2), (b, b1, 3)] {
            p.decref(leaf, id, t);
        }
        assert_eq!(priced, supply(&p, &HashMap::new(), &Held::new()));
        assert_eq!(gauge, p.usage());
        // A claim beside a held page of the same huge page: a0 and b1 held
        // again, b0 claimed.
        p.incref(a, a0);
        p.incref(b, b1);
        let claimed = claimed_per_huge(&p, &[(b, b0)]);
        let held: Held = [(ha, 1), (hb, 1)].into_iter().collect();
        assert_eq!(
            supply(&p, &claimed, &held),
            supply_scan(&p, &claimed, &held)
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
        assert!(can_satisfy(&p, &demand(&[1]), &[], &Held::new()));
        assert!(!can_satisfy(&p, &demand(&[2]), &[], &Held::new()));
    }

    #[test]
    fn a_demand_past_the_integer_width_is_refused_not_wrapped() {
        let p = pool(&[1, 10], 4);
        // Summed over leaves (and per leaf), the charge exceeds u32 and u64
        // headroom for naive arithmetic; it must read as "does not fit".
        assert!(!can_satisfy(
            &p,
            &demand(&[u32::MAX, u32::MAX]),
            &[],
            &Held::new()
        ));
        assert!(!can_satisfy(&p, &demand(&[u32::MAX, 0]), &[], &Held::new()));
        assert!(!can_satisfy(&p, &demand(&[0, u32::MAX]), &[], &Held::new()));
        assert!(plan(&p, &demand(&[u32::MAX, u32::MAX]), &[], &Held::new()).is_err());
        assert!(
            can_satisfy(&p, &demand(&[1, 1]), &[], &Held::new()),
            "and small ones fit"
        );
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
