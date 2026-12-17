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
//! The manager's retained units, their eviction, and the warmup's rules for
//! a refused capture.

use std::{
    hash::Hash,
    ops::{Index, IndexMut},
};

use hashbrown::HashMap;

use super::{
    Candidate, CaptureCtx, SpecCaptureAdapter, UnitKey,
    policy::{Admission, Attempt, CapturePolicy, Eviction, InFlight, OnDemand, StoreAdmission},
};

/// The policy that reproduces an adapter's capture behavior before the
/// manager: candidates in the adapter's order, at most `count_cap` units
/// retained besides the pinned ones, and eviction by least recent use. The
/// warmup answers a failed capture by its [`FailureRule`]; a capture the
/// count cap refuses is such a failure.
// TODO(DISTINF-814): The graph-memory allowance and eviction by kept bytes
// replace the count cap in each adapter's default-change PR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegacyPolicy {
    pub count_cap: usize,
    pub floor_check: FloorCheck,
}

impl LegacyPolicy {
    #[must_use]
    pub fn new(count_cap: usize) -> Self {
        Self {
            count_cap,
            floor_check: FloorCheck::OnceCapAdmits,
        }
    }

    #[must_use]
    pub fn with_floor_check(self, floor_check: FloorCheck) -> Self {
        Self {
            floor_check,
            ..self
        }
    }
}

/// When `CaptureStore::trim` checks free memory, which costs a device
/// sync wherever a floor is set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloorCheck {
    /// Only once the count cap admits a capture: an eviction the cap forces
    /// does not sync (M3 `DSpark`).
    OnceCapAdmits,
    /// Before every eviction, including one the count cap forces, and once
    /// more before trim returns (GLM-5.3-Flash MTP).
    BeforeEachEviction,
}

/// One retained graph: the key it covers, the bridge's graph key, and the
/// adapter's own state for it (its input map and outputs).
#[derive(Debug)]
pub struct Unit<K, P> {
    pub shape: K,
    pub graph: u64,
    pub last_used: u64,
    /// Outside the manager's count cap, and never released by
    /// `CaptureStore::trim` or `CaptureStore::release_except`: a
    /// pinned boot capture is not recaptured mid-serve after a burst of
    /// off-ladder shapes.
    pub pinned: bool,
    pub payload: P,
}

/// The retained units of one capture surface: covering lookup, recency,
/// graph-key minting, and eviction. The store holds no policy of its own —
/// the count cap and floor check are arguments, not state — so a second
/// surface can retain units under a different policy without a second copy
/// of this bookkeeping.
#[derive(Debug)]
pub struct CaptureStore<K, P> {
    units: Vec<Unit<K, P>>,
    /// Exact-key index over the first `indexed` units, so a surface whose
    /// keys have no coverage ([`Self::find_exact`]) looks one up in O(1)
    /// instead of scanning. Units appended past `indexed` are folded in by
    /// the next lookup; a removal clears it, because removal shifts the
    /// indices after the victim.
    index: HashMap<K, usize>,
    indexed: usize,
    /// Bumped on each replay; a unit's `last_used` orders eviction.
    access: u64,
    /// Graph keys minted so far, so a key is never reused.
    minted: u64,
}

// These methods never touch `K`, so they carry no `UnitKey` bound; only
// `find` does.
impl<K, P> CaptureStore<K, P> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            units: Vec::new(),
            index: HashMap::new(),
            indexed: 0,
            access: 0,
            minted: 0,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.units.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.units.is_empty()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Unit<K, P>> {
        self.units.iter()
    }

    /// A graph key under the adapter's `tag` that this store has not
    /// minted before, as long as the mint count stays below `tag`'s lowest
    /// set bit.
    pub fn mint_graph_key(&mut self, tag: u64) -> u64 {
        self.minted += 1;
        debug_assert_eq!(
            self.minted & tag,
            0,
            "the mint count reached the tag's bits"
        );
        tag | self.minted
    }

    /// The key the next [`Self::mint_graph_key`] under `tag` returns, for an
    /// adapter that mints only once its capture succeeds, so that a refused
    /// capture's key goes to the next one. It holds only if nothing mints
    /// between the peek and the mint.
    #[must_use]
    pub fn next_graph_key(&self, tag: u64) -> u64 {
        tag | (self.minted + 1)
    }

    /// Retains a unit as of the last replay, and returns its index.
    pub fn insert(&mut self, shape: K, graph: u64, payload: P) -> usize {
        self.push(shape, graph, false, payload)
    }

    /// [`Self::insert`] for a unit that is never evicted.
    pub fn insert_pinned(&mut self, shape: K, graph: u64, payload: P) -> usize {
        self.push(shape, graph, true, payload)
    }

    fn push(&mut self, shape: K, graph: u64, pinned: bool, payload: P) -> usize {
        self.units.push(Unit {
            shape,
            graph,
            last_used: self.access,
            pinned,
            payload,
        });
        self.units.len() - 1
    }

    /// Marks unit `index` used now, and returns its graph key.
    pub fn touch(&mut self, index: usize) -> u64 {
        self.access += 1;
        let unit = &mut self.units[index];
        unit.last_used = self.access;
        unit.graph
    }

    /// Removes unit `index`, pinned or not: the adapter's own recovery for
    /// a unit whose capture failed.
    pub fn remove(&mut self, index: usize) -> Unit<K, P> {
        self.remove_unit(index)
    }

    /// The shared body of every removal, which drops the exact-key index:
    /// the units after the victim shift down, so their entries would point
    /// at the wrong units. The next [`Self::find_exact`] rebuilds it.
    fn remove_unit(&mut self, index: usize) -> Unit<K, P> {
        self.index.clear();
        self.indexed = 0;
        self.units.remove(index)
    }

    /// Whether `count_cap` admits one more unpinned unit.
    #[must_use]
    pub fn admits_capture(&self, count_cap: usize) -> bool {
        self.units.iter().filter(|unit| !unit.pinned).count() < count_cap
    }

    /// Evicts until `count_cap` admits a capture and `short(cx)` reports
    /// enough free memory, least recently used first, never a pinned unit
    /// or the unit with graph key `protected`. When `short` runs is the
    /// [`FloorCheck`] argument. `release` gets each victim and the last
    /// `short` answer. Returns that last answer: once true, only units
    /// trim cannot evict (pinned or protected) remain, so the caller
    /// refuses the capture. Under [`FloorCheck::OnceCapAdmits`] a cap that
    /// never admits leaves `short` unasked, and the answer is false. Only
    /// the store's tests call it; eviction goes through [`Self::trim_keep`].
    #[cfg(test)]
    pub(super) fn trim<C: ?Sized>(
        &mut self,
        count_cap: usize,
        floor_check: FloorCheck,
        cx: &mut C,
        protected: Option<u64>,
        short: impl FnMut(&mut C) -> bool,
        release: impl FnMut(&mut C, Unit<K, P>, bool),
    ) -> bool {
        match protected {
            Some(key) => {
                let protected = [key];
                self.trim_keep(count_cap, floor_check, cx, &protected, short, release)
            }
            None => self.trim_keep(count_cap, floor_check, cx, &[], short, release),
        }
    }

    /// Evicts as `trim` does (least recently used first, until `count_cap`
    /// admits a capture and `short(cx)` reports enough free memory),
    /// protecting every graph key `keep` names: the capture policy's evict
    /// reads its in-flight keys from inside, so no driver can forget the
    /// keep set.
    pub(super) fn trim_keep<C: ?Sized>(
        &mut self,
        count_cap: usize,
        floor_check: FloorCheck,
        cx: &mut C,
        keep: &[u64],
        mut short: impl FnMut(&mut C) -> bool,
        mut release: impl FnMut(&mut C, Unit<K, P>, bool),
    ) -> bool {
        let mut below_floor = false;
        loop {
            let admits = self.admits_capture(count_cap);
            if admits || floor_check == FloorCheck::BeforeEachEviction {
                below_floor = short(cx);
            }
            if admits && !below_floor {
                break;
            }
            let victim = self
                .units
                .iter()
                .enumerate()
                .filter(|(_, unit)| !unit.pinned && !keep.contains(&unit.graph))
                .min_by_key(|(_, unit)| unit.last_used)
                .map(|(index, _)| index);
            let Some(victim) = victim else {
                break;
            };
            release(cx, self.remove_unit(victim), below_floor);
        }
        below_floor
    }

    /// Evicts every unpinned unit whose graph key is not in `keep`, in
    /// order, and returns how many went.
    pub(super) fn release_except(
        &mut self,
        keep: &[u64],
        mut release: impl FnMut(Unit<K, P>),
    ) -> usize {
        let before = self.units.len();
        // The kept units re-pack at new indices, so the exact-key index goes
        // with the released ones; the next `find_exact` rebuilds it.
        self.index.clear();
        self.indexed = 0;
        let (kept, released): (Vec<_>, Vec<_>) = std::mem::take(&mut self.units)
            .into_iter()
            .partition(|unit| unit.pinned || keep.contains(&unit.graph));
        self.units = kept;
        released.into_iter().for_each(&mut release);
        before - self.units.len()
    }
}

impl<K: UnitKey, P> CaptureStore<K, P> {
    /// The cheapest unit that covers `need`, the earliest of a tie.
    #[must_use]
    pub fn find(&self, need: &K) -> Option<usize> {
        self.units
            .iter()
            .enumerate()
            .filter(|(_, unit)| unit.shape.covers(need))
            .min_by_key(|(_, unit)| unit.shape.replay_cost())
            .map(|(index, _)| index)
    }
}

impl<K: UnitKey + Hash + Clone, P> CaptureStore<K, P> {
    /// The unit retained under exactly `need`, where [`Self::find`] scans
    /// for the cheapest one that covers it. The index holds the units
    /// retained when it was last built; units appended since are folded in
    /// here, and a removal rebuilds it from scratch.
    pub fn find_exact(&mut self, need: &K) -> Option<usize> {
        self.index.reserve(self.units.len() - self.indexed);
        for (index, unit) in self.units.iter().enumerate().skip(self.indexed) {
            self.index.insert(unit.shape.clone(), index);
        }
        self.indexed = self.units.len();
        self.index.get(need).copied()
    }
}

impl<K, P> Default for CaptureStore<K, P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a, K, P> IntoIterator for &'a CaptureStore<K, P> {
    type Item = &'a Unit<K, P>;
    type IntoIter = std::slice::Iter<'a, Unit<K, P>>;

    fn into_iter(self) -> Self::IntoIter {
        self.units.iter()
    }
}

impl<K, P> Index<usize> for CaptureStore<K, P> {
    type Output = Unit<K, P>;

    fn index(&self, index: usize) -> &Unit<K, P> {
        &self.units[index]
    }
}

impl<K, P> IndexMut<usize> for CaptureStore<K, P> {
    fn index_mut(&mut self, index: usize) -> &mut Unit<K, P> {
        &mut self.units[index]
    }
}

/// The one capture manager every registry decode surface holds: plain
/// decode and each registry spec adapter. It owns
/// the retained units (a [`CaptureStore`]), the store-side retention
/// parameters ([`LegacyPolicy`]) and the decisions around the units (a
/// [`CapturePolicy`]). A registry spec adapter shares failure memory, its
/// in-flight steps and eviction through it, while its admission caps and
/// floors stay adapter-side; plain decode also admits through it. `R` is
/// the input set an in-flight step keeps alive, for the surfaces that
/// retain one.
pub struct SpecCaptureManager<K, P, R = ()> {
    policy: LegacyPolicy,
    store: CaptureStore<K, P>,
    decisions: CapturePolicy<K, R>,
}

impl<K, P, R> std::fmt::Debug for SpecCaptureManager<K, P, R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpecCaptureManager")
            .field("policy", &self.policy)
            .field("units", &self.store.len())
            .finish_non_exhaustive()
    }
}

impl<K: UnitKey + Eq + Hash + Clone, P, R> SpecCaptureManager<K, P, R> {
    /// A manager that captures only what its warmup planned: a shape past
    /// it runs eager ([`OnDemand::Never`]).
    #[must_use]
    pub fn new(policy: LegacyPolicy) -> Self {
        Self::with_on_demand(policy, OnDemand::Never)
    }

    /// A manager whose surface also captures past its warmup plan, as
    /// `on_demand` says.
    #[must_use]
    pub fn with_on_demand(policy: LegacyPolicy, on_demand: OnDemand) -> Self {
        Self {
            policy,
            store: CaptureStore::new(),
            decisions: CapturePolicy::new(on_demand),
        }
    }

    /// See `CaptureStore::find_exact`.
    pub fn find_exact(&mut self, need: &K) -> Option<usize> {
        self.store.find_exact(need)
    }

    /// See [`CapturePolicy::admit`], with this manager's count cap as the
    /// store's answer: for an adapter whose cap is the manager's own.
    pub fn admit(&mut self, key: &K, on_demand: bool) -> Admission {
        let store = StoreAdmission::cap(self.admits_capture());
        self.decisions.admit(key, on_demand, store)
    }

    /// See [`CapturePolicy::admit`], for a surface that answers the store
    /// side itself (an eviction's answer, or a cap of its own).
    pub fn admit_with(&mut self, key: &K, on_demand: bool, store: StoreAdmission) -> Admission {
        self.decisions.admit(key, on_demand, store)
    }

    /// See [`CapturePolicy::record`].
    pub fn record(&mut self, key: &K, on_demand: bool, attempt: Attempt) {
        self.decisions.record(key, on_demand, attempt);
    }

    /// See [`CapturePolicy::hard_declined`].
    #[must_use]
    pub fn hard_declined(&self, key: &K) -> bool {
        self.decisions.hard_declined(key)
    }

    /// See [`CapturePolicy::failed_count`].
    #[must_use]
    pub fn failed_count(&self) -> usize {
        self.decisions.failed_count()
    }

    /// See [`CapturePolicy::refused_count`].
    #[must_use]
    pub fn refused_count(&self) -> usize {
        self.decisions.refused_count()
    }

    /// The in-flight steps whose units this manager protects from eviction.
    pub fn in_flight(&mut self) -> &mut InFlight<R> {
        self.decisions.in_flight()
    }

    /// The only trim and release path: see [`CapturePolicy::evict`], which
    /// reads the in-flight keep set from inside.
    pub fn evict<C: ?Sized>(
        &mut self,
        cx: &mut C,
        demand: Eviction,
        short: impl FnMut(&mut C) -> bool,
        release: impl FnMut(&mut C, Unit<K, P>, bool),
    ) -> StoreAdmission {
        self.decisions
            .evict(&mut self.store, cx, demand, short, release)
    }

    /// [`Self::evict`] under this manager's own retention parameters:
    /// trim to its count cap, checking the floor where its policy says.
    pub fn evict_to_policy<C: ?Sized>(
        &mut self,
        cx: &mut C,
        short: impl FnMut(&mut C) -> bool,
        release: impl FnMut(&mut C, Unit<K, P>, bool),
    ) -> StoreAdmission {
        let demand = Eviction::Trim {
            count_cap: self.policy.count_cap,
            floor_check: self.policy.floor_check,
        };
        self.evict(cx, demand, short, release)
    }
}

impl<K: UnitKey, P, R> SpecCaptureManager<K, P, R> {
    #[must_use]
    pub fn policy(&self) -> LegacyPolicy {
        self.policy
    }

    pub fn set_count_cap(&mut self, count_cap: usize) {
        self.policy.count_cap = count_cap;
    }

    /// `adapter`'s boot candidates, unchanged: a repeated candidate warms as
    /// a hit, which resets the warmup's run of failures, so dropping one
    /// could end a sweep sooner.
    #[must_use]
    pub fn plan<A: SpecCaptureAdapter>(
        &self,
        adapter: &A,
        ctx: &CaptureCtx,
    ) -> Vec<Candidate<A::Exact>> {
        adapter.candidates(ctx)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.store.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Unit<K, P>> {
        self.store.iter()
    }

    /// See `CaptureStore::admits_capture`, under this manager's count
    /// cap.
    #[must_use]
    pub fn admits_capture(&self) -> bool {
        self.store.admits_capture(self.policy.count_cap)
    }

    /// See `CaptureStore::find`.
    #[must_use]
    pub fn find(&self, need: &K) -> Option<usize> {
        self.store.find(need)
    }

    /// See `CaptureStore::mint_graph_key`.
    pub fn mint_graph_key(&mut self, tag: u64) -> u64 {
        self.store.mint_graph_key(tag)
    }

    /// See `CaptureStore::next_graph_key`.
    #[must_use]
    pub fn next_graph_key(&self, tag: u64) -> u64 {
        self.store.next_graph_key(tag)
    }

    /// See `CaptureStore::insert`.
    pub fn insert(&mut self, shape: K, graph: u64, payload: P) -> usize {
        self.store.insert(shape, graph, payload)
    }

    /// See `CaptureStore::insert_pinned`.
    pub fn insert_pinned(&mut self, shape: K, graph: u64, payload: P) -> usize {
        self.store.insert_pinned(shape, graph, payload)
    }

    /// See `CaptureStore::touch`.
    pub fn touch(&mut self, index: usize) -> u64 {
        self.store.touch(index)
    }

    /// See `CaptureStore::remove`. Only for a unit whose capture failed and
    /// that no step has replayed: it bypasses the in-flight keep set that
    /// eviction honors.
    pub fn remove(&mut self, index: usize) -> Unit<K, P> {
        self.store.remove(index)
    }
}

impl<'a, K, P, R> IntoIterator for &'a SpecCaptureManager<K, P, R> {
    type Item = &'a Unit<K, P>;
    type IntoIter = std::slice::Iter<'a, Unit<K, P>>;

    fn into_iter(self) -> Self::IntoIter {
        self.store.iter()
    }
}

impl<K, P, R> Index<usize> for SpecCaptureManager<K, P, R> {
    type Output = Unit<K, P>;

    fn index(&self, index: usize) -> &Unit<K, P> {
        &self.store[index]
    }
}

impl<K, P, R> IndexMut<usize> for SpecCaptureManager<K, P, R> {
    fn index_mut(&mut self, index: usize) -> &mut Unit<K, P> {
        &mut self.store[index]
    }
}

/// How one boot capture attempt went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureOutcome {
    /// A new unit was captured.
    Captured,
    /// A retained unit already covers the target.
    Hit,
    /// The capture attempt failed.
    Failed,
    /// The adapter rejected the shape before attempting capture.
    Refused,
}

/// Ends a warmup sweep at a run of failed captures, so a sweep the device
/// cannot fit does not walk every remaining target for nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StopRule {
    max_consecutive_failures: usize,
    consecutive_failures: usize,
}

impl StopRule {
    #[must_use]
    pub fn new(max_consecutive_failures: usize) -> Self {
        Self {
            max_consecutive_failures,
            consecutive_failures: 0,
        }
    }

    /// Records `outcome` and returns whether the sweep stops here, which
    /// an adapter that consistently refuses capture can also reach.
    pub fn record(&mut self, outcome: CaptureOutcome) -> bool {
        if matches!(outcome, CaptureOutcome::Failed | CaptureOutcome::Refused) {
            self.consecutive_failures += 1;
        } else {
            self.consecutive_failures = 0;
        }
        self.stopped()
    }

    #[must_use]
    pub fn stopped(&self) -> bool {
        self.consecutive_failures >= self.max_consecutive_failures
    }

    #[must_use]
    pub fn consecutive_failures(&self) -> usize {
        self.consecutive_failures
    }
}

/// A target's size on the axes a captured graph grows with, for
/// [`FailureSkip`]. `width` is the verify width the graph is built at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SizeClass {
    pub rows: usize,
    pub bound: usize,
    pub width: usize,
}

/// The targets a warmup sweep's failed captures rule out.
///
/// An attempted capture can fail because no free block holds the graph, and the sweep's
/// captures only shrink the blocks, so every target at least as large on every
/// axis is skipped while the smaller ones are still bought: a free list
/// fragmented below one graph's size keeps room for many smaller graphs. Once
/// the smallest target fails, the sweep ends. A refusal supplies no size evidence.
#[derive(Debug, Default)]
pub struct FailureSkip {
    ruled_out: Vec<SizeClass>,
}

impl FailureSkip {
    /// Records a failed capture at `size`.
    pub fn record(&mut self, size: SizeClass) {
        self.ruled_out.push(size);
    }

    /// Whether a failed capture rules out a target of `size`.
    #[must_use]
    pub fn skips(&self, size: SizeClass) -> bool {
        self.ruled_out.iter().any(|failed| {
            size.rows >= failed.rows && size.bound >= failed.bound && size.width >= failed.width
        })
    }
}

/// How a warmup sweep answers a failed capture. A boot with one verify width
/// per target keeps the run-of-failures stop; one with several skips only
/// what a refusal rules out, since its narrower widths still fit.
#[derive(Debug)]
pub enum FailureRule {
    Stop(StopRule),
    Skip(FailureSkip),
}

impl FailureRule {
    #[must_use]
    pub fn new(several_widths: bool, max_consecutive_failures: usize) -> Self {
        if several_widths {
            Self::Skip(FailureSkip::default())
        } else {
            Self::Stop(StopRule::new(max_consecutive_failures))
        }
    }

    /// Whether the sweep passes over a target of `size` without trying it.
    #[must_use]
    pub fn skips(&self, size: SizeClass) -> bool {
        match self {
            Self::Stop(_) => false,
            Self::Skip(skip) => skip.skips(size),
        }
    }

    /// Records `outcome` at `size` and returns whether the sweep stops here.
    pub fn record(&mut self, outcome: CaptureOutcome, size: SizeClass) -> bool {
        match self {
            Self::Stop(stop) => stop.record(outcome),
            Self::Skip(skip) => {
                if outcome == CaptureOutcome::Failed {
                    skip.record(size);
                }
                false
            }
        }
    }

    #[must_use]
    pub fn stopped(&self) -> bool {
        matches!(self, Self::Stop(stop) if stop.stopped())
    }

    #[must_use]
    pub fn consecutive_failures(&self) -> usize {
        match self {
            Self::Stop(stop) => stop.consecutive_failures(),
            Self::Skip(_) => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row count and a bound; a unit covers any need it fits.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    struct Fits(usize, usize);

    impl UnitKey for Fits {
        fn covers(&self, need: &Self) -> bool {
            self.0 >= need.0 && self.1 >= need.1
        }

        fn replay_cost(&self) -> u128 {
            (self.0 * self.1) as u128
        }
    }

    fn manager(count_cap: usize, units: &[(usize, usize, u64)]) -> SpecCaptureManager<Fits, ()> {
        let mut manager = SpecCaptureManager::new(LegacyPolicy::new(count_cap));
        for &(rows, bound, last_used) in units {
            let graph = manager.mint_graph_key(0x100);
            let index = manager.insert(Fits(rows, bound), graph, ());
            manager[index].last_used = last_used;
        }
        manager
    }

    fn graphs(manager: &SpecCaptureManager<Fits, ()>) -> Vec<u64> {
        manager.iter().map(|unit| unit.graph).collect()
    }

    /// The store's trim under the manager's own count cap and floor check:
    /// the store-level semantics these tests pin.
    fn trim<K, P, R, C: ?Sized>(
        manager: &mut SpecCaptureManager<K, P, R>,
        cx: &mut C,
        protected: Option<u64>,
        short: impl FnMut(&mut C) -> bool,
        release: impl FnMut(&mut C, Unit<K, P>, bool),
    ) -> bool {
        let policy = manager.policy;
        manager.store.trim(
            policy.count_cap,
            policy.floor_check,
            cx,
            protected,
            short,
            release,
        )
    }

    #[test]
    fn the_store_retains_looks_up_and_releases_without_a_policy() {
        let mut store = CaptureStore::<Fits, ()>::default();
        assert!(store.admits_capture(1), "an empty store admits one capture");
        assert!(!store.admits_capture(0), "a cap of zero admits nothing");
        let graph = store.mint_graph_key(0x100);
        let index = store.insert(Fits(2, 4), graph, ());
        assert_eq!(store.find(&Fits(1, 1)), Some(index));
        assert_eq!(store.find(&Fits(3, 1)), None);
        assert_eq!(store.touch(index), graph);
        assert_eq!(store[index].last_used, 1);
        assert_eq!(store.release_except(&[graph], |_| ()), 0);
        assert_eq!(store.remove(index).graph, graph);
        assert!(store.is_empty());
        assert_eq!(store.len(), 0);
        // A count cap of zero evicts the unit without ever asking the
        // floor: the cap never admits, and `OnceCapAdmits` asks only once
        // it does.
        let graph = store.mint_graph_key(0x100);
        store.insert(Fits(2, 4), graph, ());
        let mut released = Vec::new();
        let short = store.trim(
            0,
            FloorCheck::OnceCapAdmits,
            &mut released,
            None,
            |_| false,
            |released, unit, below| released.push((unit.graph, below)),
        );
        assert!(!short);
        assert_eq!(released, [(graph, false)]);
        assert!(store.is_empty());
    }

    /// `find_exact` is only as good as the index behind it, which a removal
    /// shifts: a unit taken out of the middle must not leave the index
    /// pointing at its neighbors' old positions, and a unit appended after a
    /// lookup must still be found.
    #[test]
    fn the_exact_index_stays_right_across_removal() {
        let mut store = CaptureStore::<Fits, ()>::default();
        let mut units = Vec::new();
        for rows in 1..=3 {
            let key = Fits(rows, rows);
            let graph = store.mint_graph_key(0x100);
            let index = store.insert(key, graph, ());
            assert_eq!(store.find_exact(&key), Some(index));
            units.push((key, graph, index));
        }
        store.remove(units[1].2);
        assert_eq!(store.find_exact(&units[0].0), Some(units[0].2));
        assert_eq!(store.find_exact(&units[1].0), None);
        assert_eq!(store.find_exact(&units[2].0), Some(1), "shifted down");
        // A unit appended after the index was built is folded in, and
        // `release_except` re-packs the kept units at new indices.
        let key = Fits(4, 4);
        let graph = store.mint_graph_key(0x100);
        let index = store.insert(key, graph, ());
        assert_eq!(store.find_exact(&key), Some(index));
        assert_eq!(store.release_except(&[graph], |_| ()), 2);
        assert_eq!(store.find_exact(&key), Some(0));
    }

    #[test]
    fn lookup_takes_the_cheapest_covering_unit_and_the_first_of_a_tie() {
        let manager = manager(8, &[(8, 512, 0), (4, 1024, 0), (4, 256, 0), (2, 2048, 0)]);
        assert_eq!(manager.find(&Fits(3, 200)), Some(2));
        assert_eq!(manager.find(&Fits(4, 300)), Some(0), "8x512 ties 4x1024");
        assert_eq!(manager.find(&Fits(2, 1500)), Some(3));
        assert_eq!(manager.find(&Fits(9, 1)), None);
    }

    #[test]
    fn keys_mint_once_and_touch_orders_recency() {
        let mut manager = manager(8, &[(1, 1, 0), (2, 2, 0)]);
        assert_eq!(graphs(&manager), [0x101, 0x102]);
        assert_eq!(manager.next_graph_key(0x100), 0x103);
        assert_eq!(
            manager.next_graph_key(0x100),
            0x103,
            "peeking mints nothing"
        );
        assert_eq!(manager.touch(1), 0x102);
        assert_eq!(manager.touch(0), 0x101);
        assert_eq!((manager[0].last_used, manager[1].last_used), (2, 1));
        let index = manager.insert(Fits(3, 3), 0x103, ());
        assert_eq!(manager[index].last_used, 2, "inserted as of the last touch");
    }

    #[test]
    fn the_count_cap_evicts_least_recent_first_and_spares_the_protected() {
        let mut manager = manager(3, &[(1, 1, 5), (2, 2, 2), (3, 3, 9), (4, 4, 2), (5, 5, 1)]);
        let mut released = Vec::new();
        trim(
            &mut manager,
            &mut released,
            Some(0x105),
            |_| false,
            |released, unit, below| released.push((unit.graph, below)),
        );
        assert_eq!(released, [(0x102, false), (0x104, false), (0x101, false)]);
        assert_eq!(graphs(&manager), [0x103, 0x105]);
    }

    #[test]
    fn memory_evicts_once_the_cap_admits_until_it_is_not_short() {
        let mut manager = manager(8, &[(1, 1, 1), (2, 2, 2), (3, 3, 3)]);
        // Short twice: two victims go, then the third check passes.
        let mut checks = vec![false, true, true];
        let mut released = Vec::new();
        trim(
            &mut manager,
            &mut released,
            None,
            |_| checks.pop().expect("checked at most three times"),
            |released, unit, below| released.push((unit.graph, below)),
        );
        assert_eq!(released, [(0x101, true), (0x102, true)]);
        assert!(checks.is_empty());
        // Nothing left but the protected unit: the loop ends though short.
        let mut released = Vec::new();
        trim(
            &mut manager,
            &mut released,
            Some(0x103),
            |_| true,
            |r, u, _| r.push(u.graph),
        );
        assert!(released.is_empty());
        assert_eq!(graphs(&manager), [0x103]);
    }

    #[test]
    fn checking_before_each_eviction_asks_even_while_the_cap_evicts() {
        let mut manager = manager(2, &[(1, 1, 3), (2, 2, 1), (3, 3, 2)]);
        manager.policy.floor_check = FloorCheck::BeforeEachEviction;
        // Asked before each of the two evictions the cap forces, then once
        // more: the first reads short, which the release reports.
        let mut checks = vec![false, false, true];
        let mut released = Vec::new();
        let short = trim(
            &mut manager,
            &mut released,
            None,
            |_| checks.pop().expect("checked at most three times"),
            |released, unit, below| released.push((unit.graph, below)),
        );
        assert!(!short);
        assert!(checks.is_empty());
        assert_eq!(released, [(0x102, true), (0x103, false)]);
        // Short with nothing left to evict: the shortfall is reported.
        let mut released = Vec::new();
        assert!(trim(
            &mut manager,
            &mut released,
            Some(0x101),
            |_| true,
            |r, u, _| r.push(u.graph)
        ));
        assert!(released.is_empty());
    }

    #[test]
    fn pinned_units_stay_outside_the_count_cap_and_are_never_evicted() {
        let mut manager = manager(2, &[]);
        for (rows, last_used) in [(1, 0), (2, 5), (3, 1), (4, 2)] {
            let graph = manager.mint_graph_key(0x100);
            let index = if rows <= 2 {
                manager.insert_pinned(Fits(rows, rows), graph, ())
            } else {
                manager.insert(Fits(rows, rows), graph, ())
            };
            manager[index].last_used = last_used;
        }
        assert!(!manager.admits_capture(), "two unpinned units fill the cap");
        let mut released = Vec::new();
        trim(
            &mut manager,
            &mut released,
            None,
            |_| false,
            |r, u, _| r.push(u.graph),
        );
        assert_eq!(released, [0x103]);
        let mut released = Vec::new();
        trim(
            &mut manager,
            &mut released,
            None,
            |_| true,
            |r, u, _| r.push(u.graph),
        );
        assert_eq!(released, [0x104], "memory never evicts a pinned unit");
        assert_eq!(graphs(&manager), [0x101, 0x102]);
        assert!(manager.admits_capture());
        let mut released = Vec::new();
        assert_eq!(
            manager
                .store
                .release_except(&[], |u| released.push(u.graph)),
            0
        );
        assert!(released.is_empty(), "release_except spares pinned units");
    }

    #[test]
    fn release_except_keeps_order_and_counts() {
        let mut manager = manager(8, &[(1, 1, 0), (2, 2, 0), (3, 3, 0), (4, 4, 0)]);
        let mut released = Vec::new();
        assert_eq!(
            manager
                .store
                .release_except(&[0x103, 0x101], |unit| released.push(unit.graph)),
            2
        );
        assert_eq!(released, [0x102, 0x104]);
        assert_eq!(graphs(&manager), [0x101, 0x103]);
        assert!(manager.admits_capture());
        manager.set_count_cap(2);
        assert!(!manager.admits_capture());
    }

    #[test]
    fn the_stop_rule_ends_at_a_run_of_failures_and_resets_on_progress() {
        use CaptureOutcome::{Captured, Failed, Hit};
        let mut stop = StopRule::new(3);
        let outcomes = [Failed, Failed, Hit, Failed, Captured, Failed, Failed];
        assert!(outcomes.into_iter().all(|o| !stop.record(o)));
        assert_eq!(stop.consecutive_failures(), 2);
        assert!(stop.record(Failed));
        assert!(stop.stopped());
    }

    fn size(rows: usize, bound: usize, width: usize) -> SizeClass {
        SizeClass { rows, bound, width }
    }

    #[test]
    fn a_failed_size_rules_out_only_the_targets_at_least_as_large() {
        let mut failed = FailureSkip::default();
        assert!(!failed.skips(size(1, 1, 1)));
        failed.record(size(3, 64, 7));
        assert!(failed.skips(size(3, 64, 7)));
        assert!(failed.skips(size(4, 64, 7)), "more rows is a larger graph");
        assert!(
            failed.skips(size(3, 128, 7)),
            "a longer bound is a larger graph"
        );
        assert!(
            failed.skips(size(3, 64, 9)),
            "a wider verify is a larger graph"
        );
        assert!(!failed.skips(size(2, 64, 7)), "fewer rows still fits");
        assert!(!failed.skips(size(3, 32, 7)), "a shorter bound still fits");
        assert!(
            !failed.skips(size(3, 64, 5)),
            "a narrower verify still fits"
        );
    }

    /// One width per target stops at the run and never skips; several widths
    /// skip what an attempted capture rules out and never stop.
    #[test]
    fn the_failure_rule_follows_the_boot_widths() {
        use CaptureOutcome::{Failed, Refused};
        let mut one = FailureRule::new(false, 2);
        assert!(!one.record(Refused, size(3, 64, 2)));
        assert!(!one.skips(size(4, 64, 2)), "the stop rule never skips");
        assert!(one.record(Refused, size(1, 64, 2)));
        assert!(one.stopped());
        let mut several = FailureRule::new(true, 2);
        assert!(!several.record(Refused, size(1, 64, 1)));
        assert!(!several.skips(size(4, 64, 2)));
        assert!(!several.record(Failed, size(3, 64, 2)));
        assert!(!several.record(Failed, size(3, 64, 1)));
        assert!(several.skips(size(4, 64, 2)));
        assert!(!several.stopped());
    }

    struct Ladder;

    impl SpecCaptureAdapter for Ladder {
        type Exact = u8;

        fn candidates(&self, ctx: &CaptureCtx) -> Vec<Candidate<u8>> {
            [2, 8, 2, 4]
                .into_iter()
                .map(|rows| Candidate {
                    exact: 0,
                    rows: rows.min(ctx.max_batch),
                    bound: ctx.max_cache_len,
                    run_start: 0,
                    claim: ctx.max_cache_len,
                })
                .collect()
        }

        fn sampling_buckets(&self) -> Vec<(i64, f32)> {
            vec![(1, 1.0)]
        }
    }

    #[test]
    fn the_legacy_plan_is_the_adapters_own_list_unchanged() {
        let manager: SpecCaptureManager<Fits, ()> = SpecCaptureManager::new(LegacyPolicy::new(4));
        let ctx = CaptureCtx {
            max_batch: 6,
            sm_count: 148,
            k: 3,
            max_cache_len: 512,
        };
        let rows: Vec<_> = manager.plan(&Ladder, &ctx).iter().map(|c| c.rows).collect();
        assert_eq!(rows, [2, 6, 2, 4], "a repeat stays: it warms as a hit");
    }
}
