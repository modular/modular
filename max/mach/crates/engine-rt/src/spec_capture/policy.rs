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
//! The one capture policy the decode surfaces drive (DISTINF-814).
//!
//! [`CaptureStore`] shares the retained units between plain decode and the
//! speculative adapters, but failure, retry and in-flight state was
//! not shared: the plain manager kept its own `failed`/`refused`
//! maps and each registry adapter its own `failed` set, each with the same
//! rules restated. [`CapturePolicy`] owns only the decisions — what a
//! surface admits, what an attempt recorded, and the one trim and release
//! path — while each driver keeps its own keys, store and public surface.
//!
//! Drivers differ where they must, as arguments rather than as
//! re-implementations: the plain manager never evicts and answers its cap
//! itself ([`StoreAdmission::cap`]), while a surface with a count cap trims
//! through [`CapturePolicy::evict`]; a warmup refusal fails its key for the
//! process, while an on-demand one backs off ([`OnDemand`]).
//!
//! The registry spec adapters share the failure memory, the in-flight steps
//! and eviction; they keep their admission caps and floors themselves, so
//! only plain decode reaches [`CapturePolicy::admit`].

use std::hash::Hash;

use hashbrown::{HashMap, HashSet};
use tracing::warn;

use super::manager::{CaptureStore, FloorCheck, Unit};

/// How a surface captures past its warmup plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnDemand {
    /// The warmup plan is the whole plan: a step past it runs eager.
    Never,
    /// A shape the warmup missed captures on demand, retried at each
    /// power-of-two miss: a floor that stays binding costs a drain per
    /// doubling, not per step.
    PowerOfTwo,
}

/// What the store says when the policy asks to admit a capture: the answer
/// of [`CapturePolicy::evict`], or [`StoreAdmission::cap`] from a surface
/// that never evicts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreAdmission {
    /// Whether the store's cap still holds room for one more unit.
    pub cap_admits: bool,
    /// Whether the free-memory floor was short at the last eviction, so
    /// the capture is declined without another sync.
    pub floor_short: bool,
    /// How many units the last eviction released.
    pub released: usize,
}

impl StoreAdmission {
    /// The store's answer for a surface that never evicts: the cap alone,
    /// no floor asked, nothing released.
    #[must_use]
    pub fn cap(admits: bool) -> Self {
        Self {
            cap_admits: admits,
            floor_short: false,
            released: 0,
        }
    }
}

/// Why the policy declined a capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decline {
    /// The key's capture failed before, or its warmup was refused: the
    /// shape runs eager for the process.
    Failed,
    /// The store's cap is full.
    Capped,
    /// The free-memory floor is short.
    Floor,
    /// An on-demand capture backed off: not this miss.
    Backoff,
}

/// The policy's answer to a capture attempt.
#[derive(Debug, PartialEq, Eq)]
pub enum Admission {
    /// A planned capture may proceed: warmup, or a synchronous step.
    Proceed,
    /// An on-demand capture is due now.
    Capture,
    Decline(Decline),
}

/// What a capture attempt did, as the single input of
/// [`CapturePolicy::record`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attempt {
    /// The capture succeeded and its unit is retained.
    Captured,
    /// The capture produced no graph and the driver does not tell a refusal
    /// apart (a registry spec adapter), or a warmup could not stage its
    /// inputs: the key runs eager for the process. The bridge ends the
    /// process on a capture that fails in the record.
    Failed,
    /// The bridge refused the capture: a device could not hold the eager
    /// room. At warmup the key is failed for the process (the floor
    /// binds); on demand it backs off.
    Refused,
    /// The input set the capture would stage could not be built: retried
    /// on demand like a refusal. A warmup that cannot stage records
    /// [`Attempt::Failed`] instead, so this never arrives at warmup.
    Unstaged,
}

/// One trim or release the policy runs on the store, as the only entry
/// point past [`CapturePolicy::evict`].
#[derive(Clone, Copy, Debug)]
pub enum Eviction {
    /// Trim to `count_cap`, down the free-memory floor, checked where
    /// `floor_check` says.
    Trim {
        count_cap: usize,
        floor_check: FloorCheck,
    },
    /// Release every unit no in-flight step holds.
    ReleaseAll,
}

/// A step in flight on a captured unit: its graph key is protected from
/// every eviction until the step retires, and the inputs a failed capture
/// left the step reading stay alive with it.
///
/// A step that is dropped without retiring keeps its protection: the
/// entries stay, and the drop warns; a release on drop could free a graph
/// or an input set a device still reads.
pub struct InFlight<R> {
    flights: HashMap<u64, Flight<R>>,
}

struct Flight<R> {
    graph: u64,
    retained: Option<R>,
}

impl<R> Default for InFlight<R> {
    fn default() -> Self {
        Self {
            flights: HashMap::new(),
        }
    }
}

impl<R> InFlight<R> {
    /// A step launched on the unit with graph key `graph`, holding
    /// `retained` inputs alive until it retires.
    pub fn launched(&mut self, seq: u64, graph: u64, retained: Option<R>) {
        self.flights.insert(seq, Flight { graph, retained });
    }

    /// The step `seq` retired, whatever its outcome: its unit loses its
    /// protection and its retained inputs, if any, drop here.
    pub fn retired(&mut self, seq: u64) -> Option<R> {
        self.flights.remove(&seq).and_then(|flight| flight.retained)
    }

    /// Every graph key a step still holds, as the keep set of an eviction.
    fn graph_keys(&self) -> Vec<u64> {
        self.flights.values().map(|flight| flight.graph).collect()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.flights.is_empty()
    }
}

impl<R> Drop for InFlight<R> {
    fn drop(&mut self) {
        if !self.flights.is_empty() {
            warn!(
                steps = self.flights.len(),
                "capture steps still in flight at teardown; their units keep \
                 their eviction protection"
            );
        }
    }
}

/// The backoff ladder of one on-demand key: how many misses it has taken
/// since its first refused attempt. A capture is retried at each
/// power-of-two miss, with no limit.
struct Ladder {
    misses: u64,
}

/// The one capture policy: what a surface admits, what an attempt
/// recorded, and the only trim and release path. Generic over the capture
/// key `K` (the plain manager's decode key, a spec adapter's shape)
/// and over `R`, the inputs a driver's in-flight steps retain.
pub struct CapturePolicy<K, R = ()> {
    on_demand: OnDemand,
    failed: HashSet<K>,
    /// Warmup refusals, as the keys the floor refused: the floor binds, so
    /// those keys never capture again. Every refused key is also a failed
    /// key (the two sets are inserted together), so the difference below
    /// cannot wrap.
    refused: HashSet<K>,
    /// The on-demand backoff ladder, one entry per key that was refused or
    /// could not stage.
    backoff: HashMap<K, Ladder>,
    in_flight: InFlight<R>,
}

impl<K: Eq + Hash + Clone, R> CapturePolicy<K, R> {
    #[must_use]
    pub fn new(on_demand: OnDemand) -> Self {
        Self {
            on_demand,
            failed: HashSet::new(),
            refused: HashSet::new(),
            backoff: HashMap::new(),
            in_flight: InFlight::default(),
        }
    }

    /// How many keys failed for the process, warmup refusals excluded.
    #[must_use]
    pub fn failed_count(&self) -> usize {
        self.failed.len() - self.refused.len()
    }

    /// How many warmup captures the floor refused.
    #[must_use]
    pub fn refused_count(&self) -> usize {
        self.refused.len()
    }

    /// Whether `key` is past capturing whatever the store says — a key whose
    /// capture failed — without an evict first: the
    /// cheap declines, so a driver whose evict costs a device sync checks
    /// them before it runs one.
    #[must_use]
    pub fn hard_declined(&self, key: &K) -> bool {
        self.failed.contains(key)
    }

    /// Whether the capture of `key` may proceed now: the cheap declines
    /// first, then the store's answer, then the on-demand ladder. The
    /// ladder counts this miss, so a driver calls this once per step.
    pub fn admit(&mut self, key: &K, on_demand: bool, store: StoreAdmission) -> Admission {
        if self.failed.contains(key) {
            return Admission::Decline(Decline::Failed);
        }
        if store.floor_short {
            return Admission::Decline(Decline::Floor);
        }
        if !store.cap_admits {
            return Admission::Decline(Decline::Capped);
        }
        if !on_demand {
            // A planned capture: the warmup or a synchronous step chose
            // this key, and no ladder stands in its way.
            return Admission::Proceed;
        }
        debug_assert_eq!(
            self.on_demand,
            OnDemand::PowerOfTwo,
            "a Never surface captures only at warmup"
        );
        match self.backoff.get_mut(key) {
            None => Admission::Capture,
            Some(ladder) => {
                ladder.misses += 1;
                if ladder.misses.is_power_of_two() {
                    Admission::Capture
                } else {
                    Admission::Decline(Decline::Backoff)
                }
            }
        }
    }

    /// What `key`'s capture attempt did: the single writer of the failed
    /// keys, the refusal count and the backoff ladder.
    pub fn record(&mut self, key: &K, on_demand: bool, attempt: Attempt) {
        match attempt {
            Attempt::Captured => {
                self.backoff.remove(key);
            }
            Attempt::Failed => {
                self.failed.insert(key.clone());
            }
            Attempt::Refused => {
                if on_demand {
                    self.enter_ladder(key);
                } else {
                    // The floor binds at warmup: the key never captures
                    // again, and the refusal is not a device failure, so it
                    // counts in its own line.
                    self.failed.insert(key.clone());
                    self.refused.insert(key.clone());
                }
            }
            Attempt::Unstaged => {
                if on_demand {
                    self.enter_ladder(key);
                } else {
                    self.failed.insert(key.clone());
                }
            }
        }
    }

    /// The room a refusal wants can come back, so the key tries again at
    /// its next power-of-two miss.
    fn enter_ladder(&mut self, key: &K) {
        self.backoff
            .entry(key.clone())
            .or_insert(Ladder { misses: 1 });
    }

    /// The only trim and release entry point: it reads the in-flight graph
    /// keys from inside, so no driver can forget the keep set. `short`
    /// reports the free-memory floor (it may sync); `release` gets each
    /// victim and the last `short` answer. Returns the store's answer for
    /// the capture the evict made room for.
    pub fn evict<C: ?Sized, P>(
        &mut self,
        store: &mut CaptureStore<K, P>,
        cx: &mut C,
        demand: Eviction,
        short: impl FnMut(&mut C) -> bool,
        mut release: impl FnMut(&mut C, Unit<K, P>, bool),
    ) -> StoreAdmission {
        let keep = self.in_flight.graph_keys();
        match demand {
            Eviction::Trim {
                count_cap,
                floor_check,
            } => {
                let floor_short =
                    store.trim_keep(count_cap, floor_check, cx, &keep, short, release);
                StoreAdmission {
                    cap_admits: store.admits_capture(count_cap),
                    floor_short,
                    released: 0,
                }
            }
            Eviction::ReleaseAll => {
                let released = store.release_except(&keep, |unit| release(cx, unit, false));
                StoreAdmission {
                    cap_admits: true,
                    floor_short: false,
                    released,
                }
            }
        }
    }

    /// The in-flight steps whose units this policy protects.
    pub fn in_flight(&mut self) -> &mut InFlight<R> {
        &mut self.in_flight
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The old plain rules and the rules of a surface that evicts, one
    /// table: each row is a surface, a store answer, and the admission the
    /// old code gave.
    #[test]
    fn the_policy_reproduces_the_old_plain_rules() {
        // Old plain decode, dp=1: a warmup capture proceeds until its key
        // fails; the cap is the store's alone.
        let mut plain = CapturePolicy::<u64>::new(OnDemand::Never);
        assert_eq!(
            plain.admit(&1, false, StoreAdmission::cap(true)),
            Admission::Proceed
        );
        assert_eq!(
            plain.admit(&1, false, StoreAdmission::cap(false)),
            Admission::Decline(Decline::Capped)
        );
        plain.record(&1, false, Attempt::Failed);
        assert_eq!(
            plain.admit(&1, false, StoreAdmission::cap(true)),
            Admission::Decline(Decline::Failed)
        );
        assert_eq!(
            plain.admit(&2, false, StoreAdmission::cap(true)),
            Admission::Proceed,
            "a failed key fails itself, not the surface"
        );
        assert_eq!((plain.failed_count(), plain.refused_count()), (1, 0));

        // Old plain decode, dp>1: a refused on-demand capture retries at
        // each power-of-two miss — misses 1, 2, 4, 8 — and a capped store
        // declines without spending the ladder.
        let mut dp = CapturePolicy::<u64>::new(OnDemand::PowerOfTwo);
        assert_eq!(
            dp.admit(&7, true, StoreAdmission::cap(true)),
            Admission::Capture
        );
        dp.record(&7, true, Attempt::Refused);
        assert_eq!(
            dp.admit(&7, true, StoreAdmission::cap(true)),
            Admission::Capture,
            "miss 2 is a power of two: the old ladder retried there"
        );
        dp.record(&7, true, Attempt::Refused);
        assert_eq!(
            dp.admit(&7, true, StoreAdmission::cap(true)),
            Admission::Decline(Decline::Backoff)
        );
        assert_eq!(
            dp.admit(&7, true, StoreAdmission::cap(true)),
            Admission::Capture
        );
        // A capped store declines without spending the ladder.
        assert_eq!(
            dp.admit(&7, true, StoreAdmission::cap(false)),
            Admission::Decline(Decline::Capped)
        );
        // A capture clears the ladder.
        dp.record(&7, true, Attempt::Captured);
        assert_eq!(
            dp.admit(&7, true, StoreAdmission::cap(true)),
            Admission::Capture
        );
        // The ladder has no ceiling: over 1024 misses a key that is always
        // refused is tried at miss 1 and at the ten powers of two after it.
        let mut attempts = 0;
        for _ in 0..1024 {
            match dp.admit(&8, true, StoreAdmission::cap(true)) {
                Admission::Capture => {
                    attempts += 1;
                    dp.record(&8, true, Attempt::Refused);
                }
                Admission::Decline(Decline::Backoff) => {}
                other => panic!("the ladder answered {other:?}"),
            }
        }
        assert_eq!(attempts, 11);
        assert_eq!(dp.failed_count(), 0, "a backoff is not a failure");

        // A warmup refusal fails the key for the process and counts in the
        // refusal line; a short floor declines without failing the key.
        let mut evicting = CapturePolicy::<u64>::new(OnDemand::PowerOfTwo);
        assert_eq!(
            evicting.admit(&1, false, StoreAdmission::cap(true)),
            Admission::Proceed
        );
        assert_eq!(
            evicting.admit(
                &1,
                false,
                StoreAdmission {
                    cap_admits: true,
                    floor_short: true,
                    released: 0
                }
            ),
            Admission::Decline(Decline::Floor)
        );
        evicting.record(&1, false, Attempt::Refused);
        assert_eq!(
            evicting.admit(&1, false, StoreAdmission::cap(true)),
            Admission::Decline(Decline::Failed)
        );
        assert_eq!((evicting.failed_count(), evicting.refused_count()), (0, 1));
        assert!(evicting.hard_declined(&1));
    }

    /// A step that launched and never retired keeps its unit through every
    /// eviction, and its retained inputs drop only when it retires.
    #[test]
    fn a_launched_never_retired_entry_stays_protected() {
        let mut policy = CapturePolicy::<u64, u64>::new(OnDemand::Never);
        let mut store = CaptureStore::new();
        for graph in 1..=3_u64 {
            store.insert(graph, graph, ());
        }
        policy.in_flight().launched(10, 2, Some(20));
        let admission = policy.evict(
            &mut store,
            &mut (),
            Eviction::ReleaseAll,
            |()| false,
            |&mut (), unit, _| {
                assert_ne!(unit.graph, 2, "the in-flight unit is released");
            },
        );
        assert_eq!(admission.released, 2);
        assert_eq!(store.len(), 1);
        assert_eq!(store.iter().next().map(|unit| unit.graph), Some(2));
        // The retained inputs drop only at retire.
        assert_eq!(policy.in_flight().retired(10), Some(20));
        assert!(policy.in_flight().is_empty());
        // A trim keeps the unit too, and the cap answers around it.
        policy.in_flight().launched(11, 2, None);
        let admission = policy.evict(
            &mut store,
            &mut (),
            Eviction::Trim {
                count_cap: 0,
                floor_check: FloorCheck::OnceCapAdmits,
            },
            |()| false,
            |&mut (), _, _| panic!("the in-flight unit is trimmed"),
        );
        assert!(!admission.cap_admits);
        assert_eq!(store.len(), 1);
        policy.in_flight().retired(11);
        let admission = policy.evict(
            &mut store,
            &mut (),
            Eviction::Trim {
                count_cap: 0,
                floor_check: FloorCheck::OnceCapAdmits,
            },
            |()| false,
            |&mut (), _, _| {},
        );
        assert_eq!(admission.released, 0);
        assert!(store.is_empty());
    }
}
