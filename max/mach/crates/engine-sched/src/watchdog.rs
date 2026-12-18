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
//! Stall bounds on request sets the scheduler re-derives each tick.

use std::time::{Duration, Instant};

use engine_core::RequestId;
use hashbrown::{HashMap, hash_map::Entry};
use smallvec::SmallVec;

/// Expires requests that stop progressing, tracked against a live set supplied
/// each tick so a request that leaves the set is forgotten.
///
/// Progress is a high-water mark, so a marker that dips (speculative rollback)
/// needs net new progress to restart the clock. A caller with nothing to count
/// passes a constant and gets a plain deadline.
pub(crate) struct Watchdog {
    /// `None` disables the bound: nothing is tracked, so nothing can expire.
    timeout: Option<Duration>,
    tracked: HashMap<RequestId, Tracked>,
    /// Stamped on every request [`Self::observe`] sees, so pruning is a linear
    /// sweep instead of a membership test per entry.
    epoch: u64,
    /// Keeps [`Self::next_deadline`] O(1) for drivers that poll it every tick.
    earliest: Option<Instant>,
}

struct Tracked {
    since: Instant,
    high_water: usize,
    seen: u64,
}

impl Watchdog {
    /// Bound requests to `secs` without progress. `0` disables.
    pub(crate) fn from_secs(secs: u64) -> Self {
        Self {
            timeout: (secs > 0).then(|| Duration::from_secs(secs)),
            tracked: HashMap::new(),
            epoch: 0,
            earliest: None,
        }
    }

    /// Return the requests in `live` that have overrun the bound, dropping them
    /// and everything absent from `live`. `now` is the caller's decision
    /// clock, so the bound the scheduler enforces and the deadline it parks
    /// on share one timeline.
    pub(crate) fn observe(
        &mut self,
        live: impl IntoIterator<Item = (RequestId, usize)>,
        now: Instant,
    ) -> SmallVec<[RequestId; 4]> {
        let Some(timeout) = self.timeout else {
            return SmallVec::new();
        };
        self.epoch += 1;
        for (id, progress) in live {
            match self.tracked.entry(id) {
                Entry::Occupied(mut e) => {
                    let t = e.get_mut();
                    if progress > t.high_water {
                        t.since = now;
                        t.high_water = progress;
                    }
                    t.seen = self.epoch;
                }
                Entry::Vacant(e) => {
                    e.insert(Tracked {
                        since: now,
                        high_water: progress,
                        seen: self.epoch,
                    });
                }
            }
        }
        let mut expired = SmallVec::new();
        let mut earliest: Option<Instant> = None;
        self.tracked.retain(|id, t| {
            if t.seen != self.epoch {
                return false;
            }
            if now.duration_since(t.since) >= timeout {
                expired.push(*id);
                return false;
            }
            earliest = Some(earliest.map_or(t.since, |e: Instant| e.min(t.since)));
            true
        });
        self.earliest = earliest;
        expired
    }

    /// Time until the earliest tracked request overruns, at `now`. Only
    /// [`Self::observe`] enforces a bound, so a caller that idles past this
    /// lets it slip.
    pub(crate) fn next_deadline(&self, now: Instant) -> Option<Duration> {
        let timeout = self.timeout?;
        Some(timeout.saturating_sub(now.saturating_duration_since(self.earliest?)))
    }

    /// Lets a caller skip enumerating the live set for a bound that is off.
    pub(crate) fn is_enabled(&self) -> bool {
        self.timeout.is_some()
    }

    /// Forget everything tracked, without enumerating the live set.
    pub(crate) fn clear(&mut self) {
        self.tracked.clear();
        self.earliest = None;
    }

    /// Age `id` towards its deadline so a test need not wait one out. `false`
    /// when `id` is untracked.
    #[cfg(test)]
    pub(crate) fn backdate(&mut self, id: RequestId, by: Duration) -> bool {
        let Some(t) = self.tracked.get_mut(&id) else {
            return false;
        };
        t.since -= by;
        // Only ever moves earlier, so no rescan.
        self.earliest = Some(self.earliest.map_or(t.since, |e| e.min(t.since)));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: RequestId = RequestId(1);
    const OTHER: RequestId = RequestId(2);

    #[test]
    fn a_request_that_never_progresses_expires_once() {
        let mut w = Watchdog::from_secs(60);
        assert!(
            w.observe([(ID, 0)], Instant::now()).is_empty(),
            "first sighting starts it"
        );
        w.backdate(ID, Duration::from_secs(61));

        assert_eq!(&w.observe([(ID, 0)], Instant::now())[..], &[ID]);
        assert!(
            w.observe([(ID, 0)], Instant::now()).is_empty(),
            "a caller that keeps offering it must not fail it twice",
        );
    }

    #[test]
    fn progress_restarts_the_clock() {
        let mut w = Watchdog::from_secs(60);
        for i in 1..5 {
            w.observe([(ID, i)], Instant::now());
            w.backdate(ID, Duration::from_secs(61));
        }
        assert!(
            w.observe([(ID, 5)], Instant::now()).is_empty(),
            "every pass advanced the marker, so no gap reached the bound",
        );
    }

    #[test]
    fn leaving_the_live_set_forgets_the_request() {
        let mut w = Watchdog::from_secs(60);
        w.observe([(ID, 0), (OTHER, 0)], Instant::now());
        w.observe([(OTHER, 0)], Instant::now());
        assert!(
            !w.backdate(ID, Duration::from_secs(61)),
            "a request absent from the live set must not stay tracked",
        );
    }

    #[test]
    fn a_disabled_bound_tracks_nothing() {
        let mut w = Watchdog::from_secs(0);
        assert!(w.observe([(ID, 0)], Instant::now()).is_empty());
        assert!(!w.backdate(ID, Duration::from_secs(10_000)));
        assert_eq!(w.next_deadline(Instant::now()), None);
        assert!(w.observe([(ID, 0)], Instant::now()).is_empty());
    }

    #[test]
    fn the_deadline_is_the_earliest_tracked_request() {
        let mut w = Watchdog::from_secs(60);
        assert_eq!(w.next_deadline(Instant::now()), None, "nothing tracked");
        w.observe([(ID, 0), (OTHER, 0)], Instant::now());
        w.backdate(OTHER, Duration::from_secs(50));
        let d = w.next_deadline(Instant::now()).expect("tracked");
        assert!(
            d <= Duration::from_secs(10) && d > Duration::from_secs(9),
            "expected ~10s left on the earliest, got {d:?}",
        );

        w.backdate(OTHER, Duration::from_secs(11));
        assert_eq!(
            &w.observe([(ID, 0), (OTHER, 0)], Instant::now())[..],
            &[OTHER]
        );
        let d = w
            .next_deadline(Instant::now())
            .expect("the survivor still has one");
        assert!(
            d > Duration::from_secs(50),
            "the deadline must follow the survivor, got {d:?}",
        );
    }
}
