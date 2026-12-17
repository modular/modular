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
//! An import-role decoder's seat count, published by the scheduler thread so
//! the reservation RPC can read it, and refuse `no_seat` from it, without
//! queueing to that thread.
//!
//! Why such a refusal is the scheduler's own. The scheduler is the only
//! writer; it publishes the count its `no_seat` rule reads
//! ([`DecodeOccupancy::full`]) after every step that moves it, and before the
//! loop can park. A read therefore sees the scheduler's count as of its last
//! publication. The frees the scheduler would apply before deciding an ask
//! made now are of three kinds:
//!
//! - A release or retirement queued ahead of the ask: counted in
//!   `queued_frees` until the drain that applied it is published. While one is
//!   queued, the ask goes to the scheduler.
//! - A counted grant past its deadline, which the drain sweeps before it reads
//!   its controls. The earliest deadline is published with the count; once it
//!   has passed, the ask goes to the scheduler.
//! - A seat freed after the read, or in the loop phase still running when the
//!   count was read: a row finishing in the step on the device, an import
//!   falling back, a grant expiring meanwhile. No published count can know
//!   these.
//!
//! So "a stale count only refuses what the scheduler would refuse one step
//! later" does not hold for the third kind: that ask, queued, would be granted
//! at the scheduler's next drain. What holds is narrower: the refusal is the
//! scheduler's own decision on its state at its last publication, at most one
//! loop phase old, with every free that precedes the ask in the scheduler's
//! order already applied. KV room is never judged here: with a seat free, the
//! ask always goes to the scheduler.

use std::{
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
    time::Instant,
};

use engine_core::disagg::DecodeOccupancy;

/// Low bits of the packed state that hold `busy`. The bits above hold the
/// earliest counted grant deadline in milliseconds, about 34 years of uptime.
const BUSY_BITS: u32 = 24;
const BUSY_MASK: u64 = (1 << BUSY_BITS) - 1;
/// No counted grant: a deadline no clock reaches.
const NO_DEADLINE: u64 = u64::MAX >> BUSY_BITS;

/// The count the scheduler refuses a grant `no_seat` on, as of its last
/// publication, and what it would apply before it decides the next ask.
#[derive(Debug)]
pub(crate) struct DecodeSeats {
    seats: usize,
    /// Deadlines are stored as milliseconds since this.
    epoch: Instant,
    /// `busy` and the earliest deadline among the grants it counts, packed so
    /// one load reads a pair the scheduler published together.
    state: AtomicU64,
    /// Releases and retirements queued for the scheduler whose frees it has
    /// not yet published.
    queued_frees: AtomicUsize,
}

impl DecodeSeats {
    /// Seats for an engine of `seats` decode rows, none of them busy.
    /// `epoch` is the clock deadlines are counted from, which the caller reads
    /// through its [`Clock`](crate::clock::Clock) so a virtual clock and the
    /// `now` a refusal is judged against share one timeline.
    pub(crate) fn new(seats: usize, epoch: Instant) -> Self {
        Self {
            seats,
            epoch,
            state: AtomicU64::new(NO_DEADLINE << BUSY_BITS),
            queued_frees: AtomicUsize::new(0),
        }
    }

    /// Scheduler thread: publishes `busy` and the earliest deadline among the
    /// grants it counts.
    pub(crate) fn publish(&self, busy: usize, earliest_grant: Option<Instant>) {
        let busy = u64::try_from(busy).unwrap_or(u64::MAX).min(BUSY_MASK);
        let deadline =
            earliest_grant.map_or(NO_DEADLINE, |at| self.millis(at).min(NO_DEADLINE - 1));
        self.state
            .store((deadline << BUSY_BITS) | busy, Ordering::Release);
    }

    /// The count as last published.
    pub(crate) fn occupancy(&self) -> DecodeOccupancy {
        self.unpack(self.state.load(Ordering::Acquire)).0
    }

    /// The published count, when it is full and no free the scheduler would
    /// apply before deciding an ask made `now` is missing from it.
    pub(crate) fn settled_full(&self, now: Instant) -> Option<DecodeOccupancy> {
        // Read first: the scheduler publishes a drain before it un-counts the
        // frees the drain applied, so a zero here means the state below has
        // them.
        if self.queued_frees.load(Ordering::Acquire) > 0 {
            return None;
        }
        let (occupancy, deadline) = self.unpack(self.state.load(Ordering::Acquire));
        // Both sides truncate to the millisecond, so a grant whose deadline
        // passed never reads as live.
        (occupancy.full() && self.millis(now) < deadline).then_some(occupancy)
    }

    /// Any thread, before the release or retirement reaches the scheduler.
    pub(crate) fn free_queued(&self) {
        self.queued_frees.fetch_add(1, Ordering::Release);
    }

    /// Scheduler thread, after publishing the drain that applied `n` queued
    /// frees.
    pub(crate) fn frees_published(&self, n: usize) {
        if n > 0 {
            self.queued_frees.fetch_sub(n, Ordering::Release);
        }
    }

    fn unpack(&self, state: u64) -> (DecodeOccupancy, u64) {
        let occupancy = DecodeOccupancy {
            busy: usize::try_from(state & BUSY_MASK).unwrap_or(usize::MAX),
            seats: self.seats,
        };
        (occupancy, state >> BUSY_BITS)
    }

    fn millis(&self, at: Instant) -> u64 {
        u64::try_from(at.saturating_duration_since(self.epoch).as_millis()).unwrap_or(u64::MAX)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn nothing_is_busy_before_the_first_publication() {
        let seats = DecodeSeats::new(2, Instant::now());
        assert_eq!(seats.occupancy(), DecodeOccupancy { busy: 0, seats: 2 });
        assert_eq!(seats.settled_full(Instant::now()), None);
    }

    #[test]
    fn a_full_count_stands_only_until_a_counted_grant_expires() {
        let seats = DecodeSeats::new(2, Instant::now());
        let now = Instant::now();
        seats.publish(1, None);
        assert_eq!(seats.settled_full(now), None, "a seat is free");
        seats.publish(2, None);
        assert_eq!(
            seats.settled_full(now),
            Some(DecodeOccupancy { busy: 2, seats: 2 })
        );
        let deadline = now + Duration::from_secs(5);
        seats.publish(2, Some(deadline));
        assert!(seats.settled_full(now).is_some());
        assert_eq!(
            seats.settled_full(deadline),
            None,
            "the scheduler sweeps an expired grant before it decides"
        );
        assert_eq!(seats.occupancy().busy, 2, "the count itself is unchanged");
    }

    #[test]
    fn a_queued_free_holds_the_count_until_its_drain_is_published() {
        let seats = DecodeSeats::new(1, Instant::now());
        seats.publish(1, None);
        seats.free_queued();
        assert_eq!(seats.settled_full(Instant::now()), None);
        seats.publish(1, None);
        seats.frees_published(1);
        assert!(seats.settled_full(Instant::now()).is_some());
    }

    #[test]
    fn a_count_past_the_packed_width_saturates_full() {
        let seats = DecodeSeats::new(4, Instant::now());
        seats.publish(usize::MAX, None);
        assert!(seats.occupancy().full());
    }
}
