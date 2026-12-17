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
//! The gate through which a launched step receives its grammar masks.
//!
//! Under overlap a grammar row's next masks depend on tokens its in-flight
//! step has not committed yet. The overlap chains launch a step without them:
//! the scheduler publishes the masks once the predecessor commits, or right
//! after the launch when nothing is in flight. A plain chain then samples, and
//! a spec graph's gate worker copies them into its bitmask. The masks are the
//! ones a canonical construct would compute; only the time they are computed
//! moves.

use std::{
    sync::{
        Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

/// Per-row, per-position grammar masks in a batch's row order, shaped like
/// [`ReadyBatch::spec_bitmasks`](crate::ReadyBatch::spec_bitmasks).
pub type SpecBitmaskRows = Vec<Vec<Option<Vec<u32>>>>;

/// How long the gate worker waits for the scheduler before it lets the step
/// run with no grammar mask. The step's grammar rows are then discarded at
/// commit, so expiry costs those rows a step, never a token. It bounds a GPU
/// stall a missed publication would otherwise make unbounded.
pub const GRAMMAR_MASK_GATE_TIMEOUT: Duration = Duration::from_millis(100);

/// How many gate workers gave up on their masks at
/// [`GRAMMAR_MASK_GATE_TIMEOUT`] over the process's life. Every launch that
/// carries a gate returns before anything waits behind that gate, so the
/// masks are published well inside the timeout: an expiry is a bug.
static TIMEOUTS: AtomicU64 = AtomicU64::new(0);

/// [`TIMEOUTS`] so far.
#[must_use]
pub fn mask_gate_timeouts() -> u64 {
    TIMEOUTS.load(Ordering::Relaxed)
}

/// How many launches found the step in flight's gate still closed, neither
/// published nor abandoned, and abandoned it
/// ([`GrammarMaskGate::abandon_closed_at_launch`]). The loop publishes or
/// abandons a step's masks before it launches the next, so this is a bug.
static CLOSED_AT_LAUNCH: AtomicU64 = AtomicU64::new(0);

/// [`CLOSED_AT_LAUNCH`] so far.
#[must_use]
pub fn mask_gate_closed_at_launch() -> u64 {
    CLOSED_AT_LAUNCH.load(Ordering::Relaxed)
}

/// One launched step's masks, handed from the scheduler to the gate worker.
/// Exactly one side decides the outcome: the scheduler publishes, or the
/// worker (on timeout) or an error path abandons, whichever comes first.
#[derive(Debug, Default)]
pub struct GrammarMaskGate {
    state: Mutex<State>,
    ready: Condvar,
}

#[derive(Debug, Default)]
enum State {
    #[default]
    Pending,
    Published(SpecBitmaskRows),
    /// The worker took the masks after waiting this long.
    Taken(Duration),
    Abandoned,
    /// The worker gave up after waiting this long.
    TimedOut(Duration),
}

impl GrammarMaskGate {
    /// Hands the step its masks. `false` when the step already runs without
    /// them, so its grammar rows' tokens must be discarded.
    pub fn publish(&self, masks: SpecBitmaskRows) -> bool {
        let mut state = self.state.lock().expect("mask gate lock poisoned");
        if !matches!(*state, State::Pending) {
            return false;
        }
        *state = State::Published(masks);
        self.ready.notify_all();
        true
    }

    /// Lets the step run with no grammar mask. A no-op once published.
    pub fn abandon(&self) {
        let mut state = self.state.lock().expect("mask gate lock poisoned");
        if matches!(*state, State::Pending) {
            *state = State::Abandoned;
            self.ready.notify_all();
        }
    }

    /// Abandons the masks if neither side has decided them yet, counting it
    /// in [`mask_gate_closed_at_launch`]; `true` when it did. A launch behind
    /// this step calls it: the next launch can wait for the device (a kernel
    /// module load mid-submission waits for it to drain), and the device
    /// waits at this gate until the masks come, which only the loop after
    /// that launch would publish.
    pub fn abandon_closed_at_launch(&self) -> bool {
        let mut state = self.state.lock().expect("mask gate lock poisoned");
        if !matches!(*state, State::Pending) {
            return false;
        }
        *state = State::Abandoned;
        self.ready.notify_all();
        CLOSED_AT_LAUNCH.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// The gate worker's side: the masks, or `None` once abandoned or after
    /// `timeout`, which abandons them.
    pub fn take(&self, timeout: Duration) -> Option<SpecBitmaskRows> {
        let started = Instant::now();
        let state = self.state.lock().expect("mask gate lock poisoned");
        let (mut state, _) = self
            .ready
            .wait_timeout_while(state, timeout, |s| matches!(s, State::Pending))
            .expect("mask gate lock poisoned");
        match std::mem::replace(&mut *state, State::Abandoned) {
            State::Published(masks) => {
                *state = State::Taken(started.elapsed());
                Some(masks)
            }
            State::Pending => {
                TIMEOUTS.fetch_add(1, Ordering::Relaxed);
                *state = State::TimedOut(started.elapsed());
                None
            }
            _ => None,
        }
    }

    /// Whether the step ran, or will run, without its masks.
    #[must_use]
    pub fn abandoned(&self) -> bool {
        matches!(
            *self.state.lock().expect("mask gate lock poisoned"),
            State::Abandoned | State::TimedOut(_)
        )
    }

    /// How long the gate worker waited before it gave up, when it timed out
    /// rather than took the masks or saw them abandoned.
    #[must_use]
    pub fn timed_out(&self) -> Option<Duration> {
        match *self.state.lock().expect("mask gate lock poisoned") {
            State::TimedOut(waited) => Some(waited),
            _ => None,
        }
    }

    /// How long the gate worker waited for the masks, once it took them: the
    /// time the step's gate stayed closed after its predecessor finished.
    #[must_use]
    pub fn worker_wait(&self) -> Option<Duration> {
        match *self.state.lock().expect("mask gate lock poisoned") {
            State::Taken(waited) => Some(waited),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, thread};

    use super::*;

    #[test]
    fn a_published_mask_reaches_the_worker() {
        let gate = Arc::new(GrammarMaskGate::default());
        let worker = {
            let gate = Arc::clone(&gate);
            thread::spawn(move || gate.take(Duration::from_secs(10)))
        };
        assert!(gate.publish(vec![vec![Some(vec![1])]]));
        assert_eq!(worker.join().unwrap(), Some(vec![vec![Some(vec![1])]]));
        assert!(!gate.abandoned());
        assert!(gate.worker_wait().is_some());
    }

    #[test]
    fn a_timed_out_worker_refuses_a_later_publication() {
        let gate = GrammarMaskGate::default();
        let before = mask_gate_timeouts();
        assert_eq!(gate.take(Duration::from_millis(1)), None);
        assert!(gate.abandoned());
        assert!(gate.timed_out().is_some());
        assert!(mask_gate_timeouts() > before, "the expiry is counted");
        assert!(!gate.publish(vec![vec![None]]));
    }

    #[test]
    fn abandoning_releases_a_waiting_worker_and_a_publication_after_it_fails() {
        let gate = Arc::new(GrammarMaskGate::default());
        let worker = {
            let gate = Arc::clone(&gate);
            thread::spawn(move || gate.take(Duration::from_secs(10)))
        };
        gate.abandon();
        assert_eq!(worker.join().unwrap(), None);
        assert!(!gate.publish(vec![]));
    }

    #[test]
    fn a_launch_opens_only_a_closed_gate_and_counts_it() {
        let closed = GrammarMaskGate::default();
        let before = mask_gate_closed_at_launch();
        assert!(closed.abandon_closed_at_launch());
        assert!(closed.abandoned());
        assert!(mask_gate_closed_at_launch() > before);
        assert_eq!(closed.take(Duration::from_secs(10)), None, "no wait");
        assert!(closed.timed_out().is_none());

        let published = GrammarMaskGate::default();
        assert!(published.publish(vec![vec![None]]));
        assert!(!published.abandon_closed_at_launch());
        assert_eq!(published.take(Duration::ZERO), Some(vec![vec![None]]));
        assert!(!published.abandon_closed_at_launch(), "taken");
    }

    #[test]
    fn abandoning_after_publication_changes_nothing() {
        let gate = GrammarMaskGate::default();
        assert!(gate.publish(vec![vec![None]]));
        gate.abandon();
        assert!(!gate.abandoned());
        assert_eq!(gate.take(Duration::ZERO), Some(vec![vec![None]]));
    }
}
