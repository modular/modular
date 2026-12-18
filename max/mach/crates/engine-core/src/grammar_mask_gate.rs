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
//! after the launch when nothing is in flight. A synchronous step takes the
//! same route with nothing in flight: the scheduler publishes before it runs.
//! A sampled step then samples with them, and a spec graph's gate worker
//! copies them into its bitmask.

use std::{
    sync::{
        Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

/// Per-row, per-position grammar masks in a batch's row order. A row
/// normally holds `k+1` positions; a shorter row ends at an accepting
/// completion, marked by an empty fail-closed mask. Each position is
/// `Some(allowed_mask)`, the grammar's allowed tokens as packed `u32` words
/// (LSB-first, set bit = allowed, the layout of `SequenceInfo::token_mask`),
/// or `None` where every token is allowed.
pub type SpecBitmaskRows = Vec<Vec<Option<Vec<u32>>>>;

/// How long a gate worker waits for the scheduler. It bounds the GPU stall
/// of a late publication; the masks can still come late without a bug when
/// the host work before publication (retire, commit, mask walks) is slow.
pub const GRAMMAR_MASK_GATE_TIMEOUT: Duration = Duration::from_millis(100);

/// How many gate workers gave up on their masks at
/// [`GRAMMAR_MASK_GATE_TIMEOUT`] over the process's life.
static TIMEOUTS: AtomicU64 = AtomicU64::new(0);

/// [`TIMEOUTS`] so far.
#[must_use]
pub fn mask_gate_timeouts() -> u64 {
    TIMEOUTS.load(Ordering::Relaxed)
}

/// One launched step's masks, handed from the scheduler to the gate worker,
/// and kept for the step's commit. Exactly one side decides the outcome: the
/// scheduler publishes, or the worker (on timeout) or an error path abandons,
/// whichever comes first.
#[derive(Debug, Default)]
pub struct GrammarMaskGate {
    state: Mutex<State>,
    ready: Condvar,
}

#[derive(Debug, Default)]
enum State {
    #[default]
    Pending,
    Published {
        /// `None` once the commit took them.
        masks: Option<SpecBitmaskRows>,
        /// How long the worker waited before it took them.
        waited: Option<Duration>,
    },
    Abandoned,
}

impl GrammarMaskGate {
    /// Hands the step its masks. `false` when the step already runs without
    /// them, so its grammar rows' tokens must be discarded.
    pub fn publish(&self, masks: SpecBitmaskRows) -> bool {
        let mut state = self.state.lock().expect("mask gate lock poisoned");
        if !matches!(*state, State::Pending) {
            return false;
        }
        *state = State::Published {
            masks: Some(masks),
            waited: None,
        };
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

    /// Whether the masks are decided, published or abandoned.
    #[must_use]
    pub fn decided(&self) -> bool {
        !matches!(
            *self.state.lock().expect("mask gate lock poisoned"),
            State::Pending
        )
    }

    /// A copy of the masks, or `None` once abandoned or after `timeout`,
    /// which abandons them.
    pub fn take(&self, timeout: Duration) -> Option<SpecBitmaskRows> {
        self.with_published(timeout, Clone::clone)
    }

    /// The gate worker's side: lends the masks to `use_masks` under the
    /// gate's lock, so the worker writes them without a copy. `None` once
    /// abandoned or after `timeout`, which abandons them.
    pub fn with_published<R>(
        &self,
        timeout: Duration,
        use_masks: impl FnOnce(&SpecBitmaskRows) -> R,
    ) -> Option<R> {
        let started = Instant::now();
        let state = self.state.lock().expect("mask gate lock poisoned");
        let (mut state, _) = self
            .ready
            .wait_timeout_while(state, timeout, |s| matches!(s, State::Pending))
            .expect("mask gate lock poisoned");
        match &mut *state {
            State::Published { masks, waited } => {
                waited.get_or_insert_with(|| started.elapsed());
                masks.as_ref().map(use_masks)
            }
            State::Pending => {
                *state = State::Abandoned;
                if !timeout.is_zero() {
                    TIMEOUTS.fetch_add(1, Ordering::Relaxed);
                }
                None
            }
            State::Abandoned => None,
        }
    }

    /// The commit's side: the published masks, moved out of the gate.
    #[must_use]
    pub fn take_published(&self) -> Option<SpecBitmaskRows> {
        match &mut *self.state.lock().expect("mask gate lock poisoned") {
            State::Published { masks, .. } => masks.take(),
            _ => None,
        }
    }

    /// Whether the step ran, or will run, without its masks.
    #[must_use]
    pub fn abandoned(&self) -> bool {
        matches!(
            *self.state.lock().expect("mask gate lock poisoned"),
            State::Abandoned
        )
    }

    /// How long the gate worker waited for the masks, once it took them: the
    /// time the step's gate stayed closed after its predecessor finished.
    #[must_use]
    pub fn worker_wait(&self) -> Option<Duration> {
        match *self.state.lock().expect("mask gate lock poisoned") {
            State::Published { waited, .. } => waited,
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
        assert!(mask_gate_timeouts() > before, "the expiry is counted");
        assert!(gate.abandoned());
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
    fn the_commit_takes_the_masks_the_worker_copied() {
        let gate = GrammarMaskGate::default();
        assert!(!gate.decided());
        assert!(gate.publish(vec![vec![Some(vec![3])]]));
        assert!(gate.decided());
        assert_eq!(gate.take(Duration::ZERO), Some(vec![vec![Some(vec![3])]]));
        assert_eq!(gate.take_published(), Some(vec![vec![Some(vec![3])]]));
        assert_eq!(gate.take_published(), None, "the commit moved them out");
        assert!(gate.worker_wait().is_some());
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
