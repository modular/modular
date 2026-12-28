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
//! The state a read's parts share between the engine loop and the worker that
//! posts them.
//!
//! ```text
//! Queued --worker--> Posting --post ok--> InFlight --status--> Done | Failed
//! Queued --loop cancel--> Cancelled          (terminal, nothing was posted)
//! Posting --worker, past post_by--> Expired  (terminal, nothing was posted)
//! Posting --post error--> Failed
//! ```
//!
//! Every move out of `Queued` is a compare-and-swap, so a cancel and a worker
//! picking the part up cannot both win: a part is either never posted or its
//! worker owns it until NIXL reports it terminal.
//!
//! A read's parts share one [`Bell`], rung on every terminal move, so a caller
//! can block until the read ends instead of polling it.

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU8, Ordering},
    },
    time::Instant,
};

use crate::transport::TransferState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum PartPhase {
    Queued = 0,
    Posting = 1,
    InFlight = 2,
    Done = 3,
    Failed = 4,
    Cancelled = 5,
    Expired = 6,
}

impl PartPhase {
    fn from_u8(value: u8) -> Self {
        match value {
            0 => Self::Queued,
            1 => Self::Posting,
            2 => Self::InFlight,
            3 => Self::Done,
            4 => Self::Failed,
            6 => Self::Expired,
            _ => Self::Cancelled,
        }
    }
}

/// Wakes whoever waits on a read when one of its parts ends.
#[derive(Default)]
pub(crate) struct Bell {
    /// Terminal moves so far. Bumped under the lock after the phase is
    /// stored, so a waiter that checked the phases under it cannot miss one.
    rung: Mutex<u64>,
    wake: Condvar,
}

impl Bell {
    fn ring(&self) {
        *self.rung.lock().expect("part bell poisoned") += 1;
        self.wake.notify_all();
    }

    /// The read's state once it leaves [`TransferState::Pending`], or at
    /// `until`, whichever comes first.
    pub(crate) fn wait(&self, slots: &[Arc<PartSlot>], until: Instant) -> TransferState {
        let mut rung = self.rung.lock().expect("part bell poisoned");
        loop {
            let state = aggregate(slots);
            let now = Instant::now();
            if state != TransferState::Pending || now >= until {
                return state;
            }
            let seen = *rung;
            rung = self
                .wake
                .wait_timeout_while(rung, until - now, |r| *r == seen)
                .expect("part bell poisoned")
                .0;
        }
    }
}

/// One part's phase, shared by the loop and the worker.
pub(crate) struct PartSlot {
    phase: AtomicU8,
    why: Mutex<Option<String>>,
    bell: Arc<Bell>,
}

impl PartSlot {
    pub(crate) fn new() -> Arc<Self> {
        Self::rung_by(Arc::default())
    }

    /// A part whose terminal moves ring `bell`, shared with the read's other
    /// parts.
    pub(crate) fn rung_by(bell: Arc<Bell>) -> Arc<Self> {
        Arc::new(Self {
            phase: AtomicU8::new(PartPhase::Queued as u8),
            why: Mutex::new(None),
            bell,
        })
    }

    pub(crate) fn bell(&self) -> &Arc<Bell> {
        &self.bell
    }

    pub(crate) fn phase(&self) -> PartPhase {
        PartPhase::from_u8(self.phase.load(Ordering::SeqCst))
    }

    fn swap(&self, from: PartPhase, to: PartPhase) -> bool {
        self.phase
            .compare_exchange(from as u8, to as u8, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }

    /// The worker takes the part up. `false` when a cancel got there first,
    /// in which case the part must not be posted.
    pub(crate) fn begin_post(&self) -> bool {
        self.swap(PartPhase::Queued, PartPhase::Posting)
    }

    /// The loop abandons the part. `false` when a worker already took it, in
    /// which case it stays pending until it ends.
    pub(crate) fn cancel(&self) -> bool {
        let cancelled = self.swap(PartPhase::Queued, PartPhase::Cancelled);
        if cancelled {
            self.bell.ring();
        }
        cancelled
    }

    /// The worker took the part but its deadline passed before any DMA.
    pub(crate) fn expire(&self) {
        self.swap(PartPhase::Posting, PartPhase::Expired);
        self.bell.ring();
    }

    /// `Posting` to `InFlight`: the request is with NIXL.
    pub(crate) fn posted(&self) {
        self.swap(PartPhase::Posting, PartPhase::InFlight);
    }

    /// A terminal `Done`.
    pub(crate) fn done(&self) {
        self.phase.store(PartPhase::Done as u8, Ordering::SeqCst);
        self.bell.ring();
    }

    /// A terminal `Failed`. The reason is stored first so a reader that sees
    /// the phase also sees why.
    pub(crate) fn fail(&self, why: impl Into<String>) {
        self.why
            .lock()
            .expect("part reason poisoned")
            .get_or_insert_with(|| why.into());
        self.phase.store(PartPhase::Failed as u8, Ordering::SeqCst);
        self.bell.ring();
    }

    fn reason(&self) -> Option<String> {
        self.why.lock().expect("part reason poisoned").clone()
    }
}

/// A read's state from its parts: pending while any part may still move
/// bytes, then done, or failed once every part ended and one did not finish.
pub(crate) fn aggregate(slots: &[Arc<PartSlot>]) -> TransferState {
    let mut failure: Option<String> = None;
    for slot in slots {
        match slot.phase() {
            PartPhase::Queued | PartPhase::Posting | PartPhase::InFlight => {
                return TransferState::Pending;
            }
            PartPhase::Done => {}
            PartPhase::Failed => {
                failure.get_or_insert_with(|| {
                    slot.reason()
                        .unwrap_or_else(|| "a device's read failed".to_owned())
                });
            }
            PartPhase::Expired => {
                failure.get_or_insert_with(|| {
                    "the lease deadline passed before the read was posted".to_owned()
                });
            }
            PartPhase::Cancelled => {
                failure.get_or_insert_with(|| "the read was cancelled before it posted".to_owned());
            }
        }
    }
    failure.map_or(TransferState::Done, TransferState::Failed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cancel_and_a_worker_cannot_both_win() {
        let slot = PartSlot::new();
        assert!(slot.cancel());
        assert!(!slot.begin_post());
        assert_eq!(slot.phase(), PartPhase::Cancelled);

        let slot = PartSlot::new();
        assert!(slot.begin_post());
        assert!(!slot.cancel());
        assert_eq!(slot.phase(), PartPhase::Posting);
    }

    #[test]
    fn a_worker_expiry_after_a_lost_cancel_preserves_the_kv_failure() {
        let slot = PartSlot::new();
        assert!(slot.begin_post());
        assert!(!slot.cancel());
        slot.expire();
        assert_eq!(slot.phase(), PartPhase::Expired);
        assert_eq!(
            aggregate(&[slot]),
            TransferState::Failed(
                "the lease deadline passed before the read was posted".to_owned()
            )
        );
    }

    #[test]
    fn a_read_is_pending_until_every_part_ended() {
        let (a, b) = (PartSlot::new(), PartSlot::new());
        let slots = [a.clone(), b.clone()];
        assert_eq!(aggregate(&slots), TransferState::Pending);
        assert!(a.begin_post());
        a.posted();
        a.fail("boom");
        // One part failed, the other is still queued: not quiescent.
        assert_eq!(aggregate(&slots), TransferState::Pending);
        assert!(b.cancel());
        assert_eq!(aggregate(&slots), TransferState::Failed("boom".into()));
    }

    #[test]
    fn a_wait_wakes_when_the_last_part_ends() {
        let bell = Arc::new(Bell::default());
        let slots = [
            PartSlot::rung_by(Arc::clone(&bell)),
            PartSlot::rung_by(Arc::clone(&bell)),
        ];
        let far = Instant::now() + std::time::Duration::from_secs(30);
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| bell.wait(&slots, far));
            assert!(slots[0].begin_post());
            slots[0].posted();
            slots[0].done();
            assert!(slots[1].cancel());
            let state = waiter.join().unwrap();
            assert!(matches!(state, TransferState::Failed(_)));
        });
        let pending = [PartSlot::new()];
        assert_eq!(
            pending[0].bell().wait(&pending, Instant::now()),
            TransferState::Pending
        );
    }

    #[test]
    fn done_parts_make_a_done_read() {
        let slot = PartSlot::new();
        assert!(slot.begin_post());
        slot.posted();
        assert_eq!(
            aggregate(std::slice::from_ref(&slot)),
            TransferState::Pending
        );
        slot.done();
        assert_eq!(aggregate(&[slot]), TransferState::Done);
    }
}
