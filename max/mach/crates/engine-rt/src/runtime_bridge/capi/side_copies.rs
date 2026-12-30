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
//! The KV cache's cross-replica peer copies and sparse host mirror copies on
//! one private queue per accelerator, off every queue MAX enqueues on.

use std::{ffi::c_void, sync::Arc};

use engine_core::{ArenaCopy, DeviceFence, FenceState, HostCopy, PeerCopyEngine, TensorHandle};
use tracing::error;

use super::{fence_state, invalid};
use crate::driver::{self, Buffer, DriverDevices, DriverError, Event, Stream};

/// The driver operations a side copy makes, so the capture and fence
/// decisions run without a device in tests.
trait Queues: Send + Sync + 'static {
    type Fence: Send;

    /// Whether `device`'s shared queue is recording into a device graph.
    fn capturing(&self, device: usize) -> Result<bool, DriverError>;

    fn wait_for_device(&self, queue: usize, device: usize) -> Result<(), DriverError>;

    /// # Safety
    /// No destination range may overlap another piece, and the arenas must
    /// not be freed before the fence recorded after the batch fires.
    unsafe fn copy_batch(&self, queue: usize, copies: &[ArenaCopy]) -> Result<(), DriverError>;

    /// # Safety
    /// Every host destination must stay allocated, and the arena alive, until
    /// the fence recorded after the batch fires.
    unsafe fn copy_to_host(&self, queue: usize, copies: &[HostCopy]) -> Result<(), DriverError>;

    fn record(&self, queue: usize) -> Result<Self::Fence, DriverError>;

    fn ready(fence: &Self::Fence) -> Result<bool, DriverError>;
}

#[derive(Debug)]
enum SubmitError {
    /// A wait device's shared queue is capturing; nothing was enqueued.
    Capturing,
    /// Part of the batch may already be enqueued.
    Driver(DriverError),
}

impl From<DriverError> for SubmitError {
    fn from(err: DriverError) -> Self {
        Self::Driver(err)
    }
}

/// Orders `queue` after every device in `waits`, then enqueues the non-empty
/// pieces as one batch and records the fence behind it.
///
/// A wait records an event on the device's shared queue; while that queue
/// captures, the record would land in the graph instead of running now. So a
/// capturing device refuses the submit before anything is enqueued.
fn submit<Q: Queues>(
    queues: &Q,
    queue: usize,
    waits: &[usize],
    copies: &[ArenaCopy],
) -> Result<Q::Fence, SubmitError> {
    for &device in waits {
        if queues.capturing(device)? {
            return Err(SubmitError::Capturing);
        }
    }
    for &device in waits {
        queues.wait_for_device(queue, device)?;
    }
    let pieces: Vec<ArenaCopy> = copies.iter().copied().filter(|c| c.len > 0).collect();
    if !pieces.is_empty() {
        // SAFETY: `PeerCopyEngine::submit` callers pass disjoint destination
        // pages and keep them pinned until the fence fires.
        unsafe { queues.copy_batch(queue, &pieces)? };
    }
    Ok(queues.record(queue)?)
}

/// Each batch goes on its destination's private queue, ordered after that
/// device's shared queue only: a source page's writer has retired, and its
/// pin keeps later writers off it until the fence.
pub(in crate::runtime_bridge) struct SideCopies<Q = SideQueues>(Arc<Q>);

impl SideCopies {
    /// `None` when some pair of accelerators cannot reach each other's memory,
    /// so the copy queue could not read a peer's arena. `arenas[d]` is the
    /// arena on `ordinals[d]`.
    pub(in crate::runtime_bridge) fn open(
        ordinals: &[usize],
        arenas: &[&TensorHandle],
    ) -> Result<Option<Self>, DriverError> {
        if arenas.len() != ordinals.len() {
            return Err(invalid(format!(
                "{} arenas for {} devices",
                arenas.len(),
                ordinals.len()
            )));
        }
        if !driver::all_peer_access_enabled()? {
            return Ok(None);
        }
        let arenas = arenas
            .iter()
            .map(|arena| Buffer::from_tensor(arena))
            .collect::<Result<_, _>>()?;
        let shared = DriverDevices::open(ordinals)?;
        let side = (0..ordinals.len())
            .map(|index| Stream::create(shared.device(index)))
            .collect::<Result<_, _>>()?;
        Ok(Some(Self(Arc::new(SideQueues {
            side,
            arenas,
            shared,
        }))))
    }
}

impl<Q: Queues> PeerCopyEngine for SideCopies<Q> {
    fn submit(&mut self, dst_device: usize, copies: &[ArenaCopy]) -> Box<dyn DeviceFence> {
        match SideFence::new(Arc::clone(&self.0), dst_device, copies) {
            Ok(fence) => Box::new(fence),
            // A part of the batch may be enqueued and nothing can undo it:
            // stop, as a refused compute-stream batch copy does.
            Err(err) => {
                error!(
                    dst_device,
                    copies = copies.len(),
                    %err,
                    "peer copy submit: the driver refused the batch; aborting"
                );
                engine_core::exit_now(1);
            }
        }
    }

    /// Waits on no queue, so a capture never holds the batch back.
    fn submit_to_host(&mut self, device: usize, copies: &[HostCopy]) -> Box<dyn DeviceFence> {
        let pieces: Vec<HostCopy> = copies.iter().copied().filter(|c| c.len > 0).collect();
        let recorded = (|| {
            if !pieces.is_empty() {
                // SAFETY: `PeerCopyEngine::submit_to_host` callers keep the
                // host pages and the source pages until the fence fires.
                unsafe { self.0.copy_to_host(device, &pieces)? };
            }
            self.0.record(device)
        })();
        match recorded {
            Ok(fence) => Box::new(SideFence {
                queues: Arc::clone(&self.0),
                queue: device,
                stage: Stage::Recorded(fence),
            }),
            Err(err) => {
                error!(
                    device,
                    copies = copies.len(),
                    %err,
                    "host copy submit: the driver refused the batch; aborting"
                );
                engine_core::exit_now(1);
            }
        }
    }
}

enum Stage<F> {
    /// Held back while the destination's shared queue captures.
    Deferred(Vec<ArenaCopy>),
    Recorded(F),
    Failed,
}

/// A side batch's fence. A batch refused for a capture goes out on a later
/// poll: waiting for more of the destination's work than at the submit is
/// still correct, because nothing on any device waits for the copies.
struct SideFence<Q: Queues> {
    queues: Arc<Q>,
    queue: usize,
    stage: Stage<Q::Fence>,
}

impl<Q: Queues> SideFence<Q> {
    fn new(queues: Arc<Q>, queue: usize, copies: &[ArenaCopy]) -> Result<Self, DriverError> {
        let mut fence = Self {
            queues,
            queue,
            stage: Stage::Deferred(copies.to_vec()),
        };
        fence.advance()?;
        Ok(fence)
    }

    fn advance(&mut self) -> Result<(), DriverError> {
        let Stage::Deferred(copies) = &self.stage else {
            return Ok(());
        };
        match submit(&*self.queues, self.queue, &[self.queue], copies) {
            Ok(fence) => {
                self.stage = Stage::Recorded(fence);
                Ok(())
            }
            Err(SubmitError::Capturing) => Ok(()),
            Err(SubmitError::Driver(err)) => Err(err),
        }
    }
}

impl<Q: Queues> DeviceFence for SideFence<Q> {
    fn poll(&mut self) -> FenceState {
        if let Err(err) = self.advance() {
            error!(queue = self.queue, %err, "a held-back peer copy batch was refused");
            self.stage = Stage::Failed;
        }
        match &self.stage {
            Stage::Deferred(_) => FenceState::Pending,
            Stage::Recorded(fence) => fence_state(&Q::ready(fence)),
            Stage::Failed => FenceState::Failed,
        }
    }
}

/// A private queue per accelerator beside the accelerator's shared queue,
/// and each accelerator's arena.
pub(in crate::runtime_bridge) struct SideQueues {
    // Declared first so the private queues drop before their devices.
    side: Vec<Stream>,
    arenas: Vec<Buffer>,
    shared: DriverDevices,
}

impl Drop for SideQueues {
    /// Drains the copies before the arena references drop, which may be the
    /// last ones.
    fn drop(&mut self) {
        for (index, stream) in self.side.iter().enumerate() {
            if let Err(err) = stream.synchronize() {
                error!(index, %err, "a peer copy queue failed while draining");
            }
        }
    }
}

impl Queues for SideQueues {
    type Fence = Event;

    fn capturing(&self, device: usize) -> Result<bool, DriverError> {
        self.shared.stream(device).is_capturing()
    }

    fn wait_for_device(&self, queue: usize, device: usize) -> Result<(), DriverError> {
        self.side[queue].wait_for_device(self.shared.device(device))
    }

    unsafe fn copy_batch(&self, queue: usize, copies: &[ArenaCopy]) -> Result<(), DriverError> {
        let Some(dst) = self.arenas.get(queue) else {
            return Err(invalid(format!("no arena on device {queue}")));
        };
        let mut dsts = Vec::with_capacity(copies.len());
        let mut srcs = Vec::with_capacity(copies.len());
        for c in copies {
            let Some(src) = self.arenas.get(c.src_device) else {
                return Err(invalid(format!("no arena on device {}", c.src_device)));
            };
            dsts.push(dst.view(c.dst_offset, c.len as u64));
            srcs.push(src.view(c.src_offset, c.len as u64));
        }
        // SAFETY: the driver checks every range against its arena; `self`
        // holds a reference to each arena, and the caller vouches for the rest.
        unsafe { self.side[queue].copy_buffer_batch(&dsts, &srcs) }
    }

    unsafe fn copy_to_host(&self, queue: usize, copies: &[HostCopy]) -> Result<(), DriverError> {
        let Some(src) = self.arenas.get(queue) else {
            return Err(invalid(format!("no arena on device {queue}")));
        };
        let dsts: Vec<*mut c_void> = copies
            .iter()
            .map(|c| usize::try_from(c.dst_host).expect("a host address fits usize") as *mut c_void)
            .collect();
        let srcs: Vec<_> = copies
            .iter()
            .map(|c| src.view(c.src_offset, c.len as u64))
            .collect();
        // SAFETY: the driver checks every range against the arena; `self`
        // holds a reference to it, and the caller vouches for the rest.
        unsafe { self.side[queue].copy_buffer_to_host_batch(&dsts, &srcs) }
    }

    fn record(&self, queue: usize) -> Result<Event, DriverError> {
        self.side[queue].record_new_event()
    }

    fn ready(fence: &Event) -> Result<bool, DriverError> {
        fence.is_ready()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex, PoisonError};

    use engine_core::{ArenaCopy, FenceState, HostCopy, PeerCopyEngine};

    use super::{Queues, SideCopies, SubmitError, submit};
    use crate::driver::DriverError;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Call {
        Wait {
            queue: usize,
            device: usize,
        },
        Batch {
            queue: usize,
            copies: Vec<ArenaCopy>,
        },
        ToHost {
            queue: usize,
            copies: Vec<HostCopy>,
        },
        Record {
            queue: usize,
        },
    }

    /// Records what a submit enqueues; `capturing` and `ready` are what the
    /// driver would answer.
    #[derive(Default)]
    struct Fake {
        calls: Mutex<Vec<Call>>,
        capturing: Mutex<Vec<usize>>,
        ready: Mutex<Option<Result<bool, DriverError>>>,
    }

    impl Fake {
        fn calls(&self) -> Vec<Call> {
            self.calls
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        }

        fn set_capturing(&self, devices: &[usize]) {
            *self
                .capturing
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = devices.to_vec();
        }

        fn set_ready(&self, ready: Result<bool, DriverError>) {
            *self.ready.lock().unwrap_or_else(PoisonError::into_inner) = Some(ready);
        }

        fn push(&self, call: Call) {
            self.calls
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(call);
        }
    }

    impl Queues for Fake {
        type Fence = Result<bool, DriverError>;

        fn capturing(&self, device: usize) -> Result<bool, DriverError> {
            Ok(self
                .capturing
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains(&device))
        }

        fn wait_for_device(&self, queue: usize, device: usize) -> Result<(), DriverError> {
            self.push(Call::Wait { queue, device });
            Ok(())
        }

        unsafe fn copy_batch(&self, queue: usize, copies: &[ArenaCopy]) -> Result<(), DriverError> {
            self.push(Call::Batch {
                queue,
                copies: copies.to_vec(),
            });
            Ok(())
        }

        unsafe fn copy_to_host(
            &self,
            queue: usize,
            copies: &[HostCopy],
        ) -> Result<(), DriverError> {
            self.push(Call::ToHost {
                queue,
                copies: copies.to_vec(),
            });
            Ok(())
        }

        fn record(&self, queue: usize) -> Result<Self::Fence, DriverError> {
            self.push(Call::Record { queue });
            Ok(self
                .ready
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
                .unwrap_or(Ok(true)))
        }

        fn ready(fence: &Self::Fence) -> Result<bool, DriverError> {
            fence.clone()
        }
    }

    fn copy(dst_offset: u64, len: usize) -> ArenaCopy {
        ArenaCopy {
            dst_offset,
            src_device: 1,
            src_offset: dst_offset + (1 << 20),
            len,
        }
    }

    fn failed_query() -> DriverError {
        DriverError::Call {
            call: "M_DriverEventIsReady",
            status: 3,
            message: "a device fault".to_owned(),
        }
    }

    #[test]
    fn submit_waits_then_copies_once_then_records_skipping_empty_pieces() {
        let fake = Fake::default();
        let fence = submit(&fake, 1, &[1], &[copy(0, 64), copy(64, 0), copy(256, 8)]);
        assert!(matches!(fence, Ok(Ok(true))));
        assert_eq!(
            fake.calls(),
            vec![
                Call::Wait {
                    queue: 1,
                    device: 1
                },
                Call::Batch {
                    queue: 1,
                    copies: vec![copy(0, 64), copy(256, 8)],
                },
                Call::Record { queue: 1 },
            ]
        );
    }

    #[test]
    fn submit_refuses_while_a_wait_device_is_capturing() {
        let fake = Fake::default();
        fake.set_capturing(&[2]);
        let refused = submit(&fake, 0, &[0, 2], &[copy(0, 64)]);
        assert!(matches!(refused, Err(SubmitError::Capturing)));
        assert_eq!(fake.calls(), Vec::new(), "nothing is enqueued on a refusal");
    }

    #[test]
    fn a_batch_refused_for_a_capture_goes_out_once_the_capture_ends() {
        let fake = Arc::new(Fake::default());
        fake.set_capturing(&[0]);
        let mut engine = SideCopies(Arc::clone(&fake));
        let mut fence = engine.submit(0, &[copy(0, 64)]);
        assert_eq!(fence.poll(), FenceState::Pending);
        assert_eq!(fence.poll(), FenceState::Pending);
        assert_eq!(
            fake.calls(),
            Vec::new(),
            "nothing waits on a capturing queue"
        );
        fake.set_capturing(&[]);
        assert_eq!(fence.poll(), FenceState::Done);
        assert_eq!(fence.poll(), FenceState::Done);
        assert_eq!(fake.calls().len(), 3, "submitted once: {:?}", fake.calls());
    }

    #[test]
    fn fence_reports_failed_on_error() {
        let fake = Arc::new(Fake::default());
        let mut engine = SideCopies(Arc::clone(&fake));
        fake.set_ready(Ok(false));
        assert_eq!(engine.submit(0, &[copy(0, 64)]).poll(), FenceState::Pending);
        fake.set_ready(Err(failed_query()));
        assert_eq!(engine.submit(0, &[copy(0, 64)]).poll(), FenceState::Failed);
    }

    #[test]
    fn a_host_batch_waits_on_nothing_and_goes_out_while_capturing() {
        let fake = Arc::new(Fake::default());
        fake.set_capturing(&[0]);
        let mut engine = SideCopies(Arc::clone(&fake));
        let host = |src_offset, len| HostCopy {
            dst_host: 0x1000 + src_offset,
            src_offset,
            len,
        };
        let mut fence = engine.submit_to_host(0, &[host(0, 64), host(64, 0)]);
        assert_eq!(fence.poll(), FenceState::Done);
        assert_eq!(
            fake.calls(),
            vec![
                Call::ToHost {
                    queue: 0,
                    copies: vec![host(0, 64)],
                },
                Call::Record { queue: 0 },
            ]
        );
    }
}
