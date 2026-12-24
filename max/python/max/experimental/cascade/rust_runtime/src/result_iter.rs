//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! Bounded stream handle: one producer, one consumer, a private wake fd.
//!
//! Either end can live in Python (`send_nowait` / `try_recv_batch`) or Rust
//! (`take_producer` / `take_consumer`). The same object is a `CascadeValue`,
//! so a stream returned by one call can be passed as an argument to another
//! without a Python pump in between.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use pyo3::Borrowed;
use pyo3::exceptions::{PyBrokenPipeError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::PyAnyMethods;
use tokio::sync::mpsc;

use crate::wake::WakeFd;
use crate::{worker_error, CascadeValueType, WorkerError, WorkerResult};

/// Error a consumer sees when the producer went away without finishing.
pub(crate) const DROPPED_STREAM: &str =
    "worker dropped this stream before finishing (it panicked or was cancelled)";

/// Consumer end taken by a worker when a `ResultIter` is passed as a call arg.
///
/// Dropping it wakes the producer, which then sees the stream closed, like a
/// pipe's reader closing.
pub(crate) struct ResultIterConsumer {
    receiver: Option<mpsc::Receiver<WorkerResult>>,
    channel: Arc<Channel>,
}

impl ResultIterConsumer {
    /// Next item, or `None` once the producer finished. A producer that went
    /// away without finishing yields one `DROPPED_STREAM` error instead.
    pub(crate) async fn recv(&mut self) -> Option<WorkerResult> {
        let item = self.receiver.as_mut()?.recv().await;
        // Frees capacity for a producer waiting on the fd.
        self.channel.wake.signal();
        match item {
            Some(item) => Some(item),
            None if self.channel.finished.load(Ordering::Acquire) => None,
            None => {
                self.receiver = None;
                Some(Err(DROPPED_STREAM.into()))
            }
        }
    }

    /// The next item if one is already waiting. `None` covers both an empty
    /// channel and an ended stream, which the next [`Self::recv`] tells apart.
    pub(crate) fn try_recv(&mut self) -> Option<WorkerResult> {
        let item = self.receiver.as_mut()?.try_recv().ok()?;
        self.channel.wake.signal();
        Some(item)
    }
}

impl Drop for ResultIterConsumer {
    fn drop(&mut self) {
        // Release the receiver before signaling so a woken producer sees the
        // stream closed.
        self.receiver.take();
        self.channel.wake.signal();
    }
}

/// Producer end taken by a worker that emits a stream.
///
/// `finish` marks a clean end. Dropping it without `finish` (a panic, a
/// cancelled task, an early return) still wakes the consumer, which then
/// reports `DROPPED_STREAM` instead of a clean end.
pub(crate) struct ResultIterProducer {
    sender: Option<mpsc::Sender<WorkerResult>>,
    channel: Arc<Channel>,
}

impl ResultIterProducer {
    /// Sends one item and wakes the consumer. Returns false once the consumer
    /// is gone.
    pub(crate) async fn send(&self, item: WorkerResult) -> bool {
        let Some(sender) = self.sender.as_ref() else {
            return false;
        };
        let delivered = sender.send(item).await.is_ok();
        self.channel.wake.signal();
        delivered
    }

    /// Resolves once the consumer is gone.
    pub(crate) async fn closed(&self) {
        if let Some(sender) = self.sender.as_ref() {
            sender.closed().await;
        }
    }

    /// Ends the stream cleanly.
    pub(crate) fn finish(self) {
        self.channel.finished.store(true, Ordering::Release);
    }
}

impl Drop for ResultIterProducer {
    fn drop(&mut self) {
        // Release the sender before signaling so a woken consumer sees the
        // channel closed.
        self.sender.take();
        self.channel.wake.signal();
    }
}

/// Shared state of one stream: each channel end (taken at most once), the
/// wake fd both ends signal, and how the stream ended.
pub struct Channel {
    sender: Mutex<Option<mpsc::Sender<WorkerResult>>>,
    receiver: Mutex<Option<mpsc::Receiver<WorkerResult>>>,
    // Set by a clean finish; a closed channel without it is a dropped stream.
    finished: AtomicBool,
    // An error `try_recv_batch` holds back until the values before it are
    // returned.
    pending_error: Mutex<Option<WorkerError>>,
    wake: Arc<WakeFd>,
}

/// Cloneable handle to a ResultIter's channel. Lives in `CascadeValueType`
/// so a stream can be passed as a value without cloning the Python object.
pub type ResultIterHandle = Arc<Channel>;

impl fmt::Debug for Channel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ResultIter")
    }
}

impl Channel {
    fn new(capacity: usize, wake: WakeFd) -> Arc<Self> {
        let (sender, receiver) = mpsc::channel(capacity.max(1));
        Arc::new(Channel {
            sender: Mutex::new(Some(sender)),
            receiver: Mutex::new(Some(receiver)),
            finished: AtomicBool::new(false),
            pending_error: Mutex::new(None),
            wake: Arc::new(wake),
        })
    }

    pub(crate) fn take_consumer(self: &Arc<Self>) -> PyResult<ResultIterConsumer> {
        let receiver = self
            .receiver
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| {
                PyRuntimeError::new_err("ResultIter receiver already taken")
            })?;
        Ok(ResultIterConsumer {
            receiver: Some(receiver),
            channel: Arc::clone(self),
        })
    }

    pub(crate) fn take_producer(self: &Arc<Self>) -> PyResult<ResultIterProducer> {
        let sender = self
            .sender
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| {
                PyRuntimeError::new_err("ResultIter sender already taken")
            })?;
        Ok(ResultIterProducer {
            sender: Some(sender),
            channel: Arc::clone(self),
        })
    }

    /// Drops the receiver if nobody took it, so the producer sees the
    /// consumer gone and stops instead of filling the channel.
    pub(crate) fn drop_receiver(&self) {
        self.receiver.lock().unwrap().take();
        self.wake.signal();
    }
}

/// Both ends of a new stream, for a Rust test that has no Python to raise to.
#[cfg(test)]
pub(crate) fn stream_ends(
    capacity: usize,
) -> std::io::Result<(ResultIterProducer, ResultIterConsumer)> {
    let channel = Channel::new(capacity, WakeFd::open()?);
    let sender = channel.sender.lock().unwrap().take();
    let receiver = channel.receiver.lock().unwrap().take();
    Ok((
        ResultIterProducer {
            sender,
            channel: Arc::clone(&channel),
        },
        ResultIterConsumer { receiver, channel },
    ))
}

/// Bounded mpsc plus a private wake fd, exposed to Python as `ResultIter`.
#[pyclass(frozen)]
pub struct ResultIter {
    handle: ResultIterHandle,
}

#[pymethods]
impl ResultIter {
    #[new]
    #[pyo3(signature = (capacity = 1024))]
    fn new(capacity: usize) -> PyResult<Self> {
        ResultIter::with_capacity(capacity)
    }

    /// File descriptor Python's event loop watches for send-full or recv-empty.
    #[getter]
    fn fd(&self) -> i32 {
        self.handle.wake.watch()
    }

    /// Push one item if there is capacity. Returns `False` when the channel is
    /// full so the caller can wait on `fd`. Raises `BrokenPipeError` once the
    /// consumer has dropped its end.
    fn send_nowait(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        let value: CascadeValueType = value.extract()?;
        let guard = self.handle.sender.lock().unwrap();
        let sender = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("ResultIter is closed"))?;
        match sender.try_send(Ok(value)) {
            Ok(()) => {
                self.handle.wake.signal();
                Ok(true)
            }
            Err(mpsc::error::TrySendError::Full(_)) => Ok(false),
            Err(mpsc::error::TrySendError::Closed(_)) => {
                Err(PyBrokenPipeError::new_err("stream consumer is gone"))
            }
        }
    }

    /// Ends the stream cleanly: the consumer sees end-of-stream.
    fn close(&self) {
        let channel = &self.handle;
        channel.finished.store(true, Ordering::Release);
        channel.sender.lock().unwrap().take();
        channel.wake.signal();
    }

    /// Stops consuming: a producer waiting on a full channel sees the stream
    /// closed.
    fn drop_receiver(&self) {
        self.handle.drop_receiver();
    }

    /// Drains queued items without blocking. Returns `(values, closed)`,
    /// where `closed` means the stream finished and is exhausted.
    ///
    /// A worker error, or a producer that went away without finishing, raises
    /// `RuntimeError` once the values queued before it have been returned; a
    /// refused request raises `InvalidRequestError` instead.
    /// Also raises if the receiver was already taken by Rust.
    fn try_recv_batch(&self) -> PyResult<(Vec<CascadeValueType>, bool)> {
        let channel = &self.handle;
        if let Some(error) = channel.pending_error.lock().unwrap().take() {
            return Err(worker_error(error));
        }
        let mut guard = channel.receiver.lock().unwrap();
        let receiver = guard.as_mut().ok_or_else(|| {
            PyRuntimeError::new_err("ResultIter receiver already taken")
        })?;
        let (values, mut error, mut closed) = drain_queue(receiver);
        if closed && !channel.finished.load(Ordering::Acquire) {
            error = Some(DROPPED_STREAM.into());
            closed = false;
        }
        if !values.is_empty() || error.is_some() || closed {
            // Wakes a producer waiting for capacity, and keeps the fd readable
            // while an error is held back for the next call.
            channel.wake.signal();
        }
        match error {
            None => Ok((values, closed)),
            Some(error) if values.is_empty() => Err(worker_error(error)),
            Some(error) => {
                *channel.pending_error.lock().unwrap() = Some(error);
                Ok((values, false))
            }
        }
    }
}

impl ResultIter {
    pub(crate) fn with_capacity(capacity: usize) -> PyResult<Self> {
        Ok(Self {
            handle: Channel::new(capacity, WakeFd::new()?),
        })
    }

    pub(crate) fn handle(&self) -> ResultIterHandle {
        self.handle.clone()
    }

    pub(crate) fn from_handle(handle: ResultIterHandle) -> Self {
        Self { handle }
    }

    pub(crate) fn take_producer(&self) -> PyResult<ResultIterProducer> {
        self.handle.take_producer()
    }
}

/// If `obj` is a rust `ResultIter`, return its handle. Used by
/// `CascadeValueType`'s extractor.
pub(crate) fn extract_result_iter(
    obj: Borrowed<'_, '_, PyAny>,
) -> Option<ResultIterHandle> {
    obj.cast::<ResultIter>().ok().map(|iter| iter.get().handle())
}

/// Pull a `ResultIter` out of call args. At most one is allowed; remaining
/// args stay as scalar values (including pending `Result`s).
pub(crate) fn split_call_args(
    args: Vec<CascadeValueType>,
) -> PyResult<(Vec<CascadeValueType>, Option<ResultIterHandle>)> {
    let mut values = Vec::with_capacity(args.len());
    let mut stream = None;
    for arg in args {
        match arg {
            CascadeValueType::ResultIter(iter) => {
                if stream.is_some() {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "at most one ResultIter argument is supported",
                    ));
                }
                stream = Some(iter);
            }
            value => values.push(value),
        }
    }
    Ok((values, stream))
}

/// Drain everything currently queued without awaiting, so it can run inside a
/// synchronous `#[pymethods]` call. Returns `(values, error, closed)`:
/// - `values` -- the `Ok` items drained this call (may be empty).
/// - `error` -- the first error, which terminates the stream and follows
///   `values` in order; the drain stops at it.
/// - `closed` -- the channel disconnected and is fully drained: exhausted.
///
/// Empty `values` with no error and `closed == false` means "nothing ready
/// yet, still open".
pub(crate) fn drain_queue(
    receiver: &mut mpsc::Receiver<WorkerResult>,
) -> (Vec<CascadeValueType>, Option<WorkerError>, bool) {
    let mut values = Vec::new();
    loop {
        match receiver.try_recv() {
            Ok(Ok(value)) => values.push(value),
            Ok(Err(message)) => return (values, Some(message), false),
            Err(mpsc::error::TryRecvError::Empty) => return (values, None, false),
            Err(mpsc::error::TryRecvError::Disconnected) => return (values, None, true),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CascadeValueType, WorkerResult, drain_queue};
    use tokio::sync::mpsc;

    fn ints(values: Vec<CascadeValueType>) -> Vec<i64> {
        values
            .into_iter()
            .map(|v| match v {
                CascadeValueType::Int(i) => i,
                other => panic!("expected Int, got {other:?}"),
            })
            .collect()
    }

    /// A receiver pre-loaded with `items`, its sender already dropped so the
    /// stream ends once the queue drains.
    fn receiver_with(items: Vec<WorkerResult>) -> mpsc::Receiver<WorkerResult> {
        let (sender, receiver) = mpsc::channel(items.len().max(1));
        for item in items {
            sender.try_send(item).unwrap();
        }
        receiver
    }

    #[test]
    fn drain_pulls_all_queued_values_then_sees_close() {
        let mut rx = receiver_with((1..=3).map(|i| Ok(CascadeValueType::Int(i))).collect());
        let (values, error, closed) = drain_queue(&mut rx);
        assert_eq!(ints(values), [1, 2, 3]);
        assert!(error.is_none());
        // Sender already dropped and the queue drained: the same call sees close.
        assert!(closed);
    }

    #[test]
    fn drain_stops_at_first_error_keeping_prior_values() {
        let mut rx = receiver_with(vec![
            Ok(CascadeValueType::Int(1)),
            Ok(CascadeValueType::Int(2)),
            Err("boom".into()),
            Ok(CascadeValueType::Int(3)),
        ]);
        // Values before the error come first, in order, with the error attached.
        let (values, error, closed) = drain_queue(&mut rx);
        assert_eq!(ints(values), [1, 2]);
        assert_eq!(error, Some("boom".into()));
        assert!(!closed);
        // The value after the error is still there on the next drain.
        let (values, error, _) = drain_queue(&mut rx);
        assert_eq!(ints(values), [3]);
        assert!(error.is_none());
    }

    #[test]
    fn drain_of_empty_open_stream_reports_nothing() {
        let (_sender, mut rx) = mpsc::channel::<WorkerResult>(1);
        let (values, error, closed) = drain_queue(&mut rx);
        assert!(values.is_empty());
        assert!(error.is_none());
        // `_sender` still alive: not closed, just nothing ready yet.
        assert!(!closed);
    }
}
