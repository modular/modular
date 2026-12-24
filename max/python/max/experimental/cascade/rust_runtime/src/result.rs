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
//! Oneshot handle for a scalar worker result: one producer, one consumer, a
//! private wake fd.
//!
//! Mirrors `ResultIter` (the stream handle). Either end can live in Python
//! (`done` / `result`) or Rust (`take_producer` / `take_consumer`). The same
//! object is a `CascadeValue`, so a scalar from one call can be an argument
//! to another without Python awaiting in between.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use pyo3::Borrowed;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use tokio::sync::oneshot;

use crate::wake::WakeFd;
use crate::{worker_error, CascadeValueType, WorkerError, WorkerResult};

/// Consumer end taken by a worker when a `Result` is passed as a call arg.
pub(crate) struct ResultConsumer {
    pub receiver: oneshot::Receiver<WorkerResult>,
}

/// Error a consumer sees when the producer went away without sending.
pub(crate) const DROPPED_RESULT: &str =
    "worker dropped this result without a value (it panicked or was cancelled)";

/// Producer end taken by a worker that emits a scalar.
///
/// Dropping it wakes the waiter whether or not a value was sent, like a
/// pipe's writer closing, so a panic or cancellation cannot strand it.
pub(crate) struct ResultProducer {
    sender: Option<oneshot::Sender<WorkerResult>>,
    oneshot: Arc<Oneshot>,
}

impl ResultProducer {
    pub(crate) fn send(mut self, outcome: WorkerResult) {
        if let Some(sender) = self.sender.take() {
            let _ = sender.send(outcome);
        }
    }
}

impl Drop for ResultProducer {
    fn drop(&mut self) {
        // Release the sender before signaling so a woken waiter sees the
        // final state.
        self.sender.take();
        self.oneshot.producer_gone.store(true, Ordering::Release);
        self.oneshot.wake.signal();
    }
}

/// Shared state of one result: each oneshot end (taken at most once) and
/// the wake fd the producer signals.
pub struct Oneshot {
    sender: Mutex<Option<oneshot::Sender<WorkerResult>>>,
    receiver: Mutex<Option<oneshot::Receiver<WorkerResult>>>,
    producer_gone: AtomicBool,
    wake: Arc<WakeFd>,
}

/// Cloneable handle to a Result's oneshot. Lives in `CascadeValueType`.
pub type ResultHandle = Arc<Oneshot>;

impl fmt::Debug for Oneshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Result")
    }
}

impl Oneshot {
    pub(crate) fn take_consumer(&self) -> PyResult<ResultConsumer> {
        let receiver = self
            .receiver
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("Result receiver already taken"))?;
        Ok(ResultConsumer { receiver })
    }

    pub(crate) fn take_producer(self: &Arc<Self>) -> PyResult<ResultProducer> {
        let sender = self
            .sender
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("Result sender already taken"))?;
        Ok(ResultProducer {
            sender: Some(sender),
            oneshot: Arc::clone(self),
        })
    }
}

/// Oneshot plus a private wake fd, exposed to Python as `Result`.
#[pyclass(name = "Result", frozen)]
pub struct ScalarResult {
    handle: ResultHandle,
}

#[pymethods]
impl ScalarResult {
    #[new]
    fn new() -> PyResult<Self> {
        ScalarResult::create()
    }

    /// File descriptor Python's event loop watches for the value to land.
    #[getter]
    fn fd(&self) -> i32 {
        self.handle.wake.watch()
    }

    /// Whether `result()` can be called without waiting: the value has
    /// landed, the producer is gone, or the value was already taken.
    fn done(&self) -> bool {
        let oneshot = &self.handle;
        match oneshot.receiver.lock().unwrap().as_ref() {
            None => true,
            Some(receiver) => {
                !receiver.is_empty() || oneshot.producer_gone.load(Ordering::Acquire)
            }
        }
    }

    /// Sets the value, or `error` if given, so Python can produce a result
    /// a Rust call waits on. Raises `RuntimeError` if it was already set.
    #[pyo3(signature = (value = None, error = None))]
    fn send(&self, value: Option<CascadeValueType>, error: Option<String>) -> PyResult<()> {
        let outcome = match error {
            Some(message) => Err(message.into()),
            None => Ok(value.unwrap_or(CascadeValueType::None)),
        };
        self.take_producer()?.send(outcome);
        Ok(())
    }

    /// Takes the value, raising the worker's error as `RuntimeError`, or as
    /// `InvalidRequestError` when the worker refused the request.
    ///
    /// Raises `RuntimeError` if called before `done()`, or if the value was
    /// already taken by Python or by another call.
    fn result(&self) -> PyResult<CascadeValueType> {
        let mut guard = self.handle.receiver.lock().unwrap();
        let receiver = guard.as_mut().ok_or_else(|| {
            PyRuntimeError::new_err("Result value already taken")
        })?;
        let outcome = match receiver.try_recv() {
            Ok(outcome) => outcome,
            Err(oneshot::error::TryRecvError::Empty) => {
                return Err(PyRuntimeError::new_err("Result is not done yet"));
            }
            Err(oneshot::error::TryRecvError::Closed) => Err(DROPPED_RESULT.into()),
        };
        guard.take();
        outcome.map_err(worker_error)
    }
}

impl ScalarResult {
    pub(crate) fn create() -> PyResult<Self> {
        let (sender, receiver) = oneshot::channel();
        Ok(Self {
            handle: Arc::new(Oneshot {
                sender: Mutex::new(Some(sender)),
                receiver: Mutex::new(Some(receiver)),
                producer_gone: AtomicBool::new(false),
                wake: Arc::new(WakeFd::new()?),
            }),
        })
    }

    pub(crate) fn handle(&self) -> ResultHandle {
        self.handle.clone()
    }

    pub(crate) fn from_handle(handle: ResultHandle) -> Self {
        Self { handle }
    }

    pub(crate) fn take_producer(&self) -> PyResult<ResultProducer> {
        self.handle.take_producer()
    }
}

/// If `obj` is a rust `Result`, return its handle.
pub(crate) fn extract_result(obj: Borrowed<'_, '_, PyAny>) -> Option<ResultHandle> {
    obj.cast::<ScalarResult>()
        .ok()
        .map(|result| result.get().handle())
}

/// A call argument: already a value, or a `Result` still in flight.
pub(crate) enum PendingArg {
    Ready(CascadeValueType),
    Pending(oneshot::Receiver<WorkerResult>),
}

/// Take the consumer end of every `Result` arg so the worker can wait on it.
pub(crate) fn peel_results(values: Vec<CascadeValueType>) -> PyResult<Vec<PendingArg>> {
    values
        .into_iter()
        .map(|value| match value {
            CascadeValueType::Result(handle) => {
                let ResultConsumer { receiver } = handle.take_consumer()?;
                Ok(PendingArg::Pending(receiver))
            }
            other => Ok(PendingArg::Ready(other)),
        })
        .collect()
}

pub(crate) fn resolve_args_blocking(
    args: Vec<PendingArg>,
) -> std::result::Result<Vec<CascadeValueType>, WorkerError> {
    let mut values = Vec::with_capacity(args.len());
    for arg in args {
        values.push(match arg {
            PendingArg::Ready(value) => value,
            PendingArg::Pending(receiver) => match receiver.blocking_recv() {
                Ok(Ok(value)) => value,
                Ok(Err(message)) => return Err(message),
                Err(_) => return Err(DROPPED_RESULT.into()),
            },
        });
    }
    Ok(values)
}

pub(crate) async fn resolve_args(
    args: Vec<PendingArg>,
) -> std::result::Result<Vec<CascadeValueType>, WorkerError> {
    let mut values = Vec::with_capacity(args.len());
    for arg in args {
        values.push(match arg {
            PendingArg::Ready(value) => value,
            PendingArg::Pending(receiver) => match receiver.await {
                Ok(Ok(value)) => value,
                Ok(Err(message)) => return Err(message),
                Err(_) => return Err(DROPPED_RESULT.into()),
            },
        });
    }
    Ok(values)
}
