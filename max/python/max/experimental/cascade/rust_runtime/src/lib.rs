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
//! Multithreaded Cascade in-process runtime, exposed to Python via pyo3.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use futures_util::{FutureExt, StreamExt};
use numpy::ndarray::ArrayD;
use numpy::{PyArray, PyArray1, PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::{
    PyKeyError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyBytesMethods, PyDict, PyDictMethods};
use pyo3::{Borrowed, IntoPyObjectExt};
use pyo3_async_runtimes::tokio::get_runtime;
use tokio::runtime::Runtime;
use tokio::task::AbortHandle;

mod result;
mod result_bridge;
mod result_iter;
mod wake;
mod workers;

use result::{
    extract_result, peel_results, resolve_args, resolve_args_blocking, ResultHandle,
    ResultProducer, ScalarResult,
};
use result_iter::{
    extract_result_iter, split_call_args, ResultIter, ResultIterConsumer, ResultIterHandle,
    ResultIterProducer,
};

const DEFAULT_NUM_THREADS: usize = 8;

/// Bound on how far a streaming producer can run ahead of its consumer.
/// Swept 64-16384.
pub(crate) const STREAM_BUFFER_SIZE: usize = 1024;

/// Bound on how long a worker constructor may run before its deploy fails.
const DEPLOY_TIMEOUT: Duration = Duration::from_secs(30);

/// CascadeValueType is the data type that bridges workers across languages.
/// TODO: delete once FlatBuffers is merged
#[derive(Clone, Debug)]
pub enum CascadeValueType {
    None,
    Bytes(Vec<u8>),
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<CascadeValueType>),
    Dict(Fields),
    Ndarray(ArrayD<f64>),
    /// Token ids, from any numpy int array. Fast path that avoids converting a
    /// Python list item by item. Returns to Python as int32, the dtype every
    /// cascade token array has.
    IntArray(Vec<i64>),
    /// Scalar handle. Cloning shares the oneshot, not a Python object.
    Result(ResultHandle),
    /// Stream handle. Cloning shares the channel, not a Python object.
    ResultIter(ResultIterHandle),
}

pub type WorkerResult = Result<CascadeValueType, WorkerError>;

/// A Python dict's items, in its insertion order. A chat template renders a
/// tool's JSON schema in the order the request wrote it, so a hash map, whose
/// order changes per process, would change the prompt.
#[derive(Clone, Debug, Default)]
pub struct Fields(Vec<(String, CascadeValueType)>);

impl Fields {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&CascadeValueType> {
        self.0.iter().find(|(name, _)| name == key).map(|(_, value)| value)
    }

    /// Sets `key`, in place when it is already set.
    pub fn insert(&mut self, key: String, value: CascadeValueType) {
        match self.0.iter_mut().find(|(name, _)| *name == key) {
            Some((_, slot)) => *slot = value,
            None => self.0.push((key, value)),
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &CascadeValueType)> {
        self.0.iter().map(|(name, value)| (name, value))
    }
}

impl<const N: usize> From<[(String, CascadeValueType); N]> for Fields {
    fn from(items: [(String, CascadeValueType); N]) -> Self {
        items.into_iter().collect()
    }
}

impl FromIterator<(String, CascadeValueType)> for Fields {
    fn from_iter<I: IntoIterator<Item = (String, CascadeValueType)>>(items: I) -> Self {
        let mut fields = Self::new();
        for (key, value) in items {
            fields.insert(key, value);
        }
        fields
    }
}

/// Token ids from an int array, a list of ints, or a single int.
pub(crate) fn token_ids(value: &CascadeValueType) -> Result<Vec<i64>, String> {
    match value {
        CascadeValueType::IntArray(ids) => Ok(ids.clone()),
        CascadeValueType::Int(id) => Ok(vec![*id]),
        CascadeValueType::List(items) => items
            .iter()
            .map(|item| match item {
                CascadeValueType::Int(id) => Ok(*id),
                other => Err(format!("token ids must be ints, got {other:?}")),
            })
            .collect(),
        other => Err(format!("expected token ids, got {other:?}")),
    }
}

/// [`token_ids`], each checked to fit a `u32` vocabulary index.
pub(crate) fn u32_token_ids(value: &CascadeValueType) -> Result<Vec<u32>, String> {
    token_ids(value)?
        .into_iter()
        .map(|id| u32::try_from(id).map_err(|_| format!("token id {id} is not a u32")))
        .collect()
}

pyo3::import_exception!(max.experimental.cascade.core, InvalidRequestError);

/// Why a worker call produced no value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkerError {
    /// The worker failed. Python raises it as `RuntimeError`, a 500.
    Failed(String),
    /// A request the caller can fix. Python raises it as
    /// `InvalidRequestError`, which serving answers with a 400.
    Refused {
        /// The OpenAI error code, such as `context_length_exceeded`.
        code: Option<&'static str>,
        /// The request field at fault, for the OpenAI error's `param`.
        param: Option<String>,
        message: String,
    },
}

impl From<String> for WorkerError {
    fn from(message: String) -> Self {
        WorkerError::Failed(message)
    }
}

impl From<&str> for WorkerError {
    fn from(message: &str) -> Self {
        WorkerError::Failed(message.to_owned())
    }
}

impl std::fmt::Display for WorkerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorkerError::Failed(message) | WorkerError::Refused { message, .. } => {
                f.write_str(message)
            }
        }
    }
}

/// A refusal of a request the caller can fix.
pub(crate) fn invalid_request(message: impl std::fmt::Display) -> WorkerError {
    WorkerError::Refused {
        code: None,
        param: None,
        message: message.to_string(),
    }
}

/// An `invalid_request` for a prompt that leaves no room to generate.
#[cfg(feature = "mach")]
pub(crate) fn context_length_exceeded(message: impl std::fmt::Display) -> WorkerError {
    WorkerError::Refused {
        code: Some("context_length_exceeded"),
        param: None,
        message: message.to_string(),
    }
}

/// The Python exception a worker error raises.
pub(crate) fn worker_error(error: WorkerError) -> PyErr {
    match error {
        WorkerError::Refused {
            code,
            param,
            message,
        } => InvalidRequestError::new_err((message, code, param)),
        WorkerError::Failed(message) => PyRuntimeError::new_err(message),
    }
}

/// Converts a Python object into a `CascadeValueType`
/// TODO: delete once FlatBuffers is merged
impl FromPyObject<'_, '_> for CascadeValueType {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        if obj.is_none() {
            Ok(CascadeValueType::None)
        } else if let Some(result) = extract_result(obj) {
            Ok(CascadeValueType::Result(result))
        } else if let Some(iter) = extract_result_iter(obj) {
            Ok(CascadeValueType::ResultIter(iter))
        } else if let Ok(arr) = obj.cast::<PyArrayDyn<i64>>() {
            let ro = arr.readonly();
            let view = ro.as_array();
            let ints = match view.as_slice() {
                Some(slice) => slice.to_vec(),
                None => view.iter().copied().collect(),
            };
            Ok(CascadeValueType::IntArray(ints))
        } else if let Ok(arr) = obj.cast::<PyArrayDyn<i32>>() {
            let ro = arr.readonly();
            let ints: Vec<i64> = ro.as_array().iter().map(|&v| v as i64).collect();
            Ok(CascadeValueType::IntArray(ints))
        } else if let Ok(arr) = obj.cast::<PyArrayDyn<f64>>() {
            Ok(CascadeValueType::Ndarray(
                arr.readonly().as_array().to_owned(),
            ))
        } else if let Ok(b) = obj.extract::<bool>() {
            Ok(CascadeValueType::Bool(b))
        } else if let Ok(i) = obj.extract::<i64>() {
            Ok(CascadeValueType::Int(i))
        } else if let Ok(f) = obj.extract::<f64>() {
            Ok(CascadeValueType::Float(f))
        } else if let Ok(bytes) = obj.cast::<PyBytes>() {
            Ok(CascadeValueType::Bytes(bytes.as_bytes().to_vec()))
        } else if let Ok(s) = obj.extract::<String>() {
            Ok(CascadeValueType::Str(s))
        } else if let Ok(dict) = obj.cast::<PyDict>() {
            dict.iter()
                .map(|(key, value)| Ok((key.extract()?, value.extract()?)))
                .collect::<PyResult<Fields>>()
                .map(CascadeValueType::Dict)
        } else if let Ok(items) = obj.extract::<Vec<CascadeValueType>>() {
            Ok(CascadeValueType::List(items))
        } else {
            Err(PyTypeError::new_err(
                "unsupported CascadeValue (expected None, bool, int, float, \
                 bytes, str, ndarray[f64/i32/i64], dict, list, Result, \
                 or ResultIter)",
            ))
        }
    }
}

/// Converts a `CascadeValueType` back into a Python type
impl<'py> IntoPyObject<'py> for CascadeValueType {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            CascadeValueType::None => Ok(py.None().into_bound(py)),
            CascadeValueType::Bool(b) => b.into_bound_py_any(py),
            CascadeValueType::Int(i) => i.into_bound_py_any(py),
            CascadeValueType::Float(f) => f.into_bound_py_any(py),
            CascadeValueType::Bytes(b) => PyBytes::new(py, &b).into_bound_py_any(py),
            CascadeValueType::Str(s) => s.into_bound_py_any(py),
            CascadeValueType::List(items) => items.into_bound_py_any(py),
            CascadeValueType::Dict(fields) => {
                let dict = PyDict::new(py);
                for (key, value) in fields.0 {
                    dict.set_item(key, value)?;
                }
                dict.into_bound_py_any(py)
            }
            CascadeValueType::Ndarray(arr) => PyArray::from_array(py, &arr).into_bound_py_any(py),
            CascadeValueType::IntArray(ids) => {
                let ids = ids
                    .into_iter()
                    .map(i32::try_from)
                    .collect::<Result<Vec<i32>, _>>()
                    .map_err(|_| PyValueError::new_err("a token id does not fit int32"))?;
                PyArray1::from_vec(py, ids).into_bound_py_any(py)
            }
            CascadeValueType::Result(handle) => {
                Bound::new(py, ScalarResult::from_handle(handle))?.into_bound_py_any(py)
            }
            CascadeValueType::ResultIter(handle) => {
                Bound::new(py, ResultIter::from_handle(handle))?.into_bound_py_any(py)
            }
        }
    }
}

/// Rust workers implement this trait as a dispatcher to their functions,
/// since unlike Python, Rust has no runtime introspection. `call` maps a
/// method name to the real function, and does type-checking on args.
/// `Send + Sync` so a worker can be shared across pool threads.
///
/// TODO: can we autogenerate these dispatchers with a macro?
pub trait RustWorker: Send + Sync {
    // The dispatcher uses this to pick the streaming mode, since we can't
    // introspect in Rust. Defaults to a scalar.
    fn stream_mode(&self, method: &str) -> StreamMode {
        let _ = method;
        StreamMode::None
    }

    // Given a method name, call the appropriate function on the worker.
    // Used for `StreamMode::None`, aka scalar functions
    fn call(&self, method: &str, args: Vec<CascadeValueType>) -> WorkerResult;

    // `StreamMode::Output`: produce a sync iterator, which the default
    // `call_stream_async` drains. The input is a scalar value in `args`.
    fn call_stream(
        &self,
        method: &str,
        args: Vec<CascadeValueType>,
    ) -> Box<dyn Iterator<Item = WorkerResult> + Send> {
        let _ = args;
        Box::new(std::iter::once(Err(format!(
            "{method:?} is not a streaming method"
        )
        .into())))
    }

    // `StreamMode::Output`, async: the runtime drives this stream and drops
    // it once the consumer is gone. Defaults to `call_stream`.
    fn call_stream_async(
        &self,
        method: &str,
        args: Vec<CascadeValueType>,
    ) -> BoxStream<'static, WorkerResult> {
        futures_util::stream::iter(self.call_stream(method, args)).boxed()
    }

    // `StreamMode::InputOutput`: build the per-stream handler the runtime feeds
    // one input chunk at a time.
    fn open_stream(
        &self,
        method: &str,
        args: Vec<CascadeValueType>,
    ) -> Result<Box<dyn StreamHandler>, WorkerError> {
        let _ = args;
        Err(format!("{method:?} is not a streaming-input method").into())
    }

    // Resolves, with the reason, once the worker can no longer serve. The
    // future must not keep the worker alive. Defaults to never.
    fn stopped(&self) -> BoxFuture<'static, String> {
        std::future::pending().boxed()
    }
}

/// The input/output types of a worker method for the runtime to route the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamMode {
    /// Scalar in, scalar out. Dispatched through `call`.
    None,
    /// Scalar in, stream out. Dispatched through `call_stream_async`.
    Output,
    /// Stream in, stream out. Dispatched through `open_stream`.
    InputOutput,
}

/// Stateful stream handler for StreamMode::InputOutput worker methods
/// One is created per StreamMode::InputOutput worker method invocation
pub trait StreamHandler: Send {
    /// Handle one input chunk; return any output pieces it completes.
    fn on_next(&mut self, chunk: CascadeValueType) -> Vec<WorkerResult>;

    /// Input ended; flush any buffered tail.
    fn finish(&mut self) -> Vec<WorkerResult>;

    /// Whether the output is complete before the input ends, as at a stop
    /// string. The runtime then drops the input, which cancels its producer.
    fn is_done(&self) -> bool {
        false
    }
}

/// Link-time worker registration via `register_worker!()` macro
pub struct WorkerReg {
    pub name: &'static str,
    pub ctor: WorkerCtor,
}
inventory::collect!(WorkerReg);

// `register_worker` macro takes a name and a fallible ctor (returning
// `Result<W, String>`) to build a WorkerReg entry.
macro_rules! register_worker {
    ($name:literal, $make:expr) => {
        ::inventory::submit! {
            $crate::WorkerReg {
                name: $name,
                ctor: |state| ($make)(state).map(|worker| {
                    ::std::sync::Arc::new(worker) as ::std::sync::Arc<dyn $crate::RustWorker>
                }),
            }
        }
    };
}
pub(crate) use register_worker;

/// Constructor for a registered worker.
type WorkerCtor = fn(Option<CascadeValueType>) -> Result<Arc<dyn RustWorker>, String>;

/// Direct binding to the in-process multithreaded Rust runtime.
///
/// Every method is synchronous and returns immediately: work runs on Rust
/// threads, and its outcome arrives on a `Result` or `ResultIter` handle
/// the caller waits on through that handle's fd. This is not a Cascade
/// `Runtime`; the Python `RustRuntime` implements that interface on top
/// of this binding.
#[pyclass]
struct RustRuntimeBinding {
    num_threads: usize,
    // Owns the blocking pool that runs worker calls (bounded by num_threads).
    runtime: Runtime,
    worker_factory: HashMap<&'static str, WorkerCtor>,
    // Arc so in-flight deploys can insert after their ctor finishes on the pool.
    workers: Arc<Mutex<HashMap<String, Arc<dyn RustWorker>>>>,
    // The task that resolves each deployed worker's `stopped` result.
    stop_watches: Arc<Mutex<HashMap<String, AbortHandle>>>,
    worker_counter: AtomicU64,
    result_counter: AtomicU64,
    // Publishes Result / ResultIter handles keyed by result_id.
    result_bridge: result_bridge::ResultBridge,
}

#[pymethods]
impl RustRuntimeBinding {
    #[new]
    #[pyo3(signature = (num_threads = DEFAULT_NUM_THREADS))]
    fn new(num_threads: usize) -> Self {
        // Multithreading runtime allows us to schedule blocking threads as well as async
        // tasks. See https://docs.rs/tokio/latest/tokio/runtime/#choose-your-runtime.
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .max_blocking_threads(num_threads)
            .build()
            .unwrap();
        // Build the worker registry from every `register_worker!` linked in.
        let worker_factory = inventory::iter::<WorkerReg>()
            .map(|reg| (reg.name, reg.ctor))
            .collect();
        RustRuntimeBinding {
            num_threads,
            runtime,
            worker_factory,
            workers: Arc::new(Mutex::new(HashMap::new())),
            stop_watches: Arc::new(Mutex::new(HashMap::new())),
            worker_counter: AtomicU64::new(0),
            result_counter: AtomicU64::new(0),
            result_bridge: result_bridge::ResultBridge::new(),
        }
    }

    #[getter]
    fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Starts constructing a registered worker and returns two `Result`s: the
    /// new worker id, and the reason the worker stopped serving.
    ///
    /// `state` is the Python worker's pickle state, passed to the Rust
    /// constructor, which `timeout_s` bounds (default `DEPLOY_TIMEOUT`).
    /// Raises `KeyError` immediately for an unregistered `worker_type`; a
    /// constructor failure or timeout arrives as the first `Result`'s error.
    #[pyo3(signature = (worker_type, state = None, timeout_s = None))]
    fn deploy_worker(
        &self,
        worker_type: &str,
        state: Option<CascadeValueType>,
        timeout_s: Option<f64>,
    ) -> PyResult<(ScalarResult, ScalarResult)> {
        let deploy_timeout = match timeout_s {
            None => DEPLOY_TIMEOUT,
            Some(seconds) => Duration::try_from_secs_f64(seconds).map_err(|err| {
                PyValueError::new_err(format!("invalid deploy timeout {seconds}: {err}"))
            })?,
        };
        let worker_constructor = *self
            .worker_factory
            .get(worker_type)
            .ok_or_else(|| PyKeyError::new_err(format!("unknown worker type: {worker_type:?}")))?;
        let id = self.worker_counter.fetch_add(1, Ordering::Relaxed);
        let worker_id = format!("{worker_type}-{id}");
        let workers = Arc::clone(&self.workers);
        let stop_watches = Arc::clone(&self.stop_watches);
        let result = ScalarResult::create()?;
        let producer = result.take_producer()?;
        let stopped = ScalarResult::create()?;
        let stopped_producer = stopped.take_producer()?;
        // Construction may be costly (e.g. downloading a tokenizer from
        // HuggingFace), so it runs on a blocking thread under a timeout.
        let ctor_task = self
            .runtime
            .spawn_blocking(move || worker_constructor(state));
        get_runtime().spawn(async move {
            let outcome = match tokio::time::timeout(deploy_timeout, ctor_task).await {
                Ok(Ok(Ok(worker))) => {
                    let stopped = worker.stopped();
                    let watch = get_runtime().spawn(async move {
                        stopped_producer.send(Ok(CascadeValueType::Str(stopped.await)));
                    });
                    stop_watches
                        .lock()
                        .unwrap()
                        .insert(worker_id.clone(), watch.abort_handle());
                    workers.lock().unwrap().insert(worker_id.clone(), worker);
                    Ok(CascadeValueType::Str(worker_id))
                }
                Ok(Ok(Err(message))) => Err(message.into()),
                Ok(Err(panic)) => Err(format!("worker constructor panicked: {panic}").into()),
                Err(_elapsed) => Err(format!(
                    "deploying worker {worker_id} timed out after {deploy_timeout:?}"
                )
                .into()),
            };
            producer.send(outcome);
        });
        Ok((result, stopped))
    }

    /// Drops a deployed worker and stops watching it; its in-flight calls
    /// keep it alive until they end. A no-op for an unknown id.
    fn undeploy_worker(&self, py: Python<'_>, worker_id: &str) {
        if let Some(watch) = self.stop_watches.lock().unwrap().remove(worker_id) {
            watch.abort();
        }
        let worker = self.workers.lock().unwrap().remove(worker_id);
        // Dropping a worker can stop an engine, which can block.
        py.detach(move || drop(worker));
    }

    /// Enqueues a method call and returns its result id.
    ///
    /// Args are `CascadeValue`s, including `Result` and `ResultIter` handles,
    /// which Rust consumes directly. The call's output handle is published
    /// before this returns; take it with `get_result` (scalar methods) or
    /// `stream_result` (streaming methods).
    fn call_method(
        &self,
        _py: Python<'_>,
        worker_id: &str,
        func_name: &str,
        args: Vec<CascadeValueType>,
        kwargs: HashMap<String, CascadeValueType>,
    ) -> PyResult<String> {
        if !kwargs.is_empty() {
            return Err(PyNotImplementedError::new_err(
                "keyword arguments are not yet supported by RustRuntimeBinding",
            ));
        }

        let worker = self
            .workers
            .lock()
            .unwrap()
            .get(worker_id)
            .cloned()
            .ok_or_else(|| {
                PyKeyError::new_err(format!("unknown worker id in call_method(): {worker_id:?}"))
            })?;

        let (values, input) = split_call_args(args)?;
        let id = self.result_counter.fetch_add(1, Ordering::Relaxed);
        let result_id = format!("{worker_id}.{func_name}-{id}");

        match worker.stream_mode(func_name) {
            // Stream in, stream out. The input ResultIter's consumer is this
            // task; the output ResultIter is the published handle.
            StreamMode::InputOutput => {
                let stream = input.ok_or_else(|| {
                    PyTypeError::new_err(
                        "streaming-input method requires a ResultIter argument",
                    )
                })?;
                let input = stream.take_consumer()?;
                let pending = peel_results(values)?;
                let output = self.publish_output_iter(&result_id)?;
                let func_name = func_name.to_string();
                get_runtime().spawn(async move {
                    let values = match resolve_args(pending).await {
                        Ok(values) => values,
                        Err(message) => {
                            output.send(Err(message)).await;
                            return;
                        }
                    };
                    match worker.open_stream(&func_name, values) {
                        Ok(handler) => pump_stream(input, handler, output).await,
                        Err(message) => {
                            output.send(Err(message)).await;
                        }
                    }
                });
                Ok(result_id)
            }

            // Scalar in, stream out
            StreamMode::Output => {
                if input.is_some() {
                    return Err(PyTypeError::new_err(
                        "ResultIter arguments are only valid for streaming-input methods",
                    ));
                }
                let pending = peel_results(values)?;
                let output = self.publish_output_iter(&result_id)?;
                let func_name = func_name.to_string();
                get_runtime().spawn(async move {
                    let values = match resolve_args(pending).await {
                        Ok(values) => values,
                        Err(message) => {
                            output.send(Err(message)).await;
                            return;
                        }
                    };
                    let mut items = worker.call_stream_async(&func_name, values);
                    while let Some(item) = tokio::select! {
                        item = items.next() => item,
                        () = output.closed() => return,
                    } {
                        if !output.send(item).await {
                            return;
                        }
                    }
                    output.finish();
                });
                Ok(result_id)
            }

            // Scalar in, scalar out
            StreamMode::None => {
                if input.is_some() {
                    return Err(PyTypeError::new_err(
                        "ResultIter arguments are only valid for streaming-input methods",
                    ));
                }
                let pending = peel_results(values)?;
                let producer = self.publish_output_result(&result_id)?;
                let func_name = func_name.to_string();
                self.runtime.spawn_blocking(move || {
                    let outcome = match resolve_args_blocking(pending) {
                        Ok(values) => worker.call(&func_name, values),
                        Err(message) => Err(message),
                    };
                    producer.send(outcome);
                });
                Ok(result_id)
            }
        }
    }

    /// Takes the `Result` handle of a scalar call.
    ///
    /// Each handle can be taken once. Raises `KeyError` for an unknown or
    /// already taken id, or for a streaming call.
    fn get_result(&self, result_id: &str) -> PyResult<ScalarResult> {
        Ok(ScalarResult::from_handle(
            self.result_bridge.take_result(result_id)?,
        ))
    }

    /// Takes the `ResultIter` handle of a streaming call.
    ///
    /// Each handle can be taken once. Raises `KeyError` for an unknown or
    /// already taken id, or for a scalar call.
    fn stream_result(&self, result_id: &str) -> PyResult<ResultIter> {
        Ok(ResultIter::from_handle(
            self.result_bridge.take_stream(result_id)?,
        ))
    }

    /// Drops the handle of a call that was never taken, so it releases its
    /// fd and a stream's producer stops. A no-op once the handle is taken.
    fn discard(&self, result_id: &str) {
        self.result_bridge.discard(result_id);
    }
}

/// Feeds `input` through `handler` into `output`, one chunk at a time.
///
/// A handler that is done before the input ends, or an output whose consumer
/// is gone, stops the loop, and dropping `input` then cancels its producer.
async fn pump_stream(
    mut input: ResultIterConsumer,
    mut handler: Box<dyn StreamHandler>,
    output: ResultIterProducer,
) {
    let mut held = None;
    loop {
        let item = match held.take() {
            Some(item) => item,
            None => match tokio::select! {
                item = input.recv() => item,
                () = output.closed() => return,
            } {
                Some(item) => item,
                None => break,
            },
        };
        let item = match item {
            Ok(CascadeValueType::IntArray(mut ids)) => {
                held = coalesce_ids(&mut input, &mut ids);
                Ok(CascadeValueType::IntArray(ids))
            }
            other => other,
        };
        match item {
            Err(message) => {
                output.send(Err(message)).await;
                return;
            }
            Ok(chunk) => {
                for piece in handler.on_next(chunk) {
                    if !output.send(piece).await {
                        return;
                    }
                }
                if handler.is_done() {
                    break;
                }
            }
        }
    }
    drop(input);
    for piece in handler.finish() {
        if !output.send(piece).await {
            return;
        }
    }
    output.finish();
}

/// Appends the token-id chunks already waiting in `input` to `ids`, and
/// returns the first other item, which the caller handles next.
///
/// While the consumer keeps pace, chunks arrive one token at a time. One that
/// falls behind blocks the pump on `output`, and the producers' bounded
/// buffers fill with those small chunks until the engine drops the request.
/// Merging lets each chunk the pump handles carry the whole backlog, so a
/// slow consumer gets fewer, larger pieces instead.
fn coalesce_ids(
    input: &mut ResultIterConsumer,
    ids: &mut Vec<i64>,
) -> Option<WorkerResult> {
    while let Some(next) = input.try_recv() {
        match next {
            Ok(CascadeValueType::IntArray(more)) => ids.extend(more),
            other => return Some(other),
        }
    }
    None
}

impl RustRuntimeBinding {
    /// Allocate a stream `ResultIter`, take the producer, and publish the
    /// handle so Python (or another call) can consume it.
    fn publish_output_iter(&self, result_id: &str) -> PyResult<ResultIterProducer> {
        let iter = ResultIter::with_capacity(STREAM_BUFFER_SIZE)?;
        let producer = iter.take_producer()?;
        self.result_bridge
            .publish_stream(result_id.to_string(), iter.handle());
        Ok(producer)
    }

    /// Allocate a scalar `Result`, take the producer, and publish the handle.
    fn publish_output_result(&self, result_id: &str) -> PyResult<ResultProducer> {
        let result = ScalarResult::create()?;
        let producer = result.take_producer()?;
        self.result_bridge
            .publish_result(result_id.to_string(), result.handle());
        Ok(producer)
    }
}

/// The names of the workers linked into this build, sorted.
///
/// `MachModelWorker` is present only when the crate is built with the `mach`
/// feature, so `max serve` reads this to decide whether Mach can serve.
#[pyfunction]
fn registered_workers() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = inventory::iter::<WorkerReg>().map(|reg| reg.name).collect();
    names.sort_unstable();
    names
}

/// Whether the Rust tokenizer serves `model` from a native fast path rather
/// than its Universal Hugging Face fallback.
#[pyfunction]
fn has_fast_path(model: &str) -> bool {
    tokenizer_models::dispatch::has_fast_path(model)
}

/// Whether the Rust tokenizer serves `model` with its Universal tokenizer,
/// matched against Hugging Face's for that checkpoint.
#[pyfunction]
fn universal_verified(model: &str) -> bool {
    tokenizer_models::dispatch::universal_verified(model)
}

/// Export this as the module `local_rust_runtime_core` via PyO3.
#[pymodule]
fn local_rust_runtime_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let mut builder = tokio::runtime::Builder::new_multi_thread();
    builder.worker_threads(128).enable_all();
    // Shared tokio runtime for deploy and streaming tasks (`get_runtime()`).
    pyo3_async_runtimes::tokio::init(builder);
    m.add_function(wrap_pyfunction!(registered_workers, m)?)?;
    m.add_function(wrap_pyfunction!(universal_verified, m)?)?;
    m.add_function(wrap_pyfunction!(has_fast_path, m)?)?;
    m.add_class::<RustRuntimeBinding>()?;
    m.add_class::<ScalarResult>()?;
    m.add_class::<ResultIter>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::*;

    /// Echoes each chunk, and is done once it has seen one.
    struct DoneAfterOne {
        seen: Arc<AtomicUsize>,
    }

    impl StreamHandler for DoneAfterOne {
        fn on_next(&mut self, chunk: CascadeValueType) -> Vec<WorkerResult> {
            self.seen.fetch_add(1, Ordering::Relaxed);
            vec![Ok(chunk)]
        }

        fn finish(&mut self) -> Vec<WorkerResult> {
            vec![Ok(CascadeValueType::Int(0))]
        }

        fn is_done(&self) -> bool {
            self.seen.load(Ordering::Relaxed) > 0
        }
    }

    fn int(item: Option<WorkerResult>) -> i64 {
        match item {
            Some(Ok(CascadeValueType::Int(value))) => value,
            other => panic!("expected an Int, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn queued_token_chunks_reach_the_handler_as_one() {
        let (producer, mut input) = result_iter::stream_ends(8).expect("a stream");
        for ids in [vec![1], vec![2, 3], vec![4]] {
            assert!(producer.send(Ok(CascadeValueType::IntArray(ids))).await);
        }
        assert!(producer.send(Ok(CascadeValueType::Int(9))).await);
        assert!(producer.send(Ok(CascadeValueType::IntArray(vec![5]))).await);

        let mut ids = vec![0];
        let held = coalesce_ids(&mut input, &mut ids);
        assert_eq!(ids, [0, 1, 2, 3, 4]);
        // Merging stops at the first item that is not token ids.
        assert_eq!(int(held), 9);
        let mut rest = Vec::new();
        assert!(coalesce_ids(&mut input, &mut rest).is_none());
        assert_eq!(rest, [5]);
    }

    #[tokio::test]
    async fn a_done_handler_stops_consuming_and_drops_its_input() {
        let (producer, input) = result_iter::stream_ends(4).expect("a stream");
        let (output, mut received) = result_iter::stream_ends(4).expect("a stream");
        for value in 1..=3 {
            assert!(producer.send(Ok(CascadeValueType::Int(value))).await);
        }
        let seen = Arc::new(AtomicUsize::new(0));

        // The producer stays open, so only `is_done` can end the loop.
        let pumped = pump_stream(
            input,
            Box::new(DoneAfterOne {
                seen: Arc::clone(&seen),
            }),
            output,
        );
        tokio::time::timeout(Duration::from_secs(10), pumped)
            .await
            .expect("the loop stops once the handler is done");

        assert_eq!(seen.load(Ordering::Relaxed), 1, "consumed past is_done");
        // The input was dropped, so its producer sees the stream closed.
        producer.closed().await;
        assert!(!producer.send(Ok(CascadeValueType::Int(4))).await);
        // The output is the one chunk, then the handler's flush, then a clean end.
        assert_eq!(int(received.recv().await), 1);
        assert_eq!(int(received.recv().await), 0);
        assert!(received.recv().await.is_none());
    }

    #[tokio::test]
    async fn a_closed_output_stops_the_loop_waiting_for_input() {
        let (producer, input) = result_iter::stream_ends(4).expect("a stream");
        let (output, received) = result_iter::stream_ends(4).expect("a stream");
        drop(received);

        // The producer stays open and sends nothing, as a model in prefill does.
        let pumped = pump_stream(
            input,
            Box::new(DoneAfterOne {
                seen: Arc::new(AtomicUsize::new(0)),
            }),
            output,
        );
        tokio::time::timeout(Duration::from_secs(10), pumped)
            .await
            .expect("the loop stops once its output is closed");
        producer.closed().await;
    }
}
