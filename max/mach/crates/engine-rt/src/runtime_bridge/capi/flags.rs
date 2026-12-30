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
//! Completion flags and the gated host task on the driver C interface.
//!
//! The bridge hands callers a flag's graph handle, the value a graph's
//! `wait_host_value` payload holds, and maps it back to the flag for signals
//! and gates. The handle equals what the shim returns, so callers treat both
//! arms alike.

use std::{
    collections::HashMap,
    ffi::c_void,
    panic::{AssertUnwindSafe, catch_unwind},
    process,
    sync::{Arc, Mutex, PoisonError, mpsc},
    thread::{self, JoinHandle},
};

use engine_core::HostTask;
use tracing::{error, warn};

use crate::driver::{CompletionFlag, Device, DriverError, Stream};

enum Job {
    Run {
        task: HostTask,
        flag: Arc<CompletionFlag>,
        value: u64,
    },
    Stop,
}

/// What a gated host function needs on the driver's callback thread.
struct Gated {
    task: HostTask,
    flag: Arc<CompletionFlag>,
    value: u64,
    jobs: mpsc::Sender<Job>,
}

/// Runs on the driver's callback thread, which holds the stream until it
/// returns, so it only closes the gate and hands the task over. The reset is
/// stream-ordered: from the host it could land before the previous step's
/// wait, which would then wait for this task, which waits for that step.
unsafe extern "C" fn gated_host_function(context: *mut c_void) {
    // SAFETY: `enqueue_gated` leaked this box, and the driver runs the
    // function exactly once.
    let gated = unsafe { Box::from_raw(context.cast::<Gated>()) };
    let Gated {
        task,
        flag,
        value,
        jobs,
    } = *gated;
    // Nothing on this thread can report a failure, and a gate left open lets
    // the graph read the host data before the task writes it.
    // `abort`, not `engine_core::exit_now`: a broken gate means the gate
    // protocol itself failed, and abort leaves a core dump where the host
    // allows one.
    if !flag.reset() || jobs.send(Job::Run { task, flag, value }).is_err() {
        process::abort();
    }
}

/// The thread that runs gated tasks off the driver's callback thread.
struct Worker {
    jobs: mpsc::Sender<Job>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    fn spawn() -> Result<Self, DriverError> {
        let (jobs, inbox) = mpsc::channel();
        let thread = thread::Builder::new()
            .name("mach-gated-host".to_owned())
            .spawn(move || {
                // A broken gate aborts rather than calling
                // `engine_core::exit_now`, as in `gated_host_function`.
                while let Ok(Job::Run { task, flag, value }) = inbox.recv() {
                    // The graph would read whatever the task left half
                    // written, so a panic must not open the gate.
                    if catch_unwind(AssertUnwindSafe(task)).is_err() {
                        error!("a gated host task panicked");
                        process::abort();
                    }
                    if let Err(err) = flag.signal(value) {
                        error!(%err, "signalling a gated host task's flag failed");
                        process::abort();
                    }
                }
            })
            .map_err(|err| DriverError::Flag {
                reason: format!("spawning the gated host task worker failed: {err}"),
            })?;
        Ok(Self {
            jobs,
            thread: Some(thread),
        })
    }
}

/// Device 0's flags, the queue gated tasks are ordered on, and their worker.
pub(in crate::runtime_bridge) struct Flags {
    worker: Worker,
    by_handle: Mutex<HashMap<u64, Arc<CompletionFlag>>>,
    stream: Stream,
    device: Device,
}

impl Flags {
    pub(in crate::runtime_bridge) fn open(ordinal: usize) -> Result<Self, DriverError> {
        let device =
            Device::accelerator(i64::try_from(ordinal).map_err(|_| DriverError::Flag {
                reason: format!("ordinal {ordinal} does not fit an i64"),
            })?)?;
        let stream = device.stream()?;
        Ok(Self {
            worker: Worker::spawn()?,
            by_handle: Mutex::new(HashMap::new()),
            stream,
            device,
        })
    }

    /// A flag holding 0, kept until the runtime drops; returns its graph
    /// handle.
    pub(in crate::runtime_bridge) fn alloc(&self) -> Result<*mut c_void, DriverError> {
        let flag = CompletionFlag::new(&self.device)?;
        let handle = flag.graph_handle()?;
        self.lock().insert(handle, Arc::new(flag));
        Ok(handle as *mut c_void)
    }

    fn get(&self, handle: *mut c_void) -> Result<Arc<CompletionFlag>, DriverError> {
        self.lock()
            .get(&(handle as u64))
            .cloned()
            .ok_or_else(|| DriverError::Flag {
                reason: format!("{handle:p} is not a completion flag this runtime allocated"),
            })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<u64, Arc<CompletionFlag>>> {
        self.by_handle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// No-op on a null handle, as the shim's signal is.
    pub(in crate::runtime_bridge) fn signal(
        &self,
        handle: *mut c_void,
        value: u64,
    ) -> Result<(), DriverError> {
        if handle.is_null() {
            return Ok(());
        }
        self.get(handle)?.signal(value)
    }

    /// Resets the flag once the shared queue reaches this point, runs `task`
    /// on the worker, then signals `value`. Hands `task` back unrun when the
    /// backend has no host functions or the queue is capturing: a captured
    /// host function would run once per replay, and the task runs once.
    pub(in crate::runtime_bridge) fn enqueue_gated(
        &self,
        handle: *mut c_void,
        value: u64,
        task: HostTask,
    ) -> Result<(), (HostTask, DriverError)> {
        let flag = match self.get(handle) {
            Ok(flag) => flag,
            Err(err) => return Err((task, err)),
        };
        match self.stream.is_capturing() {
            Ok(false) => {}
            Ok(true) => {
                return Err((
                    task,
                    DriverError::Flag {
                        reason: "the shared queue is capturing".to_owned(),
                    },
                ));
            }
            Err(err) => return Err((task, err)),
        }
        let context = Box::into_raw(Box::new(Gated {
            task,
            flag,
            value,
            jobs: self.worker.jobs.clone(),
        }));
        // SAFETY: the function only resets and sends, and owns `context`
        // once it runs; the runtime drains the queue before the worker stops.
        let enqueued = unsafe {
            self.stream
                .enqueue_host_function(gated_host_function, context.cast())
        };
        enqueued.map_err(|err| {
            // SAFETY: on failure the function never runs, so the box is ours.
            let gated = unsafe { Box::from_raw(context) };
            (gated.task, err)
        })
    }

    /// Test support: holds the shared queue until `handle` holds `value`.
    #[cfg(test)]
    pub(in crate::runtime_bridge) fn wait(
        &self,
        handle: *mut c_void,
        value: u64,
    ) -> Result<(), DriverError> {
        let flag = self.get(handle)?;
        self.stream.wait_flag(&flag, value)
    }
}

impl Drop for Flags {
    /// Drains the queue first: a gated task still queued needs the worker,
    /// and destroying a flag a wait still holds is undefined behavior.
    fn drop(&mut self) {
        if let Err(err) = self.device.synchronize() {
            warn!(%err, "draining the device before stopping the gated host worker failed");
        }
        let _ = self.worker.jobs.send(Job::Stop);
        if let Some(thread) = self.worker.thread.take()
            && thread.join().is_err()
        {
            error!("the gated host task worker panicked");
        }
    }
}
