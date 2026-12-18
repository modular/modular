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
//! The device behind a simulated engine. [`SimExecutor`] takes the steps
//! engine-driver's loop hands it and moves the virtual clock as a host feeding
//! a GPU would:
//!
//! - Before a launch the host does its turn: the commit of the step before
//!   and the construct of this one (`step_time.host_ms`).
//! - The launch call sends the step's kernels evenly over its length, and
//!   blocks while the driver's queue holds `step_time.launch_queue` kernels
//!   that have not started.
//! - The device runs the kernels in order, each its share of the step's
//!   device time, and a retire returns once the device ends the step.

use std::{
    any::Any,
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use engine_core::{
    CompiledModelHandle, Dtype, LaunchedBatch, ModelHandle, OverlapError, RetireResult,
    TensorHandle, TensorMapHandle,
    ready_batch::{ExecutionResult, ReadyBatch},
    traits::{Executor, ExecutorFacts, RuntimeBridge},
};
use engine_kv::UnifiedKvCache;

use crate::{
    config::RunConfig,
    engine::Books,
    model::{Acceptance, Priced, SpecSim, StepTime, forward},
    sim::{Overlapped, StepRecord, ns},
};

/// A launch's kernels go out in chunks of this many: an even spread over the
/// launch call, as fine as the queue needs.
const CHUNK: f64 = 8.0;

/// The device's queue: kernels the host launched, run in order.
#[derive(Debug, Default)]
struct Device {
    /// Kernels the driver queues before a launch blocks; `None` never fills.
    capacity: Option<f64>,
    /// When the device ends the last chunk queued, in ns.
    free: f64,
    /// Chunks that may not have started yet: when each starts, and its
    /// kernels.
    waiting: VecDeque<(f64, f64)>,
    waiting_kernels: f64,
}

impl Device {
    /// Launches a step priced `p` at `at` ns. Returns when its launch call
    /// returns and when the device ends it.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )] // nanoseconds and kernel counts far below 2^53
    fn launch(&mut self, at: u64, p: &Priced) -> (u64, u64) {
        let chunks = (p.kernels / CHUNK).round().max(1.0);
        let kernels = p.kernels / chunks;
        let launch = ns(p.launch) as f64 / chunks;
        let device = ns(p.device) as f64 / chunks;
        let mut host = at as f64;
        for _ in 0..chunks as usize {
            host += launch;
            if let Some(capacity) = self.capacity {
                loop {
                    while let Some(&(start, k)) = self.waiting.front()
                        && start <= host
                    {
                        self.waiting.pop_front();
                        self.waiting_kernels -= k;
                    }
                    match self.waiting.front() {
                        Some(&(start, _)) if self.waiting_kernels + kernels > capacity => {
                            host = start;
                        }
                        _ => break,
                    }
                }
            }
            let start = host.max(self.free);
            self.free = start + device;
            if self.capacity.is_some() {
                self.waiting.push_back((start, kernels));
                self.waiting_kernels += kernels;
            }
        }
        (host.round() as u64, self.free.round() as u64)
    }
}

/// A step launched and not yet retired, as its `LaunchedBatch` carries it.
struct InFlight {
    step: StepRecord,
    /// When the device ends it.
    done: u64,
}

/// The executor of a simulated engine: it prices each step, moves the clock
/// for it, and returns the tokens [`forward`] stands in for.
pub(crate) struct SimExecutor {
    books: Arc<Mutex<Books>>,
    cache: Arc<UnifiedKvCache>,
    replicas: usize,
    step_time: StepTime,
    device: Device,
    acceptance: Option<Acceptance>,
    spec: Option<SpecSim>,
    /// Verify steps run, which spreads [`SpecSim`]'s acceptance over steps.
    verify_steps: u64,
    /// Steps launched and not retired.
    in_flight: usize,
    /// When the last retire returned: an overlapped step's log time runs from
    /// it, as engine-driver's `OverlapExecutionTimings` does.
    last_retire: u64,
}

impl SimExecutor {
    pub(crate) fn new(
        books: Arc<Mutex<Books>>,
        cache: Arc<UnifiedKvCache>,
        replicas: usize,
        config: &RunConfig,
        acceptance: Option<Acceptance>,
    ) -> Self {
        Self {
            books,
            cache,
            replicas,
            device: Device {
                capacity: config.step_time.launch_queue,
                ..Device::default()
            },
            step_time: config.step_time.clone(),
            acceptance,
            spec: config.spec,
            verify_steps: 0,
            in_flight: 0,
            last_retire: 0,
        }
    }

    /// The host's turn and the launch call of `batch` from now. Returns its
    /// record so far and when the device ends it.
    fn start(&mut self, batch: &ReadyBatch) -> (StepRecord, u64) {
        // No device runs the step's page ops: they drop where the launch
        // would apply them, and their inline peer copies settle.
        for replica in 0..self.replicas {
            self.cache
                .drop_pending_ops_unapplied(u32::try_from(replica).expect("replica"));
        }
        // The launch hands out the copies this step's admissions queued,
        // after the step's own page ops (`apply_ops`).
        self.cache.issue_side_copies(None);
        let verify = self.spec.and_then(|spec| spec.priced(batch));
        let priced = verify.as_ref().unwrap_or(batch);
        let price = self.step_time.price(priced);
        let mut books = self.books.lock().expect("books");
        // Admission can fail a request before any step runs.
        books.reap();
        let at = books.now + ns(price.host);
        books.set_now(at);
        let (returned, done) = self.device.launch(at, &price);
        let mut step = books.note_scheduled(batch);
        books.note_step(batch, ns(price.device), price.extrapolated);
        for (replica, busy) in (step.replicas.iter_mut()).zip(self.step_time.replica_times(priced))
        {
            replica.busy_ns = ns(busy);
        }
        step.overlapped = Some(Overlapped {
            launch_ns: returned - at,
            end_ns: 0,
            retire: "",
        });
        books.set_now(returned);
        (step, done)
    }

    /// Ends `batch`'s step at the clock, once the device has: its tokens, and
    /// its record for the client.
    fn finish(&mut self, batch: ReadyBatch, step: StepRecord, done: u64) -> ExecutionResult {
        let verify = (self.spec.filter(|spec| spec.verifies(&batch))).map(|spec| {
            self.verify_steps += 1;
            (spec, self.verify_steps)
        });
        let mut books = self.books.lock().expect("books");
        books.set_now(done);
        let result = forward(batch, self.acceptance.as_mut(), verify, &books.replies);
        books.note_verify(&result);
        books.retire(&result.batch, step);
        result
    }
}

impl Executor for SimExecutor {
    fn shutdown(&mut self) {}

    /// The synchronous loop's step: the forward blocks until the device ends
    /// it.
    fn execute(&mut self, _rt: &mut dyn RuntimeBridge, batch: ReadyBatch) -> ExecutionResult {
        let (mut step, done) = self.start(&batch);
        step.took_ns = done.max(self.books.lock().expect("books").now) - step.at_ns;
        step.overlapped = None;
        self.finish(batch, step, done)
    }

    fn launch(
        &mut self,
        _rt: &mut dyn RuntimeBridge,
        batch: ReadyBatch,
        _prev: Option<&LaunchedBatch>,
    ) -> Result<LaunchedBatch, OverlapError> {
        let (step, done) = self.start(&batch);
        self.in_flight += 1;
        let mut launched = LaunchedBatch::new(batch);
        launched.pinned_result = Some(Box::new(InFlight { step, done }));
        Ok(launched)
    }

    fn retire(&mut self, _rt: &mut dyn RuntimeBridge, launched: LaunchedBatch) -> RetireResult {
        let Some(Ok(flight)) =
            (launched.pinned_result).map(<Box<dyn Any + Send>>::downcast::<InFlight>)
        else {
            return Err(OverlapError(
                "retire: not a step this executor launched".into(),
            ));
        };
        let InFlight { mut step, done } = *flight;
        let end = done.max(self.books.lock().expect("books").now);
        step.took_ns = end - self.last_retire.max(step.at_ns);
        self.last_retire = end;
        if let Some(overlapped) = step.overlapped.as_mut() {
            overlapped.end_ns = end;
            // A step retired behind the next launch is pipelined; any other
            // retire is one of the loop's drains.
            overlapped.retire = if self.in_flight > 1 {
                "pipelined"
            } else {
                "drain"
            };
        }
        self.in_flight -= 1;
        Ok(self.finish(launched.batch, step, end))
    }

    fn facts(&self) -> ExecutorFacts {
        ExecutorFacts::default()
    }
}

/// The runtime bridge of an engine with no device: the loop hands it to the
/// executor, which never calls it.
pub(crate) struct NoDevice;

const NO_DEVICE: &str = "sched-sim runs no device";

impl RuntimeBridge for NoDevice {
    fn alloc_gpu_tensor(&mut self, _: &str, _: &[i64], _: Dtype) -> TensorHandle {
        unreachable!("{NO_DEVICE}")
    }
    fn upload_to_gpu(&mut self, _: &str, _: &[u8], _: &[i64], _: Dtype) -> TensorHandle {
        unreachable!("{NO_DEVICE}")
    }
    fn create_view(&self, _: &TensorHandle, _: &[i64], _: Dtype) -> TensorHandle {
        unreachable!("{NO_DEVICE}")
    }
    fn create_view_at(&self, _: &TensorHandle, _: usize, _: &[i64], _: Dtype) -> TensorHandle {
        unreachable!("{NO_DEVICE}")
    }
    fn zero_tensor_range(&mut self, _: &TensorHandle, _: usize, _: usize) {
        unreachable!("{NO_DEVICE}")
    }
    fn copy_tensor_range(
        &mut self,
        _: &TensorHandle,
        _: usize,
        _: &TensorHandle,
        _: usize,
        _: usize,
    ) {
        unreachable!("{NO_DEVICE}")
    }
    fn copy_to_tensor(&mut self, _: &TensorHandle, _: &[u8]) {
        unreachable!("{NO_DEVICE}")
    }
    fn create_input_map(&mut self, _: usize) -> TensorMapHandle {
        unreachable!("{NO_DEVICE}")
    }
    fn wire_slot(&mut self, _: &mut TensorMapHandle, _: usize, _: &TensorHandle) {
        unreachable!("{NO_DEVICE}")
    }
    unsafe fn wire_scalar_slot(
        &mut self,
        _: &mut TensorMapHandle,
        _: usize,
        _: *mut u8,
        _: &[i64],
        _: Dtype,
    ) {
        unreachable!("{NO_DEVICE}")
    }
    fn execute_model_with(
        &mut self,
        _: u64,
        _: &ModelHandle,
        _: &mut TensorMapHandle,
    ) -> TensorMapHandle {
        unreachable!("{NO_DEVICE}")
    }
    fn get_tensor_from_map(&mut self, _: &mut TensorMapHandle, _: &str) -> TensorHandle {
        unreachable!("{NO_DEVICE}")
    }
    fn copy_tensor_to_host(&mut self, _: &TensorHandle) -> TensorHandle {
        unreachable!("{NO_DEVICE}")
    }
    fn tensor_dtype(&self, _: &TensorHandle) -> Dtype {
        unreachable!("{NO_DEVICE}")
    }
    fn tensor_num_elements(&self, _: &TensorHandle) -> usize {
        unreachable!("{NO_DEVICE}")
    }
    unsafe fn tensor_data(&self, _: &TensorHandle) -> *const u8 {
        unreachable!("{NO_DEVICE}")
    }
    fn load_mef(&mut self, _: &str) -> CompiledModelHandle {
        unreachable!("{NO_DEVICE}")
    }
    fn init_mef(&mut self, _: &CompiledModelHandle) -> ModelHandle {
        unreachable!("{NO_DEVICE}")
    }
    unsafe fn init_mef_with_weights(
        &mut self,
        _: &CompiledModelHandle,
        _: &[&str],
        _: &[*const u8],
    ) -> ModelHandle {
        unreachable!("{NO_DEVICE}")
    }
    fn gpu_sm_count(&self) -> usize {
        0
    }
    fn free_gpu_memory_bytes_on(&self, _index: usize) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn priced(kernels: f64, launch_ms: u64, device_ms: u64) -> Priced {
        Priced {
            host: Duration::ZERO,
            launch: Duration::from_millis(launch_ms),
            kernels,
            device: Duration::from_millis(device_ms),
            extrapolated: false,
        }
    }

    const MS: u64 = 1_000_000;

    /// One graph launch: the device starts once the launch call returns. A
    /// step launched behind it waits for it on the device, not on the host.
    #[test]
    fn a_graph_runs_after_its_launch_and_behind_the_step_ahead() {
        let mut device = Device::default();
        assert_eq!(device.launch(0, &priced(1.0, 2, 10)), (2 * MS, 12 * MS));
        assert_eq!(
            device.launch(3 * MS, &priced(1.0, 2, 10)),
            (5 * MS, 22 * MS)
        );
    }

    /// Eager kernels start as they are sent, so a step whose device time
    /// outlasts its launch ends its device time after the first chunk. With a
    /// queue of 16 kernels behind a 10 ms step, a 160-kernel launch blocks
    /// until all but 16 have started.
    #[test]
    fn a_full_queue_blocks_the_launch_call() {
        let mut free = Device::default();
        let (returned, done) = free.launch(0, &priced(160.0, 20, 40));
        assert_eq!(returned, 20 * MS);
        assert_eq!(done, MS + 40 * MS, "starts after the first chunk's send");
        let mut queued = Device {
            capacity: Some(16.0),
            ..Device::default()
        };
        let (returned, done) = queued.launch(0, &priced(160.0, 20, 40));
        // Chunks of 8 kernels, 2 ms of device time each: the 20th chunk is
        // sent once the 18th starts, at 1 + 17 * 2 ms.
        assert_eq!((returned, done), (35 * MS, 41 * MS));
    }
}
