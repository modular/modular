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
//! Overlap-scheduling value types: the `LaunchedBatch` handle and its error.
//!
//! These types define the two-phase executor API introduced for
//! overlap scheduling.  The driver loop calls `Executor::launch(batch)`
//! to enqueue GPU work without syncing, then `Executor::retire(launched)`
//! once it is safe to block.
//!
//! A launch enqueues the step's forward, the async copy of its outputs into
//! a page-locked pad, and one event behind them; `Executor::retire()` waits
//! on that event before it parses the pad.
//!
//! # Error contract
//!
//! An `Err` from `launch()` is fatal: the driver logs it and exits the
//! process, as the runtime bridge does for every CUDA and runtime failure. A
//! built step therefore always runs, and nothing is rolled back.
//!
//! When the driver acts on an `Err` from `retire()`, the failed batch's
//! forward no longer reads KV. The two sides split that:
//!
//! - The executor leaves no KV reader queued off a stream: a retire that fails
//!   after submitting a forward first awaits that forward's submission. It may
//!   fail with the forward still running.
//! - The driver synchronizes every device before it abandons or forgets the
//!   batch, both of which can free the batch's pages.
//!
//! Host-to-device staging an early return leaves behind reads no KV.
//!
//! The sync does not cover another launch still in flight, whose forward may
//! not have reached a stream yet: any of its rows the error path releases stay
//! leased until it retires.

use crate::ready_batch::{ExecutionResult, ReadyBatch};

/// Handle returned by [`crate::traits::Executor::launch`]: the batch, and
/// the executor's in-flight step, which owns what must stay live until
/// [`crate::traits::Executor::retire`].
pub struct LaunchedBatch {
    /// The batch that was launched.
    pub batch: ReadyBatch,
    /// The executor's in-flight step, type-erased: `retire()` waits on its
    /// event and reads its pads.
    pub pinned_result: Option<Box<dyn std::any::Any + Send>>,
}

impl LaunchedBatch {
    /// `batch`, with no in-flight step yet.
    #[must_use]
    pub fn new(batch: ReadyBatch) -> Self {
        Self {
            batch,
            pinned_result: None,
        }
    }
}

impl std::fmt::Debug for LaunchedBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LaunchedBatch")
            .field("batch_size", &self.batch.batch_size())
            .finish_non_exhaustive()
    }
}

/// Why `Executor::launch()` or `Executor::retire()` failed. A launch error
/// is fatal; any forward the launch submitted is on a stream.
///
/// # Retire contract
///
/// A failed retire may leave its forward running, but never queued off a
/// stream: the driver synchronizes every device before it abandons the
/// batch's rows and retires its step (`Scheduler::fail_retire`), after
/// which those rows' leases free once no unretired launch holds the rows (see
/// the module's error contract). An executor must await a KV reader's
/// submission before it returns `Err`.
#[derive(Debug)]
pub struct OverlapError(pub String);

impl std::fmt::Display for OverlapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for OverlapError {}

/// Return type for `Executor::retire()`.
pub type RetireResult = Result<ExecutionResult, OverlapError>;
