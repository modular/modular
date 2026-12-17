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
    /// Registry boot only: the executor ran this batch inside `launch` (its
    /// chain declined it), so it leaves no device output for the next step
    /// to feed its rows from.
    synchronous: bool,
    /// Registry boot only: every kernel of this step was on a stream when
    /// `launch()` returned, so any later write to its inputs, enqueued on
    /// the same stream, queues behind them. See [`Self::inputs_released`].
    inputs_released: bool,
}

impl LaunchedBatch {
    /// `batch`, with no in-flight step yet.
    #[must_use]
    pub fn new(batch: ReadyBatch) -> Self {
        Self {
            batch,
            pinned_result: None,
            synchronous: false,
            inputs_released: false,
        }
    }

    /// Registry boot only: mark a batch the executor ran synchronously.
    #[must_use]
    pub fn mark_synchronous(mut self) -> Self {
        self.synchronous = true;
        self
    }

    /// Registry boot only: whether the executor ran this batch synchronously.
    #[must_use]
    pub fn is_synchronous(&self) -> bool {
        self.synchronous
    }

    /// Registry boot only: mark the step's kernels as all submitted at
    /// launch, for [`Self::inputs_released`]. Only the launch that awaited
    /// every kernel's submission may call this.
    #[must_use]
    pub fn with_inputs_released(mut self) -> Self {
        self.inputs_released = true;
        self
    }

    /// Registry boot only: whether a later step may write this step's inputs,
    /// or run a synchronous forward that does, while this step is still in
    /// flight: set by an executor whose launch awaited every kernel's
    /// submission, or finished the step. False by default, and the driver
    /// then retires the step before a synchronous forward.
    #[must_use]
    pub fn inputs_released(&self) -> bool {
        self.inputs_released
    }
}

impl std::fmt::Debug for LaunchedBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LaunchedBatch")
            .field("batch_size", &self.batch.batch_size())
            .finish_non_exhaustive()
    }
}

// ---- Private helpers for the synchronous-fallback default impl on Executor --

impl LaunchedBatch {
    /// Store an `ExecutionResult` inside `pinned_result`.
    /// Used by the sync-fallback `launch()` default on `Executor` only.
    #[doc(hidden)]
    #[must_use]
    pub fn __retire_result(mut self, result: ExecutionResult) -> Self {
        self.pinned_result = Some(Box::new(result));
        self
    }

    /// Consume `pinned_result` and return it as `Some(ExecutionResult)`.
    /// Used by the sync-fallback `retire()` default on `Executor` only.
    #[doc(hidden)]
    #[must_use]
    pub fn __take_retire_result(mut self) -> Option<ExecutionResult> {
        self.pinned_result
            .take()
            .and_then(|any| any.downcast::<ExecutionResult>().ok())
            .map(|boxed| *boxed)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ready_batch::ReadyBatch;

    fn dummy_result(tok: i64) -> ExecutionResult {
        ExecutionResult {
            batch: ReadyBatch::default(),
            sampled_tokens: smallvec::smallvec![smallvec::smallvec![crate::SampledToken::new(tok)]],
            request_errors: Vec::new(),
            spec_next_draft_tokens: None,
            spec_next_draft_scores: None,
            spec_verify_lengths: None,
            step_timing: None,
        }
    }

    /// Happy path: a launched batch stashes its result; retire takes it back.
    #[test]
    fn retire_returns_the_stashed_result() {
        let launched = LaunchedBatch::new(ReadyBatch::default()).__retire_result(dummy_result(7));
        let result = launched
            .__take_retire_result()
            .expect("retire must return the stashed result");
        assert_eq!(result.sampled_tokens[0][0].get(), Some(7));
    }

    /// A launched batch with no stashed result (e.g. a cancelled/never-run
    /// batch) yields `None` — the `Executor::retire` default maps this to
    /// an error rather than fabricating a result.
    #[test]
    fn retire_without_result_is_none() {
        let launched = LaunchedBatch::new(ReadyBatch::default());
        assert!(launched.__take_retire_result().is_none());
    }
}
