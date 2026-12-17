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
//! A registry adapter's context steps (`k == 0`) on the
//! [overlap chain](crate::step_chain). The adapter's
//! [`SpecContextForward`] keeps only what its graph needs staged: a map of the
//! step's own, and the completion flag and bitmask pad [`ContextStaging`]
//! lends it. The chain launches, reads back, waits and parses, as it does for
//! a pipeline artifact's forward.

use std::{
    any::Any,
    sync::{Arc, Mutex},
};

use engine_core::{AsyncExecToken, LaunchedBatch, ReadyBatch, RuntimeBridge, TensorHandle};
use engine_spec_step::{SpecStepError, SpecStepInputs, SpecStepOutputs};

use crate::{
    gemma_mtp_spec_step_executor::parse_spec_outputs,
    pinned_host::{BITMASK_FLAG_VALUE, PadPool, PinnedHost},
    spec_runtime::{ContextSubmit, SpecContextForward},
    step_chain::{ChainStep, StepChain},
};

/// The executor's state for a registry adapter's context steps: the chain
/// they launch on, and what their maps stage from.
#[derive(Default)]
pub(crate) struct SpecContextOverlap {
    chain: StepChain,
    staging: ContextStaging,
}

/// What a context step's [`SpecContextForward::submit`] stages from, owned by
/// the path that runs the step: completion flags and page-locked bitmask pads
/// no other map shares.
#[derive(Default)]
pub struct ContextStaging {
    flags: Arc<Mutex<Vec<usize>>>,
    pads: PadPool,
}

impl ContextStaging {
    /// Leases for one context map: a completion flag of its own, signalled
    /// open here, and the pool its bitmask pad comes from. No gate worker
    /// holds the flag, so the forward never waits on a step in flight's
    /// grammar masks. `None` for the flag when the bridge has none, which
    /// leaves the map on the adapter's shared one.
    pub(crate) fn map(&mut self, rt: &mut dyn RuntimeBridge) -> ContextMapStaging {
        let pooled = self.flags.lock().expect("context flags lock").pop();
        let flag = pooled.or_else(|| {
            let flag = rt.alloc_completion_flag();
            (!flag.is_null()).then_some(flag as usize)
        });
        let flag = flag.map(|flag| {
            rt.signal_completion_flag(flag as *mut core::ffi::c_void, BITMASK_FLAG_VALUE);
            ContextFlag {
                flag,
                pool: Arc::clone(&self.flags),
            }
        });
        ContextMapStaging {
            flag,
            pads: self.pads.clone(),
        }
    }

    #[cfg(test)]
    pub(crate) fn pads(&self) -> &PadPool {
        &self.pads
    }
}

/// A context map's leases from [`ContextStaging::map`]. The map holds them
/// until it drops, which is after its forward has run.
pub(crate) struct ContextMapStaging {
    flag: Option<ContextFlag>,
    pads: PadPool,
}

impl ContextMapStaging {
    /// The map's own flag, when the bridge allocated one.
    pub(crate) fn flag(&self) -> Option<usize> {
        self.flag.as_ref().map(|flag| flag.flag)
    }

    /// `words` in a pooled page-locked pad, so the graph's copy of the
    /// bitmask never waits for its launch to reach it.
    pub(crate) fn bitmask(&self, rt: &mut dyn RuntimeBridge, words: Vec<u32>) -> PinnedHost {
        self.pads.host(rt, words)
    }
}

/// A completion flag leased to one context map; it goes back to the pool when
/// the map drops. A flag is never freed: the driver keeps each one for the
/// device's lifetime.
struct ContextFlag {
    flag: usize,
    pool: Arc<Mutex<Vec<usize>>>,
}

impl Drop for ContextFlag {
    fn drop(&mut self) {
        self.pool
            .lock()
            .expect("context flags lock")
            .push(self.flag);
    }
}

/// A context step launched by [`SpecContextOverlap::launch`].
pub(crate) struct ContextInFlight {
    /// Behind a lock so a step the next launch only borrows can settle.
    stage: Mutex<Option<ContextStage>>,
    inputs: SpecStepInputs,
    /// The rows the forward ran ([`ContextSubmit::rows`]).
    rows: usize,
}

enum ContextStage {
    /// The device workers may still be submitting the forward's routines.
    Submitted {
        forward: AsyncExecToken,
        keep: Box<dyn Any + Send>,
    },
    /// Launched on the chain: every routine is on the stream, and the
    /// readback is enqueued behind them.
    Settled {
        launched: Box<ChainStep>,
        keep: Box<dyn Any + Send>,
    },
    /// The chain found no outputs; it synchronized the devices first.
    Failed(SpecStepError),
}

impl ContextInFlight {
    /// Exposes device outputs once the context launch has settled successfully.
    pub(crate) fn with_outputs<R>(
        &self,
        feed: impl FnOnce(&TensorHandle, &TensorHandle, Option<&TensorHandle>, usize) -> R,
    ) -> Option<R> {
        let stage = self.stage.lock().expect("context stage lock");
        let Some(ContextStage::Settled { launched, .. }) = stage.as_ref() else {
            return None;
        };
        let (tokens, drafts, scores) = launched.feed_outputs()?;
        Some(feed(tokens, drafts, scores, self.rows))
    }
}

impl SpecContextOverlap {
    /// Whether this path launched `launched`, for the executor's retire.
    #[must_use]
    pub(crate) fn launched(launched: &LaunchedBatch) -> bool {
        (launched.pinned_result.as_ref()).is_some_and(|state| state.is::<ContextInFlight>())
    }

    /// Pre-allocates the chain's readback pads for `max_rows` rows of `next_k`
    /// drafts, and the confidence pads only when its steps read them back.
    pub(crate) fn warmup_pads(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        max_rows: usize,
        next_k: usize,
        confidence: bool,
    ) {
        self.chain.warmup_pads(rt, max_rows, next_k, confidence);
    }

    #[cfg(test)]
    pub(crate) fn staging(&self) -> &ContextStaging {
        &self.staging
    }

    /// Submits the adapter's context step and returns without waiting for
    /// the device workers to submit its routines. [`Self::settle`] launches it
    /// on the chain once they have, so the loop can retire the step in flight
    /// while they work.
    ///
    /// # Errors
    /// The adapter's refusal, before anything is submitted.
    pub(crate) fn launch(
        &mut self,
        adapter: &mut dyn SpecContextForward,
        rt: &mut dyn RuntimeBridge,
        inputs: SpecStepInputs,
        batch: &ReadyBatch,
    ) -> Result<ContextInFlight, SpecStepError> {
        let ContextSubmit {
            forward,
            keep,
            rows,
        } = adapter.submit(&inputs, batch, rt, &mut self.staging)?;
        Ok(ContextInFlight {
            stage: Mutex::new(Some(ContextStage::Submitted { forward, keep })),
            inputs,
            rows,
        })
    }

    /// Settles `step`, unless it has settled: launches its submitted forward
    /// on the chain, which waits until every routine is on the stream, then
    /// reads its outputs back behind them. It must run before anything else
    /// is enqueued behind the step. The loop runs it after the pipelined
    /// retire of the step before; the next launch and this step's retire run
    /// it too.
    pub(crate) fn settle(
        &mut self,
        adapter: &mut dyn SpecContextForward,
        rt: &mut dyn RuntimeBridge,
        step: &ContextInFlight,
    ) {
        let mut stage = step.stage.lock().expect("context stage lock");
        let Some(ContextStage::Submitted { forward, mut keep }) =
            stage.take_if(|stage| matches!(stage, ContextStage::Submitted { .. }))
        else {
            return;
        };
        let launched = self.chain.launch_submitted(
            rt,
            forward,
            &adapter.context_output_names(),
            |rt, outputs| adapter.after_submit(rt, outputs, keep.as_mut()),
        );
        *stage = Some(match launched {
            Ok(launched) => ContextStage::Settled {
                launched: Box::new(launched),
                keep,
            },
            Err(e) => ContextStage::Failed(e),
        });
    }

    /// Waits for a step [`Self::launch`] launched, reads its outputs and hands
    /// them, with what the forward read, to the adapter's
    /// [`SpecContextForward::finish`]. Settles the step first if nothing has.
    ///
    /// # Errors
    /// Outputs the chain cannot find, or that do not parse as the synchronous
    /// step's, or that the adapter's `finish` refuses.
    pub(crate) fn retire(
        &mut self,
        adapter: &mut dyn SpecContextForward,
        rt: &mut dyn RuntimeBridge,
        step: ContextInFlight,
    ) -> Result<(SpecStepOutputs, SpecStepInputs), SpecStepError> {
        self.settle(adapter, rt, &step);
        let ContextInFlight {
            stage,
            inputs,
            rows,
        } = step;
        let (launched, keep) = match stage.into_inner().expect("context stage lock") {
            Some(ContextStage::Settled { launched, keep }) => (launched, keep),
            Some(ContextStage::Failed(e)) => return Err(e),
            Some(ContextStage::Submitted { .. }) | None => unreachable!("the step settled above"),
        };
        let mut parsed = self.chain.retire_spec(rt, *launched, rows, inputs.next_k)?;
        adapter.finish(keep, &mut parsed)?;
        Ok((parsed, inputs))
    }
}

/// A context step run to completion: the same submit, `after_submit` and
/// finish as an overlapped one, with a blocking read between them, so both
/// commit the same tokens and drafts. An adapter's `execute_step` runs its context steps here,
/// staging from a [`ContextStaging`] of its own.
///
/// # Errors
/// The adapter's refusal, or outputs that do not parse or that it refuses.
pub(crate) fn run_context_step(
    adapter: &mut dyn SpecContextForward,
    inputs: &SpecStepInputs,
    batch: &ReadyBatch,
    rt: &mut dyn RuntimeBridge,
    staging: &mut ContextStaging,
) -> Result<SpecStepOutputs, SpecStepError> {
    let ContextSubmit {
        forward,
        mut keep,
        rows,
    } = adapter.submit(inputs, batch, rt, staging)?;
    let mut outputs = rt.await_async_results(forward);
    adapter.after_submit(rt, &mut outputs, keep.as_mut());
    let mut parsed = match parse_spec_outputs(rt, &mut outputs, rows, 0, inputs.next_k, None) {
        Ok(parsed) => parsed,
        Err(err) => {
            // The forward may still read what `keep` lends it, such as a
            // page-locked bitmask, until the devices sync.
            rt.synchronize_devices();
            return Err(err);
        }
    };
    adapter.finish(keep, &mut parsed)?;
    Ok(parsed)
}
