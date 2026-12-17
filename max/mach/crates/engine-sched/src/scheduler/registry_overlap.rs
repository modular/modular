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
//! Registry boot only: delete this file with the model-registry boot.
//!
//! A pipeline artifact's executor launches every step the scheduler plans on
//! one chain, so its scheduler needs one fact about overlap: whether the loop
//! runs it (`Scheduler::overlap_active`). A model-registry executor's chains
//! take fewer steps. [`RegistryOverlap`] is what such an executor reported,
//! and the predicates below are the only code that reads it. Each is `true`
//! on the artifact boot, where the scheduler holds no [`RegistryOverlap`].

use engine_core::{ContextStepMode, ReadyBatch, StepOverlap};

use super::Scheduler;

/// What a model-registry executor reported about its overlap chains.
#[derive(Clone, Copy, Debug)]
pub struct RegistryOverlap {
    /// `ExecutorFacts::step_overlap`.
    pub step: StepOverlap,
    /// `ExecutorFacts::takes_prompt_continuations`.
    pub takes_prompt_continuations: bool,
}

impl RegistryOverlap {
    /// Whether an overlap loop can run on an executor that reports `step`:
    /// the plain chains do not serve an engine that speculates.
    #[must_use]
    pub fn runs(step: StepOverlap, speculates: bool) -> bool {
        match step {
            StepOverlap::Off => false,
            StepOverlap::Plain { .. } => !speculates,
            StepOverlap::ContextStepsOnly | StepOverlap::Spec { .. } => true,
        }
    }
}

impl Scheduler {
    /// Says the scheduler serves a model-registry executor, whose chains
    /// take what `overlap` reports. The driver sets it once at boot, and
    /// never on the artifact boot.
    pub fn set_registry_overlap(&mut self, overlap: RegistryOverlap) {
        self.registry_overlap = Some(overlap);
    }

    /// [`Self::set_registry_overlap`] with `step`, keeping whether prompts
    /// continue: by default they do without speculation.
    pub fn set_step_overlap(&mut self, step: StepOverlap) {
        self.registry_overlap_mut().step = step;
    }

    /// [`Self::set_registry_overlap`] with whether a continuing prompt may
    /// rejoin the next step while its chunk is in flight, keeping the step
    /// overlap: by default none.
    pub fn set_requeues_continuing_prompts(&mut self, requeues: bool) {
        self.registry_overlap_mut().takes_prompt_continuations = requeues;
    }

    fn registry_overlap_mut(&mut self) -> &mut RegistryOverlap {
        let takes_prompt_continuations = !self.config.speculation.enabled;
        self.registry_overlap.get_or_insert(RegistryOverlap {
            step: StepOverlap::Off,
            takes_prompt_continuations,
        })
    }

    fn registry(&self, takes: impl FnOnce(&RegistryOverlap) -> bool) -> bool {
        self.registry_overlap.as_ref().is_none_or(takes)
    }

    /// Whether a verify step launches behind the step in flight.
    pub(super) fn verify_steps_chain(&self) -> bool {
        self.registry(|r| r.step != StepOverlap::ContextStepsOnly)
    }

    /// Whether a mixed verify step rides the chain: wherever the engine
    /// schedules one.
    pub(super) fn mixed_verify_steps_chain(&self) -> bool {
        (self.registry_overlap.as_ref())
            .map_or(self.spec_caps.mixed_verify, |r| r.step.mixed_batches())
    }

    /// Whether a context step launches behind the step in flight, and a
    /// verify step behind it in turn.
    pub(super) fn context_steps_chain(&self) -> bool {
        self.registry(|r| {
            r.step != StepOverlap::ContextStepsOnly
                && r.step.context_steps() != ContextStepMode::Sync
        })
    }

    /// Whether the verify step behind a context step is fed the rows whose
    /// prompt that step finishes.
    pub(super) fn context_steps_feed_prompt_rows(&self) -> bool {
        self.registry(|r| {
            matches!(
                r.step.context_steps(),
                ContextStepMode::FeedsVerify | ContextStepMode::FeedsVerifyMixed
            )
        })
    }

    /// Whether the step behind a context step is fed its decode rows too.
    pub(super) fn context_steps_feed_decode_rows(&self) -> bool {
        self.registry(|r| r.step.context_steps() == ContextStepMode::FeedsVerifyMixed)
    }

    /// Whether a registry executor runs `batch` inside its launch: no chain
    /// feeds its rows or joins the rows whose prompt it finishes
    /// (`joins_prompts`). It leaves no device output to feed its rows from,
    /// so they wait for its commit. An artifact's chain launches every step.
    pub(super) fn registry_step_runs_synchronously(
        &self,
        batch: &ReadyBatch,
        joins_prompts: bool,
    ) -> bool {
        self.registry_overlap.is_some() && !(joins_prompts || self.feeds_rows_on_device(batch))
    }

    /// The batch the last construct built ran inside its launch although its
    /// rows were planned for a chain (the executor declined it): its rows
    /// wait for its commit, as those of a batch planned to run so do.
    pub fn note_launch_ran_synchronously(&mut self) {
        let _ = self.unchain_step_in_flight(true);
    }

    /// Whether a launched step takes its grammar masks through the gate.
    pub(super) fn masks_wait_at_the_gate(&self) -> bool {
        self.registry(|r| r.step.grammar_mask_gate())
    }

    /// [`Self::masks_wait_at_the_gate`], and why not when they do not, for
    /// the boot log.
    #[must_use]
    pub fn grammar_mask_gate_mode(&self) -> (bool, &'static str) {
        if self.masks_wait_at_the_gate() {
            (true, "on under overlap")
        } else {
            (false, "the executor cannot take masks after launch")
        }
    }

    /// Whether a prompt's next chunk launches behind its chunk in flight.
    pub(super) fn prompt_chunks_chain(&self) -> bool {
        self.registry(|r| r.takes_prompt_continuations)
    }
}
