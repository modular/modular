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
//! Cumulative counts of grammar (`FormatSpec`) outcomes and failures.

use engine_telemetry::metrics::{
    GrammarCompileFailureClass, GrammarFailurePosition, GrammarFailureStage, GrammarRequestOutcome,
    record_grammar_compile_failure, record_grammar_enforcement_failure, record_grammar_masked_rows,
    record_grammar_request_outcome,
};

const STAGES: usize = 4;
const POSITIONS: usize = 3;
const CLASSES: usize = 5;
const OUTCOMES: usize = 6;

const fn stage_ix(stage: GrammarFailureStage) -> usize {
    match stage {
        GrammarFailureStage::MaskCompute => 0,
        GrammarFailureStage::UnmaskedDispatch => 1,
        GrammarFailureStage::TokenRejected => 2,
        GrammarFailureStage::ConstraintCreate => 3,
    }
}

const fn position_ix(position: GrammarFailurePosition) -> usize {
    match position {
        GrammarFailurePosition::Eager => 0,
        GrammarFailurePosition::Speculative => 1,
        GrammarFailurePosition::None => 2,
    }
}

const fn class_ix(class: GrammarCompileFailureClass) -> usize {
    match class {
        GrammarCompileFailureClass::Uncompilable => 0,
        GrammarCompileFailureClass::TooLarge => 1,
        GrammarCompileFailureClass::Protocol => 2,
        GrammarCompileFailureClass::Internal => 3,
        GrammarCompileFailureClass::Timeout => 4,
    }
}

const fn outcome_ix(outcome: GrammarRequestOutcome) -> usize {
    match outcome {
        GrammarRequestOutcome::Satisfied => 0,
        GrammarRequestOutcome::Unsatisfied => 1,
        GrammarRequestOutcome::NeverEnforced => 2,
        GrammarRequestOutcome::Rejected => 3,
        GrammarRequestOutcome::EnforcementFailed => 4,
        GrammarRequestOutcome::Aborted => 5,
    }
}

/// The `record_*` methods bump the scheduler-local count and emit the matching
/// `max.grammar.*` counter together, so the test-observable mirror cannot
/// drift from the metric operators page on (the shape
/// [`TerminationCounters`](crate::terminations::TerminationCounters) uses).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GrammarCounters {
    outcomes: [u64; OUTCOMES],
    masked_rows: u64,
    enforcement: [[u64; POSITIONS]; STAGES],
    compile: [u64; CLASSES],
}

impl GrammarCounters {
    pub(crate) fn record_request_outcome(&mut self, outcome: GrammarRequestOutcome) {
        self.outcomes[outcome_ix(outcome)] += 1;
        record_grammar_request_outcome(outcome);
    }

    pub(crate) fn record_masked_rows(&mut self, rows: u64) {
        self.masked_rows += rows;
        record_grammar_masked_rows(rows);
    }

    pub(crate) fn record_enforcement_failure(
        &mut self,
        stage: GrammarFailureStage,
        position: GrammarFailurePosition,
    ) {
        self.enforcement[stage_ix(stage)][position_ix(position)] += 1;
        record_grammar_enforcement_failure(stage, position);
    }

    pub(crate) fn record_compile_failure(&mut self, class: GrammarCompileFailureClass) {
        self.compile[class_ix(class)] += 1;
        record_grammar_compile_failure(class);
    }

    #[must_use]
    pub const fn request_outcomes(&self, outcome: GrammarRequestOutcome) -> u64 {
        self.outcomes[outcome_ix(outcome)]
    }

    #[must_use]
    pub const fn masked_rows(&self) -> u64 {
        self.masked_rows
    }

    #[must_use]
    pub const fn enforcement_failures(
        &self,
        stage: GrammarFailureStage,
        position: GrammarFailurePosition,
    ) -> u64 {
        self.enforcement[stage_ix(stage)][position_ix(position)]
    }

    #[must_use]
    pub const fn compile_failures(&self, class: GrammarCompileFailureClass) -> u64 {
        self.compile[class_ix(class)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_stage_position_and_class_counts_independently() {
        let mut c = GrammarCounters::default();
        c.record_enforcement_failure(
            GrammarFailureStage::TokenRejected,
            GrammarFailurePosition::Speculative,
        );
        c.record_enforcement_failure(
            GrammarFailureStage::TokenRejected,
            GrammarFailurePosition::Speculative,
        );
        c.record_enforcement_failure(
            GrammarFailureStage::MaskCompute,
            GrammarFailurePosition::Eager,
        );
        c.record_compile_failure(GrammarCompileFailureClass::Timeout);
        c.record_request_outcome(GrammarRequestOutcome::Satisfied);
        c.record_request_outcome(GrammarRequestOutcome::Satisfied);
        c.record_request_outcome(GrammarRequestOutcome::NeverEnforced);
        c.record_masked_rows(7);

        assert_eq!(
            c.enforcement_failures(
                GrammarFailureStage::TokenRejected,
                GrammarFailurePosition::Speculative
            ),
            2
        );
        assert_eq!(
            c.enforcement_failures(
                GrammarFailureStage::TokenRejected,
                GrammarFailurePosition::Eager
            ),
            0,
            "the two positions of one stage are separate series"
        );
        assert_eq!(
            c.enforcement_failures(
                GrammarFailureStage::MaskCompute,
                GrammarFailurePosition::Eager
            ),
            1
        );
        assert_eq!(c.compile_failures(GrammarCompileFailureClass::Timeout), 1);
        assert_eq!(
            c.compile_failures(GrammarCompileFailureClass::Uncompilable),
            0
        );
        assert_eq!(c.request_outcomes(GrammarRequestOutcome::Satisfied), 2);
        assert_eq!(c.request_outcomes(GrammarRequestOutcome::NeverEnforced), 1);
        assert_eq!(c.request_outcomes(GrammarRequestOutcome::Unsatisfied), 0);
        assert_eq!(c.masked_rows(), 7);
    }
}
