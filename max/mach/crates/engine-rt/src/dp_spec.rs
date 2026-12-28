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
//! The host rules a data-parallel speculative step shares: the padding row
//! each replica's step grows by, and the real rows read back from a padded
//! step's outputs.

use engine_core::{ready_batch::DraftScoreRows, request::RequestId};
use engine_spec_step::SpecStepOutputs;

/// Replica `replica`'s padding row id. Warmup's synthetic ids start at
/// `u64::MAX - 1000`; the scheduler's count up from zero.
#[must_use]
pub fn pad_scratch_id(replica: usize) -> RequestId {
    RequestId(u64::MAX - 1 - u64::try_from(replica).expect("replica fits u64"))
}

/// The outputs of the real rows, which sit at `rows` of a padded step.
#[must_use]
pub fn real_spec_outputs(outputs: &SpecStepOutputs, rows: &[usize]) -> SpecStepOutputs {
    // The confidence outputs slice with the same rows the drafts do;
    // head-off (`None`) stays head-off.
    let confidence = |values: &Option<Box<DraftScoreRows>>| {
        values.as_ref().map(|rows_of| {
            Box::new(
                rows.iter()
                    .map(|&r| rows_of[r].clone())
                    .collect::<DraftScoreRows>(),
            )
        })
    };
    SpecStepOutputs {
        num_accepted: rows.iter().map(|&r| outputs.num_accepted[r]).collect(),
        next_tokens: rows.iter().map(|&r| outputs.next_tokens[r]).collect(),
        next_draft_tokens: rows
            .iter()
            .map(|&r| outputs.next_draft_tokens[r].clone())
            .collect(),
        next_draft_scores: confidence(&outputs.next_draft_scores),
        verify_lengths: outputs
            .verify_lengths
            .as_ref()
            .map(|lengths| rows.iter().map(|&r| lengths[r]).collect()),
        replayed_captured: outputs.replayed_captured,
    }
}
