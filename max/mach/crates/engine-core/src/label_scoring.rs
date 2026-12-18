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
//! Label scoring: a request that asks for the log-probabilities of a few
//! candidate tokens at the end of its prompt instead of generated text.
//!
//! The sampler scores the candidates from the last prompt position's logits
//! and publishes them here, before the request's stream completes, so the
//! service reads the outcome after the stream ends without racing the engine
//! loop (the same hand-off as [`KvExport`](crate::disagg::KvExport)).

use std::sync::OnceLock;

/// Why a scoring request has no scores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LabelScoringError {
    /// A candidate lies outside the sampleable vocabulary, where its
    /// log-probability is undefined (`lm_head` padding is not a token).
    CandidateOutOfVocab(i64),
    /// The row's logits cannot be normalized: a `NaN`, no finite maximum, a
    /// missing logits tensor or a buffer too short to reach the row.
    UnusableLogits,
}

impl std::fmt::Display for LabelScoringError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CandidateOutOfVocab(id) => {
                write!(
                    f,
                    "candidate token {id} is outside the sampleable vocabulary"
                )
            }
            Self::UnusableLogits => f.write_str("the last prompt position's logits are unusable"),
        }
    }
}

impl std::error::Error for LabelScoringError {}

/// A scoring request's candidate ids and its one-shot result slot.
#[derive(Debug)]
pub struct LabelScoring {
    token_ids: Box<[i64]>,
    result: OnceLock<Result<Vec<f32>, LabelScoringError>>,
}

impl LabelScoring {
    #[must_use]
    pub fn new(token_ids: Vec<i64>) -> Self {
        Self {
            token_ids: token_ids.into_boxed_slice(),
            result: OnceLock::new(),
        }
    }

    #[must_use]
    pub fn token_ids(&self) -> &[i64] {
        &self.token_ids
    }

    /// Records the outcome. Only the first call counts: a row can be scored
    /// again if its step is replayed, and the prompt scores the same.
    pub fn publish(&self, result: Result<Vec<f32>, LabelScoringError>) {
        let _ = self.result.set(result);
    }

    /// The published outcome, `None` until a step scored the row.
    #[must_use]
    pub fn result(&self) -> Option<&Result<Vec<f32>, LabelScoringError>> {
        self.result.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_outcome_wins() {
        let scoring = LabelScoring::new(vec![3, 5]);
        assert_eq!(scoring.token_ids(), [3, 5]);
        assert!(scoring.result().is_none());
        scoring.publish(Ok(vec![-0.5, -2.0]));
        scoring.publish(Err(LabelScoringError::UnusableLogits));
        assert_eq!(scoring.result(), Some(&Ok(vec![-0.5, -2.0])));
    }
}
