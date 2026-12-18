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

//! A dependency-free reference backend enforcing a fixed token sequence carried
//! as a StructuralTag whose `format` is a `sequence` of `token` nodes. It exists
//! to exercise the [`GrammarBackend`]/[`Matcher`]/[`TokenMask`] boundary without
//! xgrammar and to anchor the contract tests; it is not a production engine.

use formatspec_wire::{Gate, GrammarPayload, StructuralTag, TokenId, VocabSize};
use serde_json::Value;

use crate::{
    backend::{Accepted, GrammarBackend, Matcher, MatcherStatus},
    error::GrammarError,
    mask::TokenMask,
    wire_decode::XGRAMMAR_SCHEMA_VERSION,
};

/// Build the token-sequence payload this backend (and the contract tests) use:
/// a StructuralTag whose `format` is a `sequence` of `token` nodes.
#[must_use]
pub fn token_seq_spec(ids: &[u32]) -> GrammarPayload {
    let elements: Vec<Value> = ids
        .iter()
        .map(|&token| serde_json::json!({"type": "token", "token": token}))
        .collect();
    let document = serde_json::json!({
        "type": "structural_tag",
        "format": {"type": "sequence", "elements": elements},
    });
    GrammarPayload::Xgrammar {
        schema_version: XGRAMMAR_SCHEMA_VERSION,
        tag: StructuralTag::from_value(&document),
        gate: Gate::default(),
    }
}

/// A backend over a fixed vocab. Compiles only a token-sequence StructuralTag
/// (a `sequence` of `token` nodes); every other document is unsupported.
pub struct TokenSeqBackend {
    vocab_size: VocabSize,
}

impl TokenSeqBackend {
    #[must_use]
    pub fn new(vocab_size: VocabSize) -> Self {
        Self { vocab_size }
    }
}

/// Extract the token ids from a token-seq StructuralTag, rejecting anything this
/// toy backend does not understand.
fn token_sequence(tag_json: &str) -> Result<Vec<TokenId>, GrammarError> {
    let unsupported = |reason: String| GrammarError::Unsupported {
        backend: "token-seq",
        reason,
    };
    let doc: Value = serde_json::from_str(tag_json)
        .map_err(|e| unsupported(format!("invalid structural tag: {e}")))?;
    let format = &doc["format"];
    let elements = match format.get("type").and_then(Value::as_str) {
        Some("sequence") => format
            .get("elements")
            .and_then(Value::as_array)
            .ok_or_else(|| unsupported("sequence without elements".into()))?,
        other => {
            return Err(unsupported(format!(
                "reference backend only handles token sequences, got {other:?}"
            )));
        }
    };
    elements.iter().map(token_of).collect()
}

/// Read a `{"type":"token","token":id}` node's id.
fn token_of(node: &Value) -> Result<TokenId, GrammarError> {
    match (
        node.get("type").and_then(Value::as_str),
        node.get("token").and_then(Value::as_u64),
    ) {
        (Some("token"), Some(id)) => Ok(TokenId(id as u32)),
        _ => Err(GrammarError::Unsupported {
            backend: "token-seq",
            reason: format!("reference backend only handles token nodes, got {node}"),
        }),
    }
}

impl GrammarBackend for TokenSeqBackend {
    fn compile(&self, payload: &GrammarPayload) -> Result<Box<dyn Matcher>, GrammarError> {
        match payload {
            GrammarPayload::Xgrammar { tag, .. } => {
                let expected = token_sequence(tag.as_json())?;
                Ok(Box::new(TokenSeqMatcher { expected, pos: 0 }))
            }
        }
    }

    fn allocate_mask(&self) -> TokenMask {
        TokenMask::new_disallow_all(self.vocab_size)
    }
}

struct TokenSeqMatcher {
    expected: Vec<TokenId>,
    pos: usize,
}

impl TokenSeqMatcher {
    fn terminated(&self) -> bool {
        self.pos >= self.expected.len()
    }
}

impl Matcher for TokenSeqMatcher {
    fn supports_rollback(&self) -> bool {
        true
    }

    fn fill_mask(&mut self, mask: &mut TokenMask) -> MatcherStatus {
        mask.clear_to_disallow_all();
        if let Some(&next) = self.expected.get(self.pos) {
            mask.set_allowed(next);
        }
        MatcherStatus {
            terminated: self.terminated(),
        }
    }

    fn accept_token(&mut self, token: TokenId) -> Result<Accepted, GrammarError> {
        match self.expected.get(self.pos) {
            Some(&exp) if exp == token => {
                self.pos += 1;
                Ok(Accepted::Advanced(MatcherStatus {
                    terminated: self.terminated(),
                }))
            }
            // This backend reads a fixed sequence, so it has no way to fail to
            // decide: every token it does not expect is a refusal.
            _ => Ok(Accepted::Refused),
        }
    }

    fn rollback(&mut self, n: usize) -> Result<MatcherStatus, GrammarError> {
        if n > self.pos {
            return Err(GrammarError::Matcher("rollback past origin".into()));
        }
        self.pos -= n;
        Ok(MatcherStatus {
            terminated: self.terminated(),
        })
    }

    fn is_complete_without_stop_token(&mut self) -> Result<bool, GrammarError> {
        Ok(self.terminated())
    }

    fn accepted_prefix_len(&mut self, tokens: &[TokenId]) -> usize {
        tokens
            .iter()
            .enumerate()
            .take_while(|&(i, t)| self.expected.get(self.pos + i) == Some(t))
            .count()
    }

    fn fork(&mut self) -> Option<Box<dyn Matcher>> {
        Some(Box::new(TokenSeqMatcher {
            expected: self.expected.clone(),
            pos: self.pos,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compile(backend: &TokenSeqBackend, ids: &[u32]) -> Box<dyn Matcher> {
        backend.compile(&token_seq_spec(ids)).unwrap()
    }

    #[test]
    fn seam_drives_through_the_contract() {
        let backend = TokenSeqBackend::new(VocabSize(8));
        let mut m = compile(&backend, &[1, 2, 3]);
        let mut mask = backend.allocate_mask();

        let out = m.fill_mask(&mut mask);
        assert!(!out.terminated);
        assert!(mask.is_allowed(TokenId(1)) && !mask.is_allowed(TokenId(2)));

        // A spec-decode probe does not commit.
        assert_eq!(m.accepted_prefix_len(&[TokenId(1), TokenId(2)]), 2);

        let advance = |m: &mut Box<dyn Matcher>, id| {
            m.accept_token(TokenId(id))
                .expect("this backend cannot fail to decide")
                .status()
                .expect("the token is the expected one")
                .terminated
        };
        assert!(!advance(&mut m, 1));
        assert!(!advance(&mut m, 2));
        assert!(advance(&mut m, 3));

        // Rollback re-opens the last position.
        assert!(!m.rollback(1).unwrap().terminated);
        assert!(m.accept_token(TokenId(3)).unwrap().is_advanced());

        // A wrong token is refused, which is an answer rather than a failure.
        m.rollback(1).unwrap();
        assert_eq!(m.accept_token(TokenId(7)).unwrap(), Accepted::Refused);
    }

    #[test]
    fn fork_is_independent_of_the_committed_matcher() {
        let backend = TokenSeqBackend::new(VocabSize(8));
        let mut m = compile(&backend, &[1, 2]);
        let mut forked = m.fork().expect("token-seq forks");
        // Walking the fork does not advance the original.
        forked.accept_token(TokenId(1)).unwrap();
        assert_eq!(m.accepted_prefix_len(&[TokenId(1)]), 1);
        assert_eq!(forked.accepted_prefix_len(&[TokenId(2)]), 1);
    }

    #[test]
    fn non_token_sequence_is_unsupported() {
        // A bare json_schema StructuralTag is not a token sequence, so the
        // reference backend rejects it rather than compiling something wrong.
        let document = serde_json::json!({
            "type": "structural_tag",
            "format": {"type": "json_schema", "json_schema": {"type": "object"}},
        });
        let payload = GrammarPayload::Xgrammar {
            schema_version: XGRAMMAR_SCHEMA_VERSION,
            tag: StructuralTag::from_value(&document),
            gate: Gate::default(),
        };
        assert!(matches!(
            TokenSeqBackend::new(VocabSize(8)).compile(&payload),
            Err(GrammarError::Unsupported { .. })
        ));
    }
}
