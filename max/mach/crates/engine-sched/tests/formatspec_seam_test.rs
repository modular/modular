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
//! The one thing the `FormatSpec` seam owes Mach: a session's filled mask is
//! already in the packed layout `SequenceInfo::token_mask` carries, so the
//! scheduler hands the words to a batch row without reshaping them.
//!
//! Runs on `formatspec-engine`'s reference backend: no grammar compiler. Whether
//! the runtime caches and version-gates a payload correctly is that crate's own
//! claim, tested there.

use std::sync::Arc;

use formatspec_engine::{GrammarRuntime, TokenId, TokenSeqBackend, VocabSize, token_seq_spec};

const VOCAB: VocabSize = VocabSize(64);
/// The grammar's two tokens, straddling a mask word boundary so the word
/// indexing is exercised rather than assumed.
const FIRST: u32 = 7;
const SECOND: u32 = 40;

fn runtime() -> GrammarRuntime {
    GrammarRuntime::new(Arc::new(TokenSeqBackend::new(VOCAB)))
}

/// Read `token`'s bit straight out of the packed words, the way a consumer of
/// `SequenceInfo::token_mask` does.
fn packed_allows(words: &[u32], token: u32) -> bool {
    (words[(token >> 5) as usize] >> (token & 31)) & 1 == 1
}

#[test]
fn an_admitted_session_drives_and_packs_its_mask() {
    let mut runtime = runtime();
    let mut session = runtime
        .admit(&token_seq_spec(&[FIRST, SECOND]))
        .expect("admits");

    session.fill();
    assert!(session.mask().is_allowed(TokenId(FIRST)));
    assert!(
        !session.mask().is_allowed(TokenId(SECOND)),
        "the second token is not yet reachable"
    );

    let words = session.mask().words();
    assert_eq!(words.len(), VOCAB.mask_words());
    assert!(packed_allows(words, FIRST));
    assert!(!packed_allows(words, SECOND));

    assert_eq!(session.try_consume_tokens(&[TokenId(FIRST)]), 1);
    session.fill();
    assert!(
        packed_allows(session.mask().words(), SECOND),
        "the sequence advanced"
    );
    assert!(session.error().is_none());
}
