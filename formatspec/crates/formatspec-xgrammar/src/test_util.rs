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

//! The byte-level vocabulary this crate's own tests compile against, shared with
//! the crates that drive the backend from outside. A fixture spelling a JSON
//! document needs a vocabulary whose ids *are* its bytes; rebuilding one per test
//! crate is how two of them come to disagree about which id is the stop token.

use formatspec_wire::{TokenId, VocabInfo, VocabSize};

/// The token that opens a tool call.
pub const TOOL_OPEN: u32 = 256;
/// The token that closes a tool call.
pub const TOOL_CLOSE: u32 = 257;
/// The token a folded schema swaps for a string value's quotes.
pub const STRING_DELIM: u32 = 258;
/// The stop token. Its surface is empty, so it spells no byte a grammar needs.
pub const STOP: TokenId = TokenId(259);

/// Every byte as its own token, then the structural markers above the byte range
/// so no marker id shadows a byte a grammar needs.
#[must_use]
pub fn byte_vocab() -> VocabInfo {
    let mut encoded: Vec<Vec<u8>> = (0u16..256).map(|byte| vec![byte as u8]).collect();
    encoded.push(b"<|tool_call>".to_vec());
    encoded.push(b"<tool_call|>".to_vec());
    encoded.push("<|\"|>".as_bytes().to_vec());
    encoded.push(Vec::new());
    VocabInfo {
        vocab_size: VocabSize(u32::try_from(encoded.len()).expect("small vocab")),
        encoded_vocab: encoded,
        eos_token_ids: vec![STOP],
        specials: Vec::new(),
    }
}

/// The id [`byte_vocab`] gives `byte`, which is `byte`'s own value.
#[must_use]
pub fn token_of(byte: u8) -> TokenId {
    TokenId(u32::from(byte))
}
