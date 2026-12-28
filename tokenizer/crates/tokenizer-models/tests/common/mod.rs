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
//! What the sweeps in `hf_differential` and `kimi_differential` both need.
//!
//! Here rather than in `tokenizer-testdata` because `unicode-normalization` is deliberately
//! a dev-dependency of this crate: it enumerates what a bump would break without reaching
//! anything shipped.

use tokenizer_models::{
    dispatch::FamilyTokenizer,
    raw::{RawContent, RawMessage, RawToolCall},
};
use tokenizer_testdata::chat_shapes::Msg;

pub fn to_raw(messages: &[Msg]) -> Vec<RawMessage<'_>> {
    messages
        .iter()
        .map(|m| RawMessage {
            role: m.role.as_str(),
            content: m.content.as_deref().map(RawContent::Text),
            name: m.name.as_deref(),
            reasoning_content: m.reasoning_content.as_deref(),
            tool_call_id: m.tool_call_id.as_deref(),
            tool_calls: m
                .tool_calls
                .iter()
                .map(|c| RawToolCall {
                    id: c.id.as_deref(),
                    name: c.name.as_deref(),
                    args: c.args.as_deref(),
                })
                .collect(),
        })
        .collect()
}

/// A couple of the family's own markers, so the special-literal shape carries something it
/// actually recognizes rather than another family's spellings.
pub fn special_literals(native: &FamilyTokenizer) -> Vec<String> {
    let mut names: Vec<String> = native
        .special_token_ids()
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();
    names.sort_unstable();
    names.truncate(2);
    names
}

/// Every two-character canonical decomposition, one case each, so the return is also the
/// caller's compared count. Pinned to a literal rather than read off the loop, which would
/// make it unfalsifiable.
pub fn for_each_canonical_pair(mut f: impl FnMut(&str)) -> usize {
    let mut pairs = 0usize;
    let mut decomposed = String::with_capacity(8);
    for cp in 0..0x11_0000u32 {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        decomposed.clear();
        unicode_normalization::char::decompose_canonical(c, |d| decomposed.push(d));
        if decomposed.chars().count() != 2 {
            continue;
        }
        pairs += 1;
        f(&decomposed);
    }
    assert_eq!(pairs, 1194, "canonical composition table size changed");
    pairs
}

/// Every character with a nonzero combining class, once on each side of U+0301, so the
/// caller's compared count is twice the return. U+0301 partners them because a mark the
/// older tables never heard of has combining class 0 there, a starter never reordered,
/// while its own class 230 is stable in both.
pub fn for_each_combining_mark(mut f: impl FnMut(&str)) -> usize {
    let mut marks = 0usize;
    for cp in 0..0x11_0000u32 {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        if unicode_normalization::char::canonical_combining_class(c) == 0 {
            continue;
        }
        marks += 1;
        f(&format!("a\u{301}{c}"));
        f(&format!("a{c}\u{301}"));
    }
    assert_eq!(marks, 1002, "nonzero combining-class table size changed");
    marks
}
