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
//! Constants and helpers shared by the Kimi chat encoders.
//!
//! K2 and K2.5 share the Kimi BPE vocab and the same special-token ids
//! (K2.5 adds its own `<think>` markers on top). Tool-call *hashing* is
//! intentionally NOT shared: K2 always JSON-serializes string arguments while
//! K2.5 hashes the raw string, so each keeps its own `hash_tool_calls`
//! (reconciling the two is a separate follow-up).

use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value};
use tokenizer_core::Tokenizer;
#[cfg(test)]
use tokenizer_core::kimi_k2 as kimi_k2_mod;

use crate::engine::TextEncode;

// ---------------------------------------------------------------------------
// Kimi K2 wire types (request messages and tool calls)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Message {
    pub role: String,
    pub content: Option<String>,
    pub name: Option<String>,
    pub tool_calls: Option<Vec<ToolCallInput>>,
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolCallInput {
    pub id: Option<String>,
    pub function: FunctionCallInput,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FunctionCallInput {
    pub name: Option<String>,
    pub arguments: Option<Value>,
}

/// Why a K2-line encode fails. Nothing makes it: the reference templates
/// render every role, and a role they do not name as a system turn, so the
/// type is empty and a `Result` carrying it cannot be an error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeMessagesError {}

impl std::fmt::Display for EncodeMessagesError {
    fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {}
    }
}

impl std::error::Error for EncodeMessagesError {}

impl Message {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(content.into()),
            ..Self::default()
        }
    }
}

// ---------------------------------------------------------------------------
// Kimi special token IDs for direct emission. Single-sourced here (rather than
// redeclared per encoder) so K2 and K2.5 cannot drift. The values are pinned
// to the shipped `kimi_k2_special.json` by `special_token_ids_match_json`
// below, so a vocab update that drifts them fails tests instead of silently
// emitting the wrong framing tokens.
// ---------------------------------------------------------------------------
pub(crate) const IM_END_ID: u32 = 163586;
pub(crate) const IM_USER_ID: u32 = 163587;
pub(crate) const IM_ASSISTANT_ID: u32 = 163588;
pub(crate) const IM_SYSTEM_ID: u32 = 163594;
pub(crate) const TOOL_CALLS_SECTION_BEGIN_ID: u32 = 163595;
pub(crate) const TOOL_CALLS_SECTION_END_ID: u32 = 163596;
pub(crate) const TOOL_CALL_BEGIN_ID: u32 = 163597;
pub(crate) const TOOL_CALL_ARGUMENT_BEGIN_ID: u32 = 163598;
pub(crate) const TOOL_CALL_END_ID: u32 = 163599;
pub(crate) const IM_MIDDLE_ID: u32 = 163601;

// String forms of the above, plus the other special tokens `encode_content_into`
// recognizes in message content (matching HF's `allowed_special="all"`).
const IM_END: &str = "<|im_end|>";
const IM_USER: &str = "<|im_user|>";
const IM_ASSISTANT: &str = "<|im_assistant|>";
const IM_SYSTEM: &str = "<|im_system|>";
const IM_MIDDLE: &str = "<|im_middle|>";
const TOOL_CALLS_SECTION_BEGIN: &str = "<|tool_calls_section_begin|>";
const TOOL_CALLS_SECTION_END: &str = "<|tool_calls_section_end|>";
const TOOL_CALL_BEGIN: &str = "<|tool_call_begin|>";
const TOOL_CALL_ARGUMENT_BEGIN: &str = "<|tool_call_argument_begin|>";
const TOOL_CALL_END: &str = "<|tool_call_end|>";

const SPECIAL_TOKEN_TABLE: &[(&str, u32)] = &[
    (TOOL_CALLS_SECTION_BEGIN, TOOL_CALLS_SECTION_BEGIN_ID),
    (TOOL_CALLS_SECTION_END, TOOL_CALLS_SECTION_END_ID),
    (TOOL_CALL_ARGUMENT_BEGIN, TOOL_CALL_ARGUMENT_BEGIN_ID),
    (TOOL_CALL_BEGIN, TOOL_CALL_BEGIN_ID),
    (TOOL_CALL_END, TOOL_CALL_END_ID),
    (IM_ASSISTANT, IM_ASSISTANT_ID),
    (IM_SYSTEM, IM_SYSTEM_ID),
    (IM_MIDDLE, IM_MIDDLE_ID),
    (IM_USER, IM_USER_ID),
    (IM_END, IM_END_ID),
    ("<|start_header_id|>", 163590),
    ("<|end_header_id|>", 163591),
    ("<|media_content|>", 163603),
    ("<|media_begin|>", 163602),
    ("<|media_end|>", 163604),
    ("<|media_pad|>", 163605),
    ("</think>", 163607),
    ("<think>", 163606),
    ("[BOS]", 163584),
    ("[EOS]", 163585),
    ("[EOT]", 163593),
    ("[UNK]", 163838),
    ("[PAD]", 163839),
];

/// Encode text content while recognizing Kimi K2 special token strings,
/// matching HuggingFace's `allowed_special="all"` behavior. Finds special
/// token occurrences, emits their IDs directly, and encodes everything
/// between them as regular text with `encode_text_only_into`.
pub(crate) fn encode_content_into(text: &str, tokenizer: &Tokenizer, tokens: &mut Vec<u32>) {
    let mut last = 0;
    let bytes = text.as_bytes();
    let mut pos = 0;

    while pos < bytes.len() {
        if (bytes[pos] == b'<' || bytes[pos] == b'[')
            && let Some(&(pattern, id)) = SPECIAL_TOKEN_TABLE
                .iter()
                .find(|&&(p, _)| text[pos..].starts_with(p))
        {
            if pos > last {
                tokenizer.encode_text_only_into(&text[last..pos], tokens);
            }
            tokens.push(id);
            pos += pattern.len();
            last = pos;
            continue;
        }
        pos += 1;
    }

    if last < bytes.len() {
        tokenizer.encode_text_only_into(&text[last..], tokens);
    }
}

/// Canonical JSON for a tool-definition array: keys deep-sorted (via
/// [`deep_sort_dict`]), so the same tools serialize identically for cache-key
/// hashing regardless of field order, and spelled as the reference's
/// `tojson(separators=(',', ':'))` spells them. `serde_json::to_string` would
/// keep its own float spelling (`1e-7`, not `1e-07`), and under
/// `arbitrary_precision` the request's literal (`1e+3`, `3.10`).
pub(crate) fn tools_to_canonical_json(tools: &[Value]) -> String {
    let sorted = deep_sort_dict(&Value::Array(tools.to_vec()));
    crate::universal::json_dumps(&sorted, ",", ":")
}

/// `tokenization_kimi.py::deep_sort_dict`: recursively key-sort every object, so two
/// callers who send the same tool schema with different key order land on the same
/// prefix. `apply_chat_template` runs this over `tools` before anything renders them.
pub(crate) fn deep_sort_dict(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = JsonMap::with_capacity(map.len());
            for key in keys {
                out.insert(key.clone(), deep_sort_dict(&map[key]));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(deep_sort_dict).collect()),
        other => other.clone(),
    }
}

// tokenization_kimi.py chunks before BPE: TIKTOKEN_MAX_ENCODE_CHARS bounds a
// window, MAX_NO_WHITESPACES_CHARS bounds a same-class run inside it.
const MAX_ENCODE_CHARS: usize = 400_000;
const MAX_RUN_CHARS: usize = 25_000;

/// Encode plain text the way Kimi's `tokenization_kimi.py` does: slice the input
/// into 400_000-char windows, split any run of more than 25_000 consecutive
/// whitespace (or non-whitespace) chars inside a window, then BPE-encode each
/// piece independently and concatenate. HF (and therefore MAX Serve) tokenize
/// long inputs this way, so reproducing the split is required for parity above
/// the limit. Inputs below it yield one piece, so the result equals
/// `tok.encode(text, None)`.
pub(crate) fn encode_text_chunked(tok: &Tokenizer, text: &str) -> Vec<u32> {
    // A single piece: hand back the encoder's own vector rather than copying it.
    if text.len() <= MAX_RUN_CHARS {
        return tok.encode(text, None);
    }
    let mut out = Vec::with_capacity(text.len() / 3);
    for_each_chunk(text, |piece| out.extend(tok.encode(piece, None)));
    out
}

/// [`encode_text_chunked`]'s counterpart for chat *content*: the same chunking,
/// but each piece encodes with specials disallowed and appends to `out`. K3's
/// XTML bodies and attribute values come through here, because
/// `tokenization_kimi.py::_encode_chat_segments` runs every segment through the
/// same `_encode_text_piece` the text path uses, so an oversized tool result has
/// to split at the same places.
pub(crate) fn encode_content_chunked_into(tok: &Tokenizer, text: &str, out: &mut Vec<u32>) {
    for_each_chunk(text, |piece| tok.encode_text_into(piece, out));
}

/// Visit `text` in the pieces `_encode_text_piece` BPE-encodes independently.
fn for_each_chunk(text: &str, mut f: impl FnMut(&str)) {
    // A byte length at or under the run limit cannot reach either threshold
    // (char count <= byte count), so the common case skips the scan entirely.
    if text.len() <= MAX_RUN_CHARS {
        f(text);
        return;
    }
    for window in char_windows(text, MAX_ENCODE_CHARS) {
        for piece in split_runs(window, MAX_RUN_CHARS) {
            f(piece);
        }
    }
}

/// Slice `text` into byte-slices of at most `max_chars` Unicode scalars each,
/// matching Python's `range(0, len(text), max_chars)` windowing.
fn char_windows(text: &str, max_chars: usize) -> Vec<&str> {
    let mut windows = Vec::new();
    let mut start = 0;
    let mut count = 0;
    for (idx, _) in text.char_indices() {
        if count == max_chars {
            windows.push(&text[start..idx]);
            start = idx;
            count = 0;
        }
        count += 1;
    }
    windows.push(&text[start..]);
    windows
}

/// Port of `tokenization_kimi.py::_split_whitespaces_or_nonwhitespaces`: split
/// `s` so no piece holds more than `max_run` consecutive whitespace or
/// non-whitespace chars.
fn split_runs(s: &str, max_run: usize) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut slice_start = 0;
    let mut run = 0usize;
    let mut run_is_space = s.chars().next().is_some_and(char::is_whitespace);
    for (idx, ch) in s.char_indices() {
        let is_space = ch.is_whitespace();
        if run_is_space != is_space {
            run = 1;
            run_is_space = is_space;
        } else {
            run += 1;
            if run > max_run {
                pieces.push(&s[slice_start..idx]);
                slice_start = idx;
                run = 1;
            }
        }
    }
    pieces.push(&s[slice_start..]);
    pieces
}

/// Materialize a raw message's tool calls into owned `ToolCallInput`s, or
/// `None` when there are none. Only tool-call-bearing messages allocate here;
/// the rest of the message stays borrowed for the cache-hit fast path.
pub(crate) fn raw_tool_calls_to_owned(
    m: &crate::raw::RawMessage<'_>,
) -> Option<Vec<ToolCallInput>> {
    if m.tool_calls.is_empty() {
        return None;
    }
    Some(
        m.tool_calls
            .iter()
            .map(|tc| ToolCallInput {
                id: tc.id.map(str::to_string),
                function: FunctionCallInput {
                    name: tc.name.map(str::to_string),
                    arguments: tc.args.map(|s| Value::String(s.to_string())),
                },
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_windows_split_on_scalar_count_not_bytes() {
        // 'é' is two bytes; windows must cut on scalar count, not byte offset.
        assert_eq!(char_windows("abcdé", 2), vec!["ab", "cd", "é"]);
        assert_eq!(char_windows("abcdé", 10), vec!["abcdé"]);
        assert_eq!(char_windows("", 3), vec![""]);
    }

    #[test]
    fn split_runs_breaks_overlong_same_class_runs() {
        // Mirrors tokenization_kimi.py: a same-class run longer than the limit
        // is cut; a class transition resets the counter.
        assert_eq!(
            split_runs("aaaaa   bbbbb", 3),
            vec!["aaa", "aa   bbb", "bb"]
        );
        // No run exceeds the limit -> single piece.
        assert_eq!(split_runs("ab cd ef", 3), vec!["ab cd ef"]);
    }

    #[test]
    fn chunked_equals_plain_encode_below_limit() {
        let tok = kimi_k2_mod();
        for s in ["", "hello world", "你好，世界！ test 123\n\ttabs"] {
            assert_eq!(
                encode_text_chunked(tok, s),
                tok.encode(s, None),
                "input {s:?}"
            );
        }
    }

    #[test]
    fn chunked_splits_above_window_like_hf() {
        let tok = kimi_k2_mod();
        // Just over one 400k-char window, with no >25k same-class run, so only
        // the window split fires. The result must equal encoding each window
        // slice separately (HF's chunking), which can differ from a whole-text
        // encode at the boundary.
        let s = "word ".repeat(80_001); // 400_005 chars
        assert_eq!(char_windows(&s, MAX_ENCODE_CHARS).len(), 2);
        let mut expected = Vec::new();
        for w in char_windows(&s, MAX_ENCODE_CHARS) {
            expected.extend(tok.encode(w, None));
        }
        assert_eq!(encode_text_chunked(tok, &s), expected);
    }

    #[test]
    fn special_token_ids_match_json() {
        // A vocab update that renumbers a framing token should fail here, not
        // silently emit the wrong id into encoded prompts. Checked against the
        // runtime special-token map `kimi_k2()` builds from
        // `kimi_k2_special.json`, rather than re-parsing the file, so this
        // pins the ids production actually uses.
        let specials = kimi_k2_mod()
            .special_tokens()
            .expect("kimi_k2 has special tokens");
        for (name, id) in [
            ("<|im_end|>", IM_END_ID),
            ("<|im_user|>", IM_USER_ID),
            ("<|im_assistant|>", IM_ASSISTANT_ID),
            ("<|im_system|>", IM_SYSTEM_ID),
            ("<|im_middle|>", IM_MIDDLE_ID),
            ("<|tool_calls_section_begin|>", TOOL_CALLS_SECTION_BEGIN_ID),
            ("<|tool_calls_section_end|>", TOOL_CALLS_SECTION_END_ID),
            ("<|tool_call_begin|>", TOOL_CALL_BEGIN_ID),
            ("<|tool_call_argument_begin|>", TOOL_CALL_ARGUMENT_BEGIN_ID),
            ("<|tool_call_end|>", TOOL_CALL_END_ID),
        ] {
            assert_eq!(
                specials.get(name).copied(),
                Some(id),
                "constant for {name} drifted from kimi_k2's special tokens"
            );
        }
    }
}
