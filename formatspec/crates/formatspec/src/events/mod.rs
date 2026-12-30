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

//! The parser I/O vocabulary: the [`Piece`] stream a parser consumes and the
//! semantic [`Event`] stream it emits.
//!
//! A parser is a pure function of an ordered, append-only piece stream
//! (incremental detokenizer output in final left-to-right order). Prefix
//! revision is out of scope: the OpenAI SSE delta protocol cannot express a
//! retraction.
//!
//! Parsers emit a backend-neutral [`Event`] stream; the OpenAI/Anthropic SSE
//! layer is a thin renderer over it.

use formatspec_wire::{CallIndex, TokenId};
use serde::{Deserialize, Serialize};

pub mod testing;

/// One unit of incremental detokenizer output, in arrival order.
///
/// A host builds these in-process from its detokenizer's output; no `Piece` is
/// ever serialized, so this type has no wire shape to keep stable. [`Event`] is
/// the direction that does cross.
///
/// `#[non_exhaustive]`: a new piece kind stays additive for downstream matches.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Piece {
    /// A special marker delivered as a token id (decodes to empty text).
    Special { id: TokenId },
    /// A decoded text fragment: content, args, or a text-form marker that may be
    /// split across adjacent `Text` pieces.
    Text { text: String },
}

/// The backend-neutral semantic event a parser emits.
///
/// A host decodes `Vec<Event>` as internally-tagged JSON keyed by the `type`
/// discriminator (snake_case variant name) with each variant's fields flattened
/// alongside it. A snapshot test pins the exact bytes, so a rename or field
/// reshape fails there rather than silently mis-decoding on the other side of
/// an FFI.
///
/// Arguments stream as text deltas: JSON codecs emit JSON fragments; an atomic
/// codec emits one delta carrying the full normalized args before `end`.
///
/// `#[non_exhaustive]`: a host may see an event a newer core emits, so a new
/// variant is an additive wire change and downstream matches carry a catch-all.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum Event {
    /// A chunk of assistant `content`.
    ContentDelta { text: String },
    /// The reasoning channel opens; the following
    /// [`ReasoningDelta`](Event::ReasoningDelta)s carry its content.
    ReasoningStart,
    /// A chunk of `reasoning_content`.
    ReasoningDelta { text: String },
    /// The reasoning channel closes.
    ReasoningEnd,
    /// A tool call opens at `index`; its name and args arrive in later events
    /// keyed by the same `index`.
    ToolCallStart { index: CallIndex },
    /// The function `name` for the call at `index`.
    ToolCallName { index: CallIndex, name: String },
    /// A chunk of the JSON arguments for the call at `index`.
    ToolCallArgsDelta { index: CallIndex, text: String },
    /// The call at `index` closes. `partial` is true when it did not close
    /// cleanly: its end marker never arrived (the stream ended, or a second call
    /// opened first), or its body could not be fully recovered.
    ToolCallEnd {
        index: CallIndex,
        #[serde(default)]
        partial: bool,
    },
}

/// A streaming, incremental output parser for one model format. `push` is
/// called once per piece; `finish` flushes end-of-stream state and consumes the
/// parser, so a post-finish push cannot compile. Object-safe via `Box<Self>`.
pub trait StreamingParser: Send {
    fn push(&mut self, piece: &Piece) -> Vec<Event>;
    fn finish(self: Box<Self>) -> Vec<Event>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_wire_contract_is_stable() {
        let cases: &[(Event, &str)] = &[
            (
                Event::ContentDelta { text: "hi".into() },
                r#"{"type":"content_delta","text":"hi"}"#,
            ),
            (Event::ReasoningStart, r#"{"type":"reasoning_start"}"#),
            (
                Event::ReasoningDelta { text: "why".into() },
                r#"{"type":"reasoning_delta","text":"why"}"#,
            ),
            (Event::ReasoningEnd, r#"{"type":"reasoning_end"}"#),
            (
                Event::ToolCallStart {
                    index: CallIndex(0),
                },
                r#"{"type":"tool_call_start","index":0}"#,
            ),
            (
                Event::ToolCallName {
                    index: CallIndex(1),
                    name: "f".into(),
                },
                r#"{"type":"tool_call_name","index":1,"name":"f"}"#,
            ),
            (
                Event::ToolCallArgsDelta {
                    index: CallIndex(2),
                    text: "{}".into(),
                },
                r#"{"type":"tool_call_args_delta","index":2,"text":"{}"}"#,
            ),
            (
                Event::ToolCallEnd {
                    index: CallIndex(3),
                    partial: true,
                },
                r#"{"type":"tool_call_end","index":3,"partial":true}"#,
            ),
        ];
        for (event, wire) in cases {
            let got = serde_json::to_string(event).expect("serialize");
            assert_eq!(&got, wire, "wire shape changed for {event:?}");
            let back: Event = serde_json::from_str(wire).expect("deserialize");
            assert_eq!(&back, event, "round-trip changed {event:?}");
        }
    }

    #[test]
    fn tool_call_end_partial_defaults_false() {
        let e: Event =
            serde_json::from_str(r#"{"type":"tool_call_end","index":0}"#).expect("deserialize");
        assert_eq!(
            e,
            Event::ToolCallEnd {
                index: CallIndex(0),
                partial: false,
            }
        );
    }
}
