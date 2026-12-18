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

//! The id-span envelope walker: recovers id-delimited tool calls atomically at
//! the closing id.
//!
//! A call spans `begin … end` id markers. Text pieces between them accumulate
//! into the call body; the closing id triggers recovery: the function name via
//! [`NameCodec::recover`](crate::envelope::NameCodec::recover), the body via
//! [`crate::value::decode`], and the args emitted as one delta at the close.
//! The other two [`Envelope`](crate::envelope::Envelope) topologies have
//! walkers of their own, which [`parser_for`](super::parser_for) selects.

use formatspec_wire::CallIndex;
use serde_json::Value;

use super::calls::{CallStream, Literals, ReplayRule};
use crate::{
    envelope::{IdSpanCall, IdSpanEnvelope},
    events::{Event, Piece, StreamingParser},
    plan::ParserSeed,
    spec::{ArgumentSyntax, GlmXmlDialect, Marker, Section, ValueSeam},
    value::{STRING_DELIM_SENTINEL, decode, decode_glm_xml, decode_json_frame},
};

/// Walks the id-span topology: one open/close id pair per call, name and body
/// recovered atomically at the close.
pub struct EnvelopeWalker {
    call: IdSpanCall,
    /// String-delimiter id substituted with a sentinel inside a call body.
    string_delim: Option<Marker>,
    syntax: ArgumentSyntax,
    dialect: GlmXmlDialect,
    /// The section that wraps a turn's calls. Its markers are structure even
    /// where the vocabulary does not mark them special.
    section: Option<Section>,
    /// Per-tool schemas, the `glm_xml` reader's coercion source.
    argument_schemas: std::collections::BTreeMap<String, Value>,
    literals: Literals,
    /// Carries the schema-alternative lock, armed for `glm_xml` alone: its
    /// markers are plain tokens, so a `response_format` answer can spell one
    /// inside a JSON string and a marker id inside it is data, not a phantom
    /// call. The other id-span surfaces carry special marker tokens, and stay
    /// on main's rule that the lock is never armed here.
    calls: CallStream,
    in_call: bool,
    /// Text before the separator.
    head: String,
    /// Text after the separator.
    tail: String,
    seen_sep: bool,
    /// Whether the layout closes each call with its own end marker, or ends
    /// the turn at it: an end that is also the turn terminator cannot close
    /// a call mid-turn, so the next call's begin delimits the call in flight.
    per_call_close: bool,
    /// The declared tool names under an `echoes_name` layout. The walker holds
    /// back only these names from content. Empty for other layouts and for a
    /// request without tools.
    names: Vec<String>,
    /// The end of the content that is still a prefix of one of `names`. It
    /// can be the bare name before a call's `begin`, so the walker holds it
    /// back until the next text or a marker shows that it is not. Outside a
    /// header, it is never longer than the longest declared name.
    held: String,
    /// Whether `held` is a call's header: the text after a message opener,
    /// before the next special id. Every other message starts with a special
    /// id, so the walker holds a header whole, declared name or not, and drops
    /// it when the call begins or the stream ends.
    in_header: bool,
    /// Whether a `hy_v4` stream has opened a section or a call: from there on,
    /// as in vLLM's `hy_v4`, text outside a call is not content. Set too once
    /// a reasoning close ends a call that no marker closes, under the replay
    /// rule: what follows it is the reasoning's tail.
    drops_text: bool,
}

impl EnvelopeWalker {
    #[must_use]
    pub(super) fn new(
        envelope: IdSpanEnvelope,
        syntax: ArgumentSyntax,
        dialect: GlmXmlDialect,
        literals: Literals,
        seed: &ParserSeed,
        replay: Option<ReplayRule>,
    ) -> Self {
        Self {
            call: envelope.call,
            string_delim: envelope.string_delim,
            per_call_close: envelope.per_call_close,
            syntax,
            dialect,
            section: envelope.section,
            argument_schemas: seed
                .argument_schemas()
                .iter()
                .map(|(name, schema)| (name.clone(), schema.clone()))
                .collect(),
            literals,
            // A replay after a second reasoning close is dropped (AGENT-923).
            calls: CallStream::new(
                seed.schema_alternative() && matches!(syntax, ArgumentSyntax::GlmXml),
            )
            .dropping_replays(replay),
            in_call: false,
            head: String::new(),
            tail: String::new(),
            seen_sep: false,
            names: seed.echoed_names().iter().cloned().collect(),
            held: String::new(),
            in_header: seed.prompt_opens_message(),
            drops_text: false,
        }
    }

    /// The longest suffix of `held` that is a prefix of a declared name.
    fn candidate_name_len(&self) -> usize {
        self.names
            .iter()
            .filter_map(|name| {
                (1..=name.len().min(self.held.len()))
                    .rev()
                    .find(|&len| name.is_char_boundary(len) && self.held.ends_with(&name[..len]))
            })
            .max()
            .unwrap_or(0)
    }

    /// Releases the held text as content, because no call followed it.
    fn release_held(&mut self, out: &mut Vec<Event>) {
        self.in_header = false;
        let text = std::mem::take(&mut self.held);
        self.emit_content(text, out);
    }

    fn emit_content(&mut self, text: String, out: &mut Vec<Event>) {
        if !text.is_empty() {
            self.calls.note_content(&text);
            out.push(Event::ContentDelta { text });
        }
    }

    fn begin(&self) -> &Marker {
        match &self.call {
            IdSpanCall::Prefixed { begin, .. }
            | IdSpanCall::IdThenSep { begin, .. }
            | IdSpanCall::BareThenArgs { begin, .. }
            | IdSpanCall::JsonFrame { begin, .. } => begin,
        }
    }

    fn end(&self) -> &Marker {
        match &self.call {
            IdSpanCall::Prefixed { end, .. }
            | IdSpanCall::IdThenSep { end, .. }
            | IdSpanCall::BareThenArgs { end, .. }
            | IdSpanCall::JsonFrame { end, .. } => end,
        }
    }

    fn message_start(&self) -> Option<&Marker> {
        match &self.call {
            IdSpanCall::JsonFrame { message_start, .. } => message_start.as_ref(),
            IdSpanCall::Prefixed { .. }
            | IdSpanCall::IdThenSep { .. }
            | IdSpanCall::BareThenArgs { .. } => None,
        }
    }

    fn sep(&self) -> Option<&Marker> {
        match &self.call {
            IdSpanCall::IdThenSep { sep, .. } => Some(sep),
            IdSpanCall::Prefixed { .. }
            | IdSpanCall::BareThenArgs { .. }
            | IdSpanCall::JsonFrame { .. } => None,
        }
    }

    /// The body accumulator for the current capture stage.
    fn cur_span(&mut self) -> &mut String {
        if self.seen_sep {
            &mut self.tail
        } else {
            &mut self.head
        }
    }

    /// Cuts a JSON body after its first complete value. A body that holds no
    /// complete value yet is left to recover as it stands.
    fn trim_json_body(&mut self) {
        if !self.seen_sep || !matches!(self.syntax, ArgumentSyntax::Json) {
            return;
        }
        let mut values = serde_json::Deserializer::from_str(&self.tail).into_iter::<Value>();
        if let Some(Ok(_)) = values.next() {
            let end = values.byte_offset();
            self.tail.truncate(end);
        }
    }

    /// Recover the open id-delimited call, if any, against the typed call shape.
    /// `partial` marks a call the stream never closed: interrupted by a new
    /// open, or truncated at finish, where the end marker closes each call.
    /// Where it is the turn terminator instead, no marker ever closes a call
    /// on its own, and `partial` comes from the body alone — except that a call
    /// which never reached its separator has no body either, however the empty
    /// remainder decodes.
    fn id_recover(&mut self, partial: bool, out: &mut Vec<Event>) {
        if !self.in_call {
            return;
        }
        self.in_call = false;
        let head = std::mem::take(&mut self.head);
        let tail = std::mem::take(&mut self.tail);
        // A body-only recovery of an `id_then_sep` call that never reached its
        // separator, or reached it and wrote nothing but whitespace there, has
        // no arguments however its empty body decodes: `{}` reads as a complete
        // call to a client that would then run it with none.
        let body_missing = matches!(self.call, IdSpanCall::IdThenSep { .. })
            && (!self.seen_sep || tail.trim().is_empty());
        let partial = partial || body_missing;
        let idx = self.calls.current();

        if let IdSpanCall::JsonFrame {
            name_key, args_key, ..
        } = &self.call
        {
            // A frame that names nothing is no call: without an end, the
            // announced index is never reported.
            if let Some((name, decoded)) = decode_json_frame(&head, name_key, args_key) {
                out.push(Event::ToolCallName { index: idx, name });
                self.emit_args(idx, &decoded.json, out);
                out.push(Event::ToolCallEnd {
                    index: idx,
                    partial: partial || decoded.partial,
                });
            }
            return;
        }

        let (name, body) = match &self.call {
            IdSpanCall::Prefixed {
                prefix,
                name: rec,
                open,
                close,
                ..
            } => {
                let Some(mut rest) = head.strip_prefix(prefix.as_str()) else {
                    // A malformed head closes the call as partial.
                    out.push(Event::ToolCallEnd {
                        index: idx,
                        partial: true,
                    });
                    return;
                };
                let name = match rest.find(open.as_str()) {
                    Some(p) => {
                        let n = rec.recover(&rest[..p]);
                        rest = &rest[p..];
                        n
                    }
                    // Name-only call, empty args.
                    None => {
                        let n = rec.recover(rest);
                        rest = "";
                        n
                    }
                };
                let body = rest
                    .strip_prefix(open.as_str())
                    .map(|r| r.strip_suffix(close.as_str()).unwrap_or(r))
                    .unwrap_or(rest)
                    .to_string();
                (name, body)
            }
            // The name is `head` (before the separator); the JSON body is `tail`.
            IdSpanCall::IdThenSep { name: rec, .. } => (rec.recover(&head), tail),
            // The name is bare, running to the first key-open marker text —
            // the argument markers are not frame markers, so the accumulated
            // head carries them as decoded text — or to the whole head for a
            // zero-argument call, the way the parity parser's
            // `_split_tool_call_body` splits. A root that is not an object
            // schema has no keys to pair, so the compiler writes it as JSON
            // right after the name; no tool name holds a brace.
            IdSpanCall::BareThenArgs { name: rec, .. } => {
                let key_open = self.dialect.tags()[0];
                match [head.find(key_open), head.find('{')]
                    .into_iter()
                    .flatten()
                    .min()
                {
                    Some(at) => (rec.recover(&head[..at]), head[at..].to_string()),
                    None => (rec.recover(&head), String::new()),
                }
            }
            IdSpanCall::JsonFrame { .. } => unreachable!("recovered above"),
        };

        if name.is_empty() {
            out.push(Event::ToolCallEnd {
                index: idx,
                partial: true,
            });
            return;
        }
        // `parser_for` admits the json, key_value and glm_xml surfaces for
        // id-span, so decode is infallible here. The first two bracket their
        // own values and need neither a parameter plan nor a schema; the GLM
        // reader coerces against the tool's own schema.
        let decoded = match self.syntax {
            ArgumentSyntax::GlmXml if body.starts_with('{') => {
                decode(ArgumentSyntax::Json, &body, None, ValueSeam::default())
                    .expect("json arguments have a decoder")
            }
            ArgumentSyntax::GlmXml => {
                decode_glm_xml(&body, self.argument_schemas.get(&name), self.dialect)
            }
            _ => decode(self.syntax, &body, None, ValueSeam::default())
                .expect("parser_for admits only json, key_value and glm_xml for id-span"),
        };
        out.push(Event::ToolCallName { index: idx, name });
        self.emit_args(idx, &decoded.json, out);
        out.push(Event::ToolCallEnd {
            index: idx,
            partial: partial || decoded.partial,
        });
    }

    fn push_text(&mut self, text: &str, out: &mut Vec<Event>) {
        if self.in_call {
            self.cur_span().push_str(text);
            return;
        }
        // Text after a call is where a second reasoning close shows; a value's
        // text never is. The replay rule watches content as it settles, so
        // only text that reaches the client nowhere is handed to it here.
        if self.drops_text {
            self.calls.watch_after_call(text, out.len());
            return;
        }
        let ready = if self.names.is_empty() {
            text.to_string()
        } else {
            self.held.push_str(text);
            let kept = if self.in_header {
                self.held.len()
            } else {
                self.candidate_name_len()
            };
            self.held.drain(..self.held.len() - kept).collect()
        };
        self.emit_content(ready, out);
    }

    /// Emit the decoded body as one delta. An id-span call knows its whole body
    /// at the close marker — the walker buffers head and tail and recovers there
    /// — so there is nothing to stream. Atomic for now by design: MAX, vLLM and
    /// SGLang stream each completed pair, and a long call here holds its
    /// arguments until it closes.
    fn emit_args(&self, idx: CallIndex, body_json: &str, out: &mut Vec<Event>) {
        if !body_json.is_empty() {
            out.push(Event::ToolCallArgsDelta {
                index: idx,
                text: body_json.to_string(),
            });
        }
    }
}

impl StreamingParser for EnvelopeWalker {
    fn push(&mut self, piece: &Piece) -> Vec<Event> {
        let mut out = Vec::new();
        match piece {
            Piece::Special { id } => {
                let id = *id;
                // Where no marker closes a call (Mistral's), every id after
                // the first call falls inside one. A `special` reasoning close
                // there is no value's text, so under the replay rule it ends
                // the call in flight as the next call's open would. The text
                // the body took in past its JSON was the reasoning's tail, as
                // is what follows the close up to that open.
                if self.in_call && !self.per_call_close && self.calls.watches_close(id) {
                    self.trim_json_body();
                    self.id_recover(false, &mut out);
                    self.drops_text = true;
                }
                // A `special` reasoning close after a call starts the replay
                // rule; an ordinary one reaches the walker as its text. Only
                // one between calls counts, as for text.
                if !self.in_call {
                    self.calls.closes_reasoning(id, out.len());
                }
                if self.calls.schema_locked() {
                    // The schema branch committed, so a marker id inside its
                    // answer is the text it spells — data the grammar only
                    // allowed as a token, never the opening of a call.
                    if let Some(text) = self.literals.spelling(id) {
                        let text = text.to_string();
                        self.push_text(&text, &mut out);
                    }
                } else if self.begin().matches_id(id) {
                    // The held text is the name that the call repeats.
                    self.held.clear();
                    self.in_header = false;
                    // A second open ends the call in flight rather than
                    // dropping it. Where the end marker closes each call, the
                    // open interrupted a call that never closed; where it is
                    // the turn terminator, no marker closes a call on its own,
                    // so the open delimits a complete call and the recovery is
                    // judged on the body alone.
                    self.id_recover(self.per_call_close, &mut out);
                    self.drops_text |= self.dialect == GlmXmlDialect::HyV4;
                    let idx = self.calls.announce();
                    self.in_call = true;
                    self.seen_sep = false;
                    self.head.clear();
                    self.tail.clear();
                    out.push(Event::ToolCallStart { index: idx });
                } else if self.end().matches_id(id) {
                    self.release_held(&mut out);
                    self.id_recover(false, &mut out);
                } else if self.sep().is_some_and(|m| m.matches_id(id)) && self.in_call {
                    self.seen_sep = true;
                } else if self.string_delim.as_ref().is_some_and(|m| m.matches_id(id))
                    && self.in_call
                {
                    self.cur_span().push(STRING_DELIM_SENTINEL);
                } else if self.message_start().is_some_and(|m| m.matches_id(id)) {
                    self.release_held(&mut out);
                    self.in_header = true;
                } else if self
                    .section
                    .as_ref()
                    .is_some_and(|s| s.begin.matches_id(id) || s.end.matches_id(id))
                {
                    self.release_held(&mut out);
                    // A stray section close opens nothing to drop text after.
                    self.drops_text |= self.dialect == GlmXmlDialect::HyV4
                        && self
                            .section
                            .as_ref()
                            .is_some_and(|s| s.begin.matches_id(id));
                } else if let Some(text) = self.literals.spelling(id) {
                    // No role here: a non-special id is the text it spells.
                    let text = text.to_string();
                    self.push_text(&text, &mut out);
                } else {
                    // Section markers and special ids with no role route to
                    // nothing. Each still ends the message before it, so the
                    // held text was not a call name.
                    self.release_held(&mut out);
                }
            }
            Piece::Text { text } => self.push_text(text, &mut out),
        }
        let mut settled = Vec::with_capacity(out.len());
        self.calls.settle(out, &mut settled);
        settled
    }

    fn finish(mut self: Box<Self>) -> Vec<Event> {
        let mut out = Vec::new();
        if self.in_header {
            // A header the stream cut off names no call.
            self.held.clear();
        }
        self.release_held(&mut out);
        // A call still open at end of stream is truncated where the end
        // marker closes each call. Where it is the turn terminator, the
        // engine's stream stops at the marker without delivering it, so the
        // call in flight is judged on its body alone: a body that does not
        // decode still reports partial.
        self.id_recover(self.per_call_close, &mut out);
        let mut settled = Vec::with_capacity(out.len());
        self.calls.settle(out, &mut settled);
        self.calls.flush(&mut settled);
        settled
    }
}

#[cfg(test)]
mod tests {
    use formatspec_wire::TokenId;

    use super::*;
    use crate::{envelope::Envelope, events::testing::run, testing::synthetic_spec};

    /// The bare walker for the synthetic id-then-sep spec: call ids 100/101,
    /// separator 104, json args.
    fn walker() -> Box<dyn StreamingParser> {
        let spec = synthetic_spec();
        let Envelope::IdSpan(e) = spec.envelope() else {
            unreachable!("the synthetic spec is id-span")
        };
        let seed = ParserSeed::without_value_plans(
            crate::reasoning::ReasoningMode::Off,
            crate::reasoning::InitialReasoningState::Inactive,
            true,
        );
        Box::new(EnvelopeWalker::new(
            e.clone(),
            spec.argument_syntax(),
            spec.glm_xml_dialect(),
            Literals::default(),
            &seed,
            None,
        ))
    }

    fn special(id: u32) -> Piece {
        Piece::Special { id: TokenId(id) }
    }

    fn text(s: &str) -> Piece {
        Piece::Text {
            text: s.to_string(),
        }
    }

    fn args_of(events: &[Event], index: u32) -> String {
        events
            .iter()
            .filter_map(|e| match e {
                Event::ToolCallArgsDelta { index: i, text } if i.0 == index => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_second_open_recovers_the_call_in_flight() {
        let ev = run(
            walker(),
            &[
                special(100),
                text("functions.first:0"),
                special(104),
                text(r#"{"city":"SF"}"#),
                // No close marker: the model opens the next call instead.
                special(100),
                text("functions.second:1"),
                special(104),
                text(r#"{"id":7}"#),
                special(101),
            ],
        );
        let names: Vec<&str> = ev
            .iter()
            .filter_map(|e| match e {
                Event::ToolCallName { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(names, ["first", "second"]);
        assert_eq!(args_of(&ev, 0), r#"{"city":"SF"}"#);
        assert_eq!(args_of(&ev, 1), r#"{"id":7}"#);
        let ends: Vec<(u32, bool)> = ev
            .iter()
            .filter_map(|e| match e {
                Event::ToolCallEnd { index, partial } => Some((index.0, *partial)),
                _ => None,
            })
            .collect();
        assert_eq!(ends, [(0, true), (1, false)]);
    }

    /// The id-then-sep walker over a layout whose end marker is also the
    /// turn terminator, as Mistral Large 4's `</s>` is: no marker closes a
    /// call on its own, so the next open completes the call in flight and
    /// only a body that does not decode leaves it partial.
    fn turn_end_walker() -> Box<dyn StreamingParser> {
        let document = serde_json::json!({
            "format": "formatspec.spec",
            "spec_version": 1,
            "argument_syntax": "json",
            "json_whitespace": "spaced",
            "call": {
                "begin": {"id": 100, "text": "[C]"},
                "end": {"id": 101, "text": "[E]"},
                "sep": {"id": 104, "text": "[A]"},
                "name_layout": {"kind": "id_then_sep", "strip_prefix": "",
                                "strip_index": false}
            },
            "delivery": {"kind": "id"},
            "terminators": [{"id": 101, "text": "[E]"}]
        });
        let spec = crate::spec_from_json(&document.to_string()).expect("the document is valid");
        let Envelope::IdSpan(envelope) = spec.envelope() else {
            unreachable!("the document derives an id-span envelope")
        };
        assert!(!envelope.per_call_close);
        let seed = ParserSeed::without_value_plans(
            crate::reasoning::ReasoningMode::Off,
            crate::reasoning::InitialReasoningState::Inactive,
            true,
        );
        Box::new(EnvelopeWalker::new(
            envelope.clone(),
            spec.argument_syntax(),
            spec.glm_xml_dialect(),
            Literals::default(),
            &seed,
            None,
        ))
    }

    fn ends_of(events: &[Event]) -> Vec<(u32, bool)> {
        events
            .iter()
            .filter_map(|e| match e {
                Event::ToolCallEnd { index, partial } => Some((index.0, *partial)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_second_open_completes_the_call_when_the_end_ends_the_turn() {
        let ev = run(
            turn_end_walker(),
            &[
                special(100),
                text("first"),
                special(104),
                text("{\"city\": \"SF\"}"),
                // No close marker: the model opens the next call instead.
                special(100),
                text("second"),
                special(104),
                text("{\"id\": 7}"),
                special(101),
            ],
        );
        let names: Vec<&str> = ev
            .iter()
            .filter_map(|e| match e {
                Event::ToolCallName { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(names, ["first", "second"]);
        // The bare walker decodes on the default seam, which compacts the JSON.
        assert_eq!(args_of(&ev, 0), "{\"city\":\"SF\"}");
        assert_eq!(args_of(&ev, 1), "{\"id\":7}");
        assert_eq!(ends_of(&ev), [(0, false), (1, false)]);
    }

    #[test]
    fn a_body_that_does_not_decode_stays_partial_when_the_next_call_opens() {
        let ev = run(
            turn_end_walker(),
            &[
                special(100),
                text("first"),
                special(104),
                text("{\"city\": \"SF"),
                special(100),
                text("second"),
                special(104),
                text("{\"id\": 7}"),
                special(101),
            ],
        );
        assert_eq!(ends_of(&ev), [(0, true), (1, false)]);
    }

    #[test]
    fn a_call_the_stream_stops_at_the_turn_end_without_completes() {
        let ev = run(
            turn_end_walker(),
            &[
                special(100),
                text("first"),
                special(104),
                text("{\"city\":\"SF\"}"),
            ],
        );
        assert_eq!(ends_of(&ev), [(0, false)]);
    }

    #[test]
    fn a_call_truncated_at_finish_is_partial_when_the_end_ends_the_turn() {
        let ev = run(
            turn_end_walker(),
            &[
                special(100),
                text("first"),
                special(104),
                text("{\"city\": \"SF"),
            ],
        );
        assert_eq!(ends_of(&ev), [(0, true)]);
    }

    /// A call cut off before its separator never reached a body, so the empty
    /// remainder must not decode as the complete `{}` of a zero-argument call.
    #[test]
    fn a_call_cut_off_before_its_separator_is_partial_when_the_end_ends_the_turn() {
        let ev = run(turn_end_walker(), &[special(100), text("get_wea")]);
        assert_eq!(ends_of(&ev), [(0, true)], "the call never reached a body");
    }

    /// Whitespace past the separator is not a body either: decode trims it to
    /// the empty object, which would read as a complete call with no arguments.
    #[test]
    fn a_call_cut_off_after_its_separator_is_partial_when_the_end_ends_the_turn() {
        let ev = run(
            turn_end_walker(),
            &[special(100), text("first"), special(104), text(" ")],
        );
        assert_eq!(ends_of(&ev), [(0, true)], "whitespace is not a body");
    }

    #[test]
    fn a_second_open_before_the_separator_leaves_the_first_call_partial() {
        let ev = run(
            turn_end_walker(),
            &[
                special(100),
                text("first"),
                // The next open arrives before this call reached `[A]`.
                special(100),
                text("second"),
                special(104),
                text("{\"id\": 7}"),
                special(101),
            ],
        );
        assert_eq!(ends_of(&ev), [(0, true), (1, false)]);
    }

    /// The walker's own locked branch: with the schema answer committed, a
    /// marker id inside it is the text it spells. Drives the walker directly,
    /// no gate above it, with a seed planned for a strict tool beside a
    /// `response_format` — the combination that arms the lock.
    #[test]
    fn a_locked_walker_spells_a_marker_id_as_data() {
        let spec = crate::spec_from_json(crate::specs::GLM5_3).expect("the shipped spec loads");
        let seed = crate::plan_constraints(
            &spec,
            &crate::ConstraintRequest {
                tools_json: r#"[{"type":"function","function":{"name":"get_weather",
                    "parameters":{"type":"object","properties":{"city":{"type":"string"}}},
                    "strict":true}}]"#,
                tool_choice: crate::ToolChoice::Auto,
                response_schema: Some(
                    r#"{"type":"object","properties":{"note":{"type":"string"}}}"#,
                ),
                parallel_tool_calls: true,
                reasoning_intent: crate::ReasoningIntent::Unspecified,
            },
            &crate::PromptContext {
                token_ids: &[],
                origin: crate::PromptOrigin::CertifiedTemplate,
                explicit_initial_state: None,
            },
        )
        .expect("a strict tool beside a schema plans")
        .seed;
        let Envelope::IdSpan(e) = spec.envelope() else {
            unreachable!("glm5_3 is id-span");
        };
        let walker = EnvelopeWalker::new(
            e.clone(),
            spec.argument_syntax(),
            spec.glm_xml_dialect(),
            Literals::new(&spec, true),
            &seed,
            None,
        );
        let answer = format!("{{\"note\": \"a {} b\"}}", spec.call_begin().spelling());
        let content: String = run(
            Box::new(walker),
            &[text("{\"note\": \"a "), special(154_843), text(" b\"}")],
        )
        .into_iter()
        .filter_map(|e| match e {
            Event::ContentDelta { text } => Some(text),
            _ => None,
        })
        .collect();
        assert_eq!(content, answer, "the marker id spells as the answer's data");
    }
}
