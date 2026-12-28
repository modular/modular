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

//! Call bookkeeping the walkers share, so the rules that span a whole stream
//! hold the same way whatever the topology.

use std::collections::{BTreeMap, BTreeSet};

use formatspec_wire::{CallIndex, TokenId};

use crate::{
    events::Event,
    spec::{FormatSpec, Marker},
};

/// The call index each announced call gets, and the content rule that goes
/// with announcing one.
pub(super) struct CallStream {
    index: u32,
    announced_any: bool,
    schema_alternative: bool,
    /// Set once text commits the response schema's branch: later call markers
    /// are that JSON's text, not a call.
    schema_locked: bool,
    /// The replay rule, for a walker that applies it: see [`Replay`].
    replay: Option<Replay>,
}

impl CallStream {
    pub(super) fn new(schema_alternative: bool) -> Self {
        Self {
            index: 0,
            announced_any: false,
            schema_alternative,
            schema_locked: false,
            replay: None,
        }
    }

    /// Applies the [`Replay`] rule when the spec's surface admits it. A walker that
    /// applies it routes every event it makes through [`Self::settle`], and
    /// releases a held call with [`Self::flush`] at the end of the stream.
    pub(super) fn dropping_replays(mut self, rule: Option<ReplayRule>) -> Self {
        self.replay = rule.map(Replay::new);
        self
    }

    /// The index of a newly announced call: 0, then one higher per call. A
    /// frame that never names a function is never announced, so it takes no
    /// index.
    pub(super) fn announce(&mut self) -> CallIndex {
        if self.announced_any {
            self.index += 1;
        }
        self.announced_any = true;
        if let Some(replay) = &mut self.replay {
            replay.tail.clear();
        }
        CallIndex(self.index)
    }

    /// The index of the call announced last.
    pub(super) fn current(&self) -> CallIndex {
        CallIndex(self.index)
    }

    pub(super) fn schema_locked(&self) -> bool {
        self.schema_locked
    }

    /// Emits `text` as content while no call has been announced: the wire
    /// format places content only before the first call. Text past JSON
    /// whitespace commits the schema branch when the request has one.
    pub(super) fn content(&mut self, text: &str, out: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        if !self.announced_any {
            out.push(Event::ContentDelta {
                text: text.to_string(),
            });
        } else if let Some(replay) = &mut self.replay {
            replay.watch(text, out.len());
        }
        self.note_content(text);
    }

    /// Text after a call that a walker reads but emits nowhere, `at` events
    /// into the current piece's: the [`Replay`] rule still watches it for the
    /// reasoning close. Text before the first call is never watched. Content
    /// a walker emits after a call needs no call here: [`Self::settle`]
    /// watches it as it passes.
    pub(super) fn watch_after_call(&mut self, text: &str, at: usize) {
        if self.announced_any
            && let Some(replay) = &mut self.replay
        {
            replay.watch(text, at);
        }
    }

    /// Whether the [`Replay`] rule applies and `id` is the reasoning close's
    /// token.
    pub(super) fn watches_close(&self, id: TokenId) -> bool {
        self.replay
            .as_ref()
            .is_some_and(|replay| replay.rule.close_id == Some(id))
    }

    /// Whether `id` is the reasoning close's token, `at` events into the
    /// current piece's. The gate passes a close that arrives once the
    /// reasoning has ended on to the walker: as the text it spells for an
    /// ordinary token, which the rule watches like any other text, and as this
    /// id for a `special` one. After a call, it starts the [`Replay`] rule.
    pub(super) fn closes_reasoning(&mut self, id: TokenId, at: usize) -> bool {
        if !self.watches_close(id) {
            return false;
        }
        if self.announced_any
            && let Some(replay) = &mut self.replay
        {
            replay.closed(at);
        }
        true
    }

    /// Passes the events a walker made for one piece on to `out`, holding and
    /// dropping replayed calls by the [`Replay`] rule when it applies.
    pub(super) fn settle(&mut self, events: Vec<Event>, out: &mut Vec<Event>) {
        match &mut self.replay {
            Some(replay) => replay.settle(events, out),
            None => out.extend(events),
        }
    }

    /// Releases a call still held at the end of the stream.
    pub(super) fn flush(&mut self, out: &mut Vec<Event>) {
        if let Some(replay) = &mut self.replay {
            replay.flush(out);
        }
    }

    /// Text the stream emitted as content, for a topology that places no rule
    /// on content after a call and so emits it itself: it still commits the
    /// schema branch when the request has one.
    pub(super) fn note_content(&mut self, text: &str) {
        if self.schema_alternative
            && text
                .bytes()
                .any(|byte| !matches!(byte, b' ' | b'\t' | b'\n' | b'\r'))
        {
            self.schema_locked = true;
        }
    }
}

/// What the [`Replay`] rule watches for: the reasoning close, as the text it
/// spells and, when a token delivers it, as that token's id.
#[derive(Clone, Debug)]
pub(super) struct ReplayRule {
    close: String,
    close_id: Option<TokenId>,
}

impl ReplayRule {
    /// The rule for `spec`, when its surface admits it
    /// ([`FormatSpec::drops_replayed_calls`]).
    pub(super) fn of(spec: &FormatSpec) -> Option<Self> {
        let reasoning = spec.reasoning().filter(|_| spec.drops_replayed_calls())?;
        let close = reasoning.close.spelling().to_string();
        (!close.is_empty()).then(|| Self {
            close,
            close_id: reasoning.close.token_id(),
        })
    }
}

/// The calls a reasoning model replays after it closes its reasoning a second
/// time (AGENT-923).
///
/// Asked to repeat calls from its history, Nemotron 3.5 quotes the turn it is
/// about to write inside its reasoning, the reasoning close included. That
/// close is the real one, so the reasoning ends there and the quote is served
/// as the calls; the model then writes the close again and makes the same
/// calls a second time:
///
/// ```text
/// ...The previous output used:\n\n</think>\n<tool_call>A</tool_call>
/// <tool_call>B</tool_call>\n...Thus final answer.</think>\n<tool_call>A</tool_call>
/// <tool_call>B</tool_call>
/// ```
///
/// Once the content after a call spells the close again, a complete call
/// identical to one this response already made (the same name, the same
/// arguments as JSON values) is dropped, and the calls after it take the
/// indices it would have used. A call that differs, or that never closed
/// cleanly, is kept. Only calls after that second close are held, each until
/// its end, so a response that closes its reasoning once streams as before.
///
/// The text between the calls and the second close (`...Thus final answer.`)
/// and the close itself are content after a call. A walker whose wire format
/// places content only before the first call drops them (see
/// [`CallStream::content`]). One that emits content after a call still emits
/// the text before the close, and drops the content from the close on. While
/// that content ends in what could be the start of a close spelled as text,
/// the rule holds the end back, so the close splits it at the same place
/// however the pieces cut it, and none of the close leaks.
///
/// The close is watched only in content between calls, never inside a call,
/// so a value that spells it is the value's text, and so is text a walker
/// emits between a call's parameters. A close a `special` token delivers
/// cannot be a value's text at all: the walker reads the id. Should one still
/// fall inside a call, the rule starts once that call ends, so a call is held
/// whole or not at all.
struct Replay {
    /// The reasoning close, as text and as an id.
    rule: ReplayRule,
    /// The end of the content seen since the last call, as long as a close
    /// split across pieces could still be completing in it.
    tail: String,
    /// Where in the events of the current piece the second close fell.
    at: Option<usize>,
    /// Set once the second close has been seen.
    replaying: bool,
    /// Set when the second close fell inside a call: the rule starts once
    /// that call ends.
    deferred: bool,
    /// Whether a call has started, after which emitted content is watched.
    seen_call: bool,
    /// The end of the content emitted after a call that could be the start
    /// of the close, held back until the next text tells.
    held: String,
    /// The name and arguments of every call made and closed cleanly so far.
    made: Vec<(String, CallArgs)>,
    /// The call being read: its name and arguments so far, and, once
    /// replaying, its events held until its end decides it.
    open: Option<HeldCall>,
    /// How many calls were dropped, which every later index moves down by.
    dropped: u32,
}

/// A call's arguments as [`Replay`] compares them: as a JSON value, so key
/// order does not matter and numbers compare by value (`12` is `12.0`), or as
/// text when they do not parse.
enum CallArgs {
    Json(serde_json::Value),
    Text(String),
}

impl CallArgs {
    fn of(args: &str) -> Self {
        serde_json::from_str(args).map_or_else(|_| Self::Text(args.to_string()), Self::Json)
    }
}

impl PartialEq for CallArgs {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            // A number past what the value comparison represents compares
            // exactly.
            (Self::Json(left), Self::Json(right)) => {
                crate::value::parameter_schema::validate::equal(left, right)
                    .unwrap_or_else(|| left == right)
            }
            (Self::Text(left), Self::Text(right)) => left == right,
            _ => false,
        }
    }
}

#[derive(Default)]
struct HeldCall {
    name: String,
    args: String,
    events: Vec<Event>,
}

impl Replay {
    fn new(rule: ReplayRule) -> Self {
        Self {
            rule,
            tail: String::new(),
            at: None,
            replaying: false,
            deferred: false,
            seen_call: false,
            held: String::new(),
            made: Vec::new(),
            open: None,
            dropped: 0,
        }
    }

    /// Content after a call, `at` events into the current piece's.
    fn watch(&mut self, text: &str, at: usize) {
        if self.replaying || self.at.is_some() {
            return;
        }
        self.tail.push_str(text);
        if self.tail.contains(&self.rule.close) {
            self.closed(at);
            return;
        }
        let keep = self.rule.close.len() - 1;
        if self.tail.len() > keep {
            let mut cut = self.tail.len() - keep;
            while !self.tail.is_char_boundary(cut) {
                cut += 1;
            }
            self.tail.drain(..cut);
        }
    }

    /// The close fell after a call, `at` events into the current piece's.
    fn closed(&mut self, at: usize) {
        if self.replaying || self.at.is_some() {
            return;
        }
        self.at = Some(at);
        self.tail.clear();
    }

    fn settle(&mut self, events: Vec<Event>, out: &mut Vec<Event>) {
        let at = self.at.take();
        let len = events.len();
        for (i, event) in events.into_iter().enumerate() {
            if at == Some(i) {
                self.start(out);
            }
            self.route(event, out);
        }
        if at.is_some_and(|at| at >= len) {
            self.start(out);
        }
    }

    /// Starts replaying, the content held back before the close released: it
    /// was no close. Inside a call, waits for that call to end.
    fn start(&mut self, out: &mut Vec<Event>) {
        if self.replaying {
            return;
        }
        self.release(out);
        if self.open.is_some() {
            self.deferred = true;
        } else {
            self.replaying = true;
        }
    }

    /// Emits the content held back as a possible close's start.
    fn release(&mut self, out: &mut Vec<Event>) {
        if !self.held.is_empty() {
            out.push(Event::ContentDelta {
                text: std::mem::take(&mut self.held),
            });
        }
    }

    /// Content emitted between calls: what precedes a close spelled in it
    /// goes out, and the rule starts there, dropping the close and the rest.
    /// An end that could still be the close's start is held back.
    fn content_after_call(&mut self, text: &str, out: &mut Vec<Event>) {
        self.held.push_str(text);
        if let Some(at) = self.held.find(&self.rule.close) {
            self.held.truncate(at);
            self.tail.clear();
            self.start(out);
            return;
        }
        let keep = crate::scan::max_partial_suffix(&self.held, &[self.rule.close.as_str()]);
        let emit = self.held.len() - keep;
        if emit > 0 {
            let rest = self.held.split_off(emit);
            out.push(Event::ContentDelta {
                text: std::mem::replace(&mut self.held, rest),
            });
        }
    }

    fn route(&mut self, event: Event, out: &mut Vec<Event>) {
        self.route_one(event, out);
        if self.deferred && self.open.is_none() {
            self.deferred = false;
            self.replaying = true;
        }
    }

    fn route_one(&mut self, event: Event, out: &mut Vec<Event>) {
        if let Event::ContentDelta { text } = &event {
            if !self.replaying && self.seen_call && self.open.is_none() {
                self.content_after_call(text, out);
                return;
            }
        } else {
            self.release(out);
        }
        let event = match event {
            Event::ToolCallStart { index } => {
                self.seen_call = true;
                self.open = Some(HeldCall::default());
                Event::ToolCallStart {
                    index: self.remap(index),
                }
            }
            Event::ToolCallName { index, name } => {
                if let Some(call) = &mut self.open {
                    call.name.push_str(&name);
                }
                Event::ToolCallName {
                    index: self.remap(index),
                    name,
                }
            }
            Event::ToolCallArgsDelta { index, text } => {
                if let Some(call) = &mut self.open {
                    call.args.push_str(&text);
                }
                Event::ToolCallArgsDelta {
                    index: self.remap(index),
                    text,
                }
            }
            Event::ToolCallEnd { index, partial } => {
                let end = Event::ToolCallEnd {
                    index: self.remap(index),
                    partial,
                };
                let Some(call) = self.open.take() else {
                    out.push(end);
                    return;
                };
                if !partial {
                    if self.replaying && self.made_already(&call) {
                        self.dropped += 1;
                        return;
                    }
                    self.made
                        .push((call.name.clone(), CallArgs::of(&call.args)));
                }
                out.extend(call.events);
                out.push(end);
                return;
            }
            // Content from the second close on is the replay's framing: the
            // close itself, and whatever the model writes before the calls
            // it makes again.
            Event::ContentDelta { .. } if self.replaying => return,
            other => other,
        };
        match &mut self.open {
            Some(call) if self.replaying => call.events.push(event),
            _ => out.push(event),
        }
    }

    fn remap(&self, index: CallIndex) -> CallIndex {
        CallIndex(index.0 - self.dropped)
    }

    /// Whether a call with `call`'s name and arguments was made already.
    fn made_already(&self, call: &HeldCall) -> bool {
        let args = CallArgs::of(&call.args);
        self.made
            .iter()
            .any(|(name, made)| *name == call.name && *made == args)
    }

    fn flush(&mut self, out: &mut Vec<Event>) {
        self.release(out);
        if let Some(call) = self.open.take() {
            out.extend(call.events);
        }
    }
}

/// The text a marker id reads as where it plays no structural role: its
/// spelling for a token the vocabulary does not mark `special`, nothing for
/// one it does. See [`crate::Marker::literal`].
#[derive(Clone, Default)]
pub(super) struct Literals {
    spellings: BTreeMap<TokenId, String>,
    /// The namespace's id and spelling, when its tags are read. It leads every
    /// tag, so it reads as its spelling even when the vocabulary marks it
    /// `special`.
    namespace: Option<(TokenId, String)>,
}

impl Literals {
    pub(super) fn new(spec: &FormatSpec, parse_tool_calls: bool) -> Self {
        let namespace = spec
            .namespace()
            .filter(|_| parse_tool_calls)
            .and_then(|ns| Some((ns.token_id()?, ns.spelling().to_string())));
        // A terminator ends the turn, so it never stands as the text it
        // spells, whatever the vocabulary marks it. Most checkpoints make
        // theirs special and a detokenizer drops them before the parser sees
        // them at all; a vocabulary that marks one an ordinary added token
        // would otherwise have it re-spelled into the answer. Laguna S-2.1
        // marks `</assistant>` special, so its document does not exercise this.
        let terminators: BTreeSet<TokenId> = spec
            .terminators()
            .iter()
            .filter_map(Marker::token_id)
            .collect();
        Self {
            spellings: spec
                .markers()
                .filter_map(Marker::literal)
                .filter(|(id, _)| !terminators.contains(id))
                .map(|(id, text)| (id, text.to_string()))
                .collect(),
            namespace,
        }
    }

    pub(super) fn spelling(&self, id: TokenId) -> Option<&str> {
        self.spellings.get(&id).map(String::as_str)
    }

    /// The spelling of `id` if it is the namespace of a body being read.
    pub(super) fn namespace(&self, id: TokenId) -> Option<&str> {
        self.namespace
            .as_ref()
            .filter(|(ns, _)| *ns == id)
            .map(|(_, text)| text.as_str())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::{spec_from_json, specs::LAGUNA};

    /// A terminator whose token is not `special` is still never text, while
    /// another ordinary marker spells as itself.
    #[test]
    fn an_ordinary_terminator_is_never_spelled_as_text() {
        let mut doc: Value = serde_json::from_str(LAGUNA).expect("the shipped document");
        doc["terminators"][1] = json!({"id": 24, "text": "</assistant>", "special": false});
        let spec = spec_from_json(&doc.to_string()).expect("a valid document");
        let literals = Literals::new(&spec, true);
        assert_eq!(literals.spelling(TokenId(24)), None, "the terminator");
        assert_eq!(literals.spelling(TokenId(25)), Some("<tool_call>"));
    }

    /// Replayed arguments compare as JSON values: key order and a number's
    /// spelling do not matter, at the top level or nested.
    #[test]
    fn replayed_arguments_compare_numbers_by_value() {
        let same = [
            (r#"{"t":12,"u":"s"}"#, r#"{"u":"s","t":12.0}"#),
            (r#"{"t":[1,2.50]}"#, r#"{"t":[1.0,2.5]}"#),
            (r#"{"t":{"n":1e1}}"#, r#"{"t":{"n":10}}"#),
            ("not json", "not json"),
        ];
        for (left, right) in same {
            assert!(
                CallArgs::of(left) == CallArgs::of(right),
                "{left} vs {right}"
            );
        }
        let different = [
            (r#"{"t":12}"#, r#"{"t":12.5}"#),
            (r#"{"t":[1,2]}"#, r#"{"t":[2,1]}"#),
            (r#"{"t":"12"}"#, r#"{"t":12}"#),
            ("not json", r#"{"t":1}"#),
        ];
        for (left, right) in different {
            assert!(
                CallArgs::of(left) != CallArgs::of(right),
                "{left} vs {right}"
            );
        }
    }

    /// A close whose id falls inside a call starts the rule once that call
    /// ends, so the call is held whole or not at all: it goes out complete,
    /// and only the calls after it are judged.
    #[test]
    fn a_close_inside_a_call_starts_the_rule_after_it() {
        const CLOSE: TokenId = TokenId(7);
        let mut calls = CallStream::new(false).dropping_replays(Some(ReplayRule {
            close: "</think>".to_string(),
            close_id: Some(CLOSE),
        }));
        let call = |calls: &mut CallStream, out: &mut Vec<Event>, close_after_name: bool| {
            let index = calls.announce();
            let mut events = vec![
                Event::ToolCallStart { index },
                Event::ToolCallName {
                    index,
                    name: "a".to_string(),
                },
            ];
            if close_after_name {
                assert!(calls.closes_reasoning(CLOSE, events.len()));
            }
            calls.settle(std::mem::take(&mut events), out);
            calls.settle(
                vec![
                    Event::ToolCallArgsDelta {
                        index,
                        text: "{}".to_string(),
                    },
                    Event::ToolCallEnd {
                        index,
                        partial: false,
                    },
                ],
                out,
            );
        };
        let mut out = Vec::new();
        call(&mut calls, &mut out, false);
        call(&mut calls, &mut out, true);
        call(&mut calls, &mut out, false);
        calls.flush(&mut out);
        let ends: Vec<u32> = out
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallEnd { index, .. } => Some(index.0),
                _ => None,
            })
            .collect();
        let starts = out
            .iter()
            .filter(|event| matches!(event, Event::ToolCallStart { .. }))
            .count();
        // The call the close fell in ends; the third, a replay, is dropped.
        assert_eq!(ends, [0, 1], "{out:?}");
        assert_eq!(starts, 2, "{out:?}");
    }
}
