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

//! The Harmony walker: a turn of messages, read the way the checkpoint's
//! `response_template` declares it (Beam's shape).
//!
//! ```text
//! <|channel|>analysis<|message|> REASONING <|end|><|start|>assistant
//! <|channel|>final<|message|> ANSWER <|return|>
//! … <|start|>assistant to=NAME<|channel|>analysis <|constrain|>xml<|message|>
//! <rfl:parameter name="K">\nV\n</rfl:parameter> <|call|>
//! ```
//!
//! This is the reference parser's region scanner (vLLM's response-template
//! parser, which its `beam` reasoning and tool parsers select) over the
//! decoded text. Between messages only a message's header is looked for, and
//! everything else there is dropped; inside a message only its region's
//! closes are. The earliest delimiter wins, and text that may still grow into
//! one is held until it resolves. A call message's body is read at its close.
//! A call no grammar held reads each value as the reference does, by its
//! declared `type`; one the grammar held to its schema reads each value as
//! the grammar wrote it (`as_written`), which departs from the reference
//! where its reading would break that schema.
//!
//! The reference never sees the token that ends the output, and finishes a
//! close that stopped inside the message start (`<|end|>` alone closes
//! reasoning when the output ends there), so a terminator is held until the
//! stream shows whether more follows, and [`finish`](StreamingParser::finish)
//! completes such a close.
//!
//! Given the prompt's tail, the walker first reads it from the last message
//! start on, as the reference reads its prefix, so the output continues
//! whatever message the prompt left open; nothing the prompt wrote is
//! emitted. A prompt with no assistant turn is answered whole, as MAX's own
//! Beam parser answers it, where the reference would drop the output.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use formatspec_wire::CallIndex;
use serde_json::{Map, Number, Value};

use crate::{
    envelope::HarmonyEnvelope,
    events::{Event, Piece, StreamingParser},
    plan::channel_values::{
        BareString, HARMONY_MAX_RECIPIENT_BYTES, HARMONY_SPLIT_BUDGET, bounded_ref_index, split,
    },
    reasoning::InitialReasoningState,
    value::{
        JsonType,
        parameter_schema::validate::{Verdict, validate_resolved},
        property_schema, resolve_ref, schema_types,
    },
};

/// A call name longer than this is not one, so the text it holds back drains.
const MAX_NAME_LEN: usize = HARMONY_MAX_RECIPIENT_BYTES;

/// Unions nest through `$ref`s, which may cycle.
const MAX_UNION_DEPTH: usize = 16;

/// The delimiter kinds a scan looks for: the reasoning and answer opens and
/// the call header between messages, and each region's closes.
const DELIMITER_KINDS: usize = 6;

/// The prompt tokens [`prompt_turn`] decodes first. A prompt that ends in the
/// generation prompt has its message start in the last two.
const PROMPT_WINDOW: usize = 512;

/// The decoded end of a prompt of `prompt_len` tokens that holds its last
/// `message_start`, or the whole prompt when none does. `decode_tail(n)`
/// decodes the last `n` tokens; each window that holds no message start is
/// followed by one eight times as long, so a long prefill is found at a cost
/// proportional to its length.
// TODO(MXTOOLS-977): the orchestrator decodes every window inline on an async
// worker. Past the first, that runs over its ~100 µs budget: about 20 ms for a
// 128k prompt with no assistant turn. Move those windows to the blocking pool
// before client `prompt_tokens` that miss the first window are served at
// scale.
pub(super) fn prompt_turn(
    message_start: &str,
    prompt_len: usize,
    mut decode_tail: impl FnMut(usize) -> String,
) -> String {
    let mut tokens = PROMPT_WINDOW;
    loop {
        let tail = decode_tail(tokens.min(prompt_len));
        if tokens >= prompt_len || tail.contains(message_start) {
            return tail;
        }
        tokens = tokens.saturating_mul(8);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Region {
    /// Between messages, where the reference drops text.
    Between,
    Reasoning,
    Answer,
    Call,
}

/// A delimiter found in the pending text.
struct Found {
    start: usize,
    end: usize,
    /// The text ends inside it, or it is a complete header more text could
    /// still lengthen.
    pending: bool,
    opens: Option<Region>,
}

pub(super) struct HarmonyWalker {
    envelope: HarmonyEnvelope,
    parse_tool_calls: bool,
    schemas: BTreeMap<String, Value>,
    /// The tools a grammar held to their schema, whose values read as the
    /// grammar wrote them rather than as the reference reads loose text.
    held: BTreeSet<String>,
    /// Each called held tool's reference index, built once.
    refs: HashMap<String, BTreeMap<String, Value>>,
    /// The nodes the indexes in `refs` may still copy, across every held tool
    /// the output calls. A loose tool reads without an index.
    held_budget: usize,
    /// How each held parameter's schema reads, by the schema's address in
    /// `schemas`, so a call that repeats a parameter reads it once.
    readings: HashMap<usize, Reading>,
    /// Per delimiter kind, the offset in the whole text before which none
    /// starts: text only leaves `pending` at the front and joins it at the
    /// back, so a scan resumes where the last one left off.
    clear: [usize; DELIMITER_KINDS],
    /// The offset in the whole text of `pending`'s first byte.
    consumed: usize,
    region: Region,
    /// Text read and not yet routed: a delimiter may still start in it.
    pending: String,
    call_name: String,
    call_body: String,
    calls: u32,
    /// A terminator not yet known to end the output.
    held_terminator: Option<String>,
    /// How much of the front of `pending` the prompt wrote: matched against
    /// the delimiters like the rest, never emitted.
    from_prompt: usize,
}

impl HarmonyWalker {
    /// Without `prompt_tail`, the prompt is taken to end where the template's
    /// generation prompt does, at the message start, unless the seed says the
    /// turn is already in reasoning.
    pub(super) fn new(
        envelope: HarmonyEnvelope,
        initial: InitialReasoningState,
        parse_tool_calls: bool,
        schemas: BTreeMap<String, Value>,
        held: BTreeSet<String>,
        prompt_tail: Option<&str>,
    ) -> Self {
        let mut walker = Self {
            envelope,
            parse_tool_calls,
            schemas,
            held,
            refs: HashMap::new(),
            held_budget: HARMONY_SPLIT_BUDGET,
            readings: HashMap::new(),
            clear: [0; DELIMITER_KINDS],
            consumed: 0,
            region: if initial == InitialReasoningState::Active {
                Region::Reasoning
            } else {
                Region::Between
            },
            pending: String::new(),
            call_name: String::new(),
            call_body: String::new(),
            calls: 0,
            held_terminator: None,
            from_prompt: 0,
        };
        if let Some(prompt_tail) = prompt_tail {
            walker.resume(prompt_tail);
        }
        walker
    }

    fn resume(&mut self, prompt_tail: &str) {
        let start = &self.envelope.message_start;
        let Some(at) = prompt_tail.rfind(start.as_str()) else {
            self.region = Region::Answer;
            return;
        };
        self.region = Region::Between;
        let text = &prompt_tail[at + start.len()..];
        self.feed(text, &mut Vec::new());
        self.calls = 0;
        self.from_prompt = self.pending.len();
    }

    /// The part of `text`, the next text taken off the front of `pending`,
    /// that the output wrote.
    fn written<'a>(&mut self, text: &'a str) -> &'a str {
        let read = self.from_prompt.min(text.len());
        self.from_prompt -= read;
        &text[read..]
    }

    fn terminator(&self, piece: &Piece) -> Option<String> {
        self.envelope
            .terminators
            .iter()
            .find(|t| match piece {
                Piece::Special { id } => t.matches_id(*id),
                Piece::Text { text } => t.token_id().is_none() && t.spelling() == text.as_str(),
            })
            .map(|t| t.spelling().to_string())
    }

    fn feed(&mut self, text: &str, out: &mut Vec<Event>) {
        if !text.is_empty() {
            self.pending.push_str(text);
            self.process(out, false);
        }
    }

    /// Commits every delimiter the pending text settles, routing the text
    /// around them; at the end of the output nothing is held.
    fn process(&mut self, out: &mut Vec<Event>, at_end: bool) {
        // What this call routed, taken off `pending` once at the end rather
        // than per delimiter.
        let mut at = 0;
        loop {
            let (best, hold) = self.scan(at, at_end);
            if let Some(found) = best {
                let before = self.pending[at..at + found.start].to_string();
                let delimiter = self.pending[at + found.start..at + found.end].to_string();
                self.route(&before, out);
                match found.opens {
                    Some(region) => self.open(region, &delimiter, out),
                    None => self.close(&delimiter, out),
                }
                at += found.end;
                continue;
            }
            let routed = if at_end {
                self.pending.len() - at
            } else {
                hold
            };
            let text = self.pending[at..at + routed].to_string();
            self.route(&text, out);
            at += routed;
            self.pending.drain(..at);
            self.consumed += at;
            if at_end {
                self.close("", out);
            }
            return;
        }
    }

    /// The earliest delimiter in `pending` from `from` that can be committed
    /// now, and where the earliest one still pending starts (the text before
    /// it can be routed), both relative to `from`. Each kind's scan starts
    /// where the last one found none, so the whole text is scanned about once
    /// per kind.
    fn scan(&mut self, from: usize, at_end: bool) -> (Option<Found>, usize) {
        let env = &self.envelope;
        let text = &self.pending[from..];
        let base = self.consumed + from;
        let header_len = env.header_prefix.len() + MAX_NAME_LEN + env.call_begin.len();
        let longest = |literals: &[String]| literals.iter().map(String::len).max().unwrap_or(0);
        let kinds: Vec<(usize, usize)> = match self.region {
            Region::Between => vec![
                (0, env.reasoning_open.len()),
                (1, env.answer_open.len()),
                (2, header_len),
            ],
            Region::Reasoning => vec![(3, longest(&env.reasoning_closes))],
            Region::Answer => vec![(4, longest(&env.answer_closes))],
            Region::Call => vec![(5, longest(&env.call_closes))],
        };
        let mut found = Vec::new();
        for (kind, longest) in kinds {
            let skip = char_floor(text, self.clear[kind].saturating_sub(base));
            let rest = &text[skip..];
            let hit = match kind {
                0 => leftmost_literal(
                    rest,
                    std::slice::from_ref(&env.reasoning_open),
                    at_end,
                    Some(Region::Reasoning),
                ),
                1 => leftmost_literal(
                    rest,
                    std::slice::from_ref(&env.answer_open),
                    at_end,
                    Some(Region::Answer),
                ),
                2 => leftmost_header(rest, &env.header_prefix, &env.call_begin, at_end),
                3 => leftmost_literal(rest, &env.reasoning_closes, at_end, None),
                4 => leftmost_literal(rest, &env.answer_closes, at_end, None),
                _ => leftmost_literal(rest, &env.call_closes, at_end, None),
            }
            .map(|f| Found {
                start: f.start + skip,
                end: f.end + skip,
                ..f
            });
            self.clear[kind] = base
                + match &hit {
                    Some(f) => f.start,
                    None => char_floor(text, text.len().saturating_sub(longest)),
                };
            found.extend(hit);
        }
        let hold = found
            .iter()
            .filter(|f| f.pending)
            .map(|f| f.start)
            .min()
            .unwrap_or(text.len());
        // The earliest start wins, the longest on a tie; one at or after a
        // pending delimiter waits, since that one may turn out to win.
        let best = found
            .into_iter()
            .filter(|f| !f.pending && f.start < hold)
            .min_by_key(|f| (f.start, std::cmp::Reverse(f.end - f.start)));
        (best, hold)
    }

    fn route(&mut self, text: &str, out: &mut Vec<Event>) {
        let written = self.written(text);
        if self.region == Region::Call && self.parse_tool_calls {
            // A call the prompt began is read whole, its prompt part included.
            self.call_body.push_str(text);
            return;
        }
        if written.is_empty() {
            return;
        }
        let text = written.to_string();
        match self.region {
            Region::Between => {}
            Region::Reasoning => out.push(Event::ReasoningDelta { text }),
            Region::Answer | Region::Call => out.push(Event::ContentDelta { text }),
        }
    }

    fn open(&mut self, region: Region, header: &str, out: &mut Vec<Event>) {
        let written = self.written(header);
        self.region = region;
        match region {
            Region::Reasoning => out.push(Event::ReasoningStart),
            Region::Call => {
                let name_start = self.envelope.header_prefix.len();
                let name_end = header.len() - self.envelope.call_begin.len();
                self.call_name = header[name_start..name_end].to_string();
                self.call_body.clear();
                if !self.parse_tool_calls && !written.is_empty() {
                    // With calls unread, the message passes through whole.
                    out.push(Event::ContentDelta {
                        text: written.to_string(),
                    });
                }
            }
            Region::Answer | Region::Between => {}
        }
    }

    /// Closes the open region; `closer` is empty at the end of the output.
    fn close(&mut self, closer: &str, out: &mut Vec<Event>) {
        let written = self.written(closer);
        match self.region {
            Region::Reasoning => out.push(Event::ReasoningEnd),
            Region::Call if self.parse_tool_calls => self.emit_call(closer.is_empty(), out),
            Region::Call if !written.is_empty() => out.push(Event::ContentDelta {
                text: written.to_string(),
            }),
            Region::Call | Region::Answer | Region::Between => {}
        }
        self.region = Region::Between;
    }

    fn emit_call(&mut self, cut_off: bool, out: &mut Vec<Event>) {
        let index = CallIndex(self.calls);
        self.calls += 1;
        let mut arguments = Map::new();
        if self.held.contains(&self.call_name) {
            if !self.refs.contains_key(&self.call_name) {
                let built = self
                    .schemas
                    .get(&self.call_name)
                    .map(|schema| bounded_ref_index(schema, &mut self.held_budget))
                    .unwrap_or_default();
                self.refs.insert(self.call_name.clone(), built);
            }
            let refs = &self.refs[&self.call_name];
            let schema = self.schemas.get(&self.call_name);
            // A root `$ref` names the object whose properties the tags spell.
            let object = schema.map(|schema| resolve_ref(schema, refs));
            for (key, raw) in parameters(&self.call_body, &self.envelope) {
                let value =
                    match schema.zip(object.and_then(|object| property_schema(object, &key))) {
                        Some((root, property)) => {
                            let reading = self
                                .readings
                                .entry(std::ptr::from_ref(property).addr())
                                .or_insert_with(|| Reading::of(property, refs));
                            as_written(&raw, reading, property, root)
                        }
                        None => coerce(&raw, &[]),
                    };
                arguments.insert(key, value);
            }
        } else {
            // No grammar held this call, so it reads as the reference reads
            // loose text: by each declared property's `type`.
            let properties = self
                .schemas
                .get(&self.call_name)
                .and_then(|schema| schema.get("properties"))
                .and_then(Value::as_object);
            for (key, raw) in parameters(&self.call_body, &self.envelope) {
                let types = properties
                    .and_then(|p| p.get(&key))
                    .map(declared_types)
                    .unwrap_or_default();
                arguments.insert(key, coerce(&raw, &types));
            }
        }
        out.push(Event::ToolCallStart { index });
        out.push(Event::ToolCallName {
            index,
            name: self.call_name.clone(),
        });
        out.push(Event::ToolCallArgsDelta {
            index,
            text: Value::Object(arguments).to_string(),
        });
        // A call the output stopped inside is reported, as the reference
        // reports it, but flagged: no close confirms it is whole. A terminator
        // that is not a call close, `<|return|>`, confirms nothing.
        let partial = cut_off
            && !self
                .held_terminator
                .as_ref()
                .is_some_and(|t| self.envelope.call_closes.contains(t));
        out.push(Event::ToolCallEnd { index, partial });
    }

    /// The rest of a close the output stopped in after its region's own
    /// marker, when only the message start is missing. A call passed through
    /// as content is not completed: its close would reach the client as text
    /// the output never had, which the reference does pass through.
    fn closer_rest(&self) -> Option<String> {
        let closes = match self.region {
            Region::Reasoning => &self.envelope.reasoning_closes,
            Region::Call if self.parse_tool_calls => &self.envelope.call_closes,
            Region::Call | Region::Answer | Region::Between => return None,
        };
        let anchor = self.envelope.message_start.as_str();
        closes
            .iter()
            .filter(|close| close.ends_with(anchor) && close.as_str() != anchor)
            .find_map(|close| {
                (close.len() - anchor.len()..close.len())
                    .rev()
                    .filter(|&cut| close.is_char_boundary(cut))
                    .find(|&cut| self.pending.ends_with(&close[..cut]))
                    .map(|cut| close[cut..].to_string())
            })
    }
}

impl StreamingParser for HarmonyWalker {
    fn push(&mut self, piece: &Piece) -> Vec<Event> {
        let mut out = Vec::new();
        if let Some(held) = self.held_terminator.take() {
            self.feed(&held, &mut out);
        }
        if let Some(terminator) = self.terminator(piece) {
            self.held_terminator = Some(terminator);
            return out;
        }
        if let Piece::Text { text } = piece {
            self.feed(text, &mut out);
        }
        out
    }

    fn finish(mut self: Box<Self>) -> Vec<Event> {
        let mut out = Vec::new();
        if let Some(rest) = self.closer_rest() {
            self.feed(&rest, &mut out);
        }
        self.process(&mut out, true);
        out
    }
}

/// The leftmost of `literals` in `text`, whole or (before the end of the
/// output) cut off by the end of `text`.
/// The largest char boundary of `text` at or below `at`.
fn char_floor(text: &str, at: usize) -> usize {
    let mut at = at.min(text.len());
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    at
}

fn leftmost_literal(
    text: &str,
    literals: &[String],
    at_end: bool,
    opens: Option<Region>,
) -> Option<Found> {
    text.char_indices().find_map(|(start, _)| {
        let rest = &text[start..];
        let whole = literals
            .iter()
            .filter(|literal| rest.starts_with(literal.as_str()))
            .map(String::len)
            .max();
        if let Some(len) = whole {
            return Some(Found {
                start,
                end: start + len,
                pending: false,
                opens,
            });
        }
        let cut_off = !at_end
            && literals
                .iter()
                .any(|literal| literal.len() > rest.len() && literal.starts_with(rest));
        cut_off.then_some(Found {
            start,
            end: text.len(),
            pending: true,
            opens,
        })
    })
}

/// The leftmost `prefix NAME begin` call header in `text`, `NAME` one to
/// [`MAX_NAME_LEN`] bytes that are neither whitespace nor `<`. A whole header
/// at the end of the text is pending: the reference's pattern could still
/// match more.
fn leftmost_header(text: &str, prefix: &str, begin: &str, at_end: bool) -> Option<Found> {
    let pending = |start| Found {
        start,
        end: text.len(),
        pending: true,
        opens: Some(Region::Call),
    };
    for (start, _) in text.char_indices() {
        let rest = &text[start..];
        if rest.len() < prefix.len() {
            if !at_end && prefix.starts_with(rest) {
                return Some(pending(start));
            }
            continue;
        }
        let Some(after) = rest.strip_prefix(prefix) else {
            continue;
        };
        let name_len = after
            .find(|c: char| c.is_whitespace() || c == '<')
            .unwrap_or(after.len());
        if name_len > MAX_NAME_LEN {
            continue;
        }
        let tail = &after[name_len..];
        if tail.is_empty() {
            if !at_end {
                return Some(pending(start));
            }
            continue;
        }
        if name_len == 0 {
            continue;
        }
        if tail.starts_with(begin) {
            let end = start + prefix.len() + name_len + begin.len();
            return Some(Found {
                start,
                end,
                pending: !at_end && end == text.len(),
                opens: Some(Region::Call),
            });
        }
        if !at_end && begin.starts_with(tail) {
            return Some(pending(start));
        }
    }
    None
}

/// A call body's `(key, raw value)` parameters, in order: `param_prefix KEY
/// param_suffix VALUE`, the value running to the first `param_close`, or to
/// the newline before the next parameter when its close is missing.
fn parameters(body: &str, env: &HarmonyEnvelope) -> Vec<(String, String)> {
    let prefix = env.param_prefix.as_str();
    let suffix = env.param_suffix.as_str();
    let close = env.param_close.as_str();
    // The close's lead before its tag (`\n` before `</rfl:parameter>`) also
    // ends a value the next parameter follows without a close.
    let lead = &close[..close.find('<').unwrap_or(0)];
    let key_end = suffix.chars().next().unwrap_or('"');
    // Where a value can end and where a key can, found once, so each
    // parameter looks its own up rather than rescanning the rest of the body.
    let ends: Vec<(usize, usize)> = body
        .match_indices(if lead.is_empty() { close } else { lead })
        .filter_map(|(end, _)| {
            if body[end..].starts_with(close) {
                Some((end, end + close.len()))
            } else if !lead.is_empty() && body[end + lead.len()..].starts_with(prefix) {
                Some((end, end + lead.len()))
            } else {
                None
            }
        })
        .collect();
    let quotes: Vec<usize> = body.match_indices(key_end).map(|(at, _)| at).collect();
    let first_from = |positions: &[usize], from: usize| {
        positions
            .get(positions.partition_point(|&at| at < from))
            .copied()
    };
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(offset) = body[at..].find(prefix) {
        let start = at + offset;
        at = start + prefix.chars().next().map_or(1, char::len_utf8);
        let key_start = start + prefix.len();
        let Some(key_stop) = first_from(&quotes, key_start) else {
            continue;
        };
        let key_len = key_stop - key_start;
        let value_start = key_start + key_len + suffix.len();
        if key_len == 0 || !body[key_start + key_len..].starts_with(suffix) {
            continue;
        }
        let found = ends.partition_point(|&(end, _)| end < value_start);
        if let Some(&(end, next)) = ends.get(found) {
            out.push((
                body[key_start..key_start + key_len].to_string(),
                body[value_start..end].to_string(),
            ));
            at = next;
        }
    }
    out
}

/// The types a parameter schema declares, its `anyOf`/`oneOf` branches'
/// included, in order, plus `null` for `nullable: true`. Only `type` declares
/// one: an untyped `enum` or `const` leaves its value text, as the reference
/// reads it.
fn declared_types(schema: &Value) -> Vec<JsonType> {
    let mut types = if schema.get("type").is_some() {
        schema_types(schema)
    } else {
        Vec::new()
    };
    for union in ["anyOf", "oneOf"] {
        if let Some(branches) = schema.get(union).and_then(Value::as_array) {
            types.extend(branches.iter().flat_map(declared_types));
        }
    }
    if schema.get("nullable") == Some(&Value::Bool(true)) && !types.contains(&JsonType::Null) {
        types.push(JsonType::Null);
    }
    types
}

/// How the grammar spells a held parameter's value, as `channel_values::split`
/// does: the types it writes as JSON, once each and in order, and the text it
/// takes bare. A `$ref` declares its target's types, and an untyped `enum` or
/// `const` its values', so what the grammar held to JSON reads back as JSON
/// rather than as its text.
#[derive(Debug, PartialEq)]
struct Reading {
    types: Vec<JsonType>,
    bare: Option<BareString>,
}

impl Reading {
    fn of(schema: &Value, index: &BTreeMap<String, Value>) -> Self {
        let mut types = Vec::new();
        spell(schema, index, 0, &mut HashSet::new(), &mut types);
        Reading {
            types,
            bare: split(schema, index).bare,
        }
    }

    /// Whether the grammar could have written `raw` as bare text.
    fn takes_bare(&self, raw: &str) -> bool {
        match &self.bare {
            Some(BareString::Any) => true,
            Some(BareString::Literals(literals)) => literals.iter().any(|literal| literal == raw),
            None => false,
        }
    }
}

/// A node reached twice spells nothing new, so it is read once: branches that
/// share a `$ref` would otherwise multiply at every level of the union.
fn spell(
    schema: &Value,
    index: &BTreeMap<String, Value>,
    depth: usize,
    seen: &mut HashSet<*const Value>,
    types: &mut Vec<JsonType>,
) {
    let schema = resolve_ref(schema, index);
    if !seen.insert(std::ptr::from_ref(schema)) {
        return;
    }
    for spelled in schema_types(schema) {
        if !types.contains(&spelled) {
            types.push(spelled);
        }
    }
    let unions = ["anyOf", "oneOf"]
        .into_iter()
        .filter_map(|union| schema.get(union).and_then(Value::as_array))
        .filter(|branches| !branches.is_empty() && depth < MAX_UNION_DEPTH);
    for branch in unions.flatten() {
        spell(branch, index, depth + 1, seen, types);
    }
    if schema.get("nullable") == Some(&Value::Bool(true)) && !types.contains(&JsonType::Null) {
        types.push(JsonType::Null);
    }
}

/// A value the grammar held to its schema, read as the grammar wrote it. It
/// writes a value of a type other than a string as JSON, so text that is a
/// JSON value of a declared type reads as that value where the schema admits
/// it, decided with its references followed. Text the grammar could also have
/// written bare is that string where the JSON reading is decided invalid, as
/// written (`0` beside `false` in an enum, `70000` beside a bounded integer
/// branch); one the check cannot decide, a `format` or a `pattern`, keeps the
/// JSON the model most likely meant. Python's `None` reads as `null` where the schema takes one and
/// lists no `"None"`, as the reference reads it. Text neither spelling
/// admits keeps the lenient reading.
fn as_written(raw: &str, reading: &Reading, property: &Value, root: &Value) -> Value {
    let text = raw.trim();
    let bare = reading.takes_bare(raw);
    let listed_none = matches!(
        &reading.bare,
        Some(BareString::Literals(literals)) if literals.iter().any(|literal| literal == "None")
    );
    if text == "None" && reading.types.contains(&JsonType::Null) && !listed_none {
        return Value::Null;
    }
    let json = serde_json::from_str::<Value>(text)
        .ok()
        .filter(|value| declares(&reading.types, value));
    match json {
        Some(value) => match validate_resolved(property, root, &value) {
            Verdict::Invalid if bare => Value::String(raw.to_string()),
            _ => value,
        },
        None if bare => Value::String(raw.to_string()),
        None => coerce(raw, &written_first(raw, &reading.types)),
    }
}

/// Whether a number is one an integer type holds as the grammar writes it:
/// no fraction and no negative exponent, however large.
fn integral(number: &Number) -> bool {
    if number.is_i64() || number.is_u64() {
        return true;
    }
    let text = number.to_string();
    !text.contains('.') && !text.contains("e-") && !text.contains("E-")
}

/// Whether `types` declares the JSON type of `value`, other than a string.
fn declares(types: &[JsonType], value: &Value) -> bool {
    match value {
        Value::Null => types.contains(&JsonType::Null),
        Value::Bool(_) => types.contains(&JsonType::Boolean),
        Value::Number(number) => {
            types.contains(&JsonType::Number)
                || (integral(number) && types.contains(&JsonType::Integer))
        }
        Value::Array(_) => types.contains(&JsonType::Array),
        Value::Object(_) => types.contains(&JsonType::Object),
        Value::String(_) => false,
    }
}

/// `types` with the one `raw` is written in as JSON first, when it is
/// declared. The grammar writes a value it holds to JSON as JSON, so the `0`
/// it wrote beside a boolean reads as that integer; the lenient readings
/// still apply to text JSON does not type.
fn written_first(raw: &str, types: &[JsonType]) -> Vec<JsonType> {
    let written: &[JsonType] = match serde_json::from_str::<Value>(raw.trim()) {
        Ok(Value::Null) => &[JsonType::Null],
        Ok(Value::Bool(_)) => &[JsonType::Boolean],
        Ok(Value::Number(number)) if integral(&number) => &[JsonType::Integer, JsonType::Number],
        Ok(Value::Number(_)) => &[JsonType::Number],
        Ok(Value::Array(_)) => &[JsonType::Array],
        Ok(Value::Object(_)) => &[JsonType::Object],
        Ok(Value::String(_)) | Err(_) => &[],
    };
    let mut ordered = types.to_vec();
    if let Some(at) = written
        .iter()
        .find_map(|t| ordered.iter().position(|declared| declared == t))
    {
        let first = ordered.remove(at);
        ordered.insert(0, first);
    }
    ordered
}

/// Reads a raw value as the first declared type its text parses as, and as
/// the text itself when none does; a `string` type never needs reading.
fn coerce(raw: &str, types: &[JsonType]) -> Value {
    let text = raw.trim();
    types
        .iter()
        .find_map(|t| match t {
            // Exact or not at all: past u64 an integer stays text, and a float
            // reads only when it is a whole number an integer type holds.
            JsonType::Integer => text
                .parse::<i64>()
                .ok()
                .map(Value::from)
                .or_else(|| text.parse::<u64>().ok().map(Value::from))
                .or_else(|| {
                    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
                    if digits.bytes().all(|b| b.is_ascii_digit()) {
                        return None;
                    }
                    text.parse::<f64>().ok().and_then(exact_integer)
                }),
            // A whole number written without a point reads as an integer.
            JsonType::Number => text
                .parse::<f64>()
                .ok()
                .filter(|f| f.is_finite())
                .and_then(|f| {
                    if f.fract() == 0.0 && !raw.contains('.') {
                        exact_integer(f).or_else(|| Number::from_f64(f).map(Value::Number))
                    } else {
                        Number::from_f64(f).map(Value::Number)
                    }
                }),
            JsonType::Boolean => match text.to_ascii_lowercase().as_str() {
                "true" | "1" => Some(Value::Bool(true)),
                "false" | "0" => Some(Value::Bool(false)),
                _ => None,
            },
            JsonType::Null => matches!(text, "null" | "None").then_some(Value::Null),
            JsonType::Object => serde_json::from_str::<Value>(raw)
                .ok()
                .filter(Value::is_object),
            JsonType::Array => serde_json::from_str::<Value>(raw)
                .ok()
                .filter(Value::is_array),
            JsonType::String => None,
        })
        .unwrap_or_else(|| Value::String(raw.to_string()))
}

/// A whole float's integer, where an i64 or a u64 holds it exactly.
fn exact_integer(f: f64) -> Option<Value> {
    const TWO_63: f64 = 9_223_372_036_854_775_808.0;
    const TWO_64: f64 = 18_446_744_073_709_551_616.0;
    if f.fract() != 0.0 {
        None
    } else if (-TWO_63..TWO_63).contains(&f) {
        Some(Value::from(f as i64))
    } else if (0.0..TWO_64).contains(&f) {
        Some(Value::from(f as u64))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::value::ref_index;

    #[test]
    fn values_read_as_the_first_declared_type_that_parses() {
        use JsonType::{Array, Boolean, Integer, Null, Number, Object, String};
        let cases = [
            ("5", &[String, Integer][..], "5"),
            (" 7 ", &[Integer], "7"),
            ("3.0", &[Integer], "3"),
            ("3.5", &[Integer], r#""3.5""#),
            ("1e5", &[Integer], "100000"),
            ("-9223372036854775808", &[Integer], "-9223372036854775808"),
            ("18446744073709551615", &[Integer], "18446744073709551615"),
            (
                "18446744073709551616",
                &[Integer],
                r#""18446744073709551616""#,
            ),
            ("1e30", &[Integer], r#""1e30""#),
            ("1e5", &[Number], "100000"),
            ("2.50", &[Number], "2.5"),
            ("nan", &[Number], r#""nan""#),
            ("TRUE", &[Boolean], "true"),
            ("0", &[Boolean], "false"),
            ("None", &[Null], "null"),
            ("[1, 2]", &[Object, Array], "[1,2]"),
            ("abc", &[Integer, Null], r#""abc""#),
        ];
        for (raw, types, expected) in cases {
            assert_eq!(
                coerce(raw, types).to_string(),
                expected,
                "{raw:?} as {types:?}"
            );
        }
    }

    fn types_of(schema: &Value, index: &BTreeMap<String, Value>) -> Vec<JsonType> {
        let mut types = Vec::new();
        spell(schema, index, 0, &mut HashSet::new(), &mut types);
        types
    }

    #[test]
    fn a_reading_types_unions_and_nullable() {
        let schema = json!({"type": "string", "anyOf": [{"type": "integer"}], "nullable": true});
        assert_eq!(
            types_of(&schema, &BTreeMap::new()),
            [JsonType::String, JsonType::Integer, JsonType::Null]
        );
    }

    /// The types and bare text the grammar spells a value as, so a value it
    /// held to JSON reads back typed.
    #[test]
    fn a_reading_follows_refs_and_literals() {
        let none = BTreeMap::new();
        assert_eq!(
            Reading::of(&json!({"enum": [1, "a", 2]}), &none),
            Reading {
                types: vec![JsonType::Integer, JsonType::String],
                bare: Some(BareString::Literals(vec!["a".into()]))
            }
        );
        assert_eq!(
            Reading::of(&json!({"const": true}), &none),
            Reading {
                types: vec![JsonType::Boolean],
                bare: None
            }
        );
        let root = json!({"$defs": {"Address": {"type": "object"}}});
        let optional = json!({"anyOf": [{"$ref": "#/$defs/Address"}, {"type": "null"}]});
        assert_eq!(
            Reading::of(&optional, &ref_index(&root)),
            Reading {
                types: vec![JsonType::Object, JsonType::Null],
                bare: None
            }
        );
    }

    /// Text the grammar could have written bare stays that text unless its
    /// JSON reading is decided valid; JSON alone reads as JSON; Python's
    /// `None` is `null` where the schema lists no `"None"`; and an integer
    /// past `u64` or written with an exponent is still an integer.
    #[test]
    fn a_held_value_reads_as_written() {
        let root = json!({"$defs": {"Port": {"type": "integer", "minimum": 1, "maximum": 65535}}});
        let index = ref_index(&root);
        let read = |schema: &Value, raw: &str| {
            as_written(raw, &Reading::of(schema, &index), schema, &root)
        };
        let target = json!({"anyOf": [{"type": "string"}, {"$ref": "#/$defs/Port"}]});
        assert_eq!(read(&target, "70000"), json!("70000"));
        assert_eq!(read(&target, "80"), json!(80));
        let dates = json!({"anyOf": [{"type": "string"},
            {"type": "array", "items": {"type": "string", "format": "date-time"}}]});
        assert_eq!(
            read(&dates, r#"["2026-11-04T00:00:00Z"]"#),
            json!(["2026-11-04T00:00:00Z"])
        );
        assert_eq!(
            read(&json!({"type": ["string", "null"]}), "None"),
            Value::Null
        );
        assert_eq!(
            read(&json!({"enum": ["None", null]}), "None"),
            json!("None")
        );
        assert_eq!(read(&json!({"enum": ["0", false]}), "0"), json!("0"));
        assert_eq!(read(&json!({"enum": ["0", false]}), "false"), json!(false));
        let big = read(&json!({"type": "integer"}), "123456789012345678901");
        assert!(big.is_number(), "{big}");
        assert!(read(&json!({"type": "integer"}), "1e20").is_number());
    }

    /// A value the grammar wrote as JSON reads as the type it was written in,
    /// whatever order the schema declares its types in; text JSON does not
    /// type keeps the lenient readings.
    #[test]
    fn a_json_value_reads_as_written() {
        use JsonType::{Boolean, Integer, Null, Number, String};
        assert_eq!(written_first("0", &[Boolean, Integer]), [Integer, Boolean]);
        assert_eq!(
            coerce("0", &written_first("0", &[Boolean, Integer])),
            json!(0)
        );
        assert_eq!(written_first("2", &[Boolean, Number]), [Number, Boolean]);
        assert_eq!(
            written_first("TRUE", &[Integer, Boolean]),
            [Integer, Boolean]
        );
        assert_eq!(
            coerce("None", &written_first("None", &[String, Null])),
            Value::Null
        );
    }

    /// The reference reads loose text by `type` alone: an untyped enum stays
    /// text.
    #[test]
    fn declared_types_read_type_alone() {
        assert!(declared_types(&json!({"enum": [1, 2]})).is_empty());
        assert_eq!(
            declared_types(&json!({"anyOf": [{"type": "integer"}, {"$ref": "#/$defs/A"}]})),
            [JsonType::Integer]
        );
    }

    /// Branches that share a `$ref` are read once, so a union that fans out
    /// through its own definitions costs what the schema holds, not its
    /// branch count raised to the depth bound.
    #[test]
    fn a_reading_types_each_definition_once() {
        let looped = json!({"$defs": {"L": {"anyOf": [
            {"$ref": "#/$defs/L"}, {"$ref": "#/$defs/L"},
            {"$ref": "#/$defs/L"}, {"$ref": "#/$defs/L"}]}}});
        assert!(types_of(&json!({"$ref": "#/$defs/L"}), &ref_index(&looped)).is_empty());
        let mut defs = serde_json::Map::new();
        for level in 0..MAX_UNION_DEPTH {
            let next = json!({"$ref": format!("#/$defs/d{}", level + 1)});
            defs.insert(
                format!("d{level}"),
                json!({"anyOf": [next, next, next, next]}),
            );
        }
        defs.insert(format!("d{MAX_UNION_DEPTH}"), json!({"type": "integer"}));
        let fanned = json!({ "$defs": defs });
        assert_eq!(
            types_of(&json!({"$ref": "#/$defs/d0"}), &ref_index(&fanned)),
            [JsonType::Integer]
        );
    }

    /// Resuming a prompt tail scans it about once per delimiter kind, however
    /// many delimiters it holds: a scan picks up where the last found none,
    /// and the text read leaves the buffer once.
    #[test]
    fn a_long_prompt_tail_resumes_in_one_pass() {
        let spec = crate::spec_from_json(crate::specs::BEAM).expect("loads");
        let crate::envelope::Envelope::Harmony(envelope) = spec.envelope() else {
            panic!("Beam is a Harmony surface");
        };
        let cycle = "<|channel|>final<|message|>x<|end|>";
        let tail = format!("<|start|>assistant{}", cycle.repeat(20_000));
        let walker = HarmonyWalker::new(
            envelope.clone(),
            InitialReasoningState::Inactive,
            true,
            BTreeMap::new(),
            BTreeSet::new(),
            Some(&tail),
        );
        assert!(
            walker.pending.len() < cycle.len(),
            "{}",
            walker.pending.len()
        );
    }

    /// A body whose parameters never close is split in one pass: each value
    /// looks up where it can end rather than rescanning the rest.
    #[test]
    fn unclosed_parameters_split_in_one_pass() {
        let spec = crate::spec_from_json(crate::specs::BEAM).expect("loads");
        let crate::envelope::Envelope::Harmony(envelope) = spec.envelope() else {
            panic!("Beam is a Harmony surface");
        };
        let body = "<rfl:parameter name=\"a\">\nx".repeat(50_000);
        assert!(parameters(&body, envelope).is_empty());
        let closed = "<rfl:parameter name=\"a\">\n1\n</rfl:parameter>";
        assert_eq!(parameters(&format!("{body}{closed}"), envelope).len(), 1);
    }

    /// A ` to=` run that outgrows any name stops being held, so a degenerate
    /// turn is not buffered and rescanned token after token.
    #[test]
    fn a_name_past_the_cap_is_not_held() {
        let spec = crate::spec_from_json(crate::specs::BEAM).expect("loads");
        let crate::envelope::Envelope::Harmony(envelope) = spec.envelope() else {
            panic!("Beam is a Harmony surface");
        };
        let mut walker = HarmonyWalker::new(
            envelope.clone(),
            InitialReasoningState::Inactive,
            true,
            BTreeMap::new(),
            BTreeSet::new(),
            None,
        );
        walker.push(&Piece::Text {
            text: " to=".into(),
        });
        for _ in 0..=MAX_NAME_LEN {
            walker.push(&Piece::Text { text: "x".into() });
        }
        assert!(walker.pending.is_empty(), "{} held", walker.pending.len());
    }
}
