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

//! The channel walker: one channelled turn, each channel opened by a
//! recipient header (Muse Glimmer's shape).
//!
//! ```text
//! [text] to=NAME <|message|> BODY <|eom|> [text] to=NAME <|message|> …
//! ```
//!
//! Two state machines, the way MAX's own Muse parser pair splits the work.
//! The channel layer routes by recipient: `to=self` bodies are reasoning,
//! `to=user` or no name is the answer, anything else is a tool channel, and
//! a header the model writes mid-body (no `<|eom|>` first) is caught by
//! holding back body text that may still grow into one. The tool layer
//! reads a tool channel over the content stream the way MAX's tool parser
//! does: text before the section's opening is content; past it only
//! `<atem:invoke name="…">` … `</atem:invoke>` pairs carry calls, and the
//! bytes between them — the section's own close included — are dropped.
//!
//! Where the reference readings disagree, MAX's pinned Muse Glimmer readings
//! win and vLLM's Muse parser wins elsewhere; the walker departs from main's
//! reading only where main lost answer text.

use std::collections::BTreeMap;

use formatspec_wire::TokenId;
use serde_json::Value;

use super::calls::CallStream;
use crate::{
    envelope::{ChannelEnvelope, XmlInvokeCall},
    events::{Event, Piece, StreamingParser},
    plan::channel_values::split,
    scan::max_partial_suffix,
    value::{
        MAX_DEPTH, decode_value,
        parameter_schema::validate::{Verdict, validate},
        property_schema, ref_index, resolve_ref,
    },
};

/// A header longer than this without its begin marker is not one.
const MAX_HEADER_LEN: usize = 512;

/// One channel, by recipient.
#[derive(Clone, PartialEq)]
enum Channel {
    /// The reasoning channel: its body is reasoning.
    Reasoning,
}

/// Where the tool layer sits inside a tool channel's body.
#[derive(Clone, PartialEq)]
enum ToolRegion {
    /// Before the section: body text still flows as content.
    Before,
    /// Inside the section, between invokes: everything until the next head
    /// or the section's close is dropped.
    Inside,
    /// Inside an invoke: `buf` is its body, `open` its unclosed tags, `scan`
    /// where the last pass stopped — the body is re-scanned as text arrives,
    /// and a pass that restarts at 0 would re-open every tag it already saw.
    InInvoke { scan: usize },
}

#[derive(Clone, PartialEq)]
enum State {
    /// Between channels. `buf` holds text that may still grow into a header.
    Content,
    /// A header is being written: everything accumulates, nothing emits.
    Header,
    /// Inside a channel. `buf` holds the held-back header candidate of a
    /// reasoning or answer body, or a tool body before its section.
    In(Channel),
    /// Inside a tool channel's region. `buf` is the region's text.
    Tool(ToolRegion),
}

pub(super) struct ChannelWalker {
    envelope: ChannelEnvelope,
    call: XmlInvokeCall,
    state: State,
    buf: String,
    calls: CallStream,
    /// The pending events an announce staged, released when the invoke
    /// produces its first arguments: the walker announces at the invoke head,
    /// as MAX's parser does.
    staged: Vec<Event>,
    /// `<atem:invoke name="`, the head every invoke starts with, namespace included.
    head: String,
    /// The close-tag form of the namespace, `</atem:`; Muse's template writes
    /// `</atem:parameter>` — the namespace is behind the slash — so a scan
    /// for the namespace alone would miss every close tag.
    close_ns: String,
    /// The tag name in `call.invoke_close`, which an unmatched close is compared against.
    close_name: String,
    /// The names of the tags open in the current invoke body, innermost last.
    open: Vec<String>,
    reasoning_open: bool,
    /// The answer channel's state. A request with tools reads it through the
    /// tool layer, as MAX's tool parser reads the whole content stream: a
    /// forced call after `<|eom|>` arrives as a bare section, no header.
    answer: State,
    /// The declared parameter schemas, by function name, that type each value.
    schemas: BTreeMap<String, Value>,
    /// The function the open invoke names.
    invoke: String,
    /// Whether a call was announced: from then on, whitespace-only content waits.
    called: bool,
    /// Whitespace after a call, held until text follows it: MAX's tool parser
    /// reports content only when it is more than whitespace.
    held_space: String,
}

impl ChannelWalker {
    #[must_use]
    pub(super) fn new(envelope: ChannelEnvelope) -> Self {
        let head = format!("{}{}", envelope.ns_text, envelope.call.invoke_prefix);
        let close_ns = format!(
            "</{}",
            envelope
                .ns_text
                .strip_prefix('<')
                .unwrap_or(&envelope.ns_text)
        );
        // The invoke's own close tag, which the body's unmatched close is
        // compared against: `</atem:invoke>` read past its namespace.
        let close_name = envelope
            .call
            .invoke_close
            .strip_prefix(close_ns.as_str())
            .unwrap_or(&envelope.call.invoke_close)
            .split('>')
            .next()
            .unwrap_or_default()
            .to_string();
        let calls = CallStream::new(false);
        let call = envelope.call.clone();
        Self {
            envelope,
            call,
            staged: Vec::new(),
            state: State::Content,
            buf: String::new(),
            calls,
            head,
            close_ns,
            close_name,
            open: Vec::new(),
            reasoning_open: false,
            answer: State::Content,
            schemas: BTreeMap::new(),
            invoke: String::new(),
            called: false,
            held_space: String::new(),
        }
    }

    /// The seed's initial state decides where generation begins: a turn whose
    /// prompt ended mid-header starts in the header, one resolved outside
    /// reasoning starts in the answer, and one seeded inside an open
    /// reasoning channel starts in its body.
    #[must_use]
    pub(super) fn seeded(
        envelope: ChannelEnvelope,
        initial: crate::reasoning::InitialReasoningState,
        parse_tool_calls: bool,
        schemas: BTreeMap<String, Value>,
    ) -> Self {
        let mut walker = Self::new(envelope);
        walker.schemas = schemas;
        if parse_tool_calls {
            walker.answer = State::Tool(ToolRegion::Before);
        }
        match initial {
            crate::reasoning::InitialReasoningState::ModelDecides => {
                walker.state = State::Header;
            }
            crate::reasoning::InitialReasoningState::Active => {
                walker.state = State::In(Channel::Reasoning);
            }
            crate::reasoning::InitialReasoningState::Inactive => {
                walker.state = walker.answer.clone();
            }
        }
        walker.reasoning_open = matches!(initial, crate::reasoning::InitialReasoningState::Active);
        walker
    }

    /// The longest suffix of `buf` that may still grow into a bare
    /// `header_prefix NAME` header, as MAX's reasoning parser holds one back.
    /// Probes only char boundaries: generation can be any UTF-8, so an
    /// offset inside a code point would make the slice itself a panic.
    fn held_header(&self) -> usize {
        let buf = self.buf.as_str();
        let bare = self.envelope.header_prefix.trim_start();
        for at in buf
            .char_indices()
            .map(|(at, _)| at)
            .chain(std::iter::once(buf.len()))
        {
            let candidate = &buf[at..];
            let after_ws = candidate.trim_start();
            let is_candidate = after_ws.is_empty()
                || bare.starts_with(after_ws)
                || after_ws
                    .strip_prefix(bare)
                    .is_some_and(|name| !name.is_empty())
                || (after_ws.starts_with(bare) && after_ws.len() == bare.len());
            if is_candidate {
                return buf.len() - at;
            }
        }
        0
    }

    /// Emits body text as content, holding back a tail that may still grow
    /// into a bare header. The tool channel does not take this path: its body
    /// belongs to the tool layer.
    fn settle(&mut self, out: &mut Vec<Event>) {
        if !matches!(self.state, State::In(Channel::Reasoning)) {
            let hold = self.held_header();
            let emit_to = self.buf.len() - hold;
            if emit_to > 0 {
                let text: String = self.buf.drain(..emit_to).collect();
                self.content(&text, out);
            }
            return;
        }
        // Reasoning holds the same bare-header candidate the content state
        // does: the model may leave the channel without `<|eom|>` and write a
        // ` to=NAME` header straight into its body, which the begin id then
        // resolves. MAX's reasoning parser holds it the same way.
        let hold = self.held_header();
        let emit_to = self.buf.len() - hold;
        if emit_to > 0 {
            let text: String = self.buf.drain(..emit_to).collect();
            self.emit_reasoning(&text, out);
        }
    }

    /// Emits answer text. Unlike the other walkers' rule, content after a
    /// call is still content: each channel is its own message, so a `to=user`
    /// answer after a tool channel is the turn's answer, as the reference
    /// engine reads it.
    fn content(&mut self, text: &str, out: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        if self.called && text.trim().is_empty() {
            self.held_space.push_str(text);
            return;
        }
        let text = std::mem::take(&mut self.held_space) + text;
        self.calls.note_content(&text);
        out.push(Event::ContentDelta { text });
    }

    /// Whether header text is, or may still grow into, `[role] to=…`. Text
    /// that cannot is prose the model wrote with no header at all, which the
    /// reference engine answers with rather than dropping. A header that
    /// starts `to=` and then goes wrong stays framing, as MAX's Muse Glimmer
    /// parser reads it.
    fn may_become_header(&self, text: &str) -> bool {
        let role = self.envelope.message_role.as_str();
        let text = text.trim_start();
        if role.starts_with(text) {
            return true;
        }
        let text = text.strip_prefix(role).map_or(text, str::trim_start);
        let bare = self.envelope.header_prefix.trim_start();
        bare.starts_with(text) || text.starts_with(bare)
    }

    /// The answer in header text that turned out to be prose: the text less a
    /// leading role word, which is framing as `open_channel` reads it. `None`
    /// when nothing is left or the text reached `to=`, which stays framing.
    fn header_prose(&self, text: &str) -> Option<String> {
        let trimmed = text.trim_start();
        let prose = match trimmed.strip_prefix(self.envelope.message_role.as_str()) {
            Some(rest) if rest.is_empty() || rest.starts_with(char::is_whitespace) => {
                rest.trim_start()
            }
            _ => text,
        };
        let bare = self.envelope.header_prefix.trim_start();
        (!prose.trim().is_empty() && !prose.trim_start().starts_with(bare))
            .then(|| prose.to_string())
    }

    /// Routes text by the channel it belongs to.
    fn emit_reasoning(&mut self, text: &str, out: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        if !self.reasoning_open {
            self.reasoning_open = true;
            out.push(Event::ReasoningStart);
        }
        out.push(Event::ReasoningDelta {
            text: text.to_string(),
        });
    }

    /// Ends the open reasoning channel, if one is open.
    fn end_reasoning(&mut self, out: &mut Vec<Event>) {
        if self.reasoning_open {
            self.reasoning_open = false;
            out.push(Event::ReasoningEnd);
        }
    }

    /// The recipient a completed header names: `header_prefix` then a name,
    /// or the bare form without the leading space; `None` when it names
    /// nothing routable.
    fn recipient(&self, header: &str) -> Option<String> {
        // A message-start header leads with the role word: `assistant to=NAME`.
        let header = header
            .strip_prefix(self.envelope.message_role.as_str())
            .unwrap_or(header);
        let bare = self.envelope.header_prefix.trim_start();
        // The header may or may not carry the prefix's leading space; the reference parser's
        // own regex accepts both (`\s*to=NAME`).
        let after = header.strip_prefix(self.envelope.header_prefix.as_str());
        let after = after.or_else(|| header.trim_start().strip_prefix(bare))?;
        let name = after.trim();
        (!name.is_empty()
            && !name
                .bytes()
                .any(|b| b.is_ascii_whitespace() || matches!(b, b'<' | b'>')))
        .then(|| name.to_string())
    }

    /// Opens the channel a completed header names. the reference parser's own parser searches
    /// the header for `to=RECIPIENT` and treats `self` as reasoning,
    /// everything else as the content stream.
    fn open_channel(&mut self, header: &str, out: &mut Vec<Event>) {
        let named = (header.len() <= MAX_HEADER_LEN)
            .then(|| self.recipient(header))
            .flatten();
        match named.as_deref() {
            None => {
                // No recipient: the answer, header dropped.
                self.end_reasoning(out);
                self.state = self.answer.clone();
            }
            Some("self") => self.state = State::In(Channel::Reasoning),
            Some("user") => {
                self.end_reasoning(out);
                self.state = self.answer.clone();
            }
            Some(_) => {
                self.end_reasoning(out);
                self.state = State::Tool(ToolRegion::Before);
            }
        }
    }

    /// Opens the channel the recipient `name` routes to: the begin id
    /// resolved it, so no header text is re-read.
    fn open_named(&mut self, name: &str, out: &mut Vec<Event>) {
        match name {
            "self" => self.state = State::In(Channel::Reasoning),
            "user" => {
                self.end_reasoning(out);
                self.state = self.answer.clone();
            }
            _ => {
                self.end_reasoning(out);
                self.state = State::Tool(ToolRegion::Before);
            }
        }
    }

    /// Recovers the invoke whose body is `buf[..at]`, consuming through `through`.
    fn finish_invoke(&mut self, at: usize, through: usize, partial: bool, out: &mut Vec<Event>) {
        out.append(&mut std::mem::take(&mut self.staged));
        let (arguments, malformed) = flat_atem_parameters(
            &self.buf[..at],
            &self.envelope.ns_text,
            self.schemas.get(&self.invoke),
        );
        let index = self.calls.current();
        if !arguments.is_empty() {
            out.push(Event::ToolCallArgsDelta {
                index,
                text: arguments,
            });
        }
        out.push(Event::ToolCallEnd {
            index,
            partial: partial || malformed,
        });
        self.buf.drain(..through);
        self.open.clear();
        self.state = State::Tool(ToolRegion::Inside);
    }

    /// Scans the invoke body from `scan` for its end. ATEM tags spell their
    /// `<` inside the namespace (`<atem:parameter`) and their close as
    /// `</atem:parameter`, so the tag name starts right after the spelling —
    /// the section walker's `lex_tag` expects MiniMax's `NS<name>` form and
    /// cannot read this.
    fn scan_tool_body(&mut self, mut scan: usize) -> Result<(usize, usize, bool), usize> {
        let ns = self.envelope.ns_text.as_str();
        let close_ns = self.close_ns.as_str();
        loop {
            let open_at = self.buf[scan..].find(ns).map(|at| scan + at);
            let close_at = self.buf[scan..].find(close_ns).map(|at| scan + at);
            let Some(at) = [open_at, close_at].into_iter().flatten().min() else {
                break;
            };
            let closing = Some(at) == close_at;
            let spelling = if closing { close_ns } else { ns };
            let after = &self.buf[at + spelling.len()..];
            if !closing && self.head[ns.len()..].starts_with(after) {
                return Err(at);
            }
            let Some(gt) = after.bytes().take(MAX_HEADER_LEN).position(|b| b == b'>') else {
                if after.len() < MAX_HEADER_LEN {
                    return Err(at);
                }
                scan = at + spelling.len();
                continue;
            };
            let name = after[..gt].split_whitespace().next().unwrap_or_default();
            if name.is_empty() || name.contains(ns) {
                scan = at + spelling.len();
                continue;
            }
            scan = at + spelling.len() + gt + ">".len();
            if closing {
                if let Some(depth) = self.open.iter().rposition(|open| open == name) {
                    self.open.truncate(depth);
                } else if name == self.close_name {
                    let unbalanced = !self.open.is_empty();
                    return Ok((at, scan, unbalanced));
                }
            } else if self.open.len() < MAX_DEPTH {
                self.open.push(name.to_string());
            }
        }
        let hold = max_partial_suffix(&self.buf[scan..], &[ns, close_ns]);
        Err(self.buf.len() - hold)
    }

    /// A tool channel's body before its section: content, held back the way
    /// MAX's tool parser holds a partial section marker — plus the bare
    /// header the reasoning side holds, which arrives here as text too.
    fn settle_tool_before(&mut self, out: &mut Vec<Event>) {
        let markers = [self.envelope.section_begin.as_str()];
        let hold = max_partial_suffix(&self.buf, &markers);
        let hold = hold.max(self.held_header());
        let emit_to = self.buf.len() - hold;
        if emit_to > 0 {
            let text: String = self.buf.drain(..emit_to).collect();
            self.content(&text, out);
        }
    }

    /// Whether `buf` holds a complete section opening.
    fn section_open(&self) -> Option<usize> {
        self.buf.find(self.envelope.section_begin.as_str())
    }

    /// Drives the tool layer over `buf`.
    fn drain_tool(&mut self, out: &mut Vec<Event>) {
        loop {
            match self.state.clone() {
                State::Tool(ToolRegion::Before) => match self.section_open() {
                    Some(at) => {
                        // Text before the section is content; the marker
                        // itself never is.
                        let before: String = self.buf.drain(..at).collect();
                        self.content(&before, out);
                        self.buf.drain(..self.envelope.section_begin.len());
                        self.state = State::Tool(ToolRegion::Inside);
                    }
                    None => {
                        self.settle_tool_before(out);
                        return;
                    }
                },
                State::Tool(ToolRegion::Inside) => {
                    let seam = self.buf.len() - self.buf.trim_start().len();
                    self.buf.drain(..seam);
                    if self.buf.is_empty() {
                        return;
                    }
                    if !self.buf.starts_with(&self.head) {
                        if self.head.starts_with(self.buf.as_str()) {
                            return;
                        }
                        // Not an invoke: between invokes or the section's
                        // close, the bytes are no call. Drop to the next tag.
                        let next_head = self.next_tag();
                        if !next_head {
                            return;
                        }
                        continue;
                    }
                    let name_at = self.head.len();
                    let suffix = self.call.invoke_suffix.as_str();
                    let Some(len) = self.buf[name_at..].find(suffix) else {
                        if self.buf.len() - name_at <= MAX_HEADER_LEN {
                            return;
                        }
                        self.buf.drain(..name_at);
                        continue;
                    };
                    let name = self.call.name.recover(&self.buf[name_at..name_at + len]);
                    self.buf.drain(..name_at + len + suffix.len());
                    self.open.clear();
                    if name.is_empty() {
                        continue;
                    }
                    let index = self.calls.announce();
                    self.invoke.clone_from(&name);
                    self.called = true;
                    self.staged = vec![
                        Event::ToolCallStart { index },
                        Event::ToolCallName {
                            index,
                            name: name.clone(),
                        },
                    ];
                    self.state = State::Tool(ToolRegion::InInvoke { scan: 0 });
                }
                State::Tool(ToolRegion::InInvoke { scan }) => match self.scan_tool_body(scan) {
                    Ok((at, through, unbalanced)) => {
                        self.finish_invoke(at, through, unbalanced, out);
                    }
                    Err(scan) => {
                        self.state = State::Tool(ToolRegion::InInvoke { scan });
                        return;
                    }
                },
                _ => return,
            }
        }
    }

    /// Drops buffered text up to the next namespace, which is where the next
    /// tag (or the section's close) starts; `false` when none can follow.
    fn next_tag(&mut self) -> bool {
        let ns = self.envelope.ns_text.as_str();
        let close_ns = self.close_ns.as_str();
        let skip = self.buf.chars().next().map_or(1, char::len_utf8);
        let next = [self.buf[skip..].find(ns), self.buf[skip..].find(close_ns)]
            .into_iter()
            .flatten()
            .min()
            .map(|at| skip + at);
        match next {
            Some(at) => {
                self.buf.drain(..at);
                true
            }
            None => {
                let hold = max_partial_suffix(&self.buf, &[ns, close_ns]);
                let drop_to = self.buf.len() - hold;
                self.buf.drain(..drop_to);
                false
            }
        }
    }

    /// Closes the channel: any open region ends, reasoning closes, the
    /// parser returns to the between-channels state.
    fn close_channel(&mut self, out: &mut Vec<Event>) {
        self.buf.clear();
        self.staged.clear();
        self.open.clear();
        self.end_reasoning(out);
        self.state = self.answer.clone();
    }

    fn push_text(&mut self, text: &str, out: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        match &self.state {
            State::Header => {
                self.buf.push_str(text);
                if !self.may_become_header(&self.buf) {
                    self.buf = self.header_prose(&self.buf).unwrap_or_default();
                    self.state = self.answer.clone();
                    if matches!(self.state, State::Tool(_)) {
                        self.drain_tool(out);
                    } else {
                        self.settle(out);
                    }
                }
            }
            State::Tool(_) => {
                self.buf.push_str(text);
                self.drain_tool(out);
            }
            _ => {
                self.buf.push_str(text);
                self.settle(out);
            }
        }
    }

    fn push_special(&mut self, id: TokenId, out: &mut Vec<Event>) {
        if self.envelope.begin.matches_id(id) {
            let header = std::mem::take(&mut self.buf);
            match &self.state {
                State::Header => self.open_channel(&header, out),
                _ => {
                    // Outside a header the buffered text is content or a held
                    // bare header; a channel opens only on the bare form.
                    match (header.len() <= MAX_HEADER_LEN)
                        .then(|| self.recipient(&header))
                        .flatten()
                    {
                        Some(name) => self.open_named(&name, out),
                        // Inside a section the text is the tool layer's, as
                        // at the end id; elsewhere it is the answer's.
                        None => match self.state {
                            State::Tool(ToolRegion::Inside | ToolRegion::InInvoke { .. }) => {
                                self.buf = header;
                                self.drain_tool(out);
                            }
                            _ => self.content(&header, out),
                        },
                    }
                }
            }
            return;
        }
        if self.envelope.message_start.matches_id(id) {
            // A re-emitted message start resets the turn to the header state.
            self.close_channel(out);
            self.state = State::Header;
            return;
        }
        if self.envelope.end.matches_id(id) || self.terminator_matches(id) {
            // A held bare header the close caught mid-growth resolves its
            // channel-less text as the current channel's body.
            let held = std::mem::take(&mut self.buf);
            if !held.is_empty() {
                match &self.state {
                    State::In(Channel::Reasoning) => {
                        self.emit_reasoning(&held, out);
                    }
                    State::Header => {
                        if let Some(prose) = self.header_prose(&held) {
                            self.content(&prose, out);
                        }
                    }
                    State::Tool(_) => {
                        self.buf = held;
                        self.drain_tool(out);
                        if self.state == State::Tool(ToolRegion::Before) {
                            let rest = std::mem::take(&mut self.buf);
                            self.content(&rest, out);
                        }
                    }
                    _ => {
                        self.content(&held, out);
                    }
                }
            }
            if matches!(self.state, State::Tool(ToolRegion::InInvoke { .. })) {
                let at = self.buf.len();
                self.finish_invoke(at, at, false, out);
            } else {
                self.staged.clear();
                self.buf.clear();
            }
            self.end_reasoning(out);
            self.state = self.answer.clone();
        }
        // Any other id plays no structural role; its decoded text is empty
        // under id delivery, so there is nothing to re-spell.
    }

    fn terminator_matches(&self, id: TokenId) -> bool {
        self.envelope
            .terminator
            .as_ref()
            .is_some_and(|terminator| terminator.matches_id(id))
    }
}

/// Reads an ATEM invoke body: `<atem:parameter name="K">V</atem:parameter>`
/// pairs, emitted as one JSON object with the template's spacing. The template
/// writes a string bare and every other type as JSON, so the same text can be
/// either: a value the tool's schema types decodes against it, a string-typed
/// one staying raw, and any other value JSON-first and raw where JSON does not
/// parse, as the checkpoint's own tool parser reads it, or does not fit a
/// schema that admits a string. A body whose pairs do not close is `partial`.
const NAME_ATTR: &str = " name=\"";

fn flat_atem_parameters(body: &str, ns: &str, schema: Option<&Value>) -> (String, bool) {
    let close = format!("</{}", ns.strip_prefix('<').unwrap_or(ns));
    let index = schema.map(ref_index);
    let open = format!("{ns}parameter");
    let mut params: Vec<(String, serde_json::Value)> = Vec::new();
    let mut rest = body;
    let mut partial = false;
    while let Some(at) = rest.find(open.as_str()) {
        let Some(attr_at) = rest[at..].find(NAME_ATTR) else {
            partial = true;
            break;
        };
        let name_at = at + attr_at + NAME_ATTR.len();
        let Some(name_len) = rest[name_at..].find('"') else {
            partial = true;
            break;
        };
        let name = rest[name_at..name_at + name_len].to_string();
        let Some(after_name) = rest[name_at + name_len..].strip_prefix('"') else {
            partial = true;
            break;
        };
        let Some(value_rest) = after_name.strip_prefix('>') else {
            partial = true;
            break;
        };
        let value_at = rest.len() - value_rest.len();
        let Some(close_at) = rest[value_at..].find(close.as_str()) else {
            partial = true;
            break;
        };
        let value = &rest[value_at..value_at + close_at];
        let property = schema.and_then(|schema| property_schema(schema, &name));
        let decoded = match (schema, property, index.as_ref()) {
            (Some(schema), Some(property), Some(index)) => {
                let decoded = decode_value(value, Some(schema), &name, Some(index));
                fitted(decoded, value, property, index)
            }
            _ => serde_json::from_str(value)
                .unwrap_or_else(|_| serde_json::Value::String(value.to_string())),
        };
        params.push((name, decoded));
        rest = &rest[value_at + close_at + close.len()..];
    }
    (python_dumps_object(&params), partial)
}

/// A value the fold spells bare is free text, so text that also parses as
/// JSON keeps that reading only where the schema provably admits it; else it
/// stays the string the grammar read, as vLLM keeps text JSON does not fit.
fn fitted(decoded: Value, raw: &str, property: &Value, index: &BTreeMap<String, Value>) -> Value {
    if decoded.is_string()
        || split(property, index).bare.is_none()
        || validate(resolve_ref(property, index), &decoded) == Verdict::Valid
    {
        return decoded;
    }
    Value::String(raw.to_string())
}

/// `json.dumps`'s default rendering, which is what the checkpoint's parser
/// emits: insertion order kept, `", "` / `": "` separators, and non-ASCII
/// escaped.
fn python_dumps_object(params: &[(String, serde_json::Value)]) -> String {
    let mut out = String::from("{");
    for (i, (key, value)) in params.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        python_dumps_str(key, &mut out);
        out.push_str(": ");
        python_dumps_value(value, &mut out);
    }
    out.push('}');
    out
}

fn python_dumps_value(value: &serde_json::Value, out: &mut String) {
    use serde_json::Value;
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => out.push_str(&number.to_string()),
        Value::String(text) => python_dumps_str(text, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                python_dumps_value(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            // A schema-free reader never nests objects, but a JSON value the
            // model wrote can: `json.dumps` keeps the map's own order, which
            // for a parsed value is the text's order.
            out.push('{');
            for (i, (key, value)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                python_dumps_str(key, out);
                out.push_str(": ");
                python_dumps_value(value, out);
            }
            out.push('}');
        }
    }
}

/// The string escaping of `json.dumps`'s default: ASCII only, with control
/// characters spelled and everything beyond `\u{7f}` escaped.
fn python_dumps_str(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ch if (ch as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", ch as u32));
            }
            ch if (ch as u32) < 0x7f => out.push(ch),
            ch => {
                let code = ch as u32;
                if code > 0xffff {
                    let shifted = code - 0x1_0000;
                    let high = 0xd800 + (shifted >> 10);
                    let low = 0xdc00 + (shifted & 0x3ff);
                    out.push_str(&format!("\\u{:04x}\\u{:04x}", high, low));
                } else {
                    out.push_str(&format!("\\u{:04x}", code));
                }
            }
        }
    }
    out.push('"');
}

impl StreamingParser for ChannelWalker {
    fn push(&mut self, piece: &Piece) -> Vec<Event> {
        let mut out = Vec::new();
        match piece {
            Piece::Special { id } => self.push_special(*id, &mut out),
            Piece::Text { text } => self.push_text(text, &mut out),
        }
        out
    }

    fn finish(mut self: Box<Self>) -> Vec<Event> {
        let mut out = Vec::new();
        match self.state.clone() {
            State::In(Channel::Reasoning) => {
                let text = std::mem::take(&mut self.buf);
                self.emit_reasoning(&text, &mut out);
                self.end_reasoning(&mut out);
            }
            State::Tool(ToolRegion::InInvoke { .. }) => {
                let at = self.buf.len();
                self.finish_invoke(at, at, true, &mut out);
            }
            // Before a section the held tail is text the holdback kept in case
            // it grew into a marker or header; at the end it is the answer's.
            State::Tool(ToolRegion::Before) => {
                let text = std::mem::take(&mut self.buf);
                self.content(&text, &mut out);
            }
            State::Tool(_) => {
                // The section never closed: whatever it holds is structure,
                // not content — the tool region ends with the channel.
                self.staged.clear();
            }
            // A header cut off once it reached `to=` is framing, as MAX's Muse
            // Glimmer parser reads it; shorter text is a bare answer.
            State::Header => {
                if let Some(prose) = self.header_prose(&self.buf) {
                    self.content(&prose, &mut out);
                }
            }
            _ => {
                let text = std::mem::take(&mut self.buf);
                self.content(&text, &mut out);
            }
        }
        out
    }
}
