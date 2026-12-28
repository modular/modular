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

//! The section-batch walker: one id-delimited section holding a run of
//! namespace-prefixed `<invoke>` calls (MiniMax-M3's shape).
//!
//! ```text
//! NS <section-begin id> \n
//! NS<invoke name="f">NS<key>value NS</key>…NS</invoke> \n
//! NS </section-end id>
//! ```
//!
//! The section markers arrive as token ids. The namespace is a single token
//! too, but it is not a frame marker: it prefixes every tag inside the body,
//! so it reads as its spelling like the rest of the XML, which a
//! [`Piece::Special`] carrying its id is folded back into. Each
//! call is announced when its `<invoke name="…">` head completes and recovered
//! where its body ends; the arguments no later text can revise
//! [stream](super::section_stream) before then.
//!
//! A body ends at its own `</invoke>`, found by tracking the body's open tags
//! by name: a close pops back to the open tag it names, so a parameter named
//! `invoke` cannot end the call early. A close the model dropped cannot swallow
//! the calls after it either: an `</invoke>` that no open tag matches ends the
//! call, as does the next `<invoke name="` head, and either way the call
//! closes partial with what it read.
//!
//! Inside an invoke, a section-marker id is literal text: a string value may
//! spell `<tool_call>`, and a tokenizer that has a single token for it will
//! use that token. Only a section end right after a namespace is structural,
//! since no value can contain the namespace itself.
//!
//! A spec that [parses a section opener without its namespace](
//! crate::FormatSpec::parses_section_opener_without_namespace) has a section
//! begin written without its namespace, in content, open the section once a
//! namespaced `<invoke name="` head follows it, past at most [`MAX_BARE_SEAM`]
//! bytes of whitespace. Some checkpoints drop the opener's namespace alone,
//! mostly on a call that the conversation history names but the request does
//! not declare, and the model vendor's API reads that turn as a call. The
//! opener is held until the head shows; other text after it releases the
//! opener as the text it spells, so prose that mentions `<tool_call>` stays
//! content. Any other spec reads the bare opener as that text at once.

use formatspec_wire::TokenId;

use super::{
    calls::{CallStream, Literals, ReplayRule},
    section_stream::ArgStream,
};
use crate::{
    envelope::{SectionBatchEnvelope, XmlInvokeCall},
    events::{Event, Piece, StreamingParser},
    plan::ParserSeed,
    scan::max_partial_suffix,
    spec::Marker,
    value::{Lexed, MAX_DEPTH, Tag, decode_namespace_xml, lex_tag},
};

/// An invoke head longer than this without its closing `">` is not one, nor
/// is a tag inside a body longer than this without its `>`. Tool names are
/// capped at 64 characters by the APIs that carry them, and escaping spends at
/// most 6 bytes on a character (`&quot;`), so a name fits in 384 of the 512.
const MAX_HEAD_LEN: usize = 512;
/// The most whitespace a section begin without its namespace may leave before
/// the namespaced invoke head that makes it the section's opener. The
/// template writes one newline.
const MAX_BARE_SEAM: usize = 8;
#[derive(Clone, Copy)]
enum State {
    /// Outside any section.
    Content,
    /// After a section begin with no namespace in front, in content: the
    /// opener is [`SectionWalker::bare_opener`], held until what follows shows
    /// whether it opens a section.
    BareOpen,
    /// Inside the section, between invokes.
    InSection,
    /// Inside an invoke's body. `scan` is where the tag scan resumes; the
    /// tags opened before it are [`SectionWalker::open`].
    InInvoke { scan: usize },
    /// Inside an invoke whose head named nothing callable: consumed through
    /// its close, emitting nothing.
    Discarding { scan: usize },
}

/// Where a scan of an invoke body found the body's end.
enum BodyEnd {
    /// Its own close: the body is `buf[..at]`, and the close runs through
    /// `through`.
    Closed {
        at: usize,
        through: usize,
        /// Some tag inside was never closed.
        unbalanced: bool,
    },
    /// The next invoke's head at `at`, the close never written. The body is
    /// `buf[..at]`, and the head stays for the section to read.
    Interrupted { at: usize },
}

pub struct SectionWalker {
    ns: String,
    /// `NS<invoke name="`, the head every call in the section starts with.
    head: String,
    begin: Marker,
    end: Marker,
    call: XmlInvokeCall,
    /// The tag name in `call.invoke_close`, which an `</invoke>` that no open
    /// tag matches is compared against.
    close_name: String,
    seed: ParserSeed,
    literals: Literals,
    state: State,
    buf: String,
    calls: CallStream,
    call_name: String,
    /// The names of the tags open in the current invoke body, innermost last.
    open: Vec<String>,
    /// The current invoke's streamed arguments, when they can stream.
    stream: Option<ArgStream>,
    /// Whether a section begin with no namespace in front is held to see if
    /// it opens the section.
    reads_bare_opener: bool,
    /// The spelling of a held section begin that had no namespace in front.
    bare_opener: String,
}

impl SectionWalker {
    #[must_use]
    pub(super) fn new(
        envelope: SectionBatchEnvelope,
        seed: ParserSeed,
        literals: Literals,
        replay: Option<ReplayRule>,
        reads_bare_opener: bool,
    ) -> Self {
        let head = format!("{}{}", envelope.ns_text, envelope.call.invoke_prefix);
        // A replay after a second reasoning close is dropped (AGENT-923).
        let calls = CallStream::new(seed.schema_alternative()).dropping_replays(replay);
        let close_name = envelope
            .call
            .invoke_close
            .strip_prefix("</")
            .and_then(|close| close.strip_suffix('>'))
            .unwrap_or(&envelope.call.invoke_close)
            .to_string();
        Self {
            ns: envelope.ns_text,
            head,
            begin: envelope.section.begin,
            end: envelope.section.end,
            call: envelope.call,
            close_name,
            seed,
            literals,
            state: State::Content,
            buf: String::new(),
            calls,
            call_name: String::new(),
            open: Vec::new(),
            stream: None,
            reads_bare_opener,
            bare_opener: String::new(),
        }
    }

    /// Holds a section begin that had no namespace in front: what came before
    /// it is content, and what follows decides whether it opens a section.
    fn hold_bare_opener(&mut self, spelling: &str, out: &mut Vec<Event>) {
        let before = std::mem::take(&mut self.buf);
        self.calls.content(&before, out);
        self.bare_opener = spelling.to_string();
        self.state = State::BareOpen;
    }

    /// Gives up a held opener: it and what followed it read as content again.
    fn release_bare_opener(&mut self) {
        let held = std::mem::take(&mut self.buf);
        self.buf = std::mem::take(&mut self.bare_opener);
        self.buf.push_str(&held);
        self.state = State::Content;
    }

    fn open_section(&mut self, out: &mut Vec<Event>) {
        // The namespace in front of the section id is its first half.
        let held = std::mem::take(&mut self.buf);
        let before = held.strip_suffix(self.ns.as_str()).unwrap_or(&held);
        self.calls.content(before, out);
        self.state = State::InSection;
    }

    /// Recovers the invoke whose body is `buf[..at]`, then consumes it through
    /// `through`.
    fn finish_invoke(&mut self, at: usize, through: usize, partial: bool, out: &mut Vec<Event>) {
        let decoded = decode_namespace_xml(
            &self.buf[..at],
            &self.ns,
            self.seed.argument_schema(&self.call_name),
            !self.seed.is_lenient(&self.call_name),
        );
        let index = self.calls.current();
        // What already streamed is a prefix of the decoded JSON; only the rest
        // goes out now.
        let (text, mispredicted) = match self.stream.take() {
            Some(stream) if stream.started() => stream.finish(&decoded.json),
            Some(_) | None => (decoded.json, false),
        };
        if !text.is_empty() {
            out.push(Event::ToolCallArgsDelta { index, text });
        }
        out.push(Event::ToolCallEnd {
            index,
            partial: partial || decoded.partial || mispredicted,
        });
        self.call_name.clear();
        self.open.clear();
        self.buf.drain(..through);
    }

    /// Sends the part of the open invoke's arguments its body so far settles.
    fn stream_args(&mut self, out: &mut Vec<Event>) {
        let Some(stream) = self.stream.as_mut() else {
            return;
        };
        let text = stream.advance(
            &self.buf,
            &self.ns,
            self.seed.argument_schema(&self.call_name),
            !self.seed.is_lenient(&self.call_name),
        );
        if !text.is_empty() {
            out.push(Event::ToolCallArgsDelta {
                index: self.calls.current(),
                text,
            });
        }
    }

    /// Scans an invoke body from `scan` for where it ends, or returns the
    /// position to resume from once more text arrives.
    fn scan_body(&mut self, mut scan: usize) -> Result<BodyEnd, usize> {
        let ns = self.ns.as_str();
        let next_head = &self.head[ns.len()..];
        while let Some(found) = self.buf[scan..].find(ns) {
            let at = scan + found;
            let after = &self.buf[at + ns.len()..];
            // Too little follows the namespace to tell a head from a tag.
            if next_head.starts_with(after) {
                return Err(at);
            }
            if after.starts_with(next_head) {
                return Ok(BodyEnd::Interrupted { at });
            }
            let (tag, len) = match lex_tag(after, ns, MAX_HEAD_LEN) {
                Lexed::Tag { tag, len } => (tag, len),
                Lexed::Pending => return Err(at),
                // A bare namespace in the text is no tag.
                Lexed::Text => {
                    scan = at + ns.len();
                    continue;
                }
            };
            scan = at + ns.len() + len;
            match tag {
                Tag::Close(name) => {
                    if let Some(depth) = self.open.iter().rposition(|open| open == name) {
                        self.open.truncate(depth);
                    } else if name == self.close_name {
                        return Ok(BodyEnd::Closed {
                            at,
                            through: scan,
                            unbalanced: !self.open.is_empty(),
                        });
                    }
                }
                Tag::Open(name) if self.open.len() < MAX_DEPTH => self.open.push(name.to_string()),
                Tag::Open(_) => {}
            }
        }
        let hold = max_partial_suffix(&self.buf[scan..], &[ns]);
        Err(self.buf.len() - hold)
    }

    /// Drops buffered text up to the next namespace, which is where the next
    /// tag (or the section's close) starts, and reports whether there was one.
    /// The replay rule still watches the dropped text, `at` events into the
    /// current piece's: a second reasoning close can fall between invokes.
    fn skip_to_next_tag(&mut self, at: usize) -> bool {
        let skip = self.buf.chars().next().map_or(1, char::len_utf8);
        let (drop_to, found) = match self.buf[skip..].find(self.ns.as_str()) {
            Some(next) => (skip + next, true),
            None => (
                self.buf.len() - max_partial_suffix(&self.buf, &[self.ns.as_str()]),
                false,
            ),
        };
        let dropped: String = self.buf.drain(..drop_to).collect();
        self.calls.watch_after_call(&dropped, at);
        found
    }

    fn drain(&mut self, out: &mut Vec<Event>) {
        loop {
            match self.state {
                State::Content => {
                    if self.calls.schema_locked() {
                        let text = std::mem::take(&mut self.buf);
                        self.calls.content(&text, out);
                        return;
                    }
                    let hold = max_partial_suffix(&self.buf, &[self.ns.as_str()]);
                    let emit_to = self.buf.len() - hold;
                    if emit_to > 0 {
                        self.calls.content(&self.buf[..emit_to], out);
                        self.buf.drain(..emit_to);
                    }
                    return;
                }
                State::BareOpen => {
                    let rest = self.buf.trim_start();
                    let seam = self.buf.len() - rest.len();
                    if seam <= MAX_BARE_SEAM && rest.starts_with(&self.head) {
                        // Only the opener lost its namespace: the section is
                        // open, and the head is read as its first invoke's.
                        self.buf.drain(..seam);
                        self.bare_opener.clear();
                        self.state = State::InSection;
                        continue;
                    }
                    if seam <= MAX_BARE_SEAM && self.head.starts_with(rest) {
                        return;
                    }
                    self.release_bare_opener();
                }
                State::InSection => {
                    let seam = self.buf.len() - self.buf.trim_start().len();
                    self.buf.drain(..seam);
                    if self.buf.is_empty() {
                        return;
                    }
                    if !self.buf.starts_with(&self.head) {
                        if self.head.starts_with(self.buf.as_str()) {
                            return;
                        }
                        // Not an invoke: text between invokes is no call.
                        if self.skip_to_next_tag(out.len()) {
                            continue;
                        }
                        return;
                    }
                    let name_at = self.head.len();
                    let suffix = self.call.invoke_suffix.as_str();
                    // Judged by length alone, so a head cut into pieces reads
                    // the same as one that arrives whole.
                    let name_len = match self.buf[name_at..].find(suffix) {
                        Some(len) if len <= MAX_HEAD_LEN => len,
                        None if self.buf.len() - name_at <= MAX_HEAD_LEN => return,
                        Some(_) | None => {
                            self.buf.drain(..name_at);
                            continue;
                        }
                    };
                    let name = self
                        .call
                        .name
                        .recover(&self.buf[name_at..name_at + name_len]);
                    self.buf.drain(..name_at + name_len + suffix.len());
                    self.open.clear();
                    if name.is_empty() {
                        self.state = State::Discarding { scan: 0 };
                        continue;
                    }
                    let index = self.calls.announce();
                    out.push(Event::ToolCallStart { index });
                    out.push(Event::ToolCallName {
                        index,
                        name: name.clone(),
                    });
                    self.stream = ArgStream::new(self.seed.argument_schema(&name));
                    self.call_name = name;
                    self.state = State::InInvoke { scan: 0 };
                }
                State::InInvoke { scan } => match self.scan_body(scan) {
                    Ok(BodyEnd::Closed {
                        at,
                        through,
                        unbalanced,
                    }) => {
                        self.finish_invoke(at, through, unbalanced, out);
                        self.state = State::InSection;
                    }
                    Ok(BodyEnd::Interrupted { at }) => {
                        self.finish_invoke(at, at, true, out);
                        self.state = State::InSection;
                    }
                    Err(scan) => {
                        self.state = State::InInvoke { scan };
                        self.stream_args(out);
                        return;
                    }
                },
                State::Discarding { scan } => match self.scan_body(scan) {
                    Ok(BodyEnd::Closed { through, .. }) => {
                        self.open.clear();
                        self.buf.drain(..through);
                        self.state = State::InSection;
                    }
                    Ok(BodyEnd::Interrupted { at }) => {
                        self.open.clear();
                        self.buf.drain(..at);
                        self.state = State::InSection;
                    }
                    Err(scan) => {
                        self.state = State::Discarding { scan };
                        return;
                    }
                },
            }
        }
    }

    fn push_text(&mut self, text: &str, out: &mut Vec<Event>) {
        if !text.is_empty() {
            self.buf.push_str(text);
            self.drain(out);
        }
    }

    /// Acts on a marker id where it is structural; anywhere else it reads as
    /// its literal spelling, or as nothing for a `special` token.
    fn push_special(&mut self, id: TokenId, out: &mut Vec<Event>) {
        if let Some(ns) = self.literals.namespace(id) {
            self.buf.push_str(ns);
            self.drain(out);
            return;
        }
        // Any other marker after a held opener shows no head follows it.
        if matches!(self.state, State::BareOpen) {
            self.release_bare_opener();
            self.drain(out);
        }
        let after_ns = self.buf.ends_with(self.ns.as_str());
        let structural = if self.begin.matches_id(id) {
            match self.state {
                // The namespace leads every section.
                State::Content if !self.calls.schema_locked() && after_ns => {
                    self.open_section(out);
                    true
                }
                // Without it the id is held until a namespaced invoke head
                // shows it opens the section, or else is the text it spells.
                State::Content if self.reads_bare_opener && !self.calls.schema_locked() => {
                    match self.literals.spelling(id) {
                        Some(spelling) => {
                            let spelling = spelling.to_string();
                            self.hold_bare_opener(&spelling, out);
                            true
                        }
                        None => false,
                    }
                }
                // A repeated opener between invokes is still the section's.
                State::InSection => true,
                // A value's text, or the schema branch's JSON.
                State::Content
                | State::BareOpen
                | State::InInvoke { .. }
                | State::Discarding { .. } => false,
            }
        } else if self.end.matches_id(id) {
            match self.state {
                State::InInvoke { .. } if after_ns => {
                    // The section closed around an invoke that never did.
                    let at = self.buf.len() - self.ns.len();
                    let through = self.buf.len();
                    self.finish_invoke(at, through, true, out);
                    self.state = State::Content;
                    true
                }
                // An invoke head still being read has announced no call, so
                // the section's end takes it along with the rest.
                State::InSection => {
                    self.buf.clear();
                    self.state = State::Content;
                    true
                }
                State::Discarding { .. } if after_ns => {
                    self.buf.clear();
                    self.open.clear();
                    self.state = State::Content;
                    true
                }
                // Inside a value, or with no section open.
                State::Content
                | State::BareOpen
                | State::InInvoke { .. }
                | State::Discarding { .. } => false,
            }
        } else {
            false
        };
        if !structural && let Some(text) = self.literals.spelling(id) {
            self.buf.push_str(text);
            self.drain(out);
        }
    }
}

impl StreamingParser for SectionWalker {
    fn push(&mut self, piece: &Piece) -> Vec<Event> {
        let mut out = Vec::new();
        match piece {
            // A reasoning close after a call starts the replay rule. The gate
            // passes MiniMax-M3's, an ordinary token, on as its text.
            Piece::Special { id } => {
                self.calls.closes_reasoning(*id, out.len());
                self.push_special(*id, &mut out);
            }
            Piece::Text { text } => self.push_text(text, &mut out),
        }
        let mut settled = Vec::with_capacity(out.len());
        self.calls.settle(out, &mut settled);
        settled
    }

    fn finish(mut self: Box<Self>) -> Vec<Event> {
        let mut out = Vec::new();
        // An opener the turn ended behind opened nothing.
        if matches!(self.state, State::BareOpen) {
            self.release_bare_opener();
        }
        match self.state {
            State::Content | State::BareOpen => {
                let text = std::mem::take(&mut self.buf);
                self.calls.content(&text, &mut out);
            }
            State::InSection | State::Discarding { .. } => {}
            State::InInvoke { .. } => {
                // A namespace cut off mid-spelling is a tag that never started.
                let hold = max_partial_suffix(&self.buf, &[self.ns.as_str()]);
                let at = self.buf.len() - hold;
                let through = self.buf.len();
                self.finish_invoke(at, through, true, &mut out);
            }
        }
        let mut settled = Vec::with_capacity(out.len());
        self.calls.settle(out, &mut settled);
        self.calls.flush(&mut settled);
        settled
    }
}
