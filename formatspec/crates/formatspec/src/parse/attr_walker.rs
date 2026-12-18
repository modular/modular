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

//! The attribute-invoke text walker: scans decoded text for a DSML
//! `calls` block — `begin ws (invoke_prefix NAME invoke_suffix ws
//! (param_prefix … param_close)* ws invoke_close)+ ws end` — the V4.1
//! surface [`TextCall::AttrInvoke`] derives.
//!
//! A call is announced when `invoke_suffix` closes its name, not when the
//! block opens: an invoke cut inside its name is never announced (the ghost
//! call a naive reader produces), and a `calls` block that never contains a
//! well-formed invoke is not a call. The whole invoke is recovered atomically
//! at its `invoke_close` — the crate's text-walker convention (the args then
//! arrive as one fragment) — because the parameter values carry no
//! incremental JSON grammar to stream fragments of. *Finding* the
//! `invoke_close` is per-parameter, though: a `string="true"` value runs to
//! its own first `param_close` and may legitimately contain the block's
//! end, an `invoke_prefix`, or an `invoke_close` in its bytes (the
//! `InParameterValue` exemption, as `text_walker` frames it), so only text
//! *between* parameters is searched for those markers.
//!
//! Frame bounding between parameters: an `invoke_prefix` inside a value is
//! data; outside one, an `invoke_close` or `param_prefix` always wins an
//! `advance` against the *block's* `end` because a block end between
//! parameters is malformed — the call closes partial with what it kept,
//! and the block-end text stays in the buffer for the content scan. A bare
//! `invoke_prefix` with no `calls` block around it, or an orphan block
//! close, is content, never a call: only `InCalls` and its successors read
//! those literals as structure.
//!
//! Unspaced V4 tags (`<｜DSML｜tool_calls>`) never match the spaced
//! literals, so they are content by construction — nothing to test for.
//!
//! The outer content scan holds back a marker's longest partial suffix
//! before emitting, so a `begin` straddling two decode steps is not split
//! into content (`scan::max_partial_suffix`).

use super::calls::{CallStream, ReplayRule};
use crate::{
    envelope::{NameCodec, TextCall, TextEnvelope},
    events::{Event, Piece, StreamingParser},
    plan::ParserSeed,
    scan::max_partial_suffix,
    value::{AttrLiterals, decode_attr_parameters},
};

/// Where the walker is within one calls block; `Content` also covers "no
/// block open yet".
enum State {
    /// Scanning for the block `begin`. Content emitted here is suppressed
    /// once a call has been announced — the wire format puts assistant
    /// prose only before the calls block.
    Content,
    /// After the block open: only the seam whitespace, then an
    /// `invoke_prefix` or the block `end`, is legal.
    InCalls,
    /// After `invoke_prefix`, scanning for `invoke_suffix` to close the
    /// name.
    InInvokeName,
    /// Between parameters (or right after the name): scanning for the next
    /// `param_prefix` or the invoke's own `invoke_close`. Only whitespace
    /// is legal before either.
    InParams,
    /// Inside a parameter's value, scanning only for its own `param_close`.
    /// Never frame-bounded: the value is free-form text.
    InParamValue,
    /// An invoke never named a callable function: discarding to its
    /// `invoke_close` so the frame's own literals are consumed rather than
    /// surfacing as content.
    DiscardingInvoke,
}

/// Walks the `AttrInvoke` topology. See the module header for the
/// streaming rules.
pub struct AttrWalker {
    literals: AttrLiterals,
    begin: MarkerSpelling,
    end: String,
    name: NameCodec,
    state: State,
    buf: String,
    /// The raw parameter text accumulated across the current invoke's
    /// parameters, decoded atomically at `invoke_close`.
    body: String,
    calls: CallStream,
    call_open: bool,
    body_partial: bool,
    args_recovered: bool,
    prose_started: bool,
}

/// The block `begin` marker's spelling and its `Marker`, for `parser_for`'s
/// trigger accounting only; the walker matches text.
type MarkerSpelling = crate::spec::Marker;

impl AttrWalker {
    #[must_use]
    pub fn new(
        envelope: TextEnvelope,
        literals: AttrLiterals,
        seed: ParserSeed,
        replay: Option<ReplayRule>,
    ) -> Self {
        let TextCall::AttrInvoke {
            begin,
            name,
            invoke_prefix,
            invoke_suffix,
            invoke_close,
            param_prefix,
            param_type,
            param_suffix,
            param_close,
            end,
            ..
        } = envelope.call
        else {
            unreachable!("parser_for admits only the AttrInvoke text layout here");
        };
        debug_assert!(
            literals.invoke_prefix == invoke_prefix
                && literals.invoke_suffix == invoke_suffix
                && literals.invoke_close == invoke_close
                && literals.param_prefix == param_prefix
                && literals.param_type == param_type
                && literals.param_suffix == param_suffix
                && literals.param_close == param_close,
            "the walker reads the layout's own literals"
        );
        // A replay after a second reasoning close is dropped (AGENT-923).
        let calls = CallStream::new(seed.schema_alternative()).dropping_replays(replay);
        Self {
            literals,
            begin,
            end: end.spelling().to_string(),
            name,
            state: State::Content,
            buf: String::new(),
            body: String::new(),
            calls,
            call_open: false,
            body_partial: false,
            args_recovered: false,
            prose_started: false,
        }
    }

    fn emit_args(&self, body_json: &str, out: &mut Vec<Event>) {
        if !body_json.is_empty() {
            out.push(Event::ToolCallArgsDelta {
                index: self.calls.current(),
                text: body_json.to_string(),
            });
        }
    }

    /// Closes the announced invoke, if there is one. An invoke that never
    /// named a function was never announced, so it closes silently.
    fn close_call(&mut self, partial: bool, out: &mut Vec<Event>) {
        if self.call_open {
            out.push(Event::ToolCallEnd {
                index: self.calls.current(),
                partial: partial || self.body_partial,
            });
            self.call_open = false;
        }
        self.body_partial = false;
        self.args_recovered = false;
    }

    /// Recovers `self.body` (the accumulated raw parameter text): decodes
    /// it, emits the args delta, and records whether the decoder itself
    /// found it malformed.
    fn recover_body(&mut self, out: &mut Vec<Event>) {
        let raw = std::mem::take(&mut self.body);
        let decoded = decode_attr_parameters(&raw, &self.literals);
        self.body_partial = decoded.partial;
        self.args_recovered = true;
        self.emit_args(&decoded.json, out);
    }

    /// Scans `self.buf[from..]` for the invoke-level targets in `targets`,
    /// returning whichever of them, the invoke's own `invoke_close`, or the
    /// block's `end` occurs first. `None` means none of them are in the
    /// buffer yet.
    fn advance(&self, from: usize, targets: &[&str]) -> Option<Advance> {
        let rel = |m: &str| self.buf[from..].find(m).map(|p| p + from);
        let mut best: Option<Advance> = None;
        let mut best_pos = usize::MAX;
        for (i, &t) in targets.iter().enumerate() {
            if let Some(p) = rel(t)
                && p < best_pos
            {
                best_pos = p;
                best = Some(Advance::Target(i, p));
            }
        }
        if let Some(p) = rel(&self.literals.invoke_close)
            && p < best_pos
        {
            best_pos = p;
            best = Some(Advance::InvokeClose(p));
        }
        if let Some(p) = rel(&self.end)
            && p < best_pos
        {
            best = Some(Advance::BlockEnd(p));
        }
        best
    }

    /// Closes the current invoke as partial — the block ended between
    /// parameters — keeping the parameters it did recover, and returns to
    /// `InCalls` so the scan resumes at the block end rather than crossing
    /// into its text.
    fn abandon(&mut self, hit: Advance, out: &mut Vec<Event>) {
        let consumed_to = match hit {
            Advance::BlockEnd(p) => p,
            Advance::InvokeClose(p) => p + self.literals.invoke_close.len(),
            Advance::Target(..) => {
                unreachable!("abandon is only called on a frame-boundary hit")
            }
        };
        self.buf.drain(..consumed_to);
        if self.call_open && !self.args_recovered {
            self.recover_body(out);
        }
        self.body.clear();
        self.close_call(true, out);
        self.state = State::InCalls;
        self.prose_started = false;
    }

    /// Emits `text` as content wherever it sits in the turn — before or
    /// after a call — the way `envelope_walker` emits post-call content:
    /// committed to the schema branch, but never dropped.
    fn prose(&mut self, text: &str, out: &mut Vec<Event>) {
        let text = if self.prose_started {
            text
        } else {
            text.trim_start()
        };
        if text.is_empty() {
            return;
        }
        self.prose_started = true;
        // The replay rule watches this as it settles, between calls only: a
        // close between a call's parameters is that call's text.
        self.calls.note_content(text);
        out.push(Event::ContentDelta {
            text: text.to_string(),
        });
    }

    /// Keeps only a possible frame prefix buffered. Leading frame whitespace
    /// drains too, so a long seam cannot cause quadratic rescanning.
    fn drain_prose(&mut self, out: &mut Vec<Event>) {
        let prefix = match self.state {
            State::InCalls => self.literals.invoke_prefix.as_str(),
            State::InParams => self.literals.param_prefix.as_str(),
            _ => unreachable!("only frame seams can contain prose"),
        };
        let hold = max_partial_suffix(
            &self.buf,
            &[
                prefix,
                self.literals.invoke_close.as_str(),
                self.end.as_str(),
            ],
        );
        let settled_to = self.buf.len() - hold;
        let text: String = self.buf.drain(..settled_to).collect();
        self.prose(&text, out);
    }

    /// Advances as far as the current buffer allows, looping until a state
    /// needs more text than it has.
    fn drain(&mut self, out: &mut Vec<Event>) {
        loop {
            match self.state {
                State::Content => {
                    if self.calls.schema_locked() {
                        let text = std::mem::take(&mut self.buf);
                        self.calls.content(&text, out);
                        return;
                    }
                    let begin = self.begin.spelling().to_string();
                    let Some(pos) = self.buf.find(&begin) else {
                        let hold = max_partial_suffix(&self.buf, &[begin.as_str()]);
                        let emit_to = self.buf.len() - hold;
                        if emit_to > 0 {
                            self.calls.content(&self.buf[..emit_to], out);
                            self.buf.drain(..emit_to);
                        }
                        return;
                    };
                    if pos > 0 {
                        self.calls.content(&self.buf[..pos], out);
                        self.buf.drain(..pos);
                        if self.calls.schema_locked() {
                            continue;
                        }
                    }
                    self.buf.drain(..begin.len());
                    self.state = State::InCalls;
                    self.prose_started = false;
                }
                State::InCalls => {
                    // Only whitespace, then an invoke or the block end.
                    // `advance` watches the end itself, so only the invoke
                    // prefix is a target here.
                    let Some(hit) = self.advance(0, &[self.literals.invoke_prefix.as_str()]) else {
                        self.drain_prose(out);
                        return;
                    };
                    let pos = match hit {
                        Advance::Target(_, p) | Advance::BlockEnd(p) | Advance::InvokeClose(p) => p,
                    };
                    let text = self.buf[..pos].to_string();
                    self.prose(&text, out);
                    self.prose_started = false;
                    match hit {
                        Advance::Target(0, p) => {
                            self.buf.drain(..p + self.literals.invoke_prefix.len());
                            self.state = State::InInvokeName;
                        }
                        Advance::BlockEnd(p) => {
                            self.buf.drain(..p + self.end.len());
                            self.state = State::Content;
                        }
                        // A stray invoke close between invokes: malformed
                        // model text, never a call. Drop through it and
                        // keep scanning the block, as `DiscardingInvoke`
                        // does.
                        Advance::InvokeClose(p) => {
                            self.buf.drain(..p + self.literals.invoke_close.len());
                        }
                        _ => unreachable!("InCalls passes one target, the close, and the end"),
                    }
                }
                State::InInvokeName => {
                    let Some(hit) = self.advance(0, &[self.literals.invoke_suffix.as_str()]) else {
                        // Cap the head: a name that never closes must not
                        // grow the buffer without bound.
                        const MAX_HEAD_LEN: usize = 512;
                        if self.buf.len() > MAX_HEAD_LEN {
                            self.abandon_nameless();
                        }
                        return;
                    };
                    let Advance::Target(_, name_end) = hit else {
                        self.abandon(hit, out);
                        continue;
                    };
                    let name = self.name.recover(&self.buf[..name_end]);
                    self.buf
                        .drain(..name_end + self.literals.invoke_suffix.len());
                    if name.is_empty() {
                        self.state = State::DiscardingInvoke;
                    } else {
                        let idx = self.calls.announce();
                        out.push(Event::ToolCallStart { index: idx });
                        out.push(Event::ToolCallName { index: idx, name });
                        self.call_open = true;
                        self.state = State::InParams;
                    }
                }
                State::InParams => {
                    let Some(hit) = self.advance(0, &[self.literals.param_prefix.as_str()]) else {
                        self.drain_prose(out);
                        return;
                    };
                    let pos = match hit {
                        Advance::Target(_, p) | Advance::BlockEnd(p) | Advance::InvokeClose(p) => p,
                    };
                    let text = self.buf[..pos].to_string();
                    self.prose(&text, out);
                    self.prose_started = false;
                    match hit {
                        // A new parameter opens: the seam before it is
                        // whitespace, not part of any value, so it is
                        // dropped. The prefix itself stays in the buffer:
                        // the decoder reads each element whole, from
                        // `param_prefix` through `param_close`.
                        Advance::Target(0, pos) => {
                            self.buf.drain(..pos);
                            self.state = State::InParamValue;
                        }
                        // The invoke's own close, between parameters or
                        // with no parameters at all.
                        Advance::InvokeClose(pos) => {
                            self.buf.drain(..pos + self.literals.invoke_close.len());
                            self.recover_body(out);
                            self.close_call(false, out);
                            self.state = State::InCalls;
                        }
                        Advance::BlockEnd(_) => {
                            self.abandon(hit, out);
                        }
                        Advance::Target(..) => {
                            unreachable!("InParams passes one target")
                        }
                    }
                }
                State::InParamValue => {
                    // The value runs to its own first `param_close`; the
                    // bytes in between are all the value's, whatever they
                    // spell. The whole element — prefix through close —
                    // goes to `body` verbatim, because the decoder reads
                    // its `string=` attribute off the head.
                    //
                    // Settled bytes move from `buf` to `body` on every
                    // piece, so the scan only ever covers the unsettled
                    // tail: a growing value costs one pass per byte, not
                    // one per byte-squared. Only the longest partial
                    // suffix of `param_close` can still become a close,
                    // so every byte before `len - hold` is settled value
                    // text.
                    let Some(rel) = self.buf.find(self.literals.param_close.as_str()) else {
                        let hold =
                            max_partial_suffix(&self.buf, &[self.literals.param_close.as_str()]);
                        let settled_to = self.buf.len() - hold;
                        self.body.push_str(&self.buf[..settled_to]);
                        self.buf.drain(..settled_to);
                        // The tail is a partial close at most as long as
                        // `param_close` itself, so rescanning it from 0 on
                        // the next piece is O(1); the next `find` must
                        // start there because a close completing across
                        // the piece boundary begins inside the tail.
                        return;
                    };
                    let end = rel + self.literals.param_close.len();
                    self.body.push_str(&self.buf[..end]);
                    self.buf.drain(..end);
                    self.state = State::InParams;
                }
                State::DiscardingInvoke => {
                    // Nothing here is content and nothing here is a call:
                    // drop everything through this invoke's own close, or
                    // hand the block end back to the content scan if that
                    // arrives first.
                    let Some(hit) = self.advance(0, &[]) else {
                        // Keep only the partial suffix of either closing
                        // marker, so a nameless invoke cannot buffer the rest
                        // of the turn and rescan it on every step.
                        let hold = max_partial_suffix(
                            &self.buf,
                            &[self.literals.invoke_close.as_str(), self.end.as_str()],
                        );
                        let emit_to = self.buf.len() - hold;
                        if emit_to > 0 {
                            self.buf.drain(..emit_to);
                        }
                        return;
                    };
                    match hit {
                        Advance::InvokeClose(pos) => {
                            self.buf.drain(..pos + self.literals.invoke_close.len());
                            self.state = State::InCalls;
                        }
                        Advance::BlockEnd(pos) => {
                            self.buf.drain(..pos);
                            self.state = State::InCalls;
                        }
                        Advance::Target(..) => {
                            unreachable!("DiscardingInvoke passes no targets")
                        }
                    }
                }
            }
        }
    }

    /// A name that never closed: the frame never named a callable
    /// function, so nothing it buffered can surface. Drop the buffer and
    /// wait for the invoke's close.
    fn abandon_nameless(&mut self) {
        self.buf.clear();
        self.state = State::DiscardingInvoke;
    }
}

/// The result of [`AttrWalker::advance`]: whichever of the state's own
/// targets, the invoke's `invoke_close`, or the block's `end` occurs first.
enum Advance {
    /// The target at this index (into the slice passed to `advance`), at
    /// this position.
    Target(usize, usize),
    /// The invoke's own close.
    InvokeClose(usize),
    /// The block's end.
    BlockEnd(usize),
}

impl StreamingParser for AttrWalker {
    fn push(&mut self, piece: &Piece) -> Vec<Event> {
        let mut out = Vec::new();
        match piece {
            // Unreachable for a fully text-delivered spec: `marker_ids`
            // covers only the reasoning ids and the terminator here, and
            // the gate consumes the reasoning channel before this walker.
            // EOS arrives as `Special` and is ignored, as `text_walker`
            // does. A `special` reasoning close after a call starts the
            // replay rule; DeepSeek's close is an ordinary token, which the
            // gate passes on as its text.
            Piece::Special { id } => {
                self.calls.closes_reasoning(*id, out.len());
            }
            Piece::Text { text } => {
                if !text.is_empty() {
                    self.buf.push_str(text);
                    self.drain(&mut out);
                }
            }
        }
        let mut settled = Vec::with_capacity(out.len());
        self.calls.settle(out, &mut settled);
        settled
    }

    fn finish(mut self: Box<Self>) -> Vec<Event> {
        let mut out = Vec::new();
        match self.state {
            State::Content => {
                let text = std::mem::take(&mut self.buf);
                self.calls.content(&text, &mut out);
            }
            State::InCalls => {
                let text = std::mem::take(&mut self.buf);
                self.prose(&text, &mut out);
            }
            // A nameless invoke buffered only frame text.
            State::InInvokeName | State::DiscardingInvoke => {}
            // A truncated invoke or parameter: hold back a partial suffix
            // of the marker the state waits on, then recover what the body
            // has and close the call partial, so the completed parameters
            // surface rather than a nameless empty-args call.
            State::InParams | State::InParamValue => {
                if matches!(self.state, State::InParams) {
                    // The state waits on three markers, and a cut stream
                    // can leave a prefix of any of them in the buffer: a
                    // new parameter's head, the invoke's close, or the
                    // block's end. Holding back the longest such suffix is
                    // what keeps frame text out of the body — a partial
                    // head or close that leaked in would read as a
                    // malformed parameter and cost everything the call
                    // had decoded so far.
                    let hold = max_partial_suffix(
                        &self.buf,
                        &[
                            self.literals.param_prefix.as_str(),
                            self.literals.invoke_close.as_str(),
                            self.end.as_str(),
                        ],
                    );
                    self.buf.truncate(self.buf.len() - hold);
                }
                let rest = std::mem::take(&mut self.buf);
                self.body.push_str(&rest);
                self.recover_body(&mut out);
                self.close_call(true, &mut out);
            }
        }
        let mut settled = Vec::with_capacity(out.len());
        self.calls.settle(out, &mut settled);
        self.calls.flush(&mut settled);
        settled
    }
}
