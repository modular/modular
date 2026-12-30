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

//! The text-incremental envelope walkers: [`TextEnvelopeWalker`] scans decoded
//! text for a `FunctionTag` call frame, and [`JsonObjectWalker`] for a
//! `JsonObject` one.
//!
//! A call is announced when `<function=NAME>` names it, not when `begin`
//! opens the frame: a `<tool_call>` that never names a function is not a
//! call, and announcing one at `begin` would make every malformed frame
//! surface downstream as a tool call with an empty name and empty arguments
//! (mammoth reports a call at its `ToolCallEnd` regardless of `partial`).
//! Deferring costs nothing observable — a host materializes nothing from
//! `ToolCallStart` alone — and the name follows `begin` within a token or
//! two. From there the walker scans forward through each
//! `<parameter=NAME>...</parameter>` tag and `end`. The whole body is
//! recovered atomically at the function's `close` — like the id-span
//! walker's per-call recovery, not per-token streaming — because
//! `parameter_tags` bodies (Qwen 3.5's shape) have no incremental JSON
//! grammar to stream fragments of. But *finding* that `close` is
//! per-parameter, not a single opaque span to the first `close` byte
//! sequence: a parameter's own value can legitimately contain the literal
//! text `</function>` (code, XML, prose), so only text *between* parameters
//! is searched for the function's close — never a parameter's own value,
//! which is bounded solely by its own `</parameter>`. This mirrors the
//! parity Python implementation's `_STATE_IN_FUNCTION`/`_STATE_IN_PARAMETER`
//! split in `qwen3_5_modulev3/tool_parser.py`.
//!
//! Unlike an id marker, a text marker can straddle two decode steps (e.g.
//! `<thi` then `nk>`), so the outer content scan holds back a marker's longest
//! partial suffix before emitting — the same technique `ReasoningGate`
//! already uses for `<think>`/`</think>`, via [`crate::scan::max_partial_suffix`].
//! The other states never emit from the buffer directly, so they only need to
//! wait for more text rather than hold anything back.
//!
//! Only [`TextCall::FunctionTag`] and [`TextCall::JsonObject`] are walked;
//! [`super::parser_for`] rejects `BareThenSep`, and a text spec that sets
//! `section` or `drop_markers`, with
//! [`super::ParserSupportError::UnsupportedTopology`] rather than
//! half-implement them here (no shipped document uses either field, and
//! `drop_markers` has no consumer anywhere in the crate yet).
//!
//! Every state but `Content` and `InParameterValue` scans for its own target
//! marker(s) bounded by the current call's frame: this call's own `end`, or
//! the next call's `begin`, appearing first means the frame is malformed (an
//! inner marker was skipped or never arrived) and must close as partial —
//! keeping the parameters it did recover — rather than let the scan run on
//! into the next frame's text. See
//! [`TextEnvelopeWalker::advance`]. `InParameterValue` is deliberately
//! exempt — a parameter's value is exactly the free-form text a frame
//! boundary would otherwise misfire on.

use super::calls::{CallStream, ReplayRule};
use crate::{
    envelope::{NameCodec, TextCall, TextEnvelope},
    events::{Event, Piece, StreamingParser},
    plan::ParserSeed,
    scan::max_partial_suffix,
    spec::{ArgumentSyntax, Marker, ValueSeam},
    value::{PARAMETER_OPEN_PREFIX, decode, decode_json_frame, parameter_tag_end},
};

/// Where the walker is within one call frame; `Content` also covers "no call
/// open yet" and "between two calls".
enum State {
    /// Scanning for `begin`. Content emitted here is suppressed once a call
    /// has been *announced* — the wire format puts assistant prose only before
    /// the first call, never between or after calls — but a frame that opened
    /// and never named a function does not silence the prose after it.
    Content,
    /// After `begin`, scanning for `open_prefix NAME open_suffix`.
    AfterCallOpen,
    /// Between parameters (or right after the function name): scanning for
    /// the next parameter's open or the function's own `close`. This seam
    /// should only ever be whitespace, so — unlike `InParameterValue` — it is
    /// as safe to frame-bound as any other inter-tag seam.
    InFunctionBody,
    /// Inside a parameter's value, scanning only for its own `</parameter>`.
    /// Never frame-bounded: the value may legitimately contain any text,
    /// including `</function>`, `<tool_call>`, or `</tool_call>`.
    ///
    /// TODO(DISTINF-523): the exemption has a ceiling — a value whose own
    /// `</parameter>` never arrives consumes every later call in the response,
    /// because nothing else can end this state. The parity Python parser has
    /// the same ceiling. Revisit if a bounded scan (a value-length cap, or a
    /// lookahead for `</parameter>` before committing) proves worth its own
    /// false-positive risk.
    InParameterValue,
    /// After `close`, scanning for `end`.
    AfterFunctionClose,
    /// A frame that opened but never named a callable function: scanning for
    /// its `end` so the frame's own markers are consumed rather than surfacing
    /// as assistant content.
    DiscardingFrame,
}

/// The result of [`TextEnvelopeWalker::advance`]: whichever of the state's own
/// targets, this call's `end`, or the next call's `begin` occurs first in the
/// scanned range. Ties go to the earliest-indexed `Target`, then `OuterEnd`,
/// then `NextBegin` — for this walker's literal markers a genuine tie never
/// happens (none is a prefix of another at a shared start byte), and
/// [`State::AfterFunctionClose`] and [`State::DiscardingFrame`] each pass
/// `end` as their own single target, so a `Target`/`OuterEnd` tie there is
/// `Target` by construction.
enum Advance {
    /// The target at this index (into the slice passed to `advance`), at this
    /// position.
    Target(usize, usize),
    /// This call's `end` occurs before every target: the call is malformed
    /// and closes here (the marker is consumed).
    OuterEnd(usize),
    /// The next call's `begin` occurs before every target and before any
    /// `end`: this call never got its own close, so it closes as partial
    /// without consuming the new marker.
    NextBegin(usize),
}

/// Walks the text-incremental `FunctionTag` topology: `begin` announces the
/// call, `open_prefix NAME open_suffix` names it, each parameter tag runs to
/// its own `</parameter>`, the function body ends at `close`, and `end`
/// closes the call.
pub struct TextEnvelopeWalker {
    begin: Marker,
    open_prefix: String,
    name: NameCodec,
    open_suffix: String,
    close: String,
    end: Marker,
    syntax: ArgumentSyntax,
    value_seam: ValueSeam,
    seed: ParserSeed,
    state: State,
    buf: String,
    /// The raw `parameter_tags` text accumulated across every parameter of
    /// the current call, decoded atomically once `close` is found. Built
    /// incrementally rather than sliced from `buf` in one shot, because
    /// finding `close` itself requires walking parameter-by-parameter.
    body: String,
    /// The per-stream call index, and content suppression past the first
    /// announced call. A frame that never names a function is not a call, so
    /// it neither consumes an index nor silences the assistant prose that
    /// follows it.
    calls: CallStream,
    /// The function this frame named, so the body decodes against that tool's
    /// plan. Empty until the name arrives, and for a name no tool declared —
    /// both of which fall to the level-1 rule the grammar rendered.
    call_name: String,
    /// Whether the current frame has been announced, so a frame abandoned
    /// before its name emits no events at all rather than a nameless call.
    call_open: bool,
    /// Set when the body decoder itself found the args malformed; combined
    /// with the stream's own truncation at `finish` when closing the call.
    body_partial: bool,
    /// Whether this call's args delta has already been emitted, so a frame
    /// abandoned after its `close` does not emit a second one and leave the
    /// host concatenating two JSON objects.
    args_recovered: bool,
    /// Whether the current frame opened at a bare `open_prefix`, with no
    /// `begin` before it: such a frame ends at its function's `close`, and an
    /// `end` right after it is the frame's own stray marker.
    bare: bool,
    /// Whether the content scanned so far ends a line, where a bare
    /// `open_prefix` opens a call.
    line_start: bool,
}

impl TextEnvelopeWalker {
    #[must_use]
    pub fn new(
        envelope: TextEnvelope,
        syntax: ArgumentSyntax,
        value_seam: ValueSeam,
        seed: ParserSeed,
        replay: Option<ReplayRule>,
    ) -> Self {
        let TextCall::FunctionTag {
            begin,
            open_prefix,
            name,
            open_suffix,
            close,
            end,
            ..
        } = envelope.call
        else {
            unreachable!("parser_for admits only the FunctionTag text-incremental layout")
        };
        // A replay after a second reasoning close is dropped (AGENT-923).
        let calls = CallStream::new(seed.schema_alternative()).dropping_replays(replay);
        Self {
            begin,
            open_prefix,
            name,
            open_suffix,
            close,
            end,
            syntax,
            value_seam,
            seed,
            state: State::Content,
            buf: String::new(),
            body: String::new(),
            calls,
            call_name: String::new(),
            call_open: false,
            body_partial: false,
            args_recovered: false,
            bare: false,
            line_start: true,
        }
    }

    /// Emits `text` as content, noting whether it ends a line.
    fn content(&mut self, text: &str, out: &mut Vec<Event>) {
        if let Some(last) = text.chars().last() {
            self.line_start = last == '\n';
        }
        self.calls.content(text, out);
    }

    /// The first `open_prefix` in `buf` that starts a line: Nemotron 3.5
    /// sometimes answers with `<function=NAME>…</function>` and no `begin`
    /// (AGENT-920), which vLLM's `qwen3_coder` parser serves as a call. Only
    /// one at a line's start counts, so prose that mentions the tag stays
    /// prose.
    fn bare_open(&self) -> Option<usize> {
        self.buf
            .match_indices(self.open_prefix.as_str())
            .map(|(at, _)| at)
            .find(|&at| {
                if at == 0 {
                    self.line_start
                } else {
                    self.buf[..at].ends_with('\n')
                }
            })
    }

    fn emit_args(&self, body_json: &str, out: &mut Vec<Event>) {
        if !body_json.is_empty() {
            out.push(Event::ToolCallArgsDelta {
                index: self.calls.current(),
                text: body_json.to_string(),
            });
        }
    }

    /// Closes the announced call, if there is one. A frame that never named a
    /// function was never announced, so it closes silently.
    fn close_call(&mut self, partial: bool, out: &mut Vec<Event>) {
        if self.call_open {
            out.push(Event::ToolCallEnd {
                index: self.calls.current(),
                partial: partial || self.body_partial,
            });
            self.call_open = false;
        }
        self.call_name.clear();
        self.body_partial = false;
        self.args_recovered = false;
        self.bare = false;
    }

    /// Recovers `self.body` (the accumulated raw `parameter_tags` text):
    /// decodes it, emits the args delta, and records whether the decoder
    /// itself found it malformed.
    fn recover_body(&mut self, out: &mut Vec<Event>) {
        let raw = std::mem::take(&mut self.body);
        // `parser_for` admits only `parameter_tags` for `FunctionTag`.
        let decoded = decode(
            self.syntax,
            &raw,
            self.seed.parameter_plan(&self.call_name),
            self.value_seam,
        )
        .expect("parser_for admits only parameter_tags for a FunctionTag layout");
        self.body_partial = decoded.partial;
        self.args_recovered = true;
        self.emit_args(&decoded.json, out);
    }

    /// Scans `self.buf[from..]` for every string in `targets`, this call's
    /// own `end`, and the next call's `begin`, returning whichever occurs
    /// first. `None` means none of them are in the buffer yet.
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
        if let Some(p) = rel(self.end.spelling())
            && p < best_pos
        {
            best_pos = p;
            best = Some(Advance::OuterEnd(p));
        }
        if let Some(p) = rel(self.begin.spelling())
            && p < best_pos
        {
            best = Some(Advance::NextBegin(p));
        }
        best
    }

    /// Closes the current call as partial because a frame-boundary marker
    /// (this call's `end`, or the next call's `begin`) won an [`advance`]
    /// scan instead of one of the state's own targets, and returns to
    /// `Content` so the next iteration re-scans there rather than crossing
    /// into the next frame's text.
    ///
    /// The parameters recovered before the frame broke are still emitted: a
    /// call missing only its `close` has real, well-formed arguments, and a
    /// host that surfaces the partial call (mammoth does) would otherwise
    /// report it with an empty `arguments` string no JSON parser accepts.
    /// `finish` recovers the body for the same reason when the stream simply
    /// stops. A frame abandoned after its `close` already emitted its args,
    /// so `args_recovered` keeps this from emitting a second object.
    ///
    /// [`advance`]: Self::advance
    fn abandon(&mut self, hit: Advance, out: &mut Vec<Event>) {
        let consumed_to = match hit {
            Advance::OuterEnd(p) => p + self.end.spelling().len(),
            Advance::NextBegin(p) => p,
            Advance::Target(..) => unreachable!("abandon is only called on a frame-boundary hit"),
        };
        self.buf.drain(..consumed_to);
        if self.call_open && !self.args_recovered {
            self.recover_body(out);
        }
        self.body.clear();
        self.close_call(true, out);
        self.state = State::Content;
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
                    let opened = match (self.buf.find(&begin), self.bare_open()) {
                        (Some(framed), Some(bare)) if bare < framed => Some((bare, true)),
                        (Some(framed), _) => Some((framed, false)),
                        (None, bare) => bare.map(|bare| (bare, true)),
                    };
                    let Some((pos, bare)) = opened else {
                        let hold = max_partial_suffix(
                            &self.buf,
                            &[begin.as_str(), self.open_prefix.as_str()],
                        );
                        let emit_to = self.buf.len() - hold;
                        if emit_to > 0 {
                            let text = self.buf[..emit_to].to_string();
                            self.content(&text, out);
                            self.buf.drain(..emit_to);
                        }
                        return;
                    };
                    if pos > 0 {
                        let text = self.buf[..pos].to_string();
                        self.content(&text, out);
                        self.buf.drain(..pos);
                        if self.calls.schema_locked() {
                            continue;
                        }
                    }
                    // A bare frame keeps its `open_prefix` for the name scan.
                    if !bare {
                        self.buf.drain(..begin.len());
                    }
                    self.bare = bare;
                    self.state = State::AfterCallOpen;
                }
                State::AfterCallOpen => {
                    let Some(hit) = self.advance(0, &[self.open_prefix.as_str()]) else {
                        return;
                    };
                    let Advance::Target(_, p) = hit else {
                        self.abandon(hit, out);
                        continue;
                    };
                    let after_prefix = p + self.open_prefix.len();
                    let Some(hit) = self.advance(after_prefix, &[self.open_suffix.as_str()]) else {
                        return;
                    };
                    let Advance::Target(_, name_end) = hit else {
                        self.abandon(hit, out);
                        continue;
                    };
                    let name = self.name.recover(&self.buf[after_prefix..name_end]);
                    let opened_to = name_end + self.open_suffix.len();
                    // A bare `<function=>` names nothing and has no `end` to
                    // discard to, so it is prose: discarding would drop the
                    // rest of the answer. A bare block naming a strict tool
                    // is prose too: the grammar holds a call only inside its
                    // frame, so its arguments were never checked.
                    if self.bare && (name.is_empty() || self.seed.is_framed_only(&name)) {
                        let text = self.buf[..opened_to].to_string();
                        self.buf.drain(..opened_to);
                        self.bare = false;
                        self.content(&text, out);
                        self.state = State::Content;
                        continue;
                    }
                    self.buf.drain(..opened_to);
                    // An empty spelling (`<function=>`) never names a callable
                    // function, so the frame is discarded to its `end` rather
                    // than reported as a call no host can dispatch.
                    if name.is_empty() {
                        self.state = State::DiscardingFrame;
                    } else {
                        let idx = self.calls.announce();
                        out.push(Event::ToolCallStart { index: idx });
                        out.push(Event::ToolCallName {
                            index: idx,
                            name: name.clone(),
                        });
                        self.call_name = name;
                        self.call_open = true;
                        self.state = State::InFunctionBody;
                    }
                }
                State::InFunctionBody => {
                    let Some(hit) = self.advance(0, &[PARAMETER_OPEN_PREFIX, self.close.as_str()])
                    else {
                        return;
                    };
                    match hit {
                        // A new parameter opens: the seam before it is
                        // whitespace, not part of any parameter's value, so it
                        // is dropped rather than appended to `body`.
                        Advance::Target(0, pos) => {
                            self.buf.drain(..pos);
                            self.state = State::InParameterValue;
                        }
                        // The function's own close, reached between
                        // parameters (or with no parameters at all).
                        Advance::Target(1, pos) => {
                            self.buf.drain(..pos + self.close.len());
                            self.recover_body(out);
                            self.state = State::AfterFunctionClose;
                        }
                        Advance::Target(..) => unreachable!("only two targets are passed"),
                        Advance::OuterEnd(_) | Advance::NextBegin(_) => {
                            self.abandon(hit, out);
                        }
                    }
                }
                State::InParameterValue => {
                    // Only this parameter's own end ends this state --
                    // deliberately not frame-bounded, since the value is
                    // free-form text that may contain `</function>`,
                    // `<tool_call>`, or `</tool_call>` without any of that
                    // closing anything. Where that end falls depends on the
                    // parameter's declared form: a container's inner string
                    // may spell `</parameter>`, and the grammar admits one
                    // that does.
                    let plan = self.seed.parameter_plan(&self.call_name);
                    let Some(end) = parameter_tag_end(&self.buf, plan) else {
                        return;
                    };
                    self.body.push_str(&self.buf[..end]);
                    self.buf.drain(..end);
                    self.state = State::InFunctionBody;
                }
                State::AfterFunctionClose => {
                    // The target already is `end`: `advance` cannot return
                    // `OuterEnd` here (target and end are the same scan), so
                    // only `Target` (closes cleanly) or `NextBegin` (closes
                    // partial, a peer call opened before this one's `end`
                    // ever arrived) are reachable.
                    let end = self.end.spelling().to_string();
                    if self.bare {
                        // A bare frame is whole at its `close`; an `end`
                        // after only whitespace is its own stray marker.
                        let rest = self.buf.trim_start();
                        if rest.is_empty() || (end.starts_with(rest) && rest != end) {
                            return;
                        }
                        let consumed = if rest.starts_with(&end) {
                            self.buf.len() - rest.len() + end.len()
                        } else {
                            0
                        };
                        self.buf.drain(..consumed);
                        self.close_call(false, out);
                        self.state = State::Content;
                        continue;
                    }
                    let Some(hit) = self.advance(0, &[&end]) else {
                        return;
                    };
                    let Advance::Target(_, pos) = hit else {
                        self.abandon(hit, out);
                        continue;
                    };
                    self.buf.drain(..pos + end.len());
                    self.close_call(false, out);
                    self.state = State::Content;
                }
                State::DiscardingFrame => {
                    // Nothing here is content and nothing here is a call: drop
                    // everything through this frame's own `end`, or up to a
                    // peer call's `begin` if that arrives first.
                    let end = self.end.spelling().to_string();
                    let Some(hit) = self.advance(0, &[&end]) else {
                        return;
                    };
                    match hit {
                        Advance::Target(_, pos) => self.buf.drain(..pos + end.len()),
                        Advance::NextBegin(pos) => self.buf.drain(..pos),
                        Advance::OuterEnd(_) => {
                            unreachable!("`end` is this state's own single target")
                        }
                    };
                    self.state = State::Content;
                }
            }
        }
    }
}

impl StreamingParser for TextEnvelopeWalker {
    fn push(&mut self, piece: &Piece) -> Vec<Event> {
        let mut out = Vec::new();
        match piece {
            // Unreachable for a fully text-delivered spec: `marker_ids` is
            // empty when every marker is text, so `classify` never emits
            // `Special` here. Handled defensively rather than assumed: only a
            // `special` reasoning close after a call has a role, the replay
            // rule's.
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
                self.content(&text, &mut out);
            }
            // Neither state ever named a function, so neither has a call to
            // close; whatever they buffered is frame text, not content.
            State::AfterCallOpen | State::DiscardingFrame => {}
            // Whatever is left in `buf` is either inter-parameter seam
            // garbage (InFunctionBody) or an unterminated parameter value
            // (InParameterValue); appending it to `body` before decoding
            // lets the decoder's own truncation handling mark the right
            // thing partial either way. A seam cut part-way through either
            // marker it waits on is held back first, or the decoder reads the
            // fragment as unparsable body text and drops the arguments already
            // recovered. Only the seam may hold one back: a value can
            // legitimately end in a prefix of its own close marker.
            State::InFunctionBody | State::InParameterValue => {
                if matches!(self.state, State::InFunctionBody) {
                    let hold = max_partial_suffix(
                        &self.buf,
                        &[PARAMETER_OPEN_PREFIX, self.close.as_str()],
                    );
                    self.buf.truncate(self.buf.len() - hold);
                }
                let rest = std::mem::take(&mut self.buf);
                self.body.push_str(&rest);
                self.recover_body(&mut out);
                self.close_call(true, &mut out);
            }
            // A bare frame is whole at its `close`.
            State::AfterFunctionClose => {
                self.close_call(!self.bare, &mut out);
            }
        }
        let mut settled = Vec::with_capacity(out.len());
        self.calls.settle(out, &mut settled);
        self.calls.flush(&mut settled);
        settled
    }
}

/// Walks the text-incremental `JsonObject` topology: `begin` opens a call and
/// the whole body is one JSON object, the `name_key` member naming the
/// function and the `args_key` member its arguments.
///
/// The body is recovered at the call's `end` rather than streamed: a JSON
/// object's name member can arrive after the arguments, so there is nothing to
/// announce before the object is read. A truncated stream completes the object
/// with the partial-JSON decoder and closes the call `partial`, and a body that
/// names nothing is no call at all.
///
/// The scan for `end` resumes where the last piece stopped instead of
/// restarting at the object's `{`: `end` may sit anywhere past the object and
/// a string member may spell it, so the scan carries the quote state it
/// stopped with and re-examines only as many trailing bytes as the marker is
/// long. A body arriving in thousands of pieces then costs its own size, not
/// its size times the pieces.
///
/// A body with a stray unbalanced `"` parks the scan inside a string, where
/// `end` is data rather than the frame's boundary: after that the walker finds
/// no end marker, so every later call in the response is swallowed into this
/// frame until `finish` emits it as one partial call.
pub(crate) struct JsonObjectWalker {
    begin: Marker,
    end: Marker,
    name_key: String,
    args_key: String,
    state: JsonObjectState,
    buf: String,
    /// Where the scan for `end` stopped in `buf`, and the quote state there.
    scan: CloseScan,
    calls: CallStream,
}

/// A resumable scan for the frame's `end` marker: `base` is the offset whose
/// quote state is (`in_string`, `escaped`), so every byte before `base` is
/// settled and the next piece resumes there.
#[derive(Debug, Default)]
struct CloseScan {
    base: usize,
    in_string: bool,
    escaped: bool,
    /// Bytes this scan has examined, so a test can bound the work by the
    /// body's length rather than by a wall clock. Compiled out of release
    /// builds, where nothing reads it.
    #[cfg(test)]
    visited: usize,
}

enum JsonObjectState {
    /// Scanning for `begin`.
    Content,
    /// After `begin`, accumulating the object until `end`.
    InCall,
}

impl JsonObjectWalker {
    #[must_use]
    pub(crate) fn new(
        envelope: TextEnvelope,
        seed: ParserSeed,
        replay: Option<ReplayRule>,
    ) -> Self {
        let TextCall::JsonObject {
            begin,
            end,
            name_key,
            args_key,
            ..
        } = envelope.call
        else {
            unreachable!("parser_for admits only the JsonObject layout here")
        };
        Self {
            begin,
            end,
            name_key,
            args_key,
            state: JsonObjectState::Content,
            buf: String::new(),
            scan: CloseScan::default(),
            calls: CallStream::new(seed.schema_alternative()).dropping_replays(replay),
        }
    }

    /// Recovers one call's body: the frame decoder names the call and decodes
    /// its arguments, and a frame that names nothing is no call.
    fn recover(&mut self, body: &str, partial: bool, out: &mut Vec<Event>) {
        if let Some((name, decoded)) = decode_json_frame(body, &self.name_key, &self.args_key) {
            let index = self.calls.announce();
            out.push(Event::ToolCallStart { index });
            out.push(Event::ToolCallName { index, name });
            if !decoded.json.is_empty() {
                out.push(Event::ToolCallArgsDelta {
                    index,
                    text: decoded.json,
                });
            }
            out.push(Event::ToolCallEnd {
                index,
                partial: partial || decoded.partial,
            });
        }
    }

    /// Consumes the buffer one frame at a time, holding back a marker's partial
    /// suffix when the state's own target is not present yet.
    ///
    /// Content goes through the call stream, so prose before the first call is
    /// emitted and prose after one is suppressed; and once the request's schema
    /// branch is locked no opener is recognized, so a `response_format` answer
    /// that spells the opener in a string is content, not a call.
    fn drain(&mut self, out: &mut Vec<Event>) {
        loop {
            match self.state {
                JsonObjectState::Content => {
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
                    // The buffer now starts at the body, so the scan restarts
                    // with it.
                    self.scan = CloseScan::default();
                    self.state = JsonObjectState::InCall;
                }
                JsonObjectState::InCall => {
                    let end = self.end.spelling().to_string();
                    let Some(close) = find_close(&mut self.scan, &self.buf, &end) else {
                        // The object is read whole at `end`, so only the end
                        // marker's partial suffix needs more text.
                        return;
                    };
                    let body = self.buf[..close].to_string();
                    self.buf.drain(..close + end.len());
                    self.recover(&body, false, out);
                    self.state = JsonObjectState::Content;
                }
            }
        }
    }
}

/// Finds the first `close` spelling outside a JSON string, resuming the scan
/// `scan` carries. `None` when none is present yet; a `close` inside a string
/// member — `{"text": "a </call> b"}` — is data, not the frame's boundary.
///
/// The marker can straddle two pieces, so the scan re-examines the bytes from
/// `close.len() - 1` before the end of the last piece, with the quote state
/// recorded at that same offset: a string that opens or closes across the
/// boundary is read as it would be in one piece, and the work is the new bytes
/// plus the marker's own length rather than the whole body again.
fn find_close(scan: &mut CloseScan, buf: &str, close: &str) -> Option<usize> {
    let start = scan.base.min(buf.len());
    let resume_at = buf
        .len()
        .saturating_sub(close.len().saturating_sub(1))
        .max(start);
    let mut in_string = scan.in_string;
    let mut escaped = scan.escaped;
    for (idx, byte) in buf.bytes().enumerate().skip(start) {
        #[cfg(test)]
        {
            scan.visited += 1;
        }
        // Inside a string only quotes and escapes move the state. Outside one
        // every character is a possible marker start: a marker's spelling is
        // any non-empty string, so it may begin with a multi-byte character.
        // The check runs at a character boundary, which also skips a
        // continuation byte without slicing inside a character.
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
        } else if byte == b'"' {
            in_string = true;
        } else if buf.is_char_boundary(idx) && buf[idx..].starts_with(close) {
            return Some(idx);
        }
        if idx + 1 == resume_at {
            scan.base = resume_at;
            scan.in_string = in_string;
            scan.escaped = escaped;
        }
    }
    None
}

impl StreamingParser for JsonObjectWalker {
    fn push(&mut self, piece: &Piece) -> Vec<Event> {
        let mut out = Vec::new();
        match piece {
            // Unreachable for a fully text-delivered spec: `marker_ids` is
            // empty when every marker is text, so `classify` never emits
            // `Special` here.
            Piece::Special { .. } => {}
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
            JsonObjectState::Content => {
                let text = std::mem::take(&mut self.buf);
                self.calls.content(&text, &mut out);
            }
            JsonObjectState::InCall => {
                let end = self.end.spelling().to_string();
                let hold = max_partial_suffix(&self.buf, &[end.as_str()]);
                self.buf.truncate(self.buf.len() - hold);
                let body = std::mem::take(&mut self.buf);
                self.recover(&body, true, &mut out);
            }
        }
        let mut settled = Vec::with_capacity(out.len());
        self.calls.settle(out, &mut settled);
        self.calls.flush(&mut settled);
        settled
    }
}

#[cfg(test)]
mod json_object_tests {
    use super::*;
    use crate::{
        events::{Event, Piece, testing::run},
        plan::ParserSeed,
        reasoning::{InitialReasoningState, ReasoningMode},
        spec::{CallShape, Delivery, FormatSpec, NameLayout},
    };

    fn spec() -> FormatSpec {
        FormatSpec::builder()
            .call(CallShape {
                begin: Marker::text("<tool_call>"),
                end: Marker::text("</tool_call>"),
                section: None,
                sep: None,
                name_layout: NameLayout::JsonObject {
                    name_key: "name".to_string(),
                    args_key: "arguments".to_string(),
                },
            })
            .delivery(Delivery::Text {
                drop_markers: Vec::new(),
            })
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .expect("spec builds")
    }

    fn seed() -> ParserSeed {
        ParserSeed::without_value_plans(ReasoningMode::Off, InitialReasoningState::Inactive, true)
    }

    fn pieces(text: &str, streamed: bool) -> Vec<Piece> {
        if streamed {
            text.chars()
                .map(|c| Piece::Text {
                    text: c.to_string(),
                })
                .collect()
        } else {
            vec![Piece::Text {
                text: text.to_string(),
            }]
        }
    }

    fn names(events: &[Event]) -> Vec<String> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallName { name, .. } => Some(name.clone()),
                _ => None,
            })
            .collect()
    }

    fn arguments(events: &[Event]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallArgsDelta { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_call_parses_whole_and_streamed() {
        let text = concat!(
            "Hi.\n<tool_call>\n",
            r#"{"name": "get_weather", "arguments": {"city": "Paris"}}"#,
            "\n</tool_call>"
        );
        for streamed in [false, true] {
            let parser = crate::parser_for(&spec(), &seed()).unwrap();
            let events = run(parser, &pieces(text, streamed));
            assert_eq!(names(&events), ["get_weather"], "streamed={streamed}");
            assert_eq!(
                arguments(&events),
                r#"{"city":"Paris"}"#,
                "streamed={streamed}"
            );
            assert!(
                events
                    .iter()
                    .any(|event| matches!(event, Event::ToolCallEnd { partial: false, .. })),
                "streamed={streamed}"
            );
        }
    }

    #[test]
    fn a_close_inside_a_json_string_is_data() {
        let text = concat!(
            "<tool_call>",
            r#"{"name": "f", "arguments": {"text": "a </tool_call> b"}}"#,
            "</tool_call>"
        );
        for streamed in [false, true] {
            let parser = crate::parser_for(&spec(), &seed()).unwrap();
            let events = run(parser, &pieces(text, streamed));
            assert!(
                arguments(&events).contains("a </tool_call> b"),
                "streamed={streamed}: {}",
                arguments(&events)
            );
        }
    }

    /// A marker's spelling is any non-empty string, so it may begin with a
    /// multi-byte character. The scan matches it at a character boundary, so
    /// the call closes at its own end marker rather than running to `finish`
    /// as one partial frame that swallows every later call.
    #[test]
    fn a_multibyte_end_marker_closes_the_call() {
        let spec = FormatSpec::builder()
            .call(CallShape {
                begin: Marker::text("＜tool_call＞"),
                end: Marker::text("＜/tool_call＞"),
                section: None,
                sep: None,
                name_layout: NameLayout::JsonObject {
                    name_key: "name".to_string(),
                    args_key: "arguments".to_string(),
                },
            })
            .delivery(Delivery::Text {
                drop_markers: Vec::new(),
            })
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .expect("spec builds");
        let text = concat!(
            "Hi.\n＜tool_call＞\n",
            r#"{"name": "f", "arguments": {"text": "a ＜/tool_call＞ b"}}"#,
            "\n＜/tool_call＞\nBye."
        );
        for streamed in [false, true] {
            let parser = crate::parser_for(&spec, &seed()).unwrap();
            let events = run(parser, &pieces(text, streamed));
            assert_eq!(names(&events), ["f"], "streamed={streamed}");
            assert_eq!(
                arguments(&events),
                r#"{"text":"a ＜/tool_call＞ b"}"#,
                "streamed={streamed}"
            );
            assert!(
                events
                    .iter()
                    .any(|event| matches!(event, Event::ToolCallEnd { partial: false, .. })),
                "streamed={streamed}: {events:?}"
            );
        }
    }

    #[test]
    fn a_truncated_call_closes_partial_with_its_name() {
        let text = concat!(
            "<tool_call>\n",
            r#"{"name": "get_weather", "arguments": {"city": "Par"#
        );
        let parser = crate::parser_for(&spec(), &seed()).unwrap();
        let events = run(parser, &pieces(text, false));
        assert_eq!(names(&events), ["get_weather"]);
        assert!(
            events
                .iter()
                .any(|event| matches!(event, Event::ToolCallEnd { partial: true, .. })),
            "{events:?}"
        );
    }

    /// A request carrying a response schema beside its tools locks the schema
    /// branch: an answer that spells the call markers inside a JSON string is
    /// that string, not a call.
    #[test]
    fn a_locked_schema_reads_the_opener_as_content() {
        let constraints = crate::testing::plan_holding_schemas(
            &spec(),
            &crate::ConstraintRequest {
                tools_json: r#"[{"type":"function","function":{"name":"f",
                    "parameters":{"type":"object","properties":{"text":{"type":"string"}}}}}]"#,
                tool_choice: crate::ToolChoice::Auto,
                response_schema: Some(r#"{"type":"object"}"#),
                parallel_tool_calls: true,
                reasoning_intent: crate::ReasoningIntent::Off,
            },
            &crate::testing::certified_prompt(),
        )
        .expect("the request plans");
        assert!(
            constraints.seed.schema_alternative(),
            "the request carries a schema branch to lock"
        );
        let answer = r#"{"answer": "a <tool_call> marker"}"#;
        let parser = crate::parser_for(&spec(), &constraints.seed).unwrap();
        let events = run(parser, &pieces(answer, true));
        let content: String = events
            .iter()
            .filter_map(|event| match event {
                Event::ContentDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content, answer, "the answer is content, whole");
        assert!(names(&events).is_empty(), "{events:?}");
    }

    #[test]
    fn a_frame_that_names_nothing_is_no_call() {
        let text = r#"<tool_call>{"arguments": {"city": "Paris"}}</tool_call>"#;
        let parser = crate::parser_for(&spec(), &seed()).unwrap();
        let events = run(parser, &pieces(text, false));
        assert!(names(&events).is_empty(), "{events:?}");
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Event::ToolCallStart { .. })),
            "{events:?}"
        );
    }

    #[test]
    fn a_call_is_announced_once_and_silences_the_prose_after_it() {
        let text = concat!(
            "Before.\n<tool_call>{",
            r#""name": "f", "arguments": {}"#,
            "}</tool_call>\nAfter."
        );
        let parser = crate::parser_for(&spec(), &seed()).unwrap();
        let events = run(parser, &pieces(text, false));
        assert_eq!(names(&events), ["f"]);
        let content: String = events
            .iter()
            .filter_map(|event| match event {
                Event::ContentDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content, "Before.\n", "prose after the call is dropped");
    }

    /// The quote state a scan that reads `text` from its first byte holds at
    /// its end: the reference a resumed scan's recorded state must match.
    fn quote_state(text: &str) -> (bool, bool) {
        let (mut in_string, mut escaped) = (false, false);
        for byte in text.bytes() {
            if in_string {
                if escaped {
                    escaped = false;
                } else if byte == b'\\' {
                    escaped = true;
                } else if byte == b'"' {
                    in_string = false;
                }
            } else if byte == b'"' {
                in_string = true;
            }
        }
        (in_string, escaped)
    }

    /// The scan for `end` resumes where the last piece stopped, so a body
    /// arriving one byte at a time costs the body, not the body times the
    /// pieces: each push settles one more byte and re-examines only the
    /// marker's own length behind it. A scan restarting at the object's `{`
    /// grows its work with the body squared — for this body, tens of
    /// billions of bytes — so the per-push bound here fails within the first
    /// few dozen pushes instead of the case merely finishing slowly.
    #[test]
    fn a_large_body_arriving_in_single_bytes_is_read_whole() {
        let filler = "x".repeat(128 * 1024);
        let body = format!(r#"{{"name": "f", "arguments": {{"text": "{filler}"}}}}"#);
        let close = "</tool_call>";

        let mut scan = CloseScan::default();
        let mut buf = String::new();
        for byte in body.bytes() {
            buf.push(char::from(byte));
            let settled = scan.visited;
            assert_eq!(
                find_close(&mut scan, &buf, close),
                None,
                "the body holds no end marker"
            );
            assert!(
                buf.len() - scan.base <= close.len(),
                "the scan settled {} of the {} bytes pushed",
                scan.base,
                buf.len()
            );
            assert!(
                scan.visited - settled <= close.len() + 1,
                "a push of one byte examined {} of the {} bytes pushed",
                scan.visited - settled,
                buf.len()
            );
        }
        assert!(
            scan.visited <= buf.len() * (close.len() + 1),
            "{} bytes examined for a {} byte body",
            scan.visited,
            buf.len()
        );
        buf.push_str(close);
        assert_eq!(find_close(&mut scan, &buf, close), Some(body.len()));

        let text = format!("<tool_call>\n{body}\n</tool_call>");
        let parser = crate::parser_for(&spec(), &seed()).unwrap();
        let events = run(parser, &pieces(&text, true));
        assert_eq!(names(&events), ["f"]);
        assert_eq!(arguments(&events), format!("{{\"text\":\"{filler}\"}}"));
    }

    /// A close marker split across two pieces is still found, and the second
    /// piece resumes from the offset the first settled rather than from the
    /// object's `{`: the recorded offset carries the quote state the bytes
    /// before it imply, and the second piece examines only itself. Every
    /// split point is tried, so the boundary falls inside the marker, inside
    /// a string that spells the marker, and next to an escaped quote.
    #[test]
    fn a_close_marker_split_across_pieces_is_found() {
        let text = concat!(
            "<tool_call>\n",
            r#"{"name": "f", "arguments": {"text": "a </tool_call> b \"q\" \\ end"}}"#,
            "\n</tool_call>"
        );
        let close = "</tool_call>";
        let whole = {
            let parser = crate::parser_for(&spec(), &seed()).unwrap();
            run(parser, &pieces(text, false))
        };
        assert_eq!(names(&whole), ["f"]);
        for split in 0..=text.len() {
            let (head, tail) = text.split_at(split);

            let mut scan = CloseScan::default();
            if find_close(&mut scan, head, close).is_none() {
                assert_eq!(
                    scan.base,
                    head.len().saturating_sub(close.len() - 1),
                    "split at {split}"
                );
                assert_eq!(
                    (scan.in_string, scan.escaped),
                    quote_state(&head[..scan.base]),
                    "split at {split}: the resume point carries the quote state the bytes \
                     before it imply"
                );
                let settled = scan.visited;
                assert_eq!(
                    find_close(&mut scan, text, close),
                    Some(text.len() - close.len()),
                    "split at {split}"
                );
                assert!(
                    scan.visited - settled <= tail.len() + close.len(),
                    "split at {split}: the second piece examined {} bytes for a {} byte tail",
                    scan.visited - settled,
                    tail.len()
                );
            }

            let pieces = [
                Piece::Text {
                    text: head.to_string(),
                },
                Piece::Text {
                    text: tail.to_string(),
                },
            ];
            let parser = crate::parser_for(&spec(), &seed()).unwrap();
            let events = run(parser, &pieces);
            assert_eq!(names(&events), names(&whole), "split at {split}");
            assert_eq!(arguments(&events), arguments(&whole), "split at {split}");
            assert!(
                events
                    .iter()
                    .any(|event| matches!(event, Event::ToolCallEnd { partial: false, .. })),
                "split at {split}: {events:?}"
            );
        }
    }
}
