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

//! The reasoning gate: peels the reasoning channel off a piece stream and
//! forwards everything else to an inner [`StreamingParser`].

use std::sync::Arc;

use formatspec_wire::TokenId;

use super::calls::Literals;
use crate::{
    envelope::Envelope,
    events::{Event, Piece, StreamingParser},
    reasoning::{InitialReasoningState, exit_markers},
    scan::{common_prefix_len, max_partial_suffix},
    spec::{FormatSpec, Marker, ReasoningDef},
};

/// Peels the reasoning channel, then forwards everything else to `inner`.
pub struct ReasoningGate {
    reasoning: ReasoningDef,
    inner: Box<dyn StreamingParser>,
    in_reasoning: bool,
    started: bool,
    ended: bool,
    buf: String,
    /// Withheld rather than dropped, so a non-prefix candidate is still emittable.
    prefix_candidate: Option<String>,
    /// The reasoning's tail that is, or could grow into, `strip_suffix`. Only
    /// what ends the region decides whether it was framing.
    suffix_candidate: String,
    texts: Arc<TextMarkers>,
    /// [`exit_markers`] delivered as ids, matched against a [`Piece::Special`].
    exit_ids: Vec<TokenId>,
    /// The text that leads an id-delivered envelope opening, and that
    /// opening's id: a section-batch model writes its namespace before the
    /// section token. Held back while it may still be that, so a call opened
    /// from inside the channel does not leave its namespace in the reasoning.
    exit_lead: Option<(String, TokenId)>,
    /// The section markers such a lead belongs to: inside the channel they
    /// leave it only as a led opening, and are reasoning text otherwise.
    led_ids: Vec<TokenId>,
    literals: Literals,
    /// Set once the turn has produced anything but a reasoning close, so the
    /// stray close an unthinking turn leads with is told from one written
    /// later as text.
    turn_started: bool,
    starts_in_reasoning: bool,
    may_open: bool,
    /// Set when the gate is seeded into an open reasoning block whose opener
    /// is text-delivered. The prompt is *contracted* to have prefilled that
    /// opener, but nothing verifies it: `reasoning::scan_prompt_tail` matches
    /// token ids, so a text-delivered marker leaves the contract unrefined,
    /// and `PromptOrigin::CustomTemplate` skips the scan entirely. A model
    /// that emits the opener anyway would otherwise leak it verbatim into
    /// `reasoning_content`, so the first text still gets one chance to be it.
    /// Cleared as soon as that text decides the question either way.
    seeded_open_pending: bool,
    close_suffix_pending: bool,
    /// Whether the request offers a `response_format` beside tools on a
    /// surface whose markers are plain tokens — `glm_xml` — so the schema's
    /// answer can spell one inside a JSON string.
    schema_answer: bool,
    /// Set once the schema's answer has committed: every marker id after it
    /// is the text it spells, data inside the answer, not a channel boundary.
    schema_answer_committed: bool,
    /// The stray close rule, when it applies: see [`StrayClose`].
    stray_close: Option<StrayClose>,
}

/// A reasoning close the model writes again right after the real one.
///
/// Asked to repeat calls from its history, Nemotron 3.5 can quote the turn it
/// is about to write, close included, as the last thing it reasons: the close
/// is the real one, so the reasoning ends there, and the model then writes
/// the close the quote led up to before its calls (AGENT-923). Once the
/// reasoning has ended at its own close, a close that follows it with only
/// whitespace between is that stray close: it, the whitespace before it and
/// the `close_suffix` after it are dropped rather than reaching the answer as
/// text. Whitespace past the suffix stays: a call block's opening can start
/// with it, as DeepSeek's does.
///
/// Only a close with nothing but whitespace since the real one is dropped.
/// Text before it is the answer's, which has reached the client by the time
/// a close could show it was the reasoning's, so the close after it is left
/// as the text it is. The rule applies on the specs that drop replayed calls
/// ([`FormatSpec::drops_replayed_calls`]), the surfaces where a second close
/// can reach the answer.
#[derive(Default)]
struct StrayClose {
    /// Set from the reasoning's own close until the answer shows anything but
    /// whitespace or a stray close.
    watching: bool,
    /// What arrived since the close while watching: whitespace, then what
    /// could still be the start of the close's text or of its suffix.
    held: String,
    /// Set right after a stray close, while its `close_suffix` may follow.
    after_close: bool,
}

/// What the text scan of `buf` looks for, fixed at construction. A marker
/// delivered as an id never appears here.
struct TextMarkers {
    open: Option<String>,
    close: Option<String>,
    /// [`exit_markers`] delivered as text.
    exits: Vec<String>,
    /// What to hold back a partial tail of before the channel opens: the open
    /// and the exits.
    before_open: Vec<String>,
    /// As `before_open`, inside the channel: the close and the exits.
    in_region: Vec<String>,
}

impl TextMarkers {
    fn new(reasoning: &ReasoningDef, exits: Vec<String>) -> Self {
        let text_of = |marker: &Marker| {
            marker
                .token_id()
                .is_none()
                .then(|| marker.spelling().to_string())
        };
        let open = text_of(&reasoning.open);
        let close = text_of(&reasoning.close);
        let with_exits = |marker: &Option<String>| {
            marker
                .iter()
                .chain(&exits)
                .cloned()
                .collect::<Vec<String>>()
        };
        Self {
            before_open: with_exits(&open),
            in_region: with_exits(&close),
            open,
            close,
            exits,
        }
    }
}

impl ReasoningGate {
    /// Builds a gate over `inner` for a reasoning model, seeded by the resolved
    /// initial reasoning state ([`InitialReasoningState::Active`] begins
    /// in-region).
    #[must_use]
    #[expect(clippy::too_many_arguments, reason = "the facts parser_for resolves")]
    pub(super) fn new(
        spec: &FormatSpec,
        reasoning: ReasoningDef,
        inner: Box<dyn StreamingParser>,
        initial: InitialReasoningState,
        parse_tool_calls: bool,
        may_open: bool,
        schema_answer: bool,
        literals: Literals,
        drops_stray_close: bool,
    ) -> Self {
        let section = match spec.envelope() {
            Envelope::SectionBatch(batch) if parse_tool_calls => Some(batch),
            _ => None,
        };
        let exit_lead = section.and_then(|batch| {
            let begin = batch.section.begin.token_id()?;
            Some((batch.ns_text.clone(), begin))
        });
        let led_ids = section
            .into_iter()
            .flat_map(|batch| [&batch.section.begin, &batch.section.end])
            .filter_map(Marker::token_id)
            .collect();
        let texts = TextMarkers::new(
            &reasoning,
            exit_markers(spec, parse_tool_calls)
                .filter(|m| m.token_id().is_none())
                .map(|m| m.spelling().to_string())
                .collect(),
        );
        Self {
            // Armed on entry to the region, which every path takes first.
            prefix_candidate: None,
            suffix_candidate: String::new(),
            reasoning,
            inner,
            in_reasoning: false,
            started: false,
            ended: false,
            buf: String::new(),
            texts: Arc::new(texts),
            exit_ids: exit_markers(spec, parse_tool_calls)
                .filter_map(Marker::token_id)
                .collect(),
            exit_lead,
            led_ids,
            literals,
            turn_started: false,
            starts_in_reasoning: matches!(initial, InitialReasoningState::Active),
            may_open,
            schema_answer,
            schema_answer_committed: false,
            seeded_open_pending: false,
            close_suffix_pending: false,
            stray_close: drops_stray_close.then(StrayClose::default),
        }
    }

    fn ensure_started(&mut self, out: &mut Vec<Event>) {
        if !self.started {
            self.started = true;
            self.in_reasoning = true;
            self.arm_prefix();
            out.push(Event::ReasoningStart);
        }
    }

    /// `at_close` when the region's own close marker ends it, rather than a
    /// structural marker or the end of the stream.
    fn end_reasoning(&mut self, at_close: bool, out: &mut Vec<Event>) {
        if (self.started || self.in_reasoning) && !self.ended {
            self.release_prefix_candidate(out);
            self.settle_suffix(at_close, out);
            self.ended = true;
            self.in_reasoning = false;
            out.push(Event::ReasoningEnd);
            self.watch_stray_close(at_close);
        }
    }

    /// Re-open an id-delivered reasoning channel (a model may emit several per
    /// turn).
    fn open_reasoning_channel(&mut self, out: &mut Vec<Event>) {
        // An id opener can re-enter a channel that a text boundary ended.
        self.ended = false;
        self.release_prefix_candidate(out);
        self.settle_suffix(false, out);
        self.arm_prefix();
        if !self.in_reasoning {
            self.in_reasoning = true;
            out.push(Event::ReasoningStart);
        }
    }

    /// Close an id-delivered reasoning channel; `at_close` as for
    /// [`Self::end_reasoning`].
    fn close_reasoning_channel(&mut self, at_close: bool, out: &mut Vec<Event>) {
        if self.in_reasoning {
            self.release_prefix_candidate(out);
            self.settle_suffix(at_close, out);
            self.in_reasoning = false;
            out.push(Event::ReasoningEnd);
            self.watch_stray_close(at_close);
        }
    }

    /// Starts watching for a stray close when the reasoning's own close ended
    /// it.
    fn watch_stray_close(&mut self, at_close: bool) {
        if let Some(stray) = &mut self.stray_close {
            *stray = StrayClose {
                watching: at_close,
                ..StrayClose::default()
            };
        }
    }

    /// Answer text on its way to `inner`, through the [`StrayClose`] rule
    /// while it watches.
    fn answer(&mut self, text: &str, out: &mut Vec<Event>) {
        let close = self.texts.close.as_deref();
        let suffix = self.reasoning.close_suffix.as_str();
        let Some(stray) = self.stray_close.as_mut().filter(|stray| stray.watching) else {
            out.extend(self.inner.push(&Piece::Text {
                text: text.to_string(),
            }));
            return;
        };
        stray.held.push_str(text);
        loop {
            if stray.after_close {
                if suffix.is_empty() || stray.held.starts_with(suffix) {
                    stray.held.drain(..suffix.len());
                } else if suffix.starts_with(stray.held.as_str()) {
                    return;
                }
                stray.after_close = false;
            }
            let rest = stray.held.trim_start();
            if let Some(close) = close {
                if rest.starts_with(close) {
                    let to = stray.held.len() - rest.len() + close.len();
                    stray.held.drain(..to);
                    stray.after_close = true;
                    continue;
                }
                if !rest.is_empty() && close.starts_with(rest) {
                    return;
                }
            }
            if rest.is_empty() {
                return;
            }
            stray.watching = false;
            let held = std::mem::take(&mut stray.held);
            out.extend(self.inner.push(&Piece::Text { text: held }));
            return;
        }
    }

    /// Ends the [`StrayClose`] watch when a marker id or the end of the
    /// stream comes next: what it held was the answer's, and reaches `inner`.
    fn settle_stray_close(&mut self, out: &mut Vec<Event>) {
        let Some(stray) = self.stray_close.as_mut().filter(|stray| stray.watching) else {
            return;
        };
        stray.watching = false;
        let held = std::mem::take(&mut stray.held);
        if !held.is_empty() {
            out.extend(self.inner.push(&Piece::Text { text: held }));
        }
    }

    /// Whether `id` is a stray close the [`StrayClose`] rule drops: the
    /// reasoning's close id, after only whitespace since its own close.
    fn drops_stray_close_id(&mut self, id: TokenId) -> bool {
        let Some(stray) = self.stray_close.as_mut().filter(|stray| stray.watching) else {
            return false;
        };
        if !self.reasoning.close.matches_id(id) || !stray.held.trim_start().is_empty() {
            return false;
        }
        stray.held.clear();
        stray.after_close = true;
        true
    }

    fn arm_prefix(&mut self) {
        self.prefix_candidate = (!self.reasoning.strip_prefix.is_empty()).then(String::new);
    }

    /// Give back a candidate that never completed: it was ordinary text, so its
    /// tail can still be the suffix.
    fn release_prefix_candidate(&mut self, out: &mut Vec<Event>) {
        if let Some(seen) = self.prefix_candidate.take() {
            self.emit_reasoning(&seen, out);
        }
    }

    /// The suffix candidate was framing only if it is the whole `strip_suffix`
    /// and the close marker follows it; anything else is the model's text.
    fn settle_suffix(&mut self, at_close: bool, out: &mut Vec<Event>) {
        let held = std::mem::take(&mut self.suffix_candidate);
        if held.is_empty() || (at_close && held == self.reasoning.strip_suffix) {
            return;
        }
        out.push(Event::ReasoningDelta { text: held });
    }

    fn take_close_suffix(&mut self) -> bool {
        if !self.close_suffix_pending {
            return false;
        }
        let suffix = self.reasoning.close_suffix.as_str();
        if self.buf.starts_with(suffix) {
            self.buf.drain(..suffix.len());
        } else if common_prefix_len(&self.buf, suffix) == self.buf.len() {
            return true;
        }
        self.close_suffix_pending = false;
        false
    }

    fn release_close_suffix(&mut self, out: &mut Vec<Event>) {
        if self.close_suffix_pending {
            self.close_suffix_pending = false;
            let held = std::mem::take(&mut self.buf);
            self.route_text(&held, out);
        }
    }

    /// `strip_prefix` is the tail of the reasoning open delivered as text, so it is
    /// the prefix only when it arrives whole at the start of the region. A tail
    /// that could be `strip_suffix` waits for the region's end to decide it.
    fn emit_reasoning(&mut self, mut text: &str, out: &mut Vec<Event>) {
        // Nothing is armed or held, so the text is the delta as it stands.
        if self.prefix_candidate.is_none() && self.reasoning.strip_suffix.is_empty() {
            if !text.is_empty() {
                out.push(Event::ReasoningDelta {
                    text: text.to_string(),
                });
            }
            return;
        }
        let mut released = String::new();
        if let Some(seen) = self.prefix_candidate.take() {
            let want = &self.reasoning.strip_prefix[seen.len()..];
            let n = common_prefix_len(text, want);
            if n == want.len() {
                text = &text[n..];
            } else if n == text.len() {
                // Still viable, and nothing after it to judge by.
                self.prefix_candidate = Some(seen + text);
                return;
            } else {
                released = seen;
            }
        }
        let mut pending = std::mem::take(&mut self.suffix_candidate) + &released + text;
        let held = max_partial_suffix(&pending, &[&self.reasoning.strip_suffix]);
        self.suffix_candidate = pending.split_off(pending.len() - held);
        if !pending.is_empty() {
            out.push(Event::ReasoningDelta { text: pending });
        }
    }

    fn route_text(&mut self, text: &str, out: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        if self.in_reasoning {
            self.emit_reasoning(text, out);
        } else {
            self.note_schema_answer(text);
            self.answer(text, out);
        }
    }

    /// Content text: it commits the schema answer's branch, so a marker id
    /// after it is the answer's data.
    fn note_schema_answer(&mut self, text: &str) {
        if self.schema_answer
            && text
                .bytes()
                .any(|byte| !matches!(byte, b' ' | b'\t' | b'\n' | b'\r'))
        {
            self.schema_answer_committed = true;
        }
    }

    /// Reasoning text on an id-delivered channel, holding back a tail that
    /// may still grow into the envelope lead.
    fn reason(&mut self, text: &str, out: &mut Vec<Event>) {
        let Some((lead, _)) = &self.exit_lead else {
            self.emit_reasoning(text, out);
            return;
        };
        self.buf.push_str(text);
        let hold = max_partial_suffix(&self.buf, &[lead]);
        let emit: String = self.buf.drain(..self.buf.len() - hold).collect();
        self.emit_reasoning(&emit, out);
    }

    /// A held lead the channel's own marker settles was reasoning text.
    fn release_lead(&mut self, out: &mut Vec<Event>) {
        if self.in_reasoning && !self.buf.is_empty() {
            let held = std::mem::take(&mut self.buf);
            self.emit_reasoning(&held, out);
        }
    }

    fn drain_text_buffer(&mut self, out: &mut Vec<Event>) {
        let texts = Arc::clone(&self.texts);
        let open = texts.open.as_deref();
        let close = texts.close.as_deref();
        loop {
            if self.ended {
                if self.take_close_suffix() {
                    return;
                }
                if !self.buf.is_empty() {
                    let rest = std::mem::take(&mut self.buf);
                    self.answer(&rest, out);
                }
                return;
            }
            // A seeded-active text opener the model emitted anyway: consume it
            // rather than emit it as reasoning. Only the very head of
            // generation is eligible, so a `<think>` later in the region is
            // still ordinary reasoning text.
            if self.seeded_open_pending
                && let Some(o) = open
            {
                if self.buf.starts_with(o) {
                    self.buf.drain(..o.len());
                    self.seeded_open_pending = false;
                    continue;
                }
                if common_prefix_len(&self.buf, o) == self.buf.len() {
                    // Still could be the opener once more text arrives, and
                    // nothing before it is safe to emit.
                    return;
                }
                self.seeded_open_pending = false;
            }
            if !self.started && !self.in_reasoning {
                if let Some(o) = open
                    && let Some(pos) = self.buf.find(o)
                {
                    let buf = std::mem::take(&mut self.buf);
                    self.route_text(&buf[..pos], out);
                    self.buf = buf;
                    self.buf.drain(..pos + o.len());
                    self.ensure_started(out);
                    continue;
                }
                let hold = max_partial_suffix(&self.buf, &texts.before_open);
                let emit_to = self.buf.len() - hold;
                if emit_to > 0 {
                    let buf = std::mem::take(&mut self.buf);
                    self.route_text(&buf[..emit_to], out);
                    self.buf = buf;
                    self.buf.drain(..emit_to);
                }
                return;
            }
            let close_pos = close.and_then(|c| self.buf.find(c).map(|p| (p, c.len())));
            let exit_pos = texts
                .exits
                .iter()
                .filter_map(|m| self.buf.find(m.as_str()).map(|p| (p, m.len())))
                .min_by_key(|(p, _)| *p);
            let next = match (close_pos, exit_pos) {
                (Some((cp, cl)), Some((jp, _))) if cp <= jp => Some((cp, cl, true)),
                (Some(_), Some((jp, jl))) => Some((jp, jl, false)),
                (Some((cp, cl)), None) => Some((cp, cl, true)),
                (None, Some((jp, jl))) => Some((jp, jl, false)),
                (None, None) => None,
            };
            if let Some((pos, marker_len, is_close)) = next {
                let buf = std::mem::take(&mut self.buf);
                self.emit_reasoning(&buf[..pos], out);
                self.buf = buf;
                self.end_reasoning(is_close, out);
                if is_close {
                    self.buf.drain(..pos + marker_len);
                    self.close_suffix_pending = !self.reasoning.close_suffix.is_empty();
                } else {
                    self.buf.drain(..pos);
                }
                continue;
            }
            let hold = max_partial_suffix(&self.buf, &texts.in_region);
            let emit_to = self.buf.len() - hold;
            if emit_to > 0 {
                let buf = std::mem::take(&mut self.buf);
                self.emit_reasoning(&buf[..emit_to], out);
                self.buf = buf;
                self.buf.drain(..emit_to);
            }
            return;
        }
    }
}

impl StreamingParser for ReasoningGate {
    fn push(&mut self, piece: &Piece) -> Vec<Event> {
        let mut out = Vec::new();
        // Enter on the FIRST piece, so leading reasoning routes to
        // reasoning_content rather than content (see `starts_in_reasoning`).
        // Delivery-agnostic: a prefilled opener is never re-emitted by the
        // model whether it is an id or decoded text, so a text-delivered
        // model needs this exactly as much as an id-delivered one. Text
        // delivery's own marker scan below cannot substitute for it — it only
        // starts on actually *seeing* the open marker's text, which a
        // prefilled-into-the-prompt opener never produces. But seeding must
        // not make a *generated* text opener unstrippable either, so a
        // text-delivered seed still offers the first text one chance to be
        // that opener (`seeded_open_pending`).
        if self.starts_in_reasoning && !self.started {
            self.seeded_open_pending = self.reasoning.open.token_id().is_none();
            self.ensure_started(&mut out);
        }
        match piece {
            Piece::Special { id } => {
                if let Some(ns) = self.literals.namespace(*id) {
                    let spelled = Piece::Text {
                        text: ns.to_string(),
                    };
                    out.extend(self.push(&spelled));
                    return out;
                }
                self.release_close_suffix(&mut out);
                if self.drops_stray_close_id(*id) {
                    self.turn_started = true;
                    return out;
                }
                self.settle_stray_close(&mut out);
                if self.schema_answer_committed {
                    // The schema's answer committed, so a marker id inside it
                    // is the text it spells, data the answer carries, not a
                    // boundary of the reasoning channel.
                    if let Some(text) = self.literals.spelling(*id) {
                        out.extend(self.inner.push(&Piece::Text {
                            text: text.to_string(),
                        }));
                    }
                    return out;
                }
                // Id-delivered reasoning open/close is re-entrant.
                // A special open id cannot appear as content, so a later one
                // reopens the channel. A non-special one can: after the
                // channel closed it is the text it spells, and only a
                // first-in-turn opener opens the channel.
                let reopenable = matches!(self.reasoning.open, Marker::Id { special: true, .. });
                if self.reasoning.open.matches_id(*id)
                    && (self.in_reasoning || (self.may_open && (reopenable || !self.turn_started)))
                {
                    self.release_lead(&mut out);
                    self.open_reasoning_channel(&mut out);
                    self.turn_started = true;
                    return out;
                }
                if self.reasoning.close.matches_id(*id) {
                    if self.in_reasoning {
                        self.release_lead(&mut out);
                        self.close_reasoning_channel(true, &mut out);
                        self.turn_started = true;
                        return out;
                    }
                    // The stray close an unthinking turn leads with closes
                    // the block its template history taught; one written
                    // later is the answer's text, which `inner` re-spells.
                    if !self.turn_started {
                        self.turn_started = true;
                        return out;
                    }
                }
                self.turn_started = true;
                // Only a structural marker leaves the channel; a separator or a
                // string delimiter is interior to a call body.
                //
                // An id-delivered channel is re-entrant: a later open id reopens
                // it, so a structural token only closes it. A text-delivered one
                // has no way back in — its marker scan is single-shot — so the
                // same token ends it for the turn, and the holdback it was
                // withholding is reasoning content, not the call body that
                // follows.
                // A held envelope lead followed by the opening it leads is the
                // call's, not the reasoning's. A section marker without one is
                // text the reasoning quotes: no section starts there.
                let led = self.in_reasoning
                    && self
                        .exit_lead
                        .as_ref()
                        .is_some_and(|(lead, opening)| opening == id && self.buf == *lead);
                let unled = self.in_reasoning && !led && self.led_ids.contains(id);
                if self.exit_ids.contains(id) && !unled {
                    if led {
                        self.buf.clear();
                    }
                    // The holdback was withheld as a possible marker prefix, and a
                    // structural marker settles that it was not one. Route it by
                    // the state it belongs to before the marker reaches `inner`,
                    // or it lands inside the call body it precedes.
                    if !self.buf.is_empty() {
                        let held = std::mem::take(&mut self.buf);
                        self.route_text(&held, &mut out);
                    }
                    if self.in_reasoning {
                        if self.reasoning.open.token_id().is_some() {
                            self.close_reasoning_channel(false, &mut out);
                        } else {
                            self.end_reasoning(false, &mut out);
                        }
                    }
                    if led && let Some((lead, _)) = &self.exit_lead {
                        out.extend(self.inner.push(&Piece::Text { text: lead.clone() }));
                    }
                } else if self.in_reasoning && self.reasoning.open.token_id().is_some() {
                    // No role inside the channel: a non-special id is part of
                    // the reasoning's text, a special one is nothing.
                    if let Some(text) = self.literals.spelling(*id) {
                        let text = text.to_string();
                        self.reason(&text, &mut out);
                    }
                    return out;
                }
                // The inner walker drops ids, so a marker the state here
                // does not act on must reach it as the text it spells.
                // Only the channel's own pair is data when it does not
                // structure: a non-special close id a thinking turn re-uses
                // in its answer is that text, spelled as its document gives
                // it — never a host's substitute. Every other id stays as
                // it was, dropped by the walker as the structure it names.
                let piece = match self.literals.spelling(*id) {
                    Some(text)
                        if self.reasoning.open.matches_id(*id)
                            || self.reasoning.close.matches_id(*id) =>
                    {
                        Piece::Text {
                            text: text.to_string(),
                        }
                    }
                    _ => piece.clone(),
                };
                out.extend(self.inner.push(&piece));
            }
            Piece::Text { text } => {
                // Only an entirely id-delivered boundary set can bypass text
                // scanning. A token opener does not determine the delivery of
                // its close or of the call/turn exits.
                // Whitespace alone leaves a stray close after it droppable.
                if !text.trim().is_empty() {
                    self.turn_started = true;
                }
                if self.reasoning.open.token_id().is_some()
                    && self.reasoning.close.token_id().is_some()
                    && self.texts.exits.is_empty()
                {
                    if self.in_reasoning {
                        self.reason(text, &mut out);
                        return out;
                    }
                    self.note_schema_answer(text);
                    // Outside the reasoning span, forward to inner, through the
                    // stray close rule while it watches.
                    self.answer(text, &mut out);
                    return out;
                }
                self.buf.push_str(text);
                self.drain_text_buffer(&mut out);
            }
        }
        out
    }

    fn finish(mut self: Box<Self>) -> Vec<Event> {
        let mut out = Vec::new();
        // A stream that ended holding nothing but a partial seeded opener
        // (`<thi`) emitted a truncated marker, not reasoning text.
        if self.seeded_open_pending
            && !self.ended
            && let Some(o) = &self.texts.open
            && !self.buf.is_empty()
            && common_prefix_len(&self.buf, o) == self.buf.len()
        {
            self.buf.clear();
        }
        if !self.buf.is_empty() {
            let rest = std::mem::take(&mut self.buf);
            self.route_text(&rest, &mut out);
        }
        // After the buffer, which can add to the block it closes. A stream that
        // ends mid-thought still owes the client a ReasoningEnd.
        self.close_reasoning_channel(false, &mut out);
        self.settle_stray_close(&mut out);
        out.extend(self.inner.finish());
        out
    }
}

#[cfg(test)]
mod tests {
    use formatspec_wire::TokenId;

    use super::*;
    use crate::{
        ParserSeed, ReasoningMode,
        events::testing::run,
        parser_for,
        testing::{synthetic_reasoning_spec, synthetic_spec},
    };

    fn special(id: u32) -> Piece {
        Piece::Special { id: TokenId(id) }
    }

    fn text(s: &str) -> Piece {
        Piece::Text {
            text: s.to_string(),
        }
    }

    fn drive(spec: &FormatSpec, initial: InitialReasoningState, pieces: &[Piece]) -> Vec<Event> {
        let seed = ParserSeed::without_value_plans(ReasoningMode::On, initial, true);
        run(
            parser_for(spec, &seed).expect("an id-span spec builds a parser"),
            pieces,
        )
    }

    #[test]
    fn off_still_closes_an_already_open_region() {
        let seed = ParserSeed::without_value_plans(
            ReasoningMode::Off,
            InitialReasoningState::Active,
            false,
        );
        let ev = run(
            parser_for(&synthetic_spec(), &seed).expect("off+active still builds a gate"),
            &[text("private</think>\n\nanswer<think>more")],
        );
        assert_eq!(reasoning_text(&ev), "private");
        assert_eq!(content_text(&ev), "\n\nanswer<think>more");
    }

    fn reasoning_text(ev: &[Event]) -> String {
        ev.iter()
            .filter_map(|e| match e {
                Event::ReasoningDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    fn names(ev: &[Event]) -> Vec<&str> {
        ev.iter()
            .filter_map(|e| match e {
                Event::ToolCallName { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect()
    }

    fn content_text(ev: &[Event]) -> String {
        ev.iter()
            .filter_map(|e| match e {
                Event::ContentDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    /// On `synthetic_reasoning_spec`: reasoning 200/201, call 100/101, string
    /// delimiter 52.
    #[test]
    fn only_a_structural_marker_ends_reasoning() {
        let ev = drive(
            &synthetic_reasoning_spec(),
            InitialReasoningState::Active,
            &[
                text("say "),
                special(52), // Interior to a call body: reasoning runs on.
                text("hi"),
                special(100), // A call open: the model left the channel.
                text("call:f{}"),
                special(101),
            ],
        );
        assert_eq!(reasoning_text(&ev), "say hi");
        assert_eq!(content_text(&ev), "");
        assert!(
            ev.iter()
                .any(|e| matches!(e, Event::ToolCallName { name, .. } if name == "f")),
            "the call after the reasoning block still parses: {ev:?}"
        );
    }

    /// A text-delivered channel interrupted by an id-delivered call marker. The
    /// holdback is reasoning; the call body must reach the inner parser.
    #[test]
    fn an_id_call_marker_ends_a_text_delivered_channel() {
        let ev = drive(
            &synthetic_spec(),
            InitialReasoningState::Inactive,
            &[
                text("<think>a thought</thi"), // Trailing partial close: held back.
                special(100),
                text("functions.f:0"),
                special(104),
                text("{}"),
                special(101),
            ],
        );
        assert_eq!(reasoning_text(&ev), "a thought</thi");
        assert!(
            ev.iter().any(|e| matches!(e, Event::ReasoningEnd)),
            "the call marker ends the channel: {ev:?}"
        );
        assert!(
            ev.iter()
                .any(|e| matches!(e, Event::ToolCallName { name, .. } if name == "f")),
            "the call body reaches the inner parser: {ev:?}"
        );
    }

    /// A holdback withheld before any span opened is content, not reasoning: it
    /// must reach the inner walker rather than open a channel or ride into the
    /// call name.
    #[test]
    fn a_holdback_before_the_span_opens_is_content() {
        let ev = drive(
            &synthetic_spec(),
            InitialReasoningState::Inactive,
            &[
                text("<thi"), // A partial `<think>`: withheld, not yet reasoning.
                special(100),
                text("functions.f:0"),
                special(104),
                text("{}"),
                special(101),
            ],
        );
        assert!(
            !ev.iter()
                .any(|e| matches!(e, Event::ReasoningStart | Event::ReasoningDelta { .. })),
            "no span opened, so nothing is reasoning: {ev:?}"
        );
        assert_eq!(
            names(&ev),
            ["f"],
            "the holdback must not ride into the call name: {ev:?}"
        );
        assert_eq!(content_text(&ev), "<thi");
    }

    /// A span already closed by its own id must not be closed again by the next
    /// structural marker.
    #[test]
    fn a_closed_id_span_is_not_ended_twice() {
        let ev = drive(
            &synthetic_reasoning_spec(),
            InitialReasoningState::Active,
            &[
                text("thinking"),
                special(201), // The channel's own close.
                special(100), // A call open: the span is already closed.
                text("call:f{}"),
                special(101),
            ],
        );
        assert_eq!(
            ev.iter()
                .filter(|e| matches!(e, Event::ReasoningEnd))
                .count(),
            1,
            "exactly one ReasoningEnd: {ev:?}"
        );
        assert_eq!(names(&ev), ["f"]);
    }

    #[test]
    fn a_truncated_reasoning_block_closes_at_finish() {
        for ev in [
            drive(
                &synthetic_reasoning_spec(),
                InitialReasoningState::Active,
                &[text("half a thought")],
            ),
            // The same contract on the text-delivered path.
            drive(
                &synthetic_spec(),
                InitialReasoningState::Inactive,
                &[text("<think>"), text("half a thought")],
            ),
        ] {
            assert_eq!(reasoning_text(&ev), "half a thought");
            assert!(
                ev.iter().any(|e| matches!(e, Event::ReasoningEnd)),
                "a stream that ends mid-thought must still close the block: {ev:?}"
            );
        }
    }

    fn qwen_spec() -> FormatSpec {
        crate::spec_from_json(crate::specs::QWEN3_5).expect("the shipped Qwen 3.5 spec is valid")
    }

    fn synthetic_spec_with_close_suffix() -> FormatSpec {
        let document = crate::testing::synthetic_spec_json().replace(
            r#""close": {"text": "</think>"},"#,
            r#""close": {"text": "</think>"}, "close_suffix": "\n\n","#,
        );
        crate::spec_from_json(&document).expect("adding a close_suffix keeps the spec valid")
    }

    const CALL: &str = "<tool_call>\n<function=f>\n</function>\n</tool_call>";

    #[test]
    fn the_close_suffix_is_consumed_however_it_arrives() {
        for pieces in [
            vec![text(&format!("thinking</think>\n\n{CALL}"))],
            vec![text("thinking</think>"), text("\n\n"), text(CALL)],
            vec![text("thinking</think>"), text("\n"), text("\n"), text(CALL)],
        ] {
            let ev = drive(&qwen_spec(), InitialReasoningState::Active, &pieces);
            assert_eq!(reasoning_text(&ev), "thinking", "{pieces:?}");
            assert_eq!(content_text(&ev), "", "{pieces:?}");
            assert_eq!(names(&ev), ["f"], "{pieces:?}");
        }
    }

    #[test]
    fn a_close_suffix_that_never_completes_is_given_back_whole() {
        for (pieces, content) in [
            (vec![text("thinking</think>"), text("\nX more")], "\nX more"),
            (
                vec![text("thinking</think>"), text("\n"), text("X more")],
                "\nX more",
            ),
            (vec![text("thinking</think>"), text("\n")], "\n"),
            (vec![text("thinking</think>")], ""),
        ] {
            let ev = drive(&qwen_spec(), InitialReasoningState::Active, &pieces);
            assert_eq!(reasoning_text(&ev), "thinking", "{pieces:?}");
            assert_eq!(content_text(&ev), content, "{pieces:?}");
        }
    }

    #[test]
    fn only_one_close_suffix_is_consumed() {
        let ev = drive(
            &qwen_spec(),
            InitialReasoningState::Active,
            &[text("thinking</think>\n\n\n\nreal text")],
        );
        assert_eq!(reasoning_text(&ev), "thinking");
        assert_eq!(content_text(&ev), "\n\nreal text");
    }

    #[test]
    fn an_empty_close_suffix_consumes_nothing() {
        let ev = drive(
            &synthetic_spec(),
            InitialReasoningState::Inactive,
            &[text("<think>thinking</think>\n\nreal text")],
        );
        assert_eq!(reasoning_text(&ev), "thinking");
        assert_eq!(content_text(&ev), "\n\nreal text");
    }

    #[test]
    fn a_marker_id_gives_back_a_withheld_close_suffix() {
        let ev = drive(
            &synthetic_spec_with_close_suffix(),
            InitialReasoningState::Inactive,
            &[
                text("<think>thinking</think>"),
                text("\n"),
                special(100),
                text("functions.f:0"),
                special(104),
                text("{}"),
                special(101),
            ],
        );
        assert_eq!(reasoning_text(&ev), "thinking");
        assert_eq!(content_text(&ev), "\n");
        assert_eq!(names(&ev), ["f"]);
    }

    /// `s` as a blocking response feeds it, and as a stream that splits it at
    /// every character.
    fn whole_and_per_character(s: &str) -> [Vec<Piece>; 2] {
        [
            vec![text(s)],
            s.chars().map(|c| text(&c.to_string())).collect(),
        ]
    }

    fn gemma4() -> FormatSpec {
        crate::spec_from_json(crate::specs::GEMMA4).expect("the shipped Gemma 4 spec is valid")
    }

    const CHANNEL_OPEN: u32 = 100;
    const CHANNEL_CLOSE: u32 = 101;
    fn gemma4_call() -> [Piece; 3] {
        [special(48), text("call:f{}"), special(49)]
    }

    /// Gemma 4's template writes a past turn's reasoning as
    /// `<|channel>thought\n{reasoning}\n<channel|>`, so the newline before the
    /// close is its framing: left in `reasoning_content`, a replayed turn
    /// renders one newline longer than the model wrote it.
    #[test]
    fn gemma4_strips_the_newline_its_template_writes_before_the_close() {
        for (written, reasoning) in [
            ("R\n", "R"),
            ("R\n\n", "R\n"),
            ("one\ntwo\n", "one\ntwo"),
            ("\n", ""),
            ("日本\n", "日本"),
            ("R", "R"),
            ("one\ntwo", "one\ntwo"),
        ] {
            for body in whole_and_per_character(&format!("thought\n{written}")) {
                let pieces: Vec<Piece> = std::iter::once(special(CHANNEL_OPEN))
                    .chain(body)
                    .chain(std::iter::once(special(CHANNEL_CLOSE)))
                    .chain(gemma4_call())
                    .collect();
                let ev = drive(&gemma4(), InitialReasoningState::Inactive, &pieces);
                assert_eq!(reasoning_text(&ev), reasoning, "{pieces:?}");
                assert_eq!(content_text(&ev), "", "{pieces:?}");
                assert_eq!(names(&ev), ["f"], "{pieces:?}");
            }
        }
    }

    /// Only the close makes the newline framing.
    #[test]
    fn a_newline_the_close_does_not_follow_is_reasoning() {
        let opened = |rest: Vec<Piece>| {
            [special(CHANNEL_OPEN), text("thought\nR\n")]
                .into_iter()
                .chain(rest)
                .collect::<Vec<_>>()
        };
        for (pieces, reasoning) in [
            (opened(gemma4_call().to_vec()), "R\n"),
            (opened(Vec::new()), "R\n"),
            (
                opened(vec![text("more"), special(CHANNEL_CLOSE)]),
                "R\nmore",
            ),
            (
                opened(vec![
                    special(CHANNEL_OPEN),
                    text("thought\nS\n"),
                    special(CHANNEL_CLOSE),
                ]),
                "R\nS",
            ),
            (
                opened(vec![
                    special(CHANNEL_OPEN),
                    text("thou"),
                    special(CHANNEL_CLOSE),
                ]),
                "R\nthou",
            ),
        ] {
            let ev = drive(&gemma4(), InitialReasoningState::Inactive, &pieces);
            assert_eq!(reasoning_text(&ev), reasoning, "{pieces:?}");
        }
    }

    /// Each closed channel drops its own framing, so two in one turn join with
    /// nothing between. The template renders one channel per message, so such
    /// a turn does not replay as written either way.
    #[test]
    fn each_closed_channel_drops_its_own_framing() {
        let channel = |reasoning: &str| {
            [
                special(CHANNEL_OPEN),
                text(&format!("thought\n{reasoning}\n")),
                special(CHANNEL_CLOSE),
            ]
        };
        let pieces: Vec<Piece> = channel("R")
            .into_iter()
            .chain(channel("S"))
            .chain(gemma4_call())
            .collect();
        let ev = drive(&gemma4(), InitialReasoningState::Inactive, &pieces);
        assert_eq!(reasoning_text(&ev), "RS", "{pieces:?}");
    }

    /// Qwen's templates write `<think>\n{reasoning}\n</think>\n\n`, so the same
    /// newline is framing there, and a call that cuts the region short leaves
    /// it the model's.
    #[test]
    fn qwen_strips_the_newline_its_template_writes_before_the_close() {
        for (written, reasoning) in [
            (format!("R\n</think>\n\n{CALL}"), "R"),
            (format!("R\n{CALL}"), "R\n"),
        ] {
            for pieces in whole_and_per_character(&written) {
                let ev = drive(&qwen_spec(), InitialReasoningState::Active, &pieces);
                assert_eq!(reasoning_text(&ev), reasoning, "{pieces:?}");
                assert_eq!(content_text(&ev), "", "{pieces:?}");
                assert_eq!(names(&ev), ["f"], "{pieces:?}");
            }
        }
    }

    fn synthetic_spec_with_strips(prefix: &str, suffix: &str) -> FormatSpec {
        let [prefix, suffix] =
            [prefix, suffix].map(|s| serde_json::to_string(s).expect("a string serializes"));
        let document = crate::testing::synthetic_spec_json().replace(
            r#""close": {"text": "</think>"},"#,
            &format!(
                r#""close": {{"text": "</think>"}}, "strip_prefix": {prefix}, "strip_suffix": {suffix},"#
            ),
        );
        crate::spec_from_json(&document).expect("adding the strips keeps the spec valid")
    }

    fn synthetic_call() -> [Piece; 5] {
        [
            special(100),
            text("functions.f:0"),
            special(104),
            text("{}"),
            special(101),
        ]
    }

    #[test]
    fn a_text_close_strips_the_suffix_however_the_text_arrives() {
        for (written, reasoning) in [("R\n", "R"), ("R\n\n", "R\n"), ("one\ntwo", "one\ntwo")] {
            for body in whole_and_per_character(&format!("<think>{written}</think>after")) {
                let pieces: Vec<Piece> = body.into_iter().chain(synthetic_call()).collect();
                let ev = drive(
                    &synthetic_spec_with_strips("", "\n"),
                    InitialReasoningState::Inactive,
                    &pieces,
                );
                assert_eq!(reasoning_text(&ev), reasoning, "{pieces:?}");
                assert_eq!(content_text(&ev), "after", "{pieces:?}");
                assert_eq!(names(&ev), ["f"], "{pieces:?}");
            }
        }
    }

    #[test]
    fn a_text_channel_ended_without_its_close_keeps_the_suffix() {
        for pieces in [
            std::iter::once(text("<think>R\n"))
                .chain(synthetic_call())
                .collect(),
            vec![text("<think>R\n")],
        ] {
            let ev = drive(
                &synthetic_spec_with_strips("", "\n"),
                InitialReasoningState::Inactive,
                &pieces,
            );
            assert_eq!(reasoning_text(&ev), "R\n", "{pieces:?}");
        }
    }

    /// A tail that could still grow into a longer suffix is held, so the
    /// suffix is stripped however the stream splits it, and a part of it
    /// before the close is the model's.
    #[test]
    fn a_longer_suffix_is_held_until_the_region_ends() {
        let spec = synthetic_spec_with_strips("", "\n\n");
        for (written, then_call, reasoning) in [
            ("R\n\n</think>", true, "R"),
            ("R\n\n\n</think>", true, "R\n"),
            ("R\n</think>", true, "R\n"),
            ("R\n\n", true, "R\n\n"),
            ("R\n\n", false, "R\n\n"),
        ] {
            for body in whole_and_per_character(&format!("<think>{written}")) {
                let call = if then_call {
                    synthetic_call().to_vec()
                } else {
                    Vec::new()
                };
                let pieces: Vec<Piece> = body.into_iter().chain(call).collect();
                let ev = drive(&spec, InitialReasoningState::Inactive, &pieces);
                assert_eq!(reasoning_text(&ev), reasoning, "{pieces:?}");
            }
        }
    }

    /// A prefix the region never completed is the model's text, so the close
    /// strips the suffix from it as from any other text it follows.
    #[test]
    fn a_close_strips_the_suffix_after_an_unfinished_prefix() {
        let spec = synthetic_spec_with_strips("head\nmore", "\n");
        for (written, reasoning) in [
            ("head\n", "head"),
            ("head\nmore\n", ""),
            ("head\nmoreR\n", "R"),
        ] {
            for body in whole_and_per_character(&format!("<think>{written}</think>after")) {
                let pieces: Vec<Piece> = body.into_iter().chain(synthetic_call()).collect();
                let ev = drive(&spec, InitialReasoningState::Inactive, &pieces);
                assert_eq!(reasoning_text(&ev), reasoning, "{pieces:?}");
                assert_eq!(content_text(&ev), "after", "{pieces:?}");
            }
        }
    }
}
