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

//! The parse direction: one spec-driven streaming parser.
//!
//! [`parser_for`] assembles the stack a serving host runs: a [`ReasoningGate`]
//! (peeling the reasoning channel) wrapping one walker chosen by the spec's
//! [`Envelope`] topology — [`EnvelopeWalker`] for id-span (Gemma 4's shape),
//! [`TextEnvelopeWalker`] for a text-incremental `FunctionTag` call (Qwen
//! 3.5's shape), [`JsonObjectWalker`] for a text-incremental JSON object call
//! (Qwen3-VL's shape), [`SectionWalker`] for a section batch (MiniMax-M3's
//! shape). A text-incremental model whose call is `BareThenSep`, and a text
//! walker whose shape sets `section` or `drop_markers` (neither is walked
//! yet), are rejected with [`ParserSupportError::UnsupportedTopology`] rather
//! than half-walked.

mod attr_walker;
mod calls;
mod channel_walker;
mod envelope_walker;
mod harmony_walker;
mod reasoning_gate;
#[cfg(test)]
mod replayed_calls_tests;
mod section_stream;
mod section_walker;
mod text_walker;

use std::collections::BTreeSet;

use attr_walker::AttrWalker;
use calls::{Literals, ReplayRule};
use channel_walker::ChannelWalker;
use envelope_walker::EnvelopeWalker;
use formatspec_wire::TokenId;
use harmony_walker::HarmonyWalker;
use reasoning_gate::ReasoningGate;
use section_walker::SectionWalker;
use text_walker::{JsonObjectWalker, TextEnvelopeWalker};

use crate::{
    envelope::{Envelope, TextCall},
    events::{Event, Piece, StreamingParser},
    plan::ParserSeed,
    reasoning::ReasoningMode,
    spec::{ArgumentSyntax, FormatSpec},
};

/// The parser for a request that reads no calls: every piece is content, a
/// marker id as its literal spelling.
struct ContentParser {
    literals: Literals,
}

impl StreamingParser for ContentParser {
    fn push(&mut self, piece: &Piece) -> Vec<Event> {
        let text = match piece {
            Piece::Text { text } => text.as_str(),
            Piece::Special { id } => self.literals.spelling(*id).unwrap_or_default(),
        };
        if text.is_empty() {
            return Vec::new();
        }
        vec![Event::ContentDelta {
            text: text.to_string(),
        }]
    }

    fn finish(self: Box<Self>) -> Vec<Event> {
        Vec::new()
    }
}

/// A model whose tool-call topology, or argument syntax within one, the parser
/// does not walk yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ParserSupportError {
    /// The id-span, section-batch and the `FunctionTag` and `JsonObject`
    /// text-incremental topologies are walked today; the `BareThenSep`
    /// text-incremental call is not yet supported.
    #[error("the model's tool-call topology is not yet supported by the parser")]
    UnsupportedTopology,
    /// The topology's argument syntax has no decoder yet: id-span decodes
    /// `json`, `key_value` and `glm_xml`; `FunctionTag` decodes
    /// `parameter_tags`.
    #[error("the model's argument syntax {0:?} is not yet supported by the parser")]
    UnsupportedArgumentSyntax(ArgumentSyntax),
}

/// Build the streaming parser for a validated spec, seeded by the resolved
/// [`ParserSeed`]: `ReasoningGate` composed with the topology's walker for a
/// reasoning model, the bare walker otherwise.
///
/// # Errors
///
/// Returns [`ParserSupportError::UnsupportedTopology`] for a text-incremental
/// call other than `FunctionTag` or `JsonObject`, for a text walker whose shape
/// sets `section` or `drop_markers`, and
/// [`ParserSupportError::UnsupportedArgumentSyntax`] for an id-span model whose
/// argument syntax is not `json`, `key_value` or `glm_xml`, or a `FunctionTag`
/// model whose argument syntax is not `parameter_tags`. All are deferred.
pub fn parser_for(
    spec: &FormatSpec,
    seed: &ParserSeed,
) -> Result<Box<dyn StreamingParser>, ParserSupportError> {
    build(spec, seed, None, ReplayRule::of(spec))
}

/// [`parser_for`], for an output that continues a prompt of `prompt_len`
/// tokens, where `decode_tail(n)` decodes the prompt's last `n`. On a spec
/// whose turn only text delimits (Harmony's), the parser starts where the
/// prompt left the turn, decoding back to the turn's last message start, as
/// little as the prompt allows; any other spec reads the seed alone and
/// decodes nothing.
///
/// # Errors
///
/// As [`parser_for`].
pub fn parser_after(
    spec: &FormatSpec,
    seed: &ParserSeed,
    prompt_len: usize,
    decode_tail: impl FnMut(usize) -> String,
) -> Result<Box<dyn StreamingParser>, ParserSupportError> {
    let prompt_tail = match spec.envelope() {
        Envelope::Harmony(e) => Some(harmony_walker::prompt_turn(
            &e.message_start,
            prompt_len,
            decode_tail,
        )),
        _ => None,
    };
    build(spec, seed, prompt_tail.as_deref(), ReplayRule::of(spec))
}

/// Whether `spec`'s parser sends a call's arguments in several deltas as its
/// body arrives, rather than in one at its close. A host that reports calls
/// only on close loses nothing either way; one that streams calls can forward
/// these deltas as they come.
#[must_use]
pub fn streams_tool_arguments(spec: &FormatSpec) -> bool {
    matches!(spec.envelope(), Envelope::SectionBatch(_))
}

fn build(
    spec: &FormatSpec,
    seed: &ParserSeed,
    prompt_tail: Option<&str>,
    // The calls a model replays after a second reasoning close (AGENT-923),
    // dropped where the spec's surface lets a second close reach the answer.
    replay: Option<ReplayRule>,
) -> Result<Box<dyn StreamingParser>, ParserSupportError> {
    let literals = Literals::new(spec, seed.parses_tool_calls());
    // The stray close goes with the replay rule: both read a reasoning close
    // the model writes again (AGENT-923).
    let drops_stray_close = replay.is_some();
    // A channelled turn is channelled with or without tools: its reasoning
    // and answer split on the recipient headers alone, so the walker runs for
    // a request that parses no calls too (the reference runtime runs its
    // reasoning parser unconditionally on this surface). A Harmony turn's
    // messages split the same way.
    let walks_messages_without_tools =
        matches!(spec.envelope(), Envelope::Channel(_) | Envelope::Harmony(_));
    let inner: Box<dyn StreamingParser> =
        if !seed.parses_tool_calls() && !walks_messages_without_tools {
            Box::new(ContentParser {
                literals: literals.clone(),
            })
        } else {
            let call_parser: Box<dyn StreamingParser> = match spec.envelope() {
                Envelope::IdSpan(e) => {
                    let syntax = spec.argument_syntax();
                    if !matches!(
                        syntax,
                        ArgumentSyntax::Json | ArgumentSyntax::KeyValue | ArgumentSyntax::GlmXml
                    ) {
                        return Err(ParserSupportError::UnsupportedArgumentSyntax(syntax));
                    }
                    Box::new(EnvelopeWalker::new(
                        e.clone(),
                        syntax,
                        spec.glm_xml_dialect(),
                        literals.clone(),
                        seed,
                        replay,
                    ))
                }
                Envelope::TextIncremental(e) => match &e.call {
                    TextCall::FunctionTag { .. } => {
                        // No walker for `section` or `drop_markers` yet.
                        if e.section.is_some() || !e.drop_markers.is_empty() {
                            return Err(ParserSupportError::UnsupportedTopology);
                        }
                        let syntax = spec.argument_syntax();
                        if !matches!(syntax, ArgumentSyntax::ParameterTags) {
                            return Err(ParserSupportError::UnsupportedArgumentSyntax(syntax));
                        }
                        Box::new(TextEnvelopeWalker::new(
                            e.clone(),
                            syntax,
                            spec.value_seam(),
                            seed.clone(),
                            replay,
                        ))
                    }
                    TextCall::AttrInvoke {
                        invoke_prefix,
                        invoke_suffix,
                        invoke_close,
                        param_prefix,
                        param_type,
                        param_suffix,
                        param_close,
                        ws,
                        ..
                    } => {
                        // The calls block is the only wrapper this shape has,
                        // so an explicit `section` would double-frame it.
                        if e.section.is_some() || !e.drop_markers.is_empty() {
                            return Err(ParserSupportError::UnsupportedTopology);
                        }
                        let syntax = spec.argument_syntax();
                        if !matches!(syntax, ArgumentSyntax::AttrParameters) {
                            return Err(ParserSupportError::UnsupportedArgumentSyntax(syntax));
                        }
                        let literals = crate::value::AttrLiterals {
                            invoke_prefix: invoke_prefix.clone(),
                            invoke_suffix: invoke_suffix.clone(),
                            invoke_close: invoke_close.clone(),
                            param_prefix: param_prefix.clone(),
                            param_type: param_type.clone(),
                            param_suffix: param_suffix.clone(),
                            param_close: param_close.clone(),
                            seam_ws: *ws,
                        };
                        Box::new(AttrWalker::new(e.clone(), literals, seed.clone(), replay))
                    }

                    TextCall::JsonObject { .. } => {
                        // No walker for `section` or `drop_markers` yet.
                        if e.section.is_some() || !e.drop_markers.is_empty() {
                            return Err(ParserSupportError::UnsupportedTopology);
                        }
                        let syntax = spec.argument_syntax();
                        if !matches!(syntax, ArgumentSyntax::Json) {
                            return Err(ParserSupportError::UnsupportedArgumentSyntax(syntax));
                        }
                        Box::new(JsonObjectWalker::new(e.clone(), seed.clone(), replay))
                    }
                    TextCall::BareThenSep { .. } => {
                        return Err(ParserSupportError::UnsupportedTopology);
                    }
                },
                // The builder pairs this topology with `namespace_xml` only.
                Envelope::SectionBatch(e) => Box::new(SectionWalker::new(
                    e.clone(),
                    seed.clone(),
                    literals.clone(),
                    replay,
                    spec.parses_section_opener_without_namespace(),
                )),
                // The builder pairs this topology with `namespace_xml` and id
                // frame markers only. The walker resolves the reasoning channel
                // itself, so it seeds from the resolved initial state instead of
                // sitting under the gate: an open `to=self` channel inside a
                // turn is this walker's state to carry, and the gate's text scan
                // could never see the `<|message|>` id that closes a header.
                Envelope::Channel(e) => Box::new(ChannelWalker::seeded(
                    e.clone(),
                    seed.initial_state,
                    seed.parses_tool_calls(),
                    seed.argument_schemas().clone(),
                )),
                Envelope::Harmony(e) => Box::new(HarmonyWalker::new(
                    e.clone(),
                    seed.initial_state,
                    seed.parses_tool_calls(),
                    seed.argument_schemas().clone(),
                    seed.argument_schemas()
                        .keys()
                        .filter(|name| !seed.is_lenient(name))
                        .cloned()
                        .collect(),
                    prompt_tail,
                )),
            };
            call_parser
        };
    let reasoning_mode = seed.reasoning_mode();
    // An id-delivered open cannot be literal content, so a channel the model
    // opens with one is reasoning even when the request turned reasoning off.
    // A text opener under off stays content.
    let may_open = !matches!(reasoning_mode, ReasoningMode::Off)
        || spec
            .reasoning()
            .is_some_and(|r| r.open.token_id().is_some());
    // The schema-answer lock is a `glm_xml` rule: its markers are plain
    // tokens, so a `response_format` answer can spell one inside a JSON
    // string, and the walker and this gate must both read such an id as data.
    let schema_answer =
        seed.schema_alternative() && matches!(spec.argument_syntax(), ArgumentSyntax::GlmXml);
    // A channel walker resolves the reasoning channel itself (its headers
    // name it), so wrapping it in the gate would double-route every
    // `to=self` body: the gate would peel one channel and the walker another.
    if walks_messages_without_tools {
        return Ok(inner);
    }
    match spec.reasoning() {
        Some(reasoning)
            if may_open || matches!(seed.initial_state, crate::InitialReasoningState::Active) =>
        {
            Ok(Box::new(ReasoningGate::new(
                spec,
                reasoning.clone(),
                inner,
                seed.initial_state,
                seed.parses_tool_calls(),
                may_open,
                schema_answer,
                literals,
                drops_stray_close,
            )))
        }
        _ => Ok(inner),
    }
}

/// [`parser_for`] without the replay rule, so a test can tell what the rule
/// changes from what the walker does anyway.
#[cfg(test)]
fn parser_without_replay(
    spec: &FormatSpec,
    seed: &ParserSeed,
) -> Result<Box<dyn StreamingParser>, ParserSupportError> {
    build(spec, seed, None, None)
}

/// The structural marker token ids of a spec. A committed token whose id is in
/// this set classifies as [`Piece::Special`]; everything else is
/// [`Piece::Text`]. Built once per parser and reused across pieces.
#[must_use]
pub fn marker_ids(spec: &FormatSpec) -> BTreeSet<u32> {
    spec.markers()
        .filter_map(|m| m.token_id().map(TokenId::get))
        .collect()
}

/// Classify a committed `(token_id, text)` into a [`Piece`] against a spec's
/// [`marker_ids`] set: a marker id is [`Piece::Special`] (its decoded text is
/// empty and ignored), everything else is [`Piece::Text`]. `token_id` is the
/// raw vocabulary id the host commits.
#[must_use]
pub fn classify(markers: &BTreeSet<u32>, token_id: u32, text: String) -> Piece {
    if markers.contains(&token_id) {
        Piece::Special {
            id: TokenId(token_id),
        }
    } else {
        Piece::Text { text }
    }
}

#[cfg(test)]
mod tests {
    use formatspec_wire::TokenId;

    use super::*;
    use crate::{
        events::{Event, Piece, testing::run},
        reasoning::InitialReasoningState,
        spec::{ArgumentSyntax, CallShape, Delivery, FormatSpec, Marker, NameLayout, Section},
        testing::{synthetic_reasoning_spec, synthetic_spec},
    };

    /// A `FunctionTag` call shape identical to Qwen 3.5's, for tests that vary
    /// one field (`section`, `drop_markers`) the shipped document doesn't set.
    fn function_tag_call(section: Option<Section>) -> CallShape {
        CallShape {
            begin: Marker::text("<tool_call>"),
            end: Marker::text("</tool_call>"),
            section,
            sep: None,
            name_layout: NameLayout::FunctionTag {
                open_prefix: "<function=".to_string(),
                open_suffix: ">".to_string(),
                close: "</function>".to_string(),
            },
        }
    }

    fn seed(state: InitialReasoningState) -> ParserSeed {
        ParserSeed::without_value_plans(ReasoningMode::On, state, true)
    }

    fn special(id: u32) -> Piece {
        Piece::Special { id: TokenId(id) }
    }

    fn text(s: &str) -> Piece {
        Piece::Text {
            text: s.to_string(),
        }
    }

    fn drive(spec: &FormatSpec, state: InitialReasoningState, pieces: &[Piece]) -> Vec<Event> {
        let parser = parser_for(spec, &seed(state)).expect("id-span spec builds a parser");
        run(parser, pieces)
    }

    /// Collect the args-delta text for a call index.
    fn args_of(events: &[Event], index: u32) -> String {
        events
            .iter()
            .filter_map(|e| match e {
                Event::ToolCallArgsDelta { index: i, text } if i.0 == index => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    /// Collect every content delta as one string.
    fn content_of(events: &[Event]) -> String {
        events
            .iter()
            .filter_map(|e| match e {
                Event::ContentDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    fn name_of(events: &[Event], index: u32) -> Option<String> {
        events.iter().find_map(|e| match e {
            Event::ToolCallName { index: i, name } if i.0 == index => Some(name.clone()),
            _ => None,
        })
    }

    // synthetic_spec: id-then-sep (kimi-like), json args, id call markers
    // 100/101, section 102/103, separator 104, text-delivered reasoning.
    #[test]
    fn idspan_two_calls_recover_name_and_args() {
        let spec = synthetic_spec();
        let ev = drive(
            &spec,
            InitialReasoningState::Inactive,
            &[
                special(100),
                text("functions.get_weather:0"),
                special(104),
                text(r#"{"city":"SF"}"#),
                special(101),
                special(100),
                text("functions.lookup:1"),
                special(104),
                text(r#"{"id":7}"#),
                special(101),
            ],
        );
        assert_eq!(name_of(&ev, 0).as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&args_of(&ev, 0)).unwrap(),
            serde_json::json!({"city": "SF"})
        );
        assert_eq!(name_of(&ev, 1).as_deref(), Some("lookup"));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&args_of(&ev, 1)).unwrap(),
            serde_json::json!({"id": 7})
        );
        // Both calls closed, neither partial.
        let ends: Vec<bool> = ev
            .iter()
            .filter_map(|e| match e {
                Event::ToolCallEnd { partial, .. } => Some(*partial),
                _ => None,
            })
            .collect();
        assert_eq!(ends, vec![false, false]);
    }

    #[test]
    fn terminator_free_text_between_calls_is_content() {
        let spec = synthetic_spec();
        let ev = drive(
            &spec,
            InitialReasoningState::Inactive,
            &[
                text("hello "),
                special(100),
                text("functions.f:0"),
                special(104),
                text("{}"),
                special(101),
            ],
        );
        let content: String = ev
            .iter()
            .filter_map(|e| match e {
                Event::ContentDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content, "hello ");
    }

    fn gemma4() -> FormatSpec {
        crate::spec_from_json(crate::specs::GEMMA4).expect("the shipped Gemma 4 spec is valid")
    }

    /// Gemma 4 commits as the host classifies them: a special decodes to nothing.
    fn gemma4_pieces(tokens: &[(u32, &str)]) -> Vec<Piece> {
        let markers = marker_ids(&gemma4());
        tokens
            .iter()
            .map(|&(id, s)| classify(&markers, id, s.to_string()))
            .collect()
    }

    const CHANNEL_OPEN: u32 = 100;
    const CHANNEL_CLOSE: u32 = 101;
    const WORD: u32 = 1000;

    /// The empty thought Gemma 4 emits with thinking off, `thought\n` as its
    /// own tokens or split across commits.
    fn empty_thoughts() -> Vec<Vec<(u32, &'static str)>> {
        vec![
            vec![
                (CHANNEL_OPEN, ""),
                (45518, "thought"),
                (107, "\n"),
                (CHANNEL_CLOSE, ""),
            ],
            vec![(CHANNEL_OPEN, ""), (WORD, "thought\n"), (CHANNEL_CLOSE, "")],
            vec![
                (CHANNEL_OPEN, ""),
                (WORD, "thou"),
                (WORD, "ght"),
                (WORD, "\n"),
                (CHANNEL_CLOSE, ""),
            ],
        ]
    }

    fn reasoning_off(parse_tool_calls: bool) -> ParserSeed {
        ParserSeed::without_value_plans(
            ReasoningMode::Off,
            InitialReasoningState::Inactive,
            parse_tool_calls,
        )
    }

    /// With reasoning off a model can still open the channel itself. Its body
    /// is reasoning, not content: a client echoes content back as the
    /// assistant turn, so a leaked `thought\n` reshapes its next prompt.
    #[test]
    fn gemma4_empty_thought_with_reasoning_off_is_not_content_before_a_call() {
        let call = [
            (48, ""),
            (WORD, "call:read{path:"),
            (52, ""),
            (WORD, "/x"),
            (52, ""),
            (WORD, "}"),
            (49, ""),
        ];
        for thought in empty_thoughts() {
            let tokens: Vec<_> = thought.iter().chain(&call).copied().collect();
            let parser = parser_for(&gemma4(), &reasoning_off(true)).expect("builds");
            let ev = run(parser, &gemma4_pieces(&tokens));
            assert_eq!(content_of(&ev), "", "{tokens:?}: {ev:?}");
            assert_eq!(reasoning_text(&ev), "", "{tokens:?}: {ev:?}");
            assert_eq!(name_of(&ev, 0).as_deref(), Some("read"), "{ev:?}");
            assert_eq!(args_of(&ev, 0), r#"{"path":"/x"}"#);
        }
    }

    #[test]
    fn gemma4_thought_with_reasoning_off_is_not_content_before_text() {
        for parse_tool_calls in [true, false] {
            for thought in empty_thoughts() {
                let tokens: Vec<_> = thought.iter().copied().chain([(WORD, "Hello")]).collect();
                let parser =
                    parser_for(&gemma4(), &reasoning_off(parse_tool_calls)).expect("builds");
                let ev = run(parser, &gemma4_pieces(&tokens));
                assert_eq!(content_of(&ev), "Hello", "{tokens:?}: {ev:?}");
                assert_eq!(reasoning_text(&ev), "", "{tokens:?}: {ev:?}");
            }
            let tokens = [
                (CHANNEL_OPEN, ""),
                (WORD, "thought\nlet me check"),
                (CHANNEL_CLOSE, ""),
                (WORD, "Hello"),
            ];
            let parser = parser_for(&gemma4(), &reasoning_off(parse_tool_calls)).expect("builds");
            let ev = run(parser, &gemma4_pieces(&tokens));
            assert_eq!(content_of(&ev), "Hello", "{ev:?}");
            assert_eq!(reasoning_text(&ev), "let me check", "{ev:?}");
        }
    }

    /// A text opener can be literal content, so reasoning off leaves it there.
    #[test]
    fn a_text_opener_with_reasoning_off_stays_content() {
        let spec = crate::spec_from_json(crate::specs::QWEN3_5).expect("valid");
        let parser = parser_for(&spec, &reasoning_off(true)).expect("builds");
        let ev = run(parser, &[text("<think>x</think>y")]);
        assert_eq!(content_of(&ev), "<think>x</think>y");
        assert_eq!(reasoning_text(&ev), "");
    }

    #[test]
    fn empty_call_closes_partial() {
        let spec = synthetic_spec();
        let ev = drive(
            &spec,
            InitialReasoningState::Inactive,
            &[special(100), special(101)],
        );
        assert!(matches!(ev.first(), Some(Event::ToolCallStart { .. })));
        assert!(matches!(
            ev.last(),
            Some(Event::ToolCallEnd { partial: true, .. })
        ));
        assert!(name_of(&ev, 0).is_none());
    }

    #[test]
    fn unknown_special_mid_call_is_ignored() {
        let spec = synthetic_spec();
        let ev = drive(
            &spec,
            InitialReasoningState::Inactive,
            &[
                special(100),
                text("functions.f:0"),
                special(999), // not a marker for this spec
                special(104),
                text("{}"),
                special(101),
            ],
        );
        assert_eq!(name_of(&ev, 0).as_deref(), Some("f"));
        assert!(matches!(
            ev.last(),
            Some(Event::ToolCallEnd { partial: false, .. })
        ));
    }

    // synthetic_reasoning_spec: prefixed (gemma-like) `call:NAME{BODY}`,
    // key_value args, string-delim id 52, id-delivered reasoning 200/201.
    #[test]
    fn malformed_prefixed_head_closes_partial() {
        let spec = synthetic_reasoning_spec();
        let ev = drive(
            &spec,
            InitialReasoningState::Inactive,
            &[special(100), text("not-a-prefixed-call"), special(101)],
        );
        assert!(matches!(ev.first(), Some(Event::ToolCallStart { .. })));
        assert!(
            ev.iter()
                .any(|e| matches!(e, Event::ToolCallEnd { partial: true, .. })),
            "a malformed head must close the started call as partial"
        );
    }

    #[test]
    fn key_value_body_decodes_with_sentinel_strings() {
        let spec = synthetic_reasoning_spec();
        // call:get{city:<delim>SF<delim>} where <delim> is the string-delim id 52.
        let ev = drive(
            &spec,
            InitialReasoningState::Inactive,
            &[
                special(100),
                text("call:get{city:"),
                special(52),
                text("SF"),
                special(52),
                text("}"),
                special(101),
            ],
        );
        assert_eq!(name_of(&ev, 0).as_deref(), Some("get"));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&args_of(&ev, 0)).unwrap(),
            serde_json::json!({"city": "SF"})
        );
    }

    #[test]
    fn truncation_at_every_boundary_never_panics_and_closes_open_calls() {
        let spec = synthetic_spec();
        let full = [
            special(100),
            text("functions.get_weather:0"),
            special(104),
            text(r#"{"city":"SF"}"#),
            special(101),
        ];
        // Every prefix of the stream must parse without panic; a prefix that
        // opened a call but did not close it ends with a partial ToolCallEnd.
        for k in 0..=full.len() {
            let ev = drive(&spec, InitialReasoningState::Inactive, &full[..k]);
            let opened = ev.iter().any(|e| matches!(e, Event::ToolCallStart { .. }));
            let closed_full = ev
                .iter()
                .any(|e| matches!(e, Event::ToolCallEnd { partial: false, .. }));
            let closed_partial = ev
                .iter()
                .any(|e| matches!(e, Event::ToolCallEnd { partial: true, .. }));
            if opened {
                assert!(
                    closed_full || closed_partial,
                    "prefix {k}: an opened call must be closed at finish"
                );
                // Only the full stream closes cleanly; every shorter prefix is
                // truncated.
                if k < full.len() {
                    assert!(closed_partial, "prefix {k}: truncated call must be partial");
                }
            }
        }
    }

    /// Gemma 4's shape: reasoning opens by id, yet the spec names a `strip_prefix`.
    const STRIP_PREFIX_REASONING: &str = r#"{
        "format": "formatspec.spec",
        "spec_version": 1,
        "call": {
            "begin": {"id": 100, "text": "<tool_call>"},
            "end": {"id": 101, "text": "</tool_call>"},
            "name_layout": {"kind": "prefixed", "prefix": "call:", "open": "{", "close": "}"}
        },
        "delivery": {"kind": "id", "string_delim": {"id": 52, "text": "\""}},
        "reasoning": {
            "open": {"id": 200, "text": "<think>"},
            "close": {"id": 201, "text": "</think>"},
            "strip_prefix": "thought\n",
            "default": "on",
            "prompt_start": "prefilled_when_on"
        },
        "argument_syntax": "key_value",
        "json_whitespace": "compact"
    }"#;

    fn strip_prefix_spec() -> FormatSpec {
        crate::spec_from_json(STRIP_PREFIX_REASONING).expect("a valid spec document")
    }

    #[test]
    fn an_unspent_strip_prefix_does_not_eat_a_later_chunk() {
        let ev = drive(
            &strip_prefix_spec(),
            InitialReasoningState::Active,
            &[text("$7 \\"), text("times"), text(" 13$")],
        );
        assert_eq!(reasoning_text(&ev), "$7 \\times 13$");
    }

    #[test]
    fn a_whole_strip_prefix_is_stripped() {
        let ev = drive(
            &strip_prefix_spec(),
            InitialReasoningState::Active,
            &[text("thought\nlet me think")],
        );
        assert_eq!(reasoning_text(&ev), "let me think");
    }

    #[test]
    fn a_strip_prefix_split_across_chunks_is_stripped() {
        let ev = drive(
            &strip_prefix_spec(),
            InitialReasoningState::Active,
            &[text("thou"), text("ght\n"), text("let me think")],
        );
        assert_eq!(reasoning_text(&ev), "let me think");
    }

    #[test]
    fn a_diverging_candidate_is_given_back_whole() {
        let ev = drive(
            &strip_prefix_spec(),
            InitialReasoningState::Active,
            &[text("thou"), text("ght about it")],
        );
        assert_eq!(reasoning_text(&ev), "thought about it");
    }

    #[test]
    fn a_candidate_outstanding_at_the_close_is_given_back() {
        let ev = drive(
            &strip_prefix_spec(),
            InitialReasoningState::Active,
            &[text("thou"), special(201), text("answer")],
        );
        assert_eq!(reasoning_text(&ev), "thou");
    }

    #[test]
    fn a_candidate_outstanding_at_finish_is_given_back() {
        let ev = drive(
            &strip_prefix_spec(),
            InitialReasoningState::Active,
            &[text("thou")],
        );
        assert_eq!(reasoning_text(&ev), "thou");
    }

    #[test]
    fn seeded_active_routes_leading_text_to_reasoning() {
        let spec = synthetic_reasoning_spec();
        let ev = drive(
            &spec,
            InitialReasoningState::Active,
            &[text("let me think"), special(201), text("answer")],
        );
        assert!(ev.iter().any(|e| matches!(e, Event::ReasoningStart)));
        let reasoning: String = ev
            .iter()
            .filter_map(|e| match e {
                Event::ReasoningDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let content: String = ev
            .iter()
            .filter_map(|e| match e {
                Event::ContentDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            reasoning.contains("let me think"),
            "reasoning: {reasoning:?}"
        );
        assert!(
            !content.contains("let me think"),
            "leaked to content: {content:?}"
        );
        assert!(
            content.contains("answer"),
            "post-close text is content: {content:?}"
        );
    }

    #[test]
    fn unseeded_leading_text_leaks_to_content() {
        let spec = synthetic_reasoning_spec();
        let ev = drive(
            &spec,
            InitialReasoningState::Inactive,
            &[text("let me think"), special(201), text("answer")],
        );
        let content: String = ev
            .iter()
            .filter_map(|e| match e {
                Event::ContentDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(content.contains("let me think"), "content: {content:?}");
    }

    fn reasoning_text(ev: &[Event]) -> String {
        ev.iter()
            .filter_map(|e| match e {
                Event::ReasoningDelta { text } => Some(text.as_str()),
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

    // synthetic_spec delivers reasoning as text `<think>`/`</think>` markers
    // (not token ids), so the gate scans the buffer for them.
    #[test]
    fn text_delivered_reasoning_routes_think_markers_to_channel() {
        let spec = synthetic_spec();
        let ev = drive(
            &spec,
            InitialReasoningState::Inactive,
            &[
                text("<think>"),
                text("let me think"),
                text("</think>"),
                text("hello"),
            ],
        );
        assert!(ev.iter().any(|e| matches!(e, Event::ReasoningStart)));
        assert!(ev.iter().any(|e| matches!(e, Event::ReasoningEnd)));
        assert_eq!(reasoning_text(&ev), "let me think");
        assert_eq!(content_text(&ev), "hello");
    }

    #[test]
    fn text_delivered_reasoning_markers_split_across_chunks() {
        // The `<think>`/`</think>` markers arrive split; the marker holdback must
        // reassemble them across pushes without leaking marker bytes.
        let spec = synthetic_spec();
        let ev = drive(
            &spec,
            InitialReasoningState::Inactive,
            &[
                text("<thi"),
                text("nk>reason"),
                text("</thi"),
                text("nk>ans"),
            ],
        );
        assert_eq!(reasoning_text(&ev), "reason");
        assert_eq!(content_text(&ev), "ans");
    }

    #[test]
    fn classify_marker_ids_are_special() {
        let spec = synthetic_spec();
        let markers = marker_ids(&spec);
        // Frame ids are markers; a vocab id is not.
        assert!(markers.contains(&100)); // call begin
        assert!(markers.contains(&104)); // separator
        assert!(!markers.contains(&999));
        assert_eq!(classify(&markers, 100, String::new()), special(100));
        assert_eq!(classify(&markers, 999, "hi".to_string()), text("hi"));
    }

    /// A text marker's prompt id is for the prompt-tail scan alone: in the
    /// output that token still arrives as text for the walker to match.
    #[test]
    fn a_text_markers_prompt_id_does_not_make_it_special() {
        let mut document: serde_json::Value =
            serde_json::from_str(crate::specs::QWEN3_5).expect("the Qwen 3.5 spec is JSON");
        document["reasoning"]["open"]["prompt_id"] = serde_json::json!(7);
        document["reasoning"]["close"]["prompt_id"] = serde_json::json!(9);
        document["call"]["begin"]["prompt_id"] = serde_json::json!(8);
        let spec = crate::spec_from_json(&document.to_string()).expect("a valid spec");
        let markers = marker_ids(&spec);
        assert!(markers.is_empty(), "{markers:?}");
        assert_eq!(
            classify(&markers, 7, "<think>".to_string()),
            text("<think>")
        );
    }

    #[test]
    fn a_json_object_text_topology_parses() {
        let text_spec = FormatSpec::builder()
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
            .expect("text spec builds");
        assert!(
            parser_for(&text_spec, &seed(InitialReasoningState::Inactive)).is_ok(),
            "the json_object text topology parses"
        );
    }

    #[test]
    fn idspan_with_unsupported_argument_syntax_is_rejected() {
        // An id-span layout with a non-json/key_value syntax builds, but the
        // parser has no decoder for it: reject at parser_for rather than
        // silently degrade to empty args.
        let spec = FormatSpec::builder()
            .call(CallShape {
                begin: Marker::id(100, "<c>"),
                end: Marker::id(101, "</c>"),
                section: None,
                sep: None,
                name_layout: NameLayout::Prefixed {
                    prefix: "call:".to_string(),
                    open: "{".to_string(),
                    close: "}".to_string(),
                },
            })
            .delivery(Delivery::Id { string_delim: None })
            .argument_syntax(ArgumentSyntax::ParameterTags)
            .build()
            .expect("id-span spec with parameter-tags args builds");
        assert_eq!(
            parser_for(&spec, &seed(InitialReasoningState::Inactive)).err(),
            Some(ParserSupportError::UnsupportedArgumentSyntax(
                ArgumentSyntax::ParameterTags
            ))
        );
    }

    /// The shipped Qwen 3.5 document, loaded once per test via the production
    /// `spec_from_json` path.
    fn qwen3_5() -> FormatSpec {
        crate::spec_from_json(crate::specs::QWEN3_5).expect("the shipped Qwen 3.5 spec loads")
    }

    #[test]
    fn qwen3_5_is_a_text_incremental_function_tag_topology_now_walked() {
        // Pins the topology this spec derives (TextIncremental, not IdSpan)
        // and that parser_for now walks it, rather than silently degrading if
        // a future spec edit changed the layout out from under the walker.
        let spec = qwen3_5();
        assert!(matches!(spec.envelope(), Envelope::TextIncremental(_)));
        assert!(parser_for(&spec, &seed(InitialReasoningState::Inactive)).is_ok());
    }

    #[test]
    fn qwen3_5_seeded_active_reasoning_starts_without_a_generated_opener() {
        // Qwen 3.5's chat template prefills `<think>\n` into the PROMPT, so a
        // reasoning-on turn's generated text never contains the opener at all
        // -- only content, then a generated `</think>`. This is the
        // text-delivered analog of `seeded_active_routes_leading_text_to_reasoning`
        // (which covers only an id-delivered opener); MAX's own
        // Qwen3_5ReasoningParser treats an absent opener as an implicit start
        // for the same reason (`will_reason_after_prompt`'s "no delimiters at
        // all" case).
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Active,
            &[text(
                "Let me think it through.\n</think>\n\nHere is the answer.",
            )],
        );
        assert!(matches!(ev.first(), Some(Event::ReasoningStart)));
        assert!(ev.iter().any(|e| matches!(e, Event::ReasoningEnd)));
        let reasoning: String = ev
            .iter()
            .filter_map(|e| match e {
                Event::ReasoningDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let content: String = ev
            .iter()
            .filter_map(|e| match e {
                Event::ContentDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "Let me think it through.");
        assert_eq!(content, "Here is the answer.");
    }

    /// Collect every reasoning delta as one string.
    fn reasoning_of(events: &[Event]) -> String {
        events
            .iter()
            .filter_map(|e| match e {
                Event::ReasoningDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_generated_text_opener_is_consumed_rather_than_leaked_when_seeded_active() {
        // The seed asserts a contract nothing verifies: `scan_prompt_tail`
        // matches token ids, so a text-delivered marker leaves the contract
        // unrefined, and `PromptOrigin::CustomTemplate` skips the scan
        // outright. If the prompt did not actually prefill the opener -- or
        // the model emits it anyway -- seeding alone would send the literal
        // `<think>` straight into reasoning_content, trading the leak this
        // seed exists to fix for its mirror image.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Active,
            &[text("<think>\nreasoning here\n</think>\n\nAnswer.")],
        );
        assert_eq!(reasoning_of(&ev), "\nreasoning here");
        assert_eq!(content_of(&ev), "Answer.");
    }

    #[test]
    fn a_generated_text_opener_split_across_pieces_is_still_consumed() {
        // The opener straddles two decode steps, so the head-of-generation
        // check has to withhold the partial rather than rule it out.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Active,
            &[
                text("<thi"),
                text("nk>\nreasoning here\n</think>"),
                text("\n\nAnswer."),
            ],
        );
        assert_eq!(reasoning_of(&ev), "\nreasoning here");
        assert_eq!(content_of(&ev), "Answer.");
    }

    #[test]
    fn an_opener_later_in_the_reasoning_region_is_ordinary_reasoning_text() {
        // Only the very head of generation is eligible to be the prefilled
        // opener. A `<think>` the model writes mid-thought is text it wrote,
        // not a marker, and must survive into reasoning_content verbatim.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Active,
            &[text("I will now <think> about it.</think>Done.")],
        );
        assert_eq!(reasoning_of(&ev), "I will now <think> about it.");
        assert_eq!(content_of(&ev), "Done.");
    }

    #[test]
    fn a_stream_that_ends_on_a_partial_opener_emits_no_reasoning() {
        // The model emitted a truncated marker, not reasoning text.
        let ev = drive(&qwen3_5(), InitialReasoningState::Active, &[text("<thi")]);
        assert_eq!(reasoning_of(&ev), "");
        assert_eq!(content_of(&ev), "");
    }

    #[test]
    fn qwen3_5_walks_a_single_call_with_two_parameters() {
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Inactive,
            &[text(
                "<tool_call>\n<function=get_weather>\n\
                 <parameter=city>\nParis\n</parameter>\n\
                 <parameter=units>\nmetric\n</parameter>\n\
                 </function>\n</tool_call>",
            )],
        );
        assert_eq!(name_of(&ev, 0).as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&args_of(&ev, 0)).unwrap(),
            serde_json::json!({"city": "Paris", "units": "metric"})
        );
        assert!(matches!(
            ev.last(),
            Some(Event::ToolCallEnd { partial: false, .. })
        ));
    }

    /// The document's value seam reaches the walker: the same call keeps or
    /// loses one whitespace character at each end of a value by it alone.
    #[test]
    fn the_documents_value_seam_decides_what_a_value_keeps() {
        let call = "<tool_call><function=f><parameter=v>\n  x\n</parameter></function></tool_call>";
        let mut empty: serde_json::Value =
            serde_json::from_str(crate::specs::QWEN3_5).expect("the Qwen 3.5 spec is JSON");
        empty["value_seam"] = serde_json::json!("empty");
        let empty = crate::spec_from_json(&empty.to_string()).expect("a valid empty-seam spec");
        for (spec, want) in [(qwen3_5(), "  x"), (empty, "\n  x\n")] {
            let ev = drive(&spec, InitialReasoningState::Inactive, &[text(call)]);
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&args_of(&ev, 0)).unwrap(),
                serde_json::json!({ "v": want }),
                "{:?}",
                spec.value_seam()
            );
        }
    }

    #[test]
    fn qwen3_5_call_markers_split_across_pieces_are_still_recognized() {
        // The `<tool_call>` marker straddles two decode steps here (`<tool_c`
        // / `all>...`), the same way a real token stream can split any text
        // marker mid-spelling. The content before it must still reassemble
        // whole rather than lose or duplicate the split bytes.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Inactive,
            &[
                text("Sure thing.\n\n<tool_c"),
                text(
                    "all>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n\
                     </function>\n</tool_call>",
                ),
            ],
        );
        let content: String = ev
            .iter()
            .filter_map(|e| match e {
                Event::ContentDelta { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content, "Sure thing.\n\n");
        assert_eq!(name_of(&ev, 0).as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&args_of(&ev, 0)).unwrap(),
            serde_json::json!({"city": "Paris"})
        );
    }

    #[test]
    fn qwen3_5_back_to_back_calls_suppress_the_inter_call_separator() {
        // The template puts a bare "\n" between two calls in the same turn;
        // that seam is structural, not assistant content, once a call has
        // already opened.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Inactive,
            &[text(
                "<tool_call>\n<function=f>\n</function>\n</tool_call>\n\
                 <tool_call>\n<function=g>\n</function>\n</tool_call>",
            )],
        );
        assert!(
            !ev.iter().any(|e| matches!(e, Event::ContentDelta { .. })),
            "{ev:?}"
        );
        assert_eq!(name_of(&ev, 0).as_deref(), Some("f"));
        assert_eq!(name_of(&ev, 1).as_deref(), Some("g"));
        let ends: Vec<bool> = ev
            .iter()
            .filter_map(|e| match e {
                Event::ToolCallEnd { partial, .. } => Some(*partial),
                _ => None,
            })
            .collect();
        assert_eq!(ends, vec![false, false]);
    }

    #[test]
    fn qwen3_5_truncated_stream_closes_the_call_partial() {
        // The response ends mid-parameter-value: no `</parameter>`,
        // `</function>`, or `</tool_call>` ever arrives.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Inactive,
            &[text(
                "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis",
            )],
        );
        assert_eq!(name_of(&ev, 0).as_deref(), Some("get_weather"));
        assert!(
            matches!(ev.last(), Some(Event::ToolCallEnd { partial: true, .. })),
            "{ev:?}"
        );
    }

    #[test]
    fn qwen3_5_truncated_inside_a_seam_marker_keeps_the_arguments_before_it() {
        for base in [
            "<tool_call>\n<function=f>\n<parameter=city>\nParis\n</parameter>\n\
             <parameter=unit>\nC\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=f>\n<parameter=city>\nParis\n</parameter>\n\
             </function>\n</tool_call>",
        ] {
            for cut in 61..=72 {
                let ev = drive(
                    &qwen3_5(),
                    InitialReasoningState::Inactive,
                    &[text(&base[..cut])],
                );
                assert_eq!(
                    args_of(&ev, 0),
                    r#"{"city":"Paris"}"#,
                    "cut {cut}: {base:?}"
                );
                assert!(
                    matches!(ev.last(), Some(Event::ToolCallEnd { partial: true, .. })),
                    "cut {cut}: {ev:?}"
                );
            }
        }
    }

    #[test]
    fn qwen3_5_function_tag_with_unsupported_argument_syntax_is_rejected() {
        // FunctionTag has no hardwired argument syntax at the builder level
        // (parameter_tags_over_function_tag_is_coherent in spec::tests also
        // builds one with a different syntax), so parser_for is the gate that
        // rejects a pairing this walker has no decoder for.
        let spec = FormatSpec::builder()
            .call(CallShape {
                begin: Marker::text("<tool_call>"),
                end: Marker::text("</tool_call>"),
                section: None,
                sep: None,
                name_layout: NameLayout::FunctionTag {
                    open_prefix: "<function=".to_string(),
                    open_suffix: ">".to_string(),
                    close: "</function>".to_string(),
                },
            })
            .delivery(Delivery::Text {
                drop_markers: Vec::new(),
            })
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .expect("function-tag spec with json args builds");
        assert_eq!(
            parser_for(&spec, &seed(InitialReasoningState::Inactive)).err(),
            Some(ParserSupportError::UnsupportedArgumentSyntax(
                ArgumentSyntax::Json
            ))
        );
    }

    #[test]
    fn function_tag_with_a_section_is_rejected_rather_than_dropped() {
        let spec = FormatSpec::builder()
            .call(function_tag_call(Some(Section {
                begin: Marker::text("<tool_calls>"),
                end: Marker::text("</tool_calls>"),
            })))
            .delivery(Delivery::Text {
                drop_markers: Vec::new(),
            })
            .argument_syntax(ArgumentSyntax::ParameterTags)
            .build()
            .expect("function-tag spec with a section builds");
        assert_eq!(
            parser_for(&spec, &seed(InitialReasoningState::Inactive)).err(),
            Some(ParserSupportError::UnsupportedTopology)
        );
    }

    #[test]
    fn function_tag_with_drop_markers_is_rejected_rather_than_dropped() {
        let spec = FormatSpec::builder()
            .call(function_tag_call(None))
            .delivery(Delivery::Text {
                drop_markers: vec!["<|im_end|>".to_string()],
            })
            .argument_syntax(ArgumentSyntax::ParameterTags)
            .build()
            .expect("function-tag spec with drop markers builds");
        assert_eq!(
            parser_for(&spec, &seed(InitialReasoningState::Inactive)).err(),
            Some(ParserSupportError::UnsupportedTopology)
        );
    }

    /// Collect just the `(name, partial)` per `ToolCallEnd`/`ToolCallName` pair,
    /// keyed by call index, in event order — enough to tell two frames apart
    /// without hand-filtering every test.
    fn calls_of(ev: &[Event]) -> Vec<(u32, Option<String>, bool)> {
        let mut out = Vec::new();
        for e in ev {
            match e {
                Event::ToolCallStart { index } => out.push((index.0, None, false)),
                Event::ToolCallName { index, name } => {
                    if let Some(entry) = out.iter_mut().find(|(i, ..)| *i == index.0) {
                        entry.1 = Some(name.clone());
                    }
                }
                Event::ToolCallEnd { index, partial } => {
                    if let Some(entry) = out.iter_mut().find(|(i, ..)| *i == index.0) {
                        entry.2 = *partial;
                    }
                }
                _ => {}
            }
        }
        out
    }

    #[test]
    fn an_empty_call_frame_does_not_merge_into_the_next_ones_function() {
        // Copilot's repro: a `<tool_call></tool_call>` with nothing between its
        // markers, immediately followed by a real call. Before the frame-bound
        // scan, AfterCallOpen's search for "<function=" ran past the first
        // call's own `</tool_call>` and named call 0 from the SECOND call's
        // function tag, merging the two frames into one call. The empty frame
        // never names a function, so it is discarded rather than reported --
        // what must not happen is the real call losing its own identity or
        // arguments to it.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Inactive,
            &[text(
                "<tool_call>\n</tool_call>\
                 <tool_call>\n<function=f>\n\
                 <parameter=a>\n1\n</parameter>\n</function>\n</tool_call>",
            )],
        );
        assert_eq!(
            calls_of(&ev),
            vec![(0, Some("f".to_string()), false)],
            "{ev:?}"
        );
        // `a` comes back the string "1": this seed carries no tool schemas,
        // and an undeclared value has nothing but its own bytes to go on.
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&args_of(&ev, 0)).unwrap(),
            serde_json::json!({"a": "1"})
        );
    }

    #[test]
    fn an_empty_call_frame_does_not_swallow_the_prose_after_it() {
        // The same empty frame with no peer call behind it. The frame-bound
        // scan is what stops AfterCallOpen's search for "<function=" from
        // running to the end of the response; discarding the frame instead of
        // reporting it is what lets the answer still reach the client. A
        // `<tool_call>` can reach the decoder from ordinary prose -- the chat
        // template's own system prompt spells the tool-call format out
        // literally for the model to copy.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Inactive,
            &[text("<tool_call></tool_call>Here is my answer.")],
        );
        assert!(calls_of(&ev).is_empty(), "{ev:?}");
        assert_eq!(content_of(&ev), "Here is my answer.");
    }

    #[test]
    fn a_call_missing_its_function_close_before_a_new_call_closes_partial() {
        // No `</function>` ever arrives for call 0; a new `<tool_call>` opens
        // instead. InBody's scan for `</function>` must not run past that new
        // `<tool_call>` and swallow call 1's body as call 0's.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Inactive,
            &[text(
                "<tool_call>\n<function=f>\nunterminated body\
                 <tool_call>\n<function=g>\n</function>\n</tool_call>",
            )],
        );
        assert_eq!(
            calls_of(&ev),
            vec![
                (0, Some("f".to_string()), true),
                (1, Some("g".to_string()), false),
            ],
            "{ev:?}"
        );
    }

    #[test]
    fn a_call_missing_its_own_end_before_a_new_call_closes_partial() {
        // Call 0 gets a clean name and body (`</function>` arrives), but its
        // own `</tool_call>` never does before a new `<tool_call>` opens.
        // AfterFunctionClose's scan for `</tool_call>` must not run past the
        // new call and consume call 1's frame as call 0's close.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Inactive,
            &[text(
                "<tool_call>\n<function=f>\n</function>\n\
                 <tool_call>\n<function=g>\n</function>\n</tool_call>",
            )],
        );
        assert_eq!(
            calls_of(&ev),
            vec![
                (0, Some("f".to_string()), true),
                (1, Some("g".to_string()), false),
            ],
            "{ev:?}"
        );
    }

    #[test]
    fn an_empty_function_name_reports_no_call_at_all() {
        // `<function=>` names nothing a host can dispatch. Reporting it as a
        // call would surface downstream as a `tool_calls` entry with an empty
        // name and empty arguments, since mammoth emits a call at its
        // `ToolCallEnd` whether or not it is marked partial.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Inactive,
            &[text(
                "<tool_call><function=></function></tool_call>Answer anyway.",
            )],
        );
        assert!(calls_of(&ev).is_empty(), "{ev:?}");
        assert_eq!(content_of(&ev), "Answer anyway.");
    }

    #[test]
    fn a_frame_whose_body_is_json_rather_than_a_function_tag_reports_no_call() {
        // The rest of the Qwen family spells a tool call as JSON inside the
        // same `<tool_call>` markers. This document's walker cannot recover a
        // name from that shape -- but announcing the frame anyway would hand a
        // host a call with an empty name and empty arguments plus a
        // `finish_reason` of "tool_calls". The parity Python parser yields
        // nothing here for the same reason.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Inactive,
            &[text(
                "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}\n</tool_call>",
            )],
        );
        assert!(calls_of(&ev).is_empty(), "{ev:?}");
    }

    #[test]
    fn a_call_missing_its_function_close_still_reports_the_parameters_it_recovered() {
        // `</function>` never arrives; the call's own `</tool_call>` closes the
        // frame instead. The parameters that did decode are real and complete,
        // and a host that surfaces the partial call would otherwise report it
        // with an empty `arguments` string no JSON parser accepts.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Inactive,
            &[text(
                "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</tool_call>",
            )],
        );
        assert_eq!(name_of(&ev, 0).as_deref(), Some("f"));
        // `a` comes back the string "1": this seed carries no tool schemas,
        // and an undeclared value has nothing but its own bytes to go on.
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&args_of(&ev, 0)).unwrap(),
            serde_json::json!({"a": "1"})
        );
        assert_eq!(
            calls_of(&ev),
            vec![(0, Some("f".to_string()), true)],
            "{ev:?}"
        );
    }

    #[test]
    fn a_frame_abandoned_after_its_function_close_emits_one_args_object_not_two() {
        // Call 0's `</function>` already recovered and emitted its body; its
        // own `</tool_call>` then never arrives before a peer call opens.
        // Recovering the (now empty) body a second time would append a second
        // JSON object to the same call's argument stream, which a host
        // concatenates into unparseable text.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Inactive,
            &[text(
                "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n\
                 <tool_call>\n<function=g>\n</function>\n</tool_call>",
            )],
        );
        // `a` comes back the string "1": this seed carries no tool schemas,
        // and an undeclared value has nothing but its own bytes to go on.
        assert_eq!(args_of(&ev, 0), r#"{"a":"1"}"#, "{ev:?}");
        assert_eq!(
            calls_of(&ev),
            vec![
                (0, Some("f".to_string()), true),
                (1, Some("g".to_string()), false),
            ],
            "{ev:?}"
        );
    }

    #[test]
    fn a_parameter_value_containing_the_literal_close_tag_is_not_mistaken_for_the_real_one() {
        // A code/XML/prose argument can legitimately contain the literal text
        // `</function>`. InFunctionBody must not treat that embedded text as
        // the function's own close -- only InParameterValue's scan for this
        // parameter's own `</parameter>` may consume it.
        let ev = drive(
            &qwen3_5(),
            InitialReasoningState::Inactive,
            &[text(
                "<tool_call>\n<function=write_snippet>\n\
                 <parameter=code>\nprint('</function>')\n</parameter>\n\
                 <parameter=lang>\npython\n</parameter>\n\
                 </function>\n</tool_call>",
            )],
        );
        assert_eq!(name_of(&ev, 0).as_deref(), Some("write_snippet"));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&args_of(&ev, 0)).unwrap(),
            serde_json::json!({"code": "print('</function>')", "lang": "python"})
        );
        assert!(
            matches!(ev.last(), Some(Event::ToolCallEnd { partial: false, .. })),
            "{ev:?}"
        );
    }

    /// Coalesce adjacent same-channel deltas, so a whole-message run and a
    /// per-character run are comparable: only delta *granularity* may differ
    /// between them, never the event sequence itself.
    fn normalized(ev: &[Event]) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for e in ev {
            let (kind, payload) = match e {
                Event::ContentDelta { text } => ("content", text.clone()),
                Event::ReasoningDelta { text } => ("reasoning", text.clone()),
                Event::ToolCallArgsDelta { index, text } => {
                    ("args", format!("{}|{}", index.0, text))
                }
                other => {
                    out.push(format!("{other:?}"));
                    continue;
                }
            };
            match out.last_mut() {
                Some(last) if last.starts_with(&format!("{kind}#")) => last.push_str(&payload),
                _ => out.push(format!("{kind}#{payload}")),
            }
        }
        out
    }

    fn per_character(s: &str) -> Vec<Piece> {
        s.chars().map(|c| text(&c.to_string())).collect()
    }

    /// A deterministic stream of mutated messages: a realistic response cut at
    /// a random point, then extended with random structural fragments. Enough
    /// to reach the malformed frames that hand-written cases enumerate one at
    /// a time.
    fn mutations(base: &str, frags: &[&str], seed: u64, count: usize) -> Vec<String> {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize
        };
        (0..count)
            .map(|_| {
                let cut = next() % (base.len() + 1);
                let cut = (0..=cut).rev().find(|c| base.is_char_boundary(*c)).unwrap();
                let mut m = base[..cut].to_string();
                for _ in 0..(next() % 5) {
                    m.push_str(frags[next() % frags.len()]);
                }
                m
            })
            .collect()
    }

    const MUTATION_FRAGMENTS: &[&str] = &[
        "<tool_call>",
        "</tool_call>",
        "<function=",
        ">",
        "</function>",
        "<parameter=",
        "</parameter>",
        "</think>",
        "<think>",
        "\n",
        "x",
        "",
        "\u{4f60}\u{597d}",
        "\"",
        "{",
        "}",
    ];

    #[test]
    fn every_emitted_call_stays_well_formed_under_mutation() {
        // The contract a host depends on, which no single malformed-input test
        // states as a whole: a call is started once, always carries a non-empty
        // name, carries at most one argument object and that object always
        // parses as JSON, ends once, takes the next index in sequence, and is
        // never left open. Each clause is a bug this walker has shipped or
        // nearly shipped -- a nameless call and an empty `arguments` string
        // both reach the client verbatim, since a host reports a call at its
        // `ToolCallEnd` whether or not it is marked partial.
        let base = "r\n</think><tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n\
                    </function>\n</tool_call><tool_call>\n<function=g>\n</function>\n</tool_call>";
        for (case, m) in mutations(base, MUTATION_FRAGMENTS, 99, 4000)
            .iter()
            .enumerate()
        {
            let ev = drive(&qwen3_5(), InitialReasoningState::Active, &[text(m)]);
            let mut open: Option<u32> = None;
            let mut named = false;
            let mut args = 0;
            let mut last_closed: Option<u32> = None;
            for e in &ev {
                match e {
                    Event::ToolCallStart { index } => {
                        assert!(open.is_none(), "nested start, case {case} {m:?}: {ev:?}");
                        assert_eq!(
                            index.0,
                            last_closed.map_or(0, |prev| prev + 1),
                            "index out of sequence, case {case} {m:?}: {ev:?}"
                        );
                        open = Some(index.0);
                        named = false;
                        args = 0;
                    }
                    Event::ToolCallName { index, name } => {
                        assert_eq!(
                            Some(index.0),
                            open,
                            "name outside a call, case {case}: {ev:?}"
                        );
                        assert!(!named, "second name, case {case} {m:?}: {ev:?}");
                        assert!(!name.is_empty(), "empty name, case {case} {m:?}: {ev:?}");
                        named = true;
                    }
                    Event::ToolCallArgsDelta { index, text } => {
                        assert_eq!(
                            Some(index.0),
                            open,
                            "args outside a call, case {case}: {ev:?}"
                        );
                        args += 1;
                        assert_eq!(args, 1, "second args object, case {case} {m:?}: {ev:?}");
                        serde_json::from_str::<serde_json::Value>(text).unwrap_or_else(|e| {
                            panic!("args are not JSON ({e}), case {case} {m:?}: {ev:?}")
                        });
                    }
                    Event::ToolCallEnd { index, .. } => {
                        assert_eq!(
                            Some(index.0),
                            open,
                            "end without a start, case {case}: {ev:?}"
                        );
                        assert!(named, "call closed unnamed, case {case} {m:?}: {ev:?}");
                        last_closed = open.take();
                    }
                    _ => {}
                }
            }
            assert!(open.is_none(), "call left open, case {case} {m:?}: {ev:?}");
        }
    }

    #[test]
    fn whole_and_per_character_streaming_agree_under_mutation() {
        // A text marker can straddle any decode step, so every state's
        // hold-back and every frame-boundary decision has to survive the
        // message arriving one character at a time. Delta granularity may
        // differ; nothing else may.
        let base = "reason text\n</think>\n\nprose <tool_call>\n<function=get_weather>\n\
                    <parameter=city>\nSan Francisco\n</parameter>\n\
                    <parameter=n>\n3\n</parameter>\n</function>\n</tool_call>tail";
        for (case, m) in mutations(base, MUTATION_FRAGMENTS, 0x2026_0827, 4000)
            .iter()
            .enumerate()
        {
            // One empty piece and zero pieces are different inputs -- the gate
            // seeds on its first push, so only the former opens a reasoning
            // block -- and that is not a streaming difference.
            if m.is_empty() {
                continue;
            }
            for state in [
                InitialReasoningState::Active,
                InitialReasoningState::Inactive,
            ] {
                let whole = normalized(&drive(&qwen3_5(), state, &[text(m)]));
                let split = normalized(&drive(&qwen3_5(), state, &per_character(m)));
                assert_eq!(whole, split, "case {case} state {state:?} message {m:?}");
            }
        }
    }

    #[test]
    fn a_structural_token_closing_a_text_delivered_reasoning_block_routes_the_rest_to_content() {
        // synthetic_spec pairs a TEXT-delivered reasoning channel with
        // ID-delivered call markers. Seeded active, the model opens a call
        // before writing any thought: the call-begin id closes the reasoning
        // block, and everything after it belongs to the call, not to
        // reasoning_content. A text-delivered channel is single-shot -- its
        // marker scan runs once -- so a structural token closing it ends it
        // for the turn rather than leaving it re-openable.
        let ev = drive(
            &synthetic_spec(),
            InitialReasoningState::Active,
            &[
                special(100),
                text("functions.get_weather:0"),
                special(104),
                text(r#"{"city":"SF"}"#),
                special(101),
            ],
        );
        assert_eq!(
            reasoning_of(&ev),
            "",
            "the call's own text must not leak into reasoning: {ev:?}"
        );
        assert_eq!(name_of(&ev, 0).as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&args_of(&ev, 0)).unwrap(),
            serde_json::json!({"city": "SF"})
        );
    }

    /// The schema-alternative lock is a `glm_xml` rule alone: an id-span spec
    /// with special marker tokens, as Gemma 4's is, keeps reporting a call
    /// that follows content beside a `response_format`, the way main's
    /// id-span walker always did.
    #[test]
    fn the_schema_lock_leaves_gemma4_s_parsing_alone() {
        let spec = crate::spec_from_json(crate::specs::GEMMA4).expect("the shipped spec is valid");
        let strict_tools = r#"[{"type":"function","function":{"name":"get_weather",
            "parameters":{"type":"object","properties":{"city":{"type":"string"}}},
            "strict":true}}]"#;
        let planned = crate::plan_constraints(
            &spec,
            &crate::ConstraintRequest {
                tools_json: strict_tools,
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
        .expect("a strict tool beside a schema plans");
        assert!(planned.seed.schema_alternative());
        let parser = parser_for(&spec, &planned.seed).expect("the spec has a parser");
        let call = [
            // Content first: on `glm_xml` it commits the schema's branch, so
            // this is the stream that would lock a wrongly-armed walker.
            text("Checking."),
            special(48),
            text("call:get_weather{city:"),
            special(52),
            text("Paris"),
            special(52),
            text("}"),
            special(49),
        ];
        let ev = run(parser, &call);
        assert_eq!(
            name_of(&ev, 0).as_deref(),
            Some("get_weather"),
            "content before the call must not lock Gemma 4's scanning: {ev:?}"
        );
    }

    fn nemotron3_5() -> FormatSpec {
        crate::spec_from_json(crate::specs::NEMOTRON_3_5).expect("the shipped Nemotron spec loads")
    }

    /// Every call the events make, in order: its index, name, arguments as
    /// JSON, and whether it closed partial.
    fn replay_calls_of(events: &[Event]) -> Vec<(u32, String, serde_json::Value, bool)> {
        let mut calls: Vec<(u32, String, String, bool)> = Vec::new();
        for event in events {
            match event {
                Event::ToolCallStart { index } => {
                    calls.push((index.0, String::new(), String::new(), true));
                }
                Event::ToolCallName { index, name } => {
                    let call = calls.last_mut().expect("a name follows its start");
                    assert_eq!(call.0, index.0);
                    call.1.push_str(name);
                }
                Event::ToolCallArgsDelta { index, text } => {
                    let call = calls.last_mut().expect("args follow their start");
                    assert_eq!(call.0, index.0);
                    call.2.push_str(text);
                }
                Event::ToolCallEnd { index, partial } => {
                    let call = calls.last_mut().expect("an end follows its start");
                    assert_eq!(call.0, index.0);
                    call.3 = *partial;
                }
                _ => {}
            }
        }
        calls
            .into_iter()
            .map(|(index, name, args, partial)| {
                let args = serde_json::from_str(&args).unwrap_or(serde_json::Value::String(args));
                (index, name, args, partial)
            })
            .collect()
    }

    /// `text` as one piece, and as one piece per character: what a
    /// non-streaming and a streaming host each hand the parser.
    fn whole_and_streamed(text_in: &str) -> [Vec<Piece>; 2] {
        [vec![text(text_in)], per_character(text_in)]
    }

    fn nemotron_call(name: &str, params: &[(&str, &str)]) -> String {
        let mut call = format!("<tool_call>\n<function={name}>\n");
        for (key, value) in params {
            call.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
        }
        call.push_str("</function>\n</tool_call>\n");
        call
    }

    /// AGENT-923's shape: the reasoning quotes the turn it is about to write,
    /// its `</think>` closes the reasoning, the quote is served as the calls,
    /// and the model closes again and makes the same calls a second time.
    #[test]
    fn nemotron_calls_replayed_after_a_second_close_are_dropped() {
        let weather = nemotron_call("get_weather", &[("city", "Paris"), ("unit", "celsius")]);
        let time = nemotron_call("get_time", &[("zone", "Europe/Paris")]);
        let response = format!(
            "The user wants the same calls. The previous output used:\n\n</think>\n\
             {weather}{time}...Thus final answer.</think>\n{weather}{time}"
        );
        for pieces in whole_and_streamed(&response) {
            let ev = drive(&nemotron3_5(), InitialReasoningState::Active, &pieces);
            let calls = replay_calls_of(&ev);
            assert_eq!(
                calls,
                vec![
                    (
                        0,
                        "get_weather".to_string(),
                        serde_json::json!({"city": "Paris", "unit": "celsius"}),
                        false
                    ),
                    (
                        1,
                        "get_time".to_string(),
                        serde_json::json!({"zone": "Europe/Paris"}),
                        false
                    ),
                ],
                "{ev:?}"
            );
            assert_eq!(content_of(&ev), "", "{ev:?}");
            assert!(
                !reasoning_of(&ev).contains("</think>"),
                "{}",
                reasoning_of(&ev)
            );
        }
    }

    /// A replay is the same call however its parameters are ordered.
    #[test]
    fn a_replayed_call_with_its_parameters_reordered_is_still_dropped() {
        let first = nemotron_call("get_weather", &[("city", "Paris"), ("unit", "celsius")]);
        let again = nemotron_call("get_weather", &[("unit", "celsius"), ("city", "Paris")]);
        let response = format!("Quote:\n</think>\n{first}Done.</think>\n{again}");
        for pieces in whole_and_streamed(&response) {
            let ev = drive(&nemotron3_5(), InitialReasoningState::Active, &pieces);
            assert_eq!(replay_calls_of(&ev).len(), 1, "{ev:?}");
        }
    }

    /// Without a second close, two identical calls are two calls the model
    /// meant, and two different ones are untouched.
    #[test]
    fn calls_without_a_second_close_are_all_kept() {
        let weather = nemotron_call("get_weather", &[("city", "Paris")]);
        let time = nemotron_call("get_time", &[("zone", "UTC")]);
        for response in [
            format!("Two lookups.\n</think>\n{weather}{time}"),
            format!("Twice.\n</think>\n{weather}{weather}"),
        ] {
            for pieces in whole_and_streamed(&response) {
                let ev = drive(&nemotron3_5(), InitialReasoningState::Active, &pieces);
                let calls = replay_calls_of(&ev);
                assert_eq!(calls.len(), 2, "{ev:?}");
                assert_eq!(calls.iter().map(|c| c.0).collect::<Vec<_>>(), vec![0, 1]);
            }
        }
    }

    /// After a second close, only a call the response already made is
    /// dropped: a different one is kept, and takes the next index.
    #[test]
    fn a_different_call_after_a_second_close_is_kept() {
        let weather = nemotron_call("get_weather", &[("city", "Paris")]);
        let time = nemotron_call("get_time", &[("zone", "UTC")]);
        let tokyo = nemotron_call("get_weather", &[("city", "Tokyo")]);
        let response =
            format!("Quote:\n</think>\n{weather}{time}Also Tokyo.</think>\n{weather}{tokyo}");
        for pieces in whole_and_streamed(&response) {
            let ev = drive(&nemotron3_5(), InitialReasoningState::Active, &pieces);
            let calls = replay_calls_of(&ev);
            assert_eq!(
                calls
                    .iter()
                    .map(|(index, name, args, _)| (*index, name.as_str(), args.clone()))
                    .collect::<Vec<_>>(),
                vec![
                    (0, "get_weather", serde_json::json!({"city": "Paris"})),
                    (1, "get_time", serde_json::json!({"zone": "UTC"})),
                    (2, "get_weather", serde_json::json!({"city": "Tokyo"})),
                ],
                "{ev:?}"
            );
        }
    }

    /// Replays after a second close are a set, not a multiset: a call the
    /// response repeats after the close is made once even when nothing before
    /// the close made it.
    #[test]
    fn a_call_repeated_after_a_second_close_is_made_once() {
        let weather = nemotron_call("get_weather", &[("city", "Paris")]);
        let tokyo = nemotron_call("get_weather", &[("city", "Tokyo")]);
        let response = format!("Quote:\n</think>\n{weather}Done.</think>\n{tokyo}{tokyo}");
        for pieces in whole_and_streamed(&response) {
            let ev = drive(&nemotron3_5(), InitialReasoningState::Active, &pieces);
            let calls = replay_calls_of(&ev);
            assert_eq!(
                calls
                    .iter()
                    .map(|(index, name, args, _)| (*index, name.as_str(), args.clone()))
                    .collect::<Vec<_>>(),
                vec![
                    (0, "get_weather", serde_json::json!({"city": "Paris"})),
                    (1, "get_weather", serde_json::json!({"city": "Tokyo"})),
                ],
                "{ev:?}"
            );
        }
    }

    /// A replay that spells a schema-declared number differently is the same
    /// call, at the top level and inside an array.
    #[test]
    fn a_replayed_call_with_a_number_spelled_differently_is_still_dropped() {
        let spec = nemotron3_5();
        let tools = r#"[{"type":"function","function":{"name":"run",
            "parameters":{"type":"object","properties":{
                "timeout_s":{"type":"number"},
                "ids":{"type":"array","items":{"type":"number"}}}}}}]"#;
        let planned = crate::plan_constraints(
            &spec,
            &crate::ConstraintRequest {
                tools_json: tools,
                tool_choice: crate::ToolChoice::Auto,
                response_schema: None,
                parallel_tool_calls: true,
                reasoning_intent: crate::ReasoningIntent::Unspecified,
            },
            &crate::PromptContext {
                token_ids: &[],
                origin: crate::PromptOrigin::CertifiedTemplate,
                explicit_initial_state: Some(InitialReasoningState::Active),
            },
        )
        .expect("the tool plans");
        let first = nemotron_call("run", &[("timeout_s", "12"), ("ids", "[1, 2.50]")]);
        let again = nemotron_call("run", &[("timeout_s", "12.0"), ("ids", "[1.0, 2.5]")]);
        let response = format!("Quote:\n</think>\n{first}Done.</think>\n{again}");
        for pieces in whole_and_streamed(&response) {
            let parser = parser_for(&spec, &planned.seed).expect("the spec has a parser");
            let ev = run(parser, &pieces);
            let calls = replay_calls_of(&ev);
            assert_eq!(calls.len(), 1, "{ev:?}");
            assert_eq!(calls[0].2["timeout_s"], serde_json::json!(12), "{ev:?}");
        }
    }

    /// A replay the stream cut short is not known to be a duplicate, so it
    /// is kept, partial.
    #[test]
    fn a_truncated_replay_is_kept_partial() {
        let weather = nemotron_call("get_weather", &[("city", "Paris")]);
        let response = format!(
            "Quote:\n</think>\n{weather}Done.</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nPar"
        );
        for pieces in whole_and_streamed(&response) {
            let ev = drive(&nemotron3_5(), InitialReasoningState::Active, &pieces);
            let calls = replay_calls_of(&ev);
            assert_eq!(calls.len(), 2, "{ev:?}");
            assert_eq!(calls[1].0, 1);
            assert!(calls[1].3, "the cut call closes partial: {ev:?}");
        }
    }

    /// A `</think>` inside a parameter's value is the value's text, not a
    /// close: the call after it is kept.
    #[test]
    fn a_close_inside_a_value_does_not_start_a_replay() {
        let quoted = nemotron_call("note", &[("text", "ends with </think> here")]);
        let weather = nemotron_call("get_weather", &[("city", "Paris")]);
        let response = format!("Go.\n</think>\n{weather}{quoted}{weather}");
        for pieces in whole_and_streamed(&response) {
            let ev = drive(&nemotron3_5(), InitialReasoningState::Active, &pieces);
            assert_eq!(replay_calls_of(&ev).len(), 3, "{ev:?}");
        }
    }

    /// Qwen 3.5 shares the walker and the `</think>` close, so it drops the
    /// same replay.
    #[test]
    fn qwen3_5_drops_a_replay_after_a_second_close_too() {
        let weather = nemotron_call("get_weather", &[("city", "Paris")]);
        let response = format!("Quote:\n</think>\n\n{weather}Thus.</think>\n\n{weather}");
        for pieces in whole_and_streamed(&response) {
            let ev = drive(&qwen3_5(), InitialReasoningState::Active, &pieces);
            assert_eq!(replay_calls_of(&ev).len(), 1, "{ev:?}");
        }
    }
}
