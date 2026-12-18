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

//! The grammar fold: a validated spec + resolved request become a canonical
//! xgrammar StructuralTag `serde_json::Value` document.

use std::collections::{BTreeMap, BTreeSet};

use formatspec_wire::{
    BARE_KEY_LITERAL_FORBIDDEN, BARE_KEY_PATTERN_FORBIDDEN, BARE_KEY_TERMINAL, Gate,
    GrammarPayload, JsonWhitespace, StructuralTag, TokenId,
};
use serde_json::{Value, json};

use super::{InternalError, PlanError, RejectReason, ResolvedRequest, ToolChoiceMode, ToolSchema};
use crate::{
    envelope::{
        ChannelEnvelope, Envelope, HarmonyEnvelope, IdSpanCall, IdSpanEnvelope,
        SectionBatchEnvelope, TextCall,
    },
    plan::channel_values::{self, BareString, Split},
    reasoning::{InitialReasoningState, ReasoningMode, exit_markers},
    spec::{
        ArgumentSyntax, FormatSpec, GlmXmlDialect, JsonKeyOrder, Marker, ReasoningDef, Section,
        ValueSeam,
    },
    value::ref_index,
};

/// The StructuralTag schema version this fold targets.
const SCHEMA_VERSION: u16 = 1;

/// Bounded index run for an `IdThenSep` name suffix, keeping the grammar
/// DoS-safe without a per-request bound.
const INDEX_PATTERN: &str = "[0-9]{1,9}";

/// Keywords whose values the backend matches as literal JSON. The template
/// writes an argument equal to one sorted like any other, so every object key
/// in them sorts.
const LITERAL_KEYWORDS: [&str; 2] = ["const", "enum"];

/// Keywords whose values are annotations the grammar never reads.
const ANNOTATION_KEYWORDS: [&str; 2] = ["default", "examples"];

/// Folds a validated `spec` and `req` into the pinned [`GrammarPayload`].
pub fn grammar_for(spec: &FormatSpec, req: &ResolvedRequest) -> Result<GrammarPayload, PlanError> {
    grammar_with_envelopes(spec, req, &BTreeSet::new())
}

/// [`grammar_for`], holding each tool named in `envelopes` to its call
/// envelope alone: its name, with any JSON object as its arguments.
pub(crate) fn grammar_with_envelopes(
    spec: &FormatSpec,
    req: &ResolvedRequest,
    envelopes: &BTreeSet<String>,
) -> Result<GrammarPayload, PlanError> {
    let sorted;
    let req = match spec.json_key_order() {
        JsonKeyOrder::Declared => req,
        JsonKeyOrder::Sorted => {
            sorted = with_sorted_properties(req);
            &sorted
        }
    };
    let (format, gate) = fold_format(spec, req, envelopes)?;
    let document = json!({ "type": "structural_tag", "format": format });
    Ok(GrammarPayload::Xgrammar {
        schema_version: SCHEMA_VERSION,
        tag: StructuralTag::from_value(&document),
        gate,
    })
}

fn fold_format(
    spec: &FormatSpec,
    req: &ResolvedRequest,
    envelopes: &BTreeSet<String>,
) -> Result<(Value, Gate), PlanError> {
    if let Envelope::Harmony(harmony) = spec.envelope() {
        return fold_harmony(spec, harmony, req, envelopes);
    }
    let mut frame = call_frame(spec, req, envelopes)?;
    if req.unconstrained_calls {
        frame.admit_unconstrained_call(spec);
    }
    let forced = req.response_schema.is_some() || call_is_mandatory(req);
    let open_reasoning = forced
        .then(|| open_reasoning_body(spec, req, &frame))
        .flatten();
    let folds_open_reasoning = open_reasoning.is_some();
    let thinking = forced.then(|| reasoning_message(spec, req)).flatten();
    let prefix_requires_immediate = thinking.is_some() || folds_open_reasoning;
    let mut gate = suspend_gate(spec, req);
    if folds_open_reasoning {
        gate.suspend_until.clear();
    }
    if !req.offers_calls() && req.response_schema.is_none() {
        return Err(InternalError::RenderFailed(
            "no tools and no response_format schema".to_string(),
        )
        .into());
    }
    // A frame with leads starts a forced call at the lead, not at
    // `begin`. A trigger at `begin` would mask the opener and the
    // echoed name before it.
    let opening = if call_is_mandatory(req)
        && (prefix_requires_immediate
            || !frame.leads.is_empty()
            || matches!(frame.shape, FrameShape::Channel { .. }))
    {
        CallOpening::Immediate
    } else {
        CallOpening::Triggered
    };
    if req.response_schema.is_none() && !call_is_mandatory(req) {
        gate.trigger = envelope_openings(&frame)
            .into_iter()
            .map(Marker::token_id)
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default();
    }
    let opener = message_opener(spec);
    // The turn after any reasoning. Under a message opener, the message
    // before a call ends with the opener, so a call's grammar is the same
    // whichever message precedes it and each tool's schema is not repeated
    // per predecessor.
    let answer = {
        let schema = req
            .response_schema
            .as_ref()
            .map(|schema| answer_message(spec, response_schema_node(schema)));
        match schema {
            Some(schema) if !req.offers_calls() => schema,
            // Triggering beside a schema would leave the trigger's free region
            // as the loosest branch of the alternation.
            Some(schema) => alternation(vec![
                fold_envelope(&frame, req, CallOpening::Immediate, opener),
                schema,
            ]),
            None => {
                let envelope = fold_envelope(&frame, req, opening, opener);
                match (opening, text_preamble(spec, req)) {
                    (CallOpening::Immediate, Some(preamble)) => {
                        sequence(vec![optional(opened(preamble, opener)), envelope])
                    }
                    _ => envelope,
                }
            }
        }
    };
    let terminator = if !req.offers_calls() {
        None
    } else {
        terminator_alt(spec)
    };
    let prologue = thinking
        .map(|message| optional(opened(message, opener)))
        .or_else(|| open_reasoning.map(|rest| opened(rest, opener)))
        .or_else(|| reasoning_prologue(spec, req));
    let body = with_affixes(prologue, answer, terminator);
    if !req.offers_calls() {
        return Ok((body, gate));
    }
    let body = match active_plain_reasoning_exit(spec, req, &frame) {
        Some(early_exit) => alternation(vec![body, early_exit]),
        None => body,
    };
    Ok((body, gate))
}

fn call_is_mandatory(req: &ResolvedRequest) -> bool {
    matches!(
        req.tool_choice,
        ToolChoiceMode::Required | ToolChoiceMode::Named
    )
}

fn envelope_openings<'f>(frame: &'f CallFrame<'_>) -> Vec<&'f Marker> {
    match &frame.shape {
        FrameShape::Calls {
            section: Some(section),
            begin,
            per_call_close: true,
            ..
        } => vec![&section.begin, *begin],
        FrameShape::Calls { section, begin, .. } => {
            vec![section.map_or(*begin, |section| &section.begin)]
        }
        FrameShape::Batch { ns, .. } => vec![ns],
        // The begin id also opens the reasoning message, so a channelled
        // grammar starts at the reasoning close's suspend instead.
        FrameShape::Channel { .. } => Vec::new(),
        FrameShape::AttrCalls { begin, .. } => vec![begin],
    }
}

/// One section per turn holding every invoke, opened by the namespace that
/// also triggers it: `ns begin ws INVOKE+ ns end`.
fn fold_batch(
    frame: &CallFrame<'_>,
    req: &ResolvedRequest,
    opening: CallOpening,
    (ns, begin, open_ws, end): (&Marker, &Marker, u8, &Marker),
) -> Value {
    let invokes = frame.bodies.iter().cloned().map(sequence).collect();
    let run = plus_or_one(alternation(invokes), req.allow_multiple);
    let section_tag = tag(
        tag_boundary(ns),
        sequence(vec![
            marker_node(begin),
            bounded_whitespace(open_ws),
            run,
            marker_node(ns),
        ]),
        tag_boundary(end),
    );
    match opening {
        CallOpening::Triggered => triggered_tags(
            &[ns],
            vec![section_tag],
            call_is_mandatory(req),
            true,
            frame.content_excludes,
        ),
        CallOpening::Immediate => section_tag,
    }
}

/// Whether a plain-ID reasoning close is enforced as decoded text rather
/// than gated on its token id. A section batch opens its calls on the
/// namespace's decoded text, which the tokenizer can spell as ordinary bytes,
/// so the reasoning boundary in front of it cannot be found by id either. A
/// spec that opens calls on a token keeps the id gate even for a token the
/// vocabulary does not mark special.
fn closes_reasoning_by_text(spec: &FormatSpec) -> bool {
    matches!(spec.envelope(), Envelope::SectionBatch(_))
        && spec
            .reasoning()
            .is_some_and(|reasoning| reasoning.close.literal().is_some())
}

/// One text calls block per turn holding every invoke, opened by the block's
/// own `begin` spelling: `begin ws INVOKE+ ws end`, whole invokes with no
/// per-call markers (the V4.1 DSML shape).
///
/// The invoke bodies each already end in the block's seam, so the run needs
/// no separator of its own — the same convention `fold_batch`'s bodies follow.
fn fold_attr_calls(
    frame: &CallFrame<'_>,
    req: &ResolvedRequest,
    opening: CallOpening,
    (begin, ws, end): (&Marker, u8, &Marker),
) -> Value {
    let invokes = frame.bodies.iter().cloned().map(sequence).collect();
    let run = plus_or_one(alternation(invokes), req.allow_multiple);
    let block = tag(
        tag_boundary(begin),
        sequence(vec![bounded_whitespace(ws), run, bounded_whitespace(ws)]),
        tag_boundary(end),
    );
    match opening {
        CallOpening::Triggered => triggered_tags(
            &[begin],
            vec![block],
            call_is_mandatory(req),
            true,
            frame.content_excludes,
        ),
        CallOpening::Immediate => block,
    }
}

/// Id-delivered reasoning close as a gate; a text close is [`reasoning_prologue`].
fn suspend_gate(spec: &FormatSpec, req: &ResolvedRequest) -> Gate {
    let close = spec
        .reasoning()
        .filter(|_| {
            // A channelled template's generation prompt always ends inside
            // the assistant header, whatever the reasoning setting.
            req.reasoning.initial_state == InitialReasoningState::Active
                || matches!(spec.envelope(), Envelope::Channel(_))
        })
        .filter(|_| !closes_reasoning_by_text(spec))
        .and_then(|r| r.close.token_id());
    Gate {
        suspend_until: close.into_iter().collect(),
        trigger: Vec::new(),
    }
}

/// Returns the grammar of a reasoning message for a fresh turn. The caller
/// makes it optional.
///
/// A suspend gate needs an already-open channel, so it cannot cover this state.
fn reasoning_message(spec: &FormatSpec, req: &ResolvedRequest) -> Option<Value> {
    let reasoning = spec.reasoning()?;
    if req.reasoning.mode == ReasoningMode::Off
        || req.reasoning.initial_state == InitialReasoningState::Active
    {
        return None;
    }
    let open = reasoning.open.token_id()?;
    let close = reasoning.close.token_id()?;
    let mut body = Vec::new();
    if !reasoning.strip_prefix.is_empty() {
        body.push(const_string(&reasoning.strip_prefix));
    }
    // Parser exits can arrive as either tokens or text independently of the
    // reasoning delimiters' delivery. Exclude the same complete boundary set.
    body.push(any_text(&region_excludes(
        spec,
        reasoning,
        req.parse_tool_calls,
    )));
    Some(tag(token(open.get()), sequence(body), token(close.get())))
}

/// Returns the rest of a reasoning message that the prompt left open, for a
/// forced grammar to begin with.
///
/// The forced grammar is enforced from the first token: the parser can leave
/// reasoning at a call marker or a terminator before a suspended grammar would
/// resume, which lets a call bypass the schema. The body excludes every such
/// exit and requires the reasoning close before the forced call or response.
fn open_reasoning_body(
    spec: &FormatSpec,
    req: &ResolvedRequest,
    frame: &CallFrame<'_>,
) -> Option<Value> {
    let reasoning = spec.reasoning()?;
    if req.reasoning.initial_state != InitialReasoningState::Active
        || closes_reasoning_by_text(spec)
        || matches!(frame.shape, FrameShape::Channel { .. })
    {
        return None;
    }
    let close = reasoning.close.token_id()?;
    Some(sequence(vec![
        any_text(&region_excludes(spec, reasoning, req.parse_tool_calls)),
        token(close.get()),
    ]))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CallOpening {
    Triggered,
    Immediate,
}

struct CallFrame<'a> {
    shape: FrameShape<'a>,
    /// One element run per tool, spliced between the shape's markers.
    bodies: Vec<Vec<Value>>,
    /// Channel-only: the message-form branch per tool, folded into the forced
    /// grammar's alternation. Empty for the other shapes.
    messages: Vec<Value>,
    /// The bare name each tool's call writes before its `begin`, in the order
    /// of `bodies`. Empty if no tool writes anything there. Only a forced call
    /// constrains leads. A triggered call does not constrain that text, so
    /// leads hold no trigger.
    leads: Vec<Value>,
    /// Strings forbidden in the content a triggered frame lets the model write
    /// beside its calls; an immediate frame has no such content.
    content_excludes: &'a [String],
}

impl CallFrame<'_> {
    /// Admits a call no grammar holds: any text within the shape's markers, its
    /// name included.
    fn admit_unconstrained_call(&mut self, spec: &FormatSpec) {
        let body = match &self.shape {
            FrameShape::Calls { begin, end, .. } | FrameShape::AttrCalls { begin, end, .. } => {
                any_text(&[begin.spelling(), end.spelling()])
            }
            // Every tag of an invoke, its arguments' too, opens on the
            // namespace.
            FrameShape::Batch { ns, .. } => plus_or_one(
                sequence(vec![marker_node(ns), any_text(&[ns.spelling()])]),
                true,
            ),
            // The turn's tools are all unconstrained, so the section is the
            // only body.
            FrameShape::Channel { channel } => tag(
                json!(channel.section_begin),
                any_text(&[&channel.section_end]),
                json!(channel.section_end),
            ),
        };
        self.bodies = vec![vec![body]];
        if let (Envelope::IdSpan(id_span), FrameShape::Calls { begin, .. }) =
            (spec.envelope(), &self.shape)
            && echoes_names(&id_span.call)
        {
            self.leads = vec![any_text(&[begin.spelling()])];
        }
    }
}

enum FrameShape<'a> {
    /// `begin BODY end` per call, optionally wrapped in one section pair.
    Calls {
        section: Option<&'a Section>,
        begin: &'a Marker,
        end: &'a Marker,
        /// Whether `end` closes each call by itself. Where it is also the turn
        /// terminator it cannot: the model stops at it, so the run of calls
        /// shares one trailing end marker and each later call is delimited by
        /// its own begin instead.
        per_call_close: bool,
    },
    /// `ns begin ws INVOKE+ ns end`: one section per turn whose calls are
    /// whole invokes. The namespace opens it, so it is also the trigger.
    Batch {
        ns: Marker,
        begin: &'a Marker,
        open_ws: u8,
        end: &'a Marker,
    },
    /// `header_prefix NAME begin INVOKE end`: one channel per call, the
    /// recipient in authored text and the body one invoke. `atem` names the
    /// namespace the tags of the ATEM body lead with.
    Channel { channel: &'a ChannelEnvelope },
    /// `begin ws INVOKE+ end`: one calls block per turn whose calls are
    /// whole invokes with no per-call markers. `ws` is the seam the fold
    /// renders between the block open, each invoke, and the block close.
    AttrCalls {
        begin: &'a Marker,
        ws: u8,
        end: &'a Marker,
    },
}

fn call_frame<'a>(
    spec: &'a FormatSpec,
    req: &ResolvedRequest,
    envelopes: &BTreeSet<String>,
) -> Result<CallFrame<'a>, PlanError> {
    let ws = spec.json_whitespace();
    let content_excludes = spec.content_in_tool_turn_excludes();
    match spec.envelope() {
        Envelope::IdSpan(id_span) => {
            let style = id_span_style(spec, id_span)?;
            let (begin, end) = call_markers(&id_span.call);
            let leads = echoed_name_leads(&id_span.call, req);
            // The echoed name is written before each call's begin marker, so a
            // run that only the next begin can delimit would need the lead of
            // the call after it inside the call before it. No shipped document
            // pairs the two shapes, and a frame this build cannot express is
            // refused rather than folded into a grammar the model's own output
            // does not match.
            if !id_span.per_call_close && !leads.is_empty() {
                return Err(RejectReason::UnsupportedLayout.into());
            }
            // A run whose end marker is the turn terminator shares one
            // trailing end marker, so the first call has no begin of its own
            // to write: the tag around the run opens it. A section takes that
            // tag's boundary instead and would leave the first call
            // begin-less, admitting `[S]name…` where the model writes
            // `[S][BEGIN]name…`. Refused for the same reason as the lead
            // above; no shipped document pairs the two shapes.
            if id_span.section.is_some() && !id_span.per_call_close {
                return Err(RejectReason::UnsupportedLayout.into());
            }
            Ok(CallFrame {
                shape: FrameShape::Calls {
                    section: id_span.section.as_ref(),
                    begin,
                    end,
                    per_call_close: id_span.per_call_close,
                },
                bodies: req
                    .tools
                    .iter()
                    .map(|tool| {
                        call_body(
                            &id_span.call,
                            tool,
                            arguments_node(tool, style, ws, envelopes),
                        )
                    })
                    .collect(),
                messages: Vec::new(),
                leads,
                content_excludes,
            })
        }
        Envelope::TextIncremental(text) if matches!(text.call, TextCall::FunctionTag { .. }) => {
            let TextCall::FunctionTag {
                begin,
                ws: seam_ws,
                open_prefix,
                name,
                open_suffix,
                close,
                end,
            } = &text.call
            else {
                return Err(RejectReason::UnsupportedLayout.into());
            };
            if text.section.is_some() || !text.drop_markers.is_empty() {
                return Err(RejectReason::UnsupportedLayout.into());
            }
            let style = text_style(spec)?;
            Ok(CallFrame {
                shape: FrameShape::Calls {
                    section: text.section.as_ref(),
                    begin,
                    end,
                    // A text frame's end marker closes each call: it is not
                    // the turn terminator the model stops at.
                    per_call_close: true,
                },
                bodies: req
                    .tools
                    .iter()
                    .map(|tool| {
                        vec![
                            bounded_whitespace(*seam_ws),
                            const_string(&format!(
                                "{open_prefix}{}{open_suffix}",
                                name.render(&tool.name)
                            )),
                            bounded_whitespace(*seam_ws),
                            arguments_node(tool, style, ws, envelopes),
                            const_string(close),
                            bounded_whitespace(*seam_ws),
                        ]
                    })
                    .collect(),
                messages: Vec::new(),
                leads: Vec::new(),
                content_excludes,
            })
        }
        Envelope::TextIncremental(text) if matches!(text.call, TextCall::AttrInvoke { .. }) => {
            let TextCall::AttrInvoke {
                begin,
                ws: seam_ws,
                invoke_prefix,
                name,
                invoke_suffix,
                invoke_close,
                param_prefix,
                param_type,
                param_suffix,
                param_close,
                end,
            } = &text.call
            else {
                unreachable!("guarded by the match arm's pattern");
            };
            // The calls block is the only wrapper this shape has, so an
            // explicit `section` would double-frame it — the parser refuses
            // the same document, and the fold must not fold a grammar the
            // parser refuses.
            if text.section.is_some() || !text.drop_markers.is_empty() {
                return Err(RejectReason::UnsupportedLayout.into());
            }
            // Each invoke is one alternation member with no per-call
            // markers, so the shape owns the block boundaries and the
            // bodies hold whole invokes.
            let style = dsml_style(param_prefix, param_type, param_suffix, param_close)?;
            let bodies = req
                .tools
                .iter()
                .map(|tool| {
                    vec![
                        const_string(&format!(
                            "{}{}{}",
                            invoke_prefix,
                            name.render(&tool.name),
                            invoke_suffix
                        )),
                        bounded_whitespace(*seam_ws),
                        arguments_node(tool, style, ws, envelopes),
                        const_string(invoke_close),
                        bounded_whitespace(*seam_ws),
                    ]
                })
                .collect();
            Ok(CallFrame {
                shape: FrameShape::AttrCalls {
                    begin,
                    ws: *seam_ws,
                    end,
                },
                bodies,
                messages: Vec::new(),
                leads: Vec::new(),
                content_excludes,
            })
        }
        Envelope::TextIncremental(text) if matches!(text.call, TextCall::JsonObject { .. }) => {
            let TextCall::JsonObject {
                begin,
                ws: seam_ws,
                end,
                name_key,
                args_key,
            } = &text.call
            else {
                unreachable!("guarded by the match arm's pattern");
            };
            if text.section.is_some() || !text.drop_markers.is_empty() {
                return Err(RejectReason::UnsupportedLayout.into());
            }
            if !matches!(spec.argument_syntax(), ArgumentSyntax::Json) {
                return Err(RejectReason::UnsupportedLayout.into());
            }
            // One JSON object per call, framed by literal delimiters the way
            // `call_body` frames an id-span `json_frame`: the name and the
            // arguments member's key are const strings, and the arguments are
            // their own `json_schema` node, so a tool schema's local
            // references — `#/$defs/...`, a recursive `#` — resolve against
            // the arguments schema itself, not the frame around it. A tool the
            // policy leaves non-strict keeps its envelope alone: any JSON
            // object as its arguments.
            //
            // The frame's own separators follow the document's
            // `json_whitespace`, and the template writes the object on its own
            // line: `<tool_call>\n{...}\n</tool_call>`, so each marker takes a
            // bounded seam rather than forcing the compact spelling the
            // checkpoint never writes.
            let quoted = |text: &str| serde_json::to_string(text).expect("a string serializes");
            let (item_sep, kv_sep) = ws.separators();
            let bodies = req
                .tools
                .iter()
                .map(|tool| {
                    vec![
                        bounded_whitespace(*seam_ws),
                        const_string(&format!(
                            "{{{}{kv_sep}{}{item_sep}{}{kv_sep}",
                            quoted(name_key),
                            quoted(&tool.name),
                            quoted(args_key)
                        )),
                        arguments_node(tool, StyleEncoding::Json, ws, envelopes),
                        const_string("}"),
                        bounded_whitespace(*seam_ws),
                    ]
                })
                .collect();
            Ok(CallFrame {
                shape: FrameShape::Calls {
                    section: text.section.as_ref(),
                    begin,
                    end,
                    // A text frame's end marker closes each call: it is not
                    // the turn terminator the model stops at.
                    per_call_close: true,
                },
                bodies,
                messages: Vec::new(),
                leads: Vec::new(),
                content_excludes,
            })
        }
        // A text-incremental shape the arms above do not fold
        // (`BareThenSep`): no grammar can state it.
        Envelope::TextIncremental(_) => Err(RejectReason::UnsupportedLayout.into()),
        Envelope::SectionBatch(batch) => Ok(section_batch_frame(
            batch,
            req,
            ws,
            envelopes,
            content_excludes,
        )),
        Envelope::Channel(channel) => {
            Ok(channel_frame(channel, req, ws, envelopes, content_excludes))
        }
        // A Harmony turn is a run of whole messages, folded by `fold_harmony`.
        Envelope::Harmony(_) => {
            Err(InternalError::RenderFailed("a Harmony turn has no call frame".to_string()).into())
        }
    }
}

/// Muse's ATEM body: one invoke per tool, every tag led by the namespace, as
/// the checkpoint's chat template renders a call in history. Each declared
/// parameter is a tag holding its value schema's spelling, in declared order,
/// required ones mandatory; an object not closed by `additionalProperties:
/// false` also takes further named tags, as many as its spelled property
/// count allows. A tool in `envelopes` keeps the
/// model builtin's grammar: parameter names, free values; a closed object
/// with no declared property takes no tag.
fn channel_invoke_body(
    tool: &ToolSchema,
    channel: &ChannelEnvelope,
    ws: JsonWhitespace,
    envelopes: &BTreeSet<String>,
) -> Vec<Value> {
    let ns = &channel.ns_text;
    let call = &channel.call;
    let mut invoke = vec![const_string(&format!(
        "{ns}{}{}{}",
        call.invoke_prefix,
        call.name.render(&tool.name),
        call.invoke_suffix
    ))];
    let root = tool.parameters.clone().unwrap_or_else(|| json!({}));
    let properties = root
        .get("properties")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let closed = root
        .get("additionalProperties")
        .is_some_and(|more| more == &json!(false));
    // The close spells the namespace behind its slash: `</atem:parameter>`.
    let close = format!("</{}parameter>", ns.trim_start_matches('<'));
    let index = ref_index(&root);
    let value = |schema: Option<&Value>| match schema {
        Some(schema) if !envelopes.contains(&tool.name) => {
            channel_value(schema, &root, &index, &[&close], ws)
        }
        _ => any_text(&[&close]),
    };
    let named = |key: &str, schema: Option<&Value>| {
        tag(
            json!(format!("{ns}parameter name=\"{key}\">")),
            value(schema),
            json!(close),
        )
    };
    if envelopes.contains(&tool.name) {
        if closed && !properties.is_empty() {
            let tags = properties.keys().map(|key| named(key, None)).collect();
            invoke.push(star(sequence(vec![
                alternation(tags),
                bounded_whitespace(1),
            ])));
            invoke.push(const_string(&call.invoke_close));
            return invoke;
        }
    } else {
        let required: BTreeSet<&str> = root
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        for (key, schema) in &properties {
            let member = sequence(vec![named(key, Some(schema)), bounded_whitespace(1)]);
            invoke.push(if required.contains(key.as_str()) {
                member
            } else {
                optional(member)
            });
        }
    }
    let extras = if envelopes.contains(&tool.name) {
        Some((0, closed.then_some(0)))
    } else {
        channel_values::extra_count(&root)
    };
    let (min_extras, max_extras) = extras.unwrap_or((0, closed.then_some(0)));
    if max_extras != Some(0) {
        // A declared name is read only through its own tag, as the compiler's
        // additional-key pattern excludes declared keys.
        let declared: Vec<&str> = if envelopes.contains(&tool.name) {
            Vec::new()
        } else {
            properties.keys().map(String::as_str).collect()
        };
        let more = root.get("additionalProperties").filter(|v| v.is_object());
        let extra = sequence(vec![
            tag(
                json!(format!("{ns}parameter name=\"")),
                sequence(vec![
                    regex(&name_excluding(&declared)),
                    const_string("\">"),
                    value(more),
                ]),
                json!(close),
            ),
            bounded_whitespace(1),
        ]);
        invoke.extend(std::iter::repeat_n(extra.clone(), min_extras));
        match max_extras {
            Some(max) => {
                invoke.extend(std::iter::repeat_n(optional(extra), max - min_extras));
            }
            None => invoke.push(star(extra)),
        }
    }
    invoke.push(const_string(&call.invoke_close));
    invoke
}

/// The longest recipient, in characters, a Harmony call may name: one the
/// walker still reads, since a character spells at most four bytes.
// TODO(MXTOOLS-959): this cuts an ASCII recipient of 129 to 512 bytes the
// walker and vLLM both read. Bound it in bytes if a harness names a tool that
// long.
const HARMONY_RECIPIENT_CHARS: usize = channel_values::HARMONY_MAX_RECIPIENT_BYTES / 4;

/// The most name characters, as trie nodes, an unoffered recipient may
/// exclude. The compiler counts about thirteen expressions per node and
/// refuses a grammar past 100000, so this keeps the recipient to about half
/// of that, leaving the rest to the offered tools' own calls. Bounded so, the
/// recipient costs a fixed amount and draws on no request budget.
// TODO(MXTOOLS-959): past this an automatic turn cannot call an unoffered
// tool, unlike vLLM's. Count the compiler's expressions rather than trie
// nodes if requests with that many distinct tool names show up.
const HARMONY_RECIPIENT_NODES: usize = 4096;

/// A parameter name, `[^"<>]+`, that is none of `names`.
fn name_excluding(names: &[&str]) -> String {
    name_outside(names, r#""<>"#)
}

/// A Harmony parameter name, `[^"|]+`, that is none of `names`. The walker
/// reads a name to the suffix's quote, and vLLM's `beam` grammar spells one
/// as `[^"]+`; a `|` stays out because every call close holds one, and the
/// walker ends the call at a close wherever it falls, a name included.
fn harmony_name_excluding(names: &[&str]) -> String {
    let spellable = spellable(names, |c| matches!(c, '"' | '|'));
    name_outside(&spellable, r#""|"#)
}

/// A Harmony recipient, `[^\s<]+` as the walker reads one and no longer than
/// it reads, that is none of `names`: a strict prefix of one, or a start that
/// leaves them all and then a rest. The compiler unrolls a bounded repeat, so
/// one rest serves every start, bounded by what the longest start leaves: a
/// name that leaves `names` sooner stops sooner, never short of the bound
/// less the longest of them. `None` when `names` hold more than
/// [`HARMONY_RECIPIENT_NODES`] to exclude.
fn tool_name_excluding(names: &[&str]) -> Option<Value> {
    // The compiler's `\s` is ECMAScript's, which leaves out the U+0085 the
    // walker's `char::is_whitespace` ends a name at.
    const FORBIDDEN: &str = r"\s\u0085<";
    let max = HARMONY_RECIPIENT_CHARS;
    // A name past the bound is no recipient to exclude.
    let names: Vec<&str> = spellable(names, |c| c.is_whitespace() || c == '<')
        .into_iter()
        .filter(|name| name.chars().count() <= max)
        .collect();
    let trie = NameTrie::of(&names);
    if trie.size() > HARMONY_RECIPIENT_NODES {
        return None;
    }
    let start = trie
        .leaving(0, FORBIDDEN, max)
        .expect("a first character is short enough");
    let mut start = vec![regex(&start)];
    let rest = max - (trie.height() + 1).min(max);
    if rest > 0 {
        start.push(regex(&format!("[^{FORBIDDEN}]{{0,{rest}}}")));
    }
    let mut recipients = vec![sequence(start)];
    if let Some(prefixes) = trie.prefixes(true) {
        recipients.push(regex(&prefixes));
    }
    Some(alternation(recipients))
}

/// The `names` that hold no `forbidden` character. The pattern cannot spell
/// another anyway, and walking one would let it spell that character after
/// all, a call close's `|` among them.
fn spellable<'a>(names: &[&'a str], forbidden: impl Fn(char) -> bool) -> Vec<&'a str> {
    names
        .iter()
        .copied()
        .filter(|name| !name.contains(&forbidden))
        .collect()
}

/// A name of characters outside the class body `forbidden` that is none of
/// `names`.
fn name_outside(names: &[&str], forbidden: &str) -> String {
    if names.is_empty() {
        return format!("[^{forbidden}]+");
    }
    NameTrie::of(names).outside(true, forbidden)
}

/// The names a name pattern excludes, a character to an edge.
#[derive(Default)]
struct NameTrie {
    terminal: bool,
    children: BTreeMap<char, NameTrie>,
}

impl NameTrie {
    fn of(names: &[&str]) -> Self {
        let mut root = Self::default();
        for name in names {
            let mut node = &mut root;
            for c in name.chars() {
                node = node.children.entry(c).or_default();
            }
            node.terminal = true;
        }
        root
    }

    /// The nodes below this one.
    fn size(&self) -> usize {
        self.children.values().map(|child| child.size() + 1).sum()
    }

    /// The characters in the longest name.
    fn height(&self) -> usize {
        self.children
            .values()
            .map(|child| child.height() + 1)
            .max()
            .unwrap_or(0)
    }

    /// A character outside `forbidden` that continues no name from here.
    fn leaving_class(&self, forbidden: &str) -> String {
        let taken: String = self.children.keys().map(|c| class_char(*c)).collect();
        format!("[^{forbidden}{taken}]")
    }

    /// The rest of a name from here that is none of the names.
    fn outside(&self, root: bool, forbidden: &str) -> String {
        let mut branches = Vec::new();
        if !self.terminal && !root {
            branches.push(String::new());
        }
        branches.push(format!("{}[^{forbidden}]*", self.leaving_class(forbidden)));
        for (c, child) in &self.children {
            branches.push(format!(
                "{}({})",
                literal_char(*c),
                child.outside(false, forbidden)
            ));
        }
        branches.join("|")
    }

    /// The rest from here, `depth` characters in, of a start no longer than
    /// `max` whose last character leaves every name.
    fn leaving(&self, depth: usize, forbidden: &str, max: usize) -> Option<String> {
        if depth >= max {
            return None;
        }
        let mut branches = vec![self.leaving_class(forbidden)];
        for (c, child) in &self.children {
            if let Some(rest) = child.leaving(depth + 1, forbidden, max) {
                branches.push(format!("{}({rest})", literal_char(*c)));
            }
        }
        Some(branches.join("|"))
    }

    /// The rest from here of a strict prefix of a name; `None` when no
    /// prefix goes on from here.
    fn prefixes(&self, root: bool) -> Option<String> {
        let mut branches = Vec::new();
        if !self.terminal && !root {
            branches.push(String::new());
        }
        for (c, child) in &self.children {
            if let Some(rest) = child.prefixes(false) {
                let c = literal_char(*c);
                branches.push(if rest.is_empty() {
                    c
                } else {
                    format!("{c}({rest})")
                });
            }
        }
        (!branches.is_empty()).then(|| branches.join("|"))
    }
}

fn class_char(c: char) -> String {
    if matches!(c, '\\' | ']' | '[' | '^' | '-') {
        format!("\\{c}")
    } else {
        c.to_string()
    }
}

fn literal_char(c: char) -> String {
    if "\\.^$|?*+()[]{}/".contains(c) {
        format!("\\{c}")
    } else {
        c.to_string()
    }
}

/// One top-level value: bare text for the part of its schema a string
/// satisfies, a `json_schema` node for the rest, as the template writes them.
/// Bare text holds none of `excludes`, the strings that end the value.
fn channel_value(
    schema: &Value,
    root: &Value,
    index: &BTreeMap<String, Value>,
    excludes: &[&str],
    ws: JsonWhitespace,
) -> Value {
    let Split { bare, json } = channel_values::split(schema, index);
    let bare = bare.map(|bare| match bare {
        BareString::Any => any_text(excludes),
        BareString::Literals(literals) => alternation(
            literals
                .iter()
                .map(|literal| const_string(literal))
                .collect(),
        ),
    });
    let json = json.map(|json| {
        json_schema_node(
            Some(&channel_values::with_definitions(json, root)),
            StyleEncoding::Json,
            ws,
            Root::Any,
        )
    });
    match (bare, json) {
        (Some(bare), Some(json)) => alternation(vec![bare, json]),
        (Some(one), None) | (None, Some(one)) => one,
        (None, None) => any_text(excludes),
    }
}

/// [`channel_value`] for a Harmony value, less a JSON part no value can be
/// spelled in: the split leaves an `enum` it emptied of strings, or a string
/// `const` beside the other types, which the compiler refuses, and the
/// grammar fails as a whole for one value the template writes bare.
fn harmony_value(
    schema: &Value,
    root: &Value,
    index: &BTreeMap<String, Value>,
    excludes: &[&str],
    ws: JsonWhitespace,
) -> Value {
    let Split { bare, json } = channel_values::split(schema, index);
    let bare = bare.map(|bare| match bare {
        BareString::Any => any_text(excludes),
        BareString::Literals(literals) => alternation(
            literals
                .iter()
                .map(|literal| const_string(literal))
                .collect(),
        ),
    });
    let json = json.and_then(channel_values::spellable_json).map(|json| {
        json_schema_node(
            Some(&channel_values::with_definitions(json, root)),
            StyleEncoding::Json,
            ws,
            Root::Any,
        )
    });
    match (bare, json) {
        (Some(bare), Some(json)) => alternation(vec![bare, json]),
        (Some(one), None) | (None, Some(one)) => one,
        (None, None) => any_text(excludes),
    }
}

/// One channel per call: `header_prefix NAME begin INVOKE end`, optionally
/// repeated for parallel calls. The `header_prefix` string, the begin id and
/// the id closed by the end marker are all authored bytes the fold spells as
/// `const_string` / `token` nodes, matching the model builtin's `messages` alternation.
fn channel_frame<'a>(
    channel: &'a ChannelEnvelope,
    req: &ResolvedRequest,
    ws: JsonWhitespace,
    envelopes: &BTreeSet<String>,
    content_excludes: &'a [String],
) -> CallFrame<'a> {
    // The bare section shape both openings share: one section per turn
    // holding every invoke, the model builtin's `_section`.
    let invoke = |tool: &ToolSchema| sequence(channel_invoke_body(tool, channel, ws, envelopes));
    let section_of = |tools: &[&ToolSchema]| {
        let invokes = tools.iter().map(|tool| invoke(tool)).collect();
        tag(
            json!(channel.section_begin.clone()),
            sequence(vec![
                bounded_whitespace(1),
                plus_or_one(alternation(invokes), true),
            ]),
            json!(channel.section_end.clone()),
        )
    };
    // A forced grammar also admits the full message form: `<|start|>` then
    // the role word and header, then the begin id and a section naming one
    // tool, the model builtin's `messages` alternation.
    let message = |tool: &ToolSchema| {
        sequence(vec![
            marker_node(&channel.message_start),
            const_string(&format!(
                "{}{}{}",
                channel.message_role,
                channel.header_prefix,
                channel.name.render(&tool.name)
            )),
            marker_node(&channel.begin),
            section_of(&[tool]),
        ])
    };
    let all: Vec<&ToolSchema> = req.tools.iter().collect();
    CallFrame {
        shape: FrameShape::Channel { channel },
        bodies: vec![vec![section_of(&all)]],
        // The message forms, one per tool, only a forced grammar folds.
        // (Stored outside `bodies` because `fold_envelope` treats every body
        // as a repeatable call; the messages alternation is an alternative to
        // the section, not another repetition of it.)
        messages: req.tools.iter().map(message).collect(),
        leads: Vec::new(),
        content_excludes,
    }
}

fn star(content: Value) -> Value {
    json!({ "type": "star", "content": content })
}

/// The channel grammar, which starts once the reasoning close's suspend gate
/// flips, as the model's runtime holds its thinking region: the model reasons
/// freely and the matcher starts at the token after `<|eom|>`. A forced call is
/// the model builtin's OrFormat, each tool's full message form alternated with
/// the bare section. An `auto` turn stays free until the model opens the
/// section, and is free again after it closes; the patched compiler masks a
/// special id wherever no token node names it, so the free run names the
/// channel's framing ids.
fn fold_channel(
    frame: &CallFrame<'_>,
    channel: &ChannelEnvelope,
    req: &ResolvedRequest,
    opening: CallOpening,
) -> Value {
    let section = frame
        .bodies
        .first()
        .and_then(|body| body.first().cloned())
        .expect("a channel frame carries its section body");
    if opening == CallOpening::Immediate {
        let mut branches = frame.messages.clone();
        branches.push(section);
        return alternation(branches);
    }
    let text = any_text(&[&channel.section_begin]);
    let framing = alternation(
        [&channel.message_start, &channel.begin, &channel.end]
            .into_iter()
            .map(marker_node)
            .collect(),
    );
    let free = sequence(vec![text.clone(), star(sequence(vec![framing, text]))]);
    let call = sequence(vec![section, free.clone()]);
    sequence(vec![
        free,
        if req.allow_multiple {
            star(call)
        } else {
            optional(call)
        },
    ])
}

/// What the template writes between two parameters of a Harmony call. The
/// walker reads a parameter wherever its prefix starts, so the newline is
/// optional; a longer run would let a model that skipped a parameter's prefix
/// write whitespace until `max_tokens`.
const HARMONY_PARAMETER_SEPARATOR: &str = r"\n?";

/// A Harmony turn from the message start the template's generation prompt
/// ends at: the reasoning message, then either the answer or a run of call
/// messages, the turn vLLM's always-on Beam grammar holds. Every boundary is
/// text, so the grammar holds the output from its first token and nothing
/// gates it. With no tool to call, which the planner asks for when a request
/// declares tools under `tool_choice: none`, the turn answers.
///
/// The last call and the answer end where the output does: the closes that
/// end them there (`<|call|>`, `<|return|>`) are the model's stop ids, and
/// the grammar names no terminator. A stop id the grammar does not name stays
/// one, which the matcher admits only where the grammar is complete and never
/// as text; named, it would be a grammar token that reasoning, a value or a
/// JSON string could spell, and the engine would stop there.
fn fold_harmony(
    spec: &FormatSpec,
    harmony: &HarmonyEnvelope,
    req: &ResolvedRequest,
    envelopes: &BTreeSet<String>,
) -> Result<(Value, Gate), PlanError> {
    let answer = sequence(vec![
        const_string(&harmony.answer_open),
        match &req.response_schema {
            Some(schema) => response_schema_node(schema),
            None => any_text(&strs(&harmony.answer_closes)),
        },
    ]);
    let body = if !req.offers_calls() || req.tool_choice == ToolChoiceMode::None {
        answer
    } else {
        let calls = harmony_calls(
            harmony,
            req,
            spec.json_whitespace(),
            envelopes,
            // An unconstrained call is a call to any recipient.
            !call_is_mandatory(req) || req.unconstrained_calls,
        );
        if call_is_mandatory(req) {
            calls
        } else {
            alternation(vec![calls, answer])
        }
    };
    let body = with_affixes(harmony_reasoning(harmony, req), body, None);
    Ok((body, Gate::default()))
}

/// The reasoning message the turn opens with. The template writes one into
/// every assistant turn and has no switch to leave it out, so reasoning off
/// makes it optional rather than forbidden; on, it is required. A prompt that
/// left it open is continued up to its close.
fn harmony_reasoning(harmony: &HarmonyEnvelope, req: &ResolvedRequest) -> Option<Value> {
    let closes = &harmony.reasoning_closes;
    let text = any_text(&strs(closes));
    if req.reasoning.initial_state == InitialReasoningState::Active {
        let closes = closes.iter().map(|close| const_string(close)).collect();
        return Some(sequence(vec![text, alternation(closes)]));
    }
    let message = tag(json!(harmony.reasoning_open), text, json!(closes));
    Some(if req.reasoning.mode == ReasoningMode::On {
        message
    } else {
        optional(message)
    })
}

/// One call message to any offered tool, or under `allow_multiple` a run of
/// them, each after a close that starts the next message. With `others`, a
/// call may also name a tool the request did not offer, with any parameters:
/// vLLM's `beam` grammar allows one wherever the turn may answer instead, so
/// a harness can tell the model the tool does not exist. Offered names too
/// many to exclude within the compiler's limit leave that call out.
fn harmony_calls(
    harmony: &HarmonyEnvelope,
    req: &ResolvedRequest,
    ws: JsonWhitespace,
    envelopes: &BTreeSet<String>,
    others: bool,
) -> Value {
    let mut calls: Vec<Value> = req
        .tools
        .iter()
        .map(|tool| {
            let mut call = vec![const_string(&format!(
                "{}{}{}",
                harmony.header_prefix, tool.name, harmony.call_begin
            ))];
            call.extend(harmony_parameters(tool, harmony, ws, envelopes));
            sequence(call)
        })
        .collect();
    let offered: Vec<&str> = req.tools.iter().map(|tool| tool.name.as_str()).collect();
    if let Some(recipient) = others.then(|| tool_name_excluding(&offered)).flatten() {
        calls.push(sequence(vec![
            const_string(&harmony.header_prefix),
            recipient,
            const_string(&harmony.call_begin),
            harmony_any_parameters(harmony),
        ]));
    }
    let calls = alternation(calls);
    // A close that does not start another message ends the output.
    let next: Vec<Value> = harmony
        .call_closes
        .iter()
        .filter(|close| close.ends_with(&harmony.message_start))
        .map(|close| const_string(close))
        .collect();
    if !req.allow_multiple || next.is_empty() {
        return calls;
    }
    sequence(vec![
        calls.clone(),
        star(sequence(vec![alternation(next), calls])),
    ])
}

/// A call's parameters as the template writes them, each `param_prefix KEY
/// param_suffix VALUE param_close`. Each declared parameter holds its
/// schema's value, required ones mandatory, in declared order or sorted by
/// name, the order Beam also writes them in. An object not closed by
/// `additionalProperties: false`, which the planner adds wherever vLLM's
/// `beam` grammar closes one, takes further names after them, as many as its
/// property count allows. A tool in `envelopes` keeps the call's frame
/// alone: parameter names, free values.
fn harmony_parameters(
    tool: &ToolSchema,
    harmony: &HarmonyEnvelope,
    ws: JsonWhitespace,
    envelopes: &BTreeSet<String>,
) -> Vec<Value> {
    let (prefix, suffix, close) = (
        harmony.param_prefix.as_str(),
        harmony.param_suffix.as_str(),
        harmony.param_close.as_str(),
    );
    // The walker ends a value at its close tag, or before the next
    // parameter's tag when the close is missing, and a call close ends the
    // call wherever it falls, so a value's text holds none of them. Neither
    // tag is excluded only after the newline the walker looks for: the
    // template refuses a value holding the close tag, and one holding an
    // open tag is two parameters folded into one.
    let owned_excludes = channel_values::harmony_value_excludes(harmony);
    let excludes: Vec<&str> = owned_excludes.iter().map(String::as_str).collect();

    let root = tool.parameters.clone().unwrap_or_else(|| json!({}));
    let properties = root
        .get("properties")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let closed = root.get("additionalProperties") == Some(&json!(false));
    let free = envelopes.contains(&tool.name);
    // Only a value the grammar holds to its schema reads the index; a tool the
    // planner never charged builds none.
    let index = if free {
        BTreeMap::new()
    } else {
        ref_index(&root)
    };
    // Each JSON part copies in only the definitions its value reaches.
    let value = |schema: Option<&Value>| match schema {
        Some(schema) if !free => {
            let definitions = channel_values::reached_root(schema, &root, &index);
            harmony_value(schema, &definitions, &index, &excludes, ws)
        }
        _ => any_text(&excludes),
    };
    let separated =
        |parameter: Value| sequence(vec![regex(HARMONY_PARAMETER_SEPARATOR), parameter]);
    let named = |key: &str, schema: Option<&Value>| {
        separated(tag(
            json!(format!("{prefix}{key}{suffix}")),
            value(schema),
            json!(close),
        ))
    };
    let declared: Vec<&String> = properties.keys().collect();

    if free && closed && !declared.is_empty() {
        let tags = declared.iter().map(|key| named(key, None)).collect();
        return vec![star(alternation(tags))];
    }
    let mut parameters = Vec::new();
    if !free {
        let required: BTreeSet<&str> = root
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let in_order = |keys: &[&String]| -> Vec<Value> {
            keys.iter()
                .map(|key| {
                    let parameter = named(key, properties.get(key.as_str()));
                    if required.contains(key.as_str()) {
                        parameter
                    } else {
                        optional(parameter)
                    }
                })
                .collect()
        };
        let mut by_name = declared.clone();
        by_name.sort();
        if by_name == declared {
            parameters = in_order(&declared);
        } else {
            parameters.push(alternation(vec![
                sequence(in_order(&declared)),
                sequence(in_order(&by_name)),
            ]));
        }
    }
    let extras = if free {
        Some((0, closed.then_some(0)))
    } else {
        channel_values::extra_count(&root)
    };
    let (min_extras, max_extras) = extras.unwrap_or((0, closed.then_some(0)));
    if max_extras != Some(0) {
        // A declared name is read only through its own parameter.
        let taken: Vec<&str> = if free {
            Vec::new()
        } else {
            declared.iter().map(|key| key.as_str()).collect()
        };
        let more = root.get("additionalProperties").filter(|v| v.is_object());
        let extra = separated(tag(
            json!(prefix),
            sequence(vec![
                regex(&harmony_name_excluding(&taken)),
                const_string(suffix),
                value(more),
            ]),
            json!(close),
        ));
        parameters.extend(std::iter::repeat_n(extra.clone(), min_extras));
        match max_extras {
            Some(max) => {
                parameters.extend(std::iter::repeat_n(optional(extra), max - min_extras));
            }
            None => parameters.push(star(extra)),
        }
    }
    parameters
}

/// Any run of parameters, each of any name holding any text: the arguments
/// vLLM's `beam` grammar spells for a call it does not hold to a schema.
fn harmony_any_parameters(harmony: &HarmonyEnvelope) -> Value {
    let owned_excludes = channel_values::harmony_value_excludes(harmony);
    let excludes: Vec<&str> = owned_excludes.iter().map(String::as_str).collect();
    star(sequence(vec![
        regex(HARMONY_PARAMETER_SEPARATOR),
        tag(
            json!(harmony.param_prefix),
            sequence(vec![
                regex(&harmony_name_excluding(&[])),
                const_string(&harmony.param_suffix),
                any_text(&excludes),
            ]),
            json!(harmony.param_close),
        ),
    ]))
}

fn strs(strings: &[String]) -> Vec<&str> {
    strings.iter().map(String::as_str).collect()
}

fn section_batch_frame<'a>(
    batch: &'a SectionBatchEnvelope,
    req: &ResolvedRequest,
    ws: JsonWhitespace,
    envelopes: &BTreeSet<String>,
    content_excludes: &'a [String],
) -> CallFrame<'a> {
    // A namespace the vocabulary does not mark special is ordinary text the
    // tokenizer can deliver as bytes, so it triggers and frames on its decoded
    // spelling. A special one is removed from text matching and only a token
    // node can name it.
    let ns = if batch.ns_special {
        Marker::id(batch.ns_token.get(), batch.ns_text.clone())
    } else {
        Marker::text_with_prompt_id(batch.ns_text.clone(), batch.ns_token.get())
    };
    let style = StyleEncoding::NamespaceXml {
        tag_prefix: &batch.ns_text,
    };
    let call = &batch.call;
    let bodies = req
        .tools
        .iter()
        .map(|tool| {
            vec![
                marker_node(&ns),
                const_string(&format!(
                    "{}{}{}",
                    call.invoke_prefix,
                    call.name.render(&tool.name),
                    call.invoke_suffix
                )),
                arguments_node(tool, style, ws, envelopes),
                marker_node(&ns),
                const_string(&call.invoke_close),
                bounded_whitespace(call.trailing_ws),
            ]
        })
        .collect();
    CallFrame {
        shape: FrameShape::Batch {
            ns,
            begin: &batch.section.begin,
            open_ws: batch.section.open_ws,
            end: &batch.section.end,
        },
        bodies,
        messages: Vec::new(),
        leads: Vec::new(),
        content_excludes,
    }
}

/// `opener` is the spec's message opener, which starts each call after the
/// first. The caller writes the first call's opener, if it needs one.
fn fold_envelope(
    frame: &CallFrame<'_>,
    req: &ResolvedRequest,
    opening: CallOpening,
    opener: Option<&Marker>,
) -> Value {
    let at_least_one = call_is_mandatory(req);
    let (section, begin, end, per_call_close) = match &frame.shape {
        FrameShape::Calls {
            section,
            begin,
            end,
            per_call_close,
        } => (*section, *begin, *end, *per_call_close),
        FrameShape::Batch {
            ns,
            begin,
            open_ws,
            end,
        } => return fold_batch(frame, req, opening, (ns, begin, *open_ws, end)),
        FrameShape::Channel { channel } => return fold_channel(frame, channel, req, opening),
        FrameShape::AttrCalls { begin, ws, end } => {
            return fold_attr_calls(frame, req, opening, (begin, *ws, end));
        }
    };
    match section {
        Some(section) => {
            let run = if per_call_close {
                let calls: Vec<Value> = frame
                    .bodies
                    .iter()
                    .map(|body| {
                        let mut elements = vec![marker_node(begin)];
                        elements.extend(body.iter().cloned());
                        elements.push(marker_node(end));
                        sequence(elements)
                    })
                    .collect();
                plus_or_one(alternation(calls), req.allow_multiple)
            } else {
                // No marker closes a call mid-turn, so the section holds the
                // run and the turn terminator the trailing affix already
                // requires is the run's only end marker.
                call_run(&frame.bodies, &[begin], req.allow_multiple)
            };
            let section_tag = tag(
                tag_boundary(&section.begin),
                run,
                tag_boundary(&section.end),
            );
            match opening {
                CallOpening::Triggered => {
                    let mut openings = vec![&section.begin];
                    let mut tags = vec![section_tag];
                    // The parser reads calls outside a section as calls, so
                    // the grammar holds that run too, under any tool choice.
                    if per_call_close {
                        openings.push(begin);
                        let run = call_run(&frame.bodies, &[end, begin], req.allow_multiple);
                        tags.push(tag(tag_boundary(begin), run, tag_boundary(end)));
                    }
                    triggered_tags(&openings, tags, at_least_one, true, frame.content_excludes)
                }
                CallOpening::Immediate => section_tag,
            }
        }
        None if !per_call_close => {
            // One tag holds the whole run of calls: the first call's begin
            // opens it, each later call is delimited by its own begin, and the
            // tag's end is the terminator every call in the turn shares. A tag
            // per call would end the run at the first call, because the end
            // marker is the token the engine stops on.
            let run = call_run(&frame.bodies, &[begin], req.allow_multiple);
            let calls = tag(tag_boundary(begin), run, tag_boundary(end));
            match opening {
                CallOpening::Triggered => triggered_tags(
                    &[begin],
                    vec![calls],
                    at_least_one,
                    // The one tag is the whole run, so nothing may follow it.
                    true,
                    frame.content_excludes,
                ),
                CallOpening::Immediate => calls,
            }
        }
        None => {
            let tags: Vec<Value> = frame
                .bodies
                .iter()
                .map(|body| {
                    tag(
                        tag_boundary(begin),
                        sequence(body.clone()),
                        tag_boundary(end),
                    )
                })
                .collect();
            match opening {
                CallOpening::Triggered => triggered_tags(
                    &[begin],
                    tags,
                    at_least_one,
                    !req.allow_multiple,
                    frame.content_excludes,
                ),
                CallOpening::Immediate if !frame.leads.is_empty() || opener.is_some() => {
                    let calls = if frame.leads.is_empty() {
                        alternation(tags)
                    } else {
                        alternation(
                            frame
                                .leads
                                .iter()
                                .zip(tags)
                                .map(|(name, call)| sequence(vec![name.clone(), call]))
                                .collect(),
                        )
                    };
                    if req.allow_multiple {
                        let next = opened_by(opener, calls.clone());
                        sequence(vec![calls, star(next)])
                    } else {
                        calls
                    }
                }
                CallOpening::Immediate => {
                    let calls = alternation(tags);
                    if !req.allow_multiple || begin.token_id().is_some() {
                        plus_or_one(calls, req.allow_multiple)
                    } else {
                        // Text templates may separate sibling frames with whitespace.
                        // Keeping the seam bounded preserves the sibling schema branch.
                        // The template also ends every call with a newline, so the last
                        // call may be followed by whitespace: without it that newline
                        // reads as "another call must follow" and the turn cannot end,
                        // which is the loop MAX's Qwen 3.5 parser folds the newline
                        // into the end tag to avoid. The tail is deliberately as loose
                        // as the seam: the seam already lets the model emit whitespace
                        // after any call, so bounding only the tail to `\n?` would
                        // not stop whitespace padding. The branch above (one call, or
                        // a token-delimited end tag) has no tail: its grammar is
                        // complete at the end tag, so the turn may end there and the
                        // template's newline is never needed.
                        sequence(vec![
                            calls.clone(),
                            optional(plus_or_one(
                                sequence(vec![regex(r"[ \t\n\r]*"), calls]),
                                true,
                            )),
                            optional(regex(r"[ \t\n\r]*")),
                        ])
                    }
                }
            }
        }
    }
}

/// A run of calls held by one tag, whose begin and end markers the caller
/// writes: the first call's body follows the tag's begin, and `between` comes
/// before each later call's body.
fn call_run(bodies: &[Vec<Value>], between: &[&Marker], allow_multiple: bool) -> Value {
    let first = alternation(bodies.iter().cloned().map(sequence).collect());
    if !allow_multiple {
        return first;
    }
    let later: Vec<Value> = bodies
        .iter()
        .map(|body| {
            let mut elements: Vec<Value> = between.iter().map(|m| marker_node(m)).collect();
            elements.extend(body.iter().cloned());
            sequence(elements)
        })
        .collect();
    sequence(vec![first, star(alternation(later))])
}

/// A copy of `req` whose tool schemas list their properties, and the objects
/// in their literals, in key order at every depth, for a template that sorts
/// the arguments it writes.
fn with_sorted_properties(req: &ResolvedRequest) -> ResolvedRequest {
    let mut sorted = req.clone();
    for parameters in sorted
        .tools
        .iter_mut()
        .filter_map(|tool| tool.parameters.as_mut())
    {
        sort_properties(parameters);
    }
    sorted
}

/// Re-inserts every `properties` mapping of `schema` in key order.
fn sort_properties(schema: &mut Value) {
    match schema {
        Value::Array(items) => {
            for item in items {
                sort_properties(item);
            }
        }
        Value::Object(fields) => {
            for (key, value) in fields.iter_mut() {
                if ANNOTATION_KEYWORDS.contains(&key.as_str()) {
                    continue;
                }
                if LITERAL_KEYWORDS.contains(&key.as_str()) {
                    sort_all_keys(value);
                } else if key == "properties"
                    && let Value::Object(properties) = value
                {
                    properties.sort_keys();
                    for member in properties.values_mut() {
                        sort_properties(member);
                    }
                } else {
                    sort_properties(value);
                }
            }
        }
        _ => {}
    }
}

/// Re-inserts every object of the JSON instance `value` in key order.
fn sort_all_keys(value: &mut Value) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(sort_all_keys),
        Value::Object(fields) => {
            fields.sort_keys();
            fields.values_mut().for_each(sort_all_keys);
        }
        _ => {}
    }
}

/// The id that starts each message after the turn's first, if the spec has
/// one.
fn message_opener(spec: &FormatSpec) -> Option<&Marker> {
    match spec.envelope() {
        Envelope::IdSpan(IdSpanEnvelope {
            call: IdSpanCall::JsonFrame { message_start, .. },
            ..
        }) => message_start.as_ref(),
        _ => None,
    }
}

/// `message` followed by the spec's message opener, if it has one, since the
/// next message then starts with it.
fn opened(message: Value, opener: Option<&Marker>) -> Value {
    match opener {
        Some(opener) => sequence(vec![message, marker_node(opener)]),
        None => message,
    }
}

/// `message` preceded by the spec's message opener, if it has one.
fn opened_by(opener: Option<&Marker>, message: Value) -> Value {
    match opener {
        Some(opener) => sequence(vec![marker_node(opener), message]),
        None => message,
    }
}

/// What a forced call writes before its `begin` under an `echoes_name`
/// layout, after its message's opener: the bare tool name.
fn echoes_names(call: &IdSpanCall) -> bool {
    matches!(
        call,
        IdSpanCall::JsonFrame {
            echoes_name: true,
            ..
        }
    )
}

fn echoed_name_leads(call: &IdSpanCall, req: &ResolvedRequest) -> Vec<Value> {
    if !echoes_names(call) {
        return Vec::new();
    }
    req.tools
        .iter()
        .map(|tool| const_string(&tool.name))
        .collect()
}

/// The text message that can come before a forced call under a `json_frame`
/// layout with a `text_start`. The chat template writes assistant content
/// before the calls. At most one message is accepted, so the text cannot delay
/// the call. The caller writes the opener around it.
fn text_preamble(spec: &FormatSpec, req: &ResolvedRequest) -> Option<Value> {
    let Envelope::IdSpan(IdSpanEnvelope {
        call:
            IdSpanCall::JsonFrame {
                text_start: Some(text_start),
                end,
                ..
            },
        ..
    }) = spec.envelope()
    else {
        return None;
    };
    let excludes: Vec<&str> = exit_markers(spec, req.parse_tool_calls)
        .map(Marker::spelling)
        .collect();
    Some(tag(
        tag_boundary(text_start),
        any_text(&excludes),
        tag_boundary(end),
    ))
}

/// A `response_format` answer in the frame of the chat template. Under a
/// `json_frame` layout with a `text_start`, the JSON is the body of a text
/// message. Every other envelope answers with bare JSON.
fn answer_message(spec: &FormatSpec, schema: Value) -> Value {
    let Envelope::IdSpan(IdSpanEnvelope {
        call:
            IdSpanCall::JsonFrame {
                text_start: Some(text_start),
                end,
                ..
            },
        ..
    }) = spec.envelope()
    else {
        return schema;
    };
    tag(tag_boundary(text_start), schema, tag_boundary(end))
}

fn call_body(call: &IdSpanCall, tool: &ToolSchema, arguments: Value) -> Vec<Value> {
    let mut elements = Vec::new();
    match call {
        IdSpanCall::JsonFrame {
            name_key, args_key, ..
        } => {
            let quoted = |text: &str| serde_json::to_string(text).expect("a string serializes");
            return vec![
                const_string(&format!(
                    "{{{}:{},{}:",
                    quoted(name_key),
                    quoted(&tool.name),
                    quoted(args_key)
                )),
                arguments,
                const_string("}"),
            ];
        }
        IdSpanCall::Prefixed { prefix, name, .. } => {
            elements.push(const_string(&format!(
                "{prefix}{}",
                name.render(&tool.name)
            )));
        }
        IdSpanCall::IdThenSep { name, sep, .. } => {
            if name.indexed {
                elements.push(const_string(&format!("{}:", name.render(&tool.name))));
                elements.push(regex(INDEX_PATTERN));
            } else {
                elements.push(const_string(&name.render(&tool.name)));
            }
            elements.push(marker_node(sep));
        }
        // The name is bare; the argument syntax's own first marker bounds it.
        IdSpanCall::BareThenArgs { name, .. } => {
            elements.push(const_string(&name.render(&tool.name)));
        }
    }
    elements.push(arguments);
    elements
}

#[derive(Debug, Clone, Copy)]
enum StyleEncoding<'a> {
    Json,
    /// `python_literals`: the spec's template renders a value with
    /// `| string`, so the backend also lets a top-level value spell `None`,
    /// `True` and `False`. `value_seam`: what the template writes around a
    /// value, which the reader takes back off.
    ParameterTags {
        python_literals: bool,
        value_seam: ValueSeam,
    },
    KeyValue {
        delim_token: u32,
    },
    /// A bare-then-args XML: string values bare, every other type JSON; the
    /// tags' token ids when the spec declares them.
    GlmXml(GlmXmlDialect, Option<[TokenId; 4]>),
    /// Tag-keyed XML at every depth, each tag led by `tag_prefix`.
    NamespaceXml {
        tag_prefix: &'a str,
    },
    /// The DSML attribute surface: each parameter a `string`-attributed
    /// element, string-typed values raw and unescaped, every other type
    /// JSON in the template's own separators. The backend spells the
    /// parameter tags itself, V4.1's spaced or V4's unspaced.
    DeepseekV41Xml,
    DeepseekV4Xml,
}

impl StyleEncoding<'_> {
    fn style(self) -> &'static str {
        match self {
            StyleEncoding::Json | StyleEncoding::KeyValue { .. } => "json",
            StyleEncoding::ParameterTags { .. } => "qwen_xml",
            StyleEncoding::GlmXml(GlmXmlDialect::Glm, _) => "glm_xml",
            StyleEncoding::GlmXml(GlmXmlDialect::HyV4, _) => "hy_v4_xml",
            StyleEncoding::NamespaceXml { .. } => "minimax_m3_xml",
            StyleEncoding::DeepseekV41Xml => "deepseek_v41_xml",
            StyleEncoding::DeepseekV4Xml => "deepseek_v4_xml",
        }
    }

    /// Brace-less empty objects need this on or the empty EBNF branch is `""`,
    /// which the backend refuses to parse; `max_whitespace_cnt` bounds it.
    /// `glm_xml` and `minimax_m3_xml` keep the xgrammar builtin's own default.
    fn any_whitespace(self) -> bool {
        matches!(
            self,
            StyleEncoding::ParameterTags { .. }
                | StyleEncoding::GlmXml(..)
                | StyleEncoding::NamespaceXml { .. }
                | StyleEncoding::DeepseekV41Xml
                | StyleEncoding::DeepseekV4Xml
        )
    }

    /// Whether the node states JSON `separators`. The GLM XML style leaves
    /// them unset the way xgrammar's own `glm_4_7` builtin does, so the
    /// backend's defaults rule the (marker-delimited) member seams; the
    /// minimax style states them for its nested tags. Every style still
    /// caps whitespace runs, at 1 here as in the builtin. The V4.1 style
    /// states them: its `string="false"` values are `json.dumps` defaults,
    /// spaced `, ` and `: `.
    fn writes_separators(self) -> bool {
        !matches!(self, StyleEncoding::GlmXml(..))
    }

    fn fields(self) -> Vec<(&'static str, Value)> {
        match self {
            StyleEncoding::Json
            | StyleEncoding::ParameterTags { .. }
            | StyleEncoding::GlmXml(..)
            | StyleEncoding::DeepseekV41Xml
            | StyleEncoding::DeepseekV4Xml => Vec::new(),
            StyleEncoding::NamespaceXml { tag_prefix } => {
                vec![("xml_tag_prefix", json!(tag_prefix))]
            }
            StyleEncoding::KeyValue { delim_token } => vec![
                ("string_value_delimiter_token", json!(delim_token)),
                ("additional_bare_key_terminal", json!(BARE_KEY_TERMINAL)),
                (
                    "bare_key_literal_forbidden",
                    json!(BARE_KEY_LITERAL_FORBIDDEN),
                ),
                (
                    "bare_key_pattern_forbidden",
                    json!(BARE_KEY_PATTERN_FORBIDDEN),
                ),
            ],
        }
    }
}

fn id_span_style(
    spec: &FormatSpec,
    id_span: &IdSpanEnvelope,
) -> Result<StyleEncoding<'static>, InternalError> {
    let args = spec.argument_syntax();
    match args {
        ArgumentSyntax::Json => Ok(StyleEncoding::Json),
        ArgumentSyntax::ParameterTags => Ok(StyleEncoding::ParameterTags {
            python_literals: spec.python_literal_values(),
            value_seam: spec.value_seam(),
        }),
        ArgumentSyntax::KeyValue => {
            let delim = id_span
                .string_delim
                .as_ref()
                .and_then(Marker::token_id)
                .ok_or_else(|| {
                    InternalError::RenderFailed(
                        "key_value args without an id string delimiter".to_string(),
                    )
                })?;
            Ok(StyleEncoding::KeyValue {
                delim_token: delim.get(),
            })
        }
        ArgumentSyntax::GlmXml => Ok(StyleEncoding::GlmXml(
            spec.glm_xml_dialect(),
            spec.glm_xml_marker_ids(),
        )),
        ArgumentSyntax::NamespaceXml
        | ArgumentSyntax::AttrParameters
        | ArgumentSyntax::NamedParameters => Err(InternalError::RenderFailed(format!(
            "{args:?} args in an id-span envelope"
        ))),
    }
}

fn text_style(spec: &FormatSpec) -> Result<StyleEncoding<'static>, PlanError> {
    match spec.argument_syntax() {
        ArgumentSyntax::ParameterTags => Ok(StyleEncoding::ParameterTags {
            python_literals: spec.python_literal_values(),
            value_seam: spec.value_seam(),
        }),
        ArgumentSyntax::Json => Err(RejectReason::UnsupportedLayout.into()),
        ArgumentSyntax::KeyValue => Err(InternalError::RenderFailed(
            "key_value args in a text-incremental envelope".to_string(),
        )
        .into()),
        ArgumentSyntax::GlmXml => Err(InternalError::RenderFailed(
            "glm_xml args in a text-incremental envelope".to_string(),
        )
        .into()),
        ArgumentSyntax::NamespaceXml => Err(InternalError::RenderFailed(
            "namespace_xml args in a text-incremental envelope".to_string(),
        )
        .into()),
        ArgumentSyntax::AttrParameters => Err(InternalError::RenderFailed(
            "attr_parameters args outside an attr_invoke frame".to_string(),
        )
        .into()),
        ArgumentSyntax::NamedParameters => Err(InternalError::RenderFailed(
            "named_parameters args in a text-incremental envelope".to_string(),
        )
        .into()),
    }
}

/// The backend style whose parameter tags are the document's own: each DSML
/// style hardcodes its spelling, so any other spelling has no grammar.
fn dsml_style(
    param_prefix: &str,
    param_type: &str,
    param_suffix: &str,
    param_close: &str,
) -> Result<StyleEncoding<'static>, PlanError> {
    match (param_prefix, param_type, param_suffix, param_close) {
        ("<｜DSML｜ parameter name=\"", "\" string=\"", "\">", "</｜DSML｜ parameter>") => {
            Ok(StyleEncoding::DeepseekV41Xml)
        }
        ("<｜DSML｜parameter name=\"", "\" string=\"", "\">", "</｜DSML｜parameter>") => {
            Ok(StyleEncoding::DeepseekV4Xml)
        }
        _ => Err(RejectReason::UnsupportedLayout.into()),
    }
}

fn terminator_alt(spec: &FormatSpec) -> Option<Value> {
    let terminators = spec.terminators();
    match terminators {
        [] => None,
        [one] => Some(marker_node(one)),
        many => Some(alternation(many.iter().map(marker_node).collect())),
    }
}

fn token(id: u32) -> Value {
    json!({ "type": "token", "token": id })
}

fn const_string(value: &str) -> Value {
    json!({ "type": "const_string", "value": value })
}

fn regex(pattern: &str) -> Value {
    json!({ "type": "regex", "pattern": pattern })
}

fn bounded_whitespace(max: u8) -> Value {
    regex(&format!(r"[ \t\n\r]{{0,{max}}}"))
}

fn sequence(elements: Vec<Value>) -> Value {
    json!({ "type": "sequence", "elements": elements })
}

fn alternation(elements: Vec<Value>) -> Value {
    json!({ "type": "or", "elements": elements })
}

fn optional(content: Value) -> Value {
    json!({ "type": "optional", "content": content })
}

fn plus_or_one(node: Value, allow_multiple: bool) -> Value {
    if allow_multiple {
        json!({ "type": "plus", "content": node })
    } else {
        node
    }
}

fn tag(begin: Value, content: Value, end: Value) -> Value {
    json!({ "type": "tag", "begin": begin, "content": content, "end": end })
}

/// String vs token trigger is typed on `begin` (xgrammar `structural_tag.cc:2248` / `:2537`).
fn triggered_tags(
    openings: &[&Marker],
    tags: Vec<Value>,
    at_least_one: bool,
    stop_after_first: bool,
    excludes: &[String],
) -> Value {
    let mut node = json!({
        "tags": tags,
        "at_least_one": at_least_one,
        "stop_after_first": stop_after_first,
    });
    let ids: Option<Vec<u32>> = openings
        .iter()
        .map(|opening| opening.token_id().map(TokenId::get))
        .collect();
    match ids {
        Some(ids) => {
            node["type"] = json!("token_triggered_tags");
            node["trigger_tokens"] = json!(ids);
        }
        None => {
            node["type"] = json!("triggered_tags");
            node["triggers"] = json!(
                openings
                    .iter()
                    .map(|opening| opening.spelling())
                    .collect::<Vec<_>>()
            );
            // The spec admits excludes only on a text opener: a token trigger
            // holds no string excludes.
            if !excludes.is_empty() {
                node["excludes"] = json!(excludes);
            }
        }
    }
    node
}

fn any_text(excludes: &[&str]) -> Value {
    json!({ "type": "any_text", "excludes": excludes })
}

fn marker_node(marker: &Marker) -> Value {
    match marker.token_id() {
        Some(id) => token(id.get()),
        None => const_string(marker.spelling()),
    }
}

/// Tag `begin`/`end` must be a bare string or token object (`structural_tag.cc:839-899`).
fn tag_boundary(marker: &Marker) -> Value {
    match marker.token_id() {
        Some(id) => token(id.get()),
        None => json!(marker.spelling()),
    }
}

#[derive(Debug, Clone, Copy)]
enum Root {
    Object,
    Any,
}

/// The node a tool's arguments fold to: its schema's, or for a tool in
/// `envelopes` the open object a tool without parameters folds to, except
/// that a `namespace_xml` object then keeps variable member tags, which
/// pairing would close down to none, and a `hy_v4` one takes free pairs.
fn arguments_node(
    tool: &ToolSchema,
    style: StyleEncoding<'_>,
    ws: JsonWhitespace,
    envelopes: &BTreeSet<String>,
) -> Value {
    if !envelopes.contains(&tool.name) {
        return json_schema_node(tool.parameters.as_ref(), style, ws, Root::Object);
    }
    if let StyleEncoding::GlmXml(dialect @ GlmXmlDialect::HyV4, ids) = style {
        return free_pairs(dialect, ids);
    }
    let mut node = json_schema_node(None, style, ws, Root::Object);
    if let Some(fields) = node.as_object_mut() {
        fields.remove("xml_require_paired_tags");
    }
    node
}

/// Any number of key-value pairs, each key and value any text: MAX Serve's
/// `hy_v4` frame for a tool it does not hold to a schema. A tag with an id is
/// its token, as MAX frames it, so its bytes do not spell it.
fn free_pairs(dialect: GlmXmlDialect, ids: Option<[TokenId; 4]>) -> Value {
    let tags = dialect.tags();
    let tag = |i: usize| ids.map_or_else(|| const_string(tags[i]), |ids| token(ids[i].get()));
    star(sequence(vec![
        tag(0),
        any_text(&[tags[1]]),
        tag(1),
        tag(2),
        any_text(&[tags[3]]),
        tag(3),
    ]))
}

/// One schema's grammar node. `reject_unsupported` is on so the engine's
/// compiler refuses a keyword it cannot enforce rather than silently widening
/// the language; the relaxed plan rewrites or opens a tool's schema before
/// the fold instead of turning the refusal off.
fn json_schema_node(
    schema: Option<&Value>,
    style: StyleEncoding<'_>,
    ws: JsonWhitespace,
    root: Root,
) -> Value {
    let mut schema = schema
        .cloned()
        .unwrap_or_else(|| json!({ "type": "object" }));
    // A client's own `x-modular-` keyword never reaches the compiler, which
    // reads those as the planner's metadata.
    crate::plan::strip_reserved_keywords(&mut schema);
    let (item_sep, kv_sep) = ws.separators();
    let mut node = json!({
        "type": "json_schema",
        "json_schema": schema,
        "style": style.style(),
        "any_whitespace": style.any_whitespace(),
        "require_object_root": matches!(root, Root::Object),
        "reject_unsupported": true,
        "strict_mode": false,
    });
    // A `| string` history renders `null`, `true` and `false` as `None`,
    // `True` and `False`, and the model copies them back (AGENT-920); the
    // backend admits those spellings where the value's schema admits the
    // value and no string arm already takes the word.
    if matches!(
        style,
        StyleEncoding::ParameterTags {
            python_literals: true,
            ..
        }
    ) && matches!(root, Root::Object)
    {
        node["xml_python_literals"] = json!(true);
    }
    // The backend frames a value with one optional whitespace character on
    // each side, for a reader that strips it. A reader that keeps every byte
    // would read that whitespace into a value whose pattern, format, length
    // or literal it breaks, so the backend frames such a value with none.
    if matches!(
        style,
        StyleEncoding::ParameterTags {
            value_seam: ValueSeam::Empty,
            ..
        }
    ) {
        node["xml_value_framing_kept"] = json!(true);
    }
    if matches!(style, StyleEncoding::NamespaceXml { .. }) {
        // MiniMax-M3's template leaves a `null` argument out of the call, so
        // the model writes one by omitting it (AGENT-920): the backend lets
        // any object omit a required member whose schema admits `null`, and
        // the reader fills it back in.
        node["xml_nullable_members_optional"] = json!(true);
        crate::plan::expand_xml_container_literals(&mut node["json_schema"]);
        crate::plan::mark_xml_json_leaves(&mut node["json_schema"]);
        node["xml_require_paired_tags"] = json!(true);
    }
    // GLM writes a call's keys in its own order, and its template and parser
    // take any order. A declared-order grammar makes the model glue the next
    // token onto a key it writes early. The backend still takes each required
    // key exactly once, and keeps declared order where that costs too many
    // rules; an optional key may repeat, and the parser keeps its last value.
    if matches!(style, StyleEncoding::GlmXml(GlmXmlDialect::Glm, _)) {
        node["any_order"] = json!(true);
    }
    node["max_whitespace_cnt"] = json!(1);
    if style.writes_separators() {
        node["separators"] = json!([item_sep, kv_sep]);
    }
    for (field, value) in style.fields() {
        node[field] = value;
    }
    node
}

/// Longest whitespace run a response_format answer may emit, matching MAX
/// Serve's structured-output backend.
const RESPONSE_MAX_WHITESPACE_RUN: u32 = 16;

/// A response_format answer is free-form JSON, and models pretty-print it.
/// Pinning compact separators forces the first token after `{` or `[` off the
/// newline the model wants, which corrupts the first key or item.
fn response_schema_node(schema: &Value) -> Value {
    let mut node = json_schema_node(
        Some(schema),
        StyleEncoding::Json,
        JsonWhitespace::Compact,
        Root::Any,
    );
    node["any_whitespace"] = json!(true);
    node["max_whitespace_cnt"] = json!(RESPONSE_MAX_WHITESPACE_RUN);
    if let Some(fields) = node.as_object_mut() {
        fields.remove("separators");
    }
    node
}

fn call_markers(call: &IdSpanCall) -> (&Marker, &Marker) {
    match call {
        IdSpanCall::Prefixed { begin, end, .. }
        | IdSpanCall::IdThenSep { begin, end, .. }
        | IdSpanCall::BareThenArgs { begin, end, .. }
        | IdSpanCall::JsonFrame { begin, end, .. } => (begin, end),
    }
}

fn region_excludes<'a>(
    spec: &'a FormatSpec,
    reasoning: &'a ReasoningDef,
    parse_tool_calls: bool,
) -> Vec<&'a str> {
    // One spelling each: where a call end is also a terminator, the marker
    // arrives from both sources, and the second copy excludes nothing the
    // first does not.
    let mut excludes: Vec<&str> = Vec::new();
    let markers = std::iter::once(&reasoning.close).chain(exit_markers(spec, parse_tool_calls));
    for spelling in markers.map(Marker::spelling) {
        if !excludes.contains(&spelling) {
            excludes.push(spelling);
        }
    }
    excludes
}

/// Text-delivered reasoning exit. An empty gate means "enforce from token 0".
fn reasoning_prologue(spec: &FormatSpec, req: &ResolvedRequest) -> Option<Value> {
    let reasoning = spec.reasoning()?;
    if reasoning.close.token_id().is_some() && !closes_reasoning_by_text(spec) {
        return None;
    }
    let mut exit = vec![
        any_text(&region_excludes(spec, reasoning, req.parse_tool_calls)),
        const_string(reasoning.close.spelling()),
    ];
    if !reasoning.close_suffix.is_empty() {
        let suffix = const_string(&reasoning.close_suffix);
        exit.push(if reasoning.close_suffix_optional {
            optional(suffix)
        } else {
            suffix
        });
    }
    match (req.reasoning.initial_state, req.reasoning.mode) {
        (InitialReasoningState::Active, _) => Some(sequence(exit)),
        (InitialReasoningState::Inactive, ReasoningMode::Off) => None,
        _ => {
            let mut block = vec![marker_node(&reasoning.open)];
            block.extend(exit);
            Some(optional(sequence(block)))
        }
    }
}

/// For a plain-ID close marker, the scheduler cannot detect the reasoning
/// boundary by ID alone. Keep the byte-delivered close path and the parser's
/// namespace-plus-section-token early exit in the grammar from token zero.
fn active_plain_reasoning_exit(
    spec: &FormatSpec,
    req: &ResolvedRequest,
    frame: &CallFrame<'_>,
) -> Option<Value> {
    let reasoning = spec.reasoning()?;
    if req.reasoning.initial_state != InitialReasoningState::Active
        || !closes_reasoning_by_text(spec)
        || !req.parse_tool_calls
    {
        return None;
    }
    let FrameShape::Batch {
        ns,
        begin,
        open_ws,
        end,
    } = &frame.shape
    else {
        return None;
    };

    let mut excluded = region_excludes(spec, reasoning, true)
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    excluded.push(format!("{}{}", ns.spelling(), begin.spelling()));
    let excluded = excluded.iter().map(String::as_str).collect::<Vec<_>>();
    let invokes = frame.bodies.iter().cloned().map(sequence).collect();
    let call_run = plus_or_one(alternation(invokes), req.allow_multiple);
    let mut elements = vec![
        any_text(&excluded),
        marker_node(ns),
        marker_node(begin),
        bounded_whitespace(*open_ws),
        call_run,
        marker_node(ns),
        marker_node(end),
    ];
    elements.extend(terminator_alt(spec).map(optional));
    let early_call = sequence(elements);
    if call_is_mandatory(req) || req.response_schema.is_some() {
        return Some(early_call);
    }

    let no_call_excluded = region_excludes(spec, reasoning, true)
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let no_call_excluded = no_call_excluded
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let mut no_call = vec![any_text(&no_call_excluded)];
    no_call.extend(terminator_alt(spec));
    Some(alternation(vec![early_call, sequence(no_call)]))
}

fn with_affixes(prologue: Option<Value>, body: Value, terminator: Option<Value>) -> Value {
    if prologue.is_none() && terminator.is_none() {
        return body;
    }
    let mut elements = Vec::new();
    elements.extend(prologue);
    elements.push(body);
    elements.extend(terminator.map(optional));
    sequence(elements)
}

#[cfg(test)]
mod tests {
    use formatspec_wire::TokenId;

    use super::*;

    /// The extra-parameter name pattern refuses exactly the declared names:
    /// their prefixes and extensions stay open.
    #[test]
    fn an_extra_name_is_none_of_the_declared_ones() {
        assert_eq!(name_excluding(&[]), r#"[^"<>]+"#);
        assert_eq!(
            name_excluding(&["ab"]),
            r#"[^"<>a][^"<>]*|a(|[^"<>b][^"<>]*|b([^"<>][^"<>]*))"#
        );
    }
    use crate::{
        reasoning::{
            InitialReasoningState, PromptContext, PromptOrigin, ReasoningIntent, resolve_reasoning,
        },
        spec::{CallShape, Delivery, FormatSpecBuilder, NameLayout, Section as SpecSection},
    };

    const CALL_BEGIN: u32 = 100;
    const CALL_END: u32 = 101;
    const SECTION_BEGIN: u32 = 102;
    const SECTION_END: u32 = 103;
    const SEP: u32 = 104;
    const STRING_DELIM: u32 = 52;
    const MINIMAX_M3_NS: &str = "]<]minimax[>[";

    fn tool(name: &str, params: Value) -> ToolSchema {
        ToolSchema {
            name: name.to_string(),
            parameters: Some(params),
        }
    }

    fn request(
        spec: &FormatSpec,
        tool_choice: ToolChoiceMode,
        tools: Vec<ToolSchema>,
    ) -> ResolvedRequest {
        // Resolve reasoning off / outside a block, the common case.
        let reasoning = resolve_reasoning(
            spec,
            ReasoningIntent::Off,
            &PromptContext {
                token_ids: &[],
                origin: PromptOrigin::CertifiedTemplate,
                explicit_initial_state: None,
            },
        )
        .expect("reasoning resolves");
        ResolvedRequest {
            tool_choice,
            reasoning,
            allow_multiple: matches!(tool_choice, ToolChoiceMode::Auto),
            parse_tool_calls: !tools.is_empty(),
            unconstrained_calls: false,
            tools,
            response_schema: None,
        }
    }

    /// Every `properties` mapping and every object in a `const` or `enum`
    /// literal sorts, at any depth and inside any combinator, while
    /// annotations the grammar never reads keep their order.
    #[test]
    fn sorted_properties_reorder_schemas_and_literals_but_not_annotations() {
        let mut schema = json!({
            "type": "object",
            "properties": {
                "zeta": {"type": "object", "properties": {"y": {}, "x": {}}},
                "alpha": {
                    "anyOf": [{"type": "object", "properties": {"n": {}, "m": {}}}],
                    "default": {"b": 1, "a": 2},
                    "enum": [{"d": 1, "c": {"f": 1, "e": 2}}],
                },
                "fixed": {"const": {"h": 1, "g": 2}},
                "mid": {"items": {"properties": {"q": {}, "p": {}}}},
            },
            "required": ["zeta", "alpha"],
        });
        sort_properties(&mut schema);
        assert_eq!(
            keys(&schema["properties"]),
            ["alpha", "fixed", "mid", "zeta"]
        );
        assert_eq!(
            keys(&schema["properties"]["zeta"]["properties"]),
            ["x", "y"]
        );
        assert_eq!(
            keys(&schema["properties"]["alpha"]["anyOf"][0]["properties"]),
            ["m", "n"]
        );
        assert_eq!(
            keys(&schema["properties"]["mid"]["items"]["properties"]),
            ["p", "q"]
        );
        assert_eq!(keys(&schema["properties"]["alpha"]["default"]), ["b", "a"]);
        assert_eq!(keys(&schema["properties"]["alpha"]["enum"][0]), ["c", "d"]);
        assert_eq!(
            keys(&schema["properties"]["alpha"]["enum"][0]["c"]),
            ["e", "f"]
        );
        assert_eq!(keys(&schema["properties"]["fixed"]["const"]), ["g", "h"]);
    }

    /// gemma-style: sectionless `Prefixed` id-close with key_value args.
    fn gemma_spec() -> FormatSpec {
        FormatSpec::builder()
            .call(CallShape {
                begin: Marker::id(CALL_BEGIN, "<tool_call>"),
                end: Marker::id(CALL_END, "</tool_call>"),
                section: None,
                sep: None,
                name_layout: NameLayout::Prefixed {
                    prefix: "call:".to_string(),
                    open: "{".to_string(),
                    close: "}".to_string(),
                },
            })
            .delivery(Delivery::Id {
                string_delim: Some(Marker::id(STRING_DELIM, "\"")),
            })
            .argument_syntax(ArgumentSyntax::KeyValue)
            .build()
            .expect("gemma spec is valid")
    }

    /// kimi-style: sectioned `IdThenSep` id-close with json args.
    fn kimi_spec() -> FormatSpec {
        kimi_builder().build().expect("kimi spec is valid")
    }

    fn kimi_builder() -> FormatSpecBuilder {
        kimi_builder_with_section(Some(SpecSection {
            begin: Marker::id(SECTION_BEGIN, "<tool_calls>"),
            end: Marker::id(SECTION_END, "</tool_calls>"),
        }))
    }

    fn kimi_builder_with_section(section: Option<SpecSection>) -> FormatSpecBuilder {
        FormatSpec::builder()
            .call(CallShape {
                begin: Marker::id(CALL_BEGIN, "<tool_call>"),
                end: Marker::id(CALL_END, "</tool_call>"),
                section,
                sep: Some(Marker::id(SEP, ":")),
                name_layout: NameLayout::IdThenSep {
                    strip_prefix: "functions.".to_string(),
                    strip_index: true,
                },
            })
            .delivery(Delivery::Id { string_delim: None })
            .argument_syntax(ArgumentSyntax::Json)
    }

    fn json_object_spec(
        section: Option<SpecSection>,
        drop_markers: Vec<String>,
        syntax: ArgumentSyntax,
        ws: JsonWhitespace,
    ) -> FormatSpec {
        FormatSpec::builder()
            .call(CallShape {
                begin: Marker::text("<tool_call>"),
                end: Marker::text("</tool_call>"),
                section,
                sep: None,
                name_layout: NameLayout::JsonObject {
                    name_key: "name".to_string(),
                    args_key: "arguments".to_string(),
                },
            })
            .delivery(Delivery::Text { drop_markers })
            .argument_syntax(syntax)
            .json_whitespace(ws)
            .build()
            .expect("text spec is valid")
    }

    fn text_spec() -> FormatSpec {
        json_object_spec(
            None,
            Vec::new(),
            ArgumentSyntax::Json,
            JsonWhitespace::Compact,
        )
    }

    /// V4.1-style: text-delivered `AttrInvoke` with `attr_parameters` args —
    /// the one shape whose calls block needs no per-call section wrapper.
    fn attr_invoke_spec(section: Option<SpecSection>, drop_markers: Vec<String>) -> FormatSpec {
        FormatSpec::builder()
            .call(CallShape {
                begin: Marker::text("<calls>"),
                end: Marker::text("</calls>"),
                section,
                sep: None,
                name_layout: NameLayout::AttrInvoke {
                    invoke_prefix: "<invoke name=\"".to_string(),
                    invoke_suffix: "\">".to_string(),
                    invoke_close: "</invoke>".to_string(),
                    param_prefix: "<｜DSML｜ parameter name=\"".to_string(),
                    param_type: "\" string=\"".to_string(),
                    param_suffix: "\">".to_string(),
                    param_close: "</｜DSML｜ parameter>".to_string(),
                    seam_ws: 1,
                },
            })
            .delivery(Delivery::Text { drop_markers })
            .argument_syntax(ArgumentSyntax::AttrParameters)
            .build()
            .expect("attr-invoke spec is valid")
    }

    fn tag_json(spec: &FormatSpec, req: &ResolvedRequest) -> String {
        let GrammarPayload::Xgrammar {
            schema_version,
            tag,
            ..
        } = grammar_for(spec, req).expect("fold succeeds");
        assert_eq!(schema_version, SCHEMA_VERSION);
        tag.as_json().to_string()
    }

    fn keys(value: &Value) -> Vec<String> {
        value.as_object().expect("object").keys().cloned().collect()
    }

    /// The schema a kimi-style grammar splices into its first tool's body.
    fn spliced_schema(spec: &FormatSpec, req: &ResolvedRequest) -> Value {
        let doc: Value = serde_json::from_str(&tag_json(spec, req)).unwrap();
        let body = &doc["format"]["tags"][0]["content"]["content"]["elements"][0]["elements"];
        body.as_array()
            .unwrap()
            .iter()
            .find(|n| n["type"] == "json_schema")
            .expect("a json_schema node")["json_schema"]
            .clone()
    }

    #[test]
    fn gemma_auto_single_tool_is_a_token_triggered_tag() {
        let spec = gemma_spec();
        let req = request(
            &spec,
            ToolChoiceMode::Auto,
            vec![tool("get_weather", json!({ "type": "object" }))],
        );
        assert_eq!(
            tag_json(&spec, &req),
            r#"{"format":{"at_least_one":false,"stop_after_first":false,"tags":[{"begin":{"token":100,"type":"token"},"content":{"elements":[{"type":"const_string","value":"call:get_weather"},{"additional_bare_key_terminal":"[^:{}[\\],\\u0000-\\u0020\\u007f-\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000][^:{}[\\]\\u0000-\\u001f\\u007f-\\u009f]*","any_whitespace":false,"bare_key_literal_forbidden":":{}[\\]\\u0000-\\u001f\\u007f-\\u009f","bare_key_pattern_forbidden":" \\t\\n\\r\\f:{}[\\],\\\"\\\\\\u0000-\\u001f\\u007f-\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000","json_schema":{"type":"object"},"max_whitespace_cnt":1,"reject_unsupported":true,"require_object_root":true,"separators":[",",":"],"strict_mode":false,"string_value_delimiter_token":52,"style":"json","type":"json_schema"}],"type":"sequence"},"end":{"token":101,"type":"token"},"type":"tag"}],"trigger_tokens":[100],"type":"token_triggered_tags"},"type":"structural_tag"}"#
        );
    }

    #[test]
    fn gemma_two_tools_emit_two_tags() {
        let spec = gemma_spec();
        let req = request(
            &spec,
            ToolChoiceMode::Auto,
            vec![
                tool("a", json!({ "type": "object" })),
                tool("b", json!({ "type": "object" })),
            ],
        );
        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        let tags = &doc["format"]["tags"];
        assert_eq!(tags.as_array().unwrap().len(), 2);
        assert_eq!(tags[0]["content"]["elements"][0]["value"], "call:a");
        assert_eq!(tags[1]["content"]["elements"][0]["value"], "call:b");
    }

    #[test]
    fn kimi_sectioned_holds_a_call_run_in_its_section_and_a_call_without_one() {
        let spec = kimi_spec();
        let req = request(
            &spec,
            ToolChoiceMode::Auto,
            vec![tool("get_weather", json!({ "type": "object" }))],
        );
        assert_eq!(
            tag_json(&spec, &req),
            r#"{"format":{"at_least_one":false,"stop_after_first":true,"tags":[{"begin":{"token":102,"type":"token"},"content":{"content":{"elements":[{"elements":[{"token":100,"type":"token"},{"type":"const_string","value":"functions.get_weather:"},{"pattern":"[0-9]{1,9}","type":"regex"},{"token":104,"type":"token"},{"any_whitespace":false,"json_schema":{"type":"object"},"max_whitespace_cnt":1,"reject_unsupported":true,"require_object_root":true,"separators":[",",":"],"strict_mode":false,"style":"json","type":"json_schema"},{"token":101,"type":"token"}],"type":"sequence"}],"type":"or"},"type":"plus"},"end":{"token":103,"type":"token"},"type":"tag"},{"begin":{"token":100,"type":"token"},"content":{"elements":[{"elements":[{"elements":[{"type":"const_string","value":"functions.get_weather:"},{"pattern":"[0-9]{1,9}","type":"regex"},{"token":104,"type":"token"},{"any_whitespace":false,"json_schema":{"type":"object"},"max_whitespace_cnt":1,"reject_unsupported":true,"require_object_root":true,"separators":[",",":"],"strict_mode":false,"style":"json","type":"json_schema"}],"type":"sequence"}],"type":"or"},{"content":{"elements":[{"elements":[{"token":101,"type":"token"},{"token":100,"type":"token"},{"type":"const_string","value":"functions.get_weather:"},{"pattern":"[0-9]{1,9}","type":"regex"},{"token":104,"type":"token"},{"any_whitespace":false,"json_schema":{"type":"object"},"max_whitespace_cnt":1,"reject_unsupported":true,"require_object_root":true,"separators":[",",":"],"strict_mode":false,"style":"json","type":"json_schema"}],"type":"sequence"}],"type":"or"},"type":"star"}],"type":"sequence"},"end":{"token":101,"type":"token"},"type":"tag"}],"trigger_tokens":[102,100],"type":"token_triggered_tags"},"type":"structural_tag"}"#
        );
    }

    /// A sectioned run whose end marker is the turn terminator has no per-call
    /// close to delimit it, so its first call would go out without the begin
    /// marker the model writes in front of it. The sectionless shape folds; the
    /// sectioned one is refused rather than folded into a grammar the model's
    /// own output does not match.
    #[test]
    fn a_sectioned_run_whose_end_ends_the_turn_is_rejected_as_unsupported() {
        let tools = vec![tool("get_weather", json!({ "type": "object" }))];
        let turn_end = vec![Marker::id(CALL_END, "</tool_call>")];

        let sectionless = kimi_builder_with_section(None)
            .terminators(turn_end.clone())
            .build()
            .expect("the spec is valid");
        let req = request(&sectionless, ToolChoiceMode::Auto, tools.clone());
        assert!(
            grammar_for(&sectionless, &req).is_ok(),
            "the sectionless run folds"
        );

        let sectioned = kimi_builder()
            .terminators(turn_end)
            .build()
            .expect("the spec is valid");
        let req = request(&sectioned, ToolChoiceMode::Auto, tools);
        assert_eq!(
            grammar_for(&sectioned, &req).unwrap_err(),
            PlanError::Reject(RejectReason::UnsupportedLayout)
        );
    }

    #[test]
    fn synthetic_testmodel_folds_to_the_same_sectioned_grammar() {
        // Same ids and layout as kimi_spec, so it folds to identical bytes: the
        // fold keys on ids and layout, not marker spellings.
        let synthetic = crate::testing::synthetic_spec();
        let kimi = kimi_spec();
        let tools = vec![tool("get_weather", json!({ "type": "object" }))];
        assert_eq!(
            tag_json(
                &synthetic,
                &request(&synthetic, ToolChoiceMode::Auto, tools.clone())
            ),
            tag_json(&kimi, &request(&kimi, ToolChoiceMode::Auto, tools)),
        );
    }

    #[test]
    fn required_choice_sets_at_least_one_and_single_call() {
        let spec = gemma_spec();
        let mut req = request(
            &spec,
            ToolChoiceMode::Required,
            vec![tool("get_weather", json!({ "type": "object" }))],
        );
        req.allow_multiple = false;
        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        assert_eq!(doc["format"]["at_least_one"], true);
        assert_eq!(doc["format"]["stop_after_first"], true);
    }

    /// The reasoning a request resumes inside is the gate's to sit through, not
    /// the grammar's to describe. Expressing it as grammar would need a region
    /// admitting every token, which is the same thing the gate does without
    /// running the matcher over it — and doing both would consume the close
    /// twice.
    #[test]
    fn reasoning_active_suspends_the_gate_and_leaves_the_grammar_alone() {
        let spec = reasoning_spec();
        let req = reasoning_request(&spec, InitialReasoningState::Active);
        let payload = grammar_for(&spec, &req).expect("fold succeeds");

        assert_eq!(payload.gate().suspend_until, vec![TokenId(REASON_CLOSE)]);
        assert_eq!(payload.gate().trigger, vec![TokenId(CALL_BEGIN)]);

        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        assert_eq!(
            doc["format"]["type"], "token_triggered_tags",
            "the grammar begins where the free region ends"
        );
    }

    #[test]
    fn reasoning_inactive_leaves_nothing_to_sit_through() {
        let spec = reasoning_spec();
        let req = reasoning_request(&spec, InitialReasoningState::Inactive);
        let payload = grammar_for(&spec, &req).expect("fold succeeds");

        assert!(payload.gate().suspend_until.is_empty());
        assert_eq!(payload.gate().trigger, vec![TokenId(CALL_BEGIN)]);

        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        assert_eq!(doc["format"]["type"], "token_triggered_tags");
    }

    #[test]
    fn a_schema_under_thinking_admits_an_optional_reasoning_channel() {
        let spec = reasoning_spec();
        let mut req = reasoning_request(&spec, InitialReasoningState::Inactive);
        req.tools.clear();
        req.response_schema = Some(json!({"type": "object"}));

        let payload = grammar_for(&spec, &req).expect("fold succeeds");
        assert!(
            payload.gate().is_immediate(),
            "the region is grammar now, so the gate has nothing to wait for"
        );

        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        let elements = &doc["format"]["elements"];
        assert_eq!(doc["format"]["type"], "sequence");
        assert_eq!(elements[0]["type"], "optional");

        let channel = &elements[0]["content"];
        assert_eq!(channel["type"], "tag");
        assert_eq!(channel["begin"], json!({"type": "token", "token": 200}));
        assert_eq!(channel["end"], json!({"type": "token", "token": 201}));
        assert_eq!(
            channel["content"]["elements"][0],
            json!({
                "type": "any_text",
                "excludes": ["</think>", "<tool_call>", "</tool_call>"]
            }),
            "the body must exclude every token that the parser treats as an exit"
        );

        assert_eq!(elements[1]["type"], "json_schema");
        assert_eq!(elements[1]["json_schema"], json!({"type": "object"}));
    }

    #[test]
    fn a_mandatory_call_under_thinking_admits_an_optional_reasoning_channel() {
        let spec = reasoning_spec();
        let mut req = reasoning_request(&spec, InitialReasoningState::Inactive);
        req.tool_choice = ToolChoiceMode::Required;

        let payload = grammar_for(&spec, &req).expect("fold succeeds");
        assert!(payload.gate().is_immediate());

        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        let elements = &doc["format"]["elements"];
        assert_eq!(doc["format"]["type"], "sequence");
        assert_eq!(elements[0]["type"], "optional");
        assert_eq!(
            elements[0]["content"]["begin"],
            json!({"type": "token", "token": REASON_OPEN})
        );
        // Immediate envelopes encode repetition in the run itself.
        assert_eq!(elements[1]["type"], "plus");

        req.allow_multiple = false;
        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        let run = &doc["format"]["elements"][1];
        assert_eq!(run["type"], "or", "no `plus`: one call only");
        assert_eq!(
            run["elements"][0]["type"], "tag",
            "and a sequence element is not optional, so the call is still forced"
        );
    }

    const REASON_OPEN: u32 = 200;
    const REASON_CLOSE: u32 = 201;

    fn reasoning_spec() -> FormatSpec {
        use crate::spec::{PromptStart, ReasoningDef, ReasoningDefault};
        FormatSpec::builder()
            .call(CallShape {
                begin: Marker::id(CALL_BEGIN, "<tool_call>"),
                end: Marker::id(CALL_END, "</tool_call>"),
                section: None,
                sep: None,
                name_layout: NameLayout::Prefixed {
                    prefix: "call:".to_string(),
                    open: "{".to_string(),
                    close: "}".to_string(),
                },
            })
            .delivery(Delivery::Id {
                string_delim: Some(Marker::id(STRING_DELIM, "\"")),
            })
            .reasoning(ReasoningDef {
                open: Marker::id(REASON_OPEN, "<think>"),
                close: Marker::id(REASON_CLOSE, "</think>"),
                strip_prefix: String::new(),
                strip_suffix: String::new(),
                close_suffix: String::new(),
                close_suffix_optional: false,
                exit_on_call_markers: true,
                default: ReasoningDefault::On,
                prompt_start: PromptStart::PrefilledWhenOn,
            })
            .argument_syntax(ArgumentSyntax::KeyValue)
            .build()
            .expect("reasoning spec is valid")
    }

    fn reasoning_request(
        spec: &FormatSpec,
        initial_state: InitialReasoningState,
    ) -> ResolvedRequest {
        let reasoning = resolve_reasoning(
            spec,
            ReasoningIntent::On,
            &PromptContext {
                token_ids: &[],
                origin: PromptOrigin::Pretokenized,
                explicit_initial_state: Some(initial_state),
            },
        )
        .expect("reasoning resolves");
        ResolvedRequest {
            tool_choice: ToolChoiceMode::Auto,
            reasoning,
            allow_multiple: true,
            parse_tool_calls: true,
            unconstrained_calls: false,
            tools: vec![tool("get_weather", json!({ "type": "object" }))],
            response_schema: None,
        }
    }

    /// The GLM-5.3 frame: token-triggered on the call-open id, each tool one
    /// tag whose content is the bare name followed by a `glm_xml` schema node
    /// that pins no separators of its own — the shape of xgrammar's own
    /// `glm_4_7` builtin, which MAX serves GLM with.
    #[test]
    fn glm5_3_auto_folds_a_token_triggered_glm_xml_frame() {
        let spec = crate::spec_from_json(crate::specs::GLM5_3).expect("the shipped spec is valid");
        let req = request(
            &spec,
            ToolChoiceMode::Auto,
            vec![tool(
                "get_weather",
                json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            )],
        );
        let payload = grammar_for(&spec, &req).expect("fold succeeds");
        assert_eq!(
            payload.gate().trigger,
            vec![TokenId(154_843)],
            "the call-open token id is the trigger"
        );
        assert!(
            payload.gate().suspend_until.is_empty(),
            "an inactive turn needs nothing to sit through"
        );

        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        // The spec's terminators wrap the envelope in an affix sequence.
        assert_eq!(doc["format"]["type"], "sequence");
        let elements = &doc["format"]["elements"];
        let envelope = &elements[0];
        assert_eq!(envelope["type"], "token_triggered_tags");
        assert_eq!(envelope["trigger_tokens"], json!([154_843]));
        assert_eq!(envelope["at_least_one"], false);
        assert_eq!(
            envelope["stop_after_first"], false,
            "parallel calls allowed"
        );
        let tag = &envelope["tags"][0];
        assert_eq!(tag["begin"], json!({"type": "token", "token": 154_843}));
        assert_eq!(tag["end"], json!({"type": "token", "token": 154_844}));
        let body = &tag["content"]["elements"];
        assert_eq!(
            body[0],
            json!({"type": "const_string", "value": "get_weather"})
        );
        let schema_node = &body[1];
        assert_eq!(schema_node["type"], "json_schema");
        assert_eq!(schema_node["style"], "glm_xml");
        assert_eq!(schema_node["require_object_root"], true);
        assert_eq!(schema_node["any_whitespace"], true);
        assert_eq!(
            schema_node["any_order"], true,
            "the model writes argument keys in its own order"
        );
        assert!(
            schema_node.get("separators").is_none(),
            "the glm_xml style pins no separators, as xgrammar's builtin does"
        );
        assert_eq!(
            schema_node["max_whitespace_cnt"], 1,
            "the glm_xml style still caps whitespace runs, as xgrammar's builtin does"
        );
        assert_eq!(
            schema_node["json_schema"],
            json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            "the tool's schema is spliced verbatim"
        );
        // The optional terminator alternation: the three checkpoint eos ids.
        assert_eq!(elements[1]["type"], "optional");
        assert_eq!(
            elements[1]["content"]["elements"],
            json!([
                {"type": "token", "token": 154_820},
                {"type": "token", "token": 154_827},
                {"type": "token", "token": 154_829},
            ])
        );
    }

    /// A turn that begins inside the reasoning block is the gate's to sit
    /// through — the reasoning close token is the suspend id — unless the call
    /// is forced. The parser also ends the reasoning at a call open or a
    /// terminator, which a gate waiting for the close never sees, so a forced
    /// grammar takes the rest of the reasoning into itself and admits the close
    /// as its only exit, then the call.
    #[test]
    fn glm5_3_reasoning_active_suspends_the_gate_unless_the_call_is_forced() {
        let spec = crate::spec_from_json(crate::specs::GLM5_3).expect("the shipped spec is valid");
        let mut req = request(
            &spec,
            ToolChoiceMode::Auto,
            vec![tool("get_weather", json!({"type": "object"}))],
        );
        req.reasoning.initial_state = InitialReasoningState::Active;
        req.reasoning.mode = ReasoningMode::On;

        let payload = grammar_for(&spec, &req).expect("fold succeeds");
        assert_eq!(
            payload.gate().suspend_until,
            vec![TokenId(154_842)],
            "the reasoning close token is what the gate sits through"
        );
        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        assert_eq!(
            doc["format"]["elements"][0]["type"], "token_triggered_tags",
            "no reasoning prefix: the trigger carries the free region"
        );

        let mut forced = request(
            &spec,
            ToolChoiceMode::Required,
            vec![tool("get_weather", json!({"type": "object"}))],
        );
        forced.reasoning.initial_state = InitialReasoningState::Active;
        forced.reasoning.mode = ReasoningMode::On;
        forced.allow_multiple = false;
        let payload = grammar_for(&spec, &forced).expect("fold succeeds");
        assert!(
            payload.gate().is_immediate(),
            "the grammar starts at the first token: {:?}",
            payload.gate()
        );
        let json = tag_json(&spec, &forced);
        let doc: Value = serde_json::from_str(&json).unwrap();
        let reasoning = &doc["format"]["elements"][0]["elements"];
        assert_eq!(reasoning[0]["type"], "any_text");
        let excludes = reasoning[0]["excludes"].as_array().expect("exits excluded");
        for exit in ["</think>", "<tool_call>", "</tool_call>"] {
            assert!(excludes.contains(&json!(exit)), "{exit} ends the reasoning");
        }
        assert_eq!(
            reasoning[1],
            json!({"type": "token", "token": 154_842}),
            "the close is the reasoning's one exit"
        );
        assert!(
            !json.contains("token_triggered_tags"),
            "the call follows the close at once: {json}"
        );
    }

    /// A `response_format` on this surface takes the generic any-whitespace
    /// JSON node, unchanged by the GLM style.
    #[test]
    fn glm5_3_response_format_is_any_whitespace_json() {
        let spec = crate::spec_from_json(crate::specs::GLM5_3).expect("the shipped spec is valid");
        let req = ResolvedRequest {
            tool_choice: ToolChoiceMode::None,
            reasoning: request(&spec, ToolChoiceMode::None, vec![]).reasoning,
            allow_multiple: false,
            parse_tool_calls: false,
            unconstrained_calls: false,
            tools: vec![],
            response_schema: Some(json!({"type": "object", "properties": {}})),
        };
        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        assert_eq!(doc["format"]["type"], "json_schema");
        assert_eq!(doc["format"]["style"], "json");
        assert_eq!(doc["format"]["any_whitespace"], true);
        assert_eq!(
            doc["format"]["max_whitespace_cnt"],
            RESPONSE_MAX_WHITESPACE_RUN
        );
        assert!(doc["format"].get("separators").is_none());
        assert!(
            doc["format"].get("any_order").is_none(),
            "only glm_xml tool arguments take any key order"
        );
    }

    #[test]
    fn args_schema_is_spliced_verbatim() {
        let spec = kimi_spec();
        let schema = json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"],
        });
        let req = request(
            &spec,
            ToolChoiceMode::Auto,
            vec![tool("get_weather", schema.clone())],
        );
        assert_eq!(spliced_schema(&spec, &req), schema);
    }

    /// A template that sorts its arguments gets a grammar listing every
    /// object's properties sorted, since the backend emits them in schema
    /// order.
    #[test]
    fn a_sorted_key_order_lists_tool_properties_sorted() {
        let schema = json!({
            "type": "object",
            "properties": {"units": {"type": "string"}, "city": {"type": "string"}},
        });
        let property_order = |order: JsonKeyOrder| {
            let spec = kimi_builder()
                .json_key_order(order)
                .build()
                .expect("the spec is valid");
            let req = request(
                &spec,
                ToolChoiceMode::Auto,
                vec![tool("get_weather", schema.clone())],
            );
            keys(&spliced_schema(&spec, &req)["properties"])
        };
        assert_eq!(property_order(JsonKeyOrder::Declared), ["units", "city"]);
        assert_eq!(property_order(JsonKeyOrder::Sorted), ["city", "units"]);
    }

    #[test]
    fn response_format_only_emits_a_bare_json_schema() {
        let spec = gemma_spec();
        let schema = json!({ "type": "object", "properties": {} });
        let req = ResolvedRequest {
            tool_choice: ToolChoiceMode::None,
            reasoning: request(&spec, ToolChoiceMode::None, vec![]).reasoning,
            allow_multiple: false,
            parse_tool_calls: false,
            unconstrained_calls: false,
            tools: vec![],
            response_schema: Some(schema.clone()),
        };
        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        assert_eq!(doc["format"]["type"], "json_schema");
        assert_eq!(doc["format"]["json_schema"], schema);
        assert_eq!(doc["format"]["style"], "json");
        // A response_format describes the whole answer, so `{"type": "array"}`
        // is a schema someone can legitimately ask for. Only tool arguments have
        // nowhere to put a non-object.
        assert_eq!(doc["format"]["require_object_root"], false);
        assert_eq!(doc["format"]["any_whitespace"], true);
        assert_eq!(
            doc["format"]["max_whitespace_cnt"],
            RESPONSE_MAX_WHITESPACE_RUN
        );
        assert!(doc["format"].get("separators").is_none());
    }

    #[test]
    fn sectionless_tools_beside_a_response_schema_are_not_triggered() {
        fn has_node(value: &Value, node_type: &str) -> bool {
            match value {
                Value::Array(values) => values.iter().any(|value| has_node(value, node_type)),
                Value::Object(object) => {
                    object.get("type").and_then(Value::as_str) == Some(node_type)
                        || object.values().any(|value| has_node(value, node_type))
                }
                _ => false,
            }
        }

        for spec in [gemma_spec(), qwen_spec()] {
            for allow_multiple in [false, true] {
                let mut req = request(
                    &spec,
                    ToolChoiceMode::Auto,
                    vec![tool("get_weather", json!({ "type": "object" }))],
                );
                req.allow_multiple = allow_multiple;
                req.response_schema = Some(json!({ "type": "object" }));

                let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
                assert!(!has_node(&doc, "triggered_tags"), "{doc}");
                assert!(!has_node(&doc, "token_triggered_tags"), "{doc}");
            }
        }
    }

    #[test]
    fn tool_arguments_still_require_an_object_root() {
        let spec = gemma_spec();
        let req = request(
            &spec,
            ToolChoiceMode::Auto,
            vec![tool("get_weather", json!({ "type": "object" }))],
        );
        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        let node = &doc["format"]["tags"][0]["content"]["elements"][1];
        assert_eq!(node["type"], "json_schema");
        assert_eq!(node["require_object_root"], true);
    }

    #[test]
    fn a_json_object_text_layout_folds_a_call_per_tool() {
        let spec = text_spec();
        let req = request(
            &spec,
            ToolChoiceMode::Auto,
            vec![tool("get_weather", json!({ "type": "object" }))],
        );
        let frame =
            call_frame(&spec, &req, &BTreeSet::new()).expect("the json_object layout folds");
        // One body per tool: the seam the template writes after `begin`, the
        // frame's opening literal (the name and the arguments key as const
        // strings), the arguments' own `json_schema` node, the closing
        // literal, and the seam before `end` — the shape `call_body` gives an
        // id-span `json_frame`, so the tool schema's local references resolve
        // against the arguments schema, not the frame around it.
        assert_eq!(frame.bodies.len(), 1);
        let elements = &frame.bodies[0];
        assert_eq!(
            elements,
            &vec![
                bounded_whitespace(1),
                const_string(r#"{"name":"get_weather","arguments":"#),
                json_schema_node(
                    req.tools[0].parameters.as_ref(),
                    StyleEncoding::Json,
                    JsonWhitespace::Compact,
                    Root::Object,
                ),
                const_string("}"),
                bounded_whitespace(1),
            ]
        );
    }

    /// The frame's own separators follow the document's `json_whitespace`, and
    /// each call marker takes the template's bounded seam, so a `spaced`
    /// document admits `<tool_call>\n{"name": "f", "arguments": {…}}\n</tool_call>`
    /// rather than the compact spelling no checkpoint writes.
    #[test]
    fn a_json_object_text_layout_follows_the_documents_json_whitespace() {
        for (ws, open, separators) in [
            (
                JsonWhitespace::Compact,
                r#"{"name":"get_weather","arguments":"#,
                json!([",", ":"]),
            ),
            (
                JsonWhitespace::Spaced,
                r#"{"name": "get_weather", "arguments": "#,
                json!([", ", ": "]),
            ),
        ] {
            let spec = json_object_spec(None, Vec::new(), ArgumentSyntax::Json, ws);
            let req = request(
                &spec,
                ToolChoiceMode::Auto,
                vec![tool("get_weather", json!({ "type": "object" }))],
            );
            let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
            let tag = &doc["format"]["tags"][0];
            assert_eq!(tag["begin"], "<tool_call>", "{ws:?}");
            assert_eq!(tag["end"], "</tool_call>", "{ws:?}");
            let elements = tag["content"]["elements"].as_array().unwrap();
            assert_eq!(
                elements
                    .iter()
                    .map(|element| element["type"].as_str().unwrap_or("-"))
                    .collect::<Vec<_>>(),
                [
                    "regex",
                    "const_string",
                    "json_schema",
                    "const_string",
                    "regex",
                ],
                "{ws:?}"
            );
            assert_eq!(elements[0], bounded_whitespace(1), "{ws:?}");
            assert_eq!(elements[1]["value"], open, "{ws:?}");
            assert_eq!(elements[3]["value"], "}", "{ws:?}");
            assert_eq!(elements[4], bounded_whitespace(1), "{ws:?}");
            // The arguments object spells its own members the same way.
            assert_eq!(elements[2]["separators"], separators, "{ws:?}");
        }
    }

    /// The shipped Qwen3-VL document is `spaced`, and its call markers arrive
    /// as text, so its grammar is what the checkpoint's template writes.
    #[test]
    fn the_qwen3_vl_document_admits_the_template_seams() {
        let spec = crate::spec_from_json(crate::specs::QWEN3_VL)
            .expect("the shipped Qwen3-VL spec is valid");
        assert_eq!(spec.json_whitespace(), JsonWhitespace::Spaced);
        let req = request(
            &spec,
            ToolChoiceMode::Auto,
            vec![tool("get_weather", json!({ "type": "object" }))],
        );
        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        // The turn terminator wraps the call frame in a sequence, so the tag
        // node is the first element's.
        let elements = doc["format"]["elements"][0]["tags"][0]["content"]["elements"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(elements[0], bounded_whitespace(1));
        assert_eq!(
            elements[1]["value"],
            r#"{"name": "get_weather", "arguments": "#
        );
        assert_eq!(elements[3]["value"], "}");
        assert_eq!(elements[4], bounded_whitespace(1));
    }

    /// A tool the policy leaves non-strict keeps its envelope alone: any JSON
    /// object as its arguments, not the schema the request declared.
    #[test]
    fn a_json_object_text_layout_gives_a_lenient_tool_its_envelope_alone() {
        let spec = text_spec();
        let parameters =
            json!({ "type": "object", "properties": { "city": { "type": "string" } } });
        let req = request(
            &spec,
            ToolChoiceMode::Auto,
            vec![tool("get_weather", parameters.clone())],
        );
        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        assert_eq!(
            doc["format"]["tags"][0]["content"]["elements"][2]["json_schema"], parameters,
            "a strict tool keeps its own schema"
        );
        let lenient = BTreeSet::from(["get_weather".to_string()]);
        let frame = call_frame(&spec, &req, &lenient).expect("the json_object layout folds");
        assert_eq!(
            frame.bodies[0][2]["json_schema"],
            json!({ "type": "object" }),
            "a lenient tool's arguments are any JSON object"
        );
    }

    /// The fold refuses what the parser refuses: a `JsonObject` text frame has
    /// no section or dropped marker. Its arguments are JSON by construction,
    /// so a document cannot pair them with another syntax at all.
    #[test]
    fn a_json_object_layout_outside_its_frame_or_syntax_is_refused() {
        let weather = || vec![tool("get_weather", json!({ "type": "object" }))];
        let refuses = |spec: &FormatSpec, what: &str| {
            let req = request(spec, ToolChoiceMode::Auto, weather());
            assert_eq!(
                grammar_for(spec, &req).unwrap_err(),
                PlanError::Reject(RejectReason::UnsupportedLayout),
                "{what}: the fold"
            );
            let seed = crate::plan::ParserSeed::without_value_plans(
                ReasoningMode::Off,
                InitialReasoningState::Inactive,
                true,
            );
            assert!(
                matches!(
                    crate::parser_for(spec, &seed),
                    Err(crate::parse::ParserSupportError::UnsupportedTopology)
                ),
                "{what}: the parser"
            );
        };
        refuses(
            &json_object_spec(
                Some(SpecSection {
                    begin: Marker::text("<tool_call>"),
                    end: Marker::text("</tool_call>"),
                }),
                Vec::new(),
                ArgumentSyntax::Json,
                JsonWhitespace::Compact,
            ),
            "a section",
        );
        refuses(
            &json_object_spec(
                None,
                vec!["<drop>".to_string()],
                ArgumentSyntax::Json,
                JsonWhitespace::Compact,
            ),
            "dropped markers",
        );
        // The frame reads JSON and nothing else. The builder refuses any
        // other pair, so neither the fold's own check nor the parser's can be
        // reached by a document.
        assert_eq!(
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
                .argument_syntax(ArgumentSyntax::ParameterTags)
                .build()
                .unwrap_err(),
            crate::spec::SpecError::ArgumentSyntaxLayoutMismatch
        );
    }

    #[test]
    fn a_json_object_text_layout_folds_a_response_schema() {
        let spec = text_spec();
        let req = ResolvedRequest {
            tool_choice: ToolChoiceMode::None,
            reasoning: request(&spec, ToolChoiceMode::None, vec![]).reasoning,
            allow_multiple: false,
            parse_tool_calls: false,
            unconstrained_calls: false,
            tools: vec![],
            response_schema: Some(json!({ "type": "object" })),
        };
        assert!(
            grammar_for(&spec, &req).is_ok(),
            "a json_object layout folds a bare response schema"
        );
    }

    #[test]
    fn an_attr_invoke_layout_with_a_section_is_rejected_as_unsupported() {
        // The parser refuses the same document (`UnsupportedTopology`): the
        // calls block is the only wrapper this shape has, so an explicit
        // section would double-frame it. The fold refuses the same document
        // rather than folding a grammar that omits the section the
        // document's own template writes.
        let plain = attr_invoke_spec(None, Vec::new());
        let req = request(
            &plain,
            ToolChoiceMode::Auto,
            vec![tool("get_weather", json!({ "type": "object" }))],
        );
        assert!(
            grammar_for(&plain, &req).is_ok(),
            "the sectionless shape folds"
        );

        let sectioned = attr_invoke_spec(
            Some(SpecSection {
                begin: Marker::text("<calls>"),
                end: Marker::text("</calls>"),
            }),
            Vec::new(),
        );
        let req = request(
            &sectioned,
            ToolChoiceMode::Auto,
            vec![tool("get_weather", json!({ "type": "object" }))],
        );
        assert_eq!(
            grammar_for(&sectioned, &req).unwrap_err(),
            PlanError::Reject(RejectReason::UnsupportedLayout)
        );

        let dropping = attr_invoke_spec(None, vec!["<drop>".to_string()]);
        let req = request(
            &dropping,
            ToolChoiceMode::Auto,
            vec![tool("get_weather", json!({ "type": "object" }))],
        );
        assert_eq!(
            grammar_for(&dropping, &req).unwrap_err(),
            PlanError::Reject(RejectReason::UnsupportedLayout)
        );
    }

    /// The backend writes each DSML style's parameter tags itself, so the
    /// style follows the document's spelling, and an unknown one has no
    /// grammar rather than one whose parameters the parser cannot read.
    #[test]
    fn the_dsml_style_follows_the_documents_parameter_tags() {
        let weather = || vec![tool("get_weather", json!({ "type": "object" }))];
        for (document, style) in [
            (crate::specs::DEEPSEEK_V41, "deepseek_v41_xml"),
            (crate::specs::DEEPSEEK_V4, "deepseek_v4_xml"),
        ] {
            let spec = crate::spec_from_json(document).expect("a shipped spec is valid");
            let req = request(&spec, ToolChoiceMode::Auto, weather());
            assert!(tag_json(&spec, &req).contains(&format!("\"style\":\"{style}\"")));
        }
        let foreign = crate::spec_from_json(
            &crate::specs::DEEPSEEK_V4
                .replace("<｜DSML｜parameter name=", "<param name=")
                .replace("</｜DSML｜parameter>", "</param>"),
        )
        .expect("the respelled document is valid");
        let req = request(&foreign, ToolChoiceMode::Auto, weather());
        assert_eq!(
            grammar_for(&foreign, &req).unwrap_err(),
            PlanError::Reject(RejectReason::UnsupportedLayout)
        );
    }

    fn qwen_spec() -> FormatSpec {
        crate::spec_from_json(crate::specs::QWEN3_5).expect("the shipped Qwen 3.5 spec is valid")
    }

    /// A request against a text-delivered spec at a stated reasoning state. The
    /// state is supplied because a template that prefills its reasoning open
    /// leaves a pretokenized prompt no other way to say the block is closed.
    fn text_request(
        spec: &FormatSpec,
        intent: ReasoningIntent,
        initial_state: InitialReasoningState,
        tool_choice: ToolChoiceMode,
    ) -> ResolvedRequest {
        let reasoning = resolve_reasoning(
            spec,
            intent,
            &PromptContext {
                token_ids: &[],
                origin: PromptOrigin::Pretokenized,
                explicit_initial_state: Some(initial_state),
            },
        )
        .expect("reasoning resolves");
        ResolvedRequest {
            tool_choice,
            reasoning,
            allow_multiple: false,
            parse_tool_calls: true,
            unconstrained_calls: false,
            tools: vec![tool("get_weather", json!({ "type": "object" }))],
            response_schema: None,
        }
    }

    /// Qwen's document carries a turn terminator, so its `format` is always the
    /// affix sequence `[prologue?, envelope, optional(terminator)]`.
    fn qwen_parts(doc: &Value) -> &Vec<Value> {
        assert_eq!(doc["format"]["type"], "sequence");
        doc["format"]["elements"]
            .as_array()
            .expect("the affix sequence has elements")
    }

    fn qwen_envelope(doc: &Value) -> &Value {
        let parts = qwen_parts(doc);
        &parts[parts.len() - 2]
    }

    fn qwen_prologue(doc: &Value) -> Option<&Value> {
        let parts = qwen_parts(doc);
        (parts.len() == 3).then(|| &parts[0])
    }

    #[test]
    fn a_text_envelope_triggers_on_a_string_and_frames_its_tags_with_bare_strings() {
        let spec = qwen_spec();
        let req = text_request(
            &spec,
            ReasoningIntent::Off,
            InitialReasoningState::Inactive,
            ToolChoiceMode::Auto,
        );
        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        assert!(qwen_prologue(&doc).is_none(), "reasoning is off");
        let envelope = qwen_envelope(&doc);

        assert_eq!(envelope["type"], "triggered_tags");
        assert_eq!(envelope["triggers"], json!(["<tool_call>"]));
        assert!(envelope["trigger_tokens"].is_null());

        let tag = &envelope["tags"][0];
        // Bare JSON strings, not `const_string` nodes: `ParseTagFormat` reads an
        // object as a token format and fails.
        assert_eq!(tag["begin"], json!("<tool_call>"));
        assert_eq!(tag["end"], json!("</tool_call>"));
    }

    #[test]
    fn a_qwen_tag_body_preserves_the_version_one_function_seams() {
        let spec = qwen_spec();
        let req = text_request(
            &spec,
            ReasoningIntent::Off,
            InitialReasoningState::Inactive,
            ToolChoiceMode::Auto,
        );
        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        let body = &qwen_envelope(&doc)["tags"][0]["content"]["elements"];
        for seam in [&body[0], &body[2], &body[5]] {
            assert_eq!(seam["type"], "regex");
            assert_eq!(seam["pattern"], r"[ \t\n\r]{0,1}");
        }
        assert_eq!(body[1]["value"], "<function=get_weather>");
        assert_eq!(body[3]["type"], "json_schema");
        assert_eq!(body[3]["style"], "qwen_xml");
        assert_eq!(body[4]["value"], "</function>");
    }

    #[test]
    fn the_reasoning_prologue_follows_the_resolved_state() {
        let spec = qwen_spec();
        let cases = [
            (
                ReasoningIntent::On,
                InitialReasoningState::Active,
                Some("sequence"),
            ),
            (ReasoningIntent::Off, InitialReasoningState::Inactive, None),
            (
                ReasoningIntent::On,
                InitialReasoningState::Inactive,
                Some("optional"),
            ),
            (
                ReasoningIntent::Adaptive,
                InitialReasoningState::ModelDecides,
                Some("optional"),
            ),
        ];
        for (intent, initial_state, expected) in cases {
            let req = text_request(&spec, intent, initial_state, ToolChoiceMode::Auto);
            let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
            assert_eq!(
                qwen_prologue(&doc).map(|node| node["type"].as_str().unwrap()),
                expected,
                "{intent:?} / {initial_state:?}"
            );
        }
    }

    #[test]
    fn the_active_prologue_spells_out_the_close_and_its_suffix() {
        let spec = qwen_spec();
        let req = text_request(
            &spec,
            ReasoningIntent::On,
            InitialReasoningState::Active,
            ToolChoiceMode::Required,
        );
        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        let prologue = qwen_prologue(&doc).expect("an active turn carries one");
        assert_eq!(prologue["type"], "sequence");
        assert_eq!(
            prologue["elements"],
            json!([
                {
                    "type": "any_text",
                    "excludes": ["</think>", "<tool_call>", "</tool_call>", "<|im_end|>"],
                },
                {"type": "const_string", "value": "</think>"},
                {"type": "const_string", "value": "\n\n"},
            ])
        );
    }

    #[test]
    fn a_sections_markers_are_part_of_the_reasoning_regions_excludes() {
        let mut document: Value = serde_json::from_str(crate::specs::QWEN3_5).unwrap();
        document["call"]["section"] =
            json!({"begin": {"text": "<tool_calls>"}, "end": {"text": "</tool_calls>"}});
        let spec = crate::spec_from_json(&document.to_string()).expect("a valid sectioned spec");
        let reasoning = spec.reasoning().expect("qwen reasons");

        assert_eq!(
            region_excludes(&spec, reasoning, true),
            [
                "</think>",
                "<tool_call>",
                "</tool_call>",
                "<tool_calls>",
                "</tool_calls>",
                "<|im_end|>",
            ]
        );
        assert_eq!(
            grammar_for(
                &spec,
                &text_request(
                    &spec,
                    ReasoningIntent::On,
                    InitialReasoningState::Active,
                    ToolChoiceMode::Required,
                )
            )
            .unwrap_err(),
            PlanError::Reject(RejectReason::UnsupportedLayout),
            "which is why the arm above is unexercised end to end",
        );
    }

    #[test]
    fn id_delivered_exits_are_excluded_from_text_reasoning_too() {
        let spec = reasoning_spec();
        let reasoning = spec.reasoning().expect("it reasons");
        assert!(spec.call_begin().token_id().is_some());
        assert_eq!(
            region_excludes(&spec, reasoning, true),
            ["</think>", "<tool_call>", "</tool_call>"]
        );
    }

    fn qwen_spec_excluding(excludes: Value) -> FormatSpec {
        let mut document: Value = serde_json::from_str(crate::specs::QWEN3_5).unwrap();
        document["content_in_tool_turn_excludes"] = excludes;
        crate::spec_from_json(&document.to_string()).expect("a valid spec")
    }

    #[test]
    fn content_in_tool_turn_excludes_stay_out_of_the_reasoning_regions_excludes() {
        let spec = qwen_spec_excluding(json!(["<invoke", "</invoke>"]));
        let reasoning = spec.reasoning().expect("qwen reasons");

        // A thought may quote a foreign envelope; only what closes it is held out.
        assert_eq!(
            region_excludes(&spec, reasoning, true),
            ["</think>", "<tool_call>", "</tool_call>", "<|im_end|>"]
        );
    }

    #[test]
    fn content_in_tool_turn_excludes_hold_the_text_beside_a_triggered_call() {
        let spec = qwen_spec_excluding(json!(["<invoke", "</invoke>"]));
        for tool_choice in [ToolChoiceMode::Auto, ToolChoiceMode::Required] {
            let req = text_request(
                &spec,
                ReasoningIntent::On,
                InitialReasoningState::Active,
                tool_choice,
            );
            let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
            assert_eq!(
                qwen_envelope(&doc)["excludes"],
                json!(["<invoke", "</invoke>"]),
                "{tool_choice:?}"
            );
        }

        let spec = qwen_spec();
        let req = text_request(
            &spec,
            ReasoningIntent::On,
            InitialReasoningState::Active,
            ToolChoiceMode::Auto,
        );
        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        assert!(
            qwen_envelope(&doc).get("excludes").is_none(),
            "a spec that names none leaves the frame as it was"
        );
    }

    #[test]
    fn a_response_schema_leaves_no_content_for_the_excludes_to_hold() {
        let spec = qwen_spec_excluding(json!(["</invoke>"]));
        let mut req = text_request(
            &spec,
            ReasoningIntent::On,
            InitialReasoningState::Active,
            ToolChoiceMode::Auto,
        );
        req.response_schema = Some(json!({"type": "object"}));
        assert!(!tag_json(&spec, &req).contains("</invoke>"));
    }

    #[test]
    fn a_forced_text_call_keeps_its_prologue_and_drops_its_free_region() {
        let spec = qwen_spec();
        let req = text_request(
            &spec,
            ReasoningIntent::On,
            InitialReasoningState::Active,
            ToolChoiceMode::Required,
        );
        let payload = grammar_for(&spec, &req).expect("fold succeeds");
        assert!(
            payload.gate().is_immediate(),
            "no text marker has an id, so the gate has nothing to carry"
        );

        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        let envelope = qwen_envelope(&doc);
        assert_eq!(envelope["at_least_one"], true);
        assert_eq!(envelope["stop_after_first"], true);
    }

    #[test]
    fn an_id_delivered_reasoning_close_keeps_the_prologue_out_of_the_grammar() {
        let spec = reasoning_spec();
        let req = reasoning_request(&spec, InitialReasoningState::Active);
        assert!(reasoning_prologue(&spec, &req).is_none());
    }

    /// MiniMax-M3's template omits a `null` argument, so its arguments node
    /// asks the backend to let a required nullable member be left out, and
    /// passes the client's schema through unchanged (AGENT-920).
    #[test]
    fn a_namespace_xml_node_lets_nullable_members_be_omitted() {
        let schema = json!({
            "type": "object",
            "properties": {"a": {"type": ["string", "null"]}, "b": {"type": "integer"}},
            "required": ["a", "b"]
        });
        let node = json_schema_node(
            Some(&schema),
            StyleEncoding::NamespaceXml {
                tag_prefix: "]<]minimax[>[",
            },
            JsonWhitespace::Compact,
            Root::Object,
        );
        assert_eq!(node["xml_nullable_members_optional"], true);
        assert_eq!(node["json_schema"]["required"], json!(["a", "b"]));
        assert!(node.get("xml_python_literals").is_none());
    }

    /// A `| string` template's arguments node asks the backend for Python
    /// literals, on a top-level object only; a `tojson` template's does not,
    /// and neither rewrites the client's schema (AGENT-920).
    #[test]
    fn python_literals_follow_the_spec_on_a_top_level_parameter_tags_object() {
        let schema = json!({
            "type": "object",
            "properties": {"n": {"type": ["integer", "null"]}}
        });
        let node = |python_literals, root| {
            json_schema_node(
                Some(&schema),
                StyleEncoding::ParameterTags {
                    python_literals,
                    value_seam: ValueSeam::OneWhitespace,
                },
                JsonWhitespace::Compact,
                root,
            )
        };
        let on = node(true, Root::Object);
        assert_eq!(on["xml_python_literals"], true);
        assert_eq!(on["json_schema"], schema);
        assert!(on.get("xml_nullable_members_optional").is_none());
        assert!(
            node(false, Root::Object)
                .get("xml_python_literals")
                .is_none()
        );
        assert!(node(true, Root::Any).get("xml_python_literals").is_none());
    }

    /// The spec decides the flag: Qwen 3.5 renders with `| string`, MiMo-V2
    /// with `tojson`.
    #[test]
    fn the_spec_decides_whether_parameter_tags_take_python_literals() {
        let qwen = crate::spec_from_json(crate::specs::QWEN3_5).expect("the shipped spec is valid");
        let mimo = crate::spec_from_json(crate::specs::MIMO_V2).expect("the shipped spec is valid");
        assert!(matches!(
            text_style(&qwen),
            Ok(StyleEncoding::ParameterTags {
                python_literals: true,
                ..
            })
        ));
        assert!(matches!(
            text_style(&mimo),
            Ok(StyleEncoding::ParameterTags {
                python_literals: false,
                ..
            })
        ));
    }

    /// The backend frames a `parameter_tags` value with whitespace a Qwen
    /// reader strips. MiMo-V2's reader keeps every byte, so its node asks for
    /// values framed with none, and Qwen 3.5's node is unchanged.
    #[test]
    fn the_spec_value_seam_decides_whether_values_are_framed_with_whitespace() {
        let schema = json!({"type": "object", "properties": {"s": {"type": "string"}}});
        let node = |document| {
            let spec = crate::spec_from_json(document).expect("the shipped spec is valid");
            let style = text_style(&spec).expect("parameter_tags has a text style");
            json_schema_node(Some(&schema), style, JsonWhitespace::Compact, Root::Object)
        };
        assert_eq!(node(crate::specs::MIMO_V2)["xml_value_framing_kept"], true);
        assert!(
            node(crate::specs::QWEN3_5)
                .get("xml_value_framing_kept")
                .is_none()
        );
    }

    fn minimax_spec() -> FormatSpec {
        crate::spec_from_json(crate::specs::MINIMAX_M3)
            .expect("the shipped MiniMax-M3 spec is valid")
    }

    /// GLM-5.3 and MiniMax-M3 both declare their markers non-special, but
    /// only M3 opens calls on a namespace the tokenizer can spell as bytes.
    /// GLM keeps its token trigger and its reasoning-close gate; M3 triggers
    /// on the namespace text and enforces its reasoning exit from token zero.
    #[test]
    fn only_a_text_opened_section_batch_trades_token_triggers_for_text() {
        let glm = crate::spec_from_json(crate::specs::GLM5_3).expect("the shipped spec is valid");
        let m3 = minimax_spec();
        for (spec, trigger, suspend_until) in [
            (&glm, vec![TokenId(154_843)], vec![TokenId(154_842)]),
            (&m3, Vec::new(), Vec::new()),
        ] {
            let mut req = request(
                spec,
                ToolChoiceMode::Auto,
                vec![tool("get_weather", json!({"type": "object"}))],
            );
            req.reasoning.initial_state = InitialReasoningState::Active;
            req.reasoning.mode = ReasoningMode::On;
            let payload = grammar_for(spec, &req).expect("fold succeeds");
            assert_eq!(payload.gate().trigger, trigger);
            assert_eq!(payload.gate().suspend_until, suspend_until);
        }
    }

    /// The whole section is one tag the namespace token opens: its own begin
    /// token, a bounded seam, the invokes, and the namespace that leads its end
    /// token. Each invoke is spelled as the template writes it.
    #[test]
    fn a_section_batch_uses_a_text_namespace_trigger_and_holds_every_invoke() {
        let spec = minimax_spec();
        let req = request(
            &spec,
            ToolChoiceMode::Auto,
            vec![tool("get_weather", json!({ "type": "object" }))],
        );
        let payload = grammar_for(&spec, &req).expect("fold succeeds");
        assert!(payload.gate().trigger.is_empty());

        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        let envelope = &doc["format"]["elements"][0];
        assert_eq!(envelope["type"], "triggered_tags");
        assert_eq!(envelope["triggers"], json!([MINIMAX_M3_NS]));
        assert_eq!(envelope["stop_after_first"], true, "one section per turn");
        let section = &envelope["tags"][0];
        assert_eq!(section["begin"], json!(MINIMAX_M3_NS));
        assert_eq!(section["end"], json!({"type": "token", "token": 200_053}));

        let body = &section["content"]["elements"];
        assert_eq!(body[0], json!({"type": "token", "token": 200_052}));
        assert_eq!(body[1]["pattern"], r"[ \t\n\r]{0,1}");
        assert_eq!(body[2]["type"], "plus", "auto admits several invokes");
        assert_eq!(
            body[3],
            json!({"type": "const_string", "value": MINIMAX_M3_NS})
        );

        let invoke = &body[2]["content"]["elements"][0]["elements"];
        assert_eq!(
            invoke[0],
            json!({"type": "const_string", "value": MINIMAX_M3_NS})
        );
        assert_eq!(invoke[1]["value"], "<invoke name=\"get_weather\">");
        assert_eq!(invoke[2]["style"], "minimax_m3_xml");
        assert_eq!(invoke[2]["xml_tag_prefix"], "]<]minimax[>[");
        assert_eq!(invoke[2]["require_object_root"], true);
        assert_eq!(invoke[2]["xml_require_paired_tags"], true);
        assert_eq!(
            invoke[3],
            json!({"type": "const_string", "value": MINIMAX_M3_NS})
        );
        assert_eq!(invoke[4]["value"], "</invoke>");
        assert_eq!(invoke[5]["pattern"], r"[ \t\n\r]{0,1}");

        assert_eq!(
            doc["format"]["elements"][1],
            json!({"type": "optional", "content": {"type": "token", "token": 200_020}}),
            "`[e~[` may end the turn after the section"
        );
    }

    #[test]
    fn only_namespace_xml_opts_into_paired_member_tags_and_json_leaves() {
        let schema = json!({
            "type": "object",
            "properties": {"m": {
                "type": "object",
                "additionalProperties": {"type": "integer"}
            }}
        });
        for style in [
            StyleEncoding::Json,
            StyleEncoding::ParameterTags {
                python_literals: false,
                value_seam: ValueSeam::OneWhitespace,
            },
            StyleEncoding::GlmXml(GlmXmlDialect::Glm, None),
            StyleEncoding::KeyValue {
                delim_token: STRING_DELIM,
            },
            StyleEncoding::NamespaceXml {
                tag_prefix: MINIMAX_M3_NS,
            },
        ] {
            let node =
                json_schema_node(Some(&schema), style, JsonWhitespace::Compact, Root::Object);
            let paired = matches!(style, StyleEncoding::NamespaceXml { .. });
            assert_eq!(
                node["xml_require_paired_tags"].as_bool(),
                paired.then_some(true)
            );
            assert_eq!(
                node["json_schema"]["properties"]["m"]["x-modular-json-leaf"].as_bool(),
                paired.then_some(true)
            );
        }
    }

    /// The vocabulary's `special` flag decides how the namespace is named: a
    /// special token cannot match as text, so its frame keeps the token.
    #[test]
    fn a_special_namespace_keeps_its_token_trigger_and_frame() {
        let marked = crate::specs::MINIMAX_M3.replacen(
            "\"id\": 200058,\n        \"special\": false",
            "\"id\": 200058,\n        \"special\": true",
            1,
        );
        assert_ne!(
            marked,
            crate::specs::MINIMAX_M3,
            "the namespace is marked special"
        );
        let spec = crate::spec_from_json(&marked).expect("valid");
        let req = request(
            &spec,
            ToolChoiceMode::Auto,
            vec![tool("get_weather", json!({ "type": "object" }))],
        );
        let payload = grammar_for(&spec, &req).expect("fold succeeds");
        assert_eq!(payload.gate().trigger, vec![TokenId(200_058)]);

        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        let envelope = &doc["format"]["elements"][0];
        let ns = json!({"type": "token", "token": 200_058});
        assert_eq!(envelope["type"], "token_triggered_tags");
        assert_eq!(envelope["trigger_tokens"], json!([200_058]));
        let section = &envelope["tags"][0];
        assert_eq!(section["begin"], ns);
        let body = &section["content"]["elements"];
        assert_eq!(body[3], ns);
        let invoke = &body[2]["content"]["elements"][0]["elements"];
        assert_eq!(invoke[0], ns);
        assert_eq!(invoke[3], ns);
    }

    #[test]
    fn a_single_call_request_admits_one_invoke() {
        let spec = minimax_spec();
        let mut req = request(
            &spec,
            ToolChoiceMode::Required,
            vec![tool("get_weather", json!({ "type": "object" }))],
        );
        req.allow_multiple = false;
        let doc: Value = serde_json::from_str(&tag_json(&spec, &req)).unwrap();
        let envelope = &doc["format"]["elements"][0];
        assert_eq!(envelope["at_least_one"], true);
        let run = &envelope["tags"][0]["content"]["elements"][2];
        assert_eq!(run["type"], "or", "no `plus`: one invoke only");
    }

    #[test]
    fn no_tools_and_no_schema_is_an_internal_error() {
        let spec = gemma_spec();
        let req = ResolvedRequest {
            tool_choice: ToolChoiceMode::None,
            reasoning: request(&spec, ToolChoiceMode::None, vec![]).reasoning,
            allow_multiple: false,
            parse_tool_calls: false,
            unconstrained_calls: false,
            tools: vec![],
            response_schema: None,
        };
        assert!(matches!(
            grammar_for(&spec, &req),
            Err(PlanError::Internal(InternalError::RenderFailed(_)))
        ));
    }
}
