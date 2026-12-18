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

//! The spec-derived tool-call framing shared by the grammar fold and the parser.

use formatspec_wire::TokenId;

use crate::spec::{Delivery, Marker, NameLayout, RawSpec, Section};

/// Bounded template whitespace the fold renders at a tag-framed intra-call seam.
const TAG_SEAM_WS: u8 = 1;

/// A topology inconsistency that leaves a spec with no walkable shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum EnvelopeError {
    #[error("the name layout and the marker delivery mode select different topologies")]
    LayoutDeliveryMismatch,
    #[error(
        "a structural frame marker or turn terminator's delivery does not match the spec's delivery mode"
    )]
    FrameMarkerDeliveryMismatch,
    #[error("a separator marker is set but unused by the derived topology")]
    UnusedSeparator,
}

/// How a spliced function name is escaped on the grammar side; the parser
/// reverses it in [`NameCodec::recover`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameEscape {
    Verbatim,
    XmlAttrQuoted,
}

impl NameEscape {
    /// Applies the grammar-side escape. One forward pass never rescans an
    /// inserted entity, so the escape order is immaterial.
    #[must_use]
    pub fn escape(self, name: &str) -> String {
        match self {
            NameEscape::Verbatim => name.to_string(),
            NameEscape::XmlAttrQuoted => {
                let mut out = String::with_capacity(name.len());
                for c in name.chars() {
                    match c {
                        '&' => out.push_str("&amp;"),
                        '<' => out.push_str("&lt;"),
                        '>' => out.push_str("&gt;"),
                        '"' => out.push_str("&quot;"),
                        _ => out.push(c),
                    }
                }
                out
            }
        }
    }
}

/// Both directions of the function-name framing on one datum: the fold splices
/// `prefix + escape(name)` and the parser strips the same fields back off.
/// Keeping both here prevents constrain/parse name drift.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NameCodec {
    pub escape: NameEscape,
    /// Literal spliced before the name and stripped back on parse; empty for none.
    pub prefix: String,
    /// When set, the fold appends a `:<index>` suffix that the parser strips.
    pub indexed: bool,
}

impl NameCodec {
    /// A verbatim, prefix-free, non-indexed name.
    #[must_use]
    pub fn verbatim() -> NameCodec {
        NameCodec {
            escape: NameEscape::Verbatim,
            prefix: String::new(),
            indexed: false,
        }
    }

    /// The grammar-side splice `prefix + escape(name)`, without the index suffix.
    #[must_use]
    pub fn render(&self, name: &str) -> String {
        format!("{}{}", self.prefix, self.escape.escape(name))
    }

    /// Recovers the function name from a captured span, the inverse of
    /// [`render`](Self::render). Tolerates a missing prefix, a trailing
    /// `:<digits>` index (including a truncated empty run), and, for
    /// [`NameEscape::XmlAttrQuoted`], surrounding quotes and entity escaping
    /// (decoding `&amp;` last so `&amp;lt;` is not double-decoded).
    #[must_use]
    pub fn recover(&self, raw: &str) -> String {
        let s = raw.trim();
        let s = s.strip_prefix(self.prefix.as_str()).unwrap_or(s);
        let s = if self.indexed {
            match s.rsplit_once(':') {
                Some((name, idx)) if idx.chars().all(|c| c.is_ascii_digit()) => name,
                _ => s,
            }
        } else {
            s
        };
        match self.escape {
            NameEscape::Verbatim => s.trim().to_string(),
            NameEscape::XmlAttrQuoted => {
                let t = s.trim();
                let inner = if t.len() >= 2
                    && ((t.starts_with('"') && t.ends_with('"'))
                        || (t.starts_with('\'') && t.ends_with('\'')))
                {
                    &t[1..t.len() - 1]
                } else {
                    t
                };
                if !inner.contains('&') {
                    return inner.to_string();
                }
                inner
                    .replace("&quot;", "\"")
                    .replace("&gt;", ">")
                    .replace("&lt;", "<")
                    .replace("&amp;", "&")
            }
        }
    }
}

/// A namespace-prefixed section wrapper. `open_ws` bounds the whitespace the
/// fold renders after the section open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NsSection {
    pub begin: Marker,
    pub open_ws: u8,
    pub end: Marker,
}

/// One id-delimited call shape, recovered atomically at the closing id marker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdSpanCall {
    /// `begin prefix NAME open BODY close end`; the braces belong to the body.
    Prefixed {
        begin: Marker,
        prefix: String,
        name: NameCodec,
        open: String,
        close: String,
        end: Marker,
    },
    /// `begin prefix.NAME:idx sep JSON end`; the body is a balanced JSON value.
    IdThenSep {
        begin: Marker,
        name: NameCodec,
        sep: Marker,
        end: Marker,
    },
    /// `[ECHO] begin {"name_key":NAME,"args_key":ARGS} end`: one JSON object
    /// holds the call's name and arguments. `ECHO` is the bare name that an
    /// `echoes_name` layout writes before `begin`. `text_start` opens a text
    /// message, which `end` closes. A `response_format` answer uses this frame.
    JsonFrame {
        begin: Marker,
        name_key: String,
        args_key: String,
        echoes_name: bool,
        message_start: Option<Marker>,
        text_start: Option<Marker>,
        end: Marker,
    },
    /// `begin NAME pairs end`: a bare name to the first argument marker or the
    /// close, then `glm_xml` pairs. The name's terminator is the argument
    /// syntax's own key-open marker, so it is not a frame marker here.
    BareThenArgs {
        begin: Marker,
        name: NameCodec,
        end: Marker,
    },
}

/// One text-delimited call shape, scanned incrementally.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextCall {
    /// Name and args in one JSON object between the call markers: the
    /// `name_key` member holds the function name and the `args_key` member
    /// its arguments.
    JsonObject {
        begin: Marker,
        /// Whitespace the fold renders at each intra-call seam.
        ws: u8,
        end: Marker,
        name_key: String,
        args_key: String,
    },
    /// `begin NAME sep JSON end`: a bare name, then a balanced JSON body.
    BareThenSep {
        begin: Marker,
        name: NameCodec,
        sep: Marker,
        end: Marker,
    },
    /// `begin ws open_prefix NAME open_suffix ws BODY close ws end`; the body
    /// runs to the `close` literal.
    FunctionTag {
        begin: Marker,
        /// Whitespace the fold renders at each intra-call seam.
        ws: u8,
        open_prefix: String,
        name: NameCodec,
        open_suffix: String,
        close: String,
        end: Marker,
    },
    /// `begin ws invoke_prefix NAME invoke_suffix ws (param_prefix …
    /// param_close)* ws invoke_close end`: several invokes wrapped by one
    /// calls block (`begin`/`end`), each parameter's value typed by its own
    /// `string` attribute between `param_type` and `param_suffix`.
    AttrInvoke {
        begin: Marker,
        /// Whitespace the fold renders at each seam.
        ws: u8,
        invoke_prefix: String,
        name: NameCodec,
        invoke_suffix: String,
        invoke_close: String,
        param_prefix: String,
        param_type: String,
        param_suffix: String,
        param_close: String,
        end: Marker,
    },
}

/// The section-batch call shape: `invoke_prefix NAME invoke_suffix BODY
/// invoke_close`, decoded atomically at section close.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XmlInvokeCall {
    pub invoke_prefix: String,
    pub name: NameCodec,
    pub invoke_suffix: String,
    pub invoke_close: String,
    /// Whitespace the fold renders after each invoke close.
    pub trailing_ws: u8,
}

/// Id-span payload. Both the section and the string delimiter are optional.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdSpanEnvelope {
    pub section: Option<Section>,
    pub call: IdSpanCall,
    /// String delimiter substituted with a sentinel inside call bodies.
    pub string_delim: Option<Marker>,
    /// Whether the call end marker closes every call by itself, or is also
    /// the turn terminator the model stops at: then no marker closes a call
    /// on its own, and the next call's begin completes the call in flight
    /// instead of truncating it.
    pub per_call_close: bool,
}

/// Text-incremental payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextEnvelope {
    pub section: Option<Section>,
    pub call: TextCall,
    /// Markers stripped from emitted content (parse-only).
    pub drop_markers: Vec<String>,
}

/// Section-batch payload. The namespace token and section wrapper are required.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionBatchEnvelope {
    /// The atomic namespace token the section and invoke prefixes render as.
    pub ns_token: TokenId,
    /// The namespace token's decoded spelling (the parser matches either).
    pub ns_text: String,
    /// Whether the vocabulary marks the namespace token `special`. Only then
    /// is the token the sole way to write it; otherwise its spelling is
    /// ordinary text the tokenizer may split across tokens.
    pub ns_special: bool,
    pub section: NsSection,
    pub call: XmlInvokeCall,
}

/// Channel payload. The recipient names the call; the body runs to the call
/// close and is a `ns`-led XML tree decoded at the close.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelEnvelope {
    pub begin: Marker,
    pub end: Marker,
    /// The turn terminator, held so a walker need not reach back into the
    /// spec to see whether a `special` id ends the turn.
    pub terminator: Option<Marker>,
    /// Literal the header text starts with, e.g. `" to="`.
    pub header_prefix: String,
    /// The recipient-bearing header text between `header_prefix` and the call
    /// begin: the function name.
    pub name: NameCodec,
    /// The tool region's opening text, e.g. `<atem:function_calls>`: a plain
    /// string because the tokenizer splits it, so no token id can name it.
    /// The auto grammar triggers on it and the walker's tool region starts
    /// at it, the way MAX's own tool parser keys on its SECTION_BEGIN.
    pub section_begin: String,
    /// The tool region's closing text, e.g. `</atem:function_calls>`.
    pub section_end: String,
    /// The id that re-opens an assistant message mid-generation, e.g.
    /// `<|start|>`: the walker resets to the header state on it, and a forced
    /// grammar's message branch begins with it.
    pub message_start: Marker,
    /// The role word that follows `message_start`, e.g. `assistant`.
    pub message_role: String,
    pub call: XmlInvokeCall,
    /// The namespace text the body's tags are led by. Plain text by contract:
    /// a channel body arrives as decoded text pieces the tokenizer may cut
    /// anywhere, so the namespace cannot be a single token here (unlike a
    /// section batch, whose body is recovered atomically).
    pub ns_text: String,
}

/// Harmony payload: the region literals of a checkpoint's `response_template`,
/// read the way its reference parser reads them (see
/// [`NameLayout::Harmony`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarmonyEnvelope {
    pub message_start: String,
    pub reasoning_open: String,
    pub reasoning_closes: Vec<String>,
    pub answer_open: String,
    pub answer_closes: Vec<String>,
    /// A call's header is `header_prefix NAME call_begin`.
    pub header_prefix: String,
    pub call_begin: String,
    pub call_closes: Vec<String>,
    pub param_prefix: String,
    pub param_suffix: String,
    pub param_close: String,
    /// The turn terminators. The reference never sees the one that ends the
    /// output, so the walker drops it.
    pub terminators: Vec<Marker>,
}

/// The tool-call framing for one model: a closed sum over the three execution
/// shapes. Constructed only by `derive_envelope`; a fourth shape is a compile
/// error in both the fold and the parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Envelope {
    /// Id-delimited call spans, recovered atomically at the closing id.
    IdSpan(IdSpanEnvelope),
    /// Text markers scanned incrementally.
    TextIncremental(TextEnvelope),
    /// A namespace-prefixed section whose invokes are recovered at section close.
    SectionBatch(SectionBatchEnvelope),
    /// A channelled turn: each call is one channel, its recipient in the text
    /// that precedes the call begin.
    Channel(ChannelEnvelope),
    /// A Harmony turn: reasoning, answer and each call are messages of their
    /// own, delimited by text.
    Harmony(HarmonyEnvelope),
}

/// Confirms text delivery and text-only frame markers; returns the section and
/// drop markers.
fn text_frame(raw: &RawSpec) -> Result<(Option<Section>, Vec<String>), EnvelopeError> {
    let Delivery::Text { drop_markers } = &raw.delivery else {
        return Err(EnvelopeError::LayoutDeliveryMismatch);
    };
    if raw.frame_markers().any(|m| m.token_id().is_some()) {
        return Err(EnvelopeError::FrameMarkerDeliveryMismatch);
    }
    Ok((raw.call.section.clone(), drop_markers.clone()))
}

/// Confirms id delivery and id-only frame markers and terminators; returns the
/// section and string delimiter.
fn id_frame(raw: &RawSpec) -> Result<(Option<Section>, Option<Marker>), EnvelopeError> {
    let Delivery::Id { string_delim } = &raw.delivery else {
        return Err(EnvelopeError::LayoutDeliveryMismatch);
    };
    // Terminators are checked here too: a text-spelled one never arrives as text
    // under id delivery, so nothing downstream could detect it.
    if raw
        .frame_markers()
        .chain(raw.terminators.iter())
        .any(|m| m.token_id().is_none())
    {
        return Err(EnvelopeError::FrameMarkerDeliveryMismatch);
    }
    Ok((raw.call.section.clone(), string_delim.clone()))
}

/// Whether the end marker closes each call by itself, or is also a turn
/// terminator: the model stops at a terminator, so it cannot close a call
/// mid-turn, and the call in flight is delimited by the next call's begin.
fn end_closes_each_call(raw: &RawSpec, end: &Marker) -> bool {
    !raw.terminators
        .iter()
        .any(|t| t.token_id() == end.token_id())
}

/// Derives the envelope from a validated spec. The exhaustive `match` on
/// [`NameLayout`] maps each layout to one [`Envelope`] variant and, in the same
/// arm, checks the delivery mode and frame markers that variant requires.
///
/// # Errors
///
/// Returns an [`EnvelopeError`] when the delivery mode, a frame marker, or a
/// separator disagrees with the derived shape.
pub(crate) fn derive_envelope(raw: &RawSpec) -> Result<Envelope, EnvelopeError> {
    let call = &raw.call;

    // The other direction of the builder's missing-separator check: a separator
    // on a layout that frames without one is unused.
    if !call.name_layout.uses_separator() && call.sep.is_some() {
        return Err(EnvelopeError::UnusedSeparator);
    }
    // A separator-bearing layout has a separator (checked by the builder).
    let sep = || {
        call.sep
            .clone()
            .expect("a separator-bearing layout has a separator")
    };

    match &call.name_layout {
        NameLayout::JsonObject { name_key, args_key } => {
            let (section, drop_markers) = text_frame(raw)?;
            Ok(Envelope::TextIncremental(TextEnvelope {
                section,
                call: TextCall::JsonObject {
                    begin: call.begin.clone(),
                    ws: TAG_SEAM_WS,
                    end: call.end.clone(),
                    name_key: name_key.clone(),
                    args_key: args_key.clone(),
                },
                drop_markers,
            }))
        }
        NameLayout::BareThenSep => {
            let (section, drop_markers) = text_frame(raw)?;
            Ok(Envelope::TextIncremental(TextEnvelope {
                section,
                call: TextCall::BareThenSep {
                    begin: call.begin.clone(),
                    name: NameCodec::verbatim(),
                    sep: sep(),
                    end: call.end.clone(),
                },
                drop_markers,
            }))
        }
        NameLayout::FunctionTag {
            open_prefix,
            open_suffix,
            close,
        } => {
            let (section, drop_markers) = text_frame(raw)?;
            Ok(Envelope::TextIncremental(TextEnvelope {
                section,
                call: TextCall::FunctionTag {
                    begin: call.begin.clone(),
                    ws: TAG_SEAM_WS,
                    open_prefix: open_prefix.clone(),
                    name: NameCodec::verbatim(),
                    open_suffix: open_suffix.clone(),
                    close: close.clone(),
                    end: call.end.clone(),
                },
                drop_markers,
            }))
        }
        NameLayout::AttrInvoke {
            invoke_prefix,
            invoke_suffix,
            invoke_close,
            param_prefix,
            param_type,
            param_suffix,
            param_close,
            seam_ws,
        } => {
            let (section, drop_markers) = text_frame(raw)?;
            // The calls block is the section: `call.begin`/`call.end` wrap
            // every invoke, exactly as the XmlInvoke arm aliases them. A
            // document that also set `section` would double-frame, and
            // `text_frame` returning the explicit section here keeps that
            // disagreement visible rather than silently ignored.
            Ok(Envelope::TextIncremental(TextEnvelope {
                section,
                call: TextCall::AttrInvoke {
                    begin: call.begin.clone(),
                    ws: *seam_ws,
                    invoke_prefix: invoke_prefix.clone(),
                    name: NameCodec::verbatim(),
                    invoke_suffix: invoke_suffix.clone(),
                    invoke_close: invoke_close.clone(),
                    param_prefix: param_prefix.clone(),
                    param_type: param_type.clone(),
                    param_suffix: param_suffix.clone(),
                    param_close: param_close.clone(),
                    end: call.end.clone(),
                },
                drop_markers,
            }))
        }
        NameLayout::Prefixed {
            prefix,
            open,
            close,
        } => {
            let (section, string_delim) = id_frame(raw)?;
            Ok(Envelope::IdSpan(IdSpanEnvelope {
                section,
                call: IdSpanCall::Prefixed {
                    begin: call.begin.clone(),
                    prefix: prefix.clone(),
                    name: NameCodec::verbatim(),
                    open: open.clone(),
                    close: close.clone(),
                    end: call.end.clone(),
                },
                string_delim,
                per_call_close: end_closes_each_call(raw, &call.end),
            }))
        }
        NameLayout::IdThenSep {
            strip_prefix,
            strip_index,
        } => {
            let (section, string_delim) = id_frame(raw)?;
            Ok(Envelope::IdSpan(IdSpanEnvelope {
                section,
                call: IdSpanCall::IdThenSep {
                    begin: call.begin.clone(),
                    name: NameCodec {
                        escape: NameEscape::Verbatim,
                        prefix: strip_prefix.clone(),
                        indexed: *strip_index,
                    },
                    sep: sep(),
                    end: call.end.clone(),
                },
                string_delim,
                per_call_close: end_closes_each_call(raw, &call.end),
            }))
        }
        NameLayout::JsonFrame {
            name_key,
            args_key,
            echoes_name,
            message_start,
            text_start,
        } => {
            let (section, string_delim) = id_frame(raw)?;
            Ok(Envelope::IdSpan(IdSpanEnvelope {
                section,
                call: IdSpanCall::JsonFrame {
                    begin: call.begin.clone(),
                    name_key: name_key.clone(),
                    args_key: args_key.clone(),
                    echoes_name: *echoes_name,
                    message_start: message_start.clone(),
                    text_start: text_start.clone(),
                    end: call.end.clone(),
                },
                string_delim,
                per_call_close: end_closes_each_call(raw, &call.end),
            }))
        }
        NameLayout::BareThenArgs => {
            let (section, string_delim) = id_frame(raw)?;
            Ok(Envelope::IdSpan(IdSpanEnvelope {
                section,
                call: IdSpanCall::BareThenArgs {
                    begin: call.begin.clone(),
                    name: NameCodec::verbatim(),
                    end: call.end.clone(),
                },
                string_delim,
                per_call_close: end_closes_each_call(raw, &call.end),
            }))
        }
        NameLayout::XmlInvoke {
            ns,
            invoke_prefix,
            invoke_suffix,
            invoke_close,
            seam_ws,
        } => {
            // Validate delivery and frame markers; this shape builds its own
            // section below.
            id_frame(raw)?;
            let ns_token = ns
                .token_id()
                .ok_or(EnvelopeError::FrameMarkerDeliveryMismatch)?;
            // Alias the call markers as the section when there is no explicit one.
            let (begin, end) = match &call.section {
                Some(s) => (s.begin.clone(), s.end.clone()),
                None => (call.begin.clone(), call.end.clone()),
            };
            Ok(Envelope::SectionBatch(SectionBatchEnvelope {
                ns_token,
                ns_text: ns.spelling().to_string(),
                ns_special: ns.literal().is_none(),
                section: NsSection {
                    begin,
                    open_ws: *seam_ws,
                    end,
                },
                call: XmlInvokeCall {
                    invoke_prefix: invoke_prefix.clone(),
                    name: NameCodec {
                        escape: NameEscape::XmlAttrQuoted,
                        prefix: String::new(),
                        indexed: false,
                    },
                    invoke_suffix: invoke_suffix.clone(),
                    invoke_close: invoke_close.clone(),
                    trailing_ws: *seam_ws,
                },
            }))
        }
        NameLayout::Channel {
            header_prefix,
            message_start,
            message_role,
            ns,
            section_begin,
            section_end,
            invoke_prefix,
            invoke_suffix,
            invoke_close,
        } => {
            id_frame(raw)?;
            // The namespace is body text the tokenizer may split anywhere;
            // a token id here would make the body unscannable.
            if ns.token_id().is_some() {
                return Err(EnvelopeError::FrameMarkerDeliveryMismatch);
            }
            Ok(Envelope::Channel(ChannelEnvelope {
                begin: call.begin.clone(),
                end: call.end.clone(),
                terminator: raw.terminators.first().cloned(),
                header_prefix: header_prefix.clone(),
                name: NameCodec::verbatim(),
                section_begin: section_begin.clone(),
                section_end: section_end.clone(),
                message_start: message_start.clone(),
                message_role: message_role.clone(),
                call: XmlInvokeCall {
                    invoke_prefix: invoke_prefix.clone(),
                    name: NameCodec {
                        escape: NameEscape::XmlAttrQuoted,
                        prefix: String::new(),
                        indexed: false,
                    },
                    invoke_suffix: invoke_suffix.clone(),
                    invoke_close: invoke_close.clone(),
                    trailing_ws: 0,
                },
                ns_text: ns.spelling().to_string(),
            }))
        }
        NameLayout::Harmony {
            message_start,
            header_prefix,
            reasoning_closes,
            answer_open,
            answer_closes,
            call_closes,
            param_prefix,
            param_suffix,
            param_close,
        } => {
            // Every boundary is text the walker scans for, as the reference
            // scans the decoded output; the reasoning open is the reasoning
            // message's header, so it is text too.
            // A message frames itself, so a section or a dropped marker has
            // no place in it.
            let (section, drop_markers) = text_frame(raw)?;
            if section.is_some() || !drop_markers.is_empty() {
                return Err(EnvelopeError::LayoutDeliveryMismatch);
            }
            let reasoning_open = match &raw.reasoning {
                Some(reasoning) if reasoning.open.token_id().is_none() => {
                    reasoning.open.spelling().to_string()
                }
                _ => return Err(EnvelopeError::FrameMarkerDeliveryMismatch),
            };
            Ok(Envelope::Harmony(HarmonyEnvelope {
                message_start: message_start.clone(),
                reasoning_open,
                reasoning_closes: reasoning_closes.clone(),
                answer_open: answer_open.clone(),
                answer_closes: answer_closes.clone(),
                header_prefix: header_prefix.clone(),
                call_begin: call.begin.spelling().to_string(),
                call_closes: call_closes.clone(),
                param_prefix: param_prefix.clone(),
                param_suffix: param_suffix.clone(),
                param_close: param_close.clone(),
                terminators: raw.terminators.clone(),
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ArgumentSyntax, CallShape, FormatSpec, Section, SpecError};

    fn text_delivery() -> Delivery {
        Delivery::Text {
            drop_markers: Vec::new(),
        }
    }

    fn envelope_of(call: CallShape, delivery: Delivery, args: ArgumentSyntax) -> Envelope {
        FormatSpec::builder()
            .call(call)
            .delivery(delivery)
            .argument_syntax(args)
            .build()
            .expect("spec is coherent and derives a topology")
            .envelope()
            .clone()
    }

    fn topology_err(call: CallShape, delivery: Delivery, args: ArgumentSyntax) -> EnvelopeError {
        match FormatSpec::builder()
            .call(call)
            .delivery(delivery)
            .argument_syntax(args)
            .build()
        {
            Err(SpecError::Topology(e)) => e,
            other => panic!("expected a topology error, got {other:?}"),
        }
    }

    fn text_call(name_layout: NameLayout, sep: Option<Marker>) -> CallShape {
        CallShape {
            begin: Marker::text("<call>"),
            end: Marker::text("</call>"),
            section: None,
            sep,
            name_layout,
        }
    }

    fn json_object_layout() -> NameLayout {
        NameLayout::JsonObject {
            name_key: "name".to_string(),
            args_key: "arguments".to_string(),
        }
    }

    #[test]
    fn bare_then_sep_derives_text_incremental() {
        let env = envelope_of(
            text_call(NameLayout::BareThenSep, Some(Marker::text("\n"))),
            text_delivery(),
            ArgumentSyntax::Json,
        );
        assert!(matches!(
            env,
            Envelope::TextIncremental(TextEnvelope {
                call: TextCall::BareThenSep { .. },
                ..
            })
        ));
    }

    #[test]
    fn json_object_derives_text_incremental() {
        let env = envelope_of(
            text_call(json_object_layout(), None),
            text_delivery(),
            ArgumentSyntax::Json,
        );
        assert!(matches!(
            env,
            Envelope::TextIncremental(TextEnvelope {
                call: TextCall::JsonObject { .. },
                ..
            })
        ));
    }

    #[test]
    fn function_tag_preserves_version_one_seam_whitespace() {
        let env = envelope_of(
            text_call(
                NameLayout::FunctionTag {
                    open_prefix: "<function=".to_string(),
                    open_suffix: ">".to_string(),
                    close: "</function>".to_string(),
                },
                None,
            ),
            text_delivery(),
            ArgumentSyntax::ParameterTags,
        );
        let Envelope::TextIncremental(TextEnvelope {
            call: TextCall::FunctionTag { ws, .. },
            ..
        }) = env
        else {
            panic!("expected a function-tag text-incremental envelope");
        };
        assert_eq!(ws, TAG_SEAM_WS);
    }

    #[test]
    fn prefixed_derives_id_span() {
        let env = envelope_of(
            CallShape {
                begin: Marker::id(48, "<call>"),
                end: Marker::id(49, "<call_end>"),
                section: None,
                sep: None,
                name_layout: NameLayout::Prefixed {
                    prefix: "call:".to_string(),
                    open: "{".to_string(),
                    close: "}".to_string(),
                },
            },
            Delivery::Id { string_delim: None },
            ArgumentSyntax::Json,
        );
        assert!(matches!(
            env,
            Envelope::IdSpan(IdSpanEnvelope {
                call: IdSpanCall::Prefixed { .. },
                ..
            })
        ));
    }

    #[test]
    fn id_then_sep_derives_id_span() {
        let env = envelope_of(
            CallShape {
                begin: Marker::id(48, "<call>"),
                end: Marker::id(49, "<call_end>"),
                section: Some(Section {
                    begin: Marker::id(50, "<calls>"),
                    end: Marker::id(51, "</calls>"),
                }),
                sep: Some(Marker::id(52, ":")),
                name_layout: NameLayout::IdThenSep {
                    strip_prefix: "functions.".to_string(),
                    strip_index: true,
                },
            },
            Delivery::Id { string_delim: None },
            ArgumentSyntax::Json,
        );
        let Envelope::IdSpan(IdSpanEnvelope {
            section,
            call: IdSpanCall::IdThenSep { name, .. },
            ..
        }) = env
        else {
            panic!("expected an id-then-sep id-span envelope");
        };
        assert!(section.is_some());
        assert_eq!(name.prefix, "functions.");
        assert!(name.indexed);
    }

    #[test]
    fn xml_invoke_derives_section_batch() {
        let env = envelope_of(
            CallShape {
                begin: Marker::id(100, "<tool_call>"),
                end: Marker::id(101, "</tool_call>"),
                section: None,
                sep: None,
                name_layout: NameLayout::XmlInvoke {
                    ns: Marker::id(200_058, "<ns>"),
                    invoke_prefix: "<invoke name=\"".to_string(),
                    invoke_suffix: "\">".to_string(),
                    invoke_close: "</invoke>".to_string(),
                    seam_ws: 1,
                },
            },
            Delivery::Id { string_delim: None },
            ArgumentSyntax::NamespaceXml,
        );
        let Envelope::SectionBatch(SectionBatchEnvelope {
            ns_token,
            ns_text,
            ns_special,
            section,
            call,
        }) = env
        else {
            panic!("expected a section-batch envelope");
        };
        assert_eq!(ns_token, TokenId(200_058));
        assert_eq!(ns_text, "<ns>");
        assert!(ns_special);
        // With no explicit section the call markers alias the section markers.
        assert_eq!(section.begin, Marker::id(100, "<tool_call>"));
        assert_eq!(call.name.escape, NameEscape::XmlAttrQuoted);
    }

    #[test]
    fn channel_derives_a_channel_envelope() {
        let env = envelope_of(
            CallShape {
                begin: Marker::id(200_023, "<|message|>"),
                end: Marker::id(200_007, "<|eom|>"),
                section: None,
                sep: None,
                name_layout: NameLayout::Channel {
                    header_prefix: " to=".to_string(),
                    message_start: Marker::id(200_022, "<|start|>"),
                    message_role: "assistant".to_string(),
                    ns: Marker::text("<atem:"),
                    section_begin: "<atem:function_calls>".to_string(),
                    section_end: "</atem:function_calls>".to_string(),
                    invoke_prefix: "invoke name=\"".to_string(),
                    invoke_suffix: "\">\n".to_string(),
                    invoke_close: "</atem:invoke>".to_string(),
                },
            },
            Delivery::Id { string_delim: None },
            ArgumentSyntax::NamespaceXml,
        );
        let Envelope::Channel(channel) = env else {
            panic!("expected a channel envelope");
        };
        assert_eq!(channel.header_prefix, " to=");
        assert_eq!(channel.ns_text, "<atem:");
        assert_eq!(channel.call.name.escape, NameEscape::XmlAttrQuoted);
    }

    /// A channel body is scanned text, so a token-id namespace cannot be read.
    #[test]
    fn a_token_namespace_in_a_channel_is_a_marker_mismatch() {
        let err = topology_err(
            CallShape {
                begin: Marker::id(200_023, "<|message|>"),
                end: Marker::id(200_007, "<|eom|>"),
                section: None,
                sep: None,
                name_layout: NameLayout::Channel {
                    header_prefix: " to=".to_string(),
                    message_start: Marker::id(200_022, "<|start|>"),
                    message_role: "assistant".to_string(),
                    ns: Marker::id(200_058, "<ns>"),
                    section_begin: "<sec>".to_string(),
                    section_end: "</sec>".to_string(),
                    invoke_prefix: "invoke".to_string(),
                    invoke_suffix: ">".to_string(),
                    invoke_close: "</invoke>".to_string(),
                },
            },
            Delivery::Id { string_delim: None },
            ArgumentSyntax::NamespaceXml,
        );
        assert_eq!(err, EnvelopeError::FrameMarkerDeliveryMismatch);
    }

    #[test]
    fn text_layout_under_id_delivery_is_a_layout_mismatch() {
        let err = topology_err(
            text_call(json_object_layout(), None),
            Delivery::Id { string_delim: None },
            ArgumentSyntax::Json,
        );
        assert_eq!(err, EnvelopeError::LayoutDeliveryMismatch);
    }

    #[test]
    fn id_frame_marker_in_a_text_topology_is_a_marker_mismatch() {
        // Text delivery, but the close marker carries a token id.
        let err = topology_err(
            CallShape {
                begin: Marker::text("<call>"),
                end: Marker::id(9, "</call>"),
                section: None,
                sep: None,
                name_layout: json_object_layout(),
            },
            text_delivery(),
            ArgumentSyntax::Json,
        );
        assert_eq!(err, EnvelopeError::FrameMarkerDeliveryMismatch);
    }

    #[test]
    fn text_namespace_marker_in_an_id_topology_is_a_marker_mismatch() {
        // Id delivery, but the layout-embedded namespace is a text marker.
        let err = topology_err(
            CallShape {
                begin: Marker::id(100, "<tool_call>"),
                end: Marker::id(101, "</tool_call>"),
                section: None,
                sep: None,
                name_layout: NameLayout::XmlInvoke {
                    ns: Marker::text("<ns>"),
                    invoke_prefix: "<invoke name=\"".to_string(),
                    invoke_suffix: "\">".to_string(),
                    invoke_close: "</invoke>".to_string(),
                    seam_ws: 1,
                },
            },
            Delivery::Id { string_delim: None },
            ArgumentSyntax::NamespaceXml,
        );
        assert_eq!(err, EnvelopeError::FrameMarkerDeliveryMismatch);
    }

    /// A text-spelled terminator under id delivery is undetectable: the model
    /// emits it as a token id, so no text scan ever sees it.
    #[test]
    fn text_terminator_in_an_id_topology_is_a_marker_mismatch() {
        let err = match FormatSpec::builder()
            .call(CallShape {
                begin: Marker::id(100, "<tool_call>"),
                end: Marker::id(101, "</tool_call>"),
                section: None,
                sep: Some(Marker::id(104, ":")),
                name_layout: NameLayout::IdThenSep {
                    strip_prefix: String::new(),
                    strip_index: false,
                },
            })
            .delivery(Delivery::Id { string_delim: None })
            .argument_syntax(ArgumentSyntax::Json)
            .terminators(vec![Marker::text("<turn|>")])
            .build()
        {
            Err(SpecError::Topology(e)) => e,
            other => panic!("expected a topology error, got {other:?}"),
        };
        assert_eq!(err, EnvelopeError::FrameMarkerDeliveryMismatch);
    }

    #[test]
    fn unused_separator_is_rejected() {
        let err = topology_err(
            text_call(json_object_layout(), Some(Marker::text(":"))),
            text_delivery(),
            ArgumentSyntax::Json,
        );
        assert_eq!(err, EnvelopeError::UnusedSeparator);
    }

    #[test]
    fn xml_attr_escape_entities_reserved_chars() {
        // Reserved characters become entities so a quoted attribute stays valid.
        assert_eq!(
            NameEscape::XmlAttrQuoted.escape("a<b>c&d\"e"),
            "a&lt;b&gt;c&amp;d&quot;e"
        );
        assert_eq!(
            NameEscape::XmlAttrQuoted.escape("plain_name-1"),
            "plain_name-1"
        );
    }

    #[test]
    fn xml_attr_name_recover_roundtrips_adversarial_names() {
        // Strips surrounding quotes and reverses the entity escaping.
        let codec = NameCodec {
            escape: NameEscape::XmlAttrQuoted,
            prefix: String::new(),
            indexed: false,
        };
        assert_eq!(codec.recover("\"get_weather\""), "get_weather");
        assert_eq!(codec.recover("\"a&lt;b&gt;c&amp;d&quot;e\""), "a<b>c&d\"e");
        assert_eq!(codec.recover("\"&amp;lt;\""), "&lt;");
        for name in ["get_weather", "a<b>c&d\"e", "&lt;", "quote\"inside"] {
            assert_eq!(
                codec.recover(&format!("\"{}\"", codec.render(name))),
                name,
                "recover(render(x)) must equal x for {name:?}"
            );
        }
    }

    #[test]
    fn verbatim_indexed_name_roundtrips_and_strips_index() {
        // Strips the prefix and a trailing `:<digits>`, including a truncated
        // empty run.
        let codec = NameCodec {
            escape: NameEscape::Verbatim,
            prefix: "functions.".to_string(),
            indexed: true,
        };
        assert_eq!(codec.recover("functions.get_weather:0"), "get_weather");
        assert_eq!(codec.recover("functions.get_weather:"), "get_weather");
        // Absent prefix tolerated; a non-numeric suffix is kept.
        assert_eq!(codec.recover("get_weather:x"), "get_weather:x");
        // render omits the index, so round-trips need no reserved `:<digits>` tail.
        for name in ["get_weather", "a.b.c", "name:x"] {
            assert_eq!(codec.recover(&codec.render(name)), name);
        }
    }

    #[test]
    fn name_codec_render_splices_prefix_and_escape() {
        assert_eq!(NameCodec::verbatim().render("get_weather"), "get_weather");
        let prefixed = NameCodec {
            escape: NameEscape::Verbatim,
            prefix: "functions.".to_string(),
            indexed: true,
        };
        assert_eq!(prefixed.render("get_weather"), "functions.get_weather");
        let quoted = NameCodec {
            escape: NameEscape::XmlAttrQuoted,
            prefix: String::new(),
            indexed: false,
        };
        assert_eq!(quoted.render("a<b"), "a&lt;b");
    }
}
