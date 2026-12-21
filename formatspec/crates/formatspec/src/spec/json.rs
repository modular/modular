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

//! The spec-authoring JSON format (spec_version 1).

use formatspec_wire::TokenId;
use serde::Deserialize;

use super::{
    ArgumentMarkers, ArgumentSyntax, CallShape, Delivery, FormatSpec, FormatSpecBuilder,
    GlmXmlDialect, JsonKeyOrder, JsonWhitespace, Marker, NameLayout, PromptStart, ReasoningDef,
    ReasoningDefault, Section, SpecError, ValueSeam,
};

/// The spec artifact version this crate accepts.
const SPEC_VERSION: u32 = 1;
/// The document's `format` tag, so a stray JSON file cannot parse as a spec.
const FORMAT_TAG: &str = "formatspec.spec";

/// A failure deserializing or validating a spec JSON document.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SpecJsonError {
    #[error("spec JSON is malformed: {0}")]
    Malformed(String),
    #[error("unexpected spec format tag {found:?} (expected {FORMAT_TAG:?})")]
    WrongFormat { found: String },
    #[error("unsupported spec_version {found} (expected {SPEC_VERSION})")]
    WrongVersion { found: u32 },
    /// The document parsed but failed cross-field validation in `build()`.
    #[error(transparent)]
    Invalid(#[from] SpecError),
}

/// Deserializes and validates a canonical spec JSON document. This is the sole
/// deserialization entry for a [`FormatSpec`]: every field flows through the
/// [`FormatSpecBuilder::build`] validator, so the mirror layer adds no second set of
/// rules. The document carries no model identity; architecture names and
/// package aliases are host and bundle metadata that never enter the document,
/// spec equality, or validation.
///
/// # Errors
///
/// Returns a [`SpecJsonError`] for malformed JSON or an unknown field, a
/// `format`/`spec_version` header mismatch, or (via
/// [`Invalid`](SpecJsonError::Invalid)) a spec that parses but fails
/// validation.
pub fn spec_from_json(json: &str) -> Result<FormatSpec, SpecJsonError> {
    let doc: SpecJson =
        serde_json::from_str(json).map_err(|e| SpecJsonError::Malformed(e.to_string()))?;
    if doc.format != FORMAT_TAG {
        return Err(SpecJsonError::WrongFormat { found: doc.format });
    }
    if doc.spec_version != SPEC_VERSION {
        return Err(SpecJsonError::WrongVersion {
            found: doc.spec_version,
        });
    }
    let mut builder = FormatSpecBuilder::new()
        .call(doc.call.into())
        .delivery(doc.delivery.into())
        .argument_syntax(doc.argument_syntax.into())
        .argument_markers(doc.argument_markers.into())
        .glm_xml_dialect(doc.glm_xml_dialect.into())
        .glm_xml_marker_ids(doc.glm_xml_marker_ids.map(|ids| ids.map(TokenId)))
        .value_seam(doc.value_seam.into())
        .python_literal_values(doc.python_literal_values)
        .terminators(doc.terminators.into_iter().map(Into::into).collect())
        .json_whitespace(doc.json_whitespace.into())
        .parses_calls_without_tools(doc.parses_calls_without_tools)
        .parses_section_opener_without_namespace(doc.parses_section_opener_without_namespace)
        .json_key_order(doc.json_key_order.into())
        .content_in_tool_turn_excludes(doc.content_in_tool_turn_excludes);
    if let Some(reasoning) = doc.reasoning {
        builder = builder.reasoning(reasoning.into());
    }
    Ok(builder.build()?)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpecJson {
    format: String,
    spec_version: u32,
    call: CallShapeJson,
    delivery: DeliveryJson,
    reasoning: Option<ReasoningJson>,
    argument_syntax: ArgumentSyntaxJson,
    #[serde(default)]
    argument_markers: ArgumentMarkersJson,
    #[serde(default)]
    glm_xml_dialect: GlmXmlDialectJson,
    #[serde(default)]
    glm_xml_marker_ids: Option<[u32; 4]>,
    #[serde(default)]
    value_seam: ValueSeamJson,
    #[serde(default)]
    python_literal_values: Option<bool>,
    #[serde(default)]
    terminators: Vec<MarkerJson>,
    json_whitespace: WhitespaceJson,
    #[serde(default)]
    parses_calls_without_tools: bool,
    #[serde(default)]
    parses_section_opener_without_namespace: bool,
    #[serde(default)]
    json_key_order: KeyOrderJson,
    #[serde(default)]
    content_in_tool_turn_excludes: Vec<String>,
}

#[derive(Deserialize)]
#[serde(try_from = "MarkerFields")]
struct MarkerJson(Marker);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MarkerFields {
    id: Option<u32>,
    text: String,
    prompt_id: Option<u32>,
    /// The vocabulary's own flag for an id marker's token; absent means
    /// `special`, the case where its text is dropped on decode.
    special: Option<bool>,
}

impl TryFrom<MarkerFields> for MarkerJson {
    type Error = &'static str;

    fn try_from(m: MarkerFields) -> Result<MarkerJson, Self::Error> {
        if m.id.is_none() && m.special.is_some() {
            return Err("`special` describes an id marker's token; a text marker is always text");
        }
        let marker = match (m.id, m.prompt_id) {
            (Some(_), Some(_)) => {
                return Err("a marker with an `id` is spelled by that id; drop its `prompt_id`");
            }
            (Some(id), None) if m.special == Some(false) => Marker::plain_id(id, m.text),
            (Some(id), None) => Marker::id(id, m.text),
            (None, Some(prompt_id)) => Marker::text_with_prompt_id(m.text, prompt_id),
            (None, None) => Marker::text(m.text),
        };
        Ok(MarkerJson(marker))
    }
}

impl From<MarkerJson> for Marker {
    fn from(m: MarkerJson) -> Marker {
        m.0
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SectionJson {
    begin: MarkerJson,
    end: MarkerJson,
}

impl From<SectionJson> for Section {
    fn from(s: SectionJson) -> Section {
        Section {
            begin: s.begin.into(),
            end: s.end.into(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CallShapeJson {
    begin: MarkerJson,
    end: MarkerJson,
    section: Option<SectionJson>,
    sep: Option<MarkerJson>,
    name_layout: NameLayoutJson,
}

impl From<CallShapeJson> for CallShape {
    fn from(c: CallShapeJson) -> CallShape {
        CallShape {
            begin: c.begin.into(),
            end: c.end.into(),
            section: c.section.map(Into::into),
            sep: c.sep.map(Into::into),
            name_layout: c.name_layout.into(),
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum NameLayoutJson {
    // Empty struct variants, not unit ones: serde skips deny_unknown_fields
    // for unit variants of an internally tagged enum.
    BareThenSep {},
    JsonObject {
        name_key: String,
        args_key: String,
    },
    Prefixed {
        prefix: String,
        open: String,
        close: String,
    },
    IdThenSep {
        strip_prefix: String,
        strip_index: bool,
    },
    BareThenArgs {},
    JsonFrame {
        name_key: String,
        args_key: String,
        #[serde(default)]
        echoes_name: bool,
        #[serde(default)]
        message_start: Option<MarkerJson>,
        #[serde(default)]
        text_start: Option<MarkerJson>,
    },
    XmlInvoke {
        ns: MarkerJson,
        invoke_prefix: String,
        invoke_suffix: String,
        invoke_close: String,
        seam_ws: u8,
    },
    AttrInvoke {
        invoke_prefix: String,
        invoke_suffix: String,
        invoke_close: String,
        param_prefix: String,
        param_type: String,
        param_suffix: String,
        param_close: String,
        seam_ws: u8,
    },
    FunctionTag {
        open_prefix: String,
        open_suffix: String,
        close: String,
    },
    Channel {
        header_prefix: String,
        message_start: MarkerJson,
        message_role: String,
        ns: MarkerJson,
        section_begin: String,
        section_end: String,
        invoke_prefix: String,
        invoke_suffix: String,
        invoke_close: String,
    },
    Harmony {
        message_start: String,
        header_prefix: String,
        reasoning_closes: Vec<String>,
        answer_open: String,
        answer_closes: Vec<String>,
        call_closes: Vec<String>,
        param_prefix: String,
        param_suffix: String,
        param_close: String,
    },
}

impl From<NameLayoutJson> for NameLayout {
    fn from(n: NameLayoutJson) -> NameLayout {
        match n {
            NameLayoutJson::BareThenSep {} => NameLayout::BareThenSep,
            NameLayoutJson::JsonObject { name_key, args_key } => {
                NameLayout::JsonObject { name_key, args_key }
            }
            NameLayoutJson::Prefixed {
                prefix,
                open,
                close,
            } => NameLayout::Prefixed {
                prefix,
                open,
                close,
            },
            NameLayoutJson::IdThenSep {
                strip_prefix,
                strip_index,
            } => NameLayout::IdThenSep {
                strip_prefix,
                strip_index,
            },
            NameLayoutJson::BareThenArgs {} => NameLayout::BareThenArgs,
            NameLayoutJson::JsonFrame {
                name_key,
                args_key,
                echoes_name,
                message_start,
                text_start,
            } => NameLayout::JsonFrame {
                name_key,
                args_key,
                echoes_name,
                message_start: message_start.map(Into::into),
                text_start: text_start.map(Into::into),
            },
            NameLayoutJson::XmlInvoke {
                ns,
                invoke_prefix,
                invoke_suffix,
                invoke_close,
                seam_ws,
            } => NameLayout::XmlInvoke {
                ns: ns.into(),
                invoke_prefix,
                invoke_suffix,
                invoke_close,
                seam_ws,
            },
            NameLayoutJson::AttrInvoke {
                invoke_prefix,
                invoke_suffix,
                invoke_close,
                param_prefix,
                param_type,
                param_suffix,
                param_close,
                seam_ws,
            } => NameLayout::AttrInvoke {
                invoke_prefix,
                invoke_suffix,
                invoke_close,
                param_prefix,
                param_type,
                param_suffix,
                param_close,
                seam_ws,
            },
            NameLayoutJson::FunctionTag {
                open_prefix,
                open_suffix,
                close,
            } => NameLayout::FunctionTag {
                open_prefix,
                open_suffix,
                close,
            },
            NameLayoutJson::Channel {
                header_prefix,
                message_start,
                message_role,
                ns,
                section_begin,
                section_end,
                invoke_prefix,
                invoke_suffix,
                invoke_close,
            } => NameLayout::Channel {
                header_prefix,
                message_start: message_start.into(),
                message_role,
                ns: ns.into(),
                section_begin,
                section_end,
                invoke_prefix,
                invoke_suffix,
                invoke_close,
            },
            NameLayoutJson::Harmony {
                message_start,
                header_prefix,
                reasoning_closes,
                answer_open,
                answer_closes,
                call_closes,
                param_prefix,
                param_suffix,
                param_close,
            } => NameLayout::Harmony {
                message_start,
                header_prefix,
                reasoning_closes,
                answer_open,
                answer_closes,
                call_closes,
                param_prefix,
                param_suffix,
                param_close,
            },
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum DeliveryJson {
    Text {
        #[serde(default)]
        drop_markers: Vec<String>,
    },
    Id {
        string_delim: Option<MarkerJson>,
    },
}

impl From<DeliveryJson> for Delivery {
    fn from(d: DeliveryJson) -> Delivery {
        match d {
            DeliveryJson::Text { drop_markers } => Delivery::Text { drop_markers },
            DeliveryJson::Id { string_delim } => Delivery::Id {
                string_delim: string_delim.map(Into::into),
            },
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReasoningJson {
    open: MarkerJson,
    close: MarkerJson,
    #[serde(default)]
    strip_prefix: String,
    #[serde(default)]
    strip_suffix: String,
    #[serde(default)]
    close_suffix: String,
    #[serde(default)]
    close_suffix_optional: bool,
    default: ReasoningDefaultJson,
    prompt_start: PromptStartJson,
    /// Whether a call boundary marker inside the channel ends it; absent
    /// reads `true`, the existing documents' behavior.
    #[serde(default = "default_true")]
    exit_on_call_markers: bool,
}

fn default_true() -> bool {
    true
}

impl From<ReasoningJson> for ReasoningDef {
    fn from(r: ReasoningJson) -> ReasoningDef {
        ReasoningDef {
            open: r.open.into(),
            close: r.close.into(),
            strip_prefix: r.strip_prefix,
            strip_suffix: r.strip_suffix,
            close_suffix: r.close_suffix,
            close_suffix_optional: r.close_suffix_optional,
            default: r.default.into(),
            prompt_start: r.prompt_start.into(),
            exit_on_call_markers: r.exit_on_call_markers,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ReasoningDefaultJson {
    On,
    Off,
    Adaptive,
}

impl From<ReasoningDefaultJson> for ReasoningDefault {
    fn from(d: ReasoningDefaultJson) -> ReasoningDefault {
        match d {
            ReasoningDefaultJson::On => ReasoningDefault::On,
            ReasoningDefaultJson::Off => ReasoningDefault::Off,
            ReasoningDefaultJson::Adaptive => ReasoningDefault::Adaptive,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum PromptStartJson {
    PrefilledWhenOn,
    ModelEmitsOpen,
    ModelDecides,
}

impl From<PromptStartJson> for PromptStart {
    fn from(p: PromptStartJson) -> PromptStart {
        match p {
            PromptStartJson::PrefilledWhenOn => PromptStart::PrefilledWhenOn,
            PromptStartJson::ModelEmitsOpen => PromptStart::ModelEmitsOpen,
            PromptStartJson::ModelDecides => PromptStart::ModelDecides,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ArgumentSyntaxJson {
    Json,
    ParameterTags,
    KeyValue,
    NamespaceXml,
    GlmXml,
    AttrParameters,
    NamedParameters,
}

impl From<ArgumentSyntaxJson> for ArgumentSyntax {
    fn from(a: ArgumentSyntaxJson) -> ArgumentSyntax {
        match a {
            ArgumentSyntaxJson::Json => ArgumentSyntax::Json,
            ArgumentSyntaxJson::ParameterTags => ArgumentSyntax::ParameterTags,
            ArgumentSyntaxJson::KeyValue => ArgumentSyntax::KeyValue,
            ArgumentSyntaxJson::NamespaceXml => ArgumentSyntax::NamespaceXml,
            ArgumentSyntaxJson::GlmXml => ArgumentSyntax::GlmXml,
            ArgumentSyntaxJson::AttrParameters => ArgumentSyntax::AttrParameters,
            ArgumentSyntaxJson::NamedParameters => ArgumentSyntax::NamedParameters,
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "snake_case")]
enum ArgumentMarkersJson {
    #[default]
    Tokens,
    Text,
}

impl From<ArgumentMarkersJson> for ArgumentMarkers {
    fn from(m: ArgumentMarkersJson) -> ArgumentMarkers {
        match m {
            ArgumentMarkersJson::Tokens => ArgumentMarkers::Tokens,
            ArgumentMarkersJson::Text => ArgumentMarkers::Text,
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "snake_case")]
enum GlmXmlDialectJson {
    #[default]
    Glm,
    HyV4,
}

impl From<GlmXmlDialectJson> for GlmXmlDialect {
    fn from(d: GlmXmlDialectJson) -> GlmXmlDialect {
        match d {
            GlmXmlDialectJson::Glm => GlmXmlDialect::Glm,
            GlmXmlDialectJson::HyV4 => GlmXmlDialect::HyV4,
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "snake_case")]
enum ValueSeamJson {
    #[default]
    OneWhitespace,
    Empty,
}

impl From<ValueSeamJson> for ValueSeam {
    fn from(s: ValueSeamJson) -> ValueSeam {
        match s {
            ValueSeamJson::OneWhitespace => ValueSeam::OneWhitespace,
            ValueSeamJson::Empty => ValueSeam::Empty,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum WhitespaceJson {
    Compact,
    Spaced,
}

impl From<WhitespaceJson> for JsonWhitespace {
    fn from(w: WhitespaceJson) -> JsonWhitespace {
        match w {
            WhitespaceJson::Compact => JsonWhitespace::Compact,
            WhitespaceJson::Spaced => JsonWhitespace::Spaced,
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "snake_case")]
enum KeyOrderJson {
    #[default]
    Declared,
    Sorted,
}

impl From<KeyOrderJson> for JsonKeyOrder {
    fn from(o: KeyOrderJson) -> JsonKeyOrder {
        match o {
            KeyOrderJson::Declared => JsonKeyOrder::Declared,
            KeyOrderJson::Sorted => JsonKeyOrder::Sorted,
        }
    }
}

#[cfg(test)]
mod tests {
    use formatspec_wire::TokenId;
    use serde_json::{Value, json};

    use super::{SpecJsonError, spec_from_json};
    use crate::{ArgumentMarkers, ArgumentSyntax, Envelope, EnvelopeError, Marker, SpecError};

    fn parse(doc: Value) -> Result<crate::FormatSpec, SpecJsonError> {
        spec_from_json(&doc.to_string())
    }

    fn base_text() -> Value {
        json!({
            "format": "formatspec.spec",
            "spec_version": 1,
            "call": {
                "begin": {"text": "<tool_call>"},
                "end": {"text": "</tool_call>"},
                "name_layout": {"kind": "json_object", "name_key": "name", "args_key": "arguments"}
            },
            "delivery": {"kind": "text"},
            "argument_syntax": "json",
            "json_whitespace": "compact"
        })
    }

    fn base_id() -> Value {
        json!({
            "format": "formatspec.spec",
            "spec_version": 1,
            "call": {
                "begin": {"id": 100, "text": "<call>"},
                "end": {"id": 101, "text": "</call>"},
                "name_layout": {"kind": "prefixed", "prefix": "call:", "open": "{", "close": "}"}
            },
            "delivery": {"kind": "id"},
            "argument_syntax": "json",
            "json_whitespace": "compact"
        })
    }

    #[test]
    fn every_name_layout_arm_parses_to_its_topology() {
        let mut json_object = base_text();
        json_object["call"]["name_layout"] =
            json!({"kind": "json_object", "name_key": "name", "args_key": "arguments"});
        assert!(matches!(
            parse(json_object).unwrap().envelope(),
            Envelope::TextIncremental(_)
        ));

        let mut bare_then_sep = base_text();
        bare_then_sep["call"]["name_layout"] = json!({"kind": "bare_then_sep"});
        bare_then_sep["call"]["sep"] = json!({"text": "\n"});
        assert!(matches!(
            parse(bare_then_sep).unwrap().envelope(),
            Envelope::TextIncremental(_)
        ));

        let mut function_tag = base_text();
        function_tag["call"]["name_layout"] = json!({
            "kind": "function_tag",
            "open_prefix": "<function=",
            "open_suffix": ">",
            "close": "</function>"
        });
        function_tag["argument_syntax"] = json!("parameter_tags");
        assert!(matches!(
            parse(function_tag).unwrap().envelope(),
            Envelope::TextIncremental(_)
        ));

        // base_id is a Prefixed id-span.
        assert!(matches!(
            parse(base_id()).unwrap().envelope(),
            Envelope::IdSpan(_)
        ));

        let mut id_then_sep = base_id();
        id_then_sep["call"]["name_layout"] =
            json!({"kind": "id_then_sep", "strip_prefix": "functions.", "strip_index": true});
        id_then_sep["call"]["sep"] = json!({"id": 102, "text": ":"});
        assert!(matches!(
            parse(id_then_sep).unwrap().envelope(),
            Envelope::IdSpan(_)
        ));

        let mut bare_then_args = base_id();
        bare_then_args["call"]["name_layout"] = json!({"kind": "bare_then_args"});
        bare_then_args["argument_syntax"] = json!("glm_xml");
        assert!(matches!(
            parse(bare_then_args).unwrap().envelope(),
            Envelope::IdSpan(_)
        ));

        let mut xml_invoke = base_id();
        xml_invoke["call"]["name_layout"] = json!({
            "kind": "xml_invoke",
            "ns": {"id": 200058, "text": "<ns>"},
            "invoke_prefix": "<invoke name=\"",
            "invoke_suffix": "\">",
            "invoke_close": "</invoke>",
            "seam_ws": 1
        });
        xml_invoke["argument_syntax"] = json!("namespace_xml");
        assert!(matches!(
            parse(xml_invoke).unwrap().envelope(),
            Envelope::SectionBatch(_)
        ));
    }

    /// Absent, the key order is the schema's; a template that sorts its
    /// arguments says so.
    #[test]
    fn json_key_order_parses() {
        assert_eq!(
            parse(base_id()).unwrap().json_key_order(),
            crate::JsonKeyOrder::Declared
        );
        let mut sorted = base_id();
        sorted["json_key_order"] = json!("sorted");
        assert_eq!(
            parse(sorted).unwrap().json_key_order(),
            crate::JsonKeyOrder::Sorted
        );
    }

    #[test]
    fn both_marker_encodings_parse() {
        let id = parse(base_id()).unwrap();
        assert!(id.uses_id_markers());
        assert_eq!(id.call_begin().token_id(), Some(TokenId(100)));

        let text = parse(base_text()).unwrap();
        assert!(!text.uses_id_markers());
        assert_eq!(text.call_begin().token_id(), None);
        assert_eq!(text.call_begin().spelling(), "<tool_call>");
    }

    /// A text marker may say which token a tokenized prompt spells it with; an
    /// id marker already is that token, so a second one contradicts it.
    #[test]
    fn a_text_marker_may_carry_a_prompt_id() {
        let mut doc = base_text();
        doc["call"]["begin"] = json!({"text": "<tool_call>", "prompt_id": 7});
        let spec = parse(doc).unwrap();
        assert_eq!(
            *spec.call_begin(),
            Marker::text_with_prompt_id("<tool_call>", 7)
        );
        assert_eq!(
            spec.call_begin().token_id(),
            None,
            "still delivered as text"
        );
        assert_eq!(spec.call_begin().prompt_id(), Some(TokenId(7)));

        let mut both = base_id();
        both["call"]["begin"] = json!({"id": 100, "text": "<call>", "prompt_id": 7});
        assert!(matches!(parse(both), Err(SpecJsonError::Malformed(_))));
    }

    /// An id marker's token is `special` unless the document says otherwise,
    /// and only an id marker has a token to say it of.
    #[test]
    fn an_id_marker_may_say_its_token_is_not_special() {
        let mut doc = base_id();
        doc["call"]["begin"] = json!({"id": 100, "text": "<call>", "special": false});
        let spec = parse(doc).unwrap();
        assert_eq!(*spec.call_begin(), Marker::plain_id(100, "<call>"));
        assert_eq!(spec.call_begin().literal(), Some((TokenId(100), "<call>")));
        assert_eq!(spec.call_end().literal(), None, "special by default");

        let mut text = base_text();
        text["call"]["begin"] = json!({"text": "<tool_call>", "special": false});
        assert!(matches!(parse(text), Err(SpecJsonError::Malformed(_))));
    }

    #[test]
    fn every_bare_string_enum_value_maps_to_its_variant() {
        use crate::{JsonWhitespace, PromptStart, ReasoningDefault};

        // key_value, glm_xml and namespace_xml complete the ArgumentSyntax
        // arms (json and parameter_tags are covered by the layout test). Each
        // case asserts the decoded value, so a transposed mapping does not
        // pass silently.
        let mut key_value = base_id();
        key_value["delivery"] = json!({"kind": "id", "string_delim": {"id": 52, "text": "\""}});
        key_value["argument_syntax"] = json!("key_value");
        assert_eq!(
            parse(key_value).unwrap().argument_syntax(),
            ArgumentSyntax::KeyValue
        );

        let mut glm_xml = base_id();
        glm_xml["call"]["name_layout"] = json!({"kind": "bare_then_args"});
        glm_xml["argument_syntax"] = json!("glm_xml");
        assert_eq!(
            parse(glm_xml).unwrap().argument_syntax(),
            ArgumentSyntax::GlmXml
        );

        for (default, expected) in [
            ("on", ReasoningDefault::On),
            ("off", ReasoningDefault::Off),
            ("adaptive", ReasoningDefault::Adaptive),
        ] {
            for (prompt_start, expected_start) in [
                ("prefilled_when_on", PromptStart::PrefilledWhenOn),
                ("model_emits_open", PromptStart::ModelEmitsOpen),
                ("model_decides", PromptStart::ModelDecides),
            ] {
                let mut doc = base_text();
                doc["reasoning"] = json!({
                    "open": {"text": "<think>"},
                    "close": {"text": "</think>"},
                    "default": default,
                    "prompt_start": prompt_start
                });
                let spec = parse(doc).unwrap();
                let reasoning = spec.reasoning().expect("reasoning was set");
                assert_eq!(reasoning.default, expected);
                assert_eq!(reasoning.prompt_start, expected_start);
            }
        }

        for (whitespace, expected) in [
            ("compact", JsonWhitespace::Compact),
            ("spaced", JsonWhitespace::Spaced),
        ] {
            let mut doc = base_text();
            doc["json_whitespace"] = json!(whitespace);
            assert_eq!(parse(doc).unwrap().json_whitespace(), expected);
        }
    }

    /// A document that says nothing keeps the version-1 seam, so no shipped
    /// document's parse or spec id moves.
    #[test]
    fn value_seam_defaults_to_one_whitespace_and_parses_both_values() {
        use crate::ValueSeam;

        let mut function_tag = base_text();
        function_tag["call"]["name_layout"] = json!({
            "kind": "function_tag",
            "open_prefix": "<function=",
            "open_suffix": ">",
            "close": "</function>"
        });
        function_tag["argument_syntax"] = json!("parameter_tags");
        assert_eq!(
            parse(function_tag.clone()).unwrap().value_seam(),
            ValueSeam::OneWhitespace
        );
        for (seam, expected) in [
            ("one_whitespace", ValueSeam::OneWhitespace),
            ("empty", ValueSeam::Empty),
        ] {
            let mut doc = function_tag.clone();
            doc["value_seam"] = json!(seam);
            assert_eq!(parse(doc).unwrap().value_seam(), expected, "{seam}");
        }

        let mut unknown = function_tag;
        unknown["value_seam"] = json!("two_whitespace");
        assert!(matches!(parse(unknown), Err(SpecJsonError::Malformed(_))));

        let mut json_args = base_text();
        json_args["value_seam"] = json!("empty");
        assert!(matches!(
            parse(json_args),
            Err(SpecJsonError::Invalid(
                SpecError::ValueSeamWithoutParameterTags
            ))
        ));
    }

    /// A `parameter_tags` document that says nothing takes the Python
    /// literals, as every one did before the field existed; one whose
    /// template uses `tojson` turns them off. Only a `parameter_tags`
    /// document may state the field.
    #[test]
    fn python_literal_values_default_on_for_parameter_tags_only() {
        let mut function_tag = base_text();
        function_tag["call"]["name_layout"] = json!({
            "kind": "function_tag",
            "open_prefix": "<function=",
            "open_suffix": ">",
            "close": "</function>"
        });
        function_tag["argument_syntax"] = json!("parameter_tags");
        assert!(parse(function_tag.clone()).unwrap().python_literal_values());
        function_tag["python_literal_values"] = json!(false);
        assert!(!parse(function_tag).unwrap().python_literal_values());

        assert!(!parse(base_text()).unwrap().python_literal_values());
        let mut json_args = base_text();
        json_args["python_literal_values"] = json!(false);
        assert!(matches!(
            parse(json_args),
            Err(SpecJsonError::Invalid(
                SpecError::PythonLiteralValuesWithoutParameterTags
            ))
        ));
    }

    /// A document states how its vocabulary spells the `glm_xml` argument
    /// markers; absent, they are the single tokens GLM's spells them as. Only
    /// that syntax has argument markers to describe.
    #[test]
    fn argument_markers_default_to_tokens_and_need_glm_xml_arguments() {
        assert_eq!(
            parse(base_text()).unwrap().argument_markers(),
            ArgumentMarkers::Tokens,
            "an unstated spelling is GLM's"
        );

        let mut json_args = base_text();
        json_args["argument_markers"] = json!("text");
        assert!(matches!(
            parse(json_args),
            Err(SpecJsonError::Invalid(
                SpecError::ArgumentMarkersWithoutGlmXml
            ))
        ));

        let mut unknown = base_text();
        unknown["argument_markers"] = json!("bytes");
        assert!(matches!(parse(unknown), Err(SpecJsonError::Malformed(_))));
    }

    /// A document that says nothing reads no calls without tools, so no
    /// shipped document's parse or spec id moves unless it sets the field.
    #[test]
    fn parses_calls_without_tools_defaults_off() {
        assert!(!parse(base_text()).unwrap().parses_calls_without_tools());
        let mut doc = base_text();
        doc["parses_calls_without_tools"] = json!(true);
        assert!(parse(doc).unwrap().parses_calls_without_tools());
    }

    /// A document that says nothing reads a bare section opener as text, so
    /// no shipped document's parse or spec id moves unless it sets the field.
    #[test]
    fn parses_section_opener_without_namespace_defaults_off() {
        assert!(
            !parse(base_text())
                .unwrap()
                .parses_section_opener_without_namespace()
        );
        let mut doc = base_text();
        doc["parses_section_opener_without_namespace"] = json!(true);
        assert!(
            parse(doc)
                .unwrap()
                .parses_section_opener_without_namespace()
        );
    }

    /// A document that says nothing forbids nothing, so no shipped document's
    /// grammar or spec id moves unless it sets the field.
    #[test]
    fn content_in_tool_turn_excludes_default_to_none_and_reject_an_empty_spelling() {
        assert!(
            parse(base_text())
                .unwrap()
                .content_in_tool_turn_excludes()
                .is_empty()
        );
        let mut doc = base_text();
        doc["content_in_tool_turn_excludes"] = json!(["<invoke", "</invoke>"]);
        assert_eq!(
            parse(doc).unwrap().content_in_tool_turn_excludes(),
            ["<invoke", "</invoke>"]
        );
        let mut empty = base_text();
        empty["content_in_tool_turn_excludes"] = json!([""]);
        assert!(matches!(
            parse(empty),
            Err(SpecJsonError::Invalid(SpecError::EmptyMarkerSpelling))
        ));
    }

    /// The model writes content up to its own calls opener, so excluding any
    /// part of it would leave the document unable to call.
    #[test]
    fn content_in_tool_turn_excludes_reject_a_part_of_the_specs_own_markers() {
        let mut doc = base_text();
        doc["content_in_tool_turn_excludes"] = json!(["<invoke", "tool_call>"]);
        assert!(matches!(
            parse(doc),
            Err(SpecJsonError::Invalid(SpecError::ExcludesOwnMarker(exclude)))
                if exclude == "tool_call>"
        ));
    }

    #[test]
    fn unknown_field_is_rejected() {
        let mut top_level = base_text();
        top_level["typo"] = json!("oops");
        assert!(matches!(parse(top_level), Err(SpecJsonError::Malformed(_))));

        let mut nested = base_text();
        nested["call"]["typo"] = json!(1);
        assert!(matches!(parse(nested), Err(SpecJsonError::Malformed(_))));

        // Without this check, a misspelled field silently takes its default.
        let mut layout = base_id();
        layout["call"]["name_layout"] = json!({
            "kind": "json_frame",
            "name_key": "name",
            "args_key": "args",
            "echo_name": true
        });
        assert!(matches!(parse(layout), Err(SpecJsonError::Malformed(_))));

        let mut unit_layout = base_text();
        unit_layout["call"]["name_layout"] =
            json!({"kind": "bare_then_args", "strip_prefix": "functions."});
        assert!(matches!(
            parse(unit_layout),
            Err(SpecJsonError::Malformed(_))
        ));

        let mut delivery = base_text();
        delivery["delivery"] = json!({"kind": "text", "drop_marker": ["<eot>"]});
        assert!(matches!(parse(delivery), Err(SpecJsonError::Malformed(_))));
    }

    #[test]
    fn model_and_aliases_keys_are_rejected() {
        // The document carries no model identity, so these are unknown fields.
        for key in ["model", "aliases"] {
            let mut doc = base_text();
            doc[key] = json!("gemma4");
            assert!(
                matches!(parse(doc), Err(SpecJsonError::Malformed(_))),
                "{key} must be rejected"
            );
        }
    }

    #[test]
    fn wrong_format_tag_is_rejected() {
        let mut doc = base_text();
        doc["format"] = json!("something.else");
        assert!(matches!(parse(doc), Err(SpecJsonError::WrongFormat { .. })));
    }

    #[test]
    fn wrong_spec_version_is_rejected() {
        let mut doc = base_text();
        doc["spec_version"] = json!(2);
        assert!(matches!(
            parse(doc),
            Err(SpecJsonError::WrongVersion { found: 2 })
        ));
    }

    #[test]
    fn malformed_json_is_reported() {
        assert!(matches!(
            spec_from_json("{ not json"),
            Err(SpecJsonError::Malformed(_))
        ));
    }

    #[test]
    fn deferred_topology_is_rejected_at_parse() {
        // A text-delivered id-span (Prefixed) layout forms no walkable topology;
        // the sole entry rejects it fail-closed as a topology error.
        let mut mismatch = base_text();
        mismatch["call"]["name_layout"] =
            json!({"kind": "prefixed", "prefix": "call:", "open": "{", "close": "}"});
        assert!(matches!(
            parse(mismatch),
            Err(SpecJsonError::Invalid(SpecError::Topology(
                EnvelopeError::LayoutDeliveryMismatch
            )))
        ));

        // A separator on a layout that frames without one is unused.
        let mut unused_sep = base_text();
        unused_sep["call"]["sep"] = json!({"text": ":"});
        assert!(matches!(
            parse(unused_sep),
            Err(SpecJsonError::Invalid(SpecError::Topology(
                EnvelopeError::UnusedSeparator
            )))
        ));
    }

    #[test]
    fn intrinsic_invalidity_surfaces_as_invalid() {
        // key_value without an id string delimiter is an intrinsic build error,
        // surfaced through the Invalid arm.
        let mut doc = base_id();
        doc["argument_syntax"] = json!("key_value");
        assert!(matches!(
            parse(doc),
            Err(SpecJsonError::Invalid(
                SpecError::KeyValueRequiresStringDelim
            ))
        ));
    }

    #[test]
    fn synthetic_testmodel_is_a_valid_id_span_spec() {
        let spec = crate::testing::synthetic_spec();
        assert!(matches!(spec.envelope(), Envelope::IdSpan(_)));
        assert!(spec.uses_id_markers());
        assert!(spec.reasoning().is_some());
        assert_eq!(spec.argument_syntax(), ArgumentSyntax::Json);
    }
}
