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

//! Every argument surface the fold can emit, compiled by the real backend from
//! the node the fold really produced.
//!
//! A hand-written node naming a style proves nothing about that style: it can
//! carry settings the fold never emits and compile on settings the fold never
//! uses. So every case here starts at the front door and ends at the compiler.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintPolicy, ConstraintRequest, Constraints, FormatSpec, PlanOptions, ReasoningIntent,
    ToolChoice, plan_constraints_with, spec_from_json,
    testing::{certified_prompt, plan_holding_schemas},
};
use formatspec_engine::{GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::json;

const CALL_BEGIN: u32 = 100;
const CALL_END: u32 = 101;
const CALL_SEP: u32 = 104;
const STRING_DELIM: u32 = 52;
const STOP: TokenId = TokenId(0);
/// Byte `b` is the token at `BYTE_BASE + b`, so the marker ids stay clear of it.
const BYTE_BASE: u32 = 256;

fn vocab() -> VocabInfo {
    let markers = [
        (STOP.get(), ""),
        (STRING_DELIM, "\""),
        (CALL_BEGIN, "<tool_call>"),
        (CALL_END, "</tool_call>"),
        (CALL_SEP, ":"),
    ];
    let mut encoded: Vec<Vec<u8>> = (0..BYTE_BASE)
        .map(|id| format!("<unused{id}>").into_bytes())
        .collect();
    for (id, text) in markers {
        encoded[id as usize] = text.as_bytes().to_vec();
    }
    encoded.extend((0u16..256).map(|byte| vec![byte as u8]));
    VocabInfo {
        encoded_vocab: encoded,
        vocab_size: VocabSize(512),
        eos_token_ids: vec![STOP],
        specials: Vec::new(),
    }
}

/// The three argument surfaces, over one id-close layout so the surface is the
/// only thing that differs between them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Surface {
    Json,
    KeyValue,
    ParameterTags,
}

impl Surface {
    const ALL: [Surface; 3] = [Surface::Json, Surface::KeyValue, Surface::ParameterTags];

    fn name(self) -> &'static str {
        match self {
            Surface::Json => "json",
            Surface::KeyValue => "key_value",
            Surface::ParameterTags => "parameter_tags",
        }
    }

    fn spec(self) -> FormatSpec {
        spec_from_json(&self.document().to_string()).expect("the surface builds a valid spec")
    }

    fn document(self) -> serde_json::Value {
        let delivery = match self {
            Surface::KeyValue => {
                json!({"kind": "id", "string_delim": {"id": STRING_DELIM, "text": "\""}})
            }
            _ => json!({"kind": "id"}),
        };
        json!({
            "format": "formatspec.spec",
            "spec_version": 1,
            "call": {
                "begin": {"id": CALL_BEGIN, "text": "<tool_call>"},
                "end": {"id": CALL_END, "text": "</tool_call>"},
                "sep": {"id": CALL_SEP, "text": ":"},
                "name_layout": {"kind": "id_then_sep", "strip_prefix": "", "strip_index": false},
            },
            "delivery": delivery,
            "reasoning": {
                "open": {"text": "<think>"},
                "close": {"text": "</think>"},
                "default": "off",
                "prompt_start": "prefilled_when_on",
            },
            "argument_syntax": self.name(),
            "json_whitespace": "compact",
        })
    }
}

fn plan(surface: Surface, tools_json: &str) -> Constraints {
    plan_spec(&surface.spec(), tools_json)
}

fn plan_spec(spec: &FormatSpec, tools_json: &str) -> Constraints {
    plan_holding_schemas(
        spec,
        &ConstraintRequest {
            tools_json,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: false,
            reasoning_intent: ReasoningIntent::Off,
        },
        &certified_prompt(),
    )
    .expect("the front door plans this request")
}

/// The compiler's verdict on the grammar the fold built for `parameters`.
fn compile(surface: Surface, parameters: &serde_json::Value) -> Result<MatcherSession, String> {
    let tools = json!([{
        "type": "function",
        "function": {"name": "get_weather", "parameters": parameters},
    }]);
    session(&plan(surface, &tools.to_string()))
}

fn session(constraints: &Constraints) -> Result<MatcherSession, String> {
    let payload = constraints
        .payload
        .as_ref()
        .expect("a tools request carries a grammar");
    let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
    GrammarRuntime::new(Arc::new(backend))
        .admit(payload)
        .map_err(|err| err.to_string())
}

/// The schemas a real `tools` array carries, spanning the ways an object can be
/// declared: optional-only, partly required, open, closed, nested, and empty.
fn schema_matrix() -> Vec<(&'static str, serde_json::Value)> {
    vec![
        (
            "all optional properties",
            json!({"type": "object", "properties": {"unit": {"type": "string"}}}),
        ),
        (
            "some required properties",
            json!({
                "type": "object",
                "properties": {"location": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["location"],
            }),
        ),
        ("no properties, open", json!({"type": "object"})),
        (
            "no properties, closed",
            json!({"type": "object", "additionalProperties": false}),
        ),
        (
            "nested object",
            json!({
                "type": "object",
                "properties": {
                    "filter": {"type": "object", "properties": {"since": {"type": "string"}}},
                },
                "required": ["filter"],
            }),
        ),
        (
            "array of objects",
            json!({
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"id": {"type": "integer"}}},
                    },
                },
                "required": ["items"],
            }),
        ),
        (
            "enum",
            json!({
                "type": "object",
                "properties": {"unit": {"type": "string", "enum": ["c", "f"]}},
                "required": ["unit"],
            }),
        ),
        ("empty schema", json!({})),
    ]
}

#[test]
fn every_surface_compiles_every_shape_a_tool_schema_takes() {
    let mut failures = Vec::new();
    for surface in Surface::ALL {
        for (label, parameters) in schema_matrix() {
            if let Err(err) = compile(surface, &parameters) {
                failures.push(format!("{} / {label}: {err}", surface.name()));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_parameter_tag_call_with_only_optional_parameters_compiles() {
    let parameters = json!({
        "type": "object",
        "properties": {"location": {"type": "string"}, "unit": {"type": "string"}},
    });
    compile(Surface::ParameterTags, &parameters).expect("all-optional parameter tags compile");
}

#[test]
fn real_tool_arrays_reach_a_grammar_on_every_surface() {
    // The two shapes an OpenAI `tools` array actually arrives in: a required
    // parameter beside an optional one, and no `required` key at all.
    let weather = r#"[{"type":"function","function":{
        "name":"get_current_weather",
        "description":"Get the current weather in a given location",
        "parameters":{"type":"object","properties":{
            "location":{"type":"string","description":"City and state, e.g. Boston, MA"},
            "unit":{"type":"string","enum":["celsius","fahrenheit"]}},
        "required":["location"]}}}]"#;
    let search = r#"[{"type":"function","function":{
        "name":"search_documents",
        "description":"Search the document index",
        "parameters":{"type":"object","properties":{
            "query":{"type":"string"},
            "limit":{"type":"integer"},
            "tags":{"type":"array","items":{"type":"string"}},
            "include_archived":{"type":"boolean"}}}}}]"#;
    for surface in Surface::ALL {
        for (label, tools) in [
            ("get_current_weather", weather),
            ("search_documents", search),
        ] {
            session(&plan(surface, tools))
                .unwrap_or_else(|err| panic!("{} / {label}: {err}", surface.name()));
        }
    }
}

/// A tool with two required string parameters, so a driven stream has to write
/// both tags and the seam between them.
const TWO_PARAMETER_TOOL: &str = r#"[{"type":"function","function":{
    "name":"get_weather",
    "parameters":{"type":"object","properties":{
        "location":{"type":"string"},"unit":{"type":"string"}},
    "required":["location","unit"]}}}]"#;

fn byte(b: u8) -> TokenId {
    TokenId(BYTE_BASE + u32::from(b))
}

/// One call, as the tokens a byte-per-token vocabulary would emit for it.
fn call_tokens(name: &str, body: &str) -> Vec<TokenId> {
    let mut tokens = vec![TokenId(CALL_BEGIN)];
    tokens.extend(name.bytes().map(byte));
    tokens.push(TokenId(CALL_SEP));
    tokens.extend(body.bytes().map(byte));
    tokens
}

/// Feeds `tokens`, requiring each in turn, and hands the session back so a caller
/// can ask what it would refuse next. Asserting per step names the token that
/// diverged rather than a dead grammar further along.
fn drive(constraints: &Constraints, tokens: &[TokenId]) -> MatcherSession {
    let mut session = session(constraints).expect("the fold's grammar is admitted");
    for (step, &token) in tokens.iter().enumerate() {
        session.fill();
        assert!(
            session.error().is_none(),
            "step {step}: {:?}",
            session.error()
        );
        assert!(
            session.mask().is_allowed(token),
            "step {step}: the grammar forbids token {token}"
        );
        assert_eq!(session.try_consume_tokens(&[token]), 1, "step {step}");
    }
    session
}

#[test]
fn the_parameter_tag_grammar_admits_the_template_s_own_newlines() {
    let constraints = plan(Surface::ParameterTags, TWO_PARAMETER_TOOL);
    let body = "<parameter=location>\nParis\n</parameter>\n\
                <parameter=unit>\ncelsius\n</parameter>\n";
    let mut tokens = call_tokens("get_weather", body);
    tokens.push(TokenId(CALL_END));
    drive(&constraints, &tokens);
}

/// A recursive root reference builds the parameters as tags at the root and its
/// nested self as a JSON object, not as the root's tags again.
#[test]
fn a_recursive_root_reference_nests_as_json_below_the_parameter_tags() {
    let tools = r##"[{"type":"function","function":{"name":"get_weather","parameters":{
        "$ref":"#/$defs/node","$defs":{"node":{"type":"object","properties":{
            "name":{"type":"string"},"child":{"$ref":"#/$defs/node"}}}}}}}]"##;
    let constraints = plan(Surface::ParameterTags, tools);
    let body = "<parameter=child>\n{\"name\": \"a\"}\n</parameter>\n";
    let mut tokens = call_tokens("get_weather", body);
    tokens.push(TokenId(CALL_END));
    drive(&constraints, &tokens);
}

/// Whether the grammar takes every one of `tokens` in turn.
fn accepts(constraints: &Constraints, tokens: &[TokenId]) -> bool {
    let mut session = session(constraints).expect("the fold's grammar is admitted");
    tokens.iter().all(|&token| {
        session.fill();
        session.error().is_none()
            && session.mask().is_allowed(token)
            && session.try_consume_tokens(&[token]) == 1
    })
}

/// A non-strict tool's grammar is its envelope alone on every surface: its
/// arguments may name an undeclared member and leave a required one out, which
/// its declared schema refuses when a policy holds the tool strict.
#[test]
fn a_non_strict_tool_under_a_policy_takes_any_object_on_every_surface() {
    for surface in Surface::ALL {
        let body = match surface {
            Surface::Json => r#"{"other":1}"#,
            Surface::KeyValue => "{other:1}",
            Surface::ParameterTags => "<parameter=other>\n1\n</parameter>\n",
        };
        let mut tokens = call_tokens("get_weather", body);
        tokens.push(TokenId(CALL_END));
        let plan = |policy| {
            plan_constraints_with(
                &surface.spec(),
                &ConstraintRequest {
                    tools_json: TWO_PARAMETER_TOOL,
                    tool_choice: ToolChoice::Auto,
                    response_schema: None,
                    parallel_tool_calls: false,
                    reasoning_intent: ReasoningIntent::Off,
                },
                &certified_prompt(),
                &PlanOptions::relaxed().with_tool_call_policy(policy),
            )
            .expect("the front door plans this request")
        };
        let envelope = plan(ConstraintPolicy::DefaultStrictFalseAndBestEffort);
        assert!(accepts(&envelope, &tokens), "{}", surface.name());
        assert!(
            !accepts(
                &plan(ConstraintPolicy::ForceStrictTrueAndBestEffort),
                &tokens
            ),
            "{}",
            surface.name()
        );
    }
}

#[test]
fn the_seam_between_parameter_tags_holds_one_newline_only() {
    let constraints = plan(Surface::ParameterTags, TWO_PARAMETER_TOOL);
    let body = "<parameter=location>\nParis\n</parameter>\n";
    let mut session = drive(&constraints, &call_tokens("get_weather", body));
    session.fill();
    assert!(
        !session.mask().is_allowed(byte(b'\n')),
        "a second newline in the seam must be refused"
    );
}

/// A template that sorts its argument keys gets a grammar that takes them
/// sorted, down to an object the backend matches as an `enum` literal, and
/// refuses the order the schema declares; without the field it is the reverse.
#[test]
fn a_sorted_key_order_takes_arguments_sorted_and_refuses_the_declared_order() {
    let tools = r#"[{"type":"function","function":{"name":"get_weather","parameters":{
        "type":"object","properties":{
            "units":{"type":"string"},
            "city":{"enum":[{"name":"Paris","country":"FR"}]}},
        "required":["units","city"]}}}]"#;
    let call = |body: &str| {
        let mut tokens = call_tokens("get_weather", body);
        tokens.push(TokenId(CALL_END));
        tokens
    };
    let sorted_call = call(r#"{"city":{"country":"FR","name":"Paris"},"units":"c"}"#);
    let declared_call = call(r#"{"units":"c","city":{"name":"Paris","country":"FR"}}"#);
    let sorted_keys_only = call(r#"{"city":{"name":"Paris","country":"FR"},"units":"c"}"#);

    let declared = plan(Surface::Json, tools);
    assert!(accepts(&declared, &declared_call));
    assert!(!accepts(&declared, &sorted_call));

    let mut document = Surface::Json.document();
    document["json_key_order"] = json!("sorted");
    let spec = spec_from_json(&document.to_string()).expect("a sorted spec is valid");
    let sorted = plan_spec(&spec, tools);
    assert!(accepts(&sorted, &sorted_call));
    assert!(!accepts(&sorted, &declared_call));
    assert!(!accepts(&sorted, &sorted_keys_only));
}

/// Plans a spec with the surface's layout and the given `json_whitespace`.
fn plan_with_whitespace(surface: Surface, whitespace: &str, tools_json: &str) -> Constraints {
    let mut document = surface.document();
    document["json_whitespace"] = json!(whitespace);
    let spec = spec_from_json(&document.to_string()).expect("the surface builds a valid spec");
    plan_spec(&spec, tools_json)
}

fn plan_response(surface: Surface, schema: &str) -> Constraints {
    plan_holding_schemas(
        &surface.spec(),
        &ConstraintRequest {
            tools_json: "[]",
            tool_choice: ToolChoice::Auto,
            response_schema: Some(schema),
            parallel_tool_calls: false,
            reasoning_intent: ReasoningIntent::Off,
        },
        &certified_prompt(),
    )
    .expect("the front door plans a response_format request")
}

/// A tool with one free-form object argument, `limits`.
const FREE_OBJECT_TOOL: &str = r#"[{"type":"function","function":{"name":"get_weather","parameters":{
    "type":"object","properties":{"limits":{"type":"object"}},
    "required":["limits"]}}}]"#;

/// Writes `value` as the `limits` argument in the syntax of `surface`.
fn limits_body(surface: Surface, value: &str) -> String {
    match surface {
        Surface::Json => format!("{{\"limits\":{value}}}"),
        Surface::KeyValue => format!("{{limits:{value}}}"),
        Surface::ParameterTags => format!("<parameter=limits>\n{value}\n</parameter>\n"),
    }
}

fn admits(constraints: &Constraints, body: &str) -> bool {
    let mut tokens = call_tokens("get_weather", body);
    tokens.push(TokenId(CALL_END));
    accepts(constraints, &tokens)
}

/// A free-form object accepts more than one pair on every surface.
#[test]
fn a_free_form_object_takes_more_than_one_pair_on_every_surface() {
    for surface in Surface::ALL {
        let value = match surface {
            Surface::KeyValue => "{cpu:2,memory:4}",
            _ => "{\"cpu\":2,\"memory\":4}",
        };
        assert!(
            admits(
                &plan(surface, FREE_OBJECT_TOOL),
                &limits_body(surface, value)
            ),
            "{}",
            surface.name()
        );
    }
}

/// A free-form object uses the spec's separators. A compact spec refuses `, `.
/// A spaced spec requires it. The XML styles accept at most one whitespace
/// character.
#[test]
fn a_free_form_object_s_seams_follow_the_spec_s_separators() {
    let compact = plan(Surface::Json, FREE_OBJECT_TOOL);
    assert!(admits(&compact, r#"{"limits":{"cpu":2,"memory":4}}"#));
    assert!(!admits(&compact, r#"{"limits":{"cpu":2, "memory":4}}"#));
    let compact = plan(Surface::KeyValue, FREE_OBJECT_TOOL);
    assert!(admits(&compact, "{limits:{cpu:2,memory:4}}"));
    assert!(!admits(&compact, "{limits:{cpu:2, memory:4}}"));

    let spaced = plan_with_whitespace(Surface::Json, "spaced", FREE_OBJECT_TOOL);
    assert!(admits(&spaced, r#"{"limits": {"cpu": 2, "memory": 4}}"#));
    assert!(!admits(&spaced, r#"{"limits": {"cpu": 2,"memory": 4}}"#));

    let tags = plan(Surface::ParameterTags, FREE_OBJECT_TOOL);
    assert!(admits(
        &tags,
        &limits_body(Surface::ParameterTags, "{\"cpu\":2, \"memory\":4}")
    ));
    assert!(!admits(
        &tags,
        &limits_body(Surface::ParameterTags, "{\"cpu\":2,  \"memory\":4}")
    ));
}

/// An XML style with a spaced spec requires `, ` in a free-form object, the
/// way Qwen 3.5's chat template writes it.
#[test]
fn a_spaced_xml_spec_refuses_a_compact_free_form_object() {
    let tags = plan_with_whitespace(Surface::ParameterTags, "spaced", FREE_OBJECT_TOOL);
    let spaced = limits_body(Surface::ParameterTags, "{\"cpu\": 2, \"memory\": 4}");
    let compact = limits_body(Surface::ParameterTags, "{\"cpu\":2,\"memory\":4}");
    assert!(admits(&tags, &spaced));
    assert!(!admits(&tags, &compact));
}

/// A free-form value refuses a long whitespace run on every surface.
#[test]
fn a_whitespace_run_inside_a_free_form_value_is_refused_on_every_surface() {
    let run = "\n".repeat(40);
    for surface in Surface::ALL {
        let constraints = plan(surface, FREE_OBJECT_TOOL);
        let (pair, nested) = match surface {
            Surface::KeyValue => (format!("{{{run}cpu:2}}"), format!("{{a:[{run}1]}}")),
            _ => (format!("{{{run}\"cpu\":2}}"), format!("{{\"a\":[{run}1]}}")),
        };
        for value in [pair, nested, "{\n\n}".to_string()] {
            assert!(
                !admits(&constraints, &limits_body(surface, &value)),
                "{}: {value:?}",
                surface.name()
            );
        }
    }
}

/// A tool with no `parameters` accepts compact pairs and refuses a long
/// whitespace run.
#[test]
fn a_tool_without_parameters_takes_compact_pairs_and_refuses_a_whitespace_run() {
    let tools = r#"[{"type":"function","function":{"name":"get_weather"}}]"#;
    let run = "\n".repeat(40);
    for (surface, pairs, padded) in [
        (
            Surface::Json,
            "{\"a\":1,\"b\":2}".to_string(),
            format!("{{{run}\"a\":1}}"),
        ),
        (
            Surface::KeyValue,
            "{a:1,b:2}".to_string(),
            format!("{{{run}a:1}}"),
        ),
    ] {
        let constraints = plan(surface, tools);
        assert!(admits(&constraints, &pairs), "{}", surface.name());
        assert!(!admits(&constraints, &padded), "{}", surface.name());
    }
}

/// A free-form `response_format` root accepts at most 16 whitespace
/// characters per run.
#[test]
fn a_free_form_response_root_is_bounded_at_sixteen_whitespace_characters() {
    let constraints = plan_response(Surface::Json, r#"{"type":"object"}"#);
    let answer = |run: usize| -> Vec<TokenId> {
        format!("{{{}\"a\":1}}", "\n".repeat(run))
            .bytes()
            .map(byte)
            .chain(std::iter::once(STOP))
            .collect()
    };
    assert!(accepts(&constraints, &answer(16)));
    assert!(!accepts(&constraints, &answer(17)));
}
