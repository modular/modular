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

//! Planning under a [`ConstraintPolicy`]: which tools the grammar holds to their
//! schema, and which to their envelope alone.

use formatspec_wire::TokenId;
use serde_json::{Value, json};

use super::*;
use crate::{
    events::{Event, Piece, testing::run},
    reasoning::PromptOrigin,
};

/// A non-strict tool with keywords every argument syntax drops.
const WEATHER: &str = r#"{"type":"function","function":{"name":"get_weather","parameters":{
    "type":"object","properties":{"city":{"type":"string","pattern":"^.*$","maxLength":1000}},
    "required":["city"]}}}"#;

/// A strict tool with a keyword every argument syntax drops.
const STRICT_TIME: &str = r#"{"type":"function","function":{"name":"get_time","strict":true,
    "parameters":{"type":"object","properties":{"tz":{"type":"string","maxLength":1000}},
    "required":["tz"]}}}"#;

/// A schema whose `$ref` is not a local pointer, which no engine compiles.
const FOREIGN_REF: &str = r#"{"type":"function","function":{"name":"add_node","parameters":{
    "type":"object","properties":{"node":{"$ref":"/$defs/NodeDuplicate"}},
    "$defs":{"NodeDuplicate":{"type":"string"}}}}}"#;

const SCHEMA: &str = r#"{"type":"object","properties":{"answer":{"type":"string"}}}"#;

fn tools(tools: &[&str]) -> String {
    format!("[{}]", tools.join(","))
}

fn minimax() -> FormatSpec {
    crate::spec_from_json(crate::specs::MINIMAX_M3).expect("the shipped MiniMax-M3 spec")
}

fn qwen() -> FormatSpec {
    crate::spec_from_json(crate::specs::QWEN3_5).expect("the shipped Qwen 3.5 spec")
}

fn plan_with(
    spec: &FormatSpec,
    tools_json: &str,
    tool_choice: ToolChoice,
    response_schema: Option<&str>,
    options: &PlanOptions,
) -> Result<Constraints, PlanError> {
    plan_constraints_with(
        spec,
        &ConstraintRequest {
            tools_json,
            tool_choice,
            response_schema,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Off,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::Pretokenized,
            explicit_initial_state: Some(InitialReasoningState::Inactive),
        },
        options,
    )
}

/// What the orchestrator plans with: relaxed, under `policy`.
fn plan_under(
    spec: &FormatSpec,
    tools_json: &str,
    tool_choice: ToolChoice,
    response_schema: Option<&str>,
    policy: ConstraintPolicy,
) -> Constraints {
    plan_with(
        spec,
        tools_json,
        tool_choice,
        response_schema,
        &PlanOptions::relaxed().with_tool_call_policy(policy),
    )
    .unwrap_or_else(|error| panic!("{policy:?} plans {tools_json}: {error:?}"))
}

fn tag(constraints: &Constraints) -> &str {
    let Some(GrammarPayload::Xgrammar { tag, .. }) = constraints.payload.as_ref() else {
        panic!("a grammar is planned");
    };
    tag.as_json()
}

/// Every `json_schema` node the grammar folds.
fn schema_nodes(constraints: &Constraints) -> Vec<Value> {
    fn walk(value: &Value, found: &mut Vec<Value>) {
        match value {
            Value::Object(object) => {
                if object.get("type").and_then(Value::as_str) == Some("json_schema") {
                    found.push(value.clone());
                }
                object.values().for_each(|value| walk(value, found));
            }
            Value::Array(values) => values.iter().for_each(|value| walk(value, found)),
            _ => {}
        }
    }
    let document: Value = serde_json::from_str(tag(constraints)).expect("the tag is JSON");
    let mut found = Vec::new();
    walk(&document, &mut found);
    found
}

/// Whether `node` takes any JSON object as a call's arguments: the open object,
/// and no member pairing, which closes a `namespace_xml` one to none.
fn takes_any_object(node: &Value) -> bool {
    let constraints: Vec<&String> = node["json_schema"]
        .as_object()
        .map(|schema| {
            schema
                .keys()
                .filter(|key| !key.starts_with("x-modular-"))
                .collect()
        })
        .unwrap_or_default();
    constraints == ["type"]
        && node["json_schema"]["type"] == "object"
        && node.get("xml_require_paired_tags").is_none()
}

/// Whether the grammar's only argument node takes any JSON object.
fn only_takes_any_object(constraints: &Constraints) -> bool {
    matches!(&schema_nodes(constraints)[..], [node] if takes_any_object(node))
}

fn offered(tool: &str, strict: bool, enforcement: ToolEnforcement) -> OfferedTool {
    OfferedTool {
        tool: tool.to_string(),
        strict,
        enforcement,
    }
}

fn dropped_tools(constraints: &Constraints) -> BTreeSet<&str> {
    constraints
        .dropped
        .iter()
        .map(|dropped| dropped.tool.as_str())
        .collect()
}

/// A non-strict tool is folded as the open object a parameterless tool is: no
/// schema keyword of its own reaches the grammar, so none is dropped and none
/// is reported. The strict tool beside it keeps its schema and its drops, and
/// the parser still reads the non-strict tool's calls by its declared schema.
#[test]
fn a_non_strict_tool_folds_its_envelope_alone() {
    let spec = minimax();
    let both = tools(&[WEATHER, STRICT_TIME]);
    let planned = plan_under(
        &spec,
        &both,
        ToolChoice::Auto,
        None,
        ConstraintPolicy::DefaultStrictFalseAndBestEffort,
    );

    let nodes = schema_nodes(&planned);
    assert_eq!(
        nodes.iter().filter(|node| takes_any_object(node)).count(),
        1,
        "{nodes:?}"
    );
    assert!(
        !tag(&planned).contains("city") && !tag(&planned).contains("^.*$"),
        "nothing of the non-strict tool's schema is folded: {}",
        tag(&planned)
    );
    assert!(tag(&planned).contains("\"tz\""), "{}", tag(&planned));
    assert_eq!(dropped_tools(&planned), BTreeSet::from(["get_time"]));
    assert!(planned.relaxed.is_empty());
    assert_eq!(
        planned.offered,
        [
            offered("get_weather", false, ToolEnforcement::Envelope),
            offered("get_time", true, ToolEnforcement::Schema),
        ]
    );
    let declared: Value =
        serde_json::from_str::<Value>(WEATHER).unwrap()["function"]["parameters"].clone();
    assert_eq!(planned.seed.argument_schema("get_weather"), Some(&declared));

    // Strict under the policy, the same tool's schema is folded, and its drops
    // counted.
    let forced = plan_under(
        &spec,
        &both,
        ToolChoice::Auto,
        None,
        ConstraintPolicy::ForceStrictTrueAndBestEffort,
    );
    assert!(tag(&forced).contains("city"), "{}", tag(&forced));
    assert_eq!(
        dropped_tools(&forced),
        BTreeSet::from(["get_weather", "get_time"])
    );
    assert_eq!(
        forced.offered,
        [
            offered("get_weather", true, ToolEnforcement::Schema),
            offered("get_time", true, ToolEnforcement::Schema),
        ]
    );
}

/// A tool that declares no parameters takes none on `namespace_xml` when the
/// policy holds it strict; only a non-strict tool's envelope drops the pairing
/// that empties the open object there.
#[test]
fn a_parameterless_tool_still_takes_no_arguments() {
    let spec = minimax();
    let ping = |strict: bool| {
        json!([{"type": "function", "function": {"name": "ping", "strict": strict}}]).to_string()
    };
    for (policy, strict) in [
        (ConstraintPolicy::ForceStrictTrueAndBestEffort, false),
        (ConstraintPolicy::DefaultStrictFalseAndBestEffort, true),
    ] {
        let planned = plan_under(&spec, &ping(strict), ToolChoice::Auto, None, policy);
        let nodes = schema_nodes(&planned);
        assert!(
            matches!(&nodes[..], [node] if node["xml_require_paired_tags"] == true),
            "{policy:?}: {nodes:?}"
        );
    }
    let free = plan_under(
        &spec,
        &ping(false),
        ToolChoice::Auto,
        None,
        ConstraintPolicy::DefaultStrictFalseAndBestEffort,
    );
    assert!(only_takes_any_object(&free), "{}", tag(&free));
}

/// A schema no engine compiles stays out of the grammar when its tool is not
/// strict, so the request is served rather than refused by the engine.
#[test]
fn an_uncompilable_ref_on_a_non_strict_tool_never_reaches_the_grammar() {
    let spec = minimax();
    let foreign = tools(&[FOREIGN_REF]);
    let forced = plan_under(
        &spec,
        &foreign,
        ToolChoice::Auto,
        None,
        ConstraintPolicy::ForceStrictTrueAndBestEffort,
    );
    assert!(tag(&forced).contains("NodeDuplicate"), "{}", tag(&forced));

    for policy in [
        ConstraintPolicy::ForceStrictFalse,
        ConstraintPolicy::DefaultStrictFalseAndBestEffort,
        ConstraintPolicy::DefaultStrictFalseAndRejectUnsupported,
    ] {
        let planned = plan_under(&spec, &foreign, ToolChoice::Auto, None, policy);
        assert!(!tag(&planned).contains("NodeDuplicate"), "{policy}");
        assert!(only_takes_any_object(&planned), "{}", tag(&planned));
        assert!(planned.dropped.is_empty(), "{policy}");
    }
}

/// A named choice is no promise of its own under a policy: a non-strict named
/// tool gets its envelope, a strict one its schema.
#[test]
fn a_named_tool_is_held_as_its_strictness_says() {
    let spec = minimax();
    let both = tools(&[WEATHER, STRICT_TIME]);
    let policy = ConstraintPolicy::DefaultStrictFalseAndRejectUnsupported;

    let weather = plan_under(
        &spec,
        &both,
        ToolChoice::Named("get_weather".to_string()),
        None,
        policy,
    );
    assert!(only_takes_any_object(&weather), "{}", tag(&weather));
    assert!(weather.dropped.is_empty());
    assert_eq!(
        weather.offered,
        [offered("get_weather", false, ToolEnforcement::Envelope)]
    );

    let time = plan_under(
        &spec,
        &both,
        ToolChoice::Named("get_time".to_string()),
        None,
        policy,
    );
    assert!(tag(&time).contains("\"tz\""), "{}", tag(&time));
    assert_eq!(dropped_tools(&time), BTreeSet::from(["get_time"]));
    assert_eq!(
        time.offered,
        [offered("get_time", true, ToolEnforcement::Schema)]
    );
}

/// The policy decides strictness, the declaration only where it lets it.
#[test]
fn each_policy_holds_each_declaration_as_it_resolves() {
    let spec = minimax();
    let declared = [
        (r#","strict":true"#, Some(true)),
        (r#","strict":false"#, Some(false)),
        ("", None),
    ];
    for policy in ConstraintPolicy::ALL
        .into_iter()
        .filter(|policy| *policy != ConstraintPolicy::ForceUnconstrained)
    {
        for (spelling, requested) in declared {
            let tool = format!(
                r#"[{{"type":"function","function":{{"name":"f"{spelling},"parameters":{{"type":"object","properties":{{"x":{{"type":"integer"}}}}}}}}}}]"#
            );
            let planned = plan_under(&spec, &tool, ToolChoice::Auto, None, policy);
            let strict = policy.resolve_strict(requested);
            let enforcement = if strict {
                ToolEnforcement::Schema
            } else {
                ToolEnforcement::Envelope
            };
            assert_eq!(
                planned.offered,
                [offered("f", strict, enforcement)],
                "{policy} {spelling:?}"
            );
            assert_eq!(
                tag(&planned).contains("\"x\""),
                strict,
                "{policy} {spelling:?}"
            );
        }
    }
}

/// One strict declaration makes a duplicated name strict.
#[test]
fn any_strict_duplicate_keeps_the_schema() {
    let spec = minimax();
    let f = |strict: bool| {
        format!(
            r#"{{"type":"function","function":{{"name":"f","strict":{strict},"parameters":{{"type":"object","properties":{{"x":{{"type":"integer"}}}}}}}}}}"#
        )
    };
    for pair in [[f(false), f(true)], [f(true), f(false)]] {
        let planned = plan_under(
            &spec,
            &tools(&[&pair[0], &pair[1]]),
            ToolChoice::Auto,
            None,
            ConstraintPolicy::DefaultStrictFalseAndBestEffort,
        );
        assert_eq!(
            planned.offered,
            [offered("f", true, ToolEnforcement::Schema)]
        );
        assert!(tag(&planned).contains("\"x\""));
    }
}

/// The arguments and the partial flag of the one call `pieces` hold, read by
/// the parser `planned` seeds.
fn read_call(spec: &FormatSpec, planned: &Constraints, pieces: &[Piece]) -> (Value, bool) {
    let parser = crate::parser_for(spec, &planned.seed).expect("the spec has a parser");
    let events = run(parser, pieces);
    let arguments: String = events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCallArgsDelta { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    let partial = events
        .iter()
        .find_map(|event| match event {
            Event::ToolCallEnd { partial, .. } => Some(*partial),
            _ => None,
        })
        .expect("the call closes");
    (
        serde_json::from_str(&arguments).expect("the arguments are JSON"),
        partial,
    )
}

/// A call no grammar held to its schema reads back whole: a declared value by
/// its declared type where that reads it, anything else as the open plan reads
/// it, and never as a partial call for failing the schema. A grammar that held
/// the schema fails the same call.
#[test]
fn a_call_no_grammar_held_reads_back_whole() {
    let tool = |strict: &str| {
        format!(
            r#"[{{"type":"function","function":{{"name":"get_weather"{strict},"parameters":{{"type":"object","properties":{{"city":{{"type":"string"}},"days":{{"type":"integer"}}}},"required":["city"],"additionalProperties":false}}}}}}]"#
        )
    };
    let off_schema = (
        "<parameter=days>\nsoon\n</parameter>\n<parameter=note>\n[1]\n</parameter>\n",
        json!({"days": "soon", "note": [1]}),
    );
    let declared = (
        "<parameter=city>\nParis\n</parameter>\n<parameter=days>\n5\n</parameter>\n",
        json!({"city": "Paris", "days": 5}),
    );
    let call = |body: &str| {
        [Piece::Text {
            text: format!("<tool_call>\n<function=get_weather>\n{body}</function>\n</tool_call>"),
        }]
    };
    let spec = qwen();
    for (strict, policy) in [
        ("", ConstraintPolicy::DefaultStrictFalseAndBestEffort),
        (r#","strict":true"#, ConstraintPolicy::ForceUnconstrained),
    ] {
        let planned = plan_under(&spec, &tool(strict), ToolChoice::Auto, None, policy);
        for (body, expected) in [&off_schema, &declared] {
            assert_eq!(
                read_call(&spec, &planned, &call(body)),
                (expected.clone(), false),
                "{policy}: {body}"
            );
        }
    }
    let held = plan_under(
        &spec,
        &tool(""),
        ToolChoice::Auto,
        None,
        ConstraintPolicy::ForceStrictTrueAndBestEffort,
    );
    assert!(read_call(&spec, &held, &call(off_schema.0)).1);
}

/// The same on `namespace_xml`, whose reader types a value against the whole
/// schema and judges the call by it.
#[test]
fn a_namespace_xml_call_no_grammar_held_reads_back_whole() {
    let spec = minimax();
    let ns = "]<]minimax[>[";
    let element = |name: &str, body: &str| format!("{ns}<{name}>{body}{ns}</{name}>");
    // The markers arrive as their own tokens, the namespace before each tag.
    let call = |body: &str| {
        let special = |id| Piece::Special { id: TokenId(id) };
        let text = |text: String| Piece::Text { text };
        [
            special(200_058),
            special(200_052),
            text(format!(
                "\n{ns}<invoke name=\"get_weather\">{body}{ns}</invoke>\n"
            )),
            special(200_058),
            special(200_053),
        ]
    };
    let tools = tools(&[WEATHER]);
    let body = element("days", "soon") + &element("note", &element("k", "v"));
    let planned = plan_under(
        &spec,
        &tools,
        ToolChoice::Auto,
        None,
        ConstraintPolicy::DefaultStrictFalseAndBestEffort,
    );
    assert_eq!(
        read_call(&spec, &planned, &call(&body)),
        (json!({"days": "soon", "note": {"k": "v"}}), false)
    );
    let held = plan_under(
        &spec,
        &tools,
        ToolChoice::Auto,
        None,
        ConstraintPolicy::ForceStrictTrueAndBestEffort,
    );
    assert!(read_call(&spec, &held, &call(&body)).1);

    // A repeated member keeps every repeat rather than losing all but one.
    let repeated = element("city", "Paris") + &element("city", "Lyon");
    assert_eq!(
        read_call(&spec, &planned, &call(&repeated)),
        (json!({"city": ["Paris", "Lyon"]}), false)
    );
    assert!(read_call(&spec, &held, &call(&repeated)).1);
}

#[test]
fn lenient_namespace_xml_preserves_off_schema_container_structure() {
    let spec = minimax();
    let ns = "]<]minimax[>[";
    let element = |name: &str, body: &str| format!("{ns}<{name}>{body}{ns}</{name}>");
    let array = json!({"type": "array", "items": {"type": "string"}});
    let object = json!({
        "type": "object",
        "properties": {"count": {"type": "integer"}},
        "required": ["count"],
        "additionalProperties": false,
    });
    for (schema, body, expected) in [
        (
            array.clone(),
            element("actual_key", "value"),
            json!({"actual_key": "value"}),
        ),
        (object, element("item", "value"), json!(["value"])),
        (
            json!({"type": "object", "properties": {"nested": array}}),
            element("nested", &element("actual_key", "value")),
            json!({"nested": {"actual_key": "value"}}),
        ),
        (
            json!({"type": "object", "properties": {"item": {"type": "integer"}}}),
            element("item", "3"),
            json!({"item": 3}),
        ),
        (
            json!({"anyOf": [
                {"type": "object", "required": ["missing"]},
                {"type": "array", "items": {"type": "string"}},
            ]}),
            element("actual_key", "value"),
            json!({"actual_key": "value"}),
        ),
        (
            json!({"anyOf": [
                {"type": "array", "items": {"type": "boolean"}},
                {"type": "object", "properties": {"item": {"type": "integer"}},
                 "required": ["item"], "additionalProperties": false},
            ]}),
            element("item", "3"),
            json!({"item": 3}),
        ),
        (
            json!({"type": "array", "items": {"type": "integer"}}),
            element("item", "3"),
            json!([3]),
        ),
    ] {
        let tools = json!([{"type": "function", "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"value": schema}},
        }}])
        .to_string();
        let pieces = [
            Piece::Special {
                id: TokenId(200_058),
            },
            Piece::Special {
                id: TokenId(200_052),
            },
            Piece::Text {
                text: format!(
                    "\n{ns}<invoke name=\"get_weather\">{}{ns}</invoke>\n",
                    element("value", &body),
                ),
            },
            Piece::Special {
                id: TokenId(200_058),
            },
            Piece::Special {
                id: TokenId(200_053),
            },
        ];
        for policy in [
            ConstraintPolicy::ForceStrictFalse,
            ConstraintPolicy::ForceUnconstrained,
        ] {
            let planned = plan_under(&spec, &tools, ToolChoice::Auto, None, policy);
            assert_eq!(
                read_call(&spec, &planned, &pieces),
                (json!({"value": expected}), false),
                "{policy}: {body}",
            );
        }
    }
}

/// A non-strict schema too deep for the parser seed reads untyped, reported as
/// nothing: no grammar holds it. Held strict, it is refused.
#[test]
fn a_non_strict_schema_too_deep_to_seed_is_not_reported() {
    let mut deep = json!({});
    for _ in 0..MAX_ARGUMENT_SCHEMA_DEPTH {
        deep = json!({"items": deep});
    }
    let tools =
        json!([{"type": "function", "function": {"name": "f", "parameters": deep}}]).to_string();
    let spec = minimax();
    let planned = plan_under(
        &spec,
        &tools,
        ToolChoice::Auto,
        None,
        ConstraintPolicy::DefaultStrictFalseAndBestEffort,
    );
    assert!(planned.dropped.is_empty(), "{:?}", planned.dropped);
    assert!(planned.seed.argument_schema("f").is_none());
    assert!(
        plan_with(
            &spec,
            &tools,
            ToolChoice::Auto,
            None,
            &PlanOptions::relaxed()
                .with_tool_call_policy(ConstraintPolicy::ForceStrictTrueAndBestEffort)
        )
        .is_err()
    );
}

/// On a `parameter_tags` surface a non-strict tool's schema is neither opened
/// nor reported relaxed, and its calls still read with a plan.
#[test]
fn a_non_strict_tool_is_never_relaxed() {
    let spec = qwen();
    let unreadable = r#"[{"type":"function","function":{"name":"f","parameters":{
        "type":"object","propertyNames":{"pattern":"^[a-z]+$"},
        "additionalProperties":{"type":"string"}}}}]"#;
    let forced = plan_under(
        &spec,
        unreadable,
        ToolChoice::Auto,
        None,
        ConstraintPolicy::ForceStrictTrueAndBestEffort,
    );
    assert_eq!(forced.relaxed.len(), 1, "{:?}", forced.relaxed);

    let planned = plan_under(
        &spec,
        unreadable,
        ToolChoice::Auto,
        None,
        ConstraintPolicy::DefaultStrictFalseAndBestEffort,
    );
    assert!(planned.relaxed.is_empty());
    assert!(planned.dropped.is_empty());
    assert!(planned.guarded.is_empty());
    assert!(planned.seed.parameter_plan("f").is_some());
    assert!(only_takes_any_object(&planned), "{}", tag(&planned));

    // The open-tools re-plan has nothing to open either.
    let reopened = plan_with(
        &spec,
        unreadable,
        ToolChoice::Auto,
        None,
        &PlanOptions::relaxed()
            .with_open_tools()
            .with_tool_call_policy(ConstraintPolicy::DefaultStrictFalseAndBestEffort),
    )
    .expect("plans");
    assert!(reopened.relaxed.is_empty());
    assert_eq!(tag(&reopened), tag(&planned));
}

/// `force_unconstrained` folds no tool: the calls are parsed but nothing holds
/// them, so `required` cannot force one. Beside a schema under `auto`, the
/// grammar holds the schema or a call that is any text between the call
/// markers, its name included.
#[test]
fn force_unconstrained_folds_no_tool_grammar() {
    let spec = minimax();
    let both = tools(&[WEATHER, STRICT_TIME]);
    let policy = ConstraintPolicy::ForceUnconstrained;
    for choice in [
        ToolChoice::Auto,
        ToolChoice::Required,
        ToolChoice::Named("get_time".to_string()),
    ] {
        let planned = plan_under(&spec, &both, choice.clone(), None, policy);
        assert!(planned.payload.is_none(), "{choice:?}");
        assert!(planned.seed.parses_tool_calls(), "{choice:?}");
        assert!(planned.dropped.is_empty() && planned.relaxed.is_empty());
        let expected: Vec<_> = match choice {
            ToolChoice::Named(_) => vec![offered("get_time", true, ToolEnforcement::None)],
            _ => vec![
                offered("get_weather", false, ToolEnforcement::None),
                offered("get_time", true, ToolEnforcement::None),
            ],
        };
        assert_eq!(planned.offered, expected, "{choice:?}");

        let answered = plan_under(&spec, &both, choice.clone(), Some(SCHEMA), policy);
        assert!(answered.seed.parses_tool_calls(), "{choice:?}");
        assert_eq!(answered.offered, expected, "{choice:?}");
        if choice == ToolChoice::Auto {
            assert!(!tag(&answered).contains("get_"), "{}", tag(&answered));
            assert!(tag(&answered).contains("answer"), "{}", tag(&answered));
        }
    }
    assert_eq!(
        plan_with(
            &spec,
            "[]",
            ToolChoice::Required,
            None,
            &PlanOptions::relaxed().with_tool_call_policy(policy),
        )
        .unwrap_err(),
        PlanError::Reject(RejectReason::RequiredWithoutTools)
    );
}

/// A schema leaves its tool-call branch to the choice under every policy,
/// strict or not, `force_unconstrained` included.
#[test]
fn a_schema_keeps_the_tool_call_branch_under_every_policy() {
    let spec = minimax();
    let weather = tools(&[WEATHER]);
    let strict_time = tools(&[STRICT_TIME]);
    for (tools_json, choice, policy) in [
        (
            &weather,
            ToolChoice::Auto,
            ConstraintPolicy::ForceStrictTrueAndBestEffort,
        ),
        (
            &weather,
            ToolChoice::Auto,
            ConstraintPolicy::DefaultStrictFalseAndBestEffort,
        ),
        (
            &weather,
            ToolChoice::Auto,
            ConstraintPolicy::DefaultStrictFalseAndRejectUnsupported,
        ),
        (
            &strict_time,
            ToolChoice::Auto,
            ConstraintPolicy::ForceStrictFalse,
        ),
        (
            &weather,
            ToolChoice::Auto,
            ConstraintPolicy::ForceUnconstrained,
        ),
        (
            &strict_time,
            ToolChoice::Auto,
            ConstraintPolicy::DefaultStrictFalseAndBestEffort,
        ),
    ] {
        let planned = plan_under(&spec, tools_json, choice, Some(SCHEMA), policy);
        assert!(planned.seed.parses_tool_calls(), "{policy:?} {tools_json}");
        // Without its call branch the grammar is what `none` plans: the schema
        // alone.
        let schema_only = plan_under(&spec, tools_json, ToolChoice::None, Some(SCHEMA), policy);
        assert_ne!(tag(&planned), tag(&schema_only), "{policy:?} {tools_json}");
    }
}

/// Every node type the grammar folds.
fn node_types(constraints: &Constraints) -> BTreeSet<String> {
    fn walk(value: &Value, found: &mut BTreeSet<String>) {
        match value {
            Value::Object(object) => {
                if let Some(kind) = object.get("type").and_then(Value::as_str) {
                    found.insert(kind.to_string());
                }
                object.values().for_each(|value| walk(value, found));
            }
            Value::Array(values) => values.iter().for_each(|value| walk(value, found)),
            _ => {}
        }
    }
    let document: Value = serde_json::from_str(tag(constraints)).expect("the tag is JSON");
    let mut found = BTreeSet::new();
    walk(&document["format"], &mut found);
    found
}

/// Every shipped surface, and the synthetic one whose arguments are JSON.
fn surfaces() -> Vec<(&'static str, FormatSpec)> {
    crate::specs::ALL
        .iter()
        .map(|(name, document)| {
            (
                *name,
                crate::spec_from_json(document).expect("a shipped spec"),
            )
        })
        // A Harmony surface's policy plans are tested beside its grammar, in
        // tests/beam.rs.
        .filter(|(_, spec)| !matches!(spec.envelope(), Envelope::Harmony(_)))
        .chain([("synthetic", crate::testing::synthetic_spec())])
        .collect()
}

/// Under a policy `auto` beside a schema keeps a non-strict tool, as MAX
/// does: the grammar is a call to it, held to its envelope, or the JSON,
/// opened at once with no trigger, so free text is not a third answer.
#[test]
fn auto_beside_a_schema_offers_a_non_strict_tools_envelope_or_the_json() {
    let weather = tools(&[WEATHER]);
    for (name, spec) in surfaces() {
        let policy = ConstraintPolicy::DefaultStrictFalseAndBestEffort;
        let planned = plan_under(&spec, &weather, ToolChoice::Auto, Some(SCHEMA), policy);
        let grammar = tag(&planned);
        let nodes = node_types(&planned);
        assert!(nodes.contains("or"), "{name}: {grammar}");
        assert!(
            grammar.contains("get_weather") && grammar.contains("answer"),
            "{name}: {grammar}"
        );
        // A channelled surface (Muse Glimmer) holds every parameter value as
        // raw text and compiles no value schema, and a `hy_v4` envelope is MAX
        // Serve's free pairs, so the two JSON-surface shape checks below cannot
        // hold for them: their `any_text` nodes live inside argument tags, not
        // as a free-text third answer, and their envelope carries no
        // `json_schema` node. Every other check does.
        let raw_values = matches!(spec.envelope(), Envelope::Channel(_))
            || spec.glm_xml_dialect() == GlmXmlDialect::HyV4;
        if !raw_values {
            for free in ["token_triggered_tags", "triggered_tags", "any_text"] {
                assert!(!nodes.contains(free), "{name} admits free text: {grammar}");
            }
        }
        assert!(!grammar.contains("city"), "{name}: {grammar}");
        let (answers, calls): (Vec<Value>, Vec<Value>) = schema_nodes(&planned)
            .into_iter()
            .partition(|node| node["json_schema"]["properties"]["answer"].is_object());
        assert_eq!(answers.len(), 1, "{name}: {grammar}");
        if !raw_values {
            assert!(
                !calls.is_empty() && calls.iter().all(takes_any_object),
                "{name}: the envelope beside the answer: {grammar}"
            );
        }
        assert!(planned.seed.parses_tool_calls(), "{name}");
        assert!(planned.seed.schema_alternative(), "{name}");
        assert!(planned.dropped.is_empty(), "{name}: {:?}", planned.dropped);
        assert!(!planned.response_schema_ignored, "{name}");
        assert_eq!(
            planned.offered,
            [offered("get_weather", false, ToolEnforcement::Envelope)],
            "{name}"
        );
    }
}

/// A forced choice beside a schema under a policy plans exactly what it plans
/// without the schema: the call alone, from the first token, a named choice to
/// that tool alone. The schema is reported set aside.
#[test]
fn a_forced_choice_beside_a_schema_sets_the_schema_aside_under_a_policy() {
    let both = tools(&[WEATHER, STRICT_TIME]);
    let policies = ConstraintPolicy::ALL
        .into_iter()
        .filter(|policy| *policy != ConstraintPolicy::ForceUnconstrained);
    for policy in policies {
        for (name, spec) in surfaces() {
            for choice in [
                ToolChoice::Required,
                ToolChoice::Named("get_weather".to_string()),
                ToolChoice::Named("get_time".to_string()),
            ] {
                let context = format!("{policy} {name} {choice:?}");
                let with = plan_under(&spec, &both, choice.clone(), Some(SCHEMA), policy);
                let without = plan_under(&spec, &both, choice.clone(), None, policy);
                assert!(with.response_schema_ignored, "{context}");
                assert!(!without.response_schema_ignored, "{context}");
                assert_eq!(with.payload, without.payload, "{context}");
                assert_eq!(with.seed, without.seed, "{context}");
                assert_eq!(with.dropped, without.dropped, "{context}");
                assert_eq!(with.relaxed, without.relaxed, "{context}");
                assert_eq!(with.offered, without.offered, "{context}");
                assert!(!with.seed.schema_alternative(), "{context}");
                assert!(!tag(&with).contains("answer"), "{context}: {}", tag(&with));
                if let ToolChoice::Named(chosen) = &choice {
                    let other = if chosen == "get_time" {
                        "get_weather"
                    } else {
                        "get_time"
                    };
                    assert!(!tag(&with).contains(other), "{context}: {}", tag(&with));
                }
            }
        }
    }
}

/// A forced choice sets a schema aside under `force_unconstrained` too, and
/// with no tool held either, the turn has no grammar.
#[test]
fn force_unconstrained_sets_a_schema_aside_for_a_forced_choice() {
    let spec = minimax();
    for choice in [
        ToolChoice::Required,
        ToolChoice::Named("get_weather".to_string()),
    ] {
        let planned = plan_under(
            &spec,
            &tools(&[WEATHER]),
            choice.clone(),
            Some(SCHEMA),
            ConstraintPolicy::ForceUnconstrained,
        );
        assert!(planned.response_schema_ignored, "{choice:?}");
        assert!(planned.payload.is_none(), "{choice:?}");
        assert!(planned.seed.parses_tool_calls(), "{choice:?}");
    }
}

/// What a client gets back from `events`: the content, and each call's name,
/// arguments and whether it is partial.
fn read_back(events: &[Event]) -> (String, Vec<(String, Value, bool)>) {
    let mut content = String::new();
    let mut calls: Vec<(String, String, bool)> = Vec::new();
    for event in events {
        match event {
            Event::ContentDelta { text } => content.push_str(text),
            Event::ToolCallName { name, .. } => calls.push((name.clone(), String::new(), true)),
            Event::ToolCallArgsDelta { text, .. } => {
                calls.last_mut().expect("a named call").1.push_str(text);
            }
            Event::ToolCallEnd { partial, .. } => {
                calls.last_mut().expect("a named call").2 = *partial;
            }
            _ => {}
        }
    }
    let calls = calls
        .into_iter()
        .map(|(name, arguments, partial)| {
            let arguments = serde_json::from_str(&arguments).expect("the arguments are JSON");
            (name, arguments, partial)
        })
        .collect();
    (content, calls)
}

/// Both answers the alternation admits read back: the JSON as content, a call
/// to the non-strict tool as a whole call, on MiniMax-M3's `namespace_xml` and
/// on a JSON-arguments surface.
#[test]
fn beside_a_schema_the_json_reads_as_content_and_a_call_as_a_call() {
    let special = |id| Piece::Special { id: TokenId(id) };
    let text = |text: &str| Piece::Text {
        text: text.to_string(),
    };
    let ns = "]<]minimax[>[";
    let minimax_call = vec![
        special(200_058),
        special(200_052),
        text(&format!(
            "\n{ns}<invoke name=\"get_weather\">{ns}<city>Paris{ns}</city>{ns}</invoke>\n"
        )),
        special(200_058),
        special(200_053),
    ];
    let synthetic_call = vec![
        special(102),
        special(100),
        text("functions.get_weather:0"),
        special(104),
        text(r#"{"city":"Paris"}"#),
        special(101),
        special(103),
    ];
    let answer = r#"{"answer":"sunny"}"#;
    for (spec, call) in [
        (minimax(), minimax_call),
        (crate::testing::synthetic_spec(), synthetic_call),
    ] {
        let planned = plan_under(
            &spec,
            &tools(&[WEATHER]),
            ToolChoice::Auto,
            Some(SCHEMA),
            ConstraintPolicy::DefaultStrictFalseAndBestEffort,
        );
        let parse = |pieces: &[Piece]| {
            read_back(&run(
                crate::parser_for(&spec, &planned.seed).expect("the spec has a parser"),
                pieces,
            ))
        };
        assert_eq!(parse(&[text(answer)]), (answer.to_string(), Vec::new()));
        assert_eq!(
            parse(&call),
            (
                String::new(),
                vec![("get_weather".to_string(), json!({"city": "Paris"}), false)]
            )
        );
    }
}

#[test]
fn a_recursive_non_strict_namespace_xml_call_reads_back_whole() {
    let spec = minimax();
    let parameters = json!({
        "type": "object",
        "properties": {"value": {"$ref": "#/$defs/node"}},
        "$defs": {"node": {
            "type": ["object", "array"],
            "items": {"$ref": "#/$defs/node"},
            "additionalProperties": {"$ref": "#/$defs/node"},
        }},
    });
    let tools = json!([{"type": "function", "function": {
        "name": "get_weather", "parameters": parameters,
    }}])
    .to_string();
    let ns = "]<]minimax[>[";
    let element = |name: &str, body: &str| format!("{ns}<{name}>{body}{ns}</{name}>");
    let mut body = "nonempty".to_string();
    let mut expected = json!("nonempty");
    for _ in 0..40 {
        body = element("item", &body);
        expected = json!([expected]);
    }
    let pieces = [
        Piece::Special {
            id: TokenId(200_058),
        },
        Piece::Special {
            id: TokenId(200_052),
        },
        Piece::Text {
            text: format!(
                "\n{ns}<invoke name=\"get_weather\">{}{ns}</invoke>\n",
                element("value", &body)
            ),
        },
        Piece::Special {
            id: TokenId(200_058),
        },
        Piece::Special {
            id: TokenId(200_053),
        },
    ];
    for policy in [
        ConstraintPolicy::DefaultStrictFalseAndBestEffort,
        ConstraintPolicy::ForceStrictFalse,
        ConstraintPolicy::ForceUnconstrained,
    ] {
        let planned = plan_under(&spec, &tools, ToolChoice::Auto, None, policy);
        assert!(planned.seed.is_lenient("get_weather"));
        assert_eq!(
            planned.seed.argument_schema("get_weather"),
            Some(&parameters)
        );
        assert_eq!(
            read_call(&spec, &planned, &pieces),
            (json!({"value": expected}), false)
        );
    }
}
