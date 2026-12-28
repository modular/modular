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

//! DISTINF-657: what a tool whose parameter schema the strict
//! plan refuses must come back as under [`PlanOptions::relaxed`], on the
//! `parameter_tags` surfaces the ticket observed (Qwen 3.5, MiMo V2).
//!
//! Every case is written once and run for both shipped specs, with each spec's
//! own frame separators. The asserts read the VALUES the parser returns, not
//! only `partial`, so a grammar that admits a frame the seed cannot decode
//! cannot pass by accident.

use formatspec::{
    ArgumentSyntax, ConstraintPolicy, ConstraintRequest, Constraints, DroppedConstraintSource,
    FormatSpec, OpenCause, PlanError, PlanOptions, ReasoningIntent, RejectReason, Relaxation,
    SchemaPlanCause, SchemaPlanError, ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, plan_constraints_with, spec_from_json,
    specs::{GLM5_3, MIMO_V2, QWEN3_5},
    testing::{certified_prompt, holding_schemas, plan_holding_schemas},
};
use serde_json::{Value, json};

fn wire_value(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// One Qwen call frame per the template's own two rules: a `REQUEST\n
/// <function=NAME>\n` header, then `<parameter=KEY>\n` VALUE `\n</parameter>\n`
/// per argument, closed with `</function>\n` and the turn end.
fn qwen_call_frame(name: &str, arguments: &Value) -> String {
    let mut frame = format!("<tool_call>\n<function={name}>\n");
    for (key, value) in arguments.as_object().expect("arguments are an object") {
        frame.push_str(&format!(
            "<parameter={key}>\n{}\n</parameter>\n",
            wire_value(value)
        ));
    }
    frame.push_str("</function>\n</tool_call>");
    frame
}

/// One MiMo call frame: the same tags with no seam around any value.
fn mimo_call_frame(name: &str, arguments: &Value) -> String {
    let mut frame = format!("<tool_call><function={name}>");
    for (key, value) in arguments.as_object().expect("arguments are an object") {
        frame.push_str(&format!(
            "<parameter={key}>{}</parameter>",
            wire_value(value)
        ));
    }
    frame.push_str("</function></tool_call>");
    frame
}

/// The frame the spec's own template writes for one call to `name`.
fn call_frame(spec: &FormatSpec, name: &str, arguments: &Value) -> String {
    if spec.json_whitespace() == formatspec::JsonWhitespace::Spaced {
        qwen_call_frame(name, arguments)
    } else {
        mimo_call_frame(name, arguments)
    }
}

fn qwen() -> FormatSpec {
    spec_from_json(QWEN3_5).expect("the shipped Qwen 3.5 spec loads")
}

fn mimo() -> FormatSpec {
    spec_from_json(MIMO_V2).expect("the shipped MiMo-V2 spec loads")
}

/// The table-driven rows run once per shipped spec, with each spec's own name.
fn specs() -> Vec<(&'static str, FormatSpec)> {
    vec![("qwen", qwen()), ("mimo", mimo())]
}

fn request<'a>(tools_json: &'a str, tool_choice: ToolChoice) -> ConstraintRequest<'a> {
    ConstraintRequest {
        tools_json,
        tool_choice,
        response_schema: None,
        parallel_tool_calls: true,
        reasoning_intent: ReasoningIntent::Off,
    }
}

fn plan_with(
    spec: &FormatSpec,
    tools_json: &str,
    tool_choice: ToolChoice,
    options: &PlanOptions,
) -> Result<Constraints, String> {
    plan_constraints_with(
        spec,
        &request(tools_json, tool_choice),
        &certified_prompt(),
        options,
    )
    .map_err(|error| error.to_string())
}

/// The row planner: relaxed options holding every schema, unless a row says
/// otherwise.
fn relaxed_plan(
    spec: &FormatSpec,
    tools_json: &str,
    tool_choice: ToolChoice,
) -> Result<Constraints, String> {
    plan_with(
        spec,
        tools_json,
        tool_choice,
        &holding_schemas(PlanOptions::relaxed()),
    )
}

fn strict_plan(
    spec: &FormatSpec,
    tools_json: &str,
    tool_choice: ToolChoice,
) -> Result<Constraints, String> {
    plan_with(
        spec,
        tools_json,
        tool_choice,
        &holding_schemas(PlanOptions::strict()),
    )
}

fn tools_declaring(name: &str, parameters: &Value) -> String {
    json!([{"type": "function", "function": {"name": name, "parameters": parameters}}]).to_string()
}

/// [`tools_declaring`] with the tool strict, which `hy_v4` needs to hold a
/// tool to its schema at all.
fn strict_tools_declaring(name: &str, parameters: &Value) -> String {
    json!([{"type": "function", "function": {"name": name, "strict": true, "parameters": parameters}}])
        .to_string()
}

fn calls_from_pieces(
    spec: &FormatSpec,
    constraints: &Constraints,
    pieces: &[Piece],
) -> Vec<(String, Value, bool)> {
    let parser = parser_for(spec, &constraints.seed).expect("the spec has a parser");
    let events = run(parser, pieces);
    let mut out = Vec::new();
    for event in &events {
        match event {
            Event::ToolCallStart { .. } => out.push((String::new(), json!({}), false)),
            Event::ToolCallName { name, .. } => {
                out.last_mut().expect("a name follows a start").0 = name.clone();
            }
            Event::ToolCallArgsDelta { text, .. } => {
                out.last_mut().expect("args follow a start").1 = serde_json::from_str(text)
                    .unwrap_or_else(|error| {
                        panic!("arguments {text:?} are not JSON: {error}");
                    });
            }
            Event::ToolCallEnd { partial, .. } => {
                out.last_mut().expect("an end follows a start").2 = *partial;
            }
            _ => {}
        }
    }
    out
}

fn calls(spec: &FormatSpec, constraints: &Constraints, text: &str) -> Vec<(String, Value, bool)> {
    calls_from_pieces(
        spec,
        constraints,
        &[Piece::Text {
            text: text.to_string(),
        }],
    )
}

/// The one call in `text`, asserting it closed cleanly.
fn one_call(spec: &FormatSpec, constraints: &Constraints, text: &str) -> (String, Value) {
    let mut calls = calls(spec, constraints, text);
    assert_eq!(calls.len(), 1, "expected exactly one call: {calls:?}");
    let (name, arguments, partial) = calls.remove(0);
    assert!(!partial, "the call must close cleanly: {arguments}");
    (name, arguments)
}

/// The one call in `text` read one character per piece, asserting the streamed
/// read agrees with the whole read.
fn one_call_streamed(spec: &FormatSpec, constraints: &Constraints, text: &str) -> (String, Value) {
    let pieces: Vec<Piece> = text
        .chars()
        .map(|character| Piece::Text {
            text: character.to_string(),
        })
        .collect();
    let streamed = calls_from_pieces(spec, constraints, &pieces);
    let (name, arguments) = one_call(spec, constraints, text);
    assert_eq!(
        streamed,
        vec![(name.clone(), arguments.clone(), false)],
        "streamed and whole reads differ for {text:?}"
    );
    (name, arguments)
}

/// The `json_schema` node values the fold wrote, one per tool, in the order the
/// fold lays the tools out. The wire form sorts an object's keys (except the
/// spliced schema), so a depth-first walk of the parsed document in map order
/// revisits the nodes in document order.
fn fold_schema_nodes(constraints: &Constraints) -> Vec<Value> {
    let payload = constraints
        .payload
        .as_ref()
        .expect("a tools request carries a grammar");
    let wire: Value = serde_json::from_str(&payload.to_wire().expect("the payload serializes"))
        .expect("the payload is JSON");
    let mut nodes = Vec::new();
    collect_schema_nodes(&wire["xgrammar"]["tag"], &mut nodes);
    nodes
}

fn collect_schema_nodes(node: &Value, out: &mut Vec<Value>) {
    match node {
        Value::Object(map) => {
            if map.get("type").and_then(Value::as_str) == Some("json_schema") {
                out.push(node.clone());
            }
            for value in map.values() {
                collect_schema_nodes(value, out);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_schema_nodes(item, out);
            }
        }
        _ => {}
    }
}

/// The schema the fold spliced for the single offered tool.
fn fold_schema(constraints: &Constraints) -> Value {
    let mut nodes = fold_schema_nodes(constraints);
    assert_eq!(nodes.len(), 1, "expected one tool's json_schema node");
    nodes.remove(0)["json_schema"].clone()
}

/// The single relaxed report a row expects, with its fields rather than a
/// struct literal: the report types are `#[non_exhaustive]`.
fn opened_report<'c>(constraints: &'c Constraints, tool: &str) -> &'c formatspec::RelaxedSchema {
    let reports: Vec<_> = constraints
        .relaxed
        .iter()
        .filter(|report| report.tool == tool)
        .collect();
    assert_eq!(
        reports.len(),
        1,
        "expected exactly one relaxed report for {tool:?}: {:?}",
        constraints.relaxed
    );
    reports[0]
}

fn is_opened_by(relaxation: &Relaxation, is_cause: impl Fn(&OpenCause) -> bool) -> bool {
    matches!(relaxation, Relaxation::ArgumentsOpened(open_cause) if is_cause(open_cause))
}

/// The cause one row expects its opened report to carry.
type CauseCheck = Box<dyn Fn(&OpenCause) -> bool>;

/// The ticket's mode 1 shape: a root union with exactly one object branch.
fn mode1_union(keyword: &str) -> Value {
    json!({keyword: [{"type": "object", "properties": {"count": {"type": "integer"}}}]})
}

fn mode_1_all_of() -> Value {
    json!({"allOf": [
        {"type": "object", "properties": {"count": {"type": "integer"}}}
    ]})
}

/// The ticket's mode 2 shape: a value a string arm and a narrowed arm could
/// both claim, beside a plainly plannable one.
fn mode_2_parameters() -> Value {
    json!({
        "type": "object",
        "properties": {
            "v": {"anyOf": [
                {"type": "string", "pattern": "^[a-z]+$"},
                {"type": "array", "maxItems": 2}
            ]},
            "n": {"type": "integer"}
        },
        "required": ["v", "n"]
    })
}

/// A two-branch root union: the shape an opened tool serves, its declared
/// names each typed by the union of its declared kinds.
fn two_branch_union() -> Value {
    json!({"anyOf": [
        {"type": "object", "properties": {
            "count": {"type": "integer"},
            "body": {"type": "string"}
        }},
        {"type": "object", "properties": {
            "count": {"type": "integer"},
            "ok": {"type": "boolean"}
        }}
    ]})
}

fn two_branch_opened() -> Value {
    json!({"type": "object", "properties": {
        "count": {"type": ["integer"]},
        "body": {"type": ["string"]},
        "ok": {"type": ["boolean"]}
    }})
}

/// A two-branch root union declaring a name no occurrence types — `true`
/// admits every value — so the opened schema carries it unconstrained.
fn untyped_union() -> Value {
    json!({"anyOf": [
        {"type": "object", "properties": {"count": {"type": "integer"}}},
        {"type": "object", "properties": {
            "raw": true, "ok": {"type": "boolean"}}}
    ]})
}

fn untyped_opened() -> Value {
    json!({"type": "object", "properties": {
        "count": {"type": ["integer"]},
        "raw": {},
        "ok": {"type": ["boolean"]}
    }})
}

/// A two-branch union whose first branch forbids `$secret` outright with a
/// `false` occurrence: the name declares nothing, so the synthesized schema
/// must not declare it either.
fn forbidden_name_union() -> Value {
    json!({"anyOf": [
        {"type": "object", "properties": {
            "a": {"type": "string"},
            "$secret": false
        }, "additionalProperties": false},
        {"type": "object", "properties": {"b": {"type": "integer"}},
         "additionalProperties": false}
    ]})
}

fn forbidden_name_opened() -> Value {
    json!({"type": "object", "properties": {
        "a": {"type": ["string"]},
        "b": {"type": ["integer"]}
    }})
}

/// A tool property whose `oneOf` the converter cannot prove disjoint: the
/// `const` branch and the two open objects overlap, since an object schema
/// without `additionalProperties: false` admits the other's key.
fn place_item() -> Value {
    json!({"type": "object", "properties": {
        "position": {"oneOf": [
            {"const": "end"},
            {"type": "object", "properties": {"after": {"type": "string"}},
             "required": ["after"]},
            {"type": "object", "properties": {"index": {"type": "integer", "minimum": 0}},
             "required": ["index"]}
        ]}
    }, "required": ["position"]})
}

/// The `json_schema` node values a payload carries, wherever its wire form
/// nests them.
fn payload_schemas(constraints: &Constraints) -> Vec<Value> {
    let payload = constraints
        .payload
        .as_ref()
        .expect("a tools request carries a grammar");
    let wire: Value = serde_json::from_str(&payload.to_wire().expect("the payload serializes"))
        .expect("the payload is JSON");
    let mut nodes = Vec::new();
    collect_schema_nodes(&wire, &mut nodes);
    nodes
        .into_iter()
        .map(|node| node["json_schema"].clone())
        .collect()
}

/// Whether the spec is a channelled or Harmony layout, whose grammar folds
/// each top-level value into a node of its own rather than the whole schema.
fn is_channelled(syntax: formatspec::ArgumentSyntax, spec: &formatspec::FormatSpec) -> bool {
    let _ = syntax;
    matches!(
        spec.envelope(),
        formatspec::Envelope::Channel(_) | formatspec::Envelope::Harmony(_)
    )
}

/// How many `json_schema` nodes a forced grammar that allows parallel calls
/// folds per tool. A `json_frame` layout that writes a lead before `begin`
/// folds the first call apart from the later ones, which each follow a
/// message opener; a run whose end marker is also the turn terminator folds
/// the call bodies once and then once more inside the repeat, because no
/// marker closes a call mid-turn. Every other unchannelled layout repeats a
/// single call node.
fn parallel_forced_copies(spec: &formatspec::FormatSpec) -> usize {
    if !per_call_close(spec) {
        return 2;
    }
    // A sectioned call also folds without its section, as the parser reads it:
    // once in the section and twice in the run outside it, as its first call
    // and as a later one.
    if matches!(spec.envelope(), formatspec::Envelope::IdSpan(envelope) if envelope.section.is_some())
    {
        return 3;
    }
    match spec.name_layout() {
        formatspec::NameLayout::JsonFrame {
            echoes_name,
            message_start,
            ..
        } if *echoes_name || message_start.is_some() => 2,
        _ => 1,
    }
}

/// Whether the spec's call end marker closes each call, rather than being the
/// turn terminator the model stops at and the run's single shared end. Only an
/// id-span frame can be the second: a text frame's end marker is never a
/// terminator.
fn per_call_close(spec: &formatspec::FormatSpec) -> bool {
    match spec.envelope() {
        formatspec::Envelope::IdSpan(envelope) => envelope.per_call_close,
        _ => true,
    }
}

/// The compiler refuses the keywords the converter-level pass rewrites
/// whatever the argument syntax, because every syntax folds the tool's schema
/// into a `json_schema` node it parses. So the relaxation that renames the
/// unprovable `oneOf` runs for all of them, and the strict plan still carries
/// the schema as declared.
#[test]
fn an_unprovable_one_of_is_renamed_on_every_argument_syntax() {
    for (name, document) in formatspec::specs::ALL {
        let spec = spec_from_json(document).expect("the shipped spec loads");
        let tools = strict_tools_declaring("place_item", &place_item());

        let strict = strict_plan(&spec, &tools, ToolChoice::Required)
            .unwrap_or_else(|error| panic!("{name}: strict must plan: {error}"));
        assert!(strict.dropped.is_empty(), "{name}: {:?}", strict.dropped);
        let declared = payload_schemas(&strict);
        if is_channelled(spec.argument_syntax(), &spec) {
            // Muse folds each value on its own: the string branch is spelled
            // bare and the object branches are the value's one node, which
            // the message and section forms both carry.
            let mut declared = declared;
            declared.dedup();
            let [position] = declared.as_slice() else {
                panic!("{name}: {declared:?}");
            };
            assert_eq!(position["oneOf"].as_array().map(Vec::len), Some(2));
            let relaxed = relaxed_plan(&spec, &tools, ToolChoice::Required)
                .unwrap_or_else(|error| panic!("{name}: relaxed must plan: {error}"));
            let [rename] = relaxed.dropped.as_slice() else {
                panic!("{name}: expected the one rename: {:?}", relaxed.dropped);
            };
            assert_eq!(
                (rename.keyword, rename.parameter.as_str()),
                ("oneOf", "position")
            );
            let mut renamed = payload_schemas(&relaxed);
            renamed.dedup();
            let [renamed] = renamed.as_slice() else {
                panic!("{name}: {renamed:?}");
            };
            assert!(renamed.get("oneOf").is_none(), "{name}: {renamed}");
            assert_eq!(renamed["anyOf"], position["oneOf"], "{name}");
            continue;
        }
        let copies = parallel_forced_copies(&spec);
        assert_eq!(declared.len(), copies, "{name}");
        assert!(
            declared.iter().all(|schema| *schema == declared[0]),
            "{name}"
        );
        assert!(declared[0]["properties"]["position"]["oneOf"].is_array());

        let relaxed = relaxed_plan(&spec, &tools, ToolChoice::Required)
            .unwrap_or_else(|error| panic!("{name}: relaxed must plan: {error}"));
        let [rename] = relaxed.dropped.as_slice() else {
            panic!("{name}: expected the one rename: {:?}", relaxed.dropped);
        };
        assert_eq!(rename.keyword, "oneOf", "{name}");
        assert_eq!(rename.tool, "place_item", "{name}");
        assert_eq!(rename.source, DroppedConstraintSource::ToolParameters);
        assert_eq!(rename.parameter, "position", "{name}");
        let renamed = payload_schemas(&relaxed);
        assert_eq!(renamed.len(), copies, "{name}");
        assert!(renamed.iter().all(|schema| *schema == renamed[0]), "{name}");
        let position = &renamed[0]["properties"]["position"];
        assert!(position.get("oneOf").is_none(), "{name}: {position}");
        assert_eq!(
            position["anyOf"], declared[0]["properties"]["position"]["oneOf"],
            "{name}: the branches are unchanged"
        );
    }
}

/// A root `oneOf` is the converter's to compile on every argument syntax but
/// `parameter_tags`, whose root unions the relaxed planner opens instead, so
/// the rename reaches the root everywhere else and leaves it to the planner
/// there.
#[test]
fn an_unprovable_root_one_of_is_renamed_where_the_converter_builds_the_root() {
    let parameters = json!({"type": "object",
        "properties": {"id": {"type": "string"}, "email": {"type": "string"}},
        "oneOf": [{"required": ["id"]}, {"required": ["email"]}]});
    for (name, document) in formatspec::specs::ALL {
        let spec = spec_from_json(document).expect("the shipped spec loads");
        let tools = strict_tools_declaring("lookup", &parameters);
        let relaxed = relaxed_plan(&spec, &tools, ToolChoice::Required)
            .unwrap_or_else(|error| panic!("{name}: relaxed must plan: {error}"));
        if is_channelled(spec.argument_syntax(), &spec) {
            // The fold writes one tag per property and spells no root union,
            // so the `oneOf` is dropped rather than renamed.
            let root: Vec<_> = relaxed
                .dropped
                .iter()
                .map(|dropped| (dropped.keyword, dropped.parameter.as_str()))
                .collect();
            assert_eq!(root, [("oneOf", "")], "{name}");
            continue;
        }
        let renamed = relaxed
            .dropped
            .iter()
            .any(|dropped| dropped.keyword == "oneOf" && dropped.parameter.is_empty());
        if spec.argument_syntax() == formatspec::ArgumentSyntax::ParameterTags {
            // The planner opens the tool over the `oneOf` as declared.
            assert!(!renamed, "{name}: {:?}", relaxed.dropped);
            let report = opened_report(&relaxed, "lookup");
            assert!(
                is_opened_by(&report.relaxation, |cause| matches!(
                    cause,
                    OpenCause::Planner(SchemaPlanCause::UnsupportedKeyword("oneOf"))
                )),
                "{name}: {report:?}"
            );
            continue;
        }
        assert!(renamed, "{name}: {:?}", relaxed.dropped);
        let root = &payload_schemas(&relaxed)[0];
        assert!(root.get("oneOf").is_none(), "{name}: {root}");
        assert_eq!(root["anyOf"], parameters["oneOf"], "{name}");
    }
}

/// Surfaces without argument opening must retain the converter rewrites;
/// otherwise the retry would resend the schema the compiler refused.
#[test]
fn the_open_tools_replan_keeps_the_rename_where_it_opens_nothing() {
    for (name, document) in formatspec::specs::ALL {
        let spec = spec_from_json(document).expect("the shipped spec loads");
        if spec.argument_syntax() == formatspec::ArgumentSyntax::ParameterTags {
            continue;
        }
        let tools = tools_declaring("place_item", &place_item());
        let relaxed = relaxed_plan(&spec, &tools, ToolChoice::Required).expect("relaxed plans");
        let reopened = plan_with(
            &spec,
            &tools,
            ToolChoice::Required,
            &holding_schemas(PlanOptions::relaxed().with_open_tools()),
        )
        .expect("the re-plan plans");
        if matches!(spec.envelope(), formatspec::Envelope::Harmony(_))
            || (spec.argument_syntax() == formatspec::ArgumentSyntax::NamespaceXml
                && !matches!(spec.envelope(), formatspec::Envelope::Channel(_)))
        {
            assert!(reopened.dropped.is_empty(), "{name}");
            assert_eq!(reopened.relaxed.len(), 1, "{name}");
            assert!(
                is_opened_by(&reopened.relaxed[0].relaxation, |cause| matches!(
                    cause,
                    OpenCause::EngineRetry
                )),
                "{name}"
            );
            assert_ne!(
                payload_schemas(&reopened),
                payload_schemas(&relaxed),
                "{name}"
            );
            continue;
        }
        assert_eq!(reopened.dropped, relaxed.dropped, "{name}");
        assert!(
            reopened.relaxed.is_empty(),
            "{name}: {:?}",
            reopened.relaxed
        );
        assert_eq!(
            payload_schemas(&reopened),
            payload_schemas(&relaxed),
            "{name}"
        );
    }
}

/// The closed, required variant of the mode 1 tool, whose kept grammar must
/// still refuse a wrong kind, an undeclared name and an empty body. Only the
/// converter-backed rows use it.
#[cfg(feature = "xgrammar-e2e")]
fn mode_1_closed() -> Value {
    json!({"anyOf": [
        {"type": "object", "properties": {"count": {"type": "integer"}},
         "required": ["count"], "additionalProperties": false}
    ]})
}

#[cfg(feature = "xgrammar-e2e")]
fn mode_1_closed_all_of() -> Value {
    json!({"allOf": [
        {"type": "object", "properties": {"count": {"type": "integer"}},
         "required": ["count"], "additionalProperties": false}
    ]})
}

/// Names an identifier key terminal such as `[a-zA-Z_][-a-zA-Z0-9_.]*` could
/// not spell. Every shipped style's key alphabet now spells both, so what this
/// pins is the fold: an opened tool's grammar still declares them, with their
/// schemas, because the fold spelled them literally.
fn odata_union() -> Value {
    json!({"anyOf": [
        {"type": "object", "properties": {
            "$filter": {"type": "string"},
            "count": {"type": "integer"}
        }},
        {"type": "object", "properties": {
            "@type": {"type": "string"}
        }}
    ]})
}

fn odata_opened() -> Value {
    json!({"type": "object", "properties": {
        "$filter": {"type": ["string"]},
        "count": {"type": ["integer"]},
        "@type": {"type": ["string"]}
    }})
}

/// Mode 1, the ticket's repro: a single-branch root union is served exactly,
/// by an exact rewrite to the `allOf` the strict planner already reads. The
/// rewrite changes no language, so nothing is reported.
#[test]
fn a_single_branch_root_union_plans_exactly() {
    for (spec_name, spec) in specs() {
        for keyword in ["anyOf", "oneOf"] {
            let label = format!("{spec_name} {keyword}");
            let constraints = relaxed_plan(
                &spec,
                &tools_declaring("f", &mode1_union(keyword)),
                ToolChoice::Required,
            )
            .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
            assert!(
                constraints.relaxed.is_empty(),
                "{label}: an exact rewrite is not a relaxation: {:?}",
                constraints.relaxed
            );
            assert_eq!(
                fold_schema(&constraints),
                mode_1_all_of(),
                "{label}: the fold must carry the allOf form"
            );
            let frame = call_frame(&spec, "f", &json!({"count": 7}));
            let expected = ("f".to_string(), json!({"count": 7}));
            assert_eq!(one_call(&spec, &constraints, &frame), expected, "{label}");
            assert_eq!(
                one_call_streamed(&spec, &constraints, &frame),
                expected,
                "{label} streamed"
            );
        }
    }
}

/// The single-branch rewrite is skipped when the merged root would hit the
/// converter's closure conflict (finding 7): the root closing its object
/// beside `properties` the branch does not declare refuses at the engine,
/// so the exact-rewrite path would plan unreported and serve only on the
/// retry rung. Keeping the union makes the planner refuse it instead, and
/// the tool opens on the first attempt — one report, the synthesized fold,
/// a call that serves.
#[test]
fn a_single_branch_union_that_would_conflict_opens_on_the_first_attempt() {
    let conflicting = json!({"anyOf": [
        {"type": "object", "properties": {"count": {"type": "integer"}}}
    ], "properties": {"label": {"type": "string"}}, "additionalProperties": false});
    for (spec_name, spec) in specs() {
        let label = spec_name.to_string();
        let constraints = relaxed_plan(
            &spec,
            &tools_declaring("f", &conflicting),
            ToolChoice::Required,
        )
        .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
        assert_eq!(
            constraints.relaxed.len(),
            1,
            "{label}: {:?}",
            constraints.relaxed
        );
        let report = opened_report(&constraints, "f");
        assert_eq!(report.parameter, None, "{label}: {report:?}");
        assert!(
            is_opened_by(&report.relaxation, |cause| matches!(
                cause,
                OpenCause::Planner(SchemaPlanCause::UnsupportedKeyword("anyOf"))
            )),
            "{label}: the un-rewritten union must refuse the planner: {report:?}"
        );
        assert_eq!(
            fold_schema(&constraints),
            json!({"type": "object", "properties": {
                "label": {"type": ["string"]},
                "count": {"type": ["integer"]}
            }}),
            "{label}: the fold must carry the synthesized schema, not the merged root"
        );
        for arguments in [json!({"label": "hi"}), json!({"count": 3})] {
            let frame = call_frame(&spec, "f", &arguments);
            assert_eq!(
                one_call(&spec, &constraints, &frame),
                ("f".to_string(), arguments.clone()),
                "{label}"
            );
        }
    }
}

/// A root union with two branches names no single reading, so the tool opens:
/// the grammar declares the collected names typed by their declared
/// kinds, with no `required`, and the plan reports the refusal it absorbed.
#[test]
fn a_two_branch_root_union_is_opened_by_declared_kind() {
    for (spec_name, spec) in specs() {
        let label = spec_name.to_string();
        let constraints = relaxed_plan(
            &spec,
            &tools_declaring("f", &two_branch_union()),
            ToolChoice::Required,
        )
        .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
        assert_eq!(
            fold_schema(&constraints),
            two_branch_opened(),
            "{label}: the fold must carry the synthesized open schema"
        );
        assert!(
            fold_schema(&constraints).get("required").is_none(),
            "{label}: an opened tool forces no name"
        );
        assert_eq!(constraints.relaxed.len(), 1, "{label}");
        let report = opened_report(&constraints, "f");
        assert_eq!(report.parameter, None, "{label}");
        assert!(
            is_opened_by(&report.relaxation, |cause| matches!(
                cause,
                OpenCause::Planner(SchemaPlanCause::UnsupportedKeyword("anyOf"))
            )),
            "{label}: {report:?}"
        );

        let reads: Vec<(&str, Value)> = vec![
            ("a declared integer", json!({"count": 7})),
            ("a declared boolean", json!({"ok": true})),
            (
                "a declared string holding JSON text",
                json!({"body": "{\"a\": 1}"}),
            ),
        ];
        for (what, arguments) in &reads {
            let frame = call_frame(&spec, "f", arguments);
            assert_eq!(
                one_call(&spec, &constraints, &frame),
                ("f".to_string(), arguments.clone()),
                "{label}: {what}"
            );
            assert_eq!(
                one_call_streamed(&spec, &constraints, &frame),
                ("f".to_string(), arguments.clone()),
                "{label}: {what}, streamed"
            );
        }
        // A MiMo frame has no seam, so an unterminated value inside a declared
        // string must not swallow the parameters that follow it.
        let unfinished = json!({"count": 5, "body": "[\"x"});
        assert_eq!(
            one_call(&spec, &constraints, &call_frame(&spec, "f", &unfinished)),
            ("f".to_string(), unfinished.clone()),
            "{label}: an unterminated declared string keeps the next parameter"
        );
        // The plan's 5.1 row scopes the padded boolean to MiMo: its empty seam
        // leaves the padding to the value, which the reader strips once; the
        // Qwen template's own seam would have to double it, which neither its
        // grammar nor its reader admits.
        if spec_name == "mimo" {
            let padded = json!({"ok": "\ntrue\n"});
            assert_eq!(
                one_call(&spec, &constraints, &call_frame(&spec, "f", &padded)),
                ("f".to_string(), json!({"ok": true})),
                "{label}: a padded boolean value reads as the boolean"
            );
        }
    }
}

/// A declared name no occurrence types is opened unconstrained: the
/// synthesized schema carries `{}` for it, any JSON value, so an emitted `5`
/// comes back the integer it spells (AGENT-920).
#[test]
fn an_untyped_declared_name_reads_unconstrained() {
    for (spec_name, spec) in specs() {
        let label = spec_name.to_string();
        let constraints = relaxed_plan(
            &spec,
            &tools_declaring("f", &untyped_union()),
            ToolChoice::Required,
        )
        .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
        assert_eq!(
            fold_schema(&constraints),
            untyped_opened(),
            "{label}: an untyped name is synthesized unconstrained"
        );
        assert_eq!(constraints.relaxed.len(), 1, "{label}");
        let frame = call_frame(&spec, "f", &json!({"raw": 5}));
        assert_eq!(
            one_call(&spec, &constraints, &frame),
            ("f".to_string(), json!({"raw": 5})),
            "{label}: an unconstrained name reads its scalar as JSON"
        );
        assert_eq!(
            one_call_streamed(&spec, &constraints, &frame),
            ("f".to_string(), json!({"raw": 5})),
            "{label}: an unconstrained name reads its scalar as JSON, streamed"
        );
    }
}

/// A `false` occurrence forbids its name rather than declaring it: collecting
/// it as a name would synthesize the forbidden name back into the open
/// grammar, unconstrained, where the schema said no value may carry it. The
/// spellable names the union does declare stay, typed by kind.
#[test]
fn a_forbidden_name_is_not_collected_as_a_declared_one() {
    for (spec_name, spec) in specs() {
        let label = spec_name.to_string();
        let constraints = relaxed_plan(
            &spec,
            &tools_declaring("f", &forbidden_name_union()),
            ToolChoice::Required,
        )
        .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
        assert_eq!(
            fold_schema(&constraints),
            forbidden_name_opened(),
            "{label}: a `false` occurrence must not become a declared name"
        );
        assert_eq!(constraints.relaxed.len(), 1, "{label}");
        for arguments in [json!({"a": "x"}), json!({"b": 2})] {
            let frame = call_frame(&spec, "f", &arguments);
            assert_eq!(
                one_call(&spec, &constraints, &frame),
                ("f".to_string(), arguments.clone()),
                "{label}"
            );
        }
    }
}

/// A root every position closed keeps its closure in the synthesized schema
/// (finding 4): `additionalProperties: false` still forces no name, so the
/// opened grammar declares the tool's own names and refuses any other —
/// where dropping the closure admitted `<parameter=cmd>rm -rf /</parameter>`
/// as a real argument of a tool that declared no such name.
#[test]
fn an_opened_tool_keeps_the_closure_every_root_position_made() {
    let declared = json!({"type": "object", "properties": {"a": {"type": "string"}},
        "required": ["a", "b"], "additionalProperties": false});
    for (spec_name, spec) in specs() {
        let label = spec_name.to_string();
        let constraints = relaxed_plan(
            &spec,
            &tools_declaring("f", &declared),
            ToolChoice::Required,
        )
        .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
        assert_eq!(
            fold_schema(&constraints),
            json!({"type": "object", "properties": {"a": {"type": ["string"]}},
                "additionalProperties": false}),
            "{label}: the synthesized schema must keep the root's closure"
        );
        assert_eq!(constraints.relaxed.len(), 1, "{label}");
        let frame = call_frame(&spec, "f", &json!({"a": "x"}));
        assert_eq!(
            one_call(&spec, &constraints, &frame),
            ("f".to_string(), json!({"a": "x"})),
            "{label}: a declared name still reads"
        );
    }
}

/// Every root the strict plan refuses by name (parameter_values.rs's own list,
/// minus the single-branch unions row 1 rewrites), plus a root
/// `patternProperties`, a root `propertyNames` whose names the tag reader
/// cannot read back, and a closed object whose `required` names an undeclared
/// key: each opens the tool, reports the cause it absorbed, and reads a
/// declared name back typed.
#[test]
fn every_root_the_strict_plan_refuses_is_opened() {
    let planner_keyword = |keyword: &'static str| {
        move |cause: &OpenCause| {
            matches!(
                cause,
                OpenCause::Planner(SchemaPlanCause::UnsupportedKeyword(found))
                    if *found == keyword
            )
        }
    };
    let property_names = |cause: &OpenCause| matches!(cause, OpenCause::PropertyNames);
    let cases: Vec<(&str, Value, CauseCheck, Value)> = vec![
        (
            "root const",
            json!({"const": {"count": 7}}),
            Box::new(planner_keyword("const")),
            json!({"count": 7}),
        ),
        (
            "root enum",
            json!({"enum": [{"count": 7}, {"count": 8}]}),
            Box::new(planner_keyword("enum")),
            json!({"count": 7}),
        ),
        (
            "root patternProperties",
            json!({"type": "object", "properties": {"a": {"type": "string"}},
                   "patternProperties": {"^[0-9]+$": {"type": "string"}}}),
            Box::new(planner_keyword("patternProperties")),
            json!({"a": "x"}),
        ),
        (
            "root propertyNames",
            json!({"type": "object", "propertyNames": {"pattern": "^[a-z]+$"},
                   "properties": {"a": {"type": "string"}},
                   "additionalProperties": {"type": "string"}}),
            Box::new(property_names),
            json!({"a": "x"}),
        ),
        (
            "required names an undeclared key",
            json!({"type": "object", "properties": {"a": {"type": "string"}},
                   "required": ["a", "b"], "additionalProperties": false}),
            Box::new(planner_keyword("required")),
            json!({"a": "x"}),
        ),
    ];
    for (spec_name, spec) in specs() {
        for (what, parameters, is_cause, arguments) in &cases {
            let label = format!("{spec_name} {what}");
            let constraints = relaxed_plan(
                &spec,
                &tools_declaring("f", parameters),
                ToolChoice::Required,
            )
            .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
            assert_eq!(constraints.relaxed.len(), 1, "{label}");
            let report = opened_report(&constraints, "f");
            assert_eq!(report.parameter, None, "{label}");
            assert!(
                is_opened_by(&report.relaxation, |cause| is_cause(cause)),
                "{label}: {report:?}"
            );
            let frame = call_frame(&spec, "f", arguments);
            assert_eq!(
                one_call(&spec, &constraints, &frame),
                ("f".to_string(), arguments.clone()),
                "{label}"
            );
            assert_eq!(
                one_call_streamed(&spec, &constraints, &frame),
                ("f".to_string(), arguments.clone()),
                "{label} streamed"
            );
        }
    }
}

/// A tool whose original schema earned a `DroppedConstraint` takes the drops
/// with it once it opens: the drops describe a grammar no longer being built,
/// so `dropped` must not keep naming the tool. The `maxLength` over the bare
/// bound (87) on a root-union member's property earns the drop on a plannable
/// root, proving the schema carried it before the union made the tool open.
#[test]
fn an_opened_tool_takes_its_drops_with_it() {
    let over_bare_bound = json!({"type": "object",
        "properties": {"body": {"type": "string", "maxLength": 88}}});
    let union = json!({"anyOf": [
        {"type": "object", "properties": {"body": {"type": "string", "maxLength": 88}}},
        {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    ]});
    for (spec_name, spec) in specs() {
        let label = spec_name.to_string();
        let kept = relaxed_plan(
            &spec,
            &tools_declaring("f", &over_bare_bound),
            ToolChoice::Required,
        )
        .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
        assert!(
            kept.relaxed.is_empty(),
            "{label}: the plannable root keeps its grammar: {:?}",
            kept.relaxed
        );
        assert_eq!(
            kept.dropped
                .iter()
                .filter(|dropped| dropped.tool == "f" && dropped.keyword == "maxLength")
                .count(),
            1,
            "{label}: the bound over the bare bound must earn a drop: {:?}",
            kept.dropped
        );

        let constraints = relaxed_plan(&spec, &tools_declaring("f", &union), ToolChoice::Required)
            .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
        assert_eq!(
            constraints.relaxed.len(),
            1,
            "{label}: {:?}",
            constraints.relaxed
        );
        let report = opened_report(&constraints, "f");
        assert!(
            is_opened_by(&report.relaxation, |cause| matches!(
                cause,
                OpenCause::Planner(SchemaPlanCause::UnsupportedKeyword("anyOf"))
            )),
            "{label}: {report:?}"
        );
        assert!(
            !constraints
                .dropped
                .iter()
                .any(|dropped| dropped.tool == "f"),
            "{label}: an opened tool's drops went with the grammar they described: {:?}",
            constraints.dropped
        );
    }
}

/// A root `propertyNames` that is an `enum` of spellable names stays
/// enforced (finding 6): the parameter-tag reader takes those names back
/// verbatim, so the strict plan already serves the tool and relaxed must not
/// loosen a working schema. A `propertyNames` the planner cannot prove
/// spellable — a pattern — still opens, reported as `PropertyNames`.
#[test]
fn a_spellable_enum_of_property_names_stays_enforced() {
    let enummed = json!({"type": "object",
        "propertyNames": {"enum": ["foo", "bar"]},
        "additionalProperties": {"type": "string"}});
    let patterned = json!({"type": "object",
        "propertyNames": {"pattern": "^[a-z]+$"},
        "properties": {"a": {"type": "string"}},
        "additionalProperties": {"type": "string"}});
    for (spec_name, spec) in specs() {
        let label = format!("{spec_name} enum");
        let tools = tools_declaring("f", &enummed);
        let strict = strict_plan(&spec, &tools, ToolChoice::Auto)
            .unwrap_or_else(|error| panic!("{label} must plan strict: {error}"));
        let relaxed = relaxed_plan(&spec, &tools, ToolChoice::Auto)
            .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
        assert!(
            relaxed.relaxed.is_empty(),
            "{label}: an enforced enum of spellable names is not a relaxation: {:?}",
            relaxed.relaxed
        );
        assert_eq!(
            relaxed.payload.as_ref().unwrap().to_wire(),
            strict.payload.as_ref().unwrap().to_wire(),
            "{label}: the fold must stay byte for byte"
        );

        let label = format!("{spec_name} pattern");
        let relaxed = relaxed_plan(&spec, &tools_declaring("f", &patterned), ToolChoice::Auto)
            .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
        assert_eq!(relaxed.relaxed.len(), 1, "{label}: {:?}", relaxed.relaxed);
        let report = opened_report(&relaxed, "f");
        assert_eq!(report.parameter, None, "{label}: {report:?}");
        assert!(
            is_opened_by(&report.relaxation, |cause| matches!(
                cause,
                OpenCause::PropertyNames
            )),
            "{label}: a pattern the planner cannot prove spellable still opens: {report:?}"
        );
    }
}

/// The `propertyNames` values every XML style's key can spell, and values
/// one of them cannot: a quote ends DSML's and MiniMax-M2's `name="KEY"`, a
/// slash or the `invoke name="` start is MiniMax-M3 markup, and the DSML bar
/// cuts a DSML parameter.
const KEYS_EVERY_STYLE_SPELLS: [&str; 4] = ["備考", "Offset (°C)", "a-b.c", "a/b"];
const KEYS_SOME_STYLE_CANNOT_SPELL: [&str; 5] =
    ["a\"b", "/b", "a\u{ff5c}b", "invoke name=\"x", "trailing "];

/// The plan does not know which XML style a parameter-tag spec's grammar
/// uses, so a root `propertyNames` `enum`/`const` stays enforced only when
/// every style's key can spell each value; one some style cannot spell (a
/// quote under DSML, a leading slash under MiniMax-M3) would fail that style's
/// grammar compile, so it opens the tool on every such spec, as it did before
/// keys widened.
#[test]
fn a_property_name_some_style_cannot_spell_opens_the_tool_on_every_spec() {
    let mut planned = 0;
    for (spec_name, document) in formatspec::specs::ALL {
        let spec = spec_from_json(document).expect("a shipped spec loads");
        if spec.argument_syntax() != ArgumentSyntax::ParameterTags {
            continue;
        }
        planned += 1;
        for keys in [
            json!({"enum": KEYS_EVERY_STYLE_SPELLS}),
            json!({"const": "備考"}),
        ] {
            let parameters = json!({"type": "object", "propertyNames": keys,
                "additionalProperties": {"type": "string"}});
            let relaxed = relaxed_plan(&spec, &tools_declaring("f", &parameters), ToolChoice::Auto)
                .unwrap_or_else(|error| panic!("{spec_name} {keys} must plan relaxed: {error}"));
            assert!(
                relaxed.relaxed.is_empty(),
                "{spec_name} {keys}: every style spells these, so they stay enforced: {:?}",
                relaxed.relaxed
            );
        }
        for key in KEYS_SOME_STYLE_CANNOT_SPELL {
            for keys in [json!({"enum": ["ok", key]}), json!({"const": key})] {
                let parameters = json!({"type": "object", "propertyNames": keys,
                    "additionalProperties": {"type": "string"}});
                let relaxed =
                    relaxed_plan(&spec, &tools_declaring("f", &parameters), ToolChoice::Auto)
                        .unwrap_or_else(|error| {
                            panic!("{spec_name} {keys} must plan relaxed: {error}")
                        });
                let report = opened_report(&relaxed, "f");
                assert!(
                    is_opened_by(&report.relaxation, |cause| matches!(
                        cause,
                        OpenCause::PropertyNames
                    )),
                    "{spec_name} {keys}: {report:?}"
                );
            }
        }
    }
    assert!(planned >= 3, "the parameter-tag specs ran: {planned}");
}

/// Under relaxed no planner refusal of a tool's schema reaches
/// the client. The malformed set and the bounded set each open the tool; a
/// name the parameter tag cannot spell is left out of the synthesized
/// properties, and the names that can be spelled stay.
#[test]
fn no_planner_refusal_reaches_the_client_under_relaxed() {
    let all_of_disjoint_additional = json!({"allOf": [
        {"type": "object", "properties": {"a": {"type": "string"}},
         "additionalProperties": {"type": "string"}},
        {"type": "object", "properties": {"b": {"type": "integer"}},
         "additionalProperties": {"type": "integer"}}
    ]});
    let huge_enum: Vec<Value> = (0..2200).map(Value::from).collect();
    // The planner's `TooDeep` bound is over the root `allOf` chain, so a wide
    // `allOf` is the shape that refuses; nesting `items` never enters the walk.
    let chained: Vec<Value> = (0..80).map(|_| json!({"type": "object"})).collect();
    let cases: Vec<(&str, Value)> = vec![
        (
            "properties as an array",
            json!({"type": "object", "properties": []}),
        ),
        (
            "required as a string",
            json!({"type": "object", "required": "a"}),
        ),
        (
            "additionalProperties as a number",
            json!({"type": "object", "additionalProperties": 3}),
        ),
        (
            "allOf additionalProperties do not intersect",
            all_of_disjoint_additional,
        ),
        (
            "past the node budget",
            json!({"type": "object", "properties": {"v": {"enum": huge_enum}}}),
        ),
        ("past the conjunct bound", json!({"allOf": chained})),
        (
            "an unspellable name",
            json!({"type": "object", "properties": {
            "x>y": {"type": "string"}, "v": {"type": "integer"}}}),
        ),
        ("an unresolvable $ref", json!({"$ref": "#/$defs/Missing"})),
    ];
    for (spec_name, spec) in specs() {
        for (what, parameters) in &cases {
            let label = format!("{spec_name} {what}");
            let constraints = relaxed_plan(
                &spec,
                &tools_declaring("f", parameters),
                ToolChoice::Required,
            )
            .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
            assert_eq!(constraints.relaxed.len(), 1, "{label}");
            let report = opened_report(&constraints, "f");
            assert_eq!(report.parameter, None, "{label}");
            assert!(
                is_opened_by(&report.relaxation, |_| true),
                "{label}: {report:?}"
            );
            if *what == "an unspellable name" {
                let schema = fold_schema(&constraints);
                let properties = schema
                    .get("properties")
                    .and_then(Value::as_object)
                    .unwrap_or_else(|| panic!("{label}: no synthesized properties"));
                assert!(
                    !properties.contains_key("x>y"),
                    "{label}: the unspellable name must be absent: {schema}"
                );
                assert_eq!(
                    properties.get("v"),
                    Some(&json!({"type": ["integer"]})),
                    "{label}: the other names stay, typed by kind: {schema}"
                );
            }
        }
    }
}

/// An opened tool still declares names an identifier key terminal could not
/// spell, because the fold spells a declared name literally; only the dynamic
/// names the open `additionalProperties` admits are bound by the key alphabet.
#[test]
fn an_opened_tool_keeps_names_outside_the_key_terminal() {
    for (spec_name, spec) in specs() {
        let label = spec_name.to_string();
        let constraints = relaxed_plan(
            &spec,
            &tools_declaring("f", &odata_union()),
            ToolChoice::Required,
        )
        .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
        assert_eq!(
            fold_schema(&constraints),
            odata_opened(),
            "{label}: `$filter` and `@type` must stay declared"
        );
        assert_eq!(constraints.relaxed.len(), 1, "{label}");
        let report = opened_report(&constraints, "f");
        assert!(
            is_opened_by(&report.relaxation, |cause| matches!(
                cause,
                OpenCause::Planner(SchemaPlanCause::UnsupportedKeyword("anyOf"))
            )),
            "{label}: {report:?}"
        );
        for arguments in [
            json!({"$filter": "a eq 1", "count": 5}),
            json!({"@type": "doc"}),
        ] {
            let frame = call_frame(&spec, "f", &arguments);
            assert_eq!(
                one_call(&spec, &constraints, &frame),
                ("f".to_string(), arguments.clone()),
                "{label}"
            );
            assert_eq!(
                one_call_streamed(&spec, &constraints, &frame),
                ("f".to_string(), arguments.clone()),
                "{label} streamed"
            );
        }
    }
}

/// A tool the strict plan already reads keeps its payload bytes,
/// its seed and its guarded reports under relaxed, with nothing reported.
#[test]
fn relaxed_and_strict_agree_where_strict_plans() {
    let guarded = json!({
        "type": "object",
        "properties": {
            "decided": {"type": ["string", "array"], "maxItems": 2},
            "patterned": {
                "type": ["string", "array"],
                "items": {"type": "string", "pattern": "^[a-z]+$"}
            },
            "plain": {"type": ["string", "integer"]},
            "typed": {"maxItems": 2}
        },
        "additionalProperties": {"type": ["string", "integer"], "minimum": 0}
    });
    let cases: Vec<(&str, Value)> = vec![
        ("a guarded value", guarded),
        (
            "an enum value",
            json!({
                "type": "object",
                "properties": {"colour": {"enum": ["red", "blue"]}},
                "additionalProperties": false
            }),
        ),
        (
            "a nested object",
            json!({
                "type": "object",
                "properties": {
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "where": {"type": "object", "properties": {
                        "lat": {"type": "number"}, "lon": {"type": "number"}}}
                },
                "additionalProperties": false
            }),
        ),
        (
            "an allOf root",
            json!({
                "allOf": [{"$ref": "#/definitions/Query"}],
                "definitions": {"Query": {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}, "label": {"type": "string"}},
                    "additionalProperties": false
                }}
            }),
        ),
    ];
    for (spec_name, spec) in specs() {
        for (what, parameters) in &cases {
            let label = format!("{spec_name} {what}");
            let tools_json = tools_declaring("f", parameters);
            let strict = strict_plan(&spec, &tools_json, ToolChoice::Auto)
                .unwrap_or_else(|error| panic!("{label} must plan strict: {error}"));
            let relaxed = relaxed_plan(&spec, &tools_json, ToolChoice::Auto)
                .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
            assert!(
                relaxed.relaxed.is_empty(),
                "{label}: a plannable schema is not a relaxation: {:?}",
                relaxed.relaxed
            );
            assert_eq!(
                relaxed.payload.as_ref().unwrap().to_wire(),
                strict.payload.as_ref().unwrap().to_wire(),
                "{label}: the payload bytes must agree"
            );
            assert_eq!(relaxed.seed, strict.seed, "{label}: the seeds must agree");
            assert_eq!(relaxed.guarded, strict.guarded, "{label}");
            if *what == "a guarded value" {
                assert!(
                    !strict.guarded.is_empty(),
                    "{label}: the guarded sample must guard something"
                );
            }
        }
    }
}

/// Strict options refuse both of the ticket's repro shapes rather than relax
/// them, for a tool the policy holds to its schema.
#[test]
fn strict_options_refuse_a_held_schema_they_cannot_plan_exactly() {
    for (spec_name, spec) in specs() {
        let label = format!("{spec_name} mode 1");
        assert_eq!(
            plan_holding_schemas(
                &spec,
                &request(
                    &tools_declaring("f", &mode1_union("anyOf")),
                    ToolChoice::Auto
                ),
                &certified_prompt(),
            )
            .unwrap_err(),
            PlanError::Reject(RejectReason::ToolParameterSchema {
                tool: "f".into(),
                error: SchemaPlanError {
                    parameter: None,
                    cause: SchemaPlanCause::UnsupportedKeyword("anyOf"),
                },
            }),
            "{label}"
        );
        let label = format!("{spec_name} mode 2");
        assert_eq!(
            plan_holding_schemas(
                &spec,
                &request(
                    &tools_declaring("f", &mode_2_parameters()),
                    ToolChoice::Auto
                ),
                &certified_prompt(),
            )
            .unwrap_err(),
            PlanError::Reject(RejectReason::ToolParameterSchema {
                tool: "f".into(),
                error: SchemaPlanError {
                    parameter: Some("v".into()),
                    cause: SchemaPlanCause::AmbiguousValue,
                },
            }),
            "{label}"
        );
    }
}

/// Layer C's rung: `with_open_tools` opens every offered tool whose opening
/// changes the language. A tool layer A already opened keeps its planner
/// cause; a tool with no schema has no name to synthesize, so its fold stays
/// today's no-schema pair, byte for byte; and a tool already open in its
/// declared parameters — a bare object, whose opening changes no language —
/// stays as declared, unreported.
#[test]
fn with_open_tools_opens_every_offered_tool() {
    let plain = json!({"type": "object", "properties": {
        "city": {"type": "string"}, "limit": {"type": "integer"}}});
    let plain_opened = json!({"type": "object", "properties": {
        "city": {"type": ["string"]}, "limit": {"type": ["integer"]}}});
    let tools = json!([
        {"type": "function", "function": {"name": "union", "parameters": two_branch_union()}},
        {"type": "function", "function": {"name": "plain", "parameters": plain}},
        {"type": "function", "function": {"name": "blank", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "bare"}}
    ])
    .to_string();
    let bare_alone = json!([{"type": "function", "function": {"name": "bare"}}]).to_string();
    let blank_alone =
        json!([{"type": "function", "function": {"name": "blank", "parameters": {"type": "object"}}}])
            .to_string();

    for (spec_name, spec) in specs() {
        let label = spec_name.to_string();
        let opened = plan_with(
            &spec,
            &tools,
            ToolChoice::Auto,
            &holding_schemas(PlanOptions::relaxed().with_open_tools()),
        )
        .unwrap_or_else(|error| panic!("{label} must plan with open tools: {error}"));
        let schemas = fold_schema_nodes(&opened);
        assert_eq!(schemas.len(), 4, "{label}: one fold schema per tool");
        assert_eq!(
            schemas[0]["json_schema"],
            two_branch_opened(),
            "{label}: union"
        );
        assert_eq!(schemas[1]["json_schema"], plain_opened, "{label}: plain");
        assert_eq!(
            schemas[2]["json_schema"],
            json!({"type": "object"}),
            "{label}: the trivially open tool keeps its declared schema"
        );
        assert_eq!(
            schemas[3]["json_schema"],
            json!({"type": "object"}),
            "{label}: the no-schema tool folds as today"
        );

        assert_eq!(opened.relaxed.len(), 2, "{label}: {:?}", opened.relaxed);
        assert!(
            !opened.relaxed.iter().any(|report| report.tool == "blank"),
            "{label}: an opening that changes no language is not reported: {:?}",
            opened.relaxed
        );
        for report in &opened.relaxed {
            assert_eq!(report.parameter, None, "{label}: {report:?}");
        }
        let union_report = opened_report(&opened, "union");
        assert!(
            is_opened_by(&union_report.relaxation, |cause| matches!(
                cause,
                OpenCause::Planner(SchemaPlanCause::UnsupportedKeyword("anyOf"))
            )),
            "{label}: the union keeps its planner cause: {union_report:?}"
        );
        let plain_report = opened_report(&opened, "plain");
        assert!(
            is_opened_by(&plain_report.relaxation, |cause| matches!(
                cause,
                OpenCause::EngineRetry
            )),
            "{label}: {plain_report:?}"
        );
        let strict_bare = strict_plan(&spec, &bare_alone, ToolChoice::Auto)
            .unwrap_or_else(|error| panic!("{label} must plan the bare tool alone: {error}"));
        let opened_bare = plan_with(
            &spec,
            &bare_alone,
            ToolChoice::Auto,
            &holding_schemas(PlanOptions::relaxed().with_open_tools()),
        )
        .unwrap_or_else(|error| panic!("{label} must plan the bare tool open: {error}"));
        assert_eq!(
            opened_bare.payload.as_ref().unwrap().to_wire(),
            strict_bare.payload.as_ref().unwrap().to_wire(),
            "{label}: opening a schema-less tool changes no frame byte"
        );
        let strict_blank = strict_plan(&spec, &blank_alone, ToolChoice::Auto)
            .unwrap_or_else(|error| panic!("{label} must plan the blank tool alone: {error}"));
        let opened_blank = plan_with(
            &spec,
            &blank_alone,
            ToolChoice::Auto,
            &holding_schemas(PlanOptions::relaxed().with_open_tools()),
        )
        .unwrap_or_else(|error| panic!("{label} must plan the blank tool open: {error}"));
        assert!(
            opened_blank.relaxed.is_empty(),
            "{label}: {:?}",
            opened_blank.relaxed
        );
        assert_eq!(
            opened_blank.payload.as_ref().unwrap().to_wire(),
            strict_blank.payload.as_ref().unwrap().to_wire(),
            "{label}: opening a trivially open tool changes no frame byte"
        );
        assert_eq!(
            one_call(
                &spec,
                &opened,
                &call_frame(&spec, "bare", &json!({"anything": "5"}))
            ),
            ("bare".to_string(), json!({"anything": 5})),
            "{label}: the no-schema tool reads like the empty schema"
        );
    }
}

/// `with_open_tools` re-asks an engine that refused or timed out. A tool
/// whose declared parameters are already the language its opening would
/// synthesize cannot change what the engine is asked, so the rung leaves it
/// as declared and reports nothing — no relaxation happened, and re-asking
/// for the same language would only earn the same refusal. The four shapes
/// each keep their strict payload byte for byte; a closed object, whose
/// opening does widen the language, still opens and reports.
#[test]
fn with_open_tools_leaves_a_trivially_open_tool_alone() {
    let shapes: Vec<(&str, Value)> = vec![
        ("an empty schema", json!({})),
        ("a bare object", json!({"type": "object"})),
        (
            "an object with empty properties",
            json!({"type": "object", "properties": {}}),
        ),
        (
            "an object admitting additional properties",
            json!({"type": "object", "additionalProperties": true}),
        ),
    ];
    for (spec_name, spec) in specs() {
        for (what, parameters) in &shapes {
            let label = format!("{spec_name} {what}");
            let tools = tools_declaring("f", parameters);
            let strict = strict_plan(&spec, &tools, ToolChoice::Auto)
                .unwrap_or_else(|error| panic!("{label} must plan strict: {error}"));
            let opened = plan_with(
                &spec,
                &tools,
                ToolChoice::Auto,
                &holding_schemas(PlanOptions::relaxed().with_open_tools()),
            )
            .unwrap_or_else(|error| panic!("{label} must plan with open tools: {error}"));
            assert!(
                opened.relaxed.is_empty(),
                "{label}: an opening that changes no language is not a relaxation: {:?}",
                opened.relaxed
            );
            assert_eq!(
                opened.payload.as_ref().unwrap().to_wire(),
                strict.payload.as_ref().unwrap().to_wire(),
                "{label}: the declared schema must stay byte for byte"
            );
            assert_eq!(opened.seed, strict.seed, "{label}: the seeds must agree");
        }

        let closed = json!({"type": "object", "additionalProperties": false});
        let tools = tools_declaring("f", &closed);
        let opened = plan_with(
            &spec,
            &tools,
            ToolChoice::Auto,
            &holding_schemas(PlanOptions::relaxed().with_open_tools()),
        )
        .unwrap_or_else(|error| panic!("{spec_name} must plan with open tools: {error}"));
        assert_eq!(opened.relaxed.len(), 1, "{spec_name}: {:?}", opened.relaxed);
        assert!(
            is_opened_by(&opened.relaxed[0].relaxation, |cause| matches!(
                cause,
                OpenCause::EngineRetry
            )),
            "{spec_name}: a closed object's opening widens the language: {:?}",
            opened.relaxed
        );
        assert_eq!(
            fold_schema(&opened),
            json!({"type": "object"}),
            "{spec_name}: no declared name survives, so the no-schema pair serves"
        );
    }
}

/// The synthesized properties keep the order the tool's schema first declared
/// its names in. The object grammar enforces schema property order, so an
/// alphabetical fold would refuse a frame emitting the parameters in
/// declaration order — the reviewer's query/limit/offset repro under
/// `with_open_tools`.
#[test]
fn an_opened_tool_keeps_the_schema_declaration_order() {
    let declared = json!({"type": "object", "properties": {
        "query": {"type": "string"},
        "limit": {"type": "integer"},
        "offset": {"type": "integer"}
    }, "required": ["query"]});
    for (spec_name, spec) in specs() {
        let label = spec_name.to_string();
        let constraints = plan_with(
            &spec,
            &tools_declaring("f", &declared),
            ToolChoice::Auto,
            &holding_schemas(PlanOptions::relaxed().with_open_tools()),
        )
        .unwrap_or_else(|error| panic!("{label} must plan with open tools: {error}"));
        assert_eq!(
            constraints.relaxed.len(),
            1,
            "{label}: {:?}",
            constraints.relaxed
        );
        let report = opened_report(&constraints, "f");
        assert_eq!(report.parameter, None, "{label}: {report:?}");
        assert!(
            is_opened_by(&report.relaxation, |cause| matches!(
                cause,
                OpenCause::EngineRetry
            )),
            "{label}: {report:?}"
        );
        let schema = fold_schema(&constraints);
        // Object equality is order-insensitive, so the order itself is the
        // assertion: the fold's own serialized sequence, via the parsed map.
        let order: Vec<&str> = schema["properties"]
            .as_object()
            .expect("the opened schema declares properties")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(order, ["query", "limit", "offset"], "{label}: {schema}");
        let arguments = json!({"query": "cats", "limit": 5});
        let frame = call_frame(&spec, "f", &arguments);
        assert_eq!(
            one_call(&spec, &constraints, &frame),
            ("f".to_string(), arguments.clone()),
            "{label}: a declaration-order frame reads back typed"
        );
        assert_eq!(
            one_call_streamed(&spec, &constraints, &frame),
            ("f".to_string(), arguments.clone()),
            "{label}: streamed"
        );
    }
}

/// The frame spelling of an emitted JSON value under `spec`: the Qwen template
/// writes `[1, 2]` and its grammar refuses the compact form, while MiMo's tight
/// frame has no seam to double and keeps it.
fn wire_value_for(spec: &FormatSpec, emitted: &str) -> String {
    if spec.json_whitespace() == formatspec::JsonWhitespace::Spaced {
        emitted.replace("\",\"", "\", \"")
    } else {
        emitted.to_string()
    }
}

/// A tool whose single required value `v` carries `shape`.
fn one_value_parameters(shape: &Value) -> Value {
    json!({"type": "object", "properties": {"v": shape}, "required": ["v"]})
}

/// The single relaxed report a mode-2 row expects: one parameter, read with a
/// fallback reading, with the tool kept rather than opened.
fn fallback_report(constraints: &Constraints, tool: &str, parameter: &str) {
    assert_eq!(
        constraints.relaxed.len(),
        1,
        "expected exactly one relaxed report: {:?}",
        constraints.relaxed
    );
    let report = &constraints.relaxed[0];
    assert_eq!(report.tool, tool, "{:?}", constraints.relaxed);
    assert_eq!(
        report.parameter.as_deref(),
        Some(parameter),
        "the fallback must be reported for {parameter:?} alone: {report:?}"
    );
    assert_eq!(
        report.relaxation,
        Relaxation::FallbackReading,
        "the tool must be kept, not opened: {report:?}"
    );
}

/// One row of the fallback-reading table: a shape the
/// strict plan refuses for a two-reading value, the values the plan must
/// read back — each with the JSON it comes back as — and the
/// schema the fold must carry for `v` once `unenforceable` has dropped what
/// the compiler cannot enforce on a bare value.
struct Mode2Shape {
    what: &'static str,
    declared: Value,
    /// Read only by the converter-backed rows, which pin the kept grammar.
    #[cfg(feature = "xgrammar-e2e")]
    kept: Value,
    /// (emitted text, the JSON it must read back as).
    reads: Vec<(&'static str, Value)>,
}

/// The fallback-reading table, one row per shape the strict plan refuses for
/// a two-reading value.
fn mode_2_shapes() -> Vec<Mode2Shape> {
    let exact_beside_undecidable = json!({"anyOf": [
        {"type": "string", "enum": [r#"["a"]"#]},
        {"type": "array", "items": {"type": "string", "pattern": "^[a-z]$"}}
    ]});
    let narrowed_beside_narrowed = json!({"anyOf": [
        {"type": "string", "pattern": "^[a-z]+$"},
        {"type": "array", "maxItems": 2, "items": {"type": "string", "pattern": "^[a-z]$"}}
    ]});
    let enum_beside_minimum = json!({"anyOf": [
        {"type": "string", "enum": ["1", "2"]},
        {"type": "integer", "minimum": 5}
    ]});
    let bound_beside_minimum = json!({"anyOf": [
        {"type": "string", "maxLength": 10},
        {"type": "integer", "minimum": 0}
    ]});
    let dates = json!({"anyOf": [
        {"type": "string", "format": "date"},
        {"type": "array", "items": {"type": "string", "format": "date"}}
    ]});
    let ticket = json!({"anyOf": [
        {"type": "string", "pattern": "^[a-z]+$"},
        {"type": "array", "maxItems": 2}
    ]});
    let digits_beside_minimum = json!({"anyOf": [
        {"type": "string", "pattern": "^[0-9]+$"},
        {"type": "integer", "minimum": 5}
    ]});
    let five_digits_beside_maximum = json!({"anyOf": [
        {"pattern": "^[0-9]{5}$"},
        {"type": "integer", "maximum": 999}
    ]});
    let array_text_beside_one_item = json!({"anyOf": [
        {"type": "string", "pattern": r"^[\[0-9,\]]+$"},
        {"type": "array", "maxItems": 1}
    ]});
    let over_row_bound = json!({"anyOf": [
        {"type": "string", "pattern": "^[a-z]+$"},
        {"type": "string", "pattern": "^[0-9]+$"},
        {"type": "string", "pattern": "^[a-z]{1}$"},
        {"type": "string", "pattern": "^[a-z]{2}$"},
        {"type": "string", "pattern": "^[a-z]{3}$"},
        {"type": "string", "pattern": "^[a-z]{4}$"},
        {"type": "string", "pattern": "^[a-z]{5}$"},
        {"type": "string", "pattern": "^[a-z]{6}$"},
        {"type": "string", "pattern": "^[a-z]{7}$"},
        {"type": "string", "pattern": "^[a-z]{8}$"},
        {"type": "string", "pattern": "^[a-z]{9}$"},
        {"type": "string", "pattern": "^[a-z]{10}$"},
        {"type": "string", "pattern": "^[a-z]{11}$"},
        {"type": "string", "pattern": "^[a-z]{12}$"},
        {"type": "string", "pattern": "^[a-z]{13}$"},
        {"type": "string", "pattern": "^[a-z]{14}$"},
        {"type": "string", "pattern": "^[a-z]{15}$"},
        {"type": "integer", "minimum": 5}
    ]});
    vec![
        Mode2Shape {
            what: "a guard the check cannot decide, beside an exact string arm",
            declared: exact_beside_undecidable.clone(),
            #[cfg(feature = "xgrammar-e2e")]
            kept: exact_beside_undecidable,
            reads: vec![(r#"["a"]"#, json!(r#"["a"]"#)), (r#"["b"]"#, json!(["b"]))],
        },
        Mode2Shape {
            what: "a narrowed string arm beside narrowed items",
            declared: narrowed_beside_narrowed.clone(),
            #[cfg(feature = "xgrammar-e2e")]
            kept: narrowed_beside_narrowed,
            reads: vec![("abc", json!("abc")), (r#"["b"]"#, json!(["b"]))],
        },
        Mode2Shape {
            what: "an exact string arm beside a minimum",
            declared: enum_beside_minimum.clone(),
            #[cfg(feature = "xgrammar-e2e")]
            kept: enum_beside_minimum,
            reads: vec![("1", json!("1")), ("7", json!(7))],
        },
        Mode2Shape {
            what: "a length bound beside a minimum",
            declared: bound_beside_minimum.clone(),
            #[cfg(feature = "xgrammar-e2e")]
            kept: bound_beside_minimum,
            reads: vec![("-5", json!("-5")), ("12", json!(12))],
        },
        Mode2Shape {
            what: "a date beside dates",
            declared: dates.clone(),
            #[cfg(feature = "xgrammar-e2e")]
            kept: dates,
            reads: vec![
                ("2024-01-01", json!("2024-01-01")),
                (r#"["2024-01-01"]"#, json!(["2024-01-01"])),
            ],
        },
        Mode2Shape {
            what: "the ticket's mode 2 shape",
            declared: ticket.clone(),
            #[cfg(feature = "xgrammar-e2e")]
            kept: ticket,
            reads: vec![("abc", json!("abc")), (r#"["a","b"]"#, json!(["a", "b"]))],
        },
        // 17 same-kind arms flip the string arm's narrowing to Unbounded, so
        // "3" still reads by precedence: the string arm carries no guard of
        // its own, and the decided minimum refuses the integer reading.
        Mode2Shape {
            what: "an over-row-bound string arm, the unguarded precedence read",
            declared: over_row_bound.clone(),
            #[cfg(feature = "xgrammar-e2e")]
            kept: over_row_bound,
            reads: vec![("7", json!(7)), ("3", json!("3")), ("abc", json!("abc"))],
        },
        // A text the grammar admitted only through the pattern-narrowed
        // string arm reads as the string: the sibling arm's guard decides, so
        // its refused reading falls through to the string copy rather than to
        // an unguarded copy of the sibling.
        Mode2Shape {
            what: "a digits pattern beside a minimum",
            declared: digits_beside_minimum.clone(),
            #[cfg(feature = "xgrammar-e2e")]
            kept: digits_beside_minimum,
            reads: vec![("3", json!("3"))],
        },
        Mode2Shape {
            what: "a five-digit pattern beside a maximum",
            declared: five_digits_beside_maximum.clone(),
            #[cfg(feature = "xgrammar-e2e")]
            kept: five_digits_beside_maximum,
            reads: vec![("12345", json!("12345"))],
        },
        Mode2Shape {
            what: "an array-shaped pattern beside one item",
            declared: array_text_beside_one_item.clone(),
            #[cfg(feature = "xgrammar-e2e")]
            kept: array_text_beside_one_item,
            reads: vec![(r"[1,2]", json!("[1,2]"))],
        },
    ]
}

/// Mode 2, the ticket's repro: a value a narrowed string arm and a narrowed
/// container arm could both claim keeps the tool's grammar — the fold still
/// carries the value's own schema — is reported for that parameter alone as
/// read with a fallback, and the frames the grammar admits read back as the
/// JSON the plan's guarded order gives.
#[test]
fn a_two_reading_parameter_keeps_its_guards_with_a_fallback() {
    for (spec_name, spec) in specs() {
        let label = spec_name.to_string();
        let constraints = relaxed_plan(
            &spec,
            &tools_declaring("f", &mode_2_parameters()),
            ToolChoice::Required,
        )
        .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
        fallback_report(&constraints, "f", "v");
        assert!(
            constraints.guarded.is_empty(),
            "{label}: a fallback-reading parameter is reported as relaxed, not guarded: {:?}",
            constraints.guarded
        );
        assert_eq!(
            fold_schema(&constraints),
            mode_2_parameters(),
            "{label}: the fold must keep v's own schema, not open the tool"
        );
        for (emitted, expected) in [
            (r#"["a","b"]"#, json!({"v": ["a", "b"], "n": 1})),
            ("abc", json!({"v": "abc", "n": 1})),
        ] {
            let frame = call_frame(
                &spec,
                "f",
                &json!({"v": wire_value_for(&spec, emitted), "n": 1}),
            );
            assert_eq!(
                one_call_streamed(&spec, &constraints, &frame),
                ("f".to_string(), expected),
                "{label}: v={emitted:?}"
            );
        }
        // Only `v` is relaxed: `n` keeps its exact plan, so a value no form of
        // it reads makes the whole call partial rather than reading as text.
        let frame = call_frame(&spec, "f", &json!({"v": "abc", "n": "abc"}));
        assert_eq!(
            calls(&spec, &constraints, &frame),
            vec![("f".to_string(), json!({}), true)],
            "{label}: n's untouched plan must refuse abc"
        );
    }
}

/// The round-2 table: every mode-2 shape plans relaxed, is reported for `v`
/// alone, and reads what its grammar admitted — the guarded arm's own reading
/// where its guard decides, and the appended unguarded copies where it cannot.
#[test]
fn fallback_readings_read_what_the_grammar_admitted() {
    for (spec_name, spec) in specs() {
        for Mode2Shape {
            what,
            declared,
            reads,
            ..
        } in mode_2_shapes()
        {
            let label = format!("{spec_name} {what}");
            let constraints = relaxed_plan(
                &spec,
                &tools_declaring("f", &one_value_parameters(&declared)),
                ToolChoice::Required,
            )
            .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
            fallback_report(&constraints, "f", "v");
            assert!(
                constraints.guarded.is_empty(),
                "{label}: a fallback-reading parameter is reported as relaxed, not guarded: {:?}",
                constraints.guarded
            );
            for (emitted, expected) in &reads {
                let frame = call_frame(&spec, "f", &json!({"v": wire_value_for(&spec, emitted)}));
                assert_eq!(
                    one_call_streamed(&spec, &constraints, &frame),
                    ("f".to_string(), json!({"v": expected.clone()})),
                    "{label}: {emitted:?} must read as {expected}"
                );
            }
        }
    }
}

/// The bare string arm's format is dropped as unenforceable, so today's strict guard path serves the shape; the fallback reading applies only to values the strict plan refuses.
#[test]
fn an_email_union_stays_on_todays_guard_path() {
    for (spec_name, spec) in specs() {
        let label = spec_name.to_string();
        let declared = json!({"anyOf": [
            {"type": "string", "format": "email"},
            {"type": "array", "items": {"type": "string", "format": "email"}}
        ]});
        let constraints = relaxed_plan(
            &spec,
            &tools_declaring("f", &one_value_parameters(&declared)),
            ToolChoice::Required,
        )
        .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
        assert!(
            constraints.relaxed.is_empty(),
            "{label}: the email union must not be a fallback-report shape: {:?}",
            constraints.relaxed
        );
        assert_eq!(
            fold_schema(&constraints),
            one_value_parameters(&json!({"anyOf": [
                {"type": "string"},
                {"type": "array", "items": {"type": "string", "format": "email"}}
            ]})),
            "{label}: the fold must carry v's own schema with the bare arm's format dropped"
        );
        for (emitted, expected) in [
            ("a@b.co", json!({"v": "a@b.co"})),
            (r#"["a@b.co"]"#, json!({"v": r#"["a@b.co"]"#})),
        ] {
            let frame = call_frame(&spec, "f", &json!({"v": wire_value_for(&spec, emitted)}));
            let read = ("f".to_string(), expected);
            assert_eq!(
                one_call(&spec, &constraints, &frame),
                read,
                "{label}: v={emitted:?}"
            );
            assert_eq!(
                one_call_streamed(&spec, &constraints, &frame),
                read,
                "{label}: v={emitted:?}, streamed"
            );
        }
    }
}

/// The two conditional shapes a `response_format` carried to the engine,
/// each with the number of paired `if` nodes in it: one at the root, and two
/// `allOf` members setting different `if` values, which the converter refuses
/// as conflicting.
fn response_conditionals() -> Vec<(&'static str, Value, usize)> {
    let base = json!({"type": "object", "properties": {
        "kind": {"type": "string", "enum": ["a", "b"]},
        "n": {"type": "integer"},
        "m": {"type": "string"}
    }, "required": ["kind"]});
    let mut if_then = base.clone();
    if_then["if"] = json!({"properties": {"kind": {"const": "a"}}});
    if_then["then"] = json!({"required": ["n"]});
    let mut all_of_two_ifs = base;
    all_of_two_ifs["allOf"] = json!([
        {"if": {"properties": {"kind": {"const": "a"}}}, "then": {"required": ["n"]}},
        {"if": {"properties": {"kind": {"const": "b"}}}, "then": {"required": ["m"]}}
    ]);
    vec![
        ("a paired if at the root", if_then, 1),
        ("allOf members with different ifs", all_of_two_ifs, 2),
    ]
}

/// The conditional shapes' object with no conditional, which compiles.
fn response_control() -> Value {
    json!({"type": "object", "properties": {
        "kind": {"type": "string", "enum": ["a", "b"]},
        "n": {"type": "integer"}
    }, "required": ["kind"]})
}

/// The relaxed plan of a request whose only constraint is `response_format`,
/// under the response-format `policy`.
fn relaxed_response_plan(
    spec: &FormatSpec,
    schema: &Value,
    policy: ConstraintPolicy,
) -> Result<Constraints, String> {
    let schema = schema.to_string();
    plan_constraints_with(
        spec,
        &ConstraintRequest {
            tools_json: "[]",
            tool_choice: ToolChoice::Auto,
            response_schema: Some(&schema),
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Unspecified,
        },
        &certified_prompt(),
        &holding_schemas(PlanOptions::relaxed().with_response_format_policy(policy)),
    )
    .map_err(|error| error.to_string())
}

/// A `response_format` conditional the converter refuses is reported at
/// planning under every response-format policy. A rejecting policy leaves the
/// schema as declared, so the request can still get a clear 400; a best-effort
/// one drops the conditional so the engine compiles the rest.
#[test]
fn a_response_conditional_is_reported_at_planning() {
    let spec = spec_from_json(GLM5_3).expect("the shipped GLM-5.3 spec loads");
    for (what, schema, ifs) in response_conditionals() {
        for (policy, kept) in [
            (ConstraintPolicy::ForceStrictTrueAndRejectUnsupported, true),
            (ConstraintPolicy::ForceStrictTrueAndBestEffort, false),
        ] {
            let constraints = relaxed_response_plan(&spec, &schema, policy).expect("it plans");
            let reports: Vec<_> = constraints
                .dropped
                .iter()
                .map(|dropped| {
                    (
                        dropped.source,
                        dropped.tool.as_str(),
                        dropped.parameter.as_str(),
                        dropped.keyword,
                    )
                })
                .collect();
            assert_eq!(
                reports,
                vec![
                    (
                        DroppedConstraintSource::ResponseSchema,
                        "response_format",
                        "",
                        "if"
                    );
                    ifs
                ],
                "{what} {policy}"
            );
            let wire = constraints.payload.expect("a schema carries a grammar");
            assert_eq!(
                wire.to_wire().unwrap().contains(r#""then""#),
                kept,
                "{what} {policy}: whether the grammar carries the schema as declared"
            );
        }
    }
    for policy in [
        ConstraintPolicy::ForceStrictTrueAndRejectUnsupported,
        ConstraintPolicy::ForceStrictTrueAndBestEffort,
    ] {
        let control = relaxed_response_plan(&spec, &response_control(), policy).expect("it plans");
        assert_eq!(
            control.dropped,
            vec![],
            "the control reports nothing: {policy}"
        );
    }
}

/// The rows that pin grammar and reading against the real converter. Off by
/// default: the backend needs a C++ toolchain and the vendored source, which a
/// plain `cargo test` has neither of. Bazel enables the feature.
#[cfg(feature = "xgrammar-e2e")]
mod compiled {
    use std::sync::Arc;

    use formatspec::{
        ConstraintPolicy, ConstraintRequest, Constraints, FormatSpec, OpenCause, PlanOptions,
        ReasoningIntent, ResolvedRequest, SchemaPlanCause, ToolChoice, ToolChoiceMode, ToolSchema,
        grammar_for, plan_constraints, resolve_reasoning,
        testing::{certified_prompt, holding_schemas, one_of_provably_disjoint},
    };
    use formatspec_engine::{
        GrammarPayload, GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize,
    };
    use formatspec_xgrammar::XgrammarBackend;
    use serde_json::{Value, json};

    use super::{
        DroppedConstraintSource, KEYS_EVERY_STYLE_SPELLS, KEYS_SOME_STYLE_CANNOT_SPELL, Mode2Shape,
        call_frame, fallback_report, fold_schema, is_opened_by, mode_1_closed,
        mode_1_closed_all_of, mode_2_parameters, mode_2_shapes, odata_union, one_call,
        one_value_parameters, opened_report, plan_with, qwen, relaxed_plan, relaxed_response_plan,
        response_conditionals, response_control, specs, strict_plan, tools_declaring,
        two_branch_opened, two_branch_union, untyped_union, wire_value_for,
    };

    const BYTE_BASE: u32 = 256;

    fn vocab() -> VocabInfo {
        let mut encoded: Vec<Vec<u8>> = (0..BYTE_BASE)
            .map(|id| format!("<unused{id}>").into_bytes())
            .collect();
        encoded[0] = Vec::new();
        encoded.extend((0u16..256).map(|byte| vec![byte as u8]));
        VocabInfo {
            encoded_vocab: encoded,
            vocab_size: VocabSize(512),
            eos_token_ids: vec![TokenId(0)],
            specials: Vec::new(),
        }
    }

    fn compile(payload: &GrammarPayload) -> Result<MatcherSession, String> {
        let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
        GrammarRuntime::new(Arc::new(backend))
            .admit(payload)
            .map_err(|error| error.to_string())
    }

    fn session(constraints: &Constraints) -> Result<MatcherSession, String> {
        compile(
            constraints
                .payload
                .as_ref()
                .expect("a tools request carries a grammar"),
        )
    }

    /// Whether the planned grammar takes `text` to an accepting end, one byte
    /// per token. A plan that does not compile is a harness failure, not a
    /// refusal.
    fn drives(constraints: &Constraints, text: &str) -> bool {
        let mut session = session(constraints).expect("the compiler admits the plan");
        for byte in text.bytes() {
            let token = TokenId(256 + u32::from(byte));
            session.fill();
            if !session.mask().is_allowed(token) {
                return false;
            }
            assert_eq!(session.try_consume_tokens(&[token]), 1);
        }
        session.fill();
        session.mask().is_allowed(TokenId(0))
    }

    /// A relaxed plan of `parameters` for the tool, which must plan and whose
    /// grammar must compile.
    fn relaxed_frame(spec: &FormatSpec, parameters: &Value) -> Constraints {
        let constraints = plan_with(
            spec,
            &tools_declaring("f", parameters),
            ToolChoice::Required,
            &holding_schemas(PlanOptions::relaxed()),
        )
        .unwrap_or_else(|error| panic!("relaxed must plan: {error}"));
        session(&constraints)
            .unwrap_or_else(|error| panic!("the compiler admits the relaxed plan: {error}"));
        constraints
    }

    /// A call frame whose body is spelled by hand rather than by the
    /// template's value rules, for frames the template itself would never
    /// write.
    fn raw_body_frame(body: &str) -> String {
        format!("<tool_call><function=f>{body}</function></tool_call>")
    }

    /// Mode 1 under the real converter: the rewritten `allOf` form compiles,
    /// serves the call, and — unlike an opened tool — still enforces the
    /// closed variant's bounds.
    #[test]
    fn the_ticket_mode_1_shape_compiles_kept() {
        for (spec_name, spec) in specs() {
            let label = format!("{spec_name} kept");
            let kept = relaxed_frame(&spec, &mode_1_closed());
            assert_eq!(fold_schema(&kept), mode_1_closed_all_of(), "{label}");
            let arguments = json!({"count": 7});
            let frame = call_frame(&spec, "f", &arguments);
            assert!(
                drives(&kept, &frame),
                "{label}: the kept grammar serves the call"
            );
            assert_eq!(
                one_call(&spec, &kept, &frame),
                ("f".to_string(), arguments),
                "{label}"
            );
            for (what, refused) in [
                ("a wrong kind for the typed name", json!({"count": "seven"})),
                ("an undeclared name on a closed object", json!({"zzz": 1})),
                ("an empty body", json!({})),
            ] {
                assert!(
                    !drives(&kept, &call_frame(&spec, "f", &refused)),
                    "{label}: the kept grammar must refuse {what}"
                );
            }
        }
    }

    /// Finding 4 under the real converter: the closed synthesized schema
    /// compiles, serves a declared name, and refuses an undeclared one — the
    /// real converter accepts the closure the collector kept, so
    /// `<parameter=cmd>` never enters a grammar the tool's own schema closed.
    #[test]
    fn the_compiled_opened_grammar_keeps_the_root_closure() {
        let declared = json!({"type": "object", "properties": {"a": {"type": "string"}},
            "required": ["a", "b"], "additionalProperties": false});
        for (spec_name, spec) in specs() {
            let label = format!("{spec_name} closed");
            let constraints = relaxed_frame(&spec, &declared);
            assert_eq!(
                fold_schema(&constraints),
                json!({"type": "object", "properties": {"a": {"type": ["string"]}},
                    "additionalProperties": false}),
                "{label}: the synthesized schema must keep the root's closure"
            );
            let frame = call_frame(&spec, "f", &json!({"a": "x"}));
            assert!(
                drives(&constraints, &frame),
                "{label}: the closed synthesized grammar serves the declared name"
            );
            assert_eq!(
                one_call(&spec, &constraints, &frame),
                ("f".to_string(), json!({"a": "x"})),
                "{label}: the call reads only a"
            );
            assert!(
                !drives(
                    &constraints,
                    &call_frame(&spec, "f", &json!({"cmd": "rm -rf /"}))
                ),
                "{label}: the kept closure must refuse the undeclared name"
            );
        }
    }

    /// Finding 6 under the real converter: the enum of spellable names stays
    /// enforced — a name it lists serves and reads, and a name outside it is
    /// refused by the compiled grammar itself, not just by the reader.
    #[test]
    fn the_compiled_grammar_enforces_a_spellable_enum_of_names() {
        let enummed = json!({"type": "object",
            "propertyNames": {"enum": ["foo", "bar"]},
            "additionalProperties": {"type": "string"}});
        for (spec_name, spec) in specs() {
            let label = spec_name.to_string();
            let constraints =
                relaxed_plan(&spec, &tools_declaring("f", &enummed), ToolChoice::Required)
                    .unwrap_or_else(|error| panic!("{label} must plan relaxed: {error}"));
            session(&constraints).unwrap_or_else(|error| {
                panic!("{label}: the compiled grammar must admit the enum: {error}")
            });
            let frame = call_frame(&spec, "f", &json!({"foo": "x"}));
            assert!(
                drives(&constraints, &frame),
                "{label}: a name the enum lists serves"
            );
            assert_eq!(
                one_call(&spec, &constraints, &frame),
                ("f".to_string(), json!({"foo": "x"})),
                "{label}: a listed name reads back"
            );
            assert!(
                !drives(&constraints, &call_frame(&spec, "f", &json!({"abc": "x"}))),
                "{label}: a name outside the enum must be refused"
            );
        }
    }

    /// Every parameter-tag spec's grammar compiles for a root `propertyNames`
    /// the plan keeps (one every XML style's key spells) and for one it opens
    /// (one some style cannot spell): the plan never hands a style a key it
    /// fails to compile.
    #[test]
    fn every_spec_compiles_the_property_names_the_plan_keeps_or_opens() {
        let cases = KEYS_EVERY_STYLE_SPELLS
            .iter()
            .chain(KEYS_SOME_STYLE_CANNOT_SPELL.iter());
        for (spec_name, document) in formatspec::specs::ALL {
            let spec = formatspec::spec_from_json(document).expect("a shipped spec loads");
            if spec.argument_syntax() != formatspec::ArgumentSyntax::ParameterTags {
                continue;
            }
            for key in cases.clone() {
                let parameters = json!({"type": "object",
                    "propertyNames": {"enum": ["ok", key]},
                    "additionalProperties": {"type": "string"}});
                let constraints = relaxed_plan(
                    &spec,
                    &tools_declaring("f", &parameters),
                    ToolChoice::Required,
                )
                .unwrap_or_else(|error| panic!("{spec_name} {key:?} must plan relaxed: {error}"));
                session(&constraints).unwrap_or_else(|error| {
                    panic!("{spec_name} {key:?}: the planned grammar must compile: {error}")
                });
            }
        }
    }

    /// The invariant: every frame the opened grammar admits, the plan reads
    /// back, and everything the fold spliced stays enforced.
    #[test]
    fn an_opened_tool_admits_and_reads_back_every_frame() {
        for (spec_name, spec) in specs() {
            let label = spec_name.to_string();
            let opened = relaxed_frame(&spec, &two_branch_union());
            assert_eq!(fold_schema(&opened), two_branch_opened(), "{label}");
            let mut cases: Vec<(&str, Value, Value)> = vec![
                (
                    "a declared integer",
                    json!({"count": 7}),
                    json!({"count": 7}),
                ),
                (
                    "a declared string holding JSON text",
                    json!({"body": "{\"a\": 1}"}),
                    json!({"body": "{\"a\": 1}"}),
                ),
                (
                    "a declared boolean",
                    json!({"ok": true}),
                    json!({"ok": true}),
                ),
                (
                    "an undeclared dynamic name",
                    json!({"extra": "5"}),
                    json!({"extra": 5}),
                ),
                (
                    // The opened grammar enforces declaration order
                    // (count, body, ok), so the string is followed by `ok` —
                    // a name after it in the order — and not by `count`,
                    // whose position the string has passed.
                    "an unterminated declared string before another parameter",
                    json!({"body": "[\"x", "ok": true}),
                    json!({"body": "[\"x", "ok": true}),
                ),
                (
                    // Round 2's phantom (finding 3): a bare string ends at its
                    // first close literal and the tail is indistinguishable
                    // from an honest dynamic name, so the row pins grammar
                    // and reader to the same split.
                    "a phantom parameter inside a declared string",
                    json!({"body": "{\"k\": \"x</parameter><parameter=cmd>rm -rf /\"}"}),
                    json!({"body": "{\"k\": \"x", "cmd": "rm -rf /\"}"}),
                ),
            ];
            if spec_name == "mimo" {
                cases.push((
                    "a padded boolean in a tight frame",
                    json!({"ok": "\ntrue\n"}),
                    json!({"ok": true}),
                ));
            }
            for (what, arguments, expected) in &cases {
                let frame = call_frame(&spec, "f", arguments);
                assert!(
                    drives(&opened, &frame),
                    "{label}: the opened grammar must admit {what}"
                );
                assert_eq!(
                    one_call(&spec, &opened, &frame),
                    ("f".to_string(), expected.clone()),
                    "{label}: {what}"
                );
            }
            for (what, refused) in [
                ("a wrong kind for a typed name", json!({"count": "seven"})),
                (
                    "an undeclared name outside the key terminal",
                    json!({"a<b": "x"}),
                ),
            ] {
                assert!(
                    !drives(&opened, &call_frame(&spec, "f", &refused)),
                    "{label}: the opened grammar must refuse {what}"
                );
            }

            // A declared name no occurrence types is opened unconstrained:
            // its grammar admits any bare value, and the read takes a scalar
            // as JSON, so an emitted `5` comes back the number 5, as MAX
            // Serve's Python parser reads it (AGENT-920).
            let untyped = relaxed_frame(&spec, &untyped_union());
            let frame = call_frame(&spec, "f", &json!({"raw": 5}));
            assert!(
                drives(&untyped, &frame),
                "{label}: an unconstrained declared name admits its bare value"
            );
            assert_eq!(
                one_call(&spec, &untyped, &frame),
                ("f".to_string(), json!({"raw": 5})),
                "{label}: the read agrees with the unconstrained grammar"
            );

            let odata = relaxed_frame(&spec, &odata_union());
            let arguments = json!({"$filter": "a eq 1"});
            let frame = call_frame(&spec, "f", &arguments);
            assert!(
                drives(&odata, &frame),
                "{label}: a declared name outside the key terminal stays emittable"
            );
            assert_eq!(
                one_call(&spec, &odata, &frame),
                ("f".to_string(), arguments),
                "{label}"
            );

            let root_const = json!({"const": {"count": 7}});
            let opened_const = relaxed_frame(&spec, &root_const);
            let arguments = json!({"count": 7});
            let frame = call_frame(&spec, "f", &arguments);
            assert!(
                drives(&opened_const, &frame),
                "{label}: an opened const root serves the call in parameter tags"
            );
            assert_eq!(
                one_call(&spec, &opened_const, &frame),
                ("f".to_string(), arguments),
                "{label}"
            );
            assert!(
                !drives(&opened_const, &raw_body_frame("{\"count\": 7}")),
                "{label}: an opened const root takes parameter tags, not a braced body"
            );
        }
    }

    /// Property order under the real converter: the opened grammar enforces
    /// the synthesized schema's declaration order, so a frame emitting
    /// `query` then `limit` drives only because the fold kept the order the
    /// tool's own schema declared.
    #[test]
    fn the_compiled_opened_grammar_serves_a_declaration_order_frame() {
        let declared = json!({"type": "object", "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer"},
            "offset": {"type": "integer"}
        }, "required": ["query"]});
        for (spec_name, spec) in specs() {
            let label = format!("{spec_name} declaration order");
            let constraints = plan_with(
                &spec,
                &tools_declaring("f", &declared),
                ToolChoice::Auto,
                &holding_schemas(PlanOptions::relaxed().with_open_tools()),
            )
            .unwrap_or_else(|error| panic!("{label} must plan with open tools: {error}"));
            session(&constraints).unwrap_or_else(|error| {
                panic!("{label}: the compiler admits the opened plan: {error}")
            });
            let arguments = json!({"query": "cats", "limit": 5});
            let frame = call_frame(&spec, "f", &arguments);
            assert!(
                drives(&constraints, &frame),
                "{label}: the opened grammar must serve the declaration-order frame"
            );
            assert_eq!(
                one_call(&spec, &constraints, &frame),
                ("f".to_string(), arguments),
                "{label}: the frame reads back typed"
            );
        }
    }

    /// Mode 2 under the real converter: the ticket's tool keeps its own
    /// grammar — the fold still carries `v`'s anyOf, not a synthesized open
    /// schema — and that grammar admits both readings' frames on both specs.
    #[test]
    fn the_ticket_mode_2_shape_compiles_kept() {
        for (spec_name, spec) in specs() {
            let label = format!("{spec_name} kept");
            let constraints = relaxed_frame(&spec, &mode_2_parameters());
            assert_eq!(
                fold_schema(&constraints),
                mode_2_parameters(),
                "{label}: the fold must keep the mode-2 schema, not open the tool"
            );
            fallback_report(&constraints, "f", "v");
            for (emitted, expected) in [
                (r#"["a","b"]"#, json!({"v": ["a", "b"], "n": 1})),
                ("abc", json!({"v": "abc", "n": 1})),
            ] {
                let frame = call_frame(
                    &spec,
                    "f",
                    &json!({"v": wire_value_for(&spec, emitted), "n": 1}),
                );
                assert!(
                    drives(&constraints, &frame),
                    "{label}: the kept grammar must admit v={emitted}"
                );
                assert_eq!(
                    one_call(&spec, &constraints, &frame),
                    ("f".to_string(), expected),
                    "{label}: v={emitted}"
                );
            }
        }
    }

    /// The round-2 invariant, kept grammars only: for every mode-2 shape the
    /// fold carries the value's own post-drop schema, that grammar admits each
    /// value the round-2 run drove, and the reading agrees with the grammar:
    /// every admitted value comes back as the table says.
    #[test]
    fn a_kept_mode_2_grammar_reads_back_every_admitted_value() {
        for (spec_name, spec) in specs() {
            for Mode2Shape {
                what,
                declared,
                kept,
                reads,
            } in mode_2_shapes()
            {
                let label = format!("{spec_name} {what}");
                let constraints = relaxed_frame(&spec, &one_value_parameters(&declared));
                assert_eq!(
                    fold_schema(&constraints),
                    one_value_parameters(&kept),
                    "{label}: the kept grammar must carry v's own schema"
                );
                for (emitted, expected) in &reads {
                    let frame =
                        call_frame(&spec, "f", &json!({"v": wire_value_for(&spec, emitted)}));
                    assert!(
                        drives(&constraints, &frame),
                        "{label}: the kept grammar must admit {emitted:?}"
                    );
                    assert_eq!(
                        one_call(&spec, &constraints, &frame),
                        ("f".to_string(), json!({"v": expected.clone()})),
                        "{label}: {emitted:?} must read as {expected}"
                    );
                }
            }
        }
    }

    /// The compiler's verdict on `parameters` exactly as the tool declared
    /// them: the raw fold's grammar, with neither the planner nor a drop
    /// between the schema and the converter.
    fn as_declared(spec: &FormatSpec, parameters: &Value) -> Result<(), String> {
        let request = ResolvedRequest {
            tool_choice: ToolChoiceMode::Auto,
            reasoning: resolve_reasoning(spec, ReasoningIntent::Off, &certified_prompt())
                .expect("the reasoning resolves"),
            allow_multiple: true,
            parse_tool_calls: true,
            unconstrained_calls: false,
            tools: vec![ToolSchema {
                name: "f".to_string(),
                parameters: Some(parameters.clone()),
            }],
            response_schema: None,
        };
        let payload = grammar_for(spec, &request).map_err(|error| format!("fold: {error:?}"))?;
        compile(&payload).map(|_| ())
    }

    /// The locations the dropped-constraint reports give `keyword` on the
    /// tool: `""` is the parameters object itself, `v` the property whose
    /// schema held the keyword, the way `unenforceable` names its positions.
    fn dropped_locations(constraints: &Constraints, keyword: &str) -> Vec<String> {
        constraints
            .dropped
            .iter()
            .filter(|dropped| dropped.tool == "f" && dropped.keyword == keyword)
            .map(|dropped| dropped.parameter.clone())
            .collect()
    }

    /// One B1 keyword: the schema as declared, the converter's exact refusal
    /// of it, where it sat, and a frame that satisfies the constraint it
    /// spells.
    struct B1Case {
        what: &'static str,
        keyword: &'static str,
        message: &'static str,
        parameters: Value,
        location: &'static str,
        frame: Value,
        read: Value,
    }

    fn b1_cases(spec: &FormatSpec) -> Vec<B1Case> {
        let root_object = json!({"type": "object", "properties": {"a": {"type": "string"}}});
        let object_value = json!({"type": "object", "properties": {"x": {"type": "string"}}});
        let typed_array = json!({"type": "array", "items": {"type": "string"}});
        let mut root_not = root_object.clone();
        root_not["not"] = json!({"required": ["a"]});
        let mut root_dynamic_ref = root_object.clone();
        root_dynamic_ref["$dynamicRef"] = json!("#");
        let mut root_recursive_ref = root_object.clone();
        root_recursive_ref["$recursiveRef"] = json!("#");
        let mut root_dependent_required = root_object.clone();
        root_dependent_required["dependentRequired"] = json!({"a": ["b"]});
        let mut root_dependent_schemas = root_object.clone();
        root_dependent_schemas["dependentSchemas"] = json!({"a": {"required": ["b"]}});
        let mut root_dependencies = root_object.clone();
        root_dependencies["dependencies"] = json!({"a": ["b"]});
        let mut root_if_then = root_object.clone();
        root_if_then["if"] = json!({"required": ["a"]});
        root_if_then["then"] = json!({"required": ["b"]});
        let mut nested_not = object_value.clone();
        nested_not["not"] = json!({"required": ["x"]});
        let mut nested_dependent_required = object_value.clone();
        nested_dependent_required["dependentRequired"] = json!({"x": ["y"]});
        let mut nested_dependent_schemas = object_value.clone();
        nested_dependent_schemas["dependentSchemas"] = json!({"x": {"required": ["y"]}});
        let mut nested_dependencies = object_value.clone();
        nested_dependencies["dependencies"] = json!({"x": ["y"]});
        let mut nested_if_then = object_value.clone();
        nested_if_then["if"] = json!({"required": ["x"]});
        nested_if_then["then"] = json!({"required": ["y"]});
        let nested = |value: Value| json!({"type": "object", "properties": {"v": value}});
        vec![
            B1Case {
                what: "not at the tool root",
                keyword: "not",
                message: "unsupported schema keyword: not",
                parameters: root_not,
                location: "",
                frame: json!({"a": "x"}),
                read: json!({"a": "x"}),
            },
            B1Case {
                what: "$dynamicRef at the tool root",
                keyword: "$dynamicRef",
                message: "unsupported schema keyword: $dynamicRef",
                parameters: root_dynamic_ref,
                location: "",
                frame: json!({"a": "x"}),
                read: json!({"a": "x"}),
            },
            B1Case {
                what: "$recursiveRef at the tool root",
                keyword: "$recursiveRef",
                message: "unsupported schema keyword: $recursiveRef",
                parameters: root_recursive_ref,
                location: "",
                frame: json!({"a": "x"}),
                read: json!({"a": "x"}),
            },
            B1Case {
                what: "dependentRequired at the tool root",
                keyword: "dependentRequired",
                message: "unsupported schema keyword: dependentRequired",
                parameters: root_dependent_required,
                location: "",
                frame: json!({"a": "x"}),
                read: json!({"a": "x"}),
            },
            B1Case {
                what: "dependentSchemas at the tool root",
                keyword: "dependentSchemas",
                message: "unsupported schema keyword: dependentSchemas",
                parameters: root_dependent_schemas,
                location: "",
                frame: json!({"a": "x"}),
                read: json!({"a": "x"}),
            },
            B1Case {
                what: "dependencies at the tool root",
                keyword: "dependencies",
                message: "unsupported schema keyword: dependencies",
                parameters: root_dependencies,
                location: "",
                frame: json!({"a": "x"}),
                read: json!({"a": "x"}),
            },
            B1Case {
                what: "if+then at the tool root",
                keyword: "if",
                message: "unsupported schema keyword: if/then/else",
                parameters: root_if_then,
                location: "",
                frame: json!({"a": "x"}),
                read: json!({"a": "x"}),
            },
            B1Case {
                what: "not inside a property's schema",
                keyword: "not",
                message: "unsupported schema keyword: not",
                parameters: nested(nested_not),
                location: "v",
                frame: json!({"v": {}}),
                read: json!({"v": {}}),
            },
            B1Case {
                what: "$dynamicRef inside a property's schema",
                keyword: "$dynamicRef",
                message: "unsupported schema keyword: $dynamicRef",
                parameters: nested(json!({"$dynamicRef": "#"})),
                location: "v",
                frame: json!({"v": "x"}),
                read: json!({"v": "x"}),
            },
            B1Case {
                what: "$recursiveRef inside a property's schema",
                keyword: "$recursiveRef",
                message: "unsupported schema keyword: $recursiveRef",
                parameters: nested(json!({"$recursiveRef": "#"})),
                location: "v",
                frame: json!({"v": "x"}),
                read: json!({"v": "x"}),
            },
            B1Case {
                what: "dependentRequired inside a property's schema",
                keyword: "dependentRequired",
                message: "unsupported schema keyword: dependentRequired",
                parameters: nested(nested_dependent_required),
                location: "v",
                frame: json!({"v": {}}),
                read: json!({"v": {}}),
            },
            B1Case {
                what: "dependentSchemas inside a property's schema",
                keyword: "dependentSchemas",
                message: "unsupported schema keyword: dependentSchemas",
                parameters: nested(nested_dependent_schemas),
                location: "v",
                frame: json!({"v": {}}),
                read: json!({"v": {}}),
            },
            B1Case {
                what: "dependencies inside a property's schema",
                keyword: "dependencies",
                message: "unsupported schema keyword: dependencies",
                parameters: nested(nested_dependencies),
                location: "v",
                frame: json!({"v": {}}),
                read: json!({"v": {}}),
            },
            B1Case {
                what: "if+then inside a property's schema",
                keyword: "if",
                message: "unsupported schema keyword: if/then/else",
                parameters: nested(nested_if_then),
                location: "v",
                frame: json!({"v": {}}),
                read: json!({"v": {}}),
            },
            B1Case {
                what: "uniqueItems on a typed array property",
                keyword: "uniqueItems",
                message: "unsupported schema keyword: uniqueItems",
                parameters: nested({
                    let mut value = typed_array.clone();
                    value["uniqueItems"] = json!(true);
                    value
                }),
                location: "v",
                frame: json!({"v": wire_value_for(spec, r#"["a","b"]"#)}),
                read: json!({"v": ["a", "b"]}),
            },
            B1Case {
                what: "contains on a typed array property",
                keyword: "contains",
                message: "unsupported schema keyword: contains",
                parameters: nested({
                    let mut value = typed_array.clone();
                    value["contains"] = json!({"type": "string"});
                    value
                }),
                location: "v",
                frame: json!({"v": ["a"]}),
                read: json!({"v": ["a"]}),
            },
            B1Case {
                what: "minContains on a typed array property",
                keyword: "minContains",
                message: "unsupported schema keyword: minContains",
                parameters: nested({
                    let mut value = typed_array.clone();
                    value["minContains"] = json!(1);
                    value
                }),
                location: "v",
                frame: json!({"v": ["a"]}),
                read: json!({"v": ["a"]}),
            },
            B1Case {
                what: "maxContains on a typed array property",
                keyword: "maxContains",
                message: "unsupported schema keyword: maxContains",
                parameters: nested({
                    let mut value = typed_array.clone();
                    value["maxContains"] = json!(1);
                    value
                }),
                location: "v",
                frame: json!({"v": ["a"]}),
                read: json!({"v": ["a"]}),
            },
            B1Case {
                what: "format binary on a typed string node an array holds",
                keyword: "format",
                message: "unsupported string format: binary",
                parameters: nested(json!({
                    "type": "array",
                    "items": {"type": "string", "format": "binary"}
                })),
                location: "v",
                frame: json!({"v": ["ab"]}),
                read: json!({"v": ["ab"]}),
            },
            B1Case {
                what: "multipleOf on a typed integer property",
                keyword: "multipleOf",
                message: "unsupported schema keyword: multipleOf",
                parameters: nested(json!({"type": "integer", "multipleOf": 4})),
                location: "v",
                frame: json!({"v": 8}),
                read: json!({"v": 8}),
            },
            B1Case {
                // A type array is re-parsed per named kind with every
                // keyword, so each member's kind parser refuses what it
                // refuses; `multipleOf` `Parse` refuses on every node
                // before the dispatch, whatever the type names.
                what: "multipleOf on a number-or-null type array",
                keyword: "multipleOf",
                message: "unsupported schema keyword: multipleOf",
                parameters: nested(json!({"type": ["number", "null"], "multipleOf": 0.01})),
                location: "v",
                frame: json!({"v": 3}),
                read: json!({"v": 3}),
            },
            B1Case {
                what: "uniqueItems on an array-or-null type array",
                keyword: "uniqueItems",
                message: "unsupported schema keyword: uniqueItems",
                parameters: nested({
                    let mut value = json!({"type": ["array", "null"],
                        "items": {"type": "string"}});
                    value["uniqueItems"] = json!(true);
                    value
                }),
                location: "v",
                frame: json!({"v": wire_value_for(spec, r#"["a","b"]"#)}),
                read: json!({"v": ["a", "b"]}),
            },
            B1Case {
                what: "format binary on a string-or-null type array an array holds",
                keyword: "format",
                message: "unsupported string format: binary",
                parameters: nested(json!({
                    "type": "array",
                    "items": {"type": ["string", "null"], "format": "binary"}
                })),
                location: "v",
                frame: json!({"v": ["ab"]}),
                read: json!({"v": ["ab"]}),
            },
            B1Case {
                what: "multipleOf on a typed string property",
                keyword: "multipleOf",
                message: "unsupported schema keyword: multipleOf",
                parameters: nested(json!({"type": "string", "multipleOf": 5})),
                location: "v",
                frame: json!({"v": "abc"}),
                read: json!({"v": "abc"}),
            },
            B1Case {
                // The converter parses a `propertyNames` subschema with a
                // default type of `string`, so an unsupported format there
                // is a string-node refusal.
                what: "format regex on a propertyNames subschema",
                keyword: "format",
                message: "unsupported string format: regex",
                parameters: nested(json!({
                    "type": "object",
                    "propertyNames": {"format": "regex"},
                    "additionalProperties": {"type": "string"}
                })),
                location: "v.propertyNames",
                frame: json!({"v": spelled_json(spec, &json!({"k": "x"}))}),
                read: json!({"v": {"k": "x"}}),
            },
        ]
    }

    /// The shape zod emits for `z.string().datetime().nullable()`, as in
    /// Linear's MCP `save_issue` tool: refused as declared, and served with
    /// the `format` dropped and the `pattern` kept.
    #[test]
    fn a_nullable_date_time_with_a_pattern_is_served() {
        let parameters = json!({"type": "object", "properties": {"v": {"anyOf": [
            {
                "type": "string",
                "format": "date-time",
                "pattern": "^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}Z$"
            },
            {"type": "null"}
        ]}}});
        for (spec_name, spec) in specs() {
            let refusal = as_declared(&spec, &parameters)
                .expect_err("the converter must refuse the schema as declared");
            assert!(
                refusal.trim_end().ends_with(
                    r#""format" and "pattern" both constrain the string, and only one is enforced"#
                ),
                "{spec_name}: {refusal}"
            );
            let constraints = relaxed_plan(
                &spec,
                &tools_declaring("f", &parameters),
                ToolChoice::Required,
            )
            .unwrap_or_else(|error| panic!("{spec_name}: the plan must admit: {error}"));
            assert_eq!(
                dropped_locations(&constraints, "format").len(),
                1,
                "{spec_name}: a bare value's pass and the JSON sweep name the union arm differently"
            );
            assert!(
                dropped_locations(&constraints, "pattern").is_empty(),
                "{spec_name}"
            );
            session(&constraints)
                .unwrap_or_else(|error| panic!("{spec_name}: the grammar must compile: {error}"));
            let value = json!({"v": "2026-12-04T20:41:44Z"});
            assert!(
                drives(&constraints, &call_frame(&spec, "f", &value)),
                "{spec_name}: a date-time must drive the grammar"
            );
        }
    }

    /// A bare value cannot hold a `pattern` not anchored at both ends, so its
    /// pass drops the `pattern` and keeps the `format` beside it, which the
    /// later format-beside-pattern sweep then leaves alone.
    #[test]
    fn a_bare_value_keeps_its_format_when_its_pattern_goes() {
        let spec = qwen();
        let parameters = json!({"type": "object", "properties": {"v": {
            "type": "string", "format": "date-time", "pattern": "^2026"}}});
        let constraints = relaxed_plan(
            &spec,
            &tools_declaring("f", &parameters),
            ToolChoice::Required,
        )
        .unwrap_or_else(|error| panic!("the relaxed plan must admit: {error}"));
        assert_eq!(dropped_locations(&constraints, "pattern"), ["v"]);
        assert!(dropped_locations(&constraints, "format").is_empty());
        session(&constraints).unwrap_or_else(|error| panic!("the grammar must compile: {error}"));
    }

    /// B1, the ticket's mode 3 among it: a keyword the converter refuses on
    /// its own kind is dropped from the relaxed schema and reported where it
    /// sat, so the tool serves with a grammar that compiles. The object-level
    /// keywords sit at the tool root and inside a property's schema; the
    /// kind-gated ones sit where the `unenforceable` pass leaves them, an
    /// array's `items` holding a typed string.
    #[test]
    fn the_converter_refusals_b1_drops() {
        for (spec_name, spec) in specs() {
            for case in b1_cases(&spec) {
                let label = format!("{spec_name} {}", case.what);
                let refusal = match as_declared(&spec, &case.parameters) {
                    Ok(()) => panic!("{label}: (a) the converter must refuse it as declared"),
                    Err(refusal) => refusal,
                };
                assert!(
                    refusal.trim_end().ends_with(case.message),
                    "{label}: (a) the refusal must end with the converter's exact message: {refusal}"
                );
                let constraints = relaxed_plan(
                    &spec,
                    &tools_declaring("f", &case.parameters),
                    ToolChoice::Required,
                )
                .unwrap_or_else(|error| {
                    panic!("{label}: (b) the relaxed plan must admit: {error}")
                });
                let compiled: Result<(), String> = session(&constraints).map(|_| ());
                assert!(
                    compiled.is_ok(),
                    "{label}: (b) the relaxed payload must compile: {:?}",
                    compiled.err()
                );
                assert_eq!(
                    dropped_locations(&constraints, case.keyword),
                    vec![case.location.to_string()],
                    "{label}: (c) the drop must report {} where it sat",
                    case.keyword
                );
                let frame = call_frame(&spec, "f", &case.frame);
                assert!(
                    drives(&constraints, &frame),
                    "{label}: (d) the relaxed grammar must serve the valid frame"
                );
                assert_eq!(
                    one_call(&spec, &constraints, &frame),
                    ("f".to_string(), case.read.clone()),
                    "{label}: (d) the frame must read back typed"
                );
            }
        }
    }

    /// What the converter accepts though it spells a keyword B1 drops
    /// elsewhere, with that keyword.
    fn b1_accepted() -> Vec<(&'static str, &'static str, Value)> {
        vec![
            (
                "format on an explicitly integer node",
                "format",
                json!({"type": "object",
                    "properties": {"v": {"type": "integer", "format": "int32"}}}),
            ),
            (
                "uniqueItems on an explicitly string node",
                "uniqueItems",
                json!({"type": "object",
                    "properties": {"v": {"type": "string", "uniqueItems": true}}}),
            ),
            (
                "an unpaired if",
                "if",
                json!({"type": "object", "properties": {"v": {
                    "type": "object",
                    "properties": {"x": {"type": "string"}},
                    "if": {"required": ["x"]}
                }}}),
            ),
            (
                // The converter refuses `uniqueItems` only as literal `true`;
                // `false` is the default and a no-op it keeps.
                "uniqueItems false on a typed array property",
                "uniqueItems",
                json!({"type": "object",
                    "properties": {"v": {"type": "array",
                        "items": {"type": "string"}, "uniqueItems": false}}}),
            ),
            (
                // Walk rule 3: a `$defs` target no `$ref` reaches is never
                // built, so it is never rewritten or reported.
                "a $defs target nothing references",
                "multipleOf",
                json!({"type": "object",
                    "properties": {"a": {"type": "string"}},
                    "$defs": {"Q": {"type": "integer", "multipleOf": 4}}}),
            ),
            (
                // An unpaired `then` is no-constraint: the converter never
                // reads past it, so the `not` inside never reaches the
                // compiler and the schema compiles as declared (finding 4).
                "an unpaired then the converter never reads",
                "not",
                json!({"type": "object", "properties": {"v": {
                    "type": "string", "then": {"not": {"const": "x"}}}}}),
            ),
            (
                "an unpaired if the converter never reads",
                "not",
                json!({"type": "object", "properties": {"v": {
                    "type": "string", "if": {"not": {"const": "x"}}}}}),
            ),
            (
                // `ParseArray` never reads `additionalItems`, so the schema
                // compiles as declared and nothing inside it may be dropped
                // or reported.
                "additionalItems the converter never reads",
                "not",
                json!({"type": "object", "properties": {"v": {
                    "type": "array",
                    "prefixItems": [{"type": "string"}],
                    "additionalItems": {"not": {}}}}}),
            ),
        ]
    }

    /// B1's complement: what the converter accepts must come through the
    /// relaxed plan byte for byte, with nothing reported. `format` outside
    /// the supported list is refused on any node whose `type` names a
    /// string — a single name or a type-array member — and on a
    /// `propertyNames` subschema, so an explicitly integer node keeps it;
    /// an untyped node keeps it too, the converter's own inference refusing
    /// it as layer C's shape. `uniqueItems` is refused only on an explicitly
    /// array node, and `if` only paired with a `then` or `else`.
    #[test]
    fn b1_leaves_what_the_converter_accepts() {
        let accepted = b1_accepted();
        for (spec_name, spec) in specs() {
            for (what, keyword, parameters) in &accepted {
                let label = format!("{spec_name} {what}");
                let declared = as_declared(&spec, parameters);
                assert!(
                    declared.is_ok(),
                    "{label}: the converter must accept it as declared: {:?}",
                    declared.err()
                );
                let tools_json = tools_declaring("f", parameters);
                let strict = strict_plan(&spec, &tools_json, ToolChoice::Auto)
                    .unwrap_or_else(|error| panic!("{label}: the strict plan must admit: {error}"));
                let relaxed =
                    relaxed_plan(&spec, &tools_json, ToolChoice::Auto).unwrap_or_else(|error| {
                        panic!("{label}: the relaxed plan must admit: {error}")
                    });
                assert!(
                    relaxed.relaxed.is_empty(),
                    "{label}: a schema the strict plan reads is not a relaxation: {:?}",
                    relaxed.relaxed
                );
                assert!(
                    dropped_locations(&relaxed, keyword).is_empty(),
                    "{label}: {keyword} must not be reported dropped: {:?}",
                    relaxed.dropped
                );
                assert_eq!(
                    relaxed.payload.as_ref().unwrap().to_wire(),
                    strict.payload.as_ref().unwrap().to_wire(),
                    "{label}: the relaxed payload must stay byte for byte"
                );
            }

            // The converter refuses `format` on an untyped node too — its type
            // inference reads the keyword as naming a string — so an untyped
            // node is layer C's shape, not B1's: dropping a keyword there can
            // change the inferred type, which narrows. B1 must leave the node
            // alone: the relaxed payload stays identical to the strict one,
            // keyword and all, and nothing is reported.
            let untyped = json!({"type": "object",
                "properties": {"v": {"type": "array", "items": {"format": "binary"}}}});
            let tools_json = tools_declaring("f", &untyped);
            let strict = strict_plan(&spec, &tools_json, ToolChoice::Auto)
                .unwrap_or_else(|error| panic!("{spec_name}: the strict plan must admit: {error}"));
            let relaxed =
                relaxed_plan(&spec, &tools_json, ToolChoice::Auto).unwrap_or_else(|error| {
                    panic!("{spec_name}: the relaxed plan must admit: {error}")
                });
            assert!(
                relaxed.relaxed.is_empty(),
                "{spec_name}: an untyped node is not a relaxation: {:?}",
                relaxed.relaxed
            );
            assert!(
                dropped_locations(&relaxed, "format").is_empty(),
                "{spec_name}: the untyped node's format must not be reported dropped: {:?}",
                relaxed.dropped
            );
            assert_eq!(
                relaxed.payload.as_ref().unwrap().to_wire(),
                strict.payload.as_ref().unwrap().to_wire(),
                "{spec_name}: the relaxed payload must stay byte for byte"
            );
        }
    }

    /// Finding 5: a `$ref` target that IS the parameters object — a root
    /// `$ref`, or a root `allOf` member's — is named and walked the way
    /// `unenforceable` names and walks the tool: the target reached AS the
    /// tool gets the empty name and the root walk, so its properties report
    /// where they sat, not at the pointer path that reached them.
    #[test]
    fn a_ref_target_that_is_the_tool_is_named_and_walked_as_it() {
        let defs = json!({"P": {"type": "object", "properties": {
            "a": {"type": "string", "format": "email"},
            "b": {"type": "string", "format": "binary"}
        }}});
        let via_ref = json!({"$ref": "#/$defs/P", "$defs": defs});
        let via_all_of = json!({"allOf": [{"$ref": "#/$defs/P"}], "$defs": defs});
        for (spec_name, spec) in specs() {
            for (what, parameters) in [
                ("a root $ref", &via_ref),
                ("a root allOf member's $ref", &via_all_of),
            ] {
                let label = format!("{spec_name}, {what}");
                let refusal = match as_declared(&spec, parameters) {
                    Ok(()) => panic!("{label}: (a) the converter must refuse it as declared"),
                    Err(refusal) => refusal,
                };
                assert!(
                    refusal
                        .trim_end()
                        .ends_with("unsupported string format: binary"),
                    "{label}: (a) the refusal must end with the converter's exact message: {refusal}"
                );
                let constraints = relaxed_plan(
                    &spec,
                    &tools_declaring("f", parameters),
                    ToolChoice::Required,
                )
                .unwrap_or_else(|error| {
                    panic!("{label}: (b) the relaxed plan must admit: {error}")
                });
                let compiled: Result<(), String> = session(&constraints).map(|_| ());
                assert!(
                    compiled.is_ok(),
                    "{label}: (b) the relaxed payload must compile: {:?}",
                    compiled.err()
                );
                // B1's drop names the property the target declares, and the
                // unenforceable pass beside it names its own the same way.
                assert_eq!(
                    dropped_locations(&constraints, "format"),
                    vec!["b".to_string(), "a".to_string()],
                    "{label}: (c) both drops must name the tool's positions"
                );
                let frame = call_frame(&spec, "f", &json!({"a": "x@y.co", "b": "xy"}));
                assert!(
                    drives(&constraints, &frame),
                    "{label}: (d) the relaxed grammar must serve the frame"
                );
                assert_eq!(
                    one_call(&spec, &constraints, &frame),
                    ("f".to_string(), json!({"a": "x@y.co", "b": "xy"})),
                    "{label}: (d) the frame must read back"
                );
            }
        }
    }

    /// Finding 5's other half: a `oneOf` on a `$ref` target that is the tool
    /// is rule 6's to refuse, never B2's to rename — the converter builds the
    /// tool from the target, so its root union is the tool's own. Renaming it
    /// would have opened the tool with an `anyOf` cause for a schema that
    /// declared `oneOf`; left alone, the planner refuses the declared
    /// keyword and the tool opens with that.
    #[test]
    fn a_one_of_on_a_ref_target_that_is_the_tool_opens_with_the_one_of_cause() {
        let parameters = json!({
            "$ref": "#/$defs/P",
            "$defs": {"P": {"type": "object", "oneOf": [
                {"type": "object", "properties": {"a": {"type": "string"}}},
                {"type": "object", "properties": {"b": {"type": "integer"}}}
            ]}}
        });
        for (spec_name, spec) in specs() {
            let label = spec_name.to_string();
            let constraints = relaxed_plan(
                &spec,
                &tools_declaring("f", &parameters),
                ToolChoice::Required,
            )
            .unwrap_or_else(|error| panic!("{label}: the relaxed plan must admit: {error}"));
            assert_eq!(
                constraints.relaxed.len(),
                1,
                "{label}: {:?}",
                constraints.relaxed
            );
            let report = opened_report(&constraints, "f");
            assert_eq!(report.parameter, None, "{label}: {report:?}");
            assert!(
                is_opened_by(&report.relaxation, |cause| matches!(
                    cause,
                    OpenCause::Planner(SchemaPlanCause::UnsupportedKeyword("oneOf"))
                )),
                "{label}: the tool must open on the keyword it declared: {report:?}"
            );
            assert!(
                dropped_locations(&constraints, "oneOf").is_empty(),
                "{label}: a tool root's `oneOf` is never renamed: {:?}",
                constraints.dropped
            );
            assert_eq!(
                fold_schema(&constraints),
                json!({"type": "object", "properties": {
                    "a": {"type": ["string"]},
                    "b": {"type": ["integer"]}
                }}),
                "{label}: the fold must carry the synthesized schema"
            );
            let compiled: Result<(), String> = session(&constraints).map(|_| ());
            assert!(
                compiled.is_ok(),
                "{label}: the opened payload must compile: {:?}",
                compiled.err()
            );
            let frame = call_frame(&spec, "f", &json!({"a": "x"}));
            assert_eq!(
                one_call(&spec, &constraints, &frame),
                ("f".to_string(), json!({"a": "x"})),
                "{label}: the opened tool serves a declared name"
            );
        }
    }

    /// The converter's refusal for a `oneOf` whose branches it cannot prove
    /// pairwise disjoint (xgrammar.patch).
    const ONE_OF_NON_DISJOINT: &str =
        "unsupported schema keyword: oneOf with overlapping or non-provably-disjoint branches";

    /// The two `$ref` branches a pydantic discriminated union spells: the
    /// targets' required `kind` consts tell them apart.
    fn discriminated_defs() -> Value {
        json!({
            "A": {"type": "object",
                "properties": {"kind": {"const": "a"}, "x": {"type": "string"}},
                "required": ["kind"]},
            "B": {"type": "object",
                "properties": {"kind": {"const": "b"}, "y": {"type": "integer"}},
                "required": ["kind"]}
        })
    }

    /// A union of the two [`discriminated_defs`] branches under `keyword`,
    /// with `extra`'s keys beside it on the same node.
    fn ref_union(keyword: &str, extra: Value) -> Value {
        let mut node = json!({
            keyword: [{"$ref": "#/properties/v/$defs/A"}, {"$ref": "#/properties/v/$defs/B"}],
            "$defs": discriminated_defs()
        });
        for (key, value) in extra.as_object().expect("extras are an object") {
            node[key] = value.clone();
        }
        node
    }

    /// The JSON text the spec's own template writes for one container value:
    /// the Qwen grammar puts a space after every colon and comma, while
    /// MiMo's tight frame keeps both compact. A frame that spells a
    /// container any other way drives nothing under Qwen.
    fn spelled_json(spec: &FormatSpec, value: &Value) -> String {
        fn spell(value: &Value, colon: &str, comma: &str) -> String {
            match value {
                Value::Object(members) => {
                    let members: Vec<String> = members
                        .iter()
                        .map(|(key, value)| {
                            format!(
                                "{}{colon}{}",
                                serde_json::to_string(key).expect("a key serializes"),
                                spell(value, colon, comma)
                            )
                        })
                        .collect();
                    format!("{{{}}}", members.join(comma))
                }
                Value::Array(items) => {
                    let items: Vec<String> =
                        items.iter().map(|item| spell(item, colon, comma)).collect();
                    format!("[{}]", items.join(comma))
                }
                Value::String(text) => serde_json::to_string(text).expect("a string serializes"),
                other => other.to_string(),
            }
        }
        if spec.json_whitespace() == formatspec::JsonWhitespace::Spaced {
            spell(value, ": ", ", ")
        } else {
            spell(value, ":", ",")
        }
    }

    /// The argument value a round-trip frame carries for `emitted`: a
    /// container is spelled the way the spec's own grammar writes it, while
    /// a declared string's value is its raw text.
    fn b2_frame_value(spec: &FormatSpec, emitted: &Value) -> Value {
        match emitted {
            Value::Object(_) | Value::Array(_) => Value::String(spelled_json(spec, emitted)),
            _ => emitted.clone(),
        }
    }

    /// What layer B owes one of the round-2 `oneOf` shapes.
    enum B2Expect {
        /// B2 renames the `oneOf` to `anyOf`, the renamed schema compiles,
        /// and `emitted` round-trips through the renamed grammar as `read`.
        Renames { emitted: Value, read: Value },
        /// The schema reaches the fold byte for byte as declared, whether
        /// because the converter already accepts it, or because the rename
        /// would only trade one refusal for another. `renamed_refusal` pins
        /// the converter's own message for the latter.
        Leaves {
            renamed_refusal: Option<&'static str>,
        },
        /// The converter refuses the schema as declared but compiles the
        /// renamed form, because it distributes the renamed union with an
        /// `allOf` member's (AGENT-914). B2's check does not model that
        /// distribution, so it still declines the rename: the tool keeps the
        /// declared refusal and the open-tools retry, as before the converter
        /// learned to distribute.
        LeavesThoughRenamedCompiles,
        /// The rename alone keeps refusing with `renamed_refusal`, because
        /// the union's base cannot fold into the branches as declared; the
        /// union base fold folds it first, so the relaxed plan compiles and
        /// `emitted` round-trips as `read`.
        FoldsBase {
            renamed_refusal: &'static str,
            emitted: Value,
            read: Value,
        },
    }

    /// One round-2 `oneOf` shape, nested under `v` per walk rule 6: B2 never
    /// fires at the tool root.
    struct B2Case {
        what: &'static str,
        /// `v`'s schema exactly as the tool declared it.
        declared: Value,
        /// The same node after layer B's rewrites: the `oneOf` renamed to
        /// `anyOf`, plus the pydantic sibling `discriminator` B4 drops.
        rewritten: Value,
        expect: B2Expect,
    }

    fn b2_cases() -> Vec<B2Case> {
        vec![
            B2Case {
                what: "a pydantic discriminated union",
                declared: ref_union("oneOf", json!({"discriminator": {"propertyName": "kind"}})),
                rewritten: ref_union("anyOf", json!({})),
                expect: B2Expect::Renames {
                    emitted: json!({"kind": "a", "x": "hi"}),
                    read: json!({"v": {"kind": "a", "x": "hi"}}),
                },
            },
            B2Case {
                // The union base-fold simulation must refuse the rename: the
                // fold would pair each branch's `$ref` with the base `type`.
                what: "$ref branches beside a base type",
                declared: ref_union("oneOf", json!({"type": "object"})),
                rewritten: ref_union("anyOf", json!({"type": "object"})),
                expect: B2Expect::FoldsBase {
                    renamed_refusal: "anyOf combines \"$ref\" with \"type\" from another side",
                    emitted: json!({"kind": "b", "y": 2}),
                    read: json!({"v": {"kind": "b", "y": 2}}),
                },
            },
            B2Case {
                // The fold would flatten a closed base under branches that
                // declare names it does not list, which the boundary check
                // refuses.
                what: "a closed base over branches declaring names",
                declared: json!({"type": "object", "additionalProperties": false,
                    "oneOf": [{"properties": {"a": {"type": "string"}}},
                              {"properties": {"b": {"type": "string"}}}]}),
                rewritten: json!({"type": "object", "additionalProperties": false,
                    "anyOf": [{"properties": {"a": {"type": "string"}}},
                              {"properties": {"b": {"type": "string"}}}]}),
                expect: B2Expect::FoldsBase {
                    renamed_refusal: "anyOf forbids unlisted properties on one side while \
                                      another declares \"a\"",
                    emitted: json!({"a": "x"}),
                    read: json!({"v": {"a": "x"}}),
                },
            },
            B2Case {
                what: "bare $ref branches",
                declared: ref_union("oneOf", json!({})),
                rewritten: ref_union("anyOf", json!({})),
                expect: B2Expect::Renames {
                    emitted: json!({"kind": "b", "y": 2}),
                    read: json!({"v": {"kind": "b", "y": 2}}),
                },
            },
            B2Case {
                what: "a base with only a description",
                declared: json!({"description": "d", "oneOf": [{"type": "object"}, {"type": "object"}]}),
                rewritten: json!({"description": "d", "anyOf": [{"type": "object"}, {"type": "object"}]}),
                expect: B2Expect::Renames {
                    emitted: json!({}),
                    read: json!({"v": {}}),
                },
            },
            B2Case {
                what: "object/object branches",
                declared: json!({"oneOf": [{"type": "object"}, {"type": "object"}]}),
                rewritten: json!({"anyOf": [{"type": "object"}, {"type": "object"}]}),
                expect: B2Expect::Renames {
                    emitted: json!({}),
                    read: json!({"v": {}}),
                },
            },
            B2Case {
                what: "string/string branches with maxLength",
                declared: json!({"oneOf": [{"type": "string"}, {"type": "string", "maxLength": 3}]}),
                rewritten: json!({"anyOf": [{"type": "string"}, {"type": "string", "maxLength": 3}]}),
                expect: B2Expect::Renames {
                    emitted: json!("abc"),
                    read: json!({"v": "abc"}),
                },
            },
            B2Case {
                // Round 1's A8 trap: a cheap type-only disjointness test
                // calls these branches disjoint and leaves the refusal in
                // place; the converter's own proof refuses to see through a
                // branch's applicator, so the port must too.
                what: "a branch holding its own anyOf",
                declared: json!({"oneOf": [{"type": "string",
                    "anyOf": [{"maxLength": 3}, {"minLength": 5}]},
                    {"type": "integer"}]}),
                rewritten: json!({"anyOf": [{"type": "string",
                    "anyOf": [{"maxLength": 3}, {"minLength": 5}]},
                    {"type": "integer"}]}),
                expect: B2Expect::Renames {
                    emitted: json!("abc"),
                    read: json!({"v": "abc"}),
                },
            },
            B2Case {
                // The flatten-group `anyOf` collision: after the rename the
                // object's own `anyOf` and its `allOf` member's meet, which the
                // converter now distributes into one union (AGENT-914). B2's
                // check still reads the pair as a collision and declines.
                what: "an unprovable oneOf beside allOf[anyOf]",
                declared: json!({"allOf": [{"anyOf": [{"minimum": 0}, {"maxLength": 3}]}],
                    "oneOf": [{"type": "string"}, {"type": "string", "maxLength": 3}]}),
                rewritten: json!({"allOf": [{"anyOf": [{"minimum": 0}, {"maxLength": 3}]}],
                    "anyOf": [{"type": "string"}, {"type": "string", "maxLength": 3}]}),
                expect: B2Expect::LeavesThoughRenamedCompiles,
            },
            B2Case {
                // The same collision one level down: the member's renamed
                // `anyOf` meets the enclosing object's own in the enclosing
                // group's merge, which a check rooted at the renamed node
                // alone cannot see. The converter now distributes the two
                // unions (AGENT-914), so the renamed form compiles, but B2's
                // check still reads a collision and declines; the declared
                // `oneOf` keeps its refusal and the open-tools retry.
                what: "an unprovable oneOf inside allOf beside anyOf",
                declared: json!({"anyOf": [{"minimum": 0}, {"maxLength": 3}],
                    "allOf": [{"oneOf": [{"type": "string"}, {"type": "string", "maxLength": 3}]}]}),
                rewritten: json!({"anyOf": [{"minimum": 0}, {"maxLength": 3}],
                    "allOf": [{"anyOf": [{"type": "string"}, {"type": "string", "maxLength": 3}]}]}),
                expect: B2Expect::LeavesThoughRenamedCompiles,
            },
            B2Case {
                // The same collision reached through a `$defs` target: the
                // member inlines the target, so the target's renamed `anyOf`
                // joins the enclosing group's merge and meets the object's
                // own there. The converter refuses the schema as declared
                // too, through the folded branch, so the rename would only
                // trade one refusal for another.
                what: "an unprovable oneOf on a $defs target an allOf member inlines",
                declared: json!({"anyOf": [{"minimum": 0}, {"maxLength": 3}],
                    "allOf": [{"$ref": "#/properties/v/$defs/T"}],
                    "$defs": {"T": {"oneOf": [{"type": "string"},
                                             {"type": "string", "maxLength": 3}]}}}),
                rewritten: json!({"anyOf": [{"minimum": 0}, {"maxLength": 3}],
                    "allOf": [{"$ref": "#/properties/v/$defs/T"}],
                    "$defs": {"T": {"anyOf": [{"type": "string"},
                                              {"type": "string", "maxLength": 3}]}}}),
                expect: B2Expect::Leaves {
                    renamed_refusal: Some("allOf members set conflicting \"anyOf\""),
                },
            },
            B2Case {
                // The union base-fold on the merged group: the converter
                // merges the `allOf` — inlining `Base` — before it dispatches
                // the union, so the folded branches meet `Base`'s
                // `properties` in the merged base. The converter refuses the
                // schema as declared too — the branches are not provably
                // disjoint — so the rename would only trade the `oneOf`
                // refusal for the both-set one.
                what: "an unprovable oneOf whose branches meet the merged base's properties",
                declared: json!({"allOf": [{"$ref": "#/properties/v/$defs/Base"}],
                    "oneOf": [{"properties": {"t": {"const": "a"}}},
                              {"properties": {"t": {"const": "b"}}}],
                    "$defs": {"Base": {"properties": {"t": {"type": "string"}}}}}),
                rewritten: json!({"allOf": [{"$ref": "#/properties/v/$defs/Base"}],
                    "anyOf": [{"properties": {"t": {"const": "a"}}},
                              {"properties": {"t": {"const": "b"}}}],
                    "$defs": {"Base": {"properties": {"t": {"type": "string"}}}}}),
                expect: B2Expect::Leaves {
                    renamed_refusal: Some("anyOf branch and base schema both set \"properties\""),
                },
            },
            B2Case {
                // The converter proves these branches disjoint and lowers
                // the `oneOf` exactly as an `anyOf`, so the schema compiles
                // as declared and B2 must not touch it.
                what: "a type-array union the converter proves disjoint",
                declared: json!({"oneOf": [{"type": "integer"}, {"type": ["string", "null"]}]}),
                rewritten: json!({"anyOf": [{"type": "integer"}, {"type": ["string", "null"]}]}),
                expect: B2Expect::Leaves {
                    renamed_refusal: None,
                },
            },
            B2Case {
                // The converter proves these branches disjoint because its
                // picojson re-serialization spells the float-written bound as
                // the int64 1, which the `const` satisfies; the port reads the
                // bound the same way, so the schema compiles as declared and
                // B2 must not touch it.
                what: "a const branch bounded by a float-written minLength",
                declared: json!({"oneOf": [{"const": "x", "minLength": 1.0}, {"type": "integer"}]}),
                rewritten: json!({"anyOf": [{"const": "x", "minLength": 1.0}, {"type": "integer"}]}),
                expect: B2Expect::Leaves {
                    renamed_refusal: None,
                },
            },
            B2Case {
                // The rename writes `anyOf` over a key one object cannot
                // spell twice: a sibling `anyOf` would be silently deleted,
                // its constraint gone while only `oneOf` is reported. The
                // converter dispatches `anyOf` ahead of `oneOf` and refuses
                // the declared form through the fold (the sibling `anyOf`
                // stays a base key, and the `oneOf` inside each folded
                // branch still cannot be proven disjoint), so the node is
                // left exactly as declared for the layers below B.
                what: "a oneOf beside a sibling anyOf",
                declared: json!({"type": "object",
                    "properties": {"a": {"type": "string"}, "b": {"type": "string"},
                                   "x": {"type": "string"}, "y": {"type": "string"}},
                    "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
                    "oneOf": [{"required": ["x"]}, {"required": ["y"]}]}),
                rewritten: json!({"type": "object",
                    "properties": {"a": {"type": "string"}, "b": {"type": "string"},
                                   "x": {"type": "string"}, "y": {"type": "string"}},
                    "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
                    "oneOf": [{"required": ["x"]}, {"required": ["y"]}]}),
                expect: B2Expect::Leaves {
                    renamed_refusal: Some(ONE_OF_NON_DISJOINT),
                },
            },
        ]
    }

    /// B2 at a nested position, on the round-2 table: the walk renames a
    /// `oneOf` the converter cannot prove pairwise disjoint — only when the
    /// renamed form then compiles, which the union base-fold simulation
    /// decides — and reports the rename where it sat. Every other shape
    /// reaches the fold byte for byte as declared, whether because the
    /// converter already accepts it or because the rename would only trade
    /// one refusal for another; no shape that compiles as declared may stop
    /// compiling.
    #[test]
    fn b2_renames_only_what_then_compiles() {
        for (spec_name, spec) in specs() {
            for case in b2_cases() {
                let label = format!("{spec_name} {}", case.what);
                let declared = one_value_parameters(&case.declared);
                // (a) The two converter verdicts that decide the class: the
                // schema as declared, and the renamed form B2 would produce.
                let declared_verdict = as_declared(&spec, &declared);
                let renamed_verdict = as_declared(&spec, &one_value_parameters(&case.rewritten));
                match &case.expect {
                    B2Expect::Renames { .. } => {
                        let refusal = declared_verdict
                            .expect_err(&format!("{label}: (a) the converter must refuse it"));
                        assert!(
                            refusal.trim_end().ends_with(ONE_OF_NON_DISJOINT),
                            "{label}: (a) the refusal must be the oneOf one: {refusal}"
                        );
                        renamed_verdict.unwrap_or_else(|error| {
                            panic!("{label}: (a) the renamed form must compile: {error}")
                        });
                    }
                    B2Expect::FoldsBase {
                        renamed_refusal, ..
                    } => {
                        let declared = declared_verdict
                            .expect_err(&format!("{label}: (a) the converter must refuse it"));
                        assert!(
                            declared.trim_end().ends_with(ONE_OF_NON_DISJOINT),
                            "{label}: (a) the refusal must be the oneOf one: {declared}"
                        );
                        let renamed = renamed_verdict.expect_err(&format!(
                            "{label}: (a) the rename alone must keep refusing"
                        ));
                        assert!(
                            renamed.trim_end().ends_with(renamed_refusal),
                            "{label}: (a) the renamed form must refuse with \
                             {renamed_refusal:?}: {renamed}"
                        );
                    }
                    B2Expect::Leaves { renamed_refusal } => {
                        match (declared_verdict, renamed_verdict) {
                            (Ok(()), Ok(())) => assert!(
                                renamed_refusal.is_none(),
                                "{label}: (a) a shape that admits as declared must not be renamed"
                            ),
                            (Err(declared), Err(renamed)) => {
                                let expected = renamed_refusal.unwrap_or_else(|| {
                                    panic!("{label}: (a) the class must pin its refusal")
                                });
                                assert!(
                                    declared.trim_end().ends_with(ONE_OF_NON_DISJOINT),
                                    "{label}: (a) the refusal must be the oneOf one: {declared}"
                                );
                                assert!(
                                    renamed.trim_end().ends_with(expected),
                                    "{label}: (a) the renamed form must keep refusing with \
                                     {expected:?}: {renamed}"
                                );
                            }
                            other => {
                                panic!("{label}: (a) the shape's class must be honest: {other:?}")
                            }
                        }
                    }
                    B2Expect::LeavesThoughRenamedCompiles => {
                        let refusal = declared_verdict
                            .expect_err(&format!("{label}: (a) the converter must refuse it"));
                        assert!(
                            refusal.trim_end().ends_with(ONE_OF_NON_DISJOINT),
                            "{label}: (a) the refusal must be the oneOf one: {refusal}"
                        );
                        renamed_verdict.unwrap_or_else(|error| {
                            panic!("{label}: (a) the renamed form must compile: {error}")
                        });
                    }
                }
                match &case.expect {
                    B2Expect::Renames { emitted, read } => {
                        let tools = tools_declaring("f", &declared);
                        let constraints = relaxed_plan(&spec, &tools, ToolChoice::Required)
                            .unwrap_or_else(|error| {
                                panic!("{label}: (b) the relaxed plan must admit: {error}")
                            });
                        let compiled: Result<(), String> = session(&constraints).map(|_| ());
                        assert!(
                            compiled.is_ok(),
                            "{label}: (b) the renamed payload must compile: {:?}",
                            compiled.err()
                        );
                        assert_eq!(
                            dropped_locations(&constraints, "oneOf"),
                            vec!["v".to_string()],
                            "{label}: (c) the rename must be reported where it sat"
                        );
                        if case.declared.get("discriminator").is_some() {
                            assert_eq!(
                                dropped_locations(&constraints, "discriminator"),
                                vec!["v".to_string()],
                                "{label}: (c) the pydantic sibling must be dropped and reported"
                            );
                        }
                        let frame =
                            call_frame(&spec, "f", &json!({"v": b2_frame_value(&spec, emitted)}));
                        assert!(
                            drives(&constraints, &frame),
                            "{label}: (d) the renamed grammar must serve the valid frame"
                        );
                        assert_eq!(
                            one_call(&spec, &constraints, &frame),
                            ("f".to_string(), read.clone()),
                            "{label}: (d) the frame must read back typed"
                        );
                    }
                    B2Expect::FoldsBase { emitted, read, .. } => {
                        let tools = tools_declaring("f", &declared);
                        let constraints = relaxed_plan(&spec, &tools, ToolChoice::Required)
                            .unwrap_or_else(|error| {
                                panic!("{label}: (b) the relaxed plan must admit: {error}")
                            });
                        let compiled: Result<(), String> = session(&constraints).map(|_| ());
                        assert!(
                            compiled.is_ok(),
                            "{label}: (b) the folded payload must compile: {:?}",
                            compiled.err()
                        );
                        let located = dropped_locations(&constraints, "oneOf");
                        assert!(
                            !located.is_empty() && located.iter().all(|at| at == "v"),
                            "{label}: (c) the fold must be reported where it sat: {located:?}"
                        );
                        let frame =
                            call_frame(&spec, "f", &json!({"v": b2_frame_value(&spec, emitted)}));
                        assert!(
                            drives(&constraints, &frame),
                            "{label}: (d) the folded grammar must serve the valid frame"
                        );
                        assert_eq!(
                            one_call(&spec, &constraints, &frame),
                            ("f".to_string(), read.clone()),
                            "{label}: (d) the frame must read back typed"
                        );
                    }
                    B2Expect::Leaves { .. } | B2Expect::LeavesThoughRenamedCompiles => {
                        let renamed_refusal = match &case.expect {
                            B2Expect::Leaves { renamed_refusal } => *renamed_refusal,
                            _ => Some(ONE_OF_NON_DISJOINT),
                        };
                        let tools = tools_declaring("f", &declared);
                        let strict =
                            strict_plan(&spec, &tools, ToolChoice::Auto).unwrap_or_else(|error| {
                                panic!("{label}: the strict plan must admit: {error}")
                            });
                        let relaxed =
                            relaxed_plan(&spec, &tools, ToolChoice::Auto).unwrap_or_else(|error| {
                                panic!("{label}: the relaxed plan must admit: {error}")
                            });
                        assert!(
                            dropped_locations(&relaxed, "oneOf").is_empty(),
                            "{label}: a shape the rename does not fix must carry no report: {:?}",
                            relaxed.dropped
                        );
                        assert_eq!(
                            relaxed.payload.as_ref().unwrap().to_wire(),
                            strict.payload.as_ref().unwrap().to_wire(),
                            "{label}: the relaxed payload must stay byte for byte"
                        );
                        if renamed_refusal.is_some() {
                            // The converter refuses the declared form too, so
                            // leaving the schema as it stands is no loss the
                            // planner can fix: the engine keeps refusing the
                            // carried payload with the same verdict, and the
                            // tool is served by the open-tools retry exactly
                            // as it was before the rename was declined.
                            let compiled: Result<(), String> = session(&relaxed).map(|_| ());
                            let error = compiled.expect_err(&format!(
                                "{label}: the engine must keep refusing the declared form"
                            ));
                            assert!(
                                error.trim_end().ends_with(ONE_OF_NON_DISJOINT),
                                "{label}: the refusal must stay the converter's own: {error}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// B4: a `discriminator` is an OpenAPI annotation with no JSON Schema
    /// validation semantics, but the converter does not count it
    /// no-constraint, so a pydantic discriminated union refuses beside it.
    /// Dropping it changes no language, and together with B2's rename of the
    /// union the tool serves: the declared form refuses as a `oneOf` the
    /// converter cannot prove disjoint, the drop plus the rename compiles,
    /// and one branch's instance round-trips.
    #[test]
    fn b4_drops_discriminator_and_the_union_compiles() {
        for (spec_name, spec) in specs() {
            let label = spec_name.to_string();
            let declared = ref_union("oneOf", json!({"discriminator": {"propertyName": "kind"}}));
            let parameters = one_value_parameters(&declared);
            let refusal = as_declared(&spec, &parameters).expect_err(&format!(
                "{label}: (a) the converter must refuse the pydantic union as declared"
            ));
            assert!(
                refusal.trim_end().ends_with(ONE_OF_NON_DISJOINT),
                "{label}: (a) the refusal must be the oneOf one, so B2's rename is \
                 what the union needs beside the drop: {refusal}"
            );
            let constraints = relaxed_plan(
                &spec,
                &tools_declaring("f", &parameters),
                ToolChoice::Required,
            )
            .unwrap_or_else(|error| panic!("{label}: (b) the relaxed plan must admit: {error}"));
            let compiled: Result<(), String> = session(&constraints).map(|_| ());
            assert!(
                compiled.is_ok(),
                "{label}: (b) the payload with the drop and the rename must compile: {:?}",
                compiled.err()
            );
            let drops: Vec<_> = constraints
                .dropped
                .iter()
                .filter(|dropped| dropped.tool == "f" && dropped.keyword == "discriminator")
                .collect();
            assert_eq!(
                drops.len(),
                1,
                "{label}: (c) the discriminator must be reported dropped: {:?}",
                constraints.dropped
            );
            assert_eq!(
                drops[0].parameter, "v",
                "{label}: (c) the drop must name where the discriminator sat"
            );
            assert!(
                drops[0].reason.contains("unchanged"),
                "{label}: (c) the reason must say the language is unchanged: {}",
                drops[0].reason
            );
            assert_eq!(
                dropped_locations(&constraints, "oneOf"),
                vec!["v".to_string()],
                "{label}: (b) needs B2's rename beside the drop: {:?}",
                constraints.dropped
            );
            let emitted = json!({"kind": "a", "x": "hi"});
            let frame = call_frame(&spec, "f", &json!({"v": b2_frame_value(&spec, &emitted)}));
            assert!(
                drives(&constraints, &frame),
                "{label}: (d) the relaxed grammar must serve one branch's instance"
            );
            assert_eq!(
                one_call(&spec, &constraints, &frame),
                ("f".to_string(), json!({"v": emitted})),
                "{label}: (d) the branch instance must read back typed"
            );
        }
    }

    /// One `oneOf`-bearing shape for the port row: the node holding the
    /// union, nested under `v` the way the row-2 shapes sit, and the
    /// `oneOf` branches the converter runs its proof on — the node's own
    /// for most shapes, or the one inside an `allOf` member the fold
    /// reaches.
    struct B2PortCase {
        what: &'static str,
        node: Value,
        one_of: Value,
    }

    impl B2PortCase {
        /// A shape whose `oneOf` sits at the node's own level.
        fn carrying(what: &'static str, node: Value) -> Self {
            let one_of = node.get("oneOf").expect("the shape carries oneOf").clone();
            Self { what, node, one_of }
        }
    }

    /// The port row's table: the round-1 `exp_layer_b` and round-2
    /// `r2_b2_and_root_b1` shapes, with both verdict classes in it — unions
    /// the converter proves disjoint and lowers exactly as an `anyOf`, and
    /// unions it refuses as overlapping or non-provably-disjoint.
    fn b2_port_cases() -> Vec<B2PortCase> {
        let plain_defs = json!({
            "A": {"type": "object", "properties": {"a": {"type": "string"}}},
            "B": {"type": "object", "properties": {"b": {"type": "integer"}}}
        });
        vec![
            B2PortCase::carrying(
                "a pydantic discriminated union",
                ref_union("oneOf", json!({"discriminator": {"propertyName": "kind"}})),
            ),
            B2PortCase::carrying(
                "$ref branches beside a base type",
                ref_union("oneOf", json!({"type": "object"})),
            ),
            B2PortCase::carrying("bare $ref branches", ref_union("oneOf", json!({}))),
            B2PortCase::carrying(
                "a closed base over branches declaring names",
                json!({"type": "object", "additionalProperties": false,
                    "oneOf": [{"properties": {"a": {"type": "string"}}},
                              {"properties": {"b": {"type": "string"}}}]}),
            ),
            B2PortCase::carrying(
                "a base with only a description",
                json!({"description": "d", "oneOf": [{"type": "object"}, {"type": "object"}]}),
            ),
            B2PortCase::carrying(
                "object/object branches",
                json!({"oneOf": [{"type": "object"}, {"type": "object"}]}),
            ),
            B2PortCase::carrying(
                "string/string branches with maxLength",
                json!({"oneOf": [{"type": "string"}, {"type": "string", "maxLength": 3}]}),
            ),
            B2PortCase::carrying(
                "a base type over required branches",
                json!({"type": "object",
                    "oneOf": [{"type": "object", "required": ["a"]},
                              {"type": "object", "required": ["b"]}]}),
            ),
            B2PortCase::carrying(
                "base properties beside branch properties",
                json!({"type": "object", "properties": {"k": {"type": "string"}},
                    "oneOf": [{"properties": {"a": {"type": "string"}}, "required": ["a"]},
                              {"properties": {"b": {"type": "string"}}, "required": ["b"]}]}),
            ),
            B2PortCase::carrying(
                "$ref branches over plainly-typed targets",
                json!({"oneOf": [{"$ref": "#/properties/v/$defs/A"}, {"$ref": "#/properties/v/$defs/B"}],
                    "$defs": plain_defs}),
            ),
            B2PortCase::carrying(
                "a provable type-array union beside allOf[anyOf]",
                json!({"allOf": [{"anyOf": [{"minimum": 0}, {"maxLength": 3}]}],
                    "oneOf": [{"type": "integer"}, {"type": ["string", "null"]}]}),
            ),
            B2PortCase::carrying(
                "a provable const-discriminated union beside allOf[anyOf]",
                json!({"allOf": [{"anyOf": [{"minProperties": 1}, {"maxProperties": 5}]}],
                    "oneOf": [{"type": "object", "required": ["k"], "properties": {"k": {"const": 1}}},
                              {"type": "object", "required": ["k"], "properties": {"k": {"const": 2}}}]}),
            ),
            {
                // The fold flattens the `allOf` member into the node, so the
                // converter runs its proof on the member's branches, not on a
                // top-level `oneOf`.
                let node = json!({"anyOf": [{"minimum": 0}, {"maxLength": 3}],
                    "allOf": [{"oneOf": [{"type": "integer"}, {"type": ["string", "null"]}]}]});
                let one_of = node["allOf"][0]["oneOf"].clone();
                B2PortCase {
                    what: "a provable type-array union inside allOf beside anyOf",
                    node,
                    one_of,
                }
            },
            B2PortCase::carrying(
                // Round 1's A8 trap again: the branches' declared types look
                // disjoint, but one carries an applicator, so the converter
                // refuses to treat its `type` as a ceiling.
                "a branch holding its own anyOf",
                json!({"oneOf": [{"type": "string",
                    "anyOf": [{"maxLength": 3}, {"minLength": 5}]},
                    {"type": "integer"}]}),
            ),
            B2PortCase::carrying(
                "an unprovable oneOf beside allOf[anyOf]",
                json!({"allOf": [{"anyOf": [{"minimum": 0}, {"maxLength": 3}]}],
                    "oneOf": [{"type": "string"}, {"type": "string", "maxLength": 3}]}),
            ),
            B2PortCase::carrying(
                "a provable type-array union",
                json!({"oneOf": [{"type": "integer"}, {"type": ["string", "null"]}]}),
            ),
            B2PortCase::carrying(
                // The bound the port holds as a float is the int64 the
                // converter's picojson `%.f` re-serialization spells, so the
                // port must read it the same way to prove disjoint what the
                // converter proves.
                "a const branch bounded by a float-written minLength",
                json!({"oneOf": [{"const": "x", "minLength": 1.0}, {"type": "integer"}]}),
            ),
            B2PortCase::carrying(
                // The sibling `anyOf` takes the dispatch ahead of the
                // `oneOf`, and the converter refuses the declared form
                // through the folded branch with the same non-disjoint
                // verdict the port gives the branches — the reason the
                // rename rule must instead stand down on the sibling's
                // account (finding 1).
                "a oneOf beside a sibling anyOf",
                json!({"type": "object",
                    "properties": {"a": {"type": "string"}, "b": {"type": "string"},
                                   "x": {"type": "string"}, "y": {"type": "string"}},
                    "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
                    "oneOf": [{"required": ["x"]}, {"required": ["y"]}]}),
            ),
            B2PortCase::carrying(
                // As above, with the `anyOf` branch holding its own `anyOf`:
                // the outer `oneOf` folds into that branch, then into its
                // inner branches, and the converter still gives its own
                // non-disjoint verdict, never a schema-depth refusal.
                "a oneOf beside an anyOf whose branch holds its own anyOf",
                json!({"type": "object",
                    "properties": {"a": {"type": "string"}, "x": {"type": "string"}},
                    "anyOf": [{"anyOf": [{"required": ["a"]}, {"type": "object"}]},
                              {"type": "object"}],
                    "oneOf": [{"required": ["x"]},
                              {"type": "object", "properties": {"y": {"type": "integer"}}}]}),
            ),
            B2PortCase::carrying(
                // A finite set the branch's own bound rules out is not one
                // the proof may lean on: "x" is shorter than the `minLength`
                // admits, so the values do not all satisfy the branch and
                // the converter refuses. A port that read the length bounds
                // as always met would prove these branches disjoint.
                "a const its own minLength rules out beside an integer",
                json!({"oneOf": [{"const": "x", "minLength": 5}, {"type": "integer"}]}),
            ),
            B2PortCase::carrying(
                // `integer` is inside `number`, so the two type sets cross
                // and one value satisfies both branches; a port that
                // compared type sets by name alone would prove what the
                // converter refuses.
                "an integer branch beside a number branch",
                json!({"oneOf": [{"type": "integer"}, {"type": "number"}]}),
            ),
            B2PortCase::carrying(
                // A finite set against a type set: the const's value matches
                // the other branch's `type`, so the branches overlap. A
                // port that never found a finite value inside a type set
                // would prove them disjoint.
                "a const beside the type its value matches",
                json!({"oneOf": [{"const": 5}, {"type": "integer"}]}),
            ),
            B2PortCase::carrying(
                // Two consts the converter's picojson stores as the same
                // int64 — `5.0` re-serializes as `5` — overlap whatever
                // their written form. A port comparing numbers by storage
                // tag or written form would miss the overlap and prove the
                // branches disjoint.
                "a const beside the same value written as a float",
                json!({"oneOf": [{"const": 5}, {"const": 5.0}]}),
            ),
            B2PortCase::carrying(
                // The strict-discriminator prover leans on a key every
                // branch lists in `required`: the second branch carries the
                // `kind` const but does not require `kind`, so a value may
                // omit it there and the proof may not count it — the
                // converter refuses the union as non-provably-disjoint.
                "a const discriminator one branch does not require",
                json!({"oneOf": [
                    {"type": "object", "required": ["kind"],
                     "properties": {"kind": {"const": "a"}}},
                    {"type": "object", "required": ["payload"],
                     "properties": {"kind": {"const": "b"},
                                    "payload": {"type": "string"}}}
                ]}),
            ),
        ]
    }

    /// The unprovable-`oneOf` rename's observation point:
    /// `one_of_provably_disjoint`, the port of the converter's `oneOf`
    /// disjointness proof the crate exposes through `formatspec::testing`.
    /// It ports `TryProvePairwiseDisjointOneOf` with `HasApplicatorKeyword`,
    /// taking the `oneOf` array and answering whether the converter proves
    /// the branches pairwise disjoint — in which case it lowers the `oneOf`
    /// exactly as an `anyOf` and the rename must leave the schema alone.
    /// The port's verdict must agree
    /// with the real converter on every shape here, both classes pinned by
    /// the converter's own compile of the declared schema: a shape the port
    /// proves is one the converter compiles as declared — a refusal other
    /// than the non-disjoint one is no proof — and a shape the port cannot
    /// prove is one the converter refuses with the non-disjoint message.
    #[test]
    fn b2_port_agrees_with_the_converter() {
        for (spec_name, spec) in specs() {
            for case in b2_port_cases() {
                let label = format!("{spec_name} {}", case.what);
                let declared = as_declared(&spec, &one_value_parameters(&case.node));
                let port = one_of_provably_disjoint(&case.one_of);
                match declared {
                    Ok(()) => assert!(
                        port,
                        "{label}: the converter compiles the declared schema, so the \
                         port must prove the branches disjoint"
                    ),
                    Err(refusal) => {
                        assert!(
                            !port,
                            "{label}: the port must not prove disjoint a union the \
                             converter refuses: {refusal}"
                        );
                        assert!(
                            refusal.contains(ONE_OF_NON_DISJOINT),
                            "{label}: a union the port cannot prove must be the oneOf \
                             refusal the converter gives: {refusal}"
                        );
                    }
                }
            }
        }
    }

    /// One B3 case: the `allOf` node exactly as the tool declared it under
    /// `v` (B3 never fires at the tool root), the converter's exact refusal
    /// of it, the folded `v` node the relaxed fold must carry — the filtered
    /// `enum`, the `type` the kept values share, and the no-constraint
    /// siblings that survive — and the values the folded grammar must serve
    /// and refuse.
    struct B3Case {
        what: &'static str,
        message: &'static str,
        declared: Value,
        folded: Value,
        /// (the emitted `v`, the arguments JSON it must read back as).
        serves: Vec<(Value, Value)>,
        /// Emitted `v` values the folded grammar must refuse.
        refuses: Vec<Value>,
    }

    fn b3_cases() -> Vec<B3Case> {
        vec![
            B3Case {
                what: "the ticket's mode 3 shape",
                message: "allOf combines \"enum\" with \"type\" from another side",
                declared: json!({"allOf": [
                    {"type": "string"},
                    {"enum": ["a", "b", 1]}
                ]}),
                folded: json!({"enum": ["a", "b"], "type": "string"}),
                serves: vec![
                    (json!("a"), json!({"v": "a"})),
                    (json!("b"), json!({"v": "b"})),
                ],
                refuses: vec![json!(1)],
            },
            B3Case {
                // The `pattern` sits inside the member, where the converter's
                // merge reads it as a constraint beside the other side's
                // `enum`; the filter absorbs it, so it is not reported.
                what: "a pattern beside the enum",
                message: "allOf combines \"enum\" with \"type\" from another side",
                declared: json!({"allOf": [
                    {"type": "string", "pattern": "^[a-z]$"},
                    {"enum": ["a", "b", 1]}
                ]}),
                folded: json!({"enum": ["a", "b"], "type": "string"}),
                serves: vec![
                    (json!("a"), json!({"v": "a"})),
                    (json!("b"), json!({"v": "b"})),
                ],
                refuses: vec![json!(1)],
            },
            B3Case {
                what: "a minimum beside an integer enum",
                message: "allOf combines \"enum\" with \"type\" from another side",
                declared: json!({"allOf": [
                    {"type": "integer", "minimum": 5},
                    {"enum": [3, 7]}
                ]}),
                folded: json!({"enum": [7], "type": "integer"}),
                serves: vec![(json!(7), json!({"v": 7}))],
                refuses: vec![json!(3)],
            },
            B3Case {
                // A bare local `$ref` member flattens into its target, so
                // the target's constraint is the other side; the `$defs` the
                // converter counts as no constraint must survive the fold.
                what: "a $ref member beside the enum",
                message: "allOf combines \"enum\" with \"type\" from another side",
                declared: json!({
                    "allOf": [
                        {"$ref": "#/properties/v/$defs/S"},
                        {"enum": ["a", "b", 1]}
                    ],
                    "$defs": {"S": {"type": "string"}}
                }),
                folded: json!({
                    "enum": ["a", "b"],
                    "type": "string",
                    "$defs": {"S": {"type": "string"}}
                }),
                serves: vec![
                    (json!("a"), json!({"v": "a"})),
                    (json!("b"), json!({"v": "b"})),
                ],
                refuses: vec![json!(1)],
            },
            B3Case {
                // Two sides carry the same `enum`, which the old rule stood
                // down on. The values come from the first such side — the
                // node's own half here — and every other side is judged
                // whole against them, which is the exact intersection; what
                // mixes is the `type` the inlined target adds, so the
                // converter refuses the schema as declared.
                what: "the same enum on the node and an inlined $ref target",
                message: "allOf combines \"enum\" with \"type\" from another side",
                declared: json!({
                    "enum": ["a", "b"],
                    "allOf": [{"$ref": "#/properties/v/$defs/Color"}],
                    "$defs": {"Color": {"enum": ["a", "b"], "type": "string"}}
                }),
                folded: json!({
                    "enum": ["a", "b"],
                    "type": "string",
                    "$defs": {"Color": {"enum": ["a", "b"], "type": "string"}}
                }),
                serves: vec![
                    (json!("a"), json!({"v": "a"})),
                    (json!("b"), json!({"v": "b"})),
                ],
                refuses: vec![json!(1)],
            },
            B3Case {
                // The sides spell different `enum`s, so the filter's
                // judgment of the other side whole is what keeps only the
                // intersection — not the fold's own arithmetic. The merge
                // refuses the differing pair as conflicting, which the fold
                // answers with that same intersection.
                what: "two enum sides differing beside a type",
                message: "allOf members set conflicting \"enum\"",
                declared: json!({"allOf": [
                    {"enum": ["a", "b"]},
                    {"enum": ["a", "c"], "type": "string"}
                ]}),
                folded: json!({"enum": ["a"], "type": "string"}),
                serves: vec![(json!("a"), json!({"v": "a"}))],
                refuses: vec![json!("b"), json!("c")],
            },
            B3Case {
                what: "a const beside a type",
                message: "allOf combines \"const\" with \"type\" from another side",
                declared: json!({"allOf": [
                    {"const": "a"},
                    {"type": "string"}
                ]}),
                folded: json!({"enum": ["a"], "type": "string"}),
                serves: vec![(json!("a"), json!({"v": "a"}))],
                refuses: vec![json!("b")],
            },
            B3Case {
                // A `true` member conjoins nothing and the converter's
                // flatten continues past it, so the members after it stay
                // visible to the fold's filter: with it, the same schema
                // must fold to the same `enum` as without it (finding 2).
                what: "a true member between the enum and its constraints",
                message: "allOf combines \"enum\" with \"type\" from another side",
                declared: json!({"allOf": [
                    {"enum": ["a", "bb", 1]},
                    {"type": "string"},
                    true,
                    {"maxLength": 1}
                ]}),
                folded: json!({"enum": ["a"], "type": "string"}),
                serves: vec![(json!("a"), json!({"v": "a"}))],
                refuses: vec![json!("bb"), json!(1)],
            },
            B3Case {
                what: "the same fold without the true member",
                message: "allOf combines \"enum\" with \"type\" from another side",
                declared: json!({"allOf": [
                    {"enum": ["a", "bb", 1]},
                    {"type": "string"},
                    {"maxLength": 1}
                ]}),
                folded: json!({"enum": ["a"], "type": "string"}),
                serves: vec![(json!("a"), json!({"v": "a"}))],
                refuses: vec![json!("bb"), json!(1)],
            },
            B3Case {
                // B1 drops the `not` inside the member before B3 runs, but
                // the fold replaces the member wholesale, so the filter
                // judges the member as declared: the `not` rules "b" out of
                // the fold, and its drop report describes a subtree the
                // fold deleted, so only the fold is reported.
                what: "a refused keyword inside the member the fold judges",
                message: "allOf combines \"enum\" with \"type\" from another side",
                declared: json!({"allOf": [
                    {"enum": ["a", "b", 1]},
                    {"type": "string", "not": {"const": "b"}}
                ]}),
                folded: json!({"enum": ["a"], "type": "string"}),
                serves: vec![(json!("a"), json!({"v": "a"}))],
                refuses: vec![json!("b"), json!(1)],
            },
            B3Case {
                // The enum's own side carries the length bound: the values
                // the fold takes come from that side, so its own siblings
                // judge them too — "bb" is longer than the bound admits and
                // must not survive a filter that read only the other sides.
                what: "the enum side's own length bound beside a type",
                message: "allOf combines \"enum\" with \"type\" from another side",
                declared: json!({"allOf": [
                    {"enum": ["a", "bb"], "maxLength": 1},
                    {"type": "string"}
                ]}),
                folded: json!({"enum": ["a"], "type": "string"}),
                serves: vec![(json!("a"), json!({"v": "a"}))],
                refuses: vec![json!("bb")],
            },
        ]
    }

    /// B3, the ticket's mode 3 among it: an `allOf` that flattens to an
    /// `enum`/`const` on one side and a constraint keyword on another is
    /// refused by the converter as declared, and the relaxed plan folds it —
    /// the `allOf` and every sibling the converter counts as a constraint
    /// replaced by the filtered `enum`, plus the `type` the kept values share
    /// — so the payload compiles, a valid value round-trips, and a value the
    /// filter dropped is refused.
    #[test]
    fn b3_folds_an_enum_beside_other_constraints() {
        for (spec_name, spec) in specs() {
            for case in b3_cases() {
                let label = format!("{spec_name} {}", case.what);
                let declared = one_value_parameters(&case.declared);
                let refusal = match as_declared(&spec, &declared) {
                    Ok(()) => panic!("{label}: (a) the converter must refuse it as declared"),
                    Err(refusal) => refusal,
                };
                assert!(
                    refusal.trim_end().ends_with(case.message),
                    "{label}: (a) the refusal must end with the converter's exact message: {refusal}"
                );
                let constraints = relaxed_plan(
                    &spec,
                    &tools_declaring("f", &declared),
                    ToolChoice::Required,
                )
                .unwrap_or_else(|error| {
                    panic!("{label}: (b) the relaxed plan must admit: {error}")
                });
                assert!(
                    constraints.relaxed.is_empty(),
                    "{label}: a folded tool is kept, not opened: {:?}",
                    constraints.relaxed
                );
                let compiled: Result<(), String> = session(&constraints).map(|_| ());
                assert!(
                    compiled.is_ok(),
                    "{label}: (b) the relaxed payload must compile: {:?}",
                    compiled.err()
                );
                assert_eq!(
                    fold_schema(&constraints),
                    one_value_parameters(&case.folded),
                    "{label}: the fold must carry the folded schema"
                );
                assert_eq!(
                    dropped_locations(&constraints, "allOf"),
                    vec!["v".to_string()],
                    "{label}: (c) the fold must be reported where it sat"
                );
                // The fold replaced the members wholesale and judged them as
                // declared, so a keyword B1 dropped inside one went with the
                // member: the fold is the tool's one report.
                assert_eq!(
                    constraints
                        .dropped
                        .iter()
                        .filter(|dropped| dropped.tool == "f")
                        .count(),
                    1,
                    "{label}: (c) the fold must be the only report: {:?}",
                    constraints.dropped
                );
                for (emitted, read) in &case.serves {
                    let frame = call_frame(&spec, "f", &json!({"v": emitted}));
                    assert!(
                        drives(&constraints, &frame),
                        "{label}: (d) the folded grammar must serve v={emitted}"
                    );
                    assert_eq!(
                        one_call(&spec, &constraints, &frame),
                        ("f".to_string(), read.clone()),
                        "{label}: (d) v={emitted} must read back typed"
                    );
                }
                for refused in &case.refuses {
                    assert!(
                        !drives(
                            &constraints,
                            &call_frame(&spec, "f", &json!({"v": refused}))
                        ),
                        "{label}: (d) the folded grammar must refuse v={refused}"
                    );
                }
            }
        }
    }

    /// What the empty filter leaves behind: the trigger fires, but every
    /// `enum` value is `Invalid` against the other side, so the schema is
    /// unsatisfiable and B3 must leave the `allOf` alone — unfolded and
    /// unreported. The residue falls to the layers below B, and the two
    /// shapes here land on different ones.
    enum B3LeaveExpect {
        /// The strict planner refuses the `allOf` itself — the two sides
        /// share no value kind — so relaxed opens the tool exactly as layer A
        /// did before the rule, and the payload compiles.
        Opens,
        /// The planner carries the `allOf`, so the fold splices it byte for
        /// byte as declared and the converter refuses it at the engine, with
        /// `refusal` pinning that message: the residue layer C serves.
        Carries { refusal: &'static str },
    }

    /// One empty-filter shape: an `allOf` that mixes `enum` with a
    /// constraint keyword and whose filter keeps no value.
    struct B3LeaveCase {
        what: &'static str,
        declared: Value,
        message: &'static str,
        expect: B3LeaveExpect,
    }

    fn b3_leave_cases() -> Vec<B3LeaveCase> {
        vec![
            B3LeaveCase {
                what: "an integer enum beside a string type",
                declared: json!({"allOf": [
                    {"type": "string"},
                    {"enum": [1, 2]}
                ]}),
                message: "allOf combines \"enum\" with \"type\" from another side",
                expect: B3LeaveExpect::Opens,
            },
            B3LeaveCase {
                // A bound the planner reads on the merged string arm, so the
                // allOf reaches the fold — where the hoist moves the bound
                // beside the `allOf` and the converter refuses the pair.
                what: "a length bound beside a string enum",
                declared: json!({"allOf": [
                    {"type": "string", "minLength": 5},
                    {"enum": ["a", "b"]}
                ]}),
                message: "allOf combines \"enum\" with \"type\" from another side",
                expect: B3LeaveExpect::Carries {
                    refusal: "allOf combines \"enum\" with \"minLength\" from another side",
                },
            },
        ]
    }

    /// B3's empty filter: the values the fold would have kept are exactly the
    /// ones the other members refuse, so the rewrite must not happen — no
    /// folded schema, no `DroppedConstraint`. What serves the tool instead is
    /// whichever layer the residue falls to: the planner's own refusal opens
    /// the tool, and a shape the planner carries reaches the converter and
    /// stays the orchestrator's layer C.
    #[test]
    fn b3_leaves_an_all_of_whose_enum_filter_empties() {
        for (spec_name, spec) in specs() {
            for case in b3_leave_cases() {
                let label = format!("{spec_name} {}", case.what);
                let declared = one_value_parameters(&case.declared);
                let refusal = match as_declared(&spec, &declared) {
                    Ok(()) => panic!("{label}: the converter must refuse it as declared"),
                    Err(refusal) => refusal,
                };
                assert!(
                    refusal.trim_end().ends_with(case.message),
                    "{label}: the refusal must end with the converter's exact message: {refusal}"
                );
                let tools = tools_declaring("f", &declared);
                let constraints =
                    relaxed_plan(&spec, &tools, ToolChoice::Required).unwrap_or_else(|error| {
                        panic!("{label}: the relaxed plan must admit: {error}")
                    });
                assert!(
                    dropped_locations(&constraints, "allOf").is_empty(),
                    "{label}: an empty filter must not be reported: {:?}",
                    constraints.dropped
                );
                let compiled: Result<(), String> = session(&constraints).map(|_| ());
                match case.expect {
                    B3LeaveExpect::Opens => {
                        assert!(
                            strict_plan(&spec, &tools, ToolChoice::Required).is_err(),
                            "{label}: the strict plan must refuse the sides' empty intersection"
                        );
                        let report = opened_report(&constraints, "f");
                        assert_eq!(report.parameter, None, "{label}: {report:?}");
                        assert!(
                            is_opened_by(&report.relaxation, |cause| matches!(
                                cause,
                                OpenCause::Planner(SchemaPlanCause::UnsupportedKeyword("allOf"))
                            )),
                            "{label}: the tool must open on the planner's own refusal: {report:?}"
                        );
                        assert!(
                            compiled.is_ok(),
                            "{label}: the opened payload must compile: {:?}",
                            compiled.err()
                        );
                    }
                    B3LeaveExpect::Carries { refusal } => {
                        let strict = strict_plan(&spec, &tools, ToolChoice::Required)
                            .unwrap_or_else(|error| {
                                panic!("{label}: the strict plan must carry it: {error}")
                            });
                        assert!(
                            constraints.relaxed.is_empty(),
                            "{label}: a carried schema is not a relaxation: {:?}",
                            constraints.relaxed
                        );
                        assert_eq!(
                            constraints.payload.as_ref().unwrap().to_wire(),
                            strict.payload.as_ref().unwrap().to_wire(),
                            "{label}: the carried payload must stay byte for byte"
                        );
                        let error = compiled.expect_err(&format!(
                            "{label}: the converter must keep refusing the residue"
                        ));
                        assert!(
                            error.trim_end().ends_with(refusal),
                            "{label}: the residue's refusal must be the converter's own: {error}"
                        );
                    }
                }
            }
        }
    }

    /// B3's complement: a group the converter's merge takes as declared must
    /// not be folded or reported. The `enum` side and the member repeat one
    /// constraint key, `type`, with the same value, and a key identical on
    /// two sides keeps its first owner (`MergeAllOf`) — the enum side's — so
    /// nothing mixes and the declared schema compiles. The relaxed payload
    /// stays byte for byte the strict one, and the declared grammar still
    /// serves a value.
    #[test]
    fn b3_leaves_an_all_of_the_converter_takes_as_declared() {
        for (spec_name, spec) in specs() {
            let label = spec_name.to_string();
            let declared = one_value_parameters(&json!({
                "allOf": [
                    {"$ref": "#/properties/v/$defs/Color"},
                    {"type": "string"}
                ],
                "$defs": {"Color": {"enum": ["a", "b"], "type": "string"}}
            }));
            as_declared(&spec, &declared).unwrap_or_else(|error| {
                panic!("{label}: the converter must take the group as declared: {error}")
            });
            let tools = tools_declaring("f", &declared);
            let strict = strict_plan(&spec, &tools, ToolChoice::Required)
                .unwrap_or_else(|error| panic!("{label}: the strict plan must admit: {error}"));
            let constraints = relaxed_plan(&spec, &tools, ToolChoice::Required)
                .unwrap_or_else(|error| panic!("{label}: the relaxed plan must admit: {error}"));
            assert!(
                constraints.relaxed.is_empty(),
                "{label}: a schema that compiles as declared is not a relaxation: {:?}",
                constraints.relaxed
            );
            assert!(
                dropped_locations(&constraints, "allOf").is_empty(),
                "{label}: a schema that compiles as declared must not be reported folded: {:?}",
                constraints.dropped
            );
            assert_eq!(
                constraints.payload.as_ref().unwrap().to_wire(),
                strict.payload.as_ref().unwrap().to_wire(),
                "{label}: the payload must stay byte for byte"
            );
            let compiled: Result<(), String> = session(&constraints).map(|_| ());
            assert!(
                compiled.is_ok(),
                "{label}: the declared payload must compile: {:?}",
                compiled.err()
            );
            let frame = call_frame(&spec, "f", &json!({"v": "a"}));
            assert!(
                drives(&constraints, &frame),
                "{label}: the declared grammar must serve v=a"
            );
            assert_eq!(
                one_call(&spec, &constraints, &frame),
                ("f".to_string(), json!({"v": "a"})),
                "{label}: v=a must read back typed"
            );
        }
    }

    /// A `$ref` member carrying constraint siblings: draft 7 ignores the
    /// siblings and 2019-09 conjoins them, and the converter refuses the
    /// member rather than pick a reading. The fold's filter would conjoin —
    /// dropping `"a"` here, which the target's own reading admits, the one
    /// rewrite that narrows — so B3 declines the whole group: no fold, no
    /// report, and the payload stays byte for byte the strict one, which the
    /// converter refuses at the engine. The residue is layer C's, pinned by
    /// the message.
    #[test]
    fn b3_leaves_an_all_of_with_a_ref_member_of_ambiguous_reading() {
        for (spec_name, spec) in specs() {
            let label = spec_name.to_string();
            let declared = one_value_parameters(&json!({
                "allOf": [
                    {"enum": ["a", 1]},
                    {"$ref": "#/properties/v/definitions/Any", "type": "integer"}
                ],
                "definitions": {"Any": {"type": ["string", "integer"]}}
            }));
            let refusal = match as_declared(&spec, &declared) {
                Ok(()) => panic!("{label}: the converter must refuse it as declared"),
                Err(refusal) => refusal,
            };
            assert!(
                refusal
                    .trim_end()
                    .ends_with("allOf combines \"$ref\" with \"enum\" from another side"),
                "{label}: the refusal must be the converter's own: {refusal}"
            );
            let tools = tools_declaring("f", &declared);
            let strict = strict_plan(&spec, &tools, ToolChoice::Required)
                .unwrap_or_else(|error| panic!("{label}: the strict plan must carry it: {error}"));
            let constraints = relaxed_plan(&spec, &tools, ToolChoice::Required)
                .unwrap_or_else(|error| panic!("{label}: the relaxed plan must admit: {error}"));
            assert!(
                constraints.relaxed.is_empty(),
                "{label}: a carried schema is not a relaxation: {:?}",
                constraints.relaxed
            );
            assert!(
                dropped_locations(&constraints, "allOf").is_empty(),
                "{label}: a group of ambiguous reading must not be reported folded: {:?}",
                constraints.dropped
            );
            assert_eq!(
                constraints.payload.as_ref().unwrap().to_wire(),
                strict.payload.as_ref().unwrap().to_wire(),
                "{label}: the payload must stay byte for byte"
            );
            let compiled: Result<(), String> = session(&constraints).map(|_| ());
            let error = compiled.expect_err(&format!(
                "{label}: the converter must keep refusing the group"
            ));
            assert!(
                error
                    .trim_end()
                    .ends_with("allOf combines \"$ref\" with \"enum\" from another side"),
                "{label}: the residue's refusal must be the converter's own: {error}"
            );
        }
    }

    /// A `$defs` `oneOf` only a folded member referenced: the fold deletes
    /// the member, so nothing references the target anymore and the compiler
    /// never reads it. B2 must leave the union exactly that way — unrenamed
    /// and unreported — even though the union is one B2 would otherwise
    /// take: the port cannot prove the branches disjoint, and the renamed
    /// form compiles alone.
    #[test]
    fn b2_leaves_a_one_of_a_fold_unreferenced() {
        let one_of = json!({"oneOf": [
            {"type": "string", "minLength": 2},
            {"type": "string", "maxLength": 1}
        ]});
        let any_of = json!({"anyOf": [
            {"type": "string", "minLength": 2},
            {"type": "string", "maxLength": 1}
        ]});
        let declared = one_value_parameters(&json!({
            "allOf": [
                {"enum": ["a", "b"]},
                {"$ref": "#/properties/v/$defs/T"}
            ],
            "$defs": {"T": one_of}
        }));
        for (spec_name, spec) in specs() {
            let label = spec_name.to_string();
            // The union is B2's to rename had anything still referenced the
            // target: the port cannot prove the branches disjoint, the
            // converter refuses the union as declared, and the renamed form
            // compiles alone.
            assert!(
                !one_of_provably_disjoint(&one_of["oneOf"]),
                "{label}: the port must not prove the branches disjoint"
            );
            let union_refusal = as_declared(&spec, &one_value_parameters(&one_of))
                .expect_err(&format!("{label}: the union must refuse as declared"));
            assert!(
                union_refusal.trim_end().ends_with(ONE_OF_NON_DISJOINT),
                "{label}: the refusal must be the oneOf one: {union_refusal}"
            );
            as_declared(&spec, &one_value_parameters(&any_of)).unwrap_or_else(|error| {
                panic!("{label}: the renamed form must compile alone: {error}")
            });
            let refusal = match as_declared(&spec, &declared) {
                Ok(()) => panic!("{label}: the group must refuse as declared"),
                Err(refusal) => refusal,
            };
            assert!(
                refusal
                    .trim_end()
                    .ends_with("allOf combines \"enum\" with \"oneOf\" from another side"),
                "{label}: the refusal must be the converter's own: {refusal}"
            );
            let constraints = relaxed_plan(
                &spec,
                &tools_declaring("f", &declared),
                ToolChoice::Required,
            )
            .unwrap_or_else(|error| panic!("{label}: the relaxed plan must admit: {error}"));
            let compiled: Result<(), String> = session(&constraints).map(|_| ());
            assert!(
                compiled.is_ok(),
                "{label}: the folded payload must compile: {:?}",
                compiled.err()
            );
            assert_eq!(
                fold_schema(&constraints),
                one_value_parameters(&json!({
                    "enum": ["a", "b"],
                    "type": "string",
                    "$defs": {"T": one_of}
                })),
                "{label}: the fold must carry the folded schema with the union unrenamed"
            );
            assert_eq!(
                dropped_locations(&constraints, "allOf"),
                vec!["v".to_string()],
                "{label}: the fold must be reported where it sat"
            );
            assert!(
                dropped_locations(&constraints, "oneOf").is_empty(),
                "{label}: a union nothing references must not be reported renamed: {:?}",
                constraints.dropped
            );
            let frame = call_frame(&spec, "f", &json!({"v": "a"}));
            assert!(
                drives(&constraints, &frame),
                "{label}: the folded grammar must serve v=a"
            );
            assert_eq!(
                one_call(&spec, &constraints, &frame),
                ("f".to_string(), json!({"v": "a"})),
                "{label}: v=a must read back typed"
            );
        }
    }

    #[test]
    fn closed_oneof_relaxed_plans_preserve_exclusivity() {
        let union = json!({"type":"object", "oneOf":[
            {"type":"object","additionalProperties":false,"properties":{"a":{"type":"integer"}}},
            {"type":"object","additionalProperties":false,"properties":{"b":{"type":"string"}}}
        ]});
        for (name, spec) in specs() {
            let constraints = relaxed_frame(&spec, &one_value_parameters(&union));
            assert!(
                dropped_locations(&constraints, "oneOf").is_empty(),
                "{name}"
            );
            for arguments in [json!({"a":1}), json!({"b":"text"})] {
                let frame = call_frame(&spec, "f", &json!({"v":b2_frame_value(&spec,&arguments)}));
                let arguments = json!({"v":arguments});
                assert!(drives(&constraints, &frame), "{name}: {arguments}");
                assert_eq!(
                    one_call(&spec, &constraints, &frame),
                    ("f".to_string(), arguments)
                );
            }
            for arguments in [json!({}), json!({"a":1,"b":"text"}), json!({"a":"text"})] {
                assert!(
                    !drives(
                        &constraints,
                        &call_frame(&spec, "f", &json!({"v":b2_frame_value(&spec,&arguments)}))
                    ),
                    "{name}: {arguments}"
                );
            }
        }
    }

    /// The strict plan of a `response_format` that is `schema`. The converter
    /// refuses an unprovable `oneOf` for every caller, so a closed-object one
    /// compiles only through the plan's rewrite to its exclusive `anyOf`.
    fn response_plan(schema: &Value) -> Constraints {
        let schema = schema.to_string();
        plan_constraints(
            &qwen(),
            &ConstraintRequest {
                tools_json: "[]",
                tool_choice: ToolChoice::Auto,
                response_schema: Some(&schema),
                parallel_tool_calls: true,
                reasoning_intent: ReasoningIntent::Off,
            },
            &certified_prompt(),
        )
        .expect("a response_format plans")
    }

    fn closed_oneof_writes(schema: &Value, text: &str) -> bool {
        drives(&response_plan(schema), text)
    }

    fn closed_oneof_compiles(schema: &Value) -> bool {
        session(&response_plan(schema)).is_ok()
    }

    #[test]
    fn closed_oneof_canonical_branches_exclude_empty_and_mixed_objects() {
        let schema: Value = serde_json::from_str(r#"{"oneOf": [{"additionalProperties": false, "properties": {"number": {"type": "number", "description": "number"}}, "type": "object"}, {"additionalProperties": false, "properties": {"stringList": {"type": "array", "description": "list", "items": {"type": "string"}}}, "type": "object"}, {"additionalProperties": false, "properties": {"numberList": {"type": "array", "description": "list", "items": {"type": "number"}}}, "type": "object"}], "type": "object"}"#).unwrap();
        for text in [
            r#"{"number":42}"#,
            r#"{"stringList":["12","34"]}"#,
            r#"{"numberList":[12,34]}"#,
        ] {
            assert!(closed_oneof_writes(&schema, text), "{text}");
        }
        for text in [
            "{}",
            r#"{"number":42,"numberList":[12]}"#,
            r#"{"number":"42"}"#,
            r#"{"stringList":[12]}"#,
            r#"{"numberList":["12"]}"#,
            r#"{"other":42}"#,
        ] {
            assert!(!closed_oneof_writes(&schema, text), "{text}");
        }
    }

    #[test]
    fn closed_oneof_preserves_empty_membership_required_values_and_sizes() {
        let mut schema = json!({"oneOf": [
            {"type":"object", "additionalProperties":false, "properties":{"a":{"const":1}}, "required":["a"]},
            {"type":"object", "additionalProperties":false, "properties":{"b":{"type":"integer"}}}
        ]});
        assert!(closed_oneof_writes(&schema, "{}"));
        assert!(closed_oneof_writes(&schema, r#"{"a":1}"#));
        assert!(!closed_oneof_writes(&schema, r#"{"a":2}"#));
        schema["oneOf"][1]["required"] = json!(["b"]);
        assert!(!closed_oneof_writes(&schema, "{}"));
        assert!(closed_oneof_writes(&schema, r#"{"b":2}"#));
        schema["oneOf"][0]["required"] = json!([]);
        schema["oneOf"][1]["required"] = json!([]);
        assert!(!closed_oneof_writes(&schema, "{}"));
        assert!(closed_oneof_writes(&schema, r#"{"a":1}"#));

        let bounded = json!({"type":"object", "oneOf":[
            {"type":"object", "additionalProperties":false, "properties":{"a":{"type":"integer"},"aa":{"type":"integer"}}, "minProperties":0,"maxProperties":1},
            {"type":"object", "additionalProperties":false, "properties":{"b":{"type":"integer"}}}
        ]});
        assert!(closed_oneof_writes(&bounded, r#"{"aa":2}"#));
        assert!(!closed_oneof_writes(&bounded, "{}"));
        assert!(!closed_oneof_writes(&bounded, r#"{"a":1,"aa":2}"#));

        let empty_arm = json!({"oneOf":[
            {"type":"object","properties":{},"additionalProperties":false},
            {"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":false}
        ]});
        assert!(!closed_oneof_writes(&empty_arm, "{}"));
        assert!(closed_oneof_writes(&empty_arm, r#"{"a":1}"#));
    }

    #[test]
    fn closed_oneof_unproven_families_remain_refused() {
        let arm = json!({"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":false});
        let same_names = json!({"oneOf":[arm.clone(),arm.clone()]});
        let mut open = arm.clone();
        open["additionalProperties"] = json!(true);
        let open = json!({"oneOf":[arm.clone(),open]});
        let reference =
            json!({"oneOf":[arm.clone(),{"$ref":"#/$defs/object"}],"$defs":{"object":arm.clone()}});
        let mut restricted = arm.clone();
        restricted["propertyNames"] = json!({"minLength":1});
        let restricted = json!({"oneOf":[arm,restricted]});
        for schema in [same_names, open, reference, restricted] {
            assert!(!closed_oneof_compiles(&schema), "{schema}");
        }
    }

    #[test]
    fn closed_oneof_preserves_root_constraints_and_refuses_bad_bounds() {
        let schema = json!({"type":"object", "minProperties":2, "oneOf":[
            {"type":"object", "additionalProperties":false,"properties":{"a":{"type":"integer"},"aa":{"type":"integer"}}},
            {"type":"object", "additionalProperties":false,"properties":{"b":{"type":"integer"},"bb":{"type":"integer"}}}
        ]});
        assert!(closed_oneof_writes(&schema, r#"{"a":1,"aa":2}"#));
        assert!(!closed_oneof_writes(&schema, r#"{"a":1}"#));
        assert!(!closed_oneof_writes(&schema, "{}"));
        let mut null_root = schema.clone();
        null_root["type"] = json!("null");
        assert!(!closed_oneof_compiles(&null_root));
        for (key, value) in [
            ("minProperties", json!(-1)),
            ("minProperties", json!(1.5)),
            ("maxProperties", json!(4294967296u64)),
        ] {
            let mut malformed = schema.clone();
            malformed["oneOf"][0][key] = value.clone();
            assert!(!closed_oneof_compiles(&malformed), "branch {key}: {value}");
            let mut malformed_root = schema.clone();
            malformed_root[key] = value.clone();
            assert!(
                !closed_oneof_compiles(&malformed_root),
                "root {key}: {value}"
            );
        }
        let mut contradictory = schema.clone();
        contradictory["oneOf"][0]["minProperties"] = json!(2);
        contradictory["oneOf"][0]["maxProperties"] = json!(1);
        assert!(!closed_oneof_compiles(&contradictory));
        let empty_only = json!({"oneOf":[
            {"type":"object", "additionalProperties":false,"properties":{"a":{"type":"integer"}},"maxProperties":0},
            {"type":"object", "additionalProperties":false,"properties":{"b":{"type":"integer"}}}
        ]});
        assert!(closed_oneof_writes(&empty_only, r#"{"b":1}"#));
        assert!(!closed_oneof_writes(&empty_only, "{}"));
        assert!(!closed_oneof_writes(&empty_only, r#"{"a":1}"#));
    }

    #[test]
    fn closed_oneof_refuses_conditionals_before_discarding_empty_arms() {
        let peer = json!({"type":"object", "properties":{"a":{"type":"integer"}}, "additionalProperties":false});
        let empty_arms = [
            json!({"type":"object", "properties":{}, "additionalProperties":false}),
            json!({"type":"object", "properties":{"z":{"type":"integer"}}, "additionalProperties":false, "maxProperties":0}),
        ];
        for empty in empty_arms {
            for conditional in [
                json!({"if":true, "then":false}),
                json!({"if":false, "else":false}),
                json!({"if":true, "then":false, "else":false}),
            ] {
                let mut arm = empty.clone();
                arm.as_object_mut()
                    .unwrap()
                    .extend(conditional.as_object().unwrap().clone());
                let schema = json!({"oneOf":[arm,peer.clone()]});
                assert!(!closed_oneof_compiles(&schema), "{schema}");
            }
        }
        for (key, value) in [("if", true), ("then", false), ("else", false)] {
            let mut arm = json!({"type":"object", "properties":{}, "additionalProperties":false});
            arm[key] = json!(value);
            let schema = json!({"oneOf":[arm,peer.clone()]});
            assert!(!closed_oneof_writes(&schema, "{}"));
            assert!(closed_oneof_writes(&schema, r#"{"a":1}"#));
        }
    }

    /// The argument schemas the shipped specs' goldens plan, each a schema a
    /// client sends.
    fn shipped_argument_schemas() -> Vec<Value> {
        fn collect(value: &Value, out: &mut Vec<Value>) {
            match value {
                Value::Object(map) => {
                    for (key, child) in map {
                        match (key.as_str(), child) {
                            ("argument_schemas", Value::Object(schemas)) => {
                                out.extend(schemas.values().cloned());
                            }
                            _ => collect(child, out),
                        }
                    }
                }
                Value::Array(items) => items.iter().for_each(|item| collect(item, out)),
                _ => {}
            }
        }
        let goldens: Value =
            serde_json::from_str(include_str!("../testdata/shipped_spec_goldens.json"))
                .expect("the goldens are JSON");
        let mut schemas = Vec::new();
        collect(&goldens, &mut schemas);
        schemas.sort_by_key(Value::to_string);
        schemas.dedup();
        schemas
    }

    /// Whether the relaxed plan reports `schema` as a `response_format` the
    /// converter refuses, and the converter's verdict on the grammar the plan
    /// carries, which holds the schema as declared. `None` when the plan itself
    /// refuses. Planned under a rejecting policy, which leaves a reported
    /// keyword in the grammar for the converter to judge.
    fn response_verdict(spec: &FormatSpec, schema: &Value) -> Option<(bool, Result<(), String>)> {
        let constraints = relaxed_response_plan(
            spec,
            schema,
            ConstraintPolicy::ForceStrictTrueAndRejectUnsupported,
        )
        .ok()?;
        let reported = constraints.dropped.iter().any(|dropped| {
            dropped.source == DroppedConstraintSource::ResponseSchema
                && (dropped.reason == "the grammar compiler refuses this keyword"
                    || dropped
                        .reason
                        .starts_with("the grammar compiler refuses a format"))
        });
        Some((reported, session(&constraints).map(|_| ())))
    }

    /// The planner's `response_format` refusals against the converter: every
    /// schema it reports the converter refuses, so nothing that compiles is
    /// newly refused, and every shape the tool pass rewrites — B1's keywords,
    /// B3's folds, the conditionals a `response_format` carried — is
    /// reported. A schema the converter refuses that the plan leaves
    /// unreported still fails at the engine, as before.
    #[test]
    fn response_refusals_agree_with_the_converter() {
        let mut must_report: Vec<(String, Value)> = vec![];
        let mut corpus: Vec<(String, Value)> =
            vec![("the control".to_string(), response_control())];
        for (what, schema, _) in response_conditionals() {
            must_report.push((what.to_string(), schema));
        }
        for case in b1_cases(&qwen()) {
            must_report.push((format!("b1 {}", case.what), case.parameters));
        }
        for case in b3_cases() {
            must_report.push((
                format!("b3 {}", case.what),
                one_value_parameters(&case.declared),
            ));
            corpus.push((
                format!("b3 {} folded", case.what),
                one_value_parameters(&case.folded),
            ));
        }
        must_report.push((
            "an exact enum beside a pattern".to_string(),
            one_value_parameters(&json!({"type": "string", "enum": ["a", "b"], "pattern": "^a$"})),
        ));
        must_report.push((
            "an enum no value of which meets its type".to_string(),
            one_value_parameters(&json!({"type": "string", "enum": [1]})),
        ));
        must_report.push((
            "a format beside a pattern".to_string(),
            one_value_parameters(
                &json!({"type": "string", "format": "date-time", "pattern": "^2"}),
            ),
        ));
        for (what, _, schema) in b1_accepted() {
            corpus.push((format!("b1 accepted {what}"), schema));
        }
        for case in b2_cases() {
            corpus.push((
                format!("b2 {}", case.what),
                one_value_parameters(&case.declared),
            ));
            corpus.push((format!("b2 {} root", case.what), case.declared));
            corpus.push((
                format!("b2 {} rewritten", case.what),
                one_value_parameters(&case.rewritten),
            ));
        }
        for case in b2_port_cases() {
            corpus.push((
                format!("b2 port {}", case.what),
                one_value_parameters(&case.node),
            ));
        }
        for case in b3_leave_cases() {
            corpus.push((
                format!("b3 leave {}", case.what),
                one_value_parameters(&case.declared),
            ));
        }
        for shape in mode_2_shapes() {
            corpus.push((
                format!("mode 2 {}", shape.what),
                one_value_parameters(&shape.declared),
            ));
            corpus.push((
                format!("mode 2 {} kept", shape.what),
                one_value_parameters(&shape.kept),
            ));
        }
        for (what, schema) in [
            ("mode 1 closed", mode_1_closed()),
            ("mode 1 closed allOf", mode_1_closed_all_of()),
            ("mode 2 parameters", mode_2_parameters()),
            ("two-branch union", two_branch_union()),
            ("two-branch opened", two_branch_opened()),
            ("untyped union", untyped_union()),
            ("odata union", odata_union()),
        ] {
            corpus.push((what.to_string(), schema));
        }
        for (index, schema) in shipped_argument_schemas().into_iter().enumerate() {
            corpus.push((format!("shipped argument schema {index}"), schema));
        }
        corpus.extend(must_report.iter().cloned());

        for (spec_name, spec) in specs() {
            for (what, schema) in &must_report {
                let (reported, compiled) = response_verdict(&spec, schema)
                    .unwrap_or_else(|| panic!("{spec_name} {what}: the plan must admit"));
                assert!(reported, "{spec_name} {what}: the plan must report it");
                assert!(
                    compiled.is_err(),
                    "{spec_name} {what}: the converter must refuse it"
                );
            }
            for (what, expected) in [
                (
                    "a paired if at the root",
                    "unsupported schema keyword: if/then/else",
                ),
                (
                    "allOf members with different ifs",
                    "allOf members set conflicting \"if\"",
                ),
            ] {
                let schema = &must_report.iter().find(|(name, _)| name == what).unwrap().1;
                let refusal = response_verdict(&spec, schema).unwrap().1.unwrap_err();
                assert!(
                    refusal.trim_end().ends_with(expected),
                    "{spec_name} {what}: {refusal}"
                );
            }
            let (mut refused, mut compiles, mut unreported, mut unplanned) = (0, 0, vec![], 0);
            for (what, schema) in &corpus {
                match response_verdict(&spec, schema) {
                    None => unplanned += 1,
                    Some((true, compiled)) => {
                        assert!(
                            compiled.is_err(),
                            "{spec_name} {what}: a schema that compiles must not be reported"
                        );
                        refused += 1;
                    }
                    Some((false, Ok(()))) => compiles += 1,
                    Some((false, Err(_))) => unreported.push(what.as_str()),
                }
            }
            assert!(compiles > 0 && refused >= must_report.len(), "{spec_name}");
            eprintln!(
                "{spec_name}: {} schemas; reported and refused {refused}; compiles and \
                 unreported {compiles}; refused but unreported {} {unreported:?}; \
                 refused by the plan {unplanned}",
                corpus.len(),
                unreported.len()
            );
        }
    }

    /// `value` as the spec's template writes a JSON argument: compact, or with
    /// a space after every `,` and `:` where the spec spaces its JSON.
    fn written(spec: &FormatSpec, value: &Value) -> String {
        let spaced = spec.json_whitespace() == formatspec::JsonWhitespace::Spaced;
        let (comma, colon) = if spaced { (", ", ": ") } else { (",", ":") };
        match value {
            Value::Array(items) => format!(
                "[{}]",
                items
                    .iter()
                    .map(|item| written(spec, item))
                    .collect::<Vec<_>>()
                    .join(comma)
            ),
            Value::Object(fields) => format!(
                "{{{}}}",
                fields
                    .iter()
                    .map(|(key, item)| format!(
                        "{}{colon}{}",
                        Value::from(key.as_str()),
                        written(spec, item)
                    ))
                    .collect::<Vec<_>>()
                    .join(comma)
            ),
            scalar => scalar.to_string(),
        }
    }

    /// AGENT-914: the shapes the converter refused outright, which failed the
    /// request at the engine whether or not the tool was strict, compile now
    /// that the converter rewrites them (`RewriteRefusedShapes`,
    /// `xgrammar.patch`), and the grammar holds the declared language: every
    /// listed value is emittable and every refused one is not.
    #[test]
    fn refused_shapes_compile_and_keep_their_language() {
        let rows = [
            (
                "$ref beside properties",
                json!({"$ref": "#/$defs/Base", "properties": {"n": {"type": "integer"}},
                    "required": ["n"]}),
                // The converter writes a merged object's properties in merge
                // order: the node's own, then the target's.
                vec![json!({"n": 1, "id": "a"})],
                vec![json!({"id": "a"}), json!({"n": 1})],
            ),
            (
                "allOf of two anyOfs",
                json!({"type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"},
                        "c": {"type": "integer"}},
                    "allOf": [{"anyOf": [{"required": ["a"]}, {"required": ["b"]}]},
                        {"anyOf": [{"required": ["b"]}, {"required": ["c"]}]}]}),
                vec![json!({"b": 1}), json!({"a": 1, "c": 2})],
                vec![json!({"a": 1}), json!({"c": 1})],
            ),
            (
                "prefixItems past maxItems",
                json!({"type": "array", "maxItems": 2,
                    "prefixItems": [{"type": "string"}, {"type": "integer"}, {"type": "boolean"}]}),
                vec![json!(["a", 1])],
                vec![json!(["a", 1, true]), json!([1])],
            ),
            (
                "$ref beside a lone maximum",
                json!({"$ref": "#/$defs/Small", "maximum": 3}),
                vec![json!(2)],
                vec![json!(4), json!("a")],
            ),
            (
                "untyped keywords of two kinds",
                json!({"minimum": 0, "pattern": "^[a-z]+$"}),
                vec![json!(5), json!("ab"), json!(true), json!(null)],
                vec![json!(-1), json!("A1")],
            ),
            (
                // The default type decides the kind of a propertyNames
                // subschema, so it is not split by kind.
                "propertyNames with keywords of two kinds",
                json!({"type": "object", "propertyNames": {"pattern": "^[a-z]+$", "minimum": 1}}),
                vec![json!({"ab": 1})],
                vec![json!({"aB": 1})],
            ),
            (
                "$ref beside anyOf",
                json!({"$ref": "#/$defs/Small", "anyOf": [{"maximum": 2}, {"minimum": 5}]}),
                vec![json!(1), json!(6)],
                vec![json!(3), json!("a")],
            ),
            (
                "allOf of anyOfs with type-disjoint pairs",
                json!({"allOf": [
                    {"anyOf": [{"type": "string"}, {"type": "integer", "minimum": 5}]},
                    {"anyOf": [{"type": "integer", "maximum": 9},
                        {"type": "string", "pattern": "^a+$"}]}]}),
                vec![json!("aa"), json!(7)],
                vec![json!("b"), json!(3), json!(10)],
            ),
            (
                "allOf of anyOfs with disjoint consts",
                json!({"allOf": [{"anyOf": [{"const": "a"}, {"const": "b"}]},
                    {"anyOf": [{"const": "a"}, {"const": "c"}]}]}),
                vec![json!("a")],
                vec![json!("b"), json!("c")],
            ),
            (
                "allOf of discriminated anyOfs",
                json!({"type": "object", "allOf": [
                    {"anyOf": [{"properties": {"k": {"const": "a"}}, "required": ["k"]},
                        {"properties": {"k": {"const": "b"}}, "required": ["k"]}]},
                    {"anyOf": [{"properties": {"k": {"const": "a"}}},
                        {"properties": {"m": {"type": "integer"}}, "required": ["m"]}]}]}),
                vec![json!({"k": "a"}), json!({"k": "b", "m": 1})],
                vec![json!({"k": "b"})],
            ),
            (
                "an anyOf repeated in an allOf member",
                json!({"anyOf": [{"type": "integer", "maximum": 3},
                        {"type": "integer", "minimum": 5}],
                    "allOf": [{"anyOf": [{"type": "integer", "maximum": 3},
                            {"type": "integer", "minimum": 5}]},
                        {"anyOf": [{"type": "integer"}, {"type": "null"}]}]}),
                vec![json!(2), json!(6)],
                vec![json!(4), json!(null)],
            ),
        ];
        for (spec_name, spec) in specs() {
            for (what, field, accepted, refused) in &rows {
                let label = format!("{spec_name} {what}");
                let parameters = json!({"type": "object",
                    "$defs": {"Base": {"type": "object",
                        "properties": {"id": {"type": "string"}}, "required": ["id"]},
                        "Small": {"type": "integer"}},
                    "properties": {"x": {"type": "object", "properties": {"v": field},
                        "required": ["v"], "additionalProperties": false}},
                    "required": ["x"]});
                let constraints = relaxed_frame(&spec, &parameters);
                assert!(
                    constraints.dropped.is_empty(),
                    "{label}: {:?}",
                    constraints.dropped
                );
                let frame = |value: &Value| {
                    let emitted = written(&spec, &json!({"v": value}));
                    call_frame(&spec, "f", &json!({"x": emitted}))
                };
                for value in accepted {
                    assert!(
                        drives(&constraints, &frame(value)),
                        "{label}: admits {value}"
                    );
                }
                for value in refused {
                    assert!(
                        !drives(&constraints, &frame(value)),
                        "{label}: refuses {value}"
                    );
                }
            }
        }
    }

    /// AGENT-914: the rewrites inline a `$ref` target eagerly, so a recursive
    /// target beside sibling keywords, or reached through an `allOf`, would
    /// expand without bound. The converter refuses it instead of overflowing
    /// the stack, and a union product past the cap is left to the merge's
    /// refusal.
    #[test]
    fn unbounded_rewrites_are_refused() {
        let rows = [
            (
                "recursive $ref beside a sibling",
                json!({"type": "object",
                    "properties": {"v": {"$ref": "#", "maxProperties": 3}}}),
                Some("recursive $ref"),
            ),
            (
                "a tree whose items carry required beside the $ref",
                json!({"type": "object",
                    "$defs": {"Node": {"type": "object", "properties": {
                        "name": {"type": "string"},
                        "children": {"type": "array",
                            "items": {"$ref": "#/$defs/Node", "required": ["name"]}}}}},
                    "properties": {"root": {"$ref": "#/$defs/Node"}},
                    "required": ["root"]}),
                Some("recursive $ref"),
            ),
            (
                "recursive $ref through an allOf",
                json!({"$defs": {"N": {"type": "object", "properties": {
                        "c": {"allOf": [{"$ref": "#/$defs/N"}], "maxProperties": 2}}}},
                    "$ref": "#/$defs/N"}),
                // The plan catches this one before the converter does.
                Some("expands without end"),
            ),
            (
                // Draft 7 ignores a $ref's siblings, so the 2019-09
                // conjunction does not apply and the sibling stays refused.
                "$ref beside a sibling in a draft-7 document",
                json!({"$schema": "http://json-schema.org/draft-07/schema#",
                    "type": "object",
                    "$defs": {"Small": {"type": "integer"}},
                    "properties": {"v": {"$ref": "#/$defs/Small", "maximum": 3}}}),
                Some("takes dispatch priority"),
            ),
            (
                "a union member that nests an allOf",
                json!({"type": "object", "allOf": [
                    {"anyOf": [{"required": ["a"]}, {"required": ["b"]}]},
                    {"anyOf": [{"required": ["c"]}, {"required": ["d"]}],
                        "allOf": [{"minProperties": 1}]}]}),
                None,
            ),
            (
                "a union product past the cap",
                json!({"type": "object", "allOf": [
                    {"anyOf": [{"required": ["a"]}, {"required": ["b"]}, {"required": ["c"]},
                        {"required": ["d"]}, {"required": ["e"]}]},
                    {"anyOf": [{"required": ["f"]}, {"required": ["g"]}, {"required": ["h"]},
                        {"required": ["i"]}, {"required": ["j"]}]},
                    {"anyOf": [{"required": ["k"]}, {"required": ["l"]}, {"required": ["m"]},
                        {"required": ["n"]}, {"required": ["o"]}]}]}),
                None,
            ),
        ];
        for (spec_name, spec) in specs() {
            for (what, schema, expected) in &rows {
                let label = format!("{spec_name} {what}");
                let constraints = relaxed_response_plan(
                    &spec,
                    schema,
                    ConstraintPolicy::ForceStrictTrueAndRejectUnsupported,
                )
                .unwrap_or_else(|error| panic!("{label}: the plan must admit: {error}"));
                let refusal = session(&constraints)
                    .map(|_| ())
                    .expect_err(&format!("{label}: the converter must refuse it"));
                if let Some(expected) = expected {
                    assert!(refusal.contains(expected), "{label}: {refusal}");
                }
            }
        }
    }
}
