//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! Every FormatSpec document a Mach architecture serves reads back the tool
//! calls its own chat template renders, through cascade's parse stream.
//!
//! This is the orchestrator's `tool_call_round_trips` battery cut down to a
//! few fixed cases: the template renders the conversation before and after
//! the model's turn, and the ids between the two are what a model trained on
//! that template generates. They go through [`ParseStream`] in small chunks,
//! and the calls, reasoning and content that come out must be the turn's.
//!
//! What a plan holds is `formatspec_serve::plan`'s to test; the cases here
//! check that the worker's plan reaches its parser and its refusals.

use formatspec::specs;
use serde_json::{json, Map, Value};
use tokenizer_models::dispatch::{for_model, BuildMode};
use tokenizer_models::raw::{RawContent, RawMessage, RawToolCall};
use tokenizer_models::ChatTokenizer;

use super::*;
use crate::workers::stream_metadata::FinishReason;

/// One FormatSpec document and a checkpoint whose tokenizer is compiled in.
struct Family {
    spec: &'static str,
    document: &'static str,
    model: &'static str,
    /// The turn ends the engine stops at.
    stops: &'static [&'static str],
    /// Top-level argument values the template spells outside the grammar,
    /// which a case serves inside an array, as the orchestrator's does.
    outside_grammar: &'static [&'static str],
}

/// The documents of the Mach architectures. Laguna's (`LagunaForCausalLM`
/// and its DFlash draft) is left out, as in the orchestrator's battery: its
/// tokenizer has no compiled-in fast path to render with. Llama 3 serves no
/// document, so it keeps the Python parsers.
const FAMILIES: &[Family] = &[
    // NemotronHForCausalLM_ModuleV3.
    Family {
        spec: "nemotron_3_5",
        document: specs::NEMOTRON_3_5,
        model: "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
        stops: &["<|im_end|>"],
        outside_grammar: &["true", "false", "null"],
    },
    // HYV4ForCausalLM, its Flash variant and the Flash DFly draft.
    Family {
        spec: "hy_v4",
        document: specs::HY_V4,
        model: "tencent/Hy4-preview-FP8",
        stops: &["<｜hy_end:opensource｜>"],
        outside_grammar: &[],
    },
    // MistralLarge4, with and without its DSpark draft.
    Family {
        spec: "mistral_large4",
        document: specs::MISTRAL_LARGE4,
        model: "mistralai/Mistral-Large-4-1T-A52B",
        stops: &["</s>"],
        outside_grammar: &[],
    },
    // GLM-5 Next and its MTP draft, whose document is GLM-5.3's.
    Family {
        spec: "glm5_3",
        document: specs::GLM5_3,
        model: "nvidia/GLM-5.3-NVFP4",
        stops: &["<tool_response>"],
        outside_grammar: &[r#""{\"looks\": [\"like\", \"json\"]}""#],
    },
];

/// One tool call a case makes.
struct Call {
    tool: &'static str,
    arguments: Value,
}

fn cases() -> Vec<Vec<Call>> {
    vec![
        vec![Call {
            tool: "lookup",
            arguments: json!({"count": 7, "label": "plain words", "ratio": -2.5}),
        }],
        vec![Call {
            tool: "lookup",
            arguments: json!({
                "tags": ["a", "日本語のテキスト"],
                "limits": {"x": 1, "name": "emoji 🎉"},
                "flag": true,
            }),
        }],
        vec![
            Call {
                tool: "lookup",
                arguments: json!({"note": "line one\nline two", "count": 0}),
            },
            Call {
                tool: "store",
                arguments: json!({"owner": "say \"hi\" twice", "payload": [1, 2.5]}),
            },
        ],
    ]
}

/// The case as `family` is served it.
fn served(calls: Vec<Call>, family: &Family) -> Vec<Call> {
    calls
        .into_iter()
        .map(|mut call| {
            for value in call.arguments.as_object_mut().into_iter().flat_map(Map::values_mut) {
                if family.outside_grammar.contains(&value.to_string().as_str()) {
                    *value = Value::Array(vec![value.take()]);
                }
            }
            call
        })
        .collect()
}

fn schema(value: &Value) -> Value {
    match value {
        Value::Null => json!({"type": "null"}),
        Value::Bool(_) => json!({"type": "boolean"}),
        Value::Number(number) if number.is_i64() || number.is_u64() => json!({"type": "integer"}),
        Value::Number(_) => json!({"type": "number"}),
        Value::String(_) => json!({"type": "string"}),
        Value::Array(_) => json!({"type": "array"}),
        Value::Object(members) => json!({
            "type": "object",
            "properties": members
                .iter()
                .map(|(key, member)| (key.clone(), schema(member)))
                .collect::<Map<String, Value>>(),
            "required": members.keys().collect::<Vec<_>>(),
        }),
    }
}

fn tools(calls: &[Call]) -> Vec<Value> {
    calls
        .iter()
        .map(|call| {
            json!({"type": "function", "function": {
                "name": call.tool,
                "description": "Round-trips its arguments.",
                "parameters": schema(&call.arguments),
            }})
        })
        .collect()
}

const QUESTION: &str = "Run the case.";
const REASONING: &str = "The case needs the tools.";

/// Renders the conversation, with the model's turn when `answer` is set.
fn render(
    tokenizer: &mut FamilyTokenizer,
    tools: &[Value],
    answer: Option<(&[Call], &str)>,
    thinking: bool,
) -> Vec<i64> {
    let arguments: Vec<String> = answer
        .map(|(calls, _)| calls.iter().map(|call| call.arguments.to_string()).collect())
        .unwrap_or_default();
    let ids: Vec<String> = (0..arguments.len()).map(|at| format!("call_{at}")).collect();
    let mut messages = vec![RawMessage {
        role: "user",
        content: Some(RawContent::Text(QUESTION)),
        name: None,
        reasoning_content: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }];
    if let Some((calls, content)) = answer {
        messages.push(RawMessage {
            role: "assistant",
            content: Some(RawContent::Text(content)),
            name: None,
            reasoning_content: Some(REASONING),
            tool_call_id: None,
            tool_calls: calls
                .iter()
                .zip(&arguments)
                .zip(&ids)
                .map(|((call, arguments), id)| RawToolCall {
                    id: Some(id.as_str()),
                    name: Some(call.tool),
                    args: Some(arguments.as_str()),
                })
                .collect(),
        });
        messages.extend(ids.iter().map(|id| RawMessage {
            role: "tool",
            content: Some(RawContent::Text("done")),
            name: None,
            reasoning_content: None,
            tool_call_id: Some(id.as_str()),
            tool_calls: Vec::new(),
        }));
    }
    let kwargs = json!({"enable_thinking": thinking});
    tokenizer
        .encode_chat(
            &messages,
            (!tools.is_empty()).then_some(tools),
            answer.is_none(),
            kwargs.as_object(),
        )
        .expect("the conversation renders")
        .iter()
        .map(|&id| i64::from(id))
        .collect()
}

/// The prompt, and the model's turn that follows it up to the turn end.
fn turn(family: &Family, calls: &[Call], content: &str) -> (Vec<i64>, Vec<i64>) {
    let mut tokenizer = tokenizer(family);
    let tools = tools(calls);
    let prompt = render(&mut tokenizer, &tools, None, true);
    let history = render(&mut tokenizer, &tools, Some((calls, content)), true);
    assert!(
        history.starts_with(&prompt),
        "{}: the history does not extend the generation prompt",
        family.spec
    );
    let stops: Vec<i64> = family
        .stops
        .iter()
        .map(|stop| {
            let ids = tokenizer.encode_text(stop).expect("the stop encodes");
            let [id] = ids[..] else {
                panic!("{}: {stop} is one token, not {ids:?}", family.spec);
            };
            i64::from(id)
        })
        .collect();
    let rest = &history[prompt.len()..];
    let end = rest
        .iter()
        .position(|id| stops.contains(id))
        .unwrap_or_else(|| panic!("{}: the model's turn never ends", family.spec));
    (prompt, rest[..end].to_vec())
}

fn tokenizer(family: &Family) -> FamilyTokenizer {
    for_model(family.model, Config::default(), BuildMode::RequireOptimized)
        .expect("the tokenizer is compiled in")
}

fn parser(family: &Family) -> FormatSpecParser {
    parser_under(family, &Fields::new())
}

/// A parser planning under the server's policies `state` carries, as `boot`
/// applies them.
fn parser_under(family: &Family, state: &Fields) -> FormatSpecParser {
    let format = ModelFormat::from_document(family.document).expect("the document validates");
    FormatSpecParser {
        format: with_policies(format, state).expect("the policies parse"),
        tokenizer: Arc::new(tokenizer(family)),
    }
}

/// Boot state naming the server's `policy` under `key`.
fn policy_state(key: &str, policy: &str) -> Fields {
    Fields::from([(key.to_owned(), CascadeValueType::Str(policy.to_owned()))])
}

/// What a response delivered, reassembled the way the chat formatter does.
#[derive(Debug, Default, PartialEq)]
struct Delivered {
    reasoning: String,
    content: String,
    /// Each call's name and arguments, by index.
    calls: Vec<(String, String)>,
    ids: Vec<String>,
    num_tokens: i64,
}

fn string(fields: &Fields, key: &str) -> Option<String> {
    match fields.get(key) {
        Some(CascadeValueType::Str(value)) => Some(value.clone()),
        _ => None,
    }
}

fn deliver(chunks: Vec<WorkerResult>, prompt_tokens: usize) -> Delivered {
    let mut delivered = Delivered::default();
    for chunk in chunks {
        let CascadeValueType::Dict(fields) = chunk.expect("the chunk parses") else {
            panic!("a chunk is a dict");
        };
        let Some(CascadeValueType::Int(num_tokens)) = fields.get("num_tokens") else {
            panic!("a chunk counts its tokens: {fields:?}");
        };
        delivered.num_tokens += num_tokens;
        assert!(
            matches!(fields.get("prompt_tokens"), Some(CascadeValueType::Int(n)) if *n == i64::try_from(prompt_tokens).unwrap()),
            "every chunk carries the prompt's size: {fields:?}"
        );
        let text = string(&fields, "text").unwrap_or_default();
        match string(&fields, "type").as_deref() {
            Some("reasoning") => delivered.reasoning.push_str(&text),
            Some("text") => delivered.content.push_str(&text),
            Some("tool_call") => {
                let Some(CascadeValueType::Int(index)) = fields.get("index") else {
                    panic!("a call has an index: {fields:?}");
                };
                let index = usize::try_from(*index).unwrap();
                if delivered.calls.len() <= index {
                    delivered.calls.resize(index + 1, Default::default());
                }
                if let Some(id) = string(&fields, "id") {
                    delivered.ids.push(id);
                }
                let call = &mut delivered.calls[index];
                call.0.push_str(&string(&fields, "name").unwrap_or_default());
                call.1.push_str(&string(&fields, "arguments").unwrap_or_default());
            }
            other => panic!("unexpected chunk type {other:?}"),
        }
    }
    delivered
}

/// The constraint members of a request offering `tools`, with `extra`'s
/// members beside them.
fn request(tools: &[Value], extra: Value) -> String {
    let mut body = json!({"chat_template_kwargs": {"enable_thinking": true}});
    let members = body.as_object_mut().unwrap();
    if !tools.is_empty() {
        members.insert("tools".to_owned(), Value::from(tools.to_vec()));
    }
    members.extend(extra.as_object().cloned().unwrap_or_default());
    body.to_string()
}

fn plan(parser: &FormatSpecParser, request: &str, prompt: &[i64]) -> WorkerResult {
    parser.plan(&[
        CascadeValueType::Str(request.to_owned()),
        CascadeValueType::IntArray(prompt.to_vec()),
    ])
}

/// The grammar and the parser plan [`FormatSpecParser::plan`] returned.
fn planned(parser: &FormatSpecParser, request: &str, prompt: &[i64]) -> (Option<String>, String) {
    let Ok(CascadeValueType::Dict(fields)) = plan(parser, request, prompt) else {
        panic!("the request plans to a dict");
    };
    let parser = string(&fields, "parser").expect("the plan carries the parser's");
    (string(&fields, "grammar"), parser)
}

/// Plans `request`, then parses `generated` in three-token chunks, as the
/// Mach worker batches it.
fn parse(
    parser: &FormatSpecParser,
    request: &str,
    prompt: &[i64],
    generated: &[i64],
) -> (Delivered, bool) {
    let (_, plan) = planned(parser, request, prompt);
    let mut stream = parser
        .parse_stream(&[
            CascadeValueType::IntArray(prompt.to_vec()),
            CascadeValueType::Str(plan),
        ])
        .expect("the parser opens");
    let mut chunks = Vec::new();
    let mut fed = 0;
    for batch in generated.chunks(3) {
        chunks.extend(stream.on_next(CascadeValueType::IntArray(batch.to_vec())));
        fed += batch.len();
        if stream.is_done() {
            break;
        }
    }
    chunks.extend(stream.finish());
    let delivered = deliver(chunks, prompt.len());
    assert_eq!(delivered.num_tokens, fed as i64, "every token fed is counted: {delivered:?}");
    (delivered, stream.is_done())
}

/// The family's generation prompt for a turn offering `tools`.
fn prompt(family: &Family, tools: &[Value]) -> Vec<i64> {
    render(&mut tokenizer(family), tools, None, true)
}

#[test]
fn every_mach_document_reads_back_the_calls_its_template_renders() {
    for family in FAMILIES {
        let parser = parser(family);
        for (case, calls) in cases().into_iter().enumerate() {
            let calls = served(calls, family);
            let context = format!("{} case {case}", family.spec);
            let (prompt, generated) = turn(family, &calls, "");
            let request = request(&tools(&calls), json!({}));
            let (delivered, _) = parse(&parser, &request, &prompt, &generated);

            assert_eq!(delivered.reasoning.trim(), REASONING, "{context}: {delivered:?}");
            assert_eq!(delivered.content.trim(), "", "{context}: {delivered:?}");
            assert_eq!(delivered.calls.len(), calls.len(), "{context}: {delivered:?}");
            for (call, (name, arguments)) in calls.iter().zip(&delivered.calls) {
                assert_eq!(name, call.tool, "{context}");
                let arguments: Value = serde_json::from_str(arguments)
                    .unwrap_or_else(|error| panic!("{context}: {arguments}: {error}"));
                assert_eq!(arguments, call.arguments, "{context}");
            }
            let mut ids = delivered.ids.clone();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(ids.len(), calls.len(), "{context}: one id per call");
            assert_eq!(
                delivered.num_tokens,
                i64::try_from(generated.len()).unwrap(),
                "{context}: every generated token is counted once"
            );
        }
    }
}

#[test]
fn tool_choice_none_keeps_calls_out_of_the_response() {
    for family in FAMILIES {
        let parser = parser(family);
        let calls = served(cases().remove(0), family);
        let (prompt, generated) = turn(family, &calls, "");
        let request = request(&tools(&calls), json!({"tool_choice": "none"}));
        let (delivered, _) = parse(&parser, &request, &prompt, &generated);
        assert!(delivered.calls.is_empty(), "{}: {delivered:?}", family.spec);
        assert!(
            !delivered.content.contains(calls[0].tool),
            "{}: the call frame leaked into the content: {delivered:?}",
            family.spec
        );
    }
}

#[test]
fn the_metadata_packet_passes_through() {
    let family = &FAMILIES[0];
    let parser = parser(family);
    let prompt = prompt(family, &[]);
    let (_, plan) = planned(&parser, &request(&[], json!({})), &prompt);
    let mut stream = parser
        .parse_stream(&[CascadeValueType::IntArray(prompt), CascadeValueType::Str(plan)])
        .expect("the parser opens");
    let packet = StreamMetadata {
        cached_prompt_tokens: Some(9),
        finish_reason: Some(FinishReason::Length),
    };
    let chunks = stream.on_next(packet.clone().into());
    let [Ok(chunk)] = chunks.as_slice() else {
        panic!("one chunk: {chunks:?}");
    };
    assert_eq!(StreamMetadata::from_value(chunk), Some(packet));
}

#[test]
fn a_stop_string_ends_the_content_before_it() {
    let family = &FAMILIES[0];
    let parser = parser(family);
    let (prompt, generated) = turn(family, &[], "Hello there. Goodbye now.");
    let request = request(&[], json!({"stop": ["Goodbye"]}));
    let (delivered, done) = parse(&parser, &request, &prompt, &generated);
    assert_eq!(delivered.content.trim_start(), "Hello there. ", "{delivered:?}");
    assert!(done, "the stream ends at the stop string");
}

#[test]
fn a_stop_string_in_the_reasoning_does_not_end_the_response() {
    let family = &FAMILIES[0];
    let parser = parser(family);
    let (prompt, generated) = turn(family, &[], "Hello there.");
    let request = request(&[], json!({"stop": ["needs"]}));
    let (delivered, done) = parse(&parser, &request, &prompt, &generated);
    assert_eq!(delivered.reasoning.trim(), REASONING, "{delivered:?}");
    assert_eq!(delivered.content.trim(), "Hello there.", "{delivered:?}");
    assert!(!done, "only content can match a stop string");
}

#[test]
fn a_prompt_that_closes_reasoning_starts_the_reply_in_content() {
    // Nemotron's document starts a reply in reasoning when the request does
    // not say, so only the rendered prompt's closed block says otherwise.
    let family = &FAMILIES[0];
    let parser = parser(family);
    let mut tokenizer = tokenizer(family);
    let prompt = render(&mut tokenizer, &[], None, false);
    let generated: Vec<i64> = tokenizer
        .encode_text("Hello there.")
        .expect("the answer encodes")
        .into_iter()
        .map(i64::from)
        .collect();
    let request = request(&[], json!({"chat_template_kwargs": {"enable_thinking": false}}));
    let (delivered, _) = parse(&parser, &request, &prompt, &generated);
    assert_eq!(delivered.reasoning, "", "{delivered:?}");
    assert_eq!(delivered.content.trim(), "Hello there.", "{delivered:?}");
}

#[test]
fn a_missing_format_spec_refuses_to_boot() {
    let state = Fields::from([
        ("model".to_owned(), CascadeValueType::Str("unused".to_owned())),
        (
            "artifact_path".to_owned(),
            CascadeValueType::Str("/nonexistent/artifact".to_owned()),
        ),
    ]);
    assert!(FormatSpecParser::boot(&state).is_err());
}

#[test]
fn a_constraint_the_plan_refuses_is_an_invalid_request_naming_its_field() {
    let family = &FAMILIES[0];
    let parser = parser(family);
    let tools = tools(&served(cases().remove(0), family));
    let request = request(
        &tools,
        json!({"tool_choice": {"type": "function", "function": {"name": "absent"}}}),
    );
    let Err(WorkerError::Refused {
        code: None,
        param: Some(param),
        message,
    }) = plan(&parser, &request, &prompt(family, &tools))
    else {
        panic!("a named tool the request does not offer is refused");
    };
    assert_eq!(param, "tool_choice");
    assert!(message.contains("absent"), "{message}");
    assert!(!message.starts_with("tool_choice: "), "{message}");
}

#[test]
fn the_server_tool_call_policy_reaches_the_plan() {
    let family = &FAMILIES[0];
    let mut tools = tools(&served(cases().remove(0), family));
    tools[0]["function"]["strict"] = json!(true);
    let request = request(&tools, json!({}));
    let prompt = prompt(family, &tools);

    let (held, _) = planned(&parser(family), &request, &prompt);
    let unconstrained = parser_under(
        family,
        &policy_state("tool_call_policy", "force_unconstrained"),
    );
    let (unconstrained, _) = planned(&unconstrained, &request, &prompt);
    let grammar = held.expect("the default holds a strict tool to its schema");
    assert!(grammar.contains("ratio"), "{grammar}");
    assert!(
        unconstrained.is_none_or(|grammar| !grammar.contains("ratio")),
        "force_unconstrained leaves the arguments unconstrained"
    );

    assert_eq!(constraint_policy(&Fields::new(), "tool_call_policy").unwrap(), None);
    let format = ModelFormat::from_document(FAMILIES[0].document).unwrap();
    assert!(with_policies(format, &policy_state("tool_call_policy", "strictest")).is_err());
}

/// A `response_format` asking for `schema`, with `strict` when it is set.
fn response_format(schema: &Value, strict: Option<bool>) -> String {
    let mut json_schema = json!({"name": "answer", "schema": schema});
    if let Some(strict) = strict {
        json_schema["strict"] = json!(strict);
    }
    request(
        &[],
        json!({"response_format": {"type": "json_schema", "json_schema": json_schema}}),
    )
}

#[test]
fn a_response_format_without_strict_is_held_to_its_schema() {
    let family = &FAMILIES[0];
    let schema = json!({
        "type": "object",
        "properties": {"verdict": {"type": "string", "enum": ["yes", "no"]}},
        "required": ["verdict"],
    });
    let prompt = prompt(family, &[]);
    let (grammar, _) = planned(&parser(family), &response_format(&schema, None), &prompt);
    let grammar = grammar.expect("the schema is held");
    assert!(grammar.contains("verdict"), "{grammar}");
    let (grammar, _) = planned(&parser(family), &response_format(&schema, Some(false)), &prompt);
    assert!(
        grammar.is_none_or(|grammar| !grammar.contains("verdict")),
        "a schema marked strict: false is held only to any JSON value"
    );
}

#[test]
fn a_strict_response_format_the_grammar_cannot_hold_is_refused() {
    let family = &FAMILIES[0];
    let schema = json!({
        "type": "object",
        "properties": {
            "tags": {"type": "array", "items": {"type": "string"}, "uniqueItems": true},
        },
        "required": ["tags"],
    });
    let request = response_format(&schema, Some(true));
    let prompt = prompt(family, &[]);
    let Err(WorkerError::Refused {
        param: Some(param),
        message,
        ..
    }) = plan(&parser(family), &request, &prompt)
    else {
        panic!("a keyword the grammar drops refuses the request");
    };
    assert_eq!(param, "response_format");
    assert!(message.contains("uniqueItems"), "{message}");
}

#[test]
fn the_server_response_format_policy_reaches_the_plan() {
    let family = &FAMILIES[0];
    let schema = json!({
        "type": "object",
        "properties": {"verdict": {"type": "string", "enum": ["yes", "no"]}},
        "required": ["verdict"],
    });
    let request = response_format(&schema, None);
    let prompt = prompt(family, &[]);
    let best_effort = parser_under(
        family,
        &policy_state("response_format_policy", "default_strict_false_and_best_effort"),
    );
    let (grammar, _) = planned(&best_effort, &request, &prompt);
    assert!(
        grammar.is_none_or(|grammar| !grammar.contains("verdict")),
        "default_strict_false holds a schema without strict to any JSON value"
    );
    let format = ModelFormat::from_document(family.document).unwrap();
    assert!(with_policies(format, &policy_state("response_format_policy", "strictest")).is_err());
}
