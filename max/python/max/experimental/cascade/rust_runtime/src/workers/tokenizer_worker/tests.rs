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
use serde_json::json;
use tokenizer_models::dispatch::{for_model, BuildMode};

use super::*;

fn str_value(value: &str) -> CascadeValueType {
    CascadeValueType::Str(value.to_owned())
}

fn fields<const N: usize>(items: [(&str, CascadeValueType); N]) -> CascadeValueType {
    CascadeValueType::Dict(
        items
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect(),
    )
}

fn tokenizer_under(model: &str, policy: Option<&str>) -> RustTokenizer {
    let state = Fields::from([
        ("model".to_owned(), str_value(model)),
        ("artifact_path".to_owned(), CascadeValueType::None),
        (
            "tool_call_policy".to_owned(),
            policy.map_or(CascadeValueType::None, str_value),
        ),
    ]);
    RustTokenizer::boot(&state).expect("the tokenizer builds")
}

fn tokenizer(model: &str) -> RustTokenizer {
    tokenizer_under(model, None)
}

/// What the crate encodes the OpenAI-shaped `messages` to, the reference the
/// worker's conversion must reach.
fn reference(
    model: &str,
    messages: &serde_json::Value,
    tools: Option<&[serde_json::Value]>,
    kwargs: Option<&serde_json::Value>,
) -> Vec<i64> {
    let messages = messages.as_array().expect("a list");
    for_model(model, Config::default(), BuildMode::Auto)
        .expect("the tokenizer builds")
        .encode_openai_chat(messages, tools, true, kwargs.and_then(|kwargs| kwargs.as_object()))
        .expect("the reference encodes")
        .into_iter()
        .map(i64::from)
        .collect()
}

fn ids(result: WorkerResult) -> Vec<i64> {
    match result {
        Ok(CascadeValueType::IntArray(ids)) => ids,
        other => panic!("expected token ids, got {other:?}"),
    }
}

fn text_part(text: &str) -> CascadeValueType {
    fields([("type", str_value("text")), ("text", str_value(text))])
}

/// A `ChatMessage` dump: a role and its content parts.
fn message(role: &str, parts: Vec<CascadeValueType>) -> CascadeValueType {
    fields([
        ("role", str_value(role)),
        ("content", CascadeValueType::List(parts)),
        ("tool_call_id", CascadeValueType::None),
    ])
}

fn encode(worker: &RustTokenizer, messages: Vec<CascadeValueType>) -> Vec<i64> {
    ids(worker.call(
        "encode",
        vec![CascadeValueType::List(messages), CascadeValueType::None],
    ))
}

fn prompt(worker: &RustTokenizer, text: &str) -> Vec<i64> {
    ids(worker.call("encode_prompt", vec![str_value(text)]))
}

fn decode(worker: &RustTokenizer, ids: &[i64], skip_special_tokens: bool) -> String {
    match worker.call(
        "decode",
        vec![
            CascadeValueType::IntArray(ids.to_vec()),
            CascadeValueType::Bool(skip_special_tokens),
        ],
    ) {
        Ok(CascadeValueType::Str(text)) => text,
        other => panic!("expected text, got {other:?}"),
    }
}

#[test]
fn a_prompt_gets_the_bos_its_checkpoint_adds() {
    assert_eq!(prompt(&tokenizer("gemma-4"), "hello world"), [23391, 1902]);
    assert_eq!(
        prompt(&tokenizer("meta-llama/Llama-3.1-8B-Instruct"), "hello world"),
        [128_000, 15_339, 1_917]
    );
}

#[test]
fn decode_round_trips_multibyte_text() {
    for model in ["gemma-4", "kimi-k2"] {
        let worker = tokenizer(model);
        let ids = prompt(&worker, "日本語 🚀 café");
        assert_eq!(decode(&worker, &ids, true), "日本語 🚀 café", "{model}");
        assert_eq!(decode(&worker, &ids, false), "日本語 🚀 café", "{model}");
    }
}

#[test]
fn a_chat_encodes_as_the_crate_renders_its_openai_shape() {
    let worker = tokenizer("gemma-4");
    let got = encode(
        &worker,
        vec![message("user", vec![text_part("hello "), text_part("world")])],
    );
    let want = reference(
        "gemma-4",
        &json!([{"role": "user", "content": "hello world"}]),
        None,
        None,
    );
    assert_eq!(got, want);
}

/// A replayed tool call keeps its arguments as the JSON string the client
/// sent, and the tool turn its `tool_call_id`, as the standard server
/// flattens them.
#[test]
fn a_tool_history_reaches_the_template() {
    let call = fields([
        ("type", str_value("tool_call")),
        ("index", CascadeValueType::Int(0)),
        ("id", str_value("call_0")),
        ("name", str_value("lookup")),
        ("arguments", str_value(r#"{"city": "Zürich"}"#)),
    ]);
    let empty_call = fields([
        ("type", str_value("tool_call")),
        ("id", CascadeValueType::None),
        ("name", str_value("now")),
        ("arguments", CascadeValueType::None),
    ]);
    let tool = fields([
        ("role", str_value("tool")),
        ("content", CascadeValueType::List(vec![text_part("sunny")])),
        ("tool_call_id", str_value("call_0")),
    ]);
    let messages = vec![
        message("user", vec![text_part("weather?")]),
        message("assistant", vec![call, empty_call]),
        tool,
    ];
    let want = json!([
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_0", "type": "function",
             "function": {"name": "lookup", "arguments": "{\"city\": \"Zürich\"}"}},
            {"id": "", "type": "function", "function": {"name": "now", "arguments": "{}"}},
        ]},
        {"role": "tool", "content": "sunny", "tool_call_id": "call_0"},
    ]);
    for model in ["kimi-k2", "google/gemma-4-31B-it", "deepseek-ai/DeepSeek-V4.1-Flash"] {
        let got = encode(&tokenizer(model), messages.clone());
        assert_eq!(got, reference(model, &want, None, None), "{model}");
    }
}

#[test]
fn reasoning_parts_become_reasoning_content() {
    let model = "Qwen/Qwen3.8-27B";
    let reasoning = fields([("type", str_value("reasoning")), ("text", str_value("hmm"))]);
    let got = encode(
        &tokenizer(model),
        vec![
            message("user", vec![text_part("hi")]),
            message("assistant", vec![reasoning, text_part("hello")]),
            message("user", vec![text_part("again")]),
        ],
    );
    let want = json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello", "reasoning_content": "hmm"},
        {"role": "user", "content": "again"},
    ]);
    assert_eq!(got, reference(model, &want, None, None));
}

#[test]
fn chat_template_kwargs_reach_the_template() {
    let model = "Qwen/Qwen3.8-27B";
    let worker = tokenizer(model);
    let messages = vec![message("user", vec![text_part("hi")])];
    let thinking_off = fields([("enable_thinking", CascadeValueType::Bool(false))]);
    let got = ids(worker.call(
        "encode",
        vec![CascadeValueType::List(messages.clone()), thinking_off],
    ));
    let want = reference(
        model,
        &json!([{"role": "user", "content": "hi"}]),
        None,
        Some(&json!({"enable_thinking": false})),
    );
    assert_eq!(got, want);
    assert_ne!(got, encode(&worker, messages));
}

#[test]
fn a_kwarg_the_server_sets_is_refused() {
    let kwargs = fields([
        ("tools", CascadeValueType::List(Vec::new())),
        ("tokenize", CascadeValueType::Bool(false)),
    ]);
    let error = tokenizer("gemma-4")
        .call(
            "encode",
            vec![
                CascadeValueType::List(vec![message("user", vec![text_part("hi")])]),
                kwargs,
            ],
        )
        .expect_err("refused");
    assert_eq!(
        error,
        WorkerError::Refused {
            code: None,
            param: Some("chat_template_kwargs".to_owned()),
            message: "chat_template_kwargs cannot set 'tokenize', 'tools', which the server \
                      sets itself."
                .to_owned(),
        }
    );
}

/// A part no template renders is the request's fault.
#[test]
fn a_part_the_template_cannot_render_is_refused() {
    let error = tokenizer("gemma-4")
        .call(
            "encode",
            vec![
                CascadeValueType::List(vec![message(
                    "user",
                    vec![fields([("type", str_value("video"))])],
                )]),
                CascadeValueType::None,
            ],
        )
        .expect_err("refused");
    assert!(matches!(error, WorkerError::Refused { .. }), "{error:?}");
    assert!(error.to_string().contains("text content only"), "{error}");
}

/// Each image renders as the family's placeholder, in order, and a tool
/// turn's image is refused.
#[test]
fn images_render_as_the_family_placeholder() {
    let model = "google/gemma-4-31B-it";
    let worker = tokenizer(model);
    let image = || fields([("type", str_value("image"))]);
    let ids = encode(
        &worker,
        vec![message("user", vec![text_part("a"), image(), text_part("b"), image()])],
    );
    let placeholder = for_model(model, Config::default(), BuildMode::Auto)
        .unwrap()
        .special_token_ids()
        .expect("gemma 4 has specials")["<|image|>"];
    assert_eq!(ids.iter().filter(|&&id| id == i64::from(placeholder)).count(), 2);
    let tool = fields([
        ("role", str_value("tool")),
        ("content", CascadeValueType::List(vec![image()])),
        ("tool_call_id", str_value("c")),
    ]);
    let error = worker
        .call("encode", vec![CascadeValueType::List(vec![tool]), CascadeValueType::None])
        .expect_err("refused");
    assert!(error.to_string().contains("tool messages"), "{error}");
}

/// A `GenAITool` dump, its schema's properties in `order`.
fn tool(strict: Option<bool>, order: [&str; 2]) -> CascadeValueType {
    let property = || fields([("type", str_value("string"))]);
    fields([
        ("name", str_value("lookup")),
        ("description", str_value("Looks it up.")),
        ("strict", strict.map_or(CascadeValueType::None, CascadeValueType::Bool)),
        (
            "parameters",
            fields([
                ("type", str_value("object")),
                (
                    "properties",
                    fields([(order[0], property()), (order[1], property())]),
                ),
            ]),
        ),
    ])
}

fn encode_with_tools(worker: &RustTokenizer, tools: Vec<CascadeValueType>) -> Vec<i64> {
    ids(worker.call(
        "encode_with_tools",
        vec![
            CascadeValueType::List(vec![message("user", vec![text_part("hi")])]),
            CascadeValueType::List(tools),
            CascadeValueType::None,
        ],
    ))
}

/// Tools render as the standard server hands them to a template, `strict`
/// resolved under the server's policy and the schema in the request's order.
#[test]
fn tools_render_under_the_tool_call_policy() {
    // Llama 3 writes each tool with `tojson`, so the schema's key order shows.
    let model = "meta-llama/Llama-3.1-8B-Instruct";
    let rendered = |strict: bool, order: [&str; 2]| {
        let schema = json!({
            "type": "object",
            "properties": {order[0]: {"type": "string"}, order[1]: {"type": "string"}},
        });
        reference(
            model,
            &json!([{"role": "user", "content": "hi"}]),
            Some(&[json!({"type": "function", "function": {
                "name": "lookup", "description": "Looks it up.",
                "parameters": schema, "strict": strict,
            }})]),
            None,
        )
    };
    let worker = tokenizer(model);
    assert_eq!(
        encode_with_tools(&worker, vec![tool(None, ["city", "day"])]),
        rendered(false, ["city", "day"])
    );
    assert_eq!(
        encode_with_tools(&worker, vec![tool(Some(true), ["day", "city"])]),
        rendered(true, ["day", "city"])
    );
    assert_ne!(rendered(true, ["city", "day"]), rendered(true, ["day", "city"]));
    let forced = tokenizer_under(model, Some("force_strict_false"));
    assert_eq!(
        encode_with_tools(&forced, vec![tool(Some(true), ["city", "day"])]),
        rendered(false, ["city", "day"])
    );
}

#[test]
fn call_names_the_method_it_cannot_serve() {
    let worker = tokenizer("gemma-4");
    let unknown = worker.call("bogus", Vec::new()).expect_err("unknown");
    assert!(unknown.to_string().contains("no method"), "{unknown}");
    let misused = worker
        .call("decode", vec![CascadeValueType::Bool(true)])
        .expect_err("wrong arguments");
    assert!(misused.to_string().contains("wrong arguments"), "{misused}");
    let negative = worker
        .call(
            "decode",
            vec![CascadeValueType::IntArray(vec![-1]), CascadeValueType::Bool(true)],
        )
        .expect_err("not a vocabulary index");
    assert!(negative.to_string().contains("not a u32"), "{negative}");
}

/// Each piece's text and token count.
fn pieces(results: Vec<WorkerResult>) -> Vec<(String, i64)> {
    results
        .into_iter()
        .map(|result| {
            let Ok(CascadeValueType::Dict(fields)) = result else {
                panic!("expected a piece, got {result:?}");
            };
            match (fields.get("text"), fields.get("num_tokens")) {
                (Some(CascadeValueType::Str(text)), Some(CascadeValueType::Int(count))) => {
                    (text.clone(), *count)
                }
                _ => panic!("expected text and num_tokens, got {fields:?}"),
            }
        })
        .collect()
}

/// Feeds `chunks` through one `decode_stream`.
fn decode_stream(
    worker: &RustTokenizer,
    skipped_special_ids: CascadeValueType,
    chunks: Vec<CascadeValueType>,
) -> Vec<(String, i64)> {
    let mut stream = worker
        .open_stream("decode_stream", vec![skipped_special_ids])
        .unwrap_or_else(|error| panic!("the stream opens: {error}"));
    let mut results = Vec::new();
    for chunk in chunks {
        results.extend(stream.on_next(chunk));
    }
    results.extend(stream.finish());
    pieces(results)
}

/// A piece per chunk, multibyte characters held back until complete, and
/// counts that sum to every token fed, as `stream_incremental_text` does.
#[test]
fn decode_stream_emits_a_piece_per_chunk() {
    let worker = tokenizer("gemma-4");
    let text = "日本語 🚀 café";
    let ids = prompt(&worker, text);
    let one_by_one = decode_stream(
        &worker,
        CascadeValueType::None,
        ids.iter().map(|&id| CascadeValueType::Int(id)).collect(),
    );
    assert_eq!(one_by_one.iter().map(|(text, _)| text.as_str()).collect::<String>(), text);
    assert_eq!(one_by_one.iter().map(|(_, count)| count).sum::<i64>(), ids.len() as i64);

    let whole = decode_stream(
        &worker,
        CascadeValueType::None,
        vec![CascadeValueType::IntArray(ids.clone())],
    );
    assert_eq!(whole, [(text.to_owned(), ids.len() as i64)]);
}

/// `None` drops every special token; a list drops only those, still counting
/// them, so a special token a parser reads keeps its text.
#[test]
fn decode_stream_drops_the_special_tokens_it_is_told_to() {
    let worker = tokenizer("google/gemma-4-31B-it");
    let specials = for_model("google/gemma-4-31B-it", Config::default(), BuildMode::Auto)
        .unwrap()
        .special_token_ids()
        .expect("gemma 4 has specials")
        .clone();
    let (bos, eos) = (i64::from(specials["<bos>"]), i64::from(specials["<eos>"]));
    let mut ids = vec![bos];
    ids.extend(prompt(&worker, "hi"));
    ids.push(eos);
    let text = |skipped| {
        let pieces = decode_stream(&worker, skipped, vec![CascadeValueType::IntArray(ids.clone())]);
        assert_eq!(pieces.iter().map(|(_, count)| count).sum::<i64>(), ids.len() as i64);
        pieces.into_iter().map(|(text, _)| text).collect::<String>()
    };
    assert_eq!(text(CascadeValueType::None), "hi");
    assert_eq!(
        text(CascadeValueType::List(vec![CascadeValueType::Int(bos)])),
        "hi<eos>"
    );
}

/// The trailing EOS decodes to nothing and is still counted.
#[test]
fn decode_stream_counts_a_trailing_token_with_no_text() {
    let worker = tokenizer("gemma-4");
    let mut ids = prompt(&worker, "hello world");
    ids.push(
        (0..256)
            .find(|&id| decode(&worker, &[id], true).is_empty())
            .expect("a token decodes to no text"),
    );
    let pieces = decode_stream(
        &worker,
        CascadeValueType::None,
        ids.iter().map(|&id| CascadeValueType::Int(id)).collect(),
    );
    assert_eq!(pieces.last(), Some(&(String::new(), 1)));
    assert_eq!(pieces.iter().map(|(_, count)| count).sum::<i64>(), ids.len() as i64);
}

#[test]
fn boot_needs_a_model() {
    let error = RustTokenizer::boot(&Fields::new()).err().expect("refused");
    assert!(error.contains("`model`"), "{error}");
}

/// The model worker's metadata packet passes through as it is, between the
/// pieces of the tokens around it.
#[test]
fn decode_stream_passes_the_metadata_packet_through() {
    use crate::workers::stream_metadata::{FinishReason, StreamMetadata};

    let worker = tokenizer("gemma-4");
    let packet: CascadeValueType = StreamMetadata {
        cached_prompt_tokens: Some(3),
        finish_reason: Some(FinishReason::Stop),
    }
    .into();
    let mut stream = worker
        .open_stream("decode_stream", vec![CascadeValueType::None])
        .unwrap_or_else(|error| panic!("the stream opens: {error}"));
    let ids = prompt(&worker, "hello world");
    let mut out = stream.on_next(CascadeValueType::IntArray(ids));
    out.extend(stream.on_next(packet.clone()));
    let [Ok(_text), Ok(passed)] = out.as_slice() else {
        panic!("expected a piece and the packet, got {out:?}");
    };
    assert_eq!(StreamMetadata::from_value(passed), StreamMetadata::from_value(&packet));
}

/// A chat encode that panicked can leave the encoder's cache half-updated, so
/// the worker stops: later chat encodes return the reason, decodes keep their
/// own instance, and `stopped` resolves so the server shuts down.
#[tokio::test]
async fn a_panicked_chat_encode_stops_the_worker() {
    let worker = tokenizer("google/gemma-4-31B-it");
    let user = message("user", vec![text_part("hi")]);
    let ids = ids(worker.call(
        "encode",
        vec![CascadeValueType::List(vec![user.clone()]), CascadeValueType::None],
    ));
    let error = worker.fail(&"boom");
    assert!(error.to_string().contains("boom"), "{error}");
    let error = worker
        .call("encode", vec![CascadeValueType::List(vec![user]), CascadeValueType::None])
        .expect_err("a stopped worker refuses chat encodes");
    assert!(error.to_string().contains("a chat encode panicked: boom"), "{error}");
    let token_ids = CascadeValueType::List(ids.into_iter().map(CascadeValueType::Int).collect());
    assert!(worker.call("decode", vec![token_ids, CascadeValueType::Bool(true)]).is_ok());
    let reason = tokio::time::timeout(std::time::Duration::from_secs(5), worker.stopped())
        .await
        .expect("stopped resolves");
    assert!(reason.contains("boom"), "{reason}");
}
