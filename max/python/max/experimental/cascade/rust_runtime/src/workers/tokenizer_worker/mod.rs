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
//! The cascade tokenizer worker over the Rust tokenizer, as the orchestrator
//! in front of Mach tokenizes: chat templates, completion prompts, and
//! streaming detokenization of a model worker's token stream.

use std::collections::HashSet;
use std::mem::take;
use std::path::Path;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use futures_util::future::BoxFuture;
use futures_util::FutureExt;
use tokio::sync::Notify;

use formatspec::ConstraintPolicy;
use serde_json::{Map, Value};
use tokenizer_models::cache::Config;
use tokenizer_models::dispatch::{ChatEncodeError, FamilyTokenizer};
use tokenizer_models::incremental::{IncrementalDecoder, StreamDecode};
use tokenizer_models::take_template_rejection;

use crate::workers::stream_metadata::StreamMetadata;
use crate::workers::{artifact_tokenizer, constraint_policy};
use crate::{
    invalid_request, register_worker, u32_token_ids, CascadeValueType, Fields, RustWorker,
    StreamHandler, StreamMode, WorkerError, WorkerResult,
};

pub(crate) struct RustTokenizer {
    /// Chat encodes, one at a time: the encoder keeps a render cache it
    /// updates in place.
    encoder: Mutex<FamilyTokenizer>,
    /// Prompt encodes and every decode, which only read it, so a token
    /// stream never waits on a chat encode.
    decoder: Arc<FamilyTokenizer>,
    /// Why the worker stopped serving: a chat encode panicked, which can
    /// leave the encoder's cache half-updated.
    failure: Arc<OnceLock<String>>,
    failed: Arc<Notify>,
    /// The server's `--tool-call-policy`, which resolves each tool's `strict`
    /// before the template sees it.
    tool_call_policy: Option<ConstraintPolicy>,
}

impl RustWorker for RustTokenizer {
    fn call(&self, method: &str, args: Vec<CascadeValueType>) -> WorkerResult {
        match (method, args.as_slice()) {
            ("encode", [messages, kwargs]) => self.encode(messages, None, kwargs),
            ("encode_with_tools", [messages, tools, kwargs]) => {
                self.encode(messages, Some(self.template_tools(tools)?), kwargs)
            }
            ("encode_prompt", [CascadeValueType::Str(prompt)]) => {
                let ids = self
                    .decoder
                    .encode_prompt(prompt)
                    .map_err(|code| format!("prompt encode failed (code {code})"))?;
                Ok(token_array(ids))
            }
            ("decode", [tokens, CascadeValueType::Bool(skip_special_tokens)]) => {
                let text = self
                    .decoder
                    .decode_result(&u32_token_ids(tokens)?, *skip_special_tokens)
                    .into_string();
                Ok(CascadeValueType::Str(text))
            }
            (
                "encode" | "encode_with_tools" | "encode_prompt" | "decode",
                _,
            ) => Err(format!("RustTokenizer.{method} got the wrong arguments: {args:?}").into()),
            (other, _) => Err(format!("RustTokenizer has no method {other:?}").into()),
        }
    }

    fn stopped(&self) -> BoxFuture<'static, String> {
        let (failure, failed) = (Arc::clone(&self.failure), Arc::clone(&self.failed));
        async move {
            loop {
                if let Some(reason) = failure.get() {
                    return reason.clone();
                }
                failed.notified().await;
            }
        }
        .boxed()
    }

    fn stream_mode(&self, method: &str) -> StreamMode {
        match method {
            "decode_stream" => StreamMode::InputOutput,
            _ => StreamMode::None,
        }
    }

    fn open_stream(
        &self,
        method: &str,
        args: Vec<CascadeValueType>,
    ) -> Result<Box<dyn StreamHandler>, WorkerError> {
        let ("decode_stream", [skipped_special_ids]) = (method, args.as_slice()) else {
            return Err(format!("RustTokenizer has no streaming-input method {method:?}").into());
        };
        // `None` drops every special token; a list drops only those ids, so a
        // special token a parser reads keeps its text.
        let (skip_special_tokens, skipped) = match skipped_special_ids {
            CascadeValueType::None => (true, HashSet::new()),
            ids => (false, u32_token_ids(ids)?.into_iter().collect()),
        };
        Ok(Box::new(DecodeStream {
            tokenizer: Arc::clone(&self.decoder),
            decoder: IncrementalDecoder::new(&[], skip_special_tokens),
            skipped,
            pending: 0,
        }))
    }
}

impl RustTokenizer {
    /// Builds the tokenizer `state` names: `model`, the `artifact_path` of the
    /// pipeline artifact it is served from (or `None`), and the server's
    /// `tool_call_policy`.
    fn boot(state: &Fields) -> Result<Self, String> {
        let Some(CascadeValueType::Str(model)) = state.get("model") else {
            return Err("RustTokenizer state needs a `model` string".to_owned());
        };
        let artifact = match state.get("artifact_path") {
            None | Some(CascadeValueType::None) => None,
            Some(CascadeValueType::Str(path)) => Some(Path::new(path)),
            Some(other) => {
                return Err(format!(
                    "RustTokenizer state's artifact_path must be a string, got {other:?}"
                ))
            }
        };
        let build = || {
            artifact_tokenizer(model, artifact, Config::default())
                .map_err(|error| format!("failed to build the tokenizer for {model:?}: {error}"))
        };
        Ok(Self {
            encoder: Mutex::new(build()?),
            decoder: Arc::new(build()?),
            failure: Arc::default(),
            failed: Arc::default(),
            tool_call_policy: constraint_policy(state, "tool_call_policy")?,
        })
    }

    /// Renders `messages` through the chat template, with the generation
    /// prompt, as the standard server does.
    fn encode(
        &self,
        messages: &CascadeValueType,
        tools: Option<Vec<Value>>,
        kwargs: &CascadeValueType,
    ) -> WorkerResult {
        let kwargs = template_kwargs(kwargs)?;
        let CascadeValueType::List(messages) = messages else {
            return Err(invalid_request("messages must be a list"));
        };
        let messages = messages
            .iter()
            .map(openai_message)
            .collect::<Result<Vec<_>, _>>()?;
        // The panic is caught while the guard is held, so the lock never
        // poisons. A caller that waited here while an encode panicked reads
        // the failure only after it takes the lock, so it never encodes on a
        // broken encoder.
        let mut encoder = self.encoder.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(reason) = self.failure.get() {
            return Err(reason.clone().into());
        }
        let encoded = catch_unwind(AssertUnwindSafe(|| {
            encoder.encode_openai_chat(&messages, tools.as_deref(), true, kwargs.as_ref())
        }))
        .map_err(|payload| self.fail(&*payload))?;
        let ids = encoded
            .map_err(|error| match error {
                ChatEncodeError::Malformed(message) => invalid_request(message),
                // Read here, on the thread the template ran on.
                ChatEncodeError::Code(5) => invalid_request(
                    take_template_rejection()
                        .unwrap_or_else(|| "the chat template refused the request".to_owned()),
                ),
                ChatEncodeError::Code(code) => {
                    format!("chat-template encode failed (code {code})").into()
                }
            })?;
        Ok(token_array(ids))
    }

    /// Stops the worker after a chat encode panicked: the error the call, and
    /// every later chat encode, returns, and the reason `stopped` resolves to,
    /// so the server shuts down rather than serve from a broken encoder.
    fn fail(&self, payload: &(dyn std::any::Any + Send)) -> WorkerError {
        let message = payload
            .downcast_ref::<&str>()
            .map(|message| (*message).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a panic without a message".to_owned());
        let reason = self
            .failure
            .get_or_init(|| format!("RustTokenizer stopped: a chat encode panicked: {message}"));
        self.failed.notify_one();
        reason.clone().into()
    }

    /// The request's `GenAITool`s as a chat template takes them, each `strict`
    /// resolved under the server's policy, as MAX Serve hands them over.
    fn template_tools(&self, tools: &CascadeValueType) -> Result<Vec<Value>, WorkerError> {
        let CascadeValueType::List(tools) = tools else {
            return Err("tools must be a list".into());
        };
        tools
            .iter()
            .map(|tool| {
                let CascadeValueType::Dict(tool) = tool else {
                    return Err(format!("a tool must be a dict, got {tool:?}").into());
                };
                let requested = match tool.get("strict") {
                    Some(CascadeValueType::Bool(strict)) => Some(*strict),
                    _ => None,
                };
                let strict = match self.tool_call_policy {
                    Some(policy) => policy.resolve_strict(requested),
                    None => requested.unwrap_or(false),
                };
                let field = |key| tool.get(key).map_or(Ok(Value::Null), json);
                let parameters = match field("parameters")? {
                    Value::Null => Value::Object(Map::new()),
                    parameters => parameters,
                };
                let function = Map::from_iter([
                    ("name".to_owned(), field("name")?),
                    ("description".to_owned(), field("description")?),
                    ("parameters".to_owned(), parameters),
                    ("strict".to_owned(), Value::Bool(strict)),
                ]);
                Ok(Value::Object(Map::from_iter([
                    ("type".to_owned(), Value::from("function")),
                    ("function".to_owned(), Value::Object(function)),
                ])))
            })
            .collect()
    }
}

/// The chat-template variables the server passes itself. Hugging Face raises
/// on a repeated one, and the native renderer would overwrite it.
const SERVER_TEMPLATE_KEYWORDS: [&str; 6] = [
    "add_generation_prompt",
    "conversation",
    "return_dict",
    "return_tensors",
    "tokenize",
    "tools",
];

/// A request's `chat_template_kwargs`, refusing a variable the server sets.
fn template_kwargs(kwargs: &CascadeValueType) -> Result<Option<Map<String, Value>>, WorkerError> {
    let Value::Object(kwargs) = json(kwargs)? else {
        return Ok(None);
    };
    let taken: Vec<String> = SERVER_TEMPLATE_KEYWORDS
        .iter()
        .filter(|key| kwargs.contains_key(**key))
        .map(|key| format!("'{key}'"))
        .collect();
    if taken.is_empty() {
        return Ok(Some(kwargs));
    }
    Err(WorkerError::Refused {
        code: None,
        param: Some("chat_template_kwargs".to_owned()),
        message: format!(
            "chat_template_kwargs cannot set {}, which the server sets itself.",
            taken.join(", ")
        ),
    })
}

/// A `ChatMessage` as the OpenAI-shaped message the tokenizer reads, as the
/// standard server flattens it for a chat template: its text parts joined,
/// its tool calls with their arguments as the JSON string the client sent,
/// and a tool turn's `tool_call_id`. A message with images keeps its text
/// and image parts, in order, which chat templates render as each image's
/// placeholder; the bytes go to the model worker, which refuses a prompt
/// whose placeholders don't match its images.
fn openai_message(message: &CascadeValueType) -> Result<Value, WorkerError> {
    let CascadeValueType::Dict(fields) = message else {
        return Err(invalid_request(format!(
            "a chat message must be a dict, got {message:?}"
        )));
    };
    let mut content = String::new();
    let mut parts_in_order = Vec::new();
    let mut has_image = false;
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    let parts = match fields.get("content") {
        Some(CascadeValueType::List(parts)) => parts.as_slice(),
        None => &[],
        Some(other) => {
            return Err(invalid_request(format!(
                "message content must be a list of parts, got {other:?}"
            )))
        }
    };
    for part in parts {
        let CascadeValueType::Dict(part) = part else {
            return Err(invalid_request(format!(
                "a content part must be a dict, got {part:?}"
            )));
        };
        let text = |key| match part.get(key) {
            Some(CascadeValueType::Str(text)) => text.as_str(),
            _ => "",
        };
        let kind = match part.get("type") {
            Some(CascadeValueType::Str(kind)) => kind.as_str(),
            _ => "",
        };
        match kind {
            "text" => {
                content.push_str(text("text"));
                parts_in_order.push(Value::Object(Map::from_iter([
                    ("type".to_owned(), Value::from("text")),
                    ("text".to_owned(), Value::from(text("text"))),
                ])));
            }
            "image" => {
                has_image = true;
                parts_in_order.push(Value::Object(Map::from_iter([
                    ("type".to_owned(), Value::from("image")),
                    ("source".to_owned(), Value::from("request")),
                ])));
            }
            "reasoning" => reasoning.push_str(text("text")),
            "tool_call" => {
                let arguments = match text("arguments") {
                    "" => "{}",
                    arguments => arguments,
                };
                tool_calls.push(Value::Object(Map::from_iter([
                    ("id".to_owned(), Value::from(text("id"))),
                    ("type".to_owned(), Value::from("function")),
                    (
                        "function".to_owned(),
                        Value::Object(Map::from_iter([
                            ("name".to_owned(), Value::from(text("name"))),
                            ("arguments".to_owned(), Value::from(arguments)),
                        ])),
                    ),
                ])));
            }
            other => {
                return Err(invalid_request(format!(
                    "This tokenizer accepts text content only, got '{other}'"
                )))
            }
        }
    }
    let role = json(fields.get("role").unwrap_or(&CascadeValueType::None))?;
    let content = if has_image {
        // The renderer moves tool results into the order of the assistant's
        // calls, which would pair their images with the wrong markers.
        if role == "tool" {
            return Err(invalid_request("Images are not accepted in tool messages."));
        }
        Value::Array(parts_in_order)
    } else {
        Value::String(content)
    };
    let mut message = Map::from_iter([("role".to_owned(), role), ("content".to_owned(), content)]);
    if !tool_calls.is_empty() {
        message.insert("tool_calls".to_owned(), Value::Array(tool_calls));
    }
    if let Some(id @ CascadeValueType::Str(_)) = fields.get("tool_call_id") {
        message.insert("tool_call_id".to_owned(), json(id)?);
    }
    if !reasoning.is_empty() {
        message.insert("reasoning_content".to_owned(), Value::String(reasoning));
    }
    Ok(Value::Object(message))
}

/// A wire value as JSON, keeping each dict's key order.
fn json(value: &CascadeValueType) -> Result<Value, WorkerError> {
    Ok(match value {
        CascadeValueType::None => Value::Null,
        CascadeValueType::Bool(value) => Value::Bool(*value),
        CascadeValueType::Int(value) => Value::from(*value),
        CascadeValueType::Float(value) => Value::from(*value),
        CascadeValueType::Str(value) => Value::from(value.as_str()),
        CascadeValueType::List(items) => {
            Value::Array(items.iter().map(json).collect::<Result<_, _>>()?)
        }
        CascadeValueType::Dict(fields) => Value::Object(
            fields
                .iter()
                .map(|(key, value)| Ok((key.clone(), json(value)?)))
                .collect::<Result<_, WorkerError>>()?,
        ),
        other => return Err(format!("{other:?} is not a JSON value").into()),
    })
}

fn token_array(ids: Vec<u32>) -> CascadeValueType {
    CascadeValueType::IntArray(ids.into_iter().map(i64::from).collect())
}

/// One `decode_stream` item, shaped as the fields of the Python
/// `RawTextChunk` the consumer validates it into.
fn decoded_piece(text: String, num_tokens: i64) -> CascadeValueType {
    CascadeValueType::Dict(Fields::from([
        ("text".to_owned(), CascadeValueType::Str(text)),
        ("num_tokens".to_owned(), CascadeValueType::Int(num_tokens)),
    ]))
}

/// Incremental detokenizer for one `decode_stream` call. Emits at most one
/// piece per input chunk, and passes a metadata packet through as it is, as
/// `stream_incremental_text` does in Python.
struct DecodeStream {
    tokenizer: Arc<FamilyTokenizer>,
    decoder: IncrementalDecoder,
    /// Special tokens dropped before decoding, though still counted.
    skipped: HashSet<u32>,
    /// Tokens consumed since the last piece. A token held back mid-character
    /// emits nothing, so its count belongs to the piece that completes it,
    /// and the counts sum to the exact total.
    pending: i64,
}

impl StreamHandler for DecodeStream {
    fn on_next(&mut self, chunk: CascadeValueType) -> Vec<WorkerResult> {
        if StreamMetadata::from_value(&chunk).is_some() {
            return vec![Ok(chunk)];
        }
        let tokens = match u32_token_ids(&chunk) {
            Ok(tokens) => tokens,
            Err(error) => return vec![Err(error.into())],
        };
        let mut text = String::new();
        for token in tokens {
            self.pending += 1;
            if !self.skipped.contains(&token) {
                text.push_str(&self.decoder.step(&*self.tokenizer, token));
            }
        }
        if text.is_empty() {
            Vec::new()
        } else {
            vec![Ok(decoded_piece(text, take(&mut self.pending)))]
        }
    }

    fn finish(&mut self) -> Vec<WorkerResult> {
        // Flush a tail held back mid-character. A count with no text, the
        // trailing EOS, still has to reach the consumer.
        let tail = self.decoder.finish(&*self.tokenizer);
        let pending = take(&mut self.pending);
        if tail.is_empty() && pending == 0 {
            Vec::new()
        } else {
            vec![Ok(decoded_piece(tail, pending))]
        }
    }
}

register_worker!("RustTokenizer", |state| {
    let Some(CascadeValueType::Dict(fields)) = state else {
        return Err("RustTokenizer state must be a dict".to_owned());
    };
    RustTokenizer::boot(&fields)
});

#[cfg(test)]
mod tests;
