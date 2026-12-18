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
//! Plans a chat request's constraints and parses Mach's generated tokens
//! with the model's FormatSpec document.
//!
//! The orchestrator in front of Mach serves a response with the same pieces
//! used here: [`formatspec_serve::plan`] plans the grammar the engine enforces
//! and the seed the output parser starts from, [`ModelFormat`] builds that
//! parser, and [`ParsedDecoder`] folds its events into deltas. One plan feeds
//! both the engine and the parser, so the two cannot disagree.

use std::mem::take;
use std::path::Path;
use std::sync::Arc;

use formatspec::{ConstraintPolicy, ParserSeed, PromptOrigin};
use formatspec_serve::{
    tool_call_id, ChatConstraints, ConstraintError, Delta, ModelFormat, ParsedDecoder,
    StopMatcher, StreamDecoder, ToolCall, ToolCallEvent,
};
use tokenizer_models::cache::Config;
use tokenizer_models::dispatch::FamilyTokenizer;

use super::stream_metadata::StreamMetadata;
use crate::workers::{artifact_tokenizer, constraint_policy};
use crate::{
    invalid_request, register_worker, token_ids, u32_token_ids, CascadeValueType, Fields,
    RustWorker, StreamHandler, StreamMode, WorkerError, WorkerResult,
};

pub(crate) struct FormatSpecParser {
    format: ModelFormat,
    tokenizer: Arc<FamilyTokenizer>,
}

impl RustWorker for FormatSpecParser {
    fn call(&self, method: &str, args: Vec<CascadeValueType>) -> WorkerResult {
        match method {
            "plan" => self.plan(&args),
            other => Err(format!("FormatSpecParser has no scalar method {other:?}").into()),
        }
    }

    fn stream_mode(&self, method: &str) -> StreamMode {
        match method {
            "parse_stream" => StreamMode::InputOutput,
            _ => StreamMode::None,
        }
    }

    fn open_stream(
        &self,
        method: &str,
        args: Vec<CascadeValueType>,
    ) -> Result<Box<dyn StreamHandler>, WorkerError> {
        match method {
            "parse_stream" => Ok(Box::new(self.parse_stream(&args)?)),
            other => Err(format!("FormatSpecParser has no streaming-input method {other:?}").into()),
        }
    }
}

impl FormatSpecParser {
    /// Reads the format and tokenizer of the pipeline artifact `state` names,
    /// planning under the server's policies `state` carries.
    fn boot(state: &Fields) -> Result<Self, String> {
        let model = text_field(state, "model")?;
        let dir = text_field(state, "artifact_path")?;
        let dir = Path::new(&dir);
        let format = ModelFormat::from_artifact(dir)
            .map_err(|error| error.to_string())?
            .ok_or_else(|| format!("{} carries no format spec", dir.display()))?;
        let format = with_policies(format, state)?;
        // Only decoding happens here, which needs no message cache.
        let config = Config {
            enable_cache: false,
            ..Config::default()
        };
        Ok(Self {
            format,
            tokenizer: Arc::new(artifact_tokenizer(&model, Some(dir), config)?),
        })
    }

    /// Plans one chat request's constraints, as the orchestrator plans them.
    ///
    /// `args` are the request's [`ChatConstraints`] members as a JSON object
    /// and the rendered prompt's token ids. Returns the grammar wire frame for the
    /// engine (`None` for none) and the [`ParserPlan`], as JSON, that
    /// [`parse_stream`](Self::parse_stream) opens the response's parser from.
    /// A constraint the grammar cannot hold is refused as a request the
    /// client can fix.
    fn plan(&self, args: &[CascadeValueType]) -> WorkerResult {
        let [CascadeValueType::Str(request), prompt] = args else {
            return Err("plan expects (constraints JSON, prompt token ids)".into());
        };
        let request: ChatConstraints =
            serde_json::from_str(request).map_err(|error| error.to_string())?;
        let reasoning = request.reasoning_intent(
            self.tokenizer.reasoning(),
            self.tokenizer.renders_reasoning(Some(&request.kwargs())),
        );
        let plan = formatspec_serve::plan(
            &request,
            &u32_token_ids(prompt)?,
            // Read the tail as the orchestrator reads its own render. A
            // replacement template renders the same markers, and the custom
            // origin would ignore them for the document's default.
            PromptOrigin::CertifiedTemplate,
            &self.format,
            reasoning,
            false,
        )
        .map_err(|error| match error {
            ConstraintError::Param(refusal) => WorkerError::Refused {
                code: None,
                param: refusal.param().map(str::to_owned),
                message: refusal.to_string(),
            },
            other => invalid_request(other),
        })?;
        let parser: ParserPlan = (plan.seed, plan.reports_tool_calls, plan.stop);
        let parser = serde_json::to_string(&parser).map_err(|error| error.to_string())?;
        Ok(CascadeValueType::Dict(Fields::from([
            (
                "grammar".to_owned(),
                plan.grammar
                    .map_or(CascadeValueType::None, CascadeValueType::Str),
            ),
            ("parser".to_owned(), CascadeValueType::Str(parser)),
        ])))
    }

    /// Opens the parser for one response [`plan`](Self::plan) planned.
    ///
    /// `args` are the rendered prompt's token ids and the plan's `parser`.
    fn parse_stream(&self, args: &[CascadeValueType]) -> Result<ParseStream, WorkerError> {
        let [prompt, CascadeValueType::Str(parser)] = args else {
            return Err("parse_stream expects (prompt token ids, parser plan JSON)".into());
        };
        let prompt = u32_token_ids(prompt)?;
        let (seed, report_tool_calls, stop): ParserPlan =
            serde_json::from_str(parser).map_err(|error| error.to_string())?;
        let stream = StreamDecoder::new(Arc::clone(&self.tokenizer), &prompt);
        let parser = self
            .format
            .parser(&seed, stream)
            .map_err(|error| error.to_string())?;
        Ok(ParseStream {
            decoder: Some(ParsedDecoder::new(parser, report_tool_calls)),
            stops: StopMatcher::new(&stop),
            stopped: false,
            prompt_tokens: i64::try_from(prompt.len()).unwrap_or(i64::MAX),
            pending_tokens: 0,
            calls: Calls::default(),
        })
    }
}

/// What a planned response's parser opens from: the plan's seed, whether it
/// reports tool calls, and the client's stop strings it honors. Python carries
/// it as JSON it never reads.
type ParserPlan = (ParserSeed, bool, Vec<String>);

/// One response being parsed into `GenAIChunk`-shaped dicts.
struct ParseStream {
    /// `None` once [`StreamHandler::finish`] has consumed it.
    decoder: Option<ParsedDecoder>,
    /// Matches content only, as the orchestrator does, so a stop string in
    /// reasoning or tool arguments never ends the response. The Python
    /// parser matches the raw text, as MAX Serve does.
    stops: StopMatcher,
    /// A stop string matched: the response is over.
    stopped: bool,
    prompt_tokens: i64,
    /// Tokens fed since the last chunk, which the next chunk accounts for.
    pending_tokens: i64,
    calls: Calls,
}

/// The client-facing index of each call, as the orchestrator's renderer
/// numbers them.
#[derive(Default)]
struct Calls {
    next_index: i64,
    /// The call whose argument fragments are streaming.
    streaming: Option<i64>,
    /// Calls reported through their stream events.
    streamed: usize,
    /// Completed calls seen, streamed or not.
    completed: usize,
}

impl StreamHandler for ParseStream {
    fn on_next(&mut self, chunk: CascadeValueType) -> Vec<WorkerResult> {
        if StreamMetadata::from_value(&chunk).is_some() {
            return vec![Ok(chunk)];
        }
        let tokens = match token_ids(&chunk) {
            Ok(tokens) => tokens,
            Err(error) => return vec![Err(error.into())],
        };
        let mut out = Vec::new();
        for token in tokens {
            // The model generated every token it sent, so usage counts the
            // ones past a stop string too, as the Python parser does.
            self.pending_tokens += 1;
            let Some(decoder) = self.decoder.as_mut().filter(|_| !self.stopped) else {
                continue;
            };
            let Ok(token) = u32::try_from(token) else {
                return vec![Err(format!("generated token {token} is not a u32").into())];
            };
            let delta = decoder.feed(token);
            self.emit(delta, false, &mut out);
        }
        out.into_iter().map(Ok).collect()
    }

    fn finish(&mut self) -> Vec<WorkerResult> {
        let mut out = Vec::new();
        if let Some(decoder) = self.decoder.take() {
            if !self.stopped {
                self.emit(decoder.finish(), true, &mut out);
            }
        }
        // Tokens whose text never became a chunk, an EOS say, still count.
        if self.pending_tokens > 0 {
            out.push(self.chunk("text", [("text", CascadeValueType::Str(String::new()))]));
        }
        out.into_iter().map(Ok).collect()
    }

    fn is_done(&self) -> bool {
        self.stopped
    }
}

impl ParseStream {
    /// Appends the chunks one delta adds: its calls first, as the
    /// orchestrator writes them, then its reasoning and content.
    fn emit(&mut self, delta: Delta, last: bool, out: &mut Vec<CascadeValueType>) {
        let Delta {
            mut content,
            reasoning,
            tool_calls,
            tool_call_events,
            ..
        } = delta;
        for event in tool_call_events {
            self.call_event(event, out);
        }
        for call in tool_calls {
            self.completed_call(call, out);
        }
        if !reasoning.is_empty() {
            out.push(self.chunk("reasoning", [("text", CascadeValueType::Str(reasoning))]));
        }
        self.stopped = if last {
            self.stops.finish(&mut content)
        } else {
            self.stops.filter(&mut content)
        };
        if !content.is_empty() {
            out.push(self.chunk("text", [("text", CascadeValueType::Str(content))]));
        }
    }

    fn call_event(&mut self, event: ToolCallEvent, out: &mut Vec<CascadeValueType>) {
        match event {
            ToolCallEvent::Start { name } => {
                let index = self.calls.next_index;
                self.calls.next_index += 1;
                self.calls.streaming = Some(index);
                self.calls.streamed += 1;
                out.push(self.call_chunk(index, Some(name), String::new()));
            }
            ToolCallEvent::Args { fragment } => {
                if let Some(index) = self.calls.streaming {
                    out.push(self.call_chunk(index, None, fragment));
                }
            }
            ToolCallEvent::End { .. } => self.calls.streaming = None,
        }
    }

    fn completed_call(&mut self, call: ToolCall, out: &mut Vec<CascadeValueType>) {
        // A call that streamed as events already went out; its completed
        // entry is the same call.
        let streamed = self.calls.completed < self.calls.streamed;
        self.calls.completed += 1;
        if streamed {
            return;
        }
        let index = self.calls.next_index;
        self.calls.next_index += 1;
        out.push(self.call_chunk(index, Some(call.name), call.arguments));
    }

    /// The first chunk of a call carries its id and name.
    fn call_chunk(&mut self, index: i64, name: Option<String>, arguments: String) -> CascadeValueType {
        let optional =
            |value: Option<String>| value.map_or(CascadeValueType::None, CascadeValueType::Str);
        let id = name.as_ref().map(|_| tool_call_id());
        self.chunk(
            "tool_call",
            [
                ("index", CascadeValueType::Int(index)),
                ("id", optional(id)),
                ("name", optional(name)),
                ("arguments", CascadeValueType::Str(arguments)),
            ],
        )
    }

    /// One chunk's fields, carrying the tokens fed since the last chunk.
    fn chunk<const N: usize>(
        &mut self,
        kind: &str,
        fields: [(&str, CascadeValueType); N],
    ) -> CascadeValueType {
        let mut dict: Fields = fields
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect();
        dict.insert("type".to_owned(), CascadeValueType::Str(kind.to_owned()));
        dict.insert(
            "num_tokens".to_owned(),
            CascadeValueType::Int(take(&mut self.pending_tokens)),
        );
        dict.insert(
            "prompt_tokens".to_owned(),
            CascadeValueType::Int(self.prompt_tokens),
        );
        CascadeValueType::Dict(dict)
    }
}

/// The `response_format` policy when the server names none: a schema not
/// marked `strict: false` is held, and one the grammar cannot hold whole is
/// refused. That is nearer MAX Serve, which holds every schema, than
/// FormatSpec's best-effort default.
const RESPONSE_FORMAT_POLICY: ConstraintPolicy =
    ConstraintPolicy::DefaultStrictTrueAndRejectUnsupported;

/// `format` under the server's `--tool-call-policy` and
/// `--response-format-policy` that `state` carries. An unset tool-call policy
/// keeps the format's own.
fn with_policies(format: ModelFormat, state: &Fields) -> Result<ModelFormat, String> {
    let format = match constraint_policy(state, "tool_call_policy")? {
        Some(policy) => format.with_tool_call_policy(policy),
        None => format,
    };
    Ok(format.with_response_format_policy(
        constraint_policy(state, "response_format_policy")?.unwrap_or(RESPONSE_FORMAT_POLICY),
    ))
}

fn text_field(fields: &Fields, name: &str) -> Result<String, String> {
    match fields.get(name) {
        Some(CascadeValueType::Str(value)) => Ok(value.clone()),
        other => Err(format!("FormatSpecParser state needs a {name:?} string, got {other:?}")),
    }
}

register_worker!("FormatSpecParser", |state| {
    let Some(CascadeValueType::Dict(fields)) = state else {
        return Err("FormatSpecParser state must be a dict".to_owned());
    };
    FormatSpecParser::boot(&fields)
});

#[cfg(test)]
mod tests;
