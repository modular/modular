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
//! Binding one model's output format: selecting the FormatSpec document it is
//! served under, planning a request's decoding constraints against it, and
//! running the per-request output parser over the tokens that come back.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};

use formatspec::{
    ArgumentSyntax, ConstraintPolicy, ConstraintRequest, Constraints, FormatSpec,
    InitialReasoningState, ParserSeed, ParserSupportError, PlanError, PlanOptions, PromptContext,
    SpecId, SpecJsonError,
    events::{Event, Piece, StreamingParser},
    specs,
};

use crate::{artifact::Artifact, stream::StreamDecoder};

/// Names that select another name's document.
///
/// Go's `specAliases`. `qwen3_8` is a second checkpoint served by the Qwen 3.5
/// surface, not a document of its own — `formatspec::specs` exposes no Qwen 3.8
/// const and `specs/` holds no Qwen 3.8 file. A resolver that mapped a name
/// straight to a const would accept `--format-spec qwen3_8` at startup and then
/// fail to find anything to serve it with.
const ALIASES: [(&str, &str); 1] = [("qwen3_8", "qwen3_5")];

/// Every name `--format-spec` accepts: the shipped documents plus the aliases,
/// sorted so the list reads the same in the unknown-name refusal.
#[must_use]
pub fn spec_names() -> Vec<&'static str> {
    let mut names: Vec<&str> = specs::ALL
        .iter()
        .map(|(name, _)| *name)
        .chain(ALIASES.iter().map(|(alias, _)| *alias))
        .collect();
    names.sort_unstable();
    names
}

/// Resolves aliases against the shared catalog so hosts use the same documents.
fn shipped_document(name: &str) -> Option<&'static str> {
    let name = ALIASES
        .iter()
        .find(|(alias, _)| *alias == name)
        .map_or(name, |(_, target)| *target);
    specs::ALL
        .iter()
        .find(|(shipped, _)| *shipped == name)
        .map(|(_, document)| *document)
}

/// What resolving a model's format spec failed with.
///
/// Every variant is fatal at startup. Go treats a spec it cannot load the same
/// way, in `buildGRPCProfileExecutor`, and the alternative is worse than not
/// starting: a request that asked for a schema or a tool call would be
/// answered unconstrained, which is a 200 carrying the wrong thing.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum FormatError {
    /// `--format-spec` named a document this binary does not ship.
    #[error("unknown format spec {name:?}; available: {available}")]
    UnknownSpec {
        /// The name that was asked for.
        name: String,
        /// The names that exist, comma-separated.
        available: String,
    },
    /// `--format-spec-path` named a file that could not be read.
    #[error("reading --format-spec-path {path:?}: {source}")]
    ReadPath {
        /// The path that was asked for.
        path: String,
        /// What reading it failed with.
        source: std::io::Error,
    },
    /// The document does not deserialize, or does not validate.
    #[error("registering format spec: {0}")]
    Invalid(#[from] SpecJsonError),
    /// `--pipeline-artifact` named an artifact whose format spec could not be
    /// read, or whose files do not match their recorded sha256.
    #[error("reading --pipeline-artifact {path:?}: {reason}")]
    Artifact {
        /// The artifact directory that was asked for.
        path: String,
        /// What reading it failed with.
        reason: String,
    },
}

/// Plans one request's decoding constraints against its model's resolved
/// format spec.
///
/// The seam over `formatspec::plan_constraints_with` with the spec already
/// bound. [`ModelFormat`] is the implementor: resolving which document a model
/// is served under, and what a model with none does, is its.
///
/// The options say how far the plan may relax a tool's schema rather than
/// refuse the request: under
/// [`PlanOptions::relaxed`](formatspec::PlanOptions::relaxed) a tool whose
/// parameter schema the strict plan cannot hold exactly is served best effort
/// and reported, and under
/// [`PlanOptions::strict`](formatspec::PlanOptions::strict) it is refused.
pub trait Planner: Send + Sync {
    /// The grammar payload and parser seed for one request.
    ///
    /// # Errors
    ///
    /// Whatever folding this request's grammar failed with.
    fn plan_constraints(
        &self,
        request: &ConstraintRequest<'_>,
        prompt: &PromptContext<'_>,
        options: &PlanOptions,
    ) -> Result<Constraints, PlanError>;

    /// Whether the open-tools re-plan can change a frame this planner plans.
    ///
    /// `parameter_tags`, non-channelled `namespace_xml` and Harmony surfaces
    /// can replace tool schemas with opened arguments after a compiler
    /// refusal.
    /// [`ModelFormat`] answers from its resolved spec.
    fn opens_tool_arguments(&self) -> bool;

    /// Whether the open-tools re-plan can drop the grammar altogether,
    /// serving a request that promises nothing without one, as a Harmony
    /// surface does: then a grammar failure on any request that carries one
    /// has a different frame a retry could send.
    fn replans_without_grammar(&self) -> bool {
        false
    }

    /// The tool-call policy every request is planned under. It decides which
    /// tools the grammar holds to their schema and which of those the request
    /// is refused rather than served best effort for, so a host reads it for
    /// both the plan and its admission.
    fn tool_call_policy(&self) -> ConstraintPolicy;

    /// The policy every `response_format` is planned under, read against the
    /// request's `json_schema.strict` as `held_schema` says. Only a
    /// `_reject_unsupported` policy refuses a keyword the grammar cannot hold.
    fn response_format_policy(&self) -> ConstraintPolicy;
}

/// One model's resolved output format: the spec document every request to it
/// is planned and parsed against.
///
/// Go's `modelformat.Format`, which holds a `formatspec.SpecID` because its
/// parser lives behind CGO and is addressed by id through a registry. This
/// holds the validated spec itself, and keeps the id beside it because the id
/// is what identifies a document across hosts and what Go's bring-up log
/// reports as `spec_id`.
///
/// Built once at startup and shared by every request. The mutable per-request
/// state is [`OutputParser`], which this hands out one of per stream.
#[derive(Debug)]
pub struct ModelFormat {
    spec: FormatSpec,
    id: SpecId,
    /// The spec's structural marker token ids, derived once here rather than
    /// per request: `marker_ids` walks the whole document and the answer is a
    /// property of it.
    ///
    /// `Arc` rather than a `&BTreeSet` borrowed from this format, and the
    /// reason is ownership rather than the copy — a spec has on the order of
    /// ten marker ids, so handing each request its own set would cost nothing
    /// worth naming. [`OutputParser`] has to be `'static`: DISTINF-307 holds
    /// one across awaits in a stream state machine, and a borrow would put
    /// this format's lifetime on every per-request parser. Simplifying it
    /// into one compiles here and fails there.
    markers: Arc<BTreeSet<u32>>,
    /// `--tool-call-policy`.
    tool_call_policy: ConstraintPolicy,
    /// `--response-format-policy`.
    response_format_policy: ConstraintPolicy,
}

impl ModelFormat {
    /// The format the `--format-spec` / `--format-spec-path` pair selects, or
    /// `None` when neither is set — the plain-decode deployment, which plans
    /// no constraints.
    ///
    /// Go's `resolveFormatSpecDocument` followed by its `RegisterSpec`. The
    /// empty string stands for "flag absent" on both sides, because that is
    /// what the parsed flags hold; the two are mutually exclusive and the
    /// config layer refuses the pair, so the precedence here only decides what
    /// a caller that skipped that check gets, and it is Go's.
    ///
    /// # Errors
    ///
    /// [`FormatError::UnknownSpec`] for a name outside [`spec_names`],
    /// [`FormatError::ReadPath`] for a path that cannot be read, and
    /// [`FormatError::Invalid`] for a document that does not validate.
    pub fn resolve(name: &str, path: &str) -> Result<Option<ModelFormat>, FormatError> {
        if !name.is_empty() {
            let document = shipped_document(name).ok_or_else(|| FormatError::UnknownSpec {
                name: name.to_owned(),
                available: spec_names().join(", "),
            })?;
            return ModelFormat::from_document(document).map(Some);
        }
        if !path.is_empty() {
            let document =
                std::fs::read_to_string(path).map_err(|error| FormatError::ReadPath {
                    path: path.to_owned(),
                    source: error,
                })?;
            return ModelFormat::from_document(&document).map(Some);
        }
        Ok(None)
    }

    /// The format the pipeline artifact at `dir` carries, or `None` when its
    /// export named no format spec, the plain-decode deployment.
    ///
    /// `artifact.json` and the document it names must both hash to the sha256
    /// `metadata.json` records, so a spec edited after export is refused
    /// rather than served.
    ///
    /// # Errors
    ///
    /// [`FormatError::Artifact`] for an artifact that cannot be read or does
    /// not match its checksums, and [`FormatError::Invalid`] for a document
    /// that does not validate.
    pub fn from_artifact(dir: &Path) -> Result<Option<ModelFormat>, FormatError> {
        let fail = |reason: String| FormatError::Artifact {
            path: dir.display().to_string(),
            reason,
        };
        let artifact = Artifact::open(dir).map_err(fail)?;
        let Some(section) = artifact.section("format_spec") else {
            return Ok(None);
        };
        let name = section
            .get("document")
            .and_then(|document| document.get("$file"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| fail("format_spec.document is not a file".to_owned()))?;
        let document = String::from_utf8(artifact.read(name).map_err(fail)?)
            .map_err(|error| fail(format!("{name}: {error}")))?;
        ModelFormat::from_document(&document).map(Some)
    }

    /// The format for one spec document, wherever the bytes came from.
    ///
    /// # Errors
    ///
    /// [`FormatError::Invalid`] if the document does not deserialize or does
    /// not pass the crate's cross-field validation.
    pub fn from_document(document: &str) -> Result<ModelFormat, FormatError> {
        // Parsed before it is validated so that the id and the spec read the
        // same bytes, and so malformed JSON has one home rather than an
        // unreachable second one after validation has already accepted it.
        let parsed: serde_json::Value = serde_json::from_str(document)
            .map_err(|error| SpecJsonError::Malformed(error.to_string()))?;
        let spec = formatspec::spec_from_json(document)?;
        let markers = Arc::new(formatspec::marker_ids(&spec));
        Ok(ModelFormat {
            id: SpecId::of(&parsed),
            spec,
            markers,
            tool_call_policy: formatspec::DEFAULT_TOOL_CALL_POLICY,
            response_format_policy: formatspec::DEFAULT_RESPONSE_FORMAT_POLICY,
        })
    }

    /// This format with every request planned under `policy`, the
    /// `--tool-call-policy`;
    /// [`DEFAULT_TOOL_CALL_POLICY`](formatspec::DEFAULT_TOOL_CALL_POLICY) until
    /// set.
    #[must_use]
    pub fn with_tool_call_policy(self, policy: ConstraintPolicy) -> ModelFormat {
        ModelFormat {
            tool_call_policy: policy,
            ..self
        }
    }

    /// This format with every `response_format` planned under `policy`, the
    /// `--response-format-policy`; its
    /// [default](formatspec::DEFAULT_RESPONSE_FORMAT_POLICY) until set.
    #[must_use]
    pub fn with_response_format_policy(self, policy: ConstraintPolicy) -> ModelFormat {
        ModelFormat {
            response_format_policy: policy,
            ..self
        }
    }

    /// This document's content id: the digest that says two hosts hold the
    /// same surface.
    #[must_use]
    pub fn spec_id(&self) -> SpecId {
        self.id
    }
}

impl Planner for ModelFormat {
    fn plan_constraints(
        &self,
        request: &ConstraintRequest<'_>,
        prompt: &PromptContext<'_>,
        options: &PlanOptions,
    ) -> Result<Constraints, PlanError> {
        formatspec::plan_constraints_with(&self.spec, request, prompt, options)
    }

    fn opens_tool_arguments(&self) -> bool {
        self.spec.argument_syntax() == ArgumentSyntax::ParameterTags
            || matches!(self.spec.envelope(), formatspec::Envelope::Harmony(_))
            || (self.spec.argument_syntax() == ArgumentSyntax::NamespaceXml
                && !matches!(self.spec.envelope(), formatspec::Envelope::Channel(_)))
    }

    fn replans_without_grammar(&self) -> bool {
        matches!(self.spec.envelope(), formatspec::Envelope::Harmony(_))
    }

    fn tool_call_policy(&self) -> ConstraintPolicy {
        self.tool_call_policy
    }

    fn response_format_policy(&self) -> ConstraintPolicy {
        self.response_format_policy
    }
}

/// One response stream's output parser: the incremental detokenizer and the
/// spec's streaming parser, driven together.
///
/// **One per request, owned by the stream state that drives it, dropped at end
/// of stream.** It is per-stream mutable state with no shareable part, so
/// pooling or sharing one would need a lock and buy nothing — the same rule
/// [`StreamDecoder`] follows, and the same one the [`Planner`] seam implies for
/// the plan whose seed opens this. The marker set is the exception and is
/// shared read-only from the [`ModelFormat`] that handed this out.
pub struct OutputParser {
    decoder: StreamDecoder,
    parser: Box<dyn StreamingParser>,
    markers: Arc<BTreeSet<u32>>,
    starts_in_reasoning: bool,
    streams_tool_arguments: bool,
}

impl ModelFormat {
    /// The output parser for one response stream.
    ///
    /// `seed` must be the one [`plan_constraints`](Planner::plan_constraints)
    /// returned for this request — it carries the resolved reasoning state the
    /// grammar was folded under, so a parser seeded with anything else reads a
    /// stream the mask did not shape. `decoder` must be seeded with the same
    /// prompt the engine generated from ([`StreamDecoder::new`]): on a surface
    /// whose turn only text delimits, the parser reads that prompt's tail to
    /// learn which message the output continues.
    ///
    /// # Errors
    ///
    /// [`ParserSupportError`] for a spec whose tool-call topology or argument
    /// syntax the crate does not walk yet. Per request rather than at startup
    /// because the answer depends on the seed: a request that parses no tool
    /// calls takes the content-only parser whatever the document's topology
    /// is.
    pub fn parser(
        &self,
        seed: &ParserSeed,
        decoder: StreamDecoder,
    ) -> Result<OutputParser, ParserSupportError> {
        let parser = formatspec::parser_after(&self.spec, seed, decoder.prompt_len(), |tokens| {
            decoder.prompt_tail(tokens)
        })?;
        Ok(OutputParser {
            parser,
            markers: Arc::clone(&self.markers),
            starts_in_reasoning: seed.initial_state == InitialReasoningState::Active,
            streams_tool_arguments: formatspec::streams_tool_arguments(&self.spec),
            decoder,
        })
    }
}

impl OutputParser {
    /// Whether the plan resolved this stream to begin inside a reasoning
    /// block, which is where a token that emits no text belongs until the
    /// stream says otherwise.
    #[must_use]
    pub(crate) fn starts_in_reasoning(&self) -> bool {
        self.starts_in_reasoning
    }

    /// Whether the parser sends a call's arguments in fragments as its body
    /// decodes, rather than whole when the call closes.
    #[must_use]
    pub(crate) fn streams_tool_arguments(&self) -> bool {
        self.streams_tool_arguments
    }

    /// Feeds one generated token id, returning the events it completed.
    ///
    /// Empty is the ordinary answer: a token that only extends a character
    /// spelled across several, or one the parser is still accumulating into a
    /// name or an argument value, completes nothing.
    ///
    /// One id per call. Go's `Feed` takes a slice and merges the deltas
    /// because every call is a CGO crossing worth amortizing; there is no
    /// boundary here, so a caller holding several ids loops and merges with
    /// [`Delta::merge`].
    ///
    /// No `Result`, which is where Go's decode-error branch — a 500 before
    /// the first chunk, an SSE error event after it — would have had a
    /// counterpart: [`StreamDecoder::step`] and [`StreamingParser::push`] are
    /// both infallible, so there is nothing for a caller to handle.
    #[must_use]
    pub fn feed(&mut self, token_id: u32) -> Vec<Event> {
        let text = self.decoder.step(token_id);
        self.parser
            .push(&formatspec::classify(&self.markers, token_id, text))
    }

    /// Flushes the detokenizer's held-back text into the parser, then closes
    /// the parser, returning what both had left.
    ///
    /// The order is the point, and it is Go's (`specParser.Finish`): a
    /// generation cut short mid-character leaves text in the detokenizer that
    /// the parser needs before it can decide how much of an unterminated call
    /// it can recover. The cut-off character itself is dropped
    /// ([`StreamDecoder::finish`]).
    ///
    /// Go delivers that tail as `Feed(trailingTextToken, text)` with
    /// `trailingTextToken = math.MaxUint32`, an id outside any vocabulary,
    /// because its CGO feed signature is `(id, text)` and an end-of-stream
    /// flush has no id to give. [`Piece::Text`] carries no id, so there is no
    /// sentinel to invent here.
    #[must_use]
    pub fn finish(self) -> Vec<Event> {
        let OutputParser {
            decoder,
            mut parser,
            ..
        } = self;
        let tail = decoder.finish();
        let mut events = if tail.is_empty() {
            Vec::new()
        } else {
            parser.push(&Piece::Text { text: tail })
        };
        events.extend(parser.finish());
        events
    }
}

/// One completed tool call, as the OpenAI surface reports it.
///
/// Go's `formatspec.ToolCall`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// The function name.
    pub name: String,
    /// The arguments, as the JSON text the surface reports.
    pub arguments: String,
    /// Whether the call closed without its end marker. Such a call is still
    /// reported, with whatever the walker could recover from it.
    pub partial: bool,
}

/// The prefix every tool call id carries.
pub const TOOL_CALL_ID_PREFIX: &str = "call_";

/// A fresh tool call id: `call_` and 24 lowercase hex digits, as MAX Serve
/// writes them.
///
/// Drawn per call, not derived from the completion id, because a client
/// echoes it back as `tool_call_id` and it then enters the next prompt.
#[must_use]
pub fn tool_call_id() -> String {
    format!("{TOOL_CALL_ID_PREFIX}{:024x}", rand::random::<u128>() >> 32)
}

/// One tool-call streaming event: a call reported as it generates rather
/// than on close.
///
/// [`Delta::tool_calls`] still carries the call once it completes, so a
/// renderer that consumed a call's events does not emit it a second time from
/// there. The K3 projection fills this, and so does a [`DeltaAccumulator`]
/// over a parser that streams arguments (MiniMax-M3's); the other Go-parity
/// paths report a call only on close, so a delta from them never carries an
/// event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolCallEvent {
    /// A call opened: its name is known, its arguments are not.
    Start {
        /// The function name.
        name: String,
    },
    /// One more fragment of the open call's arguments.
    Args {
        /// The fragment, JSON text a client appends to the arguments string
        /// it is building.
        fragment: String,
    },
    /// The open call closed, `partial` when the stream cut inside it. Carries
    /// no fragment: the arguments already went out, and the completed call
    /// rides `tool_calls`.
    End {
        /// Whether the call closed without its end marker.
        partial: bool,
    },
}

/// What one feed adds to the response: the OpenAI delta shapes the render path
/// emits, which is `content`, `reasoning_content`, and completed `tool_calls`.
///
/// Go's `formatspec.Delta`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Delta {
    /// Text for the `content` channel.
    pub content: String,
    /// Text for the `reasoning_content` channel.
    pub reasoning: String,
    /// The calls that closed on this feed, in the order they closed.
    pub tool_calls: Vec<ToolCall>,
    /// The tool-call stream events of this feed, in the order they happened:
    /// a call's name as it opens, its argument fragments as they generate,
    /// its end as it closes. The render path turns these into chunks; they
    /// never reach a client as they are.
    pub tool_call_events: Vec<ToolCallEvent>,
    /// Which channel the stream is in as of this feed. See
    /// [`DeltaAccumulator::fold`] for what moves it, which is less than the
    /// event enum suggests.
    pub in_reasoning: bool,
}

impl Delta {
    /// Appends `other`, so a caller that fed several tokens reports one delta
    /// for the batch.
    ///
    /// Go's `Delta.Merge`. `in_reasoning` is the later value rather than
    /// either side's: it is where the stream ended up, not something that
    /// accumulates.
    pub fn merge(&mut self, other: Delta) {
        self.content.push_str(&other.content);
        self.reasoning.push_str(&other.reasoning);
        self.tool_calls.extend(other.tool_calls);
        self.tool_call_events.extend(other.tool_call_events);
        self.in_reasoning = other.in_reasoning;
    }

    /// Whether this adds generated output to the response: text on either
    /// channel, a call, or a call's stream events. A token the parser
    /// consumed whole adds none.
    pub fn carries_output(&self) -> bool {
        !self.content.is_empty()
            || !self.reasoning.is_empty()
            || !self.tool_calls.is_empty()
            || !self.tool_call_events.is_empty()
    }
}

/// One tool call's parts, accumulated across the events that carry them.
#[derive(Debug, Default)]
struct PendingCall {
    name: String,
    arguments: String,
    /// Its start went out as a [`ToolCallEvent`], so its arguments and end
    /// follow as events too.
    streaming: bool,
}

/// Folds an [`OutputParser`]'s events into [`Delta`]s: FormatSpec's event model
/// adapted to the shapes the render path emits.
///
/// **One per request, beside the parser whose feeds it folds.** What it carries
/// between feeds is the calls that have opened but not closed and the reasoning
/// position, both of which outlive any one feed.
///
/// Go's `internal/formatspec.callAccumulator`, which sits below `modelformat`
/// rather than in it. Only the `json.Unmarshal` at the top of Go's `fold` is
/// the CGO boundary's; the rest is host-side and every host needs it. It is a
/// seam of its own rather than folded into [`OutputParser::feed`] so that
/// `feed` keeps returning events: a caller wanting one delta per batch of
/// tokens, or a codec that streams argument fragments, both want the events in
/// hand.
#[derive(Debug, Default)]
pub struct DeltaAccumulator {
    open: BTreeMap<u32, PendingCall>,
    in_reasoning: bool,
    /// Report calls as [`ToolCallEvent`]s as they generate, for a parser
    /// whose argument deltas arrive before the call closes.
    streams_calls: bool,
}

impl DeltaAccumulator {
    /// An accumulator for a stream that begins inside a reasoning block when
    /// `in_reasoning`. Go's `callAccumulator{inReasoning: initialState ==
    /// InitialStateActive}`; [`Default`] begins outside one.
    ///
    /// `streams_calls` reports each call as [`ToolCallEvent`]s as well, for a
    /// parser that [streams its arguments](OutputParser::streams_tool_arguments):
    /// its name when it opens, each argument fragment as it decodes, and its
    /// end. One whose fragments all arrive at the close gains nothing from it.
    #[must_use]
    pub(crate) fn starting(in_reasoning: bool, streams_calls: bool) -> Self {
        DeltaAccumulator {
            in_reasoning,
            streams_calls,
            ..DeltaAccumulator::default()
        }
    }

    /// Folds one feed's events into the delta they complete.
    ///
    /// Go recognizes exactly six event types and skips everything else, and
    /// that set is reproduced here rather than rederived from the Rust enum,
    /// which also has [`Event::ReasoningStart`] and [`Event::ReasoningEnd`].
    /// Skipping those two is what makes `in_reasoning` track the last event
    /// that carried text rather than the reasoning brackets: the flag exists
    /// to say which channel a feed emitting no text belongs to, so a marker
    /// or a buffered fragment must leave it alone. A feed with no recognized
    /// event therefore returns the previous value unchanged.
    ///
    /// A call's parts are keyed by index and released by
    /// [`Event::ToolCallEnd`]. A close with no open is not an error, so a
    /// malformed call still reports whatever parts it got.
    pub fn fold(&mut self, events: Vec<Event>) -> Delta {
        let mut delta = Delta::default();
        for event in events {
            match event {
                Event::ContentDelta { text } => {
                    self.in_reasoning = false;
                    delta.content.push_str(&text);
                }
                Event::ReasoningDelta { text } => {
                    self.in_reasoning = true;
                    delta.reasoning.push_str(&text);
                }
                Event::ToolCallStart { index } => {
                    self.in_reasoning = false;
                    self.call(index.0);
                }
                Event::ToolCallName { index, name } => {
                    self.in_reasoning = false;
                    let streams = self.streams_calls;
                    let call = self.call(index.0);
                    if streams && !call.streaming {
                        call.streaming = true;
                        delta
                            .tool_call_events
                            .push(ToolCallEvent::Start { name: name.clone() });
                    }
                    call.name = name;
                }
                Event::ToolCallArgsDelta { index, text } => {
                    self.in_reasoning = false;
                    let call = self.call(index.0);
                    if call.streaming && !text.is_empty() {
                        delta.tool_call_events.push(ToolCallEvent::Args {
                            fragment: text.clone(),
                        });
                    }
                    call.arguments.push_str(&text);
                }
                Event::ToolCallEnd { index, partial } => {
                    self.in_reasoning = false;
                    let call = self.open.remove(&index.0).unwrap_or_default();
                    if call.streaming {
                        delta.tool_call_events.push(ToolCallEvent::End { partial });
                    }
                    delta.tool_calls.push(ToolCall {
                        name: call.name,
                        arguments: call.arguments,
                        partial,
                    });
                }
                _ => {}
            }
        }
        delta.in_reasoning = self.in_reasoning;
        delta
    }

    /// The open call at `index`, opened if it has no start event yet.
    fn call(&mut self, index: u32) -> &mut PendingCall {
        self.open.entry(index).or_default()
    }
}

#[cfg(test)]
mod tests {
    use formatspec::{ReasoningIntent, ToolChoice, testing::certified_prompt};
    use sha2::{Digest, Sha256};

    use super::*;

    /// The `tools` array Go's own FormatSpec render tests declare.
    const WEATHER_TOOLS: &str = r#"[{"type":"function","function":{"name":"get_weather"}}]"#;

    fn tool_request() -> ConstraintRequest<'static> {
        ConstraintRequest {
            tools_json: WEATHER_TOOLS,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Unspecified,
        }
    }

    fn resolved(name: &str) -> ModelFormat {
        ModelFormat::resolve(name, "")
            .unwrap_or_else(|error| panic!("{name} resolves: {error}"))
            .unwrap_or_else(|| panic!("{name} selects a document"))
    }

    /// The trap the alias table exists for: `qwen3_8` passes the config
    /// layer's name check, and a resolver that mapped names straight to
    /// `formatspec::specs`' consts would then find nothing to serve it with.
    /// Compared by spec id, which is the digest of the document.
    #[test]
    fn the_qwen3_8_alias_selects_the_qwen3_5_document() {
        assert_eq!(resolved("qwen3_8").spec_id(), resolved("qwen3_5").spec_id());
        assert_ne!(resolved("qwen3_5").spec_id(), resolved("gemma4").spec_id());
    }

    /// The id is what says two hosts hold the same surface, so it has to be
    /// the digest `formatspec` publishes and not merely something stable
    /// within this build. Every other id assertion here compares two ids this
    /// code derived the same way, which an id derived from the wrong value —
    /// the document wrapped in something, or its text rather than its parse —
    /// satisfies just as well. Cross-checked against `formatspec`'s own
    /// `the_gemma4_document_still_addresses_the_same_spec_id`, so a
    /// deliberate change to the shipped document fails in both places.
    #[test]
    fn the_gemma4_id_is_the_digest_formatspec_publishes() {
        assert_eq!(
            resolved("gemma4").spec_id().as_hex(),
            "0857bf5c7a7e32a11d4703cf36df37e66164bc6ba194703280a89d8f096b5f34"
        );
    }

    /// Cross-checked against `formatspec`'s
    /// `the_mimo_v2_document_still_addresses_the_same_spec_id`.
    #[test]
    fn the_mimo_v2_name_selects_the_mimo_v2_document() {
        assert_eq!(
            resolved("mimo_v2").spec_id().as_hex(),
            "63289c260eba29be4e708b9f3b376a7efdd89521e8a226ff3d7fe3e9ccf912e3"
        );
        assert_ne!(resolved("mimo_v2").spec_id(), resolved("qwen3_5").spec_id());
    }

    /// Cross-checked against `formatspec`'s
    /// `the_minimax_m3_document_still_addresses_the_same_spec_id`.
    #[test]
    fn the_minimax_m3_name_selects_the_minimax_m3_document() {
        assert_eq!(
            resolved("minimax_m3").spec_id().as_hex(),
            "da1431bea378c57be377567a812b115a6cf4ba44bdf6f671194b580b62a3a788"
        );
    }

    #[test]
    fn an_unknown_name_is_refused_with_the_names_that_exist() {
        let error = ModelFormat::resolve("gemma9", "").expect_err("no such document");
        assert_eq!(
            error.to_string(),
            "unknown format spec \"gemma9\"; available: beam, deepseek_v4, deepseek_v41, ergo, gemma4, glm5_3, hy_v4, inkling, laguna, lfm3, mimo_v2, minimax_m3, minimax_m4, mistral_large4, muse, nemotron_3_5, qwen3_5, qwen3_8, qwen3_vl"
        );
    }

    /// Neither flag set is the plain-decode deployment: no spec, no planner,
    /// and `translate` refuses only the requests that needed one.
    #[test]
    fn neither_flag_selects_no_format() {
        assert!(
            ModelFormat::resolve("", "")
                .expect("no spec is not a failure")
                .is_none()
        );
    }

    #[test]
    fn a_path_loads_a_document_this_binary_does_not_ship() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("custom.json");
        std::fs::write(&path, formatspec::testing::synthetic_spec_json()).expect("writes");

        let format = ModelFormat::resolve("", &path.to_string_lossy())
            .expect("the document validates")
            .expect("a path selects a document");
        assert_ne!(format.spec_id(), resolved("gemma4").spec_id());
    }

    const SPEC_SECTION: &str = r#"{"format_spec": {"document": {"$file": "format_spec.json"}}}"#;

    fn sha(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    /// Writes a pipeline artifact as `max export` does: `sections` as
    /// `artifact.json`, each `(name, contents)` file beside it, and
    /// `metadata.json` recording the sha256 of all of them.
    fn write_artifact(dir: &Path, sections: &str, files: &[(&str, &str)]) {
        std::fs::write(dir.join("artifact.json"), sections).expect("writes");
        let mut listed = serde_json::json!({"artifact.json": sha(sections.as_bytes())});
        for (name, contents) in files.iter().chain([&("LICENSE", "MAX License")]) {
            std::fs::write(dir.join(name), contents).expect("writes");
            listed[*name] = sha(contents.as_bytes()).into();
        }
        std::fs::write(
            dir.join("metadata.json"),
            serde_json::json!({
                "artifact_version": crate::ARTIFACT_VERSION,
                "files": listed,
            })
            .to_string(),
        )
        .expect("writes");
    }

    #[test]
    fn an_artifact_serves_the_format_spec_it_carries() {
        let dir = tempfile::tempdir().expect("a temp dir");
        write_artifact(
            dir.path(),
            SPEC_SECTION,
            &[("format_spec.json", specs::GEMMA4)],
        );
        let format = ModelFormat::from_artifact(dir.path())
            .expect("the document validates")
            .expect("the artifact carries a spec");
        assert_eq!(format.spec_id(), resolved("gemma4").spec_id());

        write_artifact(dir.path(), "{}", &[]);
        assert!(
            ModelFormat::from_artifact(dir.path())
                .expect("no spec is not a failure")
                .is_none()
        );
    }

    /// Anything that would serve a document the export did not record is
    /// refused rather than served: an edited spec, an edited `artifact.json`
    /// pointing elsewhere, a document outside the artifact, or one
    /// `metadata.json` does not bind.
    #[test]
    fn an_artifact_that_does_not_match_its_export_fails() {
        let edited_spec = |dir: &Path| {
            write_artifact(dir, SPEC_SECTION, &[("format_spec.json", specs::GEMMA4)]);
            std::fs::write(dir.join("format_spec.json"), specs::QWEN3_5).expect("writes");
        };
        let edited_sections = |dir: &Path| {
            write_artifact(dir, SPEC_SECTION, &[("format_spec.json", specs::GEMMA4)]);
            std::fs::write(
                dir.join("artifact.json"),
                r#"{"format_spec": {"document": {"$file": "other.json"}}}"#,
            )
            .expect("writes");
        };
        let outside = |dir: &Path| {
            write_artifact(
                dir,
                r#"{"format_spec": {"document": {"$file": "../format_spec.json"}}}"#,
                &[],
            );
        };
        let unbound = |dir: &Path| {
            write_artifact(dir, SPEC_SECTION, &[]);
            std::fs::write(dir.join("format_spec.json"), specs::GEMMA4).expect("writes");
        };
        let refusal = |write: fn(&Path)| {
            let dir = tempfile::tempdir().expect("a temp dir");
            write(dir.path());
            ModelFormat::from_artifact(dir.path())
                .expect_err("refused")
                .to_string()
        };
        let error = refusal(edited_spec);
        assert!(
            error.ends_with(
                "format_spec.json does not match its recorded sha256; re-export the artifact"
            ),
            "{error}"
        );
        let error = refusal(edited_sections);
        assert!(
            error.ends_with(
                "artifact.json does not match its recorded sha256; re-export the artifact"
            ),
            "{error}"
        );
        let error = refusal(outside);
        assert!(
            error.ends_with(r#""../format_spec.json" is not a path inside the artifact"#),
            "{error}"
        );
        let error = refusal(unbound);
        assert!(
            error.ends_with("metadata.json lists no sha256 for format_spec.json"),
            "{error}"
        );
    }

    /// A spec that cannot be loaded fails startup rather than degrading to
    /// plain decode: serving unconstrained is a 200 carrying the wrong thing
    /// for every request that asked for a schema or a tool call.
    #[test]
    fn a_path_that_cannot_be_read_or_parsed_fails() {
        let missing = ModelFormat::resolve("", "/nowhere/gemma9.json").expect_err("no such file");
        assert!(
            missing
                .to_string()
                .starts_with("reading --format-spec-path \"/nowhere/gemma9.json\": "),
            "{missing}"
        );

        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("broken.json");
        std::fs::write(&path, "{not json").expect("writes");
        let broken = ModelFormat::resolve("", &path.to_string_lossy()).expect_err("not a document");
        assert!(
            broken.to_string().starts_with("registering format spec: "),
            "{broken}"
        );
    }

    /// The seam DISTINF-269 left is a pass-through with the spec bound, so
    /// what comes back is the real planner's over a shipped document rather
    /// than a stub's idea of it.
    #[test]
    fn planning_binds_the_resolved_spec() {
        let constraints = resolved("gemma4")
            .plan_constraints(&tool_request(), &certified_prompt(), &PlanOptions::strict())
            .expect("a declared tool plans");

        assert!(
            constraints.payload.is_some(),
            "a tool-calling request carries a grammar"
        );
        assert_eq!(
            constraints.seed.initial_state,
            InitialReasoningState::Inactive,
            "gemma 4's reasoning channel is off unless asked for"
        );
    }

    /// Over a parser that streams arguments, a call is reported as it
    /// generates: its name when it opens, each fragment in the feed that
    /// decoded it, and its end. The completed call still rides `tool_calls`,
    /// which the renderer pairs with the events rather than writing twice.
    #[test]
    fn a_streaming_parsers_call_is_reported_as_it_generates() {
        let feeds: Vec<Vec<Event>> = serde_json::from_str(
            r#"[[{"type":"tool_call_start","index":0},
                 {"type":"tool_call_name","index":0,"name":"write_file"}],
                [{"type":"tool_call_args_delta","index":0,"text":"{\"content\":\"ab"}],
                [{"type":"tool_call_args_delta","index":0,"text":"cd\"}"},
                 {"type":"tool_call_end","index":0,"partial":false}]]"#,
        )
        .expect("the event wire shapes the crate pins");

        let mut streaming = DeltaAccumulator::starting(false, true);
        let deltas: Vec<Delta> = feeds
            .iter()
            .map(|feed| streaming.fold(feed.clone()))
            .collect();
        assert_eq!(
            deltas
                .iter()
                .map(|delta| delta.tool_call_events.clone())
                .collect::<Vec<_>>(),
            [
                vec![ToolCallEvent::Start {
                    name: "write_file".to_owned()
                }],
                vec![ToolCallEvent::Args {
                    fragment: r#"{"content":"ab"#.to_owned()
                }],
                vec![
                    ToolCallEvent::Args {
                        fragment: r#"cd"}"#.to_owned()
                    },
                    ToolCallEvent::End { partial: false }
                ],
            ]
        );
        let completed = vec![ToolCall {
            name: "write_file".to_owned(),
            arguments: r#"{"content":"abcd"}"#.to_owned(),
            partial: false,
        }];
        assert_eq!(deltas[2].tool_calls, completed);

        // Without the flag the same events report the call only on close.
        let mut closing = DeltaAccumulator::starting(false, false);
        let deltas: Vec<Delta> = feeds.into_iter().map(|feed| closing.fold(feed)).collect();
        assert!(deltas.iter().all(|delta| delta.tool_call_events.is_empty()));
        assert_eq!(deltas[2].tool_calls, completed);
    }

    /// Go's `callAccumulator.call` opens a call the stream never started, "so
    /// a malformed call still closes with whatever parts it got". A real
    /// parser always starts the calls it closes, so the scripted generations
    /// above cannot reach this; the events are the wire shapes Go decodes.
    #[test]
    fn a_call_whose_start_never_arrived_still_closes_with_its_parts() {
        let events: Vec<Event> = serde_json::from_str(
            r#"[{"type":"tool_call_name","index":3,"name":"get_weather"},
                {"type":"tool_call_args_delta","index":3,"text":"{\"city\":\"Paris\"}"},
                {"type":"tool_call_end","index":3,"partial":true}]"#,
        )
        .expect("the event wire shapes the crate pins");

        assert_eq!(
            DeltaAccumulator::default().fold(events).tool_calls,
            vec![ToolCall {
                name: "get_weather".to_owned(),
                arguments: r#"{"city":"Paris"}"#.to_owned(),
                partial: true,
            }]
        );
    }

    /// Go's `Delta.Merge`, which is how a caller holding several token ids
    /// reports one delta for the batch. Text and calls append; `in_reasoning`
    /// is taken from the later delta rather than either-ed, because it is
    /// where the stream ended up rather than something that accumulates.
    #[test]
    fn merging_appends_text_and_takes_the_later_reasoning_state() {
        let mut first = Delta {
            content: "here ".to_owned(),
            reasoning: "thinking".to_owned(),
            in_reasoning: true,
            ..Delta::default()
        };
        first.merge(Delta {
            content: "you go".to_owned(),
            tool_calls: vec![ToolCall {
                name: "get_weather".to_owned(),
                ..ToolCall::default()
            }],
            ..Delta::default()
        });

        assert_eq!(first.content, "here you go");
        assert_eq!(first.reasoning, "thinking");
        assert_eq!(first.tool_calls.len(), 1);
        assert!(!first.in_reasoning, "the later delta had left reasoning");
    }
}
