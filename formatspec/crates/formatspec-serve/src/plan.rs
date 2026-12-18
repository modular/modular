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
//! Planning a chat request's decoding constraints: the grammar frame the
//! engine enforces and the seed the output parser reads the response back
//! with, from the request members that ask for them.
//!
//! [`ChatConstraints`] holds those members as the client sent them. A chat
//! template renders tool schemas in property order, and a grammar folded from
//! a typed re-encoding would also drop the JSON Schema keywords the type does
//! not model (`minItems`, `pattern`, ...), leaving them quietly unenforced.
//! [`plan`] plans the members against a [`Planner`] and refuses a constraint
//! the grammar cannot hold with a [`ParamError`] naming the field to blame.

use std::collections::HashSet;

use formatspec::{
    ConstraintPolicy, ConstraintRequest, Constraints, DroppedConstraint, DroppedConstraintSource,
    GuardedParameter, OfferedTool, OpenCause, ParserSeed, PlanOptions, PromptContext, PromptOrigin,
    ReasoningIntent, Relaxation, RelaxedSchema, ToolChoice,
};
use serde::Deserialize;
use serde_json::{Map, Value, value::RawValue};
use tokenizer_core::reasoning::{Effort, NO_REASONING, ReasoningSpec, Toggle, keys};

use crate::format::Planner;

/// The members of a chat request its constraints are planned from, each as
/// the client sent it. An explicit `null` reads as an absent member, and a
/// chat body deserializes into this by ignoring every other member.
#[derive(Debug, Default, Deserialize)]
pub struct ChatConstraints<'a> {
    /// `tools`.
    #[serde(default, borrow)]
    pub tools: Option<&'a RawValue>,
    /// `tool_choice`.
    #[serde(default, borrow)]
    pub tool_choice: Option<&'a RawValue>,
    /// `response_format`.
    #[serde(default, borrow)]
    pub response_format: Option<&'a RawValue>,
    /// `parallel_tool_calls`.
    #[serde(default, borrow)]
    pub parallel_tool_calls: Option<&'a RawValue>,
    /// `stop`.
    #[serde(default, borrow)]
    pub stop: Option<&'a RawValue>,
    /// The `chat_template_kwargs` the prompt renders with, including any
    /// reasoning setting the host folded into them.
    #[serde(default)]
    pub chat_template_kwargs: Option<Map<String, Value>>,
    /// OpenAI's `reasoning_effort`.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

impl<'a> ChatConstraints<'a> {
    /// The response format, with its schema verbatim, and the
    /// `json_schema.strict` the request declared: `None` when it declared none
    /// or the format is not `json_schema`. A format that asks for no JSON
    /// reads as none.
    ///
    /// # Errors
    ///
    /// A `response_format` whose members are not the types OpenAI defines.
    pub fn response_format(
        &self,
    ) -> Result<Option<(ClientFormat<'a>, Option<bool>)>, serde_json::Error> {
        let Some(raw) = self.response_format else {
            return Ok(None);
        };
        let format: ResponseFormatBody<'a> = serde_json::from_str(raw.get())?;
        match format.format_type.as_deref() {
            Some("json_object") => Ok(Some((ClientFormat::JsonObject, None))),
            Some("json_schema") => {
                let json_schema = format.json_schema;
                let strict = json_schema
                    .as_ref()
                    .and_then(|json_schema| json_schema.strict)
                    .and_then(|strict| serde_json::from_str::<bool>(strict.get()).ok());
                let schema = json_schema
                    .and_then(|json_schema| json_schema.schema)
                    .map_or(ANY_JSON_SCHEMA, RawValue::get);
                Ok(Some((ClientFormat::JsonSchema(schema), strict)))
            }
            _ => Ok(None),
        }
    }

    /// Whether the request declares a tool the model could call.
    ///
    /// An empty array is not tools, though its bytes still reach the plan: a
    /// `tool_choice` beside an empty `tools` is a request the plan gets to
    /// refuse on its own terms.
    #[must_use]
    pub fn tools_present(&self) -> bool {
        self.tools
            .and_then(|raw| serde_json::from_str::<Vec<&RawValue>>(raw.get()).ok())
            .is_some_and(|tools| !tools.is_empty())
    }

    /// `tool_choice`, which is the API's `auto` when absent.
    #[must_use]
    pub fn tool_choice(&self) -> ToolChoice {
        ToolChoice::parse(self.tool_choice.map_or("", RawValue::get))
    }

    /// `parallel_tool_calls`, where anything but a boolean reads as OpenAI's
    /// default, `true`.
    #[must_use]
    pub fn parallel_tool_calls(&self) -> bool {
        self.parallel_tool_calls
            .and_then(|raw| serde_json::from_str(raw.get()).ok())
            .unwrap_or(true)
    }

    /// The client's non-empty `stop` sequences, in either spelling, that a
    /// turn honors. `answer_schema` is the schema a grammar ends the turn at,
    /// if any: the grammar already ends that answer, and a stop could only cut
    /// it into JSON that is never valid, so none is honored. Ingress refuses
    /// every other shape, so an unreadable one is none.
    #[must_use]
    pub fn stops(&self, answer_schema: Option<&str>) -> Vec<String> {
        if answer_schema.is_some() {
            return Vec::new();
        }
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Stop {
            One(String),
            Many(Vec<String>),
        }
        let stops = match self
            .stop
            .and_then(|raw| serde_json::from_str::<Stop>(raw.get()).ok())
        {
            Some(Stop::One(stop)) => vec![stop],
            Some(Stop::Many(stops)) => stops,
            None => Vec::new(),
        };
        stops.into_iter().filter(|stop| !stop.is_empty()).collect()
    }

    /// The kwargs the tokenizer reads reasoning from, with the top-level effort
    /// forwarded only when no kwarg key exists, as `EncodeOptions` forwards it,
    /// so an explicit kwarg — even null — outranks the top-level field.
    #[must_use]
    pub fn kwargs(&self) -> Map<String, Value> {
        let mut kwargs = self.chat_template_kwargs.clone().unwrap_or_default();
        if !kwargs.contains_key(keys::REASONING_EFFORT)
            && let Some(effort) = self.reasoning_effort.as_deref()
        {
            kwargs.insert(
                keys::REASONING_EFFORT.to_owned(),
                Value::String(effort.to_owned()),
            );
        }
        kwargs
    }

    /// The reasoning intent the plan resolves against the spec's certified
    /// default, for a renderer whose contract is `reasoning`.
    ///
    /// `rendered` is the renderer's own answer for [`kwargs`](Self::kwargs),
    /// from a family whose rule `reasoning` cannot state: `None` when it has no
    /// such rule, and `Some(None)` for a request left to the template's
    /// default.
    #[must_use]
    pub fn reasoning_intent(
        &self,
        reasoning: Option<ReasoningSpec>,
        rendered: Option<Option<bool>>,
    ) -> ReasoningIntent {
        match rendered {
            Some(Some(true)) => ReasoningIntent::On,
            Some(Some(false)) => ReasoningIntent::Off,
            Some(None) => ReasoningIntent::Unspecified,
            None => self.predicted_reasoning_intent(reasoning),
        }
    }

    /// The intent predicted from what the tokenizer will render, reading what
    /// the tokenizer reads in the tokenizer's precedence: an explicit
    /// `thinking_mode` wins, then `enable_thinking`/`thinking`, then
    /// `reasoning_effort`, the kwarg before the OpenAI field because forwarding
    /// never overwrites the kwarg. Effort words go through the tokenizer's own
    /// [`Effort::parse`], so a word the render path cannot read is one the plan
    /// cannot read either. A level turns thinking on only where the renderer's
    /// contract says it does. Anything else leaves the spec document's default
    /// in place. A reasoning setting the host folded into the kwargs ranks by
    /// the key it was folded under.
    ///
    /// An `Either` toggle does not fit that order — its spellings are co-equal,
    /// OR'd under Python truthiness — so such a spec is resolved by the
    /// tokenizer's own [`ReasoningSpec::take_request`] and
    /// [`ReasoningSpec::resolve`] instead.
    ///
    /// A renderer with no switch and a verbatim effort (MiniMax M3.1) prefills
    /// nothing, so no request moves the spec document's default.
    fn predicted_reasoning_intent(&self, reasoning: Option<ReasoningSpec>) -> ReasoningIntent {
        if let Some(spec) = reasoning {
            if let Toggle::Either { default, .. } = spec.toggle {
                return self.either_reasoning_intent(spec, default);
            }
            if !spec.toggle.can_switch() && spec.effort.is_verbatim() {
                return ReasoningIntent::Unspecified;
            }
        }
        let kwargs = self.chat_template_kwargs.as_ref();
        if let Some(mode) = kwargs.and_then(|kwargs| kwargs.get(keys::THINKING_MODE)) {
            return match mode.as_str() {
                Some("enabled") => ReasoningIntent::On,
                Some("disabled") => ReasoningIntent::Off,
                Some("adaptive") => ReasoningIntent::Adaptive,
                _ => ReasoningIntent::Unspecified,
            };
        }
        // MiniMax's renderer weighs the generic flags against a stated effort and
        // reads a non-bool flag by Python truthiness, so the plan asks it rather
        // than reading them a second way.
        if let Some(spec) = reasoning.filter(|spec| spec.effort_outranks_flags()) {
            let mut kwargs = self.kwargs();
            let request = spec.take_request(&mut kwargs);
            return match spec.resolve(&request).enabled {
                Some(true) => ReasoningIntent::On,
                Some(false) => ReasoningIntent::Off,
                None => ReasoningIntent::Unspecified,
            };
        }
        for key in [keys::ENABLE_THINKING, keys::THINKING] {
            let Some(value) = kwargs.and_then(|kwargs| kwargs.get(key)) else {
                continue;
            };
            // A non-bool value rides to the chat template verbatim and the
            // template decides, so the plan must not claim to know the outcome.
            return match value.as_bool() {
                Some(true) => ReasoningIntent::On,
                Some(false) => ReasoningIntent::Off,
                None => ReasoningIntent::Unspecified,
            };
        }
        // A non-string kwarg is left to the template, as a non-bool flag is, and
        // forwarding never sent the field beside it.
        let effort = match kwargs.and_then(|kwargs| kwargs.get(keys::REASONING_EFFORT)) {
            Some(value) => value.as_str(),
            None => self.reasoning_effort.as_deref(),
        };
        match effort {
            Some(word) if word.trim().eq_ignore_ascii_case(NO_REASONING) => ReasoningIntent::Off,
            Some(word)
                if Effort::parse(word).is_some()
                    && reasoning.is_none_or(|spec| spec.effort_implies_thinking()) =>
            {
                ReasoningIntent::On
            }
            _ => ReasoningIntent::Unspecified,
        }
    }

    /// The intent for an `Either` switch, resolved the way the tokenizer renders
    /// it: [`ReasoningSpec::take_request`] consumes the spellings, and an absent
    /// everything falls to the switch's declared default.
    fn either_reasoning_intent(&self, spec: ReasoningSpec, default: bool) -> ReasoningIntent {
        let mut kwargs = self.kwargs();
        let request = spec.take_request(&mut kwargs);
        match spec.resolve(&request).enabled {
            Some(true) => ReasoningIntent::On,
            Some(false) => ReasoningIntent::Off,
            None => {
                if default {
                    ReasoningIntent::On
                } else {
                    ReasoningIntent::Off
                }
            }
        }
    }
}

/// What a request's `response_format` asked the answer to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientFormat<'a> {
    /// `json_object`: any JSON at all, since the client gave no schema.
    JsonObject,
    /// `json_schema`, with the schema as the client wrote it, or `{}` when it
    /// sent none.
    JsonSchema(&'a str),
}

impl<'a> ClientFormat<'a> {
    /// The schema the format is planned with.
    #[must_use]
    pub fn schema(self) -> &'a str {
        match self {
            ClientFormat::JsonObject => JSON_MODE_SCHEMA,
            ClientFormat::JsonSchema(schema) => schema,
        }
    }
}

/// A `tool_choice` that makes a call mandatory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ForcedChoice {
    /// `required`.
    Required,
    /// A named function.
    Named,
}

impl ForcedChoice {
    /// A short, stable label for metrics; the function's name stays out.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Required => "required",
            Self::Named => "named",
        }
    }

    fn of(choice: &ToolChoice) -> Option<Self> {
        match choice {
            ToolChoice::Required => Some(Self::Required),
            ToolChoice::Named(_) => Some(Self::Named),
            _ => None,
        }
    }
}

/// Names the OpenAI request field a 400 puts in `param`.
///
/// A plan that refuses a request no single field is to blame for still
/// produces one of these, naming no field rather than inventing one.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct ParamError {
    param: String,
    message: String,
    grammar_refusal: Option<&'static str>,
}

impl ParamError {
    /// A refusal blaming `param`, explained by `message`.
    pub fn new(param: impl Into<String>, message: impl Into<String>) -> Self {
        ParamError {
            param: param.into(),
            message: message.into(),
            grammar_refusal: None,
        }
    }

    /// The offending field, or `None` when no single field is to blame.
    #[must_use]
    pub fn param(&self) -> Option<&str> {
        Some(self.param.as_str()).filter(|param| !param.is_empty())
    }

    /// The client-facing explanation.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// A bounded reason the plan refused a promised grammar guarantee, for
    /// telemetry.
    #[must_use]
    pub fn grammar_refusal(&self) -> Option<&'static str> {
        self.grammar_refusal
    }
}

/// What planning a request's constraints failed with: a client mistake, and
/// so a 400.
#[derive(Debug, thiserror::Error)]
pub enum ConstraintError {
    /// A constraint the plan refuses, naming the field to report.
    #[error(transparent)]
    Param(#[from] ParamError),
    /// The `response_format` could not be read.
    #[error("parsing response_format from request body: {0}")]
    ResponseFormatUnreadable(#[source] serde_json::Error),
}

/// The constraint frame one request planned to, and what reading the response
/// back needs.
#[derive(Debug)]
#[non_exhaustive]
pub struct Plan<'a> {
    /// The wire frame for the engine's grammar; `None` leaves the request
    /// unconstrained.
    pub grammar: Option<String>,
    /// What to seed the output parser with.
    pub seed: ParserSeed,
    /// Whether the parser reports the tool calls it reads. A format may read
    /// calls for a turn that declares no tools, and under `tool_choice:
    /// "none"` only a Harmony surface sends a grammar, one that admits no
    /// call, so elsewhere the parser is the only thing that can keep a call
    /// frame out of the content.
    pub reports_tool_calls: bool,
    /// The tool schema keywords the grammar leaves unenforced, which the
    /// request is served without.
    pub dropped: Vec<DroppedConstraint>,
    /// The tool parameters whose two-reading value is checked at read time.
    pub guarded: Vec<GuardedParameter>,
    /// The tool schemas the plan served relaxed rather than refusing.
    pub relaxed: Vec<RelaxedSchema>,
    /// The tools the turn may call, how strict each is and how the grammar
    /// holds it.
    pub offered: Vec<OfferedTool>,
    /// The forced `tool_choice` a tool-call policy set the request's
    /// `response_format` aside for. The request is then served as if it
    /// carried none.
    pub response_format_ignored: Option<ForcedChoice>,
    /// The client's non-empty `stop` sequences the turn honors (see
    /// [`ChatConstraints::stops`]).
    pub stop: Vec<String>,
    /// The declared tools a reported call is checked against, or `None` when
    /// the request declares none or the response reports no call.
    pub tools: Option<&'a str>,
    /// The `response_format` the answer is checked against, or `None` when the
    /// request asked for none or a forced call set it aside.
    pub response_format: Option<ClientFormat<'a>>,
}

/// Plans a chat request's decoding constraints against `planner`.
///
/// `token_ids` is the rendered prompt, whose tail resolves the response's
/// initial reasoning state, and `origin` says what rendered it. `reasoning`
/// is [`ChatConstraints::reasoning_intent`] for the renderer. `open_tools`,
/// which a host sets once an engine refused the planned grammar or gave up
/// waiting for it to compile, opens every offered tool's arguments.
///
/// A tool-less, schema-less request still plans: a thinking-only turn needs a
/// parser seed to route its reasoning, and a format may read calls without
/// declared tools, even though it constrains nothing.
///
/// # Errors
///
/// A [`ConstraintError`]: a `response_format` that cannot be read, or a
/// constraint the grammar cannot hold.
pub fn plan<'a>(
    chat: &ChatConstraints<'a>,
    token_ids: &[u32],
    origin: PromptOrigin,
    planner: &dyn Planner,
    reasoning: ReasoningIntent,
    open_tools: bool,
) -> Result<Plan<'a>, ConstraintError> {
    let (response_format, strict) = chat
        .response_format()
        .map_err(ConstraintError::ResponseFormatUnreadable)?
        .unzip();
    let schema = response_format
        .and_then(|format| held_schema(format, strict.flatten(), planner.response_format_policy()));
    let tools_present = chat.tools_present();
    let tools = chat.tools.map(RawValue::get);
    let tool_choice_json = chat.tool_choice.map(RawValue::get);
    let tool_choice = ToolChoice::parse(tool_choice_json.unwrap_or_default());
    let options = options(planner, open_tools);

    let request = ConstraintRequest {
        tools_json: tools.unwrap_or(NO_TOOLS),
        tool_choice: tool_choice.clone(),
        response_schema: schema,
        parallel_tool_calls: chat.parallel_tool_calls(),
        reasoning_intent: reasoning,
    };
    let prompt = PromptContext {
        token_ids,
        origin,
        // A host holds no marker evidence of its own, so FormatSpec derives
        // the initial reasoning state from the prompt tail rather than being
        // told it.
        explicit_initial_state: None,
    };

    // Folding the grammar and encoding it for the wire are one step in Go:
    // the CGO boundary hands back a frame string, so a payload too large to
    // encode fails inside `PlanConstraints`. Here it is one call later, and
    // the failure still belongs to the request that drove it, so both take
    // the same attribution.
    let refusal = |error: &dyn std::fmt::Display| {
        ParamError::new(
            refused_param(
                planner,
                &request,
                &prompt,
                tools_present,
                tool_choice_json,
                &options,
            ),
            format!("folding the request grammar: {error}"),
        )
    };
    let mut constraints = planner
        .plan_constraints(&request, &prompt, &options)
        .map_err(|error| refusal(&error))?;
    let mut grammar = frame(&constraints);
    // The wire cap and the depth bound are the frame failures on this side of
    // the engine, and both usually live in the tool schemas. Under relaxed
    // options a request with tools re-plans once with every offered tool's
    // arguments opened — whose synthesized schemas are a fraction of the
    // originals, and shallow — and reports those openings as caused by the
    // frame, because no engine was involved. A request without tools, options
    // that already opened everything, a surface whose open re-plan cannot
    // change the frame, or a frame that still fails opened, answers as today.
    let opened = options.clone().with_open_tools();
    // The frame failure the open re-plan answers, which stays the reason when
    // that re-plan opens a tool the request promised to enforce.
    let mut opened_for = None;
    if let Err(failure) = &grammar
        && tools_present
        && planner.opens_tool_arguments()
        && options != PlanOptions::strict()
        && options != opened
    {
        constraints = planner
            .plan_constraints(&request, &prompt, &opened)
            .map_err(|error| refusal(&error))?;
        for schema in &mut constraints.relaxed {
            if matches!(
                schema.relaxation,
                Relaxation::ArgumentsOpened(OpenCause::EngineRetry)
            ) {
                schema.relaxation = Relaxation::ArgumentsOpened(failure.cause());
            }
        }
        opened_for = std::mem::replace(&mut grammar, frame(&constraints)).err();
    }
    let grammar = grammar.map_err(|error| refusal(&error))?;

    let strict_tools: HashSet<String> = constraints
        .offered
        .iter()
        .filter(|offered| offered.strict)
        .map(|offered| offered.tool.clone())
        .collect();
    let promises = Promises {
        choice: &tool_choice,
        strict_tools: &strict_tools,
        tool_call_policy: options.tool_call_policy(),
        response_format_policy: options.response_format_policy(),
    };
    if let Some((param, location, dropped)) =
        requested_dropped_constraint(&constraints.dropped, &promises, schema)
    {
        let mut error = ParamError::new(
            param,
            format!(
                "constrained decoding cannot enforce {} at {location}",
                dropped.keyword
            ),
        );
        error.grammar_refusal = Some("dropped_constraint");
        return Err(error.into());
    }
    if let Some(relaxed) = constraints
        .relaxed
        .iter()
        .find(|relaxed| promises.tool(&relaxed.tool))
    {
        // The re-plan opened every tool, the promised one with the one at
        // fault; the frame is what the client has to change.
        if let Some(failure) = &opened_for {
            return Err(refusal(failure).into());
        }
        let mut error = ParamError::new(
            "tools",
            format!(
                "constrained decoding cannot enforce tools.{}.function.parameters with {}",
                relaxed.tool,
                relaxed.relaxation.label()
            ),
        );
        error.grammar_refusal = Some("relaxed_schema");
        return Err(error.into());
    }
    let reports_calls = reports_tool_calls(constraints.seed.parses_tool_calls(), &tool_choice);
    let response_format_ignored = constraints
        .response_schema_ignored
        .then(|| ForcedChoice::of(&request.tool_choice))
        .flatten();
    let stop = chat.stops(schema.filter(|_| response_format_ignored.is_none()));
    Ok(Plan {
        grammar,
        seed: constraints.seed,
        reports_tool_calls: reports_calls,
        dropped: constraints.dropped,
        guarded: constraints.guarded,
        relaxed: constraints.relaxed,
        offered: constraints.offered,
        response_format_ignored,
        stop,
        // Without declared tools there is no schema to check a call against.
        tools: tools.filter(|_| reports_calls && tools_present),
        response_format: response_format.filter(|_| response_format_ignored.is_none()),
    })
}

/// The planning options for one request, under the planner's tool-call and
/// response-format policies. Relaxed planning preserves best-effort tools;
/// [`plan`] still refuses a request whose promised schemas a plan weakens.
fn options(planner: &dyn Planner, open_tools: bool) -> PlanOptions {
    let options = if open_tools {
        PlanOptions::relaxed().with_open_tools()
    } else {
        PlanOptions::relaxed()
    };
    options
        .with_tool_call_policy(planner.tool_call_policy())
        .with_response_format_policy(planner.response_format_policy())
}

/// Why a planned constraint frame cannot be sent to an engine.
#[derive(Debug)]
enum FrameError {
    /// The encoded frame is over the wire cap.
    TooLarge(String),
    /// An embedded schema nests past the engines' depth bound.
    TooDeep(String),
}

impl FrameError {
    /// The cause an open re-plan reports for the tools it opened.
    fn cause(&self) -> OpenCause {
        match self {
            Self::TooLarge(_) => OpenCause::PayloadTooLarge,
            Self::TooDeep(_) => OpenCause::SchemaTooDeep,
        }
    }
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooLarge(message) | Self::TooDeep(message) => f.write_str(message),
        }
    }
}

/// The wire frame `constraints` encode to.
///
/// An engine refuses a schema that nests past its depth bound once its `$ref`s
/// are expanded, so the same check runs here: such a request is opened or
/// answered before any engine, a prefill leg included, works on it. The size
/// cap runs first, so the depth walk only reads a frame the wire would carry.
fn frame(constraints: &Constraints) -> Result<Option<String>, FrameError> {
    constraints
        .payload
        .as_ref()
        .map(|payload| {
            let wire = payload
                .to_wire()
                .map_err(|error| FrameError::TooLarge(error.to_string()))?;
            formatspec_engine::check_schema_depths(payload)
                .map_err(|error| FrameError::TooDeep(error.to_string()))?;
            Ok(wire)
        })
        .transpose()
}

/// Which reachable tools promise schema adherence, refusing the request
/// rather than serving a weakened schema.
struct Promises<'a> {
    choice: &'a ToolChoice,
    /// The offered tools strict under the plan's options.
    strict_tools: &'a HashSet<String>,
    tool_call_policy: ConstraintPolicy,
    /// The policy the `response_format` is planned under, which decides whether
    /// a keyword dropped from its schema refuses the request.
    response_format_policy: ConstraintPolicy,
}

impl Promises<'_> {
    /// A reachable strict tool promises only where the policy rejects what it
    /// cannot enforce; a named choice promises nothing of its own.
    fn tool(&self, tool: &str) -> bool {
        let reachable = match self.choice {
            ToolChoice::None | ToolChoice::Invalid => false,
            ToolChoice::Auto | ToolChoice::Required => true,
            ToolChoice::Named(name) => tool == name,
        };
        reachable && self.strict_tools.contains(tool) && self.tool_call_policy.reject_unsupported()
    }
}

/// Finds a dropped constraint on a branch whose schema adherence was promised.
fn requested_dropped_constraint<'a>(
    dropped: &'a [DroppedConstraint],
    promises: &Promises<'_>,
    response_schema: Option<&str>,
) -> Option<(&'static str, String, &'a DroppedConstraint)> {
    dropped.iter().find_map(|dropped| {
        let response_schema_drop = dropped.source == DroppedConstraintSource::ResponseSchema
            && response_schema.is_some()
            && promises.response_format_policy.reject_unsupported();
        let tool_drop = dropped.source == DroppedConstraintSource::ToolParameters
            && promises.tool(&dropped.tool);
        if response_schema_drop {
            let location = if dropped.parameter.is_empty() {
                "response_format.json_schema.schema".to_owned()
            } else {
                format!(
                    "response_format.json_schema.schema.properties.{}",
                    dropped.parameter
                )
            };
            Some(("response_format", location, dropped))
        } else if tool_drop {
            let location = if dropped.parameter.is_empty() {
                format!("tools.{}.function.parameters", dropped.tool)
            } else {
                format!(
                    "tools.{}.function.parameters.{}",
                    dropped.tool, dropped.parameter
                )
            };
            Some(("tools", location, dropped))
        } else {
            None
        }
    })
}

/// Whether a call the model makes can be reported back as one. Declared tools
/// that `tool_choice: "none"` forbids calling are not tools the turn can use.
#[must_use]
pub fn reports_tool_calls(tools_present: bool, tool_choice: &ToolChoice) -> bool {
    tools_present && !matches!(tool_choice, ToolChoice::None)
}

/// Which field asked for a constraint, or `None` when nothing did.
#[must_use]
pub fn constrained_by(
    tools_present: bool,
    tool_choice: &ToolChoice,
    schema: Option<&str>,
) -> Option<&'static str> {
    if reports_tool_calls(tools_present, tool_choice) {
        return Some("tools");
    }
    schema.map(|_| "response_format")
}

/// Which field a refused plan should be reported against.
///
/// A request can ask for a constraint in three places at once, and the plan
/// says only that it will not take the whole thing. Re-planning with pieces
/// removed is what turns that into a useful 400 rather than a confusing one:
/// a `tool_choice` the plan takes once dropped is the `tool_choice`'s fault,
/// and of a tools-and-schema pair the half that is refused alone is the one
/// to name. Empty when neither half alone is refused, or both are — Go leaves
/// `param` unset there rather than picking.
fn refused_param(
    planner: &dyn Planner,
    request: &ConstraintRequest<'_>,
    prompt: &PromptContext<'_>,
    tools_present: bool,
    tool_choice_json: Option<&str>,
    options: &PlanOptions,
) -> &'static str {
    // A half is taken when it plans to a frame an engine would take: planning
    // never measures the frame, so a too-large or too-deep one shows only here.
    let replan = |tools_json: &str, tool_choice: ToolChoice, response_schema: Option<&str>| {
        planner
            .plan_constraints(
                &ConstraintRequest {
                    tools_json,
                    tool_choice,
                    response_schema,
                    parallel_tool_calls: request.parallel_tool_calls,
                    reasoning_intent: request.reasoning_intent,
                },
                prompt,
                options,
            )
            .is_ok_and(|constraints| frame(&constraints).is_ok())
    };

    // An absent `tool_choice` is the API's `auto`, so dropping one means
    // planning as `auto` rather than as something the plan would read
    // differently.
    if tool_choice_json.is_some()
        && replan(
            request.tools_json,
            ToolChoice::Auto,
            request.response_schema,
        )
    {
        return "tool_choice";
    }
    // `none` ignores the tools but still refuses a malformed declaration.
    if tools_present && request.tool_choice == ToolChoice::None {
        if replan(NO_TOOLS, ToolChoice::None, request.response_schema) {
            return "tools";
        }
        let tools_alone =
            request.response_schema.is_some() && replan(request.tools_json, ToolChoice::None, None);
        return if tools_alone { "response_format" } else { "" };
    }
    if !reports_tool_calls(tools_present, &request.tool_choice) || request.response_schema.is_none()
    {
        return constrained_by(tools_present, &request.tool_choice, request.response_schema)
            .unwrap_or_default();
    }
    let tools_alone = replan(request.tools_json, request.tool_choice.clone(), None);
    let schema_alone = replan(NO_TOOLS, ToolChoice::Auto, request.response_schema);
    match (tools_alone, schema_alone) {
        (false, true) => "tools",
        (true, false) => "response_format",
        _ => "",
    }
}

/// What `json_object` mode constrains to: a JSON object, and nothing more.
const JSON_MODE_SCHEMA: &str = r#"{"type":"object"}"#;

/// What a `json_schema` response format without a schema, or one the policy
/// leaves non-strict, constrains to: any JSON value.
const ANY_JSON_SCHEMA: &str = "{}";

/// The schema the grammar holds a `response_format` to under `policy`, or
/// `None` under `force_unconstrained`. `json_object` is any JSON object under
/// every other policy. A `json_schema` keeps its declared schema where the
/// policy resolves the request's `strict` to true, and is any JSON value
/// otherwise.
fn held_schema<'a>(
    format: ClientFormat<'a>,
    strict: Option<bool>,
    policy: ConstraintPolicy,
) -> Option<&'a str> {
    match format {
        _ if policy.is_unconstrained() => None,
        ClientFormat::JsonSchema(_) if !policy.resolve_strict(strict) => Some(ANY_JSON_SCHEMA),
        _ => Some(format.schema()),
    }
}

/// `plan_constraints` requires a JSON array even when no tools were offered.
const NO_TOOLS: &str = "[]";

#[derive(Deserialize)]
struct ResponseFormatBody<'a> {
    #[serde(default, rename = "type")]
    format_type: Option<String>,
    #[serde(default, borrow)]
    json_schema: Option<JsonSchemaBody<'a>>,
}

#[derive(Deserialize)]
struct JsonSchemaBody<'a> {
    #[serde(default, borrow)]
    schema: Option<&'a RawValue>,
    /// Kept raw so a value that is not a boolean reads as no `strict` rather
    /// than failing the whole `response_format`.
    #[serde(default, borrow)]
    strict: Option<&'a RawValue>,
}

#[cfg(test)]
mod tests {
    use formatspec::{InitialReasoningState, specs, testing::synthetic_spec_json};

    use super::*;
    use crate::ModelFormat;

    const WEATHER_TOOLS: &str = r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#;

    fn synthetic() -> ModelFormat {
        ModelFormat::from_document(synthetic_spec_json())
            .expect("the canonical synthetic testmodel is a valid document")
    }

    fn chat(body: &str) -> ChatConstraints<'_> {
        serde_json::from_str(body).expect("the members deserialize")
    }

    /// A body carrying only the members the plan reads plans, with no
    /// messages or model beside them; a `null` member is an absent one, and
    /// one of the wrong type reads as its default.
    #[test]
    fn the_constraint_members_alone_plan() {
        let body = format!(
            r#"{{"tools":{WEATHER_TOOLS},"tool_choice":"required","response_format":null,"parallel_tool_calls":"yes","stop":"END"}}"#
        );
        let chat = chat(&body);
        assert!(chat.tools_present());
        assert!(chat.parallel_tool_calls());
        assert_eq!(chat.stops(None), ["END"]);
        assert_eq!(chat.response_format().expect("absent reads"), None);

        let plan = plan(
            &chat,
            &[1, 2, 3],
            PromptOrigin::CertifiedTemplate,
            &synthetic(),
            ReasoningIntent::Unspecified,
            false,
        )
        .expect("a required call plans");
        assert!(plan.grammar.is_some(), "a forced call carries a grammar");
        assert!(plan.reports_tool_calls);
        assert_eq!(plan.tools, Some(WEATHER_TOOLS));
        assert_eq!(plan.stop, ["END"]);
    }

    /// A `json_schema` without a schema is any JSON value.
    #[test]
    fn a_null_schema_is_any_json_value() {
        let chat =
            chat(r#"{"response_format":{"type":"json_schema","json_schema":{"schema":null}}}"#);
        assert_eq!(
            chat.response_format().expect("the format reads"),
            Some((ClientFormat::JsonSchema(ANY_JSON_SCHEMA), None))
        );
    }

    /// A refusal names the field the client has to change.
    #[test]
    fn a_named_tool_the_request_does_not_offer_is_refused_naming_tool_choice() {
        let body = format!(
            r#"{{"tools":{WEATHER_TOOLS},"tool_choice":{{"type":"function","function":{{"name":"absent"}}}}}}"#
        );
        let error = plan(
            &chat(&body),
            &[1, 2, 3],
            PromptOrigin::CertifiedTemplate,
            &synthetic(),
            ReasoningIntent::Unspecified,
            false,
        )
        .expect_err("the named tool is not offered");
        let ConstraintError::Param(refusal) = error else {
            panic!("a refusal, not an unreadable body");
        };
        assert_eq!(refusal.param(), Some("tool_choice"));
    }

    /// Which reachable tool promises its schema, by choice and policy. A named
    /// choice promises only a strict tool, and only where the policy rejects
    /// what it cannot enforce.
    #[test]
    fn promises_follow_the_choice_strictness_and_policy() {
        let strict_tools = HashSet::from(["s".to_owned()]);
        let named = |name: &str| ToolChoice::Named(name.to_owned());
        let rejecting = ConstraintPolicy::DefaultStrictFalseAndRejectUnsupported;
        let best_effort = ConstraintPolicy::DefaultStrictFalseAndBestEffort;
        for (choice, policy, promised) in [
            (ToolChoice::Auto, rejecting, ["s"].as_slice()),
            (ToolChoice::Required, rejecting, &["s"]),
            (named("n"), rejecting, &[]),
            (named("s"), rejecting, &["s"]),
            (ToolChoice::None, rejecting, &[]),
            (ToolChoice::Auto, best_effort, &[]),
            (named("s"), best_effort, &[]),
        ] {
            let promises = Promises {
                choice: &choice,
                strict_tools: &strict_tools,
                tool_call_policy: policy,
                response_format_policy: ConstraintPolicy::ForceStrictTrueAndRejectUnsupported,
            };
            let got: Vec<&str> = ["s", "n"]
                .into_iter()
                .filter(|tool| promises.tool(tool))
                .collect();
            assert_eq!(got, promised, "{choice:?} {policy:?}");
        }
    }

    /// A schema whose property order a grammar has to keep.
    const ORDERED_SCHEMA: &str = r#"{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}},"required":["zeta","alpha"]}"#;

    const LOOKUP_TOOL: &str = r#"{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"count":{"type":"integer"}},"required":["count"]}}}"#;

    const STORE_TOOL: &str = r#"{"type":"function","function":{"name":"store","parameters":{"type":"object","properties":{"owner":{"type":"string"}},"required":["owner"]}}}"#;

    /// The documents of the Mach architectures cascade serves.
    const MACH_DOCUMENTS: &[(&str, &str)] = &[
        ("nemotron_3_5", specs::NEMOTRON_3_5),
        ("hy_v4", specs::HY_V4),
        ("mistral_large4", specs::MISTRAL_LARGE4),
        ("glm5_3", specs::GLM5_3),
    ];

    /// Nemotron 3.5's prompt tails: its prompt spells `<think>` as 12 and
    /// `</think>` as 13, so a tail ending at the open starts in reasoning.
    const THINKING: &[u32] = &[12];
    const ANSWERING: &[u32] = &[12, 13];

    fn nemotron() -> ModelFormat {
        ModelFormat::from_document(specs::NEMOTRON_3_5).expect("the document validates")
    }

    fn json_schema_format() -> String {
        format!(
            r#""response_format":{{"type":"json_schema","json_schema":{{"name":"answer","strict":true,"schema":{ORDERED_SCHEMA}}}}}"#
        )
    }

    fn planned<'a>(
        chat: &ChatConstraints<'a>,
        planner: &dyn Planner,
        prompt: &[u32],
        reasoning: ReasoningIntent,
    ) -> Plan<'a> {
        plan(
            chat,
            prompt,
            PromptOrigin::CertifiedTemplate,
            planner,
            reasoning,
            false,
        )
        .expect("the request plans")
    }

    /// A `json_schema` grammar keeps the client's property order, and ends
    /// the answer itself, so no stop is honored inside it.
    #[test]
    fn a_json_schema_plans_a_grammar_in_the_clients_property_order() {
        let body = format!(r#"{{{},"stop":["END"]}}"#, json_schema_format());
        let plan = planned(&chat(&body), &nemotron(), ANSWERING, ReasoningIntent::Off);
        let grammar = plan.grammar.expect("a json_schema is enforced");
        let zeta = grammar.find("zeta").expect("the grammar holds zeta");
        let alpha = grammar.find("alpha").expect("the grammar holds alpha");
        assert!(zeta < alpha, "{grammar}");
        assert!(
            plan.stop.is_empty(),
            "the grammar ends the answer, not a stop"
        );
        assert!(!plan.reports_tool_calls);
    }

    #[test]
    fn a_json_object_plans_a_grammar() {
        let chat = chat(r#"{"response_format":{"type":"json_object"}}"#);
        let plan = planned(&chat, &nemotron(), ANSWERING, ReasoningIntent::Off);
        assert!(plan.grammar.is_some(), "json_object is enforced");
    }

    #[test]
    fn tools_and_a_response_format_plan_one_grammar() {
        let body = format!(r#"{{"tools":[{LOOKUP_TOOL}],{}}}"#, json_schema_format());
        let plan = planned(&chat(&body), &nemotron(), ANSWERING, ReasoningIntent::Off);
        let grammar = plan.grammar.expect("a grammar holds both");
        assert!(
            grammar.contains("lookup") && grammar.contains("zeta"),
            "{grammar}"
        );
        assert!(plan.reports_tool_calls);
    }

    /// Every Mach document forces a call under `required`, with a grammar
    /// `auto` does not plan.
    #[test]
    fn a_required_tool_choice_plans_a_grammar_that_forces_a_call() {
        let auto = format!(r#"{{"tools":[{LOOKUP_TOOL}]}}"#);
        let required = format!(r#"{{"tools":[{LOOKUP_TOOL}],"tool_choice":"required"}}"#);
        for (name, document) in MACH_DOCUMENTS {
            let format = ModelFormat::from_document(document).expect("the document validates");
            let auto = planned(&chat(&auto), &format, &[], ReasoningIntent::Off);
            let required = planned(&chat(&required), &format, &[], ReasoningIntent::Off);
            let grammar = required.grammar.expect("a required call is enforced");
            assert_ne!(Some(&grammar), auto.grammar.as_ref(), "{name}");
            assert!(required.reports_tool_calls, "{name}");
        }
    }

    #[test]
    fn a_named_tool_choice_plans_a_grammar_for_that_tool_alone() {
        let body = format!(
            r#"{{"tools":[{LOOKUP_TOOL},{STORE_TOOL}],"tool_choice":{{"type":"function","function":{{"name":"store"}}}}}}"#
        );
        let plan = planned(&chat(&body), &nemotron(), ANSWERING, ReasoningIntent::Off);
        let grammar = plan.grammar.expect("a named call is enforced");
        assert!(grammar.contains("store"), "{grammar}");
        assert!(
            !grammar.contains("lookup"),
            "only the named tool is callable: {grammar}"
        );
    }

    /// A strict tool, offered beside a plain one and never called, whose
    /// `enum`s no value meets: strings beside `integer`, a scalar beside
    /// `array`.
    const UNSATISFIABLE_ENUM_TOOLS: &str = r#"[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"count":{"type":"integer"}}}}},{"type":"function","function":{"name":"book","strict":true,"parameters":{"type":"object","properties":{"guests":{"type":"integer","enum":["1","any"]},"tags":{"type":"array","items":{"type":"string"},"enum":["a"]}}}}}]"#;

    fn glm5_3_under(policy: ConstraintPolicy) -> ModelFormat {
        ModelFormat::from_document(specs::GLM5_3)
            .expect("the document validates")
            .with_tool_call_policy(policy)
    }

    /// A best-effort plan drops each `enum` no value meets, keeps its `type`
    /// and `items`, and reports the drop, so the grammar carries no pair the
    /// compiler refuses.
    #[test]
    fn a_best_effort_plan_drops_an_enum_no_value_meets() {
        let body = format!(r#"{{"tools":{UNSATISFIABLE_ENUM_TOOLS}}}"#);
        let format = glm5_3_under(ConstraintPolicy::DefaultStrictFalseAndBestEffort);
        let plan = planned(&chat(&body), &format, &[], ReasoningIntent::Off);
        let grammar = plan.grammar.expect("a strict tool is held");
        assert!(!grammar.contains("enum"), "{grammar}");
        assert!(
            grammar.contains(
                r#""properties":{"guests":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"}}}"#
            ),
            "{grammar}"
        );
        let dropped: Vec<(&str, &str, &str)> = plan
            .dropped
            .iter()
            .map(|record| {
                (
                    record.tool.as_str(),
                    record.parameter.as_str(),
                    record.keyword,
                )
            })
            .collect();
        assert_eq!(
            dropped,
            [("book", "tags", "enum"), ("book", "guests", "enum")]
        );
    }

    /// A rejecting policy refuses the strict tool's dropped `enum`, naming
    /// where it sits, rather than sending the engine a pair it refuses.
    #[test]
    fn a_rejecting_plan_refuses_an_enum_no_value_meets() {
        let body = format!(r#"{{"tools":{UNSATISFIABLE_ENUM_TOOLS}}}"#);
        let format = glm5_3_under(ConstraintPolicy::DefaultStrictFalseAndRejectUnsupported);
        let error = plan(
            &chat(&body),
            &[],
            PromptOrigin::CertifiedTemplate,
            &format,
            ReasoningIntent::Off,
            false,
        )
        .expect_err("the strict tool promised its enum");
        let ConstraintError::Param(refusal) = error else {
            panic!("a refusal, not an unreadable body");
        };
        assert_eq!(refusal.param(), Some("tools"));
        assert_eq!(
            refusal.message(),
            "constrained decoding cannot enforce enum at tools.book.function.parameters.tags"
        );
        assert_eq!(refusal.grammar_refusal(), Some("dropped_constraint"));
    }

    /// A prompt that opens reasoning starts the response inside it, and the
    /// grammar lets that block close before the answer it holds.
    #[test]
    fn a_reasoning_prompt_gates_the_grammar_after_its_reasoning_block() {
        let body = format!("{{{}}}", json_schema_format());
        let chat = chat(&body);
        let thinking = planned(&chat, &nemotron(), THINKING, ReasoningIntent::On);
        let answering = planned(&chat, &nemotron(), ANSWERING, ReasoningIntent::Off);
        assert_eq!(thinking.seed.initial_state, InitialReasoningState::Active);
        assert_eq!(
            answering.seed.initial_state,
            InitialReasoningState::Inactive
        );
        assert_ne!(thinking.grammar, answering.grammar);
    }
}
