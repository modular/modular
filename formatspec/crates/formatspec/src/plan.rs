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

//! `plan_constraints`: the coordinated front door for a tool-calling or
//! structured-output request.
//!
//! It takes the request inputs once and returns the grammar payload and the
//! parser seed together. Because the grammar fold and the parser seed read the
//! same resolved reasoning decision, they cannot drift. All the tool-choice and
//! reasoning policy hosts used to duplicate lives here, single-sourced: choice
//! parsing, named-tool narrowing, the forced-single-call rule, the tool-count
//! bound, and reasoning-prefix capability checks.

use std::collections::{BTreeMap, BTreeSet};

use formatspec_wire::{GrammarPayload, TokenId};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    constrain::{
        PlanError, RejectReason, ResolvedRequest, ToolChoiceMode, ToolSchema,
        grammar_with_envelopes,
    },
    envelope::{Envelope, IdSpanCall, IdSpanEnvelope},
    reasoning::{
        InitialReasoningState, PromptContext, PromptOrigin, ReasoningIntent, ReasoningMode,
        resolve_reasoning,
    },
    spec::{ArgumentSyntax, FormatSpec, GlmXmlDialect},
    value::parameter_schema::{
        ParameterPlan, SchemaPlanCause, SchemaPlanError, opened, resolve_parameter_schema,
        resolve_parameter_schema_with_fallback,
    },
};

pub(crate) mod channel_values;
mod constraint_policy;
pub(crate) mod converter_refusals;
mod numeric_literals;
mod unenforceable;

pub use constraint_policy::{ConstraintPolicy, UnknownConstraintPolicy};
pub use unenforceable::{DroppedConstraint, DroppedConstraintSource};
pub(crate) use unenforceable::{
    expand_xml_container_literals, mark_xml_json_leaves, strip_reserved_keywords,
};

/// Bounds the grammar and each best-effort parser-plan pass.
const MAX_TOOLS: usize = 512;

fn schema_is_present(response_schema: Option<&str>) -> bool {
    response_schema.is_some_and(|schema| !schema.trim().is_empty())
}

/// Parsed OpenAI `tool_choice`, carrying the named-tool name so narrowing happens
/// in Rust (the fold's [`ToolChoiceMode`] is payload-free).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    /// No tool may be called; the output is a schema or plain text.
    None,
    /// The model may call a tool (the API default).
    Auto,
    /// The model must call some tool.
    Required,
    /// The model must call this specific tool; the grammar narrows to it.
    Named(String),
    /// Neither a recognized keyword nor a well-formed named function.
    Invalid,
}

impl ToolChoice {
    /// Parses the wire form: the keyword `none`/`auto`/`required` either bare or as
    /// the JSON string the request carries (`"auto"`), or a
    /// `{"type":"function","function":{"name":".."}}` object serialized as JSON.
    /// Empty or absent is [`Auto`](ToolChoice::Auto) (the API default); anything
    /// else unrecognized is [`Invalid`](ToolChoice::Invalid).
    ///
    /// Both spellings of a keyword are accepted because a host that forwards the
    /// request's JSON value verbatim sends it quoted, and one that reads the keyword
    /// out first does not. Requiring either would make the other hand-edit the wire.
    #[must_use]
    pub fn parse(wire: &str) -> ToolChoice {
        let wire = wire.trim();
        if wire.is_empty() {
            return ToolChoice::Auto;
        }
        match serde_json::from_str::<Value>(wire) {
            Ok(Value::String(keyword)) => Self::keyword(&keyword),
            Ok(object) => object
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .map_or(ToolChoice::Invalid, |name| {
                    ToolChoice::Named(name.to_string())
                }),
            Err(_) => Self::keyword(wire),
        }
    }

    fn keyword(word: &str) -> ToolChoice {
        match word {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => ToolChoice::Invalid,
        }
    }

    fn mode(&self) -> ToolChoiceMode {
        match self {
            ToolChoice::None => ToolChoiceMode::None,
            ToolChoice::Auto => ToolChoiceMode::Auto,
            ToolChoice::Required => ToolChoiceMode::Required,
            ToolChoice::Named(_) => ToolChoiceMode::Named,
            // Unreachable: plan_constraints rejects Invalid before mode().
            ToolChoice::Invalid => ToolChoiceMode::None,
        }
    }
}

/// The request-derived inputs for [`plan_constraints`]. The resolved spec is a
/// separate argument, so the request is model-agnostic. `response_schema` is the
/// resolved JSON-Schema string (a host maps a bare `json_object` to a permissive
/// object before calling); `None` means no schema.
pub struct ConstraintRequest<'a> {
    pub tools_json: &'a str,
    pub tool_choice: ToolChoice,
    pub response_schema: Option<&'a str>,
    pub parallel_tool_calls: bool,
    /// The resolved reasoning intent. The API adapter normalizes its reasoning
    /// controls into this before calling in; `chat_template_kwargs` stay
    /// tokenizer-only and never enter here.
    pub reasoning_intent: ReasoningIntent,
}

/// [`ParserSeed`]'s encoding of a state whose own type carries no derives.
/// Serde's remote derive matches the remote exhaustively, so a new state fails
/// the build here rather than dropping out of a seed.
#[derive(Serialize, Deserialize)]
#[serde(remote = "InitialReasoningState")]
enum InitialStateShape {
    Active,
    Inactive,
    ModelDecides,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "ReasoningMode")]
enum ReasoningModeShape {
    On,
    Off,
    Adaptive,
}

/// What a host feeds to its output parser. Stays API-side (never crosses the
/// engine wire), and reads the same resolved reasoning and the same tool schemas
/// the grammar fold does, so the parser cannot diverge from the mask.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParserSeed {
    /// Whether generation begins inside a reasoning block, outside it, or the
    /// model decides.
    #[serde(with = "InitialStateShape")]
    pub initial_state: InitialReasoningState,
    #[serde(with = "ReasoningModeShape")]
    reasoning_mode: ReasoningMode,
    parse_tool_calls: bool,
    /// Stop scanning for a call once the schema branch starts.
    #[serde(default)]
    schema_alternative: bool,
    /// Per-tool value plans, by function name. Empty for every surface but
    /// `parameter_tags`, which is the one that cannot type a value without them.
    parameter_plans: BTreeMap<String, ParameterPlan>,
    /// Per-tool parameter schemas, by function name, for the syntaxes whose
    /// values nest or decode JSON-first — `namespace_xml` types its nested
    /// values against the whole schema, and `glm_xml` coerces a decoded
    /// value back toward the declared type. Omitted when empty, so a seed for
    /// any other surface keeps its bytes.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    argument_schemas: BTreeMap<String, Value>,
    /// The tools whose calls no grammar held to their schema, under a
    /// tool-call policy: their values still read by it, but a call is never
    /// partial for failing it. Omitted when empty, as `argument_schemas` is.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    lenient: BTreeSet<String>,
    /// The declared tool names under an `echoes_name` layout. The parser holds
    /// back from content only text that can still become one of them. Omitted
    /// when empty, like `argument_schemas`.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    echoed_names: BTreeSet<String>,
    /// The prompt ends with the message opener, so the model's first text,
    /// up to a special id, is a call's header. Omitted when false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    prompt_opens_message: bool,
    /// The tools declared `strict: true` that a grammar holds to their
    /// schema, under a `parameter_tags` spec. The grammar holds a call only inside its
    /// frame, so a bare function block naming one of these stays prose
    /// rather than serve arguments no grammar checked. Omitted when empty,
    /// as `argument_schemas` is.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    framed_only: BTreeSet<String>,
}

impl ParserSeed {
    /// Builds a seed without schema-derived argument plans.
    #[must_use]
    pub fn without_value_plans(
        reasoning_mode: ReasoningMode,
        initial_state: InitialReasoningState,
        parse_tool_calls: bool,
    ) -> Self {
        Self {
            initial_state,
            reasoning_mode,
            parse_tool_calls,
            schema_alternative: false,
            parameter_plans: BTreeMap::new(),
            argument_schemas: BTreeMap::new(),
            lenient: BTreeSet::new(),
            echoed_names: BTreeSet::new(),
            prompt_opens_message: false,
            framed_only: BTreeSet::new(),
        }
    }

    pub(crate) fn echoed_names(&self) -> &BTreeSet<String> {
        &self.echoed_names
    }

    pub(crate) fn prompt_opens_message(&self) -> bool {
        self.prompt_opens_message
    }

    pub(crate) fn parameter_plan(&self, function_name: &str) -> Option<&ParameterPlan> {
        self.parameter_plans.get(function_name)
    }

    pub(crate) fn argument_schema(&self, function_name: &str) -> Option<&Value> {
        self.argument_schemas.get(function_name)
    }

    /// The whole per-tool schema map, for a reader that owns its own copy.
    pub(crate) fn argument_schemas(&self) -> &BTreeMap<String, Value> {
        &self.argument_schemas
    }

    /// Whether a call to `function_name` is served only from inside its
    /// frame, where the grammar holds it to its strict schema.
    pub(crate) fn is_framed_only(&self, function_name: &str) -> bool {
        self.framed_only.contains(function_name)
    }

    /// Whether a call to `function_name` is read without being judged by its
    /// schema.
    pub(crate) fn is_lenient(&self, function_name: &str) -> bool {
        self.lenient.contains(function_name)
    }

    pub(crate) fn reasoning_mode(&self) -> ReasoningMode {
        self.reasoning_mode
    }

    /// Whether the parser reads tool calls. A request that declares no tools
    /// reads them only on a spec that
    /// [parses calls without tools](FormatSpec::parses_calls_without_tools).
    #[must_use]
    pub fn parses_tool_calls(&self) -> bool {
        self.parse_tool_calls
    }

    pub(crate) fn schema_alternative(&self) -> bool {
        self.schema_alternative
    }
}

/// The coordinated output of [`plan_constraints`]: the grammar payload for the
/// engine, or `None` when there is nothing to constrain (free generation), and
/// the parser seed for the host.
#[derive(Debug)]
pub struct Constraints {
    pub payload: Option<GrammarPayload>,
    pub seed: ParserSeed,
    /// The tool schema keywords the grammar leaves unenforced, for the host
    /// to log and count.
    pub dropped: Vec<DroppedConstraint>,
    /// The tool parameters read through a guard, for the host to log and
    /// count.
    pub guarded: Vec<GuardedParameter>,
    /// The tool schemas the plan relaxed rather than refusing, for the host
    /// to log and count.
    pub relaxed: Vec<RelaxedSchema>,
    /// The tools the tool choice offers, once per name, with how strict each
    /// is and how the grammar holds it, for the host to count. Empty when it
    /// offers none: `tool_choice: "none"`, or a schema answer that leaves no
    /// tool-call branch.
    pub offered: Vec<OfferedTool>,
    /// Whether the plan set the `response_format` schema aside, for the host
    /// to log and count: under a tool-call policy a forced tool choice leaves
    /// the turn nothing to answer but a call.
    pub response_schema_ignored: bool,
}

/// One tool the tool choice offers.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct OfferedTool {
    pub tool: String,
    /// Its effective `strict`, as the tool-call policy resolves it.
    pub strict: bool,
    pub enforcement: ToolEnforcement,
}

/// How the grammar holds one offered tool's call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolEnforcement {
    /// Its parameter schema, less what [`Constraints::dropped`] and
    /// [`Constraints::relaxed`] report.
    Schema,
    /// The call envelope and its name alone: its arguments are any JSON
    /// object.
    Envelope,
    /// No grammar holds the call.
    None,
}

impl ToolEnforcement {
    /// A short, stable label for metrics.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Schema => "schema",
            Self::Envelope => "envelope",
            Self::None => "none",
        }
    }
}

/// A parameter of a tool the grammar offers whose value a string and a
/// narrowed reading can both claim. The plan used to refuse it; the reader now
/// takes the narrowed reading only once it validates against the schema, and
/// the text as the string otherwise.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardedParameter {
    pub tool: String,
    /// `None` for the parameters the tool leaves undeclared.
    pub parameter: Option<String>,
    /// A keyword in the guard that the check never decides, such as
    /// `pattern`: a reading that meets it falls back to the string however
    /// valid it is. `None` when the guard decides every keyword it holds.
    pub undecided: Option<String>,
}

/// A tool whose parameter schema the plan cannot hold exactly, served
/// relaxed rather than refused.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RelaxedSchema {
    pub tool: String,
    /// `None` for the tool as a whole, or for the parameters it leaves
    /// undeclared.
    pub parameter: Option<String>,
    pub relaxation: Relaxation,
}

/// How one tool's schema was relaxed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Relaxation {
    /// Grammar kept; the value's guards are kept and fallback readings
    /// follow them.
    FallbackReading,
    /// The tool's grammar is opened to its declared names, each typed by
    /// its declared kinds.
    ArgumentsOpened(OpenCause),
}

impl Relaxation {
    /// A short, stable label for metrics.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::FallbackReading => "fallback_reading",
            Self::ArgumentsOpened(_) => "opened",
        }
    }
}

/// Why a tool's arguments were opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum OpenCause {
    /// The strict planner refused the schema for this cause.
    Planner(SchemaPlanCause),
    /// A root `propertyNames` the parameter-tag reader cannot read back: one
    /// that is not an `enum`/`const` whose every value spells in the key
    /// terminal. An all-spellable `enum`/`const` names keys the reader takes
    /// back verbatim, so the strict plan keeps them enforced; a pattern the
    /// planner cannot prove spellable, a mixed combo or anything else admits
    /// names the reader cannot attribute, so the tool opens.
    PropertyNames,
    /// The host asked for it after the engine refused or timed out.
    EngineRetry,
    /// The grammar was too large to encode.
    PayloadTooLarge,
    /// An embedded schema nested past what an engine compiles once its
    /// `$ref`s are expanded.
    SchemaTooDeep,
}

impl OpenCause {
    /// A short, stable label for metrics.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Planner(cause) => cause.label(),
            Self::PropertyNames => "property_names",
            Self::EngineRetry => "engine_retry",
            Self::PayloadTooLarge => "payload_too_large",
            Self::SchemaTooDeep => "schema_too_deep",
        }
    }
}

/// One `tools` entry parsed once: its function name (absent for a nameless
/// entry), its argument schema, and the `strict` it declares, if any.
type ParsedTool = (Option<String>, Option<Value>, Option<bool>);

/// Whether a declared function name is one a tool-call surface can carry.
///
/// A name is not just a label: it is rendered into the grammar as a literal and
/// read back out of the model's tokens to identify the call. A name holding a
/// space, a quote or a brace would produce a grammar that cannot be parsed back
/// unambiguously, so the request is refused rather than answered with a call
/// nobody can attribute.
///
/// OpenAI's own set is `[A-Za-z0-9_-]{1,64}`. The dot is allowed on top of it
/// because some surfaces qualify a name (`functions.get_weather`), and a caller
/// that declares the qualified form should not be refused.
fn is_callable_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name.chars().count() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

/// Parses an OpenAI `tools` array into `(name, parameters)` pairs once. Each
/// entry's name comes from `function.name` (or a top-level `name`) and its schema
/// from `function.parameters`.
///
/// An entry that declares a `function` envelope is held to the OpenAI shape:
/// `type` must be present and read `"function"`. A bare entry (name and
/// parameters at the top level) is still accepted, so the envelope is the thing
/// being validated, not the caller's choice of form.
fn parse_tool_defs(tools_json: &str) -> Result<Vec<ParsedTool>, PlanError> {
    let entries: Vec<Value> =
        serde_json::from_str(tools_json).map_err(|_| RejectReason::MalformedTools)?;
    entries
        .into_iter()
        .map(|entry| {
            let enveloped = entry.get("function");
            if enveloped.is_some() && entry.get("type").and_then(Value::as_str) != Some("function")
            {
                return Err(PlanError::Reject(RejectReason::MalformedTools));
            }
            let function = enveloped.unwrap_or(&entry);
            let name = match function.get("name") {
                // Absent is a distinct case from unusable: `tool_choice` decides
                // whether a nameless entry is fatal or merely unselectable.
                None => None,
                Some(value) => {
                    let name = value.as_str().unwrap_or_default();
                    if !is_callable_tool_name(name) {
                        return Err(PlanError::Reject(RejectReason::MalformedTools));
                    }
                    Some(name.to_string())
                }
            };
            let parameters = tool_parameters(function)?.cloned();
            let strict = function.get("strict").and_then(Value::as_bool);
            Ok((name, parameters, strict))
        })
        .collect()
}

/// A tool's schema. `"parameters": null` declares a function that takes none,
/// the same as omitting the key; carrying the null through would splice it in
/// as the schema and fail the compile on a tool the API accepts. Any other
/// non-object is refused, as the OpenAI API and vLLM type it an object.
fn tool_parameters(function: &Value) -> Result<Option<&Value>, PlanError> {
    match function.get("parameters") {
        None | Some(Value::Null) => Ok(None),
        Some(value @ Value::Object(_)) => Ok(Some(value)),
        Some(_) => Err(PlanError::Reject(RejectReason::MalformedTools)),
    }
}

/// Whether some entry of a JSON array of tools has a `parameters` that is not
/// an object: the one malformation refused even when the tools are ignored,
/// as it has no lenient reading, while the name and envelope checks are
/// deliberately looser than the reference.
fn has_non_object_parameters(tools_json: &str) -> bool {
    serde_json::from_str::<Vec<Value>>(tools_json).is_ok_and(|entries| {
        entries
            .iter()
            .any(|entry| tool_parameters(entry.get("function").unwrap_or(entry)).is_err())
    })
}

struct RequestTools {
    declared: Vec<ToolSchema>,
    narrowed: Vec<ToolSchema>,
    any_strict: bool,
    /// The names some declaration of which is strict under the plan's
    /// options: one strict declaration makes the name strict.
    strict: BTreeSet<String>,
    /// The names some declaration of which says `strict: true` itself,
    /// whatever the policy resolves.
    declared_strict: BTreeSet<String>,
}

fn request_tools(
    tools_json: &str,
    choice: &ToolChoice,
    options: &PlanOptions,
) -> Result<RequestTools, PlanError> {
    let ignores_tools = matches!(choice, ToolChoice::None | ToolChoice::Invalid);
    let parsed = match parse_tool_defs(tools_json) {
        Err(_) if ignores_tools && !has_non_object_parameters(tools_json) => Vec::new(),
        parsed => parsed?,
    };
    let mut by_name = BTreeMap::new();
    let any_strict = parsed
        .iter()
        .any(|(_, _, strict)| options.tool_is_strict(*strict));
    let strict = parsed
        .iter()
        .filter(|(_, _, strict)| options.tool_is_strict(*strict))
        .filter_map(|(name, _, _)| name.clone())
        .collect();
    let declared_strict = parsed
        .iter()
        .filter(|(_, _, strict)| *strict == Some(true))
        .filter_map(|(name, _, _)| name.clone())
        .collect();
    for (name, parameters, _) in &parsed {
        let Some(name) = name else { continue };
        if let Some(previous) = by_name.insert(name, parameters)
            && previous != parameters
        {
            return Err(RejectReason::MalformedTools.into());
        }
    }
    let declared = parsed
        .iter()
        .filter_map(|(name, parameters, _)| {
            name.as_ref().map(|name| ToolSchema {
                name: name.clone(),
                parameters: parameters.clone(),
            })
        })
        .collect();
    if ignores_tools {
        return Ok(RequestTools {
            declared,
            narrowed: Vec::new(),
            any_strict,
            strict,
            declared_strict,
        });
    }

    let narrowed = match choice {
        ToolChoice::None | ToolChoice::Invalid => Vec::new(),
        ToolChoice::Auto | ToolChoice::Required => parsed
            .into_iter()
            .map(|(name, parameters, _)| {
                name.map(|name| ToolSchema { name, parameters })
                    .ok_or(PlanError::Reject(RejectReason::MalformedTools))
            })
            .collect::<Result<_, PlanError>>()?,
        ToolChoice::Named(wanted) => {
            let kept: Vec<ToolSchema> = parsed
                .into_iter()
                .filter_map(|(name, parameters, _)| match name {
                    Some(name) if name == *wanted => Some(ToolSchema { name, parameters }),
                    _ => None,
                })
                .collect();
            if kept.is_empty() {
                return Err(RejectReason::NamedToolAbsent(wanted.clone()).into());
            }
            kept
        }
    };
    Ok(RequestTools {
        declared,
        narrowed,
        any_strict,
        strict,
        declared_strict,
    })
}

/// Every tool's plan, and which parameters of the tools the grammar offers
/// are read through a guard. A parameter that reads behind a fallback is
/// reported as relaxed instead, though its arms carry guards. A `lenient`
/// tool's calls no grammar held to its schema, so it reads like one the
/// choice does not offer, and leniently.
fn resolve_parameter_plans(
    tools: &RequestTools,
    lenient: &BTreeSet<String>,
    relaxed: bool,
) -> Result<(BTreeMap<String, ParameterPlan>, Vec<GuardedParameter>), RejectReason> {
    let mut plans = BTreeMap::new();
    let mut guarded = Vec::new();
    for tool in &tools.narrowed {
        if lenient.contains(&tool.name) {
            if let Some(plan) = untyped_call_plan(tool, relaxed) {
                plans.insert(tool.name.clone(), plan.lenient());
            }
            continue;
        }
        let (plan, fallbacks) = if relaxed {
            resolve_parameter_schema_with_fallback(tool.parameters.as_ref())
        } else {
            resolve_parameter_schema(tool.parameters.as_ref()).map(|plan| (plan, Vec::new()))
        }
        .map_err(|error| RejectReason::ToolParameterSchema {
            tool: tool.name.clone(),
            error,
        })?;
        guarded.extend(
            plan.guarded()
                .filter(|(parameter, _)| {
                    !fallbacks.iter().any(|fell| fell.as_deref() == *parameter)
                })
                .map(|(parameter, undecided)| GuardedParameter {
                    tool: tool.name.clone(),
                    parameter: parameter.map(str::to_string),
                    undecided: undecided.map(str::to_string),
                }),
        );
        plans.insert(tool.name.clone(), plan);
    }
    let mut additional_count = 0;
    for tool in &tools.declared {
        if plans.contains_key(&tool.name) {
            continue;
        }
        if additional_count == MAX_TOOLS {
            break;
        }
        additional_count += 1;
        if let Some(plan) = untyped_call_plan(tool, relaxed) {
            let plan = if lenient.contains(&tool.name) {
                plan.lenient()
            } else {
                plan
            };
            plans.insert(tool.name.clone(), plan);
        }
    }
    Ok((plans, guarded))
}

/// The plan a call reads with when no grammar typed its arguments, or `None`
/// when the strict options refuse its schema.
fn untyped_call_plan(tool: &ToolSchema, relaxed: bool) -> Option<ParameterPlan> {
    match resolve_parameter_schema(tool.parameters.as_ref()) {
        Ok(plan) => Some(plan),
        // In no grammar, opening it changes no payload — but a call to it
        // still reads: by its guards' fallback where the schema has one, by
        // kind otherwise.
        Err(_) if relaxed => Some(
            resolve_parameter_schema_with_fallback(tool.parameters.as_ref())
                .map(|(plan, _)| plan)
                .unwrap_or_else(|_| {
                    tool.parameters
                        .as_ref()
                        .and_then(opened::opened_schema)
                        .and_then(|schema| resolve_parameter_schema(Some(&schema)).ok())
                        .unwrap_or_else(ParameterPlan::open)
                }),
        ),
        Err(_) => None,
    }
}

/// DISTINF-657: a tool whose parameter schema the strict plan
/// refuses is served rather than failed. The exact rewrite runs first, then
/// the plan; a value whose two readings the strict plan cannot order keeps
/// the tool's grammar and reads behind its guards, reported per parameter,
/// and whatever else still refuses — or roots a `propertyNames` the tag
/// reader cannot read back — opens the tool, as does `with_open_tools` on
/// the open-tools re-plan the orchestrator asks for after an engine grammar
/// failure, except a tool whose declared parameters are already
/// the language its opening would synthesize: that one is left as declared,
/// unreported. Each relaxation is reported.
fn relax_tool_schemas<'a>(
    tools: impl Iterator<Item = &'a mut ToolSchema>,
    dropped: &mut Vec<DroppedConstraint>,
    relaxed: &mut Vec<RelaxedSchema>,
    options: &PlanOptions,
) {
    for tool in tools {
        if let Some(parameters) = tool.parameters.as_mut() {
            opened::rewrite_single_branch_union(parameters);
        }
        let planned = resolve_parameter_schema_with_fallback(tool.parameters.as_ref());
        let cause = match &planned {
            Err(error) => Some(OpenCause::Planner(error.cause)),
            // A root `propertyNames` the tag reader cannot read back still
            // opens the tool: names it cannot attribute decide that, not a
            // value that read with a fallback. An `enum`/`const` of spellable
            // names is readable, so it stays enforced.
            Ok(_)
                if tool
                    .parameters
                    .as_ref()
                    .is_some_and(opened::has_root_property_names) =>
            {
                Some(OpenCause::PropertyNames)
            }
            Ok(_)
                if options.open_tools
                    && tool
                        .parameters
                        .as_ref()
                        .is_some_and(|parameters| !opened::is_trivially_open(parameters)) =>
            {
                // The open-tools re-plan after an engine grammar failure
                // re-asks the engine for a changed grammar; a tool already
                // open in its declared parameters
                // changes nothing, so it stays as declared, unreported.
                Some(OpenCause::EngineRetry)
            }
            Ok((_, fallbacks)) => {
                for parameter in fallbacks {
                    relaxed.push(RelaxedSchema {
                        tool: tool.name.clone(),
                        parameter: parameter.clone(),
                        relaxation: Relaxation::FallbackReading,
                    });
                }
                None
            }
        };
        if let Some(cause) = cause {
            open_tool(tool, dropped, relaxed, cause);
        }
    }
}

/// The `hy_v4` tag holds only a strict tool with keys to its schema, and gives
/// every other tool any pairs (it joins `envelopes`). A strict tool without
/// keys takes no arguments when its schema closes the object, and any pairs
/// when its schema admits any object. The tag cannot hold any other strict tool
/// without keys, so it is refused unless the policy serves it best effort. A
/// tool the policy leaves non-strict is already in `envelopes`.
fn sort_hy_v4_tools(
    tools: &mut RequestTools,
    options: &PlanOptions,
    envelopes: &mut BTreeSet<String>,
) -> Result<(), RejectReason> {
    let refuses = options.tool_call_policy.reject_unsupported();
    for tool in &mut tools.narrowed {
        let strict = tools.strict.contains(&tool.name);
        let field = |key| tool.parameters.as_ref().and_then(|schema| schema.get(key));
        let keyed = field("properties")
            .and_then(Value::as_object)
            .is_some_and(|p| !p.is_empty())
            || field("required")
                .and_then(Value::as_array)
                .is_some_and(|r| !r.is_empty());
        let closed = field("additionalProperties") == Some(&Value::Bool(false));
        let open = tool
            .parameters
            .as_ref()
            .is_none_or(opened::is_trivially_open);
        if keyed {
            if !strict {
                envelopes.insert(tool.name.clone());
            }
        } else if strict && closed {
            tool.parameters =
                Some(serde_json::json!({"type": "object", "additionalProperties": false}));
        } else if strict && refuses && !open {
            let keyword = if field("type") == Some(&Value::from("object")) {
                "additionalProperties"
            } else {
                "type"
            };
            return Err(RejectReason::ToolParameterSchema {
                tool: tool.name.clone(),
                error: SchemaPlanError {
                    parameter: None,
                    cause: SchemaPlanCause::UnsupportedKeyword(keyword),
                },
            });
        } else {
            envelopes.insert(tool.name.clone());
        }
    }
    Ok(())
}

/// Opening a tool: the fold receives the synthesized schema in place of the
/// tool's own, the drops the old schema earned go with it (they describe a
/// grammar no longer being built), and the opening is reported once. A tool
/// no declared name survives, or whose synthesized schema itself will not
/// plan, is opened as today's no-schema pair.
fn open_tool(
    tool: &mut ToolSchema,
    dropped: &mut Vec<DroppedConstraint>,
    relaxed: &mut Vec<RelaxedSchema>,
    cause: OpenCause,
) {
    dropped.retain(|record| {
        record.source != DroppedConstraintSource::ToolParameters || record.tool != tool.name
    });
    let mut opened = ToolSchema {
        name: tool.name.clone(),
        parameters: tool
            .parameters
            .as_ref()
            .and_then(opened::opened_schema)
            .filter(|schema| resolve_parameter_schema(Some(schema)).is_ok()),
    };
    // Flat typed properties carry nothing the drops act on; running them
    // keeps that invariant honest should the synthesizer learn a new shape.
    dropped.extend(unenforceable::drop_unenforceable(&mut opened));
    *tool = opened;
    relaxed.push(RelaxedSchema {
        tool: tool.name.clone(),
        parameter: None,
        relaxation: Relaxation::ArgumentsOpened(cause),
    });
}

/// The policy tool calls are planned under when the host names none: a tool is
/// strict only when it declares `"strict": true`, and a keyword the grammar
/// cannot enforce is dropped rather than refused.
pub const DEFAULT_TOOL_CALL_POLICY: ConstraintPolicy =
    ConstraintPolicy::DefaultStrictFalseAndBestEffort;

/// The policy a `response_format` is planned under when the host names none: a
/// schema is held only when it says `strict: true`, and a keyword the grammar
/// cannot hold is dropped.
pub const DEFAULT_RESPONSE_FORMAT_POLICY: ConstraintPolicy =
    ConstraintPolicy::DefaultStrictFalseAndBestEffort;

/// How far a plan may relax a tool's schema rather than refuse the request, the
/// tool-call policy that decides which tools' schemas the grammar holds at all,
/// and the response-format policy that decides whether a `response_format`
/// keyword the grammar cannot hold is dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlanOptions {
    relax_tool_schemas: bool,
    open_tools: bool,
    tool_call_policy: ConstraintPolicy,
    response_format_policy: ConstraintPolicy,
}

impl Default for PlanOptions {
    fn default() -> Self {
        PlanOptions {
            relax_tool_schemas: false,
            open_tools: false,
            tool_call_policy: DEFAULT_TOOL_CALL_POLICY,
            response_format_policy: DEFAULT_RESPONSE_FORMAT_POLICY,
        }
    }
}

impl PlanOptions {
    /// `plan_constraints`'s own behavior: refuse what cannot be planned
    /// exactly.
    #[must_use]
    pub fn strict() -> Self {
        Self::default()
    }

    /// Serve a tool whose schema cannot be planned or compiled exactly,
    /// relaxed and reported. The keywords the grammar compiler refuses are
    /// dropped or rewritten on every argument syntax, because every syntax
    /// hands the tool's schema to that compiler; the tag reader's own
    /// relaxations (fallback readings, opening a tool's arguments) apply to
    /// `parameter_tags` surfaces. The engine-failure re-plan also opens
    /// `namespace_xml` and Harmony tool arguments.
    #[must_use]
    pub fn relaxed() -> Self {
        Self {
            relax_tool_schemas: true,
            ..Self::default()
        }
    }

    /// Plan every tool under `policy`, [`DEFAULT_TOOL_CALL_POLICY`] unless set.
    ///
    /// A tool the policy resolves to non-strict is held to the call envelope
    /// alone, its arguments any JSON object: none of its schema's keywords is
    /// dropped, relaxed or reported, and its calls read by that schema without
    /// being judged by it. Beside a `response_format`, `auto` keeps every
    /// tool's call as the JSON's alternative, and a forced choice sets the
    /// schema aside rather than refusing the request, as MAX Serve does.
    /// [`ConstraintPolicy::ForceUnconstrained`] folds no tool into the grammar
    /// and reads every call that way.
    #[must_use]
    pub fn with_tool_call_policy(mut self, policy: ConstraintPolicy) -> Self {
        self.tool_call_policy = policy;
        self
    }

    /// The tool-call policy these options plan under.
    #[must_use]
    pub fn tool_call_policy(&self) -> ConstraintPolicy {
        self.tool_call_policy
    }

    /// Plan a `response_format` under `policy`, its
    /// [default](DEFAULT_RESPONSE_FORMAT_POLICY) unless set. The host resolves
    /// the request's `strict` against it and hands the plan the schema the
    /// grammar holds; the plan reads only whether a keyword the grammar
    /// compiler refuses is dropped, under a `_best_effort` policy, or left for
    /// the host to refuse. Only [`relaxed`](Self::relaxed) planning reads it:
    /// strict planning refuses whatever it cannot hold exactly.
    #[must_use]
    pub fn with_response_format_policy(mut self, policy: ConstraintPolicy) -> Self {
        self.response_format_policy = policy;
        self
    }

    /// The response-format policy these options plan under.
    #[must_use]
    pub fn response_format_policy(&self) -> ConstraintPolicy {
        self.response_format_policy
    }

    /// Whether a tool declaring `requested` as its `strict` is strict under the
    /// policy.
    fn tool_is_strict(&self, requested: Option<bool>) -> bool {
        self.tool_call_policy.resolve_strict(requested)
    }

    /// Whether no grammar holds any tool.
    fn unconstrained_tools(&self) -> bool {
        self.tool_call_policy.is_unconstrained()
    }

    /// Additionally open every offered tool's arguments on `parameter_tags`
    /// and non-channelled `namespace_xml` surfaces: the re-plan the
    /// orchestrator asks for after an engine grammar failure. A
    /// tool whose opening cannot change the language — already an open
    /// object — stays as declared, so the engine is not re-asked for the same
    /// language with a report beside it. The compiler-refusal rewrites are
    /// skipped on those surfaces: every schema is replaced by its opened one, so
    /// they would be dead work.
    #[must_use]
    pub fn with_open_tools(mut self) -> Self {
        self.relax_tool_schemas = true;
        self.open_tools = true;
        self
    }
}

/// How deep an argument schema may nest. The seed carries it two levels
/// down, and a host reads the seed back under serde_json's limit of 128.
const MAX_ARGUMENT_SCHEMA_DEPTH: usize = 120;

/// Why a declared tool's schema is not seeded.
const UNSEEDED_REASON: &str =
    "the parser seed does not carry this schema, so a call to the tool reads untyped";

/// Declared `namespace_xml` schemas, with offered tools first so the seed's
/// bound cannot displace them. An offered schema too deep for the seed refuses
/// the request; an unused one too deep, or past the seed's bound, is reported
/// in `dropped` and reads untyped. A `lenient` tool's schema no grammar
/// holds, so one too deep reads untyped unreported.
fn resolve_argument_schemas(
    tools: &RequestTools,
    lenient: &BTreeSet<String>,
    dropped: &mut Vec<DroppedConstraint>,
) -> Result<BTreeMap<String, Value>, RejectReason> {
    let mut schemas = BTreeMap::new();
    let mut unseeded = |tool: &ToolSchema| {
        if !lenient.contains(&tool.name) {
            dropped.push(DroppedConstraint::new(
                DroppedConstraintSource::ToolParameters,
                tool.name.clone(),
                String::new(),
                "parameters",
                UNSEEDED_REASON,
            ));
        }
    };
    for (tool, offered) in tools
        .narrowed
        .iter()
        .map(|tool| (tool, !lenient.contains(&tool.name)))
        .chain(tools.declared.iter().map(|tool| (tool, false)))
    {
        if schemas.contains_key(&tool.name) {
            continue;
        }
        let Some(parameters) = &tool.parameters else {
            continue;
        };
        if schemas.len() == MAX_TOOLS {
            unseeded(tool);
            continue;
        }
        match seedable(parameters) {
            Ok(()) => {
                schemas
                    .entry(tool.name.clone())
                    .or_insert_with(|| parameters.clone());
            }
            Err(cause) if offered => {
                return Err(RejectReason::ToolParameterSchema {
                    tool: tool.name.clone(),
                    error: SchemaPlanError {
                        parameter: None,
                        cause,
                    },
                });
            }
            Err(_) => unseeded(tool),
        }
    }
    Ok(schemas)
}

/// Whether a schema nests within [`MAX_ARGUMENT_SCHEMA_DEPTH`].
fn seedable(schema: &Value) -> Result<(), SchemaPlanCause> {
    let mut pending = vec![(schema, 1)];
    while let Some((value, depth)) = pending.pop() {
        let is_container = value.is_array() || value.is_object();
        if is_container && depth > MAX_ARGUMENT_SCHEMA_DEPTH {
            return Err(SchemaPlanCause::TooDeep);
        }
        match value {
            Value::Array(values) => pending.extend(values.iter().map(|v| (v, depth + 1))),
            Value::Object(object) => pending.extend(object.values().map(|v| (v, depth + 1))),
            _ => {}
        }
    }
    Ok(())
}

/// Plans the grammar payload and parser seed for one request against a resolved
/// `spec` under the default tool-call policy, refusing what cannot be planned
/// exactly: [`plan_constraints_with`] under [`PlanOptions::strict`].
///
/// # Errors
///
/// Returns a [`RejectReason`] for an unrecognized tool choice, malformed or
/// over-many tools, an absent named tool, a malformed response schema, adaptive
/// reasoning under a forced constraint, or an unresolvable reasoning state; and
/// [`InternalError`](crate::InternalError) if the grammar fold fails.
pub fn plan_constraints(
    spec: &FormatSpec,
    req: &ConstraintRequest,
    prompt: &PromptContext,
) -> Result<Constraints, PlanError> {
    plan_constraints_with(spec, req, prompt, &PlanOptions::strict())
}

/// Plans the grammar payload and parser seed for one request against a
/// resolved `spec`, under explicit [`PlanOptions`]. The caller resolves the
/// model key, so there is no unknown-model error; the only failures are
/// request-level rejects or an internal render failure.
///
/// Under [`PlanOptions::relaxed`] a tool's parameter schema no longer fails
/// the request at planning: the keywords the grammar compiler refuses are
/// dropped first and reported in [`Constraints::dropped`], on every argument
/// syntax. On a `parameter_tags` surface the rest follows: a single-branch
/// root union is rewritten exactly
/// to the `allOf` form, a value whose two readings the plan cannot order
/// keeps the tool's grammar and reads behind its guards, and any other
/// refusal the planner reports opens that tool to its declared names typed
/// by their declared kinds, as does [`PlanOptions::with_open_tools`] for
/// every offered tool on the open-tools re-plan after an engine grammar
/// failure, whose opening changes the language. That re-plan also opens
/// `namespace_xml` and Harmony tool arguments. Each relaxation is reported
/// in [`Constraints::relaxed`], and [`plan_constraints`] keeps the strict
/// behavior unchanged.
///
/// A Harmony request from a rendered template whose grammar cannot be built
/// within the planner's budget, or that is re-planned with open tools after
/// an engine or frame failure, is planned as a pretokenized one is when it
/// promises nothing a grammar alone keeps: no grammar, every call read
/// leniently, as before Beam had a grammar. One that promises something is
/// refused.
///
/// # Errors
///
/// Returns a [`RejectReason`] for an unrecognized tool choice, malformed or
/// over-many tools, an absent named tool, a malformed response schema, adaptive
/// reasoning under a forced constraint, or an unresolvable reasoning state; and
/// [`InternalError`](crate::InternalError) if the grammar fold fails.
pub fn plan_constraints_with(
    spec: &FormatSpec,
    req: &ConstraintRequest,
    prompt: &PromptContext,
    options: &PlanOptions,
) -> Result<Constraints, PlanError> {
    let held = matches!(spec.envelope(), Envelope::Harmony(_))
        && prompt.origin != PromptOrigin::Pretokenized;
    if !held {
        return plan_constraints_inner(spec, req, prompt, options, false);
    }
    // A Harmony request that promises nothing a grammar alone keeps (no
    // `response_format`, required or named choice, strict tool or single
    // call) was served without one before Beam's grammar existed, so where
    // the grammar cannot be built, or the engine could not use the one it
    // got, it is served that way again rather than refused. The read-only
    // plan refuses exactly the requests that promise something.
    let read_only = || plan_constraints_inner(spec, req, prompt, options, true);
    let promised = |planned: &Result<Constraints, PlanError>| {
        matches!(
            planned,
            Err(PlanError::Reject(RejectReason::NeedsConstrainedDecoding(_)))
        )
    };
    if options.open_tools {
        let unconstrained = read_only();
        if !promised(&unconstrained) {
            return unconstrained;
        }
    }
    match plan_constraints_inner(spec, req, prompt, options, false) {
        Err(refused @ PlanError::Reject(RejectReason::ToolParameterSchema { .. })) => {
            let unconstrained = read_only();
            if promised(&unconstrained) {
                Err(refused)
            } else {
                unconstrained
            }
        }
        planned => planned,
    }
}

/// [`plan_constraints_with`] for one reading of the request: with
/// `read_only`, a Harmony surface plans no grammar, as for a pretokenized
/// prompt.
fn plan_constraints_inner(
    spec: &FormatSpec,
    req: &ConstraintRequest,
    prompt: &PromptContext,
    options: &PlanOptions,
    read_only: bool,
) -> Result<Constraints, PlanError> {
    if matches!(req.tool_choice, ToolChoice::Invalid) {
        return Err(RejectReason::InvalidToolChoice.into());
    }

    let mut request_tools = request_tools(req.tools_json, &req.tool_choice, options)?;
    // The count bound precedes every per-tool pass: the rewrites and plans
    // below cost what the client's schemas cost, and a request refused on
    // count alone must not pay for them first.
    if request_tools.narrowed.len() > MAX_TOOLS {
        return Err(RejectReason::TooManyTools {
            count: request_tools.narrowed.len(),
            max: MAX_TOOLS,
        }
        .into());
    }
    let nothing_to_require = request_tools.narrowed.is_empty();
    let schema_present = schema_is_present(req.response_schema);
    // A Harmony grammar starts at the message start a template's generation
    // prompt ends at. No id marks a Harmony header, so where a pretokenized
    // prompt left the turn only the parser learns, by decoding the prompt's
    // tail (`parser_after`), and such a prompt is read, not constrained: its
    // tools plan the way `force_unconstrained` plans them, and whatever only a
    // grammar could guarantee is refused. Under that policy the host already
    // chose unconstrained tools, and under a best-effort one a strict tool is
    // served with what the grammar holds, here nothing.
    // A request whose grammar could not be built plans the same way when it
    // promises nothing (`read_only`).
    // TODO(MXTOOLS-959): plan from the decoded prompt tail, as the parser
    // starts from it, so a pretokenized prompt is constrained too.
    let parse_only = matches!(spec.envelope(), Envelope::Harmony(_))
        && (prompt.origin == PromptOrigin::Pretokenized || read_only);
    if parse_only {
        let offers_tools = !matches!(req.tool_choice, ToolChoice::None);
        let needs = if schema_present {
            Some("response_format")
        } else if options.unconstrained_tools() {
            None
        } else if matches!(req.tool_choice, ToolChoice::Required) {
            Some("tool_choice \"required\"")
        } else if matches!(req.tool_choice, ToolChoice::Named(_)) {
            Some("a named tool_choice")
        } else if offers_tools
            && request_tools.any_strict
            && options.tool_call_policy.reject_unsupported()
        {
            Some("a strict tool")
        } else if !nothing_to_require && !req.parallel_tool_calls {
            Some("parallel_tool_calls: false")
        } else {
            None
        };
        if let Some(guarantee) = needs {
            return Err(RejectReason::NeedsConstrainedDecoding(guarantee).into());
        }
    }
    let unconstrained = options.unconstrained_tools() || parse_only;
    // Under `force_unconstrained` the choice still offers its tools, but no
    // grammar holds one: a call to one is any text within the call markers.
    let mut offered = Vec::new();
    if unconstrained {
        offered = offered_tools(&request_tools, |_| ToolEnforcement::None);
        request_tools.narrowed.clear();
    }
    // A tool the policy leaves non-strict keeps its schema for reading calls
    // back, but none of the passes below rewrites or reports it: the grammar
    // holds its envelope alone.
    let mut envelopes: BTreeSet<String> = request_tools
        .narrowed
        .iter()
        .filter(|tool| !request_tools.strict.contains(&tool.name))
        .map(|tool| tool.name.clone())
        .collect();
    if spec.argument_syntax() == ArgumentSyntax::GlmXml
        && spec.glm_xml_dialect() == GlmXmlDialect::HyV4
    {
        sort_hy_v4_tools(&mut request_tools, options, &mut envelopes)?;
    }
    // The calls no grammar holds to their schema read leniently. Under
    // `force_unconstrained` that is every declared tool, strict or not.
    let lenient: BTreeSet<String> = if unconstrained {
        request_tools
            .declared
            .iter()
            .map(|tool| tool.name.clone())
            .collect()
    } else {
        envelopes.clone()
    };
    let enforced = |tool: &ToolSchema| !envelopes.contains(&tool.name);
    for tool in request_tools.narrowed.iter().filter(|tool| enforced(tool)) {
        if let Some(schema) = &tool.parameters {
            numeric_literals::check(schema).map_err(|error| RejectReason::ToolParameterSchema {
                tool: tool.name.clone(),
                error,
            })?;
        }
    }
    // Whether vLLM closes a Harmony root reads the root as the request
    // declared it, before any pass below drops one of its keywords.
    let mut closed_here = BTreeSet::new();
    if let Envelope::Harmony(_) = spec.envelope() {
        for tool in request_tools
            .narrowed
            .iter_mut()
            .filter(|tool| enforced(tool))
        {
            if channel_values::close_harmony_root(tool) {
                closed_here.insert(tool.name.clone());
            }
        }
    }
    // Two gates. The converter's refusals are the same on every argument
    // syntax, since each folds the tool's schema into a `json_schema` node
    // the compiler parses, so those rewrites follow the option alone. The
    // tag reader's relaxations (fallback readings, opening a tool) exist
    // because the parameter-tags planner cannot read some schemas, and only
    // that surface has one.
    let relaxed =
        options.relax_tool_schemas && spec.argument_syntax() == ArgumentSyntax::ParameterTags;
    // A Harmony turn has no fallback of its own once its grammar fails, so
    // its re-plan opens every offered tool as a `namespace_xml` one does.
    let open_arguments = options.open_tools
        && (matches!(spec.envelope(), Envelope::Harmony(_))
            || (spec.argument_syntax() == ArgumentSyntax::NamespaceXml
                && !matches!(spec.envelope(), Envelope::Channel(_))));
    // What that re-plan opens. A Harmony root closed to no name stays closed:
    // opening it would shrink nothing and let it take any name, which vLLM's
    // grammar never does.
    let harmony = matches!(spec.envelope(), Envelope::Harmony(_));
    let opens = |schema: &Value| {
        let closed_to_none = harmony && channel_values::harmony_closed_to_none(schema);
        !opened::is_trivially_open(schema) && !closed_to_none
    };
    let mut dropped = Vec::new();
    // The keywords the grammar compiler refuses are dropped before any other
    // pass reads the schema, so the unenforceable drops and the relaxed
    // planning below never see one. Opening arguments replaces the schemas,
    // so their converter rewrites would be dead work.
    let drops_refusals =
        options.relax_tool_schemas && !(relaxed && options.open_tools || open_arguments);
    if drops_refusals {
        // One proof budget per request, the converter's one per document:
        // every tool's `oneOf` proofs compete for it.
        let mut proof_work = converter_refusals::PROOF_WORK_BUDGET;
        // A tag surface's root union is the relaxed planner's to open, and a
        // channelled or Harmony one's root is the fold's own; every other
        // surface hands the root to the converter as it is.
        let rename_root_unions = spec.argument_syntax() != ArgumentSyntax::ParameterTags
            && !matches!(spec.envelope(), Envelope::Channel(_) | Envelope::Harmony(_));
        for tool in request_tools
            .narrowed
            .iter_mut()
            .filter(|tool| enforced(tool))
        {
            dropped.extend(converter_refusals::drop_refused_keywords(
                tool,
                &mut proof_work,
                rename_root_unions,
            ));
        }
    }
    // Harmony tools too heavy to fold are refused before any pass reads
    // them; `plan_constraints_with` then serves a request that promises
    // nothing without a grammar.
    if let Envelope::Harmony(_) = spec.envelope() {
        let mut weight = 0usize;
        for tool in request_tools.narrowed.iter().filter(|tool| enforced(tool)) {
            weight = weight.saturating_add(channel_values::harmony_schema_weight(tool));
            if weight > channel_values::HARMONY_SCHEMA_LIMIT {
                return Err(RejectReason::ToolParameterSchema {
                    tool: tool.name.clone(),
                    error: SchemaPlanError {
                        parameter: None,
                        cause: SchemaPlanCause::TooLarge,
                    },
                }
                .into());
            }
        }
    }
    // One split budget per request, every Harmony tool's values drawing on
    // it, and one for the oneOf checks that split past what it charged.
    let mut split_budget = channel_values::HARMONY_SPLIT_BUDGET;
    let mut union_budget = channel_values::HARMONY_SPLIT_BUDGET;
    let repeated = req.parallel_tool_calls
        && matches!(req.tool_choice, ToolChoice::Auto | ToolChoice::Required);
    let value_excludes = match spec.envelope() {
        Envelope::Harmony(harmony) => channel_values::harmony_value_excludes(harmony),
        _ => Vec::new(),
    };
    let mut relaxations = Vec::new();
    for tool in request_tools
        .narrowed
        .iter_mut()
        .filter(|tool| enforced(tool))
    {
        if spec.argument_syntax() == ArgumentSyntax::ParameterTags {
            dropped.extend(unenforceable::drop_unenforceable(tool));
        } else if let (ArgumentSyntax::NamespaceXml, Envelope::SectionBatch(batch)) =
            (spec.argument_syntax(), spec.envelope())
        {
            dropped.extend(unenforceable::drop_unenforceable_tagged(
                tool,
                &batch.ns_text,
            ));
        } else if spec.argument_syntax() == ArgumentSyntax::GlmXml {
            // A glm_xml tool's top-level values are bare, closed by the
            // value-close marker; everything nested below them is JSON. What
            // the compiler can hold on such a value depends on how this
            // checkpoint's vocabulary spells that marker, which the document
            // states.
            dropped.extend(unenforceable::drop_unenforceable_token_closed(
                tool,
                spec.argument_markers(),
            ));
        } else if let Envelope::Channel(_) | Envelope::Harmony(_) = spec.envelope() {
            // A channelled or Harmony tool's values are the fold's own nodes:
            // a bare string it spells, and JSON below it the compiler builds.
            if let Envelope::Harmony(harmony) = spec.envelope() {
                // Every pass below builds the tool's reference index, so its
                // cost is charged before any does. A tool past the budget is
                // refused here; `plan_constraints_with` then serves a request
                // that promises nothing without a grammar.
                let too_large = |tool: &ToolSchema, parameter| -> PlanError {
                    RejectReason::ToolParameterSchema {
                        tool: tool.name.clone(),
                        error: SchemaPlanError {
                            parameter,
                            cause: SchemaPlanCause::TooLarge,
                        },
                    }
                    .into()
                };
                if channel_values::harmony_index_overdraw(tool, &mut split_budget) {
                    return Err(too_large(tool, None));
                }
                dropped.extend(channel_values::inline_harmony_root(tool));
                dropped.extend(channel_values::drop_harmony_unread(
                    tool,
                    &harmony.call_closes,
                ));
                // The re-plan replaces a tool it opens, dropped constraints
                // and all, with flat typed properties, so the values this
                // schema spells are neither charged nor checked.
                if open_arguments && tool.parameters.as_ref().is_some_and(opens) {
                    continue;
                }
                if let Some(parameter) =
                    channel_values::harmony_split_overdraw(tool, repeated, &mut split_budget)
                {
                    return Err(too_large(tool, Some(parameter)));
                }
                dropped.extend(channel_values::drop_harmony_unions(
                    tool,
                    &value_excludes,
                    &mut union_budget,
                ));
            }
            dropped.extend(channel_values::drop_unspelled(tool));
            unenforceable::drop_escape_length_bounds(
                &tool.name,
                tool.parameters.as_mut(),
                unenforceable::Keys::Quoted,
                &mut dropped,
            );
        } else {
            let keys = if spec.argument_syntax() == ArgumentSyntax::KeyValue {
                unenforceable::Keys::Bare
            } else {
                unenforceable::Keys::Quoted
            };
            let parameters = tool.parameters.as_mut();
            unenforceable::drop_escape_length_bounds(&tool.name, parameters, keys, &mut dropped);
        }
    }
    // After the syntax passes: a bare value's pass may drop the `pattern` it
    // cannot hold and keep the `format`, which this would otherwise have taken.
    if drops_refusals {
        for tool in request_tools
            .narrowed
            .iter_mut()
            .filter(|tool| enforced(tool))
        {
            dropped.extend(converter_refusals::drop_formats_beside_patterns(tool));
        }
    }
    // Relaxed planning runs before the fold's tools are cloned, so a tool
    // opened here carries its synthesized schema into the grammar; the
    // strict options leave the schemas exactly as the drops wrote them.
    if relaxed {
        relax_tool_schemas(
            request_tools
                .narrowed
                .iter_mut()
                .filter(|tool| enforced(tool)),
            &mut dropped,
            &mut relaxations,
            options,
        );
    }
    if open_arguments {
        for tool in request_tools
            .narrowed
            .iter_mut()
            .filter(|tool| enforced(tool))
        {
            if tool.parameters.as_ref().is_some_and(opens) {
                let declared = if closed_here.contains(&tool.name) {
                    channel_values::harmony_root_names(tool)
                } else {
                    Vec::new()
                };
                open_tool(tool, &mut dropped, &mut relaxations, OpenCause::EngineRetry);
                if let Envelope::Harmony(harmony) = spec.envelope() {
                    // An opened tool names what its root unions' branches
                    // named too, which no Harmony check has read yet.
                    dropped.extend(channel_values::drop_harmony_unread(
                        tool,
                        &harmony.call_closes,
                    ));
                    channel_values::reopen_dropped_names(tool, &declared);
                }
            }
        }
    }
    // The fold writes a tag per parameter of every Harmony tool, opened and
    // envelope-only ones too, whatever its schema costs, so those draw on the
    // request's budget as well. Opening cannot shrink them, so past the budget
    // the request is refused, and served without a grammar if it promises
    // nothing (`plan_constraints_with`).
    if let Envelope::Harmony(_) = spec.envelope() {
        for tool in &request_tools.narrowed {
            if channel_values::harmony_tags_overdraw(
                tool,
                !enforced(tool),
                repeated,
                &mut split_budget,
            ) {
                return Err(RejectReason::ToolParameterSchema {
                    tool: tool.name.clone(),
                    error: SchemaPlanError {
                        parameter: None,
                        cause: SchemaPlanCause::TooLarge,
                    },
                }
                .into());
            }
        }
    }
    if !unconstrained {
        offered = offered_tools(&request_tools, |tool| {
            if enforced(tool) {
                ToolEnforcement::Schema
            } else {
                ToolEnforcement::Envelope
            }
        });
    }
    let tools = request_tools.narrowed.clone();
    // Whether the choice offers any tool, held or not.
    let tools_present = !offered.is_empty();
    let unconstrained_calls = unconstrained && tools_present;

    // Tools and a response_format fold into a choice between them, which only
    // means something while both branches are reachable. A forced tool choice
    // makes a call mandatory, so the schema could never be what the turn
    // produces: it is set aside and reported.
    let response_schema_ignored = tools_present
        && schema_present
        && matches!(req.tool_choice, ToolChoice::Required | ToolChoice::Named(_));

    // `required` means at least one call, not exactly one, so it honors
    // parallel_tool_calls the same way `auto` does — the repeat is bounded by the
    // token limit either way, and `at_least_one` is what makes the call mandatory.
    // A named choice does force exactly one: the request picked the function.
    let allow_multiple = req.parallel_tool_calls
        && matches!(req.tool_choice, ToolChoice::Auto | ToolChoice::Required);

    // A forced choice with nothing to force is a request that contradicts itself.
    // A named one is already refused upstream, where the name is checked against
    // the array; `required` names nothing, so it is caught here.
    if nothing_to_require && matches!(req.tool_choice, ToolChoice::Required) {
        return Err(RejectReason::RequiredWithoutTools.into());
    }

    // With no tools, tool_choice is moot: fall to None so the schema or plain
    // grammar is constrained from the first token rather than installing a
    // tool-call trigger that can never fire.
    let mode = if tools_present {
        req.tool_choice.mode()
    } else {
        ToolChoiceMode::None
    };

    let mut response_schema = match req.response_schema {
        Some(schema) if schema_present && !response_schema_ignored => Some(
            serde_json::from_str::<Value>(schema)
                .map_err(|_| RejectReason::MalformedResponseSchema)?,
        ),
        _ => None,
    };
    if let Some(schema) = &mut response_schema {
        numeric_literals::check(schema).map_err(|error| RejectReason::ToolParameterSchema {
            tool: "response_format".to_string(),
            error,
        })?;
        // A keyword the converter refuses is reported here whatever the tools
        // promise. A rejecting response-format policy leaves the schema whole
        // for the host to refuse; a best-effort one drops the keyword so the
        // engine compiles the rest.
        if options.relax_tool_schemas {
            dropped.extend(if options.response_format_policy.reject_unsupported() {
                converter_refusals::response_refusals(schema)
            } else {
                converter_refusals::drop_response_refusals(schema)
            });
        }
    }
    let has_schema = response_schema.is_some();

    unenforceable::drop_refused_length_bounds(
        "response_format",
        response_schema.as_mut(),
        &mut dropped,
    );

    // A forced output still admits adaptive reasoning: an optional, bounded
    // channel precedes the mandatory answer. A token-delivered close needs a
    // token-delivered opener to express that prefix without a free-text gap.
    // A channelled layout is exempt: its forced grammar needs no prefix at
    // all — the suspend gate frees the reasoning region and the matcher
    // starts at the token after the close, which is how the model's own
    // runtime enforces a forced call (a free reasoning region, then the
    // messages-or-section alternation).
    let forced_output = match mode {
        ToolChoiceMode::Required | ToolChoiceMode::Named => true,
        ToolChoiceMode::None | ToolChoiceMode::Auto => has_schema,
    };
    let reasoning =
        resolve_reasoning(spec, req.reasoning_intent, prompt).map_err(RejectReason::Reasoning)?;
    if forced_output
        && reasoning.initial_state == InitialReasoningState::ModelDecides
        && !matches!(spec.envelope(), Envelope::Channel(_))
        && spec.reasoning().is_some_and(|channel| {
            channel.close.token_id().is_some() && channel.open.token_id().is_none()
        })
    {
        return Err(RejectReason::AdaptiveReasoningUnsupported.into());
    }

    let (parameter_plans, guarded) = if spec.argument_syntax() == ArgumentSyntax::ParameterTags {
        resolve_parameter_plans(&request_tools, &lenient, relaxed)?
    } else {
        (BTreeMap::new(), Vec::new())
    };
    let argument_schemas = if matches!(
        spec.argument_syntax(),
        ArgumentSyntax::GlmXml | ArgumentSyntax::NamespaceXml | ArgumentSyntax::NamedParameters
    ) {
        resolve_argument_schemas(&request_tools, &lenient, &mut dropped)?
    } else {
        BTreeMap::new()
    };
    // none + schema: a JSON string may spell the call marker.
    let parse_tool_calls = match mode {
        ToolChoiceMode::None if has_schema => false,
        _ => {
            !request_tools.declared.is_empty()
                || (spec.parses_calls_without_tools()
                    && matches!(req.tool_choice, ToolChoice::Auto))
        }
    };
    let schema_alternative = parse_tool_calls && has_schema;
    let echoes_name = matches!(
        spec.envelope(),
        Envelope::IdSpan(IdSpanEnvelope {
            call: IdSpanCall::JsonFrame {
                echoes_name: true,
                ..
            },
            ..
        })
    );
    let echoed_names = if echoes_name && parse_tool_calls {
        request_tools
            .declared
            .iter()
            .map(|tool| tool.name.clone())
            .collect()
    } else {
        BTreeSet::new()
    };
    let prompt_opens_message = matches!(
        spec.envelope(),
        Envelope::IdSpan(IdSpanEnvelope {
            call: IdSpanCall::JsonFrame {
                message_start: Some(opener),
                ..
            },
            ..
        }) if prompt.token_ids.last().is_some_and(|&id| opener.matches_id(TokenId(id)))
    );
    // The client's own `strict: true`, not the strictness the policy resolves.
    let framed_only = if spec.argument_syntax() == ArgumentSyntax::ParameterTags {
        request_tools
            .declared_strict
            .iter()
            .filter(|name| !lenient.contains(*name))
            .cloned()
            .collect()
    } else {
        BTreeSet::new()
    };
    let seed = ParserSeed {
        initial_state: reasoning.initial_state,
        reasoning_mode: reasoning.mode,
        parse_tool_calls,
        schema_alternative,
        parameter_plans,
        argument_schemas,
        lenient,
        echoed_names,
        prompt_opens_message,
        framed_only,
    };

    // A Harmony turn rendered here is held even with nothing else to
    // constrain, as vLLM holds every Beam turn. Free, Beam can close an empty
    // reasoning message with `<|call|>` after a history of empty ones, and as
    // a stop id it ends the turn with no text. Under `none` the grammar also
    // keeps the turn from repeating an earlier call.
    let holds_turn = matches!(spec.envelope(), Envelope::Harmony(_)) && !unconstrained;
    // Otherwise build a grammar only when there is something to constrain;
    // None is free generation.
    let payload = if !tools.is_empty() || has_schema || holds_turn {
        // Only the grammar's copies: the seed reads the schemas as declared.
        let mut tools = tools;
        for schema in tools
            .iter_mut()
            .filter(|tool| enforced(tool))
            .filter_map(|tool| tool.parameters.as_mut())
            .chain(response_schema.as_mut())
        {
            converter_refusals::normalize_closed_object_one_ofs(schema);
        }
        let resolved = ResolvedRequest {
            tool_choice: mode,
            reasoning,
            allow_multiple,
            parse_tool_calls,
            tools,
            unconstrained_calls,
            response_schema,
        };
        Some(grammar_with_envelopes(spec, &resolved, &envelopes)?)
    } else {
        None
    };

    Ok(Constraints {
        payload,
        seed,
        dropped,
        guarded,
        relaxed: relaxations,
        offered,
        response_schema_ignored,
    })
}

/// The offered tools, once per name, each held as `enforcement` says.
fn offered_tools(
    tools: &RequestTools,
    enforcement: impl Fn(&ToolSchema) -> ToolEnforcement,
) -> Vec<OfferedTool> {
    let mut seen = BTreeSet::new();
    tools
        .narrowed
        .iter()
        .filter(|tool| seen.insert(tool.name.as_str()))
        .map(|tool| OfferedTool {
            tool: tool.name.clone(),
            strict: tools.strict.contains(&tool.name),
            enforcement: enforcement(tool),
        })
        .collect()
}

#[cfg(test)]
mod constraint_policy_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        reasoning::PromptOrigin,
        spec::{
            ArgumentSyntax, CallShape, Delivery, Marker, NameLayout, PromptStart, ReasoningDef,
            ReasoningDefault,
        },
    };

    const WEATHER_TOOLS: &str = r#"[
        {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
        {"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"tz":{"type":"string"}}}}}
    ]"#;

    /// [`WEATHER_TOOLS`] with `get_time` marked `strict`.
    const STRICT_WEATHER_TOOLS: &str = r#"[
        {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
        {"type":"function","function":{"name":"get_time","strict":true,"parameters":{"type":"object","properties":{"tz":{"type":"string"}}}}}
    ]"#;

    fn certified() -> PromptContext<'static> {
        PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        }
    }

    fn req<'a>(
        tools: &'a str,
        choice: ToolChoice,
        schema: Option<&'a str>,
    ) -> ConstraintRequest<'a> {
        ConstraintRequest {
            tools_json: tools,
            tool_choice: choice,
            response_schema: schema,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Off,
        }
    }

    fn plan(spec: &FormatSpec, r: ConstraintRequest) -> Result<Constraints, PlanError> {
        plan_constraints(spec, &r, &certified())
    }

    /// An id-close spec whose reasoning template defaults to adaptive.
    fn adaptive_spec() -> FormatSpec {
        adaptive_spec_with_channel(Marker::id(200, "<think>"), Marker::id(201, "</think>"))
    }

    fn adaptive_spec_with_channel(open: Marker, close: Marker) -> FormatSpec {
        FormatSpec::builder()
            .call(CallShape {
                begin: Marker::id(100, "<tool_call>"),
                end: Marker::id(101, "</tool_call>"),
                section: None,
                sep: None,
                name_layout: NameLayout::Prefixed {
                    prefix: "call:".to_string(),
                    open: "{".to_string(),
                    close: "}".to_string(),
                },
            })
            .delivery(Delivery::Id {
                string_delim: Some(Marker::id(52, "\"")),
            })
            .reasoning(ReasoningDef {
                open,
                close,
                close_suffix: String::new(),
                close_suffix_optional: false,
                strip_prefix: String::new(),
                strip_suffix: String::new(),
                exit_on_call_markers: true,
                default: ReasoningDefault::Adaptive,
                prompt_start: PromptStart::ModelDecides,
            })
            .argument_syntax(ArgumentSyntax::KeyValue)
            .build()
            .expect("adaptive spec is valid")
    }

    fn grammar_has_node(c: &Constraints, node_type: &str) -> bool {
        fn walk(v: &Value, ty: &str) -> bool {
            match v {
                Value::Object(m) => {
                    m.get("type").and_then(Value::as_str) == Some(ty)
                        || m.values().any(|x| walk(x, ty))
                }
                Value::Array(a) => a.iter().any(|x| walk(x, ty)),
                _ => false,
            }
        }
        let Some(GrammarPayload::Xgrammar { tag, .. }) = c.payload.as_ref() else {
            return false;
        };
        serde_json::from_str::<Value>(tag.as_json())
            .is_ok_and(|doc| walk(&doc["format"], node_type))
    }

    #[test]
    fn tool_choice_parses_keywords_and_named_object() {
        assert_eq!(ToolChoice::parse(""), ToolChoice::Auto);
        assert_eq!(ToolChoice::parse("auto"), ToolChoice::Auto);
        assert_eq!(ToolChoice::parse("none"), ToolChoice::None);
        assert_eq!(ToolChoice::parse("required"), ToolChoice::Required);
        assert_eq!(
            ToolChoice::parse(r#"{"type":"function","function":{"name":"get_time"}}"#),
            ToolChoice::Named("get_time".to_string())
        );
        assert_eq!(
            ToolChoice::parse(r#"{"type":"function"}"#),
            ToolChoice::Invalid
        );
        assert_eq!(ToolChoice::parse("garbage"), ToolChoice::Invalid);
    }

    /// A host forwarding the request's `tool_choice` value verbatim sends a keyword
    /// as the JSON string it is, quotes included.
    #[test]
    fn tool_choice_parses_a_quoted_keyword_as_the_wire_carries_it() {
        assert_eq!(ToolChoice::parse(r#""auto""#), ToolChoice::Auto);
        assert_eq!(ToolChoice::parse(r#""none""#), ToolChoice::None);
        assert_eq!(ToolChoice::parse(r#""required""#), ToolChoice::Required);
        assert_eq!(ToolChoice::parse(r#""nonsense""#), ToolChoice::Invalid);
    }

    #[test]
    fn named_choice_narrows_to_one_tool() {
        let kept = request_tools(
            WEATHER_TOOLS,
            &ToolChoice::Named("get_time".to_string()),
            &PlanOptions::strict(),
        )
        .unwrap()
        .narrowed;
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].name, "get_time");
    }

    #[test]
    fn narrow_parses_names_and_parameters_once() {
        let parsed = request_tools(WEATHER_TOOLS, &ToolChoice::Auto, &PlanOptions::strict())
            .unwrap()
            .narrowed;
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].name, "get_weather");
        assert_eq!(
            parsed[0].parameters.as_ref().and_then(|p| p.get("type")),
            Some(&serde_json::json!("object"))
        );
    }

    #[test]
    fn invalid_tool_choice_is_rejected() {
        let spec = crate::testing::synthetic_spec();
        assert_eq!(
            plan(&spec, req(WEATHER_TOOLS, ToolChoice::Invalid, None)).unwrap_err(),
            PlanError::Reject(RejectReason::InvalidToolChoice)
        );
    }

    #[test]
    fn malformed_tools_is_rejected_for_tool_wanting_choices() {
        let spec = crate::testing::synthetic_spec();
        for choice in [
            ToolChoice::Auto,
            ToolChoice::Required,
            ToolChoice::Named("get_time".to_string()),
        ] {
            assert_eq!(
                plan(&spec, req("{not-json", choice.clone(), None)).unwrap_err(),
                PlanError::Reject(RejectReason::MalformedTools),
                "{choice:?}"
            );
        }
        // Under None, tools are ignored, so a malformed array is not an error.
        assert!(plan(&spec, req("{not-json", ToolChoice::None, None)).is_ok());
    }

    /// A tool entry the surface could not carry back is refused at planning
    /// time, not discovered when the call cannot be attributed.
    ///
    /// The name is rendered into the grammar as a literal and read back out of
    /// the model's tokens, so a space or a symbol in it produces a call nobody
    /// can match to a tool. The `type` check is the OpenAI envelope's own
    /// contract; a caller that omits it has sent something this is not.
    #[test]
    fn an_uncarryable_tool_declaration_is_rejected() {
        let spec = crate::testing::synthetic_spec();
        let params = r#"{"type":"object"}"#;
        for (label, tools) in [
            (
                "empty name",
                format!(
                    r#"[{{"type":"function","function":{{"name":"","parameters":{params}}}}}]"#
                ),
            ),
            (
                "spaces and symbols",
                format!(
                    r#"[{{"type":"function","function":{{"name":"fn-with spaces & symbols!","parameters":{params}}}}}]"#
                ),
            ),
            (
                "quote in name",
                format!(
                    r#"[{{"type":"function","function":{{"name":"a\"b","parameters":{params}}}}}]"#
                ),
            ),
            (
                "missing type",
                format!(r#"[{{"function":{{"name":"get_time","parameters":{params}}}}}]"#),
            ),
            (
                "wrong type",
                format!(
                    r#"[{{"type":"invalid","function":{{"name":"get_time","parameters":{params}}}}}]"#
                ),
            ),
        ] {
            for choice in [ToolChoice::Auto, ToolChoice::Required] {
                assert_eq!(
                    plan(&spec, req(&tools, choice.clone(), None)).unwrap_err(),
                    PlanError::Reject(RejectReason::MalformedTools),
                    "{label} under {choice:?}"
                );
            }
        }
    }

    /// A function that takes no arguments declares that however it likes.
    ///
    /// `"parameters": null` is the API's way of saying the same thing as omitting
    /// the key; splicing the null in as the schema fails the compile on a tool
    /// every other server accepts.
    #[test]
    fn a_tool_without_parameters_plans_as_an_open_object() {
        let spec = crate::testing::synthetic_spec();
        for tools in [
            r#"[{"type":"function","function":{"name":"t","parameters":null}}]"#,
            r#"[{"type":"function","function":{"name":"t"}}]"#,
        ] {
            let planned = plan(&spec, req(tools, ToolChoice::Required, None))
                .unwrap_or_else(|e| panic!("{tools} must plan: {e:?}"));
            let payload = planned.payload.expect("a grammar");
            let GrammarPayload::Xgrammar { tag, .. } = &payload;
            assert!(
                tag.as_json().contains(r#""json_schema":{"type":"object"}"#),
                "no parameters means an open object: {}",
                tag.as_json()
            );
        }
    }

    /// `parameters` is a JSON Schema object or absent; a string, number,
    /// array or boolean is refused under every choice, `none` included, as the
    /// reference refuses it before reading the choice.
    #[test]
    fn a_tool_whose_parameters_is_not_an_object_is_rejected() {
        let spec = crate::testing::synthetic_spec();
        let tools =
            |params: &str| format!(r#"[{{"type":"function","function":{{"name":"t"{params}}}}}]"#);
        for options in [PlanOptions::strict(), PlanOptions::relaxed()] {
            for choice in [
                ToolChoice::Auto,
                ToolChoice::Required,
                ToolChoice::Named("t".to_string()),
                ToolChoice::None,
            ] {
                let planned = |params: &str| {
                    plan_constraints_with(
                        &spec,
                        &req(&tools(params), choice.clone(), None),
                        &certified(),
                        &options,
                    )
                };
                for params in [r#""string""#, "42", "[]", "true", "false"] {
                    assert_eq!(
                        planned(&format!(r#","parameters":{params}"#)).unwrap_err(),
                        PlanError::Reject(RejectReason::MalformedTools),
                        "{params} under {choice:?}, {options:?}"
                    );
                }
                for params in [r#","parameters":null"#, r#","parameters":{}"#, ""] {
                    assert!(
                        planned(params).is_ok(),
                        "{params:?} must plan under {choice:?}, {options:?}"
                    );
                }
            }
        }
    }

    /// The names a real caller sends still plan, including the qualified form
    /// some surfaces use.
    #[test]
    fn ordinary_tool_names_still_plan() {
        let spec = crate::testing::synthetic_spec();
        for name in ["get_time", "get-time", "functions.get_time", "a1_B2"] {
            let tools = format!(
                r#"[{{"type":"function","function":{{"name":"{name}","parameters":{{"type":"object"}}}}}}]"#
            );
            assert!(
                plan(&spec, req(&tools, ToolChoice::Auto, None)).is_ok(),
                "{name} must plan"
            );
        }
    }

    #[test]
    fn nameless_tool_under_forced_choice_is_rejected() {
        let spec = crate::testing::synthetic_spec();
        for choice in [ToolChoice::Auto, ToolChoice::Required] {
            assert_eq!(
                plan(&spec, req(r#"[{"type":"function"}]"#, choice.clone(), None)).unwrap_err(),
                PlanError::Reject(RejectReason::MalformedTools),
                "{choice:?}"
            );
        }
    }

    #[test]
    fn named_absent_is_rejected() {
        let spec = crate::testing::synthetic_spec();
        assert_eq!(
            plan(
                &spec,
                req(
                    WEATHER_TOOLS,
                    ToolChoice::Named("no_such_tool".to_string()),
                    None
                )
            )
            .unwrap_err(),
            PlanError::Reject(RejectReason::NamedToolAbsent("no_such_tool".to_string()))
        );
    }

    /// A guaranteed call with nothing to call cannot be honored. Planning it as
    /// free generation would answer with prose the client ruled out.
    #[test]
    fn required_without_tools_is_rejected() {
        let spec = crate::testing::synthetic_spec();
        assert_eq!(
            plan(&spec, req("[]", ToolChoice::Required, None)).unwrap_err(),
            PlanError::Reject(RejectReason::RequiredWithoutTools)
        );
        // `auto` with no tools stays free generation: it asked for nothing.
        assert!(plan(&spec, req("[]", ToolChoice::Auto, None)).is_ok());
    }

    #[test]
    fn too_many_tools_is_rejected_at_the_bound() {
        let spec = crate::testing::synthetic_spec();
        let one = r#"{"type":"function","function":{"name":"t","parameters":{"type":"object"}}}"#;
        let over = format!("[{}]", vec![one; MAX_TOOLS + 1].join(","));
        assert_eq!(
            plan(&spec, req(&over, ToolChoice::Auto, None)).unwrap_err(),
            PlanError::Reject(RejectReason::TooManyTools {
                count: MAX_TOOLS + 1,
                max: MAX_TOOLS,
            })
        );
        assert_eq!(
            plan(&spec, req(&over, ToolChoice::Auto, Some("{}"))).unwrap_err(),
            PlanError::Reject(RejectReason::TooManyTools {
                count: MAX_TOOLS + 1,
                max: MAX_TOOLS,
            }),
            "yielding to a schema still bounds the tools"
        );
        // The bound is inclusive.
        let at = format!("[{}]", vec![one; MAX_TOOLS].join(","));
        assert!(plan(&spec, req(&at, ToolChoice::Auto, None)).is_ok());
    }

    #[test]
    fn a_named_tool_after_the_auto_limit_keeps_its_parameter_plan() {
        let spec = crate::spec_from_json(crate::specs::QWEN3_5).expect("shipped qwen spec");
        let tools = serde_json::to_string(
            &(0..=MAX_TOOLS)
                .map(|index| {
                    serde_json::json!({
                        "type": "function",
                        "function": {
                            "name": format!("t{index}"),
                            "parameters": {
                                "type": "object",
                                "properties": {"value": {"type": "integer"}}
                            }
                        }
                    })
                })
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let planned = plan(
            &spec,
            req(&tools, ToolChoice::Named(format!("t{MAX_TOOLS}")), None),
        )
        .expect("only the selected tool enters the grammar");

        assert_eq!(
            planned
                .seed
                .parameter_plan(&format!("t{MAX_TOOLS}"))
                .and_then(|plan| plan.properties["value"].decode("7")),
            Some(serde_json::json!(7))
        );
    }

    #[test]
    fn choices_bound_additional_parser_plans() {
        let spec = crate::spec_from_json(crate::specs::QWEN3_5).expect("shipped qwen spec");
        let selected = MAX_TOOLS + 1;
        let tools = serde_json::to_string(
            &(0..=selected)
                .map(|index| {
                    serde_json::json!({
                        "type": "function",
                        "function": {
                            "name": format!("t{index}"),
                            "parameters": {"type": "object"}
                        }
                    })
                })
                .collect::<Vec<_>>(),
        )
        .unwrap();

        let planned = plan(
            &spec,
            req(&tools, ToolChoice::Named(format!("t{selected}")), None),
        )
        .expect("the selected tool enters the grammar");

        assert_eq!(planned.seed.parameter_plans.len(), MAX_TOOLS + 1);
        assert!(
            planned
                .seed
                .parameter_plan(&format!("t{selected}"))
                .is_some()
        );

        let none = plan(&spec, req(&tools, ToolChoice::None, None))
            .expect("none keeps best-effort parser plans");
        assert_eq!(none.seed.parameter_plans.len(), MAX_TOOLS);
    }

    #[test]
    fn namespace_schemas_prioritize_selected_tools_within_seed_bound() {
        let declared = (0..=MAX_TOOLS)
            .map(|index| ToolSchema {
                name: format!("t{index}"),
                parameters: Some(serde_json::json!({"type": "object"})),
            })
            .collect::<Vec<_>>();
        let selected = declared[MAX_TOOLS].clone();
        let mut dropped = Vec::new();
        let schemas = resolve_argument_schemas(
            &RequestTools {
                any_strict: false,
                strict: BTreeSet::new(),
                declared_strict: BTreeSet::new(),
                narrowed: vec![selected.clone()],
                declared,
            },
            &BTreeSet::new(),
            &mut dropped,
        )
        .unwrap();
        assert_eq!(schemas.len(), MAX_TOOLS);
        assert_eq!(schemas.get(&selected.name), selected.parameters.as_ref());
        assert!(schemas.contains_key("t0"));
        let past_bound = format!("t{}", MAX_TOOLS - 1);
        assert!(!schemas.contains_key(&past_bound));
        assert_eq!(
            dropped,
            [DroppedConstraint::new(
                DroppedConstraintSource::ToolParameters,
                past_bound,
                String::new(),
                "parameters",
                UNSEEDED_REASON
            )]
        );
    }

    #[test]
    fn namespace_schemas_skip_unused_depth_but_refuse_offered_depth() {
        let mut deep = serde_json::json!({});
        for _ in 0..MAX_ARGUMENT_SCHEMA_DEPTH {
            deep = serde_json::json!({"items": deep});
        }
        let selected = ToolSchema {
            name: "selected".to_owned(),
            parameters: Some(serde_json::json!({"type": "object"})),
        };
        let unused = ToolSchema {
            name: "unused".to_owned(),
            parameters: Some(deep),
        };
        let tools = RequestTools {
            any_strict: false,
            strict: BTreeSet::new(),
            declared_strict: BTreeSet::new(),
            narrowed: vec![selected.clone()],
            declared: vec![unused.clone(), selected.clone()],
        };
        let mut dropped = Vec::new();
        assert_eq!(
            resolve_argument_schemas(&tools, &BTreeSet::new(), &mut dropped).unwrap(),
            BTreeMap::from([(selected.name, selected.parameters.unwrap())])
        );
        let reported: Vec<_> = dropped.iter().map(|d| d.tool.as_str()).collect();
        assert_eq!(reported, ["unused"]);
        assert_eq!(
            resolve_argument_schemas(
                &RequestTools {
                    any_strict: false,
                    strict: BTreeSet::new(),
                    declared_strict: BTreeSet::new(),
                    narrowed: vec![unused.clone()],
                    declared: vec![unused.clone()],
                },
                &BTreeSet::new(),
                &mut Vec::new(),
            ),
            Err(RejectReason::ToolParameterSchema {
                tool: unused.name,
                error: SchemaPlanError {
                    parameter: None,
                    cause: SchemaPlanCause::TooDeep,
                },
            })
        );
        assert!(
            resolve_argument_schemas(
                &RequestTools {
                    any_strict: false,
                    strict: BTreeSet::new(),
                    declared_strict: BTreeSet::new(),
                    narrowed: Vec::new(),
                    declared: vec![ToolSchema {
                        name: "unused".to_owned(),
                        parameters: unused.parameters,
                    }],
                },
                &BTreeSet::new(),
                &mut Vec::new(),
            )
            .unwrap()
            .is_empty()
        );
    }

    #[test]
    fn numeric_instances_that_would_round_are_typed_refusals() {
        let spec = crate::testing::synthetic_spec();
        for (keyword, literal) in [
            ("const", "18446744073709551615"),
            ("const", "-9223372036854775809"),
            ("enum", "[0.1,18446744073709551615]"),
            ("const", "0.123456789123456789"),
            ("const", "0.999999999999999999"),
            ("const", "1e-999"),
            ("const", "9223372036854775808.0"),
            ("const", "1000000000000000128.0"),
            ("const", r#"{"nested":[18446744073709551615]}"#),
        ] {
            let constraint: Value =
                serde_json::from_str(&format!(r#"{{"{keyword}":{literal}}}"#)).unwrap();
            let tools = serde_json::json!([{"type":"function","function":{"name":"f","strict":true,"parameters":{"type":"object","properties":{"n":constraint}}}}]).to_string();
            assert_eq!(
                plan(&spec, req(&tools, ToolChoice::Auto, None)).unwrap_err(),
                PlanError::Reject(RejectReason::ToolParameterSchema {
                    tool: "f".to_string(),
                    error: SchemaPlanError {
                        parameter: None,
                        cause: SchemaPlanCause::UnsupportedKeyword(keyword),
                    },
                }),
                "{keyword}: {literal}"
            );
        }
    }

    #[test]
    fn numeric_instances_that_would_round_in_a_response_format_are_typed_refusals() {
        let spec = crate::testing::synthetic_spec();
        for (keyword, literal) in [
            ("const", "18446744073709551615"),
            ("enum", "[0.1,18446744073709551615]"),
            ("const", r#"{"nested":[0.123456789123456789]}"#),
        ] {
            let schema =
                format!(r#"{{"type":"object","properties":{{"n":{{"{keyword}":{literal}}}}}}}"#);
            assert_eq!(
                plan(&spec, req("[]", ToolChoice::None, Some(&schema))).unwrap_err(),
                PlanError::Reject(RejectReason::ToolParameterSchema {
                    tool: "response_format".to_string(),
                    error: SchemaPlanError {
                        parameter: None,
                        cause: SchemaPlanCause::UnsupportedKeyword(keyword),
                    },
                }),
                "{keyword}: {literal}"
            );
        }
    }

    #[test]
    fn opening_a_tool_removes_only_its_parameter_drops() {
        let mut tool = ToolSchema {
            name: "response_format".into(),
            parameters: Some(serde_json::json!({"type":"object","propertyNames":{
                "pattern":"^[a-z]+$"},"additionalProperties":{"type":"string"}})),
        };
        let response_drop = DroppedConstraint::new(
            DroppedConstraintSource::ResponseSchema,
            "response_format".into(),
            "answer".into(),
            "maxLength",
            "pattern takes precedence",
        );
        let other_drop = DroppedConstraint::new(
            DroppedConstraintSource::ToolParameters,
            "other".into(),
            "x".into(),
            "pattern",
            "not enforceable",
        );
        let mut dropped = vec![
            response_drop.clone(),
            other_drop.clone(),
            DroppedConstraint::new(
                DroppedConstraintSource::ToolParameters,
                "response_format".into(),
                "x".into(),
                "pattern",
                "not enforceable",
            ),
        ];
        let mut relaxed = Vec::new();
        open_tool(
            &mut tool,
            &mut dropped,
            &mut relaxed,
            OpenCause::PropertyNames,
        );
        assert_eq!(dropped, vec![response_drop, other_drop]);
        assert_eq!(relaxed.len(), 1);
    }

    #[test]
    fn conflicting_duplicate_tool_schemas_are_rejected() {
        let spec = crate::testing::synthetic_spec();
        let tools = r#"[
            {"type":"function","function":{"name":"f","parameters":{
                "type":"object","properties":{"value":{"type":"integer"}}}}},
            {"type":"function","function":{"name":"f","parameters":{
                "type":"object","properties":{"value":{"type":"boolean"}}}}}
        ]"#;

        for choice in [ToolChoice::Auto, ToolChoice::None] {
            assert_eq!(
                plan(&spec, req(tools, choice, None)).unwrap_err(),
                PlanError::Reject(RejectReason::MalformedTools)
            );
        }
    }

    #[test]
    fn malformed_response_schema_is_rejected() {
        let spec = crate::testing::synthetic_spec();
        assert_eq!(
            plan(&spec, req("[]", ToolChoice::None, Some("{not-json"))).unwrap_err(),
            PlanError::Reject(RejectReason::MalformedResponseSchema)
        );
    }

    /// "Answer in this schema, or call a strict tool" is one grammar offering
    /// both, and the choice has to be live from the first token — a free region
    /// before the call would admit every token and the schema beside it would
    /// constrain nothing.
    #[test]
    fn strict_tools_with_response_format_is_a_choice_between_them() {
        let spec = crate::testing::synthetic_spec();
        let both = plan(
            &spec,
            req(
                STRICT_WEATHER_TOOLS,
                ToolChoice::Auto,
                Some(r#"{"type":"object","properties":{"answer":{"type":"string"}}}"#),
            ),
        )
        .expect("the combination folds");

        assert!(grammar_has_node(&both, "or"), "both branches are offered");
        assert!(
            grammar_has_node(&both, "json_schema"),
            "the response schema is one branch"
        );
        assert!(
            grammar_has_node(&both, "tag"),
            "a tool call is the other branch"
        );
        assert!(
            !grammar_has_node(&both, "token_triggered_tags"),
            "a trigger's free region would admit every token, leaving the \
             alternation unconstrained"
        );
        assert!(!grammar_has_node(&both, "any_tokens"));
    }

    /// A mandatory call leaves the schema unreachable, so the schema is set
    /// aside and reported rather than refused.
    #[test]
    fn response_format_beside_a_forced_tool_is_set_aside() {
        let spec = crate::testing::synthetic_spec();
        for choice in [
            ToolChoice::Required,
            ToolChoice::Named("get_time".to_string()),
        ] {
            let planned = plan(
                &spec,
                req(WEATHER_TOOLS, choice.clone(), Some(r#"{"type":"object"}"#)),
            )
            .expect("a forced call is served");
            assert!(planned.response_schema_ignored, "{choice:?}");
            assert!(!planned.seed.schema_alternative(), "{choice:?}");
        }
        // Either alone is fine: tools without a schema, and a schema without tools.
        assert!(plan(&spec, req(WEATHER_TOOLS, ToolChoice::Auto, None)).is_ok());
        assert!(
            plan(
                &spec,
                req("[]", ToolChoice::None, Some(r#"{"type":"object"}"#))
            )
            .is_ok()
        );
    }

    #[test]
    fn adaptive_reasoning_under_forced_constraints_keeps_both_branches() {
        let spec = adaptive_spec();
        for intent in [ReasoningIntent::Adaptive, ReasoningIntent::Unspecified] {
            for (tools, choice, schema) in [
                (WEATHER_TOOLS, ToolChoice::Required, None),
                (WEATHER_TOOLS, ToolChoice::Named("get_weather".into()), None),
                ("[]", ToolChoice::None, Some(r#"{"type":"object"}"#)),
            ] {
                let constraints = plan(
                    &spec,
                    ConstraintRequest {
                        tools_json: tools,
                        tool_choice: choice,
                        response_schema: schema,
                        parallel_tool_calls: true,
                        reasoning_intent: intent,
                    },
                )
                .expect("adaptive reasoning precedes a forced answer");
                assert_eq!(
                    constraints.seed.initial_state,
                    InitialReasoningState::ModelDecides
                );
                assert_eq!(constraints.seed.reasoning_mode, ReasoningMode::Adaptive);
                assert!(
                    constraints
                        .payload
                        .as_ref()
                        .expect("a grammar")
                        .gate()
                        .is_immediate()
                );
                assert!(grammar_has_node(&constraints, "optional"));
            }
        }
    }

    #[test]
    fn adaptive_forced_text_channel_uses_an_optional_prologue() {
        let spec = adaptive_spec_with_channel(Marker::text("<think>"), Marker::text("</think>"));
        let constraints = plan(
            &spec,
            ConstraintRequest {
                tools_json: WEATHER_TOOLS,
                tool_choice: ToolChoice::Named("get_weather".into()),
                response_schema: None,
                parallel_tool_calls: true,
                reasoning_intent: ReasoningIntent::Adaptive,
            },
        )
        .expect("a text channel can precede a forced call");
        assert!(
            constraints
                .payload
                .as_ref()
                .expect("a grammar")
                .gate()
                .is_immediate()
        );
        assert!(grammar_has_node(&constraints, "optional"));
    }

    #[test]
    fn adaptive_forced_mixed_channel_without_a_prefix_renderer_is_rejected() {
        let spec = adaptive_spec_with_channel(Marker::text("<think>"), Marker::id(201, "</think>"));
        assert_eq!(
            plan(
                &spec,
                ConstraintRequest {
                    tools_json: WEATHER_TOOLS,
                    tool_choice: ToolChoice::Named("get_weather".into()),
                    response_schema: None,
                    parallel_tool_calls: true,
                    reasoning_intent: ReasoningIntent::Adaptive,
                }
            )
            .unwrap_err(),
            PlanError::Reject(RejectReason::AdaptiveReasoningUnsupported)
        );
    }

    #[test]
    fn ambiguous_reasoning_state_is_rejected() {
        // A pretokenized prompt that would begin in reasoning but carries no
        // marker evidence is ambiguous, surfaced through the Reasoning arm.
        let spec = crate::testing::synthetic_spec();
        let prompt = PromptContext {
            token_ids: &[7, 8, 9],
            origin: PromptOrigin::Pretokenized,
            explicit_initial_state: None,
        };
        let request = ConstraintRequest {
            tools_json: WEATHER_TOOLS,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::On,
        };
        assert!(matches!(
            plan_constraints(&spec, &request, &prompt),
            Err(PlanError::Reject(RejectReason::Reasoning(_)))
        ));
    }

    #[test]
    fn unsupported_layout_reject_propagates_from_the_fold() {
        // `BareThenSep` is the one text-incremental shape no grammar can
        // state; the fold's rejection must reach the plan as-is.
        let spec = FormatSpec::builder()
            .call(CallShape {
                begin: Marker::text("<call>"),
                end: Marker::text("</call>"),
                section: None,
                sep: Some(Marker::text(":")),
                name_layout: NameLayout::BareThenSep,
            })
            .delivery(Delivery::Text {
                drop_markers: Vec::new(),
            })
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .expect("bare-then-sep spec builds");
        assert_eq!(
            plan(&spec, req(WEATHER_TOOLS, ToolChoice::Auto, None)).unwrap_err(),
            PlanError::Reject(RejectReason::UnsupportedLayout)
        );
    }

    /// `required` says at least one call; only a named choice says exactly one.
    ///
    /// Reading `required` as "exactly one" makes a second call unrepresentable,
    /// so a request that asks for two gets one and the client cannot tell the
    /// grammar refused rather than the model declining.
    #[test]
    fn only_a_named_choice_forces_a_single_call() {
        let spec = crate::testing::synthetic_spec();
        for choice in [ToolChoice::Auto, ToolChoice::Required] {
            let planned = plan(&spec, req(WEATHER_TOOLS, choice.clone(), None)).unwrap();
            assert!(grammar_has_node(&planned, "plus"), "{choice:?}");
        }
        let named = plan(
            &spec,
            req(
                WEATHER_TOOLS,
                ToolChoice::Named("get_time".to_string()),
                None,
            ),
        )
        .unwrap();
        assert!(!grammar_has_node(&named, "plus"));
    }

    /// `parallel_tool_calls: false` still pins every choice to one call.
    #[test]
    fn parallel_tool_calls_off_forces_a_single_call() {
        let spec = crate::testing::synthetic_spec();
        for choice in [ToolChoice::Auto, ToolChoice::Required] {
            let mut request = req(WEATHER_TOOLS, choice.clone(), None);
            request.parallel_tool_calls = false;
            let planned = plan(&spec, request).unwrap();
            assert!(!grammar_has_node(&planned, "plus"), "{choice:?}");
        }
    }

    #[test]
    fn nothing_to_constrain_is_free_generation() {
        let spec = crate::testing::synthetic_spec();
        let plan = plan(&spec, req("[]", ToolChoice::Auto, None)).unwrap();
        assert!(plan.payload.is_none());
    }

    #[test]
    fn schema_only_constrains_from_token_zero() {
        let spec = crate::testing::synthetic_spec();
        let plan = plan(
            &spec,
            req("[]", ToolChoice::None, Some(r#"{"type":"object"}"#)),
        )
        .unwrap();
        assert!(plan.payload.is_some());
        // No free region: the schema is enforced from the first token.
        assert!(!grammar_has_node(&plan, "any_tokens"));
    }

    #[test]
    fn none_plus_a_schema_does_not_scan_for_calls() {
        let spec = crate::testing::synthetic_spec();
        let planned = plan(
            &spec,
            req(
                WEATHER_TOOLS,
                ToolChoice::None,
                Some(r#"{"type":"object"}"#),
            ),
        )
        .unwrap();
        assert!(!planned.seed.parses_tool_calls());
        assert!(!planned.seed.schema_alternative());
    }

    #[test]
    fn auto_plus_a_schema_keeps_both_branches_in_the_seed_with_a_strict_tool() {
        let spec = crate::testing::synthetic_spec();
        let planned = plan(
            &spec,
            req(
                STRICT_WEATHER_TOOLS,
                ToolChoice::Auto,
                Some(r#"{"type":"object"}"#),
            ),
        )
        .unwrap();
        assert!(planned.seed.parses_tool_calls());
        assert!(planned.seed.schema_alternative());
    }

    /// Without a strict tool, `auto` beside a schema still answers with a call
    /// or the JSON.
    #[test]
    fn auto_plus_a_schema_keeps_both_branches_without_a_strict_tool() {
        let spec = crate::testing::synthetic_spec();
        let schema = Some(r#"{"type":"object","properties":{"answer":{"type":"string"}}}"#);
        let auto = plan(&spec, req(WEATHER_TOOLS, ToolChoice::Auto, schema)).unwrap();
        assert!(grammar_has_node(&auto, "tag"));
        assert!(auto.seed.parses_tool_calls());
        assert!(auto.seed.schema_alternative());
    }

    #[test]
    fn auto_plus_a_schema_still_refuses_malformed_tools() {
        let spec = crate::testing::synthetic_spec();
        assert_eq!(
            plan(
                &spec,
                req("[{\"type\":\"function\"", ToolChoice::Auto, Some("{}"))
            )
            .unwrap_err(),
            PlanError::Reject(RejectReason::MalformedTools)
        );
    }

    #[test]
    fn none_without_a_schema_still_parses_a_leaked_call() {
        let spec = crate::testing::synthetic_spec();
        let planned = plan(&spec, req(WEATHER_TOOLS, ToolChoice::None, None)).unwrap();
        assert!(planned.seed.parses_tool_calls());
        assert!(!planned.seed.schema_alternative());
    }

    /// The synthetic spec, reading calls without declared tools.
    fn calls_without_tools_spec() -> FormatSpec {
        let mut doc: Value = serde_json::from_str(crate::testing::synthetic_spec_json())
            .expect("the synthetic document is JSON");
        doc["parses_calls_without_tools"] = Value::Bool(true);
        crate::spec_from_json(&doc.to_string()).expect("the field is a valid document field")
    }

    /// A request that declares no tools reads the calls of a spec that says
    /// so, and constrains nothing; `tool_choice: "none"` or a schema answer
    /// still reads none, and a spec that does not say so reads none.
    #[test]
    fn a_spec_that_reads_calls_without_tools_seeds_them_for_a_toolless_request() {
        let spec = calls_without_tools_spec();
        let planned = plan(&spec, req("[]", ToolChoice::Auto, None)).unwrap();
        assert!(planned.seed.parses_tool_calls());
        assert!(!planned.seed.schema_alternative());
        assert!(
            planned.payload.is_none(),
            "no tool to hold, nothing to constrain"
        );
        assert!(planned.offered.is_empty());

        let suppressed = plan(&spec, req("[]", ToolChoice::None, None)).unwrap();
        assert!(!suppressed.seed.parses_tool_calls());
        let answered = plan(
            &spec,
            req("[]", ToolChoice::Auto, Some(r#"{"type":"object"}"#)),
        );
        assert!(!answered.unwrap().seed.parses_tool_calls());
        let unset = plan(
            &crate::testing::synthetic_spec(),
            req("[]", ToolChoice::Auto, None),
        );
        assert!(!unset.unwrap().seed.parses_tool_calls());
    }

    #[test]
    fn seed_reflects_the_resolved_reasoning() {
        let spec = crate::testing::synthetic_spec();
        // synthetic defaults reasoning off, so the seed begins inactive.
        let plan = plan(&spec, req(WEATHER_TOOLS, ToolChoice::Auto, None)).unwrap();
        assert_eq!(plan.seed.initial_state, InitialReasoningState::Inactive);
        assert_eq!(plan.seed.reasoning_mode(), ReasoningMode::Off);
    }

    #[test]
    fn a_seed_written_before_schema_alternative_still_decodes() {
        let seed = ParserSeed::without_value_plans(
            ReasoningMode::Off,
            InitialReasoningState::Inactive,
            true,
        );
        let mut value: Value = serde_json::to_value(&seed).expect("a seed is JSON");
        value
            .as_object_mut()
            .expect("a seed is an object")
            .remove("schema_alternative");
        let carried: ParserSeed =
            serde_json::from_value(value).expect("the missing field defaults");
        assert!(!carried.schema_alternative());
        assert!(carried.parses_tool_calls());
    }
}
