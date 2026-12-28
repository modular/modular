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

//! Folds a validated spec and a resolved request into the pinned grammar wire,
//! and defines the shared request and error vocabulary ([`ResolvedRequest`],
//! [`ToolChoiceMode`], [`PlanError`]) the front door builds on.

use serde_json::Value;

use crate::reasoning::{ReasoningResolveError, ResolvedReasoning};

mod fold;
pub use fold::grammar_for;
pub(crate) use fold::grammar_with_envelopes;

pub use crate::value::parameter_schema::{SchemaPlanCause, SchemaPlanError};

/// Whether, and how, the model must call a tool. The resolved, payload-free form
/// the fold reads; the front door resolves a named-tool string into a
/// single-entry `tools` list before this point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolChoiceMode {
    /// No tool call; the output is plain text or a `response_format` schema.
    None,
    /// The model may call a tool.
    Auto,
    /// The model must call at least one tool.
    Required,
    /// The model must call one specific tool (already narrowed to one `tools`
    /// entry by the front door).
    Named,
}

/// One admitted tool: its name and an optional JSON-Schema for its arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSchema {
    pub name: String,
    /// The argument schema, spliced verbatim into the grammar; `None` admits any
    /// JSON object.
    pub parameters: Option<Value>,
}

/// The resolved request the fold reads: the tool-choice decision, the resolved
/// reasoning plan, the admitted tools, and an optional `response_format` schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedRequest {
    pub tool_choice: ToolChoiceMode,
    pub reasoning: ResolvedReasoning,
    /// Whether more than one tool call may be emitted in one turn.
    pub allow_multiple: bool,
    pub parse_tool_calls: bool,
    pub tools: Vec<ToolSchema>,
    /// Whether the turn may call a tool no grammar holds: under
    /// `force_unconstrained`, a call is any text within the call markers.
    pub unconstrained_calls: bool,
    /// A `response_format` JSON-Schema for the tool-less path, spliced verbatim.
    pub response_schema: Option<Value>,
}

impl ResolvedRequest {
    /// Whether the turn may call any tool, held or not.
    pub(crate) fn offers_calls(&self) -> bool {
        !self.tools.is_empty() || self.unconstrained_calls
    }
}

/// A failure folding a spec and request into a grammar. Two structural classes so
/// a host can route without inspecting the variant: a [`Reject`](PlanError::Reject)
/// is a request-level 400, an [`Internal`](PlanError::Internal) a 500.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PlanError {
    #[error(transparent)]
    Reject(#[from] RejectReason),
    #[error(transparent)]
    Internal(#[from] InternalError),
}

/// A request the fold or front door cannot honor. Routed to a 400.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RejectReason {
    /// The resolved model's tool-call layout is not one this build can frame.
    #[error("unsupported tool-call layout for this model")]
    UnsupportedLayout,
    /// The request asks for a guarantee only a grammar can give (a
    /// `response_format`, a required or named tool choice, a strict tool, or
    /// at most one call) for an output that is read but not constrained, so
    /// it is refused rather than served without one: a pretokenized prompt on
    /// a surface whose turn only text delimits, where the planner cannot tell
    /// which message the prompt left open.
    #[error(
        "{0} needs constrained decoding, which this model supports only for prompts rendered from its chat template"
    )]
    NeedsConstrainedDecoding(&'static str),
    /// The `tool_choice` was neither a keyword nor a well-formed named function,
    /// so it is rejected rather than silently reinterpreted.
    #[error("unrecognized tool_choice")]
    InvalidToolChoice,
    /// The `tools` array is not valid JSON, or a tool-wanting choice found an
    /// entry with no function name.
    #[error("malformed tools array")]
    MalformedTools,
    /// A named `tool_choice` referenced a tool absent from the `tools` array.
    #[error("named tool {0:?} is absent from the tools array")]
    NamedToolAbsent(String),
    /// `tool_choice: "required"` arrived with no tools to call. The request asks
    /// for a call that must happen and offers nothing that could, so it is
    /// refused rather than answered with the free generation it did not ask for.
    #[error("tool_choice \"required\" needs a non-empty tools array")]
    RequiredWithoutTools,
    /// More tools than the fold admits; the fold alternates over every one.
    #[error("too many tools: {count} exceeds the limit of {max}")]
    TooManyTools { count: usize, max: usize },
    /// The `response_format` schema is not valid JSON.
    #[error("malformed response_format schema")]
    MalformedResponseSchema,
    /// A mixed text-open/token-close adaptive channel cannot encode its prefix
    /// (a forced tool call or a `response_format` schema).
    #[error("adaptive reasoning is not supported under a forced constraint")]
    AdaptiveReasoningUnsupported,
    /// The request's reasoning intent could not be resolved against the prompt.
    #[error(transparent)]
    Reasoning(#[from] ReasoningResolveError),
    /// A tool's `parameters` schema is one the `parameter_tags` surface can
    /// enforce but not read back, so the request is refused by name rather
    /// than answered with an argument of the wrong type. Relaxed planning
    /// ([`plan_constraints_with`](crate::plan_constraints_with)) serves such a
    /// tool instead and reports the relaxation; only the strict entry points
    /// answer this, except on a Harmony surface, where a tool too large to
    /// fold within the planner's budget is answered this way under any
    /// options when its request promises a call (one that promises nothing is
    /// served without a grammar).
    #[error("tool {tool:?} parameter schema: {error}")]
    ToolParameterSchema {
        tool: String,
        error: SchemaPlanError,
    },
}

/// A fold failure that should not occur for a validated spec. Routed to a 500.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum InternalError {
    #[error("could not build grammar: {0}")]
    RenderFailed(String),
}
