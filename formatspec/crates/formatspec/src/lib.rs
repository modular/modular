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

//! FormatSpec core: the validated tool-call and reasoning surface definition.

mod constrain;
mod envelope;
pub mod events;
mod parse;
mod partial_json;
mod plan;
mod reasoning;
mod scan;
mod spec;
pub mod specs;
pub mod testing;
mod value;

pub use constrain::{
    InternalError, PlanError, RejectReason, ResolvedRequest, SchemaPlanCause, SchemaPlanError,
    ToolChoiceMode, ToolSchema, grammar_for,
};
pub use envelope::{Envelope, EnvelopeError, NameCodec, NameEscape};
pub use parse::{
    ParserSupportError, classify, marker_ids, parser_after, parser_for, streams_tool_arguments,
};
pub use plan::{
    ConstraintPolicy, ConstraintRequest, Constraints, DEFAULT_RESPONSE_FORMAT_POLICY,
    DEFAULT_TOOL_CALL_POLICY, DroppedConstraint, DroppedConstraintSource, GuardedParameter,
    OfferedTool, OpenCause, ParserSeed, PlanOptions, Relaxation, RelaxedSchema, ToolChoice,
    ToolEnforcement, UnknownConstraintPolicy, plan_constraints, plan_constraints_with,
};
pub use reasoning::{
    InitialReasoningState, PromptContext, PromptOrigin, ReasoningIntent, ReasoningMode,
    ReasoningResolveError, ResolvedReasoning, resolve_reasoning,
};
pub use spec::{
    ArgumentMarkers, ArgumentSyntax, CallShape, Delivery, FormatSpec, FormatSpecBuilder,
    GlmXmlDialect, JsonKeyOrder, JsonWhitespace, Marker, MissingField, NameLayout, PromptStart,
    ReasoningDef, ReasoningDefault, RegisterError, Section, SpecError, SpecId, SpecJsonError,
    SpecStore, ValueSeam, spec_from_json,
};
