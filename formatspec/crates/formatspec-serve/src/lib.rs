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
//! The FormatSpec machinery a serving host uses to handle a request with a
//! model's FormatSpec document: planning its constraints and reading the
//! response back.
//!
//! A pipeline [`Artifact`] names the document and the tokenizer. [`plan`]
//! plans a request's [`ChatConstraints`] against the document's
//! [`ModelFormat`] into the grammar the engine enforces and the seed of the
//! [`OutputParser`] the format opens over a [`StreamDecoder`], the
//! detokenizer seeded with the prompt. A [`ParsedDecoder`] folds the parser's
//! events into [`Delta`]s of reasoning, content and tool calls, each call gets
//! a [`tool_call_id`], and a [`StopMatcher`] applies the request's stop
//! strings to the content.
//!
//! The orchestrator in front of Mach and cascade's Mach worker both plan
//! requests and read responses with these, so the two agree on what a request
//! asks for and what a response says.

#![deny(missing_docs)]

mod artifact;
mod decode;
mod format;
mod plan;
mod stop;
mod stream;

pub use self::{
    artifact::{ARTIFACT_VERSION, Artifact, LICENSE_FILE},
    decode::ParsedDecoder,
    format::{
        Delta, DeltaAccumulator, FormatError, ModelFormat, OutputParser, Planner,
        TOOL_CALL_ID_PREFIX, ToolCall, ToolCallEvent, spec_names, tool_call_id,
    },
    plan::{
        ChatConstraints, ClientFormat, ConstraintError, ForcedChoice, ParamError, Plan,
        constrained_by, plan, reports_tool_calls,
    },
    stop::StopMatcher,
    stream::StreamDecoder,
};
