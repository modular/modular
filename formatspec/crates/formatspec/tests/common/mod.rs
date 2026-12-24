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

//! What the MiniMax-M3 suites share: the shipped document, a request planned
//! and read the way a host does, and the fold from events to what a client
//! renders. Every test binary compiles its own copy and uses part of it.

#![allow(dead_code)]

pub mod events;

use formatspec::{
    ConstraintRequest, Constraints, FormatSpec, InitialReasoningState, ParserSeed, PlanOptions,
    PromptContext, PromptOrigin, ReasoningIntent, ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, plan_constraints_with, spec_from_json,
    specs::MINIMAX_M3,
};

pub fn shipped() -> FormatSpec {
    spec_from_json(MINIMAX_M3).expect("the shipped MiniMax-M3 spec is valid")
}

/// One request as the orchestrator plans it. The default is no tools, reasoning
/// off, and a pretokenized prompt that already closed the channel.
#[derive(Clone, Debug)]
pub struct Turn {
    pub tools_json: String,
    pub tool_choice: ToolChoice,
    pub response_schema: Option<String>,
    pub parallel: bool,
    pub intent: ReasoningIntent,
    /// `Some` states the starting reasoning state of a pretokenized prompt;
    /// `None` is the certified template's, which `prompt_tail` decides.
    pub state: Option<InitialReasoningState>,
    pub prompt_tail: Vec<u32>,
}

impl Default for Turn {
    fn default() -> Self {
        Self {
            tools_json: "[]".to_string(),
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel: true,
            intent: ReasoningIntent::Off,
            state: Some(InitialReasoningState::Inactive),
            prompt_tail: Vec::new(),
        }
    }
}

impl Turn {
    /// Plans the turn with every tool held to its schema, so each call reads
    /// back judged by it.
    pub fn plan(&self, spec: &FormatSpec) -> Constraints {
        self.plan_with(
            spec,
            &formatspec::testing::holding_schemas(PlanOptions::strict()),
        )
    }

    /// Plans the turn under explicit options.
    pub fn plan_with(&self, spec: &FormatSpec, options: &PlanOptions) -> Constraints {
        plan_constraints_with(
            spec,
            &ConstraintRequest {
                tools_json: &self.tools_json,
                tool_choice: self.tool_choice.clone(),
                response_schema: self.response_schema.as_deref(),
                parallel_tool_calls: self.parallel,
                reasoning_intent: self.intent,
            },
            &PromptContext {
                token_ids: &self.prompt_tail,
                origin: if self.state.is_some() {
                    PromptOrigin::Pretokenized
                } else {
                    PromptOrigin::CertifiedTemplate
                },
                explicit_initial_state: self.state,
            },
            options,
        )
        .expect("the front door plans this request")
    }

    /// Plans the turn, then feeds `pieces` to the parser its seed builds.
    pub fn run(&self, spec: &FormatSpec, pieces: &[Piece]) -> Vec<Event> {
        read(spec, &self.plan(spec).seed, pieces)
    }
}

/// Feeds `pieces` to the parser `seed` builds.
pub fn read(spec: &FormatSpec, seed: &ParserSeed, pieces: &[Piece]) -> Vec<Event> {
    run(
        parser_for(spec, seed).expect("the section batch has a walker"),
        pieces,
    )
}
