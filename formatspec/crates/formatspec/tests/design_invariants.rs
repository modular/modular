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

//! Cross-layer design invariants for the FormatSpec spine: the parser seed and
//! the grammar fold read one resolved reasoning decision, and the grammar's free
//! reasoning region is bounded by an id the grammar itself frames, disjoint from
//! the tool-phase trigger.

use formatspec::{
    ConstraintRequest, Constraints, FormatSpec, InitialReasoningState, ReasoningIntent, ToolChoice,
    plan_constraints, resolve_reasoning,
    testing::{WEATHER_TOOLS, certified_prompt, synthetic_reasoning_spec},
};
use formatspec_wire::{GrammarPayload, TokenId};
use serde_json::Value;

// The known ids of the `synthetic_reasoning_spec` fixture.
const CALL_BEGIN: u32 = 100;
const REASON_CLOSE: u32 = 201;

fn plan(spec: &FormatSpec, intent: ReasoningIntent) -> Constraints {
    plan_constraints(
        spec,
        &ConstraintRequest {
            tools_json: WEATHER_TOOLS,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: intent,
        },
        &certified_prompt(),
    )
    .expect("plan succeeds")
}

fn grammar_doc(c: &Constraints) -> Value {
    let Some(GrammarPayload::Xgrammar { tag, .. }) = c.payload.as_ref() else {
        panic!("expected a grammar payload");
    };
    serde_json::from_str(tag.as_json()).expect("valid grammar json")
}

#[test]
fn seed_agrees_with_resolved_reasoning() {
    // The one decision both consumers read: the parser seed the front door hands
    // the host equals the state the resolver produces.
    let spec = synthetic_reasoning_spec();
    for intent in [ReasoningIntent::On, ReasoningIntent::Off] {
        let resolved = resolve_reasoning(&spec, intent, &certified_prompt()).expect("resolve");
        let planned = plan(&spec, intent);
        assert_eq!(
            planned.seed.initial_state, resolved.initial_state,
            "{intent:?}"
        );
    }
}

#[test]
fn the_free_region_is_bounded_by_the_spec_s_own_reasoning_close() {
    // Reasoning on + a prefilled open begins in-region, so the plan suspends
    // enforcement until the reasoning close. That id must be exactly the spec's
    // reasoning close: the region ends on an id the spec frames, never an
    // invented one, or the engine waits for a token the model never emits.
    let spec = synthetic_reasoning_spec();
    let planned = plan(&spec, ReasoningIntent::On);
    assert_eq!(planned.seed.initial_state, InitialReasoningState::Active);

    let gate = planned.payload.as_ref().expect("a grammar").gate();
    assert_eq!(gate.suspend_until, vec![TokenId(REASON_CLOSE)]);
}

#[test]
fn the_free_region_close_is_disjoint_from_the_tool_trigger() {
    // Marker-id disjointness: the free region's boundary token (the reasoning
    // close) and the tool-phase trigger (the call open) are distinct roles with
    // distinct ids, so the two phases cannot be confused.
    let spec = synthetic_reasoning_spec();
    let planned = plan(&spec, ReasoningIntent::On);
    let gate = planned.payload.as_ref().expect("a grammar").gate();

    assert_eq!(
        gate.trigger,
        vec![TokenId(CALL_BEGIN)],
        "the call open triggers the tool phase"
    );
    assert!(
        !gate.trigger.contains(&TokenId(REASON_CLOSE)),
        "the reasoning close must not be a tool trigger"
    );

    // And the grammar keeps its own trigger the same, so the gate hands the
    // matcher a token it expects.
    let doc = grammar_doc(&planned);
    let triggers = doc["format"]["trigger_tokens"]
        .as_array()
        .expect("the tool phase is token-triggered");
    assert!(
        triggers
            .iter()
            .any(|t| t.as_u64() == Some(u64::from(CALL_BEGIN))),
        "the grammar opens on the same token the gate triggers on"
    );
}
