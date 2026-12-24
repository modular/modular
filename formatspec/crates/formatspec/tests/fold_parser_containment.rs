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

//! Keeps text-envelope grammar and parser support in sync.

use formatspec::{
    ConstraintRequest, InitialReasoningState, ParserSeed, PromptContext, PromptOrigin,
    ReasoningIntent, ToolChoice, parser_for, plan_constraints, spec_from_json,
    specs::{MINIMAX_M3, QWEN3_5},
};
use serde_json::{Value, json};

const WEATHER: &str = r#"[{"type":"function","function":{"name":"get_weather",
    "parameters":{"type":"object","properties":{"location":{"type":"string"}}}}}]"#;

fn qwen() -> Value {
    serde_json::from_str(QWEN3_5).expect("the shipped Qwen 3.5 spec is JSON")
}

fn verdicts(document: &Value) -> (bool, bool) {
    let spec = spec_from_json(&document.to_string()).expect("the document is a valid spec");
    let planned = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: WEATHER,
            tool_choice: ToolChoice::Required,
            response_schema: None,
            parallel_tool_calls: false,
            reasoning_intent: ReasoningIntent::Off,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::Pretokenized,
            explicit_initial_state: Some(InitialReasoningState::Inactive),
        },
    );
    let seed = match &planned {
        Ok(constraints) => constraints.seed.clone(),
        Err(_) => ParserSeed::without_value_plans(
            formatspec::ReasoningMode::Off,
            InitialReasoningState::Inactive,
            true,
        ),
    };
    (
        planned.is_ok_and(|constraints| constraints.payload.is_some()),
        parser_for(&spec, &seed).is_ok(),
    )
}

#[test]
fn the_shipped_document_folds_and_parses() {
    assert_eq!(verdicts(&qwen()), (true, true));
}

#[test]
fn the_section_batch_document_folds_and_parses() {
    let minimax: Value =
        serde_json::from_str(MINIMAX_M3).expect("the shipped MiniMax-M3 spec is JSON");
    assert_eq!(verdicts(&minimax), (true, true));
}

#[test]
fn a_text_layout_the_parser_cannot_walk_is_refused_by_the_fold_too() {
    let cases = [
        ("json arguments", {
            let mut doc = qwen();
            doc["argument_syntax"] = json!("json");
            doc
        }),
        ("a section", {
            let mut doc = qwen();
            doc["call"]["section"] =
                json!({"begin": {"text": "<tool_calls>"}, "end": {"text": "</tool_calls>"}});
            doc
        }),
        ("drop markers", {
            let mut doc = qwen();
            doc["delivery"] = json!({"kind": "text", "drop_markers": ["<|im_end|>"]});
            doc
        }),
    ];
    for (label, document) in cases {
        assert_eq!(
            verdicts(&document),
            (false, false),
            "{label}: the fold and the parser disagree"
        );
    }
}

/// A `json_object` call layout with `json` arguments is the one text shape both
/// the fold and the parser serve: the fold states one JSON object per call and
/// the walker reads it back.
#[test]
fn a_json_object_call_layout_folds_and_parses() {
    let mut doc = qwen();
    doc["call"]["name_layout"] =
        json!({"kind": "json_object", "name_key": "name", "args_key": "arguments"});
    doc["argument_syntax"] = json!("json");
    assert_eq!(
        verdicts(&doc),
        (true, true),
        "the json_object layout folds and parses"
    );
}
