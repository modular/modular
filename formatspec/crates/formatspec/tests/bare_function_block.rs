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

//! Nemotron 3.5 sometimes answers with a bare `<function=...>` block, no
//! `<tool_call>` around it (AGENT-920). vLLM's `qwen3_coder` parser serves
//! it as the call; so does FormatSpec, when the block starts a line.

use formatspec::{
    ConstraintRequest, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, plan_constraints, spec_from_json,
    specs::{NEMOTRON_3_5, QWEN3_5},
};
use serde_json::{Value, json};

#[derive(Debug, PartialEq)]
struct Parsed {
    reasoning: String,
    content: String,
    calls: Vec<(String, Value)>,
}

fn tools(strict: bool) -> String {
    json!([{"type": "function", "function": {"name": "set_x", "strict": strict, "parameters": {
        "type": "object",
        "properties": {"v": {"type": "string"}},
        "required": ["v"],
        "additionalProperties": false
    }}}])
    .to_string()
}

fn parse_pieces(document: &str, pieces: &[Piece], strict: bool) -> Parsed {
    let spec = spec_from_json(document).expect("the shipped spec is valid");
    let tools = tools(strict);
    let constraints = plan_constraints(
        &spec,
        &ConstraintRequest {
            tools_json: &tools,
            tool_choice: ToolChoice::Auto,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::On,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the front door plans this request");
    let parser = parser_for(&spec, &constraints.seed).expect("the spec builds a parser");
    let mut parsed = Parsed {
        reasoning: String::new(),
        content: String::new(),
        calls: Vec::new(),
    };
    let mut arguments: Vec<String> = Vec::new();
    for event in run(parser, pieces) {
        match event {
            Event::ReasoningDelta { text } => parsed.reasoning.push_str(&text),
            Event::ContentDelta { text } => parsed.content.push_str(&text),
            Event::ToolCallStart { .. } => {
                parsed.calls.push((String::new(), Value::Null));
                arguments.push(String::new());
            }
            Event::ToolCallName { index, name } => parsed.calls[index.0 as usize].0 = name,
            Event::ToolCallArgsDelta { index, text } => arguments[index.0 as usize].push_str(&text),
            _ => {}
        }
    }
    for (call, args) in parsed.calls.iter_mut().zip(&arguments) {
        call.1 = serde_json::from_str(args).expect("a call's arguments are JSON");
    }
    parsed
}

/// `output` parsed whole, then streamed a character at a time; both must agree.
fn parse(document: &str, output: &str) -> Parsed {
    parse_with(document, output, false)
}

fn parse_with(document: &str, output: &str, strict: bool) -> Parsed {
    let whole = parse_pieces(
        document,
        &[Piece::Text {
            text: output.to_string(),
        }],
        strict,
    );
    let chars: Vec<Piece> = output
        .chars()
        .map(|c| Piece::Text {
            text: c.to_string(),
        })
        .collect();
    assert_eq!(
        whole,
        parse_pieces(document, &chars, strict),
        "streaming changed the result"
    );
    whole
}

fn call(v: &str) -> String {
    format!(
        "<tool_call>\n<function=set_x>\n<parameter=v>\n{v}\n</parameter>\n</function>\n</tool_call>"
    )
}

fn set_x(v: &str) -> (String, Value) {
    ("set_x".to_string(), json!({ "v": v }))
}

const SPECS: [(&str, &str); 2] = [("nemotron_3_5", NEMOTRON_3_5), ("qwen3_5", QWEN3_5)];

fn bare(v: &str) -> String {
    format!("<function=set_x>\n<parameter=v>\n{v}\n</parameter>\n</function>")
}

/// Nemotron 3.5 sometimes answers with the function block alone, no
/// `<tool_call>` around it, and sometimes with a stray `</tool_call>` after
/// it (AGENT-920). vLLM's `qwen3_coder` parser serves both as the call.
#[test]
fn a_bare_function_block_in_the_answer_is_a_call() {
    for (name, document) in SPECS {
        for answer in [
            bare("a"),
            format!("{}\n", bare("a")),
            format!("{}\n</tool_call>\n", bare("a")),
            format!("\n\n{}", bare("a")),
        ] {
            let parsed = parse(document, &format!("Thinking.\n</think>\n\n{answer}"));
            assert_eq!(parsed.calls, vec![set_x("a")], "{name}: {answer:?}");
            assert_eq!(parsed.content.trim(), "", "{name}: {answer:?}");
        }
        let two = parse(
            document,
            &format!("Thinking.\n</think>\n\n{}\n{}\n", bare("a"), bare("b")),
        );
        assert_eq!(two.calls, vec![set_x("a"), set_x("b")], "{name}");
        let mixed = parse(
            document,
            &format!("Thinking.\n</think>\n\n{}\n{}", bare("a"), call("b")),
        );
        assert_eq!(mixed.calls, vec![set_x("a"), set_x("b")], "{name}");
    }
}

/// Only a block that starts a line is a call: prose that mentions the tag
/// stays prose.
#[test]
fn a_function_tag_inside_prose_is_not_a_call() {
    for (name, document) in SPECS {
        let prose = "Use the `<function=set_x>` tag to call it.";
        let parsed = parse(document, &format!("Thinking.\n</think>\n\n{prose}"));
        assert_eq!(parsed.calls, vec![], "{name}");
        assert_eq!(parsed.content.trim(), prose, "{name}");
    }
}

/// A bare `<function=>` names nothing and has no `</tool_call>` to discard
/// to, so it stays prose with the rest of the answer, and a block on a later
/// line is still a call.
#[test]
fn a_bare_function_tag_with_no_name_is_prose() {
    for (name, document) in SPECS {
        let prose = "See below.\n<function=>\nThe rest of my answer is here.";
        let parsed = parse(document, &format!("Thinking.\n</think>\n\n{prose}"));
        assert_eq!(parsed.calls, vec![], "{name}");
        assert_eq!(parsed.content.trim(), prose, "{name}");

        let then_call = parse(
            document,
            &format!("Thinking.\n</think>\n\n<function=>\n{}", bare("a")),
        );
        assert_eq!(then_call.calls, vec![set_x("a")], "{name}");
        assert_eq!(then_call.content.trim(), "<function=>", "{name}");
    }
}

/// Under `auto` the grammar holds a call only inside `<tool_call>`, so a bare
/// block naming a strict tool carries arguments no grammar checked; it stays
/// prose rather than break the strict promise, while a framed call to the
/// same tool is still a call.
#[test]
fn a_bare_block_naming_a_strict_tool_is_prose() {
    for (name, document) in SPECS {
        let unchecked = "<function=set_x>\n</function>";
        let parsed = parse_with(
            document,
            &format!("Thinking.\n</think>\n\n{unchecked}"),
            true,
        );
        assert_eq!(parsed.calls, vec![], "{name}");
        assert_eq!(parsed.content.trim(), unchecked, "{name}");

        let framed = parse_with(
            document,
            &format!("Thinking.\n</think>\n\n{}", call("a")),
            true,
        );
        assert_eq!(framed.calls, vec![set_x("a")], "{name}");
    }
}
