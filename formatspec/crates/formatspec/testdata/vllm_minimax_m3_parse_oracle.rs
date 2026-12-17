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

//! Record what vLLM's MiniMax-M3 parsers make of every case in
//! `minimax_m3_parse_oracle.json`.
//!
//! vLLM's M3 tool parser is Rust (its Python `MinimaxM3ToolParser` adapts
//! this crate), and its Rust frontend composes the M3 reasoning and tool
//! parsers with `CombinedParser`, which is what this drives. Copy it into a
//! vLLM checkout as an example of the parser crate and run it from `rust/`,
//! after `gen_minimax_m3_parse_oracle_pieces.py`:
//!
//! ```bash
//! cp vllm_minimax_m3_parse_oracle.rs <vllm>/rust/src/parser/examples/minimax_m3_oracle.rs
//! cd <vllm>/rust && cargo run -p vllm-parser --example minimax_m3_oracle -- \
//!     <tokenizer.json> <path to minimax_m3_parse_oracle.json> "$(git rev-parse HEAD)"
//! ```

use std::sync::Arc;

use serde_json::{Value, json};
use vllm_parser::{
    reasoning::{MiniMaxM3ReasoningParser, ReasoningParser},
    tool::{MinimaxM3ToolParser, Tool, ToolParser},
    unified::{CombinedParser, UnifiedParser, UnifiedParserEvent, UnifiedParserOutput},
};
use vllm_tokenizer::{DecodedText, DynTokenizer, HuggingFaceTokenizer};

fn tools_of(fixture: &Value, key: &Value) -> Vec<Tool> {
    let Some(key) = key.as_str() else {
        return Vec::new();
    };
    fixture["tools"][key]
        .as_array()
        .expect("a tool list")
        .iter()
        .map(|tool| Tool {
            name: tool["function"]["name"]
                .as_str()
                .expect("named")
                .to_string(),
            description: None,
            parameters: tool["function"]["parameters"].clone(),
            strict: None,
        })
        .collect()
}

fn parser(tokenizer: &DynTokenizer, tools: &[Tool], prompt_tail: Option<u32>) -> CombinedParser {
    let reasoning: Box<dyn ReasoningParser> =
        Box::new(MiniMaxM3ReasoningParser::new(tokenizer.clone()).expect("reasoning parser"));
    let tool: Option<Box<dyn ToolParser>> = (!tools.is_empty())
        .then(|| Box::new(MinimaxM3ToolParser::new(tools)) as Box<dyn ToolParser>);
    let mut parser = CombinedParser::new(Some(reasoning), tool);
    let prompt: Vec<u32> = prompt_tail.into_iter().collect();
    parser.initialize(&prompt).expect("initializes");
    parser
}

/// Coalesced reasoning, content and calls, or the error a parser raised.
fn result(outputs: &[UnifiedParserOutput], error: Option<String>) -> Value {
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut calls: Vec<(String, String)> = Vec::new();
    for output in outputs {
        for event in &output.events {
            match event {
                UnifiedParserEvent::Text(text) => content.push_str(text),
                UnifiedParserEvent::Reasoning(text) => reasoning.push_str(&text.text),
                UnifiedParserEvent::ToolCall(call) => {
                    if calls.len() <= call.tool_index {
                        calls.resize(call.tool_index + 1, Default::default());
                    }
                    let slot = &mut calls[call.tool_index];
                    if let Some(name) = &call.name {
                        slot.0.push_str(name);
                    }
                    slot.1.push_str(&call.arguments);
                }
            }
        }
    }
    let calls: Vec<Value> = calls
        .into_iter()
        .map(|(name, arguments)| {
            let arguments = serde_json::from_str::<Value>(&arguments)
                .unwrap_or_else(|_| json!({ "__unparsed__": arguments }));
            json!({ "name": name, "arguments": arguments })
        })
        .collect();
    let mut value = json!({ "reasoning": reasoning, "content": content, "calls": calls });
    if let Some(error) = error {
        value["error"] = json!(error);
    }
    value
}

fn run(parser: &mut CombinedParser, pieces: &[String]) -> Value {
    let mut outputs = Vec::new();
    for piece in pieces {
        let mut output = UnifiedParserOutput::default();
        let step = parser.parse_into(DecodedText::unattributed(piece.as_str()), &mut output);
        outputs.push(output);
        if let Err(error) = step {
            return result(&outputs, Some(error.to_string()));
        }
    }
    match parser.finish() {
        Ok(output) => {
            outputs.push(output);
            result(&outputs, None)
        }
        Err(error) => result(&outputs, Some(error.to_string())),
    }
}

/// The fixture's layout, as `minimax_m3_parse_cases.dump` writes it:
/// indented to each case's fields, compact below.
fn dump(value: &Value, depth: usize) -> String {
    let compact = |v: &Value| serde_json::to_string(v).expect("serializes");
    let (pad, inner) = ("  ".repeat(depth), "  ".repeat(depth + 1));
    let items: Vec<String> = match value {
        _ if depth >= 3 => return compact(value),
        Value::Object(map) if !map.is_empty() => map
            .iter()
            .map(|(k, v)| format!("{inner}{}: {}", compact(&json!(k)), dump(v, depth + 1)))
            .collect(),
        Value::Array(list) if !list.is_empty() => list
            .iter()
            .map(|v| format!("{inner}{}", dump(v, depth + 1)))
            .collect(),
        _ => return compact(value),
    };
    let (open, close) = if value.is_object() {
        ('{', '}')
    } else {
        ('[', ']')
    };
    format!("{open}\n{}\n{pad}{close}", items.join(",\n"))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, tokenizer_json, fixture_path, revision] = args.as_slice() else {
        panic!("usage: minimax_m3_oracle <tokenizer.json> <fixture.json> <vllm revision>");
    };
    let tokenizer: DynTokenizer = Arc::new(
        HuggingFaceTokenizer::new(std::path::Path::new(tokenizer_json)).expect("tokenizer loads"),
    );
    let mut fixture: Value =
        serde_json::from_str(&std::fs::read_to_string(fixture_path).expect("fixture reads"))
            .expect("fixture is JSON");
    let tails = fixture["prompt_tail_ids"].clone();
    let fixture_tools = fixture.clone();
    for case in fixture["cases"].as_array_mut().expect("cases") {
        let tools = tools_of(&fixture_tools, &case["tools"]);
        let mode = case["thinking_mode"].as_str().unwrap_or("None").to_string();
        let tail = tails[mode.as_str()].as_u64().map(|id| id as u32);
        let whole = vec![case["output"].as_str().expect("output").to_string()];
        let pieces: Vec<String> = serde_json::from_value(case["pieces"].clone()).expect("pieces");
        case["vllm"] = run(&mut parser(&tokenizer, &tools, tail), &whole);
        case["vllm_stream"] = run(&mut parser(&tokenizer, &tools, tail), &pieces);
    }
    fixture["sources"]["vllm"] = json!(revision);
    let text = dump(&fixture, 0) + "\n";
    std::fs::write(fixture_path, text).expect("fixture writes");
    eprintln!(
        "recorded vLLM results for {} cases",
        fixture["cases"].as_array().map_or(0, Vec::len)
    );
}
