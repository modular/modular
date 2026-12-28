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
//! What a Kimi K3 chat turn costs as the conversation grows, cached and not.
//!
//! K3 encodes per attribute, not per message (every XTML tag, attribute key and value is its
//! own BPE call), so cost tracks attribute count where a Jinja family's tracks rendered
//! length. `tools` is the axis that shows it: a declaration suffix K3 rebuilds every
//! request, plus a tool call whose arguments become one segment per key.
//!
//! `fresh-tail` varies the tail per iteration, as a real conversation does: prefix reused,
//! tail encoded, suffix rebuilt.

use criterion::{BatchSize, Criterion, black_box, criterion_group, criterion_main};
use serde_json::{Value, json};
use tokenizer_models::{
    cache::Config,
    kimi_k3::{FunctionCallInput, KimiK3, Message, ToolCallInput},
};

/// A tool schema the size an agent actually sends.
fn tools() -> Vec<serde_json::Value> {
    (0..8)
        .map(|i| {
            json!({
                "type": "function",
                "function": {
                    "name": format!("tool_{i}"),
                    "description": "Search, read or edit a file in the workspace. \
                                    Prefer a narrow glob over a recursive walk.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Repo-relative path."},
                            "pattern": {"type": "string", "description": "Regex to match."},
                            "limit": {"type": "integer", "description": "Max results."},
                            "context": {"type": "integer", "description": "Lines of context."},
                        },
                        "required": ["path"],
                    },
                },
            })
        })
        .collect()
}

/// `nonce` varies the tail message only, leaving the prefix reusable.
fn conversation(turns: usize, with_tool_call: bool, nonce: usize) -> Vec<Message> {
    let mut msgs = vec![Message::new(
        "system",
        "You are a coding agent. Read before you edit, and keep diffs minimal.",
    )];
    for i in 0..turns {
        msgs.push(Message::new(
            "user",
            format!("Question {i}: where is the retry logic?"),
        ));
        msgs.push(Message::new(
            "assistant",
            format!("Answer {i}: it lives in the client's backoff helper, not the transport."),
        ));
    }
    if with_tool_call {
        let mut call = Message::new("assistant", "");
        call.tool_calls = Some(vec![ToolCallInput {
            id: Some("call_0".to_string()),
            function: FunctionCallInput {
                name: Some("tool_0".to_string()),
                // The OpenAI wire form K3 parses per request, not the decoded mapping.
                arguments: Some(Value::String(
                    json!({
                        "path": "crates/tokenizer-core/src/lib.rs",
                        "pattern": "encode_text_only",
                        "limit": 20,
                    })
                    .to_string(),
                )),
            },
        }]);
        msgs.push(call);
        let mut result = Message::new("tool", "4 matches across 2 files.");
        result.tool_call_id = Some("call_0".to_string());
        msgs.push(result);
    }
    let last = msgs.last_mut().expect("the system message at least");
    last.content = Some(format!("{} Request {nonce}.", last.content.take().unwrap()));
    msgs
}

fn bench_turns(c: &mut Criterion) {
    let mut group = c.benchmark_group("k3_turn");
    let tl = tools();
    for turns in [1usize, 8, 32] {
        for (label, tools_arg) in [("notools", None), ("tools", Some(tl.as_slice()))] {
            let with_call = tools_arg.is_some();
            let msgs = conversation(turns, with_call, 0);
            // Warm the caches so the first cell measures a steady-state turn, not the miss.
            let mut enc = KimiK3::new_with_config(Config::default());
            enc.encode_messages_ref(&msgs, tools_arg, true, None)
                .unwrap();

            group.bench_function(format!("{turns}/{label}/cached"), |b| {
                b.iter(|| {
                    black_box(
                        enc.encode_messages_ref(&msgs, tools_arg, true, None)
                            .unwrap()
                            .len(),
                    );
                });
            });

            let mut nonce = 0usize;
            group.bench_function(format!("{turns}/{label}/fresh-tail"), |b| {
                b.iter_batched(
                    || {
                        nonce += 1;
                        conversation(turns, with_call, nonce)
                    },
                    |msgs| {
                        black_box(
                            enc.encode_messages_ref(&msgs, tools_arg, true, None)
                                .unwrap()
                                .len(),
                        );
                    },
                    BatchSize::SmallInput,
                );
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_turns);
criterion_main!(benches);
