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
//! Tool-calling encode benchmarks for the production per-message encoders.
//!
//! The existing `encoders.rs` benches all pass `tools=None`, so the tool-schema
//! prefix path — serialize the tool definitions (K2 canonical JSON / K2.5
//! TypeScript), encode them, and key the prefix cache on them — was unbenched on
//! the production (`tokenizer-models`) encoders. The only tool-call coverage was
//! the legacy `tokenizer` `ChatEncoder`'s bench, since removed along with it.
//! These cases exercise the tip production path directly, cold and warm, so a
//! tool-prefix-serialization regression has a signal.

use criterion::{Criterion, criterion_group, criterion_main};
use serde_json::{Value, json};
use tokenizer_models::{
    kimi_k2::KimiK2,
    kimi_k25::{self, KimiK25},
};

fn tools() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["city"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "search_web",
                "description": "Search the web and return ranked results",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "top_k": {"type": "integer", "description": "Number of results"}
                    },
                    "required": ["query"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "run_sql",
                "description": "Execute a read-only SQL query against the warehouse",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sql": {"type": "string"},
                        "timeout_ms": {"type": "integer"}
                    },
                    "required": ["sql"]
                }
            }
        }),
    ]
}

fn k2_messages() -> Vec<tokenizer_models::kimi_k2::Message> {
    use tokenizer_models::kimi_k2::Message;
    vec![
        Message::new("system", "You are a helpful assistant with tools."),
        Message::new("user", "What's the weather in Paris and any news today?"),
    ]
}

fn k25_messages() -> Vec<kimi_k25::Message> {
    vec![
        kimi_k25::Message::new("system", "You are a helpful assistant with tools."),
        kimi_k25::Message::new("user", "What's the weather in Paris and any news today?"),
    ]
}

fn bench_tools(c: &mut Criterion) {
    let tools = tools();

    // K2: cold rebuilds the encoder each call (tool prefix serialized + encoded
    // from scratch); warm hits the prefix cache (measures the per-encode tool
    // re-hash/re-serialize on the cached path).
    let k2_msgs = k2_messages();
    c.bench_function("k2_tools_cold", |b| {
        b.iter(|| {
            let mut enc = KimiK2::new();
            enc.encode_messages(&k2_msgs, Some(&tools), true).unwrap()
        });
    });
    c.bench_function("k2_tools_warm", |b| {
        let mut enc = KimiK2::new();
        enc.encode_messages(&k2_msgs, Some(&tools), true).unwrap();
        b.iter(|| enc.encode_messages(&k2_msgs, Some(&tools), true).unwrap());
    });

    // K2.5: tools render as TypeScript; thinking=true is the default contract.
    let k25_msgs = k25_messages();
    c.bench_function("k25_tools_cold", |b| {
        b.iter(|| {
            let mut enc = KimiK25::new();
            enc.encode_messages(&k25_msgs, Some(&tools), true, true)
                .unwrap()
        });
    });
    c.bench_function("k25_tools_warm", |b| {
        let mut enc = KimiK25::new();
        enc.encode_messages(&k25_msgs, Some(&tools), true, true)
            .unwrap();
        b.iter(|| {
            enc.encode_messages(&k25_msgs, Some(&tools), true, true)
                .unwrap()
        });
    });
}

criterion_group!(benches, bench_tools);
criterion_main!(benches);
