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
//! The compiled-grammar size the template cache budgets against, checked
//! against the heap a production-sized tool schema really takes.
//!
//! The fixture is an 80-tool, 12-argument tool set shaped like the ones that
//! reproduced stalls in MiniMax-M3.1 serving, planned through the shipped
//! `minimax_m3` spec over the model's own vocabulary. xgrammar counted the
//! grammar's shared FSM once per rule, which put this grammar at ~43 GB while it
//! allocates ~2 GB. Over the 8 GiB default budget, it was handed off single-use
//! and recompiled for every request.
//!
//! Each compile allocates ~2 GB, so the tests take turns rather than measuring
//! the heap while the other one compiles.
#![cfg(all(target_os = "linux", target_env = "gnu"))]

use std::sync::{Arc, Mutex};

use engine_core::config::DEFAULT_GRAMMAR_CACHE_MAX_BYTES;
use engine_sched::{GrammarCache, Readiness, formatspec_vocab::load_vocab};
use formatspec::{
    ConstraintRequest, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice, spec_from_json,
    specs::MINIMAX_M3, testing::plan_holding_schemas,
};
use formatspec_engine::{GrammarBackend, GrammarPayload, GrammarRuntime};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::{Value, json};

const MODEL: &str = "MiniMaxAI/MiniMax-M3.1";
/// `[e~[`, the model's stop token.
const EOS: u32 = 200_020;

static ONE_COMPILE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// glibc's allocator statistics. Only the two in-use counters are read.
#[repr(C)]
struct Mallinfo2 {
    arena: usize,
    ordblks: usize,
    smblks: usize,
    hblks: usize,
    hblkhd: usize,
    usmblks: usize,
    fsmblks: usize,
    uordblks: usize,
    fordblks: usize,
    keepcost: usize,
}

unsafe extern "C" {
    fn mallinfo2() -> Mallinfo2;
}

/// Bytes allocated and not yet freed, across every arena, so the compile's
/// worker threads are counted too. xgrammar's shim allocates through the same
/// glibc malloc as this binary.
fn heap_in_use() -> usize {
    // SAFETY: `mallinfo2` takes no arguments and only reads allocator state.
    let info = unsafe { mallinfo2() };
    info.uordblks + info.hblkhd
}

/// `count` tools of `props` arguments each, cycling through the argument
/// shapes a production agent sends: free strings, bounded integers, enums,
/// string arrays, booleans and small nested objects.
fn tools_json(count: usize, props: usize) -> String {
    let tools: Vec<Value> = (0..count)
        .map(|tool| {
            let properties: serde_json::Map<String, Value> = (0..props)
                .map(|prop| {
                    let schema = match (tool * props + prop) % 6 {
                        0 => json!({"type": "string", "description": format!("argument {prop}")}),
                        1 => json!({"type": "integer", "minimum": 0, "maximum": 10 + 97 * prop}),
                        2 => json!({
                            "type": "string",
                            "enum": (0..3 + prop % 9).map(|v| format!("v{v}_{tool}")).collect::<Vec<_>>(),
                        }),
                        3 => json!({"type": "array", "items": {"type": "string"}, "maxItems": 8}),
                        4 => json!({"type": "boolean"}),
                        _ => json!({
                            "type": "object",
                            "properties": (0..4)
                                .map(|k| (format!("x{k}_{tool}"), json!({"type": "number"})))
                                .collect::<serde_json::Map<_, _>>(),
                            "required": [format!("x0_{tool}")],
                        }),
                    };
                    (format!("p{prop}_{tool}"), schema)
                })
                .collect();
            let required: Vec<&String> = properties.keys().take(2).collect();
            json!({
                "type": "function",
                "function": {
                    "name": format!("tool_{tool}"),
                    "description": format!("tool number {tool}"),
                    "parameters": {"type": "object", "properties": properties, "required": required},
                },
            })
        })
        .collect();
    serde_json::to_string(&tools).expect("serializes")
}

fn large_tool_payload() -> GrammarPayload {
    let tools = tools_json(80, 12);
    let spec = spec_from_json(MINIMAX_M3).expect("the shipped minimax_m3 spec is valid");
    let request = ConstraintRequest {
        tools_json: &tools,
        tool_choice: ToolChoice::Auto,
        response_schema: None,
        parallel_tool_calls: true,
        reasoning_intent: ReasoningIntent::Adaptive,
    };
    let prompt = PromptContext {
        token_ids: &[],
        origin: PromptOrigin::CertifiedTemplate,
        explicit_initial_state: None,
    };
    plan_holding_schemas(&spec, &request, &prompt)
        .expect("the tool set plans")
        .payload
        .expect("a tool set plans a grammar")
}

fn backend() -> Arc<dyn GrammarBackend> {
    // The fixture compiles to more expressions than the patch's default cap.
    static RAISE_EXPRESSION_CAP: std::sync::Once = std::sync::Once::new();
    // SAFETY: set once, before the first compile reads it.
    RAISE_EXPRESSION_CAP.call_once(|| unsafe {
        std::env::set_var("FORMATSPEC_XGRAMMAR_MAX_EXPRESSIONS", "1000000");
    });
    let vocab = load_vocab(MODEL, None, &[EOS]).expect("a minimax vocabulary from the test tables");
    Arc::new(XgrammarBackend::try_new(&vocab).expect("the vocab builds a backend"))
}

#[test]
fn a_large_tool_grammar_reports_the_heap_it_takes() {
    let _turn = ONE_COMPILE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let payload = large_tool_payload();
    let compiler = GrammarRuntime::new(backend()).compiler();

    let before = heap_in_use();
    let mut matcher = compiler.compile(&payload).expect("the tool set compiles");
    let grown = heap_in_use().saturating_sub(before);
    let reported = matcher.memory_bytes();

    assert!(
        grown > 256 << 20,
        "the fixture must be the large grammar it stands for: it grew the heap \
         by only {grown} bytes"
    );
    assert!(
        reported <= 2 * grown && grown <= 2 * reported,
        "the backend reports {reported} bytes for a compile that grew the heap \
         by {grown}"
    );
}

#[test]
fn a_large_tool_grammar_under_the_default_budget_is_cached() {
    let _turn = ONE_COMPILE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let frame = large_tool_payload().to_wire().expect("fits a frame");
    let cache = GrammarCache::with_limits(backend(), 128, DEFAULT_GRAMMAR_CACHE_MAX_BYTES);

    assert_eq!(cache.compile_blocking(&frame), Readiness::Ready);
    let memory = cache.memory();
    assert_eq!(
        (memory.templates, memory.handoffs),
        (1, 0),
        "the grammar must be cached as a template under the \
         {DEFAULT_GRAMMAR_CACHE_MAX_BYTES}-byte default budget; the backend \
         reports it at {} bytes",
        memory.template_bytes + memory.handoff_bytes,
    );
    for _ in 0..2 {
        assert!(cache.session(&frame).is_some());
    }
    let (hits, _, compiles) = cache.stats();
    assert_eq!((hits, compiles), (2, 1), "repeats fork the one compile");
}
