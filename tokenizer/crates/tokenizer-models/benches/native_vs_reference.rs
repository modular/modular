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
//! Every native fast path against the reference it replaces, across the shapes serving
//! sees. Guide: `tokenizer/docs/benchmarks-and-verification.md`.
//!
//! Subjects are the enrolled models in `testdata/models.json` with a fast path and a
//! cached checkpoint, so a future model is a data edit. A checkpoint with no
//! `tokenizer.json` (every Kimi family) has no Universal arm, and a merged row does not
//! say which arms ran, so the banner names them per subject. All implementations go
//! through one dispatch interface, none getting its own entry point.
//!
//! Cache state names each workload because it decides what the number means: `first-seen`
//! never repeats a request, `no-prefix-reuse` varies every message, `repeat` is a
//! whole-prompt cache hit, `growth` times a conversation turn by turn.
//!
//! One `BENCHJSON` line per cell, the shape `testdata/bench/hf_autotokenizer_bench.py`
//! emits, so `make bench-native-vs-reference` merges Python HF into one table. Timed by
//! hand rather than criterion so all three languages get the same warmup and median.
//!
//! Run: make bench-native-vs-reference     Env: BENCH_MODELS=<substr,...>, BENCH_QUICK=1

use std::time::Instant;

use serde_json::{Value, json};
use tokenizer_models::{
    ChatTokenizer,
    cache::Config,
    dispatch::{BuildMode, Family, FamilyTokenizer, for_model},
    raw::{RawContent, RawMessage, RawToolCall},
    universal::cached_file,
};
use tokenizer_testdata::{
    benchmark_units::{BenchmarkTurn, chat_bytes, conversation},
    models,
};

fn quick() -> bool {
    std::env::var("BENCH_QUICK").is_ok_and(|v| v != "0")
}

fn warmup() -> usize {
    if quick() { 1 } else { 3 }
}

fn rounds() -> usize {
    if quick() { 3 } else { 7 }
}

struct Subject {
    name: String,
    repo: String,
    native: FamilyTokenizer,
    /// `None` when the checkpoint ships no `tokenizer.json`, which is what this arm loads.
    universal: Option<FamilyTokenizer>,
}

impl Subject {
    fn arms(&self) -> impl Iterator<Item = (&'static str, &FamilyTokenizer)> {
        std::iter::once(("native", &self.native))
            .chain(self.universal.as_ref().map(|u| ("universal", u)))
    }

    fn arms_mut(&mut self) -> impl Iterator<Item = (&'static str, &mut FamilyTokenizer)> {
        std::iter::once(("native", &mut self.native))
            .chain(self.universal.as_mut().map(|u| ("universal", u)))
    }
}

/// Gated on `tokenizer_config.json`, which both references need. Gating on
/// `tokenizer.json` instead silently drops every Kimi family (none ships one) from runs
/// that still report green.
fn subjects() -> Vec<Subject> {
    let filter = std::env::var("BENCH_MODELS").unwrap_or_default();
    let wanted: Vec<&str> = filter
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    models::all()
        .into_iter()
        .filter(|m| Family::detect(&m.name) != Family::Universal)
        .filter(|m| cached_file(&m.repo, "tokenizer_config.json").is_some())
        .filter(|m| {
            wanted.is_empty()
                || wanted
                    .iter()
                    .any(|w| m.name.contains(w) || m.repo.contains(w))
        })
        .map(|case| Subject {
            native: for_model(&case.name, Config::default(), BuildMode::RequireOptimized)
                .unwrap_or_else(|e| panic!("{} has a fast path but did not build: {e}", case.name)),
            universal: cached_file(&case.repo, "tokenizer.json").map(|_| {
                for_model(&case.repo, Config::default(), BuildMode::ForceUniversal)
                    .unwrap_or_else(|e| panic!("{} reference did not load: {e}", case.repo))
            }),
            name: case.name,
            repo: case.repo,
        })
        .collect()
}

/// Median, so one scheduler hiccup cannot set the number.
fn report(
    model: &str,
    imp: &str,
    workload: &str,
    operation_units: usize,
    quantity_units: usize,
    mut rates: Vec<f64>,
) {
    rates.sort_by(|a, b| a.partial_cmp(b).expect("no NaN rates"));
    let operations_per_second = rates[rates.len() / 2];
    let quantity_kind = if workload.starts_with("decode/") {
        "tokens"
    } else {
        "bytes"
    };
    let quantity_rate =
        operations_per_second * quantity_units as f64 / operation_units.max(1) as f64;
    println!(
        "BENCHJSON {}",
        json!({
            "model": model,
            "impl": imp,
            "workload": workload,
            "operations": operation_units,
            "quantity": {
                "kind": quantity_kind,
                "units": quantity_units,
                "units_per_sec": quantity_rate,
            },
        })
    );
}

fn measure(
    model: &str,
    imp: &str,
    workload: &str,
    operation_units: usize,
    quantity_units: usize,
    mut run: impl FnMut(),
) {
    for _ in 0..warmup() {
        run();
    }
    let mut rates = Vec::with_capacity(rounds());
    for _ in 0..rounds() {
        let t = Instant::now();
        run();
        rates.push(operation_units as f64 / t.elapsed().as_secs_f64());
    }
    report(model, imp, workload, operation_units, quantity_units, rates);
}

// ------------------------------------------------------------------------- text

/// By category and by length, so a CJK or agentic regression cannot hide in an ASCII
/// average, plus one document past `PARALLEL_THRESHOLD` for the chunked encoder.
fn text_workloads() -> Vec<(String, Vec<String>)> {
    let mut by_category: std::collections::BTreeMap<String, Vec<String>> = Default::default();
    let mut all: Vec<String> = Vec::new();
    for entry in tokenizer_testdata::parity_corpus() {
        if entry.get("kind").and_then(Value::as_str) != Some("text") {
            continue;
        }
        if let Some(text) = entry.get("text").and_then(Value::as_str) {
            let category = entry
                .get("category")
                .and_then(Value::as_str)
                .unwrap_or("other");
            by_category
                .entry(format!("text/cat/{category}"))
                .or_default()
                .push(text.to_owned());
            all.push(text.to_owned());
        }
    }

    let mut buckets: std::collections::BTreeMap<&str, Vec<String>> = Default::default();
    for t in &all {
        let bucket = match t.len() {
            0..=63 => "tiny",
            64..=1_023 => "short",
            1_024..=16_383 => "medium",
            16_384..=131_071 => "large",
            _ => "huge",
        };
        buckets.entry(bucket).or_default().push(t.clone());
    }

    let mut out: Vec<(String, Vec<String>)> = by_category.into_iter().collect();
    for (bucket, texts) in buckets {
        out.push((format!("text/len/{bucket}"), texts));
    }
    let seed = all
        .iter()
        .find(|t| t.len() > 512)
        .map_or("lorem ipsum dolor sit amet ", String::as_str);
    let mut parallel = String::with_capacity(300 * 1024);
    while parallel.len() < 300 * 1024 {
        parallel.push_str(seed);
    }
    out.push(("text/parallel/300KB".to_string(), vec![parallel]));
    out.push(("text/all".to_string(), all));
    if quick() {
        out.retain(|(w, _)| w == "text/all" || w.starts_with("text/len/"));
    }
    out
}

fn bench_text(subject: &Subject, workloads: &[(String, Vec<String>)]) {
    for (workload, texts) in workloads {
        let bytes: usize = texts.iter().map(String::len).sum();
        for (imp, tok) in subject.arms() {
            measure(&subject.name, imp, workload, texts.len(), bytes, || {
                for t in texts {
                    std::hint::black_box(tok.encode_text(t).expect("encode_text").len());
                }
            });
        }
    }
}

/// The two paths use different vocab machinery for decode.
fn bench_decode(subject: &Subject, workloads: &[(String, Vec<String>)]) {
    for (workload, texts) in workloads
        .iter()
        .filter(|(w, _)| w == "text/all" || w.starts_with("text/len/"))
    {
        for (imp, tok) in subject.arms() {
            let ids: Vec<Vec<u32>> = texts
                .iter()
                .map(|t| tok.encode_text(t).expect("encode for decode"))
                .collect();
            let tokens: usize = ids.iter().map(Vec::len).sum();
            let workload = workload.replacen("text/", "decode/", 1);
            measure(&subject.name, imp, &workload, ids.len(), tokens, || {
                for i in &ids {
                    std::hint::black_box(tok.decode_raw(i).expect("decode").len());
                }
            });
        }
    }
}

// ------------------------------------------------------------------------- chat

/// A tool schema the size an agent actually sends.
fn tool_schemas(n: usize) -> Vec<Value> {
    (0..n)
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
                        },
                        "required": ["path"],
                    },
                },
            })
        })
        .collect()
}

fn as_raw(turns: &[BenchmarkTurn]) -> Vec<RawMessage<'_>> {
    turns
        .iter()
        .map(|t| RawMessage {
            role: t.role.as_str(),
            content: Some(RawContent::Text(t.content.as_str())),
            name: None,
            reasoning_content: t.reasoning.as_deref(),
            tool_call_id: t.tool_call_id.as_deref(),
            tool_calls: t
                .call
                .as_ref()
                .map(|(id, name, args)| {
                    vec![RawToolCall {
                        id: Some(id.as_str()),
                        name: Some(name.as_str()),
                        args: Some(args.as_str()),
                    }]
                })
                .unwrap_or_default(),
        })
        .collect()
}

fn bench_chat(subject: &mut Subject) {
    let turn_counts: &[usize] = if quick() {
        &[1, 8]
    } else {
        &[1, 2, 4, 8, 16, 32]
    };
    let shapes: &[&str] = if quick() {
        &["plain"]
    } else {
        &["plain", "reasoning", "toolcalls"]
    };
    let tool_counts: &[usize] = if quick() { &[0] } else { &[0, 1, 8] };

    for &turns in turn_counts {
        for shape in shapes {
            for &n_tools in tool_counts {
                let tools = tool_schemas(n_tools);
                let tools_arg = (n_tools > 0).then_some(tools.as_slice());
                let label = format!("turns{turns}/{shape}/tools{n_tools}");

                let pool: Vec<Vec<BenchmarkTurn>> = (0..warmup() + rounds())
                    .map(|r| conversation(turns, r, false, shape))
                    .collect();
                let raws: Vec<Vec<RawMessage<'_>>> = pool.iter().map(|t| as_raw(t)).collect();
                let bytes = chat_bytes(&pool[0]);

                let distinct: Vec<Vec<BenchmarkTurn>> = (0..warmup() + rounds())
                    .map(|r| conversation(turns, r, true, shape))
                    .collect();
                let distinct_raws: Vec<Vec<RawMessage<'_>>> =
                    distinct.iter().map(|t| as_raw(t)).collect();
                let distinct_bytes = chat_bytes(&distinct[0]);

                let name = subject.name.clone();
                for (imp, tok) in subject.arms_mut() {
                    if tok.encode_chat(&raws[0], tools_arg, true, None).is_err() {
                        println!("# {name} {imp} chat/{label}: template refused, skipped");
                        continue;
                    }

                    let mut i = 0usize;
                    measure(
                        &name,
                        imp,
                        &format!("chat/{label}/first-seen"),
                        1,
                        bytes,
                        || {
                            let raw = &raws[i % raws.len()];
                            i += 1;
                            std::hint::black_box(
                                tok.encode_chat(raw, tools_arg, true, None)
                                    .expect("chat")
                                    .len(),
                            );
                        },
                    );

                    let mut j = 0usize;
                    measure(
                        &name,
                        imp,
                        &format!("chat/{label}/no-prefix-reuse"),
                        1,
                        distinct_bytes,
                        || {
                            let raw = &distinct_raws[j % distinct_raws.len()];
                            j += 1;
                            std::hint::black_box(
                                tok.encode_chat(raw, tools_arg, true, None)
                                    .expect("chat")
                                    .len(),
                            );
                        },
                    );

                    measure(
                        &name,
                        imp,
                        &format!("chat/{label}/repeat"),
                        1,
                        bytes,
                        || {
                            std::hint::black_box(
                                tok.encode_chat(&raws[0], tools_arg, true, None)
                                    .expect("chat")
                                    .len(),
                            );
                        },
                    );
                }
            }
        }
    }
}

/// A fresh nonce each round, so growth is measured rather than answered from the last
/// round's cache.
fn bench_chat_growth(subject: &mut Subject) {
    let depth = if quick() { 8 } else { 32 };
    let name = subject.name.clone();
    for (imp, tok) in subject.arms_mut() {
        if tok
            .encode_chat(
                &as_raw(&conversation(1, 0, false, "plain")),
                None,
                true,
                None,
            )
            .is_err()
        {
            println!("# {name} {imp} chat/growth: template refused, skipped");
            continue;
        }
        let bytes: usize = (1..=depth)
            .map(|t| chat_bytes(&conversation(t, 0, false, "plain")))
            .sum();
        let mut nonce = 0usize;
        measure(
            &name,
            imp,
            &format!("chat/growth/to{depth}"),
            depth,
            bytes,
            || {
                nonce += 1;
                for t in 1..=depth {
                    let turns = conversation(t, nonce, false, "plain");
                    std::hint::black_box(
                        tok.encode_chat(&as_raw(&turns), None, true, None)
                            .expect("chat")
                            .len(),
                    );
                }
            },
        );
    }
}

fn main() {
    let mut subjects = subjects();
    assert!(
        !subjects.is_empty(),
        "no enrolled model has a fast path and a cached checkpoint, so this bench would \
         report nothing; check HF_HOME or BENCH_MODELS"
    );
    // stdout, not stderr, so the arm inventory lands in the log beside the numbers.
    println!(
        "# {} subject(s), warmup {}, {} measured rounds, median reported{}",
        subjects.len(),
        warmup(),
        rounds(),
        if quick() { " (BENCH_QUICK)" } else { "" }
    );
    for subject in &subjects {
        println!(
            "# {} arms: {} (repo {})",
            subject.name,
            match subject.universal {
                Some(_) => "native, universal",
                None =>
                    "native only, the checkpoint ships no tokenizer.json to build \
                         Universal from",
            },
            subject.repo
        );
    }
    let workloads = text_workloads();
    for subject in &mut subjects {
        bench_text(subject, &workloads);
        bench_decode(subject, &workloads);
        bench_chat(subject);
        bench_chat_growth(subject);
    }
}
