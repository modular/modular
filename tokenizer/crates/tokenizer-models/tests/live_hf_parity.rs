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
//! Live Hugging Face parity over the native family-dispatch API.
//! Gated on `TOKENIZER_RUN_LIVE_PARITY=1`; reasoning regressions run separately.

use tokenizer_core::{
    families::checkpoints::GLM_5_3,
    incremental::IncrementalDecoder,
    reasoning::{ReasoningSpec, resolved_kwargs},
};
use tokenizer_models::{
    ChatTokenizer,
    cache::Config,
    dispatch::{self, BuildMode, Family, FamilyTokenizer},
    raw::{self, RawMessage},
};
use tokenizer_testdata::{models::ModelCase, oracle::Oracle};

const TEMPLATE_REJECTED: i32 = 5;

#[test]
fn test_live_hf_parity() {
    if std::env::var("TOKENIZER_RUN_LIVE_PARITY").as_deref() != Ok("1") {
        eprintln!("skipping live HF parity; set TOKENIZER_RUN_LIVE_PARITY=1");
        return;
    }

    let only = std::env::var("TOKENIZER_PARITY_MODELS").ok();
    let only: std::collections::HashSet<&str> = only
        .as_deref()
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let max_cases = std::env::var("TOKENIZER_PARITY_MAX_CASES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(80);
    let models = tokenizer_testdata::models::all();
    let selected: Vec<&ModelCase> = models
        .iter()
        .filter(|case| only.is_empty() || only.contains(case.name.as_str()))
        .collect();
    let expected_runs = selected.iter().map(|case| case.modes.len()).sum::<usize>();
    assert!(
        expected_runs > 0,
        "TOKENIZER_PARITY_MODELS selected no model/mode combinations"
    );

    let corpus = tokenizer_testdata::parity_corpus();
    // Zero text_compared means the oracle gave back no usable reference — the
    // floor below turns that into a failure instead of a silent "ALL PASS".
    let num_text_cases = corpus
        .iter()
        .filter(|e| e.get("kind").and_then(serde_json::Value::as_str) == Some("text"))
        .count();

    // Bounded fan-out: each model owns its oracle subprocess + encoder, so
    // they run independently. TOKENIZER_PARITY_JOBS (default = CPUs, ceil 8)
    // caps how many AutoTokenizer processes load at once — and their memory;
    // CI sets it per shard alongside TOKENIZER_PARITY_MODELS.
    let jobs = std::env::var("TOKENIZER_PARITY_JOBS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(4)
                .min(8)
        });
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs)
        .build()
        .expect("build parity thread pool");
    let outcomes: Vec<ModelOutcome> = pool.install(|| {
        use rayon::prelude::*;
        selected
            .par_iter()
            .map(|&case| run_parity_model(case, &corpus, num_text_cases, max_cases))
            .collect()
    });

    // Merge per-model outcomes; logs print in model order for stable output.
    let mut summary: Vec<String> = Vec::new();
    let mut ran = 0usize;
    let mut skipped: Vec<String> = Vec::new();
    for outcome in outcomes {
        ran += outcome.ran;
        for line in outcome.logs {
            eprintln!("{line}");
        }
        skipped.extend(outcome.skipped);
        summary.extend(outcome.summary);
    }

    eprintln!("\n===== LIVE PARITY SUMMARY =====");
    eprintln!(
        "ran {ran}/{expected_runs} selected (model,mode) combos; {} skipped",
        skipped.len()
    );
    if !skipped.is_empty() {
        eprintln!("skipped: {}", skipped.join(", "));
    }
    if ran != expected_runs {
        summary.push(format!(
            "only ran {ran} of {expected_runs} selected model/mode combinations; skipped \
             combinations are not parity-validated"
        ));
    }
    if summary.is_empty() {
        eprintln!("ALL PASS: no encode/prompt/chat/decode divergences vs HF AutoTokenizer");
    } else {
        eprintln!("DIVERGENCES ({}):", summary.len());
        for s in &summary {
            eprintln!("  {s}");
        }
    }
    assert!(
        summary.is_empty(),
        "{} (model,mode) combos diverge from HF AutoTokenizer; see summary above",
        summary.len()
    );
}

/// Per-model parity result, merged after the bounded parallel run. Workers
/// return this instead of touching shared state, so models can run in parallel.
#[derive(Default)]
struct ModelOutcome {
    ran: usize,
    skipped: Vec<String>,
    summary: Vec<String>,
    logs: Vec<String>,
}

/// Compare one model (all its modes) against a freshly spawned HF oracle.
fn run_parity_model(
    case: &ModelCase,
    corpus: &[serde_json::Value],
    num_text_cases: usize,
    max_cases: usize,
) -> ModelOutcome {
    let mut out = ModelOutcome::default();

    let Some(mut oracle) = Oracle::start("hf_oracle.py", &case.repo) else {
        out.logs.push(format!(
            "skipping {}: oracle could not load {}",
            case.name, case.repo
        ));
        out.skipped.push(format!("{} (oracle load)", case.name));
        return out;
    };

    for mode in &case.modes {
        let model_for_encoder = match mode {
            0 => case.name.as_str(),
            2 => case.repo.as_str(),
            _ => unreachable!(),
        };
        let Some(mut encoder) = new_encoder(model_for_encoder, *mode) else {
            out.logs.push(format!(
                "skipping {} mode {}: tokenizer unavailable",
                case.name, mode
            ));
            out.skipped
                .push(format!("{} mode {} (construct)", case.name, mode));
            continue;
        };

        // Feed the oracle the same tool-call `arguments` shape this encoder uses;
        // the encoder is the source of truth (no per-family list here).
        let decodes_tool_args = encoder.decodes_tool_arguments();

        // Hy4's fast path maps the flags as MAX Serve does; Universal renders them raw,
        // so the oracle maps them too, or the harness asserts that we drop a flag the
        // caller set.
        let normalize_reasoning = match Family::detect(model_for_encoder) {
            Family::Hy4 | Family::Hy4Vl if *mode != 2 => Some("hy4"),
            _ => None,
        };

        // Universal renders MiMo's and Nemotron-3.5-Lightning's templates with
        // minijinja's builtin `iterable`, which passes `none`, so the
        // `tools is iterable and tools | length > 0` guard aborts every request without
        // tools, as `hf_differential` pins. Only the fast path registers jinja2's test;
        // its tool-less ids are compared in dispatch mode.
        let refuses_toolless_chat = *mode == 2
            && matches!(
                Family::detect(&case.name),
                Family::MimoV2 | Family::Nemotron35Lightning
            );

        // GLM's encoders, the fast path and Universal alike, fill in kwargs the
        // request leaves unset (`clear_thinking`), as MAX Serve does. A raw
        // AutoTokenizer renders the template's own default, so the oracle sets them too.
        let kwarg_defaults: serde_json::Map<String, serde_json::Value> =
            if Family::detect(&case.name) == Family::Glm5 {
                GLM_5_3
                    .defaults
                    .iter()
                    .map(|d| (d.key.to_owned(), serde_json::Value::Bool(d.value)))
                    .collect()
            } else {
                serde_json::Map::new()
            };

        // GLM-5.3's template has no off switch, so its encoders resolve the
        // client's reasoning flags into an effort rung before templating, as MAX
        // Serve does. The oracle renders the same resolved kwargs.
        let reasoning: Option<ReasoningSpec> =
            (Family::detect(&case.name) == Family::Glm5).then_some(GLM_5_3.reasoning);

        let mut text_mismatches = 0usize;
        let mut prompt_mismatches = 0usize;
        let mut chat_mismatches = 0usize;
        let mut decode_mismatches = 0usize;
        let mut decode_compared = 0usize;
        let mut text_compared = 0usize;
        let mut chat_compared = 0usize;
        let mut text_skipped = 0usize;
        let mut chat_skipped = 0usize;
        let mut chat_refused = 0usize;
        // Chat cases sit at the corpus tail, so .take(max_cases) would
        // skip them; filter+chain runs all chat + first N text.
        let is_chat = |e: &&serde_json::Value| {
            e.get("kind").and_then(serde_json::Value::as_str) == Some("chat")
        };
        let cases = corpus
            .iter()
            .filter(|e| !is_chat(e))
            .take(max_cases)
            .chain(corpus.iter().filter(is_chat));
        for entry in cases {
            match entry.get("kind").and_then(serde_json::Value::as_str) {
                Some("text") => {
                    let text = entry
                        .get("text")
                        .and_then(serde_json::Value::as_str)
                        .expect("text corpus entry has text");
                    // Skip (don't abort) a case the oracle refuses, so
                    // one HF-raising input doesn't fail the whole run.
                    // The skip is counted so a run that compares nothing
                    // can't masquerade as a pass (see the floor below).
                    let Some(want) =
                        oracle.encode_maybe(serde_json::json!({"kind":"text","text":text}))
                    else {
                        text_skipped += 1;
                        continue;
                    };
                    text_compared += 1;
                    let prompt = oracle
                        .encode_maybe(serde_json::json!({"kind":"prompt","text":text}))
                        .expect("a text the oracle encodes also encodes as a prompt");
                    let got = encoder.encode_prompt(text).expect("prompt encodes");
                    if got != prompt {
                        prompt_mismatches += 1;
                        if prompt_mismatches <= 3 {
                            out.logs.push(format!(
                                "{} mode {} prompt mismatch {:?}\n got: {:?}\nwant: {:?}",
                                case.name,
                                mode,
                                truncate(text, 80),
                                got,
                                prompt
                            ));
                        }
                    }
                    let got = encoder.encode_text(text).expect("text encodes");
                    if got != want {
                        text_mismatches += 1;
                        if text_mismatches <= 3 {
                            out.logs.push(format!(
                                "{} mode {} text mismatch {:?}\n got: {:?}\nwant: {:?}",
                                case.name,
                                mode,
                                truncate(text, 80),
                                got,
                                want
                            ));
                        }
                        continue;
                    }
                    if decode_differs(&mut oracle, &encoder, &want, &mut decode_compared) {
                        decode_mismatches += 1;
                    }
                }
                Some("chat") => {
                    if !case.live_chat_parity {
                        chat_skipped += 1;
                        continue;
                    }
                    let messages = entry.get("messages").expect("chat messages");
                    let mut req = serde_json::json!({
                        "kind": "chat",
                        "messages": messages,
                        "add_generation_prompt": entry
                            .get("add_generation_prompt")
                            .and_then(serde_json::Value::as_bool)
                            .unwrap_or(false),
                        "normalize_tool_args": decodes_tool_args,
                    });
                    if let Some(tools) = entry.get("tools").filter(|v| !v.is_null()) {
                        req["tools"] = tools.clone();
                    }
                    if !kwarg_defaults.is_empty() {
                        req["kwarg_defaults"] = serde_json::Value::Object(kwarg_defaults.clone());
                    }
                    if let Some(kwargs) = entry.get("kwargs").filter(|v| !v.is_null()) {
                        req["kwargs"] = match (reasoning, kwargs.as_object()) {
                            (Some(spec), Some(map)) => resolved_kwargs(Some(spec), Some(map))
                                .map_or_else(|| kwargs.clone(), |m| m.into_owned().into()),
                            _ => kwargs.clone(),
                        };
                        if let Some(mapping) = normalize_reasoning {
                            req["normalize_reasoning"] = mapping.into();
                        }
                    }

                    let Some(want) = oracle.encode_maybe(req) else {
                        chat_skipped += 1;
                        continue;
                    };
                    chat_compared += 1;
                    let has_tools = entry.get("tools").is_some_and(|v| !v.is_null());
                    let got = match encode_chat(&mut encoder, entry) {
                        Ok(got) => got,
                        Err(TEMPLATE_REJECTED) if refuses_toolless_chat && !has_tools => {
                            chat_refused += 1;
                            continue;
                        }
                        Err(_) => {
                            chat_mismatches += 1;
                            continue;
                        }
                    };
                    if got != want {
                        chat_mismatches += 1;
                        if chat_mismatches <= 3 {
                            out.logs.push(format!(
                                "{} mode {} chat mismatch\n got: {:?}\nwant: {:?}",
                                case.name, mode, got, want
                            ));
                        }
                        continue;
                    }
                    if decode_differs(&mut oracle, &encoder, &want, &mut decode_compared) {
                        decode_mismatches += 1;
                    }
                }
                _ => {}
            }
        }

        out.ran += 1;
        let mode_label = if *mode == 2 {
            "forced-universal"
        } else {
            "dispatch"
        };
        out.logs.push(format!(
            "[{} {}] compared text={} chat={} decode={} | mismatches text={} prompt={} chat={} \
             decode={} | expected refusals chat={} | skipped text={} chat={} (text cap {})",
            case.name,
            mode_label,
            text_compared,
            chat_compared,
            decode_compared,
            text_mismatches,
            prompt_mismatches,
            chat_mismatches,
            decode_mismatches,
            chat_refused,
            text_skipped,
            chat_skipped,
            max_cases,
        ));
        // Floor: a model that ran must actually have compared text. Zero
        // means the oracle handed back no usable reference for any case,
        // so the green result below would be vacuous. (Chat has no floor:
        // base models legitimately compare zero chat cases.)
        assert!(
            text_compared == 0 || decode_compared > 0,
            "{} {mode_label}: compared {text_compared} texts but decoded none, so a \
             broken oracle decode would have read as a clean sweep",
            case.name,
        );
        if num_text_cases > 0 && max_cases > 0 && text_compared == 0 {
            out.summary.push(format!(
                "{} {}: 0 of {} text cases compared ({} skipped) — oracle returned no \
                 usable reference, parity NOT validated",
                case.name, mode_label, num_text_cases, text_skipped
            ));
        }
        if text_mismatches + prompt_mismatches + chat_mismatches + decode_mismatches > 0 {
            out.summary.push(format!(
                "{} {}: text={} prompt={} chat={} decode={}",
                case.name,
                mode_label,
                text_mismatches,
                prompt_mismatches,
                chat_mismatches,
                decode_mismatches
            ));
        }
    }

    out
}

fn new_encoder(model: &str, mode: i32) -> Option<FamilyTokenizer> {
    let mode = match mode {
        0 => BuildMode::Auto,
        1 => BuildMode::RequireOptimized,
        2 => BuildMode::ForceUniversal,
        _ => panic!("unknown parity construction mode {mode}"),
    };
    dispatch::for_model(model, Config::default(), mode).ok()
}

fn encode_chat(encoder: &mut FamilyTokenizer, entry: &serde_json::Value) -> Result<Vec<u32>, i32> {
    let messages = entry_to_raw_messages(entry).ok_or(2)?;
    let tools = entry
        .get("tools")
        .filter(|v| !v.is_null())
        .map(|v| v.as_array().ok_or(2))
        .transpose()?;
    let kwargs = entry
        .get("kwargs")
        .filter(|v| !v.is_null())
        .map(|v| v.as_object().ok_or(2))
        .transpose()?;
    let add_generation_prompt = entry
        .get("add_generation_prompt")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    encoder
        .encode_chat(
            &messages,
            tools.map(Vec::as_slice),
            add_generation_prompt,
            kwargs,
        )
        .map(<[u32]>::to_vec)
}

fn entry_to_raw_messages(entry: &serde_json::Value) -> Option<Vec<RawMessage<'_>>> {
    raw::openai_messages(entry.get("messages")?.as_array()?).ok()
}

fn decode_differs(
    oracle: &mut Oracle,
    encoder: &FamilyTokenizer,
    ids: &[u32],
    compared: &mut usize,
) -> bool {
    for skip in [true, false] {
        let Some(want) = oracle.decode(ids, skip) else {
            continue;
        };
        *compared += 1;
        let got = incremental_decode(encoder, ids, skip);
        // Byte-exact: a lossy render of `got` could mask corrupt bytes
        // that coincidentally map to HF's U+FFFD.
        if got.as_slice() != want.as_bytes() {
            eprintln!(
                "decode mismatch skip={skip}\n got: {:?}\nwant: {:?}",
                String::from_utf8_lossy(&got),
                want
            );
            return true;
        }
        // The whole-sequence entry point hardcodes skip_special_tokens=true.
        if skip {
            let whole = encoder
                .decode_raw(ids)
                .expect("whole-sequence decode succeeds");
            if whole.as_slice() != want.as_bytes() {
                eprintln!(
                    "whole-sequence decode mismatch\n got: {:?}\nwant: {:?}",
                    String::from_utf8_lossy(&whole),
                    want
                );
                return true;
            }
        }
    }
    false
}

fn incremental_decode(
    encoder: &FamilyTokenizer,
    ids: &[u32],
    skip_special_tokens: bool,
) -> Vec<u8> {
    let mut decoder = IncrementalDecoder::new(&[], skip_special_tokens);
    let mut out = Vec::new();
    for &id in ids {
        out.extend_from_slice(decoder.step(encoder, id).as_bytes());
    }
    out.extend_from_slice(decoder.finish(encoder).as_bytes());
    out
}

/// Qwen reads `enable_thinking`; the generic `thinking` kwarg is a no-op.
#[test]
fn qwen38_flash_enable_thinking_reaches_the_template() {
    const REPO: &str = "Qwen/Qwen3.8-Flash-Next";
    for f in ["tokenizer.json", "tokenizer_config.json"] {
        if tokenizer_models::universal::cached_file(REPO, f).is_none() {
            eprintln!("skipping: {REPO} has no cached {f}");
            return;
        }
    }

    let path = tokenizer_testdata::model_goldens_path("qwen38_flash_edge_goldens.json");
    let goldens: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&path).expect("Flash-Next goldens are checked in"),
    )
    .expect("valid goldens json");
    let case = |name: &str| -> serde_json::Value {
        goldens["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .find(|c| c["name"] == name)
            .unwrap_or_else(|| panic!("golden {name:?} is missing; regenerate the goldens"))
            .clone()
    };
    let expected = |c: &serde_json::Value| -> Vec<u32> {
        c["ref_ids"]
            .as_array()
            .expect("ref_ids")
            .iter()
            .map(|v| v.as_u64().expect("id") as u32)
            .collect()
    };

    let Some(mut encoder) = new_encoder(REPO, 0) else {
        eprintln!("skipping: {REPO} encoder did not construct");
        return;
    };

    let mut ids = |name: &str| -> Vec<u32> {
        let c = case(name);
        let got = encode_chat(&mut encoder, &c).unwrap_or_else(|code| {
            panic!("golden {name:?} failed to encode through the native API: {code}")
        });
        assert_eq!(
            got,
            expected(&c),
            "golden {name:?} diverged from the reference through the native API",
        );
        got
    };

    // Both states reach the template and both match the reference.
    let on = ids("chat_thinking_true");
    let off = ids("chat_thinking_false");
    assert_ne!(
        on, off,
        "enable_thinking did not reach the template: the request lost it",
    );

    // And the trap: `thinking` alone cannot turn reasoning off. Both spellings
    // of it render the thinking-ON prompt, so a path forwarding only `thinking`
    // is silently ignored rather than obeyed.
    let noop_true = ids("chat_kwarg_thinking_true_is_a_noop");
    let noop_false = ids("chat_kwarg_thinking_false_is_a_noop");
    assert_eq!(noop_true, on, "`thinking: true` must match the default");
    assert_eq!(
        noop_false, on,
        "`thinking: false` is not a synonym for `enable_thinking: false`; \
         a caller that forwards only `thinking` cannot turn reasoning off",
    );
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max).collect();
    out.push_str("...");
    out
}

#[test]
fn v41_native_api_uses_v41_ids_numeric_effort_and_invalid_request() {
    for model in [
        "nvidia/DeepSeek-V4.1-Flash-NVFP4",
        "deepseek-ai/DeepSeek-V4.1-Flash",
    ] {
        let mut encoder = dispatch::for_model(
            model,
            Config {
                cache_memory_limit: 0,
                ..Config::default()
            },
            BuildMode::RequireOptimized,
        )
        .expect("V4.1 builds");
        assert!(!encoder.decodes_tool_arguments());
        assert_eq!(encoder.family_name(), "deepseek-v4.1");
        let request = serde_json::json!({"messages":[{"role":"user","content":"Hi"}],"add_generation_prompt":true,"kwargs":{"reasoning_effort":50}});
        let ids = encode_chat(&mut encoder, &request).unwrap();
        assert!(ids.ends_with(&[128804, 128821]));
        assert_eq!(
            encoder.encode_text("<think></think>｜DSML｜").unwrap(),
            vec![128821, 128822, 128825]
        );
        let request = serde_json::json!({"messages":[{"role":"user","content":"Hi"}],"add_generation_prompt":true,"kwargs":{"reasoning_effort":true}});
        assert_eq!(encode_chat(&mut encoder, &request), Err(TEMPLATE_REJECTED));
    }
}
