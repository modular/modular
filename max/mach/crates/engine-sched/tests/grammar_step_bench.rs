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
//! Microbenchmark: the per-decode-step cost of grammar enforcement, over a real
//! 262k-token Gemma 4 vocabulary and a real xgrammar-compiled JSON schema.
//!
//! The mask refill and the token feed are serial with the GPU step, so
//! microseconds here are microseconds of TPOT. Measured: where a row-step's time
//! goes phase by phase, and inline compute against the [`rayon`] fan-out with a
//! sleep standing in for the GPU step, sweeping the batch sizes the engine sees.
//!
//! Run with: `cargo test --release -p engine-sched --test it
//!           -- grammar_step_bench:: --nocapture`
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::items_after_statements
)]

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use engine_sched::{
    GrammarCache,
    formatspec_vocab::load_vocab,
    scheduler::{build_grammar_mask_pool, fan_out},
};
use formatspec::{
    ConstraintRequest, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice, spec_from_json,
    specs::MINIMAX_M3, testing::plan_holding_schemas,
};
use formatspec_engine::{
    Gate, GrammarBackend, GrammarPayload, GrammarRuntime, MatcherSession, StructuralTag, TokenId,
    TokenMask, VocabInfo, XGRAMMAR_SCHEMA_VERSION,
};
use formatspec_xgrammar::XgrammarBackend;
use rayon::ThreadPool;
use serde_json::json;

/// The model whose vocabulary is measured. A name, not a path: `load_vocab`
/// resolves the table from the tokenizer crate and reads no weights.
const MODEL: &str = "google/gemma-4-12B-it";

/// Gemma 4's end-of-turn id, so the walk can avoid terminating the grammar.
const EOS: u32 = 106;

/// Stands in for the GPU step between two `construct_batch` calls. Without it a
/// pool is measured warm, which the engine's never is.
const STEP: Duration = Duration::from_millis(13);

/// The vocabulary, a backend over it, and a runtime holding that backend, with
/// the two once-per-process costs printed on the way through.
fn runtime() -> (VocabInfo, Arc<dyn GrammarBackend>, GrammarRuntime) {
    let t = Instant::now();
    let vocab = load_vocab(MODEL, None, &[EOS]).expect("gemma 4 has a maskable vocabulary");
    println!(
        "load_vocab      {:>8.1} ms  ({} tokens)",
        t.elapsed().as_secs_f64() * 1e3,
        vocab.vocab_size.get()
    );

    let t = Instant::now();
    let backend: Arc<dyn GrammarBackend> =
        Arc::new(XgrammarBackend::try_new(&vocab).expect("the vocab builds a backend"));
    println!(
        "backend build   {:>8.1} ms  (once per process)",
        t.elapsed().as_secs_f64() * 1e3
    );

    let runtime = GrammarRuntime::new(Arc::clone(&backend));
    (vocab, backend, runtime)
}

/// The shape `engine-benchmark --grammar` defaults to: a small object with one
/// free string and one integer.
fn schema_payload() -> GrammarPayload {
    payload_for(&json!({
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
    }))
}

/// The schema shapes worth separating: a short object spends most steps in
/// structural states with small legal sets, a long free string spends them inside
/// one permissive state with a length counter running, and the two differ enough
/// in cost that one number hides the interesting one.
fn schema_shapes() -> Vec<(&'static str, GrammarPayload)> {
    vec![
        ("short object", schema_payload()),
        (
            "long string ",
            payload_for(&json!({
                "type": "object",
                "properties": {"text": {"type": "string", "minLength": 2000}},
                "required": ["text"],
            })),
        ),
        (
            "short minLen",
            payload_for(&json!({
                "type": "object",
                "properties": {"text": {"type": "string", "minLength": 40}},
                "required": ["text"],
            })),
        ),
        ("wide object ", wide_object_schema()),
    ]
}

/// A schema the size of a production tool-calling grammar: 30+ properties,
/// nested objects, arrays of objects with enums, and an anyOf of two argument
/// shapes. Per-row mask cost is what separates it from `schema_payload` — the
/// fan-out rule keys on row count, not on schema cost, so this is the shape
/// that has to pay for the pool.
fn heavy_tool_schema() -> GrammarPayload {
    let mut properties = serde_json::Map::new();
    let mut required = Vec::new();
    for i in 0..16 {
        let name = format!("arg_{i:02}");
        properties.insert(name.clone(), json!({"type": "string"}));
        required.push(name);
    }
    for i in 0..6 {
        let name = format!("count_{i:02}");
        properties.insert(name.clone(), json!({"type": "integer"}));
        required.push(name);
    }
    for (name, values) in [
        ("tone", ["neutral", "formal", "concise"]),
        ("verbosity", ["quiet", "normal", "detailed"]),
        ("locale", ["en-US", "en-GB", "de-DE"]),
        ("urgency", ["low", "medium", "high"]),
    ] {
        properties.insert(name.to_string(), json!({"type": "string", "enum": values}));
        required.push(name.to_string());
    }
    properties.insert(
        "options".to_string(),
        json!({
            "type": "object",
            "properties": {
                "debug": {"type": "string", "enum": ["off", "on"]},
                "retries": {"type": "integer"},
                "path": {"type": "string"},
            },
            "required": ["debug", "retries", "path"],
        }),
    );
    properties.insert(
        "steps".to_string(),
        json!({
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["open", "read", "write", "close"]},
                    "target": {"type": "string"},
                },
                "required": ["action", "target"],
            },
        }),
    );
    properties.insert(
        "checks".to_string(),
        json!({
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["syntax", "semantic", "timeout"]},
                    "ok": {"type": "boolean"},
                    "message": {"type": "string"},
                },
                "required": ["kind", "ok", "message"],
            },
        }),
    );
    properties.insert(
        "when".to_string(),
        json!({
            "anyOf": [
                {
                    "type": "object",
                    "properties": {"after_step": {"type": "string"}},
                    "required": ["after_step"],
                },
                {
                    "type": "object",
                    "properties": {"every_n_tokens": {"type": "integer"}},
                    "required": ["every_n_tokens"],
                },
            ],
        }),
    );
    required.extend(
        ["options", "steps", "checks", "when"]
            .iter()
            .map(|&s| s.to_string()),
    );
    payload_for(&json!({
        "type": "object",
        "properties": properties,
        "required": required,
    }))
}

/// A schema that takes many tokens to satisfy without asking the grammar to
/// count anything: sixteen required string fields. `minLength` is the shape to
/// avoid when measuring — see `matcher_cost_against_answer_length`.
fn wide_object_schema() -> GrammarPayload {
    let names: Vec<String> = (0..16).map(|i| format!("field_{i:02}")).collect();
    let properties: serde_json::Map<String, serde_json::Value> = names
        .iter()
        .map(|n| (n.clone(), json!({"type": "string"})))
        .collect();
    payload_for(&json!({
        "type": "object",
        "properties": properties,
        "required": names,
    }))
}

fn payload_for(json_schema: &serde_json::Value) -> GrammarPayload {
    let document = json!({
        "type": "structural_tag",
        "format": {
            "type": "json_schema",
            "json_schema": json_schema,
            "any_whitespace": false,
            "separators": [",", ":"],
        },
    });
    GrammarPayload::Xgrammar {
        schema_version: XGRAMMAR_SCHEMA_VERSION,
        tag: StructuralTag::from_value(&document),
        gate: Gate::default(),
    }
}

/// Pick an allowed non-EOS token, salted so concurrent sessions walk different
/// paths rather than collapsing onto one grammar state. This stands in for the
/// model, so callers keep it out of their timers.
fn choose(mask: &TokenMask, salt: usize) -> Option<TokenId> {
    choose_except(mask, salt, EOS)
}

/// [`choose`] for a vocabulary whose end-of-turn id is `eos`.
fn choose_except(mask: &TokenMask, salt: usize, eos: u32) -> Option<TokenId> {
    let words = mask.words();
    let start = salt % words.len();
    for offset in 0..words.len() {
        let w = (start + offset) % words.len();
        let word = words[w];
        if word == 0 {
            continue;
        }
        for bit in 0..32_u32 {
            if (word >> bit) & 1 == 1 {
                let id = (w as u32) * 32 + bit;
                if id != eos && id < mask.vocab_size().get() {
                    return Some(TokenId(id));
                }
            }
        }
    }
    None
}

/// What one row-step costs, split by phase. Each phase carries its own count of
/// row-steps: a dead row skips the copies and a row whose only legal token is EOS
/// skips the accept, so one shared denominator would divide by the wrong number.
#[derive(Default)]
struct Phases {
    /// xgrammar's `FillNextTokenBitmask`.
    fill: Duration,
    /// The dead-state scan `compute_mask_for` runs after filling.
    any_allowed: Duration,
    /// Row-steps that ran the fill and the scan, which is all of them.
    filled: usize,
    /// The packed-words copy handed to the batch row.
    to_vec: Duration,
    /// The sampler mirroring that row into its H2D staging buffer.
    host_copy: Duration,
    /// Row-steps whose mask was live, so the two copies ran.
    copied: usize,
    /// Feeding the sampled token back — `advance`, serial per batch.
    accept: Duration,
    /// Row-steps that fed a token back.
    accepted: usize,
}

fn walk(sessions: &mut [MatcherSession], steps: usize, packed_vocab: usize) -> Phases {
    let mut host = vec![!0_u32; sessions.len() * packed_vocab];
    let mut p = Phases::default();

    for step in 0..steps {
        for (row, session) in sessions.iter_mut().enumerate() {
            let t = Instant::now();
            session.fill();
            p.fill += t.elapsed();

            let t = Instant::now();
            let alive = session.mask().any_allowed();
            p.any_allowed += t.elapsed();
            p.filled += 1;
            if !alive {
                continue;
            }

            let t = Instant::now();
            let words = session.mask().words().to_vec();
            p.to_vec += t.elapsed();

            let t = Instant::now();
            let dst = &mut host[row * packed_vocab..(row + 1) * packed_vocab];
            let n = words.len().min(packed_vocab);
            dst[..n].copy_from_slice(&words[..n]);
            dst[n..].fill(0);
            p.host_copy += t.elapsed();
            p.copied += 1;

            let Some(tok) = choose(session.mask(), step * 7 + row * 31) else {
                continue;
            };

            let t = Instant::now();
            let taken = session.try_consume_tokens(&[tok]);
            p.accept += t.elapsed();
            assert_eq!(taken, 1, "the walk only offers a token the mask allows");
            p.accepted += 1;
        }
    }
    p
}

#[derive(Clone, Copy)]
enum Fill<'a> {
    /// One `fill` per row on the calling thread.
    Inline,
    /// The fan-out the scheduler reaches for from two rows on: the calling
    /// thread takes one row via `fan_out` while the pool's workers wake.
    FanOut(&'a ThreadPool),
}

/// One batch-step of `apply_grammar_masks`: the mask walks, then the serial
/// `advance`.
fn batch_step(fill: Fill<'_>, sessions: &mut [MatcherSession], steps: usize) -> Duration {
    let one = |session: &mut MatcherSession| {
        session.fill();
        session
            .mask()
            .any_allowed()
            .then(|| session.mask().words().to_vec())
    };

    let mut total = Duration::ZERO;
    for step in 0..steps {
        std::thread::sleep(STEP);

        let t = Instant::now();
        let masks: Vec<Option<Vec<u32>>> = match fill {
            // A single row stays inline, the scheduler's rule for the same
            // reason: waking the pool costs more than one row of work.
            Fill::FanOut(pool) if sessions.len() >= 2 => fan_out(pool, sessions, one),
            Fill::FanOut(_) | Fill::Inline => sessions.iter_mut().map(one).collect(),
        };
        total += t.elapsed();

        let picks: Vec<Option<TokenId>> = sessions
            .iter()
            .enumerate()
            .map(|(row, s)| {
                masks[row]
                    .as_ref()
                    .and_then(|_| choose(s.mask(), step * 7 + row * 31))
            })
            .collect();

        let t = Instant::now();
        let taken: usize = sessions
            .iter_mut()
            .zip(&picks)
            .filter_map(|(session, pick)| pick.map(|tok| session.try_consume_tokens(&[tok])))
            .sum();
        total += t.elapsed();
        assert_eq!(
            taken,
            picks.iter().flatten().count(),
            "the sweep only offers tokens the masks allow"
        );
    }
    total
}

#[test]
#[ignore = "sleeps 13 ms per step through the fan-out sweep"]
fn per_step_grammar_cost_over_a_real_vocabulary() {
    let (vocab, backend, mut runtime) = runtime();
    let packed_vocab = vocab.vocab_size.mask_words();
    let payload = schema_payload();

    let t = Instant::now();
    drop(runtime.admit(&payload).expect("the schema compiles"));
    println!(
        "first compile   {:>8.1} ms  (cold; cached after)",
        t.elapsed().as_secs_f64() * 1e3
    );

    let t = Instant::now();
    drop(runtime.admit(&payload).expect("admits"));
    println!(
        "cached admit    {:>8.1} us  (per constrained request)\n",
        t.elapsed().as_secs_f64() * 1e6
    );

    for (label, shape) in schema_shapes() {
        let mut sessions: Vec<MatcherSession> = (0..8)
            .map(|_| runtime.admit(&shape).expect("admits"))
            .collect();
        walk(&mut sessions, 8, packed_vocab); // warm the adaptive-mask cache
        let p = walk(&mut sessions, 64, packed_vocab);
        let us = |d: Duration, n: usize| d.as_secs_f64() * 1e6 / n.max(1) as f64;
        let (fill, any_allowed) = (us(p.fill, p.filled), us(p.any_allowed, p.filled));
        let (to_vec, host_copy) = (us(p.to_vec, p.copied), us(p.host_copy, p.copied));
        let accept = us(p.accept, p.accepted);
        println!(
            "{label} per row-step: fill {fill:6.2}  any_allowed {any_allowed:.2}  \
             to_vec {to_vec:.2}  host_copy {host_copy:.2}  accept {accept:6.2}  = {:6.2} us",
            fill + any_allowed + to_vec + host_copy + accept,
        );
    }
    println!();

    // The inline-vs-fan-out sweep by batch size.
    let cache = GrammarCache::new(backend, 8);
    let pool = build_grammar_mask_pool(Some(&cache)).expect("the engine's pool builds");
    println!("pool threads: {}", pool.current_num_threads());
    for rows in [1_usize, 4, 16, 32, 64, 128] {
        const STEPS: usize = 24;
        let mut measure = |how: Fill<'_>| {
            let mut warm: Vec<MatcherSession> = (0..rows)
                .map(|_| runtime.admit(&payload).expect("admits"))
                .collect();
            batch_step(how, &mut warm, 2);
            let mut sessions: Vec<MatcherSession> = (0..rows)
                .map(|_| runtime.admit(&payload).expect("admits"))
                .collect();
            batch_step(how, &mut sessions, STEPS).as_secs_f64() * 1e6 / STEPS as f64
        };
        let inline = measure(Fill::Inline);
        let fanned = measure(Fill::FanOut(&pool));
        println!(
            "rows={rows:<4} inline {inline:9.2} us   fan-out {fanned:9.2} us   \
             fan-out is {:.2}x {}",
            if fanned > inline {
                fanned / inline
            } else {
                inline / fanned
            },
            if fanned > inline { "SLOWER" } else { "faster" },
        );
    }
}

/// One row's spec-window walk: `k + 1` fills over a fork of the session, the
/// work item `compute_spec_bitmasks` submits to the pool. Drafts are kept legal
/// — each position feeds a token its own mask allows — so every row does its
/// full `k + 1` fills, the max-work case. Returns the mask words written, so a
/// release build cannot elide the copies.
fn spec_row(session: &mut MatcherSession, k: usize, salt: usize) -> usize {
    let mut fork = session.fork().expect("the backend forks");
    let mut words = 0;
    for position in 0..=k {
        fork.fill();
        if !fork.mask().any_allowed() {
            break;
        }
        words += fork.mask().words().len();
        if position < k {
            let Some(tok) = choose(fork.mask(), salt + position) else {
                break;
            };
            if fork.try_consume_tokens(&[tok]) != 1 {
                break;
            }
        }
    }
    words
}

/// Inline against the fan-out wall time per batch size, at k = 3, over the
/// schemas the engine actually serves: a two-field object and a schema the size
/// of a production tool-calling grammar. Only the mask walks are timed — the
/// serial token feed is identical in both modes and runs outside the clock. A
/// single row is inline by rule, so its fan-out number is the serial one.
#[test]
#[ignore = "sleeps 13 ms per step through the sweep"]
fn fan_out_wall_time_by_batch_size() {
    let (_, backend, mut runtime) = runtime();
    const K: usize = 3;
    const STEPS: usize = 12;
    /// Untimed tokens each row is advanced before the clock starts, so the
    /// walks measure mid-document states, not the forced opening.
    const PRE_WALK: usize = 120;
    let cache = GrammarCache::new(Arc::clone(&backend), 8);
    let pool = build_grammar_mask_pool(Some(&cache)).expect("the engine's pool builds");
    println!("pool threads: {}", pool.current_num_threads());

    for (label, payload) in [("simple", schema_payload()), ("heavy", heavy_tool_schema())] {
        println!("\n{label} schema, k = {K}: serial vs fan-out per step (mask walks)");
        for rows in [1_usize, 4, 11, 20] {
            // Salt travels with the row so concurrent sessions walk different
            // grammar states instead of collapsing onto one.
            let mut step_batch = |fanned: bool| -> (f64, usize) {
                let mut sessions: Vec<(usize, MatcherSession)> = (0..rows)
                    .map(|i| (i * 31, runtime.admit(&payload).expect("admits")))
                    .collect();
                let walk = |salt: usize, step: usize| {
                    move |(row_salt, session): &mut (usize, MatcherSession)| {
                        spec_row(session, K, salt + *row_salt + step * 7)
                    }
                };
                // Warm the adaptive-mask cache so the clock sees steady state.
                if rows >= 2 {
                    let _: Vec<usize> = fan_out(&pool, &mut sessions, walk(0, 99));
                } else {
                    for (salt, session) in &mut sessions {
                        let _ = spec_row(session, K, *salt + 693);
                    }
                }
                // Pre-walk deep into the document: production rows spend most
                // steps mid-document, where the structural states are bigger
                // than the forced opening the first tokens walk through.
                for (salt, session) in &mut sessions {
                    for _ in 0..PRE_WALK {
                        session.fill();
                        match choose(session.mask(), *salt + 511) {
                            Some(tok) if session.try_consume_tokens(&[tok]) == 1 => {}
                            _ => break,
                        }
                    }
                }
                let mut total = Duration::ZERO;
                let mut words = 0_usize;
                for step in 0..STEPS {
                    std::thread::sleep(STEP);
                    let t = Instant::now();
                    words += if fanned && rows >= 2 {
                        fan_out(&pool, &mut sessions, walk(1, step))
                            .into_iter()
                            .sum::<usize>()
                    } else {
                        sessions
                            .iter_mut()
                            .map(|(salt, session)| spec_row(session, K, 1 + *salt + step * 7))
                            .sum()
                    };
                    total += t.elapsed();
                    // The serial feed, identical in both modes: fill, then
                    // advance by one allowed token, re-admitting a completed
                    // row so every step measures live work.
                    for (salt, session) in &mut sessions {
                        session.fill();
                        match choose(session.mask(), 1 + *salt + step * 7) {
                            Some(tok) => {
                                assert_eq!(session.try_consume_tokens(&[tok]), 1);
                            }
                            None => {
                                *session = runtime.admit(&payload).expect("re-admits");
                            }
                        }
                    }
                }
                (total.as_secs_f64() * 1e6 / STEPS as f64, words)
            };
            let (serial, serial_words) = step_batch(false);
            let (fanned, fanned_words) = step_batch(true);
            assert!(serial_words > 0, "the sweep must walk real masks");
            assert_eq!(
                serial_words, fanned_words,
                "the fan-out must produce the same masks as the serial walk"
            );
            if rows < 2 {
                println!(
                    "rows={rows:<4} serial {serial:9.2} us   fan-out     inline \u{2014} a single row stays on the scheduler thread"
                );
            } else {
                println!(
                    "rows={rows:<4} serial {serial:9.2} us   fan-out {fanned:9.2} us   \u{2014} fan-out is {:.2}x {}",
                    if fanned > serial {
                        fanned / serial
                    } else {
                        serial / fanned
                    },
                    if fanned > serial { "SLOWER" } else { "faster" },
                );
            }
        }
    }
}

/// A tool-calling grammar of `tools` alternatives, each a named function with
/// thirty typed arguments. The knob that sweeps the compiled grammar from a
/// small schema's size toward a production tool schema's.
fn tool_union_schema(tools: usize) -> GrammarPayload {
    let alternatives: Vec<serde_json::Value> = (0..tools)
        .map(|t| {
            let mut args = serde_json::Map::new();
            for i in 0..30 {
                let shape = match i % 3 {
                    0 => json!({"type": "integer"}),
                    1 => json!({"type": "string"}),
                    _ => json!({"type": "string", "enum": ["alpha", "beta", "gamma"]}),
                };
                args.insert(format!("p{i:02}"), shape);
            }
            let required: Vec<String> = args.keys().cloned().collect();
            json!({
                "type": "object",
                "properties": {
                    "name": {"const": format!("tool_{t:03}")},
                    "arguments": {
                        "type": "object",
                        "properties": args,
                        "required": required,
                    },
                },
                "required": ["name", "arguments"],
            })
        })
        .collect();
    payload_for(&json!({"anyOf": alternatives}))
}

/// Mean and p99 of `samples`, in microseconds.
fn mean_p99_us(samples: &mut [Duration]) -> (f64, f64) {
    samples.sort_unstable();
    let mean = samples.iter().map(Duration::as_secs_f64).sum::<f64>() / samples.len() as f64;
    let p99 = samples[(samples.len() * 99 / 100).min(samples.len() - 1)];
    (mean * 1e6, p99.as_secs_f64() * 1e6)
}

/// What one `MatcherSession::fork` costs, against how far the matcher has
/// advanced. The spec-window walk forks a row once inline and once per position
/// when split, and a production slow-mask log put 16.6 of a 19.2 ms walk in the
/// fork on a 2.3 MB grammar, so the fork is timed alone, against a fill from the
/// same state: the ratio `SPLIT_WINDOW_FILL` assumes (a fork under half a fill).
///
/// Each depth row advances the live session by allowed tokens first, since the
/// state a fork copies can grow with the matcher's position. A grammar that
/// completes before a depth ends that shape's rows. Fills repeat at one state,
/// so they read warmer than a walk over fresh states; compare forks across
/// rows, not against production.
fn fork_table(label: &str, session: &mut MatcherSession, eos: u32) {
    const REPS: usize = 200;
    const DEPTHS: [usize; 9] = [0, 20, 70, 200, 500, 1000, 4000, 16000, 100_000];
    println!(
        "\n{label}: compiled grammar {:.1} MiB",
        session.memory_bytes() as f64 / (1024.0 * 1024.0)
    );
    println!(
        "{:>6}  {:>20}  {:>20}  {:>20}  {:>20}  {:>9}",
        "depth",
        "fork us mean/p99",
        "drop us mean/p99",
        "fork-of-fork us",
        "fill us mean/p99",
        "fork/fill"
    );
    let mut at = 0;
    for depth in DEPTHS {
        while at < depth {
            session.fill();
            match choose_except(session.mask(), at * 13 + 7, eos) {
                Some(tok) if session.try_consume_tokens(&[tok]) == 1 => at += 1,
                _ => {
                    println!("{depth:>6}  the grammar completes after {at} tokens");
                    return;
                }
            }
        }
        // Untimed: the first forks and fills allocate lazily.
        for _ in 0..8 {
            drop(std::hint::black_box(session.fork()));
            session.fill();
        }
        let mut forks = Vec::with_capacity(REPS);
        let mut drops = Vec::with_capacity(REPS);
        let mut nested = Vec::with_capacity(REPS);
        let mut fills = Vec::with_capacity(REPS);
        for _ in 0..REPS {
            let t = Instant::now();
            let mut fork = session.fork().expect("the backend forks");
            forks.push(t.elapsed());
            let t = Instant::now();
            let grandchild = std::hint::black_box(fork.fork());
            nested.push(t.elapsed());
            drop(grandchild);
            let t = Instant::now();
            drop(fork);
            drops.push(t.elapsed());
            let t = Instant::now();
            session.fill();
            fills.push(t.elapsed());
        }
        let (fork_mean, fork_p99) = mean_p99_us(&mut forks);
        let (drop_mean, drop_p99) = mean_p99_us(&mut drops);
        let (nested_mean, nested_p99) = mean_p99_us(&mut nested);
        let (fill_mean, fill_p99) = mean_p99_us(&mut fills);
        println!(
            "{depth:>6}  {fork_mean:>9.1} / {fork_p99:<8.1}  {drop_mean:>9.1} / {drop_p99:<8.1}  {nested_mean:>9.1} / {nested_p99:<8.1}  {fill_mean:>9.1} / {fill_p99:<8.1}  {:>8.2}x",
            fork_mean / fill_mean
        );
    }
}

/// The fork on the JSON-schema shapes over the Gemma 4 vocabulary. These forks
/// are microseconds, three orders under the production slow-mask log, so this
/// arm bounds what a small schema costs; the M3.1 tool grammar below is the
/// one that matches production.
///
/// Run with: `cargo test --release -p engine-sched --test it
///           grammar_step_bench::fork_cost -- --ignored --nocapture`
#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn fork_cost_by_grammar_size_and_depth() {
    let (_, _, mut runtime) = runtime();
    let shapes = [
        ("short object", schema_payload()),
        ("heavy tool", heavy_tool_schema()),
        ("tool union x8", tool_union_schema(8)),
    ];
    for (label, payload) in &shapes {
        let mut session = runtime.admit(payload).expect("the schema compiles");
        fork_table(label, &mut session, EOS);
    }
}

/// MiniMax-M3.1's end-of-turn token.
const MINIMAX_EOS: u32 = 200_020;

/// `count` tools of `props` string-or-integer arguments each, planned through
/// the shipped `minimax_m3` spec into the XML tool-call grammar M3.1 serves,
/// with the entry gate the plan carries.
fn minimax_tool_payload(count: usize, props: usize) -> GrammarPayload {
    let tools: Vec<serde_json::Value> = (0..count)
        .map(|tool| {
            let properties: serde_json::Map<String, serde_json::Value> = (0..props)
                .map(|prop| {
                    let schema = if prop % 2 == 0 {
                        json!({"type": "string", "description": format!("argument {prop}")})
                    } else {
                        json!({"type": "integer", "minimum": 0, "maximum": 10 + 97 * prop})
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
    let tools_json = serde_json::to_string(&tools).expect("serializes");
    let spec = spec_from_json(MINIMAX_M3).expect("the shipped minimax_m3 spec is valid");
    let request = ConstraintRequest {
        tools_json: &tools_json,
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

/// The fork on the MiniMax-M3.1 tool-call grammar over its own vocabulary, at
/// the tool counts that span a small agent to a production one. Compiling the
/// 80-tool set allocates about 2 GB, so it runs only with
/// `MACH_FORK_BENCH_TOOLS=80`; the default sweep stays small.
///
/// Run with: `cargo test --release -p engine-sched --test it
///           grammar_step_bench::fork_cost_on_minimax -- --ignored --nocapture`
#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn fork_cost_on_minimax_tool_grammar() {
    // The larger tool sets compile to more expressions than the patch's cap.
    // SAFETY: sound only when this ignored test runs alone, by name, as its
    // run line says: other tests in the `it` binary read the environment, and
    // the value stays set for any later compile in the process.
    // mach-test-layout: allow-process-state an ignored benchmark, run on its
    // own by name.
    unsafe { std::env::set_var("FORMATSPEC_XGRAMMAR_MAX_EXPRESSIONS", "1000000") };
    let vocab =
        load_vocab("MiniMaxAI/MiniMax-M3.1", None, &[MINIMAX_EOS]).expect("a minimax vocabulary");
    let backend: Arc<dyn GrammarBackend> =
        Arc::new(XgrammarBackend::try_new(&vocab).expect("the vocab builds a backend"));
    let mut runtime = GrammarRuntime::new(backend);
    let counts: Vec<usize> = std::env::var("MACH_FORK_BENCH_TOOLS").ok().map_or_else(
        || vec![4, 16],
        |s| {
            s.split(',')
                .map(|n| n.trim().parse().expect("a tool count"))
                .collect()
        },
    );
    for count in counts {
        let payload = minimax_tool_payload(count, 12);
        let t = Instant::now();
        let mut session = runtime.admit(&payload).expect("the tool set compiles");
        println!(
            "\n{count} tools: compile {:.0} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
        fork_table(&format!("minimax {count} tools"), &mut session, MINIMAX_EOS);
    }
}

/// Full inline k=7 windows, including mask copies and restoring the live state.
#[test]
#[ignore = "microbenchmark; run with --release --ignored --nocapture"]
fn rollback_window_cost_on_minimax_tool_grammar() {
    let vocab = load_vocab("MiniMaxAI/MiniMax-M3.1", None, &[MINIMAX_EOS]).expect("vocabulary");
    let backend: Arc<dyn GrammarBackend> =
        Arc::new(XgrammarBackend::try_new(&vocab).expect("backend"));
    let mut runtime = GrammarRuntime::new(backend);
    let mut session = runtime
        .admit(&minimax_tool_payload(4, 12))
        .expect("tool grammar");
    let mut at = 0;
    println!("depth | fork window mean/p99 us | rollback window mean/p99 us");
    for depth in [0, 4000, 16000, 100_000] {
        while at < depth {
            session.fill();
            let token = choose_except(session.mask(), at * 13 + 7, MINIMAX_EOS).expect("continues");
            assert_eq!(session.try_consume_tokens(&[token]), 1);
            at += 1;
        }
        let drafts = session
            .speculate(|walk| {
                (0..7)
                    .map(|i| {
                        walk.fill();
                        let token = choose_except(walk.mask(), (at + i) * 13 + 7, MINIMAX_EOS)
                            .expect("draft");
                        assert_eq!(walk.try_consume_tokens(&[token]), 1);
                        token
                    })
                    .collect::<Vec<_>>()
            })
            .expect("restores draft preparation");
        let window = |walk: &mut MatcherSession| {
            let mut masks = Vec::with_capacity(8);
            for i in 0..=7 {
                walk.fill();
                assert!(walk.error().is_none());
                masks.push(walk.mask().words().to_vec());
                if let Some(token) = drafts.get(i) {
                    assert_eq!(walk.try_consume_tokens(&[*token]), 1);
                }
            }
            masks
        };
        let mut before = Vec::new();
        let mut after = Vec::new();
        for repetition in 0..208 {
            let start = Instant::now();
            let old = {
                let mut fork = session.fork().expect("forks");
                window(&mut fork)
            };
            let old_time = start.elapsed();
            let start = Instant::now();
            let new = session.speculate(window).expect("restores window");
            let new_time = start.elapsed();
            assert_eq!(old, new);
            assert_eq!(session.consumed_tokens(), depth);
            if repetition >= 8 {
                before.push(old_time);
                after.push(new_time);
            }
            std::hint::black_box((old, new));
        }
        let (old_mean, old_p99) = mean_p99_us(&mut before);
        let (new_mean, new_p99) = mean_p99_us(&mut after);
        println!(
            "{depth:>6} | {old_mean:>9.1} / {old_p99:<9.1} | {new_mean:>9.1} / {new_p99:<9.1}"
        );
    }
}

/// Whether the matcher's per-token cost stays flat as an answer grows. If it
/// tracked the tokens already accepted, a long constrained answer would degrade
/// quadratically in its own length, which a short-answer benchmark never shows.
#[test]
fn matcher_cost_against_answer_length() {
    let (_, _, mut runtime) = runtime();

    const BUCKET: usize = 32;
    const BUCKETS: usize = 8;
    for (label, shape) in schema_shapes() {
        let mut session = runtime.admit(&shape).expect("admits");
        let mut fill = [Duration::ZERO; BUCKETS];
        let mut accept = [Duration::ZERO; BUCKETS];

        for step in 0..BUCKET * BUCKETS {
            let t = Instant::now();
            session.fill();
            fill[step / BUCKET] += t.elapsed();

            let Some(tok) = choose(session.mask(), step * 7) else {
                break;
            };
            let t = Instant::now();
            if session.try_consume_tokens(&[tok]) != 1 {
                break;
            }
            accept[step / BUCKET] += t.elapsed();
        }

        let us = |d: Duration| d.as_secs_f64() * 1e6 / BUCKET as f64;
        println!("{label} by answer length (tokens accepted so far):");
        for b in 0..BUCKETS {
            println!(
                "    {:>4}..{:<4} fill {:7.2} us   accept {:8.2} us",
                b * BUCKET,
                (b + 1) * BUCKET,
                us(fill[b]),
                us(accept[b]),
            );
        }
    }
}

/// What a new schema costs against one already in the cache. Only the first
/// request carrying a schema pays it, but a service whose callers each bring
/// their own tool set sees that constantly.
#[test]
fn what_a_first_request_pays_to_compile_its_schema() {
    let (_, _, mut runtime) = runtime();

    // Distinct schemas, so each is a real compile rather than a cache hit. The
    // first also carries whatever one-time work the backend defers to first use.
    for (label, properties) in [
        ("first schema     ", json!({"a": {"type": "string"}})),
        ("second, distinct ", json!({"b": {"type": "integer"}})),
        (
            "third, wider     ",
            json!({
                "c": {"type": "string"}, "d": {"type": "integer"},
                "e": {"type": "boolean"}, "f": {"type": "array", "items": {"type": "string"}},
            }),
        ),
    ] {
        let payload = payload_for(&json!({"type": "object", "properties": properties}));
        let t = Instant::now();
        drop(runtime.admit(&payload).expect("compiles"));
        let cold = t.elapsed();
        let t = Instant::now();
        drop(runtime.admit(&payload).expect("admits"));
        println!(
            "{label} cold {:8.1} ms   cached {:7.1} us",
            cold.as_secs_f64() * 1e3,
            t.elapsed().as_secs_f64() * 1e6,
        );
    }
}

/// How much of a constrained answer the grammar already knows. Forced *bytes* are
/// not forced *tokens*, which is the number this prints: over a real vocabulary
/// many tokenizations spell the same forced span, so the mask keeps offering a
/// choice and the step cannot be skipped.
#[test]
fn how_much_of_a_constrained_answer_is_forced() {
    let (vocab, _, mut runtime) = runtime();

    for answer in [
        r#"{"name":"Alice","age":30}"#,
        r#"{"name":"Zoltan Kodaly, composer","age":142}"#,
    ] {
        let mut session = runtime.admit(&schema_payload()).expect("admits");
        let target = answer.as_bytes();
        let (mut at, mut steps) = (0, 0);
        // Steps where the mask leaves the sampler no choice at all. These need no
        // re-tokenization to skip — the token is the one the sampler would pick.
        let (mut single, mut single_bytes) = (0, 0_usize);

        while at < target.len() {
            // Advance one token: the longest allowed token matching the answer
            // from here, which is what a constrained decode would emit.
            session.fill();
            let mask = session.mask();
            let best = (0..vocab.vocab_size.get())
                .map(TokenId)
                .filter(|&t| mask.is_allowed(t))
                .filter(|&t| {
                    let bytes = &vocab.encoded_vocab[t.index()];
                    !bytes.is_empty() && target[at..].starts_with(bytes.as_slice())
                })
                .max_by_key(|&t| vocab.encoded_vocab[t.index()].len());
            let Some(token) = best else {
                let allowed: Vec<String> = (0..vocab.vocab_size.get())
                    .map(TokenId)
                    .filter(|&t| mask.is_allowed(t))
                    .take(12)
                    .map(|t| {
                        format!(
                            "{t}={:?}",
                            String::from_utf8_lossy(&vocab.encoded_vocab[t.index()])
                        )
                    })
                    .collect();
                let total = (0..vocab.vocab_size.get())
                    .map(TokenId)
                    .filter(|&t| mask.is_allowed(t))
                    .count();
                panic!(
                    "no allowed token continues {answer:?} at byte {at} \
                     (remaining {:?}); {total} allowed, first: {allowed:?}",
                    String::from_utf8_lossy(&target[at..]),
                );
            };
            if (0..vocab.vocab_size.get())
                .map(TokenId)
                .filter(|&t| mask.is_allowed(t))
                .nth(1)
                .is_none()
            {
                single += 1;
                single_bytes += vocab.encoded_vocab[token.index()].len();
            }

            at += vocab.encoded_vocab[token.index()].len();
            assert_eq!(session.try_consume_tokens(&[token]), 1);
            steps += 1;
        }

        println!(
            "{answer}\n  {steps} decode steps for {} bytes\n    \
             single-token steps: {single} of {steps} ({single_bytes} bytes) — no ambiguity",
            target.len(),
        );
    }
}
