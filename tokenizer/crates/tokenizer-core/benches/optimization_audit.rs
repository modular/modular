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
//! Benchmark each optimization layer independently to measure its contribution.
//!
//! Toggles them one at a time and measures `encode_text_only` throughput on both
//! engines: Kimi K2 (backtracking, behind a [`tokenizer_core::scheme::Scheme`])
//! and Qwen 3.5+ (applicative, behind the generic regex), where most are not
//! wired up yet.
//!
//! Run: cd tokenizer/crates/tokenizer-core && cargo bench --bench optimization_audit

use bpe::{
    Workspace,
    applicative::MergeTuning,
    hash::Key,
    piece_cache::{PieceCache, Vocab},
    workspace::{CUT_ABOVE, NARROW_IDS, WIDE_IDS, WIDE_KEY},
};
use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use tokenizer_core::{
    EngineSpec, FAMILIES, FamilySpec, Tokenizer, kimi_k2, qwen35::qwen35, scheme::Isolate,
};
use tokenizer_testdata::deterministic_zipf_index;

fn load_text(name: &str) -> String {
    let path = tokenizer_testdata::agentic_dir().join(name);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

struct Config {
    name: &'static str,
    tokenizer: Tokenizer,
}

/// One subject per distinct tokenizer in [`FAMILIES`]: families sharing a vocab
/// are measured once, and a newly registered family needs no edit here.
fn subjects() -> Vec<(&'static FamilySpec, &'static Tokenizer)> {
    let mut seen: Vec<(u64, Option<tokenizer_core::scheme::Scheme>)> = Vec::new();
    FAMILIES
        .iter()
        .filter_map(|family| {
            let tok = family.load();
            let key = (tok.vocab_fingerprint(), family.scheme());
            (!seen.contains(&key)).then(|| {
                seen.push(key);
                (*family, tok)
            })
        })
        .collect()
}

fn scheme_subjects() -> Vec<(&'static FamilySpec, &'static Tokenizer)> {
    let mut subjects = subjects();
    subjects.retain(|(family, _)| family.scheme().is_some());
    subjects
}

/// The toggles that mean something for this family. The applicative engine has no
/// piece cache to drop, so its cache arms would measure the same thing twice.
fn configs_for(family: &FamilySpec, tok: &Tokenizer) -> Vec<Config> {
    let mut configs = make_configs(tok);
    if matches!(family.engine, EngineSpec::Applicative(_)) {
        configs.retain(|c| matches!(c.name, "all_on" | "no_fast_path" | "baseline"));
    }
    configs
}

/// Whether the pre-tokenizer hands the merge loop whole sentences of Han, a
/// regime the agentic corpus never reaches.
fn wants_han_workload(family: &FamilySpec) -> bool {
    family.scheme().is_some_and(|scheme| {
        !scheme.han_isolated
            && scheme.isolate == Isolate::None
            && matches!(family.engine, EngineSpec::Applicative(_))
    })
}

/// `(name, ASCII fast path, piece caching, parallel split)`; `all_on` ships.
const ARMS: [(&str, bool, bool, bool); 5] = [
    ("all_on", true, true, true),
    ("no_fast_path", false, true, true),
    ("no_cache", true, false, true),
    ("no_parallel", true, true, false),
    ("baseline", false, false, false),
];

fn make_configs(base: &Tokenizer) -> Vec<Config> {
    ARMS.iter()
        .map(|&(name, fast_path, caching, parallel)| {
            let mut tokenizer = base.clone();
            if !fast_path {
                tokenizer.pre.as_mut().unwrap().disable_ascii_fast_path();
            }
            if !caching {
                tokenizer.disable_caching();
            }
            if !parallel {
                tokenizer.pre.as_mut().unwrap().set_parallel_safe(false);
            }
            Config { name, tokenizer }
        })
        .collect()
}

const WORKLOADS: &[(&str, &str)] = &[
    ("15K", "agentic_15k.txt"),
    ("75K", "agentic_75k.txt"),
    ("175K", "agentic_175k.txt"),
];

/// Matches the smallest agentic workload so the two are comparable.
const HAN_BYTES: usize = 60 * 1024;

/// A Han workload built from the tokenizer's own vocabulary rows, because Qwen's
/// letter arm is `[\p{L}\p{M}]+` with no Han carve-out: a Chinese document arrives
/// as a few very long pre-tokens and the merge loop becomes the whole cost. The
/// corpus's only CJK document is `你好` x4000, which exercises one merge path.
/// The same shape as [`han_workload`], drawing rows by rank rather than uniformly.
///
/// Uniform draws over 53,426 rows leave 86% of sub-pieces distinct, so the piece
/// cache cannot help and the long-piece cut is measured at its worst. Prose is
/// Zipf, and a BPE vocabulary is roughly frequency-ordered (a lower id is an
/// earlier, more frequent merge), so sampling `rank = n^u` reproduces the
/// repetition the cut's second half depends on.
fn han_zipf_workload(tok: &Tokenizer) -> String {
    let rows = han_rows(tok);
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut out = String::with_capacity(HAN_BYTES + 64);
    let mut since_punct = 0;
    while out.len() < HAN_BYTES {
        out.push_str(rows[deterministic_zipf_index(&mut state, rows.len())]);
        since_punct += 1;
        if since_punct == 12 {
            out.push('\u{3002}');
            since_punct = 0;
        }
    }
    out
}

/// Every vocabulary row that is entirely CJK ideographs.
fn han_rows(tok: &Tokenizer) -> Vec<&str> {
    let rows: Vec<&str> = (0..tok.num_tokens() as u32)
        .filter_map(|id| std::str::from_utf8(tok.token_bytes(id)).ok())
        .filter(|row| {
            !row.is_empty() && row.chars().all(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))
        })
        .collect();
    assert!(
        rows.len() > 1000,
        "expected a Han-rich vocabulary, found {} rows",
        rows.len()
    );
    rows
}

fn han_workload(tok: &Tokenizer) -> String {
    let rows = han_rows(tok);

    // A fixed LCG, so the workload is the same text on every run and every host.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut out = String::with_capacity(HAN_BYTES + 64);
    let mut since_punct = 0;
    while out.len() < HAN_BYTES {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push_str(rows[(state >> 33) as usize % rows.len()]);
        since_punct += 1;
        if since_punct == 12 {
            out.push('\u{3002}');
            since_punct = 0;
        }
    }
    out
}

fn bench_encode(c: &mut Criterion) {
    for (family, tok) in scheme_subjects() {
        let configs = configs_for(family, tok);
        let extra = wants_han_workload(family).then(|| han_workload(tok));
        let mut group = c.benchmark_group(format!("encode/{}", family.name));
        group.sample_size(20);

        let workloads = WORKLOADS
            .iter()
            .map(|&(label, path)| (label.to_string(), load_text(path)))
            .chain(extra.map(|text| ("han60K".to_string(), text)));

        for (size_label, text) in workloads {
            for cfg in &configs {
                group.throughput(Throughput::Bytes(text.len() as u64));
                group.bench_with_input(
                    BenchmarkId::new(cfg.name, &size_label),
                    &text,
                    |b, text| {
                        b.iter(|| {
                            let tokens = cfg.tokenizer.encode_text_only(black_box(text.as_str()));
                            black_box(tokens.len());
                        });
                    },
                );
            }
        }
        group.finish();
    }
}

fn bench_pretokenize(c: &mut Criterion) {
    let mut group = c.benchmark_group("pretokenize");

    for (spec, tok) in scheme_subjects() {
        let family = spec.name;
        // Both arms of the SAME pretokenizer in one group. A laptop cannot resolve
        // a segmenter change across runs (an untouched control moved 30%); the
        // ratio within one run it can.
        let mut regex_only = tok.clone();
        regex_only.pre.as_mut().unwrap().disable_ascii_fast_path();
        for &(size_label, path) in WORKLOADS {
            let text = load_text(path);
            group.throughput(Throughput::Bytes(text.len() as u64));
            for (arm, tok) in [("regex", &regex_only), ("scheme", tok)] {
                let pre = tok.pre.as_ref().unwrap();
                group.bench_with_input(
                    BenchmarkId::new(format!("{family}/{arm}"), size_label),
                    &text,
                    |b, text| {
                        b.iter(|| {
                            let mut bytes = 0usize;
                            pre.for_each_piece(text, |p| bytes += p.len());
                            black_box(bytes);
                        });
                    },
                );
            }
        }
    }
    group.finish();
}

fn bench_bpe_only(c: &mut Criterion) {
    let mut group = c.benchmark_group("bpe_only");

    let text_175k = load_text("agentic_175k.txt");

    let han = han_workload(qwen35());

    // Feeding Kimi's pieces to Qwen would measure a workload neither engine sees.
    for (label, tok, text) in [
        ("kimi_k2", kimi_k2(), text_175k.as_str()),
        ("qwen35", qwen35(), text_175k.as_str()),
        ("qwen35/han", qwen35(), han.as_str()),
    ] {
        let pieces: Vec<&str> = tok.pre.as_ref().unwrap().split(text).collect();
        let total_bytes: usize = pieces.iter().map(|p| p.len()).sum();
        group.throughput(Throughput::Bytes(total_bytes as u64));
        group.bench_function(label, |b| {
            b.iter(|| {
                let mut tokens = Vec::new();
                for piece in &pieces {
                    tok.encode_piece_cached(piece, &mut tokens);
                }
                black_box(tokens.len());
            });
        });
    }

    // Kimi only: the applicative engine has no cache, so no uncached contrast.
    let tok = kimi_k2();
    let pieces: Vec<&str> = tok.pre.as_ref().unwrap().split(&text_175k).collect();
    group.throughput(Throughput::Bytes(
        pieces.iter().map(|p| p.len()).sum::<usize>() as u64,
    ));
    group.bench_function("kimi_k2/uncached", |b| {
        b.iter(|| {
            let mut total = 0usize;
            for piece in &pieces {
                let tokens = tok
                    .backtracking()
                    .expect("kimi is on the backtracking engine")
                    .encode_via_backtracking(piece.as_bytes());
                total += tokens.len();
            }
            black_box(total);
        });
    });

    group.finish();
}

/// Where the within-input split starts to pay for its fan-out and serial gather,
/// which `bench_encode`'s fixed workloads bracket too coarsely to show.
fn bench_parallel_crossover(c: &mut Criterion) {
    let base = load_text("agentic_175k.txt");

    let mut group = c.benchmark_group("parallel_crossover");
    group.sample_size(30);
    // The word-split family too: it is the arm that shows metaspace chunking.
    for (spec, tok) in subjects() {
        let family = spec.name;
        let (dispatch, rate, threshold, chunk) = tok.parallel_model();
        println!(
            "# {family}: fan-out {:.2} us, serial {:.1} MiB/s -> threshold {:.0} KB, \
             chunk {:.1} KB",
            dispatch * 1e6,
            rate / (1024.0 * 1024.0),
            threshold as f64 / 1024.0,
            chunk as f64 / 1024.0,
        );
        let parallel = tok.clone();
        parallel.pin_parallel_model(0, chunk);
        let serial = tok.clone();
        serial.pin_parallel_model(usize::MAX, chunk);

        for &kb in &[8usize, 16, 32, 48, 64, 96, 128, 256, 512] {
            let mut text = base.repeat(kb * 1024 / base.len() + 1);
            let mut end = kb * 1024;
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            text.truncate(end);
            group.throughput(Throughput::Bytes(text.len() as u64));
            for (name, tok) in [("serial", &serial), ("parallel", &parallel)] {
                group.bench_with_input(
                    BenchmarkId::new(format!("{family}/{name}"), kb),
                    &text,
                    |b, text| {
                        b.iter(|| black_box(tok.encode_text_only(black_box(text.as_str())).len()));
                    },
                );
            }
        }
    }
    group.finish();
}

/// Linear scan against heap for the applicative merge pass. Criterion interleaves
/// one group's arms; two runs of the untouched control disagreed by 50%.
fn bench_merge_strategy(c: &mut Criterion) {
    let tok = qwen35();
    let bpe = tok
        .applicative()
        .expect("qwen is on the applicative engine");
    let han = han_workload(tok);

    let mut group = c.benchmark_group("merge_strategy");
    for (corpus, text) in [("agentic", load_text("agentic_175k.txt")), ("han", han)] {
        let pieces: Vec<&str> = tok.pre.as_ref().unwrap().split(&text).collect();
        let total: usize = pieces.iter().map(|p| p.len()).sum();
        group.throughput(Throughput::Bytes(total as u64));
        // The arms bracket the shipped 32. Measured: agentic 46.6 / 101.6 / 101.5
        // MiB/s, han 36.2 / 36.6 / 4.7. The heap costs 2.2x on short pieces, an
        // unbounded scan 8x on long ones, which Han supplies.
        for (name, tuning) in [
            ("heap", MergeTuning { linear_max: 0 }),
            ("linear32", MergeTuning::DEFAULT),
            (
                "linear-always",
                MergeTuning {
                    linear_max: usize::MAX,
                },
            ),
        ] {
            group.bench_function(BenchmarkId::new(name, corpus), |b| {
                b.iter(|| {
                    let mut out = Vec::new();
                    Workspace::with(|ws| {
                        for piece in &pieces {
                            bpe.encode_bytes_into_tuned(piece.as_bytes(), &mut out, tuning, ws);
                        }
                    });
                    black_box(out.len());
                });
            });
        }
    }
    group.finish();
}

/// Gemma's `Split(" ")` pretokenizer never matches, its normalizer having rewritten
/// every space to U+2581, so whole segments used to reach the BPE as one merge pass:
/// 7.9-11.2 MiB/s, degrading with length. `WordSplit` recovers those boundaries.
fn bench_gemma_segments(c: &mut Criterion) {
    let mut group = c.benchmark_group("segment_encode");
    group.sample_size(10);
    for &(size_label, path) in WORKLOADS {
        let text = load_text(path);
        group.throughput(Throughput::Bytes(text.len() as u64));
        group.bench_with_input(BenchmarkId::new("gemma4", size_label), &text, |b, text| {
            b.iter(|| {
                black_box(
                    tokenizer_core::gemma4::gemma4()
                        .encode(black_box(text), None)
                        .len(),
                )
            });
        });
        group.bench_with_input(BenchmarkId::new("qwen35", size_label), &text, |b, text| {
            b.iter(|| black_box(qwen35().encode_text_only(black_box(text.as_str())).len()));
        });
    }
    group.finish();
}

/// The piece cache's geometry: slots for the pre-token tier (more of the corpus's
/// Zipf tail, at 32 bytes each), and the wide tier, which answers for pieces of 17
/// to 32 bytes -- 7% of a metaspace family's, expensively, and none of a byte-level
/// family's. Every arm drives `Workspace::encode_piece`; `none` is the control.
fn bench_piece_cache(c: &mut Criterion) {
    fn drive(
        tok: &Tokenizer,
        pieces: &[&str],
        narrow: &mut PieceCache<2, NARROW_IDS>,
        wide: Option<&mut PieceCache<WIDE_KEY, WIDE_IDS>>,
        vocab: Vocab,
        ws: &mut Workspace,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let mut wide = wide;
        for piece in pieces {
            let bytes = piece.as_bytes();
            if let Some(key) = Key::<2>::of(bytes) {
                let hash = key.hash(vocab.fingerprint());
                if let Some(ids) = narrow.get(hash, &key, vocab) {
                    out.extend_from_slice(ids);
                    continue;
                }
                let start = out.len();
                tok.encode_piece_uncached(piece, ws, out);
                narrow.insert(hash, &key, vocab, &out[start..]);
                continue;
            }
            match (Key::<WIDE_KEY>::of(bytes), wide.as_mut()) {
                (Some(key), Some(wide)) => {
                    let hash = key.hash(vocab.fingerprint());
                    if let Some(ids) = wide.get(hash, &key, vocab) {
                        out.extend_from_slice(ids);
                        continue;
                    }
                    let start = out.len();
                    tok.encode_piece_uncached(piece, ws, out);
                    wide.insert(hash, &key, vocab, &out[start..]);
                }
                _ => tok.encode_piece_uncached(piece, ws, out),
            }
        }
    }

    /// A metaspace family's pieces are words, so they need normalizing first.
    fn pieces_of<'a>(tok: &'a Tokenizer, text: &str, held: &'a mut String) -> Vec<&'a str> {
        *held = tok.normalize_whole(text).into_owned();
        let mut pieces = Vec::new();
        tok.pre
            .as_ref()
            .expect("every family here has a segmenter")
            .for_each_piece(held, |piece| pieces.push(piece));
        pieces
    }

    let mut group = c.benchmark_group("piece_cache");
    group.sample_size(20);
    let agentic = load_text("agentic_15k.txt");
    let han = han_workload(qwen35());

    for (family, tok, text) in [
        ("kimi_k2", kimi_k2(), agentic.as_str()),
        ("qwen35", qwen35(), agentic.as_str()),
        ("qwen35/han", qwen35(), han.as_str()),
        ("gemma4", tokenizer_core::gemma4::gemma4(), agentic.as_str()),
    ] {
        let mut held = String::new();
        let pieces = pieces_of(tok, text, &mut held);
        group.throughput(Throughput::Bytes(
            pieces.iter().map(|p| p.len()).sum::<usize>() as u64,
        ));

        group.bench_function(BenchmarkId::new("none", family), |b| {
            b.iter(|| {
                let mut out = Vec::new();
                Workspace::with(|ws| {
                    for piece in &pieces {
                        tok.encode_piece_uncached(piece, ws, &mut out);
                    }
                });
                black_box(out.len());
            });
        });

        // A set is one 128-byte line on this host: four 32-byte slots.
        for slots in [2048usize, 4096, 8192, 16384] {
            let mut narrow = PieceCache::<2, NARROW_IDS>::with_geometry(slots / 4, 4);
            let mut out = Vec::new();
            group.bench_function(BenchmarkId::new(format!("narrow/{slots}"), family), |b| {
                b.iter(|| {
                    Workspace::with(|ws| {
                        let vocab = ws.bind(tok.vocab_fingerprint());
                        drive(tok, &pieces, &mut narrow, None, vocab, ws, &mut out);
                    });
                    black_box(out.len());
                });
            });
        }
        for wide_slots in [512usize, 2048] {
            let mut narrow = PieceCache::<2, NARROW_IDS>::with_geometry(8192 / 4, 4);
            let mut wide = PieceCache::<WIDE_KEY, WIDE_IDS>::with_geometry(wide_slots, 1);
            let mut out = Vec::new();
            group.bench_function(
                BenchmarkId::new(format!("narrow/8192+wide/{wide_slots}"), family),
                |b| {
                    b.iter(|| {
                        Workspace::with(|ws| {
                            let vocab = ws.bind(tok.vocab_fingerprint());
                            drive(
                                tok,
                                &pieces,
                                &mut narrow,
                                Some(&mut wide),
                                vocab,
                                ws,
                                &mut out,
                            );
                        });
                        black_box(out.len());
                    });
                },
            );
        }
    }
    group.finish();
}

/// The hash in front of the cache against `foldhash`, the same folded-multiply idea
/// behind a `Hasher`. Ours is specialized to a piece already packed for the compare.
fn bench_piece_hash(c: &mut Criterion) {
    use std::hash::{BuildHasher, Hasher};

    let mut group = c.benchmark_group("piece_hash");
    let text = load_text("agentic_15k.txt");
    let tok = qwen35();
    let pieces: Vec<&str> = tok.pre.as_ref().unwrap().split(&text).collect();
    group.throughput(Throughput::Bytes(
        pieces.iter().map(|p| p.len()).sum::<usize>() as u64,
    ));

    group.bench_function("key_fold", |b| {
        b.iter(|| {
            let mut acc = 0u64;
            for piece in &pieces {
                if let Some(key) = Key::<2>::of(piece.as_bytes()) {
                    acc ^= key.hash(0x1234_5678);
                }
            }
            black_box(acc);
        });
    });
    group.bench_function("foldhash", |b| {
        let build = foldhash::fast::FixedState::with_seed(0x1234_5678);
        b.iter(|| {
            let mut acc = 0u64;
            for piece in &pieces {
                let mut hasher = build.build_hasher();
                hasher.write(piece.as_bytes());
                acc ^= hasher.finish();
            }
            black_box(acc);
        });
    });
    group.finish();
}

/// The vocabulary-proven cut of a long piece, against encoding it whole.
///
/// Both arms in one process against one vocabulary, with the cache cleared
/// between them, because the only thing that may differ is whether a piece
/// past the dense key is split at the positions `bpe::row_spans` proves. The
/// English arm is the one that must not regress: 0.09% of its pre-tokens reach
/// the cut at all, so anything it shows is the cost of asking.
fn bench_row_spans(c: &mut Criterion) {
    let agentic = load_text("agentic_15k.txt");
    let han = han_workload(qwen35());
    let han_zipf = han_zipf_workload(qwen35());

    let mut group = c.benchmark_group("row_spans");
    group.sample_size(20);
    for (family, tok, corpus, text) in [
        ("qwen35", qwen35(), "han60K", han.as_str()),
        ("qwen35", qwen35(), "han60Kzipf", han_zipf.as_str()),
        ("qwen35", qwen35(), "agentic15K", agentic.as_str()),
        ("kimi_k2", kimi_k2(), "agentic15K", agentic.as_str()),
    ] {
        group.throughput(Throughput::Bytes(text.len() as u64));
        for (arm, above) in [("cut", CUT_ABOVE), ("uncut", usize::MAX)] {
            group.bench_function(BenchmarkId::new(format!("{family}/{arm}"), corpus), |b| {
                Workspace::with(|ws| {
                    ws.set_cut_above(above);
                    ws.clear_cache();
                });
                b.iter(|| black_box(tok.encode_text_only(black_box(text)).len()));
                Workspace::with(|ws| ws.set_cut_above(CUT_ABOVE));
            });
        }
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_piece_cache,
    bench_piece_hash,
    bench_gemma_segments,
    bench_merge_strategy,
    bench_row_spans,
    bench_encode,
    bench_pretokenize,
    bench_bpe_only,
    bench_parallel_crossover
);
criterion_main!(benches);
