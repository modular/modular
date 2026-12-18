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
//! Decode-path benchmarks — the half of the tokenizer with no other coverage.
//!
//! For each production family this measures both native decode modes:
//! - `whole`: one-shot `decode_result` over the full id slice (the batch
//!   detokenize path).
//! - `streaming_per_token`: drive the windowed `IncrementalDecoder` one token at
//!   a time (the vLLM-style per-token streaming path), reported per element so a
//!   regression in `IncrementalDecoder::step` surfaces directly.
//!
//! K2/K2.5/DeepSeek (V3 and V4.1) exercise the backtracking-BPE detokenizer; Gemma 4 exercises
//! the metaspace applicative-engine detokenizer (the path most at risk of an
//! incremental-vs-whole divergence and the home of the metaspace decode allocs).

use criterion::{Criterion, Throughput, black_box, criterion_group, criterion_main};
use tokenizer_models::{
    cache::Config,
    dispatch::{BuildMode, FamilyTokenizer, for_model},
    incremental::{IncrementalDecoder, StreamDecode},
};

/// Realistic multi-byte prose: ASCII words, punctuation, and CJK + accented
/// runes that straddle token boundaries (the case streaming decode must stitch).
const PROSE: &str = "The tokenizer reconstructs text from token ids one step at \
a time. Most output is ordinary prose — explanations, code, and lists — but a \
correct detokenizer must also stitch multi-byte runes that span token \
boundaries: 你好世界, café, naïve, emoji 🎉, and an em-dash — like this. \
This paragraph repeats with variations so the decoded sequence is long enough \
to amortize per-call overhead and expose per-token streaming cost.";

fn build(model: &str) -> Option<FamilyTokenizer> {
    match for_model(model, Config::default(), BuildMode::Auto) {
        Ok(t) => Some(t),
        Err(e) => {
            eprintln!("skipping decode bench for {model}: {e}");
            None
        }
    }
}

fn bench_decode(c: &mut Criterion) {
    let long: String = std::iter::repeat_n(PROSE, 6).collect::<Vec<_>>().join(" ");

    for (label, model) in [
        ("k2", "kimi-k2"),
        ("k25", "kimi-k25"),
        ("ds", "deepseek-v3"),
        ("dsv41", "deepseek-v4.1"),
        ("gemma4", "gemma-4"),
    ] {
        let Some(tok) = build(model) else {
            continue;
        };
        let ids = match tok.encode_text(&long) {
            Ok(ids) => ids,
            Err(code) => {
                eprintln!("skipping decode bench for {model}: encode_text -> {code}");
                continue;
            }
        };

        let mut group = c.benchmark_group(format!("decode_{label}"));
        group.throughput(Throughput::Elements(ids.len() as u64));

        group.bench_function("whole", |b| {
            b.iter(|| {
                black_box(StreamDecode::decode_result(&tok, black_box(&ids), true).into_string())
            });
        });

        group.bench_function("streaming_per_token", |b| {
            b.iter(|| {
                let mut dec = IncrementalDecoder::new(&[], true);
                let mut out = String::new();
                for &id in &ids {
                    out.push_str(&dec.step(&tok, id));
                }
                out.push_str(&dec.finish(&tok));
                black_box(out)
            });
        });

        group.finish();
    }
}

criterion_group!(benches, bench_decode);
criterion_main!(benches);
