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
//! Apples-to-apples bench against the Universal bench in the
//! `deep/universal-encoder-perf` branch of mammoth. Identical workload
//! (short/medium chat for `google/gemma-4-E2B-it`), identical config
//! switches (default config = cache on; explicit nocache).
//!
//! Run:
//!     cargo bench -p tokenizer-models --bench gemma4
//!
//! The Universal counterpart lives in
//! `tokenizer/crates/tokenizer-models/benches/universal.rs`.

use criterion::{Criterion, criterion_group, criterion_main};
use tokenizer_core::families::gemma4::GEMMA4;
use tokenizer_models::{
    cache::Config,
    gemma4::{Flavor, Message},
    template::TemplateEncoder,
    testing,
};

fn short_messages() -> Vec<Message> {
    vec![
        Message::new("system", "You are a helpful assistant."),
        Message::new("user", "What is the capital of France?"),
    ]
}

fn medium_messages() -> Vec<Message> {
    vec![
        Message::new(
            "system",
            "You are a precise, concise assistant. Avoid filler.",
        ),
        Message::new(
            "user",
            "Summarize the difference between TCP and UDP in two sentences.",
        ),
        Message::new(
            "assistant",
            "TCP is a connection-oriented, reliable, ordered byte-stream protocol with congestion control. UDP is a connectionless, best-effort datagram protocol with no reliability or ordering guarantees.",
        ),
        Message::new(
            "user",
            "Now give me one real-world example where UDP is the better choice.",
        ),
        Message::new(
            "assistant",
            "DNS resolution: lookups are small (single packet), latency-sensitive, and the application can retry on its own if a reply is lost.",
        ),
        Message::new("user", "Why not QUIC then?"),
    ]
}

/// A multi-KB system prompt plus a couple of turns. All other cases are
/// sub-KB; this exercises the whole-prompt cache key (xxh3 over multi-KB of
/// rendered bytes) and the render+encode at a production system-prompt size.
fn large_messages() -> Vec<Message> {
    let mut system = String::with_capacity(8 * 1024);
    for i in 0..40 {
        system.push_str(
            "You are a meticulous engineering assistant. Prefer correct, concise \
answers grounded in the provided context. When unsure, say so. Cite files by \
path and line. Rule ",
        );
        system.push_str(&i.to_string());
        system.push_str(": never fabricate APIs. ");
    }
    vec![
        Message::new("system", system),
        Message::new(
            "user",
            "Summarize the rules above, then answer: what is the capital of France?",
        ),
        Message::new(
            "assistant",
            "Rules: be correct, concise, grounded, cite paths, never fabricate. The capital of France is Paris.",
        ),
        Message::new("user", "Now restate rule 17 verbatim."),
    ]
}

fn bench_warm(c: &mut Criterion, name: &str, enc: &mut TemplateEncoder, msgs: &[Message]) {
    // Prime the cache once.
    enc.encode_messages_ref(msgs, None, true, None).unwrap();
    c.bench_function(name, |b| {
        b.iter(|| {
            enc.encode_messages_ref(msgs, None, true, None).unwrap();
        });
    });
}

fn gemma4(config: Config) -> TemplateEncoder {
    testing::template_encoder(&GEMMA4, Flavor::Thinking.label(), config)
}

fn bench_gemma4(c: &mut Criterion) {
    let mut enc = gemma4(Config::default());

    let short = short_messages();
    c.bench_function("gemma4_short_cold_per_call", |b| {
        // Rebuild encoder per call to surface BPE + Jinja init cost.
        b.iter(|| {
            let mut enc = gemma4(Config::default());
            enc.encode_messages_ref(&short, None, true, None).unwrap();
        });
    });
    bench_warm(c, "gemma4_short_warm", &mut enc, &short);

    let medium = medium_messages();
    bench_warm(c, "gemma4_medium_warm", &mut enc, &medium);

    // Cache disabled — apples-to-apples vs Python jinja2 + HF tokenizers
    // and vs Universal `medium_warm_nocache`.
    let mut enc_nocache = gemma4(Config {
        enable_cache: false,
        ..Config::default()
    });
    bench_warm(c, "gemma4_medium_warm_nocache", &mut enc_nocache, &medium);

    // Large multi-KB prompt: warm (whole-prompt cache hit, xxh3 over multi-KB)
    // vs nocache (full render + applicative encode at production size).
    let large = large_messages();
    bench_warm(c, "gemma4_large_warm", &mut enc, &large);
    bench_warm(c, "gemma4_large_nocache", &mut enc_nocache, &large);
}

criterion_group!(benches, bench_gemma4);
criterion_main!(benches);
