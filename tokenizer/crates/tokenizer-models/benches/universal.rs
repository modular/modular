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
use criterion::{Criterion, criterion_group, criterion_main};
use tokenizer_models::{
    cache::Config,
    universal::{Message, Universal},
};

const MODEL_ID: &str = "google/gemma-4-E2B-it";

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

fn try_new(cfg: Config) -> Option<Universal> {
    match Universal::new(MODEL_ID, cfg) {
        Ok(e) => Some(e),
        Err(e) => {
            eprintln!("skipping universal bench: {e}");
            None
        }
    }
}

fn bench_warm(c: &mut Criterion, name: &str, enc: &mut Universal, msgs: &[Message]) {
    enc.encode_messages_ref(msgs, None, true, None).unwrap();
    c.bench_function(name, |b| {
        b.iter(|| {
            enc.encode_messages_ref(msgs, None, true, None).unwrap();
        });
    });
}

fn bench_universal(c: &mut Criterion) {
    let Some(mut enc) = try_new(Config::default()) else {
        return;
    };

    let short = short_messages();
    c.bench_function("universal_gemma4_short_cold_per_call", |b| {
        b.iter(|| {
            let mut enc = Universal::new(MODEL_ID, Config::default()).unwrap();
            enc.encode_messages_ref(&short, None, true, None).unwrap();
        });
    });

    bench_warm(c, "universal_gemma4_short_warm", &mut enc, &short);

    let medium = medium_messages();
    bench_warm(c, "universal_gemma4_medium_warm", &mut enc, &medium);

    // Cache-disabled baseline; HF files already hot from first construction.
    let mut enc_nocache = Universal::new(
        MODEL_ID,
        Config {
            enable_cache: false,
            ..Config::default()
        },
    )
    .expect("nocache encoder construction");
    bench_warm(
        c,
        "universal_gemma4_medium_warm_nocache",
        &mut enc_nocache,
        &medium,
    );
}

criterion_group!(benches, bench_universal);
criterion_main!(benches);
