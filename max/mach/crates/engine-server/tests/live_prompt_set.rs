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
//! Sends a fixed prompt set to any running engine and records its greedy
//! tokens, for parity between serving layouts (PP stages, an unsplit engine,
//! EP). Pair it with `MACH_ARGMAX_LOGITS_FILE` on the server to compare logits.
//!
//! Run with `cargo test -p engine-server --test live_prompt_set -- --ignored --nocapture`.
//!
//! - `MACH_LIVE_ADDR`: endpoint, default `http://127.0.0.1:8090`.
//! - `MACH_LIVE_PROMPT_LENGTHS`: comma-separated lengths, default
//!   `1,127,128,129,2047,2048,2049,4097`.
//! - `MACH_LIVE_NEW_TOKENS`: tokens per request, default 1.
//! - `MACH_LIVE_MODE`: `serial` (default), `concurrent` (every prompt at
//!   once), `repeat` (each prompt twice in a row, so the second can reuse
//!   the first's stored prefix; `MACH_LIVE_REPEAT_DELAY_MS` waits between
//!   them), `cancel` (every prompt at once, each
//!   dropped after `MACH_LIVE_CANCEL_MS` times its index, default 40 ms), or
//!   `burst` (`MACH_LIVE_BURST` copies of the first prompt at once, default
//!   128, counting the ones refused with `RESOURCE_EXHAUSTED`). After
//!   `cancel` and `burst`, one more serial pass checks the replica recovered.
//! - `MACH_LIVE_OUTPUT`: optional JSON path for lengths, tokens, and cached
//!   prompt tokens.
//! - `MACH_LIVE_TEMPERATURE`, `MACH_LIVE_TOP_K`, `MACH_LIVE_TOP_P`,
//!   `MACH_LIVE_SEED`: optional sampling overrides for every request, so the
//!   same prompts check seed parity between layouts. With `MACH_LIVE_MIXED=1`
//!   only odd-indexed prompts sample and the rest stay greedy, so `concurrent`
//!   mixes greedy and sampled rows in one batch.

use std::time::Duration;

use engine_proto::{GenerateRequest, inference_engine_client::InferenceEngineClient};
use serde_json::json;
use tokio::task::JoinSet;
use tonic::{Code, transport::Channel};

type Client = InferenceEngineClient<Channel>;

/// Deterministic text-free prompt: varied token IDs in a common range, so
/// every page hashes differently and lengths share no accidental prefix.
fn prompt(length: usize) -> Vec<i64> {
    (0..length)
        .map(|index| i64::try_from(1000 + (index * 7919 + length * 104_729) % 150_000).unwrap())
        .collect()
}

/// Per-request sampling overrides; all `None` leaves the engine's default.
#[derive(Clone, Copy, Default)]
struct Sampling {
    temperature: Option<f32>,
    top_k: Option<i64>,
    top_p: Option<f32>,
    seed: Option<u64>,
}

impl Sampling {
    fn from_env() -> Self {
        fn var<T: std::str::FromStr>(name: &str) -> Option<T> {
            std::env::var(name).ok().map(|v| {
                v.parse()
                    .unwrap_or_else(|_| panic!("{name} is not a valid value: {v}"))
            })
        }
        Self {
            temperature: var("MACH_LIVE_TEMPERATURE"),
            top_k: var("MACH_LIVE_TOP_K"),
            top_p: var("MACH_LIVE_TOP_P"),
            seed: var("MACH_LIVE_SEED"),
        }
    }

    fn is_set(self) -> bool {
        self.temperature.is_some()
            || self.top_k.is_some()
            || self.top_p.is_some()
            || self.seed.is_some()
    }
}

fn request(tokens: Vec<i64>, count: usize, sampling: Sampling) -> GenerateRequest {
    GenerateRequest {
        token_ids: tokens,
        max_new_tokens: i64::try_from(count).unwrap(),
        ignore_eos: true,
        temperature: sampling.temperature,
        top_k: sampling.top_k,
        top_p: sampling.top_p,
        seed: sampling.seed,
        ..Default::default()
    }
}

/// Drops the request after `after`; returns whether a token arrived first.
async fn cancel_after(mut client: Client, tokens: Vec<i64>, after: Duration) -> bool {
    let mut stream = client
        .generate(request(tokens, 1, Sampling::default()))
        .await
        .unwrap()
        .into_inner();
    matches!(
        tokio::time::timeout(after, stream.message()).await,
        Ok(Ok(Some(response))) if !response.done
    )
}

async fn generate(
    mut client: Client,
    tokens: Vec<i64>,
    count: usize,
    sampling: Sampling,
) -> (Vec<i64>, u32) {
    let mut stream = client
        .generate(request(tokens, count, sampling))
        .await
        .unwrap()
        .into_inner();
    let (mut output, mut cached) = (vec![], 0);
    while let Some(response) = stream.message().await.unwrap() {
        if response.done {
            cached = response.cached_prompt_tokens.unwrap_or(0);
        } else {
            output.push(response.token);
        }
    }
    (output, cached)
}

/// Cancels every prompt mid-flight (`cancel`) or overruns admission with
/// copies of the first one (`burst`).
async fn disrupt(client: &Client, mode: &str, lengths: &[usize], count: usize) {
    let mut tasks = JoinSet::new();
    let step = std::env::var("MACH_LIVE_CANCEL_MS").map_or(40, |ms| ms.parse().unwrap());
    let burst: usize = std::env::var("MACH_LIVE_BURST").map_or(128, |n| n.parse().unwrap());
    if mode == "cancel" {
        for (index, &length) in (0u64..).zip(lengths) {
            let client = client.clone();
            tasks.spawn(async move {
                let after = Duration::from_millis(step * (index + 1));
                u32::from(cancel_after(client, prompt(length), after).await)
            });
        }
    } else {
        for _ in 0..burst {
            let mut client = client.clone();
            let tokens = prompt(lengths[0]);
            tasks.spawn(async move {
                let mut stream = match client
                    .generate(request(tokens, count, Sampling::default()))
                    .await
                {
                    Ok(stream) => stream.into_inner(),
                    Err(status) if status.code() == Code::ResourceExhausted => return 2,
                    Err(status) => panic!("burst failed: {status}"),
                };
                loop {
                    match stream.message().await {
                        Ok(Some(response)) if response.done => return 1,
                        Ok(Some(_)) => {}
                        Ok(None) => panic!("burst stream ended without a terminal message"),
                        Err(status) if status.code() == Code::ResourceExhausted => return 2,
                        Err(status) => panic!("burst failed: {status}"),
                    }
                }
            });
        }
    }
    let mut outcomes = [0usize; 3];
    while let Some(outcome) = tasks.join_next().await {
        outcomes[outcome.unwrap() as usize] += 1;
    }
    println!(
        "{mode}: no_token={} token_or_done={} resource_exhausted={}",
        outcomes[0], outcomes[1], outcomes[2]
    );
    if mode == "burst" {
        assert!(outcomes[1] > 0, "the burst admitted nothing");
    }
}

#[tokio::test]
#[ignore = "needs a running engine"]
async fn live_prompt_set() {
    let addr = std::env::var("MACH_LIVE_ADDR").unwrap_or_else(|_| "http://127.0.0.1:8090".into());
    let lengths: Vec<usize> = std::env::var("MACH_LIVE_PROMPT_LENGTHS")
        .unwrap_or_else(|_| "1,127,128,129,2047,2048,2049,4097".into())
        .split(',')
        .map(|length| length.trim().parse().unwrap())
        .collect();
    let count: usize = std::env::var("MACH_LIVE_NEW_TOKENS").map_or(1, |n| n.parse().unwrap());
    let mode = std::env::var("MACH_LIVE_MODE").unwrap_or_else(|_| "serial".into());
    let base = Sampling::from_env();
    let mixed = std::env::var("MACH_LIVE_MIXED").is_ok_and(|v| v == "1");
    let sampling = |index: usize| {
        if mixed && index.is_multiple_of(2) {
            Sampling::default()
        } else {
            base
        }
    };
    let client = Client::connect(addr).await.unwrap();
    let mut results = vec![];
    match mode.as_str() {
        "serial" | "repeat" => {
            let rounds = if mode == "repeat" { 2 } else { 1 };
            let delay = Duration::from_millis(
                std::env::var("MACH_LIVE_REPEAT_DELAY_MS").map_or(0, |ms| ms.parse().unwrap()),
            );
            for (index, &length) in lengths.iter().enumerate() {
                for round in 0..rounds {
                    if round > 0 {
                        tokio::time::sleep(delay).await;
                    }
                    let (tokens, cached) =
                        generate(client.clone(), prompt(length), count, sampling(index)).await;
                    results.push((length, tokens, cached));
                }
            }
        }
        "concurrent" => {
            let mut tasks = JoinSet::new();
            for (index, &length) in lengths.iter().enumerate() {
                let client = client.clone();
                let sampling = sampling(index);
                tasks.spawn(async move {
                    let (tokens, cached) = generate(client, prompt(length), count, sampling).await;
                    (length, tokens, cached)
                });
            }
            while let Some(result) = tasks.join_next().await {
                results.push(result.unwrap());
            }
            results.sort_by_key(|(length, _, _)| *length);
        }
        "cancel" | "burst" => {
            disrupt(&client, &mode, &lengths, count).await;
            for (index, &length) in lengths.iter().enumerate() {
                let (tokens, cached) =
                    generate(client.clone(), prompt(length), count, sampling(index)).await;
                results.push((length, tokens, cached));
            }
        }
        other => panic!("unknown MACH_LIVE_MODE {other}"),
    }
    for (length, tokens, cached) in &results {
        println!("length {length}: cached {cached} tokens {tokens:?}");
        assert_eq!(tokens.len(), count, "length {length} stopped early");
    }
    if let Ok(path) = std::env::var("MACH_LIVE_OUTPUT") {
        let records: Vec<_> = results
            .iter()
            .map(|(length, tokens, cached)| json!({"length": length, "tokens": tokens, "cached": cached}))
            .collect();
        std::fs::write(
            path,
            serde_json::to_vec_pretty(&json!({
                "mode": mode,
                "sampled": base.is_set(),
                "mixed": mixed,
                "results": records,
            }))
            .unwrap(),
        )
        .unwrap();
    }
}
