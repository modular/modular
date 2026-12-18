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
//! A client that drives an ALREADY-RUNNING `engine-cli` with explicit token ids
//! and prints the token stream it gets back.
//!
//! Ignored by default: it needs a live engine, which needs a GPU, weights and a
//! MEF. Its reason to exist is that the engine speaks only gRPC, and the whole
//! point of a parity check against another engine is to hold the INPUT IDS
//! fixed — feeding text through a tokenizer instead would put the tokenizer
//! inside the comparison, and this engine does no chat templating at all, so a
//! text-level harness would measure the caller's template.
//!
//! Run against a listening engine:
//!
//! ```sh
//! MACH_PARITY_ADDR=http://127.0.0.1:50051 \
//! MACH_PARITY_TOKEN_IDS=248045,8678,198 \
//! MACH_PARITY_MAX_NEW_TOKENS=64 \
//! MACH_PARITY_TEMPERATURE=0.7 MACH_PARITY_SEED=7 \
//! MACH_PARITY_REPETITION_PENALTY=1.05 MACH_PARITY_MIN_P=0.1 \
//! MACH_PARITY_MIN_NEW_TOKENS=32 \
//! MACH_PARITY_THINKING_TEMPERATURE=0.6 \
//!   cargo test -p engine-server --test it -- live_engine_parity:: --ignored --nocapture
//! ```
//!
//! The sampling knobs are optional. A sampled comparison needs a seed (both
//! engines mint random ones otherwise) and a temperature; the repetition
//! penalty compares the checkpoint default (`unset`) against an explicit
//! opt-out (`1`).
//!
//! Prints one `TOKEN <id>` line per streamed token, then a `RESULT` line
//! carrying the count and finish reason, so the caller diffs a token id
//! sequence rather than decoded text.

use engine_proto::{FinishReason, GenerateRequest, inference_engine_client::InferenceEngineClient};
use tokio_stream::StreamExt as _;

fn env_or_skip(key: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| panic!("{key} must be set for this test"))
}

/// An optional numeric knob; absent and empty both mean "leave it unset".
fn optional<T: std::str::FromStr>(key: &str) -> Option<T>
where
    T::Err: std::fmt::Display,
{
    std::env::var(key)
        .ok()
        .filter(|value| !value.is_empty())
        .map(|value| {
            value
                .parse()
                .unwrap_or_else(|error| panic!("bad {key} {value:?}: {error}"))
        })
}

#[tokio::test]
#[ignore = "needs a live engine-cli on MACH_PARITY_ADDR"]
async fn generate_from_explicit_token_ids() {
    let addr = env_or_skip("MACH_PARITY_ADDR");
    // A long prompt does not fit an environment variable, so the ids can also
    // come from a file of comma- or whitespace-separated ids.
    let raw = match std::env::var("MACH_PARITY_TOKEN_IDS_FILE")
        .ok()
        .filter(|path| !path.is_empty())
    {
        Some(path) => std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}")),
        None => env_or_skip("MACH_PARITY_TOKEN_IDS"),
    };
    let token_ids: Vec<i64> = raw
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse()
                .unwrap_or_else(|e| panic!("bad token id {s:?}: {e}"))
        })
        .collect();
    let max_new_tokens: i64 = std::env::var("MACH_PARITY_MAX_NEW_TOKENS")
        .unwrap_or_else(|_| "128".to_owned())
        .parse()
        .expect("MACH_PARITY_MAX_NEW_TOKENS must be an i64");

    println!("PROMPT_LEN {}", token_ids.len());
    let mut client = InferenceEngineClient::connect(addr.clone())
        .await
        .unwrap_or_else(|e| panic!("cannot reach an engine at {addr}: {e}"));

    let request = GenerateRequest {
        token_ids,
        max_new_tokens,
        temperature: optional("MACH_PARITY_TEMPERATURE"),
        seed: optional("MACH_PARITY_SEED"),
        repetition_penalty: optional("MACH_PARITY_REPETITION_PENALTY"),
        min_p: optional("MACH_PARITY_MIN_P"),
        min_new_tokens: optional("MACH_PARITY_MIN_NEW_TOKENS"),
        thinking_temperature: optional("MACH_PARITY_THINKING_TEMPERATURE"),
        ..Default::default()
    };
    let mut stream = client
        .generate(tonic::Request::new(request))
        .await
        .expect("Generate was rejected")
        .into_inner();

    let mut out: Vec<i64> = Vec::new();
    let mut finish = String::from("(stream ended without a done message)");
    while let Some(item) = stream.next().await {
        let response = item.expect("stream error");
        // `done` gates `token`: the terminal message carries no token, and id 0
        // is a real token in this vocabulary, so reading it would append a
        // stray token to every response.
        if response.done {
            finish = format!("{:?}", FinishReason::try_from(response.finish_reason));
        } else {
            println!("TOKEN {}", response.token);
            out.push(response.token);
        }
    }
    println!(
        "RESULT completion_tokens={} finish_reason={finish} ids={:?}",
        out.len(),
        out,
    );
    assert!(!out.is_empty(), "the engine streamed no tokens");
}
