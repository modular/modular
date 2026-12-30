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
//! Exercises a running pipeline replica through its public generation RPC.
//!
//! Run with `cargo test -p engine-server --test it -- live_pipeline_serving:: --ignored --nocapture`.
//! `MACH_PP_ADDR` defaults to `http://127.0.0.1:18090`. Small fixtures can set
//! `MACH_PP_PROMPT_LENGTHS=3,20,31,64`; the default is `3,20,193,1100`.
//! `MACH_PP_ITERATIONS` defaults to three, `MACH_PP_PRESSURE_REQUESTS` to 32 and
//! `MACH_PP_NEW_TOKENS` to 8.
//! `MACH_PP_OUTPUT` optionally records token sequences and pressure outcomes as JSON.
//! `MACH_PP_REFERENCE_JSON` optionally supplies independently verified PP1 output variants.
//! Without it, outputs must repeat exactly across iterations and recovery requests.
//! The replica must admit at least four requests and use greedy sampling.

use std::{sync::Arc, time::Duration};

use engine_proto::{
    FinishReason, GenerateRequest, GenerateResponse, GetModelInfoRequest,
    inference_engine_client::InferenceEngineClient,
};
use serde::Deserialize;
use serde_json::json;
use tokio::{sync::Barrier, task::JoinSet};
use tonic::{Code, Status, Streaming, transport::Channel};

type Client = InferenceEngineClient<Channel>;
const TIMEOUT: Duration = Duration::from_mins(3);
/// Tokens each request generates; `MACH_PP_NEW_TOKENS` overrides it, for
/// example 1 against a `--prefill-only` replica.
fn new_tokens() -> usize {
    env_usize("MACH_PP_NEW_TOKENS", 8)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceOutputs {
    prompt_lengths: Vec<usize>,
    allowed_outputs: Vec<Vec<Vec<i64>>>,
    #[serde(default)]
    sources: Vec<String>,
}

fn reference_outputs(lengths: &[usize]) -> Option<ReferenceOutputs> {
    let path = std::env::var("MACH_PP_REFERENCE_JSON").ok()?;
    let reference: ReferenceOutputs =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(
        reference.prompt_lengths, lengths,
        "reference prompt lengths differ"
    );
    assert_eq!(reference.allowed_outputs.len(), lengths.len());
    for variants in &reference.allowed_outputs {
        assert!(!variants.is_empty(), "reference has no output variants");
        assert!(
            variants.iter().all(
                |tokens| tokens.len() == new_tokens() && tokens.iter().all(|&token| token >= 0)
            )
        );
    }
    Some(reference)
}

fn validate_output(
    reference: Option<&ReferenceOutputs>,
    index: usize,
    output: &[i64],
    baseline: &[i64],
) {
    if let Some(reference) = reference {
        assert!(
            reference.allowed_outputs[index]
                .iter()
                .any(|allowed| allowed == output),
            "prompt {} output {output:?} differs from independent PP1 variants {:?}",
            reference.prompt_lengths[index],
            reference.allowed_outputs[index]
        );
    } else {
        assert_eq!(output, baseline, "greedy results changed after page reuse");
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |value| {
        value.parse().expect("invalid integer environment value")
    })
}

fn prompt(length: usize) -> Vec<i64> {
    (0..length)
        .map(|index| i64::try_from(3 + (index * 17 + length * 5) % 240).unwrap())
        .collect()
}

fn request(token_ids: Vec<i64>, count: usize) -> GenerateRequest {
    GenerateRequest {
        token_ids,
        max_new_tokens: i64::try_from(count).unwrap(),
        ignore_eos: true,
        ..Default::default()
    }
}

async fn read(mut stream: Streaming<GenerateResponse>, count: usize) -> Result<Vec<i64>, Status> {
    let mut output = vec![];
    let mut terminal = false;
    while let Some(response) = stream.message().await? {
        assert!(!terminal, "response after terminal message");
        if response.done {
            terminal = true;
            assert_eq!(response.finish_reason, i32::from(FinishReason::Length));
        } else {
            output.push(response.token);
        }
    }
    assert!(terminal, "successful stream omitted terminal message");
    assert_eq!(
        output.len(),
        count,
        "generation stopped before requested length"
    );
    Ok(output)
}

async fn generate(mut client: Client, tokens: Vec<i64>, count: usize) -> Result<Vec<i64>, Status> {
    tokio::time::timeout(TIMEOUT, async {
        read(
            client.generate(request(tokens, count)).await?.into_inner(),
            count,
        )
        .await
    })
    .await
    .expect("generation timed out")
}

async fn admission_pressure(client: &Client, length: usize, max_seq_len: usize) -> (usize, usize) {
    let pressure_requests = env_usize("MACH_PP_PRESSURE_REQUESTS", 32);
    assert!(
        pressure_requests > 4,
        "pressure requests must exceed normal concurrency"
    );
    let pressure_count = (max_seq_len - length - 1).min(64);
    let barrier = Arc::new(Barrier::new(pressure_requests));
    let mut tasks = JoinSet::new();
    for _ in 0..pressure_requests {
        let client = client.clone();
        let barrier = barrier.clone();
        let tokens = prompt(length);
        tasks.spawn(async move {
            barrier.wait().await;
            generate(client, tokens, pressure_count).await
        });
    }
    let mut admitted = 0;
    let mut exhausted = 0;
    while let Some(result) = tasks.join_next().await {
        match result.unwrap() {
            Ok(_) => admitted += 1,
            Err(status) if status.code() == Code::ResourceExhausted => exhausted += 1,
            Err(status) => panic!("unexpected pressure failure: {status}"),
        }
    }
    assert!(admitted > 0, "pressure rejected every request");
    assert!(
        exhausted > 0,
        "pressure did not reach admission capacity; raise MACH_PP_PRESSURE_REQUESTS"
    );
    (admitted, exhausted)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires a running GPU pipeline replica on MACH_PP_ADDR"]
async fn concurrent_pipeline_generation_reuses_pages_and_recovers_from_cancel_and_pressure() {
    let address = std::env::var("MACH_PP_ADDR").unwrap_or_else(|_| "http://127.0.0.1:18090".into());
    let mut client = Client::connect(address.clone())
        .await
        .expect("connect to live pipeline replica");
    let info = client
        .get_model_info(GetModelInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert!(!info.supports_grammar);
    assert!(!info.supports_multimodal);
    assert!(!info.supports_image_generation);
    assert!(info.disaggregation.is_none());
    assert!(!info.model_id.is_empty());
    assert!(info.max_seq_len > 0);
    let lengths: Vec<usize> = std::env::var("MACH_PP_PROMPT_LENGTHS")
        .unwrap_or_else(|_| "3,20,193,1100".into())
        .split(',')
        .map(|value| value.trim().parse().expect("invalid prompt length"))
        .collect();
    assert_eq!(lengths.len(), 4, "provide four prompt lengths");
    assert!(
        lengths
            .iter()
            .all(|&length| length > 0 && length + new_tokens() < info.max_seq_len as usize)
    );
    let reference = reference_outputs(&lengths);
    let iterations = env_usize("MACH_PP_ITERATIONS", 3);
    assert!(
        iterations >= 2,
        "at least two iterations are needed to verify reuse"
    );
    let mut baseline: Vec<Vec<i64>> = vec![];
    let mut runs = vec![];
    for iteration in 0..iterations {
        let mut tasks = JoinSet::new();
        let barrier = Arc::new(Barrier::new(lengths.len()));
        for (index, &length) in lengths.iter().enumerate() {
            let client = client.clone();
            let barrier = barrier.clone();
            tasks.spawn(async move {
                barrier.wait().await;
                (index, generate(client, prompt(length), new_tokens()).await)
            });
        }
        let mut outputs = vec![vec![]; lengths.len()];
        while let Some(result) = tasks.join_next().await {
            let (index, output) = result.unwrap();
            outputs[index] = output.expect("concurrent generation rejected or failed");
        }
        if iteration == 0 {
            baseline.clone_from(&outputs);
        }
        for (index, output) in outputs.iter().enumerate() {
            validate_output(reference.as_ref(), index, output, &baseline[index]);
        }
        println!("PP_RUN iteration={iteration} lengths={lengths:?} outputs={outputs:?}");
        runs.push(json!({"iteration": iteration, "outputs": outputs}));
    }

    let cancel_count = (info.max_seq_len as usize - lengths[0] - 1).min(128);
    let mut canceled = client
        .generate(request(prompt(lengths[0]), cancel_count))
        .await
        .unwrap()
        .into_inner();
    let first = tokio::time::timeout(TIMEOUT, canceled.message())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(!first.done, "cancellation request finished without a token");
    drop(canceled);
    let recovered = generate(client.clone(), prompt(lengths[0]), new_tokens())
        .await
        .unwrap();
    validate_output(reference.as_ref(), 0, &recovered, &baseline[0]);

    let (admitted, exhausted) =
        admission_pressure(&client, lengths[3], info.max_seq_len as usize).await;
    let recovered = generate(client, prompt(lengths[0]), new_tokens())
        .await
        .unwrap();
    validate_output(reference.as_ref(), 0, &recovered, &baseline[0]);
    println!("PP_PRESSURE admitted={admitted} exhausted={exhausted}");
    let results = json!({"address": address, "model_id": info.model_id, "max_seq_len": info.max_seq_len,
        "prompt_lengths": lengths, "max_new_tokens": new_tokens(), "runs": runs,
        "validation_mode": if reference.is_some() { "independent_pp1_variants" } else { "strict_repeat" },
        "reference_json": std::env::var("MACH_PP_REFERENCE_JSON").ok(),
        "reference_sources": reference.as_ref().map(|reference| &reference.sources),
        "cancellation_recovered": true, "pressure": {"admitted": admitted, "resource_exhausted": exhausted}});
    if let Ok(path) = std::env::var("MACH_PP_OUTPUT") {
        std::fs::write(path, serde_json::to_vec_pretty(&results).unwrap()).unwrap();
    }
}
