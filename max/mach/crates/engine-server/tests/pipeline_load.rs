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
//! Fixed-workload serving measurements and mixed-arrival cancellation soaks.

use std::time::{Duration, Instant};

use engine_proto::{FinishReason, GenerateRequest, inference_engine_client::InferenceEngineClient};
use serde::Deserialize;
use serde_json::json;
use tokio::task::JoinSet;
use tonic::Code;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceOutputs {
    prompt_lengths: Vec<usize>,
    allowed_outputs: Vec<Vec<Vec<i64>>>,
    #[serde(default)]
    sources: Vec<String>,
}

fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |value| value.parse().expect("integer setting"))
}

fn reference_compared_tokens(output: &[i64], variants: &[Vec<i64>]) -> Option<usize> {
    variants
        .iter()
        .filter(|variant| output.starts_with(variant))
        .map(Vec::len)
        .max()
}

fn percentile(values: &mut [f64], percent: usize) -> f64 {
    values.sort_by(f64::total_cmp);
    values[((values.len() - 1) * percent).div_ceil(100)]
}

#[allow(clippy::too_many_lines)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires live GPU servers; see max/mach/docs/benchmark.md#pipeline-qualification"]
async fn pipeline_load() {
    let addresses =
        std::env::var("MACH_LOAD_ADDRS").unwrap_or_else(|_| "http://127.0.0.1:18090".into());
    let mut clients = Vec::new();
    for address in addresses.split(',') {
        clients.push(
            InferenceEngineClient::connect(address.to_string())
                .await
                .unwrap(),
        );
    }
    let seconds = setting("MACH_LOAD_SECONDS", 60);
    let concurrency = setting("MACH_LOAD_CONCURRENCY", 4);
    let cancel_every = setting("MACH_LOAD_CANCEL_EVERY", 0);
    let arrivals_ms = setting("MACH_LOAD_ARRIVAL_MS", 0);
    let output_tokens = setting("MACH_LOAD_OUTPUT_TOKENS", 32);
    let lengths: Vec<usize> = std::env::var("MACH_LOAD_LENGTHS")
        .unwrap_or_else(|_| "3,20,193,1100".into())
        .split(',')
        .map(|value| value.parse().unwrap())
        .collect();
    assert!(seconds > 0 && concurrency > 0 && output_tokens >= 2 && !lengths.is_empty());
    let reference = std::env::var("MACH_LOAD_REFERENCE_JSON").ok().map(|path| {
        serde_json::from_slice::<ReferenceOutputs>(&std::fs::read(path).unwrap()).unwrap()
    });
    if let Some(reference) = &reference {
        assert_eq!(
            reference.prompt_lengths.len(),
            reference.allowed_outputs.len()
        );
        assert!(
            lengths
                .iter()
                .all(|length| reference.prompt_lengths.contains(length))
        );
        assert!(reference.allowed_outputs.iter().all(|variants| {
            !variants.is_empty()
                && variants
                    .iter()
                    .all(|variant| !variant.is_empty() && variant.len() <= output_tokens)
        }));
    }
    let start = Instant::now();
    let mut tasks = JoinSet::new();
    let mut launched = 0;
    let mut completed = 0;
    let mut canceled = 0;
    let mut rejected = 0;
    let mut tokens = 0;
    let mut ttft = Vec::new();
    let mut gaps = Vec::new();
    let mut records = Vec::new();
    while start.elapsed() < Duration::from_secs(u64::try_from(seconds).unwrap())
        || !tasks.is_empty()
    {
        while start.elapsed() < Duration::from_secs(u64::try_from(seconds).unwrap())
            && tasks.len() < concurrency
        {
            let id = launched;
            launched += 1;
            let replica = (id + id / lengths.len()) % clients.len();
            let mut client = clients[replica].clone();
            let length = lengths[id % lengths.len()];
            let cancel = cancel_every > 0 && (id + 1) % cancel_every == 0;
            tasks.spawn(async move {
                if arrivals_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(
                        u64::try_from((id * 17 + 11) % arrivals_ms).unwrap(),
                    ))
                    .await;
                }
                let submitted = Instant::now();
                let result = tokio::time::timeout(Duration::from_mins(3), async {
                    let mut stream = client
                        .generate(GenerateRequest {
                            token_ids: (0..length)
                                .map(|i| i64::try_from(3 + (i * 17 + length * 5) % 240).unwrap())
                                .collect(),
                            max_new_tokens: i64::try_from(output_tokens).unwrap(),
                            ignore_eos: true,
                            ..Default::default()
                        })
                        .await?
                        .into_inner();
                    if cancel && id.is_multiple_of(2) {
                        tokio::time::sleep(Duration::from_millis(20)).await;
                        return Ok((Vec::new(), Vec::new()));
                    }
                    let mut times = Vec::new();
                    let mut output = Vec::new();
                    let mut terminal = false;
                    while let Some(response) = stream.message().await? {
                        if response.done {
                            assert!(!terminal);
                            assert_eq!(response.finish_reason, i32::from(FinishReason::Length));
                            terminal = true;
                        } else {
                            assert!(!terminal);
                            assert!(response.token >= 0);
                            times.push(submitted.elapsed().as_secs_f64() * 1000.0);
                            output.push(response.token);
                            if cancel {
                                break;
                            }
                        }
                    }
                    if !cancel {
                        assert!(terminal && output.len() == output_tokens);
                    }
                    Ok::<_, tonic::Status>((times, output))
                })
                .await
                .expect("request deadline");
                (id, length, cancel, result)
            });
        }
        let Some(result) = tasks.join_next().await else {
            break;
        };
        let (id, length, cancel, result) = result.unwrap();
        match result {
            Ok((times, output)) => {
                let mut compared_tokens = None;
                if cancel {
                    canceled += 1;
                } else {
                    if let Some(reference) = &reference {
                        let index = reference
                            .prompt_lengths
                            .iter()
                            .position(|&n| n == length)
                            .unwrap();
                        compared_tokens =
                            reference_compared_tokens(&output, &reference.allowed_outputs[index]);
                        assert!(
                            compared_tokens.is_some(),
                            "prompt {length} differs from independently measured unsplit outputs: {output:?}"
                        );
                    }
                    completed += 1;
                    tokens += output.len();
                    ttft.push(times[0]);
                    gaps.extend(times.windows(2).map(|pair| pair[1] - pair[0]));
                }
                records.push(json!({"id":id,"prompt_length":length,"canceled":cancel,
                    "times_ms":times,"output":output,
                    "reference_compared_tokens":compared_tokens}));
            }
            Err(status) if status.code() == Code::ResourceExhausted => {
                rejected += 1;
                // Rejection must not turn an overloaded test into a busy loop.
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            Err(status) => panic!("unexpected generation failure: {status}"),
        }
    }
    assert!(completed > 0 && !gaps.is_empty());
    if cancel_every > 0 {
        assert!(canceled > 0);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let result = json!({"addresses":addresses,"seconds":elapsed,"concurrency":concurrency,
        "arrival_ms":arrivals_ms,"cancel_every":cancel_every,"lengths":lengths,
        "output_tokens":output_tokens,"launched":launched,"completed":completed,
        "canceled":canceled,"rejected":rejected,"tokens":tokens,
        "output_tokens_per_second":f64::from(u32::try_from(tokens).unwrap()) / elapsed,
        "ttft_n":ttft.len(),"ttft_p50_ms":percentile(&mut ttft,50),
        "ttft_p99_ms":percentile(&mut ttft,99),"gap_n":gaps.len(),
        "gap_p50_ms":percentile(&mut gaps,50),"gap_p99_ms":percentile(&mut gaps,99),
        "reference_sources": reference.as_ref().map(|reference| &reference.sources),
        "reference_json": std::env::var("MACH_LOAD_REFERENCE_JSON").ok(),
        "records":records});
    let path = std::env::var("MACH_LOAD_OUTPUT").expect("MACH_LOAD_OUTPUT required");
    std::fs::write(path, serde_json::to_vec_pretty(&result).unwrap()).unwrap();
    println!("completed={completed} canceled={canceled} rejected={rejected} seconds={elapsed:.3}");
}

#[test]
fn reference_comparison_reports_only_the_matching_prefix() {
    let variants = vec![vec![1, 2], vec![1, 2, 3], vec![1, 2, 3, 4]];
    assert_eq!(reference_compared_tokens(&[1, 2, 3, 9], &variants), Some(3));
    assert_eq!(reference_compared_tokens(&[1, 2, 3, 4], &variants), Some(4));
    assert_eq!(reference_compared_tokens(&[9, 2, 3, 4], &variants), None);
}
