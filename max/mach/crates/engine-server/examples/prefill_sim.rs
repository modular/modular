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
//! Closed-loop load against a PP8 prefill export engine.
//!
//! Every request is an uncached prompt submitted as a `KvExport`. The engine
//! computes the prompt's KV, mints a handle and returns it on the terminal
//! message; no decoder reads the handle. Run the engine with
//! `MACH_ENGINE_SIM_KV_EXPORT_SINK=1` so minted exports settle immediately as
//! `no_import_sent` and export seats do not leak.
//!
//! Prompts are generated from a seeded xorshift generator: no tokenizer is in
//! the loop, lengths follow a weighted mixture, and each request uses its own
//! seeded pseudo-random token sequence to keep the HBM prefix cache cold.
//!
//! ```text
//! prefill_sim --endpoint http://[::1]:18090 --requests 96 --concurrency 64 \
//!     --len-mix 0.8:60000:140000,0.2:240000:320000 --out runs/c64
//! ```

use std::{
    collections::BTreeMap,
    error::Error,
    fmt::Write as _,
    io::{Read as _, Write as _},
    net::TcpStream,
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use engine_proto::{
    DisaggregationParams, GenerateRequest, GetModelInfoRequest, KvExport, ResetPrefixCacheRequest,
    disaggregation_params::Role, inference_engine_client::InferenceEngineClient,
};
use tonic::transport::{Channel, Endpoint};

/// One weighted slice of the prompt-length distribution.
#[derive(Clone, Copy)]
struct LenGroup {
    weight: f64,
    min: usize,
    max: usize,
}

struct Args {
    endpoint: String,
    requests: usize,
    warmup: usize,
    concurrency: usize,
    seed: u64,
    mix: Vec<LenGroup>,
    lease_ms: u32,
    out: String,
    metrics_address: Option<String>,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            endpoint: String::new(),
            // Warmup requests are excluded from the statistics.
            requests: 96,
            warmup: 8,
            concurrency: 64,
            seed: 42,
            // Shadow-shaped surge spread: mostly 60k-140k with a 240k-320k tail.
            mix: vec![
                LenGroup {
                    weight: 0.8,
                    min: 60_000,
                    max: 140_000,
                },
                LenGroup {
                    weight: 0.2,
                    min: 240_000,
                    max: 320_000,
                },
            ],
            lease_ms: 30_000,
            out: String::new(),
            metrics_address: None,
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--endpoint" => args.endpoint = value,
            "--requests" => {
                args.requests = value.parse().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--warmup" => {
                args.warmup = value.parse().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--concurrency" => {
                args.concurrency = value.parse().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--seed" => args.seed = value.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--lease-ms" => {
                args.lease_ms = value.parse().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--out" => args.out = value,
            "--metrics-address" => args.metrics_address = Some(value),
            "--len-mix" => args.mix = parse_mix(&value)?,
            other => return Err(format!("unknown flag {other}")),
        }
    }
    if args.endpoint.is_empty() || args.out.is_empty() {
        return Err("--endpoint and --out are required".into());
    }
    if args.concurrency == 0 || args.requests == 0 {
        return Err("--requests and --concurrency must be positive".into());
    }
    if args.requests.checked_add(args.warmup).is_none() {
        return Err("--requests plus --warmup is too large".into());
    }
    Ok(args)
}

fn parse_mix(spec: &str) -> Result<Vec<LenGroup>, String> {
    let mut groups = Vec::new();
    for part in spec.split(',') {
        let fields: Vec<&str> = part.split(':').collect();
        if fields.len() != 3 {
            return Err(format!("group {part} needs weight:min:max"));
        }
        let weight: f64 = fields[0]
            .parse()
            .map_err(|e| format!("weight in {part}: {e}"))?;
        let min: usize = fields[1]
            .parse()
            .map_err(|e| format!("minimum in {part}: {e}"))?;
        let max = fields[2]
            .parse()
            .map_err(|e| format!("maximum in {part}: {e}"))?;
        if max < min || max - min == usize::MAX || !weight.is_finite() || weight < 0.0 {
            return Err(format!("invalid group {part}"));
        }
        groups.push(LenGroup { weight, min, max });
    }
    let total: f64 = groups.iter().map(|g| g.weight).sum();
    if !total.is_finite() || total <= 0.0 {
        return Err("mixture needs a finite positive total weight".into());
    }
    for group in &mut groups {
        group.weight /= total;
    }
    Ok(groups)
}

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Builds whole KV pages plus the token the decode leg would recompute, using
/// an independent seeded pseudo-random sequence for each request.
fn prompt_tokens(args: &Args, index: usize, page_size: usize) -> Vec<i64> {
    let mut rng = args.seed
        ^ u64::try_from(index)
            .unwrap()
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ 0x2545_F491_4F6C_DD1D;
    let mut pick = f64::from(u32::try_from(xorshift(&mut rng) % 1_000_000).unwrap()) / 1_000_000.0;
    let mut group = args.mix.last().unwrap();
    for candidate in &args.mix {
        if pick < candidate.weight {
            group = candidate;
            break;
        }
        pick -= candidate.weight;
    }
    let span = u64::try_from(group.max - group.min).unwrap() + 1;
    let len = group.min + usize::try_from(xorshift(&mut rng) % span).unwrap();
    let len = (len / page_size) * page_size + 1;
    (0..len)
        .map(|_| 3 + i64::try_from(xorshift(&mut rng) % 30_000).unwrap())
        .collect()
}

#[derive(Debug)]
struct Outcome {
    index: usize,
    prompt_len: usize,
    send: Duration,
    end: Duration,
    ttft: Duration,
    cached: Option<u32>,
    error: Option<String>,
}

/// Runs one export request to its terminal message.
async fn export_once(
    client: &mut InferenceEngineClient<Channel>,
    tokens: &[i64],
    lease_ms: u32,
) -> Result<(Duration, Option<u32>), String> {
    let start = Instant::now();
    let request = GenerateRequest {
        token_ids: tokens[..tokens.len() - 1].to_vec(),
        max_new_tokens: 1,
        disaggregation: Some(DisaggregationParams {
            role: Some(Role::KvExport(KvExport {
                lease_ms,
                reservation: Vec::new(),
            })),
        }),
        ..Default::default()
    };
    let mut responses = client
        .generate(request)
        .await
        .map_err(|e| e.to_string())?
        .into_inner();
    while let Some(response) = responses.message().await.map_err(|e| e.to_string())? {
        if response.done {
            return Ok((start.elapsed(), response.cached_prompt_tokens));
        }
    }
    Err("the stream ended without a terminal message".into())
}

fn percentile(sorted: &[f64], percent: usize) -> f64 {
    assert!(percent <= 100);
    if sorted.is_empty() {
        return 0.0;
    }
    let n = sorted.len() - 1;
    // Split the product to avoid overflowing for large sample counts.
    let idx = n / 100 * percent + (n % 100 * percent + 50) / 100;
    sorted[idx]
}

/// Fetches `/metrics` and keeps the largest value seen for each pipeline series.
fn metrics_maxima(address: &str) -> Result<BTreeMap<String, u64>, Box<dyn Error>> {
    let mut socket = TcpStream::connect(address)?;
    socket.write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")?;
    let mut response = String::new();
    socket.read_to_string(&mut response)?;
    let body = response
        .split_once("\r\n\r\n")
        .ok_or("invalid metrics response")?
        .1;
    let mut maxima: BTreeMap<String, u64> = BTreeMap::new();
    for line in body.lines() {
        if !line.starts_with("max_pipeline_") && !line.starts_with("max_disagg_") {
            continue;
        }
        let Some((name, rest)) = line.split_once(' ') else {
            continue;
        };
        let value = rest.split_whitespace().next().unwrap_or("0");
        let Ok(value) = value.parse::<u64>() else {
            continue;
        };
        let short = name.split('{').next().unwrap_or(name);
        let entry = maxima.entry(short.to_owned()).or_insert(0);
        *entry = (*entry).max(value);
    }
    Ok(maxima)
}

async fn run_phase(
    args: &Arc<Args>,
    client: &InferenceEngineClient<Channel>,
    range: Range<usize>,
    page_size: usize,
) -> Result<Vec<Outcome>, tokio::task::JoinError> {
    let outcomes = Arc::new(Mutex::new(Vec::with_capacity(range.len())));
    let next = Arc::new(AtomicUsize::new(range.start));
    let started = Instant::now();

    let mut workers = Vec::with_capacity(args.concurrency);
    for _ in 0..args.concurrency {
        let mut client = client.clone();
        let next = Arc::clone(&next);
        let outcomes = Arc::clone(&outcomes);
        let args = Arc::clone(args);
        let end = range.end;
        workers.push(tokio::spawn(async move {
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                if index >= end {
                    break;
                }
                let tokens = prompt_tokens(&args, index, page_size);
                let send = started.elapsed();
                let outcome = match export_once(&mut client, &tokens, args.lease_ms).await {
                    Ok((ttft, cached)) => Outcome {
                        index,
                        prompt_len: tokens.len(),
                        send,
                        end: started.elapsed(),
                        ttft,
                        cached,
                        error: None,
                    },
                    Err(error) => Outcome {
                        index,
                        prompt_len: tokens.len(),
                        send,
                        end: started.elapsed(),
                        ttft: Duration::ZERO,
                        cached: None,
                        error: Some(error),
                    },
                };
                outcomes.lock().unwrap().push(outcome);
            }
        }));
    }
    for worker in workers {
        worker.await?;
    }

    Ok(Arc::try_unwrap(outcomes).unwrap().into_inner().unwrap())
}

async fn run_load(
    args: &Arc<Args>,
    client: &InferenceEngineClient<Channel>,
    page_size: usize,
) -> Result<Vec<Outcome>, tokio::task::JoinError> {
    let mut outcomes = run_phase(args, client, 0..args.warmup, page_size).await?;
    outcomes.extend(
        run_phase(
            args,
            client,
            args.warmup..args.warmup + args.requests,
            page_size,
        )
        .await?,
    );
    outcomes.sort_by_key(|outcome| outcome.index);
    Ok(outcomes)
}

// Aggregate token rates are approximate even when the integer count exceeds 2^53.
#[allow(clippy::cast_precision_loss)]
fn tokens_per_second(tokens: u64, window_s: f64) -> f64 {
    if window_s > 0.0 {
        tokens as f64 / window_s
    } else {
        0.0
    }
}

fn summarize(args: &Args, outcomes: &[Outcome]) -> (String, serde_json::Value) {
    let mut measured: Vec<f64> = Vec::with_capacity(args.requests);
    let mut tokens_in_window: u64 = 0;
    let mut failures = 0usize;
    let mut cached_requests = 0usize;
    let mut window_start = Duration::MAX;
    let mut window_end = Duration::ZERO;
    let mut lines = String::new();
    for o in outcomes {
        if let Some(error) = &o.error {
            failures += 1;
            writeln!(
                lines,
                "{{\"index\":{},\"prompt_len\":{},\"status\":\"error\",\"error\":{}}}",
                o.index,
                o.prompt_len,
                serde_json::to_string(error).unwrap_or_else(|_| "\"unknown\"".into())
            )
            .unwrap();
            continue;
        }
        writeln!(
            lines,
            "{{\"index\":{},\"prompt_len\":{},\"ttft_ms\":{:.3},\"cached_prompt_tokens\":{}}}",
            o.index,
            o.prompt_len,
            o.ttft.as_secs_f64() * 1e3,
            o.cached.unwrap_or(0)
        )
        .unwrap();
        if o.cached.unwrap_or(0) != 0 {
            cached_requests += 1;
        }
        if o.index >= args.warmup {
            measured.push(o.ttft.as_secs_f64() * 1e3);
            tokens_in_window += u64::try_from(o.prompt_len - 1).unwrap();
            window_start = window_start.min(o.send);
            window_end = window_end.max(o.end);
        }
    }
    measured.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let window_s = window_end.saturating_sub(window_start).as_secs_f64();
    let rate = tokens_per_second(tokens_in_window, window_s);

    let summary = serde_json::json!({
        "requests": args.requests,
        "warmup": args.warmup,
        "concurrency": args.concurrency,
        "seed": args.seed,
        "measured_requests": measured.len(),
        "failures": failures,
        "cached_requests": cached_requests,
        "prefill_tokens": tokens_in_window,
        "window_s": window_s,
        "prefill_tokens_per_s": rate,
        "ttft_ms": {
            "p50": percentile(&measured, 50),
            "p95": percentile(&measured, 95),
            "max": measured.last().copied().unwrap_or(0.0),
        },
    });

    (lines, summary)
}

async fn run(args: Args) -> Result<(), Box<dyn Error>> {
    let args = Arc::new(args);
    let mut endpoint = args.endpoint.clone();
    if let Some(rest) = endpoint.strip_prefix("grpc://") {
        endpoint = format!("http://{rest}");
    } else if !endpoint.starts_with("http://") && !endpoint.starts_with("https://") {
        endpoint = format!("http://{endpoint}");
    }
    let channel = Endpoint::from_shared(endpoint)?.connect().await?;
    let mut client = InferenceEngineClient::new(channel);
    let capabilities = client
        .get_model_info(GetModelInfoRequest {})
        .await?
        .into_inner()
        .disaggregation
        .filter(|caps| caps.kv_export)
        .ok_or("the replica does not support KV exports")?;
    let page_size = usize::try_from(capabilities.page_size)?;
    if page_size == 0 {
        return Err("the replica advertised a zero KV page size".into());
    }
    client
        .reset_prefix_cache(ResetPrefixCacheRequest {})
        .await
        .map_err(|e| format!("resetting prefix cache: {e}"))?;
    let outcomes = run_load(&args, &client, page_size).await?;
    let (lines, mut summary) = summarize(&args, &outcomes);
    summary["engine_stats"] = match &args.metrics_address {
        Some(address) => {
            // Exports retire asynchronously, and /metrics caches snapshots for two seconds.
            tokio::time::sleep(Duration::from_secs(3)).await;
            serde_json::to_value(metrics_maxima(address)?)?
        }
        None => serde_json::Value::Null,
    };
    let dir = std::path::Path::new(&args.out);
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("requests.jsonl"), lines)?;
    std::fs::write(
        dir.join("summary.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    let failures = outcomes
        .iter()
        .filter(|outcome| outcome.error.is_some())
        .count();
    if failures > 0 {
        return Err(format!("{failures} request(s) failed").into());
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    run(parse_args()?).await
}

#[cfg(test)]
mod tests {
    use engine_core::{
        AsyncTokenStream, EngineError, EngineHandle, RequestId, Submission, SubmitKind, TextSubmit,
        disagg::DisaggCapabilities,
    };
    use engine_proto::inference_engine_server::InferenceEngineServer;
    use engine_server::service::{InferenceServiceImpl, ModelInfo};
    use tokio::sync::{Semaphore, mpsc};
    use tokio_stream::wrappers::TcpListenerStream;

    use super::*;

    #[test]
    fn relative_weights_sample_both_groups_equally() {
        for spec in ["1:128:128,1:256:256", "0.25:128:128,0.25:256:256"] {
            let args = Args {
                mix: parse_mix(spec).unwrap(),
                ..Args::default()
            };
            let first = (0..2_000)
                .filter(|&index| prompt_tokens(&args, index, 128).len() == 129)
                .count();
            assert!((800..1_200).contains(&first), "{spec}: {first}");
        }
    }

    #[test]
    fn invalid_weights_are_rejected() {
        for spec in [
            "NaN:128:128",
            "inf:128:128",
            "-1:128:128",
            "0:128:128",
            "1e308:128:128,1e308:256:256",
        ] {
            assert!(parse_mix(spec).is_err(), "{spec}");
        }
        let args = Args {
            mix: parse_mix("0:128:128,1:256:256").unwrap(),
            ..Args::default()
        };
        assert!((0..100).all(|index| prompt_tokens(&args, index, 128).len() == 257));
    }

    #[test]
    fn summary_excludes_warmup_and_counts_only_exported_tokens() {
        let args = Args {
            warmup: 1,
            requests: 1,
            ..Args::default()
        };
        let outcomes = [
            Outcome {
                index: 0,
                prompt_len: 257,
                send: Duration::ZERO,
                end: Duration::from_secs(10),
                ttft: Duration::from_secs(10),
                cached: Some(0),
                error: None,
            },
            Outcome {
                index: 1,
                prompt_len: 129,
                send: Duration::ZERO,
                end: Duration::from_secs(2),
                ttft: Duration::from_secs(2),
                cached: Some(0),
                error: None,
            },
        ];
        let (_, summary) = summarize(&args, &outcomes);
        assert_eq!(summary["measured_requests"], 1);
        assert_eq!(summary["prefill_tokens"], 128);
        assert_eq!(summary["window_s"], 2.0);
        assert_eq!(summary["prefill_tokens_per_s"], 64.0);
        assert_eq!(summary["ttft_ms"]["p50"], 2_000.0);
    }

    struct GatedExporter {
        warmup: usize,
        submitted: AtomicUsize,
        finished: Arc<AtomicUsize>,
        starts: mpsc::UnboundedSender<usize>,
        gate: Arc<Semaphore>,
        page_size: u32,
        reject_request: Option<usize>,
    }

    impl EngineHandle for GatedExporter {
        fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
            let SubmitKind::Text(TextSubmit {
                disaggregation: Some(disaggregation),
                ..
            }) = request.kind
            else {
                unreachable!("the driver submits exports")
            };
            let tokens = request.tokens;
            let index = self.submitted.fetch_add(1, Ordering::SeqCst);
            if self.reject_request == Some(index) {
                self.finished.fetch_add(1, Ordering::SeqCst);
                return Err(EngineError::DisaggregationNotSupported);
            }
            if !tokens
                .len()
                .is_multiple_of(usize::try_from(self.page_size).unwrap())
            {
                return Err(EngineError::RequestNotSupported(
                    "expected whole KV pages".into(),
                ));
            }
            if index >= self.warmup {
                assert!(self.finished.load(Ordering::SeqCst) >= self.warmup);
            }
            self.starts.send(index).unwrap();
            let export = disaggregation.export().unwrap().clone();
            let stream = Arc::new(AsyncTokenStream::new(RequestId(
                u64::try_from(index).unwrap(),
            )));
            let output = Arc::clone(&stream);
            let gate = Arc::clone(&self.gate);
            let finished = Arc::clone(&self.finished);
            tokio::spawn(async move {
                gate.acquire().await.unwrap().forget();
                finished.fetch_add(1, Ordering::SeqCst);
                export.publish(Ok(Arc::from(&b"handle"[..])));
                output.mark_done();
            });
            Ok(stream)
        }

        fn disagg_capabilities(&self) -> Option<DisaggCapabilities> {
            Some(DisaggCapabilities {
                kv_export: true,
                kv_import: false,
                schema_version: 1,
                transport: "loopback".into(),
                compat_digest: vec![7; 32],
                tp_degree: 1,
                page_size: self.page_size,
                media: false,
                ..DisaggCapabilities::default()
            })
        }

        fn cancel(&self, _: RequestId) {}
        fn reset_prefix_cache(&self) -> Option<tokio::sync::oneshot::Receiver<usize>> {
            let (sender, receiver) = tokio::sync::oneshot::channel();
            sender.send(0).unwrap();
            Some(receiver)
        }
        fn vocab_size(&self) -> usize {
            0
        }
        fn max_seq_len(&self) -> usize {
            0
        }
    }

    #[tokio::test]
    async fn measured_requests_wait_for_every_warmup_response() {
        let args = Arc::new(Args {
            requests: 2,
            warmup: 8,
            concurrency: 64,
            mix: parse_mix("1:128:128").unwrap(),
            ..Args::default()
        });
        let (starts, mut started) = mpsc::unbounded_channel();
        let gate = Arc::new(Semaphore::new(0));
        let engine = Arc::new(GatedExporter {
            warmup: args.warmup,
            submitted: AtomicUsize::new(0),
            finished: Arc::new(AtomicUsize::new(0)),
            starts,
            gate: Arc::clone(&gate),
            page_size: 128,
            reject_request: None,
        });
        let (endpoint, server) = start_exporter(engine).await;
        let client = InferenceEngineClient::connect(endpoint).await.unwrap();
        let load = tokio::spawn(async move { run_load(&args, &client, 128).await.unwrap() });
        for _ in 0..8 {
            let index = tokio::time::timeout(Duration::from_secs(5), started.recv())
                .await
                .unwrap()
                .unwrap();
            assert!(index < 8);
        }
        assert!(started.try_recv().is_err());
        gate.add_permits(10);
        let outcomes = tokio::time::timeout(Duration::from_secs(5), load)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(outcomes.len(), 10);
        assert!(outcomes.iter().all(|outcome| outcome.error.is_none()));
        server.abort();
    }

    async fn start_exporter(
        engine: Arc<GatedExporter>,
    ) -> (
        String,
        tokio::task::JoinHandle<Result<(), tonic::transport::Error>>,
    ) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let service = InferenceServiceImpl::new(engine, 1, ModelInfo::default());
        let server = tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(InferenceEngineServer::new(service))
                .serve_with_incoming(TcpListenerStream::new(listener)),
        );
        (format!("http://{address}"), server)
    }

    #[tokio::test]
    async fn driver_uses_advertised_pages_and_preserves_reports_on_failure() {
        for (page_size, reject_request) in [(256, None), (256, Some(0)), (256, Some(1)), (0, None)]
        {
            let (starts, _started) = mpsc::unbounded_channel();
            let engine = Arc::new(GatedExporter {
                warmup: 1,
                submitted: AtomicUsize::new(0),
                finished: Arc::new(AtomicUsize::new(0)),
                starts,
                gate: Arc::new(Semaphore::new(2)),
                page_size,
                reject_request,
            });
            let (endpoint, server) = start_exporter(engine).await;
            let dir = std::env::temp_dir().join(format!(
                "mach-prefill-sim-{}-{page_size}-{reject_request:?}",
                std::process::id()
            ));
            let args = Args {
                endpoint,
                requests: 1,
                warmup: 1,
                concurrency: 1,
                mix: parse_mix("1:384:384").unwrap(),
                out: dir.to_str().unwrap().to_owned(),
                ..Args::default()
            };
            let result = run(args).await;
            if page_size == 0 {
                assert_eq!(
                    result.unwrap_err().to_string(),
                    "the replica advertised a zero KV page size"
                );
                server.abort();
                continue;
            }
            assert_eq!(result.is_err(), reject_request.is_some());
            if let Err(error) = result {
                assert_eq!(error.to_string(), "1 request(s) failed");
            }
            let summary: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(dir.join("summary.json")).unwrap())
                    .unwrap();
            assert_eq!(summary["failures"], usize::from(reject_request.is_some()));
            assert_eq!(
                summary["measured_requests"],
                usize::from(reject_request != Some(1))
            );
            let requests = std::fs::read_to_string(dir.join("requests.jsonl")).unwrap();
            assert_eq!(requests.lines().count(), 2);
            for line in requests.lines() {
                let request: serde_json::Value = serde_json::from_str(line).unwrap();
                assert_eq!(request["prompt_len"], 257);
            }
            std::fs::remove_dir_all(dir).unwrap();
            server.abort();
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn driver_waits_for_the_metrics_cache_to_refresh() {
        let registry = prometheus::Registry::new();
        let counter =
            prometheus::IntCounter::new("max_pipeline_test_total", "test exports").unwrap();
        registry.register(Box::new(counter.clone())).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let metrics_server = tokio::spawn(engine_telemetry::prometheus::serve(listener, registry));
        let scrape_address = address.clone();
        let before = tokio::task::spawn_blocking(move || metrics_maxima(&scrape_address).unwrap())
            .await
            .unwrap();
        assert_eq!(before["max_pipeline_test_total"], 0);
        counter.inc();

        let (starts, _started) = mpsc::unbounded_channel();
        let engine = Arc::new(GatedExporter {
            warmup: 0,
            submitted: AtomicUsize::new(0),
            finished: Arc::new(AtomicUsize::new(0)),
            starts,
            gate: Arc::new(Semaphore::new(1)),
            page_size: 128,
            reject_request: None,
        });
        let (endpoint, server) = start_exporter(engine).await;
        let dir = std::env::temp_dir().join(format!("mach-prefill-metrics-{}", std::process::id()));
        run(Args {
            endpoint,
            requests: 1,
            warmup: 0,
            concurrency: 1,
            mix: parse_mix("1:128:128").unwrap(),
            out: dir.to_str().unwrap().to_owned(),
            metrics_address: Some(address),
            ..Args::default()
        })
        .await
        .unwrap();
        let summary: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("summary.json")).unwrap())
                .unwrap();
        assert_eq!(summary["engine_stats"]["max_pipeline_test_total"], 1);
        std::fs::remove_dir_all(dir).unwrap();
        server.abort();
        metrics_server.abort();
    }
}
