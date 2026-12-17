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
//! Hands a chat prompt from a prefill engine (`--disagg-role export`) to a
//! decode engine (`--disagg-role import`), then compares its greedy output
//! with a colocated run from a cold prefix cache. Each round first clears both
//! engines' prefix caches. In two-turn mode, both imports finish before the
//! colocated runs clear the decode cache.
//!
//! ```text
//! disagg_smoke --prefill http://[host]:50051 --decode http://[host]:50051 \
//!   [--model nvidia/Gemma-4-31B-IT-NVFP4] [--facts 300] [--max-new 48] [--repeat 3] \
//!   [--fault stale|corrupt|mismatch|cancel] [--pause-ms 0] \
//!   [--turns 2 --turn-suffix-tokens 300 --decode-metrics 127.0.0.1:9090] \
//!   [--agg http://[host]:50051]
//! ```
//!
//! The prompt is a list of numbered facts followed by a question about one of
//! them, long enough to cross a sliding window, so a hand-off that dropped or
//! misplaced KV shows up as a wrong answer, not only as a token mismatch.
//!
//! `--fault` breaks each hand-off on purpose. Every fault but `cancel` must
//! still answer correctly, by computing the prompt locally (`imported=None`)
//! after rejecting the imported KV. Stream errors fail the smoke run:
//!
//! - `stale`: a 1 s lease that has expired before the import.
//! - `corrupt`: one handle byte flipped.
//! - `mismatch`: the handle sent with a different prompt's tokens.
//! - `cancel`: the import stream dropped as soon as it is accepted; the
//!   export must settle without the release RPC.
//!
//! `--pause-ms` waits between export and import, long enough to kill the
//! prefill engine and check that its dead pages fail the read cleanly.
//!
//! `--agg` also runs each prompt on an aggregated engine with no P/D role, from
//! a cold prefix cache, after the colocated run. Without `--prefill` and
//! `--decode` it runs only those prompts, so the aggregated engine can take
//! the pair's devices afterwards. With `MACH_ARGMAX_LOGITS_FILE` on each
//! engine, `max/mach/tools/logit-dump-compare` then compares the decode leg's
//! logits with the aggregated engine's. `--agg-split 1` first sends that
//! engine the prompt without its last token and then the whole prompt, so a
//! page-aligned prompt (`--prompt-tokens` one past a page multiple) computes
//! only its last token, as the decode leg does after an import.

use std::{
    error::Error,
    fmt::Write as _,
    time::{Duration, Instant},
};

use engine_proto::{
    DisaggregationParams, GenerateRequest, GetModelInfoRequest, KvExport, KvImport,
    ReleaseKvExportRequest, ReserveKvImportRequest, ResetPrefixCacheRequest,
    disaggregation_params::Role, inference_engine_client::InferenceEngineClient,
};
use tokenizer_models::{
    ChatTokenizer,
    cache::Config as TokenizerConfig,
    dispatch::{BuildMode, for_model},
    raw::{RawContent, RawMessage},
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tonic::transport::Channel;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    None,
    Stale,
    Corrupt,
    Mismatch,
    Cancel,
}

struct Args {
    prefill: String,
    decode: String,
    model: String,
    facts: usize,
    prompt_tokens: Option<usize>,
    max_new: i64,
    repeat: usize,
    turns: usize,
    turn_suffix_tokens: usize,
    decode_metrics: Option<String>,
    fault: Fault,
    pause: Duration,
    agg: Option<String>,
    agg_split: bool,
}

struct RoundResult {
    prompt: Vec<i64>,
    output: Option<Vec<i64>>,
    answer_ok: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        prefill: String::new(),
        decode: String::new(),
        model: "nvidia/Gemma-4-31B-IT-NVFP4".to_owned(),
        facts: 300,
        prompt_tokens: None,
        max_new: 48,
        repeat: 3,
        turns: 1,
        turn_suffix_tokens: 300,
        decode_metrics: None,
        fault: Fault::None,
        pause: Duration::ZERO,
        agg: None,
        agg_split: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--prefill" => args.prefill = value,
            "--decode" => args.decode = value,
            "--model" => args.model = value,
            "--facts" => args.facts = value.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--prompt-tokens" => {
                args.prompt_tokens = Some(value.parse().map_err(|e| format!("{flag}: {e}"))?);
            }
            "--max-new" => args.max_new = value.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--repeat" => args.repeat = value.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--turns" => args.turns = value.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--turn-suffix-tokens" => {
                args.turn_suffix_tokens = value.parse().map_err(|e| format!("{flag}: {e}"))?;
            }
            "--decode-metrics" => args.decode_metrics = Some(value),
            "--fault" => {
                args.fault = match value.as_str() {
                    "stale" => Fault::Stale,
                    "corrupt" => Fault::Corrupt,
                    "mismatch" => Fault::Mismatch,
                    "cancel" => Fault::Cancel,
                    other => return Err(format!("unknown fault {other}")),
                }
            }
            "--agg" => args.agg = Some(value),
            "--agg-split" => args.agg_split = value == "1",
            "--pause-ms" => {
                args.pause =
                    Duration::from_millis(value.parse().map_err(|e| format!("{flag}: {e}"))?);
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }
    let agg_only = args.agg.is_some() && args.prefill.is_empty() && args.decode.is_empty();
    if !agg_only && (args.prefill.is_empty() || args.decode.is_empty()) {
        return Err("--prefill and --decode are required without --agg".to_owned());
    }
    if agg_only && (args.turns != 1 || args.fault != Fault::None) {
        return Err("--agg alone runs one turn and no --fault".to_owned());
    }
    if args.turns != 1 && args.turns != 2 {
        return Err("--turns must be 1 or 2".to_owned());
    }
    if args.turns == 2 && (args.decode_metrics.is_none() || args.fault != Fault::None) {
        return Err("--turns 2 needs --decode-metrics and no --fault".to_owned());
    }
    Ok(args)
}

async fn import_bytes(address: &str, required: bool) -> Result<u64, Box<dyn Error>> {
    let mut socket = tokio::net::TcpStream::connect(address).await?;
    socket
        .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await?;
    let mut response = String::new();
    socket.read_to_string(&mut response).await?;
    let body = response
        .split_once("\r\n\r\n")
        .ok_or("invalid metrics response")?
        .1;
    parse_import_bytes(body, required)
}

fn parse_import_bytes(body: &str, required: bool) -> Result<u64, Box<dyn Error>> {
    const NAME: &str = "max_disagg_import_bytes_bytes_total";
    let mut total = 0u64;
    let mut found = false;
    for line in body.lines().filter(|line| {
        line.strip_prefix(NAME)
            .is_some_and(|suffix| suffix.starts_with('{') || suffix.starts_with(' '))
    }) {
        found = true;
        let value = line
            .split_whitespace()
            .last()
            .ok_or("missing metric value")?;
        total += value.parse::<u64>()?;
    }
    if required && !found {
        return Err(format!("{NAME} missing from metrics response").into());
    }
    Ok(total)
}

fn prompt(facts: usize, nonce: usize) -> (String, String) {
    const COLORS: [&str; 7] = ["red", "green", "blue", "amber", "violet", "gray", "teal"];
    const THINGS: [&str; 7] = ["kite", "lamp", "boat", "drum", "vase", "bell", "coat"];
    let mut text = String::from("Read the facts, then answer the question.\n\n");
    for i in 0..facts {
        let color = COLORS[(i * 3 + nonce) % COLORS.len()];
        let thing = THINGS[(i * 5 + nonce) % THINGS.len()];
        let _ = writeln!(
            text,
            "Fact {i}: locker {} holds a {color} {thing}.",
            1000 + i * 7
        );
    }
    let asked = facts * 2 / 5;
    let expected = format!(
        "{} {}",
        COLORS[(asked * 3 + nonce) % COLORS.len()],
        THINGS[(asked * 5 + nonce) % THINGS.len()]
    );
    let _ = write!(
        text,
        "\nQuestion: what does locker {} hold? Answer with the color and the object only.",
        1000 + asked * 7
    );
    (text, expected)
}

async fn stream(
    client: &mut InferenceEngineClient<Channel>,
    request: GenerateRequest,
) -> Result<(Vec<i64>, engine_proto::GenerateResponse, Option<f64>), Box<dyn Error>> {
    let start = Instant::now();
    let mut responses = client.generate(request).await?.into_inner();
    let mut tokens = Vec::new();
    let mut first = None;
    while let Some(response) = responses.message().await? {
        if response.done {
            return Ok((tokens, response, first));
        }
        first.get_or_insert_with(|| start.elapsed().as_secs_f64() * 1e3);
        tokens.push(response.token);
    }
    Err("the stream ended without a terminal message".into())
}

fn text(tokenizer: &tokenizer_models::dispatch::FamilyTokenizer, tokens: &[i64]) -> String {
    let ids: Vec<u32> = tokens
        .iter()
        .filter_map(|&t| u32::try_from(t).ok())
        .collect();
    tokenizer.decode_raw(&ids).map_or_else(
        |_| format!("{ids:?}"),
        |b| String::from_utf8_lossy(&b).into_owned(),
    )
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    let mut tokenizer = for_model(&args.model, TokenizerConfig::default(), BuildMode::Auto)?;
    if args.prefill.is_empty() {
        return run_agg_only(&args, &mut tokenizer).await;
    }
    let mut prefill = InferenceEngineClient::connect(args.prefill.clone()).await?;
    let mut decode = InferenceEngineClient::connect(args.decode.clone()).await?;
    let mut agg = connect_agg(&args).await?;

    let p_caps = prefill
        .get_model_info(GetModelInfoRequest {})
        .await?
        .into_inner()
        .disaggregation
        .ok_or("the prefill engine reports no disaggregation role")?;
    let d_caps = decode
        .get_model_info(GetModelInfoRequest {})
        .await?
        .into_inner()
        .disaggregation
        .ok_or("the decode engine reports no disaggregation role")?;
    println!(
        "prefill: export={} transport={} tp={} | decode: import={} transport={} tp={} | digest match: {}",
        p_caps.kv_export,
        p_caps.transport,
        p_caps.tp_degree,
        d_caps.kv_import,
        d_caps.transport,
        d_caps.tp_degree,
        p_caps.compat_digest == d_caps.compat_digest,
    );

    let mut agree = 0;
    let mut correct = 0;
    for round in 0..args.repeat {
        reset_prefix_caches(&mut prefill, &mut decode).await?;
        let mut prior = None;
        let mut results = Vec::with_capacity(args.turns);
        for turn in 0..args.turns {
            let before = if let Some(address) = &args.decode_metrics {
                Some(import_bytes(address, false).await?)
            } else {
                None
            };
            let result = run_round(
                &args,
                round,
                prior.as_ref(),
                &mut tokenizer,
                &mut prefill,
                &mut decode,
                d_caps.schema_version >= 2,
            )
            .await?;
            if let (Some(before), Some(address)) = (before, &args.decode_metrics) {
                tokio::time::sleep(Duration::from_millis(2200)).await;
                println!(
                    "round {round} turn {}: max_disagg_import_bytes_bytes_total delta={}",
                    turn + 1,
                    import_bytes(address, true).await?.saturating_sub(before)
                );
            }
            prior = result
                .output
                .as_ref()
                .map(|output| (result.prompt.clone(), output.clone()));
            results.push(result);
        }
        for (turn, result) in results.iter().enumerate() {
            let same = if args.fault == Fault::Mismatch {
                true
            } else if let Some(output) = &result.output {
                let (local, local_first) =
                    colocated(&mut decode, &result.prompt, args.max_new).await?;
                let same = *output == local;
                println!(
                    "round {round} turn {}: local_ttft={:.1}ms same={same}",
                    turn + 1,
                    local_first.unwrap_or(0.0)
                );
                if !same {
                    println!("  local:    {:?}", text(&tokenizer, &local));
                }
                if let Some(agg) = agg.as_mut() {
                    let label = format!("round {round} turn {}", turn + 1);
                    agg_round(agg, &tokenizer, result, output, args.max_new, &label).await?;
                }
                same
            } else {
                true
            };
            agree += usize::from(same);
            correct += usize::from(result.answer_ok);
        }
    }
    let runs = args.repeat * args.turns;
    println!("summary: {agree}/{runs} identical to colocated, {correct}/{runs} answered correctly");
    verify_rounds(correct, runs)?;
    verify_rounds(agree, runs)?;
    Ok(())
}

async fn connect_agg(
    args: &Args,
) -> Result<Option<InferenceEngineClient<Channel>>, Box<dyn Error>> {
    Ok(match args.agg.clone() {
        Some(address) => Some(InferenceEngineClient::connect(address).await?),
        None => None,
    })
}

/// Runs a hand-off's prompt on the aggregated engine and reports whether its
/// greedy output matches the decode leg's.
async fn agg_round(
    agg: &mut InferenceEngineClient<Channel>,
    tokenizer: &tokenizer_models::dispatch::FamilyTokenizer,
    result: &RoundResult,
    output: &[i64],
    max_new_tokens: i64,
    label: &str,
) -> Result<(), Box<dyn Error>> {
    let (aggregated, _) = colocated(agg, &result.prompt, max_new_tokens).await?;
    let same = output == aggregated;
    println!("{label}: agg same={same}");
    if !same {
        println!("  agg:      {:?}", text(tokenizer, &aggregated));
    }
    Ok(())
}

/// Runs each round's prompt on the aggregated engine alone, as the colocated
/// leg would, and checks the answer.
async fn run_agg_only(
    args: &Args,
    tokenizer: &mut tokenizer_models::dispatch::FamilyTokenizer,
) -> Result<(), Box<dyn Error>> {
    let address = args.agg.clone().ok_or("--agg is required")?;
    let mut agg = InferenceEngineClient::connect(address).await?;
    let mut correct = 0;
    for round in 0..args.repeat {
        let (tokens, expected) = round_tokens(args, round, tokenizer)?;
        let (output, first) = if args.agg_split {
            let (_, _) = colocated(&mut agg, &tokens[..tokens.len() - 1], 1).await?;
            let (output, _, first) = stream(
                &mut agg,
                GenerateRequest {
                    token_ids: tokens.clone(),
                    max_new_tokens: args.max_new,
                    temperature: Some(0.0),
                    ..Default::default()
                },
            )
            .await?;
            (output, first)
        } else {
            colocated(&mut agg, &tokens, args.max_new).await?
        };
        let answer = text(tokenizer, &output);
        let ok = answer.to_lowercase().contains(&expected);
        println!(
            "round {round}: agg prompt={} ttft={:.1}ms answer_ok={ok} {answer:?}",
            tokens.len(),
            first.unwrap_or(0.0)
        );
        correct += usize::from(ok);
    }
    println!("summary: {correct}/{} answered correctly", args.repeat);
    verify_rounds(correct, args.repeat)?;
    Ok(())
}

fn verify_rounds(correct: usize, rounds: usize) -> Result<(), String> {
    if rounds == 0 || correct != rounds {
        return Err(format!("{correct}/{rounds} smoke rounds passed"));
    }
    Ok(())
}

fn verify_import(
    fault: Fault,
    pause: Duration,
    imported: Option<u32>,
    cached: Option<u32>,
    tokens: usize,
) -> Result<(), String> {
    if fault == Fault::None
        && pause.is_zero()
        && imported.and_then(|n| n.checked_add(cached.unwrap_or(0)))
            != u32::try_from(tokens - 1).ok()
    {
        return Err(format!(
            "clean import transferred {imported:?} and cached {cached:?} tokens; expected {}",
            tokens - 1
        ));
    }
    Ok(())
}

fn round_tokens(
    args: &Args,
    round: usize,
    tokenizer: &mut tokenizer_models::dispatch::FamilyTokenizer,
) -> Result<(Vec<i64>, String), Box<dyn Error>> {
    let (question, expected) = prompt(args.facts, round);
    let mut tokens = chat_tokens(tokenizer, &question)?;
    if let Some(target) = args.prompt_tokens {
        let padding = target
            .checked_sub(tokens.len())
            .ok_or("prompt exceeds requested length; reduce --facts")?;
        let empty = chat_tokens(tokenizer, "")?;
        let insertion = tokens
            .iter()
            .zip(&empty)
            .take_while(|(a, b)| a == b)
            .count();
        let newline = *tokenizer
            .encode_text("\n")
            .map_err(|code| format!("encode_text: {code}"))?
            .first()
            .ok_or("newline has no token")?;
        tokens.splice(
            insertion..insertion,
            std::iter::repeat_n(i64::from(newline), padding),
        );
    }
    Ok((tokens, expected))
}

/// Clears both engines' prefix caches. A page an earlier round cached on the
/// prefill engine would change how it chunks the prompt, so the decode leg's
/// logits would no longer match the aggregated control's.
async fn reset_prefix_caches(
    prefill: &mut InferenceEngineClient<Channel>,
    decode: &mut InferenceEngineClient<Channel>,
) -> Result<(), Box<dyn Error>> {
    for engine in [prefill, decode] {
        engine
            .reset_prefix_cache(ResetPrefixCacheRequest {})
            .await?;
    }
    Ok(())
}

async fn colocated(
    decode: &mut InferenceEngineClient<Channel>,
    tokens: &[i64],
    max_new_tokens: i64,
) -> Result<(Vec<i64>, Option<f64>), Box<dyn Error>> {
    decode
        .reset_prefix_cache(ResetPrefixCacheRequest {})
        .await?;
    let (tokens, _, first) = stream(
        decode,
        GenerateRequest {
            token_ids: tokens.to_vec(),
            max_new_tokens,
            temperature: Some(0.0),
            ..Default::default()
        },
    )
    .await?;
    Ok((tokens, first))
}

async fn reserve_import(
    decode: &mut InferenceEngineClient<Channel>,
    args: &Args,
    round: usize,
    tokenizer: &mut tokenizer_models::dispatch::FamilyTokenizer,
    tokens: &[i64],
    reserved: bool,
) -> Result<Vec<u8>, Box<dyn Error>> {
    if !reserved {
        return Ok(Vec::new());
    }
    let token_ids = if args.fault == Fault::Mismatch {
        let (other, _) = prompt(args.facts, round + 1_000);
        chat_tokens(tokenizer, &other)?
    } else {
        tokens.to_vec()
    };
    Ok(decode
        .reserve_kv_import(ReserveKvImportRequest {
            token_ids,
            max_new_tokens: u32::try_from(args.max_new)?,
            lease_ms: 30_000,
            structured_output: None,
        })
        .await?
        .into_inner()
        .reservation)
}

/// One hand-off; the caller runs colocated comparisons after all turns land.
#[allow(clippy::too_many_lines)]
async fn run_round(
    args: &Args,
    round: usize,
    prior: Option<&(Vec<i64>, Vec<i64>)>,
    tokenizer: &mut tokenizer_models::dispatch::FamilyTokenizer,
    prefill: &mut InferenceEngineClient<Channel>,
    decode: &mut InferenceEngineClient<Channel>,
    reserved: bool,
) -> Result<RoundResult, Box<dyn Error>> {
    let turn = usize::from(prior.is_some());
    let (tokens, expected) = turn_tokens(args, round, prior, tokenizer)?;
    let l = tokens.len();

    let lease_ms = if args.fault == Fault::Stale {
        1_000
    } else {
        30_000
    };
    let start = Instant::now();
    let reservation = reserve_import(decode, args, round, tokenizer, &tokens, reserved).await?;
    let (_, export, _) = stream(
        prefill,
        GenerateRequest {
            token_ids: tokens[..l - 1].to_vec(),
            max_new_tokens: 1,
            disaggregation: Some(DisaggregationParams {
                role: Some(Role::KvExport(KvExport {
                    lease_ms,
                    reservation: reservation.clone(),
                })),
            }),
            ..Default::default()
        },
    )
    .await?;
    let export_ms = start.elapsed().as_secs_f64() * 1e3;

    if args.fault == Fault::Stale {
        tokio::time::sleep(Duration::from_millis(2_500)).await;
    }
    if !args.pause.is_zero() {
        println!(
            "round {round}: export held, pausing {:?} before the import",
            args.pause
        );
        tokio::time::sleep(args.pause).await;
    }
    let (mut import, import_expected) = import_request(
        args,
        round,
        tokenizer,
        &tokens,
        &expected,
        export.kv_handle.clone(),
    )?;
    if let Some(Role::KvImport(import)) = import
        .disaggregation
        .as_mut()
        .and_then(|params| params.role.as_mut())
    {
        import.reservation = reservation;
    }
    let release = ReleaseKvExportRequest {
        reservation: Vec::new(),
        no_import_sent: false,
        kv_handle: export.kv_handle.clone(),
    };

    if args.fault == Fault::Cancel {
        drop(decode.generate(import).await?);
        tokio::time::sleep(Duration::from_secs(2)).await;
        let released = release_export(prefill, release).await;
        println!(
            "round {round}: L={l} cancelled import, release_rpc_released={released} \
             (false means the export settled on its own)"
        );
        return Ok(RoundResult {
            prompt: tokens,
            output: None,
            answer_ok: released == "false",
        });
    }

    let (pd, terminal, pd_first) = match stream(decode, import).await {
        Ok(streamed) => streamed,
        Err(err) => {
            let released = release_export(prefill, release).await;
            println!("round {round}: L={l} import refused: {err} release_rpc_released={released}");
            return Err(err);
        }
    };
    let pd_ttft = export_ms + pd_first.unwrap_or(0.0);
    let released = release_export(prefill, release).await;

    verify_import(
        args.fault,
        args.pause,
        terminal.imported_prompt_tokens,
        terminal.cached_prompt_tokens,
        l,
    )?;
    let pd_text = text(tokenizer, &pd);
    let right = pd_text.to_lowercase().contains(&import_expected);
    println!(
        "round {round} turn {}: L={l} handle={}B export={export_ms:.1}ms imported_prompt_tokens={:?} decode_cached={:?} \
         pd_ttft={pd_ttft:.1}ms release_rpc_released={released} answer_ok={right}",
        turn + 1,
        export.kv_handle.len(),
        terminal.imported_prompt_tokens,
        terminal.cached_prompt_tokens,
    );
    println!("  expected: {import_expected}");
    println!("  p/d:      {pd_text:?}");
    Ok(RoundResult {
        prompt: tokens,
        output: Some(pd),
        answer_ok: right,
    })
}

fn turn_tokens(
    args: &Args,
    round: usize,
    prior: Option<&(Vec<i64>, Vec<i64>)>,
    tokenizer: &mut tokenizer_models::dispatch::FamilyTokenizer,
) -> Result<(Vec<i64>, String), Box<dyn Error>> {
    let (mut tokens, expected) = round_tokens(args, round, tokenizer)?;
    if let Some((previous_prompt, previous_output)) = prior {
        let mut continuation = previous_prompt.clone();
        continuation.extend(previous_output);
        let question = format!(
            "\nUser: What does locker {} hold? Answer with the color and object.\n",
            1000 + (args.facts * 2 / 5) * 7
        );
        let message = tokenizer
            .encode_text(&question)
            .map_err(|code| format!("encode_text: {code}"))?;
        let padding = args
            .turn_suffix_tokens
            .checked_sub(message.len())
            .ok_or("turn suffix is shorter than its question")?;
        let newline = *tokenizer
            .encode_text("\n")
            .map_err(|code| format!("encode_text: {code}"))?
            .first()
            .ok_or("newline has no token")?;
        continuation.extend(std::iter::repeat_n(i64::from(newline), padding));
        continuation.extend(message.iter().map(|&t| i64::from(t)));
        tokens = continuation;
    }
    Ok((tokens, expected))
}

/// The release RPC's answer, or why there was none: a prefill engine killed
/// during `--pause-ms` cannot answer, and the round still reports its import.
async fn release_export(
    prefill: &mut InferenceEngineClient<Channel>,
    request: ReleaseKvExportRequest,
) -> String {
    match prefill.release_kv_export(request).await {
        Ok(response) => response.into_inner().released.to_string(),
        Err(status) => format!("unreachable({:?})", status.code()),
    }
}

/// The import leg of a round, with `args.fault` applied, and the answer it
/// should give.
fn import_request(
    args: &Args,
    round: usize,
    tokenizer: &mut tokenizer_models::dispatch::FamilyTokenizer,
    tokens: &[i64],
    expected: &str,
    mut handle: Vec<u8>,
) -> Result<(GenerateRequest, String), Box<dyn Error>> {
    if args.fault == Fault::Corrupt {
        let mid = handle.len() / 2;
        handle[mid] ^= 0xff;
    }
    let (token_ids, expected) = if args.fault == Fault::Mismatch {
        let (other, other_expected) = prompt(args.facts, round + 1_000);
        (chat_tokens(tokenizer, &other)?, other_expected)
    } else {
        (tokens.to_vec(), expected.to_owned())
    };
    let request = GenerateRequest {
        token_ids,
        max_new_tokens: args.max_new,
        temperature: Some(0.0),
        disaggregation: Some(DisaggregationParams {
            role: Some(Role::KvImport(KvImport {
                kv_handle: handle,
                reservation: Vec::new(),
            })),
        }),
        ..Default::default()
    };
    Ok((request, expected))
}

fn chat_tokens(
    tokenizer: &mut tokenizer_models::dispatch::FamilyTokenizer,
    question: &str,
) -> Result<Vec<i64>, Box<dyn Error>> {
    let raw = [RawMessage {
        role: "user",
        content: Some(RawContent::Text(question)),
        name: None,
        reasoning_content: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }];
    Ok(tokenizer
        .encode_chat(&raw, None, true, None)
        .map_err(|code| format!("encode_chat failed: {code}"))?
        .iter()
        .map(|&t| i64::from(t))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_bytes_uses_the_exported_name_and_all_model_labels() {
        let body = "# HELP max_disagg_import_bytes_bytes_total import bytes\n\
max_disagg_import_bytes_bytes_total{model=\"a\"} 11\n\
max_disagg_import_bytes_bytes_total{model=\"b\"} 13\n";
        assert_eq!(parse_import_bytes(body, true).unwrap(), 24);
        assert_eq!(parse_import_bytes("", false).unwrap(), 0);
        assert!(parse_import_bytes("max_disagg_import_bytes_total 24\n", true).is_err());
    }

    #[test]
    fn failed_or_empty_smoke_runs_are_errors() {
        assert!(verify_rounds(2, 3).is_err());
        assert!(verify_rounds(0, 0).is_err());
        assert!(verify_rounds(3, 3).is_ok());
    }

    #[test]
    fn a_clean_round_requires_the_whole_exported_prompt() {
        for imported in [None, Some(0), Some(8)] {
            assert!(verify_import(Fault::None, Duration::ZERO, imported, Some(0), 10).is_err());
        }
        assert!(verify_import(Fault::None, Duration::ZERO, Some(9), None, 10).is_ok());
        assert!(verify_import(Fault::None, Duration::ZERO, Some(5), Some(4), 10).is_ok());
        assert!(verify_import(Fault::Corrupt, Duration::ZERO, None, None, 10).is_ok());
        assert!(verify_import(Fault::None, Duration::from_millis(1), None, None, 10).is_ok());
    }
}
