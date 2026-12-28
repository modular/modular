//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

use engine_core::{RequestId, StreamError, SubmitKind, TextSubmit};
use futures_util::StreamExt;

use super::*;

#[derive(Default)]
struct ScriptedEngine {
    tokens: Vec<i64>,
    failure: Option<StreamError>,
    leave_open: bool,
    reject: Option<EngineError>,
    stopped: AtomicBool,
    cancelled: AtomicBool,
    sampling: Mutex<Option<SamplerOverrides>>,
    max_new_tokens: Mutex<Option<usize>>,
    prompt: Mutex<Option<Vec<i64>>>,
    min_new_tokens: Mutex<Option<usize>>,
    grammar: Mutex<Option<String>>,
    cache_salt: Mutex<Option<String>>,
    vocab_size: usize,
    max_seq_len: usize,
    /// What admission records on the request's tracker.
    cached_prompt_tokens: Option<usize>,
    /// What the scheduler records on the request's tracker when it ends.
    finish_reason: Option<RequestFinishReason>,
    prefix_cache: bool,
}

impl EngineHandle for ScriptedEngine {
    fn submit(&self, request: Submission<'_>) -> Result<Arc<AsyncTokenStream>, EngineError> {
        let TextSubmit {
            max_new_tokens,
            min_new_tokens,
            sampling,
            grammar,
            cache_salt,
            ..
        } = match request.kind {
            SubmitKind::Text(text) => text,
            kind => return Err(kind.unsupported()),
        };
        if let Some(err) = &self.reject {
            return Err(err.clone());
        }
        *self.grammar.lock().unwrap() = grammar.map(|spec| spec.grammar);
        *self.cache_salt.lock().unwrap() = cache_salt;
        *self.sampling.lock().unwrap() = Some(sampling);
        *self.max_new_tokens.lock().unwrap() = Some(max_new_tokens);
        *self.prompt.lock().unwrap() = Some(request.tokens.to_vec());
        if let (Some(tracker), Some(cached)) = (&request.tracker, self.cached_prompt_tokens) {
            tracker.record_cached_prompt_tokens(cached);
        }
        if let (Some(tracker), Some(reason)) = (&request.tracker, self.finish_reason) {
            tracker.record_finish_reason(reason);
        }
        *self.min_new_tokens.lock().unwrap() = min_new_tokens;
        let stream = Arc::new(AsyncTokenStream::new(RequestId(7)));
        for &token in &self.tokens {
            stream.push_token(token).unwrap();
        }
        match (&self.failure, self.leave_open) {
            (Some(failure), _) => stream.fail(failure.clone()),
            (None, false) => stream.mark_done(),
            (None, true) => {}
        }
        Ok(stream)
    }

    fn cancel(&self, _id: RequestId) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn is_serving(&self) -> bool {
        !self.stopped.load(Ordering::SeqCst)
    }

    fn reset_prefix_cache(&self) -> Option<tokio::sync::oneshot::Receiver<usize>> {
        self.prefix_cache.then(|| tokio::sync::oneshot::channel().1)
    }
}

fn engine(tokens: &[i64]) -> ScriptedEngine {
    ScriptedEngine {
        tokens: tokens.to_vec(),
        ..ScriptedEngine::default()
    }
}

fn greedy() -> Fields {
    Fields::from([
        ("num_tokens".to_owned(), CascadeValueType::Int(16)),
        ("temperature".to_owned(), CascadeValueType::Float(0.0)),
        ("top_k".to_owned(), CascadeValueType::None),
    ])
}

fn worker(engine: &Arc<ScriptedEngine>) -> Arc<MachModelWorker> {
    Arc::new(MachModelWorker::with_engine(
        Arc::clone(engine) as Arc<dyn EngineHandle>,
        false,
        true,
        None,
        None,
    ))
}

fn penalty_worker(engine: &Arc<ScriptedEngine>) -> Arc<MachModelWorker> {
    Arc::new(MachModelWorker::with_engine(
        Arc::clone(engine) as Arc<dyn EngineHandle>,
        true,
        true,
        None,
        None,
    ))
}

async fn decode(worker: &Arc<MachModelWorker>, options: Fields) -> Vec<WorkerResult> {
    let args = vec![
        CascadeValueType::Dict(options),
        CascadeValueType::IntArray(vec![1, 2]),
    ];
    worker.call_stream_async("decode", args).collect().await
}

/// The generated tokens, skipping the metadata packet.
fn tokens(items: &[WorkerResult]) -> Vec<i64> {
    items
        .iter()
        .flat_map(|item| match item {
            Ok(CascadeValueType::IntArray(ids)) => ids.clone(),
            Ok(value) if StreamMetadata::from_value(value).is_some() => Vec::new(),
            other => panic!("expected a token batch, got {other:?}"),
        })
        .collect()
}

/// The metadata packet `item` holds.
fn metadata(item: &WorkerResult) -> StreamMetadata {
    let packet = item.as_ref().ok().and_then(StreamMetadata::from_value);
    packet.unwrap_or_else(|| panic!("expected the metadata packet, got {item:?}"))
}

#[tokio::test(flavor = "multi_thread")]
async fn streams_tokens_in_order() {
    let items = decode(&worker(&Arc::new(engine(&[5, 6, 7]))), greedy()).await;
    assert_eq!(tokens(&items), [5, 6, 7]);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_metadata_packet_leads_the_stream() {
    let engine = Arc::new(ScriptedEngine {
        cached_prompt_tokens: Some(12),
        ..engine(&[5, 6])
    });
    let items = decode(&worker(&engine), greedy()).await;
    let (first, batches) = items.split_first().unwrap();
    assert_eq!(metadata(first).cached_prompt_tokens, Some(12));
    assert_eq!(tokens(batches), [5, 6]);
    assert!(batches
        .iter()
        .all(|item| matches!(item, Ok(CascadeValueType::IntArray(_)))));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_empty_generation_streams_only_the_metadata_packet() {
    let items = decode(&worker(&Arc::new(engine(&[]))), greedy()).await;
    let [item] = items.as_slice() else {
        panic!("one item: {items:?}");
    };
    assert_eq!(metadata(item), StreamMetadata::default());
}

#[tokio::test(flavor = "multi_thread")]
async fn the_finish_reason_trails_the_tokens() {
    let engine = Arc::new(ScriptedEngine {
        cached_prompt_tokens: Some(3),
        finish_reason: Some(RequestFinishReason::Length),
        ..engine(&[5, 6])
    });
    let items = decode(&worker(&engine), greedy()).await;
    let [lead, batch, trail] = items.as_slice() else {
        panic!("lead, batch, trail: {items:?}");
    };
    assert_eq!(metadata(lead).finish_reason, None);
    assert_eq!(tokens(std::slice::from_ref(batch)), [5, 6]);
    assert_eq!(
        metadata(trail),
        StreamMetadata {
            cached_prompt_tokens: Some(3),
            finish_reason: Some(FinishReason::Length),
        }
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn an_empty_generation_reports_its_finish_reason_in_one_packet() {
    let engine = Arc::new(ScriptedEngine {
        finish_reason: Some(RequestFinishReason::Stop),
        ..engine(&[])
    });
    let items = decode(&worker(&engine), greedy()).await;
    let [item] = items.as_slice() else {
        panic!("one item: {items:?}");
    };
    assert_eq!(metadata(item).finish_reason, Some(FinishReason::Stop));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_stream_reports_no_finish_reason() {
    let engine = Arc::new(ScriptedEngine {
        failure: Some(StreamError::DecodeStalled("no token".to_owned())),
        finish_reason: Some(RequestFinishReason::Length),
        ..engine(&[5])
    });
    let items = decode(&worker(&engine), greedy()).await;
    assert!(items.last().unwrap().is_err());
    assert!(items
        .iter()
        .filter_map(|item| item.as_ref().ok())
        .filter_map(StreamMetadata::from_value)
        .all(|packet| packet.finish_reason.is_none()));
}

#[tokio::test(flavor = "multi_thread")]
async fn stream_error_follows_its_tokens() {
    let engine = Arc::new(ScriptedEngine {
        failure: Some(StreamError::DecodeStalled("no token".to_owned())),
        ..engine(&[5, 6])
    });
    let items = decode(&worker(&engine), greedy()).await;
    let (error, delivered) = items.split_last().unwrap();
    assert_eq!(tokens(delivered), [5, 6]);
    assert!(error.as_ref().unwrap_err().to_string().contains("no token"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_caused_admission_error_is_a_refusal() {
    let engine = Arc::new(ScriptedEngine {
        reject: Some(EngineError::SamplingUnsupported),
        ..engine(&[5])
    });
    let items = decode(&worker(&engine), greedy()).await;
    assert!(refusal(&items).1.contains("temperature"));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_engine_caused_admission_error_is_a_failure() {
    let engine = Arc::new(ScriptedEngine {
        reject: Some(EngineError::EngineShuttingDown),
        ..engine(&[5])
    });
    let items = decode(&worker(&engine), greedy()).await;
    assert!(matches!(error(&items), WorkerError::Failed(_)));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_full_queue_is_named_for_the_routes_429() {
    let engine = Arc::new(ScriptedEngine {
        reject: Some(EngineError::QueueFull {
            queued: 4,
            max_queue_size: 4,
        }),
        ..engine(&[5])
    });
    let items = decode(&worker(&engine), greedy()).await;
    assert!(
        matches!(error(&items), WorkerError::Failed(message) if message.starts_with(QUEUE_FULL)),
        "{:?}",
        error(&items)
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn stopped_resolves_once_the_engine_stops_serving() {
    let engine = Arc::new(engine(&[]));
    let worker = worker(&engine);
    let mut stopped = worker.stopped();
    let wait = tokio::time::timeout(3 * ENGINE_WATCH_PERIOD, &mut stopped).await;
    assert!(wait.is_err(), "resolved while serving");
    engine.stopped.store(true, Ordering::SeqCst);
    assert_eq!(stopped.await, "the Mach engine stopped serving");
}

#[tokio::test(flavor = "multi_thread")]
async fn stopped_does_not_keep_the_engine_alive() {
    let engine = Arc::new(engine(&[]));
    let stopped = worker(&engine).stopped();
    drop(engine);
    assert_eq!(stopped.await, "the Mach engine was dropped");
}

#[tokio::test(flavor = "multi_thread")]
async fn dropping_an_unfinished_stream_cancels() {
    let engine = Arc::new(ScriptedEngine {
        leave_open: true,
        ..engine(&[5, 6])
    });
    let worker = worker(&engine);
    let args = vec![
        CascadeValueType::Dict(greedy()),
        CascadeValueType::IntArray(vec![1]),
    ];
    // The metadata packet, then the first batch.
    let read: Vec<WorkerResult> = worker
        .call_stream_async("decode", args)
        .take(2)
        .collect()
        .await;
    assert_eq!(tokens(&read), [5, 6]);
    assert!(engine.cancelled.load(Ordering::SeqCst));
}

#[tokio::test(flavor = "multi_thread")]
async fn dropping_a_stream_waiting_for_its_first_token_cancels() {
    let engine = Arc::new(ScriptedEngine {
        leave_open: true,
        ..engine(&[])
    });
    let args = vec![
        CascadeValueType::Dict(greedy()),
        CascadeValueType::IntArray(vec![1]),
    ];
    let mut stream = worker(&engine).call_stream_async("decode", args);
    let waited = tokio::time::timeout(std::time::Duration::from_millis(10), stream.next()).await;
    assert!(waited.is_err(), "no token was produced");
    assert!(!engine.cancelled.load(Ordering::SeqCst));
    drop(stream);
    assert!(engine.cancelled.load(Ordering::SeqCst));
}

#[tokio::test(flavor = "multi_thread")]
async fn finished_stream_is_not_cancelled() {
    let engine = Arc::new(engine(&[5]));
    decode(&worker(&engine), greedy()).await;
    assert!(!engine.cancelled.load(Ordering::SeqCst));
}

fn stopping_at(ids: &[i64]) -> Fields {
    let mut options = greedy();
    options.insert(
        "stop_token_ids".to_owned(),
        CascadeValueType::List(ids.iter().map(|&id| CascadeValueType::Int(id)).collect()),
    );
    options
}

/// The response ends with the first stop token, kept, and a closing packet
/// that reports `stop`, and the engine stops generating the rest, as MAX
/// Serve's scheduler ends a request at one.
#[tokio::test(flavor = "multi_thread")]
async fn the_first_stop_token_ends_the_response() {
    let engine = Arc::new(ScriptedEngine {
        leave_open: true,
        ..engine(&[5, 6, 7, 6, 8])
    });
    let items = decode(&worker(&engine), stopping_at(&[9, 6])).await;
    assert_eq!(tokens(&items), [5, 6]);
    let last = items.last().expect("a closing packet");
    assert_eq!(metadata(last).finish_reason, Some(FinishReason::Stop));
    assert!(engine.cancelled.load(Ordering::SeqCst));
}

/// A stop token among the first `min_new_tokens` doesn't end the response,
/// as MAX Serve holds stop tokens back until then.
#[tokio::test(flavor = "multi_thread")]
async fn no_stop_token_ends_the_response_before_min_new_tokens() {
    let mut options = stopping_at(&[6]);
    options.insert("min_new_tokens".to_owned(), CascadeValueType::Int(2));
    let engine = Arc::new(ScriptedEngine {
        leave_open: true,
        ..engine(&[6, 7, 6, 8])
    });
    let items = decode(&worker(&engine), options).await;
    assert_eq!(tokens(&items), [6, 7, 6]);
}

#[tokio::test(flavor = "multi_thread")]
async fn ignore_eos_ignores_the_stop_tokens() {
    let mut options = stopping_at(&[6]);
    options.insert("ignore_eos".to_owned(), CascadeValueType::Bool(true));
    let items = decode(&worker(&Arc::new(engine(&[5, 6, 7]))), options).await;
    assert_eq!(tokens(&items), [5, 6, 7]);
}

#[test]
fn reset_prefix_cache_reports_whether_it_queued_a_reset() {
    let reset = |prefix_cache| {
        let engine = Arc::new(ScriptedEngine {
            prefix_cache,
            ..ScriptedEngine::default()
        });
        match worker(&engine).call("reset_prefix_cache", Vec::new()) {
            Ok(CascadeValueType::Bool(queued)) => queued,
            other => panic!("expected a bool, got {other:?}"),
        }
    };
    assert!(reset(true));
    assert!(!reset(false), "an engine with no prefix cache resets nothing");
}

#[test]
fn max_length_is_the_engines_context_length() {
    let length = |max_seq_len| {
        let engine = Arc::new(ScriptedEngine {
            max_seq_len,
            ..ScriptedEngine::default()
        });
        match worker(&engine).call("max_length", Vec::new()) {
            Ok(CascadeValueType::Int(length)) => Some(length),
            Ok(CascadeValueType::None) => None,
            other => panic!("expected a length, got {other:?}"),
        }
    };
    assert_eq!(length(4096), Some(4096));
    assert_eq!(length(0), None, "an engine reporting none has no limit");
}

#[tokio::test(flavor = "multi_thread")]
async fn unsupported_options_are_named() {
    let mut options = greedy();
    options.insert(
        "stop".to_owned(),
        CascadeValueType::List(vec![CascadeValueType::Str("END".to_owned())]),
    );
    options.insert("repetition_penalty".to_owned(), CascadeValueType::Float(1.0));
    options.insert("presence_penalty".to_owned(), CascadeValueType::Float(0.0));
    // The worker stops at them itself.
    options.insert(
        "stop_token_ids".to_owned(),
        CascadeValueType::List(vec![CascadeValueType::Int(7)]),
    );
    let items = decode(&worker(&Arc::new(engine(&[5]))), options).await;
    let (code, error) = refusal(&items);
    assert_eq!(code, "");
    assert!(error.contains("stop"), "stop missing from: {error}");
    assert!(!error.contains("penalty"), "neutral penalty rejected: {error}");
    assert!(!error.contains("stop_token_ids"), "{error}");
}

#[tokio::test(flavor = "multi_thread")]
async fn sampling_reaches_the_engine() {
    let engine = Arc::new(engine(&[5]));
    let worker = penalty_worker(&engine);
    let mut options = greedy();
    options.insert("temperature".to_owned(), CascadeValueType::Float(0.5));
    options.insert("top_k".to_owned(), CascadeValueType::Int(40));
    options.insert("seed".to_owned(), CascadeValueType::Int(1234));
    options.insert("repetition_penalty".to_owned(), CascadeValueType::Float(1.05));
    options.insert("min_p".to_owned(), CascadeValueType::Float(0.1));
    options.insert("min_new_tokens".to_owned(), CascadeValueType::Int(3));
    options.insert("thinking_temperature".to_owned(), CascadeValueType::Float(0.6));
    decode(&worker, options).await;
    assert_eq!(*engine.min_new_tokens.lock().unwrap(), Some(3));
    let sampling = engine.sampling.lock().unwrap().take().unwrap();
    assert_eq!(sampling.temperature, Some(0.5));
    assert_eq!(sampling.min_p, Some(0.1));
    assert_eq!(sampling.top_k, Some(40));
    assert_eq!(sampling.thinking_temperature, Some(0.6));
    assert_eq!(sampling.seed, Some(1234));
    assert_eq!(
        sampling.repetition_penalty,
        Some(1.05),
        "a non-default repetition penalty reaches the engine"
    );

    let mut options = greedy();
    options.insert("repetition_penalty".to_owned(), CascadeValueType::Float(1.0));
    decode(&worker, options).await;
    assert_eq!(
        *engine.min_new_tokens.lock().unwrap(),
        None,
        "an unset minimum leaves the engine's default"
    );
    let sampling = engine.sampling.lock().unwrap().take().unwrap();
    assert_eq!(
        sampling.repetition_penalty,
        Some(1.0),
        "an explicit 1 disables a checkpoint default, so presence is preserved"
    );

    decode(&worker, greedy()).await;
    let first = engine.sampling.lock().unwrap().take().unwrap().seed;
    decode(&worker, greedy()).await;
    let second = engine.sampling.lock().unwrap().take().unwrap().seed;
    assert_ne!(first, second);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_cache_salt_reaches_the_engine() {
    let engine = Arc::new(engine(&[5]));
    let worker = worker(&engine);
    let mut options = greedy();
    options.insert("cache_salt".to_owned(), CascadeValueType::Str("tenant-a".to_owned()));
    decode(&worker, options).await;
    assert_eq!(engine.cache_salt.lock().unwrap().as_deref(), Some("tenant-a"));

    let mut options = greedy();
    options.insert("cache_salt".to_owned(), CascadeValueType::None);
    decode(&worker, options).await;
    assert_eq!(*engine.cache_salt.lock().unwrap(), None);

    let mut options = greedy();
    options.insert("cache_salt".to_owned(), CascadeValueType::Int(1));
    let items = decode(&worker, options).await;
    assert!(error(&items).to_string().contains("cache_salt"));
}

#[tokio::test(flavor = "multi_thread")]
async fn penalties_reach_an_engine_whose_artifact_applies_them() {
    let engine = Arc::new(engine(&[5]));
    let mut options = greedy();
    options.insert("presence_penalty".to_owned(), CascadeValueType::Float(0.5));
    options.insert("frequency_penalty".to_owned(), CascadeValueType::Float(-0.25));
    let items = decode(&penalty_worker(&engine), options).await;
    assert_eq!(tokens(&items), vec![5]);
    let sampling = engine.sampling.lock().unwrap().take().unwrap();
    assert_eq!(sampling.presence_penalty, Some(0.5));
    assert_eq!(sampling.frequency_penalty, Some(-0.25));
}

#[tokio::test(flavor = "multi_thread")]
async fn penalties_are_refused_when_the_artifact_cannot_apply_them() {
    let engine = Arc::new(engine(&[5]));
    let mut options = greedy();
    options.insert("presence_penalty".to_owned(), CascadeValueType::Float(0.5));
    options.insert("repetition_penalty".to_owned(), CascadeValueType::Float(1.05));
    let items = decode(&worker(&engine), options).await;
    let (_, error) = refusal(&items);
    assert!(error.contains("presence_penalty"), "{error}");
    assert!(error.contains("repetition_penalty"), "{error}");
    assert!(error.contains("enable_penalties"), "{error}");
    assert!(engine.sampling.lock().unwrap().is_none());
}

fn artifact_with(name: &str, artifact_json: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mach_worker_{name}_{}.m",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("artifact.json"), artifact_json).unwrap();
    dir
}

#[test]
fn artifact_applies_penalties_reads_the_sampling_config() {
    for enabled in [true, false] {
        let dir = artifact_with(
            &format!("penalties_{enabled}"),
            &format!(r#"{{"engine_config": {{"sampling": {{"enable_penalties": {enabled}}}}}}}"#),
        );
        assert_eq!(
            artifact_applies_penalties(dir.to_str().unwrap()),
            Ok(enabled)
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn a_spec_decode_artifact_never_applies_penalties() {
    // Only DSpark refuses penalties; the other methods drop them silently.
    let dir = artifact_with(
        "spec_penalties",
        r#"{"engine_config": {"sampling": {"enable_penalties": true}, "speculative": {"method": "mtp"}}}"#,
    );
    assert_eq!(artifact_applies_penalties(dir.to_str().unwrap()), Ok(false));
    std::fs::remove_dir_all(dir).unwrap();
    let dir = artifact_with(
        "null_spec_penalties",
        r#"{"engine_config": {"sampling": {"enable_penalties": true}, "speculative": null}}"#,
    );
    assert_eq!(artifact_applies_penalties(dir.to_str().unwrap()), Ok(true));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn artifact_applies_penalties_names_a_missing_field() {
    let dir = artifact_with("no_sampling", r#"{"engine_config": {}}"#);
    let error = artifact_applies_penalties(dir.to_str().unwrap()).unwrap_err();
    assert!(error.contains("enable_penalties"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}

fn error(items: &[WorkerResult]) -> &WorkerError {
    assert_eq!(items.len(), 1);
    items[0].as_ref().unwrap_err()
}

/// The error code and message of a request the worker refused.
fn refusal(items: &[WorkerResult]) -> (&str, &str) {
    match error(items) {
        WorkerError::Refused { code, message, .. } => (code.unwrap_or_default(), message),
        failure => panic!("not a refusal: {failure}"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn top_k_no_limit_is_the_vocab_size() {
    let engine = Arc::new(ScriptedEngine {
        vocab_size: 100,
        ..engine(&[5])
    });
    let worker = worker(&engine);
    for no_limit in [0, -1] {
        let mut options = greedy();
        options.insert("top_k".to_owned(), CascadeValueType::Int(no_limit));
        decode(&worker, options).await;
        let sampling = engine.sampling.lock().unwrap().take().unwrap();
        assert_eq!(sampling.top_k, Some(100));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn top_k_no_limit_without_a_vocab_size_is_unset() {
    let engine = Arc::new(engine(&[5]));
    let mut options = greedy();
    options.insert("top_k".to_owned(), CascadeValueType::Int(-1));
    decode(&worker(&engine), options).await;
    assert_eq!(engine.sampling.lock().unwrap().take().unwrap().top_k, None);
}

#[tokio::test(flavor = "multi_thread")]
async fn invalid_top_k_and_top_p_are_named() {
    let worker = worker(&Arc::new(engine(&[5])));
    let mut options = greedy();
    options.insert("top_k".to_owned(), CascadeValueType::Int(-2));
    assert!(refusal(&decode(&worker, options).await).1.contains("top_k"));
    let mut options = greedy();
    options.insert("top_p".to_owned(), CascadeValueType::Float(0.0));
    assert!(refusal(&decode(&worker, options).await).1.contains("top_p"));
}

#[tokio::test(flavor = "multi_thread")]
async fn empty_prompt_is_rejected() {
    let worker = worker(&Arc::new(engine(&[5])));
    let args = vec![
        CascadeValueType::Dict(greedy()),
        CascadeValueType::IntArray(vec![]),
    ];
    let items: Vec<_> = worker.call_stream_async("decode", args).collect().await;
    assert!(refusal(&items).1.contains("empty"));
}

#[tokio::test(flavor = "multi_thread")]
async fn out_of_vocab_token_is_rejected() {
    let engine = Arc::new(ScriptedEngine {
        vocab_size: 2,
        ..engine(&[5])
    });
    let items = decode(&worker(&engine), greedy()).await;
    assert_eq!(
        refusal(&items).1,
        "Prompt token id 2 at position 1 is out of range. Token ids must be from 0 to 1."
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn prompt_filling_the_context_is_rejected() {
    let engine = Arc::new(ScriptedEngine {
        max_seq_len: 2,
        ..engine(&[5])
    });
    let items = decode(&worker(&engine), greedy()).await;
    let (code, error) = refusal(&items);
    assert_eq!(code, "context_length_exceeded");
    assert!(error.contains("input length 2 exceeds the model's context length"));
}

#[tokio::test(flavor = "multi_thread")]
async fn max_new_tokens_is_clamped_to_the_context() {
    let engine = Arc::new(ScriptedEngine {
        max_seq_len: 5,
        ..engine(&[5])
    });
    decode(&worker(&engine), greedy()).await;
    assert_eq!(*engine.max_new_tokens.lock().unwrap(), Some(3));
}

#[tokio::test(flavor = "multi_thread")]
async fn unset_num_tokens_fills_the_context() {
    let engine = Arc::new(ScriptedEngine {
        max_seq_len: 5,
        ..engine(&[5])
    });
    let mut options = greedy();
    options.insert("num_tokens".to_owned(), CascadeValueType::None);
    decode(&worker(&engine), options).await;
    assert_eq!(*engine.max_new_tokens.lock().unwrap(), Some(3));
}

fn boot_state() -> Fields {
    Fields::from([
        (
            "model_id".to_owned(),
            CascadeValueType::Str("org/model".to_owned()),
        ),
        (
            "artifact_path".to_owned(),
            CascadeValueType::Str("/tmp/mach/model.m".to_owned()),
        ),
        (
            "weights_path".to_owned(),
            CascadeValueType::Str("/snapshots/weights".to_owned()),
        ),
        (
            "disable_overlap".to_owned(),
            CascadeValueType::Bool(false),
        ),
        ("engine_args".to_owned(), CascadeValueType::List(Vec::new())),
    ])
}

#[test]
fn boot_argv_boots_the_artifact_state_names() {
    assert_eq!(
        boot_argv(&boot_state()).unwrap(),
        [
            "--model-id",
            "org/model",
            "--model",
            "/tmp/mach/model.m",
            "--weights",
            "/snapshots/weights",
            "--grammar-park-timeout-secs",
            "0",
            "--metrics-address",
            "",
        ]
    );
}

fn meter_state(mode: &str, endpoint: &str) -> Fields {
    let text = |value: &str| CascadeValueType::Str(value.to_owned());
    Fields::from([
        ("otlp_metrics".to_owned(), text(mode)),
        ("otlp_metrics_endpoint".to_owned(), text(endpoint)),
        (
            "drop_metrics".to_owned(),
            CascadeValueType::List(vec![text("max.itl")]),
        ),
        (
            "metrics_resource".to_owned(),
            CascadeValueType::Dict(Fields::from([(
                "deployment.id".to_owned(),
                text("deployment-7"),
            )])),
        ),
    ])
}

#[test]
fn meter_setup_reads_the_push_the_drops_and_the_resource() {
    let setup = meter_setup(&meter_state("http", "https://collector/v1/metrics")).unwrap();

    assert_eq!(
        setup,
        MeterSetup {
            otlp: OtlpMetrics::Http(Some("https://collector/v1/metrics".to_owned())),
            drop_metrics: vec!["max.itl".to_owned()],
            resource: vec![("deployment.id".to_owned(), "deployment-7".to_owned())],
        }
    );
    assert_eq!(
        meter_setup(&meter_state("http", "")).unwrap().otlp,
        OtlpMetrics::Http(None)
    );
    assert_eq!(
        meter_setup(&meter_state("off", "")).unwrap().otlp,
        OtlpMetrics::Off
    );
}

#[test]
fn meter_setup_refuses_an_endpoint_the_push_does_not_use() {
    let err = meter_setup(&meter_state("off", "https://collector/v1/metrics")).unwrap_err();

    assert!(err.contains("otlp_metrics \"off\""), "{err}");
}

#[tokio::test]
async fn engine_metrics_returns_the_engines_registry_as_of_the_call() {
    let _telemetry = engine_telemetry::test_scope::TestTelemetryBuilder::new().install();
    let worker = worker(&Arc::new(engine(&[])));

    engine_telemetry::metrics::record_num_requests_queued(7);
    let Ok(CascadeValueType::Str(text)) = worker.call("engine_metrics", vec![]) else {
        panic!("engine_metrics returns text");
    };

    assert!(
        text.lines().any(|line| {
            line.starts_with("max_scheduler_num_requests_queued") && line.ends_with(" 7")
        }),
        "{text}"
    );
}

#[test]
fn boot_argv_forwards_a_disabled_overlap() {
    let mut state = boot_state();
    state.insert(
        "disable_overlap".to_owned(),
        CascadeValueType::Bool(true),
    );
    let argv = boot_argv(&state).unwrap();
    assert!(argv.iter().any(|arg| arg == "--no-overlap"), "{argv:?}");
    // The engine decides when the flag asks for nothing.
    let argv = boot_argv(&boot_state()).unwrap();
    assert!(!argv.iter().any(|arg| arg == "--no-overlap"), "{argv:?}");
}

#[test]
fn boot_argv_forwards_the_queue_cap() {
    let mut state = boot_state();
    state.insert("max_queue_size".to_owned(), CascadeValueType::Int(12));
    let argv = boot_argv(&state).unwrap();
    assert!(
        argv.windows(2).any(|pair| pair == ["--max-queue-size", "12"]),
        "{argv:?}"
    );
    state.insert("max_queue_size".to_owned(), CascadeValueType::None);
    let argv = boot_argv(&state).unwrap();
    assert!(!argv.iter().any(|arg| arg == "--max-queue-size"), "{argv:?}");
}

#[test]
fn boot_argv_omits_the_registry_boot_flags() {
    let argv = boot_argv(&boot_state()).unwrap();
    for flag in [
        "--sampler",
        "--max-batch-size",
        "--max-length",
        "--kv-cache-page-size",
        "--device",
        "--devices",
        "--ep",
        "--ep-init-mef",
        "--spec",
        "--spec-algorithm",
        "--num-speculative-tokens",
    ] {
        assert!(
            !argv.iter().any(|arg| arg == flag),
            "{flag} describes a compiled MEF, and the artifact boot refuses it"
        );
    }
}

#[test]
fn boot_argv_forwards_the_engine_args_before_the_metrics_address() {
    let mut state = boot_state();
    state.insert(
        "engine_args".to_owned(),
        CascadeValueType::List(
            ["--host-offload-max-gb", "400", "--spec-model-path", "/draft"]
                .map(|arg| CascadeValueType::Str(arg.to_owned()))
                .to_vec(),
        ),
    );
    let argv = boot_argv(&state).unwrap();
    assert_eq!(
        argv[8..],
        [
            "--host-offload-max-gb",
            "400",
            "--spec-model-path",
            "/draft",
            "--metrics-address",
            "",
        ]
    );
}

#[test]
fn boot_argv_refuses_engine_args_that_are_not_strings() {
    let mut state = boot_state();
    state.insert(
        "engine_args".to_owned(),
        CascadeValueType::List(vec![CascadeValueType::Int(400)]),
    );
    let error = boot_argv(&state).unwrap_err();
    assert!(error.contains("engine_args"), "{error}");
}

#[test]
fn boot_argv_requires_each_state_key() {
    for key in [
        "model_id",
        "artifact_path",
        "weights_path",
        "disable_overlap",
        "engine_args",
    ] {
        let state: Fields = boot_state()
            .iter()
            .filter(|(name, _)| *name != key)
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect();
        let error = boot_argv(&state).unwrap_err();
        assert!(error.contains(key), "{key} missing from: {error}");
    }
}

#[test]
fn log_directive_maps_the_python_logging_level() {
    for (level, directive) in [
        (50, "error"),
        (40, "error"),
        (30, "warn"),
        (20, "info"),
        (10, "debug"),
        (5, "trace"),
    ] {
        let state = Fields::from([("log_level".to_owned(), CascadeValueType::Int(level))]);
        assert_eq!(log_directive(&state).unwrap(), directive, "level {level}");
    }
    let error = log_directive(&Fields::new()).unwrap_err();
    assert!(error.contains("log_level"), "{error}");
}

fn with_grammar() -> Fields {
    let mut options = greedy();
    options.insert(
        "grammar".to_owned(),
        CascadeValueType::Str("frame".to_owned()),
    );
    options
}

#[tokio::test(flavor = "multi_thread")]
async fn a_grammar_reaches_the_submission() {
    let engine = Arc::new(engine(&[5]));
    assert_eq!(tokens(&decode(&worker(&engine), with_grammar()).await), [5]);
    assert_eq!(engine.grammar.lock().unwrap().as_deref(), Some("frame"));

    decode(&worker(&engine), greedy()).await;
    assert_eq!(*engine.grammar.lock().unwrap(), None, "no grammar, none sent");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_grammar_an_engine_cannot_enforce_is_refused_before_submission() {
    let engine = Arc::new(engine(&[5]));
    let worker = Arc::new(MachModelWorker::with_engine(
        Arc::clone(&engine) as Arc<dyn EngineHandle>,
        false,
        false,
        None,
        None,
    ));
    let items = decode(&worker, with_grammar()).await;
    assert!(refusal(&items).1.contains("structured output"), "{items:?}");
    assert_eq!(*engine.max_new_tokens.lock().unwrap(), None, "never submitted");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_engine_refusing_the_request_is_an_invalid_request() {
    for refused in [
        EngineError::RequestNotSupported("structured output on this speculative graph".to_owned()),
        EngineError::InvalidGrammar("grammar does not compile: bad".to_owned()),
    ] {
        let message = refused.to_string();
        let engine = Arc::new(ScriptedEngine {
            reject: Some(refused),
            ..engine(&[5])
        });
        let items = decode(&worker(&engine), with_grammar()).await;
        assert_eq!(refusal(&items), ("", message.as_str()));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_grammar_that_fails_to_compile_on_the_stream_is_an_invalid_request() {
    let engine = Arc::new(ScriptedEngine {
        failure: Some(StreamError::InvalidGrammar(
            "grammar does not compile: bad".to_owned(),
        )),
        ..engine(&[])
    });
    let items = decode(&worker(&engine), with_grammar()).await;
    assert_eq!(refusal(&items), ("", "grammar does not compile: bad"));
}

/// A PNG header, all that laying an image out reads.
fn png(width: u32, height: u32) -> Vec<u8> {
    let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13];
    bytes.extend_from_slice(b"IHDR");
    bytes.extend_from_slice(&width.to_be_bytes());
    bytes.extend_from_slice(&height.to_be_bytes());
    bytes.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
    bytes
}

fn image_list(images: &[Vec<u8>]) -> CascadeValueType {
    CascadeValueType::List(
        images
            .iter()
            .map(|image| CascadeValueType::Bytes(image.clone()))
            .collect(),
    )
}

#[test]
fn each_image_marker_becomes_its_images_placeholder_run() {
    let profile = multimodal::profile("minimax-m3").unwrap();
    let span = multimodal::minimax_m3::IMAGE_SPAN;
    let marker = i64::from(span.image_token_id);
    let images = [png(448, 448), png(224, 336)];
    let CascadeValueType::List(items) = image_list(&images) else {
        unreachable!()
    };
    let (spliced, inputs) = splice_images(&[1, marker, 2, marker, 3], &items, profile).unwrap();

    let run = |image: &[u8]| {
        let (width, height) = multimodal::image_dimensions(image).unwrap();
        let tokens = profile.image_layout(width, height, None).unwrap().token_count;
        (tokens, placeholder_span(&span, tokens).into_iter().map(i64::from))
    };
    let (first, first_run) = run(&images[0]);
    let (second, second_run) = run(&images[1]);
    let mut expected = vec![1];
    expected.extend(first_run);
    expected.push(2);
    expected.extend(second_run);
    expected.push(3);
    assert_eq!(spliced, expected);
    assert_ne!(first, second, "the two images are laid out apart");
    let declared: Vec<_> = inputs.iter().map(|input| input.declared_token_count).collect();
    assert_eq!(declared, [first, second]);
    assert_eq!(inputs[1].content_key, multimodal::content_key(&images[1], 0));
    assert_eq!(&*inputs[1].bytes, images[1].as_slice());
}

#[test]
fn an_image_marker_count_unlike_the_image_count_is_refused() {
    let profile = multimodal::profile("minimax-m3").unwrap();
    let marker = i64::from(multimodal::minimax_m3::IMAGE_SPAN.image_token_id);
    let CascadeValueType::List(items) = image_list(&[png(448, 448), png(448, 448)]) else {
        unreachable!()
    };
    let error = splice_images(&[1, marker, 2], &items, profile).unwrap_err();
    assert!(
        matches!(&error, WorkerError::Refused { message, .. } if message.contains("1 image markers for 2 images")),
        "{error:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn images_for_an_artifact_without_a_vision_encoder_are_refused() {
    let engine = Arc::new(engine(&[5]));
    let args = vec![
        CascadeValueType::Dict(greedy()),
        CascadeValueType::IntArray(vec![1, 2]),
        image_list(&[png(448, 448)]),
    ];
    let items: Vec<_> = worker(&engine).call_stream_async("decode", args).collect().await;
    assert!(refusal(&items).1.contains("no vision encoder"), "{items:?}");
    assert_eq!(*engine.prompt.lock().unwrap(), None, "never submitted");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_empty_image_list_submits_the_prompt_unchanged() {
    let engine = Arc::new(engine(&[5, 6]));
    let args = vec![
        CascadeValueType::Dict(greedy()),
        CascadeValueType::IntArray(vec![1, 2]),
        image_list(&[]),
    ];
    let items: Vec<_> = worker(&engine).call_stream_async("decode", args).collect().await;
    assert_eq!(tokens(&items), [5, 6]);
    assert_eq!(*engine.prompt.lock().unwrap(), Some(vec![1, 2]));
}
