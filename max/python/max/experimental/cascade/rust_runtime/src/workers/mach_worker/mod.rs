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
//! The Mach engine as an in-process Cascade model worker.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use engine_core::{
    AsyncTokenStream, EngineError, EngineHandle, GrammarSpec, MediaInput, MediaModality,
    RequestFinishReason, RequestTracker, SamplerOverrides, StreamError, Submission, SubmitKind,
    TextSubmit, VisionEmbeddingCache,
};
use engine_server::media::{MediaPrepareError, MediaPreprocessor};
use engine_telemetry::prometheus::{MeterSetup, OtlpMetrics};
use engine_telemetry::{metrics::RequestModality, OtlpTraces};
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use futures_util::{FutureExt, StreamExt, TryFutureExt};
use multimodal::minimax_m3::LayoutHint;
use multimodal::{content_key, image_dimensions, placeholder_span, Profile, SpanTokens};
use pyo3_async_runtimes::tokio::get_runtime;

use super::stream_metadata::{FinishReason, StreamMetadata};
use crate::{
    context_length_exceeded, invalid_request, register_worker, token_ids, CascadeValueType,
    Fields, RustWorker, StreamMode, WorkerError, WorkerResult,
};

const MAX_TOKENS_PER_ITEM: usize = 64;

/// Prefixes an admission refusal, or a shed of the media preprocess queue, so
/// the HTTP routes answer it with the standard server's 429; the error
/// crosses into Python only as text.
const QUEUE_FULL: &str = "RequestQueueFull";

/// How often `stopped` checks the engine; engine-server's health watch uses
/// the same period.
const ENGINE_WATCH_PERIOD: Duration = Duration::from_millis(250);

pub(crate) struct MachModelWorker {
    engine: Arc<dyn EngineHandle>,
    next_seed: AtomicU64,
    applies_penalties: bool,
    /// Whether the engine enforces a grammar. One that cannot would fail the
    /// request on its stream, or only once the model strays from it.
    supports_grammar: bool,
    /// Readies a request's images; `None` when the artifact has no vision
    /// encoder.
    media: Option<Arc<MediaPreprocessor>>,
    vision_cache: Option<Arc<Mutex<VisionEmbeddingCache>>>,
}

impl RustWorker for MachModelWorker {
    fn call(&self, method: &str, _args: Vec<CascadeValueType>) -> WorkerResult {
        match method {
            // The served context length, as MAX Serve reports its model's.
            "max_length" => Ok(match self.engine.max_seq_len() {
                0 => CascadeValueType::None,
                length => CascadeValueType::Int(i64::try_from(length).unwrap_or(i64::MAX)),
            }),
            // Whether a reset was queued, as MAX Serve's worker reports it.
            "reset_prefix_cache" => Ok(CascadeValueType::Bool(
                self.engine.reset_prefix_cache().is_some(),
            )),
            "engine_metrics" => engine_metrics(),
            other => Err(format!("MachModelWorker has no scalar method {other:?}").into()),
        }
    }

    fn stopped(&self) -> BoxFuture<'static, String> {
        let engine = Arc::downgrade(&self.engine);
        async move {
            let mut tick = tokio::time::interval(ENGINE_WATCH_PERIOD);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                match engine.upgrade() {
                    None => return "the Mach engine was dropped".to_owned(),
                    Some(engine) if !engine.is_serving() => {
                        return "the Mach engine stopped serving".to_owned();
                    }
                    Some(_) => {}
                }
            }
        }
        .boxed()
    }

    fn stream_mode(&self, method: &str) -> StreamMode {
        match method {
            "decode" => StreamMode::Output,
            _ => StreamMode::None,
        }
    }

    fn call_stream_async(
        &self,
        method: &str,
        args: Vec<CascadeValueType>,
    ) -> BoxStream<'static, WorkerResult> {
        let batches = match method {
            "decode" => self.decode(&args),
            other => Err(format!("MachModelWorker has no streaming method {other:?}").into()),
        };
        match batches {
            Ok(batches) => batches
                .map_ok(|batches| futures_util::stream::unfold(batches, TokenBatches::next))
                .try_flatten_stream()
                .boxed(),
            Err(message) => futures_util::stream::iter([Err(message)]).boxed(),
        }
    }
}

impl MachModelWorker {
    /// Boots the engine `state` describes; returns once it can serve.
    fn boot(state: &Fields) -> Result<Self, String> {
        static INSTALL_LOGGING: Once = Once::new();
        let directive = log_directive(state)?;
        let traces = match text_field(state, "otlp_traces")?.as_str() {
            "grpc" => OtlpTraces::Grpc,
            "http" => OtlpTraces::Http,
            "off" => OtlpTraces::Off,
            other => {
                return Err(format!(
                    "MachModelWorker state has otlp_traces {other:?}, not grpc, http or off"
                ))
            }
        };
        let meter = meter_setup(state)?;
        let applies_penalties = artifact_applies_penalties(&text_field(state, "artifact_path")?)?;
        let argv = boot_argv(state)?;
        let booted = get_runtime().handle().block_on(async {
            // engine-cli's `main` installs the engine's log subscriber; in
            // process the worker must, or the engine's fatal paths exit without
            // a word. A second install panics, and the OTLP exporter it builds
            // needs the runtime.
            INSTALL_LOGGING.call_once(|| engine_telemetry::init_with_default_directive(directive, traces));
            // engine-cli installs a meter provider with no setup, which keeps
            // the one installed here.
            engine_telemetry::prometheus::install_meter_provider_with(&meter)
                .map_err(|e| format!("cannot install the Mach engine's meter provider: {e}"))?;
            engine_cli::boot_engine(argv).await
        })?;
        Ok(Self::with_engine(
            booted.handle(),
            applies_penalties,
            booted.supports_grammar(),
            booted.media_preprocessor(),
            booted.engine().vision_embedding_cache(),
        ))
    }

    fn with_engine(
        engine: Arc<dyn EngineHandle>,
        applies_penalties: bool,
        supports_grammar: bool,
        media: Option<Arc<MediaPreprocessor>>,
        vision_cache: Option<Arc<Mutex<VisionEmbeddingCache>>>,
    ) -> Self {
        let clock_seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos() as u64);
        Self {
            engine,
            next_seed: AtomicU64::new(clock_seed),
            applies_penalties,
            supports_grammar,
            media,
            vision_cache,
        }
    }

    /// Validates a request and returns its submission, which readies the
    /// request's images, if any, before it submits.
    fn decode(
        &self,
        args: &[CascadeValueType],
    ) -> Result<BoxFuture<'static, Result<TokenBatches, WorkerError>>, WorkerError> {
        let (options, prompt, images) = match args {
            [CascadeValueType::Dict(options), prompt] => (options, prompt, &[][..]),
            [CascadeValueType::Dict(options), prompt, CascadeValueType::List(images)] => {
                (options, prompt, images.as_slice())
            }
            _ => {
                return Err(
                    "decode expects (options dict, prompt token ids[, list of image bytes])".into(),
                )
            }
        };
        reject_unsupported(options, self.applies_penalties)?;
        let mut prompt = token_ids(prompt).map_err(|error| format!("prompt: {error}"))?;
        if prompt.is_empty() {
            return Err(invalid_request("prompt must not be empty"));
        }
        let vocab_size = self.engine.vocab_size();
        if let Some((position, bad)) = prompt
            .iter()
            .enumerate()
            .find(|&(_, &id)| vocab_size > 0 && !engine_core::token::in_vocab(id, vocab_size))
        {
            // The standard server's wording, so clients see one refusal.
            return Err(invalid_request(format!(
                "Prompt token id {bad} at position {position} is out of range. Token ids must \
                 be from 0 to {}.",
                vocab_size - 1
            )));
        }
        let media = if images.is_empty() {
            None
        } else {
            let Some(preprocessor) = &self.media else {
                return Err(invalid_request(
                    "this model's pipeline artifact has no vision encoder, so it cannot take \
                     images",
                ));
            };
            preprocessor
                .media_count_caps()
                .check(images.len(), 0)
                .map_err(invalid_request)?;
            let (spliced, inputs) = splice_images(&prompt, images, preprocessor.profile())?;
            prompt = spliced;
            Some((Arc::clone(preprocessor), inputs, self.vision_cache.clone()))
        };
        let requested = int(options, "num_tokens")?
            .map(|n| {
                usize::try_from(n).map_err(|_| invalid_request("num_tokens must be a non-negative int"))
            })
            .transpose()?;
        let max_seq_len = self.engine.max_seq_len();
        // Unset, the request generates until EOS, a stop or the context limit.
        let room = if max_seq_len > 0 {
            if prompt.len() >= max_seq_len {
                return Err(context_length_exceeded(format!(
                    "input length {} exceeds the model's context length: it leaves no \
                     generation position (max_seq_len {max_seq_len})",
                    prompt.len()
                )));
            }
            Some(max_seq_len - prompt.len())
        } else {
            None
        };
        let max_new_tokens = match (requested, room) {
            (Some(requested), Some(room)) => requested.min(room),
            (Some(requested), None) => requested,
            (None, Some(room)) => room,
            (None, None) => {
                return Err("num_tokens is required: the engine reports no context length".into());
            }
        };
        let top_k = match int(options, "top_k")? {
            Some(0 | -1) => i64::try_from(vocab_size).ok().filter(|&size| size > 0),
            Some(k) if k < -1 => return Err(invalid_request("top_k must be -1 or greater than 0")),
            top_k => top_k,
        };
        let top_p = float(options, "top_p")?;
        if top_p == Some(0.0) {
            return Err(invalid_request("the Mach engine does not support top_p 0"));
        }
        let min_new_tokens = int(options, "min_new_tokens")?
            .map(|n| {
                usize::try_from(n).map_err(|_| invalid_request("min_new_tokens must be non-negative"))
            })
            .transpose()?;
        let ignore_eos = matches!(options.get("ignore_eos"), Some(CascadeValueType::Bool(true)));
        // The engine stops only at the model's EOS, so the response is cut at
        // the request's stop tokens here, as MAX Serve's scheduler ends it.
        // `ignore_eos` ignores them too, and none ends it before
        // `min_new_tokens`.
        let stop_token_ids = match option(options, "stop_token_ids") {
            Some(ids) if !ignore_eos => {
                token_ids(ids).map_err(|error| format!("stop_token_ids: {error}"))?
            }
            _ => Vec::new(),
        };
        let grammar = match option(options, "grammar") {
            None => None,
            Some(CascadeValueType::Str(grammar)) => Some(GrammarSpec {
                grammar: grammar.clone(),
            }),
            Some(other) => return Err(format!("grammar must be a string, got {other:?}").into()),
        };
        if grammar.is_some() && !self.supports_grammar {
            return Err(invalid_request(
                "this Mach engine cannot enforce structured output: its artifact loads no \
                 grammar backend or its sampler applies no token masks",
            ));
        }
        let sampling = SamplerOverrides {
            temperature: float(options, "temperature")?.map(|t| t as f32),
            top_k,
            top_p: top_p.map(|p| p as f32),
            min_p: float(options, "min_p")?.map(|p| p as f32),
            seed: Some(match int(options, "seed")? {
                Some(seed) => seed as u64,
                None => self.next_seed.fetch_add(1, Ordering::Relaxed),
            }),
            presence_penalty: float(options, "presence_penalty")?.map(|p| p as f32),
            frequency_penalty: float(options, "frequency_penalty")?.map(|p| p as f32),
            // Presence-preserving: `Some(1.0)` is a client disabling a
            // checkpoint default, not an absent opinion.
            repetition_penalty: float(options, "repetition_penalty")?.map(|p| p as f32),
            thinking_temperature: float(options, "thinking_temperature")?.map(|t| t as f32),
        };
        let cache_salt = match option(options, "cache_salt") {
            None => None,
            Some(CascadeValueType::Str(salt)) => Some(salt.clone()),
            Some(other) => return Err(format!("cache_salt must be a string, got {other:?}").into()),
        };
        let mut text = TextSubmit {
            max_new_tokens,
            min_new_tokens,
            ignore_eos,
            grammar,
            sampling,
            cache_salt,
            ..TextSubmit::default()
        };
        let engine = Arc::clone(&self.engine);
        Ok(async move {
            // Decoding runs on the preprocessor's own pool; the await only
            // waits for it.
            if let Some((preprocessor, inputs, vision_cache)) = media {
                text.media = preprocessor
                    .prepare(
                        &prompt,
                        inputs,
                        RequestModality::Image,
                        vision_cache,
                        &[],
                    )
                    .await
                    .map_err(prepare_error)?;
            }
            let tracker = Arc::new(RequestTracker::new());
            let stream = engine
                .submit(Submission {
                    tokens: &prompt,
                    tracker: Some(Arc::clone(&tracker)),
                    kind: SubmitKind::Text(text),
                })
                .map_err(submit_error)?;
            Ok(TokenBatches {
                engine,
                stream,
                tracker,
                stop_token_ids,
                min_new_tokens: min_new_tokens.unwrap_or(0),
                generated: 0,
                held: None,
                metadata_sent: false,
                stopped: false,
                finished: false,
            })
        }
        .boxed())
    }
}

/// `prompt` with each image marker expanded to its image's placeholder run,
/// and the images as media inputs, laid out by `profile` from their headers.
///
/// The prompt carries one marker per image, in image order: the span's
/// placeholder id, with whatever markers the chat template wrote around it.
fn splice_images(
    prompt: &[i64],
    images: &[CascadeValueType],
    profile: &Profile,
) -> Result<(Vec<i64>, Vec<MediaInput>), WorkerError> {
    let SpanTokens::Static(span) = profile.vision().span else {
        return Err("the engine's vision config names its image tokens by string".into());
    };
    let marker = i64::from(span.image_token_id);
    let markers = prompt.iter().filter(|&&id| id == marker).count();
    if markers != images.len() {
        return Err(invalid_request(format!(
            "the prompt has {markers} image markers for {} images; pass --legacy to serve \
             images on the Python engine",
            images.len()
        )));
    }
    let inputs = images
        .iter()
        .enumerate()
        .map(|(index, image)| {
            let CascadeValueType::Bytes(bytes) = image else {
                return Err(WorkerError::from(format!("image {index} must be bytes")));
            };
            let (width, height) = image_dimensions(bytes)
                .map_err(|error| invalid_request(format!("image {index}: {error}")))?;
            let layout = profile
                .image_layout(width, height, None)
                .map_err(|error| invalid_request(format!("image {index} ({width}x{height}): {error}")))?;
            Ok(MediaInput {
                modality: MediaModality::Image,
                bytes: Arc::from(bytes.as_slice()),
                declared_token_count: layout.token_count,
                // Tier 0 is the key of an image without a layout hint.
                content_key: content_key(bytes, 0),
                frame_count: 1,
                layout_hint: LayoutHint::NONE,
                dimensions: None,
                encoder_parts: Vec::new(),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut runs = inputs
        .iter()
        .map(|input| input.declared_token_count)
        .peekable();
    let mut spliced = Vec::with_capacity(prompt.len());
    for &id in prompt {
        match runs.next_if(|_| id == marker) {
            Some(tokens) => spliced.extend(placeholder_span(&span, tokens).into_iter().map(i64::from)),
            None => spliced.push(id),
        }
    }
    Ok((spliced, inputs))
}

/// The `engine-cli` flags that boot the pipeline artifact `state` names.
///
/// An artifact boot reads the graphs, sizing and KV layout from the artifact,
/// so none of the flags that describe a compiled MEF belong here. Scheduling
/// is named only when the serve flags turn it off: engine-cli otherwise
/// applies the MAX Serve default, overlap on for CUDA and off elsewhere.
///
/// The grammar park timeout, which lets a production engine shed a request
/// whose grammar compiles slowly, is off: Cascade serves the request, so it
/// waits for the grammar however long the compile takes.
fn boot_argv(state: &Fields) -> Result<Vec<String>, String> {
    let mut argv = vec![
        "--model-id".to_owned(),
        text_field(state, "model_id")?,
        "--model".to_owned(),
        text_field(state, "artifact_path")?,
        "--weights".to_owned(),
        text_field(state, "weights_path")?,
        "--grammar-park-timeout-secs".to_owned(),
        "0".to_owned(),
    ];
    if bool_field(state, "disable_overlap")? {
        argv.push("--no-overlap".to_owned());
    }
    if let Some(cap) = int(state, "max_queue_size")? {
        argv.extend(["--max-queue-size".to_owned(), cap.to_string()]);
    }
    // The KV tier and speculative decoding flags the serve config sets; the
    // Python worker translates them, and engine-cli refuses any the artifact
    // boot doesn't honor.
    argv.extend(text_list_field(state, "engine_args")?);
    argv.extend(["--metrics-address".to_owned(), String::new()]);
    Ok(argv)
}

/// The engine's log filter for the Python `logging` level `state` holds.
/// `RUST_LOG` overrides it.
fn log_directive(state: &Fields) -> Result<&'static str, String> {
    match int(state, "log_level")? {
        Some(40..) => Ok("error"),
        Some(30..) => Ok("warn"),
        Some(20..) => Ok("info"),
        Some(10..) => Ok("debug"),
        Some(_) => Ok("trace"),
        None => Err("MachModelWorker state needs an int \"log_level\"".to_owned()),
    }
}

/// The engine's metrics in the Prometheus text format, as of this call.
fn engine_metrics() -> WorkerResult {
    let registry = engine_telemetry::prometheus::installed_registry()
        .ok_or("the Mach engine installed no meter provider")?;
    let text = engine_telemetry::prometheus::encode(&registry)
        .map_err(|e| format!("cannot encode the Mach engine's metrics: {e}"))?;
    Ok(CascadeValueType::Str(text))
}

/// The meter provider `state` asks for: how the engine pushes its metrics,
/// the metrics it drops and the attributes its pushes carry.
fn meter_setup(state: &Fields) -> Result<MeterSetup, String> {
    let endpoint = text_field(state, "otlp_metrics_endpoint")?;
    let otlp = match (text_field(state, "otlp_metrics")?.as_str(), endpoint.is_empty()) {
        ("http", true) => OtlpMetrics::Http(None),
        ("http", false) => OtlpMetrics::Http(Some(endpoint)),
        ("off", true) => OtlpMetrics::Off,
        (mode, _) => {
            return Err(format!(
                "MachModelWorker state has otlp_metrics {mode:?} with endpoint {endpoint:?}"
            ))
        }
    };
    let need = || "MachModelWorker state needs a dict of strings \"metrics_resource\"".to_owned();
    let resource = match state.get("metrics_resource") {
        Some(CascadeValueType::Dict(attributes)) => attributes
            .iter()
            .map(|(key, value)| match value {
                CascadeValueType::Str(value) => Ok((key.clone(), value.clone())),
                _ => Err(need()),
            })
            .collect::<Result<_, _>>()?,
        _ => return Err(need()),
    };
    Ok(MeterSetup {
        otlp,
        drop_metrics: text_list_field(state, "drop_metrics")?,
        resource,
    })
}

/// The list of strings `state` holds under `key`.
fn text_list_field(state: &Fields, key: &str) -> Result<Vec<String>, String> {
    let need = || format!("MachModelWorker state needs a list of strings {key:?}");
    match state.get(key) {
        Some(CascadeValueType::List(items)) => items
            .iter()
            .map(|item| match item {
                CascadeValueType::Str(value) => Ok(value.clone()),
                _ => Err(need()),
            })
            .collect(),
        _ => Err(need()),
    }
}

/// The string `state` holds under `key`.
fn text_field(state: &Fields, key: &str) -> Result<String, String> {
    match state.get(key) {
        Some(CascadeValueType::Str(value)) => Ok(value.clone()),
        _ => Err(format!("MachModelWorker state needs a string {key:?}")),
    }
}

/// The bool `state` holds under `key`.
fn bool_field(state: &Fields, key: &str) -> Result<bool, String> {
    match state.get(key) {
        Some(CascadeValueType::Bool(value)) => Ok(*value),
        _ => Err(format!("MachModelWorker state needs a bool {key:?}")),
    }
}

/// The option, unless it is absent or `None`.
fn option<'a>(options: &'a Fields, key: &str) -> Option<&'a CascadeValueType> {
    options
        .get(key)
        .filter(|value| !matches!(value, CascadeValueType::None))
}

fn int(options: &Fields, key: &str) -> Result<Option<i64>, String> {
    match option(options, key) {
        None => Ok(None),
        Some(CascadeValueType::Int(value)) => Ok(Some(*value)),
        Some(other) => Err(format!("{key} must be an int, got {other:?}")),
    }
}

fn float(options: &Fields, key: &str) -> Result<Option<f64>, String> {
    match option(options, key) {
        None => Ok(None),
        Some(CascadeValueType::Float(value)) => Ok(Some(*value)),
        Some(CascadeValueType::Int(value)) => Ok(Some(*value as f64)),
        Some(other) => Err(format!("{key} must be a number, got {other:?}")),
    }
}

/// Fails a request that sets an option the engine cannot honor; neutral
/// values count as unset.
fn reject_unsupported(options: &Fields, applies_penalties: bool) -> Result<(), WorkerError> {
    let non_empty = |key: &str| matches!(option(options, key), Some(CascadeValueType::List(items)) if !items.is_empty());
    let mut unsupported = Vec::new();
    if non_empty("stop") {
        unsupported.push("stop");
    }
    let mut unapplied_penalties = Vec::new();
    for key in ["frequency_penalty", "presence_penalty"] {
        if !applies_penalties && float(options, key)?.is_some_and(|p| p != 0.0) {
            unapplied_penalties.push(key);
        }
    }
    if !applies_penalties && float(options, "repetition_penalty")?.is_some_and(|p| p != 1.0) {
        unapplied_penalties.push("repetition_penalty");
    }
    let mut reasons = Vec::new();
    if !unsupported.is_empty() {
        reasons.push(format!(
            "the Mach engine does not support {}",
            unsupported.join(", ")
        ));
    }
    if !unapplied_penalties.is_empty() {
        reasons.push(format!(
            "this pipeline artifact was exported without sampling.enable_penalties \
             or with speculative decoding, so it cannot apply {}",
            unapplied_penalties.join(", ")
        ));
    }
    if reasons.is_empty() {
        Ok(())
    } else {
        Err(invalid_request(reasons.join("; ")))
    }
}

fn artifact_applies_penalties(artifact_path: &str) -> Result<bool, String> {
    let path = std::path::Path::new(artifact_path).join("artifact.json");
    let text = std::fs::read_to_string(&path)
        .map_err(|err| format!("cannot read {}: {err}", path.display()))?;
    let sections: serde_json::Value = serde_json::from_str(&text)
        .map_err(|err| format!("{} is not valid JSON: {err}", path.display()))?;
    applies_penalties(&sections, &path)
}

/// Whether the engine applies penalties for the artifact `sections` describe.
///
/// Only DSpark refuses penalties under speculative decoding; the other
/// methods accept and drop them, so a spec-decode artifact counts as one
/// that can't apply them whatever it records.
fn applies_penalties(sections: &serde_json::Value, path: &std::path::Path) -> Result<bool, String> {
    let recorded = sections
        .pointer("/engine_config/sampling/enable_penalties")
        .and_then(serde_json::Value::as_bool)
        .ok_or_else(|| {
            format!(
                "{} has no boolean engine_config.sampling.enable_penalties",
                path.display()
            )
        })?;
    let speculative = sections
        .pointer("/engine_config/speculative")
        .is_some_and(|spec| !spec.is_null());
    Ok(recorded && !speculative)
}

/// A refused submission as a worker error: what engine-server answers
/// `INVALID_ARGUMENT`, the request's own fault, is a 400.
fn submit_error(error: EngineError) -> WorkerError {
    match error {
        EngineError::InvalidSampling(_)
        | EngineError::SamplingUnsupported
        | EngineError::RequestNotSupported(_)
        | EngineError::InvalidGrammar(_) => invalid_request(error),
        EngineError::QueueFull { .. } | EngineError::PrefillRefused(_) => {
            format!("{QUEUE_FULL}: {error}").into()
        }
        other => other.to_string().into(),
    }
}

/// A media preparation failure as a worker error, as engine-server answers it:
/// the request's own media is a 400, a full preprocess queue a 429.
fn prepare_error(error: MediaPrepareError) -> WorkerError {
    match &error {
        MediaPrepareError::Ingest(ingest) if !ingest.is_server_fault() => {
            invalid_request(format!("invalid media: {ingest}"))
        }
        MediaPrepareError::Overloaded => format!("{QUEUE_FULL}: {error}").into(),
        _ => format!("media preprocessing failed: {error}").into(),
    }
}

/// One request's [`StreamMetadata`], then its generated tokens in batches of
/// those already available, through the first stop token, then a second
/// packet with the finish reason: the engine's, or `stop` at a stop token.
///
/// The metadata goes ahead of the tokens because admission has measured it
/// by the first token, and a consumer that stops at a stop string or stop
/// token closes the stream before its end.
struct TokenBatches {
    engine: Arc<dyn EngineHandle>,
    stream: Arc<AsyncTokenStream>,
    tracker: Arc<RequestTracker>,
    stop_token_ids: Vec<i64>,
    /// No stop token ends the response before this many tokens.
    min_new_tokens: usize,
    /// Tokens sent so far.
    generated: usize,
    /// The first token, held back while the metadata goes out.
    held: Option<i64>,
    metadata_sent: bool,
    /// A stop token ended the batch just sent.
    stopped: bool,
    finished: bool,
}

impl TokenBatches {
    async fn next(mut self) -> Option<(WorkerResult, Self)> {
        if self.finished {
            return None;
        }
        if self.stopped {
            self.finished = true;
            return Some((Ok(self.metadata(Some(FinishReason::Stop))), self));
        }
        let next = match self.held.take() {
            Some(token) => Some(token),
            None => self.stream.pop().await,
        };
        let Some(first) = next else {
            self.finished = true;
            let last = match self.stream.error() {
                None if self.metadata_sent && self.finish_reason().is_none() => return None,
                None => {
                    let reason = self.finish_reason();
                    Ok(self.metadata(reason))
                }
                // A grammar that does not compile is the request's own fault.
                Some(StreamError::InvalidGrammar(message)) => Err(invalid_request(message)),
                Some(other) => Err(other.to_string().into()),
            };
            return Some((last, self));
        };
        if !self.metadata_sent {
            self.held = Some(first);
            return Some((Ok(self.metadata(None)), self));
        }
        let mut batch = vec![first];
        batch.extend(std::iter::from_fn(|| self.stream.try_pop()).take(MAX_TOKENS_PER_ITEM - 1));
        // The stop token itself is kept, so the detokenizer drops it only
        // when it is a special token. Ending after the closing packet drops
        // the stream, which cancels the request.
        let generated = self.generated;
        let min_new_tokens = self.min_new_tokens;
        if let Some(stop) = batch.iter().enumerate().position(|(i, id)| {
            generated + i >= min_new_tokens && self.stop_token_ids.contains(id)
        }) {
            batch.truncate(stop + 1);
            self.stopped = true;
        }
        self.generated += batch.len();
        Some((Ok(CascadeValueType::IntArray(batch)), self))
    }

    fn metadata(&mut self, finish_reason: Option<FinishReason>) -> CascadeValueType {
        self.metadata_sent = true;
        StreamMetadata {
            cached_prompt_tokens: self.tracker.cached_prompt_tokens(),
            finish_reason,
        }
        .into()
    }

    fn finish_reason(&self) -> Option<FinishReason> {
        match self.tracker.finish_reason()? {
            RequestFinishReason::Stop => Some(FinishReason::Stop),
            RequestFinishReason::Length => Some(FinishReason::Length),
            RequestFinishReason::Cancelled | RequestFinishReason::Error => None,
        }
    }
}

impl Drop for TokenBatches {
    /// Cancels the request when its consumer stops before the engine does.
    fn drop(&mut self) {
        if !self.stream.is_done() {
            self.engine.cancel(self.stream.id());
        }
    }
}

register_worker!("MachModelWorker", |state| {
    let Some(CascadeValueType::Dict(fields)) = state else {
        return Err("MachModelWorker state must be a dict".to_owned());
    };
    MachModelWorker::boot(&fields)
});

#[cfg(test)]
mod tests;
