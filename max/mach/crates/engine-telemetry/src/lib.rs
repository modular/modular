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
//! Shared observability setup for the Mach engine binaries.
//!
mod context;
pub mod cpu;
pub mod digest;
pub mod gpu;
pub mod kernel_export;
mod log_sink;
pub mod metrics;
pub mod phase;
pub mod probe;
pub mod prometheus;
mod stage_log;
pub mod test_scope;
pub mod timing;
pub mod trace_context;

pub use log_sink::flush_logs;
use opentelemetry::metrics::MeterProvider as _;
use opentelemetry_sdk::Resource;
use tracing_subscriber::EnvFilter;

const DEFAULT_SCOPE: &str = "mach-engine";

pub use opentelemetry::{
    KeyValue,
    metrics::{Counter, Gauge, Histogram, Meter, ObservableGauge, UpDownCounter},
};

/// Resource identifying this process on emitted telemetry. The service name is
/// read from `OTEL_SERVICE_NAME`, defaulting to [`DEFAULT_SCOPE`].
pub(crate) fn resource() -> Resource {
    resource_with([])
}

/// [`resource`] with `attributes` added.
pub(crate) fn resource_with(attributes: impl IntoIterator<Item = KeyValue>) -> Resource {
    let service_name =
        std::env::var("OTEL_SERVICE_NAME").unwrap_or_else(|_| DEFAULT_SCOPE.to_string());
    Resource::builder()
        .with_service_name(service_name)
        .with_attributes(attributes)
        .build()
}

/// A meter on the global provider, or on the test scope's provider when the
/// thread is bound to one.
#[must_use]
pub fn meter(name: &'static str) -> Meter {
    context::current().map_or_else(
        || opentelemetry::global::meter(name),
        |ctx| ctx.provider.meter(name),
    )
}

#[must_use]
pub fn tracer(name: &'static str) -> opentelemetry::global::BoxedTracer {
    opentelemetry::global::tracer(name)
}

/// A tracer for one kernel capture's replayed spans, exported through a span
/// queue of its own.
///
/// A kernel-level capture emits its spans in one burst, ~12k for a 40-token
/// request, which overflows the shared exporter's queue (the SDK default is
/// 2048) and drops most of them. Sizing the shared queue for that burst would
/// hold the memory for the life of the process and, while a collector is
/// unreachable, fill it with request spans. This queue holds the whole capture
/// and is freed once [`flush`](Self::flush) has exported it.
///
/// Falls back to the global tracer without the `otel` feature, when no traces
/// endpoint is configured (or `OTEL_SDK_DISABLED=true`), or when the exporter
/// can't be built. When a shared tracer provider exists, that uses the shared
/// queue; otherwise the global tracer is a no-op and [`flush`](Self::flush)
/// reports [`CaptureFlush::NoExporter`].
pub(crate) struct CaptureTracer {
    tracer: opentelemetry::global::BoxedTracer,
    #[cfg(feature = "otel")]
    provider: Option<opentelemetry_sdk::trace::SdkTracerProvider>,
}

impl CaptureTracer {
    pub(crate) fn new(spans: usize) -> Self {
        #[cfg(feature = "otel")]
        if let Some(provider) = otel::build_capture_provider(spans) {
            use opentelemetry::trace::TracerProvider as _;
            let tracer =
                opentelemetry::global::BoxedTracer::new(Box::new(provider.tracer(DEFAULT_SCOPE)));
            return Self {
                tracer,
                provider: Some(provider),
            };
        }
        #[cfg(not(feature = "otel"))]
        let _ = spans;
        Self {
            tracer: tracer(DEFAULT_SCOPE),
            #[cfg(feature = "otel")]
            provider: None,
        }
    }

    pub(crate) fn tracer(&self) -> &opentelemetry::global::BoxedTracer {
        &self.tracer
    }

    /// Export every span emitted so far and release the queue, reporting
    /// whether the spans are known to have left the process.
    pub(crate) fn flush(self) -> CaptureFlush {
        #[cfg(feature = "otel")]
        {
            let flushed = match self.provider {
                Some(provider) => provider.shutdown_with_timeout(otel::CAPTURE_FLUSH_TIMEOUT),
                None => match otel::shared_provider() {
                    Some(shared) => match shared.force_flush() {
                        Ok(()) => return CaptureFlush::Shared,
                        Err(e) => Err(e),
                    },
                    None => return CaptureFlush::NoExporter,
                },
            };
            match flushed {
                Ok(()) => CaptureFlush::Exported,
                Err(e) => CaptureFlush::Failed(e.to_string()),
            }
        }
        #[cfg(not(feature = "otel"))]
        {
            drop(self);
            CaptureFlush::NoExporter
        }
    }
}

/// What [`CaptureTracer::flush`] could establish about a capture's spans.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "otel"), allow(dead_code))] // only `otel` exports
pub(crate) enum CaptureFlush {
    /// The capture's own queue exported every span it held.
    Exported,
    /// The spans went through the shared queue, which was flushed, but any
    /// that overflowed it were dropped before the flush.
    Shared,
    /// No OTLP exporter is installed, so the spans went nowhere.
    NoExporter,
    /// The flush failed or timed out, so some spans may not have been exported.
    Failed(String),
}

pub use stage_log::PP_STAGE_KEY;

/// The log filter when `RUST_LOG` is unset.
const DEFAULT_DIRECTIVE: &str = "info";

// TODO(MXSERV-1389): `Http` exists for the cascade worker, which runs the
// engine inside the max serve process and exports spans as that process
// does. Revisit once every `max serve` start runs on Mach.
/// Where the engine exports spans over OTLP. Each exporter reads the
/// `OTEL_EXPORTER_OTLP_*` variables for the endpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OtlpTraces {
    #[default]
    Grpc,
    Http,
    Off,
}

pub fn init() {
    init_with_default_directive(DEFAULT_DIRECTIVE, OtlpTraces::default());
}

pub fn init_with_default_directive(default_directive: &str, traces: OtlpTraces) {
    init_logging(default_directive, None, traces);
}

/// [`init`] for a pipeline stage process past the first: every line it logs
/// through `tracing` carries `stage`, as a `pp_stage` key in JSON and a
/// `pp_stage=N` prefix otherwise.
pub fn init_pipeline_stage(stage: usize) {
    init_logging(DEFAULT_DIRECTIVE, Some(stage), OtlpTraces::default());
}

fn init_logging(default_directive: &str, stage: Option<usize>, otlp_traces: OtlpTraces) {
    use tracing_subscriber::prelude::*;

    use crate::stage_log::{StageJsonKey, StagePrefix};

    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_directive));

    // `MACH_LOG_FORMAT=json` switches stderr (and the optional file sink) to a
    // structured JSON formatter that carries the active span's fields —
    // including the `trace_id` / `span_id` / request-id recorded on the
    // `max.generate` span — on every line emitted within a request's scope, so
    // logs are Datadog-correlatable (`dd.trace_id`). Any other value keeps the
    // default human formatter.
    let json = matches!(std::env::var("MACH_LOG_FORMAT").as_deref(), Ok("json"));

    // Each sink writes from a thread of its own, so a blocked stderr or disk
    // never stalls the thread that logs.
    let notice = log_sink::Notice { json, stage };
    let stderr = log_sink::AsyncSink::spawn("engine:log", std::io::stderr(), notice)
        .expect("engine-telemetry: start the stderr log thread");

    // Boxed so the json and human arms unify to one layer type.
    let stderr_layer = if json {
        tracing_subscriber::fmt::layer()
            .json()
            .flatten_event(true)
            .with_current_span(true)
            .with_span_list(true)
            .with_writer(stderr)
            .map_event_format(|inner| StageJsonKey { stage, inner })
            .boxed()
    } else {
        tracing_subscriber::fmt::layer()
            .with_writer(stderr)
            .map_event_format(|inner| StagePrefix { stage, inner })
            .boxed()
    };

    // Optional `MACH_ENGINE_LOG_FILE` sink; shares the env filter and format.
    let file_layer = log_file_from_env().map(|file| {
        let writer = log_sink::AsyncSink::spawn("engine:log-file", file, notice)
            .expect("engine-telemetry: start the log file thread");
        if json {
            tracing_subscriber::fmt::layer()
                .json()
                .flatten_event(true)
                .with_current_span(true)
                .with_span_list(true)
                .with_ansi(false)
                .with_writer(writer)
                .map_event_format(|inner| StageJsonKey { stage, inner })
                .boxed()
        } else {
            tracing_subscriber::fmt::layer()
                .with_ansi(false)
                .with_writer(writer)
                .map_event_format(|inner| StagePrefix { stage, inner })
                .boxed()
        }
    });

    // The meter provider is installed separately by
    // `prometheus::install_meter_provider`, which assembles a single provider
    // carrying the Prometheus reader (always) and the OTLP reader (otel, when
    // an OTLP metrics endpoint env var is set).

    #[cfg(feature = "otel")]
    let otel_layer = otel::build_tracer_provider(otlp_traces).map(|tracer_provider| {
        use opentelemetry::trace::TracerProvider as _;

        let tracer = tracer_provider.tracer(DEFAULT_SCOPE);
        opentelemetry::global::set_tracer_provider(tracer_provider.clone());
        // Install the W3C trace-context propagator globally so inbound gRPC
        // `traceparent` metadata is actually extracted (see
        // `trace_context::attach_remote_parent`) and `max.generate` nests under
        // the caller's distributed trace. Without this the global propagator
        // defaults to a no-op and every request starts a fresh root trace.
        opentelemetry::global::set_text_map_propagator(
            opentelemetry_sdk::propagation::TraceContextPropagator::new(),
        );
        otel::store_tracer_provider(tracer_provider);
        tracing_opentelemetry::layer().with_tracer(tracer)
    });
    #[cfg(not(feature = "otel"))]
    let (otel_layer, _) = (None::<tracing_subscriber::layer::Identity>, otlp_traces);

    tracing_subscriber::registry()
        .with(filter)
        .with(stderr_layer)
        .with(file_layer)
        .with(otel_layer)
        .init();
}

/// Open the `MACH_ENGINE_LOG_FILE` sink, if requested. Appends (a restart
/// must not clobber the previous run's log). Read via `var_os` so a
/// non-UTF-8 path is opened rather than silently treated as unset. On
/// open failure — missing parent directory, permissions — logging
/// proceeds stderr-only with a visible warning rather than silently or
/// fatally.
fn log_file_from_env() -> Option<std::fs::File> {
    let path = std::path::PathBuf::from(std::env::var_os("MACH_ENGINE_LOG_FILE")?);
    if path.as_os_str().is_empty() {
        return None;
    }
    match std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(&path)
    {
        Ok(file) => Some(file),
        Err(e) => {
            eprintln!(
                "engine-telemetry: MACH_ENGINE_LOG_FILE={}: {e}; logging to stderr only",
                path.display()
            );
            None
        }
    }
}

pub fn shutdown() {
    prometheus::shutdown();
    #[cfg(feature = "otel")]
    otel::shutdown();
    flush_logs(std::time::Duration::from_secs(2));
}

#[cfg(feature = "otel")]
pub(crate) mod otel {
    use std::{error::Error, sync::OnceLock, time::Duration};

    use opentelemetry_http::{Bytes, HttpClient, HttpError, Request, Response};
    use opentelemetry_otlp::{MetricExporter, WithExportConfig, WithHttpConfig};
    use opentelemetry_sdk::{
        metrics::PeriodicReader,
        trace::{BatchConfigBuilder, BatchSpanProcessor, SdkTracerProvider},
    };

    const OTEL_SDK_DISABLED_ENV: &str = "OTEL_SDK_DISABLED";
    const OTEL_ENDPOINT_ENV: &str = "OTEL_EXPORTER_OTLP_ENDPOINT";
    const OTEL_TRACES_ENDPOINT_ENV: &str = "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT";
    const OTEL_METRICS_ENDPOINT_ENV: &str = "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT";

    use super::OtlpTraces;
    use crate::prometheus::OtlpMetrics;

    /// The tracer provider, retained so [`shutdown`] can flush it on exit. The
    /// meter provider is owned by [`crate::prometheus`].
    static TRACER_PROVIDER: OnceLock<SdkTracerProvider> = OnceLock::new();

    /// The runtime the shared exporter was built on. The tonic exporter needs a
    /// runtime to build, and a capture's exporter is built on the detached
    /// kernel-export thread, which has none.
    static RUNTIME: OnceLock<tokio::runtime::Handle> = OnceLock::new();

    static TRACES: OnceLock<OtlpTraces> = OnceLock::new();

    /// `opentelemetry_sdk`'s span queue size when `OTEL_BSP_MAX_QUEUE_SIZE` is
    /// unset.
    const SDK_DEFAULT_QUEUE_SIZE: usize = 2048;

    /// How long a capture's flush waits for its spans to export.
    pub(super) const CAPTURE_FLUSH_TIMEOUT: std::time::Duration = std::time::Duration::from_mins(1);

    fn sdk_disabled() -> bool {
        std::env::var(OTEL_SDK_DISABLED_ENV).is_ok_and(|v| v.trim().eq_ignore_ascii_case("true"))
    }

    fn non_empty_env(name: &str) -> Option<String> {
        std::env::var(name)
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
    }

    /// Configured OTLP traces endpoint, if OTLP export is enabled.
    ///
    /// Matches `opentelemetry-otlp`'s env-var precedence
    /// (`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` over `OTEL_EXPORTER_OTLP_ENDPOINT`)
    /// without falling back to `http://localhost:4317`, so standalone runs
    /// without a collector do not emit connection-refused errors.
    pub(crate) fn traces_endpoint() -> Option<String> {
        if sdk_disabled() {
            return None;
        }
        non_empty_env(OTEL_TRACES_ENDPOINT_ENV).or_else(|| non_empty_env(OTEL_ENDPOINT_ENV))
    }

    /// Configured OTLP metrics endpoint, if OTLP export is enabled.
    ///
    /// Matches `opentelemetry-otlp`'s env-var precedence
    /// (`OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` over `OTEL_EXPORTER_OTLP_ENDPOINT`)
    /// without falling back to `http://localhost:4317`.
    pub(crate) fn metrics_endpoint() -> Option<String> {
        if sdk_disabled() {
            return None;
        }
        non_empty_env(OTEL_METRICS_ENDPOINT_ENV).or_else(|| non_empty_env(OTEL_ENDPOINT_ENV))
    }

    fn span_exporter(
        traces: OtlpTraces,
    ) -> Result<Option<opentelemetry_otlp::SpanExporter>, opentelemetry_otlp::ExporterBuildError>
    {
        let builder = opentelemetry_otlp::SpanExporter::builder();
        match traces {
            OtlpTraces::Off => Ok(None),
            OtlpTraces::Grpc => builder.with_tonic().build().map(Some),
            OtlpTraces::Http => {
                drop(rustls::crypto::ring::default_provider().install_default());
                builder.with_http().build().map(Some)
            }
        }
    }

    pub(super) fn build_tracer_provider(traces: OtlpTraces) -> Option<SdkTracerProvider> {
        traces_endpoint()?;
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let _ = RUNTIME.set(handle);
        }
        let _ = TRACES.set(traces);
        let span_exporter = span_exporter(traces).expect("failed to build OTLP span exporter")?;
        Some(
            SdkTracerProvider::builder()
                .with_batch_exporter(span_exporter)
                .with_resource(super::resource())
                .build(),
        )
    }

    /// A provider whose span queue holds `spans`, for one kernel capture. The
    /// queue never shrinks below the `OTEL_BSP_MAX_QUEUE_SIZE` the shared one
    /// uses. None when OTLP traces export is disabled or off, no runtime was
    /// recorded, or the exporter fails to build.
    pub(super) fn build_capture_provider(spans: usize) -> Option<SdkTracerProvider> {
        traces_endpoint()?;
        let _runtime = RUNTIME.get()?.enter();
        let exporter = match span_exporter(*TRACES.get()?) {
            Ok(exporter) => exporter?,
            Err(e) => {
                tracing::warn!(
                    "engine-telemetry: kernel-export: no capture exporter ({e}); using the shared span queue"
                );
                return None;
            }
        };
        let shared = std::env::var("OTEL_BSP_MAX_QUEUE_SIZE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(SDK_DEFAULT_QUEUE_SIZE);
        let config = BatchConfigBuilder::default()
            .with_max_queue_size(spans.max(shared))
            .build();
        let processor = BatchSpanProcessor::builder(exporter)
            .with_batch_config(config)
            .build();
        Some(
            SdkTracerProvider::builder()
                .with_span_processor(processor)
                .with_resource(super::resource())
                .build(),
        )
    }

    /// Build the OTLP periodic metric reader for the shared meter provider, or
    /// `None` when `otlp` pushes nothing, or pushes over gRPC with no OTLP
    /// metrics endpoint configured.
    pub(crate) fn otlp_metric_reader(
        otlp: &OtlpMetrics,
    ) -> Result<Option<PeriodicReader<MetricExporter>>, Box<dyn Error + Send + Sync>> {
        if let OtlpMetrics::Http(_) = otlp {
            drop(rustls::crypto::ring::default_provider().install_default());
        }
        let builder = MetricExporter::builder();
        let exporter = match otlp {
            OtlpMetrics::Off => return Ok(None),
            OtlpMetrics::Http(Some(endpoint)) => builder
                .with_http()
                .with_endpoint(endpoint)
                .with_http_client(OwnHeadersOnly(blocking_client()?))
                .build()?,
            OtlpMetrics::Http(None) => builder.with_http().build()?,
            OtlpMetrics::Grpc if metrics_endpoint().is_none() => return Ok(None),
            OtlpMetrics::Grpc => builder.with_tonic().build()?,
        };
        Ok(Some(PeriodicReader::builder(exporter).build()))
    }

    /// The exporter's default timeout.
    const EXPORT_TIMEOUT: Duration = Duration::from_secs(10);

    /// The exporter's own timeout, which the client must enforce: the
    /// `OTEL_EXPORTER_OTLP_*TIMEOUT` the exporter reads, in milliseconds, or
    /// else [`EXPORT_TIMEOUT`].
    pub(crate) fn export_timeout() -> Duration {
        [
            "OTEL_EXPORTER_OTLP_METRICS_TIMEOUT",
            "OTEL_EXPORTER_OTLP_TIMEOUT",
        ]
        .into_iter()
        .find_map(|name| non_empty_env(name)?.parse().ok())
        .map_or(EXPORT_TIMEOUT, Duration::from_millis)
    }

    /// A blocking client, built off the caller's thread: building one inside
    /// a tokio runtime panics.
    fn blocking_client() -> Result<reqwest::blocking::Client, Box<dyn Error + Send + Sync>> {
        let timeout = export_timeout();
        std::thread::spawn(move || {
            reqwest::blocking::Client::builder()
                .timeout(timeout)
                .build()
        })
        .join()
        .map_err(|_| "the thread building the OTLP/HTTP client panicked")?
        .map_err(Into::into)
    }

    /// Sends only the headers the exporter sets itself. The exporter adds the
    /// `OTEL_EXPORTER_OTLP_*HEADERS` to every request, and those belong to the
    /// operator's collector, not to an endpoint the caller sets.
    #[derive(Debug)]
    struct OwnHeadersOnly(reqwest::blocking::Client);

    #[async_trait::async_trait]
    impl HttpClient for OwnHeadersOnly {
        async fn send_bytes(
            &self,
            mut request: Request<Bytes>,
        ) -> Result<Response<Bytes>, HttpError> {
            let foreign: Vec<_> = request
                .headers()
                .keys()
                .filter(|name| {
                    !matches!(
                        name.as_str(),
                        "content-type" | "content-encoding" | "user-agent"
                    )
                })
                .cloned()
                .collect();
            for name in foreign {
                request.headers_mut().remove(name);
            }
            self.0.send_bytes(request).await
        }
    }

    /// The shared provider, once tracing is initialized.
    pub(super) fn shared_provider() -> Option<&'static SdkTracerProvider> {
        TRACER_PROVIDER.get()
    }

    pub(super) fn store_tracer_provider(provider: SdkTracerProvider) {
        let _ = TRACER_PROVIDER.set(provider);
    }

    pub(super) fn shutdown() {
        if let Some(provider) = TRACER_PROVIDER.get() {
            let _ = provider.shutdown();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::{CaptureFlush, CaptureTracer, log_file_from_env};

    /// Serializes tests that read or mutate `OTEL_*` environment variables
    /// under a multi-threaded test runner (`cargo test`).
    static OTEL_ENV_LOCK: Mutex<()> = Mutex::new(());

    /// With tracing never initialized there is no exporter to flush through,
    /// and the flush must say so rather than report the spans exported.
    #[test]
    fn a_capture_flush_without_an_exporter_says_so() {
        let _guard = OTEL_ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(CaptureTracer::new(4).flush(), CaptureFlush::NoExporter);
    }

    /// One test covers all env cases sequentially: the env var is
    /// process-global, so splitting these into parallel tests would race.
    #[test]
    fn log_file_from_env_cases() {
        // SAFETY: single-threaded test, no concurrent env access (see doc
        // comment above on why this is one sequential test, not several).
        unsafe {
            // Unset / empty → no sink.
            std::env::remove_var("MACH_ENGINE_LOG_FILE");
            assert!(log_file_from_env().is_none());
            std::env::set_var("MACH_ENGINE_LOG_FILE", "");
            assert!(log_file_from_env().is_none());

            // Writable path → sink opened (and appends, not truncates).
            let dir = std::env::temp_dir().join("engine-telemetry-test");
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("log-file-cases.log");
            std::fs::write(&path, b"prior\n").unwrap();
            std::env::set_var("MACH_ENGINE_LOG_FILE", &path);
            assert!(log_file_from_env().is_some());
            assert_eq!(
                std::fs::read(&path).unwrap(),
                b"prior\n",
                "append must not clobber"
            );

            // Missing parent directory → visible fallback, no sink, no panic.
            std::env::set_var(
                "MACH_ENGINE_LOG_FILE",
                dir.join("no-such-subdir").join("x.log"),
            );
            assert!(log_file_from_env().is_none());

            // Non-UTF-8 path → still opened, not silently ignored. Linux
            // only: APFS refuses a non-UTF-8 file name with `EILSEQ`.
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::ffi::OsStrExt;
                let non_utf8 = dir.join(std::ffi::OsStr::from_bytes(b"log-\xff.log"));
                std::env::set_var("MACH_ENGINE_LOG_FILE", &non_utf8);
                assert!(log_file_from_env().is_some(), "non-UTF-8 path must work");
                let _ = std::fs::remove_file(&non_utf8);
            }

            std::env::remove_var("MACH_ENGINE_LOG_FILE");
            let _ = std::fs::remove_file(&path);
        }
    }

    #[cfg(feature = "otel")]
    #[test]
    fn the_export_timeout_follows_the_otlp_timeout_variables() {
        use std::time::Duration;

        const VARS: [&str; 2] = [
            "OTEL_EXPORTER_OTLP_METRICS_TIMEOUT",
            "OTEL_EXPORTER_OTLP_TIMEOUT",
        ];
        let _guard = OTEL_ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: serialized via `OTEL_ENV_LOCK`.
        let set = |key: &str, val: Option<&str>| unsafe {
            match val {
                Some(val) => std::env::set_var(key, val),
                None => std::env::remove_var(key),
            }
        };

        set(VARS[0], None);
        set(VARS[1], None);
        assert_eq!(super::otel::export_timeout(), Duration::from_secs(10));
        set(VARS[1], Some("30000"));
        assert_eq!(super::otel::export_timeout(), Duration::from_secs(30));
        set(VARS[0], Some("5000"));
        assert_eq!(super::otel::export_timeout(), Duration::from_secs(5));
        set(VARS[0], None);
        set(VARS[1], None);
    }

    /// One sequential test covers all OTLP env-var combinations so parallel
    /// tests do not race on process-global environment variables.
    #[cfg(feature = "otel")]
    #[test]
    fn otlp_exporters_require_explicit_endpoint() {
        use super::otel;
        use crate::prometheus::OtlpMetrics;

        const VARS: [&str; 4] = [
            "OTEL_SDK_DISABLED",
            "OTEL_EXPORTER_OTLP_ENDPOINT",
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
            "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
        ];

        let _guard = OTEL_ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let clear = || {
            // SAFETY: serialized via `OTEL_ENV_LOCK` with
            // `a_capture_flush_without_an_exporter_says_so`.
            unsafe {
                for key in VARS {
                    std::env::remove_var(key);
                }
            }
        };
        let set = |key: &str, val: &str| {
            // SAFETY: serialized via `OTEL_ENV_LOCK` (see above).
            unsafe { std::env::set_var(key, val) };
        };

        let check = |traces: Option<&str>, metrics: Option<&str>| {
            assert_eq!(otel::traces_endpoint().as_deref(), traces);
            assert_eq!(otel::metrics_endpoint().as_deref(), metrics);
        };

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        // Unset and whitespace-only → neither exporter is built (even outside a tokio runtime).
        for raw in [None, Some(""), Some("   ")] {
            clear();
            if let Some(val) = raw {
                set("OTEL_EXPORTER_OTLP_ENDPOINT", val);
            }
            check(None, None);
            assert!(otel::build_tracer_provider(super::OtlpTraces::Grpc).is_none());
            assert!(
                otel::otlp_metric_reader(&OtlpMetrics::Grpc)
                    .unwrap()
                    .is_none()
            );
        }

        // Generic endpoint enables both traces and metrics exporters.
        clear();
        set("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4317");
        check(Some("http://127.0.0.1:4317"), Some("http://127.0.0.1:4317"));
        rt.block_on(async {
            assert!(otel::build_tracer_provider(super::OtlpTraces::Grpc).is_some());
            assert!(
                otel::otlp_metric_reader(&OtlpMetrics::Grpc)
                    .unwrap()
                    .is_some()
            );
        });

        // Signal-specific endpoints enable only their own signal.
        clear();
        set(
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
            "http://127.0.0.1:4317",
        );
        check(Some("http://127.0.0.1:4317"), None);
        rt.block_on(async {
            assert!(otel::build_tracer_provider(super::OtlpTraces::Grpc).is_some());
            assert!(
                otel::otlp_metric_reader(&OtlpMetrics::Grpc)
                    .unwrap()
                    .is_none()
            );
        });

        clear();
        set(
            "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
            "http://127.0.0.1:4317",
        );
        check(None, Some("http://127.0.0.1:4317"));
        rt.block_on(async {
            assert!(otel::build_tracer_provider(super::OtlpTraces::Grpc).is_none());
            assert!(
                otel::otlp_metric_reader(&OtlpMetrics::Grpc)
                    .unwrap()
                    .is_some()
            );
        });

        // Signal-specific endpoint overrides the generic endpoint.
        set("OTEL_EXPORTER_OTLP_ENDPOINT", "http://generic:4317");
        set("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://traces:4317");
        set("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", "http://metrics:4317");
        check(Some("http://traces:4317"), Some("http://metrics:4317"));

        // `OTEL_SDK_DISABLED=true` (case-insensitive) disables both; `false` does not.
        set("OTEL_SDK_DISABLED", "TRUE");
        check(None, None);
        assert!(otel::build_tracer_provider(super::OtlpTraces::Grpc).is_none());
        assert!(
            otel::otlp_metric_reader(&OtlpMetrics::Grpc)
                .unwrap()
                .is_none()
        );

        set("OTEL_SDK_DISABLED", "false");
        check(Some("http://traces:4317"), Some("http://metrics:4317"));

        clear();
    }
}
