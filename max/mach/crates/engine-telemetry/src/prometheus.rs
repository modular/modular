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
//! Pull-based Prometheus `/metrics` endpoint for the engine binaries.
//!
//! [`install_meter_provider`] wires a [`prometheus::Registry`] into the global
//! OpenTelemetry meter provider so instruments created via [`crate::meter`]
//! feed the registry. [`serve`] runs a small HTTP server that answers
//! `GET /metrics` with the registry contents in Prometheus text format.

use std::{
    collections::HashSet,
    convert::Infallible,
    error::Error,
    fmt::Write as _,
    sync::{
        Arc, Mutex, OnceLock, PoisonError, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use http_body_util::Full;
use hyper::{
    Method, Request, Response, StatusCode, body::Bytes, server::conn::http1, service::service_fn,
};
use hyper_util::rt::{TokioIo, TokioTimer};
use opentelemetry_sdk::metrics::{Aggregation, Instrument, SdkMeterProvider, Stream};
use prometheus::{Encoder, Registry, TextEncoder};
use tokio::net::TcpListener;
use tracing::{debug, warn};

use crate::test_scope::{TelemetryHandle, current_handle};

/// Maximum time a single connection may take before it is dropped.
///
/// Sized for the longest *legitimate* request rather than for `/metrics` alone:
/// a CPU capture blocks for its whole window and must not be cut off mid-run.
///
/// This is a budget for work, not the slow-loris defense; that is
/// [`HEADER_READ_TIMEOUT`], which stays short whatever this grows to.
const CONNECTION_TIMEOUT: Duration = Duration::from_secs(crate::cpu::MAX_CAPTURE_SECONDS + 30);

/// How long a client may take to send a complete request head.
///
/// Bounds slow-loris clients on the default-exposed port independently of
/// [`CONNECTION_TIMEOUT`]: dribbling a request head holds a task and a socket
/// without ever asking the server to do work, so it gets the short bound even
/// though a capture the server accepted gets the long one.
///
/// hyper arms this as soon as it begins waiting for a head, so it doubles as
/// the keep-alive idle timeout — an idle connection closes this long after its
/// last response, which is why the idle close is not logged as an error.
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(10);

/// How often the background task refreshes the cached `/metrics` snapshot.
const METRICS_REFRESH_INTERVAL: Duration = Duration::from_secs(2);

/// Gathers `registry` now and encodes it in the Prometheus text format.
///
/// # Errors
///
/// Returns an error if a metric family cannot be encoded.
pub fn encode(registry: &Registry) -> Result<String, prometheus::Error> {
    TextEncoder::new().encode_to_string(&registry.gather())
}

/// Gather and encode the registry off the async executor.
async fn snapshot(registry: &Registry) -> Option<Bytes> {
    let registry = registry.clone();
    tokio::task::spawn_blocking(move || match encode(&registry) {
        Ok(text) => Some(Bytes::from(text)),
        Err(e) => {
            warn!("engine-telemetry: failed to encode metrics: {e}");
            None
        }
    })
    .await
    .ok()
    .flatten()
}

/// The installed meter provider, retained so [`shutdown`] can flush it on exit.
static PROVIDER: OnceLock<SdkMeterProvider> = OnceLock::new();

/// The registry [`install_meter_provider`] created, for callers that install it
/// and later want to summarize it without threading the handle through — the
/// benchmark harness, which has no HTTP server to hold one.
static REGISTRY: OnceLock<Registry> = OnceLock::new();

/// Serializes installation so the first caller wins the whole install, not just
/// the `OnceLock::set` race. Without it two concurrent first installs could set
/// [`REGISTRY`] from one provider and the global meter provider from the other.
static INSTALL: Mutex<()> = Mutex::new(());

/// How the meter provider pushes metrics over OTLP.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum OtlpMetrics {
    /// Under the `otel` feature, push over gRPC to the endpoint the
    /// `OTEL_EXPORTER_OTLP_*` variables name. Without it, push nothing.
    #[default]
    Grpc,
    /// Push over OTLP/HTTP. `None` takes the endpoint and headers from the
    /// `OTEL_EXPORTER_OTLP_*` variables. `Some` pushes to that endpoint and
    /// sends none of their headers. Needs the `otel` feature.
    Http(Option<String>),
    /// Push nothing.
    Off,
}

// TODO(MXSERV-1389): this setup, and the OTLP/HTTP push its `Http` variant
// selects, exist for the cascade worker, which runs the engine inside the
// max serve process. Revisit once every `max serve` start runs on Mach.
/// What [`install_meter_provider_with`] installs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MeterSetup {
    /// How metrics are pushed over OTLP.
    pub otlp: OtlpMetrics,
    /// Metrics the engine neither serves nor pushes, compared with every `.`
    /// read as `_`. Each must name an instrument of [`crate::metrics`].
    pub drop_metrics: Vec<String>,
    /// Attributes added to the resource of every metric the provider pushes.
    pub resource: Vec<(String, String)>,
}

/// The setup of the installed provider.
static INSTALLED: OnceLock<MeterSetup> = OnceLock::new();

/// The installed registry, if [`install_meter_provider`] has run.
#[must_use]
pub fn installed_registry() -> Option<Registry> {
    if let Some(ctx) = crate::context::current() {
        return Some(ctx.registry.clone());
    }
    REGISTRY.get().cloned()
}

/// Capture arm/disarm hooks, held as plain fn pointers so this leaf telemetry
/// crate need not depend on the MAX runtime shim (`max-sys-internal`); the binary
/// (`engine-cli`) wires them to `max_sys_internal::profiling::{enable,disable}`
/// via [`set_profile_controls`]. The per-request auto-arm coordinator calls them
/// on its refcount edges; unwired (tests / no shim) they are safe no-ops.
static PROFILE_ENABLE: OnceLock<fn()> = OnceLock::new();
static PROFILE_DISABLE: OnceLock<fn()> = OnceLock::new();

/// Register the capture arm/disarm hooks used by the per-request auto-arm.
/// Idempotent (first set wins). Call once at startup, before [`serve`] begins.
pub fn set_profile_controls(enable: fn(), disable: fn()) {
    let _ = PROFILE_ENABLE.set(enable);
    let _ = PROFILE_DISABLE.set(disable);
}

// ---- Arm coordinator ------------------------------------------------------
// The on-demand capture is process-global, so it is refcounted across the
// in-flight requests that asked for kernel tracing (`x-mach-trace-level`): the
// hardware enable hook fires when the count goes 0→1 and disable when it returns
// to 0 (which makes the executor stop + save + export on its next step), or
// `--kernel-trace-disarm-linger-ms` later (see [`set_disarm_linger`]).

struct ArmState {
    request_refcount: usize,
    hw_armed: bool,
    /// When set, the refcount has reached 0 but the hardware stays armed until
    /// this deadline — see [`set_disarm_linger`]. Cleared by a new arm (the
    /// capture simply stays up) or by the expiry itself.
    disarm_at: Option<Instant>,
}

static ARM: std::sync::Mutex<ArmState> = std::sync::Mutex::new(ArmState {
    request_refcount: 0,
    hw_armed: false,
    disarm_at: None,
});

/// Mirrors `ArmState::disarm_at.is_some()` so the executor's per-iteration
/// [`reconcile_arm_linger`] costs one relaxed load rather than a mutex when no
/// disarm is pending — which is every iteration outside a linger window.
/// Written only under the [`ARM`] lock.
static DISARM_PENDING: AtomicBool = AtomicBool::new(false);

/// Linger in milliseconds; 0 disarms on the 1→0 edge. See
/// [`set_disarm_linger`].
static DISARM_LINGER_MS: AtomicU64 = AtomicU64::new(0);

/// Keep the capture armed for `linger` after the last trace-requesting request
/// finishes, instead of disarming on the 1→0 edge.
///
/// Disarming stops and saves the whole accumulated trace inline on the executor
/// thread, so sampled tracing pays one full serialize per sampled request. A
/// linger longer than the gap between sampled requests collapses those flushes
/// into one, at the cost of recording the idle gap. Zero (the default) keeps
/// the immediate-disarm behavior.
pub fn set_disarm_linger(linger: Duration) {
    DISARM_LINGER_MS.store(
        u64::try_from(linger.as_millis()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
}

fn arm_lock() -> std::sync::MutexGuard<'static, ArmState> {
    ARM.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Drive the hardware arm state to `request_refcount > 0`, calling the
/// enable/disable hook only on a change. A no-op (leaving `hw_armed` untouched)
/// when the hook is unwired, so a later `set_profile_controls` + arm reconciles.
fn reconcile_arm(st: &mut ArmState) {
    let want = st.request_refcount > 0;
    if want == st.hw_armed {
        return;
    }
    let hook = if want {
        PROFILE_ENABLE.get()
    } else {
        PROFILE_DISABLE.get()
    };
    if let Some(f) = hook {
        f();
        st.hw_armed = want;
    }
}

fn request_arm() {
    let mut st = arm_lock();
    st.request_refcount += 1;
    // A request arriving inside the linger window cancels the pending disarm:
    // the capture never stopped, so there is no flush and no restart.
    st.disarm_at = None;
    DISARM_PENDING.store(false, Ordering::Relaxed);
    reconcile_arm(&mut st);
}

fn request_disarm() {
    let mut st = arm_lock();
    st.request_refcount = st.request_refcount.saturating_sub(1);
    if st.request_refcount == 0 && st.hw_armed {
        let linger = DISARM_LINGER_MS.load(Ordering::Relaxed);
        if linger > 0 {
            st.disarm_at = Some(Instant::now() + Duration::from_millis(linger));
            DISARM_PENDING.store(true, Ordering::Relaxed);
            return;
        }
    }
    reconcile_arm(&mut st);
}

/// Fire a linger-deferred disarm whose deadline has passed.
///
/// Driven from the executor's per-iteration capture reconcile, immediately
/// before the capture state is read, so the lowered intent is observed by the
/// same iteration that stops and saves the trace. An engine that goes idle
/// mid-linger leaves the disarm pending until the next forward pass — the same
/// idle-flush gap an immediate disarm already has.
pub fn reconcile_arm_linger() {
    if !DISARM_PENDING.load(Ordering::Relaxed) {
        return;
    }
    let mut st = arm_lock();
    let Some(deadline) = st.disarm_at else {
        return;
    };
    if Instant::now() < deadline {
        return;
    }
    st.disarm_at = None;
    DISARM_PENDING.store(false, Ordering::Relaxed);
    reconcile_arm(&mut st);
}

/// RAII guard tying the shared capture's arm state to one trace-requesting
/// request: [`acquire`](Self::acquire) increments the in-flight refcount (arming
/// on the first), and `drop` decrements it (disarming after the last, which
/// makes the executor stop + save + export on its next step — or after the
/// configured linger, see [`set_disarm_linger`]). Held by the request's
/// [`crate::timing::RequestTracker`] for its lifetime.
#[derive(Debug)]
pub struct KernelTraceArmGuard(());

impl KernelTraceArmGuard {
    #[must_use]
    pub fn acquire() -> Self {
        request_arm();
        Self(())
    }
}

impl Drop for KernelTraceArmGuard {
    fn drop(&mut self) {
        request_disarm();
    }
}

/// Build a small static-body response.
fn status_response(status: StatusCode, body: &'static str) -> Response<Full<Bytes>> {
    Response::builder()
        .status(status)
        .body(Full::new(Bytes::from_static(body.as_bytes())))
        .expect("static response")
}

/// Build the single global OpenTelemetry meter provider and return the registry
/// that [`serve`] reads.
///
/// The provider always carries a Prometheus reader backing the returned
/// registry; when the `otel` feature is enabled and an OTLP metrics endpoint
/// (`OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` or `OTEL_EXPORTER_OTLP_ENDPOINT`) is
/// set, it additionally carries the OTLP metric reader, so the OTLP push
/// pipeline and the `/metrics` endpoint share one provider. That reader builds
/// a hyper transport, so when an OTLP metrics endpoint is configured under
/// `otel`, this must be called from inside a tokio runtime. The provider is
/// stored for [`shutdown`].
///
/// Installing is idempotent: a later call returns the registry already in
/// place. Rebuilding instead would leave the process with two registries, only
/// the newer of which receives metrics — `set_meter_provider` keeps just the
/// last provider — while [`installed_registry`] and [`shutdown`] still held the
/// first. Summaries built from that stale handle read as an idle engine.
///
/// # Errors
///
/// Returns an error if the Prometheus (or, under `otel`, the OTLP metric)
/// exporter cannot be built.
pub fn install_meter_provider() -> Result<Registry, Box<dyn Error + Send + Sync>> {
    install(None)
}

/// [`install_meter_provider`], with `setup` choosing how metrics are pushed
/// over OTLP and which metrics are dropped.
///
/// # Errors
///
/// Returns an error if an exporter cannot be built, if `setup` pushes over
/// OTLP/HTTP in a build without the `otel` feature, if `setup` drops a metric
/// the engine does not declare, or if a provider is already installed with a
/// different `setup`.
pub fn install_meter_provider_with(
    setup: &MeterSetup,
) -> Result<Registry, Box<dyn Error + Send + Sync>> {
    install(Some(setup))
}

fn install(setup: Option<&MeterSetup>) -> Result<Registry, Box<dyn Error + Send + Sync>> {
    if let Some(unknown) = setup
        .into_iter()
        .flat_map(|setup| &setup.drop_metrics)
        .find(|name| !crate::metrics::declares(name))
    {
        return Err(format!("cannot drop {unknown:?}: the engine declares no such metric").into());
    }
    // Inside a test scope the provider is already built, over the scope's own
    // registry; installing the global one would bind every other test to it.
    if let Some(ctx) = crate::context::current() {
        return Ok(ctx.registry.clone());
    }
    let _installing = INSTALL.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(registry) = REGISTRY.get() {
        if let (Some(wanted), Some(installed)) = (setup, INSTALLED.get())
            && wanted != installed
        {
            return Err(format!(
                "the meter provider is already installed with {installed:?}, not {wanted:?}"
            )
            .into());
        }
        return Ok(registry.clone());
    }
    let setup = setup.cloned().unwrap_or_default();

    let registry = Registry::new();
    let exporter = opentelemetry_prometheus::exporter()
        .with_registry(registry.clone())
        .build()?;

    let mut builder = SdkMeterProvider::builder()
        .with_reader(exporter)
        .with_resource(crate::resource_with(setup.resource.iter().map(
            |(key, value)| opentelemetry::KeyValue::new(key.clone(), value.clone()),
        )));
    if !setup.drop_metrics.is_empty() {
        let dropped: HashSet<String> = setup
            .drop_metrics
            .iter()
            .map(|n| n.replace('.', "_"))
            .collect();
        builder = builder.with_view(move |instrument: &Instrument| {
            dropped
                .contains(&instrument.name().replace('.', "_"))
                .then(|| {
                    Stream::builder()
                        .with_aggregation(Aggregation::Drop)
                        .build()
                        .ok()
                })
                .flatten()
        });
    }

    #[cfg(feature = "otel")]
    if let Some(reader) = crate::otel::otlp_metric_reader(&setup.otlp)? {
        builder = builder.with_reader(reader);
    }
    #[cfg(not(feature = "otel"))]
    if let OtlpMetrics::Http(_) = &setup.otlp {
        return Err("cannot push metrics over OTLP/HTTP: this build has no `otel` feature".into());
    }

    let provider = builder.build();
    opentelemetry::global::set_meter_provider(provider.clone());
    let _ = PROVIDER.set(provider);
    let _ = REGISTRY.set(registry.clone());
    let _ = INSTALLED.set(setup);
    // The digest's window is the lifetime of the metrics it summarizes, so its
    // clock starts with the provider rather than at first request.
    crate::digest::mark_process_start();
    Ok(registry)
}

/// Serve the metrics and profiling endpoints.
///
/// `GET /metrics` answers from a cached, pre-encoded registry snapshot refreshed
/// every [`METRICS_REFRESH_INTERVAL`]. `GET /debug/profile/digest` and
/// `/debug/profile/doctor` build the profile digest and its preflight from the
/// same registry (add `?format=md` for Markdown), and
/// `/debug/profile/trace{s,/<id>}` serve request-scoped kernel captures. A
/// non-`GET` method on one of those paths gets `405`; every other path gets
/// `404`. Per-connection errors are logged and the accept loop continues;
/// transient `accept` errors are also logged and skipped so a single failure
/// never takes the server down.
///
/// The handlers run on runtime and blocking threads, so the caller's test
/// scope, if any, is read here, when `serve` is called, and carried to each of
/// them. `tokio::spawn(serve(listener, registry))` keeps it; calling `serve`
/// inside the spawned task reads the worker thread's instead.
pub fn serve(
    listener: TcpListener,
    registry: Registry,
) -> impl Future<Output = std::io::Result<()>> + Send + 'static {
    let telemetry = current_handle();
    serve_in(listener, registry, telemetry)
}

async fn serve_in(
    listener: TcpListener,
    registry: Registry,
    telemetry: Option<TelemetryHandle>,
) -> std::io::Result<()> {
    let cache = Arc::new(RwLock::new(snapshot(&registry).await.unwrap_or_default()));

    tokio::spawn({
        let registry = registry.clone();
        let cache = Arc::clone(&cache);
        async move {
            let mut interval = tokio::time::interval(METRICS_REFRESH_INTERVAL);
            interval.tick().await; // Skip the immediate first tick.
            loop {
                interval.tick().await;
                // Skip the update on failure, keeping the last-good snapshot.
                if let Some(snapshot) = snapshot(&registry).await {
                    *cache.write().expect("metrics cache poisoned") = snapshot;
                }
            }
        }
    });

    loop {
        let stream = match listener.accept().await {
            Ok((stream, _)) => stream,
            Err(e) => {
                warn!("engine-telemetry: metrics accept error: {e}");
                // Back off briefly to avoid a hot loop on persistent failures
                // such as file-descriptor exhaustion.
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            }
        };
        let io = TokioIo::new(stream);
        let cache = Arc::clone(&cache);
        let registry = registry.clone();
        tokio::spawn(async move {
            let service =
                service_fn(move |req| handle(req, Arc::clone(&cache), registry.clone(), telemetry));
            let conn = http1::Builder::new()
                .timer(TokioTimer::new())
                .header_read_timeout(HEADER_READ_TIMEOUT)
                .serve_connection(io, service);
            match tokio::time::timeout(CONNECTION_TIMEOUT, conn).await {
                Ok(Ok(())) => {}
                // Reaching HEADER_READ_TIMEOUT on an idle keep-alive connection
                // is the normal end of a scrape, not a fault; warning here would
                // put a line in the log once per scrape interval forever.
                Ok(Err(e)) if e.is_timeout() => {
                    debug!("engine-telemetry: metrics connection closed while idle");
                }
                Ok(Err(e)) => warn!("engine-telemetry: metrics connection error: {e}"),
                Err(_) => warn!("engine-telemetry: metrics connection timed out"),
            }
        });
    }
}

/// Build a `200` carrying either JSON or Markdown, chosen by `?format=md`.
fn rendered_response(
    query: Option<&str>,
    json: &dyn Fn() -> String,
    md: &dyn Fn() -> String,
) -> Response<Full<Bytes>> {
    let markdown = query.is_some_and(|q| {
        q.split('&')
            .any(|kv| matches!(kv, "format=md" | "format=markdown"))
    });
    let (content_type, body) = if markdown {
        ("text/markdown; charset=utf-8", md())
    } else {
        ("application/json", json())
    };
    Response::builder()
        .status(StatusCode::OK)
        .header(hyper::header::CONTENT_TYPE, content_type)
        .body(Full::new(Bytes::from(body)))
        .expect("rendered response")
}

/// The `/debug/profile/{digest,doctor,cpu}` routes. Returns `None` when `path`
/// is not one of them, so the caller falls through to the remaining routes.
async fn profile_route(
    req: &Request<hyper::body::Incoming>,
    path: &str,
    registry: &Registry,
    telemetry: Option<TelemetryHandle>,
) -> Option<Response<Full<Bytes>>> {
    if !matches!(
        path,
        "/debug/profile/digest"
            | "/debug/profile/doctor"
            | "/debug/profile/cpu"
            | "/debug/profile/gpu"
    ) {
        return None;
    }
    if req.method() != Method::GET {
        return Some(status_response(StatusCode::METHOD_NOT_ALLOWED, "use GET\n"));
    }
    let query = req.uri().query().unwrap_or("").to_string();

    Some(match path {
        // The digest is the summarizing surface over everything the registry
        // holds: one bounded, ranked document instead of several hundred lines
        // of raw exposition.
        "/debug/profile/digest" => {
            let digest = with_scope(telemetry, || crate::digest::build(registry));
            rendered_response(Some(&query), &|| crate::digest::to_json(&digest), &|| {
                crate::digest::to_markdown(&digest)
            })
        }
        // Its preflight: what this build can actually measure.
        "/debug/profile/doctor" => {
            let report = with_scope(telemetry, || crate::digest::doctor(registry));
            rendered_response(
                Some(&query),
                &|| {
                    serde_json::to_string_pretty(&report).unwrap_or_else(|e| {
                        // Escaping through a `Value` keeps the response valid
                        // JSON whatever the error message contains.
                        serde_json::json!({ "error": e.to_string() }).to_string()
                    })
                },
                &|| crate::digest::doctor_to_markdown(&report),
            )
        }
        // Re-read the engine's configured kineto output and summarize it. No
        // caller-supplied path: this reads only what the engine itself was
        // configured to write.
        "/debug/profile/gpu" => {
            let trace = crate::kernel_export::configured_trace_path();
            let parsed = tokio::task::spawn_blocking(move || {
                with_scope(telemetry, || crate::gpu::ingest_trace_file(&trace))
            })
            .await
            .unwrap_or_else(|e| Err(format!("ingest task failed: {e}")));

            match parsed {
                Ok(profile) => rendered_response(
                    Some(&query),
                    &|| {
                        serde_json::to_string_pretty(&profile)
                            .unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"))
                    },
                    &|| crate::digest::gpu_to_markdown(&profile),
                ),
                Err(e) => Response::builder()
                    .status(StatusCode::NOT_FOUND)
                    .header(hyper::header::CONTENT_TYPE, "text/plain")
                    .body(Full::new(Bytes::from(format!("{e}\n"))))
                    .expect("gpu error response"),
            }
        }
        // A bounded CPU sampling capture. Blocks for the requested window, so
        // it runs on a blocking thread rather than stalling the async executor.
        _ => {
            let seconds = query_param(&query, "seconds").unwrap_or(5.0);
            let hz = query_param(&query, "hz").unwrap_or(f64::from(crate::cpu::DEFAULT_HZ));
            #[allow(clippy::cast_possible_truncation)] // Clamped inside `capture`.
            let hz = hz as i32;

            let result = tokio::task::spawn_blocking(move || {
                with_scope(telemetry, || crate::cpu::capture(seconds, hz))
            })
            .await
            .unwrap_or_else(|e| Err(format!("capture task failed: {e}")));

            match result {
                Ok(profile) => rendered_response(
                    Some(&query),
                    &|| {
                        serde_json::to_string_pretty(&profile).unwrap_or_else(|e| {
                            serde_json::json!({ "error": e.to_string() }).to_string()
                        })
                    },
                    &|| crate::digest::cpu_to_markdown(&profile),
                ),
                Err(e) => Response::builder()
                    .status(StatusCode::CONFLICT)
                    .header(hyper::header::CONTENT_TYPE, "text/plain")
                    .body(Full::new(Bytes::from(format!("{e}\n"))))
                    .expect("cpu error response"),
            }
        }
    })
}

/// Run `f` bound to the test scope that started the server, if any.
fn with_scope<R>(telemetry: Option<TelemetryHandle>, f: impl FnOnce() -> R) -> R {
    match telemetry {
        Some(handle) => handle.in_scope(f),
        None => f(),
    }
}

/// `f64` parsing accepts `NaN` and `inf`, which survive clamping and reach
/// duration arithmetic that panics on them. Treat them as absent so the caller
/// falls back to its default.
fn query_param(query: &str, key: &str) -> Option<f64> {
    query
        .split('&')
        .find_map(|kv| kv.strip_prefix(key)?.strip_prefix('='))
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

async fn handle(
    req: Request<hyper::body::Incoming>,
    cache: Arc<RwLock<Bytes>>,
    registry: Registry,
    telemetry: Option<TelemetryHandle>,
) -> Result<Response<Full<Bytes>>, Infallible> {
    // Kernel capture is armed per request via the `x-mach-trace-level` header
    // (auto-arm), so there is no operator arm/disarm route.
    //
    // Download the request-scoped Chrome-trace files produced by kernel export.
    // `GET /debug/profile/traces` lists them; `GET /debug/profile/trace/<id>`
    // returns the trace for one request id. In-cluster only, on the metrics port.
    let path = req.uri().path();

    if let Some(response) = profile_route(&req, path, &registry, telemetry).await {
        return Ok(response);
    }

    if path == "/debug/profile/traces" {
        if req.method() != Method::GET {
            return Ok(status_response(StatusCode::METHOD_NOT_ALLOWED, "use GET\n"));
        }
        let mut body = String::from("{\"traces\":[");
        for (i, (rid, size)) in crate::kernel_export::list_scoped_traces()
            .into_iter()
            .enumerate()
        {
            if i > 0 {
                body.push(',');
            }
            // `rid` is the raw request id (only its file name is sanitized);
            // JSON-escape quotes/backslashes.
            let esc = rid.replace('\\', "\\\\").replace('"', "\\\"");
            let _ = write!(body, "{{\"request_id\":\"{esc}\",\"size_bytes\":{size}}}");
        }
        body.push_str("]}");
        return Ok(Response::builder()
            .status(StatusCode::OK)
            .header(hyper::header::CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from(body)))
            .expect("traces list response"));
    }
    if let Some(request_id) = path.strip_prefix("/debug/profile/trace/") {
        if req.method() != Method::GET {
            return Ok(status_response(StatusCode::METHOD_NOT_ALLOWED, "use GET\n"));
        }
        let Some(file) = crate::kernel_export::scoped_trace_path(request_id) else {
            return Ok(status_response(
                StatusCode::NOT_FOUND,
                "no scoped trace for that request id\n",
            ));
        };
        return Ok(match std::fs::read(&file) {
            Ok(bytes) => Response::builder()
                .status(StatusCode::OK)
                .header(hyper::header::CONTENT_TYPE, "application/json")
                .header(
                    hyper::header::CONTENT_DISPOSITION,
                    format!(
                        "attachment; filename=\"{}.json\"",
                        request_id.replace('"', "")
                    ),
                )
                .body(Full::new(Bytes::from(bytes)))
                .expect("scoped trace response"),
            Err(e) => {
                warn!("engine-telemetry: cannot read scoped trace {file:?}: {e}");
                status_response(StatusCode::NOT_FOUND, "scoped trace file missing\n")
            }
        });
    }

    if req.method() != Method::GET || path != "/metrics" {
        return Ok(status_response(StatusCode::NOT_FOUND, "not found"));
    }

    let body = cache.read().expect("metrics cache poisoned").clone();
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(
            hyper::header::CONTENT_TYPE,
            TextEncoder::new().format_type(),
        )
        .body(Full::new(body))
        .expect("metrics response"))
}

/// Flush the meter provider installed by [`install_meter_provider`], if any.
pub fn shutdown() {
    if let Some(provider) = PROVIDER.get() {
        let _ = provider.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    // The only test that touches the process-global `ARM` state + profile-control
    // hooks, so it can't race another. Verifies the capture is armed while
    // `refcount > 0`, with the hw hook fired only on the 0↔1 edge.
    #[test]
    fn arm_coordinator_refcounts_requests() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static ENABLES: AtomicUsize = AtomicUsize::new(0);
        static DISABLES: AtomicUsize = AtomicUsize::new(0);
        fn en() {
            ENABLES.fetch_add(1, Ordering::SeqCst);
        }
        fn dis() {
            DISABLES.fetch_add(1, Ordering::SeqCst);
        }
        set_profile_controls(en, dis);
        let e = || ENABLES.load(Ordering::SeqCst);
        let d = || DISABLES.load(Ordering::SeqCst);

        // First trace request arms; a second does not re-enable.
        let g1 = KernelTraceArmGuard::acquire();
        assert_eq!((e(), d()), (1, 0));
        let g2 = KernelTraceArmGuard::acquire();
        assert_eq!((e(), d()), (1, 0));
        // Dropping one leaves it armed (one request still in flight).
        drop(g1);
        assert_eq!((e(), d()), (1, 0));
        // Dropping the last disarms exactly once.
        drop(g2);
        assert_eq!((e(), d()), (1, 1));

        // With a linger configured the last drop defers the disarm rather than
        // firing it. An hour, so a loaded machine cannot expire it mid-test.
        set_disarm_linger(Duration::from_hours(1));
        let g3 = KernelTraceArmGuard::acquire();
        assert_eq!((e(), d()), (2, 1), "re-arms after the earlier disarm");
        drop(g3);
        assert_eq!((e(), d()), (2, 1), "the last drop defers the disarm");
        reconcile_arm_linger();
        assert_eq!((e(), d()), (2, 1), "and the deadline has not passed");

        // A request arriving inside the window cancels the pending disarm. The
        // capture never stopped, so there is no flush and nothing to re-enable
        // — which is the whole point of the linger.
        let g4 = KernelTraceArmGuard::acquire();
        assert_eq!((e(), d()), (2, 1), "no re-enable: it was still armed");
        drop(g4);
        reconcile_arm_linger();
        assert_eq!((e(), d()), (2, 1), "deferred again by the new drop");

        // Past its deadline the deferred disarm fires, exactly once.
        set_disarm_linger(Duration::from_millis(1));
        let g5 = KernelTraceArmGuard::acquire();
        drop(g5);
        std::thread::sleep(Duration::from_millis(20));
        reconcile_arm_linger();
        assert_eq!((e(), d()), (2, 2), "fires once the deadline passes");
        reconcile_arm_linger();
        assert_eq!((e(), d()), (2, 2), "and only once");

        set_disarm_linger(Duration::ZERO);
    }

    // Installs the process-global meter provider. Installing is idempotent, so
    // a parallel test calling it shares this registry rather than displacing it;
    // a test wanting a registry of its own installs a `TestTelemetry` scope.
    #[tokio::test]
    async fn serves_metrics_in_prometheus_format() {
        let registry = install_meter_provider().unwrap();

        // Create and touch an instrument so the registry has something to emit.
        let counter = crate::meter("test").u64_counter("test_requests").build();
        counter.add(1, &[]);

        // A second install must hand back the registry that is actually
        // receiving metrics, not build a second one behind the global provider:
        // both handles have to see the counter recorded above.
        let named = |r: &Registry| {
            r.gather()
                .iter()
                .any(|f| f.name().starts_with("test_requests"))
        };
        assert!(named(&install_meter_provider().unwrap()), "re-install");
        assert!(named(&installed_registry().unwrap()), "installed_registry");

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = serve(listener, registry).await;
        });

        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).await.unwrap();

        assert!(response.starts_with("HTTP/1.1 200"), "response: {response}");
        assert!(
            response.contains("test_requests_total"),
            "response missing counter: {response}"
        );
    }

    #[tokio::test]
    async fn unknown_path_is_404() {
        let registry = Registry::new();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = serve(listener, registry).await;
        });

        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(b"GET /nope HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).await.unwrap();

        assert!(response.starts_with("HTTP/1.1 404"), "response: {response}");
    }

    /// `f64` parses these, and they reach duration arithmetic that panics on
    /// NaN. Reading them as absent puts the caller back on its default.
    #[test]
    fn non_finite_query_params_are_read_as_absent() {
        assert_eq!(query_param("seconds=2.5", "seconds"), Some(2.5));
        for query in ["seconds=NaN", "seconds=inf", "seconds=-inf"] {
            assert_eq!(query_param(query, "seconds"), None, "query: {query}");
        }
    }
}
