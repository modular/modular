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
//! Thread-bound telemetry state for tests.
//!
//! The crate keeps its metrics, phase totals and digest inputs in process
//! globals, which tests sharing one process cannot isolate. A
//! [`TelemetryContext`] holds a private copy of all of it, and a thread bound to
//! one (through [`crate::test_scope`]) reads and writes that copy instead.
//!
//! Production never binds a context, so every accessor's first step is one
//! relaxed load of [`ACTIVE_SCOPES`], which stays zero and keeps the existing
//! global path.

use std::{
    cell::Cell,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicI64, AtomicUsize, Ordering},
    },
    time::Instant,
};

use opentelemetry::{KeyValue, metrics::MeterProvider as _};
use opentelemetry_sdk::metrics::SdkMeterProvider;
use prometheus::Registry;

use crate::{
    digest::{
        RunInfo,
        schema::{CpuProfile, GpuProfile},
    },
    metrics::{DkvConnectorTotals, Metrics, PhaseExport},
    phase::PhaseRecorder,
};

/// Threads currently bound to a context, across the process. Zero in
/// production, which skips the thread-local lookup.
static ACTIVE_SCOPES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static CURRENT: Cell<Option<&'static TelemetryContext>> = const { Cell::new(None) };
}

/// Every piece of mutable telemetry state the process otherwise keeps in a
/// global, owned by one test.
///
/// Contexts are leaked rather than reference counted, so every accessor keeps
/// returning `&'static` as the global path does and no call site changes. A
/// test process creates one per test, so the leak is bounded by the test
/// count.
pub(crate) struct TelemetryContext {
    pub(crate) registry: Registry,
    /// Exports to `registry`; [`crate::meter`] hands out its meters.
    pub(crate) provider: SdkMeterProvider,
    pub(crate) metrics: Metrics,
    pub(crate) model_attrs: OnceLock<Vec<KeyValue>>,
    pub(crate) last_running: AtomicI64,
    pub(crate) dkv_totals: Mutex<DkvConnectorTotals>,
    pub(crate) phases: &'static PhaseRecorder,
    pub(crate) process_start: OnceLock<Instant>,
    pub(crate) run_info: OnceLock<RunInfo>,
    pub(crate) last_gpu: Mutex<Option<GpuProfile>>,
    pub(crate) last_cpu: Mutex<Option<CpuProfile>>,
}

impl TelemetryContext {
    /// Build a registry, a meter provider exporting to it and the instruments
    /// on that provider. Never touches the global meter provider.
    pub(crate) fn leak(phase_export: Option<PhaseExport>) -> &'static Self {
        let registry = Registry::new();
        let exporter = opentelemetry_prometheus::exporter()
            .with_registry(registry.clone())
            .build()
            .expect("a Prometheus exporter over a fresh registry");
        let provider = SdkMeterProvider::builder()
            .with_reader(exporter)
            .with_resource(crate::resource())
            .build();
        let phases: &'static PhaseRecorder = Box::leak(Box::new(PhaseRecorder::new()));
        let metrics = Metrics::new_with(&|scope| provider.meter(scope), phase_export, phases);
        let process_start = OnceLock::new();
        let _ = process_start.set(Instant::now());
        Box::leak(Box::new(Self {
            registry,
            provider,
            metrics,
            model_attrs: OnceLock::new(),
            last_running: AtomicI64::new(0),
            dkv_totals: Mutex::default(),
            phases,
            process_start,
            run_info: OnceLock::new(),
            last_gpu: Mutex::new(None),
            last_cpu: Mutex::new(None),
        }))
    }
}

impl std::fmt::Debug for TelemetryContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TelemetryContext").finish_non_exhaustive()
    }
}

/// The context this thread is bound to, or `None` on the global path.
#[inline]
pub(crate) fn current() -> Option<&'static TelemetryContext> {
    // A thread that bound itself counted itself first, so its own load sees a
    // non-zero count; Relaxed is enough for that program-order read.
    if ACTIVE_SCOPES.load(Ordering::Relaxed) == 0 {
        return None;
    }
    CURRENT.try_with(Cell::get).ok().flatten()
}

/// Bind this thread to `ctx` until [`unbind`] is called with the returned
/// previous binding.
pub(crate) fn bind(ctx: &'static TelemetryContext) -> Option<&'static TelemetryContext> {
    ACTIVE_SCOPES.fetch_add(1, Ordering::Relaxed);
    CURRENT.with(|current| current.replace(Some(ctx)))
}

/// Restore the binding [`bind`] replaced when it bound `ctx`.
pub(crate) fn unbind(ctx: &'static TelemetryContext, prev: Option<&'static TelemetryContext>) {
    // During thread teardown the slot may already be gone; nothing reads it
    // after that.
    let bound = CURRENT.try_with(|current| current.replace(prev));
    ACTIVE_SCOPES.fetch_sub(1, Ordering::Relaxed);
    // Out of order, the thread would stay bound to a scope no guard holds.
    if let Ok(bound) = bound {
        debug_assert!(
            std::thread::panicking() || bound.is_some_and(|bound| std::ptr::eq(bound, ctx)),
            "telemetry scopes must be dropped in reverse order of creation"
        );
    }
}
