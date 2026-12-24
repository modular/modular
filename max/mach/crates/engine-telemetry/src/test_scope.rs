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
//! Isolated telemetry for tests that share a process.
//!
//! Plain `cargo test` runs every test of a binary as a thread of one process,
//! and the crate's metrics registry, phase totals and digest inputs are process
//! globals. [`TestTelemetry::install`] gives the calling thread a private copy
//! of all of them: every `metrics::record_*`, `metrics::set_model`,
//! `phase::record`, `phase::snapshot` and `digest::build` on that thread then
//! uses the copy, and [`TestTelemetry::registry`] scrapes it. Threads with no
//! scope, including other tests', keep writing the globals and never reach it.
//!
//! A thread the test spawns starts unbound. Carry the scope to it with
//! [`TestTelemetry::handle`] and [`TelemetryHandle::enter`]; production code
//! that spawns a worker passes [`current_handle`] along the same way, which is
//! `None` outside a test.
//!
//! Test-only by intent. Nothing here changes what production exports: with no
//! scope installed, every accessor costs one relaxed atomic load and then takes
//! the global path.

use std::marker::PhantomData;

use prometheus::Registry;

use crate::{
    context::{self, TelemetryContext},
    metrics::PhaseExport,
};

/// Options for a [`TestTelemetry`] scope.
#[derive(Debug, Default)]
pub struct TestTelemetryBuilder {
    phase_export: Option<PhaseExport>,
}

impl TestTelemetryBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Export the phase timers as `max.phase.*`, as `MACH_PHASE_METRICS` does in
    /// production, without setting that variable. `None` (the default) exports
    /// none of them.
    #[must_use]
    pub fn phase_export(mut self, export: Option<PhaseExport>) -> Self {
        self.phase_export = export;
        self
    }

    /// Build an isolated registry, meter provider, metrics table and phase
    /// recorder, and bind them to the current thread until the guard drops.
    #[must_use = "the scope ends when the guard drops"]
    pub fn install(self) -> TestTelemetry {
        let ctx = TelemetryContext::leak(self.phase_export);
        TestTelemetry {
            ctx,
            _bound: TelemetryEnterGuard::bind(ctx),
        }
    }
}

/// An isolated telemetry scope bound to the thread that installed it.
///
/// Guards nest: dropping one restores whatever binding it replaced, so drop
/// them in reverse order of creation. The guard is neither `Send` nor `Sync`,
/// because the binding it undoes is thread-local.
#[derive(Debug)]
pub struct TestTelemetry {
    ctx: &'static TelemetryContext,
    _bound: TelemetryEnterGuard,
}

impl TestTelemetry {
    /// Shorthand for `TestTelemetryBuilder::new().install()`.
    #[must_use = "the scope ends when the guard drops"]
    pub fn install() -> Self {
        TestTelemetryBuilder::new().install()
    }

    #[must_use]
    pub fn builder() -> TestTelemetryBuilder {
        TestTelemetryBuilder::new()
    }

    /// The isolated Prometheus registry backing this scope.
    #[must_use]
    pub fn registry(&self) -> &Registry {
        &self.ctx.registry
    }

    /// A handle that binds other threads to this scope.
    #[must_use]
    pub fn handle(&self) -> TelemetryHandle {
        TelemetryHandle(self.ctx)
    }
}

/// The scope the current thread is bound to, if any. `None` in production and
/// in unscoped tests, so a spawn site can always pass it along.
#[must_use]
pub fn current_handle() -> Option<TelemetryHandle> {
    context::current().map(TelemetryHandle)
}

/// A `Copy + Send + Sync` reference to one scope, for binding the threads a
/// test or the code under test spawns.
#[derive(Clone, Copy)]
pub struct TelemetryHandle(&'static TelemetryContext);

impl std::fmt::Debug for TelemetryHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("TelemetryHandle")
            .field(&std::ptr::from_ref(self.0))
            .finish()
    }
}

impl TelemetryHandle {
    /// Bind the current thread to this scope until the guard drops.
    #[must_use = "the binding ends when the guard drops"]
    pub fn enter(self) -> TelemetryEnterGuard {
        TelemetryEnterGuard::bind(self.0)
    }

    /// Run `f` with the current thread bound to this scope.
    pub fn in_scope<R>(self, f: impl FnOnce() -> R) -> R {
        let _bound = self.enter();
        f()
    }
}

/// Guard from [`TelemetryHandle::enter`]; restores the previous binding on drop.
#[derive(Debug)]
pub struct TelemetryEnterGuard {
    ctx: &'static TelemetryContext,
    prev: Option<&'static TelemetryContext>,
    _not_send: PhantomData<*const ()>,
}

impl TelemetryEnterGuard {
    fn bind(ctx: &'static TelemetryContext) -> Self {
        Self {
            ctx,
            prev: context::bind(ctx),
            _not_send: PhantomData,
        }
    }
}

impl Drop for TelemetryEnterGuard {
    fn drop(&mut self) {
        context::unbind(self.ctx, self.prev);
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Barrier, thread, time::Duration};

    use prometheus::TextEncoder;

    use super::*;
    use crate::{
        digest::{self, RunInfo},
        metrics,
        phase::{self, Phase},
    };

    fn exposition(registry: &Registry) -> String {
        let mut buf = String::new();
        TextEncoder::new()
            .encode_utf8(&registry.gather(), &mut buf)
            .unwrap();
        buf
    }

    /// The sum of every sample of `name` carrying all of `tags`, or `None` if
    /// there is no such sample.
    fn sample(registry: &Registry, name: &str, tags: &[(&str, &str)]) -> Option<f64> {
        exposition(registry)
            .lines()
            .filter(|line| !line.starts_with('#'))
            .filter(|line| line.split(['{', ' ']).next() == Some(name))
            .filter(|line| {
                tags.iter()
                    .all(|(k, v)| line.contains(&format!("{k}=\"{v}\"")))
            })
            .filter_map(|line| line.rsplit_once(' ')?.1.parse::<f64>().ok())
            .reduce(|a, b| a + b)
    }

    fn refusals(registry: &Registry, model: &str) -> Option<f64> {
        sample(
            registry,
            "max_disagg_import_refusals_total",
            &[("model", model)],
        )
    }

    fn construct_calls(registry: &Registry) -> Option<f64> {
        sample(
            registry,
            "max_phase_calls_total",
            &[("phase", "sched.construct")],
        )
    }

    /// Two scopes and an unscoped writer record the same series at the same
    /// time; each scope's registry holds only its own thread's samples.
    #[test]
    fn concurrent_scopes_and_unscoped_writers_do_not_share_samples() {
        let barrier = Barrier::new(3);
        let run_scope = |model: &'static str, n: u32| {
            let telemetry = TestTelemetry::builder()
                .phase_export(Some(PhaseExport::Leaf))
                .install();
            metrics::set_model(model);
            barrier.wait();
            for _ in 0..n {
                metrics::record_disagg_import_refusal(Some(0), "can_admit_import");
                phase::record(Phase::SchedConstruct, Duration::from_millis(1));
            }
            let registry = telemetry.registry();
            (
                refusals(registry, "model-a"),
                refusals(registry, "model-b"),
                sample(registry, "max_disagg_import_refusals_total", &[]),
                construct_calls(registry),
            )
        };

        let (a, b) = thread::scope(|s| {
            let a = s.spawn(|| run_scope("model-a", 3));
            let b = s.spawn(|| run_scope("model-b", 5));
            s.spawn(|| {
                // The process recorder is shared with the crate's other unit
                // tests, which reset it under this lock.
                let _recorder = phase::test_lock();
                barrier.wait();
                for _ in 0..7 {
                    metrics::record_disagg_import_refusal(Some(0), "can_admit_import");
                    phase::record(Phase::SchedConstruct, Duration::from_millis(1));
                }
            });
            (a.join().unwrap(), b.join().unwrap())
        });

        assert_eq!(a, (Some(3.0), None, Some(3.0), Some(3.0)));
        assert_eq!(b, (None, Some(5.0), Some(5.0), Some(5.0)));
    }

    /// A scope's instruments come from its own provider, so they export whether
    /// or not the global provider was ever installed.
    #[test]
    fn a_scope_exports_without_a_global_provider() {
        let telemetry = TestTelemetry::install();
        metrics::set_model("no-global");
        metrics::record_disagg_import_refusal(None, "head_of_line");
        assert_eq!(refusals(telemetry.registry(), "no-global"), Some(1.0));
        assert_eq!(
            crate::prometheus::installed_registry().map(|r| r.gather().len()),
            Some(telemetry.registry().gather().len()),
            "installed_registry returns the scope's registry",
        );
    }

    /// Delta trackers start at zero in every scope instead of carrying the last
    /// test's value.
    #[test]
    fn delta_trackers_start_fresh_in_each_scope() {
        for _ in 0..2 {
            let telemetry = TestTelemetry::install();
            metrics::record_num_requests_running(4);
            metrics::record_dkv_connector_metrics(
                1,
                &metrics::DkvConnectorSnapshot {
                    cross_socket_copies: 5,
                    ..metrics::DkvConnectorSnapshot::default()
                },
            );
            assert_eq!(
                sample(
                    telemetry.registry(),
                    "max_scheduler_num_requests_running",
                    &[],
                ),
                Some(4.0),
            );
            assert_eq!(
                sample(
                    telemetry.registry(),
                    "dkv_connector_cross_socket_copy_count_total",
                    &[],
                ),
                Some(5.0),
            );
        }
    }

    /// Startup code reached from a test wires itself to the scope: installing
    /// the provider hands back the scope's registry, and `meter` builds on the
    /// scope's provider.
    #[test]
    fn install_and_meter_resolve_to_the_scope() {
        let telemetry = TestTelemetry::install();
        let installed = crate::prometheus::install_meter_provider().unwrap();
        crate::meter("scope-test")
            .u64_counter("scope_meter_probe")
            .build()
            .add(1, &[]);
        assert_eq!(
            sample(&installed, "scope_meter_probe_total", &[]),
            Some(1.0)
        );
        assert_eq!(
            sample(telemetry.registry(), "scope_meter_probe_total", &[]),
            Some(1.0),
        );
        let other = TestTelemetry::install();
        assert_eq!(
            sample(other.registry(), "scope_meter_probe_total", &[]),
            None
        );
    }

    /// An open phase books into the recorder it opened on, even when its guard
    /// drops on another thread with no scope bound.
    #[test]
    fn an_open_phase_books_where_it_opened() {
        let telemetry = TestTelemetry::install();
        let handle = telemetry.handle();
        let open = phase::open(Phase::SchedConstruct);
        thread::spawn(move || drop(open)).join().unwrap();
        let calls = handle.in_scope(|| {
            phase::snapshot()
                .into_iter()
                .find(|aggregate| aggregate.phase == Phase::SchedConstruct)
                .map(|aggregate| aggregate.count)
        });
        assert_eq!(calls, Some(1));
        let other = TestTelemetry::install();
        assert!(
            !phase::snapshot()
                .iter()
                .any(|aggregate| aggregate.phase == Phase::SchedConstruct && aggregate.count > 0)
        );
        drop(other);
    }

    /// `serve` reads the scope when it is called, so a server spawned onto a
    /// multi-threaded runtime answers from the scope that started it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_spawned_server_serves_its_scope() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let telemetry = TestTelemetry::install();
        digest::set_run_info(RunInfo {
            model_id: Some("served-scope".to_string()),
            ..RunInfo::default()
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(crate::prometheus::serve(
            listener,
            telemetry.registry().clone(),
        ));
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(
                b"GET /debug/profile/digest HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).await.unwrap();
        server.abort();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(response.contains("served-scope"), "{response}");
    }

    /// The last GPU and CPU captures the digest embeds belong to the scope that
    /// took them.
    #[test]
    fn profile_captures_stay_in_their_scope() {
        let telemetry = TestTelemetry::install();
        crate::gpu::record(&[]);
        *crate::cpu::last_cell()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            Some(crate::digest::schema::CpuProfile::default());
        assert!(crate::gpu::last().is_some());
        assert!(crate::cpu::last().is_some());

        let other = TestTelemetry::install();
        assert!(
            crate::gpu::last().is_none(),
            "another scope has no GPU capture"
        );
        assert!(
            crate::cpu::last().is_none(),
            "another scope has no CPU capture"
        );
        drop(other);
        assert!(crate::gpu::last().is_some());
        drop(telemetry);
    }

    /// Dropping an outer guard before an inner one would leave the thread bound
    /// to a scope nothing holds; debug builds refuse it.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "reverse order of creation")]
    fn guards_dropped_out_of_order_panic() {
        let outer = TestTelemetry::install();
        let inner = TestTelemetry::install();
        drop(outer);
        drop(inner);
    }

    /// Guards nest: the inner scope sees only its samples, and dropping it binds
    /// the thread back to the outer one.
    #[test]
    fn nested_scopes_restore_the_outer_one() {
        let outer = TestTelemetry::install();
        metrics::set_model("outer");
        metrics::record_disagg_import_refusal(None, "head_of_line");
        {
            let inner = TestTelemetry::install();
            metrics::set_model("inner");
            metrics::record_disagg_import_refusal(None, "head_of_line");
            assert_eq!(refusals(inner.registry(), "inner"), Some(1.0));
            assert_eq!(refusals(inner.registry(), "outer"), None);
        }
        metrics::record_disagg_import_refusal(None, "head_of_line");
        assert_eq!(refusals(outer.registry(), "outer"), Some(2.0));
        assert_eq!(refusals(outer.registry(), "inner"), None);
        drop(outer);
        assert!(current_handle().is_none(), "the thread is unbound again");
    }

    /// A worker thread entered through the handle records into the scope, and a
    /// scrape from a thread bound to nothing still reads the scope's phases.
    #[test]
    fn handles_carry_the_scope_to_other_threads() {
        let telemetry = TestTelemetry::builder()
            .phase_export(Some(PhaseExport::Leaf))
            .install();
        let handle = telemetry.handle();
        thread::spawn(move || {
            assert!(current_handle().is_none(), "a new thread starts unbound");
            handle.in_scope(|| {
                metrics::record_disagg_import_refusal(None, "head_of_line");
                phase::record(Phase::SchedConstruct, Duration::from_millis(2));
            });
        })
        .join()
        .unwrap();

        let registry = telemetry.registry().clone();
        let (refused, calls) = thread::spawn(move || {
            (
                sample(&registry, "max_disagg_import_refusals_total", &[]),
                construct_calls(&registry),
            )
        })
        .join()
        .unwrap();
        assert_eq!(refused, Some(1.0));
        assert_eq!(calls, Some(1.0));
    }

    /// The digest reads the scope's phase totals and run identity, so a digest
    /// test needs no process of its own.
    #[test]
    fn the_digest_reads_the_scope() {
        let telemetry = TestTelemetry::install();
        assert!(!phase::is_recording(), "a fresh scope has no phases");
        digest::set_run_info(RunInfo {
            model_id: Some("digest-scope".to_string()),
            ..RunInfo::default()
        });
        phase::record(Phase::SchedConstruct, Duration::from_millis(3));

        assert!(phase::is_recording());
        assert!(!phase::unobserved().contains(&Phase::SchedConstruct));
        let built = digest::build(telemetry.registry());
        assert_eq!(built.run.model_id.as_deref(), Some("digest-scope"));
    }

    /// Phase timers stay off unless the builder opts in, as the unset
    /// environment variable keeps them off in production.
    #[test]
    fn phase_timers_export_only_when_opted_in() {
        let telemetry = TestTelemetry::install();
        phase::record(Phase::SchedConstruct, Duration::from_millis(1));
        assert_eq!(construct_calls(telemetry.registry()), None);
    }
}
