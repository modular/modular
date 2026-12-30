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
//! `grpc.health.v1` state for the engine, driven by the binary's lifecycle.
//!
//! The two serving keys answer "can this process take a request right now?",
//! [`LIVENESS_SERVICE`] answers "is this process worth keeping?". A drain lowers
//! only the serving keys. The engine loop exiting lowers all three, because a
//! replica that can never serve again is not worth keeping. An engine loop that
//! is alive but wedged lowers nothing.
//!
//! `engine-cli` binds the port only once the engine is running, so during the
//! load every key answers connection refused, and a liveness check needs a
//! startup check in front of it whose budget covers the load. A drain stops the
//! accept loop as it lowers readiness: no `Check` can tell the keys apart yet.
//!
//! Trap: the kubelet's `grpc` prober is plaintext h2c only. TLS on this port
//! would silently break every probe.

use std::{
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};

use engine_core::EngineHandle;
use tokio::sync::watch;
use tokio_stream::Stream;
pub use tonic_health::ServingStatus;
use tonic_health::{
    pb::{
        HealthCheckRequest, HealthCheckResponse, health_check_response,
        health_server::{Health, HealthServer},
    },
    server::{HealthReporter, HealthService, WatchStream},
};

/// Overall-server key. What a `service`-less kubelet probe asks for.
pub const OVERALL_SERVICE: &str = "";

/// For clients that health-check one service rather than the whole server.
pub const INFERENCE_SERVICE: &str = "modular.mach.v1.InferenceEngine";

/// Process-liveness key: `Serving` until the engine can never serve again. Kept
/// apart so load shedding or dependency health can later lower readiness alone.
pub const LIVENESS_SERVICE: &str = "liveness";

/// How often [`HealthHandle::set_ready`]'s watch polls
/// [`EngineHandle::is_serving`]. Well under the kubelet's 1 s minimum probe
/// period, and the poll is two atomic loads.
pub const ENGINE_WATCH_PERIOD: Duration = Duration::from_millis(250);

/// Names the engine's health transitions so callers never touch raw
/// service-name strings.
#[derive(Clone, Debug)]
pub struct HealthHandle {
    reporter: HealthReporter,
    /// Set by [`Self::set_draining`] once readiness is down. Every `Watch`
    /// stream ends on it, and so does the engine watch: the process is exiting,
    /// so a loop exit needs no restart. A drain never stops the engine, so a
    /// watch that ran on would hold its `Arc` until the runtime dropped it.
    draining: watch::Sender<bool>,
}

impl HealthHandle {
    /// Build a handle for [`InferenceServer`](crate::server::InferenceServer)
    /// to serve.
    ///
    /// Registers all three keys up front: an unregistered name answers
    /// `NOT_FOUND`, which a probe cannot tell from a broken process.
    #[must_use]
    pub async fn new() -> Self {
        let (draining, _) = watch::channel(false);
        let handle = Self {
            reporter: HealthReporter::new(),
            draining,
        };
        handle.set_loading().await;
        handle
    }

    /// The `grpc.health.v1.Health` service over this handle's state.
    pub(crate) fn grpc_service(&self) -> HealthServer<EngineHealthService> {
        HealthServer::new(EngineHealthService {
            statuses: HealthService::from_health_reporter(self.reporter.clone()),
            draining: self.draining.clone(),
        })
    }

    /// Process is up but the serving path is not usable yet.
    async fn set_loading(&self) {
        self.set_readiness(ServingStatus::NotServing).await;
        self.reporter
            .set_service_status(LIVENESS_SERVICE, ServingStatus::Serving)
            .await;
    }

    /// Engine initialized and running: take traffic, for as long as `engine`
    /// can serve.
    ///
    /// Spawns a watch that polls [`EngineHandle::is_serving`] every `period`.
    /// Without it, a run loop that dies after startup leaves every key
    /// `SERVING` while every new RPC answers `UNAVAILABLE`: the pod stays in
    /// rotation and is never restarted. `is_serving() == false` is terminal, so
    /// the watch lowers all three keys and exits.
    pub async fn set_ready(&self, engine: Arc<dyn EngineHandle>, period: Duration) {
        self.set_readiness(ServingStatus::Serving).await;
        let handle = self.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(period);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                if *handle.draining.borrow() {
                    return;
                }
                // TODO(kevinbi): `is_serving` only sees a loop that has exited,
                // so one wedged in a forward pass or a deadlock keeps every key
                // `SERVING`. Catching that needs a progress signal from the loop
                // (a step count that must advance while work is queued); add one
                // before relying on liveness for hang recovery.
                if !engine.is_serving() {
                    handle.set_failed().await;
                    return;
                }
            }
        });
    }

    /// Drain requested: lower readiness, stand the engine watch down, and end
    /// every open `Watch` stream once it has sent the change.
    ///
    /// [`InferenceServer`](crate::server::InferenceServer) calls this once its
    /// shutdown future resolves, just before it stops accepting, so no `Check`
    /// sees this state; the change is for `Watch` streams opened before the
    /// drain. Once this has returned, a repeat call changes nothing.
    pub async fn set_draining(&self) {
        // tonic-health re-sends an unchanged status, so a repeat would hand
        // every open `Watch` a second `NOT_SERVING`.
        if *self.draining.borrow() {
            return;
        }
        self.set_readiness(ServingStatus::NotServing).await;
        // After the readiness change, so a `Watch` stream delivers it before
        // it ends.
        self.draining.send_replace(true);
    }

    /// The engine can never serve again: pull the replica out of rotation and
    /// ask its supervisor for a restart.
    async fn set_failed(&self) {
        // Re-checked so the stand-down also covers a drain that began after
        // the watch's own check.
        if *self.draining.borrow() {
            return;
        }
        tracing::error!(
            "engine-server: engine can no longer serve; reporting NOT_SERVING on every health key"
        );
        self.set_readiness(ServingStatus::NotServing).await;
        self.reporter
            .set_service_status(LIVENESS_SERVICE, ServingStatus::NotServing)
            .await;
    }

    /// Current status of `service`, or `None` if unregistered. The reporter has
    /// no getter, so this asks the service what a probe would.
    pub async fn status(&self, service: &str) -> Option<ServingStatus> {
        use health_check_response::ServingStatus as Wire;

        let svc = HealthService::from_health_reporter(self.reporter.clone());
        let wire = svc
            .check(tonic::Request::new(HealthCheckRequest {
                service: service.to_string(),
            }))
            .await
            .ok()?
            .into_inner()
            .status;
        // Named rather than wildcarded, so a new proto variant fails to compile
        // instead of folding silently into `Unknown`.
        Some(match Wire::try_from(wire) {
            Ok(Wire::Serving) => ServingStatus::Serving,
            Ok(Wire::NotServing) => ServingStatus::NotServing,
            // `ServiceUnknown` is `Watch`-only; `Check` reports an unregistered
            // key as `NOT_FOUND`, handled by the `None` above.
            Ok(Wire::Unknown | Wire::ServiceUnknown) | Err(_) => ServingStatus::Unknown,
        })
    }

    /// The two serving keys are the readiness signal and always move together.
    async fn set_readiness(&self, status: ServingStatus) {
        self.reporter
            .set_service_status(OVERALL_SERVICE, status)
            .await;
        self.reporter
            .set_service_status(INFERENCE_SERVICE, status)
            .await;
    }
}

/// `tonic_health`'s service, except that every `Watch` stream ends once a
/// drain begins. Graceful shutdown waits for every open stream, and a
/// `tonic_health` stream cannot end while the server holding its status map
/// runs, so one `Watch` client would otherwise hold each drain open.
#[derive(Debug)]
pub(crate) struct EngineHealthService {
    statuses: HealthService,
    draining: watch::Sender<bool>,
}

#[tonic::async_trait]
impl Health for EngineHealthService {
    async fn check(
        &self,
        request: tonic::Request<HealthCheckRequest>,
    ) -> Result<tonic::Response<HealthCheckResponse>, tonic::Status> {
        self.statuses.check(request).await
    }

    type WatchStream =
        Pin<Box<dyn Stream<Item = Result<HealthCheckResponse, tonic::Status>> + Send>>;

    async fn watch(
        &self,
        request: tonic::Request<HealthCheckRequest>,
    ) -> Result<tonic::Response<Self::WatchStream>, tonic::Status> {
        let statuses = self.statuses.watch(request).await?.into_inner();
        let mut draining = self.draining.subscribe();
        Ok(tonic::Response::new(Box::pin(WatchUntilDrain {
            statuses,
            drain: Box::pin(async move {
                // An error means every sender, this service's included, is gone.
                let _ = draining.wait_for(|draining| *draining).await;
            }),
            drained: false,
        })))
    }
}

struct WatchUntilDrain {
    statuses: WatchStream,
    drain: Pin<Box<dyn Future<Output = ()> + Send>>,
    drained: bool,
}

impl Stream for WatchUntilDrain {
    type Item = Result<HealthCheckResponse, tonic::Status>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        // The drain before the statuses: `set_draining` changes readiness before
        // it fires the drain, so once the drain is seen that change is already
        // queued and goes out ahead of the end of the stream.
        if !this.drained {
            this.drained = this.drain.as_mut().poll(cx).is_ready();
        }
        match Pin::new(&mut this.statuses).poll_next(cx) {
            Poll::Pending if this.drained => Poll::Ready(None),
            polled => polled,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use engine_core::{FakeEngine, Submission};

    use super::*;

    /// A handle whose `is_serving` a test flips, standing in for a run loop
    /// that dies after startup.
    struct ToggleEngine {
        inner: FakeEngine,
        serving: AtomicBool,
    }

    impl ToggleEngine {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: FakeEngine::new(vec![]),
                serving: AtomicBool::new(true),
            })
        }
    }

    impl EngineHandle for ToggleEngine {
        fn submit(
            &self,
            request: Submission<'_>,
        ) -> Result<Arc<engine_core::AsyncTokenStream>, engine_core::EngineError> {
            self.inner.submit(request)
        }

        fn cancel(&self, id: engine_core::RequestId) {
            self.inner.cancel(id);
        }

        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        fn max_seq_len(&self) -> usize {
            self.inner.max_seq_len()
        }

        fn is_serving(&self) -> bool {
            self.serving.load(Ordering::Acquire)
        }

        fn reset_prefix_cache(&self) -> Option<tokio::sync::oneshot::Receiver<usize>> {
            None
        }
    }

    const FAST: Duration = Duration::from_millis(5);

    #[track_caller]
    fn assert_all(actual: [Option<ServingStatus>; 3], expected: [ServingStatus; 3]) {
        assert_eq!(actual, expected.map(Some), "[overall, inference, liveness]");
    }

    async fn snapshot(handle: &HealthHandle) -> [Option<ServingStatus>; 3] {
        [
            handle.status(OVERALL_SERVICE).await,
            handle.status(INFERENCE_SERVICE).await,
            handle.status(LIVENESS_SERVICE).await,
        ]
    }

    /// Several watch periods, so a watch that was going to fire has fired.
    async fn let_watch_run() {
        tokio::time::sleep(FAST * 10).await;
    }

    #[tokio::test]
    async fn lifecycle_transitions_leave_liveness_serving() {
        use ServingStatus::{NotServing, Serving};

        let handle = HealthHandle::new().await;
        // Fresh handle: liveness up, serving keys down until the engine loads.
        assert_all(snapshot(&handle).await, [NotServing, NotServing, Serving]);

        handle.set_ready(ToggleEngine::new(), FAST).await;
        assert_all(snapshot(&handle).await, [Serving, Serving, Serving]);

        // A drain lowers only the serving keys.
        handle.set_draining().await;
        assert_all(snapshot(&handle).await, [NotServing, NotServing, Serving]);
    }

    #[tokio::test]
    async fn engine_failure_lowers_every_key() {
        use ServingStatus::{NotServing, Serving};

        let handle = HealthHandle::new().await;
        let engine = ToggleEngine::new();
        handle.set_ready(engine.clone(), FAST).await;
        let_watch_run().await;
        assert_all(snapshot(&handle).await, [Serving, Serving, Serving]);

        engine.serving.store(false, Ordering::Release);
        let_watch_run().await;
        assert_all(
            snapshot(&handle).await,
            [NotServing, NotServing, NotServing],
        );
    }

    /// Once a drain begins the watch stands down, so a run loop that dies
    /// after that leaves liveness up.
    #[tokio::test]
    async fn engine_stopping_under_drain_keeps_liveness() {
        use ServingStatus::{NotServing, Serving};

        let handle = HealthHandle::new().await;
        let engine = ToggleEngine::new();
        handle.set_ready(engine.clone(), FAST).await;
        handle.set_draining().await;

        engine.serving.store(false, Ordering::Release);
        let_watch_run().await;
        assert_all(snapshot(&handle).await, [NotServing, NotServing, Serving]);
    }

    /// `engine-cli` drains before `InferenceServer` repeats the call, and the
    /// repeat must not hand an open `Watch` a second `NOT_SERVING`.
    #[tokio::test]
    async fn repeat_drain_sends_nothing() {
        use health_check_response::ServingStatus as Wire;
        use tokio_stream::StreamExt as _;

        let handle = HealthHandle::new().await;
        handle.set_ready(ToggleEngine::new(), FAST).await;
        // tonic-health's own stream, which does not end at the drain.
        let mut statuses = HealthService::from_health_reporter(handle.reporter.clone())
            .watch(tonic::Request::new(HealthCheckRequest {
                service: OVERALL_SERVICE.to_string(),
            }))
            .await
            .expect("registered key")
            .into_inner();
        let status = |item: Option<Result<HealthCheckResponse, tonic::Status>>| {
            item.expect("stream open").expect("status").status
        };

        assert_eq!(status(statuses.next().await), Wire::Serving as i32);
        handle.set_draining().await;
        assert_eq!(status(statuses.next().await), Wire::NotServing as i32);
        handle.set_draining().await;
        assert!(
            tokio::time::timeout(FAST, statuses.next()).await.is_err(),
            "a repeat drain re-sent readiness"
        );
    }

    #[tokio::test]
    async fn unknown_service_is_not_registered() {
        let handle = HealthHandle::new().await;
        assert_eq!(handle.status("modular.mach.v1.Nope").await, None);
    }
}
