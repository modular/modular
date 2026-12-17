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
//! [`InferenceServer`] — thin tonic wrapper that owns server configuration
//! and exposes a [`serve_with_shutdown`](InferenceServer::serve_with_shutdown)
//! entry-point for the binary.

use std::{future::Future, net::SocketAddr, time::Duration};

use engine_proto::{
    engine_admin_server::EngineAdminServer, inference_engine_server::InferenceEngineServer,
};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::server::Router;
use tonic_reflection::server::v1::{ServerReflection, ServerReflectionServer};

use crate::{admin::EngineAdminImpl, health::HealthHandle, service::InferenceServiceImpl};

/// gRPC server reflection over every registered service, so `grpcurl` works
/// against a live engine without a local copy of the protos. The kubelet does
/// not use it. Optional: losing reflection must not stop the engine serving.
fn reflection_service() -> Option<ServerReflectionServer<impl ServerReflection>> {
    match tonic_reflection::server::Builder::configure()
        .register_encoded_file_descriptor_set(engine_proto::FILE_DESCRIPTOR_SET)
        .register_encoded_file_descriptor_set(tonic_health::pb::FILE_DESCRIPTOR_SET)
        .build_v1()
    {
        Ok(service) => Some(service),
        Err(error) => {
            tracing::warn!(%error, "engine-server: gRPC reflection disabled");
            None
        }
    }
}

/// Upper bound on a decoded gRPC message. tonic's 4 MiB default is too tight
/// for multimodal requests, whose `MediaItem` payloads carry raw encoded
/// media bytes rather than patch tensors.
///
/// Sized by video, not by images: a still image reaches tens of MiB, while a
/// lecture clip routinely reaches hundreds.
///
/// This must EXCEED the largest per-video cap any profile declares, not equal
/// it. A clip at exactly the model cap still carries prompt text and protobuf
/// framing, so an equal wire cap rejects it at the transport with an opaque
/// error instead of letting the model's own gate answer. 512 MiB is the
/// largest profile cap, so the wire allows a further 64 MiB of request.
const MAX_GRPC_MESSAGE_BYTES: usize = 576 * 1024 * 1024;

/// Wraps a [`InferenceServiceImpl`] and its [`EngineAdminImpl`] with tonic
/// transport configuration.
///
/// Separating configuration from the service object keeps
/// [`serve_with_shutdown`](Self::serve_with_shutdown) testable — the service
/// can be constructed in unit tests without binding a real port — and lets the
/// binary choose its own shutdown signal without coupling that logic to the
/// service implementation.
pub struct InferenceServer {
    service: InferenceServiceImpl,
    admin: EngineAdminImpl,
    health: HealthHandle,
}

impl InferenceServer {
    /// Create a new server wrapping the given service implementation, and
    /// `admin` as `EngineAdmin` on the same port.
    ///
    /// Serves `health` as `grpc.health.v1.Health` and drains it when the
    /// shutdown future resolves; keep a clone to call
    /// [`set_ready`](HealthHandle::set_ready).
    #[must_use]
    pub fn new(
        service: InferenceServiceImpl,
        admin: EngineAdminImpl,
        health: HealthHandle,
    ) -> Self {
        Self {
            service,
            admin,
            health,
        }
    }

    /// Build the configured router both serve paths share, and the shutdown
    /// future to serve it with.
    ///
    /// Single source of truth for transport settings, the registered service
    /// set and the drain, so `grpc.health.v1.Health` cannot be present or
    /// drained on one serve path and not the other. Tests drive
    /// [`serve_with_incoming_and_shutdown`](Self::serve_with_incoming_and_shutdown)
    /// while the binary uses [`serve_with_shutdown`](Self::serve_with_shutdown),
    /// so anything asserted through one only covers the other by construction.
    ///
    /// | Setting                       | Value |
    /// |-------------------------------|-------|
    /// | Max concurrent H/2 streams    | 4096  |
    /// | TCP keepalive idle            | 10 s  |
    /// | HTTP/2 keepalive ping interval| 10 s  |
    /// | HTTP/2 keepalive ping timeout | 20 s  |
    fn router(self, shutdown: impl Future<Output = ()>) -> (Router, impl Future<Output = ()>) {
        let router = tonic::transport::Server::builder()
            .max_concurrent_streams(4096)
            .tcp_keepalive(Some(Duration::from_secs(10)))
            .http2_keepalive_interval(Some(Duration::from_secs(10)))
            .http2_keepalive_timeout(Some(Duration::from_secs(20)))
            .add_service(
                InferenceEngineServer::new(self.service)
                    .max_decoding_message_size(MAX_GRPC_MESSAGE_BYTES),
            )
            .add_service(EngineAdminServer::new(self.admin))
            .add_service(self.health.grpc_service())
            .add_optional_service(reflection_service());
        let health = self.health;
        let shutdown = async move {
            shutdown.await;
            // Graceful shutdown waits for every open stream, and a `Watch`
            // ends only once a drain has begun: without this, one `Watch`
            // client holds the shutdown open for good.
            health.set_draining().await;
        };
        (router, shutdown)
    }

    /// Bind to `addr`, serve until `shutdown` resolves, then drain in-flight RPCs.
    ///
    /// Once `shutdown` resolves, readiness goes `NOT_SERVING` and every open
    /// `Watch` ends ([`HealthHandle::set_draining`]) before the server stops
    /// accepting.
    pub async fn serve_with_shutdown(
        self,
        addr: SocketAddr,
        shutdown: impl Future<Output = ()>,
    ) -> Result<(), tonic::transport::Error> {
        let (router, shutdown) = self.router(shutdown);
        router.serve_with_shutdown(addr, shutdown).await
    }

    /// Serve using an already-bound [`tokio::net::TcpListener`], draining when
    /// `shutdown` resolves, with the same health drain as
    /// [`serve_with_shutdown`](Self::serve_with_shutdown).
    ///
    /// Prefer this over [`serve_with_shutdown`](Self::serve_with_shutdown) in
    /// tests: the caller binds port 0, the OS assigns a free port, and the
    /// same file descriptor is handed directly to tonic — the port is never
    /// released between the bind and the accept loop, so there is no TOCTOU
    /// window where another process could claim it.
    pub async fn serve_with_incoming_and_shutdown(
        self,
        listener: tokio::net::TcpListener,
        shutdown: impl Future<Output = ()>,
    ) -> Result<(), tonic::transport::Error> {
        let (router, shutdown) = self.router(shutdown);
        router
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), shutdown)
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use engine_core::FakeEngine;

    use super::*;
    use crate::{health::HealthHandle, service::InferenceServiceImpl};

    /// Smoke-test: bind on a random port, send a well-formed Generate request,
    /// collect the streaming response, then shut the server down cleanly.
    #[tokio::test]
    async fn serve_and_shutdown() {
        use engine_proto::{GenerateRequest, inference_engine_client::InferenceEngineClient};
        use tokio::sync::oneshot;
        use tokio_stream::StreamExt as _;

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

        // Bind on port 0 → OS picks a free port.  The listener is passed
        // directly to tonic via `serve_with_incoming_and_shutdown` so the port
        // is never released between bind and accept — no TOCTOU window.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind failed");
        let addr = listener.local_addr().expect("local_addr failed");

        let engine: Arc<dyn engine_core::EngineHandle> = Arc::new(FakeEngine::new(vec![1, 2, 3]));
        let service =
            InferenceServiceImpl::new(engine.clone(), 128, crate::service::ModelInfo::default());
        let admin = EngineAdminImpl::new(engine, &engine_core::disagg::DisaggConfig::default());
        let server = InferenceServer::new(service, admin, HealthHandle::new().await);

        tokio::spawn(async move {
            server
                .serve_with_incoming_and_shutdown(listener, async {
                    shutdown_rx.await.ok();
                })
                .await
                .expect("server error");
        });

        // Retry connect until the accept loop is ready (avoids fixed sleep).
        let mut client = {
            let mut c = None;
            for _ in 0..20 {
                match InferenceEngineClient::connect(format!("http://{addr}")).await {
                    Ok(conn) => {
                        c = Some(conn);
                        break;
                    }
                    Err(_) => tokio::time::sleep(Duration::from_millis(10)).await,
                }
            }
            c.expect("connect failed after retries")
        };

        let req = GenerateRequest {
            token_ids: vec![99],
            max_new_tokens: 10,
            ignore_eos: false,
            structured_output: None,
            ..Default::default()
        };
        let resp = client
            .generate(tonic::Request::new(req))
            .await
            .expect("generate failed");
        let mut stream = resp.into_inner();
        let mut count = 0usize;
        while let Some(item) = stream.next().await {
            let _msg = item.expect("stream error");
            count += 1;
        }
        // FakeEngine has 3 tokens → 3 token messages + 1 done message = 4 total
        assert_eq!(count, 4);

        // Signal shutdown and verify the server exits.
        let _ = shutdown_tx.send(());
    }
}
