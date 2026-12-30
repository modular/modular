# engine-server

tonic gRPC service implementation and transport wrapper for the
Mach Inference Engine.

This crate exposes:

- **`service::InferenceServiceImpl`** — the gRPC handler. Validates
  requests, calls `EngineHandle::submit`, streams tokens via mpsc +
  `ReceiverStream`, enforces `max_new_tokens` server-side, and cancels
  the engine request on client disconnect.
- **`server::InferenceServer`** — transport wrapper. Applies sensible
  tonic settings (4096 concurrent streams, TCP / H2 keepalives) and
  exposes `serve_with_shutdown` plus `serve_with_incoming_and_shutdown`
  (the latter for test code that wants to bind port 0 without a TOCTOU
  window). Serves `grpc.health.v1.Health` from a `HealthHandle`, and
  calls its `set_draining` once the shutdown future resolves, before it
  stops accepting.
- **`health::HealthHandle`** — `grpc.health.v1` state, named as
  transitions (`set_ready`, `set_draining`) rather than raw service-name
  strings. See
  [health and drain](../../docs/architecture.md#health-reporting-and-drain).

## Plugging in an engine

`InferenceServiceImpl::new` takes anything implementing
`engine_core::EngineHandle`:

```rust
use std::sync::Arc;
use engine_core::EngineHandle;
use engine_server::health::{ENGINE_WATCH_PERIOD, HealthHandle};
use engine_server::server::InferenceServer;
use engine_server::service::{InferenceServiceImpl, ModelInfo};

let engine: Arc<dyn EngineHandle> = Arc::new(my_engine);
let service = InferenceServiceImpl::new(
    Arc::clone(&engine),
    /*default_max_new_tokens=*/ 128,
    ModelInfo::default(),
);
let health = HealthHandle::new().await;
// Watches `engine.is_serving()`; a dead run loop lowers every key.
health.set_ready(engine, ENGINE_WATCH_PERIOD).await;
let server = InferenceServer::new(service, health);

// Once Ctrl-C resolves this, the server lowers readiness and ends every open
// `Health/Watch`, which graceful shutdown would otherwise wait on for good.
server
    .serve_with_shutdown("0.0.0.0:50051".parse()?, async {
        tokio::signal::ctrl_c().await.ok();
    })
    .await?;
```

For tests, use `engine_core::FakeEngine` or `engine_core::CancelSpyEngine`
instead of a real engine.

## Test layout

- **`src/service_tests.rs`** — unit tests against the handler
  with the `FakeEngine` helpers. No port binding, no real transport.
- **`src/health.rs` `#[cfg(test)]`** — health state transitions with no
  server at all.
- **`src/server.rs` `#[cfg(test)]`** — `serve_and_shutdown` smoke test
  using `serve_with_incoming_and_shutdown` with a caller-bound port-0
  listener.
- **`tests/grpc_integration.rs`** — end-to-end client ↔ server over
  loopback. Covers the STOP path, the server-side LENGTH cap, the
  `Health/Check` wire path across the drain transition, and a
  `Health/Watch` that ends at the drain, or at shutdown alone, so
  graceful shutdown completes. That the binary also stops the accept
  loop is covered in `engine-cli`.

```sh
cargo test -p engine-server
```

See [serving a model](../../docs/serving.md) for the full server
quickstart, including `engine-cli` (the real-model binary).
