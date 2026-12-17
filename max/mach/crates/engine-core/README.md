# engine-core

Shared types and trait surfaces for the engine crates: CPU-side value types,
the GPU-facing component traits, the model registry, and the shared test
fakes. It links no GPU code of its own; `capi_handle` wraps MAX C-API handles
from `max-sys`, and `async_token_stream` uses `tokio::sync` only.

## What lives here

| Module               | Purpose                                                                      |
|----------------------|------------------------------------------------------------------------------|
| `config`             | `Config`, `ModelParams`, `KVCacheConfig`, `InputSlotMap`, `SamplerConfig`.   |
| `model_registry`     | The per-model registry and its lookups (`params_for_id`, ...).               |
| `request`            | `Request`, `RequestId`, `GrammarSpec`, `RequestImage`.                       |
| `dtype`              | Element dtype + size helpers.                                                |
| `traits`             | `RuntimeBridge`, `Sampler`, `Executor`.                                      |
| `kv_manager`         | The unified KV value types and `LeafDecl`.                                   |
| `engine_handle`      | `EngineHandle` trait + `FakeEngine` / `CancelSpyEngine`.                     |
| `async_token_stream` | `AsyncTokenStream`: per-request bounded async ring.                          |
| `scheduling_types`   | `SchedulingState`, `RequestView`, `PrefillEntry`, ...                        |
| `ready_batch`        | `ReadyBatch`: the scheduler-to-executor handoff struct.                      |
| `capi_handle`        | RAII aliases for MAX C-API handle types.                                     |
| `pipeline_artifact`  | Reads a pipeline artifact's records for the model-agnostic path.             |
| `test_util`          | Shared fakes (`FakeBridge`, ...) behind the `test-util` feature.             |

## EngineHandle

`EngineHandle` is the abstraction the gRPC service consumes. It lives
here (not in `engine-driver`) so that `engine-server` can compile and
test without depending on the real `Engine`. Its core is
`submit(Submission)` (prompt tokens, an optional tracker and a `SubmitKind`:
text with its sampling, media, cache hint and hand-off, an image, an
audio-video clip, or label scoring; returning a
`Result<Arc<AsyncTokenStream>, EngineError>`) and `cancel(RequestId)`.

The real implementation is `engine_driver::Engine`. For tests, use one
of the helpers in this crate:

- **`FakeEngine::new(tokens)`** — `submit()` returns a stream pre-loaded
  with `tokens` and `mark_done()`. `cancel()` is a no-op.
- **`CancelSpyEngine::new(tokens)`** — same `submit()` behavior;
  `cancel()` sets an `AtomicBool`, observable via
  `was_cancelled()`.

Both fakes are `pub` so any crate's `#[cfg(test)]` block can use them
without re-implementing.

## Build / Test

```sh
cargo build -p engine-core
cargo test  -p engine-core
```
