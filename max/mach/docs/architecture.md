# Mach engine architecture

Current high-level design of the Mach inference engine. This is a working
document for contributors and may evolve with implementation.

## Purpose

Mach is a Rust inference engine that serves MAX-compiled MEF models over a
tonic gRPC API and streams generated tokens. It is responsible for:

- Loading a `max export` pipeline artifact (`.m`): its compiled graphs, one
  MEF per role (decoder or fused spec decoder, sampler, overlap feed, and
  the vision or expert-parallel graphs it needs), and the model weights.
- Managing request admission, continuous batching, KV cache allocation, and
  request completion.
- Driving MAX/MLRT execution on GPU.
- Exposing an OpenAI-independent gRPC token stream and model capability
  metadata.
- Reporting request, scheduler, runtime, and profiling telemetry.

Mach does not own tokenization, chat-template rendering, OpenAI HTTP semantics,
or production artifact generation. Those are handled by the orchestrator,
tokenizer services, and MEF generation tooling.

The experimental pipeline entry point adds one stage process per GPU, on one
host or across several, and a replica coordinator that owns the KV page IDs
through one unified pool engine.
Each stage owns its MEF, weights, and physical KV (an arena over its layers) for
its layer interval. Across hosts, the leader alone runs the coordinator and
the public server, a supervisor on each other host runs and watches that
host's stage processes, and the boundary between two hosts is an ordinary
NCCL edge. See
[pipeline parallelism](pipeline-parallelism.md) for artifacts, completion
ownership, and the serving command.

DeepSeek-V4.1 serves from its `max export` pipeline artifact, which keeps
dequantization, compact-scale expansion and the Engram feeds inside the graph;
see [DeepSeek-V4.1-Flash](models/deepseek-v4.1-flash.md).

## System map

```mermaid
flowchart LR
  Client["gRPC client / orchestrator"] --> Server["engine-server"]
  Server --> Handle["EngineHandle"]
  Handle --> Driver["engine-driver::Engine"]

  Driver --> Scheduler["engine-sched"]
  Driver --> Executor["engine-rt::Executor"]
  Driver --> KV["engine-kv"]
  Driver --> Runtime["engine-rt::RuntimeBridge"]

  Scheduler --> KV
  Scheduler --> Batch["ReadyBatch"]
  Batch --> Executor
  Executor --> Runtime
  Executor --> KV
  Runtime --> MAX["MAX / MLRT"]
```

The main crate boundaries are:

- `engine-cli`: parses flags, loads the pipeline artifact or diffusion bundle
  `--model` names, builds the engine, and starts the gRPC server.
  `engine_cli::boot_engine` runs the same boot in another process without the
  gRPC server; call it once per process, inside a multi-threaded tokio runtime,
  after `engine_rt::ensure_mojo_jit_lib_paths()`.
- `engine-server`: validates gRPC requests, submits them to the engine, streams
  tokens, handles disconnect cancellation, and serves model capability metadata.
- `engine-driver`: owns the engine lifecycle, shared runtime/KV handles, the
  engine loop thread, and shutdown behavior. Its `artifact` module
  (engine-executor in logs) serves a pipeline artifact from its own records:
  its boot builds the runtime, model, KV cache and scheduler from the
  artifact, the checkpoint and the flags, and `ModelExecutor` runs the
  graphs. The executor holds the KV caches (whose derived layout is the
  topology), the planned inputs, the capture runner, one overlap chain
  (plain, speculative or off), and the decoder with its sampler (sampled,
  speculative or block diffusion).
- `engine-sched`: owns request lifecycle state, scheduling policy, batch
  construction, grammar state, speculative-decoding state, and result
  advancement.
- `engine-kv`: owns the unified KV pool. A pure `pool` module (no GPU, FFI or
  `engine-core` types) does the bookkeeping: huge-page geometry, allocation,
  prefix index, eviction, request lifecycle, recurrent rungs and tier plans. A
  thin device adapter (`UnifiedKvCache`) allocates the arena, creates the leaf
  views and builds the per-step KV inputs.
- `engine-rt`: owns MAX runtime calls, model execution,
  sampling, graph capture/replay, and the overlap chain
  (`step_chain.rs`). Every input map hands its per-step
  device inputs to the graph input stager (`graph_input_stager.rs`), which
  owns their device buffers and issues the step's host-to-device copies.
- `engine-core`: defines shared value types and trait boundaries between the
  driver, scheduler, KV cache, runtime bridge, sampler, and executor. It also
  owns the MiniMax-H3 host planners consumed by the audio-video executor;
  `engine-rt` has no separate packing, RoPE, or VAE planner implementation.
- `engine-telemetry`: owns request timing, metrics, tracing helpers, and the
  Prometheus endpoint.

## Startup lifecycle

Startup is intentionally front-loaded so serving failures happen before the
engine accepts traffic.

1. `engine-cli` parses serving flags. `--model` names a
   [pipeline artifact](serving.md#serving-a-pipeline-artifact) or a
   [diffusion bundle](diffusion.md); anything else is refused.
2. For a pipeline artifact, `engine_driver::artifact::boot` builds and
   allocates each part from the artifact, the checkpoint and the flags, runs
   the prefill and decode-capture warmups unless `--no-device-graph-capture`
   (a speculative-decoding artifact captures its fused graph's verify steps),
   loads the artifact's overlap feed and pre-sizes its token pads under
   overlap, and `Engine::from_parts` assembles them. The KV pool is sized by
   the [memory ledger](gpu-memory.md#kv-sizing-one-knob).
3. For a diffusion bundle, `engine-cli` opens the runtime on the bundle's
   devices, loads the bundle's stages into its executor, and assembles on the
   same `Engine::from_parts` through `EngineParts::diffusion()`, which checks
   the bundle, builds a leafless `UnifiedKvCache` and a sequential FIFO
   scheduler. Nothing is warmed or captured on this path.
4. `Engine::run()` starts the engine loop on its own thread.
5. `engine-server` starts the tonic service and exposes `Generate`,
   `GetModelInfo`, and `grpc.health.v1.Health`.

### Health reporting and drain

`engine-server` registers `grpc.health.v1.Health` on the same listener as
`InferenceEngine`, under three keys answering two different questions:

- `""` (the spec's overall-server key) and `modular.mach.v1.InferenceEngine`
  answer "can this process take a request right now?" They go `NOT_SERVING`
  when a drain begins or the engine loop exits.
- `liveness` answers "is this process worth keeping?" It goes `NOT_SERVING`
  only when the engine loop exits.

`engine-cli` binds the port only after the boot and `Engine::run()`
return, with every key already `SERVING`. During the model load
the port is closed, so every key, `liveness` included, answers connection
refused, and a probe cannot tell a loading engine from a dead one. A supervisor
that checks `liveness` must gate it behind a startup check whose budget covers
the load, such as a Kubernetes `startupProbe`. Without one, a load that outlasts
the liveness check's failure budget restart-loops.

No `Check` can tell the two signals apart today. The port is closed during the
load, and a drain stops the server accepting in the same step that lowers
readiness, so a `Check` during a drain gets no answer on any key (see below).
`liveness` is a key of its own for what readiness may carry later, such as load
shedding or dependency health. Liveness must not follow those, or a replica
that is only busy, or cut off from a dependency, would be restarted.
`modular.mach.v1.InferenceEngine` is registered alongside `""` for clients that
check one service by name, such as a future health-`Watch` integration.

Once ready, a watch polls `EngineHandle::is_serving()` every 250 ms; when it
turns false (the engine loop has exited: every new RPC answers `UNAVAILABLE`,
and a stream already open gets no further token), all three keys go
`NOT_SERVING` and stay there. Without it a replica whose loop died would read
healthy on every key and never be restarted. The watch stands
down once a drain begins: the process is exiting, so a loop exit during the
drain needs no restart. Standing down also releases the watch's reference to
the engine. The drain leaves the engine running, and only `Engine::Drop` stops
it, so a watch that ran on would never see a deliberate stop and would keep the
engine alive until tokio's runtime shuts down.

Nothing detects an engine loop that is alive but wedged, such as a hung forward
pass or a deadlock. `is_serving()` stays true, and the health RPCs are answered
on the tokio runtime rather than the loop thread, so every key stays `SERVING`
and such a replica is neither pulled from rotation nor restarted.

The kubelet's `grpc` probe handler speaks plaintext h2c and has no TLS support,
so adding TLS to the engine port would silently break every probe.

MAX's runtime init installs its own SIGTERM / SIGINT handler, which re-raises
with the default action. tokio's handler chains to whatever it finds installed,
so `engine-cli` resets both signals to `SIG_DFL` before registering for them;
otherwise SIGTERM kills the process before the drain starts.

On SIGTERM / SIGINT the serving keys go `NOT_SERVING` and the server is told to
stop accepting, then graceful shutdown runs bounded by `--shutdown-timeout`
(default 30). Exceeding it drops the server future rather than calling
`process::exit`, so `Engine::Drop` still runs. Both steps happen together, so
nothing external observes the intermediate state. For the rest of the drain a
`Check` gets no answer on any key: the listener stays bound, so the kernel
still completes a TCP connect, but the server accepts no new connection and
sends `GOAWAY` on open ones. The flip is for `Watch` streams opened before the
drain: one delivers the flip and then ends, on every key, `liveness` included.
Graceful shutdown waits for every open stream and a `Watch` has no end of its
own, so one client would otherwise hold every drain to the deadline.
`InferenceServer` itself lowers readiness and ends open `Watch` streams once its
shutdown future resolves, before it stops accepting, so no embedder of
`engine-server` can leave that out. `engine-cli` does both first, so the
server's repeat changes nothing.

The engine deliberately has no in-process lame-duck delay. Holding the accept
loop open would only help consumers that watch this process, and it cannot help
a request already dialing. A `preStop` sleep on the container is the right
mechanism: it delays SIGTERM itself, so in-flight and new streams both keep
working and every routing path drains. The operator owns it.

`--shutdown-timeout` bounds the drain, not the exit. Engine teardown follows
the drain whether it finishes or hits the deadline: `Engine::Drop` joins the
engine loop thread, which first finishes the step in progress, and then
releases dKV and GPU state. A supervisor's termination grace period must
therefore cover any `preStop` delay, `--shutdown-timeout`, and a margin for that
teardown, or its SIGKILL cuts the teardown short. On the MAX driver backend, a
same-host dKV store's margin must also cover unpinning the host slab, which
takes seconds per 100 GiB, plus a re-pin when a reconnect was pinning one as the
drain began, plus up to 10 s for dKV's background tasks to stop. A wedged dKV
copy lane or driver call holds that teardown with no bound, so only the SIGKILL
ends it. See [dKV](dkv.md). A probe-level grace period, which applies when a
liveness probe rather than a pod delete initiates the kill, can be shorter.
Unless the probe's timeout is too tight for the node, a liveness kill means the
engine loop has exited or the process cannot answer, so no stream it cuts could
have finished, and a shorter grace restarts the replica sooner at the cost of
skipping that teardown. A loop wedged in a step never joins, so that case always
ends in SIGKILL.

### Multi-device registration

A pipeline artifact records the accelerator ordinals it was exported for, and
the boot opens the runtime over them in that order (`RuntimeBridge::open`).
The first is the primary device. With more than one accelerator the bridge
enables bidirectional GPU peer access before the first collective and
initializes each device's `Signals` buffer to MAX's contract (zeroed barrier
counters, FP32 `-0.0` in the Lamport region) with a synchronous upload, because
`+0.0` means "already written" and a zero-fill can race the first collective.
A host-JIT MEF also needs the Mojo JIT pointed at the `compiler_rt` / `mgprt`
libraries beside the loaded `libmax`; `ensure_mojo_jit_lib_paths` does that and
must run at the top of `main`, single-threaded, before the async runtime spawns
workers. The Lamport offsets, the caller-override rules for the JIT paths, and
the resolution order live with the code in
`crates/engine-rt/src/runtime_bridge.rs`.

## Request lifecycle

```mermaid
sequenceDiagram
  participant C as Client
  participant S as engine-server
  participant E as Engine
  participant R as RequestManager
  participant P as DefaultSchedulingPolicy
  participant X as Executor
  participant M as MAX / MLRT

  C->>S: Generate
  S->>S: validate geometry
  S->>E: submit
  E->>R: enqueue request
  E->>P: wake scheduler
  P->>R: drain incoming / cancellations
  P->>P: choose prefill/decode rows
  P->>X: ReadyBatch
  X->>M: execute MEF / sampler / spec path
  M-->>X: output tensors
  X-->>P: ExecutionResult
  P->>P: advance request state (Requests)
  P-->>S: stream token / done / error
  S-->>C: GenerateResponse stream
```

Every request starts in prefill, then moves to decode after its prompt has been
processed. The exception is a request that imports its prompt's KV from a
prefill engine ([disaggregation](disaggregation.md)): it waits off the batch
until the KV lands, then enters decode directly. Continuous batching lets rows
enter and leave independently. The
scheduler constructs each `ReadyBatch`; the executor never decides which
requests should run.

For terminology such as rows, steps, prefill, decode, and ragged token layout,
see [batching model](batching.md).

## Control and data ownership

Mach keeps scheduling decisions, GPU execution, and page allocation separated:

- The gRPC service owns ingress validation and stream delivery. It does not
  mutate scheduler state directly.
- `RequestManager` owns the cross-thread half of request bookkeeping:
  submission and cancellation are any-thread APIs. The scheduler owns the
  rest in `Requests`, one entry per drained request with its phase.
- `DefaultSchedulingPolicy` returns logical decisions from a read-only
  snapshot. It does not allocate KV pages or build executor inputs.
- `Scheduler` turns logical decisions into physical `ReadyBatch` values. This
  is where requests are admitted into the KV pool and grown (or preempted when
  the pool is short), spec drafts are selected, and requests are marked in
  flight. A grammar step's masks are published after launch, through its gate.
- `UnifiedKvCache` owns the pool's bookkeeping (one `pool::Engine` per DP
  replica) and the GPU arena. The scheduler and the executor hold the same
  `Arc<UnifiedKvCache>`, one concrete type with no trait in front of it. The
  scheduler calls admit, grow, commit, release, preempt and build step; only
  the executor touches leaf views and bindings.
- `Executor` owns model input wiring, MAX execution, sampler execution, graph
  capture/replay, overlap launch/retire, and the fused spec graph's verify
  steps. Sampling is per request: temperature, top-k, top-p, and seed arrive on
  the gRPC request, resolve against the engine's `SamplerConfig` defaults, and
  ride each row's `SequenceInfo.sampling` into the sampler. Penalties ride
  `SequenceInfo.penalty`: the presence, frequency and repetition values, the
  counts of the request's generated tokens, and the request's unique prompt
  tokens for the repetition pass (see
  [logit penalties](speculative-decoding.md#logit-penalties)).
- `RuntimeBridge` is the only component that calls the MAX C API and internal
  MAX/MLRT shims.

This split keeps scheduler tests mostly CPU-only while isolating MAX handle
ownership and GPU pointer lifetimes inside `engine-rt`.

## The engine loop

Mach serves from one loop, on one thread (`engine:loop`). It constructs a batch,
runs it through MAX, and commits the result.

The loop takes one of two shapes, chosen from executor capability rather than
from a mode flag:

- **Overlap**, when the artifact's overlap feed is loaded: the loop launches
  batch N before it retires batch N-1, so host work (the D2H copy,
  detokenization, stop checks) runs behind the forward pass.
- **Plain**, otherwise: construct, execute, commit, in order.

Both shapes overlap host with device work without a second thread. Constructing
batch N happens while N-1 is still on the device, because N-1 is launched and
not yet retired.

`Engine::step()` runs a single plain iteration on the caller's thread. It is the
same code path, not a third loop.

Overlap is not CUDA graph capture. Graph capture/replay is an executor/runtime
optimization, and the two are configured separately.

## KV cache model

All per-request model state lives in one pool per device. The arena, the huge
pages, the **leaf** kinds and the little pages each request holds are in
[KV cache](kv-cache.md#mental-model) and [Leaves](kv-cache.md#leaves).

Key properties:

- Page assignment is scheduler-driven and pool-owned: the scheduler asks to
  admit, grow, commit, release or preempt, and the pool decides which pages.
- The pool planner owns the geometry, and startup is refused when a model does
  not fit ([KV cache](kv-cache.md#arena-and-geometry)). A pipeline artifact too
  long for its pool serves a shorter max length instead.
- GPU leaf views are executor-readable and allocated once at startup.
- Prefix caching reuses full prompt pages by hash when enabled, as a joint depth
  every leaf can serve; recurrent checkpoints are cached pages in the same pool.
- Admission is demand-based: a request is admitted when the pool can satisfy its
  next chunk plus the decode reserve of running rows. Under pressure the
  scheduler preempts the youngest seated request (recompute-only, resumed from
  the prefix cache) so the oldest always progresses.
- Speculative decoding reserves enough target KV for `K + 1` possible committed
  tokens plus the drafter's writes past them.
- Overlap defers releases through leases so in-flight GPU work never reads
  reused pages.

See [KV cache](kv-cache.md) for geometry, prefix caching, admission and
metadata details, and [recurrent state](recurrent-state.md) for rungs.

## Feature layers

Feature-specific docs own the detailed contracts. At this level:

- Scheduling is decode-first FIFO with options for chunked prefill and
  in-flight batching. See
  [scheduling](scheduling.md).
- Grammar-constrained decoding attaches per-row token masks and uses sampler
  variants that can enforce them. See
  [constrained decoding](constrained-decoding.md).
- Speculative decoding is scheduler-generic; the artifact's fused
  `spec_decoder` graph drafts and verifies, and its records name the draft
  method. See
  [speculative decoding](speculative-decoding.md).
- Recurrent state gives a hybrid model's recurrent layers one fixed-size page
  per request in recurrent leaves of the same pool, and page-aligned checkpoints
  (rungs, cached pages like any other) let a hybrid model reuse a KV prefix. See
  [recurrent state pools and checkpoints](recurrent-state.md).
- Overlap scheduling launches the next decode step before the previous step is
  committed on the host, using the artifact's feed graph to keep token flow
  on device. See
  [overlap scheduling](overlap-scheduling.md).
- Expert parallelism serves MoE models: the artifact's one-time `ep_init`
  handshake graph runs at boot. See [expert parallelism](expert-parallelism.md).
- A decoder whose collectives read their group's memory as inputs gets it
  from the artifact's one-time `collective_init` graph, run at boot. See
  [collective regions](collective-regions.md).
- Multimodal serving (gemma4 vision) accepts raw encoded image bytes at the
  service boundary, decodes them on a bounded CPU pool, and runs a vision
  encoder MEF inside the executor's prefill path; the scheduler builds the
  per-batch vision inputs and manages embedding-cache lifetime. See
  [multimodal serving](multimodal.md).
- Image generation (FLUX.2-Klein diffusion) serves a sha256-bound MEF
  bundle through the same engine loop: one denoise step per decode
  iteration, KV-less admission priced at zero pages, a manifest-driven
  stage interpreter in the executor, and raw RGB8 streamed over
  `GenerateImage`. See [image generation](diffusion.md).
- Block-diffusion text generation (DiffusionGemma) serves a registered
  `BLOCK_DIFFUSION` denoiser MEF beside the causal encoder: the encoder
  commits tokens into the paged KV cache, the denoiser writes canvas K/V
  into uncommitted slots, and the whole denoise loop (entropy-bound
  acceptance, self-conditioning, a linear temperature schedule) runs inside
  one engine iteration, returning the accepted canvas as a multi-token
  window. See [block diffusion](design/block-diffusion-serving.md).
- CUDA graph capture/replay reduces per-step launch overhead and is managed by
  the artifact executor's capture runner ([graph capture](graph-capture.md)).
  A capture key is the KV tree's attention key at the shape: a depth-64 MHA
  group whose artifact cache record carries its query head count keys the
  dense split by it (`MhaLeaf::resolve_attn_key`), so a replay keeps the same
  split as eager execution. Device-resident MLA metadata uses its schema's
  record — `[batch, q_max_seq_len, num_partitions]`, then the mixed-step
  decode view where the export declares it — and separate host partition
  scalars, one count per view.
- Instrumentation is split across request timing, scheduler/runtime counters,
  tracing, Prometheus metrics, logs, and NVTX scopes. See
  [instrumentation](instrumentation.md) and [diagnostics](diagnostics.md).

## Design invariants

These invariants are useful when changing code or diagnosing failures:

- Runtime geometry must match compiled MEF geometry.
- Request lifecycle state is scheduler-owned after submission.
- The executor consumes `ReadyBatch`; it does not schedule.
- The pool owns KV page assignment; the executor only reads leaf views and
  per-step metadata.
- In-flight requests must not be scheduled twice, except in the explicit
  overlap path where the loop and scheduler maintain a depth-1 contract.
- Grammar masks are valid for the next sampled token only.
- Vision encode is prefill-only: decode batches never carry vision inputs, and
  a request without media takes the text path byte-identically.
- Diffusion is KV-less through the same loop: the cache has zero leaves, so
  image requests hold zero pages (KV-pressure preemption is structurally
  unreachable), and a text
  boot is byte-identical to an engine built without image-generation
  support.
- Speculative decoding must keep draft width `K` and target KV reserve width
  `K + 1` distinct (see
  [batching](batching.md#speculative-decoding-adds-a-third-axis)).
- Every weight is host-origin: MAX reads each one from a host pointer at init.
- Graph capture is a runtime concern, but some compile-time graph choices
  determine whether capture can succeed.

## Current trade-offs and future direction

Mach is intentionally lower-level than MAX Serve today. That gives the team a
small Rust engine for scheduling experiments, shadow traffic, and explicit MEF
loading, but it also exposes artifact, weight-loading, KV, and model-ABI details
that should not remain hand-managed in production.

Current trade-offs:

- MEFs are explicit runtime inputs. This makes compatibility visible, but it
  requires humans and deployment config to keep engine images, MAX SHAs, model
  checkpoints, and weight ownership in sync.
- Mach owns a Rust safetensors loader: it mmaps the checkpoint and binds each
  tensor under the pipeline artifact's weight-transform rules (renames,
  bitcasts, ignores). Any per-tensor computation, such as MoE packing,
  quantized scale handling, or sharding, belongs in the MAX graph, not in Mach.
- Mach owns its KV manager: a unified, Jenga-style pool of typed huge pages
  (see [KV cache](kv-cache.md)). It is easy to test (the pure
  `pool` module runs without a GPU) but has costs: exact geometry (the default)
  means a model whose leaf pages share few factors gets a large huge page and a
  coarse retype, which padding shrinks for paged leaves but not yet for
  recurrent ones. Recompute-only preemption and no swap are known limits, and
  production KV likely needs dtype-aware
  pages and structured block events. An off-device tier and connector semantics
  exist: the `LeafTier` seam with the dKV backend (`engine-dkv`, one
  connector per leaf), gated behind the `dkv` cargo feature and `--dkv-endpoint`
  (see [KV cache](kv-tiers.md#tier-seam-and-page-identity)) — but the connector
  contract still needs to align with MAX's broader KV stack.
- The runtime bridge registers one device set per process and serves tensor
  parallelism, expert parallelism and in-engine data parallelism across it, as
  the artifact records them: models that declare it (today MiniMax-M3 `ep8-dp2`
  and `ep8-dp8`) run one replica per device group in one process, each with its
  own KV pool, with replica placement in the scheduler and optional
  cross-replica prefix copies (see
  [KV cache](kv-prefix-cache.md#data-parallel-prefix-ownership)). Replication
  across processes is still the orchestrator's job.
- Admission is still evolving. Cancellation on client disconnect is wired and
  tested, but bounded queues, explicit backpressure, deadlines, and overload
  behavior are part of making shadow-traffic behavior production-safe.
- Concurrency is currently expressed through several local knobs: gRPC stream
  limits, incoming queues, active decode rows, KV capacity, dispatch depth, and
  benchmark concurrency. These need one explicit admission and capacity model.

Expected direction:

- Have Mammoth own the storage, caching, validation records, rollout, and
  rollback of `max export` artifacts.
- Treat several Mach crates as staging boundaries, not necessarily final
  ownership boundaries. Weight loading, MEF artifact metadata, KV connector
  contracts, and multimodal schema handling should move into MAX libraries or
  shared APIs when the contracts stabilize.
- Keep Mach focused on runtime serving concerns: request lifecycle, scheduling,
  admission, streaming, telemetry, and the thin bridge from declared artifacts
  to executor inputs.
- Decouple concurrency control from batch construction and model execution.
  Admission, queue bounds, per-request deadlines, stream backpressure, and KV
  capacity should be enforced before work becomes scheduler or executor state.
- Reuse MAX-owned model, weight, KV, and artifact contracts instead of growing
  parallel Mach-only versions when the same concept must be shared by MAX
  pipelines, MAX Serve, and Mammoth.
- Make production support conditional on validation artifacts, not on a local
  recipe. A serving profile should resolve to an artifact, compatibility
  check, and smoke result before traffic reaches the engine.

## Open design areas

This document describes the current engine design, not a finished production
contract. Active areas that may change include:

- Device rebinding and portability of exported MEFs across GPU ordinals, host
  targets, and distributed topologies.
- Multimodal routing beyond the in-executor gemma4 vision path and the
  `encoder-*` crates: encoders for other model families and orchestrator-side
  media routing.
- Priority scheduling, admission control, and preemption policy.
- Unified concurrency budgets for queued requests, active sequences, KV pages,
  grammar compilation, in-flight batches, and streaming backpressure.
- Remote artifact lifecycle and validation with Mammoth.
- Prefill/decode disaggregation: see its
  [open questions](disaggregation.md#open-questions).

## Pipeline worker lifetime

Worker connections must cover the declared stage count. A request's pages
return to the pool only once every work ticket carrying one of its rows has
retired.

The internal pipeline worker runs stage execution and transport teardown on one
execution thread. Losing its plan or event stream stops that thread and drains
its executor, including when the connection is idle or event publication is
blocked. The supervisor must replace the failed worker before reconnecting.

## Related docs

- [Glossary](glossary.md)
- [Batching model](batching.md)
- [Scheduling](scheduling.md)
- [Image generation](diffusion.md)
- [KV cache](kv-cache.md)
- [Recurrent state pools and checkpoints](recurrent-state.md)
- [Speculative decoding](speculative-decoding.md)
- [Overlap scheduling](overlap-scheduling.md)
- [Expert parallelism](expert-parallelism.md)
- [Constrained decoding](constrained-decoding.md)
- [GPU memory](gpu-memory.md)
- [Instrumentation](instrumentation.md)
- [Diagnostics](diagnostics.md)
- [Orchestrator serving](orchestrator-serving.md)
