# AGENTS.md

Read [Design principles](docs/design-principles.md) before writing, placing, or
reviewing any new code here — it indexes this file's crate map and hard
constraints as a checklist.

## Project overview

Mach is a Rust inference engine that serves MAX-compiled models over a tonic
gRPC API and streams generated tokens. It loads a `max export` pipeline artifact
(or a diffusion bundle) plus its weights, batches requests continuously, and
runs on GPU through MAX/MLRT.

- Rust 1.99.1 (pinned in the repo-root
  [`rust-toolchain.toml`](../../rust-toolchain.toml)), edition 2024. The crates
  under [`crates/`](crates) are members of that repo-root cargo workspace:
  `max/mach/crates/*` in its `members` list.
- The engine binary is `engine-cli`. It does not implement the model math: it
  links `libmax` plus the `max-sys-internal` shim across a C ABI.
- **Two build systems, one binary.** Bazel builds the native libraries; cargo
  builds the Rust. cargo cannot build `libmax` — its `build.rs` finds Bazel's
  output under `bazel-bin/`. See [Building and running](docs/internal/build.md).
- Public Python tooling lives in `tools/` (`gen-mef/` for diffusion bundles,
  `test-mefs/` for test fixtures); internal tooling lives in
  [`internal/tools/`](internal/tools) (`offline-benchmark/`, simulators,
  closed-source exporters).

## Quick start

Run from the repo root. Cargo commands also work from `max/mach/`: cargo walks
up to the repo-root workspace, where Mach's crates sit beside the repo's other
Rust crates. First time on a box, see the
[serving quick start](docs/internal/serving.md#quick-start) for env setup and
weights.

| Command                                                        | Does                                                    |
|----------------------------------------------------------------|---------------------------------------------------------|
| `./bazelw run //max/mach:build`                                | Debug native libs + cargo. Dev, CPU, tests.             |
| `./bazelw run //max/mach:run -- --help`                        | Build (debug), then run `engine-cli`.                   |
| `./bazelw run //max/mach:clean`                                | `cargo clean`.                                          |
| `./bazelw run --config=release //max/mach:benchmark -- <args>` | Release native libs, then run `engine-benchmark`.       |
| `cargo test -p <crate>`                                        | Fast per-crate loop while iterating.                    |
| `cargo test --workspace`                                       | The repo-root workspace, not just Mach's crates.        |
| `cargo clippy --workspace --all-targets -- -D warnings`        | The same set, warnings denied.                          |
| `./bazelw run //:format`                                       | Format. Hermetic rustfmt via rules_rust; covers Rust.   |
| `./bazelw run //:lint`                                         | Repo lint: rustfmt check, `rumdl`, `typos`, buildifier. |

Debug native libraries serve correctly on a GPU, only slower; use release
libraries for any number you quote. See
[Building and running](docs/internal/build.md) for the debug/release matrix and
[Serving a model](docs/internal/serving.md) for flags and the gRPC API.

Full verification before any push: run the `mach-quality-loop` skill. It
mirrors [`machEngine.yaml`](../../.github/workflows/machEngine.yaml) step for
step — proto codegen sync, Bazel native deps, the tokenizer test tables, clippy
`-D warnings`, and the workspace tests under `cargo nextest` plus doctests
(`with_shim` runs only as `//rust_kv/max-profiler/internal:with_shim_test`),
then both again with the shipped `dkv`, `otel`, `hevc` and `av-mux/ffmpeg`
features.

## Hard constraints

- **Zero warnings.** CI runs `cargo clippy --locked --all-targets -- -D
  warnings` over Mach's crates, one `-p` each — `--workspace` would now mean
  every crate in the repo-root workspace.
  [`scripts/cargo-packages.sh`](scripts/cargo-packages.sh) prints that list.
  `clippy::pedantic` is set crate by crate. Annotate an intentional lint with
  a scoped `#[allow(...)]` at its source; never widen a crate's allow-list to
  clear a local warning.
- **One test binary per crate.** A new `tests/*.rs` file is a `#[path]`
  module of its crate's `tests/it/main.rs`. A file that changes or reads
  process-wide state is its own `[[test]]` instead, with a comment saying why.
  `//:lint` enforces this; see
  [Integration test layout](docs/internal/build.md#integration-test-layout).
- **A green crate is not a green workspace.** `-D warnings` and struct-literal
  breakage are workspace-wide. Never push on `cargo test -p <crate>` alone.
- **Generated proto stays in sync.** `crates/engine-proto/src/gen/` is checked
  in. CI runs `buf generate` and fails on any diff — rebuild and commit it with
  the `.proto` change. `build.rs` needs `buf` on `PATH`; without it, it warns
  and keeps the checked-in files, so a `.proto` edit reaches CI stale. See
  [engine-proto BSR](docs/internal/engine-proto-bsr.md).
- **`//:lint` owns formatting, not `cargo fmt`.** The hermetic rustfmt behind
  `//:lint` is the authority. On the pinned stable toolchain `cargo fmt` warns
  about nightly-only `rustfmt.toml` keys; that warning is expected.
- **`Cargo.lock` is committed and CI builds `--locked`.** A stale lock passes
  the cargo jobs and fails the Docker image build. Any cargo invocation can
  drift it — check `git status --short Cargo.lock` before committing.
- **Ship what CI ships.** Feature-gated code (`dkv`, `otel`, `hevc`,
  `av-mux/ffmpeg`) is built, linted, and tested by CI's feature step. Code
  behind a feature is not exempt.
- **The artifact and the runtime must match.** Batch size, max length and KV
  page size are compiled into the artifact's graphs and read from its
  records; an artifact the engine cannot serve is a startup failure, not a
  fallback. Keep mach and MAX in sync — see
  [troubleshooting](docs/troubleshooting.md).
- **Read [Jenga KV principles](docs/jenga-kv-principles.md) before
  touching KV memory.** One arena, every cache state a leaf, no workarounds.
- **KV pool work per step never scales with the pool.** No scan of every huge
  page, small page, or request slot on the step path, including "rare" paths
  like a full cache. Keep incremental counts and indexes instead, and don't
  retry a failed search until its inputs change. See
  [Host cost](docs/jenga-kv-principles.md#host-cost-no-pool-sized-work-per-step).
- **Check every serving path for races and corruption.** A KV or scheduler
  change is correct only once it has been reasoned through the overlap
  scheduler, DP, TP, PP, DCP, PCP, dKV, the tiered connector, cross-replica P2P
  copies, disaggregated inference, recurrent and sliding-window models, spec
  decode, and CUDA graph capture and replay. Put the per-path conclusion in the
  PR, and test every interleaving you fix. See
  [Every serving path](docs/jenga-kv-principles.md#every-serving-path-every-time).
- **Driver needs never add a `DeviceContext` method.** Mach is swapping off
  `max-sys-internal`'s shim and onto the MAX driver C interface
  (`MLRT/include/MLRT/Driver/CAPI/DriverCAPI.h`, #107050), and `//:lint`
  rejects new `m_ext_*` functions. New driver work calls the C interface from
  Rust in `engine-rt/src/driver`. Invoke the `device-context-boundary` skill
  first for the rules the lint cannot check.
- **Driver needs never go around the driver either.** No `dlopen` of
  `libcuda`, no new `cudarc` call, no `cu*` or `hip*` function from a Mach
  crate, whatever `rdma.rs` does today. An operation the C
  interface and the shim lack is a Driver-team ticket; the crate ships with
  what exists or waits. Invoke the `vendor-api-boundary` skill first.
- **Drive engine and serving-core features from the artifact's records.**
  Every model serves from a pipeline artifact through
  [`engine-driver`'s artifact module](crates/engine-driver/src/artifact.rs)
  (engine-executor in logs and docs). Implement a new feature or optimization
  there, read from the artifact's records rather than from per-model code.
- **Update `docs/` in the same change.** Not a nicety. See
  [Documentation](#documentation) below.

## Documentation

When changing Mach code, check whether the change affects any of:

- Engine startup, request lifecycle, scheduling, batching, KV cache behavior,
  or runtime/executor ownership.
- Runtime flags, MEF compatibility, artifact requirements, graph capture,
  speculative decoding, overlap, or sampler behavior.
- User-facing setup, commands, troubleshooting, metrics, or operational
  readiness.
- Current trade-offs or future direction captured in
  [`docs/architecture.md`](docs/architecture.md).

If any item changes, update the relevant page under [`docs/`](docs) in the same
change. When nothing applies, say so explicitly — "docs: N/A, no reader-visible
behavior changed". Silence is not the check.

Every model page under [`docs/models/`](docs/models) follows the template
documented in [`docs/models/README.md`](docs/models/README.md). A new model page
follows it too.

Style:

- Keep Mach docs concise and scannable. Prefer bullets, short paragraphs, and
  direct statements over long narrative explanations.
- Put high-level design and ownership context in `docs/architecture.md`. Put
  feature mechanics in the specific feature doc.
- Link to an existing doc instead of repeating its explanation.
- `personal_doc/` is a local, untracked scratch directory. Never link to it
  from `docs/` or a README: the link is dead for every other reader. Do not
  copy its notes into `docs/` verbatim either; extract the durable
  requirement, invariant, trade-off, or open question.
- Follow
  [`docs/internal/MarkdownStyleGuide.md`](../../docs/internal/MarkdownStyleGuide.md).
  `rumdl` cannot reflow for you: fix MD013 line length by hand.

Code comments: keep them concise and explain non-obvious intent, invariants, or
trade-offs. No narration that restates the code.

## Crate map

| Crate               | Purpose                                                                                                                                                                |
|---------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `engine-core`       | Core traits, types, shared test fakes.                                                                                                                                 |
| `engine-batch`      | Plans a model's graph inputs from its artifact's input trees; the one table of group kinds.                                                                            |
| `engine-proto`      | gRPC service definition + prost-generated bindings.                                                                                                                    |
| `block-hash`        | The aHash KV block hash MAX and the orchestrator key on. `core`-only leaf; the orchestrator workspace depends on it too.                                               |
| `page-hash`         | KV-cache page hash, as a dependency-light leaf crate.                                                                                                                  |
| `engine-kv`         | The unified KV pool: one arena, every cache state a leaf. `pool::Engine` holds the bookkeeping; [`docs/kv-cache.md`](docs/kv-cache.md) has the mechanics.              |
| `engine-host-tier`  | In-process host (pinned DRAM) and disk KV tier over `rust_kv`'s tiered connector, behind `engine-kv`'s leaf-tier seam.                                                 |
| `engine-dkv`        | Bridge to the external dKV cache connector (`dkv` feature).                                                                                                            |
| `engine-disagg`     | Prefill/decode disaggregation: the KV handle, the transfer connector, and its transports (loopback; NIXL behind `nixl`).                                               |
| `engine-pp`         | Pipeline parallelism: stage artifact validation, the stage control transport, multi-node rendezvous, and completion-driven resource retirement.                        |
| `engine-sched`      | `RequestManager`, `Requests`, scheduling policies, `Scheduler`.                                                                                                        |
| `engine-rt`         | MAX `RuntimeBridge`, executor, sampler, graph capture, overlap, pipeline-stage, vision, diffusion and EP executors.                                                    |
| `engine-spec-step`  | Logical `mach` ↔ MAX speculative-decoding data contract.                                                                                                               |
| `engine-driver`     | `Engine`: the engine loop, lifecycle and shutdown. Its `artifact` module is the pipeline artifact path (engine-executor).                                              |
| `engine-server`     | tonic service + transport wrapper library.                                                                                                                             |
| `engine-cli`        | The binary: parses flags, builds an `Engine`, serves.                                                                                                                  |
| `engine-benchmark`  | Offline in-process benchmark binary (no gRPC).                                                                                                                         |
| `sched-sim`         | Offline scheduler simulator: replays a trace through the engine loop, `engine-sched` and `engine-kv` in virtual time, no GPU.                                          |
| `engine-telemetry`  | Shared observability setup for the engine binaries.                                                                                                                    |
| `multimodal`        | Pure, model-shaped multimodal prefix-cache functions.                                                                                                                  |
| `vision-preprocess` | CPU-only image preprocessing for the vision path.                                                                                                                      |
| `encoder-request`   | Request front end of the multimodal encoder.                                                                                                                           |
| `encoder-fetch`     | Resolves a referenced media item to raw encoded bytes.                                                                                                                 |
| `encoder-service`   | Token-side prototype of the encoder: media to placeholder runs and `content_key`. No tower; nothing serves from it.                                                    |
| `embedding-pull`    | The raw-TCP data plane that moves vision embedding rows from `mach-encoder` to the engine, versioned and checked against a compat digest.                              |
| `engine-encoder`    | `mach-encoder`: runs one model's vision tower on its own GPU for disaggregated encoding (EPD), with the engine's own loader and image pipeline.                        |

FFI and build plumbing: `max-sys` (raw MAX C API bindings), `max-sys-internal`
(privileged MAX/MLRT C++ internals), `max-profiler` (tool-annotation shim
bindings, at `rust_kv/max-profiler`), `engine-build-helper`.

Outside `crates/`: the Cascade Rust runtime
(`max/python/max/experimental/cascade/rust_runtime`) links the Mach worker in
behind its `mach` feature, and Bazel builds it into `//max` (see
[Cascade worker](docs/internal/cascade-worker.md)). It is a root-workspace
member, but `scripts/cargo-packages.sh` does not list it, so Mach's cargo
commands skip it. Its Mach tests run as the Bazel test `:mach_worker_test`.

## Topic docs

Start with the [glossary](docs/glossary.md) when a name does not mean what it
means elsewhere.

The reader-facing index is [`max/mach/docs/README.md`](docs/README.md): five
reader paths into the docs tree (serve a model, change the engine, understand
how it works, operate it, measure it), then a grouped topic index of every
reference page. This table answers a different question: it routes a contributor
by *what they are changing*.

| Doc                                                                                                    | Read it when                                                                                                          |
|--------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------|
| [Documentation index](docs/README.md)                                                                  | The reader-facing index of the docs tree: reader paths, then every public page by topic.                              |
| [Internal documentation index](docs/README.INTERNAL.md)                                                | Index of internal/multi-node docs under `docs/internal/` (excluded from open-source Copybara export).                 |
| [Design principles](docs/design-principles.md)                                                         | Placing or reviewing new code: crate boundaries and invariants as a checklist.                                        |
| [Building and running](docs/internal/build.md)                                                         | Building anything: the two build axes, debug vs release, dKV and FFmpeg features.                                     |
| [Serving a model](docs/internal/serving.md)                                                            | Supported models, the end-to-end path, runtime flags, the gRPC API.                                                   |
| [Architecture](docs/architecture.md)                                                                   | Touching engine design, component ownership, or startup/request lifecycle.                                            |
| [Batching model](docs/batching.md)                                                                     | Working with rows × steps, ragged `row_offsets`, or the (row, step) gating unit.                                      |
| [Scheduling](docs/scheduling.md)                                                                       | Changing request lifecycle, admission policy, the driver loop.                                                        |
| [KV cache](docs/kv-cache.md)                                                                           | Changing paged allocation, prefix caching, or per-step metadata.                                                      |
| [KV prefix cache](docs/kv-prefix-cache.md)                                                             | Changing prefix reuse: joint hits, eviction, media hashing, or the data-parallel prefix path.                         |
| [KV sliding window](docs/kv-sliding-window.md)                                                         | Changing how a window leaf frees slid-out pages, or how windowed prefill chunks are admitted and reclaimed.           |
| [KV admission and preemption](docs/kv-scheduling.md)                                                   | Changing admission, the decode reserve, decode-time growth, or the preemption rules.                                  |
| [KV step metadata and wiring](docs/kv-wiring.md)                                                       | Changing what a step carries, how the lookup tables are built, or how inputs are laid out across devices.             |
| [KV tiers and storage formats](docs/kv-tiers.md)                                                       | Changing the tier backend, the page identity the tier keys on, the KV dtype, or the sparse offload path.              |
| [Jenga KV principles](docs/jenga-kv-principles.md)                                                     | Touching KV memory: one arena, every cache state a leaf, no workarounds.                                              |
| [Recurrent state](docs/recurrent-state.md)                                                             | Touching a hybrid model's state pool sizing, the checkpoint lifecycle, or prefix reuse on a pooled model.             |
| [State-pool capture parity](docs/state-pool-capture-parity.md)                                         | Checking a pooled model's captured decode against eager, and the counts measured.                                     |
| [dKV external KV tier](docs/internal/dkv.md)                                                           | Working on the external KV cache tier: control plane, data plane, TP, failure handling.                               |
| [dKV module map](docs/internal/dkv-architecture.md)                                                    | Navigating the `engine-dkv` crate's modules.                                                                          |
| [dKV local setup](docs/internal/dkv-local-setup.md)                                                    | Bringing mach up against a local dKV store on one box.                                                                |
| [Prefill/decode disaggregation](docs/internal/disaggregation.md)                                       | Serving or changing an export or import leg: roles, page ranges, leases, fallbacks, flags.                            |
| [Pipeline parallelism](docs/internal/pipeline-parallelism.md)                                          | Serving or changing PP stages: stage processes, microbatches, stage artifacts, PP metrics.                            |
| [Speculative decoding](docs/speculative-decoding.md)                                                   | Touching MTP, DFlash or DSpark, spec flags, or the overlap + spec path.                                               |
| [Overlap scheduling](docs/overlap-scheduling.md)                                                       | Touching dispatch-before-commit, the feed graph, or the launch and retire loop.                                       |
| [Graph capture](docs/graph-capture.md)                                                                 | Touching the capture key, the warmup sweep, the memory floor, or the in-place feeds a replay takes.                   |
| [Expert parallelism](docs/expert-parallelism.md)                                                       | Serving MoE: ep-init handshake, EP input tail, per-expert weight mapping.                                             |
| [Collective regions](docs/collective-regions.md)                                                       | Touching the `collective_init` boot graph or the `collective_regions` inputs it binds.                                |
| [Constrained decoding](docs/constrained-decoding.md)                                                   | Touching grammar compile/cache, per-step masking, sampler variants, the gate, or gated grammar masks.                 |
| [Tool calling](docs/tool-calling.md)                                                                   | Touching tool-call grammars, `tool_choice` gating, or response conversion.                                            |
| [Multimodal serving](docs/multimodal.md)                                                               | Touching image/video input: the wire contract, the engine pipeline, the vision cache.                                 |
| [Vision video](docs/vision-video.md)                                                                   | Touching video decode, the clip families, or the MiniMax-M3 clip layout.                                              |
| [Vision preprocessing](docs/vision-preprocess.md)                                                      | Touching the CPU preprocessing graphs that prepare pixels for a model.                                                |
| [Vision encoder](docs/internal/vision-encoder.md)                                                      | Running the standalone `mach-encoder` service, routing images to it, or deploying it.                                 |
| [Vision encoder offload](docs/internal/vision-encoder-offload.md)                                      | Handing media to a separate encoder: the pulled-video contract, RDMA reads, media handles, and GPU-to-GPU pulls.      |
| [Qwen3.5 video contract](docs/internal/qwen35-video-contract.md)                                       | Touching Qwen3.5 video: frame sampling, resizing and the placeholder layout.                                          |
| [MiniMax-M3 image preprocessing parity](docs/internal/models/minimax-m3.md#image-preprocessing-parity) | Checking or regenerating the MiniMax-M3 image preprocessing goldens.                                                  |
| [Image generation](docs/diffusion.md)                                                                  | Touching the FLUX.2-Klein diffusion path, or the audio-video bundle format.                                           |
| [Model reference](docs/models/README.md)                                                               | Serving a specific model: its exports, flags and known limits.                                                        |
| [Model page template](docs/models/README.md)                                                           | Writing or reviewing a model reference page: the slots every page has.                                                |
| [Planning graph inputs](docs/batch-processor.md)                                                       | Touching how a pipeline artifact's input trees become graph inputs (`engine-batch`).                                  |
| [Reasoning](docs/reasoning.md)                                                                         | Touching think-then-constrain gating or response-side channel parsing.                                                |
| [Orchestrator serving](docs/internal/orchestrator-serving.md)                                          | Fronting the engine with Mammoth for an OpenAI-compatible HTTP API.                                                   |
| [Cascade worker](docs/internal/cascade-worker.md)                                                      | Serving through `max serve` with the engine in process, no gRPC hop.                                                  |
| [GPU memory](docs/gpu-memory.md)                                                                       | A large model does not fit, or the KV pool is mis-sized.                                                              |
| [Diagnostics](docs/diagnostics.md)                                                                     | Looking for opt-in stats/tuning env vars or `MACH_ENGINE_LOG_FILE`.                                                   |
| [Troubleshooting](docs/troubleshooting.md)                                                             | A weight-upload abort, an `undefined symbol`, or a mach/MAX version skew.                                             |
| [Profiling](docs/internal/profiling.md)                                                                | Finding where time goes: the digest, preflight, host phases, device summary.                                          |
| [Profiling on Kubernetes](docs/internal/profiling-k8s.md)                                              | Profiling a running engine pod: port-forward, `/proc` polling, `perf` from a node debug pod.                          |
| [Tracing](docs/internal/tracing.md)                                                                    | Tracing one request from the orchestrator span down to GPU kernels.                                                   |
| [Instrumentation](docs/instrumentation.md)                                                             | Touching Prometheus metrics, distributed tracing, or the env-var toggles.                                             |
| [Metrics reference](docs/metrics-reference.md)                                                         | Looking up what a metric family counts, its labels, units, or Prometheus name.                                        |
| [Per-request metrics](docs/per-request-metrics.md)                                                     | Reading TTFT, TPOT, prefill wait, or the other per-request timings and their caveats.                                 |
| [Phase vocabulary](docs/phase-vocabulary.md)                                                           | Pivoting between an nsys timeline, a Datadog span, and the profile digest, or reading a phase id.                     |
| [Containers](docs/internal/containers.md)                                                              | Image build, podman run, or the Datadog compose stack.                                                                |
| [Cluster simulator](docs/internal/cluster-sim.md)                                                      | Asking how a DI fleet or admission design behaves under load, before spending a bed run.                              |
| [Scheduler simulator](docs/sched-sim.md)                                                               | Comparing scheduling strategies or policy flags on one engine against an SLA, on a CPU.                               |
| [Benchmarking](docs/internal/benchmark.md)                                                             | Headline numbers and how to reproduce them. Offline harness: [`engine-benchmark`](crates/engine-benchmark/README.md). |
| [Micro-benchmarks](docs/micro-benchmarks.md)                                                           | Measuring host-side cost on a CPU (KV pool, scheduler, sampler), or adding a benchmark.                               |
| [KV cache-hit tests](docs/kv-cache-hit-tests.md)                                                       | Checking KV pool cache-hit quality on synthetic agent workloads, CPU only.                                            |
| [Offline benchmark config gen](docs/internal/offline-benchmark-config-gen.md)                          | Wiring offline benchmark metrics into the shared dashboards.                                                          |
| [engine-proto BSR](docs/internal/engine-proto-bsr.md)                                                  | Changing the `.proto`: buf codegen, the sync check, breaking rules, the BSR push.                                     |

[`docs/design/`](docs/design) holds design records and proposals. Each record
fixes a decision at a point in time: check the code before relying on one.

Repo-wide conventions — commit tags, PR body format, `BEGIN_PUBLIC` blocks —
live in the root [`CLAUDE.md`](../../CLAUDE.md).
