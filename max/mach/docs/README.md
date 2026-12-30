# Mach documentation

Mach is a Rust inference engine that serves MAX-compiled models over gRPC.
These pages document it; the crate map and architecture live in
[architecture.md](architecture.md).

## Start here

Six pages answer the questions most readers arrive with. Start with the one
that matches yours.

| Page                                               | What it answers                                                                           |
|----------------------------------------------------|-------------------------------------------------------------------------------------------|
| [architecture.md](architecture.md)                 | How the engine fits together: component ownership, startup and the request lifecycle.     |
| [kv-cache.md](kv-cache.md)                         | The unified KV pool: the arena, the leaves, the page pool.                                |
| [instrumentation.md](instrumentation.md)           | Telemetry conventions, the Prometheus endpoint, distributed tracing, the env-var toggles. |
| [speculative-decoding.md](speculative-decoding.md) | MTP, DFlash and DSpark: what the engine can draft and verify.                             |
| [overlap-scheduling.md](overlap-scheduling.md)     | Dispatch before commit: the overlap path and its feed graph.                              |
| [graph-capture.md](graph-capture.md)               | Device graph capture: the capture key, the warmup sweep, the memory floor.                |

## Reader paths

| If you want to…         | Start here                                                                                  |
|-------------------------|---------------------------------------------------------------------------------------------|
| Change the engine       | [architecture.md](architecture.md) and [design-principles.md](design-principles.md)         |
| Understand how it works | [architecture.md](architecture.md) and [kv-cache.md](kv-cache.md)                           |
| Operate it              | [instrumentation.md](instrumentation.md) and [troubleshooting.md](troubleshooting.md)       |
| Measure it              | [metrics-reference.md](metrics-reference.md) and [micro-benchmarks.md](micro-benchmarks.md) |

## Engine core

How requests become batches and tokens. Start at
[overlap-scheduling.md](overlap-scheduling.md).

| Page                                               | Covers                                                                    |
|----------------------------------------------------|---------------------------------------------------------------------------|
| [scheduling.md](scheduling.md)                     | Admission policy, batch construction, the driver loop.                    |
| [batching.md](batching.md)                         | The row and step vocabulary, ragged `row_offsets`, the gating unit.       |
| [batch-processor.md](batch-processor.md)           | How a pipeline artifact's input trees become graph inputs.                |
| [overlap-scheduling.md](overlap-scheduling.md)     | Dispatch before commit, the feed graph, graph capture.                    |
| [graph-capture.md](graph-capture.md)               | The capture key, the warmup sweep, and the in-place feeds a replay takes. |

## KV cache and memory

Paged allocation, prefix reuse, and host/disk tiers. Start at
[kv-cache.md](kv-cache.md).

| Page                                                         | Covers                                                                  |
|--------------------------------------------------------------|-------------------------------------------------------------------------|
| [kv-cache.md](kv-cache.md)                                   | The arena, the leaves, the page pool, and the pool's own mechanics.     |
| [kv-prefix-cache.md](kv-prefix-cache.md)                     | Prefix reuse: joint hits, eviction, media hashing, the DP prefix path.  |
| [kv-sliding-window.md](kv-sliding-window.md)                 | How a window leaf frees slid-out pages, and windowed prefill chunks.    |
| [kv-scheduling.md](kv-scheduling.md)                         | Admission, the decode reserve, decode-time growth, and preemption.      |
| [kv-wiring.md](kv-wiring.md)                                 | What a step carries, and how inputs are laid out across devices.        |
| [kv-tiers.md](kv-tiers.md)                                   | The tier backend, the KV dtype, the packed NVFP4 cache, sparse offload. |
| [jenga-kv-principles.md](jenga-kv-principles.md)             | The rules for touching KV memory.                                       |
| [gpu-memory.md](gpu-memory.md)                               | The memory ledger that sizes the KV pool.                               |
| [cpu-serving.md](cpu-serving.md)                             | Serving a CPU export: what boots, what it refuses.                      |
| [recurrent-state.md](recurrent-state.md)                     | State pools for hybrid models, rung policy, prefix reuse.               |
| [state-pool-capture-parity.md](state-pool-capture-parity.md) | Checking a pooled model's captured decode against eager.                |

## Parallelism

How work is split across GPUs. Start at
[expert-parallelism.md](expert-parallelism.md).

| Page                                           | Covers                                                     |
|------------------------------------------------|------------------------------------------------------------|
| [expert-parallelism.md](expert-parallelism.md) | The ep-init handshake, the EP input tail, weight mapping.  |
| [collective-regions.md](collective-regions.md) | The `collective_init` graph and the regions it hands over. |

## Decoding

What the engine emits and how it is constrained. Start at
[speculative-decoding.md](speculative-decoding.md).

| Page                                               | Covers                                                    |
|----------------------------------------------------|-----------------------------------------------------------|
| [speculative-decoding.md](speculative-decoding.md) | MTP, DFlash and DSpark.                                   |
| [constrained-decoding.md](constrained-decoding.md) | Grammar compile and cache, per-step masking, the gate.    |
| [tool-calling.md](tool-calling.md)                 | `tool_choice`, tool schemas, response conversion.         |
| [reasoning.md](reasoning.md)                       | Think-then-constrain gating and response channel parsing. |

## Multimodal

Image and video input, and image generation. Start at
[multimodal.md](multimodal.md).

| Page                                         | Covers                                                                   |
|----------------------------------------------|--------------------------------------------------------------------------|
| [multimodal.md](multimodal.md)               | The wire contract, the engine pipeline, the vision cache, and the flags. |
| [vision-video.md](vision-video.md)           | Video decode and the clip families.                                      |
| [vision-preprocess.md](vision-preprocess.md) | The CPU preprocessing graphs that prepare pixels for a model.            |
| [diffusion.md](diffusion.md)                 | The FLUX.2-Klein image-generation path.                                  |

## Observability

Metrics and phase vocabulary. Start at [instrumentation.md](instrumentation.md).

| Page                                             | Covers                                                                            |
|--------------------------------------------------|-----------------------------------------------------------------------------------|
| [instrumentation.md](instrumentation.md)         | Telemetry conventions, the Prometheus endpoint, tracing, and the env-var toggles. |
| [metrics-reference.md](metrics-reference.md)     | What each metric family counts, and its labels, units, and Prometheus name.       |
| [per-request-metrics.md](per-request-metrics.md) | TTFT, TPOT, prefill wait, and the other per-request timings.                      |
| [phase-vocabulary.md](phase-vocabulary.md)       | Pivoting between an nsys timeline, a trace span, and the profile digest.          |

## Benchmarks and simulators

Measuring without a GPU cluster. Start at
[micro-benchmarks.md](micro-benchmarks.md).

| Page                                           | Covers                                                                     |
|------------------------------------------------|----------------------------------------------------------------------------|
| [micro-benchmarks.md](micro-benchmarks.md)     | Host-side cost on a CPU.                                                   |
| [kv-cache-hit-tests.md](kv-cache-hit-tests.md) | KV pool cache-hit quality on synthetic agent workloads.                    |
| [sched-sim.md](sched-sim.md)                   | Comparing scheduling policies against an SLA, on a CPU.                    |
| [agentx-session-sim.md](agentx-session-sim.md) | KV pool policies under the replayed AgentX trace, calibrated to B200 A/Bs. |

## Orientation

The map before the map. Start at [architecture.md](architecture.md).

| Page                                         | Covers                                                  |
|----------------------------------------------|---------------------------------------------------------|
| [architecture.md](architecture.md)           | Component ownership, startup and request lifecycle.     |
| [design-principles.md](design-principles.md) | Crate boundaries and invariants as a checklist.         |
| [glossary.md](glossary.md)                   | The vocabulary.                                         |
| [troubleshooting.md](troubleshooting.md)     | Symptom-indexed fixes.                                  |
| [diagnostics.md](diagnostics.md)             | The opt-in diagnostic and tuning environment variables. |

## Models

One page per model Mach serves. Start at [models/README.md](models/README.md).

| Page                                 | Covers                     |
|--------------------------------------|----------------------------|
| [models/README.md](models/README.md) | The model reference index. |

## Design records

[design/](design/README.md) holds design records and proposals: a decision
taken at a point in time, so check the code before relying on one. Each
record's status says whether the decision is live, partial or superseded.

Pages under `max/mach/docs/` describe the engine as it is now. The durable rules
live with the code that enforces them, so a change to engine behavior lands
with a change to the matching page here.
