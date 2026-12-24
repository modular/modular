# Diagnostic environment variables

Opt-in diagnostics and tuning toggles (unset = off / default). None are required
for normal runs; they print stats or adjust internal behavior.

`MACH_SPEC_PROVENANCE` must be exactly `1`, and `MODULAR_MACH_ENABLE_KINETO`
any value starting with `1`.

## Speculative decoding

| Env var                                  | Effect                                                                                                                                                                                                                     |
|------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_DEBUG_OUTPUTS`                     | Write the tensors that a debug export's graph returns for inspection to this file, per step. Boot refuses it when the graph returns none. The host waits for every step, so don't time such a run.                         |
| `MACH_ENGINE_SPEC_METRICS_INTERVAL_SECS` | Emit periodic spec metrics every N seconds (serving).                                                                                                                                                                      |
| `MACH_SPEC_PROVENANCE`                   | `1`: print a per-step provenance record (k, accepted count, verified drafts, producing path) for the spec distribution gate.                                                                                               |
| `MACH_TARGET_LOGITS_FILE`                | Append the fused spec graph's target logits (its `output3`) to this file, per prefill and decode step. Debug tap for the Gemma MTP executor; no in-tree MEF carries the output, so it prints a notice and skips otherwise. |

The target-logit dump uses the tensor's concrete `[rows, vocab]` shape and
writes every float32 element. Records contain a little-endian u64 step tag,
u8 phase, i64 row count, i64 vocabulary size, and row-major float32 data.
Unavailable shapes, non-float32 values, and mismatched element counts are
reported and skipped. Rank-three draft-proposal distributions are rejected
rather than interpreted as target logits.

A layer names a debug output with `add_debug_output` while the graph is built,
and the artifact lists what was named in a `debug_outputs` group. The engine
writes the tensors as they are. Each step that serves a request appends one JSON
line and then the tensors' bytes, in the line's order. The line holds the batch
id, each replica's first row and then the row count, the request id of each row
(null for padding), and each tensor's path, dtype and shape.

## Scheduler and ingest

| Env var                            | Effect                                                                                                                                                                                                                 |
|------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_ENGINE_GRAMMAR_MASK_THREADS` | Grammar bitmask compute pool size (default `min(available_parallelism, 16)`, or `8` when parallelism is unknown). The pool engages from two grammar rows on; a single row computes inline.                             |
| `MACH_OVERLAP_STATS_SECS`          | Emit the overlap-loop counters every N seconds while serving (see [overlap scheduling](overlap-scheduling.md#observability)). Iteration-driven, not a wall-clock heartbeat: nothing is emitted while the loop is idle. |

Media preprocessing queues by default because tonic has already received the
encoded bytes before admission. Decode concurrency and pixel memory are bounded
by the worker pool (`MACH_ENGINE_MEDIA_THREADS`); at most twice the workers in
jobs are submitted to rayon. Additional requests wait asynchronously. The
4096-stream transport limit is per connection; router concurrency caps require
hard enforcement to bound ingress. `max.media.queue_wait` includes the
semaphore wait and the rayon queue wait. The optional shed limit
(`MACH_ENGINE_MEDIA_QUEUE_DEPTH`) is for operators who prefer fast 429s and
router retries. See [multimodal serving](multimodal.md#engine-pipeline).

## Logging and telemetry

Log lines reach stderr and `MACH_ENGINE_LOG_FILE` through threads of their own
(`engine:log`, `engine:log-file`), each fed by a queue of 16,384 lines. A sink
that blocks, such as a full stderr pipe or a stalled disk, stalls only its
thread, never the scheduler loop or a request. While a queue is full, new lines
are dropped, and the sink writes `engine-telemetry: dropped N log lines while
the log sink was blocked` once it catches up, as a JSON line under
`MACH_LOG_FORMAT=json`. Every exit path the engine takes (shutdown, a fatal
error, a pipeline's end) waits up to 2 s for the sinks to write what is
queued. A crash that takes none of them, such as a signal, loses what is
still queued.

| Env var                                   | Effect                                                                                                                                                                                                                                                                                                                                                                                                                  |
|-------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_ENGINE_LOG_FILE`                    | Also write logs to this file (append; plain text, no ANSI). stderr logging and `RUST_LOG` filtering are unchanged; useful to persist long-run output such as the periodic overlap stats. Unwritable path → stderr-only with a startup warning.                                                                                                                                                                          |
| `MACH_LOG_FORMAT`                         | `json`: structured stderr lines carrying the active span's fields (`trace_id`, `span_id`, request id), so logs correlate in Datadog. Any other value keeps the human formatter. A pipeline stage process past the first tags its lines with `pp_stage` either way; see [instrumentation](instrumentation.md).                                                                                                           |
| `MACH_PHASE_METRICS`                      | Export `max_phase_*` host phase timers: `leaf` (or `1`) for 76 series per pod at most, `detail` for 264. Off when unset; see [metrics reference](metrics-reference.md#maxphase-host-phase-timers).                                                                                                                                                                                                                      |
| `MACH_CLAIM_PROBE`                        | Time the sub-steps of `sched.construct.claim` and log each one's calls, total and mean every 10 s at target `engine::claim_probe` (add `engine::claim_probe=info` to `RUST_LOG`). Probes nest: read the report as a tree. `dkv.*` probes time the dKV store's lock waits and connector calls per leaf. A PP stage logs its own probes, with `pp.tier.queue.*` and `pp.tier.serve.*` per tier call kind. Off when unset. |
| `MACH_STEP_LOG`                           | Write one JSON line per executed batch to this file: its batch id, its start, its time, each replica's rows, tokens and attention pairs, each row's cache, fed tokens and request id, and the tokens each row committed. The first line anchors the log's clock to wall time (`epoch_unix`). The [scheduler simulator](sched-sim.md#fit-the-step-times) fits its step times from it. Off when unset.                    |
| `MODULAR_MACH_ENABLE_KINETO`              | `1`: load the kineto kernel-capture plugin. Required for any kernel trace; `--kernel-trace-level` and the `x-mach-trace-level` header only arm a capture this enables. See [profiling](profiling.md).                                                                                                                                                                                                                   |
| `MODULAR_PROFILER_SHIM`                   | Path to `libmax_profiler_shim.so` when it is not beside `libmax` or already loaded in the process.                                                                                                                                                                                                                                                                                                                      |
| `MODULAR_MAX_DEBUG_PROFILING_OUTPUT_PATH` | Kernel trace output path (the same variable libkineto reads); default `/tmp/max-trace.json`. Must be a concrete file path.                                                                                                                                                                                                                                                                                              |

## dKV

| Env var                         | Effect                                                                                                                                                                                          |
|---------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MODULAR_DKV_TENANT_ID`         | Tenant id for the dKV handshake. Required non-empty with `--dkv-endpoint`: unset, the server rejects the handshake and dKV stays off (logged).                                                  |
| `MODULAR_NIXL_TRANSFER_BACKEND` | NIXL transport dKV must use: `libfabric` (EFA) or `ucx` (InfiniBand). Required with dKV, no default; the container image sets `libfabric`. See [dKV build support](build.md#dkv-build-support). |

## Synthetic weights

| Env var                  | Effect                                                                                                                                                                                                                                                                                                                                                                                                                     |
|--------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_SYNTHETIC_WEIGHTS` | A `u64` seed: random weights in place of the checkpoint, named and shaped by the artifact's weight census through its `weight_loader` rules, so an artifact exported before the census is refused. The values keep activations finite and carry no model behavior. A float dtype other than BF16, F32 or FP8 E4M3, outside block scales, is refused. The MSN perf sim's bucket runs (`engine-benchmark --buckets`) use it. |

## Driver backend

Mach's driver work runs on the
[driver C interface](../../../MLRT/include/MLRT/Driver/CAPI/DriverCAPI.h).
Startup fails unless libmax reports this build's C interface major and a minor
no older than its header's.

`RuntimeBridge::driver_view` gives a MAX tensor's driver buffer
(`M_getTensorDriverBuffer`) with the device's shared queue. Copies name device
memory as a buffer view (buffer, offset, size), never as an address, and the
driver checks each view against its buffer and the queue's device. A copy
enqueued on that queue is ordered after
`M_executeModelSync` launches without a host synchronization; a private stream
is not. Graph replay and the async and chained execute paths are untested. The
view cannot detect a tensor on a private context, so pass only graph outputs
and tensors Mach allocated. `//max/mach/crates/engine-rt:driver_gpu_test` checks
this on a GPU.

GPU memory budget variables are documented in [gpu-memory.md](gpu-memory.md);
`MACH_TEST_*` are used only by tests. Spec overlap follows the artifact's feed
unless `--no-overlap` is set; see [overlap scheduling](overlap-scheduling.md).

## Related docs

- [Troubleshooting](troubleshooting.md) — startup aborts, undefined symbols and
  version skew.
- [Instrumentation](instrumentation.md) — the metrics and spans these toggles
  feed.
- [GPU memory](gpu-memory.md) — the device memory budget variables.
- [Building and running](build.md) — the driver backend the build selects.
