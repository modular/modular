# Diagnostic environment variables

Opt-in diagnostics and tuning toggles (unset = off / default). None are required
for normal runs; they print stats or adjust internal behavior.

Most `MACH_ENGINE_SPEC_*` gates are presence-checked (`var_os(..).is_some()`),
so any value enables them, `=0` included; unset the variable to turn one off.
`MACH_SPEC_PROVENANCE` must be exactly `1`,
and `MODULAR_MACH_ENABLE_KINETO` any value starting with `1`.

## Speculative decoding

| Env var                                                              | Effect                                                                                                                                                                                                                     |
|----------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_ENGINE_SPEC_STATS`                                             | Log speculative-decode stats (engagement, accepted length, fallbacks).                                                                                                                                                     |
| `MACH_ENGINE_SPEC_TIMING`                                            | Split the MAX-backed spec path into per-step timing components.                                                                                                                                                            |
| `MACH_ENGINE_SPEC_METRICS_INTERVAL_SECS`                             | Emit periodic spec metrics every N seconds (serving).                                                                                                                                                                      |
| `MACH_ENGINE_SPEC_ALLOW_IN_FLIGHT`                                   | Opt in to combining spec decode with in-flight batching.                                                                                                                                                                   |
| `MACH_SPEC_NO_CACHE` / `MACH_SPEC_NO_DRAFTS` / `MACH_SPEC_NO_TOKENS` | Spec debug toggles (disable KV cache reuse / draft feed / token feedback).                                                                                                                                                 |
| `MACH_SPEC_PROVENANCE`                                               | `1`: print a per-step provenance record (k, accepted count, verified drafts, producing path) for the spec distribution gate.                                                                                               |
| `MACH_TARGET_LOGITS_FILE`                                            | Append the fused spec graph's target logits (its `output3`) to this file, per prefill and decode step. Debug tap for the Gemma MTP executor; no in-tree MEF carries the output, so it prints a notice and skips otherwise. |

The target-logit dump uses the tensor's concrete `[rows, vocab]` shape and
writes every float32 element. Records contain a little-endian u64 step tag,
u8 phase, i64 row count, i64 vocabulary size, and row-major float32 data.
Unavailable shapes, non-float32 values, and mismatched element counts are
reported and skipped. Rank-three draft-proposal distributions are rejected
rather than interpreted as target logits.

## Graph capture

| Env var                           | Effect                                                                                                                                                                                                                       |
|-----------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_SPEC_CAPTURE_BATCHES`       | Comma-separated batch sizes the fused-spec warmup nominates, replacing the derived ladder (`1,2,4,8,12,...` with row padding, else `1,2,3,4,8,16,...`) and its fill tier. Worth setting when the decode batch size is known. |
| `MACH_SPEC_CAPTURE_FILL`          | `0`: stop the fused-spec warmup after the ladder instead of also capturing the batch sizes between its rungs (default on without row padding).                                                                               |
| `MACH_SPEC_CAPTURE_MAX_BATCH`     | Largest batch size the fused-spec warmup considers (default and ceiling: `--max-batch-size`, or DFlash's largest capturable batch if smaller). Narrowing it concentrates the same budget on a shorter range.                 |
| `MACH_SPEC_CAPTURE_MAX_CACHE_LEN` | Cache-length ceiling for the fused-spec warmup's captures; batches past it run eager. `0` / unset = `--max-length`, itself capped at what the KV pool can claim for the batch.                                               |
| `MACH_SPEC_CAPTURE_PAD`           | `0`: turn off [row padding](graph-capture.md#row-padding) for an adapter that pads (today the Qwen3.5 family's), which then gets the exact-match ladder and its fill tier.                                                   |

## KV pool geometry

Test knobs for [page padding](kv-cache.md#page-padding); presence-checked.
Never set them in serving: a graph that ignores `page_stride` returns wrong
logits on a padded pool without failing.

| Env var                   | Effect                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
|---------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_KV_JENGA_FORCE_PAD` | Skip the padding search and stride the leaves in a bitmask (bit `i` is leaf `i`, decimal or `0x` hex: `0x5555` is every other leaf) at twice their data, the rest packed; empty and `0` are off, anything else refuses at boot. Pages then interleave with pad, so a graph that ignores `page_stride` (self-consistent at pitch `d`, even on a one-leaf model) still fails a tier or dKV round trip. See [Padding evidence](design/jenga_kv.md#padding-evidence). |

Prefix-cache policy.

| Env var                   | Effect                                                                                                                                                                                                                                                                                      |
|---------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_KV_EXACT_END_TAILS` | `1`/`true`/`yes` caches exact-end tails on every plan, `0`/`false`/`no` on none. Unset or anything else, they are on for plans with cacheable recurrent state and off for full/SWA-only plans. See [Limits](recurrent-state.md#limits). Outcomes export as `max.kv.events{event="tail_*"}`. |

## Scheduler and ingest

| Env var                                                                                                   | Effect                                                                                                                                                                                                                                                                                                                                                    |
|-----------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_ENGINE_GRAMMAR_MASK_THREADS`                                                                        | Grammar bitmask compute pool size (default `min(available_parallelism, 16)`, or `8` when parallelism is unknown). The pool engages from two grammar rows on; a single row computes inline.                                                                                                                                                                |
| `MACH_ENGINE_SIM_PREFIX_TAIL_DECODE`                                                                      | `1`: benchmarking only. A request whose prefix-cache hit covers every prompt token but the last starts as a decode row, as a landed import does, so one aggregated engine simulates a disaggregated decoder. See [Simulated disaggregated decode](benchmark.md#simulated-disaggregated-decode).                                                           |
| `MACH_ENGINE_SIM_KV_EXPORT_SINK`                                                                          | `1`: benchmarking only. A `--disagg-export` pipeline accepts exports with no decoder grant and settles each minted export at once, as the router's `ReleaseKvExport{no_import_sent}` would, so a prefill-only bed runs without a decoder. See [Simulated export sink](benchmark.md#simulated-export-sink).                                                |
| `MACH_OVERLAP_STATS_SECS`                                                                                 | Emit the overlap-loop counters every N seconds while serving (see [overlap scheduling](overlap-scheduling.md#observability)). Iteration-driven, not a wall-clock heartbeat: nothing is emitted while the loop is idle.                                                                                                                                    |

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

| Env var                                   | Effect                                                                                                                                                                                                                                                                                                                                                                                                                  |
|-------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_ENGINE_LOG_FILE`                    | Also write logs to this file (append; plain text, no ANSI). stderr logging and `RUST_LOG` filtering are unchanged; useful to persist long-run output such as the periodic overlap stats. Unwritable path → stderr-only with a startup warning.                                                                                                                                                                          |
| `MACH_LOG_FORMAT`                         | `json`: structured stderr lines carrying the active span's fields (`trace_id`, `span_id`, request id), so logs correlate in Datadog. Any other value keeps the human formatter. A pipeline stage process past the first tags its lines with `pp_stage` either way; see [instrumentation](instrumentation.md).                                                                                                           |
| `MACH_PHASE_METRICS`                      | Export `max_phase_*` host phase timers: `leaf` (or `1`) for 76 series per pod at most, `detail` for 264. Off when unset; see [metrics reference](metrics-reference.md#maxphase-host-phase-timers).                                                                                                                                                                                                                      |
| `MACH_CLAIM_PROBE`                        | Time the sub-steps of `sched.construct.claim` and log each one's calls, total and mean every 10 s at target `engine::claim_probe` (add `engine::claim_probe=info` to `RUST_LOG`). Probes nest: read the report as a tree. `dkv.*` probes time the dKV store's lock waits and connector calls per leaf. A PP stage logs its own probes, with `pp.tier.queue.*` and `pp.tier.serve.*` per tier call kind. Off when unset. |
| `MACH_STEP_LOG`                           | Write one JSON line per executed batch to this file: its start, its time, and each replica's rows, tokens and attention pairs. The [scheduler simulator](sched-sim.md#fit-the-step-times) fits its step times from it. Off when unset.                                                                                                                                                                                  |
| `MODULAR_MACH_ENABLE_KINETO`              | `1`: load the kineto kernel-capture plugin. Required for any kernel trace; `--kernel-trace-level` and the `x-mach-trace-level` header only arm a capture this enables. See [profiling](profiling.md).                                                                                                                                                                                                                   |
| `MODULAR_PROFILER_SHIM`                   | Path to `libmax_profiler_shim.so` when it is not beside `libmax` or already loaded in the process.                                                                                                                                                                                                                                                                                                                      |
| `MODULAR_MAX_DEBUG_PROFILING_OUTPUT_PATH` | Kernel trace output path (the same variable libkineto reads); default `/tmp/max-trace.json`. Must be a concrete file path.                                                                                                                                                                                                                                                                                              |

## dKV

| Env var                          | Effect                                                                                                                                                                                                 |
|----------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MODULAR_DKV_TENANT_ID`          | Tenant id for the dKV handshake. Required non-empty with `--dkv-endpoint`: unset, the server rejects the handshake and dKV stays off (logged).                                                         |
| `MODULAR_NIXL_TRANSFER_BACKEND`  | NIXL transport dKV must use: `libfabric` (EFA) or `ucx` (InfiniBand). Required with dKV, no default; the container image sets `libfabric`. See [dKV build support](build.md#dkv-build-support).        |

## Vision

| Env var                          | Effect                                                                                                                                                                                                                                                        |
|----------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_VISION_EMBEDDING_DUMP_DIR` | Write every freshly encoded vision item's rows to this directory as `<content_key>-<rows>rows.bf16` (raw `[rows, hidden]` bf16), for parity checks against a reference encoder. Cache hits are not rewritten; a failed write is logged and serving continues. |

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
`MACH_TEST_*` are used only by tests. Spec-overlap has no env gate — it follows
`--overlap` plus the spec helper MEFs; see
[overlap scheduling](overlap-scheduling.md).

## Sampler logit diagnostics

For parity diagnostics, `MACH_ARGMAX_LOGITS_FILE` records full-vocabulary
float32 logits from host argmax or the eager GPU-sampler path. Each binary
record contains `MLG1`, a uint32 vocabulary size, uint64 request ID, uint64
sequence length after this row's input tokens, and the float32 logits.
Use a unique output file for each run, with overlap and graph capture
disabled. This opt-in device-to-host copy affects latency and is for
correctness comparisons.

## Related docs

- [Troubleshooting](troubleshooting.md) — startup aborts, undefined symbols and
  version skew.
- [Instrumentation](instrumentation.md) — the metrics and spans these toggles
  feed.
- [GPU memory](gpu-memory.md) — the device memory budget variables.
- [Building and running](build.md) — the driver backend the build selects.
