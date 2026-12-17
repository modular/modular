# Mach engine instrumentation reference

All built-in observability hooks in the Mach engine: the Prometheus metrics
endpoint, distributed tracing, env-var toggles, the metrics they emit, NVTX
profiler scopes, programmatic snapshot accessors, and benchmark gates.

## Telemetry conventions

Use this section when adding instrumentation, writing metric or trace
queries, or comparing MAX and Mach. Maintain shared naming and reader rules
here; link to them from skills, agent charters, and engine docs.

The names below describe the target convention after cutover. Pre-cutover builds
can emit `mach.*` or `maxserve.*`; use the
[rollout guide](../../../utils/observability/README.md) for deployment phases,
historical reads, and rollback.

### Metric naming layers

Renaming an instrument does not change its units, bucket boundaries, labels,
or timing semantics. The shared `max.` instrument namespace does not identify
the engine. Use the name for the layer you are reading:

| Layer                      | MAX                                                | Mach                                                |
|----------------------------|----------------------------------------------------|-----------------------------------------------------|
| Instrument in code         | `max.batch.execution_time`                         | `max.batch.execution_time`                          |
| Prometheus family          | `max_batch_execution_time_milliseconds`            | `max_batch_execution_time_milliseconds`             |
| Datadog OpenMetrics family | `max_engine.max_batch_execution_time_milliseconds` | `mach_engine.max_batch_execution_time_milliseconds` |

Dots separate instrument groups. Underscores join words within a group or
measurement: `structured_output` and `grammar_rejections` in
`max.structured_output.grammar_rejections` are compound names, not additional
levels. Keep `max.batch.execution_time`, rather than `max.batch_execution_time`.

Our Prometheus exporters flatten dots to underscores and can append unit or
type suffixes. For example, MAX's counter
`max.structured_output.grammar_rejections` exports as
`max_structured_output_grammar_rejections_total`. Its Datadog OpenMetrics
counter series is `max_engine.max_structured_output_grammar_rejections.count`.
Do not construct a Datadog query by prepending a namespace to the complete
Prometheus name: counters and histograms can have `.count` or `.sum` series,
and unit suffixes can differ across exporters. Inspect `/metrics`, the
collector configuration, and Datadog's metric catalog for the deployed build.

The `max_engine.` and `mach_engine.` prefixes come from collector configuration,
not instrument namespaces. Separately collected frontend metrics retain
`orchestrator.`; other configured collectors can use `mammoth_engine.`. Preserve
those prefixes when migrating the inner metric name. A bare dotted OTel name can
appear through another ingestion pipeline, but do not assume it aliases the
OpenMetrics series.

Shared names do not guarantee equal populations, label values, or timing
semantics. Check the engine's metric definition before comparing values.

### Span names and attributes

Use dotted span groups such as `max.batch.construct`. Span names and attribute
keys retain their dotted spelling. Prometheus
flattening and Datadog metric collector prefixes do not apply to APM queries.
Mach's span rename is a separate cutover from its metric rename; MAX spans
such as `max.request` already use the shared prefix.

For exact span names, attribute meanings, and client versus engine request IDs,
read the [Mach tracing contract](tracing.md). A shared prefix
does not make a metric, span name, and attribute key interchangeable.

### Reader and comparison contracts

Benchmark JSON/CSV field names and backend identifiers are separate contracts
from telemetry names. Preserve result schemas and missing-metric checks when
renaming an instrument or adding a cross-engine reader. Keep compatible reads
for historical artifacts and use readers matched to pre-cutover builds.

Select aliases according to the reader's rollout contract. Do not count the same
samples twice, treat a missing series as zero, or average percentiles from
different populations. Use the
[history and mixed-fleet guidance](../../../utils/observability/README.md#history-mixed-fleets-and-rollback)
for snapshots, live counters, benchmark deltas, and cutover windows.

Keep `mach_engine.`, `max_engine.`, `mammoth_engine.`, and `orchestrator.`
collector prefixes. Keep guard-owned `mach.kv_guard.*`, `dkv.connector.*`,
`dkv_connector_*`, DCGM metrics, RPC method paths such as `modular.mach.v1`,
environment variables, CLI backend names, and tracing headers such as
`x-mach-trace-level`. These identify different contracts.

The Rust and Python exporters still differ on unit suffixes: the frontend
exports `max_tool_call_tools_per_request`, while MAX exports
`max_tool_call_tools_per_request_tools`. The migration preserves both.
Mach scheduled-work rates and MAX returned-output rates retain their distinct
meanings even when their namespace agrees.

The phased disconnect counter replaces Mach's untagged legacy duplicate.
Count the phase-labelled family once; do not add its old total to it.

### Metric definitions

For instrument-specific labels, populations, and semantics, consult the
[instrument catalog](metrics-reference.md) and the
[MAX metrics catalog](../../../max/docs/site/serve/metrics.mdx). The per-request
families have their own page: [per-request metrics](per-request-metrics.md).
Use the deployed build's scrape and collector configuration to verify a
query's exact name.

## Prometheus metrics endpoint

`engine-cli` serves per-request metrics in Prometheus text format over HTTP,
separate from the gRPC inference port. The endpoint is on by default; scrape it
with any Prometheus-compatible collector:

```sh
curl http://localhost:9090/metrics
```

The same port also serves the profile digest, a bounded ranked summary over the
instruments in the [metrics reference](metrics-reference.md), and the
request-scoped kernel-trace downloads. The full route list is in the
[endpoint reference](profiling.md#endpoint-reference).

| Route      | Returns                                                  |
|------------|----------------------------------------------------------|
| `/metrics` | Prometheus text exposition (cached, refreshed every 2s). |

`--metrics-address` sets the bind address (default `0.0.0.0:9090`); pass an
empty string to disable the endpoint. `GET /metrics` returns a cached snapshot
refreshed every 2s by a background task, not a synchronous gather on each
request — gathering + encoding the full registry can take on the order of
100ms+ under load, which would otherwise land on the scrape's connection-
handling task. The same port also serves the request-scoped kernel-trace
downloads (`GET /debug/profile/trace{s,/<id>}`). A non-`GET` method on a served
path returns `405`; any other path returns `404`.

`max benchmark --backend mach` scrapes the default port; see
[benchmark pitfalls](benchmark.md#measurement-pitfalls).

The endpoint installs the process-wide OpenTelemetry meter provider. When you
build the engine with the `otel` feature, the same provider also carries the
OTLP metric reader, so a Prometheus scrape and the OTLP push pipeline see the
same instruments (see [containers](containers.md) for the Datadog agent compose
stack). Per-request metrics carry a `model` attribute (the `--model-id`) so
fleet dashboards can slice by model.

A counter or gauge has no series until its first sample, and a missing series
reads as no data in Datadog, the same as a truncated scrape. So the scheduler
registers at zero, at startup, every series the KV safety guards and the
disaggregation phase 0 baseline read: `max.cache.extend_oom_count` for every
`reason` and `victim_kind`, `max.cache.kv_release` for every `path`,
`max.cache.kv_holds` for every `outcome`, `max.request.count`,
`max.request.finish_count` for every `reason`, `max.stream.termination_count`
for every `reason`, `max.request.cancelled_before_first_token` for every
`origin`, `max.cache.recompute_tokens` for every `kind`,
`max.cache.fault_injections`, `max.cache.kv_page_audit_pins` and
`max.cache.kv_page_audit_violations`, and every label of the per-replica and
stall series in the [metrics reference](metrics-reference.md) (the
`max.disagg.*` reservation series only on an engine whose `--disagg-role`
imports). The EPLB load collector registers `max.eplb.readings_dropped` for
every `reason` the same way when it starts, so that series exists exactly on
an engine that profiles expert load.

The metric-definition sections below moved to their own pages. Each heading
keeps its anchor and points to its new home.

### `max.request.*` (per-request metrics)

Moved to [per-request metrics](per-request-metrics.md).

### `max.stream.termination_count` (non-normal stream terminations)

Moved to the [metrics reference](metrics-reference.md).

### `max.grammar.*` (FormatSpec grammar enforcement)

Moved to the [metrics reference](metrics-reference.md).

### `max.scheduler.*` (scheduler-loop metrics)

Moved to the [metrics reference](metrics-reference.md).

### `max.batch.*` (per-batch metrics)

Moved to the [metrics reference](metrics-reference.md).

### Shared batch execution contract

Moved to the [metrics reference](metrics-reference.md).

### `max.phase.*` (host phase timers)

Moved to the [metrics reference](metrics-reference.md).

### `max.media.*` (media ingress and preprocess pool)

Moved to the [metrics reference](metrics-reference.md).

### `max.vision.*` (vision encoder metrics)

Moved to the [metrics reference](metrics-reference.md).

### `max.cache.*` (KV-cache and prefix-cache metrics)

Moved to the [metrics reference](metrics-reference.md).

### `max.kv.*` (unified KV pool metrics)

Moved to the [metrics reference](metrics-reference.md).

### `max.dkv.peer_writeback_*` (peer write-back)

Moved to the [metrics reference](metrics-reference.md).

### `dkv.connector.*` (external dKV cache-connector metrics)

Moved to the [metrics reference](metrics-reference.md).

### `mach.memory.*` (startup transient reserve)

Moved to the [metrics reference](metrics-reference.md).

### `max.graph_capture.*` (device graph capture / replay metrics)

Moved to the [metrics reference](metrics-reference.md).

### `max.eplb.*` (expert-parallel load balance)

Moved to the [metrics reference](metrics-reference.md).

### `max.disagg.*` (prefill/decode disaggregation)

Moved to the [metrics reference](metrics-reference.md).

### `max.pipeline.*` admission backlog

Moved to the [metrics reference](metrics-reference.md).

### `max.pipeline.prefill_*` (export prompt readiness)

Moved to the [metrics reference](metrics-reference.md).

### `max.pipeline.tier_*` (PP dKV tier rounds)

Moved to the [metrics reference](metrics-reference.md).

### `max.spec_decode.*` (speculative-decode acceptance metrics)

Moved to the [metrics reference](metrics-reference.md).

### Frontend tool-call observations

Moved to the [metrics reference](metrics-reference.md).

## Distributed tracing (`traceparent` propagation)

`engine-server` extracts a
[W3C Trace Context](https://www.w3.org/TR/trace-context/) trace-id from an
inbound gRPC `traceparent` metadata header — the mechanism Mammoth (the
orchestrator) uses to propagate its trace across the Mammoth-to-Mach hop for
disaggregated deployments. Validation follows the standard OTel propagator,
which rejects malformed, all-zero, over-length, non-hex, or uppercase-hex
trace-ids (parsing them as absent) rather than passing them through.

The engine stores a valid trace-id on the request's `RequestTracker`
(`record_trace_id()`, first-write-wins) and surfaces it in the
`generate: received` debug log line (`trace_id=...`), so you can correlate a
request by trace-id across Mach and Mammoth logs. On the `otel` build the
`max.generate` span also records it as a `trace_id` attribute (set by
`attach_remote_parent`), so the request is one end-to-end trace. The `max.*`
metric instruments do not carry a `trace_id` label — that would be unbounded
cardinality; join metrics to traces via the request/batch ids instead.

The `max.generate` span records accepted request geometry as span attributes:
`input_tokens`, `requested_max_new_tokens`, `effective_max_new_tokens`,
`max_seq_len`, and `clamped`. It also records the request's media composition:
`media_items`, `image_items`, and `video_items` (wire media-item counts — a
video counts once, not per sampled frame) and `vision_tokens` (total
placeholder tokens the media expands to, per sampled frame for videos); all
zeros for a text-only request. Terminal span attributes include
`output_tokens`, `ttft_ms`, `tpot_ms`, `finish_reason`, `cancelled`, and
`error_kind` when applicable.

Source: `engine-server/src/service.rs` (`trace_id_from_metadata()`,
`parse_w3c_trace_id()`) and `engine-telemetry/src/timing.rs`
(`RequestTracker::record_trace_id()` / `trace_id()`).

## Distributed tracing (OTLP spans)

Built with the `otel` feature, the engine emits OpenTelemetry spans and metrics
over OTLP, configured entirely through the standard env vars
(`OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`,
`OTEL_EXPORTER_OTLP_METRICS_ENDPOINT`, `OTEL_SERVICE_NAME`,
`OTEL_TRACES_SAMPLER*`, `OTEL_SDK_DISABLED`). OTLP exporters are initialized
only when an explicit endpoint env var is set and non-empty (and
`OTEL_SDK_DISABLED` is not `true`), so standalone runs without a collector do
not fall back to `http://localhost:4317` or log connection-refused errors. Both
the OTLP exporter and the `tracing-opentelemetry` layer (the layer that creates
and parents the spans) are behind the `otel` Cargo feature, which is not on by
default (Bazel's `engine-cli_bin` enables it). Without it, or when no traces
endpoint is configured, `attach_remote_parent` is a no-op, so a request's span
is not parented to the inbound `traceparent`. With the feature and a traces
endpoint set, sampling is parent-based, so the engine follows the orchestrator's
head-sampling decision carried in the inbound `traceparent`.

The spans, each with its kind, where it is opened, and its key attributes or
links:

- `max.generate` (internal, `engine-server`, per RPC): Parented to the
  inbound gRPC `traceparent`, so it is a child of the orchestrator's client span
  (one trace end to end). Attributes include `model`, `x_request_id`
  (the client `x-request-id`), `request_id` (the server's per-RPC counter), and
  `input_tokens`. `max.request.id` carries the client `x-request-id` when
  supplied; `max.request.engine_id` carries the numeric engine `RequestId`
  once admitted. `Generate` also records the geometry and media attributes
  above and, at stream end,
  `output_tokens`, `ttft_ms`, `tpot_ms`, `finish_reason`, `cancelled`, and
  `error_kind` when applicable; `GenerateImage` records none of these. Counts
  export as integers.
- `max.phase.queue`, `max.phase.prefill`, `max.phase.decode` (internal,
  `engine-telemetry` `RequestTracker`, per request): Children of
  `max.generate`, each ending as the next begins. Queue ends when the request
  is admitted for prefill, prefill ends at the first streamed token, and decode
  ends when the request finishes. No attributes.
- `max.batch.construct` (internal, `engine-sched`, per constructed batch):
  `max.batch.id`, `max.batch.size`, `max.batch.type`,
  `max.batch.creation_time_ms`; **span links** to the `max.generate` span of
  each member request (the request→batch join — batches are never parent spans).
  Volume-gated: emitted only when at least one member request's trace is
  sampled.
- `max.grammar.compile` (internal, `engine-sched` grammar cache, per compile):
  The off-thread (or blocking-drain) grammar compile, expensive enough to spike
  a constrained-decoding request's TTFT. `grammar_bytes` (the wire frame's
  length); the span duration is the compile time. Not parented to a request: the
  compiled template is a shared, cache-resident resource serving many requests.
  Fires once per cache miss.
- `max.spec.step` (internal, `engine-rt` spec executor, per spec step): The
  host window of one speculative-decode step (gemma MTP), parented (remotely) to
  `max.batch.construct` — the same batch join the kernel spans use, so the step
  lands in the batch's trace. `max.batch.id`, `max.batch.type`
  (`decode`/`prefill`). Volume-gated on the batch's kernel-trace opt-in
  (`ReadyBatch::sampled`), so it rides the same `--kernel-trace-level` /
  `x-mach-trace-level` switch as the kernel spans; untraced serving emits
  nothing.
- `max.spec.<phase>` (internal, `engine-rt` spec executor, per step phase): The
  four phases nested under `max.spec.step` — `max.spec.build_input`,
  `max.spec.execute`, `max.spec.parse_output`, `max.spec.teardown` — the OTLP
  counterpart of the `engine::spec_timing` log fields, so the host-side step
  breakdown renders as a flame-graph timeline in Datadog alongside the batch's
  kernels (subject to the same `sampled` gate).
- `max.batch.execute` (internal, `engine-telemetry` kernel-export, per batch):
  Level ≥ `batch`. Synthetic span covering the batch's real kernel window `[min
  start, max end]`, child of `max.batch.construct` (or a root for an orphan
  batch). *Encompasses* the aggregate/per-kernel children so Datadog renders the
  batch trace as a flame-graph **timeline** (the µs `batch_construct` marker is
  too short to contain the ms-scale forward pass, which otherwise forces a flat
  list). `max.batch.id`, `max.batch.type`, `max.kernel.count` (how many GPU
  activities the batch ran, exported or not), and `max.batch.busy_ns`: the time
  at least one GPU activity ran, overlaps counted once. A reader gets the
  batch's GPU time from it at `batch` and `op`, and for the passes
  `kernel-sampled` skips, without per-kernel spans.
- `kernel_agg:<op>` (internal, `engine-telemetry` kernel-export, per `(batch,
  op)`): Level `op` only. Backdated replay of a finished libkineto capture,
  nested under the batch span. `max.batch.id`, `max.batch.type`,
  `max.kernel.op`, `max.kernel.count`, `max.kernel.total_us`,
  `max.kernel.mean_us`, `max.kernel.max_us`.
- `<kernel name>` (internal, `engine-telemetry` kernel-export, per kernel
  launch): Levels `kernel-sampled` (1-in-N passes), `kernel`, `full` (capped by
  `--otlp-max-kernel-spans`). Nested under the enclosing `max.batch.execute`
  span, laid out by its real start time + duration.
  `max.kernel.{name,duration_us,grid,block,stream,device}`, `max.batch.id`; at
  `full` also `max.kernel.{registers_per_thread,occupancy_pct,shared_mem}`.
  `max.kernel.kind` is `kernel`, `memcpy` or `memset`;
  `max.kernel.launch_to_start_ns` is the host-launch-to-GPU-start delay, and
  only eagerly launched activities carry it.

Request-side latency attributes are written once at stream end (the
attribute-back pattern), so the token hot loop stays span-free (events only at
first token / done). Trace context is carried on the `RequestTracker`
(`trace_id`, `client_request_id`, and the `max.generate` span context), so it
crosses the service ↔ scheduler ↔ executor boundaries with no serialization.

Set `MACH_LOG_FORMAT=json` for a structured JSON log formatter that carries the
active span's fields — including the trace/span ids and request id on the
`max.generate` span — on every line emitted within a request's scope
(Datadog-correlatable as `dd.trace_id`). In a pipeline replica, every line a
stage process past the first logs through `tracing` carries its stage: a
`pp_stage` key first in JSON, a `pp_stage=N` prefix otherwise. So does the
stage's final `pipeline failed:` line. Output that bypasses `tracing`, such as
a panic message or a native library's own lines, does not. The coordinator's
lines, stage 0's included, carry none.

The kernel-export spans above are off by default. `--kernel-trace-level`
(`off`/`batch`/`op`/`kernel-sampled`/`kernel`/`full`, default `off`) sets the
global default detail: `off` emits nothing, `batch` the `max.batch.execute`
execute-window bar (one span per batch, carrying its GPU time), `op` the
`kernel_agg:<op>` count and total/mean/max µs aggregates (~10–40 spans per
batch), `kernel-sampled` per-kernel spans for 1-in-N forward passes
(`--kernel-sample-stride`, default 8; the other batches get just the bar,
~10²–10³ spans per sampled batch), `kernel` per-kernel spans for every pass (no
aggregates, ~10²–10³), and `full` adds `registers_per_thread` /
`occupancy_pct` / `shared_mem` at the same volume. `--otlp-max-kernel-spans`
(default 200000) caps per-kernel volume. Per request, `x-mach-trace-level` /
`x-mach-trace` gRPC metadata override the level and **auto-arm** the capture
for that request's lifetime (honored when `--kernel-trace-headers` is true, the
default; a batch exports at the max level of its members). OTLP export needs the
`otel` feature + a reachable `OTEL_EXPORTER_OTLP_ENDPOINT`; the capture is read
from `MODULAR_MAX_DEBUG_PROFILING_OUTPUT_PATH` (a concrete file path) and
requires `MODULAR_MACH_ENABLE_KINETO=1` to actually record. Batch-context
stashing is gated on an armed capture, so it costs nothing during normal
serving.

Each capture also writes per-request, request-scoped Chrome-trace files served
from the metrics port: `GET /debug/profile/traces` lists the retained request
ids; `GET /debug/profile/trace/<x-request-id>` downloads the trace filtered to
that request's batches (open in Perfetto).

## Env-var toggles

The following environment variables control speculative-decode logging, spec
opt-ins, and test-only paths.

- `MACH_ENGINE_SPEC_STATS=1`: At shutdown, log one `engine::spec_stats` line
  with cumulative spec-decode counters (only if any decode batch ran). Read in
  `engine-rt/src/executor.rs` (`shutdown()`).
- `MACH_ENGINE_SPEC_TIMING=1`: Per spec step, log one `engine::spec_timing` line
  with the host/GPU time breakdown. High volume (one line per step). Read in
  `engine-rt/src/gemma_mtp_spec_step_executor.rs`.
- `MACH_ENGINE_SPEC_METRICS_INTERVAL_SECS=<f>`: While serving, a dedicated
  `engine:spec-metrics` thread logs the spec snapshot every `<f>` seconds (skips
  when no decode batches yet). Disabled when unset / `<= 0`. Read in
  `engine-driver/src/lib.rs` (`start_spec_metrics_logger()`).
- `MACH_ENGINE_SPEC_ALLOW_IN_FLIGHT=1`: Opt in to running speculative decode
  with in-flight batching enabled, relaxing the startup
  `SpecCompatibilityError::InFlightBatchingEnabled` guard. Default off (guard
  rejects the combination). Safe because re-draft recovery (DISTINF-118) gives
  stateless decode rows placeholder drafts. Read in `engine-core/src/config.rs`
  (`spec_allow_in_flight_from_env()`).
- `MACH_TEST_MEF_PATH`, `MACH_TEST_WEIGHTS_PATH`: Point GPU integration tests at
  a real MEF + weights. Test harness only, not a runtime metric.

`MACH_ENGINE_SPEC_METRICS_INTERVAL_SECS` parses a number. The other
`MACH_ENGINE_SPEC_*` gates —
`STATS`, `TIMING`, `ALLOW_IN_FLIGHT` — are presence-checked
(`var_os(..).is_some()`): setting one to `0` or the empty string still enables
it, and only unsetting it turns it off.

Non-greedy spec sampling has no env gate: it is refused outright with
`SpecCompatibilityError::NonGreedySamplingUnsupported`.

## Metric streams (tracing targets)

These `tracing` targets emit human-readable summary lines rather than
OpenTelemetry instruments, gated by the env-var toggles above.

### `engine::spec_stats` (shutdown summary, `MACH_ENGINE_SPEC_STATS`)

Cumulative over the whole run:

| Field                              | Meaning                                                                                             |
|------------------------------------|-----------------------------------------------------------------------------------------------------|
| `decode_batches`                   | Decode-containing batches seen while spec enabled (engagement denominator; includes mixed batches). |
| `attempted_batches`                | Verify steps attempted.                                                                             |
| `committed_batches`                | Spec steps that validated and committed.                                                            |
| `fallback_batches`                 | `attempted - committed`: failed overlapped launches and retires. A failed sync step is fatal.       |
| `committed_rows`                   | Every sequence-row of committed steps, including an overlap row whose request already ended.        |
| `accepted_draft_tokens`            | Sum of `num_accepted` across committed rows.                                                        |
| `mixed_verify_batches`             | Committed mixed verify steps. Their prompt rows are not in the row counts.                          |
| `avg_accepted_len`                 | `accepted_draft_tokens / committed_rows` (of K).                                                    |
| `engagement_rate`                  | `attempted_batches / decode_batches`.                                                               |

[`max.spec_decode.eligibility_count`](metrics-reference.md#maxspec_decode-speculative-decode-acceptance-metrics)
names why a decode batch ran a context step instead of verifying.

### `engine::spec_timing` (per-step breakdown, `MACH_ENGINE_SPEC_TIMING`)

One line per spec step. `kind` is `"decode"` or `"prefill"` (prefill leaves the
decode-only split fields at 0):

| Field                               | Meaning                                                                                          |
|-------------------------------------|--------------------------------------------------------------------------------------------------|
| `kind`, `batch_size`, `draft_width` | Step shape.                                                                                      |
| `build_input_ms`                    | Build the fused-graph input map (staging, the send + wiring).                                    |
| `max_execute_ms`                    | `execute_model_with()` (enqueue + part of GPU).                                                  |
| `parse_output_ms`                   | Total output parse (= `sync_wait` + `copies`).                                                   |
| `sync_wait_ms`                      | First D2H copy — **blocks on graph completion, so this is GPU wait, not removable host work**.   |
| `copies_ms`                         | The remaining two output D2H copies (host work).                                                 |
| `teardown_ms`                       | Freeing per-step GPU tensors + maps (removable host work).                                       |
| `gap_ms`                            | Host time **outside** the step, between consecutive steps (scheduler advance + batch construct). |
| `total_ms`                          | In-step total (`build + max_execute + parse + teardown`).                                        |

Measured baseline (ShareGPT c16, 2026-06-11, n=1074 decode steps): `sync_wait`
11.6, `max_execute` 5.8, `gap` 3.4, `teardown` 0.7, `build_input` 0.1,
`copies` 0.05, `total` 18.2. Takeaway: the step is GPU-bound; the only
material removable host costs are `gap` (overlap/scheduler-lock) and
`teardown` (persistent input map).

### `engine::kv_preempt` (reactive KV-pressure preemption, always on)

One `info`-level line each time the KV grow loop preempts a sequence because KV
pages ran out (and when admission waits on the reserve or the pool). Unlike the
summaries above it has no env toggle — it fires on the event, and only under
real KV pressure, so it stays quiet on a healthy run.

| Field                   | Meaning                                                                                                                                                                                                                                                                                                                                                                                                             |
|-------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `request_id`            | The extending sequence that hit KV OOM.                                                                                                                                                                                                                                                                                                                                                                             |
| `victim_id`             | The preempted sequence (`extend_oom_victim` only; absent when the extender recycles itself).                                                                                                                                                                                                                                                                                                                        |
| `needed_pages`          | Pages the extend required.                                                                                                                                                                                                                                                                                                                                                                                          |
| `reason`                | `extend_oom_self` (the sole request is stuck after the pins and leases drained, or it is itself the youngest, so it preempts itself), `extend_oom_victim` (preempted the youngest seated request other than the head), `extend_oom_fatal` (bounded self-preempts exhausted; the request fails), or `claim_recycle` (admission did not fit or would eat the decode reserve; the request waits in the prefill queue). |
| `decision`              | `victim` or `self` (the fatal line too). Absent on `claim_recycle` lines.                                                                                                                                                                                                                                                                                                                                           |
| `x_request_id`          | The `x-request-id` of the row the line is about: the victim or the extender. Empty when the request carried none.                                                                                                                                                                                                                                                                                                   |
| `replica`               | That row's data-parallel replica.                                                                                                                                                                                                                                                                                                                                                                                   |
| `extender_replica`      | The extending sequence's replica, on `victim` lines only. It always equals `replica`: each replica's pool takes victims only from its own rows.                                                                                                                                                                                                                                                                     |
| `extender_x_request_id` | The extending sequence's `x-request-id`, on `victim` lines only.                                                                                                                                                                                                                                                                                                                                                    |
| `victim_kind`           | That row's kind, as on `max.cache.extend_oom_count`.                                                                                                                                                                                                                                                                                                                                                                |
| `recompute_tokens`      | Prompt plus generated tokens the row re-prefills; 0 when it is failed. Extend-OOM lines only.                                                                                                                                                                                                                                                                                                                       |

Each line above is also counted by
`max.cache.extend_oom_count` under the same `reason` label — prefer the metric
for rates and alerting, since kubelet rotates these logs within minutes at
production volume. The log still carries the per-event `request_id` /
`victim_id` / `needed_pages` detail the counter cannot.

### `engine::kv_reserve` (decoder reservation refusals, always on)

An `info`-level line for import reservations a decoder refuses, beside the
`max.disagg.reservation_outcome` count, at most one a second per outcome: a
waiting router re-asks a full decoder several times a second per request, and
the counter already counts every refusal. A grant logs nothing.

| Field                                  | Meaning                                                                                            |
|----------------------------------------|----------------------------------------------------------------------------------------------------|
| `request_id`                           | The reservation's request id (absent on the RPC's geometry refusals, which precede the id).        |
| `outcome`                              | The refusal's `reservation_outcome` label.                                                         |
| `prompt_tokens`, `max_new_tokens`      | The ask.                                                                                           |
| `seats_per_replica`, `busy_seats`      | Decode seats per data-parallel replica and how many each holds, imports included.                  |
| `free_pages`                           | Per replica, the little pages each leaf could still take (`replica_budget_pages` with no reserve). |
| `live_reservations`, `retained_proofs` | Grants outstanding, and expired grants whose proofs the decoder retains.                           |
| `suppressed`                           | Refusals with this outcome since its previous line, counted but not logged.                        |

A full control queue logs `request_id`, `outcome`, `control` (`reserve` or
`consume`) and `suppressed` only, from outside the scheduler thread, at most
one line a second per control. A refusal from the published seats (see
[decoder reservations](disaggregation.md#decoder-reservations)) logs
`outcome`, `busy`, `seats` and `suppressed`, at most one line a second. The
geometry refusals log `outcome`, `prompt_tokens` and the status message,
every time.

## Phase vocabulary and profiler scopes

Moved to [phase vocabulary](phase-vocabulary.md).

## Programmatic accessors

The following table lists the Rust APIs for reading metrics in-process, without
going through the Prometheus endpoint.

| API                                                              | Returns                                                                                          |
|------------------------------------------------------------------|--------------------------------------------------------------------------------------------------|
| `Engine::spec_metrics_snapshot() -> Option<SpecMetricsSnapshot>` | Live spec counters (same fields as `spec_stats`) for in-process readers / the benchmark harness. |
| `Engine::graph_captured_count() -> usize`                        | Number of CUDA graphs captured during warmup.                                                    |
| `Executor::spec_metrics() -> &SpecMetrics`                       | Raw counters on the executor.                                                                    |

## Benchmark gates (`engine-benchmark`)

Turn observability into pass/fail so a regression fails the run:

| Flag                                         | Fails the run when                                                                          |
|----------------------------------------------|---------------------------------------------------------------------------------------------|
| `--max-spec-fallback-rate <f>` (default 0.0) | Observed spec fallback rate exceeds `<f>`.                                                  |
| `--min-spec-engagement-rate <f>`             | Engagement rate falls below `<f>`.                                                          |
| `--min-spec-avg-accepted-len <f>`            | Average accepted draft length falls below `<f>`.                                            |
| `--parity-reference-result <baseline.json>`  | Any generated token differs from the baseline JSON (greedy parity; requires temperature 0). |

The benchmark also writes `spec_metrics` into its `--result-file` JSON
(snapshot fields plus `fallback_rate`, `engagement_rate`), and per-request
`generated_tokens` for the parity gate.

## Quick recipes

```bash
# Acceptance + engagement summary at shutdown:
MACH_ENGINE_SPEC_STATS=1 engine-benchmark ... --spec ...

# Per-step host/GPU breakdown (verbose; aggregate offline):
MACH_ENGINE_SPEC_TIMING=1 engine-benchmark ... 2>&1 \
  | sed 's/\x1b\[[0-9;]*m//g' \
  | grep 'kind="decode"' \
  | grep -oE '[a-z_]+_ms=[0-9.]+' \
  | awk -F= '
      { s[$1] += $2; n[$1]++ }
      END {
        for (k in s) {
          printf "%-16s %7.3f ms\n", k, s[k] / n[k]
        }
      }
    ' \
  | sort

# Continuous engagement during a long serving run:
MACH_ENGINE_SPEC_METRICS_INTERVAL_SECS=10 engine-cli serve ...

# Scrape the scheduler/batch/cache metrics while serving:
curl -s http://localhost:9090/metrics | grep -E 'max_(scheduler|batch|cache)_'

# Send a request carrying a W3C traceparent header (exercises distributed
# tracing above). The "generate: received" line logs at debug level, which
# is below engine-cli's default "info" filter, so start it with:
#   RUST_LOG=debug ./bazelw run --config=release //max/mach:run -- release ...
# then watch its stderr for the matching trace_id:
grpcurl -plaintext \
  -H 'traceparent: 00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01' \
  -proto crates/engine-proto/proto/modular/mach/v1/inference.proto \
  -d '{"token_ids":[1,2,3],"max_new_tokens":16}' \
  localhost:50051 modular.mach.v1.InferenceEngine/Generate
```

> [!NOTE]
> `spec_timing` lines carry ANSI color codes from the tracing formatter; strip
> them (`sed 's/\x1b\[[0-9;]*m//g'`) before field-extracting with awk/grep.

## Encoder video metrics

The encoder's `/metrics` endpoint publishes these video resources:

- `mach_encoder_max_inflight_video_decodes`: configured clip decode limit.
- `mach_encoder_inflight_video_decodes`: clips holding a decode permit,
  including their queued tower jobs.
- `mach_encoder_video_items_total`: video items ensured; a cache hit counts
  and takes no decode permit.
- `mach_encoder_video_parts_total`: video parts answered by `ensure_ready`,
  separate from request items.

Cache hits count in part outcomes too.

## Related docs

- [Metrics reference](metrics-reference.md) — the metric families: labels,
  units, and what each instrument counts.
- [Per-request metrics](per-request-metrics.md) — how the per-request
  families are computed.
- [Phase vocabulary](phase-vocabulary.md) — the profiler's phase ids and
  scopes.
- [Diagnostics](diagnostics.md) — the opt-in env vars behind each surface.
- [Tracing](tracing.md) — the request-span path and the raw capture planes.
- [Profiling](profiling.md) — the digest that ranks what these metrics show.
- [Benchmarking](benchmark.md) — headline numbers and how to reproduce them.
