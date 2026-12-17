# Mach engine metrics reference

The metric families the Mach engine exports, one section per family: what
each instrument counts, the labels it carries, its Prometheus name, and the
caveats that decide how to read it. Read this page when you need the
definition of a series. The per-request family's semantics live on
[per-request metrics](per-request-metrics.md), and the profiler's phase ids
on [phase vocabulary](phase-vocabulary.md).

## `max.request.*` (per-request metrics)

The per-request family has its own page:
[per-request metrics](per-request-metrics.md).

## `max.stream.termination_count` (non-normal stream terminations)

Counter, tagged `reason`. Fires once per request that ends for a reason other
than normal completion (DISTINF-200):

| `reason` value               | Meaning                                                                                                                      |
|------------------------------|------------------------------------------------------------------------------------------------------------------------------|
| `backpressure`               | The per-request response ring filled because the consumer drained too slowly.                                                |
| `closed`                     | The consumer (client) was already gone when the engine tried to push a token.                                                |
| `cancelled`                  | The engine cancelled the request — client disconnect or an output-cap close — which may happen before it delivers any token. |
| `numerical`                  | The sampler produced nothing streamable for a row: no usable token, or an id outside the vocabulary. See below.              |
| `grammar_enforcement_failed` | A grammar matcher rejected a committed token, or no mask could be produced for an enforcing row. See `max.grammar.*` below.  |
| `kv_admission_exhausted`     | The extend bound failed a row that kept losing its KV to extend-OOM preemption.                                              |
| `kv_recompute_deadline`      | A preempted row waited past its recompute deadline.                                                                          |

Each `reason` is a property of the `StreamError` that ended the request
(`StreamError::termination_reason`), so the log line, the counter and the error
the client sees cannot disagree. The two `kv_*` reasons are the exception: both
end the stream with `KvAdmissionExhausted`, whose own reason is `closed`, so the
failing site passes its reason explicitly.

Prometheus name: `max_stream_termination_count_total{reason="..."}`. Source:
`engine-telemetry/src/metrics.rs`
(`RequestMetrics::record_stream_termination()`), counted alongside the
scheduler-local mirror in `engine-sched/src/terminations.rs`.

`numerical` always indicates a defect upstream of the sampler, never a client
error, so the client's retry will not help. Any non-zero rate is worth chasing:
see [troubleshooting](troubleshooting.md) for the causes and where to look.

## `max.grammar.*` (FormatSpec grammar enforcement)

The counters are recorded by the scheduler for constrained requests only:
grammar-free traffic touches none of them. The three gauges are sampled every
engine-loop iteration whenever a grammar backend is loaded. They cover the
grammar cache only: a grammar a request already holds, such as a claimed
over-budget compile or a fork of an evicted template, is in neither
`cache_*` gauge. `max.spec_decode.enforcing_rows_pct` (below) is the per-batch
companion view.

| Instrument (OTel)                       | Prometheus name                               | Type      | Meaning                                                                                                                                                          |
|-----------------------------------------|-----------------------------------------------|-----------|------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `max.grammar.request_count`             | `max_grammar_request_count_total`             | counter   | Every request that arrived carrying a grammar, tagged `outcome`. The values partition such requests.                                                             |
| `max.grammar.masked_rows_count`         | `max_grammar_masked_rows_count_total`         | counter   | Rows a grammar mask was installed on.                                                                                                                            |
| `max.grammar.enforcement_failure_count` | `max_grammar_enforcement_failure_count_total` | counter   | Enforcement failures, tagged `stage` and `position`.                                                                                                             |
| `max.grammar.compile_failure_count`     | `max_grammar_compile_failure_count_total`     | counter   | Requests whose grammar never became enforceable, tagged `class`.                                                                                                 |
| `max.grammar.cache_size`                | `max_grammar_cache_size_bytes`                | gauge     | Compiled-grammar bytes the cache holds, tagged `kind`: `template` (bounded by `--grammar-cache-max-bytes`) or `handoff` (over-budget compiles awaiting a claim). |
| `max.grammar.cache_entries`             | `max_grammar_cache_entries`                   | gauge     | Compiled grammars the cache holds, tagged `kind` as above.                                                                                                       |
| `max.grammar.compile_queue`             | `max_grammar_compile_queue`                   | gauge     | Grammar compiles, tagged `state`: `in_flight` on a worker, `pending` waiting for one.                                                                            |
| `max.grammar.mask_fill_duration` (ms)   | `max_grammar_mask_fill_duration_milliseconds` | histogram | One mask fill, tagged `position` and `grammar_size`. The step waits on the slowest row, so read the tail.                                                        |
| `max.grammar.spec_walk_duration` (ms)   | `max_grammar_spec_walk_duration_milliseconds` | histogram | One row's speculative window walk, from its fork to its last landed fill, tagged `grammar_size` and `walk`. Once per grammar row per spec step.                  |
| `max.grammar.cache_eviction_count`      | `max_grammar_cache_eviction_count_total`      | counter   | Templates the cache evicted, tagged `reason`: `entries` (the 128-entry cap) or `bytes` (`--grammar-cache-max-bytes`).                                            |
| `max.grammar.cache_recompile_count`     | `max_grammar_cache_recompile_count_total`     | counter   | Compiles of a grammar the cache had held as a template and evicted.                                                                                              |

The mask timing histograms locate the `sched.construct.grammar_mask` tail:

| Attribute      | Values                                                                 | On                                 |
|----------------|------------------------------------------------------------------------|------------------------------------|
| `position`     | `first` (position 0, the live state), `window` (a draft position)      | `mask_fill_duration`               |
| `grammar_size` | `lt_16mib`, `lt_64mib`, `lt_256mib`, `lt_1gib`, `ge_1gib`, `unknown`   | both                               |
| `walk`         | `inline` (fills back to back), `split` (each fill on the mask pool)    | `spec_walk_duration`               |

`grammar_size` buckets the compiled grammar's size as the backend reports it
(`unknown` when it cannot tell), read once when the request's constraint is
created. It is the bounded stand-in for the grammar: `grammar_id` would be an
unbounded label. An enforcing row records its `first` fill in the apply pass,
and its spec walk records the `window` fills (plus `first` when the apply pass
did not fill this step's live state) and one walk duration. A walk outlasts its
fills by its fork and draft feeds, and a split walk's fills overlap, so compare
walk and fill tails rather than sums.

Both histograms are always exported, not gated by `MACH_PHASE_METRICS`: at most
12 attribute combinations each, 17 buckets apiece, per pod.

`cache_eviction_count` and `cache_recompile_count` say whether the cache is
thrashing. A recompile is counted when a grammar compiles again after the cache
held it as a template; the cache remembers the last 1024 grammars it held, so a
grammar evicted and asked for again much later is not counted.

Start with `request_count`. Summing it over `outcome` is how much of the
traffic is constrained at all, which is the question a dashboard of zeros
cannot otherwise answer: no errors and no traffic look identical.

| `outcome`            | Meaning                                                                                                                                                                                                                                                                                |
|----------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `satisfied`          | Finished with the matcher in an accepting state — the output is a complete document under its grammar.                                                                                                                                                                                 |
| `unsatisfied`        | Finished (stop token or output cap) mid-document. A structurally truncated result, not an engine failure; a rising rate usually means `max_tokens` is too low for the schema.                                                                                                          |
| `never_enforced`     | Finished without enforcement ever starting: the gate's trigger token never appeared, so the model answered free-form. Expected for auto tool choice when no tool is called.                                                                                                            |
| `rejected`           | The grammar never compiled, so the request never ran. Broken out by `compile_failure_count`.                                                                                                                                                                                           |
| `enforcement_failed` | Enforcement failed mid-generation. Broken out by `enforcement_failure_count`.                                                                                                                                                                                                          |
| `aborted`            | No satisfaction verdict is available: the client cancelled, the model declares no EOS to probe against, or the backend faulted in the probe. Preemption is no longer one of these — a grammar row recomputes and keeps its matcher, so a resumed request still reports a real verdict. |

`masked_rows_count` is the positive evidence that enforcement is doing work: a
grammar that compiles but masks nothing constrains nothing, and no failure
counter can tell that apart from a healthy deployment. Mask *density* (how many
tokens a mask forbids) is deliberately not measured — that is a popcount over
the vocabulary per row per step, on the scheduler's critical path.

`enforcement_failure_count` carries two labels:

| `stage`             | Meaning                                                                                                                                                        |
|---------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `mask_compute`      | The matcher could not produce a mask for an enforcing row (matcher error, or a dead state allowing no token).                                                  |
| `unmasked_dispatch` | An enforcing row reached dispatch with no mask — the one place enforcement could fail open. Always an engine defect.                                           |
| `token_rejected`    | The matcher rejected a token the model had already committed. The host-side fail-closed backstop firing.                                                       |
| `constraint_create` | A compiled grammar could not be turned into a per-request constraint: no grammar vocabulary loaded, or the template was evicted between admission and prefill. |

| `position`    | Meaning                                                                                                                                 |
|---------------|-----------------------------------------------------------------------------------------------------------------------------------------|
| `eager`       | Position 0 of the committed window, masked from the live matcher state.                                                                 |
| `speculative` | Position `i > 0` of a multi-token window, masked from a fork walked along the drafts. Implicates the speculative path, not the grammar. |
| `none`        | Not tied to a window position (`mask_compute`, `unmasked_dispatch`).                                                                    |

`position` is the label that separates "the schema is wrong" from "our
speculative path broke masking," and it exists because Mach applies the mask
itself, per position. Any non-zero `position="speculative"` is a bug in the
speculative masking path, not a client problem.

| `class`        | Meaning                                                                                                                          |
|----------------|----------------------------------------------------------------------------------------------------------------------------------|
| `uncompilable` | The grammar compiler refused the schema. Client error; the log line carries the compiler's own message.                          |
| `too_large`    | The serialized payload exceeded the engine's wire bound. Client error.                                                           |
| `protocol`     | A host/engine disagreement about the wire: malformed frame, unknown schema version, or an unimplemented form. A deployment skew. |
| `internal`     | The backend faulted while compiling. An engine defect.                                                                           |
| `timeout`      | The compile did not land within `grammar_park_timeout_secs`. Server-side exhaustion, not a bad grammar.                          |

Logs: the engine emits one `info` line per constrained request that reached the
engine — `grammar request finished` with `request_id`, `outcome`,
`masked_steps`, and `grammar_id` (an FNV-1a of the wire frame). A request whose
grammar never compiled is the exception: it is rejected off the prefill queue
and reports through the `rejecting queued request` warning instead, which
carries the same `grammar_id`. That id names the schema across both lines
without the schema text in either. Both are per request, not per decode step.
An enforcement failure mid-generation adds a third line, `grammar enforcement
failed` (warn), carrying `stage`, `position` and the same `grammar_id` beside
the `terminating request:` warning that ends the request.

A step whose slowest grammar row takes 10 ms or more, over its whole walk or in
any one fill, logs `slow grammar mask` (warn) for that row, at most once a
second for the apply pass and once for the spec walk:

| Field                                                | Meaning                                                                                |
|------------------------------------------------------|----------------------------------------------------------------------------------------|
| `request_id`, `grammar_id`                           | The row's request and its grammar, joinable to the lines above.                        |
| `grammar_bytes`                                      | The compiled grammar's size as the backend reports it; `0` when it cannot tell.        |
| `gate`                                               | `immediate` (enforced from the first token) or `triggered` (a tool call's trigger).    |
| `pass`                                               | `live` (the apply pass's position-0 fill), or the walk's `inline` or `split`.          |
| `total_ms`                                           | The row's whole share, start to last landed fill.                                      |
| `fork_ms`, `feed_ms`, `fill_ms`                      | Session forks, feeding drafts (correction included), and every fill summed.            |
| `slowest_fill_ms`, `slowest_position`, `fills`       | The slowest single fill, its window position, and how many fills the row took.         |
| `suppressed`                                         | Slow rows of this pass the throttle held back since its last line.                     |

`masked_steps` is how many steps that request had a mask installed on, summed
across a preemption: a grammar row recomputes and keeps the constraint, so the
count is the request's whole life rather than its last admission. Zero means the
constraint bound nothing, which covers more than an inert grammar — a row that
left the batch before its mask was applied never accumulates one.

Source: `engine-telemetry/src/metrics.rs` (`GrammarMetrics`), counted alongside
the scheduler-local mirror in `engine-sched/src/grammar_counters.rs`.

## `max.scheduler.*` (scheduler-loop metrics)

Sampled once per scheduler iteration (the gauge and up/down counter) or once
per constructed batch (the histogram), from `engine-sched`'s `Requests` /
`scheduler.rs`.

| Instrument (OTel)                    | Prometheus name                          | Type            | Meaning                                                                                                                                                                                   |
|--------------------------------------|------------------------------------------|-----------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `max.scheduler.num_requests_queued`  | `max_scheduler_num_requests_queued`      | gauge           | Requests admitted but not yet activated into a running batch: the prefill (CE) queue plus imports waiting on their KV.                                                                    |
| `max.scheduler.num_requests_running` | `max_scheduler_num_requests_running`     | up/down counter | Requests activated into a running batch (prefilling or decoding), excluding the queued backlog. Exposed as a plain gauge (no `_total` suffix) because up/down counters are non-monotonic. |
| `max.scheduler.batch_pending_reqs`   | `max_scheduler_batch_pending_reqs`       | histogram       | Queued backlog sampled once per constructed batch — a tail view of the queued gauge — tagged `batch_type=prefill\|decode\|mixed`.                                                         |
| `max.scheduler.decode_stall_steps`   | `max_scheduler_decode_stall_steps_total` | counter         | Prefill-only steps while decode rows were runnable, labels `cause` and `paired`. See below.                                                                                               |
| `max.scheduler.admission_held`       | `max_scheduler_admission_held`           | gauge           | Queued rows a tick did not admit, labels `reason` and `replica`. See below.                                                                                                               |

- `decode_stall_steps`: one per constructed prefill-only step that left decode
  rows waiting, under the first `cause` among the prefill rows it launched in
  the order `recompute` (a preempted request rebuilding its KV),
  `import_fallback` (an import computing its prompt locally), `served_whole` (a
  whole request on an import-role engine), `other`. `paired` is `true` when
  those rows span two or more data-parallel replicas. A mixed step is not a
  stall. As a share of steps, divide by the count of `batch_pending_reqs`,
  which samples once per constructed batch.
- `admission_held`: per data-parallel `replica`, the rows the policy picked
  that the claim round did not admit this tick, by the first gate that held
  them (`reason`): `budget` (the row's demand, or a seated row's next chunk,
  does not fit beside the running rows' decode reserve), `fresh_waiter` (an
  earlier row on the replica did not fit, so strict head-of-line holds the
  rest), `extend_oom_blockers` (a blocked head's admission barrier is up,
  design 3.13 rule 2), `replica_closed` (a recompute wait closed the replica;
  `incremental` mode only). The unified pool has no pending-import gate, so
  `pending_import` stays zero. Set at every snapshot.

Source: `engine-telemetry/src/metrics.rs` (`SchedulerMetrics`), recorded from
`engine-sched/src/scheduler/kv_observability.rs`.

## `max.batch.*` (per-batch metrics)

Describe the shape and cost of one forward pass, as distinct from the
scheduler's aggregate queue state above. Construction-time fields come from
`construct_batch()`; execution time and work rates come from the driver.
See the [shared batch execution contract](#shared-batch-execution-contract)
for timing semantics and migration.

| Instrument (OTel)                            | Prometheus name                              | Type      | Meaning                                                                                                           |
|----------------------------------------------|----------------------------------------------|-----------|-------------------------------------------------------------------------------------------------------------------|
| `max.batch.size`                             | `max_batch_size`                             | histogram | Rows (sequences) per constructed batch, tagged `batch_type`.                                                      |
| `max.batch.input_tokens`                     | `max_batch_input_tokens`                     | histogram | Active prompt/prefill tokens processed per batch.                                                                 |
| `max.batch.context_tokens`                   | `max_batch_context_tokens`                   | histogram | Accumulated KV-cache context tokens already resident across the batch's sequences.                                |
| `max.batch.execution_time` (ms)              | `max_batch_execution_time_milliseconds`      | histogram | Host executor service time per batch, tagged `batch_type`.                                                        |
| `max.batch.creation_time` (ms)               | `max_batch_creation_time_milliseconds`       | histogram | Scheduler time to build a batch (`construct_batch()`).                                                            |
| `max.batch.generation_throughput` (tokens/s) | `max_batch_generation_throughput_per_second` | histogram | Per-batch decode rate (decode tokens / that batch's service time); emitted only for batches with decode tokens.   |
| `max.batch.prompt_throughput` (tokens/s)     | `max_batch_prompt_throughput_per_second`     | histogram | Per-batch prefill rate (prompt tokens / that batch's service time); emitted only for batches with prefill tokens. |
| `max.batch.executed_prefill_tokens`          | `max_batch_executed_prefill_tokens_total`    | counter   | Prefill tokens executed, cumulative, tagged `batch_type`.                                                         |
| `max.batch.executed_decode_tokens`           | `max_batch_executed_decode_tokens_total`     | counter   | Decode tokens executed, cumulative, tagged `batch_type`.                                                          |
| `max.batch.executed_time` (ms)               | `max_batch_executed_time_milliseconds_total` | counter   | Executor service time, cumulative ms, tagged `batch_type`. Throughput denominator.                                |
| `max.batch.terminated_reqs`                  | `max_batch_terminated_reqs`                  | histogram | Requests finishing (EOS / length / grammar failure) in a batch's advance step, recorded per batch including zero. |

Source: `engine-telemetry/src/metrics.rs` (`BatchMetrics`).

## Shared batch execution contract

MAX and Mach use the same executor service interval, defined by the
[canonical timing definition](../../../max/docs/site/serve/metrics.mdx#batch-scheduler),
including completion-observation delays under overlap. Mach records it only as
`max.batch.execution_time` (`max_batch_execution_time_milliseconds`), retaining
`prefill` / `decode` / `mixed` labels from the completed batch. MAX retains
`max.batch_execution_time` and its existing `CE` / `TG` labels.

Metric names and labels are not migrated here. Sharing a name requires agreement
on a batch composition convention that preserves mixed batches (MAX-938). The
benchmark harness continues to read each engine's existing execution-time
family.

The throughput numerators remain distinct. MAX's
`max.batch_prompt_throughput` divides all active input tokens, including
decode rows in a mixed batch, by this interval. Its
`max.batch_generation_throughput` divides pipeline-returned output tokens
before scheduler filtering or advancement by the same interval, including
prefill outputs and accepted plus bonus speculative outputs. Intermediate
prefill chunks returning no output contribute zero.

Mach's `max.batch.*` rates and cumulative token counters retain scheduled
prefill/decode work numerators. Its executor samples intermediate prefill chunks
that the scheduler discards, and decode work does not count accepted speculative
outputs. These instruments must not be renamed to the shared MAX rate names.
Legacy rate histograms remain untagged; execution time and cumulative counters
retain `prefill` / `decode` / `mixed` labels. Exact returned-output accounting
in Mach requires a separate scheduler change.

Mach's rate histograms scrape as `max_batch_prompt_throughput_per_second` and
`max_batch_generation_throughput_per_second`. MAX's scrape names are
`max_batch_prompt_throughput_tokens_per_second` and
`max_batch_generation_throughput_tokens_per_second`. The current exporter
suffixes also differ; no rate export migration is performed here.

MAX also preserves its former whole scheduler-step interval under
`max.scheduler.batch_step_time` (ms). That interval includes request
advancement, release, and response publication but excludes batch construction.
It is a separate diagnostic and is not the denominator for shared throughput.

## `max.phase.*` (host phase timers)

The phase recorder's totals, exported at scrape time. Nothing is added to the
hot path: the instruments are observable counters that read the same atomics the
profile digest does. All are cumulative since process start, so chart them with
`.as_rate()` over a rollup, never raw values. The `phase` attribute is the
`Phase` id verbatim (dots included, for example
`sched.construct.grammar_mask`). Scope phases are never timed, and a phase that
has not completed once on this engine has no series.

Off by default, because every series adds to the scrape's cardinality. Set
`MACH_PHASE_METRICS` (read once at startup) per deployment, after checking its
series budget:

- `leaf` (or `1`, `true`, `yes`): the 19 `leaf` phases, at most 76 series per
  pod. Leaves partition engine wall time.
- `detail`: the leaves plus the 47 `detail` phases, at most 264 series per pod.

| Instrument (OTel)      | Prometheus name                     | Type    | Meaning                                                                                             |
|------------------------|-------------------------------------|---------|-----------------------------------------------------------------------------------------------------|
| `max.phase.time` (ms)  | `max_phase_time_milliseconds_total` | counter | Host time in the phase, cumulative ms, tagged `phase` and `kind` (`leaf` or `detail`).              |
| `max.phase.calls`      | `max_phase_calls_total`             | counter | Completed occurrences, tagged `phase` and `kind`.                                                   |
| `max.phase.slow_calls` | `max_phase_slow_calls_total`        | counter | Occurrences at or above `over_ms` (`16.4` or `65.5`), tagged `phase` and `over_ms`. Shows the tail. |

- Sum `kind="leaf"` series only; a `detail` phase (opt-in) nests inside its
  parent leaf.
- Mean time per call is `time / calls`. The mean hides tails, so read
  `slow_calls` next to it. The thresholds are log2-microsecond bucket edges
  (2^14 and 2^16 us), not round numbers.
- The since-start maximum the digest reports is not exported: it never
  decreases, so it cannot chart.
- Each instrument reads its own snapshot, so one scrape can show `time` and
  `calls` a few records apart.
- The phase set is 71 ids and fewer on a given engine, four series each. Check
  the metrics budget before enabling on a shared cluster.

Source: `engine-telemetry/src/metrics.rs` (`PhaseMetrics`).

## `max.media.*` (media ingress and preprocess pool)

Recorded on the path from wire media items to preprocessed embeddings, which
runs at the gRPC handler and on the media preprocess pool — **before**
scheduler admission. That whole window is inside `max.request.ttft` and
inside `max.request.prefill_wait`, and no scheduler gate can shed it, so
these are the instruments that break that share down.

`queue_wait` and `request_preprocess_time` answer two different questions and
both carry `modality`. For one request's **latency** they add — a job waits,
then it runs — so their means at one modality total that modality's media
contribution to `prefill_wait`. For the pool's **occupancy** they do not:
read queue wait against `pool_threads` for that. The sum's populations differ
at the margin (see `max.request.prefill_wait` in
[per-request metrics](per-request-metrics.md)).

Shedding is refused before any wait exists, but not before the request has
been counted: a shed request has already incremented `items`, `item_size` and
`items_per_request`. It records no queue, prepare or error sample, and
increments `max.request.rejected_count{reason="media_overloaded"}`. So during
a shedding storm the arrival counters climb at the full offered rate while
nothing is decoded, and any rate computed against `items` as the denominator
falls accordingly.

| Instrument (OTel)                        | Prometheus name                                  | Type      | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
|------------------------------------------|--------------------------------------------------|-----------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `max.media.items`                        | `max_media_items_total`                          | counter   | Media items that arrived on the wire and passed wire-item conversion, tagged `modality` (image / video). Recorded before the preprocess call, so ingest rejections and shed requests are included.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `max.media.item_size` (By)               | `max_media_item_size_bytes`                      | histogram | Encoded bytes of one item as it arrived, tagged `modality`. Pre-decode; an image sent without its bytes is not recorded.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `max.media.items_per_request`            | `max_media_items_per_request`                    | histogram | Items on one request, recorded before the model's count caps are enforced, so an over-cap request is in the distribution rather than missing from it. Linear 0 .. 16 buckets, then 32, 64, 128, 200 and 256, so a MiniMax-M3 request at its 200-image cap and one over it land in separate buckets.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `max.media.image_prepare_time` (ms)      | `max_media_image_prepare_time_milliseconds`      | histogram | Per-image decode and preprocess, recorded whether the item succeeded or failed. Untagged by format: it follows the pixel count, not the container.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `max.media.image_decodes`                | `max_media_image_decodes_total`                  | counter   | Images whose pixels the codec actually decoded, tagged `format` (jpeg / png / gif / webp / bmp / tiff). Denominator of the per-format decode cost.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `max.media.image_decode_ms`              | `max_media_image_decode_ms_total`                | counter   | Cumulative codec milliseconds, tagged `format`. Numerator of the per-format decode cost. Carries no declared unit — see below.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `max.media.video_prepare_time` (ms)      | `max_media_video_prepare_time_milliseconds`      | histogram | Per-video-item demux, frame decode and layout, recorded whether the item succeeded or failed. Named separately from the image timer because ingest reaches the two through different arms.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `max.media.request_preprocess_time` (ms) | `max_media_request_preprocess_time_milliseconds` | histogram | One request's whole preprocess job on the pool worker, tagged `modality` to match `prefill_wait`. Excludes the wait for a worker.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `max.media.queue_wait` (ms)              | `max_media_queue_wait_milliseconds`              | histogram | Time a job waited for a pool worker, tagged `modality`, read before the client-gone check so the longest waits are counted. Absent on the `spawn_blocking` fallback.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `max.media.queue_abandoned`              | `max_media_queue_abandoned_total`                | counter   | Queued jobs skipped unrun because the client had already gone.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `max.media.pool_threads`                 | `max_media_pool_threads`                         | gauge     | Pool workers, published once at construction. **0** means the pool failed to build and preprocessing runs on the tokio blocking pool, where the queue instruments do not exist.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `max.media.ingest_error_count`           | `max_media_ingest_error_count_total`             | counter   | Requests rejected by ingestion, tagged `reason`: `content_key_mismatch`, `token_count_mismatch`, `run_length_mismatch`, `grid_mismatch`, `frame_count_mismatch`, `video_unsupported`, `pixel_budget_exceeded`, `unsupported_format`, `decode_failed`, `layout_failed`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `max.media.ingress_reject_count`         | `max_media_ingress_reject_count_total`           | counter   | Requests whose media the gRPC surface refused while converting wire items, tagged `reason`: `too_many_items`, `url_unimplemented`, `unknown_modality`, `missing_payload`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `max.media.encoder_pulls`                | `max_media_encoder_pulls_total`                  | counter   | Image items that named a disaggregated encoder, tagged `outcome`: `used`, `local_hit`, `unusable`, `deduped`, `skipped`, `no_slot`, `breaker_open`, `cancelled`, `incompatible`, `refused`, `bad_shape`, `timeout`, `slot_timeout` (an image or video part that cannot encode locally, sent without its bytes or on a `required` engine, waited out the pull deadline for a slot), `io`, and, before the item's endpoint is pulled, `handle_refused` or `warming` for a media handle that was not read, `handle_landing_full` for one dropped unread because the RDMA landing had no memory free (size `--encoder-pull-rdma-landing-bytes` up; the engine also logs a warning at most every 30 seconds), `handle_unread` for one whose READ failed, timed out or landed late, or `handle_read` for one whose READ landed, so the endpoint was not pulled. Only `used` and `local_hit` skip the local tower. |
| `max.media.encoder_pull_time` (ms)       | `max_media_encoder_pull_time_milliseconds`       | histogram | Wall time of one pull that returned usable rows, including the encoder's wait for its own encode. Runs before preprocessing, so it adds to `prefill_wait`. Tagged `transport`: `tcp`, `rdma` (a READ into host memory) or `rdma_gpu` (a READ into GPU memory).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `max.media.encoder_compat_info`          | `max_media_encoder_compat_info`                  | gauge     | Always 1, tagged `digest`: the lowercase-hex vision compat digest pulled rows must match. Published at boot when encoder pulls are on. Join with mach-encoder's `mach_encoder_compat_info` on `digest` to spot a mismatched encoder before pulls turn `incompatible`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `max.vision.unavailable`                 | `max_vision_unavailable_total`                   | counter   | Images an encoder-only engine (`--encoder-pull-mode required`) refused at prefill admission or pipeline submission because they still needed its vision tower. Ingest refuses unpulled images first, so this stays 0; any increment is a bug.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `max.media.encoder_pulls_required`       | `max_media_encoder_pulls_required`               | gauge     | 1 on an encoder-only engine (`--encoder-pull-mode required`), else 0. Published at boot with the media path.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |

The landing that media handle READs land in (see
[RDMA reads](vision-encoder-offload.md#rdma-reads)) has instruments of its own,
each tagged `memory`: `host`, or `gpu` for the GPU landing. They separate
demand, lost capacity and fragmentation; see
[Sizing the landing](vision-encoder-offload.md#sizing-the-landing) for how to
read them.

| Instrument (OTel)                                    | Prometheus name                                          | Type      | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
|------------------------------------------------------|----------------------------------------------------------|-----------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `max.media.encoder_landing` (By)                     | `max_media_encoder_landing_bytes`                        | gauge     | Landing bytes, tagged `state`: `capacity`; `in_use` (READs in flight, warm-ups, GPU rows requests hold, the next two states, and leaked spans, which never return; see `encoder_landing_leaked`); `quarantined` (READs past their deadline the NIC may still write); `kept_failed` (failed READs' spans, reserved for the life of the process); `largest_free` (the longest free run, the largest READ that can land now). Sampled every 100 ms while a transport is attached. |
| `max.media.encoder_landing_leaked` (By)              | `max_media_encoder_landing_leaked_bytes_total`           | counter   | Bytes of READs still pending past their quarantine that have since ended. Their spans are never reused and leave `quarantined` when counted here.                                                                                                                                                                                                                                                                                                                              |
| `max.media.encoder_landing_refused_size` (By)        | `max_media_encoder_landing_refused_size_bytes`           | histogram | Bytes one READ asked for when no free run was long enough, tagged by the landing it tried first. Refusals above `largest_free` while much of `capacity` is free mean fragmentation.                                                                                                                                                                                                                                                                                            |
| `max.media.encoder_landing_copy_out_time` (ms)       | `max_media_encoder_landing_copy_out_time_milliseconds`   | histogram | Copying one completed READ's rows out of the host landing into memory the request owns, which frees the span. Untagged. Part of `encoder_pull_time{transport="rdma"}`.                                                                                                                                                                                                                                                                                                         |

`image_decodes` and `image_decode_ms` are a counter pair rather than one
histogram, and their quotient is the per-image mean; either is readable
alone. The measured window is the codec call and nothing else — not the RGBA
white-composite, not `to_rgb8`, not the resize — because those follow the
pixel count rather than the container, and a per-format number that includes
them ranks codecs by the sizes of the images that happen to use them.
Neither declares a unit: with `unit="ms"` the exporter would publish
`max_media_image_decode_ms_milliseconds_total`, whose backend spelling is
indistinguishable from the `.count` companion of the counter beside it while
carrying milliseconds rather than a count. The two fire together, once per
image whose pixels were decoded, so a rejected or video item is in neither.

`ingest_error_count` does not cover the run-accounting mismatches (prompt runs
versus claimed runs, run modality, a zero frame count) or a refused
`layout_hint`. Those say the router built the request wrongly rather than
anything about the media, and
`max.request.rejected_count{reason="invalid_media"}` already counts them.
`frame_count_mismatch` is on this counter despite reading like run
accounting, because the count it disagrees with came out of the engine's own
clip or demux path: a frame sampler that changed behaviour rejects every
video request, and that has to move a media series.

Source: `engine-telemetry/src/metrics.rs` (`MediaMetrics`),
`engine-server/src/service.rs` (ingress), `engine-server/src/media.rs` (pool)
and `engine-core/src/media_ingest.rs` (per-item timers).

## `max.vision.*` (vision encoder metrics)

Recorded once per vision-carrying batch from the executor's vision assembly
path. An item is one media embedding unit: a still image counts as one item. A
video counts one item per sampled frame under a per-frame video config (gemma4),
which sends frames through the same vision encoder/cache path as images, and one
item per clip under a per-clip config (`qwen3_5`). `encoding_time` records only
batches with at least one cache miss, so all-cache-hit batches do not add a
zero-duration sample. Like the other per-request instruments, all six carry the
`model` attribute.

| Instrument (OTel)               | Prometheus name                         | Type      | Meaning                                                                                                           |
|---------------------------------|-----------------------------------------|-----------|-------------------------------------------------------------------------------------------------------------------|
| `max.vision.items`              | `max_vision_items_total`                | counter   | Media embedding items referenced by vision-carrying batches: encoded + cached + pass-through.                     |
| `max.vision.items_encoded`      | `max_vision_items_encoded_total`        | counter   | Media embedding items run through the vision encoder (embedding-cache misses), tagged `modality` (image / video). |
| `max.vision.items_cached`       | `max_vision_items_cached_total`         | counter   | Media embedding items served from the vision embedding cache.                                                     |
| `max.vision.items_passthrough`  | `max_vision_items_passthrough_total`    | counter   | Media embedding items supplied as precomputed host rows by an external encoder.                                   |
| `max.vision.tokens_encoded`     | `max_vision_tokens_encoded_total`       | counter   | Merged vision embedding rows produced by the vision encoder for cache misses.                                     |
| `max.vision.encoding_time` (ms) | `max_vision_encoding_time_milliseconds` | histogram | Per-batch wall-clock time spent encoding vision cache misses.                                                     |

Source: `engine-telemetry/src/metrics.rs` (`VisionMetrics`) and
`engine-rt/src/vision_executor.rs` (`fill_batch_vision`).

### Measuring throughput

Use the `executed_*` counters, never the mean of the two rate histograms.
Prefill throughput over batches that actually did prefill work needs
`batch_type` filtered to `prefill` and `mixed` (a `decode`-only batch
contributes zero prefill tokens but its executor service time would otherwise
dilute the ratio):

```promql
sum(rate(max_batch_executed_prefill_tokens_total{batch_type=~"prefill|mixed"}[1m]))
  /
(sum(rate(max_batch_executed_time_milliseconds_total{batch_type=~"prefill|mixed"}[1m])) / 1000)
```

Dropping the `batch_type` filter instead answers a different question —
prefill tokens per *total* executor service time, including decode-only
batches' time in the denominator — which understates prefill throughput
whenever decode-only batches run. The decode equivalent filters to `decode`
and `mixed` and swaps in `executed_decode_tokens_total`.

`prompt_throughput` and `generation_throughput` are distributions of *per-batch*
rates, so every batch weighs the same regardless of size. Chunked prefill splits
a long prompt into one full-budget chunk plus small tail chunks, and a 100-token
tail counts as much as an 8192-token chunk — averaging them understates
throughput badly. On one gemma4-31b deployment the mean read 9,991 tok/s
against a true aggregate of 68,443 tok/s per pod, a 6.9x error that was
initially misdiagnosed as a kernel-efficiency problem.

The rate histograms remain useful for their distribution and tails (p50/p99 of
per-batch rates), just not for a fleet throughput number.

A mixed batch's executor service time is attributed once, to
`batch_type="mixed"`, so summing `executed_time` across batch types never
double-counts it. Note the counters also include batches the rate histograms
skip (zero duration, or zero tokens of one kind), which is required for the
ratio to be correct.

## `max.cache.*` (KV-cache and prefix-cache metrics)

The engine samples occupancy once per constructed batch; the prefix-cache
hit/miss counters and hit-rate histogram fire at most once for each request it
admits, at admission or once its tier or peer load settles; preemptions fire
when the scheduler preempts a sequence under KV pressure. The occupancy gauges
are sums over the unified pool's leaves, in little pages of typed huge pages
(pristine huge pages are not counted), so they mix leaves whose pages differ in
size. For the pool's own series, by leaf, use
[`max.kv.*`](#maxkv-unified-kv-pool-metrics).

`max.cache.request_prefix_coverage` records the resident cached prefix
over the original prompt length, in percent, once at initial admission of
a tracked request. The scheduler records at first runnable prefill; the
pipeline driver records when prefix loading completes, before dispatch.
The prefix includes local and external tiers after external loads finish
or roll back. The scheduler's first-prefill latch survives preemption, so
later chunks and recomputation do not add observations. This matches
MAX's first-admission definition, not the lifetime share of prompt tokens
eventually reused. Later-chunk reuse remains outside this metric on both
engines.

The legacy `max.cache.hit_rate` records each request at most once, when `hits`
does: a readmission after preemption adds nothing, as on MAX. It still differs
from `request_prefix_coverage`: it needs no tracker, is recorded when the hit
settles rather than at first prefill, and divides by the tokens looked up at
the counted admission. The shared histogram uses the UCUM unit `%`, exporting
as `max_cache_request_prefix_coverage_percent` with the `model` tag.

| Instrument (OTel)                              | Prometheus name                             | Type      |
|------------------------------------------------|---------------------------------------------|-----------|
| `max.cache.num_used_blocks`                    | `max_cache_num_used_blocks`                 | gauge     |
| `max.cache.num_total_blocks`                   | `max_cache_num_total_blocks`                | gauge     |
| `max.cache.used_kv_pct` (percent)              | `max_cache_used_kv_pct`                     | histogram |
| `max.cache.class_used_blocks`                  | `max_cache_class_used_blocks`               | gauge     |
| `max.cache.class_total_blocks`                 | `max_cache_class_total_blocks`              | gauge     |
| `max.cache.replica_used_blocks`                | `max_cache_replica_used_blocks`             | gauge     |
| `max.cache.replica_budget_pages`               | `max_cache_replica_budget_pages`            | gauge     |
| `max.cache.reserved_unwritten_pages`           | `max_cache_reserved_unwritten_pages`        | gauge     |
| `max.cache.hits` (tokens)                      | `max_cache_hits_total`                      | counter   |
| `max.cache.misses` (tokens)                    | `max_cache_misses_total`                    | counter   |
| `max.cache.hit_rate` (percent)                 | `max_cache_hit_rate`                        | histogram |
| `max.cache.extend_oom_count`                   | `max_cache_extend_oom_count_total`          | counter   |
| `max.cache.extend_oom_legacy`                  | `max_cache_extend_oom_legacy`               | gauge     |
| `max.cache.kv_release` (pages)                 | `max_cache_kv_release_total`                | counter   |
| `max.cache.kv_holds`                           | `max_cache_kv_holds_total`                  | counter   |
| `max.cache.fault_injection_ppm`                | `max_cache_fault_injection_ppm`             | gauge     |
| `max.cache.fault_injections`                   | `max_cache_fault_injections_total`          | counter   |
| `max.cache.kv_page_audit_pins` (pages)         | `max_cache_kv_page_audit_pins_total`        | counter   |
| `max.cache.kv_page_audit_violations` (pages)   | `max_cache_kv_page_audit_violations_total`  | counter   |
| `max.cache.kv_preemption_victims_per_event`    | `max_cache_kv_preemption_victims_per_event` | histogram |
| `max.cache.recompute_wait` (ms)                | `max_cache_recompute_wait_milliseconds`     | histogram |
| `max.cache.recompute_tokens` (tokens)          | `max_cache_recompute_tokens_total`          | counter   |
| `max.cache.prefix_defer_count`                 | `max_cache_prefix_defer_count_total`        | counter   |
| `max.cache.prefix_defer_saved_tokens` (tokens) | `max_cache_prefix_defer_saved_tokens_total` | counter   |
| `max.cache.prefix_defer_wait_steps` (steps)    | `max_cache_prefix_defer_wait_steps`         | histogram |

The instruments mean the following (names without the `max.cache.` prefix):

- `num_used_blocks`: Little pages held by requests, summed over leaves.
- `num_total_blocks`: Little pages in huge pages typed to a leaf (free, held and
  cached), summed over leaves.
- `used_kv_pct`: `num_used_blocks` over `num_total_blocks`, as a percent. Cached
  pages count as not used, since they are evictable.
- `class_used_blocks`: Held little pages per KV leaf (label `class` carries the
  leaf index). Emitted only when the model has more than one leaf.
- `class_total_blocks`: Little pages in huge pages typed to the leaf (label
  `class` carries the leaf index). Emitted only when the model has more than one
  leaf.
- `replica_used_blocks`: Held little pages per data-parallel `replica` and KV
  leaf (label `class` carries the leaf index). Sampled every scheduling tick.
- `replica_budget_pages`: admission headroom per `replica` and leaf (`class`):
  the little pages the leaf alone could still take after the running rows'
  decode reserve, counting its free and cached pages and the pristine and
  evictable huge pages the other leaves' reserves leave, at its ratio. Leaves
  share the pristine pages, so the leaves' values do not add up. Sampled every
  scheduling tick.
- `reserved_unwritten_pages`: little pages seated rows hold past the tokens
  they computed, per `replica` and paged leaf (`class`): an import still
  reading counts whole. A grant claims no pages on the unified pool, so it
  adds nothing. Refreshed at most once a second.
- `hits`: Prompt tokens served from the prefix cache, by the tier that served
  them (label `tier`: `g0` the device pool, `external` the dKV tier; `g1` and
  `g2` are no longer split out). `g0` is always present; `external` appears
  once the tier has served something. Counted at most once per request, at
  admission; a request that loads from the tier or a peer replica is counted
  once the load settles, and a load that fails or lands short counts only the
  prefix it kept. A request preempted before its load settles is counted at a
  later admission, one released before it counts is not counted, and a
  readmission after a counted admission adds nothing. A decode replica counts
  no import, nor an import's readmission after preemption. The tiers sum to the
  untagged total.
- `misses`: Prompt tokens missed by the prefix cache. Counted with `hits`, at
  most once per request.
- `hit_rate`: Per-request prefix-cache hit rate: cached-prefix tokens divided by
  prompt tokens. Recorded with `hits`, at most once per request.
- `extend_oom_count`: Reactive extend-OOM events (labels `reason` and
  `victim_kind`). Only `extend_oom_fatal` is user-visible; the rest are
  retries. `victim_kind` is the kind of row the event cost (the victim; the
  extender for `extend_oom_self` and `extend_oom_fatal`; the waiting request
  for `claim_recycle`): `recompute` if it lost its KV to a preemption before,
  else `import` if its KV arrived by a disaggregated import, else `local`.
- `extend_oom_legacy`: 0, set once at startup. The unified pool has one
  extend-OOM path, main's change P by construction: victims only from the
  extending row's own data-parallel replica, and a released row's pages leased
  only while an unretired step reads it.
- `kv_release`: Little pages a preempted, failed, cancelled or completed row
  detached (label `path`): `immediate` = freed at once, `leased` = held until
  the unretired step that read the row retires, `idle_flush` = freed with the
  leases a construct drops when nothing is in flight. Shared prefix pages count
  too, so this is not the number of pages returned to the free list, and a
  leased page counts again under `idle_flush` when an idle construct frees it.
- `kv_holds`: Holds (label `outcome`): `claimed` = a row that could not grow
  while released rows' leases were outstanding was held out of the batch
  instead of taking another victim. `escalated` stays zero: the unified pool
  has no escalation.
- `fault_injection_ppm`, `fault_injections`, `kv_page_audit_pins`,
  `kv_page_audit_violations`: registered for main's dashboards and always 0:
  the unified pool has no extend-OOM fault injection or page-lifetime audit.
- `kv_preemption_victims_per_event`: Victims taken per extend-failure
  episode: a row's first failed grow through its grow or its leaving the
  batch. A row that gives up its seat records its victims, none included; a
  held row records only if it took some. Explicit buckets at 0, 1, 2, 3, 4, 6,
  8, 12, 16 and 32.
- `recompute_wait`: From a recompute preemption to the row leaving the prefill
  queue (label `outcome`): `admitted` = its admission seated it; `rejected` =
  its footprint can never fit; `cancelled` = the client cancelled it;
  `deadline` = it waited past its recompute deadline (`incremental` mode). A
  histogram has no series until its first wait, so it is not registered at
  zero.
- `recompute_tokens`: Prompt plus generated tokens of rows preempted for
  recompute: the tokens the resume re-prefills, before any prefix-cache hit
  (label `kind`: `import`, `local`).
- `prefix_defer_count`: Scheduling steps on which prefix-aware prefill held a
  fresh request back behind an earlier request sharing its prompt prefix (label
  `reason`: `in_flight_leader`, `queued_leader`, `same_step_leader`). A request
  is counted once per step it waits.
- `prefix_defer_saved_tokens`: Prompt tokens a deferred request served from the
  cache at its admission. This is observed reuse, not incremental savings; it is
  also counted in `hits`.
- `prefix_defer_wait_steps`: Steps a deferred request waited before its
  admission, one sample per deferred request.

The previous per-class series (`ttl_demotions`, the evictions-by-bucket
counters, the windowed-restore and external-restore series, and the
`state_checkpoint_*` series) are no longer produced; their questions are
answered by `max.kv.*`.

Source: `engine-telemetry/src/metrics.rs` (`CacheMetrics`).

## `max.kv.*` (unified KV pool metrics)

The unified pool's own series, exported once per constructed batch from one
`stats()` read: gauges as sampled, counters as deltas since the previous read.

| Instrument (OTel)                           | Prometheus name                           | Type    |
|---------------------------------------------|-------------------------------------------|---------|
| `max.kv.pool_bytes` (bytes)                 | `max_kv_pool_bytes`                       | gauge   |
| `max.kv.huge_pages`                         | `max_kv_huge_pages`                       | gauge   |
| `max.kv.leaf_pages`                         | `max_kv_leaf_pages`                       | gauge   |
| `max.kv.leaf_huge_pages`                    | `max_kv_leaf_huge_pages`                  | gauge   |
| `max.kv.fragmentation`                      | `max_kv_fragmentation`                    | gauge   |
| `max.kv.seated`                             | `max_kv_seated`                           | gauge   |
| `max.kv.evictions`                          | `max_kv_evictions_total`                  | counter |
| `max.kv.retypes`                            | `max_kv_retypes_total`                    | counter |
| `max.kv.prefix_hit_tokens`                  | `max_kv_prefix_hit_tokens_total`          | counter |
| `max.kv.events`                             | `max_kv_events_total`                     | counter |
| `max.kv.tier_bytes` (bytes)                 | `max_kv_tier_bytes_total`                 | counter |
| `max.kv.cross_replica_pages_copied` (pages) | `max_kv_cross_replica_pages_copied_total` | counter |
| `max.kv.cross_replica_bytes_copied` (bytes) | `max_kv_cross_replica_bytes_copied_total` | counter |

- `pool_bytes`: Bytes of the unified pool, all replicas.
- `huge_pages` (label `state`): `pristine` (untyped), `evictable` (typed,
  nothing held, something cached), `active` (typed, at least one page held),
  `typed` (evictable plus active), `typed_not_full`.
- `leaf_pages` (labels `leaf`, `state`): little pages per leaf: `pristine`,
  `active`, `evictable`. Scratch pages count as `active` only.
- `leaf_huge_pages` (label `leaf`): huge pages typed to the leaf.
- `fragmentation`: typed huge pages that are not full, over typed huge pages.
  High values with `Oom` refusals mean the pool is typed but stranded; see
  [KV cache](kv-cache.md#page-pool).
- `seated`: requests seated (admitted and not yet released or preempted),
  bounded by `--max-batch-size`.
- `evictions` (labels `leaf`, `bucket`): evicted cached pages by bucket
  (`Dead`, `Demoted`, `Default`).
- `retypes` (labels `from`, `to`): huge pages moved between leaves (`from` is
  `none` for a pristine page).
- `prefix_hit_tokens` (label `source`): prompt tokens served from the prefix
  cache: `local` (this replica's own pages), `peer` (copied from another DP
  replica; device hits, like `local`) or `tier` (external).
- `events` (label `event`): `admits`, `refusals`, `preempts`,
  `dead_sweep_pages`, `rungs_published`, `rungs_restored`, `rungs_evicted`,
  `images_evicted`, `tier_load_failures`, `tier_loads_short`,
  `tier_landed_pages_dropped`, `tier_lookups_cordoned`, `tier_lookups_deferred`,
  `tier_lookups_reasked`, `tier_lookups_given_up`, `cross_replica_side_batches`.
  The four lookup events count requests or lookups, never pages, and advance
  only with a positive lookup bound. See
  [tier lookup bound counters](kv-cache.md#tier-lookup-bound-and-pressure-relief)
  for their per-pass and per-lookup semantics. For a hybrid
  model the restored rungs are the prefix hits. `images_evicted` counts whole
  images dropped because a page of theirs was evicted. `tier_load_failures`
  counts tier loads that kept nothing past
  the local depth, `tier_loads_short` those that came back short but kept a
  deeper joint depth, and `tier_landed_pages_dropped` the landed pages either
  released rather than kept. `cross_replica_side_batches` counts batches of
  cross-replica copies submitted on the side stream (one per replica per step
  that had copies).
- `tier_bytes` (label `op`): bytes posted to the external tier, `save` or
  `load`.
- `cross_replica_pages_copied`, `cross_replica_bytes_copied`: little pages (all
  leaves) and bytes (all shards) copied from peer data-parallel replicas at
  admission, counted when the copies are enqueued. Zero unless
  `--enable-dp-cross-replica-prefix-copy` is on with more than one replica.

Source: `engine-telemetry/src/metrics.rs` (`CacheMetrics`) and
`engine-core/src/kv_manager.rs` (`KvStats::record_metrics`).

## `max.dkv.peer_writeback_*` (peer write-back)

The write-back of pages a hinted dKV peer filled (see
[dKV](dkv.md#writing-back-what-a-peer-filled)), under the names MAX Serve
exports, so one query reads both engines. Exported alongside the `max.kv.*`
series, from the same `KvStats::record_metrics` read. No series carries a
`leaf` label: each is summed over leaves and DP replicas. The hold counters
count runs, as MAX counts offloads, once across the leaves a run posts on. A run
is a write-back's pages, or the saves held behind one block, flushed on one
replica in one step.

| Instrument (OTel)                              | Prometheus name                                          | Type      |
|------------------------------------------------|----------------------------------------------------------|-----------|
| `max.dkv.peer_writeback_blocks`                | `max_dkv_peer_writeback_blocks_total`                    | counter   |
| `max.dkv.peer_writeback_blocks_evicted`        | `max_dkv_peer_writeback_blocks_evicted_total`            | counter   |
| `max.dkv.peer_writeback_blocks_dropped`        | `max_dkv_peer_writeback_blocks_dropped_total`            | counter   |
| `max.dkv.peer_writeback_hold_expired`          | `max_dkv_peer_writeback_hold_expired_total`              | counter   |
| `max.dkv.peer_writeback_held_offloads`         | `max_dkv_peer_writeback_held_offloads_total`             | counter   |
| `max.dkv.peer_writeback_hold_latency` (ms)     | `max_dkv_peer_writeback_hold_latency_milliseconds`       | histogram |

- `peer_writeback_blocks`: pages a peer filled whose save to the co-located
  dKV was staged, counted per leaf, as their load landed or by
  save-before-evict, with the twins written back in their place. A staged save
  can still fail.
- `peer_writeback_blocks_evicted`: pages a peer filled that stayed private
  because another request had published the same page first. This node's dKV
  normally holds that twin or is saving it, so this is not a lost write-back.
- `peer_writeback_blocks_dropped`: pages a peer filled for a request released
  before its load landed that could not publish, because the pages before them
  were evicted first. Nobody writes these back. A short or doomed load counts
  none here: its request recomputes those pages and saves them itself.
- `peer_writeback_hold_expired`: runs whose 4 s hold ended with their own copy
  still out, a write-back's or a held save's. They then stop holding back the
  saves past them, so dKV may briefly register one of those ahead of the
  pulled prefix.
- `peer_writeback_held_offloads`: runs of saves released from a hold behind a
  write-back, directly or behind another held save. Two requests held behind
  the same block in one step count once here, where MAX counts two.
- `peer_writeback_hold_latency`: the mean hold of the runs released in one
  metrics interval, one sample per interval that released any, as MAX records
  it. It is derived from `KvStats::peer_writeback_hold_ms`, a cumulative total.

## `dkv.connector.*` (external dKV cache-connector metrics)

Only emitted when the engine serves with a dKV connector (`dkv` feature +
`--dkv-endpoint`). Deliberately outside the engine `max.` namespace and under
its own scope (`otel_scope_name="dkv-connector"`): the connector is a separate
domain shared with non-mach consumers, and dashboards correlate these with
`max.*` series by pod. The connector accumulates lifetime totals internally; a
background task on the connectors' runtime snapshots them across all KV cache
groups and all data-parallel replicas every ~5s and exports the deltas,
including while the engine idles. Replicas are summed into one snapshot, so
levels such as `shared_regions_mapped` and `same_host_fast_path` count every
replica's connectors. `load_round_max_ms` takes the largest replica's,
`load_breaker_open` is `1` when any replica's breaker is open, and the merged
fields below keep their rule across replicas as across groups. The
four transfer counters, `offload_capacity_refused`, `offload_blocks_submitted`
and `touch_keys` are exported per KV class (label `group` ∈
`full_attention`/`sliding_window`/…); the rest are merged
across groups (summed, except the `prepare_load_max_keys` high-water mark,
which takes the max). A
process can hold several dKV stores, such as a pipeline stage that reads a
decoder's share beside its own. Each store's exporter reports under its own
owner, and the series are the sum of every owner's latest snapshot, merged by
the same rules as replicas.
Per-class block sizes differ, so the bytes — not the block counts — are what
compare across classes. The series typically lag the connector by about one
export interval; connector-lock or runtime contention can stretch a tick past
that, because the exporter delays the next snapshot rather than bursting to
catch up.

The four transfer counters and the transfer timing pair also carry a `route`
label, which says how the bytes moved:

- `same_host`: a copy over the co-located dKV's mapped slab, timed from CUDA
  events.
- `owner_nixl`: NIXL to or from the connector's own dKV. That dKV is usually
  on the same node, when the same-host path is not set up. A pipeline stage's
  reader reaches the decode nodes' dKV over this route.
- `peer_nixl`: an RDMA read from a peer dKV that a cache hint named.

The routes time their transfers differently, so divide bytes by transfer time
within one route. A rate over all routes mixes host copies with RDMA reads.
Both NIXL routes are timed from post to the poll that sees the transfer land,
so the time includes up to one poll interval and a NIXL rate is a lower bound
on the wire rate. A replicated MLA load also counts its NVLink fan-out in that
time, but only its RDMA bytes. Offloads always target the connector's own dKV,
so the write series for `peer_nixl` stay at zero.

| Instrument (OTel)                                 | Prometheus name                                          | Type    |
|---------------------------------------------------|----------------------------------------------------------|---------|
| `dkv.connector.read_blocks` (blocks)              | `dkv_connector_read_blocks_total`                        | counter |
| `dkv.connector.read_bytes`                        | `dkv_connector_read_bytes_total`                         | counter |
| `dkv.connector.write_blocks` (blocks)             | `dkv_connector_write_blocks_total`                       | counter |
| `dkv.connector.write_bytes`                       | `dkv_connector_write_bytes_total`                        | counter |
| `dkv.connector.offload_blocks_submitted` (blocks) | `dkv_connector_offload_blocks_submitted_total`           | counter |
| `dkv.connector.offload_capacity_refused`          | `dkv_connector_offload_capacity_refused_total`           | counter |
| `dkv.connector.touch_keys` (keys)                 | `dkv_connector_touch_keys_total`                         | counter |
| `dkv.connector.transfer_latency` (ms)             | `dkv_connector_transfer_latency_milliseconds_total`      | counter |
| `dkv.connector.transfer_count`                    | `dkv_connector_transfer_count_total`                     | counter |
| `dkv.connector.offloaded_bytes`                   | `dkv_connector_offloaded_bytes_total`                    | counter |
| `dkv.connector.cross_socket_copy_count`           | `dkv_connector_cross_socket_copy_count_total`            | counter |
| `dkv.connector.fail_open_count`                   | `dkv_connector_fail_open_count_total`                    | counter |
| `dkv.connector.source_touch_activity_count`       | `dkv_connector_source_touch_activity_count_total`        | counter |
| `dkv.connector.load_breaker_transition_count`     | `dkv_connector_load_breaker_transition_count_total`      | counter |
| `dkv.connector.load_breaker_open`                 | `dkv_connector_load_breaker_open`                        | gauge   |
| `dkv.connector.load_round_max_ms`                 | `dkv_connector_load_round_max_ms`                        | gauge   |
| `dkv.connector.prepare_load_max_keys`             | `dkv_connector_prepare_load_max_keys`                    | gauge   |
| `dkv.connector.peer_attach_count`                 | `dkv_connector_peer_attach_count_total`                  | counter |
| `dkv.connector.peer_drop_count`                   | `dkv_connector_peer_drop_count_total`                    | counter |
| `dkv.connector.peer_load_count`                   | `dkv_connector_peer_load_count_total`                    | counter |
| `dkv.connector.peer_transfer_failure_count`       | `dkv_connector_peer_transfer_failure_count_total`        | counter |
| `dkv.connector.peer_round_while_degraded_count`   | `dkv_connector_peer_round_while_degraded_count_total`    | counter |
| `dkv.connector.own_run_short_of_hint_count`       | `dkv_connector_own_run_short_of_hint_count_total`        | counter |
| `dkv.connector.split_load_count`                  | `dkv_connector_split_load_count_total`                   | counter |
| `dkv.connector.step_save_queued_count`            | `dkv_connector_step_save_queued_count_total`             | counter |
| `dkv.connector.presence_shed_retry_count`         | `dkv_connector_presence_shed_retry_count_total`          | counter |
| `dkv.connector.overlapped_peer_lookup_count`      | `dkv_connector_overlapped_peer_lookup_count_total`       | counter |
| `dkv.connector.probe_moved_overlap_count`         | `dkv_connector_probe_moved_overlap_count_total`          | counter |
| `dkv.connector.probe_moved_overlap_block_count`   | `dkv_connector_probe_moved_overlap_block_count_total`    | counter |
| `dkv.connector.own_run_short_of_probe_count`      | `dkv_connector_own_run_short_of_probe_count_total`       | counter |
| `dkv.connector.own_block_short_of_probe_count`    | `dkv_connector_own_block_short_of_probe_count_total`     | counter |
| `dkv.connector.hinted_lookup_count`               | `dkv_connector_hinted_lookup_count_total`                | counter |
| `dkv.connector.hinted_lookup_latency` (ms)        | `dkv_connector_hinted_lookup_latency_milliseconds_total` | counter |
| `dkv.connector.peer_metadata_refresh_count`       | `dkv_connector_peer_metadata_refresh_count_total`        | counter |
| `dkv.connector.hint_rejected_count`               | `dkv_connector_hint_rejected_count_total`                | counter |
| `dkv.connector.hint_unused_count`                 | `dkv_connector_hint_unused_count_total`                  | counter |
| `dkv.connector.hints_held`                        | `dkv_connector_hints_held`                               | gauge   |
| `dkv.connector.owner_releases_halted`             | `dkv_connector_owner_releases_halted`                    | gauge   |
| `dkv.connector.shared_mapping_wait_expired_count` | `dkv_connector_shared_mapping_wait_expired_count_total`  | counter |
| `dkv.connector.settle_queue_depth`                | `dkv_connector_settle_queue_depth`                       | gauge   |
| `dkv.connector.settle_queue_oldest_age_ms`        | `dkv_connector_settle_queue_oldest_age_ms`               | gauge   |
| `dkv.connector.settle_jobs_finished`              | `dkv_connector_settle_jobs_finished_total`               | counter |
| `dkv.connector.orphan_cleanups_reissued`          | `dkv_connector_orphan_cleanups_reissued_total`           | counter |
| `dkv.connector.orphan_cleanups_abandoned`         | `dkv_connector_orphan_cleanups_abandoned_total`          | counter |
| `dkv.connector.orphan_cleanups_dropped`           | `dkv_connector_orphan_cleanups_dropped_total`            | counter |
| `dkv.connector.orphan_cleanups_refused`           | `dkv_connector_orphan_cleanups_refused_total`            | counter |
| `dkv.connector.orphan_cleanups_expired`           | `dkv_connector_orphan_cleanups_expired_total`            | counter |
| `dkv.connector.orphan_queue_depth`                | `dkv_connector_orphan_queue_depth`                       | gauge   |
| `dkv.connector.quarantined_reads`                 | `dkv_connector_quarantined_reads`                        | gauge   |
| `dkv.connector.transfers_past_deadline`           | `dkv_connector_transfers_past_deadline`                  | gauge   |
| `dkv.connector.shared_regions_mapped`             | `dkv_connector_shared_regions_mapped`                    | gauge   |
| `dkv.connector.same_host_configured`              | `dkv_connector_same_host_configured`                     | gauge   |
| `dkv.connector.same_host_fast_path`               | `dkv_connector_same_host_fast_path`                      | gauge   |

The instruments mean the following (names without the `dkv.connector.` prefix):

- `read_blocks`: KV blocks read (loaded) from dKV into device memory, confirmed
  landed (labels `group` and `route`).
- `read_bytes`: Bytes read (loaded) from dKV into device memory (labels `group`
  and `route`).
- `write_blocks`: KV blocks written (offloaded) from device memory into dKV
  (labels `group` and `route`).
- `write_bytes`: Bytes written (offloaded) from device memory into dKV (labels
  `group` and `route`).
- `offload_blocks_submitted`: KV blocks the engine submitted for offload (label
  `group`), before the connector reached dKV. Against `write_blocks`: submitted
  rising while written stays flat is a degraded connector failing open, which
  otherwise looks exactly like no traffic.
- `offload_capacity_refused`: Offload rounds dropped because dKV's G1 tier had
  no room even after eviction (label `group`), when the server advertises
  typed capacity refusals. The connector keeps serving; other faults still
  degrade it.
- `touch_keys`: Block keys submitted for a best-effort recency touch (label
  `group`). A class flat at zero while it reads and writes is touching nothing,
  so its blocks are the coldest the engine owns and evict first.
- `transfer_latency`: Summed transfer durations (labels `direction` ∈
  `read`/`write` and `route`). Same-host: device copy time; NIXL: post-to-drain.
  `read_bytes{route="peer_nixl"} /
  transfer_latency{direction="read",route="peer_nixl"}` is the achieved peer
  RDMA rate while moving data.
- `transfer_count`: Completed timed transfers (labels `direction` and `route`).
  Denominator for the mean transfer latency.
- `offloaded_bytes`: Bytes offloaded per source GPU NUMA node (label
  `numa_node`) — the per-node split source-matched placement produces.
- `cross_socket_copy_count`: Offloaded blocks the dKV server landed off the
  source GPU's socket (no NUMA-local region free). Near zero for unique blocks
  is the goal.
- `fail_open_count`: Connector calls that failed open as a cache miss, tagged
  `kind`, one of `prepare_load_degraded`, `presence_degraded`, `load_degraded`,
  `load_with_plan_degraded`, `load_with_plan_expired`,
  `offload_refused_device_span`, `touch_skipped_contended`, `touch_degraded`,
  `step_lookup_degraded`, `step_load_degraded`, `step_save_degraded`,
  `step_load_short`, `load_timed_out`, `presence_unanswered`, `presence_shed`,
  `presence_unsupported`, `load_lookup_lost`, or `load_breaker_skipped` (mind
  the units, see below). A rising rate is a dKV outage hiding in the hit/miss
  ratio.
- `source_touch_activity_count`: Source recency events, tagged by `event`.
  `sent` counts successful RPCs, `failed` counts failed dispatches (including
  missing handshake or dialer configuration). `dial` counts control-only
  connection attempts; `redial` counts attempts for routes still retained in the
  bounded recent-dial history (`max(64, 2 * max_peers)` namespaces). Older
  forgotten namespaces count only in `dial`. `eviction` counts retired routes.
  `skipped` counts source batches skipped by busy routes, cold-lock waits,
  budget pressure, or backoff.
- `load_breaker_transition_count`: Mach load-breaker state changes (label
  `transition` ∈ `trip`/`probe`/`close`). See below.
- `load_breaker_open`: `1` while mach's load breaker is open (dKV loads served
  as plain misses), `0` while closed.
- `load_round_max_ms`: High-water wall time of a load round every group answered
  — what `--dkv-load-timeout-ms` is tuned against.
- `prepare_load_max_keys`: High-water mark of block keys in a single batched
  `prepare_load` round (before chunking).
- `peer_attach_count`: Remote peer attaches from cache hints (label `outcome` ∈
  `success`/`failure`). Rising failures with flat successes is a remote pull
  silently degrading to all-misses.
- `peer_drop_count`: Remote peers dropped (replaced after a restart, evicted
  over the table cap, or torn down).
- `peer_load_count`: Loads routed to a hinted peer (label `outcome`: `success` =
  served by the peer; `failure` = fell through to the next source). Rising
  failures with flat successes means the hints are stale or misdirected.
- `peer_transfer_failure_count`: Hint-routed peer leases whose NIXL READ failed
  to build or post. The failure is the peer's alone: the connector stays
  healthy, and the peer is skipped for the failure memo window, so later rounds
  lease from the co-located dKV, and marked stale so its metadata is reloaded.
  The usual cause is a peer that registered memory after the connector loaded
  its metadata.
- `peer_round_while_degraded_count`: Load rounds that found the co-located dKV
  down and still leased a loadable run from a hinted peer. The tier lookup asks
  presence instead, which this does not count. During a dKV restart or roll,
  read it with `fail_open_count{kind="prepare_load_degraded"}`, which counts
  the load rounds that left entries to the co-located dKV, and
  `fail_open_count{kind="presence_degraded"}`, which counts the tier lookups no
  hinted peer could serve, to see how much of the outage the peers covered.
- `own_run_short_of_hint_count`: Hinted entries whose co-located run ended
  before the run the hint credited the co-located dKV with, counted only while
  the connector is healthy. Each asks its peer from where the co-located run
  ends, so a rising rate means hints overstate what the co-located dKV holds,
  usually through eviction since the hint was built.
- `split_load_count`: Entries whose tail posted from a hinted peer behind a
  head posted from the co-located dKV, counted once the tail's transfer is
  posted.
- `overlapped_peer_lookup_count`: Peer lookups begun alongside the co-located
  lookup rather than after it, at most one per round, under
  `--dkv-overlap-peer-lookups`. Zero with the flag off; read against
  `hinted_lookup_count` for how often it fires.
- `probe_moved_overlap_count`: Hinted entries whose overlapped peer lookup
  started later, or not at all, because the presence probe found a longer
  co-located run than the hint credited it with. A high rate means the router
  cannot see what the co-located dKV holds.
- `probe_moved_overlap_block_count`: The blocks those lookups no longer asked a
  peer for.
- `own_run_short_of_probe_count`: Entries whose co-located run ended before the
  longer run the presence probe found, counting only a probed run longer than
  the hint's credit. Under `--dkv-overlap-peer-lookups` each asks its peer in a
  serial pass, so a rising rate means probed runs go stale before their lease
  runs.
- `own_block_short_of_probe_count`: The blocks past the hint's credit those
  runs fell short of the probe's run by.
- `hinted_lookup_count`: Lookup rounds in which some entry routed to an
  attached peer. Denominator for the mean hinted lookup latency.
- `hinted_lookup_latency`: Summed wall time of the rounds `hinted_lookup_count`
  counts, from routing to the assembled plan, connector lock waits included.
  `hinted_lookup_latency / hinted_lookup_count` is the mean hinted lookup,
  which is what `--dkv-overlap-peer-lookups` shortens.
- `peer_metadata_refresh_count`: In-place reloads of a stale peer's NIXL
  metadata (label `outcome`: `success` = the peer is routed to again; `failure`
  = NIXL refused the reload, which strands the peer for the life of the
  process). Each failure also counts as a `peer_attach_count` failure.
- `hint_rejected_count`: Cache hints present but rejected (label `reason`:
  `unparseable`, `no_group_entry`, `chain_mismatch` when the hint and the
  request disagree on a block both name, or `invalid_source`). Outside
  multimodal and `cache_salt` traffic (CLIN-1874), a `chain_mismatch` rate is a
  broken hint path.
- `hint_unused_count`: Cache hints that could not serve the request without
  contradicting it (label `reason`: `past_end` when the engine already holds
  every hinted block, `gapped`, `window_ahead`, or `window_unaligned` when no
  block could be compared). Mostly normal traffic, never counted in
  `hint_rejected_count`. Both count once per hinted probe, not per load, and an
  admission can probe a leaf more than once.
- `hints_held`: Per-request dKV cache hints this process is holding right now. A
  level: a hint is stamped on a successful claim and dropped when the request
  finishes, so this tracks the resident hinted requests and returns to zero when
  the engine drains. A floor that climbs across idle periods is a hint stamped
  for a request that never reaches `request_finished`, which is held for the
  life of the process.
- `owner_releases_halted`: `1` while any group connector's owner release halt is
  up, else `0`. A level that `ConnectorMetrics` carries. An owner cleanup that
  times out or finds the client broken raises it, and while it is up the
  owner's failing cleanups wait on the orphan queue and its drain backs off. A
  release that lands lowers it, and so do a resume and a reconnect. In Mach the
  inline orphan drain is what raises it.
- `shared_mapping_wait_expired_count`: Handshakes, reconnects or slab re-maps
  that gave up waiting for another connector in this process to release a dKV
  slab region. Any non-zero value is a replica that LOST the same-host fast
  path in the window, though it may since have recovered: while it is lost, the
  replica refuses NIXL to its co-located dKV and serves cache misses while it
  re-maps its slab on a backoff, counting here on each retry that loses the
  race. A rate climbing on one pod points at a holder that never lets go rather
  than at contention, though not at which of the two operations a region's lock
  covers (the first `cuMemHostRegister`, the last `cuMemHostUnregister`); the
  connector's log names the region.
- `step_lookup_degraded`, `step_load_degraded`, and `step_save_degraded`:
  `fail_open_count` kinds counting group calls Mach declines before locking a
  degraded connector.
- `step_save_queued_count`: Step save posts that found their connector busy,
  so they began on the dKV store's runtime rather than on the engine thread.
  Their copy's compute-stream gate is recorded after later work, which is
  safe but delays the copy. A rising share of all saves means the connector
  lock is contended where saves are posted.
- `presence_shed_retry_count`: tier lookups that asked the co-located dKV again
  after it shed their presence query, under `--dkv-retry-shed-presence`. A
  lookup retries at most once, so the retries not shed again are this less
  `fail_open_count{kind="presence_shed"}`. Zero with the flag off.
- `step_load_short`: a `fail_open_count` kind counting tier loads dKV posted
  only a leading run of, as when its staging pool cannot stage a G2 block a
  presence lookup reported.
- `settle_queue_depth`: Unfinished background settle jobs, summed over
  connectors, including a job currently running.
- `settle_queue_oldest_age_ms`: Age of the oldest unfinished settle job across
  connectors, zero when empty. A stuck RPC or reconnect ages at wall-clock
  rate while `settle_jobs_finished` stays flat.
- `settle_jobs_finished`: Background settle jobs finished, including failures.
  A rising count with a growing queue distinguishes a busy worker from a
  stalled one. Names match MAX's `max.dkv` settle metrics.
- `orphan_cleanups_reissued`, `orphan_cleanups_abandoned`,
  `orphan_cleanups_dropped`, `orphan_cleanups_refused` and
  `orphan_cleanups_expired`: How deferred reader-pin releases and Filling
  aborts ended: sent again and taken, left to dKV's sweep because their
  instance was gone, dropped at the queue's cap, refused by dKV, or dropped
  once dKV's sweep had freed what they named. Names match MAX's `max.dkv`
  orphan metrics.
- `orphan_queue_depth`: Deferred cleanups queued or being reissued right now,
  summed over connectors. A level.
- `quarantined_reads`: Peer reads the connector gave up on but cannot yet
  prove over, so their landing pages stay pinned until the transport ends them
  or the peer is proven restarted. A level. Nonzero for long means a peer that
  is alive but unreachable, on a transport that never fails its reads.
- `transfers_past_deadline`: Tier transfers still pending or lost 30 s after
  they posted, summed over data-parallel replicas: owner loads, saves and
  same-host copies the transport has not ended, and loads or saves whose post
  task panicked before reporting. A level that counts a transfer that should
  have ended and has not, for either reason. The 30 s is fixed rather than read
  from the pool's `LOAD_DEADLINE`. A peer read is doomed by its own timeout, at
  most 30 s, and once doomed counts in `quarantined_reads` instead, but a read
  that a lost round had already posted to a peer counts here. Nothing forces
  such a transfer terminal, since its pages could then be written after they
  were freed, so they stay pinned. Only a lost post logs, as `A dKV load round
  ended without reporting its posts` or `A dKV save ended without reporting its
  post`, so with no such line a nonzero value is a transport that stopped
  answering.
- `shared_regions_mapped`: dKV slab regions the process has mapped and pinned
  right now, summed over its per-group connectors. A level, so it survives the
  window, while `shared_mapping_wait_expired_count` counts only the attempts
  that lost. Read it with the two `same_host_*` levels below, because alone it
  reads zero for a remote dKV as well as for a co-located one whose slab did not
  map, and nonzero also for a mapped connector that is off the fast path for
  want of a compute-stream handle.
- `same_host_configured`: Per-group connectors configured to attempt the
  same-host fast path, because their endpoint is `ipc://`. A level derived from
  config, so it is constant for the process, survives a released slab, and is
  the denominator of `same_host_fast_path`. It says configured to attempt, not
  co-located, so a `tcp://` endpoint aimed at a co-located dKV counts zero. Not
  the digest's `dkv_endpoint_configured`, which is true for an endpoint of any
  kind.
- `same_host_fast_path`: Per-group connectors on the same-host fast path right
  now, meaning the connector's own offload gate
  (`Connector::same_host_offload_path`) is true because its slab is mapped and
  its source shard has a compute-stream handle. A level. The load path
  evaluates the same conjunction inline, so a connector off it serves neither
  loads nor offloads over the fast path. The degraded predicate is
  `sum(same_host_configured) - sum(same_host_fast_path) > 0`, which counts the
  connectors that should be on the fast path and are not. A connector that has
  failed but not yet reconnected still counts as on it until the reconnect
  releases its slab, and the fail-open counters cover that window. Every group
  connector shares one compute-stream map, so the two causes read apart:
  - `same_host_fast_path` at zero with `shared_regions_mapped` above zero is a
    missing compute-stream handle, which takes every group off at once. Loads go
    over NIXL to the co-located dKV, and so do offloads unless the shards span
    devices without a fabric to split them, in which case they are refused
    (`fail_open_count` kind `offload_refused_device_span`). Check the engine's
    stream wiring rather than dKV. If RDMA into the KV VRAM is refused as well,
    the connectors are refused instead and serve misses with their slabs still
    mapped.
  - Any other shortfall is at least one group whose slab did not map. That
    connector refuses NIXL to its co-located dKV and serves misses
    (`fail_open_count` kinds `step_lookup_degraded` or `presence_degraded` for
    its tier lookups, `prepare_load_degraded` for its loads, and
    `touch_degraded`) while it retries the mapping. On a hybrid model the
    summed `shared_regions_mapped` can stay above zero while one group is
    unmapped.
    `shared_mapping_wait_expired_count` says whether a lost race is why, and the
    connector's warning names any other cause.

Source: `engine-telemetry/src/metrics.rs` (`DkvConnectorMetrics`), fed from
`engine-dkv/src/manager.rs` (`spawn_metrics_exporter`); the underlying totals
are `dkv/dkv-connector/src/metrics.rs` (`ConnectorMetrics`), plus mach's own
touch and load-breaker counters (`engine-dkv/src/groups.rs`,
`engine-dkv/src/breaker.rs`). `shared_regions_mapped`, `same_host_configured`,
`same_host_fast_path` and `hints_held` are the exceptions. They are levels read
live off each connector (`Connector::shared_region_count`,
`Connector::same_host_configured`, `Connector::same_host_offload_path`) and off
the manager's hint table (`publish_hints_held`), not totals `ConnectorMetrics`
carries.

The connector's `group` label carries the KV class as a name (`full_attention`,
`sliding_window`). The dKV server's `dkv.pagemgr.*`, `dkv.store.*` and
`dkv.cache.*` per-group series use numeric attention-group IDs (`group="2"`).
Panels need a mapping from the engine's negotiated groups to correlate the
two sides on `group`.

A refused bring-up is silent in these series. dKV validates its group set
before connecting anything (a bad or repeated `GroupId`, a count that does not
match the model's KV cache groups), and on refusal the engine logs
`dKV bring-up failed; continuing without the external KV tier` and serves
without dKV — so every `dkv.connector.*` series is simply absent, exactly as
when the feature is off or the pod has not started.

The bring-up outcome has its own series instead. Every engine that configured
`--dkv-endpoint`, and a pipeline's stage 0, which runs in the coordinator's
process, records `max.dkv.tier.attached` (1 attached on every replica, 0 not)
and counts `max.dkv.tier.bring_up` tagged `outcome` (`attached`, `deferred`,
`refused`, `failed`) and `reason` (`attached`, `late` and `not-admitted` with a
`replica` tag, `prefix-caching-off`, `unkeyed-identity`, `no-unified-cache`,
`arena-memory`, `store-shards`, `replica-buffers` and `replica-mirrors` with a
`replica` tag, `fabric`, `handshake`, `mirror-copier`, `mirrors`,
`pipeline-stage`). An engine without a dKV endpoint records neither, so absence
means the tier was never asked for. Stages past stage 0 run in processes
without an exporter, so their outcome is only in their boot log
(`pipeline stage dKV bring-up failed`).

When dKV has no room for a replica at boot, as when the node has no free slice
yet, the engine serves from its own cache at once. It records
`outcome=deferred` (`reason=not-admitted`) once per such replica, with the
`replica` tag. `deferred` means at least one of the replica's connectors
deferred. A boot that deferred any replica records no boot `attached`, not
even for the replicas whose connectors all attached at boot. The first refusal
costs the boot one handshake, about 10 s of the control client's `NotReady`
retries. Every group and replica after it comes up without a handshake. Each
deferred replica's first connector retries the admission on its reconnect
cadence, with no deadline, as it does after a dKV restart: about one exchange
every 11 s per deferred replica while dKV refuses. The replica's other
connectors follow once it is admitted. Once every group of a replica has been
admitted once, the engine records `outcome=attached` with `reason=late` and
that `replica` tag. So the deferred and late counts reconcile per replica.
`max.dkv.tier.attached` reads 0 until the last deferred replica attaches and 1
from then on; a late attach never lowers it. A deferred replica's
`dkv.connector.*` series are exported from boot.

Only a `NotReady` refusal defers. When dKV first waits for host memory
(`BUILD_ROOM_WAIT`, 60 s), the default `MODULAR_DKV_HANDSHAKE_TIMEOUT_S` of
60 s runs out first, so the refusal reaches the client as a timeout and the
boot follows the admission budget as below. It defers, after about 60 s, only
with that timeout raised above about 61 s. A wrong endpoint or a dKV that is
down at boot is retried within the admission budget (10 minutes) as before,
provided the control client connects, and then the engine records
`outcome=failed` with `reason=handshake` and serves without the tier until a
restart. So does a refusal that no retry lifts, such as a layout dKV rejects,
but only on the boot's first handshake. A connector deferred after it asks dKV
only through its reconnects, which keep the replica `deferred` whatever dKV
answers.

### Reading the load breaker

Mach bounds a whole round's dKV lookups at `--dkv-load-timeout-ms` (`0`, the
flag's own default, keeps the built-in 500 ms — an order of magnitude below
dKV's own 5 s per-RPC serving timeout) and opens a per-engine circuit breaker
after a run of degraded rounds, so a dKV outage costs a bounded number of waits
instead of one per round. While the breaker is open, loads are served as plain
cache misses.

The trip threshold and the cooldown have flags too:
`--dkv-load-breaker-failure-threshold` (default 3) and
`--dkv-load-breaker-cooldown-ms` (default 10 s, sized for a dKV pod
replacement, not for a dKV that answers slowly under load). Unset, each keeps
its default in `engine-dkv/src/breaker.rs`. A pipeline's stages take all three
from `engine-cli pipeline`. The breaker is a stopgap: it goes away once dKV
reports a serving timeout as a degraded plan, and its flags then become
no-ops. Rounds are scored, not counted consecutively: a degraded round adds
`DEGRADED_WEIGHT` (2) to a failure score, a healthy round subtracts
`HEALTHY_WEIGHT` (1) rather than clearing it, and the breaker trips when the
score reaches the threshold times the degraded weight. At the default of 3,
three degraded rounds in a row trip it, and so does a dKV that alternates
degraded and healthy rounds; a cold-round rate over one in three trips it
permanently. The threshold must be at least 1, which trips on the first
degraded round. A cooldown of 0 probes on the next round. Whatever the
cooldown, the probe keeps the breaker open until it answers, for up to the
load timeout, so rounds that arrive meanwhile still skip dKV.

A pipeline exports these counters for stage 0 only: stages past it run as
separate processes with no metrics exporter. Every stage logs
`dKV load breaker opened` at WARN and `dKV load breaker closed` at INFO to the
pod's shared output, but the lines name neither the stage nor the share, so
they show that some stage's breaker opened, not which.
`ORPHAN_DRAIN_INTERVAL` (5 s, `engine-dkv/src/manager.rs`) has no knob; it
bounds how long a parked engine holds the dKV pins of a dropped plan — a lookup
that landed after mach stopped waiting for it, or a healthy round whose joint
truncated to 0.

Mind the units: `load_timed_out`, `presence_unanswered` and `load_lookup_lost`
count GROUP LOOKUPS (one per non-empty KV group per round, and one per tier
lookup), while `load_breaker_skipped` counts
REQUESTS. They share the `fail_open_count` instrument but are not comparable
numerators.

A tripped breaker is invisible in the hit rate — it looks exactly like a cold
dKV — so read these together:

- `fail_open_count{kind="load_timed_out"}` rising: dKV is answering too slowly
  to use. It is the leading signal, but it does NOT mean dKV is unreachable:
  once the heartbeat poller flips health, Mach declines the group lookup
  before entering the connector and the round records as healthy. A fully-down
  dKV shows up as `fail_open_count{kind="step_lookup_degraded"}`, or
  `presence_degraded` (the tier lookup) and `prepare_load_degraded` (the load's
  lease) if the call reaches the connector, with `load_timed_out` flat. A
  lookup whose request carries a hint while the connector has a peer attached,
  the usual case in production, does reach the connector, so an outage there
  shows in those two kinds and `peer_round_while_degraded_count` rather than
  `step_lookup_degraded`. Load and save declines use `step_load_degraded` and
  `step_save_degraded`. A rising `load_timed_out` is the in-between state:
  reachable, too slow.
- `fail_open_count{kind="presence_unanswered"}` rising: the co-located dKV
  timed out a tier lookup's presence query, answered it `NotReady`, or never
  received it. The query gives up at the connector's 250 ms presence bound
  whatever `--dkv-load-timeout-ms` says, so this is the tier lookup's
  `load_timed_out`: each degrades its round, and a run of them opens the
  breaker. A peer doing the same is not counted, since the co-located dKV
  answers for it.
- `fail_open_count{kind="presence_shed"}` rising: the co-located dKV is shedding
  tier lookups' presence queries rather than queue them, which it does behind a
  share build or whenever its light lane's parked queue, shared with touches,
  is full. Each is a miss, but a shed is dKV under load rather than down, so it
  leaves the breaker alone. With `--dkv-retry-shed-presence`, only a query shed
  on its retry too counts here. The dKV server counts the first in
  `dkv.reader_operations_shed{operation="presence"}` and the second in
  `dkv.rpc.operations_shed`.
- `fail_open_count{kind="presence_unsupported"}` rising: the co-located dKV
  predates presence, as one rolled back past it does, so every tier lookup
  misses while its round reads healthy and the breaker stays closed. The engine
  also warns once per connector. A hinted peer that predates presence is not
  counted, since the co-located dKV answers for it.
- `fail_open_count{kind="load_lookup_lost"}` rising: a lookup task died without
  a plan. That is a mach bug, not a dKV one — it also trips the breaker, so
  check it before blaming the store.
- `load_breaker_transition_count{transition="trip"}`: dKV loads are now being
  skipped entirely. Expect the hit rate to drop to the local (G0) share.
- `load_breaker_open`: whether the breaker is open right now. Read this rather
  than `trips - closes`, which is wrong as soon as one export is missed.
- `load_round_max_ms`: the slowest round every group answered, per export
  interval — the exporter takes and clears it, so one early spike does not pin
  it (read it as a max over the window, not a level). The gauge truncates to
  whole milliseconds, so `0` means no answered round reached 1 ms in that
  interval, which includes the case where none was answered — over a unix socket
  a healthy interval can read `0` either way. Well under the budget while
  `load_timed_out` rises means dKV is stalling; up against the budget means it
  is too tight for this workload's cold rounds. A round that hit the deadline
  waited it out by construction, so it is excluded — this gauge is the only
  thing that tells stalling and a too-tight budget apart.
- `fail_open_count{kind="load_breaker_skipped"}`: requests that never called
  dKV — the outage's blast radius, and an upper bound on it, since a request
  already ineligible for reuse would have got a 0 joint anyway.
- `probe` without a following `close`: dKV has not recovered yet. Recovery is
  automatic — one probe per cooldown window — so a stuck `probe`/no-`close`
  pattern points at dKV rather than mach. One caveat: a probe against a
  connector the heartbeat has already marked degraded declines before locking,
  which records as healthy and closes, unless it is hinted with a peer
  attached, in which case the peers answer it. A dKV that is fully down
  therefore reads `load_breaker_open = 0`; confirm against
  `fail_open_count{kind="step_lookup_degraded"}`,
  `fail_open_count{kind="presence_degraded"}` and
  `fail_open_count{kind="prepare_load_degraded"}` before calling it recovered.

## `mach.memory.*` (startup transient reserve)

The two gauges `mach.memory.transient_reserve` and `mach.memory.transient_peak`
(Prometheus `mach_memory_transient_reserve_bytes` and
`mach_memory_transient_peak_bytes`) described the previous sizer's measured
transient profile and are **not emitted** over the unified KV pool, which the
memory ledger sizes. The sizing decision is the `unified KV pool sized` line of
the `max.engine.memory` target (pool GiB, `H`, `M`, the ledger's claims and the
leaves) and the `max.kv.pool_bytes` gauge. The `max.engine.memory`
startup logs also include per-device phase observations; see
[GPU memory](gpu-memory.md#what-the-engine-actually-used).

## `max.graph_capture.*` (device graph capture / replay metrics)

Fires from the real capture/replay call sites: the main-model
`GraphCaptureManager` in `Executor::execute`, and the fused spec adapters'
captured replays in `RuntimeSpecStepExecutor::execute_step`. The MiniMax-M3
MTP, MiniMax-M3.1 DSpark and GLM-5.3-Flash MTP adapters also count their
captures and evictions after boot. The two paths are
mutually exclusive per request (see `Executor::spec_owns_capture`); `path`
distinguishes which one produced a given sample.

| Instrument (OTel)                        | Prometheus name                                | Type    | Meaning                                                                                           |
|------------------------------------------|------------------------------------------------|---------|---------------------------------------------------------------------------------------------------|
| `max.graph_capture.replay_outcome_count` | `max_graph_capture_replay_outcome_count_total` | counter | Replay attempts during decode (labels `path` ∈ `main`/`spec`, `outcome` ∈ `hit`/`miss`).          |
| `max.graph_capture.padded_rows`          | `max_graph_capture_padded_rows_total`          | counter | Inert rows replayed to pad a decode batch up to a larger captured graph (label `path`).           |
| `max.graph_capture.captured_count`       | `max_graph_capture_captured_count`             | gauge   | Number of graphs captured during warmup (label `path`). Mirrors `Engine::graph_captured_count()`. |
| `max.graph_capture.lifecycle_count`      | `max_graph_capture_lifecycle_count_total`      | counter | On-demand captures and evictions (labels `path`, `event` ∈ `captured`/`evicted`).                 |

Source: `engine-telemetry/src/metrics.rs` (`GraphCaptureMetrics`).

## `max.eplb.*` (expert-parallel load balance)

Recorded by the EPLB load collector thread each time a row lands in the
expert-load window, which is every `stat_interval_steps` steps (default 100)
once the engine runs `--eplb` on a profiled export with `runtime.report` set
to `prometheus` or `both`. The default `log` writes the per-layer window to
the log and never touches these gauges. Each gauge summarizes the rolling
window of `window_steps` steps (default 1000) over the MoE layers only; dense
layers count nothing and would read as balanced. Per-layer values stay out of
`/metrics` on purpose: a pod exports six series, not one per layer, and the
per-layer detail is on `GET /debug/eplb/stats` and in the log line. See
[expert-load counting](expert-parallelism.md#expert-load-counting).

| Instrument (OTel)                        | Prometheus name                    | Type    | Meaning                                                                                                          |
|------------------------------------------|------------------------------------|---------|------------------------------------------------------------------------------------------------------------------|
| `max.eplb.balancedness`                  | `max_eplb_balancedness`            | gauge   | Mean over MoE layers of mean-over-max routed tokens per GPU, in (0, 1]; 1 is an even spread.                     |
| `max.eplb.max_gpu_imbalance`             | `max_eplb_max_gpu_imbalance`       | gauge   | The worst MoE layer's max-over-mean routed tokens per GPU: the number a rebalance is meant to move.              |
| `max.eplb.max_expert_imbalance`          | `max_eplb_max_expert_imbalance`    | gauge   | The worst MoE layer's max-over-mean routed tokens per logical expert: the skew a placement absorbs.              |
| `max.eplb.window_rows` (intervals)       | `max_eplb_window_rows`             | gauge   | Stat intervals the window holds; climbs to `window_steps / stat_interval_steps` after a start or a reset.        |
| `max.eplb.window_routed_tokens` (tokens) | `max_eplb_window_routed_tokens`    | gauge   | Tokens routed through the window.                                                                                |
| `max.eplb.readings_dropped`              | `max_eplb_readings_dropped_total`  | counter | Tally readings the window never received, tagged `reason` ∈ `queue_full`/`device`/`invalid`.                     |

In Datadog, through the engine's OpenMetrics check, the gauges are read bare
(`mach_engine.max_eplb_max_expert_imbalance` is the one to chart first) and
the counter at `mach_engine.max_eplb_readings_dropped.count`; through the
OTLP push they keep their dotted names. The gauges have no series until the
first row lands, two stat intervals after warm-up, and none at all under
`report: log`. The counter is registered at zero for every `reason` when the
collector starts, so a flat zero is health and a missing series means the
engine is not profiling expert load or the scrape broke.

Source: `engine-telemetry/src/metrics.rs` (`EplbMetrics`), recorded from
`engine-core/src/eplb/collector.rs`.

## `max.disagg.*` (prefill/decode disaggregation)

An export engine reports its leases, an import engine its imports; an engine
with no `--disagg-role` reports none. See [disaggregation](disaggregation.md).

| Instrument (OTel)                           | Prometheus name                                     | Type      | Meaning                                                                                                                                                                                                                                                                |
|---------------------------------------------|-----------------------------------------------------|-----------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `max.disagg.export_leases`                  | `max_disagg_export_leases`                          | gauge     | Exports holding pages for a reader right now.                                                                                                                                                                                                                          |
| `max.pipeline.held_seats`                   | `max_pipeline_held_seats`                           | gauge     | `engine-cli pipeline` only: seats whose request finished computing but whose stages still hold its pages for a reader or a dKV store.                                                                                                                                  |
| `max.pipeline.minting_exports`              | `max_pipeline_minting_exports`                      | gauge     | `engine-cli pipeline` only: exports the stages are still minting, with no joined handle yet. Held exports start once it exists.                                                                                                                                        |
| `max.pipeline.held_oldest_age` (ms)         | `max_pipeline_held_oldest_age_milliseconds`         | gauge     | `engine-cli pipeline` only: age of the oldest published export some stage still holds, from its handle's publication; 0 when none. Rises while a stage stalls.                                                                                                         |
| `max.pipeline.held_stage_requests`          | `max_pipeline_held_stage_requests`                  | gauge     | `engine-cli pipeline` only: published exports a stage still holds, label `stage`. The coordinator reads every stage's releases from its own poll, so stages need no metrics exporter.                                                                                  |
| `max.pipeline.held_tokens`                  | `max_pipeline_held_tokens`                          | gauge     | `engine-cli pipeline` only: prompt tokens of the exports some stage still holds. Logical: shared prefix pages are not deduplicated and it is not pinned KV bytes.                                                                                                      |
| `max.pipeline.export_hold` (ms)             | `max_pipeline_export_hold_milliseconds`             | histogram | `engine-cli pipeline` only: publication to the last stage releasing the export, label `outcome`: `published` or `abandoned` (cancelled first). An expired stage lease shows as a long hold.                                                                            |
| `max.disagg.export_lease_outcome`           | `max_disagg_export_lease_outcome_total`             | counter   | Settled export leases, label `outcome`: `released_read` (every device's read), `released_drop` (the reader gave up), `released_rpc` (the router), `expired`.                                                                                                           |
| `max.disagg.import_outcome`                 | `max_disagg_import_outcome_total`                   | counter   | Finished imports, label `outcome`: `landed`, `cancelled`, `shed` (no pages within the admission wait under `--disagg-import-shed`), or the failure that sent the request to a local prefill (`timed_out`, `layout_mismatch`, `lease_expired`, …).                      |
| `max.disagg.import_bytes` (By)              | `max_disagg_import_bytes_total`                     | counter   | KV bytes landed by imports, summed over devices.                                                                                                                                                                                                                       |
| `max.disagg.import_tokens` (tokens)         | `max_disagg_import_tokens_total`                    | counter   | Prompt tokens transferred on landed imports; combine with `import_reused_tokens` for the reuse rate.                                                                                                                                                                   |
| `max.disagg.import_reused_tokens` (tokens)  | `max_disagg_import_reused_tokens_total`             | counter   | Decoder-resident prompt tokens reused on landed imports only; failed imports and local fallback do not count.                                                                                                                                                          |
| `max.disagg.import_reuse_decision`          | `max_disagg_import_reuse_decision_total`            | counter   | Started imports by `reason`: `reused`, `flag_off`, `connector_no_suffix`, `bypass_policy` (caching disabled or non-shared policy), or `no_hit`.                                                                                                                        |
| `max.disagg.import_refusals`                | `max_disagg_import_refusals_total`                  | counter   | Import start attempts refused, counted each scheduler pass, by `replica` and `check`: `can_admit_import` (page gate with the decode reserve), `admit_import_reserving` (page claim), `missing_request`; `replica="none"` for a skip: `head_of_line`, `no_decode_seat`. |
| `max.disagg.import_expiries`                | `max_disagg_import_expiries_total`                  | counter   | Imports that waited out the admission wait, by `cause`: the last `check` that refused them, `head_of_line`, `no_decode_seat`, or `never_held`.                                                                                                                         |
| `max.disagg.import_read_duration` (ms)      | `max_disagg_import_read_duration_milliseconds`      | histogram | From queueing an import's reads to their landing; `import_bytes` over its sum is the achieved rate.                                                                                                                                                                    |
| `max.disagg.import_queue_wait` (ms)         | `max_disagg_import_queue_wait_milliseconds`         | histogram | From an import's arrival to queueing its reads: validation, pages and a decode seat.                                                                                                                                                                                   |
| `max.disagg.import_land_duration` (ms)      | `max_disagg_import_land_duration_milliseconds`      | histogram | From an import starting (pages claimed, reads queued) to its reads landing: the wait behind other posts, the posts and the wire.                                                                                                                                       |
| `max.disagg.post_queue_wait` (ms)           | `max_disagg_post_queue_wait_milliseconds`           | histogram | From queueing one device's read to its post worker starting it: the wait behind earlier posts on that device. Label `class`: `kv` or `media`.                                                                                                                          |
| `max.disagg.post_duration` (ms)             | `max_disagg_post_duration_milliseconds`             | histogram | A device worker's time to cut and post one read, off the engine loop, label `class`. A post of 100 ms or more also logs `slow post on a device worker`.                                                                                                                |
| `max.disagg.post_descriptors`               | `max_disagg_post_descriptors`                       | histogram | Descriptors in one posted device read, after region cuts, label `class`.                                                                                                                                                                                               |
| `max.disagg.post_queue_depth`               | `max_disagg_post_queue_depth`                       | gauge     | Reads queued for a device's post worker, label `device`.                                                                                                                                                                                                               |
| `max.disagg.peer_attach_duration` (ms)      | `max_disagg_peer_attach_duration_milliseconds`      | histogram | Attaching an exporter, label `warm`: true when an idle attachment was revived, false when the exporter's agents reloaded; label `class`.                                                                                                                               |
| `max.disagg.handle_bytes` (By)              | `max_disagg_handle_bytes`                           | histogram | Size of each minted handle.                                                                                                                                                                                                                                            |
| `max.disagg.reservation_outcome`            | `max_disagg_reservation_outcome_total`              | counter   | Decoder answers to import reservations, label `outcome`: `granted`; a refusal reason, which the `RESOURCE_EXHAUSTED` message also names (`no_seat`, `no_kv_budget`, `no_kv_pages`, `replica_closed`, `queue_full`, `proof_cap`, `duplicate`); or `invalid`. See below. |
| `max.disagg.reservation_fast_refusal`       | `max_disagg_reservation_fast_refusal_total`         | counter   | Reservations a decoder refused `no_seat` on the RPC thread from its published seats, without queueing the ask to the scheduler. Each is also a `reservation_outcome` `no_seat`; the difference is the scheduler's own `no_seat` refusals.                              |
| `max.disagg.served_whole_admitted`          | `max_disagg_served_whole_admitted_total`            | counter   | Whole requests (plain generates) entering an import-role engine's scheduler. An import that falls back to a local prefill arrived as an import and is not counted.                                                                                                     |
| `max.disagg.whole_prefill_shed`             | `max_disagg_whole_prefill_shed_total`               | counter   | Whole prefills an import-role engine ended with `RESOURCE_EXHAUSTED` because they would pass `--disagg-whole-prefill-budget-tokens`, label `source`: `served_whole` or `import_fallback`.                                                                              |
| `max.disagg.live_reservations`              | `max_disagg_live_reservations`                      | gauge     | Granted reservations not yet consumed, released or expired, label `replica`. Unplaced grants all report under `replica="0"`; use `unconsumed_grants` for the node total.                                                                                               |
| `max.disagg.reservation_terminal`           | `max_disagg_reservation_terminal_total`             | counter   | Issued decoder grants by how they ended, label `outcome`: `consumed`, `released` (explicit release or unused-grant retirement), `expired`. One per grant; a late consume of an expired grant adds none.                                                                |
| `max.disagg.reservation_lifetime` (ms)      | `max_disagg_reservation_lifetime_milliseconds`      | histogram | Grant issue to its end, label `outcome` as above. `consumed` ends at the import's admission, before the KV read starts, not at landing. `expired` ends at the lease deadline.                                                                                          |
| `max.disagg.unconsumed_grants`              | `max_disagg_unconsumed_grants`                      | gauge     | Grants issued and not yet consumed, released or expired, whole engine. Has no `replica` label: a grant has no replica until its import starts.                                                                                                                         |
| `max.disagg.oldest_grant_age` (ms)          | `max_disagg_oldest_grant_age_milliseconds`          | gauge     | Age of the oldest unconsumed grant, 0 when none. Rises while grants stall, when no lifetime samples complete.                                                                                                                                                          |
| `max.disagg.pending_imports`                | `max_disagg_pending_imports`                        | gauge     | Imports held before generation, label `phase`, one each: `grant` (not consumed), `queued` (consumed, waiting to plan or for pages and a seat), `reading` (KV in flight), `landed` (waiting to activate).                                                               |
| `max.disagg.pending_import_tokens`          | `max_disagg_pending_import_tokens`                  | gauge     | Prompt tokens the imports of a `phase` deliver (all but each prompt's last). Logical demand, not allocated KV bytes; output pricing is not included.                                                                                                                   |
| `max.disagg.pending_import_oldest_age` (ms) | `max_disagg_pending_import_oldest_age_milliseconds` | gauge     | Longest wait in a `phase`, 0 when empty; rises with no completed samples. A consumed import not yet planned has no stamp and does not age.                                                                                                                             |
| `max.disagg.reserved_import_seats`          | `max_disagg_reserved_import_seats`                  | gauge     | Decode seats imports hold: granted, consumed and waiting, reading or landed. The scheduler's own count, so these are the seats a local request cannot take.                                                                                                            |
| `max.disagg.output_reserve_mode`            | `max_disagg_output_reserve_mode`                    | gauge     | 1 while `--disagg-import-output-reserve` is `incremental`, 0 in `full`, label `startup_mode` (the flag, which a runtime downgrade does not change). Set at startup and at a downgrade.                                                                                 |

Encoder reads share the post workers with KV reads, so `post_queue_wait`,
`post_duration`, `post_descriptors` and `peer_attach_duration` mix both
classes. A query or monitor written before the `class` label existed keeps
its KV-only meaning only with `class="kv"` added.

Each `reservation_outcome` is counted at the site that decides it:
`queue_full` when the scheduler's control queue is full at a reserve, `invalid`
for a malformed ask or a role without imports in the scheduler and for the
reservation RPC's `INVALID_ARGUMENT` geometry refusals, `no_seat` also on the
reservation RPC when the decoder's published seats are full (see
[decoder reservations](disaggregation.md#decoder-reservations)), and the rest
in the scheduler's grant. A consume refused by a full queue is not counted: its
reservation already counted as `granted`. `no_kv_budget` and `replica_closed`
are `incremental` mode's and stay zero in `full`. Refusals also log
[`engine::kv_reserve`][kv-reserve] lines.

[kv-reserve]: instrumentation.md#enginekv_reserve-decoder-reservation-refusals-always-on

Source: `engine-telemetry/src/metrics.rs` (`DisaggMetrics`).

`engine-cli pipeline` serves `/metrics` from its coordinator on
`--metrics-address` too. It records `max.scheduler.num_requests_running` as
seats in use and `max.scheduler.num_requests_queued` as arrivals waiting for
a seat, and `max.pipeline.held_seats` and the other export-retention
gauges above, once a second. A held export counts every stage that has not
yet released it, so stage 0 releasing early does not hide a stage 7 that still
holds it. The tables report held prompt tokens, not pinned KV bytes: the pool
does not expose per-request page ownership, so physical attribution is an open
gap. It also records
the prefix-cache outcome of each request once its prefix is resident, with the
scheduler's `max.cache.hits` (`tier` `g0` for the pool's cache, `external` for
pages the stages' dKV tiers loaded), `max.cache.misses` and
`max.cache.hit_rate`. The hit is the coordinator's matched prefix, not a
per-stage sum, and a failed tier load counts as the resident prefix it rolled
back to. Stage 0 runs in the coordinator, so its export instruments land there;
later stages are separate processes and export nothing.

## `max.pipeline.*` admission backlog

The pipeline coordinator reports what waits behind its
[active-seat cap](pipeline-parallelism.md#admission), so a router or a
dashboard can tell prefill backlog from decode backlog. It sets the gauges once
a second; it counts the evictions at seating and the refusals where they
happen, and records the histograms and the lookup counter once per request.
Every series carries the standard `model` attribute.

| Instrument (OTel)                              | Prometheus name                                  | Type      | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
|------------------------------------------------|--------------------------------------------------|-----------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `max.pipeline.active_seats`                    | `max_pipeline_active_seats`                      | gauge     | Requests counted against the cap: loading their prefix, computing, or minting their export. Published exports a decoder has yet to read are not counted (`held_seats` counts them).                                                                                                                                                                                                                                                                                                                                                                                                   |
| `max.pipeline.active_seat_cap`                 | `max_pipeline_active_seat_cap`                   | gauge     | `--pp-active-seats`, or the compiled seat count when unset.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `max.pipeline.queued_requests`                 | `max_pipeline_queued_requests`                   | gauge     | Requests accepted and not yet seated: in the submission channel, awaiting the stages' dKV lookup, or waiting for a seat. They hold no KV pages.                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `max.pipeline.queued_tokens` (tokens)          | `max_pipeline_queued_tokens`                     | gauge     | Prompt tokens of the queued requests.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `max.pipeline.queued_uncached_tokens`          | `max_pipeline_queued_uncached_tokens`            | gauge     | Prompt tokens of the queued requests past their arrival-time prefix hit: the device pages on arrival, joined with the dKV pages once the stages answer the lookup. While it is in flight, the [expected share](pipeline-parallelism.md#load-delay-budget) of the tokens past the device pages. Without a dKV tier, the whole prompt.                                                                                                                                                                                                                                                  |
| `max.pipeline.queued_oldest_age` (ms)          | `max_pipeline_queued_oldest_age_milliseconds`    | gauge     | Age of the oldest queued request, from submission; 0 when none is queued.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `max.pipeline.undispatched_seats`              | `max_pipeline_undispatched_seats`                | gauge     | Active requests with no ticket dispatched yet, those loading their prefix included. A value that stays above 0 while the ticket window has room points at slow dKV loads.                                                                                                                                                                                                                                                                                                                                                                                                             |
| `max.pipeline.drain_rate` (tokens/s)           | `max_pipeline_drain_rate_per_second`             | gauge     | Prompt tokens the pipeline computes per busy second (a second with a ticket in flight, so light load does not read as low capacity): a 10 s moving average over committed chunks, without cached or loaded tokens. Idle time keeps the last value; 0 until the first chunk commits.                                                                                                                                                                                                                                                                                                   |
| `max.pipeline.saturated_drain_rate` (tokens/s) | `max_pipeline_saturated_drain_rate_per_second`   | gauge     | Work (uncached prompt tokens plus each request's overhead) computed per second the ticket window is full: the capacity load-delay predictions price at (see [load-delay budget](pipeline-parallelism.md#load-delay-budget)). Held between saturations, decaying with a six-hour half-life toward the busy-second rate; 0 until the window first fills.                                                                                                                                                                                                                                |
| `max.pipeline.tickets_in_flight`               | `max_pipeline_tickets_in_flight`                 | gauge     | Work tickets in flight, at most `--window`, sampled once a second. A full window is what the saturated rate measures.                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `max.pipeline.tier_saves_paused`               | `max_pipeline_tier_saves_paused`                 | gauge     | 1 while the coordinator has paused staging dKV saves after a stage faulted a tier call, 0 while saves run. A pause lasts 30 s to 10 min; one held for long means a stage keeps faulting.                                                                                                                                                                                                                                                                                                                                                                                              |
| `max.pipeline.decoder_share_lookups` (lookups) | `max_pipeline_decoder_share_lookups_total`       | counter   | Leaf lookups a pipeline stage asked of a decoder's dKV share (`--dkv-decoder-share`), by `outcome` (`answered`, `unanswered`). A share that never attaches, such as one whose hash went stale when the decoder was rebuilt, counts only `unanswered`.                                                                                                                                                                                                                                                                                                                                 |
| `max.pipeline.tier_lookup_pages` (pages)       | `max_pipeline_tier_lookup_pages_total`           | counter   | Leaf pages of PP dKV lookups by `price`: `asked`, `joint` (held by every stage, what admission uses) and `best_stage` (held by the stage holding the most). `best_stage` less `joint` is what needing every stage cost.                                                                                                                                                                                                                                                                                                                                                               |
| `max.pipeline.tier_lookup_stage_pages` (pages) | `max_pipeline_tier_lookup_stage_pages_total`     | counter   | The same pages per `stage`: `answer="held"` counts what the stage held, `answer="unanswered"` the pages of lookups it did not answer in 2 s. The stage furthest below `best_stage` is the one costing the joint.                                                                                                                                                                                                                                                                                                                                                                      |
| `max.pipeline.tier_load_pages` (pages)         | `max_pipeline_tier_load_pages_total`             | counter   | Leaf pages of the PP dKV loads the coordinator posted to every stage.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `max.pipeline.tier_load_stage_pages` (pages)   | `max_pipeline_tier_load_stage_pages_total`       | counter   | The same pages per `stage`, as the stage reported them: `outcome="landed"` counts what it landed, `outcome="short"` the pages of a failed load it did not land. `tier_load_pages` less a stage's two is what that stage has not reported: loads still in flight, and loads it never reports (its load call failed, or it stalled past the pool's cordon deadline). A stage's `landed` is its own run; per leaf, the shortest run across stages decides how far the load lands. The label is `outcome`, not `tier_lookup_stage_pages`' `answer`, since a stage's report is an outcome. |
| `max.pipeline.queued_evicted_pages` (pages)    | `max_pipeline_queued_evicted_pages_total`        | counter   | Prefix pages that were device hits when a request arrived, so its dKV lookup skipped them, and fell outside its hit by seating because one of them was evicted meanwhile (a reset counts too): it recomputes them. Prefix-chain pages of `page_size` tokens; dKV pages past them, recomputed as well, are not counted.                                                                                                                                                                                                                                                                |
| `max.pipeline.queued_evicted_requests`         | `max_pipeline_queued_evicted_requests_total`     | counter   | Seated requests that lost at least one such page.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `max.pipeline.admission_refusals`              | `max_pipeline_admission_refusals_total`          | counter   | Requests refused for capacity, label `reason`: `queue_full` and `over_budget` (at submission, before a stream), `over_budget_after_lookup` (once the arrival-time lookup priced it, before any compute), `queue_overflow` (accepted, then refused in the loop with no room to wait), or `never_fits` (more pages than the pool holds).                                                                                                                                                                                                                                                |
| `max.pipeline.predicted_load_delay` (ms)       | `max_pipeline_predicted_load_delay_milliseconds` | histogram | A request's predicted load delay as it reaches the waiting list: the work ahead over the drain rate plus its share of the ticket window (see [load-delay budget](pipeline-parallelism.md#load-delay-budget)). Label `outcome`: `queued` or `refused` (over the budget). Recorded once a rate prices it, budget or not; not for refusals at submission.                                                                                                                                                                                                                                |
| `max.pipeline.load_delay` (ms)                 | `max_pipeline_load_delay_milliseconds`           | histogram | A request's realized load delay, from its arrival at the engine to its first dispatch: what the `queued` predictions estimate. Recorded once per dispatched request, priced or not.                                                                                                                                                                                                                                                                                                                                                                                                   |
| `max.pipeline.lookup_uncached_tokens` (tokens) | `max_pipeline_lookup_uncached_tokens_total`      | counter   | Uncached prompt tokens of the requests whose dKV lookup answered, label `price`: `device` (past the device-resident prefix alone, as found on arrival) or `joint` (repriced with the stages' dKV presence). Both count when the answer arrives.                                                                                                                                                                                                                                                                                                                                       |
| `max.pipeline.prefix_load_wait` (ms)           | `max_pipeline_prefix_load_wait_milliseconds`     | histogram | From a seated request posting its prefix load to the stages' dKV tiers to the load settling, landed or rolled back. Recorded once per request that loaded; a request with nothing to load records none.                                                                                                                                                                                                                                                                                                                                                                               |

The eviction counter measures the cost of waiting with a dKV tier: the lookup
runs once, on arrival, and does not ask the stages for pages the device holds.
It counts with a dKV tier only, since without one nothing is looked up on
arrival. A request alone in a pool too small for its whole hit settles on a
shallower one, and counts that as lost too.

The last three instruments check the prediction against what happened:

- Compare `max.pipeline.load_delay` with the `queued` series of
  `max.pipeline.predicted_load_delay`. The realized histogram also holds
  requests no rate priced, and none that were cancelled or refused before
  their first dispatch.
- `joint` over `device` of `max.pipeline.lookup_uncached_tokens`, as rates
  over a window, is the fraction of the device-only tokens left once the
  stages answered: 1 when the dKV tier added nothing. The coordinator prices
  a lookup in flight at its own estimate of this ratio, an exponential
  average over answered lookups. A request with nothing to ask the stages
  counts in neither.
- `max.pipeline.prefix_load_wait` is the part of a request's load delay spent
  loading its prefix. A request cancelled while it loaded is recorded too.

## `max.pipeline.prefill_*` (export prompt readiness)

The pipeline coordinator records these histograms once per KV-export request
when it observes the final prompt commit across every stage, before starting
export-handle creation. Recording is always on, and the histograms carry the
standard `model` attribute. Ordinary generation, including one-token
`--prefill-only` requests, does not contribute.

Both instruments use milliseconds and the latency bucket ladder from 0.5 ms
through approximately 17 minutes. The Prometheus families expose `_bucket`,
`_count`, and `_sum` samples.

| OTel instrument                  | Prometheus family                             | Interval                                                        |
|----------------------------------|-----------------------------------------------|-----------------------------------------------------------------|
| `max.pipeline.prefill_ttft`      | `max_pipeline_prefill_ttft_milliseconds`      | Engine receipt to prompt readiness.                             |
| `max.pipeline.prefill_execution` | `max_pipeline_prefill_execution_milliseconds` | First successful pipeline dispatch to the same readiness event. |

Prefill TTFT includes request preparation, admission, dKV lookup and restore,
scheduler queueing, and prompt execution. Trackerless submissions start at
submission instead of service receipt. Execution includes communication and
gaps between chunks; it measures elapsed pipeline time, not GPU kernel time.
If readiness requires no dispatch, TTFT still records its elapsed time and
execution is absent. Current prefix-cache admission always leaves a suffix
to execute.

These metrics describe prompt readiness: exports generate no token and do
not acquire a generic TTFT or decode timestamp. Export-handle creation,
decoder KV import, and decode are outside both intervals. A cancellation or
failure before readiness records nothing; one after readiness preserves the
observation. Compare with queue depth, cancellation counts, and failure counts.

Display "Prefill readiness latency" alongside execution, scoped to prefill
coordinator pods. Do not subtract independent percentiles to estimate queue
latency. A metrics collector can rename these families or convert histograms;
check its mapping and units before writing queries.

## `max.pipeline.tier_*` (PP dKV tier rounds)

The pipeline coordinator asks every stage for each dKV lookup and load, and
waits for the slowest stage (see
[External KV tier](pipeline-parallelism.md#external-kv-tier)). These
histograms time those rounds on the coordinator. Recording is always on, the
histograms carry the standard `model` attribute, and they use milliseconds and
the latency bucket ladder.

| OTel instrument                  | Prometheus family                             | Interval                                                                                                |
|----------------------------------|-----------------------------------------------|---------------------------------------------------------------------------------------------------------|
| `max.pipeline.tier_lookup_round` | `max_pipeline_tier_lookup_round_milliseconds` | A lookup sent to every stage until the last answer, or the 2 s lookup timeout.                          |
| `max.pipeline.tier_load_round`   | `max_pipeline_tier_load_round_milliseconds`   | A load posted to every stage until the last stage accepted it.                                          |
| `max.pipeline.tier_load_settle`  | `max_pipeline_tier_load_settle_milliseconds`  | A load posted until a poll round reports it terminal on every stage. Unreported loads are not recorded. |

A stage serves loads, saves and exports on its execution thread, so their
rounds last until the slowest stage's thread reaches a gap between plan steps;
lookups and polls run on each stage's tier thread. Stages past the first
run as processes with no metrics exporter; `MACH_CLAIM_PROBE=1` makes each one
log its `pp.tier.queue.*` (wait for the thread) and `pp.tier.serve.*` (time
serving) probes per call kind (see [diagnostics](diagnostics.md)).

## `max.spec_decode.*` (speculative-decode acceptance metrics)

Recorded once per attempted spec (decode) batch from the scheduler's
`advance()`, derived from the sampled tokens (a committed spec row samples
`accepted + 1` tokens) — a real per-batch distribution, not a cumulative
average. This is the OTel counterpart to the `engine::spec_stats` /
`MACH_ENGINE_SPEC_STATS` shutdown summary below; use these for continuous
dashboards and the env-var toggle for an ad hoc run summary. Under spec
overlap the two differ slightly: these drop the row of a request that ended
while its next step was in flight, and `spec_stats` counts it.

The adaptive-width instruments in the table below are the exception. The
plan pair (`verify_width`, `width_switch_count`) records once per
constructed spec-eligible decode step in `construct_batch()` (adaptive flag
on only), and a construct that returns no step records nothing. The
executed pair (`executed_verify_width`, `row_verify_length`) records from
`advance()` once per committed verify step whose result carries the graph's
per-row verify lengths, over its committed verify rows: prefill and padding
rows are excluded, and a step without lengths records nothing.

| Instrument (OTel)                                        | Prometheus name                                | Type      | Meaning                                                                                                            |
|----------------------------------------------------------|------------------------------------------------|-----------|--------------------------------------------------------------------------------------------------------------------|
| `max.spec_decode.avg_acceptance_length` (tokens)         | `max_spec_decode_avg_acceptance_length`        | histogram | Mean accepted draft length per kept row of a spec decode batch (a row whose request is still active).              |
| `max.spec_decode.acceptance_rate_per_position` (percent) | `max_spec_decode_acceptance_rate_per_position` | histogram | Per-position draft acceptance rate (percent of rows accepting the draft), tagged `position`.                       |
| `max.spec_decode.eligibility_count`                      | `max_spec_decode_eligibility_count_total`      | counter   | Constructed batches by spec eligibility, tagged `reason` (see below). Emitted for every batch, not just spec ones. |
| `max.spec_decode.nongreedy_rows_pct` (percent)           | `max_spec_decode_nongreedy_rows_pct`           | histogram | Percent of a decode batch's rows sampling non-greedily. Decode batches only.                                       |
| `max.spec_decode.enforcing_rows_pct` (percent)           | `max_spec_decode_enforcing_rows_pct`           | histogram | Percent of a decode batch's rows enforcing a grammar. Decode batches only.                                         |
| `max.spec_decode.verify_width` (drafts)                  | `max_spec_decode_verify_width`                 | histogram | The verify width one adaptive step was planned at; 0 records a context step, which verifies no draft.              |
| `max.spec_decode.executed_verify_width` (drafts)         | `max_spec_decode_executed_verify_width`        | histogram | The per-row verified length an adaptive verify step's graph ran, averaged over its committed verify rows.          |
| `max.spec_decode.row_verify_length` (drafts)             | `max_spec_decode_row_verify_length`            | histogram | A per-row verified length the graph chose on device, one sample per committed verify row.                          |
| `max.spec_decode.width_switch_count`                     | `max_spec_decode_width_switch_count_total`     | counter   | Adaptive verify steps whose width differs from the previous step's.                                                |

The probability store reports restore populations separately:

| Instrument (OTel)                          | Prometheus name                                  | Meaning                                                                                                                   |
|--------------------------------------------|--------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------|
| `max.spec_decode.store_row_count`          | `max_spec_decode_store_row_count_total`          | Real decode rows, tagged `outcome=hit` or `outcome=miss`. A miss restores zeros because no proposal distribution is held. |
| `max.spec_decode.store_prefill_row_count`  | `max_spec_decode_store_prefill_row_count_total`  | Real prefill rows in a verify step, restored as zeros for their MAGIC drafts.                                             |
| `max.spec_decode.store_padding_row_count`  | `max_spec_decode_store_padding_row_count_total`  | Inert rows added to equalize replica widths, restored as zeros.                                                           |

The store counts every restored row in exactly one population. Compute the
real decode miss rate from `miss / (hit + miss)`; prefill and replica padding
contribute to neither term. Classification follows the execution row, rather
than its request ID or whether the request was imported.

The two acceptance histograms above are emitted **only when spec actually ran**,
so on their own a low engagement rate has no attributable cause — you cannot
tell "spec is off" from "spec is on and rarely accepting." Divide
`eligibility_count{reason="eligible"}` by
`max_batch_size_count{batch_type="decode"}` for the true engagement rate, and
read `reason` for why the rest were skipped:

- `eligible`: Spec ran for this batch.
- `spec_disabled`: `--spec` off.
- `wide_decode`: At least one decode row feeds more than one token this step.
  The spec path is sized for one token per row throughout, so the batch runs
  a K=0 context step instead of verifying. Nothing widens a decode row on a
  spec boot today. Read before `enforcing_grammar_no_fork` below.
  **Whole-batch veto**.
- `enforcing_grammar_no_fork`: At least one grammar-enforcing row whose matcher
  backend cannot fork, so its speculative window cannot be masked. The grammar
  cache fails a compiled grammar its backend cannot fork (pinned by
  `a_backend_that_cannot_fork_fails_the_grammar_rather_than_spinning` in
  `engine-sched/src/grammar_cache.rs`), so no in-tree boot path reaches this
  arm; a non-zero count means a backend forked at compile time and stopped
  forking later. **Whole-batch veto**.
- `not_decode`: Prefill batch, or a mixed batch without mixed verify
  (`--enable-spec-decode-mixed-batches`).
- `mixed_vision`: Mixed batch with an image row, under mixed verify.
  **Whole-batch veto**.
- `mixed_grammar`: Mixed batch with a grammar row, under mixed verify.
  **Whole-batch veto**.
- `empty_batch`: No sequences.

**These vetoes are whole-batch, so their cost scales with batch size, not with
the number of offending rows** — one such row costs every co-resident decoder
its verify step, and the batch runs a K=0 context step instead. A sampled
request is admitted while speculating on a spec MEF whose manifest declares
`per_row_sampling_acceptance`, which samples every row from its own seed.

`enforcing_grammar_no_fork` doesn't depend on graph capture. An `Enforcing` row
rides spec only when the loaded spec MEF's acceptance masks the target logits
with the per-position grammar bitmask (manifest `bitmask_acceptance`, from a
`--sampler-grammar` export) and the row's matcher can fork; otherwise a draft
the grammar has not seen cannot be validated against it. Admission refuses
structured output on an unmasked MEF, so this label says the grammar backend is
the limit. It is checked before `not_decode`, so a grammar prefill batch
reports it rather than `not_decode`: a before/after comparison across the
release that added it is not like-for-like. Read it against
`enforcing_rows_pct` — a low mix means splitting the enforcing rows off would
return the rest of the batch to the spec path. Multiply by `max_batch_size`
for the absolute count of recoverable rows.

Source: `engine-telemetry/src/metrics.rs` (`SpecDecodeMetrics`);
eligibility decided by `Scheduler::spec_eligibility`
(`engine-sched/src/scheduler.rs`).

## Frontend tool-call observations

API tool inventories and parsed tool-call responses are measured by the Rust
orchestrator, where both are known. See
[tool-call metrics ownership](tool-calling.md#tool-call-metrics-ownership) for
the shared `max_tool_call_*` families, population, and retry behavior. They
are exported from the orchestrator's `/metrics` endpoint, not from the
engine's.

## Related docs

A lookup for the series the engine exports.

- [Instrumentation](instrumentation.md) — the telemetry conventions these series
  follow.
- [Per-request metrics](per-request-metrics.md) — the anchors and denominators
  behind the `max.request.*` family.
- [Phase vocabulary](phase-vocabulary.md) — the ids behind the `max.phase.*`
  series.
