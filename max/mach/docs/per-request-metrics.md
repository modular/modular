# Per-request metrics

How the Mach engine computes its per-request metrics: the anchors each timer
starts and stops at, the denominators behind them, the populations they
cover, and the ways they differ from MAX's. Read this page when you compare
TTFT, TPOT, prefill wait, or the output-token and budget metrics, or when
you decide which request numbers a dashboard can trust. The other metric
families live in the [metrics reference](metrics-reference.md).

## `max.request.*` (per-request metrics)

Recorded once per terminal request. Instrument names below are the OpenTelemetry
names; the Prometheus exposition applies the usual renaming (dots to
underscores, `_total` on counters, and a unit suffix on some histograms — `ms`
becomes `_milliseconds`, `tokens/s` becomes `_per_second`; units such as
`reqs`, `tokens`, `blocks`, and `percent` aren't suffixed), all under
`otel_scope_name="mach-engine"`.

### Bucket boundaries

The SDK's default ladder stops at 10000, which several of these instruments
pass routinely — a long-context request runs for minutes, and prefill on one
B200 is tens of thousands of tokens/s. Samples past the top bucket land in
`+Inf`, where a quantile can only be reported as the top bound: a 30 s p50
reads as exactly 10 s, with `_count` intact and nothing marking it. So each
family carries an explicit power-of-two ladder:

| Family             | Range          | Instruments                                                                                                                                   |
|--------------------|----------------|-----------------------------------------------------------------------------------------------------------------------------------------------|
| token counts       | 1 .. 1048576   | ISL, OSL, requested/effective/clamped output tokens, batch input                                                                              |
| batch context      | 1 .. ~134M     | Resident context summed over a batch's rows (2^27)                                                                                            |
| durations (`ms`)   | 0.5 .. ~17 min | TTFT, prefill, prefill wait, request duration, TPOT, batch exec/create, media image/video prepare, media request preprocess, media queue wait |
| byte sizes (`By`)  | 1 KiB .. 1 GiB | media item size                                                                                                                               |
| rates (`tokens/s`) | 1 .. ~1M       | batch generation and prompt throughput                                                                                                        |

The discrete-count histograms `max.batch.size`,
`max.scheduler.batch_pending_reqs`, `max.batch.terminated_reqs`, and
`max.cache.prefix_defer_wait_steps` use exact integer boundaries from 0 through
128, followed by 10% steps through 16384. This resolves batch caps such as 40
and 80 without the default ladder's wide buckets. Each label set exports 180
finite buckets plus `+Inf`, `_sum`, and `_count`: 183 scrape series.
Batch size and pending requests each have three `batch_type` values; terminated
requests and prefix-defer steps each have one label set. Once all batch types
have been observed, these eight label sets export 1,464 series per pod, versus
144 with the SDK defaults: 1,320 additional series, or about 10.2 times the
original count, on every scrape. Multiply by the pod count to size the fleet
total. The 10% tail saves 392 series per pod compared with 5% spacing while
retaining exact small-count buckets. Names, units, labels, sample counts, and
sums are unchanged.

After deploying this calibration, verify the exported `_bucket` boundaries and
Datadog's active collection path on a canary. Preserve separate old/new
namespace views during rollout: renaming a query does not recalibrate stored
history. Percentile changes across different bucket schemas need separate
interpretation from performance changes.

Widening moves the ceiling; it does not remove it. For the per-request
distributions the digest carries — TTFT, TPOT, request duration, prefill wait,
ISL, OSL — it reports the overflow share as `saturated_pct` and raises
`histogram-saturated` when one is outgrown. The batch-level and remaining
per-request histograms are widened but not summarized into the digest, so
check their `+Inf` bucket directly on `/metrics`. `_sum`-derived means are
unaffected either way. See [profiling.md](profiling.md).

### Means in Datadog

Datadog converts each histogram into a distribution that it rebuilds from the
bucket counts, so `avg:` and `sum:` on the bare metric are estimates, and
finer buckets do not remove the error. Integer-valued histograms, such as
batch size and pending or finished requests, read low because each value sits
on a bucket edge. Datadog also keeps the exact `.sum` and `.count` series.
Compute a mean from them:

```text
sum:mach_engine.max_request_output_sequence_length.sum{...}.as_count()
  / sum:mach_engine.max_request_output_sequence_length.count{...}.as_count()
```

Use the distribution only for percentiles and threshold counts such as
`count(v: v<16.67)`. A percentile or threshold is only as precise as the
bucket it falls in. Check the edges before you trust one, and add an edge at
any SLA threshold you report. The boundary functions in
`max/mach/crates/engine-telemetry/src/metrics.rs` define the edges. MAX Serve
defines its own, so the same percentile can carry a different error on each
engine.

| Instrument (OTel)                             | Prometheus name                                     | Type      | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
|-----------------------------------------------|-----------------------------------------------------|-----------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `max.request.count`                           | `max_request_count_total`                           | counter   | Terminal requests (completed, failed, or disconnected).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `max.request.rejected_count`                  | `max_request_rejected_count_total`                  | counter   | Requests rejected at ingress before engine admission, tagged by `reason`: `empty_input`, `negative_max_new_tokens`, `token_out_of_vocab`, `input_too_long`, `grammar_unavailable`, `multimodal_unavailable`, `invalid_media`, `media_overloaded`, `media_worker_lost`, `media_unpulled`, `media_preprocess_failed`, `queue_full`, `invalid_diffusion_bounds`, `image_generation_unavailable`, `audio_video_generation_unavailable`, `keyframes_unsupported`, `invalid_condition`, `text_generation_unavailable`, `disaggregation_unavailable`, `invalid_kv_handle`. |
| `max.request.finish_count`                    | `max_request_finish_count_total`                    | counter   | Terminal requests tagged by `reason`: `stop`, `length`, `cancelled`, or `error`. An `error` also carries `error_kind`, the span's value (`invalid_grammar`, `grammar_compile_timeout`, `kv_export`, ...), so client refusals split from engine faults.                                                                                                                                                                                                                                                                                                              |
| `max.request.modality_finish_count`           | `max_request_modality_finish_count_total`           | counter   | Terminal requests tagged by `modality`: `text`, `image`, `video`, or `mixed`, from the request's wire media items (a video counts once, not per sampled frame).                                                                                                                                                                                                                                                                                                                                                                                                     |
| `max.request.client_disconnect_cancellations` | `max_request_client_disconnect_cancellations_total` | counter   | Client-disconnect cancellations, tagged `phase="before_response"` or `"during_response"`. Both phases start at zero.                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `max.request.cancelled_before_first_token`    | `max_request_cancelled_before_first_token_total`    | counter   | Client cancels of requests that had delivered no token, tagged by `origin`: `import` or `local`. A grant release is not a cancel. The KV safety guards divide it by `max.request.count`.                                                                                                                                                                                                                                                                                                                                                                            |
| `max.request.oversized_cache_hints`           | `max_request_oversized_cache_hints_total`           | counter   | Requests whose dKV cache hint exceeded the accepted size and was dropped. The request is still served without the hint, so this surfaces as reduced prefix reuse rather than as an error.                                                                                                                                                                                                                                                                                                                                                                           |
| `max.request.input_tokens`                    | `max_request_input_tokens_total`                    | counter   | Input (prompt) tokens across requests.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `max.request.output_tokens`                   | `max_request_output_tokens_total`                   | counter   | Generated (output) tokens across requests, tagged by `reason`: `stop`, `length`, `cancelled`, or `error`.                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `max.request.input_sequence_length`           | `max_request_input_sequence_length`                 | histogram | Per-request input (prompt) length in tokens (ISL distribution). Power-of-two buckets, 1 to 1048576.                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `max.request.output_sequence_length`          | `max_request_output_sequence_length`                | histogram | Per-request generated-output length in tokens (OSL distribution), tagged by the same `reason` as `finish_count`. Includes zero-output requests. Same buckets as ISL.                                                                                                                                                                                                                                                                                                                                                                                                |
| `max.request.requested_output_tokens`         | `max_request_requested_output_tokens`               | histogram | Explicit client output-token budget before remaining-context clamping; the effective budget when the client sets no cap.                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `max.request.effective_output_tokens`         | `max_request_effective_output_tokens`               | histogram | Effective per-request output-token budget after remaining-context clamping.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `max.request.clamped_output_tokens`           | `max_request_clamped_output_tokens`                 | histogram | Explicitly requested output tokens removed by remaining-context clamping; zero when the client sets no cap.                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `max.request.max_new_tokens_clamped_count`    | `max_request_max_new_tokens_clamped_count_total`    | counter   | Accepted requests whose explicit client output-token cap was clamped to the remaining context.                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `max.request.ttft` (ms)                       | `max_request_ttft_milliseconds`                     | histogram | Time to first token (request received → first token). Tagged `modality` (text / image / video / mixed).                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `max.request.prefill_wait` (ms)               | `max_request_prefill_wait_milliseconds`             | histogram | Everything before the forward pass (received → prefill start): metadata parse, validation, the whole media decode, then the scheduler queue. Not queue time alone. Tagged `modality`.                                                                                                                                                                                                                                                                                                                                                                               |
| `max.request.prefill` (ms)                    | `max_request_prefill_milliseconds`                  | histogram | Prefill-execution portion of TTFT (prefill start → first token; build + forward + first sample, not pure GPU).                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `max.request.duration` (ms)                   | `max_request_duration_milliseconds`                 | histogram | Total request time.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `max.request.tpot` (ms)                       | `max_request_tpot_milliseconds`                     | histogram | Request-level time per output token (decode-phase average, first token excluded): `(finish - first_token) / (output_tokens - 1)`. Skipped for outputs of fewer than two tokens.                                                                                                                                                                                                                                                                                                                                                                                     |

For accepted generation requests, `max_new_tokens = 0` uses the server's
budget default. Budget metrics record the resulting effective budget as both
requested and effective, even when the server default exceeds the remaining
context or is unlimited. These requests contribute zero to
`clamped_output_tokens` and do not increment `max_new_tokens_clamped_count`.
An explicit client cap retains its requested value; only a reduction of that
cap counts as clamping.

The output-token counter and OSL histogram carry the same `reason` labels as
`finish_count`, alongside `model`. OSL counts generated tokens, excluding the
prompt. Zero-output cancellations and errors contribute a histogram sample,
so you can compute the share of requests ending by length from OSL alone:

```promql
sum(rate(max_request_output_sequence_length_count{reason="length"}[5m]))
/
sum(rate(max_request_output_sequence_length_count[5m]))
```

To compare output-token volume by finish reason:

```promql
sum by (reason) (rate(max_request_output_tokens_total[5m]))
```

The disconnect phase changes from `before_response` to `during_response` only
when the service successfully sends its first token or image-progress message
into the gRPC response channel. A computed token or denoising step alone does
not cross that boundary. A receiver closing while the next output is pending
and a failed token/progress send both count once when they trigger engine
cancellation. Failed terminal sends after completion and output-cap closes do
not count. The canonical counter and compatibility total are both initialized
at zero during startup and incremented together.

MAX uses HTTP response start for this phase boundary; Mach measures its own
response channel rather than the HTTP gateway or remote-client receipt. The
counter covers engine-side disconnect cancellations, not all transport errors.

`ttft` and `prefill_wait` carry the request's input `modality`, so the media
share of first-token latency reads against the same deployment's text-only
traffic. The profile digest merges every label set, so `serving.ttft` there is
still one figure over every request.

`prefill_wait` is **not** the scheduler queue alone. It is anchored at the
request's arrival, so metadata parse, validation and — on a vision request —
the entire media decode and preprocess are inside it, because media work runs
before scheduler admission (see `max.media.*`). Size that share by **adding**
`max.media.queue_wait` and `max.media.request_preprocess_time` at the same
`modality`: each request contributes one sample to each, and for that request
the two are sequential, so their means do total the mean media contribution to
`prefill_wait`. Pool concurrency changes utilisation, not the composition of
one request's latency — for utilisation, read queue wait against
`max.media.pool_threads` instead.

Two caveats the sum does carry. The populations differ at the margin: an
abandoned job is in `queue_wait` but not `request_preprocess_time`, and the
`spawn_blocking` fallback is the reverse. And
`prefill_wait{modality="image"} − prefill_wait{modality="text"}` is *not* the
media share, because the two populations have different input lengths, so
ISL-dependent scheduler wait is confounded into the difference.

The anchor is deliberate — moving it to admission is what would break the
partition below.

`prefill_wait` + `prefill` partition `ttft` (received → prefill start → first
token) for a request that reaches its first token. Denominators can differ at
the margin: a request that starts prefill but fails/cancels before the first
token emits `prefill_wait` only (no `ttft`/`prefill`); one rejected/cancelled
before scheduling emits none. Compare distributions, not a strict per-bucket
sum.

`ttft` starts when this engine receives the request. On a disaggregated request
that is decode's import call, after prefill and the export have run elsewhere.
For the client's end-to-end time, the orchestrator's
`proxy_ingress_first_output` (under `orchestrator.*`) times from the request's
arrival at the router to the first output it decodes, prefill, export and
import included; see
[orchestrator metrics](orchestrator-serving.md#metrics).

`ttft` stops at the first generated token, whatever it is. The engine does not
know which tokens the response shows, so a reasoning marker such as MiniMax
M3.1's `<mm:think>` stops the clock although the client gets nothing for it. The
client's first output comes at least one decode step later. When a tool call's
format is output only once the call closes (MiniMax M3 before #113833), a
response that opens with a call waits for every token of the call. MAX Serve's
`max.time_to_first_token` skips a chunk that holds only stripped reasoning
markers. So for such a model, a Mach `ttft` reads lower than a MAX `ttft` for
the same client wait. Compare client waits with the orchestrator's
`proxy_ingress_first_output`. The orchestrator's `proxy_first_token_to_output`
gives the part after the engine's first token.

`max.itl` (`max_itl_milliseconds` in Prometheus) records one gap
between consecutive streamed output commits, in milliseconds, using the same
latency buckets as TTFT and TPOT. The scheduler observes each commit after
publishing its tokens: a speculative window contributes
one arrival, regardless of its token count. The first arrival, empty prefill
chunks, and recomputation of already delivered output contribute no sample.
This measures engine output arrival, before gRPC buffering and orchestrator
processing; MAX observes chunks at its API yield boundary. A cancelled or
failed request retains the gaps for output delivered before termination;
draining its stream adds no samples. The histogram carries the `model` tag.

`tpot` is the request-level time per output token, defined as the decode-phase
average latency per output token with the first token excluded:

```text
tpot = (finish - first_token) / (output_tokens - 1)
```

This matches the TPOT definition used by vLLM, SGLang, the MAX benchmark, and
OpenAI-compatible client harnesses (client-side, the equivalent form is
`(total_latency - ttft) / (output_tokens - 1)`).

Do not compare these engine-side TTFT and TPOT values with Python MAX's. When
the first generated token prints nothing, as MiniMax-M3's `<mm:think>` does,
Mach's TTFT stops at that token and its TPOT includes the gap to token 2. MAX
does not yield that empty chunk, so its TTFT stops at the first visible token,
and its TPOT window is shorter over the same token count. To compare the two
engines, use the gateway's `gen_ai.server.*` series
or one client harness against both. Notes on the denominator:

- `output_tokens` is the count of actually generated (delivered) output tokens,
  taken from the request's generated-token count at finish.
- Speculative decoding is included correctly: every accepted token from a
  multi-token commit counts individually, so the denominator reflects real
  output length, not the number of scheduler steps.
- It is a per-token latency, not a mean of per-chunk inter-token latencies, and
  the number of streaming chunks never changes the denominator.
- `tpot` is skipped (not emitted) for outputs of fewer than two tokens, so a
  cancelled or failed request reports `tpot` only when it delivered at least two
  tokens with valid first-token and finish timestamps.

Source: `engine-telemetry/src/timing.rs` (`RequestTracker`, the per-request
state) and `engine-telemetry/src/metrics.rs` (`RequestMetrics`, the emitted
instruments).

Per request, the terminal `GenerateResponse` also carries
`cached_prompt_tokens`: the prompt tokens served from the KV prefix cache (local
plus external), measured when the request was admitted for prefill. Like
`finish_reason` it is set on the terminal message only, and this engine always
sends it (0 when the request genuinely reused nothing), so a reader can tell an
engine build that predates the field from a real zero and omit its own
cached-token figure rather than publish one it invented. It is the figure of
the admission `max.cache.hits` counts: a readmission after preemption leaves it
alone, as on MAX. The tracker records it last-write-wins
(`RequestTracker::record_cached_prompt_tokens`) because the figure is not
settled at admission: an external load that fails has its share rolled back,
and the scheduler records the smaller surviving prefix over the first value.
It is a wire field, not an OTel instrument; `max.cache.hits` is the
fleet-level counterpart.

The tracker also records why the scheduler ended generation
(`RequestTracker::record_finish_reason`, first-write-wins): `Stop` for an EOS
token or a completed grammar, and `Length` for the token budget or the context
length. EOS wins over the budget when both end the same step. For EOS, the
token budget and the context length, the scheduler records the reason before
it delivers the last token, so a request whose last delivery fails (a slow
consumer, a closed stream) can still carry the reason that ended generation;
the request itself ends in error or cancellation, and a reader checks the
stream error before the reason. A completed grammar records `Stop` after its
last delivery. The Cascade worker and the gRPC server both report it as
`finish_reason`.

Source: `engine-proto/proto/modular/mach/v1/inference.proto`
(`GenerateResponse.cached_prompt_tokens`) and `engine-telemetry/src/timing.rs`
(`record_cached_prompt_tokens`).

## Related docs

A lookup for the per-request timings and what each one counts.

- [Instrumentation](instrumentation.md) — the Prometheus endpoint these series
  are scraped from.
- [Phase vocabulary](phase-vocabulary.md) — the profiler's phase ids and
  scopes.
