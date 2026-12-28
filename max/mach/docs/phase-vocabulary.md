# Phase vocabulary and profiler scopes

The `Phase` enum the Mach engine shares with the profiler. Read this page
when you pivot between an `nsys` timeline, a Datadog span, and the digest,
or when you add or read a phase. The metric families live in the
[metrics reference](metrics-reference.md), and the per-request semantics in
[per-request metrics](per-request-metrics.md).

One `Phase` enum is the source of truth for four planes: the profiler range name
an external tool shows, the OTLP span name (the id with a `max.` prefix), the
metric attribute, and the profile-digest key. They match by string equality, so
you can pivot between an `nsys` timeline, a Datadog span, and the digest without
a translation table. The metric attribute is the
[`max.phase.*`](metrics-reference.md#maxphase-host-phase-timers) series.

Ranges are emitted through the MAX tool-annotation shim
(`rust_kv/max-profiler` crate → `libmax_profiler_shim.so`), visible in Nsight
Systems and, via roctx, rocprof. No env var — the engine opts in at
construction.

Each phase has a **kind**, which decides whether its time is summed:

| Kind     | Summed against wall clock | Why                                                          |
|----------|:-------------------------:|--------------------------------------------------------------|
| `leaf`   |            yes            | Mutually exclusive with every other leaf.                    |
| `detail` |            no             | Nested inside a leaf; reported, and rolls up by dot prefix.  |
| `scope`  |            no             | A container that brackets other phases, so it overlaps them. |

Every phase is recorded from the one engine loop thread, so the leaves form a
single book that closes against the window. The digest reports that closure as
`accounted_pct` and `unaccounted_pct`, and a total above 100% means two leaves
overlapped — an instrumentation bug, not a slow engine.

A leaf opened inside another accounted phase is carved out of it: the
enclosing leaf, and any detail in between, record only their own time, so a
device wait inside `exec.launch` or `exec.retire` is billed once.

Leaves: `sched.construct`, `sched.advance`, `sched.idle`, `exec.build_inputs`,
`exec.launch`, `exec.forward`, `exec.gpu_wait`, `exec.sample`, `exec.denoise`,
`exec.retire`, `exec.vision_encode` (one cache-miss image's encoder forward;
carved out of `exec.launch` on the overlap loop's sync-fallback path),
`spec.{build_input,execute,parse_output,teardown}`.

Vision host work has three additional leaves: `exec.vision_pack` measures
MiniMax-M3 launch packing, `exec.vision_split` measures splitting its output
into per-image buffers, and `exec.vision_commit` measures each miss's embedding
copy and cache insert, accumulating across misses. In the synchronous path,
these run outside `exec.vision_encode` and before `exec.build_inputs`.

`exec.launch` and `exec.forward` split what used to be one phase. `exec.launch`
is enqueue: a captured-graph replay, or the async path's
`execute_model_async_with`. `exec.forward` is the synchronous eager path's
blocking `execute_model_with`, which returns only once the device has finished,
and is therefore marked blocking. Measured at batch 64 on gemma-4-31B TP2, that
region is 6.9 ms of a 12.8 ms decode step — reported as `exec.launch`, it was
54% of the step counted as removable host work, which is enough to invert
`bound`.

Detail phases: `sched.construct.*` (below),
`exec.build_inputs.h2d_{tokens,row_offsets,cache_lengths}`,
`exec.build_inputs.h2d_{lookup_table,image_embeddings}`,
`exec.build_inputs.h2d_send`, `exec.launch.graph_replay`,
`exec.launch.sampler_submit`, `exec.launch.spec_{stage,feed,capture,readback}`,
`exec.gpu_wait.{token_readback,device_sync}`,
`exec.sample.sampler`, `exec.retire.drain`, and `sched.idle.dkv_poll`. Scopes:
`engine.step`, `engine.loop`, `exec.execute`, `capture.warmup`,
`sampler.warmup`.

The `exec.build_inputs.h2d_*` details time writing each input into the graph
input stager's host staging; `exec.build_inputs.h2d_send` is the stager's send,
which issues every copy the step staged at once (about one per destination list
and device).

The engine books no `spec.build_input`. A speculative decoder runs one fused
graph, and its drafts, bitmasks and draft distributions are
inputs of the same input set as the tokens. So a spec step stages them under
`exec.build_inputs` and its `h2d_*` details, and replays under
`exec.launch.graph_replay`, like any decode step.

`sched.construct` counts one construction attempt, the whole of
`construct_batch()`, with nested leaves carved out.
`max.batch.creation_time` measures the same span.

`sched.construct` has one detail per region of batch construction, in program
order. The one-level details never overlap, so their sum stays inside the leaf
and `sched.construct` less that sum is the glue between regions. Details can
nest by dot depth: `snapshot`'s own details sit inside it, so their sum is
checked against `snapshot`, not against the leaf, and a report subtracts them
from `snapshot` to get its own remainder. On a disaggregated decoder a heavy
construct tail with a quiet `kv_extend` points at the `imports_*` details,
`reservations` or `claim`. An import step that holds the
scheduler thread for 100 ms or longer logs `slow KV import step on the
scheduler thread`. A per-request step (`plan`, `start` or `activate`) carries
its prompt length, since each costs time linear in the prompt. The connector
poll (`poll`) carries the outcomes it returned and the imports in flight.

| Detail                     | Covers                                                                                                                                |
|----------------------------|---------------------------------------------------------------------------------------------------------------------------------------|
| `reservations`             | Recompute waiters past their deadline, and import reservations priced against the KV budget                                           |
| `intake`                   | Draining new requests, capture reconcile, cancellations, the stalled-decoder sweep                                                    |
| `imports_plan`             | Validating each new import's handle against its prompt, which costs time linear in the prompt                                         |
| `imports_poll`             | Progressing the transfer connector and taking the imports that finished                                                               |
| `imports_activate`         | Joining a landed import to decode, and its grammar session                                                                            |
| `imports_admit`            | Claiming landing pages and posting the transfer reads, in arrival order                                                               |
| `kv_poll`                  | Lease flush, staged tier saves, and the tier's load events                                                                            |
| `prefix_keys`              | Hashing a queued request's prefix keys when it is queued, and only its new pages when it is requeued (prefix-aware policies only)     |
| `snapshot`                 | The request manager's snapshot and the queue filters; the rest is listed under the table                                              |
| `snapshot.prefix_refresh`  | The per-step prefix refresh: every priced request's hits under one lock, from the queued records, inside the snapshot window          |
| `snapshot.dp_bind`         | Binding queued rows to their DP replicas, inside the snapshot window                                                                  |
| `snapshot.tier_prefetch`   | The tier lookup each newly queued request's record starts, asked with its own page keys, inside the snapshot window                   |
| `snapshot.prefill_stages`  | The prefill stage walk and the loads, ready-keeping and chunk requeuing it ends in                                                    |
| `prefix_lookup`            | In-flight prefill views and each queued request's resident prefix (prefix-aware policies only)                                        |
| `policy`                   | The scheduling decision and the policy's evictions                                                                                    |
| `claim`                    | Prefill admission through the KV manager and each prefill row's sequence info                                                         |
| `decode_rows`              | Each decode row's sequence info                                                                                                       |
| `kv_extend`                | Growing every row's KV for this step                                                                                                  |
| `grammar_mask`             | Grammar mask passes                                                                                                                   |
| `spec_drafts`              | Draft tokens for a verify step                                                                                                        |
| `inputs`                   | `prepare_batch_inputs` and the batch's vision inputs                                                                                  |
| `telemetry`                | Per-batch metrics, the batch span, KV usage, and per-request trace events                                                             |
| `kv_steps`                 | Every replica's KV step and their per-group view: stamps, step metadata, lookup tables                                                |

The `snapshot` work no probe splits out is the request manager's `snapshot()`
and its copy of the queues, the DP hold pass, the replica gauges, the
held-row tally, the reserved import seats, the unified running-row note and
the decode stage walk — the `rest of snapshot` line of
`construct_snapshot_bench`.

Warmup does not record. Both warmups drive the step's own code paths — capture
warmup once per captured graph, sampler warmup once at boot — so they emit the
same phases while belonging to no measured window, and they emit them
asymmetrically, staging inputs and sampling without opening `exec.build_inputs`
or `exec.sample`. Their samples landed in detail counters their parent leaf
never saw (175 `h2d` samples against 49 real batches in one run, plus one extra
`exec.sample.sampler`), which made a detail exceed its own parent and poisoned
any subtraction over those rows.

Suppression is a property of the phase, not of the call site: `capture.warmup`
and `sampler.warmup` return true from `Phase::suppresses_recording`, and opening
either scope stops recording for its duration. A new warmup path suppresses by
opening a warmup scope, and nothing else is asked of it.

`exec.retire.drain` is the share of `exec.retire` the overlap loop ran before
the next launch instead of behind it. It is a detail, not a leaf: it re-covers
its parent's window, so summing both would exceed wall clock.

The plain-decode overlap token readback has two details (see
[overlap scheduling](overlap-scheduling.md#token-readback)).
`exec.launch.sampler_submit` is the launch waiting for its sampler to reach the
stream; a long tail means the runtime worker stalled, not the device.
`exec.gpu_wait.token_readback` is retire waiting for the step's tokens to land,
which is the device time left in the step when the host gets to it.

The M3.1 DSpark overlap launch splits into `exec.launch.spec_stage` (host
state staged into the captured map), `exec.launch.spec_feed` (the device feed
from the in-flight step, submission awaited), `exec.launch.spec_capture` (an
on-demand capture, including its device drain), `exec.launch.graph_replay`, and
`exec.launch.spec_readback` (enqueueing the output readback). A replay near the
step's device time means the launch is blocking on the device, which a copy
from pageable host memory inside the graph causes. The map's device inputs are
staged from fresh pinned host memory every step, and a captured map keeps its
grammar bitmask, which the graph copies itself, in pinned memory too.

Within `spec_stage`, `exec.launch.spec_stage_room` covers capture trimming
and making room for a map; it closes before `exec.launch.spec_stage_map`
stages or restages the map. These details are disjoint. Their enclosing
`spec_stage` includes both, so do not add it to their totals.

`exec.launch.spec_stage_store` covers saving proposal distributions. It is
outside `spec_stage` and `spec_readback`. `spec_readback` opens twice per
launch: once for output lookup and once for readback submission and its
completion event. Its total excludes the save; its occurrence count is a
count of those regions, rather than launches.

Its device waits are `exec.gpu_wait` leaves, carved out of those details, with
one detail of their own. `exec.gpu_wait.device_sync` is a full device
synchronize: making room for a map or a capture, saving proposal distributions,
or a context step.

`sched.idle.dkv_poll` is the same shape for `sched.idle`: the dKV offload poll
the driver runs before it parks. A detail, not a leaf, for the same reason —
leaves partition wall clock and this one re-covers `sched.idle`. It books on
completion, so a poll blocked on a slow tier shows as pure starvation for as
long as it runs and only lands in the digest once it returns.

A phase is additionally marked **blocking** when its time is spent waiting
rather than doing removable host work: `exec.forward`, `exec.gpu_wait`,
`exec.sample`, `exec.vision_encode`, `sched.idle`, `spec.execute`, and
`spec.parse_output`. `exec.sample` is on that list because
the blocking device read happens inside the sampler on the main decode path —
counting it as host work would classify a device-bound engine as host-bound;
`exec.vision_encode` ends in a D2H that synchronizes on the encoder forward, so
the same reasoning applies. The digest's `bound` verdict and its host-phase
finding both key off this flag.

Blocking splits again into **starvation**, where the engine has nothing to run,
and the device wait that is the remainder. `sched.idle` is starvation: it
waits for a client request, so charging it to the device would report a
host-starved engine as `gpu`-bound.

The digest's doctor reports a `phase_coverage` row naming every declared
non-scope phase with no sample in the run. Scopes are excluded because `record`
discards them by design. Silence means either the path did not run or the
phase has no emitter; the two are indistinguishable from inside the process, so
the row lists them without judging and never gates readiness. Check it before
reading a missing phase as "nothing happened."

Nested inside each `exec.execute` is a dynamic per-iteration identity marker
named `batch id=<n> type=<prefill|decode|mixed> n=<size>`, so a timeline
attributes the kernels launched in that window (on the eager prefill path, the
compiler-generated per-op stub ranges too) to a specific batch — the
batch→kernel join, keyed on the same `max.batch.id` the `max.batch.construct`
span carries. Its format is a wire contract that kernel export parses, not a
display name, so it is deliberately not a phase id.

> [!NOTE]
> These names replaced the previous `Component::camelCase` ranges in one commit
> with no alias window. Old → new: `Engine::step` → `engine.step`,
> `Scheduler::constructBatch` → `sched.construct`, `Executor::buildInputs` →
> `exec.build_inputs`, `Executor::forwardPass` → `exec.forward` (synchronous) or
> `exec.launch` (async enqueue), `Executor::graphReplay` →
> `exec.launch.graph_replay`, `Executor::sample` → `exec.sample`,
> `Sampler::sample` → `exec.sample.sampler`, `H2D:tokens` →
> `exec.build_inputs.h2d_tokens`, `Spec::buildInput` → `spec.build_input`, and
> so on. That phase-ID change left metric and OTLP span names unchanged;
> Mach's spans then used `mach.spec_step`, `mach.spec.<phase>`, and the
> `mach.*` request/batch names. The later `max.*` namespace migration is a
> separate change. A query using a retired phase ID returns no samples.

## Related docs

A lookup for the phase ids the engine and the profiler share.

- [Instrumentation](instrumentation.md) — the span names these phase ids
  carry.
