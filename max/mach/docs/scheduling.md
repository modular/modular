# Scheduling

The Mach scheduler turns submitted requests into executable `ReadyBatch` values.
It owns request lifecycle bookkeeping, KV admission, batch construction, and
result advancement. For row/step terminology, see
[batching](batching.md).

## Ownership model

Scheduling is split across three layers:

```mermaid
flowchart LR
  Client["Submitter / gRPC task"] --> Engine["Engine::submit()"]
  Engine --> RM[RequestManager]
  Engine --> Wake[scheduler_wake]

  Wake --> Driver[engine-driver run loop]
  Driver --> Scheduler[Scheduler]
  Scheduler --> RM
  Scheduler --> Reqs[Requests]
  Scheduler --> Policy[DefaultSchedulingPolicy]
  Scheduler --> KV[UnifiedKvCache]
  Scheduler --> Batch[ReadyBatch]
  Batch --> Exec[Executor]
  Exec --> Result[ExecutionResult]
  Result --> Scheduler
```

- `RequestManager` is the cross-thread half: the incoming and cancel queues,
  and the waiting count. `enqueue()` and `enqueue_cancel()` are its
  any-thread APIs.
- `Requests` is the scheduler-owned half, with no lock: one `Entry` per
  drained request, keyed by id, holding the `Request`, its `Phase`, and the
  scheduler's per-request state. The entry leaves with the request, so no
  exit path has to clear that state separately.
- `DefaultSchedulingPolicy` sees a read-only `SchedulingState` and returns a
  logical `SchedulingDecision`: request IDs, token counts, evictions, and
  whether prefill and decode may mix.
- `Scheduler::construct_batch()` turns the logical decision into a physical
  `ReadyBatch`: it admits requests into the unified KV pool, builds
  `SequenceInfo` rows, grows KV pages, preempts when the pool is short, builds
  the per-leaf step inputs, attaches spec draft carriers and a grammar step's
  mask gate, and marks dispatched requests as in flight.
- `Scheduler::advance()` consumes an `ExecutionResult`: it appends committed
  tokens, updates request state, releases completed requests, and refreshes
  spec state.

## Request lifecycle

`RequestManager` and `Requests` are bookkeeping only. They do not choose
what to schedule. A drained request's `Phase` is `Queued` (in the prefill
queue), `Importing` (waiting on a KV import), or `Running` (prefilling a
chunk or decoding).

```mermaid
stateDiagram-v2
  [*] --> Incoming: RequestManager::enqueue()
  Incoming --> Queued: Requests::drain_incoming()
  Queued --> Running: activate_from_prefill_queue()
  Running --> Queued: mark_chunked_progress() / recycle_to_prefill()
  Running --> Running: mark_prefill_complete() / append_token()
  Running --> Released: mark_done() / release()
  Running --> Queued: preempt() / recompute
  Released --> [*]
  Incoming --> Importing: drain_incoming() (KV import)
  Importing --> Running: activate_import()
  Importing --> Queued: fall_back_import()
```

A request that imports its prompt's KV ([disaggregation](disaggregation.md))
waits in the import queue instead, outside the policy's snapshot: it is
neither a prefill to admit nor a decode row to run until its KV lands. Each
construct, before the snapshot, validates new handles, applies the transfer
connector's landings and failures, moves landed imports into decode, and
claims pages for waiting ones in arrival order while decode seats remain. A
seat is held by a running row, a prefill between chunks, or an import reading
or landed; a queued prefill that has not started holds none. The snapshot
carries the imports' seats as `reserved_import_seats`, and the policy counts
them as decode rows, so it admits no prefill into a seat an import reserved.
Any fault sends the request to the front of the prefill queue as an ordinary
prefill of its whole prompt. A landed import joins decode feeding its last
prompt token; its first sampled token clears `pending_prompt_tail`. While a
read is in flight an idle driver parks for 1 ms at most, because the poll
interval is on that request's TTFT.

The scheduler drains `incoming_queue` into the prefill queue at the start of
`construct_batch()`. The driver's cheaper probe, `Scheduler::has_work()`, does
not drain: it answers from what an earlier drain made visible, so it can return
`false` while submissions still sit in `incoming_queue`. The driver uses it only
to decide how long to park, never to skip a construct.

## Request stages

A request is in one of two places: the prefill queue, until its prompt is
computed, then the running set, until it ends. Each tick, before the policy
runs, two passes in `engine-sched/src/scheduler/stages.rs` give every request
its stage there and leave only `Ready` ones as the policy's candidates:
`advance_prefill_stages` for queued prompts (`PrefillStage`) and
`advance_decode_stages` for running rows (`DecodeStage`).

```text
                prefill queue                          running
 ┌───────────────────────────────────────┐   ┌──────────────────────────┐
 arrive ─▶ Grammar ─▶ Lookup ─▶ Load ─▶ Ready ─claim─▶ InFlight ─joins─▶ Ready ◀─▶ InFlight ─▶ done
                                         ▲              │                     │  Discarding
                                         └── requeued ──┘                     │  Ending
                                             (prompt left)                    │
 ▲                                                                            │
 └──────────────────────────── preempted (recompute) ◀────────────────────────┘
```

### Prefill stages

The prefill pass walks the queue once, in queue order, starts the work that
moves each prompt on, and leaves only `Ready` prompts for the policy.

| Stage      | Waits for                         | Holds                        | Prefill budget      | Leaves when                                                                                        |
|------------|-----------------------------------|------------------------------|---------------------|----------------------------------------------------------------------------------------------------|
| `Grammar`  | its grammar to compile off-thread | nothing                      | none                | the compile lands; a failed or timed-out compile fails the request                                 |
| `Lookup`   | its tier lookup to answer         | nothing                      | none                | the answer arrives; one pending past five seconds is a miss                                        |
| `Load`     | its tier load or DP peer copy     | a seat and KV pages          | none                | the load lands; a failed load recomputes past what landed                                          |
| `Ready`    | the policy                        | a seat and pages once seated | its uncached tokens | the policy schedules it                                                                            |
| `InFlight` | its chunk's step to retire        | its seat and pages           | none                | the step retires; under overlap a chunk that leaves prompt tokens rejoins the queue's head at once |

- **Lookups start early.** A prompt's tier lookup starts when it is queued,
  so it overlaps the grammar compile. Nothing waits on an answer on the
  engine thread.
- **Loads start just in time.** A prompt goes to `Load` when its answered
  lookup, or a DP peer, holds more of its prefix than its replica does. Its
  load starts once the queued prefill work ahead of it (seated chunks, loads
  in flight, and ready prompts before it) is under one step's prefill
  budget, which is when a fill in queue order would reach it. That gate is
  the same under every fill. The load is claimed through the same KV gates
  as any admission, priced as the claim of the policy's plan would be. Short
  of pages for the whole tier hit, the manager settles on a shallower hit and
  the prompt computes the rest.
- **The policy sizes only by real work.** A `Ready` prompt's prefix is on the
  device, so every fill (first come, first served or shortest job first) sizes
  it by the tokens it still computes, and the claim never starts a load for a
  planned row.
- **Nothing holds the queue but KV.** A prompt in `Grammar`, `Lookup` or
  `Load` holds nobody behind it. The one exception keeps an arrival-order
  fill's order: a load refused pages or a seat holds the new prompts queued
  behind it on its replica, and the prompts ahead of it keep their turn.

### Decode stages

The decode pass gives each running row a stage. Only `Ready` rows are the
policy's; the rest still count toward the decode reserve admission protects,
since they grow into KV once their step commits.

| Stage        | Means                                                                                                                                  |
|--------------|----------------------------------------------------------------------------------------------------------------------------------------|
| `Ready`      | Its last step committed, or under overlap it is in the step in flight and the next step chains behind it, fed its token on the device. |
| `InFlight`   | Its step is in flight and the next step cannot chain behind it: a grammar row whose grammar is still compiling.                        |
| `Discarding` | A grammar row whose step in flight ran without its gated masks: that step is to be dropped first.                                      |
| `Ending`     | The verify step in flight is certain to end it.                                                                                        |
| `Cancelled`  | Cancelled with a step in flight: it ends at that step's retire.                                                                        |

Under overlap a prompt's chunk in flight takes one edge before it retires: it
rejoins the queue's head with its next chunk when prompt tokens remain, or
joins the running rows for its first decode when the chunk ends the prompt.
A preempted row goes back to the queue and recomputes its prompt and its
generated tokens.

A `debug` event on `engine::sched` reports how many requests are in each
stage every tick, for each pass. Tier lookups and their counters are in
[kv-cache.md](kv-cache.md#tier-lookups-and-pressure-relief).

## Queue depth cap

`--max-queue-size N` (default `0`, unbounded) sheds load instead of queueing
it. `RequestManager::waiting_count()` counts the requests waiting for
admission: non-import requests in `incoming_queue` plus everything in the
prefill queue, including chunked prefills between chunks and preempted rows
put back there. When `submit` sees `N` already waiting, it returns
`EngineError::QueueFull` before the caller gets a stream. The service maps
it to `RESOURCE_EXHAUSTED`, which the orchestrator retries on another
replica or answers with HTTP 429 (`rate_limit_error`), and counts it under
`max.request.rejected_count{reason="queue_full"}`.

- The count is an atomic every queue transition updates, so the check reads
  no scheduler state.
  `RequestManager::try_enqueue` checks it and pushes under the incoming
  queue's lock, which every submitter takes, so concurrent submits cannot
  overshoot the cap. Internal requeues (preemption, chunked prefill) are
  never refused, so they can briefly hold the depth above it. The drain
  from `incoming_queue` to the prefill queue leaves the count alone, since a
  drained request waits on both sides of the move.
- Requests parked on a grammar compile count. Parking only hides a row from
  the scheduling policy; it stays in the prefill queue. `N` structured-output
  requests that share one uncached schema therefore fill a cap of `N`, and
  the replica sheds everything else, plain requests included, until the
  compile lands or `--grammar-park-timeout-secs` expires, even with the GPU
  idle. Set the cap above the number of cold compiles you expect at once. A
  compiled schema is cached, so this only happens on bursts of new schemas.
  MAX Serve's `--max-queue-size` counts such requests too.
- KV imports are exempt. They never join the prefill queue, and the
  decoder's reservation bounds them (`ImportCapacityExhausted`). A KV export
  prefills, so it counts and can be shed.
- One flag, not two. MAX Serve stages requests twice: an API-to-worker queue
  (`--max-queue-size`, rejected with 429 when full) and the scheduler's
  pending prefill pool (`--max-pending-requests`, which stops draining the
  first queue). Mach has no API worker: `incoming_queue` is drained into the
  prefill queue on every construct, so it never holds a standing backlog,
  and holding requests back in it would only add a staging step with no
  decision attached. The one depth that matters is "accepted but not
  running", which this flag caps. A MAX Serve deployment running
  `--max-queue-size=A --max-pending-requests=B` admits about `A + B`
  waiting requests before it sheds; set `--max-queue-size` to that sum for
  a comparable bound.
- This flag never defers a request: it refuses at the door.
- Pipeline-parallel mode refuses the flag. Its own `--admission-queue`
  bounds waiting requests there, `--pp-active-seats` the requests doing
  work, and `--pp-max-load-delay-ms` the predicted wait; see
  [pipeline parallelism](pipeline-parallelism.md#admission).

## Stall bounds

Two bounds keep a request from waiting forever. Both are `Watchdog`s
(`watchdog.rs`), which track a per-request progress marker against the live set
each tick, so a request that leaves the set is forgotten and cannot leak. `0`
disables either one.

- `--grammar-park-timeout-secs` (default 30) bounds a prefill candidate parked
  on its grammar compile, failing it with
  `StreamError::GrammarCompileTimeout`.
- `--decode-stall-timeout-secs` (default 300) bounds the gap between an active
  decoder's tokens, failing it with `StreamError::DecodeStalled` and releasing
  its slot and KV pages.

The decode bound measures the gap between tokens, not a request lifetime, so a
slow generation never trips it and queued time is never charged. It assumes the
policy gives every decode-mode request a turn well inside the bound, which
decode-first FIFO does. A policy that can starve a decoder for longer must
exclude starved rows from `Requests::active_decode_progress` rather than
leave them looking wedged.

A bound is only enforced when the scheduler runs, so
`Scheduler::next_watchdog_deadline()` reports when the earliest tracked request
comes due and no driver idle path waits longer than that. A wedged decoder is
the case that needs it: when it is the only work left, the driver wakes at that
deadline and its next `construct_batch()` sweeps the stalled decoder first.

## KV admission and progress

There are no backpressure, watermark or decode-reserve gates and no recycle
counters. A new request is admitted exactly when the pool can satisfy its next
chunk plus the decode-growth reserve of every running row, and otherwise waits
(or, if it can never fit, fails with `KvFootprintUnservable`). A request that
cannot grow is made room for by preempting the youngest seated request, behind a
strict head-of-line admission barrier, so the oldest request always finishes and
nothing cycles. The admission rules, the victim rule, the barrier and the
alone-and-stuck wait are in
[KV cache: admission and growth](kv-scheduling.md#admission-and-growth) and
[preemption and progress](kv-scheduling.md#preemption-and-progress); the
per-tick flow is under [Batch construction](#batch-construction) below.

## Default policy

`DefaultSchedulingPolicy` is decode-first FIFO with configurable chunked
prefill and in-flight batching.
KV pressure is not a policy input: the scheduler admits against the pool (see
[KV admission and progress](#kv-admission-and-progress)).

Each `schedule()` call follows this order:

```mermaid
flowchart TD
  A[SchedulingState snapshot] --> B[Select decode IDs FIFO]
  B --> C[Check allow_mixed_batch]
  C --> D[Select prefill entries FIFO]
  D --> E{Any decode or prefill?}
  E -->|No| N[None]
  E -->|Yes| F[Select preemptive evictions]
  F --> H[SchedulingDecision]
```

Important policy defaults. The library default is
`DefaultSchedulingConfig::default()` in `engine-sched`; `engine-cli` builds
its own config from flags, and the two
disagree on chunked prefill and therefore on co-batching:

| Feature                     | Library default                          | `engine-cli` default                                          | Effect                                                                                                                                         |
|-----------------------------|------------------------------------------|---------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------|
| Decode-first FIFO           | Always on                                | Always on                                                     | Active decode rows are selected in insertion order, capped at `max_batch_size`.                                                                |
| Chunked prefill             | `true`                                   | `false` (`--enable-chunked-prefill`); auto-enabled, see below | Over-budget prefills are split to fit `prefill_token_budget`. Details below.                                                                   |
| Prefill co-batching         | On                                       | On (arrival order with chunking off or a recompute queued)    | Co-batched rows share the budget first come, first served, or shortest job first with `--scheduling-strategy sjf`. Details below.              |
| In-flight batching          | `false`                                  | `false`; on under data parallelism where a step can mix       | Prefill and decode run as separate batches unless enabled. See Data-parallel prefill mixing.                                                   |
| Prefix-aware prefill        | Always on                                | Always on                                                     | Holds a fresh prefill behind an earlier request that shares its long prompt prefix. Details below.                                             |
| DP prefill hold             | `0` (off)                                | `0` (off) (`--dp-prefill-max-hold-us`)                        | Under data parallelism, holds a lone prefill that would stall the other replicas' decoders while partners are likely to arrive. Details below. |
| KV-pressure decode priority | 90% pool held                            | 90% pool held (`--decode-priority-kv-pct`)                    | Above this pool occupancy a replica with running decoders stops admitting new prefill. Details below.                                          |
| Waiting-queue cap           | `0`                                      | `0` (`--max-queue-size`)                                      | Unlimited by default; a nonzero cap refuses new requests with `RESOURCE_EXHAUSTED`. See [Queue depth cap](#queue-depth-cap).                   |

- **Chunked prefill.** Recompute resumes are always chunkable.
  `resolve_chunked_prefill_for_model` turns chunking on without the flag in
  three cases:
  - a model with a sliding-window KV leaf;
  - a model whose MEF has a fixed prefill budget per step (indexer scratch,
    such as MiniMax-M3.1);
  - a spec-only boot.

  `--no-enable-chunked-prefill` is a startup error in the first two cases.
  So MiniMax-M3.1 with DSpark chunks prompts at `--max-batch-input-tokens`
  divided by the DP degree, as Python MAX does with its per-replica budget.
- **Prefill co-batching.** `--scheduling-strategy` (`prefill_strategy`)
  picks how co-batched rows share `prefill_token_budget`, net of the decode
  tokens already in the batch, each row capped at
  `min(remaining, ring_prefill_width)`. On a data-parallel engine each
  replica's rows are planned against that replica's share of the step's
  prefill budget. A zero budget is unbounded. With chunking off, or while
  a recompute resume is queued, the fill is in arrival order whatever the
  strategy. With chunking off each row runs whole and the
  fill stops once the budget is reached, except that a recompute resume is
  still chunked. A row is charged the tokens its resident prefix leaves to
  compute, but it asks for its whole prompt, so it still runs whole when its
  claim settles on a shallower hit.
  Under `fcfs` (first come, first served; also `first-come-first-serve`),
  the default, as in vLLM, SGLang and TensorRT-LLM, the rows take the
  budget in queue order: continuations first, then new rows in arrival
  order, each whole (up to the ring cap) except the last. A seated row
  short of KV pages holds the new rows behind it, and under overlap
  scheduling the prefill rows of a replica wait while a prefill row of that
  replica whose dispatched chunk still leaves prompt tokens is in flight,
  because that row is out of the queue until its step commits; a row whose
  chunk ends its prompt needs no more budget and holds nothing. On a
  data-parallel engine under overlap scheduling without mixed verify the
  steps never mix, so there the fill keeps arrival order but the holds do
  not apply. The earlier default, a water-fill that split the budget evenly
  across the queued cohort so it finished together, delayed every first
  token in a burst to the end of the burst. Against it, arrival order on
  plain in-flight batching cut TTFT P50 by about 87% and raised TPOT P50 by
  about 44% on bursty 4k prompts (32 arriving at once) on one B200, with no
  change for short prompts that arrive one or two at a time (one run per
  arm). On MiniMax-M3.1 EP8/DP2 with DSpark (multi-turn agentic traffic at
  concurrency 48, two runs per arm), it cut TTFT P50 by about 30% and
  raised throughput by about 7%, with TPOT P50 a little lower.
  Under `sjf` (shortest job first; also `shortest-job-first`), the rows
  instead take the budget
  shortest remaining prompt first, around the queue head, the oldest
  admitted prompt. A prompt that has not started counts only the tokens
  its resident prefix leaves to compute, since its claim, not the policy,
  reads the prefix cache, and a follow-up turn would otherwise rank as long
  as its whole conversation. The head first takes
  `--sjf-prefill-head-share` of the budget (0.25 by default). The other
  prompts follow, shortest first and each only if it fits whole, and the
  head takes what they leave. Once the head finishes, the oldest prompt
  left takes the rest, partial if it does not fit. A step therefore
  leaves at most one row partial, the oldest
  unfinished prompt, which keeps the head share on the next step, so no
  prompt starves. Entries stay in queue order. The fill replaces the
  arrival-order fill. Mixed verify still keeps the hold behind a seated row
  short of KV pages, but under overlap scheduling an in-flight partial row
  does not hold the prompts behind it: they take its replica's share of the
  next step, and it takes the head share again once its chunk commits, so
  every replica prefills in every step. The row still holds them while a
  recompute resume is queued on its replica, which then fills in queue order.
  It also holds them while the replica's free pages cannot cover its next
  chunk, so that a new prompt does not take those pages. On a DeepSeek-V4.1
  1P1D export engine serving long-context multi-turn chat, where first turns
  are about 8% of requests but half the prefill tokens, the fill raised the
  highest concurrency that holds TTFT p90 under 2 s from 136 to 160 sessions
  on two workload seeds.
- **Prefix-aware prefill.** The prefix cache is read once, at admission, and
  sees only pages a retired forward has committed. Requests that arrive together
  with a long shared prompt prefix and are all admitted in one step therefore
  each miss and each recompute it. So a fresh candidate is
  held back while an earlier request (an in-flight prefill, a queued
  continuation, or a candidate kept earlier in the same step) shares at least
  `max(prefill_token_budget, 0.5 * its remaining prefill)` leading tokens with
  it and the cache does not yet hold them all. The scheduler hashes each prompt
  once, the way the KV pool keys pages, and probes how many of the candidate's
  pages are resident each step. The hold lifts as soon as the leader's
  mid-prefill commits cover the shared run, so every follower is then admitted
  together and claims those pages. A cancelled leader, a bypass or
  media-without-span request, a recompute resume and a prefix shorter than the
  threshold never hold anything. If the holds would leave the step with no
  prefill and no dispatched prefill is left to commit, the oldest held request
  runs anyway. Inert without prefix caching. Counted by
  `max.cache.prefix_defer_count`, `max.cache.prefix_defer_saved_tokens` and
  `max.cache.prefix_defer_wait_steps` (see
  [instrumentation](instrumentation.md)).

For windowed-KV models a prefill chunk is capped by `--max-batch-input-tokens`,
which must be in `1..=ring_prefill_width`, and chunked prefill is required. The
window leaf draws its pages from the shared pool, and its demand is per step:
the chunk demands its window plus its chunk pages, so there is no per-class page
cap and no in-flight reserve. A long prompt that finds the pool short grows what
it can and otherwise waits or preempts like any other request (see
[Sliding-window attention](kv-sliding-window.md#sliding-window-attention)).

On a hybrid model with prefix caching on, a prefill chunk of a `Shared`
request whose prompt does not end on a page boundary is cut once, at the last
page boundary (`chunk_hint`; a `Bypass` request is never cut). A recurrent
state can only be checkpointed at a boundary a forward stops on, so the cut is
what publishes the prompt-end **recurrent rung** that the next turn or an
identical resubmission resumes from (see
[Rungs](recurrent-state.md#rungs-checkpoints-as-cached-pages)). The sub-page
tail runs in the next step, batched with other tails. A page-aligned prompt is
never cut, and ladder rungs never cut a chunk.

The policy does not implement priority classes or preemptive eviction.
Reactive decode OOM preemption happens in `Scheduler::construct_batch()` while
extending KV for decode rows.

When a request cannot grow its KV pages, the scheduler first asks the pool to
release sparse-offload pages (Hybrid HiSparse): pages it frees at once make the
grow retry with no victim, and pages a launched forward still reads hold the
row one step until that forward retires. `MACH_HISPARSE_FORCE_RELEASE=1` makes
every step release instead. See [KV cache: sparse
offload](kv-tiers.md#sparse-offload).

When nothing is releasable, the scheduler preempts the **youngest seated
request other than the head** (the oldest), recompute-only:
the victim's full pages are committed to the prefix cache, its request returns
to the queue keeping its arrival order, and its resume is a normal admission
that hits the cache. The head self-preempts only when it is alone, after waiting
up to 30 s for pins and leases to drain, and at most
`MAX_EXTEND_OOM_SELF_PREEMPTS` times before it fails with
`KvAdmissionExhausted`. While a blocked head waits, nothing newer is admitted.
Overlap releases remain leased until the in-flight forward retires. When the
lone head is waiting, `construct_batch()` returns no batch with work pending,
and the driver loop parks on `Scheduler::kv_wait_deadline()` rather than on a
retry timer. The full rules are in
[KV cache: preemption and progress](kv-scheduling.md#preemption-and-progress).

## MLA prefill context budget

MLA prefill decompresses a step's context into a one-shot window. A pipeline
artifact records the window as its `engine_config.max_batch_total_tokens`, and
the artifact boot caps each replica's prefill context at it: the sum of each
row's cached plus active tokens, rounded up to the KV page size
([serving](serving.md#serving-a-pipeline-artifact)). The cap is separate from
the new-token budget in `--max-batch-input-tokens`.

The cap counts as MAX Serve's `TotalContextTokenBudget` does, per replica. A
mixed step's decode rows count first, and the scheduler shrinks prefill chunks
and defers prompt rows to fit the room left. It checks the bound again after
admission discovers a restored prefix. Prefill and decode share a step under
in-flight batching, as on any other model.

Single-token decode does not consume decompression scratch, so a decode-only
step is capped only around a widened row: one that feeds more than one token
in a step. A widened row counts against the window like a prefill row. Spec
verify rows are not widened here: the window binds context-encoding and mixed
batches, and a decode-only verify batch is bounded by the KV pool instead.

## Batch construction

`Scheduler::construct_batch()` is the boundary where logical scheduling becomes
executor input.

```mermaid
flowchart TD
  A[Drain incoming] --> B[Process cancellations]
  B --> C[Sweep stalled decoders]
  C --> P0["KV prologue: flush saves, poll tier, lift barriers"]
  P0 --> D[Build SchedulingState snapshot]
  D --> E[Filter in-flight and Loading requests]
  E --> F[Park grammar requests still compiling]
  F --> H[Policy.schedule]
  H --> J["Admit prefill rows: can_satisfy, then admit"]
  J --> M{Include decode?}
  M --> N[Build decode rows]
  N --> Q["grow KV pages; on OOM preempt a victim"]
  Q --> R[Build one KvStepInputs per replica]
  R --> G[Attach the grammar mask gate]
  G --> S[Attach spec draft tokens]
  S --> T["Prepare inputs + build vision"]
  T --> U[ReadyBatch]
```

The key invariants are:

- Requests already dispatched are excluded from normal policy snapshots through
  `in_flight`. This prevents double-scheduling while async execution is still
  running.
- `total_active_decode_count` still includes in-flight requests. The decode
  queue cap must account for work already dispatched, not only rows visible to
  the next batch.
- Prefill rows are admitted into the KV pool before they enter a `ReadyBatch`. A
  request that does not fit (`Seats`, `NoRoom`) recycles to the prefill queue
  and nothing behind it on that replica is admitted this tick (strict
  head-of-line); the scheduler falls back to decode when possible. A request
  that can never fit fails. A request whose prefix is loading from the dKV tier
  is seated but held out of batches until the load lands.
- With in-flight batching disabled, a successful prefill admission makes the
  batch prefill-only. Decode is included only when mixing is enabled, no prefill
  was requested, or all requested prefills failed to be admitted.
- A construct computes no grammar masks: the loop publishes them after the
  launch, through the step's gate
  ([gated grammar masks](constrained-decoding.md#gated-grammar-masks)). A row
  whose grammar ended or whose walk fails gets a fail-closed mask then.
- Before the grow loop, every replica leases a sparse-offload hot region to each
  decoding request that can hold one, so the lease may evict cached prefix pages
  but never competes with the step's own growth ([sparse
  offload](kv-tiers.md#sparse-offload)).
- Media-bearing requests add two steps around this flow: the scheduler pins
  each image's cache entry when a chunk first needs it and releases it after
  its last occurrence commits into KV. Preemption releases request pins;
  resumed prefill reacquires them. After the batch's token layout is final,
  `ReadyBatch::vision` receives the active embedding scatter indices and a
  lease that protects its entries through execution, independently of request
  cancellation. On a spec boot a vision batch runs through the fused graph,
  which admission requires to take image embeddings: as a context step, or,
  under fixed-width mixed verify, as a mixed step that verifies its decode
  rows' drafts. See
  [multimodal serving](multimodal.md).

## The driver loop

`Engine::run()` drives scheduling and execution from one thread:
`construct_batch()`, then `execute()` (plain) or `launch()`
(overlap), then `advance()`. Under overlap the loop retires batch N-1 after
launching batch N, so at most two batches are un-retired at once; that depth is
structural, not configured. Without overlap the loop is serial. The two loop
shapes are described under
[the engine loop](architecture.md#the-engine-loop); the overlap feed and the
retire/launch ordering are on the
[overlap scheduling](overlap-scheduling.md) page.

When the loop has no schedulable batch it parks, charging the wait to
`sched.idle`. Before it blocks it polls the dKV tier's outstanding offloads, so
a burst's tail retires instead of waiting for unrelated traffic; that poll is
not free (see [dKV](dkv.md)). It runs on every park, not only a quiescent one:
settling a transfer releases finished leases and can free the pages a queued
request is waiting on. It wakes on a submit, a cancel, a finished grammar
compile, or a `reset_prefix_cache` call (an inline reset can free pages for a
queued request, and the loop serves a queued reset before it parks); at the
earliest watchdog deadline; at the KV wait deadline
(`Scheduler::kv_wait_deadline()`) while a lone stuck head is waiting for pins
and leases to drain; and, while a tier load or offload is still in flight, after
a short retry to poll it again. The old idle reclaim and forced-admit paths for
a saturated windowed class are gone: out-of-window pages are reclaimed inside
`grow`, and a blocked head is unblocked by the preemption rules above.

## Speculative decoding interaction

Speculative decode adds two quantities that must stay distinct, the draft
width `K` and the verify KV reserve (`K + 1` plus the drafter's reach);
[batching](batching.md#speculative-decoding-adds-a-third-axis) defines them.

```mermaid
flowchart LR
  A[Batch] --> B{Verify eligible?}
  B -->|No| C["Context step, K = 0"]
  B -->|Yes| D[Attach draft_tokens B x K]
  D --> E["Reserve K+1 target KV"]
  C --> F[Executor runs fused spec graph]
  E --> F
  F --> G["ExecutionResult sampled_tokens + next_drafts"]
  G --> H["advance commits tokens, stores next_drafts"]
```

A spec boot runs every forward through the fused spec graph. A decode-only
batch of width-one rows verifies its drafts, and under
[mixed verify](speculative-decoding.md#in-flight-batching--spec) a mixed
batch does too, with MAGIC drafts on its prompt rows. Every other batch runs
as a `K = 0` context step: prefill chunks, prefix-hit suffixes, and other
mixed prefill+decode batches.

Every spec forward returns `spec_next_draft_tokens` for every row, and
`advance()` stores them in per-request `SpecState` for the next verify. A
result without them panics, as does a failed synchronous spec step: there is
no other forward to fall back to. Under overlap, a launch the async chain
declines reruns synchronously, a failed launch exits the engine, and a failed
retire fails its rows.

## Overlap interaction

Overlap is the only mode that intentionally re-includes an in-flight decode row
in the next batch. See [overlap scheduling](overlap-scheduling.md) for helper
MEF details.

```mermaid
flowchart TD
  A[construct N] --> B[launch N]
  B --> C["construct N+1 while N is in flight"]
  C --> D[Re-include prev decode rows]
  D --> E[Device future-token helpers supply N outputs]
  E --> F["retire N / advance N"]
```

Overlap-specific invariants:

- `overlap_active` is set by the driver loop that actually runs
  dispatch-before-commit. It is not inferred from config or executor capability
  alone.
- Only rows the step in flight feeds on the device may be re-included: the
  chains of its `StepFeed`, which the construct stamps on the step's KV flight
  record and which retire with it. Prefill rows are never re-included.
- Only a batch that runs on an async chain feeds any row, and only
  such a batch takes a re-included row. On a spec engine that means a
  spec-eligible batch: an eager one runs synchronously from host state, so
  its rows wait for their step to commit.
- A decode-only batch waits for an in-flight prefill to commit, except under
  overlap on a plain engine, whose prefill rows join it, and on a spec engine
  whose executor launches context steps on a chain and whose verify steps
  overlap. There the verify step launches behind the context step without its
  rows. See
  [overlap scheduling](overlap-scheduling.md#decode-behind-a-context-step).
- Plain decode uses the entry's `inflight_decodes` to bump
  `cached_token_count` by the number of launched-but-not-committed decode
  steps; the step chain feed then writes tokens only.
- Spec overlap does not use the fixed plain-decode bump. Its device helper owns
  the variable `num_accepted + 1` cache-length update, so it reserves
  `2 * (K + 1)` target KV positions, plus the drafter's reach, when overlap is
  active.
- Terminal requests under overlap may have a following overrun token in flight.
  `advance()` discards that token and defers KV/slot release by one step so
  in-flight GPU work does not read pages that have already been reused. Under
  spec overlap, a row that the verify step in flight is certain to end, with
  at most one token left before its output budget or `max_seq_len`, sits out
  the next step instead. See [overlap scheduling][spec-overlap-acceptance].

[spec-overlap-acceptance]: graph-capture.md#sampled-output-and-acceptance-under-spec-overlap

## KV-less admission (image generation)

A diffusion request (`SubmitKind::Image`) rides the token lifecycle unchanged
(admission, one prefill (the text encode), N decode steps (one denoise step
each), retirement by the `Length` countdown) against a unified KV cache with
**zero leaves**, the cache of a model that stores no KV. Every admission
succeeds holding zero pages, so a prefill is admitted on batch capacity alone,
and KV-pressure preemption is structurally unreachable.

The diffusion boot's policy config (`EngineParts::diffusion`) turns off chunked
prefill and in-flight batching: a text encode is never split across steps and
denoise steps never share a batch. v1 pins `max_batch_size = 1`, so one request
runs per step and requests serialize FIFO. Each row carries the request's
`DiffusionJob` (an `Arc` copied into every step's `SequenceInfo`), and each
step's sampled token is the completed step index, the progress signal the
service streams.

## Data-parallel prefill mixing

Under data parallelism the replicas run one forward, so a prefill step on one
replica stalls the other replicas' decoders for its whole length. Where a step
can mix prefill into decode, every data-parallel step does when
`--enable-in-flight-batching` is passed: each replica's decoders run beside
its own prompts and beside the other replicas'. In-flight batching is off by
default on every boot (including data-parallel boots). A step can mix on a
boot without speculative decoding and on a speculative boot that serves mixed
verify. A speculative boot whose verify does not take prompt rows refuses
`--enable-in-flight-batching` unconditionally (regardless of overlap).
`--no-enable-in-flight-batching` overrides an earlier
`--enable-in-flight-batching` flag to keep steps unmixed.

Beside decode rows, a replica's prefill takes what the step's token budget
leaves after the decode tokens: the export's `prefill_token_budget`. A
prompt-only step gets the same budget. Under steady traffic nearly every step
carries decode rows, so the budget is the knob for how much prefill a decoding
step carries: a smaller one streams a long prompt in more, cheaper chunks, and
each chunk still slows every replica's step.

## Data-parallel prefill hold

Under data parallelism a prompt on one replica slows every other replica's
decoders for its step: for a whole prefill step where steps do not mix, and
by its tokens beside the decode rows where they do. The hold keeps a lone
prompt queued, and runs decode steps meanwhile, so that prompts arriving on the
other replicas can join it in one slow step. It is off by default:
`--dp-prefill-max-hold-us` turns it on with a ceiling in microseconds, and
`--dp-prefill-balance-threshold` says how even a step must be to run before
the ceiling. A hold off by default costs no deployment TTFT it did not ask for;
MiniMax-M3.1 EP8/DP2 serves on a 1.5 s ceiling and a 0.9 threshold.

On B200, MiniMax-M3.1 EP8/DP2 with the M3.1 stage's flags (which pass
`--enable-in-flight-batching`, so its steps mix) and mixed prefill
uncapped, long-chat traffic: a 1.5 s ceiling with a 0.75 threshold gave 397
tok/s/GPU closed loop at 36 sessions and 419 at 44, and 410 open loop at 0.334
sessions a second with TTFT P90 1.42 s, pairing 90% of prefill steps across the
replicas. Without the hold, 345, crashing twice at 1.5 times the open-loop load
on a 1.02 GB graph-capture allocation; with the hold off and a 2,048-token mixed
cap, 291. MiniMax's 0.9 threshold is unmeasured on B200.

With the hold on, each step that would carry prompts beside decode rows:

1. Runs them when the replicas' prompt work is even enough: their mean prompt
   tokens over the busiest replica's, `sum / (DP * max)`, reach
   `--dp-prefill-balance-threshold` (default `0.75`). One replica prefilling
   reads `1 / DP`; every replica carrying as much as the busiest reads 1.
   Every replica prefilling is not enough on its own: a short chunk beside a
   long prompt still leaves its decoders stalled for most of the step. A
   threshold at or below `1 / DP` runs every step at once.

2. Runs them once a prompt reaches its deadline.

3. Otherwise holds them.

A prompt gets one deadline, when it is first held: its arrival plus the
ceiling. Later passes never extend it, and queue time counts against the
ceiling, so a prompt queued behind others gets no fresh hold when it reaches
the head. A prompt that runs unheld gets no deadline: a later chunk of it,
alone on its replica, is held like any prompt, up to its arrival plus the
ceiling. A queue building behind a held prompt does not release it; the prompt
runs with a partner or at its deadline. A replica the KV-pressure valve dropped
new prefill from this step is left out of the hold's loads, since it cannot
take a partner prompt; with no other replica holding prompts, the step runs. A
prompt whose tier lookup or load is still landing is not in the queue the step
is built from, so its tokens count on no replica. An idle engine never holds.

The ceiling is wall time rather than a count of decode steps: whether a
partner arrives in time depends on the arrival rate, and the cost is TTFT,
both in seconds. A lone prompt with no partner coming waits out the whole
ceiling, so at light load the hold costs TTFT for little decode time. In
sched-sim over M3.1 long chat at DP2, DP4 and DP8 from light load to near
saturation, and dense AgentX at DP4, 1.0 s raised TPOT P50 up to 7% over
1.5 s at light DP8 load; 2.5 s raised TTFT P90 up to 53% at light load. The
boot logs the ceiling (`dp prefill hold: ceiling`, or `dp prefill hold: off`).

The `dp prefill pairing`
log counts lone, mixed and paired prefill steps, `held` and `expired`
(rule 2) decisions, and each other release by reason every 2,000 events:
`balance` (rule 1) and `no_decode` (no decode rows, or an eviction
pending).

Under expert parallelism, each MoE all-to-all is a barrier, so a prefill chunk
on one replica makes all replicas wait at each layer; that is the stall the
hold trades against TTFT.

sched-sim's M3.1 EP8/DP2 fixture models mixed verify, as the stage serves it.
Closed loop at 36 sessions, prefix caching off, it gives 348 tok/s/GPU with a
1.5 s ceiling, 277 without a hold and 274 with the hold off and the 2,048 cap,
the B200's order. Open loop at 2 s think time, the 1.5 s ceiling stays
unsaturated up to 0.4 sessions a second at DP2 and 0.5 at DP4 and DP8.
`scorecards/long_chat_m31_*` pin the DP2 runs. The sched-sim tests
run with a 1.5 s ceiling unless an arm sets its own.

The balance threshold trades TTFT for decode time: higher holds longer, which
costs TTFT and buys TPOT. Swept in sched-sim over long-chat, agentic-coding and
AgentX shapes with M3.1's step costs, and AgentX and long-chat shapes on a dense
Gemma fit, at DP2, DP4 and DP8 and two open-loop loads each, the middle of the
range (`0.75` at DP2, where the other replica carries half the busiest's tokens)
reaches most of the best threshold's TPOT gain over no hold in unsaturated runs;
saturated runs keep gaining throughput toward `0.9`.

## KV-pressure decode priority

A replica's pool can fill until a new prompt's pages would come out of what
its running decoders still need: admitting it risks an extend-OOM preemption
of a decoder mid-stream, which costs far more than the prompt's TTFT. MAX
Serve's `TG_PRIORITY_KV_PERCENTAGE` rule reads the same signal at its step
choice, and the engine applies it in the two layers described below.
`--decode-priority-kv-pct` sets the threshold, in `[0, 100)`; the default is
MAX's 90%. One threshold serves every engine and every data-parallel degree.

The threshold reads the share of the pool that requests hold: each leaf's
held pages, in huge pages, over the pool's huge pages, with cached pages
counted as free, like vLLM's `kv_cache_usage`. It is measured per replica,
never pooled across data-parallel replicas, applies whatever the
data-parallel degree is
(a one-replica engine holds new prefill the same way), and only a replica
with running decoders applies it. Past the threshold:

- the step drops every prefill row that does not already hold KV, so a seated
  chunk keeps its seat and its steps and only new prompts wait, queued and
  unharmed; and
- the claim round holds a new prompt's admission until the replica falls
  back below the threshold, so the pages a decoder still needs are never
  handed to a prompt first.

Neither layer holds the replica's oldest
[recompute waiter](disaggregation.md#recompute-waiters) under incremental
output reserve, or the import fallback that stands in for one. Grants already
leave its demand and, once it closes its replica, no other new work is admitted
there. Holding it as well would fail it at `--kv-recompute-wait-max-ms` behind
long outputs, or hold a fallback with no bound while imports keep the pool
full. It still waits for its pages like any admission. MAX has no recompute
waiters, so this departs from its rule only for rows MAX would not have.

The two layers read the same pressure in the same tick, so either suffices;
the step drop is the port of MAX's rule and the claim gate keeps a prompt
that slips past the choice (a policy that offers rows the drop did not see)
from taking the pages anyway. The `dp prefill pairing` log counts
`relief_valve` steps the valve dropped a row from.

## Data-parallel placement price

Under data parallelism every request is bound to one replica for its whole
life. The binder (`bind_data_parallel_requests()`) places each still-unbound
request on the replica minimizing `(closed, queued_tokens, loads)`: open
replicas first, then the queued-token score, then the seat count.

Both resident decoders and pending prefills feed that ledger. A prefill is
priced at its unprocessed prompt tokens after the replica's local prefix hit.
A resident decoder is priced at a flat seat, approximately one eighth of the
replica's prefill chunk, plus a context surcharge. The surcharge ramps
linearly over `max_seq_len` of cached context, up to seven more seats.
Using the sequence-length ceiling keeps contexts beyond one prefill chunk
distinguishable. A decoder near that ceiling approaches the eight-seat cap
even with a small `max_seq_len`.

The cap applies per row; accumulated surcharges can outweigh prefix reuse.
For an unbound prefill, the score adds its replica-local uncached work to
the resident load, plus a penalty equal to the extra work compared with the
best prefix hit. For a fresh follow-up whose `H`-token history is cached
only on one replica, the cold replica pays `2H` more. A larger load
difference can therefore send the follow-up to the cold replica, even with
equal row counts. Large histories favor reuse; smaller prefixes can be
recomputed to avoid a heavier decoder replica.

When peer copies are enabled, every replica prices the same resident prefix
as a hit. Placement also charges the pages missing locally at their token span.
This keeps a follow-up on the replica holding its history while the queue
difference is smaller than the copy, then allows a busy replica to yield.
The charge is a placement heuristic; the actual copy remains subject to
admission capacity and source-reserve checks.
Placement probes device-resident pages, not host-tier presence. A prefix
present only in the shared host tier is found at admission after binding.

Two consequences worth knowing. First, the surcharge prices what a replica
already holds; it does not place the rows that pay it. Second, on a
disaggregated decoder every row arrives as a landed import whose binding was
already minted by `unified_start_import()`'s placement order, before the binder
runs — imports are therefore not steered by this price at all. What the
surcharge steers is the unbound queue the binder places: context-extension
prefills and non-import decodes, away from the replica carrying the heaviest
cached context.

## Observability

Useful scheduling-related diagnostics:

| Signal                                               | What it tells you                                                                                                                                                                                                                                                                      |
|------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_ENGINE_SPEC_METRICS_INTERVAL_SECS`             | Periodic spec engagement, fallback, and acceptance metrics while serving.                                                                                                                                                                                                              |
| The digest's phase table                             | Where the loop's host time goes: the `sched.construct`, `sched.advance`, and `sched.idle` leaves and the executor's leaves, with details inside them: one per region of batch construction (`sched.construct.*`, see [instrumentation](instrumentation.md)) and `sched.idle.dkv_poll`. |
| `MACH_OVERLAP_STATS_SECS`                            | Periodic overlap counters: pipelined and drained retires, mask gate waits.                                                                                                                                                                                                             |
| `MACH_HISPARSE_FORCE_RELEASE`                        | Forces a sparse-offload release every step, so smoke tests run the hot-buffer path without pressure. See [sparse offload](kv-tiers.md#sparse-offload).                                                                                                                                 |
| `max.kv.hisparse_*`                                  | Sparse-offload mirror pages, hot regions and reclaims per replica. `max.cache.kv_holds{outcome="sparse_retire"}` counts the rows held for pages a launched forward still reads.                                                                                                        |
| `hold_attempts`, `hold_hits`, `hold_misses`          | Whether the bounded hold is firing and whether the cap covers request arrival latency.                                                                                                                                                                                                 |
| `terminal_advances`, `unsaturated_terminal_advances` | Whether terminations happen where the hold could not have been armed. See [overlap scheduling](overlap-scheduling.md#observability).                                                                                                                                                   |

## Related docs

- [Batching model and terminology](batching.md)
- [KV cache](kv-cache.md)
- [Recurrent state pools and checkpoints](recurrent-state.md)
- [Speculative decoding](speculative-decoding.md)
- [Overlap scheduling](overlap-scheduling.md)
- [Multimodal serving](multimodal.md)
- [Diagnostics](diagnostics.md)
