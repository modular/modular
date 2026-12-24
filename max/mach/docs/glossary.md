# Glossary

Mach's vocabulary, in one place. Each entry says what the term means here and
names the doc that owns the detail.

Read this when a name in the code does not mean what it means elsewhere. Three
words carry more than one sense and are marked as such: *drain*, *step*, and
*commit*. *Leaf* means a KV pool leaf below and a phase summed against wall
clock in telemetry.

## Request lifecycle

| Term        | Meaning                                                                                                                                                                                                                                                                            |
|-------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Request     | One client generation call: prompt tokens, sampling parameters, an optional grammar, and its output stream.                                                                                                                                                                        |
| Submit      | Hand a request to the engine. It lands in an incoming queue and does not become the scheduler's until the scheduler drains it.                                                                                                                                                     |
| Admit       | Select a queued request into a batch, which admits it into the KV pool and claims its first pages. Admission is what a full KV pool blocks.                                                                                                                                        |
| Prefill     | Process a request's prompt. Produces its first generated token.                                                                                                                                                                                                                    |
| Decode      | Produce one further token for a request that has already prefilled.                                                                                                                                                                                                                |
| In flight   | Dispatched to the executor and not yet committed. In-flight rows are filtered out of later batches so no request is scheduled twice.                                                                                                                                               |
| Terminate   | End a request: end-of-sequence token, `max_new_tokens`, `max_seq_len`, cancellation, or a failure. A stream also terminates on consumer backpressure, a closed consumer, a numerical failure (nothing streamable), or a grammar enforcement failure (`StreamTerminationReason`).   |
| Cancel      | A client-side stop. Queued on submit's thread and applied inside `construct_batch`, so a cancelled in-flight row finishes its launched forward and stops there.                                                                                                                    |
| Preempt     | Evict a running request under KV pressure and return it to the prefill queue. It keeps its id and re-prefills. Also called *recycle* when the request evicts itself.                                                                                                               |
| Token spine | The request lifecycle above plus the types that thread it (`Request`, `ReadyBatch`, `SequenceInfo`, the KV claims). Other modalities ride it where its units map (vision as prompt rows; a denoise step as one decode) and go parallel where they do not (KV pages for diffusion). |

See [scheduling](scheduling.md).

## Batching

| Term           | Meaning                                                                                                                                                                         |
|----------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ReadyBatch`   | The scheduler-to-executor handoff: the rows to run, their tokens, and every piece of KV metadata the executor needs. The executor never reads the KV cache manager at run time. |
| Row / sequence | One request's slot in a batch.                                                                                                                                                  |
| Batch type     | `prefill`, `decode`, or `mixed`. Mixed is off by default.                                                                                                                       |
| Construct      | Build the next `ReadyBatch`: drain submissions, apply cancellations, sweep stalled decoders, ask the policy, claim KV, attach a grammar step's mask gate.                       |
| Saturated      | The batch holds `max_batch_size` rows, so pipelining it buys no throughput.                                                                                                     |
| Dispatch       | Select rows into a batch and mark them in flight. It no longer means "send over a channel" — there is no queue between the scheduler and the executor.                          |
| Withdraw       | Undo a construct that withdraws before it builds its step. The rows return to the queue.                                                                                        |
| Abandon        | Give up on rows whose result was lost. They cannot be re-queued, because whether they ran is unknown.                                                                           |

See [batching](batching.md) and [scheduling](scheduling.md).

## The engine loop

| Term         | Meaning                                                                                                                                                                                                                        |
|--------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| The loop     | One thread (`engine:loop`) that constructs a batch, runs it, and commits the result. There is exactly one.                                                                                                                     |
| **Step** ①   | One iteration of the loop. `Engine::step()` runs exactly one on the caller's thread.                                                                                                                                           |
| **Step** ②   | One decode position inside a forward pass. A decode row advances one a launch; a spec step's `K + 1` positions are not steps.                                                                                                  |
| Launch       | Enqueue a forward pass without waiting for it.                                                                                                                                                                                 |
| Retire       | Wait for a launched batch's results to become host-visible, then return them.                                                                                                                                                  |
| Advance      | The scheduler's operation that applies a result: append tokens, check stop conditions, release KV, wake clients.                                                                                                               |
| **Commit** ① | What `advance` does to a result — the loop's `commit()` calls it and accounts for what terminated.                                                                                                                             |
| **Commit** ② | Accept a speculative draft token, in speculative decode.                                                                                                                                                                       |
| **Commit** ③ | Mark KV pages reusable by the prefix cache.                                                                                                                                                                                    |
| Park         | Block when there is no schedulable batch. Charged to `sched.idle`.                                                                                                                                                             |
| **Drain** ①  | Empty a queue into state: `drain_incoming`, and `drain_cancellations` inside `process_cancellations`. The `Vec::drain` sense.                                                                                                  |
| **Drain** ②  | Retire the in-flight batch *before* the next launch, so no forward pass hides its cost — the pipeline sense. `tail drain` when nothing else was schedulable; `prefill drain` before a synchronous step.                        |
| **Drain** ③  | Let in-flight requests finish during shutdown, before the server stops.                                                                                                                                                        |
| Turn         | One loop iteration, when discussing whether it pipelines. A *serialized turn* gives up pipelining deliberately.                                                                                                                |

See [architecture](architecture.md#the-engine-loop) and
[scheduling](scheduling.md).

## Overlap scheduling

| Term              | Meaning                                                                                                                                                                                       |
|-------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Overlap           | Dispatch-before-commit: launch batch N before retiring N-1, so host work runs behind the forward pass. On by default; it needs the artifact's overlap feed.                                   |
| Pipelined retire  | A retire that happened after the next launch, so the device was busy through it. The point of overlap.                                                                                        |
| Serialized retire | A retire with nothing launched behind it. Costs its full wall time.                                                                                                                           |
| Keepalive         | Tensor references the chain holds until the forward that reads them has retired.                                                                                                              |

See [overlap scheduling](overlap-scheduling.md).

## KV cache

| Term                        | Meaning                                                                                                                                                                                                                                                                                                                     |
|-----------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Arena                       | The one `uint8` device allocation per device (per DP replica) that holds the null region, every huge page and the fixed-shape workspace.                                                                                                                                                                                    |
| Leaf (KV)                   | One region kind of the arena with its own page shape: a KV group, a recurrent conv or state pool, a draft group, or a per-request spec shadow or ring. Kinds: `Full`, `Window`, `Recurrent`, `Scratch`.                                                                                                                     |
| Huge page                   | `H` arena bytes (the LCM of the leaves' page bytes), typed to at most one leaf at a time and carved into that leaf's little pages. A huge page holding nothing live can be retyped to another leaf.                                                                                                                         |
| Little page                 | One leaf's page: `page_size` tokens of every layer for a paged leaf, or one request's whole state for a recurrent leaf. Little id `0` is the null page of every leaf.                                                                                                                                                       |
| Pristine, evictable, active | KV block states, for little and huge pages alike: pristine is empty (a pristine huge page is untyped); evictable holds nothing active but has cached little pages, so an evictable huge page is the cheapest to retype; active is held by a request, lease or pin. A huge page takes the highest state of its little pages. |
| Group                       | One set of KV tensors in the model graph, with its own head geometry. Each group is one paged leaf.                                                                                                                                                                                                                         |
| Admit (pool)                | Allocate a request's hit pages, first chunk and scratch pages atomically, or refuse (`Seats`, `NoRoom`, `NeverFits`).                                                                                                                                                                                                       |
| Grow                        | Add pages during decode or the next prefill chunk, all or nothing. Can fail under pressure and trigger preemption.                                                                                                                                                                                                          |
| Commit                      | Publish a request's full computed pages to the prefix cache, after the forward that computed them retires.                                                                                                                                                                                                                  |
| Release                     | Return a request's pages as a lease.                                                                                                                                                                                                                                                                                        |
| Lease                       | Pages detached from a released or preempted request but not yet freed, because an in-flight forward, an offload or a reader may still touch them. Freed when the last clone drops.                                                                                                                                          |
| Seat                        | A request admitted and not yet released or preempted. Seated requests never exceed `--max-batch-size`.                                                                                                                                                                                                                      |
| Prefix cache                | Reuse of committed pages across requests that share a prompt prefix, keyed by a chained aHash page hash. The hit is a joint depth every leaf can serve.                                                                                                                                                                     |
| Anchor window               | A window leaf's window ending at the prompt end, the page-aligned whole prompt, a stride boundary, or the branch point: what a later hit anchors on; commit writes through all but a branch-point one.                                                                                                                      |
| Ring prefill                | Chunked prefill for a windowed (sliding-attention) model. `ring_prefill_width` caps one chunk.                                                                                                                                                                                                                              |
| Null page                   | Little id `0` of every leaf, aliasing the arena's null region, so lookup-table padding resolves in bounds. A write sink, never trusted for reads.                                                                                                                                                                           |
| Boot floor                  | The minimum number of huge pages: what one maximum-length request needs (at least one per leaf). Below it, a pipeline artifact boot cuts the max length to the longest whole-page length that fits; any other boot is refused.                                                                                              |
| Cordon                      | Holding a request out of the batch while its external prefix load is in flight, so its forward never reads unfilled KV. Rolled back and failed past a deadline.                                                                                                                                                             |
| Export                      | A prefill engine computing a request's KV for another engine to read, holding the pages under an export lease, and returning a KV handle instead of a token.                                                                                                                                                                |
| Import                      | A decode engine reading a request's KV through a KV handle into pages of its own, then decoding from the last prompt token.                                                                                                                                                                                                 |
| KV handle                   | What an export returns: an opaque, versioned description of the held pages that only `engine-disagg` parses.                                                                                                                                                                                                                |
| Export lease                | How long an export holds its pages for a reader. Distinct from the overlap lease above: it ends on the reader's release, the router's, or its deadline.                                                                                                                                                                     |

See [KV cache](kv-cache.md), [GPU memory](gpu-memory.md), and
[disaggregation](disaggregation.md).

## Recurrent state

| Term         | Meaning                                                                                                                                                                                    |
|--------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| State pool   | A hybrid model's recurrent-layer state: two coupled `Recurrent` leaves (conv and state), one little page per request each, drawn from the same arena as the KV leaves.                     |
| Rung         | A checkpoint of a request's recurrent state at a page-aligned depth, published as an ordinary immutable cached page under the chain key. A hybrid model reuses a KV prefix only at a rung. |
| Successor    | The second page pair a request holds while prefix caching is on: the live pages are redirected to it so the previous pair can be published as a rung without a copy.                       |
| Scratch leaf | A per-request page (spec ring, MTP or DSpark shadow) that is charged at admission, held for the request's life, and never cached or published.                                             |

See [Recurrent state pools and checkpoints](recurrent-state.md).

## Speculative decode

| Term    | Meaning                                                                                                                                                                                                             |
|---------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Draft   | Tokens proposed cheaply for the target model to verify. An MTP model drafts from its own head (`spec_self_draft`); DFlash2 and DSpine load a separate drafter checkpoint from `--spec-model-path`.                  |
| MTP     | Multi-token prediction: the model emits `k` draft tokens alongside its own next token.                                                                                                                              |
| DFlash2 | Block drafting by a separate drafter with its own windowed draft KV cache. Selected by a `dflash2` pipeline artifact.                                                                                               |
| DSpine  | Block drafting by a separate drafter that refines a top-K candidate set per slot from tapped target hidden states, and shares the target's embedding and vocabulary head. Selected by a `dspine` pipeline artifact. |
| Accept  | Keep a draft token because the target model agrees with it. Rejection discards the rest of that row's drafts.                                                                                                       |
| Context | A fused spec forward with `K = 0`: it verifies no drafts but proposes the next. Prefill, mixed batches and decode that cannot verify run one. A failed synchronous one is fatal.                                    |

See [speculative decoding](speculative-decoding.md).

## Telemetry

| Term       | Meaning                                                                                                                                |
|------------|----------------------------------------------------------------------------------------------------------------------------------------|
| Phase      | A named region of engine host time. One identifier serves the profiler range, the OTLP span, the metric attribute, and the digest key. |
| Leaf       | A phase summed against wall clock. Leaves are mutually exclusive, so they partition the window.                                        |
| Detail     | A phase nested inside a leaf: reported, never summed, rolled up by dot prefix.                                                         |
| Scope      | A container that brackets other phases. Emits a profiler range, records no time.                                                       |
| Blocking   | A phase spent waiting rather than doing work a change could remove. Optimizing one means making something else faster.                 |
| Starvation | Blocking with nothing to run, as distinct from waiting on the device. `sched.idle`.                                                    |
| Digest     | A single JSON or Markdown report of a window: phases, the bound verdict, findings, and observations.                                   |
| Finding    | A digest conclusion that cleared a stated threshold, carrying the line it turned on and the gates it passed.                           |
| Bound      | What limited the window: `gpu`, `host`, `idle_starved`, `mixed`, or `unknown`.                                                         |

See [instrumentation](instrumentation.md), [tracing](tracing.md), and
[profiling](profiling.md).

## Build and runtime

| Term                 | Meaning                                                                                                                                                  |
|----------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------|
| MEF                  | A compiled MAX executable: a model exported for a fixed batch size, sequence length, and page size. Run-time flags must match what it was exported with. |
| `RuntimeBridge`      | Mach's surface onto the MAX C API. The only place MAX calls happen.                                                                                      |
| Executor             | Runs one batch through MAX and returns sampled tokens. Owns the sampler and graph capture.                                                               |
| Graph capture        | Recording a decode forward once as a CUDA graph and replaying it, to remove per-step launch overhead. Separate from overlap.                             |
| Persistent input map | Device buffers reused across steps, so a step rewrites contents rather than reallocating.                                                                |
| Graph input stager   | The owner of an input map's per-step device inputs: writes their host bytes into fresh pinned staging and sends them in one batch of copies per device.  |
| Input arena          | One device buffer holding a stager's inputs of at most 64 KiB that share destination devices, each at a 256-byte boundary, so they copy together.        |

See [build](build.md) and [architecture](architecture.md).

## Related docs

- [Documentation index](README.md) — the full list of topic docs.
- [Architecture](architecture.md) — component ownership and the engine loop.
- [Scheduling](scheduling.md) — the request lifecycle in detail.
- [KV cache](kv-cache.md) — the pool's geometry, page and lease vocabulary.
- [Instrumentation](instrumentation.md) — the phase and digest vocabulary.
