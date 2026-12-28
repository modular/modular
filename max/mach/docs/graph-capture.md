# Graph capture

Graph capture records a model's forward as a CUDA graph and replays it, which
takes the per-step launch cost out of the decode loop. This page owns those
mechanics: the replay key, what a warmup sweep buys, what capture costs
against the eager room it has to leave free, and how capture composes with
overlap scheduling on the plain-decode and the speculative paths. Read it when
changing the capture runner, the warmup sweep, the memory floor, or the
in-place feeds that let a replay and an overlap chain run together.

A CPU export never captures: the CPU has no device graph builder, so the boot
runs it eagerly whatever the capture flags say. See
[Serving on the CPU](cpu-serving.md).

## Overlap and capture

Overlap and `--device-graph-capture` run together on the plain-decode and the
spec paths — see
[Spec decode: the same shape, fed in place](#spec-decode-the-same-shape-fed-in-place).
The artifact ships its feed (the `overlap_feed` role), so the flags are just:

```sh
--device-graph-capture
```

A replay cannot rewire an input slot: MAX validates a replay against the
buffer addresses the graph was captured with. So the overlap feed scatters the
tokens **in place** into the input map's own token buffer — the address the
capture baked — and an eager forward reads the same buffer.

The replay key is `(rows per replica, query width, MultiAttnKey)`
([the capture runner](#the-capture-runner)). Models with 256- or
512-wide heads, whose SM100 decode attention picks its own split-K count inside
one Mach partition count, keep the plain key for now. Overlap stages every
launch into the one input set the synchronous path uses
(see [Input sets](overlap-scheduling.md#input-sets)), so warmup captures each
shape once, as without overlap.

### The submission barrier before each replay

Greedy output is bit-exact against the eager overlap chain, and getting there
needs one non-obvious step: the launch path awaits the scatter before issuing
the replay.

MLRT enqueues a model execution from an AsyncRT worker, so `execute` returning
does not mean the work has reached a stream yet. Eager dispatches do not care —
they marshal their inputs through `prepareInput`, so AsyncRT orders a dispatch
behind whatever is writing its inputs. A replay has no such edge:
`M_replayModelSync` reduces its inputs to raw `DeviceMemory *`
(`collectInputMemories`) and submits straight onto the device-context stream, so
without the await the replay can be submitted *before* the scatter is. Awaiting
the scatter's results makes submission order match program order, and the shared
stream then orders execution.

This is the same discipline MAX Serve's overlap pipeline uses: it runs its
realize graph, waits for the returned buffers, and only then issues
`batch_inplace_copy` + `replay`
(`max/python/max/pipelines/lib/graph_capture.py`), whose assertion states the
premise directly — "single-stream ordering is the correctness premise".

The await is a *submission* barrier, not a GPU sync. Evidence: overlap + capture
sustains 4290 tok/s against overlap alone at 4156, which a per-step GPU barrier
could not do, and the pre/post cost of the await measures ~1% of TPOT.

Verified three ways, since the failure is silent: scatter + eager forward is
bit-exact, scatter + replay diverges on every request at the same token index,
scatter + await + replay is bit-exact again.

### Measured: capture and overlap are substitutes, not complements

Overlap exists to hide host time behind the GPU forward. Capture removes that
host time outright — `exec.launch` drops to a p50 of 48 us against a ~12 ms
decode step — so once capture is on there is almost nothing left for overlap to
hide, and its extra per-step scatter and retire bookkeeping show up as a small
net cost. That holds at every batch size measured, so it is not a small-batch
artifact:

gemma4-31B-NVFP4 TP2, sonnet-decode-heavy-prefix200, TPOT mean:

| Concurrency | capture only | overlap + capture |
|------------:|-------------:|------------------:|
|           4 |      8.39 ms |           8.41 ms |
|          16 |      9.24 ms |           9.35 ms |
|          64 |     11.87 ms |          12.15 ms |

So do **not** reach for overlap to improve TPOT on a plain decode-heavy workload
where capture already applies — capture alone is faster. What the combination
buys is the ability to run both at all, for deployments that want overlap's
other properties on a captured decode path; it is not a way to stack two TPOT
wins.

### Spec decode: the same shape, fed in place

A speculative artifact's context, verify and mixed verify steps ride the
overlap chain with and without capture. The artifact's one feed role,
`overlap_feed`, scatters the step in flight's next tokens and drafts over the
staged ones and advances each fed row's cache lengths on the device (see
[the pipeline artifact boot](overlap-scheduling.md#the-pipeline-artifact-boot)).
A replay reads its captured input map's own buffers, so the feed writes into
those buffers, and warmup captures each shape once.

**Submission order, not chaining.** A replay yields no async token for the
next step's feed to chain off, but it runs on the same device stream, so FIFO
order already places the feed after it. Stream order does not give submission
order, for the same reason the plain path needs it, so the launch awaits the
feed's submission before it issues the replay.

**Every device is fed.** A fed row's cache lengths advance on the device, not
the host, so a feed that reached device 0 alone would leave the other shards'
caches short, and the forward would attend over a truncated KV window. Boot
checks that the feed's destinations cover every cache-length input the decoder
takes on every device (`check_destinations` in `artifact/boot.rs`).

A step no captured graph serves (a context step, or a decode shape outside the
plan) launches its forward eagerly over the same staged inputs, behind the
feed's submission (`StepChain::launch` in `engine-rt/src/step_chain.rs`). It
still rides the chain, and it is never fed stale host state.

#### Grammar masks behind a captured step

A spec graph copies its grammar bitmask from one page-locked buffer
just before acceptance, behind a host-wait gate. The step in flight may still
read that buffer, so every write to it (gated masks, masks known at launch, or
the reset after a grammar step) is a host task on device 0's stream behind that
step, and the launch never waits for it. When the stream reaches the task, the
task closes the graph's gate and a runtime worker fills the buffer, then opens
the gate again. The next graph runs up to its bitmask copy, late in the step,
and stalls there only if the worker is late. While a fill is pending, the launch
leaves the gate to the worker, since opening it early would let the copy read a
half-written mask
([gated grammar masks](constrained-decoding.md#gated-grammar-masks)).

#### Mixed steps on the chain

Under mixed verify
([speculative decoding](speculative-decoding.md#in-flight-batching--spec)), a
verify step that carries prompt rows beside its decode rows rides the chain
too. The feed lands each row's token at its offset in the packed token input
(`ReadyBatch::token_offsets`), which on a decode step is the row index. A mixed
step runs eager, because a prompt chunk breaks the capture's
one-token-per-row input.

#### Export engines

An export engine (`--disagg-role export`) runs prefills alone and drops default
graph capture ([disaggregation](disaggregation.md#roles)). Under overlap each
prefill launches behind the one in flight. A context launch blocks until every
kernel of its forward is submitted, and the step in flight commits, handing its
KV off, only after the next step launches
([spec context steps](overlap-scheduling.md#spec-context-steps)). Under
`--scheduling-strategy sjf` an in-flight partial row holds no prompts, so every
replica prefills in every step
([default policy](scheduling.md#default-policy)).

#### Measured: what the combination buys on the spec path

gemma4-31B-NVFP4 TP2, sonnet-decode-heavy-prefix200 (600 requests, 550 in / 256
out), `--temperature 0 --ignore-eos`, greedy acceptance, K=3, two runs
per cell. All three columns pass `--device-graph-capture`; "capture" is the
current warmup, "+ overlap" uses the artifact's feed.

| Concurrency | metric      | capture | + overlap |     delta |
|------------:|-------------|--------:|----------:|----------:|
|           4 | tok/s       |  1370.2 |    1359.3 |     -0.8% |
|           4 | TPOT mean   | 2.83 ms |   2.81 ms |     -0.7% |
|           4 | TTFT mean   | 22.9 ms |   33.0 ms |    +44%   |
|          64 | tok/s       |  8171.8 |    8122.7 |     -0.6% |
|          64 | TPOT mean   | 6.76 ms |   6.89 ms |     +1.9% |
|          64 | TTFT mean   |  157 ms |    146 ms |     -6.8% |

Greedy output is bit-exact against the capture-only baseline on both arms —
captured replay and capture-miss — 8/8 requests at concurrency 8.

So the combination is a wash on throughput and trades TTFT against TPOT by
concurrency, which is what the ceiling predicts: with capture on, a batch-4 spec
step at TP2 is ~10.5 ms of GPU against ~240 us of exposed host work, so overlap
has about 2% to win and its own feed dispatch costs a similar amount. Reach for
it when you want overlap's admission behaviour on a captured spec path — at
concurrency 64 it is worth 7% of TTFT — not as a second TPOT lever stacked on
capture. The large win on this configuration came from capture *coverage*: see
[the capture runner](#the-capture-runner).

#### Sampled output and acceptance under spec overlap

Greedy output under spec overlap matches synchronous spec except near a
split-K boundary. A fed step's host bounds add `K + 1` for the uncommitted
window, so where the true cache length sits just under a boundary of the
attention's partition count (1024 or 1536 keys, for example), the fed step
splits the keys into more partitions than sync does. The changed reduction
order can flip a near-tie. On Nemotron-3.5 DSpark at one request at a time,
gsm8k with short prompts matched sync on 37 of 40 responses, with every miss
past 1024 keys; with 8-shot prompts every response first left sync's past
1529 keys, at equal accuracy. Sampled
output (temperature above 0) is a valid sample from the same distribution but
not bit-identical to sync's. A step's seed is the request seed plus
`max(reserved offset, prompt + generated)`, read when the step is built. Sync
builds a step after the previous one commits, so the offset is the true
context length. A fed step is built while the previous step is in flight, so
the context it reads is one step behind, and the offset falls back to the
previous step's plus one. Offsets still strictly increase within a request,
and every draw inside a step is keyed at a golden-gamma spacing off the step's
seed, so no two draws of a request share a key: the per-token marginals are
unchanged and only the realized sample differs. Plain-decode overlap commits
one token per step, so its reservation equals the true offset and its sampled
output matches sync.

A row that the verify step in flight is certain to end sits out the step
launched behind it. A verify step commits at least one token per row, so that
is a row with at most one token left before its output budget or
`max_seq_len` (`Scheduler::in_flight_step_ends`). A step behind it would
verify drafts for a request that has ended, and its retire would drop the row.
A row with more left may run on, so it rides the chain: holding it would cost
the request a step whenever the step in flight accepts too few drafts to end
it.

Any other end is not predicted: an EOS token, a stop string, or a budget that
only accepted drafts reach. The step behind the request's final step still
verifies drafts for it. Its tokens are discarded, and so is its row in
`max.spec_decode.avg_acceptance_length`, so acceptance matches sync on the
same output. The executor's spec counters, and the
`avg_accepted_len` that engine-benchmark reports from them, still count that
row: the executor cannot tell at retire that the request has ended. Under spec
overlap they can differ slightly from the metric.

## Graph capture under spec

### The capture runner

The artifact executor's capture runner (`engine-driver/src/artifact/capture.rs`)
ports MAX's `ServeGraphCaptureRunner`:

- A capture key is `(rows per replica, query width, MultiAttnKey)`: the key
  the KV tree resolves at the shape, and under speculative decoding at the
  draft's query width too. Cache length is not part of it.
- Decode plans every row count from 1 to the cap at every verify width, at
  every cache length a leaf names as a probe, and, where the kernels size the
  dispatch, at the last length of each key between two probes.
- Warmup walks the plan largest first and captures each distinct key once, so
  a key's graph is recorded at the longest bound that resolves to it.
- A served step aligns its cache length up to a probed one and stages the
  dispatch records of the aligned shape, so replay reads what capture
  recorded.
- Every data-parallel replica runs the same graph at the step's widest
  replica: the others grow by rows on the null page.
- Capture holds no free-memory floor while it runs. After warmup, every device
  must still hold the eager room the memory ledger keeps free, or the boot fails
  (`graph capture kept more than its share`). On a `vmm_grow` boot the check
  runs after the pool is backed instead of right after warmup. Under VMM the
  free figure also counts graph-pool blocks that eager allocations cannot use,
  so the check claims the room rather than reading free memory.
- A capture that fails ends the process: a boot that captures decode captures
  every key or does not serve.

### KV budget under capture

The [memory ledger](gpu-memory.md#the-memory-ledger) reserves eager memory
and a separate capture share before sizing the KV pool. MiniMax-M3.1 DSpark
measures that share with one eager decode on the stand-in cache, at the widest
capture shape with K drafts. No graphs are captured before sizing.

Capture holds no floor while it runs, so the floor does not inflate its
measured peak; the room check after warmup
([the capture runner](#the-capture-runner)) holds capture to its share.

## Parallel artifact capture

A DSpark pipeline artifact with parallel target caches captures padded
verify steps. The artifact's acceptance
mode selects the warmup sampling buckets: greedy acceptance, or an older
artifact with no acceptance mode, warms only `1:1.0`. Stochastic acceptance
uses the configured sampling buckets. Parallel capture refuses overlap and
split-V draft caches, and checks dispatch schemas before capture.

A sampled draft's distributions are copied out of each step's output into a
buffer of their own, because the next replay of a captured graph writes over
its own output. Once decode replays captured graphs, each step copies its rows'
distributions into its own input, because a replay reads the input it was
captured with. See
[sampled draft proposals](speculative-decoding.md#sampled-draft-proposals).

## Related docs

- [Speculative decoding](speculative-decoding.md) — the spec drafters, their
  acceptance modes and the verify widths capture plans for.
- [Overlap scheduling](overlap-scheduling.md) — the dispatch-before-commit
  chain a replay joins.
- [GPU memory](gpu-memory.md) — the memory ledger, and the eager room capture
  has to leave free.
- [KV cache](kv-cache.md) — the cache bounds a capture bakes in.
- [Constrained decoding](constrained-decoding.md) — the grammar bitmask a
  captured graph refreshes.
- [MiniMax-M3](models/minimax-m3.md) — the data-parallel in-place feed.
- [Instrumentation](instrumentation.md) — the capture hit-rate counters.
