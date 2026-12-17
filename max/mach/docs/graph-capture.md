# Graph capture

Graph capture records a model's forward as a CUDA graph and replays it, which
takes the per-step launch cost out of the decode loop. This page owns those
mechanics: the replay key, what a warmup sweep buys, what capture costs
against the eager room it has to leave free, and how capture composes with
overlap scheduling on the plain-decode and the speculative paths. Read it when
changing the capture manager, the warmup sweep, the memory floor, or the
in-place feeds that let a replay and an overlap chain run together.

## Overlap and capture

Overlap and `--device-graph-capture` run together on the plain-decode and the
spec paths — see
[Spec decode: the same shape, fed in place](#spec-decode-the-same-shape-fed-in-place).
The export writes the helpers beside the MEF, so the flags are just:

```sh
--overlap --device-graph-capture
```

A replay cannot rewire an input slot: MAX validates a replay against the
buffer addresses the graph was captured with. So the overlap feed scatters the
tokens **in place** into the input map's own token buffer — the address the
capture baked — and an eager forward reads the same buffer.

The replay key is `(batch size, per-group KV num-partitions)`
([graph capture coverage](#graph-capture-coverage)). Models with 256- or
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

### Adapter capability and eager DSpark

Spec overlap requires both a loaded adapter that implements launch/retire and
its device-feedback helpers. The Gemma MTP and MiniMax-M3.1 DSpark adapters
implement it (MiniMax-M3.1 DSpark under graph capture only). Qwen3.8's MTP
drafter, the `DFlash2` drafters (Qwen3.8, Beam-1.0) and Laguna's DFlash drafter
have no registry adapter: they serve from their pipeline artifacts, whose verify
steps overlap as [the pipeline artifact
boot](overlap-scheduling.md#the-pipeline-artifact-boot) describes. DFlash and
DSpark adapters declare support before artifact loading, so a refusal of
`--overlap` precedes any load; readiness and helper geometry are checked again
after initialization.

A context step or a mixed step overlaps only on an adapter that opts in to
it; on any other adapter that step drains the pipeline first. The block
adapter and MiniMax-M3.1 DSpark launch context steps on the
executor's path
([spec context steps](overlap-scheduling.md#spec-context-steps)). No registry
adapter takes mixed steps on the chain (`spec_overlap_takes_mixed_batches`);
[Mixed steps on the chain](#mixed-steps-on-the-chain) describes the feed.

The block adapter feeds through `spec_realize_inplace` built for its KV
groups: tokens, drafts, and the cache lengths of the target's groups and the
drafter's, on every device. A replay shares its capture's one
input map with the step in flight rather than alternating two sets by
parity, so warmup captures each shape once. That is safe because every device
input is rewritten by a copy enqueued on the stream the replay runs on, and
the host scalars the graph bakes at capture are not read at replay. The
exception is the grammar bitmask, which the graph copies from its host
address behind a host-wait gate just before acceptance. A launch that would
rewrite the bitmask of the capture still in flight hands the write to a gate
worker, as the DSpark adapter below does; a bridge without stream host
functions waits for that step instead. Under `--overlap` the captured maps
stage their copies, and keep the bitmask, in page-locked memory: a copy from
pageable memory would block the host until the stream reached it. An eager
step that takes gated masks stages its bitmask in a page-locked pad too,
which goes back to the adapter when the step retires. A fed
step's host bounds (`max_cache_length` and the dispatch records) add `K + 1`
for the uncommitted verify window, and so does the replay gate.

MiniMax-M3.1 DSpark overlaps only under graph capture, and feeds through the
in-place helper. Build that helper with `--tp 2 --kv-groups 1` and pass
`--overlap-spec-realize-inplace-mef` along with the existing spec helpers. The
entry admits `dflash` beside `dspark` at TP1, 2, 4 and 8; the greedy parity was
measured at TP2. Context steps launch behind the verify step in flight on
the executor's path
([spec context steps](overlap-scheduling.md#spec-context-steps)); one that
carries a row of the step in flight drains it first. The entry declares mixed
verify, whose steps drain and run synchronously.

A captured DSpark replay shares its map with the step in flight as the block
adapter's does, but a launch that rewrites the bitmask does not wait for that
step. It enqueues the write as a host task on device 0's stream, behind the step
in flight. When the stream reaches the task, the task closes the graph's
host-wait gate and a runtime worker fills the slot, then opens the gate again.
The next graph runs up to its bitmask copy, late in the step, and stalls there
only if the worker is late. While a fill is pending the launch leaves the gate
to the worker, since opening it early would let the copy read a half-written
mask. A bridge without stream host functions waits for the step instead, booked
as `exec.gpu_wait.bitmask`.

A launch behind a step in flight cannot fall back to a synchronous step, which
would build its rows a step behind. So a DSpark launch that no capture can
serve runs the fused graph eagerly on a fresh map, fed like a replay. That
covers a shape whose capture was refused, which is not captured again.

#### Export engines

An export engine (`--disagg-role export`) runs prefills alone and drops default
graph capture ([disaggregation](disaggregation.md#roles)). An adapter whose
verify launch needs capture, as MiniMax-M3.1 DSpark's does, then overlaps
its context steps only, as it does without capture on any role
([spec context steps](overlap-scheduling.md#spec-context-steps)). With
`--overlap` each prefill launches behind the one in flight, and the boot line
`spec overlap mode selected` reports `context_steps_only=true`. A verify step,
which only a request outside the hand-off brings, runs synchronously. Under
`--scheduling-strategy sjf` an in-flight partial row holds no prompts, so every
replica prefills in every step
([default policy](scheduling.md#default-policy)).

A context launch blocks until every kernel of its forward is submitted, and the
step in flight commits, handing its KV off, only after the next step launches.
An export engine, spec or not, builds every step behind the one in flight
([spec context steps](overlap-scheduling.md#spec-context-steps)).

### Spec decode: the same shape, fed in place

On the registry boot, spec decode runs the same three-way combination through
its adapters' launch path, and the mechanics differ on three points, each forced
by replay. A pipeline artifact feeds every step through its one feed role
([the pipeline artifact boot](overlap-scheduling.md#the-pipeline-artifact-boot)).

**One fused feed, in place.** Eager spec overlap threads three functional
helpers into the forward's input slots (`update_cache_lengths` per KV group,
`realize_spec_tokens`, `realize_drafts`). A replay has no slots to thread, so
the captured path instead runs one graph, `spec_realize_inplace`, that scatters
all three into the captured input map's own buffers. Fusing them is not
tidiness: four model launches per step cost more host time than the step has to
give back. Build it alongside the others and pass it:

```sh
./bazelw run //max/mach/tools:gen_overlap_helpers -- \
  --mefs-dir ~/mefs --tp 2 --kv-groups 2

--overlap --device-graph-capture --spec \
  --overlap-spec-realize-inplace-mef ~/mefs/overlap-spec-realize-inplace-tp2-kv2.mef
```

`--tp` and `--kv-groups` must match the engine's `--devices` count and the
model's KV-group count, because they fix how many `cache_lengths` destinations
the graph declares and where they live. The graph is named for that pair
(`spec_realize_inplace_tp<N>_kv<G>_narrow`) and the engine rebuilds the name
from the geometry it is serving, so a helper built for the wrong one is
rejected at startup. The name carries it because the input count cannot: only
the product `N * G` reaches the input list, which makes `--tp 2 --kv-groups 1`
and `--tp 1 --kv-groups 2` the same arity with the destinations on different
devices.

The `_narrow` suffix marks the draft feed that trims the previous step's
proposals to this step's verify width (`prev_next_draft[:, :k]`), which a step
narrowed by `--num-speculative-tokens-per-batch-size` needs. The engine still
boots a helper built before it, named without the suffix, as long as every
step verifies all K drafts; with a narrowing schedule it refuses that helper
and asks for a rebuild.

The feed is **device-major**: tokens and drafts are device-0 only (acceptance
runs on the already all-reduced logits) while `cache_lengths` is replicated per
shard, and the graph bumps every replica. Feeding device 0 alone is what kept
spec overlap off tensor parallelism — see
[Why a dev0-only feed is a correctness bug](#why-a-dev0-only-feed-is-a-correctness-bug).

#### Mixed steps on the chain

A verify step that carries prompt rows beside its decode rows feeds more than
one token on some rows, and `spec_realize_inplace` writes the bonus token to
`dest_tokens[curr]`, where `curr` is a row index. That is a token offset only
while every row is one anchor token wide, which is why the chain excludes mixed
steps by default: they drain the step in flight and run synchronously.

`--overlap-mixed-batches` (off by default) adds a second feed,
`spec_realize_mixed_inplace`, that places the token by the batch's ragged
`row_offsets` instead: one input more than the decode feed, holding, per
previous row, its current row's first token offset, or a value past the token
input's end where the mapping dropped the row.
Drafts and the `cache_lengths` bump stay row-indexed, so a batch of one-token
rows lands where it always did. The flag arms only on a boot that also has
graph capture, mixed verify and a data-parallel export; elsewhere it is inert.
Build the helper with `--dp`, the replica count the mixed boot serves:

```sh
./bazelw run //max/mach/tools:gen_overlap_helpers -- \
  --mefs-dir ~/mefs --dp 4 --tp 4 --kv-groups 6 --next-draft-dtype int32

--overlap --device-graph-capture --spec --enable-spec-decode-mixed-batches \
  --overlap-spec-realize-inplace-mef ~/mefs/overlap-spec-realize-inplace-dp4-kv6.mef \
  --overlap-mixed-batches \
  --overlap-spec-realize-mixed-inplace-mef ~/mefs/overlap-spec-realize-mixed-inplace-dp4-kv6.mef
```

It runs eager, because a prompt chunk breaks the capture's one-token-per-row
input, and unpadded, because padding adds decode rows whose drafts exceed the
budget the scheduler admitted the step on. A refused launch is fatal: the step's
rows are in flight, so the synchronous forward would build them from host state
a step behind.

A per-row verify boot builds both helpers with `--draft-scores` added: its
feed also scatters the previous step's per-draft scores beside the drafts,
so it demands the `_scores` builds, and a plain helper on such a boot exits
with the rebuild hint naming the flag. Both helper files gain a `-scores-`
infix:

```sh
./bazelw run //max/mach/tools:gen_overlap_helpers -- \
  --mefs-dir ~/mefs --dp 4 --tp 4 --kv-groups 6 --next-draft-dtype int32 \
  --draft-scores

--overlap --device-graph-capture --spec --enable-spec-decode-mixed-batches \
  --overlap-spec-realize-inplace-mef ~/mefs/overlap-spec-realize-inplace-scores-dp4-kv6.mef \
  --overlap-mixed-batches \
  --overlap-spec-realize-mixed-inplace-mef ~/mefs/overlap-spec-realize-mixed-inplace-scores-dp4-kv6.mef
```

`--draft-scores` requires `--dp` with `--next-draft-dtype int32`, or the
shared-cache feed's `--m3-dp`; without either the generator refuses the
build ([per-row verify](speculative-decoding.md#per-row-verify)).

A mixed step rides behind any chained step, but nothing decode-only rides behind
it: its prompt rows join the in-flight prefill set, and the scheduler builds no
decode-only batch while that set is non-empty, so the decode step after a mixed
step drains it. The gain is mixed steps that no longer wait for the decode step
ahead of them.

**No chaining, only stream order plus a submission barrier.** A replay yields no
async token for the next step's helper to chain off, but it was submitted on the
same device stream, so FIFO order already places the feed after it. What stream
order does not give is *submission* order, for the same reason the plain path
needs it — so the launch awaits the feed's submission before issuing the replay.

**The readback is enqueued at launch, not at retire.** A blocking
`copy_tensor_to_host` at retire lands at the *current* stream tail, which by
then sits behind the next step's replay. That costs more than the pipeline: a
replay writes into its captured entry's own output map, so consecutive replays
of one key share those buffers, and the deferred copy would return step N+1's
outputs as step N's. The captured path instead enqueues an async device-to-host
copy of the three outputs right behind their own replay, into a page-locked
landing pad, and records the event retire waits on. Two pads
alternate, because `launch(N+1)` enqueues its own readback before
`retire(N)` reads N's.

When the backend has no host-register primitive the pad is unavailable, and the
launch falls back to reading the outputs blocking *before it returns* rather
than at retire — same ordering argument. That drains the stream once per step,
so the loop stops pipelining, but it never mixes two steps' outputs.

A shape warmup could not capture still runs correctly: the same in-place feed is
applied to a freshly built map and the forward runs eagerly, which keeps its
outputs addressable for the next feed. That step is not pipelined, but it is
never fed stale host state.

None of this reaches a decode batch that does not verify: one holding an
`Enforcing` row whose matcher cannot fork. Such a batch runs a
synchronous K = 0 context step, which builds each row from host state and has
no device feed. Host state for a row whose step is still in flight is a step
behind: the scheduler never bumped its cache length, and its token is the one
that step consumed. So the context step must not carry such a row:

- The scheduler re-dispatches only the rows of a batch that rode an async
  chain, never the rows of a context step. Those wait for their step to
  commit.
- When a spec batch's rows would land in a batch that has meanwhile become a
  context step, `construct_batch` withdraws the whole batch and returns
  nothing. The loop then retires the step, and the next batch seats every row
  from committed state. The scheduler tracks a launch's rows until it
  commits, fails or rolls back, so a pipelined retire of the step before it
  does not hide them. The same withdraw covers a mixed verify step
  ([speculative decoding](speculative-decoding.md#in-flight-batching--spec))
  and, with spec off, a prefill.
- Under mixed verify, a prompt that arrives while a context step holds
  decode rows withdraws too, before it claims KV. The loop commits that
  step, and the next batch mixes the prompt with every decode row. A prompt
  step would drain the context step anyway, and it would leave the decode
  rows idle. A row that waits for its grammar or its cancel does not count.
- The driver retires the in-flight step before it launches a context step, as
  it does before a prefill, so the synchronous forward never runs beside one.
- A batch that ran synchronously, a context step or a batch the executor
  declined for its async chain, has finished on the device when `launch()`
  returns. The driver commits it before it builds the next batch, so that
  batch can take its rows and nothing launches behind it. Launching first
  would only hold its tokens for the next step's host launch; on an engine
  whose verify steps run synchronously it also split decode into cohorts
  that alternated. A spec adapter that refuses grammar rows
  (`overlap_takes_grammar_rows`; none does today) keeps a verify step with
  one off the chain at construction. `launch()` still refuses a synchronous
  batch that shares a row with `prev`, and the driver exits on that error.

While such a row decodes, each context step therefore waits for the step before
it. The engine's spec counters show how often that happens: an `engagement_rate`
below 1, broken down by `reason` in `max.spec_decode.eligibility_count`
([instrumentation](instrumentation.md#maxspec_decode-speculative-decode-acceptance-metrics)).

#### Why a dev0-only feed is a correctness bug

Once overlap is active for a spec batch the scheduler stops bumping
`cache_lengths` host-side (`Scheduler::construct`) and leaves the variable
`num_accepted + 1` bump to the device feed. So a feed that reaches only device 0
does not merely miss a speedup on the other shards — it leaves their caches
short, and the forward attends over a truncated KV window.
`spec_overlap_capable` therefore requires the in-place feed under tensor
parallelism, and reports the run as non-overlapped without it, which puts the
host bump back. An adapter with no other feed (the block adapter) needs it
at any degree; without it a `DFlash` run refuses `--overlap` at startup.

#### Measured: what the combination buys on the spec path

gemma4-31B-NVFP4 TP2, sonnet-decode-heavy-prefix200 (600 requests, 550 in / 256
out), `--temperature 0 --ignore-eos`, greedy-acceptance spec MEF, K=3, two runs
per cell. All three columns pass `--device-graph-capture`; "capture" is the
current warmup, "+ overlap" adds `--overlap` and the helpers.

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
[graph capture coverage](#graph-capture-coverage).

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
same output. The executor's `engine::spec_stats` summary, and the
`avg_accepted_len` that engine-benchmark reports from it, still count that
row: the executor cannot tell at retire that the request has ended. Under spec
overlap they can differ slightly from the metric.

## Graph capture under spec

### Shared capture manager

Spec adapters are moving onto one capture policy in `engine-rt`'s
`spec_capture` module (DISTINF-814):

- The adapter declares its key space and its ordered boot candidates
  (`SpecCaptureAdapter`), and how a retained capture's key covers a step
  (`UnitKey`).
- Each candidate specifies the cache length warmup claims for its synthetic
  batch and the bounds of the run it covers. Widths sharing a target use
  the largest claim so each width's graph is captured within its run.
- `SpecCaptureManager` plans the candidates (the adapter's list as given)
  and owns the retained captures: covering lookup, recency, the count cap,
  and eviction.
- `FailureSkip` records a refused capture and skips the targets at least as
  large on every axis (rows, bound, verify width), so a sweep goes on with
  the smaller ones a fragmented pool still fits; once the smallest target is
  refused, every target is skipped. It applies only when a warmup sweeps
  several verify widths. Otherwise warmup stops after the run of failures.

The registry's spec adapters use it under `LegacyPolicy`, which keeps their
behavior unchanged: the same boot targets in the same order and the same
retention. The artifact executor also uses it for parallel fused DSpark
verify steps, deriving candidates and keys from records without a registry
adapter. It retains the ledger's serving floor for on-demand captures.

- M3 DSpark keeps its count cap and least-recently-used eviction
  down to the free-memory floor. The floor is checked only once the cap admits a
  capture (`FloorCheck::OnceCapAdmits`). Their failed shapes, the steps in
  flight and every trim and release go through the manager, so no eviction takes
  the graph a step in flight replays. A refused capture, synchronous or on an
  overlap launch, runs the shape eager for the process. The drafter's split-K
  count in the M3.1 DSpark capture key, its dispatch records and its boot
  rungs are read off the KV layer's dispatch record for the group.
- GLM-5.3-Flash MTP keeps its power-of-two ladder, smallest bound first. Each
  boot claim sizes row 0's KV length at the bound less the one active token, the
  physical verify width in effect and the exported proposal width, so the widest
  row's reach lands exactly on the bound; a bound too small for that reach is
  skipped. The capture cap limits a step's candidate reach; the shape rounds
  that reach up to its bucket, the next power of two capped at the MEF's context
  limit (cap 600, MEF limit 8192: reach 600 rounds to 1024), so a shape replays
  the same graph whether boot or a serving miss captured it. Boot captures are
  pinned: the count cap does not count them and eviction never picks them. On
  top, 16 lazy captures are kept, least recently used evicted first. On a
  serving miss, the engine retries a shape refused at boot. If a capture is
  refused during serving, later misses for that shape run eager. GLM-5.3-Flash
  also evicts lazy captures down to the free-memory floor, which it checks
  behind a device sync before every eviction (`FloorCheck::BeforeEachEviction`).
  It records a refused mid-serve capture in the manager, which declines the
  shape for the process before any eviction runs. Both M3 adapters defer dropped
  launches to the next overlap launch or trim, which synchronizes their
  completion events before removing their in-flight entries. Each adapter counts
  these drops and warns once. The GLM-5.3-Flash adapter takes its verify
  records' split-K counts from the KV layer's derivation for the MLA group,
  under its partition policy.
- Qwen MTP, Gemma MTP and the block adapter capture only at warmup and never
  evict. A capture replays a width-one decode step of its own key whose reach
  fits its baked bound. Their boot captures still come from the engine ladder
  ([graph capture coverage](#graph-capture-coverage)), except the block
  adapter at DP > 1, whose per-replica walk is its candidate list. Qwen MTP's
  padded lookup stays in the adapter.

Every adapter keys its captures by a shape struct and mints the runtime
graph key per capture under its own tag, so a graph key never names two
shapes or collides with another adapter's. The Gemma and Qwen MTP shape
holds the batch size and each group's `NumPartitions`, read off the
step's dispatch record through the group's schema; the fused graph's
dispatch records stage that same count in the schema's field order. An
overlapping Gemma or Qwen boot bakes the fed reach into its captures through
the KV cache's aligned row records for the shape, and a capture's reach is the
bound it staged. The adapter adds that reach itself, so it refuses a cache
that adds drafts or a fed margin of its own.

The adapter still records, replays, releases and pads its graphs. Plan orders
other than the adapter's own (such as largest first for the GLM-5.3-Flash
ladder), a graph-memory allowance, and eviction by bytes are not on yet.

Every registry decode surface holds the same `SpecCaptureManager`: plain
decode's `GraphCaptureManager` and each registry spec adapter. The manager
owns the retained captures and the decisions around them: the failed and
refused keys, plain decode's admission and on-demand retry ladder, the
steps in flight, and the one eviction path, which never releases a unit a
step in flight replays. Any surface that evicts does so through it. Plain
decode's `DecodeKey` (batch size and per-group partition fields) keeps its
own key space.

### Graph capture coverage

The replay key is `(batch size, per-group KV num-partitions)`. On an adapter
that replays padded, a batch with no exact capture replays a larger captured
graph padded with inert rows ([row padding](#row-padding)); no registry
adapter does today. Elsewhere, and whenever padding cannot serve it, a
warmup-only adapter runs an uncovered shape eager, while an adapter with lazy
captures attempts an eligible shape on demand
([shared capture manager](#shared-capture-manager)). The key
does not carry the query width either, and the graphs are recorded at width 1,
so a decode batch whose rows do not all feed exactly one token misses
regardless of its key. The *fused spec* key
carries the verify width (`SpecCaptureKey` in
`engine-rt/src/spec_runtime.rs`) but not a row's query width, and
has no such check, so the scheduler keeps a widened row off the
speculative path entirely rather than letting it reach a replay
(`wide_decode`).

Warmup cannot capture the whole space. It holds one entry per (batch size,
partition shape) pair at each captured verify width — 107 pairs at
bs64/262144 — and every captured graph
pins a workspace outside the KV pool that prefill's transient allocations
share, so warmup stops at the eager room's floor long before the space runs
out.
Which batch sizes it *nominates*, and which of their shapes it buys first,
is therefore the whole of what a loaded engine can replay for an adapter
that captures only at warmup. Adapters with lazy capture can also replay
graphs captured during serving
([shared capture manager](#shared-capture-manager)).

Warmup nominates a ladder of batch sizes, because a linear sweep cannot span
the range: sweeping `1..=max_batch` runs out at batch 7, leaving the batches a
saturated engine decodes at uncapturable by construction. The rungs it can
afford are then bought in priority order rather than in batch order.

One adapter keys its graphs on its own shape rather than the ladder's and
so nominates its own targets instead: the block adapter at DP follows each
replica's own rows while the ladder walks the global batch's curve, so its
warmup buys the per-replica split-K runs its key walks, every width's
shortest run first.

For an adapter that replays padded (none of the registry's today), the default
ladder is the sparser one [row padding](#row-padding) allows. Warmup asks the
adapter before it picks the ladder. Every other adapter, Gemma MTP and DFlash
included, and any model under `MACH_SPEC_CAPTURE_PAD=0` replays only an exact
batch size match, and the ladder is every batch size up to 4, then doubling to
the seat count (`1, 2, 3, 4, 8, 16, 32, 64` at 64 seats). Dense at the bottom
because those rungs are nearly free — batches 1 to 4 cost ten of a measured
forty-six batch-row budget — and geometric above.

An exact-match ladder leaves every batch off its rungs eager, and a loaded
engine's batch wanders across them as requests start and finish. So warmup
fills in the skipped batch sizes as a second tier, in the same priority order,
until the budget runs out. Its end runs come after the ladder's and before
either tier's bounded bands. `MACH_SPEC_CAPTURE_FILL=0` turns the tier off.
On Gemma4 31B NVFP4 with MTP
on one B200 (32 seats, 262144 tokens, vision loaded), the ladder replayed
10–44% of spec steps between 5 and 32 concurrent requests. The fill tier's 47
shapes cost about 4.3 GiB and raised that to 100%. In a paired A/B on the same
GPU (two runs per arm, 2.5K-token prompts, 256 output tokens), output
throughput rose 5.0%, 3.6% and 3.5% at 6, 12 and 24 concurrent requests.

#### Row padding

With padding, a batch of `n` rows replays the smallest captured graph of more
than `n` rows whose key matches at the *padded* size, and the rows past `n`
are inert:

- their lookup-table rows are all zero (the null page), so their `k + 1` window
  lands on a page no request reads;
- their recurrent and scratch row tables hold little id 0, whose rows fall in
  the arena's null region, so the graph's replay of the accepted prefix never
  reaches a real request's state;
- they sample greedily under the unconstrained bitmask, so they cannot move
  the batch's `max_k` or `min_top_p`.

Only the first `n` output rows are read, so neither the committed tokens nor
the acceptance metrics see them. `max_graph_capture_padded_rows_total` counts
them, and a padded replay counts as an `outcome="hit"`.

The partition count is re-derived at the padded size, because the split-K
fan-out shrinks as the batch grows: at 4 KV heads on 148 SMs, 17 rows at 2k
keys fan out to 2 while 24 rows fan out to 1 at every length, so from 19 rows
up one graph serves every batch within its padding cap at every context (12 to
24 rows for a 24-row graph).

A padded replay costs what an exact replay at the padded size costs. Measured
on Qwen3.8-27B-NVFP4 at TP1 on a B200 with K=3, a replay step grows about
0.55 ms per row (13.4 ms at 8 rows, 17.6 at 16, 22.7 at 24) and an eager step
adds about 7 ms over a replay at its own size, so a batch pads by at most its
own row count, or 8 rows when smaller than that. Under padding the ladder is
`1, 2, 4, 8, 12, 16, 24, 32, 48, ...`, so no batch above 8 pads by more than
half, and a shape's price is divided by the batch sizes its rung newly serves.

`MACH_SPEC_CAPTURE_PAD=0` turns padding off and restores the exact-match
ladder.

A shape's cost is its batch size, because a captured graph's workspace grows
with its rows: on Qwen3.8-27B-NVFP4 a batch-1 graph draws under 100 MB and a
batch-64 graph draws 5.9 GB, more than the entire budget the floor leaves.
Cheapest-first is not a preference — a sweep that starts at the top spends
everything on its first graph.

A shape's worth is the span of KV reach it serves. Two of a batch's runs are
open at an end: `num_partitions = 1`, which every sequence occupies from its
first decoded token, and the top run, the only one reaching `--max-length`.
The rest are bounded bands about half an octave wide that a sequence merely
transits. So every batch's two end runs are swept before any batch's first
band. Within a tier a shape costs its batch size plus half a batch size per
rank below the best, which buys a batch's second choice before the first
choice of a batch half again as large: the two end runs of one batch carry
about the same share of its steps, so deferring the second by a whole
batch-doubling would trade a covered batch's long-context half for a larger
batch's short-context half.

Each graph is still built at the LARGEST cache length in its run: the graph
bakes `absolute_max_cache_len` into its dispatch metadata, and a replay whose
real KV reach exceeded the baked bound would attend over a short window.

Warmup logs what it covered, batch by batch, on completion:

```text
spec graph capture warmup complete captured=12 max_batch=64 covered_batches=8
candidate_shapes=107 coverage="b1:2 b2:2 b3:2 b4:2 b5:1 b6:1 b7:1 b8:1"
skipped_kv=0 skipped_floor=9 stopped_for_memory=false free_mb=9984
warmup_secs=2.7
```

Read `coverage` against `max_batch`: a batch size missing from it decodes
eager.

`skipped_floor` counts the shapes warmup priced and declined because buying
them would have breached the floor, and it is the field that says the budget
ran out. `stopped_for_memory` reports the older, coarser condition — warmup
finding itself already under the floor — which only happens before the second
capture, since from there on the per-row estimate declines a shape rather than
letting the sweep walk into the floor. On a budget-limited boot expect
`skipped_floor` non-zero and `stopped_for_memory` false.

At debug on the `engine::spec_capture` target every replay also logs
its own hit or miss with the key, so the shapes a live workload asks for can
be histogrammed and compared against that line.

Six knobs bound the generic sweep (M3 uses the adapter targets described below):

| Env var                           | Default                                                                             | Effect                                                                                                                                                                                   |
|-----------------------------------|-------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `MACH_SPEC_CAPTURE_BATCHES`       | `1,2,4,8,12,16,24,...` to the seat count with padding, else `1,2,3,4,8,16,...`      | Comma-separated batch sizes to nominate, replacing the ladder and its fill tier. Worth setting when the deployment's decode batch size is known.                                         |
| `MACH_SPEC_CAPTURE_MAX_BATCH`     | `--max-batch-size`                                                                  | Highest decode batch considered, which concentrates the same budget on a shorter range. Batches above it run eager.                                                                      |
| `MACH_SPEC_CAPTURE_MAX_CACHE_LEN` | `--max-length`                                                                      | Upper bound on the cache length a shape claims at; the graph can bake a larger bound. Batches whose reach exceeds the baked bound run eager.                                             |
| `MACH_SPEC_CAPTURE_PAD`           | on for an adapter that pads                                                         | `0` disables [row padding](#row-padding) and keeps the exact-match ladder.                                                                                                               |
| `MACH_SPEC_CAPTURE_FILL`          | on without padding                                                                  | `0` stops warmup after the exact-match ladder instead of filling in the batch sizes it skips.                                                                                            |

The KV pool bounds the build length too. The graph bakes the batch's
*maximum* reach and partition count, so a shape's synthetic batch claims one
row at the shape's length and a page for each other row; when every row was
claimed at `--max-length`, a 5326-page pool held 64x too little at bs64 and
clamped large batches' reach to 21k keys. Warmup builds a shape at what the
pool can serve and drops it only when even its run's shortest length will not
fit, which it logs.
`MACH_SPEC_CAPTURE_MAX_CACHE_LEN` caps it lower still. The sync replay gate
compares the batch's reach against the baked bound exactly, so a batch cached
at the cap still replays; only the overlap gate adds a one-step (`k + 1`)
staleness margin for the host's lagging `cache_lengths`. On an overlapping
engine the block and Gemma MTP adapters also bake that margin into each graph.
A partition run's graph is built at the run's last decode length, but a verify
row's partition count is taken at `cache + k + 1`, so the run's last verify
sits `k` lengths before its last decode. Without the margin, that verify's fed
step would reach one position past the graph and run eager.

The floor is not a nicety. Capturing until capture itself fails takes every byte
of driver-free memory: measured on gemma4-31B-NVFP4 TP2, an unbounded warmup
captured 106 graphs, drove driver-free memory from 6.8 GiB to 0.25 GiB, and
traded a 9% decode-step win for a 69% mean-TTFT regression. With the floor it
captured 125 graphs in ~3 s and kept both — a count that moves with the sweep
order, since the budget is memory and not graphs.

What the coverage is worth, measured on gemma4-31B-NVFP4 TP2 against a warmup
that captured only batches 1-4 at one partition shape
(sonnet-decode-heavy-prefix200: 600 requests, 550 in / 256 out,
`--temperature 0 --ignore-eos`, K=3, two runs per cell):

| Concurrency | replay hit rate | tok/s                | TPOT mean            |
|------------:|----------------:|----------------------|----------------------|
|           4 |    0% → 100%    | 1231 → 1370 (+11.3%) | 3.16 → 2.83 (-10.6%) |
|          64 |    0% → 100%    | 7476 → 8172 (+9.3%)  | 7.66 → 6.76 (-11.8%) |

The old warmup captured `num_partitions = [2, 2]`, which decode only reaches
past ~1024 cached tokens, so a typical prompt never matched a key and the run
was eager despite `--device-graph-capture` — the hit rate was 0, not merely
low.

### KV budget under capture

The [memory ledger](gpu-memory.md#the-memory-ledger) reserves eager memory
and a separate capture share before sizing the KV pool. MiniMax-M3.1 DSpark
measures that share with one eager decode on the stand-in cache, at the widest
capture shape with K drafts. No graphs are captured before sizing.

After ledger sizing, spec capture holds no free-memory floor allocation, so
the floor does not inflate its measured peak. It still stops when free memory
falls below the floor. Boots without ledger sizing keep the floor allocation.
A capture peak beyond the share and margin fails a boot that ran an eager
forward; only a boot with no eager forward warns.

The following measurements describe the previous fixed-reserve sizer.

Measured on one B200 at TP1 serving bs128/262144 at page 256 with an FP8 KV
cache, on the previous per-class sizer (so the page counts are the shape of the
effect, not figures that reproduce): 6785 pages (56.3 GiB) with neither spec nor
capture, 6386 pages (53.0 GiB) with spec eager, and 5723 pages (47.5 GiB) with
both; at `--device-memory-utilization 0.80` the same pair is 4558 and 3865
pages, a 5.75 GiB gap. Either way the delta is the `6144 - 512` MiB
substitution.

That reserve leaves the warmup too little to work with at the default
`--device-memory-utilization 0.9`: the driver-free floor is 4 GiB and the
floor check lands within a few hundred MiB of it, so whether any shape
captures at all is not deterministic. Two runs of the same build a couple of
hours apart captured one shape at `free_mb = 3584` and then zero at
`free_mb = 3072`, and the zero-shape boot serves every step eager while still
paying the reserve. Capture under spec therefore needs
`--device-memory-utilization 0.80`, where the warmup clears the same 4 GiB
floor and recorded 22 and 21 shapes on two runs. A vision MEF raises the floor
to 10 GiB, which needs lower still
([headroom and engagement](speculative-decoding.md#headroom-and-engagement)).

The key has two axes, so coverage is bounded on both, and at 64 seats the
budget covers a fraction of either. The whole of it is worth about ten
graphs: one batch-64 graph draws 5.9 GB, and above what the graph pool
already holds the vision floor leaves roughly 2.3 GB. At batch 1 a row alone
reaches six shapes as its cache grows — `compute_num_partitions` returns 1
only while the row holds at most 1023 keys, then sweeps `{2, 4, 8, 16, 32}`.

Measured on Qwen3.8-27B-NVFP4 at TP1, bs64/262144, page 256, FP8 KV,
`--device-memory-utilization 0.80`, three boots per arm. The replay share is
scored against one pooled demand histogram per workload, so the arms are
compared on the same traffic rather than on whatever each boot happened to
batch — per-boot numbers swing far more than the arms differ.

Against a concurrent client mixing video, image and text (5052 spec steps
pooled over 15 boots, vision floor in force):

| warmup sweep                                | graphs | batches covered | replay share at client concurrency 1 / 4 / 8 / 16 |
|---------------------------------------------|-------:|-----------------|---------------------------------------------------|
| ascending, all shapes per batch (before)    |  22-23 | 1-4             | 100% / 100% / 100% / 17.0%                        |
| ladder (current)                            |     10 | 1-4, 8          | 100% / 100% / 100% / 94.8%                        |
| `MACH_SPEC_CAPTURE_BATCHES=1,2,4,8`         |     17 | 1, 2, 4, 8      | 100% / 100% / 86.7% / 89.8%                       |

Against text-only traffic mixing long and short prompts (1120 steps pooled
over 5 boots, 4096 MB floor):

| warmup sweep                             | graphs | replay share at client concurrency 4 / 8 / 16 / 32 |
|------------------------------------------|-------:|----------------------------------------------------|
| ascending, all shapes per batch (before) |  33-34 | 100% / 3.6% / 0% / 0%                              |
| ladder (current)                         |  12-13 | 94.6% / 82.1% / 82.1% / 82.1%                      |

Warmup takes 2.5 to 3.6 s in every arm, and device memory under load grows
72 MiB in every arm — the same figure the vision floor was set to hold
([GPU memory](gpu-memory.md)).

Three things are worth reading off those tables. The ladder covers the
loaded end with a third of the graphs, because the shapes it drops — the
bounded bands — are ones no step in either workload ever asked for. It beats
a hand-named `1,2,4,8` at BOTH ends, because that list omits batch 3, which
carries 17% of the steps at concurrency 8. And what it loses is the batch
sizes between rungs: on the text workload every concurrency leaves about 18%
of the steps at `batch = concurrency - 1`, where one request has finished
and the next has not started. [Row padding](#row-padding) serves those
batches where it applies, and the [fill tier](#graph-capture-coverage)
captures them everywhere else. `MACH_SPEC_CAPTURE_BATCHES` turns the fill
tier off, so it is worth setting only when a deployment's decode batch is
known exactly.

The decode batch a vision deployment settles at is about half the client's
concurrency, because the encoder runs one image at a time inside the engine
loop while the rest of the in-flight requests wait on it; a text deployment
has no such serialisation and its batch tracks concurrency directly. Both
are covered by the same ladder, which is the point of deriving it from the
seat count rather than from a traffic model.

Every shape either workload asked for was one of its batch's two end runs;
no bounded band was ever requested.

## Parallel artifact capture

A DSpark pipeline artifact with parallel target caches uses the shared
speculative capture manager for padded verify steps. The artifact's acceptance
mode selects the warmup sampling buckets: greedy acceptance, or an older
artifact with no acceptance mode, warms only `1:1.0`. Stochastic acceptance
uses the configured sampling buckets. Parallel capture refuses overlap and
split-V draft caches, and checks dispatch schemas before capture.

Saved draft distributions use the shared `SpecProbabilityStore`. Its two
reusable step buffers own copies made before a capture can be released or
replayed. Per-replica padding maps each real row to its launched row when
saving distributions and committing outputs. The buffers allocate lazily and
can each hold `rows × K × vocabulary × dtype size` bytes.

## M3 capture buckets

M3 DSpark and MTP pad width-one decode rows on every replica to the same
bucket, including DP2; the configured rows per replica are always the last
bucket. Padded rows run the full MoE, so a bucket costs verify compute: on 24
hours of production MiniMax M3.1 decode steps (DP2, 32 rows per replica), 84%
ran 5 to 16 rows per replica, where `1, 2, 4, 8, 12, 16, 24, 32` pads about
18% extra rows.

DSpark's default buckets are every row count, as MAX captures every batch
size. Its captured maps view one engine-lifetime buffer per large input and
device instead of owning a copy: the `[rows, K, vocab]` proposal
distributions (each replica's share on its leader for a per-replica proposal
store) and device 0's bitmask scratch, sized for the largest captured batch
and reserved before KV sizing. A graph then costs only itself: at DP2 with 40
rows per replica, 173 startup graphs left 44 GiB free, where per-map copies
held 23.8 GiB for 146 graphs and the eager forward then ran out of memory.
Eager maps keep their own inputs.

MTP's maps still own their proposal input, so its default buckets stay
every row count up to 8, every second one up to 16, then every fourth.
Prefill and mixed steps stay eager.

`MACH_M3_CAPTURE_ROWS` replaces either adapter's ladder with a
comma-separated list of rows per replica, for example
`MACH_M3_CAPTURE_ROWS="1,2,4,8,12,16,24,32"` to trade padding for fewer
graphs. Entries outside 1 to the
per-replica limit are dropped, the list is sorted and deduplicated, and the
limit is always added as the last rung so every batch still pads. Each extra
rung adds startup captures and retained graphs.

Padding rows use zero KV lookup rows, claim no KV, and receive no overlap
feedback. Their outputs are discarded; real rows retain their tokens, seeds,
sampling values, and grammar masks. The existing `spec` capture/eviction
metrics remain, and the padded-rows metric counts the extra rows.

Both adapters provide boot targets to the engine's memory-budgeted warmup. The
floor is each device's eager room: what the
[memory ledger](gpu-memory.md#the-memory-ledger) claimed there less capture's
own share and the persistent inputs already allocated. The engine checks the
least free memory above it across devices before each capture, and projects the
next capture's cost from measured bytes per row. The first capture's one-time
allocations and cache hits are excluded from that estimate. It skips targets
projected to breach the floor and releases each synthetic batch's KV claims
afterward.

After staging each target's inputs, the bridge claims the floor on every device
from the ordinary allocator, holds it during graph capture, and releases it
when that attempt returns. If any device refuses the claim, or serves it past
the memory manager's budget, the attempt returns without capturing and
releases any partial claims, and a capture that needs more than is left above
the floor fails, which ends the process. Input staging can use the ordinary
memory before the claim, so reserving the floor cannot starve the input map's
allocations. The floor stays set after warmup, so captures on first use hold
it too.

Under the VMM allocator the free figure counts capture workspace parked in the
graph free list, which later captures can reuse but eager prefill cannot.
Holding the floor prevents captures from consuming prefill's headroom even
when that figure overstates ordinary allocatable memory.

DSpark nominates each bucket once per drafter split-K count. The count's run
spans from the shortest cache length that reaches it to one short of the next
count's (the last to `MACH_SPEC_CAPTURE_MAX_CACHE_LEN` and the model limit),
and the capture claims the run's start, since the key holds no cache length.
MTP nominates each bucket three times for its two overlap parities and
synchronous map. Its key holds no cache length either, so each capture claims
an empty cache and serves every context up to the model limit.
`MACH_SPEC_CAPTURE_MAX_BATCH` caps both sweeps. The generic
`MACH_SPEC_CAPTURE_BATCHES`, `MACH_SPEC_CAPTURE_FILL`, and
`MACH_SPEC_CAPTURE_PAD` knobs do not select M3 targets.

`MACH_M3_SPEC_WARM_SAMPLING` selects an ordered, comma-separated list of
`max_k:min_top_p` capture buckets, for example
`MACH_M3_SPEC_WARM_SAMPLING="-1:1.0,-1:0.9,1:1.0"`. Values must already be
bucketed: `max_k` is `-1` or a positive power of two; `min_top_p` is `0`, `0.5`,
`0.9`, or `1`. `1:1.0` warms greedy sampling. Duplicates are removed in order.
Invalid lists log a warning and use the default. When unset, startup warms the
bucket the configured sampler lands in: greedy (the sampler default) warms
`1:1.0`, and M3.1's recommended top_k 50000 and top_p 0.95 warm `65536:0.9`.
Greedy-only DSpark artifacts always warm `1:1.0`.

Each sampling bucket visits the shape ladder in order, sharing the same
memory floor, measured cost estimate, and retention limit. Later buckets can
remain partly or entirely cold. The startup log
`spec graph capture sampling bucket warmup complete` reports `max_k`,
`min_top_p`, newly `captured` graphs, and `shape_hits` for each visited bucket.
The adapter summary reports `skipped_floor` for projected budget rejections.
The projection is an estimate; the initial captures have no measured cost.

A memory or retention limit can leave part of the ladder uncaptured. A boot
that serves adaptive verify widths pins its startup captures outside the
retention limit, one graph per (rows, width) cell, so every width is timed at
each rung it serves while on-demand captures keep the limit; a memory limit can
still stop the sweep short, and startup then warns with each untimed (rows,
width) cell at or above the adaptive floor. Shapes missing at
startup still capture on demand with LRU eviction; the in-flight capture is
protected. A capture the bridge refused for the floor evicts
nothing, because evicting returns no eager room: its shape runs eager from
then on. A capture that runs out of memory in the record ends the process. Each
device is held to its own floor. Warmup does not evict earlier captures to fit
later ones. Partition or sampling configurations outside the startup targets
use the same fallback.

The fused sampler uploads per-row top-k and top-p unchanged. Its host
`max_k` is rounded up to a power of two, preserving `-1` for unrestricted
top-k; `min_top_p` is rounded down to `0`, `0.5`, `0.9`, or `1`. These host
values are capture-time defaults: device arrays override them, except that
a row's `top_k = -1` uses the unrestricted host value. Both keys and staged
host scalars use the same buckets. MTP's key also includes these sampling
buckets, so replay cannot reuse a finite top-k default for an unrestricted
row.

| Env var                        | Default                    | Effect                                                                     |
|--------------------------------|----------------------------|----------------------------------------------------------------------------|
| `MACH_M3_SPEC_WARM_SAMPLING`   | Configured sampler bucket  | Ordered `max_k:min_top_p` buckets to warm within one memory budget.        |
| `MACH_M3_DSPARK_PAD_REPLICAS`  | On at DP2 and above        | `0` disables row bucketing, and startup targets unless widths adapt.       |
| `MACH_M3_MTP_PAD_REPLICAS`     | On                         | `0` disables row bucketing and startup targets for DP2 MTP.                |
| `MACH_M3_DSPARK_CAPTURE_LIMIT` | `max(32, 5 × row buckets)` | Maximum retained captures; values below 2 are ignored.                     |
| `MACH_M3_MTP_CAPTURE_LIMIT`    | `max(32, 4 × row buckets)` | Maximum retained captures across all parities; values below 2 are ignored. |

## Related docs

- [Speculative decoding](speculative-decoding.md) — the spec adapters, their
  acceptance modes and the MEF manifest capture boots against.
- [Overlap scheduling](overlap-scheduling.md) — the dispatch-before-commit
  chain a replay joins.
- [GPU memory](gpu-memory.md) — the memory ledger, and the eager room capture
  has to leave free.
- [KV cache](kv-cache.md) — the cache bounds a capture bakes in.
- [Constrained decoding](constrained-decoding.md) — the grammar bitmask a
  captured graph refreshes.
- [MiniMax-M3](models/minimax-m3.md) — the M3 capture buckets and the
  data-parallel in-place feed.
- [Instrumentation](instrumentation.md) — the capture hit-rate counters.
- [Diagnostics](diagnostics.md) — the capture env vars.
