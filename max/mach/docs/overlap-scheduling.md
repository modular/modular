# Overlap scheduling

Overlap runs the next step's host work (input-map build + the previous
step's output parse) concurrently with the GPU forward, fed by small
device-side helper graphs so decode tokens never round-trip to the host. It is
on by default (see [On by default](#on-by-default)) and targets host-side
bubbles in TPOT. It is **not** graph capture/replay (that is a separate TPOT
lever), though the two now run together on both the plain-decode and the spec
path — see [Graph capture](graph-capture.md#graph-capture).

## On by default

`engine-cli` turns overlap on for every model, as MAX does for every
architecture that supports it:

- `--no-overlap` turns it off.
- The model registry opts a model out where overlap measured slower
  (`model_registry::overlap_opt_out`; one entry per model, optionally per
  speculative algorithm). The boot logs the reason. MiniMax-M3.1 EP8 with
  `DSpark` opts out: its data-parallel mixed steps drain the chain.
- It stays off where it would turn off device graph capture, which some EP
  models run only without overlap.
- It stays off on a GPU that is not NVIDIA's (the driver reports its API),
  since overlap has not run on AMD GPUs yet.
- `--overlap` asks for it by name. It turns overlap on for an opted-out model,
  and a boot that cannot run it refuses to start.

A boot that cannot run the default runs every step synchronously and logs
why: a missing helper, host argmax sampling, a decode that captures only
without overlap, or a model or flag that refuses overlap. A named `--overlap`
gets an error for the same reasons. Both boots log
`overlap scheduling is on by default; --no-overlap turns it off` when the
default turns it on. The default also steps aside after the weights load:

- When a helper MEF does not load, or loads but is another graph: each
  helper's inputs and outputs are checked against the helper's dtypes and
  ranks as it loads, and the reason names the file. A named `--overlap`
  fails at startup instead of on the first decode.
- When a registry boot's spec feed is built for another geometry
  (`--tp`, `--kv-groups`, or a feed that predates `_narrow`). A named
  `--overlap` fails at startup.

A pipeline artifact's boot draws no such line: with overlap on, by name or
by default, an artifact that cannot run it (no feed role, or a decoder the
feed cannot write) refuses to start.
Only a host-only export keeps the default off.

`engine-benchmark` keeps overlap off unless `--overlap` is passed.

`gen_mef` writes the helper MEFs beside every MEF it exports, compiled for
the export's own devices (`--device-ids`), so `--overlap` needs no helper flag:

| File                                                 | Flag it fills                              |
|------------------------------------------------------|--------------------------------------------|
| `[<stem>.]overlap-realize-future-tokens-inplace.mef` | `--overlap-realize-inplace-mef`            |
| `[<stem>.]overlap-update-cache-lengths.mef`          | `--overlap-update-cache-lengths-mef`       |
| `[<stem>.]overlap-realize-draft-tokens.mef`          | `--overlap-realize-drafts-mef`             |
| `[<stem>.]overlap-realize-spec-next-tokens.mef`      | `--overlap-realize-spec-tokens-mef`        |
| `<stem>.overlap-spec-realize-inplace.mef`            | `--overlap-spec-realize-inplace-mef`       |
| `<stem>.overlap-spec-realize-shared-inplace.mef`     | `--overlap-spec-realize-inplace-mef`       |
| `<stem>.overlap-spec-realize-mixed-inplace.mef`      | `--overlap-spec-realize-mixed-inplace-mef` |

- Each file carries the model MEF's file stem, as its `.input-spec.json`
  sidecar does, so an export for another device (`--cpu`, or another
  architecture) into the same directory cannot replace it. The first four hold
  no geometry, so `gen_overlap_helpers` writes them under the plain name, which
  an export with no file of its own falls back on.
- A spec export also writes the in-place spec feed, sized from its own
  devices, data-parallel degree, KV-cache groups (attention caches; recurrent
  state has no cache length) and `next_draft_tokens` dtype. The
  feed fits that export alone, so it has no plain name. An export that records
  the expert-parallel shared-cache contract (MiniMax-M3) gets the `--m3-dp`
  build, written as the shared-cache feed, since the engine that serves that
  contract shares its cache lengths. An M3.1 `DSpark` export feeds one KV
  group, whatever its KV tree holds, and above one data-parallel replica gets
  only the shared-cache feed. A fused MTP
  export (`--self-draft`) also gets the shared-cache build,
  `overlap-spec-realize-shared-inplace.mef`, and engine-cli loads it in the
  spec-feed slot when the boot shares its cache lengths. An int32-draft
  data-parallel export (DeepSeek-V4.1) also gets the mixed-step feed.
- engine-cli fills each helper the boot needs and no flag names from the
  directory of `--model`. For a `.m` pipeline artifact it looks inside the
  artifact first, then beside it, where each file carries the artifact's
  stem (the four helpers with no geometry then also try the plain name). A flag
  always wins.
- A needed helper found nowhere fails startup with the paths it looked for.
  A helper the boot does not load is never filled: the spec feed fills under
  graph capture, under tensor parallelism, and for an adapter that has no
  eager feed (the block adapters); the mixed feed only with
  `--overlap-mixed-batches`. A spec feed found this way that does not match
  the served geometry is dropped at startup, before the weights load, with a
  warning naming the file: a capture boot is then refused for the missing
  feed, and any other boot serves without it. One named by flag still fails
  startup.
- `max export` (the `.m` bundler) compiles one feed into an accelerator
  artifact instead, sized from the exported pipeline
  ([the pipeline artifact boot](#the-pipeline-artifact-boot)). A host-only
  artifact ships none, and `engine-cli`
  refuses `--overlap` on it for its devices; the default leaves overlap off
  there.
- `engine-benchmark` fills its helpers from beside `--model-mef-path` the same
  way, and a flag wins.

`gen_overlap_helpers` builds them on their own, for an export that lacks
them or another geometry (defaults write into `~/mefs`, with the spec feed
named for its geometry):

```sh
./bazelw run //max/mach/tools:gen_overlap_helpers -- --mefs-dir ~/mefs
```

- **Plain-decode overlap** (non-spec): `--overlap` loads one helper, the
  in-place realize feed (`--overlap-realize-inplace-mef`), which feeds eager
  and captured steps alike. Plain-decode overlap
  also requires a sampler MEF (`--sampler`): the chain dispatches a GPU
  sampler behind the forward, and host argmax
  would re-serialize the loop with a D2H read, so that combination is
  rejected at startup (`OverlapGpuState::new`). Spec overlap is exempt because
  the fused spec MEF samples internally. A pipeline artifact serves it too;
  see [The pipeline artifact boot](#the-pipeline-artifact-boot).
- **Spec overlap** (overlap + MTP): `--overlap` loads the three spec
  helpers — `--overlap-update-cache-lengths-mef`,
  `--overlap-realize-drafts-mef`, and `--overlap-realize-spec-tokens-mef`; the
  plain-decode helpers are not loaded. With all three wired, spec-overlap
  engages automatically (no env opt-in); a missing one aborts startup rather
  than degrading to a synchronous spec run. An adapter that cannot overlap
  (a capture-only adapter without graph capture) runs every step
  synchronously, and startup logs one warning saying so. An export engine is
  the exception: there an adapter that takes context steps overlaps them
  without capture ([export engines](graph-capture.md#export-engines)).
  Under graph capture it also loads `--overlap-spec-realize-inplace-mef`,
  which replaces the three spec feeds with one in-place dispatch a replay can
  take.

See the [`engine-benchmark` crate README](../crates/engine-benchmark/README.md)
for the full command examples, and
[speculative decoding](speculative-decoding.md#recipes) for the overlap + MTP
recipe and how it interacts with capture.

A model declaring a recurrent state pool overlaps like any other. The executor
runs the step's page ops (the recurrent zero and rung-restore copies) ahead of
the forward on the overlap launch paths too, and a rung publishes only when its
forward retires. See [KV cache](kv-cache.md) and
[recurrent state](recurrent-state.md#lifecycle) for the rung lifecycle.

A request that imports its prompt's KV ([disaggregation](disaggregation.md))
joins decode only once its read has landed, so it is never in flight with
incomplete KV. Its first step is a row absent from the previous batch, fed
from its host token and host cache length like any newly admitted row, so the
device feed needs nothing new. Under spec its first step verifies placeholder
drafts, and real drafts resume from the step's flow-back.

The feed writes each row's token at the row's offset in the flat token input,
which a prompt chunk ahead of it moves past its row index
(`ReadyBatch::token_offsets`). A row of the previous step that this batch does
not carry gets a skip sentinel past the end of the flat input. No decode row
that pipelines feeds more than one token: block diffusion, the only source of
such a row, refuses `--overlap`.

## Input sets

Plain-decode overlap stages every launch into the one persistent input set
the synchronous path uses. `launch(N + 1)` rewrites inputs `forward(N)` may
still be reading, and that is safe because of when the launch returns:

- **The barrier.** The launch awaits the submission of every kernel of step
  `N` before it returns: the feed, an eager forward, and the sampler (see
  [Token readback](#token-readback)). A replay is submitted before it
  returns.
- **Device inputs.** Every write is an H2D copy or a feed scatter enqueued
  on the stream the forward runs on, so it lands after step `N`'s kernels.
- **Host scalars.** A routine reads its host scalar when it submits its
  kernel, so the barrier orders that read before the rewrite. A host buffer
  that grows frees its old allocation behind the same barrier.

The same barrier lets a prefill launch behind an in-flight decode. A pure
prefill batch on a plain (non-spec) engine rides the chain: it stages
its host inputs into the one input set, enqueues the eager forward and the
sampler, and returns once they are submitted, like a decode launch. An image
prefill first fills its embedding rows, as Python MAX does: a vision-cache hit
copies them on the host, and a miss runs the vision encoder and waits for it,
which also waits out the step in flight. The loop launches it straight behind a
decode whose `LaunchedBatch` is marked `inputs_released`, then retires and
commits that decode while the prefill runs, so the decode's tokens, completions
and freed slots no longer wait for the prefill.

Decode doesn't wait for the prefill either. On a plain engine the scheduler
builds the next decode while the prefill is in flight, and the loop launches
it behind the prefill. The rows whose prompt the prefill finishes join that
decode, as Python MAX's `update_with_future_token` does:

- Each joining row starts at the prompt's end and feeds a placeholder. The
  device feed matches rows by request id and writes the token the prefill
  sampled over it.
- The prefill's retire commits the first token, and the decode's retire the
  second. A row that ends on its first token (end of sequence, a stop
  string) finishes at the first commit; its pages stay leased, and its decode
  token is dropped, until the decode retires. A row whose token limit or
  `max_seq_len` the first token reaches never joins.
- Its window-KV reclaim keeps the pages the prefill reads, from the chunk's
  first query, until the prefill retires.

Some rows sit out that step and join a step later: a chunk that leaves prompt
tokens, a grammar row whose executor takes no gated grammar masks, and a
diffusion job. An engram lookback row joins: the window behind the prompt's end
is prompt tokens, which the host stages and the executor reads for a row the
step in flight prefilled. M-RoPE positions follow from the prompt and the cache
length, and a landed import's pages are ordinary KV, so those rows join too, and
their next chunks requeue, as do an image prompt's. Under gated masks a grammar
row joins, its decode mask published from the matcher the prefill's token
advanced. An image prompt's row joins like a text one: its images are in KV by
then, and a decode row carries none. A spec engine holds decode until the
in-flight prefill commits unless its context steps launch asynchronously and its
verify steps overlap too ([spec context steps](#spec-context-steps)); lockstep
mode always does. Its finished prompts join the verify step only where the
executor feeds a verify step from a context step
([a verify step fed from a context step](#a-verify-step-fed-from-a-context-step)).

A mixed step (in-flight batching, `--enable-in-flight-batching`) rides the same
chain on a plain engine: feed, eager forward, sampler. Its launch fills an
image prompt's embedding rows first, as a prefill's does, and stages them
with the rest of the input set. Its decode rows continue the step in flight,
joining rows included, beside its prompt chunks. The feed writes each
continuing row's token at the row's token offset, so a prompt chunk ahead of a
row moves where the token lands. The scheduler bumps those rows' cache lengths
as for a decode step, and the next step may re-dispatch them, and the rows whose
prompt the mixed step finishes, in turn. Captures are recorded at decode shapes,
so a mixed step never replays one. Data parallel steps still keep prefill and
decode apart: `--enable-in-flight-batching` mixes nothing on a DP spec engine
under overlap unless mixed verify is on.

A spec context step does the same on the block adapter and MiniMax-M3.1
DSpark: it
launches behind the verify step in flight on inputs of its own. The next verify
step is fed from it on the pipeline-artifact boot and on MiniMax-M3.1 DSpark; on
the other adapters it is not
([spec context steps](#spec-context-steps)).

Every other synchronous step still retires the step in flight first (the
*prefill drain*): a spec context step on the other adapters, an eager spec
decode and a spec mixed step. Launching a synchronous step first would gain
nothing. The stream runs the step in flight before it either way, and the step
blocks the loop until it has run, so it only defers the earlier commit by the
whole step. On gemma-4-31B at c=64 that put TTFT p99 up 30-40%.

### Spec context steps

A spec context step (`K = 0`, prompt rows only) launches on the overlap chain
(`StepChain`, `engine-rt/src/step_chain.rs`), the one every overlapped step
rides. The chain takes no model type:

- **Forward.** It stages and launches a forward through `OverlapForward`, or
  finishes the launch of one a registry adapter has already submitted
  (`StepChain::launch_submitted`).
- **Outputs.** It reads each row's next token and its drafts by the names
  `ContextOutputs` gives them. A registry graph names them `output1` and
  `output2`; an artifact's `spec_decoder` graph names them in its output tree.
- **Readback.** Async copies into pooled page-locked pads, then the event the
  retire waits on (`read_back_behind`), as for every step on the chain.
  Warmup pre-sizes the pads for two steps in flight.
- **Parse.** The retire parses them as the synchronous step does: no accepted
  counts, `next_k` drafts per row.

On the registry boot, an adapter whose
`context_forward` returns its `SpecContextForward` keeps only what its graph
needs staged (`spec_context_overlap.rs`):

| Method         | Called                     | Does                                                        |
|----------------|----------------------------|-------------------------------------------------------------|
| `submit`       | at launch                  | Builds a map of the step's own and submits the forward      |
| `after_submit` | once the forward submitted | Optional: enqueues work on the outputs, before the readback |
| `finish`       | at retire, after the read  | Optional: takes back what the forward read, or refuses it   |

The rest is the same for every adapter:

- **Inputs.** The forward never writes the input set the step in flight
  reads. The executor holds what it reads until the step retires.
- **Settle.** The launch returns once the forward is handed to the device
  workers, without waiting for them to submit its routines. The loop retires the
  step in flight, which commits its tokens, and then settles the context step
  (`sample_after_masks`): it finishes the launch on the chain, which waits until
  every routine is submitted. The next launch, and the step's own retire, settle
  it if nothing has. A forward that takes long to submit thus does not hold
  back the tokens of the step before it.
- **Feed.** A registry adapter that reports `feeds_verify_from_context_steps`
  (MiniMax-M3.1 DSpark) feeds the verify step behind a context step from it, and
  so does the pipeline-artifact boot
  ([a verify step fed from a context
  step](#a-verify-step-fed-from-a-context-step)).
  On every other adapter the context step's rows wait for its commit, and a
  verify step of other rows launches unfed.
- **Order.** A verify step submits every kernel before its launch returns,
  so the context step queues behind it on every device.
- **Padded rows.** `ContextSubmit::rows` is the rows the forward ran. A
  forward that pads the batch, growing every data-parallel replica to the
  widest one's rows, reads back all of them, and its `finish` maps them back
  to the batch's.
- **Staging.** `submit` takes a `ContextStaging`. An adapter whose graph
  copies a grammar bitmask behind a host-wait gate stages the context map's
  bitmask in a pooled page-locked pad, and gives the map a completion flag of
  its own, signalled open at staging. No gate worker holds that flag, so the
  forward never waits on the step in flight's grammar masks. The map returns
  both when the step retires. The block adapter takes nothing from it.
- **Room.** No adapter syncs the devices before a context step. On the
  registry boot the executor's launch gate (`engine_rt::registry_launch_gate`)
  syncs them first only when a step in flight leaves a device short of the
  widest context step's measured need. On artifact serving nothing syncs: the
  boot leaves each device's
  [eager room](gpu-memory.md#an-eager-spec-launch-behind-a-step-in-flight)
  free.
- **Eligibility.** A context step needs no feed itself, so it needs only the
  overlap loop and its helpers, not a verify step the spec-overlap chain can
  take. An adapter that overlaps its verify steps only under capture launches
  its context steps whenever the loop overlaps. Without capture, on any role,
  the engine then overlaps its context steps only
  (`StepOverlap::ContextStepsOnly`): its verify steps run
  synchronously ([export engines](graph-capture.md#export-engines)). A context
  step with images never takes the path: it runs synchronously after the loop
  drains the step in flight, and `execute` fills its rows before the forward.

The adapter's synchronous context step runs the same `submit`, `after_submit`
and `finish` with a blocking read between them, so both paths commit the same
tokens and drafts. The synchronous step stages from a `ContextStaging` of the
adapter's own. The block adapter and MiniMax-M3.1 DSpark have a
`context_forward`. MiniMax-M3.1
DSpark's `after_submit` checks room for its
proposal save, which may sync. It runs at settle, after the pipelined retire of
the step in flight, so a sync never waits on a mask-gate gate. On any other
adapter the context step drains the step in flight.

### Decode behind a context step

The executor reports this path in `ExecutorFacts::step_overlap`
(`ContextStepMode::Async` and up), the
driver passes it to the scheduler at boot, and the boot line `spec overlap mode
selected` shows it as `context_steps_async`. Decode then runs ahead of the
context step instead of waiting for its commit: a verify step of the other rows
launches behind it, unfed, and the context step's rows join a later verify step.
Waiting for the commit would drain the context step: the loop would retire the
verify step in flight, build nothing, and wait out the context step on the
device before the next verify step could launch. A prompt's next chunk can now
queue behind that verify step. On the registry boot a step behind a context
step passes the launch gate first: replayed or eager, it allocates from the
room the context step's transients draw on. On artifact serving it launches
without a sync, from the
[eager room](gpu-memory.md#an-eager-spec-launch-behind-a-step-in-flight)
the boot left free.

These spec engines keep the hold:

- An engine whose context steps run synchronously, Gemma MTP among them.
- An engine that overlaps context steps only (an adapter whose verify steps
  overlap only under capture, running without it). Its verify step runs
  synchronously, so launching it would only delay the context step's commit.

Before that drain the loop hands the synchronous step's KV ops (page zeros and
copies) to `Executor::prestage_kv_ops`, which enqueues them on the forward's
stream behind the step in flight and takes them off the batch. Only their host
cost moves: on M3.1-Flash DSpark EP8/DP2 a prefill's 450 to 650 page zeros took
about 4 ms of the device idle before its first kernel.

### A verify step fed from a context step

An executor that reports `ContextStepMode::FeedsVerify` or `FeedsVerifyMixed`
feeds the verify step behind a context step from that step's outputs, as
Python MAX does: the rows whose prompt the context step finishes join the
verify step, as they join a plain decode
([input sets](#input-sets)). The driver passes the
capability to the scheduler at boot. The pipeline-artifact boot reports it
once its verify steps have a feed. The registry boot reports it when verify
steps overlap and the adapter takes the feed
(`RuntimeSpecStepExecutor::feeds_verify_from_context_steps`): today only
MiniMax-M3.1 DSpark, whose context step pads no replica. The boot line
`spec overlap mode selected` shows it as `verify_fed_from_context_steps`.

On the registry boot the executor builds the feed source
(`spec_runtime::ContextFeed`) from the context step's settled outputs and an
accepted count of -1 per launched row, and hands it to the adapter's
`launch_overlap_behind_context`. When the adapter names a draft score output,
the feed also carries its device tensor for a per-row scatter. The adapter
reads tokens and drafts through the same
predecessor view (`SpecPredecessor`) as its own verify step's outputs. Under
data parallelism the row map is global and by request id, and the
replica-sliced cache-length bump reads the current step's splits, so a
padded verify step maps the context step's rows to their padded rows as it
maps a verify step's. The context step's retire hands the adapter its
committed drafts (`context_step_retired`), which the fed verify step's retire
puts in place of the host's placeholders. When that retire failed, the fed
step's retire fails rather than commit the placeholders.

- **Joining row.** It starts at the prompt's end, feeds a placeholder token and
  `k` placeholder drafts, and takes the seed draw after the prompt's.
- **Feed.** The verify step's feed reads the context step's
  next tokens and drafts through the same request-id row map as behind a
  verify step. A context step accepted nothing, so the feed reads an accepted
  count of -1 for each of its rows: the helper adds the accepted count plus one
  to a fed row's cache length, and a joining row keeps the prompt's end the
  host staged. No helper graph changes.
- **Retire.** The context step's retire commits the first token and the
  drafts. The verify step's retire verifies those drafts, not the host's
  placeholders, as behind a verify step.
- **Shape.** The verify step is a decode step: under capture it replays its
  captured graph over the inputs the feed wrote.
- **No drain.** The loop does not commit the prompt step before it builds
  the next step: the step behind carries every decode row and the joining
  rows.

What still waits for the context step's commit: a row whose chunk leaves
prompt tokens, a grammar row without gated masks, the other rows
`joining_prefill_view` holds out,
a context step that also carries decode rows, a context step that ran
synchronously, and every row on an adapter that does not take the feed: the
block adapter.

## Token readback

Plain-decode overlap reads each step's sampled tokens back the way MAX Serve
does: at launch, not at retire.

- The launch runs an eager forward behind the feed's submission (its inputs
  wait on the feed's chain, with no host wait), chains the sampler onto the
  forward's logits, awaits the forward's submission and then the sampler's
  (`exec.launch.sampler_submit`), takes its `output0` token tensor, enqueues
  an async device-to-host copy into a page-locked pad right behind it, and
  only then records the step's event. Every kernel of the step is on the
  stream before the launch returns.
- Retire waits on that event (`exec.gpu_wait.token_readback`) and parses the
  pad instead of calling the blocking `copy_tensor_to_host`.
- The next step's feed reads the token tensor directly. The previous
  sampler was already submitted, so stream order is the only edge it needs.

A synchronous step uses the same pattern in its own pad set, without the
alternation: a replayed verify step enqueues the device-to-host copies of its
three spec outputs right behind its own replay and waits once, on an event
recorded after them, so the copies ride the stream behind the graph instead of
paying two host round trips on the step's trailing edge. It returns before the
next step begins, so one pad set and one event serve every step. A backend with
no page-locked allocator reads those outputs blocking, and warns once when it
does.

Why. A `cuMemcpyDtoHAsync` into pageable memory holds the stream until it
completes. At retire that copy sat behind the next step's forward, so the
runtime worker blocked submitting the next sampler until the forward drained.
The next feed reads that sampler's tokens, and the forward waits on the feed,
so the device would idle between steps.

- **Pads.** A launch takes a pad from a pool and its retire returns it, so two
  steps in flight never share one. Warmup pre-sizes the pool to two pads of
  `max_batch_size × 8` bytes (the widest decode batch the
  executor can serve), so a steady-state launch never allocates: without this
  the first launch at each new batch width paid a synchronous
  `cuMemAllocHost` on the launch path — 485 ms once, both GPUs idle. The
  allocation fallback stays, and warns when it fires; a backend with no
  pinned-host allocator falls back to the blocking read at retire.
- **Lifetime.** The chain holds a retired step's sampler output map until
  the step it fed retires, so the token buffer outlives that feed's read.
- **Bit-exactness.** The pad and the blocking read share one parser.

## Input staging

Every input map stages its per-step device inputs through a graph input
stager (`engine-rt/src/graph_input_stager.rs`), and overlap shapes three of its
choices.

- **Fresh host staging, no turns.** Each step writes its inputs into new
  pinned host buffers from MLRT's caching host allocator and copies from them
  through the pad's driver buffer (`M_DriverCopyHostToBuffer`). MLRT
  records the copy's stream on the buffer and defers returning it to the cache
  until that copy has run, so the step drops its staging right after the send.
  A step's copies can still be queued behind the forward in flight without
  another step's staging overwriting their source, which is what the earlier
  alternating staging buffers were for.
- **Device buffers: `Stable` or `Fresh`.** A map a later step or a captured
  graph reads in place (the persistent input sets, the sampler, every captured
  spec map) keeps `Stable` arenas. A map built per step (eager spec maps, the
  feed's inputs, vision encoder inputs) gets `Fresh` arenas, kept
  alive with the step, so the next step never writes memory this forward may
  still read. A `Fresh` arena is allocated uninitialized. Its one staging
  copies each staged input with its aligned tail of zeros and zeroes only the
  inputs it did not stage, so a fully staged arena costs no memset. `Stable`
  arenas are zeroed once, at allocation. Overlap stages into the same one
  input set as the synchronous path.
- **Feeds follow the copies.** Sending a staging returns a `Sent` token. The
  registry spec adapters' maps hand out their in-place feed destinations only
  against it (`feed_destinations(&Sent)`), so a device feed that overwrites
  staged inputs is enqueued after their copies. The chain's
  `OverlapForward::feed_destinations` takes no token: `StepChain::launch`
  stages first and then asks for the destinations, so that order is program
  order, not enforced by the type.

## The pipeline artifact boot

A [pipeline artifact](serving.md#serving-a-pipeline-artifact), which
`engine-executor` serves, rides the same chain as the registry boot, with and
without capture. Only the forward and the feed differ. The forward is the
artifact's decoder, which the bridge holds beside its main model, so each
launch names it. The feed is the artifact's one feed role, `overlap_feed`
(`GraphRole::OverlapFeed`), hash-bound like its other graphs. Every
accelerator export ships it: a speculative export's is the packed build, and a
plain export's is the token feed (`realize_future_tokens_inplace`), which
writes the token input alone. The artifact's executor reports one fact,
`ExecutorFacts::overlaps_every_step`: its one chain takes every step the
scheduler plans, so the scheduler reads only whether the loop overlaps. The
registry executors' `StepOverlap` modes, which say what their chains leave
out, reach the scheduler through `RegistryOverlap`
(`engine-sched/src/scheduler/registry_overlap.rs`) and delete with that boot.
An artifact without the feed refuses to boot under
overlap, defaulted or named, and says to re-export it with the current
`max export`; engine-cli refuses the `--overlap-*-mef` and spec overlap flags
by name. The executor holds one chain and launches every step it takes there
(`ModelExecutor::launch_on_the_chain`).

Every step rides the chain here, so each turn of the overlap loop
(`EngineLoop::run_overlap`) is: answer prefix resets, construct step N,
launch it, retire and commit step N-1, publish N's grammar masks, and sample
N if it waited for them. No step runs inside its launch: one the chain
cannot take is a launch error (`ModelExecutor::chain_takes`). A
block-diffusion artifact, whose denoise loop runs inside one step, serves
with overlap off: engine-cli drops the default for it and refuses `--overlap`
by name. The registry boot's executors may run a step inside
`launch`; the two drains that needs are in
`engine-driver/src/engine_loop/registry_sync.rs`: a step that ran
synchronously commits before the next construct, and a step the executor
runs synchronously retires the step in flight before it launches.

- **Feed.** For the rows a step shares with the step in flight, matched by
  request id (`engine-rt/src/spec_feed.rs`), the feed scatters that step's
  next token, and a speculative graph's drafts, over the staged ones. Each
  token lands at its row's offset in the packed token input
  (`ReadyBatch::token_offsets`), which on a decode step is the row index. The
  feed advances each row's cache lengths by the accepted count plus one, and,
  for a decoder that takes 3-axis (M-RoPE) positions, its positions by the
  same count. A row the step still prefills is skipped: the host stages its
  chunk and length. The accepted counts are the fused graph's own, for
  context and mixed steps too: it reports none for every row that verified
  nothing, a prompt row included, so a row joining from the prompt the step
  in flight finishes is staged one short of the prompt's end and the feed
  lands it there. A sampled step's feed is the token feed: the host counts
  the decode tokens in flight, so it writes tokens only.
- **Plain decoders.** A decoder that takes one int64 token input. One that takes
  a copy per device or replica is a startup error under overlap, as the registry
  boot's `OverlapPerDeviceTokens` is. A step's image rows are filled by the
  artifact's vision graph first. An eager step launches its forward behind the
  feed's submission: the runtime holds the forward's inputs until the feed has
  dispatched its in-place writes. A replay, which reads raw device memory,
  awaits the feed's submission on the host instead. Behind a grammar mask gate
  an eager step's launch returns once its forward is submitted, and
  `sample_after_masks` finishes it once the masks are published
  ([gated grammar masks](constrained-decoding.md#gated-grammar-masks)). The boot
  loads the feed and pre-sizes the token pads after capture.
- **Speculative artifacts.** Context steps, verify steps and, on an engine
  that schedules them (mixed verify), mixed verify steps ride
  the chain, each fed from the verify or context step in flight when it
  carries that step's rows
  ([a verify step fed from a context
  step](#a-verify-step-fed-from-a-context-step)). The `spec_decoder` graph's
  outputs are read by the names its output tree gives them. The retire
  verifies the drafts the previous step proposed, which the host never saw.
  Every step's length bounds reach `k + 1` past the host's lengths
  (`UnifiedKvCache::set_fed_margin`).
  - A step that resumes a cached prompt under successor replay stages the
    replayed batch, each cached prompt row from its boundary token, as the
    synchronous step does, and the feed lands each token at the replayed
    batch's offsets.
  - A context step with no prompt row (decode rows left without drafts: a
    width-0 choice or a grammar row that cannot verify)
    is fed like any other, and a decode row advances by every token it feeds.
  - **Feed checks.** The boot loads the feed's role and checks its input count
    against the decoder's token, draft, cache-length and (for a decoder that
    takes them) position inputs, plus the previous step's outputs, the row map,
    the token offsets and the replica bounds. A mismatched feed, one that takes
    a media item's position ids (computed from host lengths a step behind), or
    one whose token, draft and cache-length inputs are not staged where the feed
    writes them, or whose accepted counts, next tokens and drafts are not int64
    on device 0 (drafts one row per request) refuses the boot under overlap,
    defaulted or named, with the reason; `--no-overlap` serves it synchronously.
  - **Per-cache inputs.** The feed knows nothing about attention kinds, as
    MAX Serve's `RealizeFutureTokenProcessor` does not: it corrects every KV
    group's `cache_lengths` on the device alike, and every other per-cache
    input (lookup table, max lengths, dispatch records) and the batch's
    context and total length come from the KV tree's leaves and the staging
    as bounds that count each in-flight draft as accepted (the fed margin),
    as MAX Serve's `in_flight_draft_placeholders` does.
  - **Admission.** Behind a fed verify step, a prompt launches in the next
    construct whether or not it fills the step's prefill budget, on the
    artifact and registry boots alike. A context step holds every decode row
    back a step and launches eagerly, so holding short prompts for a few
    constructs to share one would cut the context steps, but each construct
    held is a decode step of TTFT: on GLM-5.3-Flash at concurrency 8 to 24
    a two-construct hold added 40 to 50 ms to the median TTFT at the same
    throughput, and on Nemotron-3.5-Lightning NVFP4 + DSpark at c64 it
    halved the context steps at the same throughput and median TTFT. Under
    mixed verify the prompts ride the verify step instead.
  - **Data-parallel decoders.** The feed slices its rows by replica (a
    tensor-parallel export is one replica): each device's cache lengths hold
    its own replica's rows, and the feed bumps them with that replica's slice
    of the increment. The row map stays global, since the step in flight's
    outputs and this step's token and draft inputs hold every replica's rows
    in batch order. The launched batch's `data_parallel_splits` follow the
    row map as one more input, borrowed from the host until the step
    retires. The scheduler stamps bounds on every data-parallel batch, so a
    batch without bounds for every replica fails its launch. The boot also
    requires the replicas to split the devices evenly and the decoder to take
    `data_parallel_splits`, which orders a batch's rows by replica; otherwise
    overlap refuses the boot. The data-parallel build alone widens int32
    drafts.
  - Every step rides the chain. A verify step the feed cannot serve (a
    mixed step on an engine that schedules none, a batch without replica
    bounds, or images) is a launch error
    (`ModelExecutor::unfeedable_verify_step`), and so is a step the chain
    does not take: the scheduler plans none. Only `--no-overlap` runs
    synchronously.
  - Grammar rows ride both kinds of step. The graph reads its bitmask from
    one page-locked buffer, which the step in flight may still read, so every
    write to it, gated masks, masks known at launch, or the reset after a
    grammar step, is a gated host task device 0's stream runs behind that
    step (`PlannedInputSet::update`). The launch never waits for the step in
    flight.
  - A draft that samples its proposals overlaps too. Each step keeps a copy
    of its distributions, enqueued on the stream when it launches, and the
    step behind it fills its input from that copy on the stream, or points
    the input at it when the rows match. A context step behind a verify step
    adds its copy beside the verify step's, so the verify step's rows still
    read theirs. The feed routes no distributions. The KV pool
    reserves one widest step's copy, which a step holds past its forward.
    Once decode captures, a step always copies into its input: a replay
    reads the input buffer its capture recorded.
  - Under `--device-graph-capture` its verify steps
    [capture](speculative-decoding.md#serving-from-a-pipeline-artifact). A
    verify step replays its captured graph over the inputs the feed wrote in
    place, once the feed is submitted. A replay rewrites the outputs the step
    before it left, so it needs the readback in page-locked pads, which is
    enqueued behind it at launch. The boot loads the feed before capture, so the
    captured graphs bake the fed length bounds. Context steps never replay.
    Each capture holds the eager room (the widest eager step's measured
    transients plus the ledger's margin) free on every device. Capture spends
    the memory ledger's capture share and the utilization headroom less that
    room; a capture that cannot hold it fails the boot.
  - A context or verify step behind a step in flight launches without a sync,
    from the
    [eager room](gpu-memory.md#an-eager-spec-launch-behind-a-step-in-flight)
    the boot checks is free once warmup is done; a verify step that replays
    its captured graph allocates in capture's pools.

[The capture-versus-overlap measurement](graph-capture.md#measured-capture-and-overlap-are-substitutes-not-complements)
holds here too: on a captured decode, overlap is for parity with the registry
boot's deployments, not a TPOT win.

## Prefix-cache reset

A request whose last token commits while its overrun step is still in flight
hands its pages to a lease, which drops when that step retires. The scheduler
opens a lease window before the request's stream ends and closes it when the
leases drop. With the window closed, `ResetPrefixCache` resets at once on the
caller's thread; with it open, the call goes to the engine loop. At the top of
its next iteration the loop retires the step in flight, drops the leases,
resets, and answers every queued call with the one count. The loop does not
park while a reset waits. So an idle engine
or a long synchronous prefill answers at once, and only a reset that races an
overrun step waits for it, about one decode step. Without overlap scheduling
the lease drops at the release, so the window closes at once. A call still
queued when the loop exits gets no answer, and the RPC returns `UNAVAILABLE`.

## Label scoring

A step with a `score_labels` row ([label scoring](serving.md#label-scoring))
reads its logits before its sampler. The sampler MEF runs on the same stream and
can edit the logits in place (penalties, the sampleable-vocabulary bitmask),
and the scorer reads them as the model produced them. So the launch copies the
logits into a page-locked pad on the stream behind the forward, then
dispatches the sampler behind the copy (`LabelReadback`); the retire scores
the rows once the step's event has fired. No launch waits for the forward.
Where the backend grants no pad, the launch scores with a blocking copy
before it dispatches the sampler. A batch with no scoring
row pays one O(rows) scan.

## Error paths

A launch or retire can fail with its forward still running: a launch after it
submitted the forward, and Gemma MTP's eager spec retire, which waits only for
the forward's submission. So before the driver rolls back, abandons or forgets
a batch on either error, it synchronizes every device: the failed batch's
forward then reads nothing the error path frees. Another launch still in
flight may not have reached a stream yet, so any of its rows the error path
releases stay leased until it retires. An executor never fails with a KV
reader still queued off a stream, which a device synchronization would miss.
Healthy steps never reach these paths, so they add no synchronization.
`OverlapError` documents the contract, and [KV cache](kv-cache.md) the leases.

## Observability

The overlap loop logs one counter line at exit ("overlap loop exited"),
and the same fields periodically while serving when
`MACH_OVERLAP_STATS_SECS=N` is set (long-lived servers rarely see the exit
line). One `emit` function writes both lines, so they cannot list
different fields. Counters are cumulative for the loop's lifetime:

- `pipelined_retires` / `drain_retires` — retires overlapped with the
  next launch vs serialized (no next batch, a prefix reset, or a registry
  step that ran synchronously). `pipelined_retires = 0` under load means
  overlap never engaged.
- `retire_us`, `tail_drain_us` — wall time in retires and in tail drains
  (host clock). Construct and launch time are the `sched.*` and
  `exec.launch` phases in the telemetry digest.
- `mask_publishes`, `mask_abandons`, `mask_gate_wait_us`,
  `mask_gate_wait_max_us` — gated grammar masks published or abandoned,
  and how long gate workers waited for them.
- `sync_prev_retires`, `prefill_drain_us`, `eager_drain_us` — registry
  boot only: drains around a step the executor runs synchronously.

Captured MTP decode can reuse a retained graph with larger context bounds
when both replicas fit and the DP split, draft width, input width, and parity
match. It chooses the smallest covering bounds. The cache retains at most
eight entries and protects the in-flight graph during eviction.

## Related docs

- [Scheduling](scheduling.md) — the admission policy overlap runs under.
- [Speculative decoding](speculative-decoding.md) — the overlap + spec +
  capture path.
- [Graph capture](graph-capture.md) — the replay a captured step takes, and
  the in-place feeds that let it run beside an overlap chain.
- [Batching model](batching.md) — the rows and steps overlap batches.
- [KV cache](kv-cache.md) — the leases that defer page release.
- [Diagnostics](diagnostics.md) — the env vars that turn overlap telemetry on.
