# GPU memory

The engine uses MLRT's device memory manager to bound GPU allocation. Two env
vars control the budget:

| Variable                                             | Default | Effect                                               |
|------------------------------------------------------|---------|------------------------------------------------------|
| `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT` | `95`    | Budget as % of free GPU memory at init.              |
| `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE`         | `0`     | Absolute budget in bytes (overrides percent if set). |

For large models (Gemma-4-31B and up) set
`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85` to leave headroom for
the CUDA runtime. Applies to both `engine-cli` and `engine-benchmark`.

## What the engine actually used

After the weights are resident and again after each warmup phase the engine logs
`max.engine.memory` lines (`phase=weights_resident`, `executor_allocated`,
`prefill_warmup_complete`, `warmup_complete`), one per device, with the
allocator's total, free and used bytes, the resident-weights baseline, the KV
pool bytes and the bytes beyond resident and KV. `total` is the memory the
runtime manages, so it already reflects
`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT`, which is the right
denominator for a KV sizing decision. The sizing decision itself is one line:

```text
unified KV pool sized from the memory ledger: utilization=0.95 limiting_device=0
  pool_gib=93.5 huge_pages=957 huge_page_bytes=104857600
  leaves=["g0.window", "g1.full"]
  claim                                                   device   bytes      source
  eager peak (persistent inputs, the widest warmup's      0        13.20 GiB  measured
  graph capture share (eager decode at the widest batch)  0         1.61 GiB  measured
  margin                                                  all       1.00 GiB  fallback
  total                                                   0        15.81 GiB
```

`limiting_device` is the tightest device (every figure is read from it),
`huge_pages` is `M`, and `huge_page_bytes` is `H`. Read it together with the
startup allocator lines: a pool that leaves most of the device idle, or that
leaves nothing free before warmup, shows up there. Then `unified KV arena
allocated` reports the arena bytes per device.

## KV sizing: one knob

`--device-memory-utilization X` sizes the KV pool from measured device memory.
It defaults to **0.95** (vLLM uses 0.92 of total, TensorRT-LLM 0.9 of free):
the claims below are measured and a 1 GiB margin covers what the measurement
misses, so no estimator headroom is held back — except artifact serving on a
runtime that reports no allocation statistics, which claims the fixed
`--fallback-eager-peak-bytes` figure in place of the measured peaks. It must
be positive: there is no fixed-pool fallback and no per-sequence formula, so
no other flag splits or prices the pool; the max-single-allocation cap below
bounds the arena the pool becomes, not the sizing. The fraction is per
process, so two engines sharing a device double-book it.

One runtime cannot be measured: a backend that reports no allocation
statistics (MLRT's device memory manager off, or a libmax built with the HAL
device context) reads zero live bytes from
every device, so no warmup can be measured. Artifact serving (`--model`
naming a pipeline artifact) boots such a runtime on a fallback eager peak
instead — while its free-memory reading is meaningful; a device whose
free-memory query answers 0 leaves the ledger no offer at all, because
resident reads as the whole device. The boot warns once, runs the warmups
unmeasured, and the ledger claims `--fallback-eager-peak-bytes` (default
6 GiB) per device in place of the measured eager peak. That peak is the eager
room graph capture holds free, beside the margin; the persistent inputs and
the captured graphs fit in the utilization headroom. A runtime that reports
statistics measures its claims and holds no fallback figure. The flag applies
to artifact serving only: the registry boot and pipeline-parallel stages
refuse it at startup, and refuse a runtime without allocation statistics.

A runtime can also misreport free memory itself: one that reserves its devices
up front reads zero free, so everything counts as resident and the offer is
empty before any claim. On artifact serving, `--device-resident-bytes` holds an
explicit per-device resident figure: from the moment the boot opens the devices
and for the life of the process, every free reading is the device's total less
that figure. The boot warns once with the reading it replaces. An empty-offer
refusal asks for the flag, or, when the flag is at or above the device's total,
says it leaves no free memory. Like `--fallback-eager-peak-bytes`, the registry
boot and pipeline-parallel stages refuse it, and their refusals never name it.
Temporary; removed under HWB-1202.

On artifact serving, whatever sized the pool, the arena is one allocation per
device, and a driver can cap a single allocation below the device's free memory
(Metal's `maxBufferLength`, a backend whose address space is narrower than its
memory). After sizing, the artifact boot — measured or not — clamps the arena to
the smallest max single allocation its devices report and logs the cap and
whether it bound; a device that cannot answer the query caps nothing. It also
claims the eager room it checks after capture and when warmup is done in chunks
no larger than that same max single allocation, so a floor above the cap still
holds; without one the claim is a single allocation, as on CUDA.

Pipeline-parallel stages (`engine-cli pipeline`) keep **0.9**: a first stage's
vision encoder runs in the utilization headroom unless
`--vision-encoder-reserve-bytes` holds room for it.

The engine measures once the model is resident, the one point where the
footprint is real and the pool is not yet allocated, and commits what is left
inside the fraction:

```text
pool_bytes = min over devices of
    total * X - resident_after_weights - claimed(device)
arena_bytes = pool_bytes
```

The arena is the pool: one allocation per device, with no workspace beside
it. The artifact boot's max-single-allocation cap
above therefore applies to `pool_bytes` directly.

`claimed(device)` is the [memory ledger](#the-memory-ledger): every byte the
boot needs on that device after the arena, measured rather than estimated.

Three properties of that formula are deliberate:

- The fraction applies to TOTAL memory, not free. `free * X` over-budgets by
  `resident * (1 - X)`, tens of GiB for a large model, and OOMs the pool
  allocation. The C++ engine shipped that form first and had to fix it.
- The tightest device bounds the pool, which is allocated identically on every
  device (a TP replica shares one layout).
- The pool is what is left, not a function of `--max-batch-size` or
  `--max-length`. Concurrency is bounded by `--max-batch-size` and by what the
  pool can satisfy per step; see [KV cache](kv-cache.md#sizing).

The planner (`pool::geometry`) then turns `pool_bytes` into the layout: the huge
page `H = lcm` of the leaf pages (or the padded geometry of
`--kv-jenga-max-padding-fraction`), `M = floor(pool_bytes / H)` huge pages
(one pinned per leaf) and each leaf's ratio (see
[Arena and geometry](kv-cache.md#arena-and-geometry)). Nothing downstream
re-derives it. A pool that is too small fails the fit check for one
maximum-length request, and the
refusal names `H`, `M`, the pool bytes and every leaf's page bytes; the fix is a
larger pool (more devices, a higher utilization, a shorter `--max-length`). A
pipeline artifact boot cuts its max length to what the pool holds instead, with
a `Clamping max_length` warning.

A utilization so low that the resident model already exceeds it, or that leaves
nothing after the ledger's claims, fails at startup with the numbers rather
than serving a pool too small for a single request.

### Dividing the pool across leaves

There is no division. A dual-KV model (the Gemma-4s) has leaves whose pages cost
different amounts (on the 12B a sliding-window page is 40 MiB and a global page
2 MiB), but they draw from the same arena: a huge page is typed to whichever
leaf needs one, and any page that holds nothing live can move to another leaf.
Pages in one leaf without the matching pages in another buy nothing (a prefix
hit is a joint depth across every leaf), and the pool does not make that mistake
because it never pre-assigns them. A recurrent model's state and its
checkpoints (rungs) are leaves too, so they compete with KV on value instead of
being a fixed tax. See [recurrent state](recurrent-state.md).

Prices are per device: a leaf's page bytes are what one device writes, so a
tensor-parallel model sizes in the bytes of the device whose memory was
measured.

### The memory ledger

Sizing observes the resident model before allocating the arena. Activations,
kernel workspaces, sampler buffers, persistent inputs, signal buffers and
captured graphs arrive later, so the pool has to leave room for them. Mach does
not predict that room with formulas: every boot measures it, once, in the
same process, before it sizes the pool — except artifact serving on a runtime
that reports no allocation statistics, which claims the fixed
`--fallback-eager-peak-bytes` instead (see
[KV sizing: one knob](#kv-sizing-one-knob)). Weights load
and the MEFs compile once. The registry boot, the pipeline-artifact boot and
every pipeline-parallel stage measure the same way.

**Stand-in cache.** The boot first builds a stand-in KV cache
(`UnifiedKvCache::stand_in`): the geometry the devices' whole offer plans,
cut to the leaves' pinned huge pages. The executor initializes
over it and wires its views into the persistent inputs as it would a sized
cache. Its warmup rows admit no request: each keeps its cache and query
lengths, so the forward and its dispatch records match a served batch of that
shape, but every lookup-table entry and row id is the null page
(`UnifiedKvCache::null_step_for`). Any shape fits and the outputs are garbage;
only memory is measured.

**Eager shapes.** With MLRT's allocation statistics on
(`M_DriverDeviceAllocatorStats`), the boot restarts the peaks before each eager
warmup shape (`M_DriverDeviceResetAllocatorPeaks`) and measures each from the
stand-in arena: the widest prefill from an empty cache and at the tail of the
longest sequence, then one eager decode step at the widest batch with every
row at the longest context. When that batch is wider than one row per replica,
a step of one row per replica follows in the same window. Its peak stays below
the widest step's; it runs to launch the kernels that a decode graph branching
on its rows runs only below the widest batch, since capture refuses a kernel's
first launch. The widest prefill fills every data-parallel
replica's share of the forward budget at once, as a served step does, so an
expert-parallel model's experts run every replica's tokens. From an empty cache
it spreads that share over the most rows a step holds, because per-row work
(each row's draft distributions on a spec model) grows with the rows. At the
tail it measures one row, and the most rows sharing that tail. An export with
prefill context parallelism adds one prefill whose rows' page-aligned
context sums to MAX's 262,144-token PCP cap, because PCP's whole-context
scratch grows with the summed context and the tail shapes sum only
`max_seq_len`. No graph is captured yet. A boot that verifies drafts in mixed
steps (`--enable-spec-decode-mixed-batches` on a model whose registry entry
lists the algorithm in `spec_mixed_verify`) also claims a mixed verify shape:
one eager forward carries a replica's whole prefill chunk and its decode rows'
verify spans at their contexts, which neither warmup runs, so its claim is the
prefill's peak and the decode's transients together
(`memory_ledger::mixed_verify_bound`). Without it the capture floor held only
the larger of the two, capture took the rest into its pool, and a full mixed
step on a loaded server ran out of eager room. The ledger claims, per device,
the largest shape's peak (the persistent inputs included). The
resident bytes it sizes against are read once, at the mark the shapes are
measured from (the stand-in arena allocated, the persistent inputs not yet), so
those inputs count once, in the claim.

**Capture share.** Captured graphs keep their workspaces in a pool of their
own for the life of the process (MLRT's graph free list never returns them),
while eager prefills keep allocating theirs. With graph capture on, the ledger
therefore also claims the decode shape's own transients again. MiniMax-M3.1
DSpark runs one eager spec decode on the stand-in, with K zero drafts, the
widest capture batch spread across DP replicas, and every row at the longest
capture context that leaves room for the query and both draft blocks. It uses
capture padding and the largest sampling bucket. Other spec adapters, which
warm no eager decode, use the widest context step's peak. The pool is what the
claims and a margin (`MACH_MEMORY_LEDGER_MARGIN_BYTES`, default 1 GiB) leave.

An artifact boot whose arena grows in place (`vmm_grow`) captures before it
sizes the pool, and claims what capture holds in place of the share: the most
capture had live at once, or, when larger, the headroom capture took
(`M_DriverDeviceAllocatorHeadroom` before and after). The graph free list can
keep more than that live peak, and how much more varies by device and by boot.
On a 256-expert MoE model, capture peaked at 2.6 GiB live on every
device and kept either 2.6 or 5.2 GiB, and a claim of the peak left the eager
room short once the pool was backed. Headroom counts frees a stream has not
drained as held, so the boot never claims less than the live peak.

**Sizing and rewiring.** The sized cache (`UnifiedKvCache::sized`) keeps the
stand-in's huge page and strides with as many huge pages as the pool holds,
and passes the boot check that one maximum-length request fits. Its arena is
allocated next to the stand-in's, and every clone of the engine's KV handle
reads the sized cache from then on (`UnifiedKv::size`). The executor then
rewires every input slot it wired from a stand-in view
(`Executor::rewire_kv`): the base input map's KV blocks, scales and state
pools, the planned input set's KV slots, and whatever a spec adapter still
holds from before sizing (every adapter wires its KV views afresh each
step). Only then is the stand-in's arena freed
(`UnifiedKv::release_stand_in`). Graph capture, the sampler warmup
and the token pads then run once, against the final addresses, followed by
dKV, the host tier and disaggregation. Every capture holds the capture floor
below.

Where every device grows tensors in place (`vmm_grow`, see
`engine_core::kv_arena`), the stand-in's arena is instead a reservation of the
whole reference geometry with only the stand-in's pages backed, and the sized
pool is backed in place under the same views (`UnifiedKv::size_in_place`).
Nothing is allocated beside the stand-in, so the ledger sizes against memory
that counts the stand-in's backed pages free
(`kv_sizing::without_backed_pages`): they become part of the pool. With one
pinned huge page per leaf, a model with a large huge page (DeepSeek-V4-Flash
0731's seven 4.72 GiB pages) has a stand-in of tens of GiB, which a pool sized
beside it cannot afford. `MACH_KV_ARENA_BACKING=reallocate` keeps the
allocation beside the stand-in.

**Capture floor.** The graph free list never returns what a capture takes, so
capture must not take the room the ledger kept for eager forwards. Each device's
floor is its claims less capture's share and the persistent inputs the warmups
left allocated: the widest eager peak's transients and the margin
(`memory_probe::capture_floor`). When spec owns capture, device 0's floor also
holds 6 GiB for a loaded vision encoder that neither a measurement nor
`--vision-encoder-reserve-bytes` sized, as the fixed spec floor did; the ledger
claims none of it. The artifact boot holds the same floor while it captures,
and under a speculative graph's overlap at least the widest context step's
need. Once the dKV, host tier and P/D bring-up have run, captures on first use
hold the floor less the margin (`memory_probe::serving_capture_floor`): those
allocations, and the sampler warmup's, spend the margin by design, and
holding it would refuse every later capture while the eager room is still free.
A spec adapter that captures on first use evicts down to the floor the bridge
holds at that moment (`RuntimeBridge::capture_headroom`), so it follows the
same drop.

The bridge claims the floor on every device after a capture stages its inputs
and holds it while the graph captures (`RuntimeBridge::set_capture_headroom`),
at boot and for captures on first use. A claim the memory manager serves past
its budget, from the device driver, counts as refused. A capture that cannot
hold the floor keeps no graph, and its shape runs eager; the warmups stop there,
smallest batches kept. A refused shape is not tried again, except a plain
capture on first use: it syncs the devices before the claim, so frees behind the
work in flight count, and a refused shape tries again at each power-of-two miss.

A refusal (`RuntimeBridge::capture_refused`) reaches no device, and a spec
adapter never evicts graphs for it, since evicting gives no eager room back. A
capture that fails in the record, including one that needs more than is left
above the floor, ends the process on either boot; reboot with
`--no-device-graph-capture` to serve without capture. Nothing predicts capture
memory: a batch size that only fit because a warmup stopped early fails at
boot. On the artifact boot an out-of-memory capture names the export flag
values that drop its shape ([serving](serving.md)). On the artifact boot no
capture holds the floor: as MAX's warmup does, it captures every key, and once
warmup is done the floor must still be free on every device or the boot fails
(MAX's `memory_ledger.check_capture`); there is no eager fallback. The floor
replaces the check of capture's peak against its
share: capture can keep more than one decode's transients across its shapes
without touching the eager room, which the floor protects directly. Both boots
log `memory ledger: graph capture kept its graphs above the eager room` per
device after capture, with the graphs kept, the floor, the free memory and
whether the floor can still be claimed (`eager_room_held`).

**Check without capture.** With `--no-device-graph-capture` there is no
capture share and no floor: the warmups after sizing (the sampler warmup's
eager forward) are held to the eager claim and the margin instead, and past
them the boot only warns.

**Transfer stacks.** A boot with dKV attached builds its NIXL fabric (one agent
per device, plus UCX's device buffers, allocated with the CUDA driver outside
MLRT) before the stand-in arena, so that memory is resident when the ledger
reads the device and the pool is sized around it. P/D without dKV keeps
building its fabric at bring-up, since whether a fabric exists decides whether
P/D takes one of its own. After the dKV, host tier and P/D bring-ups the boot
logs what each device lost to them, and warns when that is past the margin.

**The vision encoder.** A vision boot also runs an image prefill shape: the
widest chunk at the tail of the longest sequence, carrying the largest image
the served profile lays out (copies filling `--max-image-embedding-rows`, or
one copy spanning the chunk when the image is longer), the encoder and the
text forward in one step as serving runs them. A per-clip video family
(qwen3_5) runs the same shape with its largest clip. Each peak is one more
eager shape, so the ledger claims no fixed encoder reserve; see
[Vision encoder memory](#vision-encoder-memory).

**Spec context forwards.** Every fused spec graph runs its widest context
steps on the stand-in through its adapter, the step a served prompt takes, so
the ledger measures a spec boot's forward like any other. The prefill budget is
not capped to fit a reserve: the ledger claims what the widest step at that
budget allocates.

**Not measured yet.** The ledger sees only what a warmup runs, so these
remain claims of their own:

- **Vision encoder reserve**, only on a boot whose vision warmup did not run
  (no image fits the inject capacity, a pipeline stage, a pipeline artifact):
  `--vision-encoder-reserve-bytes` when set, else nothing.
- **Transfer-time allocations.** UCX allocates rendezvous and staging buffers
  on the first transfers, after boot; the margin covers them.

**Refusals.** A boot whose every eager forward warmup failed is refused at
boot, measured or not: no forward ran, so nothing measured the transients a
measured boot claims, and an unmeasured boot cannot know its reserve is
enough. A runtime that reports no allocation statistics (MLRT's memory
manager off, or a HAL device context build) is refused on the registry boot
and on pipeline-parallel stages; artifact serving sizes its pool from the
fallback eager peak above. A test drives a fake bridge with `FakeAllocStats`.

**Pipeline-parallel stages.** A stage measures as a complete engine does: it
builds its executor on a stand-in cache, runs its widest prefill (`max_tokens`
at the tail of `max_context`) and its widest decode (`max_rows` rows at
`max_context`), each reading zeroed boundary activations, and claims the
measured peak, its boundary activation buffers and the margin. A speculating
stage binds its fused graph to the stand-in instead and runs its widest context
step and a verify step of every row's drafts. A first stage that encodes images
measures its text forward and claims `--vision-encoder-reserve-bytes` on its
device; nothing warms its encoder yet. Each stage proposes the pool that leaves,
the stages agree on the smallest as before, and the agreed cache then replaces
the stand-in under the executor; the boot fails if the two pad a KV group's
pages to different strides. Stages run eagerly, so there is no capture share.
What comes up after sizing (the dKV tier, the export fabric, the NCCL channels)
is checked against the margin, with a warning past it.

**The pipeline-artifact boot.** An artifact boot measures on a stand-in built
from the artifact's KV layout: the planned input set binds to it, the widest
prefills and one eager decode at the widest batch (a verify step of every
row's drafts on a speculative graph), then one at a row per replica as on the
registry boot, run on null pages, the ledger sizes the
pool, the input set is rewired to the sized arena and the stand-in's arena is
freed. Decode capture then runs once, each capture holding the capture floor as
on the registry boot; a boot where no capture could hold it refuses the
artifact.

**A fixed pool.** A decoder whose layouts pin every cache's `kv_blocks` count
and `lookup_table` width fixes the pool's size, so the artifact boot measures
nothing. It allocates the pool once at the fixed size and binds the inputs to
it. The eager warmups still run on its null page, which loads each graph. The
ledger, its fallback eager peak and the rewire are skipped. A pool larger than
a device's reported free memory is refused. A runtime that reports none is not
checked. A decoder that pins one cache and leaves another symbolic is refused.

The per-step graph inputs (tokens, KV metadata, sampling rows) are not
reserved: they are small. The graph input stager packs inputs of at most 64 KiB
into shared device arenas at 256-byte boundaries, about what separate
allocations took. A `Stable` arena is sized at its inputs' maximum shapes, per
device (a lookup table is `max_batch x lut_width x 4`
bytes per leaf: 2 MiB for 512 x 1024), and each captured spec shape holds its
own set. Their host staging is fresh pinned memory every step from MLRT's
caching host allocator, which holds each buffer until its copies have run, so
it costs no device memory.

"Resident" covers the vision encoder MEF and its weights on every family: the
driver loads them before the pool (`Executor::load_vision_model`) and logs the
device-0 free memory they took as `vision encoder loaded before KV sizing
vision_resident_gib=...`. It also covers the fused spec MEF: every spec adapter
loads it in `Executor::load_spec_model`, before the pool, so its weights are in
`free` when it is read.

Every boot runs the eager prefill and decode warmups on the stand-in cache
before sizing, as above. Graph capture, the sampler warmup and spec capture run
after sizing, against the sized pool: they admit reserved requests through the
pool's allocator and release them after the forward, so they use real pages
and borrow nothing from live requests. A spec boot warms its widest context
steps through the fused graph on the stand-in; on a sized pool (a boot with a
cache it did not size) only the M3.1 `DSpark` adapter warms it.

Capture output maps keep borrowed views, matching MAX's capture runner. Their
addresses and tensor metadata stay available for sampling after replay, while
warmup releases the owning output buffers so later captures can reuse the same
allocator storage. Consume these views after their replay and before a later
dispatch on the ordered device stream overwrites the storage; they are not
independent snapshots of every captured shape.

MLRT's `MemoryManager::getMemoryInfo()` reports managed allocator occupancy,
not all driver allocations. `DeviceContext::allocBuffer()` routes ordinary and
capture buffers through its free lists. The cuBLAS and cuBLASLt wrappers pass
explicit workspace buffers allocated through `ctx.enqueue_create_buffer()`, so
those workspaces go through MLRT. Default vendor-internal allocations are not
routed through these free lists. The NCCL path calls `ncclCommInitAll()` and
`ncclAllReduce()` without an MLRT allocation callback, so its internal
communicator and workspace allocations are outside MLRT accounting. The custom
allreduce path consumes graph-provided MLRT signal and scratch tensors instead.
Source references: [MLRT allocator accounting][allocator-accounting],
[MLRT buffer allocation][buffer-allocation],
[cuBLAS workspaces][blas-workspaces], and
[vendor collectives][vendor-collectives].

[allocator-accounting]: ../../../MLRT/lib/Driver/MemoryManager/MemoryManager.cpp
[buffer-allocation]: ../../../MLRT/lib/Driver/DeviceContext/DeviceContext.cpp
[blas-workspaces]: ../../../max/kernels/src/linalg/matmul/vendor/blas.mojo
[vendor-collectives]: ../../../max/kernels/src/comm/vendor/ccl.mojo

#### An eager spec step across devices must not spill

An eager spec step on more than one device must stay inside what the memory
ledger claimed for it. A workspace that outgrows the claim does not fail. MLRT
serves what its pool misses from the driver and frees it later with `cuMemFree`,
which waits for the device to go idle. That free runs on whichever runtime
worker drops a buffer, including the worker a collective's next per-device
launch is pinned to. A peer already spinning at that collective's barrier then
waits forever: one GPU at 100%, the other idle, the engine loop inside
`M_executeModelSync`. MiniMax-M3.1 DSpark at TP2 and
`--device-memory-utilization 0.99` left the pool about 2 GiB against a 512 MiB
request per sparse-attention call and hung in its first minute of load.

The claim is the widest context step every spec adapter runs on the stand-in,
plus the margin, so that floor is measured: no fixed reserve stands under it.
A step wider than the one measured (a prefill budget raised after boot) is not
covered.

#### An eager spec launch behind a step in flight

Under `--overlap` a spec context step can launch while another step is still
on the device, and so can a step behind a context step in flight. Each
allocates an eager forward's inputs and transients as it launches. On artifact
serving none of them syncs the devices first. The boot guarantees the room
instead:

- **The room.** Each device's eager room is the ledger's claim for the widest
  eager step (its measured transients, or the fallback eager peak without
  allocation statistics) plus the margin, the same
  [capture floor](#the-memory-ledger) every capture holds free. Once warmup is
  done (capture, the widest-step verify, the verify-cost sweep), a boot on the
  speculative chain claims that room on every device once more, and fails
  naming `--device-memory-utilization` and `MACH_MEMORY_LEDGER_MARGIN_BYTES`
  when a device cannot hold it (`boot::check_eager_room`). A `vmm_grow` boot,
  whose capture does not check the room, runs the same check.
- **Why one room is enough.** Steps launch on one compute stream per device,
  and an eager step's transients are freed, ordered on that stream, once the
  host has enqueued it, so the next launch reuses them without a wait. What
  the step in flight still holds until it retires (its outputs, the feed's
  few tensors) is small, and comes out of the margin. A second widest-step
  room would cost the KV pool that much on every device and buy nothing the
  margin does not.
- **Replayed verify steps.** A verify step that replays its captured graph
  allocates its activations, workspaces and outputs in capture's pools. Its
  only eager allocations are the spec feed helper's outputs, a few int64
  tensors of `rows × (K + 1)` elements that the margin covers.

The registry boot keeps its own gate (`engine_rt::registry_launch_gate`),
which syncs the devices before such a launch when the free figure, less what
graph capture's pools keep, is short of the widest step's measured need.

#### Speculative capture spends the utilization headroom

With speculative capture on, `--device-memory-utilization` bounds the *sized*
footprint and not the occupancy: warmup then captures into the headroom until it
reaches the [capture floor](#the-memory-ledger). Holding more memory back from
the pool buys nothing, because whatever the pool leaves, warmup captures into.
On a boot that measured its eager forward, `MACH_MEMORY_LEDGER_MARGIN_BYTES`
raises the floor. An artifact boot on a runtime without allocation
statistics holds the fallback eager peak and the margin as its floor.

Each capture holds the floor on every device, because under VMM the free
figure also counts graph-pool blocks that eager allocations cannot use. See
[graph capture coverage](graph-capture.md#graph-capture-coverage).

The free slice left after warmup is what a vision encoder allocates from, and
one sequential video does not probe it -- but neither does concurrency add to
it. Only one encode is ever in flight, because the engine loop is one thread
and both encoder families execute synchronously inside it, so the draw is a
per-launch cost and not a per-concurrent-request one. On
Qwen3.8-27B-NVFP4 video requests of 11660 embedding rows it is 4682 MiB with
one request in flight and 5300 MiB at 8 and again at 16 concurrent.

The figure that decides whether a deployment survives that is not `free_gib`.
It is whether the encoder's allocations fit inside the memory manager's
budget, or have to spill past it into the part of the card
`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT` never claimed. Measured
on one B200 at TP1, bs64, under 8 concurrent requests with 12 of 24 of them
video, `growth` being what `nvidia-smi` adds over post-init occupancy across
the whole load:

| arm                                               | KV pages  | free     | graphs | growth    | requests    |
|---------------------------------------------------|-----------|----------|--------|-----------|-------------|
| 4096 MB floor, the text figure                    | 5296-5326 | 3.25 GiB | 33-35  | 5298 MiB  | 3 of 5 runs |
| 10240 MB floor, the vision figure                 | 5296-5326 | 9.5 GiB  | 21-23  | 72 MiB    | 5 of 5 runs |
| 4096 MB floor, `--device-memory-utilization` 0.90 | 7262      | 0.00 GiB | 1      | 12418 MiB | **4/24**    |

Row 1 is the one to read carefully. Five runs of that single unchanged
configuration -- solo, sequential, nothing else on either GPU -- passed three
times and failed twice, at identical KV pages, identical free memory and
identical captured-graph counts. It is not a configuration that occasionally
trips; it is a coin flip, because 3.25 GiB cannot hold a 5.3 GiB draw and what
happens next depends on how much of the unmanaged remainder is still there.

Row 2 is the regime to be in, and the reason to read `growth` rather than
request counts: the encoder's allocations come out of the pool, the card does
not move at all, and there is nothing left to gamble on. It costs no KV pages
-- the floor spends capture's share of the headroom, not sizing's -- and the
captured graphs it gives up cost nothing measurable, since 13 and 30 graphs
both decode at 3.8 ms and single-stream TPOT is decided by a handful of
`(batch, num_partitions)` shapes the rest of which never replay (see
[speculative decoding](speculative-decoding.md)).

A larger KV reserve is the wrong instrument here. Holding 6 GiB back from the
KV budget while leaving the floor at 4096 MB cost 753 KV pages, handed warmup
seven MORE graphs to capture, put free memory back at 3.50 GiB and failed 4/24:
whatever a reserve takes from KV, warmup captures into. (These measurements
were taken before the unified pool and priced pages differently; the mechanism,
not the page counts, is what carries over.)

**A spec-capture vision deployment needs `--device-memory-utilization` at
0.80 or lower** (MiniMax-M3, which has no spec, holds its encoder's room
through a sizing reserve instead; see
[Vision encoder memory](#vision-encoder-memory)). At 0.9 this
model sizes 7262 pages, the forward's own warmup takes the rest, and the
engine reaches serving with 0.00 GiB free before
capture runs at all -- `captured=1`, `stopped_for_memory=true`. The floor
cannot rescue that, because free memory is already below it when warmup
starts, and the reserves large enough to fix it (10-16 GiB) cost more KV than
the utilization knob does. The fraction is what creates the headroom; the
floor only stops capture spending it. How low to go depends on the MEF's batch
and length: lower it until `free_gib` after initialization clears the vision
floor.

#### Vision encoder memory

A vision engine holds two things on device 0, where the encoder runs, beyond
the inject buffers every rank holds:

- **The encoder's weights.** The vision MEF loads before KV sizing on every
  family, so `free` already excludes it. Sizing charges what the allocator
  reports, not the declared size: MiniMax-M3 declares 1.61 GiB of tower
  weights, and free memory drops by 0.25-0.75 GiB across the load
  (`vision_resident_gib`; the allocator counts 256 MiB granules).
- **The encoder's activations.** Allocated per launch and freed after it, so
  no occupancy read finds them. A measuring boot runs them in its vision
  warmup and the ledger claims the step's peak (`shape="vision prefill"` in
  the boot log). A boot whose vision warmup does not run (a pipeline stage, a
  pipeline artifact) reserves nothing for them by default: the encoder runs
  inside the ledger's margin and the utilization headroom. Set
  `--vision-encoder-reserve-bytes` to hold room free on device 0. An
  encoder-only engine (`--encoder-pull-mode required`) runs no vision
  warmup: its tower loads but never launches.

Figures measured by hand, for `--vision-encoder-reserve-bytes` on a boot
whose vision warmup does not run:

| Family     | Peak    | Basis                                                          |
|------------|---------|----------------------------------------------------------------|
| MiniMax-M3 | 6 GiB   | One launch at its largest item, a 16,384-row (3584-tier) image |
| Gemma 4    | -       | Not measured; launches capped at 65,536 patches                |
| Qwen3.5    | -       | Not measured; its vision warmup measures it                    |

The measurements below were taken before the unified pool, which prices
pages differently: the reserve and the free memory carry over, the page counts
do not. The MiniMax-M3 figure, measured on the 6-layer slice on one B200,
eager, with
the memory manager's budget made hard
(`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_ONLY=1`) so an allocation past it
fails instead of spilling into the part of the card the manager never
claimed. One 3584x3584 `detail=high` image, 16,566 prompt tokens, which needs
between 5.25 and 5.75 GiB free:

| Build  | Utilization | Reserve | KV pages | Device-0 free after init | The image                                  |
|--------|-------------|---------|----------|--------------------------|--------------------------------------------|
| Before | 0.97        | -       | 165,665  | 4.25 GiB                 | Out of memory in the forward; engine exits |
| After  | 1.0         | 4.5 GiB | 165,147  | 4.75 GiB                 | Out of memory                              |
| After  | 1.0         | 5 GiB   | 164,540  | 5.25 GiB                 | Out of memory                              |
| After  | 1.0         | 5.5 GiB | 163,933  | 5.75 GiB                 | Served                                     |
| After  | 1.0         | 6 GiB   | 163,326  | 6.25 GiB                 | Served                                     |
| After  | 0.97        | 6 GiB   | 157,473  | 11.00 GiB                | Served                                     |

The failures read `Memory manager cannot satisfy allocation (out of memory)
... requested 2.94GB`. The request grew the pool by 5,892 MiB; MAX's
allocator held 5,632 MiB for the same tower forward.

The reserve is device 0's alone. The pool is allocated alike on every device,
so under tensor parallelism it pays for the reserve only when device 0 bounds
the pool once the reserve is held: in full if device 0 was already the
tightest, by the difference if another device was tighter by less than the
reserve, and not at all otherwise. `vision_encoder_reserve_gib` in the
`unified KV pool sized` line is what this boot paid (`0` when another device
bounds the pool).

Example: MiniMax-M3.1 EP8/DP2 with DSpark and a vision MEF at
`--device-memory-utilization 0.9` (v19, 2026-11-23). Device 0 had 108.4 GB
safe for KV against 115.0-117.9 GB on devices 1-7, so every device got a
108.4 GB arena (100.96 GiB) and devices 1-7 each left 7-9 GB unused. Python
MAX on the same box sized 103.51 GiB of KV per device.

What text traffic loses when vision is on, MiniMax-M3 at TP2 on two B200s,
`bs32/32768`, capture on, utilization 0.9 unless noted, first boot (6 GiB
capture transient reserve), the 3584-tier image served on every vision boot:

| Boot                                       | KV pages | Seats | Device-0 free after init |
|--------------------------------------------|----------|-------|--------------------------|
| Text only (no vision MEF)                  | 2,947    | 11    | 22.00 GiB                |
| Vision, before the reserve                 | 2,915    | 11    | 21.50 GiB                |
| Vision, with the reserve                   | 1,758    | 6     | 27.75 GiB                |
| Vision, with the reserve, utilization 0.95 | 3,199    | 12    | 19.75 GiB                |

At 0.9 the reserve costs 1,157 pages, five seats at 32,768 tokens: the 6 GiB
now sits inside the utilization fraction instead of borrowing from the slack
outside it. Because the largest image now fits inside the fraction, that slack
is no longer needed for it, and 0.95 buys the pages back.

Graph capture holds the reserve free with the rest of device 0's
[capture floor](#the-memory-ledger): captured graphs pin workspace in the same
pool, so a warmup that captured past it would spend the encoder's room before
the first image. Without the reserve and without a measured encoder, a spec
capture's floor holds 6 GiB for it. The warmup line reports
`stopped_for_memory`.

Gemma 4 and Qwen3.5 reserve nothing by default, so for them the change is the
weights alone, which no longer come out of the headroom after sizing:

| Model (TP1, capture on)          | Utilization | KV pages before | KV pages after | Seats before | Seats after | Vision weights (allocator) |
|----------------------------------|-------------|-----------------|----------------|--------------|-------------|----------------------------|
| Qwen3.8-27B-NVFP4, 128 x 262,144 | 0.95        | 11,738          | 11,706         | 104          | 104         | 0-0.25 GiB                 |
| gemma-4-31B-it, 16 x 4,096       | 0.9         | 1,490 + 578     | 1,467 + 570    | 46           | 45          | 1.0 GiB                    |

At the end of initialization `vision encoder headroom on device 0 after
initialization` reports `free_gib` against `encoder_reserve_gib`, and warns
when free memory is short of the reserve.

The encoder reserve stacks with the ledger's measured claims (see
[The memory ledger](#the-memory-ledger)), since no warmup launches the encoder.

## The arena and NIXL registration

The KV pool is one `uint8` arena allocation per device. By default MLRT serves
it from its CUDA VMM arena, which maps each granule separately, so it is not
necessarily one CUDA allocation. dKV and prefill/decode disaggregation register
the whole arena with NIXL, and UCX's default cannot register a range that spans
several mappings. A co-located dKV store is served without NIXL and needs
nothing; for NIXL transfers to a remote store set one of these (without one,
the connector refuses them and names both):

- `UCX_CUDA_COPY_REG_WHOLE_ALLOC=off` registers the whole range via dmabuf
  (needs dmabuf support).
- `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM=0` makes every buffer its own CUDA
  allocation.

Prefill/decode disaggregation needs neither: it registers each CUDA allocation
of the arena as its own region
([disaggregation](disaggregation.md#arena-registration)). Neither
affects an engine that uses neither feature. See
[dKV](dkv.md#arena-first-registration).

## Target weights during speculative decoding

A spec boot loads one fused MEF, which holds the only device copy of the
target weights. Every spec adapter loads the target checkpoint itself and
binds it host-origin under `target.`, and the MEF builds its device copy from
those host pointers.

## Host memory

The engine maps the checkpoint's safetensors files and hands MAX host pointers
into them. The mappings stay for the life of the process: the MEF's host-side
launch code reads per-tensor scale scalars through those pointers on every
step, and freeing them crashes the first forward pass.

The pages behind the mappings are another matter. Initialization copies every
device weight to the GPU, so once every model is loaded the engine drops the
checkpoint's resident pages (`MADV_DONTNEED`, then evicts them from the page
cache). Only the scalar pages fault back in. Without this the whole checkpoint
stays resident and counts against a container's memory limit: 31 GiB for
Gemma 4 31B NVFP4.

- The release covers the runtime bridge's and the spec adapter's checkpoint
  mappings. It logs `checkpoint pages released from the host` with the bytes
  advised per mapping set. A spec boot maps the target checkpoint once, in
  the spec adapter.
- Evicting the page cache means a restart on the same host reads the
  checkpoint from disk again rather than from a warm cache.
- The vision encoder's mapping stays resident, since its registry reads the
  checkpoint at execute time.
- MEF files are not covered. MAX maps and owns them, and they are small next
  to the checkpoint (about 125 MB for Gemma 4 31B).
- `--keep-weight-pages` turns the release off, for comparing page-fault counts
  or keeping the page cache warm across restarts.

### NUMA placement of static buffers

An artifact's `static_buffers` are page-locked host memory that the GPUs read
in place: DeepSeek-V4.1's Engram tables are about 189 GiB per engine. Without
a memory policy their pages land on the socket of the thread that allocates
them, then spill to the other socket once that one is full of checkpoint page
cache (`vm.zone_reclaim_mode=0` takes remote free memory before it evicts
local cache). Two engines on one host can then pile their buffers onto one
node and starve whatever is bound there, such as another engine's dKV share.

A pipeline-artifact boot therefore allocates every static buffer under one
placement over the NUMA nodes of the engine's GPUs, read from each GPU's PCI
bus id through `/sys/bus/pci/devices/<address>/numa_node`:

- One node: the buffers bind there (`MPOL_BIND`) when the node has room for
  their total, counting free memory, file cache and reclaimable slab, less a
  1/64 reserve. A bound allocation evicts local page cache instead of
  spilling.
- Several nodes: the buffers interleave over them, which needs no room check.

The boot logs `static buffers placed on their GPUs' NUMA nodes` with the
placement. When none applies (a GPU's bus id or node cannot be read, the one
node lacks room, the kernel refuses the policy, or the allocation under it
fails), it logs `static buffers keep the thread's existing NUMA policy` once
with the reason, and allocates them under that policy. The placement replaces
a launch-time `numactl` policy while the buffers are allocated and restores it
afterwards. Page-locked pages do not migrate, so the placement holds for the
life of the process.

## Related docs

- [KV cache](kv-cache.md) — the pool, its page geometry, and prefix reuse.
- [Architecture](architecture.md) — component ownership and startup order.
- [dKV external KV tier](dkv.md) — the off-device tier over the same arena.
- [Speculative decoding](speculative-decoding.md) — the target weights a spec
  boot holds.
- [Instrumentation](instrumentation.md) — the memory and allocation counters.
- [Troubleshooting](troubleshooting.md) — boot refusals on pool size.
