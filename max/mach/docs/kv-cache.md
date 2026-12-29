# KV cache

Mach keeps all per-request model state, attention KV, recurrent state and
speculative-decoding scratch, in **one unified pool per device** (per
data-parallel replica). The scheduler decides which request runs; the pool
decides which pages it holds. The executor reads GPU views of the pool.

For row and step terminology, see [batching](batching.md). For the scheduler
call flow that admits, grows and preempts requests, see
[scheduling](scheduling.md). For the device memory budget, see
[GPU memory](gpu-memory.md).

## Mental model

Each device holds one `uint8` **arena**. The arena is cut into equal **huge
pages**. A huge page is typed to one **leaf** at a time and carved into that
leaf's **little pages**. A leaf is one kind of region with its own page shape:
a KV group's K/V, a recurrent conv pool, a recurrent state pool, a draft KV
group, or a per-request speculative shadow or ring. Any huge page can move to
another leaf once nothing in it is live (a *retype*), so no leaf has a
pre-assigned share of memory.

A value written by one leaf can become a NaN when read as another dtype.
Mach marks every little page of a retyped huge page stale and clears each
freshly allocated page with a stream-ordered byte memset before its first
forward. Consecutive clears merge into contiguous byte ranges. Reusing a
page within the same leaf preserves its data. Imported pages keep their
transferred contents; a clear must not run after the transfer lands.

```mermaid
flowchart LR
  Req[RequestId] --> Pages["little pages, per leaf"]
  Pages --> A["g0.full: page 17, 4, 91"]
  Pages --> B["g1.window: page 3, 8"]
  Pages --> C["rec.conv / rec.state: one page each"]

  Batch[ReadyBatch row] --> CL[cache_lengths]
  Batch --> LUT["per-leaf lookup_table row"]
  LUT --> A

  A --> V["leaf view of the arena"]
  B --> V
  C --> V
```

Kernels see each leaf as an ordinary paged tensor: a zero-copy view of the
arena with the leaf's own page shape. Every request holds a logical list of
little pages per leaf. The model does not need them to be physically
contiguous; every step carries a lookup table that maps `(batch row, logical
page slot)` to a little page id, separately for each leaf.

| Layer                              | Owns                                                                                                                          | Uses                                             |
|------------------------------------|-------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------|
| `engine-kv::pool` (`pool::Engine`) | Pure bookkeeping: huge-page states, little-page slabs, prefix index, eviction, request lifecycle, recurrent rungs, tier plans | Nothing else: no GPU, FFI or `engine-core` types |
| `UnifiedKvCache`                   | One `pool::Engine` per DP replica, the arena and its leaf views, the tier seam                                                | `pool::Engine`; one concrete type, no traits     |
| `Scheduler`                        | Request lifecycle, admission, growth, preemption, step building                                                               | The shared `Arc<UnifiedKvCache>`                 |
| `Executor` / `PlannedInputSet`     | Per-step H2D copies (through the graph input stager), queued page ops, model input wiring                                     | The same `Arc`: leaf views and bindings          |

There is no per-type pool. Every KV group, every recurrent conv and state pool,
every draft group and every per-request spec shadow or ring is a leaf, and they
all draw from the same arena. FLUX and other KV-less models boot a cache with
zero leaves: every admission succeeds and holds nothing.

## Ownership and threading

```mermaid
flowchart TD
  E[Engine] --> UKV[Arc UnifiedKvCache]
  UKV --> POOL["Mutex: pool::Engine per DP replica + side state"]
  UKV --> VIEWS[arena and leaf views, OnceLock]
  UKV --> TIER["Option LeafTier: dKV, host tier or None"]
  UKV --> XFER["Option KvTransferConnector: disaggregation or None"]

  S[Scheduler task] -->|admit, grow, commit, build step| UKV
  X[Engine loop] -->|leaf views and bindings| UKV
  X --> PIM[PlannedInputSet]
  PIM --> META[per-leaf lookup_table, shared cache_lengths]
```

The scheduler task and the engine loop hold the same `Arc<UnifiedKvCache>`,
one concrete type with no trait in front of it. The scheduler admits, grows,
commits and builds steps through it; only the executor touches the leaf views
and bindings.

`pool::Engine` is single-threaded (`&mut`). `UnifiedKvCache` wraps it in one
mutex, so there is no lock order inside the pool to get wrong; the scheduler,
the executor's step build and the engine loop's poll all take it. Device views
live in `OnceLock`s outside the mutex so executor hot-path access does not
take the lock. The per-step `cache_lengths` / `lookup_table` tensors belong to
the executor's `PlannedInputSet`, not the cache; see [Runtime input
wiring](kv-wiring.md#runtime-input-wiring).

The engine allocates the arena once during startup, after the weights are
resident and before the executor wires its inputs:

```mermaid
sequenceDiagram
  participant E as Artifact boot
  participant K as UnifiedKvCache
  participant R as RuntimeBridge

  E->>K: UnifiedKvCache::from_layout(layout, bounds, pool_bytes)
  Note over K: planner: huge page, ratios, M, boot checks
  E->>K: allocate(rt)
  K->>R: alloc_gpu_tensor_zeroed_on arena (per device)
  K->>R: create_view_at per leaf (offset 0)
  K-->>E: leaf views, bindings
  E->>E: executor initialize wires views into inputs
```

Under tensor parallelism each device allocates its own arena (see
[Tensor-parallel sharding](#tensor-parallel-sharding)); the diagram shows one
device. A KV lease drops under the pool lock but never while another lock is
held; see [Spec and overlap interactions](#spec-and-overlap-interactions).

## Arena and geometry

Per device, the planner (`pool::geometry::plan`) turns the pool budget `B` and
the leaves into the layout. **Geometry is exact while every leaf stays packed;
a leaf that declares a `stride_alignment` may pad.**

- A leaf's page is `d_l` bytes (its `data_bytes`): `page_size` tokens of every
  layer for a paged leaf, or one request's whole state for a recurrent leaf.
- With no leaf declaring a `stride_alignment`, the huge page is `H = lcm(d_l)`
  over all leaves and `ratio_l = H / d_l` little pages of leaf `l` fit one
  huge page. Every leaf's stride is its own `d_l`, so every leaf view is
  packed and the `page_stride` runtime input stays `-1`. An `Embedding` leaf
  is excepted: it takes a stride from the huge page rather than setting it
  (see [Leaves](#leaves)).
- When a leaf declares a `stride_alignment` (its kernels take the page stride
  as a runtime `page_stride` input, so they read any stride that is a multiple
  of it), the planner searches a smaller huge page
  instead, as MAX's `plan_jenga_geometry` (`jenga_block_pool.py`) does: each
  such leaf pads a few percent of its page
  onto a divisor of the searched `H`, the search takes the fewest padding
  bytes and then the smaller block — so the exact geometry still wins whenever
  it fits — and the budget only rules out blocks it cannot hold two of, so
  pools with different budgets agree on every stride.
- The arena is `[ huge 0 | huge 1 | ... | huge M-1 ]`, exactly `M * H`
  bytes:

```text
 0        H                          M*H
 | huge 0 | huge 1 | ... | huge M-1 |
```

- Every leaf's stride — its own `d_l`, or its padded page stride — divides
  `H`, so every leaf view base (byte 0) and every huge page start is 16-byte
  aligned, and a multiple of the leaf's row size too unless the leaf is an
  `Embedding` one, whose rows it addresses by byte.
- `M = floor(B / H)` huge pages, so the arena never exceeds `B`. Each leaf pins
  one of them for life (see [Null page](#null-page)).

Every leaf's view starts at byte 0, so little id `i` is at `i * stride_l`
(`d_l` for a packed leaf), and huge page `h` holds ids `h * ratio_l ..
(h + 1) * ratio_l`. A paged leaf's view is shaped `[M * ratio_l, <leaf page
shape>]` in the leaf's dtype; a recurrent or scratch leaf's is
`[M * ratio_l * layers, <row shape>]`. The engine makes one
`create_view_at` call (offset 0) per leaf per device.

Examples at bf16 KV:

| Model (devices)      | `H`         | Leaves and ratios                                  |
|----------------------|-------------|----------------------------------------------------|
| SmolLM-135M (1)      | 2,949,120 B | `g0.full` 1                                        |
| Gemma-4-31B (1)      | 100 MiB     | `g0.window(1024)` 1, `g1.full` 10                  |
| MiniMax-M3 NVFP4 (2) | 7,471,104 B | `g0.full` 19, `g1.full` 1, `g2.full` (indexer K) 4 |
| Decider-2B (1)       | 81 MiB      | `g0.full` 27, `rec.conv` 128, `rec.state` 9        |

Nothing is padded unless a leaf declares it, so `H` can be large when leaf
pages share few factors: the pool is a few dozen huge pages and a retype evicts
a lot of cache. An artifact served through `engine-executor` pads as MAX's pool
does: a leaf whose `kv_cache` record carries a `stride_alignment` pads by at
most `0.1` ([page padding](#page-padding); see
[Jenga KV principles](jenga-kv-principles.md#when-the-lcm-blows-up)).

### Page padding

A leaf with no recorded `stride_alignment` stays packed, and the planner picks
the exact LCM, as above. For a leaf that records one, the planner ports MAX's
Jenga search at a fixed cap of `0.1` (MAX's default): each paged leaf may spend
up to that share of its page on pad bytes, so the leaves tile a smaller `H`.
No flag or environment variable changes the cap. For the stranding warning, use
a larger pool (`--device-memory-utilization`, more devices). For the failed size
check, use a larger pool or a shorter `--max-length`. For the "huge page past 64
bits" error and the "padded stage leaf cannot be handed off" error, no operator
setting changes the outcome, because padding comes from the leaves'
`stride_alignment`.

- Candidates are `H = ceil(r * d_l / grid) * grid` for every leaf and
  `r <= 256` (the grid is the lcm of each leaf's stride alignment, or page when
  it has none), plus the exact LCM, capped at 128 MiB. The winner has the fewest
  pad bytes, then the smaller `H`; the exact LCM is one of the candidates and
  has no pad, so it wins while it is under the cap, and a search with no
  candidate falls back to it. Only the floor `B / H >= 2` involves the pool,
  so pools of different sizes agree on every stride. The boot check still runs
  afterwards.
- A leaf's `stride` is `H / r` for the largest `r` that divides `H` with a
  stride a multiple of the leaf's `stride_alignment`. A paged leaf declares its
  rows (and 16 bytes) as the alignment; a scales leaf also its values' rows,
  MAX's `lcm(values alignment, scale row, 16)`. Recurrent and scratch leaves
  stay packed (`stride_alignment: None`): a pad of whole rows gains nothing
  there.
- Every paged leaf of every model declares an alignment: every graph reads the
  `page_stride` input through the shared KV ops. A `PagedCacheValues` built
  with a packed stride would read a padded pool as packed and return wrong
  logits without failing (Qwen3.8's graph did, before it took the input). An
  MEF exported before that graph change still reads a padded Qwen3.8 pool as
  packed, and nothing checks for it at boot: re-export it before padding it.
- A padded leaf's range is `blocks * stride` bytes. Its kernel view is the
  packed alias with `dim0 = len / stride` and the `page_stride` input is the
  stride in elements (`-1` when packed). Copy and zero ops move data bytes at
  `page * stride`; the tier, dKV and NIXL move `[blocks, stride]` bytes, pad
  included, so a restore needs no special case. The dKV fingerprint folds the
  stride: padded leaves start cold once, unpadded leaves hash as before.
- The boot plan line prints `name=data->stride (+x%)`, and the boot log warns
  when `n_leaves * H` exceeds 5% of the pool (one pinned huge page per leaf
  strands that much).
- A pipeline stage keeps the strides of its own search and scales `H` by the
  agreement's multiple. Stages need proportional page bytes per leaf, so an
  uneven full/window layer split (5:3 on one stage, 3:5 on the next) is refused
  by the agreement, padded or not: padding only grows a stride and cannot
  reconcile it. A padded stage leaf cannot be handed off in the PP
  disaggregation path (`pipeline/export.rs` refuses).

### Split K/V groups

A group whose key is wider than its value (both of ModuleV3 MiMo-V2.6-Flash's
groups, 192 and 128) is one plane, `arity` 1, whose row per KV head packs the
key and then the value: `head_dim` is their sum, 320. Arity 1 alone does not
make a group MLA; nothing else in the pool, page bytes or slot wiring changes.
The SM100 kernel launches exactly the metadata's split-K count for such a
group. The count comes from the kernels' own dispatch, like every group's
(see [attention dispatch](#attention-dispatch)). See the
[design](../../../max/docs/internal/SplitKVHeadDimsDesign.md).

### Attention dispatch

Mach holds no copy of the attention kernels' launch rules. Each attention
cache's artifact record carries a dispatch descriptor (`dispatch`: the
attention kind and the cache facts its policy reads), and the boot hands
every group's descriptor to the kernels' `M_attnDispatchResolve`. What it
returns sizes the group's dispatch record and its capture key: the split-K
count and a launch variant. For MLA the variant is the kernel variant. For
an MHA cache it names the route and split SM100 FA4 picks inside its
launch, so a replay reduces as eager execution does, when the kernels name
it (`fa4_decode_launch_code` in `attn_dispatch.mojo` lists the conditions:
depth 64, an unsplit row, 128-token pages, a recorded query head count, a
causal mask, and a B200 or B300). The artifact's MHA descriptor carries the
query heads, the KV dtype and the mask window that choice reads. A cache
the kernels don't name keeps the split alone in its key, and a replay at a
longer captured cache length may reduce in a different order from eager.
The boot refuses a record without a descriptor, and a descriptor the
kernels refuse.

### Boot checks and refusals

Startup stops when:

- `H` does not fit 64 bits and no padded geometry fits (see
  [page padding](#page-padding)). There is no huge-page cap: an `H` above 1 GiB
  plans, and the boot log warns when the pinned huge pages strand over
  5% of the pool (`n_leaves * H` over 5% of `B`), naming the leaf that
  pushed the LCM up, or the padded huge page the planner chose.
- A leaf page is not a multiple of its row size or of 16 bytes (kernel
  copies need 16-byte alignment).
- **Boot check:** one maximum-length request (every leaf at full context, a
  window leaf's reservation plus the page a prefill chunk keeps, a recurrent
  live plus successor, its scratch pages, each leaf's null page) does
  not fit in `M` huge pages, so the pool holds at least one per leaf. The
  message names `H`, `M`, `B` and each leaf's `d_l`. A pipeline artifact boot
  refuses only when not even one page per leaf fits. Otherwise it cuts the max
  length to the longest whole-page length whose floor fits, logs
  `Clamping max_length from X to Y`, and serves at that length. The lookup
  tables keep the uncut width.
- A block id `M * ratio_l` reaches `2^32`, or a recurrent row id
  overflows `u32`.

The fix for a failed size check is a larger pool (`--device-memory-utilization`,
more devices, a shorter `--max-length`); no flag resizes one leaf. A
misaligned leaf page or an id overflow is a spec error, and no pool size
changes it.

A compressed entry is readable only once every token it packs is committed
(`(slot + 1) * tokens_per_slot <= committed_length`), so an odd committed
length leaves the tail slot pending.
`cache_lengths` stay in tokens; the kernel applies the ratio itself.

### Tensor-parallel sharding

Under tensor parallelism (one attention replica's devices) the head axis
is sharded: each device holds `num_kv_heads / n_devices` heads, matching MAX's
`n_kv_heads_per_device`. When the head count does not divide the device count
(wide TP) each device holds one replicated head. MLA latents and the MiniMax-M3
indexer K are replicated. All devices of a replica share one layout (same `H`,
`M` and ratios), because TP shards every leaf identically or replicates it; the
page ids and the bookkeeping are device-independent, and `d_l` is the per-device
byte count.

### Decode context parallel sharding

A decode context parallel (DCP) group shards a full-attention group by token
position instead of by head (`KvStorage::Full`'s `Dcp::On { size, interleave }`,
read through `KVCacheConfig::dcp`). Only a full group holds a `Dcp`, so a
window or ring group cannot be sharded by position. The
[GLM-5.3 doc][dcp-doc] covers the model side; the pool sees only this:

- A scheduler page covers `128 * dcp` tokens (`model.page_size`), and each
  rank's device page holds its 128 rows of them (`slots_per_page`). Bytes per
  device page match the unsharded build's.
- Lookup tables and `cache_lengths` stay global and identical on every rank.
  Only the kernels map a position to a rank and a row, so the host computes no
  per-rank slot or length.
- `KVCacheConfig::dcp_interleave` (`I`) sets how many consecutive positions a
  rank owns: position `p` is on rank `(p / I) % dcp`, at local slot
  `(p / (I * dcp)) * I + p % I` (`KVCacheConfig::dcp_slot_of`). `I = 1`
  strides one token per rank; `I = 128` gives each rank whole device pages, so
  rank `r`'s page `k` holds the unsharded build's page `8k + r` at DCP8.
  A disaggregated handoff between a DCP engine and an unsharded one is
  allowed only for that page-aligned layout: a DCP decode's rank `r` reads
  prefill page `k * dcp + r`, and an unsharded decode's page `m` reads the
  DCP prefill's rank `m % dcp`, page `m / dcp`. Interleave 1 stays refused,
  because the connector does not restripe a token stripe.
- `validate_for_page_size` requires the page to be a multiple of `dcp * I`
  (`I` divides the 128 device rows). `Dcp::new` refuses a zero, and an
  interleave without a second rank, so `Dcp::Off` is the only unsharded
  layout.
- Everything else is interleave-agnostic: prefix hashes and hits count
  scheduler pages, the host tier moves every rank's device page of a logical
  page together (a DCP leaf is never `replicated_across_tp`), and overlap
  advances the global lengths.
- A [pipeline artifact](serving.md#serving-a-pipeline-artifact) records the
  split as each cache's `context_parallel` (`degree`, `interleave`), which the
  boot turns into each group's `Dcp`.

[dcp-doc]: models/glm-5.3.md#decode-context-parallelism

### Buffers outside the arena

Every cache state is a leaf, so the arena is the pool and nothing else. The
indexer score scratch (MiniMax-M3, M3.1) and the vision inject buffers are not
cache state. `PlannedInputSet` allocates them after the arena. A measured
boot counts them in its eager peak (see [GPU memory](gpu-memory.md)), and every
boot measures.

A speculative step's carried inputs, the draft distributions and a text
watermark's state, are not cache state either. Each step's graph returns them,
and the executor fills the next step's inputs from kept copies of those
outputs. The memory ledger claims the copies before the pool is sized (see
[speculative decoding](speculative-decoding.md#text-watermark)).

### Null page

Each leaf pins one huge page for life, from the low end of the arena: the
`HiSparse` sparse-offload leaf takes huge page 0 (its kernels read page `0` as
empty), the others the next ones in leaf order. The pinned page is typed to the
leaf and never released, retyped, evicted whole or compacted. Its first little
page, `null_id = h * ratio_l`, is the leaf's null page; the rest are ordinary
pages. The null page is a write sink that is never trusted for reads: padding
rows, lookup-table padding and freed sliding-window slots point there. The
attention kernel's SIMD lookup-table loads compute addresses for padding
entries without a sentinel check, so the sentinel must resolve to real,
in-bounds memory of the same leaf. Host page lists keep `LittleId(0)` for an
empty slot (no leaf's live page) and the step builder writes `null_id` in its
place.

## Leaves

Every registered KV group becomes one leaf, with its kind taken from the group:

| Kind        | Holds                                                  | Per-request slots                          |
|-------------|--------------------------------------------------------|--------------------------------------------|
| `Full`      | Full-attention K/V (also MLA latent, indexer K, draft) | `ceil(len / page)`, grows with the request |
| `Window`    | Sliding-window K/V                                     | The window plus the chunk, absolute LUT    |
| `Recurrent` | One request's conv, state or tail (coupled group)      | 1 live, plus 1 successor when caching      |
| `Scratch`   | A per-request spec or compressor-state ring            | 1 per seated request, whole life           |
| `Embedding` | A vision tower's rows, shared by image content key     | None, no token demands a page              |

- A group's storage, attention and quantization are three unions
  (`KvStorage`, `KvAttn`, `KvQuant`): each variant carries only the fields its
  kind reads, so a window has no DCP and a ring has no caching mode.
- **Groups no longer share page ids.** A target group and its draft group are
  independent leaves with independent page ids and their own lookup table.
  Nothing reads shared ids: every graph group already has its own
  `lookup_table` input.
- A pooled recurrent model adds `rec.conv`, `rec.state` and `rec.tail` leaves.
  Their coupled lifecycle, the arena they share with the KV leaves and their
  checkpoints are in [recurrent state](recurrent-state.md).
- `Scratch` leaves exist only when the run needs them: a compressor-state ring
  group (a `KvStorage::Ring` group) and the recurrent spec verify ring,
  whose lifecycle is in [recurrent state](recurrent-state.md). A scratch page
  is a real page: it is charged at admission, counts against the pool, but is
  never cached, published or evicted while held. Its page bytes are its own
  and divide the huge page the live leaves set, so it never enlarges `H`.
- An `Embedding` leaf holds a vision tower's output rows, shared across
  requests by an image's content key. It is not a graph input (no lookup
  table, no row table), is never prefix-hashed or offloaded, and no token
  demands a page of it, so it counts zero in the boot checks and at admission.
  The planner gives it the largest stride that divides the huge page the other
  leaves set, whole rows of it inside its row cap, so it never pushes that
  page up. It is declared last, only for a vision run that keeps its
  embedding cache on the GPU; a pipeline stage never declares it.
- Prefix reuse is always on, with no flag to turn it off, except for a
  block-diffusion artifact, whose denoiser writes uncommitted canvas K/V.
  `max export` records `engine_config.prefix_caching: true` whatever MAX
  Serve's `required_arguments` say; the regular engine serves an older
  artifact that records `false` without it, and the pipeline-parallel server
  refuses one. To measure from a cold cache, reset it with
  `POST /reset_prefix_cache` (see
  [overlap scheduling](overlap-scheduling.md#prefix-cache-reset)).
- `KvStorage::Full`'s `sparse_offload` marks the one full-attention paged
  leaf Hybrid HiSparse may move pages out of (see
  [Sparse offload](kv-tiers.md#sparse-offload)). A window, ring, compressed or
  recurrent group is refused, and a plan holds at most one such leaf.

## Sizing

One flag sizes the pool: `--device-memory-utilization` (default `0.95`, must be
positive). On artifact serving, `--fallback-eager-peak-bytes` stands in for
the measured peak on a runtime without allocation statistics, and the
max-single-allocation cap bounds the arena. Per device:

```text
pool_bytes = min over devices of
    total * utilization - resident - the memory ledger's claims
```

The planner turns `pool_bytes` into `(H, M, ratios)`. There is no per-class
split, no seat price, no checkpoint slot count and no windowed reserve.
[GPU memory](gpu-memory.md) has the ledger's claims and the boot log line.

**Concurrency is bounded by `--max-batch-size`, not by memory price.** The
number of seated requests (admitted and not yet released or preempted,
including `Loading`) never exceeds `--max-batch-size`; `admit` refuses with
`KvRefusal::Seats` beyond it. The indexer scratch and the capture batch are
sized by it. Whether a request fits is decided per step by
demand against the pool, so a large `--max-length` no longer reduces the number
of sequences a pool "seats".

## Page pool

Little pages share the huge-page vocabulary: a little page is **pristine**
(empty), **active** (held by a request, lease or pin) or **evictable**
(unreferenced but cached). A huge page is `Pristine` (untyped), or typed to a
leaf with `active`, `evictable` and `pristine` little pages, and takes the
highest of their states: **active** while any little page is active,
**evictable** when none is active but one is evictable, and back to `Pristine`
when all are pristine. An active huge page is also **open** while it has
pristine slots.

The pool keeps its order in dense intrusive doubly linked lists indexed by page
id (`pool/free_list.rs`), following MAX Serve's `JengaBlockPool` in
`rust_kv/kv-core`; Mach does not depend on `kv-core`.

- **Per leaf**, one free+LRU list of the unreferenced little pages: free pages
  first, then cached pages in release order, low-value buckets (`Dead`, then
  `Demoted`) ahead of ordinary `Default` pages. Allocation takes the head. The
  leaf also keeps the same order restricted to active huge pages (the
  **active LRU**), and the active huge pages with a free slot.
- **Idle huge pages** (nothing held) sit in class-ordered lists: pristine pages
  first, then evictable pages filed under the bucket of their most valuable
  cached page, oldest first within a class. The head of the first non-empty
  evictable class is the cheapest evictable huge page.

Allocating one little page of leaf `l` under the request's shared-unit grant
(below) takes, in order:

1. **Lazy demotion.** At most eight queued prefix-index entries below a lost
   prefix are demoted ([Eviction](kv-prefix-cache.md#eviction)).
2. **Leaf block.** A cacheable `Full` or `Window` leaf takes this path: if `l`
   has no free slot in an active huge page, no pristine page is left, and
   neither `l`'s list head nor the cheapest evictable huge page holds a
   low-value page, the least recently used leaf block is evicted in every leaf
   at once and `l` takes its freed page. For a window `l`, a block with no
   window page is left in place and `l` falls back to its own lists; a full `l`
   keeps trimming blocks tail-first, since its own head is a page inside a
   chain.
3. **Candidate.** When the grant has no slack for `l` (its remaining units cover
   exactly the pages that active huge pages cannot supply), the allocation
   **packs**: a free slot in an active huge page, else the active LRU head,
   spending no unit (`l`'s list head only as a last resort, with a unit).
   Packing also applies in a pool smaller than a maximum-length request plus one
   huge page per leaf, once pristine pages are fewer than leaves. Otherwise the
   candidate is a free slot in an active huge page, else, with pristine pages
   left, `l`'s list head; once pristine pages are gone, the active LRU head
   competes with the cheapest evictable huge page (step 4), and `l`'s list head
   is the fallback. A free slot in one of `l`'s own evictable huge pages counts
   like one in an active huge page once `l` already strands at least a huge
   page's worth of free slots (an O(1) check on the usage sums): typing another
   huge page would only strand more. Taking it still spends a unit.
4. **Spend a unit instead.** If the grant has a unit and the candidate is not a
   free slot in an active huge page (nor, when packing, a page in one): take a
   pristine huge page unless the candidate is `Dead`, which keeps committed
   pages while pristine capacity lasts (MAX's `prefer_claim_huge`). Without
   pristine pages, the cheapest evictable huge page wins when its most valuable
   page ranks below the candidate; a page of another leaf is retyped after its
   cached pages are evicted. A candidate inside an evictable huge page is priced
   by that huge page's most valuable page.
5. **Take the candidate**, evicting it if cached; with none, `Oom` with the
   exact deficit.

**Window fill.** After lazy demotion, a cacheable window leaf whose huge page
holds at least two requests' live windows (`ratio >= 2 * (W + 1)` in pages)
takes a free, `Dead` or `Demoted` slot of its current fill huge page. When the
fill page has none, steps 2 to 5 pick the page and its huge page becomes the
fill. Pages that stay cached `Default` once released (anchor windows, generated
tokens, landed hit pages) fill one huge page and pages that slide out fill
another, so a few kept pages do not price a huge page of slid-out ones as
`Default`. Every running request slides its window a page at a time. Taking the
leaf's oldest unreferenced page instead scattered the live pages over every huge
page the leaf had grown to, so none became evictable and no full leaf could
retype them: Beam-1.0 with DFlash2 kept over half its pool in window leaves full
of `Demoted` pages that way. Below the ratio bound, live pages pin few huge
pages, and the leaf's oldest slid-out page is the better victim, since a
`Demoted` page can still serve a hit.

In a leaf that fills, a request sliding past an earlier request's checkpoint
window leaves it `Default` only if the window ends at a branch point, which
every sibling branch resumes from; otherwise it goes `Demoted` like any
slid-out page. A harness that re-renders each answer resumes every turn at
the last prompt end and moves past it, so that window then serves only a
resubmission of the turn. Kept `Default` turn after turn, those windows took
two thirds of Beam's pool in `pool_shapes` `multi_rethink` and left it a 6%
hit rate; demoting them gives 66%. A leaf that does not fill keeps every
checkpoint window `Default`: its slid-out pages there stay resident longer
and serve the next sibling without a branch point. A pool with recurrent
state demotes them as a filling leaf does, whatever the ratio: a window there
serves a hit only beside the rung at its end, and the next turn's prompt-end
rung demotes that rung unless it is a branch point. Inkling's 512-token window
does not fill (five window pages to a huge page), and kept `Default` its
prompt-end windows grew to about 30 GB of a 76 GB pool at 128 chat sessions,
which pushed the sessions' prefixes out of the cache.

Nothing scans open or evictable huge pages, and there are no ordered-tree
indexes. See [Operation cost](kv-prefix-cache.md#operation-cost) for each
operation's bound.

`can_satisfy` is exact: shared units are the pristine and evictable huge pages
any leaf can take, and a demand fits iff `sum_l ceil(max(0, n_l - free_l -
evictable_l) / ratio_l) <= shared units`. It returns a per-leaf shared-unit
budget, and `admit`, `grow` and the successor page all allocate within it, so
leaf order and interleaving do not matter. It reads per-leaf sums the pool keeps
(all typed huge pages, and the evictable ones), corrected for the pages the
request's own hit claims, so it costs O(leaves + hit pages) rather than a scan
of every huge page. It runs on every step's grow grant, every admission and
every scheduler fit check. Packing keeps a lone request within the footprint the
boot check priced. Pinned pages (`SAVING`, `LOADING`, export leases, anything
held by a request or lease) are never evictable.

Fragmentation OOM (every huge page typed and each partly held) is possible; it
surfaces as `Oom` and the scheduler preempts. `max.kv.fragmentation` exports
the ratio.

The pool's host cost per operation must not grow with the pool: a scan over
huge pages passes every test and only shows at production pool sizes, as lost
throughput. After changing anything under `pool/`, run the
[pool host-cost benchmark](micro-benchmarks.md#kv-pool-host-cost), which fails
if any operation is more than 1.6 times slower on a pool twice the size.

## [Prefix cache](kv-prefix-cache.md#prefix-cache)

### [Joint hits across leaves](kv-prefix-cache.md#joint-hits-across-leaves)

#### [Local and tier residency](kv-prefix-cache.md#local-and-tier-residency)

### [Commit and publish](kv-prefix-cache.md#commit-and-publish)

### [Branch-point checkpoints](kv-prefix-cache.md#branch-point-checkpoints)

### [Data-parallel prefix ownership](kv-prefix-cache.md#data-parallel-prefix-ownership)

### [Media-aware page hashing](kv-prefix-cache.md#media-aware-page-hashing)

### [Eviction](kv-prefix-cache.md#eviction)

### [Operation cost](kv-prefix-cache.md#operation-cost)

### [Changing prefix-cache policy](kv-prefix-cache.md#changing-prefix-cache-policy)

## [Admission and growth](kv-scheduling.md#admission-and-growth)

### [Decode-time growth](kv-scheduling.md#decode-time-growth)

## [Preemption and progress](kv-scheduling.md#preemption-and-progress)

## [Sliding-window attention](kv-sliding-window.md#sliding-window-attention)

## [Per-step metadata](kv-wiring.md#per-step-metadata)

### [Mixed-step split record](kv-wiring.md#mixed-step-split-record)

## [Runtime input wiring](kv-wiring.md#runtime-input-wiring)

### [Per-device records](kv-wiring.md#per-device-records)

## Spec and overlap interactions

Speculative decoding changes KV reservation but not the page model. The
scheduler still owns the request lifecycle; the pool owns the pages; the runtime
reads the step inputs.

```mermaid
flowchart TD
  A[Spec decode batch] --> B[Attach draft tokens B x K]
  A --> C["Reserve K+1 target KV slots"]
  C --> D[Executor fused spec graph]
  D --> E["ExecutionResult sampled_tokens len accepted+1"]
  E --> F[advance logical cached length by committed tokens]
```

- **Draft groups are their own leaves** with their own lookup tables, so a spec
  executor builds per-group metadata instead of copying one `kv_metadata` to
  every group.
- **The rings are scratch leaves.** One page per seated request per scratch leaf
  is allocated at admission (atomically with the first chunk and the live
  pages), addressed by a `[layers, batch]` row table built from the scratch
  page id, and freed at release or preempt through the lease. Because the id is
  stable for the request's life, the row table does not move when the batch is
  reordered.
- There is no physical rollback of rejected drafts.

Overlap changes the meaning of `cached_token_count` for rows re-dispatched
before host-side `advance()` has committed the previous result.

```mermaid
flowchart LR
  H[Host committed cached_token_count] --> B[plain overlap bump]
  I[inflight_decodes] --> B
  B --> CL[GPU-visible cache_length]
```

For plain decode overlap, the scheduler adds the entry's `inflight_decodes` to
`SequenceInfo.cached_token_count`. For spec overlap, a device helper updates
cache lengths by the previous step's device `num_accepted + 1`; the fixed plain
`+1` bump is suppressed.

Page release is delayed on the overlap path through **leases**: every
`release` or `preempt` detaches the request's pages into a `KvLease` (an `Arc`
handle), and they are freed when the last clone drops, after the in-flight
forward that may read them has retired. The scheduler commits a row only after
its forward retires (`commit(.., Retired { forward })`) and drops leases then.

```mermaid
sequenceDiagram
  participant A as advance N-1
  participant G as forward N in flight
  participant S as Scheduler

  A->>S: request terminates
  S->>S: mark request done immediately
  S->>S: detach pages into a lease; seat freed
  G-->>S: retire N
  S->>S: next advance drops the lease (pages freed)
```

Recurrent and scratch pages are leased too, not only KV pages: under the arena a
recurrent or scratch page can be retyped to KV, so it must stay owned until the
in-flight forward retires. A launch error exits the engine, so a step that was
built always runs and nothing undoes its zero and restore ops. A batch whose
retire failed retires only its own step (`fail_retire`): when the launch behind
it re-dispatched the failed rows, their leases wait for that launch to retire.

## Recurrent state

A hybrid model's recurrent state, its coupled leaves and the checkpoints
(rungs) that let it reuse a KV prefix are in
[recurrent state](recurrent-state.md).

## Prefix-cache counters

`max.cache.hits` and `max.cache.misses` count prompt tokens (not pages)
reused from or missed in the prefix cache, at most once per request: at
admission, or, for a request that loads from the tier or a peer replica, once
the load settles. Separately, `max.kv.*` reports the pool, by leaf. Because the
final page is never committed, an identical two-page prompt can hit only the
first page. See [instrumentation](instrumentation.md) for the full list.

| Metric                                | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
|---------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `max.kv.pool_bytes`                   | Pool bytes, all replicas                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `max.kv.huge_pages{state}`            | `pristine`, `evictable`, `active`, `typed` (evictable plus active), `typed_not_full`                                                                                                                                                                                                                                                                                                                                                                                                      |
| `max.kv.leaf_pages{leaf,state}`       | Little pages per leaf: `pristine`, `active`, `evictable`                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `max.kv.leaf_huge_pages{leaf}`        | Huge pages typed to a leaf                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `max.kv.fragmentation`                | Typed huge pages that are not full, over typed ones                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `max.kv.seated`                       | Seated requests                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `max.kv.held_pages`                   | Little pages running requests hold as their prompt checkpoint, counted once per hold                                                                                                                                                                                                                                                                                                                                                                                                      |
| `max.kv.evictions{leaf,bucket}`       | Evicted pages by leaf and bucket                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `max.kv.retypes{from,to}`             | Huge pages moved between leaves                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `max.kv.prefix_hit_tokens{source}`    | Prompt tokens served, `local`, `peer` or `tier`, at every admission, readmissions included: a failed or short tier load is not deducted                                                                                                                                                                                                                                                                                                                                                   |
| `max.kv.prefix_hit_tokens_lost{leaf}` | Prompt tokens a joint hit stopped short of the full leaves' own hit, charged to the one leaf that lacked the pages                                                                                                                                                                                                                                                                                                                                                                        |
| `max.kv.events{event}`                | `admits`, `refusals`, `preempts`, `dead_sweep_pages`, `rungs_published`, `rungs_restored`, `rungs_evicted`, `images_evicted`, `tier_load_failures`, `tier_loads_short`, `tier_landed_pages_dropped`, `tier_lookups_cordoned`, `tier_lookups_given_up`, `queued_hit_hits`, `queued_hit_recomputes`, `queued_hit_invalidations`, `checkpoint_holds`, `checkpoint_holds_given_way`, `checkpoint_hold_hits`, `hold_eligible_admits`, `rungs_restored_<kind>`, `compaction_dropped_held_pages` |
| `max.kv.tier_bytes{op}`               | Bytes posted to the KV tier, `save` or `load`                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `max.kv.cross_replica_pages_copied`   | Little pages (all leaves) copied from a peer DP replica                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `max.kv.cross_replica_bytes_copied`   | Bytes copied from peer DP replicas, all shards                                                                                                                                                                                                                                                                                                                                                                                                                                            |

## [Tier seam and page identity](kv-tiers.md#tier-seam-and-page-identity)

## [Quantized KV](kv-tiers.md#quantized-kv)

### [Packed NVFP4 KV](kv-tiers.md#packed-nvfp4-kv)

## [Sparse offload](kv-tiers.md#sparse-offload)

## Tier lookups and pressure relief

A queued prompt's tier lookup and any tier or peer load are stages it passes
before the prefill policy sees it
([scheduling.md](scheduling.md#request-stages)).

- **Asked once, at enqueue.** The request holds its lookup until it admits;
  admission only reads it and never asks the tier. The
  lookup covers the whole committed chain, including pages a peer replica
  holds, and is asked even on a replica the decode-priority valve holds.
- **Asked with the request's page keys.** The query is built from the page
  keys the request already hashed for prefix matching, so the prompt is not
  copied or hashed again. When those keys do not cover the query (the request
  already generated tokens, or its chain stops at a sentinel key before the
  prompt's last page), the scheduler asks with its tokens instead. Both paths
  ask the same pages.
- **Cordon.** While its lookup is out, a request is not an admission
  candidate, and it holds nobody behind it. The host tier answers an ask of
  fewer than 4096 served hashes on the engine thread when the request is
  queued, so that request is never cordoned. A larger ask goes to the tier's
  lookup worker and cordons its request like a dKV lookup
  ([kv-tiers.md](kv-tiers.md#tier-seam-and-page-identity)).
- **Deadline.** A lookup still unanswered after 5 s is given up and the
  request admits as a miss. A lookup that answered in time is read however
  late its admission comes.
- **Never re-asked.** The answer is a hint: a page the tier dropped since
  fails its load, and the request recomputes from the surviving prefix.
- **Released.** Admission, cancellation, abort or failure drops the lookup,
  aborting it if it is still out. A preempted request is asked again when it
  requeues.

Requests that are asked nothing and take no tier hit by design: a request
whose prefix-cache policy is not `Shared`, one with prompt tokens already
processed, a media item without a hash span, a disaggregated import, and a
prompt with no committed page on a leaf the tier serves.

dKV bounds its own concurrency: `--max-pending-tier-lookups` caps the lookup
rounds in flight per replica (default `0`, no cap); past it a round queues in
the store. A lookup queued behind the cap is still pending: its 5 s deadline
counts from the ask, not from when a round goes out, so it cordons its request
until then like any other, then admits it as a miss.

`max_kv_events_total{event=...}` counts lookup events, not pages:

- `tier_lookups_cordoned`: requests kept out of admission candidates while
  their lookup is out, once per request per pass.
- `tier_lookups_given_up`: lookups unanswered at their deadline whose request
  admitted as a miss, once per lookup.

Past `--decode-priority-kv-pct` of the pool held (default 90%), a replica's
running decoders keep their headroom before new prompts; seated prefills and
the replica's recompute waiter continue. Cached pages count as free. The
`max.kv.pressure` gauge and `kv_pressure` pairing-log field report the
pressure the valve reads. See
[KV-pressure decode priority](scheduling.md#kv-pressure-decode-priority).

## Current refusals

The engine refuses to start, with the reason named, for:

- **A hybrid whose state pool is not a complete prefix checkpoint**, in a
  prefill/decode role: its live state rows cannot be restored from a
  checkpoint.
- **Any model whose geometry fails the boot checks** (see
  [Boot checks and refusals](#boot-checks-and-refusals)).
- **dKV or disaggregation without a registrable arena**: see
  [dKV](dkv.md#arena-first-registration).

## Invariants and pitfalls

- The [Jenga KV principles](jenga-kv-principles.md) are
  non-negotiable: one arena, every cache state a leaf, no separate buffers.
- `admit` is called at most once per request id. Chunked-prefill continuations
  `grow` the existing page lists.
- Prefix-cache hits are the joint fixed point of every leaf's rule and are
  contiguous from page 0.
- The final page of a prefill is never committed to the prefix cache.
- A request is seated until `release` or `preempt`; seated requests never exceed
  `--max-batch-size`.
- Spec draft width `K` and spec KV reserve width `K + 1` are intentionally
  different; see
  [batching](batching.md#speculative-decoding-adds-a-third-axis).
- Lookup-table padding is exactly the leaf's own `null_id`, never another
  leaf's bytes. The kernel dereferences padding entries (SIMD over-read), so an
  unbacked sentinel is an illegal-address crash.
- A leaf's `page_stride` is its own `d_l` (that is, `-1`, packed) unless the
  leaf declares a `stride_alignment` and the planner pads it, in which case
  the input is the padded stride in elements (see
  [Page padding](#page-padding)).
- Overlap must not free pages immediately on terminal, preempted or evicted
  rows; pages detach into a `KvLease` and are freed only when the lease drops,
  after the in-flight forward that may read them has retired.
- A `KvLease` must not be dropped while the cache's mutex is held (its drop
  takes the same lock). Leases held in side tables leave the guard before they
  drop.
- A recurrent rung is published only after the forward that computed it
  retires, never when it is stamped, and only if the full leaves have committed
  at least that depth.
- A restored recurrent page is copied (`Copy`), never zero-filled afterwards;
  ops run in the order the step carries them: copies out of live pages, zeros,
  peer copies, copies into live pages.
- A page freed before a step drains its queued `Zero` and `Copy` ops drops
  them and is marked stale, so its next owner zeroes it: a cancelled request's
  ops never reach the next owner of its pages (fresh request, import or tier
  landing). The drop is O(ops), once per step.
- A page awaiting a cross-replica copy (`PEER_PENDING`) and a page a peer's
  copy reads (`PEER_READ`) are pinned until the copy's fence completes: neither
  is evicted, saved, exported or recycled, and a pending page is hidden from
  other replicas' probes.
- A pinned page (`SAVING`, `LOADING`, export lease, held) is never evicted, and
  a landing page of a load that hit its deadline or was doomed stays pinned
  until the backend reports the handle terminal.
- A doomed load (a `LeafStore` handle reported `HandleState::Doomed`) will not
  land usefully, but its transfer may still write. `LeafTier::take_doomed`
  reports it once, the request rolls back on that poll as at the cordon
  deadline, and the load drains as an orphan that publishes nothing, whatever
  the handle finally reports. A backend that never dooms a load behaves as
  before.
- A sliding-window leaf keeps its `lookup_table` absolute-width and absolutely
  indexed and `cache_length` absolute; only its resident pages are
  window-bounded.
- `KvStepInputs` carries exactly one table per paged leaf; the executor asserts
  the leaf bindings match before wiring.

## Related docs

- [Prefix cache](kv-prefix-cache.md)
- [Sliding-window KV](kv-sliding-window.md)
- [KV step metadata and input wiring](kv-wiring.md)
- [KV admission, growth and preemption](kv-scheduling.md)
- [KV tiers, storage formats and sparse offload](kv-tiers.md)
- [Jenga KV principles](jenga-kv-principles.md)
- [Recurrent state pools and checkpoints](recurrent-state.md)
- [dKV external KV cache tier](dkv.md)
- [Prefill/decode disaggregation](disaggregation.md)
- [Pipeline parallelism](pipeline-parallelism.md)
- [Batching model and terminology](batching.md)
- [Scheduling](scheduling.md)
- [Speculative decoding](speculative-decoding.md)
- [Overlap scheduling](overlap-scheduling.md)
- [GPU memory](gpu-memory.md)
