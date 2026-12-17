# Jenga KV principles (non-negotiable)

> **Agents and reviewers: read this before touching KV memory in `max/mach/`.**
> These are design constraints, not defaults. A change that breaks one is
> wrong even if it compiles, passes tests, and makes the target model work.
> Do not work around them. If a model does not fit them, stop and ask a
> human; do not add a special case.

Mechanics are in [KV cache](kv-cache.md). This page is only the rules.

## One arena, every cache state a leaf

- Each device has **one** `uint8` arena, cut into equal huge pages and sized
  once from `--device-memory-utilization`. Every byte of per-request cache
  state on the GPU comes from it.
- Every kind of cache state is a **leaf** of that arena: K/V, MLA latents,
  indexer K, draft KV, quantization scales, recurrent conv and state, spec
  shadows and rings. A new kind of state is a new leaf, never a buffer
  beside one.
- All huge pages are fungible: any page can be retyped to any leaf once
  nothing in it is live. No leaf owns a reserve, region, or fixed share.
- Leaves whose geometry is **coupled** are allocated, published, evicted and
  offloaded together. A recurrent model's conv and state leaves are one
  coupled pair, so neither is resized or evicted on its own.
- The arena holds a **null region** (huge page 0). No leaf occupies it, and
  it is the write sink every out-of-window or padded row lands in. It is
  never read back as content.
- Recurrent state lives in the arena **as a leaf**. There is no separate
  state-slot allocator and no separate device buffer: the recurrent leaves
  draw from the same arena as the KV leaves.
- Generic code (dKV, P/D disaggregation, prefix hits, eviction, boot checks)
  iterates leaves. State outside the arena is invisible to all of it.

## Do not

- **Do not add a separate GPU buffer for cache state.** Not for quantization
  scales, not for per-page metadata, not for a "small" sidecar. Scales are
  part of their leaf's page layout or their own leaf.
- **Do not give a leaf a reserve, a dedicated region, or a sizing flag.**
- **Do not refuse dKV or disaggregation to cover state kept outside the
  arena.** The refusal is the symptom; the sidecar is the bug.
- **Do not work around a large LCM.** See below.

Nothing else lives in the arena: buffers that are not cache state, such as
the vision inject and indexer scratch inputs, are allocated beside it (see
[Buffers outside the arena](kv-cache.md#buffers-outside-the-arena)).

## Host cost: no pool-sized work per step

The engine thread runs the pool between forwards, so its host time adds
straight to every step. A pool can have hundreds of thousands of huge pages,
and thousands of small pages per huge page.

- **Work in a step is bounded by the step, never by the pool.** Admission,
  growth, release, eviction, compaction, tier and peer bookkeeping, and
  metrics cost O(what this step touches): the rows scheduled, the pages they
  take or release, and the leaves. They never cost O(huge pages), O(small
  pages), or O(all requests' slots).
- **Keep counts and indexes incrementally.** When a decision needs a
  pool-wide fact (the emptiest huge page of a leaf, the pristine or evictable
  total, who holds a page), maintain it where the state changes, as the
  pool's per-leaf usage sums already are. Don't recompute it by a scan.
  Check every such index against a scan in `pool/invariants.rs`.
- **A search that failed doesn't run again until something it depends on
  changes.** A full, stuck pool must cost O(1) per step, not one sweep per
  refused admission.
- **A rare path still counts.** "Only when the cache is full" is the steady
  state of a saturated server, which is exactly when the step time matters.
- **Say the cost in the doc comment** (`O(...)` per call, and per step when it
  repeats), and measure new per-step pool work at production pool sizes, the
  largest plans in `benches/pool_shapes.rs` and `benches/pool_host_cost.rs`,
  before it lands.
- Scans of the whole pool belong in boot checks, invariant checks, tests, and
  explicitly rare operations (reset, shutdown), never on the per-step path.

## Every serving path, every time

A pool change is reviewed against every path that reads, writes, or moves the
same pages, not only the model it was written for. For each path below, reason
through when a page is published, read, written, pinned, released, and reused,
which stream does it, and what fences order it. Write the conclusion in the PR
(path → why it is safe, with file:line evidence), and add a device-model test
for any interleaving you had to fix.

- **Overlap scheduler**: a forward is still in flight while the next step
  plans; page moves, frees, and lookup-table rebuilds must not reach pages it
  reads or writes.
- **DP**: each replica owns a pool, but prefix pages are offered across
  replicas.
- **Cross-replica P2P copies**: peer copies run on a side stream; source and
  destination stay pinned (`PEER_READ`, `PEER_PENDING`) until the fence.
- **TP, DCP, PCP**: every rank, or every context shard, must see the same page
  placement and the same ops in the same step.
- **PP**: stages must agree on page ids and plans; a change made on one
  stage's engine alone desynchronizes them.
- **dKV and the tiered connector**: saves, loads, offload, settle, and
  write-back read and write pages off the compute stream; a page in flight
  must not be evicted, moved, retyped, or offered.
- **Disaggregated inference**: import landing pages are written off-stream,
  and exports hand pages to a reader; neither may overlap a page another path
  reuses.
- **Recurrent models**: live, successor, and rung pages are held from
  recurrent state outside the request's slots, and live pages are rewritten
  every forward.
- **Sliding window**: pages slide out mid-request, windows may be left
  unwritten, and anchor windows stay cached.
- **CUDA graph capture and replay**: a captured graph replays fixed buffer
  addresses and shapes; the lookup tables and inputs it reads must be
  rewritten in place before replay, and capture warmup must not claim or move
  live pages.
- **Spec decode, images, and sparse offload**: verify rings, shared embedding
  pages, and mirrored pages.

A path that cannot be made safe disables the feature on that path, with the
reason in code. It never ships a known race "for now."

## When the LCM blows up

The huge page is `H = lcm(d_l)` over the leaf page sizes (an embedding leaf
never pushes it up: its page is a divisor of the huge page the other leaves
set). When leaf pages share few factors, `H` gets large, the pool is a few
huge pages, and a retype evicts a lot of cache. The fix is **Jenga page
padding**, which shrinks `H` while keeping every leaf in the arena. The
planner side has **landed**: a leaf whose kernels take the page stride as a
runtime `page_stride` input declares a `stride_alignment` (a multiple of 16
bytes), and the planner pads such a leaf's pages a few percent each onto a
divisor of a searched, smaller huge page.
A model whose group declares an alignment that is not a whole number of its
rows (V4.1's index and compressor-state leaves) plans its servable geometry
at the declared cap, as does a pipeline artifact whose `kv_cache` record
carries one; every other model keeps the operator opt-in
(`--kv-jenga-max-padding-fraction`, see [KV cache](kv-cache.md#page-padding)),
and recurrent leaves are still packed.

- Do not pad, round, cap, split, or special-case anything locally: padding is
  the planner's, driven by the leaf's `stride_alignment`.
- A leaf with raw page bytes that import a large prime and no
  `stride_alignment` still refuses or tiles coarse — let the boot checks
  report it; they name `H` and the leaf that pushed it up.
- Raise the model with a human as a padding use case, and declare the
  alignment on the group.
- A new paged kernel path declares `stride_alignment` only once it takes the
  `page_stride` input and a forced-stride test proves it.
