# KV tiers, storage formats and sparse offload

This page is the reference for the ways KV leaves leave the device's
default shape: the external tier seam that saves committed pages to dKV
or the host/disk tier and loads them back, and the storage formats and
host mirror that change what a leaf holds. Read it when you change the
tier backend, the page identity the tier keys on, the KV storage dtype,
or the sparse offload path.

## Tier seam and page identity

The cache routes the external tier through one trait, `engine_kv::TierBackend`
(`lookup`, `start_load`, `start_save`, `poll`, and a defaulted
`flush_saves(replica)` and `take_doomed`, plus hinted variants that carry the
request's dKV cache hint). With no external tier the slot holds `None` and every
hook is skipped. Two real backends sit behind the seam: **dKV**
(`engine-dkv` crate, `LeafTier`), which offloads committed pages to a
co-located dKV store, one connector per leaf, and reloads them on a prefix
hit, and the in-process host/disk tier below. The pool owns the policy: it
plans loads and saves, runs the cordon, deadline, orphan and rollback state
machine, and decides what is worth a load. The backend only moves bytes. For
the dKV backend itself (control plane, data plane, claim, cordon, publish and
offload lifecycle, tensor-parallel sharding, failure handling) see [dKV
external KV cache tier](dkv.md).

dKV is double-gated: it compiles only under the `dkv` cargo feature and
activates only when the driver is given `--dkv-endpoint` (with prefix caching
on). Absent either, the cache holds no tier and the engine runs the normal
local path.

A second backend serves the same seam in process: the **host/disk tier**
(`engine-host-tier` crate, `HostTierStore` under the same `LeafTier`),
activated by `--host-offload-max-gb` (with prefix caching on, and never
beside `--dkv-endpoint`: one tier serves a cache). It stages committed pages
in pinned host memory the engine owns and a disk last level, and reloads them
on a prefix hit — a hybrid's recurrent state included, every rung as it
publishes. dKV holds rungs only under `--dkv-recurrent-state`, and then not a
generated rung a deeper one of the same request supersedes: the pool asks the
backend which rungs it takes (`TierBackend::rung_saves`) and plans only those.
No tier gets an exact-end tail's pages: their key hangs off the tail slot,
which no lookup asks for, so save-before-evict skips them. The disk
level is on unless `--disk-offload-max-gb 0` turns it
off; its cap is twice the device page pool when the flag is unset, and
`--disk-offload-dir` names its directory (unset: one under the system temp
dir). Unlike dKV the tier is not best effort: a requested tier that cannot
come up fails the boot, and so does a host budget above the memory this
process may still allocate or a disk cap above the free space at its
directory. A prefix cache reset clears its host and disk levels too. Both
boots serve it: the registry boot attaches it in `Engine::initialize`, a
pipeline artifact's boot in `Engine::from_parts`, each once the arena is
allocated. Under pipeline parallelism each stage brings one up over its own
arena and the coordinator drives it through the stages (see
[pipeline parallelism](pipeline-parallelism.md#in-process-hostdisk-tier)).

Neither backend ever holds a request-private window (`private_pages`,
DeepSeek V4.1's `swa`). A hit rebuilds that window by replaying below itself,
so a page written for one request's suffix must never serve another. The pool
spec refuses a leaf that is both private and cacheable, so the pool never
publishes, saves, asks for or loads its pages, on either boot. The host tier
reserves no host rows for it either.

A released request's recency touch refreshes every block it held in every
leaf, thousands of refreshes for a long context, so the engine thread only
queues it. A worker thread applies it one leaf at a time and lets any other
caller take the connector between leaves, so a lookup or save waits behind at
most one leaf's refreshes. It never stops partway through a leaf, because a
full-attention leaf refreshes its tail first and an eviction in between would
take the head. A touch that finds the queue full is dropped and counted
(`HostTierStore::touch_skipped_queue_full`, with a warning at most every ten
seconds), which only lets its blocks age out sooner.

`MODULAR_ONLY_USE_KV_CONNECTOR_LAST_LEVEL_CACHE` (the variable MAX Serve reads
for the same mode) turns the device prefix cache off as a hit source: pages
are still saved to the attached tier, but a device-resident page never
counts as a hit, so every prefix hit — a hybrid's rungs included — is served
through the tier, bytes and all. With a disk level the host tier then reads
every hit from disk, as MAX Serve's connector does. The smoke harness sets it
for every KV-connector variant, so a variant served by either engine
exercises the tier the same way. Without a tier attached, no hit is ever
served.

A second seam, `engine_kv::LeafTransfer`, carries prefill/decode
disaggregation: request-addressed hand-off of one request's paged leaves between
engines. An exporter pins the request's pages under a lease; an importer admits
the request without a prefix hit, lands the transfer into its own pages and
commits them. See [Prefill/decode disaggregation](disaggregation.md).

Both seams share one release rule. Every site that frees a request's pages
(`release`, `preempt`) detaches once into a `KvLease` and hands a clone to every
holder that needs it: the overlap deferral, dKV while an offload reads them,
and the transfer connector while a reader may still touch them. The pages
return when the last clone drops, so no holder needs to know about the others.

A page is committed to its owner at admission but published to the shared index
only after its bytes land. The store is content-addressed by page hash, so two
requests offloading the same prefix write the same key idempotently.

Page identity (`page-hash`) is the content key for the prefix cache and any
tier. It is the chained aHash block hash MAX and the router already key on,
computed through the shared `block-hash` crate so there is one implementation
of the algorithm in the tree.

mach hashed its pages with BLAKE3 until DISTINF-607. Nothing chose BLAKE3 for a
fleet property, and having it meant a mach fleet behind cache-affinity routing
got a 0% hit rate: the dKV/NATS prefix index held BLAKE3 keys while the router
looked up aHash keys, and both are `u64`, so nothing errored; affinity just
silently collapsed to load and latency.

Reproducing the router's key means reproducing its serialization, which brings
three properties with it:

- Tokens serialize as little-endian `int32`, so a token's top 32 bits are
  dropped. No real vocabulary reaches 2^31.
- Keys agree with MAX at a page size aHash hashes whole: a multiple of four
  tokens (128, the default, included), or at most four, where the block is
  under 16 bytes and both implementations take the same small-input path.
  Anywhere else `block_size % 4` tokens of every page never reach the hasher,
  so two pages differing only there share a key. That is a collision class
  rather than a rounding difference, and it costs correctness and not just
  affinity: the index maps the shared key to one page and a later claim hands
  its KV to the other prefix. `Config::validate_for_model` therefore refuses
  such a size outright when prefix caching is on, alongside the other
  prefix-caching refusals, and `page_hash::hash_pages` yields nothing for one.
  No registry entry is affected, so the refusal costs nothing today.
- A media page folds its content key in by substitution at the item's
  placeholder slot (see
  [Media-aware page hashing](kv-prefix-cache.md#media-aware-page-hashing)).

`PageKey` stays 128-bit while the scheme is 64-bit: keys zero-extend losslessly
and truncate back for dKV's `u64` block key. A widened scheme (context-keyed,
meaningful cross-process) would need that width, and is gated on the dKV
key-scheme decision.

BLAKE3 remapped a hash of 0 to 1 so it stayed distinguishable from
`PageKey::UNCOMMITTED`. aHash cannot, without forking the key from MAX's, so
the pool declines to publish that one key and the page re-prefills. The load
side declines it too, so both directions read the same way.

A second scheme cannot be offered as a runtime choice yet. The block key is
`(tp_shard_id, leaf, seq_hash)` with nothing naming the algorithm, so two
engines on different schemes reading one store would read one keyspace under
two schemes, and a reader would get another prefix's KV bytes: wrong output,
not a miss. The dKV `kv_config_hash` therefore folds `block_hash::AHASH_ID`
into the layout digest it presents at handshake, together with the leaf
geometry (see [dKV](dkv.md#kv_config_hash-v5)). `kv_config_hash` is deliberately
not part of dKV's store key (`dkv-server/src/store/facade.rs`, CLIN-1474): the
store records the hash it was built with, and a handshake presenting a
different one purges and rebuilds it instead of reattaching. So the first
engine with a new hash to reach a node purges that node's older blocks; the
two schemes never read one store. Operators need no manual step; the cost is a
cold external tier per node at the upgrade. What is still missing is the router
learning which scheme an engine runs. Hence one scheme and no selector; the
seam is `page-hash` itself.

## Quantized KV

A group may store KV as `float16` or `float8_e4m3fn` instead of `bfloat16`.
`float16` (IEEE half) is the same 2 bytes per element as bf16, so leaf page
bytes are unchanged; fp8 halves them. The pool is dtype-agnostic: the storage
format is only the group's `dtype` (which sizes `d_l`, and so `H`), plus the
attention kernel. Selected by `--kv-cache-dtype float16` /
`--kv-cache-dtype float8_e4m3fn` on the engine, which must match the MEF
compiled with the same `gen_mef --kv-cache-dtype` (MAX's
`KVCacheConfig.kv_cache_format`).

This is MAX's **native pure-fp8** path for standard MHA/SWA (NVIDIA SM100): Q,
K, V all fp8, tensorwise scale = 1, bf16 output, with no per-page scale sidecar
(that path exists only for MLA). It changes attention *compute*, not just
storage, so it is an accuracy bet gated by eval, and is off by default.

### Packed NVFP4 KV

`--kv-cache-dtype float4_e2m1fn` stores a group as packed NVFP4: `uint8` bytes
holding two E2M1 elements each (half the head width), with one `float8_e4m3fn`
scale per 16 elements. It must match `gen_mef --kv-cache-dtype float4_e2m1fn`
(MAX's `kv_cache_format`). Only a group whose quantization is
`KvQuant::Fp4` packs; MiniMax-M3.1's sparse and indexer groups do, and
MAX keeps the drafter's cache bf16.

The scales are a group of their own: `ModelParams::pack_kv_cache_fp4` inserts
one `KvQuant::Scales` group per packed group after the model's last
record-bearing group and ahead of any appended drafter group, and the values
group's record gains three inputs (`kv_scales`, `scales_page_stride`,
`scales_lookup_table`) between `page_stride` and the dispatch record. Each
scales group is a leaf of the pool with its own page table. At 128-token pages
one M3.1 layer-page costs 73,728 bytes (65,536 values and 8,192 scales) against
131,072 in fp8, and the indexer 9,216 against 32,768 in bf16: a decoder replica
held 1.77 times the tokens in the same pool, and a prefill stage twice the
pages.

## Sparse offload

Hybrid HiSparse lets a long decoding request release the device copy of an
older latent page once the page has a pinned host copy (`--hisparse-host-gb`).
Attention reads the rows its indexer picks from such pages through a hot
buffer the request leases on the device. The
pool carries the bookkeeping, boot registers the mirror and binds it as a graph
input, and the adapter copies each completed page into it on a side stream.

- Only a pipeline artifact serves sparse offload: its
  `KVPoolLeaf.sparse_offload` marks the leaf (`max export
  --hisparse-offload`), and boot carries it to `KvStorage::Full`'s
  `sparse_offload`. No registry entry sets it, and a registry boot refuses
  `--hisparse-host-gb`. Only a full-attention paged group can carry it: the
  flag lives in `KvStorage::Full`, a compressed group is refused
  (`KVCacheConfigError::SparseOffloadCompressed`), an artifact's window leaf
  is refused the same way, and a spec with two such leaves is refused.
- `Engine::configure_sparse(host, hot_pages, lease_min_pages)` installs
  the mirror: a free list of the host page ids in `host`, the hot region's
  page count the step tables size themselves from, and the number of held
  sparse pages a request needs before it may lease a region. Boot sets the
  last to twice `hot_pages + 1` and gives each replica its own range of the
  ids. Without a mirror every sparse path is a no-op.
- A request on a plan with a sparse leaf holds a host table (`SparseState`),
  one entry per logical page, `-1` until it has a copy.
- When a page of the sparse leaf is complete, `commit` gives it a host page and
  queues a `MirrorJob`; the source page is pinned (`TierBits::MIRRORING`)
  until `mirror_done` reports the copy, so it is never evicted or retyped in
  flight. `mirror_done(ok = false)` returns the host page to the free list. A
  request whose host pages run out just stops mirroring. Mirroring follows
  computation, not publication, so a prefix hit's pages mirror on the first
  commit after admission even though they sit below `commit_lo`.
- The adapter drains `take_mirror_jobs` on the tier poll's cadence, one copy
  per job from the first device of the request's replica (the latent is
  replicated across TP) into `host_addr + host_page * data_bytes`. Copies run
  on the same side copy engine as the cross-replica peer copies, and their
  fences are polled without blocking; a failed fence calls `mirror_done` with
  `ok = false`. A mirrored page's forward has already retired and the page is
  pinned, so no compute-stream gate is needed for correctness. Shutdown drops
  the engine (which drains its streams) before the host region goes away.
- `Engine::lease_sparse_hot_regions()` leases `hot_pages + 1` pages of the
  same leaf, through the grow allocator, to every decoding request that holds
  at least `lease_min_pages`; the state page is last and zeroed before its
  first forward. It runs before pressure, so a lease may evict cached prefix
  pages but never fails for want of a deficit. `UnifiedKvCache` exposes it per
  replica and `construct_batch()` calls it for every replica ahead of the
  step's grow loop, so a lease never competes with the step's own growth. The
  hot region is the request's own reference, enumerated beside its slots, and
  it joins the release lease on finish, cancel, error or preemption, so a
  forward still writing its rows and its state page keeps it until the lease
  drops.
- `Engine::reclaim_sparse(deficit)` gives up cold device pages from requests
  that already hold a hot region, most releasable pages first and oldest page
  first. A request releases a contiguous mirrored prefix but always keeps its
  last two pages resident, because a verify step can straddle a page boundary.
  Released slots become `LittleId::NULL`, `slots.lo` moves past them, and a
  published page stays cached `Demoted`. A page a stamped but unretired forward
  still reads is deferred (`deferred_pages`) until that forward retires, so the
  return splits into `freed_now` and `freed_at_retire`.
- The scheduler reaches that through
  `UnifiedKvCache::reclaim_sparse(replica, deficit)`. When a row's grow comes
  up short, `unified_handle_oom` asks its replica's pool for the deficit
  before it picks a preemption victim. Pages
  that came back now make it retry the growth, with no victim taken. Pages a
  launched forward still reads hold the row out of that step instead
  (`max.cache.kv_holds{outcome="sparse_retire"}`), exactly as an outstanding
  release lease does, because the next retirement returns them. Only when
  nothing is releasable does the youngest-victim rule run, so a plan without
  a sparse leaf, or one whose requests are all below `lease_min_pages`,
  preempts as it always did.
- `MACH_HISPARSE_FORCE_RELEASE=1`, read once at scheduler construction, calls
  `reclaim_sparse(replica, u32::MAX)` after every step's lease, so every
  releasable page leaves the device with no memory pressure at all. Smoke
  tests use it to exercise the hot-buffer path; it only releases.
- Per replica, `max.kv.hisparse_host_pages_in_use`,
  `max.kv.hisparse_mirrored_pages` and `max.kv.hisparse_hot_regions` are
  sampled with the KV occupancy gauges each constructed batch, and
  `max.kv.hisparse_reclaim_calls` / `max.kv.hisparse_released_pages` are the
  reclaims and the pages they took off the device, and
  `max.kv.hisparse_mirror_bytes` counts the bytes those copies landed, all
  exported as deltas at that same point (a page counts once, whichever path
  releases it: a reclaim that outlives a launched forward gives its pages up
  then, and they leave the device at that retirement, so they are in
  `released_pages` too; a failed copy counts no bytes). A plan without a
  sparse leaf leaves all six at zero.
- Finish, cancel, error and preemption free the request's host pages; its hot
  region goes to the release lease with the rest of its pages. A copy already
  handed to the adapter completes into nothing: its `mirror_done` returns the
  host page.
- The step tables carry the host table as `sparse.host` (`host_width ==
  lut_width`) next to the lookup tables, and the hot region as `sparse.hot`
  (`hot_width == hot_pages + 1`, state page last). `PlannedInputSet` stages
  both per device into the graph's `hisparse_host_table` and
  `hisparse_hot_table` inputs, in the lookup tables' row order. A row stays
  zero until its request has released a page (`released_through > 0`), so the
  resolve kernel skips a request that has only leased a hot region.
- Boot cuts `--hisparse-host-gb` into whole pages of the sparse leaf's
  `data_bytes`, gives each DP replica an equal share of them as its own range
  of host page ids (`configure_sparse(base..base + share, ..)`), so two
  replicas never copy into one host page, and binds the one CPU
  `hisparse_host_mirror` input once. `engine_rt::hisparse::HiSparseMirror`
  does this, and installs the mirror again on every pool that sizing builds
  afterwards. A registry MEF whose sidecar records the `hisparse_*` sizes
  `gen_mef --hisparse` writes is refused.
- On the artifact path the decoder's inputs carry a `hisparse` group (its
  `host_table`, `hot_table` and `host_mirror`), and `hot_pages` is the hot
  table's static width less the state page. Boot refuses a sparse leaf
  without `--hisparse-host-gb`, the flag without a sparse leaf, tables
  without a sparse leaf or the reverse, DCP, and a packed NVFP4 latent. The
  pinned mirror counts as a host claim in the sizing ledger.

## Related docs

- [KV cache](kv-cache.md) — the pool whose pages the tiers hold.
- [dKV](dkv.md) — the external tier the store key identifies.
- [Prefix cache](kv-prefix-cache.md) — the media-aware page hashing.
- [Prefill/decode disaggregation](disaggregation.md) — the export and import
  legs.
- [Instrumentation](instrumentation.md) — the gauges that report tier traffic.
