# Jenga KV cache for mach (design)

Changelog: Rev 3.4: the null region is huge page 0 and every leaf views the
arena from byte 0, as MAX does (3.4, 3.5, Appendix C). Rev 3.3: implemented in
PR 2; Appendix C records where the implementation deviates (2026-10-14). Rev
3.2: applied final approval review (2026-10-14); APPROVED. Rev 3.1: applied
approval review (2026-10-13). Rev 3: applied independent review + owner answers
(2026-10-13). Rev 2: applied owner review decisions (2026-10-13).

Status: Implemented in PR 2 (#103851)
Branch: `bez/mach-jenga-kv` at `9ead153d9b7` (origin/main, 2026-10-13).
Scope: a stack of three PRs (PR 1a, PR 1b, PR 2; section 9). The text below
is the design as approved; where PR 2 differs, Appendix C says how. The
reference documentation of the result is `max/mach/docs/kv-cache.md`.

The intrusive-list allocator (#104908) later replaced the value-ranked
eviction indexes, best-fit placement and eager descendant sweep of 3.6 and 3.9;
Appendix C, [Intrusive-list allocator](#intrusive-list-allocator-104908),
records how. The [KV cache reference](../kv-cache.md#eviction) describes
current behavior.

Qwen3.8-Flash-Next's PLE windows later became recurrent leaves, `ple/conv` and
`ple/token` (#104138), which removed the slot-indexed workspace of 3.18: its
slot allocator, padding slot, zero op and `workspace_slot_idx`. The arena now
holds only the pool.

All "today" claims cite `path:line` in the repo at that commit. Paths are
repo-relative. Where a claim summarizes a doc rather than code, the doc is
cited.

## Contents

- [0. Summary](#0-summary)
- [1. Background: how mach does KV today](#1-background-how-mach-does-kv-today)
- [2. Goals and non-goals](#2-goals-and-non-goals)
- [3. Architecture](#3-architecture)
- [4. dKV integration](#4-dkv-integration)
- [5. Checkpointing and offloading](#5-checkpointing-and-offloading)
- [6. Per-model mapping](#6-per-model-mapping)
- [7. Deletion list and migration](#7-deletion-list-and-migration)
- [8. Testing plan](#8-testing-plan)
- [9. PR plan, risks, resolved decisions](#9-pr-plan-risks-resolved-decisions)
- [Appendix A. Reference designs](#appendix-a-reference-designs)
- [Appendix B. Review disposition](#appendix-b-review-disposition)
- [Appendix C. Implementation notes](#appendix-c-implementation-notes)

## 0. Summary

Mach today splits device memory into separately sized regions: one paged
pool per *allocation class* (full attention, sliding window, draft), plus a
recurrent live-state pool, a recurrent checkpoint pool, and several flat
"taxes" (spec ring, MTP and DSpark shadows, indexer scratch, vision inject).
The split is fixed at boot by `ClassGeometry` and `KvPoolPlan` (and, for
pipeline parallelism, by a separate coordinator-side `PagePool` and
`PrefixCache`), steered by about a dozen flags. A class that runs short
cannot borrow from another.

This design replaces all of it with **one Jenga pool per device (per DP
replica)**:

- One `uint8` **arena** per device. It is cut into **huge pages**; each huge
  page is typed to one **leaf** at a time and carved into that leaf's
  **little pages**. Any huge page can move to any leaf once it holds nothing
  live. Every KV group, every recurrent conv/state pool, every spec draft
  group, and every per-request spec shadow or ring (a `Scratch` leaf, 3.7,
  3.16) is a leaf.
- Kernels see each leaf as an ordinary paged tensor: a zero-copy view of the
  arena with the leaf's own page shape. Every leaf view is **packed** (page
  stride equals the leaf's page bytes), so the `page_stride` runtime input that
  every MEF declares stays pinned to `-1`, exactly as today
  (`max/mach/crates/engine-rt/src/persistent_input_map.rs:109`). Recurrent
  leaves are addressed by the pooled row-id tables mach already wires
  (`persistent_input_map.rs:1714-1751`). **No MEF change in this PR** (PR 2).
  This PR is PR 2 of a 3-PR stack: prerequisites PR 1a (Qwen family) and PR 1b
  (Kimi K3) (9.0) change graphs and MEFs first. They migrate Qwen3.8-Flash-Next
  and Kimi K3 from the per-layer recurrent ABI to the pooled one, and move the
  speculative-decoding shadows from batch-indexed inputs to row-id-indexed
  inputs (the Qwen3.8 spec ring is already row-addressed), all against today's
  manager. After them, no per-layer ABI remains, and all recurrent live state,
  spec shadows and the spec ring are fungible leaves. The only workspace left is
  what cannot be paged (3.18); the only slot-indexed input left is Flash-Next's
  PLE.
- **Geometry is exact by default.** The huge page is the LCM of the leaves' page
  bytes. Padded geometry (`--kv-jenga-max-padding-fraction`, MAX's search) is
  opt-in for paged leaves; see [KV cache](../kv-cache.md#page-padding).
- Memory policy is per **leaf kind** (full, window, recurrent, scratch),
  prefix reuse is a fixed point of per-kind hit rules across leaves, and
  eviction is global, value-ranked, chain-aware, and request-aware.
- Recurrent checkpoints become ordinary cached little pages in the recurrent
  leaves: they compete for memory with KV on value, can be offloaded to dKV,
  and need no separate slot count. Preemption stays recompute-only: pages
  are committed to the prefix cache and released, and resume is a normal
  admission with a prefix hit (5.4).
- dKV sees one connector per leaf, with the leaf's page as its block. The
  dKV server already plans a Jenga page geometry per group
  (`dkv/dkv-server/src/store/geometry.rs:6-17`), so no server code change,
  but its packing granularity grows to the huge page (4.3).
- One memory knob remains: `--device-memory-utilization`. Every per-type
  split, seat price, checkpoint count, windowed reserve flag, and the
  backpressure, watermark and decode-reserve flags (folded into
  demand-based admission) are deleted, as are `--max-num-sequences`,
  `--disagg-export-page-cap`, `KVRetention` priority and TTL, and the
  pipeline coordinator's own page pool and prefix cache. The permanent
  concurrency invariant is: seated requests <= `--max-batch-size` (3.12).
- There is no new crate. All new code lives in `max/mach/crates/engine-kv`,
  whose contents are rewritten. The pure, sans-IO, GPU-free bookkeeping is a
  module tree (`engine-kv/src/pool/`) with no FFI, `engine-core` or Tokio
  imports, so its allocator, prefix and eviction logic is tested with fast
  unit and property tests (`cargo test -p engine-kv --no-default-features`,
  3.1). The rest of `engine-kv` is a thin device adapter over it. "Jenga" is
  an implementation detail: no crate or directory carries the name.

## 1. Background: how mach does KV today

### 1.1 Components and ownership

| Component                                | What it owns                                                                                                                                                                                                                                                                                                                                                     | Where                                                                                                                                                                                                                    |
|------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `KVPageTable`                            | One allocation class: free list or eviction list, refcounts, prefix index `(replica, PageKey) -> page`, reservations, retention                                                                                                                                                                                                                                  | `max/mach/crates/engine-kv/src/page_table.rs:154` (fields `:154-347`)                                                                                                                                                    |
| `PageDirectory`                          | One `KVPageTable` per class; atomic multi-class claim, joint-min prefix hit, window-tail restore                                                                                                                                                                                                                                                                 | `max/mach/crates/engine-kv/src/directory.rs:53`                                                                                                                                                                          |
| `KVCacheManager`                         | Directory behind one mutex, side tables, `kv_blocks` tensors per group per device, dKV and transfer connector slots                                                                                                                                                                                                                                              | `max/mach/crates/engine-kv/src/cache_manager.rs:61`, `ManagerState` `:109`, `SideTables` `:116`                                                                                                                          |
| `EvictionList`                           | 102 buckets (uncommitted + priorities 0..100), LRU within bucket, lazy TTL heap                                                                                                                                                                                                                                                                                  | `max/mach/crates/engine-kv/src/evict.rs:29-49`                                                                                                                                                                           |
| `StatePoolManager`                       | Recurrent conv/state device buffers, checkpoint buffers, spec ring                                                                                                                                                                                                                                                                                               | `max/mach/crates/engine-kv/src/state_pool.rs:64`                                                                                                                                                                         |
| `StateSlotTable`                         | Host slot allocator for live recurrent state (scheduler-owned)                                                                                                                                                                                                                                                                                                   | `max/mach/crates/engine-core/src/state_slots.rs:45`                                                                                                                                                                      |
| `StateCheckpointTable`                   | Host checkpoint slots: shadows, parked entries, ladder, eviction                                                                                                                                                                                                                                                                                                 | `max/mach/crates/engine-core/src/state_checkpoints.rs:139`                                                                                                                                                               |
| `KvlessCache`                            | Zero-page cache for diffusion                                                                                                                                                                                                                                                                                                                                    | `max/mach/crates/engine-kv/src/kvless.rs:41`                                                                                                                                                                             |
| `ClassGeometry`                          | Per-class pages per seat, windowed-first split, pool split                                                                                                                                                                                                                                                                                                       | `max/mach/crates/engine-core/src/kv_geometry.rs:98`                                                                                                                                                                      |
| `KvPoolPlan`                             | Device budget minus every reserve and flat tax                                                                                                                                                                                                                                                                                                                   | `max/mach/crates/engine-core/src/kv_sizing.rs:51`                                                                                                                                                                        |
| Leases                                   | `PageLease`, `SharedPageLease`, `PrefixAdmissionLease`                                                                                                                                                                                                                                                                                                           | `max/mach/crates/engine-kv/src/lease.rs:37,70,101`                                                                                                                                                                       |
| dKV seam                                 | `KVConnectorScheduler`, `KVConnectorWorker`, `KVConnector`                                                                                                                                                                                                                                                                                                       | `max/mach/crates/engine-kv/src/connector.rs:69,214,305`                                                                                                                                                                  |
| Disagg seam                              | `KvTransferConnector`                                                                                                                                                                                                                                                                                                                                            | `max/mach/crates/engine-kv/src/transfer.rs:88`                                                                                                                                                                           |
| DP routing                               | `ReplicaRoutedConnector`                                                                                                                                                                                                                                                                                                                                         | `max/mach/crates/engine-kv/src/replica_connector.rs:31`                                                                                                                                                                  |
| Kernel dispatch math                     | split-K / MLA partition counts; `build_per_group_metadata` (`:33`) also reads `engine_core::{Config, ModelParams}` and `kv_cache_configs`                                                                                                                                                                                                                        | `max/mach/crates/engine-kv/src/dispatch.rs:33,115,159`                                                                                                                                                                   |
| PP `PagePool`                            | Coordinator-side per-class free lists of page ids for the stages' KV pools; takes pages and evicts cached ones                                                                                                                                                                                                                                                   | `max/mach/crates/engine-driver/src/pipeline.rs:197-261`                                                                                                                                                                  |
| PP `PrefixCache`                         | Coordinator LRU of finished prompts' pages, keyed by the page hash chain; full-attention classes only ("a sliding-window ring rewrites its slots")                                                                                                                                                                                                               | `max/mach/crates/engine-driver/src/pipeline/prefix_cache.rs:1-27`                                                                                                                                                        |
| PP `StageKvTier`, stage export, leases   | Per-stage dKV restore/store tier, per-stage disagg export (`engine_kv::{ExportSnapshot, GroupPages, KVLayout, KvTransferConnector}`; entry points `export.rs:242,714`), coordinator leases (`Coordinator` at `engine-pp/src/coordinator.rs:93`)                                                                                                                  | `pipeline/kv_tier.rs:37`, `pipeline/export.rs:23`, `engine-pp/src/coordinator.rs:27,79`                                                                                                                                  |
| PP stage-side KV                         | Every stage builds a real `engine_kv::KVCacheManager::with_class_pages`, calls `allocate` and hands it to the stage runner as `Box<dyn KVCache>`; the runner reads `null_page_for`, `total_pages_for` and `effective_lut_width_for_class`                                                                                                                        | `pipeline/startup.rs:546-560,612-623`, `engine-rt/src/pipeline_stage_runner.rs:420-452`                                                                                                                                  |
| PP class-keyed wire, manifest and config | `pipeline.proto` (`cache_class` `:156`, `class_pages` `:134,146`, tables "by cache class" `:58,76,82`); the stage manifest and capacity negotiation; `PipelineContract.group_classes` and `PIPELINE_SCHEMA_VERSION` (currently 2); `WorkerConfig.class_pages` and `PipelineServingConfig.{class_pages,class_windows}`; the export `(class, page)` overlap checks | `max/mach/crates/engine-proto/proto/modular/mach/v1/pipeline.proto`, `engine-pp/src/manifest.rs:37,63-100,238-249`, `engine-disagg/src/pipeline.rs`, `engine-driver/src/pipeline.rs:34-63`, `pipeline/export.rs:646-676` |

`engine-kv` depends on `rust_kv/kv-core` only for `prefix_hit`
(`max/mach/crates/engine-kv/src/lib.rs:41`), which also hosts an unused (by
mach) Jenga block pool (`rust_kv/kv-core/src/pool/block_pool.rs:137`).

### 1.2 Allocation classes and geometry

- A model declares `ModelParams::kv_cache_configs`: one `KVCacheConfig` per KV
  group with `alloc_class`, `sliding_window`, arity, layers, heads, head_dim,
  dtype and dispatch schema
  (`max/mach/crates/engine-core/src/config.rs:158-230`, defaults `:417-430`).
- Groups map N:1 onto classes. Groups in one class share page IDs; each
  class is its own page-ID space, free list and prefix index
  (`max/mach/docs/kv-cache.md:44-52`).
- Each group gets `_kv_blocks_{g}` per device shaped
  `[class_pages + 1, arity, layers, page_size, heads/tp, head_dim]`; row
  `class_pages` is the null page and LUT padding sentinel
  (`max/mach/crates/engine-kv/src/cache_manager.rs:2406-2443`, the shape comment
  at `:2437`; `max/mach/docs/kv-cache.md:152-171`).
- A class with any full-attention group is full; otherwise it takes the widest
  window of its groups
  (`max/mach/crates/engine-core/src/kv_geometry.rs:144-152`).

### 1.3 Recurrent state is a third cache kind

- Hybrid models (Qwen3.8 GDN, Kimi K3 KDA) hold one fixed-size slot per request
  in separate device buffers
  (`max/mach/crates/engine-kv/src/state_pool.rs:6-24`), with a host slot table
  owned by the scheduler
  (`max/mach/crates/engine-sched/src/scheduler.rs:1171-1182`).
- Two graph ABIs exist. The **per-layer** form wires one conv and one state
  tensor per layer, indexed by one `slot_idx` whose first dimension the MEF
  declares (`max/mach/crates/engine-kv/src/state_pool.rs:19-24`). The **pooled**
  (post-modular#98902) form wires one conv pool and one state pool per
  device plus a `[num_layers, batch]` row-id table for each
  (`max/mach/crates/engine-core/src/config.rs:1231-1265`,
  `max/mach/crates/engine-rt/src/persistent_input_map.rs:1714-1751`). Today both
  row-id inputs are wired to the same view.
- Qwen3.8-27B uses the pooled form
  (`max/mach/crates/engine-core/src/model_registry.rs:2480`); Qwen3.8-Flash-Next
  (`model_registry.rs:2612`, with PLE windows) uses the per-layer form, and
  prerequisite PR 1a (9.0) moves it to the pooled form before this design
  lands. Kimi K3's ModuleV3 entry (`kimi_k3_with`, `model_registry.rs:5039`)
  already uses the pooled form.
- Checkpoints for prefix reuse live in a parallel set of buffers with
  `--state-checkpoint-slots` rows, never wired into a graph
  (`max/mach/crates/engine-kv/src/state_pool.rs:400-474`). Snapshot, zero and
  restore are byte-range copies on the compute stream
  (`state_pool.rs:540-648`, applied in
  `max/mach/crates/engine-rt/src/executor.rs:529-543`).
- A pooled model's prefix hit is capped at the depth of a parked checkpoint
  (`max/mach/crates/engine-sched/src/scheduler.rs:2686-2752`); prefill is split
  at the deepest page boundary to land a snapshot
  (`Scheduler::clamp_prefill_to_state_boundary`,
  `max/mach/docs/recurrent-state.md:83-102`); the ladder parks rungs every
  `--state-checkpoint-rung-stride` pages
  (`max/mach/docs/design/state-checkpoint-ladder.md`).
- dKV is refused for pooled models with prefix caching unless the registry
  declares `state_external_tier_unsound`
  (`max/mach/crates/engine-core/src/config.rs:4033-4051`); disaggregation
  refuses state-pool models outright
  (`max/mach/crates/engine-driver/src/lib.rs:1008-1021`).

### 1.4 Memory budgeting: where the splits are

`Engine::resolve_kv_budget`
(`max/mach/crates/engine-driver/src/lib.rs:1671-1793`) calls
`KvPoolPlan::resolve_with_indexer_scratch_bytes`
(`max/mach/crates/engine-core/src/kv_sizing.rs:264-379`):

```text
safe = free - total*(1-util) - safety - transient
       - state_pools(max_seqs + scratch) - state_checkpoints(slots)
       - spec_shadow - spec_ring - vision_inject - indexer_scratch
                                              (kv_sizing.rs:321-343)
budget = min(safe, --kv-cache-budget-cap-bytes, --kv-cache-memory-bytes)
slots  = ClassGeometry::affordable_slots(budget)       (kv_geometry.rs:296)
```

Then `ClassGeometry::pool_pages` (`kv_geometry.rs:435-475`) divides the budget
across classes in equal **seats** (one seat = the pages one sequence needs in
every class at once, full classes priced at `--kv-priced-seq-len`), or
windowed-first under `--kv-windowed-first-split` (`kv_geometry.rs:397-418`);
each windowed class also gets an in-flight reserve
`max_inflight_batches * (ring_prefill_width/page + 1)`
(`kv_geometry.rs:186-198`). `cap_admission_to_slots` then lowers
`max_num_sequences` and `max_batch_size` to the seat count
(`max/mach/crates/engine-core/src/config.rs:4556`, driver `lib.rs:1767`).

Consequences: seven independent flat taxes come off the budget before the
split; a sliding-window page bought without the matching global pages buys
nothing because hits are joint (`max/mach/docs/gpu-memory.md:116-135`); the
split is wrong for any workload whose length mix differs from the priced one
(`max/mach/docs/kv-cache.md:255-263`); and there are two more sizing paths, the
`Ask` fallback (`kv_geometry.rs:62-87`) and the PP stage sizer
(`max/mach/crates/engine-driver/src/pipeline/startup.rs:865-900`).

### 1.5 Prefix caching and eviction

- One chained aHash per page, bit-compatible with MAX and the router
  (`max/mach/crates/block-hash/src/lib.rs:72,457`;
  `max/mach/crates/page-hash/src/lib.rs:55,102,136`). Media identity is folded
  at the first placeholder slot (`max/mach/docs/kv-cache.md:496-541`).
- Commit paths: `step` on prompt completion, `commit_generated_pages` on
  termination, `commit_completed_window_pages` per windowed chunk
  (`page_table.rs:1924,1974,2544`). The last page is never committed
  (`page_table.rs:1991`).
- Joint hit across classes is, on the main path, the min over classes
  (`directory.rs:495-506`), with capped and window-tail variants beside it
  (`directory.rs:477-484`): window-tail restore for exactly one windowed
  class (`page_table.rs:855-920`) and retention bands
  for slid-out windowed pages (`page_table.rs:745-766,1521-1584`).
- Eviction is per class: LRU head of the lowest non-empty priority bucket
  (`evict.rs:165-210`). Nothing coordinates eviction across classes, so a
  global page can survive while its windowed partner is gone.

### 1.6 Kernel and graph interface

Per KV group record (7 slots, 8 for MLA)
(`max/mach/crates/engine-core/src/config.rs:2158-2213`, `:1622-1630`):
`kv_blocks`, `cache_lengths`, `lookup_table`, `max_prompt_length`,
`max_cache_length`, `page_stride`, `dispatch_metadata`, and
`mla_num_partitions` for MLA.

- `kv_blocks` is wired once per group per device
  (`persistent_input_map.rs:795-886`); `page_stride` is the group's own
  stride: `-1` on an exact pool, the padded stride the planner chose on a
  padded one (`persistent_input_map.rs`, `kv_leaves.rs`).
- MAX's paged-cache kernels accept a positive `page_stride` (elements between
  pages) and require it to be a whole number of rows and at least the packed
  distance (`max/kernels/src/kv_cache/types.mojo:321-386`); MAX's own Jenga
  manager binds padded leaves this way (not used by this design: all
  leaves are packed, 3.4)
  (`max/python/max/nn/kv_cache/cache_params.py:504-545`).
- `cache_lengths` is absolute and identical across classes; LUTs are per
  class, row-major, padded with the class's null page, width
  `ceil8(pages) + 16` (`page_table.rs:2981-3117,3140,3162`). The PIM keeps
  per-class, per-device, per-overlap-parity copies
  (`persistent_input_map.rs:543-590`).
- Spec adapters use the global `effective_lut_width()` for every group
  (`max/mach/crates/engine-rt/src/gemma_mtp_spec_step_executor.rs:2911-3088`);
  graph-capture decode forces it too (`scheduler.rs:7622-7626`) while the PIM
  allocates each class's LUT at that class's width
  (`persistent_input_map.rs:572-586`). Window classes already use
  `max_pages_per_seq`, while the full class uses
  `min(max_pages_per_seq, physical_pages)` (`page_table.rs:3129-3137`), so
  the overrun lands on the **full** class buffer when its pool is small (the
  comment at `directory.rs:1549-1550`, "a windowed class is narrower", is
  wrong). This looks like a latent overrun on multi-class capture; the new
  design removes the distinction (3.11).

### 1.7 Scheduler and executor surface

`SchedulerKVCache` (`max/mach/crates/engine-core/src/traits.rs:1050`) has 71
`fn` items (`traits.rs:1050-1699`); `KVCache` (`traits.rs:1699`) adds
`resize_pool`, `allocate`, and tensor accessors. The scheduler holds one
`Arc<dyn SchedulerKVCache>` (`scheduler.rs:167`) and calls it from every phase
of `construct_batch` (`scheduler.rs:2323`): claims (`:2701-2806`), dKV round
(`:3150`), load polling (`:3472-3535`), reclaim and extend (`:3729-3757`,
`:4393`), metadata (`:7626`), commits (`:7180,7203,7223`), and releases
(`:5034,7323-7363`). Recurrent state has no trait: the scheduler builds
`StateSlotTable`/`StateCheckpointTable` (`scheduler.rs:1171-1182`) and the
executor owns `StatePoolManager` (`executor.rs:1223-1226`).

Preemption is recompute only (`scheduler.rs:4949`); extend OOM picks the
newest later decode row as victim, else self-preempts, failing after 5
(`scheduler.rs:4341-4349,4410-4435`). Windowed prefill admission has its own
per-class chunk budget, idle reclaim and an opt-in force-admit
(`max/mach/docs/kv-cache-windowed.md:162-215`,
`scheduler.rs:7438-7530`).

### 1.8 dKV today

- One `dkv_connector::Connector` per KV group, each with its own wire
  `GroupId`, device buffers and page count
  (`max/mach/crates/engine-dkv/src/groups.rs`, `bridge.rs:64-179`). The
  handshake advertises every group's `block_bytes`
  (`dkv/dkv-proto/proto/modular/dkv/v1/client_api.proto:222-320`).
- A buffer unit is paged at `len / total_num_pages`
  (`dkv/dkv-connector/src/config.rs:148-181`); mach passes the whole `kv_blocks`
  tensor with `pages + 1` (`max/mach/crates/engine-driver/src/lib.rs:723-784`).
- Load: batched lookup per group, breaker, reconcile with
  `longest_joint_residency_hit`, post `load_with_plan`, cordon until landed,
  deferred publish (`groups.rs:699-873`, `manager.rs:247-505`,
  `max/mach/docs/dkv.md:186-220,382-487`).
- Save: stage at commit, one coalesced D2H per group at the end of
  `advance`, register on landing (`manager.rs:589-724`,
  `scheduler.rs:6494`).
- Windowed classes offload only a head band and every
  `--dkv-offload-stride-windows` windows (`page_table.rs:779-789`);
  `--dkv-over-window-restore` adds a second lookup round
  (`cache_manager.rs:984-1300`).
- Recurrent checkpoints are never offloaded
  (`max/mach/docs/recurrent-state.md:172-178`).
- DP uses one connector set per replica behind `ReplicaRoutedConnector`
  (`max/mach/crates/engine-driver/src/lib.rs:588`).

### 1.9 Disaggregation today

Export snapshots page ranges per class (`page_table.rs:1309-1330`), mints a
`KvHandle` with per-group base addresses and page bytes
(`max/mach/crates/engine-disagg/src/connector.rs:526-610`); import claims fresh
pages with a null head (`page_table.rs:1248-1282`) and reads them over NIXL
(`engine-disagg/src/connector.rs:377-441`). `TransferLayout` assumes
`len == (pages + 1) * page_bytes`
(`max/mach/crates/engine-driver/src/lib.rs:1178-1212`).

### 1.10 What is wrong with it (motivation)

1. **Stranded memory.** Each class, the live state pool, the checkpoint
   pool and the in-flight reserves are sized at boot from a guessed
   workload (seat price, windowed-first). Mis-pricing is common and costly:
   at 262,144 priced length the Gemma-4-31B pool seats 16 of 128
   (`max/mach/docs/gpu-memory.md:136-164`).
2. **Checkpoint pool is a second memory market.** Raising
   `--state-checkpoint-slots` trades directly against KV pages with no
   shared value function (`max/mach/docs/recurrent-state.md:117-130`).
3. **Uncoordinated eviction.** Classes evict independently; a hit needs
   every class, so a surviving page whose partner died is dead weight.
4. **Many knobs.** About a dozen per-type memory knobs plus env vars
   (section 7.1); several interact non-additively
   (`max/mach/docs/kv-cache.md:255-263`).
5. **dKV and disagg blocked for hybrids** because recurrent state is not a
   cacheable, transferable page.
6. **Eight near-duplicate KV fakes** across crates
   (`max/mach/crates/engine-driver/tests/overlap_correctness_test.rs:39-42`,
   TODO DISTINF-139).

### 1.11 Reference implementations (read, not reused)

Summarized in [Appendix A](#appendix-a-reference-designs): `rust_kv`
(`kv-core` geometry planner, Jenga block pool, prefix-hit algebra;
`kv-tier-connector` host/disk tier), MAX Python's Jenga manager
(`max/python/max/pipelines/kv_cache/paged_kv_cache/jenga_*.py`), an internal
Mojo port, the dKV server's
Jenga page geometry, the Jenga paper, vLLM's hybrid manager and SGLang's
split pools.

### 1.12 Pipeline parallelism today (a fourth KV manager)

PP runs its own KV bookkeeping on the **coordinator**, separate from
`KVCacheManager`. About 7,000 lines in `engine-driver/src/pipeline*` and
`engine-pp` (`pipeline.rs` 1,557, `pipeline/startup.rs` 1,124,
`pipeline/export.rs` 1,180, `pipeline/kv_tier.rs` 601,
`pipeline/prefix_cache.rs` 259,
`engine-pp/src/{coordinator,worker,client,manifest}.rs`) carry it.

- **Page ids.** The coordinator owns them
  (`max/mach/docs/pipeline-parallelism.md:13-18,54-55`). `PagePool` keeps
  per-class free lists and `take`s pages, evicting cached ones when free pages
  run out (`pipeline.rs:197-261`). Stages only see a page table per row, but
  each stage still builds its own real `KVCacheManager` for its arena and class
  tensors (`startup.rs:546-560, 612-623`); 3.15 replaces that with a stage-side
  adapter.
- **Prefix cache.** `PrefixCache` is an LRU of finished prompts' pages keyed
  by the page hash chain, enabled by `--prefix-cache` (`pipeline_main.rs:103`).
  Only full-attention classes can share pages, "since a sliding-window ring
  rewrites its slots" (`prefix_cache.rs` header). A PP windowed class is a
  per-seat **ring**: "every seat gets its sliding ring and `priced_full`
  full-attention pages" (`pipeline/startup.rs:855`). That is a ring LUT, not
  the absolute-LUT window semantics of 3.7. The ring exists only on the
  coordinator, as `ring[slot % ring.len()]` in `restore_tables`
  (`pipeline.rs:1192-1225`); the stage runner already builds absolute LUTs
  (`pipeline_stage_runner.rs:363-365,439-457`).
- **Admission.** `--admission-queue` (`pipeline_main.rs:63`) holds requests
  "that wait for a seat and KV pages instead of failing with
  `RESOURCE_EXHAUSTED`"; `--seats`, `--kv-priced-seq-len` and
  `--activation-reserve-gib` size the pools (`startup.rs:458-512,865-900`).
- **Tier and export.** `StageKvTier` (`kv_tier.rs:37`) restores and stores a
  stage's layers of a prompt's prefix through the stage's own dKV connector,
  and the coordinator takes the joint depth across stages; the stage export
  (`export.rs:23`) snapshots pages per class for disagg. Plan agreement
  between stages already has a carrier: `capacity-{s}.json` ->
  `negotiate_pages` (a per-class min, `engine-pp/src/manifest.rs:345-360`) ->
  `agreed-pages.json` (`pipeline_main.rs:311-323`, `startup.rs:516-545`).

## 2. Goals and non-goals

### Goals

1. **Fungible memory.** One arena per device (per DP replica); every byte
   of KV, recurrent live state, recurrent checkpoints, draft KV and per-request
   spec shadow and ring state is drawn from it and can be reused by any leaf
   once freed. Pipeline-parallel stages use the same pool (3.15).
2. **dKV works**: load, offload, cache hints, breaker, cordon, deferred
   publish, TP/MLA/DP, and now also recurrent checkpoints and windowed
   leaves past their window.
3. **Every mach model works** (35 registry entries plus PP stages and
   FLUX, section 6) with no MEF change in PR 2: the paged ABI and the pooled
   recurrent ABI use the pool; PR 1a and PR 1b (9.0) have already moved K3
   and Flash-Next to the pooled ABI and the spec shadows and ring to row-id
   addressing, so no per-layer or batch-indexed recurrent ABI remains.
4. **No dependency** on `rust_kv` or MAX Python KV code.
5. **Delete** every existing mach KV manager (including the pipeline
   coordinator's), state manager, KV fraction or split flag, and per-type KV
   knob (section 7). One memory knob remains. The only exception is the
   documented PP fallback in 9.3 (item 13), which applies if PP integration
   is deferred to a follow-up PR.
6. **Advanced checkpointing and offloading**: recurrent checkpoints as
   pages, automatic ladder, dKV offload of every leaf kind, recompute
   preemption that resumes through the prefix cache (local or dKV hit),
   async load/offload overlapped with compute.
7. **Fast tests**: allocator, prefix, eviction, accounting, checkpoint and
   tier logic tested without GPUs or MEFs.

### Non-goals

- The Rust tiered connector (`rust_kv/kv-tier-connector`): not supported,
  not linked.
- An in-process host or disk tier. Host and disk tiers are dKV's job
  (`max/mach/docs/design-principles.md`, "External KV storage belongs to dKV").
- Kernel or MEF changes in PR 2. (The MEF changes, re-exporting K3 and
  Flash-Next with the pooled recurrent ABI and row-id addressed shadows and
  ring, are prerequisite PR 1a and PR 1b, 9.0.)
- **Padding.** Originally out of scope; paged leaves now opt in to MAX's padded
  search behind `--kv-jenga-max-padding-fraction` (default off, exact). Padded
  recurrent rows are not part of it. The text below is the original exact-only
  decision, kept as the default's rationale (a prerequisite
  for DeepSeek-V4.1 support (3.4, 9.3 item 14). Constraint for that follow-up:
  the Qwen3.8-27B graph ignored the `page_stride` input and hardcoded the
  packed stride. The padding PR fixed it (`qwen3_5` takes the input), and mach
  refuses a padded plan on a MEF whose sidecar lacks `page_stride_honored`.
- A pooled form for Qwen3.8-Flash-Next's PLE windows (follow-up, 3.18;
  done in #104138, which removed the workspace).
- Request-private Park, Swap to dKV, the swap cost model and a
  Park/Swap/Recompute decision API (follow-up; preemption is recompute-only,
  5.4).
- Compound leaves (several KV groups sharing page ids); every group is an
  independent leaf with its own LUT (3.3).
- General coordinator-side PP geometry negotiation (PP requires identical
  leaf ratios across stages; the coordinator only takes `M = min` over
  stages, 3.15).
- Retention priority and TTL for cached pages (`KVRetention`); one default
  eviction bucket (3.9).
- Disaggregated export/import of recurrent state (unblocked by this design,
  follow-up PR).
- Per-layer transfer hooks: a MEF runs the whole graph in one dispatch
  (`max/mach/crates/engine-kv/src/connector.rs:16-29`).
- Changing the hash identity: keys stay `page-hash`/`block-hash`
  (design principle 5).

## 3. Architecture

### 3.1 Module layout

Mach is Rust, one cargo workspace (`mach/Cargo.toml:3-29`). **No new crate is
added.** All new code lives in the existing `max/mach/crates/engine-kv`, whose
contents are rewritten, placed by the ownership rules in
`max/mach/docs/design-principles.md`:

| Crate                                                                                                                   | Status                                                | Owns                                                                                                                                                                                                                                                                                                                                                                                                                                                               | Depends on                                                                                                                                                                                                                                                                                                                                                                                 |
|-------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `engine-kv` (`max/mach/crates/engine-kv`)                                                                               | **all existing files deleted and contents rewritten** | (a) `pool/`: pure, sans-IO bookkeeping: leaf specs, geometry planner, huge/little page pool, per-kind policies, chain index and joint hit, eviction, request table, recurrent checkpoint ladder, tier (dKV) planning state machine, accounting and an invariant checker. (b) Device adapter: arena allocation per device, leaf views, per-step metadata, copy ops, leases, the `KvManager`/`KvDevice` trait impls, dKV and disagg seams, a `test_util` constructor | `pool/`: `page-hash` (shared key identity), `smallvec`, `thiserror`. Adapter: also `engine-core` and the runtime bridge, behind the default `device` feature. Dev: `proptest` (already a workspace dep, `mach/Cargo.toml:49-50`) and a self dev-dependency `engine-kv = { path = ".", features = ["testing"] }`, so `--no-default-features` test builds get `pool::testing` without a flag |
| `engine-core`                                                                                                           | modified                                              | The scheduler-facing value types and traits: `LeafId(u16)`, `KvAdmit`, `Admitted`, `KvRefusal`, `KvDemand`, `KvDemandQuery`, `KvStats`, `KvStepInputs`, `KvLease` as an opaque `Box<dyn KvLeaseHandle>` (as `KVPrefixAdmissionLease` is today), and the traits `KvManager` and `KvDevice`; the registry's leaf declarations (`LeafDecl` structs, no sizing); memory budget. It never names `pool` types                                                            | —                                                                                                                                                                                                                                                                                                                                                                                          |
| `engine-dkv`                                                                                                            | modified                                              | dKV transport per leaf; breaker and runtime unchanged                                                                                                                                                                                                                                                                                                                                                                                                              | `engine-kv` types                                                                                                                                                                                                                                                                                                                                                                          |
| `engine-disagg`                                                                                                         | modified                                              | Per-leaf `TransferLayout`, arena-first registration                                                                                                                                                                                                                                                                                                                                                                                                                | —                                                                                                                                                                                                                                                                                                                                                                                          |
| `engine-driver` (`pipeline*`), `engine-pp`, `engine-rt` (`pipeline_stage_runner.rs`), `engine-proto` (`pipeline.proto`) | modified                                              | The PP coordinator runs one `pool::Engine` (one per coordinator process: `pipeline_main` runs one replica per process); each stage uses a stage-side `UnifiedKvCache` adapter; `PagePool`, `PrefixCache`, `StageKvTier`'s per-class code, the PP export and the class-keyed wire and manifest are replaced (3.15)                                                                                                                                                  | `engine-kv`                                                                                                                                                                                                                                                                                                                                                                                |

`engine-kv` modules. The `pool/` tree is the pure bookkeeping; everything
outside it is the device adapter:

```text
engine-kv/src/
  lib.rs          re-exports; `pub mod pool;` always, adapter mods #[cfg(feature = "device")]
  pool/           PURE: no FFI, no engine-core, no Tokio, no unsafe
    mod.rs        #![forbid(unsafe_code)]; Engine (the single-threaded &mut core)
    spec.rs       LeafId, LeafKind, LeafSpec, KvSpec (validated)
    geometry.rs   exact planner: H = lcm of leaf pages, ratios, null region, boot checks
    slab.rs       HugePage states, per-leaf little-page slabs, free+LRU lists
    free_list.rs  dense intrusive doubly linked list (MAX's block free list)
    prefix_index.rs PrefixIndex: PageKey -> entry {depth, per-leaf ids, tier
                  bits, parent/child links}, leaf-block LRU
    hit.rs        per-kind hit rules + joint fixed point (local and tier)
    evict.rs      allocation order, leaf-block eviction, lazy demotion
    request.rs    RequestKv: per-leaf logical slots, lifecycle state machine
    recurrent.rs  live/successor pages, rung policy, restore plans, stamp/retire rung machine
    scratch.rs    per-request Scratch leaf pages (spec shadow, spec ring), workspace slot allocator
    tier.rs       TierPlanner: lookup rounds, load/save plans, cordon, failures
    ops.rs        CopyOp, ZeroOp, TierOp: what the device adapter must execute
    metadata.rs   per-leaf LUT rows, cache lengths, recurrent row ids
    accounting.rs counters, usage, can_satisfy(demand)
    invariants.rs check_invariants(&Engine) -> Result<(), Violation>
    testing.rs    (feature "testing") mock tier, op recorder, workload driver
  manager.rs      UnifiedKvCache: Mutex<pool::Engine> + side state
  arena.rs        per-device arena, leaf views, view-at-offset, row-id tensors
  step.rs         KvStepInputs builder, copy-op lowering, per-group metadata
                  (`build_per_group_metadata`, moved here from dispatch.rs)
  lease.rs        KvLease (pages detached, freed on drop)
  tier.rs         TierBackend trait (dKV implements it)
  transfer.rs     disagg export/import over leaves
  dispatch.rs     carried over (pure kernel partition math only; see 7.4)
  test_util.rs    UnifiedKvCache::for_test(spec, bytes) on FakeBridge
```

**Type ownership (decision I1).** `engine-kv` depends on `engine-core`
(`engine-kv/Cargo.toml:11`), so `engine-core` cannot name `pool` types, and
`pool/` may not import `engine-core`. Therefore: `engine-core` owns the
scheduler-facing value types and traits listed in the table above, and the
registry declares leaves through its own `LeafDecl` structs. `engine-kv::pool`
defines its own pure mirror types (`pool::spec::{LeafId, LeafKind, LeafSpec,
KvSpec}` and the demand and refusal types it needs) with no `engine-core`
import. The adapter (`manager.rs`, `step.rs`) converts between the two sets
and derives `pool::KvSpec` from `ModelParams` and the declarations. "KvSpec
derivation" is therefore adapter code in 9.1 step 4; step 3 adds only the
declarations and the `engine-core` types. No new crate (owner item 2).

**Keeping `pool/` GPU-free and fast to test.** The boundary is enforced three
ways. (1) Cargo features: `device` (default on) gates every adapter module and
makes `engine-core`, the runtime bridge and `tokio` optional dependencies, so
`cargo test -p engine-kv --no-default-features` compiles only `pool/` plus
`page-hash`, `smallvec`, `thiserror` and `proptest` (and `pool::testing` through
the self dev-dependency), a seconds-long build with no GPU, MEF or native
libraries. CI runs the default-feature workspace tests and the dkv and otel
feature sets (`.github/workflows/machEngine.yaml:304-326`), but nothing runs
`--no-default-features`, so a new CI step runs
`cargo test -p engine-kv --no-default-features` (decision I12: added next to the
existing `cargo test --locked --workspace` step); without it nothing proves that
`pool/` still builds without `engine-core`. Workspace crates that use the
adapter depend on `engine-kv` with default features. (2) `pool/mod.rs` carries
`#![forbid(unsafe_code)]` and `pool/` has no `use` of anything outside `std`,
`page-hash`, `smallvec` and `thiserror`; request ids, media spans and token
slices cross as plain types (`u64`, `&[u32]`, `PageKey`). (3) A test,
`engine-kv/tests/pool_boundary.rs`, scans `pool/**` sources and fails on any
`engine_core`, `max_sys`, `tokio` or `crate::` path that leaves `pool`, so the
boundary cannot erode silently. With default features, the same tests run with
the module filter `pool::` (8.5).

### 3.2 Vocabulary

| Term            | Meaning                                                                                                                                                                                                                                                                                |
|-----------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Arena**       | One `uint8` device allocation per device of a DP replica, holding the null region, every huge page, and the non-pageable fixed-shape workspace (3.18).                                                                                                                                 |
| **Leaf**        | One addressable region kind with its own page shape: a KV group's K/V (or K-only) cache, a recurrent conv pool, a recurrent state pool, a draft KV group, a per-request spec shadow or spec ring. Today's "group" maps 1:1 to a paged leaf; a state pool maps to two recurrent leaves. |
| **Leaf kind**   | `Full`, `Window { tokens }`, `Recurrent`, `Scratch`. Decides demand, reclaim, hit rule and offload scope. `Scratch` is MAX's scratch group: one never-published little page per seated request, held from admission to release, addressed by row id (3.7, 3.16).                       |
| **Little page** | One leaf's page: `page_size` tokens of every layer of a paged leaf, or one request's whole state for a recurrent leaf. Identified by `(leaf, LittleId)`. `LittleId(0)` is the null page of every leaf.                                                                                 |
| **Huge page**   | `H` arena bytes, typed to at most one leaf at a time and carved into `ratio[leaf]` little pages of `stride[leaf]` bytes.                                                                                                                                                               |
| **Chain node**  | One page-aligned prefix depth of a token chain, keyed by its chained `PageKey`, recording which leaves hold a little page for it, locally or in dKV.                                                                                                                                   |

Tokens per page stay uniform across leaves (the MEF compiles one
`page_size`; `max/mach/AGENTS.md`, "MEF and runtime must match"), and bytes per
little page differ per leaf. This is MAX's choice
(`max/docs/internal/max-serve/kv-cache.md:180-227`) and the opposite of
vLLM's equal-bytes, unequal-tokens pages; it needs no hash re-chunking and
no kernel change.

### 3.3 Declaring KV needs: `KvSpec`

`KvSpec` (`pool::spec`) is derived once at startup by the `engine-kv` adapter
from `ModelParams` and the registry's leaf declarations (`engine-core`, 3.1)
plus runtime config, and is the only input the `pool` module sees.

```rust
pub struct LeafSpec {
    pub name: &'static str,          // "g0.global", "g1.sliding", "rec.conv", ...
    pub kind: LeafKind,              // Full | Window{tokens} | Recurrent | Scratch
    pub role: LeafRole,              // Target | Draft
    pub scratch_init: ScratchInit,   // Scratch only: None | Zero (before first use)
    pub data_bytes: u64,             // one little page on one device
    pub row_bytes: u64,              // addressing granularity (kernel row / state row)
    pub align_bytes: u64,            // >= 16 (kernel copies); every d_l must already be a multiple
    pub replicated_across_tp: bool,  // MLA latent, M3 indexer K, wide-TP heads
    pub cacheable: bool,             // false for Scratch
    pub graph: LeafBinding,          // Paged{group_index} | RecurrentRows{pool, layers}
    pub couple: Option<CoupleId>,    // leaves allocated together (conv+state)
}
pub struct KvSpec {
    pub page_size: u32,
    pub leaves: SmallVec<[LeafSpec; 8]>,
    pub max_seq_len: u32,
    pub max_batch_size: u32,         // also the cap on seated requests (3.12)
    pub workspace_slots: u32,        // slot-indexed workspace (PLE): max_batch_size + 1, 0 if none (3.18)
    pub prefix_caching: bool,
    pub dp_degree: u32,
}
```

Derivation rules (replacing `alloc_class`, `ClassGeometry` and
`StatePoolConfig` sizing):

- Each `KVCacheConfig` becomes one paged leaf. `sliding_window: Some(w)`
  gives `Window{w}`, else `Full`. `data_bytes` is today's per-device
  `bytes_per_page_per_device` (`max/mach/crates/engine-kv/src/layout.rs:19-48`);
  `row_bytes = heads_per_device * head_dim * dtype_size`.
- `KVCacheConfig::alloc_class` is deleted. Groups that shared a class become
  **independent leaves** with independent page ids and their own LUT. There
  is no compound-leaf mechanism. Verified: no graph needs shared page ids,
  because every group has its own `lookup_table` input
  (`max/mach/crates/engine-core/src/config.rs:1618-1630`); sharing today is only
  mach wiring the same class tensor into each group's slot
  (`persistent_input_map.rs:557-563,1535-1590`). Spec executors that today
  build one `kv_metadata` and copy it per group (for example
  `qwen_mtp_spec_step_executor.rs:2507-2559`) must build per-group metadata
  (3.16). Residual risk: the Python MTP/DFlash draft graphs are not yet
  confirmed to make no equal-page-id assumption between target and draft
  groups; verified during implementation (9.2).
- A pooled `StatePoolConfig` becomes two `Recurrent` leaves, `rec.conv`
  and `rec.state`, coupled (allocated, freed, published and evicted
  together). `data_bytes = num_layers * row_bytes`, with the pools' dtype
  (`StatePoolConfig::dtype`, `max/mach/docs/recurrent-state.md:36-42`).
- Spec draft groups (`spec_draft_kv_group`, singular,
  `max/mach/crates/engine-core/src/model_registry.rs:1552-1621`) become leaves
  with `role: Draft`, kind from their window. They no longer join a target
  class: MiMo's DFlash group no longer widens the target SWA window
  (`model_registry.rs:1574-1581`). Draft models share the same slab as the
  target, as in the Python MAX serve manager, where target and draft are
  children of one `MultiKVCacheParams` tree drawing from one slab
  (`max/python/max/nn/kv_cache/cache_params.py:3270-3300`).
- **Spec shadows and the spec ring are `Scratch` leaves** (3.7, 3.16), as in
  MAX: the Qwen3.5 verify ring is declared `scratch=True`
  (`max/python/max/pipelines/architectures/qwen3_5/state_cache.py:196-270`),
  one page per request that "draws from the same page pool as the others, so
  its bytes stay fungible with theirs and admission counts them, but it
  carries no hash" (`cache_params.py:108-118`, `ScratchKVLeafRegion` at
  `:1173-1190`, `ScratchKVGroupCoordinator` at
  `max/python/max/pipelines/kv_cache/paged_kv_cache/scratch_coordinator.py`).
  Mach's batch-indexed Flash-Next MTP recurrent shadow becomes a `Scratch`
  leaf addressed by row-id tables, which needs graph changes in PR 1a (9.0).
  K3's DSpark path has no shadows (its rollback is a verify ring).
  The
  Qwen3.5/3.8 family has no shadow at all: its only rollback mode is the
  ring (3.16).
- **Still workspace, not leaves:** indexer score scratch and vision inject
  buffers (3.18 re-examines each), and Flash-Next's PLE windows, which keep
  a compiled slot-indexed first dimension and so use the workspace slot
  allocator (3.18). There is no per-layer or batch-indexed recurrent ABI
  left after PR 1a and PR 1b.
- FLUX (KV-less) is a `KvSpec` with zero leaves; every claim succeeds and
  holds nothing. `KvlessCache` is deleted.

### 3.4 Geometry planner and page-size math

Per device (all devices of a replica share one layout because TP shards
every leaf identically or replicates it):

Inputs per leaf: `d_l = data_bytes`, `r_l = row_bytes`, `align_l`. Pool bytes
`B` (3.12). Outputs: huge page bytes `H`, `ratio_l`, the null region `N = H`
(huge page 0) and the usable huge page count `M`.
**Geometry is exact unless padding is enabled**
(`--kv-jenga-max-padding-fraction > 0`; [KV cache](../kv-cache.md#page-padding)
has the search). Exact: every leaf's stride is its page bytes, every view is
packed and `page_stride` is `-1`, as today's MEFs expect. Padded: a paged
leaf's `stride >= d_l` is a multiple of its `stride_alignment` and
`stride_l * ratio_l == H`; the view is the packed alias and `page_stride` is
the stride in elements. The constraints below describe the exact case.

Constraints:

1. `stride_l = d_l` and `H = lcm_l(d_l)`, `ratio_l = H / d_l` (uniform stride
   per leaf view, 3.5; `stride_l * ratio_l == H` exactly).
2. `d_l % r_l == 0` (a page is a whole number of rows; true by construction
   for paged and recurrent leaves) and `d_l % align_l == 0` with
   `align_l >= 16` (kernel copies need 16-byte base and stride alignment). A
   leaf that violates the alignment cannot be served without padding: startup
   is refused, naming the leaf and pointing at the padding follow-up.
3. The null region is huge page 0: `N = H`, MAX's choice (rev 3.4: it was
   `round_up(max_l d_l, lcm(2 MiB, 16, r_1..r_n))` with views at `N - d_l`).
   Every leaf views the arena from byte 0, so no base needs aligning; every
   huge page starts at a multiple of `d_l`, hence of `r_l` and 16, for every
   leaf.
4. `(1 + M)*H <= B`, with `M = floor(B / H) - 1`. `B` is the pool budget
   of 3.12, which already excludes the workspace; the workspace is not
   subtracted a second time (the arena is `B + workspace`, 3.5).
5. Size checks at boot: block ids `(1 + M)*ratio_l < 2^32`, and recurrent row
   ids `(1 + M)*ratio_l * rows_per_page` fit `u32` (here `rows_per_page =
   num_layers`). How a kernel addresses rows within a paged leaf is the
   kernel's limit, not the planner's: a kernel whose descriptor cannot span
   the view refuses it when MAX builds that descriptor.

Algorithm (`geometry.rs`, re-implemented; not ported):

1. Compute `H = lcm_l(d_l)` in 128-bit arithmetic. There is no cap on `H`
   (Appendix C); when it exceeds 1 GiB, log a warning naming the leaf that
   pushed the LCM up (the largest prime-power contributor).
2. Compute `N` and `M` as above.
3. **Boot check A (dropped):** it required `M >= n_leaves + 4`; check B
   already gives every leaf a huge page, and the progress property holds at
   that floor, so the `4` only refused small pools that serve. Historically:
   `n_leaves` lets each leaf hold one open huge page at the same time; the `4`
   is one pristine page so a new
   request needs no eviction to start, one evictable page as a retype candidate,
   and two for the coupled recurrent pair of a second concurrent request.
   The `4` is one uniform constant for every model, recurrent or not (the
   last two are slack that only hybrids strictly need). This is a floor for
   the allocator to function at all, not a performance target; section 6.1
   shows the actual counts, which are far above it. The progress property of
   3.13 holds at this floor with an exact `can_satisfy` (property-tested with
   `extra_m = 0`).
4. **Boot check B:** one maximum-length request (every leaf, full context, a
   recurrent live + successor, its scratch pages) fits in `M` huge pages
   (`can_satisfy` on an empty pool), replacing the capped-full-context check
   (`max/mach/crates/engine-core/src/kv_sizing.rs:698`).
5. On failure of any check, startup stops with `H`, `M`, `B`, each leaf's
   `d_l`, and the sentence that the model needs the padding follow-up or a
   larger device pool.
6. **`Plan`.** `geometry::plan(&KvSpec, pool_bytes) -> Plan` returns `H`,
   `ratio_l`, `N`, `M` and the leaf list; `pool::Engine::new(Plan,
   EngineConfig)` consumes it (decision I3). The PP coordinator has no
   `data_bytes`, only the agreed ratios and `M`, so it builds its `Plan` with
   `Plan::from_agreed(leaf kinds + ratios, M, page_size, ..)`; each stage
   builds its device layout from its own `plan(..)` truncated to the agreed
   `M` (3.15). A `Plan` has a logical part (kinds, ratios, `M`, page size)
   and an optional byte `Layout`; `from_agreed` builds a logical-only plan,
   and "same `Plan`" means the same `Plan::logical()`.

No more searching: with exact geometry there is no cost function, no
padding bound and no search grid, so the earlier padded planner, its
12.5% bound and its stranded-remainder cost are removed. The constants
(`M_MIN`) are internal, logged at boot, and unit-tested; none is
a flag. Because no leaf is padded, `H` can be large when leaf pages share few
factors (for example 466 MiB for K3 at TP8); the consequences for pool size
and retype granularity are in 6.1.

**Scratch leaves enter the LCM.** A `Scratch` leaf's page (spec shadow, spec
ring) divides `H` only if its bytes divide the other leaves' LCM. Shadow
leaves are copies of the live conv or state leaf, so they have the same
`d_l` and add nothing. The Qwen verify ring's page is `num_layers *
num_key_heads_per_device * ring_len * record_stride * 4` bytes; MAX chooses
`record_stride` so that the ring page divides the live leaves' LCM and never
enlarges it (`_ring_record_stride`, `qwen3_5/state_cache.py:267`). That is
a graph-side record layout, not pool padding, and it is already how the
`qwen3_5` ring MEF is built. The `qwen4_exp`/`unified_mtp_qwen4_exp` exports
have no ring; if a ring is added to them, it must pick a record stride the
same way. The planner unit test for each model in section 6 asserts that
adding the scratch leaves leaves `H` unchanged.

(The `max_slots` dimension of the old per-layer graphs was symbolic and fixed
by mach at boot, as `qwen4_exp.py:1094-1135` still does; PR 1a and PR 1b
replace it with the pooled row-id form.)

Worked examples (TP1, bf16 unless noted; full table in section 6):

| Model                                | Leaves `d_l`                                              | Exact `H`     | Ratios      |
|--------------------------------------|-----------------------------------------------------------|---------------|-------------|
| Llama-3.1-8B                         | full 16 MiB                                               | 16 MiB        | 1           |
| Gemma-4-31B                          | sliding 100 MiB, global 10 MiB                            | 100 MiB       | 1, 10       |
| Gemma-4-12B                          | sliding 40 MiB, global 2 MiB                              | 40 MiB        | 1, 20       |
| Qwen3.8-27B (FP8 KV, page 256)       | full 8 MiB, conv 2,949,120 B, state 72 MiB                | 360 MiB       | 45, 128, 5  |
| MiniMax-M3 TP2                       | dense 384 KiB, MSA 7,471,104 B, indexer 1,867,776 B       | 7,471,104 B   | 19, 1, 4    |
| Kimi-K3 TP8 (pooled ABI after PR 1b) | MLA 3,538,944 B, conv 1,907,712 B, rec (f32) 54,263,808 B | 488,374,272 B | 138, 256, 9 |

### 3.5 Arena and device views

One arena per device of each DP replica, allocated once with
`alloc_gpu_tensor_on` as `uint8 [(1 + M)*H + workspace]`. dKV and disagg
register leaf sub-ranges against the whole arena, so registration order
matters; the arena is **not** one CUDA allocation (it is a sub-range of
MLRT's CUDA VMM arena, which maps each granule separately), and 4.3 states
what that means and which remedies apply:

```text
 0         H                               (1+M)*H           end
 | null    | huge 1 | huge 2 | ... | huge M | workspace (3.18) |
 | huge 0  |
```

Leaf `l` view: base offset 0 for every leaf, so `LittleId(i)` is at `i * d_l`:
`LittleId(0)` is the null page inside huge page 0 and usable huge page `h`
(`1..=M`) holds `LittleId(h*ratio_l + j)`, `j < ratio_l`, at `h*H + j*d_l`. The
view is shaped `[(1 + M)*ratio_l, <leaf page shape>]` in the leaf's dtype and is
**packed**: consecutive pages are `d_l` bytes apart, `page_stride = -1`, as in
every MEF today. (MAX binds padded leaves with a positive `page_stride`,
`max/python/max/nn/kv_cache/cache_params.py:513-545`; that path is part
of the padding follow-up, not this design.)

- **Null page.** All leaves' `LittleId(0)` alias the null region (huge page 0).
  It is a write sink never trusted for reads, which is the existing contract
  (out-of-window and padding writes land there,
  `.claude/agent-memory/model-pipeline/windowed-draft-kv-needs-no-narrowing.md`).
  LUT padding becomes `0` for every leaf instead of `class_pages`
  (`max/mach/docs/kv-cache.md:868-881`). Cost: one whole huge page (100 MiB on
  Gemma-4-31B TP1, at most 1% of the pool at the counts in 6.1; Llama about
  0.01%), the same as MAX's null huge block, instead of one null row per group.
- **Recurrent and scratch leaves** bind the pooled ABI: the conv (or state,
  shadow, ring) pool input is a view `[(1 + M)*ratio_l * num_layers,
  row_shape]`, and the row-id input is `[num_layers, batch]` with
  `row(id, layer) = id * num_layers + layer`, today's `row_of`
  (`engine-core/src/config.rs:1277-1279`) and MAX's `rows_of`
  (`cache_params.py:1110-1113`). Conv and state get **separate** row-id
  tensors, because their ids now differ (today both slots are wired to one
  view, `persistent_input_map.rs:1745-1747`). Rows must fit `u32`; checked
  at boot (3.4).
- **Offset-0 views (MAX's layout, adopted in rev 3.4).** Every leaf views the
  **whole slab from byte offset 0**, with huge block 0 as the null block
  (`max/python/max/pipelines/kv_cache/paged_kv_cache/jenga_cache_manager.py:129,196,259-271`),
  shifting little ids by `N / d_l = ratio_l`. This replaces the earlier "N -
  d_l" base, which kept the null region at one max page. The extra cost is one
  huge page of pool; the alignment constraints on `N` are gone.
- **View shim.** `m_ext_tensor_create_view_at(src, byte_offset, shape,
  dtype)` in `max/mach/crates/max-sys-internal/cpp/shim.cpp`, next to
  `m_ext_tensor_create_view` (`shim.cpp:335-351`), using the
  `createSubBuffer(offset, size)` call that function already makes with
  offset 0; plus `RuntimeBridge::create_view_at` and a `FakeBridge`
  recorder. This is the only native change.
- **Graph capture.** Views are created once and never move, so captured
  graphs stay valid; per-step inputs (LUTs, lengths, row ids) are copied into
  persistent tensors as today. Capture warmup gets real pages and slots
  without a slot table: it borrows scratch ids through the same allocator
  (a reserved `warmup` request per capture row, admitted against an empty
  pool and released after capture, with row `i` of the capture batch pointing
  at that request's leaf pages and workspace slot), replacing "row `i`
  borrows free slot `i`" (`engine-rt/src/graph_capture_manager.rs:870`) and
  `state_pool_scratch_slots` (`config.rs:4535-4537`). Capture runs before
  serving, so the reserved pages are returned before the first real admit.
- **Padded batch rows (decision A-M3).** During serving, rows that only pad a
  batch out to a captured graph size must have an inert target, as today's
  reserved scratch slot past `max_slots` gives them
  (`engine-kv/src/state_pool.rs:220-232`, used at `engine-rt/src/executor.rs:
  3562-3569`). In the arena: padded rows of **recurrent and scratch** leaves
  get little id 0, so their row ids `0..num_layers` fall in the null region,
  which is at least `max d_l` bytes and therefore at least `num_layers` rows of
  every leaf; padded rows of **paged** leaves get an all-zero LUT row (the
  null page, as MAX does with `null_little_blocks`,
  `scratch_coordinator.py:84-91`); padded **PLE** rows get the one reserved
  padding workspace slot (`max_batch_size`, never allocated, 3.18). Padded
  rows can thus write only to the null write sink or to the padding slot and
  never reach a real request's state. `step_inputs.rs` and `invariants.rs`
  assert this (8.3, 3.10).

### 3.6 Page pool

```rust
enum HugeState {
    Pristine,                                   // untyped, no content
    Typed { leaf: LeafId, active: u16, evictable: u16, pristine: u16, owner_hint: ReqId },
}
struct LittleMeta { refcnt: u16, node: Option<NodeIdx>, bucket: Bucket, stamp: u64,
                    tier: TierBits, pin: PinBits }
```

- A huge page is **open** for its leaf while it has `pristine > 0`,
  **evictable** when `active == 0 && evictable > 0`, and returns to `Pristine`
  when `active == 0 && evictable == 0`. For the `can_satisfy` simulation the
  states are **disjoint**: a page with `active == 0`, `evictable > 0` and
  `pristine > 0` is evictable, never open, and is counted only as one shared
  unit (below; decision A-m10). An evictable page whose free slot is taken stops
  being evictable: it counts as one shared unit spent, and its cached pages
  become the taking leaf's own evictable supply.
- **Allocation** of one little page for request `R` in leaf `l`, in order:
  1. a free slot in an open huge page of `l` whose `owner_hint == R`
     (request-aware placement, from the Jenga paper: a request's pages free
     together, so huge pages empty out instead of fragmenting);
  2. a free slot in the open huge page of `l` with the fewest free slots
     (best fit, to let others drain);
  3. a `Pristine` huge page, typed to `l`, `owner_hint = R`;
  4. eviction (3.9): the cheaper of evicting one cached little page of `l`
     or retyping the lowest-value evictable huge page of any leaf, **subject to
     the demand's per-leaf shared-unit budget** (`can_satisfy`, below): once
     `l` has used its `b_l` shared units (a pristine page, an adopted evictable
     page of `l`, or a retyped one) only `l`'s own cached pages in active huge
     pages may be evicted. A successor page is placed beside its live page;
     when shared units are scarce (fewer pristine pages than leaves) a cached
     neighbour there is evicted rather than splitting the pair over two huge
     pages;
  5. otherwise `Oom { leaf, deficit }`, where `deficit` is the number of
     little pages the exact check says are missing.
- `owner_hint` is advisory and set to the first allocating request; large
  ratios (Qwen3.8 KV: 45 per huge page) make it matter most.
- `can_satisfy(&Demand)` is **exact**. Shared units are huge pages any leaf may
  take: `Pristine` pages and evictable ones. With `free_l` the free slots of
  `l`'s active huge pages, `evict_l` the evictable cached little pages of `l` in
  active huge pages (**excluding the request's own hit pages**: the admission
  query takes the hit's pages as an input, because the claim pins them, so they
  are not evictable supply and a huge page holding one is not evictable either)
  and `S` the number of pristine plus evictable huge pages, a demand `n` fits
  iff `sum_l ceil(max(0, n_l - free_l - evict_l) / ratio_l) <= S`. Shared units
  are fungible across leaves and each leaf's minimum use is independent, so this
  is exact under the page model above. It returns per-leaf shared-unit budgets
  `b_l` (at least that minimum, slack handed out pristine-first), and allocation
  for the demand takes at most `b_l` shared units for leaf `l`, so the order of
  leaves and the interleaving of allocations do not matter (`admit`, `grow` and
  the successor take all allocate under the grant). **Pinned pages** (`SAVING`,
  `LOADING`, export leases, and any page held by a request or lease) are
  excluded from `evict_l`; a huge page containing a pinned page is never
  evictable. An evictable huge page of the demanding leaf is one shared unit
  like any other, not double-counted with its cached pages or its free slots.
  The oracle test in 8.1 agrees exactly with a brute-force allocator on small
  pools, in any leaf order. Admission therefore sees one pool-wide answer
  instead of per-class free counts. Scratch demand (3.7) is charged in the same
  check.
- Fragmentation OOM (all huge pages typed and each partially held) is
  possible and expected, as the Mojo port's tests document. It surfaces
  as `Oom` and the scheduler preempts; `fragmentation()` is exported so it
  can be watched (3.19). With exact geometry the huge pages are coarse
  (hundreds of MiB, 6.1), so each retype evicts a lot of cache and
  fragmentation matters more than in a padded planner; 6.1 quantifies it
  and the GPU matrix measures it.

### 3.7 Per-kind policies

|                                              | Full                                                                                                                    | Window{w}                                                                                                              | Recurrent                                                                  | Scratch                                                  |
|----------------------------------------------|-------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------|----------------------------------------------------------|
| Logical slots                                | `ceil(len/page)`                                                                                                        | same, absolute, null head                                                                                              | 1 live (+1 successor if caching)                                           | 1 per seated request, for its whole life                 |
| Demand for `len` tokens at query start `q`   | `ceil(len/page) - held`                                                                                                 | `ceil(len/page) - max(held_end, ws(q))` where `ws(q) = floor((q - w + 1)/page)`                                        | 0 after admit                                                              | 0 after admit                                            |
| Reclaim                                      | release / preempt                                                                                                       | slots `< ws(min_active_q)` each step, as `reclaim_swa` did (`max/mach/docs/kv-cache.md:791-812`)                       | at release                                                                 | at release or preempt (never evicted while held)         |
| Hit at endpoint `e` pages                    | all of `[0,e)` resident                                                                                                 | `[e - ceil((w-1)/page), e)` resident (MAX's `blocks_in_window`, `cache_params.py:147-155`); depth 0 is always accepted | a checkpoint at exactly `e`, or depth 0 (the zero state, always available) | always (neutral: no hash, never a hit, never blocks one) |
| Commit                                       | full pages below the last slot                                                                                          | same, early commit per chunk (`max/mach/docs/kv-cache-windowed.md:149-160`)                                            | rung publish (5.1)                                                         | never                                                    |
| Offload scope                                | every committed page                                                                                                    | anchor windows only (5.3)                                                                                              | rungs only                                                                 | never                                                    |
| Decode reserve (3.13, starting value in 9.4) | 1 page per running decode row when its last page is full (`ceil((K+1)/page)` under spec decode, `2(K+1)` under overlap) | 1 turnover page (a window leaf frees one as it grows one)                                                              | 0                                                                          | 0                                                        |

Notes:

- Window reservation is `ceil((w-1)/page) + 1` pages, not `ceil(w/page)`: the
  Rust kv-core planner under-reserves by one
  (`rust_kv/kv-core/src/geometry.rs:575` vs `cache_params.py:1046-1048`).
  Unit-tested in `engine-kv` (`pool::`).
- Demand is per step, not per seat: a windowed chunk demands its window
  plus its chunk pages from the shared pool, so the per-class chunk cap,
  `ring_prefill_width`'s KV role and the in-flight reserve all disappear.
- Spec reserve widths (`K+1`, `2(K+1)` under overlap, plus block reach)
  stay the scheduler's (`scheduler.rs:1853-1863`); the manager only sees
  `grow(id, through_token)`.
- **Successor memory cost.** With prefix caching on, a recurrent request holds
  two pages per coupled leaf (live + successor, 5.1), so live-state bytes
  double. For Qwen3.8-27B that is 2 x (72 MiB state + 2.8 MiB conv) about 150
  MiB per running request, 9.6 GiB at batch 64, against a checkpoint pool that
  today is sized separately. It is priced in `KvDemand` at admission, so the
  admission gate and the boot fit check (3.4, check B) both include it and it
  moves concurrency; the page itself is taken lazily when a rung is first due,
  and a failed successor allocation skips that rung and never preempts anything
  (5.1). For K3 (54.3 MB state + 1.9 MB conv per layer set) it is about 112 MB
  per request. The GPU matrix reports concurrency at equal memory against main
  (9.1 step 10).
- **Scratch pages are real pages.** A `Scratch` page is charged in the same
  `KvDemand` as any other leaf (one page per seated request per scratch leaf)
  and counts against the shared pool; it is just never cached, never
  published, and never an eviction candidate while held (3.16 gives the full
  lifecycle).

### 3.8 Prefix index and joint hit

One **prefix index** per replica, a hash map from chain key to entry, records
local residency; dKV residency is asked at admission (4.2), never mirrored.
Each entry also links to its parent (with the
parent slot's generation), first child and siblings, for leaf-block eviction
and lost-prefix demotion (Appendix C); an entry is removed as soon as it holds
no resident page:

```rust
struct Node { key: PageKey, depth: u32,
              local: SmallVec<[(LeafId, LittleId); 4]>,  // resident little pages
              parent: Option<(NodeIdx, u32)>, first_child: Option<NodeIdx>,
              prev: Option<NodeIdx>, next: Option<NodeIdx>,  // siblings
              lru: Option<(Option<NodeIdx>, Option<NodeIdx>)> } // leaf blocks
```

- Keys are computed only by `page-hash` (`hash_page`,
  `hash_page_with_media`), with media spans replayed at every commit
  exactly as today (`max/mach/docs/kv-cache.md:529-536`); no new hash code.
- Hit computation for a request with chain `k[0..n)` (capped at
  `floor((prompt_len - 1) / page)` for the "no 100% hit" invariant,
  `max/mach/docs/kv-cache.md:631-640`):
  1. `cand = n`; for each `Full` leaf, `cand = min(cand, run_from_root)`.
     With no `Full` leaf, `cand = n` (all-windowed models are still refused
     at startup, `max/mach/crates/engine-driver/src/lib.rs:241-311`).
  2. Fixed point: repeat over non-full leaves, setting `cand` to the deepest
     endpoint `<= cand` that the leaf's rule accepts, until no leaf lowers it. A
     min is not enough because lowering `cand` can invalidate another window
     leaf's endpoint (`rust_kv/kv-core/src/prefix_hit.rs:116-167`).
  3. Recurrent leaves accept only depths with a parked checkpoint, so
     `cand` lands exactly on one, replacing `claim_local_capped` and the
     scheduler-side checkpoint lookup (`scheduler.rs:2701-2736`).
  Depth 0 must be accepted by every leaf so the fixed point always
  terminates: for a recurrent leaf it is the zero state (always available,
  restored with a `Zero` op), for a window leaf it is the empty window.
  4. The claim is atomic: pages for `[0, cand)` are referenced (only the
     in-window tail for window leaves), and pages for the first chunk are
     allocated, or nothing changes. All local hit pages of every leaf are
     referenced before any landing, first-chunk, scratch or live page is
     allocated, so an allocation can never evict the request's own hit.
- **With dKV**, step 1-3 run over `local OR tier-present` residency from the
  round's presence masks (4.2), capped at the shallowest depth each leaf's
  loadable run reaches. Window leaves can therefore hit past their window
  whenever the tier holds the endpoint's window; this subsumes window-tail
  restore and `--dkv-over-window-restore`.
- The scan is `O(depth * leaves)` on nodes already in memory and runs once per
  admission; MAX's per-context host-cost lesson (from its Jenga host-overhead
  benchmark) is honored by never walking a request's whole chain per decode
  step: decode commits only the new page.

### 3.9 Eviction

Every cached little page sits in one **value bucket**; victims come from the
lowest non-empty bucket, LRU within it. There is no `Uncommitted` bucket:
unpublished (never hashed) pages are freed immediately, not cached
(`max/mach/docs/kv-cache.md:542-562`):

| Bucket    | Contents                                                                                                                                 |
|-----------|------------------------------------------------------------------------------------------------------------------------------------------|
| `Dead`    | Unreachable: an ancestor's anchor page is gone locally and not in the tier, or a checkpoint whose KV prefix is gone (today's "stale")    |
| `Demoted` | Window-leaf pages slid out of the window outside every anchor window (today's band demotion) and ladder rungs dominated by a deeper rung |
| `Default` | Everything else, one bucket (no priority levels); pages already saved in dKV go first, then LRU                                          |

- **Chain-aware sweep.** When an anchor-leaf (`Full`) page of node `x` is
  evicted and `x` is not tier-saved, three sets are affected, walked through
  `children`: (1) `x`'s **own** pages in the other leaves (other full leaves,
  and the window pages whose endpoint is `x`) move to `Dead`, because a hit
  at `x` or deeper needs the evicted page; (2) every descendant's pages in
  every leaf move to `Dead`; (3) descendants that are currently **held** by
  a request cannot be moved yet, so they are marked and enter `Dead` when
  they are released. Each page dies once, so the sweep is amortized O(1) per
  page. This is the cross-leaf alignment no existing
  manager has (`rust_kv/kv-core/src/pool/block_pool.rs:635-640`).
- **Victim choice between leaves** (3.6 step 4): compare the lowest
  `(bucket, stamp)` cached page of leaf `l` with the lowest-value evictable
  huge page, whose value is the max `(bucket, stamp)` of the pages it would
  drop. Retyping costs every cached page in it; it is chosen only when it
  is cheaper.
- **Pins.** Pages with an in-flight load, save or disagg read are pinned
  and never chosen (`max/mach/docs/dkv.md:395-406`).
- **No retention API.** `KVRetention` (prompt/decode priority and TTL,
  `max/mach/crates/engine-core/src/request.rs:51`) is dropped: no request
  surface sets it today (only `Default`, `request.rs:692`, and the scheduler
  pass-through at `scheduler.rs:2661`), so there are no priority buckets, and
  no TTL heap. The `set_retention` trait method (`traits.rs:1248`) is deleted
  with it. The `Default` bucket is the only eviction class above `Demoted`.

### 3.10 Request lifecycle API

The `pool` module exposes a single-threaded `&mut` engine (`pool::Engine`); the
`engine-kv` adapter wraps it in one mutex as today
(`max/mach/docs/kv-cache.md:99-111`). The scheduler-facing trait in
`engine-core` replaces `SchedulerKVCache` and is roughly a third of its size.
The trait and the value types in its signatures (`KvAdmit`, `Admitted`,
`KvRefusal`, `KvDemand`, `KvStats`, `LeafId`, `KvLease` as an opaque
`Box<dyn KvLeaseHandle>`) live in `engine-core`; `pool::Engine` uses its own
mirror types and the adapter converts (3.1, decision I1):

```rust
pub trait KvManager: Send + Sync {
    // Admission: local + tier probe, joint hit, atomic claim of hit + first chunk,
    // the request's scratch pages and workspace slot. Refuses with
    // KvRefusal::Seats when seated requests would exceed max_batch_size (3.12).
    fn admit(&self, req: &KvAdmit<'_>) -> Result<Admitted, KvRefusal>;
    // Grow to cover `through_token` (exclusive) with active queries from `min_q`.
    fn grow(&self, id: RequestId, through_token: u32, min_q: u32) -> Result<(), KvOom>;
    // Prefill chunk end that lands a recurrent rung, if one is due.
    fn chunk_hint(&self, id: RequestId, want_end: u32) -> u32;
    // Pages whose every token is computed: commit, publish rungs, stage offload.
    fn commit(&self, id: RequestId, tokens: &[u32], computed: u32, phase: CommitPhase);
    // Release or preempt. Returns a lease the caller drops after in-flight work.
    fn release(&self, id: RequestId, why: Release) -> KvLease;
    // Recompute-only: commits full pages into the prefix cache, frees the
    // rest (partial tail, recurrent live pages) and returns the lease.
    fn preempt(&self, id: RequestId) -> KvLease;
    // Per-step device inputs and copy/zero/tier ops for this batch.
    fn build_step(&self, batch: &BatchView<'_>) -> KvStepInputs;
    // Tier completions, failed loads (ids to recompute), finished offloads.
    fn poll(&self) -> KvEvents;
    fn flush_saves(&self);
    // Admission and policy reads.
    fn can_satisfy(&self, demand: &[KvDemand]) -> bool;
    fn demand_for(&self, q: &KvDemandQuery) -> KvDemand;
    fn stats(&self) -> KvStats;              // usage, per-leaf, fragmentation, evictions
    fn resident_prefix_pages(&self, tokens: &[u32], media: &[MediaHashSpan]) -> u32;
    fn reset_prefix_cache(&self) -> usize;   // evicts every unheld cached page; held pages stay published (as MAX)
    // DP: requests are bound to one replica pool at admit.
    fn replica_cost(&self, replica: u32, tokens: &[u32]) -> ReplicaCost;
    // Disagg legs (unchanged semantics, leaf-based ranges). Export leases are
    // pinned pages charged to the request at admission (3.14).
    // (no export page cap)
    fn export(&self, id: RequestId, tokens: &[u32], lease: KvLease) -> KvExport;
    fn import(&self, op: ImportOp<'_>) -> ImportResult;
    fn poll_transfers(&self) -> TransferPoll;
}

pub trait KvDevice: KvManager {
    fn allocate(&self, rt: &mut dyn RuntimeBridge) -> Result<(), KvError>;
    fn leaf_view(&self, leaf: LeafId, device: usize) -> &TensorHandle;
    fn leaf_binding(&self, leaf: LeafId) -> &LeafDeviceBinding; // stride, rows/page, null id
}
```

Request states (`request.rs`):

```text
          admit(local hit)                     grow/commit
 New ───────────────────────────▶ Active ◀────────────────┐
  │ admit(tier hit)                 │  │                   │
  ▼                                 │  └──────────────────┘
 Loading ── poll: landed ──────────▶│
  │  └── poll: failed ─▶ Active (hit rolled back to surviving local depth)
  │                                 │ preempt (commit full pages, release)
  │                                 ▼
  │                     Releasing ──▶ Gone ──▶ re-admitted as New
  │                                      (prefix hit, local or dKV, then recompute)
  ▼ release (Finish|Cancel|Error)
 Releasing (lease held while in-flight forward or save may read) ──▶ Gone
```

**Admission depth.** `admit` may claim a shallower joint hit than
`resident_prefix_pages` reports: claiming the hit pins its pages, which can
leave too little room for the rest of the request. When the pool has no seated
request, it claims the deepest hit under which a maximum-length request still
fits (bisection; depth 0 always fits by boot check B). With other requests
seated it refuses (`NoRoom`) instead, so the scheduler waits rather than
trading cache for admission. The scheduler uses `Admitted.cached_tokens`.

Invariants checked by `pool/invariants.rs` after every operation in tests:
refcounts equal the number of request slots and pins pointing at a page;
every page is in exactly one of free, held or cached; huge-page counters
match their little pages; `held + cached + free == ratio` per typed huge
page; no `Loading` request's pages are published; every published node's
anchor run is resident; a recurrent checkpoint's depth equals
its node depth; null id 0 is never allocated, freed or cached; seated
requests never exceed `max_batch_size`; every seated request holds exactly
one page in each `Scratch` leaf and one workspace slot (when the model has
slot-indexed workspace), and no `Scratch` page is cached, published or in a
chain node; workspace slots are unique and below `workspace_slots - 1`, the
last slot being the reserved padding slot that is never allocated; padded
rows carry id 0 in every recurrent and scratch row table, an all-zero LUT row
in every paged leaf and the padding slot in the PLE index (3.5); no little
page is referenced twice by one request (or one lease); every hit or published
slot's page is the node page for that slot's key; eviction-queue keys equal
the keys derived from page metadata; `dead_pending` only on held pages; a
window slot below `reclaimed` is null; at most one unredirected pending rung
per recurrent group, and a successor whenever one exists.

### 3.11 Kernel and graph interface

Per step, `build_step` returns:

```rust
pub struct KvStepInputs {
    pub cache_lengths: SmallVec<[u32; 64]>,          // one per row, shared by all leaves
    pub max_lengths: [u32; 2],
    pub lut_width: u32,                               // one width for every leaf
    pub luts: SmallVec<[LeafLut; 8]>,                 // paged leaves: [batch * lut_width]
    pub rows: SmallVec<[LeafRows; 4]>,                // recurrent and scratch leaves: [layers * batch]
    pub workspace_slot_idx: Option<SmallVec<[u32; 64]>>, // slot-indexed workspace (PLE only), per row
    pub per_group_dispatch: SmallVec<[DispatchRecord; 8]>,
    pub ops: StepOps,                                 // zero / copy / tier ops, in order
}
```

- `cache_lengths` stays one absolute value per row for every leaf, as the
  kernels assume (`max/mach/docs/kv-cache.md:782-790`).
- **One LUT width for all leaves** (`ceil8(max_pages_per_seq) + 16`), and
  every per-leaf LUT buffer is allocated at that width. This keeps spec
  adapters (global width today) and graph capture correct and removes the
  per-class vs global width mismatch noted in 1.6.
- `page_stride` per group is written once at init and is always the packed
  `-1` (3.4, 3.5).
- `StepOps` replaces `state_slots_to_zero` and `state_copies`
  (`max/mach/crates/engine-core/src/ready_batch.rs:392-442`), and
  `workspace_slot_idx` replaces `state_slot_idx` for PLE only (3.18):
  `Zero{leaf, id}`, `Copy{leaf, src, dst}` (byte ranges inside the arena via
  the existing `copy_tensor_range`, `traits.rs:303`), executed on the compute
  stream before the forward in a fixed order (copies out of live pages,
  then zeros, then copies into live pages), exactly the order
  `apply_state_slot_ops` uses today (`executor.rs:529-543`).
- The PIM keeps its two overlap parities and its per-device fan-out; it now
  indexes by leaf instead of class (`persistent_input_map.rs:543-590`).

### 3.12 Memory budgeting: one knob

```text
pool_bytes = min over devices of
    total * util                       # --device-memory-utilization (default 0.9)
  - resident_after_weights             # measured, as today
  - transient_reserve                  # measured profile, as today
  - workspace_bytes                    # fixed-shape inputs (3.18), computed
arena_bytes = pool_bytes + workspace_bytes
```

- The planner (3.4) turns `pool_bytes` into `(H, M, ratios)`. No seats, no
  per-class split, no priced length, no checkpoint slot count, no windowed
  reserve. Concurrency is bounded by `max_batch_size` (compiled) and by
  `can_satisfy`.
- **Concurrency invariant (permanent).** The number of seated requests (admitted
  and not yet released or preempted: running or `Loading`) is at most
  `--max-batch-size`. A request stops counting as seated at `release` or
  `preempt` (decision I4): its scratch pages stay in the lease, so they are not
  reusable until the lease drops, but its seat and its PLE slot are freed
  immediately (the PLE reuse is safe because the `Zero` is stream-ordered after
  the in-flight forward, 3.14). `--max-num-sequences` is gone, and
  `effective_max_sequences()` already falls back to `max_batch_size`
  (`engine-core/src/config.rs:4492-4498`); its 27 call sites now all resolve to
  `max_batch_size`, and the accessor is deleted in favour of reading
  `max_batch_size` directly. `admit` enforces the cap (`KvRefusal::Seats`), so
  anything sized by `max_batch_size` (the PLE workspace slots, the indexer
  scratch, the capture batch) is safe by construction. The cap also makes
  scratch demand bounded: at most `max_batch_size` pages per scratch leaf held
  by seated requests, plus those still held by leases of released requests,
  which `can_satisfy` counts as held until the lease drops.
- `kv_sizing.rs` and `kv_geometry.rs` are deleted; the transient-reserve
  measurement (`max/mach/crates/engine-core/src/transient_profile.rs`) is kept,
  since it measures activations, not KV.
- PP stages use the same planner (3.15).

### 3.13 Scheduler interface

What the scheduler keeps: request selection, chunking, spec reserve widths,
victim choice and recompute bookkeeping. Backpressure, watermark and
decode-reserve policy
(`max/mach/crates/engine-sched/src/default_scheduling_policy.rs:207-270`) are
folded into demand-based admission (below).

What changes:

- **Admission** asks `can_satisfy` for the request's next-chunk demand plus
  the decode-growth reserve, instead of per-group free counts, per-class
  windowed budgets and `additional_pages_per_group_for`
  (`scheduler.rs:1981-2083,2380-2395`). The decode reserve is an internal
  constant (`DECODE_RESERVE_PAGES` per running decode row, logged at boot,
  starting value in 9.4), not a flag. The three flag families
  (`--enable-kv-backpressure-reject`/`--kv-backpressure-*`,
  `--kv-cache-watermark`/`--enable-kv-cache-watermark`,
  `--enable-kv-decode-reserve`/`--kv-decode-reserve-*`,
  CLI:238-330) are deleted: a request is admitted exactly when
  `can_satisfy(next chunk + decode reserve)` holds, and otherwise it waits
  or, if it can never fit, is refused. The module
  `engine-sched/src/request_kv_admission.rs` (`AdmissionBudget`, `:22`) is
  **deleted**: its flag (`--enable-request-kv-admission`) is gone, and pricing
  a request in `KvDemand` and calling `can_satisfy` lives in the scheduler's
  admission step (`demand_for`); seats and `cap_admission_to_slots` go away.
- **Claim** is `admit`, which returns `cached_tokens`, `loading`, and the
  replica. The two-pass local-then-external claim and the checkpoint
  lookup collapse into it (`scheduler.rs:2606-3139,3150`).
- **Reclaim** of out-of-window pages happens inside `grow`/`build_step`;
  `reclaim_swa`, `reclaim_idle_prefills` and `force_admit_one` are deleted
  (`scheduler.rs:7397,7438-7530`). Freedom from deadlock **and livelock**
  comes from three rules, defined in steps (forwards), not as "nothing is in
  flight" (under `--overlap` one batch is always in flight):
  This subsection is the **single source** for victim choice and the
  progress property; 5.4 refers to it (decision A-M4). Definitions: the
  **head** is the oldest seated request by arrival order, and a preempted
  request **keeps its original arrival order**, which is what barrier
  priority uses.
  1. **Preempt on a stuck head.** If the head cannot `grow`, and no in-flight
     forward's retirement can free enough pages for it (a preempted request's
     pages return only when its lease drops, after the forward that may still
     read them retires), the scheduler preempts a victim (recompute). The
     **victim is the youngest seated request other than the head**, prefilling
     rows included, with **no victim cap** (the `MAX_EXTEND_OOM_VICTIM_PREEMPTS`
     skip of `scheduler.rs:4341-4349,4412`, constant 5 at `:595`, is deleted).
     The head retries after every retire. `can_satisfy` makes the check
     deterministic. The head therefore never loses its seat while any younger
     request is seated.
  2. **Admission barrier (strict head-of-line).** While the head is blocked
     on `grow`, `admit` admits nothing newer, and a preempted request is not
     re-admitted until the blocked head has grown by its next chunk (or, for a
     decoding head, by `DECODE_RESERVE_PAGES` worth of pages) or finished.
     Without the barrier, `preempt` commits the victim's full pages to the
     prefix cache; `can_satisfy` then counts them as evictable, the victim (or
     any newer request) is admitted again, re-claims its own prefix and grows
     into the same OOM, forever. Holding the barrier for a whole chunk rather
     than a single page avoids a one-page-at-a-time cycle in which the victim
     re-admits the moment the head grows one page and the head blocks again;
     that cycle would be progress, not livelock, but it would waste work.
  3. **Alone and stuck.** The head
     **self-preempts only when it is the only seated request**. In that case it
     first waits, without being preempted or failed, until every pin and lease
     that can still free pages has drained (`SAVING`, `LOADING`, export leases
     and lease tails of retiring batches: all excluded from `can_satisfy` but
     transient), bounded by an internal deadline (30 s, the cordon deadline,
     `LOAD_CORDON_DEADLINE`, `engine-dkv/src/manager.rs:41`). Only then does it
     self-preempt, at most `MAX_EXTEND_OOM_SELF_PREEMPTS` times (kept, now for
     this case only, `scheduler.rs:595`), and after that it is failed. A sole
     request is therefore never failed on the first refusal.
  The property test in 8.2 shows that the head completes under adversarial
  arrivals and preemptions, with and without simulated overlap.
- **Recurrent state**: the scheduler no longer owns `StateSlotTable` or
  `StateCheckpointTable`; `clamp_prefill_to_state_boundary`,
  `park_state_checkpoint`, `stamp_state_copies` and the ladder code
  (`scheduler.rs:4537,4613,4695,4748,4857`) are replaced by `chunk_hint`
  and `commit`.
- **Preemption** calls `preempt`, which commits full pages to the prefix cache
  and releases (5.4); there is one mode, recompute. The scheduler requeues the
  request with its tokens as today
  (`max/mach/crates/engine-sched/src/request_manager.rs:1020-1084`).
- **Metrics** read `stats()` (pool usage, per-leaf usage, fragmentation,
  evictions by bucket, retypes, tier bytes).

### 3.14 Concurrency, leases, overlap

- One mutex around `pool::Engine` plus side state, called only from the
  scheduler thread and the executor's step build, as today. Device views
  live in `OnceLock`s outside the mutex (`max/mach/docs/kv-cache.md:99-111`).
- `KvLease` holds detached little pages and a `Weak` to the manager; drop
  frees them under the lock, outside any other lock, preserving the
  existing overlap contract (`max/mach/crates/engine-kv/src/lease.rs:37-60`).
  The one-detach-many-holders rule (overlap, dKV save, disagg export) is
  kept: holders get clones and pages return when the last drops
  (`cache_manager.rs:485-588`).
- **Recurrent and scratch pages are now leased too.** Today state slots are
  released immediately and rely on stream ordering of the zero
  (`scheduler.rs:4926-4940`); under the arena, a recurrent or scratch page can
  be retyped to KV, so it must stay leased until the in-flight forward
  retires. **Workspace slots** (PLE, 3.18) are never retyped, so they keep
  today's semantics: released immediately, with the pending `Zero` ordered on
  the compute stream before the next forward that uses the slot.
- **Export leases.** A disaggregated export holds its pages as a lease of
  pinned pages charged to the exporting request at admission (they count in
  the request's `KvDemand`), not against a separate cap. The
  `--disagg-export-page-cap` fraction is deleted; the pinned pages are not
  evictable until the importer's read completes or the lease expires.
- Lock order is unchanged: executor lock, then runtime lock, both released
  before KV locks (`max/mach/docs/design-principles.md`, invariant 3).

### 3.15 TP, DP, PP, EP

- **TP.** One arena per device; little ids and the pool are device-independent;
  leaf bytes are per-device (heads sharded, MLA and wide-TP heads replicated,
  `max/mach/crates/engine-core/src/config.rs:241-253`).
- **DP.** Each replica gets its own `pool::Engine` and arenas on its
  devices. The logical `r * N + row` page numbering, per-replica free lists
  inside one table, and `ReplicaRoutedConnector`
  (`max/mach/docs/kv-cache.md:476-488`, `replica_connector.rs:31-89`) are
  deleted. DP routing reads `replica_cost`.
- **PP (in scope for PR 2).** The coordinator keeps owning page ids
  (`max/mach/docs/pipeline-parallelism.md:13-18,54-55`), but through the same
  pool as everything else: it runs **one `pool::Engine` per coordinator**
  (`pipeline_main` runs one replica per process, so "per pipeline replica"
  is one engine per coordinator) and that engine replaces `PagePool`
  (`pipeline.rs:197-261`) and `PrefixCache` (`prefix_cache.rs`). The
  coordinator needs no device: it uses only the pure `pool/` module, built
  from the agreed plan with `Plan::from_agreed` (3.4, step 6).
  - **Plan agreement (not geometry negotiation).** Stages hold different
    layers, so each stage runs the planner (3.4) on its own `d_l` and gets its
    own `H_s`, ratios and `M_s`. A page id means the same thing on every
    stage only if the **ratios and `M`** agree. The agreement reuses the
    existing carrier: each stage writes `capacity-{s}.json`, the proposal
    becomes `(ratios, M_s)`, `negotiate_pages` takes the per-leaf min
    (`engine-pp/src/manifest.rs:345-360`) and writes `agreed-pages.json`
    (`pipeline_main.rs:311-323`, `startup.rs:516-545`). The handshake requires
    **identical leaf ratios on every stage**; `M = min over stages M_s`.
    Agreement happens **before allocation**, so each stage allocates exactly
    `M` huge pages; no stage leaves tail pages unused, and each stage keeps
    its own `H_s`. Agreeing on `M` is not negotiating geometry: nothing is
    searched or traded. If the ratios differ, the coordinator **refuses to
    start**, naming the leaf whose ratio differs; a stage that lacks a leaf
    the others have is refused too (`manifest.rs:344` tolerates that today;
    this design does not). The Gemma-4 split is 25 sliding and 5 global layers
    per stage (`max/mach/docs/pipeline-parallelism.md:16-17`), so its ratios are
    identical by construction. M3.1 shares one class between MSA and index-K
    (`manifest.rs:63-66`), which becomes two leaves, one per kind, and must
    pass the same check; a split with an uneven mix across stages can fail
    it, and then the split is changed or PP for that model waits for the
    padding follow-up.
    - Update 2026-10-19: the agreement now accepts ratios that are
      proportional rather than identical, and stage leaf lists that are
      prefixes of the agreed list, so a leaf only the last stage holds (a
      DSpark draft's) can join. A stage whose ratios are a fraction of the
      agreed ones builds its arena at the multiple of `H_s` that gives them,
      and `M` is the minimum at those huge pages. A stage that lacks a shared
      leaf, or ratios no multiple reconciles, are still refused.
      `engine-driver/src/pipeline/agreement.rs` holds the rule, and
      `max/mach/docs/pipeline-parallelism.md` (KV pool) describes it.
  - **Stage-side device adapter (decision A-M1).** Every stage today builds
    a real `KVCacheManager::with_class_pages`, calls `allocate` and gives the
    runner a `Box<dyn KVCache>` (`startup.rs:546-560,612-623`); PR 2 deletes
    those types. A stage instead builds its own arena and leaf views through
    the same `engine-kv` adapter: `UnifiedKvCache` in a **stage mode** that
    takes its `Plan` (truncated to the agreed `M`) and per-step page ids from
    the coordinator and does **no admission and no pool bookkeeping**. The
    stage runner reads `leaf_view` and `leaf_binding` (null id, total pages,
    LUT width) instead of the `KVCache` class accessors `null_page_for`,
    `total_pages_for` and `effective_lut_width_for_class`
    (`pipeline_stage_runner.rs:420-452`).
  - **Stages receive per-leaf little ids**, one LUT per leaf, in
    `PipelinePageTable` (today per class). The stage runner already builds
    absolute LUTs from the page tables it is sent
    (`pipeline_stage_runner.rs:363-365,439-457`), and the stage MEFs take an
    LUT and absolute `cache_lengths`; **the only ring is on the
    coordinator**, `ring[slot % ring.len()]` in `restore_tables`
    (`pipeline.rs:1192-1225`, with `window_begin`). The change is therefore
    coordinator-side id assignment: the per-seat ring (`startup.rs:855`)
    becomes the absolute-LUT window leaf of 3.7 (reclaimed by `grow`, null
    head), and window leaves can now be prefix-shared, which the old PP cache
    forbade. No stage MEF change is possible or needed.
  - **Tier and export go per leaf.** `StageKvTier` keeps its job (a stage
    reports presence and restores, the coordinator takes the joint depth) but
    over `engine-dkv` per-leaf connectors, and the joint depth is computed by
    `pool::hit` over the stages' per-leaf presence masks, so the stage never
    decides. The PP export (`export.rs:242,714`) snapshots per-leaf ranges as
    in 4.3, with the `(leaf, page)` overlap checks replacing the
    `(class, page)` ones (`export.rs:646-676`).
  - **Leases (decision I8).** A coordinator `KvLease` drops when every stage
    has acknowledged retiring the batch, using the existing per-stage retire
    acknowledgement in `engine-pp/src/coordinator.rs` (`Lease` at `:79`),
    keyed by leaf instead of class.
  - **Wire, manifest and config (decision A-M1).** `pipeline.proto`
    (`cache_class` `:156`, `class_pages` `:134,146`, tables "by cache class"
    `:58,76,82`) becomes per-leaf (`leaf`, `leaf_ratios`, `m`); the stage
    manifest (`manifest.rs:37,63-100,238-249`) and capacity files list leaves;
    `PipelineContract.group_classes` in `engine-disagg/src/pipeline.rs`
    becomes the leaf list; `WorkerConfig.class_pages` and
    `PipelineServingConfig.{class_pages,class_windows}`
    (`pipeline.rs:34-63`) become ratios plus `M` and the leaf windows. The
    wire change **bumps `PIPELINE_SCHEMA_VERSION`** (currently 2, so 3 here;
    a coordinator and stage with different versions already refuse each other,
    `engine-disagg/src/pipeline.rs:169`).
  - **Admission.** The four PP flags `--seats`, `--kv-priced-seq-len`,
    `--activation-reserve-gib` and `--prefix-cache` are deleted (7.1; the
    stage sizer `pipeline/startup.rs:458-512,865-900` is replaced by the
    stage planner and the transient profile). `--prefix-cache` is subsumed by
    `--enable-prefix-caching`. `--admission-queue` is **kept with a narrower
    meaning**: the bound on requests waiting for `can_satisfy` (it caps a
    queue, it is not a memory knob); 0 still refuses on arrival with
    `RESOURCE_EXHAUSTED`. The seated cap is the stage MEFs' compiled row
    capacity, the PP analogue of `--max-batch-size` (3.12).
  - **PP fallback (the only documented exception to goal 1 and goal 5).**
    If PP integration proves rough during implementation, it may be deferred
    to a follow-up PR. The old class-based PP path then keeps compiling
    against a **minimal retained shim**: `engine-driver/src/pipeline/
    legacy_kv.rs`, which holds only the manager subset `with_class_pages`,
    `allocate`, the class accessors the stage runner uses (`null_page_for`,
    `total_pages_for`, `effective_lut_width_for_class`), `kv_layout`,
    `transfer_layout` and `group_sliding_windows`, behind a small private
    trait that replaces the `KVCache` trait the runner takes today, plus the
    two remaining uses: `KVCacheManager::new` for `export_config` in
    `engine-cli/src/pipeline_main.rs:391`, and
    `dispatch::compute_num_partitions` for
    `engine-rt/src/pipeline_stage_runner.rs:464` (`dispatch.rs` is kept
    anyway, so that import needs no shim; it may also live in the new
    adapter). **Scope, stated precisely (Rev 3.2, MJ-1):** the shim does
    **not** carry the old connector and export types that the PP stage dKV
    tier and the PP disagg export import: `GroupBlockOps`, `GroupTouchKeys`,
    `KVConnector`, `KvBlockOp`, `ProbedDepth`, `blocks_in_window`,
    `KVConnectorScheduler`, `KVConnectorWorker` and `KVEvent`
    (`pipeline/kv_tier.rs:21-23,327`), and `ExportSnapshot`, `GroupPages`,
    `KVLayout` and `KvTransferConnector` (`pipeline/export.rs:23`). Step 7
    rewrites the dKV and disagg connectors per leaf, so those types are
    deleted. Therefore, **under the fallback, PP's stage dKV tier and PP
    disagg export are REFUSED at boot** with a clear error (PP with
    `--dkv`/tiering or with a disagg export role does not start) until the
    follow-up; a boot test asserts the refusal (8.3). Everything else of PP
    (class-based sizing, `PagePool`, `PrefixCache`, the class-keyed wire at
    schema version 2 and the four PP flags) survives temporarily. The
    alternative, extending `legacy_kv.rs` type by type to carry the old
    connector and export types, was rejected as a much larger shim. 9.1
    step 4 moves the shim code **before** the old manager is deleted, and the
    old manager is deleted only in step 8b (after steps 7 and 8, so every
    commit compiles); step 8a deletes the shim together with `PagePool` and
    `PrefixCache`. Under the fallback the shim, `PagePool`, `PrefixCache`, the
    class-based sizer, the class-keyed wire and the four PP flags survive
    temporarily and **are the only code that does** (the class-based tier and
    export code is deleted or gated off by the boot refusal); step 8a's
    commit series is dropped. On the non-fallback path, steps 7 to 8 keep PP's
    tier and export building until 8a through the same boot refusal (a
    temporary feature gap inside the PR series), which 8a then lifts.
    Nothing else in the design depends on that choice; `pool/` already
    serves the coordinator interface. The decision is recorded in 9.3
    (item 13) and the deletion list marks the PP rows as conditional (7.2).
- **EP** at DP 1 does not touch KV
  (`max/mach/docs/expert-parallelism.md:181-182`).

### 3.16 Speculative decoding

- Draft groups are their own leaves (3.3); Qwen MTP's draft group no longer
  shares the target's class, so it gets its own LUT and the
  `pages_for_in_group` indirection in `make_spec_kv_metadata`
  (`gemma_mtp_spec_step_executor.rs:2911-3088`) becomes a per-leaf LUT read.
- **Per-group metadata.** Every group is an independent leaf, so spec
  executors must build per-group metadata instead of building one
  `kv_metadata` and copying it to each group
  (`qwen_mtp_spec_step_executor.rs:2507-2559`); likewise the Gemma, M3 and
  DSpark adapters. Python MTP/DFlash draft graphs are not yet confirmed to
  make no equal-page-id assumption; verified during implementation (9.2).
- No physical rollback of rejected drafts, unchanged
  (`max/mach/docs/kv-cache.md:1023-1035`).
- **Spec shadows and the spec ring are `Scratch` leaves in the slab.** The
  Python MAX serve manager is the reference for the mechanism, and the owner
  wants mach to match it: a `scratch` leaf "draws from the same page pool as the
  others, so its bytes stay fungible with theirs and admission counts them, but
  it carries no hash and so takes no part in prefix hits, commits, eviction
  order or an external tier"
  (`max/python/max/nn/kv_cache/cache_params.py:108-118`). Its coordinator
  draws one block per request on the first `grow`, frees it at `release`, and
  nothing in between moves it ("its id is stable for the request's whole life",
  `scratch_coordinator.py`, class `ScratchKVGroupCoordinator`); a scratch region
  is addressed like a recurrent one, one row per layer (`ScratchKVLeafRegion`,
  `cache_params.py:1173-1190`, `RecurrentStateRegion.scratch` at `:1081-1090`),
  and the Qwen3.5 verify ring is declared that way
  (`qwen3_5/state_cache.py:196-270`). Draft models are children of the same
  cache tree and slab (`MultiKVCacheParams`, `cache_params.py:3270-3300`). MAX
  does not cover Flash-Next's MTP shadow, and K3's DSpark path has none to
  cover (its rollback is a verify ring); mach applies the same mechanism to
  that shadow.
  - **Which leaves.** The leaves exist only when the run needs them, known at
    boot from the spec config and the MEF sidecar: Qwen3.8 (ring is its only
    rollback mode) gets a `rec.ring` scratch leaf and no shadow
    (`qwen_mtp_spec_step_executor.rs:144-147,518,2350-2354`); Flash-Next MTP
    gets a `rec.state.shadow` scratch leaf (the conv leaf takes no shadow, the
    verify only reads its window, `qwen_mtp_spec_step_executor.rs:98-105`).
    Each scratch leaf has
    the same page bytes as the live leaf it shadows (ring: 3.4), so it adds
    nothing to the LCM.
  - **Lifecycle (per request, not per step).** The scratch pages of a request
    are allocated in `admit`, atomically with its first chunk and its live
    pages, and freed in `release` or `preempt` through the `KvLease`.
    Per-request was chosen over per-step because (1) the pages' content is dead
    after each verify but the bytes cannot be shared across requests mid-flight,
    so a per-step scheme would need `max_batch_size` pages anyway and would put
    an allocation that can fail on the step path; (2) a stable id makes the
    row-id table constant for the request's life; (3) it is MAX's choice. The
    cost is bounded: at most `max_batch_size` pages per scratch leaf held by
    seated requests (3.12; plus the lease tail of released requests, which
    `can_satisfy` counts as held), no more than today's batch-indexed shadow,
    and fewer when the engine is not full. A request holds its scratch pages
    during prefill too, which keeps decode growth from ever failing on scratch.
  - **Accounting.** One page per scratch leaf per seated request is part of
    the request's `KvDemand` at admission and of the boot fit check
    (3.4, check B). Scratch pages count in `max.kv.leaf_pages{leaf,active}`
    and never in cached or evictable counts.
  - **Eviction rules.** None: a held scratch page is never a victim, is never
    cached (release returns it to the free list, not a bucket), is not
    offloaded, and is not in any chain node. A huge page typed to a scratch
    leaf returns to `Pristine` when its last scratch page is freed, then is
    fungible again. Request-aware placement packs one request's scratch
    pages with its neighbours' (the first allocating request is the
    `owner_hint`), but a long-lived request can pin a mostly empty scratch
    huge page; the fragmentation gauge shows it (6.1).
  - **Overlap and leases.** Scratch pages are leased like KV pages: after
    release they stay owned by the `KvLease` until the in-flight forward that
    may read or write them retires, so a retyped huge page cannot be overwritten
    by a late verify. Forwards N and N+1 of one request reuse the same scratch
    page; they are ordered on the compute stream, and the verify of N+1 writes
    its shadow or ring records before reading them, so no double buffer is
    needed. `ScratchInit` defaults to `None` for the ring and the shadows (the
    graph writes before it reads); PR 1a and PR 1b verify this against each
    graph, and a leaf whose graph reads before it writes declares `Zero`, and
    mach emits `Zero{leaf, id}` at admission (decision I9).
  - **Addressing (resolves M2).** Scratch leaves are bound like recurrent
    leaves: a pool view plus a `[num_layers, batch]` row-id table, built by
    `build_step` from each request's **scratch page id**
    (`row(id, layer) = id * num_layers + layer`), never from the batch position
    and never from the live-state page id. The Qwen ring's own row-id table
    (`qwen_mtp_spec_step_executor.rs:144-147,518,2350-2354`) and the DSpark
    shadow row tables use this one builder. **Padded rows** (capture replay,
    spec capture) take little id 0 in every scratch and recurrent row table
    (3.5). `step_inputs.rs` asserts that, for a batch in which the requests are
    permuted between two steps, each request's ring and shadow row column is
    unchanged (batch-order independence), that no scratch id equals a live id in
    the same leaf, and that padded rows are all id 0.
  - **Graph changes (PR 1a, PR 1b; rewritten in Rev 3.1, A-M2).** The
    Qwen3.5/3.8 family needs no shadow graph change, because it is **ring
    only**: `unified_mtp_qwen3_5/` has no shadow input, only the live pools,
    their row ids and `ring_row_ids`
    (`max/python/max/pipelines/architectures/unified_mtp_qwen3_5/spec_state.py:
    77-94`, `inputs.py:45-49`). The only live shadow graph is Flash-Next's
    MTP (its `state_rollback.py`). It
    writes the snapshot **compactly** (`buffer_store_slice(0..batch)`) and
    reads it back in the verify with an in-graph `slot_idx = arange(batch)`,
    which is batch-position addressing. The change:
    1. replace the in-graph `arange(batch)` with a new `[num_layers, batch]`
       **shadow row-id graph input**;
    2. turn the compact snapshot write into a **scatter by row** into the
       shadow pool;
    3. turn the copy-back and the verify read into a **gather by row**.
  Today the shadow is addressed by batch position (`executor.rs:3958-3961`,
  "the verify indexes the shadow pools by batch position";
  `kv_sizing.rs:762-770`, "one slot per batch row"), and the Qwen ring has
  its own row table over the live slot space (`kv_sizing.rs:745-757`,
  `config.rs:685-694`). PR 1a does the Flash-Next MTP graph; the K3 DSpark
  graph and executor PR 1b targeted were removed with the graph-API K3, and
  the K3 DSpark path uses a verify ring instead. The Qwen3.8 ring export
  needs mach changes only (it is already row-addressed), including making
  the Qwen MTP executor **refuse a sidecar that does not declare
  `recurrent_state_rollback = "ring"`** (an absent key is today's snapshot
  default, `qwen_mtp_spec_step_executor.rs:426`, and is refused with a
  message asking for a republished MEF); there is no snapshot mode and no
  `rec.state.shadow` leaf for this family. Against today's manager, PR 1a
  and PR 1b keep the shadow pool at `max_batch_size` rows and fill the new
  row table with `row = batch_pos * num_layers + layer` (the same
  addressing as today), so behaviour and memory are unchanged (decision I7);
  PR 2 changes only the filler, to `scratch_id * num_layers + layer`, with
  no further graph change.
- The device-side `cache_lengths` bump under spec overlap
  (`max/mach/docs/overlap-scheduling.md:293-323`) is unaffected: lengths are
  still one value per row.

### 3.17 Multimodal

Media identity enters only the hash (`page-hash::hash_page_with_media`), so
leaves are unaffected. Vision inject buffers are workspace (3.18); the host
`VisionEmbeddingCache` is not KV and is untouched.

### 3.18 Fixed-shape workspace (not leaves)

Removed with the PLE windows' move onto leaves (#104138); kept as the record of
the original design.

Some device inputs have a first dimension compiled into the MEF and cannot live
in a fungible pool. They are carved once from the arena tail and counted in the
same budget. After this revision the list is only what genuinely cannot be
paged; the spec ring, the Flash-Next MTP shadow and K3 DSpark's shadows are
**no longer workspace**: they are `Scratch` leaves in the slab (3.16). Each
remaining item, re-examined:

| Workspace                        | Size today                                                                    | Source                                                 | Why it cannot be a leaf                                                                                                                                                                                                                                           |
|----------------------------------|-------------------------------------------------------------------------------|--------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Indexer score scratch (M3, M3.1) | per compiled batch, one set per persistent input set (two under overlap), f32 | `max/mach/crates/engine-core/src/kv_sizing.rs:785-814` | Step-local activation scratch: written and read inside one forward, no per-request lifetime, no prefix or eviction semantics, and its first dimension is the compiled batch. A page per request buys nothing; it is closer to the transient reserve than to cache |
| Vision inject buffers            | `--max-image-embedding-rows` rows of `[hidden]` bf16 plus `[rows]` i32        | `kv_sizing.rs:772-783`                                 | A staging buffer for the batch's image embeddings, indexed by token position and consumed within a step; its row count is a global cap, not a per-request quantity                                                                                                |
| PLE windows (Qwen3.8-Flash-Next) | per slot, TP1; no pooled form yet (its `state_cache.py`)                      | `state_pool.rs:349-369`                                | Per-request persistent state, but the MEF indexes it by `slot_idx` into a compiled first dimension; a pooled (row-id) form needs a graph change that is a follow-up                                                                                               |

**Decision (Q1, revised, owner 2026-10-13).** There is no exception to goal 1
for recurrent state, speculative shadows or the spec ring. Prerequisite PR 1a
(Qwen family) (9.0) moves Qwen3.8-Flash-Next (base and MTP) from the
per-layer recurrent ABI to the pooled one, and moves the Flash-Next MTP shadow
to row-id addressing; the Qwen3.8 spec ring is already row-addressed. PR
1b's K3 half targeted the graph-API K3, since removed; the ModuleV3 K3
already uses the pooled ABI and a verify ring. So **all recurrent live
state, all spec shadows and the spec ring for every model are fungible
leaves**. The per-layer ABI support code
(`engine-kv/state_pool.rs`, the per-layer wiring in `persistent_input_map.rs`
and `config.rs`) is deleted in PR 2. Prefix reuse for K3 and Flash-Next follows
the registry flags (K3 refuses it today, `model_registry.rs:704-705`, with
`state_prefix_match: false` at `:709`; Flash-Next's is not claimable,
`model_registry.rs:1052-1062`) until their rungs are enabled there.

**What replaces `StateSlotTable` and `state_slot_idx` (B2).** PLE is the one
slot-indexed input that remains. It needs a slot that lives as long as its
request does, so a batch position will not do. PR 2 deletes `StateSlotTable`
(`engine-core/src/state_slots.rs:45`), `state_slot_idx` and
`state_slots_to_zero`, and replaces them with a small **workspace slot
allocator** in `pool::scratch`, part of `pool::Engine`:

- It hands out slots in `[0, workspace_slots - 1)` with `workspace_slots =
  max_batch_size + 1`, one per seated request, only for models whose `KvSpec`
  declares slot-indexed workspace (Flash-Next). **The last slot
  (`max_batch_size`) is a reserved inert padding slot that is never
  allocated**: padded batch rows of graph-capture replay and spec capture
  index it, so they can never alias a live request's PLE slot (A-M3, 3.5).
  Allocation happens in `admit` and cannot fail: seated requests never exceed
  `max_batch_size` (3.12).
- A slot is released at `release` or `preempt` and may be reused by the next
  admit immediately. Workspace is never retyped, so slots are **not leased**
  (3.14): **every allocation emits `Zero{workspace, slot}`**, not only a
  reuse, because warmup and capture dirty slots; it is ordered on the compute
  stream before the first forward that uses the slot, exactly the zero
  `StateSlotTable::claim` arms on every claim today (`state_slots.rs:
  109-115`).
- The step input is `workspace_slot_idx` (`[batch]`, built from each
  request's slot), replacing `state_slot_idx` for PLE only. `StepOps` carries
  the zero, and `StateCopy` is deleted (PLE has no checkpoints).
- `LeafKind::Scratch` is used by the spec shadows and ring (3.16), and the
  slot allocator is separate from it because PLE's addressing is by slot, not
  by row id.

PR 1a has two mach-side items the doc previously understated: today's
`StatePoolSlots::pooled_from_devices` sets `num_ple_layers: 0` ("PLE has no
pooled form here ... a PLE model keeps `packed_with_ple`",
`engine-core/src/config.rs:1237-1263`), so a **pooled + PLE layout does not
exist** and PR 1a adds a `StatePoolLayout` variant, PIM wiring and sizing for
it, against today's manager (9.0).

### 3.19 Telemetry

Replace `max.cache.class_usage`, the checkpoint slot gauges and band counters
with: `max.kv.pool_bytes`, `max.kv.huge_pages{state}`,
`max.kv.leaf_pages{leaf,state}`, `max.kv.fragmentation` (typed huge pages not
full / typed), `max.kv.retypes{from,to}`, `max.kv.evictions{leaf,bucket}`,
`max.kv.dead_sweep_pages`, `max.kv.prefix_hit_tokens{source=local|tier}`,
`max.kv.rungs{event=publish|restore|evict}`, `max.kv.preempt`,
`max.kv.tier_bytes{dir,leaf}`. The instrumentation doc is updated in the same PR
(`max/mach/docs/instrumentation.md`).

## 4. dKV integration

### 4.1 What stays and what moves

| Piece                                                                                              | Today                                                                | New home                                                                         |
|----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------|----------------------------------------------------------------------------------|
| Transport, NIXL agents, Tokio runtime, `block_on_unnested`, heartbeats, attach pumps, orphan drain | `max/mach/crates/engine-dkv/src/manager.rs`, `groups.rs`             | stays in `engine-dkv`                                                            |
| Load breaker (`--dkv-load-timeout-ms`, threshold 3, cooldown 10 s)                                 | `max/mach/crates/engine-dkv/src/breaker.rs:30-56`                    | stays                                                                            |
| Cache hint passthrough                                                                             | `max/mach/docs/dkv.md:221-276`                                       | stays (`KvAdmit::hint`)                                                          |
| Joint reconcile (`residency_views`, `reconcile_views` over `kv_core::longest_joint_residency_hit`) | `groups.rs:1321-1405`                                                | **moves to `engine-kv::pool::hit`** (one algebra for local and tier hits)        |
| Cordon, deferred publish, rollback, drain-before-free                                              | `cache_manager.rs:726-729,1946-1996`; `max/mach/docs/dkv.md:382-406` | **moves to `engine-kv::pool::tier`** as a state machine; the adapter executes it |
| Class fan-out (`fan_out_groups`, `group_class`)                                                    | `directory.rs:59-61,804-821`                                         | deleted: one connector per leaf, ops are per leaf                                |
| DP routing                                                                                         | `replica_connector.rs:31-174`                                        | deleted: one connector set per replica pool                                      |

`engine-kv` defines the seam `pool::tier` plans against and `engine-dkv`
implements:

```rust
pub trait TierBackend: Send + Sync {
    /// One batched lookup per leaf; returns per-entry presence masks, never depths.
    fn lookup(&self, round: &[TierLookup<'_>]) -> TierLookupResult;   // breaker inside
    fn post_loads(&self, plan: TierLoadPlan) -> TierPosting;           // H2D, non-blocking
    fn post_saves(&self, saves: &[TierSave]) -> TierPosting;           // D2H, coalesced per leaf
    fn poll(&self) -> TierCompletions;                                 // landed / failed handles
    fn touch(&self, keys: &[TierKey]);
    fn set_hint(&self, id: RequestId, hint: Arc<[u8]>);
    fn request_finished(&self, id: RequestId);
}
```

This keeps dKV "dumb" in MAX's sense (presence masks in, exact loads out;
`max/docs/internal/max-serve/kv-cache.md:229-276`): every shape decision is
in `pool`, so the tier logic is testable with a mock backend.

### 4.2 Admission with a tier

1. `admit` computes the local joint hit (3.8) and the chain keys past it.
2. If keys remain, the request joins this tick's **lookup round**: one
   batched lookup per leaf (as today, DISTINF-443), carrying hints.
3. On answer, the joint fixed point reruns over `local OR present`, capped
   at each leaf's loadable run. A window leaf asks only for its window at
   candidate endpoints and a recurrent leaf only for rung depths, so the old
   two-round over-window restore becomes: round 1 asks full leaves for the
   whole chain and every other leaf for the depths it can serve; if the
   joint drops because a window or rung is missing at the full leaves'
   depth, the `pool` re-asks for the next lower anchor in the same round's
   presence data before falling back (no second network round in the
   common case).
4. A load is posted only if it is worth it: estimated load time (bytes /
   measured H2D bandwidth) below estimated prefill time for the same tokens
   (warmup-measured tokens/s). This encodes the doc's NVFP4 finding that a load
   can cost more than it saves (`max/mach/docs/dkv.md:592-595`).
5. The claim allocates little pages for the loaded range and the first
   compute chunk atomically, records the request as `Loading`, and returns
   `cached_tokens` = joint. Pages being filled are pinned and unpublished.
6. `poll` on landing publishes the nodes (deferred publish); on failure or the
   30 s cordon deadline (`engine-dkv/src/manager.rs:41`) it rolls back to the
   surviving local depth and returns the id to recompute, exactly the scheduler
   contract of `finish_pending_loads` (`scheduler.rs:3472-3510`).

A refused or failed tier hit is served as a miss at the local depth, never
as a shorter tier hit, because a window leaf's run need not end at a
shallower depth (`jenga_block_manager.py:751-764`).

### 4.3 Data plane geometry

- **One dKV connector per leaf.** `GroupSpec { id: leaf ordinal + 1,
  block_bytes: d_l, recency }` for every cacheable leaf (every leaf except
  `Scratch`) is advertised in each handshake (the server sizes one slab
  around all groups, `client_api.proto:222-320`), with `owner_group_id` =
  this leaf.
- **Buffer unit per (leaf, shard):** `ptr = arena_ptr`,
  `len = (1 + M) * ratio_l * d_l = (1 + M) * H`,
  `total_num_pages = (1 + M) * ratio_l`. Verified: dKV supports sub-range units
  with a small change. Mach builds `DkvDeviceBuffers`
  (`max/mach/crates/engine-dkv/src/config.rs:18-55`) from leaf views
  (`ptr = arena_base + offset`, `len = leaf bytes`) instead of whole tensors,
  and `dkv-connector` addresses blocks as `ptr + block_id * stride`
  (`dkv/dkv-connector/src/config.rs:154-200`), which is `d_l`, so dKV addresses
  little pages directly. There is no padding: every transferred byte is page
  content.
- **Leaf units overlap each other.** Every leaf's unit spans
  `[0, (1 + M)*H)`, so the units of different leaves coincide,
  not just their container. `dkv-fabric` rejects any registration that
  overlaps an existing one without being covered by it
  (`dkv/dkv-fabric/src/fabric.rs:742-763`). Arena-first registration (below)
  is therefore mandatory, and it is mandatory for **both** `engine-dkv` and
  `engine-disagg`: `engine-disagg/src/nixl.rs:81-86` registers each group's
  range with `ensure_vram_registered`, so under the new layout it must
  register the arena once and let leaf ranges be no-ops.
- **Block ids** are little ids, `u32` on the wire
  (`dkv/dkv-connector/src/connector.rs:2177,5864`); checked at boot
  (`(1 + M) * ratio_l < 2^32`, 3.4).
- **Registration (requirements).**
  1. The whole arena is registered first, once per device, through
     `fabric.ensure_vram_registered`. The fabric no-ops for sub-ranges covered
     by an existing registration but
     **rejects a sub-range registered before its container**
     (`dkv/dkv-fabric/src/fabric.rs:369-380,742-763`).
  2. That registration happens **before any handshake**
     (`max/mach/crates/engine-dkv/src/bridge.rs:27-48`); only then are the
     per-leaf connectors built over leaf sub-ranges. `engine-disagg` follows
     the same order.
  3. **The arena is not a single CUDA allocation.** Mach KV memory is a
     sub-range of MLRT's **CUDA VMM arena**, which maps each granule
     separately, and `alloc_gpu_tensor_on` cannot promise one allocation for
     a ~100 GB arena. Under UCX's default (`auto`), UCX registers the
     *mapping* extent, so a unit that spans several mappings fails to
     register (`dkv/dkv-connector/src/vram.rs:6-14,42-48`). The connector
     already detects split units and refuses them (`vram.rs:95-108`); mach
     keeps that refusal (no new boot assertion on allocation count) and
     documents the two remedies: `UCX_CUDA_COPY_REG_WHOLE_ALLOC=off`
     (registers the whole range via dmabuf; needs dmabuf support) or
     `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM=0` (a single allocation).
     **Every leaf unit spans the whole arena**, so under VMM with UCX's
     default setting one of the two remedies is effectively **mandatory** for
     dKV: without it no arena layout registers. Disaggregation instead
     registers one NIXL region per CUDA allocation and needs neither (see
     "Prefill/decode reads the VMM arena" in the deviations). The
     serving docs name the remedy next to the dKV and disagg flags, and the
     refusal message names it. Disagg accepts only the VMM one: a same-host
     GPU-to-GPU read of a dmabuf-registered VMM range moves wrong bytes
     (Appendix C).
  4. **Who registers the arena (A-m7).** `register_on_fabric`
     (`engine-dkv/src/bridge.rs:27-48`) iterates units only, and neither
     `DkvDeviceBuffers` nor `TransferLayout` has an arena field. Both gain
     `arena: (ptr, len)` (one per device), filled by the driver at bring-up
     from the `engine-kv` adapter. `register_on_fabric` registers the arena
     first through `ensure_vram_registered`, then the units, which are no-ops;
     `engine-disagg` does the same from `TransferLayout.arena` at
     `nixl.rs:81-86`.
  5. **The no-fabric path.** `DkvAgent::Own` (`bridge.rs:341-348`,
     `groups.rs:566`) registers each group's units in its own agent, so
     overlapping leaf units would be registered separately. Decision: arena
     layouts **require the fabric**; dKV bring-up without a shared fabric is
     refused at boot with a message naming the cause, and a test asserts the
     refusal (8.3).
  Tests cover all three for **both** `engine-dkv` and `engine-disagg` (8.3).
- **Replication.** `is_mla` becomes per-leaf `replicated_across_tp`: MLA
  latent and the M3 indexer K leaf collapse to one participating shard and
  broadcast; sharded leaves emit one key per shard
  (`max/mach/docs/dkv.md:336-366`).
- **Recurrent leaves** are not dKV groups yet (see "dKV has no
  recurrent-state support" in the deviations): rungs stay on the device, and a
  hybrid's tier hit reaches only as deep as a device-resident rung.
- **`kv_config_hash` v4** folds leaf kinds, `d_l`, `ratio_l`, row bytes,
  dtypes and page size (`max/mach/crates/engine-driver/src/lib.rs:798-965`).
  Shares from older engines are purged on first connect (CLIN-1474
  behavior). The purge is approved (Q5); rollout note in 9.2.
- **dKV server packing granularity (not a server code change).** The
  server's G1 page is `lcm(block_bytes)` across groups
  (`dkv/dkv-server/src/store/facade.rs:5021-5028`). With this design the
  advertised `block_bytes` are the leaf pages, so that LCM becomes up to `H`
  (466 MiB for K3 at TP8, with recurrent blocks of 54 to 72 MiB), far coarser
  than today's. This is correct but changes how the server packs. The rollout
  note adds a server-side sizing check: each tenant's store must hold at
  least a few G1 pages (a handful of `H` per tier) before enabling dKV for a
  model, or the server's own page conversion wastes memory.
- **DP.** One connector set per replica over that replica's arenas, same
  tenant and leaf ids, so replicas mint identical keys
  (`max/mach/docs/dkv.md:358-366`).

### 4.4 Correctness invariants kept

Cordon until resident; publish only after landing; failed load means
rollback and recompute; retain a round until every handle is terminal;
drain an in-flight load and wait for posted saves before a page is reused
(now including recurrent pages and retyped huge pages); every fault
degrades to a miss. These are the bullet list in `max/mach/docs/dkv.md:382-406`
re-stated as `engine-kv::pool::tier` invariants and checked by the invariant
checker against a mock backend (section 8). The cordon deadline rolls the
request back at once, but the load's landing pages stay pinned and tracked
until the backend reports the handle terminal; a late success publishes them
as an orphan.

### 4.5 What this lifts

- `state_external_tier_unsound` and the refusal in
  `max/mach/crates/engine-core/src/config.rs:4033-4051`: a tier hit on a hybrid
  now lands exactly on a rung depth, so the recurrence never skips tokens.
- The "full-attention class required for the data plane" gate
  (`max/mach/crates/engine-driver/src/lib.rs:566-597`) stays only as the
  all-windowed refusal; every model that serves today can attach dKV.
- `--dkv-over-window-restore` and `--dkv-offload-stride-windows` are
  deleted; their behavior is the default policy (4.2, 5.3).

## 5. Checkpointing and offloading

### 5.1 Recurrent checkpoints as pages

Data structures (`engine-kv::pool::recurrent`):

```rust
struct RecurrentState {           // per request, per coupled recurrent leaf pair
    live: [LittleId; 2],          // conv, state: the pages the graph writes
    successor: Option<[LittleId; 2]>, // priced in demand; taken lazily when a rung is first due
    pending: Option<PendingRung>,     // a stamped-but-unretired rung (stamp/retire machine below)
    depth_tokens: u32,            // tokens the live state has consumed
    last_rung_pages: u32,
    rung_budget: RungBudget,      // derived, not configured (5.2)
}
```

- **Fresh request:** allocate `live` (the `successor` is priced in the
  admission demand but taken lazily, below), emit `Zero` ops for
  `live` before the first forward (today's pending zero,
  `max/mach/crates/engine-core/src/state_slots.rs:109-216`).
- **Restore:** the hit lands on a rung node `e`; allocate `live`, emit
  `Copy(rung -> live)` before the first forward. The rung stays shared and
  immutable.
- **Publish a rung at a page boundary** (MAX's live/successor scheme,
  `recurrent_coordinator.py:312-366`, re-implemented) as a **two-phase
  stamp/retire machine**, because under `--overlap` forward `N+1` is stamped
  before `N` retires. Today the same split exists as `stamp_state_copies`
  (`scheduler.rs:4695`) and `commit_state_copies` (`:4748`).
  - **Stamp of forward `k`** (`build_step`, scheduler thread). For prefill
    chunks and non-speculative decode, the end depth of `k` is known at stamp.
    If it lands on a page boundary and the rung policy (5.2) says publish,
    `build_step` takes the `successor` pages now (lazily); if that allocation
    fails even after eviction, the **rung is skipped and nothing is
    preempted**, and the live pages simply keep being written. Otherwise `k`
    writes `live` (page `A`) as usual and the request records
    `pending = {rung: A, depth, forward: k}`.
  - **Stamp of forward `k+1`**, possibly before `k` retires. It sees
    `pending`, redirects: `live := B` (the successor), emits
    `Copy(A -> B)` ordered on the compute stream after `k`'s forward and
    before `k+1`'s, and clears `successor`. `k+1` thus writes `B` while `A`
    is no longer written by anyone.
  - **Retire of `k`** (`commit`, after the forward retires, never at stamp
    time, `max/mach/docs/recurrent-state.md:116-119`). If `k` succeeded and the
    pairing invariant holds, `A` is **published** as the rung under
    `chain_key[depth/page - 1]` (zero copy) and becomes an immutable shared
    cached page. If the pairing invariant fails, `A` is released instead.
  - **Rollback of `k` after `k+1` was stamped.** Removed: a launch error now
    exits the engine, so a stamped forward always runs and retires.
  - **Under speculative decode** (MTP, DSpark) the accepted length varies, so
    a verify lands on a page boundary only occasionally, and which verify is
    not known at stamp, too late to redirect `k+1`. Decode-time ladder rungs
    and the terminal rung are therefore **best-effort** for spec hybrids.
    "Known at stamp" is treated as true **only for non-speculative rows**
    (decision I10). For spec rows, mach publishes only the prompt-end and
    prefill rungs, plus a terminal rung at the retire-on-release when
    `depth_tokens % page_size == 0` (no redirect needed then, since nothing
    follows). Prompt-end and prefill ladder rungs are unaffected
    (prefill is not speculative). A later refinement may snapshot at the last
    page boundary crossed inside a verify when the ring rollback export keeps
    enough records; it is not in this PR.
- **Pairing invariant:** a rung is published only if the full leaves have
  committed at least `depth` pages; otherwise the rung page is released
  (`max/mach/docs/design/state-checkpoint-ladder.md`, invariant 1).
- **Chunk alignment:** `chunk_hint(id, want_end)` returns the deepest due
  rung boundary inside the chunk, replacing
  `clamp_prefill_to_state_boundary` (one extra sub-page forward, as today).

### 5.2 Rung policy (replaces slots, stride and max-rungs flags)

Rungs are cached pages that compete in eviction, so the policy only decides
which boundaries are worth a copy:

- **Prompt end** (the deepest page boundary strictly below `prompt_len`, so
  that an identical resubmission, capped by the "no 100% hit" rule of 3.8,
  can land exactly on it): always, published
  with the right to demote shallower rungs of the same chain to `Demoted`
  (today's ladder prune, `max/mach/docs/design/state-checkpoint-ladder.md`),
  except at entries with more than one child: a branch point's rung serves the
  other branches, which this prompt's rungs do not.
- **Aligned prompt end**: when `prompt_len` itself is a page boundary, a rung
  at that full depth too, so the next turn of a conversation (the prompt, the
  reply and a new message) hits every page of it rather than one page short.
  It demotes nothing.
- **Terminal rung** at the deepest boundary **of the retired depth** at
  release or preemption: always when the live state sits on a boundary (it
  may sit in generated tokens, so it demotes nothing); a forward still in
  flight never contributes to a terminal rung; best-effort under spec decode
  (5.1).
- **Ladder rungs** every `R` pages, with `R` derived:
  `R = max(1, ceil(state_bytes / (alpha * full_leaf_bytes_per_page)))`,
  `alpha = 1`: a rung costs no more than the KV it makes reusable. For
  Qwen3.8-27B (state 75.5 MB + conv 2.9 MB vs 8 MiB FP8 KV per page) that is
  `R = 10` pages (2,560 tokens). Anchor rungs at multiples of `4R` are never
  demoted, preserving in-prefix divergence fallback.
- Value: rungs sit in the `Default` bucket like KV; a rung whose
  KV prefix dies goes to `Dead` via the chain sweep, which replaces the
  checkpoint pool's "stale first, then coldest" eviction
  (`max/mach/docs/recurrent-state.md:131-150`).

### 5.3 Offload policy (dKV)

Write-through at commit, coalesced per leaf per step, flushed at the end of
`advance` as today (`scheduler.rs:6494`):

| Leaf kind                                  | What is saved                                                                                                                                                                                                                                                                                                                                                                          |
|--------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Full (incl. MLA, MSA, indexer, draft full) | every newly committed page                                                                                                                                                                                                                                                                                                                                                             |
| Window                                     | pages of **anchor windows**: the window ending at the prompt end, at each rung depth, at the terminal depth, and every `S` tokens, with `S` derived so window-leaf save bytes do not exceed full-leaf save bytes (Gemma-4-31B: about 11 windows; replaces `--dkv-offload-stride-windows`, default 8); until `S` is derived (step 7) the implementation uses the interim value `S = 2W` |
| Recurrent                                  | every published rung (both coupled pages)                                                                                                                                                                                                                                                                                                                                              |
| Scratch                                    | never                                                                                                                                                                                                                                                                                                                                                                                  |

As implemented, anchor windows differ (Appendix C, Pool): no decode-rung
window; the branch-point window is anchored, the terminal window is `Default`
without being one, and neither is written through, so both reach the tier only
by save-before-evict. One `S = 8 * max W` serves every cacheable window leaf
while saves can be staged, and a byte-priced local stride applies when no tier
can save.

**Save-before-evict.** Once per step, before admission, the adapter calls
`stage_eviction_saves(budget)`, which pins the next `budget` lowest-value
`Default`-bucket pages per leaf that are not yet saved (dead, demoted,
already-saved and failed entries do not use the budget) and queues their
saves; eviction itself never pins (pinning inside allocation would make
`can_satisfy` unsound). It is not called while the head request is alone and
stuck, because it would pin exactly the victims the head needs. Pinned pages
are transient supply (3.13 rule 3). This keeps valuable pages that missed
write-through (breaker open, offload refused) from being lost.

Saves never block the step: a save posts a D2H on dKV's stream; the page is
pinned until `poll` reports it landed; only then is the block registered and
visible (unchanged ordering, `max/mach/docs/dkv.md:207-220`).

### 5.4 Preemption: recompute with prefix-cache resume

Preemption stays **recompute-only**, as today (`scheduler.rs:4949`).
`preempt(id)` does exactly this:

1. Commit every full page of the request into the prefix cache (all leaf
   kinds, as `commit` would), plus a terminal rung if the recurrent live
   state sits on a page boundary.
2. Release everything else (partial tail page, recurrent live and
   successor pages) and return the lease, as a normal release.

Resume is **normal admission**: `admit` finds the longest joint hit, local
or dKV load (4.2), restores the recurrent state from the deepest rung at or
below the hit, and the scheduler recomputes the rest. No request-private
pages, no special resume path, no decision API.

- Normal dKV offload of committed pages and async overlap (5.5) stay, and
  recurrent checkpoint rungs (5.2) stay on the device: they are what makes the
  resume hit cheap. A preempted page that was already saved is evicted first and
  reloaded on demand.
- Recurrent models resume from the deepest rung, not from the exact
  preemption point. The ladder (5.2) bounds the recompute for prefill and
  non-speculative decode. **It does not for MTP and DSpark hybrids**: their
  decode-time rungs are best-effort (5.1), so a preempted spec request may
  recompute back to its prompt-end or last prefill rung, generated tokens
  included. Victim choice (youngest first) limits how often that happens,
  and the GPU matrix reports the recompute cost on Qwen3.8 + MTP.
- **Livelock.** Preempt-then-readmit cannot cycle on the same shortfall: the
  admission barrier of 3.13 keeps newer requests and the victim out until the
  blocked head has grown by its next chunk (or decode-reserve worth of
  pages) or finished. The head can still be blocked again later by the next
  chunk, which is progress, not livelock.
- Victim choice stays in the scheduler, but **3.13 is the single source** and
  replaces today's rule (newest later decode row, else self, bounded by
  `MAX_EXTEND_OOM_SELF_PREEMPTS`, `scheduler.rs:4341-4436`): the victim is the
  youngest seated request other than the head, prefilling rows included (a
  victim in the `Loading` state first cancels or cordons its in-flight dKV load,
  and only then do its pages count as freed), with no victim cap; the head
  self-preempts only when alone, after pins and leases drain; a preempted
  request keeps its original arrival order.
- **Follow-ups, not in this PR:** request-private **Park** pages, **Swap**
  of private pages to dKV, the swap-vs-recompute cost model
  (`est_recompute` vs `est_transfer`), and the Park/Swap/Recompute decision
  API (the former `preempt.rs`). `max.kv.preempt` counts preemptions only.

### 5.5 Async overlap with compute

- Loads post on dKV's copy path without making the compute stream wait;
  the cordon is the only ordering (`max/mach/docs/dkv.md:197-205`). Under
  `--overlap`, freshly claimed pages are quiescent because of leases, so the
  wait is skipped as today.
- Saves of step `N`'s pages post at the end of `advance(N)` and overlap step
  `N+1`.
- In-arena copies (rung publish, restore, zero) run on the compute stream
  before the forward; they are D2D and small relative to a forward
  (a 78 MB Qwen3.8 state copy is about 52 us at 3 TB/s, since a D2D copy
  reads and writes 156 MB).
- `drain_offloads` (unwired today, `max/mach/docs/dkv.md:603-608`) becomes the
  shutdown barrier with a deadline.

### 5.6 Tier state per page

```rust
bitflags! { struct TierBits: u8 { SAVING = 1; SAVED = 2; LOADING = 4; FAILED = 8; } }
```

`SAVING` and `LOADING` pin; `SAVED` lowers eviction cost (3.9), and evicting
a `SAVED` anchor does not sweep its descendants to `Dead`. Whether they still
hit is decided by the admission lookup: a store purge or a failed
registration shows up there as absence, and the path below is demoted then.
A re-save of a page dKV already holds is deduplicated by dKV's acquire
(`newly_acquired = false`, no copy). An imported page marked `RESTORED`
(never offloaded) is not `SAVED`, since this replica's dKV may not hold it.

## 6. Per-model mapping

Bytes are per device at the listed parallelism. "B/tok" is the paged-leaf
sum. Every row maps with **no MEF change in PR 2** and **exact geometry (no
padding)**. Rows marked ⚠ rely on prerequisite PR 1a (Qwen family) (9.0),
which moves them to the pooled recurrent ABI and row-id
addressed shadows and ring beforehand. Registry lines are in
`max/mach/crates/engine-core/src/model_registry.rs`. "Scratch leaves" are the
per-request `Scratch` leaves of 3.16; "workspace" is only what cannot be
paged (3.18).

| Model (registry line)                                                                 | Leaves (kind)                                                                                             | Exact huge page / ratios                                                     | Draft leaves                                                                                 | Scratch leaves / workspace                                                                                                                               | Notes                                                                                             |
|---------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------|
| Llama-3.1-8B, -Instruct (423, 441)                                                    | full 32x8x128, 16 MiB/page                                                                                | 16 MiB / 1                                                                   | -                                                                                            | -                                                                                                                                                        | TP1                                                                                               |
| SmolLM-135M (artifact)                                                                | full 30x3x64                                                                                              | 2.8 MiB / 1                                                                  | -                                                                                            | -                                                                                                                                                        | TP1                                                                                               |
| Gemma-4-31B, -it, NVFP4 (459, 481, 503)                                               | sliding w1024 50x16x256 (100 MiB), global 10x4x512 (arity 2, 10 MiB)                                      | 100 MiB / 1, 10                                                              | Gemma MTP uses target leaves                                                                 | workspace: vision inject                                                                                                                                 | TP2 halves both; the nightly CI model                                                             |
| Gemma-4-12B, -it (524, 545)                                                           | sliding 40 MiB, global 2 MiB                                                                              | 40 MiB / 1, 20                                                               | -                                                                                            | (empty image slots)                                                                                                                                      | TP1                                                                                               |
| Gemma-4-26B-A4B NVFP4 (586)                                                           | sliding 25 MiB, global 2.5 MiB                                                                            | 25 MiB / 1, 10                                                               | -                                                                                            | workspace: vision inject                                                                                                                                 | MoE                                                                                               |
| Qwen3.8-27B NVFP4 (617)                                                               | full 16x4x256 (FP8, page 256, 8 MiB); rec.conv 48x10240x3 bf16; rec.state 48x48x128x128 bf16 (pooled ABI) | 360 MiB / 45, 128, 5                                                         | MTP: full 1x4x256; DFlash2: window w2048 5x8x128                                             | `rec.ring` (ring is the only rollback mode; the MEF is already row-addressed; mach refuses a sidecar without `recurrent_state_rollback = "ring"`, PR 1a) | prefix reuse via rungs; dKV now allowed; scratch leaves divide `H` (3.4)                          |
| Qwen3.8-Flash-Next NVFP4 (1033) ⚠ PR 1a                                               | full 12x2x256 (page 256); rec.conv, rec.state (pooled after PR 1a)                                        | per device, planner                                                          | MTP (pooled after PR 1a), `rec.state.shadow` scratch leaf (shadow row-id graph input, PR 1a) | workspace: PLE windows (slot-indexed, workspace slot allocator, 3.18)                                                                                    | PLE is the only slot-indexed input left; pooled PLE is a follow-up                                |
| MiMo-V2.6-Flash NVFP4 (1076)                                                          | window w128 39x8x256 (head dim 192 stored as 256 in the model's own layout), full 9x4x256                 | 117 MiB / 3, 26                                                              | DFlash: window w1024 5x8x128 (own leaf; no longer widens target SWA)                         | -                                                                                                                                                        | bf16 KV only; with the drafter, exact `H` is 585 MiB (no padding); 6.1                            |
| Qwen3-30B-A3B (artifact)                                                              | full 48x4x128                                                                                             | 12 MiB / 1                                                                   | -                                                                                            | -                                                                                                                                                        | TP1                                                                                               |
| MiniMax-M3 NVFP4-tp (1123)                                                            | dense full 3L, MSA full 57L, indexer K-only a1 replicated bf16                                            | 7,471,104 B / 19, 1, 4 at TP2                                                | -                                                                                            | workspace: indexer score scratch                                                                                                                         | the three groups become independent leaves (Q7, verified)                                         |
| MiniMax-M3 MXFP8/NVFP4 ep8-dp2 (1142, 1161), 6L variants (1180, 1201)                 | same                                                                                                      | same per replica                                                             | MTP: 1L MSA + 1L indexer leaves                                                              | workspace: indexer scratch                                                                                                                               | one pool per DP replica                                                                           |
| MiniMax-M3.1 ep8-dp2/dp8/tp/6L (1220, 1241, 1264, 1291)                               | MSA 60L, indexer 60L                                                                                      | per device                                                                   | DSpark/DFlash: full 5x4x128 leaf                                                             | workspace: indexer scratch                                                                                                                               | DP8 = 8 pools                                                                                     |
| `modular/Kimi-K3-modulev3` (1036)                                                     | MLA latent 24x576 a1 replicated (3.4 MiB); KDA 69 layers rec.conv, rec.state (pooled ABI)                 | 488,374,272 B (465.75 MiB, "466 MiB") / 138, 256, 9 (TP8)                    | K3 DSpark drafter (admitted): MLA-latent KV 5x576 a1                                         | `rec.ring` verify-ring scratch leaf for the fused DSpark graph (no shadow pools)                                                                         | fungible state (pooled ABI); TP8 only; documented on MI355X (`max/mach/docs/serving.md:614`); 6.1 |
| Gemma-4 PP stage (`max/mach/crates/engine-driver/src/pipeline/startup.rs:309-383`)    | sliding + global for the stage's layers                                                                   | identical ratios on every stage; `M = min` over stages; per-stage `H` (3.15) | -                                                                                            | -                                                                                                                                                        | class-id swap and ring LUT disappear; stage split must keep the ratios equal                      |
| MiniMax-M3.1 PP stage (`startup.rs:271-306`)                                          | FP8 MSA + bf16 index-K for stage layers                                                                   | as above                                                                     | -                                                                                            | -                                                                                                                                                        |                                                                                                   |
| FLUX.2-klein (diffusion, `max/mach/crates/engine-core/src/diffusion.rs`, near `:749`) | none                                                                                                      | no arena                                                                     | -                                                                                            | -                                                                                                                                                        | replaces `KvlessCache`                                                                            |

### 6.1 Pool size and huge-page counts (estimates)

Exact geometry means `H` is whatever the leaves' LCM is, so pools hold
**few, coarse huge pages**. The table estimates `M` per device on the two target
parts. Inputs: pool bytes follow 3.12, i.e. `total * util` (0.9 default) minus
resident weights, the transient and graph-capture reserve and workspace. Weight
and reserve figures are **estimates** from the model docs
(`max/mach/docs/models/*.md`, `max/mach/docs/serving.md`), not measurements; the
first boot log of each model replaces them. B200 is 180 GiB, H100 is 80 GiB.
**Caveat (A-m1):** the B200 and H100 sizes above are the vendors' GB figures
used as GiB, and so is the 8xB300 row's 288 GB, so those pools and `M` are about
7% optimistic until the first boot log replaces them. The MI355X row uses 288
GiB (309.2 GB), with no such caveat.

| Model, parallelism                              | `H`                                                                                      | Device                                                                                                                                   | Weights + reserves (est.)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | Pool (est.)                                                                                   | Huge pages `M` (est.)                  | Boot check A (`M >= n_leaves + 4`)                                 |
|-------------------------------------------------|------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------|----------------------------------------|--------------------------------------------------------------------|
| Llama-3.1-8B TP1                                | 16 MiB                                                                                   | H100 / B200                                                                                                                              | 15 + 8 / 15 + 12 GiB                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 49 / 135 GiB                                                                                  | ~3,100 / ~8,600                        | passes                                                             |
| Gemma-4-12B TP1                                 | 40 MiB                                                                                   | H100 / B200                                                                                                                              | 24 + 6 / 24 + 12 GiB                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 42 / 126 GiB                                                                                  | ~1,070 / ~3,200                        | passes                                                             |
| Gemma-4-31B TP2                                 | 50 MiB (TP2 halves 100 MiB)                                                              | H100 / B200                                                                                                                              | 29 + 6 / 29 + 12 GiB                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | 37 / 121 GiB                                                                                  | ~760 / ~2,480                          | passes                                                             |
| Qwen3.8-27B NVFP4 TP1 (+MTP, rungs)             | 360 MiB                                                                                  | H100 (**hypothetical**: NVFP4 targets SM100 and the documented deployment is B200 only, `max/mach/docs/models/qwen3.8-27b.md:14`) / B200 | 17 + 10 / 17 + 28 GiB (B200 deployment sets a 22 GiB graph pool, `max/mach/docs/models/qwen3.8-27b.md:37`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | 45 (hypothetical) / 117 GiB                                                                   | ~128 (hypothetical) / ~330             | passes (needs about `6 + 4 = 10`)                                  |
| MiMo-V2.6-Flash NVFP4 TP2 + DFlash              | 585 MiB (TP1 figure; TP2 shards heads, so likely about 290 MiB, the planner computes it) | B200 (docs: 86 GiB weights per GPU; H100 does not fit TP2)                                                                               | 86 + 17 GiB                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | 49.8 GiB (`max/mach/docs/models/mimo-v2.6-flash.md:126`)                                      | ~87 (at 585 MiB) to ~175 (at 290 MiB)  | passes                                                             |
| `modular/Kimi-K3-modulev3` W4A8 TP8 + K3 DSpark | 465.75 MiB                                                                               | MI355X 288 GiB (the documented deployment, `max/mach/docs/serving.md:614`)                                                               | ~182 GiB weights (195.1 GB per card) + ~8; the K3 DSpark drafter's weights are not estimated; the ~41 GiB prefill transient at 8k chunks is the measured `transient_reserve`, the same term in today's sizing and in 3.12, so it is **not** stacked on top of the util headroom. **The new budget is no worse than today's for K3:** today's sizing (`engine-core/src/kv_sizing.rs:264-379`) is `free - total*(1-util) - safety - transient - state_pools(max_seqs+scratch) - state_checkpoints - spec_shadow - spec_ring - vision_inject - indexer_scratch`, and 3.12 is `total*util - resident - transient - workspace`, i.e. `free - total*(1-util) - transient - workspace`; so `pool_bytes` = today's KV budget + safety + the state, checkpoint, shadow and ring reserves, minus at most one null huge page (465.75 MiB) and under one `H` of rounding (under about 1 GiB in all, offset by the deleted `kv_safety_reserve_bytes` and `state_pool_scratch_slots`). The first boot log replaces these figures | not estimated                                                                                 | not estimated                          | passes if `M >= 10`                                                |
| `modular/Kimi-K3-modulev3` W4A8 TP8 + K3 DSpark | 465.75 MiB                                                                               | **8xB300** (288 GB each; the ModuleV3 entry declares no hardware target)                                                                 | ~182 GiB weights plus the reserves above that apply on NVIDIA                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | not estimated; at most about 59 GiB at util 0.9 (about 241 GiB minus weights) before reserves | at most about 130, expected well below | passes if `M >= 10`; the first boot log replaces the estimate      |
| `modular/Kimi-K3-modulev3` TP8                  | 465.75 MiB                                                                               | H100 or B200                                                                                                                             | weights alone (about 1.42 TiB total, ~182 GiB per device) exceed device memory                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | none                                                                                          | n/a                                    | **cannot boot on these parts at TP8, with or without this design** |

Reading the table:

- **Every model that fits its target hardware passes boot check A with a wide
  margin.** The lowest estimated count is MiMo (87 to 175); the K3 MI355X
  row's pool and `M` are not estimated (the figures that sized them went with
  the removed graph-API registry entry), so its check is the conditional
  `M >= 10`. The Qwen3.8-27B H100 column is hypothetical and is not the lowest
  count.
  **No model fails the boot check on its target hardware**; the only "cannot
  boot" row is K3 at TP8 on parts whose memory the weights alone exceed, which
  is a weights problem, not a KV one. These are estimates: the boot check is the
  real gate, and a model that falls under it refuses to start with the message
  in 3.4 and needs a larger pool or the padding follow-up.
- **First-K3-boot log line (m-1).** The boot log prints, for the first K3
  boot, today's equivalent sum (`free - total*(1-util) - safety - transient -
  state pools - checkpoints - shadow - ring - vision_inject - indexer_scratch`,
  computed with the old `kv_sizing.rs` formula) next to `pool_bytes`, so the
  "no worse than today" claim is checked against a measurement and the K3 row
  is replaced by it.
- **What a huge page holds** (the unit of retype). Qwen3.8-27B: 45 KV pages
  of 256 tokens (11,520 tokens of cache), or 5 recurrent state pages, or 128
  conv pages. K3: 138 MLA latent pages of 128 tokens (17,664 tokens), or 9
  state pages, or 256 conv pages. Gemma-4-31B TP2: 1 sliding page or 10
  global pages (the sliding page is the full 50 MiB). A retype of an evictable
  huge page drops all the cached pages in it at once, so it is a coarse
  eviction (0.3% of the Qwen3.8 B200 pool, 1.5% to 3% of the K3 MI355X pool).
- **Concurrency at these counts.** Qwen3.8-27B (on the hypothetical H100 column,
  batch 32 seated with prefix caching on): live + successor is 64 state pages
  (13 huge pages), their conv pages 1 huge page, the MTP/DFlash and scratch
  leaves a few more, leaving roughly 105 huge pages (about 1.2 M tokens) of KV,
  enough for 32 x 28k-token requests; on B200 (about 330) about 300 remain. K3
  at batch 16, 16,384 tokens: about 15 huge pages of MLA latent, about 8 of
  recurrent state and shadows, leaving roughly 12 to 42 for cache on MI355X (M
  of 35 to 65), which is tight: the cache hit rate there is the thing the matrix
  measures. Concurrency is therefore bounded by memory, not by a seat price.
- **Fragmentation and retype impact.** With about 35 to 330 huge pages the pool
  has too few of them for hash-spread placement to average out: a long-lived
  request that holds one little page in a huge page keeps the other 44 (Qwen) or
  137 (K3) slots out of reach of other leaves. Request-aware placement (3.6)
  packs one request's pages into the same huge page, which bounds the damage:
  each request pins about one partial huge page per leaf, not one per page. The
  worst case is `n_requests x n_leaves` partial huge pages, which for 32
  requests and 3 leaves would be 96, about 30% of the Qwen3.8 B200 count and
  more than the whole K3 MI355X pool; the realistic case, with shared open pages
  and best-fit placement (3.6 steps 1 and 2), is a handful per leaf. The
  consequence of too much fragmentation is an `Oom` that preempts (recompute),
  not a failure; the cost is cache hit rate and recompute. This is a real risk
  of exact geometry on small pools, so it is measured, not assumed (below).
- **GPU-matrix measurement (9.1 step 10).** For **K3 (TP8, DSpark)** and
  **Qwen3.8-27B (TP1 B200, with MTP)**, on a mixed-length
  multi-turn workload with arrivals above capacity, record
  `max.kv.fragmentation`, `max.kv.retypes{from,to}`, retypes per second,
  the share of evictions that were retypes of evictable huge pages, and the
  stranded-bytes fraction (typed huge pages not full, weighted by free
  slots). **Evaluation (decision I11):** the gate is evaluated once, on the 9.1
  step 10 runs, over at least 10 minutes of the above-capacity phase of each
  run, and the numbers are reported in the PR description. Decision gate: if
  the stranded fraction is above 25% sustained, or
  retypes drive more than 30% of all evictions, the result is escalated to
  the owner before merge as evidence to pull the padding follow-up forward
  (padding lets `H` shrink at a bounded cost; it is not a fix that can ship
  in this PR). Below the gate, exact geometry stands.

Leaf kinds across all models: paged full (MHA/GQA, MSA, MLA latent,
K-only indexer, draft), paged window (Gemma, MiMo, DFlash2/DFlash
drafters), recurrent conv and recurrent state (pooled ABI), and
workspace for MEF-shaped inputs. There are no FP8 scale sidecars today
(`max/mach/crates/engine-kv/src/layout.rs:41-51`); when they arrive they are
either part of the leaf's page layout or their own leaf with its own LUT
(there is no compound-leaf mechanism, 3.3).

## 7. Deletion list and migration

### 7.1 Flags, config fields and env vars

Paths: CLI = `max/mach/crates/engine-cli/src/main.rs`, CFG =
`max/mach/crates/engine-core/src/config.rs`, DSP =
`max/mach/crates/engine-sched/src/default_scheduling_policy.rs`, BEN =
`max/mach/crates/engine-benchmark/src/main.rs`.

**Deleted (memory split or per-type KV knobs):**

| Knob                                                                                                                                                                                                                                                                                                                 | Defined                                                                | Replaced by                                                                                                                                                                                    |
|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--kv-cache-memory-bytes` / `kv_cache_size_bytes`                                                                                                                                                                                                                                                                    | CLI:142, CFG:3310 (also written back, `engine-driver/src/lib.rs:1747`) | `--device-memory-utilization`                                                                                                                                                                  |
| `--kv-cache-budget-cap-bytes`                                                                                                                                                                                                                                                                                        | CLI:147, CFG:3286                                                      | same                                                                                                                                                                                           |
| `--kv-safety-reserve-bytes`                                                                                                                                                                                                                                                                                          | CLI:135, CFG:3282                                                      | measured transient reserve                                                                                                                                                                     |
| `--kv-priced-seq-len`                                                                                                                                                                                                                                                                                                | CLI:152, CFG:3290                                                      | no seats; per-step demand                                                                                                                                                                      |
| `--kv-windowed-first-split`                                                                                                                                                                                                                                                                                          | CLI:719, CFG:3713                                                      | unified pool                                                                                                                                                                                   |
| `--max-num-sequences`                                                                                                                                                                                                                                                                                                | CLI:119, CFG:3271                                                      | `--max-batch-size` (compiled) + `can_satisfy` (Q3, decided: deleted)                                                                                                                           |
| `--enable-kv-backpressure-reject`, `--kv-backpressure-fraction`, `--kv-backpressure-recycle-threshold`, `--kv-backpressure-recompute-thresholds`                                                                                                                                                                     | CLI:238-330                                                            | demand-based admission (3.13)                                                                                                                                                                  |
| `--kv-cache-watermark` (alias `--kvcache-ce-watermark`), `--enable-kv-cache-watermark`                                                                                                                                                                                                                               | CLI:238-330                                                            | demand-based admission (3.13)                                                                                                                                                                  |
| `--enable-kv-decode-reserve`, `--kv-decode-reserve-ratio`, `-min-ratio`, `-max-ratio`, `-max-tokens`, `--enable-kv-decode-reserve-load-gate`                                                                                                                                                                         | CLI:238-330                                                            | internal constant `DECODE_RESERVE_PAGES` (3.13)                                                                                                                                                |
| Env `MACH_KV_BACKPRESSURE_MIN_QUEUE_AGE_TICKS` (the escape hatch for the removed `--kv-backpressure-min-queue-age-ticks`)                                                                                                                                                                                            | CLI:962-963 (`kv_backpressure_min_queue_age_ticks_from_env`)           | demand-based admission and the admission barrier (3.13)                                                                                                                                        |
| `--disagg-export-page-cap`                                                                                                                                                                                                                                                                                           | `max/mach/crates/engine-cli/src/main.rs:803,1168`                      | export leases are pinned pages charged to the request at admission (3.14, Q6)                                                                                                                  |
| `KVRetention` priority and TTL                                                                                                                                                                                                                                                                                       | `max/mach/crates/engine-core/src/request.rs:51`                        | one default eviction bucket (3.9, Q10)                                                                                                                                                         |
| `--enable-request-kv-admission`                                                                                                                                                                                                                                                                                      | CLI:161, CFG:3294,3301                                                 | demand-based admission is the only mode                                                                                                                                                        |
| `--swa-local-rank-stride-windows`                                                                                                                                                                                                                                                                                    | CLI:733, CFG:3755                                                      | `Demoted` bucket + anchor windows (3.9, 5.3)                                                                                                                                                   |
| `--state-checkpoint-slots`                                                                                                                                                                                                                                                                                           | CLI:428, CFG:3417                                                      | rungs are pool pages                                                                                                                                                                           |
| `--state-checkpoint-rung-stride`                                                                                                                                                                                                                                                                                     | CLI:435, CFG:3426                                                      | derived `R` (5.2)                                                                                                                                                                              |
| `--state-checkpoint-max-rungs`                                                                                                                                                                                                                                                                                       | CLI:442, CFG:3436                                                      | eviction value                                                                                                                                                                                 |
| `--dkv-offload-stride-windows`                                                                                                                                                                                                                                                                                       | CFG:3694                                                               | derived `S` (5.3)                                                                                                                                                                              |
| `--dkv-over-window-restore`                                                                                                                                                                                                                                                                                          | CFG:3639                                                               | joint algebra over tier presence (4.2)                                                                                                                                                         |
| `--dkv-shadow-probe-sample-every`                                                                                                                                                                                                                                                                                    | CFG (probe sampling)                                                   | the over-window restore it sampled is gone (4.2)                                                                                                                                               |
| `--disagg-offload-imports`                                                                                                                                                                                                                                                                                           | `max/mach/crates/engine-kv/src/cache_manager.rs:420-427`               | imports always offloadable (window leaves hit by suffix rule)                                                                                                                                  |
| `max_inflight_batches` KV role, `ring_prefill_width` KV role                                                                                                                                                                                                                                                         | CFG:3330, 3318; `kv_geometry.rs:186-198`                               | per-step demand (fields stay if used elsewhere)                                                                                                                                                |
| `MACH_GRAPH_POOL_KV_KEEP_FRACTION`                                                                                                                                                                                                                                                                                   | CFG:4798-4808                                                          | none (Ask path gone)                                                                                                                                                                           |
| `MACH_ENGINE_FORCE_ADMIT_ON_WINDOWED_DEADLOCK`                                                                                                                                                                                                                                                                       | CFG:5561                                                               | progress rule (3.13)                                                                                                                                                                           |
| PP `--seats`, `--kv-priced-seq-len`, `--activation-reserve-gib`                                                                                                                                                                                                                                                      | `max/mach/crates/engine-cli/src/pipeline_main.rs:47-109`               | planner per stage; activation via transient profile (3.15)                                                                                                                                     |
| PP `--prefix-cache`                                                                                                                                                                                                                                                                                                  | `pipeline_main.rs:103`                                                 | subsumed by `--enable-prefix-caching`; the coordinator's `pool::Engine` prefix index (3.15)                                                                                                    |
| `KvBackpressureConfig`, `KvDecodeReserveConfig`, `KvBackpressureRecomputeThresholds`                                                                                                                                                                                                                                 | `engine-core/src/scheduling_types.rs:243,327,403`                      | deleted with their flags                                                                                                                                                                       |
| `StatePoolConfig`, `PleStatePoolConfig`, `RingPoolConfig`                                                                                                                                                                                                                                                            | `engine-core/src/config.rs:447-1141`                                   | **stay as model descriptors** (layers, row shapes, dtypes) that feed `KvSpec` derivation; their sizing methods (`per_device(..).pool_bytes`, `ring_shape(max_slots)`, slot counts) are deleted |
| `StatePoolLayout::PerLayer`, `StatePoolSlots` per-layer constructors                                                                                                                                                                                                                                                 | `config.rs:447-1141`, `:1225-1265`                                     | deleted; `StatePoolSlots::pooled_from_devices` and the new pooled+PLE variant (PR 1a) stay as PIM input-slot layouts                                                                           |
| `effective_max_sequences()` (27 call sites)                                                                                                                                                                                                                                                                          | `config.rs:4492-4498`                                                  | all sites now resolve to `max_batch_size`; accessor deleted, callers read `max_batch_size` (3.12)                                                                                              |
| Telemetry enums `StateCheckpointLookupOutcome`, `StateCheckpointEvictionLabel`, `WindowedPrefixMechanism`, `PrefixDeferReason`, `PrefixTierTokens`                                                                                                                                                                   | `engine-telemetry/src/metrics.rs:2300-2565`                            | replaced by the 3.19 metrics (`prefix_hit_tokens{source}`, `evictions{leaf,bucket}`, `rungs{event}`); the instrumentation doc is updated                                                       |
| `PrefixCachePolicy`                                                                                                                                                                                                                                                                                                  | `engine-core/src/request.rs:77`                                        | **kept** (per-request `Shared`/`Bypass`, needed for the media fallback); it becomes a field of `KvAdmit`                                                                                       |
| Benchmark mirrors: `--max-num-sequences`, `--kv-safety-reserve-bytes`, `--kv-priced-seq-len`, `--state-checkpoint-slots`, `--kv-windowed-first-split`, `--swa-local-rank-stride-windows`, `--max-inflight-batches` (BEN:540, "Batches of prefill chunks a windowed KV class reserves pages for"), dKV stride/restore | BEN:161-364, 540                                                       | deleted with the engine flags; result JSON reports `pool_bytes`, `huge_page_bytes`, `ratios`                                                                                                   |
| Registry `alloc_class`, `state_external_tier_unsound`                                                                                                                                                                                                                                                                | CFG:166-205; `model_registry.rs:1787`                                  | leaves; tier is sound                                                                                                                                                                          |

**Kept (not per-type memory knobs):** `--device-memory-utilization` (the one
knob), `--max-batch-size`, `--max-length`, `--kv-cache-dtype`,
`--kv-cache-page-size`, `--state-pool-dtype` (MEF geometry, must match),
`--enable-prefix-caching`, `--no-media-prefix-caching`,
`--max-image-embedding-rows` (sizes vision workspace), PP `--admission-queue`
(redefined as the bound on requests waiting for `can_satisfy`; a queue
length, not a memory split, 3.15), `--prefix-aware-prefill`
(`main.rs:211`, a scheduling policy, not a KV knob), dKV transport flags
(`--dkv-endpoint`, `--dkv-load-timeout-ms`, `--dkv-plan-ttl-ms`) and the disagg
lease flags other than the export page cap.
`MACH_TRANSIENT_*` stay: they size the activation reserve, not KV.
`MACH_GRAPH_POOL_RESERVE_BYTES` stayed too, until the memory ledger measured
every boot and it was removed. `MACH_SPEC_CAPTURE_MIN_FREE_MB` went when every
capture began holding the ledger's eager room free.

### 7.2 Code deleted

| Path                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Replacement                                                                                                                                                                    |
|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `max/mach/crates/engine-kv/src/{cache_manager,directory,page_table,evict,state_pool,kvless,connector,connector_ops,replica_connector,lease,transfer,layout,lib}.rs`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | rewritten contents of `engine-kv`: adapter modules plus the `pool/` tree (3.1); the per-layer recurrent ABI support code (`state_pool.rs` per-layer paths) is deleted outright |
| `max/mach/crates/engine-kv/tests/*.rs` (14 files; scenarios ported per 8.3), **except** `mla_dispatch_test.rs` and `engine-kv/tests/data/` (kept with `dispatch.rs`, 7.4)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | `engine-kv` tests (`pool::` unit and property tests, adapter tests)                                                                                                            |
| `max/mach/crates/engine-core/src/kv_geometry.rs`, `kv_sizing.rs`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | `engine-kv::pool::geometry`, `engine-core::memory_budget`                                                                                                                      |
| `max/mach/crates/engine-core/src/state_slots.rs` (`StateSlotTable`), `state_checkpoints.rs`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | `engine-kv::pool::recurrent` (checkpoints, live/successor) and `pool::scratch` (per-request scratch pages, workspace slot allocator for PLE, 3.18)                             |
| `engine-sched/src/request_kv_admission.rs` (`AdmissionBudget`, `:22`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | deleted; pricing is `demand_for` + `can_satisfy` in the scheduler (3.13)                                                                                                       |
| `KVRetention` priority and TTL fields and the eviction TTL heap (`engine-core/src/request.rs:51`, `evict.rs`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | none (single default bucket)                                                                                                                                                   |
| `SchedulerKVCache`, `KVCache`, `KVPrefixAdmissionLease` and supporting types (`traits.rs:811-1735`), named: `NoopKVLease` (`:815`), `PageDemandQuery` (`:998`), `EvictionCounts` (`:1019`), and the `set_retention` method (`:1248`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | `KvManager`, `KvDevice`, `KvLease`, `KvDemandQuery`, `KvStats`                                                                                                                 |
| `KVCacheInputs`, `KVClassInputs`, `state_slot_idx`, `state_slots_to_zero`, `state_copies`, `StateCopy` (`ready_batch.rs:129-442`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | `KvStepInputs`                                                                                                                                                                 |
| Scheduler: windowed admission, `reclaim_swa` calls, `reclaim_idle_prefills`, `force_admit_one`, state slot and checkpoint code, external round assembly, and the `MAX_EXTEND_OOM_VICTIM_PREEMPTS` victim skip (`scheduler.rs:2380-2395,2686-2752,3150-3189,4341-4349,4412,4537-4857,7397-7530`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | 3.13                                                                                                                                                                           |
| Driver: `resolve_kv_budget`, `startup_memory.rs`, `stage_class_pages` (`engine-driver/src/lib.rs:1671-1793`, `pipeline/startup.rs:865-900`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | 3.12, 3.15                                                                                                                                                                     |
| **PP (conditional on the 9.3 item 13 fallback):** `PagePool` (`engine-driver/src/pipeline.rs:197-261`), `PrefixCache` (`pipeline/prefix_cache.rs`, 259 lines), the coordinator's ring-LUT assignment (`restore_tables`, `window_begin`, `pipeline.rs:1192-1225`), the class-based `StageKvTier` and PP export code (`pipeline/kv_tier.rs`, `pipeline/export.rs`, including the `(class, page)` overlap checks at `:646-676`), the class-based stage sizer and the stage's `KVCacheManager::with_class_pages` use in `pipeline/startup.rs:546-560,612-623,865-900`, the matching coordinator lease code in `engine-pp/src/coordinator.rs`, and the temporary shim `engine-driver/src/pipeline/legacy_kv.rs` (3.15, 9.1 step 4). Under the fallback the class-based PP stage dKV tier and PP export are refused at boot, and the old connector and export types they import (`KVConnector*`, `GroupBlockOps`, `ProbedDepth`, `ExportSnapshot`, `KVLayout`, `KvTransferConnector`) are deleted with step 7, not shimmed | one `pool::Engine` on the coordinator, a stage-side `UnifiedKvCache` adapter, per-leaf stage tier and export (3.15)                                                            |
| **PP wire, manifest, contract and config (conditional on the same fallback):** class-keyed `pipeline.proto` fields (`cache_class` `:156`, `class_pages` `:134,146`, tables "by cache class" `:58,76,82`), `engine-pp/src/manifest.rs:37,63-100,238-249` (capacity, `negotiate_pages`), `PipelineContract.group_classes` and `PIPELINE_SCHEMA_VERSION` in `engine-disagg/src/pipeline.rs`, `WorkerConfig.class_pages` and `PipelineServingConfig.{class_pages,class_windows}` (`pipeline.rs:34-63`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | per-leaf wire fields, ratios plus `M`, leaf list in the contract; **`PIPELINE_SCHEMA_VERSION` bumped** (2 to 3) (3.15)                                                         |
| `engine-dkv` reconcile over `kv_core::prefix_hit` (`groups.rs:1321-1405`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            | `engine-kv::pool::hit`                                                                                                                                                         |
| `kv-core` path dependency (`max/mach/crates/engine-kv/Cargo.toml:12`) and the `rust_kv/kv-core/**` trigger in `.github/workflows/machEngine.yaml:14-38`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | none                                                                                                                                                                           |
| Eight duplicated KV fakes (sched, rt, driver tests; `overlap_correctness_test.rs:39-42`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | `UnifiedKvCache::for_test` on `FakeBridge`                                                                                                                                     |
| `max/mach/docs/kv-cache-windowed.md`, `dkv-over-window-restore.md`, `design/state-checkpoint-ladder.md`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | rewritten `kv-cache.md`, `recurrent-state.md`, `dkv.md`, `gpu-memory.md`                                                                                                       |

### 7.3 Call-site migration

| Old call                                                                                                    | New call                                                                                               |
|-------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------|
| `claim_local` / `claim_local_capped` / `claim_external_round` / checkpoint `lookup`                         | `admit`                                                                                                |
| `extend_to_at`, `reclaim_swa`, `reclaim_swa_request`                                                        | `grow`                                                                                                 |
| `step`, `commit_generated_pages`, `commit_completed_window_pages`, `park_state_checkpoint`                  | `commit(phase)`                                                                                        |
| `release`, `release_deferred`                                                                               | `release(why) -> KvLease`                                                                              |
| preempt + `reset_state_slot`                                                                                | `preempt` (commit full pages, release)                                                                 |
| `StateSlotTable` slot, `state_slot_idx`, `state_slots_to_zero`                                              | `workspace_slot_idx` (PLE only) and `Zero{workspace, slot}`; recurrent rows by `LeafRows` (3.11, 3.18) |
| executor-owned shadow pools and `shadow_slot_idx`, ring row table                                           | `Scratch` leaf views and `LeafRows` built from scratch page ids (3.16)                                 |
| PP `PagePool::take`, `PrefixCache`, class page tables                                                       | `pool::Engine` `admit`/`grow`/`release` on the coordinator (3.15)                                      |
| `build_metadata_inputs` + state stamping                                                                    | `build_step`                                                                                           |
| `finish_pending_loads`, `load_pending`, `poll_pending_saves`                                                | `poll`                                                                                                 |
| `free_block_count*`, `additional_pages_per_group_for`, `target_pages_for`, `total_pages_for`, `class_usage` | `can_satisfy`, `demand_for`, `stats`                                                                   |
| `kv_blocks_tensor_on`, `StatePoolManager` accessors                                                         | `leaf_view`, `leaf_binding`                                                                            |
| `export_kv`/`plan_import`/`start_import`/`commit_import`/`abort_import`                                     | `export`, `import(op)`                                                                                 |

Spec adapters with hard-coded group/slot layouts (Gemma MTP 2x8, Qwen MTP
2x7, M3 DSpark 3 groups, M3 MTP 5 groups;
`max/mach/crates/engine-rt/src/*_spec_step_executor.rs`,
`minimax_m3_*_input_map.rs`) keep their slot layouts and change only what
they read: leaf views, per-leaf LUTs at the global width, per-leaf
`page_stride`, and leaf null id 0. Executors that build one `kv_metadata`
and copy it per group (`qwen_mtp_spec_step_executor.rs:2507-2559`) must
build per-group metadata (3.16).

### 7.4 Kept on purpose

- `engine-kv/src/dispatch.rs`: the kernel partition math (split-K and MLA
  partition counts, `:115,159`) is carried over unchanged. It mirrors MAX,
  is not a KV manager, and design principle 5 forbids re-deriving it
  (`max/mach/crates/engine-kv/tests/mla_dispatch_test.rs` and
  `engine-kv/tests/data/` stay with it, with the Mojo oracle). Carried over
  (Q4, decided). One function is not pure math: `build_per_group_metadata`
  (`dispatch.rs:33`) takes `engine_core::{Config, ModelParams}` and reads
  `kv_cache_configs`. It **moves to the adapter** (`step.rs`), is re-indexed
  by leaf rather than today's group order, and takes its `group_dims` from
  the per-leaf maximum lengths in `KvSpec`; `pool/` never sees it.
- `page-hash`, `block-hash`: the shared hash identity.
- `engine-dkv` transport and breaker; `engine-disagg` transports.

## 8. Testing plan

Mach Rust tests are cargo-only; there are no Bazel `rust_test` targets for
engine crates (`max/mach/BUILD.bazel:12-40`). CI runs
`cargo test --locked --workspace` and the same with `engine-cli/dkv`,
`engine-benchmark/dkv` and otel features on a CPU runner
(`.github/workflows/machEngine.yaml:223,304-326`). There is no GPU lane;
the only mach model CI serves is the nightly Gemma-4-31B pair in
`benchmarkEngine.yaml` and `benchmarkServing.yaml`.

### 8.1 `engine-kv::pool` unit tests (no GPU, no MEF, milliseconds)

- **Geometry (exact only):** `H = lcm(d_l)` and `stride_l * ratio_l == H`
  for every row of section 6 (golden `H` and ratios, including the
  scratch leaves, which must leave `H` unchanged); `d_l % r_l == 0` and
  `d_l % align_l == 0` or a refusal that names the leaf and the padding
  follow-up; `N = H` and every view base is 0; `H > MAX_HUGE` refusal;
  boot check A (`M >= n_leaves + 4`) passes and fails exactly at the
  threshold, using the 6.1 counts as cases; boot check B (one max request
  fits, live + successor + scratch) refusal; `u32` block-id and recurrent
  row-id overflow refusals; window reservation `ceil((w-1)/page)+1`. There
  is no padded-search test: that path does not exist.
- **Pool:** allocation order (affinity, best fit, pristine, evict, OOM); retype
  only from evictable; huge page returns to pristine; `can_satisfy` agrees
  exactly with a brute-force allocator on small pools, in any leaf order,
  including a case with a **evictable huge page of the demanding leaf** (counted
  once), a evictable page claimed by two leaves in one demand (counted once
  overall), and pinned pages (`SAVING`, `LOADING`, export, held) never counted
  as evictable; a huge page with `active == 0`, `evictable > 0` and `pristine >
  0` counted once (as evictable, not as open and evictable); and a request whose
  own hit pages are the only evictable supply, which `can_satisfy` must refuse
  (so `admit` never `Oom`s right after a yes).
- **Fungibility:** fill the pool with leaf A, release, fill with leaf B
  to the same byte total; alternate Gemma window/global and Qwen KV/state
  demand phases and assert no stranded huge pages.
- **Hit algebra:** per-kind rules and the fixed point against a reference
  brute force over all endpoints; the "min is wrong" two-window case; rung
  exact-depth landing; no-100%-hit cap; media-salted chains diverge.
- **Chain sweep (3.9):** evicting a `Full` page of node `x` kills `x`'s own
  pages in the other leaves, every descendant's pages in every leaf, and
  marks held descendants so they enter `Dead` when released.
- **Eviction:** bucket order, chain sweep to `Dead`, saved-first within a
  bucket, retype vs little eviction cost choice, pins never evicted, no
  retention priority or TTL path.
- **Recurrent:** zero on fresh, restore copy from rung, publish on boundary
  with successor copy, pairing invariant, `chunk_hint` boundaries, derived
  `R`. **Stamp/retire machine under simulated overlap (`pool::` only, no
  GPU):** `k+1` stamped before `k` retires redirects `live` to the successor
  and orders `Copy(A -> B)`; the rung publishes only at retire of `k`;
  rollback of `k` after `k+1` was stamped releases both pages unpublished and
  sends the request to recompute; a failed successor allocation skips the
  rung and preempts nothing; under spec decode (accepted length varies) no
  decode-time rung is published unless the boundary is known at stamp or at
  the retiring release; the prompt-end rung sits at the deepest boundary
  strictly below `prompt_len` and an identical resubmission lands on it.
- **Scratch leaves and workspace slots:** a seated request holds exactly one
  page per scratch leaf from `admit` to `release`; scratch pages are never
  cached, never in a bucket, never evicted and never in a chain node; they are
  charged in `can_satisfy` and in boot check B; after `release` they stay with
  the lease until it drops, and a huge page returns to pristine when its last
  scratch page is freed and can then be retyped; row-id columns are independent
  of batch order and never equal a live id; workspace slots are unique, below
  `workspace_slots - 1` (the last slot is the reserved padding slot, never
  handed out), zeroed on **every allocation** and not leased; a request released
  or preempted stops counting as seated at once while its scratch pages stay in
  the lease; `admit` refuses (`Seats`) when seated requests would exceed
  `max_batch_size`.
- **Preemption (recompute-only):** `preempt` commits full pages and
  releases; resume is a normal admission that hits the committed prefix
  (local, then mock-tier load), restores the recurrent state from the
  deepest rung and recomputes the rest; no request-private pages remain
  after release; a preempted request whose pages were evicted recomputes
  from the last surviving hit.
- **Admission:** demand-based gate with the internal decode reserve
  (`DECODE_RESERVE_PAGES`, per leaf kind: full only plus the window turnover
  page): admit iff `can_satisfy(chunk + reserve)`; a request that can never fit
  is refused; export leases are charged to the request at admission.
  **Progress:** with the admission barrier and the 3.13 victim rule, the head
  completes under adversarial arrivals (a model where every preempted victim and
  every new arrival tries to take the head's pages), with and without a
  simulated in-flight forward that holds leases. Cases: the victim is always the
  youngest seated request other than the head, prefilling rows included, with no
  cap; the head is never preempted while any other request is seated; a
  preempted request keeps its arrival order; a sole stuck head whose shortfall
  is only pinned pages waits for the pins and leases to drain instead of
  failing; the barrier holds until the head has grown by its next chunk.
- **PP plan agreement (`pool::geometry`, pure):** stage plans with identical
  ratios yield `M = min over stages`; different ratios are refused naming the
  leaf; a stage that lacks a leaf is refused; `Plan::from_agreed` and `plan(..)`
  give the same `Plan::logical()` for the same `(ratios, M)`; a coordinator
  `pool::Engine` built from the agreed plan (`Plan::from_agreed`) admits, grows
  and prefix-shares absolute-LUT window leaves; per-leaf presence masks from
  several stages reconcile to one joint depth by `pool::hit`.
- **Tier (mock `TierBackend`):** lookup round reconcile; cordon; deferred
  publish; failed load rollback to local depth; deadline force-fail;
  retain-until-terminal; drain-before-free including retyped huge pages;
  breaker-open means miss; window and rung presence; save-before-evict.

### 8.2 Property and fuzz tests (`proptest`, workspace dep)

`engine-kv/tests/prop_*.rs` (run with `--no-default-features`, so they need only
the `pool` module; `pool::testing` comes through the self dev-dependency of 3.1,
and `--test 'prop_*'` selects the files, because a trailing name filter matches
test function names, not file names) drive random workloads (admit with shared
prefixes and media (with scratch leaves and workspace slots in the specs), grow,
commit, window reclaim, publish (with overlapping stamp and retire), preempt
(commit and release), release with leases dropped late, tier load/save
completing, failing or timing out, reset) over random specs drawn from section
6's leaf shapes and small pools, calling `check_invariants` after every
operation. Oracles: a slow reference model (`testing::RefModel`, `Vec`-based, no
huge pages) must agree on hit depths and on which requests can be admitted given
the same live set; total bytes held never exceed the arena; every published
page's content tag (a fake "written by request R at depth d" stamp kept by the
recorder) matches its chain key, which catches use-after-free and stale publish.

Default 256 cases per property in CI (the whole default suite runs in a few
seconds); a long run is opt-in (`PROPTEST_CASES`). Admission oracle:
`can_satisfy` yes implies allocation succeeds in any leaf order or
interleaving on random pool states (partial tail pages, pins, evictable pages
with free slots), and `can_satisfy` equals brute force on tiny pools. The
workload acts include preempt with a forward in flight (nothing of an
unretired forward is published), export leases (`pin_request`) under
pressure, and engines built from an agreed plan. The progress property
(3.13) is strict at the boot floor.

### 8.3 Adapter and integration tests (CPU, `FakeBridge`)

- `engine-kv/tests/pool_boundary.rs`: fails if anything under `pool/` imports
  `engine_core`, `max_sys`, `tokio` or a non-`pool` `crate::` path (3.1).
- `engine-kv/tests/arena_views.rs`: packed views at offset 0, strides equal
  to page bytes, `page_stride == -1` for every leaf, base alignment, row-id math
  (`id * num_layers + layer`), null region, one `create_view_at` per leaf per
  device (recorded on `FakeBridge`,
  `max/mach/crates/engine-core/src/test_util.rs:391-484`).
- `engine-kv/tests/step_inputs.rs`: LUT width, null padding 0, per-leaf
  rows, op order (copy out, zero, copy in), `workspace_slot_idx`, and the
  scratch row tables: each request's ring and shadow column is built from
  its scratch page id and is unchanged when the batch order is permuted
  (3.16). **Padded rows** (A-M3): recurrent and scratch row tables carry
  little id 0 (row ids inside the null region), paged leaves an all-zero LUT
  row and the PLE index the reserved padding slot, with every seat taken.
- `engine-kv/tests/registry_plans.rs`: for every registry entry, derive
  `KvSpec`, run the planner on a nominal pool and compare `H`, ratios and
  leaf list with a checked-in golden (next to
  `engine-cli/testdata/registry_contract.jsonl`); cheap, no graph.
- `engine-driver` PP fallback refusal test (MJ-1; present only while the
  fallback is in effect): a PP boot with the stage dKV tier enabled, and a PP
  boot with a disagg export role, each fail at boot with a clear error naming
  the unsupported combination; PP without them boots.
- `engine-rt/tests/persistent_input_map_fake_bridge_test.rs`: extended for
  per-leaf wiring and separate conv/state row ids.
- `engine-sched` tests switch from eight fakes to `UnifiedKvCache::for_test`;
  scenario ports of the deleted `engine-kv/tests` (prefix, eviction,
  media, multi-leaf metadata, Gemma 4 layout, K3 MLA latent, dKV data plane
  with `FakeConnector`/`BlockStore`, transfer) live here.
- `engine-dkv` (feature `dkv`): per-leaf `ConnectorConfig`, unit geometry,
  `kv_config_hash` v4, using the `dkv-fabric` test fakes, plus a
  **sub-range registration test** (4.3): (a) `DkvDeviceBuffers` built from leaf
  views have `ptr = arena_base + offset`, `len = leaf bytes`, and the connector
  addresses `ptr + block_id * stride`; (b) leaf units overlap one another (each
  spans `[0, (1 + M)*H)`): registering the whole arena first makes every
  leaf `ensure_vram_registered` a no-op, while registering any leaf sub-range
  before its container is rejected, so the bridge must register the arena before
  any handshake; (c) a unit that spans several mappings is still refused by the
  connector (`vram.rs:95-108`, split-unit detection kept), and the refusal
  message names the two env remedies (`UCX_CUDA_COPY_REG_WHOLE_ALLOC=off`,
  `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM=0`). There is no boot assertion on
  allocation count for dKV (a P/D role registers one region per CUDA
  allocation instead, see "Prefill/decode reads the VMM arena" below); (d)
  `DkvDeviceBuffers` and
  `TransferLayout` carry
  `arena: (ptr, len)` and `register_on_fabric` registers it first; (e) the
  no-fabric path (`DkvAgent::Own`) with an arena layout is refused at boot.
- `engine-disagg` (feature `nixl`): the same arena-first registration test
  against `engine-disagg/src/nixl.rs:81-86` (`ensure_vram_registered`), so
  per-leaf ranges registered after the arena are no-ops and before it are
  rejected.
- `engine-disagg/tests/two_engines.rs`: real schedulers and managers over
  loopback with per-leaf layouts.
- PP (`engine-pp/src/testing.rs` fakes, `engine-driver` pipeline tests): the
  coordinator with a `pool::Engine` over fake stages, per-leaf page tables,
  the coordinator-side ring-to-absolute window leaf, plan agreement carried
  by `negotiate_pages` as `(ratios, M_s)`, the stage-side adapter (no
  admission, runner reads `leaf_view`/`leaf_binding`), a schema-version
  mismatch refusal, and a stage restore whose joint depth comes from
  `pool::hit`. (Skipped if PP uses the 9.3 fallback.)

### 8.4 Graph-compiling and GPU tests (few, opt-in)

- One `#[ignore]` env-gated test, `engine-driver/tests/gpu_arena_parity.rs`
  (`MACH_TEST_MEF_PATH`, `MACH_TEST_WEIGHTS_PATH`): Gemma-4-12B and
  Qwen3.8-27B (with MTP, ring export) greedy outputs against goldens recorded
  from main before the PR, with forced retypes and rung restores. It lives in
  `engine-driver`, not `engine-kv`, because it needs the executor and the
  driver, and `engine-driver` depends on `engine-kv`, so the reverse
  dependency is impossible. Packed views mean no padded-geometry parity case
  exists in this PR.
- Manual `mach-ab-verify` matrix before merge, run by the implementer on
  bazel remote execution or the `bez/india` RDE workspace (9.1 step 10).

### 8.5 Commands

```bash
cd max/mach
cargo test -p engine-kv --no-default-features            # pool only, seconds
cargo test -p engine-kv --no-default-features pool::     # unit tests, filtered
cargo test -p engine-kv --no-default-features --test pool_boundary
cargo test -p engine-kv --no-default-features --test 'prop_*'     # property tests (file glob)
PROPTEST_CASES=20000 cargo test -p engine-kv --no-default-features --release --test 'prop_*'   # long fuzz
cargo test -p engine-kv                                  # pool + adapter
cargo test -p engine-sched
cargo test -p engine-dkv --features dkv
cargo test -p engine-disagg --features nixl
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo test --locked --workspace --features engine-cli/dkv \
  --features engine-benchmark/dkv --features engine-cli/otel \
  --features engine-telemetry/otel
# GPU, opt-in (release native libs first)
./bazelw run --config=release //max/mach:build
MACH_TEST_MEF_PATH=... MACH_TEST_WEIGHTS_PATH=... \
  cargo test -p engine-driver --release -- --ignored gpu_arena_parity
# End to end
./bazelw run //utils/benchmarking/tools/ab-bench:ab-bench -- ...   # mach-ab-verify
./bazelw run //utils/benchmarking/engine:benchmark_engine -- --mach.* ...
```

Run engine-linking crate tests locally with
`LD_PRELOAD=$RF/AsyncRT/libAsyncRTRuntimeGlobals.so`
(`.agents/skills/mach-quality-loop/SKILL.md:149-176`).

### 8.6 End-to-end coverage from existing CI

Only the nightly Gemma-4-31B engine and serving benchmarks
(`benchmarkEngine.yaml:39-42`, `benchmarkServing.yaml`,
`utils/benchmarking/config_generator/catalogs/models.py:791-806`) exercise
mach on a GPU. Hybrids, MLA, M3/M3.1, DP and dKV have no automated GPU
coverage; the merge gate must include the manual matrix in 9.1 step 10.

## 9. PR plan, risks, resolved decisions

The work is a stack of three PRs: **PR 1a** (Qwen family) and **PR 1b**
(Kimi K3) are prerequisites that change graphs and MEFs against today's
manager; **PR 2** (9.1) is this design, stacked on both. PR 1a and PR 1b are
**not small**: between them they re-export five MEF families, add a mach
layout, rewrite a mach executor and need TP8 hardware for K3. 9.0 lists what
each contains and says what PR 2 may do in parallel.

### 9.0 Prerequisite PRs: pooled recurrent ABI and row-id shadows

**Goal.** Move the remaining per-layer and batch-indexed recurrent inputs to the
common pooled recurrent ABI (the cache-tree `RecurrentStateRegion` with one conv
pool, one state pool and `[num_layers, batch]` row-id tables,
`max/python/max/nn/kv_cache/cache_params.py`, around line 1074 onward),
and move the speculative shadows from batch-indexed inputs to row-id tables over
their own pools (the Qwen3.8 spec ring is already row-addressed), which PR 2
turns into `Scratch` leaves (3.16). The template is the glm5_next KDA row-id
pools (`KdaStateAccess` in `glm5_next/layers/kda.py`) and, for scratch,
the Qwen3.5 ring (`qwen3_5/state_cache.py:196-270`). Both PRs work against
**today's** mach KV manager, which already serves the pooled path for
Qwen3.8-27B (`model_registry.rs:2480`). Against today's manager the shadow pools
stay `max_batch_size` rows and the new shadow row table is filled from the batch
position, so behaviour and memory do not change; PR 2 only changes how that
table is filled (3.16). After both PRs no per-layer or batch-indexed recurrent
ABI remains (3.18), and the only slot-indexed input left is PLE.

#### PR 1a: Qwen family

| Area      | Contents                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
|-----------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Graphs    | The internal Flash-Next base graph (pooled conv and state) and Flash-Next MTP graph (pooled state, plus the **shadow graph change**: in `state_rollback.py:210-235` replace the in-graph `slot_idx = arange(batch)` with a new `[num_layers, batch]` shadow row-id **graph input**, turn the compact snapshot write (`buffer_store_slice(0..batch)`) into a **scatter by row** and the copy-back and verify read into a **gather by row**). The Qwen3.5/3.8 family (`max/python/max/pipelines/architectures/unified_mtp_qwen3_5/`) is **ring-only**: it has no shadow input (its inputs are the live pools, their row ids and `ring_row_ids`, `spec_state.py:77-94`, `inputs.py:45-49`), so it has **no graph change in PR 1a** and there is no snapshot-shadow export or parity mode for it. If a ring is added to the `qwen4_exp` exports, its record stride must divide the live leaves' LCM (3.4) |
| PLE       | Flash-Next keeps PLE slot-indexed (`qwen4_exp/state_cache.py:15-22`; no pooled form). PR 1a adds a **new `StatePoolLayout` variant** (pooled conv/state plus slot-indexed PLE) in today's manager: `StatePoolSlots::pooled_from_devices` sets `num_ple_layers: 0` and its doc says "a PLE model keeps `packed_with_ple`" (`engine-core/src/config.rs:1237-1263`), so a pooled + PLE layout does not exist today. This includes PIM wiring (`persistent_input_map.rs`), sizing (`kv_sizing.rs`) and the registry entry. This is much more than "switch to `pooled_from_devices`"                                                                                                                                                                                                                                                                                                                       |
| Mach      | `model_registry.rs:2612` (Flash-Next) and the Qwen MTP entries; `qwen_mtp_spec_step_executor.rs` (Flash-Next shadow pool + row table filled with `row = batch_pos * num_layers + layer` over a `max_batch_size`-row pool; ring row table; **refuse a sidecar without `recurrent_state_rollback = "ring"`** for the Qwen3.5/3.8 family, `:426`, and drop its `rec.state.shadow` leaf), `config.rs` layout, `kv_sizing.rs` shadow sizing                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Tests     | Python: `./bazelw test //max/python/max/pipelines/architectures/unified_mtp_qwen3_5/...` and the internal Flash-Next graph tests. Mach: `cargo test -p engine-core model_registry`, `cargo test -p engine-rt qwen_mtp`, `cargo test -p engine-cli registry_contract` (regenerate the golden). Acceptance: graph signature tests pass; the new shadow row-id input is present on the Flash-Next MTP graph; greedy parity against the pre-change MEF on fixed prompts (64 tokens, temperature 0), identical tokens; the republished MEF sidecars declare the pooled layout (and, for Qwen3.8 MTP, `recurrent_state_rollback = "ring"`) and the registry switch is in the same PR; one manual GPU parity per export (Flash-Next + MTP shadow, Qwen3.8 + MTP ring)                                                                                                                                        |
| Artifacts | re-export and republish the Flash-Next MEFs (base and MTP), and the Qwen3.8 MTP MEF if its sidecar does not already declare `recurrent_state_rollback = "ring"`. Qwen3.8-27B needs no graph change in this PR (its graph now takes `page_stride`, so it serves padded pools, 2)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |

#### PR 1b: Kimi K3

The K3 half of this plan was written against the graph-API K3 export, which has
since been removed, together with its fused DSpark graph, its registry entries
and its DSpark executor. K3 now serves only as the ModuleV3 architecture
(`max/python/max/pipelines/architectures/kimi_k3_modulev3`), whose pools are
already row-addressed and whose spec rollback is a verify ring, not a snapshot
shadow, so the shadow-row-id graph change does not apply to it; see
[Kimi K3](../models/kimi-k3.md#dspark). No further work item is left under
this heading.

**Risks (both PRs).**

| Risk                                                                                               | Mitigation                                                                                                                                                                                                                                 |
|----------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| K3 KDA kernel row indexing: the pooled form addresses rows page-major, `slot * num_layers + layer` | before export, read the kernels in `Kernels/` and confirm they accept this indexing for conv and state; the parity check covers it                                                                                                         |
| Shadow graph changes (scatter/gather by row) alter verify and rollback numerics                    | `test_rollback_equivalence_gpu.py` for DSpark, greedy parity against the pre-change MEF for Flash-Next MTP and K3 DSpark (the Qwen3.8 ring export has no graph change); the table is filled from batch position so addressing is unchanged |
| MEF republish coordination                                                                         | land graph, registry and MEF republish together per PR; PR 2's registry-dependent steps rebase on each after its MEFs are published                                                                                                        |
| K3 needs TP8 hardware for export and parity                                                        | K3 work is scheduled around hardware availability; PR 1a does not wait for it                                                                                                                                                              |
| PLE has no pooled form                                                                             | stays slot-indexed workspace with the slot allocator (3.18); follow-up                                                                                                                                                                     |
| 1a/1b slip                                                                                         | PR 2's model-independent parts proceed in parallel (below); no per-layer fallback is kept in PR 2                                                                                                                                          |

**Sequencing with PR 2.** PR 2's **model-independent** parts do not depend on
the new MEFs: the `engine-kv` `pool/` module (including `scratch`, the rung
machine and PP plan agreement), the `create_view_at` shim, the device adapter
over `FakeBridge`, and all the unit and property tests (9.1 steps 1, 2 and
the additive part of 4). They proceed in parallel and may merge before 1a/1b
are republished, because they add code beside the old manager and delete
nothing. The steps that delete the per-layer ABI, flip registry entries or
wire a model (9.1 steps 3, 5, 6, 8 and 8b) wait until the
relevant registry change (PR 1a for the Qwen family, PR 1b for K3) is on
main.

### 9.1 Order of work inside PR 2

Steps 1, 2 and the additive part of 4 are **model-independent** and run in
parallel with PR 1a and PR 1b (9.0). The rest wait for the relevant registry
change to be on main.

**Compile order (decision I2).** Every commit builds
(`cargo check --locked --workspace --all-targets`). Steps 3 to 6 are made to
compile together by **not deleting** anything until one "remove old manager"
commit (step 8b, after step 8): step 3 adds the new `engine-core` types
**beside** the old ones, and the old manager and the new adapter coexist (the
driver, `engine-dkv` and `engine-disagg` keep building against the old manager
until steps 7 and 8 switch them, and the new code is exercised by `FakeBridge`
tests). Steps 3 to 8 delete nothing; all deletions (including those listed in
steps 3 and 6) land in step 8b. `cargo test --locked --workspace` is green at
every commit from step 1 to step 2 and at least at step 8 onward; steps 3 to 7
keep the old-manager tests green as long as the old files exist. PP keeps
compiling throughout through the `legacy_kv.rs` shim of step 4; PP's stage dKV
tier and disagg export are refused at boot under the fallback (3.15) and are
rebuilt per leaf in 8a.

1. `engine-kv`: add the `pool/` module tree (spec, geometry, slab, chain,
   hit, evict, request, recurrent, scratch, tier, ops, metadata, accounting,
   invariants, testing) beside the existing files, with the `device` feature
   split, the self dev-dependency and the `pool_boundary` test, plus the
   `--no-default-features` CI step (`.github/workflows/machEngine.yaml`, next
   to `cargo test --locked --workspace`, about `:304-326`; decision I12); all
   of 8.1 and 8.2 green under `--no-default-features`. No other crate touched.
2. `max-sys-internal` shim `m_ext_tensor_create_view_at`,
   `RuntimeBridge::create_view_at`, `FakeBridge` support.
3. `engine-core`: **add** the new traits and value types (`KvManager`,
   `KvDevice`, `KvAdmit`, `Admitted`, `KvRefusal`, `KvDemand`, `KvStats`,
   `KvStepInputs`, `LeafId`, opaque `KvLease`), the registry's `LeafDecl`
   leaf declarations and `memory_budget`; registry golden
   (`max/mach/crates/engine-cli/testdata/registry_contract.jsonl`) regenerated.
   `KvSpec` derivation is **not** here: it is adapter code in step 4. Old
   modules and fields (including the per-layer recurrent ABI config) are
   deleted in step 8b.
4. `engine-kv` adapter rewrite with `test_util` (derives `pool::KvSpec` from
   `ModelParams` and the declarations, converts between `engine-core` and
   `pool` types; additive, over `FakeBridge`, can land before PR 1a/1b).
   Also in this step: move the PP stage-side class-based KV code
   (`with_class_pages`, `allocate`, the runner's class accessors,
   `kv_layout`, `transfer_layout`, `group_sliding_windows`) into
   `engine-driver/src/pipeline/legacy_kv.rs` behind a small private trait, so
   PP no longer names `KVCacheManager` or `KVCache` (3.15, fallback). The old
   files are deleted in step 8b, not here.
5. `engine-rt`: PIM per-leaf wiring, conv/state/scratch row ids,
   `workspace_slot_idx` and the padding slot, step ops, per-group spec
   metadata, capture warmups and padded rows (3.5). The PP stage runner moves
   to the stage-side adapter in step 8a.
6. `engine-sched`: demand-based admission (backpressure, watermark and decode
   reserve folded in), claim, grow, commit, recompute preempt with the 3.13
   victim rule and barrier, metrics; consolidate fakes (nothing is deleted here;
   the recurrent tables and windowed special paths go in step 8b).
7. `engine-dkv` and `engine-disagg` per leaf (arena-first registration in
   both with the `arena` field, leaf-view buffers, the no-fabric refusal,
   export leases charged at admission); `kv_config_hash` v4.
8. `engine-driver`, `engine-cli`, `engine-benchmark`: budget, flag deletions
   (7.1), bring-up, boot checks. After this step nothing outside the old
   manager's own files uses it, except PP through the shim.
8b. **Remove old manager (one commit, after step 8):** delete the old
   `engine-kv` files (`state_pool.rs` included), the old `engine-core` modules
   and fields, the per-layer recurrent ABI config, the old scheduler paths
   including the recurrent tables and windowed special paths formerly listed
   in step 6 (7.2), and the old dKV and disagg connector and export types that
   step 7 replaced. Every commit before it compiles because nothing is deleted
   until nothing uses it; after it `cargo test --locked --workspace` is green.
8a. **PP** (`engine-driver/src/pipeline*`, `engine-pp`, `engine-rt`
   `pipeline_stage_runner.rs`, `engine-proto` `pipeline.proto`,
   `engine-disagg/src/pipeline.rs`): coordinator `pool::Engine` built with
   `Plan::from_agreed`, plan agreement through `negotiate_pages` (identical
   ratios, `M = min`), the stage-side `UnifiedKvCache` adapter and the runner
   reading `leaf_view`/`leaf_binding`, coordinator-side absolute window leaf
   (`restore_tables`/`window_begin`), per-leaf stage tier and export, the wire,
   manifest, contract and config changes with a **`PIPELINE_SCHEMA_VERSION`
   bump**, deletion of `PagePool`, `PrefixCache`, the `legacy_kv.rs` shim and
   the four PP flags (3.15). Kept as its own commit series so it can be
   dropped to a follow-up PR under the fallback of 9.3 item 13 without
   disturbing the rest; then the shim and the old class-based PP code stay
   and PP's stage dKV tier and disagg export are refused at boot (3.15). Step
   8a may be ordered before or after 8b; if after, the shim keeps PP building.
9. Docs: `kv-cache.md`, `recurrent-state.md`, `gpu-memory.md`, `dkv.md`,
   `disaggregation.md`, `serving.md` flag table, `glossary.md`,
   `architecture.md`, `instrumentation.md`, `state-pool-capture-parity.md`,
   `pipeline-parallelism.md`;
   delete the three docs in 7.2.
10. **Manual GPU matrix, run by the implementer (Claude)** with
    `mach-ab-verify`, small on purpose. Execution: bazel remote execution for
    single-node runs, with a timeout guard (if no GPU runner picks the job up
    within 30 minutes, cancel it and run it on the RDE workspace instead), or
    the RDE workspace `bez/india` (kubernetes deployment, GPU count
    configurable) for multi-GPU runs. Every run writes a log file with progress
    lines and updates a one-line status file.

    | Where                                   | Models                                                                                                                                                                                                                                               |
    |-----------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
    | Remote execution (1-2 GPUs)             | Gemma-4-12B; Gemma-4-31B TP2 (+MTP, +dKV); Qwen3.8-27B (+MTP in ring mode, rungs, dKV; B200, with the fragmentation measurement below; H100 only as a hypothetical sizing check, 6.1); Qwen3.8-Flash-Next (+MTP); MiMo (+DFlash); Llama-3.1-8B; FLUX |
    | RDE `bez/india` (GPU count set per run) | Kimi-K3 TP8 (+DSpark, with the fragmentation measurement below); MiniMax-M3 TP2 and EP8/DP2; Gemma-4 PP2 (and M3.1 PP if shipped); a P/D pair                                                                                                        |

    Pass: greedy parity with main on fixed prompts, no throughput regression at
    equal memory, higher prefix hit rate on the multi-turn workload.
    **Fragmentation and retype measurement (K3 and Qwen3.8):** record
    `max.kv.fragmentation`, retypes and retype rate, the share of evictions that
    were retypes, the stranded fraction and concurrency at equal memory, with
    the decision gate of 6.1. **Spec recompute:** the Qwen3.8 + MTP
    preempt-and-resume recompute cost (5.4). M3.1 DSpark and the K3 proxies are
    covered by unit tests and the K3 run only.

Each step is its own commit so the reviewer can read the PR in order.

### 9.2 Risks

| Risk                                                                                                                                                                                                                                                                                                                                 | Mitigation                                                                                                                                                                                                                                                                                                      |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| PR size (deletes about 24k lines in `engine-kv` plus scheduler code, plus about 7k lines of PP code); stacked on PR 1a and PR 1b, which are themselves large (9.0)                                                                                                                                                                   | strict commit order; `pool/` reviewable alone (pure, own tests); no behavior flags to keep old paths; PR 1a/1b keep the ABI migration out of this diff; PP is its own commit series and can move to a follow-up (9.3 item 13)                                                                                   |
| **Exact geometry makes huge pages coarse and pools small in count** (Qwen3.8-27B 360 MiB, about 330 huge pages on B200, 128 on a hypothetical H100; K3 465.75 MiB, about 35 to 65 on MI355X; MiMo + drafter 585 MiB, 87 to 175; 6.1). Coarse retypes evict a lot of cache and fragmentation can strand a large share of a small pool | request-aware placement, best-fit, fragmentation gauge, boot check A (`M >= n_leaves + 4`) and the K3/Qwen3.8 measurement with a decision gate (6.1, 9.1 step 10); the padding follow-up is the escape hatch and is deliberately not in this PR                                                                 |
| **No model can meet boot check A on its target hardware** (the progress property of 3.13 holds at the floor itself with an exact `can_satisfy`)                                                                                                                                                                                      | None is expected: the estimates in 6.1 are far above the floor. The one hard "cannot boot" case is K3 TP8 on H100 or B200, where the weights alone exceed device memory, independent of this design. The check is the real gate and refuses with a clear message                                                |
| Fragmentation OOM                                                                                                                                                                                                                                                                                                                    | expected; surfaces as preemption (recompute); property tests measure stranded bytes                                                                                                                                                                                                                             |
| Padding is out of scope but a model needs it later (DeepSeek-V4.1; any leaf with `d_l % 16 != 0` or a page size sharing no factors)                                                                                                                                                                                                  | boot refuses with the padding follow-up named; the follow-up must also fix `qwen3_5.py:183`'s hardcoded `page_stride` (2; done in the padding PR: `qwen3_5` takes the input, and boot refuses a padded plan on a MEF whose sidecar lacks `page_stride_honored`)                                                 |
| Null page moves from `class_pages` to id 0 and aliases across leaves                                                                                                                                                                                                                                                                 | it is a write sink never read (existing contract); LUT tests; GPU parity                                                                                                                                                                                                                                        |
| **Python MTP/DFlash draft graphs may assume equal page ids between target and draft groups** (not yet confirmed otherwise)                                                                                                                                                                                                           | every group is an independent leaf with its own LUT (Q7); verify the graphs during implementation, and the Qwen MTP, DFlash and Gemma MTP GPU runs check parity; spec executors build per-group metadata                                                                                                        |
| Spec executors that copy one `kv_metadata` to every group (`qwen_mtp_spec_step_executor.rs:2507-2559`)                                                                                                                                                                                                                               | build per-group metadata; adapter unit tests per executor                                                                                                                                                                                                                                                       |
| Recurrent pages now retypable: a late zero or copy could hit KV bytes                                                                                                                                                                                                                                                                | recurrent pages leased like KV; ops ordered on the compute stream before the forward                                                                                                                                                                                                                            |
| dKV and disagg sub-range registration (arena must be registered first, before any handshake, for both `engine-dkv` and `engine-disagg`; leaf units overlap one another; the VMM arena is not one allocation, so UCX needs `UCX_CUDA_COPY_REG_WHOLE_ALLOC=off` or `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM=0`)                      | the connector's split-unit refusal is kept and names the remedies, and since every leaf unit spans the arena one remedy is mandatory under VMM; arena fields on `DkvDeviceBuffers` and `TransferLayout`; no-fabric path refused; registration-order tests for dkv and disagg (8.3)                              |
| dKV server packing granularity grows to `H` (up to 466 MiB), with recurrent blocks of 54 to 72 MiB                                                                                                                                                                                                                                   | server-side sizing check in the rollout note (4.3)                                                                                                                                                                                                                                                              |
| dKV share purge on rollout (`kv_config_hash` v4); owner-approved                                                                                                                                                                                                                                                                     | announce; one cold-cache period per tenant                                                                                                                                                                                                                                                                      |
| PR 1a or PR 1b slips or MEF republish lags (K3 needs TP8 hardware)                                                                                                                                                                                                                                                                   | PR 2's model-independent steps (1, 2, additive 4) proceed in parallel; steps that delete the per-layer ABI or flip registry entries wait for the relevant registry change on main; no per-layer fallback is kept                                                                                                |
| Flash-Next PLE stays slot-indexed workspace                                                                                                                                                                                                                                                                                          | documented in 3.18; workspace slot allocator replaces `StateSlotTable`; follow-up for a pooled PLE form                                                                                                                                                                                                         |
| Spec shadows and ring as `Scratch` leaves: one page per seated request pins a coarse huge page, and scratch pages are charged at admission                                                                                                                                                                                           | at most `max_batch_size` pages per leaf, no more than today's batch-indexed shadow; request-aware placement; same fragmentation measurement (6.1)                                                                                                                                                               |
| Shadow graph changes (PR 1a Flash-Next MTP, PR 1b K3 DSpark) change rollback numerics                                                                                                                                                                                                                                                | rollback equivalence tests, greedy parity against the pre-change MEFs; table filled from batch position until PR 2 (9.0)                                                                                                                                                                                        |
| Rung publish under `--overlap` and spec decode                                                                                                                                                                                                                                                                                       | stamp/retire machine with rollback rule and `pool::` tests under simulated overlap (5.1); decode-time rungs best-effort under spec decode                                                                                                                                                                       |
| Preempt/readmit livelock                                                                                                                                                                                                                                                                                                             | admission barrier, the single victim rule (youngest other than the head, head self-preempts only when alone) and step-defined progress (3.13), property test (8.2)                                                                                                                                              |
| Padded batch rows alias live state (graph capture replay, spec capture)                                                                                                                                                                                                                                                              | id 0 for recurrent and scratch rows, all-zero LUT rows, one reserved PLE padding slot; `step_inputs.rs` and `invariants.rs` assertions (3.5, 3.18)                                                                                                                                                              |
| **PP integration is large** (about 7k lines; the coordinator's ring ids become absolute window ids; stage-side adapter; per-leaf stage tier and export; wire, manifest and schema-version bump)                                                                                                                                      | PP is its own commit series; if it proves rough it is deferred to a follow-up PR; the `legacy_kv.rs` shim and the class-based PP path survive temporarily, with PP's stage dKV tier and disagg export refused at boot, the only documented exception to goals 1 and 5 (3.15, 9.3 item 13)                       |
| PP stages with different leaf ratios                                                                                                                                                                                                                                                                                                 | refused at boot (3.15); the stage split has to change: padding only grows a stride, so it cannot reconcile different stage ratios                                                                                                                                                                               |
| Preempt resume recomputes more than before for models with sparse rungs                                                                                                                                                                                                                                                              | derived rung ladder (5.2); Park/Swap follow-up if measured                                                                                                                                                                                                                                                      |
| Decode-reserve constant mis-sized now that the flags are gone                                                                                                                                                                                                                                                                        | internal constant logged at boot; admission tests; tune from the GPU matrix                                                                                                                                                                                                                                     |
| No GPU CI for most models; matrix runners unavailable                                                                                                                                                                                                                                                                                | manual matrix gate (9.1 step 10) with a timeout guard and RDE fallback                                                                                                                                                                                                                                          |
| Latent per-class vs global LUT width bug in capture (1.6)                                                                                                                                                                                                                                                                            | removed by one global width                                                                                                                                                                                                                                                                                     |

### 9.3 Resolved decisions

Items 1 to 12 were recorded from the owner's review of Rev 1 and items 13 to
17 from the owner's answers to the independent review of Rev 2 (all
2026-10-13). Each answer is applied where it matters; section numbers show
where.

1. **Q1 (revised twice; current form, see items 15 and 16).** Prerequisites
   PR 1a (Qwen family) and PR 1b (K3) migrate K3 (base, -ep, DSpark, proxies
   and probes) and Qwen3.8-Flash-Next (base and MTP) to the pooled recurrent
   ABI and move spec shadows and the spec ring to row-id addressing, against
   today's manager. PR 2 stacks on them, so no per-layer or batch-indexed
   recurrent ABI and no pinned-workspace fallback remain, and all recurrent
   live state, spec shadows and the spec ring are fungible leaves. PLE stays
   slot-indexed workspace (the one non-fungible recurrent-adjacent item),
   served by a workspace slot allocator; a pooled form is a follow-up.
   (9.0, 3.16, 3.18, 6.)
2. **Q2.** No new `kv-jenga` crate. All new code is inside
   `max/mach/crates/engine-kv` with rewritten contents; "Jenga" is an
   implementation detail and no crate or directory carries the name. The
   pure bookkeeping is the `pool/` module tree, kept GPU-free by the
   `device` cargo feature, `#![forbid(unsafe_code)]`, an import-boundary test,
   and `cargo test -p engine-kv --no-default-features` with `pool::`
   filters. (3.1, 8.5.)
3. **Q3.** `--max-num-sequences` is deleted. (7.1.)
4. **Q4.** `dispatch.rs` is carried over unchanged. (7.4.)
5. **Q5.** The `kv_config_hash` v4 purge is approved. dKV supports leaf
   sub-range units with a small change (leaf-view `DkvDeviceBuffers`;
   blocks addressed as `ptr + block_id * stride`); the whole arena is
   registered first and before any handshake, for both dKV and disagg. The
   arena is a sub-range of MLRT's VMM arena, not one allocation, so the
   remedies are `UCX_CUDA_COPY_REG_WHOLE_ALLOC=off` or
   `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM=0`, with the connector's
   split-unit refusal kept (corrected in Rev 3). Requirements and tests are
   in 4.3 and 8.3.
6. **Q6.** `--disagg-export-page-cap` is dropped; export leases are pinned
   pages charged to the request at admission. (3.14, 7.1.)
7. **Q7.** Verified that no graph needs shared page ids (every group has its
   own `lookup_table` input; sharing today is mach wiring one class tensor).
   The compound-leaf mechanism is removed; every group is an independent
   leaf with its own LUT, and spec executors build per-group metadata. Risk
   recorded: Python MTP/DFlash draft graphs are not yet confirmed to make no
   equal-page-id assumption, verified during implementation. (3.3, 3.16, 9.2.)
8. **Q8.** Preemption stays recompute-only: commit full pages to the prefix
   cache and release; resume is normal admission with a prefix hit (local
   or dKV) and recompute. Park, Swap, the swap cost model and the decision
   API are removed and listed as follow-ups. Normal dKV offload, rungs and
   async overlap stay. (5.4, 2.)
9. **Q9.** Backpressure, watermark and decode-reserve flags are folded into
   demand-based admission now; the decode reserve is an internal constant
   and the flags are deleted. (3.13, 7.1.)
10. **Q10.** `KVRetention` priority and TTL are dropped; one default
    eviction bucket. (3.9.)
11. **Q11 (refined in Rev 3).** No general coordinator-side PP geometry
    negotiation; PP requires identical leaf ratios on every stage, mach
    refuses to boot otherwise, and the coordinator takes `M = min over
    stages` (agreement on `M` is not geometry negotiation); each stage keeps
    its own `H`. (3.15.)
12. **Q12.** The implementer (Claude) runs the manual GPU matrix, through
    bazel remote execution (with a timeout guard in case no runners are
    available) or the RDE workspace `bez/india` (kubernetes deployment, GPU
    count configurable). The matrix is small and 9.1 step 10 says which
    models run where.

Answers recorded 2026-10-13 (owner, on the independent review of Rev 2):

13. **PP is in scope for PR 2 (review B1, M8).** The PP coordinator's
    `PagePool` and `PrefixCache`, the stage dKV tier, the export path and
    the coordinator's ring-LUT windows (`engine-driver/src/pipeline*`,
    `engine-pp`) are replaced by `pool::Engine` and deleted; they are added
    to the background (1.1, 1.12), the design (3.15), the deletion list (7.1,
    7.2) and the tests (8.1, 8.3). Plan agreement follows the reviewer's M8
    correction: identical leaf ratios across stages, `M = min over stages`
    carried by the existing `negotiate_pages` path, still no general
    geometry negotiation. Each stage gets a stage-side `UnifiedKvCache`
    adapter (3.15), and the class-keyed wire, manifest, contract and config
    change with a `PIPELINE_SCHEMA_VERSION` bump (Rev 3.1, A-M1). **Fallback
    (the only documented exception to goals 1 and 5):** if PP integration
    proves rough during implementation, it may be deferred to a follow-up PR
    (9.1 step 8a is a separable commit series); the old class-based PP path
    then keeps compiling against the minimal retained shim
    `engine-driver/src/pipeline/legacy_kv.rs` (moved there in step 4; the
    manager subset plus `KVCacheManager::new` in `pipeline_main.rs:391` and
    `compute_num_partitions` in `pipeline_stage_runner.rs:464`), which is the
    only code that survives under the fallback besides the old PP pool,
    cache, class-based sizer and wire themselves, deleted in the PP
    follow-up. **Under the fallback, PP's stage dKV tier and PP disagg export
    are refused at boot** (with a test), because the connector and export
    types they import (`KVConnector*`, `GroupBlockOps`, `ProbedDepth`,
    `ExportSnapshot`, `KVLayout`, `KvTransferConnector`) are rewritten per
    leaf in step 7 and not shimmed (Rev 3.2, MJ-1). The old manager is
    deleted in step 8b, after steps 7 and 8.
14. **Padding is out of scope (review B3, M4, M5, M11).** Pretend padding
    does not exist; no current model needs it. It is added before
    DeepSeek-V4.1 support. This design has exact geometry only: `H` is the
    LCM of the leaves' page bytes, every leaf view is packed and
    `page_stride` stays `-1`, matching today's MEFs. The padded search, the
    12.5% bound, padded recurrent rows and positive `page_stride` paths are
    removed. B3 (`qwen3_5.py:183`'s hardcoded stride) becomes a constraint
    the padding follow-up must fix, not PR 1 work; M5 is moot. For M4,
    `MIN_HUGE_PAGES = 256` is dropped and replaced by boot check A
    (`M >= n_leaves + 4`); 6.1 recomputes pool sizes and huge-page counts.
    (2, 3.4, 3.5, 6.1.)
15. **PR shape (review M10).** The prerequisite splits into PR 1a (Qwen family:
    Flash-Next pooled recurrent + PLE handling, Flash-Next MTP shadow and the
    Qwen MTP ring-only mach changes) and PR 1b (K3: base, -ep, proxies and
    probes, DSpark including its executor, which today rejects pooled state, and
    its shadows). PR 2 stacks on both; its model-independent parts (the `pool/`
    module, view shim, device adapter, unit tests) proceed in parallel before
    1a/1b republish. 1a and 1b are not small. (9, 9.0, 9.1.)
16. **Spec shadows, spec ring and draft models live in the fungible slab
    (review M1, M2).** As in the Python MAX serve manager (scratch leaves,
    `cache_params.py:108-118`, `scratch_coordinator.py`; draft models as
    children of one slab), draft KV groups are leaves, and the MTP and DSpark
    recurrent shadows and the spec ring are `Scratch` leaves allocated per
    seated request, freed with the request through its lease, addressed by
    row-id tables, charged at admission and never evicted while held. The
    graph changes (batch-indexed to row-id) are in PR 1a (Qwen) and PR 1b
    (K3 DSpark). They are removed from the workspace table; what remains is
    indexer score scratch, vision inject (both re-examined and justified)
    and PLE. (3.3, 3.16, 3.18, 6, 9.0.)
17. **Concurrency invariant (review B2).** "Seated requests <=
    `--max-batch-size`" is permanent. `StateSlotTable` and `state_slot_idx`
    are replaced for the one remaining slot-indexed input (Flash-Next PLE) by
    a workspace slot allocator in `pool::Engine`, `workspace_slot_idx`, and
    `Zero` on every allocation; everything else is row-id addressed. The slot
    space is `max_batch_size + 1`, the last slot being a reserved inert
    padding slot. (3.12, 3.18.)

**Open questions.** None block the design. Items to verify during
implementation, not decisions: the Python MTP/DFlash draft graphs and equal
page ids (Q7), the K3 KDA kernels' page-major row indexing (9.0), whether the
M3.1 PP stage split keeps identical ratios (Gemma-4 does by construction,
25 sliding and 5 global layers per stage, 3.15), whether the Qwen3.8 ring
export already covers every ring user (3.16), that each scratch leaf's graph
writes before it reads (`ScratchInit`, 3.16), and the weight and reserve
figures behind 6.1.

### 9.4 Implementation guide

This section collects the implementation decisions (I1 to I12 of the approval
review) in one place for the implementer. Each is also stated where it
matters; section numbers show where.

**Crate and type ownership (I1, I3; 3.1, 3.4, 3.10).**

- `engine-core` owns the scheduler-facing value types and traits: `LeafId`
  (`u16`), `KvAdmit`, `Admitted`, `KvRefusal`, `KvDemand`, `KvDemandQuery`,
  `KvStats`, `KvStepInputs`, `KvLease` as an opaque `Box<dyn KvLeaseHandle>`,
  the traits `KvManager` and `KvDevice`, the registry's `LeafDecl`
  declarations and `memory_budget`. It never imports `pool`.
- `engine-kv::pool` has its own pure mirror types (`pool::spec::{LeafSpec,
  KvSpec, ...}`) with no `engine-core` import. The adapter (`manager.rs`,
  `step.rs`) converts and derives `pool::KvSpec` from `ModelParams`.
- Planner entry points: `pool::geometry::plan(&KvSpec, pool_bytes) -> Plan`
  and `pool::Engine::new(Plan, EngineConfig)`. The PP coordinator builds
  `Plan` from the agreed `(ratios, M)` with `Plan::from_agreed(..)`; stages
  build their device layout from their own `plan(..)` truncated to `M`.
- No new crate. PP code stays in `engine-driver`/`engine-pp`; the stage-side
  adapter is `UnifiedKvCache` in stage mode (3.15).

**How each commit in 9.1 stays compiling (I2).** Every commit passes
`cargo check --locked --workspace --all-targets`. Step 3 adds the new
`engine-core` types beside the old ones; steps 3 to 8 delete nothing; the
deletions (step 6's recurrent tables and windowed special paths included) land
together in step 8b ("remove old manager"), after the driver, `engine-dkv` and
`engine-disagg` have stopped using the old manager in steps 7 and 8; the PP
class-based KV code is moved to `pipeline/legacy_kv.rs` in step 4 so PP
compiles throughout, and step 8a deletes it. Under the PP fallback the PP
stage dKV tier and disagg export are refused at boot (3.15) and a test
asserts it. `cargo test --locked --workspace` is green at every commit
boundary from step 1 to step 2 and at least from step 8 onward.

**Seat, slot and padding rules (I4; 3.5, 3.12, 3.18).** A request stops
counting as seated at `release`/`preempt`; its scratch pages stay in the lease
until it drops, but its seat and PLE slot are freed immediately. Every PLE
slot allocation emits `Zero`. `workspace_slots = max_batch_size + 1`; the last
slot is a never-allocated padding slot; padded recurrent and scratch rows use
id 0 and padded paged rows an all-zero LUT row.

**`DECODE_RESERVE_PAGES` starting value (I5; 3.7, 3.13).** Per running decode
row: 1 page for each `Full` leaf (only when its last page is full), plus 1
turnover page per `Window` leaf, and 0 for recurrent and scratch leaves. Under
spec decode, reserve `ceil((K+1)/page)` per full leaf (`2(K+1)` under
overlap), consistent with the scheduler's spec reserve widths
(`scheduler.rs:1853-1863`). The value is logged at boot and tuned from the
GPU matrix.

**Other decisions.**

- **Shadow row table before PR 2 (I7; 3.16).** PR 1a and PR 1b fill the new
  shadow row-id input with `row = batch_pos * num_layers + layer` over a
  `max_batch_size`-row pool (today's addressing); PR 2 changes only the
  filler to `scratch_id * num_layers + layer`.
- **PP coordinator leases (I8; 3.15).** A coordinator `KvLease` drops when
  every stage has acknowledged retiring the batch, using the per-stage retire
  acknowledgement in `engine-pp/src/coordinator.rs` (`Lease` at `:79`), keyed
  by leaf.
- **`ScratchInit` (I9; 3.16).** Ring and shadows are `None` (written before
  read); PR 1a and PR 1b verify this per graph and declare `Zero` where a
  graph reads first.
- **Spec-decode rungs (I10; 5.1).** "Known at stamp" holds only for
  non-speculative rows; spec rows publish prompt-end and prefill rungs plus a
  terminal rung at retire-on-release when `depth % page == 0`.

**Per-PR acceptance criteria.**

| PR                  | Accepted when                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
|---------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| PR 1a (Qwen family) | Graph signature tests pass; the Flash-Next MTP graph has the new shadow row-id input (scatter/gather by row); the Qwen MTP executor refuses a sidecar without `recurrent_state_rollback = "ring"`; greedy parity against the pre-change MEF on fixed prompts (64 tokens, temperature 0) gives identical tokens; republished MEF sidecars declare the pooled layout; the registry switch is in the same PR; registry golden regenerated                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| PR 2                | 8.1 to 8.3 green; `cargo clippy --locked --workspace --all-targets -- -D warnings` clean; `cargo test --locked --workspace` and the feature-set runs green; the new CI step green; registry golden regenerated and `registry_plans` golden checked in; the 9.1 step 10 matrix passes (greedy parity, no throughput regression at equal memory, higher prefix hit rate) and the fragmentation gate is evaluated (below); **no interim standalone buffers remain** (owner requirement, 2026-10-14): the PR 1a/1b shadow pools (`shadow_pool.py`, the executor-owned K3 DSpark and Flash-Next MTP shadow pools, the `kv_sizing` shadow reserve) and the spec ring are gone, every one of them is a `Scratch` leaf of the single arena, and any future KV scale data (FP8/FP4) is either inside its leaf's page or its own leaf; the only memory outside the arena is the listed non-persistent workspace (indexer score scratch, vision inject) and Flash-Next PLE (follow-up) |

**Exact test commands.**

```bash
# PR 1a (Python; plus the internal Flash-Next graph tests)
./bazelw test //max/python/max/pipelines/architectures/unified_mtp_qwen3_5/...
# PR 1a / 1b (mach)
cd max/mach
cargo test -p engine-core model_registry
cargo test -p engine-rt qwen_mtp
cargo test -p engine-cli registry_contract        # regenerate the golden
# PR 2: the commands of 8.5, in particular
cargo test -p engine-kv --no-default-features
cargo test --locked --workspace
```

**The new CI step (I12; 3.1, 9.1 step 1).** Add
`cargo test -p engine-kv --no-default-features` to
`.github/workflows/machEngine.yaml`, next to the existing
`cargo test --locked --workspace` step (about `:304-326`).

**How the fragmentation gate is evaluated (I11; 6.1).** Once, on the 9.1
step 10 runs for K3 (TP8, DSpark) and Qwen3.8-27B (B200, MTP), over at least
10 minutes of the above-capacity phase of each run. The gate trips if the
stranded fraction is above 25% sustained or retypes are more than 30% of all
evictions; the numbers are reported in the PR description, and a trip is
escalated to the owner before merge.

## Appendix A. Reference designs

Read for ideas only; no code is reused and no dependency is added.

- **`rust_kv/kv-core`.** Geometry planner: exact LCM then padded search on
  the `lcm(row_bytes)` grid, cost = mean padding + (stranded + null) /
  budget (`rust_kv/kv-core/src/geometry.rs:254-502`). Block pool: little
  blocks over typed huge blocks, retype only when fully unreferenced, per-leaf
  LRU free lists plus a huge-block LRU, whole huge block 0 as null
  (`rust_kv/kv-core/src/pool/block_pool.rs:74-659`). Prefix-hit algebra:
  full run from root, window suffix of `ceil((w-1)/page)` blocks, recurrent
  deepest boundary, scratch neutral, joint fixed point
  (`rust_kv/kv-core/src/prefix_hit.rs:45-368`). Weak points taken as
  lessons: window under-reservation (`geometry.rs:575`), unweighted
  padding cost, uncoordinated eviction, no request-aware placement. Mach
  adopts only its exact-LCM step; the padded search is out of scope (2).
- **`rust_kv/kv-tier-connector`.** Host/disk tier on the same pool, presence
  masks per leaf, exact loads, ordered commit/release queue
  (`rust_kv/kv-tier-connector/src/connector.rs:60-442`). Not supported here.
- **MAX Python Jenga.** Tokens-uniform pages, `uint8` slab per device, strided
  leaf views with `page_stride`
  (`max/python/max/nn/kv_cache/cache_params.py:448-545`), recurrent
  leaves addressed by layer-major row tables (`cache_params.py:1072-1185`),
  live/successor checkpointing with page-aligned chunk cuts
  (`recurrent_coordinator.py:51-366`), two-phase connector loads where a refusal
  is a miss (`jenga_block_manager.py:681-877`).
- **Mojo port** (internal): host-only port; its test documents fragmentation
  OOM as expected.
- **dKV server.** Own Jenga page geometry, `page_bytes = lcm(block_bytes)`,
  pages converted across groups when free
  (`dkv/dkv-server/src/store/geometry.rs:6-160`,
  `dkv/docs/architecture.md:180-205`).
- **Jenga paper** (Zhang et al., 2025, "Jenga: Effective Memory Management
  for Serving LLM with Heterogeneity"): two-level LCM allocator,
  request-aware placement, per-type prefix rules with an intersecting
  common hit, eviction that keeps a prefix's pages across types together.
  Adopted: all four.
- **vLLM hybrid manager:** equal page bytes by inflating attention block
  size, one global LRU keyed by `(hash, group)`, per-spec
  `find_longest_cache_hit`, fixed-point coordinator, mamba "align" mode.
  Not adopted: byte-uniform pages (forces block-size inflation and hash
  re-chunking). Adopted: per-spec hit rules and the fixed point.
- **SGLang:** static SWA/mamba pool ratios with tombstoned radix nodes.
  Not adopted: a static split is exactly the stranding this design removes.

## Appendix B. Review disposition

Rev 3.1 dispositions of the approval review (`approval.md`: 4 Major, 12
Minor, 10 Nit, 12 Implementation notes) are in the second table below; the
first table is the Rev 3 record.

How each finding of the independent review of Rev 2 (`review.md`: 3 Blockers,
12 Major, 14 Minor, 8 Nit) was handled in Rev 3. "Owner" means the owner's
answers of 2026-10-13 (9.3 items 13 to 17) overrode the review's suggested
fix.

| ID  | Disposition                                                   | How, and where                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
|-----|---------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| B1  | Applied (owner: PP in scope)                                  | PP added to the inventory (1.1, 1.12), design (3.15: one `pool::Engine` per pipeline replica, per-leaf page tables, ring LUT becomes absolute-LUT window leaf, per-leaf stage tier and export, `--admission-queue` kept narrowed, `--prefix-cache` subsumed), deletion list (7.1, 7.2), tests (8.1, 8.3), order of work (9.1 step 8a). Explicit fallback in 3.15 and 9.3 item 13: PP may defer to a follow-up PR and keep its current manager, the only documented exception to goals 1 and 5                                                 |
| B2  | Modified (owner: invariant permanent; consistent with item 4) | "Seated requests <= `--max-batch-size`" stated as the permanent invariant and enforced in `admit` (3.12). `StateSlotTable` and `state_slot_idx` replaced for PLE by a workspace slot allocator in `pool::Engine`, `workspace_slot_idx` and `Zero` on reuse (3.18), not by a `Scratch` leaf (PLE is slot-indexed, not row-id addressed); `LeafKind::Scratch` is used for shadows and ring instead. PR 1a's new pooled+PLE `StatePoolLayout` variant listed (9.0). Section 0 no longer claims "no per-layer ABI remains" without that exception |
| B3  | Moot for PR 1 (owner: padding out of scope)                   | With exact packed geometry `page_stride` stays `-1`, so the hardcoded stride at `qwen3_5.py:183` cannot misread. Recorded as a constraint on the padding follow-up (2, 9.2), with the contract-test suggestion                                                                                                                                                                                                                                                                                                                                |
| M1  | Modified (owner: shadows in the slab)                         | Review suggested workspace; owner chose leaves. DSpark and MTP shadows are `Scratch` leaves (3.3, 3.16, 3.18, 6, 9.0, Q1), with graph changes in PR 1a and PR 1b                                                                                                                                                                                                                                                                                                                                                                              |
| M2  | Applied, adapted to item 4                                    | Ring row ids are built from the scratch page id, never batch position or live id; `step_inputs.rs` assertion (3.16, 8.3)                                                                                                                                                                                                                                                                                                                                                                                                                      |
| M3  | Applied                                                       | 3.5, 4.3, 8.3, 9.2, Q5: arena is not one allocation; remedies `UCX_CUDA_COPY_REG_WHOLE_ALLOC=off` or `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM=0`; connector split-unit refusal kept; leaf units overlap; arena-first registration for both `engine-dkv` and `engine-disagg`, tested for both                                                                                                                                                                                                                                                |
| M4  | Modified (owner: drop the floor)                              | `MIN_HUGE_PAGES = 256` removed; boot check A (`M >= n_leaves + 4`, justified in 3.4); 6.1 recomputes pool sizes for B200 and H100 with huge-page counts, retype and fragmentation impact, a K3 and Qwen3.8 measurement with a decision gate (9.1 step 10); explicit statement that no model fails the check on its target hardware and that K3 TP8 cannot boot on H100 or B200 because of weights (6.1, 9.2)                                                                                                                                  |
| M5  | Moot                                                          | The padded search no longer exists (3.4)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| M6  | Applied                                                       | `can_satisfy` is one greedy allocation simulation, evictable pages counted once, pinned pages excluded (3.6); oracle test with an evictable page of the demanding leaf (8.1)                                                                                                                                                                                                                                                                                                                                                                  |
| M7  | Applied                                                       | Admission barrier (strict head-of-line), progress defined in steps under overlap, `MAX_EXTEND_OOM_SELF_PREEMPTS` kept (3.13, 5.4); property test that the oldest request completes (8.1, 8.2)                                                                                                                                                                                                                                                                                                                                                 |
| M8  | Applied (owner: use the reviewer's correction)                | Identical leaf ratios on every stage, `M = min over stages`, per-stage `H`, no general negotiation (3.15, section 6, Q11)                                                                                                                                                                                                                                                                                                                                                                                                                     |
| M9  | Applied                                                       | Two-phase stamp/retire rung machine, rollback rule, failed successor skips the rung without preempting, decode-time rungs best-effort under spec decode (5.1, 5.2, 5.4); `pool::` tests under simulated overlap (8.1)                                                                                                                                                                                                                                                                                                                         |
| M10 | Modified (owner: split into 1a and 1b)                        | PR 1a (Qwen family) and PR 1b (K3, including the DSpark executor) with mach-side change lists, honest sizing, and PR 2's model-independent parts in parallel (9, 9.0, 9.1, 9.2)                                                                                                                                                                                                                                                                                                                                                               |
| M11 | Modified                                                      | Padding parts dropped (owner). Kept: the `2^31` row-span check (3.4); the offset-0 layout (3.5) is adopted (rev 3.4), so `N = H` is aligned for free. No `rows_per_page > num_layers` parity case, since there is no padding                                                                                                                                                                                                                                                                                                                  |
| M12 | Applied                                                       | All listed items added to 7.1 and 7.2 with keep or delete decisions; `--prefix-aware-prefill` and `MACH_SPEC_CAPTURE_MIN_FREE_MB` listed as kept, not KV knobs                                                                                                                                                                                                                                                                                                                                                                                |
| m1  | Applied                                                       | 1.5 description clarified (min on the main path, capped and window-tail variants beside it)                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| m2  | Applied                                                       | K3 refusal `:703-704` and `:709` (3.18); K3 builder `:3069` and 0.40B builder `:2726` (1.3, 6, 9.0); `spec_draft_kv_group` singular `:1552-1621` (3.3)                                                                                                                                                                                                                                                                                                                                                                                        |
| m3  | Applied                                                       | FLUX cited at `engine-core/src/diffusion.rs` (section 6)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| m4  | Applied                                                       | `mla_dispatch_test.rs` and `engine-kv/tests/data/` excluded from the 7.2 deletion, kept in 7.4                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| m5  | Applied                                                       | `build_per_group_metadata` moves to the adapter, indexed by leaf, `group_dims` from per-leaf max lengths (1.1, 3.1, 7.4)                                                                                                                                                                                                                                                                                                                                                                                                                      |
| m6  | Applied                                                       | Chain sweep names the three cases (3.9); test in 8.1                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| m7  | Applied                                                       | Decode reserve per leaf kind (3.7); admission test (8.1)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| m8  | Applied                                                       | GPU parity test moves to `engine-driver/tests`; 8.4 and 8.5 fixed                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| m9  | Applied                                                       | Self dev-dependency for the `testing` feature, `--test 'prop_*'` glob, CI step for `--no-default-features` (3.1, 8.2, 8.5, 9.1)                                                                                                                                                                                                                                                                                                                                                                                                               |
| m10 | Applied                                                       | Capture warmup through reserved warmup requests (3.5)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| m11 | Applied (padding part dropped)                                | dKV server packing granularity caveat and server-side sizing check in the rollout note (4.3, 9.2)                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| m12 | Applied                                                       | Full-class LUT overrun and the wrong `directory.rs:1549-1550` comment described correctly (1.6)                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| m13 | Applied                                                       | Successor memory cost quantified for Qwen3.8-27B and K3 (3.7)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| m14 | Applied                                                       | `connector.rs:2177,5864` (4.3)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| n1  | Applied                                                       | Header says a 3-PR stack                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| n2  | Applied                                                       | K3 `H` given as 488,374,272 B (465.75 MiB) (section 6)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| n3  | Applied                                                       | About 52 us (5.5)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| n4  | Applied                                                       | `k_eq_v` label dropped; arity 2 (section 6)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| n5  | Applied                                                       | 71 `fn` items (1.7)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| n6  | Applied                                                       | `:2437` shape comment cited (1.2)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| n7  | Applied                                                       | Prompt-end rung at the deepest boundary strictly below `prompt_len` (5.2)                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| n8  | Applied                                                       | `set_retention` (`traits.rs:1248`) added to deletions (3.9, 7.2)                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |

### Approval review (Rev 3 -> Rev 3.1)

Verdict was CHANGES_REQUIRED with 0 Blockers. "A-M", "A-m", "A-n" and "A-I"
are the approval's Major, Minor, Nit and Implementation-note findings (its
MJ, mn, nt and I numbers). All are applied; none reopens an owner decision.

| ID    | Disposition | How, and where                                                                                                                                                                                                                                                                                                                                                                                                               |
|-------|-------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| A-M1  | Applied     | PP stage-side device adapter (`UnifiedKvCache` stage mode; runner reads `leaf_view`/`leaf_binding`); item 13 fallback made implementable by a minimal retained shim `pipeline/legacy_kv.rs` (moved in step 4, deleted in step 8a); PP proto, manifest, contract, config and export-overlap inventory with a `PIPELINE_SCHEMA_VERSION` bump (1.1, 1.12, 3.15, 7.2, 9.1 steps 4 and 8a, 9.3 item 13)                           |
| A-M2  | Applied     | The nonexistent snapshot-shadow change and `rec.state.shadow` for the Qwen3.5/3.8 family dropped (ring only; mach refuses a sidecar without `recurrent_state_rollback = "ring"`); the real Flash-Next MTP and K3 DSpark shadow changes specified (row-id input replacing `arange(batch)`, scatter write, gather read); wrong directory and 3.4's ring-stride sentence fixed (3.3, 3.4, 3.16, 3.18, 6, 9.0, 9.1 step 10, 9.2) |
| A-M3  | Applied     | `workspace_slots = max_batch_size + 1` with a reserved never-allocated padding slot; padded recurrent and scratch rows use id 0 (null region), padded paged rows an all-zero LUT row; assertions in `step_inputs.rs` and `invariants.rs` (3.3, 3.5, 3.10, 3.16, 3.18, 8.3, 9.2)                                                                                                                                              |
| A-M4  | Applied     | 3.13 is the single source: victim is the youngest seated request other than the head (prefilling rows included, no cap); head self-preempts only when alone, after pins and leases drain; preempted request keeps arrival order; `MAX_EXTEND_OOM_VICTIM_PREEMPTS` skip deleted; 5.4 references 3.13 (3.13, 5.4, 7.2, 8.1, 9.2)                                                                                               |
| A-m1  | Applied     | K3 MI355X `M` about 35 to 65 including drafter weights, fallback reservation and prefill transients; K3 registry target 8xB300 row added; GB-as-GiB caveat (about 7% optimistic) stated (6, 6.1, 9.2)                                                                                                                                                                                                                        |
| A-m2  | Applied     | Qwen3.8-27B H100 column marked hypothetical (NVFP4 needs SM100; documented deployment is B200), no longer called the lowest count; the step 10 matrix uses B200 (6.1, 9.1)                                                                                                                                                                                                                                                   |
| A-m3  | Applied     | PP ring risk row and open question dropped; the only ring is the coordinator's `restore_tables`, so the change is coordinator-side id assignment and no stage MEF changes; `restore_tables`/`window_begin` added to 7.2 (1.12, 3.15, 7.2, 9.2, 9.3)                                                                                                                                                                          |
| A-m4  | Applied     | PP plan agreement rides `capacity-{s}.json` -> `negotiate_pages` -> `agreed-pages.json` as `(ratios, M_s)`; each stage allocates exactly `M`; a stage lacking a leaf is refused; Gemma-4 dropped from the open question; M3.1's shared class becomes two leaves (1.12, 3.15, 9.3)                                                                                                                                            |
| A-m5  | Applied     | Type placement: `engine-core` owns value types, `KvLease` as an opaque handle and the traits; `pool` has pure mirror types; the adapter derives `KvSpec` in step 4 (3.1, 3.3, 3.10, 9.1 step 3, 9.4)                                                                                                                                                                                                                         |
| A-m6  | Applied     | `geometry::plan -> Plan`, `Plan::from_agreed` for the coordinator, `pool::Engine::new(Plan, EngineConfig)` (3.4, 3.15, 9.4)                                                                                                                                                                                                                                                                                                  |
| A-m7  | Applied     | `arena: (ptr, len)` on `DkvDeviceBuffers` and `TransferLayout`, registered first by `register_on_fabric` and `engine-disagg`; no-fabric path required to use the fabric and refused otherwise, with a test; UCX or VMM remedy mandatory because every leaf unit spans the arena (4.3, 8.3, 9.2)                                                                                                                              |
| A-m8  | Applied     | Every PLE slot allocation emits `Zero` (3.18, 8.1, 9.3 item 17)                                                                                                                                                                                                                                                                                                                                                              |
| A-m9  | Applied     | A request stops counting as seated at `release`/`preempt`; scratch pages stay leased, seat and PLE slot freed at once (3.12, 9.4)                                                                                                                                                                                                                                                                                            |
| A-m10 | Applied     | `can_satisfy` states disjoint (evictable counted only in step 3); the request's own hit pages excluded from the evictable supply; tests (3.6, 8.1)                                                                                                                                                                                                                                                                           |
| A-m11 | Applied     | Barrier held until the head has grown by its next chunk (or decode-reserve pages); 5.4 no longer says "cannot loop" (3.13, 5.4)                                                                                                                                                                                                                                                                                              |
| A-m12 | Applied     | PR 1a and PR 1b test commands and acceptance criteria made exact (9.0, 9.4)                                                                                                                                                                                                                                                                                                                                                  |
| A-n1  | Applied     | One phrasing: "per-request extra bytes" (3.3, 3.16)                                                                                                                                                                                                                                                                                                                                                                          |
| A-n2  | Applied     | Citations fixed: DSpark shadow allocation `:196-230`, Qwen ring table `qwen_mtp_spec_step_executor.rs:144-147,518,2350-2354`, `config.rs:1237-1263`, `bridge.rs:27-48`, `_ring_record_stride` at `:267`, `cache_params.py:640-660` dropped in favour of `3270-3300`                                                                                                                                                          |
| A-n3  | Applied     | `kimi_k3_with` `:5039` (1.3, 3.18, 6, 9.0)                                                                                                                                                                                                                                                                                                                                                                                   |
| A-n4  | Applied     | `park_state_checkpoint` and `stamp_state_copies` order corrected (3.13)                                                                                                                                                                                                                                                                                                                                                      |
| A-n5  | Applied     | CI runs default, dkv and otel features; nothing runs `--no-default-features` (3.1)                                                                                                                                                                                                                                                                                                                                           |
| A-n6  | Applied     | Offset-0 cost "at most 1% (Llama about 0.01%)" (3.5), now the layout (rev 3.4)                                                                                                                                                                                                                                                                                                                                               |
| A-n7  | Applied     | Boot check A's `4` stated as one uniform constant (3.4)                                                                                                                                                                                                                                                                                                                                                                      |
| A-n8  | Applied     | Four PP flags, named (3.15, 7.1)                                                                                                                                                                                                                                                                                                                                                                                             |
| A-n9  | Applied     | `PagePool` `pipeline.rs:197-261`, export entry points `export.rs:242,714`, `Coordinator` `engine-pp/src/coordinator.rs:93` (1.1, 1.12, 3.15, 7.2)                                                                                                                                                                                                                                                                            |
| A-n10 | Applied     | One engine per coordinator process (3.1, 3.15)                                                                                                                                                                                                                                                                                                                                                                               |
| A-I1  | Folded in   | Type ownership (3.1, 3.10, 9.4)                                                                                                                                                                                                                                                                                                                                                                                              |
| A-I2  | Folded in   | Commit compile order and step 6a "remove old manager" (9.1, 9.4)                                                                                                                                                                                                                                                                                                                                                             |
| A-I3  | Folded in   | `plan`, `Engine::new`, `Plan::from_agreed` (3.4, 3.15, 9.4)                                                                                                                                                                                                                                                                                                                                                                  |
| A-I4  | Folded in   | Seat counting and padding slot (3.12, 3.18, 9.4)                                                                                                                                                                                                                                                                                                                                                                             |
| A-I5  | Folded in   | `DECODE_RESERVE_PAGES` starting value (3.7, 9.4)                                                                                                                                                                                                                                                                                                                                                                             |
| A-I6  | Folded in   | PR 1a/1b commands and acceptance (9.0, 9.4)                                                                                                                                                                                                                                                                                                                                                                                  |
| A-I7  | Folded in   | Shadow row table filler before PR 2 (3.16, 9.4)                                                                                                                                                                                                                                                                                                                                                                              |
| A-I8  | Folded in   | PP coordinator lease semantics (3.15, 9.4)                                                                                                                                                                                                                                                                                                                                                                                   |
| A-I9  | Folded in   | `ScratchInit` `None`, verified per graph (3.16, 9.3, 9.4)                                                                                                                                                                                                                                                                                                                                                                    |
| A-I10 | Folded in   | Spec-decode rung "known at stamp" (5.1, 9.4)                                                                                                                                                                                                                                                                                                                                                                                 |
| A-I11 | Folded in   | Fragmentation gate evaluation (6.1, 9.4)                                                                                                                                                                                                                                                                                                                                                                                     |
| A-I12 | Folded in   | CI step for `--no-default-features` (3.1, 9.1 step 1, 9.4)                                                                                                                                                                                                                                                                                                                                                                   |

### Final approval review (Rev 3.1 -> Rev 3.2)

Verdict was CHANGES_REQUIRED (1 Major, 4 Minor) with a statement that a Rev 3.2
applying the fixes is approved without another review (`approval2.md`). Applied
2026-10-14; APPROVED.

| ID   | Disposition | How, and where                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
|------|-------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| MJ-1 | Applied     | Step 6a moved to step 8b (after step 8) and step 6's deletions folded into it, so every 9.1 commit compiles (9.1, 9.4, 9.0 reference); under the PP fallback PP's stage dKV tier and disagg export are refused at boot, with a test (3.15, 8.3, 9.3 item 13); legacy shim scope stated precisely: manager subset plus `KVCacheManager::new` (`pipeline_main.rs:391`) and `compute_num_partitions` (`pipeline_stage_runner.rs:464`; `dispatch.rs` kept), while `kv_tier.rs` `KVConnector*`/`GroupBlockOps`/`ProbedDepth` and `export.rs` `ExportSnapshot`/`KVLayout`/`KvTransferConnector` are not shimmed (3.15, 7.2, 9.3, 9.4) |
| m-1  | Applied     | 6.1 K3 MI355X row: 288 GiB per registry, transient not double-counted, "new budget is no worse than today's" with the `kv_sizing.rs` reasoning, boot-log comparison line (6.1)                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| m-2  | Applied     | `engine-dkv/src/manager.rs:41` (`LOAD_CORDON_DEADLINE`) cited in 3.13 rule 3 and in the load rollback paragraph (3.13, 4)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| m-3  | Applied     | A `Loading` victim cancels or cordons its in-flight dKV load before its pages count as freed (3.13 / 5.4 victim rule)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| m-4  | Applied     | 9.2 PP risk row now uses the shim wording of 3.15                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |

### Pool code review (`pool/`, follow-up commits on the stack)

Verdict was FIX_FIRST (1 Blocker, 3 Major, minors, 12 design-doc updates). The
fixes are follow-up commits on the same branch; this table records where the
design text changed.

| ID                                  | Disposition   | How, and where                                                                                                                                                                                                                                                                             |
|-------------------------------------|---------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| B1                                  | Applied       | `admit` references every local hit page of every leaf before any landing, fresh, scratch or live page is allocated; invariant: no page twice in one request or lease; slot-to-node check; regression test (3.8 step 4, 3.10 invariants)                                                    |
| M1                                  | Applied       | `can_satisfy` is the exact condition with per-leaf shared-unit budgets; the allocator respects them and is order-independent; property tests with random states and a brute-force oracle (3.6, 8.1, 8.2)                                                                                   |
| 4(a)                                | Decided       | Boot floor stays `M_MIN = n_leaves + 4`; the progress property is strict at the floor, property-tested with `extra_m = 0` (3.4 check A, 9.2)                                                                                                                                               |
| M2                                  | Applied       | Terminal rungs publish only the retired depth with no forward in flight; tests with preempt in flight, rollback and spec rows (5.1, 5.2)                                                                                                                                                   |
| M3                                  | Applied       | New invariants (queue keys, `dead_pending`, window reclaim, pending rungs); progress harness gates admission on the decode reserve, preempts with forwards in flight, releases the barrier on chunk growth; workload covers export leases and `Plan::from_agreed`; 256 default cases (8.2) |
| Minor: `stage_eviction_saves`       | Applied       | Filters before budget; call-order contract documented (5.3)                                                                                                                                                                                                                                |
| Minor: admit fallback               | Applied       | Bisection, and only for a lone request (3.10)                                                                                                                                                                                                                                              |
| Minor: `grow` atomic, `Oom.deficit` | Applied       | `grow` unwinds on a failed allocation; `deficit` is the real shortfall                                                                                                                                                                                                                     |
| Minor: overlap stamp                | Applied       | A stamp of a non-`Active` request is a counted no-op                                                                                                                                                                                                                                       |
| Minor: `Uncommitted`, `FAILED`      | Applied       | Bucket removed (3.9); failed saves are skipped by staging                                                                                                                                                                                                                                  |
| Minor: `DemandQuery` reserve (I5)   | Open          | Step 3 adds `DemandQuery { tokens_through, hit, spec_k, overlap, running_rows }`                                                                                                                                                                                                           |
| Minor: hot-path costs               | Open          | Cached per-page key and swept flag, perf only                                                                                                                                                                                                                                              |
| Minor: window anchor stride         | Applied       | `S = 8W`, main's `--dkv-offload-stride-windows` default; the interim `2W` filled the store at a third of main's tokens (5.3)                                                                                                                                                               |
| Minor: geometry and workspace       | Applied (doc) | `B` already excludes the workspace (3.4 constraint 4); adapter asserts it in step 4                                                                                                                                                                                                        |
| Deviations 1, 2, 3, 5, 6, 9         | Applied (doc) | 3.6, 5.3, 3.4 step 6, 4.4, 5.1, 3.9                                                                                                                                                                                                                                                        |
| Deviation 10                        | Applied       | Exact admission oracle added (8.1, 8.2)                                                                                                                                                                                                                                                    |

## Appendix C. Implementation notes

Where PR 2 deviates from the text above, one line per deviation, by
implementation step (9.1). Later lines supersede earlier ones where a step
changed a previous decision.

[Jenga test parity](jenga_test_parity.md) maps every principle tested by MAX's
Python Jenga KV tests (and the notable `kv_core` tests) to the mach test that
checks it, lists what was added, and records the intentional differences.

### Pool (steps 1 and 2, and the pool fix)

- Rev 3.4 (MAX's layout): the null region is huge page 0 (`N = H`), every leaf
  view starts at arena byte 0, and little id `i` is at `i * d_l`; usable huge
  page `h` (`1..=M`) holds ids `h * ratio_l ..`. The pool budget `B` buys
  `M = floor(B / H) - 1` usable huge pages (one fewer than the old
  `floor((B - N) / H)` whenever `N < H`); the arena is `(1 + M) * H`, so
  `pool_bytes` and the boot floor `M >= n_leaves + 4` count usable pages only.
  `kv_config_hash` stays layout-scoped on this axis: it folds page, row and
  ratio geometry, never the null region, offsets or `M` (v5 adds identity
  terms beside the geometry; see [dKV](../dkv.md#kv_config_hash-v5) for
  those).
  `create_view_at` is still used for the
  workspace regions.
- `reset_prefix_cache` evicts the cached pages no request holds and leaves held
  pages published (MAX's behaviour); it no longer unpublishes them.

- `can_satisfy` first consumed shared units before private evictable pages;
  the pool fix made it exact with per-leaf shared-unit budgets (`Grant`,
  `plan_demand`), so allocation is order independent (3.6).
- Save-before-evict is a separate pass, `stage_eviction_saves(budget)`, not
  inside allocation: pinning there would make `can_satisfy` unsound (5.3).
- `Plan` has a logical part and an optional byte `Layout`; `from_agreed` and
  `plan(..)` agree on `Plan::logical()`, because the PP coordinator has no
  `data_bytes` (3.4).
- `admit` falls back to a shallower joint hit only when no other request is
  seated (bisection); with others seated it refuses `NoRoom`. A lone request
  is admitted only under a hit that still lets a maximum-length request fit.
- At the boot floor (`M = n_leaves + 4`) fragmentation could still strand a
  lone request, so the allocator gained a scarcity rule: when pristine pages
  are fewer than leaves it packs into the leaf's own cached pages before
  opening another huge page (3.6). The threshold is a heuristic to revisit.
- All local hit pages are claimed before any landing allocation (B1), after a
  fuzz-found aliasing bug (3.8).
- The cordon deadline rolls the request back at once but keeps the load
  tracked and its landing pages pinned until `load_done` (4.4).
- `rollback` returns a lease for the pages it gives up: recurrent pages are
  leased (3.14).
- A terminal rung is published only at the retired depth with no forward in
  flight (`RecState.retired_tokens`, `inflight`) (M2, 5.2).
- `Bucket::Uncommitted` was removed (unpublished pages free at once); a stamp
  of a non-`Active` request is a counted no-op (`Stats.stamps_ignored`).
- `TierBackend` is not in `pool`: it lives in the adapter's `tier.rs` (3.1).
- The window anchor stride is `S = 8 * max W` (5.3), one stride for every
  cacheable window leaf behind `geometry::tier_window_anchor_stride`, main's
  `--dkv-offload-stride-windows` default for its widest window; a model with
  one window size keeps `8W`. The interim `2W` wrote half of every window
  chain; a Gemma-4-31B window block is ten full blocks, so the store filled at
  about a third of main's tokens, and the needle's serial re-ask over 48
  conversations became an LRU scan with no hits. Hot-path costs
  (`lowest_parked` scan, `sweep_dead` re-walk) are unoptimized. See
  `kv-cache.md`, sliding window.
- dKV has no recurrent-state support yet (the dKV owners' call: its
  allocator is wasteful for state pages). Recurrent and scratch leaves get no
  connector, unit or handshake group (`FabricLeaf.cacheable`), rungs are never
  saved, loaded or asked for, and a hybrid's joint hit takes attention pages
  from dKV only up to a device-resident rung. Main's
  `state_external_tier_unsound` mode (skip the recurrence over an external
  hit) is not reproduced: it serves wrong output.
- Window anchors are the stride windows plus the window ending at the prompt
  end (`(prompt_len - 1) / page`, what a resubmission hits, and
  `prompt_len / page` when the prompt is page-aligned). Without the
  prompt-end window a prompt whose hit depth falls short of the next stride
  endpoint had no window anchor: the GPU matrix's Gemma-12B dKV run at 2048
  tokens reloaded nothing. Decode-rung windows are not anchored; the
  branch-point window is anchored, and the terminal window stays `Default` in
  the cache without being one, so neither is written through and both reach the
  tier only by save-before-evict. A page-aligned prompt anchors both its
  prompt-end window and the whole prompt's.
- When no tier can save, every window leaf uses one stride priced by bytes,
  `geometry::local_window_anchor_stride` (at most an eighth of the full KV
  over the stride, capped at 16,384 tokens, never denser than `8 * max W`):
  at `8W` MiMo-V2.6-Flash's anchors outweighed its full-attention history and
  crowded it out of the pool. See `kv-cache.md`, sliding window.
- Boot checks A and B are tested on synthetic specs; golden `H` and ratios
  are the 3.4 worked examples, not all of section 6.
- The reference-model oracle checks hit depths, content tags and invariants;
  admission is checked by the `can_satisfy` soundness property, not by a second
  model.

### engine-core surface and the adapter (steps 3 and 4)

- Kimi K3 with DSpark does not plan under exact geometry: the drafter group
  adds a factor 5 to the LCM (2.27 GiB over the 1 GiB `MAX_HUGE_BYTES` cap),
  as do the 896-expert K3 proxies at TP8, so `plan` refuses them. Section 6.1
  gives 465.75 MiB for K3 with DSpark; that row is not served.
- The Qwen3.8 numbers in 3.4 and 6 assume the FP8 KV override; the registry
  golden is at bf16 defaults (`H` 720 MiB at TP1, 360 MiB at TP2).
- `KvManager::{can_satisfy, demand_for, resident_prefix_pages}` take a
  `replica`; `build_step` asserts one replica and `build_step_for` is the DP
  form. `commit` takes `CommitPhase::{Retired, Pages}`, `grow` returns
  `KvGrowError`, and `rollback` and `workspace_bytes` were added.
- `KvLease` is a cloneable `Arc` handle, not a `Box` (one detach, many holders).
- `RuntimeBridge::create_view_at` was defaulted to panic first and made
  required in step 3.
- The module names `lease.rs` and `transfer.rs` collide with the old files, so
  the lease handle lives in `manager.rs`, `derive.rs` is new, and the transfer
  seam is `leaf_transfer.rs`.
- Per-group dispatch metadata uses the batch's absolute
  `[q_max, max_cache_valid_len]` for every paged leaf, windowed included.
- The arena workspace carries only the PLE windows; indexer score scratch and
  vision inject stay executor-owned and are priced by the boot reserve.
- The boot reserve prices the allreduce signal buffers, 257 MiB per device:
  the base graph's on a plain boot, the spec adapter's on a spec boot. A spec
  boot loads its adapter in `load_spec_model`, before sizing, so the spec
  model's weights are measured as resident rather than reserved; the GPU
  matrix found `DFlash2` on Qwen3.8 at 0.9 OOMing at boot when they landed
  after the arena. The rest of the gap to main's `DFlash2` boot is MLRT page
  overhead (partly used 256 MiB VMM pages and unsynchronized frees), not an
  allocation; no reserve term models it.
- `UnifiedKvCache` makes one `alloc_gpu_tensor_zeroed_on` per device, a
  sub-range of MLRT's VMM arena (3.5).
- The registry golden gained `leaves@N` rows and `registry_plans.jsonl`.
- A draft leaf's fresh pages are zeroed (`ScratchInit::Zero` on every paged
  draft leaf, emitted at admission and on growth). A forward that does not
  run the drafter (`DFlash2`'s base-graph prefills: chunked, prefix-hit or
  batched prompts) never writes its cache, yet its window reads those
  positions. The per-class cache handed out never-written, zeroed pages;
  the pool recycles slots, so the drafter read other requests' K/V and
  Qwen3.8 `DFlash2` acceptance fell from 1.57 to 1.13.
- A huge page retyped to a different leaf than it last held marks its
  little pages stale, and each is zeroed when first handed out fresh
  (admission, growth, scratch). Attention loads the masked tail of a
  partial page, and another leaf's bytes read as bf16 K/V can be NaN,
  which survives the mask: Qwen3.8 `DFlash2` produced garbage from the
  first token on a `g0.full` page last typed to another leaf. Same-leaf
  reuse keeps the old behaviour (finite K/V of that leaf).

### engine-rt and scheduler (steps 5 and 6)

- The switch to the unified path is a constructor choice
  (`Executor::with_unified_kv`, `Scheduler::new_unified`), not a flag; the
  legacy paths were removed in step 8b.
- Per-group metadata is exposed as `kv_inputs.classes[g]`, one entry per paged
  leaf, so existing readers keep working (the type keeps its old name).
- The startup transient profile is not rebuilt over the unified cache; the
  reserve is the conservative fallback (`unified_reserve`).
- Spec capture sizing uses `UnifiedKv::pool_capacity()` (a joint pages
  estimate); unified DP uses one fixed LUT width per replica pool.
- The DFlash2 snapshot shadow stayed an executor-owned buffer (superseded
  below: DFlash2 now uses the ring); Flash-Next's MTP shadow is not declared,
  since no executor serves that graph (each request would hold a state-sized
  scratch page nothing reads).
- `KvManager::build_step_for` was added to the trait, and `DECODE_RESERVE_PAGES`
  is duplicated in `engine-core` (a test keeps the copies equal).
- The scheduler is conservative about retiring leases: any pending lease while
  a forward is in flight defers the head, and it tracks built-and-unretired
  steps itself.
- The admission gate applies only while decode rows run on the replica;
  otherwise `admit` alone decides. The barrier lifts by progress at tick start.
- Arrival order is `Request::received_at`; head, victim and barrier are per DP
  replica.
- The 30 s alone-and-stuck wait made `construct_batch` return `None` with work
  pending; step 8 parks the driver on `Scheduler::kv_wait_deadline()`.
- The policy sees seated requests first, oldest arrival first
  (`unified_seated_first`). A recompute resume goes to the back of the queue
  after every chunk, and the unseated requests ahead of it, which the claim
  round recycles behind a barrier or a head-of-line refusal, took the whole
  prefill budget every tick. The seated rows, the barrier's head among them,
  then never ran and nothing freed pages: a livelock with free pages and no
  batch (GPU matrix, Qwen3.8 MTP, 48 multi-turn clients).
- A seated continuing chunk of any request but the head passes the same
  decode-reserve gate as an admission (`unified_chunk_fits`), else it waits.
  Without it a seated prefill ran while a decoding head was held out of the
  prefill batch, its next chunk ran out of pages and preempted itself, and
  the next one did the same: the head never got a step.
- `construct_batch` logs a scheduler and pool snapshot (`engine::kv_stall`)
  every `STALL_WARN_TICKS` (1000) ticks in a row that build no batch while
  work waits and nothing is in flight. It changes no decision.
- The prefix-aware policy and the DP binder hash prompts per call (cost to
  watch on the GPU matrix).
- A decode step's host cost: the GPU matrix found the per-row grow, its
  demand and the step plan (each plan a scan of every huge page, about 8000
  on Llama-3.1-8B) adding about 100 us per step at 16 rows. Each seat now
  caches its grow reach (`KvManager::grow_reach`, `KvGrowReach`) and its
  commit reach (`KvManager::commit_reach`): a row whose step stays inside its
  pages makes no manager call, and only the rows crossing a page boundary
  are priced, planned as one step and grown. A grow with nothing to allocate
  plans nothing, and the pool keeps its usage as per-leaf sums, not a scan.

### dKV and disaggregation (steps 7 and 8)

- The arena in `DkvDeviceBuffers` and `TransferLayout` is per device (a
  `Vec`), not one `(ptr, len)`.
- 4.3 item 3 said no new boot assertion on allocation count; the boot check
  refuses the arena unless an env remedy is set. The engine declares a single
  allocation only when `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM` is off.
- Prefill/decode reads the VMM arena one CUDA allocation at a time. MLRT's VMM
  manager backs each granule (256 MiB by default) with its own `cuMemCreate`,
  and UCX exports one CUDA allocation per NIXL region: its `cuda_ipc` transport
  maps only the allocation holding a region's start, so a read past the first
  granule of a region spanning several moved wrong bytes (Gemma-4-12B decoded
  garbage, every handle and offset right), failed (`cuMemcpyDtoDAsync` invalid
  argument on Llama-8B) or, on main, segfaulted in UCX.
  `UCX_CUDA_COPY_REG_WHOLE_ALLOC=off` only let the multi-allocation region
  register. `NixlTransport` now registers each allocation
  (`cuMemGetAddressRange`) as its own region, lists the region starts in the
  handle (`DeviceAgent.region_starts`, an additive field), and cuts every read
  descriptor at both sides' starts, as MAX's Python transfer engine does
  (`_cuda_alloc.allocation_splits`). P/D needs no environment variable. dKV
  registers the arena as one region on the shared fabric, so with dKV on the
  same engine over the VMM arena the transport builds a fabric of its own
  (`mach-pd-*` agents). Main has the same bug: its per-class KV tensors span
  several granules, and under the default environment its decode engine
  segfaulted in UCX at the first import (Llama-8B and Gemma-4-12B), so main's
  P/D needed `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM=0` too. Verifying an
  import's bytes (a digest or canary over the landed pages) is a follow-up.
- `TierBackend` first had no per-request hint; step 8 added `KvAdmit.hint` and
  hinted lookup and load. `request_finished` is not wired; `touch` is, at
  release (`TierBackend::touch`, after the request's saves register).
- Wire group ids are `leaf + 1`, so a group index differs from a leaf id when
  scratch leaves sit between cacheable ones.
- Window leaves use `SlidingWindow` recency (the old code forced
  `FullSequence` for its head band).
- `LeafLayout` synthesizes a legacy `KVLayout` so `ConnectorSetup` and its
  digest are reused.
- Only paged leaves travel in a disaggregated hand-off; a hybrid model with
  `--disagg-role` is refused at boot, because rungs would have to travel too.
- Reservation grants check capacity and hold a seat but claim no pages; they
  serve only the pipeline hand-off, which is refused.
- `Engine::free_kv_pages` on the unified path counts pristine plus evictable
  huge pages (there is no single page size).
- Kimi K3 DSpark was refused at boot on the graph-API path, whose snapshot
  graph wrote the first `batch * layers` shadow rows regardless of the row
  tables. That path has since been removed (9.0).
- `ParityConfig` and the benchmark result JSON report `pool_bytes`,
  `huge_page_bytes` and `leaf_ratios` instead of a per-class page count.

### Pipeline parallelism and deletions (steps 8a and 8b)

- PP runs on the unified pool (the 9.3 item 13 fallback was not needed). Its
  stage dKV tier and PP disagg export were refused at first, because the tier
  seam is synchronous and PP's lookup is an async RPC; PP-only paths restore
  both (below). The old class-based PP code and the shim were deleted.
- The agreement file is `agreed-plan.json` carrying `StageProposal`
  `(leaves, ratios, M)`, not `agreed-pages.json`; pipeline hand-off import
  (`--disagg-pipeline-manifest`) was refused too until the PP-only path below.
- Coordinator admission reserves the sum of seated requests' worst-case
  remaining demand plus the new peak, so `grow` never runs out; window leaves
  are absolute tables and are prefix-shared.
- `--admission-queue` is kept; `--seats`, `--kv-priced-seq-len`,
  `--activation-reserve-gib` and `--prefix-cache` were removed;
  `PROTOCOL_VERSION` is 2 and `PIPELINE_SCHEMA_VERSION` is 3.
- Config fields behind the deleted flags (`max_num_sequences`,
  `kv_safety_reserve_bytes`, `state_checkpoint_*`, and others) were left
  defined where their readers were old-manager code; they are dead and go with
  that code.
- The first deletion pass removed the legacy scheduler paths, the policy and
  snapshot KV gating and the executor's legacy KV cache. The old `engine-kv`
  files, the `engine-core` `KVCache` traits and the remaining telemetry enums
  were still to delete, as was the one `./bazelw run //:format` commit.
- The mach docs were rewritten for the unified pool in this step (9.1 step 9):
  `kv-cache-windowed.md`, `dkv-over-window-restore.md` and
  `state-checkpoint-ladder.md` are deleted.

### Rebase onto PR 1c and main (2026-10-14)

- PR 1c makes K3 DSpark's snapshot copy rows by id (`state_space_copy_rows`),
  so its `rec.conv.shadow` and `rec.state.shadow` scratch leaves are sound and
  the boot refusal is gone. Padded rows still address the null page (id 0),
  and `step_inputs` debug-asserts every row id is below its leaf's pool rows.
- PR 1c makes `DFlash2` roll back through the Qwen verify ring, so it takes the
  `rec.ring` scratch leaf like Qwen3.8 MTP; the executor-owned `DFlash2`
  shadow and its boot reserve are deleted.
- The rung policy (5.2) adds a rung at a page-aligned prompt's full depth.
  Without it a two-page Qwen3.8 turn left its next turn a one-page hit (the
  GPU matrix's multi-turn hit rate fell from 0.61 on main to 0.51); main
  reached the full depth.
- `chunk_hint` (5.1 "Chunk alignment") cuts a prefill chunk only where main's
  `clamp_prefill_to_state_boundary` did: once, at the last page boundary of
  a prompt that does not end on one, so the prompt-end rung lands and the
  tail runs in the next step (batched with other tails). A page-aligned
  prompt is never cut; its rung is its full depth. Ladder rungs (every `R`
  pages) never cut a chunk and publish only when a forward happens to end
  on one. Cutting at every due ladder boundary cost extra forwards (Qwen3.8
  bf16, random 1024/256: TTFT p50 +41% at c16); cutting nowhere lost the
  prompt-end rung (shared-prefix and unaligned multi-turn hit rate 0).
- A non-speculative decode step that fills a page publishes a rung there
  (decision I10), and a deeper one demotes the request's shallower rungs in
  generated tokens. Main snapshots every boundary a decode lands on and
  publishes the deepest at termination; without it a 500-token Qwen3.8 turn
  decoding 16 tokens left its next turn a 256-token hit instead of 512
  (multi-turn hit rate 0.5161 against main's 0.6194).
  This publishes at every non-speculative decode page boundary, broader
  than main's commit rule; main reaches the same depth through its
  termination snapshot. Shallower generated-token rungs are demoted.
- There is no huge-page cap (owner decision): `MAX_HUGE_BYTES` and its refusal
  are deleted, the geometry limits are boot checks A and B and the block-id,
  row-id and row-span bounds (3.4), and the adapter logs a
  warning naming the LCM culprit when `H` exceeds 1 GiB. K3 with DSpark (2.27
  GiB) and the 896-expert K3 proxies at TP8 now plan; `registry_plans.jsonl`
  was regenerated.
- Main's dKV re-offload fix (#103579) is kept on the unified pool: landed
  pages are `RESTORED` (never saved again), an export reports them per page,
  and an import marks complete pages its exporter restored or could not vouch
  for before it publishes them, so write-through skips them. Its source
  routes ride on the request's release touch.
- Main's PP `ResetPrefixCache` (#103744) is served by the coordinator's pool
  (`Engine::reset_prefix_cache`); main's release of vision cache pins
  (#103840) also runs on unified preemption.
- A transfer import (try_admit) queues no zero for its paged pages: the
  landed KV would be wiped by the first forward (bug K, P/D first import);
  a freed page keeps its stale mark.

### PP stage dKV tier (PP-only path)

- The coordinator's `pool::Engine` plans as a complete engine's does
  (`tier_query`, `Admit.presence`, `LoadPlan`, write-through `take_saves`);
  only the transport is PP-only (`engine-driver/src/pipeline/tier.rs`). Each
  stage hosts `engine_dkv::LeafTier` over its own arena and leaf views
  (`stage_tier.rs`), keyed by its layer range (`kv_config_hash`'s
  `pipeline_layers`), and never decides; the stage-mode cache has no tier.
- The lookup round is asynchronous per request: a request waits for every
  stage's presence (2 s, then a miss) before it queues for admission, and the
  pool reconciles them with `TierPresence::all_of`. `StageJoin` makes a load or
  save terminal only once every stage reported it, and failed if any failed.
  Dispatch waits for `LoadLanded`; `LoadFailed` (or the cordon deadline)
  restarts the request from its local hit.
- A save is staged at commit, after every stage ran the step that wrote the
  page, and the stage posts it on its execution thread after a device
  synchronize. A transfer a stage never acknowledged stays pinned (a leak, not
  a reuse under a live transfer), and the coordinator stops staging saves.
- Calls ride one opaque `Tier` RPC (JSON of `engine_pp::tier`), added to
  `pipeline.proto` with the worker `PROTOCOL_VERSION` bumped to 3; the hand-off
  `PIPELINE_SCHEMA_VERSION` stays 3. Eviction saves are not staged.

### PP export and pipeline-manifest import (PP-only path)

- Ported from the class-based path. A stage's `Tier` RPC also mints export
  fragments (`TierCall::Export`) with an ordinary `DisaggConnector` over its
  arena's leaf views, bound to the contract and stage; `PollExports` releases
  and reports settled exports. The coordinator joins the fragments
  (`PipelineKvHandle::join`) and keeps the request's pages and seat until
  every stage reports its export settled.
- Both legs digest the hand-off over the complete TP1 model's class geometry
  (`export::class_layout`): a KV group's leaf page holds a class page's bytes,
  plane-major then layer-major, so the decoder's `PipelineImportConnector`
  (restored from main) scatters each stage's layers into its leaf pages with
  `ScatterGroup`. Complete engines' handles keep the decoder's leaf setup.
- `pool::Engine`, the arena and the non-PP disaggregation path are unchanged.
- Stage exports and tier saves wait on a per-request device event
  (`StageExecution::record_fence`/`wait_fence`) rather than a device
  synchronize. The decoder serializes first contact with a cold exporter, and
  a handle's page ids are checked against a unified leaf view (rows `1..n`,
  the null page 0 first); the class-era check refused the arena's last little
  page, so about one import in 128 fell back to a local prefill.

### Rebase onto main 41b083b2d9c (2026-10-16)

- GLM-5.3 (#103944): the DSA indexer's `float32` scales group is its own
  paged leaf with its own lookup table; the base input map and the fused MTP
  adapter wire each record's `scales_lookup_table` from that leaf, not from
  the indexer keys'. Its 4-byte rows give an offset-0 view of more than `2^31`
  rows at TP8, so the leaf is `PagedTma::Blocked`: MAX reads it through
  `create_paged_scale_tma_tile` (`kv_cache/types.mojo`), a `(block,
  row-in-block)` descriptor built for a shared slab, so only its block count
  is bounded. The MTP adapter takes the unified cache through
  `set_unified_kv`, and warmup captures its boot targets over the pool.
- Gemma4 stages (#103680) take the registry's input contract, the hidden
  states last on a later stage, and derive their cache layers from the
  manifest's attention pattern (manifest schema 2). The per-leaf stage plan,
  agreement, stage tier, PP export and `PipelineContract` read those derived
  layers; worker protocol 3 and hand-off schema 3 are unchanged.
- A prefix-cache reset evicts every cached page as an eviction does: an
  unsaved `Full` anchor sweeps what lies below it, a `SAVED` one does not;
  held pages stay with their requests and leave the index on release.
- Decoder observability (#104109) keeps main's series. The per-replica page
  gauges are per leaf (`class` is the leaf index) from
  `KvManager::replica_pages`; `replica_budget_pages` is a leaf's headroom
  after the running rows' decode reserve; `admission_held` tallies the claim
  round's gates (`budget`, `fresh_waiter`, `extend_oom_blockers` for a
  blocked head's barrier); `pending_import` stays zero, as the unified pool
  has no such gate, and a grant claims no pages.
- Change P (#104110) is the unified pool's behavior by construction: each DP
  replica's own `pool::Engine` makes victims replica-local, `KvLease` is the
  pending-free ledger (pages free when the step reading them retires), and a
  row that cannot grow while leases are outstanding is held. Ported are main's
  signals: `victim_kind`, `kv_release`, `kv_holds`, victims per episode,
  `recompute_wait`, `recompute_tokens`, `cancelled_before_first_token`,
  the `kv_*` termination reasons and the `engine::kv_preempt` fields.
  `MACH_LEGACY_EXTEND_OOM` selects nothing: it is accepted and ignored with a
  one-time warning, so deployments that set it still boot. Main's fault
  injection, page-lifetime audit and `kv-mutation-probe` are not ported (their
  variables warn the same way, their series stay 0), and neither is the
  randomized overcommit driver test; the unified pool's invariant checker and
  tight-pool soaks cover the same ground.
- Incremental output reserve (#104111) goes through the grant check, since a
  unified grant claims no pages: `full` needs the prompt, the whole cap and
  the speculative tail to fit, `incremental` the prompt and the expected
  output (`--kv-output-budget-tokens`, 512 tokens of protection) beside the
  oldest recompute waiter's demand. Under `incremental` extend-OOM victims
  go cheapest to recompute first, but never the head: a head with no cheaper
  row takes the youngest (3.13 rule 1). Recompute waiters close their replica
  after 2 s and fail at `--kv-recompute-wait-max-ms`; `EngineAdmin`
  downgrades to `full`. The admission decode reserve
  (`DECODE_RESERVE_PAGES`) is the same in both modes.
- `PipelinePageTable` field 1 keeps its schema-2 name `cache_class` (JSON
  `cacheClass`), so `buf breaking` against main stays clean; since pipeline
  schema v3 it carries a unified-pool leaf id.
- The vision encoder (#103438, with the MiniMax-M3 vision stack #103437 to
  #103855 and #103969) keeps its memory outside the arena, all of it listed:
  its MEF and weights load before sizing (`Executor::load_vision_model`), so
  they are resident when memory is read, the inject buffers stay in the boot
  reserve on every device, and the encoder's per-launch activations are
  non-persistent workspace held free on device 0 alone (a memory ledger claim
  on device 0, now measured by the vision warmup where it runs), not an arena
  leaf: they are never allocated at init, live for one launch, and no request
  owns them. Main graph capture stops at the same floor. Pipeline-stage sizing
  (`pipeline/startup.rs` `stage_ledger`) takes the reserve the same way, off
  device 0 of the stage
  that hosts the encoder and of no other; no stage hosts it today, as on
  main. The DSpark EP8/DP2 vision tests run on the unified rig; the legacy
  sizer's startup-growth test has no unified counterpart, since a unified boot
  records no transient profile.
- #104412 (fail every live row of a retire-failed batch): `abandon_dispatch`
  fails a row that is still running even when it left `in_flight`, and its
  driver tests (a failed retire before a prefill drain and on a tail drain)
  run over the unified cache. Its lease-under-legacy half, its scheduler unit
  tests over `FakeKV`, and its edits to `page_audit`, `release_rule`,
  `kv_release_test` and the randomized overcommit test apply only to the
  deleted manager; the unified pool already leases a row an unretired launch
  reads.

### Intrusive-list allocator (#104908)

Supersedes 3.6 steps 1 to 4, the value buckets as an eviction order and the
eager sweep of 3.9. [KV cache](../kv-cache.md#page-pool) is the reference;
this records the decisions.

- Order lives in dense intrusive lists indexed by page id, as in MAX Serve's
  `JengaBlockPool`: one free+LRU list per leaf (free pages, then cached pages by
  bucket in release order), its subset in active huge pages, and class-ordered
  lists of idle huge pages (pristine, then evictable by the bucket of their best
  page). The `BTreeSet` indexes, owner-affinity and best-fit placement are gone.
- Allocation packs, spending no shared unit, only when the request's grant
  has no slack for the leaf (and in pools below one maximum-length request
  plus a huge page per leaf once pristine pages run short); the victim is the
  active LRU head. Pristine pages spare ordinary cached pages (MAX's
  `prefer_claim_huge`). Once pristine pages are gone, the active LRU head
  competes with the cheapest evictable huge page. A leaf that already strands a
  huge page's worth of free slots reuses free slots of its own evictable huge
  pages before typing another.
- Under full pressure, eviction takes whole leaf blocks from one global
  intrusive LRU in the prefix index: entries with no cached child, all of
  whose pages go at once, with a parent left childless moved to the head so a
  branch is cut depth-first.
- A lost unsaved `Full` page demotes its own entry's other pages at once
  (`sweep_dead`) and queues one cursor over its children, O(1) per eviction
  whatever the fanout; each allocation advances the cursors by at most eight
  entries (demote, continue with the next sibling, queue the children),
  checked by slot generation and by the lost anchor's key, and marks them so
  a later loss above skips them until a page lands at or below. Hits still
  validate every ancestor, so a late demotion never serves a wrong hit.
- A finished request releases deepest first across all leaves and re-stamps
  each released entry's other cached pages, so recency follows depth.
- On hybrid pools, pages below a branch's deepest rung serve no hit: at
  request release and rung eviction the pool walks up while an entry has no
  rung and no other branch and marks its cached pages `Dead`, O(request
  pages).
- When a partial hit leaves a resident cached path at least one rung period
  past the hit, where another branch already continues, the request publishes
  a rung and a window anchor at that divergence depth (branch-point
  checkpoints, as in Marconi).
- Every retire deduplicates completed `Full` and `Window` pages onto the
  indexed copy, keeping queued private IDs until their last reader retires.
- Per-operation cost does not grow with the pool, the fanout or history: an
  allocation is O(ratio) plus at most four leaf blocks and eight demotion
  steps; a landed save leaves its page in place, O(1); a rung's pairing and
  demotion extend per-request watermarks, O(new pages); request release
  sorts its pages, O(P log P). `pool_host_cost` gates the doubling ratio and
  `tests_scaling` the per-operation work.

## Padding evidence

Every paged leaf of every model opts in (`stride_alignment`): each graph reads
the `page_stride` input through the shared KV ops, and boot refuses a padded
plan on a MEF whose sidecar lacks `page_stride_honored`. A graph that ignored
the input, as Qwen3.8's did (`qwen3_5.py`, `mtp.py`), reads a padded pool as
packed and returns wrong logits without failing, so the proof is a
forced-stride run on a GPU (2xB200) per kernel path, as follows.

- `MACH_KV_JENGA_FORCE_PAD=<mask>` skips the search and strides the leaves in
  the bitmask (bit `i` is leaf `i`, decimal or `0x` hex; `0x5555` is every
  other leaf, `0` and empty are off) at `2d`, the rest packed, so a family
  whose leaves never pad still runs on a padded arena. Twice the data makes
  every page interleave with pad.
- Why twice, and why a round trip: a graph that ignores `page_stride` reads and
  writes at pitch `d` and is self-consistent on a one-leaf model (nothing else
  shares the arena), so token equality alone proves nothing there. Anything
  that addresses pages by `i * stride` does not agree with it: the dKV tier
  (and the host tier, and NIXL) copies page `i` from `i * 2d`, so a restored
  page holds the wrong bytes and the restored request diverges. The run
  therefore fills the pool, forces eviction, and re-asks (hits restore from the
  tier), packed against forced, with the dKV store on.
- The workload fills and churns the pool: 60 to 300 distinct 4,000-token greedy
  prompts, one at a time, then the first and every seventh older prompt again
  (hits, partial hits and recomputes). It runs once packed and once forced; the
  generated tokens must be equal request for request.
- Control: the Qwen3.8-27B MEF exported before the graph took `page_stride`
  diverges from the packed run on 323 of 360 requests under the forced mask, so
  the workload is sensitive; the re-exported MEF is equal on 360 of 360, as is a
  packed run against a second packed run.

Forced at `2d` (`MACH_KV_JENGA_FORCE_PAD=21845`,
`--kv-jenga-max-padding-fraction 0.1`, packed against forced, tokens equal
request for request):

| Model                                  | Run                                                      | Result                |
|----------------------------------------|----------------------------------------------------------|-----------------------|
| Qwen3.8-27B NVFP4 (re-exported MEF)    | TP1, hybrid, 360 requests                                | 360/360 equal         |
| Qwen3.8-27B (MEF before the graph fix) | same workload                                            | 323/360 differ        |
| Qwen3.8-27B MTP (re-exported)          | TP1, spec MTP, 86 requests                               | 86/86 equal           |
| Llama-3.1-8B-Instruct                  | TP1, dKV store, 120 prompts, 155 requests, 35 restores   | 155/155 equal         |
| gemma-4-12B-it                         | TP1, window + full, dKV store, 155 requests, 35 restores | 155/155 equal         |
| gemma-4-12B-it                         | TP1, 360 requests, no store                              | 360/360 equal         |
| Llama-3.1-8B-Instruct                  | TP1, dKV store at 60 GiB, 360 requests                   | 1 differs (see below) |

The last row's single request (349) was restored from the store in the packed
run (3,968 cached tokens) and recomputed in the forced run (384): the padded
store holds half the pages, so it evicted that prefix. Restore against recompute
changes the chunking and so the numerics (an unpadded restore run differs from
an unpadded no-store run on the same request). Packed against a second packed
run is equal on all 360, and the 348 requests whose cached counts match the
packed run's are equal.

MiMo-V2.6-Flash with DFlash at TP2 plans naturally under
`--kv-jenga-max-padding-fraction 0.1` with no env var:
`g0.window=20447232->20643840 (+1.0%)`, H = 78.75 MiB, 515 huge pages.

Earlier runs, at `d + d / 16` and a single other-leaf mask, kept for the record:

| Entry                                            | Run                                            | Result                                                                             |
|--------------------------------------------------|------------------------------------------------|------------------------------------------------------------------------------------|
| `meta-llama/Llama-3.1-8B-Instruct`               | TP1 bf16, 30 requests                          | equal                                                                              |
| `google/gemma-4-12B-it`                          | TP1, window + full, 360 requests               | equal                                                                              |
| `modular/gemma-4-12B-modulev3`                   | TP1, ModuleV3, 155 requests                    | equal                                                                              |
| `google/gemma-4-31B` (+ MTP assistant)           | TP1, spec MTP, 86 requests                     | equal                                                                              |
| Nemotron-3.5-Lightning NVFP4                     | TP1, FP8 KV, hybrid, 132 requests              | equal                                                                              |
| `XiaomiMiMo/MiMo-V2.6-Flash-RL` (+ DFlash draft) | TP2, window + full + draft window, 86 requests | planner geometry equal; forced, equal wherever the cache state matched (see below) |

Entries sharing a graph and geometry with a tested one (`Llama-3.1-8B`,
`gemma-4-12B`, `gemma-4-31B-it`) are listed with it. Not listed, so packed:
Qwen3.8-27B and Flash-Next, the Kimi K3 family and the MiniMax and GLM
entries (no artifacts here to prove them), and every NVFP4-scales variant.

MiMo with DFlash at TP2 plans H = 78.75 MiB under
`--kv-jenga-max-padding-fraction 0.1` (g0.window pads 1.0%) against 292.5 MiB
exact: 535 usable huge pages against 140, with tokens equal on all 86 requests.
Forced (`g0.window` 6.25%, then the draft window too) the pool shrinks to 15
huge pages, so 19 requests hit the cache differently from the packed run; every
request whose cached-token count matches the packed run's has equal tokens, and
every differing one has a different count (speculative decoding is not
bit-identical between a prefix hit and a recompute). The dKV tier restores
padded Gemma-4-12B pages: with the store on, 15 re-asked requests hit it (cached
tokens above the local prefix) and tokens equal the packed, store-less run's.
