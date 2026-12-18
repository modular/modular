# KV step metadata and input wiring

This page is the reference for what Mach hands the GPU on each step: the
per-step metadata (`cache_lengths`, the per-leaf lookup tables and the
dispatch records), the mixed-step split record, and how the executor wires
those inputs into a graph. Read it when you change what a step carries,
how the lookup tables are built, or how a model's inputs are laid out
across devices.

## Per-step metadata

Before dispatch the scheduler builds one `KvStepInputs` per DP replica and
their per-group view in one call (`UnifiedKvCache::build_steps`), and attaches
them to the batch (`ReadyBatch.kv_steps`, `ReadyBatch.kv_inputs`):

| Field                      | Shape / layout                                   | Meaning                                                                                |
|----------------------------|--------------------------------------------------|----------------------------------------------------------------------------------------|
| `cache_lengths`            | `[batch]`                                        | Valid KV token count before this step, absolute, shared by every leaf                  |
| `max_lengths`              | `[q_max_seq_len, max_cache_valid_len]`           | Bounds attention loops                                                                 |
| `lut_width`                | scalar                                           | One width for every leaf: `ceil8(max_pages_per_seq) + 16`                              |
| `luts`                     | per paged leaf, `[batch * lut_width]`            | Logical slot to little page id; padding is `0`                                         |
| `rows`                     | per recurrent or scratch leaf, `[layers, batch]` | Row id table `row(id, layer) = id * layers + layer`                                    |
| `sparse`                   | `[batch * host_width]` + `[batch * hot_width]`   | Sparse-offload host and hot tables; `None` without a sparse leaf                       |
| `per_group_dispatch`       | one record per KV group                          | Dispatch metadata (split-K record by default)                                          |
| `per_group_draft_dispatch` | one record per paged leaf                        | Draft-forward dispatch records; empty without speculative decoding                     |
| `mixed_step_split`         | `uint32[7]`                                      | Mixed-step split record (see [below](#mixed-step-split-record))                        |
| `real_rows`                | scalar                                           | Real rows; the rest of the batch is padding                                            |

The page ops are not part of the step: the cache keeps the `Zero`, `Copy` and
`PeerCopy` ops a step owes, and the executor applies them before the forward
(`UnifiedKv::apply_step_ops`).

The split-K partition count in `per_group_dispatch` depends on the device's
multiprocessor count. The engine reads that count from the runtime at startup
and hands it to the cache at construction (`UnifiedKvCache::from_layout`);
graph-capture warmup enumerates the shapes it captures from the cache's count,
so the records a batch carries and the keys warmup captured under cannot
disagree.

On the pipeline artifact path the kernels size the split, not the engine:

- A cache record in the artifact carries a `dispatch` object, which MAX
  writes from the cache params' own descriptor.
- At boot the engine asks the kernels' entry (`M_attnDispatchResolve` in
  `libmax`) to resolve every described cache, so a record the kernels refuse
  fails the boot and not a step.
- Each step's record and each capture key then take the kernels' split.
  The key also holds the kernels' launch variant, which tells apart two
  launches with one split.
- A cache whose kernels read no dispatch record resolves to an empty record.
  The engine stages a constant there and keys the cache on the kernels' key
  alone. The artifact carries no flag for it.
- An MLA cache of more than 64 query heads on a device boots: the kernels
  split it.
- The boot refuses a cache without the record, and a driver that hands out no
  context address (the HAL device context).

`ReadyBatch.kv_inputs` is a per-group tree with one entry per paged leaf
(`kv_inputs.classes[g]` is group `g`'s leaf; the type keeps its old name), so
existing readers keep working. `attach_kv_steps` derives it for steps built one
at a time (`build_step_for`).

Every paged leaf's table is `rows * lut_width` twice per batch, once in each
replica's step and once in the group's concatenation, and `lut_width` follows
the context bound (8,208 columns at 1M tokens and page 128), not the rows'
pages. So `build_steps` does not build them fresh:

- The cache keeps each set of tables it hands out. Once every batch holding a
  set has dropped, the next step writes over it.
- A row rewrites its page columns and zeroes only the columns the row it
  overwrites held past them, so a step costs its rows' pages.
- `kv_inputs` tables are `LookupTable`s, shared by reference count. A batch
  clone shares them, and a write through a shared table copies it first.

The row tables are built from each request's own page ids, never from batch
position, so permuting the batch between steps leaves each request's rows
unchanged. Conv and state have separate row tables, because their ids differ.

The example shows the page columns of two rows; a real table is `lut_width`
wide (at least 16 columns), and the rest of each row is padding.

```text
page_size = 4, four page columns shown  (null page id 0)

seq A pages [7, 3]       -> [7, 3, 0, 0]
seq B pages [2, 5, 9]    -> [2, 5, 9, 0]

flat lookup_table = [7,3,0,0, 2,5,9,0]
```

The lookup table is rectangular and padded with the null page `0`. The fill
value is load-bearing: any other value makes the kernel's vectorized
lookup-table over-read compute an out-of-bounds GPU address. Padded batch rows
(capture replay, spec capture) are inert by construction: an all-zero lookup
row and id 0 in every row table, so they can write only to the null region.

The pool plan fixes `lut_width` for every step
(`ceil8(max_pages_per_seq) + 16`), so a decode batch with graph capture
enabled stages the width the captured graph was built for. A captured decode
graph is keyed on the batch size plus each KV group's `NumPartitions`, looked up
by field in the group's dispatch schema. A group whose record is `unread`
(its model's kernels size their own launches, as DeepSeek-V4's do) adds no
field to the key and stages its whole-batch partition count,
`NumPartitions`, as 1 in eager and replay alike; the decode view's count
stays the record's own, 0 on a step that does not split. The model's schema
makes that claim, and Mach cannot check it: a model that reads the record gets
a fixed fan-out.
Capture warmup admits reserved requests through
the same allocator and releases them after capture.

### Mixed-step split record

A step that batches decode rows with prefill rows would send the decode rows
down the prefill route of an attention op that picks one route per batch from
its longest row (ragged MHA, the MSA indexer and attention). Each step's
`KvStepInputs.mixed_step_split` (`uint32[7]`) cuts the replica's rows into a
head view and a tail view so the op runs each view on its own route:

| Slot | Value                                 |
|------|---------------------------------------|
| 0, 1 | Head rows (0 = no split), head tokens |
| 2, 3 | Head max query, head max cache        |
| 4, 5 | Tail max query, tail max cache        |
| 6    | The prefill view's total context      |

- The max cache values are the view's own: the largest, over the view's
  rows, of the row's cached tokens plus every token the step writes for it
  (a verify row's drafts included).
- The decode view is the longer run of rows at most the step's decode width
  wide at either end of the replica's rows. The scheduler passes the width
  with the batch (`BatchView.decode_width`): 1, or `1 + K` under spec, at most
  8. Mach batches prefill rows first, so the decode rows are usually the tail.
- A pipeline stage's step stages zeros: zeros give the unsplit launch, so a
  mixed stage step is correct, not split.
- A step with no row wider than 8, or no decode row at either end, gets zeros:
  decode and graph-capture steps never split.
- Every paged leaf of an export that declares it (the artifact's
  `paged_kv.mixed_step_split`) ends with the record, one input after its
  other fields, and each replica's devices read that replica's record. An
  older export has no such slot; the engine binds `max_prompt_length` and
  `max_cache_length` only and nothing splits.
- `MODULAR_MIXED_STEP_SPLIT=0` makes every record stager stage zeros on the
  same MEF, for A/B runs: the KV manager and each adapter that builds its
  own record read the switch. MAX Serve's KV managers read the same switch.

## Runtime input wiring

The executor's `PlannedInputSet` declares its per-step device inputs to a
graph input stager, which owns their GPU buffers. Each step writes the inputs'
host bytes into fresh pinned host staging and sends them: inputs of at most 64
KiB with the same destination devices share one arena, so a step issues about
one copy per destination list on each device, and every destination reads the
same host bytes. The map then wires views of the arenas, narrowed to the step's
shapes.

```mermaid
flowchart LR
  S[Scheduler] --> RB[ReadyBatch.kv_steps]
  RB --> PIM[PlannedInputSet update]
  PIM --> ST[Graph input stager]
  ST --> HOST[fresh pinned host staging]
  HOST --> AR["device arenas, one per destination list"]
  PIM --> DMH[host dispatch_metadata scalars]
  AR --> Map[MAX input map]
  KV[leaf views of the arena] --> Map
  DMH --> Map
```

The staged inputs are `cache_lengths`, the per-leaf `lookup_table`, the
per-leaf row tables, the sparse-offload host and hot tables, device-resident
`dispatch_metadata`, the tokens, the decoder positions, the token positions,
the row offsets, and the vision inject buffers.

For an MHA group, seven adjacent inputs are wired per device:

```text
kv_blocks
cache_lengths
lookup_table
max_prompt_length
max_cache_length
page_stride
dispatch_metadata
```

`kv_blocks` is the group's leaf view, with `page_stride = -1` for a packed
leaf and the padded stride in elements for a padded one. An MLA group
wires an eighth, `mla_num_partitions`, and its `dispatch_metadata` is a device
buffer rather than a borrowed host pointer. Self-partitioning kernels use
`[batch, max_cache_valid_len]` on device
(`DispatchMetadataSchema::device_batch_cache_length`), without an eighth slot.

An MLA group's dispatch record carries the whole batch's values and the
mixed-step split's decode-view values, and the host `mla_num_partitions`
scalar carries both views' partition counts. Under data parallelism each
replica's scalar carries its own counts, the same values as its dispatch
record.

Graphs with sparse-attention indexers take `batch_context.total_length`
(`Field::TotalLength`), a per-device host `uint32[1]`. The sparse-attention
prefill plan sizes its buffers from that value without a bounds check, so it
must never undershoot: each step sets it from the same KV cache lengths the
device sums, plus each decode row's draft tokens.

### Per-device records

A KV group's record is replicated per device. `PlannedInputSet` wires
`kv_blocks` for group `g`, device `d` from that device's leaf view. The
`cache_lengths` / `lookup_table` metadata is owned by the input map's stager
(not the KV cache's tensors) as **per-leaf, per-replica** inputs, each copied
to every device of its replica. They are views into the
stager's `_pim_arena{k}` arenas, or into an allocation of their own
(`_pim_cache_lengths`, `_pim_lookup_table`) when wider than 64 KiB. Each step
stages each leaf's arrays once per replica, then wires group `g`'s slots from
its own leaf. `dispatch_metadata` /
`max_prompt_length` / `max_cache_length` scalars are replicated across each
group's per-device records from one shared host buffer.

With overlap, `PlannedInputSet` holds one mutable input set, not two:
`launch(N+1)` rewrites the buffers `forward(N)` may still read, which is safe
because the overlap launch returns only once every kernel of step N is
submitted (`finish_overlap_launch`). The host staging needs no such parity: it
is fresh every step (see [Input
staging](overlap-scheduling.md#input-staging)).

```mermaid
sequenceDiagram
  participant L as Overlap launcher
  participant A as Mutable input set
  participant G as GPU

  L->>A: write metadata for step N
  L->>G: launch forward N reading A
  L->>L: wait for step N's kernels to be submitted
  L->>A: write metadata for step N+1
  L->>G: launch forward N+1 reading A
```

## Related docs

- [KV cache](kv-cache.md) — the pool whose leaves this page wires.
- [Batching model](batching.md) — the row and step axes the tables index.
- [Overlap scheduling](overlap-scheduling.md) — the staging a step rewrites.
- [Speculative decoding](speculative-decoding.md) — the draft dispatch records.
- [Recurrent state](recurrent-state.md) — the pooled leaves a step carries.
- [Scheduling](scheduling.md) — the scheduler that builds each step.
