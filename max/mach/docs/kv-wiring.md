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
and hands it to the cache at construction (`UnifiedKvCache::new`); graph-capture
warmup enumerates the shapes it captures from the cache's count, so the records
a batch carries and the keys warmup captured under cannot disagree.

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
  split it, where the registry boot's own rule covers one 64-head group.
- The boot refuses a cache without the record, and a driver that hands out no
  context address (the HAL device context). The engine's own rules stay for
  the registry boot only.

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
by field in the group's dispatch schema. Capture is built only for schemas
`DispatchMetadataSchema::is_capture_compatible` allows, so models without a
fan-out field decode eagerly. A group whose record is `unread` (its model's
kernels size their own launches, as DeepSeek-V4's do) adds no field to the
key and stages its whole-batch partition count, `NumPartitions`, as 1 in
eager and replay alike; the decode view's count stays the record's own, 0
on a step that does not split. The registry makes that claim, and Mach
cannot check it: a model that reads the record gets a fixed fan-out.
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
- Every paged leaf of an export whose sidecar has `kv_mixed_step_split` ends
  with the record, one input after its other fields. The slot map widens
  each record by that slot (`InputSlotMap::with_kv_mixed_step_split`), and
  each replica's devices read that replica's record. An older export has no
  such slot; the engine binds `max_prompt_length` and `max_cache_length`
  only and nothing splits.
- `MODULAR_MIXED_STEP_SPLIT=0` makes every record stager stage zeros on the
  same MEF, for A/B runs: the KV manager and each adapter that builds its
  own record read the switch. MAX Serve's KV managers read the same switch.

## Runtime input wiring

The executor's `PersistentInputMap` declares its per-step device inputs to a
graph input stager, which owns their GPU buffers. Each step writes the inputs'
host bytes into fresh pinned host staging and sends them: inputs of at most 64
KiB with the same destination devices share one arena, so a step issues about
one copy per destination list on each device, and every destination reads the
same host bytes. The map then wires views of the arenas, narrowed to the step's
shapes.

```mermaid
flowchart LR
  S[Scheduler] --> RB[ReadyBatch.kv_steps]
  RB --> PIM[PersistentInputMap update]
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

Each model registry entry defines a compact single-device slot map. For an MHA
group, seven adjacent slots are wired:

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
The width a group claims comes from its schema; see
[Device-major slot layout](#device-major-slot-layout).

An MLA group's dispatch record carries the whole batch's values and the
mixed-step split's decode-view values, and the host `mla_num_partitions`
scalar carries both views' partition counts. The boot binds the width the
MEF's sidecar declares: an older 3-wide export keeps serving, and any other
width is refused. A base MEF with no input-spec sidecar is treated as
predating the decode view, so it binds at 3 values and one scalar; a
sidecar that is present but unreadable stops the boot with the sidecar's
path. Under data parallelism each replica's scalar carries its own counts,
the same values as its dispatch record.

When the MEF's input-spec sidecar is present, startup also compares the axes
each record's `kv_blocks` and `kv_scales` declare after the page count
(arity, layers, page size, per-device KV heads and head dimension) with the
leaf the registry allocates. A fused block spec MEF's target groups get the
same `kv_blocks` comparison. A mismatch is a startup error that names the
axis, rather than a first request that fails inside the forward.

Graphs with sparse-attention indexers declare two inputs outside the KV groups.
`indexer_score_scratch` is a per-device `f32` buffer the graph declares ahead of
`tokens`, allocated once outside the staging arena so a captured graph can
replay against it. Its rows come from the MEF's declared size, the compiled
batch; startup fails if that size cannot be read. Its heads and blocks come
from the registry's `IndexerScratchGeometry` (index heads, block size).
`TotalContextLength` is a per-device host `uint32[1]` in the extra tail. The
sparse-attention prefill plan sizes its buffers from that value without a
bounds check, so it must never undershoot: each step sets it from the same KV
cache lengths the device sums, plus each decode row's draft tokens. Startup
refuses zero index heads or
block size, an index-head count the devices do not divide evenly, and a batch,
length and draft count whose sum could exceed `uint32`. It
also refuses a MEF whose declared scratch size on any device is not a whole
number of rows for this `--max-length` and device count, or whose devices
declare unequal row counts. The scratch is allocated once per device, in the
persistent input set, and its compiled size comes off the pool budget before
the planner runs.

### Device-major slot layout

The registry template is logical (single-device). At engine init
`ModelParams::consumed_input_slots` widens it by the sidecar's KV split
record and lays it out for the MEF's module API — `module_v3` for a
ModuleV3 MEF not on the signal list, else the expanded device-major
layout — then `validate_device_major(n_devices)` rejects overlaps in the
expanded layout. The pre-boot check, for a split-state model, builds the
same map before the executor wires it.
At `n_devices == 1` `device_major` is a true identity: it
returns the template UNCHANGED, so a valid hand-built single-device map (even
with gaps or a nonzero base) keeps its exact layout. For `n_devices > 1` the
template must be compact (fields packed contiguously from slot 0), because TP
has no verified ABI for a custom-shaped map, and each field is re-based in
logical-slot order to one slot or `n_devices` device-major slots
`[base, base + n_devices)` per its `field_cardinality`; each KV group gets
`n_devices * group_width(group)` slots, so device `d`'s record starts at
`start + d * group_width(group)` (`InputSlotMap::kv_group_device_base`). The
base width is 8 for an MLA group and 7 for every other one
(`DispatchMetadataSchema::kv_group_width`); the split-record slot an export
declares, and a scaled group's three scale slots, widen it further. The
eighth slot does not move `num_partitions` out of the record: it stays a field
of it, and the slot is filled from that field. The duplicate exists because an
MLA record is device-resident: the record itself becomes a per-device buffer
with a per-step H2D copy, so the kernel also needs the fan-out as a host
scalar, one `int64` per view the record carries.

A recurrent model's `state_pool` run expands the same way, because the
recurrent heads are split across devices and their pools go with them. The
pooled form (Decider, Qwen3.8) is four slots per device, `[conv pool, conv rows,
state pool, state rows]`, whatever the layer count: the pool slot is the leaf
view `[(1 + M) * ratio * num_layers, row shape]`, and the rows slot is the
leaf's `[layers, batch]` row table from the step. A spec shadow or ring adds its
own pool and row table the same way.

Which non-KV fields are per-device is model-schema-specific, not a global rule:
a model declares it per field in `field_cardinality` (`Single` or `PerDevice`)
on its registry entry. The default (image inputs, the signal buffer and the
indexer scratch per-device; token/offset/logit-count shared) fits the common
text model; a model whose TP graph differs overrides it. KV groups are always
per-device.

`PersistentInputMap` wires the expanded layout: `kv_blocks` for group `g`,
device `d` borrows that device's leaf view. The `cache_lengths` / `lookup_table`
metadata is owned by the input map's stager (not the KV cache's tensors) as
**per-leaf, per-replica**
inputs, each copied to every device of its replica. They are views into the
stager's `_pim_arena{k}` arenas, or into an allocation of their own
(`_pim_cache_lengths`, `_pim_lookup_table`) when wider than 64 KiB. Each step
stages each leaf's arrays once per replica, then wires group `g`'s slots from
its own leaf. `dispatch_metadata` /
`max_prompt_length` / `max_cache_length` scalars are replicated across each
group's per-device records from one shared host buffer.

With overlap, `PersistentInputMap` holds one mutable input set, not two:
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
