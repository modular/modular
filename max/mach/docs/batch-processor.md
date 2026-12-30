# Planning a pipeline artifact's graph inputs

Design for how the Pipeline Artifact (Notion: "Pipeline Artifact", M1 of MAX
Serve Next) describes each compiled graph's inputs and outputs, and how Mach
builds every model's inputs from that description, without per-model code.

It builds on pipeline graph registration by role (Notion: "Pipeline graph
registration by role"; PR #103945 moves Gemma 4). A pipeline declares each
graph it runs under a role, such as `decoder`, `vision`, or `sampler`.
Roles in one compile group share a MEF.

## Problem

In the Python pipeline, each architecture already knows which value goes in
which input slot, because it declared the graph's inputs.

An engine without that declaration repeats the work by hand. It hard-codes
the slot order for each model id (tokens in slot 0, row offsets in slot 1,
the KV cache from slot 3, and so on), and separate engine code knows how to
fill each slot and which output holds the logits. The order originates in
Python but is retyped in Rust, so it drifts whenever a model adds, drops, or
reorders an input.

### Why one global slot map can't work

Model inputs are not variations on one layout. Each one is built from a
different mix of features, and each feature brings its own inputs:

- **The number of KV caches differs.** Llama has one. Gemma 4 has two
  (sliding-window and full attention, with different head counts and sizes).
  DeepSeek V3.2 has an MLA cache plus an indexer cache.
- **Hybrid models add state.** Qwen3.5 pairs its attention cache with a
  recurrent state pool for its linear-attention layers.
- **Features add whole input groups.** Vision models add image embeddings
  and their token positions. M-RoPE models add 3D position ids.
  Expert-parallel MoE models add communication buffers.
- **The device count multiplies everything.** Tensor parallelism repeats
  every per-device input once per GPU and adds allreduce signal buffers.
  Data parallelism adds replica boundaries.

A single global map would have to anticipate every combination of these
features. A per-model map instead means one hand-written entry per model,
per parallelism setting. Neither scales as models and deployment shapes
multiply.

### Composable groups

The pipeline already composes inputs from the same building blocks. A
model's input tree is a handful of groups, one per feature: the ragged
token batch, each KV cache, the recurrent state, vision, TP signals, expert
parallelism. A group draws its fields from the same fixed set, whatever
model it appears in. A KV cache group, for example, always has blocks,
lengths and a lookup table, plus optional fields such as FP8 scales.

So Mach needs to know each group once, not each model. A new model built
from existing groups, in any order and any number, on any device count,
serves with no Rust change. A new kind of feature adds one group, and every
model that adopts it works.

## Artifact layout

`max export` writes a `.m` directory with one MEF per role, and
`artifact.json` records each role's compiled graph as a serialized
`CompiledCallable`: its MEF, its input and output layouts in graph order,
and the `max.tree` structure of its call and its result:

```text
gemma4.m/
  metadata.json            provenance and checksums
  artifact.json            components, including the graphs below
  decoder/model.mef
  vision/model.mef
  sampler/model.mef
```

```json
"model": {
  "decoder": {"mef": {"$file": "decoder/model.mef"},
              "in_layouts": [...], "in_tree": {...},
              "out_layouts": [...], "out_tree": {...}},
  "sampler": {"mef": {"$file": "sampler/model.mef"}, ...}
},
"batch_processor": {
  "dims": {"total_seq_len": 16384, "input_row_offsets_len": 65,
           "replica_0_batch_size": 64, "num_image_tokens": 4096},
  "logit_row_kind": "last"
}
```

- `in_layouts` and `out_layouts` give each input's and output's dtype,
  shape and device; `in_tree` and `out_tree` say how they nest. Python
  writes them at export from the tree each graph's module declares, so they
  can't drift from the MEF.
- `batch_processor` holds two facts the trees, `kv_cache`, and
  `engine_config` don't: the maximum size of each symbolic dim on a
  per-step input, and the `logit_row_kind` below. Mach allocates each
  per-step input once and slices it per step. The bound only sizes that
  staging buffer, so Mach allocates the larger of it and what its own
  scheduler and page table can stage, such as a wider lookup table or more
  tokens per step with chunked prefill off. Image rows are the exception:
  Mach allocates exactly its configured
  `max_image_embedding_rows`, which KV sizing reserves and the scheduler
  admits up to, so a text-only serve of a vision export allocates none.
  Dims of buffers the engine owns for the model's lifetime, such as the KV
  pages and the recurrent state pool, are not listed. Their owners size
  them.
- `logit_row_kind` is the rows the decoder's head gathers, `last`,
  `verify` or `all`, as the export declared them. Those bounds can coincide
  (`all` at a token budget no larger than the batch, `verify` at
  `batch x (drafts + 1)`), so the kind is recorded rather than inferred.
  An artifact whose graph takes a `logit_rows` input must record it. Mach
  refuses `all` before any weight loads, in the whole-decoder boot's
  preflight and in the pipeline supervisor's stage check: its sampler takes
  each request's last row, through a per-request slice Mach does not have
  yet. Mach builds the rows on the host with no allocation, in O(batch) only
  when they can change: a decode step with one row per request and the last
  step's batch size and replica splits reuses them, so it adds a copy of 4
  bytes per request. The rows are a device input, staged with the other
  ragged inputs before each step, so the captured graph holds no host copy
  and a replay reads the rows staged for that step. A single-replica `last`
  graph that MAX builds takes no `logit_rows`: it derives them from the row
  offsets, and so does a data-parallel `last` or `all` graph, whose replicas
  each cut their own frame. Mach stages nothing for those, and a hand-rolled
  batch processor drops a `last` graph's input the same way. A `verify`
  graph, and a single-replica `all` graph, still take them.

## Input and output trees

A tree's structure is `max.tree`'s, as `treedef_to_json` writes it; its
leaves are the layouts, in order. A graph traced from a named tree takes
that tree as its one argument, so `in_tree` is `(args, kwargs)` around it.
The engine joins the structure and the layouts into one tree:

```text
Node   = list[Tensor | Group | Node]
Group  = {"name", "kind"?, "children": Node}
Tensor = {"name"?, "dtype", "shape", "device"}
```

- **Slot order is leaf order.** Each tensor is one input slot on one
  device. An input repeated per device is a list with one tensor per
  device, as the graph already declares it.
- **Names give paths.** A slot's path joins the names and list positions
  above it, e.g. `kv.sliding_attention.0.cache_lengths`. Output paths name
  the logits and any auxiliary outputs, such as MTP hidden states or the
  vision graph's embeddings.
- **`kind` identifies a group,** such as `ragged_batch`, `paged_kv`, or
  `recurrent_state`, wherever it sits in the tree. In `max.tree`'s JSON it
  is a node's `type`: a class registered with `tree.kind`, such as a
  `GraphGroup` or a KV cache record. A list of per-device records gives
  its kind to the list. A cache group's name (`sliding_attention`) ties it
  to the matching `kv_cache` group. Nesting with no `kind`, such as the
  `kv` container, only organises.
- **Outputs are named the same way.** A graph's `forward` returns a named tree,
  such as a `logits` group and a `hidden_states` group with one entry per
  declared tap, keyed by the tap's declaration (for example
  `tap:layers=31:final_norm=1:rows=last:per_device=1`), and its leaves are the
  graph's outputs in order. A graph-API decoder keeps its older names:
  `next_token_logits`, which the sampler reads in place of `logits`,
  `logit_offsets`, and hidden states keyed by mode, such as `last`. A pipeline
  stage before the last returns `hidden_states.stage_boundary`, and a later
  stage takes those tensors as the leaves of its `stage_boundary` input group.
- **Every kind is known.** The group kinds MAX declares are listed in
  [graph_group_kinds.json][group-kinds], and `plan_test` fails until the kind
  table names a kind or lists it as unserved. Mach CI runs on a change to that
  file, so the MAX change that adds a kind is the one that fails.
- **A `decoder_inputs` root is the ragged batch.** A decoder registered by
  role takes MAX's `DecoderInputs` contract: `tokens`, `input_row_offsets`
  and `logit_rows` as its own fields, then the `kv` tree. The engine
  reads the root's leaves as one `ragged_batch` group with no name, so their
  paths are the field names, and `input_row_offsets` is `row_offsets`. The
  plan follows the tree, so a decoder that reorders those fields serves
  after a re-export, with no engine change.
- **Absent optional inputs are omitted.**
- **A fused spec graph names its count.** A `spec_decoder` graph takes
  `return_n_logits`, the int64 count of rows a step verifies per request
  plus the bonus row, where a decoder names the int32 `logit_rows` rows it
  gathers. The plan picks the field the leaf names, so it serves either
  graph kind.
- **Shapes** mix static sizes and symbolic dim names. An output's dim can
  be an expression over input dims, such as `input_row_offsets_len + -1`
  for one logit row per sequence.

Abridged Gemma 4 verify-export decoder inputs, TP=1, as the engine builds
them. A last-row decoder has no `logit_rows` leaf:

```json
[
  {"name": "batch", "kind": "ragged_batch", "children": [
    {"name": "tokens", "dtype": "int64", "shape": ["total_seq_len"], "device": "gpu:0"},
    {"name": "logit_rows", "dtype": "int32", "shape": ["logit_rows"], "device": "gpu:0"},
    {"name": "row_offsets", "dtype": "uint32", "shape": ["input_row_offsets_len"], "device": "gpu:0"}
  ]},
  {"name": "signals", "kind": "tp_signals", "children": [
    [{"dtype": "uint8", "shape": [294387728], "device": "gpu:0"}]
  ]},
  {"name": "kv", "children": [
    {"name": "sliding_attention", "kind": "paged_kv", "children": [
      [
        {"name": "kv_blocks", "dtype": "float8_e4m3fn", "shape": ["sliding_attention_total_num_pages", 2, 50, 128, 16, 256], "device": "gpu:0"},
        {"name": "lookup_table", "dtype": "uint32", "shape": ["replica_0_batch_size", "replica_0_sliding_attention_max_num_pages"], "device": "gpu:0"},
        {"name": "page_stride", "dtype": "int64", "shape": [1], "device": "cpu:0"}
      ]
    ]}
  ]}
]
```

Python reads a role back with `CompiledCallable.__deserialize__`, which
rebuilds each kinded node as the class `tree.kind` registered.

## The `engine-batch` plan

```text
artifact.json ── model.graphs ─────┐
              ── kv_cache ─────────┼─> load: validate, plan,  ──> each step:
              ── engine_config ────┤         allocate, wire         batch -> inputs
              ── batch_processor ──┘                                outputs -> results
```

At load, `engine-batch` builds one plan per role from that role's input tree.
It resolves every leaf against one Rust table: the fields of each group `kind`,
and which of three bindings each gets. That table is the only per-input
knowledge in Rust.

`engine-executor` turns the decoder's slots into a `DecoderPlan`, checked
against what the engine allocates for it, and binds them at each step as a
`PlannedInputSet`.

Tokens, row offsets, the paged KV cache lengths and lookup tables, next-token
logits, the speculative-decoding token-domain inputs and the spec outputs may
live on either side of the host/device bus, as the graph declares them.

- **Persistent:** wired once from a buffer the engine owns for the model's
  lifetime, such as KV blocks, a recurrent state pool, the pools of
  [request state](#request-state), allreduce signal buffers, or a decoder's
  workspace (`decoder_scratch`), which the engine allocates at its declared size
  on the device each buffer names.
- **Device view:** a device buffer allocated at its maximum size and cut to the
  batch each step, such as tokens, row offsets, or KV lookup tables. The set's
  graph input stager (`graph_input_stager.rs`) owns these buffers: each is one
  stager input, zeroed at load, and each step stages every one into fresh pinned
  host memory and sends them in one batch of copies per device. Replica-shared
  inputs use packed arenas with per-replica row bounds. Within each arena,
  staged ranges merge only for consecutive members in layout order and gaps of
  at most 64 KiB. A gap contains only the first member's unused capacity tail
  and alignment; an unstaged member always splits copies and keeps its earlier
  bytes. The same rule applies to eager staging and peer fan-out. Leaders upload
  before followers read, with one peer batch per follower device. Gap bytes are
  unread padding. The set wires each input's view at the step's shape.
- **Host scalar:** a small host value written every step, such as the
  number of logits to return, or a replica's context length
  (`batch_context`). Its `length` sums the replica's rows' context, each
  rounded up to a page. Its `total_length` sums the rows' context plus each
  decode row's drafts and later steps, and on a speculative export every row's
  drafts to write (MAX's `cache_valid_length_for_context`), a bound on the KV
  positions the step writes.

Each step walks the slots in order, with no branching on architecture: host
scalars are written, the device views are staged and sent once, then wired. A
role's outputs are read by path, so one role's output can feed another's
input by name, such as the vision graph's embeddings into the decoder's
`vision` group.

### Request state

A graph can keep state for each request from one step to the next, beside the
KV cache. For example, a sampled draft keeps the distributions its tokens came
from, and a text watermark keeps its keys and history. The graph declares this
state in a `request_pools` group, and the engine owns the memory. The engine
does not know what a state means: it only starts the rows and passes them on.

- **Pools.** Each state has a pool of shape `[seats + 1, *row]` on the first
  device of each data-parallel replica, or on every device. The pool's field
  takes the name of the state. The engine reads only the pool's device and the
  shape of its rows.
- **Rows.** `rows` gives the pool row of each step row: the seat its request
  holds. `--max-batch-size` counts the rows of one replica, so each replica has
  that many seats, numbered from 1. The scheduler, or the coordinator of a
  pipeline, gives a request a seat at admission and takes it back at release or
  preemption. Padding rows share row 0.
- **Steps.** A step reads and writes the rows of its requests in place. No
  state moves between steps, and a captured step replays over the same pools.
  A request that sits out a step keeps its row.
- **Start.** Before the first step of a request in its seat, the engine zeroes
  its row in every pool. If the host builds a part of the state, the scheduler
  gives it to the step that starts the state (`SequenceInfo::initial_state`),
  and the engine writes it. The writes run on the pool's stream, after the steps
  in flight, so they cannot reach a step of the request that had the seat
  before.
- **Memory.** The engine allocates the pools before it sizes the KV pool. Thus
  every boot counts them as resident, measured or not.

To add a state, change the graph:

1. Where the graph declares its `RequestPools`, name the state and give the
   type of one row, a `RequestRow`. Set `every_device` if each device of a
   replica needs a pool. A speculative driver adds its states with
   `with_request_pool`.
2. Where the graph uses the state, take its pools with `RequestPools.pools`.
   Pass each pool and its rows to the kernel that reads or writes them.
3. If the state does not start from zeros, build its first bytes on the host.
   `initial_state` in
   [unified.rs](../crates/engine-sched/src/scheduler/unified.rs) gives them to
   the step that starts the state.

A value that stays the same for a request's life, such as a key it sent, is
state too. Write it when the request starts. Do not feed it to the graph on
every step.

A pool is device memory, because a captured step replays no host work. State
that only the host reads belongs in the scheduler's record of the seat, `Seat`
in [unified.rs](../crates/engine-sched/src/scheduler/unified.rs). The record
starts and ends with the seat, as a pool row does.

The graph's side of the contract is in
[_request_pools.py](../../python/max/nn/_request_pools.py), and the engine's is
in [request_pools.rs](../crates/engine-driver/src/artifact/request_pools.rs).

### Validation at load

Every failure below is a hard error that names the role and leaf path:

- Each role's trees match its graph in the MEF: input count, dtypes, static
  dims, and devices.
- Every leaf is a field the engine can produce, and no required field is
  missing. An unsupported input, such as FP8 KV scales, fails the load
  rather than being skipped.
- The cache groups match the `kv_cache` groups.
- Every symbolic dim of a per-step input has a maximum.
- Each per-step input declares a dtype Mach stages for its field, and the static
  size it stages: two `data_parallel_splits` entries for one attention replica,
  and the KV group's dispatch record length. Most fields take one dtype.
  `tokens` and `draft_tokens` take int64 or int32. Mach narrows ids for an int32
  leaf and fails on an id past int32. `in_thinking_phase` takes bool or uint8,
  the same byte. Overlap needs int64 `tokens` and `draft_tokens`, because the
  realize writes int64 ids.

## Related docs

- [Serving a model](serving.md) — the artifact path the input plans are
  built for.
- [Architecture](architecture.md) — component ownership and the startup path
  the plan feeds.
- [engine-batch](../crates/engine-batch/) — the crate that plans one role's
  input tree.
- [Multimodal serving](multimodal.md) — the vision graph's tree that feeds the
  decoder's `vision` group.
- [Pipeline parallelism](pipeline-parallelism.md) — stage artifacts and the
  slot map that is not yet artifact-served.

[group-kinds]: ../../../max/tests/tests/pipelines/testdata/graph_group_kinds.json
