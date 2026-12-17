# Expert parallelism (EP)

Status: the MiniMax-M3 EP8/DP2 registry entries serve through this path; see
[MiniMax-M3](models/minimax-m3.md). Artifact models record their expert
parallelism in the export (see [serving a pipeline
artifact](serving.md#serving-a-pipeline-artifact)).

EP serves MoE models by sharding expert weights across GPUs and exchanging
tokens through an in-graph all-to-all (dispatch/combine), instead of
replicating experts and allreducing hidden states. In MAX, EP is baked into
the compiled graph; Mach's job is to satisfy the graph's runtime contract.
Phase 1 is DP=1: attention TP=N + experts EP=N on N local GPUs.

## What Mach implements

Four contracts, mirroring the TP2 machinery:

1. **The ep-init handshake** (`engine-rt/src/ep_init.rs`). The EP comm
   buffers live on a symmetric heap allocated *inside* the one-time
   `ep_init` graph, which returns each device's buffer addresses as a
   `uint64[2, 3]` tensor. At startup (before `PersistentInputMap` is
   built), the executor allocates the zero-filled int32 atomic-counter
   buffers, runs the `ep_init` MEF once with them, and reorganizes the
   returned addresses into six CPU `uint64[n_devices]` pointer tables
   (send x2, recv x2, recv-count x2). The counters are shared with the
   forward — `ep_init` writes its bookkeeping into them — so the handshake
   result owns them and outlives the input map. A
   [pipeline artifact's boot](serving.md#serving-a-pipeline-artifact) runs
   the same handshake with the artifact's `ep_init` graph, before it sizes
   the KV pool, and its decoder plan binds the counters and pointer tables
   from the decoder's `ep_payload` group in place of the slots below.

2. **Per-step EP input slots** (`engine-core/src/config.rs`,
   `engine-rt/src/persistent_input_map.rs`). `InputSlotMap.extra_inputs`
   declares a positionless tail of model-specific inputs laid out after the KV
   groups in declaration order. Each `ExtraInputKind` has a fixed width per
   device count and a fixed wiring shape:

   | Kind                  | Slots at N devices               | Wiring                                                                                                                                  |
   |-----------------------|----------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------|
   | `EpAtomicCounters`    | `EP_NUM_GROUPS * N` (`2 * N`)    | handshake's zero-filled int32 device buffers, slot `i` on device `i % N`; size introspected from the MEF                                |
   | `EpPointerTensors`    | `3 * EP_NUM_GROUPS` (`6`)        | CPU `uint64[N]` tables from the handshake; constant                                                                                     |
   | `HostRowOffsets`      | `1`                              | CPU uint32 `[batch+1]` replica of `row_offsets`, per step                                                                               |
   | `DataParallelSplits`  | `1`                              | CPU int64 `[0, batch]` (DP=1), per step                                                                                                 |
   | `BatchContextLengths` | `1`                              | CPU int32 `[1]`, constant 0                                                                                                             |
   | `DecoderPositionIds`  | `1`                              | one shared int64 `[3, total_seq_len]` device tensor of M-RoPE positions (temporal, height, width), refreshed per step; one at every `N` |

   `EP_NUM_GROUPS` is 2, the double-buffer group count of MAX's EP comm plumbing
   (it must match `NUM_GROUPS` in `max/python/max/nn/ep_config.py`).
   `HostRowOffsets`, `DataParallelSplits` and `BatchContextLengths` exist for
   GLM-class EP graphs that declare DP scaffolding even at DP=1.
   `DecoderPositionIds` is not EP at all: Qwen3.5's graph declares it at either
   KV dtype so image tokens can advance by their compressed grid extent, and it
   rides the same extra-input tail.

3. **MoE weight mapping** (`model_registry.rs`). The MEF registry names
   each expert weight the way the checkpoint stores it: MAX's `MoE` layer
   keeps one external constant PER EXPERT for a per-expert checkpoint and
   stacks them in-graph (`ops.stack`), and Gemma 4's BF16 MoE declares the
   checkpoint's expert stacks as stored. No tensor is split or concatenated
   at load. The remaining work is renames in `weight_name_replacements`,
   verified against a compiled A4B MEF's weight registry: Gemma-4 MoE maps
   `experts.` to `moe_block.experts.` and `router.*` to `moe_block.gate.*`.

4. **Gates** (`Config::validate_ep_compatibility`, enforced in engine-cli,
   engine-driver, engine-benchmark, and the executor). In code order, the
   validator rejects:

   1. `ModelRequiresEp`: `--ep` is off but the model's input map declares
      either half of the EP tail (its MEF cannot be driven without the
      handshake). With `--ep` off and no EP tail, validation ends here.
   2. `ModelNotEpServable`: the registry entry does not set `ep_servable`.
   3. `IncompleteEpTail`: the input map declares only one of
      `EpAtomicCounters` / `EpPointerTensors`. The forward reads both and
      ep-init needs the counters, so a partial tail would abort later in
      the executor.
   4. `MultiDeviceRequired`: fewer than 2 devices.
   5. `OverlapPerDeviceTokens`: `--overlap` with a per-device token input
      (see below).
   6. `SpecUnsupported` for EP layouts other than M3.1 DSpark at EP8, then
      `GraphCaptureUnsupported` for layouts other than native MiniMax-M3 EP8
      with data parallelism (DP2, and M3.1 DSpark at DP8) and the GLM-5.3-Flash
      pipeline stage's plain decode at EP8/DP1.
      The stage declares the capability on its registry row
      (`RegistryEntry::ep_decode_capture_at_dp1`), so no other entry gains a
      capture path by being renamed; the flag claims a capture-keyable dispatch
      schema, which the gates check, and a decode graph with no cross-device
      stream wait, which is a property of the export and was verified on GPU.
      Under `--overlap` the DP1 capture holds only for a spec-off boot of an
      entry in `EP_DECODE_CAPTURE_OVERLAP_ENTRIES`, which lists none now.
   7. `MissingEpInitMefPath`: `--ep-init-mef` is empty. It fires last, so a
      config that is wrong in several ways reports the structural problem
      before the missing path.

   `--ep-idle-step` is for an EP graph whose experts span several nodes: a
   node with no request work still runs an inert forward so every node joins
   the same EP dispatch and combine rendezvous. It requires `--ep` and is off
   by default.

   The native MiniMax-M3 EP8/DP2 entries set `ep_servable`. Neither
   `RadixArk/Qwen3.8-Flash-Next-NVFP4` nor any Gemma entry sets it.

   `--overlap` is allowed, and the gate on it is now a property of the
   model rather than of EP. The overlap launch chain replaces exactly one input
   by name — the decode-token slot — with the realize helper's on-device
   output, so it is complete only when `field_cardinality.tokens` is `Single`;
   a per-device token input would leave ranks 1.. reading a stale host
   placeholder. Nothing else about EP conflicts: the counters and pointer
   tables are engine-lifetime constants wired into the one input set, the two
   forwards are enqueued on one stream so their dispatch/combine cannot
   interleave, and every per-step per-device input is staged into that set's
   buffers each launch. Plain-decode overlap requires a sampler MEF (host argmax
   re-serializes the loop); spec overlap samples in the fused graph, and
   `--spec` refuses `--sampler`.

## Native M3 decode capture

MiniMax-M3 EP8/DP2 supports device graph capture with one decode step per
forward, including plain text decode overlap. Sparse attention and the indexer
read live batch and cache lengths from device metadata. Dense attention uses
host dispatch metadata for each replica. Its B200 FP8 route chooses its own
partitions from the host cache bound. The capture key includes both split-K
partition counts and cache-length buckets, the global row count, the replica-0
row count. Unequal and empty replicas can't replay a
graph recorded for another split, partition count, or cache-length bucket. Host
row offsets and DP splits stay equal to their capture values for width-one
decode.

The indexer derives its scratch launch capacity from a host cache bound.
Captured decode pins that indexer bound to `max_length` for each nonempty
replica. Dense host dispatch rounds each replica's live context up to a power
of two, capped at `max_length`, and computes its partition count from that
bound. Separate capture keys retain the host geometry at each bucket boundary;
device row cache lengths remain live inputs. Empty replicas retain a zero
bound, and prefill uses its actual bounds and runs eagerly.

Startup captures balanced and single-replica shapes at powers of two, plus the
configured per-replica capacity. Decode captures additional exact split shapes
and cache-length buckets on demand, up to 256 retained graphs. Capture work
contributes to the latency of the first batch using a new split or cache-length
bucket. Additional shapes beyond that limit run eagerly. The
`max.graph_capture.captured_count` gauge includes on-demand graphs;
`max.graph_capture.replay_outcome_count` reports replay hits and misses.

Under overlap, on-demand capture uses the already-staged input buffers after
device token feedback. Re-staging host tokens here would overwrite the next
step's tokens with stale values. The DP scheduler also separates prefill and
decode across both replicas while overlap is active. A synchronous fallback
refuses every batch carrying a prior in-flight request until that step
retires. See
[data-parallel decode](models/minimax-m3.md#data-parallel-decode).

Use the [M3 instructions](models/minimax-m3.md) for the eight-GPU configuration
and the reusable serving benchmark.

## Compiling an EP model

```bash
./bazelw run //max/mach/tools/gen-mef:gen_mef -- \
  --model <checkpoint> --device-ids 0 1 \
  --ep-size 2 --ep-use-allreduce \
  --max-batch-size 16 --max-length 8192 --kv-cache-page-size 128 \
  --input-spec ~/mefs/model.input-spec.json \
  --weight-registry ~/mefs/model.weight-registry.json
```

`--ep-size N` must equal the GPU count for a single-node export. For an
export spanning several nodes, set `N` to a multiple of the GPU count and
pass `--ep-node-id` with the 0-based node id. Each node's graph holds only its
own experts, so every node exports with its own id. `--ep-backend` picks an
alternate EP backend, such as moccl, at export. A moccl engine finds node 0
through `MOCCL_LEADER` and `MOCCL_PORT`, which every node sets at run time, so
one exported MEF serves any host. `--ep-use-allreduce` is required for the DP=1
shape Mach serves: TP attention replicates the token set, so the EP kernels
route tokens locally, each device returns a PARTIAL sum over its local
experts, and the existing TP allreduce completes it (the P2P dispatch/combine
path assumes DP-sharded tokens). A model whose
layers reduce-scatter tokens before dispatch declares
`ep_dispatch_token_layout = "tp_sharded"` (MiniMax-M3 and GLM-5.3, which
slice the rows inside each MoE block, do; Muse Spark's export dispatches
the same tp-sharded rows, and its artifact records the parallel degrees
and the capture shapes);
gen_mef requires P2P for it and rejects `--ep-use-allreduce`. A model
whose layout follows the backend answers `ep_dispatch_token_layout_for`
instead: GLM-5.3-Flash dispatches each device's share of the rows under
P2P and keeps them replicated under `--ep-use-allreduce`, so gen_mef
accepts either backend for it. A model
running data-parallel attention declares
`ep_dispatch_token_layout = "dp_replicated"` (MiMo-V2.6-Flash's ModuleV3
build does): one replicated batch per replica, which follows the
replicated rule below data parallelism and requires P2P above it —
gen_mef rejects `--ep-use-allreduce` whenever `--data-parallel-degree`
exceeds 1. MAX sizes the EP
buffers
for `--max-batch-input-tokens` (8192 by default); gen_mef records the value in
the sidecar, and the engine refuses settings that let a step carry more
tokens (a larger or unlimited budget, draft rows).
gen_mef exports
the transformer MEF, an `<output>-ep-init.mef` handshake MEF, and (with
`--weight-registry`) the weight-name contract. Name the contract
`<mef-stem>.weight-registry.json`: the engine reads that sidecar at boot and
refuses a load that drops a name the graph resolves or supplies one at a
different byte extent, which is otherwise undetectable — the weights reach MAX
as bare pointers, so a width mismatch is read rather than caught.

gen_mef also writes `<output>-ep-init.input-spec.json`, which records the
SHA-256 of the forward MEF exported with the EP-init (`forward_mef_sha256`).
Before the handshake, the engine hashes the forward it serves and refuses an
EP-init bound to a different one, such as an EP-init left beside a
re-exported forward. The forward is the MEF the boot serves, so a spec boot
needs the spec export's EP-init. An
EP-init without the sidecar, or a sidecar without the field, boots unchecked.
Serve with:

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id <registry id> --model <mef> --weights <hf-dir> \
  --devices 0,1 --ep --ep-init-mef <ep-init.mef> ...
```

## Serving across nodes with moccl

An EP group can span nodes with the moccl backend over EFA. Each node runs one
engine on its own GPUs, and the engines meet at node 0 when they start. These
steps serve MiniMax-M3 NVFP4 at EP16 on two 8-GPU nodes.

1. Export one MEF set per node. Add `--ep-backend moccl` and the node's
   `--ep-node-id` to the model's EP export flags. The export uses virtual
   devices, so one machine can build every node's set.

   ```bash
   ./bazelw run --config=release //max/mach/tools/gen-mef:gen_mef_modulev3 -- \
     --model <hf-dir> --device-ids 0 1 2 3 4 5 6 7 \
     --virtual-devices 8 --virtual-target-arch sm_100a \
     --data-parallel-degree 2 --ep-size 16 --ep-backend moccl \
     --ep-node-id 0 --output node0/m3.mef ...
   ```

   Repeat with `--ep-node-id 1` for node 1. Each set holds only its node's
   experts, and an engine that boots another node's set raises at EP init.

2. Start an engine on every node with the same `MOCCL_LEADER` and
   `MOCCL_PORT`. `MOCCL_LEADER` is node 0's address, and every node must reach
   it over TCP at `MOCCL_PORT`.

   ```bash
   MOCCL_LEADER=<node 0 address> MOCCL_PORT=29620 \
     ./bazelw run --config=release //max/mach:run -- release \
     --model node0/m3.mef --weights <hf-dir> --devices 0,1,2,3,4,5,6,7 \
     --ep --ep-init-mef node0/m3-ep-init.mef --ep-idle-step ...
   ```

   EP init waits up to 120 s for every node to join, so the engines can start
   in any order. `--ep-idle-step` keeps a node without requests in step with
   the other nodes' dispatch and combine. On a single node, leave
   `MOCCL_LEADER` unset and the engine uses 127.0.0.1.

3. Run one orchestrator in front of every node's engine. `$ORCH` is the binary
   from [orchestrator serving](orchestrator-serving.md).

   ```bash
   $ORCH --profile grpc-loadbalancer --port 8091 \
     --grpc-inference-endpoints grpc://<node 0>:50051,grpc://<node 1>:50051 \
     --format-spec minimax_m3 ...
   ```

`MOCCL_NIC_EXCLUDE` takes NIC names to skip, separated by commas, and
`MOCCL_EFA_SL` sets the service level of the EFA queue pairs, where 8 is the
low-latency level. moccl spins one host thread per GPU to ring the NIC
doorbells, so leave a core free for each GPU. If one node stops, the others
abort on moccl's timeout instead of exiting cleanly.

### From a pipeline artifact

A model that Mach serves from a pipeline artifact exports one artifact per
node with `max export` and the same three EP flags. These steps serve a
model at DP8 per node and EP16 across two 8-GPU nodes.

1. Export each node's artifact on virtual devices. moccl carries at most
   1024 tokens per rank, and every GPU is its own replica, so cap each step
   at 1024 input tokens.

   ```bash
   max export --model-path <hf-dir> --target cuda:sm_100 \
     --devices gpu:0,1,2,3,4,5,6,7 --data-parallel-degree 8 --ep-size 16 \
     --ep-backend moccl --ep-node-id 0 --max-batch-input-tokens 1024 \
     --enable-structured-output --output node0.m ...
   ```

2. Boot each node on its own artifact with `--ep-idle-step` and the same
   `MOCCL_LEADER` and `MOCCL_PORT`. The artifact records the EP layout, so the
   engine needs no `--ep` or `--ep-init-mef`.

   ```bash
   MOCCL_LEADER=<node 0 address> MOCCL_PORT=29620 \
     ./bazelw run --config=release //max/mach:run -- release \
     --model-id <model id> --model node0.m --weights <hf-dir> \
     --ep-idle-step --address '[::]:50051'
   ```

3. Front both engines with one orchestrator started with
   `--pipeline-artifact node0.m`, which it reads for the tokenizer and the
   format spec only.

Greedy output can differ from a single-node run at BF16 rounding, because a
token whose experts sit on both nodes adds the other node's share as a BF16
partial sum. For the same reason it can differ between the two nodes.

## Load balancing (EPLB)

Dynamic expert-parallel load balancing moves and replicates hot experts
while serving. The configuration surface and expert-load counting have
landed: a profiled export counts routed tokens per expert in the graph, and
the engine reads the counts back into a load window, gauges, a debug route
and a stats file ([expert-load counting](#expert-load-counting)). Placement
changes have not landed. `--eplb` runs on the allow-listed models and is
refused, with a named reason, everywhere else.

One JSON drives both sides: `gen_mef --eplb-config` reads its `export`
section, `engine-cli --eplb --eplb-config` reads all of it. Each flag takes
inline JSON (starting with `{`) or a file path. Every field is optional,
unknown keys are refused at every level, and relative paths resolve
against the working directory.

```json
{
  "export": {
    "redundant_experts_per_gpu": 0,
    "max_replicas": 1
  },
  "runtime": {
    "initial_placement": { "placement": "last.placement.json" },
    "save_placement_path": "last.placement.json",
    "window_steps": 1000,
    "interval_steps": 3000,
    "stat_interval_steps": 100,
    "gate": { "min_imbalance": 1.05, "min_gain": 0.02, "per_layer": true },
    "report": "log"
  }
}
```

Export section (compiled into the MEF):

| Field                       | Default               | Rule                                          |
|-----------------------------|-----------------------|-----------------------------------------------|
| `redundant_experts_per_gpu` | `0`                   | Extra slots per GPU. Reserved: only `0`       |
| `max_replicas`              | `min(16, 1 + R * ep)` | Most copies of one expert. Reserved: only `1` |

Every EPLB export compiles the routing counters in and leaves the router
unfolded, so its placement can change while serving. There is no static
mode: a fixed placement is a dynamic one that is never rebalanced. An
export plans no placement: it starts from the identity placement. The
replica fields stay reserved until a dynamic export compiles empty replica
slots of its own. gen_mef refuses an architecture without EPLB wiring, which
today includes every ModuleV3 one.

Runtime section (read by the rebalance loop):

| Field                 | Default     | Rule                                                                     |
|-----------------------|-------------|--------------------------------------------------------------------------|
| `initial_placement`   | `"trivial"` | `"trivial"`, `{"placement": path}` or `{"stats": path}`; placement wins  |
| `save_placement_path` | none        | Written on every applied rebalance and at shutdown                       |
| `window_steps`        | `1000`      | Steps of counts one plan reads; > 0                                      |
| `interval_steps`      | `3000`      | Steps between attempts; at least `window_steps`                          |
| `stat_interval_steps` | `100`       | Steps per row of counts copied from the GPUs; must divide `window_steps` |
| `gate.min_imbalance`  | `1.05`      | Window max-over-mean load a layer must reach; >= 1                       |
| `gate.min_gain`       | `0.02`      | Predicted MoE-time gain a layer must reach; in [0, 1)                    |
| `gate.per_layer`      | `true`      | Gate each MoE layer on its own                                           |
| `apply.*`             | see below   | Reserved: only the implemented value is accepted                         |
| `algorithm`           | `"default"` | Reserved                                                                 |
| `rebalance`           | `"off"`     | `"off"` counts only; `"on"` waits for the planner                        |
| `report`              | `log`       | `off`, `log`, `prometheus` or `both`                                     |
| `debug.*`             | off         | `dry_run`, `blocking_apply`, `force_rebalance`, `dump_stats_path`        |

The reserved `apply` fields accept only `layers_per_step: 1`,
`transport: "d2d"`, `copy_threads: 1` and `batching: false`.
`debug.synthetic_imbalance` is refused: it is not implemented yet.
There are no environment-variable aliases.

### Export sidecar

gen_mef writes `<stem>.eplb-spec.json` beside the MEF: the export section as
written plus the facts derived from it (resolved redundant experts, slots per
GPU, `log2phy` width, counters, MoE layer indices, logical experts, experts per
token), bound to the MEF by its SHA-256. The engine reads it instead of
inferring those facts from the input map.

### Startup gate

`--eplb` is refused, by name, unless:

- `--ep` is set and the sidecar is present, belongs to this MEF, and is
  self-consistent.
- An `export` section given at serve time agrees with the sidecar's.
- The sidecar's EP degree equals the device count, and the MEF records
  routing counters.
- An allow-list row names the model and admits each feature in use: data
  parallelism, speculative decoding, graph capture, overlap.

The allow-list (`engine_core::eplb::ALLOW_LIST`) holds MiniMax-M3 NVFP4
EP8/DP2 (data parallelism, graph capture, overlap) and MiniMax-M3.1 DSpark
EP8/DP2 (the same plus speculative decoding), the configurations of their
documented recipes.
`--eplb` counts and reads the expert load back; nothing rebalances yet.
Rows are added one at a time, each with its own test.
Pipeline stages and multi-node serving take no `--eplb`.

### Expert-load counting

Every EPLB export counts, on every GPU, the tokens routed to each of its expert
slots in each layer. The EP dispatch adds each slot's routed-token count,
without the FP8 row padding, to a running uint64 tally where the dispatch waits
for arrivals; the fused megaFFN MoE adds the same counts. The tally is never
reset on the device: the host differences successive readings. Its shape is
`[num_layers, slots_per_gpu]` per GPU, one row per transformer layer, so dense
layers' rows stay zero. Each MoE layer passes its layer index to the dispatch as
a graph input.

The tally is one `eplb_expert_load` leaf per GPU in the graph's
`ep_payload`, after the pointer tables. The engine sizes it from the export
sidecar rather than from the model's registry entry, and appends it to the
registry slot map after its EP pointer tables. It is allocated once,
zero-filled, beside the EP sync counters.

Every `stat_interval_steps` serving steps, the executor enqueues a copy of
each GPU's tally into pinned host memory behind a per-GPU fence, and a later
step hands the bytes to a collector thread; the step thread never waits on
the device. A copy still in flight at the next interval folds that interval
into the following row. Without pinned memory the engine warns at startup
and reads the tally blocking, once per interval. The first serving step
takes the baseline, so warmup counts never reach a row.

The collector keeps the last `window_steps / stat_interval_steps` rows and
summarizes them over the MoE layers. `report` decides where that goes:

| Output                            | When                      | Content                                                             |
|-----------------------------------|---------------------------|---------------------------------------------------------------------|
| `max_eplb_balancedness`           | Every row (`prometheus`)  | Mean over MoE layers of mean-over-max tokens per GPU, in (0, 1]     |
| `max_eplb_max_gpu_imbalance`      | Every row (`prometheus`)  | The worst layer's max-over-mean tokens per GPU                      |
| `max_eplb_max_expert_imbalance`   | Every row (`prometheus`)  | The worst layer's max-over-mean tokens per logical expert           |
| `max_eplb_window_rows`            | Every row (`prometheus`)  | Rows the window holds                                               |
| `max_eplb_window_routed_tokens`   | Every row (`prometheus`)  | Tokens routed through the window                                    |
| `max_eplb_readings_dropped_total` | Each loss                 | Readings lost, tagged `reason`: `queue_full`, `device` or `invalid` |
| `EPLB load window` log line       | Every full window (`log`) | Balancedness and each MoE layer's GPU imbalance                     |
| `debug.dump_stats_path`           | Every full window         | The window as a stats file, written through a rename                |

Per-layer values stay out of `/metrics`, so a pod exports a handful of
series rather than one per layer. On the metrics port,
`GET /debug/eplb/stats` returns the window as JSON (each row's prefill,
decode, draft and padding tokens beside the routed tokens the GPUs counted,
and every MoE layer's tokens and imbalance), and
`POST /debug/eplb/stats/reset` drops the rows on the host only. The baseline
stays, so the next row counts from the latest reading. Both routes answer
404 while nothing counts.

In Datadog the gauges arrive through the engine's OpenMetrics check under its
namespace and are read bare: `mach_engine.max_eplb_max_expert_imbalance` is the
one to chart first, the skew a placement will absorb, beside
`mach_engine.max_eplb_max_gpu_imbalance`, the number a rebalance is meant to
move. The counter reads at `mach_engine.max_eplb_readings_dropped.count` and is
registered at zero for every `reason` when the collector starts, so a flat zero
is health and a missing series means the engine is not profiling or the scrape
broke. The gauges have no series until the first row lands, and none under
`report: log`. The
[instrumentation reference](metrics-reference.md#maxeplb-expert-parallel-load-balance)
has the full catalog entry.

Limits today:

- The collector folds slots into experts through the identity placement
  only. A sidecar that records redundant experts still counts, but the
  engine warns at startup and reads nothing back until it can read that
  placement.
- Of the speculative-decoding graphs, MiniMax-M3.1 `DSpark` counts, and the
  executor reads the tallies back after every fused step. The graph takes the
  tallies after the EP pointer tables, and the export records `eplb_expert_load`
  in its `m31_dspark_contract`. A captured step pads every DP replica to its
  graph's row bucket. The padding rows hold no request, but the experts route
  their anchor and drafts, so the GPUs count them and the batch mix reports them
  as padding tokens. gen_mef refuses `--eplb-config` for an architecture without
  EPLB wiring, and Mach serves no Eagle algorithm.
- Pipeline stages run TP1 without EP, so they never count.

Counting costs one atomic add per local expert per MoE layer in the dispatch
wait kernel, a dispatch launched per device, and a small async copy per GPU
every `stat_interval_steps`. On 8 B200s serving MiniMax-M3 NVFP4 with EP8 and
DP2, the same export with counting on and off showed no difference beyond
run-to-run noise at concurrency 1, 16 and 32: at concurrency 32, over three
alternating 300 s pairs, every TPOT, TTFT and throughput delta stayed under one
standard deviation (about 1%). Greedy outputs matched, and nsys showed the
counting dispatch kernel no slower than the plain one. An end-to-end benchmark
cannot resolve effects below about 1%.

### Placement and stats files

A placement file holds each MoE layer's `phy2log` row (physical slot `p`
on GPU `p / slots_per_gpu`) with the EP layout it assumes; a stats file
holds per-layer routed-token counts. Both carry `format`, `version`,
`num_layers` and `moe_layer_indices`, one row per MoE layer. A stats file
may also split `total_routed_tokens` into `non_draft_tokens`,
`draft_candidate_tokens` (the drafts a speculative verify step routes
through the experts) and `padding_tokens` (the inert rows a captured
speculative step pads its replicas with); the engine writes the split.
`engine_core::eplb::{PlacementFile, StatsFile}` and
`max/mach/tools/gen-mef/eplb_files.py` apply the same rules.

### Export, then serve

```bash
./bazelw run //max/mach/tools/gen-mef:gen_mef -- \
  --model <hf-dir> --device-ids 0 1 2 3 4 5 6 7 --ep-size 8 \
  --eplb-config eplb.json ...
./bazelw run --config=release //max/mach:run -- release \
  --model <mef> --devices 0,1,2,3,4,5,6,7 --ep --ep-init-mef <ep-init.mef> \
  --eplb --eplb-config eplb.json ...
```

## What does not change

- **Scheduler**: engine-sched is device-agnostic; EP at DP=1 is invisible
  to it.
- **KV cache**: engine-kv shards KV heads by the global device count, which
  is correct while attention-TP degree == device count (DP=1).
- **gRPC surface, sampler, grammar path**: unchanged.

## Related docs

- [Pipeline parallelism](pipeline-parallelism.md) — the stage layout that shares
  a device set with EP.
- [Prefill/decode disaggregation](disaggregation.md) — the other multi-device
  topology.
- [Instrumentation](instrumentation.md) — the EPLB gauges and counters.
- [Serving a model](serving.md) — the artifact boot that runs the handshake.
