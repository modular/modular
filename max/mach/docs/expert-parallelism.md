# Expert parallelism (EP)

Status: MiniMax-M3 EP8/DP2 serves through this path; see
[MiniMax-M3](models/minimax-m3.md). A pipeline artifact records its expert
parallelism in the export (see [serving a pipeline
artifact](serving.md#serving-a-pipeline-artifact)).

EP serves MoE models by sharding expert weights across GPUs and exchanging
tokens through an in-graph all-to-all (dispatch/combine), instead of
replicating experts and allreducing hidden states. In MAX, EP is baked into
the compiled graph; Mach's job is to satisfy the graph's runtime contract.
Phase 1 is DP=1: attention TP=N + experts EP=N on N local GPUs.

## What Mach implements

Three contracts, mirroring the TP2 machinery:

1. **The ep-init handshake** (`engine-rt/src/ep_init.rs`). The EP comm
   buffers live on a symmetric heap allocated *inside* the one-time
   `ep_init` graph, which returns each device's buffer addresses as a
   `uint64[2, 3]` tensor. At startup (before the `PlannedInputSet` is
   built), the executor allocates the zero-filled int32 atomic-counter
   buffers, runs the artifact's `ep_init` graph once with them, before it
   sizes the KV pool, and reorganizes the
   returned addresses into six CPU `uint64[n_devices]` pointer tables
   (send x2, recv x2, recv-count x2). The counters are shared with the
   forward — `ep_init` writes its bookkeeping into them — so the handshake
   result owns them and outlives the input map. The decoder plan binds the
   counters and pointer tables from the decoder's `ep_payload` group.

2. **Per-step EP inputs**
   (`engine-driver/src/artifact/planned_input_set.rs`). The decoder plan binds
   these by their `engine-batch` field names (`engine-batch/src/fields.rs`):

   - `ep_payload.atomic_counters`: `EP_NUM_GROUPS * N` buffers at `N` devices,
     the handshake's zero-filled int32 device buffers, buffer `i` on device
     `i % N`.
   - `ep_payload.send_buf_ptrs`, `recv_buf_ptrs` and `recv_count_ptrs`:
     `EP_NUM_GROUPS` CPU `uint64[N]` tables each, from the handshake, constant.
   - `ragged_batch.host_row_offsets`: a CPU uint32 `[batch+1]` replica of
     `row_offsets`, per step.
   - `ragged_batch.data_parallel_splits`: CPU int64 `[0, batch]` (DP=1), per
     step.

   `EP_NUM_GROUPS` is 2, the double-buffer group count of MAX's EP comm plumbing
   (it must match `NUM_GROUPS` in `max/python/max/nn/ep_config.py`).
   `host_row_offsets` and `data_parallel_splits` exist for GLM-class EP graphs
   that declare DP scaffolding even at DP=1.

3. **Gates** (`ep_handshake` and the settings checks in
   `engine-driver/src/artifact/boot.rs`). The boot refuses:

   - A decoder that takes the EP counters when the artifact records no
     `ep_init` graph, or whose counters are not a static int32 buffer.
   - A failed `ep_init` handshake.

   When the EP group spans several nodes, the engine turns on the EP idle
   step: a node with no request work still runs an inert forward, so every
   node joins the same EP dispatch and combine. The group spans nodes when
   the artifact's EP degree is larger than its device count, because each
   node's artifact records the whole group's degree over its own devices. On
   one node, one engine steps all of its ranks together, so the idle step
   stays off.

   Overlap is allowed. The overlap feed writes the decoder's one token
   input, so a decoder that takes a copy per device or replica is refused at
   startup under overlap. Nothing else about EP conflicts: the counters and
   pointer tables are engine-lifetime constants wired into the one input set,
   the two forwards are enqueued on one stream so their dispatch/combine
   cannot interleave, and every per-step per-device input is staged into that
   set's buffers each launch.

## Native M3 decode capture

MiniMax-M3 EP8/DP2 supports device graph capture with one decode step per
forward, including plain text decode overlap. Sparse attention and the indexer
read live batch and cache lengths from device metadata. The
[capture runner](graph-capture.md#the-capture-runner) plans and keys the
graphs: boot captures every row count from 1 to the per-replica cap, and each
replica is padded to the widest by rows on the null page, so every replica
replays one graph. A served step stages the dispatch records of its aligned
shape. Prefill, and a decode shape outside the plan, run eagerly.
`max.graph_capture.captured_count` reports the graphs warmup kept;
`max.graph_capture.replay_outcome_count` reports replay hits and misses.

Under overlap, the DP scheduler separates prefill and decode across both
replicas. A synchronous fallback
refuses every batch carrying a prior in-flight request until that step
retires. See
[data-parallel decode](models/minimax-m3.md#data-parallel-decode).

Use the [M3 instructions](models/minimax-m3.md) for the eight-GPU configuration
and the reusable serving benchmark.

## Serving across nodes with moccl

An EP group can span nodes with the moccl backend over EFA. Each node runs one
engine on its own GPUs from its own pipeline artifact, and the engines meet at
node 0 when they start. These steps serve a model at DP8 per node and EP16
across two 8-GPU nodes.

1. Export each node's artifact with `max export` on virtual devices, with
   `--ep-backend moccl` and the node's `--ep-node-id`. moccl carries at most
   1024 tokens per rank, and every GPU is its own replica, so cap each step
   at 1024 input tokens.

   ```bash
   max export --model-path <hf-dir> --target cuda:sm_100 \
     --devices gpu:0,1,2,3,4,5,6,7 --data-parallel-degree 8 --ep-size 16 \
     --ep-backend moccl --ep-node-id 0 --max-batch-input-tokens 1024 \
     --enable-structured-output --output node0.m ...
   ```

   Repeat with `--ep-node-id 1` for node 1. Each artifact holds only its
   node's experts.

2. Boot each node on its own artifact with the same `MOCCL_LEADER` and
   `MOCCL_PORT`. `MOCCL_LEADER` is node 0's address, and
   every node must reach it over TCP at `MOCCL_PORT`. The artifact records the
   EP layout, so the engine needs no `--ep` flag.

   ```bash
   MOCCL_LEADER=<node 0 address> MOCCL_PORT=29620 \
     ./bazelw run --config=release //max/mach:run -- release \
     --model-id <model id> --model node0.m --weights <hf-dir> \
     --address '[::]:50051'
   ```

   Each engine ends its boot at `MOCCL_LEADER` and `MOCCL_PORT`, where it
   waits up to 600 s for every node to finish its own boot (warmup, capture,
   the KV tier), and only then starts its loop. Every EP step, an idle step
   included, spins on the other nodes and aborts after moccl's 120 s
   timeout, so a node that served before the others booted could abort. A
   node still missing after 600 s fails the boot. The EP idle step keeps a
   node without requests in step with the other nodes' dispatch and combine.
   On a single node, leave `MOCCL_LEADER` unset and the engine uses
   127.0.0.1.

3. Front both engines with one orchestrator started with
   `--pipeline-artifact node0.m`, which it reads for the tokenizer and the
   format spec only. `$ORCH` is the binary from [orchestrator
   serving](orchestrator-serving.md).

   ```bash
   $ORCH --profile grpc-loadbalancer --port 8091 \
     --grpc-inference-endpoints grpc://<node 0>:50051,grpc://<node 1>:50051 \
     --pipeline-artifact node0.m ...
   ```

`MOCCL_NIC_EXCLUDE` takes NIC names to skip, separated by commas, and
`MOCCL_EFA_SL` sets the service level of the EFA queue pairs, where 8 is the
low-latency level. moccl spins one host thread per GPU to ring the NIC
doorbells, so leave a core free for each GPU. If one node stops, the others
abort on moccl's timeout instead of exiting cleanly.

Greedy output can differ from a single-node run at BF16 rounding, because a
token whose experts sit on both nodes adds the other node's share as a BF16
partial sum. For the same reason it can differ between the two nodes.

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
- [Serving a model](serving.md) — the artifact boot that runs the handshake.
