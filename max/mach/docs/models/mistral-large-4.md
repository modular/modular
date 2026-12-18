# Mistral Large 4

Mach serves `mistralai/Mistral-Large-4-1T-A52B-NVFP4` from a `max export`
pipeline artifact of MAX's `MistralLarge4ForConditionalGeneration_ModuleV3`
architecture, through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)),
on eight B200 GPUs. The artifact records the
devices, the batch envelope, the KV cache, the sampler and, for a speculative
export, the fused DSpark graph. Attention runs TP8 and the routed experts shard
their FFN width over the same eight ranks, so no token leaves its rank: this is
the default export. The expert-parallel layout is an export flag
([expert-parallel layout](#expert-parallel-layout)). Mach is the only engine
that serves the model: the target's and the DSpark drafter's MAX architectures
are Mach-only, so `max serve` serves them on Mach through cascade,
`max serve --legacy` refuses them, and `max export` builds them. Mach
serves text only ([limits](#limits)).

The serving envelope is batch 64 at a 16,384-token prefill chunk. That is a
fix, not a tuning choice: [batch size](#batch-size) has why.

Mistral Large 4 is 72 MLA layers with a DSA sparse indexer on 44 of them; layer
0 is a dense MLP and layers 1-71 are `MoE` of 128 NVFP4 routed experts (top-4)
plus one FP8 shared expert. Every fourth layer is NoPE, and the nine layers from
39 to 71 read layer 35's cached latent instead of writing their own.

|                  |                                                                      |
|------------------|----------------------------------------------------------------------|
| Hidden / heads   | 6144 / 64 q heads; `q_lora_rank` null (queries go straight in)       |
| MLA              | `kv_lora_rank` 512, `qk_nope` 64, `qk_rope` 64, `v_head` 128         |
| Sparse attention | DSA indexer, top-2048, 32 index heads at head dim 128                |
| MoE              | 128 routed experts top-4 + 1 shared; layer 0 dense (FFN 24,576)      |
| Rope             | YaRN (theta 10000, factor 2048) + LeRoPE alpha; GPT-J interleaved    |
| Vocabulary       | 204,800, untied `lm_head`, tekken BPE                                |
| Context          | 1,048,576 advertised; this page's export at `--max-length 262144`    |
| Weights          | 111,091 tensors in 32 consolidated shards, 610 GB (~76 GB per B200)  |

## State and KV

The artifact's `kv_cache` section records four groups sharing one arena, so
their pages carry the same IDs. The rope/NoPE split is native rather than
padded: a cache leaf carries one row width, and every fourth layer is NoPE, so
the 72 layers hold 63 latent slots in two widths.

| Group | Contents                                            | Per token per layer      | Layers |
|-------|-----------------------------------------------------|--------------------------|--------|
| 0     | Rope MLA latent (`kv_lora_rank + qk_rope_head_dim`) | 576, `--kv-cache-format` | 54     |
| 1     | NoPE MLA latent                                     | 512, `--kv-cache-format` | 9      |
| 2     | Indexer keys                                        | 128, FP8 (pinned)        | 44     |
| 3     | Indexer key scales                                  | 1, `float32` (pinned)    | 44     |

Layers 3, 7, ... 71 are NoPE; of those, the nine cross-layer readers
(39, 43, ... 71) map to layer 35's slot and own no slot, so the 63 latent
slots are 54 rope + 9 NoPE. Only the 44 `full` layers of `indexer_types` hold
an indexer slot; the 28 `shared` layers carry the previous full layer's top-k
forward. A DSpark export appends the drafter's group: three layers of one
576-wide bf16 latent.

At `--kv-cache-format float8_e4m3fn` a token costs 41,520 bytes of KV across
the four groups — 54 x 576 for the rope latent, 9 x 512 for the NoPE one,
44 x 128 for the indexer's keys and 44 x 4 for its `float32` per-token scales —
so a 128-token page is 5,314,560 bytes. The latent is replicated across the
eight TP ranks (`num_kv_heads 1`), so that cost is per GPU. A full
262,144-token request is 10.1 GiB.

## Weights

The checkpoint is Mistral's consolidated naming (no `model.` prefix), and the
repo publishes no `config.json`: MAX derives it from the checkpoint's
`params.json` on load. The tokenizer is the base repo's, loaded at its pinned
revision. MAX's weight rules (`mistral_large4_weight_rules`), which the
artifact's `weight_loader` section records, only rename and drop:

- They drop the `mtp_dspark.*` drafter, which the DSpark architecture's own
  rules (`dspark_weight_rules`) name for the fused graph.
- They graft the text tensors under `language_model.` and rename the
  checkpoint's `attention`, `attention_norm`, `ffn_norm`, `feed_forward`,
  `experts`, `shared_experts`, `gate` and `output` names to the module's.
- The FP8 block scales keep ModelOpt's name (`weight_scale`) and its 4-D
  `[rows / 128, 1, cols / 128, 1]` layout: the module declares them as stored,
  and the graph drops the unit axes in `$init`.
- The vision tower keeps the checkpoint's names. Its Q and K projections are
  reordered for the rotary halves in the graph, not in the loader.

Every rule borrows a contiguous range of the mmap, so the load allocates
nothing.

## Export

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 \
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path mistralai/Mistral-Large-4-1T-A52B-NVFP4 \
  --devices gpu:0,1,2,3,4,5,6,7 --prefer-module-v3 \
  --quantization-encoding float4_e2m1fnx2 --kv-cache-format float8_e4m3fn \
  --max-batch-size 64 --max-length 262144 --max-batch-input-tokens 16384 \
  --kv-cache-page-size 128 --enable-structured-output \
  --output ~/artifacts/mistral-large-4-tp8.m
```

The artifact holds the decoder and the bitmask sampler. The decoder takes the
named decoder inputs: the ragged batch, the batch's context length and the four
KV groups. `--quantization-encoding float4_e2m1fnx2` names the checkpoint's own
encoding, which the export would otherwise infer.

## Serve

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=90 \
./bazelw run --config=release //max/mach:run -- release \
  --model-id mistralai/Mistral-Large-4-1T-A52B-NVFP4 \
  --weights <checkpoint snapshot> \
  --model ~/artifacts/mistral-large-4-tp8.m \
  --device-memory-utilization 0.85 --enable-chunked-prefill \
  --device-graph-capture --address 0.0.0.0:50051
```

The engine reads the devices, the batch and prefill sizing, the KV cache and
the sampler from the artifact, and refuses the flags that would restate
them. `--model-id` only labels the boot.

Front the engine with the Rust orchestrator using
`--format-spec mistral_large4`; clients then see
`mistralai/Mistral-Large-4-1T-A52B-NVFP4`:

```bash
orchestrator --profile grpc-loadbalancer --port 8091 \
  --grpc-inference-endpoints grpc://localhost:50051 \
  --tokenizer-config '{"mode":"optimized","pool_size":4}' \
  --format-spec mistral_large4 --enable-prefix-cache-reset-endpoint
```

`optimized` tokenizer mode works from the committed `mistral-large4` blobs, so
no Hugging Face tokenizer fetch is needed.

The smoke row `mistralai/Mistral-Large-4-1T-A52B-NVFP4`
(`max/tests/integration/accuracy/smoke_tests/internal/mach_variants.py`)
exports and boots this artifact.

## Expert-parallel layout

Add `--ep-size 8 --ep-use-allreduce` to the export: attention stays TP8 and the
routed experts split into 16 whole experts per rank, with a dispatch and a
combine around the FFN. The layer's collectives are the two all-reduces of the
allreduce backend, after attention and after the MoE; the allreduce dispatch
keeps tokens replicated across ranks, which is what layer 0's dense FFN needs
at TP8.

The decoder then takes the expert-parallel payload as one more named group
(kind `ep_payload`): the two collective groups' atomic counters and the
symmetric-heap pointer tables. The artifact holds the `ep_init` graph, and the
boot runs it once and binds the payload it returns
([expert parallelism](../expert-parallelism.md)), so the engine takes no `--ep`
flag. A DSpark export at EP8 declares the same group on its fused graph.

It is opt-in. Reach for it when the question is the expert-parallel layout
itself; for serving, the default measured ahead in every cell of an A/B
(8x B200, the frozen batch-64 workload, DSpark, ABBA across boots, two runs
per cell):

| Cell                     | TP8 (default) |       EP8 |
|--------------------------|--------------:|----------:|
| c1 TPOT p50              |       5.44 ms |   5.87 ms |
| c64 TPOT p50             |       22.9 ms |   25.5 ms |
| c64 output tok/s         |         2,524 |     2,229 |
| c1 TTFT p50              |         85 ms |    107 ms |
| c64 TTFT p50 (DSpark)    |      163.8 ms |  209.4 ms |
| KV pool per GPU (DSpark) |     54.64 GiB | 46.89 GiB |

The default's pool is larger because it holds no EP staging buffers. Two
differences are inherent to the layout. The default export's routed experts'
gate/up bundle stays in checkpoint order, so it runs the unfused grouped-matmul
chain with its separate SiLU: the fused SwiGLU kernel is selected only for the
quantized activations the EP dispatch produces. And the shared expert is
sharded like a dense TP MLP by default, so every rank pays for its own slice
instead of rank 0 paying for all of it.

## DSpark

The checkpoint ships its DSpark drafter as its own `mtp_dspark.*` block. Add
`--speculative-method dspark --num-speculative-tokens 3` to the export: MAX
fuses the target and the drafter into one `BlockDriver` graph,
`UnifiedDSparkMistralLarge4Module`, exported as the artifact's `spec_decoder`
graph. Its target half binds the target's weight rules under `target.` and its
drafter half the drafter's rules under `draft.`, both from the one checkpoint,
so no draft path is involved at export or at boot: the boot reads the drafter
from `--weights` when no `--spec-model-path` is given.

The drafter is three dense sliding-window MLA layers over a single 576-wide
latent (512 + 64 rope), in its own bf16 KV group after the target's four. It
samples its anchor slot, so its block of 3 proposes 3 drafts while the target
verifies 4 rows. Each block reads only the 2,048 positions that end at its
anchor, the window the checkpoint's `mtp.ragged_attention` declares, so the
artifact's draft cache is a replayed window of that size: a prefix hit needs
only the part of the window that ends at the prompt end
([sliding window](../kv-sliding-window.md)).

The fused graph samples itself, so the artifact records no separate sampler.
With `--enable-structured-output` its acceptance masks every block row with
the grammar bitmask, which also bounds the `lm_head` padding rows. A request
with a nonzero presence or frequency penalty, or a repetition penalty other than
`1`, is refused: the block driver has no penalty inputs.

Greedy output matches the base graph up to the base graph's own variation
across batch shapes.

## Batch size

Batch 64 at a 16,384-token prefill chunk is the envelope to export, for the
base graph and the DSpark one alike. At batch 32 a decode row waits for a
prefill wave to drain: at concurrency 64 on frozen sonnet prompts (ISL 1,024,
OSL 512) TTFT p50 measured 9.85 s. Admission is what moves, so the fix is the
exported `--max-batch-size`.

## Prefill order

`--scheduling-strategy` sets how queued prompts share a step's prefill budget:
`fcfs`, the default, or `sjf` with its `--prefill-head-share`.
[Scheduling](../scheduling.md#default-policy) describes both fills, and
[serving](../serving.md#runtime-flags) lists the flags. Keep the default for
this model: on multi-turn agentic traffic, `sjf` measured no throughput gain
over `fcfs`.

The A/B ran on the artifact boot, built from main at `84405c1301c`:

- Export: the [export](#export) recipe plus
  `--speculative-method dspark --num-speculative-tokens 3`.
- Serve: the [serve](#serve) recipe plus
  `--host-offload-max-gb 1000 --num-h2d-onload-lanes 8` and the strategy
  flag, behind the orchestrator command above.
- Workload: AgentX 256k
  (`utils/benchmarking/serving/workloads/inferencex-agentx-mvp-256k.yaml`,
  seed 42, the full 1,800 s window; see
  [AgentX traces](../sched-sim.md#agentx-traces)).
- Each window had its own boot and a confirmed prefix-cache reset. The c32
  boots ran `sjf`, `fcfs`, `fcfs`, `sjf`; c8 ran one boot per arm.

| Metric                           | c32 `fcfs`    | c32 `sjf`     | c8 `fcfs`     | c8 `sjf`      |
|----------------------------------|---------------|---------------|---------------|---------------|
| Output tokens per minute per GPU | 2,633         | 2,590         | 2,181         | 2,173         |
| TTFT p50 / p90                   | 64.7 / 92.9 s | 64.6 / 95.3 s | 0.46 / 3.11 s | 0.48 / 3.23 s |
| TPOT p50                         | 16.1 ms       | 16.5 ms       | 13.5 ms       | 13.6 ms       |
| Prefill steps                    | 1,282         | 1,272         | 835           | 830           |
| Prompts per prefill step         | 1.30          | 1.36          | 1.12          | 1.14          |
| Prefix-hit tokens, device / tier | 17.9 / 85.2 M | 26.1 / 77.2 M | 59.5 / 4.4 M  | 59.1 / 4.7 M  |

The c32 columns are the mean of two boots. The two `fcfs` boots measured
2,595 and 2,672 tokens per minute per GPU, a spread wider than the gap between
the arms. The c8 arms differ by 0.3%, from one boot each.

Prompts per prefill step is the mean of `max_batch_size{batch_type="prefill"}`:
most prefill steps hold one prompt, so the fill order has little to reorder.
At c32, with a KV pool of 47.7 GiB per GPU, decode steps averaged 7.2-7.5 rows
(`max_batch_size{batch_type="decode"}`), and each window logged 22,000-25,000
`claim_recycle` lines from `engine::kv_preempt`, each an admission that did not
fit and went back to the queue; c8 logged none. At c32 `sjf` served 46% more
prefix-hit tokens from the device and 9% fewer from the host tier
(`max_kv_prefix_hit_tokens_total` by `source`), and the share of prompt tokens
served from cache stayed at 0.90-0.93 in both arms.

The engine counters in the last three rows are scraped before and after each
whole run, so they include the warmup phase; throughput, TTFT and TPOT cover
the 1,800 s window only.

AgentX sets a 3 s TTFT SLA at p50. At c32 neither arm meets it. At c8 both
arms meet it, with TTFT p50 under 0.5 s (p90 is 3.1-3.2 s). Concurrency between
8 and 32 was not measured, so c8 is the highest measured throughput that meets
the SLA, not the highest possible.

## Graph capture

Decode is launch-bound: the EP8 arm's step enqueued about 2,609 kernels per
rank for ~15 ms of GPU time, so ~52 ms of the ~55 ms eager TPOT was host
enqueue. Capturing the decode graph removes that.

The warmup captures one graph per batch size 1..`--max-batch-size`, 64 graphs
at this envelope, because the sparse MLA decode kernel sizes its own split from
the top-k mask: every MLA dispatch record holds a constant `num_partitions`
(`PartitionPolicy::SelfSized`), so the graph key varies only on the row count.
Captured graphs added about 30 GiB per GPU at the 64-graph ladder, which the
KV pool sizing does not see: do not raise `--device-memory-utilization` with
capture on.

The decode graph must not move data between devices: an export that copies
replicated constants to every rank each step puts a cross-device stream wait
inside the captured region, which CUDA refuses with
`CUDA_ERROR_STREAM_CAPTURE_MERGE`. The engine then stops with an error naming
the CUDA failure and `--no-device-graph-capture` as the way to serve eager. The
graph builds those values on each device; this is a property of the export,
verified on GPU against each one.

## dKV

The store layout is the four groups above, one store block per leaf's
128-token page at `--kv-cache-format float8_e4m3fn`:

| Leaf                  |    Bytes/page | Bytes/token | dtype               |
|-----------------------|--------------:|------------:|---------------------|
| rope MLA latent       |     3,981,312 |      31,104 | `--kv-cache-format` |
| `NoPE` MLA latent     |       589,824 |       4,608 | `--kv-cache-format` |
| indexer keys          |       720,896 |       5,632 | FP8, pinned         |
| indexer scales        |        22,528 |         176 | `float32`, pinned   |
| **base page**         | **5,314,560** |  **41,520** |                     |
| DSpark drafter latent |       442,368 |       3,456 | bf16                |
| **spec page**         | **5,756,928** |  **44,976** |                     |

Every group is an MLA latent or a K-only companion of one, so all four (five)
are `replicated_across_tp` and the store keeps one copy of each leaf's page
however many ranks hold it. `dkv-sim`'s `mistral-large-4` profile carries the
speculation-off layout. See [dKV](../dkv.md) for the gates, the
store key and the data plane.

## Limits

- Text only: no engine serves images until MXSERV-1255. The artifact has no
  vision graph, because the Pixtral tower's image layout (a row-break resize)
  is not one of the closed set a `vision_preprocess` graph and Mach's
  `multimodal::ResizeStrategy` cover yet (`TODO(DISTINF-523)` in
  `max/python/max/_artifact/vision.py`), so the export leaves the tower out
  and warns.
- Greedy output is not reproducible across batch and chunk shapes, with or
  without DSpark: the DSA indexer's top-k emits its selection in arrival order
  and the sparse attention sums in that order. Held at one shape and one cache
  state it is reproducible run to run. A prefix-cache hit moves it too,
  whether the device or the dKV tier served it.
- Measured on eight B200s only, at TP8 attention with or without EP8 experts.
- A DSpark boot refuses a request with a nonzero presence or frequency
  penalty, or a repetition penalty other than `1`.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) —
  the boot and the flags it refuses.
- [KV cache](../kv-cache.md) — the four KV groups and the page geometry.
- [dKV](../dkv.md) — the external tier, its store key and its data plane.
- [Expert parallelism](../expert-parallelism.md) — the EP payload and the
  `ep_init` handshake.
- [Speculative decoding](../speculative-decoding.md) — the fused DSpark graph.
- [GPU memory](../gpu-memory.md) — the pool the device utilization sizes.
