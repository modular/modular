# DeepSeek-V4.1-Flash

DeepSeek's MXFP4 release `deepseek-ai/DeepSeek-V4.1-Flash-1017` and NVIDIA's
NVFP4 quantization of it, `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4`, serve from
their `max export` pipeline artifact, which production deploys
([Serve from the artifact](#serve-from-the-artifact)).

The model has 40 trunk layers with sliding-window attention plus a compressor
(ratio 2 or 1) and an indexer on most of them, mHC residual streams, a
384-expert top-6 MoE, and two Engram layers. The artifact also takes images
([Images](#images)).

## Serve from the artifact

Export the checkpoint on the GPUs that serve it, DP4 attention and EP4
experts on four B200s:

```sh
./bazelw run //max/python/max/_entrypoints:pipelines -- export \
  --model-path <checkpoint> --devices gpu:0,1,2,3 \
  --data-parallel-degree 4 --ep-size 4 \
  --prefer-module-v3 --enable-structured-output \
  --max-length 1048576 --kv-cache-page-size 128 \
  --max-batch-size 32 --max-batch-input-tokens 8224 \
  --speculative-method dspark --num-speculative-tokens 5 \
  --draft-proposal sampled \
  --output <dir>/model.m
```

and boot it with `engine-cli --model <dir>/model.m --model-id <checkpoint>
--weights-path <checkpoint> --spec-model-path <checkpoint>`. The artifact
records the devices, the DP/EP layout, the batch envelope (per replica), the
length, the page size, the fused `DSpark` graph at K = 5, the sampler, the
vision and `vision_preprocess` graphs and the overlap feed, and the boot
refuses the flags that would restate them (`--devices`, ...; see `HONORED` in
`max/mach/crates/engine-cli/src/artifact.rs`). `--model-id` only
labels the boot. `--max-batch-input-tokens` is the per-replica capacity; the
boot's prefill budget is that less a full batch of K + 1 verify tokens.

- The export turns on bounded decoder replay and the device-recorded Engram
  history unless `config.json`'s `text_config` names them, and builds the
  Engram token map itself.
- The boot pins the Engram tables, about 189 GiB (203 GB) per engine, as
  `static_init` static buffers on the NUMA nodes of the engine's GPUs, and
  refuses to start when the host or the container's memory limit lacks room
  for them
  ([NUMA placement](../gpu-memory.md#numa-placement-of-pinned-host-memory)).
  A cold boot takes tens of minutes before the pool is sized.
- Prefix caching is on: the window leaf is request-private, and a hit
  rebuilds the request's own window ([prefix caching](#prefix-caching)). The
  host and disk tier, dKV, and the P/D roles (`--disagg-role export` with
  `--scheduling-strategy sjf`, `import` with `--disagg-import-reuse`) all
  serve. An export leg passes `--no-device-graph-capture`: the artifact boot
  captures unless told.
- `--enable-in-flight-batching` serves mixed verify steps with `DSpark` at
  TP4, DP4/EP4 and DP8/EP8 and with DFly2 at TP4, and under overlap the boot
  overlaps them with the artifact's mixed-step feed; no flag names a helper.
  A tensor-parallel artifact whose `engine_config` records
  `verify_takes_prefill_rows: false` predates mixed verify at TP, and the
  engine refuses the flag on it: re-export it.
- `--device-graph-capture` captures decode steps.
- DP8: export with `--devices gpu:0,...,7 --data-parallel-degree 8 --ep-size
  8` and the same per-replica batch. Each replica drafts and verifies on its
  own device ([DSpark sampling and grammar](#dspark-sampling-and-grammar)).
- `--no-enable-dp-cross-replica-prefix-copy`: with the copy on, a follow-up
  turn often lands on a replica without its history.
- `--dp-prefill-max-hold-us 700000` (1600000 in the aggregated MSN recipe):
  turns on the [DP prefill hold](../scheduling.md#data-parallel-prefill-hold),
  off by default. The hold lines prompts up across the replicas. Under EP
  every MoE all-to-all waits for the replica with the most prefill, and mixed
  verify steps often carried a chunk on one or two replicas only. It trades
  TTFT for throughput.
- An adaptive ladder export adds `--num-speculative-tokens 1,3,5`,
  `--adaptive-speculative-min-batch-size 2` and `--per-row-verify`; the
  artifact records `adaptive_verify_widths` and
  `adaptive_verify_min_batch_size`, and the controller chooses among those
  widths by measured decode throughput
  ([per-row verify](../speculative-decoding.md#per-row-verify)). The
  export also needs the `decoder_replay: false` overlay, because it
  refuses `--per-row-verify` over decoder replay; the DFly2 drafter's
  per-row export takes no min-batch floor, as [its section](#dfly2-drafter)
  says.

The smoke rows `deepseek-ai/DeepSeek-V4.1-Flash-1017`,
`nvidia/DeepSeek-V4.1-Flash-1017-NVFP4`, `__dep8` and `__artifact_vision`
(`max/tests/integration/accuracy/smoke_tests/internal/mach_variants.py`) and
the disaggregated row `mach-deepseek-v41-flash-dep4-1p1d`
(`.github/workflows/diSmokeTest.yaml`) boot this artifact.

## State and KV

Six groups in two allocation classes. Every group pins its dtype, so
`--kv-cache-dtype` does not touch them.

| Group       | Class | Layers | Head dim | Tokens per slot | Window | Dtype |
|-------------|------:|-------:|---------:|----------------:|-------:|-------|
| `swa`       |     1 |     43 |      512 |               1 |    128 | bf16  |
| `c2a`       |     0 |      3 |      512 |               2 |      - | bf16  |
| `c2a_state` |     1 |      3 |      512 |               1 |      8 | fp32  |
| `idx_c2a`   |     0 |      3 |      128 |               2 |      - | bf16  |
| `c1a`       |     0 |      1 |      512 |               1 |      - | bf16  |
| `idx_c1a`   |     0 |      1 |      128 |               1 |      - | bf16  |

`swa` spans the 40 trunk layers plus the checkpoint's three draft-stage
windows, which the non-speculative export allocates but never runs. A page of
the full model costs 7,618,560 bytes per device at every TP: each leaf holds
one replicated latent vector per token, and only the Q heads shard. See
[KV cache](../kv-cache.md) for the per-group slot arithmetic and the boot-time
shape check.

## Prefix caching

Prefix caching is on by default. The `swa` group is request-private and the
compressor state is a scratch ring, so neither is shared. A hit of depth `D`
restarts the request at `D - min(128, D)` with `swa_begin` there and
`global_write_floor = D`; the compressed leaves below `D` stay shared and are
not rewritten. Cold rows and decode rows carry zero bounds. A hit within the
window recomputes the whole prefix, still without rewriting shared pages.

## Images

The artifact takes images, under `DSpark`. It carries the vision encoder and
a `deepseek_v41_vision_preprocess` graph that readies one image from its RGBA
pixels and padded size; the boot runs it per image and packs the encoder's
inputs as the graph declares. The profile and the encoder are in
[Multimodal serving](../multimodal.md).

- Only the fused `DSpark` graph takes the image rows: one `image_embeddings`
  input and then one `image_token_indices` input per device. Under DP4 the
  encoder runs on device 0, and every device takes the same rows and indices.
  The indices address the whole step's tokens, all replicas in order, because
  the graph merges the rows before the data-parallel split.
- Under fixed-width mixed verify, a mixed step with an image prompt row
  verifies its decode rows' drafts, and staging moves the image indices past
  the drafts of the rows ahead. A per-row (adaptive) verify graph picks each
  row's draft count on the device, so there an image prompt row keeps the
  step a context step (`mixed_vision`). Mixed steps with an image prompt row
  were tested only at DP4; at TP4 the scheduler does not hold them back, and
  that path has no image run.
- The feed sets `image_token_mask` at the image rows, so the router selects
  their experts with `gate.bias_vl`. The Engram dead flags come from the
  image positions.
- The `__artifact_vision` smoke row serves chartqa and gsm8k on four B200s.
  An image in a `tool` turn gets a 400 (CLIN-2264).

## DSpark sampling and grammar

The default export (no `--use-greedy-acceptance`) records stochastic
acceptance in the artifact, and with `--enable-structured-output` the
artifact's sampler takes grammar bitmasks. The boot then serves sampled
requests (`temperature > 0`, top-k, top-p, per-request seeds), structured
output and tool calls, beside greedy rows.

A request that sets no sampling gets the engine's default: each of
`--temperature`, `--top-k` and `--top-p` given to `engine-cli`, else the
artifact's `sampling_defaults`, which the export resolves as MAX Serve does
(the export's own `--temperature` and `--top-k`, then the checkpoint's
`generation_config.json`). This model loops under greedy decoding, so a
deployment that serves client traffic passes `--temperature 1.0 --top-k
129280` to the engine: 129280 is the vocabulary, so it covers every token
and truncates nothing, the value an unlimited `top_k` resolves to
(`max/kernels/src/nn/topk.mojo:2948`).

`--draft-proposal sampled` exports sampled drafts and carries each row's prior
proposal distributions into verification. See
[sampled draft proposals](../speculative-decoding.md#sampled-draft-proposals).

On a DEP4 export, each replica drafts and verifies its own rows on its own
device. With `--draft-proposal sampled`, each row's proposal distribution
stays on its replica's device too, and the graph takes and returns one
distribution tensor per replica. The engine reads the layout off the graph's
inputs; there is no engine flag.

The LM head stays split by vocabulary. One all-to-all hands each replica only
its own rows of the logits, for the verify and for the draft head.

Under [disaggregation](../disaggregation.md), only the decode (import) engine
proposes drafts, so only its export needs `--draft-proposal sampled`. The
hand-off's compatibility digest leaves out the spec config, so an argmax
export on the prefill (export) engine pairs with a sampled decode export.
Exporting both legs with `--draft-proposal sampled` keeps their flags the same
apart from batch shape.

Penalties are refused: a block drafter proposes several tokens a step, so MAX
applies none either.

## DFly2 drafter

The DFly2 block drafter serves beside the checkpoint's own `DSpark` drafter
as a second speculative method: a three-layer MoE drafter
(`AngelSlim/DS-V4.1-Flash-DFly2-B6`, revision `d08e55a6897b`) with BF16
dense leaves and MXFP4 routed experts, one draft layer per paired target
layer (28, 32 and 36). Each draft layer reads the KV its paired layer has
already cached and the positions that layer's indexer has already selected,
so the drafter keeps no cache of its own and runs no indexer: it adds
weights but no pool. A draft row reads up to 512 indexer positions plus the
128-token near window, with the block's own rows stored in that window: 640
keys per step at any context length. It drafts a block of 6, so K = 5.
The drafter ships in its own checkpoint, so the export names it under
`draft_model` and the serve names its snapshot under `--spec-model-path`.
The NVFP4 lanes serve the NVFP4 checkpoint and the FP8 lane serves
`deepseek-ai/DeepSeek-V4.1-Flash-1017`; every lane serves text only, as
below. The route serves TP2, TP4,
DP4/EP4 and DP8/EP8, and refuses TP8.

The lane configs share their sizing: a max length of 1048576, a memory
utilization of 0.9, a prefill budget of 8192 tokens and prefix caching
off. Each checkpoint's config carries a vision tower, but the V4.1
vision path has no `vision_preprocess` graph, so an artifact export that
builds the vision graph is refused; each lane caps images at zero to
drop it and serve text only.

- DP4/EP4, the production fit: data parallel across the four GPUs with
  expert-parallel MoE, chunked prefill on and device graph capture on.
  The NVFP4 lane batches 16 rows per replica; the FP8 lane batches 24,
  the production recipe's per-replica batch.
- TP4: tensor parallel, no expert parallelism, without the DP4 lane's
  chunked prefill and capture settings.

Export the NVFP4 DP4/EP4 lane:

```yaml
# dsv41-flash-nvfp4-dfly-dep4.yaml: DP4 attention, EP4 experts, 4x B200.
model:
  model_path: nvidia/DeepSeek-V4.1-Flash-NVFP4
  device_specs: [0, 1, 2, 3]
  data_parallel_degree: 4
  max_length: 1048576
  quantization_encoding: float4_e2m1fnx2
  vision_config_overrides:
    max_images_per_request: 0
  kv_cache:
    device_memory_utilization: 0.9
    enable_prefix_caching: false

draft_model:
  model_path: AngelSlim/DS-V4.1-Flash-DFly2-B6
  device_specs: [0, 1, 2, 3]
  trust_remote_code: true
  quantization_encoding: bfloat16

runtime:
  prefer_module_v3: true
  ep_size: 4
  max_batch_size: 16
  max_batch_input_tokens: 8192
  vision_cache_utilization: 0
  enable_chunked_prefill: true
  device_graph_capture: true

speculative:
  speculative_method: dfly
  num_speculative_tokens: 5
```

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- \
  export --config-file $PWD/dsv41-flash-nvfp4-dfly-dep4.yaml \
  --output $PWD/dsv41-flash-nvfp4-dfly-dep4.m
```

The FP8 lane serves `deepseek-ai/DeepSeek-V4.1-Flash-1017` at revision
`1bae0e10`, the nightly CI weights, with `quantization_encoding:
float8_e4m3fn` and the production recipe's page size and batch:

```yaml
# dsv41-flash-1017-dfly-dep4.yaml: DP4 attention, EP4 experts, 4x B200.
model:
  model_path: deepseek-ai/DeepSeek-V4.1-Flash-1017
  huggingface_model_revision: 1bae0e1088993b9b82de08f59de5be5a34e42170
  device_specs: [0, 1, 2, 3]
  data_parallel_degree: 4
  max_length: 1048576
  quantization_encoding: float8_e4m3fn
  vision_config_overrides:
    max_images_per_request: 0
  kv_cache:
    device_memory_utilization: 0.9
    enable_prefix_caching: false
    kv_cache_page_size: 128

draft_model:
  model_path: AngelSlim/DS-V4.1-Flash-DFly2-B6
  device_specs: [0, 1, 2, 3]
  trust_remote_code: true
  quantization_encoding: bfloat16

runtime:
  prefer_module_v3: true
  ep_size: 4
  max_batch_size: 24
  max_batch_input_tokens: 8192
  enable_chunked_prefill: true
  device_graph_capture: true
  vision_cache_utilization: 0

speculative:
  speculative_method: dfly
  num_speculative_tokens: 5
```

Export it with the same `pipelines export` line, naming this yaml and its
output, and serve it with the same line as the NVFP4 lane, naming the
`deepseek-ai/DeepSeek-V4.1-Flash-1017-dep4` model id, the 1017 snapshot
under `--weights` and this artifact under `--model`. The NVFP4
quantization of the 1017 release (`nvidia/DeepSeek-V4.1-Flash-1017-NVFP4`)
does not compile at DP4/EP4 today: the graph compiler reaches its
canonicalize-chain-sequences iteration cap on the base tree as well, so
this is not a DFly2 finding.

The TP4 lane takes either DP4/EP4 yaml, sets `data_parallel_degree: 1`,
drops `ep_size` and the `enable_chunked_prefill` and
`device_graph_capture` lines, and keeps the rest. The export compiles one
fused `spec_decoder` graph in place of the `decoder`, as the `DSpark`
export's does. Serve the DP4/EP4 lane with the drafter's snapshot beside
the target's:

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id nvidia/DeepSeek-V4.1-Flash-NVFP4 \
  --weights <nvidia/DeepSeek-V4.1-Flash-NVFP4 snapshot> \
  --model $PWD/dsv41-flash-nvfp4-dfly-dep4.m \
  --spec-model-path <AngelSlim/DS-V4.1-Flash-DFly2-B6 snapshot> \
  --device-memory-utilization 0.9 --enable-chunked-prefill \
  --address 0.0.0.0:50051
```

The engine logs `engine-cli: serving the pipeline artifact through
engine-executor`. It reads the devices, the expert-parallel size, the batch
and length bounds and the speculative method from the artifact, and runs
`ep_init` before it sizes the KV pool. The export records prefix caching
off, so the engine serves it off with no flag. The TP4 lane serves the same
line with the TP4 artifact. The drafter rides the same devices as the
target, and its rows name the target's own cache, so the engine sizes no
pool for it.

### Per-row verify

The DFly2 export takes `--per-row-verify` beside
`--num-speculative-tokens 1,3,5`, and its `text_config` needs a
`decoder_replay: false` overlay: the export refuses `--per-row-verify` over
decoder replay. Add no `--adaptive-speculative-min-batch-size` floor; the
DFly2 export was measured without one. The graph scores each drafted slot
from the target's own head logits, head-free, because the drafter carries
no `lm_head`; the artifact records `adaptive_verify_widths`, and the
controller chooses among those widths by measured decode throughput
([per-row verify](../speculative-decoding.md#per-row-verify)).

## Limits

- The 1017 checkpoint does not export on two B200s (measured 2026-11-25).
  DP2 + EP2 fails to compile: the EP dispatch kernel gives each local expert
  one SM, and 384 experts over two ranks leave 192, past the 147
  communication SMs of a B200 (the `n_local_experts` constraint in
  `ep_comm.mojo`). TP2 runs out of device memory while the export uploads
  weights: with the fused `DSpark` drafter at a 97% memory-manager budget,
  and without it at 100%. Serve it on four GPUs.

## Related docs

- [KV cache](../kv-cache.md) — per-group slot arithmetic and the boot-time
  shape check.
- [Multimodal serving](../multimodal.md) — the vision MEF and the image rows.
- [Speculative decoding](../speculative-decoding.md) — the DSpark fused graph
  and sampled proposals.
- [Scheduling](../scheduling.md) — the data-parallel prefill pairing gate.
- [Prefill/decode disaggregation](../disaggregation.md) — the export and
  import legs.
