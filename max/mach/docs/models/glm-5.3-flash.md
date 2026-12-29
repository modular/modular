# GLM-5.3-Flash

Mach serves `zai-org/GLM-5.3-Flash` (blockwise FP8) from its `max export`
pipeline artifact, through `engine-executor`: TPN attention and EPN experts at
DP1, with the checkpoint's MTP layer or a [DFly2 drafter](#dfly2-drafter) as
its draft, or without one; text, images and video. Mach is the only engine
that serves the model: the target architecture is Mach-only, so `max serve`
refuses it with any draft, the DFly2 drafter included, and `max export`
builds it.
[Pipeline-stage prefill](#pipeline-stages-for-disaggregated-prefill) serves
its stages from a staged `max export` artifact too.

## Architecture

45 layers under a four-stream mHC residual: 34 KDA (linear attention) layers
and 11 DSA sparse-MLA layers (3, 7, …, 43). The first three MLPs are dense, the
rest are MoE layers of 288 routed experts and one shared expert. Layer 45 is
the MTP layer.

With dKV, a hit past the device's own rungs needs `--dkv-recurrent-state` and a
dKV that pages the tenant. One rung is about 76 MB per device at TP2 and 38 MB
at TP4, so about 153 MB of dKV per replica at either, against about 0.86 MB
for an FP8-latent KV page, which dKV stores once. With MTP on, no decode or
terminal rung publishes, so dKV gets only prompt rungs and a next turn
recomputes the previous reply; the two-turn gain needs non-speculative
decode. See [dKV](../dkv.md#windowed-and-recurrent-leaves).

## Export

Write the deployment as a pipeline config and export it:

```yaml
# flash-tp4.yaml
model:
  model_path: zai-org/GLM-5.3-Flash
  device_specs: [0, 1, 2, 3]
  max_length: 16384
  quantization_encoding: float8_e4m3fn
runtime:
  prefer_module_v3: true
  ep_size: 4
  max_batch_input_tokens: 8192
  max_batch_size: 32
sampling:
  enable_structured_output: true
```

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- \
  export --config-file $PWD/flash-tp4.yaml --output $PWD/flash-tp4.m
```

For MTP, add a `speculative` section with `speculative_method: mtp` and
`num_speculative_tokens` (3 or 5, as the lanes below). The draft is the
checkpoint's own MTP layer, and the export compiles one fused `spec_decoder`
graph in place of the `decoder`. For an [FP8 latent cache](#fp8-latent-cache),
add `kv_cache: {kv_cache_format: float8_e4m3fn}` under `model`.

The artifact records every graph the engine runs, with their named input and
output trees:

| Graph                     | What it does                                                        |
|---------------------------|---------------------------------------------------------------------|
| `decoder`                 | The forward, or `spec_decoder` for MTP                              |
| `sampler`                 | Token sampling, and `sampler_bitmask` for structured output         |
| `ep_init`                 | Initializes the expert-parallel exchange, once, before the pool     |
| `vision`                  | The vision tower                                                    |
| `vision_preprocess`       | One image's bytes to the tower's patch rows, positions and segments |
| `vision_preprocess_video` | One temporal patch of a clip to the tower's inputs                  |

It also records the KV cache layout (the MLA latent, the indexer keys and
their scales over the 11 sparse-MLA layers, and the KDA conv, KDA state and
indexer tail ring as recurrent state), the tokenizer, the FormatSpec
document, the media layout (`vision_config.json`) and the rules that load the
checkpoint's weights.
`.agents/skills/model-migration/scripts/artifact_route.py` prints
`route: engine-executor` for every lane below.

## Serve

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id zai-org/GLM-5.3-Flash --weights <zai-org/GLM-5.3-Flash snapshot> \
  --model $PWD/flash-tp4.m --device-memory-utilization 0.80 \
  --enable-chunked-prefill --address 0.0.0.0:50051
```

The engine logs `engine-cli: serving the pipeline artifact through
engine-executor`. It reads the devices, the expert-parallel size, the batch
and length bounds and the speculative method from the artifact. It runs
`ep_init` before it sizes the KV pool.

With `--enable-in-flight-batching`, the MTP verify takes prefill rows at
every B200 layout: the split KDA prefill runs them at 16 and 8 heads (TP4 and
TP8), and the fused kernel at 32 and 64 heads (TP2 and DP). An MI355X (gfx950)
replica takes them through the gfx950 chunk pipeline. This was run on two
MI355X GPUs at TP2/EP2 (32 heads a device) with the FP8 checkpoint and its MTP
layer at K = 5; the 64-head layout is graph-checked only. On that setup the
flag's mixed warmup claims 0.9 GB more a device at boot, and the KV pool is
one huge page smaller.

The artifact records that the architecture captures its decode and each
sparse MLA cache's form. A sparse MLA cache over a BF16 latent, or an FP8
latent of plain or scaled form, sizes its own split from the top-k stride, so
its records key on the batch size alone and the expert-parallel decode and
verify steps capture into device graphs at every batch size.

## Lanes

Measured on 8xB200 at this branch, each export served through the Rust
orchestrator with `--format-spec glm5_3`:

| Lane                       | Context, batch | `--device-memory-utilization` | KV pool per device       |
|----------------------------|----------------|-------------------------------|--------------------------|
| TP4/EP4                    | 16384, 32      | 0.80                          | 46.2 GiB, 13 huge pages  |
| TP4/EP4, MTP K=5, FP8 KV   | 393216, 32     | 0.80                          | 46.5 GiB, 50 huge pages  |
| TP8/EP8                    | 131072, 32     | 0.62                          | 56.4 GiB, 33 huge pages  |
| TP8/EP8, MTP K=3           | 131072, 32     | 0.62                          | 55.0 GiB, 121 huge pages |

The engine sizes each pool from its measured warmups: an eager peak of about
7 GiB per device on the TP4/EP4 MTP lane, plus a 1 GiB margin. The fast
llm-fuzz tier passes 165 to 167 of 169 cases on every lane. On the TP4/EP4 MTP
lane, the sequential greedy text probes, with thinking on and off and with a
response format (orchestrator `--response-format-schema-hint=false`), reply
as MAX's ModuleV3 pipeline does at the same config, two image checks answer
correctly, and the MTP layer accepts an average of 1.95 tokens per verify step
(`avg_accepted_len`) under the fuzz load. On TP4/EP4,
greedy replies to the five B-frame-free clips in
`vision-preprocess/testdata/glm5_next` match MAX's token for token, with
thinking on and off. Two x264 clips with B-frames lay out to MAX's prompt
length but decode with OpenH264, so their replies drift, as for every family
([Vision video](../vision-video.md#video)).

Under overlap a prompt launches behind the verify step in flight as it
arrives. At concurrency 8 to 24 this model's prompts rarely fill the 8k
prefill budget, so the artifact boot's earlier two-construct hold on prompts
that could not fill a step, meant to share one context step among them, cost
each prompt two 20 ms decode steps of TTFT for no throughput: the median TTFT
ran 206 to 251 ms with the hold against 168 to 199 ms without it, at the same
throughput, and 156 to 163 ms without overlap, where the prefill step does not
wait for the decode step already on the GPU.

## Eight B200 GPUs at the full context

TP8 attention and EP8 experts on eight B200 GPUs take the checkpoint's full
1048576-token context at batch 64, FP8 with MTP at K = 5 and an
[FP8 latent cache](#fp8-latent-cache):

```yaml
# flash-tp8-1m.yaml
model:
  model_path: zai-org/GLM-5.3-Flash
  device_specs: [0, 1, 2, 3, 4, 5, 6, 7]
  max_length: 1048576
  quantization_encoding: float8_e4m3fn
  kv_cache:
    kv_cache_format: float8_e4m3fn
runtime:
  prefer_module_v3: true
  ep_size: 8
  ep_use_allreduce: true
  max_batch_input_tokens: 8192
  max_batch_size: 64
speculative:
  speculative_method: mtp
  num_speculative_tokens: 5
sampling:
  enable_structured_output: true
```

Export it as [above](#export) and serve it as [above](#serve) with
`--device-memory-utilization 0.80`.

## DFly2 drafter

The DFly2 block drafter replaces the checkpoint's MTP layer as the drafter:
a three-layer BF16 drafter (`AngelSlim/GLM-5.3-Flash-DFly2-B6`) that reads
and writes the target's own MLA cache and taps the paired sparse layers'
top-k selections, so it adds weights but no pool. It drafts a block of 6,
so K = 5. The drafter ships in its own checkpoint, so the export names it
under `draft_model` and the serve names its snapshot under
`--spec-model-path`. Mach serves the pairing with prefix caching on. It
keeps its own KDA state checkpoints and publishes none at a speculative row's
depth, so a step's accepted drafts never leave one mid-page (see
[recurrent state](../recurrent-state.md#rungs-checkpoints-as-cached-pages)).
MAX Serve, whose checkpoints sit only at page boundaries, turns it off.

Measured on 4x B200 at TP4 attention and EP4 experts, serving the FP8
`zai-org/GLM-5.3-Flash` artifact with device graph capture on: on
aa-agentic-10k at concurrency 8, five draft tokens, temperature 0, the drafter
accepts 53.3% of its drafts. That is neither lane config below, so the FP8
2x MI355X and the NVFP4 4x B200 configs were not run.

Two lane configs, one per checkpoint:

```yaml
# flash-dfly-fp8-2xmi355.yaml: TP2 attention, EP2 experts, 2x MI355X.
model:
  model_path: zai-org/GLM-5.3-Flash
  device_specs: [0, 1]
  data_parallel_degree: 1
  max_length: 16384
  quantization_encoding: float8_e4m3fn
  kv_cache:
    device_memory_utilization: 0.82

draft_model:
  model_path: AngelSlim/GLM-5.3-Flash-DFly2-B6
  device_specs: [0, 1]
  trust_remote_code: true
  quantization_encoding: bfloat16

runtime:
  prefer_module_v3: true
  ep_size: 2
  max_batch_input_tokens: 8192

speculative:
  speculative_method: dfly
  num_speculative_tokens: 5

sampling:
  enable_structured_output: true
```

```yaml
# flash-dfly-nvfp4-4xb200.yaml: the NVFP4 checkpoint, TP4 attention, EP4
# experts, 4x B200. The NVFP4 weights are smaller than the FP8 checkpoint's,
# so the memory utilization runs higher than the FP8 lane's 0.82.
model:
  model_path: nvidia/GLM-5.3-Flash-NVFP4
  device_specs: [0, 1, 2, 3]
  data_parallel_degree: 1
  max_length: 16384
  quantization_encoding: float4_e2m1fnx2
  kv_cache:
    kv_cache_format: float8_e4m3fn
    device_memory_utilization: 0.9

draft_model:
  model_path: AngelSlim/GLM-5.3-Flash-DFly2-B6
  device_specs: [0, 1, 2, 3]
  trust_remote_code: true
  quantization_encoding: bfloat16

runtime:
  prefer_module_v3: true
  ep_size: 4
  max_batch_input_tokens: 8192
  max_batch_size: 8

speculative:
  speculative_method: dfly
  num_speculative_tokens: 5

sampling:
  enable_structured_output: true
```

Export either as [above](#export):

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- \
  export --config-file $PWD/flash-dfly-fp8-2xmi355.yaml \
  --output $PWD/flash-dfly-fp8-2xmi355.m
```

The export compiles one fused `spec_decoder` graph in place of the
`decoder`, as MTP's does. Serve it as [above](#serve), with the drafter's
snapshot beside the target's:

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id zai-org/GLM-5.3-Flash --weights <zai-org/GLM-5.3-Flash snapshot> \
  --model $PWD/flash-dfly-fp8-2xmi355.m \
  --spec-model-path <AngelSlim/GLM-5.3-Flash-DFly2-B6 snapshot> \
  --device-memory-utilization 0.82 --enable-chunked-prefill \
  --address 0.0.0.0:50051
```

The drafter rides the same devices as the target, and its rows name the
target's own cache, so the engine sizes no pool for it.

A per-row verify export adds `--per-row-verify --num-speculative-tokens 1,3,5`.
The graph scores each of a row's K = 5 drafts head-free, the top-token
log-odds of the target's `lm_head` over the drafter's normed hidden states, and
verifies, per row, a prefix of them picked on the device from the scores the
previous step wrote back. The export sets no adaptive minimum batch size; where
a lane states no max batch, export at the benchmark concurrency. See
[per-row verify](../speculative-decoding.md#per-row-verify).

## Images and video

The artifact's `vision_preprocess` graph readies an image on the host, as
MAX's processor does: the token-budget `smart_resize` (sides aligned to 28,
16 to 8000 tokens per image), Pillow's uint8 bicubic to the content size, a
zero pad to the aligned canvas, CLIP mean and std, and the patchify with the
still replicated to two frames. It matches MAX's processor bit for bit. The
`vision` graph encodes the rows, and each device takes the same rows in the
decoder. The decoder is `NoPE`, so images need no position input. With MTP,
an image's rows ride the fused graph's context step, or a mixed step that
verifies the decode rows' drafts beside them.

A clip is one engine item per temporal patch. The engine samples its frames
at 2 fps and sizes its canvas from the container header, as MAX's video
processor does, and the `vision_preprocess_video` graph readies each patch's
two frames at the clip's content size and canvas, bit for bit as MAX's
processor does. `vision_config.json` names `<|begin_of_video|>` and
`<|end_of_video|>` as the clip's markers, by which the engine tells a frame's
`<|image|>` run from an image's
([Vision video](../vision-video.md#glm-53-flash-clips)).

## Video at the checkpoint's token budget

The checkpoint budgets a clip at 240,000 decoder tokens, sampled at 2 fps
(`video_processor` in `processor_config.json`). The orchestrator lays a clip
out under that budget whatever `video_url.fps` or `video_url.max_frames` a
request carries. Lecture-length clips, such as MMMU-Video's, come to 58,000 to
247,000 tokens, so a 16384-token export refuses nearly all of them with
`input length ... leaves no generation position`. Serving them takes an export
at `max_length: 393216`, the four B200 context. The smoke key
`zai-org/GLM-5.3-Flash__mtp_vision_tpep_4xmi355` exports that length with MTP
at K = 5 on four MI355X GPUs for the accuracy evals that need images and
video.

## FP8 latent cache

The MLA latent can be stored as unit-scale FP8, which halves it from 1152 to
576 bytes per token. FP8 adds no scales group: MAX's sparse MLA op reads the
FP8 latent with the checkpoint's BF16 `kv_b_proj`, staging the absorbed query
in FP8. The indexer keys, their scales and the recurrent state keep their
dtypes. The export records the latent's dtype in the artifact's KV cache
layout, so the engine takes no flag for it.

## NVFP4 checkpoint

`nvidia/GLM-5.3-Flash-NVFP4` exports with the same graphs, caches and inputs
as the FP8 checkpoint: set `model_path: nvidia/GLM-5.3-Flash-NVFP4` and
`quantization_encoding: float4_e2m1fnx2` in the pipeline config. Only the
dense MLPs and the routed experts are NVFP4 (W4A4: E2M1 weights, an E4M3 scale
per 16, a float32 per-tensor scale and a static float32 input scale). The
attention, the indexer, the shared experts and the whole MTP layer are BF16.
MAX reads which modules are NVFP4 off the `weight_scale_2` tensors, not the
`ignore` globs.

The target's experts dispatch NVFP4 tokens and the MTP layer's BF16 ones,
over one exchange that the MTP layer sizes for BF16. GLM's SwiGLU clamp keeps
the experts on the chained NVFP4 path (grouped matmul, then
`ep.fused_silu.nvfp4` with the limit); the fused SwiGLU kernel takes no clamp.
The checkpoint was calibrated with an FP8 KV cache at unit scale, so export it
with the [FP8 latent cache](#fp8-latent-cache).

On 4xB200, the TP4/EP4 MTP lane's config with these two changes exports
(`max_length: 393216`, `ep_use_allreduce: true`, `num_speculative_tokens: 5`,
`kv_cache_format: float8_e4m3fn`) and routes to `engine-executor`. Serve it as
[above](#serve) with `--model-id nvidia/GLM-5.3-Flash-NVFP4`, the NVFP4
snapshot as `--weights` and `--max-new-tokens 393216`. At
`--device-memory-utilization 0.80` the KV pool is 66 GiB per device (72 huge
pages), and the engine captures 32 spec-decode graphs at boot.

## Pipeline stages for disaggregated prefill

`max export --pipeline-parallel-partition` cuts the NVFP4 checkpoint into one
artifact of TP1 stages that prefill as a pipeline and hand each request's KV and
KDA state to a decoder
([pipeline parallelism](../pipeline-parallelism.md#glm-53-flash-stages)).
`engine-cli --model` naming the staged artifact serves it. The cut carries the
`hc_mult` residual streams, flattened; every stage holds all six leaves at the
widest stage's slots, and the self-drafting last stage runs the fused MTP graph
without the expert-parallel tail, so the MTP layer's slot is written over the
prompt. The stages pair with a DP8/EP8 MTP decoder of the same checkpoint, a
`.m` artifact, under `--disagg-pipeline-artifact`: the recipe is
`max_private/glm5_3/recipes/glm53flash-nvfp4-pp8-dp8-mach-di.yaml`. With
`--disagg-import-reuse` a decoder keeps the MLA and indexer pages it already
holds for a conversation's prefix and reads only the rest; the three KDA rows
always travel whole, so the reused prefix need not end on a rung (see
[disaggregation](../internal/disaggregation.md#which-pages-move)).

The first stage serves images with the artifact's own vision graphs, and the
coordinator prepares them with its preprocessing graphs and
`vision_config.json`. With `--disagg-export`, the export then advertises
media, so image requests split to the decoder too.

Known limits of the stages: a stage runs its MoE layers on one device
through the tensor-parallel MoE path, which is slower than the
expert-parallel kernels until a local-experts path lands for this family;
and the SM100 split KDA prefill kernel covers 16 and 8 heads (TP4 and TP8)
only, so a stage's 64 heads take the fused kernel.

## Limits

- **Encoder pulls.** An artifact's images are encoded in the engine; the
  standalone encoder does not serve them.
- Greedy output past about 5K tokens differs run to run on this model with or
  without prefix caching. Below that, a warm request reproduces the cold one
  token for token when both prefill in the same chunks; a different chunk cut
  changes the numerics, not the state a rung restores.

## Related docs

- [Recurrent state](../recurrent-state.md) — the KDA pools, their rungs and
  the exact-end tail.
- [KV cache](../kv-cache.md) — the latent, indexer and recurrent leaves.
- [Speculative decoding](../speculative-decoding.md) — the MTP layer, its
  rollback and its capture.
- [Multimodal serving](../multimodal.md) — the vision tower and the video
  token budget.
