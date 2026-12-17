# Muse Spark

Mach serves `meta-models/Muse-Spark-Open-816B-A42B-NVFP4` from a `max
export` pipeline artifact of MAX's
`MuseSparkForConditionalGeneration_ModuleV3` architecture, through
`engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)),
on [eight B200s](#eight-b200s). It has no model registry entry: the
artifact records every model fact the engine needs, including the vision
graph, its image preprocessing graph and the image layout. The export
needs `--prefer-module-v3`.

The model is a 62-layer MoE: every layer a 256-expert top-8 `MoE` with no
shared expert, the experts NVFP4 on layers 1 to 60 and BF16 on layers 0
and 61, everything else BF16. Attention is gated grouped-query attention
with 128 query heads and 16 KV heads of 64. Full-attention layers sit at
every layer `i` with `(61 - i) % 4 == 0` and use no RoPE; the others use
a 2048-token sliding window.

## State and KV

Two groups, windowed first, as the artifact's `kv_cache` section records
them, both BF16 with page size 128:

| Group | Layers | KV heads | Head dim | Window         |
|-------|--------|----------|----------|----------------|
| 0     | 46     | 16       | 64       | 2048           |
| 1     | 16     | 16       | 64       | full attention |

The artifact records the layout, and the MHA cache record carries the
query head count, which keys the depth-64 dense split in the capture key.

## Weights

The checkpoint stacks each layer's experts: `experts.gate_up_proj` holds
gate rows then up rows for all 256 experts, and the NVFP4 layers carry
`_weight_scale`, `_weight_scale_2` and `_input_scale` stacks beside it.
The rules only rename, relabel and drop:

- They drop the audio tower (`Ignore ^model.audio_tower.`), which no
  served path reads.
- They strip `model.`, so the language tower stays under
  `decoder.language_model.` and the vision tensors under `vision.`
  (without `model.`, the position table without `.weight`), as MAX's
  `muse_glimmer_weight_rules` does.
- They rename the router to `mlp.gate.gate_score.weight` and move the
  shared `post_expert_norm` up to the MoE.
- On the NVFP4 layers the quantization config names, each packed
  `gate_up_proj` / `down_proj` stack stays packed and gains a `.weight`
  leaf, and its `_weight_scale_2`, `_weight_scale`, `_input_scale`
  suffixes become `.weight_scale_2`, `.weight_scale`, `.input_scale`
  leaves.

Every rule borrows a contiguous range of the mmap, so the load allocates
nothing.

## Export

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 \
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path meta-models/Muse-Spark-Open-816B-A42B-NVFP4 \
  --devices gpu:0,1,2,3,4,5,6,7 --prefer-module-v3 \
  --quantization-encoding float4_e2m1fnx2 --ep-size 8 \
  --max-batch-size 40 --max-length 262144 --max-batch-input-tokens 4096 \
  --enable-structured-output \
  --output ~/artifacts/muse-spark-open.m
```

The artifact holds the decoder, the vision tower and its
`vision_preprocess` graph, and the bitmask sampler. The checkpoint loads
through MAX's weight rules (`muse_spark_weight_rules`), which the
artifact's `weight_loader` section records for every graph.

## Serve

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id meta-models/Muse-Spark-Open-816B-A42B-NVFP4 \
  --weights <checkpoint snapshot> \
  --model ~/artifacts/muse-spark-open.m \
  --device-graph-capture --address 0.0.0.0:50051
```

The engine reads the devices, batch and prefill sizing, the EP degree and
the KV cache from the artifact. Capture is on by default; the flag states
the recipe. A graph that does not capture fails the boot, and so does a
group the kernel's depth-64 warp-specialized route serves outside the split
model on a device that model covers (see
[depth-64 capture split](../kv-cache.md#depth-64-capture-split)).
The engine stops on 200001 (`<|end_of_text|>`) and 200008 (`<|eot|>`).

## Vision

The artifact records the vision graph and its `vision_preprocess` graph,
which builds the tower's inputs: the patch rows, the bilinear
position-embedding taps into the 32x32 table, the axial 2D RoPE tables
(computed in float32), the `32x32`-patch window permutation, the
pixel-shuffle gather and the cumulative lengths. Spark's taps read on the
transposed `(w, h)` grid, where Glimmer's read `(h, w)`. The engine runs
the preprocessing graph on the CPU for each image and packs a launch's
images by kind. `vision_config.json` lays images out by the `smart_resize`
rule (patch 14, merge 2, at most 4096 merged tokens per image), so the
router sizes them as the engine does. Images only: video is refused.

## Expert parallelism

The eight-B200 export serves attention tensor-parallel and the experts
expert-parallel over every device, with one attention replica. Each MoE
block takes its own slice of the rows, sends the NVFP4 layers' tokens to
the devices that own their experts over P2P, and gathers the rows back.
The artifact records the parallel degrees and the capture shapes, so the
engine takes no `--ep` flag. The two BF16-expert layers keep every expert
on every device.

### Eight B200s

The 533 GB checkpoint serves only under expert parallelism, on eight
devices. The export command above is the recipe; the engine command above
serves it. Device graph capture stays on under EP: the EP counters and
pointer tables are wired once from the handshake, so a replay reads the
same tail.

## DSpark

The `DSpark` drafter serves from the
same artifact path. MAX fuses the target and the drafter into one
`BlockDriver` graph, `UnifiedDSparkMuseSparkModule`, exported as the
artifact's `spec_decoder` graph. The drafter has five sliding-window
layers of 16 KV heads at head dim 64, in its own pinned bf16 KV group
after the target's two. It samples from its anchor slot, so its 7-wide
block holds K = 7 drafts and the target verifies eight rows per step.

The fused graph samples itself, so the artifact records no separate
sampler. The artifact bounds sampling to the tokenizer's 201818 ids: the
`lm_head` rows past them are padding.

The export derives the prefill budget its verify rows leave: 4096 minus
40 rows times K + 1 anchor tokens each, 3776 prompt tokens per replica.

Export and serve:

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 \
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path meta-models/Muse-Spark-Open-816B-A42B-NVFP4 \
  --devices gpu:0,1,2,3,4,5,6,7 --prefer-module-v3 \
  --quantization-encoding float4_e2m1fnx2 --ep-size 8 \
  --max-batch-size 40 --max-length 262144 --max-batch-input-tokens 4096 \
  --enable-structured-output \
  --draft-model-path <drafter> --speculative-method dspark \
  --num-speculative-tokens 7 \
  --output ~/artifacts/muse-spark-open-dspark.m

./bazelw run --config=release //max/mach:run -- release \
  --model-id meta-models/Muse-Spark-Open-816B-A42B-NVFP4 \
  --weights <checkpoint snapshot> \
  --model ~/artifacts/muse-spark-open-dspark.m \
  --spec-model-path <drafter> \
  --device-graph-capture --address 0.0.0.0:50051
```

The artifact records the method and K, so the engine takes neither
`--spec` nor `--num-speculative-tokens`; `--spec-model-path` loads the
draft checkpoint. The fused graph takes the vision graph's image rows on
a context step that carries them, so images serve on the DSpark artifact
too.

## Verification

The one, two and eight B200 runs are a dated record of the retired
registry entries, not artifact verification:
[Muse Spark verification record](../internal/muse-spark-verification.md).

## Limits

- Video is refused.
- The 533 GB checkpoint serves only under expert parallelism, on eight
  devices.

## Related docs

- [Expert parallelism](../expert-parallelism.md) — the P2P expert dispatch and
  the EP tail.
- [Multimodal serving](../multimodal.md) — the Muse vision family.
- [Speculative decoding](../speculative-decoding.md) — the DSpark block and
  the fused graph.
- [KV cache](../kv-cache.md) — the sliding and full paged groups.
