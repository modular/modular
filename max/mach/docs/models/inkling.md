# Inkling

Mach serves `thinkingmachines/Inkling-Small-NVFP4` at TP2 from a `max export`
pipeline artifact of MAX's `InklingForConditionalGeneration`
architecture, through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
The artifact records the decoder or the fused
speculative graph, the vision tower and its image preprocessing graph, the
image layout, the KV cache and the conv-state leaves.

Inkling-Small has 42 layers of hidden 4096. Layers 5, 11, 17, 23, 29, 35 and
41 are global attention with a learned relative-position bias; the other 35
attend inside a 512-token window. Layers 0 and 1 are dense; 2 to 41 route
sigmoid top-6 over 256 experts plus 2 shared experts weighted as router sinks.
Layer 2's experts are BF16, the rest NVFP4.

## State and KV

- **KV cache.** Two groups of 8 KV heads of 128, bf16, page size 128: the 7
  global layers, then the 35 sliding layers (window 512). An MTP export adds
  the depths' own groups.
- **Recurrent state.** A depthwise short convolution (kernel 4) runs at four
  sites per layer: K, V, the attention output and the MLP output. Each keeps an
  f32 ring of its inputs, indexed by position: 3 entries, plus one per draft
  token under MTP, so a verify that writes past the accepted tokens needs no
  rollback. The artifact declares one coupled leaf per site and layer kind,
  eight in all; see
  [recurrent state](../recurrent-state.md#graph-input-layout). Under TP the K
  and V rings split by channel; the residual rings stay full width.
- **Prefix caching.** The eight rings are the whole recurrence, so a prefix hit
  restores them with the KV pages, with and without MTP.
- **In-forward checkpoints.** Every leaf is `written` at `G = 1`, `C = 2`,
  with and without MTP. `short_conv_ring` and the fused prologue copy a row's
  ring as of each requested token into its checkpoint page in the same
  launch, so the engine never cuts a prompt's last forward at a page boundary
  ([in-forward checkpoints](../recurrent-state.md#in-forward-checkpoints)).
- **Positions.** The graph computes each token's position from its row's
  cached length and its index within the row. There is no host position
  input.

## Weights

MAX loads the checkpoint through rename and ignore rules, which the
artifact's `weight_loader` section records for every graph. The graph
declares the stored fused dense projections, stacked shared experts, unpadded
router and BF16 activation maxima. Splitting, transposing, padding, scale
derivation and scalar casts run in the graph's initialization function. The
audio tower and NVFP4 shape metadata are ignored; the MTP depths load through
their own rules.

The unembedding has 201,024 rows, of which the tokenizer uses 200,058. The
artifact records the tokenizer's size, and the engine samples below it.

## Export

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path thinkingmachines/Inkling-Small-NVFP4 --devices gpu:0,1 \
  --prefer-module-v3 --quantization-encoding float4_e2m1fnx2 \
  --kv-cache-format bfloat16 --max-batch-size 64 --max-length 8192 \
  --max-batch-input-tokens 8192 --enable-structured-output \
  --speculative-method mtp --num-speculative-tokens 2 \
  --output ~/artifacts/inkling-small-mtp.m
```

Drop the two speculative flags for an export without MTP. The artifact holds
the decoder (the fused `spec_decoder` with MTP), the vision tower and its
`vision_preprocess` graph, and the overlap helpers. Images have no token
ceiling, so `--max-batch-input-tokens` bounds each prefill chunk.

## Serve

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id thinkingmachines/Inkling-Small-NVFP4 --weights <checkpoint snapshot> \
  --model ~/artifacts/inkling-small-mtp.m \
  --device-graph-capture --address 0.0.0.0:50051
```

The engine reads the devices, sizing, KV cache and conv leaves from the
artifact, and speculates with the MTP depths when the artifact holds them.
Front it with the orchestrator in `universal` tokenizer mode with
`--format-spec inkling`; see
[orchestrator serving](../orchestrator-serving.md).

## Images

The orchestrator renders each image part as its own chunk,
`<|content_image|>` (200005), the placeholder run of `<|unused_200054|>`
(200054), then `<|end_message|>` (200010), as MAX's chat template and
processor do. The artifact's `vision_config.json` declares the
`inkling_patch_rows` layout: the long edge grows toward 2048 by at most 2x,
then 40-pixel patches with a trailing padding column, one token per patch; see
[multimodal serving](../multimodal.md). There is no per-image token ceiling: a
3000x2200 image is 4180 tokens, so a large image spans several prefill chunks.

The `vision_preprocess` graph builds the tower's input from the image bytes as
MAX's tokenizer does: it composites transparent images on white, upscales with
Pillow-compatible Lanczos and pads past the image with -1. The tower takes one
int16 `[P, 40, 40, 3]` input of raw pixels and returns one bf16 `[P, 4096]`
row per patch.

## Limits

- Images only, no video; the audio tower is not served.
- TP2 only (171 GB of weights).
- MTP is checked at TP2 with two draft tokens. Other draft widths remain
  unqualified.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) — the
  artifact path behind Inkling's conv leaves.
- [Recurrent state](../recurrent-state.md#graph-input-layout) — the conv-state
  rings and the leaves that hold them.
- [Multimodal serving](../multimodal.md) — the `inkling_patch_rows` image
  layout.
- [Orchestrator serving](../orchestrator-serving.md) — the `inkling` format
  spec.
