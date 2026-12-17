# Muse Glimmer

Mach serves `meta-models/Muse-Glimmer-30B` from a `max export` pipeline
artifact of MAX's `MuseGlimmerForConditionalGeneration_ModuleV3`
architecture, through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
It has no model registry entry: the artifact records every model fact the
engine needs, including the vision graph, its image preprocessing graph and
the image layout. Muse Glimmer has no graph-API architecture, so the export
needs `--prefer-module-v3`.

The model is a Gemma-2 derivative: 52 decoder layers, 39 sliding-window
(2048) plus 13 full-attention `NoPE` layers, GQA with 2 KV heads of width
128, hidden 6656, SwiGLU, vocabulary 202,048, `qk_scale_factor` 3.87, and
logit softcapping `20 * tanh(x / 20)`.

## State and KV

Two groups, windowed first, as `hybrid_swa_full_kv_params` declares them:

| Group | Layers | KV heads | Head dim | Window            |
|-------|--------|----------|----------|-------------------|
| 0     | 39     | 2        | 128      | 2048 (own class)  |
| 1     | 13     | 2        | 128      | full attention    |

KV is bfloat16; page size 128. The artifact records the layout.

## Export

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path meta-models/Muse-Glimmer-30B --devices gpu:0 --prefer-module-v3 \
  --max-batch-size 64 --max-length 131072 --enable-structured-output \
  --output ~/artifacts/muse-glimmer-30b.m
```

The artifact holds the decoder, the vision tower and its
`vision_preprocess` graph, and the bitmask sampler. The checkpoint loads
through MAX's weight rules (`muse_glimmer_weight_rules`), which the
artifact's `weight_loader` section records for both graphs.

## Serve

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id meta-models/Muse-Glimmer-30B --weights <checkpoint snapshot> \
  --model ~/artifacts/muse-glimmer-30b.m \
  --device-graph-capture --address 0.0.0.0:50051
```

The engine reads the devices, batch and prefill sizing and KV cache from the
artifact. Add `--enable-device-vision-cache` to hold image rows in the KV
arena ([GPU vision cache](../multimodal.md#gpu-vision-cache)). A request that
sets no temperature samples with the checkpoint's `generation_config.json`
defaults (temperature 1.0, top-p 0.95, top-k 64), which the artifact records,
as MAX Serve does.

## Images

The vision tower takes 12 inputs in five kinded groups: the patch rows
`[P, 1176]`, the bilinear position-embedding taps into the 32x32 table and
the axial 2D RoPE tables as `vision_rows`; the window permutation, its
inverse and the pixel-shuffle gather as `vision_row_index`; the per-image and
per-window cumulative lengths as `vision_segments`; and the two maximum
lengths as `vision_host_max`. The engine packs a launch's images by those
kinds. For each image it runs the artifact's `vision_preprocess` graph on the
CPU, which matches MAX's processor bit for bit: it drops the alpha channel,
resizes with torch's antialiased uint8 Lanczos, normalizes and patchifies,
and builds the tower's index tables. `vision_config.json` lays images out by
the `muse_smart_resize` rule (patch 14, merge 2, at most 4096 merged tokens),
so the router sizes them as the engine does.

An image prompt carries its raw encoded bytes with the already-expanded
prompt ids: the processor expands each `<|patch|>` (200092) into
`<|image_start|>` (200080), `h * w / 4` patch tokens and `<|image_end|>`
(200081). Through the orchestrator the same expansion happens
orchestrator-side
([orchestrator serving](../orchestrator-serving.md#muse-glimmer-images)); a
`video_url` part is refused with 400 naming video.

## Tool calling and reasoning

The orchestrator serves Muse Glimmer's channelled turn with the built-in
`muse` format spec (`--format-spec muse`, tokenizer mode `universal`). Every
assistant message is `to=RECIPIENT<|message|>BODY`, closed by `<|eom|>`:
`to=self` bodies are reasoning, `to=user` (or none) is the answer,
and any other recipient is a tool channel whose body is the ATEM
`<atem:function_calls>` section — one `<atem:invoke name="...">` per call,
values raw text the model may write as JSON. The turn ends on `<|eot|>`, which
is also the second stop token.

`tool_choice: auto` triggers on the section text, so a prose answer is legal;
`required` and a named function suspend on `<|eom|>` — the model reasons
freely, and the grammar (each tool's full message form, or the bare section)
enforces from the token after the close, exactly the way MAX's own runtime
enforces a forced call on this model.

## Verification

What was verified, on which hardware, and with which gates, is a dated
record: [accepted state](../internal/muse-glimmer-accepted-state.md).

## Limits

- Single device only (`multi_gpu_supported=false`); multi-GPU is unverified.
- Images only: video is rejected (the model's own processor raises on video
  inputs, and the artifact declares no video layout).
- No speculative decoding: the `ModuleV3` pipeline exports no fused graph.
- Stop tokens are 200001 (`<|end_of_text|>`) and 200008 (`<|eot|>`), the
  chat template's turn terminator included.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) — the
  artifact path behind Muse Glimmer's vision cache.
- [Multimodal serving](../multimodal.md) — the vision tower, its preprocessing
  and the vision cache.
- [Orchestrator serving](../orchestrator-serving.md) — the `muse` format spec
  and the channelled turn.
- [Tool calling](../tool-calling.md) — the tool channel and its `tool_choice`
  gating.
