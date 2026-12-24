# Hy4-preview

Mach serves `tencent/Hy4-preview-FP8` from a `max export` pipeline artifact
of MAX's `HYV4ForCausalLM_ModuleV3` architecture, through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
The artifact records the decoder or the fused
speculative graph with the checkpoint's MTP layer, the KV cache and how the
checkpoint's weights load.

Hy4 is an MXFP8 MoE with MLA attention, a DSA lightning indexer, gated
attention with learnable sinks, and hyper-connections. Layer 0 has a dense
MLP; the others have 256 routed experts (top-8) and one shared expert. Only
the `full` layers of `config.json`'s `indexer_types` run the indexer; a
`shared` layer reuses the last `full` layer's selection.

|             | Hy4-preview                        | 8L fixture                      |
|-------------|------------------------------------|---------------------------------|
| Layers      | 78: 21 `full` indexer, 57 `shared` | 8: 3 `full` indexer, 5 `shared` |
| Hidden      | 6144                               | 6144                            |
| Query heads | 64, MLA latent 512 + rope 64       | 64, MLA latent 512 + rope 64    |
| Indexer     | 32 heads of 128                    | 32 heads of 128                 |
| Experts     | 256 routed top-8, 1 shared         | 256 routed top-8, 1 shared      |
| Vocabulary  | 120,832                            | 120,832                         |

## State and KV

Two caches per graph: the MLA latent (576 bf16 per token per layer) and the
indexer's FP8 keys (128 per token, one layer per `full` layer) with their
per-token `float32` scales. The fused MTP graph adds one layer of each for
the draft. Page size 128.

## Weights

The artifact's weight rules only rename the checkpoint's tensors, relabel
the `U8` block scales as E8M0 and give the MTP layer to the draft. The graph
does the rest once, in its init: it stacks the dense and shared-expert
`gate_proj`/`up_proj` per tensor-parallel rank and `q_a_proj` with
`kv_a_proj_with_mqa`, and dequantizes `kv_b_proj` and the indexer's `wk` to
BF16.

## Export

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path tencent/Hy4-preview-FP8 --devices gpu:0,1,2,3,4,5,6,7 \
  --prefer-module-v3 --max-batch-size 32 --max-length 32768 \
  --max-batch-input-tokens 4096 --kv-cache-page-size 128 \
  --enable-structured-output \
  --speculative-method mtp --num-speculative-tokens 3 \
  --output ~/artifacts/hy4-mtp.m
```

Drop the two speculative flags for an export without MTP. The 8-layer
fixture exports on one device with `--devices gpu:0`.

## Serve

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id tencent/Hy4-preview-FP8 --weights <checkpoint snapshot> \
  --model ~/artifacts/hy4-mtp.m --address 0.0.0.0:50051
```

The engine reads the devices, sizing, KV cache and speculative settings from
the artifact. Front it with the orchestrator, whose `hy4` tokenizer and
`hy_v4` format spec (`--format-spec hy_v4`) render Hy4's prompts and read its
reasoning and tool calls, with `--response-format-schema-hint=false`; see
[orchestrator serving](../orchestrator-serving.md). MAX adds no schema to the
prompt, and with the hint on, thinking-on `json_schema` requests reason until
`max_tokens` and return no content.

The smoke and nightly benchmark rows serve a KV pool as large as MAX's, which
takes `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=95`,
`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM_PAGE_MB=32` and
`--device-memory-utilization 0.97`, add `--device-graph-capture
--enable-chunked-prefill --enable-prefix-caching`, and keep a host KV tier
without a disk level (`--host-offload-max-gb 80 --disk-offload-max-gb 0`), as
MAX's recipe does.

## Capture

The indexer picks its top-k arm from the host cache bound: one block up to
2,048 score columns, several past that. Its caches record a `dsa_indexer`
dispatch, so the kernels' own policy puts that arm in the capture key, and a
replayed decode or verify step aligns its cache length up within the arm eager
takes. The kernels report that they read no dispatch record of the indexer
caches, so the engine stages a constant there.

Past 2,048 score columns the top-k may keep different columns among tied
scores from run to run, so two eager runs can differ there too.

## Hy4 VL

Mach serves `tencent/Hy4-FP8` from a `max export` pipeline artifact of MAX's
`HYV4VLForConditionalGeneration_ModuleV3` architecture, through
`engine-executor`. The text backbone is Hy4's, with block FP8 (UE8M0 scales)
and M-RoPE positions. The artifact also holds the vision tower, its
`vision_preprocess` graph and a `vision_config.json`.

An image is resized as Qwen's `smart_resize` does (factor 32, 4,096 to
4,194,304 pixels) and cut into 16-pixel patches. Each 2x2 window is one
token, and each merged row ends with one more token for the projector's
`image_newline`, so an image spans `rows x (cols + 1)` pad tokens. The
`vision_config.json` records this as `smart_resize` with
`newline_per_row`. The preprocessing graph returns each image's M-RoPE
positions: the token grid starts at the next text position, and the text
after it continues `max(rows, cols + 1)` later. As vLLM's recipe does, the
artifact serves one image per request. The graph resizes with Pillow's uint8
bicubic taps. MAX Serve uses torch's coarser taps, so a downscaled image can
differ by one level in a few pixels.

Export the 18-layer fixture at TP2 on two B200s, then boot it and front it
with the orchestrator (`$ORCH`, built as
[orchestrator serving](../orchestrator-serving.md) says), which reads the
format spec and tokenizer from the artifact:

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path <hy4vl-18L-256E-fp8> --devices gpu:0,1 --prefer-module-v3 \
  --quantization-encoding float8_e4m3fn --max-batch-size 16 \
  --max-length 32768 --max-batch-input-tokens 8192 --kv-cache-page-size 128 \
  --enable-structured-output --output ~/artifacts/hy4vl-18L-tp2.m

./bazelw run --config=release //max/mach:run -- release \
  --model-id tencent/Hy4-FP8 --weights <hy4vl-18L-256E-fp8> \
  --model ~/artifacts/hy4vl-18L-tp2.m --address 0.0.0.0:50051

$ORCH --profile grpc-loadbalancer --port 8091 \
  --grpc-inference-endpoints grpc://localhost:50051 \
  --pipeline-artifact ~/artifacts/hy4vl-18L-tp2.m
```

The artifact names its own tokenizer, so the orchestrator refuses a
`--tokenizer-config` beside `--pipeline-artifact`.

### Serve Hy4-FP8 on eight B200s

The recipe `hy4_fp8_tp_8x_b200.yaml`, in the `hy_v4` architecture's
`recipes/`, holds the serving settings: tensor parallel 8, a 262,144-token
context and DFly2. Export it as it is:

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --config-file max/python/max/pipelines/architectures/hy_v4/recipes/hy4_fp8_tp_8x_b200.yaml \
  --output ~/artifacts/hy4-fp8-tp8.m
```

Then serve it as the fixture above, with the checkpoint's snapshot as
`--weights` and this artifact as `--model` and `--pipeline-artifact`. Add
`--enable-in-flight-batching` to the engine so a text prompt chunk
and the decode rows' DFly2 verify share one step, instead of a separate
verify step after each chunk.

### Per-row verify

The DFly2 export also takes `--per-row-verify` beside a width list,
`--num-speculative-tokens 1,3,5`: the graph scores each of the drafter's five
drafted slots from the target's head logits, head-free, and picks each row's
own prefix on the device, K = 5 the ladder's top. It also takes
`--adaptive-speculative-min-batch-size 8`: the export builds one graph per
allowed width at each batch size from the floor up, and the 906 graphs of
floor 1 ran out of device memory, while the 568 of floor 8 fit. The layout
stays TP8: the model refuses data parallelism with or without the flag. The
flag is opt-in and off by default, and without it the artifact records no
`per_row_verify`. It acts at a width below K, which the width list supplies
here ([per-row verify](../speculative-decoding.md#per-row-verify)).

## dKV

Hy4 attaches the [dKV](../dkv.md) external KV tier through the artifact boot
([the pipeline artifact boot](../dkv.md#the-pipeline-artifact-boot)). dKV
stores three groups: the MLA latent, the indexer's FP8 keys and their
`float32` scales. Every device of a replica holds them whole, so the store
keeps one copy of each, however many devices serve it. DFly2 adds no group:
its layers write the target's MLA pages past the committed tokens. The vision
rows are not stored.

| Per 128-token page and device | 78 layers, TP8 | 18L fixture, TP2 |
|-------------------------------|----------------|------------------|
| MLA latent                    | 11,501,568 B   | 2,654,208 B      |
| Indexer keys                  | 344,064 B      | 98,304 B         |
| Indexer scales                | 10,752 B       | 3,072 B          |
| Declared page-manager page    | 12,288 B       | 4,096 B          |

The 78-layer column is computed from the checkpoint's config, not measured;
its groups and page equal GLM-5.3's at TP8. The fixture column is measured.

Set `--fair-share-partitions` to the node's total GPU count across every engine
that shares the store; with this engine alone on the box, that is its GPU count.
With `RUST_LOG=warn,engine_driver=info,engine_dkv=info` the engine logs the page
it declared and `dKV tier attached`. The store's `/admin/state` then shows the
share with `g1_pool` `paged`, `g1_pool_reason` `Listed`, and
`declared_page_bytes` 4,096 for the fixture. A prompt sent after an engine
restart reads its prefix from the store, and
`max.kv.prefix_hit_tokens{source="tier"}` grows by the prompt's whole pages. A
re-export keeps the share key unless the checkpoint revision, the MAX version,
the export settings or the KV cache records change, and a new engine image
always changes it
([the pipeline artifact boot](../dkv.md#the-pipeline-artifact-boot)).

dKV and the host tier exclude each other: drop `--host-offload-max-gb` and
`--disk-offload-max-gb` from the serving flags when the engine takes
`--dkv-endpoint`.

## Limits

- Tensor parallelism only; no expert or data parallelism.
- The TP8 commands here are checked only by a compile-only export; the served
  runs used the 8-layer fixture on one B200.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) — the
  artifact path behind Hy4's capture bound.
- [Multimodal serving](../multimodal.md) — the engine-side image and
  preprocessing contract.
- [KV cache](../kv-cache.md) — the MLA latent and the indexer keys.
- [Orchestrator serving](../orchestrator-serving.md) — the format spec and
  tokenizer mode the artifact names.
