# Inkling 2 Small

Mach serves `thinkingmachines/Inkling-2-Small` at TP8 through
`engine-executor`, from a `max export` pipeline artifact of MAX's
`Inkling2ForConditionalGeneration_ModuleV3` architecture
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
The artifact records the decoder, the vision
tower and its image preprocessing graph, the image layout, the KV cache and
the conv-state leaves.

The checkpoint is 24 shards, 390,056,448,320 bytes (363 GiB), so four B200s
are the smallest count its weights fit. The default is eight.

Inkling 2 Small has 48 layers of hidden 4608, with 48 attention heads and 8 KV
heads of 128. Layers 5, 11, 17, 23, 29, 35, 41 and 47 attend the whole
sequence with a learned relative-position bias inside 1024 positions; the
other 40 attend a 1024-token window and are the `local_layer_ids` the config
lists. Every layer routes top-8 over 384 experts, with no shared expert and no
dense layer, at an intermediate width of 2304. `route_scale` is 8.0, the
final-logit softcap is 30.0, and the gate and up softcaps are 4.0 and 25.0.
Past 8192 positions the queries and the relative states scale up by
`tau = 1 + 0.1 * log((position + 1) / 8192)`.

## State and KV

- KV cache: two groups of 8 KV heads of 128, in bf16, at page size 128. The 8
  global layers come first, then the 40 sliding layers (window 1024).
- Recurrent state: a depthwise short convolution (kernel 4) runs at four sites
  per layer, on K, V, the attention output and the MLP output. Each keeps a
  float32 ring of its inputs, indexed by position, holding `kernel_size - 1`
  entries plus the largest rollback a speculative verify can need. The artifact
  declares one coupled leaf per site and layer kind, eight in all; see
  [recurrent state](../recurrent-state.md#graph-input-layout). Under TP the K
  and V rings split by channel, and the residual rings stay full width.
- In-forward checkpoints: every leaf is `written` at `G = 1`, `C = 2`, with and
  without DSpark. `short_conv_ring` and the fused K/V prologue copy a row's ring
  as of each requested token into its checkpoint page in the same launch, so the
  engine never cuts a prompt's last forward at a page boundary
  ([in-forward checkpoints](../recurrent-state.md#in-forward-checkpoints)).
- Positions: the graph derives each ragged token's position from its row's
  offsets and the row's cached length, with no host position input.

## Weights

MAX loads the checkpoint through rename and ignore rules, which the artifact's
`weight_loader` section records for every graph. The experts are NVFP4
(`quant_method: modelopt`) and keep their checkpoint names.

The unembedding has 201,024 rows, of which the tokenizer uses 200,058. The
artifact records the tokenizer's size, and the engine samples below it.

The checkpoint ships its DSpark drafter beside the target. Neither a
target-only export nor a load by shard filename brings it in: once the
`model.llm.` prefix is stripped, the drafter's `norm.weight` collides with the
target's final norm, so the drafter's shards are dropped instead of merged.
A DSpark export loads the drafter on its own; see
[Speculative decoding](#speculative-decoding).

## Export

Export the checkpoint on eight B200s at the context length the benchmark cells
serve.

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path thinkingmachines/Inkling-2-Small --devices gpu:0,1,2,3,4,5,6,7 \
  --prefer-module-v3 --kv-cache-format bfloat16 --max-length 262144 \
  --max-batch-size 64 --max-batch-input-tokens 8192 \
  --enable-structured-output --output inkling-2-small-tp8-262144.m
```

The artifact holds the decoder, the vision tower and its `vision_preprocess`
graph. The checkpoint declares a 1048576-token maximum. The export above and
every benchmark cell serve it at 262144.

## Serve

Boot the artifact, then front it with the orchestrator.

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id thinkingmachines/Inkling-2-Small --weights <checkpoint snapshot> \
  --model ~/artifacts/inkling-2-small-tp8-262144.m \
  --device-memory-utilization 0.85 --device-graph-capture \
  --address 0.0.0.0:50051
```

The artifact records the devices, sizing, KV cache, conv-state leaves and
image layout. The engine rejects `--devices` at boot. For a DSpark artifact,
also supply the drafter path as described below.

Serve it behind the orchestrator in `universal` tokenizer mode with
`--format-spec inkling`; see [orchestrator serving](../orchestrator-serving.md).
The artifact records the same `inkling` FormatSpec, so `max serve` on Mach
reads replies by its frames too.

## Speculative decoding

The checkpoint's DSpark drafter drafts 7 tokens a step. Add
`--speculative-method dspark` to the export, which builds the fused
`spec_decoder` graph, and boot the artifact with `--spec-model-path` set to
the same checkpoint snapshot as `--weights`. To match the TP8 DSpark
variant, export with `--max-batch-size 128` and
`--max-batch-input-tokens 16384` and enable overlap scheduling.

## Images

The vision tower is 23 layers of hidden 1024 with 16 heads, a native patch of
20 and a merge of 2, projecting to 4096. The artifact's `vision_config.json`
declares the `inkling2_blocks` layout, which pads the image to whole
`patch_size * merge_size` blocks without resizing it. The image keeps its
pixels and grows at the bottom and right, and each block is one embedding row.
The orchestrator takes that layout from `GetModelInfo`, not from an environment
variable; see [multimodal serving](../multimodal.md).

The `vision_preprocess` graph builds the tower's input from the image bytes as
MAX's processor does. There is no per-image token ceiling, so a large image
spans several prefill chunks.

## Limits

- Serve with `--device-memory-utilization 0.85`. At the default, the first
  8192-token prefill step of a 64-row batch runs out of memory on device 0.
- TP4 on B200 is the smallest count measured. The weights alone are 363 GiB, so
  a B200 pair cannot hold them. TP8 is the default.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) — the
  artifact path behind the flags Inkling 2 refuses.
- [Recurrent state](../recurrent-state.md#graph-input-layout) — the conv-state
  rings and the leaves that hold them.
- [Multimodal serving](../multimodal.md) — the `inkling2_blocks` image layout.
- [Orchestrator serving](../orchestrator-serving.md) — the `inkling` format
  spec.
