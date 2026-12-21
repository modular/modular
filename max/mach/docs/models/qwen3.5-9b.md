# Qwen3.5-9B

Mach serves `Qwen/Qwen3.5-9B` from a `max export` pipeline artifact of MAX's
ModuleV3 `qwen3_5` architecture, through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
The checkpoint is the dense 9B of Qwen3.5's hybrid family: gated-DeltaNet
linear attention on three layers in four, full attention on the fourth, and a
vision tower. The artifact records every model fact the engine needs: the
decoder and vision graphs, the recurrent state pools, the KV cache and the
sizing.

|                              | `Qwen/Qwen3.5-9B`                             |
|------------------------------|-----------------------------------------------|
| Architecture                 | `Qwen3_5ForConditionalGeneration`             |
| Layers                       | 32: 8 full attention, 24 gated DeltaNet       |
| Hidden                       | 4096                                          |
| Query / KV heads, `head_dim` | 16 / 4, 256                                   |
| Linear attention             | 16 key / 32 value heads of 128, conv kernel 4 |
| Vision                       | depth 27, hidden 1152, patch 16, merge 2      |
| Vocabulary                   | 248,320 rows                                  |
| Weights                      | bf16 safetensors, four shards                 |
| Positions declared           | 262,144                                       |

## State and KV

- **KV cache.** The 8 full-attention layers (indices 3, 7, ..., 31) hold KV:
  4 heads of 256, one group. MAX raises the page size to the `head_dim`, 256,
  and the artifact records it. A page is 8 MiB at bf16.
- **Recurrent state.** Each of the 24 gated-DeltaNet layers keeps a bf16 conv
  window of `[8192, 3]` (`conv_dim` = 2 x 16 x 128 + 32 x 128, kernel - 1
  columns) and a `[32, 128, 128]` recurrent state per request, about 25 MiB
  across the layers. See [recurrent state](../recurrent-state.md#state-pools).
- **Prefix caching.** The conv and state leaves are the whole recurrence, so a
  hit resumes from a rung, as for Qwen3.8; see
  [rungs](../recurrent-state.md#rungs-checkpoints-as-cached-pages). On SM100
  with a bf16 pool the forward writes the prompt's rungs itself (the state at
  16-token chunk ends, the conv window at any token), so a prefill that
  starts on a page boundary takes no page-boundary cut. Other GPUs do the
  same without speculation, writing the state at any token. The other cases
  keep the cut; see the conditions in
  [in-forward checkpoints](../recurrent-state.md#in-forward-checkpoints).

## Weights

The artifact's `weight_loader` holds Qwen3.5's rename rules:
`model.language_model.` and `model.` are stripped from the decoder's weights,
`model.visual.` becomes `vision_encoder.`, and the tower's `attn.qkv` becomes
`attn.qkv_proj`. The graphs declare every weight in the dtype and shape the
checkpoint stores it, so the gated-DeltaNet scalars and the Conv3D patch
projection are cast and reshaped at init.

The checkpoint ships one MTP layer (`mtp.*`, with `pre_fc_norm_embedding` and
`pre_fc_norm_hidden`). The base rules ignore it, since only a speculative
pipeline loads it: the base row exports no speculative method, and a row that
exports `--speculative-method mtp` drafts from the target's own head.

The chat template writes `<tool_call>` with a JSON function tag and
`parameter_tags` arguments, and it prefills the `<think>` opener into each
assistant turn, so reasoning is on by default. The orchestrator reads both from
the `qwen3_5` format spec, and the model's `reasoning` object turns thinking
off.

## Export

The smoke row exports with the smoke harness's 8192-token window and batch
64; the llm-fuzz lane exports the same graph at 32768.

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path Qwen/Qwen3.5-9B --devices gpu:0 \
  --prefer-module-v3 --max-length 32768 --max-batch-size 64 \
  --enable-structured-output --output ~/artifacts/qwen35-9b.m
```

`--enable-structured-output` records the bitmask sampler, so structured
output and tool calls stay constrained. Sizing, the KV format and the page
size come from the architecture and the checkpoint.

## Serve

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id Qwen/Qwen3.5-9B --weights <checkpoint snapshot> \
  --model ~/artifacts/qwen35-9b.m --device-graph-capture \
  --address 0.0.0.0:50051
```

The engine reads the devices, sizing and KV cache from the artifact.
[Overlap scheduling](../overlap-scheduling.md) is on by default, from the feed
graph the export stores. The boot serves the artifact's vision graph, which
carries the image and video preprocessing graphs the checkpoint's
`preprocessor_config.json` and `video_preprocessor_config.json` describe; see
[multimodal](../multimodal.md).

## Orchestrator

Front the engine with `--format-spec qwen3_5`. The artifact boot passes no
`--pipeline-artifact` (only the Kimi-K3 row does), so the name is what gives
the orchestrator the document: without it, every request that asks for tools
or a `response_format` is refused with 400.

The spec's reasoning channel is on by default and prefilled, so the stream
opens inside reasoning and splits at `</think>` (or at a tool call). A
request whose `reasoning` object is off gets no prefilled opener. See
[reasoning](../reasoning.md#when-reasoning-is-on).

## Verification

The Mach smoke row `Qwen/Qwen3.5-9B` serves this artifact on one B200 and runs
the row's `gsm8k_cot_llama` and `chartqa` evals, since the smoke matrix lists
the checkpoint as a vision model. The llm-fuzz lane `Qwen/Qwen3.5-9B` serves it
the same way at a 32768-token window.

No full fuzz pass against a served Qwen3.5-9B has run yet. The lane's first
run is what verifies the export, the artifact boot and the orchestrator's
`qwen3_5` document end to end.

## Limits

- The architecture bounds the window at the checkpoint's 262,144 positions.
  The smoke row exports 8192 and the fuzz lane 32768; nothing in the repo
  serves it longer.
- The row exports TP1 and serves one device. No TP2 row exists.
- The base row runs no speculative decoding; its MTP head stays off until a
  row exports `--speculative-method mtp`.
- Qwen3.5's MoE sibling (`Qwen/Qwen3.5-35B-A3B`, architecture
  `Qwen3_5MoeForConditionalGeneration`) has no architecture registered in this
  repo, so Mach serves no Qwen3.5 MoE checkpoint.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) —
  the artifact boot path this row uses.
- [KV cache](../kv-cache.md) — the page size and the pool the artifact sizes.
- [Recurrent state](../recurrent-state.md#state-pools) — the gated-DeltaNet
  conv window and state pool.
- [Multimodal serving](../multimodal.md) — the vision graph the artifact
  carries.
- [Reasoning](../reasoning.md#when-reasoning-is-on) — the prefilled reasoning
  channel and the `reasoning` request object.
