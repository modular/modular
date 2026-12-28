# Nemotron-3.5-Lightning

Mach serves `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` from a
`max export` pipeline artifact of MAX's ModuleV3 `nemotron_h_modulev3`
architecture, through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
The artifact records every model fact the
engine needs. It serves with graph capture, overlap and prefix caching on,
with or without its DSpark drafter ([DSpark](#dspark)).

Nemotron-H has 52 layers: 23 Mamba-2, 23 MoE and 6 attention layers. The MoE
layers route sigmoid top-6 over 128 NVFP4 routed experts with a relu2 MLP and
one shared expert. The attention layers are NoPE grouped-query attention, at
indices 5, 12, 19, 26, 33 and 42.

## State and KV

- **KV cache.** Only the 6 attention layers hold KV: 2 KV heads of 128, page
  size 128. Export with `--kv-cache-format float8_e4m3fn`; the artifact records
  it.
- **Recurrent state.** Each Mamba-2 layer keeps a bf16 conv window of
  `[6144, 3]` and an f32 SSM state of `[64, 64, 128]`, that is
  `[heads, mamba_head_dim, ssm_state_size]`. This is the first non-square
  state; see [recurrent state](../recurrent-state.md#state-pools). Under TP
  the heads and conv channels split per device. One request costs 46.8 MiB
  across the 23 layers.
- **Prefix caching.** The conv and SSM leaves are the whole recurrence. Hits
  resume from rungs as for Qwen3.8. Both leaves are written in the forward
  (`G = 1`, `C = 2`), with or without DSpark, so the engine never cuts a
  prompt's prefill at a page boundary to land a rung; see
  [in-forward checkpoints](../recurrent-state.md#in-forward-checkpoints).

## Weights

The artifact's decoder loads the checkpoint through MAX's
`nemotron_h_weight_rules` (`nemotron_h_modulev3/weight_adapters.py`). The
module tree declares every tensor as the checkpoint stores it. The rules
drop the MTP head (`mtp.*`) and the FP8 KV-cache scales. The graph stacks the
routed experts, casts the router gates and reshapes the conv weights at init.
The DSpark drafter (`dspark_qwen3`) also loads with no renames: its mask
token's embedding is read from the drafter's own `embed_tokens.weight`, on
the host.

## Export

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 ./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 --prefer-module-v3 \
  --quantization-encoding float4_e2m1fnx2 --kv-cache-format float8_e4m3fn \
  --devices gpu:0,1 --max-batch-size 128 --max-length 32768 \
  --max-batch-input-tokens 8192 --enable-structured-output \
  --output ~/artifacts/nemo-nvfp4-tp2.m
```

Pass `--devices gpu:0` for TP1.

## Serve

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 ./bazelw run --config=release //max/mach:run -- release \
  --model-id nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
  --weights <checkpoint snapshot> --model ~/artifacts/nemo-nvfp4-tp2.m \
  --device-graph-capture --enable-chunked-prefill --address 0.0.0.0:50051
```

The engine reads the devices, sizing and KV format from the artifact.
[Overlap scheduling](../overlap-scheduling.md) is on by default.

Front it with the orchestrator in `auto` tokenizer mode with
`--format-spec nemotron_3_5`. Its calls and reasoning channel are Qwen3.5's,
but its template closes reasoning with `</think>\n` before a call and a bare
`</think>` before an answer, not Qwen's `</think>\n\n`. Under `qwen3_5` the
tool grammar forces that second newline, which pushes the model into newline
runs and dropped `<tool_call>` openers on agent traffic (MXSERV-884). See
[orchestrator serving](../orchestrator-serving.md).

## DSpark

Export with the `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark`
drafter to add a `spec_decoder` graph:

```bash
--draft-model-path <drafter snapshot> --speculative-method dspark --num-speculative-tokens 7
```

and serve with `--spec-model-path <drafter snapshot>`. K is 7: each block of 8
holds the anchor, which drafts nothing, and 7 drafts. As in MAX's
`lightning_nvfp4_dspark.yaml` recipe, the target's KV cache is FP8 and the
draft's stays BF16. The draft cache is a replayed window of the drafter's
`swa_window_size`: a prefix hit needs only the part of that window that ends at
the prompt end ([sliding window](../kv-sliding-window.md)). Without
`--per-row-verify`, the artifact path verifies all 7 drafts at every batch size
and runs a batch with a prompt as a context step; see
[speculative decoding](../speculative-decoding.md#serving-from-a-pipeline-artifact).

Add `--per-row-verify` with a width list and an adaptive minimum batch size,
such as `--num-speculative-tokens 3,5,7` and
`--adaptive-speculative-min-batch-size 12`, to verify a per-row prefix of the
drafts the graph picks from per-position confidence scores; the export is
refused without a width below K. Each score is the top token's log-odds of the
drafter's corrected logits: the target head's logits plus the Markov bias. The
draft kernel computes it beside the draft's argmax in the same scan; for a row
whose sum has a finite maximum it equals `top_token_logit` of the same float32
sum. The fused kernel scores a row whose sum holds +inf as +inf. See
[per-row verify](../speculative-decoding.md#per-row-verify).

## Limits

- MAX's recipe runs an unscaled FP8 cache, and the checkpoint's `k_scale` and
  `v_scale` are not applied.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) — the
  artifact path behind Nemotron's KV format.
- [Recurrent state](../recurrent-state.md#state-pools) — the Mamba-2 conv
  window and SSM state.
- [Speculative decoding](../speculative-decoding.md) — the DSpark block and
  its draft width.
- [Orchestrator serving](../orchestrator-serving.md) — the `nemotron_3_5`
  format spec.
