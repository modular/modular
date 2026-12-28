# LFM3

Mach serves `LiquidAI/LFM3-1.7B` from MAX's canonical ModuleV3
`Lfm3ForCausalLM` pipeline artifact through `engine-executor`. The artifact
records its named inputs, weight loader, KV caches and convolution state.

LFM3 has 24 layers: 13 gated short convolutions, 5 grouped-query attention
layers over a 256-token window and 6 with full attention. Every attention
layer has 4 KV heads of 128. The embedding is tied to the output projection.

## State and KV

- **KV cache.** The named tree declares the windowed group first: 5 layers
  with a 256-token window, then 6 full-attention layers, page size 128. Each
  paged record has eight fields, including `mixed_step_split`.
- **Convolution state.** The `conv_state` recurrent leaf records one BF16
  `[2048, 6]` window per request and convolution layer. Its inputs are the
  pool and `[13, batch]` live row IDs. One request costs 312 KiB across the
  13 layers; see [recurrent state](../recurrent-state.md#state-pools).
- **Prefix caching.** The convolution window is the entire recurrent state.
  The generic cache checkpoints and restores that leaf with a cached prefix;
  it must also retain the same behavior across chunked prefill and reset.

## Weights

The module declares the checkpoint's names and tensor storage directly.
`lfm3_weight_rules()` is an identity transform, serialized in the artifact's
`weight_loader`; it neither renames nor transforms bytes. Real-checkpoint audits
of the pinned Chat and Base revisions validated their BF16 weight names and
identity loading. The registration test checks decoder registration and weight
rule selection; the graph-input tests check the config-derived input tree.
These tests do not audit real checkpoint weights.

## Export

The explicit recipe pins length 8192, BF16 weights/KV, page 128,
capture and overlap off, chunked prefill on, and 60% memory utilization.
Smoke and weekly serving benchmarks use each server's default batch sizing.
Both published checkpoints advertise 262144-token context.

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --config-file max/pipelines/architectures/lfm3/recipes/lfm3_1_7b_bf16_1x_b200.yaml \
  --enable-structured-output --output ~/artifacts/lfm3.m
```

The generated graph-input snapshot records the config-derived decoder tree:
tokens, row offsets, `logit_rows`, both paged KV groups, and the convolution
state pool and live row IDs. A `last` export derives its rows in the graph and
drops `logit_rows`. Mach's generic planner reads the same contract.

## Serve

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id LiquidAI/LFM3-1.7B --weights <checkpoint snapshot> \
  --model ~/artifacts/lfm3.m --device-memory-utilization 0.6 \
  --max-new-tokens 8192 --enable-chunked-prefill \
  --address 0.0.0.0:50051
```

Device and sizing settings come from the artifact; do not pass `--devices`.
Do not add `--device-graph-capture` or overlap flags to this recipe.

Front it with the orchestrator in `auto` or `universal` tokenizer mode with
`--format-spec lfm3`. The Universal path renders the checkpoint's own chat
template. See [orchestrator serving](../orchestrator-serving.md) and
[serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact).

## Limits

- The text recipe is BF16 on one GPU, without pipeline parallelism,
  disaggregation or speculative decoding.
- The artifact path is not qualified against MAX Serve yet: that takes
  matching tokenization and sampling, prefix resume/reset and chunked-prefill
  checks, paired performance and generic fuzz, beside accuracy.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) — the
  artifact path behind LFM3's fixed sizing.
- [Recurrent state](../recurrent-state.md#state-pools) — the conv window and
  the pooled leaf that holds it.
- [KV cache](../kv-cache.md) — the windowed and full paged groups.
- [Orchestrator serving](../orchestrator-serving.md) — the `lfm3` format spec.
