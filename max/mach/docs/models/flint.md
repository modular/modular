# Flint-40B

Mach serves `RecursiveSI/flint` from a `max export` pipeline artifact of
MAX's `FlintForCausalLM_ModuleV3` architecture through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
The artifact carries the model configuration, named inputs, weight rules and
sampler; there is no Mach model registry entry.

Flint is 49 decoder layers in two attention kinds: 14 full-attention layers
(0, 1, then every fourth from 5, and the last) and 35 that attend inside a
513-token window. The no-RoPE layers are the full ones. Layers 0 and 1 are
dense; every other layer is 256 routed experts (top-6, sigmoid scores
renormalized) plus a 1024-wide ungated shared expert. Every layer carries a
learned attention sink, which MAX's graph names `self_attn.sinks` where the
checkpoint names it `softmax_offset`.

|                       |                                                           |
|-----------------------|-----------------------------------------------------------|
| Hidden / intermediate | 2048 / 6144 dense, 512 per expert                         |
| Attention             | 32 query heads, 4 KV heads, `head_dim` 128, learned sinks |
| Vocabulary            | 150,144, untied `lm_head`                                 |
| Weights               | 36,734 tensors, 74.11 GiB bf16                            |
| Context               | 262,144 trained, exported at `--max-length`               |

## State and KV

`hybrid_swa_full_kv_params` declares the windowed child first, so group 0 is
the sliding cache and group 1 the full one. Both are eight-field `paged_kv`
records, including `mixed_step_split`, of 4 KV heads at `head_dim` 128, bf16.

| Group | Layers | Window |
|-------|--------|--------|
| 0     | 35     | 513    |
| 1     | 14     | none   |

## Weights

MAX renames, never transforms: `flint/weight_adapters.py::flint_weight_rules`
moves the flat `model.*` root and the top-level `lm_head` under
`language_model.`, and renames four leaves. The artifact's `weight_loader`
records these rules; `test_weight_adapters` checks the published checkpoint's
complete weight manifest against the initialized model.

## Export

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path RecursiveSI/flint --devices gpu:0 --prefer-module-v3 \
  --quantization-encoding bfloat16 --kv-cache-format bfloat16 \
  --max-batch-size 1 --max-length 8192 --kv-cache-page-size 128 \
  --enable-structured-output --output ~/artifacts/flint.m
```

## Serve

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id RecursiveSI/flint --weights <checkpoint snapshot> \
  --model ~/artifacts/flint.m --device-memory-utilization 0.85 \
  --address 0.0.0.0:50051
```

## Verification

The CPU graph-input snapshot includes Flint's actual config-derived tree:
`tokens`, `input_row_offsets`, `return_n_logits`, then the sliding and full
cache groups. The published-config test pins its vocabulary and stop IDs
`150001`, `150003`, `150005`, `150018`; the weight-rules test checks all
36,734 checkpoint names.

The scheduled smoke matrix runs the BF16 TP1 artifact recipe on one B200, using
the serving defaults for batch capacity. The weekly serving benchmark keeps the
batch-one, 8192-token envelope for MAX Serve and its Mach artifact mirror. These
are new coverage lanes; Flint previously had neither scheduled smoke nor serving
benchmark coverage. Serving validation compares greedy replies token-for-token
against MAX Serve on the same checkpoint with capture disabled.

## Limits

- The supported recipe is BF16 on one device, without pipeline parallelism or
  disaggregation.
- Device graph capture and overlap stay off. Flint's ragged grouped matmul
  cannot be captured: a failed capture leaves the KV arena unable to enqueue
  its page zeros. The artifact boot decodes eagerly by default; do not add
  `--device-graph-capture`. The smoke and benchmark recipes pin capture off
  explicitly instead of relying on the retired registry's model-name blocker.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) — the
  artifact path behind Flint's eager decode.
- [KV cache](../kv-cache.md) — the windowed and full paged groups.
- [Overlap scheduling](../overlap-scheduling.md) — the capture path Flint's
  graph cannot take.
