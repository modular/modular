# Beam

Mach serves `reflection/Beam-1.0-501B-A23B-NVFP4` from a `max export`
pipeline artifact of MAX's ModuleV3 `BeamForCausalLM_ModuleV3` architecture,
through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
It has no model registry entry: the artifact records every model fact the
engine needs. It serves on four B200 GPUs with attention TP4 and the routed
experts EP4 at DP1, with or without the checkpoint's
[DFlash2 drafter](#dflash2).

Beam is a hybrid-attention NVFP4 MoE. Every sixth layer, and the last,
attends over the whole context without positional encoding; the others attend
inside a 512-token window with RoPE. Layers 0-2 have a dense bf16 MLP; every
other layer has 256 NVFP4 routed experts, top-8, and no shared expert.

|                  | 1.0                                                                |
|------------------|--------------------------------------------------------------------|
| Layers           | 52: 9 full, 43 windowed                                            |
| Hidden           | 5120                                                               |
| Query / KV heads | 48 / 8, `head_dim` 128                                             |
| Experts          | 256 routed top-8                                                   |
| Vocabulary       | 151,936 rows, 151,681 ids                                          |
| Context          | 1,048,576 (`max_position_embeddings`); the dKV runs export 262,144 |
| Weights          | about 294 GB                                                       |

## What is supported

- TP4 attention and EP4 experts at DP1 (`--devices gpu:0,1,2,3 --ep-size 4`
  at export), the only layout validated.
- DFlash2 block drafting at K = 7.
- Device graph capture, prefix caching, chunked prefill and overlap.
- Text only.

## State and KV

The KV cache has two groups: 43 windowed layers with a 512-token window, then 9
full-attention layers, 8 KV heads at `head_dim` 128, two per device at TP4, on
128-token pages. The target's cache serves bf16 or FP8
(`--kv-cache-format float8_e4m3fn` at export); the drafter's stays bf16.

## Weights

The decoder loads the checkpoint through `beam_weight_rules`
(`beam_modulev3/weight_adapters.py`): the rules strip `model.` and rename the
router weight `mlp.gate.weight` to `mlp.gate.gate_score.weight`. The NVFP4
scales are modelopt's multiplicative ones, MAX's own convention, so every
tensor loads as stored. The DFlash2 drafter's checkpoint already names its
module's parameters, so `dflash2_beam_weight_rules` maps it with no rule.

The tokenizer's 151,681 ids leave 255 padding rows in `lm_head` that the graph
does not mask. Export with `--enable-structured-output`: the grammar bitmask
the artifact then records keeps those rows out of sampling and, with DFlash2,
out of verification.

## Export

The sizing below is the mach-ci smoke row's (`_BEAM_1_0_NVFP4` in
`max/tests/integration/accuracy/smoke_tests/internal/mach_variants.py`).

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path reflection/Beam-1.0-501B-A23B-NVFP4 --prefer-module-v3 \
  --quantization-encoding float4_e2m1fnx2 \
  --devices gpu:0,1,2,3 --ep-size 4 \
  --max-batch-size 32 --max-length 16384 --max-batch-input-tokens 8192 \
  --kv-cache-format bfloat16 --enable-structured-output \
  --output ~/artifacts/beam.m
```

## Serve

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id reflection/Beam-1.0-501B-A23B-NVFP4 \
  --weights <checkpoint snapshot> --model ~/artifacts/beam.m \
  --device-graph-capture --address 0.0.0.0:50051
```

The engine reads the devices, the expert-parallel layout, the sizing, the KV
format and the sampler from the artifact; do not pass `--devices`, `--ep`,
`--ep-init-mef` or `--sampler`. The windowed cache needs chunked prefill, which
is on by default. Add the overlap helpers to serve with `--overlap`
([overlap scheduling](../overlap-scheduling.md)).

Front it with the orchestrator in `universal` tokenizer mode, the path for
Beam's chat template, with `--format-spec beam`: it splits the reasoning out of
`content`, reads tool calls, and holds a turn rendered from the chat template
to Beam's Harmony grammar; see
[orchestrator serving](../orchestrator-serving.md).
`utils/mach-serve.sh reflection/Beam-1.0-501B-A23B-NVFP4` exports and serves
exactly what the mach-ci smoke row does.

## DFlash2

The drafter is `reflection/Beam-1.0-501B-A23B-DFlash2`. It was trained at
block 16 and serves at the model card's block of 8, the anchor and K = 7
drafts. Add it to the export, and widen the compiled input capacity by an
8-wide block per batch row while keeping the scheduler's prefill budget at
8192 (8192 + 8 × 32 = 8448):

```bash
  --max-batch-input-tokens 8448 --prefill-token-budget 8192 \
  --draft-model-path <drafter snapshot> --speculative-method dflash2 \
  --num-speculative-tokens 7
```

The expert-parallel dispatch is sized at the compiled capacity, so it has to
hold a full batch of draft rows beside the prefill chunk. `max export` picks
the fused spec graph itself, and the fused graph samples, so the artifact has
no separate sampler graph; it still takes the grammar bitmask.

Serve with the drafter and mixed verify:

```bash
  --spec-model-path <drafter snapshot> --enable-spec-decode-mixed-batches
```

Without mixed verify, every prefill chunk runs as its own step and stalls every
decoding request; with it, the decode rows verify their drafts in the same step
as the chunk
([mixed verify](../speculative-decoding.md#in-flight-batching--spec)). Every
Beam turn carries a Harmony grammar, so a mixed step carries grammar rows. The
mach-ci smoke row is `_BEAM_1_0_NVFP4_DFLASH2` in the same `mach_variants.py`.

## dKV

The dKV store geometry and the attach, restore, recall and load runs are
a dated record: [Beam dKV measurement record](../internal/beam-dkv-2026.md).

### dKV limits

See [dKV limits](../internal/beam-dkv-2026.md#dkv-limits).

## Verification

Earlier runs served the registry path, which this artifact path replaces; the
artifact path has its own smoke rows, and the numbers below are not yet
re-measured on it.

- The full 52-layer checkpoint at TP4/EP4 with bf16 KV, behind the
  orchestrator's `universal` chat path and `--format-spec beam`, scored
  133/133 on beam-verifier, greedy and at temperature 0.7, top_p 0.99.
- On a 6-layer slice (layers 0-5, all 256 experts) at TP4/EP4, greedy decoding
  was token-identical to `max serve` for 5 prompts x 32 tokens, and the logits
  bit-identical at the 39 decode steps where both engines saw the same inputs.
- With DFlash2 on a multi-turn workload with long cached prefixes at
  concurrency 16 (FP8 KV), mixed verify cut p50 TPOT from 9.17 to
  8.27-8.43 ms and raised output throughput 6-8%, with p90 TTFT 462 to
  513-529 ms. Capping a mixed step's prompt tokens at 2048 or 4096 lowered
  throughput and raised p90 TTFT.

## Limits

- TP4 attention + EP4 experts at DP1 only, on four B200s.
- Expert parallelism uses the P2P backend: the MoE layers reduce-scatter the
  attention output over the tokens and each device routes its own rows, so
  `--ep-use-allreduce` is refused.
- Text only.
- DFlash2 at K = 7 only.
- A local prefix hit can give different greedy tokens once the request that
  computed the prefix has decoded about a page past it, on either boot and
  with dKV on or off (SERVOPT-1775); see [dKV limits](#dkv-limits).
- dKV is measured against a co-located store only; see
  [dKV limits](#dkv-limits).
- A pretokenized prompt is read but not constrained, so `response_format`, a
  required or named `tool_choice`, strict tools and `parallel_tool_calls:
  false` are refused for it.
- A request whose tools are too large for the planner to fold, or whose
  grammar the engine cannot compile, is served without a grammar when it
  promises nothing a grammar alone keeps, and refused otherwise.
- Under a best-effort tool-call policy, a strict tool whose schema the grammar
  cannot hold is served with what it holds, and the loss is reported.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) — the
  artifact path behind Beam's EP init and sampler.
- [KV cache](../kv-cache.md) — the windowed and full paged groups.
- [dKV](../dkv.md) — the external tier, its store key and its data plane.
- [Speculative decoding](../speculative-decoding.md) — DFlash2 drafting and
  mixed verify.
- [Expert parallelism](../expert-parallelism.md) — the P2P dispatch Beam's
  export uses.
