# Laguna

Mach serves `poolside/Laguna-S-2.1-NVFP4` from a `max export` pipeline
artifact of MAX's `LagunaForCausalLM_ModuleV3` architecture, through
`engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)),
on one B200. It has no model registry entry: the artifact records the device,
the batch envelope, the KV cache, the sampler and, for a speculative export,
the fused DFlash graph. The ModuleV3 architecture is Mach-only, so
`max serve --prefer-module-v3` serves the plain export on Mach through
cascade. `max serve` refuses a speculative method for a Mach-only
architecture, so the DFlash export serves only through `engine-cli` on the
artifact ([Serve](#serve)). MAX's
graph-API architecture is still registered and is what MAX resolves without
`--prefer-module-v3`; Mach does not serve it.

Laguna is a hybrid-attention NVFP4 MoE. Every fourth layer attends over the
whole context; the three between it attend inside a 512-token window. Layer 0
is dense; every other layer is 256 routed experts plus one shared expert.

|                       | S-2.1                       |
|-----------------------|-----------------------------|
| Layers                | 48: 12 full, 36 windowed    |
| Hidden                | 3072                        |
| Query heads per layer | 48 full, 72 windowed        |
| KV heads / `head_dim` | 8 / 128                     |
| Experts               | 256 routed top-10, 1 shared |
| Vocabulary            | 100,352, untied `lm_head`   |
| Weights               | 99.7 GB over 49 shards      |
| Context               | 1,048,576 trained           |

The measured numbers on this page come from the registry boot this artifact
replaced, which served the same MAX graph from gen_mef MEFs. They have not
been re-run on the artifact.

## State and KV

The artifact's `kv_cache` section records the target's two groups in the order
of its KV tree, sliding first, and a DFlash export appends the drafter's. Every
group is 8 KV heads at `head_dim` 128, bf16; page size 128.

| Group | Contents        | Layers | Window |
|-------|-----------------|--------|--------|
| 0     | Target, sliding | 36     | 512    |
| 1     | Target, full    | 12     | none   |
| 2     | DFlash drafter  | 6      | 512    |

## Weights

MAX's weight rules (`laguna_weight_rules`), which the artifact's
`weight_loader` section records, only rename, relabel and drop:

- They strip `model.`, graft the `language_model.` segment the ModuleV3 tree
  nests every weight under, and rename the packed NVFP4 weight
  (`weight_packed`), the router gate, its correction bias and the shared
  expert onto the module's names.
- They relabel a `U8` per-group scale `F8_E4M3` and drop static FP8 KV-cache
  scales. Both are inert on S-2.1: it writes the float scale label already and
  ships no `kv_cache_scheme`.
- The per-tensor global scales keep their names and bytes: S-2.1 stores each
  as an `F32` scalar. compressed-tensors stores the reciprocal of the scale
  MAX's NVFP4 matmul multiplies by, and the graph inverts it in `$init`.

The DFlash drafter loads from its own checkpoint, under the names it ships.

## Export

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path poolside/Laguna-S-2.1-NVFP4 --prefer-module-v3 \
  --quantization-encoding float4_e2m1fnx2 --devices gpu:0 \
  --max-batch-size 128 --max-length 262144 --kv-cache-page-size 128 \
  --max-batch-input-tokens 9216 --prefill-token-budget 8192 \
  --enable-structured-output \
  --draft-model-path <drafter snapshot> --speculative-method dflash \
  --num-speculative-tokens 7 \
  --output ~/artifacts/laguna-s21-dflash.m
```

The artifact holds the fused `spec_decoder` graph, which takes the named
decoder inputs, the drafts and the grammar bitmask, and samples itself, so it
records no separate sampler. The compiled input capacity is the 8,192-token
prefill chunk plus an 8-row block for each of the 128 batch rows.

To export without the drafter, drop the draft flags and
`--prefill-token-budget`, and set `--max-batch-input-tokens 8192`: the
artifact then holds the `decoder` graph and the bitmask sampler.

## Serve

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id poolside/Laguna-S-2.1-NVFP4 \
  --weights <checkpoint snapshot> \
  --model ~/artifacts/laguna-s21-dflash.m \
  --spec-model-path <drafter snapshot> \
  --device-memory-utilization 0.95 \
  --enable-spec-decode-mixed-batches --scheduling-strategy sjf \
  --address 0.0.0.0:50051
```

The engine reads the device, the batch and prefill sizing, the KV cache and the
speculative method from the artifact, and refuses the registry flags that would
restate them (`--max-batch-size`, `--max-seq-len`, `--device`, `--spec`,
`--num-speculative-tokens`). `--spec-model-path` loads the drafter. Serve the
plain export without it. The windowed cache needs chunked prefill, which is on
by default.

`--device-memory-utilization 0.95` is required for the 262,144-token
configuration on a 183 GB B200: the default share leaves too little KV pool
beside the weights for one maximum-length request, and the boot check refuses
that up front rather than failing mid-serve.

In-flight batching lets an arriving prompt join the running decode step;
`--enable-spec-decode-mixed-batches` turns it on. Without it each prompt
prefills in a step of its own while every decoding request waits: on ShareGPT
traffic that left 9% of throughput on the table at 32 concurrent requests and
13% at 64. Serve the plain export with `--enable-in-flight-batching`.

`--scheduling-strategy sjf` halved TTFT p50 on 32k-token prompts at 8
concurrent requests and left ShareGPT throughput unchanged; TPOT p50 on those
long prompts rose 27%.

`--max-new-tokens` is worth setting on the engine: a request that sets no
`max_tokens` takes `engine-cli`'s 256-token default, where legacy MAX Serve
allows the rest of the context.

The smoke row `poolside/Laguna-S-2.1-NVFP4`
(`max/tests/integration/accuracy/smoke_tests/internal/mach_variants.py`)
exports and boots the DFlash artifact at a 32,768-token context. No scheduled
smoke job runs it; `utils/mach-serve.sh poolside/Laguna-S-2.1-NVFP4` serves
the same recipe.

## Speculative decoding

The vendor's `poolside/Laguna-S-2.1-DFlash-NVFP4` drafter taps six target
layers and drafts in blocks. It was trained at block 16, but the fused graph's
block is `K + 1`, and its model card pairs the block of 8 with the NVFP4
target, so K is 7, which is also the export's default. The fused graph
verifies, samples and drafts in one forward; see
[serving from a pipeline artifact][spec-artifact].

[spec-artifact]: ../speculative-decoding.md#serving-from-a-pipeline-artifact

The export records that a verify step takes prompt rows, so
`--enable-spec-decode-mixed-batches` verifies a batch's decode rows beside its
prompt chunk.

## Tool calling and reasoning

The artifact stores the `laguna` format spec. Front the engine with the
orchestrator in `universal` tokenizer mode with `--format-spec laguna`; see
[orchestrator serving](../orchestrator-serving.md). S-2.1 enables reasoning by
default. This spec targets S-2.1; verify token IDs, special-token
classifications, and reasoning defaults before using another checkpoint.

Laguna's argument delimiters are ordinary text. The planner drops positive
`minLength` constraints and `maxLength` constraints above 87 on bare string
arguments, and reports those drops. Strict or named tool requests that lose a
constraint are rejected. `ArgumentMarkers` in `formatspec` documents the
mechanism.

## Benchmarking

Mach serves with prefix caching on; MAX Serve leaves it off unless
`--enable-prefix-caching` is passed. The reuse is not bit-exact, so the same
prompt at temperature 0 can decode differently warm than cold, and on a
tool-call turn that can change what the model asks for. Compare engines on
tool-call behavior only with the cache in the same state on both sides: pass
`--no-enable-prefix-caching` to the Mach engine, or `--enable-prefix-caching`
to MAX Serve.

## Verification

### Fuzzing

The S-2.1 fuzz lane's configuration and results are a dated record:
[Laguna fuzzing record](../internal/laguna-fuzzing.md). It ran on the registry
boot.

## Limits

- Single device only.
- Text only.
- The batch of 128 holds only on short contexts: on the registry boot the bf16
  KV pool, 4% smaller beside the drafter, filled before 128 sequences once
  their mean context passed about 6,200 tokens, and the engine then admitted
  fewer.
- DFlash is checked at K = 7 only.
- Only S-2.1 has a format spec. `poolside/Laguna-M.1-NVFP4` loads through the
  same rules but has a different KV shape and is unchecked on Mach.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) —
  what the engine reads from the artifact.
- [KV cache](../kv-cache.md) — the sliding and full paged groups.
- [Speculative decoding](../speculative-decoding.md) — the fused graph and
  mixed verify.
- [Tool calling](../tool-calling.md) — the `laguna` format spec and its
  argument rules.
- [Reasoning](../reasoning.md) — the reasoning channel and its defaults.
- [Benchmarking](../benchmark.md) — the prefix-cache caveat when comparing
  engines.
