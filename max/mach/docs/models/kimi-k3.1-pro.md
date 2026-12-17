# Kimi K3.1 Pro

Mach serves `moonshotai/Kimi-K3.1-Pro` from a `max export` pipeline artifact
of MAX's ModuleV3 `kimi_k31_modulev3_arch` architecture (the
`kimi_k3_modulev3` package), through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)),
exactly as [Kimi K3](kimi-k3.md) does. It has no model registry entry. The
artifact records every model fact the engine needs: the three KV cache leaves
and the KDA state pools, with each cache's own page geometry.

K3.1 Pro is Kimi K3 post-trained with one architecture change: each of the 24
full-attention layers is now a **gated DSA** layer — K3's gated NoPE MLA plus a
lightning indexer that picks the top 2048 KV positions per query. Everything
else is K3: 93 layers (69 KDA, 24 latent attention), 896 routed experts with 16
active, MXFP4 routed experts, bf16 elsewhere, q-lora 1536, kv-lora 512, 96
query heads, 1M-token positions. Its indexer is 32 heads of 128, selecting the
top 2048 positions with `index_rope_dim` 0, and the scoring itself is MAX's
indexer (`deepseekV3_2_modulev3`), not this page.

## Export

Three shapes: TP8, TP8 with the DSpark drafter, and DCP8 with the target alone
(a DSpark pairing is refused at a decode context parallel degree above one).
Every one is the same `max export` with `--prefer-module-v3`, the FP8 latent
cache K3's serving recipe uses, and the 32k operating shape.

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path moonshotai/Kimi-K3.1-Pro --trust-remote-code \
  --prefer-module-v3 --devices gpu:0,1,2,3,4,5,6,7 \
  --quantization-encoding float4_e2m1fnx2 --kv-cache-format float8_e4m3fn \
  --max-batch-size 32 --max-length 32768 --max-batch-input-tokens 8192 \
  --enable-structured-output \
  --output ~/artifacts/kimi-k31-tp8.m
```

As for K3, the checkpoint's tokenizer is its own Python, so the export takes
`--trust-remote-code`.

No `--max-batch-total-tokens` is passed: every attention layer is gated sparse
DSA, so the graph plans no dense one-shot MLA prefill window and the export
records no cap. The engine caps each prefill step at its own budget
([MLA prefill context budget](../scheduling.md#mla-prefill-context-budget)),
and only the DSpark pairing sizes a plan cap, for its dense drafter.

- `--quantization-encoding float4_e2m1fnx2` keeps the checkpoint's own MXFP4
  routed experts; a bf16 dequantization of this checkpoint does not fit eight
  MI355X.
- The DSpark pairing adds its drafter and its width, keeping the same FP8
  latent cache as the target:
  `--draft-model-path <Inferact/Kimi-K3.1-Pro-DSpark-preview snapshot>
  --speculative-method dspark --num-speculative-tokens 7
  --draft-proposal sampled`. K3.1's draft checkpoint ships no
  `embed_tokens.weight`, so its block embeds through the target's frozen
  table; everything else about the pairing is K3's
  ([K3's DSpark](kimi-k3.md#dspark)). The drafter's own MLA plan cap is sized
  for the widest batch either way: the fold gate sees the block call's whole
  `2 * block_size + 1`-row window, so a served width of 4 or more never folds
  into an unsized plan, and where the fold does serve the verify the plan is
  never read.
- The DCP8 build adds `--decode-context-parallel-degree 8`: each rank holds its
  share of every KV page and the group merges its partial attentions. It serves
  the target alone — a DSpark pairing keeps a whole cache on every rank, so
  `max export` refuses that combination by name.
- `--max-batch-input-tokens 8192` is the MegaFFN workspace's compiled budget,
  and a step wider than it dies at launch.

## Serve

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 ./bazelw run --config=release //max/mach:run -- release \
  --model-id moonshotai/Kimi-K3.1-Pro --weights <checkpoint snapshot> \
  --model ~/artifacts/kimi-k31-tp8.m --no-device-graph-capture \
  --address 0.0.0.0:50051
```

Device graph capture stays off until the grouped expert matmul is capture-safe
on CDNA4: every smoke row and the weekly cell serve this checkpoint with
`--no-device-graph-capture`. The DCP8 build also serves with
`--enable-chunked-prefill`, as its smoke row does.

The artifact takes the place of the device, sizing, KV and speculative flags
(`--devices`, `--max-batch-size`, `--kv-cache-dtype`, `--num-speculative-tokens`
and the rest are refused beside it). It records the eight devices, TP8 or DCP8,
the batch and prefill sizes, each cache's dtype and page, and the spec settings;
the engine reads them and nothing else. The DSpark pairing adds
`--spec-model-path <the drafter snapshot>`, which is the same directory the
export named.

Two knobs size the KV memory, as K3's do: as a model far past Gemma-4-31B,
K3.1 runs with `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85`, the
memory manager's budget as a percentage of the memory free at init, and
`--device-memory-utilization` (default `0.95`) bounds the fraction of that
managed memory the process may occupy. The pool is what is left after the
weights, the measured peaks and the 1 GiB margin, in one arena holding the
latent, the indexer's keys and scales, the conv and recurrent pages and the
spec ring ([GPU memory](../gpu-memory.md), [KV cache](../kv-cache.md),
[recurrent state](../recurrent-state.md)).

## What the artifact records

| Record                                                     | Where                                         | What it does                                                                                                                                                                                                                                                                                                                                                                                                       |
|------------------------------------------------------------|-----------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `context_parallel` `{degree, interleave}`                  | the `attn` and `indexer` caches of a DCP8 run | Each rank holds a share of the scheduler page (`page_size / degree` slots) and the group merges partial attentions; a TP8 build records none.                                                                                                                                                                                                                                                                      |

The engine refuses, before it allocates:

- a cache whose storage dtype the engine does not serve, whose slots do not
  divide its device page, or that splits its positions without keeping one slot
  a token (a scratch leaf, or a page wider than its slots).

The 96 query heads one DCP8 rank carries are not an engine limit: a cache wider
than one kernel head group derives, and the decode kernels split it
(`an_mla_cache_wider_than_one_head_group_derives` in
`max/mach/crates/engine-kv/src/kv_tree.rs`).

## Operating shape

32k context at batch 32, on eight MI355X. 131k at batch 32 does not fit the
capture-time memory budget today, so the export above stays at 32768; a longer
context is a re-export at the same batch and a re-check of the pool's huge-page
headroom, not a flag.

## Verification

There is no engine-executor fixture for this model: the crate carries none per
model, and the row that exercises the artifact path is the smoke variant
`moonshotai/Kimi-K3.1-Pro` in
`max/tests/integration/accuracy/smoke_tests/internal/mach_variants.py` (TP8,
TP8 with the drafter, and DCP8 with the target alone), besides the weekly
MI355X benchmark cell. MAX's side is pinned by
`max/tests/integration/architectures/kimi_k3_modulev3/
test_kv_cache_records.py` for the recorded leaves and by
`dspark/test_config.py` for the drafter's leaf and plan cap. GPU numerics —
the DSA parity gates, the indexer key store and the spec pairing — live in
`max/tests/integration/architectures/kimi_k3_modulev3/` and run on the box.

## Limits

- TP8 only, on MI355X, as K3: the 96 MLA query heads need at least two
  devices and the checkpoint needs eight.
- No disaggregated role: the engine refuses a P/D role on an artifact whose
  recurrent state a prefix resumes from.
- The DCP8 build's head split is CPU-covered only, by
  `an_mla_cache_wider_than_one_head_group_derives`; the build itself has an
  eight-GPU smoke row and a DCP2 parity test (see
  [Verification](#verification)).
