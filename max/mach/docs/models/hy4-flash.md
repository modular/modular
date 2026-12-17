# Hy4-flash

Mach serves `tencent/Hy4-flash` from a `max export` pipeline artifact of MAX's
`HYV4FlashForConditionalGeneration_ModuleV3` architecture, through
`engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
The artifact records the decoder, the KV cache
and how the checkpoint's weights load. The architecture serves text in
bfloat16 on one device or tensor parallel over two or four, and at TP4 with
its [DFly](#dfly) drafter. The FP8 checkpoint, `tencent/Hy4-flash-FP8`, serves
at TP1 and TP4 ([FP8 checkpoint](#fp8-checkpoint)). The vision tower is not
built yet; the checkpoint has no MTP layer.

Hy4-flash is a 42-layer MoE with MLA attention over a 576-wide latent in every
layer. Twelve layers are `deepseek_sparse_attention` (32 query heads, a
compressed indexer); thirty are `sliding_attention` (64 query heads, a
512-position window). It also has hyper-connection residual streams,
sandwich norms, learned attention sinks, a latent MoE (512 routed experts,
top-16, a 1536-wide latent), and an Engram memory on four layers.

|             | Hy4-flash                      | 6L fixture                    |
|-------------|--------------------------------|-------------------------------|
| Layers      | 42: 12 DSA, 30 sliding-window  | 6: 3 DSA, 3 sliding-window    |
| Hidden      | 3072                           | 3072                          |
| Query heads | 32 (DSA), 64 (sliding-window)  | 32 (DSA), 64 (sliding-window) |
| Experts     | 512 routed top-16, 1 shared    | 64 routed top-16, 1 shared    |
| Engram      | 4 layers, four 31.7 GB tables  | 1 layer, one 31.7 GB table    |
| Vocabulary  | 120,832                        | 120,832                       |

## KV cache

Four caches and five pool leaves, because the pooled FP8 cache keeps its scales
in a leaf of its own. Page size 128 at TP1.

| Cache               | Layers | Row               | `window_size` | Slots per page | Bytes per page per device |
|---------------------|-------:|-------------------|--------------:|---------------:|--------------------------:|
| `dsa_latent`        |     12 | 576 bfloat16      |          none |            128 |                 1,769,472 |
| `swa_latent`        |     30 | 576 bfloat16      |           512 |            128 |                 4,423,680 |
| `index_pool`        |     12 | 128 float8_e4m3fn |          none |             32 |                    49,152 |
| `index_pool` scales |     12 | 1 float32         |          none |             32 |                     1,536 |
| `index_token_key`   |     12 | 128 bfloat16      |             4 |            128 |                   393,216 |

The indexer pools every four tokens into one FP8 key with a scale, so an
`index_pool` row holds a quarter of a key and a page holds 32 slots.
`index_token_key` keeps the newest four token keys, which finish the group that
is still filling. A window of 4 reserves two pages per request, and a prefix
hit lands on a page boundary, so no hit needs those keys.

Both index caches are recorded as `mla` with no dispatch kind, so the tree
keys nothing for them. The latent leaves do not set `sparse_indices_stride`, as
Hy4-preview does not, which keeps MAX's sparse dispatch key the one Mach ports.

## Capture

The pooled scorer sizes its arm from the host cache bound, and its top-k takes
one select up to 2,048 pool columns (8,192 tokens at four tokens per pool) and
others past that. MAX's `dsa_indexer` dispatch kind keys an unpooled
indexer's captures on that select; no kind keys a pooled one yet, so a
captured step past that edge can freeze a different select than eager. Compare
captured and eager greedy text on prompts past 8,192 tokens before serving
with capture.

## Engram and overlap

The model reads the two tokens before each request's chunk to hash its
n-grams. In an artifact that is the engine's `lookback_tokens` field, a device
input, and a plain decoder that reads it refuses overlap scheduling, so serve
with `--no-overlap`. Mach stages `-1` before the start of a sequence, which the
kernel reads as the padding token.

The four Engram tables are 31.7 GB each in bfloat16. The architecture declares
them as `static_buffers` pinned in host memory, which a `static_init` graph
fills once at startup from the checkpoint, so no GPU holds them. The gather
kernel reads each row from host memory and snaps it to E4M3 as the reference
does.

## Tensor parallelism

The checkpoint is about 440 GB in bfloat16, so it serves on four B200s as one
tensor-parallel graph. Attention splits by head: 8 query heads per device in a
DSA layer and 16 in a sliding-window layer. Every device keeps the whole latent
cache and runs the whole indexer, so the KV pool does not shrink with the
device count. The routed experts split by width: every device holds all 512
experts at a quarter of their 1536-wide intermediate, its gate and up rows and
the matching down columns. The shared expert and the dense MLP split the same
way, and `lm_head` splits by vocabulary row. Each attention block and each MLP
block ends in one all-reduce. The embedding, the routers, the latent
projections, the Engram blocks and the norms stay replicated, and every device
reads the one pinned copy of the Engram tables.

The expert stacks load on the host and each device takes its slice during
model init, because a plain split of the fused gate/up axis would give a device
gate rows without their up rows. Eight devices would leave 4 DSA heads each,
which the SM100 sparse MLA kernels refuse.

## FP8 checkpoint

`tencent/Hy4-flash-FP8` stores the routed experts, and on layers 1 to 41 the
attention's `q_b_proj`, `o_proj` and `linear_gate`, as E4M3 weights with one
bfloat16 scale per 128x128 block; everything else is as in the bfloat16
checkpoint, the Engram tables included. Export it with
`--quantization-encoding float8_e4m3fn`; the model checks the encoding against
the checkpoint's quantization config and refuses a mismatch. The model
declares the scales in
bfloat16, as the checkpoint stores them, and its init graph casts them to the
float32 the matmuls read. Under tensor parallelism each FP8 weight splits with
its scale grid, the attention projections by head and the experts by width,
which lands on whole 128-row blocks at TP4. The weights take 41,060 MiB a GPU
at TP4, and 152,674 MiB on one B200, which leaves a 10.6 GB KV pool.

## DFly

The checkpoint ships a DFly drafter, `model.dfly_layers.*`: five dense DSA
layers that draft a block of six, the committed token and five mask slots, in
one pass, and a head that corrects each slot with the token drawn before it.
The drafter runs on the shared DFly2 module, as the other DFly2 models do.
Each draft layer reads one target DSA layer's latent cache (layers 25, 29, 33,
37 and 41) at the positions that layer's indexer selected for the last
committed token. The drafter keeps no cache of its own: it writes its block
into the target's `dsa_latent` pages past the committed length, which the next
verify overwrites. Its weights load from the target's checkpoint, so the
engine needs no `--spec-model-path`. A smaller `--num-speculative-tokens`
runs a shorter block, the committed token and that many mask slots, which fits
the positions the target's pages reserve. Add to the export:

```bash
--speculative-method dfly --num-speculative-tokens 5 --draft-proposal sampled
```

and serve as without it, `--no-overlap` included. The artifact records a block
proposer at K = 5: every verify step checks five drafts in six rows, and the
scheduler reserves the block's six positions past them.

Mixed verify is opt-in: add `--enable-in-flight-batching`. At TP4 the decode
rows verify their drafts in the same step as a prompt chunk, with overlap off as
the Engram lookback requires
([mixed verify](../speculative-decoding.md#in-flight-batching--spec)). Boot
refuses the flag, overlap or not, on an artifact whose `engine_config` does not
record `verify_takes_prefill_rows`: re-export it to a new `--output`, or with
`--overwrite`, before adding the flag. Without the flag, such an artifact
serves as before. The export's 8,192-token batch context cap also counts the
decode rows' context before a prompt chunk joins, so with the flag on prompts
wait longer to start: on the 1k agentic load at 10 concurrent requests, TTFT
p50 rises from 55 ms to 4.1 s.

At TP4 on four B200s, with the serve smoke test's export (8,192 tokens, batch
64, 4,096 batch input tokens) and capture on:

| Check                                                      | Mach                      | vLLM, TP4                        |
|------------------------------------------------------------|---------------------------|----------------------------------|
| gsm8k_cot_llama, 320 questions, temperature 0, `no_think`  | 0.9594 ± 0.0111 with DFly | 0.9531 with DFly, 0.9625 without |
| Acceptance length on that eval, bonus included             | 4.22                      | 4.12                             |
| Decode tok/s per user at concurrency 1, 24 gsm8k questions | 282 with DFly, 77 without |                                  |

Mach's acceptance length averages each verify step's per-row mean, where vLLM
weights every draft. At concurrency 1 the two agree; there it is 3.87.

## Commands

The 6L fixture on one GPU. Give it a model id that differs from the source
repo, and keep `tokenizer.json` beside the weights, since the grammar
vocabulary is read from it.

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path ~/fixtures/Hy4-flash-6L-64E --devices gpu:0 \
  --prefer-module-v3 --max-batch-size 8 --max-length 8192 \
  --max-batch-input-tokens 4096 --kv-cache-page-size 128 \
  --enable-structured-output \
  --output ~/artifacts/hy4-flash-6l.m

./bazelw run --config=release //max/mach:run -- release \
  --model-id modular/Hy4-flash-6L-64E --weights ~/fixtures/Hy4-flash-6L-64E \
  --model ~/artifacts/hy4-flash-6l.m --address 0.0.0.0:50051 \
  --no-overlap --device-graph-capture --enable-chunked-prefill \
  --enable-prefix-caching
```

This export stops at 8,192 tokens, where the pooled indexer still takes one
select, so its captured steps run the select eager runs. A longer export needs
the check in [Capture](#capture) first.

The checkpoint at TP4 on four B200s, as the serve smoke test runs it.
`$SNAPSHOT` is the downloaded snapshot directory.

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path $SNAPSHOT --devices gpu:0,1,2,3 \
  --prefer-module-v3 --quantization-encoding bfloat16 \
  --max-batch-size 64 --max-length 8192 --max-batch-input-tokens 4096 \
  --enable-structured-output \
  --output ~/artifacts/hy4-flash-tp4.m

./bazelw run --config=release //max/mach:run -- release \
  --model-id tencent/Hy4-flash --weights $SNAPSHOT \
  --model ~/artifacts/hy4-flash-tp4.m --address 0.0.0.0:50051 \
  --no-overlap --device-graph-capture --enable-chunked-prefill \
  --enable-prefix-caching
```

The FP8 checkpoint at TP4 on four B200s, as its smoke run served it.
`$SNAPSHOT` is the downloaded snapshot directory; `--devices gpu:0` serves it
on one.

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path $SNAPSHOT --devices gpu:0,1,2,3 \
  --prefer-module-v3 --quantization-encoding float8_e4m3fn \
  --max-batch-size 64 --max-length 8192 --max-batch-input-tokens 4096 \
  --enable-structured-output \
  --output ~/artifacts/hy4-flash-fp8-tp4.m

./bazelw run --config=release //max/mach:run -- release \
  --model-id tencent/Hy4-flash-FP8 --weights $SNAPSHOT \
  --model ~/artifacts/hy4-flash-fp8-tp4.m --address 0.0.0.0:50051 \
  --no-overlap --device-graph-capture --enable-chunked-prefill \
  --enable-prefix-caching
```

Front any of them with the orchestrator:
`--format-spec hy_v4 --response-format-schema-hint=false`. The text parsers,
the format spec and the stop token (120025) are Hy4-preview's: the two
tokenizers agree on every id they use.
