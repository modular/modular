# DeepSeek-V4.1-Flash

DeepSeek's MXFP4 release `deepseek-ai/DeepSeek-V4.1-Flash-1017` and NVIDIA's
NVFP4 quantization of it, `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4`, serve from
their `max export` pipeline artifact, which production deploys
([Serve from the artifact](#serve-from-the-artifact)). They have no registry
entry.

The model has 40 trunk layers with sliding-window attention plus a compressor
(ratio 2 or 1) and an indexer on most of them, mHC residual streams, a
384-expert top-6 MoE, and two Engram layers. The artifact also takes images
([Images](#images)).

## Serve from the artifact

Export the checkpoint on the GPUs that serve it, DP4 attention and EP4
experts on four B200s:

```sh
./bazelw run //max/python/max/_entrypoints:pipelines -- export \
  --model-path <checkpoint> --devices gpu:0,1,2,3 \
  --data-parallel-degree 4 --ep-size 4 \
  --prefer-module-v3 --enable-structured-output \
  --max-length 1048576 --kv-cache-page-size 128 \
  --max-batch-size 32 --max-batch-input-tokens 8224 \
  --speculative-method dspark --num-speculative-tokens 5 \
  --draft-proposal sampled \
  --output <dir>/model.m
```

and boot it with `engine-cli --model <dir>/model.m --model-id <checkpoint>
--weights-path <checkpoint> --spec-model-path <checkpoint>`. The artifact
records the devices, the DP/EP layout, the batch envelope (per replica), the
length, the page size, the fused `DSpark` graph at K = 5, the sampler, the
vision and `vision_preprocess` graphs and the overlap helpers, and the boot
refuses the registry flags that would restate them (`--devices`, `--ep`,
`--spec`, `--max-batch-size`, `--vision-mef-path`, `--overlap-*-mef`, ...; see
`HONORED` in `max/mach/crates/engine-cli/src/artifact.rs`). `--model-id` only
labels the boot. `--max-batch-input-tokens` is the per-replica capacity; the
boot's prefill budget is that less a full batch of K + 1 verify tokens.

- The export turns on bounded decoder replay and the device-recorded Engram
  history unless `config.json`'s `text_config` names them, and builds the
  Engram token map itself.
- The boot pins the Engram tables, about 189 GiB (203 GB) per engine, as
  `static_init` static buffers on the NUMA nodes of the engine's GPUs, and
  refuses to start when the host or the container's memory limit lacks room
  for them
  ([NUMA placement](../gpu-memory.md#numa-placement-of-static-buffers)).
  A cold boot takes tens of minutes before the pool is sized.
- Prefix caching is on: the window leaf is request-private, and a hit
  rebuilds the request's own window ([prefix caching](#prefix-caching)). The
  host and disk tier, dKV, and the P/D roles (`--disagg-role export` with
  `--scheduling-strategy sjf`, `import` with `--disagg-import-reuse`) all
  serve. An export leg passes `--no-device-graph-capture`: the artifact boot
  captures unless told.
- `--enable-spec-decode-mixed-batches` serves mixed verify steps, and under
  `--overlap` the boot overlaps them with the artifact's mixed-step feed; no
  flag names a helper.
- `--device-graph-capture` captures decode steps.
- DP8: export with `--devices gpu:0,...,7 --data-parallel-degree 8 --ep-size
  8` and the same per-replica batch.
- `--draft-head-parallelism replica --draft-probs-layout replica` on the
  export keep each replica's draft on its own device
  ([DSpark sampling and grammar](#dspark-sampling-and-grammar)).
- `--no-enable-dp-cross-replica-prefix-copy`: with the copy on, a follow-up
  turn often lands on a replica without its history.
- `--dp-prefill-max-hold-us 700000` (1600000 in the aggregated MSN recipe):
  turns on the [DP prefill hold](../scheduling.md#data-parallel-prefill-hold),
  off by default. The hold lines prompts up across the replicas. Under EP
  every MoE all-to-all waits for the replica with the most prefill, and mixed
  verify steps often carried a chunk on one or two replicas only. It trades
  TTFT for throughput.
- An adaptive ladder export adds `--num-speculative-tokens 1,3,5`,
  `--adaptive-speculative-min-batch-size 2` and `--per-row-verify`; the
  artifact records `adaptive_verify_widths` and
  `adaptive_verify_min_batch_size`, and the controller chooses among those
  widths by measured decode throughput
  ([per-row verify](../speculative-decoding.md#per-row-verify)).

The smoke rows `deepseek-ai/DeepSeek-V4.1-Flash-1017`,
`nvidia/DeepSeek-V4.1-Flash-1017-NVFP4`, `__dep8` and `__artifact_vision`
(`max/tests/integration/accuracy/smoke_tests/internal/mach_variants.py`) and
the disaggregated row `mach-deepseek-v41-flash-dep4-1p1d`
(`.github/workflows/diSmokeTest.yaml`) boot this artifact.

The throughput comparisons behind the serving flags are a dated record:
[flag measurements](../internal/deepseek-v4.1-flash-serving-flags.md).

## State and KV

Six groups in two allocation classes. Every group pins its dtype, so
`--kv-cache-dtype` does not touch them.

| Group       | Class | Layers | Head dim | Tokens per slot | Window | Dtype |
|-------------|------:|-------:|---------:|----------------:|-------:|-------|
| `swa`       |     1 |     43 |      512 |               1 |    128 | bf16  |
| `c2a`       |     0 |      3 |      512 |               2 |      - | bf16  |
| `c2a_state` |     1 |      3 |      512 |               1 |      8 | fp32  |
| `idx_c2a`   |     0 |      3 |      128 |               2 |      - | bf16  |
| `c1a`       |     0 |      1 |      512 |               1 |      - | bf16  |
| `idx_c1a`   |     0 |      1 |      128 |               1 |      - | bf16  |

`swa` spans the 40 trunk layers plus the checkpoint's three draft-stage
windows, which the non-speculative export allocates but never runs. A page of
the full model costs 7,618,560 bytes per device at every TP: each leaf holds
one replicated latent vector per token, and only the Q heads shard. See
[KV cache](../kv-cache.md) for the per-group slot arithmetic and the boot-time
shape check.

## Prefix caching

Prefix caching is on by default. The `swa` group is request-private and the
compressor state is a scratch ring, so neither is shared. A hit of depth `D`
restarts the request at `D - min(128, D)` with `swa_begin` there and
`global_write_floor = D`; the compressed leaves below `D` stay shared and are
not rewritten. Cold rows and decode rows carry zero bounds. A hit within the
window recomputes the whole prefix, still without rewriting shared pages.

## Images

The artifact takes images, under `DSpark`. It carries the vision encoder and
a `deepseek_v41_vision_preprocess` graph that readies one image from its RGBA
pixels and padded size; the boot runs it per image and packs the encoder's
inputs as the graph declares. The profile and the encoder are in
[Multimodal serving](../multimodal.md).

- Only the fused `DSpark` graph takes the image rows: one `image_embeddings`
  input and then one `image_token_indices` input per device. Under DP4 the
  encoder runs on device 0, and every device takes the same rows and indices.
  The indices address the whole step's tokens, all replicas in order, because
  the graph merges the rows before the data-parallel split.
- A step that encodes images verifies no drafts. The scheduler keeps an image
  prompt row on a context step.
- The feed sets `image_token_mask` at the image rows, so the router selects
  their experts with `gate.bias_vl`. The Engram dead flags come from the
  image positions.
- The `__artifact_vision` smoke row serves chartqa and gsm8k on four B200s.
  An image in a `tool` turn gets a 400 (CLIN-2264).

## DSpark sampling and grammar

The default export (no `--use-greedy-acceptance`) records stochastic
acceptance in the artifact, and with `--enable-structured-output` the
artifact's sampler takes grammar bitmasks. The boot then serves sampled
requests (`temperature > 0`, top-k, top-p, per-request seeds), structured
output and tool calls, beside greedy rows.

A request that sets no sampling gets the engine's default: each of
`--temperature`, `--top-k` and `--top-p` given to `engine-cli`, else the
artifact's `sampling_defaults`, which the export resolves as MAX Serve does
(the export's own `--temperature` and `--top-k`, then the checkpoint's
`generation_config.json`). This model loops under greedy decoding, so a
deployment that serves client traffic passes `--temperature 1.0 --top-k
129280` to the engine: 129280 is the vocabulary, so it covers every token
and truncates nothing, the value an unlimited `top_k` resolves to
(`max/kernels/src/nn/topk.mojo:2948`).

`--draft-proposal sampled` exports sampled drafts and carries each row's prior
proposal distributions into verification. For drafts the host supplies, the
engine restores a distribution only when the verified drafts lead the saved
drafts at the same committed length; a row the overlap feed maps instead
restores the preceding launch's saved proposals. Otherwise it restores
zeros. See
[sampled draft proposals](../speculative-decoding.md#sampled-draft-proposals).

On a DEP4 export, `--draft-head-parallelism replica` drafts each replica's
rows on its own device instead of device 0. The export then stores the LM
head whole on every device, about 1 GB more per GPU, so no step gathers it.
Add `--draft-probs-layout replica` (with `--draft-proposal sampled`) to also
keep each row's proposal distribution on its replica's device and verify
each replica's rows there. The graph then takes and returns one distribution
tensor per replica. The artifact records the layout, and the engine reads it
from there; there is no engine flag.

Add `--logits-delivery replica` to the export on top of that layout to keep the
LM head split by vocabulary instead of whole on every device. Each device
scores every replica's rows against its quarter of the head. One row-sliced
allgather then hands each replica only its own rows over the whole vocabulary,
for both the verify and the draft head. At decode widths the head GEMM is bound
by its weight reads, and each GEMM now reads only a quarter of the head's
bytes. The whole head also no longer takes extra memory on each GPU. The graph
pads each replica's rows to the widest replica's first, so any split of the
batch works. The graph's inputs and outputs do not change, so the engine needs
no flag.

Under [disaggregation](../disaggregation.md), only the decode (import) engine
proposes drafts, so only its export needs `--draft-proposal sampled`. The
hand-off's compatibility digest leaves out the spec config, so an argmax
export on the prefill (export) engine pairs with a sampled decode export.
Exporting both legs with `--draft-proposal sampled` keeps their flags the same
apart from batch shape.

Penalties are refused: a block drafter proposes several tokens a step, so MAX
applies none either.

## Limits

- The 1017 checkpoint does not export on two B200s (measured 2026-11-25).
  DP2 + EP2 fails to compile: the EP dispatch kernel gives each local expert
  one SM, and 384 experts over two ranks leave 192, past the 147
  communication SMs of a B200 (the `n_local_experts` constraint in
  `ep_comm.mojo`). TP2 runs out of device memory while the export uploads
  weights: with the fused `DSpark` drafter at a 97% memory-manager budget,
  and without it at 100%. Serve it on four GPUs.

## Related docs

- [KV cache](../kv-cache.md) — per-group slot arithmetic and the boot-time
  shape check.
- [Multimodal serving](../multimodal.md) — the vision MEF and the image rows.
- [Speculative decoding](../speculative-decoding.md) — the DSpark fused graph
  and sampled proposals.
- [Scheduling](../scheduling.md) — the data-parallel prefill pairing gate.
- [Prefill/decode disaggregation](../disaggregation.md) — the export and
  import legs.
