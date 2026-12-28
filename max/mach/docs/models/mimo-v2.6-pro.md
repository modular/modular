# MiMo-V2.6-Pro

Mach serves `XiaomiMiMo/MiMo-V2.6-Pro-MOPD`, Xiaomi's MOPD checkpoint, from a
`max export` pipeline artifact of MAX's ModuleV3 `mimo_v2_modulev3`
architecture, through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
It has no model registry entry. The architecture is the one that serves
[MiMo-V2.6-Flash](mimo-v2.6-flash.md), with no model-code change: Pro and
Flash share every tensor name, dtype and config check. Mach serves it text
and images at TP8 on eight B200s, with graph capture and prefix caching on.

| Fact         | Value                                                                         |
|--------------|-------------------------------------------------------------------------------|
| Architecture | `MiMoV2ForCausalLM`, 70 layers, hidden size 6144                              |
| Attention    | Layer 0 and 9 more layers global, 60 sliding-window layers (128-token window) |
| Heads        | 128 query heads, 8 KV heads, head dims 192 (QK) and 128 (V)                   |
| Experts      | 384 routed experts, top-8, no shared expert; layer 0 has a dense MLP          |
| Parameters   | 1.02T total, 42B active; 566 GB checkpoint                                    |
| Stop tokens  | 151645 (`<\|im_end\|>`), 151643 and 151672                                    |

The artifact carries the vision tower and its image preprocessing graph. The
audio encoders and the `model.mtp.*` layers are not loaded, and the export
leaves out the `dflash/` drafter unless you add it ([DFlash](#dflash)).

## State and KV

The artifact's KV manager is Jenga with two groups. The 60 sliding-window
layers form one group that keeps 128 tokens per request, and the 10 global
layers form the other. At TP8 each GPU holds one of the eight KV heads. With
`--max-length 262144` and `--max-batch-size 128` the export plans 15,111 huge
pages of 4.69 MiB per device, 69.17 GiB. At 8192 length and batch 64 the
engine's memory ledger sized the serving pool at 89.3 GiB per GPU
(19,499 huge pages) on 8 x 183 GiB. One huge page holds one
sliding-window page or six 128-token global pages. At
TP4 the same export clamps `max_length` to 239,616 and the engine's pool is
5.6 GiB per GPU, so TP4 is not a serving configuration (see
[Limits](#limits)).

## Weights

The artifact's decoder loads the checkpoint through `mimo_v2_weight_rules`,
as on the Flash page. Dense linears are FP8 E4M3 with 128 x 128 block scales
and the routed experts are MXFP4, run as W4A8 on NVIDIA GPUs. A TP8 GPU holds
about 68.6 GiB of weights. The single-launch MegaFFN kernel accepts only
Flash's TP4 slice (K 4096, N 1024), so Pro's experts (K 6144, N 512 at TP8)
run the two-launch grouped-matmul chain.

## Export

The arch's default encoding is `float4_e2m1fnx2`, so the export needs no
`--quantization-encoding`:

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path XiaomiMiMo/MiMo-V2.6-Pro-MOPD --prefer-module-v3 \
  --devices gpu:0,1,2,3,4,5,6,7 --max-batch-size 128 --max-length 262144 \
  --max-batch-input-tokens 8192 --enable-structured-output \
  --output ~/artifacts/mimo-v2.6-pro-tp8-256k.m
```

The KV cache is BF16 only: attention sinks need the KV dtype to match Q.

## Serve

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id XiaomiMiMo/MiMo-V2.6-Pro-MOPD \
  --weights <checkpoint snapshot> --model ~/artifacts/mimo-v2.6-pro-tp8-256k.m \
  --device-graph-capture --enable-chunked-prefill --address 0.0.0.0:50051
```

The engine reads the devices, sizing and KV format from the artifact. Front
it with the orchestrator with `--format-spec mimo_v2`; see
[orchestrator serving](../orchestrator-serving.md).

## DFlash

The drafter ships in the checkpoint's `dflash/` folder. Export with it to add
a `spec_decoder` graph:

```bash
--draft-model-path <checkpoint snapshot>/dflash --speculative-method dflash --num-speculative-tokens 7
```

and serve with `--spec-model-path <checkpoint snapshot>/dflash`. See
[speculative decoding](../speculative-decoding.md#serving-from-a-pipeline-artifact).

This is the setup the nightly smoke test's `__dflash` row runs. It is not a
supported serving configuration yet, and this page records no accuracy or
performance number for it.

## Verification

On `cf798adf303`, with the stock smoke test's gsm8k eval (320 questions, 8-shot
as multi-turn chat, temperature 0, seed 42, `max_gen_toks` 4096, 64 concurrent,
accuracy is the flexible-extract score), the artifact at TP8 against vLLM
0.34.0 at TP8 on the same checkpoint (vLLM with `--reasoning-parser mimo`):

| Engine                                                                                    | Accuracy | Standard error | Eval time |
|-------------------------------------------------------------------------------------------|----------|----------------|-----------|
| vLLM 0.34.0, TP8                                                                          | 0.9469   | 0.0126         | 43.1 s    |
| Mach artifact, TP8                                                                        | 0.9500   | 0.0122         | 61.0 s    |
| Mach artifact, TP8, smoke-test export (8192 length, batch 64, no overlap, default memory) | 0.9438   | 0.0129         | 79.3 s    |

The difference to vLLM is 0.18 combined standard errors for the first Mach row
and 0.17 for the second. No answer reached the token cap on either engine, and
the prompts have the same token counts on both: 12 of 12 probes agree between
vLLM's Hugging Face template and the orchestrator's.

Performance is not measured yet.

## Limits

- Only TP8 on eight B200s is verified. TP4 exports, loads and passes the smoke
  eval (0.950 against vLLM's 0.956), but the engine's KV pool is 5.6 GiB per
  GPU, at most about 468,000 global-layer tokens for all requests together.
- Text and images only. The audio tower and video input are not implemented.
- The export above has a 262,144-token limit. This is an export setting, not
  the model's 1M-token context.

## Related docs

- [MiMo-V2.6-Flash](mimo-v2.6-flash.md) — the same architecture at TP2/TP4,
  with DFlash and the reasoning loop breaker.
- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) — the
  artifact path behind MiMo's fixed devices.
- [Orchestrator serving](../orchestrator-serving.md) — the format spec and
  tokenizer modes.
