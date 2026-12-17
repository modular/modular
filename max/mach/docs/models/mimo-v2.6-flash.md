# MiMo-V2.6-Flash

Mach serves `XiaomiMiMo/MiMo-V2.6-Flash-RL`, Xiaomi's checkpoint, from a
`max export` pipeline artifact of MAX's ModuleV3 `mimo_v2_modulev3`
architecture, through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
It has no model registry entry: the artifact records every model fact the
engine needs. It serves at TP2 or TP4, with or without its DFlash drafter
([DFlash](#dflash)), with graph capture and prefix caching on.

The model is `MiMoV2ForCausalLM`: 48 decoder layers, 39 sliding-window
(128-token window) and 9 full attention, each a 256-expert top-8 `MoE` except
layer 0. The vision and audio towers are not loaded; Mach serves it as a text
model.

## What is supported

- TP2 (`--devices gpu:0,1` at export) or TP4 (`--devices gpu:0,1,2,3`), spec
  decoding off or on. There is no TP8: MAX refuses to split the
  full-attention layers' four KV heads eight ways. EP8/DP8 is not served on
  the artifact path.
- DFlash block drafting at K = 7. The drafter always drafts its trained
  8-wide block, and a step verifies K of those drafts.
- Device graph capture, prefix caching and chunked prefill.
- Overlap, with the overlap helpers beside the artifact
  ([overlap scheduling](../overlap-scheduling.md)).
- The engine stops on 151645 (`<|im_end|>`), 151643 and 151672. Tool calling
  and reasoning go through the orchestrator's `mimo_v2` FormatSpec document.

## Weights

The artifact's decoder loads the checkpoint through MAX's
`mimo_v2_weight_rules` (`mimo_v2_modulev3/weight_rules.py`). Every tensor
loads as stored: the rules strip the `model.` prefix, rename
`weight_scale_inv` to `weight_scale` and the router gate onto the graph's
name, relabel the routed experts' `U8` block scales as the E8M0 bytes they
are, and drop the vision and audio towers, the MTP layers, and the drafter
and audio tokenizer that MAX's weight discovery finds in the `dflash/` and
`audio_tokenizer/` subfolders. The DFlash drafter loads from `dflash/` as a
draft checkpoint of its own, with no renames; its mask embedding is a graph
constant.

The routed experts run W4A8 on NVIDIA GPUs: the graph keeps the MXFP4 weights
and quantizes each expert's input to MXFP8 at runtime. They are 93% of the
checkpoint, 74.9 GiB per GPU at TP2.

## Export

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 ./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path XiaomiMiMo/MiMo-V2.6-Flash-RL --prefer-module-v3 \
  --quantization-encoding float4_e2m1fnx2 \
  --devices gpu:0,1 --max-batch-size 8 --max-length 16384 \
  --max-batch-input-tokens 8192 --enable-structured-output \
  --output ~/artifacts/mimo-v2.6-flash-tp2.m
```

The KV cache is BF16 only: attention sinks need the KV dtype to match Q.

## Serve

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 ./bazelw run --config=release //max/mach:run -- release \
  --model-id XiaomiMiMo/MiMo-V2.6-Flash-RL \
  --weights <checkpoint snapshot> --model ~/artifacts/mimo-v2.6-flash-tp2.m \
  --device-graph-capture --enable-chunked-prefill --address 0.0.0.0:50051
```

The engine reads the devices, sizing and KV format from the artifact. Add the
overlap helpers to serve with `--overlap`. Front it with the orchestrator in
`optimized` tokenizer mode with `--format-spec mimo_v2`; see
[orchestrator serving](../orchestrator-serving.md).
`utils/mach-serve.sh XiaomiMiMo/MiMo-V2.6-Flash-RL` exports and serves exactly
what the mach-ci smoke row does.

## DFlash

The drafter ships in the checkpoint's `dflash/` folder. Export with it to add
a `spec_decoder` graph:

```bash
--draft-model-path <checkpoint snapshot>/dflash --speculative-method dflash --num-speculative-tokens 7
```

and serve with `--spec-model-path <checkpoint snapshot>/dflash`. The fused graph
samples every row itself and writes the drafter's context on every step. See
[speculative decoding](../speculative-decoding.md#serving-from-a-pipeline-artifact).

## Verification

All checks in the table ran at TP2 on B200s, on
`ProCreations/MiMo-V2.6-Flash-RL-NVFP4`, the NVFP4 transcode of this
checkpoint, with MXFP8 expert activations and the 16,384-token export limit.
They ran on the registry boot this page replaced, and have not been rerun on
the artifact. These historical scores do not establish
full-context accuracy parity.

On those, a spot check at TP2 with capture: an 11,844-token prompt prefilled
in two chunks, then again as an 11,776-token prefix hit, commits the same
greedy tokens at 4.08 accepted drafts per verify step both times, against
4.43 for the same question alone; sampled requests serve without a sampler
MEF.

| Check              | Configuration                              | Result                                                                                                     |
|--------------------|--------------------------------------------|------------------------------------------------------------------------------------------------------------|
| Greedy parity      | Spec off, 64 prompts, against MAX serving  | 32 exact, 32 near-ties (at most 0.625 logit), 0 real divergences; two MAX runs agree on 30                 |
| Acceptance         | DFlash K = 7, greedy, GSM8K at batch 8     | Acceptance length 5.336, against vLLM's 5.268; HumanEval 7.391 against 7.221                               |
| Committed tokens   | DFlash K = 7, greedy, 157,449 positions    | 7 exceed a 1.0-logit gap, within MAX's own verify-path rate; a spec MEF that accepts one extra draft fails |
| Evals against vLLM | DFlash K = 7, capture, prefix caching, c32 | GSM8K 97.35% (vLLM 97.19%), MATH-500 80.0% (80.2%), GPQA 72.2% (74.8%), MMLU-Pro 81.0% (79.8%)             |

Every eval delta is within one combined standard error. The vLLM reference
served the original FP8/MXFP4 checkpoint, so the comparison covers precision
as well as engine.

### Quick accuracy check

Against a running Mach orchestrator, use the bounded GPQA smoke test:

```bash
./bazelw run //max/tests/integration/accuracy/model_evals:exacto_gpqa_local -- \
  --url http://localhost:8000 --model XiaomiMiMo/MiMo-V2.6-Flash-RL \
  --smoke --out-dir /tmp/mimo-gpqa-smoke
```

Use a fresh output directory. The test selects 32 fixed questions independently
of prior scores, preserves the full task's answer shuffle, and runs one pass
at temperature 0.5 with eight concurrent requests. Each response has a
32,768-token output allowance. A 900-second generation budget cancels remaining
requests and flushes logs; environment setup and dataset loading precede that
budget.

`smoke-summary.json` reports correct answers out of all 32 scheduled questions,
token-limit stops, unanswered questions, errors, and unresolved questions.
Compare engines with the same checkpoint and budgets. One answer changes this
score by 3.125 percentage points, so use it for development feedback rather
than a full GPQA score or evidence of a 1–2 percentage point accuracy gap.

Audit answer extraction from the saved Inspect JSON log:

```bash
./bazelw run //max/tests/integration/accuracy/model_evals:exacto_gpqa_answer_audit -- \
  --log /tmp/mimo-gpqa-smoke/logs/*.json \
  --output /tmp/mimo-gpqa-smoke/answer-format-audit.json
```

The prompt requests `Answer: $LETTER`, but OpenBench 0.5.3 can skip that final
line and extract a letter from the explanation. This offline diagnostic checks
explicit final answer lines, excludes structured reasoning blocks, and lists
disagreements with the canonical scorer. It preserves the original grades and
reports extraction failures separately; it does not produce a corrected
accuracy score. Use the same audit for both engines.

### Performance

Measured on the NVFP4 transcode, as the validation above was. Performance work
is deferred. At TP2 with spec off, Mach trails vLLM by about
1.6x (c1 TPOT 6.6 against 3.8 ms, c32 2,473 against 3,645 output tok/s).
DFlash cuts Mach's c1 TPOT to 2.8 ms, against 1.2 ms for vLLM with DFlash.

### Bring-up record

The design, the per-slice records, the gate harnesses and the full results
live on the `mimo_v2.6_flash` branch under `max/mach/docs/mimo_v2.6_flash/`.

## Limits

- The export above has a 16,384-token limit, the length it was validated at.
  This is an export setting, not the model's context limit; re-export with a
  larger `--max-length` for a longer context. MiMo sometimes reasons for a
  very long time: on GPQA-D and AIME25, many samples need more than 16,384
  tokens. On the items that truncated at 15,360 tokens, allowing longer
  generation raised GPQA-D accuracy from 30% to 79% and AIME25 from 36% to
  89%. Clients can bound cost with `max_tokens`.
- At temperature 0.5 MiMo can fall into an exact loop inside its reasoning and
  run to `max_tokens` without answering. Mach does not break such loops; a
  breaker, if one is needed, belongs in the orchestrator.
- No MTP drafter serves: the weight rules drop the checkpoint's `model.mtp.*`
  weights; `dflash` is the served method.
- EP8/DP8 is not served on the artifact path.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) — the
  artifact path behind MiMo's fixed devices.
- [Speculative decoding](../speculative-decoding.md) — the DFlash block and
  its draft width.
- [Overlap scheduling](../overlap-scheduling.md) — the overlap helpers beside
  the artifact.
