# Gemma 4 31B

Mach serves `google/gemma-4-31B-it` and `nvidia/Gemma-4-31B-IT-NVFP4` from a
`max export` pipeline artifact of MAX's ModuleV3 `gemma4_modulev3`
architecture, through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
The qualified shape is TP2 on two B200s, NVFP4 weights, FP8 KV, MTP at K = 3
with graph capture and overlap. Spec decoding also serves at TP1, where
captured and eager greedy output match on real chat prompts ([tensor
parallelism + spec](../speculative-decoding.md#tensor-parallelism--spec)).

Gemma 4 31B is a 60-layer hybrid-attention decoder: a mix of
sliding-window layers (window 1024) and full-attention layers, each
attention kind with its own KV group. It takes text, image and video input;
the vision tower serves from the artifact's `vision` graph
([multimodal serving](../multimodal.md)).

## State and KV

- **KV cache**: Two groups: a windowed group (window 1024) and a full group.
  Export with `--kv-cache-page-size 128`; production runs FP8
  (`--kv-cache-format float8_e4m3fn`). The MTP assistant drafter keeps no KV
  of its own: it cross-attends into the target's two groups.

## Export

Fixed width, every step verifies all K = 3 drafts:

```bash
./bazelw run //max/python/max/_entrypoints:pipelines -- export \
  --model-path nvidia/Gemma-4-31B-IT-NVFP4 --prefer-module-v3 \
  --quantization-encoding float4_e2m1fnx2 \
  --devices gpu:0,1 --kv-cache-format float8_e4m3fn --kv-cache-page-size 128 \
  --max-batch-size 128 --max-length 262144 --max-batch-input-tokens 8192 \
  --enable-structured-output \
  --draft-model-path <google/gemma-4-31B-it-assistant snapshot> \
  --speculative-method mtp --num-speculative-tokens 3 \
  --output ~/artifacts/gemma-4-31b-nvfp4-mtp.m
```

For [per-row verify](#per-row-verify) with adaptive widths, export with
`--per-row-verify --num-speculative-tokens 1,2,3` in place of
`--num-speculative-tokens 3`. Drop `--draft-model-path`,
`--speculative-method` and `--num-speculative-tokens` for an export without
MTP.

## Serve

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 ./bazelw run --config=release //max/mach:run -- release \
  --model-id google/gemma-4-31B-it --weights <nvidia/Gemma-4-31B-IT-NVFP4 snapshot> \
  --model ~/artifacts/gemma-4-31b-nvfp4-mtp.m \
  --spec-model-path <google/gemma-4-31B-it-assistant snapshot> \
  --device-graph-capture --address 0.0.0.0:50051
```

The engine reads the devices, sizing and KV format from the artifact. The
artifact's `speculative` config turns speculation on at its exported K and
widths; no serve flag re-arms per-row verify.

## Per-row verify

The ModuleV3 artifact route verifies a per-row prefix of the K drafts, chosen
on the device from the draft scores; the graph scores each position head-free
from the assistant drafter's own head logits, so the assistant checkpoint
needs no confidence head. Export with `--per-row-verify` and a width list:
`--num-speculative-tokens 1,2,3` names the ladder the controller chooses
from, K = 3 the largest. The export refuses `--per-row-verify` with no width
below K, so the fixed-width export above just drops the flag.

The flag is opt-in and off by default: without it the artifact records no
`per_row_verify` and the engine runs the plain fixed-width verify. The
graph-API pipeline-stage route
([pipeline parallelism](../pipeline-parallelism.md)) keeps a fixed width and
refuses a per-row export.

## Performance

Measured with the BF16 `google/gemma-4-31B-it` checkpoint on two B200s at
TP2 with FP8 KV, graph capture and overlap on, across aa-agentic 1k and 10k
at c8, c16 and c64 (median of three 300 s runs): the per-row ladder costs
about 1-3% more decode step time and 1-2% more TPOT than the fixed width,
and it narrows at most 1.4% of rows (at c8; none at c16 or c64), so the
executed width stays at its exported K = 3 on nearly every step.
The engine's cost policy keeps K = 3 because Gemma 4 accepts its drafts at
88%, 74% and 63% by position: the third draft costs at most about 3% more
step time and returns 24% more accepted tokens per row. Leave
`--per-row-verify` off unless testing the ladder.

## Limits

- Per-row verify is checked on the ModuleV3 artifact route at TP2. The
  graph-API pipeline-stage route keeps a fixed width: its MTP proposer
  declares no `reads_verify_lengths`, so the sequential driver refuses the
  export at build.
- The per-row measurements use the BF16 `google/gemma-4-31B-it` checkpoint:
  the NVFP4 checkpoint's older chat template fails the tokenizer patch at
  boot, with or without per-row verify.
- The ModuleV3 spec route runs tensor-parallel layouts only; the sequential
  driver refuses a data-parallel build, with or without per-row verify,
  because the MTP proposer's carry dims are not per-device.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) — the
  artifact path behind Gemma 4's serving.
- [Speculative decoding](../speculative-decoding.md#per-row-verify) — the
  per-row verify and adaptive width machinery.
- [Multimodal serving](../multimodal.md) — the `Gemma4VisionModel` tower.
- [Pipeline parallelism](../pipeline-parallelism.md) — the graph-API
  pipeline-stage route, which keeps a fixed width.
