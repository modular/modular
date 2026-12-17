# Qwen3.8-27B

Mach serves `RadixArk/Qwen3.8-27B-NVFP4` in production. This page records how
that deployment is configured and which flags change request behavior, so a
change to any of them is made knowingly.

The model is a hybrid of gated-DeltaNet and full-attention layers with head
dimension 256 and a built-in MTP draft head. Mach serves it, and the two BF16
checkpoints of the same architecture (`Qwen/Qwen3.8-27B` and
`Qwen/Qwen3.6-27B`), from a `max export` pipeline artifact of MAX's `qwen3_5`
architecture, through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
They have no model registry entry: the artifact records every model fact the
engine needs, including the vision graph the checkpoints ship. The registry's
gen_mef MEFs no longer boot, so the deployment serves an artifact exported as
below.

## Topology

- Each engine replica runs on one B200 (TP1), behind the orchestrator.
- Every engine and orchestrator flag below is set on the deployment.

## Export

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path RadixArk/Qwen3.8-27B-NVFP4 --devices gpu:0 \
  --kv-cache-format float8_e4m3fn --max-batch-size 128 \
  --max-batch-input-tokens 1024 --enable-structured-output \
  --speculative-method mtp --num-speculative-tokens 3 \
  --output ~/artifacts/qwen38-27b-nvfp4-mtp.m
```

The MTP head ships in the target checkpoint, so the export names no draft
model. An MTP per-row verify export adds `--per-row-verify
--num-speculative-tokens 1,2,3`, the adaptive ladder ending at K = 3.
For the DFlash2 drafter, a block of 8 (K = 7), pass
`--draft-model-path <z-lab/Qwen3.8-27B-DFlash2 snapshot>
--draft-quantization-encoding bfloat16 --speculative-method dflash2` instead,
and serve with `--spec-model-path` set to the same snapshot. A per-row
verify export adds `--per-row-verify --num-speculative-tokens 3,5,7`, the
adaptive ladder ending at the block's K; it runs on one device only.
Drop the speculative flags for a plain decoder, and pass
`--devices gpu:0,1` for TP2.
For the DSpine drafter, trained on the BF16 `Qwen/Qwen3.8-27B` target, a
block of 16 (K = 15), pass
`--draft-model-path <tencent/Qwen3.8-27B-DSpine-b16 snapshot>
--draft-quantization-encoding bfloat16 --speculative-method dspine
--state-pool-dtype float32` instead, and serve with `--spec-model-path` set
to that snapshot; the boot refuses this artifact without it. Exports from
before the `drafter_checkpoint` sidecar field boot without this check;
re-export to get it. It runs on one device only, and its export refuses a
width below 15. A per-row verify export adds `--per-row-verify` and emits one
raw confidence score per draft position beside its proposals, each
position's top-token log-odds computed from the shared head's logits at the
drafted slots, plus the row's verify length; `--draft-score-source head_free`
is the default and the only source this drafter computes. The export can
carry the adaptive ladder itself: `--num-speculative-tokens 4,8,15` with
`--adaptive-speculative-min-batch-size` beside
`--per-row-verify` bakes the ladder into the sidecar as
`adaptive_verify_widths` and `adaptive_verify_min_batch_size`, beside
the `per_row_verify` marker, and the controller chooses among its
widths by measured decode throughput. The boot then narrows on the
ladder alone: a per-row export with no width below K in effect, from
neither the boot's width list nor the sidecar's ladder, is refused.
`--state-pool-dtype float32` is this pair's default, so the flag
only restates it. The artifact records the pair's recurrent state pools as
float32: 149.6 MiB per seated request against 74.8 MiB in bf16, +74.8 MiB. See
[speculative decoding](../speculative-decoding.md#dspine-block-drafting).
MAX raises the page size to the head dimension, 256, and the artifact records
it.

## Serve

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id RadixArk/Qwen3.8-27B-NVFP4 --weights <checkpoint snapshot> \
  --model ~/artifacts/qwen38-27b-nvfp4-mtp.m \
  --device-graph-capture --address 0.0.0.0:50051
```

The engine reads the devices, batch and prefill sizing, KV cache format and
speculative settings from the artifact, so `--spec`, `--num-speculative-tokens`,
`--kv-cache-dtype`, `--max-batch-size` and `--max-batch-input-tokens` are not
engine flags on this path. Add the overlap helpers to serve with `--overlap`
([overlap scheduling](../overlap-scheduling.md)). Under MTP, DFlash2 and DSpine
the artifact ships the spec feed that also advances the verify step's M-RoPE
positions, so decode verify steps launch behind the one in flight. Under DFlash2
the feed also advances the drafter's windowed cache
(`spec_realize_inplace_tp1_kv2_positions_narrow`).

| Flag                          | Value    | Why |
|-------------------------------|----------|-----|
| `--device-memory-utilization` | `0.95`   |     |
| `--max-new-tokens`            | `262144` |     |

KV memory has one knob, `--device-memory-utilization`. The pool is one arena
shared by the full-attention KV, the conv and state pages and the spec ring,
and the recurrent checkpoints are cached pages in it, so there are no
seat-pricing or checkpoint-slot flags to set. See [KV cache](../kv-cache.md)
and [recurrent state](../recurrent-state.md).

`--enable-device-vision-cache` keeps the vision encoder's rows for repeated
images in the arena's embedding leaf, as on the legacy boot; see
[multimodal](../multimodal.md). The host/disk KV tier
(`--host-offload-max-gb`, `--disk-offload-dir`) is served as for any
artifact.

`--enable-spec-decode-mixed-batches` turns on
[mixed verify](../speculative-decoding.md#in-flight-batching--spec): the
export records `verify_takes_prefill_rows` for each drafter, since the
verify commits a prompt row's recurrent state at its last real token, before
its drafts. The deployment runs with the flag off.

| Engine env                           | Value         | Why                                                                     |
|--------------------------------------|---------------|-------------------------------------------------------------------------|
| `MODULAR_SM100_D256_SPLITK_MIN_KEYS` | unset (32768) | Long-context d256 prefill splits KV at this many keys; `0` disables it. |

The c16 capture-and-overlap throughput comparison is a dated record:
[Qwen3.8-27B engine throughput](../internal/qwen3.8-27b-engine-throughput.md).

## Orchestrator

| Env                                  | Value                                                           | Why                                                                                                       |
|--------------------------------------|-----------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|
| `ORCHESTRATOR_FORMAT_SPEC`           | `qwen3_5`                                                       | Tool-call and reasoning format.                                                                           |
| `ORCHESTRATOR_PROFILE`               | `prefix-aware`                                                  | Routes on prefix-cache hits.                                                                              |
| `ORCHESTRATOR_PROFILE_CONFIG`        | `block_size` 256, `max_requests_per_endpoint` 20, hard limit on | `block_size` matches the engine page size. Over 20 in flight per engine is shed as 429.                   |
| `ORCHESTRATOR_TOKENIZER_CONFIG`      | `{"mode":"optimized"}`                                          |                                                                                                           |
| `ORCHESTRATOR_SSE_KEEPALIVE_SECONDS` | `5`                                                             | Clients may cancel a stream that is silent too long, for example during a long think. Default `0` is off. |

## Request behavior

These change what a caller gets back. Each is described on its topic page.

- **Schema hint.** A `response_format` request has its schema appended to the
  end of the prompt, and the hint's tokens are left out of `prompt_tokens`.
  On by default; `--response-format-schema-hint=false` (env
  `ORCHESTRATOR_RESPONSE_FORMAT_SCHEMA_HINT`) turns it off. See
  [constrained decoding](../constrained-decoding.md#structured-output).
- **SSE keep-alive.** Above. The first comment commits the `200`, so a later
  failure arrives as an error event rather than a status line. See
  [constrained decoding](../constrained-decoding.md#structured-output).
- **Top-level `reasoning` object.** Turns thinking on or off like
  `chat_template_kwargs`. No flag. See
  [when reasoning is on](../reasoning.md#when-reasoning-is-on).
- **Stop sequences** are honored on the gRPC path. No flag.
- **Logit penalties** (presence, frequency and repetition). See
  [logit penalties](../speculative-decoding.md#logit-penalties).

## Limits

- The engine reads the devices, batch and prefill sizing, KV cache format and
  speculative settings from the artifact, so `--spec`,
  `--num-speculative-tokens`, `--kv-cache-dtype`, `--max-batch-size` and
  `--max-batch-input-tokens` are not engine flags on this path.
- `--enable-spec-decode-mixed-batches` turns on
  [mixed verify](../speculative-decoding.md#in-flight-batching--spec): the
  export records `verify_takes_prefill_rows` for both drafters, since the
  verify commits a prompt row's recurrent state at its last real token, before
  its drafts. The deployment runs with the flag off. An artifact exported
  before the mixed-step M-RoPE positions fix advances the wrong positions;
  export it again before turning the flag on.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) — the
  artifact path behind Qwen's spec settings.
- [KV cache](../kv-cache.md) — the one arena and the pool it holds.
- [Recurrent state](../recurrent-state.md) — the conv and state pages cached
  in that arena.
- [Multimodal serving](../multimodal.md) — the vision rows the artifact
  carries.
- [Speculative decoding](../speculative-decoding.md) — MTP and DFlash2, mixed
  verify and penalties.
