# Ergo

Mach serves `Amazon-FMR/Ergo` from MAX's ModuleV3 `ErgoForCausalLM` pipeline
artifact through `engine-executor`. The artifact records its named inputs,
weight rules and KV caches; there is no Mach model registry entry.

Ergo is a text MoE model. Sliding-window layers use interleaved RoPE over a
512-token window, and every fourth layer is a global layer with no positional
encoding. The first block has a dense MLP. The other blocks have a sigmoid
top-8 router over MXFP4 routed experts plus one bf16 shared expert, and each
routed expert RMS-normalizes its output with its own float32 scale. The
residual stream stays float32 and joins each branch through a learned gate.

## State and KV

- **KV cache.** The named tree declares two groups: the sliding layers with
  a 512-token window and the global layers with full attention, page size
  128.

## Weights

`ergo_weight_rules()` maps the checkpoint's names onto the module and is
serialized in the artifact's `weight_loader`. The routed experts stay packed
MXFP4 (E2M1 values with E8M0 scales per 32 elements); the router, attention,
shared expert, dense MLP and LM head stay bf16, and the embeddings, the router
bias, every norm and the residual gates float32.

## Export

The routed experts run W4A8: each grouped matmul quantizes its input rows to
MXFP8 in 32-element blocks, as the checkpoint's scales and its reference do.
Under tensor parallelism each device holds whole experts.

These are the smoke test's export flags:

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path <checkpoint snapshot> --devices gpu:0,1,2,3,4,5,6,7 \
  --max-length 8192 --max-batch-size 64 --enable-structured-output \
  --output ~/artifacts/ergo_tp8.m
```

`--enable-structured-output` records the bitmask sampler. An artifact
exported without it has no grammar for tool calls and `response_format`.
Without `--max-length` and `--max-batch-size`, the export takes the
architecture's defaults: 1,048,576 tokens and batch 512.

## Serve

These are the smoke test's engine and orchestrator flags, with `$ORCH` built
as [orchestrator serving](../orchestrator-serving.md) says. Overlap scheduling
is on by default:

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id Amazon-FMR/Ergo --served-model-name Amazon-FMR/Ergo \
  --weights <checkpoint snapshot> --model ~/artifacts/ergo_tp8.m \
  --max-new-tokens 4096 --device-graph-capture \
  --address 127.0.0.1:50051 --metrics-address 127.0.0.1:8001

$ORCH --profile grpc-loadbalancer --port 8000 \
  --grpc-inference-endpoints grpc://127.0.0.1:50051 \
  --tokenizer-config '{"mode":"auto","pool_size":4}' --format-spec ergo
```

Device and sizing settings come from the artifact. Decode replays device
graphs captured at boot, with overlap scheduling from the overlap helpers the
export stores. The `ergo` format spec reads the reasoning and tool calls. See
[serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact).

The artifact also stores the format spec and the chat template. With
`--pipeline-artifact ~/artifacts/ergo_tp8.m` in place of `--format-spec` and
the tokenizer `mode`, the orchestrator reads both from it. The smoke test does
not run that form.

The engine reads its vocabulary from the `tokenizer.json` beside `--weights`,
so `--weights` must be the checkpoint the export's `--model-path` named, or one
with a byte-identical `tokenizer.json`. Nothing checks this at boot. With
another vocabulary the orchestrator refuses every chat request with a 503
`fingerprint_mismatch`, because the format spec reads each reply by token id.

## Verification

The full checkpoint is measured at TP8 on eight B200s with the commands
above, at 8,192 tokens and batch 64. The smoke test's `gsm8k_cot_llama` (320
questions, 8-shot, greedy) scores 0.959 flexible-extract with overlap
scheduling on and 0.963 with it off, against vLLM's 0.953 on the same
checkpoint and settings (standard error about 0.011 each). On an 8-layer,
32-expert fixture of the checkpoint, logits match the transformers reference
with MXFP8 expert inputs at TP1 and TP2, and greedy output from the artifact
on Mach equals in-process MAX token for token, with and without graph
capture, and at TP2 and TP8 with overlap scheduling on and off.

At the architecture's defaults, only the fixture is measured: exported at
TP2 without the size and structured-output flags, it boots with device graph
capture and its greedy output equals in-process MAX on three prompts. The
full checkpoint at the defaults is not measured yet; the accuracy evaluation
exports at them.

## Limits

- The full checkpoint is checked at TP8 on B200 only, at 8,192 tokens and
  batch 64.
- Ergo's checkpoint sets `sanitize_control_tokens`, so control-token text in a
  client's message, such as `<ctrl3>`, should reach the model as text. Behind
  the orchestrator it does. Plain `max serve` tokenizes with the Hugging Face
  tokenizer, which ignores the setting, so there that text reaches the model
  as control tokens, and `<ctrl3>` opens a tool call. Serve Ergo behind the
  orchestrator.
- No expert parallelism, speculative decoding, disaggregation or pipeline
  parallelism.
- Mach has no strict-thinking mask: in a replay of the smoke test's 320
  requests, 71 replies close the reasoning block at their first token, which
  vLLM's strict thinking prevents; all 71 were scored right.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) —
  the artifact boot.
- [KV cache](../kv-cache.md) — the windowed and full paged groups.
- [Orchestrator serving](../orchestrator-serving.md) — the `ergo` format
  spec.
