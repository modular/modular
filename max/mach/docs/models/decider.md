# Decider

Mach serves `Mapika/decider-2b` and `Mapika/decider-0.8b` from MAX's
`Qwen3_5ForCausalLM` architecture at TP1, text only.

The decider models are decision models: they read a state and typed questions
with explicit option lists, and the caller reads probabilities off the logits
of the option tokens. They are text-only Qwen3.5 checkpoints (`model_type`
`qwen3_5_text`) saved from the language model alone, so they share the
Qwen3.8 27B's hybrid layout at a small size. The `decider-2b` repository also
holds a `vision/` directory for an image-text variant; Mach serves neither
checkpoint's vision tower.

|                       | `decider-2b`                  | `decider-0.8b`                |
|-----------------------|-------------------------------|-------------------------------|
| Layers                | 24: 6 full, 18 gated DeltaNet | 24: 6 full, 18 gated DeltaNet |
| Hidden                | 2048                          | 1024                          |
| KV heads / `head_dim` | 2 / 256                       | 2 / 256                       |
| Vocabulary            | 248,320 rows, 248,077 ids     | 248,320 rows, 248,077 ids     |
| Output head           | tied to the embedding         | tied to the embedding         |
| Weights               | 1.88 B parameters, bf16       | 0.75 B parameters, bf16       |

Every fourth layer (indices 3, 7, ..., 23) attends over the whole context; the
other 18 are gated-DeltaNet linear attention. Both checkpoints declare 16 key
and 16 value heads of 128 in the linear layers and a conv kernel of 4.

## State and KV

- **KV cache.** One group over the 6 full-attention layers, 2 KV heads of 256,
  page size 256. MAX raises the page to `head_dim` when it is above 128, so
  export with `--kv-cache-page-size 256`. A page is 3 MiB at bf16.
- **Linear-attention state.** Each of the 18 linear layers keeps a bf16 conv
  window of `[6144, 3]` (`conv_dim` = 2 x 128 x 16 + 128 x 16, kernel - 1
  columns) and a `[16, 128, 128]` recurrent state per request, about 9.6 MiB
  across the layers. See [recurrent state](../recurrent-state.md#state-pools).
- **Inputs.** A checkpoint with no `vision_config` compiles no vision encoder
  and enables no M-RoPE, although its `rope_parameters` carry an
  `mrope_section`, so the artifact has no vision graph and the decoder takes
  no position ids.

## Weights

The artifact's `weight_loader` holds Qwen3.5's rename rules, which strip
`model.language_model.` and `model.`, so
`model.language_model.layers.3.self_attn.q_proj.weight` loads as
`layers.3.self_attn.q_proj.weight`. The checkpoints ship no `lm_head`
(the embedding is tied) and no `mtp.*` tensors. The artifact's tokenizer
records `<|endoftext|>` (248,044) as the EOS, the only id
`generation_config.json` lists. The scores normalize over the tokenizer's
248,077 ids, since the 243 padding rows of the embedding are real values.

## Export

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- \
  export --model-path <checkpoint snapshot> --devices gpu:0 \
  --max-length 8192 --max-batch-size 64 --kv-cache-page-size 256 \
  --output ~/artifacts/decider-2b.m
```

Export `decider-0.8b` the same way, from its own snapshot and to another
`--output`. The export picks `Qwen3_5ForCausalLM` from the checkpoint's
`architectures[0]` and compiles a text-only checkpoint's language graph alone.
The checkpoint ships `decider_config.json`, so the export builds the sampler
from MAX's label-scoring graph instead of a token sampler and records
`sampling.label_scores`.

## Serve

```bash
./bazelw run --config=release //max/mach:run -- release \
  --model-id Mapika/decider-2b --weights <checkpoint snapshot> \
  --model ~/artifacts/decider-2b.m --address 0.0.0.0:50051
```

Front it with the orchestrator for `POST /v1/decisions`: the orchestrator
reads the checkpoint's `decider_config.json`, lays each question out as the
decider prompt, and reads the option probabilities from the engine's
[label scores](../serving.md#label-scoring). The engine answers label-scoring
requests only, and refuses a generation request with `FAILED_PRECONDITION`.
See [serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact).

## Verification

The smoke rows `Mapika/decider-2b` and `Mapika/decider-0.8b` in
`mach_variants.py` serve the artifact with overlap on and run the decisions
check. On one B200 (2026-12-18) both pass the `/v1/decisions` checks of
`test_decider_gpu.py` with overlap on and off, and the two modes' answers
agree to within 1e-8.

## Limits

- Prefix caching is on, as for any artifact whose architecture serves it:
  `Qwen3_5ForCausalLM` doesn't turn it off, so the export records it and the
  boot defaults it on. The checks under Verification ran with it on, but no
  replay-parity run has covered these checkpoints; pass
  `--no-enable-prefix-caching` to serve without it.
- One device, text only, no speculative decoding.
- Label scoring only: the artifact's sampler scores labels and samples no
  token.

## Related docs

- [Recurrent state](../recurrent-state.md#state-pools) — the gated-DeltaNet
  conv window and recurrent pool.
- [KV cache](../kv-cache.md) — the single KV group and its page size.
- [Serving a model](../serving.md) — the artifact export and serve flags.
