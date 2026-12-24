# Kimi K3

Mach serves `moonshotai/Kimi-K3` from a `max export` pipeline artifact of
MAX's ModuleV3 `kimi_k3_modulev3` architecture, through `engine-executor`
([serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact)).
The artifact records every model fact the
engine needs. It serves at TP8 on eight MI355X GPUs, with graph capture on,
with or without its Inferact DSpark drafter ([DSpark](#dspark)).

K3 is a hybrid of 93 layers: 69 KDA (Kimi Delta Attention) layers that keep
recurrent state, and 24 MLA layers that keep a paged latent KV cache. Its MoE
layers route over 896 experts, stored MXFP4. The checkpoint also carries a
vision tower, which the base artifact serves ([Vision](#vision)).

## State and KV

- **KV cache.** The 24 MLA layers each keep one 576-wide latent head
  (`kv_lora_rank` 512 plus `qk_rope_head_dim` 64) per token, page size 128.
  Every device of the TP group holds the latent whole; the 96 query heads
  split 12 per device. Export with `--kv-cache-format float8_e4m3fn` to serve
  DSpark: on MI355 only an FP8 latent lets the decode fold serve the 8-row
  verify.
- **Recurrent state.** Each KDA layer keeps a bf16 conv window and an f32
  recurrent state, split by heads across the devices. At TP8 one request
  costs 1,907,712 bytes of conv and 54,263,808 bytes of recurrent state per
  device. Under DSpark each request also holds a verify ring of 10,174,464
  bytes per device: f32 scratch for the speculative window, dead between
  steps and never published. See [recurrent state](../recurrent-state.md).
- **Prefix caching.** The engine checkpoints the KDA state at page
  boundaries and restores the checkpoint a hit lands on
  ([rungs](../recurrent-state.md#rungs-checkpoints-as-cached-pages)). MAX's
  K3 architecture declares `checkpoints_recurrent_state`, so the export
  records `engine_config.prefix_caching: true`. A request holds a successor
  state beside its live one, which doubles the recurrent bytes above.
- **In-forward checkpoints.** Without DSpark, an export on gfx950 declares
  the KDA conv and recurrent leaves `written` (`G = 1` and `G = 32`, two
  slots): the prefill forward writes the state at the branch point and the
  prompt-end page boundary itself, so the engine does not cut the prompt's
  last forward at a page boundary to land those rungs
  ([in-forward checkpoints](../recurrent-state.md#in-forward-checkpoints)).
  Admission then prices `1 + C = 3` state pages per leaf instead of 2:
  the live page and one per slot, which the successor shares. A DSpark
  export declares `none` and keeps the cut, since the verify ops write no
  checkpoints. The declaration is temporary: it exists while the recurrent
  kernels move to writing checkpoints inside the forward.

## Weights

The artifact loads the checkpoint through MAX's `kimi_k3_weight_rules`, which
only rename, relabel and drop. The graph builds the fused projections at
initialization: the KDA layers' fused q/k/v/g/beta/f_a projection and packed
convs, and the MLA layers' fused q_a/kv_a/gate projection. The DSpark
drafter loads through `k3_dspark_weight_rules`, which drop its confidence
head. The drafter's weights are not in the artifact: pass them with
`--spec-model-path`.

## Export

Export on a gfx950 host: the routed experts are MXFP4, and AMD's mixed W4A8
path is their only one. The checkpoint's tokenizer is its own Python, so pass
`--trust-remote-code`.

```bash
./bazelw run --config=release //max/python/max/_entrypoints:pipelines -- export \
  --model-path <checkpoint snapshot> --trust-remote-code --prefer-module-v3 \
  --quantization-encoding float4_e2m1fnx2 --kv-cache-format float8_e4m3fn \
  --devices gpu:0,1,2,3,4,5,6,7 --max-batch-size 32 --max-length 32768 \
  --max-batch-input-tokens 8192 --max-batch-total-tokens 262144 \
  --enable-structured-output \
  --output ~/artifacts/kimi-k3-tp8.m
```

`--max-batch-total-tokens` sizes the one-shot window the MLA layers plan a
prefill step into, and the engine caps each prefill step's page-aligned
context at it
([MLA prefill context budget](../scheduling.md#mla-prefill-context-budget)).
The export takes about ten minutes on eight MI355X GPUs.

## Serve

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT=85 ./bazelw run --config=release //max/mach:run -- release \
  --model-id moonshotai/Kimi-K3 --weights <checkpoint snapshot> \
  --model ~/artifacts/kimi-k3-tp8.m \
  --device-graph-capture --address 0.0.0.0:50051
```

The engine reads the devices, sizing, KV format and speculative settings
from the artifact. Front it with the Rust orchestrator, passing
`--pipeline-artifact ~/artifacts/kimi-k3-tp8.m` and no format spec. K3 ships
neither a Jinja chat template nor a `tokenizer.json`, so the orchestrator's
own K3 fast path renders the chat and projects reasoning and tool calls. K3
has no grammar: `tools` under `tool_choice` `auto` are parsed from its native
frames, not enforced, and `response_format` is refused
([orchestrator serving](../orchestrator-serving.md)). The bitmask sampler
that `--enable-structured-output` records, as every CI artifact export does,
therefore constrains nothing for K3.

## DSpark

`Inferact/Kimi-K3-DSpark` is a 5-layer MLA drafter that reads the target's
layers 2, 23, 47, 71 and 89 and scores through the target's LM head. It was
trained at block width 7 with every slot drafting, so K is 7 and the target
verifies 8 rows a request. Add it to the export to get a `spec_decoder`
graph:

```bash
--draft-model-path <drafter snapshot> --speculative-method dspark \
  --num-speculative-tokens 7 --draft-proposal sampled
```

and serve with `--spec-model-path <drafter snapshot>`. The fused graph verifies,
samples and drafts in one forward
([speculative decoding](../speculative-decoding.md#serving-from-a-pipeline-artifact)):

- **Rollback in the graph.** The verify records each token's KDA update in
  the request's verify ring and leaves the live pools unwritten. Once the
  accepted count is known, the graph folds the accepted records into the
  live state. The engine copies and rolls back nothing.
- **Draft KV.** The drafter's 5 MLA layers keep their own latent cache, at
  the target's KV format.
- **Acceptance.** Per-row stochastic acceptance by default, or the target's
  argmax with `--use-greedy-acceptance`. `--draft-proposal sampled` draws
  each draft from its tempered softmax; `argmax`, the default, drafts the
  argmax chain.
- **Mixed verify.** `--enable-in-flight-batching` turns it on. On uniform
  decode-only verify steps the fused KDA verify op runs its single-launch
  kernel. On mixed steps it commits prompt rows' conv windows and recurrent
  states at their last real token on the gfx950 chunk pipeline, and folds
  decode rows from the verify ring. That pipeline takes the bounded gate and
  a float32 state pool, so only a gfx950 export with the default float32
  `--state-pool-dtype` records `verify_takes_prefill_rows: true`. On any
  other export the boot refuses `--enable-in-flight-batching`. No
  end-to-end run at the served configuration has mixed a prompt row into a
  verify step yet; the checks under [Verification](#verification) predate
  mixed verify.

The DSpark artifact holds no vision graph, so it serves text only.

## Vision

Without the drafter, the export records the checkpoint's vision graph and
its `vision_preprocess` graphs, and the engine serves images from them
([multimodal serving](../multimodal.md#artifacts-and-flags)). The engine reads
the image layout and prompt tokens from the artifact's `vision_config.json`
and hands them to the orchestrator through `GetModelInfo`. The nightly smoke
serves this artifact with a BF16 latent and batch 64.

## Verification

Checked on 2026-12-01 at `main` `7bf225dbca1`, on eight MI355X GPUs, with the
DSpark artifact above (batch 32, 32768 tokens, FP8 KV, sampled proposals,
capture on):

| Check                                        | Result          |
|----------------------------------------------|-----------------|
| Graphs captured at boot                      | 192             |
| `gsm8k_cot_llama`, 320 questions, 32 at once | 0.9844 ± 0.0069 |
| gsm8k wall time                              | 82.3 s          |
| Verify step, one request                     | 20.4 ms         |
| Verify step, one request, 22k-token prompt   | 20.9 ms         |

Every decode step verified drafts (engagement 1.0, no fallbacks). The
captured keys hold the HIP splits of the two MLA leaves, at the verify and the
draft width. The artifact boot reads each split from the kernels' dispatch
resolver, as MAX Serve does.

On 2026-12-02 the same pairing, exported with prefix caching on, served with
multi-prefill and prefix caching on:

| Check                                               | Result                                   |
|-----------------------------------------------------|------------------------------------------|
| A 22,226-token prompt, sent twice                   | Second reply identical, 22,144 cached    |
| The same request, cold then warm                    | 1.87 s, then 0.42 s                      |
| 16 distinct ~31.7k-token recall prompts at once     | 16/16 correct, 35 s                      |
| The same 16 again, every prompt a hit               | 16/16 correct, 9 s                       |

## Limits

- TP8 only, on MI355X. The 96 MLA query heads need at least two devices, and
  the checkpoint needs eight.
- No disaggregated role: the engine refuses a P/D role on an artifact with
  recurrent state or speculative decoding.
- Overlap is not verified for K3.

## Related docs

- [Serving a pipeline artifact](../serving.md#serving-a-pipeline-artifact) —
  the boot that serves K3.
- [Speculative decoding](../speculative-decoding.md#serving-from-a-pipeline-artifact)
  — the fused `spec_decoder` graph and its capture.
- [Recurrent state](../recurrent-state.md) — state pools and the verify ring.
- [Orchestrator serving](../orchestrator-serving.md) — the Rust
  orchestrator's K3 fast path and `--pipeline-artifact`.
