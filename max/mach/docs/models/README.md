# Model reference

Each page covers a model's Mach support, MEF exports, serve flags, weight
residency, and known limits. When Mach integration is pending, the page
identifies the validated run path. Behavior that applies to every model
lives in the topic docs one level up.

The **Serve path** column names the mechanism each model serves through.
**Artifact** means the model is served from a `max export` pipeline artifact
through `engine-executor`.

| Model                                               | Serve path | Covers                                                                                                                                           |
|-----------------------------------------------------|------------|--------------------------------------------------------------------------------------------------------------------------------------------------|
| [DeepSeek-V4.1-Flash](deepseek-v4.1-flash.md)       | Artifact   | DP4/EP4 from a `max export` artifact: six KV leaves, DSpark or DFly2 serving, images on DSpark.                                                  |
| [MiMo-V2.6-Flash](mimo-v2.6-flash.md)               | Artifact   | ModuleV3 from a `max export` artifact at TP2/TP4, DFlash speculative decoding.                                                                   |
| [MiMo-V2.6-Pro](mimo-v2.6-pro.md)                   | Artifact   | ModuleV3 text at TP8 from a `max export` artifact, the sliding-window KV group.                                                                  |
| [Kimi K3](kimi-k3.md)                               | Artifact   | ModuleV3 MXFP4 at TP8 on MI355X from a `max export` artifact: text and images, or text with the Inferact DSpark drafter.                         |
| [Kimi K3.1 Pro](kimi-k3.1-pro.md)                   | Artifact   | Gated-DSA ModuleV3 from a `max export` artifact: TP8 with or without its DSpark drafter, DCP8 for the target alone.                              |
| [GLM-5.3](glm-5.3.md)                               | Artifact   | ModuleV3 NVFP4 at TP8/EP8 from a `max export` artifact: MTP, DCP and PCP, DP8; pipeline stages with MTP.                                         |
| [Nemotron-3.5-Lightning](nemotron-3.5-lightning.md) | Artifact   | ModuleV3 NVFP4 from a `max export` artifact at TP1/TP2, the Mamba-2 state pool.                                                                  |
| [Qwen3.8-27B](qwen3.8-27b.md)                       | Artifact   | The production deployment from a `max export` artifact: export and engine flags, MTP, DFlash2 and DSpine, orchestrator flags, request behavior.  |
| [Qwen3.5-9B](qwen3.5-9b.md)                         | Artifact   | ModuleV3 bf16 at TP1 from a `max export` artifact: hybrid gated-DeltaNet attention, images, the `qwen3_5` format spec.                           |
| [Flint-40B](flint.md)                               | Artifact   | ModuleV3 bf16 at TP1, hybrid windowed attention, the 74 GiB export.                                                                              |
| [Muse Glimmer](muse-glimmer.md)                     | Artifact   | ModuleV3 text and images at TP1 from a `max export` artifact.                                                                                    |
| [Muse Spark](muse-spark.md)                         | Artifact   | ModuleV3 NVFP4 text and images with DSpark from a `max export` artifact: the full checkpoint at TP8/EP8 on eight B200s.                          |
| [GLM-5.3-Flash](glm-5.3-flash.md)                   | Artifact   | The `max export` artifact at TP4/EP4 and TP8/EP8 on B200, with MTP or a DFly2 drafter and images; pipeline-stage prefill from a staged artifact. |
| [Laguna](laguna.md)                                 | Artifact   | ModuleV3 NVFP4 at TP1 from a `max export` artifact, hybrid 512-window attention, DFlash, GLM-forked tools.                                       |
| [LFM3](lfm3.md)                                     | Artifact   | ModuleV3 bf16 at TP1, windowed attention, the conv-only state pool.                                                                              |
| [Decider](decider.md)                               | Artifact   | Qwen3.5 text-only bf16 at TP1 from a `max export` artifact, the DeltaNet pool.                                                                   |
| [Beam](beam.md)                                     | Artifact   | ModuleV3 NVFP4 at TP4/EP4 from a `max export` artifact, hybrid 512-window attention, DFlash2.                                                    |
| [Inkling](inkling.md)                               | Artifact   | ModuleV3 NVFP4 text and images at TP2 from a `max export` artifact, MTP, eight short-conv rings.                                                 |
| [Inkling 2 Small](inkling-2-small.md)               | Artifact   | ModuleV3 NVFP4 text and images at TP8 from a `max export` artifact, eight short-conv rings, the `inkling2_blocks` image layout.                  |
| [DeepSeek-V4-Flash](deepseek-v4-flash.md)           | Artifact   | ModuleV3 0731 at TP2 and a TP1 fixture from a `max export` artifact: seven mixed KV leaves, raw-checkpoint weight rules with init-time stacks.   |
| [Mistral Large 4](mistral-large-4.md)               | Artifact   | ModuleV3 NVFP4 text at TP8 from a `max export` artifact: EP8 opt-in, DSpark, batch 64.                                                           |
| [Hy4-flash](hy4-flash.md)                           | Artifact   | ModuleV3 bf16 text at TP4 with its DFly drafter, a 6L fixture from a `max export` artifact, windowed and pooled MLA leaves, the Engram lookback. |
| [Hy4-preview](hy4.md)                               | Artifact   | ModuleV3 MXFP8 at TP8 and an 8L fixture from a `max export` artifact, MTP, the quantized indexer cache.                                          |
| [Gemma 4 31B](gemma-4-31b.md)                       | Artifact   | ModuleV3 at TP2 from a `max export` artifact: MTP at K = 3 with opt-in per-row verify widths, images; BF16 checkpoint measured.                  |
| [Ergo](ergo.md)                                     | Artifact   | ModuleV3 MXFP4 experts at W4A8 at TP8 from a `max export` artifact, an 8L fixture, hybrid 512-window attention.                                  |

## Page template

Every model page follows the same shape, so two model pages can be read side
by side: the slot names are fixed, and a page leaves out an optional slot
rather than inventing a section to fill it.

```text
# <Model name>

<intro paragraph: what the model is and how Mach serves it>
<fact table, when the model has a spec table>

## State and KV          optional
## Weights               optional
## Export                optional
## Serve                 required
<feature sections>       page-specific
## Verification          optional
## Limits                required
## Related docs          required
```

`State and KV`, `Weights`, `Export` and `Verification` are optional because
a model may not have them. `Serve`, `Limits` and `Related docs` are always
present. The feature sections are the page's own, and they go between `Serve`
and `Verification` or `Limits`.

## Related docs

- [Mach documentation](../README.md) — the index of every Mach doc.
