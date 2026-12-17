# Model reference

Each page covers a model's Mach support, MEF exports, serve flags, weight
residency, and known limits. When Mach integration is pending, the page
identifies the validated run path. Behavior that applies to every model
lives in the topic docs one level up.

The **Serve path** column names the mechanism each model serves through.
**Registry** means the model has a Mach model registry entry and boots from
the MEF that entry names. **Artifact** means the model is served from a
`max export` pipeline artifact through `engine-executor`, with no registry
entry.

The registry is closed to new entries. Its contract golden says: "Do NOT add
new entries to the Mach model registry (exceptions: DI and PP). Serve a new
model from its `max export` pipeline artifact through engine-executor
instead."

A new page needs an entry in [`test_mach_coverage.py`][coverage-test], which
pins each page to the nightly benchmark cells it produces or to the reason it
has none.

| Model                                               | Serve path | Covers                                                                                                                                             |
|-----------------------------------------------------|------------|----------------------------------------------------------------------------------------------------------------------------------------------------|
| [DeepSeek-V4.1-Flash](deepseek-v4.1-flash.md)       | Artifact   | DP4/EP4 from a `max export` artifact: six KV leaves, DSpark serving, images on DSpark.                                                             |
| [MiMo-V2.6-Flash](mimo-v2.6-flash.md)               | Artifact   | ModuleV3 from a `max export` artifact at TP2/TP4, DFlash speculative decoding.                                                                     |
| [Kimi K3](kimi-k3.md)                               | Artifact   | ModuleV3 MXFP4 at TP8 on MI355X from a `max export` artifact: text and images, or text with the Inferact DSpark drafter.                           |
| [Kimi K3.1 Pro](kimi-k3.1-pro.md)                   | Artifact   | Gated-DSA ModuleV3 from a `max export` artifact: TP8 with or without its DSpark drafter, DCP8 for the target alone.                                |
| [GLM-5.3](glm-5.3.md)                               | Artifact   | ModuleV3 NVFP4 at TP8/EP8 from a `max export` artifact: MTP, DCP and PCP, DP8.                                                                     |
| [Nemotron-3.5-Lightning](nemotron-3.5-lightning.md) | Artifact   | ModuleV3 NVFP4 from a `max export` artifact at TP1/TP2, the Mamba-2 state pool.                                                                    |
| [Qwen3.8-27B](qwen3.8-27b.md)                       | Artifact   | The production deployment from a `max export` artifact: export and engine flags, MTP, DFlash2 and DSpine, orchestrator flags, request behavior.    |
| [Flint-40B](flint.md)                               | Artifact   | ModuleV3 bf16 at TP1, hybrid windowed attention, the 74 GiB export.                                                                                |
| [Muse Glimmer](muse-glimmer.md)                     | Artifact   | ModuleV3 text and images at TP1 from a `max export` artifact.                                                                                      |
| [Muse Spark](muse-spark.md)                         | Artifact   | ModuleV3 NVFP4 text and images with DSpark from a `max export` artifact: the full checkpoint at TP8/EP8 on eight B200s.                            |
| [GLM-5.3-Flash](glm-5.3-flash.md)                   | Artifact   | The `max export` artifact at TP4/EP4 and TP8/EP8 on B200, with MTP and images; pipeline-stage prefill keeps a registry entry.                      |
| [Laguna](laguna.md)                                 | Artifact   | ModuleV3 NVFP4 at TP1 from a `max export` artifact, hybrid 512-window attention, DFlash, GLM-forked tools.                                         |
| [LFM3](lfm3.md)                                     | Artifact   | ModuleV3 bf16 at TP1, windowed attention, the conv-only state pool.                                                                                |
| [Decider](decider.md)                               | Artifact   | Qwen3.5 text-only bf16 at TP1 from a `max export` artifact, the DeltaNet pool.                                                                     |
| [Beam](beam.md)                                     | Artifact   | ModuleV3 NVFP4 at TP4/EP4 from a `max export` artifact, hybrid 512-window attention, DFlash2.                                                      |
| [Inkling](inkling.md)                               | Artifact   | ModuleV3 NVFP4 text and images at TP2 from a `max export` artifact, MTP, eight short-conv rings.                                                   |
| [Inkling 2 Small](inkling-2-small.md)               | Artifact   | ModuleV3 NVFP4 text and images at TP4 from a `max export` artifact, eight short-conv rings, the `inkling2_blocks` image layout; no registry entry. |
| [DeepSeek-V4-Flash](deepseek-v4-flash.md)           | Artifact   | ModuleV3 0731 at TP2 and a TP1 fixture from a `max export` artifact: seven mixed KV leaves, raw-checkpoint weight rules with init-time stacks.     |
| [Mistral Large 4](mistral-large-4.md)               | Artifact   | ModuleV3 NVFP4 text at TP8 from a `max export` artifact: EP8 opt-in, DSpark, batch 64.                                                             |
| [Hy4-flash](hy4-flash.md)                           | Artifact   | ModuleV3 bf16 text at TP4 with its DFly drafter, a 6L fixture from a `max export` artifact, windowed and pooled MLA leaves, the Engram lookback.   |
| [Hy4-preview](hy4.md)                               | Artifact   | ModuleV3 MXFP8 at TP8 and an 8L fixture from a `max export` artifact, MTP, the quantized indexer cache.                                            |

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

## Registry contract golden

`crates/engine-cli/testdata/registry_contract.jsonl` pins every registry entry's
engine contract, one row per model and facet: its identity (stop tokens,
vocabulary, weight adaptation, spec and load capabilities, verified device
counts), then the device-major input slot map, KV geometry and bytes per page
at one device and, for a multi-device entry, at two, four and eight (plus a
`leaves@N` row per device count: the unified-pool leaves each model maps to),
the decode-capture decision, the reachable capture partition shapes, and the
verdict of `engine-cli`'s startup gates under default flags. The
`registry_contract_matches_the_golden` test in `engine-cli` fails on any row
that moves. Adding a model adds only its own rows; every existing row stays
byte-identical. After an intended change, regenerate and review the diff:

```bash
cd max/mach
MACH_REGEN_REGISTRY_GOLDEN=1 cargo test -p engine-cli registry_contract
```

[coverage-test]: ../../../../utils/benchmarking/config_generator/test/test_mach_coverage.py

## Related docs

- [Mach documentation](../README.md) — the index of every Mach doc.
