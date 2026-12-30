# Design records

These are Mach's design records: a decision taken at a point in time, so
check the code before relying on one. A record's own status line says whether
the decision is live, partial or superseded.

The live mechanics live in the reference pages one level up — start at the
[documentation index](../README.md).

## Contents

| [Side-stream peer copies on the Driver C interface](peer-copy-driver-capi.md) | Implemented               | 2026-11-16 | How cross-replica KV peer copies map onto the driver C interface.                                                                                                                                                                         |
|-------------------------------------------------------------------------------|---------------------------|------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [Vision preprocessing as a pipeline artifact role](vision-preprocess-role.md) | Partly implemented        | 2026-10-30 | Expressing vision preprocessing as an artifact `vision_preprocess` role rather than a per-model code path. Slices 1 to 7 are done, and the per-family Rust preprocessors are deleted.                                                     |
| [Block-diffusion text generation in Mach](block-diffusion-serving.md)         | Implemented               | 2026-11-13 | Serving block-diffusion text generation from a `max export` artifact, gated by gsm8k parity against the Python pipeline.                                                                                                                  |

## Related

- [KV cache](../kv-cache.md) — the unified KV pool as it works today.
- [Jenga KV principles](../jenga-kv-principles.md) — the non-negotiable rules
  for touching KV memory.
