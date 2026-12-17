# Design records

These are Mach's design records: a decision taken at a point in time, so
check the code before relying on one. A record's own status line says whether
the decision is live, partial or superseded.

The live mechanics live in the reference pages one level up — start at the
[documentation index](../README.md).

## Contents

| [Jenga KV cache for mach](jenga_kv.md)                                        | Implemented               | 2026-10-16 | Replacing Mach's per-class KV managers with one Jenga arena: one pool, every cache state a leaf, fungible huge pages. Landed as PR #103851 (commit `2ca95601c19`); superseded in part by #104908 (allocator) and #104138 (PLE workspace). |
|-------------------------------------------------------------------------------|---------------------------|------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [Jenga KV test parity with MAX](jenga_test_parity.md)                         | Implemented               | 2026-10-26 | Mapping MAX's Jenga tests onto Mach's unified-pool tests, and which of them do not apply.                                                                                                                                                 |
| [Side-stream peer copies on the Driver C interface](peer-copy-driver-capi.md) | Implemented               | 2026-11-16 | How cross-replica KV peer copies map onto the driver C interface.                                                                                                                                                                         |
| [Vision preprocessing as a pipeline artifact role](vision-preprocess-role.md) | Partly implemented        | 2026-10-30 | Expressing vision preprocessing as an artifact `vision_preprocess` role rather than a per-model code path. Slices 1 to 4 are done; the remaining slices still run the Rust path.                                                          |
| [Block-diffusion text generation in Mach](block-diffusion-serving.md)         | Implemented               | 2026-11-13 | Serving block-diffusion text generation from a `max export` artifact, gated by gsm8k parity against the Python pipeline.                                                                                                                  |

## Related

- [KV cache](../kv-cache.md) — the unified KV pool as it works today.
- [Jenga KV principles](../jenga-kv-principles.md) — the non-negotiable rules
  for touching KV memory.
- [Internal notes](../internal/README.md) — dated notes, measurement records
  and superseded designs.
