# Design principles

## Principles

- `max.nn` sits below `max.pipelines` and never imports `max.pipelines` or
  `max.serve`.
- `Module` holds state and the functions that use it. Features such as
  subgraphs, LoRA and training are built on top of `Module`, not added to it.
- A layer's `forward` runs eagerly as well as compiled, so layers can be
  written and tested in eager mode.
- One layer class and one `forward` cover single-GPU, tensor-parallel and
  data-parallel use. Sharding comes from the placements of the weights and
  inputs, not from separate parallel classes or per-device loops.
- Per-shard code through `Tensor.local_shards` or `local_map()` is kept to
  what placements can't express, such as expert-parallel dispatch.
- `max.nn.legacy` is deprecated ModuleV2 code and gets no new layers or
  features.
- A layer joins `max.nn` in its own reviewed PR, and only once five or more
  architectures use it, its API is stable and it isn't tied to one model
  family. It comes with a docstring example saying when to use it, unit tests,
  and a benchmark where speed matters. Until then each architecture keeps its
  own copy, and `max.nn` has no staging area with lower standards.
- A layer leaves `max.nn` only after a deprecation warning for two releases
  and a migration guide.
- Child Modules kept in a collection are held in a `ModuleList` or a subclass
  such as `Sequential`, never a raw `list`, `tuple` or `dict`, so
  `Module.descendants` and the weight loader see them.
- Weight names come from attribute paths, as in `torch.nn.Module`, and
  attributes are named the way checkpoints name them, such as `weight` and
  `bias` on a linear layer and `weight_scale` beside `weight` on a quantized
  one, so a checkpoint with a matching layout loads with no adapter.
- A layer doesn't depend on a checkpoint or its format. Weights load after the
  Module is built, so the same layer works with any checkpoint or with random
  weights.
