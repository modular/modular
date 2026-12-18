# Design principles

## Principles

- `PipelineConfig`, `MAXModelConfig` and `ModelManifest` are built once with
  their final values. No new code changes or copies one of them after it is
  built.
- Code in `max.pipelines` outside `architectures/` never imports a specific
  architecture, so removing a model means deleting its directory and its
  registry entries.
- Shared pipeline code, such as batch processors, input types and memory
  planners, joins `max.pipelines.lib` in its own reviewed PR once five or more
  architectures use it. Until then each architecture keeps its own copy.
- A single-model pipeline's `ModelManifest` uses the role `main`, and each
  component of a multi-component pipeline gets its own role.
- A new Module names its attributes to match the source checkpoint, so loading
  it needs no adapter. An adapter is only for a different layout, such as
  stacked QKV, or for a Module that loads more than one checkpoint format.
- A weight adapter wraps the source loader and serves the names the Module asks
  for. It never changes the source weights or copies the whole checkpoint, and
  it reads only the tensors it needs.
- `adapt_loader` is a `@staticmethod`, so an adapter's behavior comes from the
  Module class alone, not from an instance or its config.
