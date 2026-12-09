# MAX Contrib

`max-contrib` is the community model package for MAX, and `max[contrib]`
installs it:

```bash
pip install "max[contrib]"
max serve --model Qwen/Qwen3-8B
```

The package contributes model architectures to MAX's architecture registry, so
`max serve` finds them without a `--custom-architectures` flag. MAX imports
`max_contrib` by module name when it builds the registry. Qwen3
(`Qwen3ForCausalLM`, `Qwen3MoeForCausalLM`) and Gemma 3 (`Gemma3ForCausalLM`,
`Gemma3ForConditionalGeneration`) are the first entries; a community
architecture replaces a built-in one with the same name and task.

Qwen3 text generation and both Gemma 3 architectures run from this package when
it is installed. Gemma 3 has one implementation, written in ModuleV3, so
`--prefer-module-v3` does not change which one serves. Without the extra,
`max serve` doesn't find these architectures, and a Qwen3 text request stops
with an error naming `max[contrib]` rather than loading another task's
architecture.

## Layout

The Python package is `max/contrib/python/max_contrib`, one directory per model
family, and each directory holds the family's own files:

```text
max/contrib/python/max_contrib/
├── __init__.py                 # LAZY_ARCHITECTURES, ARCHITECTURES
└── architectures/
    ├── __init__.py             # builds ARCHITECTURES on access
    ├── gemma3/
    └── qwen3/
```

`arch.py` in a family directory declares `SupportedArchitecture` objects, the
model graph and weight adapters sit beside it, and the family's `__init__.py`
re-exports the declarations. `max_contrib.LAZY_ARCHITECTURES` lists each
architecture's `(name, module, symbol)`, which MAX registers lazily, and
`max_contrib.ARCHITECTURES` lists the declarations for the
`--custom-architectures` path. A new family also goes into `all_deps.bzl`, which
feeds the wheel and conda package.

MAX asks for the newer architecture name for a checkpoint first and falls back
to the base name. Qwen3 text generation shares `Qwen3ForCausalLM` with the
built-in Qwen3 embeddings architecture, so MAX tells the two apart by task: a
lookup for a task that an architecture does not serve raises an error naming
that architecture instead of running another task's implementation.

## Neutral built-in packages

The Qwen3 text architectures live here, but the config and layers that
built-in architectures also read stay in the built-in tree, in neutral packages
that both trees import. Gemma 3 imports no other architecture: its directory
holds its own config and layers.

- `max/python/max/pipelines/architectures/gemma_common/` holds the graph-API
  `Gemma3Config` and `layers/`, which Gemma 4, Gemma 4 Assistant, and the layer
  benchmarks read.
- `max/python/max/pipelines/architectures/qwen3_common/` holds `Qwen3Config`,
  `layers/`, and `text_encoder/`, which InternVL, FLUX.2, and the layer
  benchmarks read. The community Qwen3 family serves the same text model, so
  it carries its own copy of the config and of the attention and MoE gate
  layers rather than importing the built-in architecture.

The packages are neutral, not community, because core code must never import
`max_contrib`: a distribution that core imports would make `max-contrib` a
requirement of `max`. A built-in consumer that only needs the text field set,
such as Gemma 4, declares those fields itself instead of subclassing
`Gemma3Config`.

## Engines

A community architecture reaches the Rust engine through a pipeline artifact:
MAX writes the architecture's compiled graphs with `max export`, and the Rust
engine boots the `.m` artifact. Each supported checkpoint and configuration
needs a verified export and Rust boot. The community Qwen3 text and MoE
implementations still name `max.nn.legacy` decoders, which MAX 27.1 removes, so
both need a migration and a verified export before then. Qwen3 MoE also has a
separate expert-parallel MEF route in Mach, which does not establish the `.m`
route.

## Contributing

See [Contribute a model to MAX
Contrib](https://max.modular.com/develop/contrib-models/): it covers the
package layout, the registration contract, and what MAX 27.1 requires of an
architecture.
