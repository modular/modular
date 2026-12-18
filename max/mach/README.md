# Mach inference engine

Mach is a Rust inference engine that serves MAX-compiled models over a tonic
gRPC API and streams generated tokens.

It loads a compiled MEF model plus its weights, batches requests continuously,
and serves an OpenAI-independent gRPC token stream (`engine-cli`). It runs on
GPU via MAX/MLRT and supports greedy and sampled decoding,
grammar-constrained (structured) output, tool calling, speculative decoding
(MTP, DFlash and DSpark), overlap scheduling, device graph capture and replay,
expert, data and pipeline parallelism, prefill/decode disaggregation, image and
video input, and FLUX.2-Klein image generation.

## Start here

| I want to             | Go to                                                              |
|-----------------------|--------------------------------------------------------------------|
| Browse all docs       | [Documentation index](docs/README.md)                              |
| Understand the design | [Architecture](docs/architecture.md), [Glossary](docs/glossary.md) |
| Fix a startup crash   | [Troubleshooting](docs/troubleshooting.md)                         |

## Quickest path

On a GPU box with the repository cloned and `./bazelw run //:install` done,
serve a model through `max serve` (with Mach running in process):

```bash
./bazelw run --config=release //max -- serve \
  --model-path google/gemma-4-12B-it \
  --devices gpu:0
```

Or export a pipeline artifact and run the standalone `engine-cli` gRPC server
directly:

```bash
# Export a pipeline artifact, then serve it. --config=release builds the
# optimized native libs first; a debug build serves too, but slower.
./bazelw run //max/python/max/_entrypoints:pipelines -- export --help
./bazelw run --config=release //max/mach:run -- release --help
```

No Rust install needed: the wrapper bootstraps rustup and the toolchain
`rust-toolchain.toml` pins.
