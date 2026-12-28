# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with
code in this repository.

## Repository Overview

This is the `max` directory of Modular AI's codebase containing the MAX platform
SDK, APIs, and tools. The SDK provides:

- **Graph API**: High-level API for building and executing computational graphs
- **Driver API**: Low-level interface for device and tensor management
- **Engine API**: Inference session management and execution
- **Max Python APIs**: Python bindings for MAX platform functionality
- **Pipelines**: Pre-built architectures for LLMs and other models
- **Serving**: Production-ready model serving infrastructure

## Build Commands

### Building SDK Components

```bash
# Build all SDK targets
./bazelw build //max/...

# Build specific components
./bazelw build //max/python/max
./bazelw build //max/python/max/_entrypoints:pipelines
./bazelw build //max/python/max/serve

# Build and install MAX CLI
./bazelw run //max/python/max/_entrypoints:pipelines
```

### Running Tests

```bash
# Run all max tests
./bazelw test //max/...

# Run specific test suites
./bazelw test //max/tests/integration/graph
./bazelw test //max/tests/integration/architectures/llama3_modulev3:tests_gpu

# Run tests with specific arguments
./bazelw test --test_arg=-k --test_arg=test_attention \
  //max/tests/integration/architectures/llama3_modulev3:tests_gpu

# Run GPU tests remotely
bt-b200 //max/tests/integration/architectures/llama3_modulev3:tests_gpu
```

## Key SDK Components

### Graph API (`//max/python/max/graph`)

- Core graph construction and manipulation
- Operations library (`ops/`)
- Weight loading and management
- Quantization support

### Pipelines (`//max/python/max/pipelines`)

- Pre-built model architectures (`architectures/`)
- Configuration management
- Tokenization and sampling
- Memory estimation and optimization

### Serving Infrastructure (`//max/python/max/serve`)

- API server implementation
- Request routing (OpenAI, Open Responses, SageMaker compatible)
- Scheduler for efficient batch processing
- KV cache management for LLMs
- Performance monitoring and telemetry

### Engine API (`//max/python/max/engine`)

- Inference session management
- Input/output processing
- Model loading and execution

## Development Workflow

### Running Pipelines

```bash
# Generate text with a model
./bazelw run //max/python/max/_entrypoints:pipelines -- generate \
  --model modularai/Llama-3.1-8B-Instruct-GGUF \
  --prompt "Hello, world!"

# Serve a model locally
./bazelw run //max/python/max/_entrypoints:pipelines -- serve \
  --model modularai/Llama-3.1-8B-Instruct-GGUF

# Run with custom configuration
./bazelw run //max/python/max/_entrypoints:pipelines -- generate \
  --model model.gguf \
  --max-new-tokens 256 \
  --temperature 0.7
```

### Working with Graph API

```python
# Example graph construction
from max.graph import Graph, TensorType
from max.graph.ops import matmul, relu

g = Graph()
with g:
    x = g.arg(TensorType(shape=(None, 768), dtype=DType.float32))
    w = g.const(weight_data)
    y = matmul(x, w)
    z = relu(y)
    g.output(z)

# Compile and execute
session = InferenceSession(g)
result = session.run(input_data)
```

### Adding New Pipeline Architectures

Create the package under `max/python/max/pipelines/architectures/` by copying
the closest one. `olmo3/` registers a bare decoder module; `llama3_modulev3/`
adds a `pipeline_model` and a `model.py` on top of that.

Register it in these places:

1. `arch.py` builds a `SupportedArchitecture`. Its `name=` must match the
   `architectures[0]` string in the checkpoint's `config.json`.
2. `max/python/max/pipelines/architectures/__init__.py` adds a
   `_LazyArch(name, ".module", "symbol")` entry to `lazy_architectures`, which
   `register_all_models()` hands to `PIPELINE_REGISTRY.register_lazy`, so the
   module is imported the first time the architecture is requested.
3. `max/python/max/pipelines/architectures/all_arches.bzl` adds the package to
   `ALL_ARCHITECTURES`, which fills the `deps` and `ignore_extra_deps` of
   `//max/python/max/_entrypoints` and the integration test targets. A package
   left out of that list is absent from the bazel venv.

`SupportedArchitecture` (`max/python/max/pipelines/lib/arch_lookup.py`) lists
every field and carries a worked registration example in its docstring. Check
`arch.py` against a neighbor before adding fields.

`--custom-architectures` is the escape hatch for a package that is not merged
yet: it imports the module you point at and reads its `ARCHITECTURES` list.

Build new architectures and features on ModuleV3 (`max.nn.Module`), never on
`max.nn.legacy`. Architectures still on the legacy `Module` are moving to
`max_private/legacy_architectures/` until production leaves them. Never import
from that directory or copy code out of it.

## Testing Guidelines

Invoke the `presubmit-test-policy` skill before adding a test here. Committed
layer and function tests are surface checks that don't compile the graph.
Numerics belong in Mojo kernel tests, and a committed compiling or GPU
function test must meet the skill's exception bar. Development-time
compilation and reference comparisons are encouraged; leave them out of the
PR.

### Unit Tests

- Graph API tests: `//max/tests/integration/graph`
- Pipeline tests: `//max/tests/integration`
- Serving tests: `//max/tests/integration/serve`

### Integration Tests

```bash
# Test full pipeline execution
./bazelw test //max/tests/integration/architectures/llama3_modulev3:tests_gpu

# Test serving infrastructure
./bazelw test //max/tests/integration/serve:tests_cpu_hf
```

### Avoid Per-Test Graph Recompilation

Building a `Graph` and calling `InferenceSession.load(...)` inside every
test case (or inside a `function`-scoped fixture) is one of the top
causes of timeout-based flakes in MAX integration tests. Locally the
compile cost may look modest, but on shared BuildBuddy CI workers CPU
contention inflates compile time substantially — multiplying that by
the number of cases is what pushes suites past their timeout. The
blow-up is in CI, not locally.

- **Antipattern**: building a `Graph` and calling `session.load(...)` inside
  each `def test_*` or inside a `function`-scoped fixture when the cases only
  differ in payload data, not graph structure.
- **Why it matters**: on contended BuildBuddy workers each recompile is far
  slower than locally; multiplying that by per-case repetition is the
  dominant cost driver and the most common trigger for timeout-based flakes.
- **Pattern to apply**: put `InferenceSession` and each unique compiled graph
  behind `scope="module"` (or `scope="session"`) fixtures. Split the work into
  a builder (`build_*` returns the compiled model + any resources like a
  `PagedKVCacheManager`) and an executor (claims/runs/releases per call).
  Parametrize per-case inputs separately and have each test consume the
  compiled-model fixture.
- **Use `shard_count` to parallelize compilations**: a module-scoped fixture
  deduplicates within a pytest process, but each shard runs its own process.
  When a test file has multiple tests that need distinct compiles, use Bazel
  test sharding instead of splitting into separate files. Add `shard_count` or
  `per_test_shard_count` to the BUILD rule:

  ```bzl
  modular_py_test(
      name = "tests",
      srcs = ["test_attention.py", ...],
      # 4 tests → 4 shards: one test per shard, compiles run in parallel
      per_test_shard_count = {
          "test_attention.py": 4,
      },
  )
  ```

  Sharding distributes tests across CI workers via round-robin. Each shard
  runs as its own pytest process, so tests that would serialize locally now
  compile in parallel across separate workers.

  On a GPU test, each shard holds a GPU while it compiles, so sharding cuts
  the wall clock but not the GPU time. Precompile first (next item), and
  shard only what still runs on the GPU. See
  [GPU test cost](../AGENTS.md#gpu-test-cost).
- **Move the compiles off the GPU worker entirely**: a GPU test that compiles
  its own graphs can set `precompile_mefs = True` on its `modular_py_test`.
  Bazel then runs the test once as a CPU build action to record what each
  `session.load` compiles to, and the GPU run initializes those artifacts.
  Nothing in the test changes. Record without a GPU with
  `./bazelw build --config=remote-b200 //pkg:my_test.mefs`; see
  `docs/internal/CompileOnCpuRunOnGpu.md`.
- **Reference**: see
  `max/tests/integration/architectures/gemma4/test_attention.py` which uses
  `per_test_shard_count = 4` to parallelize bf16 vs fp8-local vs fp8-global
  tests. Shared fixtures sit in `gemma4/conftest.py`; `build_max_attention` /
  `execute_max_attention` helpers live in `_attention_helpers.py`. Also see
  `max/tests/integration/nn/kv_cache/conftest.py` for the simpler session-scoped
  `InferenceSession` fixture pattern.

### Performance Testing

```bash
# Benchmark model performance
./bazelw run //max/python/max/_entrypoints:pipelines -- benchmark \
  --model model

# Profile model execution
./bazelw run //max/python/max/_entrypoints:pipelines -- profile \
  --model model
```

### Logit Verification Testing

To verify that pipeline outputs match PyTorch reference implementations:

```bash
# 1. Generate logits with MAX pipeline
./bazelw run //max/tests/integration/tools:generate_llm_logits -- \
  --device gpu \
  --framework max \
  --pipeline meta-llama/Llama-3.1-8B-Instruct \
  --encoding bfloat16 \
  --output /tmp/max-logits.json

# 2. Generate logits with PyTorch reference
./bazelw run //max/tests/integration/tools:generate_llm_logits -- \
  --device gpu \
  --framework torch \
  --pipeline meta-llama/Llama-3.1-8B-Instruct \
  --encoding bfloat16 \
  --output /tmp/torch-logits.json

# 3. Compare the logits
./bazelw run //max/tests/integration/accuracy:verify -- \
  --eval-metric cos,kl,tol \
  --relative-tolerance 1e-2 \
  --absolute-tolerance 1e-5 \
  --cos-dist-threshold 0.001 \
  --kl-div-threshold 0.01 \
  /tmp/max-logits.json /tmp/torch-logits.json

# Run verification pipeline directly (combines all steps)
./bazelw run //max/tests/integration/accuracy:verify_pipelines -- \
  --pipeline meta-llama/Llama-3.1-8B-Instruct-bfloat16 \
  --devices='gpu'

# Trigger Pipeline Logit Verification GitHub workflow (runs logit verification on CI)
gh workflow run "Pipeline Logit Verification" --ref <branch-name>
```

## Architecture Patterns

### Layer Implementation Pattern

Most neural network layers follow this structure:

1. Define configuration in `config.py`
2. Implement graph construction in layer class
3. Add weight loading in `weight_adapters.py`
4. Register with appropriate base class

### Memory Management

- Use `max.graph.weight.Weights` for efficient weight management
- Implement lazy loading for large models
- Use memory estimation before allocation

### Distributed Execution

- Models can be distributed across devices using `transfer_to` ops
- Implement custom sharding strategies in model classes
- Use collective operations for cross-device communication

### Experimental Tensor API Style

When writing model code that uses `max.tensor.Tensor` (modulev3
architectures and `max.nn` layers), prefer Python operator syntax
and instance methods over `F.*` functional calls.

- Use `x @ w` not `F.matmul(x, w)`
- Use `w.T` not `F.transpose(w)` (transposes last two dims)
- Use `x.split(sizes, axis)` not `F.split(x, sizes, axis)`
- Use `x.reshape(shape)`, `x.cast(dtype)`, `x.squeeze(axis)` over their
  `F.*` equivalents
- Arithmetic operators (`+`, `-`, `*`, `/`, `**`, `-x`) are preferred over
  `F.add`, `F.sub`, `F.mul`, `F.div`, `F.pow`, `F.negate`

## Common Development Tasks

### Accessing HuggingFace Model Configurations

When investigating model issues or comparing configurations between models:

1. **Model configurations are available on HuggingFace**:
   - Format: `https://huggingface.co/{org}/{model}/blob/main/config.json`
   - Example:
     `https://huggingface.co/google/gemma-4-12B-it/blob/main/config.json`

2. **For gated models requiring authentication**:

   ```bash
   # Check if HF_TOKEN is set
   echo "HF_TOKEN is: ${HF_TOKEN:-(not set)}"

   # If not set, warn the user that they need to set it
   # export HF_TOKEN=your_huggingface_token_here

   # Use HF_TOKEN with curl to access configs
   curl -s -H "Authorization: Bearer $HF_TOKEN" \
     https://huggingface.co/{org}/{model}/resolve/main/config.json | python3 -m json.tool

   # Example for a gated Llama model:
   curl -s -H "Authorization: Bearer $HF_TOKEN" \
     https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/resolve/main/config.json | python3 -m json.tool
   ```

3. **Model versions are locked in**:
   - Our CI runners resolve models offline against a lockfile of exact revision
     hashes, kept with the internal HuggingFace cache populator that downloads
     them (`CloudInfra/services/huggingface-cache-populator/hf-repo-lock.tsv`,
     not present in the open-source tree)
   - This ensures reproducible builds and tests

### Adding New Operations

1. Implement operation in `//max/python/max/graph/ops/`
2. Add C++ binding if needed in `//max/python/max/_core/`
3. Write comprehensive tests
4. Update the existing documentation: the operation's docstring (the Python
   API reference is generated from it) and any guide page that covers the
   operation. New public docs pages need a DOCS ticket in a commit message
   after `END_PUBLIC` (for example, `Related to DOCS-1234.`). Search Linear
   for one that asks for the page, and ask the user when there is none.
   The DOCS-ticket check reads the commit messages, not the branch name,
   PR title, or description.

### Working with Weights

```python
# Load weights from different formats
from max.graph.weights import load_pytorch, load_gguf, load_safetensors

weights = load_gguf("model.gguf")
weights = load_pytorch("model.pt")
weights = load_safetensors("model.safetensors")
```

## Important Notes

- Always run formatting before committing: `./bazelw run //:format`
- Use type hints throughout Python code
- Write comprehensive tests for new features
- Document new architectures in `architectures/README.md`
- Performance improvements should include benchmarks
