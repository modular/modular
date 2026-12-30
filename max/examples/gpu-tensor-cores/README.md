# Mojo GPU tensor core examples

This directory contains code examples for the
[Tensor cores and matrix engines](https://max.modular.com/gpu/tensor-cores/)
section of the [MAX documentation](https://max.modular.com/).

**Note:** These examples require an NVIDIA GPU from the Ampere generation
(`sm_80`) or later. On a system without an NVIDIA GPU, the program prints a
message and exits.

## Files

This directory contains the following examples:

- `int4_matmul.mojo`: A weight-only int4 matrix multiplication (W4A16) that
  dequantizes packed 4-bit weights to bfloat16 in registers with
  [`TensorCore.load_b()`](https://max.modular.com/api/mojo/layout/tensor_core/TensorCore/#load_b)
  and multiplies them on the tensor cores with float32 accumulation.

- `pixi.toml`: a [Pixi](https://pixi.sh) project file containing the project
  dependencies and task definitions.

- `BUILD.bazel`: a Bazel BUILD file for building and running the examples with
  the [Bazel](https://bazel.build/) build system.

## Run the code

This example project uses the [Pixi](https://pixi.sh/latest/) package and
virtual environment manager. Once you have installed `pixi`, you can run the
example like this:

```bash
pixi run mojo int4_matmul.mojo
```
