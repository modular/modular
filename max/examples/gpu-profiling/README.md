# Mojo GPU profiling examples

This directory contains code examples for the
[Measure and profile a kernel](https://max.modular.com/gpu/measure-and-profile/)
page of the [MAX documentation](https://max.modular.com/).

## Files

This directory contains the following examples:

- `register_tile_loops.mojo`: Times two versions of a register-tiled matrix
  multiplication on the device. They differ only in whether the loops over
  each thread's accumulators are `comptime for` loops, and one runs many times
  slower than the other.

- `pixi.toml`: A [Pixi](https://pixi.sh) project file containing the project
  dependencies and task definitions.

- `BUILD.bazel`: A Bazel BUILD file for building and running the examples with
  the [Bazel](https://bazel.build/) build system.

## Run the code

This example project uses the [Pixi](https://pixi.sh/latest/) package and
virtual environment manager. Once you have installed `pixi`, you can run the
example like this:

```bash
pixi run register_tile_loops
```

To profile it, build it with line tables, so the profilers can map GPU code to
Mojo source lines. Then run it under NVIDIA Nsight Systems or Nsight Compute on
an NVIDIA GPU, or under rocprofv3 on an AMD GPU:

```bash
pixi run build
nsys profile -o register_tile_loops ./register_tile_loops
rocprofv3 --kernel-trace --stats -S -f csv -d profile -o run -- ./register_tile_loops
```
