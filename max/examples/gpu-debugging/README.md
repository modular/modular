# Mojo GPU debugging examples

This directory contains code examples for the
[Debug a kernel](https://max.modular.com/gpu/debugging/) page of the
[MAX documentation](https://max.modular.com/). Each program contains a
deliberate bug, so you can see what the GPU debugging tools report.

## Files

This directory contains the following examples:

- `out_of_bounds_write.mojo`: A kernel that writes past the end of a device
  buffer. By default it writes one element past the end; pass a larger overrun
  as the first argument to make the GPU fault.

- `kernel_assert.mojo`: A kernel that stops itself with a failed
  `debug_assert()`, or with `abort()` when you pass `abort` as the first
  argument. Build it with `-D ASSERT=all` to compile the assertion in.

- `pixi.toml`: A [Pixi](https://pixi.sh) project file containing the project
  dependencies and task definitions.

- `BUILD.bazel`: A Bazel BUILD file for building the examples with the
  [Bazel](https://bazel.build/) build system.

## Run the code

This example project uses the [Pixi](https://pixi.sh/latest/) package and
virtual environment manager. Once you have installed `pixi`, build the example
with line tables, so the debugging tools can report Mojo source lines:

```bash
pixi run out_of_bounds_write
```

Then run it with the MAX allocator's redzones, which work on NVIDIA and AMD
GPUs:

```bash
MODULAR_DEBUG_DEVICE_ALLOCATOR=out-of-bounds ./out_of_bounds_write
```

On an NVIDIA GPU, you can also run it under Compute Sanitizer with the MAX
memory pool turned off:

```bash
MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=0 \
  compute-sanitizer ./out_of_bounds_write
```
