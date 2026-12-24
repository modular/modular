# Exercise 2: the dragonfly kernel library

Build graphs that need matmul and layer norm, and route those ops to the
hand-written dragonfly kernels. Along the way you'll use weights, which are
graph constants bound at load time.

Edit `ex2_dragonfly_kernels.py`. Check your work with:

```bash
./bazelw test --test_output=streamed \
  //plugins/dragonfly/examples/max-exercises:test_ex2_dragonfly_kernels
```

## Background

### Ops, kernels, and registrations

Every graph op has an `mo.*` name: `x @ w` becomes `mo.matmul`,
`ops.layer_norm()` becomes `mo.composite.reduce.layer_norm`, and `ops.softmax()`
becomes `mo.composite.reduce.softmax`. When the graph compiler lowers an op, it
looks the name up in the graph's kernel library and calls the matching Mojo
struct:

```mojo
@extensibility.register("mo.composite.reduce.softmax", DRAGONFLY)
struct Softmax:
    @staticmethod
    def execute[axis: Int](
        output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        ...  # launch a device kernel on ctx
```

That excerpt is the dragonfly softmax registration in
`plugins/dragonfly/max/kernels/src/builtin_kernels/qaic/softmax/softmax.mojo`.
`DRAGONFLY`, from `qaic/_device.mojo`, limits the registration to dragonfly
devices. The built-in library registers its own kernels under the same names,
written for CPUs and GPUs.

The dragonfly library is the package `builtin_kernels.qaic`. The graph compiler
loads every package under `builtin_kernels` that is on the Mojo import path, so
every graph sees the dragonfly registrations next to the built-in ones, with
nothing to attach. For an op both register, a dragonfly device picks the
dragonfly kernel because `DRAGONFLY` selects fewer devices than the built-in
`ACCELERATOR`.

> [!CAUTION]
> An op the dragonfly library doesn't register falls back to the generic GPU
> kernel. On dragonfly that fails to compile or hangs the device, and a hung
> device can fail unrelated tests that run on it afterward. See "Shared-device
> discipline" in `plugins/dragonfly/CLAUDE.md`.

The dragonfly registrations carry no device filter, so once the library is
attached they also replace the CPU kernels in that graph. They're written for
dragonfly only, and some, such as softmax, raise on any other target. That's why
the tests compare against numpy and not against a MAX CPU run.

### Weights

A `Weight` is a named graph constant. Declare it inside the graph with a name,
dtype, shape, and device, use it like any other `TensorValue`, and supply the
data when you load:

```python
w = Weight("linear.weight", DType.float16, [out_dim, in_dim], device=dev_ref)
...
model = session.load(graph, weights_registry={"linear.weight": w_np, ...})
```

The session uploads the arrays once. They don't appear in `model.execute()`.

## Tasks

1. `build_linear_graph()`: `x @ weight.T + bias`, with the dragonfly library
   attached. Weights use the PyTorch `nn.Linear` layout, `[out, in]`.
2. `build_residual_mlp_graph()`: `x + c_proj(gelu_tanh(c_fc(layer_norm(x))))`,
   the second half of a GPT-2 block. Factor out a helper for the linear layer.

`compile_with_weights()` is given: it's `compile_graph()` from exercise 1 plus
the `weights_registry`.

All tensors are fp16. The dragonfly matmul asserts `c.dtype == float16`, and the
rest of the library is written and tuned for fp16.

## What runs on the device

Open `plugins/dragonfly/max/kernels/src/builtin_kernels/qaic/declarative.mojo`
and read `MatmulOp`, which runs every `mo.matmul`. Two things in it come
straight from your graph:

- `transpose_b` is how `x @ weight.T` reaches the kernel. `MatmulTranspBPattern`
  in `GraphCompiler/lib/MODialect/Patterns/Fusion.cpp` rewrites
  `matmul(A, transpose(B))` into one matmul with `transpose_b` set, so the
  transpose never runs as a separate op.
- The fused output `c` is how the bias add, and in task 2 the GELU, reach the
  kernel. The graph compiler fuses trailing elementwise ops into the matmul's
  output, and the kernel writes each result through `c.store`, which runs
  them, so `c_fc` + bias + GELU is one launch.

Every dragonfly kernel decides its own work split. The matmul spreads over
`DRAGONFLY_NUM_CORES` NSPs; the softmax launches with `grid_dim=num_cores,
block_dim=NPU_ALL_THREADS`. The `grid_dim`/`block_dim` arguments are a dragonfly
reinterpretation of the GPU launch API: NSP count and a thread bitmask.

## Questions

- Find every `@extensibility.register("mo.` line under
  `plugins/dragonfly/max/kernels/src/builtin_kernels/qaic/`. Which of them did
  your two graphs use?
- In task 2, how many kernel launches would you expect per `execute()`? Count
  the ops that can't fuse into a neighbor.
- `test_linear` runs the same compiled model with 1, 5, and 64 tokens. Read
  `matmul_device` in
  `plugins/dragonfly/max/kernels/src/builtin_kernels/qaic/matmul/adapter.mojo`:
  which path does the 1-token (decode) case take, and why does it avoid the
  matrix engine?
