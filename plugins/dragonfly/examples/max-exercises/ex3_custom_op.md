# Exercise 3: a dragonfly custom op in Mojo

Write a kernel, register it as a graph op, and call it from Python. The op is
`gelu_tanh(x + bias)`, the middle of a GPT-2 MLP and the same math exercise 1
built from generic ops. This is where your hardware knowledge pays off: the
starting point uses one thread on one NSP, and you'll spread it over the whole
device.

Edit `ex3_custom_op.py` and `ex3_kernels/bias_gelu.mojo`. Check your work with:

```bash
./bazelw test --test_output=streamed \
  //plugins/dragonfly/examples/max-exercises:test_ex3_custom_op
```

If you haven't written Mojo before, skim `examples/npu-intro/` in this plugin
first. Mojo looks like Python but compiles ahead of time: `def` declares every
function, `comptime` marks compile-time values and branches, and square brackets
carry compile-time parameters. The `mojo-syntax` skill in `.agents/skills/` of
the monorepo lists what changed recently.

## Background

A custom op has three layers. All three are in `ex3_kernels/bias_gelu.mojo`, and
`dragonfly_bias_gelu_naive` is a complete example of each.

1. The device kernel: a plain function taking pointers and scalars.

   ```mojo
   def bias_gelu_naive_kernel[dtype: DType](
       output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
       ...,
       rows: Int,
       cols: Int,
   ):
   ```

   Every launched worker runs the whole function. A worker finds its identity
   with the helpers in `qaic_max.target`. `npu_work_range(n)`
   returns this worker's half-open `(start, end)` range: a contiguous chunk of
   `ceil(n / workers)` items, so the last workers can get fewer items or none.

2. The registration: a struct with a static `execute()`, which runs on the host
   when the graph reaches the op.

   ```mojo
   @extensibility.register("dragonfly_bias_gelu_naive", DRAGONFLY)
   struct BiasGeluNaive:
       @staticmethod
       def execute(
           output: Some[Output & Tensor],
           x: Some[Input & Tensor],
           bias: Some[Input & Tensor],
           ctx: DeviceContext,
       ) raises:
           comptime assert conforms_to(type_of(output), TileTensorable)
           comptime dtype = type_of(output).dtype
           comptime assert type_of(output).rank == 2
           ...
   ```

   `DRAGONFLY`, defined at the top of the file, limits the op to dragonfly
   devices. Outputs come first, then inputs, in the order the graph passes them.
   Dragonfly devices report `target == "gpu"`. The `comptime assert` lines pin
   each tensor's dtype and rank. `to_tile_tensor[dtype]()` gives a `TileTensor`
   view of a tensor, whose `.ptr` is its device address, and
   `shape()[i].value()` is its runtime extent.

3. The launch, inside `execute()`:

   ```mojo
   ctx.enqueue_function[bias_gelu_naive_kernel[dtype]](
       <kernel args>, grid_dim=Dim(1), block_dim=Dim(0x1)
   )
   ```

   On dragonfly, `grid_dim` is the number of NSPs and `block_dim` is a thread
   bitmask, not a thread count. `NPU_NUM_CORES` is the NSP count of the target
   the kernels are compiled for, a compile-time constant. `hvx_mask()` selects
   the vector threads and leaves out the matrix/DMA thread. The launch wraps the
   kernel in the device entry point and packs each pointer into its own buffer
   descriptor. That's why a kernel can only dereference pointers it receives
   directly as arguments.

On the Python side, a custom op is one graph node:

```python
with Graph("g", input_types=[...], custom_extensions=[KERNELS_DIR]) as graph:
    (out,) = ops.custom(
        name="dragonfly_bias_gelu_naive",
        device=dev_ref,  # becomes execute's `target`
        values=[x, bias],  # inputs, in execute's order
        out_types=[x.type],  # one TensorType per output
    )
    graph.output(out.tensor)
```

## Tasks

1. `build_custom_op_graph()` in `ex3_custom_op.py`: build the graph above for
   any op name. Run the test now; `test_naive_op` should pass.
2. `bias_gelu_kernel()`: take this worker's rows from `npu_work_range()` and
   loop over them. For each row, call a helper that processes the row in
   vector-width chunks:

   ```mojo
   comptime width = simd_width_of[dtype, target=get_gpu_target()]()  # 64 fp16
   var v = x_row.unsafe_load[width=width](c)  # one 128-byte vector
   out_row.unsafe_store(c, gelu_tanh(v))
   ```

   Mark the per-row helper `@inline(.never)`. Inlining a SIMD loop into a
   runtime loop around it hangs the dragonfly JIT; the comments on `elemwise()`
   in `plugins/dragonfly/max/kernels/src/qaic/elemwise.mojo` describe it.
   `ptr.unsafe_offset(n)` gives you the row's start pointer.
3. `BiasGelu.execute()`: raise if `cols` isn't a multiple of the vector width,
   then launch on all NSPs with the vector-thread mask.

Keep the math in fp16, 64 lanes at a time:

- `tanh` on exactly 64 × fp16 (or 32 × fp32) maps to the device runtime's vector
  routine; see `unary_math_fn` in
  `plugins/dragonfly/qaic_plugin/mojo/qaic_max/backend.mojo`. Any other
  width takes the generic implementation. That's why the naive op, which is
  scalar, does its math in fp32.
- Casting a 64-lane fp16 vector to fp32 and back hits a backend miscompile.
  The comment at the top of
  `plugins/dragonfly/max/kernels/src/qaic/fused_post_mha.mojo` explains it.

`test_parallel_op` covers fewer rows than workers, one row per worker, and
several rows per worker. `test_speed` prints three timings for a `[64, 3072]`
input: the naive op, your op, and the generic fused elementwise kernel from
exercise 1.

## Questions

- Your kernel splits rows across 64 workers. For the 5-row test, how many
  workers sit idle? What would you split instead to keep them busy, and what
  does that cost you in the bias load?
- How does your op compare with the generic kernel? Read
  `elementwise_fn` again: what does the generic path do per
  element that your kernel avoids?
- Neither kernel uses VTCM; both stream from DDR. Look at the DMA helpers in
  `plugins/dragonfly/max/kernels/src/qaic/utils.mojo` (`DMAOps`,
  `DoubleBufferState`). Sketch how you'd double-buffer rows into VTCM with the
  DMA thread while the vector threads compute.
