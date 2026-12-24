# Exercise 1: graphs, devices, and buffers

Build a MAX graph by hand, compile it for dragonfly, move data on and off the
device, and run it. Everything in this exercise is elementwise, so it runs on
MAX's generic kernels and needs no dragonfly kernel library yet.

Edit `ex1_graph_basics.py`. Check your work with:

```bash
./bazelw test --test_output=streamed \
  //plugins/dragonfly/examples/max-exercises:test_ex1_graph_basics
```

## Background

A MAX program has two phases: build-and-compile, then execute.

```python
dev = Accelerator(0)  # a dragonfly device
dev_ref = DeviceRef.from_device(dev)  # its graph-side handle
vec = TensorType(DType.float16, [1024], device=dev_ref)

with Graph("add", input_types=[vec, vec]) as graph:  # symbolic tracing
    x, y = (v.tensor for v in graph.inputs)  # TensorValue, not data
    graph.output(x + y)

model = InferenceSession(devices=[dev]).load(graph)  # compile
x_buf = Buffer.from_numpy(x_np).to(dev)  # host -> device
(out,) = model.execute(x_buf, y_buf)  # list[Buffer]
out.to_numpy()  # device -> host
```

Keep two kinds of object apart:

- `max.graph` objects (`Graph`, `TensorType`, `TensorValue`, `DeviceRef`)
  describe computation. Python ops on a `TensorValue` such as `+`, `@`, and
  `.reshape()` add nodes to the graph and touch no data.
- `max.driver` objects (`Accelerator`, `Buffer`) are real devices and real
  memory. A `Buffer` on `Accelerator(0)` is a device DDR allocation owned by the
  dragonfly driver plugin.

`session.load()` hands the graph to the graph compiler, which fuses ops, picks a
kernel for each remaining op, compiles the kernels to device code, and loads
them. The first compile of a graph takes a while; later runs of the same graph
come from a cache. Shapes can be symbolic: a string such as `"rows"` in a
`TensorType` shape becomes a runtime dimension, so one compiled model accepts
any value for it.

## Tasks

1. `build_axpy_graph()`: compute `alpha * x + y` on two fp16 vectors.
   `ops.constant()` turns a Python float into a graph value; it needs both a
   `dtype` and a `device`, and the device should match `x`'s.
2. `compile_graph()`: create an `InferenceSession` for the device and load the
   graph.
3. `run_on_device()`: copy each numpy input to the matching entry of
   `model.input_devices`, call `model.execute()`, and convert each output with
   `to_numpy()`.
4. `build_bias_gelu_graph()`: compute `ops.gelu(x + bias, approximate="tanh")`
   with a symbolic row count. `bias` broadcasts over rows the same way it would
   in numpy. The test compiles once and runs three row counts, in fp32 and fp16.

## What runs on the device

Both graphs are chains of elementwise ops. The graph compiler fuses each chain
into a single kernel, so each `execute()` is one kernel launch, not one per op.

Elementwise kernels don't need anything dragonfly-specific in the graph. The
generic `mo.add` and `mo.gelu_tanh` kernels call `foreach`, and the dragonfly
MAX plugin intercepts it. Trace it yourself:

1. `max/mojo/max/algorithm/functional.mojo` in the monorepo: `_elementwise_impl`
   asks the active plugin whether it handles elementwise work before trying the
   generic GPU path.
2. `plugins/dragonfly/qaic_plugin/mojo/qaic_max/max_plugin.mojo`:
   `QAICMaxPluginHooks.elementwise_fn` wraps the fused body in a launch
   closure and runs it on every NSP, with the thread mask set to the vector
   threads only. Each worker takes its slice of the flattened index space and
   walks it in SIMD chunks.

## Questions

- `test_axpy` uses `n = 1000`, spread over 16 NSPs × 4 vector threads. Read the
  rank-1 branch of `elementwise_fn`: how many elements does
  each worker get, and does any worker ever issue a full 64-lane vector? How
  large must `n` be before the bulk path does any work?
- `model.execute()` returns device buffers. Which call in your
  `run_on_device()` actually waits for the device and copies the data to the
  host?
