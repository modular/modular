# MAX on dragonfly: exercises

Five exercises for an engineer who knows the dragonfly hardware but hasn't used
MAX. Each one builds on the last, and the fifth runs GPT-2 small on dragonfly
with real weights.

| #   | Exercise                                                 | You learn                                                         |
|-----|----------------------------------------------------------|-------------------------------------------------------------------|
| 1   | [Graphs, devices, buffers](ex1_graph_basics.md)          | Build, compile, and run a graph; symbolic shapes; data movement   |
| 2   | [The dragonfly kernel library](ex2_dragonfly_kernels.md) | `mo.*` ops, `custom_extensions`, weights, matmul epilogue fusion  |
| 3   | [A custom op in Mojo](ex3_custom_op.md)                  | Write, register, and launch a dragonfly kernel across the device  |
| 4   | [A GPT-2 block](ex4_transformer_block.md)                | The module API, and how attention fuses into one dragonfly kernel |
| 5   | [GPT-2 end to end](ex5_gpt2.md)                          | Weight loading, compile once for all lengths, greedy decode       |

## How MAX maps onto dragonfly

```text
Python    max.graph, max.nn    build a graph of mo.* ops
            │  InferenceSession.load(), Module.compile()
Compiler  graph compiler                    fuse ops, pick a kernel per op
            │                               (dragonfly kernels among the built-ins)
          Mojo kernels → KGEN + dragonfly compiler plugin → device code
            │
Runtime   dragonfly driver plugin                device buffers, kernel launches
```

| MAX                                         | On dragonfly                                                       |
|---------------------------------------------|--------------------------------------------------------------------|
| `Accelerator(0)`                            | The first device the test was given; see "Running" below           |
| `Buffer` on an accelerator                  | A device DDR allocation owned by the driver plugin                 |
| `Graph`                                     | A static dataflow graph of `mo.*` ops; shapes may be symbolic      |
| `InferenceSession.load()`                   | Fusion, kernel selection, Mojo compile to device code, kernel load |
| `model.execute()`                           | A sequence of kernel launches, one per fused op                    |
| `ctx.enqueue_function(grid_dim, block_dim)` | One kernel launch: `grid_dim` NSPs, `block_dim` a thread bitmask   |
| `builtin_kernels.qaic`                      | The dragonfly kernel library, loaded with the built-in kernels     |

## Setup

You need a host with dragonfly devices and an account in the group that owns
`/dev/accel/*`, with `qaic-util` on your `PATH`. Run with
`--config=local-ai100`. The commands below assume your `local.bazelrc` sets
it: `build --config=local-ai100`.

## Running

Each exercise is a starter file with `TODO(exN.M)` markers, a test, and a guide.
Run the test for exercise N from the monorepo root:

```bash
./bazelw test --test_output=streamed \
  //plugins/dragonfly/examples/max-exercises:test_ex1_graph_basics
```

- Targets are named after the test files: `:test_ex1_graph_basics` through
  `:test_ex5_gpt2`.
- `--test_output=streamed` shows the tests' prints, such as exercise 3's
  timings.
- To run one test case, add `--test_arg=-k --test_arg=<name>`.
- `--config=local-ai100` runs every test under
  `plugins/dragonfly/bazel/qaic_device_wrapper.sh`, which claims a free
  device and exposes it as `Accelerator(0)`. Set `QAIC_VISIBLE_DEVICES=N` to pin
  a device yourself.
- The first run of each test compiles kernels and is slow; later runs hit the
  cache.

Reference solutions are in `solutions/`, and the same tests run against them
under a `solution_` prefix:

```bash
./bazelw test \
  //plugins/dragonfly/examples/max-exercises:solution_test_ex1_graph_basics
```

## Rules of thumb

- Use fp16; the dragonfly matmul and attention kernels are fp16-only (exercise
  2).
- Build modules under `F.lazy()` (exercise 4).
- Check results against numpy, never against a MAX CPU run (exercise 2).
- When a test that used to pass starts failing with device errors, suspect a
  poisoned device before your code.

## Further reading

- `oss/max-llm-book/`: the public LLM book, which builds SmolLM2 from
  tensors with `max.nn` and continues into serving.
- `max/docs/site/docs/develop/`: `graph.mdx`, `custom-ops.mdx`, and
  `build-custom-ops.mdx`.
- `plugins/dragonfly/README.md`: building the plugins and running Mojo
  kernels directly, without MAX.
- `plugins/dragonfly/examples/`: standalone kernels without MAX, from the
  `npu-intro/` vector add to a matrix-engine matmul.
- `plugins/dragonfly/max/tests/qaic/test_ops.py`: graph tests for most
  dragonfly kernel registrations.
- `MODULAR_MAX_DEBUG_OP_LOG_LEVEL=DEBUG` and the other `[max-debug]` keys (see
  the repo root `CLAUDE.md`) log what a compiled model executes, with no code
  changes — the quickest way to see what actually runs.
