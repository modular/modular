# Driver plugin conformance suite

`//Target:DriverPluginTests` is the shared conformance suite for driver plugins:
the cases in `PluginTest.cpp` and `ArgumentContractTest.cpp`, and the fixtures
in `Fixture.h`. It loads one plugin, calls its `M_driver_*` entry points
directly, and checks them against the contracts in `SDK/include/HAL`. Each
in-tree plugin's own test, such as `CUDAPluginTest.cpp`, adds cases for behavior
only that backend defines and pins the optional symbol groups that plugin
exports.

## Run the suite against a plugin

Under `//MLRT` or `//plugins`, link `//Target:DriverPluginTests` into a
`cc_test` and configure it through the environment. To build the suite
elsewhere, see
[Build the suite outside this repository](#build-the-suite-outside-this-repository).

1. Set `MODULAR_DRIVER_PLUGINS` to the plugin under test, as a bare path or
   as `name@path`. The suite reads the runtime's `;`-separated grammar, but
   fails every case unless the value names exactly one plugin.
2. Name a small code bundle the plugin loads. Every code-loading case fails
   until you do.
   - `MODULAR_DRIVER_TEST_KERNEL`: the path of the bundle file.
   - `MODULAR_DRIVER_TEST_KERNEL_FILE_TYPE`: the bundle's `file_type`.
   - `MODULAR_DRIVER_TEST_KERNEL_FUNCTION`: the name of one function in it.

   The CUDA and Metal plugins load the kernels in `test/kernels/`. The HIP
   plugin loads an offload bundle that `Target/BUILD.bazel` builds from
   `test/kernels/vec_add.amdgcn.ll` for the AMD GPUs listed there.
3. Optionally, set `MODULAR_DRIVER_TEST_MAX_DEVICES=N` to test only the first
   `N` devices, and `MODULAR_DRIVER_TEST_SHARE_CONTEXTS=1` to let consecutive
   context-level cases share one driver and its contexts.

The `CUDAPluginTest` target in `Target/BUILD.bazel` is a complete example:

```bash
./bazelw test --config=remote-b200 //Target:CUDAPluginTest
```

## Which cases run

`SDK/include/HAL/M_driver_hal_symbols.inc` sorts the entry points into groups.
A plugin exports every symbol of the required `core` group, and each optional
group in full or not at all. A plugin that exports part of an optional group
fails every case, because the HAL does not load it.

Bundle and function loading is part of `core`, so its cases run for every
plugin. They load and unload the configured kernel, load one bundle twice and
unload the copies in either order, ask for a missing function, and check null
arguments.

The suite runs the cases of each optional group the plugin exports and skips
the rest:

- `current_context`: setting and reading the calling thread's current context.
- `host_func`: `M_driver_queue_launch_host_func()`.
- `queue_priority`: `M_driver_context_queue_priority_range()` and
  `M_driver_queue_create_with_priority()`.
- `memory_async`: allocation and free ordered on a queue.
- `completion_flag`, `completion_flag_reset` and `completion_flag_address`:
  host and queue signals, load, wait, reset and the flag's device address,
  including a queue wait in another context on a queue signal.
  `M_driver_queue_wait_flag()` must return `M_DRIVER_STATUS_UNSUPPORTED` for a
  condition outside the mask `M_driver_flag_conditions()` reports.
- `peer_access`: peer queries, enabling peer access, and the per-pair
  properties against `M_driver_device_can_access_peer()`.
- `host_register`: registering a host range, overlap, copies through it,
  flags the plugin does not report and argument checks.
- `trace_capture`: argument checks and a start and stop round trip.
- `allocation_range`: the bytes from an offset to the end of its allocation,
  and, with `vmm`, to the end of the mapping that holds the offset.

The shared suite has no cases for `occupancy` and `tensor_map`; the CUDA and
HIP tests cover them.

Other optional features are gated by what the plugin reports:

- `max_queues_per_context`: below 2, the suite expects a second
  `M_driver_queue_create()` on one context to fail, instead of testing events
  across two queues.
- The `arch` device property and the `native_handle` queue property: tested
  when the plugin returns them, skipped when it returns
  `M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME`.
- `runtime_suballocation`: when the plugin reports a nonzero value, the suite
  expects a nonzero power-of-two `allocation_alignment`.

## Build the suite outside this repository

A plugin built outside this repository can still run the suite. Compile
`Target/test/PluginTest.cpp` and `Target/test/ArgumentContractTest.cpp` into
one test binary with:

- C++20.
- `SDK/include` and `MLRT/include` on the include path. The suite reads only
  `MLRT/Driver/DeviceContext/DriverPluginSpec.h` from `MLRT/include`, and that
  header needs only LLVM.
- GoogleTest, linked with `gtest_main`.
- LLVM's ADT headers, linked with `LLVMSupport`.
- `-ldl`, because the suite opens the plugin with `dlopen`.

Then run the binary with the environment above.

## What a pass means

A pass does not cover the cases of an optional group the plugin leaves out,
or cases its test filters out with `--gtest_filter`, such as the CPU plugin's
code-loading cases.

`ArgumentContractTest.cpp` has one case per entry point and invalid argument,
which checks the status that the argument checks in `M_driver_common.h` name.
Each case is named `Contract/DriverPluginArgumentTest.Rejects/<case>`, so a
plugin that does not pass a case yet can name it in its `--gtest_filter`, with a
`TODO(<ticket>)` that says when to remove it. The suite does not launch kernels
yet, so each plugin's own test covers `M_driver_queue_execute()`.
