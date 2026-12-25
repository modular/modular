<!-- rumdl-disable-file MD060 -->

# Bring-up: what differs from the template

This plugin follows the bring-up workflow,
[`plugins/docs/bring-up.md`](../../docs/bring-up.md). This page
lists only what differs, in that page's step order. Read the workflow step
first, then the delta here. Paths are relative to `plugins/opencl/`
unless they start at the monorepo root.

Four devices drive every difference. The Intel Arc B580 (arch `bmg-g21`) and the
Intel UHD Graphics 630 (arch `cfl`) run on a Linux host through the Intel OpenCL
runtime; the host CPU (arch `intel-cpu`) runs on Linux through the Intel oneAPI
OpenCL CPU runtime; the PoCL CPU device (arch `pocl-cpu`) runs on macOS through
a locally built PoCL. The Intel CPU and the UHD 630 were added after M4,
following [Adding another device](#adding-another-device).
`--config=opencl-<dev>` below means `--config=opencl-pocl` on macOS, and
`--config=opencl-b580`, `--config=opencl-uhd630` or `--config=opencl-intel-cpu`
on Linux.

## Step 1: copy and rename

The rename values are in the [names table](../README.md#names). The strings
that must agree, and where each lives, are listed in the following table.

| String | Where | Must equal |
|---|---|---|
| `"opencl"` (API name) | `driver_plugins` of `opencl_toolchain_impl` in `bazel/toolchain/BUILD.bazel` | `GPUInfo.api` (`INTEL_ARC_B580`, `POCL_CPU` and `INTEL_CPU` in `max/mojo/max/_plugin/opencl/targets.mojo`), `name@` in the `MODULAR_DRIVER_PLUGINS` `env` entries of `Target/BUILD.bazel`, the driver's `api` property (`M_driver_property` in `Target/lib/OpenCLDriver/M_driver_driver.cpp`) |
| `"opencl"` (hooks name) | `stdlib_plugin` of `INTEL_ARC_B580`, `POCL_CPU` and `INTEL_CPU` in `targets.mojo` | `OpenCLPlugin.name` in `max/mojo/max/_plugin/opencl/std_plugin.mojo` |
| `"bmg-g21"`, `"intel-cpu"`, `"pocl-cpu"` | `classify` in `Target/lib/OpenCLDriver/Arch.cpp` | `GPUInfo.arch_name` (`INTEL_ARC_B580`, `POCL_CPU` and `INTEL_CPU` in `targets.mojo`), the target `arch`, and the `local_defines` select in `Target/BUILD.bazel` |
| `"opencl:<arch>"` | `copts` of the `opencl_*_copts_toolchain_impl` targets in `bazel/toolchain/BUILD.bazel` | `OpenCLTargetCollection.normalize_target_arch` in `targets.mojo`, which strips only `opencl:` |

The template has one arch; this plugin has one per device, so the arch string
lives in the driver's classifier rather than as a fixed device property.

## Step 2: Bazel wiring

The template has one device constraint and one platform. This plugin has four
devices with different arches, so `BUILD.bazel` adds a second setting:

- `opencl_accelerator` (setting `accelerator` in `BUILD.bazel`) selects the
  plugin. Toolchains, the `max` overlay and the Mojo tests key on it.
- `opencl_device` (a `constraint_setting` in `BUILD.bazel`) has the values
  `bmg_g21`, `cfl`, `pocl_cpu` and `intel_cpu`. It selects the copts toolchain,
  because the arch differs per device, and the driver's device filter.
- Four platforms, `b580-platform`, `uhd630-platform`, `pocl-platform` and
  `intel-cpu-platform` (the `platform()` list comprehension in `BUILD.bazel`),
  each carry `opencl_accelerator` and one device value, and set
  `--//:hal_device_context=true`. All parent `@platforms//host`, for the reason
  in [step 2 of the bring-up
  workflow](../../docs/bring-up.md#step-2-bazel-wiring). Any Mac has a detected
  GPU, so `@mojo_host_platform` would fail the compile on every Mac.

`bazel/toolchain/BUILD.bazel` has one `mojo_toolchain`
(`driver_plugins` maps the driver to `"opencl"`, gated on
`opencl_accelerator`) and four `mojo_copts_toolchain`s,
`--target-accelerator=opencl:bmg-g21`,
`--target-accelerator=opencl:cfl`,
`--target-accelerator=opencl:pocl-cpu` and
`--target-accelerator=opencl:intel-cpu` (the `opencl_*_copts_toolchain_impl`
targets). Each copts `toolchain()`
requires `opencl_accelerator` and its own device value, as
[per-device Bazel configs](../../docs/bazel-device-configs.md) describes.

`Target/BUILD.bazel` also reads the device value: a `select()` in the
`local_defines` of `OpenCLDriverPlugin` sets `MODULAR_OPENCL_DEVICE_ARCH` to the
device's arch, and the driver exposes only devices with that arch. With no
device platform the driver exposes every device. The
[OpenCL driver plugin doc](driver-plugin.md#compile-time-device-filter) has the
details.

`bazel/opencl.bazelrc`, which the root `.bazelrc` and `oss/modular/.bazelrc`
import, has five configs:

- `opencl-b580`, `opencl-uhd630`, `opencl-pocl` and `opencl-intel-cpu` each set
  `--platforms` and `--extra_execution_platforms` to their platform, clear
  `--remote_executor=` as the template does, include `opencl-runtime` for tests.
- `--extra_execution_platforms` is needed because Bazel's default test
  toolchain requires the execution platform to carry the target platform's
  constraints.
- `opencl-runtime` is `test --test_env=MODULAR_OPENCL_LIBRARY`, which forwards
  the variable from your shell. The C++ tests, which get the driver through
  `MODULAR_DRIVER_PLUGINS` in their `env`, use it without a platform. A
  per-machine pin goes in `local.bazelrc` on this config:
  `test:opencl-runtime --test_env=MODULAR_OPENCL_LIBRARY=/abs/path`. Rule 6 of
  [per-device Bazel configs](../../docs/bazel-device-configs.md#rules) gives
  the reasons.

`oss/modular/bazel/common.MODULE.bazel` registers
`//plugins/opencl/bazel/toolchain:all` after the example plugin's entry and
ahead of the default Mojo toolchains, so the plugin's toolchains win on its
platforms. It also gains a headers-only `http_archive` for
the Khronos OpenCL headers, with `includes = ["."]` so they arrive as
`-isystem`. The driver links no OpenCL library. [CHANGES.md](../CHANGES.md)
lists every edit outside the plugin.

Done check: as in the template, plus toolchain resolution per device. With
`--config=opencl-pocl` the cquery must select
`opencl_pocl_copts_toolchain_impl`; with `--config=opencl-b580`,
`opencl_b580_copts_toolchain_impl`; with `--config=opencl-intel-cpu`,
`opencl_intel_cpu_copts_toolchain_impl`:

```bash
./bazelw cquery --config=opencl-pocl //plugins/opencl/max/test:test_opencl_plugin.mojo.test --toolchain_resolution_debug='copts_toolchain_type'
```

## Step 3: compiler plugin

The template's stub is replaced by a SPIR-V backend in `Mojo/lib/`: traits,
lowering and backend objects behind the three `M_KGEN_*` entry points, and an
LLVM module pass that maps Mojo's address spaces to SPIR-V's. It still prints
`Plugin enabled` when it loads, which `Mojo/test/plugin_enabled.mojo` checks.
The [compiler plugin section in the SPIR-V doc](spirv.md#compiler-plugin)
describes it.

## Step 4: target and hooks

`max/mojo/max/_plugin/opencl/targets.mojo` has one collection,
`OpenCLTargetCollection`, with four targets, `INTEL_ARC_B580`, `INTEL_UHD_630`,
`POCL_CPU` and `INTEL_CPU`. All use the triple `spirv64-unknown-unknown` (only
`spirv*` triples have an LLVM backend) and the data layout clang uses for it.

Every `GPUInfo` number comes from an OpenCL device query, and each names its
query in a comment. A field the runtime cannot report is 0, never a guess. The
readings are in the
[OpenCL driver plugin doc](driver-plugin.md#device-readings). The following
table lists the values.

| Field | `bmg-g21` | `cfl` | `intel-cpu` | `pocl-cpu` |
|---|---|---|---|---|
| `warp_size` | 32, the largest sub-group size (sub-group sizes 16 and 32) | 32, the largest of 8, 16 and 32 | 16, one of the sub-group sizes 4, 8, 16, 32 and 64 | 1, a CPU has no lockstep lanes |
| `threads_per_multiprocessor` | 1024 (`CL_DEVICE_MAX_WORK_GROUP_SIZE`) | 256 | 8192 | 4096 |
| `shared_memory_per_multiprocessor` | 128 KiB (`CL_DEVICE_LOCAL_MEM_SIZE`) | 64 KiB | 256 KiB | 64 KiB |
| `max_registers_per_block` | 0, OpenCL cannot report it | 0 | 0 | 0 |
| `max_thread_block_size` | 1024 | 256 | 8192 | 4096 |
| `sm_count` | 160 (`CL_DEVICE_MAX_COMPUTE_UNITS`) | 24 | 32 | 14 |
| `compute`, `version` | 20.4, `20.4.0` (`CL_DEVICE_IP_VERSION_INTEL`) | 9.8, `9.8.9` | 3.1, `opencl_3.1` (`CL_DEVICE_VERSION`; no IP version) | 3.0, `opencl_3.0` |

The CPU runtimes describe the host, so their numbers are those of the machine
that printed them, and they feed only heuristics. The Intel CPU runtime
supports five sub-group sizes, so 16 is not the only width: a kernel that
depends on the width pins it with `intel_reqd_sub_group_size`.

The arch names follow the rules in
[step 4 of the bring-up workflow](../../docs/bring-up.md#step-4-target-and-hooks).
`b580` and `arc-b580` are aliases of `bmg-g21`
(`OpenCLTargetCollection.RAW_TARGETS` in `targets.mojo`); a family name such as
`xe2` or `bmg` is not. `uhd630` is an alias of `cfl`. `intel-cpu` has no
alias.

`OpenCLPluginHooks` in `std_plugin.mojo` sets
`device_kind = TargetDeviceKind.gpu()` for every target, the CPU devices
included, now that a SPIR-V backend lowers the stdlib's GPU primitives. The
plugin's other std hooks are listed in the
[hooks section in the SPIR-V doc](spirv.md#hooks).

The MAX hooks live in `max/mojo/max/_plugin/opencl/__init__.mojo`, not in a
separate `max_plugin.mojo` as in the template.

`barrier_fn` lowers `barrier()` to the OpenCL C work-group barrier. `warp_size`
(`OpenCLMaxPluginHooks.warp_size` in
`max/mojo/max/_plugin/opencl/__init__.mojo`) comes from the target's own arch,
as step 4 of the bring-up workflow requires: 32 for `bmg-g21` and `cfl`, 16 for
`intel-cpu`, 1 for `pocl-cpu`.

The done check runs `test_opencl_plugin` and `test_opencl_max_plugin`, the
template's two selection tests under OpenCL names. The latter prints the arch
and warp size of the built target: `arch: pocl-cpu` and `warp_size: 1` on
macOS, `arch: bmg-g21` and `warp_size: 32` with `--config=opencl-b580`, and
`arch: intel-cpu` and `warp_size: 16` with `--config=opencl-intel-cpu`.
Compare the printed arch with the config, because the test reads both values
from the same target.

No layout hooks, as in the template.

## Step 5: driver plugin

The [OpenCL driver plugin doc](driver-plugin.md) has the details, and the
[milestones section of the plugin README](../README.md#milestones) has the
results per device. The deltas from the template, in the order they were built:

1. Loader. Open the runtime with `dlopen` from `MODULAR_OPENCL_LIBRARY` (a file
   path) or the default names, never the macOS `OpenCL.framework` (`openLibrary`
   in `Target/lib/OpenCLDriver/OpenCLApi.cpp`), by the
   [vendor library loading rules in the driver plugin doc](../../docs/driver-plugin.md#loading-the-vendor-library).
   See the
   [negative control in the plugin README](../README.md#negative-control).
2. Enumeration (M1). One cached list of the devices the plugin can name feeds
   the count, `device_get` and the `arch` property (`supportedDevices` in
   `Target/lib/OpenCLDriver/Arch.cpp`). The list holds only the devices with the
   build's arch. `device_attribute` refuses every id with
   `M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE`. Check:
   `max/test:opencl_device_visible.mojo.test` prints
   `Total available devices: 1` and the arch.
3. Context, queue and events (M2). One single-device `cl_context` per HAL
   context with an owned in-order queue for the `*_sync` calls; in-order
   queues that report `is_stream`; single-shot markers re-recorded per HAL
   event. `context_memory_info` never returns `M_DRIVER_MEMORY_UNKNOWN`, and
   `free <= total`. Check: `max/test:opencl_empty_context.mojo.test`, which
   the template does not ship.
4. Memory model. Before writing memory code, check that each device lists
   `cl_intel_unified_shared_memory` and reports a non-zero
   `CL_DEVICE_DEVICE_MEM_CAPABILITIES_INTEL`, the test `resolveUsm()`
   (`Target/lib/OpenCLDriver/Usm.cpp`) applies. All four devices pass. A
   device with only SVM, or neither, needs a different memory design, so stop
   there.
5. Memory, copies and fills (M3). Device memory is Intel USM, never `cl_mem`:
   the HAL passes `address` to kernels as a raw pointer, and a `cl_mem` is an
   opaque handle (`M_driver_memory_property` in
   `Target/lib/OpenCLDriver/M_driver_memory.cpp`).
6. Conformance. `Target:OpenCLDriverConformanceTest` passes with exactly 21
   skips on a single device (by reading the suite on main, not by a run), listed
   in the
   [conformance section in the OpenCL driver plugin doc](driver-plugin.md#conformance).
   Any other skip, or any failure, is a regression.

Every test that reaches a runtime is tagged as rule 7 of
[per-device Bazel configs](../../docs/bazel-device-configs.md#rules) says
(`Target/BUILD.bazel`); the `device_tests` suites in `Target` and `max/test`
run them.

OpenCL codes map to standard HAL statuses only (`toDriverStatus` in
`Target/lib/OpenCLDriver/Status.h`), so `M_driver_status_message` needs no
custom messages. See the
[OpenCL driver's status mapping](driver-plugin.md#status-mapping).

## Step 6: driver hooks and the first kernel

`OpenCLMaxPluginHooks` (`max/mojo/max/_plugin/opencl/__init__.mojo`) implements
the three launch members that
[execution config](../../docs/bring-up.md#execution-config) describes. The
driver takes only the grid and block of a launch, so a launch with launch
attributes or with dynamic shared memory raises. The first kernels (M4) run on
every device: `max/test/opencl_vector_add.mojo`, `opencl_block_reduce.mojo`,
`opencl_kernel_args.mojo` and `opencl_struct_args.mojo`, except
`opencl_struct_args.mojo` on the Intel CPU (see the
[known issues section in the SPIR-V doc](spirv.md#known-issues)). On macOS they
need a PoCL built with SPIR-V input (see
[building PoCL for macOS in the plugin README](../README.md#building-pocl-for-macos)).
`opencl_launch_shapes.mojo` adds 2D and 3D grids and blocks. The
[SPIR-V doc](spirv.md) covers the load and launch path and the limits observed
on each device.

## Registration overlays

As in the template. `TARGETS` in `max/mojo/max/_plugin/_overlay.mojo`
appends `OpenCLTargetCollection` after the base collections. `MAX_PLUGINS`
keeps its base value, because each target carries its MAX plugin in its
payload.

## Hardware tests

As in the
[hardware tests of the bring-up workflow](../../docs/bring-up.md#hardware-tests),
with these differences:

- The Mojo device tests (`max/test/BUILD.bazel`) are tagged `local`,
  `no-remote`, `no-sandbox` and `manual`, and so are the C++ tests that reach
  a runtime.
- The [negative control](../README.md#negative-control) must fail on every
  device.
- PoCL needs a statically linked LLVM to pass the Mojo device tests (see
  [building PoCL for macOS in the plugin README](../README.md#building-pocl-for-macos)).
  The Intel CPU runtime doesn't.
- On a host with runtimes for more than one device, run
  `max/test:opencl_device_selection.mojo.test` under each device's config.
  Each run must see one device, with the build's arch.

## Adding another device

A new device needs each of these, in order:

1. The classifier. Add a rule to `classify()` in
   `Target/lib/OpenCLDriver/Arch.cpp` that names the device by an exact
   query, never by family. Today every device with PoCL's vendor ID
   (`0x10006`) is `pocl-cpu`, and every Intel device of type CPU is
   `intel-cpu`, so a second device of either kind needs a narrower rule
   first.
2. The target. Add a target with `GPUInfo` from device queries and its arch
   names to `OpenCLTargetCollection` in
   `max/mojo/max/_plugin/opencl/targets.mojo`, following the arch-name rules in
   [step 4 of the bring-up workflow](../../docs/bring-up.md#step-4-target-and-hooks).
3. The warp size. Extend the per-arch `warp_size` choice in
   `max/mojo/max/_plugin/opencl/__init__.mojo`.
4. The Bazel wiring. Add a value of the `opencl_device` setting and a
   platform in `BUILD.bazel`, a copts toolchain in
   `bazel/toolchain/BUILD.bazel`, and an `opencl-<dev>` config in
   `bazel/opencl.bazelrc`.
5. The device filter. In `Target/BUILD.bazel`, add the value to the
   `<device>_device` `config_setting` list and an arm for it to the
   `local_defines` select of `OpenCLDriverPlugin`. Add the arch to the fake
   host devices in `Target/test/DeviceFilterTest.cpp`. Without the arm, the
   driver build stops with an `#error` in `Arch.cpp`.
6. The tests. Add the arch to the arch checks in the Mojo and C++ tests, and
   decide whether the device needs an entry in `_DEVICE_COMPATIBILITY` in
   `max/test/BUILD.bazel`.
7. The gates. Run every check in the
   [README's commands](../README.md#build-and-test) on the new device,
   including the negative control and the device-selection test, and record
   the results in the README.
