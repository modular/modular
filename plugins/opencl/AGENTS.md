<!-- rumdl-disable-file MD060 -->

# OpenCL plugin: agent guide

This directory is a Modular hardware plugin that drives OpenCL devices through
the MAX driver: the Intel Arc B580 (arch `bmg-g21`) and the Intel UHD Graphics
630 (arch `cfl`) through the Intel OpenCL runtime on Linux, the host CPU (arch
`intel-cpu`) through the Intel oneAPI OpenCL CPU runtime on Linux, and the PoCL
CPU device (arch `pocl-cpu`) on macOS. The [plugin README](README.md) has the
names, the status and the commands; the [OpenCL bring-up doc](docs/bring-up.md)
lists what differs from the bring-up workflow in the [main plugin
docs](../docs/README.md); the [OpenCL driver plugin doc](docs/driver-plugin.md)
covers the driver `.so`; the [SPIR-V doc](docs/spirv.md) covers kernel
compilation and launch; the [sub-groups doc](docs/subgroups.md) covers the
SIMD-to-sub-group mapping; and the [template gaps doc](docs/template-gaps.md)
lists the template gaps that the main plugin docs don't cover yet.

`CLAUDE.md` is a symlink to this file. Edit this file, not the symlink.

## Rules agents most often break

The rules in [`plugins/docs/AGENTS.md`](../docs/AGENTS.md) and the
[hardware tests rules of the bring-up workflow](../docs/bring-up.md#hardware-tests)
apply here. This plugin adds the following:

- Name the target explicitly. A wildcard silently skips an incompatible target,
  and the device tests and the conformance suite are `manual`.
- `MODULAR_OPENCL_LIBRARY` holds a file path, not a directory. A named path
  that fails to open is final: the driver warns, reports no devices, and does
  not fall back to the default names. On Linux, leave it unset.
- Use `--config=opencl-pocl` on macOS, `--config=opencl-b580` for the B580,
  `--config=opencl-uhd630` for the UHD 630 and `--config=opencl-intel-cpu` for
  the Intel CPU for Mojo tests, and `--config=opencl-runtime` for the C++ tests.
  On a host with more than one runtime, run the C++ tests with the device's
  config instead: `opencl-runtime` alone exposes every device.
- CI doesn't run the `opencl-<dev>` tests, the conformance suite or anything
  that needs a runtime. Run them locally on each device.
- The negative control is
  `--test_env=MODULAR_OPENCL_LIBRARY=/nonexistent`, and it must fail on every
  device ([negative control in the plugin README](README.md#negative-control)).
- A dropped barrier does not fail the reduction test on the B580, and a
  failing device assertion does not stop the kernel on either runtime
  (the [known issues section in the SPIR-V doc](docs/spirv.md#known-issues)).
- Find test outputs with
  `./bazelw info bazel-testlogs --config=opencl-<dev>`.

## Invariants

- The API string `opencl` appears in four places that must agree:
  `driver_plugins` (the `opencl_toolchain_impl` target in
  `bazel/toolchain/BUILD.bazel`), `GPUInfo.api` (`INTEL_ARC_B580`, `POCL_CPU`
  and `INTEL_CPU` in `max/mojo/max/_plugin/opencl/targets.mojo`), the `name@`
  prefix in the `MODULAR_DRIVER_PLUGINS` `env` entries of `Target/BUILD.bazel`,
  and the driver's `api` property (`M_driver_property` in
  `Target/lib/OpenCLDriver/M_driver_driver.cpp`). A mismatch reports 0 devices
  with no error. It is never `cpu` or `gpu`.
- The std plugin name is `opencl`
  (`OpenCLPlugin.name` in `max/mojo/max/_plugin/opencl/std_plugin.mojo`), and
  each target's `stdlib_plugin` string (`INTEL_ARC_B580`, `POCL_CPU`
  and `INTEL_CPU` in `targets.mojo`) equals it by convention.
  The driver hooks have no name: `OpenCLMaxPluginHooks` holds them.
- Arch names: `bmg-g21`, with the aliases `b580` and `arc-b580`; `cfl`, with the
  alias `uhd630`; `pocl-cpu` and `intel-cpu`, with none
  (`OpenCLTargetCollection.RAW_TARGETS` in `targets.mojo`). They follow the
  rules in [step 4 of the bring-up
  workflow](../docs/bring-up.md#step-4-target-and-hooks), so never `xe2` or
  `bmg`. The driver's classifier (`classify` in
  `Target/lib/OpenCLDriver/Arch.cpp`) returns exactly these names. An Intel
  device of type CPU is `intel-cpu`, checked before the IP version, which the
  CPU runtime does not report.
- `device_attribute` refuses every id with
  `M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE` (`M_driver_device::attribute` in
  `Target/lib/OpenCLDriver/Device.cpp`). Ids 75 and 76 are CUDA's compute
  capability; never answer them.
- Device memory is Intel USM. The `address` property is a USM pointer
  (`M_driver_memory_property` in `Target/lib/OpenCLDriver/M_driver_memory.cpp`),
  never a `cl_mem` cast: the HAL passes it to kernels as a raw pointer.
- Four copts toolchains (the `opencl_device` setting and its values in
  `BUILD.bazel`, and the `opencl_*_copts_toolchain` targets in
  `bazel/toolchain/BUILD.bazel`), each gated on the one `opencl_device` setting,
  with the values `bmg_g21`, `cfl`, `pocl_cpu` and `intel_cpu`. A platform
  carries one value of a setting, so no platform matches two.
- The driver exposes only the device its build targets. `Target/BUILD.bazel`
  sets `MODULAR_OPENCL_DEVICE_ARCH` on `OpenCLDriverPlugin` with a
  `select()` on the `opencl_device` value, and `supportedDevices()` keeps the
  devices with that arch (`Target/lib/OpenCLDriver/DeviceFilter.h`). A build
  with no device platform defines nothing and exposes every device. A new
  device needs a constraint value and a platform in `BUILD.bazel`, a copts
  toolchain, an `opencl-<dev>` config in `bazel/opencl.bazelrc`, a
  `<device>_device` `config_setting` and an arm in that `local_defines`
  select. Without the arm, the driver build stops with an `#error` in
  `Arch.cpp`.
- OpenCL codes map to standard HAL statuses only (`toDriverStatus` in
  `Target/lib/OpenCLDriver/Status.h`): `CL_SUCCESS` to success; out of host
  memory, out of resources and allocation failure to out of memory;
  `CL_INVALID_VALUE` (-30) through `CL_INVALID_SPEC_ID` (-71) to invalid
  argument; anything else to unknown error.
- A HAL event owns exactly one reference to its current `cl_event` marker.
  Each record replaces the marker and releases the old one; destroy releases
  it once; a wait borrows without a retain
  (`M_driver_event` in `Target/lib/OpenCLDriver/Context.h`).
- SPIR-V is identified by its magic word, `0x07230203`, never by the HAL's
  file type string, which is `"object"` for every plugin
  (`M_driver_bundle_load` in `Target/lib/OpenCLDriver/M_driver_bundle.cpp`,
  `parseSpirv` in `Target/lib/OpenCLDriver/SpirvReflect.cpp`).
- Only Physical64 modules load; any other addressing model returns
  `M_DRIVER_STATUS_INCOMPATIBLE`, because kernel pointer arguments are 64-bit
  USM addresses (`M_driver_bundle_load` in
  `Target/lib/OpenCLDriver/M_driver_bundle.cpp`).
- A kernel pointer argument binds through `clSetKernelArgMemPointerINTEL`,
  never through `clSetKernelArg` with a `cl_mem`
  (`M_driver_queue_execute` in `Target/lib/OpenCLDriver/M_driver_queue.cpp`).
- There is no dynamic shared memory: a typed launch with `shared_mem_bytes > 0`
  raises in `normalize_to()`, because the OpenCL config type
  has no shared memory (`max/mojo/max/_plugin/opencl/__init__.mojo`), and the
  driver returns `M_DRIVER_STATUS_UNSUPPORTED` for any other launch that asks
  for it
  (`M_driver_queue_execute` in `Target/lib/OpenCLDriver/M_driver_queue.cpp`).
- SPIR-V is an optional LLVM target: `libLLVM` and `llc` do not carry it. The
  compiler plugin links the backend and registers it when it is loaded
  (`Mojo/lib/Target/OpenCL/SPIRVInit.cpp`); see
  [LLVM target registration](#llvm-target-registration).
- Every collective OpenCL builtin is `convergent` on both the call and the
  declaration, so the optimizer cannot move it across control flow. The set is
  `kConvergentBuiltins` in
  `Mojo/lib/KGENToLLVM/Target/OpenCL/OpenCLLowering.cpp`: the barrier
  `_Z7barrierj(3)` (`_barrier` in `max/mojo/max/_plugin/opencl/__init__.mojo`)
  and `_Z19sub_group_broadcastjj`. A new collective builtin joins the set, or
  the optimizer may split a sub-group across it.
- A `SIMD[dtype, W]` mapped to a sub-group puts one element in each lane, and
  the kernel pins the sub-group size to `W` (`OpExecutionMode SubgroupSize W`).
  The sub-group tests are B580 only; see the
  [sub-groups doc](docs/subgroups.md).
- Kernel entry names are Mojo linkage names that the core compiler has sanitized
  to identifiers, because `OpenCLTraits::isGPU()` is true. The driver compares
  and passes the name's bytes exactly (`M_driver_function_load` in
  `Target/lib/OpenCLDriver/M_driver_function.cpp`, the
  [kernel name generation in the SPIR-V doc](docs/spirv.md#kernel-name-generation)).
- A vector kernel argument has 2, 3, 4, 8 or 16 components, and a
  3-component vector takes the size and alignment of a 4-component one
  (`isOpenCLVectorLength` and `unsupportedKernelArgReason` in
  `Mojo/lib/KGENToLLVM/Target/OpenCL/OpenCLLowering.cpp`, the `kOpTypeVector`
  case of `parseSpirv` in `Target/lib/OpenCLDriver/SpirvReflect.cpp`).
- A struct argument uses the natural layout: each member at the next
  multiple of its own alignment, the size rounded up to the largest member
  alignment. The HAL's encoder writes the same bytes
  (the file comment of `Target/lib/OpenCLDriver/SpirvReflect.h`).
- The Intel CPU runtime cannot take a struct argument yet: its compiler crashes
  on a direct aggregate kernel parameter when a member after the first is read.
  `opencl_struct_args` is incompatible with `intel_cpu`
  (`_NOT_ON_INTEL_CPU_TESTS` in `max/test/BUILD.bazel`), and the two
  struct-argument cases of `OpenCLDriverPluginTest` skip there. Each carries a
  `TODO(opencl)` to remove it once aggregate parameters are passed
  `byval` (the
  [known issues section in the SPIR-V doc](docs/spirv.md#known-issues)).
- A kernel that takes a struct holding a pointer needs the Intel
  indirect-access flags, set once in `function_load`, never per launch
  (`M_driver_function_load` in `Target/lib/OpenCLDriver/M_driver_function.cpp`).

## LLVM target registration

This plugin uses the pattern in
[optional LLVM backends](../docs/compiler-backends.md). `SPIRV` is listed in
`optional_targets` in
`oss/modular/bazel/public-patches/llvm.MODULE.bazel`: its LLVM libraries
exist, but they stay out of `libLLVM`, `llc`, the `AllTargets*` aggregates
and `Targets.def`, so only targets that depend on them link them. The
compiler plugin links them statically through `Mojo:spirv_backend` and
registers the SPIR-V targets with the host's `TargetRegistry`, which lives in
`libLLVM`, when `mojo` loads it, by calling the four initializers declared in
`Mojo/lib/Target/OpenCL/SPIRVTargets.h`. The `spirv_fixture` targets use
`//plugins/opencl/Mojo:spirv-llc`, which is `llc` with SPIR-V
registered. The rule passes `-enable-new-pm=0`, so the fixtures use the same
legacy codegen pass manager as the plugin's `runLlc` path, even when LLVM's
SPIR-V target defaults to the new pass manager.

- Registration happens once, in the static constructor
  (`Mojo/lib/Target/OpenCL/OpenCLTraits.cpp`), behind the gate in `InitGate.h`.
- Supported load timing: the plugin must load before concurrent compiler work
  starts, which `mojo build`, `mojo run` and `kgen-llvm-opt` guarantee. LLVM
  target registration must not race with registry readers, so a host that
  first loads the plugin inside parallel compilation is unsupported.
  TODO(Ruyk): a host hook that preloads compiler plugins before dispatching
  work would lift this.
- Known limits: direct host compilation for a `spirv*` `--target-triple` is
  outside the supported offload interface (with `--target-cpu` or `--mcpu`
  the host queries LLVM before loading plugins); `--print-supported-targets`
  does not list `spirv*`; `-mllvm` cannot set SPIR-V backend options, which
  register after the command line is parsed.
- `Mojo:spirv_backend` is private to its package; `spirv-llc` also links it,
  but runs as its own process.
- Minimum host: a `mojo` built with the optional-SPIR-V change, now on main,
  because the plugin needs `libLLVM` to export `GICombinerOptionCategory` (see
  [CHANGES.md](CHANGES.md)).

## Repo rules

- Ownership: `.github/CODEOWNERS` assigns `/plugins/opencl` to
  `@modularml/hwenablement`; `bazel/lint/lint_owners.py` fails on any file no
  CODEOWNERS line covers.
- Every edit outside this directory goes in [CHANGES.md](CHANGES.md), with its
  reason.
- No partner names or vendor code names anywhere in the monorepo.
- ASCII only, in code, comments and docs.
- New `.cpp`, `.h` and `.mojo` files need the MAX License notice.
  `./bazelw run //:format` does not add it to an untracked file, so add it by
  hand.
- Commit tag: `[Plugins]`. `plugins/` is published, except its `internal/`
  directories, so a commit that touches it needs `BEGIN_PUBLIC`/`END_PUBLIC`;
  see `.agents/skills/commit/SKILL.md`.

## Troubleshooting

The [troubleshooting doc in the main plugin docs](../docs/troubleshooting.md)
covers the symptoms any plugin can hit. This section lists what is specific to
this plugin.

In this section, paths without a `plugins/opencl/` prefix start at the
monorepo root; elsewhere in this file, paths are relative to
`plugins/opencl/`.

- 0 devices and a warning `cannot open MODULAR_OPENCL_LIBRARY=...`: the named
  path did not open, and the loader does not fall back (`openLibrary` in
  `plugins/opencl/Target/lib/OpenCLDriver/OpenCLApi.cpp`).
- 0 devices and no warning: no runtime under the default names, or the runtime
  reports no device the classifier names
  (`classify` in `plugins/opencl/Target/lib/OpenCLDriver/Arch.cpp`), or
  none with the arch the build targets.
- Two devices, or the wrong device as device 0, on a host with several
  runtimes: the driver was built with no device platform, so it exposes every
  device. Use the device's `opencl-<dev>` config, not `opencl-runtime` alone
  (`plugins/opencl/Target/BUILD.bazel`, `local_defines`).
- 0 devices and a warning `refusing Apple's OpenCL framework`: a path or
  symlink led to `OpenCL.framework`
  (`loadOpenCLApi` in
  `plugins/opencl/Target/lib/OpenCLDriver/OpenCLApi.cpp`).
- Every allocation returns `M_DRIVER_STATUS_UNSUPPORTED`: the device got no USM
  table (`resolveUsm` in
  `plugins/opencl/Target/lib/OpenCLDriver/Usm.cpp`): it must list
  `cl_intel_unified_shared_memory`, report a non-zero
  `CL_DEVICE_DEVICE_MEM_CAPABILITIES_INTEL`, and resolve all six entry points.
- `MODULAR_OPENCL_LIBRARY` set in your shell but not seen by the test: the
  config has no `opencl-runtime`, or a bare `test --test_env=` line in
  `local.bazelrc` lost to it (the `opencl-runtime` config in
  `bazel/opencl.bazelrc`).
- A Mojo device test fails to open the runtime while the C++ tests pass: PoCL
  links its own shared LLVM, which clashes with the repository's. Build PoCL
  with `STATIC_LLVM=ON` (see
  [building PoCL for macOS in the plugin README](README.md#building-pocl-for-macos)).
  The Intel CPU runtime does not clash.
- A test that finds no execution platform needs the plugin's platform in
  `--extra_execution_platforms`, as the `opencl-<dev>` configs in
  `bazel/opencl.bazelrc` set it.
- `HALError(code=-13): failed to execute function: Out of memory` from a
  launch: the kernel may have faulted. A direct `abort()` on the Intel
  runtime gives this error. The driver maps the runtime's code to out of
  memory (`CL_OUT_OF_RESOURCES` for a device fault, by inference from the
  mapping). The driver prints the raw code as
  `OpenCLDriverPlugin: error: clEnqueueNDRangeKernel failed (<code>)` on
  stderr
  (`M_driver_queue_execute` in
  `plugins/opencl/Target/lib/OpenCLDriver/M_driver_queue.cpp`).
- `OpenCLDriverPlugin: error: clBuildProgram failed (<code>); build log:`:
  the runtime refused the SPIR-V module, and the log after it is the
  runtime's
  (`printBuildLog` in
  `plugins/opencl/Target/lib/OpenCLDriver/M_driver_bundle.cpp`).
- A segfault in the Intel CPU runtime's compiler while it builds a kernel that
  takes a struct: the direct aggregate parameter limitation above
  (the [known issues section in the SPIR-V doc](docs/spirv.md#known-issues)).
- `the SPIR-V module declares the GenericPointer capability, but ... has no
  generic address space`: the device reports
  `CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT` false
  (`M_driver_bundle_load` in
  `plugins/opencl/Target/lib/OpenCLDriver/M_driver_bundle.cpp`).
- A kernel compile fails with
  `OpenCL kernel '...' argument N ... is or holds ...`: the kernel takes an
  argument the OpenCL kernel ABI cannot pass, such as a `Bool`, a packed struct
  or a 5-component vector
  (`unsupportedKernelArgReason` and `OpenCLLowering::verifyOp` in
  `plugins/opencl/Mojo/lib/KGENToLLVM/Target/OpenCL/OpenCLLowering.cpp`).
- `clCreateProgramWithIL` fails with -59 (`CL_INVALID_OPERATION`) on macOS: the
  PoCL build has no SPIR-V input and its `CL_DEVICE_IL_VERSION` is empty.
  Rebuild it with `ENABLE_SPIRV=ON` (see
  [building PoCL for macOS in the plugin README](README.md#building-pocl-for-macos)).
