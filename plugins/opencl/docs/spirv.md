<!-- rumdl-disable-file MD060 -->

# Kernel execution: Mojo to SPIR-V to an OpenCL device

M4 runs Mojo kernels on the OpenCL devices through `DeviceContext`. The
compiler plugin lowers a kernel to a SPIR-V module with LLVM's in-tree SPIR-V
backend, and the driver plugin loads that module with `clCreateProgramWithIL`
and launches it with `clEnqueueNDRangeKernel`. This page describes each piece,
the runtime evidence the design rests on, and the limits observed on each
device.

Paths are relative to `plugins/opencl/` unless a section names another
root.

## From `compile_function` to the device

A kernel takes these steps, in order. The Mojo paths are under
`max/mojo/max/_driver/max_license/` at the monorepo root.

1. `DeviceContext.compile_function`
   (`device_context_dispatch/device_context.mojo`) returns a `DeviceFunction`
   (`device_context_dispatch/device_function.mojo`). Its constructor calls the
   HAL context's `_compile_inner` (`hal/context.mojo`), which compiles the
   kernel with `kgen.compile_offload` for the target's `spirv64` triple.
2. The compiler resolves this plugin by that triple. Its lowering
   (`Mojo/lib/KGENToLLVM/Target/OpenCL/OpenCLLowering.cpp`) marks the kernel
   `spir_kernel`, makes the barrier `convergent` and checks the argument types.
   Its backend
   (`Mojo/lib/Compiler/ObjectCompiler/Target/OpenCL/OpenCLBackend.cpp`) runs the
   address-space pass
   (`Mojo/lib/Compiler/ObjectCompiler/Target/OpenCL/LLVM/Transforms/SPIRVAddressSpacePass.cpp`)
   at the start of the optimization pipeline, and LLVM's SPIR-V backend writes
   the module. The module is the object; nothing is linked.
3. The constructor then calls `get_or_load_function` (`hal/context.mojo`),
   which loads the module with `load_bundle` and the kernel with
   `load_function`. They reach the driver's `M_driver_bundle_load`
   (`Target/lib/OpenCLDriver/M_driver_bundle.cpp`) and
   `M_driver_function_load` (`Target/lib/OpenCLDriver/M_driver_function.cpp`).
4. `enqueue_function` (`DeviceFunction` in
   `device_context_dispatch/device_function.mojo`) hands the launch to the
   queue (`Queue._pack_and_launch()` in `hal/queue.mojo`), which calls two MAX
   hooks. The `ArgPacker` hook, here the default `DenseArgPacker`
   (`hal/kernel_args.mojo`), encodes each argument: a pointer to the bytes of
   the argument's device type, with its `size_of` on the device. A struct is
   copied bit for bit. The `enqueue` hook then submits the packed arguments.
5. The grid/block submission method, `Queue.execute_grid_block()`
   (`hal/queue.mojo`), calls `M_driver_queue_execute` through
   `execute_function` (`hal/plugin.mojo`),
   which checks and binds each argument and enqueues the kernel
   (`M_driver_queue_execute` in `Target/lib/OpenCLDriver/M_driver_queue.cpp`).

The sections below describe each piece.

## Compiler plugin

`//plugins/opencl/Mojo:mojo-compiler-plugin` exports the three
`M_KGEN_*` entry points. Each returns the plugin's object for one part of the
compile:

- Traits (`Mojo/lib/Target/OpenCL/OpenCLTraits.cpp`). The plugin claims every
  SPIR-V triple; every target uses `spirv64-unknown-unknown`. It is a GPU
  target, and its object files are `.spv` and its assembly `.spvasm`.
- Lowering (`Mojo/lib/KGENToLLVM/Target/OpenCL/OpenCLLowering.cpp`). Kernels
  get the `spir_kernel` calling convention, which the backend turns into an
  `OpEntryPoint Kernel`. The OpenCL work-group barrier, `_Z7barrierj`, is
  lowered to a `convergent` call on a `convergent` declaration, so the
  optimizer cannot move it across control flow. A verifier rejects each
  kernel argument that is not a scalar, a pointer, or an unpacked struct,
  array or vector of these passed by value. It also rejects a `Bool`, and a
  vector whose length is not 2, 3, 4, 8 or 16.
- Backend (`Mojo/lib/Compiler/ObjectCompiler/Target/OpenCL/OpenCLBackend.cpp`).
  The host's `runLlc` path writes the object, and that object is the SPIR-V
  module itself, so nothing is linked. The backend clears the target CPU and
  strips `target-cpu` and `target-features` from every function, because the
  arch name (`bmg-g21`, `intel-cpu`, `pocl-cpu`) names an OpenCL device, not
  an LLVM SPIR-V processor. It adds the address-space pass through
  `addPipelineStartPasses`. Shared memory is address space 3 (Workgroup).

The emitted modules are SPIR-V 1.4 with `OpMemoryModel Physical64 OpenCL`. The
codegen test recorded the capabilities `Kernel`, `Addresses`, `Int64`,
`GenericPointer`, `Int8` and `Linkage`. The output does not depend on the host
or the arch: the codegen test's first five modules were byte-identical on
macOS and on the B580 host.

## Kernel name generation

Accelerator devices require kernel names to be identified. They come from the
name of the user-provided kernel function, and include all type information.
However, not all target backends support any string as a kernel name.
Some SPIR-V consumers are particularly picky with the names.
The SPIR-V backend registers as a GPU in all cases to trigger the
name sanitization in the backend.
This currently has no other effect in the code generation but may be visited
at a later date.

## Address-space pass

Mojo's LLVM IR uses address space 0 for both `alloca` results and generic
pointers, while LLVM's SPIR-V backend reads address space 0 as Function
storage. `SPIRVAddressSpacePass` runs at the start of the optimization
pipeline at every level. It keeps each `alloca` in address space 0 behind a
cast to Generic, maps every other type through one total address-space map,
makes kernel pointer parameters CrossWorkgroup, moves compiler-made constant
globals to CrossWorkgroup, and rejects with a diagnostic every cast or storage
class it cannot map. It also turns device heap allocations into aborts, deletes
`free` calls, and lowers `llvm.trap` to a volatile store through a null
Generic pointer.
The [SPIR-V address spaces doc](spirv-address-spaces.md) has the rules, the
rejections and their lit tests.

## Driver

The driver plugin implements the M4 entry points in `Target/lib/OpenCLDriver/`.
The
[symbol status section of the OpenCL driver plugin doc](driver-plugin.md#symbol-status)
lists every symbol.

- `bundle_load` identifies SPIR-V by its magic word, `0x07230203`, not by the
  HAL's file type string: the HAL sends `"object"` for every plugin
  (`M_driver_bundle_load` in `M_driver_bundle.cpp`). It parses the module,
  refuses any addressing model but Physical64 with
  `M_DRIVER_STATUS_INCOMPATIBLE`, because kernel pointer arguments are 64-bit
  USM addresses, and refuses a module that declares `GenericPointer` when
  `CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT` is false. It then calls
  `clCreateProgramWithIL` and `clBuildProgram`, and prints the build log to
  stderr on failure.
- `SpirvReflect` (`SpirvReflect.h`, `SpirvReflect.cpp`) parses each kernel's
  parameters from the module: a pointer and its storage class, or a value and
  its size. The driver needs its own parser because PoCL answers
  `clGetKernelArgInfo` with `CL_KERNEL_ARG_INFO_NOT_AVAILABLE` (-19) for a
  program built from IL. A struct, array or vector is sized with the natural
  layout: each member at the next multiple of its own alignment, and the size
  rounded up to the largest member alignment. That is the layout OpenCL C
  gives the type, and the layout the HAL's encoder writes for the Mojo struct.
- `function_load` looks up the entry point by name, creates the `cl_kernel`,
  and keeps the parsed parameters with it. An unknown name returns
  `M_DRIVER_STATUS_UNKNOWN_SYMBOL`.
- `queue_execute` checks each argument against its parsed parameter, then
  binds it. A pointer binds through `clSetKernelArgMemPointerINTEL`, because a
  plain `clSetKernelArg` would pass the USM address as an opaque value. A scalar
  or a by-value struct, array or vector binds through `clSetKernelArg` from the
  bytes the HAL passes, after the driver checks that their count equals the
  parameter's size. A struct is a direct aggregate parameter in the module,
  which the Intel CPU runtime cannot compile yet; see
  [Known issues](#known-issues). The launch is
  `clEnqueueNDRangeKernel` with three dimensions, a global size of grid times
  block, and a local size of block.
- A pointer inside a by-value struct reaches memory without the USM binding
  call, so the Intel runtime must be told the kernel accesses USM indirectly.
  `function_load` sets `CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL` once
  on a kernel that takes such a struct, then the host and shared flags
  (`M_driver_function_load` in `M_driver_function.cpp`). A failure of the device
  flag fails the load. The host and shared flags cover pointers to host or
  shared USM, which `alloc_pinned` can return; their failures are tolerated
  because the device tests put only device memory inside structs.
- Each function has a mutex held from the first `clSetKernelArg` through the
  enqueue (`M_driver_queue_execute` in `M_driver_queue.cpp`), because OpenCL
  kernel arguments are state on the `cl_kernel`. Two threads that launch one
  function on two queues would otherwise bind each other's arguments.

## Hooks

The std hooks are in `max/mojo/max/_plugin/opencl/std_plugin.mojo`:

- `device_kind` is `TargetDeviceKind.gpu()`, which turns on the stdlib's GPU
  paths. The plugin leaves the `print`, timer and `sleep` hooks unset, so those
  calls don't compile in a kernel; see
  [step 4 of the bring-up workflow](../../docs/bring-up.md#step-4-target-and-hooks).
- `gpu_id_fn` maps the thread, block, block-size and grid-size queries to the
  OpenCL C work-item builtins: `_Z12get_local_idj`, `_Z12get_group_idj`,
  `_Z14get_local_sizej` and `_Z14get_num_groupsj`. Cluster ids and the lane
  id stay unset. The lane id would be `get_sub_group_local_id`, but the MAX
  shuffles built on it need their own design; see
  the [out-of-scope list in the sub-groups doc](subgroups.md#out-of-scope).
- `printf_emit_fn` drops the message, and the plugin owns the debug-assert
  emission with a no-op, so a kernel that can assert compiles under Bazel, as
  step 4 of the bring-up workflow requires. The failing path still reaches the
  abort lowering. A user `print()` is still a compile error.

The MAX hooks (`max/mojo/max/_plugin/opencl/__init__.mojo`) set `barrier_fn` to
`_Z7barrierj(3)`, a work-group barrier that also orders global memory, which
lowers to `OpControlBarrier` with Workgroup scopes and semantics 784. The same
struct implements the launch hooks. The default `_normalize_config()` converts a
launch to a grid/block config. A launch with launch attributes or dynamic shared
memory raises. `enqueue` passes the config to `Queue.execute_grid_block()`.

## Runtime tests

A memory-model probe, since removed, checked the runtimes before any compiler
code existed. It loaded hand-written LLVM IR fixtures that `llc` compiled to
SPIR-V (now `spirv-llc`, with identical output) and launched them through the
OpenCL API directly.

- A SPIR-V 1.4 vector add (`Target/test/fixtures/vadd.ll`) with the
  capabilities `Kernel`, `Addresses`, `Int64` and `Linkage` printed
  `SPIRV_LAUNCH: ... PASS` on both runtimes. The `.spv` had the same sha256 on
  both hosts.
- A kernel that reads through Generic pointers and a program-scope
  CrossWorkgroup table (`Target/test/fixtures/generic_table.ll`) printed
  `SPIRV_LAUNCH_GENERIC: ... PASS` on both runtimes.
- `CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT` is true on both devices.
- `clGetKernelArgInfo` answers on the Intel runtime and returns -19 on PoCL,
  so the driver parses the module instead.
- On PoCL this needs a build with SPIR-V input; see
  [Building PoCL for macOS](../README.md#building-pocl-for-macos). The earlier
  PoCL build reported an empty `CL_DEVICE_IL_VERSION`, and its probe launch
  failed with `CL_INVALID_OPERATION` (-59).

The same fixtures now run through the driver in `Target:OpenCLDriverPluginTest`
(`VectorAddWritesEveryElement`, `GenericPointerKernelLoadsAndRuns`). A runtime
that rejects the module fails those cases, and a failed `clBuildProgram` prints
its build log on stderr. The command, with `MODULAR_OPENCL_LIBRARY=` in front
on macOS:

```bash
./bazelw test --config=opencl-runtime //plugins/opencl/Target:OpenCLDriverPluginTest --test_output=all --nocache_test_results
```

## Known issues

- Device aborts, as observed with the first Mojo kernels. On the Intel runtime,
  a direct `abort()` in a kernel fails the launch, and `DeviceContext` raises
  `HALError(code=-13): failed to execute function: Out of memory`. The runtime
  returns an OpenCL code the driver maps to out of memory
  (`CL_OUT_OF_RESOURCES` for a device fault, by inference from the mapping). A
  failing `debug_assert` in the same kernel shape runs past the assertion and
  the launch succeeds. On PoCL, both are silent passes, as reported by the run
  that tried them; no log of it was kept.
  The [SPIR-V address spaces doc](spirv-address-spaces.md) has the details; a
  follow-up design will report aborts through a status word.
- The reduction test cannot show a dropped barrier on the B580. With a block
  of 32 threads, and also with 256, the kernel with a barrier removed still
  produced correct sums on the B580. The barriers' presence and operands are
  checked in the codegen test instead. Don't repeat the experiment with a
  larger tree reduction; a barrier-sensitive test needs a different shape,
  such as a cross-subgroup producer and consumer, where one sub-group writes
  shared memory that another reads after the barrier.
- The Intel CPU runtime cannot compile a struct kernel argument. The plugin
  passes an aggregate by value as a direct parameter, such as
  `{ float, float } %s`. The CPU runtime's compiler crashes on such a
  parameter (a segfault in x86 instruction selection) whenever the kernel
  reads any member after the first, for any member type and any padding. A
  kernel that reads only member 0, or takes a one-member struct, compiles.
  The form OpenCL C uses, a `ptr byval(T)` parameter, compiles and launches
  correctly on both the Intel CPU and the B580, with `clSetKernelArg` passing
  the struct's bytes, including a struct that holds a USM pointer. Until the
  plugin passes aggregate parameters `byval`, `opencl_struct_args` is
  incompatible with `intel_cpu` (`_NOT_ON_INTEL_CPU_TESTS` in
  `max/test/BUILD.bazel`), and `StructArgumentIsPassedByValue` and
  `StructHoldingAPointerIsPassedByValue` in `OpenCLDriverPluginTest` skip
  there. Each has a `TODO(opencl)`. The follow-up lowers aggregate
  kernel parameters to `byval`, changes the address-space pass's rule 3
  (kernel pointer parameters become CrossWorkgroup) for the `byval` pointer,
  and makes `SpirvReflect` recognize the `ByVal` parameter.
- There is no dynamic shared memory. A typed launch with
  `shared_mem_bytes > 0` raises in the default `_normalize_config()`, and the
  driver returns
  `M_DRIVER_STATUS_UNSUPPORTED` for any other launch that asks for it. Dynamic
  local memory is a sized `__local` pointer argument in OpenCL, which this
  kernel ABI does not have. Static shared memory works.
- There is no device `printf`: the message is dropped, and a user `print()`
  does not compile.
- There are no MAX warp shuffles, no atomics, and no `bf16` or `fp8`. A kernel
  can call the core OpenCL sub-group builtins through `external_call`, and the
  sub-group size can be pinned; the [sub-groups doc](subgroups.md) covers the
  mapping, the instructions and the limits.

## Known gaps

Parser coverage and device coverage differ. `SpirvReflectTest` sizes
top-level vectors, arrays and nested structs, but no device test launches a
kernel that takes one; the device tests launch scalars, pointers, a struct of
two floats, and a struct holding an `Int32` and a pointer, the structs on the
B580 and PoCL only. `opencl_launch_shapes` launches 1D, 2D and 3D grids and
blocks, and the host checks every work-item's indices.

Other known issues

- Device aborts that report through a status word the driver checks after
  each launch.
- Dynamic shared memory.
- MAX warp shuffles, votes and the lane id hook on top of sub-groups, which
  MAX kernels need. The [sub-groups doc](subgroups.md) has what works today.
- Atomics.
- `bf16` and `fp8`.
- Device `printf`.
- Layout hooks.
- Graph ops and model support.
- A barrier-sensitive device test, as described above.

## LLVM target registration

SPIR-V is an optional LLVM target: the plugin links the backend and registers it
when `mojo` loads it.
[LLVM target registration in the plugin's AGENTS.md](../AGENTS.md#llvm-target-registration)
covers the mechanism, the supported load timing and the known limits.

## Tests

On macOS put `MODULAR_OPENCL_LIBRARY=<pocl-install>/lib/libOpenCL.dylib` in
front of each command and use `--config=opencl-pocl`. On Linux leave the
variable unset and use `--config=opencl-b580` or `--config=opencl-intel-cpu`.
On the Intel CPU, leave `opencl_struct_args` out: it is incompatible there.

```bash
# The address-space pass's lit tests and the plugin-loaded check.
./bazelw test //plugins/opencl/Mojo/... --nocache_test_results

# The SPIR-V parameter parser; it needs no runtime.
./bazelw test //plugins/opencl/Target:SpirvReflectTest --test_output=all --nocache_test_results

# Driver contract tests, including the load and launch cases.
./bazelw test --config=opencl-runtime //plugins/opencl/Target:OpenCLDriverPluginTest --test_output=all --nocache_test_results

# Codegen, and the Mojo kernels through DeviceContext.
./bazelw test --config=opencl-<dev> //plugins/opencl/max/test:test_opencl_spirv_codegen.mojo.test --test_output=all --nocache_test_results
./bazelw test --config=opencl-<dev> //plugins/opencl/max/test:opencl_vector_add.mojo.test //plugins/opencl/max/test:opencl_block_reduce.mojo.test //plugins/opencl/max/test:opencl_kernel_args.mojo.test //plugins/opencl/max/test:opencl_struct_args.mojo.test --test_output=all --nocache_test_results

# Launch shapes.
./bazelw test --config=opencl-<dev> //plugins/opencl/max/test:opencl_launch_shapes.mojo.test --test_output=all --nocache_test_results

# Sub-groups, B580 only (docs/subgroups.md).
./bazelw test --config=opencl-b580 //plugins/opencl/max/test:test_opencl_subgroup_spirv_codegen.mojo.test //plugins/opencl/max/test:opencl_subgroup_vector_add.mojo.test --test_output=all --nocache_test_results
```

The codegen test writes each kernel's `.spv` into the test's
`test.outputs/`. `bazel-testlogs` points at the tree of the last
configuration you built, so after a run without a config, find the files
with `./bazelw info bazel-testlogs --config=opencl-<dev>`.
