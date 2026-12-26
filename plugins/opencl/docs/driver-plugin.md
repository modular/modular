<!-- rumdl-disable-file MD060 -->

# Driver plugin: OpenCL on the MAX driver

`Target/lib/OpenCLDriver/` builds the `OpenCLDriverPlugin` shared library, which
exports the `M_driver_*` C interface (`SDK/include/HAL/`) over an OpenCL
runtime. How the MAX driver loads a driver `.so` and calls it is the same as for
any plugin; read the [driver plugin doc](../../docs/driver-plugin.md)
for the load steps, the call-path map and the conformance suite. This page
covers what is specific to OpenCL: the status of every symbol, the loader rules,
the memory and event models, and the conformance skips.

Paths are relative to `plugins/opencl/`.

## Loading the OpenCL runtime

The driver links no OpenCL library: it compiles against the Khronos headers
(`@opencl_headers`) and opens the runtime at run time
(`Target/lib/OpenCLDriver/OpenCLApi.cpp`). The search order:

1. `MODULAR_OPENCL_LIBRARY`, a file path (`openLibrary` in `OpenCLApi.cpp`). If
   it fails to open, the driver prints a warning that names the path and
   `dlerror()`, and stops. It does not try the default names.
2. `libOpenCL.dylib` on macOS (`openLibrary`).
3. `libOpenCL.so.1`, then `libOpenCL.so`, elsewhere (`openLibrary`).

The loader follows the
[vendor library loading rules in the driver plugin doc](../../docs/driver-plugin.md#loading-the-vendor-library).
It opens the runtime with `RTLD_NOW | RTLD_LOCAL` and types each entry point
with `decltype` from the Khronos headers (`OpenCLApi.h`). What it adds:

- The handle is never closed because the gtest reloads the plugin for each
  case, and a compute runtime registers TLS destructors and `atexit` handlers
  that must not outlive its code.
- `decltype` matters because a wrong out-parameter size truncates silently.
- Never the macOS `OpenCL.framework`. A symlink or explicit path that leads to
  it is refused after the fact with `dladdr` (`loadOpenCLApi` in
  `OpenCLApi.cpp`).
- A runtime missing an entry point warns and gives 0 devices.
  `clCreateCommandQueueWithProperties` is required, so an OpenCL 1.2-only
  runtime reports 0 devices.

The `opencl-runtime` config forwards `MODULAR_OPENCL_LIBRARY` to tests.

## Enumeration and arch

`supportedDevices()` in `Target/lib/OpenCLDriver/Arch.cpp` is one
process-wide list of the devices the plugin can name and the build targets,
built on first use over `CL_DEVICE_TYPE_ALL` on every platform (PoCL and the
Intel CPU report `CL_DEVICE_TYPE_CPU`). The device count, `M_driver_device_get`
and the `arch` and `name` properties all read it, so they cannot disagree. The
classification (`classify` in `Arch.cpp`):

- Vendor `0x10006` (PoCL) is `pocl-cpu`.
- Vendor `0x8086` whose `CL_DEVICE_TYPE` includes `CL_DEVICE_TYPE_CPU` is
  `intel-cpu`. This rule comes before the IP-version query: the CPU runtime
  lists `cl_intel_device_attribute_query` but reports no
  `CL_DEVICE_IP_VERSION_INTEL`.
- Vendor `0x8086` that lists `cl_intel_device_attribute_query` (exact token)
  and whose `CL_DEVICE_IP_VERSION_INTEL` decodes to 20.4 is `bmg-g21`.
- The same, with an IP version of 9.8.9, is `cfl`. That is the raw value
  `0x02408009` read with the `CL_VERSION_*` macros. Before Xe, the Intel
  runtime packs the fields differently, and Intel's own name for it is 9.2.9.
- Nothing else is claimed. There is no family fallback: an arch picks a
  compile target, and a near miss compiles kernels for the wrong device.

### Compile-time device filter

A host can carry runtimes for more than one device the classifier names. With
both the B580's runtime and the Intel CPU runtime installed, the ICD loader
reports both, the B580 first, so a build for the CPU got the B580 as device 0.
A build compiles kernels for exactly one device, so the driver keeps only that
one:

- `Target/BUILD.bazel` gives `OpenCLDriverPlugin` a `local_defines` `select()`
  on the platform's `opencl_device` value. It defines
  `MODULAR_OPENCL_DEVICE_ARCH` as `"bmg-g21"`, `"cfl"`, `"intel-cpu"` or
  `"pocl-cpu"`, and `MODULAR_OPENCL_DEVICE_FILTER` as 1 with it, 0 when the
  platform is not an OpenCL one, and 2 for an OpenCL platform with no arm. On 2,
  `Arch.cpp` stops the build with an `#error`, so a new device cannot silently
  expose every device.
- `supportedDevices()` passes the classified list through `filterByArch()`
  (`Target/lib/OpenCLDriver/DeviceFilter.h`), which keeps the devices whose
  arch equals the define, in enumeration order. With no define, it keeps
  every device.
- A build with no device platform, such as CI's or the C++ tests under
  `--config=opencl-runtime` alone, therefore exposes every device. On a host
  with several runtimes, test one device with its `opencl-<dev>` config.

A new device needs a new arm in that `select()`. `Target:DeviceFilterTest`
checks the filter on fake devices without a runtime, so it runs in CI; it
checks that a build selects the GPU or the CPU, never both.
`max/test:opencl_device_selection.mojo.test` checks it on the device: a count
of exactly 1, and a driver `arch` equal to the build's.

`M_driver_device_attribute` returns `M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE` for
every id (`M_driver_device::attribute` in `Target/lib/OpenCLDriver/Device.cpp`).
The ids are CUDA's attribute numbers
([M1 on the driver plugin doc](../../docs/driver-plugin.md#m1-enumeration));
75 and 76 are its compute capability, and an older loader turned an answer to
them into a CUDA `sm_` arch.

### Device readings

These OpenCL queries feed the `GPUInfo` numbers in
`max/mojo/max/_plugin/opencl/targets.mojo`; each number there names its query.
The B580 host printed, with its system `libOpenCL.so.1`:

```output
CL_DEVICE_NAME: Intel(R) Arc(TM) B580 Graphics
CL_DEVICE_VENDOR_ID: 0x8086
CL_DEVICE_TYPE: 0x4 GPU
CL_DEVICE_MAX_COMPUTE_UNITS: 160
CL_DEVICE_MAX_WORK_GROUP_SIZE: 1024
CL_DEVICE_MAX_WORK_ITEM_SIZES: 1024 1024 1024
CL_DEVICE_LOCAL_MEM_SIZE: 131072
CL_DEVICE_GLOBAL_MEM_SIZE: 12168933376
CL_DEVICE_MAX_CLOCK_FREQUENCY: 2850
CL_DEVICE_VERSION: OpenCL 3.0 NEO
CL_DRIVER_VERSION: 26.31.39395.14
CL_DEVICE_IL_VERSION: SPIR-V_1.5 SPIR-V_1.4 SPIR-V_1.3 SPIR-V_1.2 SPIR-V_1.1 SPIR-V_1.0
CL_DEVICE_SUB_GROUP_SIZES_INTEL: 16 32
CL_DEVICE_IP_VERSION_INTEL: 0x05004000 (20.4.0)
TOTAL DEVICES: 1
```

Its extensions include `cl_intel_device_attribute_query`,
`cl_intel_unified_shared_memory`, `cl_intel_subgroups`, `cl_khr_fp64`,
`cl_khr_fp16` and `cl_khr_il_program`.

The Intel UHD Graphics 630 of a Core i7-8750H, through Intel's `legacy1`
OpenCL runtime, reported:

```output
CL_DEVICE_NAME: Intel(R) UHD Graphics 630
CL_DEVICE_VENDOR_ID: 0x8086
CL_DEVICE_MAX_COMPUTE_UNITS: 24
CL_DEVICE_MAX_WORK_GROUP_SIZE: 256
CL_DEVICE_LOCAL_MEM_SIZE: 65536
CL_DEVICE_GLOBAL_MEM_SIZE: 15174922240
CL_DEVICE_VERSION: OpenCL 3.0 NEO
CL_DRIVER_VERSION: 24.35.30872.36
CL_DEVICE_IL_VERSION: SPIR-V_1.3 SPIR-V_1.2 SPIR-V_1.1 SPIR-V_1.0
CL_DEVICE_SUB_GROUP_SIZES_INTEL: 8 16 32
CL_DEVICE_IP_VERSION_INTEL: 0x02408009
```

It lists SPIR-V only up to 1.3, but it loads and runs the 1.4 modules the
plugin emits. Current Intel runtimes no longer support this GPU generation, so
the device needs a `legacy1` release.

The PoCL CPU device (name `cpu`, vendor `0x10006`) reported 14 compute units,
a maximum work-group size of 4096, 65536 bytes of local memory, 47244640256
bytes of global memory and OpenCL 3.0. That earlier PoCL build, without SPIR-V
input, reported an empty `CL_DEVICE_IL_VERSION`; the SPIR-V build that M4 uses
reports SPIR-V 1.0 to 1.5. PoCL's
CPU device describes the host, so these numbers are those of the machine that
printed them, and they feed only heuristics.

The Intel CPU device, through `intel-oneapi-runtime-opencl` 2026.2.0 (platform
`Intel(R) OpenCL`, ICD `/etc/OpenCL/vendors/intel64.icd`, which names
`/opt/intel/oneapi/redist/lib/libintelocl.so`), reported these through
`clinfo` on the B580 host, a 32-thread desktop:

```output
CL_DEVICE_VENDOR_ID: 0x8086
CL_DEVICE_TYPE: 0x2 CPU
CL_DEVICE_MAX_COMPUTE_UNITS: 32
CL_DEVICE_MAX_WORK_GROUP_SIZE: 8192
CL_DEVICE_MAX_WORK_ITEM_SIZES: 8192 8192 8192
CL_DEVICE_LOCAL_MEM_SIZE: 262144
CL_DEVICE_VERSION: OpenCL 3.1 (Build 0)
CL_DEVICE_IL_VERSION: SPIR-V_1.0 SPIR-V_1.1 SPIR-V_1.2 SPIR-V_1.3 SPIR-V_1.4
CL_DEVICE_SUB_GROUP_SIZES_INTEL: 4 8 16 32 64
CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT: true
CL_DEVICE_SVM_CAPABILITIES: 0xf
```

It reports no `CL_DEVICE_IP_VERSION_INTEL`, so `compute` and `version` come
from `CL_DEVICE_VERSION`. All five USM capability queries (host, device,
single-device shared, cross-device shared and shared system) report `0xf`. It
does not list `cl_khr_subgroups`, but it lists `cl_intel_subgroups`,
`cl_intel_required_subgroup_size`, the `cl_khr_subgroup_*` extensions and the
`__opencl_c_subgroups` feature. Like PoCL's, these numbers describe the host,
and they feed only heuristics.

OpenCL cannot report the register-file size, so `max_registers_per_block` is
0 on every target rather than a guess.

## Memory model

A core OpenCL `cl_mem` is an opaque handle, so it can't serve as the `address`
memory property (see
[decide the memory model first in the bring-up workflow](../../docs/bring-up.md#decide-the-memory-model-first)).
Device memory is therefore Intel unified shared memory (USM), and that was
decided by a probe before any memory code existed.

The probe, since removed, opened the runtime itself and reported, per device,
the SVM and USM capabilities, whether each USM entry point the driver needs
resolves through `clGetExtensionFunctionAddressForPlatform`, the IL version,
and `cl_khr_fp64`. Its verdict was `USM` when the extension is listed, the
device-memory capability is non-zero and all six entry points resolve;
`SVM_ONLY` when only SVM is reported; and `NONE` otherwise. The driver now
applies the `USM` test itself in `resolveUsm()`, and the
`OpenCLDriverMemoryTest` cases in `Target:OpenCLDriverPluginTest` fail on a
device that does not pass it. The probe's output, kept as the record of the
decision:

The PoCL CPU device on macOS, with the earlier PoCL build that had no SPIR-V
input (the SPIR-V build prints SPIR-V 1.0 to 1.5 for the IL version):

```output
device: cpu (vendor 0x10006)
CL_DEVICE_SVM_CAPABILITIES: 0xf
cl_intel_unified_shared_memory: yes
CL_DEVICE_HOST_MEM_CAPABILITIES_INTEL: 0x3
CL_DEVICE_DEVICE_MEM_CAPABILITIES_INTEL: 0x3
CL_DEVICE_SINGLE_DEVICE_SHARED_MEM_CAPABILITIES_INTEL: 0x3
CL_DEVICE_CROSS_DEVICE_SHARED_MEM_CAPABILITIES_INTEL: 0x0
CL_DEVICE_SHARED_SYSTEM_MEM_CAPABILITIES_INTEL: 0x0
clHostMemAllocINTEL: resolved
clDeviceMemAllocINTEL: resolved
clMemBlockingFreeINTEL: resolved
clEnqueueMemcpyINTEL: resolved
clEnqueueMemFillINTEL: resolved
clSetKernelArgMemPointerINTEL: resolved
CL_DEVICE_IL_VERSION:
cl_khr_fp64: yes
VERDICT: cpu USM
```

The Intel Arc B580 on Linux:

```output
device: Intel(R) Arc(TM) B580 Graphics (vendor 0x8086)
CL_DEVICE_SVM_CAPABILITIES: 0x1
cl_intel_unified_shared_memory: yes
CL_DEVICE_HOST_MEM_CAPABILITIES_INTEL: 0x3
CL_DEVICE_DEVICE_MEM_CAPABILITIES_INTEL: 0x3
CL_DEVICE_SINGLE_DEVICE_SHARED_MEM_CAPABILITIES_INTEL: 0x3
CL_DEVICE_CROSS_DEVICE_SHARED_MEM_CAPABILITIES_INTEL: 0x3
CL_DEVICE_SHARED_SYSTEM_MEM_CAPABILITIES_INTEL: 0xf
clHostMemAllocINTEL: resolved
clDeviceMemAllocINTEL: resolved
clMemBlockingFreeINTEL: resolved
clEnqueueMemcpyINTEL: resolved
clEnqueueMemFillINTEL: resolved
clSetKernelArgMemPointerINTEL: resolved
CL_DEVICE_IL_VERSION: SPIR-V_1.5 SPIR-V_1.4 SPIR-V_1.3 SPIR-V_1.2 SPIR-V_1.1 SPIR-V_1.0
cl_khr_fp64: yes
VERDICT: Intel(R) Arc(TM) B580 Graphics USM
```

Both devices are USM, and so is the Intel CPU, which reports every USM
capability (see [Device readings](#device-readings)). The driver uses USM on
every device:

- `resolveUsm()` in `Target/lib/OpenCLDriver/Usm.cpp` gives a device a
  USM table only when it lists `cl_intel_unified_shared_memory`, reports a
  non-zero device-memory capability, and all six entry points resolve. The
  ICD loader does not export extension functions, hence the per-platform
  lookup. A device without a table gets `M_DRIVER_STATUS_UNSUPPORTED` from
  every allocation, wrap and owning free.
- `alloc_sync` and `alloc_async` allocate device USM at once (USM has no
  stream-ordered allocator); `alloc_pinned` allocates host USM. Zero bytes
  succeeds with a null handle, which every free accepts.
- The `address` property is the USM pointer for every handle
  (`M_driver_memory_property` in `Target/lib/OpenCLDriver/M_driver_memory.cpp`);
  `host_address` exists only for host USM.
- Frees use `clMemBlockingFreeINTEL`, which waits for enqueued users, so
  `free_async` is safe. A failed free keeps the handle and its byte count, so
  the caller can retry.
- `memory_wrap` keeps the given address as the view's base, because a
  sub-buffer wraps an interior address.
- Coarse-grain SVM is a `TODO(opencl)` in `Usm.h`, for a device that
  reports SVM but not USM.

`context_memory_info` reports `total` as `CL_DEVICE_GLOBAL_MEM_SIZE` and `free`
as `total` minus the live device bytes this plugin holds on the device,
saturating at 0 (`M_driver_context_memory_info` in
`Target/lib/OpenCLDriver/M_driver_context.cpp`), as
[M2 on the driver plugin doc](../../docs/driver-plugin.md#m2-context-and-queue)
describes. Core OpenCL cannot report free memory, so `free` is an upper bound.

Copies use `clEnqueueMemcpyINTEL` and fills `clEnqueueMemFillINTEL`
(`Target/lib/OpenCLDriver/Transfer.cpp`). The `*_sync` entry points block on
an in-order queue each context owns. A fill whose destination is not a
multiple of the pattern size is built in a host buffer and copied with a
blocking copy, even for `queue_fill`, so the staging buffer outlives the copy;
the queue is in order, so later commands still see the filled bytes.

## Event model

OpenCL events are single-shot; HAL events are recorded again and again. A HAL
event holds one `cl_event` marker (`M_driver_event` in
`Target/lib/OpenCLDriver/Context.h`):

- `queue_record_event` enqueues a marker with an empty wait list (it waits for
  every earlier command), flushes, stores the new marker and releases the one it
  replaces (`M_driver_queue_record_event` in
  `Target/lib/OpenCLDriver/M_driver_queue.cpp`). If the flush fails, it releases
  the new marker and keeps the old one.
- The event owns exactly one reference to its marker. `event_destroy`
  releases it once.
- `queue_wait_for_events` is a barrier over the recorded markers and borrows
  them without a retain (`M_driver_queue_wait_for_events` in
  `M_driver_queue.cpp`).
- An unrecorded event is complete.
- Queues are in order and `queue_is_stream` returns true, so the HAL does not
  chain events between operations. `queue_synchronize` is `clFinish`.

A wait list may only name events of the queue's own `cl_context`, so a
cross-device wait will need a host-side wait.

## Status mapping

`toDriverStatus()` in `Target/lib/OpenCLDriver/Status.h` maps OpenCL
codes to standard HAL statuses only, so `M_driver_status_message` describes
every code the plugin returns. The following table lists the mapping.

| OpenCL code | HAL status |
|---|---|
| `CL_SUCCESS` | `M_DRIVER_STATUS_SUCCESS` |
| `CL_OUT_OF_HOST_MEMORY`, `CL_OUT_OF_RESOURCES`, `CL_MEM_OBJECT_ALLOCATION_FAILURE` | `M_DRIVER_STATUS_OUT_OF_MEMORY` |
| `CL_INVALID_VALUE` (-30) through `CL_INVALID_SPEC_ID` (-71) | `M_DRIVER_STATUS_INVALID_ARG` |
| Anything else, including vendor extension codes | `M_DRIVER_STATUS_UNKNOWN_ERROR` |

The `CL_INVALID_*` range is contiguous in the Khronos `CL/cl.h`, and
`CL_INVALID_SPEC_ID` is the last one OpenCL 3.0 defines. A USM allocation that
fails with `CL_INVALID_BUFFER_SIZE` reports `M_DRIVER_STATUS_OUT_OF_MEMORY`,
because the device cannot satisfy that size.

## Symbol status

The driver exports all 48 symbols of the `core` group of
`SDK/include/HAL/M_driver_hal_symbols.inc`, which the HAL refuses a `.so` to
lack, and the optional `memory_async` and `current_context` groups. It exports
none of the other optional groups in that file: `host_func`, `occupancy`,
`tensor_map`, `peer_access`, `completion_flag`, `completion_flag_reset`,
`completion_flag_address` and `trace_capture`. A stub checks its handles and
out-pointers first. Every stub returns `M_DRIVER_STATUS_UNIMPLEMENTED`. The
memory symbols return `M_DRIVER_STATUS_UNSUPPORTED` only for a device without
USM. The following table lists each symbol, with the file under
`Target/lib/OpenCLDriver/` that defines it.

| Symbol | Status | File |
|---|---|---|
| `M_driver_status_message` | Implemented | `M_driver_common.cpp` |
| `M_driver_create` | Implemented | `M_driver_driver.cpp` |
| `M_driver_destroy` | Implemented | `M_driver_driver.cpp` |
| `M_driver_property` | Implemented | `M_driver_driver.cpp` |
| `M_driver_device_count` | Implemented | `M_driver_device.cpp` |
| `M_driver_device_get` | Implemented | `M_driver_device.cpp` |
| `M_driver_device_attribute` | Implemented | `M_driver_device.cpp` |
| `M_driver_device_property` | Implemented | `M_driver_device.cpp` |
| `M_driver_context_create` | Implemented | `M_driver_context.cpp` |
| `M_driver_context_destroy` | Implemented | `M_driver_context.cpp` |
| `M_driver_context_set_current` | Implemented | `M_driver_context.cpp` |
| `M_driver_context_get_current_driver_context` | Implemented | `M_driver_context.cpp` |
| `M_driver_context_set_current_driver_context` | Implemented | `M_driver_context.cpp` |
| `M_driver_context_memory_info` | Implemented | `M_driver_context.cpp` |
| `M_driver_memory_alloc_pinned` | Implemented | `M_driver_memory.cpp` |
| `M_driver_memory_alloc_sync` | Implemented | `M_driver_memory.cpp` |
| `M_driver_memory_alloc_async` | Implemented | `M_driver_memory.cpp` |
| `M_driver_memory_free_pinned` | Implemented | `M_driver_memory.cpp` |
| `M_driver_memory_free_sync` | Implemented | `M_driver_memory.cpp` |
| `M_driver_memory_free_async` | Implemented | `M_driver_memory.cpp` |
| `M_driver_memory_wrap` | Implemented | `M_driver_memory.cpp` |
| `M_driver_memory_unwrap` | Implemented | `M_driver_memory.cpp` |
| `M_driver_memory_property` | Implemented | `M_driver_memory.cpp` |
| `M_driver_queue_create` | Implemented | `M_driver_queue.cpp` |
| `M_driver_queue_destroy` | Implemented | `M_driver_queue.cpp` |
| `M_driver_queue_copy_to_device` | Implemented | `M_driver_queue.cpp` |
| `M_driver_queue_copy_from_device` | Implemented | `M_driver_queue.cpp` |
| `M_driver_queue_copy_intra_device` | Implemented | `M_driver_queue.cpp` |
| `M_driver_queue_copy_inter_device` | Stub: UNIMPLEMENTED | `M_driver_queue.cpp` |
| `M_driver_copy_to_device_sync` | Implemented | `M_driver_context.cpp` |
| `M_driver_copy_from_device_sync` | Implemented | `M_driver_context.cpp` |
| `M_driver_copy_intra_device_sync` | Implemented | `M_driver_context.cpp` |
| `M_driver_copy_inter_device_sync` | Stub: UNIMPLEMENTED | `M_driver_context.cpp` |
| `M_driver_set_memory_sync` | Implemented | `M_driver_context.cpp` |
| `M_driver_fill_sync` | Implemented | `M_driver_context.cpp` |
| `M_driver_queue_set_memory` | Implemented | `M_driver_queue.cpp` |
| `M_driver_queue_fill` | Implemented | `M_driver_queue.cpp` |
| `M_driver_queue_execute` | Implemented; binds each argument by its parsed kind, launches | `M_driver_queue.cpp` |
| `M_driver_queue_record_event` | Implemented | `M_driver_queue.cpp` |
| `M_driver_queue_wait_for_events` | Implemented | `M_driver_queue.cpp` |
| `M_driver_queue_synchronize` | Implemented | `M_driver_queue.cpp` |
| `M_driver_queue_is_stream` | Implemented | `M_driver_queue.cpp` |
| `M_driver_queue_property` | Implemented; `native_handle` is the `cl_command_queue` | `M_driver_queue.cpp` |
| `M_driver_event_create` | Implemented | `M_driver_event.cpp` |
| `M_driver_event_destroy` | Implemented | `M_driver_event.cpp` |
| `M_driver_event_synchronize` | Implemented | `M_driver_event.cpp` |
| `M_driver_is_event_ready` | Implemented | `M_driver_event.cpp` |
| `M_driver_bundle_load` | Implemented; SPIR-V by magic, Physical64 only, built from IL | `M_driver_bundle.cpp` |
| `M_driver_bundle_unload` | Implemented; releases the `cl_program` | `M_driver_bundle.cpp` |
| `M_driver_function_load` | Implemented; entry point by exact name, indirect-access flags | `M_driver_function.cpp` |
| `M_driver_function_unload` | Implemented; releases the `cl_kernel` | `M_driver_function.cpp` |
| `M_driver_function_property` | Implemented; `native_handle` is the `cl_program` | `M_driver_function.cpp` |
| `M_driver_function_set_attribute` | Stub: UNIMPLEMENTED | `M_driver_function.cpp` |

That is 50 implemented and 3 stubs. The function attribute query stays a stub:
the header allows a backend to refuse it, and OpenCL has no equivalent. The
inter-device copies stay stubs as a capability a single OpenCL device does not
offer; the conformance suite skips their cases. The suite also skips the cases
of the optional groups the driver does not export.

The M4 symbols return these statuses beyond the handle checks. The
[driver section in the SPIR-V doc](spirv.md#driver) walks through the load and
launch path.

- `M_driver_bundle_load`: `M_DRIVER_STATUS_INCOMPATIBLE` for bytes without
  the SPIR-V magic word, for an addressing model other than Physical64, and
  for a module that declares `GenericPointer` on a device without the generic
  address space; `M_DRIVER_STATUS_BAD_BUNDLE` for a malformed module; the
  mapped OpenCL code when `clCreateProgramWithIL` or `clBuildProgram` fails,
  with the build log on stderr.
- `M_driver_function_load`: `M_DRIVER_STATUS_UNKNOWN_SYMBOL` for a name the
  module does not define. For a kernel with a struct that holds a pointer,
  `M_DRIVER_STATUS_UNSUPPORTED` when the runtime lacks `clSetKernelExecInfo`
  (it is resolved as optional, so every other kernel still loads), and the
  mapped code when the device indirect-access flag fails. Failures of the
  host and shared flags are tolerated: they cover pointers to host USM, which
  `alloc_pinned` returns, or to shared USM, and the device tests put only
  device memory inside structs.
- `M_driver_function_property`: `native_handle` is the `cl_program`, the
  module-level handle the HAL header documents.
- `M_driver_queue_property`: `native_handle` is the queue's
  `cl_command_queue`; any other name returns
  `M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME`.
- `M_driver_queue_execute`: `M_DRIVER_STATUS_UNSUPPORTED` for launch
  attributes and for `shared_mem_bytes > 0`; `M_DRIVER_STATUS_INVALID_ARG`
  for an argument count, kind or size that does not match the parameters
  parsed from the module (`SpirvReflect.h`); the mapped code when binding or
  `clEnqueueNDRangeKernel` fails. A failed enqueue also prints
  `OpenCLDriverPlugin: error: clEnqueueNDRangeKernel failed (<code>)` to
  stderr.

The driver properties are `api` (`opencl`, `M_driver_property` in
`M_driver_driver.cpp`) and `version`; the device properties are `name`
(`CL_DEVICE_NAME`) and `arch`. Any other name returns
`M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME`. `M_driver_create` and
`M_driver_device_count` return `SUCCESS` with no runtime and no device, because
the HAL raises on any other status.

## Conformance

`Target:OpenCLDriverConformanceTest` runs the shared suite
(`Target/test/PluginTest.cpp` at the monorepo root,
`//Target:DriverPluginTests`) against the
plugin. It is `manual`, so run it by name with `--config=opencl-runtime`;
`Target:device_tests_build` keeps it compiling in CI.

```bash
./bazelw test --config=opencl-runtime //plugins/opencl/Target:OpenCLDriverConformanceTest --test_output=all --nocache_test_results
```

On both devices, the PoCL CPU device and the Intel Arc B580, it last ran 64
tests from 5 test suites: 43 passed, 21 skipped, 0 failed. The suite on main has
72 tests from 6 test suites, adding six `DriverPluginBundleTest` cases, which
load the `vadd_spv` kernel and run here. A run now should report 51 passed and
the same 21 skips; that count and the table below come from reading
`Target/test/PluginTest.cpp`, not from a run on main. On a host with both Intel
runtimes, run it with `--config=opencl-b580` or `--config=opencl-intel-cpu` so
that the driver exposes one device; see
[Compile-time device filter](#compile-time-device-filter). The following table
lists the skips and their messages.

| Skipped test | Message |
|---|---|
| `DriverPluginContextTest.ContextCopyInterDeviceSync` | `peer copy requires at least two devices` |
| `DriverPluginQueueTest.CopyInterDevice` | `peer copy requires at least two devices` |
| `DriverPluginContextTest.PeerAccessCapabilityIsSymmetricAndSelfFalse` | `plugin does not export peer access` |
| `DriverPluginContextTest.PeerAccessEnableIsIdempotent` | `plugin does not export peer access` |
| `DriverPluginContextTest.PeerAccessSelfPairRejected` | `plugin does not export peer access` |
| `DriverPluginContextTest.PeerAccessNullArgs` | `plugin does not export peer access` |
| `DriverPluginQueueTest.QueueLaunchHostFunc` | `plugin does not export host functions` |
| The 11 `DriverPluginFlagTest` cases | `plugin does not export completion flags` |
| `DriverPluginContextTest.TraceCaptureNullArgs` | `plugin does not export trace capture` |
| `DriverPluginContextTest.TraceCaptureStopWithoutStartFails` | `plugin does not export trace capture` |
| `DriverPluginContextTest.TraceCaptureRoundTrip` | `plugin does not export trace capture` |

The CPU driver plugin (`Target/lib/CPU/` at the monorepo root) skips the same
21 cases with the same messages: `//Target:CPUPluginTest` on main ran 77 tests,
the 66 shared ones outside `DriverPluginBundleTest`, which it filters out, and
11 of its own, with 56 passed and 21 skipped. Any other
skip, or any failure, is a regression.
