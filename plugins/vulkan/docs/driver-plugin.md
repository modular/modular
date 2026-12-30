# Driver plugin: Vulkan on the MAX driver

`Target/lib/VulkanDriver/` builds `VulkanDriverPlugin` shared library, which
exports the `M_driver_*` C interface over a Vulkan compute queue. The driver
links no Vulkan library: `VulkanExecutor.c` defines `VK_NO_PROTOTYPES`, loads
the loader at run time, and resolves entry points with
`vkGetInstanceProcAddr`.

## Loading the Vulkan loader

Search order in `vkx_init()` (`VulkanExecutor.c`):

1. `MODULAR_VULKAN_LIBRARY`, a file path. If set and it fails to open, that is
   final; the driver reports the error and exposes 0 devices.
2. Linux: `libvulkan.so.1`, then `libvulkan.so`. macOS: `libvulkan.1.dylib`,
   then `libvulkan.dylib`.
3. Otherwise no devices (a warning goes to stderr).

The loader handle is never closed. `M_driver_destroy()` calls `vkx_shutdown()`,
which waits for the device and releases every Vulkan object so repeated
plugin load/unload cycles start clean.

## Device enumeration and arch

`VulkanExecutor.c` enumerates physical devices, skips anything below Vulkan
1.3 or without a compute queue, and classifies the first supported device:

- name contains `llvmpipe` or `lavapipe` -> arch `lavapipe`, 8-lane subgroups;
- name contains `RADV` -> arch `rdna`, 64-lane subgroups;
- `MODULAR_VULKAN_ARCH=rdna|lavapipe` overrides classification (useful for
  experiments and tests with another driver naming scheme).

The effective subgroup size is pinned to the target warp size (64 for `rdna`,
8 for `lavapipe`) with `VK_KHR` / Vulkan 1.3 subgroup size control when the
device permits it; if the device's default subgroup size already equals the
warp size, no override is requested. A device that cannot provide the warp
size is reported unsupported rather than silently producing wrong warp
primitives. The build's `rdna`/`lavapipe` platform sets
`MODULAR_VULKAN_DEVICE_FILTER` / `MODULAR_VULKAN_DEVICE_ARCH` in
`Target/BUILD.bazel`, so a build targeting one arch exposes 0 devices on the
other. A build with no Vulkan platform exposes whichever supported arch the
loader selects.

Device property responses:

- `name`: `VkPhysicalDeviceProperties::deviceName`;
- `arch`: `rdna` or `lavapipe`;
- `device_attribute`: `M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE` for every id
  (CUDA ids 75/76 must not be answered or a loader turns them into a CUDA
  arch; target facts live in the build's `GPUInfo`).

`M_driver_context_memory_info` reports the largest Vulkan memory heap as total
and that minus the driver's live device-allocation bytes as free. It is an
upper bound, not a driver memory-budget query.

## Memory model and kernel ABI

Every device allocation is a host-visible, coherent `VkBuffer`, and the address
the HAL sees is a synthetic 64-bit address from the driver's allocation map
(starting above `1 << 40`, spaced apart). Hook operations translate a view's
allocation and offset back to the executor's buffer id and byte offset; host
transfers drain the queue and `memcpy`, while device copies are recorded on
the compute queue.

A kernel is one SPIR-V module whose entry point (usually `main`) carries the
`mojo.vulkan.abi` launch description (see `docs/compiler-plugin.md`). At launch
the driver:

1. reads the argument bytes as the host packed them and extracts each pointer
   leaf's synthetic device address and each scalar slot's low bytes;
2. finds the allocation containing each pointer and binds its buffer at the
   byte offset; if that offset is not a multiple of
   `minStorageBufferOffsetAlignment`, it stages the tail in a scratch buffer,
   launches, and copies written scratch tails back (so arbitrary slices work);
3. null or unused pointer leaves bind a small placeholder buffer;
4. copies scalar/block-dim slots into the params buffer and sets the module's
   workgroup specialization constants to the launch block;
5. records bind, descriptor update, dispatch and a memory barrier in a
   command buffer. Launches batch up to 64 commands (or one submission when a
   grid exceeds `1 << 18` threads); nothing waits until the host touches
   memory, a sync, or a HAL event wait.

Buffer bindings are limited to 64 storage buffers per kernel (plus the params
buffer). Dynamic shared memory and launch attributes are unsupported
(`M_DRIVER_STATUS_UNSUPPORTED`), matching the compiler ABI, which only uses
static `Workgroup` arrays.

Ownership rules:

- `memory_wrap` accepts addresses inside one of this driver's device
  allocations (a view) or returns `M_DRIVER_STATUS_UNIMPLEMENTED` for foreign
  addresses; it cannot map arbitrary Vulkan buffers.
- `memory_unwrap` releases the handle's ownership and returns the synthetic
  address; the allocation stays in the driver's map so an owning `memory_wrap`
  on that address re-adopts it and frees the backing buffer when released.
- Pinned host memory is `malloc`ed, exposes `host_address` and
  `host_reachable=true`; device allocations answer `host_reachable=false`.

## Queues, synchronization and events

There is one in-order compute queue per device; queues created by the HAL are
handles onto it, so `queue_is_stream` reports true. Every recorded command is
preceded by a full compute/transfer memory barrier.

A timeline semaphore numbers submissions. `queue_record_event` flushes pending
commands and returns the current timeline value as the event's mark;
`is_event_ready` queries `vkGetSemaphoreCounterValue` without blocking;
`event_synchronize` and `queue_wait_for_events` wait on the timeline value with
`vkWaitSemaphores`. An unrecorded event is complete.

The plugin exports the `core`, `current_context` and `memory_async` HAL groups.
Peer access, occupancy, tensor maps, completion flags, host functions, queue
priorities, tracing, host registration, device print, VMM and dmabuf groups
are not implemented; the shared conformance suite skips them.

## Environment

- `MODULAR_VULKAN_LIBRARY`: Vulkan loader file path.
- `MODULAR_VULKAN_ARCH`: override device arch (`rdna` or `lavapipe`).
- `MODULAR_VULKAN_SUBMIT_EVERY`: commands per batch submission (default 64).
- `VK_PIPELINE_CACHE`: optional file for `VkPipelineCache` persistence (default
  off/in-memory).
- `VK_ICD_FILENAMES`: standard Khronos loader variable for choosing
  RADV/Lavapipe; the `vulkan-runtime` test config forwards it.

## Tests

- `VulkanDriverPluginTest` (`Target/test/VulkanDriverPluginTest.cpp`) covers
  the HAL contract, ownership round-trips, events, bundle/function loading,
  vector-add launches, and misaligned views.
- `VulkanDriverConformanceTest` runs the shared `//Target:DriverPluginTests`
  suite with `Target/test/fixtures/vadd.spv`.
- The fixtures README records how `vadd.spv` is assembled/validated.
