<!-- rumdl-disable-file MD060 -->

# Driver plugin: how the MAX driver loads and calls it

The MAX driver (code-named "NeoDriver") is a new plugin-friendly driver that
loads each vendor's driver plugin.

A vendor's driver plugin is a shared library that exports the `M_driver_*` C
interface (`SDK/include/HAL/`).

> [!NOTE]
> **Changing**: the interface is at version 0.1 and changes without notice
> ([`max_license/README.md`](../../max/mojo/max/_driver/max_license/README.md#status)),
> so re-read the cited code when you rebase. See
> [what's stable and what will change](overview.md#whats-stable-and-what-will-change).

Paths in `hal/` and `device_context_dispatch/` are relative to
`max/mojo/max/_driver/max_license/`.

## How a kernel call reaches your driver plugin

All code compiled with MAX reaches hardware through the MAX driver. A kernel
calls `DeviceContext[target]`, and each call passes down these layers to your
driver plugin:

```text
DeviceContext              device_context_dispatch/: rebuilt on the client API, so
  |                        MAX code runs unchanged
  v
client API (Mojo)          hal/: Device, Context, Queue, Buffer, Function;
  |                        your driver hooks specialize it at compile time
  v
vendor API (C)             M_driver_* in SDK/include/HAL/
  |
  v
driver plugin (.so)        yours: Target/lib/TemplateDriver/ in the template
  |
  v
vendor runtime             whatever your hardware ships
```

The MAX driver is the client API and the vendor API together. In code, both
go by "HAL": the C headers in `SDK/include/HAL/` and the Mojo `hal/` package
that wraps them. The `DeviceContext` layer is called the DCC
(`DeviceContext` compat layer) in code, and the HAL `max` package's
`HAL_DEVICE_CONTEXT` constant points `max.gpu.host` at it.

A bring-up supplies two of these pieces: the driver plugin, a library loaded
at run time by a `name@path` entry in `MODULAR_DRIVER_PLUGINS`, and the
driver hooks, Mojo code that your MAX hooks hold and that is
compiled into your kernels. The design is in
`max/mojo/max/_driver/max_license/README.md`.

## How the driver loads the `.so`

`MODULAR_DRIVER_PLUGINS` holds `name@<absolute path>` entries separated by `;`.
The name matches `GPUInfo.api` case-insensitively and is neither `cpu` nor
`gpu`; the DCC loads the first entry that satisfies the requested API
(`_plugin_spec_entry()` in `device_context_dispatch/device_context.mojo`). The
load runs in four steps:

1. `parse_driver_plugins()` (`hal/plugin_spec.mojo`) splits the spec into
   entries, and `RawDriver.load()` (`hal/plugin.mojo`) opens the entry's path
   with `OwnedDLHandle(entry.path, RTLD.NOW)`.
2. `RawPlugin` resolves the `HALFunction` fields of `RawPluginBase`
   (`hal/plugins/base.mojo`). A missing required symbol raises in
   `_resolve_hal_symbol()` (`hal/plugins/__init__.mojo`).
3. `RawPlugin._create_init_driver()` (`hal/plugins/__init__.mojo`) calls
   `M_driver_create` with the driver interface version MAX was built with. It
   raises on any status other than `SUCCESS`, and when the version the plugin
   writes back is incompatible (`HOST_DRIVER_VERSION.accepts()`): the major
   versions must match, and the plugin's minor version must be at least the
   host's.
4. `Driver.create()` (`hal/driver.mojo`) calls `M_driver_device_count`, which
   also raises on any other status (`RawDriver.device_count()` in
   `hal/plugin.mojo`).

So `M_driver_create` and `M_driver_device_count` must return `SUCCESS` even with
no device and no vendor runtime, and `M_driver_create` must always write back
the version it implements, as the template's does. A failing status doesn't mean
"no devices": the driver doesn't load. For how that failure looks, see
[troubleshooting](troubleshooting.md#symptoms).

## Call-path map

Implement the driver one milestone at a time, in the order of the
[bring-up milestones](bring-up.md#bring-up-milestones). Each milestone
needs the one before it.

### Before M1: export every symbol

The driver must export every symbol of the required `core` group in
`SDK/include/HAL/M_driver_hal_symbols.inc`; if one is missing, the HAL loader
rejects the plugin and every conformance test fails. Export each optional group
in full or not at all. The template exports the core group, most as stubs,
and four optional groups as stubs; step 5 of the
[bring-up workflow](bring-up.md#step-5-driver-plugin) says what to do
with them.

### M1: enumeration

Next, enumerate the devices in the system. This shows that the vendor runtime
and the MAX driver work together and can identify the devices.
`number_of_devices()` and `_accelerator_api_and_arch()`
(`device_context_dispatch/device_context.mojo`) need no context, queue, or
memory, and `mock_device_visible.mojo.test` exercises both.

The following table lists the calls this milestone needs.

| Symbol                             | Driver caller                                    | Template    |
|------------------------------------|--------------------------------------------------|-------------|
| `M_driver_create`                  | `RawPlugin._create_init_driver()`                | Implemented |
| `M_driver_device_count`            | `RawDriver.device_count()`                       | Implemented |
| `M_driver_device_get`              | `Device.__init__()`                              | Implemented |
| `M_driver_device_property("arch")` | `RawDriver.get_device_property_string()`         | Implemented |
| `M_driver_status_message`          | `RawDriver.get_status_message()`, on any failure | Implemented |

MAX picks which plugin to load by the `name@` prefix in
`MODULAR_DRIVER_PLUGINS`, not by the `M_DRIVER_PROPERTY_API` property. Return
the same name for that property anyway, because `Context.driver_name()`
reports it.

`M_driver_device_attribute` receives the IDs of MAX's `DeviceAttribute`
(`max/mojo/max/gpu/host/_legacy/device_attribute.mojo`), which are CUDA's
attribute numbers, so translate each one you support. Return
`M_DRIVER_STATUS_ARGUMENT_OUT_OF_RANGE` for an ID with no true equivalent, as
the CPU plugin does. `DeviceContext.compute_capability()` reads the
`COMPUTE_CAPABILITY_MAJOR` and `_MINOR` IDs.

The optional `M_DRIVER_PROPERTY_MOJO_TARGET` property (`"mojo_target"`, in
`SDK/include/HAL/M_driver_driver.h`) names a Mojo function that returns your
default `CompilationTarget`. The graph compiler calls it to type your
`DeviceContext` in a graph. Without it, the graph compiler uses
`default_accelerator()`. The template doesn't implement it and returns
`M_DRIVER_STATUS_UNKNOWN_PROPERTY_NAME`, which is how a plugin declines.
Graphs come after the template's first kernel.

### M2: context and queue

`DeviceContext()` (`DeviceContext.__init__()`) opens a device, a context,
and one stream. After the M1 calls (once per process), it calls
`M_driver_context_create` (`Context.__init__()`), `M_driver_queue_create`
(`Queue.__init__()`), and `M_driver_queue_is_stream` (`Stream.__init__()`), all
stubs in the template. The driver shares one context per device across every
`DeviceContext` that opens it in a process: only the first call makes a new
one, a later call on the same device reuses it, and only the last
`DeviceContext` to release the device tears the context down. Each
`DeviceContext` still gets its own stream. A plugin whose
`"max_queues_per_context"` property caps it at one queue per context keeps the
old one-context-per-`DeviceContext` behavior instead, so its second
`DeviceContext` on a device still calls `M_driver_context_create`. Teardown
runs in reverse: `M_driver_queue_destroy` (`RawDriver.destroy_queue()`),
`M_driver_context_destroy` (`RawDriver.destroy_context()`), and
`M_driver_destroy` (`RawDriver`'s destructor). `DeviceContext.synchronize()`
calls `M_driver_queue_synchronize` (`RawDriver.synchronize_queue()`), also a
stub in the template.

`M_driver_context_memory_info` reports free and total bytes.
`DeviceContext.get_memory_info()` raises when free memory is
`M_DRIVER_MEMORY_UNKNOWN`, although the header allows that value, and the
conformance suite expects free to be at most total. If your runtime can't
measure free memory, report the total minus the bytes your plugin has
allocated, and 0 if that would go below 0.

### M3: conformance

Run the [conformance suite](#conformance-suite) and make it pass before you
move on to kernel execution.

### M4: kernel execution

A basic program allocates device memory, copies data to it from the host,
launches a kernel by name, copies the results back, and synchronizes the host
and device. The template stubs every call these steps make:

- Allocate: `M_driver_memory_alloc_sync` (`RawDriver.alloc_sync()`), from the
  `DeviceBuffer` constructor (`DeviceBuffer.__init__()`).
- Address: `M_driver_memory_property("address")`
  (`Context.memory_get_address()`), which the DCC reads for each buffer's
  device address.
- Copy: `M_driver_queue_copy_to_device`, `_from_device`, and `_intra_device`
  (`RawDriver.copy_to_device()`, `copy_from_device()`, and
  `copy_intra_device()`).
- Load the kernel: `M_driver_bundle_load` (`Context.load_bundle()`), then
  `M_driver_function_load` (`RawDriver.load_function()`).
- Launch: `M_driver_queue_execute` (`RawDriver.execute_function()`), from
  `Queue.execute_grid_block()` or `Queue.execute_raw_grid_block()`
  (`hal/queue.mojo`). A `DeviceContext` launch reaches them only through the
  `enqueue` that your MAX hooks implement; see
  [execution config](bring-up.md#execution-config).
- Synchronize: `M_driver_queue_synchronize`, which M2 already needs.

Device compilation produces a bundle that holds the kernel object. To launch
a kernel, the caller passes `void **args`, `uint64_t *arg_sizes`, and
`num_args`: bytes and sizes, not argument kinds. The default `ArgPacker`,
`DenseArgPacker` (`hal/kernel_args.mojo`), passes each argument's device
encoding as is. If your runtime must tell a pointer from a value, recover the
kinds from the loaded module, or pack them yourself with an `ArgPacker` in
your MAX hooks. If your runtime binds arguments as state on a kernel handle
and then launches, hold a lock from the first bind through the enqueue, or
concurrent launches of one function bind each other's arguments. The driver
asks every target for the `"object"` emission kind
(`Context._compile_inner()`), which your compiler plugin produces. The
`"host_address"` memory property must be dereferenceable on the host for the
life of the allocation.
Events matter only when `M_driver_queue_is_stream` reports `false`
(`Stream._chain_wait()` and `Stream._chain_signal()`).

## Loading the vendor library

Don't link against the vendor library: open it with `dlopen` at run time, so
the plugin builds and loads on a machine without the vendor stack. Each
`M_driver_*` entry point is bridge code that calls the vendor API and maps its
status. Follow these rules, and read the in-tree loaders
(`Target/lib/HIP/HIPApi.h`, `Target/lib/CUDA/Loader/CUDALoader.cpp`) for
examples:

- Type each function pointer with `decltype(&::name)` from the vendor header,
  a Bazel build input. A headers-only repository works: a `cc_library` that
  lists the headers with `includes`, so they arrive as `-isystem`, and links
  no vendor library.
- Read the path from your own env var, `MODULAR_<PLUGIN>_LIBRARY`; macOS
  strips `DYLD_*`. Forward it to tests through a Bazel config
  ([per-device Bazel configs](bazel-device-configs.md)).
- Warn when a path you were given fails to open, print `dlerror()` on every
  failure, and don't fall back to a default library name: on a host with a
  system runtime, the fallback makes the
  [negative control](bring-up.md#hardware-tests) pass when it should
  fail. An absent runtime is the normal case: stay quiet and report zero
  devices.
- Open with `RTLD_LOCAL`, keep one process-wide handle and never `dlclose` it.
- Enumerate once and cache the device list. Serve `M_driver_device_count`,
  `M_driver_device_get`, and the `"arch"` property from that one list, so
  they can't disagree.
- Run the Mojo device tests, not only the C++ suites. A Mojo test process
  loads the repository's shared LLVM. A vendor runtime linked against another
  shared LLVM can then bind to the repository's copy and fail to open, while
  the C++ suites, which don't load it, pass. Link the runtime's LLVM
  statically when you can. This is **Interim**, while plugins and `mojo` share
  one LLVM in the process.
- Keep the plugin `.so` self-contained: no `dynamic_deps`, as in the template.
  The plugin toolchain stages only the `.so`, so a shared library it depends
  on can be missing at run time, and then the plugin fails to load.

The following sketch shows one bridge function. It's untested, and
`vendorGetDeviceCount` is a placeholder. Having no device isn't an error:
`RawDriver.device_count()` raises on any status other than `SUCCESS`, so
`M_driver_device_count` reports 0 and succeeds:

```cpp
static M_driver_status_t toModularStatus(vendorStatus status) {
  return status == VENDOR_SUCCESS ? M_DRIVER_STATUS_SUCCESS
                                  : M_DRIVER_STATUS_UNKNOWN_ERROR;
}

M_driver_status_t M_driver_device_count(M_driver_driver_t driver,
                                        int64_t *count) {
  int n = 0;
  vendorStatus status = vendorApi().vendorGetDeviceCount(&n);
  if (status == VENDOR_ERROR_NOT_FOUND) { // No device: report 0, still succeed.
    *count = 0;
    return M_DRIVER_STATUS_SUCCESS;
  }
  if (status != VENDOR_SUCCESS)
    return toModularStatus(status);
  *count = n;
  return M_DRIVER_STATUS_SUCCESS;
}
```

The sketch maps every vendor error to `M_DRIVER_STATUS_UNKNOWN_ERROR` for
brevity. Map each vendor code to the closest standard status in
`SDK/include/HAL/`, such as `M_DRIVER_STATUS_OUT_OF_MEMORY`,
`M_DRIVER_STATUS_INVALID_ARG`, or `M_DRIVER_STATUS_UNSUPPORTED`, so
`M_driver_status_message` needs no custom messages. The HAL has no device-fault
status, so a kernel fault surfaces as whatever status its vendor code maps to.
Print the raw vendor code to `stderr` when a launch fails.

Check it with
`./bazelw test --config=<name> //plugins/<name>/max/test:mock_device_visible.mojo.test`
and `./bazelw test //plugins/<name>/Target:<Name>DriverPluginTest`.

Model your driver on `Target/lib/CPU/`, the smallest in-tree plugin, then on
`Target/lib/CUDA/` for a discrete device. `//Target:CPUPluginTest` runs the
conformance suite against the CPU plugin. Don't copy two things from the CPU
plugin:

- Its `dynamic_deps`, which the rule above forbids.
- Its gaps in the HAL contract. `M_driver_property` and
  `M_driver_status_message` don't check for null arguments. Follow the header
  comments in `SDK/include/HAL/`; the template's unit test checks them.

## Conformance suite

`Target/test/PluginTest.cpp` is the shared suite, built as
`//Target:DriverPluginTests`. A stub fails each test that asserts `SUCCESS`.
The template runs it as `<Name>DriverConformanceTest`, tagged `manual` and
expected to fail; `<Name>DriverConformanceTest_build` keeps it compiling in
CI.

The code-loading cases (`DriverPluginBundleTest` in
`Target/test/PluginTest.cpp`) load a small code bundle that your driver
accepts. Add three variables to the conformance target's `env`:
`MODULAR_DRIVER_TEST_KERNEL`, the bundle's path;
`MODULAR_DRIVER_TEST_KERNEL_FILE_TYPE`, its `file_type`; and
`MODULAR_DRIVER_TEST_KERNEL_FUNCTION`, the name of a function in it.
The `TestKernel` helper in `Target/test/Fixture.h` reads these variables.
target sets none of them. For examples, read the `*_TEST_KERNEL_ENV`
dictionaries in `Target/BUILD.bazel`.

```bash
./bazelw test //plugins/<name>/Target:<Name>DriverConformanceTest \
  --curses=no --noshow_progress
```

Done means every applicable test passes, with no gtest filter, and every skip is
justified. For example, the peer-copy tests skip on a single device
(`DriverPluginQueueTest.CopyInterDevice` in `Target/test/PluginTest.cpp`). To
cross-check a single-device plugin, run `//Target:CPUPluginTest`: a plugin
that exports the same optional groups as the CPU plugin should skip the same
cases. For the suite's environment variables, see
[troubleshooting](troubleshooting.md#environment-variables-and-flags).
