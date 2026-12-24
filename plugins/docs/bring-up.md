<!-- rumdl-disable-file MD060 -->

# Hardware bring-up workflow

This page walks you through bringing up new hardware for MAX, from a copy of the
example plugin, `plugins/example/` ("the template"), to a kernel running on
the new device. For an introduction to how the plugin pieces fit together, read
[overview.md](overview.md).

Every step has the same three sections: Change, Verify, and If it fails.
Every test runs as a `./bazelw test` target, and every command runs from the
monorepo root. `<name>` is your plugin directory and `<Name>` is its type
prefix; the template uses `example` and `Template`.

Steps 3 and 4 need no device, and step 5 doesn't need a compiler plugin that
emits device code. After step 2, the compiler side (steps 3 and 4) and the
driver side (step 5) can proceed in parallel; they join at step 6.

## Prerequisites

- A monorepo checkout. Every step edits or builds sources in this tree, and
  bundle packaging for a stock `mojo` and `max` isn't available yet.
- A compiler built from the same commit and configuration as the compiler
  plugin it loads. The plugin's entry points return C++ objects, and the plugin
  brings its own copy of LLVM and MLIR.
- A host that passes these baseline tests. Run them before you copy anything;
  they need no device or vendor SDK:

  ```bash
  ./bazelw test //Target:CPUPluginTest --test_output=all
  ./bazelw test --config=example //plugins/example/... --test_output=all --curses=no --noshow_progress
  ```

  Both commands pass, and `mock_device_visible` prints
  `Total available devices: 1`. `CPUPluginTest` skips some cases, each with a
  capability reason such as `plugin does not export peer access`. A failure here
  is an environment problem, not your change.

## Bring-up milestones

The following table lists the four milestones a driver reaches, and where the
unmodified template stands on each.

| Milestone            | What works                                              | Check                                                | Template |
|----------------------|---------------------------------------------------------|------------------------------------------------------|----------|
| M1 enumeration       | The driver loads, counts devices, and reports the arch  | `max/test:mock_device_visible.mojo.test`             | Passes   |
| M2 context and queue | An empty `DeviceContext()` plus `synchronize()` works   | A test you write ([hardware tests](#hardware-tests)) | Not yet  |
| M3 conformance       | Contexts, memory, queues, and events behave as expected | `Target:<Name>DriverConformanceTest`                 | Fails    |
| M4 kernel execution  | A kernel loads and runs                                 | A vector add you write                               | Not yet  |

Conformance gates execution: don't expect M4 before M3. The M3 test is tagged
`manual`, so run it by name, as
[driver-plugin.md](driver-plugin.md#conformance-suite) shows.

### Shortest path to M1

To see your device enumerate quickly:

1. Copy and rename (step 1) and wire Bazel (step 2).
2. Add the `TARGETS` entry (step 4,
   [registration overlays](#registration-overlays)).
3. Implement `M_driver_create`, `M_driver_device_count`, `M_driver_device_get`,
   and `M_driver_device_property("arch")`.
4. Run `./bazelw test --config=<name>
   //plugins/<name>/max/test:mock_device_visible.mojo.test`.

## Step 1: copy and rename

Copy the template under your plugin's name, then rename its identifiers.

### Change

```bash
cp -r plugins/example plugins/<name>
```

Copy from the commit that your plugin will merge into, usually current
`main`. The template changes with the hooks traits, so an older copy can need
fixes that these steps don't describe.

Rename these strings together, because nothing checks at build time that they
still match. Rename the test targets too, such as `test_template_std_plugin`;
later checks use the new names.

| String                    | Where                                                                              | Must equal                                                                                                                           |
|---------------------------|------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| `"template"` (API name)   | The `driver_plugins` entry for the driver plugin in `bazel/toolchain/BUILD.bazel`   | `GPUInfo.api` in `targets.mojo`, and the `name@` prefix of `MODULAR_DRIVER_PLUGINS` in `Target/BUILD.bazel`. Can't be `cpu` or `gpu` |
| `"template"` (hooks name) | `stdlib_plugin` in the `#kgen.target` in `targets.mojo`                            | `TemplateStdPlugin.name` in `std_plugin.mojo`                                                                                        |
| `"templateisa"` (arch)    | The `M_DRIVER_DEVICE_PROPERTY_ARCH` case in `Target/lib/TemplateDriver/Device.cpp` | `GPUInfo.arch_name` and the target's `arch` in `targets.mojo`                                                                        |
| `"template:templateisa"`  | `copts` of `mojo_copts_toolchain` in `bazel/toolchain/BUILD.bazel`                  | `<api>:<arch>`, which `normalize_target_arch` in `targets.mojo` strips to the arch                                                   |

An API-name mismatch reports zero devices with no error.

Also rename the `Template*` types, `TEMPLATE_ISA`, `TEMPLATE_PLUGINS`, the
`template_accel` directory, `TemplateDriver`, the device name (the
`M_DRIVER_DEVICE_PROPERTY_NAME` case in `Device.cpp`), and the `example` Bazel
and `.bazelrc` names. Replace the invented numbers in the `GPUInfo` inside
`TEMPLATE_ISA` with datasheet values. Then list what you missed, in code and in
comments that name an identifier:

```bash
grep -rn -i -E 'template[a-z0-9_@:-]|"template|example' plugins/<name> --include='*.mojo' --include='*.cpp' --include='*.h' --include='*.bazel'
find plugins/<name> -iname '*template*'
```

### Verify

- The `grep` and `find` commands above print nothing, except prose such as
  "this template" or "for example", which can stay. Every other match names an
  identifier, a Bazel label, or a config that you must still rename.
- `./bazelw query //plugins/<name>/...` resolves.

This check doesn't confirm that the names in the table still match each other.
Step 2's checks do.

### If it fails

If step 2 later finds 0 devices or skips the plugin's tests, a name in the table
probably doesn't match. See [troubleshooting](troubleshooting.md#symptoms).

## Step 2: Bazel wiring

> [!NOTE]
> **Interim**: plugin bundles will replace this wiring. Until then, a plugin
> builds inside a Modular checkout and selects itself through a Bazel platform.

A build selects the plugin by targeting a platform that carries the plugin's
device constraint. Four Bazel concepts make this work:

- A constraint is a typed fact about a machine, such as "OS = linux". The
  plugin declares one value, `template_accelerator`, for its device.
- A platform is a named set of constraints. `--platforms=` picks the target
  platform, the machine you build for.
- A toolchain whose `target_compatible_with` lists the constraint resolves only
  when the target platform carries it. Every other build falls through to the
  default toolchain.
- An execution platform runs build actions and tests. Bazel's default test
  toolchain requires it to carry the target platform's constraints, so the
  plugin's platform is also registered as one.

### Change

The wiring spans the following files. Mirror the template's version of each.

- `BUILD.bazel`: the `template_accelerator` constraint and `template-platform`.
  The platform carries the constraint and sets `--//:hal_device_context=true`,
  which turns on the MAX driver's `DeviceContext`. Keep its parent
  `@platforms//host`, not `@mojo_host_platform`: on a GPU machine the probed
  platform adds a second `--target-accelerator` and the compile fails.
- `hal_enabled_setting` in `BUILD.bazel`: one `config_setting` over the
  constraint and `//:hal_device_context`. Don't make it a skylib
  `config_setting_group`, which a `select` can't prefer over
  `//:hal_device_context_enabled`.
- `bazel/toolchain/BUILD.bazel`: `mojo_toolchain` names the compiler plugin and
  the `driver_plugins` with their names; `mojo_copts_toolchain` supplies
  `--target-accelerator=<api>:<arch>`. Both `toolchain()`s gate on the
  constraint, with no OS or CPU constraint.
- `max/test/BUILD.bazel`: the Mojo tests set `target_compatible_with` to the
  constraint.
- `max/mojo/max_hal/BUILD.bazel`: the `max` that the MAX driver's
  `DeviceContext` compiles against. Keep its `layers` in the template's order:
  the plugin's base layer, its overlay, then `hal_backend_layer`, which sets
  `HAL_DEVICE_CONTEXT` to `True` (`hal_backend/backend_selection.mojo`) over
  the base layer's `False`. Put per-target `DeviceContext` behavior in your
  MAX hooks, not in an overlay file. Don't depend on
  `//MLRT:Driver/DeviceContext`: it closes a cycle.
- `oss/modular/bazel/common.MODULE.bazel`: a `register_toolchains` entry.
- `MODULE.bazel` and `oss/modular/oss.MODULE.bazel`: `hal_enabled_setting` as
  an arm, in any position, of both the `max_mojo` and `hal_device_context_max`
  selects.
- `bazel/<name>.bazelrc`: a stanza that sets `--platforms=` and
  `--extra_execution_platforms=` to your platform, and clears
  `--remote_executor=` so the build stays local. Import it from `.bazelrc`
  and `oss/modular/.bazelrc`.
- `.github/CODEOWNERS`: a line that assigns your directory to its owners.
  `bazel/lint/lint_owners.py` fails on unowned files.

Use `--config=<name>` alone. With a `remote-*` config or another plugin's
config, the last `--platforms` wins silently, so either the plugin is off and
its Mojo tests skip, or the run is local. Every `--config=<name>` run is local;
a device whose tests run on a remote pool needs a stanza and a platform that
name the pool, as the comment above the template's platform says.

If your plugin targets more than one device or runtime, give each its own
device constraint value, platform, copts toolchain, and config. A CPU runtime
of your API counts as a device. See
[per-device Bazel configs](bazel-device-configs.md).

### Verify

Run these in order:

1. `./bazelw query //plugins/<name>/...` resolves.
2. Without the config, the default build is unaffected:

   ```bash
   ./bazelw test //plugins/<name>/... --curses=no --noshow_progress
   ```

   Every test that runs passes. The plugin's Mojo tests are skipped, because
   they need the plugin's platform.
3. With the config, the plugin's tests run:

   ```bash
   ./bazelw test --config=<name> //plugins/<name>/... --test_output=all --curses=no --noshow_progress
   ```

   - Every test passes, and none is skipped.
   - `mock_device_visible` prints `Total available devices: 1`, from the
     synthetic device the copy still has.

   This run also checks step 1's table: `mock_device_visible` asserts the API
   name and the arch.

### If it fails

Skipped tests and a `too many specified target accelerators` error each have a
row in [troubleshooting](troubleshooting.md#symptoms).

## Step 3: compiler plugin

The template's compiler plugin is
`Mojo/lib/Compiler/TemplateCompilerPlugin.cpp`, a stub that prints
`Plugin enabled` on load.

### Change

Replace the stub with your compiler plugin. Its three entry points,
`M_KGEN_getTargetTraits`, `M_KGEN_getTargetLowering`, and
`M_KGEN_getTargetBackend`, are independent and optional.
`M_KGEN_getTargetBackend` handles LLVM-level codegen and object emission.

The driver receives each kernel name in `M_driver_function_load`. Look it
up exactly as received: don't demangle, trim, or match a prefix
(`M_driver_function_load` in
`plugins/opencl/Target/lib/OpenCLDriver/M_driver_function.cpp`).

If your backend isn't in the host's LLVM library, the plugin must link and
register it itself; see [optional LLVM backends](compiler-backends.md).

Legalize address spaces before optimization. Mojo's LLVM IR uses address space 0
for both `alloca` results and generic pointers, and your backend can give the
numbers other meanings. Before optimization, a non-`alloca` pointer in space 0
is always generic, so the rewrite is a type map with no inference; after
inlining, its origin is hard to recover. Add the pass at the earliest hook that
runs at every optimization level, such as `addPipelineStartPasses`, and make it
reject every cast it can't map, with a diagnostic. See
`plugins/opencl/docs/spirv-address-spaces.md` for a worked example.

For the entry points, read the
[compiler plugin section](../../max/mojo/max/_plugin/README.md#codegen-backend-plugin)
of the `_plugin` README.

> [!IMPORTANT]
> **Not yet documented**: a reference compiler plugin that emits device code.
> Without one, `mojo` can't emit device code, and steps 4 and 6 can check
> only what they select. Ask the Mojo compiler team before you design one.
> One in-tree backend emits device code: `plugins/opencl/Mojo/`, which
> emits SPIR-V. Read it as one example, not as the pattern.

### Verify

- `./bazelw test //plugins/<name>/Mojo/test:plugin_enabled.mojo.test` passes.
- The output contains `Plugin enabled`, which the stub prints when the
  compiler loads it. Keep printing it, or change the test's `CHECK` line.

This proves the compiler loads your plugin, not that it emits device code.

### If it fails

If the compiler can't open a plugin path, it skips that path without an error.
So if `Plugin enabled` is missing, check which path the compiler used. The
compiler loads the paths listed in `MODULAR_COMPILER_PLUGINS`. If that variable
is unset or empty, it loads `mojo_plugin_paths` from `modular.cfg` instead:

- Under `./bazelw test`, your test target sets `MODULAR_COMPILER_PLUGINS`, so
  the compiler loads your plugin.
- In a shell set up by `utils/start-modular.sh`, the variable is unset, so the
  compiler reads the `modular.cfg` that `//:install` generated. That file always
  names a plugin path, which might not be yours. Set `MODULAR_COMPILER_PLUGINS`
  to your plugin's path, or add your compiler plugin to the targets of
  `//:install` under your config, as the root `BUILD.bazel` does for other
  plugins.

That's why a test can pass while the same `mojo` command fails in a shell.

After the plugins you name, the compiler loads the plugins that ship with it
from its plugin directory. Name your plugin with one of the settings above;
don't build it into that directory. If two loaded plugins provide the same
target, the compiler uses the first and prints a warning that names both.

## Step 4: target and hooks

The template keeps the target and its hooks in
`max/mojo/max/_plugin/template_accel/`: `std_plugin.mojo`, `targets.mojo`, and
`max_plugin.mojo`.

### Change

1. In `std_plugin.mojo`, set `device_kind`, the one required member of the
   standard library hooks (`PluginHooks` in
   `Mojo/stdlib/std/_plugin/_trait.mojo`). Use `.other(name, True)` until your
   compiler plugin emits device code, even for a SIMT device, because
   `TargetDeviceKind.gpu` routes the standard library's GPU primitives to your
   target. After that, a SIMT device uses `.gpu` and sets `gpu_id_fn`, or no
   kernel that reads `thread_idx` or another execution index compiles. On a
   `gpu` device, `print()`, the timers, and `time.sleep()` also need their
   hooks; on any other device they fall back to the host implementation. Set
   the ones your kernels use. Make assertions compile, because Bazel builds
   Mojo tests with assertions on and the assertion path reaches `_printf` even
   when it isn't taken: a device without a usable `printf` sets
   `printf_emit_fn`, or sets `_handles_debug_assert` and implements
   `debug_assert_emit_fn`. Their docstrings in `PluginHooks` give the rule.
2. In `targets.mojo`, write the target as a `CompilationTarget` constant, as
   `TEMPLATE_ISA` does, and list it in a `TargetAcceleratorCollection`. Its
   `opaque_plugin` payload holds your plugins and a `TargetInfo` that carries
   the device's `GPUInfo` (`TargetInfo` in
   `Mojo/stdlib/std/_gpu/host/info.mojo`); `CompilationTarget.gpu_info()` reads
   it from there, and fails to compile for a target without one. The template's
   triple is fictional; use the one your compiler plugin targets. Give the
   target an `arch` that no other target uses: a real processor name such as
   `sm_80` reports 0 devices, because the target is found by its arch
   (`get_gpu_target`). Arch names are global: every collection's
   `normalize_target_arch` sees every arch string, and exactly one entry must
   match. Avoid a name that contains `sm` or starts with `mi`, which existing
   collections claim, and make an alias name the same die, never a family.
3. Add the collection to `TARGETS`
   ([registration overlays](#registration-overlays)).
4. In `max_plugin.mojo`, which holds the MAX hooks, set `warp_size`
   and `ExecutionConfigType`; step 6 adds the launch hooks. A GPU-like device
   must also lower `shuffle_idx_fn`. Keep `TemplateMaxPlugin` in the target's
   payload. With more than one target, choose `warp_size` from the `_arch()` of
   the target that `HookFor` passes in, not from `_accelerator_warp_size()`,
   which reads the device the build targets (`OpenCLMaxPluginHooks` in
   `plugins/opencl/max/mojo/max/_plugin/opencl/__init__.mojo`).

For models, read `max/mojo/max/_plugin/cuda/targets.mojo` for a full target,
`Mojo/stdlib/test/_plugin/test_gpu_target_plugin.mojo` for selection tests,
and `max/mojo/test/gpu/codegen/` (`test_sync_codegen.mojo`,
`test_shuffle_codegen.mojo`, `test_plugin_select.mojo`) for codegen tests.

To lower a math function such as `cos` yourself, set `unary_math_fn` in your
standard library hooks: bind `unary_math_fn[op, dtype, width]` and `match` on
`op` with no wildcard case. Each lowerable `std.math` function checks that
hook first (`cos()` in `Mojo/stdlib/std/math/math.mojo`). The template ships
no override; model yours on `Mojo/stdlib/std/_plugin/metal/metal_plugin.mojo`.

The template doesn't ship layout hooks; see the step 6 alert and
[device memory](#device-memory).

Some standard library GPU paths, such as building an assertion message, call
`malloc` and `free`, which have no hook. On a device with no device heap, your
backend must replace those calls, for example with an abort.

### Verify

Run the two selection tests, which need no device code:

```bash
./bazelw test --config=<name> //plugins/<name>/max/test:test_<name>_std_plugin.mojo.test //plugins/<name>/max/test:test_<name>_max_plugin.mojo.test
```

- `test_<name>_std_plugin` passes: the target selects your standard library
  hooks.
- `test_<name>_max_plugin` passes: the MAX hooks lookup finds yours rather
  than falling through to `DefaultMaxPlugin`.

Once your compiler plugin emits device code, add a
`compile_info[kernel, target=T]()` test that checks your hooks' lowering.

### If it fails

A missing `gpu_id_fn` or `shuffle_idx_fn` and a missing or duplicate `TARGETS`
entry each have a row in [troubleshooting](troubleshooting.md#symptoms).

## Step 5: driver plugin

The template's driver plugin is `Target/lib/TemplateDriver/`, which implements
a few symbols and stubs the rest
([counts](driver-plugin.md#before-m1-export-every-symbol)).

### Change

Implement the entry points in the order of the
[call-path map](driver-plugin.md#call-path-map) and load your vendor runtime as
[driver-plugin.md](driver-plugin.md#loading-the-vendor-library) describes.

For models, read `Target/lib/CPU/`, then `Target/lib/CUDA/`. Don't copy the CPU
plugin's `dynamic_deps` or its gaps in the HAL contract; see
[loading the vendor library](driver-plugin.md#loading-the-vendor-library).

#### Decide the memory model first

Before you write memory code, find out whether your runtime gives each
allocation a device address that a kernel can dereference. The MAX driver
passes a buffer's `"address"` property to kernels as a raw pointer
([device memory](#device-memory)). Don't cast an opaque handle into that
property: the kernel reads the wrong memory and nothing reports it. Write a
small probe that reports, per device, which memory models the runtime offers,
then choose one that gives raw addresses, or stop and ask, because
handle-addressed memory isn't documented yet. Keep the probe's verdict as a
check in the driver, so that a device without that model fails its memory
tests instead of corrupting data.

For a worked example, see the "Memory model" section of
`plugins/opencl/docs/driver-plugin.md`: OpenCL buffer objects are
handles, so that plugin allocates unified shared memory, which gives raw
pointers, and checks for it in `resolveUsm`
(`plugins/opencl/Target/lib/OpenCLDriver/Usm.cpp`).

#### Load the runtime reproducibly

A test must load the runtime you meant, not whichever one the host has:

- Give the plugin its own library-path override, `MODULAR_<PLUGIN>_LIBRARY`,
  that holds a file path. `DYLD_LIBRARY_PATH` doesn't work, because macOS
  removes `DYLD_*` variables from Bazel's test wrapper.
- Forward the variable to tests through a Bazel config; see
  [per-device Bazel configs](bazel-device-configs.md).
- When the override is set and the library doesn't open, print the path and
  `dlerror()`, report no devices, and never fall back to a default library
  name. A fallback hides a wrong path behind a system runtime.
- Test through Mojo, not only through the C++ driver tests. A Mojo test
  process loads the repository's shared LLVM, and a runtime linked against
  another shared LLVM can fail to load there while the C++ tests pass. Link
  such a runtime's LLVM statically.

See `kLibraryEnvVar` and `openLibrary` in
`plugins/opencl/Target/lib/OpenCLDriver/OpenCLApi.cpp`.

#### Contract details the conformance suite checks

- `M_driver_context_memory_info`: `DeviceContext.get_memory_info()` raises when
  free memory is `M_DRIVER_MEMORY_UNKNOWN`, and the conformance suite requires
  `free <= total`. If the runtime can't report free memory, report the total
  minus the bytes the plugin holds, saturating at 0.
- Status mapping: map vendor errors to the standard statuses, such as success,
  out of memory, invalid argument, and unknown error, so that
  `M_driver_status_message` needs no custom messages. The sketch in
  [driver-plugin.md](driver-plugin.md#loading-the-vendor-library) maps all
  errors to unknown error; a real driver needs more.
- Argument checks: check every argument before doing any work. A null handle
  returns its `BAD_*` status, except a null `M_driver_flag_t`, which returns
  `M_DRIVER_STATUS_INVALID_ARG`. A null memory view returns
  `M_DRIVER_STATUS_BAD_MEMORY`, and any other required null pointer returns
  `M_DRIVER_STATUS_INVALID_ARG`. Freeing a null memory handle succeeds and does
  nothing. An operation on a zero-size view succeeds without reading the view's
  memory, which can be null, but a fill still rejects an unsupported
  `value_size`. The "Argument checks" comment in
  `SDK/include/HAL/M_driver_common.h` gives the full rule, the template's
  `Validate.h` implements it, and `Target/test/ArgumentContractTest.cpp` checks
  every entry point.
- Device faults: the HAL has no status for a kernel that faults, and a runtime
  can report one as another error, such as out of memory. Print the raw vendor
  code to stderr when a launch fails, so that the cause stays visible.

A first M2 test opens `DeviceContext()`, calls `synchronize()`, and checks that
`get_memory_info()` returns `free <= total`
(`plugins/opencl/max/test/opencl_empty_context.mojo`).

### Verify

Check these in order. Items 1 to 3 are milestones M1 to M3 in
[bring-up milestones](#bring-up-milestones).

1. M1: your hardware test, written by the [hardware tests](#hardware-tests)
   rules, passes on the device and prints the real device count. With
   discovery broken on purpose, the same uncached run fails.
2. M2: a second hardware test, written by the same rules, constructs
   `DeviceContext()` and calls `synchronize()` and `get_memory_info()`
   without raising. `get_memory_info()` raises when the driver reports free
   memory as unknown; see
   [M2](driver-plugin.md#m2-context-and-queue).
3. M3: the conformance suite passes, with no gtest filter:

   ```bash
   ./bazelw test //plugins/<name>/Target:<Name>DriverConformanceTest --test_output=all
   ```

   Skipped cases are fine if each names a capability your driver lacks, such as
   `plugin does not export peer access`. A case for an optional group that you
   export runs, so a stub there fails. The code-loading cases fail until the
   target names a test kernel; see
   [conformance suite](driver-plugin.md#conformance-suite).
4. `//plugins/<name>/Target:<Name>DriverPluginTest` still passes.

Item 4 alone proves nothing, because the unit test passes with every stub in
place. It does check argument and version handling that conformance doesn't.
When you implement a stub, replace its `UNIMPLEMENTED` line in
`<Name>DriverStubTest` with a real test.

The template exports four optional groups as stubs: `current_context`,
`host_func`, `memory_async`, and `occupancy` (`OptionalGroups` in
`Target/test/TemplateDriverPluginTest.cpp`). For each one, implement the whole
group or delete all of its stubs, even if conformance passes: `occupancy` has
no functional cases. When you delete a group, also delete its lines
in `<Name>DriverStubTest` and flip its `present()` check in `OptionalGroups`.

### If it fails

If M1 finds 0 devices, or the conformance suite fails every test, see
[troubleshooting](troubleshooting.md#symptoms).

## Step 6: driver hooks and the first kernel

The template's driver hooks are in
`max/mojo/max/_plugin/template_accel/max_plugin.mojo`.
`TemplateMaxPluginHooks` names the CPU `ExecutionConfigType` and implements
none of the launch hooks, so no typed launch for the template's target
compiles.

### Change

1. In your MAX hooks, implement the three launch members that
   [execution config](#execution-config) describes: `ExecutionConfigType`,
   `_normalize_config`, and `enqueue`. Every typed launch calls the last two,
   from `DeviceContext.enqueue_function()`, a `DeviceFunction`, or
   `Queue.execute()`, and both default to `comptime assert False`. Keep the
   defaults of the other launch members, `ArgPacker` and `FunctionWrapper`,
   until your device needs more.
2. Write the first kernel test, `max/test/test_vector_add.mojo`; the template
   ships none. Model it on `MLRT/test/Driver/HAL/test_e2e_driver.mojo`, which
   compiles a vector add, launches it with `Queue.execute_raw_grid_block()`,
   and checks every element. That call goes to the driver without the launch
   hooks, so it can run before item 1 is done. For the `DeviceContext` path,
   model it on `_run_test_function_checked` in
   `max/mojo/test/asyncrt/test_function.mojo`, which needs item 1. Follow
   the [hardware tests](#hardware-tests) rules.

A vector add passes only pointers and one integer, so it doesn't test most of
the kernel-argument ABI. Before you go further, add a test that passes each
kind of argument your kernels will take, and checks every byte the kernel
writes:

- Give every field a distinct value, so that a swapped or dropped field
  writes the wrong slot.
- Include a struct with padding between members, and a struct that holds a
  device pointer the kernel stores through.
- Fill the output with guard values first, and check that the slots around
  each written one still hold them.
- If the runtime can't report a kernel's parameter types and sizes, the
  driver must read them from the device binary itself. Test that reader
  without a device.
- Don't assume that every runtime accepts aggregate kernel parameters passed
  directly. Some compile them only in another form, such as a `byval`
  pointer parameter in LLVM IR. Gate the test away from a runtime that fails,
  with a TODO.

See `plugins/opencl/max/test/opencl_struct_args.mojo`,
`plugins/opencl/Target/lib/OpenCLDriver/SpirvReflect.h`, and the
"Known issues" section of `plugins/opencl/docs/spirv.md`.

A kernel that distributes a vector across the lanes of a hardware group and
uses barriers, broadcasts, or shuffles needs a pinned group width and
`convergent` collective calls. The OpenCL plugin's
`plugins/opencl/docs/subgroups.md` is the worked example.

> [!IMPORTANT]
> **Not yet documented**: layout hooks, handle-addressed memory (see
> [device memory](#device-memory)), graph-op kernels, and whole models. The
> template's targets name no layout plugin, and plain `TileTensor` uses
> `DefaultEngine`. The template stops at the first kernel. Ask the hardware
> bring-up team before you continue past it.

### Verify

This step needs M3 (step 5) and a compiler plugin that emits device code
(step 3).

- The vector-add test passes on the device:

  ```bash
  ./bazelw test --config=<name> //plugins/<name>/max/test:test_vector_add.mojo.test --test_output=all
  ```

- The test checks every element of the result against a value computed on the
  host, so a pass means the kernel ran and computed the right answer.
- With the kernel broken on purpose, the same uncached run fails. See
  [hardware tests](#hardware-tests).

### If it fails

If the test doesn't compile, check
[troubleshooting](troubleshooting.md#symptoms) for the launch-hook error, and
confirm that your compiler plugin emits device code (step 3). If it compiles
but fails on the device, rerun the conformance suite (step 5) before you debug
the kernel.

## Device memory

Four separate responsibilities decide how device memory works:

1. Storage. `TileTensor` takes a `TensorEngine` as its `Engine` parameter
   (`max/kernels/src/layout/tile_tensor.mojo`). `LayoutPluginHooks`
   (`max/kernels/src/layout/_plugin/_trait.mojo`) selects one per layout and
   address space. A backend names its hooks in its targets' `opaque_plugin`
   payload. Plain `TileTensor` uses `DefaultEngine`, and a hook doesn't
   rewrite it, so the template names none.
2. Encoding. `DevicePassable` and `DeviceTypeEncoder`
   (`Mojo/stdlib/std/builtin/device_passable.mojo`) define how a value crosses
   to the device. The stock launch packs arguments with `DenseArgPacker`, the
   default `ArgPacker` (`hal/kernel_args.mojo`), and a `DeviceBuffer` encodes
   as its raw device address (`DeviceBuffer._to_device_type()`).
3. Allocation. The stock `DeviceBuffer` reads the driver's `"address"` memory
   property when it's constructed (`DeviceBuffer.__init__()` in
   `device_context_dispatch/device_buffer.mojo`).
4. Launch. Your MAX hooks' `enqueue` submits every typed launch. An
   `ArgPacker` in your MAX hooks can also take over argument packing
   (`MaxPluginHooks` in `max/mojo/max/_plugin/_trait.mojo`).

> [!IMPORTANT]
> **Not yet documented**: handle-addressed memory, where the device exposes
> handles instead of flat addresses. The design allows it, but the default
> MAX driver path doesn't support it alone, and the template doesn't
> demonstrate it. Ask the hardware bring-up team before you design a recipe.

To find out which case your runtime is, see
[decide the memory model first](#decide-the-memory-model-first).

## Execution config

Every typed launch first checks that your config type supports what the caller
asked for, such as clusters or launch attributes, and calls your
`_normalize_config`. Then `Queue._pack_and_launch()` (`hal/queue.mojo`) packs
the arguments with your `ArgPacker` and calls your `enqueue`. A plugin that
launches typed kernels implements these members of its MAX hooks
(`MaxPluginHooks` in `max/mojo/max/_plugin/_trait.mojo`):

- `ExecutionConfigType`, required with no default: the config type your
  launch takes. The template names the CPU config of `DefaultMaxPluginHooks`,
  which has no grid or block dimensions. A device that launches a grid of
  blocks names a grid/block config, such as `GPUExecutionConfiguration`
  (`hal/execution_config/gpu_execution_config.mojo`).
- `_normalize_config`: converts the config the caller passed into your
  `ExecutionConfigType`. The default makes an empty config of that type and has
  the caller's config copy its fields onto it with `normalize_to()`, so your
  config type needs a default constructor. Override it only for a conversion
  that `normalize_to()` can't express. A launch that carries extra launch
  attributes raises unless your config type holds launch attributes.
- `enqueue`: launches the loaded function on the queue with the packed arguments
  and your normalized config. The conversion before it has already rejected grid
  and block dimensions outside `[1, Int32.max]`. `Queue.execute_grid_block()`
  takes a `GPUExecutionConfiguration`, and `Queue.execute_raw_grid_block()`
  takes a prebuilt `M_driver_queue_execute_config_gpu`; both call
  `M_driver_queue_execute`. The caller keeps the packed arguments alive until
  `enqueue` returns. The default fails to compile.

`ArgPacker` (default `DenseArgPacker`), `FunctionWrapper`, and `extensions`
(default `DefaultHALExtensions`, which the template keeps) are optional.

Generic code reads `DeviceContext.ContextExecutionConfigType`
(`device_context_dispatch/device_context.mojo`). It's your config when your
config isn't grid/block shaped. Otherwise it's a `GPUExecutionConfiguration`
with the cluster and launch-attribute support that your config has.

## Kernel dumps

The `DUMP_ACCEL` defines dump the compiled forms of a kernel
(`max/mojo/max/gpu/host/_dump.mojo`). The core names three shared forms,
`asm`, `vendor_ir` and `llvm`, and asks your MAX hooks which forms your target
has and how to write them:

- `dump_form_names`: the forms your target has, as a comma-separated list. It
  names the shared forms your target has, and your own forms as
  `<plugin>.<name>`, where `<plugin>` is the `name` of your `MaxPlugin`. The
  default is `asm,llvm`.
- `dump_form[func, form=...]`: writes one form from that list to
  `<stem>.<extension>`, or prints it when there is no stem. The default
  writes `asm` as the assembly the compiler emits (`.s`) and `llvm` as the
  optimized LLVM IR (`.ll`).

Keep the defaults when they fit your target, as OpenCL does. Override both
members when your target has another form, or when its assembly needs a vendor
tool; `CudaMaxPluginHooks` (`max/mojo/max/_plugin/cuda/__init__.mojo`) does
both. The helpers in `max/mojo/max/_plugin/_dumper.mojo` write a file and dump
LLVM IR. End `dump_form` with
`comptime assert form == "<last form>", _no_dump_code(form)`, so that a form
you list without code fails the build.

List only the forms your target can always dump. A build that selects a form
you don't list skips it, which lets one set of defines serve every target. A
listed form that fails to compile fails that build instead. Remove `asm` from
the list if your compiler can't emit assembly.

`func` is `FunctionWrapper.wrap[kernel]`, the function a launch compiles, so
a dump includes your entry wrapper.

A plugin that sets `_handles_closure_kernels` compiles closure kernels in its
own `compile_closure_fn`. Those kernels don't dump under `DUMP_ACCEL=ALL`,
because the launch dump runs only where `DeviceFunction` compiles a kernel.

To verify, copy `plugins/opencl/max/test/test_opencl_kernel_dumper.mojo`. It
needs no device: it calls `dump_form` for each listed form and checks a marker
in each file.

## Registration overlays

> [!NOTE]
> **Interim**: plugin bundles will remove the need to replace `_overlay.mojo`
> files.

Under `--config=<name>`, Bazel builds `max` from ordered source layers, and a
plugin file replaces the base file at the same path
(`plugins/<name>/max/mojo/max/BUILD.bazel` defines the plugin's layer). The
`TARGETS` list, in `plugins/<name>/max/mojo/max/_plugin/_overlay.mojo`, is
such a file: it describes your device to `max`. Add your
`TargetAcceleratorCollection`. Host code that
resolves your device through `TARGETS` compiles only when exactly one entry
matches it, so a missing or duplicate entry fails (`_LookupTargetAccelerator` in
`Mojo/stdlib/std/_gpu/host/info.mojo`). The driver hooks need no list: the MAX
driver reads them from your MAX hooks.

The plugin's copy replaces the base file; it does not extend it. Keep every
base entry, add yours, and update the copy when the base file changes.

## Hardware tests

- Put each hardware test beside `max/test/mock_device_visible.mojo` with
  `tags = ["local", "no-remote"]`, and `"no-sandbox"` if enumeration needs
  `/dev` nodes.
- Assert a device count of at least 1 (the template asserts exactly 1 for its
  synthetic device). `has_accelerator()` is a compile-time constant, so
  without the assertion the test measures the platform, not the hardware.
- Run an uncached negative control once, naming the target and the config
  (a wildcard silently skips an incompatible test). Break discovery on purpose
  and confirm the run fails; if both runs pass, the first proved nothing:

  ```bash
  ./bazelw test --config=<name> \
    //plugins/<name>/max/test:mock_device_visible.mojo.test \
    --test_output=all --nocache_test_results
  ```

- The device-count control proves enumeration, not a kernel. Before you trust
  a kernel test, break the kernel once, for example with a wrong value or a
  removed bounds check, confirm that the test fails, and revert.
- Check every kernel result on the host. Don't rely on a device-side
  `debug_assert` or `abort()` to fail a test: a runtime that recompiles the
  module can drop the trap, and the launch then succeeds.
- A reduction small enough to fit in one warp or subgroup can pass with a
  barrier missing. Test with one warp writing shared memory before the
  barrier and a different warp in the same block reading it afterward, or
  check for the barrier in a codegen test.
- Once the driver opens a real runtime, use the runtime's library override
  ([load the runtime reproducibly](#load-the-runtime-reproducibly)) as the
  negative control. Set it to a path that doesn't exist and run the whole
  device suite uncached: every device test must fail. A test that still
  passes doesn't reach the device.
- Run the Mojo device tests, not only the C++ driver tests. Some runtime load
  failures appear only in a Mojo test process (see
  [loading the vendor library](driver-plugin.md#loading-the-vendor-library)).
- Tag C++ tests that reach the runtime the same way, and add `manual` to
  every test that needs a real runtime, so that CI's `//...` skips it; see
  [per-device Bazel configs](bazel-device-configs.md).

## Don't model on

The following table lists code that looks like a model for a new device but
isn't, and what to use instead.

| Avoid                                                          | Use instead                                                                             |
|----------------------------------------------------------------|-----------------------------------------------------------------------------------------|
| Legacy `DeviceContext` (`max/gpu/host/_legacy/`)               | The MAX driver's `DeviceContext` in `device_context_dispatch/`                          |
| `Target/lib/DriverPlugin/`, `Target/test/LegacyStubPlugin.cpp` | `Target/lib/CPU/`, then `Target/lib/CUDA/`                                              |
| `is_<vendor>_gpu()` branches in kernels                        | Hooks and `CompilationTarget` queries                                                   |
| `MaxPluginHooks.enqueue_function_fn`                           | A MAX hooks `enqueue` and `ArgPacker`; only the legacy path reads `enqueue_function_fn` |
