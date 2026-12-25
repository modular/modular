<!-- rumdl-disable-file MD060 -->

# OpenCL plugin

A Modular hardware plugin that makes OpenCL devices usable from Mojo and MAX
through the MAX driver: its driver plugin implements the driver's vendor API,
the `M_driver_*` C interface in `SDK/include/HAL/`. It started as a copy of the
template in `plugins/example/` and drives four devices: the Intel Arc B580 and
Intel UHD Graphics 630 GPUs through the Intel OpenCL runtime on Linux, the host
CPU through the Intel oneAPI OpenCL CPU runtime on Linux, and the PoCL CPU
device on macOS. The concepts live in the main plugin docs, starting at
[`plugins/docs/overview.md`](../docs/overview.md), which also cover the bring-up
workflow and the driver contract;
[`max/mojo/max/_plugin/README.md`][plugin-readme] is the code-level reference
for the hook and plugin APIs. Start at the
[OpenCL bring-up doc](docs/bring-up.md) for what differs from the bring-up
workflow in the main plugin docs, or at [AGENTS.md](AGENTS.md) if you are an
agent.

Bundle packaging and `max.sys` are not available yet, so each piece is
registered separately.

Paths in these docs are relative to `plugins/opencl/` unless they start
at the monorepo root.

[plugin-readme]: ../../max/mojo/max/_plugin/README.md

## Names

The following table lists every name a build or the runtime matches on.

| What | Value |
|---|---|
| Plugin directory | `plugins/opencl` |
| Type prefix | `OpenCL` (`OpenCLDriver`, `OpenCLPlugin`) |
| API name | `opencl` |
| Std and MAX plugin name | `opencl` |
| Arch, Intel Arc B580 | `bmg-g21`, with the aliases `b580` and `arc-b580` |
| Arch, Intel UHD Graphics 630 | `cfl`, with the alias `uhd630` |
| Arch, Intel CPU | `intel-cpu`, no aliases |
| Arch, PoCL CPU device | `pocl-cpu`, no aliases |
| `<api>:<arch>` | `opencl:bmg-g21`, `opencl:cfl`, `opencl:intel-cpu`, `opencl:pocl-cpu` |
| Plugin constraint | `//plugins/opencl:opencl_accelerator` |
| Device constraint | setting `opencl_device`, values `bmg_g21`, `cfl`, `intel_cpu` and `pocl_cpu` |
| Platforms | `//plugins/opencl:b580-platform`, `:uhd630-platform`, `:intel-cpu-platform`, `:pocl-platform` |
| Configs | `opencl-b580`, `opencl-uhd630`, `opencl-intel-cpu`, `opencl-pocl`, and `opencl-runtime` for the C++ tests |

## The pieces

The following table lists each piece, its files and its status.

| Piece | Files | Status |
|---|---|---|
| Codegen backend | `Mojo/lib/` | Traits, lowering and backend; SPIR-V through LLVM, plus an address-space pass |
| Target + stdlib hooks | `max/mojo/max/_plugin/opencl/targets.mojo`, `std_plugin.mojo` | Four targets with `GPUInfo` from device queries; `device_kind` is `gpu` |
| MAX hooks | `max/mojo/max/_plugin/opencl/__init__.mojo` | `warp_size` per target (32 for `bmg-g21` and `cfl`, 16 for `intel-cpu`, 1 for `pocl-cpu`); `barrier_fn` |
| Layout hooks (optional, part of MAX hooks) | None | Not shipped |
| Driver hooks | `max/mojo/max/_plugin/opencl/__init__.mojo` | `ExecutionConfigType` and `enqueue`; the rest use the `MaxPluginHooks` defaults |
| Driver plugin | `Target/lib/OpenCLDriver/` | M1 to M4 implemented; exposes only the device the build targets |

The std and MAX hooks ride in each target's `opaque_plugin` payload, the driver
hooks in the MAX hooks, and the two libraries load at run time. The
[OpenCL driver plugin doc](docs/driver-plugin.md) has the status of every driver
symbol, the [SPIR-V doc](docs/spirv.md) describes how a kernel gets from Mojo to
the device, and the [sub-groups doc](docs/subgroups.md) describes how a Mojo
`SIMD` maps to an OpenCL sub-group.

## The runtime stack

MAX reaches the device through the MAX driver, by the layers that
[how a kernel call reaches your driver plugin](../docs/driver-plugin.md#how-a-kernel-call-reaches-your-driver-plugin)
shows. Here the driver plugin is `Target/lib/OpenCLDriver/`
(`OpenCLDriverPlugin`), and the vendor runtime below it is the Intel ICD loader
(`libOpenCL.so.1`) or PoCL (`libOpenCL.dylib`).

The driver links no OpenCL library: it opens the runtime at run time, from
`MODULAR_OPENCL_LIBRARY` or the default names, and its device memory is Intel
unified shared memory (USM). The
[OpenCL driver plugin doc](docs/driver-plugin.md#loading-the-opencl-runtime)
gives the search order and the reasons.

## Milestones

The following table lists each milestone's check and the result recorded on
each device. Every run named its targets and used `--nocache_test_results`.
The rows were recorded when each milestone closed, before the plugin moved
onto main's plugin layout; the conformance row was re-run on the PoCL device
against main's suite, which added the optional completion-flag cases. The M3
contract row is historical: the same test has 100 cases since M4b.

| Milestone | Check | PoCL CPU device (macOS) | Intel Arc B580 (Linux) |
|---|---|---|---|
| M1 enumeration | `max/test:opencl_device_visible.mojo.test` | Pass: `Total available devices: 1`, `arch: pocl-cpu` | Pass: `Total available devices: 1`, `arch: bmg-g21` |
| M2 context and queue | `max/test:opencl_empty_context.mojo.test` | Pass: `total: 47244640256`, `free: 47244640256` | Pass: `total: 12168933376`, `free: 12168933376` |
| M3 conformance | `Target:OpenCLDriverConformanceTest` | 64 run, 43 passed, 21 skipped, 0 failed | 64 run, 43 passed, 21 skipped, 0 failed |
| M3 driver contract | `Target:OpenCLDriverPluginTest` at M3 | 82 tests from 9 suites, 82 passed, 0 skipped | 82 tests from 9 suites, 82 passed, 0 skipped |
| M4a Mojo to SPIR-V | `max/test:test_opencl_spirv_codegen.mojo.test` | 6 kernels pass; the first 5 `.spv` pass `spirv-val` | 6 kernels pass; the first 5 `.spv` match macOS |
| M4b driver launch | `Target:OpenCLDriverPluginTest` | 100 passed, 0 skipped | 100 passed, 0 skipped |
| M4 Mojo kernels | The four kernel tests below | 4 pass; mutations fail them | 4 pass; mutations fail them |

The 21 conformance skips are the capability skips of a single-device backend
that exports no host functions, peer access, completion flags or trace capture.
The status table records the earlier 64-test suite. The suite on main has 72
tests; by reading it, not by a run, this plugin should skip the same 21. The CPU
driver plugin (`Target/lib/CPU/` at the monorepo root) skips the same 21 on
main. Any other skip, or any failure, is a regression. The
[conformance section in the OpenCL driver plugin doc](docs/driver-plugin.md#conformance)
lists them by name.

The M4 rows come from the gate runs recorded on both hosts:

- M4a: the codegen test compiled 5 kernels when the compiler plugin landed
  (vector add, block sum, constant table, escaping local, failing assert), and
  6 after a struct-argument kernel was added. `spirv-val --target-env spv1.4`
  accepted the 5 earlier modules, and their sha256 matched on both hosts.
- M4b: the driver contract test grew from 82 to 100 cases with the bundle,
  function and launch cases. The conformance result is unchanged.
- M4 Mojo kernels: `opencl_vector_add`, `opencl_block_reduce`,
  `opencl_kernel_args` and `opencl_struct_args` run through `DeviceContext` and
  check every output element or slot. A deliberate bug fails each one: a wrong
  element, a removed bounds check, a wrong block sum, swapped scalar slots, and
  swapped struct members. The B580 mutation runs were logged; the macOS ones
  were reported by the runs that made them, without a log. Removing a barrier
  from the reduction does not fail it on the B580; the
  [known issues section in the SPIR-V doc](docs/spirv.md#known-issues) lists
  this and the other observed limits.

M4 on macOS needs a PoCL built with SPIR-V input; see
[Building PoCL for macOS](#building-pocl-for-macos).

The Intel CPU device (`intel-cpu`) was added after M4, so the table has no
column for it. It passes the same gates, including the conformance suite and the
negative control, except `opencl_struct_args` and the two struct-argument cases
in `OpenCLDriverPluginTest`, which it skips because the device cannot run them
yet (see the
[known issues section in the SPIR-V doc](docs/spirv.md#known-issues)).

The Intel UHD Graphics 630 (`cfl`) was also added after M4. It passes the
plugin's Mojo tests except `opencl_subgroup_vector_add`, which only accepts the
B580, and it passes `OpenCLDriverPluginTest` and the negative control. The
conformance suite has one failure, `queue_wait_for_events_null_events`: the
driver returns `INVALID_ARG` for a null event list where the suite expects
`BAD_EVENT`. These runs used a plugin built by hand against a nightly, not the
Bazel commands below.

To check the M4a modules on a host:

1. Run the codegen test with the host's config. It writes each kernel's module
   to `$TEST_UNDECLARED_OUTPUTS_DIR/<kernel>.spv`:

   ```bash
   ./bazelw test --config=opencl-<dev> //plugins/opencl/max/test:test_opencl_spirv_codegen.mojo.test --test_output=all --nocache_test_results
   ```

2. Find the outputs. `bazel-testlogs` follows the last configuration built, so
   ask for the config's tree:

   ```bash
   OUT=$(./bazelw info bazel-testlogs --config=opencl-<dev>)/plugins/opencl/max/test/test_opencl_spirv_codegen.mojo.test/test.outputs
   ```

3. Validate each module:

   ```bash
   for f in "$OUT"/*.spv; do spirv-val --target-env spv1.4 "$f" || echo "FAIL $f"; done
   ```

4. Compare the hashes with the other host's. The modules do not depend on
   the host or the arch, so they must match:

   ```bash
   shasum -a 256 "$OUT"/*.spv
   ```

## Build and test

Commands run from the monorepo root. The device tests need the host's OpenCL
runtime, so they are tagged `local`, `no-remote` and `no-sandbox` and run only
where you start them. They are also `manual`, so `//plugins/opencl/...`
leaves them out: name them, or run the `device_tests` suites.

On macOS, name the PoCL library with `MODULAR_OPENCL_LIBRARY`, an absolute file
path. The `opencl-runtime` config, which every `opencl-<dev>` config includes
for tests, forwards the variable:

```bash
MODULAR_OPENCL_LIBRARY=<pocl-install>/lib/libOpenCL.dylib ./bazelw test \
  --config=opencl-runtime //plugins/opencl/Target:OpenCLDriverPluginTest \
  --test_output=all --nocache_test_results
```

To pin the path for every run instead, put this line in `local.bazelrc`. It
must name the config; rule 6 of
[per-device Bazel configs](../docs/bazel-device-configs.md#rules) says why.

```text
test:opencl-runtime --test_env=MODULAR_OPENCL_LIBRARY=<pocl-install>/lib/libOpenCL.dylib
```

On Linux, leave the variable unset: the driver finds the system installable
client driver (ICD) loader, `libOpenCL.so.1`, which finds both Intel runtimes.

The checks, in milestone order. For the Mojo tests, use `--config=opencl-pocl`
on macOS, `--config=opencl-b580` for the B580, `--config=opencl-uhd630` for the
UHD 630, and `--config=opencl-intel-cpu` for the host CPU through the Intel
runtime. On a host with more than one runtime, run the C++ tests with the
device's config too; see [Device selection](#device-selection).

```bash
# On macOS, put MODULAR_OPENCL_LIBRARY=<pocl-install>/lib/libOpenCL.dylib in
# front of each command, or pin it in local.bazelrc as shown above.
# On Linux, leave it unset.

# Driver contract tests (M1 to M3) and the shared conformance suite (M3).
./bazelw test --config=opencl-runtime //plugins/opencl/Target:OpenCLDriverPluginTest --test_output=all --nocache_test_results
./bazelw test --config=opencl-runtime //plugins/opencl/Target:OpenCLDriverConformanceTest --test_output=all --nocache_test_results

# Target and hook selection.
./bazelw build --config=opencl-pocl //plugins/opencl/... --curses=no --noshow_progress
./bazelw test --config=opencl-pocl //plugins/opencl/max/test:test_opencl_plugin.mojo.test //plugins/opencl/max/test:test_opencl_max_plugin.mojo.test --test_output=all --nocache_test_results

# M1 and M2 through the HAL DeviceContext.
./bazelw test --config=opencl-pocl //plugins/opencl/max/test:opencl_device_visible.mojo.test --test_output=all --nocache_test_results
./bazelw test --config=opencl-pocl //plugins/opencl/max/test:opencl_empty_context.mojo.test --test_output=all --nocache_test_results

# Device selection: one device, the one the build targets. Run it under each
# config on a host with both Intel runtimes.
./bazelw test --config=opencl-b580 //plugins/opencl/max/test:opencl_device_selection.mojo.test --test_output=all --nocache_test_results
./bazelw test --config=opencl-intel-cpu //plugins/opencl/max/test:opencl_device_selection.mojo.test --test_output=all --nocache_test_results

# M4a: the address-space pass's lit tests, then Mojo to SPIR-V.
./bazelw test //plugins/opencl/Mojo/... --nocache_test_results
./bazelw test --config=opencl-pocl //plugins/opencl/max/test:test_opencl_spirv_codegen.mojo.test --test_output=all --nocache_test_results

# M4b: the SPIR-V parameter parser (no runtime) and the driver's launch cases,
# which are in OpenCLDriverPluginTest above.
./bazelw test //plugins/opencl/Target:SpirvReflectTest --test_output=all --nocache_test_results

# M4: Mojo kernels through the HAL DeviceContext.
MODULAR_OPENCL_LIBRARY=<pocl-install>/lib/libOpenCL.dylib ./bazelw test --config=opencl-pocl //plugins/opencl/max/test:opencl_vector_add.mojo.test //plugins/opencl/max/test:opencl_block_reduce.mojo.test //plugins/opencl/max/test:opencl_kernel_args.mojo.test //plugins/opencl/max/test:opencl_struct_args.mojo.test --test_output=all --nocache_test_results
./bazelw test --config=opencl-b580 //plugins/opencl/max/test:opencl_vector_add.mojo.test //plugins/opencl/max/test:opencl_block_reduce.mojo.test //plugins/opencl/max/test:opencl_kernel_args.mojo.test //plugins/opencl/max/test:opencl_struct_args.mojo.test --test_output=all --nocache_test_results
# opencl_struct_args is incompatible with the Intel CPU (docs/spirv.md).
./bazelw test --config=opencl-intel-cpu //plugins/opencl/max/test:opencl_vector_add.mojo.test //plugins/opencl/max/test:opencl_block_reduce.mojo.test //plugins/opencl/max/test:opencl_kernel_args.mojo.test --test_output=all --nocache_test_results

# Launch shapes: 1D, 2D and 3D grids and blocks, checked on the host.
./bazelw test --config=opencl-<dev> //plugins/opencl/max/test:opencl_launch_shapes.mojo.test --test_output=all --nocache_test_results

# Every test, on one device: the wildcard plus the manual device tests.
./bazelw test --config=opencl-<dev> //plugins/opencl/... //plugins/opencl/Target:device_tests //plugins/opencl/max/test:device_tests --curses=no --noshow_progress --nocache_test_results

# Without a config: what CI runs, including DeviceFilterTest.
./bazelw test //plugins/opencl/... --curses=no --noshow_progress --nocache_test_results
```

Without a config the Mojo tests are incompatible and skipped, and the
conformance suite is `manual`. CI runs only that set, so run the device checks
locally on each device before you push a change, and record the results in the
PR.

Run the Mojo device tests too, not only the C++ suites; see
[hardware tests in the bring-up workflow](../docs/bring-up.md#hardware-tests).
PoCL needs `STATIC_LLVM=ON` for them (see
[Building PoCL for macOS](#building-pocl-for-macos)). The Intel CPU runtime
doesn't.

### Device selection

A host can carry runtimes for more than one device this plugin names: the B580
host with the Intel CPU runtime installed reports both the B580 and the host
CPU, the B580 first. A build compiles kernels for one device, so the driver
exposes only the device whose arch the build's platform names. A build with no
device platform, such as CI's or the C++ tests under `--config=opencl-runtime`
alone, exposes every device the driver can name, so on such a host, test one
device with its own config. The
[OpenCL driver plugin doc](docs/driver-plugin.md#compile-time-device-filter)
describes the filter.

`Target:DeviceFilterTest` checks the filter on fake devices, with no runtime,
and runs in CI. `max/test:opencl_device_selection.mojo.test` checks it on the
device: run it under `--config=opencl-b580`, `--config=opencl-uhd630` and
`--config=opencl-intel-cpu`, and each run must see one device whose arch is the
build's.

### Negative control

This is a one-test version of the runtime-override control in the
[bring-up workflow's hardware tests section](../docs/bring-up.md#hardware-tests).
It checks that the loader fails closed: with a runtime path that cannot open,
the device test must fail. Run it for each device:

1. Run the device test with a library path that cannot open. Use
   `--config=opencl-pocl` on macOS, and `--config=opencl-b580`,
   `--config=opencl-uhd630` and `--config=opencl-intel-cpu` on Linux:

   ```bash
   ./bazelw test --config=opencl-<dev> //plugins/opencl/max/test:opencl_device_visible.mojo.test --test_env=MODULAR_OPENCL_LIBRARY=/nonexistent --nocache_test_results --test_output=all
   ```

2. Check that it fails with `1 test FAILED`. The driver prints
   `OpenCLDriverPlugin: warning: cannot open MODULAR_OPENCL_LIBRARY=/nonexistent`,
   the test prints `Total available devices: 0`, and it raises
   `no OpenCL device visible`.
3. If it passes, the device runs above proved nothing. On Linux, where a
   system ICD exists, it fails only because the loader stops after a named
   path fails.

## Installing the Intel CPU runtime on Ubuntu

The `intel-cpu` device is the host CPU, driven by the Intel oneAPI OpenCL CPU
runtime from Intel's oneAPI APT repository. The runs above used
`intel-oneapi-runtime-opencl` 2026.2.0. It needs no GPU, and it installs
beside the B580's runtime.

1. Add Intel's signing key and the oneAPI repository:

   ```bash
   wget -O- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
     | gpg --dearmor | sudo tee /usr/share/keyrings/oneapi-archive-keyring.gpg > /dev/null
   echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
     | sudo tee /etc/apt/sources.list.d/oneAPI.list
   ```

2. Install the runtime, and the ICD loader if the host has none:

   ```bash
   sudo apt update
   sudo apt install intel-oneapi-runtime-opencl ocl-icd-libopencl1
   ```

3. Check the ICD entry. `/etc/OpenCL/vendors/intel64.icd` must name
   `/opt/intel/oneapi/redist/lib/libintelocl.so`, and `clinfo` must list the
   platform `Intel(R) OpenCL` with a device of type CPU.
4. Leave `MODULAR_OPENCL_LIBRARY` unset, and run the checks in
   [Build and test](#build-and-test) with `--config=opencl-intel-cpu`.

The device's readings are in the
[OpenCL driver plugin doc](docs/driver-plugin.md#device-readings).

## Building PoCL for macOS

macOS has no ICD loader, so PoCL is built to be `libOpenCL` itself, and M4
needs a build that accepts SPIR-V. The recipe used PoCL at
`aaaa2d67b4f3cfe7b7d55a4984d5adb168d72d1a`, Homebrew `llvm@21`, and the
Khronos LLVM/SPIR-V translator at `v21.1.8`, whose major version matches
PoCL's LLVM. `<translator-src>`, `<translator-install>`, `<pocl-src>`,
`<pocl-build>` and `<pocl-install>` are directories of your choice. PoCL's
own documentation lists its other dependencies.

1. Build the translator:

   ```bash
   brew install llvm@21 cmake ninja
   git clone --branch v21.1.8 https://github.com/KhronosGroup/SPIRV-LLVM-Translator <translator-src>
   cmake -S <translator-src> -B <translator-src>/build -G Ninja \
     -DCMAKE_BUILD_TYPE=Release \
     -DLLVM_DIR=/opt/homebrew/opt/llvm@21/lib/cmake/llvm \
     -DCMAKE_INSTALL_PREFIX=<translator-install>
   ninja -C <translator-src>/build install
   ```

2. Build PoCL against it:

   ```bash
   git clone https://github.com/pocl/pocl <pocl-src>
   git -C <pocl-src> checkout aaaa2d67b4f3cfe7b7d55a4984d5adb168d72d1a
   cmake -S <pocl-src> -B <pocl-build> -G Ninja \
     -DCMAKE_BUILD_TYPE=Release \
     -DWITH_LLVM_CONFIG=/opt/homebrew/opt/llvm@21/bin/llvm-config \
     -DENABLE_ICD=0 -DSTATIC_LLVM=ON -DENABLE_SPIRV=ON \
     -DHOST_LLVM_SPIRV=<translator-install>/bin/llvm-spirv \
     -DCMAKE_IGNORE_PATH=/opt/homebrew/lib \
     -DCMAKE_EXE_LINKER_FLAGS=-L/opt/homebrew/lib \
     -DCMAKE_SHARED_LINKER_FLAGS=-L/opt/homebrew/lib \
     -DCMAKE_INSTALL_PREFIX=<pocl-install>
   ninja -C <pocl-build> install
   ```

3. Check the result: `otool -L <pocl-install>/lib/libOpenCL.dylib` must
   list no `libLLVM`, and the `OpenCLDriverKernelTest` cases in
   `Target:OpenCLDriverPluginTest` must pass: they load SPIR-V through
   `clCreateProgramWithIL`.
4. Point `MODULAR_OPENCL_LIBRARY` at `<pocl-install>/lib/libOpenCL.dylib`.

The cmake options that matter:

- `ENABLE_SPIRV=ON` with `HOST_LLVM_SPIRV` gives PoCL SPIR-V input. Without
  it, `CL_DEVICE_IL_VERSION` is empty and `clCreateProgramWithIL` fails with
  `CL_INVALID_OPERATION` (-59).
- `ENABLE_ICD=0` makes PoCL itself `libOpenCL`.
- `STATIC_LLVM=ON` is required: one process holds one LLVM. A Mojo test
  process loads the repository's `@rpath/libLLVM.dylib`, and a PoCL linked
  against Homebrew's shared LLVM then resolves the repository's copy and fails
  to open with `Symbol not found: __Z18getPollyPluginInfov`.
- `CMAKE_IGNORE_PATH` keeps Homebrew's shared `lld` out of the link; the `-L`
  flags let `zstd` resolve.

To check a specific library, run `Target:OpenCLDriverPluginTest` with
`MODULAR_OPENCL_LIBRARY=<lib>` under `--config=opencl-runtime
--test_output=all`. When the library does not open, the driver prints
`OpenCLDriverPlugin: warning: cannot open MODULAR_OPENCL_LIBRARY=...`,
enumerates no devices, and the device cases skip, so a pass alone proves
nothing.

## Layout

```text
AGENTS.md, CLAUDE.md          agent entry point (CLAUDE.md symlinks to it)
CHANGES.md                    every edit outside this directory, and why
BUILD.bazel                   constraints, hal_enabled_setting, four platforms
docs/                         bring-up, driver plugin, SPIR-V, template gaps
bazel/toolchain/BUILD.bazel   mojo toolchain and four copts toolchains
Mojo/                         compiler plugin, address-space pass, lit tests
Target/lib/OpenCLDriver/      driver plugin: loader, filter, USM, SPIR-V, M_driver_*
Target/test/                  contract, parser, filter tests, SPIR-V fixtures
max/mojo/max/, max_hal/       Mojo overlay layers, and the max that max_mojo selects
max/test/                     Mojo tests: hooks, M1, M2, selection, codegen, kernels
utils/                        empty placeholder from the template
```

Outside this directory the plugin touches the module files, the two
`.bazelrc` files that import `bazel/opencl.bazelrc`, and
`.github/CODEOWNERS`; [CHANGES.md](CHANGES.md) lists each edit. The LLVM
configuration it relies on, in `oss/modular/bazel/public-patches/`, is already
on main.

## Don't model on

The
["Don't model on" table in the bring-up workflow](../docs/bring-up.md#dont-model-on)
applies. This plugin adds one row: don't cast a `cl_mem` into the `address`
property; use Intel USM pointers, as `M_driver_memory.cpp` does.
