<!-- rumdl-disable-file MD060 -->

# Dragonfly: the MAX plugin for Qualcomm Cloud AI accelerators

This directory holds Dragonfly, the MAX plugin for Qualcomm Cloud AI
accelerators (QAIC). Before publication it was code-named Skye and lived at
`plugins/internal-skye`; `AGENTS.md` maps the old names to the new ones. The
plugin adds a QAIC device driver, a compiler plugin for Hexagon device code,
the `qaic_std` Mojo library, QAIC kernels and model architectures.

Everything here except `internal/` is source-available under the MAX License
(see `LICENSE`), unless a file's header says otherwise. `internal/` holds
Modular's private benchmarking, CI and release tooling. Nothing outside
`internal/` may depend on it.

## Licensing

Some files keep the license of their owner, and `packaging/NOTICE` lists them:

- `qaic_sdk/` holds the declarations reproduced from the Qualcomm Cloud AI SDK
  headers, and the code derived from them, as the standalone `qaic_sdk` Mojo
  package and C++ headers. They stay under Qualcomm's SDK license. Put only
  reproduced SDK material there, and never copy SDK declarations anywhere
  else.
- `qaic_plugin/mojo/qaic_std/_qhmath/` holds code derived from Qualcomm's
  QHLHub under the BSD-3-Clause-Clear license.

The Qualcomm Cloud AI SDK itself is not included. Get it from Qualcomm under
its own license terms.

## TL;DR: Quick Start

1. **Run Bazel Tests**:

   ```bash
   ./bazelw test --config=local-ai100 --local_test_jobs=1 \
     //plugins/dragonfly/qaic_plugin/test/...
   ```

   `--local_test_jobs=1` is required: the QAIC device is a shared resource and
   concurrent tests will fail with `Memory resource exhausted` or
   `Failed to allocate NSP resources`.

2. **Run Manually (Mojo)**:
   - setting up env vars

   ```bash
   export QAIC_LIB_PATH=/opt/qti-aic/dev/lib/x86_64/libQAic.so
   export LD_LIBRARY_PATH=/opt/qti-aic/dev/lib/x86_64
   export MODULAR_DRIVER_PLUGINS=$(pwd)/bazel-bin/plugins/dragonfly/libdragonfly_plugin.so
   export MODULAR_MOJO_MAX_MOJO_PLUGIN_PATHS=$(realpath bazel-bin/plugins/dragonfly/Mojo/libmojo-compiler-plugin.so)
   ```

   With a non-HAL `//:install`, standalone `mojo` uses the legacy runtime,
   so `MODULAR_DRIVER_PLUGINS` names `libdragonfly_plugin.so` by bare path.
   A Dragonfly-configured install instead uses the MAX driver and needs
   `qaic@<path-to-DragonflyPlugin.so>` and `CPU@<path-to-CPUPlugin.so>` entries
   separated by `;`; see [Architecture](#architecture).

   If `MODULAR_COMPILER_PLUGINS` is set to a non-empty value, the compiler
   uses it and ignores `MODULAR_MOJO_MAX_MOJO_PLUGIN_PATHS`. See
   [Registering the compiler plugin](#registering-the-compiler-plugin).

   - setting up the precompiled stdlib

   ```bash
   cd modular
   br install # install should run before mojo-std
   br mojo-std
   # QAIC support is the separate `qaic_std` package, which `mojo-std` does not
   # install. Build it, which also builds the `qaic_sdk` package it imports, and
   # add both output directories to the import path with `-I`.
   ./bazelw build //plugins/dragonfly/qaic_plugin/mojo/qaic_std
   ```

   - run the test

   ```bash
   br //Mojo/tools/mojo -- -I bazel-bin/plugins/dragonfly/qaic_plugin/mojo/qaic_std -I bazel-bin/plugins/dragonfly/qaic_sdk plugins/dragonfly/qaic_plugin/test/jit/test_qaic_vector_add.mojo
   ```

---

## Setup

### Prerequisites

- A machine with QAIC hardware (Qualcomm Cloud AI 100 or compatible)
- The QAIC SDK installed at `/opt/qti-aic/dev/`
- The Modular monorepo checked out — this directory is part of
  that checkout, not a separate repo to initialize

### Repo layout

This directory is a normal in-tree part of the monorepo, referenced by plain
`//plugins/dragonfly/...` Bazel labels. Its `BUILD.bazel` defines the
`has_dragonfly` constraint and the local `ai100-*` platforms, and
`bazel/common.MODULE.bazel` registers its toolchains.
Dragonfly builds against the standard `//max:max_mojo` package and has no arm
in the `mojo_aliases` `select()`s.

No manual `local.bazelrc` configuration is needed. `bazel/BUILD.bazel` and the
`dragonfly_*` macros set `QAIC_LIB_PATH` for mojo build actions, tests, and
pipelines, naming the QAIC driver library the runtime plugin loads. Leave it
unset to let the dynamic loader find `libQAic.so` on its search path; set it to
a full path to pin a specific driver build.

Platform configuration is handled by two configs in `bazel/dragonfly.bazelrc`,
which the monorepo `.bazelrc` imports:

- `--config=local-ai100` — sets `--platforms` and
  `--extra_execution_platforms` for local Dragonfly hardware
- `--config=local-ai200` — the same, generating code for AI200

### Environment setup

Every shell session needs these:

```bash
# Monorepo toolchain and aliases (bb, bt, br, mojo, etc.)
source utils/start-modular.sh

# Qualcomm SDK runtime libraries
export LD_LIBRARY_PATH=/opt/qti-aic/dev/lib/x86_64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
```

### QAIC runtime logging

Set `QAIC_LOG_LEVEL` to enable per-device QAIC runtime logs. Supported values
are `QL_DEBUG`, `QL_INFO`, `QL_WARN`, and `QL_ERROR`; level filtering is
inclusive, so `QL_INFO` also records warnings and errors.

When logging is enabled, logs are written to one file per device under
`./qaic-dumps` by default. Set `QAIC_DUMP_DIR` to choose another directory.
Setting `QAIC_DUMP_DIR` alone does not enable logging.

```bash
QAIC_LOG_LEVEL=QL_INFO \
  ./bazelw run --config=local-ai100 \
  //plugins/dragonfly/max/pipelines:dragonfly_pipelines -- generate \
  --model-path openai-community/gpt2 \
  --devices gpu:0
```

Use `QAIC_LOG_LEVEL=QL_DEBUG` to include command-buffer records. Each record
identifies the device, core, thread bitmap, kernel symbol, and argument
descriptors. If the log directory or file cannot be created, the runtime falls
back to stderr.

## Building

### Build only the plugins

```bash
./bazelw build //plugins/dragonfly/Target:DragonflyPlugin.so
./bazelw build //plugins/dragonfly:dragonfly_plugin
./bazelw build //plugins/dragonfly/Mojo:mojo-compiler-plugin
```

Produces the MAX driver plugin
`bazel-bin/plugins/dragonfly/Target/DragonflyPlugin.so`, the legacy-runtime
plugin `bazel-bin/plugins/dragonfly/libdragonfly_plugin.so`, and
`bazel-bin/plugins/dragonfly/Mojo/libmojo-compiler-plugin.so`.

## Compiling Mojo to a Hexagon object file

Since Mojo 1.0, Hexagon code generation lives only in the compiler plugin.
Without it, every Hexagon triple fails:

```text
mojo: error: target 'hexagon-unknown-elf' is not supported by this build
```

The message quotes the `--target-triple` value as given. It means that no
loaded plugin registered a Hexagon target, so check the plugin before the
spelling.

This procedure makes a relocatable Hexagon object. It needs no device and no
SDK, because object emission stays inside the monorepo's LLVM. Linking a
device shared object and running code on Hexagon are separate steps.

Tested at monorepo commit `fae4e72da58` (`mojo --version` reports
`Mojo 1.3.0.dev0`) on Linux x86-64. Build `mojo` and the plugin from the same
checkout with the same `--config`. A plugin from another revision can load and
then fail; see
[Hexagon build reports out of memory](#hexagon-build-reports-out-of-memory).

1. Install the compiler and build the plugin:

   ```bash
   ./bazelw run //:install
   ./bazelw build \
     //plugins/dragonfly/Mojo:mojo-compiler-plugin
   source utils/start-modular.sh
   ```

2. Register the plugin for this shell:

   ```bash
   export MODULAR_MOJO_MAX_MOJO_PLUGIN_PATHS=$(realpath \
     bazel-bin/plugins/dragonfly/Mojo/libmojo-compiler-plugin.so)
   ```

   If `MODULAR_COMPILER_PLUGINS` is set to a non-empty value, the compiler
   uses it and ignores this variable. See
   [Registering the compiler plugin](#registering-the-compiler-plugin) for a
   setup that needs no variable.

3. Check that the plugin loaded:

   ```bash
   mojo build --print-supported-targets | grep hexagon
   ```

   The output must include `hexagon - Hexagon`.

4. Save this example as `add_u8.mojo`. It adds two `uint8` buffers one
   128-byte HVX vector at a time:

   ```mojo
   comptime WIDTH = 128


   @export
   def add_u8(
       dst: MutPointer[UInt8, MutUntrackedOrigin],
       a: ImmPointer[UInt8, ImmUntrackedOrigin],
       b: ImmPointer[UInt8, ImmUntrackedOrigin],
       n: Int,
   ) abi(.c):
       for i in range(0, n, WIDTH):
           var x = a.unsafe_load[width=WIDTH](i)
           var y = b.unsafe_load[width=WIDTH](i)
           dst.unsafe_store(i, x + y)
   ```

5. Compile it:

   ```bash
   mojo build --target-triple=hexagon-unknown-elf \
     --target-cpu=hexagonv68 \
     --target-features=+hvxv68,+hvx-length128b \
     --emit=object add_u8.mojo -o add_u8.o
   ```

6. Verify the object with the SDK's Hexagon tools, from its
   `dev/hexagon_tools*/bin` directory:

   ```bash
   hexagon-llvm-readelf --file-header --arch-specific add_u8.o
   hexagon-llvm-objdump -d --mattr=+hvxv68,+hvx-length128b add_u8.o
   ```

   Expect a Hexagon machine type, `Flags: 0x68, V68`, the build attributes
   `arch` and `hvx_arch` both set to `68`, and HVX instructions such as
   `v0 = vmemu(r1++#0x1)` and `v0.b = vadd(v1.b,v0.b)`. Without the SDK, build
   the same tools from this checkout:

   ```bash
   ./bazelw build @llvm-project//llvm:llvm-readobj \
     @llvm-project//llvm:llvm-objdump
   LLVM_BIN=$(realpath bazel-bin/external/+llvm_configure+llvm-project/llvm)
   "$LLVM_BIN/llvm-readobj" --file-headers --arch-specific add_u8.o
   "$LLVM_BIN/llvm-objdump" -d --mattr=+hvxv68,+hvx-length128b add_u8.o
   ```

   `llvm-readobj` prints the machine and flags as `Machine: EM_HEXAGON (0xA4)`
   and `Flags [ (0x68)`. The lit test
   `Mojo/test/mojo-integration/hexagon_emit_object.mojo` checks the ELF header
   and build attributes.

### Registering the compiler plugin

The main plugin docs list the sources `mojo` reads compiler plugin paths from,
in order, and which one applies under Bazel and in a shell; see
[step 3 of the bring-up workflow](../docs/bring-up.md#step-3-compiler-plugin).
For Dragonfly:

- `//:install` copies the Dragonfly compiler plugin to the path that the
  generated `modular.cfg` names,
  `<repo>/.derived/build-bazel/bin/libmojo-compiler-plugin.so`, only under a
  Dragonfly platform config such as `--config=local-ai100`. After
  `./bazelw run --config=local-ai100 //:install`, `mojo` loads the plugin with
  no variable set. The installed tools link through `bazel-bin`, so keep
  building with the same `--config`, or rerun the install after you change it.
- Each `//:install` rewrites `.derived/modular.cfg`, so a hand edit of
  `mojo_plugin_paths` there lasts only until the next install.
- In `modular.cfg`, `;` and `#` start a comment, so the file can name only one
  plugin. To load another compiler plugin alongside this one, list both paths
  in `MODULAR_MOJO_MAX_MOJO_PLUGIN_PATHS`, separated by `;`.
- The Dragonfly test macros set `MODULAR_COMPILER_PLUGINS`, which overrides
  `mojo_plugin_paths` in any `modular.cfg`.

To find the active `modular.cfg`: `mojo` reads `$MODULAR_HOME/modular.cfg` if
`MODULAR_HOME` is set, otherwise `$MODULAR_DERIVED_PATH/modular.cfg` if that
is set, and searches no further in either case. `utils/start-modular.sh` sets
`MODULAR_DERIVED_PATH` to `<repo>/.derived`. With neither variable set, it
searches `~/.modular`, `${XDG_CONFIG_HOME:-~/.config}/modular`,
`/opt/modular`, and `/etc/modular`, in that order. To check a shell:

```bash
echo "MODULAR_HOME=${MODULAR_HOME:-unset} MODULAR_DERIVED_PATH=${MODULAR_DERIVED_PATH:-unset}"
grep -n '^mojo_plugin_paths' "$MODULAR_DERIVED_PATH/modular.cfg"
ls -lL "$(sed -n 's/^mojo_plugin_paths = //p' "$MODULAR_DERIVED_PATH/modular.cfg")"
```

## Running Mojo tests

The Mojo QAIC tests live in `qaic_plugin/test/`. Three subdirectories group the
tests by the host API they drive: `jit/` for the ones that reach the device only
through the JIT host API (`qaic_max.host.qaic`), `qccl/` for the QCCL
collectives and `qshmem/` for the qshmem bindings. They exercise the plugin's
JIT compilation, buffer management, and kernel execution on real hardware.

### Option A: Run with mojo directly (fast iteration)

This is significantly faster than going through Bazel, so use it to iterate.
A standalone run uses the prebuilt `std` and `max` packages, so it can pass
against source edits it never compiled. Confirm a result with Option B before
you report it; see the main plugin docs'
[troubleshooting](../docs/troubleshooting.md#symptoms) page.

Load the compiler plugin so device kernels use the Dragonfly backend and its
runtime-compatible LLD layout. After an `//:install` with no Dragonfly config,
as below, `mojo` runs on the legacy runtime, so it loads the legacy-runtime
plugin, `libdragonfly_plugin.so`.

```bash
# Build and install mojo, then build the legacy-runtime plugin and the
# compiler plugin (first time or after compiler or plugin changes)
./bazelw run //:install
./bazelw build //plugins/dragonfly:dragonfly_plugin \
  //plugins/dragonfly/Mojo:mojo-compiler-plugin

# Point the runtime and the compiler at the plugin .so files
export MODULAR_DRIVER_PLUGINS=$(realpath bazel-bin/plugins/dragonfly/libdragonfly_plugin.so)
export MODULAR_MOJO_MAX_MOJO_PLUGIN_PATHS=$(realpath bazel-bin/plugins/dragonfly/Mojo/libmojo-compiler-plugin.so)

# Run a single test
mojo plugins/dragonfly/qaic_plugin/test/jit/test_qaic_vector_add.mojo

# Run all QAIC tests
for t in plugins/dragonfly/qaic_plugin/test{,/jit}/test_qaic_*.mojo; do
  echo "=== $(basename $t) ==="
  mojo "$t"
done
```

### Option B: Run through Bazel (local)

```bash
# Run all QAIC mojo tests (must be serial — see note below)
./bazelw test --config=local-ai100 --local_test_jobs=1 \
  //plugins/dragonfly/qaic_plugin/test/...

# Run a specific test
./bazelw test --config=local-ai100 --local_test_jobs=1 \
  //plugins/dragonfly/qaic_plugin/test/jit:test_qaic_vector_add.mojo.test
```

### Expected results

| Test | Status |
|---|---|
| test_npu_multithread | PASS |
| test_qaic_buffer_mapping | PASS |
| test_qaic_command_buffer | PASS |
| test_qaic_compile | PASS |
| test_qaic_device_ptr_capture_unified_closure | PASS |
| test_qaic_elementwise | PASS |
| test_qaic_jit_workflow | PASS |
| test_qaic_map | PASS |
| test_qaic_matmul | PASS |
| test_qaic_matmul_optimized | PASS |
| test_qaic_matmul_profiling | PASS |
| test_qaic_print | PASS |
| test_qaic_reductions | PASS |
| test_qaic_scalar_arg | PASS |
| test_qaic_simple_unified_closure | PASS |
| test_qaic_smoke | PASS |
| test_qaic_stencil | PASS |
| test_qaic_thread_sync | PASS |
| test_qaic_tile | PASS |
| test_qaic_tile_tensor_pack | PASS |
| test_qaic_tt_hexagon_compile | PASS |
| test_qaic_two_scalar_captures_unified_closure | PASS |
| test_qaic_typesafe_matmul | PASS |
| test_qaic_unswitch | PASS |
| test_qaic_variadic_wrapper | PASS |
| test_qaic_vector_add | PASS |
| test_qaic_vector_scale | PASS |
| test_qaic_vectorize | PASS |
| test_qaic_vtcm_layout | PASS |
| test_qshim_context | PASS |
| test_qshim_log_example | PASS |
| test_qshim_multicast_alloc_repro | PASS |
| test_tile_tensor | PASS |

The QAIC device is a shared resource. Tests must run sequentially (one at a
time). Concurrent test execution will cause failures.

## Plugin unit test

```bash
./bazelw build //plugins/dragonfly:QAICContextTest
```

## Driver plugin conformance test

`DragonflyPluginTest` runs the shared `//Target:DriverPluginTests`
[conformance suite](../docs/driver-plugin.md#conformance-suite), plus the
Dragonfly-only cases, against the MAX driver plugin
`DragonflyPlugin.so`. It requires QAIC hardware:

```bash
./bazelw test --config=local-ai100 //plugins/dragonfly/Target:DragonflyPluginTest
```

## Architecture

The Dragonfly configs turn on the MAX driver, so the driver plugin is
`DragonflyPlugin.so`, built from `Target/lib/Dragonfly/`. The Dragonfly
toolchain lists it in `MODULAR_DRIVER_PLUGINS` as `qaic@<path>`, next to the CPU
plugin (`CPU@<path>`). It implements the driver plugin C API (`M_driver_*`
functions) for device discovery, memory allocation, and buffer management. For
the symbols the MAX driver's loader requires, see
[export every symbol](../docs/driver-plugin.md#before-m1-export-every-symbol)
in the main plugin docs.

The legacy-runtime plugin, `libdragonfly_plugin.so`
(`//plugins/dragonfly:dragonfly_plugin`), is used when the MAX driver is off,
for example by `mojo` after an `//:install` with no Dragonfly config. It loads
from a bare path in `MODULAR_DRIVER_PLUGINS`. Do not include it in a MAX-driver
plugin list. Its loader requires only the 9 symbols named in
`Target/lib/DriverPlugin/setup_driver_functions.inc`.

The legacy-runtime plugin also exports 53 `AsyncRT_DeviceContext_qaic_*`
symbols. The Mojo
side resolves these by `dlopen`ing this same `.so` itself:
`qaic_plugin/mojo/qaic_std/_qaic_dynload.mojo` reads
`MODULAR_DRIVER_PLUGINS` directly, and each call site names its symbol as a
string literal.

Device kernel linking lives in this plugin, in `createHexagonSharedObject()`
(`Mojo/lib/Compiler/ObjectCompiler.cpp`). It invokes the monorepo-configured
LLD with `-z max-page-size=4096 --no-rosegment
-z separate-loadable-segments -z norelro`. The host runtime accepts one
writable load segment and stages it after the executable file image. Disabling
RELRO keeps writable sections in that single segment. SDK toolchain discovery
still supplies the target runtime archives.

The plugin compiles against monorepo interface headers and LLVM/MLIR libraries
via canonical Bazel repo names. The legacy-runtime plugin is built with
`--unresolved-symbols=ignore-all` — base class symbols are left unresolved at
link time and resolved from the host process when loaded via `dlopen`. This
doesn't apply to the MAX driver plugin: a driver plugin `.so` must be
self-contained (see `plugins/docs/driver-plugin.md`).

The Qualcomm SDK (`/opt/qti-aic/dev/lib/x86_64/libQAic.so`) is loaded at
runtime via `dlopen`/`dlsym` inside `QAICDriver::get()` — there is no
link-time dependency on the SDK.

### Platform constraints

Test targets use
`target_compatible_with = ["//plugins/dragonfly:has_dragonfly"]` to declare
they require QAIC hardware. The `//plugins/dragonfly:has_dragonfly`
constraint is satisfied by:

- **Local execution**: `--config=local-ai100` sets the
  target platform to `//plugins/dragonfly:ai100-host-platform` (inherits from
  `@mojo_host_platform` with `has_dragonfly` added) and registers it as an
  execution platform. Compile actions run in the QAIC SDK image
  (`DRAGONFLY_CONTAINER_IMAGE` in `bazel/dragonfly_image.bzl`). Parenting
  `@mojo_host_platform` works only because Dragonfly hosts have no other
  accelerator. Don't copy it into a new plugin: parent `@platforms//host`, as
  `plugins/docs/bring-up.md` says.

## Troubleshooting

### `mojo: command not found`

Run from the monorepo root:

```bash
./bazelw run //:install
```

### `target '<triple>' is not supported by this build`

No loaded plugin registered the target, and
`mojo build --print-supported-targets` shows no `hexagon` line. Check these
causes in order:

- `MODULAR_COMPILER_PLUGINS` is set but doesn't include the Dragonfly plugin.
  The compiler then ignores `MODULAR_MOJO_MAX_MOJO_PLUGIN_PATHS` and
  `modular.cfg`. Add the plugin's path to the variable, or unset it.
- The configured path doesn't exist. After
  `./bazelw run //:install`, the generated config names
  `.derived/build-bazel/bin/libmojo-compiler-plugin.so`, but that file isn't
  there. The commands under
  [Registering the compiler plugin](#registering-the-compiler-plugin) show the
  path and whether it exists.
- The path names another library, such as the legacy-runtime driver plugin
  `libdragonfly_plugin.so`, which has no `M_KGEN_*` entry points.

Because `mojo` silently skips a plugin it can't load, check what the dynamic
loader did with each configured path, with the `LD_DEBUG` command in the main
plugin docs' [troubleshooting](../docs/troubleshooting.md#symptoms) page. In
its output, `undefined symbol: M_KGEN_getTargetBackend` marks a library that
isn't a compiler plugin. With the plugin loaded, a misspelled triple fails
differently, with `unknown target triple`.

### Hexagon build reports out of memory

```text
error: the Mojo compiler ran out of memory.
```

If a Hexagon build fails this way while `--print-supported-targets` lists
`hexagon`, the plugin loaded but doesn't match the `mojo` binary. In testing,
plugins built from revisions two weeks older than `mojo` loaded and then
failed this way. For the fix, see the main plugin docs'
[troubleshooting](../docs/troubleshooting.md#symptoms) page.

### `Symbols not found: [AsyncRT_DeviceContext_qaic_*]`

The `MODULAR_DRIVER_PLUGINS` environment variable is not set or points to a
stale `.so`. Only the legacy-runtime plugin exports these symbols. Rebuild it
and re-export:

```bash
./bazelw build //plugins/dragonfly:dragonfly_plugin
export MODULAR_DRIVER_PLUGINS=$(realpath bazel-bin/plugins/dragonfly/libdragonfly_plugin.so)
```

### `failed to mmap device executable`

Default LLD output can use 64 KiB load alignment, which the installed host
runtime truncates when calculating writable memory sizes. The compiler plugin
enforces 4 KiB load alignment, one writable load segment, and matching file
offsets and virtual addresses. Check that the updated compiler plugin is loaded:

```bash
./bazelw build //plugins/dragonfly/Mojo:mojo-compiler-plugin
export MODULAR_MOJO_MAX_MOJO_PLUGIN_PATHS=$(realpath \
  bazel-bin/plugins/dragonfly/Mojo/libmojo-compiler-plugin.so)
```

The SDK toolchain is discovered through `hexagon-link` from
`HEXAGON_TOOLS_PATH`, then `$PATH`, then a `dev/hexagon_tools*` directory below
`/opt/qti-aic`. This path supplies the runtime archive directory. Set
`HEXAGON_TOOLS_PATH` to a toolchain root (or its `bin/` directory) when the SDK
is installed elsewhere.

### Tests hang or timeout

The QAIC device is shared. If another process is using it, tests will block.
Check with:

```bash
ls /dev/accel/accel*
# If devices are busy, check for other processes
fuser /dev/accel/accel*
```

### qshmem calls fail with missing symbols or hang on device

The shipped SDK does not yet include qshmem support. An early-access qshmem
development bundle drops two vendor files into the standard SDK install
paths, in place of the stock versions:

- `/opt/qti-aic/dev/lib/x86_64/libQAic.so` -- host-side qshmem API support
- `/opt/qti-aic/jit/lib/hw/aic100/JITQShim.bin` -- device-side qshmem
  implementation (the stock version, if kept, is typically backed up
  alongside it as `JITQShim.bin.stock`)

Neither file is a repo dependency -- the Mojo bindings redeclare the qshmem
types/signatures themselves and resolve everything via `dlsym`, so no header
from the bundle is compiled against. This is a box-level setup step: confirm
both files are the qshmem-enabled versions before debugging further.

## Setting up code indexing

Run from the monorepo root, same as any other in-tree directory — this is no
longer a separate workspace, so there's no separate compile-commands step or
`--with-monorepo` flag to pass:

```bash
./bazel/generate-compile-commands.sh
```

This produces `compile_commands.json` at the monorepo root. clangd locates it
automatically by walking up from each source file's directory.

You may need to restart the language server in vscode
(cmd+shift+P, click "clangd: Restart language server")

## formatting code

Run from the monorepo root: `./bazelw run //:format`.

## Compile-only test coverage

To check that code still compiles for an accelerator, each of `qaic_plugin/test`
(and its `jit`, `qccl` and `qshmem` subdirectories), `max/kernels/test/qaic`,
and `examples/npu-kernels` has a `compile` `build_test` target that compiles
every Mojo file in the package without running it — `bazel test` passes iff
everything compiles, and `bazel build` just compiles them. They need the
dragonfly exec platform but touch no device. The target accelerator follows the
config: `--config=local-ai100` compiles for aic100 (hexagonv68),
`--config=local-ai200` for aic200 (hexagonv81):

```bash
# aic100 (hexagonv68):
./bazelw test --config=local-ai100 \
  //plugins/dragonfly/qaic_plugin/test:compile \
  //plugins/dragonfly/qaic_plugin/test/jit:compile \
  //plugins/dragonfly/qaic_plugin/test/qccl:compile \
  //plugins/dragonfly/qaic_plugin/test/qshmem:compile \
  //plugins/dragonfly/max/kernels/test/qaic:compile \
  //plugins/dragonfly/examples/npu-kernels:compile

# aic200 (hexagonv81):
./bazelw test --config=local-ai200 \
  //plugins/dragonfly/qaic_plugin/test:compile \
  //plugins/dragonfly/qaic_plugin/test/jit:compile \
  //plugins/dragonfly/qaic_plugin/test/qccl:compile \
  //plugins/dragonfly/qaic_plugin/test/qshmem:compile \
  //plugins/dragonfly/max/kernels/test/qaic:compile \
  //plugins/dragonfly/examples/npu-kernels:compile
```

Swap `test` for `build` to just compile the targets without the test wrapper.

Single-file variants are also available as `<file>.compile` (the underlying
`mojo_binary` targets, so use `bazel build`):

```bash
./bazelw build --config=local-ai200 \
  //plugins/dragonfly/qaic_plugin/test/jit:test_qaic_vector_add.mojo.compile
```
