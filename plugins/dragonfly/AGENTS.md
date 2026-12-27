<!-- rumdl-disable-file MD060 -->

# CLAUDE.md — Dragonfly plugin

> **Naming.** Dragonfly is the MAX plugin for Qualcomm Cloud AI accelerators
> (QAIC). Public files name the vendor, AI100 and AI200 directly, and no other
> accelerator generation. The plugin was code-named Skye before it was
> renamed for publication; see [Naming history](#naming-history).
>
> Dragonfly code for a model MAX already has goes into that stock model under
> `max/python/max/pipelines/architectures/`, gated on the Dragonfly device
> and marked with a `TODO(<issue>)` naming the issue that tracks it and the
> gap in shared code that keeps it. Keep everything else Dragonfly-specific
> in this directory. Outside it, the monorepo feeds the public OSS mirror, so
> call the plugin Dragonfly or QAIC and don't use the vendor name or the
> former code name there.
>

This is a subdirectory CLAUDE.md. The monorepo root `CLAUDE.md` already covers
general bazel/mojo/commit/OSS-block/formatting guidance. This file captures only
what is **specific to or different in** the dragonfly plugin. The
authoritative quick-start, build/test matrix, and troubleshooting live in
`README.md` — read it; this file points to it rather than duplicating it.

For rules that hold for every hardware plugin (driver and compiler plugin
loading, hardware tests, troubleshooting), read the main plugin docs in
`plugins/docs/`, starting at `plugins/docs/AGENTS.md`. This directory keeps only
what is true for Dragonfly.

Kernel work under `max/kernels/` follows the extra rules in
`max/kernels/AGENTS.md`.

## What this plugin is

A QAIC backend for MAX. This directory is a normal in-tree part of the monorepo
(not a submodule, and not a separate bzlmod module). Its `BUILD.bazel` defines
the `has_dragonfly` constraint and the local `ai100-*` platforms, and
`oss/modular/bazel/common.MODULE.bazel` registers
`//plugins/dragonfly/bazel/toolchain:all`. Dragonfly builds against the standard
`//max:max_mojo` package and has no arm in the `mojo_aliases` `select()`s.
Five pieces:

- **Driver plugin** — `DragonflyPlugin.so` (`//plugins/dragonfly/Target`,
  sources in `Target/lib/Dragonfly/`), the driver plugin for the MAX driver,
  which is Dragonfly's default. The Dragonfly toolchain loads it as
  `qaic@<path>` in `MODULAR_DRIVER_PLUGINS`, next to the CPU plugin
  (`CPU@<path>`).
- **Legacy-runtime driver plugin** — `libdragonfly_plugin.so`
  (`//plugins/dragonfly:dragonfly_plugin`), loaded from a bare path in
  `MODULAR_DRIVER_PLUGINS` when the MAX driver is off. Implements the legacy
  `M_driver_*` C API (device discovery, memory, buffers) and exports 53
  `AsyncRT_DeviceContext_qaic_*` symbols. The
  Mojo side resolves these by `dlopen`ing this same `.so` itself -
  `qaic_max/_qaic_dynload.mojo` reads `MODULAR_DRIVER_PLUGINS`
  directly and each call site names its symbol as a string literal. It is not
  the JIT resolving them from the host process.
- **KGEN compiler plugin** — `libmojo-compiler-plugin.so`, `dlopen`'d from
  the paths in `MODULAR_COMPILER_PLUGINS`. If that variable is unset or empty,
  the paths come from `[mojo-max] mojo_plugin_paths` in `modular.cfg` (env
  override `MODULAR_MOJO_MAX_MOJO_PLUGIN_PATHS`). See README "Registering the
  compiler plugin" and step 3 of `plugins/docs/bring-up.md`. Three
  `extern "C"` entry points, declared in
  `Mojo/include/Mojo/Compiler/Compiler.h`: `M_KGEN_getTargetBackend`,
  `M_KGEN_getTargetTraits`, `M_KGEN_getTargetLowering`, each optional, as for
  any compiler plugin. They return `HexagonBackend` (llc + the
  LLD-linked shared object), `HexagonTraits` (triple match, file extensions,
  `defaultCPU`), and `HexagonLowering` (the VTCM `pop.global_alloc` pattern
  plus the stack-attrs pass).
- **`qaic_max` library** — `qaic_plugin/mojo/qaic_max/*` (`target`, `sync`,
  `mapping`, `hmx`, `vtcm`, `profiling`, `qshmem_device`, `qshim`, `backend`
  (`QAICBackend`), `_qaic_target_info`, `_qaic_dynload`, `hvx_math`,
  `algorithm_backend`), a separate Mojo package that depends on `std`. Import it
  as `from qaic_max.target import ...`.
- **MAX kernel + pipeline overlays** — `max/kernels/src/qaic/*` (HMX/HVX
  kernels, `mo.*` op registrations). `max/pipelines/architectures/` carries
  `gpt2`; its e2e tests live under `max/tests/qaic/` (`test_gpt2.py` +
  `data/gpt2`).

Target: QAIC / Qualcomm Cloud AI 100 (AIC100) — 16 NSP (Hexagon DSP) cores, 5
threads/NSP (4 HVX + 1 HMX/DMA), 14 GB DDR; HVX vector extensions, HMX matrix
engine, VTCM scratch. fp16/bf16 oriented; fp32 only on CPU reference paths.

## Naming history

Until its publication, this plugin was code-named **Skye** and lived at
`plugins/internal-skye`. Commits, pull requests, branches and benchmark data
from before the rename use the old names. The rename covers the public tree;
`internal/`, CI configuration and infrastructure names still say Skye.

| Before | Now |
|---|---|
| `plugins/internal-skye` | `plugins/dragonfly` |
| `skye_*`, `Skye*`, `SKYE_*` | `dragonfly_*`, `Dragonfly*`, `DRAGONFLY_*` |
| `skye100`, `skye200` | `ai100`, `ai200` |
| `--config=local-skye100` | `--config=local-ai100` (an alias of the old config) |
| `M_driver_skye_*` | `M_driver_dragonfly_*` |
| `AsyncRT_skye_impl_*`, `<trace>.skyetrace.json` | `AsyncRT_qaic_impl_*`, `<trace>.qaictrace.json` |
| `max-skye-*` wheels, `+skye` version label | `max-dragonfly-*` wheels, `+dragonfly` version label |
| Moka target id `skye` | `qaic` |
| `examples/qualcomm-kernels` | `examples/npu-kernels` |

The trace converter still reads a `.skyetrace.json` sidecar and the old merged
marker, so traces captured before the rename keep working.

## Repo layout

Mirrors the monorepo, so `plugins/dragonfly/<path>` holds what `<path>`
does:

- `Mojo/` — Mojo-compiler plugin: Hexagon POP→LLVM lowering, LLD
  linking, stack-attrs pass, `DragonflyPasses.td`.
- `runtime/lib/QAICDriver/` — `QAICDriver`, the `dlopen`/`dlsym` wrapper over
  `libQAic.so`. A static library shared by both driver plugins below.
- `runtime/lib/qaic/` — legacy-runtime driver plugin (`dragonfly_plugin`):
  `M_driver_*` registration, `QAICDeviceContext`, `QAICMojoBindings.cpp`.
- `Target/lib/Dragonfly/` — the MAX driver's plugin, `DragonflyPlugin.so`
  (Dragonfly's default driver plugin).
- `qaic_plugin/` — `mojo/qaic_max` library + 50+ `test_qaic_*` /
  `test_qshim_*` host tests under `test/`, grouped by the host API they drive:
  `test/jit/` reaches the device only through the JIT host API, `test/qccl/`
  tests the QCCL collectives and `test/qshmem/` the qshmem bindings.
- `max/` — `kernels/src/qaic` (kernels + registrations), `kernels/test`,
  `kernels/benchmarks`, `pipelines/architectures` (`gpt2`), `tests/` (GPT-2
  e2e and op tests).
- `bazel/` — Dragonfly build macros (`mojo_dragonfly_binary.bzl`,
  `mojo_dragonfly_test.bzl`) and `dragonfly.bazelrc`, the local `--config`s.
- `examples/` — `npu-intro`, `npu-kernels` (HMX/HVX matmul, softmax) —
  learning kernels.
- `bazel/` also holds `qaic_device_wrapper.sh`, the device-claiming
  `--run_under` wrapper.
- `packaging/` — `NOTICE`; the `max-dragonfly-stdlib` and
  `max-dragonfly-plugins` wheels are built in `internal/packaging/`.
- `internal/` — private: benchmark tooling, CI, release machinery and agent
  runbooks. Not published.

## Build / test / run

All builds run from the **monorepo root**.

For anything that touches the device add
`--config=local-ai100` (or `local-ai200` for AI200 codegen). The device
config needs QAIC hardware and the SDK on this machine: check with
`command -v qaic-util` first, since `/dev/accel/*` can exist without a usable
toolchain.

```bash
DRAGONFLY_CFG=--config=local-ai100
```

```bash
# Build the plugin .so's: the MAX driver plugin, the legacy-runtime
# plugin, and the compiler plugin
./bazelw build //plugins/dragonfly/Target:DragonflyPlugin.so
./bazelw build //plugins/dragonfly:dragonfly_plugin
./bazelw build //plugins/dragonfly/Mojo:mojo-compiler-plugin

# Run all host Mojo tests — SERIAL (--local_test_jobs=1 is mandatory)
./bazelw test --config=local-ai100 --local_test_jobs=1 \
  //plugins/dragonfly/qaic_plugin/test/...
```

**Fast iteration: direct `mojo`.** Much faster than bazel, but the `mojo` binary
must load the compiler plugin so device
kernels use the runtime-compatible LLD layout. Then export the two
plugin paths and run the `.mojo` directly. See README "Option A" for the exact
env exports. Confirm the result with `./bazelw test`: the prebuilt `std` and
`max` packages shadow source edits in a standalone run
(`plugins/docs/AGENTS.md`).

- The QAIC Mojo code is the separate `qaic_max` package
  (`//plugins/dragonfly/qaic_plugin/mojo/qaic_max`), so when running `mojo`
  directly, build it and put its output directory on the import path (`-I`),
  together with that of the `qaic_sdk` package it imports
  (`bazel-bin/plugins/dragonfly/qaic_sdk`).
- `MODULAR_DRIVER_PLUGINS` → `libdragonfly_plugin.so` (after an `//:install`
  with no Dragonfly config; a Dragonfly-configured install needs `qaic@` and
  `CPU@` entries instead), `MODULAR_MOJO_MAX_MOJO_PLUGIN_PATHS` →
  `Mojo/libmojo-compiler-plugin.so`, both under `bazel-bin/plugins/dragonfly/`.
  If `MODULAR_COMPILER_PLUGINS` is set to a non-empty value, the compiler
  uses it and ignores `MODULAR_MOJO_MAX_MOJO_PLUGIN_PATHS`.

**Formatting** is the monorepo target, run from the monorepo root — it formats
this directory's files too, same as any other part of the tree. Use the root
`./bazelw run //:format` and `./bazelw run //:lint` commands.

**Hardware runs.** Read `internal/AGENTS.md` before running anything on QAIC
hardware, including serving a model. A device is a shared resource: a kernel
timeout can put it into an error state that fails other tests on it. Dragonfly
tests run under `bazel/qaic_device_wrapper.sh`, which claims devices with
`flock` and exports `QAIC_VISIBLE_DEVICES`. Set `QAIC_VISIBLE_DEVICES=N` to pin
a device yourself.

## Architecture notes worth knowing

- **The legacy-runtime plugin links with `-Wl,--unresolved-symbols=ignore-all`**
  and `linkshared=True` (a `cc_binary`, not `cc_library` — the latter emits
  `.so.a`). Base-class symbols (`Device`, `MemoryManager`, LLVM/MLIR) are
  compiled `-fvisibility=hidden` in the monorepo and resolve from the
  **host process** at `dlopen` time, not at link time. Libraries pulled into a
  plugin need `alwayslink=True` (`runtime_impl`, `kgen-compiler`). Entry points
  are exported via `copts=['-fvisibility=default']`. The MAX driver plugin
  `DragonflyPlugin.so` doesn't link with `ignore-all`: a driver plugin `.so`
  must be self-contained (`plugins/docs/driver-plugin.md`).
- **The QAIC SDK is never link-time.** `libQAic.so` is `dlopen`'d (RTLD_GLOBAL)
  and ~96 functions `dlsym`'d once in `allocAndInitDriver()`, cached behind
  `QAICDriver::get()` (the function list is
  `runtime/lib/QAICDriver/QAICDriver.inc`).
- **Device linking lives in this plugin.** `createHexagonSharedObject()`
  (`Mojo/lib/Compiler/ObjectCompiler.cpp`) invokes the monorepo-configured LLD
  with `-z max-page-size=4096 --no-rosegment
  -z separate-loadable-segments -z norelro`. Disabling RELRO avoids a second
  writable load segment, which the host loader rejects. The installed runtime
  narrows load alignment to 16 bits, so default LLD's
  64 KiB alignment produces an invalid writable size. The SDK toolchain is
  still discovered through `hexagon-link` to locate target runtime archives.
  `HEXAGON_TOOLS_PATH` selects a toolchain root (or `bin/`); discovery then
  falls back to `PATH` and `/opt/qti-aic/dev/hexagon_tools*`. `QAIC_LIB_PATH`
  names the runtime driver library, and the Bazel build environment sets it to
  the SDK's `libQAic.so`.
- **VTCM allocations are per-kernel.** Each entry point owns VTCM from offset 0;
  no sharing across kernels. The compile-time limit comes from the target
  description (`qaic_max/_qaic_target_info.mojo`).
- **JIT per-arg buffer-map descriptor constraint.** A QAIC JIT kernel can only
  deref a buffer that was passed as its **own** pointer argument — each arg gets
  a `QAicBufferDescriptor_t` (`runtime/lib/QAICDriver/QAICDriver.h`). You cannot
  smuggle a device address inside a struct and deref it on-device.
- **Dangling pointer arguments.** A launch treats a buffer argument from 1 to
  4095 as dangling and binds a placeholder (`isDanglingAddress` in
  `runtime/lib/QAICDriver/QAICHardware.h`, on both the HAL and the legacy
  backend), so pass `Pointer[T, ...].unsafe_dangling()` for
  a pointer the kernel never reads. Its address is the pointee's alignment, so
  a pointee aligned to 4096 or more gets an address past that range and the
  launch fails with `BAD_MEMORY`. Address 0 is always an error.
- **Immutable kernel arguments are read-only launch slots.** On the HAL
  backend, a typed kernel's immutable `Pointer` or `TileTensor` parameter packs
  as `BUFFER_READ_ONLY`, so a deferred device-to-host copy from that buffer can
  still be pending when the kernel runs. Never write through an immutable
  parameter (for example with `unsafe_mut_cast[True]`): the host can read the
  kernel's output instead of the old contents. Declare the parameter mutable.
  A buffer that a mutable argument also names is still flushed first.
- **Deferred buffer arguments are mapped by the kernel, not the launch.** A
  typed kernel parameter of `DeferredBuffer` type packs as a deferred-map
  descriptor: the launch maps none of the buffer, so it takes no room in a
  core's mapping budget, and the kernel maps the regions it needs through
  `DeferredBuffer.map` / `core_map` (see `qaic_max/mapping.mojo`). The
  argument always counts as written, so a pending device-to-host copy from
  the buffer lands before the launch. A `DeferredBuffer` must be its own
  typed kernel parameter: an untyped launch or a closure capture cannot
  carry the deferred-map descriptor. Kernels that take a paged KV cache this
  way follow `max/kernels/AGENTS.md`. A model opts its cache in with
  `maps_pages_on_demand` on its KV cache params, which exempts the pool from
  the device's largest-allocation cap, and runs the deferred-KV form of every
  op that touches the pool. On AI200 those ops take the pool as a
  `DMAPointer` instead (`dma_kv`, see `KVCacheArg` in
  `builtin_kernels/qaic/kv_cache/deferred.mojo`): the launch maps it as HSV39
  and the kernel reaches every block by DMA, so neither the mapping budget
  nor the NSP's 32-bit window bounds the pool.
- **`mo.*` op registration via overlays.** `@extensibility.register` in
  `max/kernels/src/qaic/*/registrations.mojo` maps `mo.matmul`,
  `mo.batch_matmul`, `mo.composite.reduce.layer_norm`,
  `attention.masked_flash_attention_gpu`, plus fused custom ops, onto
  hand-written HMX/HVX kernels. Functions carrying vector code are marked
  ``@__llvm_metadata(`llvm.hexagon_hvx`)``, which stops HVX instructions being
  hoisted out of them. Avoid it on kernel entries as the mark lets the compiler
  inline marked HVX callees, such as `to_crouton` and `from_crouton`, into a
  marked caller, which can hang the kernel.
