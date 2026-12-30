# Vulkan hardware plugin

A Modular hardware plugin that makes Vulkan compute devices usable from Mojo
and MAX through the MAX driver: a compiler plugin that lowers Mojo kernels to
Vulkan 1.3 compute SPIR-V through LLVM's in-tree SPIR-V backend, and a driver
plugin that implements the `M_driver_*` HAL (`SDK/include/HAL/`) on top of a
Vulkan compute queue.

The plugin targets vendor-neutral Vulkan compute rather than one GPU family.
Two target archs are defined for the initial bring-up:

| Arch | Device | Warp/subgroup | Config |
|---|---|---|---|
| `rdna` | Mesa RADV AMD devices (64-lane subgroups; includes the Steam Deck's VanGogh APU) | 64 | `--config=vulkan-rdna` |
| `lavapipe` | Mesa Lavapipe software Vulkan (CPU, CI/correctness) | 8 | `--config=vulkan-lavapipe` |

Arch names are global across target collections; neither contains `sm` or
starts with `mi`, which the CUDA and HIP normalizers claim.

## Status

This is an initial bring-up (prototype quality) shared for design review:

- **Compiler plugin** (`Mojo/lib/`): ports the Vulkan kernel ABI rewrite and
  LLVM SPIR-V backend policy from `adityaGoCT/modular`'s
  `adreno-spirv-target` prototype into the `M_KGEN_*` plugin entry points.
  It compiles complete Mojo kernels to SPIR-V with descriptor-bound storage
  buffers, a params buffer and dynamic workgroup specialization constants, and
  attaches the `mojo.vulkan.abi` launch description the driver reads.
- **Stdlib and MAX hooks** (`max/mojo/max/_plugin/vulkan/`): SPIR-V builtins
  for GPU ids, GLSL.std.450 unary math, `barrier`/`syncwarp`, warp shuffles,
  grid/block launch configuration and the `pop.spirv.max_work_group_size`
  metadata.
- **Driver plugin** (`Target/lib/VulkanDriver/`): Vulkan loader at run time,
  device classification, host-visible coherent buffers, batched command
  buffers, descriptor-set launches, timeline-semaphore events, wrap/unwrap
  ownership, and the core/current_context/memory_async HAL groups.

Locally verified before opening this draft: the driver plugin compiled with
Clang against Vulkan-Headers 1.4.349 and passed its local smoke, vector-add
(1000 elements plus guard tail), misaligned-view, and event tests on:

- Steam Deck, AMD Custom GPU 0405 (`RADV VANGOGH`, Mesa 26.2.8, Vulkan 1.4.354,
  64-lane subgroups);
- Mesa Lavapipe (`llvmpipe`, LLVM 22.1.8, Vulkan 1.4.354, 8-lane subgroups).

The test kernel fixture was assembled with `spirv-as` and validated with
`spirv-val --target-env vulkan1.3`. **Not yet verified** in that environment:
the full Bazel build of the compiler plugin and MAX overlay (no Bazel/JDK in
the bring-up environment), the shared HAL conformance suite, and end-to-end
MAX `DeviceContext` execution. Those are the first checks to run on a full
Modular checkout.

## The pieces

| Piece | Files | Status |
|---|---|---|
| Compiler plugin | `Mojo/lib/` (`M_KGEN_getTargetTraits`, `M_KGEN_getTargetLowering`, `M_KGEN_getTargetBackend`) | Ported from the prototype; needs a Bazel build check |
| Target and stdlib hooks | `max/mojo/max/_plugin/vulkan/targets.mojo`, `std_plugin.mojo` | Two targets (`rdna`, `lavapipe`); SPIR-V builtins and GLSL.std.450 math |
| MAX hooks | `max/mojo/max/_plugin/vulkan/__init__.mojo` | Per-arch `warp_size`, `barrier_fn`, `syncwarp_fn`, `shuffle_idx_fn`, grid/block `enqueue` |
| Driver plugin | `Target/lib/VulkanDriver/` | Core + `current_context` + `memory_async`; executes the `mojo.vulkan.abi` ABI |
| Docs | `docs/compiler-plugin.md`, `docs/driver-plugin.md` | Compiler ABI/environment and driver/runtime contracts |

## Build and test

Use one config at a time; each sets the platform, copts toolchain and
`MODULAR_DRIVER_PLUGINS`, and turns on the HAL `DeviceContext`.

```bash
# Software Vulkan, no GPU required:
./bazelw test --config=vulkan-lavapipe //plugins/vulkan/... \
  --test_output=all --curses=no --noshow_progress
# Steam Deck / RADV / any RADV device:
./bazelw test --config=vulkan-rdna //plugins/vulkan/... \
  --test_output=all --curses=no --noshow_progress
```

The device tests are tagged `manual`, `local`, `no-remote` and `no-sandbox`,
so name them or run the `device_tests` suites:

```bash
./bazelw test --config=vulkan-lavapipe \
  //plugins/vulkan/Target:VulkanDriverPluginTest \
  //plugins/vulkan/Target:VulkanDriverConformanceTest \
  --test_output=all --nocache_test_results
```

To select a specific ICD when both RADV and Lavapipe are installed on the
host, set `VK_ICD_FILENAMES` in the shell (the `vulkan-runtime` config
forwards it) or pass `--test_env=VK_ICD_FILENAMES=<icd.json>`. A device filter
from the platform (`rdna` or `lavapipe`) is compiled into the driver, so a
build targeting one arch exposes 0 devices on the other.

The driver executor's environment variables are documented in
[docs/driver-plugin.md](docs/driver-plugin.md#environment).

## Layout

```text
BUILD.bazel                 constraints, HAL setting, rdna/lavapipe platforms
bazel/toolchain/            mojo toolchain + per-arch copts toolchains
bazel/vulkan.bazelrc        --config=vulkan-rdna / vulkan-lavapipe / vulkan-runtime
Mojo/                       compiler plugin (traits, lowering, backend, kernel ABI)
max/mojo/max/_plugin/       Mojo overlay: targets, stdlib hooks, MAX hooks
max/mojo/max_hal/           max package built from the overlay
max/test/                   Mojo-level tests (to be added/run on a full build)
Target/                     driver plugin, executor, tests and SPIR-V fixture
docs/                       compiler ABI and driver/runtime documentation
```
