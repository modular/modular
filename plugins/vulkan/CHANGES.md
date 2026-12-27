# Changes outside the plugin directory

This file lists every edit made outside `plugins/vulkan/` and why.

- `bazel/common.MODULE.bazel`: registers
  `//plugins/vulkan/bazel/toolchain:all` after the other hardware plugins'
  toolchains, and adds the headers-only `vulkan_headers` archive (Khronos
  Vulkan-Headers v1.4.349, sha256
  `d7b84712f8469657baa37a436d1a23efbf0a6354fc8835b6758ef036e15dcc14`). The
  driver and executor compile against the headers and open the Vulkan loader at
  run time; no Vulkan library is linked.
- `MODULE.bazel`: adds the `//plugins/vulkan:hal_enabled_setting` arm to the
  `max_mojo` and `hal_device_context_max` selects, so a build on a Vulkan
  platform gets the plugin's `max` overlay.
- `.bazelrc`: imports `bazel/vulkan.bazelrc`, which defines
  `vulkan-rdna`, `vulkan-lavapipe` and `vulkan-runtime`.
- `bazel/public-patches/llvm.MODULE.bazel` and
  `bazel/public-patches/llvm-spirv-structurizer-split-headers.patch`: applies
  an upstream SPIR-V structurizer fix. When a block with three or more merge
  instructions is split, the pass checks the previous merge instruction (not
  always the first) for a selection merge that needs a conditional branch;
  otherwise it can emit an `OpSelectionMerge` before an `OpBranch`, which
  `spirv-val` rejects for optimized Mojo kernels. Ported from
  `adityaGoCT/modular`'s `adreno-spirv-target` branch.
- `max/mojo/max/gpu/globals.mojo`: makes
  `MAX_THREADS_PER_BLOCK_METADATA` return `pop.spirv.max_work_group_size` for
  the `spirv1.6-unknown-vulkan1.3-compute` triple, so MAX block-size metadata
  reaches `VulkanLowering::mapFuncMetadata`.

## Attribution

The kernel ABI rewrite (`Mojo/lib/Compiler/ObjectCompiler/Target/Vulkan/VulkanKernelABI.*`),
the lowering/backend structure, the stdlib/MAX hook pieces in spirit, and the
launch-description driver model are ported from
[`adityaGoCT/modular`'s `adreno-spirv-target` branch](https://github.com/adityaGoCT/modular/tree/adreno-spirv-target)
and [`adityaGoCT/mojo-adreno`](https://github.com/adityaGoCT/mojo-adreno),
both Apache-2.0 (the former with LLVM exceptions). The port keeps the
vendor-neutral parts: descriptor-set storage buffers, params buffer, dynamic
workgroup specialization constants, and the `mojo.vulkan.abi` JSON launch
description. Adreno-specific warp-width assumptions and the driver's Android
transport/graph/NPU extensions are not part of this plugin.
