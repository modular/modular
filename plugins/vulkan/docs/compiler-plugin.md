# Compiler plugin: Mojo kernels to Vulkan SPIR-V

The compiler plugin lives in `plugins/vulkan/Mojo/` and exports the three
`M_KGEN_*` entry points through `Mojo/Compiler/Compiler.h`:

- `M_KGEN_getTargetTraits` (`lib/Target/Vulkan/VulkanTraits.cpp`) claims
  logical SPIR-V triples in the Vulkan shader environment
  (`spirv1.6-unknown-vulkan1.3-compute`), reports `.spv` objects/assembly, and
  registers LLVM's optional SPIR-V backend when the plugin is loaded
  (`SPIRVInit.cpp`, `SPIRVTargets.h`, `InitGate.h`, following the optional
  LLVM backend pattern from `plugins/opencl`).
- `M_KGEN_getTargetLowering` (`lib/KGENToLLVM/Target/Vulkan/VulkanLowering.cpp`)
  marks exported kernels with the `mojo.spirv.kernel` passthrough attribute,
  rejects GPU heap allocations, passes aggregate arguments by value where
  possible, and maps MAX's `pop.spirv.max_work_group_size` annotation to the
  `mojo.spirv.numthreads` function attribute.
- `M_KGEN_getTargetBackend` (`lib/Compiler/ObjectCompiler/Target/Vulkan/VulkanBackend.cpp`)
  runs the kernel ABI rewrite (`VulkanKernelABI.cpp`), emits SPIR-V through
  `ctx.runLlc` at `CodeGenOptLevel::None`, and calls `finishVulkanSPIRV`.

## The Vulkan kernel ABI

Vulkan compute shaders take no kernel parameters; memory is reached through
descriptor-bound storage buffers with logical addressing. `VulkanKernelABI.cpp`
rewrites every marked Mojo kernel into a no-argument `main` compute entry
point (LLVM's `hlsl.shader = "compute"` attribute, `hlsl.numthreads` for the
default `LocalSize`) and flattens the Mojo arguments in order:

- Pointer arguments, and pointer fields of by-value or `byval` aggregates, each
  become one storage-buffer binding (set 0, bindings 0..n-1) through LLVM's
  `llvm.spv.resource.handlefrombinding` / `llvm.spv.resource.getpointer`
  intrinsics. Every access is rewritten to a typed buffer element index;
  pointers selected by phis/selects carry a buffer selector and expand to
  branches; mis-typed accesses read/write elements by parts.
- Scalars, and scalar fields of aggregates, become 64-bit slots of a params
  storage buffer at the binding after the last pointer.
- Shared `Workgroup` arrays stay in address space 3.
- Workgroup size: without `MOJO_SPIRV_LOCAL_SIZE` (a debugging override
  `x[,y[,z]]`), the block size is dynamic. `finishVulkanSPIRV` adds
  specialization constants 0, 1 and 2 with a `WorkgroupSize` builtin; the
  driver sets them at pipeline creation and fills the last three params slots
  with the launch's block dimensions. A kernel annotated with
  `mojo.spirv.numthreads` gets that as its default `LocalSize`.
- Traps (`llvm.trap` / `ubsantrap`, from failed `debug_assert`) become returns;
  calls are inlined; vectors wider than four elements are scalarized;
  multiply-high is expanded.

Each module carries its launch description as
`OpModuleProcessed "mojo.vulkan.abi {json}"` with `abi: "mojo-vulkan-1"`,
entry/kernel names, argument byte sizes, buffer leaves (`binding`, `arg`,
`offset`, `element`, `access`), and params slots (`arg`/`offset`/`type` or
`value: "block_dim.x|y|z"`). That description is the contract between the
compiler and the driver; see `Target/lib/VulkanDriver/LaunchDescription.h`.

## Environment and tools

The backend restores the SPIR-V target machine's exact data layout before
codegen (the KGEN target uses a layout without `ve`, which the MLIR parser
predates) and clears the target CPU/features because the Mojo arch name
(`rdna`, `lavapipe`) is not an LLVM SPIR-V processor. Debugging aids:

- `MOJO_SPIRV_DUMP_IN=<file-or-dir>`: optimized LLVM IR before the ABI rewrite;
- `MOJO_SPIRV_DUMP=<file-or-dir>`: LLVM IR fed to the SPIR-V backend;
- `MOJO_SPIRV_SAVE_DIR=<dir>`: every final `.spv` module (for `spirv-val`);
- `MOJO_SPIRV_LOCAL_SIZE=x[,y[,z]]`: fixed workgroup size instead of dynamic
  specialization constants.

The compiler plugin is ported from `adityaGoCT/modular`'s `adreno-spirv-target`
prototype. Known limitations to address after the initial build check:

- Cooperative-matrix markers exist in the ABI pass, but no target enables
  `SPV_KHR_cooperative_matrix` and the driver does not enable the extension;
  the prototype's LLVM patch for it is not included.
- `float64`, untagged math functions, `vote`/`match_any`, and generic
  user `print()` are not lowered (the stdlib hook rejects or drops them; see
  `std_plugin.mojo`).
- Atomics use the stdlib's relaxed default ordering because the GLSL450
  memory model is emitted unless cooperative matrices switch the module to the
  Vulkan memory model.
- A Bazel build of the compiler plugin against main's LLVM 24 headers has not
  been run yet in the bring-up environment; the driver half has.
