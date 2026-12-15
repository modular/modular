# Changes outside the plugin directory

This file lists every edit made outside `plugins/opencl/` and why.

- `MODULE.bazel`: registers `//plugins/opencl/bazel/toolchain:all`
  after the example plugin's entry and ahead of `//bazel/internal:all`, so
  the plugin's toolchains win on its platforms.
- `MODULE.bazel`: adds the `//plugins/opencl:hal_enabled_setting` arm
  to the `max_mojo` and `hal_device_context_max` selects, so a build on a
  plugin platform gets the plugin's `max` overlay.
- `MODULE.bazel`: adds the headers-only `opencl_headers` archive (Khronos
  OpenCL-Headers v2025.07.22). The driver compiles against it and opens the
  runtime at run time, so no OpenCL library is linked.
- `.bazelrc`: adds the `opencl-b580` and `opencl-pocl` configs, which select
  a plugin platform and keep the build local with `--remote_executor=`, and
  `opencl-runtime`, which forwards `MODULAR_OPENCL_LIBRARY` to tests.
- `.bazelrc`: adds the `opencl-intel-cpu` config, which selects
  `//plugins/opencl:intel-cpu-platform` for the host CPU through the
  Intel oneAPI OpenCL CPU runtime. It sets the same flags as the other two
  device configs.
- `.github/CODEOWNERS`: adds `/plugins/opencl @modularml/hwenablement`,
  because `//:lint` fails on any file no CODEOWNERS line covers.
- `oss/modular/bazel/public-patches/llvm-llc-driver.patch`, registered in
  `llvm.MODULE.bazel`: restores `@llvm-project//llvm:llc-driver`, whose
  `extern "C" llcMain` `KGEN:spirv-llc` calls after it registers SPIR-V.
  Upstream removed that library in llvm/llvm-project#244971. The patch is
  temporary: drop it once upstream has an embeddable llc driver again, or
  once `spirv-llc` no longer runs llc. `.github/CODEOWNERS` assigns the
  patch to `@modularml/hwenablement`.

The plugin also relies on `[bazel] Make SPIR-V an optional LLVM backend`,
which is already on main and is not an edit of this change:

- LLVM's SPIR-V backend comes from that change. It adds `optional_targets`
  to the LLVM overlay
  (`oss/modular/bazel/public-patches/llvm-optional-targets.patch`) and lists
  `SPIRV` there, so the backend's libraries exist but stay out of `libLLVM`,
  `llc` and `Targets.def`; this plugin links them and registers the target
  itself. It also adds `//bazel/internal/llvm_spirv`, guards that keep
  SPIR-V out of `libLLVM`, `libMLIR` and `mojo`.
- The same change exports `llvm::GICombinerOptionCategory` from `libLLVM`,
  which the backend's generated GlobalISel combiner references, with an
  `LLVM_ABI` on its definition in `llvm/lib/CodeGen/GlobalISel/Combiner.cpp`.
  The hunk lives in `oss/modular/bazel/public-patches/llvm-shared.patch`
  beside that patch's other `libLLVM` exports and adds exactly one symbol.
