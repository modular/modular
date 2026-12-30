# Changes outside the plugin directory

This file lists every edit made outside `plugins/opencl/` and why.

- `oss/modular/bazel/common.MODULE.bazel`, which the monorepo and the
  open-source tree both include: registers
  `//plugins/opencl/bazel/toolchain:all` after the example plugin's entry
  and ahead of the default Mojo toolchains, so the plugin's toolchains win
  on its platforms. It also adds the headers-only `opencl_headers` archive
  (Khronos OpenCL-Headers v2025.07.22). The driver compiles against it and
  opens the runtime at run time, so no OpenCL library is linked.
- `MODULE.bazel` and `oss/modular/oss.MODULE.bazel`: add the
  `//plugins/opencl:hal_enabled_setting` arm to the `max_mojo` and
  `hal_device_context_max` selects, so a build on a plugin platform gets the
  plugin's `max` overlay.
- `.bazelrc` and `oss/modular/.bazelrc`: import `bazel/opencl.bazelrc`, which
  defines the `opencl-b580`, `opencl-uhd630`, `opencl-pocl` and
  `opencl-intel-cpu` device configs and `opencl-runtime`, so the configs work in
  both trees.
- `.github/CODEOWNERS`: adds `/plugins/opencl @modularml/hwenablement`,
  because `//:lint` fails on any file no CODEOWNERS line covers.
- `oss/modular/bazel/public-patches/llvm-llc-driver.patch`, registered in
  `llvm.MODULE.bazel`: restores `@llvm-project//llvm:llc-driver`, whose
  `extern "C" llcMain` `Mojo:spirv-llc` calls after it registers SPIR-V.
  Upstream removed that library in llvm/llvm-project#244971. The patch is
  temporary: drop it once upstream has an embeddable llc driver again, or
  once `spirv-llc` no longer runs llc. `.github/CODEOWNERS` assigns the
  patch to `@modularml/hwenablement`.
- `plugins/docs/MAINTAINING.md`, `plugins/docs/bring-up.md` and
  `plugins/docs/compiler-backends.md`: point at `plugins/opencl/Mojo/`,
  because the compiler plugin's directory is `Mojo/`, as in the other
  plugins, not `KGEN/`.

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
