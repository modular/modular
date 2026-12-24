# Optional LLVM backends in a compiler plugin

Read this page when your compiler plugin emits device code through an LLVM
backend that the host's shared LLVM library doesn't contain. The host `mojo`
links one shared LLVM library, built with a fixed set of targets. A plugin can't
add a target to that library, but it can link the backend itself and register it
with the host's target registry when the compiler loads it. Plan this before
step 3 of the [bring-up workflow](bring-up.md#step-3-compiler-plugin),
because it needs a host-side build change and decides how the plugin links.

## Rules

1. Confirm that the backend is absent. The host's shared LLVM library exports
   only the targets it was built with, and only the symbols marked `LLVM_ABI`.
   If `TargetRegistry::lookupTarget` finds no target for your triple in a
   plain `mojo` process, the backend is absent and this page applies.
2. Make the backend an optional target on the host side. Its libraries must
   build, but stay out of the shared LLVM library, `llc`, the `AllTargets*`
   aggregates and `Targets.def`. Add a test that fails if a default product
   starts to link them, because Bazel reports no error when that happens.
3. Link the backend libraries statically into the compiler plugin only. Put
   them in a private `cc_library` that only the plugin depends on. Every image
   that links a backend registers its own targets and command-line options, so
   the plugin must be the only image in the process that carries it. A tool
   that also links it, such as an `llc` for test fixtures, must run as its own
   process.
4. Share the host's libraries. Link every other LLVM and MLIR library
   through `dynamic_deps` on the host's shared libraries, as the
   [prerequisites](bring-up.md#prerequisites) require. Link the compiler's
   target traits library, `//Mojo:TargetTraitsShared`, the same way. If your
   plugin carries its own copy of LLVM, it registers your target where the host
   never looks. If it carries its own copy of `TargetTraits`, it also gets its
   own plugin loader, which can load every configured plugin a second time.
5. Export what the backend needs from the host. A backend can reference a
   symbol that the shared LLVM library doesn't export. Your backend may need
   such an export, for example an option category that its generated
   GlobalISel combiner references. Add each export to the host's LLVM patch
   with `LLVM_ABI`, one symbol at a time, and record why.
6. Declare the initializers yourself. `llvm/Support/TargetSelect.h` declares
   initializers only for the targets in `Targets.def`, so declare your
   backend's `LLVMInitialize*` functions in a plugin header. A changed
   signature still links, so compare the declarations with their definitions
   on each LLVM update.
7. Register the target once, when the compiler loads the plugin, before
   concurrent compilation starts. Use a static constructor and a
   `std::call_once` gate. Each entry point (`M_KGEN_getTargetTraits`,
   `M_KGEN_getTargetLowering`, `M_KGEN_getTargetBackend`) checks the same gate
   and returns null if registration failed, so the host treats the plugin as
   absent. Target registration must not race with registry readers, so a host
   that first loads the plugin during parallel compilation isn't supported.
8. Keep the registering library loaded. The registered target objects and
   options point into the plugin, so the plugin must never be unmapped. Link
   with `-z nodelete` on Linux. On macOS, reopen the plugin's own path with
   `RTLD_NOLOAD | RTLD_NODELETE`. If pinning fails, register nothing.
9. Expect some host features not to see the backend:
   - LLVM command-line options that the backend registers aren't available
     through `-mllvm`, because the host parses its command line before it
     loads plugins.
   - `--print-supported-targets` doesn't list the target.
   - A host path that queries LLVM before it loads plugins, such as direct
     host compilation for the device triple, fails.

The lasting fix is a plugin system that lets a plugin build against its own
LLVM configuration. Until then, this pattern is the supported workaround.

## Worked example

`plugins/opencl` links LLVM's SPIR-V backend this way. Read these
files:

- `plugins/opencl/Mojo/BUILD.bazel`: the plugin target
  `mojo-compiler-plugin` with its `dynamic_deps`, the private `spirv_backend`
  library, and `spirv-llc`, a separate tool process that also links the
  backend.
- `optional_targets` in `oss/modular/bazel/public-patches/llvm.MODULE.bazel`,
  and the guard tests in `bazel/internal/llvm_spirv/BUILD.bazel`
  (`spirv_not_in_default_closures_test`).
- `plugins/opencl/Mojo/lib/Target/OpenCL/SPIRVTargets.h`: the four
  initializer declarations and `registerSPIRVTargets`.
- `ensureSPIRVInitialized` in
  `plugins/opencl/Mojo/lib/Target/OpenCL/SPIRVInit.cpp`, the gate in
  `InitGate.h`, and the static constructor `PluginAnnouncer` in
  `OpenCLTraits.cpp`, all in the same directory.
- `plugins/opencl/CHANGES.md`: the one extra LLVM export,
  `GICombinerOptionCategory`.
- The "LLVM target registration" section of `plugins/opencl/AGENTS.md`:
  the load-timing rule and the known limits.

## Tests

Add these tests before the first kernel. They need no device.

1. A lifecycle test that opens the plugin with `dlopen`, as the host does, and
   links no backend code itself:
   - Before the load, `lookupTarget` for your triple returns null.
   - After the load, the target is registered and emits a valid object, for
     example an object that starts with the format's magic number.
   - The target is registered exactly once, even when the entry points are
     called again.
   - After `dlclose`, the target is still registered and still emits.

   See `RegistersSPIRVOnceAndSurvivesClose` in
   `plugins/opencl/Mojo/test/PluginLifecycleTest.cpp`.
2. A unit test of the gate: a failed pin is permanent and never registers, and a
   successful pin registers once
   (`plugins/opencl/Mojo/test/InitGateTest.cpp`).
3. A lit test through the real host tool: with the plugin, the target is
   available; without it, the target is absent
   (`plugins/opencl/Mojo/test/registration.ll`).
4. A closure test on the host side that fails if a default product links the
   backend libraries.

## Checklist

- [ ] The backend libraries are an optional target, outside the host's shared
      LLVM library, with a closure guard test.
- [ ] Only the compiler plugin links them, through a private library.
- [ ] All other LLVM and MLIR libraries, and `//Mojo:TargetTraitsShared`,
      come from the host through `dynamic_deps`.
- [ ] Every extra host export is recorded with its reason.
- [ ] Registration runs once, at load, behind one gate that all entry points
      check.
- [ ] The plugin is pinned in memory, or registers nothing.
- [ ] The lifecycle, gate, and lit tests pass.
