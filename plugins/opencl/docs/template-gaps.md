# Template gaps

This page lists the gaps in `plugins/example/` that this plugin found when it
was copied from the template and that are still open. The other gaps the OpenCL
bring-up found are now covered in the
[main plugin docs](../../docs/README.md):

- Copying from the base you merge into, the arch-name hazards, the `device_kind`
  choice before a backend exists, the per-target warp size, and the assertion
  hooks:
  [steps 1 and 4 of the bring-up workflow](../../docs/bring-up.md).
- The memory-model check and the M2 test:
  [step 5 of the bring-up workflow](../../docs/bring-up.md#step-5-driver-plugin).
  `memory_info`:
  [M2 on the driver plugin doc](../../docs/driver-plugin.md#m2-context-and-queue).
- The vendor-header recipe, the loader rules, the shared-LLVM clash, and status
  mapping:
  [loading the vendor library in the driver plugin doc](../../docs/driver-plugin.md#loading-the-vendor-library).
- Runtime-environment forwarding, a second copts toolchain, and the tags for
  tests that reach a runtime:
  [per-device Bazel configs](../../docs/bazel-device-configs.md).
- The conformance cross-check against the CPU plugin:
  [conformance suite in the driver plugin doc](../../docs/driver-plugin.md#conformance-suite).
- Linking and registering an LLVM backend that isn't in `libLLVM`:
  [optional LLVM backends](../../docs/compiler-backends.md).

## Open gaps

- No GPU heap hooks. The stdlib's GPU paths call `malloc` and `free` through
  no hook a plugin can set, for example to build an assertion message. A
  device without a heap needs a `gpu_malloc_fn` and `gpu_free_fn` std hook.
  Until one exists, this plugin's address-space pass turns each external
  allocation into an abort and deletes each `free`.
- `./bazelw run //:format` does not add the proprietary banner to untracked
  files. Add it by hand to a new `.cpp`, `.h` or `.mojo` file, or stage the
  file before formatting.
- The driver library exports LLVM symbols, which come from its
  `//Target:Support` dependency, inherited from the template. A driver loaded
  into a process with its own LLVM should export only `M_driver_*`. This
  plugin did not change it.
- Filtering a test log with `grep -v '^\['` drops gtest's `[  PASSED  ]`,
  `[ RUN      ]` and `[  SKIPPED ]` lines along with Bazel's progress lines, so
  a "no skips" check passes vacuously. Drop only progress lines, for example
  with `grep -v -E '^\[[0-9,]+ / [0-9,]+\]'`.
