# Hardware plugin docs

These pages explain how to bring up Mojo and MAX on a new device through
plugins, from an empty directory to a kernel running on the chip.

The documentation is still in progress. Where a procedure isn't documented
yet, the page says so in a "Not yet documented" alert.

## Start here

- [Overview](overview.md): the plugin pieces a vendor ships and how they work
  together.

- [Hardware bring-up workflow](bring-up.md): the steps that turn the
  example plugin into a plugin for a new device. Every step has the same
  sections, so you can jump to "Verify" or "If it fails" on any of them.

- [Troubleshooting](troubleshooting.md): symptoms, their likely causes, and the
  settings a bring-up reads.

## Reference

Read these pages when a workflow step sends you to them.

- [Build a driver plugin](driver-plugin.md): how the MAX driver loads a driver
  plugin and which `M_driver_*` functions to implement, in order.

- [Optional LLVM backends](compiler-backends.md): how a compiler plugin links
  and registers an LLVM backend that the host's LLVM library doesn't contain.

- [Per-device Bazel configs](bazel-device-configs.md): one platform, copts
  toolchain, and config per device or runtime, and how to tag and gate device
  tests.

## Terms

These pages name each piece by what it does. The code names it differently, so
search for the code name when you look for the source. The following table maps
each term to its names in the code.

| Term                         | Names in the code                                                           | Where                                                       |
|------------------------------|-----------------------------------------------------------------------------|-------------------------------------------------------------|
| Standard library hooks       | `StdPlugin`, `PluginHooks`                                                  | `Mojo/stdlib/std/_plugin/_trait.mojo`                       |
| MAX hooks                    | `MaxPlugin`, `MaxPluginHooks`                                               | `max/mojo/max/_plugin/_trait.mojo`                          |
| Layout hooks                 | `LayoutPluginHooks`                                                         | `max/kernels/src/layout/_plugin/_trait.mojo`                |
| Driver hooks                 | The driver members of `MaxPluginHooks`, such as `enqueue` and `ArgPacker`   | `max/mojo/max/_plugin/_trait.mojo`                          |
| Dump hooks                   | The `dump_form_names` and `dump_form` members of `MaxPluginHooks`           | `max/mojo/max/_plugin/_trait.mojo`                          |
| Target                       | `TargetAcceleratorCollection`, `CompilationTarget`, `TargetInfo`, `GPUInfo` | `targets.mojo` in a plugin                                  |
| Compiler plugin              | Codegen backend plugin, the `M_KGEN_*` entry points                         | `Mojo/` in a plugin                                         |
| MAX driver                   | HAL: the Mojo `hal/` package and the `M_driver_*` C interface               | `max/mojo/max/_driver/max_license/hal/`, `SDK/include/HAL/` |
| `DeviceContext` compat layer | DCC, `HAL_DEVICE_CONTEXT`, `use_legacy_backend()`                           | `max/mojo/max/_driver/max_license/device_context_dispatch/` |
| Driver plugin                | A shared library that exports the `M_driver_*` functions                    | `Target/lib/` in a plugin and in the monorepo               |
| Existing GPU runtime         | Legacy `DeviceContext`                                                      | `max/mojo/max/gpu/host/_legacy/`                            |
