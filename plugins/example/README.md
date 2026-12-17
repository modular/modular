# Example plugin

A template for bringing a new hardware target up on Mojo and MAX: a synthetic,
one-device plugin with no hardware behind it, wired end to end. Copy it,
rename it and replace the stubs. The concepts and the bring-up steps live in
[`plugins/docs/`](../docs/README.md); this directory shows where each piece
lives and how to build and test it. Start at
[bring-up.md](../docs/bring-up.md), or at
[`plugins/docs/AGENTS.md`](../docs/AGENTS.md) if you are an agent.

`plugins/` is not published. Bundle packaging and `max.sys` are not available
yet, so each piece is registered separately. Supported hosts are Linux x86_64
and macOS; neither needs a GPU or a vendor SDK.

## The five pieces

| Piece                                      | Template file                                                         | Status                                                         |
|--------------------------------------------|-----------------------------------------------------------------------|----------------------------------------------------------------|
| Compiler plugin                            | `Mojo/lib/Compiler/TemplateCompilerPlugin.cpp`                        | Stub. It announces that it loaded and implements no `M_KGEN_*` |
| Target and standard library hooks          | `max/mojo/max/_plugin/template_accel/targets.mojo`, `std_plugin.mojo` | Minimal. The target triple is fictional                        |
| MAX hooks                                  | `max/mojo/max/_plugin/template_accel/max_plugin.mojo`                 | Minimal. Sets `warp_size` and the raw MLIR target              |
| Layout hooks (optional, part of MAX hooks) | None                                                                  | Not shipped. No layout overlay is wired                        |
| Driver hooks                               | `max/mojo/max/_plugin/template_accel/max_plugin.mojo`                 | Names the CPU `ExecutionConfigType`. Others use the defaults   |
| Driver plugin                              | `Target/lib/TemplateDriver/`                                          | Loads and enumerates one device. Conformance fails             |

The standard library and MAX hooks ride in the target's `opaque_plugin` payload,
the MAX hooks hold the driver hooks, and the two libraries load at run time.

## Build and test

Use one config, `--config=example`. It targets the plugin's platform,
`//plugins/example:template-platform`, which selects the plugin and turns on
the MAX driver's `DeviceContext`.

```bash
./bazelw test --config=example //plugins/example/... \
  --curses=no --noshow_progress
```

The Mojo tests are `test_template_std_plugin`, `test_template_max_plugin` and
`mock_device_visible` (prints `Total available devices: 1`). The command is
local-only: run it before you push a Mojo or Bazel change. Without the config,
the Mojo tests are skipped and CI covers only the C++ driver test, the
conformance `build_test` and the compiler plugin's lit test.

## Layout

```text
AGENTS.md, CLAUDE.md          agent entry point (CLAUDE.md symlinks to it)
BUILD.bazel                   device constraint, hal_enabled_setting, platform
bazel/toolchain/BUILD.bazel   this plugin's toolchains, gated on the constraint
Mojo/  Target/                compiler plugin stub; driver plugin and its tests
max/mojo/max/, max_hal/       Mojo overlay layers, and the `max` that `max_mojo` selects
max/test/                     Mojo tests
```

Outside this directory the template touches the module files
(`MODULE.bazel`, `oss/modular/oss.MODULE.bazel` and
`oss/modular/bazel/common.MODULE.bazel`) and imports `bazel/example.bazelrc`
from `.bazelrc` and `oss/modular/.bazelrc`, all additive and gated on the
platform. It also has a line in `.github/CODEOWNERS`.
