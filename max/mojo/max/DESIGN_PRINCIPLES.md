# Design principles

These principles cover the `max` Mojo package and every subpackage below it.
`_driver/DESIGN_PRINCIPLES.md` adds the driver's own principles.

## Principles

- Code in `max` imports only from `std` and `max`, never from a kernels
  package such as `layout` or `nn`. (`max/mojo/max/BUILD.bazel`)
- Outside `gpu/host/`, `_driver/` and `_plugin/`, code reaches the driver only
  through `max.gpu.host`, never through `max._driver`,
  `device_context_dispatch` or `max.gpu.host._legacy`.
  (`gpu/host/__init__.mojo`)
- Host-side code gets per-target behavior from the type's own
  `CompilationTarget`, or from that of the context it's handed, and uses
  `default_accelerator()` only as a parameter default. (`_driver/AGENTS.md`)
- `MaxPluginForTarget` is the one place a target's MAX plugin is chosen, and
  host code passes it the type's own target or the target of the context it's
  handed. (`_plugin/__init__.mojo`, `_driver/AGENTS.md`)
- Each builtin vendor's MAX plugin is one `_plugin/<vendor>/` package, and
  vendor plugin packages never import each other. (`_plugin/__init__.mojo`)
- A vendor `comptime if` ends in `unsupported_target_error()` or a generic
  fallback, never in an `else` that assumes another vendor. ("Target-specific
  code" in `Mojo/docs/contributing/stdlib/code-style.md`)
- A hook that a plugin leaves at its default keeps the generic path and costs
  nothing at run time. (`_plugin/README.md`)
- A change adds no build-time overlay for behavior that a hook can carry.
  ("Status" in `_plugin/README.md`)
- Host-side code makes no `external_call` to a vendor driver or runtime
  function and opens no vendor driver library. ("Driver boundary" in the root
  `AGENTS.md`)
- Tests live outside `max/mojo/max/`, because the package compiles every
  `.mojo` file in this tree. (`max/mojo/max/BUILD.bazel`)

## Known exceptions

These predate the principles. Don't copy them, and don't flag a change that
only moves or fixes them.

- `gpu/host/_legacy/` calls `default_accelerator()` directly, branches on
  vendor with a bare `else`, and opens the NVTX and ROCTX libraries for
  tracing.
- The HAL `Driver.get_accelerator()` and `Host.accelerator()` return
  `Device[default_accelerator()]`, and the dispatching `DeviceContext` asserts
  the default target when it unwraps the legacy backend.
- The default and CPU MAX plugins key `warp_size` on the build's accelerator
  (`_plugin/_trait.mojo`).
