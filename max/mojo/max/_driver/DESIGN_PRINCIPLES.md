# Design principles

These principles cover the Mojo HAL client in `max_license/hal/`, the
dispatching `DeviceContext` in `max_license/device_context_dispatch/`, and the
`hal_backend` layer. They add to `max/mojo/max/DESIGN_PRINCIPLES.md`.

## Principles

- The `DeviceContext` backend is fixed for each `max` package at compile time
  through `HAL_DEVICE_CONTEXT`, and only the `hal_backend` layer changes it.
  (`device_context_dispatch/backend_selection.mojo`)
- A HAL type that depends on the device takes a `target: CompilationTarget`
  parameter. (`_driver/AGENTS.md`)
- Backend-neutral driver code reaches an optional feature through a
  `conforms_to` check on an extension or execution-config trait, or through a
  `MaxPluginHooks` member, never through the vendor or `api()`.
  ("Capability-based extensions" in `max_license/README.md`)
- Symbols in `SDK/include/HAL/M_driver_hal_symbols.inc` bind only through
  `HALSymbolGroup` structs that match it, and a vendor-only extension outside
  that manifest binds through `RawPluginComponent`.
  (`hal/plugins/__init__.mojo`)
- A plugin loads without an optional symbol group, and a call that needs the
  missing group raises `STATUS_UNKNOWN_SYMBOL`. ("HAL plugins" in
  `max_license/README.md`, `hal/plugin.mojo`)
- `hal/` keeps no process-global state. ("Drivers are objects, not
  singletons" in `max_license/README.md`)
- The dispatching `DeviceContext` submits work through a HAL `Stream`, never a
  bare `Queue`. ("Queues" in `max_license/README.md`)
- A launch or execution-config field that the backend can't honor raises and
  is never dropped. (`_driver/REVIEW.md`)

## Known exceptions

These predate the principles. Don't copy them, and don't flag a change that
only moves or fixes them.

- `DeviceContext.compute_capability()` checks `api() == "metal"` at run time,
  and `device_function.mojo` gates a PTX debug check on `is_nvidia_gpu()`.
- `metal_capture.mojo` is Metal-only by design and branches on the vendor.
- Peer access stays a no-op when the plugin lacks the `peer_access` group.
- The HAL backend ignores the stream `priority` hint when the plugin lacks the
  `queue_priority` group, and ignores the function `name` and attribute
  arguments.
