# Design principles

These principles cover the HAL plugins in `Target/lib/<backend>/`, the shared
plugin code in `Target/lib/Support/`, and the conformance suite in
`Target/test/`. `Target/lib/DriverPlugin/` is the legacy host-side loader, not
a plugin, and the plugin principles don't apply to it. The rules for the
interface the plugins implement are in `SDK/include/HAL/DESIGN_PRINCIPLES.md`.

## Principles

- A plugin exports every symbol of the `core` group, and each optional group in
  full or not at all. (`SDK/include/HAL/M_driver_hal_symbols.inc`)
- A plugin never exports a group it can't honor, whether its entry points fail
  or return success without doing anything.
  (`SDK/include/HAL/M_driver_hal_symbols.inc`)
- A plugin adds no reference counting, caching or pooling that the HAL could do
  for every backend. (`Target/README.md`, "Development Philosophy")
- A plugin keeps its dependencies to a minimum, and each new dependency outside
  `//SDK` needs explicit approval from a Driver team owner.
  (`Target/README.md`)
- A backend directory never includes another backend's files, and code that
  plugins share goes in `Target/lib/Support/`.
- A plugin reports every failure as an `M_driver_status_t`, and no C++
  exception crosses the interface.
- A plugin keeps its state in the objects it hands out and adds no
  process-global mutable state. ("Drivers are objects, not singletons" in
  `max/mojo/max/_driver/max_license/README.md`)
- A free or destroy never releases memory that queued work can still use,
  unless its header makes the caller wait for that work first, as
  `M_driver_vmm.h` does.
- `Target/lib/` holds only the officially supported plugins, the shared
  `Support/` code and the legacy `DriverPlugin/` loader. (`Target/README.md`)
- Every plugin in this tree runs `//Target:DriverPluginTests`, and a case it
  filters out names a ticket. (`Target/test/README.md`)
- The shared conformance suite asserts only what the `SDK/include/HAL/` headers
  specify, chooses cases from exported groups, device properties or an
  `M_DRIVER_STATUS_UNSUPPORTED` result and never from the plugin's name, and
  leaves single-backend checks to that backend's own test.
  (`Target/test/README.md`)

## Known exceptions

These predate the principles. Don't copy them, and don't flag a change that
only moves or fixes them.

- The CPU and Metal plugins export the `current_context` group as no-ops,
  because the HAL `DeviceContext` calls it on every backend.
- The HIP plugin's registered host ranges, the CUDA plugin's NVML message
  buffer and the Metal plugin's core-count cache are process-global.
