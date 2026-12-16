# Design principles

These principles cover the HAL plugin C interface. A plugin is built against a
released copy of these headers, and a host loads plugins built against an older
one, so the interface changes only in the ways below.

## Principles

- A new capability is a new optional group, the symbols of an optional group
  never change once a plugin exports it, and the `core` group changes only with
  a new interface version. (`M_driver_hal_symbols.inc`)
- A plugin and a host are compatible when their major versions are equal and
  the plugin's minor version is at least the host's. (`M_driver_common.h`)
- `M_driver_version`, `M_driver_create()`, `M_driver_destroy()` and
  `M_driver_status_message()` keep their layout and signatures in every
  version. (`M_driver_common.h`)
- Every entry point returns an `M_driver_status_t`. (`M_driver_common.h`)
- `M_DRIVER_STATUS_UNIMPLEMENTED` means a plugin hasn't implemented a case yet,
  and `M_DRIVER_STATUS_UNSUPPORTED` means the backend or device can't do it.
  (`M_driver_common.h`)
- Only C crosses the interface: no C++ types, references or exceptions, and
  every handle stays opaque to the host. (`M_driver_common.h`)
- A new entry point that only some backends can implement goes in an optional
  group, not in `core`.
- Whether the host can reach an allocation is a per-allocation property, and a
  new entry point never assumes that an allocation has a host address.
  (`M_driver_memory.h`, "host_reachable")
- A queue promises only that its work starts in submission order, and work on
  different queues, or a queue and the host, is ordered with events or
  completion flags. ("Queues" in `max/mojo/max/_driver/max_license/README.md`,
  `M_driver_flag.h`)
