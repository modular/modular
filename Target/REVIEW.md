# HAL plugin review

`Target/` holds the plugins that implement the driver HAL for each backend,
and `SDK/include/HAL/` holds the C ABI they implement. A plugin is written as
an outside vendor would write it, against a released SDK, and a host can load
a plugin built against an older header. Review each change for every plugin,
including the ones CI doesn't build.

## Read first

- `MLRT/lib/Driver/REVIEW.md`. Apply its rules here.
- `Target/README.md`, for what belongs in a plugin and what a plugin may
  depend on.
- `Target/test/README.md`, for changes under `Target/test/`.

## Blocking

- A shared conformance case that asserts behavior only one backend has, or
  that fails where it should skip on a plugin that doesn't export an optional
  symbol group. Backend-specific assertions go in that backend's own test
  file.
- A change to what the shared conformance suite accepts that was not checked
  against the plugins whose test targets are `manual`.
- A symbol added to, removed from or changed in an optional group that a
  plugin already exports. Extend the ABI with a new group. This rule needs no
  caller that reaches a failure.
- A new optional group, or a group newly implemented in one plugin, with no
  shared conformance case, or with no statement of which backends implement
  it and why the others don't.
- A capability check in the HAL client that doesn't cover every symbol group
  the feature goes on to call.
- A plugin free or destroy that releases memory at once while the plugin's
  queue still runs work that can use it.
- A new plugin dependency outside `//SDK` that a Driver team owner has not
  explicitly approved. Plugins keep their dependencies to a minimum.

## Not blocking

- A queue operation that blocks the host thread, in a plugin that also has
  host-signaled waits. Ask for the non-blocking form, or for a ticket.
- An entry point only one vendor can implement, declared in the shared
  headers without saying it is device-specific.
- Reference counting, caching or other policy inside a plugin that belongs
  above the HAL, where it applies to every backend.
