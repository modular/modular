# Mojo driver review

`max._driver` holds the Mojo HAL client and the dispatching `DeviceContext`
that every kernel launches through. These launch paths are hot, and an
enqueued task can outlive the call that queued it.

## Read first

- `MLRT/lib/Driver/REVIEW.md`. Apply its rules here.

## Blocking

- A launch, compile or enqueue function that is moved or wrapped and loses
  something the original had: an attribute such as `@inline(.always)`, how
  an argument is passed, or how long an argument lives. An enqueued task may
  hold a pointer into the caller's frame.
- A launch path that takes a launch or execution config and ignores a field
  it can't honor. It must raise.
- A host-side argument check or layout rule that differs from the one the
  device-side wrapper uses for the same argument.
- A HAL capability backed by plugin symbols that is added as a trait, a
  `Supports...` trait on the extension set, or an accessor, associated type
  or forwarding method on a vendor set. A capability is one `HALSymbolGroup`
  struct that each vendor set lists as one `OptionalGroup[G]` field, whether
  one vendor has it or several.
- Code that loads a plugin's optional group outside the extension set, such
  as a `load_optional` call in a buffer or device-context path. The
  required-group check and the group report can't see a group loaded that
  way. A context whose target is erased has an empty extension set, so
  until DRIV-903 lands, `DeviceBuffer._tensor_map_group` is the one path
  that may load its group directly. New code gets a group from the
  extension set.
