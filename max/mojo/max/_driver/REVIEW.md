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
