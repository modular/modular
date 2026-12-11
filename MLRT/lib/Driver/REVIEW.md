# Driver review

The driver is in the middle of a migration. The legacy C++ `DeviceContext` is
frozen, the HAL device context replaces it, and new features land in the C
interface, `DriverCAPI.h`. Most builds, and every GPU lane in CI, use the
legacy context, so a change can pass CI and still break the HAL build. Review
each change for both builds and for every backend, not only for the one the
PR was tested on.

The other driver directories list this file under `## Read first`.
`Target/REVIEW.md` has the rules for HAL plugins.

## Read first

- `.agents/skills/device-context-boundary/SKILL.md`. Apply its "Red flags"
  and "Review checklist" sections.
- `.agents/skills/vendor-api-boundary/SKILL.md`, for changes outside the
  driver that touch a device, stream, event or device memory.

## Review passes

- Client view: for each public symbol the change adds, removes, renames or
  changes in `DeviceContext.h`, `HALDeviceContext.h`, `DriverCAPI.h`,
  `max._driver` or `max.driver`, read the callers and check that each still
  builds and behaves correctly. The callers are direct HAL users (`Target/`,
  `plugins/`, `max_private/sys/_hal/`), legacy `DeviceContext` users
  (`GraphCompiler/`, `MLRT/lib/GraphRT/`, `max/python/max/_core/`, the Mach
  shim, and Mojo code that imports `max.gpu.host`), and transitive users
  (`max/python/max/` through `max.driver`, and Mach and dKV through the C
  interface).

## Blocking

- New API on the legacy `DeviceContext` family: a method, a `virtual`, an
  enum value, a test-only hook, or a member made more visible. A change there
  may remove API or bring a declaration closer to the HAL one, nothing more.
  This rule needs no caller that reaches a failure.
- A change to what an entry point accepts, returns or reports as an error in
  the legacy context that the HAL context doesn't match, or the reverse, with
  no test or stated reason for the difference. Compare the two bodies,
  including for empty and zero-size inputs.
- A fix in one backend while another backend, or a sibling operation on the
  same queue such as copy, fill and set-memory, has the same defect, with no
  stated reason to leave it.
- Vendor-specific behavior in backend-neutral code: a branch on the backend's
  name, or an assumption only one vendor guarantees, such as unified
  addresses or a default stream. Ask for a capability query that the backend
  or a HAL extension answers.
- A C interface entry point that returns no status, passes an opaque address
  as an integer, or casts a handle before it checks which backend the handle
  belongs to.
- A C interface header comment that promises a status, an ownership rule or
  a thread-safety property the implementation doesn't keep.
- A free, unmap or destroy path that releases memory while work queued on any
  stream of the device can still use it.
- A renamed, moved or removed public driver symbol with a caller left on the
  old name and no forwarding alias.

## Not blocking

- A HAL-build stub that returns a neutral value, such as `false`, `0` or
  null, where the legacy context returns real data. Ask for an error, or for
  a comment that names the gap.
- A new or changed driver entry point with no test under
  `--config=hal-device-context`. Ask the PR body to say whether that config
  ran, because no GPU lane runs it.
- A fix for an ordering or lifetime bug with no test that fails without it.

## Never a finding

- The naming or handle style of a C interface entry point that follows the
  existing `M_Driver*` pattern.
- The cost of a query that runs once, at load or at device creation.

## Flag for

- A changed or removed `M_Driver*` declaration or status value:
  @modularml/distributed-inference @modularml/serving-sdk
- A change to behavior that GraphRT reads from a stream or an event:
  @modularml/runtime
