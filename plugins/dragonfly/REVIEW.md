# Dragonfly plugin review

Dragonfly is source-available except for `internal/`, which is private and
left out of the release. Some files keep the license of the vendor's SDK.
Most device tests soft-fail in presubmit, so review is often the only check a
change gets before it reaches a device.

## Read first

- `plugins/dragonfly/README.md`, for the public and private split and the
  licensing rules.

## Blocking

- A file outside `internal/` that loads, imports or depends on a target or
  file under `internal/`, other than in a Bazel `visibility` list. The
  release leaves `internal/` out, so that file breaks there.
- Declarations reproduced from the vendor's SDK headers, or code derived from
  them, added anywhere other than `qaic_sdk/`. They stay under the SDK's own
  license.
- A dtype, size or shape check removed from a device code path with nothing
  that replaces it, such as a `comptime assert`, when a caller can still
  reach that path with the dtype or size the check stopped.
- A new model architecture under `plugins/dragonfly/` for a model with a
  stock architecture under `max/python/max/pipelines/architectures/`. Put
  the Dragonfly code in the stock model, following that directory's
  `REVIEW.md`. This one blocks with no caller path.

## Not blocking

- Major: a new feature, layer, op call or optimization in a fork of a stock
  model under `internal/max/pipelines/architectures/`, or in a helper only
  those forks use, such as `moe_shared` or `mx_weights`. Ask for the change
  in the stock model instead.
- Major: a runtime branch added to code that runs inside a graph blob, with
  no measurement in the PR. The branch runs on the device, and a larger
  binary makes the device take longer to prepare the kernel.
- Minor: logic that already exists elsewhere in the plugin, such as an
  ordering or key helper, written again instead of reused.
- Minor: a shared helper that now relies on its callers to check an input it
  used to check itself, so a bad input fails with an unclear error.
- Minor: a change to a file that has nothing to do with the PR's purpose,
  with no reason in the description.

## Never a finding

- A copy of existing logic that the PR keeps on purpose and says why, such as
  a different tie-break or an independent test reference.
- A request the author defers to a follow-up PR or ticket and names it.
- Test results posted in a PR comment instead of the description. In this
  repository the description becomes the squash commit.
- Under the two model rules above: a bug fix in a fork, a change that moves
  a fork's code into its stock model or deletes the fork, and new code in an
  architecture with no stock version, such as `gpt2`.
