# Graph API review

## Read first

- `max/docs/internal/GraphAPITesting.md`. Flag every violation of its rules,
  citing the rule.
- `max/docs/internal/GraphAPIStyleGuide.md`, for Python and Mojo edits under
  `max/python/max/graph`.
- `docs/internal/WrapperOpDocstrings.md`, for changes to the docstring of a
  `max.graph.ops` op or one of its twins in `max.graph.TensorValue`,
  `max.functional` or `max.tensor.Tensor`.

## Blocking

- A change to an op's arguments, output dtype or shape rules whose lowering
  or kernel still assumes the old ones, with no test that compiles the op on
  the changed path.
- A build-time check that the change removes from an op while the MLIR op it
  emits does not enforce it, so invalid input reaches the verifier, the
  compiler or a kernel.
- A documented error or behavior that the change removes or changes on a
  path a caller reaches, with no test that pins the new behavior.

## Not blocking

- A new public name in `max.graph` or `max.graph.ops` with no reason in the
  PR: a public name needs a deprecation to rename or remove it later.
- An implicit dtype promotion or cast where an explicit cast would state the
  intended dtype.
- A user-visible behavior change with no entry in the changelog.
- A docstring that disagrees with its twin on another surface.
