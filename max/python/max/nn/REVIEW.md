---
# Owners' PRs land on agent review alone. Everyone else's PRs need an owner
# to approve.
agent_approval:
  owner_authored: true
  cross_team: false
---

# `max.nn` review

## Read first

- `max/docs/internal/ModuleBestPractices.md`
- `.agents/skills/model-migration/migrations/0002-modulev2-to-modulev3.md`,
  its "The new style" section, for the style new code follows.

## Not blocking

- A PR that could be smaller. Say how to split it into PRs that each land on
  their own.
- A large new class or abstraction with no design doc linked. Ask whether it
  needs one.
- A new abstraction where an existing MAX API could be extended, or a helper
  used once for trivial work. Prefer inline code and the smallest change to
  an existing API.
- Code that copies a PyTorch, JAX or Hugging Face Transformers pattern where
  MAX is designed differently on purpose. Agents drift toward those patterns
  because so much of that code is online. Follow MAX's design and APIs
  instead, such as `max.tree` for nested data.
- The same concept computed in more than one place. Compute it once, under
  one name.
- A special case the general path already covers with the same result, such
  as one element, an empty group or the first loop pass. Remove it.
- Callers that each reshape what a function returns. Change what the
  function returns instead.
- The same check repeated wherever a value is used. Give the value a type
  that checks it once, when it's built.
- A function name that isn't the established one from NumPy, PyTorch or
  math, such as `transpose` or `squeeze`, or that uses a vague verb such as
  `get`, `compute` or `handle`. Name it for what it returns.
- Code that imports an underscore name from another top-level `max`
  package. Make the name public on its owner.
- In graph or `Tensor` code:
  - Hand-written index or stride math where `max.functional` or
    `max.graph.ops` has an op. If the op is missing, write a small general
    helper shaped like its NumPy or PyTorch version.
  - A branch, broadcast or shape choice that depends on a symbolic dim's
    runtime value. Only static dims fold. Relating two symbolic dims is the
    caller's job, through `rebind`.
  - A dim created from tensor values or graph internals such as
    `Graph.current`. Every dim should be one the user wrote. Dims set
    through public `Tensor` calls are fine.
  - A check that can reject a call but runs after the first op is staged.
    Run every check before staging, so a rejected call leaves the graph
    untouched. Drop checks the ops already enforce.
  - A Python fast path, or a special case for small, empty or zero-size
    shapes. Leave speed and edge-case math to the compiler and kernels, and
    file a bug there if they get it wrong.
  - NumPy, or anything else that makes eager and compiled runs differ. Use
    MAX tensors.
- A new layer in `max.nn` that fewer than five architectures use, whose API
  is still changing, or that is tied to one model family. Keep a copy in each
  architecture until it clears that bar. A layer that joins `max.nn` also
  needs a docstring example saying when to use it, unit tests, and a
  benchmark where speed matters.
