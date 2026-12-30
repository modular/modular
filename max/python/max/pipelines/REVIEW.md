---
# Owners' PRs land on agent review alone. Everyone else's PRs need an owner
# to approve.
agent_approval:
  owner_authored: true
  cross_team: false
---

# Pipelines review

These rules are for the shared pipeline code. Files under
`architectures/` follow their own `REVIEW.md` instead.

## Blocking

- A new runtime feature or optimization in the Python engine's step loop:
  input staging, copy queues, double buffering, overlap of steps, scheduling,
  or KV block allocation and eviction. This code is in `graph_input_stager.py`,
  `lib/pipeline_variants/overlap_text_generation.py`,
  `lib/pipeline_variants/structured_output_overlap.py`, and the block managers,
  block pools and cache managers in `kv_cache/paged_kv_cache/`. Mach does not
  run this code and has its own version in `max/mach/crates/`, so the work
  does not reach MSN. Ask for the change in `max/mach/` instead. If the model
  falls back to the Python engine because Mach cannot serve it, ask for the
  Mach gap to be closed.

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
- A function name with a vague verb such as `get`, `compute` or `handle`.
  Name it for what it returns.
- Code that imports an underscore name from another top-level `max`
  package. Make the name public on its owner.
