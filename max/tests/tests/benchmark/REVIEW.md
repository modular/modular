---
agent_approval:
  owner_authored: true
  cross_team: false
---

# Benchmark harness test review

These rules stay here because `max/python/max/benchmark/REVIEW.md` is not
loaded for these tests, and no directory between the root and this one has a
`REVIEW.md`.

## Blocking

- An assertion on a metric value, a sampled request, or a recorded setting
  weakened or removed while the code it checks still exists.
- A check made conditional so it passes without running.
