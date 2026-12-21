---
agent_approval:
  owner_authored: true
  cross_team: false
---

# Benchmark harness test review

## Blocking

- An assertion on a metric value, a sampled request, or a recorded setting
  weakened or removed while the code it checks still exists, or a check made
  conditional so it passes without running.
