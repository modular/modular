---
agent_approval:
  owner_authored: true
  cross_team: false
---

# Benchmark harness review

`benchmark_serving.py` and `benchmark_shared/` produce the latency, throughput
and goodput numbers that scheduled benchmarks publish and that compare MAX with
other serving engines. Most bugs here never error: a run reports a number that
measured a different population, or cannot be compared with earlier runs.

## Read first

- `max/python/max/benchmark/benchmark_shared/metrics_invariants.md`, for
  changes to a metric type, a new metric, or a result consumer.
- `max/python/max/benchmark/benchmark_config.md`, for changes to flags or the
  config file.

## Blocking

- A change to how a metric is computed (TTFT, TPOT, ITL, request or token
  throughput, goodput, or their percentiles) that does not update
  `metrics_invariants.md`, or that departs from vLLM's definition without
  saying so. The harness follows vLLM's methodology so results compare.
- A metric with no samples reported as zero, `NaN` or a placeholder instead
  of `None`, or a percentile computed over a different population than its
  name says.
- A change to a default that changes what a run measures, such as
  `steady_state_filtering`, the warmup options or `ignore_first_turn_stats`,
  when the value a run used is not recorded with its result.
- An option that adjusts results applied to a run mode that does not honor
  it, such as dropping token rates for every session run when only some
  session drivers drop first turns.
- A change to sampling, the dataset loaders or `seeds.py` that changes the
  requests a given seed produces, without saying so in the PR. Results from
  before and after then stop being comparable.
- A failed or timed-out request, or a failed run, counted as a success or
  left out of the totals without being reported.
- In `max/tests/tests/benchmark/`, an assertion on a metric value, a sampled
  request, or a recorded setting weakened or removed while the code it checks
  still exists.
- In `max/tests/tests/benchmark/`, a check made conditional so it passes
  without running.

## Not blocking

- A flag combination that is invalid but fails only after the dataset is
  loaded and sampled. Validate it when the config is built.
- A new workload or config key with no round-trip test through the config
  file and the workload YAML.
- A doc example with a flag spelling the parser rejects, such as a negated
  nested flag (`--load.no-steady-state-filtering`).
