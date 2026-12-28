# MAX Serve review

This code is in maintenance mode. New features should not be implemented here.
Changes should keep it working, apart from the exceptions listed below.

## Blocking

- A change that adds a feature, endpoint, config option or CLI flag, other than
  the allowed exceptions.
- A refactor, rename or move that no other team's change requires. A cleanup
  that another team's refactor requires is allowed.
- A change that makes a MAX timeout or deadline differ from the Rust/Mach
  value for the same stage.

## Allowed exceptions

- A change another team's refactor forces. The PR names that refactor.
- dKV and KV-connector observability in `scheduler/utils.py` and
  `telemetry/metrics.py`, if the PR also adds a row in
  `max/docs/site/docs/serve/metrics.mdx`, a name check in
  `max/tests/tests/serve/test_metrics_exported_names.py`, and states what the
  metric emits when the connector never fires (zero, or nothing).
- Behavior or a config default that matches what production already runs. The
  PR names the production setting.
- OpenAI-compatible schema and docs changes, such as
  `schemas/openai-docs.yaml`.
- A security fix or a dependency version bump.
- Changes under `recordreplay/`, owned by @modularml/max-tools.

## Not blocking

- A bug fix with no test that covers it.
- A prose or doc nit in a comment.
- A new metric instrument with no docs row or no exported-names test.
- A PR that adds tests for the sake of tests: several narrow tests where one
  covers the same behavior, or tests that restate each other. Prefer the
  smallest set that covers each distinct behavior, so the testing surface stays
  concise without lowering coverage.

## Never a finding

- Style the formatter or linter already enforces.
- Pre-existing issues in code the change doesn't touch.
