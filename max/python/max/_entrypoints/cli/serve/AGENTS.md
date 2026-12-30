# AGENTS.md

## Engine-selection diagram

`max serve` picks between the Python engine and the Rust engine (Mach) once, at
startup, in `select_engine`
([`max/pipelines/lib/serve_engine.py`](../../../pipelines/lib/serve_engine.py)),
called from `cli_serve` ([`../pipelines.py`](../../pipelines.py)). The full flow
is diagrammed in
[`max/docs/internal/max-serve/engine-selection.md`](../../../../../docs/internal/max-serve/engine-selection.md).

When a change you make touches any of the following, update that diagram in
the same change and bump its `Last updated` line:

- `max/pipelines/lib/serve_engine.py` — any branch of `select_engine`,
  `_artifact_choice`, `cascade_support`, `mach_worker_gap`, or the
  `MAX_SERVE_ARTIFACT_CACHE_DIR` env var.
- `max/pipelines/lib/registry.py` — `PipelineRegistry.mach_only_reason`,
  what only Mach serves.
- `pipelines.py` (`cli_serve`) — the `--eager` refusal that runs before the
  pick, `--legacy`, or the cascade-only flag refusal after the pick.
- Any `arch.py` under `max/pipelines/architectures/` — a new or changed
  `mach_only=True` declaration updates the Mach-only roster in the
  diagram's notes.

The diagram's "Regenerating this diagram" section holds the audit workflow.
It reads the sources from `origin/main`, lists the `mach_only` declarations,
and diffs the flow files since the last audit. Keep the node order identical
to `select_engine`'s branch order.
