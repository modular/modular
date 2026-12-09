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
  `_artifact_choice`, `cascade_support`, `mach_worker_gap`, the `python()`
  closure, or the `MAX_SERVE_ENGINE` / `MAX_SERVE_ARTIFACT_CACHE_DIR` env
  vars.
- `pipelines.py` (`cli_serve`) — the refusals that run before the pick
  (`--eager`, context parallelism, `--hisparse-offload`), the flags that
  force the legacy server (`legacy_only`), or the cascade-only flag refusal
  after the pick.
- `max/pipelines/lib/arch_lookup.py` — the `ServeEngine` enum or the
  `SupportedArchitecture.engine` field.
- Any `arch.py` under `max/pipelines/architectures/` — a new or changed
  `engine=ServeEngine.…` declaration updates the `MACH` / `MACH_ONLY` roster
  in the diagram's notes.

The diagram's "Regenerating this diagram" section holds the audit workflow.
It reads the sources from `origin/main`, lists the `engine=` declarations,
and diffs the flow files since the last audit. Keep the node order identical
to `select_engine`'s branch order.
