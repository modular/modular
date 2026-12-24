---
agent_approval:
  owner_authored: true
---

# Mach review

Agent approval of an owner's PR covers bug fixes and small improvements only.
A change to the architecture or design needs a human reviewer.

## Read first

- `max/mach/AGENTS.md`, for the crate map, hard constraints and documentation
  rule. Don't copy its rules into findings; cite the one that applies.
- `max/mach/docs/design-principles.md`. Its header says to read it before
  reviewing a `max/mach/` PR. Apply its crate ownership table and the
  "Architectural invariants beyond crate boundaries" list to every change that
  isn't a mechanical comment or doc copyedit.
- `max/mach/docs/jenga-kv-principles.md`, for changes under
  `max/mach/crates/engine-kv/` and `max/mach/crates/engine-sched/`, or that
  otherwise touch KV memory, page allocation, eviction or admission.
- `max/mach/docs/architecture.md`, for changes to engine startup, the request
  lifecycle, or the design invariants it lists.
- `.agents/skills/model-migration/SKILL.md`, and
  `max/mach/docs/models/README.md` for the page template, for changes that add
  a model to Mach.

## Blocking

- A KV or scheduler change that, for any of these paths, has no test or run
  covering it, no stated reason it is unaffected, and no error that rejects
  it: overlap scheduler, DP, TP, PP, EP, DCP, PCP, dKV and the tiered
  connector, cross-replica P2P copies, disaggregated inference, recurrent and
  sliding-window models, spec decode, and CUDA graph capture and replay. A path
  the change doesn't support must fail with an error, not run unchecked.
- A fix to a KV or scheduler interleaving without a test that reproduces it.
- A change that adds work to a per-step or per-request path (scheduler step,
  KV allocation or lookup, engine loop, request handling), or could otherwise
  slow serving, without proof of performance in the PR: a before and after
  benchmark or profile on a relevant workload, or a stated bound showing the
  added cost doesn't grow with pool size, batch size or request count. A scan
  of every page or request slot per step is an example.
- A new method on `DeviceContext`, a new `m_ext_*` function, a `dlopen` of
  `libcuda`, or a new `cudarc`, `cu*` or `hip*` call from a Mach crate. Driver
  work goes through the driver C interface; see the `device-context-boundary`
  and `vendor-api-boundary` skills.
- A change to a `Cargo.toml` dependency without the matching `Cargo.lock`
  change.
- Behavior placed in the wrong crate: scheduling or admission policy in
  `engine-server`, `engine-rt` or `engine-cli`, or model execution in
  `engine-sched`. Name the owning crate from the ownership table.
- A cache hash, page-size rule or layout computation that re-derives one
  already shared with MAX or the router, instead of reusing it.
- A request semantic the engine doesn't support that is silently downgraded or
  dropped, rather than rejected with a typed error.
- A new feature or optimization in the engine or serving core that isn't also
  implemented in `engine-executor`, driven by the pipeline artifact's records.
- A change to `--max-batch-size`, `--max-length`, KV page size, or another
  setting compiled into the MEF, that the MAX export side doesn't match.
- A change to a behavior in the list under "Documentation" in
  `max/mach/AGENTS.md` with no update under `max/mach/docs/` and no "docs:
  N/A, ..." statement in the PR.
- A boot, export, config or flag path that replaces a requested capability,
  stage, layout, pinned allocation or env-set value with a default or fallback
  and no error or logged reason. For example a placeholder stage that
  validates, or a refused flag still honored through the environment.
- `unwrap`, `expect`, `panic!` or an unchecked divide on a path reachable from
  request or artifact data, in the engine thread or `validate`. Return a typed
  error instead.
- A request or artifact field read, copied or decoded before its size is
  bounded; an unbounded queue or channel; or work proportional to body size
  done while holding a shared lock.
- A Python exporter or validator whose rule differs from the Rust loader's for
  the same field: a bound, positivity, a required key, a clean-relative-path
  check.
- A new model-specific registry entry, per-model Rust file or `PipelineModel`
  for a model that `max export` can serve as an artifact.
- A new `docs/models/*.md` page not registered in `_COVERED_PAGES` or
  `_EXCLUDED_PAGES` in
  `utils/benchmarking/config_generator/test/test_mach_coverage.py`, or a crate
  feature that no lane in `.github/workflows/machEngine.yaml` builds.
- A metric description in `engine-telemetry` that disagrees with
  `max/mach/docs/metrics-reference.md`, or an operator-facing doc claim that
  is broader than the code guarantees.
- A new flag, config key or policy knob for behavior that should reasonably
  always be on. Enable the functionality globally instead of adding a knob for
  a nuanced use case.

## Not blocking

- Code that grows with the number of models or features, worst of all models
  times features. Treat a fix for one model and feature with suspicion; prefer
  code that serves the whole model zoo, with no more lines than it needs.
- Patches or hacks around the current design. Propose a redesign in a ticket,
  compared with vLLM, SGLang, TRT-LLM and TokenSpeed.
- A feature that vLLM, SGLang, TRT-LLM or TokenSpeed already has, with no note
  in the PR on how its design differs and why.
- Error recovery or fallback handling where the error should just propagate
  with `?`, such as around pinned memory allocation, graph capture or graph
  execution.
- A large per-model golden test file where a small fixture would cover the
  same case. The goal is adding a model with no new Rust engine code.
- A new comment that restates the code, narrates history ("previously",
  "changed because of"), or adds a step banner or section divider. Keep
  comments that state an invariant, a unit or ordering constraint, a
  workaround's cause, or a `SAFETY` reason: a reader can't recover those from
  the code. Don't ask for those to be removed.
- A new comment that claims something about another component ("mirrors X",
  "both A and B gate on this", "see the module docs"). These claims go stale
  first, because the other side changes without touching the comment. Ask for
  the claim to go unless it gives a reader context they can't get from the
  code, such as why two values must match. Don't ask for a test whose only job
  is to keep a comment true; if the coupling is real, a shared constant or an
  assertion on the behavior itself is the fix.
- A comment, doc comment or `docs/` line that the diff makes false and
  leaves in place, including a comment on a function the change moves or
  renames. Fix it in the same change.

## Never a finding

- Formatting or clippy warnings that `//:lint` or CI already enforces. Don't
  ask for `cargo fmt`; `//:lint` owns formatting.
- A diff in `crates/engine-proto/src/gen/` that matches its `.proto`.
- Pre-existing issues in code the change doesn't touch, unless the diff makes
  them newly reachable. Say so in one line.

## Flag for

- Any addition to `max/mach/crates/max-sys-internal/shim_allowlist.txt`:
  @modularml/driver
- A new CLI flag on `engine-cli`, which is public surface that is hard to
  remove once users depend on it: @modularml/distributed-inference
  @modularml/max-serve
