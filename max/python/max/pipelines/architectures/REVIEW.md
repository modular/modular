# Model PR review

Target-specific code goes into the stock model it changes. Each occurrence
should be tracked by an issue until shared code can replace it.

## Read first

- `.agents/skills/model-bringup/SKILL.md` and its
  `references/idiomatic-bringup.md`. Flag every violation of their rules,
  citing the rule.

## Blocking

- A wrong result on a path that real configs or inputs reach: a bug, an
  unhandled edge case, wrong units, or a guard or assert removed without a
  replacement.
- A break for existing deployments, or a change that can fail only after
  merge, where no check on the PR can see it.
- A departure from the repository's written rules for model work with no
  reason in the PR.
- Target-specific code that another target can reach, such as a call to an
  op only one target registers, or a dtype, shape or graph change made for
  one target. Gate it on the target, such as the device's `api`, so other
  targets build the same graph as before.
- Target-specific code with no `TODO(<issue>)` comment naming the issue that
  tracks its removal and the gap in shared code that keeps it. This one
  blocks with no caller path.

## Not blocking

- Scope: a cheaper route to the same result (an existing helper, flag or
  config, or a fix in the caller), the same fix already on main or in
  another open PR, or more than one independent change in the PR.
- Design: a per-model case added to shared code, a parallel mechanism where
  sibling models do the same thing another way, or an invariant bent without
  stating it where it is pinned.
- Correctness: a fix on one path (MAX or Mach, one architecture or
  package) whose analogue stays unchanged; bad input dropped, clamped or
  defaulted without a log or an error; something written but never
  effective, such as a parameter never passed or a flag never read.
- Evidence: a PR that does not do what its title or body claims, such as
  "matches the reference" or "unchanged for X" with no test or recorded
  run behind it, or "same behaviour" without tracing every reader of the
  changed code; a test that would pass without the change or runs a mock
  instead of the real path; a tolerance check that passes on NaN; a perf
  number against a base that is not comparable; or work that stays inert
  until a later PR without the PR text saying so.
- Operations: a change for existing deployments with no note where
  operators would see it before they upgrade, no escape hatch, or state
  left behind after an error, a retry or a shutdown.
- Readability: a new flag, parameter or constant that does not say what it
  controls and why it has its value; help text or docs that disagree with
  the code; a comment that leaks internal or temporary detail; a new name
  for a concept the codebase already names.
- Targets: target-specific code that no test on its target reaches, or a
  PR that records no run of it on that target and its result; code moved
  from a plugin's copy of the model while the copy stays, with no PR or
  issue named that deletes it; a partner name or a target's internal code
  name where its public name belongs.

## Never a finding

- Lines the PR does not touch, and code the PR's head already changed.
- Something the author already raised in the PR, unless what they wrote is
  wrong.
- Scope beyond the PR: ask for a follow-up instead.
- That a stock model carries target-specific code that is gated and
  tracked as above, or its TODO. Don't ask to make it target-agnostic,
  extend it to other targets or move it to a plugin. Review the code itself
  as usual.
- A fix that helps every target, such as a float16 overflow fix. It isn't
  target-specific code and needs no gate or TODO.

## Flag for

- Target-specific code added to a stock model: @modularml/max-framework

## Review principles

- Ground each finding in evidence: a `file:line` at the PR's head, or a
  record or command output. Drop what you cannot ground.
- When you cannot show that the situation can happen, ask it as a
  question and say what would settle it.
- Write in about 80% ASD-STE100. Start each finding with the question or
  the conclusion. Follow it with at most two sentences of reason, citing
  only the evidence the author needs to check it, and state its long-term
  cost.
- Ask; do not prescribe a fix or write code examples.
