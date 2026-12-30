# Dragonfly kernel review

Kernels here are shared by several models, and most device tests soft-fail in
presubmit, so the PR description is often the only evidence that a change is
correct and fast. Review the description as carefully as the diff. The coding
rules are in `AGENTS.md` next to this file; this file sets how severe a broken
rule is, and adds the checks that only the PR text can answer.

The review sees the PR title, description and diff, but not the Linear ticket,
the CI results or the PR's comments. Authors often post tables and test
results in a PR comment, because the description becomes the squash commit.
Where a rule depends on any of these, check what the description says, and
say "cannot tell" when it says nothing. When the description says the
evidence is in a comment, report "cannot tell" for that rule, not a finding.

The general kernel review rules are in `max/kernels/REVIEW.md`, and apply
here too. This file adds the rules that are specific to Dragonfly. Where the
two disagree, this file wins.

## Read first

- `max/kernels/REVIEW.md`, for the general kernel review rules.

## Blocking

- The description links no Linear ticket.
- A change to a kernel that other models call puts new behavior behind the
  model name, or behind no guard, instead of a comptime parameter whose
  default keeps today's behavior.
- A new kernel with no new test file under `test/qaic/` or no new benchmark
  file under `benchmarks/qaic/`, or with files that have no BUILD target.
- A shape listed in the description's shape inventory with no test case in
  the diff or the existing tests, when the description doesn't say why it is
  left out.
- A test whose expected values come from the kernel's own earlier output, or
  from another device kernel, instead of an independent host reference.
- A new kernel or new configuration parameter with no test that an
  unsupported configuration fails at compile time.
- Timing taken from a `bazel test` run and reported as a benchmark result.

## Not blocking

- Major: the description has no baseline table, no before and after table,
  or no compile-time cost for the targets the PR adds or changes.
- Major: a change to a shared kernel whose description doesn't list the
  models that call it, or has no before and after numbers for them.
- Major: a test with no stated tolerance, or a tolerance with no reason.
- Major: the PR mixes the ticket's work with reformatting, renames or
  refactors.
- Major: the description says nothing about the device test step on the
  latest commit. An amber step is a failure even when the build is green.
- Minor: a copy of an existing kernel with no reason in the description why
  extending it doesn't work.
- Minor: a correctness-first kernel with no known limits in its header.

## Never a finding

- A before and after difference within the noise the description reports.
  Whether a larger difference is acceptable is for the model DRI or a kernel
  expert to decide; list it for them instead.
- Missing AI200 results when the description says AI200 is out of scope or
  was run by hand.

## Flag for

- A change to a kernel that more than one model calls: the model DRI or a
  named kernel expert, from the ticket or the description.
