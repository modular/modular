# Dragonfly kernels

Applies to everything under `plugins/dragonfly/max/kernels`: kernel sources in
`src/builtin_kernels/qaic/`, tests in `test/qaic/` and benchmarks in
`benchmarks/qaic/`. It adds to the plugin `AGENTS.md` one level up, which
still covers naming, build and test commands, and shared-device discipline.
Read that first. The review rules for this directory are in `REVIEW.md` next
to this file.

## Before you write code

- Work from a Linear kernel ticket, one ticket per PR. If there is none,
  create it first.
- The ticket defines the goal and target devices, the models that use the
  kernel and where, a shape inventory (every shape, dtype and phase after the
  TP split), the interface and the callers that must not change, acceptance
  criteria, what is out of scope, and a done-when list. Fix the ticket before
  you start if any of these is missing.
- Do only what the ticket asks. Extra work gets its own ticket and PR.

## Changing a kernel that several models share

- Guard new behavior with a comptime parameter on the behavior, such as the
  activation type, never on the model name. The default is today's behavior,
  so existing callers compile to the same code.
- Extend before you fork. Copy a kernel only when the designs really differ,
  and say why in the PR.
- Keep the diff narrow: no reformatting, renames or refactors in the same PR.
- List the models that use the kernel in the PR, and run them before and
  after the change.

## Tests and benchmarks

- A new kernel gets a new test file in `test/qaic/` and a new benchmark file
  in `benchmarks/qaic/`, both named after the op and both with BUILD targets.
  A feature on an existing kernel adds cases to the existing files.
- Add one test case and one baseline benchmark result for each row of the
  ticket's shape inventory, plus edge cases and a test that an unsupported
  configuration fails at compile time.
- Take sizes from the real model configs after the TP split: decode,
  speculative verify, prefill chunks and the served context lengths. If you
  leave a shape out, say why in the PR and the ticket.
- Compare against a trusted reference, never against the kernel's own earlier
  output. Usually this is the same op computed on the host, for example with
  numpy or torch, in float64 where precision matters. State the tolerance and
  why.
- Record the baseline even for a correctness-first kernel. Write known limits
  in the kernel header.
- Report the compile-time cost: the build time of the test and benchmark
  targets you added or changed, before and after.

## Running tests and benchmarks

- Run tests with `./bazelw test --config=local-ai100 --local_test_jobs=1
  <target>`. Tests tagged `manual` don't run in CI, so run them yourself when
  you touch the kernel they cover.
- Don't time anything with `bazel test`: the state of the machine is
  unknown.
- Run kernel benchmarks on a pinned, idle device, repeat them, and report the
  median with the device and the commit.
- There is no fixed noise threshold. Run the unmodified code twice to measure
  the noise, report it, and explain any difference larger than it.
- For AI200, run the tests and benchmarks by hand on AI200 hardware and state
  the hardware in the PR.

## The PR

- Link the ticket (`Fixes <ticket>` or `Ref <ticket>`), and say what the PR
  does and doesn't do.
- Include: the models affected and the guard, the tests and benchmarks and
  the inventory rows they cover, the baseline table, the before and after
  table, and the compile-time cost.
- The device test step in presubmit soft-fails: an amber step means it failed
  even though the build is green. Check it on your latest commit and say in
  the PR what you saw.
- The model DRI or a named kernel expert approves before merge. An agent
  review doesn't replace that.
