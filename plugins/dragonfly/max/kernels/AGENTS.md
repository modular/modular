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

## Kernels over a deferred KV cache

A launch maps every pointer argument for its whole life, so a paged KV pool
larger than a launch can map reaches the kernels as a `DeferredBuffer`, and
the kernels map only the blocks they touch. The plugin `AGENTS.md` covers the
launch side ("Deferred buffer arguments"); the API is in
`plugins/dragonfly/qaic_plugin/mojo/qaic_max/mapping.mojo`.

- Add the mode as a `deferred_kv: Bool = False` comptime parameter on the
  kernel, its host wrapper and its op registration, so pointer mode compiles
  to the same code. The graph selects it with `deferred_kv=True` on the op.
  The deferred ops serve fp16 caches; an int8 cache stays in pointer mode,
  except in the pooled QSA compressor, which also maps the int8 index cache.
- Build on `src/builtin_kernels/qaic/kv_cache/deferred.mojo` rather than on
  raw maps. `KVCacheArg[dtype, deferred_kv]` is the pool parameter's type in
  either mode, `deferred_kv_blocks` wraps the rank-6 pool on the host,
  `KVBlockMapping` maps the granule window of the block a storing thread
  writes, one window at a time, and `KVPageMap` maps granule windows over
  the blocks the load thread reads.
- The driver pins a map in whole 16 MiB granules, about 235 per core, so
  budget maps in granules (`KV_MAP_GRANULE_BUDGET`), not bytes. Give
  `KVPageMap` more slots and granules than the body's K/V tiles in flight
  pin, so an evicted window has no DMA pending, or wait the tiles through
  `reserve` and `fence`. Its defaults hold 64 granules, the most it compiles
  with (`KV_PAGE_MAP_MAX_GRANULES`).
- For other buffers, `DeferredBuffer.map` gives one thread a `MappedSpan`
  that unmaps at the end of its scope, and `core_map` maps one region for a
  group of threads on one core inside a `with` block. Every thread in the
  mask enters and leaves the same block. Each thread set, and each kernel
  compiled into one program, uses its own `name`.
- One mapped region holds fewer than 2^31 elements and less than 4 GiB; the
  offset is a 64-bit element count. A map that fails aborts the kernel, and a
  thread that aborts inside a `core_map` block leaves the other threads
  waiting at its exit barrier.
- Pass a `DeferredBuffer` as a typed kernel parameter through
  `enqueue_function`, or `_enqueue_function_non_device_passable` when other
  arguments are descriptor lists. `qaic_launch`, an untyped launch and a
  closure capture cannot carry it.
- Test each deferred mode against its pointer mode, bit for bit, on the same
  inputs (`test_fused_attn_mxfp6_deferred.mojo`); the pointer mode's own
  tests cover the numerics.
- Add a case over a pool larger than a pointer-mode launch can map, with the
  live blocks past element 2^31 and more live pages than the page map has
  slots. Check it against a host reference, or against pointer mode over a
  small pool that holds the same live pages. A case that allocates several
  GiB goes in the BUILD file's `_MANUAL_TESTS` and runs by hand on an idle
  device (`test_fa_deferred_kv_large.mojo`,
  `test_rope_deferred_kv_large.mojo`).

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
