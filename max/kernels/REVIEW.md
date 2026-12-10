# Kernel review

## New kernels

- Write new kernels in Moka. If a new kernel ships as a hand-written
  TileTensor port, include its Moka component, tests, and build targets
  in the same PR. If a new kernel has no Moka implementation, flag it
  and ask what prevents using Moka.

## Moka checks

- When a Moka plan, op contract, or backend binding changes, ask for
  results from Moka's formal verification tools for the affected
  targets and launch variants. Check that any tracked plan dump and
  Lean proof match the change. Skip manual synchronization checks
  for properties covered by those results.
- When an op implementation or backend binding changes, ask for
  evidence that the implementation matches the plan's access and
  completion contracts. Look for a binding test, ISA signature test,
  or trace conformance result that exercises the changed behavior.
- When Moka ISA regression test references change, inspect the ISA diff
  for changes that could improve performance or add overhead. Ask for
  before-and-after latency measurements to substantiate the impact.

## Checks for every kernel

- When indexing, layout, or dispatch changes, trace a reachable input
  from the caller through the selected kernel. Check the kernel's
  shape, dtype, layout, and alignment requirements and which elements
  it accesses. If a tail path or dispatch boundary changes, ask for a
  test through the relevant caller that selects the affected path and
  would catch a wrong access or dispatch. Include the fallback if its
  selection changes.
- When work is repartitioned across blocks, splits, or persistent
  workers, ask for a reference test that would catch dropped or
  duplicated work at a relevant boundary, such as an uneven split.
  If the PR claims correctness for every legal partition, ask for
  the invariant or proof that accounts for every output and partial
  result.
- When arithmetic, casts, reductions, or fusion change, check the
  operation's numerical contract and ask for a comparison against an
  appropriate reference on affected inputs. For fusion, use the
  order of masking, scaling, casts, and reductions to identify which
  inputs need coverage, including relevant numerical edge cases.
- For changed behavior, check whether a test exercises the affected
  configuration and would detect the failure. If a tolerance check
  changes and it is unclear whether it rejects a NaN result, ask for
  a test that demonstrates it does.
- When launch resources change, ask for test results showing that the
  affected configurations launch and run on the relevant targets.
- When asynchronous launches, in-place operations, or buffer reuse
  change, ask for test or verification evidence that covers the affected
  lifetime. For collectives and split send/receive paths, include peer
  accesses in the affected modes.
- For performance claims, ask for comparable base and head latency
  measurements at the relevant level (kernel, subgraph, or end to end)
  and for the affected configurations. When a dispatch threshold
  changes, look for measurements on both sides of the boundary.

## Hand-written kernels and ports

- When waits, barriers, or scratch storage change, identify the
  affected producer and consumer paths and ask for evidence that
  exercises the changed synchronization or lifetime on the target.
- For a hand-written Moka port, ask for a direct comparison of its
  results against the Moka implementation and for synchronization
  evidence for the port itself.
