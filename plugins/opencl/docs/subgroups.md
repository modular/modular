# Sub-groups: Mojo SIMD on OpenCL sub-groups

This page describes how a Mojo `SIMD[dtype, W]` value maps to an OpenCL
sub-group, which SPIR-V instructions that mapping emits, why the collective
builtins must be convergent, and which Intel-specific assumptions are temporary.
The example is `max/test/opencl_subgroup_vector_add.mojo`, and
`max/test/test_opencl_subgroup_spirv_codegen.mojo` checks its SPIR-V.

Paths are relative to `plugins/opencl/`.

## Mapping

A `SIMD[dtype, W]` value is the unit of work of one sub-group of `W` lanes:

- Each element of the SIMD maps to exactly one lane. Lane `l` holds element `l`
  as a scalar in its own registers.
- No work-item holds the whole vector. The SIMD type is the sub-group-level view
  of the data, for its memory layout and its indexing, not a per-work-item
  vector register. The kernel emits no `OpTypeVector` arithmetic.
- `W` is a comptime parameter, and the kernel pins the sub-group size to it, so
  the module carries `OpExecutionMode %kernel SubgroupSize W`. The index
  arithmetic assumes `W` lanes per sub-group, so a runtime that ran another
  size would give wrong results; the device test checks the size each
  sub-group reports.
- Vector `v` belongs to sub-group `v`. A work-group holds a fixed number of
  sub-groups (4 in the example), and the sub-groups past the last vector are
  idle.

```text
memory (Pointer[SIMD[f32,W]]):  | vec 0      | vec 1      | vec 2      | ...
                                  e0 e1 .. eW-1
                                  |  |      |
work-group (block_dim = 4*W):     v  v      v
  subgroup 0 (sg_id 0) -> vec v = block_idx*4 + 0   (broadcast from lane 0)
    lane 0   lane 1  ...  lane W-1        <- SubgroupLocalInvocationId
    e0       e1      ...  eW-1            <- one scalar element per lane
  subgroup 1 (sg_id 1) -> vec v = block_idx*4 + 1
    lane 0 .. lane W-1  <-> elements 0 .. W-1 of that vector
  subgroup 2, 3 ...        (idle when v >= n_vecs)

c[v][l] = a[v][l] + b[v][l]   computed by lane l of subgroup v
W is fixed at compile time: OpExecutionMode %k SubgroupSize W
```

## Instructions

The kernel calls the OpenCL C sub-group builtins through `external_call`, and
LLVM's SPIR-V backend lowers them to core SPIR-V. No SPIR-V extension is used,
so the module has no `OpExtension` and `OpenCLBackend.cpp` passes no
`--spirv-ext` flag.

| OpenCL C source                      | SPIR-V                                 | Opcode or enum | Capability         | Checked |
|--------------------------------------|----------------------------------------|----------------|--------------------|---------|
| `sub_group_broadcast(uint, uint)`    | `OpGroupBroadcast`, Subgroup scope (3) | 263            | `Groups`           | Yes     |
| `get_sub_group_local_id()`           | `BuiltIn SubgroupLocalInvocationId`    | 41             | None               | Yes     |
| `get_sub_group_id()`                 | `BuiltIn SubgroupId`                   | 40             | None               | Yes     |
| `get_sub_group_size()`               | `BuiltIn SubgroupSize`                 | 36             | None               | Yes     |
| `intel_reqd_sub_group_size` metadata | `OpExecutionMode %k SubgroupSize W`    | mode 35        | `SubgroupDispatch` | Yes     |

The OpenCL environment requires `cl_khr_subgroups` for these. The Arc B580
lists it, along with `cl_intel_required_subgroup_size` and the sub-group sizes
16 and 32 (`CL_DEVICE_SUB_GROUP_SIZES_INTEL`).

The other sub-group instructions are not used yet, and adding one changes what
a device must support:

| SPIR-V                                   | Opcode     | Capability                   | Requirement                                          |
|------------------------------------------|------------|------------------------------|------------------------------------------------------|
| `OpGroupIAdd`, `OpGroupFAdd`             | 264, 265   | `Groups`                     | `cl_khr_subgroups`                                   |
| `OpGroupNonUniformBroadcast`             | 337        | `GroupNonUniformBallot`      | SPIR-V 1.3, `cl_khr_subgroup_ballot`                 |
| `OpGroupNonUniformShuffle`               | 345        | `GroupNonUniformShuffle`     | SPIR-V 1.3, `cl_khr_subgroup_shuffle`                |
| `OpGroupNonUniformIAdd`, `FAdd`          | 349, 350   | `GroupNonUniformArithmetic`  | SPIR-V 1.3, `cl_khr_subgroup_non_uniform_arithmetic` |
| `OpSubgroupShuffleINTEL`                 | 5571       | `SubgroupShuffleINTEL`       | `SPV_INTEL_subgroups`, `cl_intel_subgroups`          |
| `OpSubgroupBlockReadINTEL`, `WriteINTEL` | 5575, 5576 | `SubgroupBufferBlockIOINTEL` | `SPV_INTEL_subgroups`, `cl_intel_subgroups`          |

The Intel instructions also need `--spirv-ext=+SPV_INTEL_subgroups` in the
backend; without it, LLVM stops with a fatal error. PoCL does not implement the
Intel block I/O.

## Broadcast and convergence

The broadcast is not needed for correctness. `get_sub_group_id()` is the same
for every lane of a sub-group, so every lane computes the same vector index. The
kernel broadcasts it from lane 0 on purpose, for two reasons:

- It makes the mapping explicit: lane 0 owns the vector index and hands it to
  the other lanes. This is the pattern a sub-group kernel uses for a value that
  only one lane has, such as a loaded descriptor or an atomic result.
- It gives the codegen test a cross-lane instruction to check. Without it, the
  module's only sub-group content is built-in reads and the execution mode.

The broadcast adds no detection on the device. The value is uniform, so a
broadcast from the wrong lane gives the same result. The codegen test covers it
instead.

`OpGroupBroadcast` is a collective operation: every lane of the sub-group must
execute the same dynamic instance of it, in uniform control flow, and the source
lane must be active. Otherwise the result is undefined: a wrong value, or a hang
on some runtimes. In LLVM IR, `convergent` on the call and on the declaration
stops the optimizer from sinking the call into a branch, hoisting it out of one,
tail-duplicating or jump-threading it into copies, or unswitching a loop around
it. Each of those is valid for an ordinary call.

The generic `external_call` lowering marks neither the call nor the
declaration, and `InferFunctionAttrs` marks only the Mojo callers. So
`Mojo/lib/KGENToLLVM/Target/OpenCL/OpenCLLowering.cpp` keeps a set of
collective builtins, `kConvergentBuiltins`, and lowers each call to one of them
as convergent. The set holds the work-group barrier `_Z7barrierj` and
`_Z19sub_group_broadcastjj`. Add every new collective builtin to that set.
The kernel also puts the broadcast before the `v < n_vecs` guard, so the lanes
of idle sub-groups execute it too.

The built-in reads (`get_sub_group_local_id`, `get_sub_group_id`,
`get_sub_group_size`) do not need `convergent`, because each lane reads its own
value.

## Temporary Intel assumptions

The places named below carry `TODO(opencl)` comments with the
condition for removing each assumption.

| Assumption                                                                                                                                   | Where                                                           | Remove when                                                        |
|----------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------|--------------------------------------------------------------------|
| The size is pinned through the Intel-named LLVM key `intel_reqd_sub_group_size`, which LLVM lowers to the core `SubgroupSize` execution mode | the kernel's `@__llvm_metadata`                                 | Mojo has a vendor-neutral kernel attribute for `SubgroupSize`      |
| The runtime honours the pin through `cl_intel_required_subgroup_size`; the core execution mode alone does not oblige a runtime to            | the device test                                                 | a second runtime honours the pin, such as PoCL, verified on device |
| `W` is 16 or 32, the B580's `CL_DEVICE_SUB_GROUP_SIZES_INTEL`                                                                                | the device test's `main()`                                      | the sizes come from the target's `GPUInfo`                         |
| B580 only (`bmg-g21`); PoCL is excluded                                                                                                      | `max/test/BUILD.bazel` (`_B580_ONLY_TESTS`) and the arch assert | PoCL's sub-group support is checked on device                      |
| The builtins are called through `external_call` from the kernel, not through plugin hooks                                                    | the kernel helpers                                              | the `lane_id` std hook and the MAX shuffle hooks exist for OpenCL  |

The Intel runtime on the B580 accepts `OpCapability SubgroupDispatch`, as the
OpenCL SPIR-V environment spec (section 3.2) requires of an OpenCL 3.0 device
with sub-groups. The device test builds and runs the module at `W` = 32 and 16,
and every sub-group reports the pinned size.

## Adding a collective kernel

Keep the two meanings of `SIMD[dtype, W]` apart in code, comments and tests: a
per-thread vector, where one work-item holds all `W` elements, and the
lane-distributed vector described above. Then, for each new kernel that uses a
collective builtin:

- [ ] Make `W` a comptime parameter and pin it in the module.
- [ ] Have the device test check the size each sub-group reports.
- [ ] Add every new collective builtin to `kConvergentBuiltins`.
- [ ] Put each collective before any per-lane bounds guard.
- [ ] Add a codegen test that checks the capabilities, the `SubgroupSize`
      execution mode, each collective instruction with its scope and source
      lane, and `convergent` on the call and the declaration in the LLVM IR,
      before and after optimization. Include a negative control: a kernel with
      no sub-group code has none of these.
- [ ] Gate both tests to the devices that support `W`, with a TODO that names
      the condition for widening the gate.

A device test alone can pass while the code is wrong: a broadcast of a uniform
value hides a wrong source lane, and a missing `convergent` can pass until a
later optimization moves the call.

## Out of scope

Each of these needs its own design:

- A `lane_id` std hook. `std_plugin.mojo` returns `None` for it today, so the
  MAX shuffle defaults cannot compile.
- The MAX `shuffle_idx_fn`, `shuffle_*_fn` and `vote_fn` hooks, which would
  turn on `max.gpu.warp`.
- The Intel block I/O, which maps a SIMD load to one sub-group instruction but
  needs a vendor extension.

## Tests

```bash
# Codegen: no device, but the B580 target.
./bazelw test --config=opencl-b580 \
  //plugins/opencl/max/test:test_opencl_subgroup_spirv_codegen.mojo.test

# Device: run on the B580 host.
./bazelw test --config=opencl-b580 \
  //plugins/opencl/max/test:opencl_subgroup_vector_add.mojo.test
```
