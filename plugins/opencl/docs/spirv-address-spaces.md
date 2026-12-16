# SPIR-V address spaces

Mojo's LLVM IR uses address space 0 for two things: `alloca` results and
generic pointers. LLVM's SPIR-V backend reads address space 0 as Function
storage and has a separate Generic space (4). The decision: the plugin adds
one LLVM module pass, `SPIRVAddressSpacePass`, at the start of the standard
optimization pipeline (`addPipelineStartPasses`). It keeps every `alloca` in
address space 0 and wraps it in an `addrspacecast` to 4. It then applies one
total type map to every type in the module: Mojo 0 becomes 4, 1 and 3 stay,
4 becomes 2, 5 becomes 0. Kernel pointer parameters become CrossWorkgroup
(1), with a cast to Generic at entry. Non-kernel functions take Generic
pointers and are never cloned per address space. Compiler-made constant
globals move to CrossWorkgroup, so their addresses can become Generic. The
pass rejects, with a diagnostic, every cast and storage class it cannot map.

## Address spaces

The following table gives the map. "Rule" names the section below that
applies it.

| Mojo space      | Mojo AS | LLVM/SPIR-V AS        | Rule                     |
|-----------------|---------|-----------------------|--------------------------|
| `GENERIC`       | 0       | 4 (Generic)           | 2; allocas stay 0 (1)    |
| `GLOBAL`        | 1       | 1 (CrossWorkgroup)    | 2, unchanged             |
| `SHARED`        | 3       | 3 (Workgroup)         | 2, unchanged             |
| `CONSTANT`      | 4       | 2 (UniformConstant)   | 2; not castable (6)      |
| `LOCAL`         | 5       | 0 (Function)          | 2                        |
| `alloca` result | 0       | 0 (Function)          | 1                        |
| Kernel pointer  | 0 or 1  | 1 (CrossWorkgroup)    | 3                        |
| Any other AS    | 2, 6-8+ | none                  | 6, rejected              |

GLOBAL and SHARED already line up; 0, 4 and 5 do not. The data layout in
`targets.mojo` has no `A` (alloca) component, so `LowerPOPToLLVM` emits
allocas in address space 0 without a cast. Its `G1` sets address space 1 as
the default for globals that LLVM passes create.

## Where the pass runs

`buildLLVMOptimizationPipeline` first asks the backend whether it owns the
whole pipeline (`buildLLVMPipeline`); if not, the O3 and O0 pipelines both
call `addPipelineStartPasses` before `InferFunctionAttrsPass` and every
other pass. NVPTX uses this hook. The Metal pass runs elsewhere:
`MetalBackend` owns the pipeline and runs `MetalAIRPass` in a fixed
legalization sequence with no optimization at all. That place does not suit
SPIR-V, because owning the pipeline drops O3. The plugin's backend (a
`HostBackend` subclass) overrides `addPipelineStartPasses` to add the pass,
and `registerPipelinePasses` to name it `kgen-spirv-addrspace` for
`kgen-llvm-opt` lit tests.

Running first is required:

- Before optimization, an address-space-0 pointer that is not an `alloca`
  result is generic by construction, so the rewrite is a type map with no
  inference. After inlining and SROA its origin is harder to recover, which
  is why `MetalAIRPass` carries a large provenance propagator.
- The SPIR-V `TargetTransformInfo` reports Generic (4) as the flat space.
  An optimizer that saw generic pointers labeled 0 (Function) would reason
  about the wrong storage class.
- It covers every optimization level, since O0 calls the same hook.

## Rules

Each rule shows the IR before and after. Names are illustrative.

1. Allocas stay in Function storage. After each `alloca`, insert one
   `addrspacecast` to 4 and replace every use with it, except
   `llvm.lifetime.*` calls, which the LLVM verifier requires on the `alloca`
   itself (the same reason `LowerPOPToLLVM` strips casts for lifetime
   markers). SROA follows `addrspacecast` users of an alloca, so promotion
   still works. The last kernel below shows the IR.

2. One total type map applies to every type: pointer types, literal and
   identified structs, arrays, vectors (including vector of pointer) and
   function types. It covers function signatures, instruction result types,
   GEP source element types, allocated types (a pointer stored in a local
   slot), global value types and constants. The map is 0 to 4, 1 to 1, 3 to
   3, 4 to 2, 5 to 0; any other space is rejected (rule 6). Every pointer in
   this data layout is 64 bits wide, so remapping a pointer inside a struct
   never changes its layout, and a struct punned through memory stays
   consistent.

   ```llvm
   ; before
   %s = type { ptr, i64 }
   define internal ptr @f(ptr %p, ptr addrspace(5) %q)
   ; after
   %s.spv = type { ptr addrspace(4), i64 }
   define internal ptr addrspace(4) @f(ptr addrspace(4) %p, ptr %q)
   ```

3. Kernel pointer parameters become CrossWorkgroup. A kernel is a function
   with calling convention `spir_kernel`, the same test the backend uses for
   `OpEntryPoint`. A Mojo-generic (0) pointer parameter becomes
   `ptr addrspace(1)`, and an entry-block cast to 4 replaces its uses; a
   GLOBAL (1) parameter keeps its type. AMDGPU's
   `finalizeConvertedFunction` is analogous: it retypes only `byref` struct
   kernel arguments, then casts them to flat. The backend takes the
   parameter's storage class from its IR address space and copies that type
   into `OpFunctionParameter`, so the IR type is the ABI. Two consumers need
   specific spaces there:
   - The driver's `SpirvReflect` reads the parameter storage classes to
     tell buffer pointers from values, since `clGetKernelArgInfo` is not
     portable (PoCL answers `CL_KERNEL_ARG_INFO_NOT_AVAILABLE`), and binds
     each buffer with `clSetKernelArgMemPointerINTEL` as a CrossWorkgroup
     pointer.
   - The OpenCL runtimes' kernel ABI expects `global`, `local` or `constant`
     pointer arguments, as OpenCL C kernels have.

   Whether the OpenCL SPIR-V environment forbids a Generic kernel parameter
   is unverified, and `spirv-val` does not check it (see
   [Testing](#testing)).

   A kernel may also take a struct, array or vector by value. The lowering
   (`OpenCLLowering.cpp`) accepts an unpacked, non-empty struct or a
   non-empty array whose members are scalars, pointers, vectors of scalars,
   or such structs and arrays, and a vector of scalars. A scalar here is an
   integer or float other than Bool (`i1`), which becomes `OpTypeBool` and
   has no size to bind from host bytes, and a vector has 2, 3, 4, 8 or 16
   elements, OpenCL's sizes. The parameter keeps
   its LLVM aggregate type, and the backend emits it as an `OpTypeStruct` (or
   `OpTypeArray`) `OpFunctionParameter`. Rule 3 applies to every pointer
   inside it: a Mojo-generic (0) member becomes CrossWorkgroup (1) in the
   signature, a GLOBAL (1) member keeps its type, and the entry block
   rebuilds the value with rule 2's types, one `extractvalue`, cast and
   `insertvalue` per member. A changed aggregate becomes a literal type in
   the signature; the body keeps rule 2's type.

   ```llvm
   ; before
   %holder = type { i32, ptr }
   define spir_kernel void @k(%holder %h)
   ; after
   define spir_kernel void @k({ i32, ptr addrspace(1) } %h.cw) {
   entry:
     %0 = extractvalue { i32, ptr addrspace(1) } %h.cw, 0
     %1 = insertvalue %holder.spv poison, i32 %0, 0
     %2 = extractvalue { i32, ptr addrspace(1) } %h.cw, 1
     %3 = addrspacecast ptr addrspace(1) %2 to ptr addrspace(4)
     %h = insertvalue %holder.spv %1, ptr addrspace(4) %3, 1
   ```

   The host side must lay the bytes out the same way. The HAL's
   `enqueue_function` passes each argument as a pointer to its bytes and
   `size_of` of its device type under the device data layout, and the
   default encoder (`DeviceTypeEncoder.encode`) copies the Mojo struct bit
   for bit. The data layout in `targets.mojo` gives every scalar and pointer
   its own size as its alignment, so the struct has the natural layout: each
   member at the next multiple of its alignment, the size rounded up to the
   largest member alignment. OpenCL C gives an unpacked struct the same
   layout (OpenCL C 3.0, "Alignment of Types"), and `SpirvReflect` sizes the
   `OpTypeStruct` parameter with that rule, so the driver can check the
   HAL's size against it. A packed struct would differ, so the lowering
   refuses it.

   A pointer inside a struct reaches the kernel without
   `clSetKernelArgMemPointerINTEL`, so the runtime cannot see it. At
   `M_driver_function_load` the driver sets
   `CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL`, then the `HOST` and
   `SHARED` flags, on every kernel with such a parameter. The device flag
   is required. The host and shared flags cover pointers to host USM, which
   `alloc_pinned` returns, or to shared USM; their failures are tolerated
   because the device tests put only device memory inside structs. Both
   runtimes accept the device flag.

   ```llvm
   ; before
   define spir_kernel void @k(ptr %a)
   ; after
   define spir_kernel void @k(ptr addrspace(1) %a.cw) {
   entry:
     %a = addrspacecast ptr addrspace(1) %a.cw to ptr addrspace(4)
   ```

4. Globals are classified by structure (address space and `constant`),
   never by name. See [Globals and shared memory](#globals-and-shared-memory).
5. Calls and constants are remapped with their callees and operands. Direct
   calls to defined functions take the remapped callee. Overloaded
   intrinsics with pointer operands (`llvm.memcpy`, `llvm.memset`,
   `llvm.masked.load`, `llvm.ptrmask`) are re-declared for the new pointer
   types. Constant expressions (GEP on a global, `addrspacecast`,
   `ptrtoint`), `null`, `undef` and `poison` are rebuilt with remapped
   types: `llvm.memcpy.p0.p0.i64` becomes `llvm.memcpy.p4.p4.i64`. The
   exception is the alloca-bound intrinsics, such as `llvm.lifetime.*` and
   `llvm.dbg.declare`: they keep the `.p0` form and take the `alloca`
   itself, not its Generic cast (rule 1).

6. Casts are checked after mapping. A cast that maps to the same space is
   deleted. A chain such as `cast(cast(x))` whose result type is the type
   of `x` folds to `x`; this removes Mojo's LOCAL pattern (`alloca` then
   `addrspacecast` to 5), which maps to 0 then 0. A cast between Generic
   and Function, CrossWorkgroup or Workgroup stays, and the backend emits
   `OpPtrCastToGeneric` or `OpGenericCastToPtr`. Everything else is
   rejected; see [Rejections and diagnostics](#rejections-and-diagnostics).
7. A final check runs the LLVM verifier and checks the result
   structurally. Each address-space-0 value must be an `alloca`, a
   Generic-to-Function cast, a load whose result was a LOCAL (5) pointer
   before the map, or a GEP chain on one of these. Any other value in
   address space 0 is rejected. The check also confirms that no
   address-space-0 global remains, because the backend accepts one without
   a diagnostic, and that no space outside 0 to 4 remains.

The rewrite is a pure function of the type, so the implementation can build
each new function with `CloneFunctionInto` and a `ValueMapTypeRemapper`,
which also rebuilds constants. `MetalAIRPass` instead propagates through
worklists because Metal has no generic space and must infer each pointer's
space from its origin (see its comment on pointers loaded from an `alloca`
slot). Copy its structure, not its inference. Identified structs need new
named types, as the IR linker's type mapper does; this is unverified for
Mojo's struct naming, so check it on the `llvm` emission.

### Heap calls

Rule 8 handles the libc heap. The device has no heap, but the stdlib's GPU
paths reach `malloc` and `free` through no hook that a plugin can set. For
example, under `-D ASSERT=all` a checked index builds its failure message
from `String` values, and their destructor calls `free`. The pass matches
these functions by name, on external declarations only:

- A call to `malloc`, `aligned_alloc`, `calloc` or `realloc` becomes
  `llvm.trap` followed by `unreachable`, so the kernel aborts where it would
  allocate.
- A call to `free` is deleted, because its pointer can only come from an
  allocation that trapped.
- The declarations are deleted in the same step, before the rest of the
  rewrite.

Rejection 6 still applies to every other external declaration with a
pointer in its signature.

### Abort

Rule 9 makes an abort observable. LLVM's SPIR-V backend emits nothing for
`llvm.trap`, so `call @llvm.trap(); unreachable` becomes a bare
`OpUnreachable`, which is undefined behavior rather than an abort. Mojo's
`abort()` is `llvm.trap`, and a failing `debug_assert` and rule 8's heap
traps both reach it. The pass replaces every call to `llvm.trap`,
`llvm.debugtrap` and `llvm.ubsantrap` with
`store volatile i8 0, ptr addrspace(4) null`, then `unreachable` if the block
does not already end with one. Null is a defined address outside address
space 0 and the store is volatile, so LLVM keeps it. Rule 9 runs after the
rest of the rewrite, so rule 8's traps are lowered the same way.

Observed behaviour (open finding). The store is only partly observable,
because each runtime compiles the SPIR-V again with its own optimizer:

- Intel runtime, Arc B580: a direct `abort()` in a kernel fails the launch.
  `DeviceContext` raised `HALError(code=-13): failed to execute function:
  Out of memory`. The runtime returned an OpenCL code the driver maps to
  `M_DRIVER_STATUS_OUT_OF_MEMORY` (`CL_OUT_OF_RESOURCES` for a device
  fault, by inference from the mapping; the HAL has no device-fault
  status). The driver now prints the raw OpenCL code to stderr, which that
  run predates. A
  failing `debug_assert` in the same kernel shape is a silent pass: the
  kernel runs past the assertion. The optimized LLVM IR still holds the
  store inside the noreturn assertion helper. The likely cause, inferred and
  not observed, is that the runtime's compiler drops that path; why it would
  keep the inline store of `abort()` but not the helper's is not
  established.
- PoCL CPU device: both a direct `abort()` and a failing `debug_assert` are
  silent passes, as reported by the run that tried them; no log of it was
  kept. The likely cause, inferred and not observed, is that PoCL's
  compiler treats the null store in its flat address space as undefined and
  folds the branch away.

So device assertions do not abort on either runtime today. The follow-up
design is a status word the abort writes through a hidden kernel argument
and the driver checks after each launch; until it lands, a kernel's
assertions are checked on the host side of a test, not on the device.

The pass also rejects constructs that device code has no use for:
`invoke` and `callbr`, `blockaddress`, and the special globals
`llvm.global_ctors`, `llvm.global_dtors`, `llvm.used` and
`llvm.compiler.used`, whose element types the type map would break.

## Escaped locals and helper functions

An escaped local needs nothing special: after rule 1, storing an `alloca`'s
address or passing it to a helper uses its Generic cast, which the backend
lowers as `OpPtrCastToGeneric` from Function storage.

Helper functions (any function that is not `spir_kernel`) take Generic
pointers. They are never cloned per address space. This is the OpenCL C 2.0
model: one body, Generic parameters, and a cast at each call site that
passes a specific pointer. It is sound because every space that Mojo uses
generically (Function, CrossWorkgroup, Workgroup) casts to Generic. The one
exception is UniformConstant, which does not cast to Generic (rule 6), but a
UniformConstant value only exists where Mojo typed it CONSTANT, and then the
helper's parameter is CONSTANT too and maps to 2, so no cast is needed.

The cost is speed, not correctness: Generic loads may be slower than
specific ones on Intel GPUs. Optimization does not undo it, because Mojo's
O3 pipeline does not run `InferAddressSpaces` and the SPIR-V code generator
runs it only for shaders. Design question 3 covers this.

## Globals and shared memory

The pass classifies a global by its address space and whether it is
`constant`, not by its name: an address-space-0 `constant` global moves to
address space 1, and an address-space-0 mutable global is rejected. The
following table lists the globals a Mojo device module contains and where
each goes.

| Global                                 | Mojo AS | SPIR-V AS   |
|----------------------------------------|---------|-------------|
| Constant, initialized (examples below) | 0       | 1, constant |
| Mutable                                | 0       | rejected    |
| SHARED `stack_allocation`              | 3       | 3           |
| CONSTANT `stack_allocation`            | 4       | rejected    |
| Extern pointer symbol                  | any     | rejected    |

- Address-space-0 constant globals come from several lowerings. The
  `global_constant[value]()` builtin lowers through `pop.global_constant`
  to a global named `global_constant`. String literals and interpreter
  memory blobs become `static_string_<hash>` and `memory_blob_<hash>`
  globals, and strings take address space 0 explicitly. Each has an
  initializer, and its address is taken as a plain `ptr`. The pass
  recreates it as an `addrspace(1) constant` global and replaces uses with
  a constant `addrspacecast` to 4, so it can flow anywhere a Generic
  pointer flows. UniformConstant (2) is the alternative; design question 1.
- An initializer that holds a pointer to another global is a constant
  expression, so the type map remaps it with the global it names. A
  pointer to a global the pass rejects is rejected too.
- An address-space-0 global is not invalid to the backend: `llc` accepts
  it and silently gives each function that uses it its own
  `OpVariable Function` copy. That is why the pass moves or rejects every
  one, and why rule 7 checks that none remains.
- Shared memory. On a GPU target, `stack_allocation[AddressSpace.shared]`
  emits `pop.global_alloc` with memory type `gpu_shared`; the lowering
  names it `<kernel>.<name>_<n>._gpu_shared_mem` and creates an internal
  `[N x T]` global in address space 3, addressed as `ptr addrspace(3)`. It
  keeps its space, and keeps its `undef` or `poison` initializer, which
  passes `spirv-val` (see [Design questions](#design-questions)). The backend's
  `sharedMemoryAddressSpace()` returns 3.
- CONSTANT `stack_allocation` creates an uninitialized address-space-4
  global. OpenCL has no way to write constant memory from a kernel, so the
  pass rejects it until a use exists.
- External pointer symbols (for example dynamic shared memory) are rejected.
  Dynamic shared memory is not implemented: the driver returns
  `M_DRIVER_STATUS_UNSUPPORTED` for `shared_mem_bytes > 0`. In OpenCL it would
  be a `local` kernel argument with a host-set size, so SHARED (3) kernel
  parameters are rejected too (rejection 5) until that design exists.
- LOCAL `stack_allocation` is an `alloca` plus a cast to 5, not a global;
  rules 1 and 6 turn it back into a plain Function pointer.

## Rejections and diagnostics

The pass collects every problem, prints one line per problem in the form
`spirv-addrspace: <function>: <value>: <reason>`, then fails with
`report_fatal_error`, the pattern `MetalVerifier` uses. It rejects:

1. Any pointer type in an address space outside 0 to 5, or Mojo's
   SHARED_CLUSTER (7) and BUFFER_RESOURCE (8), anywhere in the module.
2. A cast to or from UniformConstant other than 2 to 2. The backend's
   `selectAddrSpaceCast` has no lowering for it and fails at instruction
   selection without naming the source.
3. A cast between two specific spaces: Workgroup to CrossWorkgroup,
   CrossWorkgroup to Function, and the reverses. The backend would lower it
   through Generic, and `OpGenericCastToPtr` returns null when the space
   does not match, so the result is statically null.
4. `inttoptr` to a space the map does not cover. `inttoptr` to Generic,
   CrossWorkgroup or Workgroup is allowed.
5. A kernel parameter that is SHARED (3), CONSTANT (4) or LOCAL (5), or
   that has `byval` or `byref`; a by-value aggregate holding a pointer in
   one of those spaces; and a vector of pointers. SHARED waits for the
   dynamic shared memory design. A by-value aggregate of scalars and
   Mojo-generic or GLOBAL pointers is allowed (rule 3). The lowering rejects
   Bool (`i1`) arguments, members and vector elements, vectors whose length
   is not 2, 3, 4, 8 or 16, packed and empty structs, empty arrays, and
   members of any other type before the pass runs, with a Mojo source
   location.
6. A call to an external declaration (not an intrinsic) whose signature has
   a pointer: OpenCL builtins encode the address space in the mangled name,
   so changing the type would call the wrong overload. Pointer-free builtins
   such as `_Z7barrierj` and `_Z12get_local_idj` are untouched.
7. Indirect calls, a function's address used as data, and inline assembly
   with pointer operands.
8. The globals the previous section marks as rejected.

## The four kernels

Each subsection shows the pointer types before the pass (as in the `llvm`
emission) and after it (as in `llvm-opt`, before any further folding).

### Vector add with a bounds check

```llvm
; before
define spir_kernel void @vadd(ptr %a, ptr %b, ptr %c, i64 %n) {
  %pa = getelementptr float, ptr %a, i64 %i
  %x = load float, ptr %pa
; after
define spir_kernel void @vadd(ptr addrspace(1) %a.cw, ptr addrspace(1) %b.cw,
                              ptr addrspace(1) %c.cw, i64 %n) {
entry:
  %a = addrspacecast ptr addrspace(1) %a.cw to ptr addrspace(4)
  %pa = getelementptr float, ptr addrspace(4) %a, i64 %i
  %x = load float, ptr addrspace(4) %pa
```

The bounds check (`icmp ult i64 %i, %n`) and the id builtins have no
pointers and do not change.

### Shared-memory block sum with barriers

```llvm
; before and after: the shared array keeps address space 3
@block_sum.smem_0._gpu_shared_mem = internal addrspace(3) global [256 x float]
declare void @_Z7barrierj(i32) #0          ; #0 = { convergent }
; before
define spir_kernel void @block_sum(ptr %in, ptr %out) #0 {
  %s = getelementptr float, ptr addrspace(3) @block_sum.smem_0..., i64 %t
  store float %v, ptr addrspace(3) %s
  call void @_Z7barrierj(i32 3) #0         ; under a uniform if, and in a loop
; after: only the parameters change, as in vadd
define spir_kernel void @block_sum(ptr addrspace(1) %in.cw,
                                   ptr addrspace(1) %out.cw) #0 {
```

The pass changes no control flow and no call without pointers, so the
barrier under the `if` and the barrier in the loop stay where they are.
`convergent` is set before this pass (the plugin's `isConvergentOp` feeds
`InferFunctionAttrs`, and a global POP pattern marks the declaration, as the
Metal lowering does). `CloneFunctionInto` keeps function and call-site
attributes and the calling convention, so `convergent` and `spir_kernel`
survive; the test checks both in `llvm` and `llvm-opt`.

### Constant-table reader

The kernel reads its table through `global_constant[table]()`, which
yields the address-space-0 constant global named `global_constant`.

```llvm
; before
@global_constant = internal constant [8 x i32] [...]
  %p = getelementptr [8 x i32], ptr @global_constant, i64 0, i64 %k
  %v = load i32, ptr %p
; after
@global_constant = internal addrspace(1) constant [8 x i32] [...]
  %p = getelementptr [8 x i32],
       ptr addrspace(4) addrspacecast (ptr addrspace(1) @global_constant
                                       to ptr addrspace(4)),
       i64 0, i64 %k
  %v = load i32, ptr addrspace(4) %p
```

### Local array escaping into a helper

```llvm
; before
define spir_kernel void @esc(ptr %out) {
  %arr = alloca [8 x float]
  call void @llvm.lifetime.start.p0(ptr %arr)
  call void @fill(ptr %arr, i64 8)
define internal void @fill(ptr %p, i64 %n)
; after
define spir_kernel void @esc(ptr addrspace(1) %out.cw) {
  %arr = alloca [8 x float]                     ; Function storage
  %arr.g = addrspacecast ptr %arr to ptr addrspace(4)
  call void @llvm.lifetime.start.p0(ptr %arr)   ; stays on the alloca
  call void @fill(ptr addrspace(4) %arr.g, i64 8)
define internal void @fill(ptr addrspace(4) %p, i64 %n)
```

## Alternatives considered

- Run after optimization, or in `buildLLVMPipeline` like Metal. Rejected:
  see [Where the pass runs](#where-the-pass-runs).
- Clone helpers per address space. Rejected for M4a: it multiplies
  functions, needs `MetalAIRPass`-style inference, and buys only speed.
  `InferAddressSpaces` recovers most of it more cheaply after inlining
  (design question 3), but it cannot specialize the Generic parameters of a
  helper that is not inlined.
- Rely on the backend's legalizer for casts. Rejected: it fails at
  instruction selection on what it cannot lower, without a source location,
  and does not fix kernel parameters or module-scope globals in space 0.
- Emit 4 for generic in `LowerPOPToLLVM`. Rejected: it is shared compiler
  code outside the plugin, and the change would touch every target.

## Testing

1. Lit tests on hand-written IR: one per rule, and one per rejection, each
   checking the diagnostic text. Each runs `kgen-llvm-opt -O0` on a
   `spirv64` module, which resolves the plugin backend and runs the pass as
   a start pass (see
   [Deviations in the implementation](#deviations-in-the-implementation)).
2. The codegen test (`max/test/test_opencl_spirv_codegen.mojo`), on the
   `llvm-opt` emission of each kernel:
   - no `addrspace(5)`, `addrspace(7)` or `addrspace(8)`;
   - each `define spir_kernel` has only `ptr addrspace(1)` pointer
     parameters;
   - every `alloca` has no `addrspace(` suffix (Function storage);
   - helpers such as `@fill` take `ptr addrspace(4)`;
   - the constant table is an `addrspace(1) constant` global and the shared
     array an `addrspace(3)` global;
   - `_Z7barrierj` and each call to it are `convergent`.
3. The asm emission has `OpEntryPoint Kernel`, `OpPtrCastToGeneric` where
   expected, and `OpControlBarrier` inside the `if` and the loop. The
   codegen test also checks that each kernel's `OpFunctionParameter`
   pointer types are CrossWorkgroup pointers.
4. `spirv-val --target-env spv1.4` exited 0 on the codegen test's first five
   modules; the struct-argument kernel's module has not been run through it.
   This is a structural check only: it applies no OpenCL environment rules, and
   a Generic kernel parameter passes it under `spv1.4`, and under `opencl2.2` on
   a SPIR-V 1.2 emission. Item 3 and the runtimes check the ABI.

## Design questions

`llc`, `opt` and `spirv-val` on hand-written IR confirmed four points the
design relies on:

- SROA promotes an `alloca` whose only uses go through its Generic cast.
- An `undef` or `poison` initializer on the address-space-3 global passes
  `spirv-val`.
- A cast from UniformConstant to Generic fails instruction selection.
- The backend declares `GenericPointer` for every Generic use.

The design answered five questions:

1. Where do compiler-made constant tables live? Options: CrossWorkgroup
   `constant` globals (castable to Generic, but they need OpenCL program-scope
   global variables), or UniformConstant (the OpenCL 1.2 place, but never
   castable, so a table pointer passed to a helper fails). Answer:
   CrossWorkgroup. A kernel that reads a program-scope CrossWorkgroup table
   through a Generic pointer (`Target/test/fixtures/generic_table.ll`) passes
   on both runtimes; `GenericPointerKernelLoadsAndRuns` in
   `Target:OpenCLDriverPluginTest` launches it.
2. Can the runtimes take `GenericPointer`? The first test kernel used only
   the capabilities Kernel, Addresses, Int64 and Linkage, and this design
   adds `GenericPointer`, which the backend declares whenever a Generic type
   appears. Answer: yes; the same kernel builds and runs on both
   runtimes. Generic address space support is an optional OpenCL 3.0 feature
   (`CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT`, true on both devices), so
   `bundle_load` queries it and refuses a module that declares
   `GenericPointer` on a device without it, rather than failing at launch.
3. Should the plugin run `InferAddressSpaces` to turn Generic accesses back
   into specific ones? Answer: not yet. Add it later, measured, after
   inlining; it needs a later hook than `addPipelineStartPasses`.
4. Diagnostics use `report_fatal_error`, like `MetalVerifier`; the compiler
   installs no LLVM diagnostic handler, so the user sees no Mojo source
   location. Answer: accepted for M4a, with source locations as follow-up
   work.
5. GPU `print` passes format strings to `printf`, which the backend requires
   in UniformConstant. Answer: no device `printf`; rule 6 rejects it, and the
   stdlib's internal messages are dropped (see the deviations below).

## Deviations in the implementation

The implementation differs from the sections above in these ways:

- Lit tests run `kgen-llvm-opt -O0` on a `spirv64` module instead of
  `-passes=kgen-spirv-addrspace`. At O0 the backend's start-of-pipeline hook
  runs the pass, followed only by the always-inliner.
- Rule 7 also accepts a Function-storage value that is a phi, select,
  freeze or call result, a non-kernel parameter, or a null or undef
  constant. The total type map produces these only from Mojo LOCAL (5)
  pointers.
- Rejection 6 applies to calls. The pass deletes an external pointer-typed
  declaration that has no uses.
- `llvm.*` globals keep their address space. Only their types are mapped.
- The stdlib plugin sets `printf_emit_fn` to a hook that drops the message.
  The stdlib's failed-assertion and buffer-overflow paths call `_printf`
  even when they are not taken, so without the hook no kernel that can
  assert compiles. User `print()` is still a compile-time error, and
  OpenCL `printf` is never called.
- The stdlib plugin sets `_handles_debug_assert` and a no-op
  `debug_assert_emit_fn`. The generic failed-assertion path formats its
  message through `_printf`, which recurses into `debug_assert`. With the
  hook, a failed assertion drops its message and calls `abort()`.
- Rule 9 (abort) is new, because the backend drops `llvm.trap`.
- `invoke`, `callbr`, `blockaddress` and the `llvm.global_ctors`,
  `llvm.global_dtors`, `llvm.used` and `llvm.compiler.used` globals are
  rejected. They are not in the original rejection list.
- Rule 8 (heap calls) is new: allocations trap and `free` is deleted, where
  the design had rejection 6 reject them. With rule 9, the trap is the
  volatile null store. A `gpu_malloc_fn` and
  `gpu_free_fn` stdlib hook would let a plugin make this choice without a
  special case in the pass.

## References

Checked at `e078c631c97`. `OC/` is `Mojo/lib/Compiler/ObjectCompiler/`,
`Metal/` is `OC/Target/max_license/Metal/`, and `SPIRV/` is LLVM's
`llvm/lib/Target/SPIRV/`.

- `AddressSpace` in `Mojo/stdlib/std/memory/address_space.mojo`: the
  `GENERIC`, `GLOBAL`, `SHARED`, `CONSTANT`, `LOCAL`, `SHARED_CLUSTER` and
  `BUFFER_RESOURCE` aliases, spaces 0, 1, 3, 4, 5, 7, 8.
- `unsafe_stack_allocation` in `Mojo/stdlib/std/memory/stack_allocation.mojo`:
  GPU branch; SHARED and CONSTANT as `pop.global_alloc`; LOCAL.
- `Mojo/lib/KGENToLLVM/LowerPOPToLLVM.cpp`: `materializeLLVMAlloca` (alloca
  space and cast), `LowerPOPToLLVMPass::lowerPOPPointerBitcast` (bitcast to
  `addrspacecast`), `ConvertPOPGlobalAlloc` (shared globals),
  `ConvertPOPGlobalConstant` (constants in space 0),
  `ConvertExternPointerSymbol` (extern pointer symbols).
- `OC/LLVMPassesPipeline.cpp`: `buildO3Pipeline` and `buildO0Pipeline` add
  start passes at O3 and O0; `buildLLVMOptimizationPipeline` calls
  `buildLLVMPipeline` first.
- `TargetBackend` in `Mojo/include/Mojo/Compiler/Target/TargetBackend.h`:
  backend hooks `sharedMemoryAddressSpace`, `buildLLVMPipeline`,
  `addPipelineStartPasses` and `registerPipelinePasses`.
- `NVPTXBackend::addPipelineStartPasses` in
  `OC/Target/max_license/NVPTX/NVPTXBackend.cpp`: NVPTX start passes.
- `MetalBackend::buildLLVMPipeline` in `Metal/MetalBackend.cpp`: Metal owns
  its pipeline.
- `Metal/LLVM/Transforms/MetalAIRPass.cpp`:
  `InterproceduralAddressSpacePropagationUpdater` (propagator), its
  `runWorklistPass` (alloca and loaded-pointer handling),
  `transformModuleForMetal` (driver), `MetalAIRPass::run`.
- `MetalVerifierPass::run` in `Metal/LLVM/Transforms/MetalVerifier.cpp`:
  `report_fatal_error`.
- `TargetLowering` in `Mojo/lib/Target/TargetLowering.h`: lowering hooks
  `isConvergentOp`, `markExportedKernel` and `isExportedKernel`.
- `AMDGPULowering` in
  `Mojo/lib/KGENToLLVM/Target/max_license/AMDGPU/AMDGPULowering.cpp`: kernel
  convention in `markExportedKernel`; `byref` cast pattern in
  `finalizeConvertedFunction`.
- `CallGraph::doAnalysis` in `Mojo/lib/Transforms/InferFunctionAttrs.cpp`,
  `createAIRFunction` in
  `Mojo/lib/KGENToLLVM/Target/max_license/Metal/MetalLowering.cpp`:
  convergence.
- `plugins/opencl/max/mojo/max/_plugin/opencl/targets.mojo`: the
  comment above the targets, and the `triple` and `data_layout` of
  `_bmg_g21_target`.
- `HexagonBackend` and `M_KGEN_getTargetBackend` in
  `plugins/dragonfly/Mojo/lib/Compiler/ObjectCompiler/Target/Hexagon/`
  `HexagonBackend.cpp`: plugin backend and entry point.
- `SPIRVAS::AddressSpace` in `llvm/include/llvm/Support/SPIRVAddrSpace.h`:
  SPIR-V spaces.
- `isGenericCastablePtr` in `SPIRV/SPIRVUtils.h`: spaces castable to Generic.
- `SPIRVInstructionSelector::selectAddrSpaceCast` in
  `SPIRV/SPIRVInstructionSelector.cpp`: cast selection; anything else fails.
- `isEntryPoint` in `SPIRV/SPIRVUtils.cpp`: `spir_kernel` is an entry point.
- `SPIRV/SPIRVCallLowering.cpp`: `getArgSPIRVType` takes the parameter type
  from the IR; `SPIRVCallLowering::lowerFormalArguments` gives it to
  `OpFunctionParameter`.
- `Mojo/lib/KGENToLLVM/LLVMLoweringUtils.cpp`:
  `InterpreterMemoryConverter::getOrCreateGlobal` makes the `static_string_`
  and `memory_blob_` globals; `lowerStringToGlobalConstant` put strings in
  space 0. It was removed after `e078c631c97`.
- `global_constant` in `Mojo/stdlib/std/builtin/globals.mojo`.
- The `Generic` `StorageClassOperand` in `SPIRV/SPIRVSymbolicOperands.td`,
  `RequirementHandler::initAvailableCapabilitiesForOpenCL` in
  `SPIRV/SPIRVModuleAnalysis.cpp`: Generic needs `GenericPointer`, available
  for OpenCL.
- `addPrintfRequirements` in `SPIRV/SPIRVModuleAnalysis.cpp`: `printf`
  strings in UniformConstant.
- `SPIRVTTIImpl::getFlatAddressSpace` in `SPIRV/SPIRVTargetTransformInfo.h`:
  flat space is Generic.
- `SPIRVPassConfig::addISelPrepare` in `SPIRV/SPIRVTargetMachine.cpp`:
  `InferAddressSpaces` only for shaders.
- `AllocaSlices::SliceBuilder::visitAddrSpaceCastInst` in
  `llvm/lib/Transforms/Scalar/SROA.cpp`: SROA follows `addrspacecast`.
