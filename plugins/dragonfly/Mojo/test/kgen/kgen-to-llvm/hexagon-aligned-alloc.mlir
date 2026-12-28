// RUN: kgen-opt --lower-global-pop-to-llvm %s | FileCheck %s

// Verify that with the plugin loaded (via MODULAR_COMPILER_PLUGINS), the
// `ConvertPOPAlignedAllocHexagon` / `ConvertPOPAlignedFreeHexagon` patterns
// lower `pop.aligned_alloc` / `pop.aligned_free` to libc `memalign` / `free`
// on Hexagon.
//
// Uses `--lower-global-pop-to-llvm` directly rather than `--lower-to-llvm`:
// the pipeline registers `LowerGlobalPOPToLLVMPass` via
// `createLowerGlobalPOPToLLVM(nullptr)`, leaving the pass's `plugin` member
// null and crashing on Hexagon targets where `isPluginBackend` is true.

module attributes {
  M.target_info = #M.target<
    triple = "hexagon-unknown-unknown-elf",
    arch = "hexagonv68",
    features = "",
    data_layout = "e-m:e-p:32:32:32-a:0-n16:32-i64:64:64-i32:32:32-i16:16:16-i1:8:8-f32:32:32-f64:64:64-v32:32:32-v64:64:64-v512:512:512-v1024:1024:1024-v2048:2048:2048",
    simd_bit_width = 1024,
    index_bit_width = 32
  >,
  kgen.env = #kgen.env<{}>
} {
  // CHECK-LABEL: llvm.func @alloc_free
  llvm.func @alloc_free() {
    %size = kgen.param.constant: scalar<index> = <1>
    %align = kgen.param.constant: scalar<index> = <8>
    // CHECK: llvm.call @memalign
    // CHECK-NOT: KGEN_CompilerRT_AlignedAlloc
    %0 = pop.aligned_alloc %align, %size : <index>
    // CHECK: llvm.call @free
    // CHECK-NOT: KGEN_CompilerRT_AlignedFree
    pop.aligned_free %0 : <index>
    llvm.return
  }

  // COM: Declarations must carry the KGEN-allocator passthrough attributes so LLVM
  // COM: optimisation passes (heap-to-stack promotion, alias analysis) see the
  // COM: allocator shape even though the callee is libc-provided.
  // CHECK: llvm.func @memalign({{.*}}{llvm.allocalign}, {{.*}}) -> (!llvm.ptr {llvm.noalias})
  // CHECK-DAG: ["allockind", "41"]
  // COM: LLVM encodes `allocsize` as `(size_arg_idx << 32) | num_elts_arg_idx`
  // COM: with `0xFFFFFFFF` (-1) as the sentinel for an absent count arg; here
  // COM: `(1 << 32) | 0xFFFFFFFF == 8589934591` means size is arg 1, no count.
  // CHECK-DAG: ["allocsize", "{{[0-9]+}}"]
  // CHECK-DAG: ["alloc-family", "malloc"]

  // CHECK: llvm.func @free(!llvm.ptr {llvm.allocptr})
  // CHECK-DAG: ["allockind", "4"]
  // CHECK-DAG: ["alloc-family", "malloc"]
}
