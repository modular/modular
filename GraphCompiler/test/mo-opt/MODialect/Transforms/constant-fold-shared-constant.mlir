// UNSUPPORTED: asan
// RUN: mo-opt --mo-constant-fold=iterations=1 %s | FileCheck %s

// Two computations that share only a constant fold in one iteration, although
// their outputs together are larger than the size a folded subgraph may reach.

// CHECK-LABEL: mo.graph @shared_constant
// CHECK-NOT: mo.exp
// CHECK-NOT: mo.cos
// CHECK: mo.output
mo.graph @shared_constant() -> (!mo.tensor<[16], f32>, !mo.tensor<[16], f32>) {
  %c = mo.constant <#M.dense_array<0.5> : tensor<1xf32>> : !mo.tensor<[1], f32>
  %0 = mo.static.broadcast_to(%c) : !mo.tensor<[1], f32> -> !mo.tensor<[16], f32>
  %1 = mo.exp(%0) : !mo.tensor<[16], f32>
  %2 = mo.static.broadcast_to(%c) : !mo.tensor<[1], f32> -> !mo.tensor<[16], f32>
  %3 = mo.cos(%2) : !mo.tensor<[16], f32>
  mo.output %1, %3 : !mo.tensor<[16], f32>, !mo.tensor<[16], f32>
}
