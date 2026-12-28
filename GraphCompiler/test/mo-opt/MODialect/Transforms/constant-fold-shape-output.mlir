// UNSUPPORTED: asan
// RUN: mo-opt --mo-constant-fold --mlir-print-ir-before=cse %s 2>&1 | FileCheck %s --check-prefix=CLONE
// RUN: mo-opt --mo-constant-fold %s | FileCheck %s

// A shape can't be a graph output, so the cloned subgraph returns it as a
// tensor whose extent is the rank of the tensor the shape came from.
// CLONE-LABEL: mo.graph @shape_output_constant_subgraphs() -> !mo.tensor<[2], si64>
// CLONE:       %[[SH:.*]] = mo.shape.from_tensor
// CLONE:       %[[T:.*]] = mo.shape.to_tensor(%[[SH]]) -> !mo.tensor<[2], si64>
// CLONE:       mo.output %[[T]] : !mo.tensor<[2], si64>

// CHECK-LABEL: mo.graph @shape_output
// CHECK-NEXT:  kgen.param.declare S: !mosh.ape = <[4, 6]>
// CHECK-NEXT:  mo.output %arg0
mo.graph @shape_output(%x: !mo.tensor<[4, 3], f32>) -> !mo.tensor<[4, 3], f32> {
  %c = mo.constant <#M.dense_array<2, 3> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %d = mo.add(%c, %c) : !mo.tensor<[2], si64>
  %sh = mo.shape.from_tensor(%d) : (!mo.tensor<[2], si64>) -> !mosh.ape
  mosh.param.from_value S : !mosh.ape = %sh
  mo.output %x : !mo.tensor<[4, 3], f32>
}
