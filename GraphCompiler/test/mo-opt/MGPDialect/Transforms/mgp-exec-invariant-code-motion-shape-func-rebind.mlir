// RUN: mo-opt %s --gc-pipeline=constant-fold=false -o %t.mlir --mlir-print-ir-after=mgp-exec-invariant-code-motion 2>&1 | FileCheck %s

// The shape function and mo.range move to init; the mo.add that consumes the
// rebound result stays in exec.
// CHECK-LABEL: mgp.model @range_shape_func_add
// CHECK: fusionInfo = #mogg.fusion<#mogg.fusion_leaf<"shapeof(mo.range)
// CHECK: fusionInfo = #mogg.fusion<#mogg.fusion_leaf<"mo.range
// CHECK: } execute (
// CHECK: fusionInfo = #mogg.fusion<#mogg.fusion_leaf<"mo.add

mo.graph @range_shape_func_add(%arg0: !mo.tensor<[8], f32>) -> !mo.tensor<[8], f32> {
  %0 = mo.constant <#M.dense_array<1.000000e+00> : tensor<f32>> : !mo.tensor<[], f32>
  %1 = mo.constant <#M.dense_array<0.000000e+00> : tensor<f32>> : !mo.tensor<[], f32>
  %2 = mo.constant <#M.dense_array<8.000000e+00> : !M.array<1xf32>> : !mo.tensor<[], f32>
  mo.invoke_shape_func["mo.range"]<() -> D0>(%1, %2, %0) [dataDeptTensors = [0 : i32, 1 : i32, 2 : i32]] : (!mo.tensor<[], f32>, !mo.tensor<[], f32>, !mo.tensor<[], f32>)
  %3 = mo.range(%1, %2, %0) : (!mo.tensor<[], f32>, !mo.tensor<[], f32>, !mo.tensor<[], f32>) -> !mo.tensor<[D0], f32>
  kgen.param.declare ERR: !mo.chain = <apply(:(!kgen.scalar<bool>) -> !mo.chain "mo.assert"{message = "rebind shape check failed" : !kgen.string}, identical(:scalar<si64> D0, 8))>
  %4 = mo.rebind(%3) : !mo.tensor<[D0], f32> -> !mo.tensor<[8], f32>
  %5 = mo.add(%4, %arg0) : !mo.tensor<[8], f32>
  mo.output %5 : !mo.tensor<[8], f32>
}
