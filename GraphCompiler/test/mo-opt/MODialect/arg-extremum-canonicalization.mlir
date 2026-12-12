// RUN: mo-opt %s --canonicalize | FileCheck %s

// An arg_max or arg_min over a length-1 axis is a broadcast zero.

// CHECK-LABEL: mo.graph @argMaxUnitAxis
// CHECK:       %[[ZERO:.*]] = mo.constant <#M.dense_array<0> : !M.array<1xsi64>> : !mo.tensor<[1], si64>
// CHECK:       %[[R:.*]] = mo.static.broadcast_to(%[[ZERO]]) : !mo.tensor<[1], si64> -> !mo.tensor<[4, 1], si64>
// CHECK-NOT:   mo.reduce.arg_max
// CHECK:       mo.output %[[R]]
mo.graph @argMaxUnitAxis(%x: !mo.tensor<[4, 1], f32>) -> !mo.tensor<[4, 1], si64> {
  %i = mo.reduce.arg_max(%x) [axis = 1] : (!mo.tensor<[4, 1], f32>) -> !mo.tensor<[4, 1], si64>
  mo.output %i : !mo.tensor<[4, 1], si64>
}

// CHECK-LABEL: mo.graph @argMinUnitAxisSi32
// CHECK:       mo.static.broadcast_to({{.*}}) : !mo.tensor<[1], si32> -> !mo.tensor<[1, 8], si32>
// CHECK-NOT:   mo.reduce.arg_min
mo.graph @argMinUnitAxisSi32(%x: !mo.tensor<[1, 8], bf16>) -> !mo.tensor<[1, 8], si32> {
  %i = mo.reduce.arg_min(%x) [axis = 0] : (!mo.tensor<[1, 8], bf16>) -> !mo.tensor<[1, 8], si32>
  mo.output %i : !mo.tensor<[1, 8], si32>
}

// A parametric dimension broadcasts statically.
// CHECK-LABEL: mo.graph @argMaxUnitAxisParametric
// CHECK:       mo.static.broadcast_to({{.*}}) : !mo.tensor<[1], si64> -> !mo.tensor<[M, 1], si64>
// CHECK-NOT:   mo.reduce.arg_max
mo.graph @argMaxUnitAxisParametric<M>(%x: !mo.tensor<[M, 1], f32>) -> !mo.tensor<[M, 1], si64> {
  %i = mo.reduce.arg_max(%x) [axis = 1] : (!mo.tensor<[M, 1], f32>) -> !mo.tensor<[M, 1], si64>
  mo.output %i : !mo.tensor<[M, 1], si64>
}

// An unknown dimension, and a longer axis, are left alone.
// CHECK-LABEL: mo.graph @argMaxUnitAxisUnknown
// CHECK:       mo.reduce.arg_max
mo.graph @argMaxUnitAxisUnknown(%x: !mo.tensor<[?, 1], f32>) -> !mo.tensor<[?, 1], si64> {
  %i = mo.reduce.arg_max(%x) [axis = 1] : (!mo.tensor<[?, 1], f32>) -> !mo.tensor<[?, 1], si64>
  mo.output %i : !mo.tensor<[?, 1], si64>
}

// CHECK-LABEL: mo.graph @argMaxLongAxis
// CHECK:       mo.reduce.arg_max
mo.graph @argMaxLongAxis(%x: !mo.tensor<[4, 2], f32>) -> !mo.tensor<[4, 1], si64> {
  %i = mo.reduce.arg_max(%x) [axis = 1] : (!mo.tensor<[4, 2], f32>) -> !mo.tensor<[4, 1], si64>
  mo.output %i : !mo.tensor<[4, 1], si64>
}
