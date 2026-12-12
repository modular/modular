// RUN: mo-opt %s --mo-symbolic-optimize | FileCheck %s

// An si64 arg_max or arg_min over a static axis that fits in 32 bits computes
// an si32 index and casts it back.

// CHECK-LABEL: mo.graph @argMax
// CHECK:       %[[N:.*]] = mo.reduce.arg_max(%{{.*}}) [axis = 1] : (!mo.tensor<[4, 16], bf16>) -> !mo.tensor<[4, 1], si32>
// CHECK-NEXT:  %[[I:.*]] = mo.cast(%[[N]]) : (!mo.tensor<[4, 1], si32>) -> !mo.tensor<[4, 1], si64>
// CHECK-NEXT:  mo.output %[[I]]
mo.graph @argMax(%x: !mo.tensor<[4, 16], bf16>) -> !mo.tensor<[4, 1], si64> {
  %i = mo.reduce.arg_max(%x) [axis = 1] : (!mo.tensor<[4, 16], bf16>) -> !mo.tensor<[4, 1], si64>
  mo.output %i : !mo.tensor<[4, 1], si64>
}

// CHECK-LABEL: mo.graph @argMinOuterAxis
// CHECK:       mo.reduce.arg_min(%{{.*}}) [axis = 0] : (!mo.tensor<[16, 4], f32>) -> !mo.tensor<[1, 4], si32>
// CHECK-NEXT:  mo.cast
mo.graph @argMinOuterAxis(%x: !mo.tensor<[16, 4], f32>) -> !mo.tensor<[1, 4], si64> {
  %i = mo.reduce.arg_min(%x) [axis = 0] : (!mo.tensor<[16, 4], f32>) -> !mo.tensor<[1, 4], si64>
  mo.output %i : !mo.tensor<[1, 4], si64>
}

// A dynamic axis, an axis longer than INT32_MAX and an si32 result are left
// alone.
// CHECK-LABEL: mo.graph @argMaxDynamicAxis
// CHECK:       mo.reduce.arg_max{{.*}} -> !mo.tensor<[4, 1], si64>
// CHECK-NOT:   mo.cast
mo.graph @argMaxDynamicAxis<N>(%x: !mo.tensor<[4, N], f32>) -> !mo.tensor<[4, 1], si64> {
  %i = mo.reduce.arg_max(%x) [axis = 1] : (!mo.tensor<[4, N], f32>) -> !mo.tensor<[4, 1], si64>
  mo.output %i : !mo.tensor<[4, 1], si64>
}

// CHECK-LABEL: mo.graph @argMaxHugeAxis
// CHECK:       mo.reduce.arg_max{{.*}} -> !mo.tensor<[1, 1], si64>
// CHECK-NOT:   mo.cast
mo.graph @argMaxHugeAxis(%x: !mo.tensor<[1, 2147483648], f32>) -> !mo.tensor<[1, 1], si64> {
  %i = mo.reduce.arg_max(%x) [axis = 1] : (!mo.tensor<[1, 2147483648], f32>) -> !mo.tensor<[1, 1], si64>
  mo.output %i : !mo.tensor<[1, 1], si64>
}

// CHECK-LABEL: mo.graph @argMinSi32
// CHECK:       mo.reduce.arg_min{{.*}} -> !mo.tensor<[1, 4], si32>
// CHECK-NOT:   mo.cast
mo.graph @argMinSi32(%x: !mo.tensor<[16, 4], f32>) -> !mo.tensor<[1, 4], si32> {
  %i = mo.reduce.arg_min(%x) [axis = 0] : (!mo.tensor<[16, 4], f32>) -> !mo.tensor<[1, 4], si32>
  mo.output %i : !mo.tensor<[1, 4], si32>
}
