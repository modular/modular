// RUN: mo-opt %s --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_lib" --mo-to-map | FileCheck %s

// A reduction with a registered monoid lowers to a `map.iter.rowwise`: one
// fold over the input, then a per-row store of each output field. The axis is
// the one input dimension that becomes 1.

// CHECK-LABEL: mo.graph @sumInnerAxis
// CHECK-SAME:  (%[[X:.*]]: !mo.tensor<[8, 128], f32>)
// CHECK:       %[[R:.*]] = map.iter.rowwise<[8, 128], axis = 1>
// CHECK-NEXT:  inputs  (%[[X]]: !mo.tensor<[8, 128], f32>)
// CHECK-NEXT:  outputs (%[[OUT:.*]]: !mo.tensor<[8, 1], f32>)
// CHECK-NEXT:  row     (%[[ROW:.*]]: !map.index<2>) -> !mo.tensor<[8, 1], f32> {
// CHECK-NEXT:    %[[ACC:.*]] = map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%[[I:.*]]: !map.index<2>) -> f32 {
// CHECK-NEXT:      %[[V:.*]] = map.load %[[X]][%[[I]]] : !mo.tensor<[8, 128], f32>
// CHECK-NEXT:      map.yield %[[V]] : f32
// CHECK-NEXT:    }
// CHECK-NEXT:    map.store %[[OUT]][%[[ROW]]] = %[[ACC]] : !mo.tensor<[8, 1], f32>
// CHECK-NEXT:  } {fusionInfo = #{{.*}}}
// CHECK-NEXT:  mo.output %[[R]]
mo.graph @sumInnerAxis(%x: !mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 1], f32> {
  %r = mo.reduce.add(%x) : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 1], f32>
  mo.output %r : !mo.tensor<[8, 1], f32>
}

// A non-inner axis, with symbolic dims.
// CHECK-LABEL: mo.graph @maxOuterAxis
// CHECK:       map.iter.rowwise<[M, N], axis = 0>
// CHECK:       outputs (%[[OUT2:.*]]: !mo.tensor<[1, N], f32>)
// CHECK:       map.iter.reduce @builtin_kernels.monoids.ReduceMax index ({{.*}}: !map.index<2>) -> f32 {
mo.graph @maxOuterAxis<M, N>(%x: !mo.tensor<[M, N], f32>) -> !mo.tensor<[1, N], f32> {
  %r = mo.reduce.max(%x) : (!mo.tensor<[M, N], f32>) -> !mo.tensor<[1, N], f32>
  mo.output %r : !mo.tensor<[1, N], f32>
}

// A middle axis of a rank-3 tensor.
// CHECK-LABEL: mo.graph @minMiddleAxis
// CHECK:       map.iter.rowwise<[2, 16, 4], axis = 1>
// CHECK:       row     ({{.*}}: !map.index<3>) -> !mo.tensor<[2, 1, 4], f16> {
mo.graph @minMiddleAxis(%x: !mo.tensor<[2, 16, 4], f16>) -> !mo.tensor<[2, 1, 4], f16> {
  %r = mo.reduce.min(%x) : (!mo.tensor<[2, 16, 4], f16>) -> !mo.tensor<[2, 1, 4], f16>
  mo.output %r : !mo.tensor<[2, 1, 4], f16>
}

// A product on an outer axis, in bf16: the fold and the store keep bf16.
// CHECK-LABEL: mo.graph @productOuterAxis
// CHECK:       map.iter.rowwise<[16, 4], axis = 0>
// CHECK:       outputs (%[[OUT5:.*]]: !mo.tensor<[1, 4], bf16>)
// CHECK:       %[[ACC5:.*]] = map.iter.reduce @builtin_kernels.monoids.ReduceProduct index ({{.*}}: !map.index<2>) -> bf16 {
// CHECK:       map.store %[[OUT5]][{{.*}}] = %[[ACC5]] : !mo.tensor<[1, 4], bf16>
mo.graph @productOuterAxis(%x: !mo.tensor<[16, 4], bf16>) -> !mo.tensor<[1, 4], bf16> {
  %r = mo.reduce.mul(%x) : (!mo.tensor<[16, 4], bf16>) -> !mo.tensor<[1, 4], bf16>
  mo.output %r : !mo.tensor<[1, 4], bf16>
}

// The fold also carries the extremum ArgMax compares, which the op does not
// return: only the index field is stored.
// CHECK-LABEL: mo.graph @argMax
// CHECK:       %[[R4:.*]] = map.iter.rowwise<[4, 16], axis = 1>
// CHECK:       outputs (%[[OI:.*]]: !mo.tensor<[4, 1], si64>)
// CHECK:       %{{.*}}, %[[IDXS:.*]] = map.iter.reduce @builtin_kernels.monoids.ArgMax index ({{.*}}: !map.index<2>) -> (bf16, si64) {
// CHECK:       map.yield {{.*}} : bf16
// CHECK:       map.store %[[OI]][{{.*}}] = %[[IDXS]] : !mo.tensor<[4, 1], si64>
// CHECK-NEXT:  } {fusionInfo
// CHECK:       mo.output %[[R4]]
mo.graph @argMax(%x: !mo.tensor<[4, 16], bf16>) -> !mo.tensor<[4, 1], si64> {
  %i = mo.reduce.arg_max(%x) [axis = 1] : (!mo.tensor<[4, 16], bf16>) -> !mo.tensor<[4, 1], si64>
  mo.output %i : !mo.tensor<[4, 1], si64>
}

// The index dtype follows the result.
// CHECK-LABEL: mo.graph @argMinSi32
// CHECK:       map.iter.rowwise<[16, 4], axis = 0>
// CHECK:       map.iter.reduce @builtin_kernels.monoids.ArgMin index ({{.*}}: !map.index<2>) -> (f32, si32) {
mo.graph @argMinSi32(%x: !mo.tensor<[16, 4], f32>) -> !mo.tensor<[1, 4], si32> {
  %i = mo.reduce.arg_min(%x) [axis = 0] : (!mo.tensor<[16, 4], f32>) -> !mo.tensor<[1, 4], si32>
  mo.output %i : !mo.tensor<[1, 4], si32>
}

// CHECK-LABEL: mo.graph @meanVar
// CHECK:       %[[R:.*]]:3 = map.iter.rowwise<[4, 16], axis = 1>
// CHECK:       %[[COUNT:.*]], %[[MEAN:.*]], %[[M2:.*]] = map.iter.reduce @builtin_kernels.monoids.Welford index ({{.*}}: !map.index<2>) -> (f32, f32, f32) {
// CHECK:       map.store %{{.*}}[%{{.*}}] = %[[COUNT]]
// CHECK-NEXT:  map.store %{{.*}}[%{{.*}}] = %[[MEAN]]
// CHECK-NEXT:  map.store %{{.*}}[%{{.*}}] = %[[M2]]
// CHECK:       mo.output %[[R]]#0, %[[R]]#1, %[[R]]#2
mo.graph @meanVar(%x: !mo.tensor<[4, 16], f32>) -> (!mo.tensor<[4, 1], f32>, !mo.tensor<[4, 1], f32>, !mo.tensor<[4, 1], f32>) {
  %count, %mean, %m2 = mo.reduce.mean_var(%x) : (!mo.tensor<[4, 16], f32>) -> (!mo.tensor<[4, 1], f32>, !mo.tensor<[4, 1], f32>, !mo.tensor<[4, 1], f32>)
  mo.output %count, %mean, %m2 : !mo.tensor<[4, 1], f32>, !mo.tensor<[4, 1], f32>, !mo.tensor<[4, 1], f32>
}
