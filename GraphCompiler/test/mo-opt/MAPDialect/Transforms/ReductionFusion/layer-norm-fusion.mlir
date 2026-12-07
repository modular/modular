// RUN: mo-opt %s --mogg-import-packages --mo-tmp-decompose-composites --mo-to-map --map-fuse-kernels | FileCheck %s

// layer_norm fuses into one rowwise kernel, whether it is the composite or
// written out with two means.

// The decomposed composite: one Welford fold, then a map phase.
// CHECK-LABEL: mo.graph @layerNorm
// CHECK:       map.iter.rowwise<[8, 128], axis = 1>
// CHECK:         map.iter.reduce @builtin_kernels.monoids.Welford
// CHECK:         map.iter.map
// CHECK-NOT:   map.iter.
// CHECK:       mo.output
mo.graph @layerNorm(%x: !mo.tensor<[8, 128], bf16>, %g: !mo.tensor<[128], bf16>, %b: !mo.tensor<[128], bf16>, %eps: !mo.tensor<[], f32>) -> !mo.tensor<[8, 128], bf16> {
  %y = mo.composite.reduce.layer_norm(%x, %g, %b, %eps) : (!mo.tensor<[8, 128], bf16>, !mo.tensor<[128], bf16>, !mo.tensor<[128], bf16>, !mo.tensor<[], f32>) -> !mo.tensor<[8, 128], bf16>
  mo.output %y : !mo.tensor<[8, 128], bf16>
}

// A layer norm written out as a framework spells it: the mean, the mean of
// the squared difference, then the scaled difference. Two folds, the second
// reading the first, then a map phase.
// CHECK-LABEL: mo.graph @writtenOut
// CHECK:       map.iter.rowwise<[8, 128], axis = 1>
// CHECK:         map.iter.reduce @builtin_kernels.monoids.ReduceSum
// CHECK:         map.iter.reduce @builtin_kernels.monoids.ReduceSum
// CHECK:         map.iter.map
// CHECK-NOT:   map.iter.
// CHECK:       mo.output
mo.graph @writtenOut(%x: !mo.tensor<[8, 128], f32>, %g: !mo.tensor<[128], f32>, %b: !mo.tensor<[128], f32>) -> !mo.tensor<[8, 128], f32> {
  %len = mo.constant <#M.dense_array<128.0> : tensor<1xf32>> : !mo.tensor<[], f32>
  %lenb = mo.static.broadcast_to(%len) : !mo.tensor<[], f32> -> !mo.tensor<[8, 1], f32>
  %eps = mo.constant <#M.dense_array<1.0e-05> : tensor<1xf32>> : !mo.tensor<[], f32>
  %epsb = mo.static.broadcast_to(%eps) : !mo.tensor<[], f32> -> !mo.tensor<[8, 1], f32>
  %sum = mo.reduce.add(%x) : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 1], f32>
  %mean = mo.div(%sum, %lenb) : !mo.tensor<[8, 1], f32>
  %meanb = mo.static.broadcast_to(%mean) : !mo.tensor<[8, 1], f32> -> !mo.tensor<[8, 128], f32>
  %d = mo.sub(%x, %meanb) : !mo.tensor<[8, 128], f32>
  %sq = mo.mul(%d, %d) : !mo.tensor<[8, 128], f32>
  %sqsum = mo.reduce.add(%sq) : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 1], f32>
  %var = mo.div(%sqsum, %lenb) : !mo.tensor<[8, 1], f32>
  %ve = mo.add(%var, %epsb) : !mo.tensor<[8, 1], f32>
  %inv = mo.rsqrt(%ve) : !mo.tensor<[8, 1], f32>
  %invb = mo.static.broadcast_to(%inv) : !mo.tensor<[8, 1], f32> -> !mo.tensor<[8, 128], f32>
  %n = mo.mul(%d, %invb) : !mo.tensor<[8, 128], f32>
  %gb = mo.static.broadcast_to(%g) : !mo.tensor<[128], f32> -> !mo.tensor<[8, 128], f32>
  %s = mo.mul(%n, %gb) : !mo.tensor<[8, 128], f32>
  %bb = mo.static.broadcast_to(%b) : !mo.tensor<[128], f32> -> !mo.tensor<[8, 128], f32>
  %y = mo.add(%s, %bb) : !mo.tensor<[8, 128], f32>
  mo.output %y : !mo.tensor<[8, 128], f32>
}
