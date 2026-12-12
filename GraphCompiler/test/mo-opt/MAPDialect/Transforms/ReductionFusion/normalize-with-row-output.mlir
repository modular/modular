// RUN: mo-opt %s --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_pkg" --mo-to-map --map-fuse-kernels | FileCheck %s

// A normalization that also writes its per-row statistic is one rowwise
// kernel: the fold, a row-level store of the statistic, and a map phase that
// writes the normalized row.
// CHECK-LABEL: mo.graph @normalizeAndRms
// CHECK:       %[[R:.*]]:2 = map.iter.rowwise<[64, 4096], axis = 1>
// CHECK:         map.iter.reduce @builtin_kernels.monoids.ReduceSum
// CHECK:         map.store %{{.*}}[%{{.*}}] = %{{.*}} : !mo.tensor<[64, 1], f32>
// CHECK:         map.iter.map index
// CHECK:           map.store %{{.*}}[%{{.*}}] = %{{.*}} : !mo.tensor<[64, 4096], bf16>
// CHECK-NOT:   map.iter.elementwise
// CHECK:       mo.output %[[R]]#1, %[[R]]#0
mo.graph @normalizeAndRms(%u: !mo.tensor<[64, 4096], bf16>, %inv: !mo.tensor<[1, 1], f32>, %tiny: !mo.tensor<[1, 1], f32>, %eps: !mo.tensor<[1, 1], f32>) -> (!mo.tensor<[64, 4096], bf16>, !mo.tensor<[64, 1], f32>) {
  %f = mo.cast(%u) : (!mo.tensor<[64, 4096], bf16>) -> !mo.tensor<[64, 4096], f32>
  %ff = mo.mul(%f, %f) : !mo.tensor<[64, 4096], f32>
  %s = mo.reduce.add(%ff) : (!mo.tensor<[64, 4096], f32>) -> !mo.tensor<[64, 1], f32>
  %invb = mo.static.broadcast_to(%inv) : !mo.tensor<[1, 1], f32> -> !mo.tensor<[64, 1], f32>
  %mean = mo.mul(%s, %invb) : !mo.tensor<[64, 1], f32>
  %tinyb = mo.static.broadcast_to(%tiny) : !mo.tensor<[1, 1], f32> -> !mo.tensor<[64, 1], f32>
  %m = mo.max(%mean, %tinyb) : !mo.tensor<[64, 1], f32>
  %rms = mo.sqrt(%m) : !mo.tensor<[64, 1], f32>
  %epsb = mo.static.broadcast_to(%eps) : !mo.tensor<[1, 1], f32> -> !mo.tensor<[64, 1], f32>
  %re = mo.add(%rms, %epsb) : !mo.tensor<[64, 1], f32>
  %reb = mo.static.broadcast_to(%re) : !mo.tensor<[64, 1], f32> -> !mo.tensor<[64, 4096], f32>
  %d = mo.div(%f, %reb) : !mo.tensor<[64, 4096], f32>
  %n = mo.cast(%d) : (!mo.tensor<[64, 4096], f32>) -> !mo.tensor<[64, 4096], bf16>
  mo.output %n, %rms : !mo.tensor<[64, 4096], bf16>, !mo.tensor<[64, 1], f32>
}

// The same with the scale applied before the division by the length.
// CHECK-LABEL: mo.graph @scaleByLength
// CHECK:       %[[S:.*]] = map.iter.rowwise<[64, 256], axis = 1>
// CHECK:         map.iter.reduce @builtin_kernels.monoids.ReduceSum
// CHECK:         map.iter.map index
// CHECK-NOT:   map.iter.elementwise
// CHECK:       mo.output %[[S]] :
mo.graph @scaleByLength(%p: !mo.tensor<[64, 256], f32>, %eps: !mo.tensor<[1, 1], f32>, %scale: !mo.tensor<[1, 1], f32>) -> !mo.tensor<[64, 256], bf16> {
  %pp = mo.mul(%p, %p) : !mo.tensor<[64, 256], f32>
  %s = mo.reduce.add(%pp) : (!mo.tensor<[64, 256], f32>) -> !mo.tensor<[64, 1], f32>
  %len = mo.sqrt(%s) : !mo.tensor<[64, 1], f32>
  %epsb = mo.static.broadcast_to(%eps) : !mo.tensor<[1, 1], f32> -> !mo.tensor<[64, 1], f32>
  %le = mo.add(%len, %epsb) : !mo.tensor<[64, 1], f32>
  %scaleb = mo.static.broadcast_to(%scale) : !mo.tensor<[1, 1], f32> -> !mo.tensor<[64, 256], f32>
  %sp = mo.mul(%scaleb, %p) : !mo.tensor<[64, 256], f32>
  %leb = mo.static.broadcast_to(%le) : !mo.tensor<[64, 1], f32> -> !mo.tensor<[64, 256], f32>
  %c = mo.div(%sp, %leb) : !mo.tensor<[64, 256], f32>
  %o = mo.cast(%c) : (!mo.tensor<[64, 256], f32>) -> !mo.tensor<[64, 256], bf16>
  mo.output %o : !mo.tensor<[64, 256], bf16>
}
