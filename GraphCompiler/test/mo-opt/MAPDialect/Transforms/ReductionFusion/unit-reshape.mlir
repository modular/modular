// RUN: mo-opt %s --mo-tmp-decompose-composites --canonicalize | mo-opt --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_pkg" --mo-to-map --map-fuse-kernels --canonicalize --cse --map-rlicm --cse --map-rcse | FileCheck %s

// RoPE in its sub form, x1 * cos - x2 * sin, after the normalized row gains a
// leading unit dim: the rope joins the norm's kernel at a reshape of the
// phase's index, every read of the normalized row comes from one shared
// cache, and the reshape moves after the kernel.
// CHECK-LABEL: mo.graph @subRopeAfterUnsqueeze
// CHECK:       %[[R:.*]] = map.iter.rowwise<[8, 4, 128], axis = 2>
// CHECK:         map.iter.reduce
// CHECK:         %[[C:.*]] = map.iter.cache index (%{{.*}}: !map.index<3>) -> bf16 {
// CHECK:         } {shared = true}
// CHECK:         map.iter.map index (%[[J:.*]]: !map.index<3>) {
// CHECK:           %[[I:.*]] = map.index.reshape<#map.index.reshape.spec<[1, 8, 4, 128] -> [8, 4, 128]>> (%[[J]])
// CHECK:           map.index.concat.select<#map.index.concat.spec<[1, 8, 4, 64], [1, 8, 4, 64] -> [1, 8, 4, 128], axis = 3>> (%[[I]])
// CHECK:             map.iter.cache.load %[[C]][%[[J]]] :
// CHECK:             map.iter.cache.load %[[C]][%[[J]]] offset(64)
// CHECK:             map.iter.cache.load %[[C]][%[[J]]] offset(-64)
// CHECK:             map.iter.cache.load %[[C]][%[[J]]] :
// CHECK:           map.store %{{.*}}[%[[J]]]
// CHECK-NOT:   map.iter.elementwise
// CHECK:       %[[V:.*]] = mo.static.reshape(%[[R]]) : !mo.tensor<[8, 4, 128], bf16> -> !mo.tensor<[1, 8, 4, 128], bf16>
// CHECK:       mo.output %[[V]]
mo.graph @subRopeAfterUnsqueeze(%x: !mo.tensor<[8, 4, 128], bf16>, %w: !mo.tensor<[128], bf16>, %cos: !mo.tensor<[1, 8, 4, 64], bf16>, %sin: !mo.tensor<[1, 8, 4, 64], bf16>) -> !mo.tensor<[1, 8, 4, 128], bf16> {
  %n = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[8, 4, 128], bf16>, !mo.tensor<[128], bf16>) -> !mo.tensor<[8, 4, 128], bf16>
  %r = mo.static.reshape(%n) : !mo.tensor<[8, 4, 128], bf16> -> !mo.tensor<[1, 8, 4, 128], bf16>
  %s1 = mo.constant <#M.dense_array<0, 0, 0, 0> : tensor<4xsi64>> : !mo.tensor<[4], si64>
  %s2 = mo.constant <#M.dense_array<0, 0, 0, 64> : tensor<4xsi64>> : !mo.tensor<[4], si64>
  %e1 = mo.constant <#M.dense_array<1, 8, 4, 64> : tensor<4xsi64>> : !mo.tensor<[4], si64>
  %e2 = mo.constant <#M.dense_array<1, 8, 4, 128> : tensor<4xsi64>> : !mo.tensor<[4], si64>
  %st = mo.constant <#M.dense_array<1, 1, 1, 1> : tensor<4xsi64>> : !mo.tensor<[4], si64>
  %x1 = mo.slice(%r, %s1, %e1, %st) : (!mo.tensor<[1, 8, 4, 128], bf16>, !mo.tensor<[4], si64>, !mo.tensor<[4], si64>, !mo.tensor<[4], si64>) -> !mo.tensor<[1, 8, 4, 64], bf16>
  %x2 = mo.slice(%r, %s2, %e2, %st) : (!mo.tensor<[1, 8, 4, 128], bf16>, !mo.tensor<[4], si64>, !mo.tensor<[4], si64>, !mo.tensor<[4], si64>) -> !mo.tensor<[1, 8, 4, 64], bf16>
  %a = mo.mul(%x2, %sin) : !mo.tensor<[1, 8, 4, 64], bf16>
  %b = mo.mul(%x1, %sin) : !mo.tensor<[1, 8, 4, 64], bf16>
  %c = mo.mul(%x1, %cos) : !mo.tensor<[1, 8, 4, 64], bf16>
  %lo = mo.sub(%c, %a) : !mo.tensor<[1, 8, 4, 64], bf16>
  %d = mo.mul(%x2, %cos) : !mo.tensor<[1, 8, 4, 64], bf16>
  %hi = mo.add(%b, %d) : !mo.tensor<[1, 8, 4, 64], bf16>
  %y = mo.concat[3] (%lo, %hi) : (!mo.tensor<[1, 8, 4, 64], bf16>, !mo.tensor<[1, 8, 4, 64], bf16>) -> !mo.tensor<[1, 8, 4, 128], bf16>
  mo.output %y : !mo.tensor<[1, 8, 4, 128], bf16>
}

// Rotate-half after the same unit dim: one kernel, and the partner element
// comes from the shared cache.
// CHECK-LABEL: mo.graph @rotateHalfAfterUnsqueeze
// CHECK:       %[[R:.*]] = map.iter.rowwise<[8, 4, 128], axis = 2>
// CHECK:         %[[C:.*]] = map.iter.cache
// CHECK:         } {shared = true}
// CHECK:         map.iter.map index (%[[J:.*]]: !map.index<3>) {
// CHECK:           map.index.concat.select
// CHECK:             map.iter.cache.load %[[C]][%[[J]]] offset(64)
// CHECK:             map.iter.cache.load %[[C]][%[[J]]] offset(-64)
// CHECK-NOT:   map.iter.elementwise
// CHECK:       %[[V:.*]] = mo.static.reshape(%[[R]])
// CHECK:       mo.output %[[V]]
mo.graph @rotateHalfAfterUnsqueeze(%x: !mo.tensor<[8, 4, 128], bf16>, %w: !mo.tensor<[128], bf16>, %cos: !mo.tensor<[1, 8, 4, 128], bf16>, %sin: !mo.tensor<[1, 8, 4, 128], bf16>) -> !mo.tensor<[1, 8, 4, 128], bf16> {
  %n = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[8, 4, 128], bf16>, !mo.tensor<[128], bf16>) -> !mo.tensor<[8, 4, 128], bf16>
  %r = mo.static.reshape(%n) : !mo.tensor<[8, 4, 128], bf16> -> !mo.tensor<[1, 8, 4, 128], bf16>
  %s1 = mo.constant <#M.dense_array<0, 0, 0, 0> : tensor<4xsi64>> : !mo.tensor<[4], si64>
  %s2 = mo.constant <#M.dense_array<0, 0, 0, 64> : tensor<4xsi64>> : !mo.tensor<[4], si64>
  %e1 = mo.constant <#M.dense_array<1, 8, 4, 64> : tensor<4xsi64>> : !mo.tensor<[4], si64>
  %e2 = mo.constant <#M.dense_array<1, 8, 4, 128> : tensor<4xsi64>> : !mo.tensor<[4], si64>
  %st = mo.constant <#M.dense_array<1, 1, 1, 1> : tensor<4xsi64>> : !mo.tensor<[4], si64>
  %x1 = mo.slice(%r, %s1, %e1, %st) : (!mo.tensor<[1, 8, 4, 128], bf16>, !mo.tensor<[4], si64>, !mo.tensor<[4], si64>, !mo.tensor<[4], si64>) -> !mo.tensor<[1, 8, 4, 64], bf16>
  %x2 = mo.slice(%r, %s2, %e2, %st) : (!mo.tensor<[1, 8, 4, 128], bf16>, !mo.tensor<[4], si64>, !mo.tensor<[4], si64>, !mo.tensor<[4], si64>) -> !mo.tensor<[1, 8, 4, 64], bf16>
  %nx2 = mo.negative(%x2) : !mo.tensor<[1, 8, 4, 64], bf16>
  %rot = mo.concat[3] (%nx2, %x1) : (!mo.tensor<[1, 8, 4, 64], bf16>, !mo.tensor<[1, 8, 4, 64], bf16>) -> !mo.tensor<[1, 8, 4, 128], bf16>
  %p = mo.mul(%r, %cos) : !mo.tensor<[1, 8, 4, 128], bf16>
  %q = mo.mul(%rot, %sin) : !mo.tensor<[1, 8, 4, 128], bf16>
  %y = mo.add(%p, %q) : !mo.tensor<[1, 8, 4, 128], bf16>
  mo.output %y : !mo.tensor<[1, 8, 4, 128], bf16>
}

// Any elementwise consumer joins through a unit dim, not only a rope.
// CHECK-LABEL: mo.graph @mulAfterUnsqueeze
// CHECK:       %[[R:.*]] = map.iter.rowwise<[8, 4, 128], axis = 2>
// CHECK:         map.iter.map index (%[[J:.*]]: !map.index<3>) {
// CHECK:           %[[I:.*]] = map.index.reshape<#map.index.reshape.spec<[1, 8, 4, 128] -> [8, 4, 128]>> (%[[J]])
// CHECK:           map.load %{{.*}}[%[[I]]] : !mo.tensor<[1, 8, 4, 128], bf16>
// CHECK:           map.store %{{.*}}[%[[J]]]
// CHECK-NOT:   map.iter.elementwise
// CHECK:       %[[V:.*]] = mo.static.reshape(%[[R]]) : !mo.tensor<[8, 4, 128], bf16> -> !mo.tensor<[1, 8, 4, 128], bf16>
// CHECK:       mo.output %[[V]]
mo.graph @mulAfterUnsqueeze(%x: !mo.tensor<[8, 4, 128], bf16>, %w: !mo.tensor<[128], bf16>, %s: !mo.tensor<[1, 8, 4, 128], bf16>) -> !mo.tensor<[1, 8, 4, 128], bf16> {
  %n = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[8, 4, 128], bf16>, !mo.tensor<[128], bf16>) -> !mo.tensor<[8, 4, 128], bf16>
  %r = mo.static.reshape(%n) : !mo.tensor<[8, 4, 128], bf16> -> !mo.tensor<[1, 8, 4, 128], bf16>
  %y = mo.mul(%r, %s) : !mo.tensor<[1, 8, 4, 128], bf16>
  mo.output %y : !mo.tensor<[1, 8, 4, 128], bf16>
}

// Dropping a unit dim joins the same way.
// CHECK-LABEL: mo.graph @mulAfterSqueeze
// CHECK:       %[[R:.*]] = map.iter.rowwise<[8, 1, 128], axis = 2>
// CHECK:         map.iter.map index (%[[J:.*]]: !map.index<3>) {
// CHECK:           map.index.reshape<#map.index.reshape.spec<[8, 128] -> [8, 1, 128]>> (%[[J]])
// CHECK-NOT:   map.iter.elementwise
// CHECK:       %[[V:.*]] = mo.static.reshape(%[[R]]) : !mo.tensor<[8, 1, 128], bf16> -> !mo.tensor<[8, 128], bf16>
// CHECK:       mo.output %[[V]]
mo.graph @mulAfterSqueeze(%x: !mo.tensor<[8, 1, 128], bf16>, %w: !mo.tensor<[128], bf16>, %s: !mo.tensor<[8, 128], bf16>) -> !mo.tensor<[8, 128], bf16> {
  %n = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[8, 1, 128], bf16>, !mo.tensor<[128], bf16>) -> !mo.tensor<[8, 1, 128], bf16>
  %r = mo.static.reshape(%n) : !mo.tensor<[8, 1, 128], bf16> -> !mo.tensor<[8, 128], bf16>
  %y = mo.mul(%r, %s) : !mo.tensor<[8, 128], bf16>
  mo.output %y : !mo.tensor<[8, 128], bf16>
}

// A reshape that merges dims isn't a unit dim: the consumer stays a kernel of
// its own.
// CHECK-LABEL: mo.graph @mulAfterMerge
// CHECK:       %[[R:.*]] = map.iter.rowwise<[8, 4, 128], axis = 2>
// CHECK:       map.iter.elementwise<[32, 128]>
// CHECK-NEXT:  inputs (%[[R]]
mo.graph @mulAfterMerge(%x: !mo.tensor<[8, 4, 128], bf16>, %w: !mo.tensor<[128], bf16>, %s: !mo.tensor<[32, 128], bf16>) -> !mo.tensor<[32, 128], bf16> {
  %n = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[8, 4, 128], bf16>, !mo.tensor<[128], bf16>) -> !mo.tensor<[8, 4, 128], bf16>
  %r = mo.static.reshape(%n) : !mo.tensor<[8, 4, 128], bf16> -> !mo.tensor<[32, 128], bf16>
  %y = mo.mul(%r, %s) : !mo.tensor<[32, 128], bf16>
  mo.output %y : !mo.tensor<[32, 128], bf16>
}

// Nor does a transpose.
// CHECK-LABEL: mo.graph @mulAfterTranspose
// CHECK:       %[[R:.*]] = map.iter.rowwise<[8, 4, 128], axis = 2>
// CHECK:       map.iter.elementwise<[4, 8, 128]>
// CHECK-NEXT:  inputs (%[[R]]
mo.graph @mulAfterTranspose(%x: !mo.tensor<[8, 4, 128], bf16>, %w: !mo.tensor<[128], bf16>, %s: !mo.tensor<[4, 8, 128], bf16>) -> !mo.tensor<[4, 8, 128], bf16> {
  %n = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[8, 4, 128], bf16>, !mo.tensor<[128], bf16>) -> !mo.tensor<[8, 4, 128], bf16>
  %perm = mo.constant <#M.dense_array<1, 0, 2> : tensor<3xsi64>> : !mo.tensor<[3], si64>
  %t = mo.transpose(%n, %perm) : (!mo.tensor<[8, 4, 128], bf16>, !mo.tensor<[3], si64>) -> !mo.tensor<[4, 8, 128], bf16>
  %y = mo.mul(%t, %s) : !mo.tensor<[4, 8, 128], bf16>
  mo.output %y : !mo.tensor<[4, 8, 128], bf16>
}
