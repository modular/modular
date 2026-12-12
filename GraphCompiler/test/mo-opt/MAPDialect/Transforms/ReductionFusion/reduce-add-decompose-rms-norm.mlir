// RUN: mo-opt %s --mo-pattern-fusion --mo-decompose-composites --canonicalize | mo-opt --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_pkg" --mo-to-map --map-fuse-kernels | FileCheck %s

// A small reduce.add decomposes into slices and adds, which fuse into the fold
// of the rms_norm that reads them: one rowwise kernel reads the slices. Past
// the decompose bound (extent 9), the reduce.add stays its own rowwise kernel.

// CHECK-LABEL: mo.graph @extent2
// CHECK:       map.iter.rowwise
// CHECK:         map.index.slice
// CHECK-NOT:   map.iter.rowwise
// CHECK-NOT:   map.iter.elementwise
// CHECK:       mo.output
mo.graph @extent2(%x: !mo.tensor<[2, 2, 3], f32>, %w: !mo.tensor<[3], f32>) -> !mo.tensor<[2, 1, 3], f32> {
  %reduced = mo.reduce.add(%x) : (!mo.tensor<[2, 2, 3], f32>) -> !mo.tensor<[2, 1, 3], f32>
  %bf16 = mo.cast(%reduced) : (!mo.tensor<[2, 1, 3], f32>) -> !mo.tensor<[2, 1, 3], bf16>
  %f32 = mo.cast(%bf16) : (!mo.tensor<[2, 1, 3], bf16>) -> !mo.tensor<[2, 1, 3], f32>
  %y = mo.composite.reduce.rms_norm(%f32, %w) {epsilon = #M.dense_array<0.00001> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[2, 1, 3], f32>, !mo.tensor<[3], f32>) -> !mo.tensor<[2, 1, 3], f32>
  mo.output %y : !mo.tensor<[2, 1, 3], f32>
}

// CHECK-LABEL: mo.graph @extent8
// CHECK:       map.iter.rowwise
// CHECK:         map.index.slice
// CHECK-NOT:   map.iter.rowwise
// CHECK-NOT:   map.iter.elementwise
// CHECK:       mo.output
mo.graph @extent8(%x: !mo.tensor<[1, 8, 3], f32>, %w: !mo.tensor<[3], f32>) -> !mo.tensor<[1, 1, 3], f32> {
  %reduced = mo.reduce.add(%x) : (!mo.tensor<[1, 8, 3], f32>) -> !mo.tensor<[1, 1, 3], f32>
  %bf16 = mo.cast(%reduced) : (!mo.tensor<[1, 1, 3], f32>) -> !mo.tensor<[1, 1, 3], bf16>
  %f32 = mo.cast(%bf16) : (!mo.tensor<[1, 1, 3], bf16>) -> !mo.tensor<[1, 1, 3], f32>
  %y = mo.composite.reduce.rms_norm(%f32, %w) {epsilon = #M.dense_array<0.00001> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[1, 1, 3], f32>, !mo.tensor<[3], f32>) -> !mo.tensor<[1, 1, 3], f32>
  mo.output %y : !mo.tensor<[1, 1, 3], f32>
}

// CHECK-LABEL: mo.graph @extent9
// CHECK:       map.iter.rowwise
// CHECK:       map.iter.rowwise
// CHECK:       mo.output
mo.graph @extent9(%x: !mo.tensor<[1, 9, 3], f32>, %w: !mo.tensor<[3], f32>) -> !mo.tensor<[1, 1, 3], f32> {
  %reduced = mo.reduce.add(%x) : (!mo.tensor<[1, 9, 3], f32>) -> !mo.tensor<[1, 1, 3], f32>
  %bf16 = mo.cast(%reduced) : (!mo.tensor<[1, 1, 3], f32>) -> !mo.tensor<[1, 1, 3], bf16>
  %f32 = mo.cast(%bf16) : (!mo.tensor<[1, 1, 3], bf16>) -> !mo.tensor<[1, 1, 3], f32>
  %y = mo.composite.reduce.rms_norm(%f32, %w) {epsilon = #M.dense_array<0.00001> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[1, 1, 3], f32>, !mo.tensor<[3], f32>) -> !mo.tensor<[1, 1, 3], f32>
  mo.output %y : !mo.tensor<[1, 1, 3], f32>
}
