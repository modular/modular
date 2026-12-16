// RUN: mo-opt %s --mo-pipeline | FileCheck %s

// The symbolic pass runs on the ops a decomposed rms_norm is made of, with
// exact folds only: a zero epsilon folds away, and the mean square stays a
// divide by N, as the hand-written kernel computes it, even when 1 / N is not
// exact in f32.

// CHECK-LABEL: mo.graph @zeroEpsilon
// CHECK-NOT:     mo.composite.reduce.rms_norm
// CHECK:         mo.reduce.add
// CHECK-NOT:     mo.add
// CHECK:         mo.rsqrt
// CHECK:         mo.output
mo.graph @zeroEpsilon(%x: !mo.tensor<[8, 128], f32>, %w: !mo.tensor<[128], f32>) -> !mo.tensor<[8, 128], f32> {
  %y = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<0.0> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[8, 128], f32>, !mo.tensor<[128], f32>) -> !mo.tensor<[8, 128], f32>
  mo.output %y : !mo.tensor<[8, 128], f32>
}

// CHECK-LABEL: mo.graph @meanKeepsDivide
// CHECK:         [[SUM:%.*]] = mo.reduce.add
// CHECK:         [[MEAN:%.*]] = mo.div([[SUM]],
// CHECK:         mo.add([[MEAN]],
// CHECK:         mo.rsqrt
mo.graph @meanKeepsDivide(%x: !mo.tensor<[8, 5376], f32>, %w: !mo.tensor<[5376], f32>) -> !mo.tensor<[8, 5376], f32> {
  %y = mo.composite.reduce.rms_norm(%x, %w) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[8, 5376], f32>, !mo.tensor<[5376], f32>) -> !mo.tensor<[8, 5376], f32>
  mo.output %y : !mo.tensor<[8, 5376], f32>
}
