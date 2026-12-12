// RUN: mo-opt --split-input-file %s --mo-infer-layouts --mo-pattern-fusion | FileCheck %s

// A constant matmul weight on an accelerator is stored as [N, K] unless the
// device's `#M.device_info` turns `k_major_matmul_weights` off.

module attributes {mo.device_info_mapping = {gpu = #M.device_info<"gpu", "cuda", "sm_90a", "">}} {
// CHECK-LABEL: mo.graph @kMajorByDefault
// CHECK:         %[[W:.*]] = mo.constant {{.*}} : !mo.tensor<[2, 3], f32, gpu:0, {layout = #mo.layout<KN>}>
// CHECK:         %[[WT:.*]] = mo.transpose(%[[W]], %{{.*}}) {{.*}} -> !mo.tensor<[3, 2], f32, gpu:0, {layout = #mo.layout<NK>}>
// CHECK:         mo.matmul(%arg0, %[[WT]])
mo.graph @kMajorByDefault(%a: !mo.tensor<[2, 2], f32, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0> {
  %w = mo.constant <#M.dense_array<1.0, 2.0, 3.0, 4.0, 5.0, 6.0> : !M.array<6xf32>> : !mo.tensor<[2, 3], f32, gpu:0>
  %y = mo.matmul(%a, %w) : (!mo.tensor<[2, 2], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0>
  mo.output %y : !mo.tensor<[2, 3], f32, gpu:0>
}
}

// -----

module attributes {mo.device_info_mapping = {gpu = #M.device_info<"gpu", "cuda", "sm_90a", "", k_major_matmul_weights = false>}} {
// CHECK-LABEL: mo.graph @kMajorOff
// CHECK-NOT:     mo.transpose
// CHECK:         mo.matmul(%arg0, %{{.*}}) : (!mo.tensor<[2, 2], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:0, {layout = #mo.layout<KN>}>)
mo.graph @kMajorOff(%a: !mo.tensor<[2, 2], f32, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0> {
  %w = mo.constant <#M.dense_array<1.0, 2.0, 3.0, 4.0, 5.0, 6.0> : !M.array<6xf32>> : !mo.tensor<[2, 3], f32, gpu:0>
  %y = mo.matmul(%a, %w) : (!mo.tensor<[2, 2], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0>
  mo.output %y : !mo.tensor<[2, 3], f32, gpu:0>
}
}
