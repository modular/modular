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

// -----

// `MatmulTranspBPattern` follows the option too. Folding a transposed constant
// weight into `transpose_b` stores it as [N, K], so with the option off the
// transpose stays, to run once in the init block.

module attributes {mo.device_info_mapping = {gpu = #M.device_info<"gpu", "cuda", "sm_90a", "", k_major_matmul_weights = false>}} {
// CHECK-LABEL: mo.graph @kMajorOffTransposedWeight
// CHECK:         %[[WT:.*]] = mo.transpose
// CHECK:         mo.matmul(%arg0, %[[WT]]) : (!mo.tensor<[2, 2], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:0, {layout = #mo.layout<KN>}>)
mo.graph @kMajorOffTransposedWeight(%a: !mo.tensor<[2, 2], f32, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0> {
  %w = mo.constant <#M.dense_array<1.0, 2.0, 3.0, 4.0, 5.0, 6.0> : !M.array<6xf32>> : !mo.tensor<[3, 2], f32, gpu:0>
  %perm = mo.constant <#M.dense_array<1, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %wt = mo.transpose(%w, %perm) : (!mo.tensor<[3, 2], f32, gpu:0>, !mo.tensor<[2], si64>) -> !mo.tensor<[2, 3], f32, gpu:0>
  %y = mo.matmul(%a, %wt) : (!mo.tensor<[2, 2], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0>
  mo.output %y : !mo.tensor<[2, 3], f32, gpu:0>
}
}

// -----

// A computed weight folds whatever the option: its transpose would run on
// every execution.

module attributes {mo.device_info_mapping = {gpu = #M.device_info<"gpu", "cuda", "sm_90a", "", k_major_matmul_weights = false>}} {
// CHECK-LABEL: mo.graph @kMajorOffTransposedActivation
// CHECK-NOT:     mo.transpose
// CHECK:         %[[R:.*]] = mo.rebind
// CHECK-SAME:    #mo.layout<NK>
// CHECK:         mo.matmul(%arg0, %[[R]]) [transpose_b = true]
mo.graph @kMajorOffTransposedActivation(%a: !mo.tensor<[2, 2], f32, gpu:0>, %x: !mo.tensor<[3, 2], f32, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0> {
  %act = mo.add(%x, %x) : !mo.tensor<[3, 2], f32, gpu:0>
  %perm = mo.constant <#M.dense_array<1, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %actt = mo.transpose(%act, %perm) : (!mo.tensor<[3, 2], f32, gpu:0>, !mo.tensor<[2], si64>) -> !mo.tensor<[2, 3], f32, gpu:0>
  %y = mo.matmul(%a, %actt) : (!mo.tensor<[2, 2], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0>
  mo.output %y : !mo.tensor<[2, 3], f32, gpu:0>
}
}

// -----

module attributes {mo.device_info_mapping = {gpu = #M.device_info<"gpu", "cuda", "sm_90a", "">}} {
// CHECK-LABEL: mo.graph @kMajorByDefaultTransposedWeight
// CHECK-NOT:     mo.transpose
// CHECK:         %[[R:.*]] = mo.rebind
// CHECK-SAME:    #mo.layout<NK>
// CHECK:         mo.matmul(%arg0, %[[R]]) [transpose_b = true]
mo.graph @kMajorByDefaultTransposedWeight(%a: !mo.tensor<[2, 2], f32, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0> {
  %w = mo.constant <#M.dense_array<1.0, 2.0, 3.0, 4.0, 5.0, 6.0> : !M.array<6xf32>> : !mo.tensor<[3, 2], f32, gpu:0>
  %perm = mo.constant <#M.dense_array<1, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %wt = mo.transpose(%w, %perm) : (!mo.tensor<[3, 2], f32, gpu:0>, !mo.tensor<[2], si64>) -> !mo.tensor<[2, 3], f32, gpu:0>
  %y = mo.matmul(%a, %wt) : (!mo.tensor<[2, 2], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0>
  mo.output %y : !mo.tensor<[2, 3], f32, gpu:0>
}
}
