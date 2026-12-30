// COM: Test RMSNorm + FP8 dynamic quantization op fusion
// RUN: mo-opt %s --mo-pattern-fusion | FileCheck %s

mo.graph @rms_norm_quantize_dynamic_scaled_fp8<total_seq_len>(
  %input: !mo.tensor<[total_seq_len, 10], bf16, gpu:0>,
  %gamma: !mo.tensor<[10], bf16, gpu:0>
) -> (!mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>) {
  %norm = mo.composite.reduce.rms_norm(%input, %gamma) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = true} : (!mo.tensor<[total_seq_len, 10], bf16, gpu:0>, !mo.tensor<[10], bf16, gpu:0>) -> !mo.tensor<[total_seq_len, 10], bf16, gpu:0>
  %scale_ub = mo.constant <#M.dense_array<1.200000e+03> : tensor<f32>> : !mo.tensor<[], f32>
  %norm_quant:2 = mo.composite.quantize_dynamic_scaled_fp8(%norm, %scale_ub) {group_size_or_per_token = 10} : (!mo.tensor<[total_seq_len, 10], bf16, gpu:0>, !mo.tensor<[], f32>) -> (!mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>)
  mo.output %norm_quant#0, %norm_quant#1 : !mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>
}
// CHECK-LABEL: mo.graph @rms_norm_quantize_dynamic_scaled_fp8<total_seq_len>
// CHECK: mo.composite.rms_norm_fused_quantize_dynamic_scaled_fp8
// CHECK-SAME: {epsilon = #M.dense_array<9.99999997E-7> : tensor<f32>, weight_offset = #M.dense_array<0.000000e+00> : tensor<f32>}

mo.graph @rms_norm_quantize_dynamic_scaled_fp8_tokenwise<total_seq_len>(
  %input: !mo.tensor<[total_seq_len, 10], bf16, gpu:0>,
  %gamma: !mo.tensor<[10], bf16, gpu:0>
) -> (!mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>) {
  %norm = mo.composite.reduce.rms_norm(%input, %gamma) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = true} : (!mo.tensor<[total_seq_len, 10], bf16, gpu:0>, !mo.tensor<[10], bf16, gpu:0>) -> !mo.tensor<[total_seq_len, 10], bf16, gpu:0>
  %scale_ub = mo.constant <#M.dense_array<1.200000e+03> : tensor<f32>> : !mo.tensor<[], f32>
  %norm_quant:2 = mo.composite.quantize_dynamic_scaled_fp8(%norm, %scale_ub) {group_size_or_per_token = -1} : (!mo.tensor<[total_seq_len, 10], bf16, gpu:0>, !mo.tensor<[], f32>) -> (!mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>)
  mo.output %norm_quant#0, %norm_quant#1 : !mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>
}
// CHECK-LABEL: mo.graph @rms_norm_quantize_dynamic_scaled_fp8_tokenwise<total_seq_len>
// CHECK: mo.composite.rms_norm_fused_quantize_dynamic_scaled_fp8

// multiply_before_cast = true is explicit, so this pattern matches.
mo.graph @rms_norm_quantize_dynamic_scaled_fp8_multiply_before_cast_missing<total_seq_len>(
  %input: !mo.tensor<[total_seq_len, 10], bf16, gpu:0>,
  %gamma: !mo.tensor<[10], bf16, gpu:0>
) -> (!mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>) {
  %norm = mo.composite.reduce.rms_norm(%input, %gamma) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = true} : (!mo.tensor<[total_seq_len, 10], bf16, gpu:0>, !mo.tensor<[10], bf16, gpu:0>) -> !mo.tensor<[total_seq_len, 10], bf16, gpu:0>
  %scale_ub = mo.constant <#M.dense_array<1.200000e+03> : tensor<f32>> : !mo.tensor<[], f32>
  %norm_quant:2 = mo.composite.quantize_dynamic_scaled_fp8(%norm, %scale_ub) {group_size_or_per_token = 10} : (!mo.tensor<[total_seq_len, 10], bf16, gpu:0>, !mo.tensor<[], f32>) -> (!mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>)
  mo.output %norm_quant#0, %norm_quant#1 : !mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>
}
// CHECK-LABEL: mo.graph @rms_norm_quantize_dynamic_scaled_fp8_multiply_before_cast_missing<total_seq_len>
// CHECK: mo.composite.rms_norm_fused_quantize_dynamic_scaled_fp8

// The fusion does not check the device, so it also fires on CPU, where
// mo-decompose-composites lowers the fused op when no kernel implements it.
mo.graph @rms_norm_quantize_dynamic_scaled_fp8_cpu<total_seq_len>(
  %input: !mo.tensor<[total_seq_len, 10], bf16, cpu:0>,
  %gamma: !mo.tensor<[10], bf16, cpu:0>
) -> (!mo.tensor<[total_seq_len, 10], f8e4m3fn, cpu:0>, !mo.tensor<[1, total_seq_len], bf16, cpu:0>) {
  %norm = mo.composite.reduce.rms_norm(%input, %gamma) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = true} : (!mo.tensor<[total_seq_len, 10], bf16, cpu:0>, !mo.tensor<[10], bf16, cpu:0>) -> !mo.tensor<[total_seq_len, 10], bf16, cpu:0>
  %scale_ub = mo.constant <#M.dense_array<1.200000e+03> : tensor<f32>> : !mo.tensor<[], f32>
  %norm_quant:2 = mo.composite.quantize_dynamic_scaled_fp8(%norm, %scale_ub) {group_size_or_per_token = 10} : (!mo.tensor<[total_seq_len, 10], bf16, cpu:0>, !mo.tensor<[], f32>) -> (!mo.tensor<[total_seq_len, 10], f8e4m3fn, cpu:0>, !mo.tensor<[1, total_seq_len], bf16, cpu:0>)
  mo.output %norm_quant#0, %norm_quant#1 : !mo.tensor<[total_seq_len, 10], f8e4m3fn, cpu:0>, !mo.tensor<[1, total_seq_len], bf16, cpu:0>
}
// CHECK-LABEL: mo.graph @rms_norm_quantize_dynamic_scaled_fp8_cpu<total_seq_len>
// CHECK: mo.composite.rms_norm_fused_quantize_dynamic_scaled_fp8

mo.graph @rms_norm_quantize_dynamic_scaled_fp8_multiply_before_cast_wrong<total_seq_len>(
  %input: !mo.tensor<[total_seq_len, 10], bf16, gpu:0>,
  %gamma: !mo.tensor<[10], bf16, gpu:0>
) -> (!mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>) {
  %norm = mo.composite.reduce.rms_norm(%input, %gamma) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = false} : (!mo.tensor<[total_seq_len, 10], bf16, gpu:0>, !mo.tensor<[10], bf16, gpu:0>) -> !mo.tensor<[total_seq_len, 10], bf16, gpu:0>
  %scale_ub = mo.constant <#M.dense_array<1.200000e+03> : tensor<f32>> : !mo.tensor<[], f32>
  %norm_quant:2 = mo.composite.quantize_dynamic_scaled_fp8(%norm, %scale_ub) {group_size_or_per_token = 10} : (!mo.tensor<[total_seq_len, 10], bf16, gpu:0>, !mo.tensor<[], f32>) -> (!mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>)
  mo.output %norm_quant#0, %norm_quant#1 : !mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>
}
// CHECK-LABEL: mo.graph @rms_norm_quantize_dynamic_scaled_fp8_multiply_before_cast_wrong<total_seq_len>
// CHECK: mo.composite.reduce.rms_norm
// CHECK: mo.composite.quantize_dynamic_scaled_fp8(

mo.graph @rms_norm_quantize_dynamic_scaled_fp8_group_size_wrong<total_seq_len>(
  %input: !mo.tensor<[total_seq_len, 10], bf16, gpu:0>,
  %gamma: !mo.tensor<[10], bf16, gpu:0>
) -> (!mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>) {
  %norm = mo.composite.reduce.rms_norm(%input, %gamma) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = true} : (!mo.tensor<[total_seq_len, 10], bf16, gpu:0>, !mo.tensor<[10], bf16, gpu:0>) -> !mo.tensor<[total_seq_len, 10], bf16, gpu:0>
  %scale_ub = mo.constant <#M.dense_array<1.200000e+03> : tensor<f32>> : !mo.tensor<[], f32>
  %norm_quant:2 = mo.composite.quantize_dynamic_scaled_fp8(%norm, %scale_ub) {group_size_or_per_token = 5} : (!mo.tensor<[total_seq_len, 10], bf16, gpu:0>, !mo.tensor<[], f32>) -> (!mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>)
  mo.output %norm_quant#0, %norm_quant#1 : !mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>
}
// CHECK-LABEL: mo.graph @rms_norm_quantize_dynamic_scaled_fp8_group_size_wrong<total_seq_len>
// CHECK: mo.composite.reduce.rms_norm
// CHECK: mo.composite.quantize_dynamic_scaled_fp8(

// The fused kernel has no amax floor, so a quantize that sets one stays unfused.
mo.graph @rms_norm_quantize_dynamic_scaled_fp8_amax_floor<total_seq_len>(
  %input: !mo.tensor<[total_seq_len, 10], bf16, gpu:0>,
  %gamma: !mo.tensor<[10], bf16, gpu:0>
) -> (!mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>) {
  %norm = mo.composite.reduce.rms_norm(%input, %gamma) {epsilon = #M.dense_array<1.0e-06> : tensor<f32>, weight_offset = #M.dense_array<0.0> : tensor<f32>, multiply_before_cast = true} : (!mo.tensor<[total_seq_len, 10], bf16, gpu:0>, !mo.tensor<[10], bf16, gpu:0>) -> !mo.tensor<[total_seq_len, 10], bf16, gpu:0>
  %scale_ub = mo.constant <#M.dense_array<1.200000e+03> : tensor<f32>> : !mo.tensor<[], f32>
  %norm_quant:2 = mo.composite.quantize_dynamic_scaled_fp8(%norm, %scale_ub) {group_size_or_per_token = 10, amax_floor = #M.dense_array<0.0001> : tensor<f32>} : (!mo.tensor<[total_seq_len, 10], bf16, gpu:0>, !mo.tensor<[], f32>) -> (!mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>)
  mo.output %norm_quant#0, %norm_quant#1 : !mo.tensor<[total_seq_len, 10], f8e4m3fn, gpu:0>, !mo.tensor<[1, total_seq_len], bf16, gpu:0>
}
// CHECK-LABEL: mo.graph @rms_norm_quantize_dynamic_scaled_fp8_amax_floor<total_seq_len>
// CHECK: mo.composite.reduce.rms_norm
// CHECK: mo.composite.quantize_dynamic_scaled_fp8(
