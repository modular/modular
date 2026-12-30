// RUN: mo-opt %s --mo-pattern-fusion | FileCheck %s

// Here the stub registers the fused kernel for sm_100a only, so no kernel is
// registered for an older SM and the same gated-MLP chain stays as it is.
!pred = !kgen.generator<!lit.generator<<"label": string, "api": string, "arch": string, "model": string>scalar<bool>>>
#kf = #mogg.kernel_function<!lit.generator<() -> i1>, [], [], []>
module attributes {mo.device_info_mapping = {gpu = #M.device_info<"gpu", "cuda", "sm_90a", "">}} {
mogg.kernel.decl @sm100_matmul_swiglu registration = "mo.composite.matmul_swiglu" platform_predicate = #kgen.gen<and(identical(:string *(0,0), "gpu"), identical(:string *(0,1), "cuda"), identical(:string *(0,2), "sm_100a"))> : !pred execute = #kf struct_params = [] is_user_defined = false
mogg.kernel.decl @sm100_matmul_swiglu_bias registration = "mo.composite.matmul_swiglu_bias" platform_predicate = #kgen.gen<and(identical(:string *(0,0), "gpu"), identical(:string *(0,1), "cuda"), identical(:string *(0,2), "sm_100a"))> : !pred execute = #kf struct_params = [] is_user_defined = false

// CHECK-LABEL: mo.graph @neg_non_sm100
// CHECK-NOT: mo.composite.matmul_swiglu
// CHECK: mo.matmul
// CHECK: mo.silu
// CHECK: mo.mul
// CHECK: mo.output
mo.graph @neg_non_sm100(%arg0: !mo.tensor<[64, 256], bf16, gpu:0>) -> !mo.tensor<[64, 256], bf16, gpu:0> {
  %0 = mo.constant <#M.dense_array<256, 256> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %1 = mo.constant.external [name = "gate_up", align = 16, device = #M.device_ref<"gpu", 0>] : !mo.tensor<[512, 256], bf16, gpu:0, {layout = #mo.layout<NK>}>
  %2 = mo.matmul(%arg0, %1) [transpose_b = true] : (!mo.tensor<[64, 256], bf16, gpu:0>, !mo.tensor<[512, 256], bf16, gpu:0, {layout = #mo.layout<NK>}>) -> !mo.tensor<[64, 512], bf16, gpu:0>
  %3:2 = mo.split(%2, %0) [axis = 1] : (!mo.tensor<[64, 512], bf16, gpu:0>, !mo.tensor<[2], si64>) -> (!mo.tensor<[64, 256], bf16, gpu:0>, !mo.tensor<[64, 256], bf16, gpu:0>)
  %4 = mo.silu(%3#0) : !mo.tensor<[64, 256], bf16, gpu:0>
  %5 = mo.mul(%4, %3#1) : !mo.tensor<[64, 256], bf16, gpu:0>
  mo.output %5 : !mo.tensor<[64, 256], bf16, gpu:0>
}
}
