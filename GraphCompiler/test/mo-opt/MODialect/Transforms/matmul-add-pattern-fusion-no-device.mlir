// RUN: mo-opt %s --mo-pattern-fusion | FileCheck %s

// Negative: the module has no device info, so a kernel registered for CUDA
// sm_100a is not registered for its GPU.
!pred = !kgen.generator<!lit.generator<<"label": string, "api": string, "arch": string, "model": string>scalar<bool>>>
#kf = #mogg.kernel_function<!lit.generator<() -> i1>, [], [], []>
mogg.kernel.decl @matmul_add registration = "mo.composite.matmul_add" platform_predicate = #kgen.gen<and(identical(:string *(0,0), "gpu"), identical(:string *(0,1), "cuda"), identical(:string *(0,2), "sm_100a"))> : !pred execute = #kf struct_params = [] is_user_defined = false

// CHECK-LABEL: mo.graph @neg_matmul_add_no_sm100
// CHECK: mo.matmul
// CHECK-NOT: mo.composite.matmul_add
// CHECK: mo.add
mo.graph @neg_matmul_add_no_sm100(%arg0: !mo.tensor<[65536, 1536], bf16, gpu:0>, %arg1: !mo.tensor<[1536, 1536], bf16, gpu:0, {layout = #mo.layout<KN>}>, %arg2: !mo.tensor<[65536, 1536], bf16, gpu:0>) -> !mo.tensor<[65536, 1536], bf16, gpu:0> {
  %0 = mo.matmul(%arg0, %arg1) : (!mo.tensor<[65536, 1536], bf16, gpu:0>, !mo.tensor<[1536, 1536], bf16, gpu:0, {layout = #mo.layout<KN>}>) -> !mo.tensor<[65536, 1536], bf16, gpu:0>
  %1 = mo.add(%0, %arg2) : !mo.tensor<[65536, 1536], bf16, gpu:0>
  mo.output %1 : !mo.tensor<[65536, 1536], bf16, gpu:0>
}
