// RUN: mo-opt %s | FileCheck %s
// RUN: mo-opt %s | mo-opt

#kf = #mogg.kernel_function<!lit.generator<() -> i1>, [], [], []>

mogg.kernel.decl @my_kernels.MyMatmul registration = "test.matmul" execute = #kf workspace_size = #kf struct_params = [] is_user_defined = false

// CHECK-LABEL: mo.graph @call_workspace_size
mo.graph @call_workspace_size() {
  // CHECK: %[[A:.*]] = mogg.shape.create() <shape = #mosh<ape[2, 3]>
  %a = mogg.shape.create() <shape = #mosh<ape[2, 3]> : !mosh.ape>
  // CHECK: %[[B:.*]] = mogg.shape.create() <shape = #mosh<ape[3, 4]>
  %b = mogg.shape.create() <shape = #mosh<ape[3, 4]> : !mosh.ape>

  // CHECK: mogg.call.workspace_size @my_kernels.MyMatmul(%[[A]], %[[B]]) [!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[3, 4], f32, gpu:0>]
  %size = mogg.call.workspace_size @my_kernels.MyMatmul(%a, %b) [
    !mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[3, 4], f32, gpu:0>]

  // CHECK: mogg.call.workspace_size @my_kernels.MyMatmul() []
  %empty = mogg.call.workspace_size @my_kernels.MyMatmul() []

  // CHECK: mogg.call.workspace_size @my_kernels.MyMatmul[tile = 64 : index](%[[A]]) [!mo.tensor<[2, 3], f32, gpu:0>]
  %params = mogg.call.workspace_size @my_kernels.MyMatmul[tile = 64 : index](%a) [
    !mo.tensor<[2, 3], f32, gpu:0>]

  mo.output
}
