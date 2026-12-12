// RUN: mo-opt %s | FileCheck %s
// RUN: mo-opt %s | mo-opt

#kf = #mogg.kernel_function<!lit.generator<() -> i1>, [], [], []>

mogg.kernel.decl @my_kernels.MyMatmul registration = "test.matmul" execute = #kf workspace_size = #kf struct_params = [] is_user_defined = false
mogg.kernel.decl @my_kernels.NoInputs registration = "test.no_inputs" execute = #kf workspace_size = #kf struct_params = [] is_user_defined = false

// CHECK-LABEL: mo.graph @invoke_workspace_size
mo.graph @invoke_workspace_size<D1, D2>(
  %a: !mo.tensor<[D1, D2], f32, gpu:0>,
  %b: !mo.tensor<[D2, 4], f32, gpu:0>
) -> !mo.tensor<[D1, D2], f32, gpu:0> {
  // CHECK: mogg.invoke_workspace_size[@my_kernels.MyMatmul]<{{.*}}> [!mo.tensor<[D1, D2], f32, gpu:0>, !mo.tensor<[D2, 4], f32, gpu:0>]
  mogg.invoke_workspace_size[@my_kernels.MyMatmul]<S> [
    !mo.tensor<[D1, D2], f32, gpu:0>, !mo.tensor<[D2, 4], f32, gpu:0>]

  // CHECK: mogg.invoke_workspace_size[@my_kernels.NoInputs]<{{.*}}> []
  mogg.invoke_workspace_size[@my_kernels.NoInputs]<S2> []

  // CHECK: mogg.invoke_workspace_size[@my_kernels.MyMatmul[tile = 64 : index]]<{{.*}}> [!mo.tensor<[D2, 4], f32, gpu:0>]
  mogg.invoke_workspace_size[@my_kernels.MyMatmul[tile = 64 : index]]<S3> [
    !mo.tensor<[D2, 4], f32, gpu:0>]

  mo.output %a : !mo.tensor<[D1, D2], f32, gpu:0>
}
