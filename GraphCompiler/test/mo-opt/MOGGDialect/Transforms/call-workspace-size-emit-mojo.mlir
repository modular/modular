// RUN: mo-opt %s --mlir-very-unsafe-disable-verifier-on-parsing --mogg-import-packages="mojo-pkg-paths=%workspace_pkg" --mogg-emit-mojo --mogg-dump-mojo 2>&1 | FileCheck %s
//
// The hand-written `mogg.call.workspace_size` names a kernel declaration that
// only exists once `--mogg-import-packages` has run, so parse-time
// verification is disabled; every pass still verifies its output.

// `workspace_size` gets one tensor per shape. The tensor has the dtype of its
// input type and no data.

// CHECK-LABEL: def workspace_execute(
// CHECK: var [[A_SHAPE:var[_0-9]+]] = layout.Coord(Scalar[DType.int]({{.*}}), layout.Idx[4])
// CHECK: var [[B_SHAPE:var[_0-9]+]] = layout.Coord(layout.Idx[4])
// CHECK: var [[A_LAYOUT:var[_0-9]+]] = layout.row_major([[A_SHAPE]])
// CHECK: var [[A:var[_0-9]+]] = _MoggShapeTensorArg[DType.float32, type_of([[A_LAYOUT]]), 1, False]({{.*}}unsafe_dangling(){{.*}}, [[A_LAYOUT]])
// CHECK: var [[B_LAYOUT:var[_0-9]+]] = layout.row_major([[B_SHAPE]])
// CHECK: var [[B:var[_0-9]+]] = _MoggShapeTensorArg[DType.int32, type_of([[B_LAYOUT]]), 1, False]({{.*}}, [[B_LAYOUT]])
// CHECK: var [[SIZE:var[_0-9]+]] = {{.*}}shape_func_result(layout.Coord(Scalar[DType.int]({{.*}}WorkspaceExecute.workspace_size([[A]], [[B]]))))
// CHECK: return [[SIZE]]

mogg.func @workspace_execute private (%d: !mogg.dim, %ctx: !mogg.context) -> !mogg.shape_func_result<1> attributes {abi = #mogg.abi<MOGG>, constantResources = [], device = "cpu", fusionInfo = #mogg.fusion<#mogg.fusion_leaf<"mogg.invoke_workspace_size">>} {
  %a = mogg.shape.create(%d) <shape = #mosh<ape[dyn, 4]> : !mosh.ape> : !mogg.dim
  %b = mogg.shape.create() <shape = #mosh<ape[4]> : !mosh.ape>
  %size = mogg.call.workspace_size @WorkspaceStubs.workspace_kernels.WorkspaceExecute(%a, %b) [!mo.tensor<[D, 4], f32>, !mo.tensor<[4], si32>]
  mogg.output %size : !mogg.shape_func_result<1>
}

// The tensors of a `TensorTuple` argument pack into one tuple.

// CHECK-LABEL: def workspace_tuple(
// CHECK: var [[X0:var[_0-9]+]] = _MoggShapeTensorArg[
// CHECK: var [[X1:var[_0-9]+]] = _MoggShapeTensorArg[
// CHECK: var [[XS:var[_0-9]+]] = extensibility.TensorTuple[type_of([[X0]]), type_of([[X1]])]([[X0]], [[X1]])
// CHECK: WorkspaceTuple.workspace_size([[XS]])

mogg.func @workspace_tuple private (%ctx: !mogg.context) -> !mogg.shape_func_result<1> attributes {abi = #mogg.abi<MOGG>, constantResources = [], device = "cpu", fusionInfo = #mogg.fusion<#mogg.fusion_leaf<"mogg.invoke_workspace_size">>} {
  %x0 = mogg.shape.create() <shape = #mosh<ape[2]> : !mosh.ape>
  %x1 = mogg.shape.create() <shape = #mosh<ape[3]> : !mosh.ape>
  %size = mogg.call.workspace_size @WorkspaceStubs.workspace_kernels.WorkspaceTuple(%x0, %x1) [!mo.tensor<[2], f32>, !mo.tensor<[3], f32>]
  mogg.output %size : !mogg.shape_func_result<1>
}

// A tuple takes the tensors the single arguments leave, which can be none.

// CHECK-LABEL: def workspace_empty_tuple(
// CHECK: var [[XS:var[_0-9]+]] = extensibility.TensorTuple()
// CHECK: WorkspaceTuple.workspace_size([[XS]])

mogg.func @workspace_empty_tuple private (%ctx: !mogg.context) -> !mogg.shape_func_result<1> attributes {abi = #mogg.abi<MOGG>, constantResources = [], device = "cpu", fusionInfo = #mogg.fusion<#mogg.fusion_leaf<"mogg.invoke_workspace_size">>} {
  %size = mogg.call.workspace_size @WorkspaceStubs.workspace_kernels.WorkspaceTuple() []
  mogg.output %size : !mogg.shape_func_result<1>
}

// `workspace_size` gets the kernel's parameters.

// CHECK-LABEL: def workspace_param(
// CHECK: shape_func_result(layout.Coord(Scalar[DType.int]({{.*}}WorkspaceParam.workspace_size[factor = 3](
mogg.func @workspace_param private (%ctx: !mogg.context) -> !mogg.shape_func_result<1> attributes {abi = #mogg.abi<MOGG>, constantResources = [], device = "cpu", fusionInfo = #mogg.fusion<#mogg.fusion_leaf<"mogg.invoke_workspace_size">>} {
  %x = mogg.shape.create() <shape = #mosh<ape[4]> : !mosh.ape>
  %size = mogg.call.workspace_size @WorkspaceStubs.workspace_kernels.WorkspaceParam[factor = 3 : index](%x) [!mo.tensor<[4], f32>]
  mogg.output %size : !mogg.shape_func_result<1>
}
