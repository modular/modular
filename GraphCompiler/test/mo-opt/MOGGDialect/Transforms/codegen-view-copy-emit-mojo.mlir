// RUN: mo-opt %s --mlir-very-unsafe-disable-verifier-on-parsing --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_lib" --mogg-emit-mojo --mogg-dump-mojo 2>&1 | FileCheck %s
//
// The hand-written `mogg.call.view_copy` names the view-copy primitive, which
// only exists once `--mogg-import-packages` has run, so parse-time
// verification is disabled; every pass still verifies its output.

// A view copy calls the registered `view_copy_impl` with the destination
// first, then the view and the context. Each tensor's alignment comes from
// the spec tracked for it.
// CHECK-LABEL: def copy_broadcast(
// CHECK-SAME:  [[CTX:[a-z_0-9]+]]: {{[^,]*}}DeviceContext) raises:
// CHECK:       var [[IN:var[_0-9]+]] = builtin_primitives.primitives.mogg_tensor_init[DType.float32](
// CHECK:       var [[OUT:var[_0-9]+]] = builtin_primitives.primitives.mogg_tensor_init[DType.float32](
// CHECK-NEXT:  comptime [[OUT_SPEC:param[_0-9]+]] = {{.*}}StaticTensorSpec[
// CHECK:       var [[VIEW:var[_0-9]+]] = builtin_primitives.primitives.mogg_tensor_create_broadcast[{{.*}}]([[IN]],
// CHECK-NEXT:  comptime [[VIEW_SPEC:param[_0-9]+]] = {{.*}}StaticTensorSpec[
// CHECK:       builtin_primitives.primitives.view_copy_impl[z_alignment = [[OUT_SPEC]].alignment, x_alignment = [[VIEW_SPEC]].alignment, _trace_name = "mo.broadcast_to"]([[OUT]], [[VIEW]], [[CTX]])

mogg.func @copy_broadcast private (%pi: !mogg.pointer, %po: !mogg.pointer, %ctx: !mogg.context) attributes {abi = #mogg.abi<MOGG>, constantResources = [], device = "gpu", fusionInfo = #mogg.fusion<#mogg.fusion_leaf<"mo.broadcast_to">>} {
  %s_in = mogg.shape.create() <shape = #mosh<ape[8]> : !mosh.ape>
  %s_out = mogg.shape.create() <shape = #mosh<ape[16, 8]> : !mosh.ape>
  %in = mogg.tensor.create(%pi, %s_in) <device = "gpu", elementType = f32, io = Input, mut = false, shapeAttr = #mosh<ape[8]> : !mosh.ape> : !mogg.tensor
  %out = mogg.tensor.create(%po, %s_out) <device = "gpu", elementType = f32, io = Output, mut = true, shapeAttr = #mosh<ape[16, 8]> : !mosh.ape> : !mogg.tensor
  %bcast = mogg.tensor.create.broadcast(%in, %s_out) <elementType = f32, mut = false, staticOutShape = #mosh<ape[16, 8]> : !mosh.ape> : !mogg.tensor
  mogg.call.view_copy @builtin_primitives.primitives.view_copy_impl(%out, %bcast : !mogg.tensor, !mogg.tensor) context(%ctx) device = "gpu"
  mogg.output
}
