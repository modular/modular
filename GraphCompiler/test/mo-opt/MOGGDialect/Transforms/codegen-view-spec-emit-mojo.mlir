// RUN: mo-opt %s --mlir-very-unsafe-disable-verifier-on-parsing --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_lib" --mogg-emit-mojo --mogg-dump-mojo 2>&1 | FileCheck %s
//
// The hand-written `mogg.call.view_copy` names the view-copy primitive, which
// only exists once `--mogg-import-packages` has run, so parse-time
// verification is disabled; every pass still verifies its output.

// Each view records a comptime `StaticTensorSpec` built from the spec of the
// tensor it views.
// A slice takes its alignment from `mogg_slice_view_alignment` over the input
// spec's static layout and the slice's static starts and steps. A transpose
// and a reshape keep their input's dtype and alignment.
// CHECK-LABEL: def view_specs(
// CHECK:       var [[IN:var[_0-9]+]] = builtin_primitives.primitives.mogg_tensor_init[DType.float32](
// CHECK:       comptime [[IN_SPEC:[a-z_0-9]+]] = {{.*}}StaticTensorSpec[DType.float32, type_of([[IN]]).LayoutType.rank, type_of([[IN]]).LayoutType](

// CHECK:       comptime [[STARTS:[a-z_0-9]+]] = layout.Coord(layout.Idx[1], layout.Idx[0])
// CHECK-NEXT:  comptime [[STEPS:[a-z_0-9]+]] = layout.Coord(layout.Idx[1], layout.Idx[1])
// CHECK-NEXT:  var [[SLICE:var[_0-9]+]] = builtin_primitives.primitives.mogg_tensor_create_slice[output_static_shape = {{[a-z_0-9]+}}, static_starts = [[STARTS]], static_steps = [[STEPS]]]([[IN]],
// CHECK-NEXT:  comptime [[SLICE_SPEC:[a-z_0-9]+]] = {{.*}}StaticTensorSpec[[[IN_SPEC]].dtype, type_of([[SLICE]]).LayoutType.rank, type_of([[SLICE]]).LayoutType]({{.*}}mogg_slice_view_alignment[[[IN_SPEC]].dtype, [[IN_SPEC]].static_layout, [[STARTS]], [[STEPS]]]([[IN_SPEC]].alignment),
// CHECK:       view_copy_impl[{{.*}}]({{[a-z_0-9]+}}, [[SLICE]],

// CHECK:       var [[TRANSPOSE:var[_0-9]+]] = builtin_primitives.primitives.mogg_tensor_create_transpose[
// CHECK-NEXT:  comptime [[TRANSPOSE_SPEC:[a-z_0-9]+]] = {{.*}}StaticTensorSpec[[[IN_SPEC]].dtype, type_of([[TRANSPOSE]]).LayoutType.rank, type_of([[TRANSPOSE]]).LayoutType]([[IN_SPEC]].alignment,
// CHECK:       view_copy_impl[{{.*}}]({{[a-z_0-9]+}}, [[TRANSPOSE]],

// CHECK:       var [[RESHAPE:var[_0-9]+]] = builtin_primitives.primitives.mogg_tensor_create_reshape[
// CHECK-NEXT:  comptime [[RESHAPE_SPEC:[a-z_0-9]+]] = {{.*}}StaticTensorSpec[[[IN_SPEC]].dtype, type_of([[RESHAPE]]).LayoutType.rank, type_of([[RESHAPE]]).LayoutType]([[IN_SPEC]].alignment,
// CHECK:       view_copy_impl[{{.*}}]({{[a-z_0-9]+}}, [[RESHAPE]],

mogg.func @view_specs private (%pi: !mogg.pointer, %pstarts: !mogg.pointer, %pstops: !mogg.pointer, %psteps: !mogg.pointer, %ps: !mogg.pointer, %pt: !mogg.pointer, %pr: !mogg.pointer, %ctx: !mogg.context) attributes {abi = #mogg.abi<MOGG>, constantResources = [], device = "gpu", fusionInfo = #mogg.fusion<#mogg.fusion_leaf<"mo.slice">>} {
  %s_in = mogg.shape.create() <shape = #mosh<ape[4, 8]> : !mosh.ape>
  %s_idx = mogg.shape.create() <shape = #mosh<ape[2]> : !mosh.ape>
  %s_slice = mogg.shape.create() <shape = #mosh<ape[3, 8]> : !mosh.ape>
  %s_transpose = mogg.shape.create() <shape = #mosh<ape[8, 4]> : !mosh.ape>
  %s_reshape = mogg.shape.create() <shape = #mosh<ape[2, 16]> : !mosh.ape>
  %in = mogg.tensor.create(%pi, %s_in) <device = "gpu", elementType = f32, io = Input, mut = false, shapeAttr = #mosh<ape[4, 8]> : !mosh.ape> : !mogg.tensor
  %starts = mogg.tensor.create(%pstarts, %s_idx) <device = "cpu", elementType = si64, io = Input, mut = false, shapeAttr = #mosh<ape[2]> : !mosh.ape> : !mogg.tensor
  %stops = mogg.tensor.create(%pstops, %s_idx) <device = "cpu", elementType = si64, io = Input, mut = false, shapeAttr = #mosh<ape[2]> : !mosh.ape> : !mogg.tensor
  %steps = mogg.tensor.create(%psteps, %s_idx) <device = "cpu", elementType = si64, io = Input, mut = false, shapeAttr = #mosh<ape[2]> : !mosh.ape> : !mogg.tensor
  %out_slice = mogg.tensor.create(%ps, %s_slice) <device = "gpu", elementType = f32, io = Output, mut = true, shapeAttr = #mosh<ape[3, 8]> : !mosh.ape> : !mogg.tensor
  %out_transpose = mogg.tensor.create(%pt, %s_transpose) <device = "gpu", elementType = f32, io = Output, mut = true, shapeAttr = #mosh<ape[8, 4]> : !mosh.ape> : !mogg.tensor
  %out_reshape = mogg.tensor.create(%pr, %s_reshape) <device = "gpu", elementType = f32, io = Output, mut = true, shapeAttr = #mosh<ape[2, 16]> : !mosh.ape> : !mogg.tensor
  %slice = mogg.tensor.create.slice(%in, %starts, %stops, %steps) <elementType = f32, mut = false, outShape = #mosh<ape[3, 8]> : !mosh.ape, staticStart = array<i64: 1, 0>, staticStep = array<i64: 1, 1>> : !mogg.tensor
  mogg.call.view_copy @builtin_primitives.primitives.view_copy_impl(%out_slice, %slice : !mogg.tensor, !mogg.tensor) context(%ctx) device = "gpu"
  %transpose = mogg.tensor.create.transpose(%in) <elementType = f32, mut = false, outShape = #mosh<ape[8, 4]> : !mosh.ape, staticPermutations = array<i64: 1, 0>> : !mogg.tensor
  mogg.call.view_copy @builtin_primitives.primitives.view_copy_impl(%out_transpose, %transpose : !mogg.tensor, !mogg.tensor) context(%ctx) device = "gpu"
  %reshape = mogg.tensor.create.reshape(%in, %s_reshape) <elementType = f32, mut = false, staticOutShape = #mosh<ape[2, 16]> : !mosh.ape> : !mogg.tensor
  mogg.call.view_copy @builtin_primitives.primitives.view_copy_impl(%out_reshape, %reshape : !mogg.tensor, !mogg.tensor) context(%ctx) device = "gpu"
  mogg.output
}
