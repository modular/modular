// RUN: mo-opt %s --gc-pipeline-pre-jit="dump-mojo-text=true" -o /dev/null 2>&1 | FileCheck %s

// MAP-lane counterpart of codegen-inline-broadcast-constant-scalars.mlir: the
// broadcast constant is emitted as a literal operand of the elementwise call,
// splatted to the closure's SIMD width so it works in any operand position,
// and the kernel takes one input pointer rather than two -- the constant
// buffer is never loaded from, or even passed in.

// CHECK: def {{__[A-Za-z0-9_]+}}([[IN:[^:]*]]: std.memory.OpaquePointer[MutAnyOrigin], [[OUT:[^:]*]]: std.memory.OpaquePointer[MutAnyOrigin], [[CTX:.*]]: {{.*}}DeviceContext) raises:
// CHECK:   var [[MTS0:.*]] = {{.*}}mogg_tensor_init[DType.float32, 2, False, extensibility.IO.Input, {{[0-9]+}}]([[IN]]{{.*}})
// CHECK:   var [[MTS1:.*]] = {{.*}}mogg_tensor_init[DType.float32, 2, True, extensibility.IO.Output, {{[0-9]+}}]([[OUT]]{{.*}})
// The loop is flattened (`map-flatten-shapes`): each capture is read through a
// collapse view of the merged shape.
// CHECK:   var [[V0:.*]] = {{.*}}mogg_tensor_create_collapse[{{.*}}]([[MTS0]])
// CHECK:   comptime [[SPEC0:[a-z_0-9]+]] = {{.*}}StaticTensorSpec[{{.*}}type_of([[V0]]).RuntimeLayout]({{.*}})
// CHECK:   var [[V1:.*]] = {{.*}}mogg_tensor_create_collapse[{{.*}}]([[MTS1]])
// CHECK:   comptime [[SPEC1:[a-z_0-9]+]] = {{.*}}StaticTensorSpec[{{.*}}type_of([[V1]]).RuntimeLayout]({{.*}})
// Each capture is projected to a tile and accessed through the tile simd
// load/store, with the alignment from the comptime StaticTensorSpec its view
// recorded.
// CHECK:   var [[TILE0:.*]] = [[V0]].to_tile_tensor()
// CHECK:   var [[TILE1:.*]] = [[V1]].to_tile_tensor()
// CHECK:   def [[LAMBDA:lambda_____[0-9]+]][width : Int, element_alignment : Int = 1](idx: layout.Coord) {var}:
// CHECK:     var [[XV:.*]] = {{.*}}simd_load_from_tile[alignment = [[SPEC0]].alignment, simd_width = width, element_alignment = element_alignment]([[TILE0]], {{.*}})
// CHECK:     var [[RES:.*]] = builtin_kernels.elementwise.Add.elementwise[dtype = DType.float32]([[XV]], SIMD[DType.float32, width](2.0))
// CHECK:     {{.*}}simd_store_into_tile[alignment = [[SPEC1]].alignment, element_alignment = element_alignment]([[TILE1]], {{.*}}, rebind[SIMD[{{.*}}, width]]([[RES]]))
// The constant is inlined, so nothing reads a zero-strided view of it.
// CHECK-NOT: mogg_tensor_create_broadcast

mo.graph @add_scalar_constant(%arg0: !mo.tensor<[2, 2], f32>) -> !mo.tensor<[2, 2], f32> {
  %s = mo.constant <#M.dense_array<2.000000e+00> : tensor<f32>> : !mo.tensor<[], f32>
  %b = mo.static.broadcast_to(%s) : !mo.tensor<[], f32> -> !mo.tensor<[2, 2], f32>
  %r = mo.add(%arg0, %b) : !mo.tensor<[2, 2], f32>
  mo.output %r : !mo.tensor<[2, 2], f32>
}
