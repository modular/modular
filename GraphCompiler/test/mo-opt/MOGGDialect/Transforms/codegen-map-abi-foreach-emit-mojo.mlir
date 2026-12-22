// RUN: mo-opt %s --gc-pipeline-pre-jit="dump-mojo-text=true" -o /dev/null 2>&1 | FileCheck %s


// CHECK: def {{__[A-Za-z0-9_]+}}({{.*}}: builtin_primitives.primitives.MutByteBuffer, {{.*}}: builtin_primitives.primitives.MutByteBuffer, {{.*}}: builtin_primitives.primitives.MutByteBuffer, [[CTX:.*]]: {{.*}}DeviceContext) raises:
// CHECK:   var [[ISHAPE:.*]] = layout.Coord(layout.Idx[2], layout.Idx[2])
// CHECK:   var {{.*}} = layout.row_major([[ISHAPE]])
// CHECK:   var [[TENSOR0:.*]] = {{.*}}mogg_tensor_init[DType.float32]({{.*}}, {{.*}})
// CHECK:   var [[TENSOR1:.*]] = {{.*}}mogg_tensor_init[DType.float32]({{.*}}, {{.*}})
// CHECK:   var [[TENSOR2:.*]] = {{.*}}mogg_tensor_init[DType.float32]({{.*}}, {{.*}})
// The loop is flattened (`map-flatten-shapes`): each capture is read through a
// collapse view of the merged shape.
// CHECK:   var [[V0:.*]] = {{.*}}mogg_tensor_create_collapse[{{.*}}]([[TENSOR0]])
// CHECK:   comptime [[SPEC0:[a-z_0-9]+]] = {{.*}}StaticTensorSpec[{{.*}}type_of([[V0]]).LayoutType]({{.*}})
// CHECK:   var [[V1:.*]] = {{.*}}mogg_tensor_create_collapse[{{.*}}]([[TENSOR1]])
// CHECK:   comptime [[SPEC1:[a-z_0-9]+]] = {{.*}}StaticTensorSpec[{{.*}}type_of([[V1]]).LayoutType]({{.*}})
// CHECK:   var [[V2:.*]] = {{.*}}mogg_tensor_create_collapse[{{.*}}]([[TENSOR2]])
// CHECK:   comptime [[SPEC2:[a-z_0-9]+]] = {{.*}}StaticTensorSpec[{{.*}}type_of([[V2]]).LayoutType]({{.*}})
// CHECK:   var [[SHAPE:.*]] = layout.Coord(layout.Idx[4])
// Each capture is a tile, accessed through the tile simd load/store with the
// alignment from the comptime StaticTensorSpec its view recorded.
// CHECK:   def [[LAMBDA:lambda_____[0-9]+]][width : Int, element_alignment : Int = 1](idx: layout.Coord) {var}:
// CHECK:     var [[XV:.*]] = {{.*}}simd_load_from_tile[alignment = [[SPEC0]].alignment, simd_width = width, element_alignment = element_alignment]([[V0]], {{.*}})
// CHECK:     var [[YV:.*]] = {{.*}}simd_load_from_tile[alignment = [[SPEC1]].alignment, simd_width = width, element_alignment = element_alignment]([[V1]], {{.*}})
// CHECK:     var [[RES:.*]] = builtin_kernels.elementwise.Add.elementwise[dtype = DType.float32]([[XV]], [[YV]])
// CHECK:     {{.*}}simd_store_into_tile[alignment = [[SPEC2]].alignment, element_alignment = element_alignment]([[V2]], {{.*}}, rebind[SIMD[{{.*}}, width]]([[RES]]))
// CHECK:   {{.*}}_foreach[simd_width = {{.*}}get_simd_width_for_dtypes[{{.*}}]()]([[SHAPE]], [[LAMBDA]], [[CTX]])

mo.graph @add(%arg0: !mo.tensor<[2, 2], f32>, %arg1: !mo.tensor<[2, 2], f32>) -> !mo.tensor<[2, 2], f32> {
  %c = mo.add(%arg0, %arg1) : !mo.tensor<[2, 2], f32>
  mo.output %c : !mo.tensor<[2, 2], f32>
}
