// RUN: mo-opt %s --gc-pipeline-pre-jit="dump-mojo-text=true" -o /dev/null 2>&1 | FileCheck %s

// CHECK: def {{__[A-Za-z0-9_]+}}({{.*}}: builtin_primitives.primitives.MutByteBuffer, {{.*}}: builtin_primitives.primitives.MutByteBuffer, {{.*}}: builtin_primitives.primitives.MutByteBuffer, [[DIM0:.*]]: Int, [[DIM1:.*]]: Int, {{.*}}: Int, [[CTX:.*]]: {{.*}}DeviceContext) raises:
// CHECK:   var [[SHAPE:.*]] = layout.Coord(Scalar[DType.int]([[DIM0]]), Scalar[DType.int]([[DIM1]]))
// CHECK:   var {{.*}} = layout.row_major([[SHAPE]])
// CHECK:   var [[TENSOR0:.*]] = {{.*}}mogg_tensor_init[DType.float32]({{.*}}, {{.*}})
// CHECK:   var [[TENSOR1:.*]] = {{.*}}mogg_tensor_init[DType.float32]({{.*}}, {{.*}})
// CHECK:   var [[TENSOR2:.*]] = {{.*}}mogg_tensor_init[DType.float32]({{.*}}, {{.*}})
// `map-flatten-shapes` merges the two symbolic dims, so each tensor is read
// through a collapse view and the loop runs at rank 1.
// CHECK:   var [[COL0:.*]] = {{.*}}mogg_tensor_create_collapse[{{.*}}]({{.*}})
// CHECK:   comptime [[SPEC0:[a-z_0-9]+]] = {{.*}}StaticTensorSpec[{{.*}}type_of([[COL0]]).LayoutType]({{.*}})
// CHECK:   var [[COL1:.*]] = {{.*}}mogg_tensor_create_collapse[{{.*}}]({{.*}})
// CHECK:   comptime [[SPEC1:[a-z_0-9]+]] = {{.*}}StaticTensorSpec[{{.*}}type_of([[COL1]]).LayoutType]({{.*}})
// CHECK:   var [[COL2:.*]] = {{.*}}mogg_tensor_create_collapse[{{.*}}]({{.*}})
// CHECK:   comptime [[SPEC2:[a-z_0-9]+]] = {{.*}}StaticTensorSpec[{{.*}}type_of([[COL2]]).LayoutType]({{.*}})
// CHECK:   var [[FLAT:.*]] = layout.Coord(Scalar[DType.int]({{.*}}))
// Each capture is a tile, accessed through the tile simd load/store with the
// alignment from the comptime StaticTensorSpec its view recorded.
// CHECK:   def [[LAMBDA:lambda_____[0-9]+]][width : Int, element_alignment : Int = 1](idx: layout.Coord) {var}:
// CHECK:     var [[XV:.*]] = {{.*}}simd_load_from_tile[alignment = [[SPEC0]].alignment, simd_width = width, element_alignment = element_alignment]([[COL0]], {{.*}})
// CHECK:     var [[YV:.*]] = {{.*}}simd_load_from_tile[alignment = [[SPEC1]].alignment, simd_width = width, element_alignment = element_alignment]([[COL1]], {{.*}})
// CHECK:     var [[RES:.*]] = builtin_kernels.elementwise.Add.elementwise[dtype = DType.float32]([[XV]], [[YV]])
// CHECK:     {{.*}}simd_store_into_tile[alignment = [[SPEC2]].alignment, element_alignment = element_alignment]([[COL2]], {{.*}}, rebind[SIMD[{{.*}}, width]]([[RES]]))
// CHECK:   {{.*}}_foreach[simd_width = {{.*}}get_simd_width_for_dtypes[{{.*}}]()]([[FLAT]], [[LAMBDA]], [[CTX]])

mo.graph @add_dynamic<M, N>(%a: !mo.tensor<[M, N], f32>, %b: !mo.tensor<[M, N], f32>) -> (!mo.tensor<[M, N], f32>) {
  %c = mo.add(%a, %b) : !mo.tensor<[M, N], f32>
  mo.output %c : !mo.tensor<[M, N], f32>
}
