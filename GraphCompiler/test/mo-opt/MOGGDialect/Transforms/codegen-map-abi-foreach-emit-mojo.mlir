// RUN: mo-opt %s --gc-pipeline-pre-jit="dump-mojo-text=true" -o /dev/null 2>&1 | FileCheck %s


// CHECK: def {{__[A-Za-z0-9_]+}}({{.*}}: std.memory.OpaquePointer[MutAnyOrigin], {{.*}}: std.memory.OpaquePointer[MutAnyOrigin], {{.*}}: std.memory.OpaquePointer[MutAnyOrigin], [[CTX:.*]]: {{.*}}DeviceContext) raises:
// CHECK:   var [[ISHAPE:.*]] = layout.Coord(layout.Idx[2], layout.Idx[2])
// CHECK:   var {{.*}} = layout.row_major([[ISHAPE]])
// CHECK:   var [[MTS0:.*]] = {{.*}}mogg_tensor_init[DType.float32, 2, False, extensibility.IO.Input, {{[0-9]+}}]({{.*}}, {{.*}})
// CHECK:   var [[MTS1:.*]] = {{.*}}mogg_tensor_init[DType.float32, 2, False, extensibility.IO.Input, {{[0-9]+}}]({{.*}}, {{.*}})
// CHECK:   var [[MTS2:.*]] = {{.*}}mogg_tensor_init[DType.float32, 2, True, extensibility.IO.Output, {{[0-9]+}}]({{.*}}, {{.*}})
// The loop is flattened (`map-flatten-shapes`): each capture is read through a
// collapse view of the merged shape.
// CHECK:   var [[V0:.*]] = {{.*}}mogg_tensor_create_collapse[{{.*}}]([[MTS0]])
// CHECK:   var [[V1:.*]] = {{.*}}mogg_tensor_create_collapse[{{.*}}]([[MTS1]])
// CHECK:   var [[V2:.*]] = {{.*}}mogg_tensor_create_collapse[{{.*}}]([[MTS2]])
// CHECK:   var [[SHAPE:.*]] = layout.Coord(layout.Idx[4])
// Each capture is projected to a tile plus its comptime StaticTensorSpec, which
// carries the alignment, and accessed through the tile simd load/store.
// CHECK:   var [[TILE0:.*]] = [[V0]].to_tile_tensor()
// CHECK:   comptime [[SPEC0:.*]] = [[V0]].static_spec
// CHECK:   var [[TILE1:.*]] = [[V1]].to_tile_tensor()
// CHECK:   comptime [[SPEC1:.*]] = [[V1]].static_spec
// CHECK:   var [[TILE2:.*]] = [[V2]].to_tile_tensor()
// CHECK:   comptime [[SPEC2:.*]] = [[V2]].static_spec
// CHECK:   def [[LAMBDA:lambda_____[0-9]+]][width : Int, element_alignment : Int = 1](idx: layout.Coord) {var}:
// CHECK:     var [[XV:.*]] = {{.*}}simd_load_from_tile[alignment = [[SPEC0]].alignment, simd_width = width, element_alignment = element_alignment]([[TILE0]], {{.*}})
// CHECK:     var [[YV:.*]] = {{.*}}simd_load_from_tile[alignment = [[SPEC1]].alignment, simd_width = width, element_alignment = element_alignment]([[TILE1]], {{.*}})
// CHECK:     var [[RES:.*]] = builtin_kernels.elementwise.Add.elementwise[dtype = DType.float32]([[XV]], [[YV]])
// CHECK:     {{.*}}simd_store_into_tile[alignment = [[SPEC2]].alignment, element_alignment = element_alignment]([[TILE2]], {{.*}}, rebind[SIMD[{{.*}}, width]]([[RES]]))
// CHECK:   {{.*}}_foreach[simd_width = {{.*}}get_simd_width_for_dtypes[{{.*}}]()]([[SHAPE]], [[LAMBDA]], [[CTX]])

mo.graph @add(%arg0: !mo.tensor<[2, 2], f32>, %arg1: !mo.tensor<[2, 2], f32>) -> !mo.tensor<[2, 2], f32> {
  %c = mo.add(%arg0, %arg1) : !mo.tensor<[2, 2], f32>
  mo.output %c : !mo.tensor<[2, 2], f32>
}
