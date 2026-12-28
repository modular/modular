// RUN: mo-opt %s --split-input-file --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_lib" --mo-to-map --map-fuse-kernels | FileCheck %s

// With `tile_based_fusion = true` the sm_100a `mo.matmul` registration is a
// tile kernel, whose epilogue works on whole tiles in the kernel's dtype.

// A consumer at the kernel's own index fuses into the tile epilogue.
// CHECK-LABEL: mo.graph @matmul_add
// CHECK:       map.iter.epilogue (%[[VAL:[^ ]+]] : f32, %[[IDX:[^ ]+]] : !map.index<2>)
// CHECK:         map.call.elementwise @{{.*}}Add(%[[VAL]], %{{.*}})
// CHECK:       map.call.opaque @{{.*}}MatmulTileSM100
// CHECK-NOT:   map.iter.elementwise
module attributes {mo.device_info_mapping = {gpu = #M.device_info<"gpu", "cuda", "sm_100a", "", tile_based_fusion = true>}} {
mo.graph @matmul_add(%a: !mo.tensor<[256, 256], f32, gpu:0>, %b: !mo.tensor<[256, 256], f32, gpu:0>, %z: !mo.tensor<[256, 256], f32, gpu:0>) -> !mo.tensor<[256, 256], f32, gpu:0> {
  %0 = mo.matmul(%a, %b) : (!mo.tensor<[256, 256], f32, gpu:0>, !mo.tensor<[256, 256], f32, gpu:0>) -> !mo.tensor<[256, 256], f32, gpu:0>
  %1 = mo.add(%0, %z) : !mo.tensor<[256, 256], f32, gpu:0>
  mo.output %1 : !mo.tensor<[256, 256], f32, gpu:0>
}
}

// -----

// A consumer that reads the kernel's output through a reshape would need the
// epilogue to transform its store index, which a tile epilogue cannot do
// (GEX-4038), so it stays a kernel of its own.
// CHECK-LABEL: mo.graph @matmul_reshape_add
// CHECK:       map.iter.epilogue (%[[VAL:[^ ]+]] : f32, %[[IDX:[^ ]+]] : !map.index<2>)
// CHECK-NEXT:    map.store %{{[^ ]+}}[%[[IDX]]] = %[[VAL]]
// CHECK:       map.call.opaque @{{.*}}MatmulTileSM100
// CHECK:       map.iter.elementwise<[128, 512]>
// CHECK:         map.index.reshape
// CHECK:         map.call.elementwise @{{.*}}Add
module attributes {mo.device_info_mapping = {gpu = #M.device_info<"gpu", "cuda", "sm_100a", "", tile_based_fusion = true>}} {
mo.graph @matmul_reshape_add(%a: !mo.tensor<[256, 256], f32, gpu:0>, %b: !mo.tensor<[256, 256], f32, gpu:0>, %z: !mo.tensor<[128, 512], f32, gpu:0>) -> !mo.tensor<[128, 512], f32, gpu:0> {
  %0 = mo.matmul(%a, %b) : (!mo.tensor<[256, 256], f32, gpu:0>, !mo.tensor<[256, 256], f32, gpu:0>) -> !mo.tensor<[256, 256], f32, gpu:0>
  %1 = mo.static.reshape(%0) : !mo.tensor<[256, 256], f32, gpu:0> -> !mo.tensor<[128, 512], f32, gpu:0>
  %2 = mo.add(%1, %z) : !mo.tensor<[128, 512], f32, gpu:0>
  mo.output %2 : !mo.tensor<[128, 512], f32, gpu:0>
}
}
