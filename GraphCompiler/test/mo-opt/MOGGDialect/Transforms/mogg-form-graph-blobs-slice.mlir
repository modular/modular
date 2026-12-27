// RUN: mo-opt %s --pass-pipeline='builtin.module(mogg-import-packages{mojo-pkg-paths=%kernel_api_test_lib}, mo-to-map, map-outline-structured-kernel-bodies, mo.graph(map-livm, map.iter.opaque(canonicalize)), canonicalize, cse, map-to-mogg, mogg-conform-call-operands, mogg-form-graph-blobs{max-calls=100})' \
// RUN:   | FileCheck %s

// A mo.static.slice is a view its kernel builds from the sliced tensor and the
// output shape, so the loop that reads it forms one blob with the declarative
// calls around it. The second start counts from the end of a dynamic
// dimension.
// CHECK-LABEL: mo.graph @static_slice
// CHECK:       mogg.routine (%{{[^ ,]+}}, %{{[^ ,]+}} : !mo.tensor<[2, n], f32, gpu:0>, !mo.tensor<[2, 2], f32, gpu:0>)
// CHECK-NEXT:    inputs
// CHECK-NEXT:    outputs
// CHECK-NEXT:    context
// CHECK-NEXT:    dims
// CHECK-NEXT:    mogg.graph_blob {
// CHECK:           mogg.call.opaque
// CHECK:           mogg.tensor.create.static_slice(%{{[^,]+}}, %{{[^)]+}}) {{.*}}staticStart = array<i64: 0, -2>
// CHECK:           mogg.call.foreach
// CHECK:           mogg.call.opaque
// CHECK-NOT:   mogg.routine
// CHECK:       mo.output
mo.graph @static_slice<n>(%a: !mo.tensor<[2, n], f32, gpu:0>, %bias: !mo.tensor<[2, 2], f32, gpu:0>) -> !mo.tensor<[2, 2], f32, gpu:0> {
  %b = mo.custom [symbol = "map_lower_declarative", device = #M.device_ref<"gpu", 0>](%a) : (!mo.tensor<[2, n], f32, gpu:0>) -> !mo.tensor<[2, n], f32, gpu:0>
  %s = mo.static.slice[starts = [0, -2], steps = [1, 1]](%b) : !mo.tensor<[2, n], f32, gpu:0> -> !mo.tensor<[2, 2], f32, gpu:0>
  %c = mo.add(%s, %bias) : !mo.tensor<[2, 2], f32, gpu:0>
  %d = mo.custom [symbol = "map_lower_declarative", device = #M.device_ref<"gpu", 0>](%c) : (!mo.tensor<[2, 2], f32, gpu:0>) -> !mo.tensor<[2, 2], f32, gpu:0>
  mo.output %d : !mo.tensor<[2, 2], f32, gpu:0>
}
