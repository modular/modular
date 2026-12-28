// RUN: mo-opt %s --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_lib" \
// RUN:   --mo-to-map --map-fuse-kernels --map-outline-structured-kernel-bodies \
// RUN:   --canonicalize --cse --map-livm --map-flatten-shapes --map-to-mogg \
// RUN:   --mogg-conform-call-operands --mogg-form-graph-blobs="max-calls=100" \
// RUN:   | FileCheck %s

// A same-shape elementwise loop reads and writes collapsed views
// of its tensors, which the blob kernel rebuilds,
// so the loop joins the blob between the two declarative calls.
// CHECK-LABEL: mo.graph @declarative_collapsed_elementwise_declarative
// CHECK:       mogg.routine
// CHECK:         mogg.graph_blob {
// CHECK:           mogg.call.opaque @{{.*}}MapLowerDeclarative
// CHECK:           mogg.tensor.create.collapse
// CHECK:           mogg.call.foreach @builtin_primitives.primitives._foreach
// CHECK:           mogg.call.opaque @{{.*}}MapLowerDeclarative
// CHECK-NOT:   mogg.routine
// CHECK:       mo.output
mo.graph @declarative_collapsed_elementwise_declarative(%a: !mo.tensor<[2, 2], f32, gpu:0>, %bias: !mo.tensor<[2, 2], f32, gpu:0>) -> !mo.tensor<[2, 2], f32, gpu:0> {
  %b = mo.custom [symbol = "map_lower_declarative", device = #M.device_ref<"gpu", 0>](%a) : (!mo.tensor<[2, 2], f32, gpu:0>) -> !mo.tensor<[2, 2], f32, gpu:0>
  %c = mo.add(%b, %bias) : !mo.tensor<[2, 2], f32, gpu:0>
  %d = mo.custom [symbol = "map_lower_declarative", device = #M.device_ref<"gpu", 0>](%c) : (!mo.tensor<[2, 2], f32, gpu:0>) -> !mo.tensor<[2, 2], f32, gpu:0>
  mo.output %d : !mo.tensor<[2, 2], f32, gpu:0>
}

// A symbolic dim is merged into a new graph dim, and the loop still joins.
// CHECK-LABEL: mo.graph @declarative_collapsed_elementwise_declarative_symbolic
// CHECK:       mogg.routine
// CHECK:         mogg.graph_blob {
// CHECK:           mogg.call.opaque @{{.*}}MapLowerDeclarative
// CHECK:           mogg.tensor.create.collapse
// CHECK:           mogg.call.foreach @builtin_primitives.primitives._foreach
// CHECK:           mogg.call.opaque @{{.*}}MapLowerDeclarative
// CHECK-NOT:   mogg.routine
// CHECK:       mo.output
mo.graph @declarative_collapsed_elementwise_declarative_symbolic<T>(%a: !mo.tensor<[T, 4], f32, gpu:0>, %bias: !mo.tensor<[T, 4], f32, gpu:0>) -> !mo.tensor<[T, 4], f32, gpu:0> {
  %b = mo.custom [symbol = "map_lower_declarative", device = #M.device_ref<"gpu", 0>](%a) : (!mo.tensor<[T, 4], f32, gpu:0>) -> !mo.tensor<[T, 4], f32, gpu:0>
  %c = mo.add(%b, %bias) : !mo.tensor<[T, 4], f32, gpu:0>
  %d = mo.custom [symbol = "map_lower_declarative", device = #M.device_ref<"gpu", 0>](%c) : (!mo.tensor<[T, 4], f32, gpu:0>) -> !mo.tensor<[T, 4], f32, gpu:0>
  mo.output %d : !mo.tensor<[T, 4], f32, gpu:0>
}
