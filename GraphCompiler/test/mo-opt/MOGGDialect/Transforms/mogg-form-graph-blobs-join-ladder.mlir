// RUN: mo-opt %s --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_lib" \
// RUN:   --mo-to-map --map-to-mogg --mogg-conform-call-operands \
// RUN:   --mogg-form-graph-blobs="max-calls=100" | FileCheck %s

// Chain joins that read each other form a DAG with 2^32 paths from the first
// routine's chain to the graph's output. Formation checks each join once, so
// the first routine still joins a blob with the second, and the pass finishes.
// CHECK-LABEL: mo.graph @join_ladder
// CHECK-COUNT-64: mo.chain.create(%{{[^ ]+}}, %{{[^ ]+}})
// CHECK:       mogg.routine
// CHECK:         mogg.graph_blob {
// CHECK-COUNT-2:   mogg.call.opaque
// CHECK-NOT:   mogg.routine
// CHECK:       mo.output
mo.graph @join_ladder(%a: !mo.tensor<[2, 2], f32>, %cache: !mo.buffer<[2, 2], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.chain, !mo.chain) {
  %ch0 = mo.chain.create()
  %b, %ch1 = mo.custom [symbol = "map_lower_declarative_inplace", device = #M.device_ref<"gpu", 0>](%a, %cache, %ch0) : (!mo.tensor<[2, 2], f32>, !mo.buffer<[2, 2], f32>, !mo.chain) -> (!mo.tensor<[2, 2], f32>, !mo.chain)
  %x0 = mo.chain.create(%ch1, %ch0) : !mo.chain, !mo.chain
  %y0 = mo.chain.create(%ch0, %ch1) : !mo.chain, !mo.chain
  %x1 = mo.chain.create(%x0, %y0) : !mo.chain, !mo.chain
  %y1 = mo.chain.create(%y0, %x0) : !mo.chain, !mo.chain
  %x2 = mo.chain.create(%x1, %y1) : !mo.chain, !mo.chain
  %y2 = mo.chain.create(%y1, %x1) : !mo.chain, !mo.chain
  %x3 = mo.chain.create(%x2, %y2) : !mo.chain, !mo.chain
  %y3 = mo.chain.create(%y2, %x2) : !mo.chain, !mo.chain
  %x4 = mo.chain.create(%x3, %y3) : !mo.chain, !mo.chain
  %y4 = mo.chain.create(%y3, %x3) : !mo.chain, !mo.chain
  %x5 = mo.chain.create(%x4, %y4) : !mo.chain, !mo.chain
  %y5 = mo.chain.create(%y4, %x4) : !mo.chain, !mo.chain
  %x6 = mo.chain.create(%x5, %y5) : !mo.chain, !mo.chain
  %y6 = mo.chain.create(%y5, %x5) : !mo.chain, !mo.chain
  %x7 = mo.chain.create(%x6, %y6) : !mo.chain, !mo.chain
  %y7 = mo.chain.create(%y6, %x6) : !mo.chain, !mo.chain
  %x8 = mo.chain.create(%x7, %y7) : !mo.chain, !mo.chain
  %y8 = mo.chain.create(%y7, %x7) : !mo.chain, !mo.chain
  %x9 = mo.chain.create(%x8, %y8) : !mo.chain, !mo.chain
  %y9 = mo.chain.create(%y8, %x8) : !mo.chain, !mo.chain
  %x10 = mo.chain.create(%x9, %y9) : !mo.chain, !mo.chain
  %y10 = mo.chain.create(%y9, %x9) : !mo.chain, !mo.chain
  %x11 = mo.chain.create(%x10, %y10) : !mo.chain, !mo.chain
  %y11 = mo.chain.create(%y10, %x10) : !mo.chain, !mo.chain
  %x12 = mo.chain.create(%x11, %y11) : !mo.chain, !mo.chain
  %y12 = mo.chain.create(%y11, %x11) : !mo.chain, !mo.chain
  %x13 = mo.chain.create(%x12, %y12) : !mo.chain, !mo.chain
  %y13 = mo.chain.create(%y12, %x12) : !mo.chain, !mo.chain
  %x14 = mo.chain.create(%x13, %y13) : !mo.chain, !mo.chain
  %y14 = mo.chain.create(%y13, %x13) : !mo.chain, !mo.chain
  %x15 = mo.chain.create(%x14, %y14) : !mo.chain, !mo.chain
  %y15 = mo.chain.create(%y14, %x14) : !mo.chain, !mo.chain
  %x16 = mo.chain.create(%x15, %y15) : !mo.chain, !mo.chain
  %y16 = mo.chain.create(%y15, %x15) : !mo.chain, !mo.chain
  %x17 = mo.chain.create(%x16, %y16) : !mo.chain, !mo.chain
  %y17 = mo.chain.create(%y16, %x16) : !mo.chain, !mo.chain
  %x18 = mo.chain.create(%x17, %y17) : !mo.chain, !mo.chain
  %y18 = mo.chain.create(%y17, %x17) : !mo.chain, !mo.chain
  %x19 = mo.chain.create(%x18, %y18) : !mo.chain, !mo.chain
  %y19 = mo.chain.create(%y18, %x18) : !mo.chain, !mo.chain
  %x20 = mo.chain.create(%x19, %y19) : !mo.chain, !mo.chain
  %y20 = mo.chain.create(%y19, %x19) : !mo.chain, !mo.chain
  %x21 = mo.chain.create(%x20, %y20) : !mo.chain, !mo.chain
  %y21 = mo.chain.create(%y20, %x20) : !mo.chain, !mo.chain
  %x22 = mo.chain.create(%x21, %y21) : !mo.chain, !mo.chain
  %y22 = mo.chain.create(%y21, %x21) : !mo.chain, !mo.chain
  %x23 = mo.chain.create(%x22, %y22) : !mo.chain, !mo.chain
  %y23 = mo.chain.create(%y22, %x22) : !mo.chain, !mo.chain
  %x24 = mo.chain.create(%x23, %y23) : !mo.chain, !mo.chain
  %y24 = mo.chain.create(%y23, %x23) : !mo.chain, !mo.chain
  %x25 = mo.chain.create(%x24, %y24) : !mo.chain, !mo.chain
  %y25 = mo.chain.create(%y24, %x24) : !mo.chain, !mo.chain
  %x26 = mo.chain.create(%x25, %y25) : !mo.chain, !mo.chain
  %y26 = mo.chain.create(%y25, %x25) : !mo.chain, !mo.chain
  %x27 = mo.chain.create(%x26, %y26) : !mo.chain, !mo.chain
  %y27 = mo.chain.create(%y26, %x26) : !mo.chain, !mo.chain
  %x28 = mo.chain.create(%x27, %y27) : !mo.chain, !mo.chain
  %y28 = mo.chain.create(%y27, %x27) : !mo.chain, !mo.chain
  %x29 = mo.chain.create(%x28, %y28) : !mo.chain, !mo.chain
  %y29 = mo.chain.create(%y28, %x28) : !mo.chain, !mo.chain
  %x30 = mo.chain.create(%x29, %y29) : !mo.chain, !mo.chain
  %y30 = mo.chain.create(%y29, %x29) : !mo.chain, !mo.chain
  %x31 = mo.chain.create(%x30, %y30) : !mo.chain, !mo.chain
  %y31 = mo.chain.create(%y30, %x30) : !mo.chain, !mo.chain
  %c = mo.custom [symbol = "map_lower_declarative", device = #M.device_ref<"gpu", 0>](%b) : (!mo.tensor<[2, 2], f32>) -> !mo.tensor<[2, 2], f32>
  mo.output %c, %x31, %y31 : !mo.tensor<[2, 2], f32>, !mo.chain, !mo.chain
}
