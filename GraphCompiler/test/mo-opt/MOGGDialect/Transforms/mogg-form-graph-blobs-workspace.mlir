// RUN: mo-opt %s --mogg-import-packages="mojo-pkg-paths=%workspace_pkg" \
// RUN:   --mo-to-map --map-to-mogg --mogg-conform-call-operands \
// RUN:   --mogg-form-graph-blobs="max-calls=100" | FileCheck %s

// A routine reads its workspace buffer under no chain, and still joins a blob.
// The blob takes each routine's workspace buffer as an input.
// CHECK-LABEL: mo.graph @workspace
// CHECK:       %[[S0:.*]] = mo.buffer.create : !mo.buffer<[[[SIZE0:.*]]], ui8, gpu:0>
// CHECK:       %[[S1:.*]] = mo.buffer.create : !mo.buffer<[[[SIZE1:.*]]], ui8, gpu:0>
// CHECK:       %[[R:.*]]:2 = mogg.routine (%{{.*}}, %[[S0]], %[[S1]] :
// CHECK-NEXT:    inputs (%{{.*}}, %[[B0:[^ ,)]+]], %[[B1:[^ ,)]+]])
// CHECK:         mogg.graph_blob {
// CHECK:           %[[W0:.*]] = mogg.workspace.create(%[[B0]],
// CHECK:           mogg.call.opaque @{{.*}}WorkspaceExecuteDevice inputs(%{{.*}}, %[[W0]] :
// CHECK:           %[[W1:.*]] = mogg.workspace.create(%[[B1]],
// CHECK:           mogg.call.opaque @{{.*}}WorkspaceExecuteDevice inputs(%{{.*}}, %[[W1]] :
// CHECK:       mo.output %[[R]]#1
mo.graph @workspace(%a: !mo.tensor<[2, 3], f32, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0> {
  %b = mo.custom [symbol = "workspace_execute_device", device = #M.device_ref<"gpu", 0>](%a) : (!mo.tensor<[2, 3], f32, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0>
  %c = mo.custom [symbol = "workspace_execute_device", device = #M.device_ref<"gpu", 0>](%b) : (!mo.tensor<[2, 3], f32, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0>
  mo.output %c : !mo.tensor<[2, 3], f32, gpu:0>
}
