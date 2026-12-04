// RUN: mo-opt --mlir-print-local-scope %s --mogg-import-packages="mojo-pkg-paths=%workspace_pkg" --mo-to-map --map-to-mogg --mogg-conform-call-operands | FileCheck %s

// The workspace is the last input of the call and no operand of the kernel. It
// stays after the operands, which are packed without it.

// CHECK-LABEL: mo.graph @workspace_tuple
// CHECK:   %[[WORKSPACE:.*]] = mogg.workspace.create(
// CHECK:   %[[XS:.*]] = mogg.tuple.create(%{{.*}}, %{{.*}}) variadic_abi = <tensor_tuple>
// CHECK:   mogg.call.opaque @{{.*}}WorkspaceTuple inputs(%[[XS]], %[[WORKSPACE]] : !mogg.tuple, !mogg.workspace)
mo.graph @workspace_tuple(%x0: !mo.tensor<[2], f32>, %x1: !mo.tensor<[3], f32>) -> !mo.tensor<[4], f32> {
  %c = mo.custom [symbol = "workspace_tuple", device = #M.device_ref<"cpu", 0>](%x0, %x1) : (!mo.tensor<[2], f32>, !mo.tensor<[3], f32>) -> !mo.tensor<[4], f32>
  mo.output %c : !mo.tensor<[4], f32>
}
