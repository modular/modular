// RUN: rm -rf %t && mkdir -p %t
// RUN: env MODULAR_DEBUG=ir-output-dir=%t mo-opt %s \
// RUN:   --mogg-import-packages="mojo-pkg-paths=%workspace_pkg" \
// RUN:   --mo-to-map --map-to-mogg --mogg-conform-call-operands \
// RUN:   --mogg-outline-routines --mogg-emit-mojo -verify-each=false
// RUN: FileCheck %s < %t/graph.mojo

// The launch passes the workspace to `execute_device` after the operands. `execute_configuration` takes the operands alone.

// CHECK: def {{__[A-Za-z0-9_]+}}({{.*}}, [[CTX:[A-Za-z0-9_]+]]: {{.*}}DeviceContext) raises:
// CHECK:   var [[WORKSPACE:[A-Za-z0-9_]+]] = _MoggWorkspace{{\[.*\]}}(
// CHECK:   var [[CONFIG:[A-Za-z0-9_]+]] = {{.*}}.WorkspaceExecuteDevice.execute_configuration([[OUT:[A-Za-z0-9_]+]], [[IN:[A-Za-z0-9_]+]])
// CHECK:   comptime [[OUT_T:[A-Za-z0-9_]+]] = type_of([[OUT]])
// CHECK:   comptime [[IN_T:[A-Za-z0-9_]+]] = type_of([[IN]])
// CHECK:   comptime [[WORKSPACE_T:[A-Za-z0-9_]+]] = type_of([[WORKSPACE]])
// CHECK:   def [[KERNEL:execute_device_[_0-9]+]]([[A0:[A-Za-z0-9_]+]]: [[OUT_T]].device_type, [[A1:[A-Za-z0-9_]+]]: [[IN_T]].device_type, [[A2:[A-Za-z0-9_]+]]: [[WORKSPACE_T]].device_type):
// CHECK-NEXT: {{.*}}.WorkspaceExecuteDevice.execute_device([[OUT_T]]([[A0]]), [[IN_T]]([[A1]]), [[WORKSPACE_T]]([[A2]]))
// CHECK:   builtin_primitives.primitives.mogg_launch_declarative{{\[}}[[KERNEL]]{{\]}}([[CTX]], [[CONFIG]], [[OUT]], [[IN]], [[WORKSPACE]])

mo.graph @workspace_execute_device(%a: !mo.tensor<[2, 3], f32>) -> !mo.tensor<[2, 3], f32> {
  %c = mo.custom [symbol = "workspace_execute_device", device = #M.device_ref<"cpu", 0>](%a) : (!mo.tensor<[2, 3], f32>) -> !mo.tensor<[2, 3], f32>
  mo.output %c : !mo.tensor<[2, 3], f32>
}
