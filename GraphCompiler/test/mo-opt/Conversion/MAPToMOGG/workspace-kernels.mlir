// RUN: mo-opt --mlir-print-local-scope %s --mogg-import-packages="mojo-pkg-paths=%workspace_pkg" --mo-to-map --map-to-mogg | FileCheck %s

// A `mogg.invoke_workspace_size` becomes a `mogg.routine` with no inputs, which
// calls the kernel's `workspace_size` function on the shape of each tensor and
// declares the size. The kernel's routine takes the workspace buffer as its last
// input and builds the kernel's workspace from it.

// CHECK-LABEL: mo.graph @workspace_execute_device
// CHECK: mogg.routine () -> !mogg.shape_func_result<1>
// CHECK-NEXT: context (%{{.*}})
// CHECK-NEXT: dims (%[[D:.*]]: !mogg.dim<D>) attributes {device = #M.device_ref<"cpu", 0>, {{.*}}outputParamDecls = #kgen<param.decls[[[SIZE:.*]] : !kgen.scalar<si64>]>} {
// CHECK-NEXT:   %[[SHAPE:.*]] = mogg.shape.create(%[[D]]) <shape = #mosh<ape[dyn, 2]> : !mosh.ape> : !mogg.dim<D>
// CHECK-NEXT:   %[[RES:.*]] = mogg.call.workspace_size @{{.*}}WorkspaceExecuteDevice(%[[SHAPE]]) [!mo.tensor<[D, 2], f32, gpu:0>]
// CHECK-NEXT:   mogg.output %[[RES]] : !mogg.shape_func_result<1>
// CHECK-NEXT: }
// CHECK: %[[BUF:.*]] = mo.buffer.create : !mo.buffer<{{\[}}[[SIZE]]], ui8, gpu:0>
// CHECK: mogg.routine (%{{.*}}, %[[BUF]] : !mo.tensor<[D, 2], f32, gpu:0>, !mo.buffer<{{\[}}[[SIZE]]], ui8, gpu:0>) -> !mo.tensor<[D, 2], f32, gpu:0>
// CHECK-NEXT: inputs (%{{.*}}, %[[PTR:.*]])
// CHECK: dims (%{{.*}}: !mogg.dim<D>, %[[N:.*]]: !mogg.dim<[[SIZE]]>)
// CHECK:   %[[NSHAPE:.*]] = mogg.shape.create(%[[N]]) <shape = #mosh<ape[dyn]> : !mosh.ape> : !mogg.dim<[[SIZE]]>
// CHECK:   %[[WORKSPACE:.*]] = mogg.workspace.create(%[[PTR]], %[[NSHAPE]])
// CHECK:   mogg.call.opaque @{{.*}}WorkspaceExecuteDevice inputs(%{{.*}}, %[[WORKSPACE]] : !mogg.tensor, !mogg.workspace) outputs(%{{.*}} : !mogg.tensor)
mo.graph @workspace_execute_device<D>(%a: !mo.tensor<[D, 2], f32, gpu:0>) -> !mo.tensor<[D, 2], f32, gpu:0> {
  %c = mo.custom [symbol = "workspace_execute_device", device = #M.device_ref<"gpu", 0>](%a) : (!mo.tensor<[D, 2], f32, gpu:0>) -> !mo.tensor<[D, 2], f32, gpu:0>
  mo.output %c : !mo.tensor<[D, 2], f32, gpu:0>
}

// The call gets one shape per tensor of a `TensorTuple`.

// CHECK-LABEL: mo.graph @workspace_tuple
// CHECK:   %[[S0:.*]] = mogg.shape.create() <shape = #mosh<ape[2]>
// CHECK:   %[[S1:.*]] = mogg.shape.create() <shape = #mosh<ape[3]>
// CHECK:   mogg.call.workspace_size @{{.*}}WorkspaceTuple(%[[S0]], %[[S1]]) [!mo.tensor<[2], f32>, !mo.tensor<[3], f32>]
mo.graph @workspace_tuple(%x0: !mo.tensor<[2], f32>, %x1: !mo.tensor<[3], f32>) -> !mo.tensor<[4], f32> {
  %c = mo.custom [symbol = "workspace_tuple", device = #M.device_ref<"cpu", 0>](%x0, %x1) : (!mo.tensor<[2], f32>, !mo.tensor<[3], f32>) -> !mo.tensor<[4], f32>
  mo.output %c : !mo.tensor<[4], f32>
}

// The workspace is not an operand of the kernel, so a fused input before it
// still gets the contract of the kernel argument it binds.

// CHECK-LABEL: mo.graph @workspace_fused_input
// CHECK:   %[[WORKSPACE:.*]] = mogg.workspace.create(
// CHECK:   %[[X:.*]] = mogg.tensor.create.prologue {{.*}} contract = <{role = input, fused = true, access = load, capabilities = load}>
// CHECK:   mogg.call.opaque @{{.*}}WorkspaceFusedInput inputs(%[[X]], %[[WORKSPACE]] : !mogg.tensor, !mogg.workspace)
mo.graph @workspace_fused_input(%x: !mo.tensor<[2, 2], f32>) -> !mo.tensor<[2, 2], f32> {
  %c = mo.custom [symbol = "workspace_fused_input", device = #M.device_ref<"cpu", 0>](%x) : (!mo.tensor<[2, 2], f32>) -> !mo.tensor<[2, 2], f32>
  mo.output %c : !mo.tensor<[2, 2], f32>
}

// The call gets the kernel's parameters.

// CHECK-LABEL: mo.graph @workspace_param
// CHECK:   mogg.call.workspace_size @{{.*}}WorkspaceParam[factor = 3{{.*}}](%{{.*}}) [!mo.tensor<[4], f32>]
mo.graph @workspace_param(%x: !mo.tensor<[4], f32>) -> !mo.tensor<[4], f32> {
  %c = mo.custom [symbol = "workspace_param", device = #M.device_ref<"cpu", 0>, parameters = {factor = 3}](%x) : (!mo.tensor<[4], f32>) -> !mo.tensor<[4], f32>
  mo.output %c : !mo.tensor<[4], f32>
}
