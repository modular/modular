// RUN: mo-opt --mlir-print-local-scope %s --mogg-import-packages="mojo-pkg-paths=%workspace_pkg" --mo-to-map | FileCheck %s

// A kernel that takes a `Workspace` argument gets a buffer of bytes as its last
// input. `mogg.invoke_workspace_size` binds the size of the buffer to a new
// parameter, from the types of the tensor operands.

// The mutable input counts as a tensor operand, and the chain does not.

// CHECK-LABEL: mo.graph @workspace_execute
// CHECK: mogg.invoke_workspace_size[@{{.*}}WorkspaceExecute]<[[SIZE:workspace_size[0-9]+]]> [!mo.tensor<[D, 4], f32>, !mo.tensor<[4], f32>]
// CHECK: %[[WORKSPACE:.*]] = mo.buffer.create : !mo.buffer<{{\[}}[[SIZE]]], ui8>
// CHECK: map.iter.opaque
// CHECK: inputs (%[[A:.*]]: !mo.tensor<[D, 4], f32>, %[[B:.*]]: !mo.buffer<[4], f32>, %[[WORKSPACE]]: !mo.buffer<{{\[}}[[SIZE]]], ui8>, %{{.*}}: !mo.chain)
// CHECK: outputs (%[[O:.*]] : !mo.tensor<[D, 4], f32>, %{{.*}}: !mo.chain) {
// CHECK:   map.call.opaque @{{.*}}WorkspaceExecute[] inputs(%[[A]], %[[B]], %[[WORKSPACE]]) outputs(%[[O]])
mo.graph @workspace_execute<D>(%a: !mo.tensor<[D, 4], f32>, %b: !mo.buffer<[4], f32>) -> (!mo.tensor<[D, 4], f32>, !mo.chain) {
  %chain = mo.chain.create()
  %c, %outchain = mo.custom [symbol = "workspace_execute", device = #M.device_ref<"cpu", 0>](%a, %b, %chain) : (!mo.tensor<[D, 4], f32>, !mo.buffer<[4], f32>, !mo.chain) -> (!mo.tensor<[D, 4], f32>, !mo.chain)
  mo.output %c, %outchain : !mo.tensor<[D, 4], f32>, !mo.chain
}

// The buffer is on the device that the kernel executes on.

// CHECK-LABEL: mo.graph @workspace_execute_device
// CHECK: mogg.invoke_workspace_size[@{{.*}}WorkspaceExecuteDevice]<[[SIZE:workspace_size[0-9]+]]> [!mo.tensor<[2, 2], f32, gpu:0>]
// CHECK: %[[WORKSPACE:.*]] = mo.buffer.create : !mo.buffer<{{\[}}[[SIZE]]], ui8, gpu:0>
// CHECK: map.iter.opaque
// CHECK: inputs (%[[A:.*]]: !mo.tensor<[2, 2], f32, gpu:0>, %[[WORKSPACE]]: !mo.buffer<{{\[}}[[SIZE]]], ui8, gpu:0>)
// CHECK:   map.call.opaque @{{.*}}WorkspaceExecuteDevice[] inputs(%[[A]], %[[WORKSPACE]])
mo.graph @workspace_execute_device(%a: !mo.tensor<[2, 2], f32, gpu:0>) -> !mo.tensor<[2, 2], f32, gpu:0> {
  %c = mo.custom [symbol = "workspace_execute_device", device = #M.device_ref<"gpu", 0>](%a) : (!mo.tensor<[2, 2], f32, gpu:0>) -> !mo.tensor<[2, 2], f32, gpu:0>
  mo.output %c : !mo.tensor<[2, 2], f32, gpu:0>
}

// `inputTypes` has one type per tensor of a `TensorTuple`.

// CHECK-LABEL: mo.graph @workspace_tuple
// CHECK: mogg.invoke_workspace_size[@{{.*}}WorkspaceTuple]<[[SIZE:workspace_size[0-9]+]]> [!mo.tensor<[2], f32>, !mo.tensor<[3], f32>]
// CHECK: %[[WORKSPACE:.*]] = mo.buffer.create : !mo.buffer<{{\[}}[[SIZE]]], ui8>
// CHECK:   map.call.opaque @{{.*}}WorkspaceTuple[] inputs(%{{.*}}, %{{.*}}, %[[WORKSPACE]]) outputs
mo.graph @workspace_tuple(%x0: !mo.tensor<[2], f32>, %x1: !mo.tensor<[3], f32>) -> !mo.tensor<[4], f32> {
  %c = mo.custom [symbol = "workspace_tuple", device = #M.device_ref<"cpu", 0>](%x0, %x1) : (!mo.tensor<[2], f32>, !mo.tensor<[3], f32>) -> !mo.tensor<[4], f32>
  mo.output %c : !mo.tensor<[4], f32>
}

// A scalar input is not a tensor operand, so `inputTypes` leaves it out.

// CHECK-LABEL: mo.graph @workspace_scalar
// CHECK: mogg.invoke_workspace_size[@{{.*}}WorkspaceScalar]<[[SIZE:workspace_size[0-9]+]]> [!mo.tensor<[4], f32>]{{$}}
// CHECK: %[[WORKSPACE:.*]] = mo.buffer.create : !mo.buffer<{{\[}}[[SIZE]]], ui8>
// CHECK:   map.call.opaque @{{.*}}WorkspaceScalar[] inputs(%{{.*}}, %{{.*}}, %[[WORKSPACE]]) outputs
mo.graph @workspace_scalar(%x: !mo.tensor<[4], f32>, %s: !mo.tensor<[], f32>) -> !mo.tensor<[4], f32> {
  %c = mo.custom [symbol = "workspace_scalar", device = #M.device_ref<"cpu", 0>](%x, %s) : (!mo.tensor<[4], f32>, !mo.tensor<[], f32>) -> !mo.tensor<[4], f32>
  mo.output %c : !mo.tensor<[4], f32>
}

// `workspace_size` gets the kernel's parameters.

// CHECK-LABEL: mo.graph @workspace_param
// CHECK: mogg.invoke_workspace_size[@{{.*}}WorkspaceParam[factor = 3{{.*}}]]<[[SIZE:workspace_size[0-9]+]]> [!mo.tensor<[4], f32>]
// CHECK:   map.call.opaque @{{.*}}WorkspaceParam[factor = 3{{.*}}] inputs
mo.graph @workspace_param(%x: !mo.tensor<[4], f32>) -> !mo.tensor<[4], f32> {
  %c = mo.custom [symbol = "workspace_param", device = #M.device_ref<"cpu", 0>, parameters = {factor = 3}](%x) : (!mo.tensor<[4], f32>) -> !mo.tensor<[4], f32>
  mo.output %c : !mo.tensor<[4], f32>
}

// Each kernel call gets its own buffer and size parameter.

// CHECK-LABEL: mo.graph @two_calls
// CHECK: mogg.invoke_workspace_size[@{{.*}}WorkspaceExecuteDevice]<[[SIZE0:workspace_size[0-9]+]]> [
// CHECK: mo.buffer.create : !mo.buffer<{{\[}}[[SIZE0]]], ui8, gpu:0>
// CHECK: mogg.invoke_workspace_size[@{{.*}}WorkspaceExecuteDevice]<[[SIZE1:workspace_size[0-9]+]]> [
// CHECK: mo.buffer.create : !mo.buffer<{{\[}}[[SIZE1]]], ui8, gpu:0>
mo.graph @two_calls(%a: !mo.tensor<[2, 2], f32, gpu:0>) -> !mo.tensor<[2, 2], f32, gpu:0> {
  %b = mo.custom [symbol = "workspace_execute_device", device = #M.device_ref<"gpu", 0>](%a) : (!mo.tensor<[2, 2], f32, gpu:0>) -> !mo.tensor<[2, 2], f32, gpu:0>
  %c = mo.custom [symbol = "workspace_execute_device", device = #M.device_ref<"gpu", 0>](%b) : (!mo.tensor<[2, 2], f32, gpu:0>) -> !mo.tensor<[2, 2], f32, gpu:0>
  mo.output %c : !mo.tensor<[2, 2], f32, gpu:0>
}
