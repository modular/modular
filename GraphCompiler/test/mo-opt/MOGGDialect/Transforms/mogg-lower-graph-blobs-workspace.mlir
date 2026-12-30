// RUN: mo-opt %s --mlir-very-unsafe-disable-verifier-on-parsing \
// RUN:   --mogg-import-packages="mojo-pkg-paths=%workspace_pkg" \
// RUN:   --mogg-lower-graph-blobs --canonicalize | FileCheck %s
//
// The call names a kernel declaration that only exists once
// `--mogg-import-packages` has run, so parse-time verification is disabled.

// `execute_configuration` takes the operands alone. The workspace buffer and its
// size cross the launch, and the kernel rebuilds the workspace for
// `execute_device`.

// CHECK-LABEL: mo.graph @workspace
// CHECK:        inputs (%[[A:[^ ,)]+]], %[[S:[^ ,)]+]])
// CHECK-NEXT:   outputs (%[[B:[^ ,)]+]])
// CHECK-NEXT:   context (%[[CTX:[^ ,)]+]])
// CHECK-NEXT:   dims (%[[SIZE:[^ :]+]]: !mogg.dim<Size>)
// CHECK:        %[[CFG:.+]] = mogg.call.execute_configuration @WorkspaceStubs.workspace_kernels.WorkspaceExecuteDevice inputs(%{{.+}} : !mogg.tensor) outputs(%{{.+}} : !mogg.tensor){{$}}
// CHECK:        mogg.graph_blob.launch context(%[[CTX]]) config(%{{.+}}) args {%[[X:[^ ]+]] = %[[A]] : !mogg.pointer, %[[P:[^ ]+]] = %[[S]] : !mogg.pointer, %[[N:[^ ]+]] = %[[SIZE]] : !mogg.dim<Size>, %[[Y:[^ ]+]] = %[[B]] : !mogg.pointer,
// CHECK-NEXT:     mogg.graph_blob.call
// CHECK:            %[[IN:.+]] = mogg.trait.create(%{{.+}}) contract = <{role = input,
// CHECK:            %[[SHAPE:.+]] = mogg.shape.create(%[[N]])
// CHECK-NEXT:       %[[WORKSPACE:.+]] = mogg.workspace.create(%[[P]], %[[SHAPE]])
// CHECK:            %[[OUT:.+]] = mogg.trait.create(%{{.+}}) contract = <{role = output,
// CHECK-NEXT:       mogg.call.execute_device @WorkspaceStubs.workspace_kernels.WorkspaceExecuteDevice inputs(%[[IN]], %[[WORKSPACE]] : !mogg.tensor, !mogg.workspace) outputs(%[[OUT]] : !mogg.tensor){{$}}
mo.graph @workspace<Size>(%arg0: !mo.tensor<[2, 3], f32, gpu:0>, %arg1: !mo.buffer<[Size], ui8, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0> {
  %0 = mogg.routine (%arg0, %arg1 : !mo.tensor<[2, 3], f32, gpu:0>, !mo.buffer<[Size], ui8, gpu:0>) -> !mo.tensor<[2, 3], f32, gpu:0>
    inputs (%a, %s)
    outputs (%b)
    context (%ctx)
    dims (%size: !mogg.dim<Size>) attributes {device = #M.device_ref<"gpu", 0>} {
    mogg.graph_blob {
      %s0 = mogg.shape.create() <shape = #mosh<ape[2, 3]> : !mosh.ape>
      %a0 = mogg.tensor.create(%a, %s0) <device = "gpu", elementType = f32, io = Input, mut = false, shapeAttr = #mosh<ape[2, 3]> : !mosh.ape> : !mogg.tensor
      %s1 = mogg.shape.create(%size) <shape = #mosh<ape[dyn]> : !mosh.ape> : !mogg.dim<Size>
      %t0 = mogg.workspace.create(%s, %s1)
      %s2 = mogg.shape.create() <shape = #mosh<ape[2, 3]> : !mosh.ape>
      %b0 = mogg.tensor.create(%b, %s2) <device = "gpu", elementType = f32, io = Output, mut = true, shapeAttr = #mosh<ape[2, 3]> : !mosh.ape> : !mogg.tensor
      %a1 = mogg.trait.create(%a0) contract = <{role = input, fused = false, access = none, capabilities = none}>, device = "gpu" : (!mogg.tensor) -> !mogg.tensor
      %b1 = mogg.trait.create(%b0) contract = <{role = output, fused = false, access = none, capabilities = none}>, device = "gpu" : (!mogg.tensor) -> !mogg.tensor
      mogg.call.opaque @WorkspaceStubs.workspace_kernels.WorkspaceExecuteDevice inputs(%a1, %t0 : !mogg.tensor, !mogg.workspace) outputs(%b1 : !mogg.tensor) context(%ctx : !mogg.context)
    }
  }
  mo.output %0 : !mo.tensor<[2, 3], f32, gpu:0>
}
