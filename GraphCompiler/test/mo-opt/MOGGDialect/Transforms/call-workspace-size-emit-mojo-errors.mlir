// RUN: mo-opt %s --mlir-very-unsafe-disable-verifier-on-parsing --mogg-import-packages="mojo-pkg-paths=%workspace_pkg" --mogg-emit-mojo --verify-diagnostics -o /dev/null
//
// The hand-written `mogg.call.workspace_size` names a kernel declaration that
// only exists once `--mogg-import-packages` has run, so parse-time
// verification is disabled; every pass still verifies its output.

// `WorkspaceExecute.workspace_size` takes two single tensors.

mogg.func @too_few_tensors private (%ctx: !mogg.context) -> !mogg.shape_func_result<1> attributes {abi = #mogg.abi<MOGG>, constantResources = [], device = "cpu", fusionInfo = #mogg.fusion<#mogg.fusion_leaf<"mogg.invoke_workspace_size">>} {
  %a = mogg.shape.create() <shape = #mosh<ape[4]> : !mosh.ape>
  // expected-error@+2 {{could not be lowered to Mojo}}
  // expected-error@+1 {{got 1 tensor(s) for the 2 argument(s) of 'WorkspaceStubs.workspace_kernels.WorkspaceExecute.workspace_size'}}
  %size = mogg.call.workspace_size @WorkspaceStubs.workspace_kernels.WorkspaceExecute(%a) [!mo.tensor<[4], f32>]
  mogg.output %size : !mogg.shape_func_result<1>
}
