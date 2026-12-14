// RUN: mo-opt -verify-diagnostics %s

// The parameters that a `mogg.routine` declares depend on the dims its body
// takes, even when the routine has no inputs to name them.

#kf = #mogg.kernel_function<!lit.generator<() -> i1>, [], [], []>

mogg.kernel.decl @k registration = "test.k" execute = #kf workspace_size = #kf struct_params = [] is_user_defined = false

// expected-error @below {{cyclic reference between expressions defining and using parameters}}
mo.graph @size_depends_on_itself() {
  // expected-note @below {{parameter "S" is defined here, which references itself}}
  %0 = mogg.routine () -> !mogg.shape_func_result<1>
    context (%ctx)
    dims (%d: !mogg.dim<S>) attributes {device = #M.device_ref<"cpu", 0>, outputParamDecls = #kgen<param.decls[S : !kgen.scalar<si64>]>} {
    %shape = mogg.shape.create(%d) <shape = #mosh<ape[dyn]> : !mosh.ape> : !mogg.dim<S>
    %size = mogg.call.workspace_size @k(%shape) [!mo.tensor<[S], f32>]
    mogg.output %size : !mogg.shape_func_result<1>
  }
  mo.output
}
