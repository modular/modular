// RUN: mo-opt -split-input-file -verify-diagnostics %s

mo.graph @two_params() {
  // expected-error @below {{expected one output dimension parameter, the size of the workspace buffer}}
  mogg.invoke_workspace_size[@k]<S0, S1> [!mo.tensor<[4], f32>]
  mo.output
}

// -----

mo.graph @no_param() {
  // expected-error @below {{expected one output dimension parameter, the size of the workspace buffer}}
  mogg.invoke_workspace_size[@k] [!mo.tensor<[4], f32>]
  mo.output
}

// -----

mo.graph @non_dim_param() {
  // expected-error @below {{expected one output dimension parameter, the size of the workspace buffer}}
  mogg.invoke_workspace_size[@k]<S: i1> [!mo.tensor<[4], f32>]
  mo.output
}

// -----

mo.graph @non_tensor() {
  // expected-error @below {{attribute 'inputTypes' failed to satisfy constraint: MO tensor type array attribute}}
  mogg.invoke_workspace_size[@k]<S> [!mo.chain]
  mo.output
}

// -----

mo.graph @unknown_kernel() {
  // expected-error @below {{'k' does not refer to a kernel.decl op}}
  mogg.invoke_workspace_size[@k]<S> [!mo.tensor<[4], f32>]
  mo.output
}

// -----

mo.graph @not_a_kernel() {
  mo.output
}

mo.graph @kernel_is_a_graph() {
  // expected-error @below {{'not_a_kernel' does not refer to a kernel.decl op}}
  mogg.invoke_workspace_size[@not_a_kernel]<S> [!mo.tensor<[4], f32>]
  mo.output
}

// -----

#kf = #mogg.kernel_function<!lit.generator<() -> i1>, [], [], []>

mogg.kernel.decl @k registration = "test.k" execute = #kf struct_params = [] is_user_defined = false

mo.graph @kernel_without_workspace_size() {
  // expected-error @below {{kernel 'k' has no 'workspace_size' function}}
  mogg.invoke_workspace_size[@k]<S> [!mo.tensor<[4], f32>]
  mo.output
}

// -----

#kf = #mogg.kernel_function<!lit.generator<() -> i1>, [], [], []>

mogg.kernel.decl @k registration = "test.k" execute = #kf workspace_size = #kf struct_params = [] is_user_defined = false

// expected-error @below {{cyclic reference between expressions defining and using parameters}}
mo.graph @size_depends_on_itself() {
  // expected-note @below {{parameter "S" is defined here, which references itself}}
  mogg.invoke_workspace_size[@k]<S> [!mo.tensor<[S], f32>]
  mo.output
}

// -----

#kf = #mogg.kernel_function<!lit.generator<() -> i1>, [], [], []>

mogg.kernel.decl @k registration = "test.k" execute = #kf workspace_size = #kf struct_params = [] is_user_defined = false

// expected-error @below {{cyclic reference between expressions defining and using parameters}}
mo.graph @size_depends_on_itself_through_kernel_param() {
  // expected-note @below {{parameter "S" is defined here, which references itself}}
  mogg.invoke_workspace_size[@k[n = #kgen.param.decl.ref<"S"> : index]]<S> [!mo.tensor<[4], f32>]
  mo.output
}
