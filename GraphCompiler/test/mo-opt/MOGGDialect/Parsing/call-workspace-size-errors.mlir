// RUN: mo-opt -split-input-file -verify-diagnostics %s

mo.graph @shape_count() {
  // expected-error @below {{expected one shape per input type, got 0 shape(s) for 1 type(s)}}
  %size = mogg.call.workspace_size @k() [!mo.tensor<[4], f32>]
  mo.output
}

// -----

mo.graph @unknown_kernel() {
  // expected-error @below {{'k' does not refer to a kernel.decl op}}
  %size = mogg.call.workspace_size @k() []
  mo.output
}

// -----

#kf = #mogg.kernel_function<!lit.generator<() -> i1>, [], [], []>

mogg.kernel.decl @k registration = "test.k" execute = #kf struct_params = [] is_user_defined = false

mo.graph @kernel_without_workspace_size() {
  // expected-error @below {{kernel 'k' has no 'workspace_size' function}}
  %size = mogg.call.workspace_size @k() []
  mo.output
}
