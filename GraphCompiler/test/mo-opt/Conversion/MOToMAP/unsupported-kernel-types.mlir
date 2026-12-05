// RUN: mo-opt %s --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_lib" --mo-to-map --split-input-file --verify-diagnostics

// A kernel argument or result of a struct type no graph value can bind to is
// reported, with the type's name, when an op uses the kernel.

mo.graph @structArgument(%input: !mo.tensor<[1], si32>) -> !mo.tensor<[1], si32> {
  // expected-error-re @below {{failed to map operands to kernel: {{.*}}Detail: unsupported kernel argument type '{{.*}}UnsupportedStruct'}}
  %res = mo.custom [symbol = "kernel_with_struct_argument", device = #M.device_ref<"cpu", 0>](%input) : (!mo.tensor<[1], si32>) -> !mo.tensor<[1], si32>
  mo.output %res : !mo.tensor<[1], si32>
}

// -----

mo.graph @structResult() -> !mo.tensor<[1], si32> {
  // expected-error-re @below {{failed to map operands to kernel: Op 'kernel_returning_struct': kernel returns unsupported type '{{.*}}UnsupportedStruct'}}
  %res = mo.custom [symbol = "kernel_returning_struct", device = #M.device_ref<"cpu", 0>]() : () -> !mo.tensor<[1], si32>
  mo.output %res : !mo.tensor<[1], si32>
}
