// RUN: mo-opt --gc-pipeline=kernel-library-paths="%kernel_api_test_pkg" %s -o %t.mlir
// RUN: mt --execute --input-shapes=2x3 --model-inputs=ones --result-output-style=full %t.mlir | FileCheck %s

// `workspace_add_size` takes a `Workspace` buffer of `factor * num_elements`
// bytes. It copies its input through the buffer and adds the size of the buffer
// to each element. The input shape is dynamic, so `workspace_size` runs at
// runtime: a 2x3 input of ones with `factor = 3` gets an 18-byte buffer, and
// each result is 1 + 18.

// CHECK-LABEL: --- Running 'workspace'
// CHECK: 'workspace' returned tensor<2x3xf32> [1.900000e+01, 1.900000e+01, 1.900000e+01, 1.900000e+01, 1.900000e+01, 1.900000e+01]
mo.graph @workspace<D0, D1>(%x: !mo.tensor<[D0, D1], f32>) -> !mo.tensor<[D0, D1], f32> {
  %res = mo.custom [symbol = "workspace_add_size", device = #M.device_ref<"cpu", 0>, parameters = {factor = 3}](%x) :
    (!mo.tensor<[D0, D1], f32>) -> !mo.tensor<[D0, D1], f32>
  mo.output %res : !mo.tensor<[D0, D1], f32>
}
