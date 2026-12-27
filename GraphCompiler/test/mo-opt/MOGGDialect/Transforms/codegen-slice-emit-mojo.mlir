// RUN: mo-opt %s --split-input-file --mo-shape-inference --gc-pipeline-pre-jit="dump-mojo-text=true" -o /dev/null 2>&1 | FileCheck %s

// Constant starts and steps make the slice static, so its view is built from
// the input and the output shape.

// CHECK: var [[VIEW:[a-z_0-9]+]] = {{.*}}mogg_tensor_create_static_slice[output_static_shape = {{[a-z_0-9]+}}, static_starts = {{[a-z_0-9]+}}, static_steps = {{[a-z_0-9]+}}]({{[a-z_0-9]+}}, {{[a-z_0-9]+}}){{$}}
mo.graph @slice_static(%input: !mo.tensor<[10, 64], f32>) -> !mo.tensor<[3, 32], f32> {
  %start = mo.constant <#M.dense_array<1, 32> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<4, 64> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[3, 32], f32>
  mo.output %res : !mo.tensor<[3, 32], f32>
}

// -----

// Graph-argument bounds are read at run time, so the view takes them.

// CHECK: var [[VIEW:[a-z_0-9]+]] = {{.*}}mogg_tensor_create_slice[output_static_shape = {{[a-z_0-9]+}}, static_starts = {{[a-z_0-9]+}}, static_steps = {{[a-z_0-9]+}}]({{[a-z_0-9]+}}, {{[a-z_0-9]+}}, {{[a-z_0-9]+}}, {{[a-z_0-9]+}}){{$}}
mo.graph @slice_dynamic(
    %input: !mo.tensor<[10, 64], f32>,
    %start: !mo.tensor<[2], si64>,
    %stop: !mo.tensor<[2], si64>,
    %step: !mo.tensor<[2], si64>)
    -> !mo.tensor<[3, 32], f32> {
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[3, 32], f32>
  mo.output %res : !mo.tensor<[3, 32], f32>
}
