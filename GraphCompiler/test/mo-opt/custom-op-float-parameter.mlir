// RUN: mo-opt %s --gc-pipeline-pre-jit="constant-fold=false kernel-library-paths=%kernel_api_test_pkg dump-mojo-text=true" -o /dev/null 2>&1 | FileCheck %s

// A custom op's float parameter reaches the kernel as a Mojo float literal,
// whether it arrives as a rank-0 elements attribute (what `ops.custom` emits)
// or as a plain float attribute (what a composite op's `F32Attr` gives).

// CHECK-DAG: OpWithCustomParams.execute[{{.*}}custom_float = 2.5]
// CHECK-DAG: OpWithCustomParams.execute[{{.*}}custom_float = 3.5]

mo.graph @elements_float_param(%x: !mo.tensor<[4], f32>) -> !mo.tensor<[4], f32> {
  %res = mo.custom [symbol = "op_with_custom_params", device = #M.device_ref<"cpu", 0>, parameters = {"custom_int" = 42, "custom_i32" = -7, "custom_str" = "hello", "custom_dtype" = si32, "custom_float" = #M.dense_array<2.5> : tensor<f32>}] (%x) : (!mo.tensor<[4], f32>) -> !mo.tensor<[4], f32>
  mo.output %res : !mo.tensor<[4], f32>
}

mo.graph @plain_float_param(%x: !mo.tensor<[4], f32>) -> !mo.tensor<[4], f32> {
  %res = mo.custom [symbol = "op_with_custom_params", device = #M.device_ref<"cpu", 0>, parameters = {"custom_int" = 42, "custom_i32" = -7, "custom_str" = "hello", "custom_dtype" = si32, "custom_float" = 3.5 : f32}] (%x) : (!mo.tensor<[4], f32>) -> !mo.tensor<[4], f32>
  mo.output %res : !mo.tensor<[4], f32>
}
