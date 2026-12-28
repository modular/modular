// A CPU custom op calls a function that exists only in the bitcode library
// embedded in its package.

// RUN: rm -rf %t && mkdir -p %t
// RUN: kgen %S/inputs/bitcode_add_one.mojo -emit=llvm-bitcode -o %t/add_one.bc
// RUN: mojo precompile %S/inputs/BitcodeOps --bitcode-libs=%t/add_one.bc -o %t/bitcode_ops.mojoc
// RUN: mo-opt %s --gc-pipeline="constant-fold=false kernel-library-paths=%t/bitcode_ops.mojoc" -o %t/out.mlir
// RUN: mt --execute --result-output-style=full %t/out.mlir | FileCheck %s

// CHECK-LABEL: --- Running 'custom_op_bitcode':
// CHECK-NEXT: 'custom_op_bitcode' returned tensor<4xf32> [1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00]
mo.graph @custom_op_bitcode() -> !mo.tensor<[4], f32> {
  %x = mo.constant <#M.dense_array<0.0, 1.0, 2.0, 3.0> : tensor<4xf32>> : !mo.tensor<[4], f32>
  %0 = mo.custom [symbol = "bitcode_add_one", device = #M.device_ref<"cpu", 0>](%x) : (!mo.tensor<[4], f32>) -> !mo.tensor<[4], f32>
  mo.output %0 : !mo.tensor<[4], f32>
}
