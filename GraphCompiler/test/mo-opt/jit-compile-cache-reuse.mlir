// RUN: rm -rf %t && mkdir -p %t
// RUN: env MODULAR_ENABLE_CACHE_LOGGING=1 MODULAR_CACHE_DIR=%t/cache mo-opt %s --gc-pipeline -o %t/cold.mlir 2> %t/cold.log
// RUN: FileCheck %s --check-prefix=COLD < %t/cold.log
// RUN: env MODULAR_ENABLE_CACHE_LOGGING=1 MODULAR_CACHE_DIR=%t/cache mo-opt %s --gc-pipeline -o %t/warm.mlir 2> %t/warm.log
// RUN: FileCheck %s --check-prefix=WARM < %t/warm.log
// RUN: FileCheck %s < %t/warm.mlir

mo.graph @base(
    %arg0: !mo.tensor<[20, 30], f32>,
    %arg1: !mo.tensor<[30, 40], f32>,
    %arg2: !mo.tensor<[40, 40], f32>,
    %arg3: !mo.tensor<[20, 40], f32>
) -> !mo.tensor<[20, 40], f32> {
    %matmul1 = mo.matmul(
        %arg0,
        %arg1
    ): (
        !mo.tensor<[20, 30], f32>,
        !mo.tensor<[30, 40], f32>
    ) -> !mo.tensor<[20, 40], f32>

    %matmul2 = mo.matmul(
        %matmul1,
        %arg2
    ): (
        !mo.tensor<[20, 40], f32>,
        !mo.tensor<[40, 40], f32>
    ) -> !mo.tensor<[20, 40], f32>

    %elemwise_res = mo.add(%matmul2, %arg3): !mo.tensor<[20, 40], f32>
    mo.output %elemwise_res: !mo.tensor<[20, 40], f32>
}

// COLD: compileMojoToBinary: compiling {{[1-9][0-9]*}} cache-miss kernels
// WARM: compileMojoToBinary: all kernels cached, no compilation needed
// CHECK-LABEL: mef.callable @base$init(
// CHECK-NOT: mef.output
// CHECK: mgp.module.load
// CHECK-SAME: dense_resource<archive_
// CHECK-NOT: dense_resource<archive_
// CHECK: mef.output
