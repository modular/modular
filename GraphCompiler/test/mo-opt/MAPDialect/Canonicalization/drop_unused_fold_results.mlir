// RUN: mo-opt %s --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_lib" --mo-to-map --canonicalize | FileCheck %s

// A reduction with several results, of which the graph reads one, stores only
// that one. The fold still computes every field, since combining partial
// results needs them.

// CHECK-LABEL: mo.graph @meanVarReadsM2
// CHECK:       %[[R:.*]] = map.iter.rowwise<[4, 16], axis = 1>
// CHECK-NEXT:  inputs ({{.*}})
// CHECK-NEXT:  outputs (%[[OUT:[^:]+]]: !mo.tensor<[4, 1], f32>)
// CHECK:         %{{.*}}, %{{.*}}, %[[M2:.*]] = map.iter.reduce @builtin_kernels.monoids.Welford
// CHECK:         map.store %[[OUT]][%{{.*}}] = %[[M2]]
// CHECK-NOT:     map.store
// CHECK:       mo.output %[[R]]
mo.graph @meanVarReadsM2(%x: !mo.tensor<[4, 16], f32>) -> !mo.tensor<[4, 1], f32> {
  %count, %mean, %m2 = mo.reduce.mean_var(%x) : (!mo.tensor<[4, 16], f32>) -> (!mo.tensor<[4, 1], f32>, !mo.tensor<[4, 1], f32>, !mo.tensor<[4, 1], f32>)
  mo.output %m2 : !mo.tensor<[4, 1], f32>
}

// CHECK-LABEL: mo.graph @argMaxReadsIndex
// CHECK:       %[[R:.*]] = map.iter.rowwise<[4, 16], axis = 1>
// CHECK-NEXT:  inputs ({{.*}})
// CHECK-NEXT:  outputs (%[[OUT:[^:]+]]: !mo.tensor<[4, 1], si64>)
// CHECK:         %{{.*}}, %[[IDX:.*]] = map.iter.reduce @builtin_kernels.monoids.ArgMax
// CHECK:         map.store %[[OUT]][%{{.*}}] = %[[IDX]]
// CHECK-NOT:     map.store
// CHECK:       mo.output %[[R]]
mo.graph @argMaxReadsIndex(%x: !mo.tensor<[4, 16], bf16>) -> !mo.tensor<[4, 1], si64> {
  %v, %i = mo.custom [symbol = "reduction.arg_max.tmp", device = #M.device_ref<"cpu", 0>](%x) : (!mo.tensor<[4, 16], bf16>) -> (!mo.tensor<[4, 1], bf16>, !mo.tensor<[4, 1], si64>)
  mo.output %i : !mo.tensor<[4, 1], si64>
}
