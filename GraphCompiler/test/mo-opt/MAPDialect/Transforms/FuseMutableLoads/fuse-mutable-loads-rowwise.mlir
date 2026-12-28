// RUN: mo-opt --mlir-print-local-scope %s --mogg-import-packages --mo-to-map --map-fuse-mutable-loads | FileCheck %s

// A load feeding a reduction fuses into the rowwise kernel: the kernel reads
// the buffer in place of a copy, and takes the load's chains, so the graph's
// chain now waits for the kernel's read.
// CHECK-LABEL: mo.graph @load_into_rowwise(
// CHECK-SAME:  %[[BUF:[^:]+]]: !mo.buffer<[2, 3], f32>
// CHECK:       %[[CH0:.*]] = mo.chain.create()
// CHECK-NOT:   mo.mutable.load(
// CHECK:       %[[SUM:.*]]:2 = map.iter.rowwise<[2, 3], axis = 0>
// CHECK-NEXT:  inputs (%[[BUF]]: !mo.buffer<[2, 3], f32>)
// CHECK:       chain(%[[CH0]]) -> (!mo.tensor<[1, 3], f32>, !mo.chain)
// CHECK:         map.load %[[BUF]][%{{.*}}] : !mo.buffer<[2, 3], f32>
// CHECK:       fusionInfo = #mogg.fusion<#mogg.fusion_mutable_load<[#mogg.fusion_leaf<"mo.mutable.load"{{.*}}, #mogg.fusion_leaf<"mo.reduce.add"{{.*}}]>>{{.*}}hasReadEffect = true
// CHECK:       mo.output %[[SUM]]#0, %[[SUM]]#1
mo.graph @load_into_rowwise(%buf: !mo.buffer<[2, 3], f32>) -> (!mo.tensor<[1, 3], f32>, !mo.chain) {
  %ch0 = mo.chain.create()
  %t, %ch1 = mo.mutable.load(%buf, %ch0) : (!mo.buffer<[2, 3], f32>, !mo.chain) -> (!mo.tensor<[2, 3], f32>, !mo.chain)
  %sum = mo.reduce.add(%t) : (!mo.tensor<[2, 3], f32>) -> !mo.tensor<[1, 3], f32>
  mo.output %sum, %ch1 : !mo.tensor<[1, 3], f32>, !mo.chain
}
