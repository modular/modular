// RUN: mo-opt %s \
// RUN:   --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_lib" \
// RUN:   --mo-materialize-signal-buffers --mo-mark-stable-tensors --cse \
// RUN:   | FileCheck %s

// In a device graph, the allreduce that replaces a pure one is split into one
// bundled op per device, each reading the buffers the pass created.
// CHECK-LABEL: mo.graph @pure_allreduce
// CHECK-DAG: %[[SIG:.*]]:2 = mo.signal_buffers.create : !mo.buffer<[294387728], ui8, gpu:0>, !mo.buffer<[294387728], ui8, gpu:1>
// CHECK-DAG: %[[CH:.*]] = mo.chain.create()
// CHECK-DAG: %[[STA:.*]] = mo.stable.create %arg0
// CHECK-DAG: %[[STB:.*]] = mo.stable.create %arg1
// CHECK: %[[O0:.*]], %{{.*}} = mo.bundled.allreduce.sum(%[[STA]], %[[STB]], %[[SIG]]#0, %[[SIG]]#1, %[[CH]]) <peer_rank = 0>
// CHECK: %[[O1:.*]], %{{.*}} = mo.bundled.allreduce.sum(%[[STA]], %[[STB]], %[[SIG]]#0, %[[SIG]]#1, %[[CH]]) <peer_rank = 1>
// CHECK-NOT: mo.distributed.
// CHECK: mo.output %[[O0]], %[[O1]]
mo.graph @pure_allreduce(%arg0: !mo.tensor<[4], f32, gpu:0>, %arg1: !mo.tensor<[4], f32, gpu:1>) -> (!mo.tensor<[4], f32, gpu:0>, !mo.tensor<[4], f32, gpu:1>) attributes {isDeviceGraph} {
  %out:2 = mo.distributed.pure.allreduce.sum(%arg0, %arg1) : (!mo.tensor<[4], f32, gpu:0>, !mo.tensor<[4], f32, gpu:1>) -> (!mo.tensor<[4], f32, gpu:0>, !mo.tensor<[4], f32, gpu:1>)
  mo.output %out#0, %out#1 : !mo.tensor<[4], f32, gpu:0>, !mo.tensor<[4], f32, gpu:1>
}
