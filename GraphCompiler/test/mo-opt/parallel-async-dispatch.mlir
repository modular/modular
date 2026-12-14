// RUN: mo-opt %s --gc-pipeline-pre-jit=constant-fold=false --mlir-print-ir-after=mogg-to-mgp -o /dev/null 2>&1 | FileCheck %s

// mo.parallel lowers to one async routine that dispatches each launch with
// its own call, then joins them. On several devices, each call carries the
// id of the device it runs on.

// CHECK-LABEL: mgp.model @parallel_add_relu
// CHECK: mogg.routine.async
// CHECK-COUNT-2: mogg.call.async @{{__[A-Za-z0-9_]+}}({{.*}})
// CHECK-NOT:     mogg.call.async
// CHECK:   mogg.async.join
// CHECK:   mogg.async.ready
mo.graph @parallel_add_relu() -> (!mo.tensor<[3], si32>, !mo.tensor<[3], si32>) {
  %const1 = mo.constant <#M.dense_array<1, -2, 3> : tensor<3xsi32>> : !mo.tensor<[3], si32>
  %const2 = mo.constant <#M.dense_array<-9, 8, -7> : tensor<3xsi32>> : !mo.tensor<[3], si32>
  %bias = mo.constant <#M.dense_array<-5, -5, -5> : tensor<3xsi32>> : !mo.tensor<[3], si32>
  %bundle = mo.tensor.bundle(%const1, %const2) : (!mo.tensor<[3], si32>, !mo.tensor<[3], si32>) -> (!mo.bundle<[!mo.tensor<[3], si32>, !mo.tensor<[3], si32>]>)
  %res_bundle = mo.parallel (%arg0) in (%bundle : !mo.bundle<[!mo.tensor<[3], si32>, !mo.tensor<[3], si32>]>)
         -> (!mo.bundle<[!mo.tensor<[3], si32>, !mo.tensor<[3], si32>]>) {
    %added = mo.add(%arg0, %bias) : !mo.tensor<[3], si32>
    %relu = mo.relu(%added) : !mo.tensor<[3], si32>
    mo.yield %relu : !mo.tensor<[3], si32>
  }
  %res_0, %res_1 = mo.tensor.unbundle(%res_bundle) : (!mo.bundle<[!mo.tensor<[3], si32>, !mo.tensor<[3], si32>]>) -> (!mo.tensor<[3], si32>, !mo.tensor<[3], si32>)
  mo.output %res_0, %res_1 : !mo.tensor<[3], si32>, !mo.tensor<[3], si32>
}

// CHECK-LABEL: mgp.model @parallel_matmul
// CHECK: mogg.routine.async
// CHECK-COUNT-2: mogg.call.async @{{__[A-Za-z0-9_]+}}({{.*}})
// CHECK-NOT:     mogg.call.async
// CHECK:   mogg.async.join
// CHECK:   mogg.async.ready

mo.graph @parallel_matmul() -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %a = mo.constant <#M.dense_array<1.0, 0.0, 0.0, -1.0> : tensor<2x2xf32>> : !mo.tensor<[2, 2], f32>
  %b = mo.constant <#M.dense_array<0.0, 1.0, -1.0, 0.0> : tensor<2x2xf32>> : !mo.tensor<[2, 2], f32>
  %bundle = mo.tensor.bundle(%a, %b) : (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) -> (!mo.bundle<[!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>]>)
  %res_bundle = mo.parallel (%arg0) in (%bundle : !mo.bundle<[!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>]>)
         -> (!mo.bundle<[!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>]>) {
    %mm = mo.matmul(%arg0, %arg0) : (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) -> !mo.tensor<[2, 2], f32>
    mo.yield %mm : !mo.tensor<[2, 2], f32>
  }
  %res_0, %res_1 = mo.tensor.unbundle(%res_bundle) : (!mo.bundle<[!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>]>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>)
  mo.output %res_0, %res_1 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}

// CHECK-LABEL: mgp.model @parallel_multi_gpu_neg_relu
// CHECK: mogg.routine.async
// CHECK-COUNT-2: mogg.call.async @{{__[A-Za-z0-9_]+}}({{.*}}) affinity_device_id = {{[0-9]+}}
// CHECK-NOT:     mogg.call.async
// CHECK:   mogg.async.join
// CHECK:   mogg.async.ready

mo.graph @parallel_multi_gpu_neg_relu() -> (!mo.tensor<[3], si32>, !mo.tensor<[3], si32>) {
  %const1 = mo.constant <#M.dense_array<1, -2, 3> : tensor<3xsi32>> : !mo.tensor<[3], si32, gpu:0>
  %const2 = mo.constant <#M.dense_array<-9, 8, -7> : tensor<3xsi32>> : !mo.tensor<[3], si32, gpu:1>
  %bundle = mo.tensor.bundle(%const1, %const2) : (!mo.tensor<[3], si32, gpu:0>, !mo.tensor<[3], si32, gpu:1>) -> (!mo.bundle<[3], si32, gpu:0-1>)
  %res_bundle = mo.parallel (%arg0) in
      (%bundle : !mo.bundle<[3], si32, gpu:0-1>)
      -> (!mo.bundle<[3], si32, gpu:0-1>) {
    %neg = mo.negative(%arg0) : !mo.tensor<[3], si32, gpu:0>
    %relu = mo.relu(%neg) : !mo.tensor<[3], si32, gpu:0>
    mo.yield %relu : !mo.tensor<[3], si32, gpu:0>
  }
  %res_0, %res_1 = mo.tensor.unbundle(%res_bundle) : (!mo.bundle<[3], si32, gpu:0-1>) -> (!mo.tensor<[3], si32, gpu:0>, !mo.tensor<[3], si32, gpu:1>)
  %ch0 = mo.chain.create()
  %res0_host, %ch1 = mo.transfer[%ch0] %res_0 : !mo.tensor<[3], si32, gpu:0> to <"cpu", 0>
  %res1_host, %ch2 = mo.transfer[%ch1] %res_1 : !mo.tensor<[3], si32, gpu:1> to <"cpu", 0>
  mo.output %res0_host, %res1_host : !mo.tensor<[3], si32>, !mo.tensor<[3], si32>
}
