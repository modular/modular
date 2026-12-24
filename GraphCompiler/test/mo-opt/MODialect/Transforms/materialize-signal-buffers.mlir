// RUN: mo-opt %s --split-input-file --verify-diagnostics --mo-materialize-signal-buffers | FileCheck %s

// One set of signal buffers serves every collective in the graph, and one
// chain orders the collectives as they appear.
// CHECK-LABEL: mo.graph @two_collectives
// CHECK-SAME:    %[[IN0:arg0]]: {{.*}} %[[IN1:arg1]]:
// CHECK-NEXT:    %[[SIG:.*]]:2 = mo.signal_buffers.create : !mo.buffer<[294387728], ui8, gpu:0>, !mo.buffer<[294387728], ui8, gpu:1>
// CHECK-NEXT:    %[[CH0:.*]] = mo.chain.create()
// CHECK-NEXT:    %[[A:.*]]:2, %[[CH1:.*]] = mo.distributed.allreduce.sum(%[[IN0]], %[[IN1]], %[[SIG]]#0, %[[SIG]]#1, %[[CH0]])
// CHECK-NEXT:    %[[B:.*]]:2, %{{.*}} = mo.distributed.allreduce.sum(%[[A]]#0, %[[A]]#1, %[[SIG]]#0, %[[SIG]]#1, %[[CH1]])
// CHECK-NEXT:    mo.output %[[B]]#0, %[[B]]#1
// CHECK-NOT:     mo.signal_buffers.create
// CHECK-NOT:     mo.distributed.pure
mo.graph @two_collectives(%in0: !mo.tensor<[2, 3], f32, gpu:0>, %in1: !mo.tensor<[2, 3], f32, gpu:1>) -> (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>) {
  %a:2 = mo.distributed.pure.allreduce.sum(%in0, %in1) : (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>) -> (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>)
  %b:2 = mo.distributed.pure.allreduce.sum(%a#0, %a#1) : (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>) -> (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>)
  mo.output %b#0, %b#1 : !mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>
}

// -----

// Each collective gets the buffers for its own inputs' devices, in input order.
// CHECK-LABEL: mo.graph @matched_by_device
// CHECK-NEXT:    %[[SIG:.*]]:4 = mo.signal_buffers.create : !mo.buffer<[294387728], ui8, gpu:2>, !mo.buffer<[294387728], ui8, gpu:3>, !mo.buffer<[294387728], ui8, gpu:0>, !mo.buffer<[294387728], ui8, gpu:1>
// CHECK:         mo.distributed.allreduce.sum(%arg0, %arg1, %[[SIG]]#0, %[[SIG]]#1, %{{.*}})
// CHECK:         mo.distributed.allreduce.sum(%arg2, %arg3, %arg4, %arg5, %[[SIG]]#2, %[[SIG]]#3, %[[SIG]]#0, %[[SIG]]#1, %{{.*}})
mo.graph @matched_by_device(%x2: !mo.tensor<[4], f32, gpu:2>, %x3: !mo.tensor<[4], f32, gpu:3>, %y0: !mo.tensor<[4], f32, gpu:0>, %y1: !mo.tensor<[4], f32, gpu:1>, %y2: !mo.tensor<[4], f32, gpu:2>, %y3: !mo.tensor<[4], f32, gpu:3>) -> (!mo.tensor<[4], f32, gpu:2>, !mo.tensor<[4], f32, gpu:0>) {
  %a:2 = mo.distributed.pure.allreduce.sum(%x2, %x3) : (!mo.tensor<[4], f32, gpu:2>, !mo.tensor<[4], f32, gpu:3>) -> (!mo.tensor<[4], f32, gpu:2>, !mo.tensor<[4], f32, gpu:3>)
  %b:4 = mo.distributed.pure.allreduce.sum(%y0, %y1, %y2, %y3) : (!mo.tensor<[4], f32, gpu:0>, !mo.tensor<[4], f32, gpu:1>, !mo.tensor<[4], f32, gpu:2>, !mo.tensor<[4], f32, gpu:3>) -> (!mo.tensor<[4], f32, gpu:0>, !mo.tensor<[4], f32, gpu:1>, !mo.tensor<[4], f32, gpu:2>, !mo.tensor<[4], f32, gpu:3>)
  mo.output %a#0, %b#0 : !mo.tensor<[4], f32, gpu:2>, !mo.tensor<[4], f32, gpu:0>
}

// -----

// group_size carries over to the explicit op.
// CHECK-LABEL: mo.graph @grouped
// CHECK:         mo.distributed.allreduce.sum(%arg0, %arg1, %arg2, %arg3, %{{.*}}#0, %{{.*}}#1, %{{.*}}#2, %{{.*}}#3, %{{.*}}) [group_size = 2]
mo.graph @grouped(%in0: !mo.tensor<[5, 8], f32, gpu:0>, %in1: !mo.tensor<[5, 8], f32, gpu:1>, %in2: !mo.tensor<[3, 8], f32, gpu:2>, %in3: !mo.tensor<[3, 8], f32, gpu:3>) -> (!mo.tensor<[5, 8], f32, gpu:0>, !mo.tensor<[5, 8], f32, gpu:1>, !mo.tensor<[3, 8], f32, gpu:2>, !mo.tensor<[3, 8], f32, gpu:3>) {
  %out:4 = mo.distributed.pure.allreduce.sum(%in0, %in1, %in2, %in3) [group_size = 2] : (!mo.tensor<[5, 8], f32, gpu:0>, !mo.tensor<[5, 8], f32, gpu:1>, !mo.tensor<[3, 8], f32, gpu:2>, !mo.tensor<[3, 8], f32, gpu:3>) -> (!mo.tensor<[5, 8], f32, gpu:0>, !mo.tensor<[5, 8], f32, gpu:1>, !mo.tensor<[3, 8], f32, gpu:2>, !mo.tensor<[3, 8], f32, gpu:3>)
  mo.output %out#0, %out#1, %out#2, %out#3 : !mo.tensor<[5, 8], f32, gpu:0>, !mo.tensor<[5, 8], f32, gpu:1>, !mo.tensor<[3, 8], f32, gpu:2>, !mo.tensor<[3, 8], f32, gpu:3>
}

// -----

// Different collectives share the buffers and the chain, and the allgather
// keeps group_size.
// CHECK-LABEL: mo.graph @allreduce_then_allgather
// CHECK-NEXT:    %[[SIG:.*]]:2 = mo.signal_buffers.create
// CHECK-NEXT:    %[[CH0:.*]] = mo.chain.create()
// CHECK-NEXT:    %[[A:.*]]:2, %[[CH1:.*]] = mo.distributed.allreduce.sum(%arg0, %arg1, %[[SIG]]#0, %[[SIG]]#1, %[[CH0]])
// CHECK-NEXT:    %{{.*}}:4, %{{.*}} = mo.distributed.allgather(%[[A]]#0, %[[A]]#1, %[[SIG]]#0, %[[SIG]]#1, %[[CH1]]) [group_size = 2]
// CHECK-NOT:     mo.distributed.pure
mo.graph @allreduce_then_allgather(%in0: !mo.tensor<[4, 3], f32, gpu:0>, %in1: !mo.tensor<[4, 3], f32, gpu:1>) -> (!mo.tensor<[4, 3], f32, gpu:0>, !mo.tensor<[4, 3], f32, gpu:0>, !mo.tensor<[4, 3], f32, gpu:1>, !mo.tensor<[4, 3], f32, gpu:1>) {
  %a:2 = mo.distributed.pure.allreduce.sum(%in0, %in1) : (!mo.tensor<[4, 3], f32, gpu:0>, !mo.tensor<[4, 3], f32, gpu:1>) -> (!mo.tensor<[4, 3], f32, gpu:0>, !mo.tensor<[4, 3], f32, gpu:1>)
  %b:4 = mo.distributed.pure.allgather(%a#0, %a#1) [group_size = 2] : (!mo.tensor<[4, 3], f32, gpu:0>, !mo.tensor<[4, 3], f32, gpu:1>) -> (!mo.tensor<[4, 3], f32, gpu:0>, !mo.tensor<[4, 3], f32, gpu:0>, !mo.tensor<[4, 3], f32, gpu:1>, !mo.tensor<[4, 3], f32, gpu:1>)
  mo.output %b#0, %b#1, %b#2, %b#3 : !mo.tensor<[4, 3], f32, gpu:0>, !mo.tensor<[4, 3], f32, gpu:0>, !mo.tensor<[4, 3], f32, gpu:1>, !mo.tensor<[4, 3], f32, gpu:1>
}

// -----

// Graphs without collectives that take only tensors are left alone.
// CHECK-LABEL: mo.graph @no_collectives
// CHECK-NOT:     mo.signal_buffers.create
// CHECK-NOT:     mo.chain.create
mo.graph @no_collectives(%in0: !mo.tensor<[2, 3], f32, gpu:0>) -> (!mo.tensor<[2, 3], f32, gpu:0>) {
  %0 = mo.add(%in0, %in0) : !mo.tensor<[2, 3], f32, gpu:0>
  mo.output %0 : !mo.tensor<[2, 3], f32, gpu:0>
}

// -----

mo.graph @mixed(%in0: !mo.tensor<[2, 3], f32, gpu:0>, %in1: !mo.tensor<[2, 3], f32, gpu:1>, %sig0: !mo.buffer<[1], ui8, gpu:0>, %sig1: !mo.buffer<[1], ui8, gpu:1>) -> (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>) {
  // expected-note @+1 {{collective that takes only tensors}}
  %a:2 = mo.distributed.pure.allreduce.sum(%in0, %in1) : (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>) -> (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>)
  %ch = mo.chain.create()
  // expected-error @+1 {{collectives that take their own signal buffers can't be mixed with collectives that take only tensors; migrate every collective in this graph to the pure ops}}
  %b:2, %outChain = mo.distributed.allreduce.sum(%a#0, %a#1, %sig0, %sig1, %ch) : (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>, !mo.buffer<[1], ui8, gpu:0>, !mo.buffer<[1], ui8, gpu:1>, !mo.chain) -> (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>, !mo.chain)
  mo.output %b#0, %b#1 : !mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>
}

// -----

mo.graph @in_subgraph(%in0: !mo.tensor<[2, 3], f32, gpu:0>, %in1: !mo.tensor<[2, 3], f32, gpu:1>) -> (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>) isSubgraph {
  // expected-error @+1 {{collectives inside subgraphs are not supported yet}}
  %a:2 = mo.distributed.pure.allreduce.sum(%in0, %in1) : (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>) -> (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>)
  mo.output %a#0, %a#1 : !mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>
}

// -----

mo.graph @in_nested_region(%cond: !mo.tensor<[], bool>, %in0: !mo.tensor<[2, 3], f32, gpu:0>, %in1: !mo.tensor<[2, 3], f32, gpu:1>) -> (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>) {
  %r:2 = mo.if(%cond : !mo.tensor<[], bool>) -> !mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1> {
    // expected-error @+1 {{collectives inside nested regions are not supported yet}}
    %a:2 = mo.distributed.pure.allreduce.sum(%in0, %in1) : (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>) -> (!mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>)
    mo.yield %a#0, %a#1 : !mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>
  } else {
    mo.yield %in0, %in1 : !mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>
  }
  mo.output %r#0, %r#1 : !mo.tensor<[2, 3], f32, gpu:0>, !mo.tensor<[2, 3], f32, gpu:1>
}
