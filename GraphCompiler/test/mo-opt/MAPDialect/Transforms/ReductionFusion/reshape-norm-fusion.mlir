// RUN: mo-opt --mlir-print-local-scope %s --mogg-import-packages --mo-to-map --map-fuse-kernels | FileCheck %s

// CHECK-LABEL: mo.graph @castSquareThenReshape
// CHECK-SAME:  (%[[X:.*]]: !mo.tensor<[8, 256], bf16>)
// CHECK-NOT:   map.iter.elementwise
// CHECK:       map.iter.rowwise<[8, 2, 128], axis = 2>
// CHECK-NEXT:  inputs  (%[[X]]: !mo.tensor<[8, 256], bf16>)
// CHECK:       map.iter.reduce @builtin_kernels.monoids.ReduceSum index (%[[I:.*]]: !map.index<3>) -> f32 {
// CHECK-NEXT:    %[[RI:.*]] = map.index.reshape<#map.index.reshape.spec<[8, 256] -> [8, 2, 128]>> (%[[I]])
// CHECK-NEXT:    %[[V:.*]] = map.load %[[X]][%[[RI]]] : !mo.tensor<[8, 256], bf16>
// CHECK-NEXT:    %[[C:.*]] = map.call.elementwise @builtin_kernels.elementwise.Cast(%[[V]])
// CHECK-NEXT:    %[[SQ:.*]] = map.call.elementwise @builtin_kernels.elementwise.Mul(%[[C]], %[[C]])
// CHECK-NEXT:    map.yield %[[SQ]] : f32
mo.graph @castSquareThenReshape(%x: !mo.tensor<[8, 256], bf16>) -> !mo.tensor<[8, 2, 1], f32> {
  %a = mo.cast(%x) : (!mo.tensor<[8, 256], bf16>) -> !mo.tensor<[8, 256], f32>
  %sq = mo.mul(%a, %a) : !mo.tensor<[8, 256], f32>
  %g = mo.static.reshape(%sq) : !mo.tensor<[8, 256], f32> -> !mo.tensor<[8, 2, 128], f32>
  %r = mo.reduce.add(%g) : (!mo.tensor<[8, 2, 128], f32>) -> !mo.tensor<[8, 2, 1], f32>
  mo.output %r : !mo.tensor<[8, 2, 1], f32>
}

// The broadcast would repeat the exponential for every row.
// CHECK-LABEL: mo.graph @reshapeBroadcastReduce
// CHECK:       %[[EXP:.*]] = map.iter.elementwise<[64]>
// CHECK:         map.call.elementwise @builtin_kernels.elementwise.Exp
// CHECK:       map.iter.rowwise<[8, 64], axis = 1>
// CHECK:         map.iter.reduce
// CHECK:           %[[B:.*]] = map.index.broadcast
// CHECK-NEXT:      %[[R:.*]] = map.index.reshape<{{.*}}> (%[[B]])
// CHECK-NEXT:      map.load %[[EXP]][%[[R]]]
// CHECK-NOT:       map.call.elementwise @builtin_kernels.elementwise.Exp
// CHECK:       mo.output
mo.graph @reshapeBroadcastReduce(%x: !mo.tensor<[64], f32>, %y: !mo.tensor<[8, 64], f32>) -> !mo.tensor<[8, 1], f32> {
  %e = mo.exp(%x) : !mo.tensor<[64], f32>
  %r = mo.static.reshape(%e) : !mo.tensor<[64], f32> -> !mo.tensor<[1, 64], f32>
  %b = mo.static.broadcast_to(%r) : !mo.tensor<[1, 64], f32> -> !mo.tensor<[8, 64], f32>
  %p = mo.mul(%b, %y) : !mo.tensor<[8, 64], f32>
  %s = mo.reduce.add(%p) : (!mo.tensor<[8, 64], f32>) -> !mo.tensor<[8, 1], f32>
  mo.output %s : !mo.tensor<[8, 1], f32>
}

// Keep the multiply in the map phase. Fusing it into the concat would
// make the reduction store the broadcast instead.
// CHECK-LABEL: mo.graph @reduceThenConcat
// CHECK-NOT:   map.iter.elementwise
// CHECK:       map.iter.rowwise
// CHECK:         map.iter.reduce
// CHECK:         map.iter.map
// CHECK:           map.call.elementwise @builtin_kernels.elementwise.Mul
// CHECK:       map.iter.elementwise
// CHECK:         map.index.concat.select
// CHECK-NOT:     map.call.elementwise
// CHECK:       mo.output
mo.graph @reduceThenConcat(%x: !mo.tensor<[8, 128], f32>, %y: !mo.tensor<[4, 256], f32>) -> !mo.tensor<[4, 512], f32> {
  %sum = mo.reduce.add(%x) : (!mo.tensor<[8, 128], f32>) -> !mo.tensor<[8, 1], f32>
  %b = mo.static.broadcast_to(%sum) : !mo.tensor<[8, 1], f32> -> !mo.tensor<[8, 128], f32>
  %mul = mo.mul(%x, %b) : !mo.tensor<[8, 128], f32>
  %r = mo.static.reshape(%mul) : !mo.tensor<[8, 128], f32> -> !mo.tensor<[4, 256], f32>
  %out = mo.concat[1] (%r, %y) : (!mo.tensor<[4, 256], f32>, !mo.tensor<[4, 256], f32>) -> !mo.tensor<[4, 512], f32>
  mo.output %out : !mo.tensor<[4, 512], f32>
}

// Two phases of the same kernel must share the result of the exponential.
// CHECK-LABEL: mo.graph @twoPhaseReads
// CHECK:       %[[E:.*]] = map.iter.elementwise<[128]>
// CHECK:         map.call.elementwise @builtin_kernels.elementwise.Exp
// CHECK:       map.iter.rowwise
// CHECK:         map.iter.reduce
// CHECK:           map.load %[[E]]
// CHECK:         map.iter.map
// CHECK:           map.load %[[E]]
// CHECK:       mo.output
mo.graph @twoPhaseReads(%x: !mo.tensor<[128], f32>) -> !mo.tensor<[8, 16], f32> {
  %e = mo.exp(%x) : !mo.tensor<[128], f32>
  %r = mo.static.reshape(%e) : !mo.tensor<[128], f32> -> !mo.tensor<[8, 16], f32>
  %sum = mo.reduce.add(%r) : (!mo.tensor<[8, 16], f32>) -> !mo.tensor<[8, 1], f32>
  %b = mo.static.broadcast_to(%sum) : !mo.tensor<[8, 1], f32> -> !mo.tensor<[8, 16], f32>
  %out = mo.div(%r, %b) : !mo.tensor<[8, 16], f32>
  mo.output %out : !mo.tensor<[8, 16], f32>
}

// The transpose cannot move across the reshape.
// CHECK-LABEL: mo.graph @transposeThenReshape
// CHECK:       %[[T:.*]] = map.iter.elementwise
// CHECK:         map.index.transpose
// CHECK:       map.iter.rowwise
// CHECK:         map.index.reshape
// CHECK:         map.load %[[T]]
// CHECK:       mo.output
mo.graph @transposeThenReshape(%x: !mo.tensor<[16, 8], f32>) -> !mo.tensor<[4, 1], f32> {
  %perm = mo.constant <#M.dense_array<1, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %t = mo.transpose(%x, %perm) : (!mo.tensor<[16, 8], f32>, !mo.tensor<[2], si64>) -> !mo.tensor<[8, 16], f32>
  %r = mo.static.reshape(%t) : !mo.tensor<[8, 16], f32> -> !mo.tensor<[4, 32], f32>
  %sum = mo.reduce.add(%r) : (!mo.tensor<[4, 32], f32>) -> !mo.tensor<[4, 1], f32>
  mo.output %sum : !mo.tensor<[4, 1], f32>
}

// Sharing the input with the negation does not require storing the square.
// CHECK-LABEL: mo.graph @sharedLoad
// CHECK-SAME:  (%[[X:.*]]: !mo.tensor<[128], f32>)
// CHECK:       %[[NEG:.*]] = map.iter.elementwise<[128]>
// CHECK:         map.call.elementwise @builtin_kernels.elementwise.Negative
// CHECK:       %[[SUM:.*]] = map.iter.rowwise<[8, 16], axis = 1>
// CHECK-NEXT:  inputs  (%[[X]]: !mo.tensor<[128], f32>)
// CHECK:         map.iter.reduce
// CHECK:           %[[I:.*]] = map.index.reshape
// CHECK:           %[[V:.*]] = map.load %[[X]][%[[I]]]
// CHECK:           %[[SQ:.*]] = map.call.elementwise @builtin_kernels.elementwise.Mul(%[[V]], %[[V]])
// CHECK:           map.yield %[[SQ]]
// CHECK:       mo.output %[[SUM]], %[[NEG]]
mo.graph @sharedLoad(%x: !mo.tensor<[128], f32>) -> (!mo.tensor<[8, 1], f32>, !mo.tensor<[128], f32>) {
  %sq = mo.mul(%x, %x) : !mo.tensor<[128], f32>
  %neg = mo.negative(%x) : !mo.tensor<[128], f32>
  %r = mo.static.reshape(%sq) : !mo.tensor<[128], f32> -> !mo.tensor<[8, 16], f32>
  %sum = mo.reduce.add(%r) : (!mo.tensor<[8, 16], f32>) -> !mo.tensor<[8, 1], f32>
  mo.output %sum, %neg : !mo.tensor<[8, 1], f32>, !mo.tensor<[128], f32>
}

// The reduction and the graph output both need the producer's only result.
// CHECK-LABEL: mo.graph @sharedResult
// CHECK:       %[[VALUE:.*]] = map.iter.elementwise<[128]>
// CHECK:         map.call.elementwise @builtin_kernels.elementwise.Exp
// CHECK:       %[[SUM:.*]] = map.iter.rowwise<[8, 16], axis = 1>
// CHECK:         map.index.reshape
// CHECK:         map.load %[[VALUE]]
// CHECK:       mo.output %[[SUM]], %[[VALUE]]
mo.graph @sharedResult(%x: !mo.tensor<[128], f32>) -> (!mo.tensor<[8, 1], f32>, !mo.tensor<[128], f32>) {
  %e = mo.exp(%x) : !mo.tensor<[128], f32>
  %r = mo.static.reshape(%e) : !mo.tensor<[128], f32> -> !mo.tensor<[8, 16], f32>
  %sum = mo.reduce.add(%r) : (!mo.tensor<[8, 16], f32>) -> !mo.tensor<[8, 1], f32>
  mo.output %sum, %e : !mo.tensor<[8, 1], f32>, !mo.tensor<[128], f32>
}
