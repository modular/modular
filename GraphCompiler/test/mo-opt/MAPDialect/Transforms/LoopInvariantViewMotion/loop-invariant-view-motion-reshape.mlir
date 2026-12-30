// RUN: mo-opt %s --pass-pipeline='builtin.module(mo.graph(map-livm, map.iter.opaque(canonicalize,cse)))' | FileCheck %s

// LoopInvariantViewMotion hoists a map.index.reshape chain feeding a
// map.load out of the loop body into a map.index.reshape.stride op in the
// enclosing map.iter.opaque, rewriting the load to use the loop's own
// (untransformed) index directly. Covers a rank-reducing case, a
// rank-expanding one and a reshape over another reshape. A reshape view needs
// a contiguous source, so a reshape over a broadcast or transpose view stays
// in the loop, unless the broadcast reads one element.

module {

// Rank-reducing: flatten [4, 6] into [24].

// CHECK-LABEL: mo.graph @reshapeFlatten
// CHECK:         [[RESULT:%[^ ]+]] = map.iter.opaque
// CHECK-NEXT:    inputs ([[INPUT:%[^ :,]+]]: !mo.tensor<[4, 6], f32>)
// CHECK-NEXT:    outputs ([[OUT:%[^ :,]+]] : !mo.tensor<[24], f32>) {
// CHECK-NEXT:      [[STRIDED:%[^ ]+]] = map.index.reshape.stride<#map.index.reshape.spec<[4, 6] -> [24]>> ([[INPUT]])
// CHECK-NEXT:      map.iter.elementwise.body<[24]>
// CHECK-NEXT:        index   ([[IDX:%[^ :,]+]]: !map.index<1>)
// CHECK-NEXT:        capturing {{{.*}}[[OUT0:%[^ ,]+]] = [[OUT]] : !mo.tensor<[24], f32>, [[NEWCAP:%[^ ]+]] = [[STRIDED]] : !mo.tensor<[24], f32>} {
// CHECK-NOT:       map.index.reshape
// CHECK-NEXT:      [[VAL:%[^ ]+]] = map.load [[NEWCAP]]{{\[}}[[IDX]]] : !mo.tensor<[24], f32>
// CHECK-NEXT:      map.store [[OUT0]]{{\[}}[[IDX]]] = [[VAL]] : !mo.tensor<[24], f32>
// CHECK-NEXT:    }
mo.graph @reshapeFlatten(%input: !mo.tensor<[4, 6], f32>)
    -> !mo.tensor<[24], f32> {
  %output = map.iter.opaque
      inputs (%input : !mo.tensor<[4, 6], f32>)
      outputs (%out : !mo.tensor<[24], f32>) {
    map.iter.elementwise.body<[24]>
        index (%idx: !map.index<1>)
        capturing {%input0 = %input : !mo.tensor<[4, 6], f32>, %out0 = %out : !mo.tensor<[24], f32>} {
      %idx_ = map.index.reshape<#map.index.reshape.spec<[4, 6] -> [24]>> (%idx)
          : !map.index<1> -> !map.index<2>
      %val = map.load %input0[%idx_] : !mo.tensor<[4, 6], f32>
      map.store %out0[%idx] = %val : !mo.tensor<[24], f32>
    }
  } {device = #M.device_ref<"cpu", 0>}
  mo.output %output : !mo.tensor<[24], f32>
}

// Rank-expanding: unflatten [24] into [4, 6].

// CHECK-LABEL: mo.graph @reshapeExpand
// CHECK:         [[RESULT2:%[^ ]+]] = map.iter.opaque
// CHECK-NEXT:    inputs ([[INPUT2:%[^ :,]+]]: !mo.tensor<[24], f32>)
// CHECK-NEXT:    outputs ([[OUT2:%[^ :,]+]] : !mo.tensor<[4, 6], f32>) {
// CHECK-NEXT:      [[STRIDED2:%[^ ]+]] = map.index.reshape.stride<#map.index.reshape.spec<[24] -> [4, 6]>> ([[INPUT2]])
// CHECK-NEXT:      map.iter.elementwise.body<[4, 6]>
// CHECK-NEXT:        index   ([[IDX2:%[^ :,]+]]: !map.index<2>)
// CHECK-NEXT:        capturing {{{.*}}[[OUT02:%[^ ,]+]] = [[OUT2]] : !mo.tensor<[4, 6], f32>, [[NEWCAP2:%[^ ]+]] = [[STRIDED2]] : !mo.tensor<[4, 6], f32>} {
// CHECK-NOT:       map.index.reshape
// CHECK-NEXT:      [[VAL2:%[^ ]+]] = map.load [[NEWCAP2]]{{\[}}[[IDX2]]] : !mo.tensor<[4, 6], f32>
// CHECK-NEXT:      map.store [[OUT02]]{{\[}}[[IDX2]]] = [[VAL2]] : !mo.tensor<[4, 6], f32>
// CHECK-NEXT:    }
mo.graph @reshapeExpand(%input: !mo.tensor<[24], f32>)
    -> !mo.tensor<[4, 6], f32> {
  %output = map.iter.opaque
      inputs (%input : !mo.tensor<[24], f32>)
      outputs (%out : !mo.tensor<[4, 6], f32>) {
    map.iter.elementwise.body<[4, 6]>
        index (%idx: !map.index<2>)
        capturing {%input0 = %input : !mo.tensor<[24], f32>, %out0 = %out : !mo.tensor<[4, 6], f32>} {
      %idx_ = map.index.reshape<#map.index.reshape.spec<[24] -> [4, 6]>> (%idx)
          : !map.index<2> -> !map.index<1>
      %val = map.load %input0[%idx_] : !mo.tensor<[24], f32>
      map.store %out0[%idx] = %val : !mo.tensor<[4, 6], f32>
    }
  } {device = #M.device_ref<"cpu", 0>}
  mo.output %output : !mo.tensor<[4, 6], f32>
}

// Both reshape views are contiguous, so the chain hoists whole.

// CHECK-LABEL: mo.graph @reshapeOverReshape
// CHECK:         inputs ([[INPUT3:%[^ :,]+]]: !mo.tensor<[3, 2], f32>)
// CHECK:           map.index.reshape.stride
// CHECK:           capturing {{{.*}}[[CAP3:%[^ ]+]] = {{%[^ ]+}} : !mo.tensor<[2, 3], f32>} {
// CHECK-NOT:       map.index.reshape<
// CHECK:           map.load [[CAP3]]{{\[}}{{%[^ ]+}}] : !mo.tensor<[2, 3], f32>
mo.graph @reshapeOverReshape(%input: !mo.tensor<[3, 2], f32>)
    -> !mo.tensor<[2, 3], f32> {
  %output = map.iter.opaque
      inputs (%input : !mo.tensor<[3, 2], f32>)
      outputs (%out : !mo.tensor<[2, 3], f32>) {
    map.iter.elementwise.body<[2, 3]>
        index (%idx: !map.index<2>)
        capturing {%input0 = %input : !mo.tensor<[3, 2], f32>, %out0 = %out : !mo.tensor<[2, 3], f32>} {
      %flat = map.index.reshape<#map.index.reshape.spec<[6] -> [2, 3]>> (%idx)
          : !map.index<2> -> !map.index<1>
      %idx_ = map.index.reshape<#map.index.reshape.spec<[3, 2] -> [6]>> (%flat)
          : !map.index<1> -> !map.index<2>
      %val = map.load %input0[%idx_] : !mo.tensor<[3, 2], f32>
      map.store %out0[%idx] = %val : !mo.tensor<[2, 3], f32>
    }
  } {device = #M.device_ref<"cpu", 0>}
  mo.output %output : !mo.tensor<[2, 3], f32>
}

// A broadcast view isn't contiguous: it hoists, and the reshape stays.

// CHECK-LABEL: mo.graph @reshapeOverBroadcast
// CHECK:         inputs ([[IN4:%[^ :,]+]]: !mo.tensor<[4], f32>)
// CHECK-NEXT:    outputs ({{%[^ :,]+}} : !mo.tensor<[8], f32>) {
// CHECK-NEXT:      [[BS4:%[^ ]+]] = map.index.broadcast.stride<#map.index.broadcast.spec<[4] -> [2, 4]>> ([[IN4]])
// CHECK-NOT:       map.index.reshape.stride
// CHECK:           capturing {{{.*}}[[BCAP4:%[^ ]+]] = [[BS4]] : !mo.tensor<[2, 4], f32>} {
// CHECK-NEXT:      [[R4:%[^ ]+]] = map.index.reshape<#map.index.reshape.spec<[2, 4] -> [8]>> ([[IDX4:%[^ )]+]])
// CHECK-NEXT:      [[VAL4:%[^ ]+]] = map.load [[BCAP4]]{{\[}}[[R4]]] : !mo.tensor<[2, 4], f32>
// CHECK-NEXT:      map.store {{%[^ ]+}}{{\[}}[[IDX4]]] = [[VAL4]] : !mo.tensor<[8], f32>
mo.graph @reshapeOverBroadcast(%c: !mo.tensor<[4], f32>)
    -> !mo.tensor<[8], f32> {
  %output = map.iter.opaque
      inputs (%c : !mo.tensor<[4], f32>)
      outputs (%out : !mo.tensor<[8], f32>) {
    map.iter.elementwise.body<[8]>
        index (%idx: !map.index<1>)
        capturing {%c0 = %c : !mo.tensor<[4], f32>, %out0 = %out : !mo.tensor<[8], f32>} {
      %r = map.index.reshape<#map.index.reshape.spec<[2, 4] -> [8]>> (%idx)
          : !map.index<1> -> !map.index<2>
      %b = map.index.broadcast<#map.index.broadcast.spec<[4] -> [2, 4]>> (%r)
          : !map.index<2> -> !map.index<1>
      %v = map.load %c0[%b] : !mo.tensor<[4], f32>
      map.store %out0[%idx] = %v : !mo.tensor<[8], f32>
    }
  } {device = #M.device_ref<"cpu", 0>}
  mo.output %output : !mo.tensor<[8], f32>
}

// Any view of a one-element tensor reads its one element, so the whole chain
// hoists as one broadcast to the loop's shape, and no reshape sits over a
// broadcast.

// CHECK-LABEL: mo.graph @reshapeOverBroadcastOfOneElement
// CHECK:         inputs ([[IN6:%[^ :,]+]]: !mo.tensor<[1], f32>)
// CHECK-NEXT:    outputs ({{%[^ :,]+}} : !mo.tensor<[2, 4], f32>) {
// CHECK-NEXT:      [[BS6:%[^ ]+]] = map.index.broadcast.stride<#map.index.broadcast.spec<[1] -> [2, 4]>> ([[IN6]])
// CHECK-NOT:       map.index.reshape
// CHECK:           capturing {{{.*}}[[BCAP6:%[^ ]+]] = [[BS6]] : !mo.tensor<[2, 4], f32>} {
// CHECK-NEXT:      [[VAL6:%[^ ]+]] = map.load [[BCAP6]]{{\[}}[[IDX6:%[a-z0-9_]+]]] : !mo.tensor<[2, 4], f32>
// CHECK-NEXT:      map.store {{%[^ ]+}}{{\[}}[[IDX6]]] = [[VAL6]] : !mo.tensor<[2, 4], f32>
mo.graph @reshapeOverBroadcastOfOneElement(%c: !mo.tensor<[1], f32>)
    -> !mo.tensor<[2, 4], f32> {
  %output = map.iter.opaque
      inputs (%c : !mo.tensor<[1], f32>)
      outputs (%out : !mo.tensor<[2, 4], f32>) {
    map.iter.elementwise.body<[2, 4]>
        index (%idx: !map.index<2>)
        capturing {%c0 = %c : !mo.tensor<[1], f32>, %out0 = %out : !mo.tensor<[2, 4], f32>} {
      %r = map.index.reshape<#map.index.reshape.spec<[8] -> [2, 4]>> (%idx)
          : !map.index<2> -> !map.index<1>
      %b = map.index.broadcast<#map.index.broadcast.spec<[1] -> [8]>> (%r)
          : !map.index<1> -> !map.index<1>
      %v = map.load %c0[%b] : !mo.tensor<[1], f32>
      map.store %out0[%idx] = %v : !mo.tensor<[2, 4], f32>
    }
  } {device = #M.device_ref<"cpu", 0>}
  mo.output %output : !mo.tensor<[2, 4], f32>
}

// A transpose view reads in bounds but isn't contiguous: it hoists, and the
// reshape stays.

// CHECK-LABEL: mo.graph @reshapeOverTranspose
// CHECK:         inputs ([[IN5:%[^ :,]+]]: !mo.tensor<[2, 3], f32>)
// CHECK-NEXT:    outputs ({{%[^ :,]+}} : !mo.tensor<[6], f32>) {
// CHECK-NEXT:      [[TS5:%[^ ]+]] = map.index.transpose.stride<#map.index.transpose.spec<[2, 3] -> [3, 2], perm = [1, 0]>> ([[IN5]])
// CHECK-NOT:       map.index.reshape.stride
// CHECK:           capturing {{{.*}}[[TCAP5:%[^ ]+]] = [[TS5]] : !mo.tensor<[3, 2], f32>} {
// CHECK-NEXT:      [[R5:%[^ ]+]] = map.index.reshape<#map.index.reshape.spec<[3, 2] -> [6]>> ([[IDX5:%[^ )]+]])
// CHECK-NEXT:      [[VAL5:%[^ ]+]] = map.load [[TCAP5]]{{\[}}[[R5]]] : !mo.tensor<[3, 2], f32>
// CHECK-NEXT:      map.store {{%[^ ]+}}{{\[}}[[IDX5]]] = [[VAL5]] : !mo.tensor<[6], f32>
mo.graph @reshapeOverTranspose(%input: !mo.tensor<[2, 3], f32>)
    -> !mo.tensor<[6], f32> {
  %output = map.iter.opaque
      inputs (%input : !mo.tensor<[2, 3], f32>)
      outputs (%out : !mo.tensor<[6], f32>) {
    map.iter.elementwise.body<[6]>
        index (%idx: !map.index<1>)
        capturing {%input0 = %input : !mo.tensor<[2, 3], f32>, %out0 = %out : !mo.tensor<[6], f32>} {
      %r = map.index.reshape<#map.index.reshape.spec<[3, 2] -> [6]>> (%idx)
          : !map.index<1> -> !map.index<2>
      %t = map.index.transpose<#map.index.transpose.spec<[2, 3] -> [3, 2], perm = [1, 0]>> (%r)
          : (!map.index<2>) -> !map.index<2>
      %val = map.load %input0[%t] : !mo.tensor<[2, 3], f32>
      map.store %out0[%idx] = %val : !mo.tensor<[6], f32>
    }
  } {device = #M.device_ref<"cpu", 0>}
  mo.output %output : !mo.tensor<[6], f32>
}

}
