// RUN: mo-opt %s --canonicalize | FileCheck %s

// A reshape of the reshape that undoes it is the index it started from.
// CHECK-LABEL: func.func @reshapeRoundTrip
// CHECK:       index   (%[[IDX:.*]]: !map.index<2>)
// CHECK-NOT:   map.index.reshape
// CHECK:       map.load %{{.*}}[%[[IDX]]]
func.func @reshapeRoundTrip(%a: !mo.tensor<[4, 24], f32>) -> !mo.tensor<[4, 24], f32> {
  %r = map.iter.elementwise<[4, 24]>
  inputs  (%a: !mo.tensor<[4, 24], f32>)
  outputs (%out: !mo.tensor<[4, 24], f32>)
  index   (%idx: !map.index<2>) -> !mo.tensor<[4, 24], f32> {
    %u = map.index.reshape<#map.index.reshape.spec<[1, 4, 24] -> [4, 24]>> (%idx) : !map.index<2> -> !map.index<3>
    %d = map.index.reshape<#map.index.reshape.spec<[4, 24] -> [1, 4, 24]>> (%u) : !map.index<3> -> !map.index<2>
    %x = map.load %a[%d] : !mo.tensor<[4, 24], f32>
    map.store %out[%idx] = %x : !mo.tensor<[4, 24], f32>
  }
  return %r : !mo.tensor<[4, 24], f32>
}

// Two reshapes that don't undo each other stay.
// CHECK-LABEL: func.func @reshapeChain
// CHECK-COUNT-2: map.index.reshape
func.func @reshapeChain(%a: !mo.tensor<[96], f32>) -> !mo.tensor<[4, 24], f32> {
  %r = map.iter.elementwise<[4, 24]>
  inputs  (%a: !mo.tensor<[96], f32>)
  outputs (%out: !mo.tensor<[4, 24], f32>)
  index   (%idx: !map.index<2>) -> !mo.tensor<[4, 24], f32> {
    %u = map.index.reshape<#map.index.reshape.spec<[1, 4, 24] -> [4, 24]>> (%idx) : !map.index<2> -> !map.index<3>
    %d = map.index.reshape<#map.index.reshape.spec<[96] -> [1, 4, 24]>> (%u) : !map.index<3> -> !map.index<1>
    %x = map.load %a[%d] : !mo.tensor<[96], f32>
    map.store %out[%idx] = %x : !mo.tensor<[4, 24], f32>
  }
  return %r : !mo.tensor<[4, 24], f32>
}
