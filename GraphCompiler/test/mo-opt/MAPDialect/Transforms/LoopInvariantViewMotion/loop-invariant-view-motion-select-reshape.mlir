// RUN: mo-opt %s --pass-pipeline='builtin.module(mo.graph(map-livm, map.iter.opaque(canonicalize,cse)))' | FileCheck %s

// A concat select at a reshape of the loop index, as a rowwise kernel's map
// phase runs a consumer over its rows plus a unit dim: the reshape maps an
// index, as a store's does, so it stays in the loop. The loads in the
// select's regions read at the region's argument.

module {

// CHECK-LABEL: mo.graph @selectAtReshape
// CHECK:         map.iter.elementwise.body<[4, 24]>
// CHECK-NEXT:      index   ([[IDX:%[^ :,]+]]: !map.index<2>)
// CHECK:           [[R:%[^ ]+]] = map.index.reshape<#map.index.reshape.spec<[1, 4, 24] -> [4, 24]>> ([[IDX]])
// CHECK-NEXT:      map.index.concat.select<{{.*}}> ([[R]]) : !map.index<3> -> f32 ([[I0:%[^ :]+]]: !map.index<3>) {
// CHECK-NEXT:        map.load {{%[^ ]+}}{{\[}}[[I0]]] : !mo.tensor<[1, 4, 8], f32>
// CHECK:           }, ([[I1:%[^ :]+]]: !map.index<3>) {
// CHECK-NEXT:        map.load {{%[^ ]+}}{{\[}}[[I1]]] : !mo.tensor<[1, 4, 16], f32>
// CHECK:           map.store {{%[^ ]+}}{{\[}}[[IDX]]]
mo.graph @selectAtReshape(%a: !mo.tensor<[1, 4, 8], f32>, %b: !mo.tensor<[1, 4, 16], f32>)
    -> !mo.tensor<[4, 24], f32> {
  %output = map.iter.opaque
      inputs (%a : !mo.tensor<[1, 4, 8], f32>, %b : !mo.tensor<[1, 4, 16], f32>)
      outputs (%out : !mo.tensor<[4, 24], f32>) {
    map.iter.elementwise.body<[4, 24]>
        index (%idx: !map.index<2>)
        capturing {%a0 = %a : !mo.tensor<[1, 4, 8], f32>, %b0 = %b : !mo.tensor<[1, 4, 16], f32>, %out0 = %out : !mo.tensor<[4, 24], f32>} {
      %r = map.index.reshape<#map.index.reshape.spec<[1, 4, 24] -> [4, 24]>> (%idx)
          : !map.index<2> -> !map.index<3>
      %v = map.index.concat.select<#map.index.concat.spec<[1, 4, 8], [1, 4, 16] -> [1, 4, 24], axis = 2>> (%r) : !map.index<3> -> f32 (%i: !map.index<3>) {
        %x = map.load %a0[%i] : !mo.tensor<[1, 4, 8], f32>
        map.yield %x : f32
      }, (%i: !map.index<3>) {
        %x = map.load %b0[%i] : !mo.tensor<[1, 4, 16], f32>
        map.yield %x : f32
      }
      map.store %out0[%idx] = %v : !mo.tensor<[4, 24], f32>
    }
  } {device = #M.device_ref<"cpu", 0>}
  mo.output %output : !mo.tensor<[4, 24], f32>
}

}
