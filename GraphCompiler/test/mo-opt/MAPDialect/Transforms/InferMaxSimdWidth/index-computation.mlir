// RUN: mo-opt %s --map-infer-max-simd-width | FileCheck %s

// An index the body computes from the loop's own, here a reshape the pipeline
// would have hoisted into a view, can't be followed: the kernel runs at width 1.

// CHECK-LABEL: mo.graph @reshaped_index
// CHECK:       map.iter.elementwise.body<[4, 6]> max_simd_width(1)
mo.graph @reshaped_index(%a: !mo.tensor<[3, 8], f32>) -> !mo.tensor<[4, 6], f32> {
  %r = map.iter.opaque
      inputs (%a : !mo.tensor<[3, 8], f32>)
      outputs (%out : !mo.tensor<[4, 6], f32>) {
    map.iter.elementwise.body<[4, 6]>
        index (%idx: !map.index<2>)
        capturing {%a0 = %a : !mo.tensor<[3, 8], f32>, %out0 = %out : !mo.tensor<[4, 6], f32>} {
      %j = map.index.reshape<#map.index.reshape.spec<[3, 8] -> [4, 6]>> (%idx) : !map.index<2> -> !map.index<2>
      %v = map.load %a0[%j] : !mo.tensor<[3, 8], f32>
      map.store %out0[%idx] = %v : !mo.tensor<[4, 6], f32>
    }
  } {device = #M.device_ref<"cpu", 0>}
  mo.output %r : !mo.tensor<[4, 6], f32>
}

// A reshape that only adds a unit dim keeps the innermost coordinate in place,
// so a concat select at it limits the width as it would at the loop's own
// index: the GCD of its inputs' innermost extents.
// CHECK-LABEL: mo.graph @select_at_unit_reshape
// CHECK:       map.iter.elementwise.body<[4, 24]> max_simd_width(8)
mo.graph @select_at_unit_reshape(%a: !mo.tensor<[1, 4, 8], f32>, %b: !mo.tensor<[1, 4, 16], f32>) -> !mo.tensor<[4, 24], f32> {
  %r = map.iter.opaque
      inputs (%a : !mo.tensor<[1, 4, 8], f32>, %b : !mo.tensor<[1, 4, 16], f32>)
      outputs (%out : !mo.tensor<[4, 24], f32>) {
    map.iter.elementwise.body<[4, 24]>
        index (%idx: !map.index<2>)
        capturing {%a0 = %a : !mo.tensor<[1, 4, 8], f32>, %b0 = %b : !mo.tensor<[1, 4, 16], f32>, %out0 = %out : !mo.tensor<[4, 24], f32>} {
      %u = map.index.reshape<#map.index.reshape.spec<[1, 4, 24] -> [4, 24]>> (%idx) : !map.index<2> -> !map.index<3>
      %v = map.index.concat.select<#map.index.concat.spec<[1, 4, 8], [1, 4, 16] -> [1, 4, 24], axis = 2>> (%u) : !map.index<3> -> f32 (%i: !map.index<3>) {
        %x = map.load %a0[%i] : !mo.tensor<[1, 4, 8], f32>
        map.yield %x : f32
      }, (%i: !map.index<3>) {
        %x = map.load %b0[%i] : !mo.tensor<[1, 4, 16], f32>
        map.yield %x : f32
      }
      map.store %out0[%idx] = %v : !mo.tensor<[4, 24], f32>
    }
  } {device = #M.device_ref<"cpu", 0>}
  mo.output %r : !mo.tensor<[4, 24], f32>
}

// A store at a reshape adding a leading unit dim runs at any width.
// CHECK-LABEL: mo.graph @store_at_unit_reshape
// CHECK:       map.iter.elementwise.body<[4, 24]>
// CHECK-NOT:   max_simd_width
// CHECK:       mo.output
mo.graph @store_at_unit_reshape(%a: !mo.tensor<[4, 24], f32>) -> !mo.tensor<[1, 4, 24], f32> {
  %r = map.iter.opaque
      inputs (%a : !mo.tensor<[4, 24], f32>)
      outputs (%out : !mo.tensor<[1, 4, 24], f32>) {
    map.iter.elementwise.body<[4, 24]>
        index (%idx: !map.index<2>)
        capturing {%a0 = %a : !mo.tensor<[4, 24], f32>, %out0 = %out : !mo.tensor<[1, 4, 24], f32>} {
      %u = map.index.reshape<#map.index.reshape.spec<[1, 4, 24] -> [4, 24]>> (%idx) : !map.index<2> -> !map.index<3>
      %v = map.load %a0[%idx] : !mo.tensor<[4, 24], f32>
      map.store %out0[%u] = %v : !mo.tensor<[1, 4, 24], f32>
    }
  } {device = #M.device_ref<"cpu", 0>}
  mo.output %r : !mo.tensor<[1, 4, 24], f32>
}

// A trailing unit dim moves the innermost coordinate: width 1.
// CHECK-LABEL: mo.graph @store_at_trailing_unit_reshape
// CHECK:       map.iter.elementwise.body<[4, 24]> max_simd_width(1)
mo.graph @store_at_trailing_unit_reshape(%a: !mo.tensor<[4, 24], f32>) -> !mo.tensor<[4, 24, 1], f32> {
  %r = map.iter.opaque
      inputs (%a : !mo.tensor<[4, 24], f32>)
      outputs (%out : !mo.tensor<[4, 24, 1], f32>) {
    map.iter.elementwise.body<[4, 24]>
        index (%idx: !map.index<2>)
        capturing {%a0 = %a : !mo.tensor<[4, 24], f32>, %out0 = %out : !mo.tensor<[4, 24, 1], f32>} {
      %u = map.index.reshape<#map.index.reshape.spec<[4, 24, 1] -> [4, 24]>> (%idx) : !map.index<2> -> !map.index<3>
      %v = map.load %a0[%idx] : !mo.tensor<[4, 24], f32>
      map.store %out0[%u] = %v : !mo.tensor<[4, 24, 1], f32>
    }
  } {device = #M.device_ref<"cpu", 0>}
  mo.output %r : !mo.tensor<[4, 24, 1], f32>
}
