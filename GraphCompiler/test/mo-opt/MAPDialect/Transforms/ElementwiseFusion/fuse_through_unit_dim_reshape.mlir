// RUN: mo-opt %s --mogg-import-packages --mo-to-map --map-fuse-kernels | FileCheck %s

// A reshape that only adds or drops unit dims maps each coordinate to one, so
// a producer fuses into a consumer that reads it through such a reshape.

// CHECK-LABEL: mo.graph @fuseThroughUnitDimReshape
// CHECK:       map.iter.elementwise<[8, 1]>
// CHECK:         map.index.reshape<
// CHECK:         map.call.elementwise @{{.*}}.Exp
// CHECK:         map.call.elementwise @{{.*}}.Negative
// CHECK-NOT:   map.iter.elementwise
// CHECK:       mo.output
mo.graph @fuseThroughUnitDimReshape(%x: !mo.tensor<[8], f32>) -> !mo.tensor<[8, 1], f32> {
  %e = mo.exp(%x) : !mo.tensor<[8], f32>
  %r = mo.static.reshape(%e) : !mo.tensor<[8], f32> -> !mo.tensor<[8, 1], f32>
  %n = mo.negative(%r) : !mo.tensor<[8, 1], f32>
  mo.output %n : !mo.tensor<[8, 1], f32>
}

// The same holds when the reshape drops the unit dim.

// CHECK-LABEL: mo.graph @fuseThroughDroppedUnitDim
// CHECK:       map.iter.elementwise<[8]>
// CHECK:         map.call.elementwise @{{.*}}.Exp
// CHECK:         map.call.elementwise @{{.*}}.Negative
// CHECK-NOT:   map.iter.elementwise
// CHECK:       mo.output
mo.graph @fuseThroughDroppedUnitDim(%x: !mo.tensor<[1, 8], f32>) -> !mo.tensor<[8], f32> {
  %e = mo.exp(%x) : !mo.tensor<[1, 8], f32>
  %r = mo.static.reshape(%e) : !mo.tensor<[1, 8], f32> -> !mo.tensor<[8], f32>
  %n = mo.negative(%r) : !mo.tensor<[8], f32>
  mo.output %n : !mo.tensor<[8], f32>
}

// A reshape that regroups coordinates is still a fusion barrier: the exp stays
// in its own kernel.

// CHECK-LABEL: mo.graph @noFuseThroughRegroupingReshape
// CHECK:       map.iter.elementwise<[8, 4]>
// CHECK:         map.call.elementwise @{{.*}}.Exp
// CHECK:       map.iter.elementwise<[32]>
// CHECK:         map.index.reshape<
// CHECK-NOT:     map.call.elementwise @{{.*}}.Exp
// CHECK:         map.call.elementwise @{{.*}}.Negative
// CHECK:       mo.output
mo.graph @noFuseThroughRegroupingReshape(%x: !mo.tensor<[8, 4], f32>) -> !mo.tensor<[32], f32> {
  %e = mo.exp(%x) : !mo.tensor<[8, 4], f32>
  %r = mo.static.reshape(%e) : !mo.tensor<[8, 4], f32> -> !mo.tensor<[32], f32>
  %n = mo.negative(%r) : !mo.tensor<[32], f32>
  mo.output %n : !mo.tensor<[32], f32>
}

// A producer that loads through a view of its own does not fuse through the
// reshape: its view would sit on top of the reshape.

// CHECK-LABEL: mo.graph @noFuseWhenProducerReadsThroughView
// CHECK:       map.iter.elementwise<[4, 8]>
// CHECK:         map.index.broadcast<
// CHECK:         map.call.elementwise @{{.*}}.Add
// CHECK:       map.iter.elementwise<[4, 8, 1]>
// CHECK-NOT:     map.call.elementwise @{{.*}}.Add
// CHECK:         map.call.elementwise @{{.*}}.Negative
// CHECK:       mo.output
mo.graph @noFuseWhenProducerReadsThroughView(%x: !mo.tensor<[4, 8], f32>, %y: !mo.tensor<[1, 8], f32>) -> !mo.tensor<[4, 8, 1], f32> {
  %b = mo.static.broadcast_to(%y) : !mo.tensor<[1, 8], f32> -> !mo.tensor<[4, 8], f32>
  %a = mo.add(%x, %b) : !mo.tensor<[4, 8], f32>
  %r = mo.static.reshape(%a) : !mo.tensor<[4, 8], f32> -> !mo.tensor<[4, 8, 1], f32>
  %n = mo.negative(%r) : !mo.tensor<[4, 8, 1], f32>
  mo.output %n : !mo.tensor<[4, 8, 1], f32>
}

// A one-element tensor reads the same value at every index, so a producer
// that broadcasts one still fuses through the reshape.

// CHECK-LABEL: mo.graph @fuseWhenProducerReadsOneElement
// CHECK:       map.iter.elementwise<[4, 8, 1]>
// CHECK:         map.call.elementwise @{{.*}}.Add
// CHECK:         map.call.elementwise @{{.*}}.Negative
// CHECK-NOT:   map.iter.elementwise
// CHECK:       mo.output
mo.graph @fuseWhenProducerReadsOneElement(%x: !mo.tensor<[4, 8], f32>, %y: !mo.tensor<[], f32>) -> !mo.tensor<[4, 8, 1], f32> {
  %b = mo.static.broadcast_to(%y) : !mo.tensor<[], f32> -> !mo.tensor<[4, 8], f32>
  %a = mo.add(%x, %b) : !mo.tensor<[4, 8], f32>
  %r = mo.static.reshape(%a) : !mo.tensor<[4, 8], f32> -> !mo.tensor<[4, 8, 1], f32>
  %n = mo.negative(%r) : !mo.tensor<[4, 8, 1], f32>
  mo.output %n : !mo.tensor<[4, 8, 1], f32>
}
