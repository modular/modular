// RUN: mo-opt %s --mogg-import-packages --mo-to-map --map-fuse-horizontal | FileCheck %s
// RUN: mo-opt %s --mogg-import-packages --mo-to-map --map-fuse-views --map-fuse-horizontal | FileCheck %s --check-prefix=VIEWS

// A consumer that reads two results of one producer merges with it: the
// merged kernel computes both values, stores each for its escaping reader,
// and the consumer takes both computed values instead of reloading them.
// Sibling fusion first merges the two muls, so the consumer sees them as one
// kernel's results, which is the shape an optimizer step produces.
//
// The merge still requires every forwarded result to stay stored for another
// reader, and the consumer to read each one at its own index.

// CHECK-LABEL: mo.graph @two_results_one_consumer
// CHECK:       %[[OUT:.*]]:3 = map.iter.elementwise<[8, 8]>
// CHECK:       %[[M:[a-z0-9]+]] = map.call.elementwise @{{.*}}.Mul
// CHECK-NEXT:  map.store %{{.*}} = %[[M]]
// CHECK:       %[[V:[a-z0-9]+]] = map.call.elementwise @{{.*}}.Mul
// CHECK-NEXT:  map.store %{{.*}} = %[[V]]
// CHECK-NEXT:  %[[Z:[a-z0-9]+]] = map.call.elementwise @{{.*}}.Sub(%[[M]], %[[V]])
// CHECK-NEXT:  map.store %{{.*}} = %[[Z]]
// CHECK-NOT:   map.iter.elementwise
// CHECK:       mo.output %[[OUT]]#0, %[[OUT]]#1, %[[OUT]]#2
mo.graph @two_results_one_consumer(%g: !mo.tensor<[8, 8], f32>, %b: !mo.tensor<[8, 8], f32>) -> (!mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>) {
  %m = mo.mul(%g, %b) : !mo.tensor<[8, 8], f32>
  %v = mo.mul(%g, %g) : !mo.tensor<[8, 8], f32>
  %z = mo.sub(%m, %v) : !mo.tensor<[8, 8], f32>
  mo.output %m, %v, %z : !mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>
}

// A consumer that takes the same result twice is still one consumer, so the
// producer merges in and both of the consumer's loads take the computed value.

// CHECK-LABEL: mo.graph @consumer_reads_result_twice
// CHECK:       %[[OUT:.*]]:2 = map.iter.elementwise<[8, 8]>
// CHECK:       %[[X:[a-z0-9]+]] = map.call.elementwise @{{.*}}.Mul
// CHECK-NEXT:  map.store %{{.*}} = %[[X]]
// CHECK-NEXT:  %[[Y:[a-z0-9]+]] = map.call.elementwise @{{.*}}.Mul(%[[X]], %[[X]])
// CHECK-NEXT:  map.store %{{.*}} = %[[Y]]
// CHECK-NOT:   map.iter.elementwise
// CHECK:       mo.output %[[OUT]]#0, %[[OUT]]#1
mo.graph @consumer_reads_result_twice(%a: !mo.tensor<[8, 8], f32>, %b: !mo.tensor<[8, 8], f32>) -> (!mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>) {
  %x = mo.mul(%a, %b) : !mo.tensor<[8, 8], f32>
  %y = mo.mul(%x, %x) : !mo.tensor<[8, 8], f32>
  mo.output %x, %y : !mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>
}

// One of the two results has no reader besides the consumer, so it is never
// stored for anyone: merging would add a store main does not have.

// CHECK-LABEL: mo.graph @one_result_has_no_other_reader
// CHECK-COUNT-2: map.iter.elementwise<[8, 8]>
mo.graph @one_result_has_no_other_reader(%g: !mo.tensor<[8, 8], f32>, %b: !mo.tensor<[8, 8], f32>) -> (!mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>) {
  %x = mo.mul(%g, %b) : !mo.tensor<[8, 8], f32>
  %y = mo.mul(%g, %g) : !mo.tensor<[8, 8], f32>
  %z = mo.sub(%x, %y) : !mo.tensor<[8, 8], f32>
  mo.output %x, %z : !mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>
}

// Once view fusion moves the transpose into the consumer, it reads the second
// result at a transposed index, so no single iteration holds both values.

// VIEWS-LABEL:  mo.graph @one_result_transposed
// VIEWS-COUNT-2: map.iter.elementwise<[8, 8]>
mo.graph @one_result_transposed(%g: !mo.tensor<[8, 8], f32>, %b: !mo.tensor<[8, 8], f32>) -> (!mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>) {
  %x = mo.mul(%g, %b) : !mo.tensor<[8, 8], f32>
  %y = mo.mul(%g, %g) : !mo.tensor<[8, 8], f32>
  %perm = mo.constant <#M.dense_array<1, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %t = mo.transpose(%y, %perm) : (!mo.tensor<[8, 8], f32>, !mo.tensor<[2], si64>) -> !mo.tensor<[8, 8], f32>
  %z = mo.add(%x, %t) : !mo.tensor<[8, 8], f32>
  mo.output %x, %y, %z : !mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>
}
