// RUN: mo-opt %s --mogg-import-packages --mo-to-map --map-fuse-horizontal --map-fuse-epilogue | FileCheck %s

// An opaque kernel keeps the outputs it declares, so a consumer with more than
// one output never fuses into its epilogue. Horizontal fusion runs first
// because it builds the multi-output consumer: the sibling consumers of `%mm`
// merge into one kernel, which is then `%mm`'s only user.

// CHECK-LABEL: mo.graph @matmul_two_adds
// CHECK:       %[[MM:[0-9]+]] = map.iter.opaque
// CHECK:       map.iter.epilogue
// CHECK-NEXT:  map.store
// CHECK-NEXT:  }
// CHECK:       map.call.opaque @{{.*}}.Matmul
// CHECK:       %[[PAIR:[0-9]+]]:2 = map.iter.elementwise<[8, 8]>
// CHECK-NEXT:  inputs (%[[MM]]: !mo.tensor<[8, 8], f32>
// CHECK:       mo.output %[[PAIR]]#0, %[[PAIR]]#1
mo.graph @matmul_two_adds(
  %x: !mo.tensor<[8, 8], f32>,
  %y: !mo.tensor<[8, 8], f32>,
  %z: !mo.tensor<[8, 8], f32>,
  %w: !mo.tensor<[8, 8], f32>
) -> (!mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>) {
  %mm = mo.matmul(%x, %y) : (!mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>) -> !mo.tensor<[8, 8], f32>
  %a = mo.add(%mm, %z) : !mo.tensor<[8, 8], f32>
  %b = mo.add(%mm, %w) : !mo.tensor<[8, 8], f32>
  mo.output %a, %b : !mo.tensor<[8, 8], f32>, !mo.tensor<[8, 8], f32>
}

// The same with outputs of different dtypes.

// CHECK-LABEL: mo.graph @matmul_add_and_cast
// CHECK:       %[[MM:[0-9]+]] = map.iter.opaque
// CHECK:       map.iter.epilogue
// CHECK-NEXT:  map.store
// CHECK-NEXT:  }
// CHECK:       map.call.opaque @{{.*}}.Matmul
// CHECK:       %[[PAIR:[0-9]+]]:2 = map.iter.elementwise<[2, 2]>
// CHECK-NEXT:  inputs (%[[MM]]: !mo.tensor<[2, 2], f32>
// CHECK:       mo.output %[[PAIR]]#0, %[[PAIR]]#1
mo.graph @matmul_add_and_cast(
  %a: !mo.tensor<[2, 2], f32>,
  %b: !mo.tensor<[2, 2], f32>,
  %y: !mo.tensor<[2, 2], f32>
) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], si32>) {
  %mm = mo.matmul(%a, %b) : (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) -> !mo.tensor<[2, 2], f32>
  %s = mo.add(%mm, %y) : !mo.tensor<[2, 2], f32>
  %c = mo.cast(%mm) : (!mo.tensor<[2, 2], f32>) -> !mo.tensor<[2, 2], si32>
  mo.output %s, %c : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], si32>
}

// The same over a symbolic extent: one dim parameter binds the matmul, both
// adds and both outputs.

// CHECK-LABEL: mo.graph @matmul_two_adds_dynamic<N>
// CHECK:       %[[MM:[0-9]+]] = map.iter.opaque
// CHECK:       map.iter.epilogue
// CHECK-NEXT:  map.store
// CHECK-NEXT:  }
// CHECK:       map.call.opaque @{{.*}}.Matmul
// CHECK:       %[[PAIR:[0-9]+]]:2 = map.iter.elementwise<[N, N]>
// CHECK-NEXT:  inputs (%[[MM]]: !mo.tensor<[N, N], f32>
// CHECK:       mo.output %[[PAIR]]#0, %[[PAIR]]#1
mo.graph @matmul_two_adds_dynamic<N>(
  %x: !mo.tensor<[N, N], f32>,
  %y: !mo.tensor<[N, N], f32>,
  %z: !mo.tensor<[N, N], f32>,
  %w: !mo.tensor<[N, N], f32>
) -> (!mo.tensor<[N, N], f32>, !mo.tensor<[N, N], f32>) {
  %mm = mo.matmul(%x, %y) : (!mo.tensor<[N, N], f32>, !mo.tensor<[N, N], f32>) -> !mo.tensor<[N, N], f32>
  %a = mo.add(%mm, %z) : !mo.tensor<[N, N], f32>
  %b = mo.add(%mm, %w) : !mo.tensor<[N, N], f32>
  mo.output %a, %b : !mo.tensor<[N, N], f32>, !mo.tensor<[N, N], f32>
}

// A gather's epilogue owns its store rather than returning a value for the
// kernel to store; the pair stays out of it all the same.

// CHECK-LABEL: mo.graph @gather_two_adds
// CHECK:       %[[G:[0-9]+]] = map.iter.opaque
// CHECK:       map.iter.epilogue
// CHECK-NEXT:  map.store
// CHECK-NEXT:  }
// CHECK:       map.call.opaque @{{.*}}Gather
// CHECK:       %[[PAIR:[0-9]+]]:2 = map.iter.elementwise<[4, 4]>
// CHECK-NEXT:  inputs (%[[G]]: !mo.tensor<[4, 4], f32>
// CHECK:       mo.output %[[PAIR]]#0, %[[PAIR]]#1
mo.graph @gather_two_adds(
  %x: !mo.tensor<[6, 4], f32>,
  %idx: !mo.tensor<[4], si64>,
  %y: !mo.tensor<[4, 4], f32>,
  %z: !mo.tensor<[4, 4], f32>
) -> (!mo.tensor<[4, 4], f32>, !mo.tensor<[4, 4], f32>) {
  %g = mo.gather(%x, %idx) [axis = 0] : (!mo.tensor<[6, 4], f32>, !mo.tensor<[4], si64>) -> !mo.tensor<[4, 4], f32>
  %a = mo.add(%g, %y) : !mo.tensor<[4, 4], f32>
  %b = mo.add(%g, %z) : !mo.tensor<[4, 4], f32>
  mo.output %a, %b : !mo.tensor<[4, 4], f32>, !mo.tensor<[4, 4], f32>
}
