// RUN: mo-opt --mlir-print-local-scope %s --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_pkg" --mo-to-map --canonicalize --map-fuse-elementwise | FileCheck %s

// The second add reads the first through a rebind. The rebind moves to the
// first add's inputs, so both adds fuse into one kernel.
mo.graph @fuse_through_rebind<B, C>(
  %x: !mo.tensor<[B, 2, 3], f32>,
  %y: !mo.tensor<[B, 2, 3], f32>,
  %z: !mo.tensor<[C, 2, 3], f32>
) -> !mo.tensor<[C, 2, 3], f32> {
  %sum = mo.add(%x, %y) : !mo.tensor<[B, 2, 3], f32>
  %rebound = mo.rebind(%sum) : !mo.tensor<[B, 2, 3], f32> -> !mo.tensor<[C, 2, 3], f32>
  %out = mo.add(%rebound, %z) : !mo.tensor<[C, 2, 3], f32>
  mo.output %out : !mo.tensor<[C, 2, 3], f32>
}

// CHECK-LABEL: mo.graph @fuse_through_rebind
// CHECK-COUNT-2: mo.rebind(%{{.*}}) : !mo.tensor<[B, 2, 3], f32> -> !mo.tensor<[C, 2, 3], f32>
// CHECK:       %[[OUT:.*]] = map.iter.elementwise<[C, 2, 3]>
// CHECK:         map.call.elementwise @{{.*}}.Add
// CHECK:         map.call.elementwise @{{.*}}.Add
// CHECK:       fusionInfo = #mogg.fusion<#mogg.fusion_elementwise<[#mogg.fusion_leaf<"mo.add"{{.*}}, #mogg.fusion_leaf<"mo.add"{{.*}}]>>
// CHECK-NOT:   map.iter.elementwise
// CHECK:       mo.output %[[OUT]]
