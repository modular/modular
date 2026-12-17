// The environment keeps glibc from handing freed memory straight back and
// scribbles over it, so a read of an erased op crashes instead of finding a
// recycled one.
// RUN: env GLIBC_TUNABLES=glibc.malloc.tcache_count=0:glibc.malloc.mxfast=0 MALLOC_PERTURB_=165 \
// RUN:   mo-opt --mlir-print-local-scope %s --mogg-import-packages="mojo-pkg-paths=%kernel_api_test_lib" \
// RUN:   --mo-to-map --map-fuse-views --cse --map-fuse-elementwise --map-fuse-reshape-epilogue | FileCheck %s

// The add reads the producer's result and the exp's result through one
// reshape of the loop index once CSE merges the two. The exp then fuses into
// the add through that unit-dim reshape, so the load of `%z` reads through it
// too. Moving the reshape onto the producer's store keeps it for `%z`.

// CHECK-LABEL: mo.graph @custom_shared_reshape_add
// CHECK:       %[[OUT:.*]] = map.iter.opaque
// CHECK:       map.iter.epilogue (%[[VAL:.*]] : f32, %[[IDX:.*]] : !map.index<1>)
// CHECK:       %[[SIDX:.*]] = map.index.reshape<#map.index.reshape.spec<[1, 1] -> [1]>> (%[[IDX]])
// CHECK:       %[[LIDX:.*]] = map.index.reshape<#map.index.reshape.spec<[1] -> [1, 1]>> (%[[SIDX]])
// CHECK:       %[[ZV:.*]] = map.load %{{.*}}[%[[LIDX]]] : !mo.tensor<[1], f32>
// CHECK:       %[[EXP:.*]] = map.call.elementwise @{{.*}}.Exp(%[[ZV]])
// CHECK:       %[[ADD:.*]] = map.call.elementwise @{{.*}}.Add(%[[VAL]], %[[EXP]])
// CHECK:       map.store %{{.*}}[%[[SIDX]]] = %[[ADD]] : !mo.tensor<[1, 1], f32>
// CHECK-NOT:   map.iter.elementwise
// CHECK:       mo.output %[[OUT]] : !mo.tensor<[1, 1], f32>
mo.graph @custom_shared_reshape_add(
  %x: !mo.tensor<[1], f32>,
  %z: !mo.tensor<[1], f32>
) -> !mo.tensor<[1, 1], f32> {
  %c = mo.custom [symbol = "map_lower_one_fused_output", device = #M.device_ref<"cpu", 0>](%x) : (!mo.tensor<[1], f32>) -> !mo.tensor<[1], f32>
  %e = mo.exp(%z) : !mo.tensor<[1], f32>
  %cr = mo.static.reshape(%c) : !mo.tensor<[1], f32> -> !mo.tensor<[1, 1], f32>
  %er = mo.static.reshape(%e) : !mo.tensor<[1], f32> -> !mo.tensor<[1, 1], f32>
  %out = mo.add(%cr, %er) : !mo.tensor<[1, 1], f32>
  mo.output %out : !mo.tensor<[1, 1], f32>
}
