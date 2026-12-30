// RUN: mo-opt %s --canonicalize | FileCheck %s

//===----------------------------------------------------------------------===//
// LayoutTransformOp
//===----------------------------------------------------------------------===//

// CHECK:      mo.graph @layout_transform_different_layout<N, H, W, C>(
// CHECK-SAME:   %[[INPUT:.*]]: !mo.tensor<[N, H, W, C], f32, {layout = #mo.layout<NHWC>}>
// CHECK-SAME: ) -> !mo.tensor<[N, C, H, W], f32, {layout = #mo.layout<NCHW>}> {
mo.graph @layout_transform_different_layout<N, H, W, C>(
  %input: !mo.tensor<[N, H, W, C], f32, {layout = #mo.layout<NHWC>}>
) -> !mo.tensor<[N, C, H, W], f32, {layout = #mo.layout<NCHW>}> {

  // CHECK-NEXT: %[[RES:.*]] = mo.layout.transform(%[[INPUT]]) :
  // CHECK-SAME:   !mo.tensor<[N, H, W, C], f32, {layout = #mo.layout<NHWC>}> ->
  // CHECK-SAME:   !mo.tensor<[N, C, H, W], f32, {layout = #mo.layout<NCHW>}>
  %res = mo.layout.transform(%input) :
    !mo.tensor<[N, H, W, C], f32, {layout = #mo.layout<NHWC>}> ->
    !mo.tensor<[N, C, H, W], f32, {layout = #mo.layout<NCHW>}>

  // CHECK-NEXT: mo.output %[[RES]] : !mo.tensor<[N, C, H, W], f32, {layout = #mo.layout<NCHW>}>
  mo.output %res : !mo.tensor<[N, C, H, W], f32, {layout = #mo.layout<NCHW>}>
}

// CHECK:      mo.graph @layout_transform_same_layout_folded<N, H, W, C>(
// CHECK-SAME:   %[[INPUT:.*]]: !mo.tensor<[N, H, W, C], f32, {layout = #mo.layout<NHWC>}>
// CHECK-SAME: ) -> !mo.tensor<[N, H, W, C], f32, {layout = #mo.layout<NHWC>}> {
mo.graph @layout_transform_same_layout_folded<N, H, W, C>(
  %input: !mo.tensor<[N, H, W, C], f32, {layout = #mo.layout<NHWC>}>
) -> !mo.tensor<[N, H, W, C], f32, {layout = #mo.layout<NHWC>}> {

  %res = mo.layout.transform(%input) :
    !mo.tensor<[N, H, W, C], f32, {layout = #mo.layout<NHWC>}> ->
    !mo.tensor<[N, H, W, C], f32, {layout = #mo.layout<NHWC>}>

  // CHECK-NEXT: mo.output %[[INPUT]] : !mo.tensor<[N, H, W, C], f32, {layout = #mo.layout<NHWC>}>
  mo.output %res : !mo.tensor<[N, H, W, C], f32, {layout = #mo.layout<NHWC>}>
}
