// RUN: mo-opt %s --mogg-to-mgp --verify-diagnostics

// Only kernels read a mogg.slice, through a stride view, so one left for
// MOGGToMGP has a reader that would need a buffer at the slice's offset.

mo.graph @sliceToOutput(%x: !mo.tensor<[10, 64], f32>) -> !mo.tensor<[3, 64], f32> {
  %starts = mo.constant <#M.dense_array<1, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stops = mo.constant <#M.dense_array<4, 64> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %steps = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  // expected-error@+1 {{'mogg.slice' op has no lowering: only a kernel may read it, through a stride view}}
  %s = mogg.slice(%x, %starts, %stops, %steps) : (!mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[3, 64], f32>
  mo.output %s : !mo.tensor<[3, 64], f32>
}
