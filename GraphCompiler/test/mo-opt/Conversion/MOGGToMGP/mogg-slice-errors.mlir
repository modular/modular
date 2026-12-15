// RUN: mo-opt %s --mogg-to-mgp --verify-diagnostics

// Only kernels read a mogg.slice, through a stride view, so one left for
// MOGGToMGP has a reader that would need a buffer at the slice's offset.

mo.graph @sliceToOutput(%x: !mo.tensor<[10, 64], f32>) -> !mo.tensor<[3, 64], f32> {
  %start = mo.constant <#M.dense_array<1> : tensor<si64>> : !mo.tensor<[], si64>
  %stop = mo.constant <#M.dense_array<4> : tensor<si64>> : !mo.tensor<[], si64>
  // expected-error@+1 {{'mogg.slice' op has no lowering: only a kernel may read it, through a stride view}}
  %s = mogg.slice(%x, %start, %stop) : (!mo.tensor<[10, 64], f32>, !mo.tensor<[], si64>, !mo.tensor<[], si64>) -> !mo.tensor<[3, 64], f32>
  mo.output %s : !mo.tensor<[3, 64], f32>
}
