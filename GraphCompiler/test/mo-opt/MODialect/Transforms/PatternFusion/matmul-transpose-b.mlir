// RUN: mo-opt %s --mo-pattern-fusion | FileCheck %s

// MatmulTranspBPattern folds a 2D transpose of the weight into
// `transpose_b`.

// CHECK-LABEL: mo.graph @matmul_transpb
// CHECK: mo.matmul({{.*}}) [transpose_b = true] : (!mo.tensor<[M, K], f32>, !mo.tensor<[N, K], f32, {layout = #mo.layout<NK>}>)
mo.graph @matmul_transpb<M, K, N>(%x: !mo.tensor<[M, K], f32>, %w: !mo.tensor<[N, K], f32>) -> !mo.tensor<[M, N], f32> {
  %axes = mo.constant <#M.dense_array<1, 0> : tensor<2xsi32>> : !mo.tensor<[2], si32>
  %w_t = mo.transpose(%w, %axes) : (!mo.tensor<[N, K], f32>, !mo.tensor<[2], si32>) -> !mo.tensor<[K, N], f32, {layout = #mo.layout<KN>}>
  %mm = mo.matmul(%x, %w_t) : (!mo.tensor<[M, K], f32>, !mo.tensor<[K, N], f32, {layout = #mo.layout<KN>}>) -> !mo.tensor<[M, N], f32>
  mo.output %mm : !mo.tensor<[M, N], f32>
}

// Both matmuls that read the transposed weight fold it.
// CHECK-LABEL: mo.graph @matmul_reused_transpb
// CHECK: mo.matmul({{.*}}) [transpose_b = true] : (!mo.tensor<[M, K], f32>, !mo.tensor<[N, K], f32, {layout = #mo.layout<NK>}>)
// CHECK: mo.matmul({{.*}}) [transpose_b = true] : (!mo.tensor<[M, K], f32>, !mo.tensor<[N, K], f32, {layout = #mo.layout<NK>}>)
mo.graph @matmul_reused_transpb<M, K, N>(%x: !mo.tensor<[M, K], f32>, %w: !mo.tensor<[N, K], f32>) -> (!mo.tensor<[M, N], f32>, !mo.tensor<[M, N], f32>) {
  %axes = mo.constant <#M.dense_array<1, 0> : tensor<2xsi32>> : !mo.tensor<[2], si32>
  %w_t = mo.transpose(%w, %axes) : (!mo.tensor<[N, K], f32>, !mo.tensor<[2], si32>) -> !mo.tensor<[K, N], f32, {layout = #mo.layout<KN>}>
  %mm1 = mo.matmul(%x, %w_t) : (!mo.tensor<[M, K], f32>, !mo.tensor<[K, N], f32, {layout = #mo.layout<KN>}>) -> !mo.tensor<[M, N], f32>
  %x2 = mo.add(%x, %x) : !mo.tensor<[M, K], f32>
  %mm2 = mo.matmul(%x2, %w_t) : (!mo.tensor<[M, K], f32>, !mo.tensor<[K, N], f32, {layout = #mo.layout<KN>}>) -> !mo.tensor<[M, N], f32>
  mo.output %mm1, %mm2 : !mo.tensor<[M, N], f32>, !mo.tensor<[M, N], f32>
}

// A weight that a non-constant op produces folds too: the NK layout goes on a
// new rebind, so the producer keeps its own type.
// CHECK-LABEL: mo.graph @matmul_mul_transpb
// CHECK-NOT: mo.transpose
// CHECK: mo.matmul({{.*}}) [transpose_b = true] : (!mo.tensor<[M, K], f32>, !mo.tensor<[N, K], f32, {layout = #mo.layout<NK>}>)
mo.graph @matmul_mul_transpb<M, K, N>(%x: !mo.tensor<[M, K], f32>, %w: !mo.tensor<[N, K], f32>) -> !mo.tensor<[M, N], f32> {
  %axes = mo.constant <#M.dense_array<1, 0> : tensor<2xsi32>> : !mo.tensor<[2], si32>
  %ww = mo.mul(%w, %w) : !mo.tensor<[N, K], f32>
  %w_t = mo.transpose(%ww, %axes) : (!mo.tensor<[N, K], f32>, !mo.tensor<[2], si32>) -> !mo.tensor<[K, N], f32, {layout = #mo.layout<KN>}>
  %mm = mo.matmul(%x, %w_t) : (!mo.tensor<[M, K], f32>, !mo.tensor<[K, N], f32, {layout = #mo.layout<KN>}>) -> !mo.tensor<[M, N], f32>
  mo.output %mm : !mo.tensor<[M, N], f32>
}

// The weight feeds one matmul directly and another through a transpose; only
// the transposed use folds.
// CHECK-LABEL: mo.graph @matmul_transpb_multi_layout_weight
// CHECK: mo.matmul({{.*}}) [transpose_b = true] : (!mo.tensor<[4, 2], f32, {layout = #mo.layout<KN>}>, !mo.tensor<[4, 2], f32, {layout = #mo.layout<NK>}>)
// CHECK: mo.matmul({{.*}}) : (!mo.tensor<[2, 4], f32>, !mo.tensor<[4, 2], f32, {layout = #mo.layout<KN>}>)
mo.graph @matmul_transpb_multi_layout_weight(%x: !mo.tensor<[4, 2], f32>, %w: !mo.tensor<[4, 2], f32, {layout = #mo.layout<KN>}>) -> (!mo.tensor<[4, 4], f32>, !mo.tensor<[2, 2], f32>) {
  %axes = mo.constant <#M.dense_array<1, 0> : tensor<2xsi32>> : !mo.tensor<[2], si32>
  %x_t = mo.transpose(%x, %axes) : (!mo.tensor<[4, 2], f32>, !mo.tensor<[2], si32>) -> !mo.tensor<[2, 4], f32>
  %w_t = mo.transpose(%w, %axes) : (!mo.tensor<[4, 2], f32, {layout = #mo.layout<KN>}>, !mo.tensor<[2], si32>) -> !mo.tensor<[2, 4], f32, {layout = #mo.layout<KN>}>
  %mm1 = mo.matmul(%w, %w_t) : (!mo.tensor<[4, 2], f32, {layout = #mo.layout<KN>}>, !mo.tensor<[2, 4], f32, {layout = #mo.layout<KN>}>) -> !mo.tensor<[4, 4], f32>
  %mm2 = mo.matmul(%x_t, %w) : (!mo.tensor<[2, 4], f32>, !mo.tensor<[4, 2], f32, {layout = #mo.layout<KN>}>) -> !mo.tensor<[2, 2], f32>
  mo.output %mm1, %mm2 : !mo.tensor<[4, 4], f32>, !mo.tensor<[2, 2], f32>
}
