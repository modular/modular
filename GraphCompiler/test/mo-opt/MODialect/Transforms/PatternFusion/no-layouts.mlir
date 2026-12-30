// RUN: mo-opt %s --mo-pattern-fusion | FileCheck %s

// Without `--mo-infer-layouts` no tensor has a layout, so the patterns that
// read the layout of a matmul's weight or a conv's filter leave the op as it
// is. A plain matmul reaches `MatmulConstBPattern` and
// `ForceMatmulTransposeBForGPU`, a transposed weight `MatmulTranspBPattern`,
// and the convs `ConvConstFilterPattern` and `ConvTransposeConstFilterPattern`.

// CHECK-LABEL: mo.graph @matmul_without_layouts
// CHECK:       mo.matmul
// CHECK-NOT:   transpose_b
mo.graph @matmul_without_layouts<M, K, N>(%x: !mo.tensor<[M, K], f32>, %w: !mo.tensor<[K, N], f32>) -> !mo.tensor<[M, N], f32> {
  %mm = mo.matmul(%x, %w) : (!mo.tensor<[M, K], f32>, !mo.tensor<[K, N], f32>) -> !mo.tensor<[M, N], f32>
  mo.output %mm : !mo.tensor<[M, N], f32>
}

// CHECK-LABEL: mo.graph @matmul_transpose_without_layouts
// CHECK:       mo.transpose
// CHECK:       mo.matmul
// CHECK-NOT:   transpose_b
mo.graph @matmul_transpose_without_layouts<M, K, N>(%x: !mo.tensor<[M, K], f32>, %w: !mo.tensor<[N, K], f32>) -> !mo.tensor<[M, N], f32> {
  %axes = mo.constant <#M.dense_array<1, 0> : tensor<2xsi32>> : !mo.tensor<[2], si32>
  %w_t = mo.transpose(%w, %axes) : (!mo.tensor<[N, K], f32>, !mo.tensor<[2], si32>) -> !mo.tensor<[K, N], f32>
  %mm = mo.matmul(%x, %w_t) : (!mo.tensor<[M, K], f32>, !mo.tensor<[K, N], f32>) -> !mo.tensor<[M, N], f32>
  mo.output %mm : !mo.tensor<[M, N], f32>
}

// CHECK-LABEL: mo.graph @conv_without_layouts
// CHECK-NOT:   mo.layout.transform
// CHECK:       mo.conv
mo.graph @conv_without_layouts(%input: !mo.tensor<[4, 3, 3, 1], f32>) -> !mo.tensor<[4, 2, 2, 1], f32> {
  %filter = mo.constant <#M.dense_array<2.0, 1.0, 3.0, 5.0> : tensor<2x2x1x1xf32>> : !mo.tensor<[2, 2, 1, 1], f32>
  %strides = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %dilations = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %pa = mo.constant <#M.dense_array<0, 0, 0, 0> : tensor<4xsi64>> : !mo.tensor<[4], si64>
  %ng = mo.constant <#M.dense_array<1> : tensor<si64>> : !mo.tensor<[], si64>
  %res = mo.conv(%input, %filter) [strides = %strides, dilations = %dilations, paddings = %pa, num_groups = %ng, filter_layout = ""] : (
    !mo.tensor<[4, 3, 3, 1], f32>, !mo.tensor<[2, 2, 1, 1], f32>,
    !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[4], si64>, !mo.tensor<[], si64>
  ) -> !mo.tensor<[4, 2, 2, 1], f32>
  mo.output %res : !mo.tensor<[4, 2, 2, 1], f32>
}

// CHECK-LABEL: mo.graph @conv_transpose_without_layouts
// CHECK-NOT:   mo.layout.transform
// CHECK:       mo.conv_transpose
mo.graph @conv_transpose_without_layouts(%input: !mo.tensor<[1, 4, 4, 2], f32>) -> !mo.tensor<[1, 6, 6, 2], f32> {
  %filter  = mo.constant <#M.dense_array<1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0> : tensor<2x2x2x2xf32>> : !mo.tensor<[2, 2, 2, 2], f32>
  %strides = mo.constant <#M.dense_array<2, 2> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %dilations = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %pa = mo.constant <#M.dense_array<1, 1, 1, 1> : tensor<4xsi64>> : !mo.tensor<[4], si64>
  %opa = mo.constant <#M.dense_array<0, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.conv_transpose(%input, %filter) [strides = %strides, dilations = %dilations, paddings = %pa, output_paddings = %opa, filter_layout = ""] : (
    !mo.tensor<[1, 4, 4, 2], f32>, !mo.tensor<[2, 2, 2, 2], f32>,
    !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[4], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[1, 6, 6, 2], f32>
  mo.output %res : !mo.tensor<[1, 6, 6, 2], f32>
}
