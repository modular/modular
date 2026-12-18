// RUN: mo-opt %s --mogg-import-packages --mo-to-map --map-raise-back-contiguous-views | FileCheck %s

// A slice with symbolic shapes that a kernel reads raises to mogg.slice when
// its bounds are constants or parameter expressions and it cuts the first dim
// whose extent isn't 1, keeping every later dim whole. The slice keeps its
// bounds tensors, which the kernel reads at runtime.

// CHECK-LABEL: mo.graph @symbolicStartLeadingDim
// CHECK-NOT:     map.iter.elementwise
// CHECK:         [[STARTS:%.*]] = mo.shape.to_tensor
// CHECK:         [[STOPS:%.*]] = mo.shape.to_tensor
// CHECK:         [[STEPS:%.*]] = mo.constant
// CHECK:         mogg.slice(%arg0, [[STARTS]], [[STOPS]], [[STEPS]]) : (!mo.tensor<[N, C], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[B, C], f32>
mo.graph @symbolicStartLeadingDim<N, C, A, B>(
    %input: !mo.tensor<[N, C], f32>,
    %sizes: !mo.tensor<[A, B], si64>
) -> !mo.tensor<[B, C], f32> {
  %start_shape = mosh.param.to_value: !mosh.ape = <[A, 0]>
  %start = mo.shape.to_tensor(%start_shape) -> !mo.tensor<[2], si64>
  %stop_shape = mosh.param.to_value: !mosh.ape = <[add(A, B), 9223372036854775807]>
  %stop = mo.shape.to_tensor(%stop_shape) -> !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[N, C], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[B, C], f32>
  %neg = mo.negative(%res) : !mo.tensor<[B, C], f32>
  mo.output %neg : !mo.tensor<[B, C], f32>
}

// The trailing dims of a split piece keep their input's full extent through
// their bounds, even where the result names that extent with another
// parameter.

// CHECK-LABEL: mo.graph @symbolicSplitPiece
// CHECK-NOT:     map.iter.elementwise
// CHECK:         mogg.slice(%arg0, %{{.*}}, %{{.*}}, %{{.*}}) : (!mo.tensor<[N, C, K], f32>, !mo.tensor<[3], si64>, !mo.tensor<[3], si64>, !mo.tensor<[3], si64>) -> !mo.tensor<[B, D, E], f32>
mo.graph @symbolicSplitPiece<N, C, K, A, B, D, E>(
    %input: !mo.tensor<[N, C, K], f32>,
    %sizes: !mo.tensor<[A, B, D, E], si64>
) -> !mo.tensor<[B, D, E], f32> {
  %start_shape = mosh.param.to_value: !mosh.ape = <[A, 0, 0]>
  %start = mo.shape.to_tensor(%start_shape) -> !mo.tensor<[3], si64>
  %stop_shape = mosh.param.to_value: !mosh.ape = <[add(A, B), 9223372036854775807, 9223372036854775807]>
  %stop = mo.shape.to_tensor(%stop_shape) -> !mo.tensor<[3], si64>
  %step = mo.constant <#M.dense_array<1, 1, 1> : tensor<3xsi64>> : !mo.tensor<[3], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[N, C, K], f32>, !mo.tensor<[3], si64>, !mo.tensor<[3], si64>, !mo.tensor<[3], si64>
  ) -> !mo.tensor<[B, D, E], f32>
  %neg = mo.negative(%res) : !mo.tensor<[B, D, E], f32>
  mo.output %neg : !mo.tensor<[B, D, E], f32>
}

// Leading dims of extent 1 are skipped when locating the sliced dim.

// CHECK-LABEL: mo.graph @symbolicStartSkipLeadingOnes
// CHECK-NOT:     map.iter.elementwise
// CHECK:         mogg.slice(%arg0, %{{.*}}, %{{.*}}, %{{.*}}) : (!mo.tensor<[1, N], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[1, B], f32>
mo.graph @symbolicStartSkipLeadingOnes<N, A, B>(
    %input: !mo.tensor<[1, N], f32>,
    %sizes: !mo.tensor<[A, B], si64>
) -> !mo.tensor<[1, B], f32> {
  %start_shape = mosh.param.to_value: !mosh.ape = <[0, A]>
  %start = mo.shape.to_tensor(%start_shape) -> !mo.tensor<[2], si64>
  %stop_shape = mosh.param.to_value: !mosh.ape = <[1, add(A, B)]>
  %stop = mo.shape.to_tensor(%stop_shape) -> !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[1, N], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[1, B], f32>
  %neg = mo.negative(%res) : !mo.tensor<[1, B], f32>
  mo.output %neg : !mo.tensor<[1, B], f32>
}

// Cutting the inner dim leaves rows that aren't contiguous in the input.

// CHECK-LABEL: mo.graph @symbolicInnerDimNotRaised
// CHECK-NOT:     mogg.slice
// CHECK:         map.iter.elementwise<[N, B]>
mo.graph @symbolicInnerDimNotRaised<N, C, A, B>(
    %input: !mo.tensor<[N, C], f32>,
    %sizes: !mo.tensor<[A, B], si64>
) -> !mo.tensor<[N, B], f32> {
  %start_shape = mosh.param.to_value: !mosh.ape = <[0, A]>
  %start = mo.shape.to_tensor(%start_shape) -> !mo.tensor<[2], si64>
  %stop_shape = mosh.param.to_value: !mosh.ape = <[9223372036854775807, add(A, B)]>
  %stop = mo.shape.to_tensor(%stop_shape) -> !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[N, C], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[N, B], f32>
  mo.output %res : !mo.tensor<[N, B], f32>
}

// A start computed at runtime has no parameter to read it from.

// CHECK-LABEL: mo.graph @runtimeStartNotRaised
// CHECK-NOT:     mogg.slice
// CHECK:         map.iter.elementwise<[B, C]>
mo.graph @runtimeStartNotRaised<N, C, A, B>(
    %input: !mo.tensor<[N, C], f32>,
    %start: !mo.tensor<[2], si64>,
    %sizes: !mo.tensor<[A, B], si64>
) -> !mo.tensor<[B, C], f32> {
  %stop_shape = mosh.param.to_value: !mosh.ape = <[add(A, B), 9223372036854775807]>
  %stop = mo.shape.to_tensor(%stop_shape) -> !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[N, C], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[B, C], f32>
  mo.output %res : !mo.tensor<[B, C], f32>
}

// Constant bounds on symbolic shapes raise too.

// CHECK-LABEL: mo.graph @constantBoundsSymbolicShape
// CHECK-NOT:     map.iter.elementwise
// CHECK:         mogg.slice(%arg0, %{{.*}}, %{{.*}}, %{{.*}}) : (!mo.tensor<[N, C], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[2, C], f32>
mo.graph @constantBoundsSymbolicShape<N, C>(
    %input: !mo.tensor<[N, C], f32>
) -> !mo.tensor<[2, C], f32> {
  %start = mo.constant <#M.dense_array<0, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<2, 9223372036854775807> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[N, C], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[2, C], f32>
  %neg = mo.negative(%res) : !mo.tensor<[2, C], f32>
  mo.output %neg : !mo.tensor<[2, C], f32>
}

// A stop past the end of the cut dim reads to its end.

// CHECK-LABEL: mo.graph @symbolicStartToEnd
// CHECK-NOT:     map.iter.elementwise
// CHECK:         mogg.slice(%arg0, %{{.*}}, %{{.*}}, %{{.*}}) : (!mo.tensor<[N, C], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[B, C], f32>
mo.graph @symbolicStartToEnd<N, C, A, B>(
    %input: !mo.tensor<[N, C], f32>,
    %sizes: !mo.tensor<[A, B], si64>
) -> !mo.tensor<[B, C], f32> {
  %start_shape = mosh.param.to_value: !mosh.ape = <[A, 0]>
  %start = mo.shape.to_tensor(%start_shape) -> !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<9223372036854775807, 9223372036854775807> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[N, C], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[B, C], f32>
  %neg = mo.negative(%res) : !mo.tensor<[B, C], f32>
  mo.output %neg : !mo.tensor<[B, C], f32>
}

// A later dim cut short leaves rows that aren't contiguous in the input.

// CHECK-LABEL: mo.graph @laterDimCutShortNotRaised
// CHECK-NOT:     mogg.slice
// CHECK:         map.iter.elementwise<[B, D]>
mo.graph @laterDimCutShortNotRaised<N, C, A, B, D>(
    %input: !mo.tensor<[N, C], f32>,
    %sizes: !mo.tensor<[A, B, D], si64>
) -> !mo.tensor<[B, D], f32> {
  %start_shape = mosh.param.to_value: !mosh.ape = <[A, 0]>
  %start = mo.shape.to_tensor(%start_shape) -> !mo.tensor<[2], si64>
  %stop_shape = mosh.param.to_value: !mosh.ape = <[add(A, B), D]>
  %stop = mo.shape.to_tensor(%stop_shape) -> !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[N, C], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[B, D], f32>
  mo.output %res : !mo.tensor<[B, D], f32>
}

// x[-1:] on a symbolic first dim raises too: the kernel reads the start at
// runtime and counts it back from N's end, even when N is 1.

// CHECK-LABEL: mo.graph @negativeStartSymbolicDim
// CHECK-NOT:     map.iter.elementwise
// CHECK:         mogg.slice(%arg0, %{{.*}}, %{{.*}}, %{{.*}}) : (!mo.tensor<[N, C], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[1, C], f32>
mo.graph @negativeStartSymbolicDim<N, C>(
    %input: !mo.tensor<[N, C], f32>
) -> !mo.tensor<[1, C], f32> {
  %start = mo.constant <#M.dense_array<-1, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<9223372036854775807, 9223372036854775807> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[N, C], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[1, C], f32>
  %neg = mo.negative(%res) : !mo.tensor<[1, C], f32>
  mo.output %neg : !mo.tensor<[1, C], f32>
}

// So does a reversed whole dim on symbolic shapes.

// CHECK-LABEL: mo.graph @symbolicReversedWholeDimNotRaised
// CHECK-NOT:     mogg.slice
// CHECK:         map.iter.elementwise<[2, C]>
mo.graph @symbolicReversedWholeDimNotRaised<N, C>(
    %input: !mo.tensor<[N, C], f32>
) -> !mo.tensor<[2, C], f32> {
  %start = mo.constant <#M.dense_array<0, -1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<2, -9223372036854775807> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, -1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[N, C], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[2, C], f32>
  %neg = mo.negative(%res) : !mo.tensor<[2, C], f32>
  mo.output %neg : !mo.tensor<[2, C], f32>
}
