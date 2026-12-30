// RUN: mo-opt %s --mogg-import-packages --mo-to-map --map-raise-back-contiguous-views | FileCheck %s

// RaiseBackContiguousViews raises an unfused, contiguous slice back to
// mogg.slice when every reader is a kernel, which then reads it in place, and
// an unfused reshape back to mo.static.reshape (unconditionally -- MOGGToMGP
// always turns it into a non-copying primitive). A slice that isn't
// contiguous, one read by anything but kernels, or a view kind out of scope
// (broadcast/transpose), is left as a map.iter.elementwise for the ordinary MAP
// pipeline to handle.

// Only the leading dim is sliced; the trailing dim keeps its full extent --
// the common case of "the sliced dim is the first non-1 input dim".

// CHECK-LABEL: mo.graph @contiguousSliceLeadingDim
// CHECK-NOT:     map.iter.elementwise
// CHECK:         [[STARTS:%.*]] = mo.constant <#M.dense_array<1, 0>
// CHECK:         [[STOPS:%.*]] = mo.constant <#M.dense_array<4, 64>
// CHECK:         [[STEPS:%.*]] = mo.constant <#M.dense_array<1, 1>
// CHECK:         mogg.slice(%arg0, [[STARTS]], [[STOPS]], [[STEPS]]) : (!mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[3, 64], f32>
mo.graph @contiguousSliceLeadingDim(%input: !mo.tensor<[10, 64], f32>) -> !mo.tensor<[3, 64], f32> {
  %start = mo.constant <#M.dense_array<1, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<4, 64> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[3, 64], f32>
  %neg = mo.negative(%res) : !mo.tensor<[3, 64], f32>
  mo.output %neg : !mo.tensor<[3, 64], f32>
}

// Leading size-1 dims are skipped when locating "the" sliced dimension: here
// dim 0 has size 1 and is untouched, dim 1 is the one actually sliced.

// CHECK-LABEL: mo.graph @contiguousSliceSkipLeadingOnes
// CHECK-NOT:     map.iter.elementwise
// CHECK:         mogg.slice(%arg0, %{{.*}}, %{{.*}}, %{{.*}}) : (!mo.tensor<[1, 10, 64], f32>, !mo.tensor<[3], si64>, !mo.tensor<[3], si64>, !mo.tensor<[3], si64>) -> !mo.tensor<[1, 3, 64], f32>
mo.graph @contiguousSliceSkipLeadingOnes(%input: !mo.tensor<[1, 10, 64], f32>) -> !mo.tensor<[1, 3, 64], f32> {
  %start = mo.constant <#M.dense_array<0, 1, 0> : tensor<3xsi64>> : !mo.tensor<[3], si64>
  %stop = mo.constant <#M.dense_array<1, 4, 64> : tensor<3xsi64>> : !mo.tensor<[3], si64>
  %step = mo.constant <#M.dense_array<1, 1, 1> : tensor<3xsi64>> : !mo.tensor<[3], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[1, 10, 64], f32>, !mo.tensor<[3], si64>, !mo.tensor<[3], si64>, !mo.tensor<[3], si64>
  ) -> !mo.tensor<[1, 3, 64], f32>
  %neg = mo.negative(%res) : !mo.tensor<[1, 3, 64], f32>
  mo.output %neg : !mo.tensor<[1, 3, 64], f32>
}

// Both dims change (not contiguous along a single dim): left as a
// map.iter.elementwise for the general MAPToMOGG zero-copy strided-view path.

// CHECK-LABEL: mo.graph @nonContiguousMultiDimSlice
// CHECK-NOT:     mogg.slice
// CHECK:         map.iter.elementwise<[3, 32]>
// CHECK:         map.index.slice<#map.index.slice.spec<[10, 64] -> [3, 32], starts = [1, 32], stops = [4, 64], steps = [1, 1]>>
mo.graph @nonContiguousMultiDimSlice(%input: !mo.tensor<[10, 64], f32>) -> !mo.tensor<[3, 32], f32> {
  %start = mo.constant <#M.dense_array<1, 32> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<4, 64> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[3, 32], f32>
  mo.output %res : !mo.tensor<[3, 32], f32>
}

// The sliced dim's start isn't a compile-time constant, so there is no scalar
// start for mogg.slice: left as a map.iter.elementwise.

// CHECK-LABEL: mo.graph @nonContiguousDynamicBounds
// CHECK-NOT:     mogg.slice
// CHECK:         map.iter.elementwise<[3, 64]>
// CHECK:         map.index.slice<#map.index.slice.spec<[10, 64] -> [3, 64], starts = [?, ?], stops = [?, ?], steps = [?, ?]>>
mo.graph @nonContiguousDynamicBounds(
    %input: !mo.tensor<[10, 64], f32>,
    %start: !mo.tensor<[2], si64>,
    %stop: !mo.tensor<[2], si64>,
    %step: !mo.tensor<[2], si64>)
    -> !mo.tensor<[3, 64], f32> {
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[3, 64], f32>
  mo.output %res : !mo.tensor<[3, 64], f32>
}

// A reshape is always raised back, unconditionally -- no contiguity check.

// CHECK-LABEL: mo.graph @reshapeAlwaysRaised
// CHECK-NOT:     map.iter.elementwise
// CHECK:         mo.static.reshape(%arg0) : !mo.tensor<[4, 6], f32> -> !mo.tensor<[24], f32>
mo.graph @reshapeAlwaysRaised(%input: !mo.tensor<[4, 6], f32>) -> !mo.tensor<[24], f32> {
  %res = mo.static.reshape(%input) : !mo.tensor<[4, 6], f32> -> !mo.tensor<[24], f32>
  mo.output %res : !mo.tensor<[24], f32>
}

// A contiguous slice inside an `mo.if` branch still raises: the pass walks
// rather than iterates the graph's direct ops, so a view kernel nested in
// control flow isn't missed.

// CHECK-LABEL: mo.graph @contiguousSliceInsideIf
// CHECK:         mo.if
// CHECK-NOT:     map.iter.elementwise
// CHECK:         mogg.slice(%arg0, %{{.*}}, %{{.*}}, %{{.*}}) : (!mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[3, 64], f32>
// CHECK:         } else {
mo.graph @contiguousSliceInsideIf(
    %input: !mo.tensor<[10, 64], f32>,
    %cond: !mo.tensor<[], bool>
) -> !mo.tensor<[3, 64], f32> {
  %start = mo.constant <#M.dense_array<1, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<4, 64> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.if (%cond : !mo.tensor<[], bool>) -> !mo.tensor<[3, 64], f32> {
    %sliced = mo.slice(%input, %start, %stop, %step) : (
      !mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
    ) -> !mo.tensor<[3, 64], f32>
    %neg = mo.negative(%sliced) : !mo.tensor<[3, 64], f32>
    mo.yield %neg : !mo.tensor<[3, 64], f32>
  } else {
    %sliced = mo.slice(%input, %start, %stop, %step) : (
      !mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
    ) -> !mo.tensor<[3, 64], f32>
    mo.yield %sliced : !mo.tensor<[3, 64], f32>
  }
  mo.output %res : !mo.tensor<[3, 64], f32>
}

// A slice that the graph outputs stays a kernel: a view at its offset can't
// keep the buffer's alignment, so it is copied to a buffer of its own.

// CHECK-LABEL: mo.graph @sliceToOutputNotRaised
// CHECK-NOT:     mogg.slice
// CHECK:         map.iter.elementwise<[3, 64]>
// CHECK:         map.index.slice
mo.graph @sliceToOutputNotRaised(%input: !mo.tensor<[10, 64], f32>) -> !mo.tensor<[3, 64], f32> {
  %start = mo.constant <#M.dense_array<1, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<4, 64> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[3, 64], f32>
  mo.output %res : !mo.tensor<[3, 64], f32>
}

// So does a slice that a kernel and the graph output both read.

// CHECK-LABEL: mo.graph @sliceToKernelAndOutputNotRaised
// CHECK-NOT:     mogg.slice
// CHECK:         [[SLICE:%.*]] = map.iter.elementwise<[3, 64]>
// CHECK:         map.index.slice
// CHECK:         [[NEG:%.*]] = map.iter.elementwise<[3, 64]>
// CHECK-NEXT:    inputs ([[SLICE]]
// CHECK:         mo.output [[NEG]], [[SLICE]]
mo.graph @sliceToKernelAndOutputNotRaised(%input: !mo.tensor<[10, 64], f32>) -> (!mo.tensor<[3, 64], f32>, !mo.tensor<[3, 64], f32>) {
  %start = mo.constant <#M.dense_array<1, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<4, 64> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[3, 64], f32>
  %neg = mo.negative(%res) : !mo.tensor<[3, 64], f32>
  mo.output %neg, %res : !mo.tensor<[3, 64], f32>, !mo.tensor<[3, 64], f32>
}

// A slice read by a reshape that raises to a view stays a kernel: the reshape
// isn't a kernel, so it couldn't read the slice in place.

// CHECK-LABEL: mo.graph @sliceUnderRaisedReshapeNotRaised
// CHECK-NOT:     mogg.slice
// CHECK:         [[SLICE:%.*]] = map.iter.elementwise<[3, 64]>
// CHECK:         mo.static.reshape([[SLICE]])
mo.graph @sliceUnderRaisedReshapeNotRaised(%input: !mo.tensor<[10, 64], f32>) -> !mo.tensor<[192], f32> {
  %start = mo.constant <#M.dense_array<1, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<4, 64> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[3, 64], f32>
  %flat = mo.static.reshape(%res) : !mo.tensor<[3, 64], f32> -> !mo.tensor<[192], f32>
  mo.output %flat : !mo.tensor<[192], f32>
}

// A reversed whole dim isn't contiguous: the view keeps every dim but the cut
// one in order, so the slice stays a kernel.

// CHECK-LABEL: mo.graph @reversedWholeDimNotRaised
// CHECK-NOT:     mogg.slice
// CHECK:         map.iter.elementwise<[3, 64]>
// CHECK:         map.index.slice
mo.graph @reversedWholeDimNotRaised(%input: !mo.tensor<[10, 64], f32>) -> !mo.tensor<[3, 64], f32> {
  %start = mo.constant <#M.dense_array<1, -1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<4, -9223372036854775807> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, -1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[3, 64], f32>
  %neg = mo.negative(%res) : !mo.tensor<[3, 64], f32>
  mo.output %neg : !mo.tensor<[3, 64], f32>
}

// Broadcast is out of scope (matches the legacy raise-back's own scope):
// left as a map.iter.elementwise even though it is unfused.

// CHECK-LABEL: mo.graph @broadcastNotRaised
// CHECK:         map.iter.elementwise<[8, 64]>
// CHECK:         map.index.broadcast<#map.index.broadcast.spec<[1, 64] -> [8, 64]>>
mo.graph @broadcastNotRaised(%input: !mo.tensor<[1, 64], f32>) -> !mo.tensor<[8, 64], f32> {
  %res = mo.static.broadcast_to(%input) : !mo.tensor<[1, 64], f32> -> !mo.tensor<[8, 64], f32>
  mo.output %res : !mo.tensor<[8, 64], f32>
}

// A mo.static.slice has no bounds tensors, so the mogg.slice it raises to
// reads constants built from its starts, its steps and the shapes: the cut
// dim stops at its start plus its extent, and a dim read whole at the maximum.

// CHECK-LABEL: mo.graph @staticContiguousSlice
// CHECK-NOT:     map.iter.elementwise
// CHECK-DAG:     [[SSTARTS:%.*]] = mo.constant <#M.dense_array<1, 0>
// CHECK-DAG:     [[SSTOPS:%.*]] = mo.constant <#M.dense_array<4, 9223372036854775807>
// CHECK-DAG:     [[SSTEPS:%.*]] = mo.constant <#M.dense_array<1, 1>
// CHECK:         mogg.slice(%arg0, [[SSTARTS]], [[SSTOPS]], [[SSTEPS]]) : (!mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[3, 64], f32>
mo.graph @staticContiguousSlice(%input: !mo.tensor<[10, 64], f32>) -> !mo.tensor<[3, 64], f32> {
  %res = mo.static.slice[starts = [1, 0], steps = [1, 1]](%input)
    : !mo.tensor<[10, 64], f32> -> !mo.tensor<[3, 64], f32>
  %neg = mo.negative(%res) : !mo.tensor<[3, 64], f32>
  mo.output %neg : !mo.tensor<[3, 64], f32>
}

// With a symbolic extent the stop is read at runtime, from the start and the
// extent.

// CHECK-LABEL: mo.graph @staticContiguousSliceSymbolicExtent
// CHECK-NOT:     map.iter.elementwise
// CHECK:         mogg.slice(%arg0, %{{.*}}, %{{.*}}, %{{.*}}) : (!mo.tensor<[B, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[D, 64], f32>
mo.graph @staticContiguousSliceSymbolicExtent<B, D>(%input: !mo.tensor<[B, 64], f32>) -> !mo.tensor<[D, 64], f32> {
  %res = mo.static.slice[starts = [1, 0], steps = [1, 1]](%input)
    : !mo.tensor<[B, 64], f32> -> !mo.tensor<[D, 64], f32>
  %neg = mo.negative(%res) : !mo.tensor<[D, 64], f32>
  mo.output %neg : !mo.tensor<[D, 64], f32>
}

// A mo.static.slice that cuts two dims isn't contiguous, so it stays a
// map.iter.elementwise.

// CHECK-LABEL: mo.graph @staticNonContiguousSlice
// CHECK-NOT:     mogg.slice
// CHECK:         map.iter.elementwise<[3, 32]>
// CHECK:         map.index.static.slice<#map.index.slice.spec<[10, 64] -> [3, 32], starts = [1, 32], stops = [4, 64], steps = [1, 1]>>
mo.graph @staticNonContiguousSlice(%input: !mo.tensor<[10, 64], f32>) -> !mo.tensor<[3, 32], f32> {
  %res = mo.static.slice[starts = [1, 32], steps = [1, 1]](%input)
    : !mo.tensor<[10, 64], f32> -> !mo.tensor<[3, 32], f32>
  %neg = mo.negative(%res) : !mo.tensor<[3, 32], f32>
  mo.output %neg : !mo.tensor<[3, 32], f32>
}

// A negative start with a static extent that runs to the end of a symbolic
// dim has no stop to write, so the dim stops at the maximum.

// CHECK-LABEL: mo.graph @staticSliceNegativeStartToEnd
// CHECK-NOT:     map.iter.elementwise
// CHECK-DAG:     [[STARTS:%.*]] = mo.constant <#M.dense_array<-3, 0>
// CHECK-DAG:     [[STOPS:%.*]] = mo.constant <#M.dense_array<9223372036854775807, 9223372036854775807>
// CHECK-DAG:     [[STEPS:%.*]] = mo.constant <#M.dense_array<1, 1>
// CHECK:         mogg.slice(%arg0, [[STARTS]], [[STOPS]], [[STEPS]])
mo.graph @staticSliceNegativeStartToEnd<B>(%input: !mo.tensor<[B, 64], f32>) -> !mo.tensor<[3, 64], f32> {
  %res = mo.static.slice[starts = [-3, 0], steps = [1, 1]](%input)
    : !mo.tensor<[B, 64], f32> -> !mo.tensor<[3, 64], f32>
  %neg = mo.negative(%res) : !mo.tensor<[3, 64], f32>
  mo.output %neg : !mo.tensor<[3, 64], f32>
}

// One that stops before the end keeps a negative stop.

// CHECK-LABEL: mo.graph @staticSliceNegativeStartBeforeEnd
// CHECK-NOT:     map.iter.elementwise
// CHECK-DAG:     [[STARTS:%.*]] = mo.constant <#M.dense_array<-3, 0>
// CHECK-DAG:     [[STOPS:%.*]] = mo.constant <#M.dense_array<-1, 9223372036854775807>
// CHECK-DAG:     [[STEPS:%.*]] = mo.constant <#M.dense_array<1, 1>
// CHECK:         mogg.slice(%arg0, [[STARTS]], [[STOPS]], [[STEPS]])
mo.graph @staticSliceNegativeStartBeforeEnd<B>(%input: !mo.tensor<[B, 64], f32>) -> !mo.tensor<[2, 64], f32> {
  %res = mo.static.slice[starts = [-3, 0], steps = [1, 1]](%input)
    : !mo.tensor<[B, 64], f32> -> !mo.tensor<[2, 64], f32>
  %neg = mo.negative(%res) : !mo.tensor<[2, 64], f32>
  mo.output %neg : !mo.tensor<[2, 64], f32>
}

// With a negative start and a symbolic extent, the stop is the start counted
// from the end of the dim plus the extent.

// CHECK-LABEL: mo.graph @staticSliceNegativeStartSymbolicExtent
// CHECK-NOT:     map.iter.elementwise
// CHECK:         [[BOUNDS:%.*]] = mosh.param.to_value: !mosh.ape = <[add(B, D, -3), 9223372036854775807]>
// CHECK:         [[STOPS:%.*]] = mo.shape.to_tensor([[BOUNDS]])
// CHECK-DAG:     [[STARTS:%.*]] = mo.constant <#M.dense_array<-3, 0>
// CHECK-DAG:     [[STEPS:%.*]] = mo.constant <#M.dense_array<1, 1>
// CHECK:         mogg.slice(%arg0, [[STARTS]], [[STOPS]], [[STEPS]])
mo.graph @staticSliceNegativeStartSymbolicExtent<B, D>(%input: !mo.tensor<[B, 64], f32>) -> !mo.tensor<[D, 64], f32> {
  %res = mo.static.slice[starts = [-3, 0], steps = [1, 1]](%input)
    : !mo.tensor<[B, 64], f32> -> !mo.tensor<[D, 64], f32>
  %neg = mo.negative(%res) : !mo.tensor<[D, 64], f32>
  mo.output %neg : !mo.tensor<[D, 64], f32>
}

// A dim of extent 1 with a step other than 1 reads its one element, so its
// bounds are start 0, stop 1 and step 1.

// CHECK-LABEL: mo.graph @staticSliceSteppedUnitDim
// CHECK-NOT:     map.iter.elementwise
// CHECK-DAG:     [[STARTS:%.*]] = mo.constant <#M.dense_array<0, 1, 0>
// CHECK-DAG:     [[STOPS:%.*]] = mo.constant <#M.dense_array<1, 4, 9223372036854775807>
// CHECK-DAG:     [[STEPS:%.*]] = mo.constant <#M.dense_array<1, 1, 1>
// CHECK:         mogg.slice(%arg0, [[STARTS]], [[STOPS]], [[STEPS]])
mo.graph @staticSliceSteppedUnitDim(%input: !mo.tensor<[1, 10, 64], f32>) -> !mo.tensor<[1, 3, 64], f32> {
  %res = mo.static.slice[starts = [0, 1, 0], steps = [2, 1, 1]](%input)
    : !mo.tensor<[1, 10, 64], f32> -> !mo.tensor<[1, 3, 64], f32>
  %neg = mo.negative(%res) : !mo.tensor<[1, 3, 64], f32>
  mo.output %neg : !mo.tensor<[1, 3, 64], f32>
}
