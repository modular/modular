// Tests for SliceToSplitPattern in PatternFusion, which combines adjacent
// static slices into a split (the RoPE rotate-half case).
//
// The split results are routed to mo.output so the SplitToSlicePattern run at
// the end of mo-pattern-fusion leaves the split in place ("Split used in
// output"), making the fold observable.

// RUN: mo-opt %s --mo-pattern-fusion -split-input-file | FileCheck %s

// Unit step on the sliced axis: two adjacent slices that together cover axis 1
// are combined into a split. Each split size is taken from the statically known
// slice result extent (2 and 2).

// CHECK-LABEL: mo.graph @slice_to_split
// CHECK:       %[[SIZES:.*]] = mo.constant <#M.dense_array<2, 2>
// CHECK:       %[[SPLIT:.*]]:2 = mo.split(%arg0, %[[SIZES]]) [axis = 1]
// CHECK:       mo.output %[[SPLIT]]#0, %[[SPLIT]]#1

mo.graph @slice_to_split(%arg0: !mo.tensor<[2, 4], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %slice0 = mo.static.slice[starts = [0, 0], steps = [1, 1]](%arg0) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  %slice1 = mo.static.slice[starts = [0, 2], steps = [1, 1]](%arg0) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  mo.output %slice0, %slice1 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}

// -----

// No conversion: non-unit step on the sliced axis. The split sizes come from
// the result extents, which is only valid for unit step, so the pattern bails
// and the slices remain.

// CHECK-LABEL: mo.graph @no_conversion_step_not_one
// CHECK-NOT:   mo.split
// CHECK:       mo.static.slice
// CHECK:       mo.static.slice

mo.graph @no_conversion_step_not_one(%arg0: !mo.tensor<[2, 4], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %slice0 = mo.static.slice[starts = [0, 0], steps = [1, 2]](%arg0) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  %slice1 = mo.static.slice[starts = [0, 1], steps = [1, 2]](%arg0) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  mo.output %slice0, %slice1 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}

// -----

// A negative start counts back from the end of the axis, so the slice starting
// at -2 is the trailing chunk and has to become split result #1. Ordering on
// the raw constant would sort it ahead of the slice starting at 0 and swap the
// two results, which reads back as the input rotated by 2 (GEX-4199).

// CHECK-LABEL: mo.graph @slice_to_split_negative_start
// CHECK:       %[[SIZES:.*]] = mo.constant <#M.dense_array<2, 2>
// CHECK:       %[[SPLIT:.*]]:2 = mo.split(%arg0, %[[SIZES]]) [axis = 1]
// CHECK:       mo.output %[[SPLIT]]#0, %[[SPLIT]]#1

mo.graph @slice_to_split_negative_start(%arg0: !mo.tensor<[2, 4], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %slice0 = mo.static.slice[starts = [0, 0], steps = [1, 1]](%arg0) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  %slice1 = mo.static.slice[starts = [0, -2], steps = [1, 1]](%arg0) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  mo.output %slice0, %slice1 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}

// -----

// No conversion: the extents sum to the axis width, but the second slice starts
// past the end of the axis, so the two do not tile it.

// CHECK-LABEL: mo.graph @no_conversion_start_outside_axis
// CHECK-NOT:   mo.split
// CHECK:       mo.static.slice
// CHECK:       mo.static.slice

mo.graph @no_conversion_start_outside_axis(%arg0: !mo.tensor<[2, 4], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %slice0 = mo.static.slice[starts = [0, 0], steps = [1, 1]](%arg0) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  %slice1 = mo.static.slice[starts = [0, 8], steps = [1, 1]](%arg0) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  mo.output %slice0, %slice1 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}

// -----

// No conversion: an out-of-bound start is clamped onto the axis, so both of
// these start at 0 and the two slices overlap rather than tile.

// CHECK-LABEL: mo.graph @no_conversion_clamped_starts_overlap
// CHECK-NOT:   mo.split
// CHECK:       mo.static.slice
// CHECK:       mo.static.slice

mo.graph @no_conversion_clamped_starts_overlap(%arg0: !mo.tensor<[2, 4], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %slice0 = mo.static.slice[starts = [0, -100], steps = [1, 1]](%arg0) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  %slice1 = mo.static.slice[starts = [0, 0], steps = [1, 1]](%arg0) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  mo.output %slice0, %slice1 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}

// -----

// A start of -100 on a 4-wide axis clamps to 0, the same leading chunk a start
// of 0 would name, so it pairs with the slice starting at 2 to tile the axis.

// CHECK-LABEL: mo.graph @clamped_negative_start_folds
// CHECK:       %[[SIZES:.*]] = mo.constant <#M.dense_array<2, 2>
// CHECK:       %[[SPLIT:.*]]:2 = mo.split(%arg0, %[[SIZES]]) [axis = 1]
// CHECK:       mo.output %[[SPLIT]]#0, %[[SPLIT]]#1

mo.graph @clamped_negative_start_folds(%arg0: !mo.tensor<[2, 4], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %slice0 = mo.static.slice[starts = [0, -100], steps = [1, 1]](%arg0) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  %slice1 = mo.static.slice[starts = [0, 2], steps = [1, 1]](%arg0) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  mo.output %slice0, %slice1 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}
