// RUN: mo-opt -split-input-file --mo-symbolic-optimize %s | FileCheck %s

// CHECK-LABEL:  mo.graph @usual_case
// CHECK-NEXT:    %[[SIZES:.*]] = mo.constant <#M.dense_array<2, 2> : !M.array<2xsi64>> : !mo.tensor<[2], si64>
// CHECK-NEXT:    %[[SPLIT:.*]]:2 = mo.split(%{{.*}}, %[[SIZES]]) [axis = 1] : (!mo.tensor<[2, 4], f32>, !mo.tensor<[2], si64>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>)
// CHECK-NEXT:    mo.output %[[SPLIT]]#0, %[[SPLIT]]#1 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
// CHECK-NEXT:  }

mo.graph @usual_case(%in: !mo.tensor<[2, 4], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %2 = mo.static.slice[starts = [0, 0], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  %3 = mo.static.slice[starts = [0, 2], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  mo.output %2, %3 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}

// Negative bounds count back from the end of the axis, so these two slices are
// the same partition as @usual_case and must keep that order: the slice
// starting at 0 is result #0. Ordering on the raw start constant would put the
// -2 slice first and swap the results (GEX-4199).

// CHECK-LABEL:  mo.graph @negative_bounds
// CHECK-NEXT:    %[[SIZES:.*]] = mo.constant <#M.dense_array<2, 2> : !M.array<2xsi64>> : !mo.tensor<[2], si64>
// CHECK-NEXT:    %[[SPLIT:.*]]:2 = mo.split(%{{.*}}, %[[SIZES]]) [axis = 1] : (!mo.tensor<[2, 4], f32>, !mo.tensor<[2], si64>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>)
// CHECK-NEXT:    mo.output %[[SPLIT]]#0, %[[SPLIT]]#1 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>

mo.graph @negative_bounds(%in: !mo.tensor<[2, 4], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %2 = mo.static.slice[starts = [0, 0], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  %3 = mo.static.slice[starts = [0, -2], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  mo.output %2, %3 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}

// CHECK-LABEL:  mo.graph @no_conversion_dynamic_start
// CHECK:          mo.slice
// CHECK:          mo.static.slice

mo.graph @no_conversion_dynamic_start(%in: !mo.tensor<[2, 4], f32>, %start1: !mo.tensor<[2], si64>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %stop1 = mo.constant <#M.dense_array<2, 2> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %2 = mo.slice(%in, %start1, %stop1, %step) : (!mo.tensor<[2, 4], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[2, 2], f32>
  %3 = mo.static.slice[starts = [0, 2], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  mo.output %2, %3 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}

// CHECK-LABEL:  mo.graph @no_conversion_multidimensional_slice
// CHECK:          mo.static.slice
// CHECK:          mo.static.slice
// CHECK:          mo.static.slice
// CHECK:          mo.static.slice

mo.graph @no_conversion_multidimensional_slice(%in: !mo.tensor<[2, 4], f32>) -> (!mo.tensor<[1, 2], f32>, !mo.tensor<[1, 2], f32>, !mo.tensor<[1, 2], f32>, !mo.tensor<[1, 2], f32>) {
  %2 = mo.static.slice[starts = [0, 0], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[1, 2], f32>
  %3 = mo.static.slice[starts = [0, 2], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[1, 2], f32>
  %4 = mo.static.slice[starts = [1, 0], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[1, 2], f32>
  %5 = mo.static.slice[starts = [1, 2], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[1, 2], f32>
  mo.output %2, %3, %4, %5 : !mo.tensor<[1, 2], f32>, !mo.tensor<[1, 2], f32>, !mo.tensor<[1, 2], f32>, !mo.tensor<[1, 2], f32>
}

// CHECK-LABEL:  mo.graph @no_conversion_overlap
// CHECK:          mo.static.slice
// CHECK:          mo.static.slice

mo.graph @no_conversion_overlap(%in: !mo.tensor<[2, 4], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %2 = mo.static.slice[starts = [0, 2], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  %3 = mo.static.slice[starts = [0, 2], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  mo.output %2, %3 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}

// CHECK-LABEL:  mo.graph @no_conversion_partial_coverage
// CHECK:          mo.static.slice
// CHECK:          mo.static.slice

mo.graph @no_conversion_partial_coverage(%in: !mo.tensor<[2, 4], f32>) -> (!mo.tensor<[2, 1], f32>, !mo.tensor<[2, 2], f32>) {
  %2 = mo.static.slice[starts = [0, 0], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 1], f32>
  %3 = mo.static.slice[starts = [0, 1], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  mo.output %2, %3 : !mo.tensor<[2, 1], f32>, !mo.tensor<[2, 2], f32>
}

// An out-of-bound start is clamped onto the axis, so both of these slices
// start at 0 and overlap rather than tile it.

// CHECK-LABEL:  mo.graph @no_conversion_clamped_starts_overlap
// CHECK-NOT:      mo.split
// CHECK:          mo.static.slice
// CHECK:          mo.static.slice

mo.graph @no_conversion_clamped_starts_overlap(%in: !mo.tensor<[2, 4], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %2 = mo.static.slice[starts = [0, -100], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  %3 = mo.static.slice[starts = [0, 0], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  mo.output %2, %3 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}

// A start of -100 on a 4-wide axis clamps to 0, the same leading chunk a start
// of 0 would name, so it pairs with the slice starting at 2 to tile the axis.

// CHECK-LABEL:  mo.graph @clamped_negative_start_folds
// CHECK-NEXT:    %[[SIZES:.*]] = mo.constant <#M.dense_array<2, 2> : !M.array<2xsi64>> : !mo.tensor<[2], si64>
// CHECK-NEXT:    %[[SPLIT:.*]]:2 = mo.split(%{{.*}}, %[[SIZES]]) [axis = 1] : (!mo.tensor<[2, 4], f32>, !mo.tensor<[2], si64>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>)
// CHECK-NEXT:    mo.output %[[SPLIT]]#0, %[[SPLIT]]#1 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>

mo.graph @clamped_negative_start_folds(%in: !mo.tensor<[2, 4], f32>) -> (!mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>) {
  %2 = mo.static.slice[starts = [0, -100], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  %3 = mo.static.slice[starts = [0, 2], steps = [1, 1]](%in) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2], f32>
  mo.output %2, %3 : !mo.tensor<[2, 2], f32>, !mo.tensor<[2, 2], f32>
}

// Test that split sizes constant is created on host even with device tensor input
mo.graph @slice_to_split_host_constant(%input: !mo.tensor<[2, 6], si32, dev:0>) -> (!mo.tensor<[2, 1], si32, dev:0>, !mo.tensor<[2, 2], si32, dev:0>, !mo.tensor<[2, 3], si32, dev:0>) {
  %out1 = mo.static.slice[starts = [0, 0], steps = [1, 1]](%input) : !mo.tensor<[2, 6], si32, dev:0> -> !mo.tensor<[2, 1], si32, dev:0>
  %out2 = mo.static.slice[starts = [0, 1], steps = [1, 1]](%input) : !mo.tensor<[2, 6], si32, dev:0> -> !mo.tensor<[2, 2], si32, dev:0>
  %out3 = mo.static.slice[starts = [0, 3], steps = [1, 1]](%input) : !mo.tensor<[2, 6], si32, dev:0> -> !mo.tensor<[2, 3], si32, dev:0>
  mo.output %out1, %out2, %out3 : !mo.tensor<[2, 1], si32, dev:0>, !mo.tensor<[2, 2], si32, dev:0>, !mo.tensor<[2, 3], si32, dev:0>
}

// CHECK-LABEL: mo.graph @slice_to_split_host_constant
// CHECK-SAME: (%[[INPUT:.*]]: !mo.tensor<[2, 6], si32, dev:0>
// CHECK: %[[SPLIT_SIZES:.*]] = mo.constant <#M.dense_array<1, 2, 3> : !M.array<3xsi64>> : !mo.tensor<[3], si64>
// CHECK: mo.split(%[[INPUT]], %[[SPLIT_SIZES]]) [axis = 1]
