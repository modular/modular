// RUN: mo-opt -split-input-file --mo-symbolic-optimize %s | FileCheck %s

// Basic case: reshape expands a batch dimension, slice is on the last axis.
//
// BEFORE: [6, 8] -> slice -> [6, 4] -> reshape -> [2, 3, 4]
// AFTER:  [6, 8] -> reshape -> [2, 3, 8] -> slice -> [2, 3, 4]

// CHECK-LABEL: mo.graph @swim_reshape_through_slice_basic
// CHECK:       %[[RESHAPE:.*]] = mo.static.reshape(%arg0) : !mo.tensor<[6, 8], f32> -> !mo.tensor<[2, 3, 8], f32>
// CHECK:       %[[SLICE:.*]] = mo.static.slice[starts = [0, 0, 0], steps = [1, 1, 1]](%[[RESHAPE]]) : !mo.tensor<[2, 3, 8], f32> -> !mo.tensor<[2, 3, 4], f32>
// CHECK:       mo.output %[[SLICE]]

mo.graph @swim_reshape_through_slice_basic(%arg0: !mo.tensor<[6, 8], f32>) -> !mo.tensor<[2, 3, 4], f32> {
  %slice = mo.static.slice[starts = [0, 0], steps = [1, 1]](%arg0) : !mo.tensor<[6, 8], f32> -> !mo.tensor<[6, 4], f32>
  %reshape = mo.static.reshape(%slice) : !mo.tensor<[6, 4], f32> -> !mo.tensor<[2, 3, 4], f32>
  mo.output %reshape : !mo.tensor<[2, 3, 4], f32>
}

// -----

// No conversion: slice result is used by more than one user.

// CHECK-LABEL: mo.graph @no_conversion_multiple_users
// CHECK:       mo.static.slice
// CHECK:       mo.static.reshape
// CHECK:       mo.static.reshape

mo.graph @no_conversion_multiple_users(%arg0: !mo.tensor<[6, 8], f32>) -> (!mo.tensor<[2, 3, 4], f32>, !mo.tensor<[2, 3, 4], f32>) {
  %slice = mo.static.slice[starts = [0, 0], steps = [1, 1]](%arg0) : !mo.tensor<[6, 8], f32> -> !mo.tensor<[6, 4], f32>
  %reshape0 = mo.static.reshape(%slice) : !mo.tensor<[6, 4], f32> -> !mo.tensor<[2, 3, 4], f32>
  %reshape1 = mo.static.reshape(%slice) : !mo.tensor<[6, 4], f32> -> !mo.tensor<[2, 3, 4], f32>
  mo.output %reshape0, %reshape1 : !mo.tensor<[2, 3, 4], f32>, !mo.tensor<[2, 3, 4], f32>
}

// -----

// No conversion: slice operates on two dimensions simultaneously.

// CHECK-LABEL: mo.graph @no_conversion_multidimensional_slice
// CHECK:       mo.static.slice
// CHECK:       mo.static.reshape

mo.graph @no_conversion_multidimensional_slice(%arg0: !mo.tensor<[6, 8], f32>) -> !mo.tensor<[3, 2, 2], f32> {
  %slice = mo.static.slice[starts = [0, 0], steps = [1, 1]](%arg0) : !mo.tensor<[6, 8], f32> -> !mo.tensor<[3, 4], f32>
  %reshape = mo.static.reshape(%slice) : !mo.tensor<[3, 4], f32> -> !mo.tensor<[3, 2, 2], f32>
  mo.output %reshape : !mo.tensor<[3, 2, 2], f32>
}

// -----

// No conversion: start is not a constant.

// CHECK-LABEL: mo.graph @no_conversion_dynamic_start
// CHECK:       mo.slice
// CHECK:       mo.static.reshape

mo.graph @no_conversion_dynamic_start(%arg0: !mo.tensor<[6, 8], f32>, %start: !mo.tensor<[2], si64>) -> !mo.tensor<[2, 3, 4], f32> {
  %stop = mo.constant <#M.dense_array<9223372036854775807, 4> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %slice = mo.slice(%arg0, %start, %stop, %step) : (!mo.tensor<[6, 8], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[6, 4], f32>
  %reshape = mo.static.reshape(%slice) : !mo.tensor<[6, 4], f32> -> !mo.tensor<[2, 3, 4], f32>
  mo.output %reshape : !mo.tensor<[2, 3, 4], f32>
}

// -----

// Slice on first dimension, reshape expands last dimension.
//
// BEFORE: [6, 4] -> slice -> [3, 4] -> reshape -> [3, 2, 2]
// AFTER:  [6, 4] -> reshape -> [6, 2, 2] -> slice -> [3, 2, 2]

// CHECK-LABEL: mo.graph @swim_reshape_through_slice_first_dim
// CHECK:       %[[RESHAPE:.*]] = mo.static.reshape(%arg0) : !mo.tensor<[6, 4], f32> -> !mo.tensor<[6, 2, 2], f32>
// CHECK:       %[[SLICE:.*]] = mo.static.slice[starts = [1, 0, 0], steps = [1, 1, 1]](%[[RESHAPE]]) : !mo.tensor<[6, 2, 2], f32> -> !mo.tensor<[3, 2, 2], f32>
// CHECK:       mo.output %[[SLICE]]

mo.graph @swim_reshape_through_slice_first_dim(%arg0: !mo.tensor<[6, 4], f32>) -> !mo.tensor<[3, 2, 2], f32> {
  %slice = mo.static.slice[starts = [1, 0], steps = [1, 1]](%arg0) : !mo.tensor<[6, 4], f32> -> !mo.tensor<[3, 4], f32>
  %reshape = mo.static.reshape(%slice) : !mo.tensor<[3, 4], f32> -> !mo.tensor<[3, 2, 2], f32>
  mo.output %reshape : !mo.tensor<[3, 2, 2], f32>
}

// -----

// Expansion case: the sliced dimension expands into multiple output dimensions
// in the reshape. The slice boundaries are aligned to the contraction factor.
//
// BEFORE: [2, 8] -> slice -> [2, 4] -> reshape -> [2, 2, 2]
// AFTER:  [2, 8] -> reshape -> [2, 4, 2] -> slice -> [2, 2, 2]

// CHECK-LABEL: mo.graph @swim_reshape_through_slice_expansion
// CHECK:       %[[RESHAPE:.*]] = mo.static.reshape(%arg0) : !mo.tensor<[2, 8], f32> -> !mo.tensor<[2, 4, 2], f32>
// CHECK:       %[[SLICE:.*]] = mo.static.slice[starts = [0, 0, 0], steps = [1, 1, 1]](%[[RESHAPE]]) : !mo.tensor<[2, 4, 2], f32> -> !mo.tensor<[2, 2, 2], f32>
// CHECK:       mo.output %[[SLICE]]

mo.graph @swim_reshape_through_slice_expansion(%arg0: !mo.tensor<[2, 8], f32>) -> !mo.tensor<[2, 2, 2], f32> {
  %slice = mo.static.slice[starts = [0, 0], steps = [1, 1]](%arg0) : !mo.tensor<[2, 8], f32> -> !mo.tensor<[2, 4], f32>
  %reshape = mo.static.reshape(%slice) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2, 2], f32>
  mo.output %reshape : !mo.tensor<[2, 2, 2], f32>
}

// -----

// No conversion: expansion case with step != 1.

// CHECK-LABEL: mo.graph @no_conversion_expansion_step_not_one
// CHECK:       mo.static.slice
// CHECK:       mo.static.reshape

mo.graph @no_conversion_expansion_step_not_one(%arg0: !mo.tensor<[2, 8], f32>) -> !mo.tensor<[2, 2, 2], f32> {
  %slice = mo.static.slice[starts = [0, 0], steps = [1, 2]](%arg0) : !mo.tensor<[2, 8], f32> -> !mo.tensor<[2, 4], f32>
  %reshape = mo.static.reshape(%slice) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2, 2], f32>
  mo.output %reshape : !mo.tensor<[2, 2, 2], f32>
}

// -----

// No conversion: expansion case with unaligned start.

// CHECK-LABEL: mo.graph @no_conversion_expansion_unaligned_start
// CHECK:       mo.static.slice
// CHECK:       mo.static.reshape

mo.graph @no_conversion_expansion_unaligned_start(%arg0: !mo.tensor<[2, 8], f32>) -> !mo.tensor<[2, 2, 2], f32> {
  %slice = mo.static.slice[starts = [0, 1], steps = [1, 1]](%arg0) : !mo.tensor<[2, 8], f32> -> !mo.tensor<[2, 4], f32>
  %reshape = mo.static.reshape(%slice) : !mo.tensor<[2, 4], f32> -> !mo.tensor<[2, 2, 2], f32>
  mo.output %reshape : !mo.tensor<[2, 2, 2], f32>
}

// -----

// No conversion: slice reduces the leading axis to size 1 and the reshape
// squeezes that axis away. The rebuild logic uses an inconsistent axis
// mapping in this case, so the pattern must bail.

// CHECK-LABEL: mo.graph @no_conversion_slice_to_unit_dim_then_squeeze
// CHECK:       mo.static.slice
// CHECK:       mo.static.reshape

mo.graph @no_conversion_slice_to_unit_dim_then_squeeze(%arg0: !mo.tensor<[2, 3], si32>) -> !mo.tensor<[3], si32> {
  %slice = mo.static.slice[starts = [0, 0], steps = [1, 1]](%arg0) : !mo.tensor<[2, 3], si32> -> !mo.tensor<[1, 3], si32>
  %reshape = mo.static.reshape(%slice) : !mo.tensor<[1, 3], si32> -> !mo.tensor<[3], si32>
  mo.output %reshape : !mo.tensor<[3], si32>
}

// -----

// A non-unit step on the sliced axis swims too when that axis maps to a single
// axis after the reshape: the result type gives the extent.
//
// BEFORE: [6, 8] -> slice (step 2) -> [6, 4] -> reshape -> [2, 3, 4]
// AFTER:  [6, 8] -> reshape -> [2, 3, 8] -> slice (step 2) -> [2, 3, 4]

// CHECK-LABEL: mo.graph @swim_reshape_through_slice_step_not_one
// CHECK:       %[[RESHAPE:.*]] = mo.static.reshape(%arg0) : !mo.tensor<[6, 8], f32> -> !mo.tensor<[2, 3, 8], f32>
// CHECK:       %[[SLICE:.*]] = mo.static.slice[starts = [0, 0, 0], steps = [1, 1, 2]](%[[RESHAPE]]) : !mo.tensor<[2, 3, 8], f32> -> !mo.tensor<[2, 3, 4], f32>
// CHECK:       mo.output %[[SLICE]]

mo.graph @swim_reshape_through_slice_step_not_one(%arg0: !mo.tensor<[6, 8], f32>) -> !mo.tensor<[2, 3, 4], f32> {
  %slice = mo.static.slice[starts = [0, 0], steps = [1, 2]](%arg0) : !mo.tensor<[6, 8], f32> -> !mo.tensor<[6, 4], f32>
  %reshape = mo.static.reshape(%slice) : !mo.tensor<[6, 4], f32> -> !mo.tensor<[2, 3, 4], f32>
  mo.output %reshape : !mo.tensor<[2, 3, 4], f32>
}
