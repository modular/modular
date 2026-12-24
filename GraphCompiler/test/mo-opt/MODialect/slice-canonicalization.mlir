// RUN: mo-opt --canonicalize %s | FileCheck %s

// CHECK-LABEL: @slice_of_scalar_broadcast
// CHECK-SAME: (%[[X:.+]]: !mo.tensor<[], f32>)
mo.graph @slice_of_scalar_broadcast(%x: !mo.tensor<[], f32>) -> !mo.tensor<[1, 1], f32> {
  // CHECK-NOT: mo.slice
  // CHECK: %[[R:.+]] = mo.static.reshape(%[[X]]) : !mo.tensor<[], f32> -> !mo.tensor<[1, 1], f32>
  // CHECK: mo.output %[[R]]
  %b = mo.static.broadcast_to(%x) : !mo.tensor<[], f32> -> !mo.tensor<[8, 1], f32>
  %start = mo.constant <#M.dense_array<3, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<4, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %s = mo.slice(%b, %start, %stop, %step) : (!mo.tensor<[8, 1], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[1, 1], f32>
  mo.output %s : !mo.tensor<[1, 1], f32>
}

// The slice keeps the dimension the broadcast copies from the input.
// CHECK-LABEL: @slice_along_expanded_dim
// CHECK-SAME: (%[[X:.+]]: !mo.tensor<[1, 5], f32>)
mo.graph @slice_along_expanded_dim(%x: !mo.tensor<[1, 5], f32>) -> !mo.tensor<[2, 5], f32> {
  // CHECK-NOT: mo.slice
  // CHECK: %[[B:.+]] = mo.static.broadcast_to(%[[X]]) : !mo.tensor<[1, 5], f32> -> !mo.tensor<[2, 5], f32>
  // CHECK: mo.output %[[B]]
  %b = mo.static.broadcast_to(%x) : !mo.tensor<[1, 5], f32> -> !mo.tensor<[6, 5], f32>
  %start = mo.constant <#M.dense_array<5, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<0, 5> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<-3, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %s = mo.slice(%b, %start, %stop, %step) : (!mo.tensor<[6, 5], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[2, 5], f32>
  mo.output %s : !mo.tensor<[2, 5], f32>
}

// A slice that narrows a dimension taken from the input is not a broadcast.
// CHECK-LABEL: @slice_along_input_dim
mo.graph @slice_along_input_dim(%x: !mo.tensor<[1, 5], f32>) -> !mo.tensor<[6, 2], f32> {
  // CHECK: mo.static.broadcast_to
  // CHECK: mo.static.slice
  %b = mo.static.broadcast_to(%x) : !mo.tensor<[1, 5], f32> -> !mo.tensor<[6, 5], f32>
  %start = mo.constant <#M.dense_array<0, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<6, 3> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %s = mo.slice(%b, %start, %stop, %step) : (!mo.tensor<[6, 5], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[6, 2], f32>
  mo.output %s : !mo.tensor<[6, 2], f32>
}

// A reversing slice of a dimension taken from the input is not a broadcast.
// CHECK-LABEL: @reversed_input_dim
mo.graph @reversed_input_dim(%x: !mo.tensor<[1, 5], f32>) -> !mo.tensor<[6, 5], f32> {
  // CHECK: mo.static.slice
  %b = mo.static.broadcast_to(%x) : !mo.tensor<[1, 5], f32> -> !mo.tensor<[6, 5], f32>
  %start = mo.constant <#M.dense_array<0, -1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<6, -6> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, -1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %s = mo.slice(%b, %start, %stop, %step) : (!mo.tensor<[6, 5], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[6, 5], f32>
  mo.output %s : !mo.tensor<[6, 5], f32>
}

// The pattern's own output: a smaller broadcast of the same input.
// CHECK-LABEL: @slice_of_size_one_broadcast
// CHECK-SAME: (%[[X:.+]]: !mo.tensor<[1], f32>)
mo.graph @slice_of_size_one_broadcast(%x: !mo.tensor<[1], f32>) -> !mo.tensor<[3], f32> {
  // CHECK-NOT: mo.slice
  // CHECK: %[[B:.+]] = mo.static.broadcast_to(%[[X]]) : !mo.tensor<[1], f32> -> !mo.tensor<[3], f32>
  // CHECK: mo.output %[[B]]
  %b = mo.static.broadcast_to(%x) : !mo.tensor<[1], f32> -> !mo.tensor<[8], f32>
  %start = mo.constant <#M.dense_array<2> : tensor<1xsi64>> : !mo.tensor<[1], si64>
  %stop = mo.constant <#M.dense_array<5> : tensor<1xsi64>> : !mo.tensor<[1], si64>
  %step = mo.constant <#M.dense_array<1> : tensor<1xsi64>> : !mo.tensor<[1], si64>
  %s = mo.slice(%b, %start, %stop, %step) : (!mo.tensor<[8], f32>, !mo.tensor<[1], si64>, !mo.tensor<[1], si64>, !mo.tensor<[1], si64>) -> !mo.tensor<[3], f32>
  mo.output %s : !mo.tensor<[3], f32>
}

// The broadcast adds a leading dimension to a nonscalar input, and the slice
// cuts only that dimension.
// CHECK-LABEL: @slice_along_added_dim
// CHECK-SAME: (%[[X:.+]]: !mo.tensor<[5], f32>)
mo.graph @slice_along_added_dim(%x: !mo.tensor<[5], f32>) -> !mo.tensor<[2, 5], f32> {
  // CHECK-NOT: mo.slice
  // CHECK: %[[B:.+]] = mo.static.broadcast_to(%[[X]]) : !mo.tensor<[5], f32> -> !mo.tensor<[2, 5], f32>
  // CHECK: mo.output %[[B]]
  %b = mo.static.broadcast_to(%x) : !mo.tensor<[5], f32> -> !mo.tensor<[6, 5], f32>
  %start = mo.constant <#M.dense_array<2, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<4, 5> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %s = mo.slice(%b, %start, %stop, %step) : (!mo.tensor<[6, 5], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[2, 5], f32>
  mo.output %s : !mo.tensor<[2, 5], f32>
}

// The same broadcast, sliced along the dimension taken from the input.
// CHECK-LABEL: @slice_along_input_dim_after_added_dim
mo.graph @slice_along_input_dim_after_added_dim(%x: !mo.tensor<[5], f32>) -> !mo.tensor<[6, 2], f32> {
  // CHECK: mo.static.broadcast_to
  // CHECK: mo.static.slice
  %b = mo.static.broadcast_to(%x) : !mo.tensor<[5], f32> -> !mo.tensor<[6, 5], f32>
  %start = mo.constant <#M.dense_array<0, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<6, 3> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %s = mo.slice(%b, %start, %stop, %step) : (!mo.tensor<[6, 5], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[6, 2], f32>
  mo.output %s : !mo.tensor<[6, 2], f32>
}

// An empty slice of a broadcast is an empty broadcast.
// CHECK-LABEL: @empty_slice_of_broadcast
// CHECK-SAME: (%[[X:.+]]: !mo.tensor<[1, 5], f32>)
mo.graph @empty_slice_of_broadcast(%x: !mo.tensor<[1, 5], f32>) -> !mo.tensor<[0, 5], f32> {
  // CHECK-NOT: mo.slice
  // CHECK: %[[B:.+]] = mo.static.broadcast_to(%[[X]]) : !mo.tensor<[1, 5], f32> -> !mo.tensor<[0, 5], f32>
  // CHECK: mo.output %[[B]]
  %b = mo.static.broadcast_to(%x) : !mo.tensor<[1, 5], f32> -> !mo.tensor<[6, 5], f32>
  %start = mo.constant <#M.dense_array<3, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<3, 5> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %s = mo.slice(%b, %start, %stop, %step) : (!mo.tensor<[6, 5], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>) -> !mo.tensor<[0, 5], f32>
  mo.output %s : !mo.tensor<[0, 5], f32>
}

// A slice whose starts and steps are constants becomes a mo.static.slice,
// which holds them as attributes.
// CHECK-LABEL: mo.graph @constant_starts_and_steps
// CHECK-NOT:     mo.slice
// CHECK:         %[[RES:.*]] = mo.static.slice[starts = [1, 32], steps = [1, 1]](%arg0) : !mo.tensor<[10, 64], f32> -> !mo.tensor<[3, 32], f32>
// CHECK:         mo.output %[[RES]]
mo.graph @constant_starts_and_steps(%input: !mo.tensor<[10, 64], f32>) -> !mo.tensor<[3, 32], f32> {
  %start = mo.constant <#M.dense_array<1, 32> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<4, 64> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[3, 32], f32>
  mo.output %res : !mo.tensor<[3, 32], f32>
}

// The stop need not be a constant: the result type gives the extent. A
// negative start is kept as written.
// CHECK-LABEL: mo.graph @runtime_stop
// CHECK-NOT:     mo.slice
// CHECK:         mo.static.slice[starts = [0, -1], steps = [1, 1]](%arg0) : !mo.tensor<[B, T], si64> -> !mo.tensor<[B, 1], si64>
mo.graph @runtime_stop<B, T>(%input: !mo.tensor<[B, T], si64>, %stop: !mo.tensor<[2], si64>) -> !mo.tensor<[B, 1], si64> {
  %start = mo.constant <#M.dense_array<0, -1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[B, T], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[B, 1], si64>
  mo.output %res : !mo.tensor<[B, 1], si64>
}

// A start read at runtime keeps the slice a mo.slice.
// CHECK-LABEL: mo.graph @runtime_start
// CHECK-NOT:     mo.static.slice
// CHECK:         mo.slice
mo.graph @runtime_start(%input: !mo.tensor<[10, 64], f32>, %start: !mo.tensor<[2], si64>) -> !mo.tensor<[3, 32], f32> {
  %stop = mo.constant <#M.dense_array<4, 64> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice(%input, %start, %stop, %step) : (
    !mo.tensor<[10, 64], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[3, 32], f32>
  mo.output %res : !mo.tensor<[3, 32], f32>
}

// A slice that still declares its output shape has no extent to take from its
// result type.
// CHECK-LABEL: mo.graph @declares_output_shape
// CHECK-NOT:     mo.static.slice
// CHECK:         mo.slice
mo.graph @declares_output_shape<T>(%input: !mo.tensor<[10, T], f32>) -> !mo.tensor<[3, T], f32> {
  %start = mo.constant <#M.dense_array<1, 0> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %stop = mo.constant <#M.dense_array<4, 9223372036854775807> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %step = mo.constant <#M.dense_array<1, 1> : tensor<2xsi64>> : !mo.tensor<[2], si64>
  %res = mo.slice<() -> D0>(%input, %start, %stop, %step) : (
    !mo.tensor<[10, T], f32>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>, !mo.tensor<[2], si64>
  ) -> !mo.tensor<[3, D0], f32>
  %rebound = mo.rebind(%res) : !mo.tensor<[3, D0], f32> -> !mo.tensor<[3, T], f32>
  mo.output %rebound : !mo.tensor<[3, T], f32>
}

// A static slice with unit steps that keeps its input's shape is its input.
// CHECK-LABEL: mo.graph @static_slice_of_everything
// CHECK-SAME:    (%[[X:.+]]: !mo.tensor<[B, 8], f32>)
// CHECK-NOT:     mo.static.slice
// CHECK:         mo.output %[[X]]
mo.graph @static_slice_of_everything<B>(%x: !mo.tensor<[B, 8], f32>) -> !mo.tensor<[B, 8], f32> {
  %s = mo.static.slice[starts = [0, 0], steps = [1, 1]](%x) : !mo.tensor<[B, 8], f32> -> !mo.tensor<[B, 8], f32>
  mo.output %s : !mo.tensor<[B, 8], f32>
}

// A static slice of a static broadcast is a smaller broadcast too.
// CHECK-LABEL: mo.graph @static_slice_along_expanded_dim
// CHECK-SAME:    (%[[X:.+]]: !mo.tensor<[1, 5], f32>)
// CHECK-NOT:     mo.static.slice
// CHECK:         %[[B:.+]] = mo.static.broadcast_to(%[[X]]) : !mo.tensor<[1, 5], f32> -> !mo.tensor<[2, 5], f32>
// CHECK:         mo.output %[[B]]
mo.graph @static_slice_along_expanded_dim(%x: !mo.tensor<[1, 5], f32>) -> !mo.tensor<[2, 5], f32> {
  %b = mo.static.broadcast_to(%x) : !mo.tensor<[1, 5], f32> -> !mo.tensor<[6, 5], f32>
  %s = mo.static.slice[starts = [4, 0], steps = [1, 1]](%b) : !mo.tensor<[6, 5], f32> -> !mo.tensor<[2, 5], f32>
  mo.output %s : !mo.tensor<[2, 5], f32>
}
