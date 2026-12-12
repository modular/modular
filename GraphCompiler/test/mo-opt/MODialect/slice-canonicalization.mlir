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
  // CHECK: mo.slice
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
  // CHECK: mo.slice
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
  // CHECK: mo.slice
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
