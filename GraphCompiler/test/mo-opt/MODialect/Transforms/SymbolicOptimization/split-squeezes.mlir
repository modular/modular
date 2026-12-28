// RUN: mo-opt %s --mo-symbolic-optimize | FileCheck %s

// CHECK: mo.graph @split_squeezes<[[D0:.*]] -> [[D1:.*]], [[D2:.*]]>(
mo.graph @split_squeezes<D0 -> D1, D2>(
  // CHECK-SAME: %[[INPUT:.*]]: !mo.tensor<[[[D0]], 2, 10], f32>
  %input: !mo.tensor<[D0, 2, 10], f32>
// CHECK-SAME: ) -> (!mo.tensor<[[[D1]], 10], f32>, !mo.tensor<[[[D2]], 10], f32>) {
) -> (!mo.tensor<[D1, 10], f32>, !mo.tensor<[D2, 10], f32>)  {

  %split_sizes = mo.constant <#M.dense_array<1, 1> : !M.array<2xsi64>> : !mo.tensor<[2], si64>

  // Notice the extra transpose on input
  // CHECK-DAG: %[[PERM:.*]] = mo.constant <#M.dense_array<1, 0, 2> : !M.array<3xsi64>> : !mo.tensor<[3], si64>
  // CHECK-NEXT: %[[INPUT_T:.*]] = mo.transpose(%[[INPUT]], %[[PERM]])
  // CHECK-SAME: : (!mo.tensor<[[[D0]], 2, 10], f32>, !mo.tensor<[3], si64>) -> !mo.tensor<[2, [[D0]], 10], f32>

  // The split moves to axis 0 (from -2), then lowers to slices.
  // CHECK-NEXT: %[[PIECE0:.*]] = mo.static.slice[starts = [0, 0, 0], steps = [1, 1, 1]](%[[INPUT_T]]) : !mo.tensor<[2, [[D0]], 10], f32> -> !mo.tensor<[1, [[D0]], 10], f32>
  // CHECK-NEXT: %[[PIECE1:.*]] = mo.static.slice[starts = [1, 0, 0], steps = [1, 1, 1]](%[[INPUT_T]]) : !mo.tensor<[2, [[D0]], 10], f32> -> !mo.tensor<[1, [[D0]], 10], f32>
  %split_res:2 = mo.split(%input, %split_sizes) [axis = -2]
  : (!mo.tensor<[D0, 2, 10], f32>, !mo.tensor<[2], si64>) -> (!mo.tensor<[D0, 1, 10], f32>, !mo.tensor<[D0, 1, 10], f32>)

  // Notice the permutation in rebind output shape
  // CHECK-NEXT: %[[RES_REB1:.*]] = mo.rebind<() -> [[D3:.*]], [[D4:.*]], [[D5:.*]]>(%[[PIECE0]])
  // CHECK-SAME: : !mo.tensor<[1, [[D0]], 10], f32> -> !mo.tensor<[[[D4]], [[D3]], [[D5]]], f32>
  %res_reb1 = mo.rebind<() -> D3, D4, D5>(%split_res#0) : !mo.tensor<[D0, 1, 10], f32> -> !mo.tensor<[D3, D4, D5], f32>
  // CHECK-NEXT: %[[RES_RESHAPE1:.*]] = mo.static.reshape(%[[RES_REB1]])
  // CHECK-SAME: : !mo.tensor<[[[D4]], [[D3]], [[D5]]], f32> -> !mo.tensor<[[[D3]], 10], f32>
  %res_reshape1 = mo.static.reshape(%res_reb1) : !mo.tensor<[D3, D4, D5], f32> -> !mo.tensor<[D3, 10], f32>

  // CHECK-NEXT: %[[RES_REB2:.*]] = mo.rebind<() -> [[D6:.*]], [[D7:.*]], [[D8:.*]]>(%[[PIECE1]])
  // CHECK-SAME: : !mo.tensor<[1, [[D0]], 10], f32> -> !mo.tensor<[[[D7]], [[D6]], [[D8]]], f32>
  %res_reb2 = mo.rebind<() -> D6, D7, D8>(%split_res#1) : !mo.tensor<[D0, 1, 10], f32> -> !mo.tensor<[D6, D7, D8], f32>
  // CHECK-NEXT: %[[RES_RESHAPE2:.*]] = mo.static.reshape(%[[RES_REB2]])
  // CHECK-SAME: : !mo.tensor<[[[D7]], [[D6]], [[D8]]], f32> -> !mo.tensor<[[[D6]], 10], f32>
  %res_reshape2 = mo.static.reshape(%res_reb2) : !mo.tensor<[D6, D7, D8], f32> -> !mo.tensor<[D6, 10], f32>

  // CHECK-NEXT: mo.output<[[D3]], [[D6]]> %[[RES_RESHAPE1]], %[[RES_RESHAPE2]]
  // CHECK-SAME: !mo.tensor<[[[D3]], 10], f32>, !mo.tensor<[[[D6]], 10], f32>
  mo.output<D3, D6> %res_reshape1, %res_reshape2 : !mo.tensor<[D3, 10], f32>, !mo.tensor<[D6, 10], f32>
}

// CHECK: mo.graph @split_squeeze_with_device<[[D0:.*]] -> [[D1:.*]], [[D2:.*]]>(
mo.graph @split_squeeze_with_device<D0 -> D1, D2>(
  // CHECK-SAME: %[[INPUT:.*]]: !mo.tensor<[[[D0]], 2, 10], f32>
  %input: !mo.tensor<[D0, 2, 10], f32, cpu:0>
// CHECK-SAME: ) -> (!mo.tensor<[[[D1]], 10], f32>, !mo.tensor<[[[D2]], 10], f32>) {
) -> (!mo.tensor<[D1, 10], f32, cpu:0>, !mo.tensor<[D2, 10], f32, cpu:0>)  {

  %split_sizes = mo.constant <#M.dense_array<1, 1> : !M.array<2xsi64>> : !mo.tensor<[2], si64>

  // Notice the extra transpose on input
  // CHECK-DAG: %[[PERM:.*]] = mo.constant <#M.dense_array<1, 0, 2> : !M.array<3xsi64>> : !mo.tensor<[3], si64>
  // CHECK-NEXT: %[[INPUT_T:.*]] = mo.transpose(%[[INPUT]], %[[PERM]])
  // CHECK-SAME: : (!mo.tensor<[[[D0]], 2, 10], f32>, !mo.tensor<[3], si64>) -> !mo.tensor<[2, [[D0]], 10], f32>

  // The split moves to axis 0 (from -2), then lowers to slices.
  // CHECK-NEXT: %[[PIECE0:.*]] = mo.static.slice[starts = [0, 0, 0], steps = [1, 1, 1]](%[[INPUT_T]]) : !mo.tensor<[2, [[D0]], 10], f32> -> !mo.tensor<[1, [[D0]], 10], f32>
  // CHECK-NEXT: %[[PIECE1:.*]] = mo.static.slice[starts = [1, 0, 0], steps = [1, 1, 1]](%[[INPUT_T]]) : !mo.tensor<[2, [[D0]], 10], f32> -> !mo.tensor<[1, [[D0]], 10], f32>
  %split_res:2 = mo.split(%input, %split_sizes) [axis = -2]
  : (!mo.tensor<[D0, 2, 10], f32, cpu:0>, !mo.tensor<[2], si64>) -> (!mo.tensor<[D0, 1, 10], f32, cpu:0>, !mo.tensor<[D0, 1, 10], f32, cpu:0>)

  // Notice the permutation in rebind output shape
  // CHECK-NEXT: %[[RES_REB1:.*]] = mo.rebind<() -> [[D3:.*]], [[D4:.*]], [[D5:.*]]>(%[[PIECE0]])
  // CHECK-SAME: : !mo.tensor<[1, [[D0]], 10], f32> -> !mo.tensor<[[[D4]], [[D3]], [[D5]]], f32>
  %res_reb1 = mo.rebind<() -> D3, D4, D5>(%split_res#0) : !mo.tensor<[D0, 1, 10], f32, cpu:0> -> !mo.tensor<[D3, D4, D5], f32, cpu:0>
  // CHECK-NEXT: %[[RES_RESHAPE1:.*]] = mo.static.reshape(%[[RES_REB1]])
  // CHECK-SAME: : !mo.tensor<[[[D4]], [[D3]], [[D5]]], f32> -> !mo.tensor<[[[D3]], 10], f32>
  %res_reshape1 = mo.static.reshape(%res_reb1) : !mo.tensor<[D3, D4, D5], f32, cpu:0> -> !mo.tensor<[D3, 10], f32, cpu:0>

  // CHECK-NEXT: %[[RES_REB2:.*]] = mo.rebind<() -> [[D6:.*]], [[D7:.*]], [[D8:.*]]>(%[[PIECE1]])
  // CHECK-SAME: : !mo.tensor<[1, [[D0]], 10], f32> -> !mo.tensor<[[[D7]], [[D6]], [[D8]]], f32>
  %res_reb2 = mo.rebind<() -> D6, D7, D8>(%split_res#1) : !mo.tensor<[D0, 1, 10], f32, cpu:0> -> !mo.tensor<[D6, D7, D8], f32, cpu:0>
  // CHECK-NEXT: %[[RES_RESHAPE2:.*]] = mo.static.reshape(%[[RES_REB2]])
  // CHECK-SAME: : !mo.tensor<[[[D7]], [[D6]], [[D8]]], f32> -> !mo.tensor<[[[D6]], 10], f32>
  %res_reshape2 = mo.static.reshape(%res_reb2) : !mo.tensor<[D6, D7, D8], f32, cpu:0> -> !mo.tensor<[D6, 10], f32, cpu:0>

  // CHECK-NEXT: mo.output<[[D3]], [[D6]]> %[[RES_RESHAPE1]], %[[RES_RESHAPE2]]
  // CHECK-SAME: !mo.tensor<[[[D3]], 10], f32>, !mo.tensor<[[[D6]], 10], f32>
  mo.output<D3, D6> %res_reshape1, %res_reshape2 : !mo.tensor<[D3, 10], f32, cpu:0>, !mo.tensor<[D6, 10], f32, cpu:0>
}


// Axis is now a compile-time attribute, so this squeezes like the static case.
// CHECK: mo.graph @split_squeezes_dyn_axis<[[D0:.*]] -> [[D1:.*]], [[D2:.*]]>(
mo.graph @split_squeezes_dyn_axis<D0 -> D1, D2>(
  // CHECK-SAME: %[[INPUT:.*]]: !mo.tensor<[[[D0]], 2, 10], f32>
  %input: !mo.tensor<[D0, 2, 10], f32>
// CHECK-SAME: ) -> (!mo.tensor<[[[D1]], 10], f32>, !mo.tensor<[[[D2]], 10], f32>) {
) -> (!mo.tensor<[D1, 10], f32>, !mo.tensor<[D2, 10], f32>)  {

  %split_sizes = mo.constant <#M.dense_array<1, 1> : !M.array<2xsi64>> : !mo.tensor<[2], si64>

  // CHECK-DAG: %[[PERM:.*]] = mo.constant <#M.dense_array<1, 0, 2> : !M.array<3xsi64>> : !mo.tensor<[3], si64>
  // CHECK-NEXT: %[[INPUT_T:.*]] = mo.transpose(%[[INPUT]], %[[PERM]])
  // CHECK-SAME: : (!mo.tensor<[[[D0]], 2, 10], f32>, !mo.tensor<[3], si64>) -> !mo.tensor<[2, [[D0]], 10], f32>

  // CHECK-NEXT: %[[PIECE0:.*]] = mo.static.slice[starts = [0, 0, 0], steps = [1, 1, 1]](%[[INPUT_T]]) : !mo.tensor<[2, [[D0]], 10], f32> -> !mo.tensor<[1, [[D0]], 10], f32>
  // CHECK-NEXT: %[[PIECE1:.*]] = mo.static.slice[starts = [1, 0, 0], steps = [1, 1, 1]](%[[INPUT_T]]) : !mo.tensor<[2, [[D0]], 10], f32> -> !mo.tensor<[1, [[D0]], 10], f32>
  %split_res:2 = mo.split(%input, %split_sizes) [axis = 1]
  : (!mo.tensor<[D0, 2, 10], f32>, !mo.tensor<[2], si64>) -> (!mo.tensor<[D0, 1, 10], f32>, !mo.tensor<[D0, 1, 10], f32>)

  // CHECK-NEXT: %[[RES_REB1:.*]] = mo.rebind<() -> [[D3:.*]], [[D4:.*]], [[D5:.*]]>(%[[PIECE0]])
  // CHECK-SAME: : !mo.tensor<[1, [[D0]], 10], f32> -> !mo.tensor<[[[D4]], [[D3]], [[D5]]], f32>
  %res_reb1 = mo.rebind<() -> D3, D4, D5>(%split_res#0) : !mo.tensor<[D0, 1, 10], f32> -> !mo.tensor<[D3, D4, D5], f32>
  // CHECK-NEXT: %[[RES_RESHAPE1:.*]] = mo.static.reshape(%[[RES_REB1]])
  // CHECK-SAME: : !mo.tensor<[[[D4]], [[D3]], [[D5]]], f32> -> !mo.tensor<[[[D3]], 10], f32>
  %res_reshape1 = mo.static.reshape(%res_reb1) : !mo.tensor<[D3, D4, D5], f32> -> !mo.tensor<[D3, 10], f32>

  // CHECK-NEXT: %[[RES_REB2:.*]] = mo.rebind<() -> [[D6:.*]], [[D7:.*]], [[D8:.*]]>(%[[PIECE1]])
  // CHECK-SAME: : !mo.tensor<[1, [[D0]], 10], f32> -> !mo.tensor<[[[D7]], [[D6]], [[D8]]], f32>
  %res_reb2 = mo.rebind<() -> D6, D7, D8>(%split_res#1) : !mo.tensor<[D0, 1, 10], f32> -> !mo.tensor<[D6, D7, D8], f32>
  // CHECK-NEXT: %[[RES_RESHAPE2:.*]] = mo.static.reshape(%[[RES_REB2]])
  // CHECK-SAME: : !mo.tensor<[[[D7]], [[D6]], [[D8]]], f32> -> !mo.tensor<[[[D6]], 10], f32>
  %res_reshape2 = mo.static.reshape(%res_reb2) : !mo.tensor<[D6, D7, D8], f32> -> !mo.tensor<[D6, 10], f32>

  // CHECK-NEXT: mo.output<[[D3]], [[D6]]> %[[RES_RESHAPE1]], %[[RES_RESHAPE2]]
  // CHECK-SAME: !mo.tensor<[[[D3]], 10], f32>, !mo.tensor<[[[D6]], 10], f32>
  mo.output<D3, D6> %res_reshape1, %res_reshape2 : !mo.tensor<[D3, 10], f32>, !mo.tensor<[D6, 10], f32>
}

// Split is now converted to slices
// CHECK: mo.graph @split_squeezes_split_sizes_not_all_ones<[[D0:.*]] -> [[D1:.*]], [[D2:.*]]>(
mo.graph @split_squeezes_split_sizes_not_all_ones<D0 -> D1, D2>(
  // CHECK-SAME: %[[INPUT:.*]]: !mo.tensor<[[[D0]], 2, 10], f32>
  %input: !mo.tensor<[D0, 2, 10], f32>
// CHECK-SAME: ) -> (!mo.tensor<[[[D1]], 10], f32>, !mo.tensor<[[[D2]], 10], f32>) {
) -> (!mo.tensor<[D1, 10], f32>, !mo.tensor<[D2, 10], f32>)  {

  %split_sizes = mo.constant <#M.dense_array<2, 0> : !M.array<2xsi64>> : !mo.tensor<[2], si64>

  // The first piece takes the whole axis, so its slice folds away.
  // CHECK-NOT: mo.static.slice
  // CHECK: %[[SLICE2:.*]] = mo.static.slice[starts = [0, 2, 0], steps = [1, 1, 1]](%[[INPUT]])
  // CHECK-SAME: : !mo.tensor<[{{.*}}, 2, 10], f32> -> !mo.tensor<[{{.*}}, 0, 10], f32>
  // CHECK-NOT: mo.static.slice
  %split_res:2 = mo.split(%input, %split_sizes) [axis = 1]
  : (!mo.tensor<[D0, 2, 10], f32>, !mo.tensor<[2], si64>) -> (!mo.tensor<[D0, 2, 10], f32>, !mo.tensor<[D0, 0, 10], f32>)

  // CHECK: %[[RES_REB1:.*]] = mo.rebind<() -> {{.*}}>(%[[INPUT]])
  // CHECK-SAME: : !mo.tensor<[{{.*}}, 2, 10], f32> -> !mo.tensor<[{{.*}}], f32>
  %res_reb1 = mo.rebind<() -> D3, D4, D5>(%split_res#0) : !mo.tensor<[D0, 2, 10], f32> -> !mo.tensor<[D3, D4, D5], f32>
  // CHECK-NEXT: %[[RES_RESHAPE1:.*]] = mo.static.reshape(%[[RES_REB1]])
  // CHECK-SAME: : !mo.tensor<[{{.*}}], f32> -> !mo.tensor<[{{.*}}, 10], f32>
  %res_reshape1 = mo.static.reshape(%res_reb1) : !mo.tensor<[D3, D4, D5], f32> -> !mo.tensor<[D3, 10], f32>

  // CHECK: %[[RES_REB2:.*]] = mo.rebind<() -> {{.*}}>(%[[SLICE2]])
  // CHECK-SAME: : !mo.tensor<[{{.*}}, 0, 10], f32> -> !mo.tensor<[{{.*}}], f32>
  %res_reb2 = mo.rebind<() -> D6, D7, D8>(%split_res#1) : !mo.tensor<[D0, 0, 10], f32> -> !mo.tensor<[D6, D7, D8], f32>
  // CHECK-NEXT: %[[RES_RESHAPE2:.*]] = mo.static.reshape(%[[RES_REB2]])
  // CHECK-SAME: : !mo.tensor<[{{.*}}], f32> -> !mo.tensor<[{{.*}}, 10], f32>
  %res_reshape2 = mo.static.reshape(%res_reb2) : !mo.tensor<[D6, D7, D8], f32> -> !mo.tensor<[D6, 10], f32>

  // CHECK: mo.output<{{.*}}> %[[RES_RESHAPE1]], %[[RES_RESHAPE2]]
  // CHECK-SAME: !mo.tensor<[{{.*}}, 10], f32>, !mo.tensor<[{{.*}}, 10], f32>
  mo.output<D3, D6> %res_reshape1, %res_reshape2 : !mo.tensor<[D3, 10], f32>, !mo.tensor<[D6, 10], f32>
}

// Split is now converted to slices
// CHECK: mo.graph @split_squeezes_non_squeezing_reshape<{{.*}}>(
mo.graph @split_squeezes_non_squeezing_reshape<D0 -> D1, D2>(
  // CHECK-SAME: %[[INPUT:.*]]: !mo.tensor<[{{.*}}, 2, 10], f32>
  %input: !mo.tensor<[D0, 2, 10], f32>
// CHECK-SAME: ) -> (!mo.tensor<[{{.*}}], f32>, !mo.tensor<[{{.*}}, 10], f32>) {
) -> (!mo.tensor<[D1], f32>, !mo.tensor<[D2, 10], f32>)  {

  %split_sizes = mo.constant <#M.dense_array<1, 1> : !M.array<2xsi64>> : !mo.tensor<[2], si64>

  // CHECK: %[[SLICE1:.*]] = mo.static.slice[starts = [0, 0, 0], steps = [1, 1, 1]](%[[INPUT]])
  // CHECK: %[[SLICE2:.*]] = mo.static.slice[starts = [0, 1, 0], steps = [1, 1, 1]](%[[INPUT]])
  %split_res:2 = mo.split(%input, %split_sizes) [axis = 1]
  : (!mo.tensor<[D0, 2, 10], f32>, !mo.tensor<[2], si64>) -> (!mo.tensor<[D0, 1, 10], f32>, !mo.tensor<[D0, 1, 10], f32>)

  // CHECK: mo.rebind<() -> {{.*}}>(%[[SLICE1]])
  %res_reb1 = mo.rebind<() -> D3, D4, D5>(%split_res#0) : !mo.tensor<[D0, 1, 10], f32> -> !mo.tensor<[D3, D4, D5], f32>
  // CHECK: mo.static.reshape
  // CHECK-SAME: -> !mo.tensor<[100], f32>
  %res_reshape1 = mo.static.reshape(%res_reb1) : !mo.tensor<[D3, D4, D5], f32> -> !mo.tensor<[100], f32>

  // CHECK: mo.rebind<() -> {{.*}}>(%[[SLICE2]])
  %res_reb2 = mo.rebind<() -> D6, D7, D8>(%split_res#1) : !mo.tensor<[D0, 1, 10], f32> -> !mo.tensor<[D6, D7, D8], f32>
  // CHECK: mo.static.reshape
  // CHECK-SAME: -> !mo.tensor<[{{.*}}, 10], f32>
  %res_reshape2 = mo.static.reshape(%res_reb2) : !mo.tensor<[D6, D7, D8], f32> -> !mo.tensor<[D6, 10], f32>

  // CHECK: mo.output
  mo.output<100, D6> %res_reshape1, %res_reshape2 : !mo.tensor<[100], f32>, !mo.tensor<[D6, 10], f32>
}

// CHECK-LABEL: rotary_embeddings_2
// CHECK-DAG: [[VAR5:%.*]] = mo.constant <#M.dense_array<2, 0, 1> : !M.array<3xsi64>> : !mo.tensor<[3], si64>
// CHECK-DAG: [[VAR8:%.*]] = mo.constant <#M.dense_array<2, 1, 0> : !M.array<3xsi64>> : !mo.tensor<[3], si64>
// CHECK: [[TRANSPOSE:%.*]] = mo.transpose(%arg0, [[VAR5]]) : (!mo.tensor<[2, 2, 2], f32>, !mo.tensor<[3], si64>) -> !mo.tensor<[2, 2, 2], f32>
// CHECK: [[RESHAPE:%.*]] = mo.static.reshape([[TRANSPOSE]]) : !mo.tensor<[2, 2, 2], f32> -> !mo.tensor<[4, 2], f32>
// CHECK: mo.static.slice[starts = [0, 0], steps = [1, 1]]([[RESHAPE]]) : !mo.tensor<[4, 2], f32> -> !mo.tensor<[2, 2], f32>
// CHECK-NEXT: mo.static.slice[starts = [2, 0], steps = [1, 1]]([[RESHAPE]]) : !mo.tensor<[4, 2], f32> -> !mo.tensor<[2, 2], f32>

mo.graph @rotary_embeddings_2(%arg0: !mo.tensor<[2, 2, 2], f32>, %arg1: !mo.tensor<[1, 2, 2], f32>) -> !mo.tensor<[2, 2], f32> {
  %10 = mo.constant <#M.dense_array<2, 1, 0> : !M.array<3xsi64>> : !mo.tensor<[3], si64>
  %13 = mo.static.slice[starts = [0, 0, 0], steps = [1, 1, 1]](%arg0) : !mo.tensor<[2, 2, 2], f32> -> !mo.tensor<[2, 2, 1], f32>
  %14 = mo.static.slice[starts = [0, 0, 1], steps = [1, 1, 1]](%arg0) : !mo.tensor<[2, 2, 2], f32> -> !mo.tensor<[2, 2, 1], f32>
  %15 = mo.static.reshape(%13) : !mo.tensor<[2, 2, 1], f32> -> !mo.tensor<[2, 2], f32>
  %16 = mo.static.reshape(%14) : !mo.tensor<[2, 2, 1], f32> -> !mo.tensor<[2, 2], f32>
  %17 = mo.transpose(%arg1, %10) : (!mo.tensor<[1, 2, 2], f32>, !mo.tensor<[3], si64>) -> !mo.tensor<[2, 2, 1], f32>
  %18 = mo.static.reshape(%17) : !mo.tensor<[2, 2, 1], f32> -> !mo.tensor<[1, 4], f32>
  %19 = mo.static.slice[starts = [0, 0], steps = [1, 1]](%18) : !mo.tensor<[1, 4], f32> -> !mo.tensor<[1, 2], f32>
  %20 = mo.static.slice[starts = [0, 2], steps = [1, 1]](%18) : !mo.tensor<[1, 4], f32> -> !mo.tensor<[1, 2], f32>
  %21 = mo.static.broadcast_to(%20) : !mo.tensor<[1, 2], f32> -> !mo.tensor<[2, 2], f32>
  %22 = mo.mul(%15, %21) : !mo.tensor<[2, 2], f32>
  %23 = mo.static.broadcast_to(%19) : !mo.tensor<[1, 2], f32> -> !mo.tensor<[2, 2], f32>
  %24 = mo.mul(%16, %23) : !mo.tensor<[2, 2], f32>
  %25 = mo.add(%22, %24) : !mo.tensor<[2, 2], f32>
  mo.output %25 : !mo.tensor<[2, 2], f32>
}
