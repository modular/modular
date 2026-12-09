// RUN: mo-opt %s --mo-pattern-fusion | FileCheck %s

// An axis-0 mo.concat becomes mogg.concat, except when an input is
// duplicated, is another concat, or is defined in a different block.

// CHECK-LABEL: mo.graph @concat_static_output
// CHECK-SAME:(%[[ARG0:.*]]:
// CHECK: %[[VAL1:.*]] = mo.relu(%[[ARG0]])
// CHECK: %[[VAL2:.*]] = mo.tanh(%[[ARG0]])
// CHECK: %[[VAL3:.*]] = mogg.concat(%[[VAL1]], %[[VAL2]])
// CHECK: mo.output %[[VAL3]]

mo.graph @concat_static_output(%arg0: !mo.tensor<[3], f32>) -> (!mo.tensor<[6], f32>) {
  %0 = mo.relu(%arg0) : !mo.tensor<[3], f32>
  %1 = mo.tanh(%arg0) : !mo.tensor<[3], f32>
  %out = mo.concat[0](%0, %1) : (
    !mo.tensor<[3], f32>, !mo.tensor<[3], f32>
  ) -> !mo.tensor<[6], f32>
  mo.output %out : !mo.tensor<[6], f32>
}

// CHECK-LABEL: mo.graph @concat_nested_output
// CHECK-SAME:(%[[ARG0:.*]]:
// CHECK: %[[VAL1:.*]] = mo.relu(%[[ARG0]])
// CHECK: %[[VAL2:.*]] = mo.tanh(%[[ARG0]])
// CHECK: %[[VAL3:.*]] = mogg.concat(%[[VAL1]], %[[VAL2]])
// CHECK: %[[VAL4:.*]] = mo.sin(%[[ARG0]])
// CHECK: %[[VAL5:.*]] = mo.concat[0] (%[[VAL3]], %[[VAL4]])
// CHECK: mo.output %[[VAL5]]

mo.graph @concat_nested_output(%arg0: !mo.tensor<[3], f32>) -> (!mo.tensor<[9], f32>) {
  %0 = mo.relu(%arg0) : !mo.tensor<[3], f32>
  %1 = mo.tanh(%arg0) : !mo.tensor<[3], f32>
  %2 = mo.concat[0](%0, %1) : (
    !mo.tensor<[3], f32>, !mo.tensor<[3], f32>
  ) -> !mo.tensor<[6], f32>
  %3 = mo.sin(%arg0) : !mo.tensor<[3], f32>
  %out = mo.concat[0](%2, %3) : (
    !mo.tensor<[6], f32>, !mo.tensor<[3], f32>
  ) -> !mo.tensor<[9], f32>
  mo.output %out : !mo.tensor<[9], f32>
}

// CHECK-LABEL: mo.graph @concat_within_if
// CHECK-SAME: (%[[ARG0:.*]]: !mo.tensor<[3], f32>,
// CHECK-SAME:  %[[COND:.*]]: !mo.tensor<[], bool>) -> !mo.tensor<[6], f32>
// CHECK:     %[[VAL4:.*]] = mo.if(%[[COND]] : !mo.tensor<[], bool>) -> !mo.tensor<[6], f32> {
// CHECK-DAG:   %[[VAL2:.*]] = mo.relu(%[[ARG0]]) : !mo.tensor<[3], f32>
// CHECK-DAG:   %[[VAL3:.*]] = mo.tanh(%[[ARG0]]) : !mo.tensor<[3], f32>
// CHECK-DAG:   %[[VAL5:.*]] = mogg.concat(%[[VAL2]], %[[VAL3]]) : (!mo.tensor<[3], f32>, !mo.tensor<[3], f32>) -> !mo.tensor<[6], f32>
// CHECK:       mo.yield %[[VAL5]] : !mo.tensor<[6], f32>
// CHECK:     } else {
// CHECK-DAG:   %[[VAL2:.*]] = mo.exp(%[[ARG0]]) : !mo.tensor<[3], f32>
// CHECK-DAG:   %[[VAL3:.*]] = mo.erf(%[[ARG0]]) : !mo.tensor<[3], f32>
// CHECK-DAG:   %[[VAL5:.*]] = mogg.concat(%[[VAL2]], %[[VAL3]]) : (!mo.tensor<[3], f32>, !mo.tensor<[3], f32>) -> !mo.tensor<[6], f32>
// CHECK:       mo.yield %[[VAL5]] : !mo.tensor<[6], f32>
// CHECK:     }
// CHECK:     mo.output %[[VAL4]] : !mo.tensor<[6], f32>

mo.graph @concat_within_if(%arg0: !mo.tensor<[3], f32>, %cond: !mo.tensor<[], bool>) -> (!mo.tensor<[6], f32>) {
  %2 = mo.if(%cond : !mo.tensor<[], bool>) -> !mo.tensor<[6], f32> {
    %0 = mo.relu(%arg0) : !mo.tensor<[3], f32>
    %1 = mo.tanh(%arg0) : !mo.tensor<[3], f32>
    %2 = mo.concat[0](%0, %1) : (
      !mo.tensor<[3], f32>, !mo.tensor<[3], f32>
    ) -> !mo.tensor<[6], f32>
    mo.yield %2 : !mo.tensor<[6], f32>
  } else {
    %0 = mo.exp(%arg0) : !mo.tensor<[3], f32>
    %1 = mo.erf(%arg0) : !mo.tensor<[3], f32>
    %2 = mo.concat[0](%0, %1) : (
      !mo.tensor<[3], f32>, !mo.tensor<[3], f32>
    ) -> !mo.tensor<[6], f32>
    mo.yield %2 : !mo.tensor<[6], f32>
  }
  mo.output %2 : !mo.tensor<[6], f32>
}

// Don't optimize across regions

// CHECK-LABEL:  mo.graph @concat_across_if
// CHECK-SAME:   (%[[ARG0:.*]]: !mo.tensor<[3], f32>,
// CHECK-SAME:    %[[COND:.*]]: !mo.tensor<[], bool>) -> !mo.tensor<[6], f32>
// CHECK-DAG:    %[[NEG:.*]] = mo.not(%[[COND]]) : !mo.tensor<[], bool>
// CHECK-DAG:    %[[VAL1:.*]] = mo.relu(%[[ARG0]]) : !mo.tensor<[3], f32>
// CHECK-DAG:    %[[VAL2:.*]] = mo.tanh(%[[ARG0]]) : !mo.tensor<[3], f32>
// CHECK:        %[[VAL3:.*]] = mo.if(%[[NEG]] : !mo.tensor<[], bool>) -> !mo.tensor<[6], f32> {
// CHECK:          %[[VAL4:.*]] = mo.concat[0] (%[[VAL1]], %[[VAL2]]) : (!mo.tensor<[3], f32>, !mo.tensor<[3], f32>) -> !mo.tensor<[6], f32>
// CHECK:          mo.yield %[[VAL4]] : !mo.tensor<[6], f32>
// CHECK:        } else {
// CHECK:          %[[VAL4:.*]] = mo.concat[0] (%[[VAL2]], %[[VAL1]]) : (!mo.tensor<[3], f32>, !mo.tensor<[3], f32>) -> !mo.tensor<[6], f32>
// CHECK:          mo.yield %[[VAL4]] : !mo.tensor<[6], f32>
// CHECK:        }
// CHECK:        mo.output %[[VAL3]] : !mo.tensor<[6], f32>

mo.graph @concat_across_if(%arg0: !mo.tensor<[3], f32>, %cond: !mo.tensor<[], bool>) -> (!mo.tensor<[6], f32>) {
  %neg = mo.not(%cond) : !mo.tensor<[], bool>
  %0 = mo.relu(%arg0) : !mo.tensor<[3], f32>
  %1 = mo.tanh(%arg0) : !mo.tensor<[3], f32>
  %2 = mo.if(%neg : !mo.tensor<[], bool>) -> !mo.tensor<[6], f32> {
    %3 = mo.concat[0](%0, %1) : (
      !mo.tensor<[3], f32>, !mo.tensor<[3], f32>
    ) -> !mo.tensor<[6], f32>
    mo.yield %3 : !mo.tensor<[6], f32>
  } else {
    %3 = mo.concat[0](%1, %0) : (
      !mo.tensor<[3], f32>, !mo.tensor<[3], f32>
    ) -> !mo.tensor<[6], f32>
    mo.yield %3 : !mo.tensor<[6], f32>
  }
  mo.output %2 : !mo.tensor<[6], f32>
}

// CHECK-LABEL: mo.graph @concat_multi_user_input
// CHECK-SAME:(%[[ARG0:.*]]:
// CHECK: %[[VAL1:.*]] = mo.relu(%[[ARG0]])
// CHECK: %[[VAL2:.*]] = mo.tanh(%[[VAL1]])
// CHECK: %[[VAL3:.*]] = mogg.concat(%[[VAL1]], %[[VAL2]])
// CHECK: mo.output %[[VAL3]]

mo.graph @concat_multi_user_input(%arg0: !mo.tensor<[3], f32>) -> (!mo.tensor<[6], f32>) {
  %0 = mo.relu(%arg0) : !mo.tensor<[3], f32>
  %1 = mo.tanh(%0) : !mo.tensor<[3], f32>
  %out = mo.concat[0](%0, %1) : (
    !mo.tensor<[3], f32>, !mo.tensor<[3], f32>
  ) -> !mo.tensor<[6], f32>
  mo.output %out : !mo.tensor<[6], f32>
}

// CHECK-LABEL: mo.graph @concat_duplicated_input
// CHECK-SAME:(%[[ARG0:.*]]:
// CHECK: %[[VAL1:.*]] = mo.tanh(%[[ARG0]])
// CHECK: %[[VAL2:.*]] = mo.concat[0] (%[[VAL1]], %[[VAL1]])
// CHECK: mo.output %[[VAL2]]

mo.graph @concat_duplicated_input(%arg0: !mo.tensor<[3], f32>) -> (!mo.tensor<[6], f32>) {
  %0 = mo.tanh(%arg0) : !mo.tensor<[3], f32>
  %out = mo.concat[0](%0, %0) : (
    !mo.tensor<[3], f32>, !mo.tensor<[3], f32>
  ) -> !mo.tensor<[6], f32>
  mo.output %out : !mo.tensor<[6], f32>
}
