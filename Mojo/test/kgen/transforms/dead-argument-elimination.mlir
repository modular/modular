// RUN: kgen-opt -dead-argument-elimination -split-input-file %s | FileCheck %s

// COM: simple local dead argument.
// CHECK-LABEL: kgen.func @simple(%arg0: index) -> index
kgen.func @simple(%dead_arg: !kgen.scalar<f32> , %live_arg: index) -> index {
  hlcf.return %live_arg: index
}

// CHECK-LABEL: kgen.func export @simple_ret_use(%arg0: index) -> index
kgen.func export @simple_ret_use(%arg: index) -> index {
  // CHECK:  %0 = kgen.call @simple(%arg0) : (index) -> index
  %0 = kgen.call @simple(%arg, %arg) : (index, index) -> index
  hlcf.return %0: index
}

// -----

// COM: simple dead argument due to callee's argument being dead.
// CHECK-LABEL: kgen.func @f_dead_arg(%arg0: index) -> index
kgen.func @f_dead_arg(%dead_arg: !kgen.scalar<f32>, %live_arg: index) -> index {
  // CHECK: [[V0:%.*]] = kgen.call @g_dead_arg() : () -> index
  %0 = kgen.call @g_dead_arg(%dead_arg): (!kgen.scalar<f32>) -> index
  %1 = index.add %0, %live_arg
  hlcf.return %1: index
}

// CHECK-LABEL: kgen.func @g_dead_arg() -> index {
kgen.func @g_dead_arg(%dead_arg: !kgen.scalar<f32>) -> index {
  %0 = index.constant 0
  hlcf.return %0: index
}

// CHECK-LABEL: kgen.func export @h_dead_arg(%arg0: index) -> index {
kgen.func export @h_dead_arg(%arg: index) -> index {
  // CHECK: [[V0:%.*]] = kgen.call @g_dead_arg() : () -> index
  %0 = kgen.call @g_dead_arg(%arg) : (index) -> index
  // CHECK: [[V1:%.*]] = kgen.call @f_dead_arg(%arg0) : (index) -> index
  %1 = kgen.call @f_dead_arg(%arg, %arg) : (index, index) -> index
  %2 = index.add %0, %1
  hlcf.return %2: index
}

// -----

// COM: f has dead_arg that reaches return/call through operations.
// CHECK-LABEL: kgen.func @f_dead_arg1() -> index {
kgen.func @f_dead_arg1(%dead_arg: index) -> index {
  %0 = index.constant 0
  %1 = index.add %dead_arg, %0
  // CHECK: [[V0:%.*]] = kgen.call @g_dead_arg1() : () -> index
  %2 = kgen.call @g_dead_arg1(%1): (index) -> index
  hlcf.return %2: index
}

// CHECK-LABEL: kgen.func @g_dead_arg1() -> index {
kgen.func @g_dead_arg1(%dead_arg: index) -> index {
  %0 = index.constant 0
  hlcf.return %0: index
}

// CHECK-LABEL: kgen.func export @h_dead1(%arg0: index) -> index {
kgen.func export @h_dead1(%arg: index) -> index {
  // CHECK: [[V0:%.*]] = kgen.call @g_dead_arg1() : () -> index
  %0 = kgen.call @g_dead_arg1(%arg) : (index) -> index
  hlcf.return %0: index
}

// -----

// COM: There is reference to f_maybe_live that is not a kgen.call.
// COM: Mark it as live so that we don't mess up with the API for things like kgen.call_indirect.
// CHECK-LABEL: kgen.func @f_maybe_live(%arg0: index, %arg1: index) -> index {
kgen.func @f_maybe_live(%arg0: index, %arg1: index) -> index {
  hlcf.return %arg1: index
}

kgen.func @f_reference() {
  %0 = kgen.param.constant: (index imm, index imm) -> index = <@f_maybe_live>
  hlcf.return
}

// -----

// COM: Don't do anything for kgen.create_func_ptr's callee.
// CHECK-LABEL: kgen.func @closure_callee(%arg0: index, %arg1: index) -> index
 kgen.func @closure_callee(%arg0: index, %arg1: index) -> index {
   hlcf.return %arg1: index
 }

 kgen.func @closure_caller() -> index {
   %idx0 = index.constant 0
   %0 = kgen.create_func_ptr[(index, index) -> index: @closure_callee]()
   %1 = kgen.call_indirect %0(%idx0, %idx0) : (index, index) -> index
   hlcf.return %1: index
 }

// -----

// CHECK-LABEL: kgen.func @test_correctly_handle_pure_ops_callee(%arg0: !pop.array<2, scalar<index>>)
kgen.func @test_correctly_handle_pure_ops_callee(%arg0: !pop.array<2, scalar<index>>, %arg1: !kgen.scalar<index>, %arg2: index) {
  %0 = pop.array.get %arg0[1] : !pop.array<2, scalar<index>>
  %1 = pop.cast_to_builtin %0 : !kgen.scalar<index> to index
  %stack = pop.stack_allocation 1 x index marked
  pop.store %1, %stack : !kgen.pointer<index>
  hlcf.return
}

// CHECK-LABEL: kgen.func @test_correctly_handle_pure_ops(%arg0: index, %arg1: !kgen.scalar<index>) {
kgen.func @test_correctly_handle_pure_ops(%arg0: index, %arg1: !kgen.scalar<index>) {
  %0 = index.add %arg0, %arg0
  %1 = index.add %0, %arg0
  %3 = pop.cast_from_builtin %1 : index to !kgen.scalar<index>
  %2 = index.add %1, %0
  %4 = pop.array.create [%3, %arg1] : !pop.array<2, scalar<index>>
  kgen.call @test_correctly_handle_pure_ops_callee(%4, %arg1, %2) : (!pop.array<2, scalar<index>>, !kgen.scalar<index>, index) -> ()
  hlcf.return
}

// -----

// COM: An argument passed to an external callee stays live: the callee has no
// COM: call graph edge, so its argument liveness is unknowable.
kgen.func @external_callee(%arg0: index) -> index {
  hlcf.unreachable
} <external>

// CHECK-LABEL: kgen.func @calls_external(%arg0: index) -> index {
kgen.func @calls_external(%dead_arg: index, %live_arg: index) -> index {
  // CHECK: kgen.call @external_callee(%arg0) : (index) -> index
  %0 = kgen.call @external_callee(%live_arg) : (index) -> index
  hlcf.return %0: index
}

// -----

// COM: Each surviving argument keeps its own entry, not a neighbour's. The
// COM: dead arguments bracket the live ones, so the survivors are entries 1
// COM: and 3 and any off-by-one picks up a `{}`.
// CHECK-LABEL: kgen.func @arg_metadata_follows_live_args(%arg0: index, %arg1: index) -> index
// CHECK-SAME: {{.*}}fnArgAttrs = [{llvm.noalias}, {nvvm.grid_constant}]
kgen.func @arg_metadata_follows_live_args(
  %dead_first: !kgen.scalar<f32>,
  %live_first: index,
  %dead_last: !kgen.scalar<f32>,
  %live_last: index
) -> index <fnArgAttrs = [{}, {llvm.noalias = unit}, {}, {nvvm.grid_constant = unit}]> {
  %0 = index.add %live_first, %live_last
  hlcf.return %0: index
}

// CHECK-LABEL: kgen.func export @calls_arg_metadata_follows_live_args
kgen.func export @calls_arg_metadata_follows_live_args(%arg: index) -> index {
  %0 = kgen.call @arg_metadata_follows_live_args(%arg, %arg, %arg, %arg) : (index, index, index, index) -> index
  hlcf.return %0: index
}

// -----

// COM: A dead argument that flows only into pure ops whose final result is
// COM: dead (never used) must not crash the pass. The value is not provably
// COM: live, so the argument and the dead pure op are removed.
// CHECK-LABEL: kgen.func @dead_end_pure_chain() -> index
kgen.func @dead_end_pure_chain(%dead_arg: index) -> index {
  %0 = index.add %dead_arg, %dead_arg
  %1 = index.constant 0
  hlcf.return %1: index
}

// CHECK-LABEL: kgen.func export @calls_dead_end_pure_chain
kgen.func export @calls_dead_end_pure_chain(%arg: index) -> index {
  // CHECK: kgen.call @dead_end_pure_chain() : () -> index
  %0 = kgen.call @dead_end_pure_chain(%arg) : (index) -> index
  hlcf.return %0: index
}

// -----

// COM: %arg reaches both operands of the call to @two_args, through %1 and %2.
// COM: Only the second argument of @two_args is used, so the pass keeps %arg.
// COM: The call to @drops_arg leaves a use of %0 to check when `surveyUse`
// COM: reaches the call to @two_args through %2. With no use left,
// COM: `surveyUse` returns at a call before it checks its visited operations.
// CHECK-LABEL: kgen.func @two_args(%arg0: index) -> index
kgen.func @two_args(%dead: index, %live: index) -> index {
  hlcf.return %live : index
}

// CHECK-LABEL: kgen.func @drops_arg()
kgen.func @drops_arg(%dead: index) {
  hlcf.return
}

// CHECK-LABEL: kgen.func @reaches_two_operands(%arg0: index)
kgen.func @reaches_two_operands(%arg: index) {
  %c1 = index.constant 1
  // CHECK: [[V0:%.*]] = index.add %arg0
  %0 = index.add %arg, %c1
  %1 = index.add %0, %c1
  // CHECK: [[V2:%.*]] = index.mul [[V0]]
  %2 = index.mul %0, %c1
  // CHECK: kgen.call @two_args([[V2]]) : (index) -> index
  %3 = kgen.call @two_args(%1, %2) : (index, index) -> index
  // CHECK: kgen.call @drops_arg() : () -> ()
  kgen.call @drops_arg(%0) : (index) -> ()
  hlcf.return
}

kgen.func export @calls_reaches_two_operands(%arg: index) {
  kgen.call @reaches_two_operands(%arg) : (index) -> ()
  hlcf.return
}
