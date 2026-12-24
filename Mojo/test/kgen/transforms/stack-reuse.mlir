// The --kgen-stack-reuse-promote-to-global-threshold flag is only registered
// in !MODULAR_PRODUCTION builds (see Mojo/include/Mojo/ToolCommon/CLOptions.h).
// UNSUPPORTED: production
// RUN: kgen-opt %s -stack-reuse -split-input-file --kgen-stack-reuse-promote-to-global-threshold=16 | FileCheck %s

// CHECK-LABEL: @two_overlapping
kgen.func @two_overlapping(%arg0: index, %arg1: index) -> (index, index) {
  // CHECK-NEXT: %[[S0:.*]] = pop.stack_allocation
  // CHECK-NEXT: %[[S1:.*]] = pop.stack_allocation
  %s0 = pop.stack_allocation 1 x index
  %s1 = pop.stack_allocation 1 x index
  pop.store %arg0, %s0 : !kgen.pointer<index>
  pop.store %arg1, %s1 : !kgen.pointer<index>

  // CHECK-NOT: pop.stack_allocation
  %s2 = pop.stack_allocation 1 x index
  pop.store %arg0, %s2 : !kgen.pointer<index>
  // CHECK: %[[V0:.*]] = pop.load %[[S0]]
  %v0 = pop.load %s2 : !kgen.pointer<index>
  pop.store %arg1, %s2 : !kgen.pointer<index>
  // CHECK: %[[V1:.*]] = pop.load %[[S1]]
  %v1 = pop.load %s2 : !kgen.pointer<index>
  // CHECK: return %[[V0]], %[[V1]]
  hlcf.return %v0, %v1 : index, index
}

// CHECK-LABEL: @load_through_reused_copy
kgen.func @load_through_reused_copy(%arg: index) -> index {
  // CHECK-NEXT: %[[ORIGINAL:.*]] = pop.stack_allocation
  // CHECK-NOT: pop.stack_allocation
  %original = pop.stack_allocation 1 x index
  %copy = pop.stack_allocation 1 x index
  %next = pop.stack_allocation 1 x index
  pop.store %arg, %original : !kgen.pointer<index>
  pop.store %arg, %copy : !kgen.pointer<index>
  %v = pop.load %copy : !kgen.pointer<index>
  pop.store %v, %next : !kgen.pointer<index>
  // CHECK: pop.load %[[ORIGINAL]]
  // CHECK: %[[RESULT:.*]] = pop.load %[[ORIGINAL]]
  %result = pop.load %next : !kgen.pointer<index>
  // CHECK-NEXT: return %[[RESULT]]
  hlcf.return %result : index
}

// CHECK-LABEL: @control_flow_if
kgen.func @control_flow_if(%arg0: index, %arg1: index, %arg2: !kgen.scalar<bool>) -> index {
  // CHECK-NEXT: %[[S0:.*]] = pop.stack_allocation
  // CHECK-NOT: pop.stack_allocation
  %s0 = pop.stack_allocation 1 x index
  %s1 = pop.stack_allocation 1 x index

  pop.store %arg0, %s0 : !kgen.pointer<index>
  // CHECK: hlcf.if
  %if = hlcf.if %arg2 -> index {
    // CHECK-NEXT: pop.load
    %0 = pop.load %s0 : !kgen.pointer<index>
    pop.store %0, %s1 : !kgen.pointer<index>
    // CHECK-NEXT: %[[V:.*]] = pop.load %[[S0]]
    %1 = pop.load %s1 : !kgen.pointer<index>
    // CHECK-NEXT: yield %[[V]]
    hlcf.yield %1 : index
  // CHECK: else
  } else {
    // CHECK-NEXT: pop.load
    %0 = pop.load %s0 : !kgen.pointer<index>
    pop.store %0, %s1 : !kgen.pointer<index>
    // CHECK-NEXT: %[[V:.*]] = pop.load %[[S0]]
    %1 = pop.load %s1 : !kgen.pointer<index>
    // CHECK-NEXT: yield %[[V]]
    hlcf.yield %1 : index
  }
  // CHECK: pop.load
  %0 = pop.load %s0 : !kgen.pointer<index>
  pop.store %0, %s1 : !kgen.pointer<index>
  // CHECK-NEXT: %[[V:.*]] = pop.load %[[S0]]
  %1 = pop.load %s1 : !kgen.pointer<index>
  // CHECK-NEXT: return %[[V]]
  hlcf.return %1 : index
}

// CHECK-LABEL: @control_flow_if_lifetime
kgen.func @control_flow_if_lifetime(%arg0: index, %arg1: index, %arg2: !kgen.scalar<bool>) -> index {
  // CHECK-NEXT: %[[S0:.*]] = pop.stack_allocation
  // CHECK-NEXT: pop.stack_alloc.lifetime.start(%[[S0]])
  // CHECK-NOT: pop.stack_allocation
  %s0 = pop.stack_allocation 1 x index marked
  pop.stack_alloc.lifetime.start(%s0) : !kgen.pointer<index>
  %s1 = pop.stack_allocation 1 x index marked
  pop.stack_alloc.lifetime.start(%s1) : !kgen.pointer<index>

  pop.store %arg0, %s0 : !kgen.pointer<index>
  // CHECK: hlcf.if
  %if = hlcf.if %arg2 -> index {
    // CHECK-NEXT: pop.load
    %0 = pop.load %s0 : !kgen.pointer<index>
    pop.store %0, %s1 : !kgen.pointer<index>
    // CHECK-NEXT: %[[V:.*]] = pop.load %[[S0]]
    %1 = pop.load %s1 : !kgen.pointer<index>
    // CHECK-NEXT: yield %[[V]]
    hlcf.yield %1 : index
  // CHECK: else
  } else {
    // CHECK-NEXT: pop.load
    %0 = pop.load %s0 : !kgen.pointer<index>
    pop.store %0, %s1 : !kgen.pointer<index>
    // CHECK-NEXT: %[[V:.*]] = pop.load %[[S0]]
    %1 = pop.load %s1 : !kgen.pointer<index>
    // CHECK-NEXT: yield %[[V]]
    hlcf.yield %1 : index
  }
  // CHECK: pop.load
  %0 = pop.load %s0 : !kgen.pointer<index>
  pop.store %0, %s1 : !kgen.pointer<index>
  // CHECK-NEXT: %[[V:.*]] = pop.load %[[S0]]
  %1 = pop.load %s1 : !kgen.pointer<index>
  // CHECK-NEXT: pop.stack_alloc.lifetime.end(%[[S0]])
  // CHECK-NOT: pop.stack_alloc.lifetime.end(%[[S1]])
  pop.stack_alloc.lifetime.end(%s0) : !kgen.pointer<index>
  pop.stack_alloc.lifetime.end(%s1) : !kgen.pointer<index>
  // CHECK-NEXT: return %[[V]]
  hlcf.return %1 : index
}

// The lifetime of %s0 ends on both paths through the `hlcf.if`, so the load of
// %s1 must not read %s0 even though both hold %arg0.
// CHECK-LABEL: @lifetime_ends_in_branches
kgen.func @lifetime_ends_in_branches(%arg0: index, %arg1: !kgen.scalar<bool>) -> (index, index) {
  // CHECK-NEXT: %[[S0:.*]] = pop.stack_allocation
  %s0 = pop.stack_allocation 1 x index marked
  pop.stack_alloc.lifetime.start(%s0) : !kgen.pointer<index>
  pop.store %arg0, %s0 : !kgen.pointer<index>
  // CHECK: pop.load %[[S0]]
  %0 = pop.load %s0 : !kgen.pointer<index>
  // CHECK: hlcf.if
  hlcf.if %arg1 {
    pop.stack_alloc.lifetime.end(%s0) : !kgen.pointer<index>
    hlcf.yield
  } else {
    pop.stack_alloc.lifetime.end(%s0) : !kgen.pointer<index>
    hlcf.yield
  }
  // CHECK: %[[S1:.*]] = pop.stack_allocation
  %s1 = pop.stack_allocation 1 x index marked
  pop.stack_alloc.lifetime.start(%s1) : !kgen.pointer<index>
  pop.store %arg0, %s1 : !kgen.pointer<index>
  // CHECK: pop.load %[[S1]]
  %1 = pop.load %s1 : !kgen.pointer<index>
  pop.stack_alloc.lifetime.end(%s1) : !kgen.pointer<index>
  hlcf.return %0, %1 : index, index
}

// The lifetime of %s0 ends before the load of %s1. Both allocations come first,
// so the end does not dominate %s1 itself.
// CHECK-LABEL: @lifetime_ends_before_load
kgen.func @lifetime_ends_before_load(%arg0: index) -> (index, index) {
  // CHECK-NEXT: %[[S0:.*]] = pop.stack_allocation
  // CHECK-NEXT: %[[S1:.*]] = pop.stack_allocation
  %s0 = pop.stack_allocation 1 x index marked
  %s1 = pop.stack_allocation 1 x index marked
  pop.stack_alloc.lifetime.start(%s0) : !kgen.pointer<index>
  pop.store %arg0, %s0 : !kgen.pointer<index>
  // CHECK: pop.load %[[S0]]
  %0 = pop.load %s0 : !kgen.pointer<index>
  pop.stack_alloc.lifetime.end(%s0) : !kgen.pointer<index>
  pop.stack_alloc.lifetime.start(%s1) : !kgen.pointer<index>
  pop.store %arg0, %s1 : !kgen.pointer<index>
  // CHECK: pop.load %[[S1]]
  %1 = pop.load %s1 : !kgen.pointer<index>
  pop.stack_alloc.lifetime.end(%s1) : !kgen.pointer<index>
  hlcf.return %0, %1 : index, index
}

// %s0 holds %arg0 from before the loop, and its lifetime ends after the load in
// the loop body. On the next iteration, that end has executed before the load.
// CHECK-LABEL: @lifetime_ends_later_in_loop
kgen.func @lifetime_ends_later_in_loop(%arg0: index) {
  // CHECK-NEXT: %[[S0:.*]] = pop.stack_allocation
  // CHECK-NEXT: %[[S1:.*]] = pop.stack_allocation
  %s0 = pop.stack_allocation 1 x index marked
  %s1 = pop.stack_allocation 1 x index marked
  pop.stack_alloc.lifetime.start(%s0) : !kgen.pointer<index>
  pop.store %arg0, %s0 : !kgen.pointer<index>
  // CHECK: pop.load %[[S0]]
  %0 = pop.load %s0 : !kgen.pointer<index>
  // CHECK: hlcf.loop
  hlcf.loop {
    pop.stack_alloc.lifetime.start(%s1) : !kgen.pointer<index>
    pop.store %arg0, %s1 : !kgen.pointer<index>
    // CHECK: pop.load %[[S1]]
    %1 = pop.load %s1 : !kgen.pointer<index>
    pop.stack_alloc.lifetime.end(%s1) : !kgen.pointer<index>
    pop.stack_alloc.lifetime.end(%s0) : !kgen.pointer<index>
    hlcf.continue
  }
  hlcf.return
}

// %s0 is stored to in each iteration before the load, so its lifetime end in
// the previous iteration does not prevent the reuse.
// CHECK-LABEL: @lifetime_restarts_in_loop
kgen.func @lifetime_restarts_in_loop(%arg0: index) {
  // CHECK-NEXT: %[[S0:.*]] = pop.stack_allocation
  // CHECK-NOT: pop.stack_allocation
  %s0 = pop.stack_allocation 1 x index marked
  %s1 = pop.stack_allocation 1 x index marked
  // CHECK: hlcf.loop
  hlcf.loop {
    pop.stack_alloc.lifetime.start(%s0) : !kgen.pointer<index>
    pop.store %arg0, %s0 : !kgen.pointer<index>
    // CHECK: pop.load %[[S0]]
    %0 = pop.load %s0 : !kgen.pointer<index>
    pop.stack_alloc.lifetime.start(%s1) : !kgen.pointer<index>
    pop.store %arg0, %s1 : !kgen.pointer<index>
    // CHECK: pop.load %[[S0]]
    %1 = pop.load %s1 : !kgen.pointer<index>
    pop.stack_alloc.lifetime.end(%s1) : !kgen.pointer<index>
    pop.stack_alloc.lifetime.end(%s0) : !kgen.pointer<index>
    hlcf.continue
  }
  hlcf.return
}

// The lifetime of %s0 ends in an elif condition, which runs before the
// following arm, so the load of %s1 in that arm must not read %s0.
// CHECK-LABEL: @lifetime_ends_in_elif_condition
kgen.func @lifetime_ends_in_elif_condition(%arg0: index, %arg1: !kgen.scalar<bool>, %arg2: !kgen.scalar<bool>) -> index {
  // CHECK-NEXT: %[[S0:.*]] = pop.stack_allocation
  // CHECK-NEXT: %[[S1:.*]] = pop.stack_allocation
  %s0 = pop.stack_allocation 1 x index marked
  %s1 = pop.stack_allocation 1 x index marked
  pop.stack_alloc.lifetime.start(%s0) : !kgen.pointer<index>
  pop.store %arg0, %s0 : !kgen.pointer<index>
  %if = hlcf.if %arg1 -> index {
    // CHECK: pop.load %[[S0]]
    %0 = pop.load %s0 : !kgen.pointer<index>
    pop.stack_alloc.lifetime.end(%s0) : !kgen.pointer<index>
    hlcf.yield %0 : index
  } else {
    pop.stack_alloc.lifetime.end(%s0) : !kgen.pointer<index>
    hlcf.if.elifcond.yield %arg2
  } then {
    pop.stack_alloc.lifetime.start(%s1) : !kgen.pointer<index>
    pop.store %arg0, %s1 : !kgen.pointer<index>
    // CHECK: pop.load %[[S1]]
    %0 = pop.load %s1 : !kgen.pointer<index>
    pop.stack_alloc.lifetime.end(%s1) : !kgen.pointer<index>
    hlcf.yield %0 : index
  } else {
    hlcf.yield %arg0 : index
  }
  hlcf.return %if : index
}

// %s0 is stored to in the outer loop but not the inner one, and its lifetime
// ends after the load in the inner loop body. On the next inner iteration, that
// end has executed before the load.
// CHECK-LABEL: @lifetime_ends_later_in_inner_loop
kgen.func @lifetime_ends_later_in_inner_loop(%arg0: index) {
  // CHECK-NEXT: %[[S0:.*]] = pop.stack_allocation
  // CHECK-NEXT: %[[S1:.*]] = pop.stack_allocation
  %s0 = pop.stack_allocation 1 x index marked
  %s1 = pop.stack_allocation 1 x index marked
  // CHECK: hlcf.loop
  hlcf.loop {
    pop.stack_alloc.lifetime.start(%s0) : !kgen.pointer<index>
    pop.store %arg0, %s0 : !kgen.pointer<index>
    // CHECK: pop.load %[[S0]]
    %0 = pop.load %s0 : !kgen.pointer<index>
    // CHECK: hlcf.loop
    hlcf.loop {
      pop.stack_alloc.lifetime.start(%s1) : !kgen.pointer<index>
      pop.store %arg0, %s1 : !kgen.pointer<index>
      // CHECK: pop.load %[[S1]]
      %1 = pop.load %s1 : !kgen.pointer<index>
      pop.stack_alloc.lifetime.end(%s1) : !kgen.pointer<index>
      pop.stack_alloc.lifetime.end(%s0) : !kgen.pointer<index>
      hlcf.continue
    }
    hlcf.continue
  }
  hlcf.return
}

// CHECK-LABEL: @loop_and_gep
kgen.func @loop_and_gep(%arg0: !pop.array<2, index>, %arg1: index) {
  // CHECK-NEXT: %[[S0:.*]] = pop.stack_allocation
  %s0 = pop.stack_allocation 1 x !pop.array<2, index>
  pop.store %arg0, %s0 : !kgen.pointer<array<2, index>>
  // CHECK: hlcf.loop
  hlcf.loop {
    %0 = pop.load %s0 : !kgen.pointer<array<2, index>>
    // CHECK-NOT: pop.stack_allocation
    %s1 = pop.stack_allocation 1 x !pop.array<2, index>
    pop.store %0, %s1 : !kgen.pointer<array<2, index>>
    // CHECK: %[[GEP:.*]] = pop.array.gep %[[S0]][%{{[^]]+}}]
    %gepidx1 = pop.cast_from_builtin %arg1 : index to !kgen.scalar<index>
    %1 = pop.array.gep %s1[%gepidx1] : <array<2, index>>
    // CHECK-NEXT: pop.load %[[GEP]]
    %2 = pop.load %1 : !kgen.pointer<index>
    hlcf.continue
  }
  // CHECK: pop.load
  %0 = pop.load %s0 : !kgen.pointer<array<2, index>>
  // CHECK-NOT: pop.stack_allocation
  %s1 = pop.stack_allocation 1 x !pop.array<2, index>
  pop.store %0, %s1 : !kgen.pointer<array<2, index>>
  // CHECK: %[[GEP:.*]] = pop.array.gep %[[S0]][%{{[^]]+}}]
  %gepidx2 = pop.cast_from_builtin %arg1 : index to !kgen.scalar<index>
  %1 = pop.array.gep %s1[%gepidx2] : <array<2, index>>
  // CHECK-NEXT: pop.load %[[GEP]]
  %2 = pop.load %1 : !kgen.pointer<index>
  hlcf.return
}

// CHECK-LABEL: @gep_reconstruct
kgen.func @gep_reconstruct(%arg0: !pop.array<2, index>, %arg1: !pop.array<2, index>) -> (index, index) {
  %idx0 = kgen.param.constant: scalar<index> = <0>

  // CHECK: %[[S0:.*]] = pop.stack_allocation
  %s0 = pop.stack_allocation 1 x !pop.array<2, index>
  // CHECK-NEXT: %[[S1:.*]] = pop.stack_allocation
  %s1 = pop.stack_allocation 1 x !pop.array<2, index>

  pop.store %arg0, %s0 : !kgen.pointer<array<2, index>>
  pop.store %arg1, %s1 : !kgen.pointer<array<2, index>>

  // CHECK-NOT: pop.stack_allocation
  %s2 = pop.stack_allocation 1 x !pop.array<2, index>
  %gep = pop.array.gep %s2[%idx0] : <array<2, index>>

  pop.store %arg0, %s2 : !kgen.pointer<array<2, index>>
  // CHECK: %[[GEP0:.*]] = pop.array.gep %[[S0]][%{{[^]]+}}]
  // CHECK-NEXT: %[[R0:.*]] = pop.load %[[GEP0]]
  %r0 = pop.load %gep : !kgen.pointer<index>
  pop.store %arg1, %s2 : !kgen.pointer<array<2, index>>
  // CHECK: %[[GEP1:.*]] = pop.array.gep %[[S1]][%{{[^]]+}}]
  // CHECK-NEXT: %[[R1:.*]] = pop.load %[[GEP1]]
  %r1 = pop.load %gep : !kgen.pointer<index>

  // CHECK-NEXT: return %[[R0]], %[[R1]]
  hlcf.return %r0, %r1 : index, index
}

// CHECK-LABEL: @gep_reconstruct_lifetime(
kgen.func @gep_reconstruct_lifetime(%arg0: !pop.array<2, index>, %arg1: !pop.array<2, index>) -> (index, index) {
  %idx0 = kgen.param.constant: scalar<index> = <0>

  // CHECK: %[[S0:.*]] = pop.stack_allocation
  // CHECK-NEXT: %[[S1:.*]] = pop.stack_allocation
  // CHECK-NEXT: pop.stack_alloc.lifetime.start(%[[S1]])
  // CHECK-NEXT: pop.stack_alloc.lifetime.start(%[[S0]])
  // CHECK-NEXT: pop.store %arg0, %[[S0]]
  // CHECK-NEXT: pop.store %arg1, %[[S1]]
  // CHECK-NEXT: %[[GEP0:.*]] = pop.array.gep %[[S0]][%{{[^]]+}}]
  // CHECK-NEXT: %[[R0:.*]] = pop.load %[[GEP0]]
  // CHECK-NEXT: %[[GEP1:.*]] = pop.array.gep %[[S1]][%{{[^]]+}}]
  // CHECK-NEXT: %[[R1:.*]] = pop.load %[[GEP1]]
  // CHECK-NEXT: pop.stack_alloc.lifetime.end(%[[S1]])
  // CHECK-NEXT: pop.stack_alloc.lifetime.end(%[[S0]])
  // CHECK-NEXT: return %[[R0]], %[[R1]]
  %s0 = pop.stack_allocation 1 x !pop.array<2, index> marked
  %s1 = pop.stack_allocation 1 x !pop.array<2, index> marked
  pop.stack_alloc.lifetime.start(%s1) : !kgen.pointer<array<2, index>>
  pop.stack_alloc.lifetime.start(%s0) : !kgen.pointer<array<2, index>>
  pop.store %arg0, %s0 : !kgen.pointer<array<2, index>>
  pop.store %arg1, %s1 : !kgen.pointer<array<2, index>>
  %s2 = pop.stack_allocation 1 x !pop.array<2, index>
  %gep = pop.array.gep %s2[%idx0] : <array<2, index>>
  pop.store %arg0, %s2 : !kgen.pointer<array<2, index>>
  %r0 = pop.load %gep : !kgen.pointer<index>
  pop.store %arg1, %s2 : !kgen.pointer<array<2, index>>
  %r1 = pop.load %gep : !kgen.pointer<index>
  pop.stack_alloc.lifetime.end(%s1) : !kgen.pointer<array<2, index>>
  pop.stack_alloc.lifetime.end(%s0) : !kgen.pointer<array<2, index>>
  hlcf.return %r0, %r1 : index, index
}

// CHECK-LABEL: @gep_reconstruct_lifetime_fullymixed(
kgen.func @gep_reconstruct_lifetime_fullymixed(%arg0: !pop.array<2, index>, %arg1: !pop.array<2, index>) -> (index, index) {
  %idx0 = kgen.param.constant: scalar<index> = <0>

  // CHECK: %[[S0:.*]] = pop.stack_allocation
  // CHECK: %[[S1:.*]] = pop.stack_allocation
  // CHECK-NEXT: pop.stack_alloc.lifetime.start(%[[S1]])
  // CHECK-NEXT: pop.stack_alloc.lifetime.start(%[[S0]])
  // CHECK-NEXT: pop.store %arg0, %[[S0]]
  // CHECK-NEXT: pop.store %arg1, %[[S1]]
  // CHECK-NEXT: %[[GEP:.*]] = pop.array.gep %[[S0]][%{{[^]]+}}]
  // CHECK-NEXT: %[[R0:.*]] = pop.load %[[GEP]]
  // CHECK-NEXT: %[[GEP:.*]] = pop.array.gep %[[S1]][%{{[^]]+}}]
  // CHECK-NEXT: %[[R1:.*]] = pop.load %[[GEP]]
  // CHECK-NEXT: pop.stack_alloc.lifetime.end(%[[S1]])
  // CHECK-NEXT: pop.stack_alloc.lifetime.end(%[[S0]])
  // CHECK-NEXT: return %[[R0]], %[[R1]]
  %s0 = pop.stack_allocation 1 x !pop.array<2, index> marked
  %s1 = pop.stack_allocation 1 x !pop.array<2, index> marked
  %s2 = pop.stack_allocation 1 x !pop.array<2, index>
  pop.stack_alloc.lifetime.start(%s1) : !kgen.pointer<array<2, index>>
  pop.stack_alloc.lifetime.start(%s0) : !kgen.pointer<array<2, index>>
  pop.store %arg0, %s0 : !kgen.pointer<array<2, index>>
  pop.store %arg1, %s1 : !kgen.pointer<array<2, index>>
  %gep = pop.array.gep %s2[%idx0] : <array<2, index>>
  pop.store %arg0, %s2 : !kgen.pointer<array<2, index>>
  %r0 = pop.load %gep : !kgen.pointer<index>
  pop.store %arg1, %s2 : !kgen.pointer<array<2, index>>
  %r1 = pop.load %gep : !kgen.pointer<index>
  pop.stack_alloc.lifetime.end(%s1) : !kgen.pointer<array<2, index>>
  pop.stack_alloc.lifetime.end(%s0) : !kgen.pointer<array<2, index>>
  hlcf.return %r0, %r1 : index, index
}

// CHECK-LABEL: @no_alloc_users
kgen.func @no_alloc_users() {
  hlcf.loop {
    hlcf.break
  }
  hlcf.return
}

// CHECK-LABEL: @use_in_region
kgen.func @use_in_region(%arg0 : index) {
  // CHECK-NEXT: %0 = pop.stack_allocation
  %0 = pop.stack_allocation 1 x index
  // CHECK-NOT: pop.stack_allocation
  %1 = pop.stack_allocation 1 x index
  // CHECK-NEXT: pop.store %arg0, %0
  pop.store %arg0, %0 : !kgen.pointer<index>
  pop.store %arg0, %1 : !kgen.pointer<index>
  // CHECK-NEXT: hlcf.loop
  hlcf.loop {
    // CHECK-NEXT: pop.load %0
    %2 = pop.load %1 : !kgen.pointer<index>
    // CHECK-NEXT: pop.load %0
    %3 = pop.load %0 : !kgen.pointer<index>
    // CHECK-NEXT: hlcf.break
    hlcf.break
  }
  hlcf.return
}

// CHECK-LABEL: @copy_elision_alias
// TODO(#22921): The pass should be able to elide this. Just make sure it
// doesn't crash for now.
kgen.func @copy_elision_alias() {
  %0 = pop.stack_allocation 1 x struct<(struct<(index)>)>
  %1 = kgen.struct.gep %0[0] : <struct<(struct<(index)>)>>
  %2 = pop.load %1 : !kgen.pointer<struct<(index)>>
  %3 = pop.stack_allocation 1 x struct<(index)>
  pop.store %2, %3 : !kgen.pointer<struct<(index)>>
  pop.load %3 : !kgen.pointer<struct<(index)>>
  hlcf.return
}

// CHECK-LABEL: @function_boundary
kgen.func @function_boundary(%arg0: index) -> index {
  // CHECK: [[S0:%.*]] = pop.stack_allocation
  %0 = pop.stack_allocation 1 x index
  pop.store %arg0, %0 : !kgen.pointer<index>
  %1 = pop.stack_allocation 1 x index
  pop.store %arg0, %1 : !kgen.pointer<index>
  // CHECK: co.execute
  co.execute : index {
    // CHECK: [[S1:%.*]] = pop.stack_allocation
    %3 = pop.stack_allocation 1 x index
    pop.store %arg0, %3 : !kgen.pointer<index>
    %4 = pop.stack_allocation 1 x index
    pop.store %arg0, %4 : !kgen.pointer<index>
    // CHECK: [[R1:%.*]] = pop.load [[S1]]
    %5 = pop.load %4 : !kgen.pointer<index>
    // CHECK-NEXT: return [[R1]]
    hlcf.return %5 : index
  }
  // CHECK: [[R0:%.*]] = pop.load [[S0]]
  %2 = pop.load %1 : !kgen.pointer<index>
  // CHECK-NEXT: return [[R0]]
  hlcf.return %2 : index
}

// -----

module attributes {M.target_info = #M.target<triple="", arch="", features="", data_layout="">} {
  // CHECK-LABEL: @large_constant_promotion
  kgen.func @large_constant_promotion(%arg0: index) -> () {
      // CHECK-NEXT: %[[GC:.*]] = pop.global_constant: array<2, struct<(scalar<ui64>, scalar<ui64>)>> = <[{ 0, 1 }, { 2, 3 }]>
      // CHECK: %[[GEP:.*]] = pop.array.gep %[[GC]][%{{[^]]+}}] : <array<2, struct<(scalar<ui64>, scalar<ui64>)>>>
      // CHECK: %[[LD:.*]] = pop.load %[[GEP]] : !kgen.pointer<struct<(scalar<ui64>, scalar<ui64>)>>
      // CHECK-NEXT: hlcf.return
      %array = kgen.param.constant: array<2, struct<(scalar<ui64>, scalar<ui64>)>> = <[{ 0, 1 }, { 2, 3 }]>
      %21 = pop.stack_allocation 1 x array<2, struct<(scalar<ui64>, scalar<ui64>)>> marked
      pop.stack_alloc.lifetime.start(%21) : !kgen.pointer<array<2, struct<(scalar<ui64>, scalar<ui64>)>>>
      pop.store %array, %21 : !kgen.pointer<array<2, struct<(scalar<ui64>, scalar<ui64>)>>>
      %gepidx3 = pop.cast_from_builtin %arg0 : index to !kgen.scalar<index>
      %23 = pop.array.gep %21[%gepidx3] : <array<2, struct<(scalar<ui64>, scalar<ui64>)>>>
      %24 = pop.load %23 : !kgen.pointer<struct<(scalar<ui64>, scalar<ui64>)>>
      pop.stack_alloc.lifetime.end(%21) : !kgen.pointer<array<2, struct<(scalar<ui64>, scalar<ui64>)>>>
      hlcf.return
  }

  // Cannot convert the constant of strings into pop.global_constant
  // CHECK: @negative_large_constant_with_strings
  kgen.func @negative_large_constant_with_strings(%arg0: index) -> !kgen.string {
    // CHECK-NEXT: kgen.param.constant
    %array = kgen.param.constant: array<8, string> = <["0.0", "0.001953125", "0.00390625", "0.005859375", "0.0078125", "0.009765625", "0.01171875", "0.013671875"]>
    %3 = pop.stack_allocation 1 x array<8, string> marked
    pop.stack_alloc.lifetime.start(%3) : !kgen.pointer<array<8, string>>
    pop.store %array, %3 : !kgen.pointer<array<8, string>>
    %gepidx4 = pop.cast_from_builtin %arg0 : index to !kgen.scalar<index>
    %4 = pop.array.gep %3[%gepidx4] : <array<8, string>>
    %5 = pop.load %4 : !kgen.pointer<string>
    pop.stack_alloc.lifetime.end(%3) : !kgen.pointer<array<8, string>>
    hlcf.return %5 : !kgen.string
  }
}
