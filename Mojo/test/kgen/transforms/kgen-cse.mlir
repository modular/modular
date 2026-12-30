// A `pop.load` that reads back what a `pop.store` wrote is replaced by the
// stored value, over every operation in between that cannot write the object.
// RUN: kgen-opt -kgen-cse %s | FileCheck %s --check-prefixes=CHECK,DEFAULT
// RUN: kgen-opt -pass-pipeline='builtin.module(kgen.func(kgen-cse{walk-budget=6}))' %s | FileCheck %s --check-prefixes=CHECK,BUDGET

!S = !kgen.struct<(i64, i64)>

module attributes {M.target_info = #M.target<triple = "x86_64-unknown-linux-gnu", arch = "", features = "", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width = 128>} {

// A store to another allocation writes a distinct object, so the walk steps
// over it. The canonicalizer's peephole reaches only the previous operation
// and stops here.
// CHECK-LABEL: @forwards_over_a_distinct_store(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x struct<(i64, i64)>
// CHECK-NEXT:   %[[B:[a-z0-9]+]] = pop.stack_allocation 1 x struct<(i64, i64)>
// CHECK-NEXT:   %[[V:[a-z0-9]+]] = pop.load %arg0 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[V]], %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[V]], %[[B]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[V]], %arg1 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   hlcf.return
kgen.func @forwards_over_a_distinct_store(%in: !kgen.pointer<struct<(i64, i64)>>,
                                          %out: !kgen.pointer<struct<(i64, i64)>>) {
  %a = pop.stack_allocation 1 x !S
  %b = pop.stack_allocation 1 x !S
  %v = pop.load %in : !kgen.pointer<struct<(i64, i64)>>
  pop.store %v, %a : !kgen.pointer<struct<(i64, i64)>>
  pop.store %v, %b : !kgen.pointer<struct<(i64, i64)>>
  %w = pop.load %a : !kgen.pointer<struct<(i64, i64)>>
  pop.store %w, %out : !kgen.pointer<struct<(i64, i64)>>
  hlcf.return
}

// A store of the whole value fixes what the object holds whatever ran before
// it, so an escape ahead of the store does not reach the load.
// CHECK-LABEL: @forwards_past_an_escape(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x struct<(i64, i64)>
// CHECK-NEXT:   %[[P:[a-z0-9]+]] = pop.pointer.bitcast %[[A]] : !kgen.pointer<struct<(i64, i64)>> to !kgen.pointer<none>
// CHECK-NEXT:   kgen.call @opaque_sink(%[[P]]) : (!kgen.pointer<none>) -> ()
// CHECK-NEXT:   %[[V:[a-z0-9]+]] = pop.load %arg0 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[V]], %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[V]], %arg1 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   hlcf.return
kgen.func @forwards_past_an_escape(%in: !kgen.pointer<struct<(i64, i64)>>,
                                   %out: !kgen.pointer<struct<(i64, i64)>>) {
  %a = pop.stack_allocation 1 x !S
  %p = pop.pointer.bitcast %a : !kgen.pointer<struct<(i64, i64)>> to !kgen.pointer<none>
  kgen.call @opaque_sink(%p) : (!kgen.pointer<none>) -> ()
  %v = pop.load %in : !kgen.pointer<struct<(i64, i64)>>
  pop.store %v, %a : !kgen.pointer<struct<(i64, i64)>>
  %w = pop.load %a : !kgen.pointer<struct<(i64, i64)>>
  pop.store %w, %out : !kgen.pointer<struct<(i64, i64)>>
  hlcf.return
}

// A call reaches an allocation only through a pointer, and this one's address
// never left the operations the walk inverts.
// CHECK-LABEL: @forwards_over_a_call_that_cannot_reach_it(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x struct<(i64, i64)>
// CHECK-NEXT:   %[[V:[a-z0-9]+]] = pop.load %arg0 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[V]], %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   kgen.call @opaque_sink(%arg2) : (!kgen.pointer<none>) -> ()
// CHECK-NEXT:   pop.store %[[V]], %arg1 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   hlcf.return
kgen.func @forwards_over_a_call_that_cannot_reach_it(%in: !kgen.pointer<struct<(i64, i64)>>,
                                                     %out: !kgen.pointer<struct<(i64, i64)>>,
                                                     %q: !kgen.pointer<none>) {
  %a = pop.stack_allocation 1 x !S
  %v = pop.load %in : !kgen.pointer<struct<(i64, i64)>>
  pop.store %v, %a : !kgen.pointer<struct<(i64, i64)>>
  kgen.call @opaque_sink(%q) : (!kgen.pointer<none>) -> ()
  %w = pop.load %a : !kgen.pointer<struct<(i64, i64)>>
  pop.store %w, %out : !kgen.pointer<struct<(i64, i64)>>
  hlcf.return
}

// The address is out before the call runs, so the call may write the object.
// CHECK-LABEL: @stops_at_a_call_after_the_escape(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x struct<(i64, i64)>
// CHECK-NEXT:   %[[P:[a-z0-9]+]] = pop.pointer.bitcast %[[A]] : !kgen.pointer<struct<(i64, i64)>> to !kgen.pointer<none>
// CHECK-NEXT:   kgen.call @opaque_sink(%[[P]]) : (!kgen.pointer<none>) -> ()
// CHECK-NEXT:   %[[V:[a-z0-9]+]] = pop.load %arg0 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[V]], %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   kgen.call @opaque_sink(%[[P]]) : (!kgen.pointer<none>) -> ()
// CHECK-NEXT:   %[[W:[a-z0-9]+]] = pop.load %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[W]], %arg1 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   hlcf.return
kgen.func @stops_at_a_call_after_the_escape(%in: !kgen.pointer<struct<(i64, i64)>>,
                                            %out: !kgen.pointer<struct<(i64, i64)>>) {
  %a = pop.stack_allocation 1 x !S
  %p = pop.pointer.bitcast %a : !kgen.pointer<struct<(i64, i64)>> to !kgen.pointer<none>
  kgen.call @opaque_sink(%p) : (!kgen.pointer<none>) -> ()
  %v = pop.load %in : !kgen.pointer<struct<(i64, i64)>>
  pop.store %v, %a : !kgen.pointer<struct<(i64, i64)>>
  kgen.call @opaque_sink(%p) : (!kgen.pointer<none>) -> ()
  %w = pop.load %a : !kgen.pointer<struct<(i64, i64)>>
  pop.store %w, %out : !kgen.pointer<struct<(i64, i64)>>
  hlcf.return
}

// Distinctness reads the object, not the offset, so a store to a field of the
// allocation ends the walk.
// CHECK-LABEL: @stops_at_a_store_to_a_field(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x struct<(i64, i64)>
// CHECK-NEXT:   %[[V:[a-z0-9]+]] = pop.load %arg0 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[V]], %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   %[[F:[a-z0-9]+]] = kgen.struct.gep %[[A]][1] : <struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %arg2, %[[F]] : !kgen.pointer<i64>
// CHECK-NEXT:   %[[W:[a-z0-9]+]] = pop.load %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[W]], %arg1 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   hlcf.return
kgen.func @stops_at_a_store_to_a_field(%in: !kgen.pointer<struct<(i64, i64)>>,
                                       %out: !kgen.pointer<struct<(i64, i64)>>,
                                       %x: i64) {
  %a = pop.stack_allocation 1 x !S
  %v = pop.load %in : !kgen.pointer<struct<(i64, i64)>>
  pop.store %v, %a : !kgen.pointer<struct<(i64, i64)>>
  %f = kgen.struct.gep %a[1] : <struct<(i64, i64)>>
  pop.store %x, %f : !kgen.pointer<i64>
  %w = pop.load %a : !kgen.pointer<struct<(i64, i64)>>
  pop.store %w, %out : !kgen.pointer<struct<(i64, i64)>>
  hlcf.return
}

// Two arguments may be one pointer, so a store through the second may write
// what the load reads through the first.
// CHECK-LABEL: @stops_at_a_store_through_another_argument(
// CHECK-NEXT:   %[[V:[a-z0-9]+]] = pop.load %arg0 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[V]], %arg1 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[V]], %arg2 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   %[[W:[a-z0-9]+]] = pop.load %arg1 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[W]], %arg3 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   hlcf.return
kgen.func @stops_at_a_store_through_another_argument(%in: !kgen.pointer<struct<(i64, i64)>>,
                                                     %a: !kgen.pointer<struct<(i64, i64)>>,
                                                     %other: !kgen.pointer<struct<(i64, i64)>>,
                                                     %out: !kgen.pointer<struct<(i64, i64)>>) {
  %v = pop.load %in : !kgen.pointer<struct<(i64, i64)>>
  pop.store %v, %a : !kgen.pointer<struct<(i64, i64)>>
  pop.store %v, %other : !kgen.pointer<struct<(i64, i64)>>
  %w = pop.load %a : !kgen.pointer<struct<(i64, i64)>>
  pop.store %w, %out : !kgen.pointer<struct<(i64, i64)>>
  hlcf.return
}

// Two addresses that resolve to one object at one offset read the same bytes,
// so the two `kgen.struct.gep` operations need not be the same operation.
// CHECK-LABEL: @forwards_through_equal_geps(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x struct<(i64, i64)>
// CHECK-NEXT:   %[[F:[a-z0-9]+]] = kgen.struct.gep %[[A]][1] : <struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %arg1, %[[F]] : !kgen.pointer<i64>
// CHECK-NEXT:   pop.store %arg1, %arg0 : !kgen.pointer<i64>
// CHECK-NEXT:   hlcf.return
kgen.func @forwards_through_equal_geps(%out: !kgen.pointer<i64>, %x: i64) {
  %a = pop.stack_allocation 1 x !S
  %f0 = kgen.struct.gep %a[1] : <struct<(i64, i64)>>
  pop.store %x, %f0 : !kgen.pointer<i64>
  %f1 = kgen.struct.gep %a[1] : <struct<(i64, i64)>>
  %w = pop.load %f1 : !kgen.pointer<i64>
  pop.store %w, %out : !kgen.pointer<i64>
  hlcf.return
}

// A volatile load requires the access itself to happen, so it stays.
// CHECK-LABEL: @keeps_a_volatile_load(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x struct<(i64, i64)>
// CHECK-NEXT:   %[[V:[a-z0-9]+]] = pop.load %arg0 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[V]], %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   %[[W:[a-z0-9]+]] = pop.load volatile %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[W]], %arg1 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   hlcf.return
kgen.func @keeps_a_volatile_load(%in: !kgen.pointer<struct<(i64, i64)>>,
                                 %out: !kgen.pointer<struct<(i64, i64)>>) {
  %a = pop.stack_allocation 1 x !S
  %v = pop.load %in : !kgen.pointer<struct<(i64, i64)>>
  pop.store %v, %a : !kgen.pointer<struct<(i64, i64)>>
  %w = pop.load volatile<1> %a : !kgen.pointer<struct<(i64, i64)>>
  pop.store %w, %out : !kgen.pointer<struct<(i64, i64)>>
  hlcf.return
}

// A volatile store is not a value this pass may read, and it writes the object,
// so the walk ends there.
// CHECK-LABEL: @stops_at_a_volatile_store(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x struct<(i64, i64)>
// CHECK-NEXT:   %[[V:[a-z0-9]+]] = pop.load %arg0 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store volatile %[[V]], %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   %[[W:[a-z0-9]+]] = pop.load %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[W]], %arg1 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   hlcf.return
kgen.func @stops_at_a_volatile_store(%in: !kgen.pointer<struct<(i64, i64)>>,
                                     %out: !kgen.pointer<struct<(i64, i64)>>) {
  %a = pop.stack_allocation 1 x !S
  %v = pop.load %in : !kgen.pointer<struct<(i64, i64)>>
  pop.store volatile<1> %v, %a : !kgen.pointer<struct<(i64, i64)>>
  %w = pop.load %a : !kgen.pointer<struct<(i64, i64)>>
  pop.store %w, %out : !kgen.pointer<struct<(i64, i64)>>
  hlcf.return
}

// An atomic store orders this thread's writes against another thread's, so a
// later read of the same object is not the value it wrote.
// CHECK-LABEL: @stops_at_an_atomic_store(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x i64
// CHECK-NEXT:   pop.store atomic monotonic %arg1, %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:   %[[W:[a-z0-9]+]] = pop.load %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:   pop.store %[[W]], %arg0 : !kgen.pointer<i64>
// CHECK-NEXT:   hlcf.return
kgen.func @stops_at_an_atomic_store(%out: !kgen.pointer<i64>, %x: i64) {
  %a = pop.stack_allocation 1 x i64
  pop.store atomic monotonic %x, %a : !kgen.pointer<i64>
  %w = pop.load %a : !kgen.pointer<i64>
  pop.store %w, %out : !kgen.pointer<i64>
  hlcf.return
}

// The loaded address resolves to no object, so no store compares distinct from
// it and the walk never starts.
// CHECK-LABEL: @keeps_a_load_with_an_unresolved_address(
// CHECK-NEXT:   %[[P:[a-z0-9]+]] = pop.load %arg0 : !kgen.pointer<pointer<i64>>
// CHECK-NEXT:   pop.store %arg2, %[[P]] : !kgen.pointer<i64>
// CHECK-NEXT:   %[[W:[a-z0-9]+]] = pop.load %[[P]] : !kgen.pointer<i64>
// CHECK-NEXT:   pop.store %[[W]], %arg1 : !kgen.pointer<i64>
// CHECK-NEXT:   hlcf.return
kgen.func @keeps_a_load_with_an_unresolved_address(%pp: !kgen.pointer<pointer<i64>>,
                                                   %out: !kgen.pointer<i64>, %x: i64) {
  %p = pop.load %pp : !kgen.pointer<pointer<i64>>
  pop.store %x, %p : !kgen.pointer<i64>
  %w = pop.load %p : !kgen.pointer<i64>
  pop.store %w, %out : !kgen.pointer<i64>
  hlcf.return
}

// A store nested in a region writes the object just as one in this block
// does. The escape walk does not count a store's pointer operand as an
// escape, so the privacy of the allocation does not settle this.
// CHECK-LABEL: @stops_at_a_store_in_a_loop_body(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x struct<(i64, i64)>
// CHECK-NEXT:   %[[V:[a-z0-9]+]] = pop.load %arg0 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[V]], %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   %idx0 = index.constant 0
// CHECK-NEXT:   %idx1 = index.constant 1
// CHECK-NEXT:   %idx2 = index.constant 2
// CHECK-NEXT:   hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%arg3 = %idx0 : index) {
// CHECK-NEXT:     %[[U:[a-z0-9]+]] = pop.load %arg1 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:     pop.store %[[U]], %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:     %[[N:[a-z0-9]+]] = index.add %arg3, %idx1
// CHECK-NEXT:     hlcf.for.yield [induction_var (%[[N]] : index)] [retvals ()] [iterargs ()]
// CHECK-NEXT:   }
// CHECK-NEXT:   %[[W:[a-z0-9]+]] = pop.load %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[W]], %arg2 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   hlcf.return
kgen.func @stops_at_a_store_in_a_loop_body(%in: !kgen.pointer<struct<(i64, i64)>>,
                                           %other: !kgen.pointer<struct<(i64, i64)>>,
                                           %out: !kgen.pointer<struct<(i64, i64)>>) {
  %a = pop.stack_allocation 1 x !S
  %v = pop.load %in : !kgen.pointer<struct<(i64, i64)>>
  pop.store %v, %a : !kgen.pointer<struct<(i64, i64)>>
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2
  hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%i = %idx0 : index) {
    %u = pop.load %other : !kgen.pointer<struct<(i64, i64)>>
    pop.store %u, %a : !kgen.pointer<struct<(i64, i64)>>
    %n = index.add %i, %idx1
    hlcf.for.yield [induction_var (%n : index)] [retvals ()] [iterargs ()]
  }
  %w = pop.load %a : !kgen.pointer<struct<(i64, i64)>>
  pop.store %w, %out : !kgen.pointer<struct<(i64, i64)>>
  hlcf.return
}

// The loop body writes another allocation, which is a distinct object however
// many times the body runs.
//
// The walk charges the five operations of the loop to `walk-budget`, so a
// budget of 6 ends before the store and the load stays. Every other function
// of this file fits in that budget.
// CHECK-LABEL: @forwards_over_a_loop_that_writes_another_object(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x struct<(i64, i64)>
// CHECK-NEXT:   %[[B:[a-z0-9]+]] = pop.stack_allocation 1 x struct<(i64, i64)>
// CHECK-NEXT:   %[[V:[a-z0-9]+]] = pop.load %arg0 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   pop.store %[[V]], %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   %idx0 = index.constant 0
// CHECK-NEXT:   %idx1 = index.constant 1
// CHECK-NEXT:   %idx2 = index.constant 2
// CHECK-NEXT:   hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%arg3 = %idx0 : index) {
// CHECK-NEXT:     %[[U:[a-z0-9]+]] = pop.load %arg1 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:     pop.store %[[U]], %[[B]] : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:     %[[N:[a-z0-9]+]] = index.add %arg3, %idx1
// CHECK-NEXT:     hlcf.for.yield [induction_var (%[[N]] : index)] [retvals ()] [iterargs ()]
// CHECK-NEXT:   }
// DEFAULT-NEXT: pop.store %[[V]], %arg2 : !kgen.pointer<struct<(i64, i64)>>
// BUDGET-NEXT:  %[[W:[a-z0-9]+]] = pop.load %[[A]] : !kgen.pointer<struct<(i64, i64)>>
// BUDGET-NEXT:  pop.store %[[W]], %arg2 : !kgen.pointer<struct<(i64, i64)>>
// CHECK-NEXT:   hlcf.return
kgen.func @forwards_over_a_loop_that_writes_another_object(%in: !kgen.pointer<struct<(i64, i64)>>,
                                                           %other: !kgen.pointer<struct<(i64, i64)>>,
                                                           %out: !kgen.pointer<struct<(i64, i64)>>) {
  %a = pop.stack_allocation 1 x !S
  %b = pop.stack_allocation 1 x !S
  %v = pop.load %in : !kgen.pointer<struct<(i64, i64)>>
  pop.store %v, %a : !kgen.pointer<struct<(i64, i64)>>
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2
  hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%i = %idx0 : index) {
    %u = pop.load %other : !kgen.pointer<struct<(i64, i64)>>
    pop.store %u, %b : !kgen.pointer<struct<(i64, i64)>>
    %n = index.add %i, %idx1
    hlcf.for.yield [induction_var (%n : index)] [retvals ()] [iterargs ()]
  }
  %w = pop.load %a : !kgen.pointer<struct<(i64, i64)>>
  pop.store %w, %out : !kgen.pointer<struct<(i64, i64)>>
  hlcf.return
}

// The elimination runs after the forward, so it sees the two `index.add`
// operations with equal operands and keeps one. Upstream `-cse` alone keeps
// both, because `%w` and `%v` are distinct values until the forward.
// CHECK-LABEL: @eliminates_a_computation_the_forward_made_equal(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x index
// CHECK-NEXT:   %[[V:[a-z0-9]+]] = pop.load %arg0 : !kgen.pointer<index>
// CHECK-NEXT:   pop.store %[[V]], %[[A]] : !kgen.pointer<index>
// CHECK-NEXT:   %[[SUM:[a-z0-9]+]] = index.add %[[V]], %[[V]]
// CHECK-NEXT:   pop.store %[[SUM]], %arg1 : !kgen.pointer<index>
// CHECK-NEXT:   pop.store %[[SUM]], %arg2 : !kgen.pointer<index>
// CHECK-NEXT:   hlcf.return
kgen.func @eliminates_a_computation_the_forward_made_equal(%in: !kgen.pointer<index>,
                                                           %out: !kgen.pointer<index>,
                                                           %out2: !kgen.pointer<index>) {
  %a = pop.stack_allocation 1 x index
  %v = pop.load %in : !kgen.pointer<index>
  pop.store %v, %a : !kgen.pointer<index>
  %w = pop.load %a : !kgen.pointer<index>
  %x = index.add %v, %v
  %y = index.add %w, %w
  pop.store %x, %out : !kgen.pointer<index>
  pop.store %y, %out2 : !kgen.pointer<index>
  hlcf.return
}

// `%y` is a load the pass replaces with `%x`, and it is also the value the
// second store wrote. The forward of `%z` must take `%x`, not the erased `%y`.
// CHECK-LABEL: @forwards_a_value_another_forward_produced(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x i64
// CHECK-NEXT:   %[[B:[a-z0-9]+]] = pop.stack_allocation 1 x i64
// CHECK-NEXT:   pop.store %arg1, %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:   pop.store %arg1, %[[B]] : !kgen.pointer<i64>
// CHECK-NEXT:   pop.store %arg1, %arg0 : !kgen.pointer<i64>
// CHECK-NEXT:   hlcf.return
kgen.func @forwards_a_value_another_forward_produced(%out: !kgen.pointer<i64>, %x: i64) {
  %a = pop.stack_allocation 1 x i64
  %b = pop.stack_allocation 1 x i64
  pop.store %x, %a : !kgen.pointer<i64>
  %y = pop.load %a : !kgen.pointer<i64>
  pop.store %y, %b : !kgen.pointer<i64>
  %z = pop.load %b : !kgen.pointer<i64>
  pop.store %z, %out : !kgen.pointer<i64>
  hlcf.return
}

// The end of a lifetime discards what the storage held, so the load in the
// next lifetime does not read the stored value.
// CHECK-LABEL: @stops_at_a_lifetime_end(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x i64 marked
// CHECK-NEXT:   pop.stack_alloc.lifetime.start(%[[A]]) : !kgen.pointer<i64>
// CHECK-NEXT:   pop.store %arg1, %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:   pop.stack_alloc.lifetime.end(%[[A]]) : !kgen.pointer<i64>
// CHECK-NEXT:   pop.stack_alloc.lifetime.start(%[[A]]) : !kgen.pointer<i64>
// CHECK-NEXT:   %[[W:[a-z0-9]+]] = pop.load %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:   pop.store %[[W]], %arg0 : !kgen.pointer<i64>
// CHECK-NEXT:   pop.stack_alloc.lifetime.end(%[[A]]) : !kgen.pointer<i64>
// CHECK-NEXT:   hlcf.return
kgen.func @stops_at_a_lifetime_end(%out: !kgen.pointer<i64>, %x: i64) {
  %a = pop.stack_allocation 1 x i64 marked
  pop.stack_alloc.lifetime.start(%a) : !kgen.pointer<i64>
  pop.store %x, %a : !kgen.pointer<i64>
  pop.stack_alloc.lifetime.end(%a) : !kgen.pointer<i64>
  pop.stack_alloc.lifetime.start(%a) : !kgen.pointer<i64>
  %w = pop.load %a : !kgen.pointer<i64>
  pop.store %w, %out : !kgen.pointer<i64>
  pop.stack_alloc.lifetime.end(%a) : !kgen.pointer<i64>
  hlcf.return
}

// The lifetime starts in this block and ends in both regions of an
// `hlcf.if` that a loop holds. The walk reads the nested operations, so it
// ends at the loop and the load stays.
// CHECK-LABEL: @stops_at_a_lifetime_end_nested_in_a_loop(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x i64 marked
// CHECK-NEXT:   pop.stack_alloc.lifetime.start(%[[A]]) : !kgen.pointer<i64>
// CHECK-NEXT:   pop.store %arg1, %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:   %idx0 = index.constant 0
// CHECK-NEXT:   %idx1 = index.constant 1
// CHECK-NEXT:   %idx2 = index.constant 2
// CHECK-NEXT:   hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%arg3 = %idx0 : index) {
// CHECK-NEXT:     hlcf.if %arg2 {
// CHECK-NEXT:       pop.stack_alloc.lifetime.end(%[[A]]) : !kgen.pointer<i64>
// CHECK-NEXT:       hlcf.yield
// CHECK-NEXT:     } else {
// CHECK-NEXT:       pop.stack_alloc.lifetime.end(%[[A]]) : !kgen.pointer<i64>
// CHECK-NEXT:       hlcf.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[N:[a-z0-9]+]] = index.add %arg3, %idx1
// CHECK-NEXT:     hlcf.for.yield [induction_var (%[[N]] : index)] [retvals ()] [iterargs ()]
// CHECK-NEXT:   }
// CHECK-NEXT:   %[[W:[a-z0-9]+]] = pop.load %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:   pop.store %[[W]], %arg0 : !kgen.pointer<i64>
// CHECK-NEXT:   hlcf.return
kgen.func @stops_at_a_lifetime_end_nested_in_a_loop(%out: !kgen.pointer<i64>, %x: i64,
                                                    %c: !kgen.scalar<bool>) {
  %a = pop.stack_allocation 1 x i64 marked
  pop.stack_alloc.lifetime.start(%a) : !kgen.pointer<i64>
  pop.store %x, %a : !kgen.pointer<i64>
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2
  hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%i = %idx0 : index) {
    hlcf.if %c {
      pop.stack_alloc.lifetime.end(%a) : !kgen.pointer<i64>
      hlcf.yield
    } else {
      pop.stack_alloc.lifetime.end(%a) : !kgen.pointer<i64>
      hlcf.yield
    }
    %n = index.add %i, %idx1
    hlcf.for.yield [induction_var (%n : index)] [retvals ()] [iterargs ()]
  }
  %w = pop.load %a : !kgen.pointer<i64>
  pop.store %w, %out : !kgen.pointer<i64>
  hlcf.return
}

// A non-temporal load requests a cache hint that a removed load discards.
// CHECK-LABEL: @keeps_a_non_temporal_load(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x i64
// CHECK-NEXT:   pop.store %arg1, %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:   %[[W:[a-z0-9]+]] = pop.load nontemporal %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:   pop.store %[[W]], %arg0 : !kgen.pointer<i64>
// CHECK-NEXT:   hlcf.return
kgen.func @keeps_a_non_temporal_load(%out: !kgen.pointer<i64>, %x: i64) {
  %a = pop.stack_allocation 1 x i64
  pop.store %x, %a : !kgen.pointer<i64>
  %w = pop.load nontemporal<1> %a : !kgen.pointer<i64>
  pop.store %w, %out : !kgen.pointer<i64>
  hlcf.return
}

// A non-temporal store is not a value this pass reads, and it writes the
// object, so the walk ends there.
// CHECK-LABEL: @stops_at_a_non_temporal_store(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x i64
// CHECK-NEXT:   pop.store nontemporal %arg1, %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:   %[[W:[a-z0-9]+]] = pop.load %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:   pop.store %[[W]], %arg0 : !kgen.pointer<i64>
// CHECK-NEXT:   hlcf.return
kgen.func @stops_at_a_non_temporal_store(%out: !kgen.pointer<i64>, %x: i64) {
  %a = pop.stack_allocation 1 x i64
  pop.store nontemporal<1> %x, %a : !kgen.pointer<i64>
  %w = pop.load %a : !kgen.pointer<i64>
  pop.store %w, %out : !kgen.pointer<i64>
  hlcf.return
}

// One region of an `hlcf.if` in the loop stores to the allocation, so the
// load after the loop does not read the value stored before the loop.
// CHECK-LABEL: @stops_at_a_store_nested_in_a_loop(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x i64
// CHECK-NEXT:   pop.store %arg1, %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:   %idx0 = index.constant 0
// CHECK-NEXT:   %idx1 = index.constant 1
// CHECK-NEXT:   %idx2 = index.constant 2
// CHECK-NEXT:   hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%arg4 = %idx0 : index) {
// CHECK-NEXT:     hlcf.if %arg3 {
// CHECK-NEXT:       pop.store %arg2, %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:       hlcf.yield
// CHECK-NEXT:     } else {
// CHECK-NEXT:       hlcf.yield
// CHECK-NEXT:     }
// CHECK-NEXT:     %[[N:[a-z0-9]+]] = index.add %arg4, %idx1
// CHECK-NEXT:     hlcf.for.yield [induction_var (%[[N]] : index)] [retvals ()] [iterargs ()]
// CHECK-NEXT:   }
// CHECK-NEXT:   %[[W:[a-z0-9]+]] = pop.load %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:   pop.store %[[W]], %arg0 : !kgen.pointer<i64>
// CHECK-NEXT:   hlcf.return
kgen.func @stops_at_a_store_nested_in_a_loop(%out: !kgen.pointer<i64>, %x: i64, %y: i64,
                                             %c: !kgen.scalar<bool>) {
  %a = pop.stack_allocation 1 x i64
  pop.store %x, %a : !kgen.pointer<i64>
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2
  hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%i = %idx0 : index) {
    hlcf.if %c {
      pop.store %y, %a : !kgen.pointer<i64>
      hlcf.yield
    } else {
      hlcf.yield
    }
    %n = index.add %i, %idx1
    hlcf.for.yield [induction_var (%n : index)] [retvals ()] [iterargs ()]
  }
  %w = pop.load %a : !kgen.pointer<i64>
  pop.store %w, %out : !kgen.pointer<i64>
  hlcf.return
}

// The load is the first access of the body, and the body stores after it. From
// the second iteration the load reads that store, not the one before the loop.
// The walk stays in the block of the load, so it finds neither.
// CHECK-LABEL: @keeps_a_load_ahead_of_the_store_in_a_loop_body(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x i64
// CHECK-NEXT:   pop.store %arg1, %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:   %idx0 = index.constant 0
// CHECK-NEXT:   %idx1 = index.constant 1
// CHECK-NEXT:   %idx2 = index.constant 2
// CHECK-NEXT:   hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%arg3 = %idx0 : index) {
// CHECK-NEXT:     %[[W:[a-z0-9]+]] = pop.load %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:     pop.store %[[W]], %arg0 : !kgen.pointer<i64>
// CHECK-NEXT:     pop.store %arg2, %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:     %[[N:[a-z0-9]+]] = index.add %arg3, %idx1
// CHECK-NEXT:     hlcf.for.yield [induction_var (%[[N]] : index)] [retvals ()] [iterargs ()]
// CHECK-NEXT:   }
// CHECK-NEXT:   hlcf.return
kgen.func @keeps_a_load_ahead_of_the_store_in_a_loop_body(%out: !kgen.pointer<i64>, %x: i64, %y: i64) {
  %a = pop.stack_allocation 1 x i64
  pop.store %x, %a : !kgen.pointer<i64>
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2
  hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%i = %idx0 : index) {
    %w = pop.load %a : !kgen.pointer<i64>
    pop.store %w, %out : !kgen.pointer<i64>
    pop.store %y, %a : !kgen.pointer<i64>
    %n = index.add %i, %idx1
    hlcf.for.yield [induction_var (%n : index)] [retvals ()] [iterargs ()]
  }
  hlcf.return
}

// The body computes the address again in each iteration. The store and the
// load use one pointer value, so they access the same bytes within an
// iteration.
// CHECK-LABEL: @forwards_through_a_pointer_computed_in_the_loop(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x i64
// CHECK-NEXT:   %idx0 = index.constant 0
// CHECK-NEXT:   %idx1 = index.constant 1
// CHECK-NEXT:   %idx2 = index.constant 2
// CHECK-NEXT:   hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%arg2 = %idx0 : index) {
// CHECK-NEXT:     %[[SI:[a-z0-9]+]] = pop.cast_from_builtin %arg2 : index to !kgen.scalar<index>
// CHECK-NEXT:     %[[P:[a-z0-9]+]] = pop.offset %arg0[%[[SI]]] : !kgen.pointer<i64>
// CHECK-NEXT:     pop.store %arg1, %[[P]] : !kgen.pointer<i64>
// CHECK-NEXT:     pop.store %arg1, %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:     %[[N:[a-z0-9]+]] = index.add %arg2, %idx1
// CHECK-NEXT:     hlcf.for.yield [induction_var (%[[N]] : index)] [retvals ()] [iterargs ()]
// CHECK-NEXT:   }
// CHECK-NEXT:   hlcf.return
kgen.func @forwards_through_a_pointer_computed_in_the_loop(%base: !kgen.pointer<i64>, %x: i64) {
  %a = pop.stack_allocation 1 x i64
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2
  hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%i = %idx0 : index) {
    %si = pop.cast_from_builtin %i : index to !kgen.scalar<index>
    %p = pop.offset %base[%si] : !kgen.pointer<i64>
    pop.store %x, %p : !kgen.pointer<i64>
    %w = pop.load %p : !kgen.pointer<i64>
    pop.store %w, %a : !kgen.pointer<i64>
    %n = index.add %i, %idx1
    hlcf.for.yield [induction_var (%n : index)] [retvals ()] [iterargs ()]
  }
  hlcf.return
}

// The two offsets from `%base` have no constant value, so the second store
// may write the bytes the first one wrote.
// CHECK-LABEL: @stops_at_a_store_through_another_pointer_computed_in_the_loop(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x i64
// CHECK-NEXT:   %idx0 = index.constant 0
// CHECK-NEXT:   %idx1 = index.constant 1
// CHECK-NEXT:   %idx2 = index.constant 2
// CHECK-NEXT:   hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%arg4 = %idx0 : index) {
// CHECK-NEXT:     %[[SI:[a-z0-9]+]] = pop.cast_from_builtin %arg4 : index to !kgen.scalar<index>
// CHECK-NEXT:     %[[P:[a-z0-9]+]] = pop.offset %arg0[%[[SI]]] : !kgen.pointer<i64>
// CHECK-NEXT:     %[[Q:[a-z0-9]+]] = pop.offset %arg0[%arg3] : !kgen.pointer<i64>
// CHECK-NEXT:     pop.store %arg1, %[[P]] : !kgen.pointer<i64>
// CHECK-NEXT:     pop.store %arg2, %[[Q]] : !kgen.pointer<i64>
// CHECK-NEXT:     %[[W:[a-z0-9]+]] = pop.load %[[P]] : !kgen.pointer<i64>
// CHECK-NEXT:     pop.store %[[W]], %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:     %[[N:[a-z0-9]+]] = index.add %arg4, %idx1
// CHECK-NEXT:     hlcf.for.yield [induction_var (%[[N]] : index)] [retvals ()] [iterargs ()]
// CHECK-NEXT:   }
// CHECK-NEXT:   hlcf.return
kgen.func @stops_at_a_store_through_another_pointer_computed_in_the_loop(%base: !kgen.pointer<i64>, %x: i64, %y: i64, %j: !kgen.scalar<index>) {
  %a = pop.stack_allocation 1 x i64
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2
  hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%i = %idx0 : index) {
    %si = pop.cast_from_builtin %i : index to !kgen.scalar<index>
    %p = pop.offset %base[%si] : !kgen.pointer<i64>
    %q = pop.offset %base[%j] : !kgen.pointer<i64>
    pop.store %x, %p : !kgen.pointer<i64>
    pop.store %y, %q : !kgen.pointer<i64>
    %w = pop.load %p : !kgen.pointer<i64>
    pop.store %w, %a : !kgen.pointer<i64>
    %n = index.add %i, %idx1
    hlcf.for.yield [induction_var (%n : index)] [retvals ()] [iterargs ()]
  }
  hlcf.return
}

// Two `pop.offset` operations with equal operands are distinct values until
// the elimination runs, and the offset has no constant value to compare. The
// load stays, and the elimination then leaves one `pop.offset`.
// CHECK-LABEL: @keeps_a_load_through_an_equal_pointer_computed_in_the_loop(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x i64
// CHECK-NEXT:   %idx0 = index.constant 0
// CHECK-NEXT:   %idx1 = index.constant 1
// CHECK-NEXT:   %idx2 = index.constant 2
// CHECK-NEXT:   hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%arg2 = %idx0 : index) {
// CHECK-NEXT:     %[[SI:[a-z0-9]+]] = pop.cast_from_builtin %arg2 : index to !kgen.scalar<index>
// CHECK-NEXT:     %[[P:[a-z0-9]+]] = pop.offset %arg0[%[[SI]]] : !kgen.pointer<i64>
// CHECK-NEXT:     pop.store %arg1, %[[P]] : !kgen.pointer<i64>
// CHECK-NEXT:     %[[W:[a-z0-9]+]] = pop.load %[[P]] : !kgen.pointer<i64>
// CHECK-NEXT:     pop.store %[[W]], %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:     %[[N:[a-z0-9]+]] = index.add %arg2, %idx1
// CHECK-NEXT:     hlcf.for.yield [induction_var (%[[N]] : index)] [retvals ()] [iterargs ()]
// CHECK-NEXT:   }
// CHECK-NEXT:   hlcf.return
kgen.func @keeps_a_load_through_an_equal_pointer_computed_in_the_loop(%base: !kgen.pointer<i64>, %x: i64) {
  %a = pop.stack_allocation 1 x i64
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2
  hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%i = %idx0 : index) {
    %si = pop.cast_from_builtin %i : index to !kgen.scalar<index>
    %p = pop.offset %base[%si] : !kgen.pointer<i64>
    pop.store %x, %p : !kgen.pointer<i64>
    %p2 = pop.offset %base[%si] : !kgen.pointer<i64>
    %w = pop.load %p2 : !kgen.pointer<i64>
    pop.store %w, %a : !kgen.pointer<i64>
    %n = index.add %i, %idx1
    hlcf.for.yield [induction_var (%n : index)] [retvals ()] [iterargs ()]
  }
  hlcf.return
}

// `%prev` holds the value `%cur` had one iteration earlier. The store through
// `%cur` does not write what the load through `%prev` reads.
// CHECK-LABEL: @keeps_a_load_through_the_pointer_of_the_previous_iteration(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x i64
// CHECK-NEXT:   %idx0 = index.constant 0
// CHECK-NEXT:   %idx1 = index.constant 1
// CHECK-NEXT:   %idx2 = index.constant 2
// CHECK-NEXT:   %[[ONE:[a-z0-9]+]] = kgen.param.constant: scalar<index> = <1>
// CHECK-NEXT:   hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%arg2 = %idx0 : index, %arg3 = %arg0 : !kgen.pointer<i64>, %arg4 = %arg0 : !kgen.pointer<i64>) {
// CHECK-NEXT:     pop.store %arg1, %arg4 : !kgen.pointer<i64>
// CHECK-NEXT:     %[[W:[a-z0-9]+]] = pop.load %arg3 : !kgen.pointer<i64>
// CHECK-NEXT:     pop.store %[[W]], %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:     %[[NEXT:[a-z0-9]+]] = pop.offset %arg4[%[[ONE]]] : !kgen.pointer<i64>
// CHECK-NEXT:     %[[N:[a-z0-9]+]] = index.add %arg2, %idx1
// CHECK-NEXT:     hlcf.for.yield [induction_var (%[[N]] : index)] [retvals ()] [iterargs (%arg4, %[[NEXT]] : !kgen.pointer<i64>, !kgen.pointer<i64>)]
// CHECK-NEXT:   }
// CHECK-NEXT:   hlcf.return
kgen.func @keeps_a_load_through_the_pointer_of_the_previous_iteration(%base: !kgen.pointer<i64>, %x: i64) {
  %a = pop.stack_allocation 1 x i64
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2
  %one = kgen.param.constant: scalar<index> = <1>
  hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%i = %idx0 : index, %prev = %base : !kgen.pointer<i64>, %cur = %base : !kgen.pointer<i64>) {
    pop.store %x, %cur : !kgen.pointer<i64>
    %w = pop.load %prev : !kgen.pointer<i64>
    pop.store %w, %a : !kgen.pointer<i64>
    %next = pop.offset %cur[%one] : !kgen.pointer<i64>
    %n = index.add %i, %idx1
    hlcf.for.yield [induction_var (%n : index)] [retvals ()] [iterargs (%cur, %next : !kgen.pointer<i64>, !kgen.pointer<i64>)]
  }
  hlcf.return
}

// A block argument resolves to no object, so the walk never starts, although
// the store and the load use one pointer value.
// CHECK-LABEL: @keeps_a_load_through_a_loop_carried_pointer(
// CHECK-NEXT:   %[[A:[a-z0-9]+]] = pop.stack_allocation 1 x i64
// CHECK-NEXT:   %idx0 = index.constant 0
// CHECK-NEXT:   %idx1 = index.constant 1
// CHECK-NEXT:   %idx2 = index.constant 2
// CHECK-NEXT:   %[[ONE:[a-z0-9]+]] = kgen.param.constant: scalar<index> = <1>
// CHECK-NEXT:   hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%arg2 = %idx0 : index, %arg3 = %arg0 : !kgen.pointer<i64>) {
// CHECK-NEXT:     pop.store %arg1, %arg3 : !kgen.pointer<i64>
// CHECK-NEXT:     %[[W:[a-z0-9]+]] = pop.load %arg3 : !kgen.pointer<i64>
// CHECK-NEXT:     pop.store %[[W]], %[[A]] : !kgen.pointer<i64>
// CHECK-NEXT:     %[[NEXT:[a-z0-9]+]] = pop.offset %arg3[%[[ONE]]] : !kgen.pointer<i64>
// CHECK-NEXT:     %[[N:[a-z0-9]+]] = index.add %arg2, %idx1
// CHECK-NEXT:     hlcf.for.yield [induction_var (%[[N]] : index)] [retvals ()] [iterargs (%[[NEXT]] : !kgen.pointer<i64>)]
// CHECK-NEXT:   }
// CHECK-NEXT:   hlcf.return
kgen.func @keeps_a_load_through_a_loop_carried_pointer(%base: !kgen.pointer<i64>, %x: i64) {
  %a = pop.stack_allocation 1 x i64
  %idx0 = index.constant 0
  %idx1 = index.constant 1
  %idx2 = index.constant 2
  %one = kgen.param.constant: scalar<index> = <1>
  hlcf.for [%idx0 to %idx2 step %idx1 slt add] (%i = %idx0 : index, %cur = %base : !kgen.pointer<i64>) {
    pop.store %x, %cur : !kgen.pointer<i64>
    %w = pop.load %cur : !kgen.pointer<i64>
    pop.store %w, %a : !kgen.pointer<i64>
    %next = pop.offset %cur[%one] : !kgen.pointer<i64>
    %n = index.add %i, %idx1
    hlcf.for.yield [induction_var (%n : index)] [retvals ()] [iterargs (%next : !kgen.pointer<i64>)]
  }
  hlcf.return
}

kgen.func @opaque_sink(%p: !kgen.pointer<none>) {
  hlcf.return
}

}
