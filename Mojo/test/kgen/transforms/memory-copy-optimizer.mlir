// A run of `pop.load`/`pop.store` pairs that copies a contiguous range out of
// one stack allocation into another is rewritten as a single `pop.memcpy`.
//
// The minimum is lowered from its default so the cases stay small enough to
// read.
// RUN: kgen-opt -memory-copy-optimizer='min-memcpy-size=8' \
// RUN:   -allow-unregistered-dialect %s | FileCheck %s
//
// A minimum larger than every copy in this file disables the rewrite, so the
// positive checks above read the rewrite and not the input.
// RUN: kgen-opt -memory-copy-optimizer='min-memcpy-size=100000' \
// RUN:   -allow-unregistered-dialect %s \
// RUN:   | FileCheck -check-prefix=NO-FOLD %s

!subroutine = !debuginfo.subroutine<() -> (): DW_CC_normal>
#subprogram = #debuginfo.subprogram<sourceName = <"q">> : !subroutine
#var = #debuginfo.local_variable<scope = #subprogram, name = "q"> : !debuginfo.ti.ptr<si32>
#fileLoc = loc("foo.mlir":0:0)
#loc = loc(fused<#subprogram>[#fileLoc])

module attributes {M.target_info = #M.target<triple = "x86_64-unknown-linux-gnu", arch = "", features = "", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width = 128>} {

// Two adjacent elements copied in order cover one contiguous range at each end.
// CHECK-LABEL: @two_elements
// NO-FOLD-LABEL: @two_elements
kgen.func @two_elements() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  // CHECK-NOT: pop.load
  // CHECK-NOT: pop.store
  // CHECK: %[[LEN:.*]] = kgen.param.constant: scalar<index> = <8>
  // CHECK-NEXT: pop.memcpy %{{.*}}, %{{.*}}, %[[LEN]]
  // CHECK-NEXT: hlcf.return
  // NO-FOLD-NOT: pop.memcpy
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}


// One element is below the minimum, where the value still has a register form.
// CHECK-LABEL: @below_minimum
// NO-FOLD-LABEL: @below_minimum
kgen.func @below_minimum() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  // CHECK-NOT: pop.memcpy
  // CHECK: pop.store
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  hlcf.return
}


// A store between the pairs writes a third allocation, which is a distinct
// object from both ranges, so the run survives it.
// CHECK-LABEL: @store_to_third_allocation
kgen.func @store_to_third_allocation(%other: si32) {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  %third = pop.stack_allocation 1 x si32
  // CHECK: pop.memcpy
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  pop.store %other, %third : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}


// A store into the source changes what the later reads return, and the rewrite
// moves every read to the end of the run.
// CHECK-LABEL: @store_into_source
kgen.func @store_into_source(%other: si32) {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %c2 = kgen.param.constant: scalar<index> = <2>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  // CHECK-NOT: pop.memcpy
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s2 = pop.array.gep %src[%c2] : <array<2, si32>>
  pop.store %other, %s2 : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}


// A store to the destination object ends the run wherever in it it lands.
// The merged copy is written at the last store, so a write to that object in
// between would be resequenced against it.
// CHECK-LABEL: @store_into_destination
kgen.func @store_into_destination(%other: si32) {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  // CHECK-NOT: pop.memcpy
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %dmid = pop.array.gep %dst[%c1] : <array<2, si32>>
  pop.store %other, %dmid : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}


// A load of the destination between the pairs observes a partially written
// range, which the rewrite would leave untouched.
// CHECK-LABEL: @load_from_destination
kgen.func @load_from_destination() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %c2 = kgen.param.constant: scalar<index> = <2>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  // CHECK-NOT: pop.memcpy
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %d2 = pop.array.gep %dst[%c2] : <array<2, si32>>
  %peek = pop.load %d2 : !kgen.pointer<si32>
  "test.use"(%peek) : (si32) -> ()
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}


// `pop.memcpy` is a copy, not a move, so its two ranges must not overlap.
// Here elements 0 and 1 of one allocation go to elements 1 and 2 of the same
// allocation, so the two ranges share element 1.
// CHECK-LABEL: @same_allocation
kgen.func @same_allocation() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %c2 = kgen.param.constant: scalar<index> = <2>
  %buf = pop.stack_allocation 1 x !pop.array<4, si32>
  // CHECK-NOT: pop.memcpy
  // CHECK: hlcf.return
  %s0 = pop.array.gep %buf[%c0] : <array<4, si32>>
  %d0 = pop.array.gep %buf[%c1] : <array<4, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s1 = pop.array.gep %buf[%c1] : <array<4, si32>>
  %d1 = pop.array.gep %buf[%c2] : <array<4, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}


// A gap in either range means the pairs do not cover one contiguous copy.
// CHECK-LABEL: @non_contiguous
kgen.func @non_contiguous() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c2 = kgen.param.constant: scalar<index> = <2>
  %src = pop.stack_allocation 1 x !pop.array<4, si32>
  %dst = pop.stack_allocation 1 x !pop.array<4, si32>
  // CHECK-NOT: pop.memcpy
  %s0 = pop.array.gep %src[%c0] : <array<4, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<4, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s2 = pop.array.gep %src[%c2] : <array<4, si32>>
  %d2 = pop.array.gep %dst[%c2] : <array<4, si32>>
  %v2 = pop.load %s2 : !kgen.pointer<si32>
  pop.store %v2, %d2 : !kgen.pointer<si32>
  hlcf.return
}


// A volatile access asks for something `pop.memcpy` does not promise.
// CHECK-LABEL: @volatile_access
kgen.func @volatile_access() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  // CHECK-NOT: pop.memcpy
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load volatile<1> %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}


// Another user needs the loaded value in a register, and a memcpy produces
// none.
// CHECK-LABEL: @loaded_value_reused
kgen.func @loaded_value_reused() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  // CHECK-NOT: pop.memcpy
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  "test.use"(%v0) : (si32) -> ()
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}


// An argument and a local allocation are different objects: the caller was
// given its pointer before the allocation existed.
// CHECK-LABEL: @arg_to_stack
kgen.func @arg_to_stack(%src: !kgen.pointer<array<2, si32>>) {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  // CHECK: pop.memcpy
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// A store through an argument is stepped over: it cannot reach either local
// allocation, so the run spans it.
// CHECK-LABEL: @step_over_arg_store
kgen.func @step_over_arg_store(%other: !kgen.pointer<si32>) {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  // CHECK: pop.memcpy
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %ov = pop.load %other : !kgen.pointer<si32>
  pop.store %ov, %other : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// Two globals are different objects when their names differ.
// CHECK-LABEL: @global_to_global
kgen.func @global_to_global() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.global_alloc "mco_a" 1 x !pop.array<2, si32>
  %dst = pop.global_alloc "mco_b" 1 x !pop.array<2, si32>
  // CHECK: pop.memcpy
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// Two arguments may be the same pointer.
// CHECK-LABEL: @arg_to_arg
kgen.func @arg_to_arg(%src: !kgen.pointer<array<2, si32>>, %dst: !kgen.pointer<array<2, si32>>) {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  // CHECK-NOT: pop.memcpy
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// A global is exactly what an argument may point at, so the two are not
// distinct.
// CHECK-LABEL: @global_to_arg
kgen.func @global_to_arg(%dst: !kgen.pointer<array<2, si32>>) {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.global_alloc "mco_c" 1 x !pop.array<2, si32>
  // CHECK-NOT: pop.memcpy
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// `i24` stores 3 bytes but strides 4, so consecutive slots are not adjacent
// bytes and no single copy covers them. Three slots at a stride of 3 bytes
// would make a run of 9 bytes, which is over the minimum.
//
// CHECK-LABEL: @padded_elements_do_not_coalesce
// CHECK-NOT: pop.memcpy
kgen.func @padded_elements_do_not_coalesce() {
  %src = pop.stack_allocation 4 x i24
  %dst = pop.stack_allocation 4 x i24
  %c1 = kgen.param.constant: scalar<index> = <1>
  %c2 = kgen.param.constant: scalar<index> = <2>
  %c3 = kgen.param.constant: scalar<index> = <3>
  %s1 = pop.offset %src[%c1] : !kgen.pointer<i24>
  %d1 = pop.offset %dst[%c1] : !kgen.pointer<i24>
  %v1 = pop.load %s1 : !kgen.pointer<i24>
  pop.store %v1, %d1 : !kgen.pointer<i24>
  %s2 = pop.offset %src[%c2] : !kgen.pointer<i24>
  %d2 = pop.offset %dst[%c2] : !kgen.pointer<i24>
  %v2 = pop.load %s2 : !kgen.pointer<i24>
  pop.store %v2, %d2 : !kgen.pointer<i24>
  %s3 = pop.offset %src[%c3] : !kgen.pointer<i24>
  %d3 = pop.offset %dst[%c3] : !kgen.pointer<i24>
  %v3 = pop.load %s3 : !kgen.pointer<i24>
  pop.store %v3, %d3 : !kgen.pointer<i24>
  hlcf.return
}

// A whole-allocation pair is coalesced like any other.
//
// CHECK-LABEL: @whole_allocation_pairs
// CHECK: %[[SRC:.*]] = pop.stack_allocation
// CHECK-NEXT: %[[DST:.*]] = pop.stack_allocation
// CHECK-NEXT: %[[LEN:.*]] = kgen.param.constant: scalar<index> = <128>
// CHECK-NEXT: pop.memcpy %[[DST]], %[[SRC]], %[[LEN]]
// CHECK-NEXT: %[[LEN2:.*]] = kgen.param.constant: scalar<index> = <128>
// CHECK-NEXT: pop.memcpy %arg0, %[[DST]], %[[LEN2]]
// CHECK-NEXT: hlcf.return
kgen.func @whole_allocation_pairs(%out: !kgen.pointer<struct<(index, index, index, index, index, index, index, index, index, index, index, index, index, index, index, index)>>) {
  %src = pop.stack_allocation 1 x !kgen.struct<(index, index, index, index, index, index, index, index, index, index, index, index, index, index, index, index)>
  %dst = pop.stack_allocation 1 x !kgen.struct<(index, index, index, index, index, index, index, index, index, index, index, index, index, index, index, index)>
  %v = pop.load %src : !kgen.pointer<struct<(index, index, index, index, index, index, index, index, index, index, index, index, index, index, index, index)>>
  pop.store %v, %dst : !kgen.pointer<struct<(index, index, index, index, index, index, index, index, index, index, index, index, index, index, index, index)>>
  %w = pop.load %dst : !kgen.pointer<struct<(index, index, index, index, index, index, index, index, index, index, index, index, index, index, index, index)>>
  pop.store %w, %out : !kgen.pointer<struct<(index, index, index, index, index, index, index, index, index, index, index, index, index, index, index, index)>>
  hlcf.return
}





// Two adjacent copies cover one contiguous range and merge into one.
// CHECK-LABEL: @copy_plus_copy
// CHECK-NOT: pop.memcpy
// CHECK: %[[LEN:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK-NEXT: pop.memcpy %{{.*}}, %{{.*}}, %[[LEN]]
// CHECK-NEXT: hlcf.return
kgen.func @copy_plus_copy() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %len = kgen.param.constant: scalar<index> = <4>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  pop.memcpy %d0, %s0, %len : !kgen.pointer<si32> -> !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  pop.memcpy %d1, %s1, %len : !kgen.pointer<si32> -> !kgen.pointer<si32>
  hlcf.return
}

// A run element is a byte range, not a shape of operations, so a pair and a
// copy continue one another in either order.
// CHECK-LABEL: @store_then_copy
// CHECK-NOT: pop.store
// CHECK-NOT: pop.memcpy
// CHECK: %[[LEN:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK-NEXT: pop.memcpy %{{.*}}, %{{.*}}, %[[LEN]]
// CHECK-NEXT: hlcf.return
kgen.func @store_then_copy() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %len = kgen.param.constant: scalar<index> = <4>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  pop.memcpy %d1, %s1, %len : !kgen.pointer<si32> -> !kgen.pointer<si32>
  hlcf.return
}

// CHECK-LABEL: @copy_then_store
// CHECK-NOT: pop.store
// CHECK-NOT: pop.memcpy
// CHECK: %[[LEN:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK-NEXT: pop.memcpy %{{.*}}, %{{.*}}, %[[LEN]]
// CHECK-NEXT: hlcf.return
kgen.func @copy_then_store() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %len = kgen.param.constant: scalar<index> = <4>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  pop.memcpy %d0, %s0, %len : !kgen.pointer<si32> -> !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// A single copy is already what the rewrite would emit, so it is left as it
// is rather than replaced by a copy of itself.
// CHECK-LABEL: @lone_copy
// CHECK: %[[LEN:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK: pop.memcpy %{{.*}}, %{{.*}}, %[[LEN]]
// CHECK-NOT: pop.memcpy
kgen.func @lone_copy() {
  %len = kgen.param.constant: scalar<index> = <8>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  pop.memcpy %dst, %src, %len : !kgen.pointer<array<2, si32>> -> !kgen.pointer<array<2, si32>>
  hlcf.return
}

// The merged copy would be one unordered access where the attribute asks for
// a fixed number of them, so a volatile copy does not merge.
// CHECK-LABEL: @volatile_copy_breaks_run
// CHECK-NOT: scalar<index> = <8>
kgen.func @volatile_copy_breaks_run() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %len = kgen.param.constant: scalar<index> = <4>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  pop.memcpy volatile %d0, %s0, %len : !kgen.pointer<si32> -> !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  pop.memcpy %d1, %s1, %len : !kgen.pointer<si32> -> !kgen.pointer<si32>
  hlcf.return
}

// Copies of element 0 and element 2 leave element 1 between them, so the two
// ranges are not one.
// CHECK-LABEL: @copies_with_a_gap
// CHECK-NOT: scalar<index> = <12>
kgen.func @copies_with_a_gap() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c2 = kgen.param.constant: scalar<index> = <2>
  %len = kgen.param.constant: scalar<index> = <4>
  %src = pop.stack_allocation 1 x !pop.array<3, si32>
  %dst = pop.stack_allocation 1 x !pop.array<3, si32>
  %s0 = pop.array.gep %src[%c0] : <array<3, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<3, si32>>
  pop.memcpy %d0, %s0, %len : !kgen.pointer<si32> -> !kgen.pointer<si32>
  %s2 = pop.array.gep %src[%c2] : <array<3, si32>>
  %d2 = pop.array.gep %dst[%c2] : <array<3, si32>>
  pop.memcpy %d2, %s2, %len : !kgen.pointer<si32> -> !kgen.pointer<si32>
  hlcf.return
}


// A whole-aggregate pair is a copy on its own, so it needs no contiguity with
// a neighbour and no offset into the objects it joins -- only the knowledge
// that they are different objects. The destination here is reached through a
// runtime index, which leaves the offset unknown but the allocation plain.
// CHECK-LABEL: @whole_pair_runtime_offset
// CHECK-NOT: pop.store
// CHECK: pop.memcpy
// NO-FOLD-LABEL: @whole_pair_runtime_offset
// NO-FOLD: pop.store
kgen.func @whole_pair_runtime_offset(%i: !kgen.scalar<index>) {
  %src = pop.stack_allocation 1 x !pop.array<16, si8>
  %dst = pop.stack_allocation 4 x !pop.array<16, si8>
  %p = pop.offset %dst[%i] : !kgen.pointer<array<16, si8>>
  %v = pop.load %src : !kgen.pointer<array<16, si8>>
  pop.store %v, %p : !kgen.pointer<array<16, si8>>
  hlcf.return
}

// Both ends in the same allocation at unknown offsets may overlap, so the
// pair stays a pair.
// CHECK-LABEL: @whole_pair_same_allocation
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @whole_pair_same_allocation(%i: !kgen.scalar<index>, %j: !kgen.scalar<index>) {
  %a = pop.stack_allocation 4 x !pop.array<16, si8>
  %ps = pop.offset %a[%i] : !kgen.pointer<array<16, si8>>
  %pd = pop.offset %a[%j] : !kgen.pointer<array<16, si8>>
  %v = pop.load %ps : !kgen.pointer<array<16, si8>>
  pop.store %v, %pd : !kgen.pointer<array<16, si8>>
  hlcf.return
}



// A whole-aggregate pair whose store sits in a nested region is still one
// copy; it belongs where the store is, so the load moves with it.
// CHECK-LABEL: @pair_into_region
// CHECK-NOT: pop.load
// CHECK: pop.memcpy
kgen.func @pair_into_region(%c: !kgen.scalar<bool>,
                            %src: !kgen.pointer<array<128, si8>>) {
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  hlcf.if %c {
    pop.store %v, %dst : !kgen.pointer<array<128, si8>>
    hlcf.yield
  } else {
    hlcf.yield
  }
  hlcf.return
}

// Reading the source later than the load did is only safe while nothing in
// between writes it, and the region counts as in between.
// CHECK-LABEL: @pair_into_region_clobbered
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @pair_into_region_clobbered(%c: !kgen.scalar<bool>,
                                      %w: !pop.array<128, si8>) {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  hlcf.if %c {
    pop.store %w, %src : !kgen.pointer<array<128, si8>>
    pop.store %v, %dst : !kgen.pointer<array<128, si8>>
    hlcf.yield
  } else {
    hlcf.yield
  }
  hlcf.return
}



// An operation this pass cannot model reaches an allocation only through a
// pointer, and every pointer to a private allocation is one the escape walk
// already saw, so it cannot disturb the range.
// CHECK-LABEL: @private_ends_over_opaque_op
// CHECK-NOT: pop.store
// CHECK: pop.memcpy
kgen.func @private_ends_over_opaque_op() {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  "test.opaque"() : () -> ()
  pop.store %v, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// Once the source's address is out, an unmodelled operation may hold it.
// CHECK-LABEL: @escaped_source_over_opaque_op
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @escaped_source_over_opaque_op() {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  "test.capture"(%src) : (!kgen.pointer<array<128, si8>>) -> ()
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  "test.opaque"() : () -> ()
  pop.store %v, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// The address is out only once the operation that hands it out has run, so an
// escape positioned after the copy leaves the range private where the opaque
// operation sits.
// CHECK-LABEL: @source_escapes_after_copy
// CHECK-NOT: pop.load
// CHECK: pop.memcpy
// NO-FOLD-LABEL: @source_escapes_after_copy
// NO-FOLD-NOT: pop.memcpy
kgen.func @source_escapes_after_copy() {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  "test.opaque"() : () -> ()
  pop.store %v, %dst : !kgen.pointer<array<128, si8>>
  "test.capture"(%src) : (!kgen.pointer<array<128, si8>>) -> ()
  hlcf.return
}

// An escape between the load and the store hands the address to code that may
// run before the copy reads the source.
// CHECK-LABEL: @source_escapes_inside_copy
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @source_escapes_inside_copy() {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  "test.capture"(%src) : (!kgen.pointer<array<128, si8>>) -> ()
  "test.opaque"() : () -> ()
  pop.store %v, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// A loop puts the escape before the copy on the next pass, so its position in
// the block proves nothing.
// CHECK-LABEL: @source_escapes_after_copy_in_loop
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @source_escapes_after_copy_in_loop() {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  hlcf.loop {
    %v = pop.load %src : !kgen.pointer<array<128, si8>>
    "test.opaque"() : () -> ()
    pop.store %v, %dst : !kgen.pointer<array<128, si8>>
    "test.capture"(%src) : (!kgen.pointer<array<128, si8>>) -> ()
    hlcf.continue
  }
  hlcf.return
}

// A store through a pointer this pass can follow is visible, and privacy
// does not excuse it.
// CHECK-LABEL: @private_ends_explicit_store
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @private_ends_explicit_store(%w: !pop.array<128, si8>) {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  pop.store %w, %src : !kgen.pointer<array<128, si8>>
  pop.store %v, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}



// Overlap is a question about objects, not about allocations: a local
// allocation and a pointer the caller passed are different objects.
// CHECK-LABEL: @dst_is_argument
// CHECK-NOT: pop.load
// CHECK: pop.memcpy
kgen.func @dst_is_argument(%out: !kgen.pointer<array<128, si8>>,
                           %w: !pop.array<128, si8>) {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  pop.store %w, %src : !kgen.pointer<array<128, si8>>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  pop.store %v, %out : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// Two pointers the caller passed may name one object, and a copy may not
// overlap, so the pair stays a pair.
// CHECK-LABEL: @both_arguments
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @both_arguments(%in: !kgen.pointer<array<128, si8>>,
                          %out: !kgen.pointer<array<128, si8>>) {
  %v = pop.load %in : !kgen.pointer<array<128, si8>>
  pop.store %v, %out : !kgen.pointer<array<128, si8>>
  hlcf.return
}



// A lifetime start only brings storage into being, and the copy is written
// after it, so it leaves both ranges alone.
// CHECK-LABEL: @dst_lifetime_starts_between
// CHECK-NOT: pop.load
// CHECK: pop.memcpy
kgen.func @dst_lifetime_starts_between(%w: !pop.array<128, si8>) {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8> marked
  pop.store %w, %src : !kgen.pointer<array<128, si8>>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  pop.stack_alloc.lifetime.start(%dst) : !kgen.pointer<array<128, si8>>
  pop.store %v, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// Ending the source's lifetime takes its storage away before the copy would
// read it.
// CHECK-LABEL: @src_lifetime_ends_between
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @src_lifetime_ends_between(%w: !pop.array<128, si8>,
                                     %out: !kgen.pointer<array<128, si8>>) {
  %src = pop.stack_allocation 1 x !pop.array<128, si8> marked
  pop.stack_alloc.lifetime.start(%src) : !kgen.pointer<array<128, si8>>
  pop.store %w, %src : !kgen.pointer<array<128, si8>>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  pop.stack_alloc.lifetime.end(%src) : !kgen.pointer<array<128, si8>>
  pop.store %v, %out : !kgen.pointer<array<128, si8>>
  hlcf.return
}






// An address handed over as a number reaches the object exactly as well as a
// pointer does, and this walk cannot follow where the number goes, so it ends
// the guarantee just as a call would.
// CHECK-LABEL: @address_as_a_number
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @address_as_a_number(%pp: !kgen.pointer<pointer<array<128, si8>>>)
    -> !kgen.scalar<index> {
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %i = pop.pointer_to_index %dst : <array<128, si8>>
  %src = pop.load %pp : !kgen.pointer<pointer<array<128, si8>>>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  pop.store %v, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return %i : !kgen.scalar<index>
}

// A call may keep the address, and the pointer is only read from memory
// afterwards, so the load may return that very address.
// CHECK-LABEL: @call_then_load
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @call_then_load(%pp: !kgen.pointer<pointer<array<128, si8>>>) {
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %b = pop.pointer.bitcast %dst : !kgen.pointer<array<128, si8>> to !kgen.pointer<none>
  kgen.call @opaque_sink(%b) : (!kgen.pointer<none>) -> ()
  %src = pop.load %pp : !kgen.pointer<pointer<array<128, si8>>>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  pop.store %v, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// The allocation did not exist when the pointer was read, so nothing held its
// address to be read back, even though it escapes later.
// CHECK-LABEL: @alloc_after_unknown
// CHECK-NOT: pop.store %{{.*}}, %{{.*}} : !kgen.pointer<array<128, si8>>
// CHECK: pop.memcpy
kgen.func @alloc_after_unknown(%pp: !kgen.pointer<pointer<array<128, si8>>>,
                               %slot: !kgen.pointer<pointer<none>>) {
  %src = pop.load %pp : !kgen.pointer<pointer<array<128, si8>>>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %b = pop.pointer.bitcast %dst : !kgen.pointer<array<128, si8>> to !kgen.pointer<none>
  pop.store %b, %slot : !kgen.pointer<pointer<none>>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  pop.store %v, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// The allocation existed first and its address reached memory before the
// pointer was read.
// CHECK-LABEL: @alloc_before_unknown
// CHECK: pop.store %{{.*}}, %{{.*}} : !kgen.pointer<array<128, si8>>
// CHECK-NOT: pop.memcpy
kgen.func @alloc_before_unknown(%pp: !kgen.pointer<pointer<array<128, si8>>>,
                                %slot: !kgen.pointer<pointer<none>>) {
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %b = pop.pointer.bitcast %dst : !kgen.pointer<array<128, si8>> to !kgen.pointer<none>
  pop.store %b, %slot : !kgen.pointer<pointer<none>>
  %src = pop.load %pp : !kgen.pointer<pointer<array<128, si8>>>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  pop.store %v, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}

kgen.func @opaque_sink(%p: !kgen.pointer<none>) {
  hlcf.return
}

// The copy is written where the store is, so it reads the source there. An
// operation's regions run in between, and the privacy argument says nothing
// about a write the pass can see.
// CHECK-LABEL: @store_to_source_inside_region
// CHECK-NOT: pop.memcpy
kgen.func @store_to_source_inside_region(%c: !kgen.scalar<bool>,
                                         %v: !pop.array<128, si8>) {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %loaded = pop.load %src : !kgen.pointer<array<128, si8>>
  hlcf.if %c {
    pop.store %v, %src : !kgen.pointer<array<128, si8>>
    hlcf.yield
  } else {
    hlcf.yield
  }
  pop.store %loaded, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// A region is not opaque in itself: what it writes is what decides.
// CHECK-LABEL: @store_elsewhere_inside_region
// CHECK: pop.memcpy
kgen.func @store_elsewhere_inside_region(%c: !kgen.scalar<bool>,
                                         %v: !pop.array<128, si8>) {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  %other = pop.stack_allocation 1 x !pop.array<128, si8>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %loaded = pop.load %src : !kgen.pointer<array<128, si8>>
  hlcf.if %c {
    pop.store %v, %other : !kgen.pointer<array<128, si8>>
    hlcf.yield
  } else {
    hlcf.yield
  }
  pop.store %loaded, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// A copy writes its destination, exactly as a store does.
// CHECK-LABEL: @copy_over_the_source
// CHECK-COUNT-1: pop.memcpy
// CHECK-NOT: pop.memcpy
// NO-FOLD-LABEL: @copy_over_the_source
// NO-FOLD: pop.memcpy
kgen.func @copy_over_the_source(%from: !kgen.pointer<array<128, si8>>) {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %len = kgen.param.constant: scalar<index> = <128>
  %loaded = pop.load %src : !kgen.pointer<array<128, si8>>
  pop.memcpy %src, %from, %len : !kgen.pointer<array<128, si8>> -> !kgen.pointer<array<128, si8>>
  pop.store %loaded, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// A select carries one of two addresses, so a store through its result may
// land in either. The escape walk has to account for a pointer it cannot
// resolve back to the allocation, or the store compares as distinct from
// what it writes.
// CHECK-LABEL: @store_through_pointer_select
// CHECK-NOT: pop.memcpy
kgen.func @store_through_pointer_select(%c: !kgen.scalar<bool>,
                                        %v: !pop.array<128, si8>) {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %loaded = pop.load %src : !kgen.pointer<array<128, si8>>
  %p = pop.select %c, %src, %dst : !kgen.pointer<array<128, si8>>
  pop.store %v, %p : !kgen.pointer<array<128, si8>>
  pop.store %loaded, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// A region result carries the address out the same way a select does.
// CHECK-LABEL: @store_through_region_result
// CHECK-NOT: pop.memcpy
kgen.func @store_through_region_result(%c: !kgen.scalar<bool>,
                                       %v: !pop.array<128, si8>) {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %loaded = pop.load %src : !kgen.pointer<array<128, si8>>
  %p = hlcf.if %c -> !kgen.pointer<array<128, si8>> {
    hlcf.yield %src : !kgen.pointer<array<128, si8>>
  } else {
    hlcf.yield %dst : !kgen.pointer<array<128, si8>>
  }
  pop.store %v, %p : !kgen.pointer<array<128, si8>>
  pop.store %loaded, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// A union's members all start where the union does, so a store through one
// member writes the range another member spans.
// CHECK-LABEL: @store_through_union_member
// CHECK-NOT: pop.memcpy
kgen.func @store_through_union_member(%v: !kgen.scalar<index>) {
  %u = pop.stack_allocation 1 x !kgen.union<array<128, si8>, scalar<index>>
  %src = pop.union.bitcast %u : <union<array<128, si8>, scalar<index>>> as <array<128, si8>>
  %dst = pop.stack_allocation 1 x !pop.array<128, si8>
  %loaded = pop.load %src : !kgen.pointer<array<128, si8>>
  %m = pop.union.bitcast %u : <union<array<128, si8>, scalar<index>>> as <scalar<index>>
  pop.store %v, %m : !kgen.pointer<scalar<index>>
  pop.store %loaded, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// An atomic access orders this thread's writes against another thread's, so
// the read of the source may not move across it however the objects compare.
// CHECK-LABEL: @atomic_store_between
// CHECK-NOT: pop.memcpy
kgen.func @atomic_store_between(%c: index) {
  %src = pop.global_alloc "mco_atomic_src" 1 x !pop.array<128, si8>
  %dst = pop.global_alloc "mco_atomic_dst" 1 x !pop.array<128, si8>
  %ready = pop.global_alloc "mco_atomic_ready" 1 x index
  %loaded = pop.load %src : !kgen.pointer<array<128, si8>>
  pop.store atomic release %c, %ready : !kgen.pointer<index>
  pop.store %loaded, %dst : !kgen.pointer<array<128, si8>>
  hlcf.return
}


// A copy whose length is not a constant is not a slice this pass can place,
// so the run steps over it -- which is only safe while it leaves both ranges
// alone. Reading a third object does.
// CHECK-LABEL: @parametric_copy_of_third_object
// CHECK-NOT: pop.store
// CHECK: pop.memcpy %{{.*}}, %{{.*}}, %arg0 :
// CHECK: %[[LEN:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK-NEXT: pop.memcpy %{{.*}}, %{{.*}}, %[[LEN]] :
// CHECK-NEXT: hlcf.return
kgen.func @parametric_copy_of_third_object(%n: !kgen.scalar<index>) {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  %t1 = pop.stack_allocation 1 x !pop.array<2, si32>
  %t2 = pop.stack_allocation 1 x !pop.array<2, si32>
  %u1 = pop.array.gep %t1[%c0] : <array<2, si32>>
  %u2 = pop.array.gep %t2[%c0] : <array<2, si32>>
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  pop.memcpy %u1, %u2, %n : !kgen.pointer<si32> -> !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// The run writes its destination at its last store, so a copy reading that
// destination in between would export bytes not written yet.
// CHECK-LABEL: @parametric_copy_reads_destination
// CHECK-COUNT-2: pop.store
kgen.func @parametric_copy_reads_destination(%n: !kgen.scalar<index>) {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  %t1 = pop.stack_allocation 1 x !pop.array<2, si32>
  %u1 = pop.array.gep %t1[%c0] : <array<2, si32>>
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  pop.memcpy %u1, %d0, %n : !kgen.pointer<si32> -> !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// Extending a run over a region judges it by everything it runs: a write to
// the source inside one disturbs the range exactly as a write beside it does.
// CHECK-LABEL: @region_between_elements_writes_source
// CHECK-COUNT-2: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @region_between_elements_writes_source(%c: !kgen.scalar<bool>,
                                                 %w: si32) {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  hlcf.if %c {
    pop.store %w, %s0 : !kgen.pointer<si32>
    hlcf.yield
  } else {
    hlcf.yield
  }
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// An address put into an aggregate and taken back out is still the same
// address, so the allocation it points at has escaped this walk. Treating it
// as private would make two overlapping views of one allocation look
// distinct.
// CHECK-LABEL: @address_carried_through_an_aggregate
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @address_carried_through_an_aggregate(%w: !pop.array<129, si8>) {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 1 x !pop.array<129, si8>
  pop.store %w, %a : !kgen.pointer<array<129, si8>>
  %p0 = pop.array.gep %a[%c0] : <array<129, si8>>
  %p1 = pop.array.gep %a[%c1] : <array<129, si8>>
  %b0 = pop.pointer.bitcast %p0 : !kgen.pointer<si8> to !kgen.pointer<array<128, si8>>
  %b1 = pop.pointer.bitcast %p1 : !kgen.pointer<si8> to !kgen.pointer<array<128, si8>>
  %st = kgen.struct.create(%b1) : !kgen.struct<(pointer<array<128, si8>>)>
  %ex = kgen.struct.extract %st[0] : !kgen.struct<(pointer<array<128, si8>>)>
  %v = pop.load %b0 : !kgen.pointer<array<128, si8>>
  pop.store %v, %ex : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// Sinking a lifetime end keeps the storage alive for the copy only while it
// stays the same storage: a start in between begins a fresh, uninitialized
// one, which the copy would read instead.
// CHECK-LABEL: @source_lifetime_restarts_before_the_copy
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @source_lifetime_restarts_before_the_copy(
    %c: !kgen.scalar<bool>, %w: !pop.array<128, si8>,
    %out: !kgen.pointer<array<128, si8>>) {
  %src = pop.stack_allocation 1 x !pop.array<128, si8> marked
  pop.stack_alloc.lifetime.start(%src) : !kgen.pointer<array<128, si8>>
  pop.store %w, %src : !kgen.pointer<array<128, si8>>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  pop.stack_alloc.lifetime.end(%src) : !kgen.pointer<array<128, si8>>
  pop.stack_alloc.lifetime.start(%src) : !kgen.pointer<array<128, si8>>
  hlcf.if %c {
    pop.store %v, %out : !kgen.pointer<array<128, si8>>
    hlcf.yield
  } else {
    hlcf.yield
  }
  hlcf.return
}


// Ending the source's lifetime early is the only thing between the pair and
// the copy, so the end moves past the operation the copy is written inside and
// the storage outlives the read.
// CHECK-LABEL: @source_lifetime_end_sinks_past_the_copy
// CHECK: pop.stack_alloc.lifetime.start
// CHECK-NOT: pop.stack_alloc.lifetime.end
// CHECK: pop.memcpy
// CHECK: pop.stack_alloc.lifetime.end
kgen.func @source_lifetime_end_sinks_past_the_copy(
    %c: !kgen.scalar<bool>, %w: !pop.array<128, si8>,
    %out: !kgen.pointer<array<128, si8>>) {
  %src = pop.stack_allocation 1 x !pop.array<128, si8> marked
  pop.stack_alloc.lifetime.start(%src) : !kgen.pointer<array<128, si8>>
  pop.store %w, %src : !kgen.pointer<array<128, si8>>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  pop.stack_alloc.lifetime.end(%src) : !kgen.pointer<array<128, si8>>
  hlcf.if %c {
    pop.store %v, %out : !kgen.pointer<array<128, si8>>
    hlcf.yield
  } else {
    hlcf.yield
  }
  hlcf.return
}


// The pass reads the two ends only, so a pair into an allocation that is
// also read element-wise still folds.
// CHECK-LABEL: @pair_into_an_element_read_destination
// CHECK-NOT: pop.store
// CHECK: %[[A:.*]] = pop.stack_allocation
// CHECK-NEXT: %[[LEN:.*]] = kgen.param.constant: scalar<index> = <128>
// CHECK-NEXT: pop.memcpy %[[A]], %arg0, %[[LEN]]
kgen.func @pair_into_an_element_read_destination(
    %in: !kgen.pointer<array<16, index>>) -> index {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 1 x !pop.array<16, index>
  %v = pop.load %in : !kgen.pointer<array<16, index>>
  pop.store %v, %a : !kgen.pointer<array<16, index>>
  %g = pop.array.gep %a[%c1] : <array<16, index>>
  %l = pop.load %g : !kgen.pointer<index>
  hlcf.return %l : index
}


// The number carries the address back into a pointer, which then writes the
// range the run reads. Nothing about the conversion itself says it will not.
// CHECK-LABEL: @number_carries_the_address_back
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @number_carries_the_address_back(
    %w: !pop.array<128, si8>, %v: !pop.array<128, si8>,
    %out: !kgen.pointer<array<128, si8>>) {
  %src = pop.stack_allocation 1 x !pop.array<128, si8>
  %tmp = pop.stack_allocation 1 x !kgen.scalar<index>
  %i = pop.pointer_to_index %src : <array<128, si8>>
  pop.store %i, %tmp : !kgen.pointer<scalar<index>>
  %p = pop.pointer.bitcast %tmp : !kgen.pointer<scalar<index>> to !kgen.pointer<pointer<array<128, si8>>>
  %alias = pop.load %p : !kgen.pointer<pointer<array<128, si8>>>
  pop.store %w, %src : !kgen.pointer<array<128, si8>>
  %old = pop.load %src : !kgen.pointer<array<128, si8>>
  pop.store %v, %alias : !kgen.pointer<array<128, si8>>
  pop.store %old, %out : !kgen.pointer<array<128, si8>>
  hlcf.return
}

// The copy is written inside the region, so a lifetime restart in one of its
// regions still precedes the read and the end may not be sunk past it.
// CHECK-LABEL: @lifetime_restarts_inside_the_region
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
kgen.func @lifetime_restarts_inside_the_region(
    %c: !kgen.scalar<bool>, %w: !pop.array<128, si8>,
    %out: !kgen.pointer<array<128, si8>>) {
  %src = pop.stack_allocation 1 x !pop.array<128, si8> marked
  pop.stack_alloc.lifetime.start(%src) : !kgen.pointer<array<128, si8>>
  pop.store %w, %src : !kgen.pointer<array<128, si8>>
  %v = pop.load %src : !kgen.pointer<array<128, si8>>
  pop.stack_alloc.lifetime.end(%src) : !kgen.pointer<array<128, si8>>
  hlcf.if %c {
    pop.stack_alloc.lifetime.start(%src) : !kgen.pointer<array<128, si8>>
    pop.store %v, %out : !kgen.pointer<array<128, si8>>
    hlcf.yield
  } else {
    hlcf.yield
  }
  hlcf.return
}

// Fields copied in order cover one contiguous range at each end, which the
// offsets a `kgen.struct.gep` states establish.
// CHECK-LABEL: @struct_fields_in_order
// CHECK-NOT: pop.store
// CHECK: %[[LEN:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK-NEXT: pop.memcpy %{{.*}}, %{{.*}}, %[[LEN]]
// CHECK-NEXT: hlcf.return
// NO-FOLD-LABEL: @struct_fields_in_order
// NO-FOLD-COUNT-2: pop.store
kgen.func @struct_fields_in_order() {
  %src = pop.stack_allocation 1 x !kgen.struct<(si32, si32)>
  %dst = pop.stack_allocation 1 x !kgen.struct<(si32, si32)>
  %s0 = kgen.struct.gep %src[0] : <struct<(si32, si32)>>
  %d0 = kgen.struct.gep %dst[0] : <struct<(si32, si32)>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s1 = kgen.struct.gep %src[1] : <struct<(si32, si32)>>
  %d1 = kgen.struct.gep %dst[1] : <struct<(si32, si32)>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// A `kgen.struct.gep` that selects through two levels sums one offset per
// level, so the two fields it reaches are still adjacent.
// CHECK-LABEL: @nested_struct_fields_in_order
// CHECK-NOT: pop.store
// CHECK: %[[LEN:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK-NEXT: pop.memcpy %{{.*}}, %{{.*}}, %[[LEN]]
// CHECK-NEXT: hlcf.return
// NO-FOLD-LABEL: @nested_struct_fields_in_order
// NO-FOLD-COUNT-2: pop.store
kgen.func @nested_struct_fields_in_order() {
  %src = pop.stack_allocation 1 x !kgen.struct<(si32, struct<(si32, si32)>)>
  %dst = pop.stack_allocation 1 x !kgen.struct<(si32, struct<(si32, si32)>)>
  %s0 = kgen.struct.gep %src[1][0] : <struct<(si32, struct<(si32, si32)>)>>
  %d0 = kgen.struct.gep %dst[1][0] : <struct<(si32, struct<(si32, si32)>)>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s1 = kgen.struct.gep %src[1][1] : <struct<(si32, struct<(si32, si32)>)>>
  %d1 = kgen.struct.gep %dst[1][1] : <struct<(si32, struct<(si32, si32)>)>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// An atomic access has an ordering that `pop.memcpy` cannot carry, so the
// pair stays.
// CHECK-LABEL: @atomic_pair
// CHECK-NOT: pop.memcpy
// CHECK: pop.load atomic acquire
// CHECK-NOT: pop.memcpy
// CHECK: hlcf.return
kgen.func @atomic_pair() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load atomic acquire %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// A non-temporal load requests a cache hint that `pop.memcpy` cannot carry,
// so the pair stays.
// CHECK-LABEL: @nontemporal_load
// CHECK-NOT: pop.memcpy
// CHECK: pop.load{{ +}}nontemporal
// CHECK-NOT: pop.memcpy
// CHECK: hlcf.return
kgen.func @nontemporal_load() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load nontemporal<1> %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// The source range is contiguous and the destination range has a gap, so the
// pairs do not make one copy.
// CHECK-LABEL: @gap_in_the_destination_only
// CHECK-NOT: pop.memcpy
// CHECK: hlcf.return
kgen.func @gap_in_the_destination_only() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %c2 = kgen.param.constant: scalar<index> = <2>
  %src = pop.stack_allocation 1 x !pop.array<4, si32>
  %dst = pop.stack_allocation 1 x !pop.array<4, si32>
  %s0 = pop.array.gep %src[%c0] : <array<4, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<4, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<4, si32>>
  %d2 = pop.array.gep %dst[%c2] : <array<4, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d2 : !kgen.pointer<si32>
  hlcf.return
}

// The offsets continue, but the second store writes another allocation. One
// copy would write element 1 of the first destination.
// CHECK-LABEL: @destination_changes_allocation
// CHECK-NOT: pop.memcpy
// CHECK: hlcf.return
kgen.func @destination_changes_allocation() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dsta = pop.stack_allocation 1 x !pop.array<2, si32>
  %dstb = pop.stack_allocation 1 x !pop.array<2, si32>
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dsta[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dstb[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// A `debuginfo.value` is a second user of the loaded value, and `pop.memcpy`
// produces no value for it. That pair stays, and the other pair alone is
// under the minimum.
// CHECK-LABEL: @loaded_value_with_a_debug_user
// CHECK-NOT: pop.memcpy
// CHECK: debuginfo.value
// CHECK-NOT: pop.memcpy
// CHECK: hlcf.return
kgen.func @loaded_value_with_a_debug_user() {
  %c0 = kgen.param.constant: scalar<index> = <0> loc(#loc)
  %c1 = kgen.param.constant: scalar<index> = <1> loc(#loc)
  %src = pop.stack_allocation 1 x !pop.array<2, si32> loc(#loc)
  %dst = pop.stack_allocation 1 x !pop.array<2, si32> loc(#loc)
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>> loc(#loc)
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>> loc(#loc)
  %v0 = pop.load %s0 : !kgen.pointer<si32> loc(#loc)
  debuginfo.value #var = %v0 : si32 loc(#loc)
  pop.store %v0, %d0 : !kgen.pointer<si32> loc(#loc)
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>> loc(#loc)
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>> loc(#loc)
  %v1 = pop.load %s1 : !kgen.pointer<si32> loc(#loc)
  pop.store %v1, %d1 : !kgen.pointer<si32> loc(#loc)
  hlcf.return loc(#loc)
}

// A volatile copy between two other allocations reads and writes neither
// range, so the run steps over it. The volatile copy itself stays as it is.
// CHECK-LABEL: @volatile_copy_of_a_third_object
// CHECK-NOT: pop.store
// CHECK: pop.memcpy volatile
// CHECK: %[[LEN:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK-NEXT: pop.memcpy %{{.*}}, %{{.*}}, %[[LEN]]
// CHECK-NEXT: hlcf.return
kgen.func @volatile_copy_of_a_third_object() {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %len = kgen.param.constant: scalar<index> = <4>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  %t1 = pop.stack_allocation 1 x si32
  %t2 = pop.stack_allocation 1 x si32
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %v0 = pop.load %s0 : !kgen.pointer<si32>
  pop.store %v0, %d0 : !kgen.pointer<si32>
  pop.memcpy volatile %t1, %t2, %len : !kgen.pointer<si32> -> !kgen.pointer<si32>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  %v1 = pop.load %s1 : !kgen.pointer<si32>
  pop.store %v1, %d1 : !kgen.pointer<si32>
  hlcf.return
}

// The `hlcf.break` leaves the loop between the two stores. A copy at the
// second store would skip the write of element 0 on that path, and the load
// after the loop reads element 0.
// CHECK-LABEL: @early_exit_between_two_elements
// CHECK-NOT: pop.memcpy
// CHECK: pop.store
// CHECK: hlcf.break
// CHECK: pop.store
// CHECK-NOT: pop.memcpy
// CHECK: hlcf.return
kgen.func @early_exit_between_two_elements(%c: !kgen.scalar<bool>) -> si32 {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  hlcf.loop {
    %v0 = pop.load %s0 : !kgen.pointer<si32>
    pop.store %v0, %d0 : !kgen.pointer<si32>
    hlcf.if %c {
      hlcf.break
    } else {
      hlcf.yield
    }
    %v1 = pop.load %s1 : !kgen.pointer<si32>
    pop.store %v1, %d1 : !kgen.pointer<si32>
    hlcf.break
  }
  %r = pop.load %d0 : !kgen.pointer<si32>
  hlcf.return %r : si32
}

// Both regions of the `hlcf.if` yield to the operation after it, so every
// path reaches the second store and the run continues across it.
// CHECK-LABEL: @branch_without_exit_between_two_elements
// CHECK-NOT: pop.store
// CHECK: hlcf.if
// CHECK: %[[LEN:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK-NEXT: pop.memcpy %{{.*}}, %{{.*}}, %[[LEN]]
// CHECK-NEXT: hlcf.break
kgen.func @branch_without_exit_between_two_elements(
    %c: !kgen.scalar<bool>) -> si32 {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %src = pop.stack_allocation 1 x !pop.array<2, si32>
  %dst = pop.stack_allocation 1 x !pop.array<2, si32>
  %s0 = pop.array.gep %src[%c0] : <array<2, si32>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, si32>>
  %s1 = pop.array.gep %src[%c1] : <array<2, si32>>
  %d1 = pop.array.gep %dst[%c1] : <array<2, si32>>
  hlcf.loop {
    %v0 = pop.load %s0 : !kgen.pointer<si32>
    pop.store %v0, %d0 : !kgen.pointer<si32>
    hlcf.if %c {
      hlcf.yield
    } else {
      hlcf.yield
    }
    %v1 = pop.load %s1 : !kgen.pointer<si32>
    pop.store %v1, %d1 : !kgen.pointer<si32>
    hlcf.break
  }
  %r = pop.load %d0 : !kgen.pointer<si32>
  hlcf.return %r : si32
}

// An element load of the source stands between the whole-aggregate load and
// its store. A read does not change the source, and the copy stays where the
// store was, so the pair still folds.
// CHECK-LABEL: @whole_pair_over_a_read_of_the_source
// CHECK: %[[SRC:.*]] = pop.stack_allocation
// CHECK-NEXT: %[[DST:.*]] = pop.stack_allocation
// CHECK-NOT: pop.store
// CHECK: %[[E:.*]] = pop.load
// CHECK-NEXT: %[[LEN:.*]] = kgen.param.constant: scalar<index> = <16>
// CHECK-NEXT: pop.memcpy %[[DST]], %[[SRC]], %[[LEN]]
// CHECK-NEXT: hlcf.return %[[E]]
kgen.func @whole_pair_over_a_read_of_the_source() -> si8 {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %src = pop.stack_allocation 1 x !pop.array<16, si8>
  %dst = pop.stack_allocation 1 x !pop.array<16, si8>
  %v = pop.load %src : !kgen.pointer<array<16, si8>>
  %g = pop.array.gep %src[%c0] : <array<16, si8>>
  %e = pop.load %g : !kgen.pointer<si8>
  pop.store %v, %dst : !kgen.pointer<array<16, si8>>
  hlcf.return %e : si8
}

// The same with a store to an element of the source in between. The copy
// would read the new byte, so the pair stays.
// CHECK-LABEL: @whole_pair_over_a_write_of_the_source
// CHECK-NOT: pop.memcpy
// CHECK: hlcf.return
kgen.func @whole_pair_over_a_write_of_the_source(%x: si8) {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %src = pop.stack_allocation 1 x !pop.array<16, si8>
  %dst = pop.stack_allocation 1 x !pop.array<16, si8>
  %v = pop.load %src : !kgen.pointer<array<16, si8>>
  %g = pop.array.gep %src[%c0] : <array<16, si8>>
  pop.store %x, %g : !kgen.pointer<si8>
  pop.store %v, %dst : !kgen.pointer<array<16, si8>>
  hlcf.return
}

}
