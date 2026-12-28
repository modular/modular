// A `pop.memcpy` that covers a whole allocation through a pointer of the
// allocated type is the `pop.load` or `pop.store` it stands for, so the
// allocation stays promotable. Where both operands promote, and where the
// other operand addresses an argument. Anywhere else one operand alone gives
// the other a whole-aggregate load or store against memory that the function
// owns.
//
// RUN: kgen-opt -mem-2-reg -allow-unregistered-dialect -split-input-file %s | FileCheck %s

!subroutine = !debuginfo.subroutine<() -> (): DW_CC_normal>
#subprogram = #debuginfo.subprogram<sourceName = <"q">> : !subroutine
#var = #debuginfo.local_variable<scope = #subprogram, name = "q"> : !debuginfo.ti.ptr<index>
#fileLoc = loc("foo.mlir":0:0)
#loc = loc(fused<#subprogram>[#fileLoc])

module attributes {M.target_info = #M.target<triple = "x86_64-unknown-linux-gnu", arch = "", features = "", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width = 128>} {

// The source is a pointer the caller passed. It sits in no allocation, so the
// load promotion writes against it addresses memory the function does not
// own.
// CHECK-LABEL: @copy_into_allocation
// CHECK-NOT: pop.stack_allocation
// CHECK-NOT: pop.memcpy
// CHECK: %[[V:.*]] = pop.load %arg0
// CHECK: hlcf.return %[[V]]
kgen.func @copy_into_allocation(%src: !kgen.pointer<array<17, index>>) -> !pop.array<17, index> {
  %len = kgen.param.constant: scalar<index> = <136>
  %dst = pop.stack_allocation 1 x !pop.array<17, index>
  pop.memcpy %dst, %src, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  %v = pop.load %dst : !kgen.pointer<array<17, index>>
  hlcf.return %v : !pop.array<17, index>
}

// The destination is a pointer the caller passed, so the store promotion
// writes against it is the one the source already held.
// CHECK-LABEL: @copy_out_of_allocation
// CHECK-NOT: pop.stack_allocation
// CHECK-NOT: pop.memcpy
// CHECK: pop.store %arg0, %arg1
kgen.func @copy_out_of_allocation(%v: !pop.array<17, index>, %dst: !kgen.pointer<array<17, index>>) {
  %len = kgen.param.constant: scalar<index> = <136>
  %src = pop.stack_allocation 1 x !pop.array<17, index>
  pop.store %v, %src : !kgen.pointer<array<17, index>>
  pop.memcpy %dst, %src, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  hlcf.return
}

// Both ends promoted: the value moves from one binding to the other with no
// memory access at all.
// CHECK-LABEL: @copy_between_allocations
// CHECK-NOT: pop.stack_allocation
// CHECK-NOT: pop.memcpy
// CHECK: hlcf.return %arg0
kgen.func @copy_between_allocations(%v: !pop.array<17, index>) -> !pop.array<17, index> {
  %len = kgen.param.constant: scalar<index> = <136>
  %src = pop.stack_allocation 1 x !pop.array<17, index>
  %dst = pop.stack_allocation 1 x !pop.array<17, index>
  pop.store %v, %src : !kgen.pointer<array<17, index>>
  pop.memcpy %dst, %src, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  %w = pop.load %dst : !kgen.pointer<array<17, index>>
  hlcf.return %w : !pop.array<17, index>
}

// The destination allocation escapes, so it cannot be promoted, and the
// source stays in memory with it.
// CHECK-LABEL: @copy_into_unpromotable_allocation
// CHECK: %[[SRC:.*]] = pop.stack_allocation
// CHECK-NEXT: %[[DST:.*]] = pop.stack_allocation
// CHECK-NEXT: pop.store %arg0, %[[SRC]]
// CHECK-NEXT: pop.memcpy %[[DST]], %[[SRC]]
kgen.func @copy_into_unpromotable_allocation(%v: !pop.array<17, index>) {
  %len = kgen.param.constant: scalar<index> = <136>
  %src = pop.stack_allocation 1 x !pop.array<17, index>
  %dst = pop.stack_allocation 1 x !pop.array<17, index>
  pop.store %v, %src : !kgen.pointer<array<17, index>>
  pop.memcpy %dst, %src, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  "test.escape"(%dst) : (!kgen.pointer<array<17, index>>) -> ()
  hlcf.return
}

// A pointer a GEP derives from an allocation is not an argument, and the
// function owns the memory behind it, so the copy stays a copy.
// CHECK-LABEL: @copy_to_derived_pointer_stays_in_memory
// CHECK: pop.stack_allocation
// CHECK: pop.memcpy
kgen.func @copy_to_derived_pointer_stays_in_memory(%v: !pop.array<17, index>) {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %len = kgen.param.constant: scalar<index> = <136>
  %src = pop.stack_allocation 1 x !pop.array<17, index>
  %dst = pop.stack_allocation 1 x !pop.array<2, array<17, index>>
  %d0 = pop.array.gep %dst[%c0] : <array<2, array<17, index>>>
  pop.store %v, %src : !kgen.pointer<array<17, index>>
  pop.memcpy %d0, %src, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  "test.escape"(%dst) : (!kgen.pointer<array<2, array<17, index>>>) -> ()
  hlcf.return
}

// A copy shorter than the allocation leaves part of it unwritten, so the value
// it holds is not the one the copy carries.
// CHECK-LABEL: @partial_copy_stays_in_memory
// CHECK: pop.stack_allocation
// CHECK: pop.memcpy
kgen.func @partial_copy_stays_in_memory(%src: !kgen.pointer<array<17, index>>) -> !pop.array<17, index> {
  %len = kgen.param.constant: scalar<index> = <8>
  %dst = pop.stack_allocation 1 x !pop.array<17, index>
  pop.memcpy %dst, %src, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  %v = pop.load %dst : !kgen.pointer<array<17, index>>
  hlcf.return %v : !pop.array<17, index>
}

// A copy running past the allocation reads bytes the promoted value does not
// cover.
// CHECK-LABEL: @oversized_copy_stays_in_memory
// CHECK: pop.stack_allocation
// CHECK: pop.memcpy
kgen.func @oversized_copy_stays_in_memory(%src: !kgen.pointer<array<17, index>>) -> !pop.array<17, index> {
  %len = kgen.param.constant: scalar<index> = <144>
  %dst = pop.stack_allocation 1 x !pop.array<17, index>
  pop.memcpy %dst, %src, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  %v = pop.load %dst : !kgen.pointer<array<17, index>>
  hlcf.return %v : !pop.array<17, index>
}

// A volatile copy is an access the promoted value would drop.
// CHECK-LABEL: @volatile_copy_stays_in_memory
// CHECK: pop.stack_allocation
// CHECK: pop.memcpy
kgen.func @volatile_copy_stays_in_memory(%src: !kgen.pointer<array<17, index>>) -> !pop.array<17, index> {
  %len = kgen.param.constant: scalar<index> = <136>
  %dst = pop.stack_allocation 1 x !pop.array<17, index>
  pop.memcpy volatile %dst, %src, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  %v = pop.load %dst : !kgen.pointer<array<17, index>>
  hlcf.return %v : !pop.array<17, index>
}

// A multi-element allocation holds more than the one value promotion binds, so
// a copy covering only its first element is partial.
// CHECK-LABEL: @multi_element_allocation_stays_in_memory
// CHECK: pop.stack_allocation
// CHECK: pop.memcpy
kgen.func @multi_element_allocation_stays_in_memory(%src: !kgen.pointer<array<17, index>>) -> !pop.array<17, index> {
  %len = kgen.param.constant: scalar<index> = <136>
  %dst = pop.stack_allocation 2 x !pop.array<17, index>
  pop.memcpy %dst, %src, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  %v = pop.load %dst : !kgen.pointer<array<17, index>>
  hlcf.return %v : !pop.array<17, index>
}

// One unpromotable allocation withdraws every allocation that copies into it,
// not just the first the withdrawal reaches.
// CHECK-LABEL: @many_partners_of_unpromotable
// CHECK-COUNT-3: pop.memcpy
// CHECK-NOT: pop.memcpy
kgen.func @many_partners_of_unpromotable(%v: !pop.array<17, index>) {
  %len = kgen.param.constant: scalar<index> = <136>
  %hub = pop.stack_allocation 1 x !pop.array<17, index>
  %a0 = pop.stack_allocation 1 x !pop.array<17, index>
  pop.store %v, %a0 : !kgen.pointer<array<17, index>>
  pop.memcpy %hub, %a0, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  %a1 = pop.stack_allocation 1 x !pop.array<17, index>
  pop.store %v, %a1 : !kgen.pointer<array<17, index>>
  pop.memcpy %hub, %a1, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  %a2 = pop.stack_allocation 1 x !pop.array<17, index>
  pop.store %v, %a2 : !kgen.pointer<array<17, index>>
  pop.memcpy %hub, %a2, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  "test.escape"(%hub) : (!kgen.pointer<array<17, index>>) -> ()
  hlcf.return
}

// An allocation nothing reads holds dead writes, so the copy into it and the
// allocation itself go away.
// CHECK-LABEL: @copy_into_unread_allocation
// CHECK-NOT: pop.stack_allocation
// CHECK-NOT: pop.memcpy
kgen.func @copy_into_unread_allocation(%src: !kgen.pointer<array<17, index>>) {
  %len = kgen.param.constant: scalar<index> = <136>
  %dst = pop.stack_allocation 1 x !pop.array<17, index>
  pop.memcpy %dst, %src, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  hlcf.return
}

// A copy whose operands are the same pointer reads the allocation and writes
// it, so the allocation is live and the copy counts as two uses.
// CHECK-LABEL: @self_copy_reads_the_allocation
// CHECK: pop.stack_allocation
// CHECK: pop.store
// CHECK: pop.memcpy
kgen.func @self_copy_reads_the_allocation(%v: !pop.array<17, index>) {
  %len = kgen.param.constant: scalar<index> = <136>
  %a = pop.stack_allocation 1 x !pop.array<17, index>
  pop.store %v, %a : !kgen.pointer<array<17, index>>
  pop.memcpy %a, %a, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  hlcf.return
}


// The copy's other operand is defined by a `kgen.struct.gep`, not a
// `pop.stack_allocation`. This end holds a scalar, so the copy stands for a
// load of it and the allocation promotes.
// CHECK-LABEL: @copy_from_an_element_access_promotes
// CHECK-NOT: pop.stack_allocation
// CHECK: %[[G:.*]] = kgen.struct.gep %arg0[0]
// CHECK: %[[V:.*]] = pop.load %[[G]]
// CHECK: hlcf.return %[[V]]
kgen.func @copy_from_an_element_access_promotes(
    %src: !kgen.pointer<struct<(index, index)>>) -> index {
  %a = pop.stack_allocation 1 x index
  %g = kgen.struct.gep %src[0] : <struct<(index, index)>>
  %len = kgen.param.constant: scalar<index> = <8>
  pop.memcpy %a, %g, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %v = pop.load %a : !kgen.pointer<index>
  hlcf.return %v : index
}

// The same with the allocation as operand 1. The copy stands for a store of
// the promoted value against the other operand's address.
// CHECK-LABEL: @copy_to_an_element_access_promotes
// CHECK-NOT: pop.stack_allocation
// CHECK: %[[G:.*]] = kgen.struct.gep %arg0[1]
// CHECK: pop.store %arg1, %[[G]]
kgen.func @copy_to_an_element_access_promotes(
    %dst: !kgen.pointer<struct<(index, index)>>, %x: index) {
  %a = pop.stack_allocation 1 x index
  pop.store %x, %a : !kgen.pointer<index>
  %g = kgen.struct.gep %dst[1] : <struct<(index, index)>>
  %len = kgen.param.constant: scalar<index> = <8>
  pop.memcpy %g, %a, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  hlcf.return
}

// An aggregate allocation still needs both operands to promote. The source
// is a loaded pointer, which is neither an allocation nor an argument, so the
// load that the copy stands for would read a whole aggregate from memory
// this function can own.
// CHECK-LABEL: @aggregate_copy_from_a_loaded_pointer_stays
// CHECK: %[[A:.*]] = pop.stack_allocation 1 x struct<(index, index)>
// CHECK-NEXT: %[[P:.*]] = pop.load %arg0
// CHECK: pop.memcpy %[[A]], %[[P]]
// CHECK-NEXT: %[[V:.*]] = pop.load %[[A]]
// CHECK-NEXT: hlcf.return %[[V]]
kgen.func @aggregate_copy_from_a_loaded_pointer_stays(
    %pp: !kgen.pointer<pointer<struct<(index, index)>>>) -> !kgen.struct<(index, index)> {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %p = pop.load %pp : !kgen.pointer<pointer<struct<(index, index)>>>
  %len = kgen.param.constant: scalar<index> = <16>
  pop.memcpy %a, %p, %len : !kgen.pointer<struct<(index, index)>> -> !kgen.pointer<struct<(index, index)>>
  %v = pop.load %a : !kgen.pointer<struct<(index, index)>>
  hlcf.return %v : !kgen.struct<(index, index)>
}

// A bitcast of the allocation reaches the same bytes under another pointee
// type, and the copy moves bytes. The allocation promotes, and the copy is
// the load it stands for.
// CHECK-LABEL: @copy_through_a_pointer_bitcast_promotes
// CHECK-NOT: pop.stack_allocation
// CHECK-NOT: pop.memcpy
// CHECK: %[[P:.*]] = pop.pointer.bitcast %arg0
// CHECK: %[[V:.*]] = pop.load %[[P]]
// CHECK: hlcf.return %[[V]]
kgen.func @copy_through_a_pointer_bitcast_promotes(
    %src: !kgen.pointer<scalar<si64>>) -> index {
  %a = pop.stack_allocation 1 x index
  %len = kgen.param.constant: scalar<index> = <8>
  %b = pop.pointer.bitcast %a : !kgen.pointer<index> to !kgen.pointer<scalar<si64>>
  pop.memcpy %b, %src, %len : !kgen.pointer<scalar<si64>> -> !kgen.pointer<scalar<si64>>
  %v = pop.load %a : !kgen.pointer<index>
  hlcf.return %v : index
}

// A load through the bitcast reads a type the allocation does not hold.
// Promotion holds one value of one type, so the allocation stays.
// CHECK-LABEL: @load_through_a_pointer_bitcast_stays
// CHECK: pop.stack_allocation
kgen.func @load_through_a_pointer_bitcast_stays(%x: index) -> !kgen.scalar<f64> {
  %a = pop.stack_allocation 1 x index
  pop.store %x, %a : !kgen.pointer<index>
  %b = pop.pointer.bitcast %a : !kgen.pointer<index> to !kgen.pointer<scalar<f64>>
  %v = pop.load %b : !kgen.pointer<scalar<f64>>
  hlcf.return %v : !kgen.scalar<f64>
}

// A bitcast that changes the address space reaches other memory.
// CHECK-LABEL: @copy_through_an_address_space_cast_stays
// CHECK: pop.stack_allocation
// CHECK: pop.memcpy
kgen.func @copy_through_an_address_space_cast_stays(
    %src: !kgen.pointer<index, 3>) -> index {
  %a = pop.stack_allocation 1 x index
  %len = kgen.param.constant: scalar<index> = <8>
  %b = pop.pointer.bitcast %a : !kgen.pointer<index> to !kgen.pointer<index, 3>
  pop.memcpy %b, %src, %len : !kgen.pointer<index, 3> -> !kgen.pointer<index, 3>
  %v = pop.load %a : !kgen.pointer<index>
  hlcf.return %v : index
}

// The bitcast joins an `index` allocation and a `scalar<si64>` allocation of
// the same size. A promotion of both would bind the destination to an
// `index` value, so neither promotes.
// CHECK-LABEL: @copy_between_allocations_of_two_types_stays
// CHECK: %[[A:.*]] = pop.stack_allocation 1 x index
// CHECK-NEXT: %[[D:.*]] = pop.stack_allocation 1 x scalar<si64>
// CHECK: pop.memcpy %[[D]],
// CHECK: %[[V:.*]] = pop.load %[[D]]
// CHECK: hlcf.return %[[V]]
kgen.func @copy_between_allocations_of_two_types_stays(%x: index) -> !kgen.scalar<si64> {
  %a = pop.stack_allocation 1 x index
  %d = pop.stack_allocation 1 x !kgen.scalar<si64>
  pop.store %x, %a : !kgen.pointer<index>
  %b = pop.pointer.bitcast %a : !kgen.pointer<index> to !kgen.pointer<scalar<si64>>
  %len = kgen.param.constant: scalar<index> = <8>
  pop.memcpy %d, %b, %len : !kgen.pointer<scalar<si64>> -> !kgen.pointer<scalar<si64>>
  %v = pop.load %d : !kgen.pointer<scalar<si64>>
  hlcf.return %v : !kgen.scalar<si64>
}

// The copy writes the allocation in one region of the `hlcf.if`, so the
// value is variant across it. The `then` region yields the load that the
// copy stands for, and the `else` region yields the stored value.
// CHECK-LABEL: @copy_into_allocation_in_a_branch
// CHECK-NOT: pop.stack_allocation
// CHECK: %[[R:.*]] = hlcf.if %arg0 -> index {
// CHECK-NEXT: %[[L:.*]] = pop.load %arg2
// CHECK-NEXT: hlcf.yield %[[L]] : index
// CHECK-NEXT: } else {
// CHECK-NEXT: hlcf.yield %arg1 : index
// CHECK: hlcf.return %[[R]]
kgen.func @copy_into_allocation_in_a_branch(
    %c: !kgen.scalar<bool>, %x: index, %src: !kgen.pointer<index>) -> index {
  %a = pop.stack_allocation 1 x index
  pop.store %x, %a : !kgen.pointer<index>
  %len = kgen.param.constant: scalar<index> = <8>
  hlcf.if %c {
    pop.memcpy %a, %src, %len : !kgen.pointer<index> -> !kgen.pointer<index>
    hlcf.yield
  } else {
    hlcf.yield
  }
  %v = pop.load %a : !kgen.pointer<index>
  hlcf.return %v : index
}

// Both allocations promote, and the copy sits in a loop. The destination is
// variant across the loop and leaves it with the value of the source.
// CHECK-LABEL: @copy_between_allocations_in_a_loop
// CHECK-NOT: pop.stack_allocation
// CHECK-NOT: pop.memcpy
// CHECK: %[[R:.*]] = hlcf.loop () -> index {
// CHECK-NEXT: hlcf.break %arg1 : index
// CHECK: hlcf.return %[[R]]
kgen.func @copy_between_allocations_in_a_loop(%x: index, %y: index) -> index {
  %a = pop.stack_allocation 1 x index
  %b = pop.stack_allocation 1 x index
  pop.store %x, %a : !kgen.pointer<index>
  pop.store %y, %b : !kgen.pointer<index>
  %len = kgen.param.constant: scalar<index> = <8>
  hlcf.loop {
    pop.memcpy %a, %b, %len : !kgen.pointer<index> -> !kgen.pointer<index>
    hlcf.break
  }
  %v = pop.load %a : !kgen.pointer<index>
  hlcf.return %v : index
}

// The source is an argument of the loop region, not a parameter that the
// caller supplied. It can hold the address of a local allocation, so the
// aggregate stays in memory.
// CHECK-LABEL: @aggregate_copy_from_a_region_argument_stays
// CHECK: %[[A:.*]] = pop.stack_allocation 1 x array<2, index>
// CHECK-NEXT: pop.memcpy %[[A]], %arg1
// CHECK-NEXT: pop.load %[[A]]
kgen.func @aggregate_copy_from_a_region_argument_stays(
    %src: !kgen.pointer<array<2, index>>) -> !pop.array<2, index> {
  %len = kgen.param.constant: scalar<index> = <16>
  %r = hlcf.loop (%p = %src : !kgen.pointer<array<2, index>>) -> !pop.array<2, index> {
    %a = pop.stack_allocation 1 x !pop.array<2, index>
    pop.memcpy %a, %p, %len : !kgen.pointer<array<2, index>> -> !kgen.pointer<array<2, index>>
    %v = pop.load %a : !kgen.pointer<array<2, index>>
    hlcf.break %v : !pop.array<2, index>
  }
  hlcf.return %r : !pop.array<2, index>
}

// A `pop.array.gep`, a `pop.offset` and a `pop.union.bitcast` each stay
// inside the object that the parameter points at, so each copy becomes a
// load from that address.
// CHECK-LABEL: @aggregate_copy_from_an_argument_through_three_hops
// CHECK-NOT: pop.stack_allocation
// CHECK-NOT: pop.memcpy
// CHECK: %[[G:.*]] = pop.array.gep %arg0
// CHECK-NEXT: pop.load %[[G]]
// CHECK-NEXT: %[[O:.*]] = pop.offset %arg1
// CHECK-NEXT: pop.load %[[O]]
// CHECK-NEXT: %[[U:.*]] = pop.union.bitcast %arg2
// CHECK-NEXT: %[[V:.*]] = pop.load %[[U]]
// CHECK-NEXT: hlcf.return %[[V]]
kgen.func @aggregate_copy_from_an_argument_through_three_hops(
    %arr: !kgen.pointer<array<2, array<2, index>>>,
    %ptr: !kgen.pointer<array<2, index>>,
    %un: !kgen.pointer<!pop.union<array<2, index>, i64>>) -> !pop.array<2, index> {
  %len = kgen.param.constant: scalar<index> = <16>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 1 x !pop.array<2, index>
  %g = pop.array.gep %arr[%c1] : <array<2, array<2, index>>>
  pop.memcpy %a, %g, %len : !kgen.pointer<array<2, index>> -> !kgen.pointer<array<2, index>>
  %o = pop.offset %ptr[%c1] : !kgen.pointer<array<2, index>>
  pop.memcpy %a, %o, %len : !kgen.pointer<array<2, index>> -> !kgen.pointer<array<2, index>>
  %u = pop.union.bitcast %un : !kgen.pointer<!pop.union<array<2, index>, i64>> as !kgen.pointer<array<2, index>>
  pop.memcpy %a, %u, %len : !kgen.pointer<array<2, index>> -> !kgen.pointer<array<2, index>>
  %v = pop.load %a : !kgen.pointer<array<2, index>>
  hlcf.return %v : !pop.array<2, index>
}

// `%c` escapes. `%b` copies into it, and `%a` copies into `%b`, so the
// rejection of `%c` reaches `%a` through `%b` and all three stay.
// CHECK-LABEL: @chain_to_an_unpromotable_allocation
// CHECK: %[[A:.*]] = pop.stack_allocation
// CHECK-NEXT: %[[B:.*]] = pop.stack_allocation
// CHECK-NEXT: %[[C:.*]] = pop.stack_allocation
// CHECK-NEXT: pop.store %arg0, %[[A]]
// CHECK-NEXT: pop.memcpy %[[B]], %[[A]]
// CHECK-NEXT: pop.memcpy %[[C]], %[[B]]
kgen.func @chain_to_an_unpromotable_allocation(%v: !pop.array<17, index>) {
  %len = kgen.param.constant: scalar<index> = <136>
  %a = pop.stack_allocation 1 x !pop.array<17, index>
  %b = pop.stack_allocation 1 x !pop.array<17, index>
  %c = pop.stack_allocation 1 x !pop.array<17, index>
  pop.store %v, %a : !kgen.pointer<array<17, index>>
  pop.memcpy %b, %a, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  pop.memcpy %c, %b, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  "test.escape"(%c) : (!kgen.pointer<array<17, index>>) -> ()
  hlcf.return
}

// The copy covers half of `%a`, so `%a` does not promote, and nothing reads
// it. The allocation goes away with its copy and its debug value. Each
// lifetime marker keeps its operand for `%keep`.
// CHECK-LABEL: @unread_allocation_with_markers_and_a_debug_value
// CHECK: %[[KEEP:.*]] = pop.stack_allocation 1 x index marked
// CHECK-NOT: pop.stack_allocation
// CHECK-NOT: debuginfo.value
// CHECK-NOT: pop.memcpy
// CHECK: lifetime.start(%[[KEEP]]) :
// CHECK: lifetime.end(%[[KEEP]]) :
kgen.func @unread_allocation_with_markers_and_a_debug_value(
    %src: !kgen.pointer<index>, %x: index) {
  %len = kgen.param.constant: scalar<index> = <4> loc(#loc)
  %a = pop.stack_allocation 1 x index marked loc(#loc)
  %keep = pop.stack_allocation 1 x index marked loc(#loc)
  pop.stack_alloc.lifetime.start(%a, %keep) : !kgen.pointer<index>, !kgen.pointer<index> loc(#loc)
  debuginfo.value #var = %a : !kgen.pointer<index> loc(#loc)
  pop.memcpy %a, %src, %len : !kgen.pointer<index> -> !kgen.pointer<index> loc(#loc)
  pop.store %x, %keep : !kgen.pointer<index> loc(#loc)
  "test.escape"(%keep) : (!kgen.pointer<index>) -> () loc(#loc)
  pop.stack_alloc.lifetime.end(%a, %keep) : !kgen.pointer<index>, !kgen.pointer<index> loc(#loc)
  hlcf.return loc(#loc)
}

// Nothing reads `%a`, but a `pop.array.gep` derives a pointer from it. The
// erasure does not order the users of a derived pointer, so the allocation
// and the copy stay.
// CHECK-LABEL: @unread_allocation_with_a_derived_pointer_stays
// CHECK: %[[A:.*]] = pop.stack_allocation 1 x array<2, index>
// CHECK: %[[G:.*]] = pop.array.gep %[[A]]
// CHECK-NEXT: pop.memcpy %[[G]], %arg0
kgen.func @unread_allocation_with_a_derived_pointer_stays(
    %src: !kgen.pointer<index>) {
  %len = kgen.param.constant: scalar<index> = <8>
  %a = pop.stack_allocation 1 x !pop.array<2, index>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %g = pop.array.gep %a[%c1] : <array<2, index>>
  pop.memcpy %g, %src, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  hlcf.return
}

}

// -----

// Modelling a `pop.memcpy` asks for the allocation's size, and the size of a
// type is a question about the target. This module carries no data layout, as
// in the REPL, so neither allocation promotes and the copy stays.
// CHECK-LABEL: @copy_without_data_layout
// CHECK: pop.stack_allocation
// CHECK: pop.memcpy
kgen.func @copy_without_data_layout(%v: !pop.array<17, index>) -> !pop.array<17, index> {
  %len = kgen.param.constant: scalar<index> = <136>
  %src = pop.stack_allocation 1 x !pop.array<17, index>
  %dst = pop.stack_allocation 1 x !pop.array<17, index>
  pop.store %v, %src : !kgen.pointer<array<17, index>>
  pop.memcpy %dst, %src, %len : !kgen.pointer<array<17, index>> -> !kgen.pointer<array<17, index>>
  %w = pop.load %dst : !kgen.pointer<array<17, index>>
  hlcf.return %w : !pop.array<17, index>
}
