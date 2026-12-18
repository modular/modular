// An address computed in bytes selects no element. SROA moves the accesses
// below one to the allocations of the elements they cover, and only when
// every access in the chain starts an element and fills it.
//
// RUN: kgen-opt -sroa -allow-unregistered-dialect %s | FileCheck %s

module attributes {M.target_info = #M.target<triple = "x86_64-unknown-linux-gnu", arch = "", features = "", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width = 128>} {

// A `pop.offset` defines the alloc-side operand. The offset lands on the
// second field, so the copy moves to it and the allocation
// decomposes.
// CHECK-LABEL: @copy_at_a_byte_offset_lands_on_the_second_field
// CHECK: %[[F0:.*]] = pop.stack_allocation 1 x index
// CHECK: %[[F1:.*]] = pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x struct
// CHECK: %[[F1BYTES:.*]] = pop.pointer.bitcast %[[F1]]
// CHECK: pop.memcpy %[[F1BYTES]], %arg0
// CHECK: pop.load %[[F0]]
kgen.func @copy_at_a_byte_offset_lands_on_the_second_field(
    %src: !kgen.pointer<scalar<ui8>>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %b = pop.pointer.bitcast %a : !kgen.pointer<struct<(index, index)>> to !kgen.pointer<scalar<ui8>>
  %eight = kgen.param.constant: scalar<index> = <8>
  %o = pop.offset %b[%eight] : !kgen.pointer<scalar<ui8>>
  %len = kgen.param.constant: scalar<index> = <8>
  pop.memcpy %o, %src, %len : !kgen.pointer<scalar<ui8>> -> !kgen.pointer<scalar<ui8>>
  %g = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %v = pop.load %g : !kgen.pointer<index>
  hlcf.return %v : index
}

// A copy that stays inside one field is left as it is, and that field is
// still given an allocation of its own.
// CHECK-LABEL: @copy_inside_one_field_of_a_padded_struct
// CHECK: %[[P0:.*]] = pop.stack_allocation 1 x i64
// CHECK: pop.stack_allocation 1 x i32
// CHECK-NOT: pop.stack_allocation 1 x struct
// CHECK: %[[PLEN:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK-NEXT: pop.memcpy %[[P0]], %{{.*}}, %[[PLEN]]
kgen.func @copy_inside_one_field_of_a_padded_struct(
    %other: !kgen.pointer<i64>) -> i32 {
  %a = pop.stack_allocation 1 x !kgen.struct<(i64, i32)>
  %g0 = kgen.struct.gep %a[0] : <struct<(i64, i32)>>
  %len = kgen.param.constant: scalar<index> = <8>
  pop.memcpy %g0, %other, %len : !kgen.pointer<i64> -> !kgen.pointer<i64>
  %g1 = kgen.struct.gep %a[1] : <struct<(i64, i32)>>
  %v = pop.load %g1 : !kgen.pointer<i32>
  hlcf.return %v : i32
}

// A copy whose range lies inside one element needs no split. When its
// alloc-side operand is the `pop.stack_allocation` result, no element access
// stands between the two, so the copy moves onto the element's own
// allocation. Erased instead, the element is never written.
//
// CHECK-LABEL: @copy_fills_only_the_first_field
// CHECK: %[[F0:.*]] = pop.stack_allocation 1 x index
// CHECK: %[[CAST:.*]] = pop.pointer.bitcast %[[F0]]
// CHECK: pop.memcpy %[[CAST]], %arg0
// CHECK: pop.load %[[F0]]
kgen.func @copy_fills_only_the_first_field(
    %src: !kgen.pointer<struct<(index, index)>>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %len = kgen.param.constant: scalar<index> = <8>
  pop.memcpy %a, %src, %len : !kgen.pointer<struct<(index, index)>> -> !kgen.pointer<struct<(index, index)>>
  %g = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %v = pop.load %g : !kgen.pointer<index>
  hlcf.return %v : index
}

// The same with the allocation as operand 1, the copy's source. The caller's
// buffer must still be written.
// CHECK-LABEL: @copy_reads_only_the_first_field
// CHECK: %[[F0:.*]] = pop.stack_allocation 1 x index
// CHECK: pop.store %{{.*}}, %[[F0]]
// CHECK: %[[CAST:.*]] = pop.pointer.bitcast %[[F0]]
// CHECK: pop.memcpy %arg0, %[[CAST]]
kgen.func @copy_reads_only_the_first_field(
    %dst: !kgen.pointer<struct<(index, index)>>) {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %seven = kgen.param.constant: index = <7>
  pop.store %seven, %g : !kgen.pointer<index>
  %len = kgen.param.constant: scalar<index> = <8>
  pop.memcpy %dst, %a, %len : !kgen.pointer<struct<(index, index)>> -> !kgen.pointer<struct<(index, index)>>
  hlcf.return
}

// The same case for an array.
// CHECK-LABEL: @copy_fills_only_the_first_array_element
// CHECK: %[[E0:.*]] = pop.stack_allocation 1 x index
// CHECK: %[[CAST:.*]] = pop.pointer.bitcast %[[E0]]
// CHECK: pop.memcpy %[[CAST]], %arg0
// CHECK: pop.load %[[E0]]
kgen.func @copy_fills_only_the_first_array_element(
    %src: !kgen.pointer<array<2, index>>) -> index {
  %a = pop.stack_allocation 1 x !kgen.array<2, index>
  %len = kgen.param.constant: scalar<index> = <8>
  pop.memcpy %a, %src, %len : !kgen.pointer<array<2, index>> -> !kgen.pointer<array<2, index>>
  %c0 = kgen.param.constant: scalar<index> = <0>
  %g = pop.array.gep %a[%c0] : !kgen.pointer<array<2, index>>
  %v = pop.load %g : !kgen.pointer<index>
  hlcf.return %v : index
}

// Slot zero keeps the allocation's own pointer type, so the copy needs no
// bitcast.
// CHECK-LABEL: @copy_fills_only_the_first_stack_slot
// CHECK: %[[S0:.*]] = pop.stack_allocation 1 x index
// CHECK: pop.memcpy %[[S0]], %arg0
// CHECK: pop.load %[[S0]]
kgen.func @copy_fills_only_the_first_stack_slot(
    %src: !kgen.pointer<index>) -> index {
  %a = pop.stack_allocation 2 x index
  %len = kgen.param.constant: scalar<index> = <8>
  pop.memcpy %a, %src, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %v = pop.load %a : !kgen.pointer<index>
  hlcf.return %v : index
}


// A `pop.offset` computes the address of field 1 in bytes. The store and the
// load below it move to that field.
// CHECK-LABEL: @load_and_store_at_a_byte_offset
// CHECK: pop.stack_allocation 1 x index
// CHECK-NEXT: %[[F1:.*]] = pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x struct
// CHECK: pop.store %arg0, %[[F1]]
// CHECK: pop.load %[[F1]]
kgen.func @load_and_store_at_a_byte_offset(%v: index) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %b = pop.pointer.bitcast %a : !kgen.pointer<struct<(index, index)>> to !kgen.pointer<scalar<ui8>>
  %eight = kgen.param.constant: scalar<index> = <8>
  %o = pop.offset %b[%eight] : !kgen.pointer<scalar<ui8>>
  %p = pop.pointer.bitcast %o : !kgen.pointer<scalar<ui8>> to !kgen.pointer<index>
  pop.store %v, %p : !kgen.pointer<index>
  %l = pop.load %p : !kgen.pointer<index>
  hlcf.return %l : index
}

// An array resolves on the same terms as a struct.
// CHECK-LABEL: @array_element_at_a_byte_offset
// CHECK: pop.stack_allocation 1 x index
// CHECK-NEXT: %[[E1:.*]] = pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x array
// CHECK: pop.load %[[E1]]
kgen.func @array_element_at_a_byte_offset() -> index {
  %a = pop.stack_allocation 1 x !pop.array<2, index>
  %b = pop.pointer.bitcast %a : !kgen.pointer<array<2, index>> to !kgen.pointer<scalar<ui8>>
  %eight = kgen.param.constant: scalar<index> = <8>
  %o = pop.offset %b[%eight] : !kgen.pointer<scalar<ui8>>
  %p = pop.pointer.bitcast %o : !kgen.pointer<scalar<ui8>> to !kgen.pointer<index>
  %l = pop.load %p : !kgen.pointer<index>
  hlcf.return %l : index
}

// The `i32` store covers four of field 0's eight bytes, so it does not fill
// the element. No access in the chain moves, and the load at byte eight
// stays where it was.
// CHECK-LABEL: @a_partial_access_keeps_every_access
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
// CHECK-NOT: pop.stack_allocation 1 x index
// CHECK: pop.offset
// CHECK: pop.offset
// CHECK: pop.load
kgen.func @a_partial_access_keeps_every_access(%v: i32) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %b = pop.pointer.bitcast %a : !kgen.pointer<struct<(index, index)>> to !kgen.pointer<scalar<ui8>>
  %zero = kgen.param.constant: scalar<index> = <0>
  %eight = kgen.param.constant: scalar<index> = <8>
  %o0 = pop.offset %b[%zero] : !kgen.pointer<scalar<ui8>>
  %p0 = pop.pointer.bitcast %o0 : !kgen.pointer<scalar<ui8>> to !kgen.pointer<i32>
  pop.store %v, %p0 : !kgen.pointer<i32>
  %o1 = pop.offset %b[%eight] : !kgen.pointer<scalar<ui8>>
  %p1 = pop.pointer.bitcast %o1 : !kgen.pointer<scalar<ui8>> to !kgen.pointer<index>
  %l = pop.load %p1 : !kgen.pointer<index>
  hlcf.return %l : index
}

// A cast that leaves the address space reaches memory a field's own
// allocation does not hold, so the walk stops and the struct stays whole.
// CHECK-LABEL: @a_bitcast_across_address_spaces_keeps_the_struct
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
// CHECK-NOT: pop.stack_allocation 1 x index
// CHECK: pop.offset
// CHECK: pop.load
kgen.func @a_bitcast_across_address_spaces_keeps_the_struct() -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %b = pop.pointer.bitcast %a : !kgen.pointer<struct<(index, index)>> to !kgen.pointer<scalar<ui8>, 1>
  %eight = kgen.param.constant: scalar<index> = <8>
  %o = pop.offset %b[%eight] : !kgen.pointer<scalar<ui8>, 1>
  %p = pop.pointer.bitcast %o : !kgen.pointer<scalar<ui8>, 1> to !kgen.pointer<index, 1>
  %l = pop.load %p : !kgen.pointer<index, 1>
  hlcf.return %l : index
}

// The call takes the whole struct, so the struct stays one allocation. The
// byte addressing of the load stays as it was.
// CHECK-LABEL: @a_whole_user_keeps_the_byte_addressing
// CHECK: %[[A:.*]] = pop.stack_allocation 1 x struct<(index, index)>
// CHECK-NOT: kgen.struct.gep
// CHECK: %[[B:.*]] = pop.pointer.bitcast %[[A]]
// CHECK: %[[O:.*]] = pop.offset %[[B]]
// CHECK: %[[P:.*]] = pop.pointer.bitcast %[[O]]
// CHECK: pop.load %[[P]]
kgen.func @a_whole_user_keeps_the_byte_addressing() -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  "test.use"(%a) : (!kgen.pointer<struct<(index, index)>>) -> ()
  %b = pop.pointer.bitcast %a : !kgen.pointer<struct<(index, index)>> to !kgen.pointer<scalar<ui8>>
  %eight = kgen.param.constant: scalar<index> = <8>
  %o = pop.offset %b[%eight] : !kgen.pointer<scalar<ui8>>
  %p = pop.pointer.bitcast %o : !kgen.pointer<scalar<ui8>> to !kgen.pointer<index>
  %l = pop.load %p : !kgen.pointer<index>
  hlcf.return %l : index
}

// The `index` view is more aligned (8) than the type of field 0,
// `array<2, i32>` (4). SROA does not rebind an access to an allocation whose
// type is less aligned than the view, so the struct stays whole.
// CHECK-LABEL: @an_access_more_aligned_than_its_field_keeps_the_struct
// CHECK: %[[A:.*]] = pop.stack_allocation 1 x struct<(array<2, i32>, index)>
// CHECK-NOT: pop.stack_allocation
// CHECK: %[[P:.*]] = pop.pointer.bitcast %[[A]]
// CHECK: pop.load %[[P]]
kgen.func @an_access_more_aligned_than_its_field_keeps_the_struct() -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(array<2, i32>, index)>
  %p = pop.pointer.bitcast %a : !kgen.pointer<struct<(array<2, i32>, index)>> to !kgen.pointer<index>
  %l = pop.load %p : !kgen.pointer<index>
  hlcf.return %l : index
}

// One field pointer has a typed store and a byte-addressed load below it.
// Both land on the allocation of field 1.
// CHECK-LABEL: @typed_and_byte_accesses_below_one_field_pointer
// CHECK: pop.stack_allocation 1 x index
// CHECK-NEXT: %[[F1:.*]] = pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x struct
// CHECK: pop.store %arg0, %[[F1]]
// CHECK-NOT: pop.offset
// CHECK: pop.load %[[F1]]
kgen.func @typed_and_byte_accesses_below_one_field_pointer(%v: index) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g = kgen.struct.gep %a[1] : <struct<(index, index)>>
  pop.store %v, %g : !kgen.pointer<index>
  %b = pop.pointer.bitcast %g : !kgen.pointer<index> to !kgen.pointer<scalar<ui8>>
  %zero = kgen.param.constant: scalar<index> = <0>
  %o = pop.offset %b[%zero] : !kgen.pointer<scalar<ui8>>
  %p = pop.pointer.bitcast %o : !kgen.pointer<scalar<ui8>> to !kgen.pointer<index>
  %l = pop.load %p : !kgen.pointer<index>
  hlcf.return %l : index
}

// No access reads the address past the array, so it goes away with the
// byte addressing, and the array still decomposes.
// CHECK-LABEL: @unused_addressing_past_the_array
// CHECK: pop.stack_allocation 1 x index
// CHECK-NEXT: %[[E1:.*]] = pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x array
// CHECK-NOT: pop.array.gep
// CHECK: pop.load %[[E1]]
kgen.func @unused_addressing_past_the_array() -> index {
  %a = pop.stack_allocation 1 x !pop.array<2, index>
  %five = kgen.param.constant: scalar<index> = <5>
  %g = pop.array.gep %a[%five] : !kgen.pointer<array<2, index>>
  %unused = pop.pointer.bitcast %g : !kgen.pointer<index> to !kgen.pointer<scalar<ui8>>
  %b = pop.pointer.bitcast %a : !kgen.pointer<array<2, index>> to !kgen.pointer<scalar<ui8>>
  %eight = kgen.param.constant: scalar<index> = <8>
  %o = pop.offset %b[%eight] : !kgen.pointer<scalar<ui8>>
  %p = pop.pointer.bitcast %o : !kgen.pointer<scalar<ui8>> to !kgen.pointer<index>
  %l = pop.load %p : !kgen.pointer<index>
  hlcf.return %l : index
}

// A struct gives an untagged union its store size, so the field after it
// starts where the union's bytes end and not at the next multiple of the
// union's alignment. This union holds three bytes and aligns to two, which
// puts the second field at byte three.
// CHECK-LABEL: @byte_after_a_union_shorter_than_its_slot
// CHECK: pop.stack_allocation 1 x untagged_union<array<3, scalar<ui8>>, scalar<ui16>>
// CHECK: %[[UF1:.*]] = pop.stack_allocation 1 x scalar<ui8>
// CHECK-NOT: pop.stack_allocation 1 x struct
// CHECK: pop.store %arg0, %[[UF1]]
// CHECK: pop.load %[[UF1]]
kgen.func @byte_after_a_union_shorter_than_its_slot(
    %x: !kgen.scalar<ui8>) -> !kgen.scalar<ui8> {
  %a = pop.stack_allocation 1 x !kgen.struct<(untagged_union<array<3, scalar<ui8>>, scalar<ui16>>, scalar<ui8>)>
  %b = pop.pointer.bitcast %a : !kgen.pointer<struct<(untagged_union<array<3, scalar<ui8>>, scalar<ui16>>, scalar<ui8>)>> to !kgen.pointer<scalar<ui8>>
  %three = kgen.param.constant: scalar<index> = <3>
  %o = pop.offset %b[%three] : !kgen.pointer<scalar<ui8>>
  pop.store %x, %o : !kgen.pointer<scalar<ui8>>
  %g = kgen.struct.gep %a[1] : <struct<(untagged_union<array<3, scalar<ui8>>, scalar<ui16>>, scalar<ui8>)>>
  %v = pop.load %g : !kgen.pointer<scalar<ui8>>
  hlcf.return %v : !kgen.scalar<ui8>
}

}
