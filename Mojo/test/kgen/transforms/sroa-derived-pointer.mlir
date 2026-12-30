// RUN: kgen-opt -sroa -allow-unregistered-dialect %s | FileCheck %s

module attributes {M.target_info = #M.target<triple = "x86_64-unknown-linux-gnu", arch = "", features = "", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width = 128>} {

// CHECK-LABEL: @struct_field_escapes_through_unknown_user
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
kgen.func @struct_field_escapes_through_unknown_user() -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %p = "test.launder"(%g0) : (!kgen.pointer<index>) -> !kgen.pointer<index>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %n = pop.offset %p[%c1] : !kgen.pointer<index>
  %v = pop.load %n : !kgen.pointer<index>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %w = pop.load %g1 : !kgen.pointer<index>
  hlcf.return %v : index
}

// A byte offset from a field GEP lands on the field after it, so the access
// is re-rooted there and the allocation still decomposes.
// CHECK-LABEL: @struct_field_offset_lands_on_the_next_field
// CHECK: %[[F0:.*]] = pop.stack_allocation 1 x index
// CHECK: %[[F1:.*]] = pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x struct
// CHECK: pop.load %[[F1]]
kgen.func @struct_field_offset_lands_on_the_next_field() -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %n = pop.offset %g0[%c1] : !kgen.pointer<index>
  %v = pop.load %n : !kgen.pointer<index>
  hlcf.return %v : index
}

// CHECK-LABEL: @plain_field_access_still_decomposes
// CHECK: pop.stack_allocation 1 x index
// CHECK: pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x struct
kgen.func @plain_field_access_still_decomposes(%x: index) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  pop.store %x, %g0 : !kgen.pointer<index>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  pop.store %x, %g1 : !kgen.pointer<index>
  %v = pop.load %g0 : !kgen.pointer<index>
  hlcf.return %v : index
}


// A union variant fits within the original field.
// CHECK-LABEL: @union_bitcast_decomposes
// CHECK: pop.stack_allocation 1 x union
// CHECK: pop.stack_allocation 1 x scalar<ui8>
// CHECK-NOT: pop.stack_allocation 1 x struct
kgen.func @union_bitcast_decomposes(%d: !kgen.scalar<ui8>) -> !kgen.scalar<index> {
  %a = pop.stack_allocation 1 x !kgen.struct<(union<scalar<index>, scalar<si32>>, scalar<ui8>)>
  %gu = kgen.struct.gep %a[0] : <struct<(union<scalar<index>, scalar<si32>>, scalar<ui8>)>>
  %gd = kgen.struct.gep %a[1] : <struct<(union<scalar<index>, scalar<si32>>, scalar<ui8>)>>
  pop.store %d, %gd : !kgen.pointer<scalar<ui8>>
  %u = pop.union.bitcast %gu : <union<scalar<index>, scalar<si32>>> as <scalar<index>>
  %v = pop.load %u : !kgen.pointer<scalar<index>>
  hlcf.return %v : !kgen.scalar<index>
}

// CHECK-LABEL: @union_bitcast_then_offset_stays_whole
// CHECK: pop.stack_allocation 1 x struct
kgen.func @union_bitcast_then_offset_stays_whole(%d: !kgen.scalar<ui8>) -> !kgen.scalar<index> {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 1 x !kgen.struct<(union<scalar<index>, scalar<si32>>, scalar<ui8>)>
  %gu = kgen.struct.gep %a[0] : <struct<(union<scalar<index>, scalar<si32>>, scalar<ui8>)>>
  %gd = kgen.struct.gep %a[1] : <struct<(union<scalar<index>, scalar<si32>>, scalar<ui8>)>>
  pop.store %d, %gd : !kgen.pointer<scalar<ui8>>
  %u = pop.union.bitcast %gu : <union<scalar<index>, scalar<si32>>> as <scalar<index>>
  %o = pop.offset %u[%c1] : !kgen.pointer<scalar<index>>
  %v = pop.load %o : !kgen.pointer<scalar<index>>
  hlcf.return %v : !kgen.scalar<index>
}

// A callee can use an element pointer to address another field.
// CHECK-LABEL: @element_address_passed_to_a_call
// CHECK: pop.stack_allocation 1 x struct
kgen.func @element_address_passed_to_a_call(%x: index) {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  pop.store %x, %g0 : !kgen.pointer<index>
  pop.store %x, %g1 : !kgen.pointer<index>
  pop.external_call @sink(%g0) : (!kgen.pointer<index>) -> ()
  hlcf.return
}

// CHECK-LABEL: @offset_before_the_call_stays_whole
// CHECK: pop.stack_allocation 1 x struct
kgen.func @offset_before_the_call_stays_whole(%x: index) {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  pop.store %x, %g0 : !kgen.pointer<index>
  pop.store %x, %g1 : !kgen.pointer<index>
  %o = pop.offset %g0[%c1] : !kgen.pointer<index>
  pop.external_call @sink(%o) : (!kgen.pointer<index>) -> ()
  hlcf.return
}

// CHECK-LABEL: @widening_bitcast_keeps_array
// CHECK: pop.stack_allocation 1 x array<4, scalar<f32>>
kgen.func @widening_bitcast_keeps_array() -> !kgen.simd<4, f32> {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %a = pop.stack_allocation 1 x !pop.array<4, !kgen.scalar<f32>>
  %g = pop.array.gep %a[%c0] : <array<4, scalar<f32>>>
  %p = pop.pointer.bitcast %g : !kgen.pointer<scalar<f32>> to !kgen.pointer<simd<4, f32>>
  %v = pop.load %p : !kgen.pointer<simd<4, f32>>
  hlcf.return %v : !kgen.simd<4, f32>
}

// CHECK-LABEL: @continue_carries_element_address
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
kgen.func @continue_carries_element_address(%again: !kgen.scalar<bool>, %initial: !kgen.pointer<index>, %value: index) -> index {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %false = kgen.param.constant: scalar<bool> = <false>
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  pop.store %value, %g1 : !kgen.pointer<index>
  %r = hlcf.loop (%p = %initial : !kgen.pointer<index>, %continue = %again : !kgen.scalar<bool>) -> index {
    %n = pop.offset %p[%c1] : !kgen.pointer<index>
    %v = pop.load %n : !kgen.pointer<index>
    hlcf.if %continue {
      hlcf.yield
    } else {
      hlcf.break %v : index
    }
    hlcf.continue %g, %false : !kgen.pointer<index>, !kgen.scalar<bool>
  }
  hlcf.return %r : index
}

// A stack of N is decomposed into N allocations of one element, so a pointer
// taken from one of them has the same bound to respect as a pointer taken
// from a field: the GEP addresses one element, and a sibling computed from it
// would leave the allocation that element is given.
// CHECK-LABEL: @stack_slot_gep_offset_keeps_stack
// CHECK: pop.stack_allocation 2 x struct<(index, index)>
// CHECK-NOT: pop.stack_allocation
kgen.func @stack_slot_gep_offset_keeps_stack(%v: !kgen.struct<(index, index)>) -> index {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 2 x !kgen.struct<(index, index)>
  pop.store %v, %a : !kgen.pointer<struct<(index, index)>>
  %g = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %n = pop.offset %g[%c1] : !kgen.pointer<index>
  %l = pop.load %n : !kgen.pointer<index>
  hlcf.return %l : index
}

// The same, reached through the offset that aliases a later element.
// CHECK-LABEL: @stack_offset_gep_offset_keeps_stack
// CHECK: pop.stack_allocation 2 x struct<(index, index)>
// CHECK-NOT: pop.stack_allocation
kgen.func @stack_offset_gep_offset_keeps_stack(%v: !kgen.struct<(index, index)>) -> index {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 2 x !kgen.struct<(index, index)>
  pop.store %v, %a : !kgen.pointer<struct<(index, index)>>
  %o = pop.offset %a[%c1] : !kgen.pointer<struct<(index, index)>>
  %g = kgen.struct.gep %o[1] : <struct<(index, index)>>
  %n = pop.offset %g[%c1] : !kgen.pointer<index>
  %l = pop.load %n : !kgen.pointer<index>
  hlcf.return %l : index
}

// A region result forwards a field pointer, and each region yields a pointer
// to its own field, so both are rebound and the access through the result
// still names a field.
// CHECK-LABEL: @field_pointer_yielded_from_an_if
// CHECK-COUNT-2: pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x struct
kgen.func @field_pointer_yielded_from_an_if(%c: !kgen.scalar<bool>, %x: index)
    -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  pop.store %x, %g0 : !kgen.pointer<index>
  pop.store %x, %g1 : !kgen.pointer<index>
  %p = hlcf.if %c -> !kgen.pointer<index> {
    hlcf.yield %g0 : !kgen.pointer<index>
  } else {
    hlcf.yield %g1 : !kgen.pointer<index>
  }
  %v = pop.load %p : !kgen.pointer<index>
  hlcf.return %v : index
}

// A view narrower than the field, and no stronger in alignment, stays inside
// it.
// CHECK-LABEL: @narrowing_bitcast_decomposes
// CHECK-COUNT-2: pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x struct
kgen.func @narrowing_bitcast_decomposes(%x: index) -> !kgen.scalar<si32> {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  pop.store %x, %g1 : !kgen.pointer<index>
  %b = pop.pointer.bitcast %g0 : !kgen.pointer<index> to !kgen.pointer<scalar<si32>>
  %v = pop.load %b : !kgen.pointer<scalar<si32>>
  hlcf.return %v : !kgen.scalar<si32>
}

// An aggregate view as wide as the field, and no more aligned, stays
// inside it. A single-field struct around a pointer is how an optional
// pointer holds its payload.
// CHECK-LABEL: @bitcast_to_an_aggregate_of_the_same_width_decomposes
// CHECK: %[[F:.*]] = pop.stack_allocation 1 x pointer<none>
// CHECK-NOT: pop.stack_allocation 1 x struct
// CHECK: pop.load %[[F]]
kgen.func @bitcast_to_an_aggregate_of_the_same_width_decomposes(
    %p: !kgen.pointer<none>) -> !kgen.pointer<none> {
  %a = pop.stack_allocation 1 x !kgen.struct<(struct<(pointer<none>)>)>
  %g0 = kgen.struct.gep %a[0] : <struct<(struct<(pointer<none>)>)>>
  %g1 = kgen.struct.gep %g0[0] : <struct<(pointer<none>)>>
  pop.store %p, %g1 : !kgen.pointer<pointer<none>>
  %c = pop.pointer.bitcast %g1 : !kgen.pointer<pointer<none>> to !kgen.pointer<struct<(struct<(pointer<none>)>)>>
  %g2 = kgen.struct.gep %c[0] : <struct<(struct<(pointer<none>)>)>>
  %g3 = kgen.struct.gep %g2[0] : <struct<(pointer<none>)>>
  %v = pop.load %g3 : !kgen.pointer<pointer<none>>
  hlcf.return %v : !kgen.pointer<none>
}

// An aggregate view wider than the field reaches the field after it. The
// offset says which field that is, so the access is re-rooted onto it.
// CHECK-LABEL: @bitcast_to_a_wider_aggregate_lands_on_the_next_field
// CHECK: %[[F0:.*]] = pop.stack_allocation 1 x index
// CHECK: %[[F1:.*]] = pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x struct
// CHECK: pop.store %arg0, %[[F1]]
// CHECK: pop.load %[[F1]]
kgen.func @bitcast_to_a_wider_aggregate_lands_on_the_next_field(%x: index) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  pop.store %x, %g1 : !kgen.pointer<index>
  %b = pop.pointer.bitcast %g0 : !kgen.pointer<index> to !kgen.pointer<struct<(index, index)>>
  %g = kgen.struct.gep %b[1] : <struct<(index, index)>>
  %v = pop.load %g : !kgen.pointer<index>
  hlcf.return %v : index
}

// A view whose alignment is still a parametric expression states no number to
// compare. The offset it reaches is zero either way, so the access is
// re-rooted onto the first field and the view goes away with it.
// CHECK-LABEL: @bitcast_to_a_parametric_alignment_lands_on_the_first_field
// CHECK: %[[F0:.*]] = pop.stack_allocation 1 x index
// CHECK: %[[F1:.*]] = pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x struct
// CHECK: pop.load %[[F0]]
kgen.generator @bitcast_to_a_parametric_alignment_lands_on_the_first_field<n>(%v: index)
    -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  pop.store %v, %g1 : !kgen.pointer<index>
  %b = pop.pointer.bitcast %g0 : !kgen.pointer<index> to !kgen.pointer<struct<(index) align(n)>>
  %c = kgen.struct.gep %b[0] : <struct<(index) align(n)>>
  %r = pop.load %c : !kgen.pointer<index>
  hlcf.return %r : index
}

// A bitcast that leaves the address space names memory the scalar allocation
// does not hold.
// CHECK-LABEL: @bitcast_across_address_spaces_keeps_aggregate
// CHECK: pop.stack_allocation 1 x struct<(index, index)> address_space 5
// CHECK-NOT: pop.stack_allocation 1 x index
kgen.func @bitcast_across_address_spaces_keeps_aggregate(%x: index) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)> address_space 5
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>, 5>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>, 5>
  pop.store %x, %g1 : !kgen.pointer<index, 5>
  %b = pop.pointer.bitcast %g0 : !kgen.pointer<index, 5> to !kgen.pointer<index>
  %v = pop.load %b : !kgen.pointer<index>
  hlcf.return %v : index
}

// Storing the pointer itself puts the address where the walk cannot follow
// it.
// CHECK-LABEL: @field_pointer_stored_keeps_aggregate
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
// CHECK-NOT: pop.stack_allocation 1 x index
kgen.func @field_pointer_stored_keeps_aggregate(
    %slot: !kgen.pointer<pointer<index>>, %x: index) {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  pop.store %x, %g1 : !kgen.pointer<index>
  pop.store %g0, %slot : !kgen.pointer<pointer<index>>
  hlcf.return
}

// An index past the end of the nested array names no element of it.
// CHECK-LABEL: @nested_array_gep_out_of_range_keeps_aggregate
// CHECK: pop.stack_allocation 1 x struct
// CHECK-NOT: pop.stack_allocation 1 x index
kgen.func @nested_array_gep_out_of_range_keeps_aggregate(%x: index) -> index {
  %c9 = kgen.param.constant: scalar<index> = <9>
  %a = pop.stack_allocation 1 x !kgen.struct<(array<2, index>, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(array<2, index>, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(array<2, index>, index)>>
  pop.store %x, %g1 : !kgen.pointer<index>
  %e = pop.array.gep %g0[%c9] : <array<2, index>>
  %v = pop.load %e : !kgen.pointer<index>
  hlcf.return %v : index
}

// A run-time index names no one element either.
// CHECK-LABEL: @nested_array_gep_dynamic_index_keeps_aggregate
// CHECK: pop.stack_allocation 1 x struct
// CHECK-NOT: pop.stack_allocation 1 x index
kgen.func @nested_array_gep_dynamic_index_keeps_aggregate(
    %i: !kgen.scalar<index>, %x: index) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(array<2, index>, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(array<2, index>, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(array<2, index>, index)>>
  pop.store %x, %g1 : !kgen.pointer<index>
  %e = pop.array.gep %g0[%i] : <array<2, index>>
  %v = pop.load %e : !kgen.pointer<index>
  hlcf.return %v : index
}

// A parametric index names no field of the nested struct.
// CHECK-LABEL: @nested_struct_gep_parametric_index_keeps_aggregate
// CHECK: pop.stack_allocation 1 x struct<(struct<(index, index)>, index)>
// CHECK-NOT: pop.stack_allocation 1 x
kgen.generator @nested_struct_gep_parametric_index_keeps_aggregate<I>(%x: index)
    -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(struct<(index, index)>, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(struct<(index, index)>, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(struct<(index, index)>, index)>>
  pop.store %x, %g1 : !kgen.pointer<index>
  %f = kgen.struct.gep %g0[I] : <struct<(index, index)>> -> <index>
  %v = pop.load %f : !kgen.pointer<index>
  hlcf.return %v : index
}

// The control: the GEP off the aliased element is only loaded, so the stack
// still decomposes, and each field of each slot gets its own allocation.
// CHECK-LABEL: @stack_offset_gep_load_decomposes
// CHECK-COUNT-4: pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation
kgen.func @stack_offset_gep_load_decomposes(%v: !kgen.struct<(index, index)>) -> index {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 2 x !kgen.struct<(index, index)>
  pop.store %v, %a : !kgen.pointer<struct<(index, index)>>
  %o = pop.offset %a[%c1] : !kgen.pointer<struct<(index, index)>>
  %g = kgen.struct.gep %o[1] : <struct<(index, index)>>
  %l = pop.load %g : !kgen.pointer<index>
  hlcf.return %l : index
}


}
