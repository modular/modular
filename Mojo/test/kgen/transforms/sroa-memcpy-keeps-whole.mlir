// A copy whose range SROA cannot establish, and an allocation whose users it
// cannot read, keep the aggregate whole. A case that decomposes stands next
// to the case it is the control for.
//
// RUN: kgen-opt -sroa -allow-unregistered-dialect %s | FileCheck %s

module attributes {M.target_info = #M.target<triple = "x86_64-unknown-linux-gnu", arch = "", features = "", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width = 128>} {

// A volatile copy may not be split: the attribute pins down the number and
// width of the accesses, and several narrower copies are not the one it asks
// for.
//
// CHECK-LABEL: @volatile_copy_stays_whole
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
// CHECK: pop.memcpy volatile %{{.*}}, %{{.*}}
// CHECK-NOT: pop.memcpy
kgen.func @volatile_copy_stays_whole(%other: !kgen.pointer<index>) -> index {
  %dst = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %len = kgen.param.constant: scalar<index> = <16>
  %d0 = kgen.struct.gep %dst[0] : <struct<(index, index)>>
  pop.memcpy volatile %d0, %other, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %d1 = kgen.struct.gep %dst[1] : <struct<(index, index)>>
  %v = pop.load %d1 : !kgen.pointer<index>
  hlcf.return %v : index
}

// A volatile copy keeps the struct whole even when it lies inside one field.
// CHECK-LABEL: @volatile_copy_inside_one_element_stays_whole
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
// CHECK-NOT: pop.stack_allocation 1 x index
// CHECK: pop.memcpy volatile
kgen.func @volatile_copy_inside_one_element_stays_whole(
    %src: !kgen.pointer<index>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %len = kgen.param.constant: scalar<index> = <8>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  pop.memcpy volatile %g0, %src, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %v = pop.load %g1 : !kgen.pointer<index>
  hlcf.return %v : index
}

// The copy lies inside field 0 and its operand is the allocation itself. A
// copy of that shape is rebound onto the field, but not a volatile one: the
// rebind would write it against another pointer.
// CHECK-LABEL: @volatile_copy_on_the_allocation_is_not_rebound
// CHECK: %[[A:.*]] = pop.stack_allocation 1 x struct<(index, index)>
// CHECK-NOT: pop.stack_allocation 1 x index
// CHECK: pop.memcpy volatile %[[A]], %arg0
kgen.func @volatile_copy_on_the_allocation_is_not_rebound(
    %src: !kgen.pointer<struct<(index, index)>>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %len = kgen.param.constant: scalar<index> = <8>
  pop.memcpy volatile %a, %src, %len : !kgen.pointer<struct<(index, index)>> -> !kgen.pointer<struct<(index, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %v = pop.load %g1 : !kgen.pointer<index>
  hlcf.return %v : index
}

// A pointer that leaves through an operation the walk does not model may be
// used to address a neighbour, so the aggregate stays whole.
//
// CHECK-LABEL: @derived_through_unknown_user_stays_whole
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
kgen.func @derived_through_unknown_user_stays_whole() -> index {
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

// The `i32` fills four bytes of an eight-byte slot, so a copy split across it
// would leave the four it does not fill with nowhere to go.
// CHECK-LABEL: @copy_across_a_padded_struct_stays_whole
// CHECK: pop.stack_allocation 1 x struct<(i64, i32)>
// CHECK-NOT: pop.stack_allocation 1 x i
kgen.func @copy_across_a_padded_struct_stays_whole(
    %other: !kgen.pointer<i64>) -> i32 {
  %a = pop.stack_allocation 1 x !kgen.struct<(i64, i32)>
  %g0 = kgen.struct.gep %a[0] : <struct<(i64, i32)>>
  %len = kgen.param.constant: scalar<index> = <12>
  pop.memcpy %g0, %other, %len : !kgen.pointer<i64> -> !kgen.pointer<i64>
  %g1 = kgen.struct.gep %a[1] : <struct<(i64, i32)>>
  %v = pop.load %g1 : !kgen.pointer<i32>
  hlcf.return %v : i32
}

// A `!kgen.dtype` has no size to split a copy at, but only a copy that
// reaches it is asked.
// CHECK-LABEL: @copy_across_a_dtype_field_stays_whole
// CHECK: pop.stack_allocation 1 x struct<(index, dtype)>
// CHECK-NOT: pop.stack_allocation 1 x index
kgen.func @copy_across_a_dtype_field_stays_whole(
    %other: !kgen.pointer<index>) -> !kgen.dtype {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, dtype)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, dtype)>>
  %len = kgen.param.constant: scalar<index> = <16>
  pop.memcpy %g0, %other, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, dtype)>>
  %v = pop.load %g1 : !kgen.pointer<dtype>
  hlcf.return %v : !kgen.dtype
}

// A length only known at run time states no byte range at all.
// CHECK-LABEL: @copy_with_a_runtime_length_stays_whole
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
// CHECK-NOT: pop.stack_allocation 1 x index
kgen.func @copy_with_a_runtime_length_stays_whole(
    %other: !kgen.pointer<index>, %n: !kgen.scalar<index>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  pop.memcpy %g0, %other, %n : !kgen.pointer<index> -> !kgen.pointer<index>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %v = pop.load %g1 : !kgen.pointer<index>
  hlcf.return %v : index
}

// A region result that no copy is reached through asks nothing of the byte
// ranges, so the copy elsewhere in the allocation still splits.
// CHECK-LABEL: @yielded_field_pointer_with_no_copy_behind_it
// CHECK-COUNT-2: pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x struct
kgen.func @yielded_field_pointer_with_no_copy_behind_it(
    %c: !kgen.scalar<bool>, %x: index, %other: !kgen.pointer<index>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  pop.store %x, %g0 : !kgen.pointer<index>
  %len = kgen.param.constant: scalar<index> = <8>
  pop.memcpy %g1, %other, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %p = hlcf.if %c -> !kgen.pointer<index> {
    hlcf.yield %g0 : !kgen.pointer<index>
  } else {
    hlcf.yield %g1 : !kgen.pointer<index>
  }
  %v = pop.load %p : !kgen.pointer<index>
  hlcf.return %v : index
}

// The regions need not forward the same address, so the copy has no single
// offset into the allocation and it stays whole.
// CHECK-LABEL: @copy_through_region_result_stays_whole
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
kgen.func @copy_through_region_result_stays_whole(
    %c: !kgen.scalar<bool>, %d: index, %from: !kgen.pointer<index>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  pop.store %d, %g1 : !kgen.pointer<index>
  %p = hlcf.if %c -> !kgen.pointer<index> {
    hlcf.yield %g0 : !kgen.pointer<index>
  } else {
    hlcf.yield %g1 : !kgen.pointer<index>
  }
  %len = kgen.param.constant: scalar<index> = <16>
  pop.memcpy %p, %from, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %v = pop.load %g1 : !kgen.pointer<index>
  hlcf.return %v : index
}

// Both operands of the copy address this allocation, so its two ranges have
// no split that keeps them apart.
// CHECK-LABEL: @copy_between_two_fields_stays_whole
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
// CHECK-NOT: pop.stack_allocation 1 x index
kgen.func @copy_between_two_fields_stays_whole(%x: index) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  pop.store %x, %g0 : !kgen.pointer<index>
  %len = kgen.param.constant: scalar<index> = <8>
  pop.memcpy %g1, %g0, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %v = pop.load %g1 : !kgen.pointer<index>
  hlcf.return %v : index
}

// The copy moves field 3 onto field 1 and leaves the two other fields alone.
// Both of its operands still address this allocation, so the struct stays
// whole, as it does when the copy covers every field.
// CHECK-LABEL: @copy_of_one_field_onto_another_of_four
// CHECK: pop.stack_allocation 1 x struct<(i32, i32, i32, i32)>
// CHECK-NOT: pop.stack_allocation 1 x i32
// CHECK: pop.memcpy
kgen.func @copy_of_one_field_onto_another_of_four(%x: i32) -> i32 {
  %a = pop.stack_allocation 1 x !kgen.struct<(i32, i32, i32, i32)>
  %g3 = kgen.struct.gep %a[3] : <struct<(i32, i32, i32, i32)>>
  pop.store %x, %g3 : !kgen.pointer<i32>
  %b = pop.pointer.bitcast %a : !kgen.pointer<struct<(i32, i32, i32, i32)>> to !kgen.pointer<scalar<ui8>>
  %four = kgen.param.constant: scalar<index> = <4>
  %dst = pop.offset %b[%four] : !kgen.pointer<scalar<ui8>>
  %twelve = kgen.param.constant: scalar<index> = <12>
  %src = pop.offset %b[%twelve] : !kgen.pointer<scalar<ui8>>
  %len = kgen.param.constant: scalar<index> = <4>
  pop.memcpy %dst, %src, %len : !kgen.pointer<scalar<ui8>> -> !kgen.pointer<scalar<ui8>>
  %g1 = kgen.struct.gep %a[1] : <struct<(i32, i32, i32, i32)>>
  %v = pop.load %g1 : !kgen.pointer<i32>
  hlcf.return %v : i32
}

// The copy starts at byte 4, part way into field 0, and ends in field 1.
// CHECK-LABEL: @copy_from_inside_a_field_stays_whole
// CHECK: pop.stack_allocation 1 x struct<(struct<(i32, i32)>, index)>
// CHECK-NOT: pop.stack_allocation 1 x index
kgen.func @copy_from_inside_a_field_stays_whole(
    %src: !kgen.pointer<i32>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(struct<(i32, i32)>, index)>
  %g = kgen.struct.gep %a[0][1] : <struct<(struct<(i32, i32)>, index)>>
  %len = kgen.param.constant: scalar<index> = <12>
  pop.memcpy %g, %src, %len : !kgen.pointer<i32> -> !kgen.pointer<i32>
  %g1 = kgen.struct.gep %a[1] : <struct<(struct<(i32, i32)>, index)>>
  %v = pop.load %g1 : !kgen.pointer<index>
  hlcf.return %v : index
}

// The copy starts field 0 and ends at byte 12, part way into field 1.
// CHECK-LABEL: @copy_that_ends_inside_a_field_stays_whole
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
// CHECK-NOT: pop.stack_allocation 1 x index
kgen.func @copy_that_ends_inside_a_field_stays_whole(
    %src: !kgen.pointer<struct<(index, index)>>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %len = kgen.param.constant: scalar<index> = <12>
  pop.memcpy %a, %src, %len : !kgen.pointer<struct<(index, index)>> -> !kgen.pointer<struct<(index, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %v = pop.load %g1 : !kgen.pointer<index>
  hlcf.return %v : index
}

// The copy covers 24 bytes and the allocation holds 16.
// CHECK-LABEL: @copy_longer_than_the_allocation_stays_whole
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
// CHECK-NOT: pop.stack_allocation 1 x index
kgen.func @copy_longer_than_the_allocation_stays_whole(
    %src: !kgen.pointer<struct<(index, index)>>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %len = kgen.param.constant: scalar<index> = <24>
  pop.memcpy %a, %src, %len : !kgen.pointer<struct<(index, index)>> -> !kgen.pointer<struct<(index, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %v = pop.load %g1 : !kgen.pointer<index>
  hlcf.return %v : index
}

}
