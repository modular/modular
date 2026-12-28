// A `pop.memcpy` spans a byte range rather than an element. SROA splits one
// that crosses an element boundary, and gives each piece the element its byte
// offset lands on, so both aggregates decompose.
//
// RUN: kgen-opt -sroa -allow-unregistered-dialect %s | FileCheck %s

module attributes {M.target_info = #M.target<triple = "x86_64-unknown-linux-gnu", arch = "", features = "", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width = 128>} {

// CHECK-LABEL: @copy_between_aggregates
kgen.func @copy_between_aggregates() -> index {
  // CHECK: %[[SRC0:.*]] = pop.stack_allocation 1 x index
  // CHECK: %[[SRC1:.*]] = pop.stack_allocation 1 x index
  // CHECK: %[[DST0:.*]] = pop.stack_allocation 1 x index
  // CHECK: %[[DST1:.*]] = pop.stack_allocation 1 x index
  // CHECK-NOT: pop.stack_allocation 1 x struct
  // CHECK: pop.memcpy %[[DST0]], %[[SRC0]]
  // CHECK: pop.memcpy %[[DST1]], %[[SRC1]]
  // CHECK: pop.load %[[DST1]]
  %src = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %dst = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %src0 = kgen.struct.gep %src[0] : <struct<(index, index)>>
  %dst0 = kgen.struct.gep %dst[0] : <struct<(index, index)>>
  %len = kgen.param.constant: scalar<index> = <16>
  pop.memcpy %dst0, %src0, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %dst1 = kgen.struct.gep %dst[1] : <struct<(index, index)>>
  %value = pop.load %dst1 : !kgen.pointer<index>
  hlcf.return %value : index
}

// The same pattern with the aggregate as a copy destination and as a copy
// source. Each byte offset lands on a field, so all three
// allocations decompose.
//
// CHECK-LABEL: @aggregate_between_copies
kgen.func @aggregate_between_copies() -> index {
  // CHECK: %[[FIRST0:.*]] = pop.stack_allocation 1 x index
  // CHECK: %[[FIRST1:.*]] = pop.stack_allocation 1 x index
  // CHECK: %[[MIDDLE0:.*]] = pop.stack_allocation 1 x index
  // CHECK: %[[MIDDLE1:.*]] = pop.stack_allocation 1 x index
  // CHECK: %[[LAST0:.*]] = pop.stack_allocation 1 x index
  // CHECK: %[[LAST1:.*]] = pop.stack_allocation 1 x index
  // CHECK-NOT: pop.stack_allocation 1 x struct
  // Each copy is split in two, so four copies of eight bytes replace them.
  // CHECK-COUNT-4: = kgen.param.constant: scalar<index> = <8>
  %first = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %middle = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %last = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %first0 = kgen.struct.gep %first[0] : <struct<(index, index)>>
  %middle0 = kgen.struct.gep %middle[0] : <struct<(index, index)>>
  %last0 = kgen.struct.gep %last[0] : <struct<(index, index)>>
  %len = kgen.param.constant: scalar<index> = <16>
  pop.memcpy %middle0, %first0, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  pop.memcpy %last0, %middle0, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %last1 = kgen.struct.gep %last[1] : <struct<(index, index)>>
  %value = pop.load %last1 : !kgen.pointer<index>
  hlcf.return %value : index
}

// A copy reaching an array element is split the same way a struct field's is.
//
// CHECK-LABEL: @copy_across_array_elements
// CHECK: %[[E0:.*]] = pop.stack_allocation 1 x index
// CHECK: %[[E1:.*]] = pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x array
// CHECK: %[[ALEN0:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK-NEXT: pop.memcpy %[[E0]], %{{.*}}, %[[ALEN0]]
// CHECK: pop.offset
// CHECK: %[[ALEN1:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK-NEXT: pop.memcpy %[[E1]], %{{.*}}, %[[ALEN1]]
kgen.func @copy_across_array_elements(%other: !kgen.pointer<index>) -> index {
  %a = pop.stack_allocation 1 x !kgen.array<2, index>
  %c0 = kgen.param.constant: scalar<index> = <0>
  %g = pop.array.gep %a[%c0] : <array<2, index>>
  %len = kgen.param.constant: scalar<index> = <16>
  pop.memcpy %g, %other, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %g1 = pop.array.gep %a[%c1] : <array<2, index>>
  %v = pop.load %g1 : !kgen.pointer<index>
  hlcf.return %v : index
}

// A copy on the allocation itself spans its whole extent, the same range a
// copy on the first element's GEP spans.
// CHECK-LABEL: @copy_on_the_allocation_splits
// CHECK: %[[F0:.*]] = pop.stack_allocation 1 x index
// CHECK: %[[F1:.*]] = pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x struct
// CHECK: %[[OLEN0:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK-NEXT: pop.memcpy %[[F0]], %{{.*}}, %[[OLEN0]]
// CHECK: pop.offset
// CHECK: %[[OLEN1:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK-NEXT: pop.memcpy %[[F1]], %{{.*}}, %[[OLEN1]]
kgen.func @copy_on_the_allocation_splits(
    %other: !kgen.pointer<struct<(index, index)>>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %len = kgen.param.constant: scalar<index> = <16>
  pop.memcpy %a, %other, %len : !kgen.pointer<struct<(index, index)>> -> !kgen.pointer<struct<(index, index)>>
  %g = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %v = pop.load %g : !kgen.pointer<index>
  hlcf.return %v : index
}

// A copy written directly after its own allocation splits like any other.
// CHECK-LABEL: @copy_directly_after_its_allocation
// CHECK-COUNT-2: pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 2 x index
kgen.func @copy_directly_after_its_allocation(
    %other: !kgen.pointer<index>) -> index {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %len = kgen.param.constant: scalar<index> = <16>
  %a = pop.stack_allocation 2 x index
  pop.memcpy %a, %other, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %o = pop.offset %a[%c1] : !kgen.pointer<index>
  %v = pop.load %o : !kgen.pointer<index>
  hlcf.return %v : index
}

// A copy into a stack of N is split across the slots the same way.
// CHECK-LABEL: @copy_into_a_stack_of_two
// CHECK-COUNT-2: pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 2 x
kgen.func @copy_into_a_stack_of_two(%other: !kgen.pointer<index>) -> index {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 2 x index
  %len = kgen.param.constant: scalar<index> = <16>
  pop.memcpy %a, %other, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %o = pop.offset %a[%c1] : !kgen.pointer<index>
  %v = pop.load %o : !kgen.pointer<index>
  hlcf.return %v : index
}

// A copy is split at the boundaries the element accesses pin, not at every
// element it covers. Elements 0 and 1 are addressed, so the fourteen after
// them stay one allocation and take one copy.
// CHECK-LABEL: @copy_across_sixteen_elements
// CHECK-COUNT-2: pop.stack_allocation 1 x scalar<ui8>
// CHECK: pop.stack_allocation 1 x array<14, scalar<ui8>>
// CHECK-COUNT-3: pop.memcpy
// CHECK-NOT: pop.memcpy
kgen.func @copy_across_sixteen_elements(
    %other: !kgen.pointer<scalar<ui8>>) -> !kgen.scalar<ui8> {
  %c0 = kgen.param.constant: scalar<index> = <0>
  %a = pop.stack_allocation 1 x !kgen.array<16, scalar<ui8>>
  %g = pop.array.gep %a[%c0] : <array<16, scalar<ui8>>>
  %len = kgen.param.constant: scalar<index> = <16>
  pop.memcpy %g, %other, %len : !kgen.pointer<scalar<ui8>> -> !kgen.pointer<scalar<ui8>>
  %c1 = kgen.param.constant: scalar<index> = <1>
  %g1 = pop.array.gep %a[%c1] : <array<16, scalar<ui8>>>
  %v = pop.load %g1 : !kgen.pointer<scalar<ui8>>
  hlcf.return %v : !kgen.scalar<ui8>
}

// A copy behind a nested GEP is seen at the byte it really addresses.
// CHECK-LABEL: @copy_behind_a_nested_gep
// CHECK-COUNT-3: pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation 1 x struct
kgen.func @copy_behind_a_nested_gep(%other: !kgen.pointer<index>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(struct<(index, index)>, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(struct<(index, index)>, index)>>
  %n = kgen.struct.gep %g0[1] : <struct<(index, index)>> -> <index>
  %len = kgen.param.constant: scalar<index> = <8>
  pop.memcpy %n, %other, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %g1 = kgen.struct.gep %a[1] : <struct<(struct<(index, index)>, index)>>
  %v = pop.load %g1 : !kgen.pointer<index>
  hlcf.return %v : index
}

// A union member starts where the union does, so the copy's range is known
// and it splits.
// CHECK-LABEL: @copy_through_union_bitcast_splits
// CHECK-NOT: pop.stack_allocation 1 x struct
// CHECK: %[[UNION:.*]] = pop.stack_allocation 1 x union
// CHECK: %[[FIELD:.*]] = pop.stack_allocation 1 x scalar<index>
// CHECK: %[[LEN0:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK: pop.memcpy %[[UNION]], %{{.*}}, %[[LEN0]]
// CHECK: pop.memcpy %[[FIELD]]
// CHECK-NOT: pop.memcpy
kgen.func @copy_through_union_bitcast_splits(
    %d: !kgen.scalar<index>, %from: !kgen.pointer<scalar<index>>)
    -> !kgen.scalar<index> {
  %a = pop.stack_allocation 1 x !kgen.struct<(union<scalar<index>, scalar<si32>>, scalar<index>)>
  %gu = kgen.struct.gep %a[0] : <struct<(union<scalar<index>, scalar<si32>>, scalar<index>)>>
  %gd = kgen.struct.gep %a[1] : <struct<(union<scalar<index>, scalar<si32>>, scalar<index>)>>
  pop.store %d, %gd : !kgen.pointer<scalar<index>>
  %u = pop.union.bitcast %gu : <union<scalar<index>, scalar<si32>>> as <scalar<index>>
  %len = kgen.param.constant: scalar<index> = <16>
  pop.memcpy %u, %from, %len : !kgen.pointer<scalar<index>> -> !kgen.pointer<scalar<index>>
  %v = pop.load %gd : !kgen.pointer<scalar<index>>
  hlcf.return %v : !kgen.scalar<index>
}

// The control: with no copy to split, the same struct decomposes.
// CHECK-LABEL: @plain_dtype_field_decomposes
// CHECK: pop.stack_allocation 1 x index
// CHECK: pop.stack_allocation 1 x dtype
// CHECK-NOT: pop.stack_allocation 1 x struct
kgen.func @plain_dtype_field_decomposes(%d: !kgen.dtype, %x: index) {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, dtype)>
  %g0 = kgen.struct.gep %a[0] : <struct<(index, dtype)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(index, dtype)>>
  pop.store %x, %g0 : !kgen.pointer<index>
  pop.store %d, %g1 : !kgen.pointer<dtype>
  hlcf.return
}

// Only the two copies reach the 64 slots. No access addresses one, so the stack
// stays one allocation and each copy stays one copy.
// CHECK-LABEL: @copy_over_an_unaddressed_stack_stays_whole
// CHECK: %[[A:.*]] = pop.stack_allocation 64 x index
// CHECK-NOT: pop.stack_allocation
// CHECK: pop.memcpy %[[A]], %arg0
// CHECK-NEXT: pop.memcpy %arg1, %[[A]]
// CHECK-NOT: pop.memcpy
kgen.func @copy_over_an_unaddressed_stack_stays_whole(
    %other: !kgen.pointer<index>, %dst: !kgen.pointer<index>) {
  %a = pop.stack_allocation 64 x index
  %len = kgen.param.constant: scalar<index> = <512>
  pop.memcpy %a, %other, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  pop.memcpy %dst, %a, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  hlcf.return
}

// The load addresses slot 5 only. The slots on each side of it stay grouped,
// so the copy over the 64 slots splits into three copies and not into 64.
// CHECK-LABEL: @copy_over_a_stack_with_one_addressed_slot
// CHECK: %[[LOW:.*]] = pop.stack_allocation 5 x index
// CHECK-NEXT: %[[SLOT:.*]] = pop.stack_allocation 1 x index
// CHECK-NEXT: %[[HIGH:.*]] = pop.stack_allocation 58 x index
// CHECK-NOT: pop.stack_allocation
// CHECK: %[[LOWLEN:.*]] = kgen.param.constant: scalar<index> = <40>
// CHECK: pop.memcpy %[[LOW]], %{{.*}}, %[[LOWLEN]]
// CHECK: %[[SLOTLEN:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK: pop.memcpy %[[SLOT]], %{{.*}}, %[[SLOTLEN]]
// CHECK: %[[HIGHLEN:.*]] = kgen.param.constant: scalar<index> = <464>
// CHECK: pop.memcpy %[[HIGH]], %{{.*}}, %[[HIGHLEN]]
// CHECK-NOT: pop.memcpy
// CHECK: pop.load %[[SLOT]]
kgen.func @copy_over_a_stack_with_one_addressed_slot(
    %other: !kgen.pointer<index>) -> index {
  %c5 = kgen.param.constant: scalar<index> = <5>
  %a = pop.stack_allocation 64 x index
  %len = kgen.param.constant: scalar<index> = <512>
  pop.memcpy %a, %other, %len : !kgen.pointer<index> -> !kgen.pointer<index>
  %o = pop.offset %a[%c5] : !kgen.pointer<index>
  %v = pop.load %o : !kgen.pointer<index>
  hlcf.return %v : index
}

// The store on the allocation addresses slot 0, so slot 0 is a partition of
// its own and slots 1 to 3 stay grouped. The second partition starts at byte
// 4 and keeps the alignment that byte 4 preserves. The copy splits in two,
// and each lifetime marker takes both partitions.
// CHECK-LABEL: @stack_with_a_store_a_copy_an_alignment_and_markers
// CHECK: %[[S0:.*]] = pop.stack_allocation 1 x i32 align 16 marked{{$}}
// CHECK-NEXT: %[[REST:.*]] = pop.stack_allocation 3 x i32 align 4 marked{{$}}
// CHECK-NOT: pop.stack_allocation
// CHECK: lifetime.start(%[[S0]], %[[REST]])
// CHECK: pop.store %arg0, %[[S0]]
// CHECK: %[[S0LEN:.*]] = kgen.param.constant: scalar<index> = <4>
// CHECK: pop.memcpy %[[S0]], %{{.*}}, %[[S0LEN]]
// CHECK: %[[RESTLEN:.*]] = kgen.param.constant: scalar<index> = <12>
// CHECK: pop.memcpy %[[REST]], %{{.*}}, %[[RESTLEN]]
// CHECK-NOT: pop.memcpy
// CHECK: lifetime.end(%[[S0]], %[[REST]])
kgen.func @stack_with_a_store_a_copy_an_alignment_and_markers(
    %x: i32, %src: !kgen.pointer<i32>) {
  %a = pop.stack_allocation 4 x i32 align 16 marked
  pop.stack_alloc.lifetime.start(%a) : !kgen.pointer<i32>
  pop.store %x, %a : !kgen.pointer<i32>
  %len = kgen.param.constant: scalar<index> = <16>
  pop.memcpy %a, %src, %len : !kgen.pointer<i32> -> !kgen.pointer<i32>
  pop.stack_alloc.lifetime.end(%a) : !kgen.pointer<i32>
  hlcf.return
}

// The load addresses slot 3, so slots 0 to 2 stay grouped. The copy of 8
// bytes ends inside that partition and moves onto its allocation whole.
// CHECK-LABEL: @copy_that_ends_inside_a_stack_partition
// CHECK: %[[LOW:.*]] = pop.stack_allocation 3 x i32
// CHECK-NEXT: %[[SLOT:.*]] = pop.stack_allocation 1 x i32
// CHECK-NOT: pop.stack_allocation
// CHECK: %[[LEN:.*]] = kgen.param.constant: scalar<index> = <8>
// CHECK: pop.memcpy %[[LOW]], %arg0, %[[LEN]]
// CHECK-NOT: pop.memcpy
// CHECK: pop.load %[[SLOT]]
kgen.func @copy_that_ends_inside_a_stack_partition(
    %src: !kgen.pointer<i32>) -> i32 {
  %c3 = kgen.param.constant: scalar<index> = <3>
  %a = pop.stack_allocation 4 x i32
  %len = kgen.param.constant: scalar<index> = <8>
  pop.memcpy %a, %src, %len : !kgen.pointer<i32> -> !kgen.pointer<i32>
  %o = pop.offset %a[%c3] : !kgen.pointer<i32>
  %v = pop.load %o : !kgen.pointer<i32>
  hlcf.return %v : i32
}

}
