// SROA gives one allocation to each run of elements that no GEP addresses, so
// an aggregate only a whole-value access reaches stays whole and takes one
// copy rather than one per element.
//
// RUN: kgen-opt -sroa -allow-unregistered-dialect %s | FileCheck %s

!subroutine = !debuginfo.subroutine<() -> (): DW_CC_normal>
!member = !debuginfo.member<a: index>
!quad = !debuginfo.struct<Quad(!member, !member, !member, !member)>
!quadptr = !debuginfo.ti.ptr<!quad>
#subprogram = #debuginfo.subprogram<sourceName = <"q">> : !subroutine
#var = #debuginfo.local_variable<scope = #subprogram, name = "q"> : !quadptr
#fileLoc = loc("foo.mlir":0:0)
#loc = loc(fused<#subprogram>[#fileLoc])

module attributes {M.target_info = #M.target<triple = "x86_64-unknown-linux-gnu", arch = "", features = "", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width = 128>} {

// Nothing addresses an element, so the whole array stays one partition and
// each copy stays one copy.
// CHECK-LABEL: @copy_with_no_element_access_stays_whole
// CHECK: pop.stack_allocation 1 x array<4, index>
// CHECK-NOT: pop.stack_allocation 1 x index
kgen.func @copy_with_no_element_access_stays_whole(
    %in: !kgen.pointer<array<4, index>>,
    %out: !kgen.pointer<array<4, index>>) {
  %len = kgen.param.constant: scalar<index> = <32>
  %a = pop.stack_allocation 1 x !pop.array<4, index>
  pop.memcpy %a, %in, %len : !kgen.pointer<array<4, index>> -> !kgen.pointer<array<4, index>>
  pop.memcpy %out, %a, %len : !kgen.pointer<array<4, index>> -> !kgen.pointer<array<4, index>>
  hlcf.return
}

// Nothing addresses a field, so the whole struct stays one partition and
// each copy stays one copy.
// CHECK-LABEL: @copy_with_no_field_access_stays_whole
// CHECK: pop.stack_allocation 1 x struct<(index, index, index, index)>
// CHECK-NOT: pop.stack_allocation 1 x index
kgen.func @copy_with_no_field_access_stays_whole(
    %in: !kgen.pointer<struct<(index, index, index, index)>>,
    %out: !kgen.pointer<struct<(index, index, index, index)>>) {
  %len = kgen.param.constant: scalar<index> = <32>
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index, index, index)>
  pop.memcpy %a, %in, %len : !kgen.pointer<struct<(index, index, index, index)>> -> !kgen.pointer<struct<(index, index, index, index)>>
  pop.memcpy %out, %a, %len : !kgen.pointer<struct<(index, index, index, index)>> -> !kgen.pointer<struct<(index, index, index, index)>>
  hlcf.return
}

// A read of field 1 pins a boundary on each side of it, so each copy splits
// into three: field 0, field 1, and the two fields after it, which make a
// struct of their own. Each new copy addresses the allocation of its
// partition directly, with no pointer computed from the old allocation.
// CHECK-LABEL: @copy_through_a_field_read
// CHECK: %[[F0:.*]] = pop.stack_allocation 1 x index
// CHECK-NEXT: %[[F1:.*]] = pop.stack_allocation 1 x index
// CHECK-NEXT: %[[TAIL:.*]] = pop.stack_allocation 1 x struct<(index, index)>
// CHECK-NOT: kgen.struct.gep
// CHECK: pop.memcpy %[[F0]], %{{.*}},
// CHECK: pop.memcpy %[[F1]], %{{.*}},
// CHECK: pop.memcpy %[[TAIL]], %{{.*}},
// CHECK: pop.memcpy %{{.*}}, %[[F0]],
// CHECK: pop.memcpy %{{.*}}, %[[F1]],
// CHECK: pop.memcpy %{{.*}}, %[[TAIL]],
// CHECK-NOT: pop.memcpy
// CHECK-NOT: kgen.struct.gep
// CHECK: hlcf.return
kgen.func @copy_through_a_field_read(
    %in: !kgen.pointer<struct<(index, index, index, index)>>,
    %out: !kgen.pointer<struct<(index, index, index, index)>>) -> index {
  %len = kgen.param.constant: scalar<index> = <32>
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index, index, index)>
  pop.memcpy %a, %in, %len : !kgen.pointer<struct<(index, index, index, index)>> -> !kgen.pointer<struct<(index, index, index, index)>>
  %g = kgen.struct.gep %a[1] : <struct<(index, index, index, index)>>
  %v = pop.load %g : !kgen.pointer<index>
  pop.memcpy %out, %a, %len : !kgen.pointer<struct<(index, index, index, index)>> -> !kgen.pointer<struct<(index, index, index, index)>>
  hlcf.return %v : index
}

// A write to element 1 pins a boundary on each side of it, so each copy
// splits into three: element 0, element 1, and the two elements after it.
// CHECK-LABEL: @copy_through_an_element_write
// CHECK: %[[E0:.*]] = pop.stack_allocation 1 x index
// CHECK-NEXT: %[[E1:.*]] = pop.stack_allocation 1 x index
// CHECK-NEXT: %[[TAIL:.*]] = pop.stack_allocation 1 x array<2, index>
// CHECK-NOT: pop.array.gep
// CHECK: pop.memcpy %[[E0]], %{{.*}},
// CHECK: pop.memcpy %[[E1]], %{{.*}},
// CHECK: pop.memcpy %[[TAIL]], %{{.*}},
// CHECK: pop.memcpy %{{.*}}, %[[E0]],
// CHECK: pop.memcpy %{{.*}}, %[[E1]],
// CHECK: pop.memcpy %{{.*}}, %[[TAIL]],
// CHECK-NOT: pop.memcpy
// CHECK-NOT: pop.array.gep
// CHECK: hlcf.return
kgen.func @copy_through_an_element_write(
    %in: !kgen.pointer<array<4, index>>,
    %out: !kgen.pointer<array<4, index>>, %x: index) {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %len = kgen.param.constant: scalar<index> = <32>
  %a = pop.stack_allocation 1 x !pop.array<4, index>
  pop.memcpy %a, %in, %len : !kgen.pointer<array<4, index>> -> !kgen.pointer<array<4, index>>
  %g = pop.array.gep %a[%c1] : <array<4, index>>
  pop.store %x, %g : !kgen.pointer<index>
  pop.memcpy %out, %a, %len : !kgen.pointer<array<4, index>> -> !kgen.pointer<array<4, index>>
  hlcf.return
}


// A read of field 1 leaves fields 2 and 3 in one partition, which the copy
// keeps whole. A whole-struct store is taken apart into the partitions, and a
// whole-struct load puts the value back together. The merged partition gets no
// `debuginfo.value`, since no single field describes it.
// CHECK-LABEL: @a_merged_run_rebuilds_the_struct
// CHECK: %[[F0:.*]] = pop.stack_allocation 1 x index
// CHECK-NEXT: %[[F1:.*]] = pop.stack_allocation 1 x index
// CHECK-NEXT: %[[TAIL:.*]] = pop.stack_allocation 1 x struct<(index, index)> align 8{{$}}
// CHECK-NEXT: debuginfo.value {{.*}} = %[[F0]]
// CHECK-NEXT: debuginfo.value {{.*}} = %[[F1]]
// CHECK-NOT: debuginfo.value
// CHECK: kgen.struct.extract %arg0[2]
// CHECK-NEXT: kgen.struct.extract %arg0[3]
// CHECK-NEXT: %[[PAIR:.*]] = kgen.struct.create
// CHECK-NEXT: pop.store %[[PAIR]], %[[TAIL]]
// CHECK: %[[WHOLE:.*]] = pop.load %[[TAIL]]
// CHECK-NEXT: kgen.struct.extract %[[WHOLE]][0]
// CHECK-NEXT: kgen.struct.extract %[[WHOLE]][1]
// CHECK-NEXT: kgen.struct.create
kgen.func @a_merged_run_rebuilds_the_struct(
    %in: !kgen.struct<(index, index, index, index)>,
    %src: !kgen.pointer<struct<(index, index, index, index)>>) -> !kgen.struct<(index, index, index, index)> {
  %len = kgen.param.constant: scalar<index> = <32> loc(#loc)
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index, index, index)> loc(#loc)
  debuginfo.value #var = %a : !kgen.pointer<struct<(index, index, index, index)>> loc(#loc)
  pop.memcpy %a, %src, %len : !kgen.pointer<struct<(index, index, index, index)>> -> !kgen.pointer<struct<(index, index, index, index)>> loc(#loc)
  pop.store %in, %a : !kgen.pointer<struct<(index, index, index, index)>> loc(#loc)
  %g = kgen.struct.gep %a[1] : <struct<(index, index, index, index)>> loc(#loc)
  %f = pop.load %g : !kgen.pointer<index> loc(#loc)
  %whole = pop.load %a : !kgen.pointer<struct<(index, index, index, index)>> loc(#loc)
  hlcf.return %whole : !kgen.struct<(index, index, index, index)> loc(#loc)
} loc(#loc)

// An array rebuilds its merged partition with `pop.array.get` and
// `pop.array.create`.
// CHECK-LABEL: @a_merged_run_rebuilds_the_array
// CHECK: %[[E0:.*]] = pop.stack_allocation 1 x index
// CHECK-NEXT: %[[E1:.*]] = pop.stack_allocation 1 x index
// CHECK-NEXT: %[[TAIL:.*]] = pop.stack_allocation 1 x array<2, index>
// CHECK: pop.array.get %arg0[2]
// CHECK-NEXT: pop.array.get %arg0[3]
// CHECK-NEXT: %[[PAIR:.*]] = pop.array.create
// CHECK-NEXT: pop.store %[[PAIR]], %[[TAIL]]
// CHECK: %[[WHOLE:.*]] = pop.load %[[TAIL]]
// CHECK-NEXT: pop.array.get %[[WHOLE]][0]
// CHECK-NEXT: pop.array.get %[[WHOLE]][1]
// CHECK-NEXT: pop.array.create
kgen.func @a_merged_run_rebuilds_the_array(
    %in: !pop.array<4, index>,
    %src: !kgen.pointer<array<4, index>>) -> !pop.array<4, index> {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %len = kgen.param.constant: scalar<index> = <32>
  %a = pop.stack_allocation 1 x !pop.array<4, index>
  pop.memcpy %a, %src, %len : !kgen.pointer<array<4, index>> -> !kgen.pointer<array<4, index>>
  pop.store %in, %a : !kgen.pointer<array<4, index>>
  %g = pop.array.gep %a[%c1] : !kgen.pointer<array<4, index>>
  %f = pop.load %g : !kgen.pointer<index>
  %whole = pop.load %a : !kgen.pointer<array<4, index>>
  hlcf.return %whole : !pop.array<4, index>
}


// A run merges so that one copy over it stays one copy. With no copy reaching
// the allocation the run buys nothing, so each field keeps its own allocation
// and mem2reg can promote it.
// CHECK-LABEL: @a_run_with_no_copy_does_not_merge
// CHECK-COUNT-4: pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation
kgen.func @a_run_with_no_copy_does_not_merge(
    %in: !kgen.struct<(index, index, index, index)>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index, index, index)>
  pop.store %in, %a : !kgen.pointer<struct<(index, index, index, index)>>
  %g = kgen.struct.gep %a[1] : <struct<(index, index, index, index)>>
  %v = pop.load %g : !kgen.pointer<index>
  hlcf.return %v : index
}

// A struct with no field owns no bytes. The decomposition gives it no
// allocation at all and erases the one it had, with the accesses to it.
// CHECK-LABEL: @an_empty_struct_is_erased
// CHECK-NOT: pop.stack_allocation
// CHECK-NOT: pop.store
// CHECK-NOT: pop.load
// CHECK: kgen.struct.create()
kgen.func @an_empty_struct_is_erased(%in: !kgen.struct<()>) -> !kgen.struct<()> {
  %a = pop.stack_allocation 1 x !kgen.struct<()>
  pop.store %in, %a : !kgen.pointer<struct<()>>
  %v = pop.load %a : !kgen.pointer<struct<()>>
  hlcf.return %v : !kgen.struct<()>
}

// The run of fields 2 to 4 starts at byte 12 of a struct with alignment 8.
// Its allocation keeps the alignment that byte 12 preserves, which is 4.
// CHECK-LABEL: @a_merged_run_keeps_the_alignment_of_its_offset
// CHECK: pop.stack_allocation 1 x index align 8{{$}}
// CHECK-NEXT: %[[F1:.*]] = pop.stack_allocation 1 x i32 align 8{{$}}
// CHECK-NEXT: pop.stack_allocation 1 x struct<(i32, i32, i32)> align 4{{$}}
// CHECK-NOT: pop.stack_allocation
// CHECK: pop.load %[[F1]]
kgen.func @a_merged_run_keeps_the_alignment_of_its_offset(
    %in: !kgen.pointer<struct<(index, i32, i32, i32, i32)>>) -> i32 {
  %len = kgen.param.constant: scalar<index> = <24>
  %a = pop.stack_allocation 1 x !kgen.struct<(index, i32, i32, i32, i32)>
  pop.memcpy %a, %in, %len : !kgen.pointer<struct<(index, i32, i32, i32, i32)>> -> !kgen.pointer<struct<(index, i32, i32, i32, i32)>>
  %g = kgen.struct.gep %a[1] : <struct<(index, i32, i32, i32, i32)>>
  %v = pop.load %g : !kgen.pointer<i32>
  hlcf.return %v : i32
}

// The stored struct is built here from its two fields. Each field goes to its
// allocation directly, and no `kgen.struct.extract` reads it back out of the
// struct.
// CHECK-LABEL: @store_of_a_created_struct
// CHECK: %[[F0:.*]] = pop.stack_allocation 1 x index
// CHECK-NEXT: %[[F1:.*]] = pop.stack_allocation 1 x index
// CHECK-NOT: kgen.struct.extract
// CHECK: pop.store %arg0, %[[F0]]
// CHECK-NEXT: pop.store %arg1, %[[F1]]
// CHECK-NOT: kgen.struct.extract
// CHECK: hlcf.return
kgen.func @store_of_a_created_struct(%x: index, %y: index) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  %s = kgen.struct.create(%x, %y) : !kgen.struct<(index, index)>
  pop.store %s, %a : !kgen.pointer<struct<(index, index)>>
  %g = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %v = pop.load %g : !kgen.pointer<index>
  hlcf.return %v : index
}

// The same for an array that is built here from its two elements.
// CHECK-LABEL: @store_of_a_created_array
// CHECK: %[[E0:.*]] = pop.stack_allocation 1 x index
// CHECK-NEXT: %[[E1:.*]] = pop.stack_allocation 1 x index
// CHECK-NOT: pop.array.get
// CHECK: pop.store %arg0, %[[E0]]
// CHECK-NEXT: pop.store %arg1, %[[E1]]
// CHECK-NOT: pop.array.get
// CHECK: hlcf.return
kgen.func @store_of_a_created_array(%x: index, %y: index) -> index {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 1 x !pop.array<2, index>
  %s = pop.array.create [%x, %y] : !pop.array<2, index>
  pop.store %s, %a : !kgen.pointer<array<2, index>>
  %g = pop.array.gep %a[%c1] : <array<2, index>>
  %v = pop.load %g : !kgen.pointer<index>
  hlcf.return %v : index
}

}
