// Decomposition hands each element its own allocation, so the properties the
// aggregate allocation carried have to travel with them -- or, where they
// cannot, stop the decomposition.
//
// RUN: kgen-opt -sroa -allow-unregistered-dialect %s | FileCheck %s

module attributes {M.target_info = #M.target<triple = "x86_64-unknown-linux-gnu", arch = "", features = "", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width = 128>} {

// A scalar allocation in the default address space names different memory
// from the one it replaces.
// CHECK-LABEL: @struct_keeps_address_space
// CHECK-COUNT-2: pop.stack_allocation 1 x index address_space 5
// CHECK-NOT: pop.stack_allocation
kgen.func @struct_keeps_address_space(%v: !kgen.struct<(index, index)>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)> address_space 5
  pop.store %v, %a : !kgen.pointer<struct<(index, index)>, 5>
  %g = kgen.struct.gep %a[1] : <struct<(index, index)>, 5>
  %l = pop.load %g : !kgen.pointer<index, 5>
  hlcf.return %l : index
}

// CHECK-LABEL: @array_keeps_address_space
// CHECK-COUNT-2: pop.stack_allocation 1 x index address_space 5
// CHECK-NOT: pop.stack_allocation
kgen.func @array_keeps_address_space(%v: !pop.array<2, index>) -> index {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 1 x !pop.array<2, index> address_space 5
  pop.store %v, %a : !kgen.pointer<array<2, index>, 5>
  %g = pop.array.gep %a[%c1] : <array<2, index>, 5>
  %l = pop.load %g : !kgen.pointer<index, 5>
  hlcf.return %l : index
}

// A volatile access names the whole aggregate once, which one access per
// element is not.
// CHECK-LABEL: @volatile_store_keeps_struct
// CHECK: pop.stack_allocation 1 x struct<(index, index)>
// CHECK: pop.store volatile
kgen.func @volatile_store_keeps_struct(%v: !kgen.struct<(index, index)>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  pop.store volatile %v, %a : !kgen.pointer<struct<(index, index)>>
  %g = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %l = pop.load %g : !kgen.pointer<index>
  hlcf.return %l : index
}

// CHECK-LABEL: @volatile_load_keeps_array
// CHECK: pop.stack_allocation 1 x array<2, index>
// CHECK: pop.load volatile
kgen.func @volatile_load_keeps_array(%v: !pop.array<2, index>) -> !pop.array<2, index> {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 1 x !pop.array<2, index>
  pop.store %v, %a : !kgen.pointer<array<2, index>>
  %g = pop.array.gep %a[%c1] : <array<2, index>>
  %w = pop.load %g : !kgen.pointer<index>
  %l = pop.load volatile %a : !kgen.pointer<array<2, index>>
  hlcf.return %l : !pop.array<2, index>
}

// The same holds for the stack of N the replacer treats as the aggregate.
// CHECK-LABEL: @volatile_store_keeps_stack
// CHECK: pop.stack_allocation 2 x index
// CHECK-NOT: pop.stack_allocation
kgen.func @volatile_store_keeps_stack(%v: index) -> index {
  %c1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 2 x index
  pop.store volatile %v, %a : !kgen.pointer<index>
  %o = pop.offset %a[%c1] : !kgen.pointer<index>
  %l = pop.load %o : !kgen.pointer<index>
  hlcf.return %l : index
}

// The control: nothing about this one is volatile, so it still decomposes.
// CHECK-LABEL: @plain_store_decomposes
// CHECK-COUNT-2: pop.stack_allocation 1 x index
// CHECK-NOT: pop.stack_allocation
kgen.func @plain_store_decomposes(%v: !kgen.struct<(index, index)>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)>
  pop.store %v, %a : !kgen.pointer<struct<(index, index)>>
  %g = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %l = pop.load %g : !kgen.pointer<index>
  hlcf.return %l : index
}

// A field's alignment comes from the aggregate around it, not from its own
// type. Field 1 sits at byte eight of an eight-aligned struct, so an access
// written against that alignment has to keep holding once the field is given
// an allocation of its own.
// CHECK-LABEL: @field_keeps_aggregate_alignment
// CHECK: pop.stack_allocation 1 x i64 align 8
// CHECK: pop.stack_allocation 1 x i32 align 8
// CHECK: pop.stack_allocation 1 x i64 align 8
kgen.func @field_keeps_aggregate_alignment(%v: !kgen.struct<(i64, i32, i64)>) -> i32 {
  %a = pop.stack_allocation 1 x !kgen.struct<(i64, i32, i64)>
  pop.store %v, %a : !kgen.pointer<struct<(i64, i32, i64)>>
  %g = kgen.struct.gep %a[1] : <struct<(i64, i32, i64)>>
  %l = pop.load %g align<8> : !kgen.pointer<i32>
  hlcf.return %l : i32
}

// An alignment stronger than the type's own reaches each element only as far
// as that element's own offset is aligned. Field 1 sits at byte eight, so an
// access to it was never written against the 64 the allocation states.
// CHECK-LABEL: @explicit_alignment_is_carried
// CHECK: pop.stack_allocation 1 x index align 64
// CHECK: pop.stack_allocation 1 x index align 8
// CHECK-NOT: pop.stack_allocation
kgen.func @explicit_alignment_is_carried(%v: !kgen.struct<(index, index)>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)> align 64
  pop.store %v, %a : !kgen.pointer<struct<(index, index)>>
  %g = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %l = pop.load %g : !kgen.pointer<index>
  hlcf.return %l : index
}

// Lowering gives an allocation the larger of its type's ABI alignment and the
// one it states, so a weaker stated alignment never reached the elements and
// must not reach the scalars replacing them either.
// CHECK-LABEL: @understated_alignment_does_not_weaken_elements
// CHECK-COUNT-2: pop.stack_allocation 1 x index align 8
// CHECK-NOT: pop.stack_allocation
kgen.func @understated_alignment_does_not_weaken_elements(
    %v: !kgen.struct<(index, index)>) -> index {
  %a = pop.stack_allocation 1 x !kgen.struct<(index, index)> align 1
  pop.store %v, %a : !kgen.pointer<struct<(index, index)>>
  %g = kgen.struct.gep %a[1] : <struct<(index, index)>>
  %l = pop.load %g : !kgen.pointer<index>
  hlcf.return %l : index
}

// A resolved untagged union has a layout like any other member, so a struct
// holding one still decomposes and its fields still carry the struct's
// alignment rather than their own.
// CHECK-LABEL: @union_member_keeps_aggregate_alignment
// CHECK: pop.stack_allocation 1 x untagged_union<i64> align 8
// CHECK: pop.stack_allocation 1 x i8 align 8
kgen.func @union_member_keeps_aggregate_alignment(
    %v: !kgen.struct<(untagged_union<i64>, i8)>) -> i8 {
  %a = pop.stack_allocation 1 x !kgen.struct<(untagged_union<i64>, i8)>
  pop.store %v, %a : !kgen.pointer<struct<(untagged_union<i64>, i8)>>
  %g = kgen.struct.gep %a[1] : <struct<(untagged_union<i64>, i8)>>
  %l = pop.load %g : !kgen.pointer<i8>
  hlcf.return %l : i8
}

// A field that does not sit at a multiple of the allocation's alignment is
// reached through what its own offset divides. Field 2 of this struct is at
// byte twelve of an eight-aligned allocation, so four is all it ever had.
// CHECK-LABEL: @field_at_an_odd_offset_keeps_its_own_alignment
// CHECK: pop.stack_allocation 1 x i64 align 8
// CHECK: pop.stack_allocation 1 x i32 align 8
// CHECK: pop.stack_allocation 1 x i32 align 4
kgen.func @field_at_an_odd_offset_keeps_its_own_alignment(
    %v: !kgen.struct<(i64, i32, i32)>) -> i32 {
  %a = pop.stack_allocation 1 x !kgen.struct<(i64, i32, i32)>
  pop.store %v, %a : !kgen.pointer<struct<(i64, i32, i32)>>
  %g = kgen.struct.gep %a[2] : <struct<(i64, i32, i32)>>
  %l = pop.load %g : !kgen.pointer<i32>
  hlcf.return %l : i32
}

// A struct holding a type with no layout of its own still decomposes. Neither
// the allocation nor the struct states an alignment, so the scalars carry
// none, as they did before.
// CHECK-LABEL: @field_with_no_layout_decomposes
// CHECK: pop.stack_allocation 1 x memref<4xf32>{{$}}
// CHECK-NEXT: pop.stack_allocation 1 x index{{$}}
// CHECK-NOT: pop.stack_allocation 1 x struct
kgen.func @field_with_no_layout_decomposes(%v: memref<4xf32>, %w: index) {
  %a = pop.stack_allocation 1 x !kgen.struct<(memref<4xf32>, index)>
  %g0 = kgen.struct.gep %a[0] : <struct<(memref<4xf32>, index)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(memref<4xf32>, index)>>
  pop.store %v, %g0 : !kgen.pointer<memref<4xf32>>
  pop.store %w, %g1 : !kgen.pointer<index>
  hlcf.return
}

// An alignment still held as a parametric expression is not a number to take
// the larger of, and it may resolve to more than the aggregate's own, so the
// allocation stays whole rather than handing the scalars a guess.
// CHECK-LABEL: @parametric_alignment_keeps_struct
// CHECK: pop.stack_allocation 1 x struct<(i64, i32, i64)> align n
// CHECK-NOT: pop.stack_allocation 1 x i64
kgen.generator @parametric_alignment_keeps_struct<n>(%v: i64) -> i64 {
  %a = pop.stack_allocation 1 x !kgen.struct<(i64, i32, i64)> align n
  %g = kgen.struct.gep %a[0] : <struct<(i64, i32, i64)>>
  pop.store %v, %g align<64> : !kgen.pointer<i64>
  %r = pop.load %g align<64> : !kgen.pointer<i64>
  hlcf.return %r : i64
}

}
