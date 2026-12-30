// RUN: kgen-opt -sroa -split-input-file -allow-unregistered-dialect %s \
// RUN:   | FileCheck %s

// SROA aligns each scalar allocation to the part of the aggregate's alignment
// that its offset preserves.

module attributes {M.target_info = #M.target<triple="", arch="", features="", data_layout="", simd_bit_width=128>} {

// CHECK-LABEL: @aligned_struct
// CHECK: pop.stack_allocation 1 x scalar<index> align 64
// CHECK-NEXT: pop.stack_allocation 1 x scalar<index> align 8
// CHECK-NEXT: pop.stack_allocation 1 x scalar<index> align 16
kgen.func @aligned_struct() {
  %a = pop.stack_allocation 1 x !kgen.struct<(scalar<index>, scalar<index>, scalar<index>) align(64)>
  %g0 = kgen.struct.gep %a[0] : <struct<(scalar<index>, scalar<index>, scalar<index>) align(64)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(scalar<index>, scalar<index>, scalar<index>) align(64)>>
  %g2 = kgen.struct.gep %a[2] : <struct<(scalar<index>, scalar<index>, scalar<index>) align(64)>>
  %l0 = pop.load %g0 : !kgen.pointer<scalar<index>>
  %l1 = pop.load %g1 : !kgen.pointer<scalar<index>>
  %l2 = pop.load %g2 : !kgen.pointer<scalar<index>>
  hlcf.return
}

// The alignment of an inner struct stays when SROA also splits the inner
// struct.
// CHECK-LABEL: @nested_aligned_struct
// CHECK: pop.stack_allocation 1 x scalar<index> align 128
// CHECK-NOT: pop.stack_allocation
kgen.func @nested_aligned_struct() {
  %a = pop.stack_allocation 1 x !kgen.struct<(struct<(scalar<index>) align(128)>)>
  %g = kgen.struct.gep %a[0] : <struct<(struct<(scalar<index>) align(128)>)>>
  %gg = kgen.struct.gep %g[0] : <struct<(scalar<index>) align(128)>>
  %l0 = pop.load %gg : !kgen.pointer<scalar<index>>
  hlcf.return
}

// When both the outer and the inner struct have an alignment, each field of
// the inner struct keeps the part of the inner struct alignment that its
// offset preserves. The inner struct is at offset 32, so it has alignment 32.
// CHECK-LABEL: @nested_both_aligned_struct
// CHECK: pop.stack_allocation 1 x scalar<index> align 128
// CHECK-NEXT: pop.stack_allocation 1 x scalar<index> align 32
// CHECK-NEXT: pop.stack_allocation 1 x scalar<index> align 8
// CHECK-NOT: pop.stack_allocation
kgen.func @nested_both_aligned_struct() {
  %a = pop.stack_allocation 1 x !kgen.struct<(scalar<index>, struct<(scalar<index>, scalar<index>) align(32)>) align(128)>
  %g0 = kgen.struct.gep %a[0] : <struct<(scalar<index>, struct<(scalar<index>, scalar<index>) align(32)>) align(128)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(scalar<index>, struct<(scalar<index>, scalar<index>) align(32)>) align(128)>>
  %g10 = kgen.struct.gep %g1[0] : <struct<(scalar<index>, scalar<index>) align(32)>>
  %g11 = kgen.struct.gep %g1[1] : <struct<(scalar<index>, scalar<index>) align(32)>>
  %l0 = pop.load %g0 : !kgen.pointer<scalar<index>>
  %l1 = pop.load %g10 : !kgen.pointer<scalar<index>>
  %l2 = pop.load %g11 : !kgen.pointer<scalar<index>>
  hlcf.return
}

// An allocation alignment larger than the struct alignment applies.
// CHECK-LABEL: @allocation_align_larger
// CHECK: pop.stack_allocation 1 x scalar<index> align 128
// CHECK-NEXT: pop.stack_allocation 1 x scalar<index> align 8
kgen.func @allocation_align_larger() {
  %a = pop.stack_allocation 1 x !kgen.struct<(scalar<index>, scalar<index>) align(16)> align 128
  %g0 = kgen.struct.gep %a[0] : <struct<(scalar<index>, scalar<index>) align(16)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(scalar<index>, scalar<index>) align(16)>>
  %l0 = pop.load %g0 : !kgen.pointer<scalar<index>>
  %l1 = pop.load %g1 : !kgen.pointer<scalar<index>>
  hlcf.return
}

// A field pointer reaching an operation the walk has not proved a rebound
// pointer survives keeps the aggregate whole, so the cases above state their
// alignments through a load rather than an opaque user.
// CHECK-LABEL: @opaque_user_keeps_struct
// CHECK: pop.stack_allocation 1 x struct<(scalar<index>, scalar<index>) align(64)>
// CHECK-NOT: pop.stack_allocation 1 x scalar<index>
kgen.func @opaque_user_keeps_struct() {
  %a = pop.stack_allocation 1 x !kgen.struct<(scalar<index>, scalar<index>) align(64)>
  %g0 = kgen.struct.gep %a[0] : <struct<(scalar<index>, scalar<index>) align(64)>>
  "test.use"(%g0) : (!kgen.pointer<scalar<index>>) -> ()
  hlcf.return
}

// CHECK-LABEL: @unaligned_struct
// CHECK: pop.stack_allocation 1 x scalar<index>{{$}}
// CHECK-NEXT: pop.stack_allocation 1 x scalar<index>{{$}}
kgen.func @unaligned_struct() {
  %a = pop.stack_allocation 1 x !kgen.struct<(scalar<index>, scalar<index>)>
  %g0 = kgen.struct.gep %a[0] : <struct<(scalar<index>, scalar<index>)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(scalar<index>, scalar<index>)>>
  %l0 = pop.load %g0 : !kgen.pointer<scalar<index>>
  %l1 = pop.load %g1 : !kgen.pointer<scalar<index>>
  hlcf.return
}

}

// -----

// Without a target, the field offsets are not known, so every field keeps the
// full alignment of the struct.

// CHECK-LABEL: @aligned_struct_no_target
// CHECK: pop.stack_allocation 1 x scalar<index> align 64
// CHECK-NEXT: pop.stack_allocation 1 x scalar<index> align 64
kgen.func @aligned_struct_no_target() {
  %a = pop.stack_allocation 1 x !kgen.struct<(scalar<index>, scalar<index>) align(64)>
  %g0 = kgen.struct.gep %a[0] : <struct<(scalar<index>, scalar<index>) align(64)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(scalar<index>, scalar<index>) align(64)>>
  %l0 = pop.load %g0 : !kgen.pointer<scalar<index>>
  %l1 = pop.load %g1 : !kgen.pointer<scalar<index>>
  hlcf.return
}

// -----

// A parametric allocation alignment cannot be reduced per offset, so SROA does
// not split a struct that has an `align` larger than 1.

// CHECK-LABEL: @parametric_align_aligned_struct
// CHECK: pop.stack_allocation 1 x struct<(scalar<index>, scalar<index>) align(64)> align a
// CHECK-NOT: pop.stack_allocation
kgen.generator @parametric_align_aligned_struct<a>() {
  %a = pop.stack_allocation 1 x !kgen.struct<(scalar<index>, scalar<index>) align(64)> align a
  %g0 = kgen.struct.gep %a[0] : <struct<(scalar<index>, scalar<index>) align(64)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(scalar<index>, scalar<index>) align(64)>>
  %l0 = pop.load %g0 : !kgen.pointer<scalar<index>>
  %l1 = pop.load %g1 : !kgen.pointer<scalar<index>>
  hlcf.return
}

// A parametric allocation alignment is no number to give the scalars, and it
// may resolve to more than the struct's own, so the allocation stays whole.
// The array and the stack replacers decline it on the same terms.
// CHECK-LABEL: @parametric_align_unaligned_struct
// CHECK: pop.stack_allocation 1 x struct<(scalar<index>, scalar<index>)> align a
// CHECK-NOT: pop.stack_allocation 1 x scalar
kgen.generator @parametric_align_unaligned_struct<a>() {
  %a = pop.stack_allocation 1 x !kgen.struct<(scalar<index>, scalar<index>)> align a
  %g0 = kgen.struct.gep %a[0] : <struct<(scalar<index>, scalar<index>)>>
  %g1 = kgen.struct.gep %a[1] : <struct<(scalar<index>, scalar<index>)>>
  %l0 = pop.load %g0 : !kgen.pointer<scalar<index>>
  %l1 = pop.load %g1 : !kgen.pointer<scalar<index>>
  hlcf.return
}

// -----

// The array and the stack replacers reduce the alignment by each element's
// offset, and decline a parametric one, as the struct replacer does. The
// reduction needs a data layout, which the module above does not state.

module attributes {M.target_info = #M.target<triple = "x86_64-unknown-linux-gnu", arch = "", features = "", data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width = 128>} {

// CHECK-LABEL: @aligned_array
// CHECK: pop.stack_allocation 1 x scalar<index> align 64
// CHECK-NEXT: pop.stack_allocation 1 x scalar<index> align 8
kgen.func @aligned_array() {
  %0 = kgen.param.constant: scalar<index> = <0>
  %1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 1 x !pop.array<2, !kgen.scalar<index>> align 64
  %g0 = pop.array.gep %a[%0] : <array<2, scalar<index>>>
  %g1 = pop.array.gep %a[%1] : <array<2, scalar<index>>>
  %l0 = pop.load %g0 : !kgen.pointer<scalar<index>>
  %l1 = pop.load %g1 : !kgen.pointer<scalar<index>>
  hlcf.return
}

// CHECK-LABEL: @aligned_stack_of_two
// CHECK: pop.stack_allocation 1 x scalar<index> align 64
// CHECK-NEXT: pop.stack_allocation 1 x scalar<index> align 8
kgen.func @aligned_stack_of_two() {
  %0 = kgen.param.constant: scalar<index> = <0>
  %1 = kgen.param.constant: scalar<index> = <1>
  %a = pop.stack_allocation 2 x !kgen.scalar<index> align 64
  %g0 = pop.offset %a[%0] : !kgen.pointer<scalar<index>>
  %g1 = pop.offset %a[%1] : !kgen.pointer<scalar<index>>
  %l0 = pop.load %g0 : !kgen.pointer<scalar<index>>
  %l1 = pop.load %g1 : !kgen.pointer<scalar<index>>
  hlcf.return
}

// CHECK-LABEL: @parametric_align_array
// CHECK: pop.stack_allocation 1 x array<2, scalar<index>> align a
// CHECK-NOT: pop.stack_allocation 1 x scalar
kgen.generator @parametric_align_array<a>() {
  %0 = kgen.param.constant: scalar<index> = <0>
  %1 = kgen.param.constant: scalar<index> = <1>
  %p = pop.stack_allocation 1 x !pop.array<2, !kgen.scalar<index>> align a
  %g0 = pop.array.gep %p[%0] : <array<2, scalar<index>>>
  %g1 = pop.array.gep %p[%1] : <array<2, scalar<index>>>
  %l0 = pop.load %g0 : !kgen.pointer<scalar<index>>
  %l1 = pop.load %g1 : !kgen.pointer<scalar<index>>
  hlcf.return
}

// CHECK-LABEL: @parametric_align_stack_of_two
// CHECK: pop.stack_allocation 2 x scalar<index> align a
// CHECK-NOT: pop.stack_allocation 1 x scalar
kgen.generator @parametric_align_stack_of_two<a>() {
  %0 = kgen.param.constant: scalar<index> = <0>
  %1 = kgen.param.constant: scalar<index> = <1>
  %p = pop.stack_allocation 2 x !kgen.scalar<index> align a
  %g0 = pop.offset %p[%0] : !kgen.pointer<scalar<index>>
  %g1 = pop.offset %p[%1] : !kgen.pointer<scalar<index>>
  %l0 = pop.load %g0 : !kgen.pointer<scalar<index>>
  %l1 = pop.load %g1 : !kgen.pointer<scalar<index>>
  hlcf.return
}

}
