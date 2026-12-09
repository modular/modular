// RUN: kgen-opt %s -split-input-file -pass-pipeline='builtin.module(lower-kgen-to-llvm,llvm.func(lower-pop-to-llvm,canonicalize))' | FileCheck %s

module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="generic", features="", data_layout="e-m:e-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {

// Large Optional payloads use i64 elements on 64-bit targets to reduce
// potential bytewise scalarization (#7391).
// CHECK-LABEL: @large_union
// CHECK-SAME: !llvm.struct<(array<128 x i64>)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(array<128 x i64>)>
kgen.func @large_union(%arg: !pop.union<i64, array<1024, i8>>) -> !pop.union<i64, array<1024, i8>> {
  hlcf.return %arg : !pop.union<i64, array<1024, i8>>
}

// Integer storage must not increase the union's alignment.
// CHECK-LABEL: @unaligned_tail
// CHECK-SAME: !llvm.struct<(array<3 x i32>)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(array<3 x i32>)>
kgen.func @unaligned_tail(%arg: !pop.union<i32, array<12, i8>>) -> !pop.union<i32, array<12, i8>> {
  hlcf.return %arg : !pop.union<i32, array<12, i8>>
}

// The pair keeps its second i32 value, as in clang's
// `union { char c; struct { int a, b; } s; }`.
// CHECK-LABEL: @byte_or_pair
// CHECK-SAME: !llvm.struct<(i32, i32)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(i32, i32)>
kgen.func @byte_or_pair(%arg: !pop.union<i8, struct<(i32, i32)>>) -> !pop.union<i8, struct<(i32, i32)>> {
  hlcf.return %arg : !pop.union<i8, struct<(i32, i32)>>
}

// CHECK-LABEL: @empty_or_pair
// CHECK-SAME: !llvm.struct<(i32, i32)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(i32, i32)>
kgen.func @empty_or_pair(%arg: !pop.union<struct<()>, struct<(i32, i32)>>) -> !pop.union<struct<()>, struct<(i32, i32)>> {
  hlcf.return %arg : !pop.union<struct<()>, struct<(i32, i32)>>
}

// An untagged union, such as an enum payload, gets the same storage (MOCO-5536).
// CHECK-LABEL: @untagged_empty_or_pair
// CHECK-SAME: !llvm.struct<(i32, i32)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(i32, i32)>
kgen.func @untagged_empty_or_pair(%arg: !kgen.untagged_union<struct<()>, struct<(i32, i32)>>) -> !kgen.untagged_union<struct<()>, struct<(i32, i32)>> {
  hlcf.return %arg : !kgen.untagged_union<struct<()>, struct<(i32, i32)>>
}

// Each field of the only non-empty member keeps its type and offset. An
// integer fills the padding (MOCO-5537).
// CHECK-LABEL: @empty_or_int_double
// CHECK-SAME: !llvm.struct<(i32, i32, f64)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(i32, i32, f64)>
kgen.func @empty_or_int_double(%arg: !pop.union<struct<()>, struct<(i32, f64)>>) -> !pop.union<struct<()>, struct<(i32, f64)>> {
  hlcf.return %arg : !pop.union<struct<()>, struct<(i32, f64)>>
}

// The f64 of the first member covers the i32 and the padding of the second
// member, so an integer holds these bytes. The f64 at offset 8 keeps its type.
// CHECK-LABEL: @double_or_int_double
// CHECK-SAME: !llvm.struct<(i64, f64)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(i64, f64)>
kgen.func @double_or_int_double(%arg: !pop.union<f64, struct<(i32, f64)>>) -> !pop.union<f64, struct<(i32, f64)>> {
  hlcf.return %arg : !pop.union<f64, struct<(i32, f64)>>
}

// Members with different types at the same offset share an integer.
// CHECK-LABEL: @int_or_double
// CHECK-SAME: !llvm.struct<(i64)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(i64)>
kgen.func @int_or_double(%arg: !pop.union<i64, f64>) -> !pop.union<i64, f64> {
  hlcf.return %arg : !pop.union<i64, f64>
}

// CHECK-LABEL: @ints_or_floats
// CHECK-SAME: !llvm.struct<(array<2 x i32>)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(array<2 x i32>)>
kgen.func @ints_or_floats(%arg: !pop.union<struct<(i32, i32)>, struct<(f32, f32)>>) -> !pop.union<struct<(i32, i32)>, struct<(f32, f32)>> {
  hlcf.return %arg : !pop.union<struct<(i32, i32)>, struct<(f32, f32)>>
}

// Members with the same type at the same offset share a field of that type.
// CHECK-LABEL: @shared_double
// CHECK-SAME: !llvm.struct<(f64, i64)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(f64, i64)>
kgen.func @shared_double(%arg: !pop.union<f64, struct<(f64, i64)>>) -> !pop.union<f64, struct<(f64, i64)>> {
  hlcf.return %arg : !pop.union<f64, struct<(f64, i64)>>
}

// An integer of the union's alignment holds a vector.
// CHECK-LABEL: @empty_or_vector
// CHECK-SAME: !llvm.struct<(i128)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(i128)>
kgen.func @empty_or_vector(%arg: !pop.union<struct<()>, simd<4, f32>>) -> !pop.union<struct<()>, simd<4, f32>> {
  hlcf.return %arg : !pop.union<struct<()>, simd<4, f32>>
}

// Different vectors share an integer of the union's alignment.
// CHECK-LABEL: @float_or_int_vector
// CHECK-SAME: !llvm.struct<(i128)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(i128)>
kgen.func @float_or_int_vector(%arg: !pop.union<simd<4, f32>, simd<4, si32>>) -> !pop.union<simd<4, f32>, simd<4, si32>> {
  hlcf.return %arg : !pop.union<simd<4, f32>, simd<4, si32>>
}

// CHECK-LABEL: @byte_aligned_union
// CHECK-SAME: !llvm.struct<(array<16 x i8>)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(array<16 x i8>)>
kgen.func @byte_aligned_union(%arg: !pop.union<i8, array<16, i8>>) -> !pop.union<i8, array<16, i8>> {
  hlcf.return %arg : !pop.union<i8, array<16, i8>>
}

}

// -----

module attributes {M.target_info = #M.target<triple="i386-unknown-linux-gnu", arch="generic", features="", data_layout="e-m:e-p:32:32-i64:32-i128:128-n32-S128", simd_bit_width=128>} {

// Integer storage is no wider than a pointer on a 32-bit target.
// CHECK-LABEL: @i386_i32_tail
// CHECK-SAME: !llvm.struct<(array<3 x i32>)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(array<3 x i32>)>
kgen.func @i386_i32_tail(%arg: !pop.union<i64, array<12, i8>>) -> !pop.union<i64, array<12, i8>> {
  hlcf.return %arg : !pop.union<i64, array<12, i8>>
}

}

// -----

module attributes {M.target_info = #M.target<triple="riscv32-unknown-linux-gnu", arch="generic-rv32", features="", data_layout="e-m:e-p:32:32-i64:64-n32-S128", simd_bit_width=128>} {

// Large unions use i32 storage on RV32 without introducing i64 elements.
// CHECK-LABEL: @rv32_large_union
// CHECK-SAME: !llvm.struct<(array<256 x i32>)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(array<256 x i32>)>
kgen.func @rv32_large_union(%arg: !pop.union<i32, array<1024, i8>>) -> !pop.union<i32, array<1024, i8>> {
  hlcf.return %arg : !pop.union<i32, array<1024, i8>>
}

// An i64 gives the union the alignment of f64. The other integers are no
// wider than a pointer.
// CHECK-LABEL: @rv32_aligned_tail
// CHECK-SAME: !llvm.struct<(i64, array<2 x i32>)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(i64, array<2 x i32>)>
kgen.func @rv32_aligned_tail(%arg: !pop.union<f64, array<16, i8>>) -> !pop.union<f64, array<16, i8>> {
  hlcf.return %arg : !pop.union<f64, array<16, i8>>
}

// Integer storage must not increase alignment on 32-bit targets either.
// CHECK-LABEL: @rv32_byte_aligned_union
// CHECK-SAME: !llvm.struct<(array<16 x i8>)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(array<16 x i8>)>
kgen.func @rv32_byte_aligned_union(%arg: !pop.union<i8, array<16, i8>>) -> !pop.union<i8, array<16, i8>> {
  hlcf.return %arg : !pop.union<i8, array<16, i8>>
}

}

// -----

module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="generic", features="", data_layout="e-m:e-i64:32-i128:128-n32:64-S128", simd_bit_width=128>} {

// Bytes shorter than an i64 use a narrower integer.
// CHECK-LABEL: @partial_i64_tail
// CHECK-SAME: !llvm.struct<(i64, i32)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(i64, i32)>
kgen.func @partial_i64_tail(%arg: !pop.union<i64, array<12, i8>>) -> !pop.union<i64, array<12, i8>> {
  hlcf.return %arg : !pop.union<i64, array<12, i8>>
}

// The integers after the shared f32 mix widths: the widest one that fits comes
// first.
// CHECK-LABEL: @mixed_tail
// CHECK-SAME: !llvm.struct<(f32, i64, i32)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(f32, i64, i32)>
kgen.func @mixed_tail(%arg: !pop.union<struct<(f32, array<12, i8>)>, struct<(f32, f32, f32, f32)>>) -> !pop.union<struct<(f32, array<12, i8>)>, struct<(f32, f32, f32, f32)>> {
  hlcf.return %arg : !pop.union<struct<(f32, array<12, i8>)>, struct<(f32, f32, f32, f32)>>
}

}

// -----

module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="generic", features="", data_layout="e-m:e-i64:128-i128:128-n32:64-S128", simd_bit_width=128>} {

// An i64 whose allocation includes padding cannot represent every payload byte,
// so narrower integers fill the tail.
// CHECK-LABEL: @padded_i64_type
// CHECK-SAME: !llvm.struct<(i128, array<4 x i32>)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(i128, array<4 x i32>)>
kgen.func @padded_i64_type(%arg: !pop.union<i128, array<32, i8>>) -> !pop.union<i128, array<32, i8>> {
  hlcf.return %arg : !pop.union<i128, array<32, i8>>
}

}

// -----

// No integer has the 16-byte alignment of f80 (MOCO-4441).
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-i64:64-i128:64-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {

// An f80 writes 10 of its 16 bytes, so it cannot hold the bytes of the other
// member. Integers hold all the bytes, so the struct is less aligned than the
// union (MOCO-5651).
// CHECK-LABEL: @f80_or_pair
// CHECK-SAME: !llvm.struct<(array<2 x i64>)>
// CHECK: llvm.return %{{.*}} : !llvm.struct<(array<2 x i64>)>
kgen.func @f80_or_pair(%arg: !pop.union<f80, struct<(i64, i64)>>) -> !pop.union<f80, struct<(i64, i64)>> {
  hlcf.return %arg : !pop.union<f80, struct<(i64, i64)>>
}

// Each i64 of the constant goes into its own i64 field.
// CHECK-LABEL: @f80_or_pair_constant
// CHECK-DAG:  llvm.mlir.constant(1 : i64) : i64
// CHECK-DAG:  llvm.mlir.constant(-1 : i64) : i64
// CHECK:      %[[OR0:.*]] = llvm.or %{{.*}}, %{{.*}} : i64
// CHECK:      %[[OR1:.*]] = llvm.or %{{.*}}, %{{.*}} : i64
// CHECK:      %[[A0:.*]] = llvm.insertvalue %[[OR0]], %{{.*}}[0] : !llvm.array<2 x i64>
// CHECK-NEXT: %[[A1:.*]] = llvm.insertvalue %[[OR1]], %[[A0]][1] : !llvm.array<2 x i64>
// CHECK-NEXT: %[[RES:.*]] = llvm.insertvalue %[[A1]], %{{.*}}[0] : !llvm.struct<(array<2 x i64>)>
// CHECK-NEXT: llvm.return %[[RES]] : !llvm.struct<(array<2 x i64>)>
kgen.func @f80_or_pair_constant() -> !pop.union<f80, struct<(i64, i64)>> {
  %0 = kgen.param.constant: union<f80, struct<(i64, i64)>> = <{:struct<(i64, i64)> { 1, -1 }}>
  hlcf.return %0 : !pop.union<f80, struct<(i64, i64)>>
}

}
