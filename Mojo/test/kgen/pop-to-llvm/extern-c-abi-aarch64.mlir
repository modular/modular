// RUN: kgen-opt -lower-kgen-to-llvm -lower-global-pop-to-llvm -split-input-file %s | FileCheck %s

// C ABI lowering of pop.external_call on ARM64 (AAPCS64 and Apple arm64).
//
// The classifier reads the KGEN types of the operands, so -lower-kgen-to-llvm
// runs before -lower-global-pop-to-llvm.

module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_1byte_int_struct
kgen.func @arg_1byte_int_struct(%arg0: !kgen.struct<(scalar<si8>)>) {
  // CHECK: llvm.call @c_a1(%{{.*}}) : (i8) -> ()
  pop.external_call @c_a1(%arg0) : (!kgen.struct<(scalar<si8>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_a1(i8)
}

// -----

module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_2byte_int_struct
kgen.func @arg_2byte_int_struct(%arg0: !kgen.struct<(scalar<si8>, scalar<si8>)>) {
  // CHECK: llvm.call @c_a2(%{{.*}}) : (i16) -> ()
  pop.external_call @c_a2(%arg0) : (!kgen.struct<(scalar<si8>, scalar<si8>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_a2(i16)
}

// -----

// A 3-byte struct rounds up to i32.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_3byte_int_struct
kgen.func @arg_3byte_int_struct(%arg0: !kgen.struct<(scalar<si8>, scalar<si8>, scalar<si8>)>) {
  // CHECK: llvm.call @c_a3(%{{.*}}) : (i32) -> ()
  pop.external_call @c_a3(%arg0) : (!kgen.struct<(scalar<si8>, scalar<si8>, scalar<si8>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_a3(i32)
}

// -----

module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_8byte_int_struct
kgen.func @arg_8byte_int_struct(%arg0: !kgen.struct<(scalar<si32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_a4(%{{.*}}) : (i64) -> ()
  pop.external_call @c_a4(%arg0) : (!kgen.struct<(scalar<si32>, scalar<si32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_a4(i64)
}

// -----

// A struct of 1-4 members of the same float type, with no padding, is an HFA
// and uses SIMD registers (V0-V3). The lowering coerces an HFA to an array of
// its base type, as clang does, because the backend keeps only an array
// argument in consecutive registers.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_hfa_2xf32
kgen.func @arg_hfa_2xf32(%arg0: !kgen.struct<(scalar<f32>, scalar<f32>)>) {
  // CHECK: llvm.call @c_f1(%{{.*}}) : (!llvm.array<2 x f32>) -> ()
  pop.external_call @c_f1(%arg0) : (!kgen.struct<(scalar<f32>, scalar<f32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_f1(!llvm.array<2 x f32>)
}

// -----

// 4 is the maximum member count for an HFA.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_hfa_4xf32
kgen.func @arg_hfa_4xf32(%arg0: !kgen.struct<(scalar<f32>, scalar<f32>, scalar<f32>, scalar<f32>)>) {
  // CHECK: llvm.call @c_f2(%{{.*}}) : (!llvm.array<4 x f32>) -> ()
  pop.external_call @c_f2(%arg0) : (!kgen.struct<(scalar<f32>, scalar<f32>, scalar<f32>, scalar<f32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_f2(!llvm.array<4 x f32>)
}

// -----

module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_hfa_2xf64
kgen.func @arg_hfa_2xf64(%arg0: !kgen.struct<(scalar<f64>, scalar<f64>)>) {
  // CHECK: llvm.call @c_f3(%{{.*}}) : (!llvm.array<2 x f64>) -> ()
  pop.external_call @c_f3(%arg0) : (!kgen.struct<(scalar<f64>, scalar<f64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_f3(!llvm.array<2 x f64>)
}

// -----

// Five members exceed the HFA limit, so the 20-byte struct is classified by
// size and goes indirect.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_not_hfa_5xf32
kgen.func @arg_not_hfa_5xf32(%arg0: !kgen.struct<(scalar<f32>, scalar<f32>, scalar<f32>, scalar<f32>, scalar<f32>)>) {
  // CHECK: llvm.call @c_f4(%{{.*}}) : (!llvm.ptr) -> ()
  pop.external_call @c_f4(%arg0) : (!kgen.struct<(scalar<f32>, scalar<f32>, scalar<f32>, scalar<f32>, scalar<f32>)>) -> ()
  hlcf.return
}
}

// -----

// Mixed int and float members are not an HFA, so the struct gets integer
// coercion.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_not_hfa_mixed
kgen.func @arg_not_hfa_mixed(%arg0: !kgen.struct<(scalar<f32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_f5(%{{.*}}) : (i64) -> ()
  // CHECK-NOT: llvm.call @c_f5(%{{.*}}) : (!llvm.struct
  pop.external_call @c_f5(%arg0) : (!kgen.struct<(scalar<f32>, scalar<si32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_f5(i64)
}

// -----

// clang returns an HFA as its struct type, but V0-V3 always hold an HFA
// result, so the registers are the same.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @ret_hfa
kgen.func @ret_hfa() {
  // CHECK: llvm.call @c_f6() : () -> !llvm.array<2 x f32>
  %r = pop.external_call @c_f6() : () -> !kgen.struct<(scalar<f32>, scalar<f32>)>
  hlcf.return
}
// CHECK: llvm.func @c_f6() -> !llvm.array<2 x f32>
}

// -----

// After seven f64 arguments only V7 is free, so all of the HFA goes on the
// stack (AAPCS64 C.3). The backend does this for an array argument; it would
// put the first member of a struct argument in V7.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_hfa_after_7xf64
kgen.func @arg_hfa_after_7xf64(%d: !kgen.scalar<f64>, %s: !kgen.struct<(scalar<f64>, scalar<f64>)>) {
  // CHECK: llvm.call @c_f7(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (f64, f64, f64, f64, f64, f64, f64, !llvm.array<2 x f64>) -> ()
  pop.external_call @c_f7(%d, %d, %d, %d, %d, %d, %d, %s) : (!kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.struct<(scalar<f64>, scalar<f64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_f7(f64, f64, f64, f64, f64, f64, f64, !llvm.array<2 x f64>)
}

// -----

// A 9-16 byte struct that is not an HFA goes in two integer registers: i64
// for the first 8 bytes, iN for the rest.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_int_pair_12
kgen.func @arg_int_pair_12(%arg0: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_b1(%{{.*}}, %{{.*}}) : (i64, i32) -> ()
  pop.external_call @c_b1(%arg0) : (!kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_b1(i64, i32)
}

// -----

module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_int_pair_16
kgen.func @arg_int_pair_16(%arg0: !kgen.struct<(scalar<si64>, scalar<si64>)>) {
  // CHECK: llvm.call @c_b2(%{{.*}}, %{{.*}}) : (i64, i64) -> ()
  pop.external_call @c_b2(%arg0) : (!kgen.struct<(scalar<si64>, scalar<si64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_b2(i64, i64)
}

// -----

// The float members do not matter: unlike x86-64, ARM64 does not classify
// each eightbyte, so a struct that is not an HFA uses integer registers.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_mixed_12_arm64
kgen.func @arg_mixed_12_arm64(%arg0: !kgen.struct<(scalar<f32>, scalar<f32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_b3(%{{.*}}, %{{.*}}) : (i64, i32) -> ()
  // CHECK-NOT: llvm.call @c_b3(%{{.*}}) : (f64
  pop.external_call @c_b3(%arg0) : (!kgen.struct<(scalar<f32>, scalar<f32>, scalar<si32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_b3(i64, i32)
}

// -----

// A struct over 16 bytes is passed by pointer to a caller copy. Unlike
// x86-64, the pointer has no byval.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_large_indirect_no_byval
kgen.func @arg_large_indirect_no_byval(%arg0: !kgen.struct<(scalar<si64>, scalar<si64>, scalar<si64>)>) {
  // CHECK: llvm.call @c_c1(%{{.*}}) : (!llvm.ptr) -> ()
  pop.external_call @c_c1(%arg0) : (!kgen.struct<(scalar<si64>, scalar<si64>, scalar<si64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_c1(!llvm.ptr)
// CHECK-NOT: llvm.byval
}

// -----

module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @ret_small_int_struct
kgen.func @ret_small_int_struct() {
  // CHECK: [[R:%.*]] = llvm.call @c_d1() : () -> i32
  // CHECK: llvm.store [[R]], %{{.*}} : i32, !llvm.ptr
  // CHECK: llvm.load %{{.*}} : !llvm.ptr -> !llvm.struct<(i32)>
  %r = pop.external_call @c_d1() : () -> !kgen.struct<(scalar<si32>)>
  hlcf.return
}
// CHECK: llvm.func @c_d1() -> i32
}

// -----

module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @ret_int_pair
kgen.func @ret_int_pair() {
  // CHECK: [[R:%.*]] = llvm.call @c_d2() : () -> !llvm.struct<(i64, i32)>
  // CHECK: llvm.store [[R]], [[SLOT:%.*]] : !llvm.struct<(i64, i32)>, !llvm.ptr
  // CHECK: llvm.load [[SLOT]] : !llvm.ptr -> !llvm.struct<(i32, i32, i32)>
  %r = pop.external_call @c_d2() : () -> !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>
  hlcf.return
}
// CHECK: llvm.func @c_d2() -> !llvm.struct<(i64, i32)>
}

// -----

// A result over 16 bytes is returned through an sret pointer in X8.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @ret_sret
kgen.func @ret_sret() {
  // CHECK: llvm.call @c_d3(%{{.*}}) : (!llvm.ptr {llvm.sret = !llvm.struct<(i64, i64, i64)>}) -> ()
  // CHECK: llvm.load %{{.*}} : !llvm.ptr -> !llvm.struct<(i64, i64, i64)>
  %r = pop.external_call @c_d3() : () -> !kgen.struct<(scalar<si64>, scalar<si64>, scalar<si64>)>
  hlcf.return
}
// CHECK: llvm.func @c_d3(!llvm.ptr {llvm.sret = !llvm.struct<(i64, i64, i64)>})
}

// -----

// The va_list of Darwin and Linux differ: see AAPCS64 B.4 and clang's
// EmitDarwinVAArg and EmitAAPCSVAArg.
// On Linux, a variadic HFA arg is classified as a fixed one is, so LLVM
// places it in SIMD registers, where va_arg reads it from the VR save area.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_hfa_linux
kgen.func @variadic_hfa_linux(%fixed: !kgen.scalar<si32>, %s: !kgen.struct<(scalar<f32>, scalar<f32>)>) {
  // CHECK: llvm.call @c_g1(%{{.*}}, %{{.*}}) : (i32, !llvm.array<2 x f32>) -> ()
  // CHECK-NOT: llvm.call @c_g1(%{{.*}}, %{{.*}}) : (i32, i64)
  pop.external_call @c_g1(%fixed, %s)
    : (!kgen.scalar<si32>, !kgen.struct<(scalar<f32>, scalar<f32>)>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_g1(i32, ...)
}

// -----

// On Linux, a variadic f32 arg is promoted to f64, and a variadic si8 to
// i32. AAPCS64 does not extend a fixed narrow integer, but C promotes a
// variadic one. A fixed f32 arg is not promoted. A variadic f16 is not
// promoted, as clang does not promote _Float16.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_float_linux
kgen.func @variadic_float_linux(%fixed: !kgen.scalar<f32>, %f: !kgen.scalar<f32>, %h: !kgen.scalar<f16>, %c: !kgen.scalar<si8>) {
  // CHECK-DAG: [[EXT:%.*]] = llvm.fpext %{{.*}} : f32 to f64
  // CHECK-DAG: [[C:%.*]] = llvm.sext %{{.*}} : i8 to i32
  // CHECK: llvm.call @c_g2(%{{[^,]*}}, [[EXT]], %{{[^,]*}}, [[C]]) vararg(!llvm.func<void (f32, ...)>) : (f32, f64, f16, i32) -> ()
  pop.external_call @c_g2(%fixed, %f, %h, %c)
    : (!kgen.scalar<f32>, !kgen.scalar<f32>, !kgen.scalar<f16>, !kgen.scalar<si8>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_g2(f32, ...)
}

// -----

// On Darwin, a variadic HFA arg is an array of its float type, as clang
// emits. The arg goes on the stack, where va_arg reads it.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_hfa_darwin
kgen.func @variadic_hfa_darwin(%fixed: !kgen.scalar<si32>, %s: !kgen.struct<(scalar<f32>, scalar<f32>)>) {
  // CHECK: llvm.call @c_g3(%{{.*}}, %{{.*}}) : (i32, !llvm.array<2 x f32>) -> ()
  pop.external_call @c_g3(%fixed, %s)
    : (!kgen.scalar<si32>, !kgen.struct<(scalar<f32>, scalar<f32>)>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_g3(i32, ...)
}

// -----

// On Darwin, a variadic f32 arg is promoted to f64, and a variadic ui8 to i32
// with no extension attribute. The backend passes them on the stack, where
// va_arg reads them. A variadic f16 is not promoted and not bitcast.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_float_darwin
kgen.func @variadic_float_darwin(%fixed: !kgen.scalar<si32>, %f: !kgen.scalar<f32>, %h: !kgen.scalar<f16>, %u: !kgen.scalar<ui8>) {
  // CHECK-NOT: llvm.bitcast
  // CHECK-DAG: [[EXT:%.*]] = llvm.fpext %{{.*}} : f32 to f64
  // CHECK-DAG: [[U:%.*]] = llvm.zext %{{.*}} : i8 to i32
  // CHECK: llvm.call @c_g4(%{{[^,]*}}, [[EXT]], %{{[^,]*}}, [[U]]) vararg(!llvm.func<void (i32, ...)>) : (i32, f64, f16, i32) -> ()
  pop.external_call @c_g4(%fixed, %f, %h, %u)
    : (!kgen.scalar<si32>, !kgen.scalar<f32>, !kgen.scalar<f16>, !kgen.scalar<ui8>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_g4(i32, ...)
}

// -----

// Apple's arm64 ABI passes variadic arguments on the stack, so a 9-16 byte
// composite takes clang's single-integer form even though X1-X7 are free.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_pair_early_darwin
kgen.func @variadic_pair_early_darwin(%fixed: !kgen.scalar<si32>, %s: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_g5(%{{.*}}, %{{.*}}) : (i32, !llvm.array<2 x i64>) -> ()
  pop.external_call @c_g5(%fixed, %s)
    : (!kgen.scalar<si32>, !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_g5(i32, ...)
}

// -----

// After seven fixed args, the composite has the same form.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_pair_late_darwin
kgen.func @variadic_pair_late_darwin(%a: !kgen.scalar<si64>, %b: !kgen.scalar<si64>, %c: !kgen.scalar<si64>, %d: !kgen.scalar<si64>, %e: !kgen.scalar<si64>, %f: !kgen.scalar<si64>, %g: !kgen.scalar<si64>, %s: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_g6(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (i64, i64, i64, i64, i64, i64, i64, !llvm.array<2 x i64>) -> ()
  pop.external_call @c_g6(%a, %b, %c, %d, %e, %f, %g, %s)
    : (!kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> () <numFixedArgs = 7 : index>
  hlcf.return
}
// CHECK: llvm.func @c_g6(i64, i64, i64, i64, i64, i64, i64, ...)
}

// -----

// On Darwin, a 16-byte-aligned variadic composite becomes i128, so it keeps
// its 16-byte stack-slot alignment.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_align16_darwin
kgen.func @variadic_align16_darwin(%fixed: !kgen.scalar<si32>, %s: !kgen.struct<(scalar<si128>)>) {
  // CHECK: llvm.call @c_g7(%{{.*}}, %{{.*}}) : (i32, i128) -> ()
  pop.external_call @c_g7(%fixed, %s)
    : (!kgen.scalar<si32>, !kgen.struct<(scalar<si128>)>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_g7(i32, ...)
}

// -----

// Linux AAPCS64 passes variadic arguments in X0-X7 like fixed arguments, so
// the composite stays a two-register pair.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_pair_linux
kgen.func @variadic_pair_linux(%fixed: !kgen.scalar<si32>, %s: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_g8(%{{.*}}, %{{.*}}, %{{.*}}) : (i32, i64, i32) -> ()
  pop.external_call @c_g8(%fixed, %s)
    : (!kgen.scalar<si32>, !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_g8(i32, ...)
}

// -----

// On Darwin, a variadic HFA over 16 bytes stays an array, which keeps all of
// the aggregate in the stack slots, where va_arg reads it. Only a struct that
// is not an HFA goes by pointer above 16 bytes.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_hfa_large_darwin
kgen.func @variadic_hfa_large_darwin(%fixed: !kgen.scalar<si32>, %s: !kgen.struct<(scalar<f64>, scalar<f64>, scalar<f64>)>) {
  // CHECK: llvm.call @c_g9(%{{.*}}, %{{.*}}) : (i32, !llvm.array<3 x f64>) -> ()
  pop.external_call @c_g9(%fixed, %s)
    : (!kgen.scalar<si32>, !kgen.struct<(scalar<f64>, scalar<f64>, scalar<f64>)>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_g9(i32, ...)
}

// -----

// On Darwin, a 16-byte-aligned variadic HFA is an i128, which starts at a
// 16-byte boundary as va_arg requires. An array starts at an 8-byte slot.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_hfa_align16_darwin
kgen.func @variadic_hfa_align16_darwin(%fixed: !kgen.scalar<si32>, %s: !kgen.struct<(scalar<f64>, scalar<f64>) align(16)>) {
  // CHECK: llvm.call @c_g10(%{{.*}}, %{{.*}}) : (i32, i128) -> ()
  pop.external_call @c_g10(%fixed, %s)
    : (!kgen.scalar<si32>, !kgen.struct<(scalar<f64>, scalar<f64>) align(16)>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_g10(i32, ...)
}

// -----

// On Darwin, a 16-byte-aligned variadic HVA over 16 bytes is one i128 for
// each 16 bytes, so it starts at a 16-byte boundary and stays contiguous.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_hva_large_darwin
kgen.func @variadic_hva_large_darwin(%fixed: !kgen.scalar<si32>, %s: !kgen.struct<(simd<4, f32>, simd<4, f32>)>) {
  // CHECK: llvm.call @c_g11(%{{.*}}, %{{.*}}) : (i32, !llvm.struct<(i128, i128)>) -> ()
  pop.external_call @c_g11(%fixed, %s)
    : (!kgen.scalar<si32>, !kgen.struct<(simd<4, f32>, simd<4, f32>)>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_g11(i32, ...)
}

// -----

// Apple's arm64 ABI requires the caller to extend a narrow integer
// (MOCO-5051). The sign comes from the POP dtype. The arguments and the result
// are marked.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_narrow_ints_darwin
kgen.func @arg_narrow_ints_darwin(%u8: !kgen.scalar<ui8>, %s16: !kgen.scalar<si16>, %bool: !kgen.scalar<bool>, %s32: !kgen.scalar<si32>) {
  // CHECK: llvm.call @c_i1(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (i8 {llvm.zeroext}, i16 {llvm.signext}, i1 {llvm.zeroext}, i32) -> (i8 {llvm.signext})
  %r = pop.external_call @c_i1(%u8, %s16, %bool, %s32) : (!kgen.scalar<ui8>, !kgen.scalar<si16>, !kgen.scalar<bool>, !kgen.scalar<si32>) -> !kgen.scalar<si8>
  hlcf.return
}
// CHECK: llvm.func @c_i1(i8 {llvm.zeroext}, i16 {llvm.signext}, i1 {llvm.zeroext}, i32) -> (i8 {llvm.signext})
}

// -----

// AAPCS64 on Linux does not extend, and clang emits no extension.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_narrow_ints_linux
kgen.func @arg_narrow_ints_linux(%u8: !kgen.scalar<ui8>, %s16: !kgen.scalar<si16>) {
  // CHECK: llvm.call @c_i2(%{{.*}}, %{{.*}}) : (i8, i16) -> i8
  %r = pop.external_call @c_i2(%u8, %s16) : (!kgen.scalar<ui8>, !kgen.scalar<si16>) -> !kgen.scalar<si8>
  hlcf.return
}
// CHECK: llvm.func @c_i2(i8, i16) -> i8
}

// -----

// clang coerces a struct of one narrow integer to i64 and does not extend it,
// so the coerced integers get no mark, whatever the sign of the field.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_single_field_structs_darwin
kgen.func @arg_single_field_structs_darwin(%s8: !kgen.struct<(scalar<si8>)>, %u16: !kgen.struct<(scalar<ui16>)>, %bool: !kgen.struct<(scalar<bool>)>) {
  // CHECK: llvm.call @c_i3(%{{.*}}, %{{.*}}, %{{.*}}) : (i64, i64, i64) -> i8
  %r = pop.external_call @c_i3(%s8, %u16, %bool) : (!kgen.struct<(scalar<si8>)>, !kgen.struct<(scalar<ui16>)>, !kgen.struct<(scalar<bool>)>) -> !kgen.struct<(scalar<si8>)>
  hlcf.return
}
// CHECK: llvm.func @c_i3(i64, i64, i64) -> i8
}

// -----

// AAPCS64 passes a composite that does not fit in the remaining argument
// registers entirely in memory, never split across a register and the stack.
// Seven i64 args consume X0-X6 and only X7 remains, so the 12-byte struct goes
// to memory as [2 x i64] by value.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_rollback_after_seven
kgen.func @arg_rollback_after_seven(%a: !kgen.scalar<si64>, %b: !kgen.scalar<si64>, %c: !kgen.scalar<si64>, %d: !kgen.scalar<si64>, %e: !kgen.scalar<si64>, %f: !kgen.scalar<si64>, %g: !kgen.scalar<si64>, %s: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_ar1(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (i64, i64, i64, i64, i64, i64, i64, !llvm.array<2 x i64>) -> ()
  pop.external_call @c_ar1(%a, %b, %c, %d, %e, %f, %g, %s) : (!kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_ar1(i64, i64, i64, i64, i64, i64, i64, !llvm.array<2 x i64>)
}

// -----

// Six i64 args leave two registers, so the same struct fits.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_no_rollback_after_six
kgen.func @arg_no_rollback_after_six(%a: !kgen.scalar<si64>, %b: !kgen.scalar<si64>, %c: !kgen.scalar<si64>, %d: !kgen.scalar<si64>, %e: !kgen.scalar<si64>, %f: !kgen.scalar<si64>, %s: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_ar2(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (i64, i64, i64, i64, i64, i64, i64, i32) -> ()
  pop.external_call @c_ar2(%a, %b, %c, %d, %e, %f, %s) : (!kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_ar2(i64, i64, i64, i64, i64, i64, i64, i32)
}

// -----

// The sret pointer goes in X8 and uses none of X0-X7, so seven i64 args still
// leave only X7 and the struct goes to memory.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_sret_rollback
kgen.func @arg_sret_rollback(%a: !kgen.scalar<si64>, %b: !kgen.scalar<si64>, %c: !kgen.scalar<si64>, %d: !kgen.scalar<si64>, %e: !kgen.scalar<si64>, %f: !kgen.scalar<si64>, %g: !kgen.scalar<si64>, %s: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  %r = pop.external_call @c_ar3(%a, %b, %c, %d, %e, %f, %g, %s) : (!kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> !kgen.struct<(scalar<si64>, scalar<si64>, scalar<si64>)>
  hlcf.return
}
// CHECK: llvm.func @c_ar3(!llvm.ptr {llvm.sret = !llvm.struct<(i64, i64, i64)>}, i64, i64, i64, i64, i64, i64, i64, !llvm.array<2 x i64>)
}

// -----

// sret plus six i64 args leave two registers, so the struct still fits. On
// x86-64 the same shape rolls back because sret takes one of the six integer
// registers.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_sret_no_rollback
kgen.func @arg_sret_no_rollback(%a: !kgen.scalar<si64>, %b: !kgen.scalar<si64>, %c: !kgen.scalar<si64>, %d: !kgen.scalar<si64>, %e: !kgen.scalar<si64>, %f: !kgen.scalar<si64>, %s: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  %r = pop.external_call @c_ar4(%a, %b, %c, %d, %e, %f, %s) : (!kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> !kgen.struct<(scalar<si64>, scalar<si64>, scalar<si64>)>
  hlcf.return
}
// CHECK: llvm.func @c_ar4(!llvm.ptr {llvm.sret = !llvm.struct<(i64, i64, i64)>}, i64, i64, i64, i64, i64, i64, i64, i32)
}

// -----

// The rolled-back struct exhausts the register search, so a later
// argument goes to the stack too (clang does the same). The trailing i64
// stays a direct parameter after the [2 x i64] aggregate.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_after_rollback
kgen.func @arg_after_rollback(%a: !kgen.scalar<si64>, %b: !kgen.scalar<si64>, %c: !kgen.scalar<si64>, %d: !kgen.scalar<si64>, %e: !kgen.scalar<si64>, %f: !kgen.scalar<si64>, %g: !kgen.scalar<si64>, %s: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>, %t: !kgen.scalar<si64>) {
  // CHECK: llvm.call @c_ar5(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (i64, i64, i64, i64, i64, i64, i64, !llvm.array<2 x i64>, i64) -> ()
  pop.external_call @c_ar5(%a, %b, %c, %d, %e, %f, %g, %s, %t) : (!kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>, !kgen.scalar<si64>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_ar5(i64, i64, i64, i64, i64, i64, i64, !llvm.array<2 x i64>, i64)
}

// -----

// A 16-byte-aligned composite rolls back to i128, not [2 x i64], keeping
// its 16-byte stack-slot alignment (clang's rule for aligned aggregates).
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_align16_rollback
kgen.func @arg_align16_rollback(%a: !kgen.scalar<si64>, %b: !kgen.scalar<si64>, %c: !kgen.scalar<si64>, %d: !kgen.scalar<si64>, %e: !kgen.scalar<si64>, %f: !kgen.scalar<si64>, %g: !kgen.scalar<si64>, %s: !kgen.struct<(scalar<si128>)>) {
  // CHECK: llvm.call @c_ar6(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (i64, i64, i64, i64, i64, i64, i64, i128) -> ()
  pop.external_call @c_ar6(%a, %b, %c, %d, %e, %f, %g, %s) : (!kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.struct<(scalar<si128>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_ar6(i64, i64, i64, i64, i64, i64, i64, i128)
}

// -----

// A 16-byte-aligned composite that fits in registers is an i128 too, so
// the backend starts it at an even register (X2), as clang does.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_align16_in_registers
kgen.func @arg_align16_in_registers(%a: !kgen.scalar<si64>, %s: !kgen.struct<(scalar<si128>)>) {
  // CHECK: llvm.call @c_ar7(%{{.*}}, %{{.*}}) : (i64, i128) -> ()
  pop.external_call @c_ar7(%a, %s) : (!kgen.scalar<si64>, !kgen.struct<(scalar<si128>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_ar7(i64, i128)
}

// -----

// The i128 skips X1, so three more i64 leave only X7 and the 12-byte struct
// rolls back to memory.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_align16_skip_then_rollback
kgen.func @arg_align16_skip_then_rollback(%a: !kgen.scalar<si64>, %w: !kgen.struct<(scalar<si128>)>, %b: !kgen.scalar<si64>, %c: !kgen.scalar<si64>, %d: !kgen.scalar<si64>, %s: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_ar8(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (i64, i128, i64, i64, i64, !llvm.array<2 x i64>) -> ()
  pop.external_call @c_ar8(%a, %w, %b, %c, %d, %s) : (!kgen.scalar<si64>, !kgen.struct<(scalar<si128>)>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_ar8(i64, i128, i64, i64, i64, !llvm.array<2 x i64>)
}

// -----

// Apple's arm64 ABI does not skip X1, so the 12-byte struct still fits in X6
// and X7.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_align16_no_skip_darwin
kgen.func @arg_align16_no_skip_darwin(%a: !kgen.scalar<si64>, %w: !kgen.struct<(scalar<si128>)>, %b: !kgen.scalar<si64>, %c: !kgen.scalar<si64>, %d: !kgen.scalar<si64>, %s: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_ar9(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (i64, i128, i64, i64, i64, i64, i32) -> ()
  pop.external_call @c_ar9(%a, %w, %b, %c, %d, %s) : (!kgen.scalar<si64>, !kgen.struct<(scalar<si128>)>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_ar9(i64, i128, i64, i64, i64, i64, i32)
}

// -----

// An `@align(16)` struct of two si64 has 16-byte alignment, but its
// fields have only 8-byte alignment. Apple's arm64 ABI uses the alignment of
// the type, so the struct rolls back to i128 and keeps its 16-byte stack slot.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_decorated_align16_rollback_darwin
kgen.func @arg_decorated_align16_rollback_darwin(%a: !kgen.scalar<si64>, %b: !kgen.scalar<si64>, %c: !kgen.scalar<si64>, %d: !kgen.scalar<si64>, %e: !kgen.scalar<si64>, %f: !kgen.scalar<si64>, %g: !kgen.scalar<si64>, %s: !kgen.struct<(scalar<si64>, scalar<si64>) align(16)>) {
  // CHECK: llvm.call @c_ar10(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (i64, i64, i64, i64, i64, i64, i64, i128) -> ()
  pop.external_call @c_ar10(%a, %b, %c, %d, %e, %f, %g, %s) : (!kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.struct<(scalar<si64>, scalar<si64>) align(16)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_ar10(i64, i64, i64, i64, i64, i64, i64, i128)
}

// -----

// On Linux, AAPCS64 uses the natural alignment, which does not include
// `@align`, so the struct rolls back to [2 x i64].
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_decorated_align16_rollback_linux
kgen.func @arg_decorated_align16_rollback_linux(%a: !kgen.scalar<si64>, %b: !kgen.scalar<si64>, %c: !kgen.scalar<si64>, %d: !kgen.scalar<si64>, %e: !kgen.scalar<si64>, %f: !kgen.scalar<si64>, %g: !kgen.scalar<si64>, %s: !kgen.struct<(scalar<si64>, scalar<si64>) align(16)>) {
  // CHECK: llvm.call @c_ar11(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (i64, i64, i64, i64, i64, i64, i64, !llvm.array<2 x i64>) -> ()
  pop.external_call @c_ar11(%a, %b, %c, %d, %e, %f, %g, %s) : (!kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.struct<(scalar<si64>, scalar<si64>) align(16)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_ar11(i64, i64, i64, i64, i64, i64, i64, !llvm.array<2 x i64>)
}

// -----

// As in clang, C passes no data for a type without size. An argument takes no
// register and no stack slot, and a result is void (MOCO-5490). The i32 after
// the {} stays in W1.
module attributes {M.target_info = #M.target<triple="aarch64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_empty_between
kgen.func @arg_empty_between(%a: !kgen.scalar<si32>, %e: !kgen.struct<()>, %b: !kgen.scalar<si32>) {
  // CHECK: llvm.call @c_z1(%{{[^,]*}}, %{{[^,]*}}) : (i32, i32) -> ()
  pop.external_call @c_z1(%a, %e, %b) : (!kgen.scalar<si32>, !kgen.struct<()>, !kgen.scalar<si32>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_z1(i32, i32)
}

// -----

// A {} result is void on Darwin, where a scalar result is extended.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @ret_empty_darwin
kgen.func @ret_empty_darwin(%a: !kgen.scalar<si32>) {
  // CHECK: llvm.call @c_z2(%{{[^)]*}}) : (i32) -> (){{$}}
  %r = pop.external_call @c_z2(%a) : (!kgen.scalar<si32>) -> !kgen.struct<()>
  hlcf.return
}
// CHECK: llvm.func @c_z2(i32) attributes
}

// -----

// A {} among the fixed args of a variadic call on Darwin. numFixedArgs
// counts it, but the declaration has one fixed parameter.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_empty_fixed_darwin
kgen.func @variadic_empty_fixed_darwin(%a: !kgen.scalar<si32>, %e: !kgen.struct<()>, %b: !kgen.scalar<si32>) {
  // CHECK: llvm.call @c_z3(%{{[^,]*}}, %{{[^,]*}}) vararg(!llvm.func<void (i32, ...)>) : (i32, i32) -> ()
  pop.external_call @c_z3(%a, %e, %b)
    : (!kgen.scalar<si32>, !kgen.struct<()>, !kgen.scalar<si32>) -> () <numFixedArgs = 2 : index>
  hlcf.return
}
// CHECK: llvm.func @c_z3(i32, ...)
}

// -----

// Z4: the data layout cannot size an !llvm.target type, so the classifier
// must not ask it. As an argument it takes no GPR.
module attributes {M.target_info = #M.target<triple="aarch64-apple-macosx12.0.0", arch="", features="", data_layout="e-m:o-i64:64-i128:128-n32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @target_ext_darwin
kgen.func @target_ext_darwin(%h: !llvm.target<"example.opaque">, %a: !kgen.scalar<si32>) {
  // CHECK: llvm.call @c_z4(%{{[^,]*}}, %{{[^)]*}}) : (!llvm.target<"example.opaque">, i32) -> !llvm.target<"example.opaque">
  %r = pop.external_call @c_z4(%h, %a)
    : (!llvm.target<"example.opaque">, !kgen.scalar<si32>) -> !llvm.target<"example.opaque">
  hlcf.return
}
// CHECK: llvm.func @c_z4(!llvm.target<"example.opaque">, i32) -> !llvm.target<"example.opaque">
}
