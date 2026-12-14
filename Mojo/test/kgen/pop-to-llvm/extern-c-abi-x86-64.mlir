// RUN: kgen-opt -lower-kgen-to-llvm -lower-global-pop-to-llvm -split-input-file %s | FileCheck %s

// C ABI lowering of pop.external_call on x86-64 (System V AMD64 ABI).
//
// -lower-kgen-to-llvm runs first, because createEntryBlockAlloca requires an
// llvm.func as the enclosing function.

// An integer struct of 8 bytes or less is coerced to the smallest integer type
// that holds its bytes, through a store and a load of an entry-block alloca.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_1byte_int_struct
kgen.func @arg_1byte_int_struct(%arg0: !kgen.struct<(scalar<si8>)>) {
  // CHECK: llvm.call @c_a1(%{{.*}}) : (i8) -> ()
  pop.external_call @c_a1(%arg0) : (!kgen.struct<(scalar<si8>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_a1(i8)
}

// -----

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_2byte_int_struct
kgen.func @arg_2byte_int_struct(%arg0: !kgen.struct<(scalar<si8>, scalar<si8>)>) {
  // CHECK: llvm.call @c_a2(%{{.*}}) : (i16) -> ()
  pop.external_call @c_a2(%arg0) : (!kgen.struct<(scalar<si8>, scalar<si8>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_a2(i16)
}

// -----

// A 3-byte struct rounds up to i32. The alloca has the size of the i32, so the
// load reads only memory in the alloca.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_3byte_int_struct
kgen.func @arg_3byte_int_struct(%arg0: !kgen.struct<(scalar<si8>, scalar<si8>, scalar<si8>)>) {
  // CHECK: llvm.call @c_a3(%{{.*}}) : (i32) -> ()
  pop.external_call @c_a3(%arg0) : (!kgen.struct<(scalar<si8>, scalar<si8>, scalar<si8>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_a3(i32)
}

// -----

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_8byte_int_struct
kgen.func @arg_8byte_int_struct(%arg0: !kgen.struct<(scalar<si32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_a4(%{{.*}}) : (i64) -> ()
  pop.external_call @c_a4(%arg0) : (!kgen.struct<(scalar<si32>, scalar<si32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_a4(i64)
}

// -----

// Tail padding makes {i32, i8} 8 bytes, so it is coerced to i64.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_padded_struct
kgen.func @arg_padded_struct(%arg0: !kgen.struct<(scalar<si32>, scalar<si8>)>) {
  // CHECK: llvm.call @c_a5(%{{.*}}) : (i64) -> ()
  pop.external_call @c_a5(%arg0) : (!kgen.struct<(scalar<si32>, scalar<si8>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_a5(i64)
}

// -----

// An all-float struct of 8 bytes or less is SSE and is coerced to f32 (4 bytes
// or less) or f64, so it goes in an XMM register.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_float_struct
kgen.func @arg_float_struct(%arg0: !kgen.struct<(scalar<f32>)>) {
  // CHECK: llvm.call @c_e1(%{{.*}}) : (f32) -> ()
  pop.external_call @c_e1(%arg0) : (!kgen.struct<(scalar<f32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_e1(f32)
}

// -----

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_double_struct
kgen.func @arg_double_struct(%arg0: !kgen.struct<(scalar<f64>)>) {
  // CHECK: llvm.call @c_e2(%{{.*}}) : (f64) -> ()
  pop.external_call @c_e2(%arg0) : (!kgen.struct<(scalar<f64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_e2(f64)
}

// -----

// Two f32 in one eightbyte are SSE and are coerced to f64, not <2 x f32>.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_two_floats
kgen.func @arg_two_floats(%arg0: !kgen.struct<(scalar<f32>, scalar<f32>)>) {
  // CHECK: llvm.call @c_e3(%{{.*}}) : (f64) -> ()
  pop.external_call @c_e3(%arg0) : (!kgen.struct<(scalar<f32>, scalar<f32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_e3(f64)
}

// -----

// If any field in an eightbyte is INTEGER, the whole eightbyte is INTEGER.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_int_wins_float
kgen.func @arg_int_wins_float(%arg0: !kgen.struct<(scalar<si32>, scalar<f32>)>) {
  // CHECK: llvm.call @c_e4(%{{.*}}) : (i64) -> ()
  // CHECK-NOT: llvm.call @c_e4(%{{.*}}) : (f64) -> ()
  pop.external_call @c_e4(%arg0) : (!kgen.struct<(scalar<si32>, scalar<f32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_e4(i64)
}

// -----

// A 9-16 byte struct is two eightbytes. Each one is classified INTEGER or SSE
// on its own and passed as a separate parameter.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_int_pair_12
kgen.func @arg_int_pair_12(%arg0: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_b1(%{{.*}}, %{{.*}}) : (i64, i32) -> ()
  pop.external_call @c_b1(%arg0) : (!kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_b1(i64, i32)
}

// -----

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_int_pair_16
kgen.func @arg_int_pair_16(%arg0: !kgen.struct<(scalar<si64>, scalar<si64>)>) {
  // CHECK: llvm.call @c_b2(%{{.*}}, %{{.*}}) : (i64, i64) -> ()
  pop.external_call @c_b2(%arg0) : (!kgen.struct<(scalar<si64>, scalar<si64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_b2(i64, i64)
}

// -----

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_sse_pair_12
kgen.func @arg_sse_pair_12(%arg0: !kgen.struct<(scalar<f32>, scalar<f32>, scalar<f32>)>) {
  // CHECK: llvm.call @c_b3(%{{.*}}, %{{.*}}) : (f64, f32) -> ()
  pop.external_call @c_b3(%arg0) : (!kgen.struct<(scalar<f32>, scalar<f32>, scalar<f32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_b3(f64, f32)
}

// -----

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_sse_pair_16
kgen.func @arg_sse_pair_16(%arg0: !kgen.struct<(scalar<f64>, scalar<f64>)>) {
  // CHECK: llvm.call @c_b4(%{{.*}}, %{{.*}}) : (f64, f64) -> ()
  pop.external_call @c_b4(%arg0) : (!kgen.struct<(scalar<f64>, scalar<f64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_b4(f64, f64)
}

// -----

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_mixed_16
kgen.func @arg_mixed_16(%arg0: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<f64>)>) {
  // CHECK: llvm.call @c_b5(%{{.*}}, %{{.*}}) : (i64, f64) -> ()
  pop.external_call @c_b5(%arg0) : (!kgen.struct<(scalar<si32>, scalar<si32>, scalar<f64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_b5(i64, f64)
}

// -----

// A struct over 16 bytes is MEMORY class. The parameter is a byval pointer, so
// the callee gets a copy on the stack.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_large_indirect
kgen.func @arg_large_indirect(%arg0: !kgen.struct<(scalar<si64>, scalar<si64>, scalar<si64>)>) {
  // CHECK: llvm.call @c_c1(%{{.*}}) : (!llvm.ptr {llvm.byval = !llvm.struct<(i64, i64, i64)>}) -> ()
  pop.external_call @c_c1(%arg0) : (!kgen.struct<(scalar<si64>, scalar<si64>, scalar<si64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_c1(!llvm.ptr {llvm.byval = !llvm.struct<(i64, i64, i64)>})
}

// -----

// A result has the same classification as an argument. The call returns the
// coerced type, and a store and a load through a stack slot give back the
// struct.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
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

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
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

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @ret_sse_pair
kgen.func @ret_sse_pair() {
  // CHECK: [[R:%.*]] = llvm.call @c_d3() : () -> !llvm.struct<(f64, f64)>
  // CHECK: llvm.store [[R]], [[SLOT:%.*]] : !llvm.struct<(f64, f64)>, !llvm.ptr
  // CHECK: llvm.load [[SLOT]] : !llvm.ptr -> !llvm.struct<(f64, f64)>
  %r = pop.external_call @c_d3() : () -> !kgen.struct<(scalar<f64>, scalar<f64>)>
  hlcf.return
}
// CHECK: llvm.func @c_d3() -> !llvm.struct<(f64, f64)>
}

// -----

// A result over 16 bytes goes through a hidden sret pointer in the first
// parameter, and the call returns void.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @ret_sret
kgen.func @ret_sret() {
  // CHECK: llvm.call @c_d4(%{{.*}}) : (!llvm.ptr {llvm.sret = !llvm.struct<(i64, i64, i64)>}) -> ()
  // CHECK: llvm.load %{{.*}} : !llvm.ptr -> !llvm.struct<(i64, i64, i64)>
  %r = pop.external_call @c_d4() : () -> !kgen.struct<(scalar<si64>, scalar<si64>, scalar<si64>)>
  hlcf.return
}
// CHECK: llvm.func @c_d4(!llvm.ptr {llvm.sret = !llvm.struct<(i64, i64, i64)>})
}

// -----

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_scalars
kgen.func @variadic_scalars(%fixed: !kgen.scalar<si32>, %extra: !kgen.scalar<si32>) {
  // CHECK: llvm.call @c_g1(%{{.*}}, %{{.*}}) : (i32, i32) -> ()
  pop.external_call @c_g1(%fixed, %extra)
    : (!kgen.scalar<si32>, !kgen.scalar<si32>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_g1(i32, ...)
}

// -----

// A variadic arg is not in the signature of the declaration, so the byval of
// a large variadic struct goes on the call.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_large_struct
kgen.func @variadic_large_struct(%fixed: !kgen.scalar<si32>,
                                  %s: !kgen.struct<(scalar<si64>, scalar<si64>, scalar<si64>)>) {
  // CHECK: llvm.call @c_g2
  // CHECK-SAME: llvm.byval = !llvm.struct<(i64, i64, i64)>
  pop.external_call @c_g2(%fixed, %s)
    : (!kgen.scalar<si32>, !kgen.struct<(scalar<si64>, scalar<si64>, scalar<si64>)>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_g2(i32, ...)
// CHECK-NOT: llvm.byval
}

// -----

// Variadic args get the C default argument promotions. f32 becomes f64,
// and an integer narrower than i32 is extended to i32 by the sign of its
// dtype, with no extension attribute. A struct of one f32 or one si8 is
// coerced to a scalar, and va_arg reads it as the struct, so it is not
// promoted. A fixed si8 keeps its extension attribute.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_promotions
kgen.func @variadic_promotions(%fixed: !kgen.scalar<si8>, %f: !kgen.scalar<f32>, %fs: !kgen.struct<(scalar<f32>)>, %c: !kgen.scalar<si8>, %u: !kgen.scalar<ui16>, %b: !kgen.scalar<bool>, %cs: !kgen.struct<(scalar<si8>)>) {
  // CHECK-DAG: [[F:%.*]] = llvm.fpext %{{.*}} : f32 to f64
  // CHECK-DAG: [[C:%.*]] = llvm.sext %{{.*}} : i8 to i32
  // CHECK-DAG: [[U:%.*]] = llvm.zext %{{.*}} : i16 to i32
  // CHECK-DAG: [[B:%.*]] = llvm.zext %{{.*}} : i1 to i32
  // CHECK: llvm.call @c_g3(%{{[^,]*}}, [[F]], %{{[^,]*}}, [[C]], [[U]], [[B]], %{{[^,]*}}) vararg(!llvm.func<void (i8, ...)>) : (i8 {llvm.signext}, f64, f32, i32, i32, i32, i8) -> ()
  pop.external_call @c_g3(%fixed, %f, %fs, %c, %u, %b, %cs)
    : (!kgen.scalar<si8>, !kgen.scalar<f32>, !kgen.struct<(scalar<f32>)>, !kgen.scalar<si8>, !kgen.scalar<ui16>, !kgen.scalar<bool>, !kgen.struct<(scalar<si8>)>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_g3(i8 {llvm.signext}, ...)
}

// -----

// Integer fields of different widths in one eightbyte merge to one i64.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_dense_int_16
kgen.func @arg_dense_int_16(%arg0: !kgen.struct<(scalar<si8>, scalar<si8>, scalar<si16>, scalar<si32>, scalar<si64>)>) {
  // CHECK: llvm.call @c_b6(%{{.*}}, %{{.*}}) : (i64, i64) -> ()
  pop.external_call @c_b6(%arg0) : (!kgen.struct<(scalar<si8>, scalar<si8>, scalar<si16>, scalar<si32>, scalar<si64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_b6(i64, i64)
}

// -----

// The fields sum to 14 bytes, but alignment padding makes the struct 24 bytes,
// so it is MEMORY class.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_padded_indirect
kgen.func @arg_padded_indirect(%arg0: !kgen.struct<(scalar<si8>, scalar<f32>, scalar<si8>, scalar<f64>)>) {
  // CHECK: llvm.call @c_c2(%{{.*}}) : (!llvm.ptr {llvm.byval = !llvm.struct<(i8, f32, i8, f64)>}) -> ()
  pop.external_call @c_c2(%arg0) : (!kgen.struct<(scalar<si8>, scalar<f32>, scalar<si8>, scalar<f64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_c2(!llvm.ptr {llvm.byval = !llvm.struct<(i8, f32, i8, f64)>})
}

// -----

// funcAttrs on the call become passthrough attributes on the declaration.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @func_attrs_passthrough
kgen.func @func_attrs_passthrough(%arg0: !kgen.scalar<si32>) {
  // CHECK: llvm.call @c_h1
  pop.external_call @c_h1(%arg0) : (!kgen.scalar<si32>) -> () <funcAttrs = ["noinline"]>
  hlcf.return
}
// CHECK: llvm.func @c_h1
// CHECK-SAME: passthrough = {{.*}}"noinline"
}

// -----

// The 12-byte struct becomes two parameters, so the attributes of the i32 arg
// move to param 2. The struct does not keep noundef, because its registers can
// contain bytes that are not defined.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_attrs_two_reg
kgen.func @arg_attrs_two_reg(%arg0: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>, %arg1: !kgen.scalar<si32>) {
  // CHECK: llvm.call @c_h2
  pop.external_call @c_h2(%arg0, %arg1)
    : (!kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>, !kgen.scalar<si32>) -> () <argAttrs = [{llvm.noundef}, {llvm.noundef}]>
  hlcf.return
}
// CHECK: llvm.func @c_h2(i64, i32, i32 {llvm.noundef})
}

// -----

// The sret pointer is param 0, so the attributes of the arg move to param 1.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_attrs_sret
kgen.func @arg_attrs_sret(%arg0: !kgen.scalar<si32>) {
  // CHECK: llvm.call @c_h3
  %r = pop.external_call @c_h3(%arg0)
    : (!kgen.scalar<si32>) -> !kgen.struct<(scalar<si64>, scalar<si64>, scalar<si64>)> <argAttrs = [{llvm.noundef}]>
  hlcf.return
}
// CHECK: llvm.func @c_h3(!llvm.ptr {llvm.sret = !llvm.struct<(i64, i64, i64)>}, i32 {llvm.noundef})
}

// -----

// The struct result is coerced to i64, and bytes 5-7 of the struct are
// padding, so the declaration does not keep noundef. The scalar result keeps
// it.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @res_attrs_struct
kgen.func @res_attrs_struct() {
  // CHECK: llvm.call @c_h4_struct
  %s = pop.external_call @c_h4_struct()
    : () -> !kgen.struct<(scalar<si32>, scalar<si8>)> <resAttrs = {llvm.noundef}>
  // CHECK: llvm.call @c_h4_scalar
  %i = pop.external_call @c_h4_scalar()
    : () -> !kgen.scalar<si32> <resAttrs = {llvm.noundef}>
  hlcf.return
}
// CHECK: llvm.func @c_h4_struct() -> i64
// CHECK-NOT: noundef
// CHECK: llvm.func @c_h4_scalar() -> (i32 {llvm.noundef})
}

// -----

// As in clang, a vector member is classified by its size: up to 32 bits is
// INTEGER, 64 bits is SSE whatever the element type, and 128 bits fills one
// SSE register (SSE, then SSEUP).
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_vec2xf32_struct
kgen.func @arg_vec2xf32_struct(%arg0: !kgen.struct<(simd<2, f32>)>) {
  // CHECK: llvm.call @c_f1(%{{.*}}) : (f64) -> ()
  pop.external_call @c_f1(%arg0) : (!kgen.struct<(simd<2, f32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_f1(f64)
}

// -----

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_vec2xf32_and_f64
kgen.func @arg_vec2xf32_and_f64(%arg0: !kgen.struct<(simd<2, f32>, scalar<f64>)>) {
  // CHECK: llvm.call @c_f2(%{{.*}}, %{{.*}}) : (f64, f64) -> ()
  pop.external_call @c_f2(%arg0) : (!kgen.struct<(simd<2, f32>, scalar<f64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_f2(f64, f64)
}

// -----

// A 128-bit vector is passed and returned as <2 x double>, as clang does.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_vec4xf32_struct
kgen.func @arg_vec4xf32_struct(%arg0: !kgen.struct<(simd<4, f32>)>) {
  // CHECK: llvm.call @c_f3(%{{.*}}) : (vector<2xf64>) -> vector<2xf64>
  %r = pop.external_call @c_f3(%arg0) : (!kgen.struct<(simd<4, f32>)>) -> !kgen.struct<(simd<4, f32>)>
  hlcf.return
}
// CHECK: llvm.func @c_f3(vector<2xf64>) -> vector<2xf64>
}

// -----

// A 64-bit integer vector is SSE too.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_vec2xi32_struct
kgen.func @arg_vec2xi32_struct(%arg0: !kgen.struct<(simd<2, si32>)>) {
  // CHECK: llvm.call @c_f4(%{{.*}}) : (f64) -> ()
  pop.external_call @c_f4(%arg0) : (!kgen.struct<(simd<2, si32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_f4(f64)
}

// -----

// As in clang's X86_64ABIInfo::classify, each member is classified at its
// offset, looking inside nested structs and arrays, and the classes are merged
// per eightbyte.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_nested_float_4
kgen.func @arg_nested_float_4(%arg0: !kgen.struct<(struct<(scalar<f32>)>)>) {
  // CHECK: llvm.call @c_n1(%{{.*}}) : (f32) -> ()
  pop.external_call @c_n1(%arg0) : (!kgen.struct<(struct<(scalar<f32>)>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_n1(f32)
}

// -----

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_nested_float_8
kgen.func @arg_nested_float_8(%arg0: !kgen.struct<(struct<(scalar<f32>, scalar<f32>)>)>) {
  // CHECK: llvm.call @c_n2(%{{.*}}) : (f64) -> ()
  pop.external_call @c_n2(%arg0) : (!kgen.struct<(struct<(scalar<f32>, scalar<f32>)>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_n2(f64)
}

// -----

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_nested_float_and_f64
kgen.func @arg_nested_float_and_f64(%arg0: !kgen.struct<(struct<(scalar<f32>, scalar<f32>)>, scalar<f64>)>) {
  // CHECK: llvm.call @c_n3(%{{.*}}, %{{.*}}) : (f64, f64) -> ()
  pop.external_call @c_n3(%arg0) : (!kgen.struct<(struct<(scalar<f32>, scalar<f32>)>, scalar<f64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_n3(f64, f64)
}

// -----

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_nested_int_8
kgen.func @arg_nested_int_8(%arg0: !kgen.struct<(struct<(scalar<si32>, scalar<si32>)>)>) {
  // CHECK: llvm.call @c_n4(%{{.*}}) : (i64) -> ()
  pop.external_call @c_n4(%arg0) : (!kgen.struct<(struct<(scalar<si32>, scalar<si32>)>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_n4(i64)
}

// -----

module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_nested_int_and_i64
kgen.func @arg_nested_int_and_i64(%arg0: !kgen.struct<(struct<(scalar<si32>, scalar<si32>)>, scalar<si64>)>) {
  // CHECK: llvm.call @c_n5(%{{.*}}, %{{.*}}) : (i64, i64) -> ()
  pop.external_call @c_n5(%arg0) : (!kgen.struct<(struct<(scalar<si32>, scalar<si32>)>, scalar<si64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_n5(i64, i64)
}

// -----

// An array is classified element by element. This gives the same registers
// as clang's (<2 x float>, float).
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_array_member
kgen.func @arg_array_member(%arg0: !kgen.struct<(array<3, scalar<f32>>)>) {
  // CHECK: llvm.call @c_n6(%{{.*}}, %{{.*}}) : (f64, f32) -> ()
  pop.external_call @c_n6(%arg0) : (!kgen.struct<(array<3, scalar<f32>>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_n6(f64, f32)
}

// -----

// As in clang, an empty struct adds no class, so the eightbyte is SSE, the
// same register as clang's <2 x float>.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_empty_member
kgen.func @arg_empty_member(%arg0: !kgen.struct<(scalar<f32>, struct<()>, scalar<f32>)>) {
  // CHECK: llvm.call @c_n7(%{{.*}}) : (f64) -> ()
  pop.external_call @c_n7(%arg0) : (!kgen.struct<(scalar<f32>, struct<()>, scalar<f32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_n7(f64)
}

// -----

// As in clang, a zero-length array adds no class, so the eightbyte is SSE. The
// middle member is how InlineArray[Float32, 0] lowers. (On arm64 the same
// struct is not an HFA.)
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_zero_array_member
kgen.func @arg_zero_array_member(%arg0: !kgen.struct<(scalar<f32>, struct<(array<0, scalar<f32>>)>, scalar<f32>)>) {
  // CHECK: llvm.call @c_n8(%{{.*}}) : (f64) -> ()
  pop.external_call @c_n8(%arg0) : (!kgen.struct<(scalar<f32>, struct<(array<0, scalar<f32>>)>, scalar<f32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_n8(f64)
}

// -----

// When the args before it leave fewer than two free integer registers, a
// two-eightbyte struct goes in memory (byval). The System V ABI does not split
// it across a register and the stack. Here two ptrs and three i32 leave one.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_rollback_after_five
kgen.func @arg_rollback_after_five(%p0: !kgen.pointer<scalar<ui8>>, %p1: !kgen.pointer<scalar<ui8>>, %a: !kgen.scalar<si32>, %b: !kgen.scalar<si32>, %c: !kgen.scalar<si32>, %s: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_r1(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, !llvm.ptr {llvm.byval = !llvm.struct<(i32, i32, i32)>}) -> ()
  pop.external_call @c_r1(%p0, %p1, %a, %b, %c, %s) : (!kgen.pointer<scalar<ui8>>, !kgen.pointer<scalar<ui8>>, !kgen.scalar<si32>, !kgen.scalar<si32>, !kgen.scalar<si32>, !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_r1(!llvm.ptr, !llvm.ptr, i32, i32, i32, !llvm.ptr {llvm.byval = !llvm.struct<(i32, i32, i32)>})
}

// -----

// One ptr and three i32 leave two integer registers, so the same struct fits.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_no_rollback_after_four
kgen.func @arg_no_rollback_after_four(%p0: !kgen.pointer<scalar<ui8>>, %a: !kgen.scalar<si32>, %b: !kgen.scalar<si32>, %c: !kgen.scalar<si32>, %s: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  // CHECK: llvm.call @c_r2(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (!llvm.ptr, i32, i32, i32, i64, i32) -> ()
  pop.external_call @c_r2(%p0, %a, %b, %c, %s) : (!kgen.pointer<scalar<ui8>>, !kgen.scalar<si32>, !kgen.scalar<si32>, !kgen.scalar<si32>, !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_r2(!llvm.ptr, i32, i32, i32, i64, i32)
}

// -----

// The sret pointer takes one integer register. Three i32 leave two free, so
// the struct still fits.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_sret_no_rollback
kgen.func @arg_sret_no_rollback(%a: !kgen.scalar<si32>, %b: !kgen.scalar<si32>, %c: !kgen.scalar<si32>, %s: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  %r = pop.external_call @c_r3(%a, %b, %c, %s) : (!kgen.scalar<si32>, !kgen.scalar<si32>, !kgen.scalar<si32>, !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> !kgen.struct<(scalar<si64>, scalar<si64>, scalar<si64>)>
  hlcf.return
}
// CHECK: llvm.func @c_r3(!llvm.ptr {llvm.sret = !llvm.struct<(i64, i64, i64)>}, i32, i32, i32, i64, i32)
}

// -----

// sret and four i32 leave one integer register, so the struct goes in memory.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_sret_rollback
kgen.func @arg_sret_rollback(%a: !kgen.scalar<si32>, %b: !kgen.scalar<si32>, %c: !kgen.scalar<si32>, %d: !kgen.scalar<si32>, %s: !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) {
  %r = pop.external_call @c_r4(%a, %b, %c, %d, %s) : (!kgen.scalar<si32>, !kgen.scalar<si32>, !kgen.scalar<si32>, !kgen.scalar<si32>, !kgen.struct<(scalar<si32>, scalar<si32>, scalar<si32>)>) -> !kgen.struct<(scalar<si64>, scalar<si64>, scalar<si64>)>
  hlcf.return
}
// CHECK: llvm.func @c_r4(!llvm.ptr {llvm.sret = !llvm.struct<(i64, i64, i64)>}, i32, i32, i32, i32, !llvm.ptr {llvm.byval = !llvm.struct<(i32, i32, i32)>})
}

// -----

// The same rule applies to SSE registers. Six f64 leave two free, so the
// struct fits.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_sse_no_rollback
kgen.func @arg_sse_no_rollback(%a: !kgen.scalar<f64>, %b: !kgen.scalar<f64>, %c: !kgen.scalar<f64>, %d: !kgen.scalar<f64>, %e: !kgen.scalar<f64>, %f: !kgen.scalar<f64>, %s: !kgen.struct<(scalar<f64>, scalar<f64>)>) {
  // CHECK: llvm.call @c_r5(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (f64, f64, f64, f64, f64, f64, f64, f64) -> ()
  pop.external_call @c_r5(%a, %b, %c, %d, %e, %f, %s) : (!kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.struct<(scalar<f64>, scalar<f64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_r5(f64, f64, f64, f64, f64, f64, f64, f64)
}

// -----

// Seven f64 leave one SSE register, so the struct goes in memory.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_sse_rollback
kgen.func @arg_sse_rollback(%a: !kgen.scalar<f64>, %b: !kgen.scalar<f64>, %c: !kgen.scalar<f64>, %d: !kgen.scalar<f64>, %e: !kgen.scalar<f64>, %f: !kgen.scalar<f64>, %g: !kgen.scalar<f64>, %s: !kgen.struct<(scalar<f64>, scalar<f64>)>) {
  // CHECK: llvm.call @c_r6(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (f64, f64, f64, f64, f64, f64, f64, !llvm.ptr {llvm.byval = !llvm.struct<(f64, f64)>}) -> ()
  pop.external_call @c_r6(%a, %b, %c, %d, %e, %f, %g, %s) : (!kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.scalar<f64>, !kgen.struct<(scalar<f64>, scalar<f64>)>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_r6(f64, f64, f64, f64, f64, f64, f64, !llvm.ptr {llvm.byval = !llvm.struct<(f64, f64)>})
}

// -----

// Variadic args use the same registers as fixed args. One fixed and four
// variadic i64 leave one integer register, so the variadic struct goes in
// memory, as in clang.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_rollback
kgen.func @variadic_rollback(%a: !kgen.scalar<si64>, %b: !kgen.scalar<si64>, %c: !kgen.scalar<si64>, %d: !kgen.scalar<si64>, %e: !kgen.scalar<si64>, %s: !kgen.struct<(scalar<si64>, scalar<si64>)>) {
  // CHECK: llvm.call @c_r7(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) vararg(!llvm.func<void (i64, ...)>) : (i64, i64, i64, i64, i64, !llvm.ptr {llvm.byval = !llvm.struct<(i64, i64)>}) -> ()
  pop.external_call @c_r7(%a, %b, %c, %d, %e, %s)
    : (!kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.struct<(scalar<si64>, scalar<si64>)>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_r7(i64, ...)
}

// -----

// One fixed and three variadic i64 leave two integer registers, so the
// variadic struct stays in registers.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_no_rollback
kgen.func @variadic_no_rollback(%a: !kgen.scalar<si64>, %b: !kgen.scalar<si64>, %c: !kgen.scalar<si64>, %d: !kgen.scalar<si64>, %s: !kgen.struct<(scalar<si64>, scalar<si64>)>) {
  // CHECK: llvm.call @c_r8(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) vararg(!llvm.func<void (i64, ...)>) : (i64, i64, i64, i64, i64, i64) -> ()
  pop.external_call @c_r8(%a, %b, %c, %d, %s)
    : (!kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.scalar<si64>, !kgen.struct<(scalar<si64>, scalar<si64>)>) -> () <numFixedArgs = 1 : index>
  hlcf.return
}
// CHECK: llvm.func @c_r8(i64, ...)
}

// -----

// clang extends a narrow integer at the producer and relies on it at the
// consumer (MOCO-5051). The sign comes from the POP dtype. The arguments and
// the result are marked.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_narrow_ints
kgen.func @arg_narrow_ints(%u8: !kgen.scalar<ui8>, %s16: !kgen.scalar<si16>, %bool: !kgen.scalar<bool>, %s32: !kgen.scalar<si32>) {
  // CHECK: llvm.call @c_i1(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (i8 {llvm.zeroext}, i16 {llvm.signext}, i1 {llvm.zeroext}, i32) -> (i8 {llvm.signext})
  %r = pop.external_call @c_i1(%u8, %s16, %bool, %s32) : (!kgen.scalar<ui8>, !kgen.scalar<si16>, !kgen.scalar<bool>, !kgen.scalar<si32>) -> !kgen.scalar<si8>
  hlcf.return
}
// CHECK: llvm.func @c_i1(i8 {llvm.zeroext}, i16 {llvm.signext}, i1 {llvm.zeroext}, i32) -> (i8 {llvm.signext})
}

// -----

// clang coerces a struct of one narrow integer to an integer of its size and
// does not extend it, so the coerced integers get no mark, whatever the sign
// of the field.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_single_field_structs
kgen.func @arg_single_field_structs(%s8: !kgen.struct<(scalar<si8>)>, %u16: !kgen.struct<(scalar<ui16>)>, %bool: !kgen.struct<(scalar<bool>)>) {
  // CHECK: llvm.call @c_i2(%{{.*}}, %{{.*}}, %{{.*}}) : (i8, i16, i8) -> i8
  %r = pop.external_call @c_i2(%s8, %u16, %bool) : (!kgen.struct<(scalar<si8>)>, !kgen.struct<(scalar<ui16>)>, !kgen.struct<(scalar<bool>)>) -> !kgen.struct<(scalar<si8>)>
  hlcf.return
}
// CHECK: llvm.func @c_i2(i8, i16, i8) -> i8
}

// -----

// As in clang, C passes no data for a type without size. An argument takes no
// register and no stack slot, and a result is void (MOCO-5490). The i32 after
// the {} stays in the second integer register.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_empty_between
kgen.func @arg_empty_between(%a: !kgen.scalar<si32>, %e: !kgen.struct<()>, %b: !kgen.scalar<si32>) {
  // CHECK: llvm.call @c_z1(%{{[^,]*}}, %{{[^,]*}}) : (i32, i32) -> ()
  pop.external_call @c_z1(%a, %e, %b) : (!kgen.scalar<si32>, !kgen.struct<()>, !kgen.scalar<si32>) -> ()
  hlcf.return
}
// CHECK: llvm.func @c_z1(i32, i32)
}

// -----

// A {} result is void, so the declaration drops its resAttrs.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @ret_empty
kgen.func @ret_empty(%a: !kgen.scalar<si32>) {
  // CHECK: llvm.call @c_z2(%{{[^)]*}}) : (i32) -> (){{$}}
  %r = pop.external_call @c_z2(%a) : (!kgen.scalar<si32>) -> !kgen.struct<()> <resAttrs = {llvm.noalias}>
  hlcf.return
}
// CHECK: llvm.func @c_z2(i32) attributes
// CHECK-NOT: res_attrs
}

// -----

// A {} among the fixed args of a variadic call. numFixedArgs counts it, but
// the declaration has one fixed parameter.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @variadic_empty_fixed
kgen.func @variadic_empty_fixed(%a: !kgen.scalar<si32>, %e: !kgen.struct<()>, %b: !kgen.scalar<si32>) {
  // CHECK: llvm.call @c_z3(%{{[^,]*}}, %{{[^,]*}}) vararg(!llvm.func<void (i32, ...)>) : (i32, i32) -> ()
  pop.external_call @c_z3(%a, %e, %b)
    : (!kgen.scalar<si32>, !kgen.struct<()>, !kgen.scalar<si32>) -> () <numFixedArgs = 2 : index>
  hlcf.return
}
// CHECK: llvm.func @c_z3(i32, ...)
}

// -----

// The argAttrs of a {} arg are dropped, and the argAttrs of the args
// around it stay on their parameters.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @arg_attrs_empty
kgen.func @arg_attrs_empty(%a: !kgen.scalar<si32>, %e: !kgen.struct<()>, %p: !kgen.pointer<scalar<ui8>>) {
  // CHECK: llvm.call @c_z4(%{{[^,]*}}, %{{[^,]*}}) : (i32, !llvm.ptr) -> ()
  pop.external_call @c_z4(%a, %e, %p)
    : (!kgen.scalar<si32>, !kgen.struct<()>, !kgen.pointer<scalar<ui8>>) -> () <argAttrs = [{llvm.noundef}, {llvm.noundef}, {llvm.nonnull}]>
  hlcf.return
}
// CHECK: llvm.func @c_z4(i32 {llvm.noundef}, !llvm.ptr {llvm.nonnull})
}

// -----

// Z5: the data layout cannot size an !llvm.target type, so the classifier
// must not ask it. As an argument it takes no GP or SSE register.
module attributes {M.target_info = #M.target<triple="x86_64-unknown-linux-gnu", arch="", features="", data_layout="e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", simd_bit_width=128>} {
// CHECK-LABEL: @target_ext
kgen.func @target_ext(%h: !llvm.target<"example.opaque">, %a: !kgen.scalar<si32>) {
  // CHECK: llvm.call @c_z5(%{{[^,]*}}, %{{[^)]*}}) : (!llvm.target<"example.opaque">, i32) -> !llvm.target<"example.opaque">
  %r = pop.external_call @c_z5(%h, %a)
    : (!llvm.target<"example.opaque">, !kgen.scalar<si32>) -> !llvm.target<"example.opaque">
  hlcf.return
}
// CHECK: llvm.func @c_z5(!llvm.target<"example.opaque">, i32) -> !llvm.target<"example.opaque">
}
