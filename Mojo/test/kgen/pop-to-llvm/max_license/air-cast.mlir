// RUN: kgen-opt -split-input-file \
// RUN:   -pass-pipeline='builtin.module(lower-global-pop-to-llvm,kgen.func(lower-pop-to-llvm))' \
// RUN:   %s | FileCheck %s

// A pop.cast to bool uses air.convert, as Apple's compiler does. A scalar
// integer cast to bool is the exception: it uses the generic lowering.

module attributes {M.target_info = #M.target<
    triple = "air64-apple-macosx",
    arch = "apple-m3",
    data_layout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32",
    simd_bit_width = 128>} {

// CHECK-LABEL: @test_f32_to_bool
// CHECK: llvm.call @air.convert.u.i1.f.f32(
kgen.func @test_f32_to_bool(%x: !kgen.scalar<f32>) -> !kgen.scalar<bool> {
  %r = pop.cast %x : !kgen.scalar<f32> to !kgen.scalar<bool>
  hlcf.return %r : !kgen.scalar<bool>
}

// CHECK-LABEL: @test_v4f32_to_bool
// CHECK: llvm.call @air.convert.u.v4i1.f.v4f32(
kgen.func @test_v4f32_to_bool(%x: !kgen.simd<4, f32>) -> !kgen.simd<4, bool> {
  %r = pop.cast %x : !kgen.simd<4, f32> to !kgen.simd<4, bool>
  hlcf.return %r : !kgen.simd<4, bool>
}

// CHECK-LABEL: @test_v4si32_to_bool
// CHECK: llvm.call @air.convert.u.v4i1.s.v4i32(
kgen.func @test_v4si32_to_bool(%x: !kgen.simd<4, si32>) -> !kgen.simd<4, bool> {
  %r = pop.cast %x : !kgen.simd<4, si32> to !kgen.simd<4, bool>
  hlcf.return %r : !kgen.simd<4, bool>
}

// CHECK-LABEL: @test_si32_to_bool
// CHECK-NOT: air.convert
// CHECK: llvm.trunc
kgen.func @test_si32_to_bool(%x: !kgen.scalar<si32>) -> !kgen.scalar<bool> {
  %r = pop.cast %x : !kgen.scalar<si32> to !kgen.scalar<bool>
  hlcf.return %r : !kgen.scalar<bool>
}

}
