// RUN: rm -rf %t.cache && env MODULAR_CACHE_DIR=%t.cache kgen %s -emit=asm --num-threads=2 --target-triple=x86_64-unknown-linux -o %t.s
// RUN: FileCheck %s --input-file=%t.s

// A shared internal function is cloned into every slice and optimized with
// only its own slice's callers visible. Related to
// https://github.com/modular/modular/issues/8150: when every caller a slice
// can see passes a positive normal float, LLVM's RPO function-attribute
// inference used to mark the cloned function's argument nofpclass(... nnorm),
// which excludes -1.0, so `sign != -1.0` folded to true and the guard lost
// its second comparison. The emitted clone then wrongly raised for
// fft2(field, -1.0). The clones are linkonce_odr with likely_module_local,
// which no caller-derived inference applies to, so both comparisons survive
// whichever slice's clone is emitted.
//
// @helper is the shared bulk every export also calls, so the planner clones
// @fft2_like into each slice instead of outlining it. The last anchor is the
// highest-numbered slice, whose clone is the one emitted, and its callers
// pass +1.0: exactly the case that used to fold.

// CHECK: fft2_like:
// CHECK: vucomiss
// CHECK: vucomiss

kgen.func @helper(%x: !kgen.scalar<f32>) -> !kgen.scalar<f32> inline<4 : index> {
  %c = kgen.param.constant: !kgen.scalar<f32> = <#kgen<simd "1.001">>
  %m0 = pop.mul %x, %c : !kgen.scalar<f32>
  %a0 = pop.add %m0, %c : !kgen.scalar<f32>
  %m1 = pop.mul %a0, %c : !kgen.scalar<f32>
  %a1 = pop.add %m1, %c : !kgen.scalar<f32>
  %m2 = pop.mul %a1, %c : !kgen.scalar<f32>
  %a2 = pop.add %m2, %c : !kgen.scalar<f32>
  %m3 = pop.mul %a2, %c : !kgen.scalar<f32>
  %a3 = pop.add %m3, %c : !kgen.scalar<f32>
  %m4 = pop.mul %a3, %c : !kgen.scalar<f32>
  %a4 = pop.add %m4, %c : !kgen.scalar<f32>
  %m5 = pop.mul %a4, %c : !kgen.scalar<f32>
  %a5 = pop.add %m5, %c : !kgen.scalar<f32>
  %m6 = pop.mul %a5, %c : !kgen.scalar<f32>
  %a6 = pop.add %m6, %c : !kgen.scalar<f32>
  %m7 = pop.mul %a6, %c : !kgen.scalar<f32>
  %a7 = pop.add %m7, %c : !kgen.scalar<f32>
  %m8 = pop.mul %a7, %c : !kgen.scalar<f32>
  %a8 = pop.add %m8, %c : !kgen.scalar<f32>
  %m9 = pop.mul %a8, %c : !kgen.scalar<f32>
  %a9 = pop.add %m9, %c : !kgen.scalar<f32>
  %m10 = pop.mul %a9, %c : !kgen.scalar<f32>
  %a10 = pop.add %m10, %c : !kgen.scalar<f32>
  %m11 = pop.mul %a10, %c : !kgen.scalar<f32>
  %a11 = pop.add %m11, %c : !kgen.scalar<f32>
  %m12 = pop.mul %a11, %c : !kgen.scalar<f32>
  %a12 = pop.add %m12, %c : !kgen.scalar<f32>
  %m13 = pop.mul %a12, %c : !kgen.scalar<f32>
  %a13 = pop.add %m13, %c : !kgen.scalar<f32>
  %m14 = pop.mul %a13, %c : !kgen.scalar<f32>
  %a14 = pop.add %m14, %c : !kgen.scalar<f32>
  %m15 = pop.mul %a14, %c : !kgen.scalar<f32>
  %a15 = pop.add %m15, %c : !kgen.scalar<f32>
  %m16 = pop.mul %a15, %c : !kgen.scalar<f32>
  %a16 = pop.add %m16, %c : !kgen.scalar<f32>
  %m17 = pop.mul %a16, %c : !kgen.scalar<f32>
  %a17 = pop.add %m17, %c : !kgen.scalar<f32>
  %m18 = pop.mul %a17, %c : !kgen.scalar<f32>
  %a18 = pop.add %m18, %c : !kgen.scalar<f32>
  %m19 = pop.mul %a18, %c : !kgen.scalar<f32>
  %a19 = pop.add %m19, %c : !kgen.scalar<f32>
  %m20 = pop.mul %a19, %c : !kgen.scalar<f32>
  %a20 = pop.add %m20, %c : !kgen.scalar<f32>
  %m21 = pop.mul %a20, %c : !kgen.scalar<f32>
  %a21 = pop.add %m21, %c : !kgen.scalar<f32>
  %m22 = pop.mul %a21, %c : !kgen.scalar<f32>
  %a22 = pop.add %m22, %c : !kgen.scalar<f32>
  %m23 = pop.mul %a22, %c : !kgen.scalar<f32>
  %a23 = pop.add %m23, %c : !kgen.scalar<f32>
  %m24 = pop.mul %a23, %c : !kgen.scalar<f32>
  %a24 = pop.add %m24, %c : !kgen.scalar<f32>
  %m25 = pop.mul %a24, %c : !kgen.scalar<f32>
  %a25 = pop.add %m25, %c : !kgen.scalar<f32>
  %m26 = pop.mul %a25, %c : !kgen.scalar<f32>
  %a26 = pop.add %m26, %c : !kgen.scalar<f32>
  %m27 = pop.mul %a26, %c : !kgen.scalar<f32>
  %a27 = pop.add %m27, %c : !kgen.scalar<f32>
  %m28 = pop.mul %a27, %c : !kgen.scalar<f32>
  %a28 = pop.add %m28, %c : !kgen.scalar<f32>
  %m29 = pop.mul %a28, %c : !kgen.scalar<f32>
  %a29 = pop.add %m29, %c : !kgen.scalar<f32>
  %m30 = pop.mul %a29, %c : !kgen.scalar<f32>
  %a30 = pop.add %m30, %c : !kgen.scalar<f32>
  %m31 = pop.mul %a30, %c : !kgen.scalar<f32>
  %a31 = pop.add %m31, %c : !kgen.scalar<f32>
  %m32 = pop.mul %a31, %c : !kgen.scalar<f32>
  %a32 = pop.add %m32, %c : !kgen.scalar<f32>
  %m33 = pop.mul %a32, %c : !kgen.scalar<f32>
  %a33 = pop.add %m33, %c : !kgen.scalar<f32>
  %m34 = pop.mul %a33, %c : !kgen.scalar<f32>
  %a34 = pop.add %m34, %c : !kgen.scalar<f32>
  %m35 = pop.mul %a34, %c : !kgen.scalar<f32>
  %a35 = pop.add %m35, %c : !kgen.scalar<f32>
  %m36 = pop.mul %a35, %c : !kgen.scalar<f32>
  %a36 = pop.add %m36, %c : !kgen.scalar<f32>
  %m37 = pop.mul %a36, %c : !kgen.scalar<f32>
  %a37 = pop.add %m37, %c : !kgen.scalar<f32>
  %m38 = pop.mul %a37, %c : !kgen.scalar<f32>
  %a38 = pop.add %m38, %c : !kgen.scalar<f32>
  %m39 = pop.mul %a38, %c : !kgen.scalar<f32>
  %a39 = pop.add %m39, %c : !kgen.scalar<f32>
  hlcf.return %a39 : !kgen.scalar<f32>
}

kgen.func @fft2_like(%sign: !kgen.scalar<f32>) -> !kgen.scalar<f32> <fnAttrs = {llvm.noinline = unit}> {
  %c1 = kgen.param.constant: !kgen.scalar<f32> = <#kgen<simd "1.0">>
  %cm1 = kgen.param.constant: !kgen.scalar<f32> = <#kgen<simd "-1.0">>
  %ne1 = pop.cmp ne(%sign, %c1) : !kgen.scalar<f32>
  %ne2 = pop.cmp ne(%sign, %cm1) : !kgen.scalar<f32>
  %bad = pop.simd.and %ne1, %ne2 : !kgen.scalar<bool>
  %err = pop.global_constant: scalar<si32> = <99>
  %zero = kgen.param.constant: !kgen.scalar<f32> = <#kgen<simd "0.0">>
  hlcf.if %bad {
    pop.external_call @mojo_raise(%err) : (!kgen.pointer<scalar<si32>>) -> ()
    hlcf.yield
  } else {
    hlcf.yield
  }
  %p = kgen.call @helper(%sign) : (!kgen.scalar<f32>) -> !kgen.scalar<f32>
  hlcf.return %p : !kgen.scalar<f32>
}

kgen.func export @t_minus() -> !kgen.scalar<f32> {
  %c = kgen.param.constant: !kgen.scalar<f32> = <#kgen<simd "-1.0">>
  %h = kgen.param.constant: !kgen.scalar<f32> = <#kgen<simd "0.5">>
  %r = kgen.call @fft2_like(%c) : (!kgen.scalar<f32>) -> !kgen.scalar<f32>
  %r2 = kgen.call @helper(%h) : (!kgen.scalar<f32>) -> !kgen.scalar<f32>
  %sum = pop.add %r, %r2 : !kgen.scalar<f32>
  hlcf.return %sum : !kgen.scalar<f32>
}

kgen.func export @t_plus() -> !kgen.scalar<f32> {
  %c = kgen.param.constant: !kgen.scalar<f32> = <#kgen<simd "1.0">>
  %h = kgen.param.constant: !kgen.scalar<f32> = <#kgen<simd "0.6">>
  %r = kgen.call @fft2_like(%c) : (!kgen.scalar<f32>) -> !kgen.scalar<f32>
  %r2 = kgen.call @helper(%h) : (!kgen.scalar<f32>) -> !kgen.scalar<f32>
  %sum = pop.add %r, %r2 : !kgen.scalar<f32>
  hlcf.return %sum : !kgen.scalar<f32>
}

kgen.func export @t_plus_last() -> !kgen.scalar<f32> {
  %c = kgen.param.constant: !kgen.scalar<f32> = <#kgen<simd "1.0">>
  %h = kgen.param.constant: !kgen.scalar<f32> = <#kgen<simd "0.7">>
  %r = kgen.call @fft2_like(%c) : (!kgen.scalar<f32>) -> !kgen.scalar<f32>
  %r2 = kgen.call @helper(%h) : (!kgen.scalar<f32>) -> !kgen.scalar<f32>
  %sum = pop.add %r, %r2 : !kgen.scalar<f32>
  hlcf.return %sum : !kgen.scalar<f32>
}
