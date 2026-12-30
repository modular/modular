; Test that the LLVM 17 bitcode writer drops the nuw and nsw flags of trunc on
; the Apple AIR/Metal path. LLVM 19 added these flags, and the Metal reader
; does not accept them.

; RUN: kgen-llvm-opt --disable-optimization-passes %s -o %t.air
; RUN: xcrun -sdk macosx air-objdump --disassemble %t.air | FileCheck %s

; REQUIRES: system-darwin, air-objdump

target triple = "air64-apple-macosx"

; CHECK-LABEL: define {{.*}} @load_bool
; CHECK: %[[BYTE:.*]] = load i8
; CHECK-NEXT: trunc i8 %[[BYTE]] to i1
define i1 @load_bool(ptr %p) {
  %b = load i8, ptr %p, align 1, !range !0
  %r = trunc nuw i8 %b to i1
  ret i1 %r
}

; CHECK-LABEL: define {{.*}} @trunc_nsw
; CHECK: trunc i32 %{{.*}} to i16
define i16 @trunc_nsw(i32 %x) {
  %r = trunc nuw nsw i32 %x to i16
  ret i16 %r
}

!0 = !{i8 0, i8 2}
