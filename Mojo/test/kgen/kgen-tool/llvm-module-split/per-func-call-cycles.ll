; RUN: llvm-module-split --per-func %s | FileCheck %s

; @walk and @back call each other, and @walk reads a private constant. The
; submodule of @walk holds the constant, and the submodule of @back declares
; @walk. Related to https://github.com/modular/modular/issues/7707.

; CHECK-LABEL: [LLVM Module Split: submodule 0]
; CHECK-DAG: @walk.table = {{.*}}constant
; CHECK-DAG: define {{.*}}@walk(
; CHECK-LABEL: [LLVM Module Split: submodule 1]
; CHECK-DAG: define {{.*}}@back(
; CHECK-DAG: declare {{.*}}@walk(
; CHECK-LABEL: [LLVM Module Split: submodule 2]
; CHECK: define {{.*}}@leaf_a(
; CHECK-LABEL: [LLVM Module Split: submodule 3]
; CHECK: define {{.*}}@leaf_b(

@walk.table = private unnamed_addr constant [4 x i64] [i64 1, i64 2, i64 3, i64 4]

define internal i64 @walk(i64 %n) {
  %p = getelementptr [4 x i64], ptr @walk.table, i64 0, i64 %n
  %t = load i64, ptr %p
  %x = call i64 @back(i64 %t)
  %y = call i64 @leaf_a(i64 %x)
  %z = call i64 @leaf_b(i64 %y)
  ret i64 %z
}

define internal i64 @back(i64 %n) {
  %r = call i64 @walk(i64 %n)
  ret i64 %r
}

define internal i64 @leaf_a(i64 %n) {
  %r = add i64 %n, 1
  ret i64 %r
}

define internal i64 @leaf_b(i64 %n) {
  %r = add i64 %n, 2
  ret i64 %r
}
