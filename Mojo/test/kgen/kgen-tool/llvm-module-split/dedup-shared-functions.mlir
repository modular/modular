// RUN: llvm-module-split --dedup-shared-functions %s | FileCheck %s --implicit-check-not='define{{.*}}@shared'
// RUN: llvm-module-split --dedup-shared-functions --passes=inline %s | FileCheck %s --check-prefix=INLINE --implicit-check-not='define{{.*}}@shared'

// With --dedup-shared-functions, a function that several slices define comes
// only from the highest-numbered slice that still defines it after --passes.
// The other slices drop the part that defines it.

// Each export gets a slice with a copy of @shared. Without --passes, slice 2
// emits @shared.

// CHECK-LABEL: [LLVM Module Split: submodule 0, part 1]
// CHECK: declare void @shared(ptr)
// CHECK-LABEL: [LLVM Module Split: submodule 1, part 1]
// CHECK: declare void @shared(ptr)
// CHECK-LABEL: [LLVM Module Split: submodule 2, part 0]
// CHECK: define weak dso_local void @shared(ptr

// @shared has `no_inline`, so slices 0 and 1 keep their copies. The
// `always_inline` call in @a2 overrides `no_inline`. The inliner inlines
// @shared into @a2 and deletes the copy in slice 2, so slice 1 emits @shared.

// INLINE-LABEL: [LLVM Module Split: submodule 0, part 1]
// INLINE: declare void @shared(ptr)
// INLINE-LABEL: [LLVM Module Split: submodule 1, part 0]
// INLINE: define weak dso_local void @shared(ptr
// INLINE-LABEL: [LLVM Module Split: submodule 2]
// INLINE: define void @a2
// INLINE-NEXT: store volatile

llvm.func internal @shared(%p: !llvm.ptr) attributes {no_inline} {
  %0 = llvm.mlir.constant(0 : i32) : i32
  llvm.store volatile %0, %p : i32, !llvm.ptr
  llvm.return
}

llvm.func @a0(%p: !llvm.ptr) {
  llvm.call @shared(%p) : (!llvm.ptr) -> ()
  llvm.return
}

llvm.func @a1(%p: !llvm.ptr) {
  llvm.call @shared(%p) : (!llvm.ptr) -> ()
  llvm.return
}

llvm.func @a2(%p: !llvm.ptr) {
  llvm.call @shared(%p) {always_inline} : (!llvm.ptr) -> ()
  llvm.return
}
