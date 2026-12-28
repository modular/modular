; ===----------------------------------------------------------------------=== ;
; Copyright (c) 2026, Modular Inc. All rights reserved.
;
; Licensed under the MAX License:
; https://modular.com/legal/max-license
;
; Unless required by applicable law or agreed to in writing, software
; distributed under the License is distributed on an "AS IS" BASIS,
; WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
; See the License for the specific language governing permissions and
; limitations under the License.
; ===----------------------------------------------------------------------=== ;
;
; Rule 8: the device has no heap. A call to an external `malloc`,
; `aligned_alloc`, `calloc` or `realloc` becomes a trap and `unreachable`,
; which rule 9 lowers to a volatile store to the Generic null pointer, a call to an external `free` is deleted, and the declarations
; go. rule8-heap-calls-reject.ll shows that any other external declaration
; with a pointer still hits rejection 6.
;
; ===----------------------------------------------------------------------=== ;

; RUN: kgen-llvm-opt -O0 -S %s 2>/dev/null | FileCheck %s

target triple = "spirv64-unknown-unknown"

declare ptr @malloc(i64)
declare ptr @aligned_alloc(i64, i64)
declare ptr @calloc(i64, i64)
declare ptr @realloc(ptr, i64)
declare void @free(ptr)

; CHECK-LABEL: define void @message(i1 %bad)
; CHECK:       fail:
; CHECK-NEXT:    store volatile i8 0, ptr addrspace(4) null, align 1
; CHECK-NEXT:    unreachable
; CHECK:       ok:
; CHECK-NEXT:    ret void
define void @message(i1 %bad) {
entry:
  br i1 %bad, label %fail, label %ok
fail:
  %m = call ptr @malloc(i64 16)
  store i8 0, ptr %m
  call void @free(ptr %m)
  br label %ok
ok:
  ret void
}

; CHECK-LABEL: define void @others()
; CHECK-NEXT:    store volatile i8 0, ptr addrspace(4) null, align 1
; CHECK-NEXT:    unreachable
define void @others() {
  %a = call ptr @aligned_alloc(i64 16, i64 64)
  %c = call ptr @calloc(i64 4, i64 4)
  %r = call ptr @realloc(ptr %c, i64 32)
  ret void
}

; The trapped block fed a phi; it loses that incoming edge, and the phi left
; with one value folds away.
; CHECK-LABEL: define i64 @phi_successor(i1 %bad)
; CHECK:       big:
; CHECK-NEXT:    store volatile i8 0, ptr addrspace(4) null, align 1
; CHECK-NEXT:    unreachable
; CHECK:       join:
; CHECK-NEXT:    ret i64 1
define i64 @phi_successor(i1 %bad) {
entry:
  br i1 %bad, label %big, label %join
big:
  %m = call ptr @malloc(i64 64)
  br label %join
join:
  %r = phi i64 [ 1, %entry ], [ 2, %big ]
  ret i64 %r
}

; A lone `free` is deleted.
; CHECK-LABEL: define void @keep_out(ptr addrspace(4) %p)
; CHECK-NEXT:    ret void
define void @keep_out(ptr %p) {
  call void @free(ptr %p)
  ret void
}

; CHECK-NOT: @malloc
; CHECK-NOT: @aligned_alloc
; CHECK-NOT: @calloc
; CHECK-NOT: @realloc
; CHECK-NOT: @free
; CHECK-NOT: @llvm.trap

