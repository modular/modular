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
; Rule 9: the SPIR-V backend emits nothing for `llvm.trap`, so the pass lowers
; `llvm.trap`, `llvm.debugtrap` and `llvm.ubsantrap` to a volatile store to
; the Generic null pointer, which faults on the device, followed by
; `unreachable`. Code after the trap in its block is dropped, and so are blocks
; only it reached. Rule 8's heap traps take the same path.
;
; ===----------------------------------------------------------------------=== ;

; RUN: kgen-llvm-opt -O0 -S %s 2>/dev/null | FileCheck %s

target triple = "spirv64-unknown-unknown"

declare ptr @malloc(i64)

; CHECK-LABEL: define void @abort_path(i1 %bad)
; CHECK:       fail:
; CHECK-NEXT:    store volatile i8 0, ptr addrspace(4) null, align 1
; CHECK-NEXT:    unreachable
; CHECK:       ok:
; CHECK-NEXT:    ret void
define void @abort_path(i1 %bad) {
entry:
  br i1 %bad, label %fail, label %ok
fail:
  call void @llvm.trap()
  unreachable
ok:
  ret void
}

; A trap without a following `unreachable` gets one; the rest of the block
; and the block it branched to are dropped.
; CHECK-LABEL: define void @no_unreachable(ptr addrspace(4) %p)
; CHECK-NEXT:    store volatile i8 0, ptr addrspace(4) null, align 1
; CHECK-NEXT:    unreachable
; CHECK-NEXT:  }
define void @no_unreachable(ptr %p) {
  call void @llvm.debugtrap()
  store i32 1, ptr %p
  br label %after
after:
  ret void
}

; CHECK-LABEL: define void @ubsan()
; CHECK-NEXT:    store volatile i8 0, ptr addrspace(4) null, align 1
; CHECK-NEXT:    unreachable
define void @ubsan() {
  call void @llvm.ubsantrap(i8 3)
  unreachable
}

; CHECK-LABEL: define void @heap()
; CHECK-NEXT:    store volatile i8 0, ptr addrspace(4) null, align 1
; CHECK-NEXT:    unreachable
define void @heap() {
  %m = call ptr @malloc(i64 8)
  ret void
}

; CHECK-NOT: @llvm.trap
; CHECK-NOT: @llvm.debugtrap
; CHECK-NOT: @llvm.ubsantrap
