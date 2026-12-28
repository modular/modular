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
; Rule 5: direct calls take the remapped callee; overloaded intrinsics with
; pointer operands are re-declared for the mapped types, including when the
; mapped name is the one a Mojo CONSTANT (4) overload had before the map;
; pointer-free external calls such as the barrier are untouched and keep
; `convergent`.
;
; ===----------------------------------------------------------------------=== ;

; RUN: kgen-llvm-opt -O0 -S %s 2>/dev/null | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK: declare void @_Z7barrierj(i32) #[[CONV:[0-9]+]]
declare void @_Z7barrierj(i32) convergent

; CHECK-LABEL: define internal void @callee(ptr addrspace(4) %p)
define internal void @callee(ptr %p) {
  ret void
}

; CHECK-LABEL: define void @caller(ptr addrspace(4) %d, ptr addrspace(4) %s, ptr addrspace(2) %c, i64 %n)
; CHECK:       call void @callee(ptr addrspace(4) %d)
; CHECK-NEXT:  call void @llvm.memcpy.p4.p4.i64(ptr addrspace(4) %d, ptr addrspace(4) %s, i64 %n, i1 false)
; CHECK-NEXT:  call void @llvm.memcpy.p2.p2.i64(ptr addrspace(2) %c, ptr addrspace(2) %c, i64 %n, i1 false)
; CHECK-NEXT:  call void @llvm.memset.p4.i64(ptr addrspace(4) %d, i8 0, i64 %n, i1 false)
; CHECK-NEXT:  %m = call ptr addrspace(4) @llvm.ptrmask.p4.i64(ptr addrspace(4) %d, i64 -16)
; CHECK-NEXT:  call void @_Z7barrierj(i32 3) #[[CONV]]
define void @caller(ptr %d, ptr %s, ptr addrspace(4) %c, i64 %n) {
  call void @callee(ptr %d)
  call void @llvm.memcpy.p0.p0.i64(ptr %d, ptr %s, i64 %n, i1 false)
  call void @llvm.memcpy.p4.p4.i64(ptr addrspace(4) %c, ptr addrspace(4) %c, i64 %n, i1 false)
  call void @llvm.memset.p0.i64(ptr %d, i8 0, i64 %n, i1 false)
  %m = call ptr @llvm.ptrmask.p0.i64(ptr %d, i64 -16)
  call void @_Z7barrierj(i32 3) convergent
  ret void
}

; CHECK-NOT: .p0.
; CHECK: attributes #[[CONV]] = { convergent }
