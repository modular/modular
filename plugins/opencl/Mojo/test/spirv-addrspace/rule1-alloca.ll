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
; Rule 1: an alloca stays in Function storage (0) and one cast to Generic (4)
; replaces its uses, except the lifetime markers, which keep the alloca and the
; `.p0` declaration. An escaped local reaches a helper as a Generic pointer.
; -O0 runs the pass through the backend's start-of-pipeline hook; nothing here
; is always-inline.
;
; ===----------------------------------------------------------------------=== ;

; RUN: kgen-llvm-opt -O0 -S %s 2>/dev/null | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK-LABEL: define internal void @fill(ptr addrspace(4) %p, i64 %n)
define internal void @fill(ptr %p, i64 %n) {
  store float 1.0, ptr %p
  ret void
}

; CHECK-LABEL: define void @esc(
; CHECK:       %arr = alloca [8 x float], align 4
; CHECK-NEXT:  %arr.g = addrspacecast ptr %arr to ptr addrspace(4)
; CHECK-NEXT:  call void @llvm.lifetime.start.p0(ptr %arr)
; CHECK-NEXT:  call void @fill(ptr addrspace(4) %arr.g, i64 8)
; CHECK-NEXT:  %x = load float, ptr addrspace(4) %arr.g
; CHECK-NEXT:  call void @llvm.lifetime.end.p0(ptr %arr)
define void @esc(i64 %k) {
  %arr = alloca [8 x float], align 4
  call void @llvm.lifetime.start.p0(ptr %arr)
  call void @fill(ptr %arr, i64 8)
  %x = load float, ptr %arr
  call void @llvm.lifetime.end.p0(ptr %arr)
  ret void
}

; CHECK-NOT: alloca {{.*}} addrspace(
; CHECK-NOT: lifetime.{{start|end}}.p4
