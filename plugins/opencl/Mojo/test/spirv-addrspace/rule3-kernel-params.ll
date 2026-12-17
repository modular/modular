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
; Rule 3: in a `spir_kernel`, a Mojo generic (0) pointer parameter becomes
; CrossWorkgroup (1) and an entry cast to Generic replaces its uses; a GLOBAL
; (1) parameter and a scalar keep their types, and parameter attributes stay.
;
; ===----------------------------------------------------------------------=== ;

; RUN: kgen-llvm-opt -O0 -S %s 2>/dev/null | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK-LABEL: define spir_kernel void @vadd(ptr addrspace(1) noalias %a.cw, ptr addrspace(1) %b, i64 %n)
; CHECK-NEXT:  entry:
; CHECK-NEXT:  %a = addrspacecast ptr addrspace(1) %a.cw to ptr addrspace(4)
; CHECK-NEXT:  %pa = getelementptr float, ptr addrspace(4) %a, i64 %n
; CHECK-NEXT:  %x = load float, ptr addrspace(4) %pa
; CHECK-NEXT:  %pb = getelementptr float, ptr addrspace(1) %b, i64 %n
; CHECK-NEXT:  store float %x, ptr addrspace(1) %pb
define spir_kernel void @vadd(ptr noalias %a, ptr addrspace(1) %b, i64 %n) {
entry:
  %pa = getelementptr float, ptr %a, i64 %n
  %x = load float, ptr %pa
  %pb = getelementptr float, ptr addrspace(1) %b, i64 %n
  store float %x, ptr addrspace(1) %pb
  ret void
}

; A function without the kernel convention is a helper: Generic parameters.
; CHECK-LABEL: define void @helper(ptr addrspace(4) %a)
define void @helper(ptr %a) {
  ret void
}
