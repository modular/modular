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
; Rule 3 on by-value aggregate kernel parameters: a struct or array of scalars
; keeps its type; a Mojo generic (0) pointer inside one becomes CrossWorkgroup
; (1) in the signature, and the entry rebuilds the value with rule 2's types
; (Generic) for the body; a GLOBAL (1) member keeps its type.
;
; ===----------------------------------------------------------------------=== ;

; RUN: kgen-llvm-opt -O0 -S %s 2>/dev/null | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK-LABEL: define spir_kernel void @pair(ptr addrspace(1) %out.cw, { float, float } %s)
; CHECK-NEXT:  entry:
; CHECK-NEXT:  %out = addrspacecast ptr addrspace(1) %out.cw to ptr addrspace(4)
; CHECK-NEXT:  %x = extractvalue { float, float } %s, 0
define spir_kernel void @pair(ptr %out, { float, float } %s) {
entry:
  %x = extractvalue { float, float } %s, 0
  store float %x, ptr %out
  ret void
}

; CHECK-LABEL: define spir_kernel void @nested({ [2 x i32], { i64, double } } %s, [4 x i16] %a)
define spir_kernel void @nested({ [2 x i32], { i64, double } } %s, [4 x i16] %a) {
  ret void
}

%holder = type { i32, ptr }

; CHECK-LABEL: define spir_kernel void @holder({ i32, ptr addrspace(1) } %h.cw)
; CHECK-NEXT:  entry:
; CHECK-NEXT:  %[[E0:.*]] = extractvalue { i32, ptr addrspace(1) } %h.cw, 0
; CHECK-NEXT:  %[[I0:.*]] = insertvalue %holder.spv poison, i32 %[[E0]], 0
; CHECK-NEXT:  %[[E1:.*]] = extractvalue { i32, ptr addrspace(1) } %h.cw, 1
; CHECK-NEXT:  %[[C1:.*]] = addrspacecast ptr addrspace(1) %[[E1]] to ptr addrspace(4)
; CHECK-NEXT:  %h = insertvalue %holder.spv %[[I0]], ptr addrspace(4) %[[C1]], 1
; CHECK-NEXT:  %v = extractvalue %holder.spv %h, 0
; CHECK-NEXT:  %p = extractvalue %holder.spv %h, 1
; CHECK-NEXT:  store i32 %v, ptr addrspace(4) %p
define spir_kernel void @holder(%holder %h) {
entry:
  %v = extractvalue %holder %h, 0
  %p = extractvalue %holder %h, 1
  store i32 %v, ptr %p
  ret void
}

; A pointer inside an array inside a struct, and a GLOBAL member that keeps
; its space.
; CHECK-LABEL: define spir_kernel void @deep({ [2 x ptr addrspace(1)], ptr addrspace(1) } %d.cw)
; CHECK:       %d = insertvalue { [2 x ptr addrspace(4)], ptr addrspace(1) }
define spir_kernel void @deep({ [2 x ptr], ptr addrspace(1) } %d) {
entry:
  %g = extractvalue { [2 x ptr], ptr addrspace(1) } %d, 1
  store i8 0, ptr addrspace(1) %g
  ret void
}
