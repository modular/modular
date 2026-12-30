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
; Rejection 7: indirect calls, the address of a function used as data, and
; inline assembly with pointer operands.
;
; ===----------------------------------------------------------------------=== ;

; RUN: not kgen-llvm-opt -O0 -S %s -o /dev/null 2>&1 | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK: spirv-addrspace: f: %r: address of function @g used as data is not supported
; CHECK: spirv-addrspace: f: call void %fp(): indirect call is not supported
; CHECK: spirv-addrspace: f: call void asm sideeffect "", "r"(ptr %p): inline assembly with pointer operands is not supported
; CHECK: LLVM ERROR: spirv-addrspace: 3 construct(s)
define void @g() {
  ret void
}
define void @f(ptr %fp, ptr %p) {
  %r = ptrtoint ptr @g to i64
  call void %fp()
  call void asm sideeffect "", "r"(ptr %p)
  call void asm sideeffect "", "r"(i64 %r)
  ret void
}
