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
; Rejection 1: a pointer in a space outside the map (2, 6 and up, including
; SHARED_CLUSTER 7 and BUFFER_RESOURCE 8) is rejected wherever it appears, and
; every problem is reported before the fatal error.
;
; ===----------------------------------------------------------------------=== ;

; RUN: not kgen-llvm-opt -O0 -S %s -o /dev/null 2>&1 | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK-DAG: spirv-addrspace: f: %c: pointer in address space 7 has no SPIR-V mapping
; CHECK-DAG: spirv-addrspace: f: %b: pointer in address space 8 has no SPIR-V mapping
; CHECK-DAG: spirv-addrspace: g: %p: pointer in address space 2 has no SPIR-V mapping
; CHECK: LLVM ERROR: spirv-addrspace: 3 construct(s) cannot be mapped to SPIR-V address spaces
define void @f(ptr addrspace(7) %c, ptr addrspace(8) %b) {
  ret void
}
define void @g(i64 %i) {
  %p = inttoptr i64 %i to ptr addrspace(2)
  ret void
}
