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
; Rejection 4: inttoptr is allowed only to Generic, CrossWorkgroup or Workgroup
; after the map.
;
; ===----------------------------------------------------------------------=== ;

; RUN: not kgen-llvm-opt -O0 -S %s -o /dev/null 2>&1 | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK: spirv-addrspace: f: %c: inttoptr to address space 4 is not supported
; CHECK: spirv-addrspace: f: %l: inttoptr to address space 5 is not supported
; CHECK-NOT: spirv-addrspace: f: %{{g|w|s}}:
; CHECK: LLVM ERROR: spirv-addrspace: 2 construct(s)
define void @f(i64 %i) {
  %g = inttoptr i64 %i to ptr
  %w = inttoptr i64 %i to ptr addrspace(1)
  %s = inttoptr i64 %i to ptr addrspace(3)
  %c = inttoptr i64 %i to ptr addrspace(4)
  %l = inttoptr i64 %i to ptr addrspace(5)
  ret void
}
