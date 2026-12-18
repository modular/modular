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
; Rejection 2: a cast to or from UniformConstant (Mojo CONSTANT, 4) other than
; to itself has no lowering in the backend.
;
; ===----------------------------------------------------------------------=== ;

; RUN: not kgen-llvm-opt -O0 -S %s -o /dev/null 2>&1 | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK: spirv-addrspace: f: %g: cast between address spaces 4 and 0 involves UniformConstant, which casts to no other space
; CHECK: spirv-addrspace: f: %c: cast between address spaces 1 and 4 involves UniformConstant, which casts to no other space
; CHECK: LLVM ERROR: spirv-addrspace: 2 construct(s)
define void @f(ptr addrspace(4) %k, ptr addrspace(1) %w) {
  %g = addrspacecast ptr addrspace(4) %k to ptr
  %c = addrspacecast ptr addrspace(1) %w to ptr addrspace(4)
  ret void
}
