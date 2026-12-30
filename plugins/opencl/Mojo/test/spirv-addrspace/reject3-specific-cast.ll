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
; Rejection 3: a cast between two specific spaces (Workgroup, CrossWorkgroup,
; Function) would go through Generic and always produce null.
;
; ===----------------------------------------------------------------------=== ;

; RUN: not kgen-llvm-opt -O0 -S %s -o /dev/null 2>&1 | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK: spirv-addrspace: f: %a: cast between address spaces 3 and 1 maps to a cast between two specific SPIR-V spaces, which is always null
; CHECK: spirv-addrspace: f: %b: cast between address spaces 1 and 5 maps to a cast between two specific SPIR-V spaces, which is always null
; CHECK: LLVM ERROR: spirv-addrspace: 2 construct(s)
define void @f(ptr addrspace(3) %s, ptr addrspace(1) %g) {
  %a = addrspacecast ptr addrspace(3) %s to ptr addrspace(1)
  %b = addrspacecast ptr addrspace(1) %g to ptr addrspace(5)
  ret void
}
