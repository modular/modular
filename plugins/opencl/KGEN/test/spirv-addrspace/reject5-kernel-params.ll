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
; Rejection 5: a kernel parameter that is SHARED, CONSTANT or LOCAL, or that is
; passed in memory (byval or byref); and a by-value aggregate holding a SHARED,
; CONSTANT or LOCAL pointer, or a vector of pointers.
;
; ===----------------------------------------------------------------------=== ;

; RUN: not kgen-llvm-opt -O0 -S %s -o /dev/null 2>&1 | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK: spirv-addrspace: k: %s: SHARED (3) kernel parameter is not supported until dynamic shared memory is designed
; CHECK: spirv-addrspace: k: %c: CONSTANT (4) kernel parameter is not supported
; CHECK: spirv-addrspace: k: %l: LOCAL (5) kernel parameter is not supported
; CHECK: spirv-addrspace: k: %v: kernel parameter passed by value in memory (byval or byref) is not supported
; CHECK: spirv-addrspace: k: %r: kernel parameter passed by value in memory (byval or byref) is not supported
; CHECK: spirv-addrspace: k: %as: SHARED (3) pointer in a by-value kernel parameter is not supported until dynamic shared memory is designed
; CHECK: spirv-addrspace: k: %ac: CONSTANT (4) pointer in a by-value kernel parameter is not supported
; CHECK: spirv-addrspace: k: %al: LOCAL (5) pointer in a by-value kernel parameter is not supported
; CHECK: spirv-addrspace: k: %vp: vector of pointers kernel parameter is not supported
; CHECK: LLVM ERROR: spirv-addrspace: 9 construct(s)
%agg = type { ptr, i64 }
define spir_kernel void @k(ptr addrspace(3) %s, ptr addrspace(4) %c, ptr addrspace(5) %l, ptr byval(%agg) %v, ptr byref(%agg) %r, ptr %ok,
                           { i32, ptr addrspace(3) } %as, [2 x ptr addrspace(4)] %ac,
                           { { ptr addrspace(5) } } %al, <2 x ptr> %vp,
                           { i32, ptr } %aok) {
  ret void
}
