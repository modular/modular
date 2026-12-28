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
; Rejection 6: a call to an external declaration whose signature has a
; pointer, since OpenCL builtins encode the address space in the mangled name.
; The libc heap functions are rule 8 instead (rule8-heap-calls.ll).
; Pointer-free builtins such as the barrier and the id queries pass.
;
; ===----------------------------------------------------------------------=== ;

; RUN: not kgen-llvm-opt -O0 -S %s -o /dev/null 2>&1 | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK: spirv-addrspace: k: %m: call to external function @make_buffer with a pointer in its signature is not supported: OpenCL builtins encode the address space in the mangled name
; CHECK: spirv-addrspace: k: {{.*}}call i32 (ptr, ...) @printf(ptr %f): call to external function @printf with a pointer in its signature is not supported
; CHECK-NOT: _Z7barrierj
; CHECK-NOT: _Z12get_local_idj
; CHECK: LLVM ERROR: spirv-addrspace: 2 construct(s)
declare ptr @make_buffer(i64)
declare i32 @printf(ptr, ...)
declare void @_Z7barrierj(i32)
declare i64 @_Z12get_local_idj(i32)
define spir_kernel void @k(ptr %f) {
  %m = call ptr @make_buffer(i64 4)
  call i32 (ptr, ...) @printf(ptr %f)
  call void @_Z7barrierj(i32 3)
  %t = call i64 @_Z12get_local_idj(i32 0)
  ret void
}
