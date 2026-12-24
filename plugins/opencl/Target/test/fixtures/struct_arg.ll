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
; Kernels that take a struct by value, as the address-space pass leaves a Mojo
; struct argument: one of two floats, and one holding an i32 and a
; CrossWorkgroup pointer that the kernel stores through.
;
; ===----------------------------------------------------------------------=== ;

target triple = "spirv64-unknown-unknown"

; out[0] = s.0, out[1] = s.1
define spir_kernel void @struct_pair(ptr addrspace(1) %out, { float, float } %s) {
entry:
  %x = extractvalue { float, float } %s, 0
  %y = extractvalue { float, float } %s, 1
  store float %x, ptr addrspace(1) %out, align 4
  %p1 = getelementptr inbounds float, ptr addrspace(1) %out, i64 1
  store float %y, ptr addrspace(1) %p1, align 4
  ret void
}

; s.1[0] = s.0
define spir_kernel void @struct_ptr({ i32, ptr addrspace(1) } %s) {
entry:
  %v = extractvalue { i32, ptr addrspace(1) } %s, 0
  %p = extractvalue { i32, ptr addrspace(1) } %s, 1
  store i32 %v, ptr addrspace(1) %p, align 4
  ret void
}
