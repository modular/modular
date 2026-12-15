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
; out[i] = in[i] * table[i % 8] for i < n, with every access going through a
; Generic pointer and the table a program-scope CrossWorkgroup constant. This
; is the shape the address-space pass produces for Mojo device code.
target triple = "spirv64-unknown-unknown"

@table = internal addrspace(1) constant [8 x float]
    [float 1.0, float 2.0, float 3.0, float 4.0,
     float 5.0, float 6.0, float 7.0, float 8.0], align 4

declare spir_func i64 @_Z13get_global_idj(i32)

define internal float @scale(ptr addrspace(4) %p, i64 %i) {
entry:
  %pi = getelementptr inbounds float, ptr addrspace(4) %p, i64 %i
  %v = load float, ptr addrspace(4) %pi, align 4
  ret float %v
}

define spir_kernel void @gentab(ptr addrspace(1) %in, ptr addrspace(1) %out,
                                i64 %n) {
entry:
  %i = call spir_func i64 @_Z13get_global_idj(i32 0)
  %inbounds = icmp ult i64 %i, %n
  br i1 %inbounds, label %body, label %exit
body:
  %in.g = addrspacecast ptr addrspace(1) %in to ptr addrspace(4)
  %x = call float @scale(ptr addrspace(4) %in.g, i64 %i)
  %k = urem i64 %i, 8
  %t = call float @scale(
      ptr addrspace(4) addrspacecast (ptr addrspace(1) @table
                                      to ptr addrspace(4)),
      i64 %k)
  %r = fmul float %x, %t
  %out.g = addrspacecast ptr addrspace(1) %out to ptr addrspace(4)
  %po = getelementptr inbounds float, ptr addrspace(4) %out.g, i64 %i
  store float %r, ptr addrspace(4) %po, align 4
  br label %exit
exit:
  ret void
}
