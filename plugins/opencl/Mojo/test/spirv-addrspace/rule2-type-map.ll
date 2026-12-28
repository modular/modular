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
; Rule 2: one total type map, 0 -> 4, 1 -> 1, 3 -> 3, 4 -> 2, 5 -> 0, applied to
; signatures, identified and literal structs, arrays, vectors of pointers,
; allocated types, GEP source types and constants.
;
; ===----------------------------------------------------------------------=== ;

; RUN: kgen-llvm-opt -O0 -S %s 2>/dev/null | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK-DAG: %pair.spv = type { ptr addrspace(4), ptr addrspace(1), i64 }
; CHECK-DAG: %plain = type { i32, i64 }
%pair = type { ptr, ptr addrspace(1), i64 }
%plain = type { i32, i64 }

; CHECK-LABEL: define internal ptr addrspace(4) @sig(ptr addrspace(4) %g, ptr addrspace(1) %cw, ptr addrspace(3) %wg, ptr addrspace(2) %uc, ptr %fn)
define internal ptr @sig(ptr %g, ptr addrspace(1) %cw, ptr addrspace(3) %wg, ptr addrspace(4) %uc, ptr addrspace(5) %fn) {
  ret ptr %g
}

; CHECK-LABEL: define internal { ptr addrspace(4), [2 x ptr addrspace(3)] } @nested(%pair.spv %s, <2 x ptr addrspace(4)> %v, %plain %q)
define internal { ptr, [2 x ptr addrspace(3)] } @nested(%pair %s, <2 x ptr> %v, %plain %q) {
  ret { ptr, [2 x ptr addrspace(3)] } poison
}

; A pointer kept in a local slot: the slot's allocated type is mapped, the
; slot itself stays in Function storage.
; CHECK-LABEL: define internal ptr addrspace(4) @slot(ptr addrspace(4) %p)
; CHECK:       %slot = alloca ptr addrspace(4)
; CHECK-NEXT:  %slot.g = addrspacecast ptr %slot to ptr addrspace(4)
; CHECK-NEXT:  store ptr addrspace(4) %p, ptr addrspace(4) %slot.g
; CHECK-NEXT:  %f = getelementptr %pair.spv, ptr addrspace(4) %p, i64 0, i32 1
; CHECK-NEXT:  %r = load ptr addrspace(4), ptr addrspace(4) %slot.g
; CHECK-NEXT:  ret ptr addrspace(4) %r
define internal ptr @slot(ptr %p) {
  %slot = alloca ptr
  store ptr %p, ptr %slot
  %f = getelementptr %pair, ptr %p, i64 0, i32 1
  %r = load ptr, ptr %slot
  ret ptr %r
}

; A pointer loaded from a LOCAL (5) pointer is Function storage after the map.
; CHECK-LABEL: define internal float @local(ptr addrspace(4) %pp)
; CHECK:       %l = load ptr, ptr addrspace(4) %pp
; CHECK-NEXT:  %v = load float, ptr %l
define internal float @local(ptr %pp) {
  %l = load ptr addrspace(5), ptr %pp
  %v = load float, ptr addrspace(5) %l
  ret float %v
}

; Constants are rebuilt with the mapped types.
; CHECK-LABEL: define internal ptr addrspace(4) @consts()
; CHECK:       store ptr addrspace(4) null, ptr addrspace(4) null
; CHECK-NEXT:  ret ptr addrspace(4) poison
define internal ptr @consts() {
  store ptr null, ptr null
  ret ptr poison
}
