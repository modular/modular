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
; Rule 6: casts are checked after the map. Mojo's LOCAL pattern (alloca, then
; a cast to 5) folds back to the alloca; a cast between Generic and a specific
; space stays, in instructions and in constants.
;
; ===----------------------------------------------------------------------=== ;

; RUN: kgen-llvm-opt -O0 -S %s 2>/dev/null | FileCheck %s

target triple = "spirv64-unknown-unknown"

@smem = internal addrspace(3) global [4 x float] undef

; CHECK-LABEL: define void @local()
; CHECK-NEXT:  %a = alloca float
; CHECK-NEXT:  store float 1.000000e+00, ptr %a
; CHECK-NEXT:  ret void
define void @local() {
  %a = alloca float
  %l = addrspacecast ptr %a to ptr addrspace(5)
  store float 1.0, ptr addrspace(5) %l
  ret void
}

; CHECK-LABEL: define ptr addrspace(1) @kept(ptr addrspace(3) %s, ptr addrspace(4) %g)
; CHECK-NEXT:  %toGeneric = addrspacecast ptr addrspace(3) %s to ptr addrspace(4)
; CHECK-NEXT:  %toGlobal = addrspacecast ptr addrspace(4) %g to ptr addrspace(1)
; CHECK-NEXT:  store ptr addrspace(4) addrspacecast (ptr addrspace(3) @smem to ptr addrspace(4)), ptr addrspace(4) %toGeneric
; CHECK-NEXT:  ret ptr addrspace(1) %toGlobal
define ptr addrspace(1) @kept(ptr addrspace(3) %s, ptr %g) {
  %toGeneric = addrspacecast ptr addrspace(3) %s to ptr
  %toGlobal = addrspacecast ptr %g to ptr addrspace(1)
  store ptr addrspacecast (ptr addrspace(3) @smem to ptr), ptr %toGeneric
  ret ptr addrspace(1) %toGlobal
}

; A round trip through a non-alloca value folds too.
; CHECK-LABEL: define void @chain(ptr addrspace(4) %p)
; CHECK-NEXT:  store float 2.000000e+00, ptr addrspace(4) %p
; CHECK-NEXT:  ret void
define void @chain(ptr %p) {
  %l = addrspacecast ptr %p to ptr addrspace(5)
  %g = addrspacecast ptr addrspace(5) %l to ptr
  store float 2.0, ptr %g
  ret void
}

; The outer cast comes first in layout order and the inner one after it;
; folding the outer one erases the inner one before the walk reaches it.
; CHECK-LABEL: define void @layout(ptr addrspace(4) %p)
; CHECK:       use:
; CHECK-NEXT:  store float 3.000000e+00, ptr addrspace(4) %p
; CHECK:       def:
; CHECK-NEXT:  br label %use
; CHECK-NOT:   addrspacecast
define void @layout(ptr %p) {
entry:
  br label %def
use:
  %g = addrspacecast ptr addrspace(5) %l to ptr
  store float 3.0, ptr %g
  ret void
def:
  %l = addrspacecast ptr %p to ptr addrspace(5)
  br label %use
}
