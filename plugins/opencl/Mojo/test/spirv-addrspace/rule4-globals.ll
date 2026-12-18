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
; Rule 4: globals are classified by structure. An address-space-0 constant
; moves to `addrspace(1) constant` and is reached through a constant cast to
; Generic, also from another global's initializer; the SHARED (3) array keeps
; its space and its undef initializer.
;
; ===----------------------------------------------------------------------=== ;

; RUN: kgen-llvm-opt -O0 -S %s 2>/dev/null | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK-DAG: @global_constant = internal addrspace(1) constant [4 x i32] [i32 1, i32 2, i32 3, i32 4], align 16
; CHECK-DAG: @static_string_0 = internal addrspace(1) constant [3 x i8] c"hi\00"
; CHECK-DAG: @table = internal addrspace(1) constant [1 x ptr addrspace(4)] [ptr addrspace(4) addrspacecast (ptr addrspace(1) @global_constant to ptr addrspace(4))]
; CHECK-DAG: @k.smem_0._gpu_shared_mem = internal addrspace(3) global [8 x float] undef
@global_constant = internal constant [4 x i32] [i32 1, i32 2, i32 3, i32 4], align 16
@static_string_0 = internal constant [3 x i8] c"hi\00"
@table = internal constant [1 x ptr] [ptr @global_constant]
@k.smem_0._gpu_shared_mem = internal addrspace(3) global [8 x float] undef

; CHECK-LABEL: define void @k(i64 %i)
; CHECK:       %p = getelementptr [4 x i32], ptr addrspace(4) addrspacecast (ptr addrspace(1) @global_constant to ptr addrspace(4)), i64 0, i64 %i
; CHECK-NEXT:  %v = load i32, ptr addrspace(4) %p
; CHECK-NEXT:  %s = getelementptr float, ptr addrspace(3) @k.smem_0._gpu_shared_mem, i64 %i
; CHECK-NEXT:  store float 0.000000e+00, ptr addrspace(3) %s
; CHECK-NEXT:  %t = load ptr addrspace(4), ptr addrspace(4) addrspacecast (ptr addrspace(1) @table to ptr addrspace(4))
define void @k(i64 %i) {
  %p = getelementptr [4 x i32], ptr @global_constant, i64 0, i64 %i
  %v = load i32, ptr %p
  %s = getelementptr float, ptr addrspace(3) @k.smem_0._gpu_shared_mem, i64 %i
  store float 0.0, ptr addrspace(3) %s
  %t = load ptr, ptr @table
  ret void
}

; CHECK-NOT: = internal constant
