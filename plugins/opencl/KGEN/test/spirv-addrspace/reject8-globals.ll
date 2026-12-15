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
; Rejection 8: a mutable address-space-0 global, a CONSTANT (4) global (from
; CONSTANT stack_allocation), and an external global (extern pointer symbol).
; The SHARED (3) global and the address-space-0 constant are accepted.
;
; ===----------------------------------------------------------------------=== ;

; RUN: not kgen-llvm-opt -O0 -S %s -o /dev/null 2>&1 | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK: spirv-addrspace: <module>: @mutable: mutable global in address space 0 is not supported
; CHECK: spirv-addrspace: <module>: @k.c_0: CONSTANT (4) global is not supported: OpenCL kernels cannot write constant memory
; CHECK: spirv-addrspace: <module>: @extern_symbol: external global (extern pointer symbol) is not supported
; CHECK-NOT: @shared
; CHECK-NOT: @table
; CHECK: LLVM ERROR: spirv-addrspace: 3 construct(s)
@mutable = internal global i32 0
@k.c_0 = internal addrspace(4) global [4 x float] undef
@extern_symbol = external global [0 x float]
@shared = internal addrspace(3) global [4 x float] undef
@table = internal constant [2 x i32] [i32 1, i32 2]
