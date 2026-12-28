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
; Constructs SPIR-V device code has no use for are rejected up front:
; `invoke` and `callbr` (no unwinding, no asm goto), `blockaddress` (no
; indirect branch), and the
; special globals whose element types the type map would break
; (`llvm.global_ctors`, `llvm.global_dtors`, `llvm.used`,
; `llvm.compiler.used`).
;
; ===----------------------------------------------------------------------=== ;

; RUN: not kgen-llvm-opt -O0 -S %s -o /dev/null 2>&1 | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK: spirv-addrspace: <module>: @llvm.used: special global is not supported in SPIR-V device code
; CHECK: spirv-addrspace: f: callbr void asm "", "!i"() to label %ok [label %other]: invoke and callbr are not supported
; CHECK: spirv-addrspace: g: %a: blockaddress is not supported
; CHECK: LLVM ERROR: spirv-addrspace: 3 construct(s)
@kept = internal addrspace(1) constant i32 0
@llvm.used = appending global [1 x ptr addrspace(1)] [ptr addrspace(1) @kept], section "llvm.metadata"

define void @f() {
entry:
  callbr void asm "", "!i"() to label %ok [label %other]
ok:
  ret void
other:
  ret void
}

define void @g() {
entry:
  %a = ptrtoint ptr blockaddress(@g, %next) to i64
  br label %next
next:
  ret void
}
