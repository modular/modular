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
; Rule 8 matches only the libc heap functions: next to them, any other
; external declaration with a pointer in its signature still hits rejection 6,
; and only that call is reported.
;
; ===----------------------------------------------------------------------=== ;

; RUN: not kgen-llvm-opt -O0 -S %s -o /dev/null 2>&1 | FileCheck %s

target triple = "spirv64-unknown-unknown"

declare ptr @malloc(i64)
declare void @free(ptr)
declare void @opaque(ptr)

; CHECK: spirv-addrspace: f: call void @opaque(ptr %m): call to external function @opaque with a pointer in its signature is not supported
; CHECK: LLVM ERROR: spirv-addrspace: 1 construct(s)
define void @f() {
  %m = call ptr @malloc(i64 16)
  call void @opaque(ptr %m)
  call void @free(ptr %m)
  ret void
}
