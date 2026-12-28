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
; Checks that loading the plugin registers LLVM's SPIR-V target with the host.
; SPIR-V is an optional LLVM target, so libLLVM alone cannot build a spirv64
; TargetMachine. kgen-llvm-opt then warns and leaves the module without a
; datalayout. With the plugin it infers the SPIR-V datalayout. The second run
; points MODULAR_COMPILER_PLUGINS at a file that does not exist, which loads no
; plugin. An empty or unset variable would fall back to modular.cfg or a
; default plugin name instead.
;
; ===----------------------------------------------------------------------=== ;

; RUN: kgen-llvm-opt -passes=verify -S %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=PLUGIN \
; RUN:       --implicit-check-not=warning --implicit-check-not=WARNING
; RUN: env MODULAR_COMPILER_PLUGINS=%t.no-such-plugin \
; RUN:   kgen-llvm-opt -passes=verify -S %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=NOPLUGIN

; PLUGIN: target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"

; NOPLUGIN: warning: failed to infer data layout: unable to get target for 'spirv64-unknown-unknown'
; NOPLUGIN-NOT: target datalayout

target triple = "spirv64-unknown-unknown"

define spir_kernel void @k(ptr addrspace(1) %p) {
  ret void
}
