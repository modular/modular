//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

#ifndef KGEN_LIB_TARGET_OPENCL_SPIRVTARGETS_H
#define KGEN_LIB_TARGET_OPENCL_SPIRVTARGETS_H

#include "llvm/Support/Compiler.h"

// SPIR-V is an optional LLVM target, so TargetSelect.h, which declares these
// through Targets.def, does not. On an LLVM bump, compare them with their
// definitions in llvm/lib/Target/SPIRV: a changed signature still links.
extern "C" {
LLVM_ABI void LLVMInitializeSPIRVTargetInfo();
LLVM_ABI void LLVMInitializeSPIRVTarget();
LLVM_ABI void LLVMInitializeSPIRVTargetMC();
LLVM_ABI void LLVMInitializeSPIRVAsmPrinter();
}

namespace M::KGEN {

/// Registers LLVM's SPIR-V targets (spirv, spirv32, spirv64) with the
/// process's TargetRegistry. Callers run it once: the plugin through its
/// InitGate, spirv-llc from main.
inline void registerSPIRVTargets() {
  LLVMInitializeSPIRVTargetInfo();
  LLVMInitializeSPIRVTarget();
  LLVMInitializeSPIRVTargetMC();
  LLVMInitializeSPIRVAsmPrinter();
}

} // namespace M::KGEN

#endif // KGEN_LIB_TARGET_OPENCL_SPIRVTARGETS_H
