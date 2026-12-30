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
//
// Rewrites Mojo's address spaces into the ones LLVM's SPIR-V backend expects.
// The design and its rules are in plugins/opencl/docs/
// spirv-address-spaces.md; the rule numbers in the implementation refer to it.
//
//===----------------------------------------------------------------------===//

#ifndef OPENCL_MOJO_COMPILER_TARGET_OPENCL_SPIRVADDRESSSPACEPASS_H
#define OPENCL_MOJO_COMPILER_TARGET_OPENCL_SPIRVADDRESSSPACEPASS_H

#include "llvm/IR/PassManager.h"

namespace M::KGEN {

/// Maps Mojo address spaces to SPIR-V ones: allocas stay in Function storage
/// behind a cast to Generic, Mojo generic pointers become Generic, kernel
/// pointer parameters become CrossWorkgroup, and constant globals move to
/// CrossWorkgroup. Reports every construct it cannot map and then fails with
/// `report_fatal_error`. Registered as `kgen-spirv-addrspace`.
struct SPIRVAddressSpacePass
    : llvm::RequiredPassInfoMixin<SPIRVAddressSpacePass> {
  llvm::PreservedAnalyses run(llvm::Module &module,
                              llvm::ModuleAnalysisManager &);
};

} // namespace M::KGEN

#endif // OPENCL_MOJO_COMPILER_TARGET_OPENCL_SPIRVADDRESSSPACEPASS_H
