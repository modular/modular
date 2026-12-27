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
// Per-target metadata for logical SPIR-V in the Vulkan shader environment
// (`spirv1.6-unknown-vulkan1.3-compute`). The plugin is `dlopen`ed, so it does
// not self-register with the host's TargetTraitsRegistry; the host's
// PluginTraits dispatcher obtains this object through `M_KGEN_getTargetTraits`.
//
// The aBI rewrite and SPIR-V environment setup are ported from
// adityaGoCT/modular's `adreno-spirv-target` prototype.
//
//===----------------------------------------------------------------------===//

#include "Mojo/Compiler/Compiler.h"

#include "SPIRVInit.h"
#include "VulkanTraits.h"

#include "Target/TargetTraits.h"

#include "llvm/TargetParser/Triple.h"

#include <cstdio>

namespace M::KGEN {
namespace {

struct VulkanTraits final : TargetTraits {
  llvm::StringRef name() const override { return "vulkan"; }

  // Logical SPIR-V targeting Vulkan (for example
  // `spirv1.6-unknown-vulkan1.3-compute`). `spirv32`/`spirv64` with an
  // unknown OS are the OpenCL flavour and belong to the OpenCL plugin.
  bool matches(const llvm::Triple &triple) const override {
    return triple.isSPIRVLogical() && triple.getOS() == llvm::Triple::Vulkan;
  }

  bool isGPU() const override { return true; }

  // A Vulkan driver consumes the SPIR-V binary directly, so `--emit asm` and
  // `--emit object` both produce the module loaded by vkCreateShaderModule.
  llvm::StringRef getAsmExtension() const override { return ".spv"; }
  llvm::StringRef getLLVMExtension() const override { return ".spv.ll"; }
  llvm::StringRef getObjectExtension() const override { return ".spv"; }
  llvm::StringRef getBitcodeExtension() const override { return ".spv.bc"; }
  llvm::ArrayRef<EmissionKind> supportedEmissionKinds() const override {
    return commonEmissionKinds();
  }

  bool isBaseTarget() const override { return false; }
};

/// Runs when the compiler `dlopen`s the plugin, whichever entry point the host
/// asks for first. Registers LLVM's optional SPIR-V targets, writes the same
/// banner the other hardware plugins do, and keeps the target registered for
/// the process lifetime.
struct PluginAnnouncer {
  PluginAnnouncer() {
    ensureSPIRVInitialized();
    std::fputs("Plugin enabled\n", stderr);
  }
};

[[maybe_unused]] const PluginAnnouncer announcer;

} // namespace
} // namespace M::KGEN

namespace M::KGEN {

const TargetTraits *getVulkanTraits() {
  if (!ensureSPIRVInitialized())
    return nullptr;
  static const VulkanTraits instance;
  return &instance;
}

} // namespace M::KGEN

const M::KGEN::TargetTraits *M_KGEN_getTargetTraits() {
  return M::KGEN::getVulkanTraits();
}
