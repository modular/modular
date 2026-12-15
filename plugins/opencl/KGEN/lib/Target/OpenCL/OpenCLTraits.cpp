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
// Per-target metadata for SPIR-V, the code that the OpenCL runtimes load. The
// plugin is `dlopen`ed, so it does not self-register with the host's
// TargetTraitsRegistry; the host's PluginTraits dispatcher obtains this object
// through `M_KGEN_getTargetTraits`.
//
//===----------------------------------------------------------------------===//

#include "KGEN/Compiler/Compiler.h"

#include "SPIRVInit.h"

#include "Target/TargetTraits.h"

#include "llvm/TargetParser/Triple.h"

#include <cstdio>

namespace M::KGEN {
namespace {

struct OpenCLTraits final : TargetTraits {
  llvm::StringRef name() const override { return "opencl"; }
  bool matches(const llvm::Triple &triple) const override {
    return triple.isSPIRV();
  }
  bool isGPU() const override { return true; }
  llvm::StringRef getAsmExtension() const override { return ".spvasm"; }
  llvm::StringRef getLLVMExtension() const override { return ".ll"; }
  llvm::StringRef getObjectExtension() const override { return ".spv"; }
  llvm::StringRef getBitcodeExtension() const override { return ".bc"; }
  llvm::ArrayRef<EmissionKind> supportedEmissionKinds() const override {
    return commonEmissionKinds();
  }

  bool isBaseTarget() const override { return false; }
};

/// Runs when the compiler `dlopen`s the plugin, whichever entry point the host
/// asks for first. It registers LLVM's SPIR-V targets, which are optional and
/// not in libLLVM, before any entry point can return, and writes a banner that
/// `KGEN/test/plugin_enabled.mojo` checks to prove the plugin loaded. LLVM
/// style forbids static constructors; this is the one deliberate exception,
/// which is why the target compiles with `-Wno-global-constructors`.
struct PluginAnnouncer {
  PluginAnnouncer() {
    ensureSPIRVInitialized();
    std::fputs("Plugin enabled\n", stderr);
  }
};

[[maybe_unused]] const PluginAnnouncer announcer;

} // namespace
} // namespace M::KGEN

const M::KGEN::TargetTraits *M_KGEN_getTargetTraits() {
  if (!M::KGEN::ensureSPIRVInitialized())
    return nullptr;
  static const M::KGEN::OpenCLTraits instance;
  return &instance;
}
