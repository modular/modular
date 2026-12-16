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
// Per-target metadata for the plugin's Hexagon target. Mirrors the in-tree
// TargetTraits implementations (HostTraits, NVPTXTraits, ...), except the
// plugin is dlopen'd rather than statically linked, so it does not
// self-register with the host's TargetTraitsRegistry at static-init. The host's
// PluginTraits dispatcher obtains this object through the
// M_KGEN_getTargetTraits entry point and dispatches to it.
//
//===----------------------------------------------------------------------===//

#include "Mojo/Compiler/Compiler.h"
#include "Mojo/ToolCommon/HexagonTarget.h"

#include "Target/TargetTraits.h"

#include "llvm/TargetParser/Triple.h"

namespace M::KGEN {
namespace {

struct HexagonTraits final : TargetTraits {
  llvm::StringRef name() const override { return "hexagon"; }
  bool matches(const llvm::Triple &triple) const override {
    return isHexagonTriple(triple);
  }
  llvm::StringRef getAsmExtension() const override { return ".s"; }
  llvm::StringRef getLLVMExtension() const override { return ".hexagon.ll"; }
  llvm::StringRef getObjectExtension() const override { return ".o"; }
  llvm::StringRef getBitcodeExtension() const override { return ".bc"; }
  llvm::ArrayRef<EmissionKind> supportedEmissionKinds() const override {
    return commonEmissionKinds();
  }
  llvm::StringRef defaultCPU(const llvm::Triple &) const override {
    return "hexagonv68";
  }

  bool isBaseTarget() const override { return false; }
};

} // namespace
} // namespace M::KGEN

const M::KGEN::TargetTraits *M_KGEN_getTargetTraits() {
  static const M::KGEN::HexagonTraits instance;
  return &instance;
}
