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
// MLIR-lowering policy for the plugin's Hexagon target. Mirrors the in-tree
// TargetLowering implementations (NVPTXLowering, ...), except the plugin is
// dlopen'd rather than statically linked, so it does not self-register with the
// host's TargetLoweringRegistry at static-init. The host's PluginLowering
// dispatcher obtains this object through the M_KGEN_getTargetLowering entry
// point and dispatches to it.
//
//===----------------------------------------------------------------------===//

#include "HexagonLowering.h"

#include "Mojo/Compiler/Compiler.h"
#include "Mojo/ToolCommon/DragonflyPasses.h"
#include "Mojo/ToolCommon/HexagonTarget.h"

#include "Target/TargetLowering.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/TargetParser/Triple.h"

namespace M::KGEN {
namespace {

class HexagonLowering final : public TargetLowering {
public:
  llvm::StringRef name() const override { return "hexagon"; }
  bool matches(const llvm::Triple &triple) const override {
    return isHexagonTriple(triple);
  }

  void populateLowerGlobalPOPToLLVMPatterns(
      mlir::RewritePatternSet &patterns, mlir::LLVMTypeConverter &converter,
      mlir::SymbolTable &symtab, TargetInfoAttr target) const override {
    // Failures are surfaced as diagnostics on the offending op inside the
    // pattern setup, so the discarded status mirrors the passes' best-effort
    // contract.
    (void)populateHexagonLowerGlobalPOPToLLVMPatterns(patterns, converter,
                                                      symtab, target);
  }

  void addPostLowerToLLVMPasses(mlir::OpPassManager &pm) const override {
    // The pass self-gates on the Hexagon triple, so adding it unconditionally
    // on a Hexagon module is safe.
    pm.addNestedPass<mlir::LLVM::LLVMFuncOp>(createHexagonAttachStackAttrs());
  }

  bool isBaseTarget() const override { return false; }
};

} // namespace
} // namespace M::KGEN

const M::KGEN::TargetLowering *M_KGEN_getTargetLowering() {
  static const M::KGEN::HexagonLowering instance;
  return &instance;
}
