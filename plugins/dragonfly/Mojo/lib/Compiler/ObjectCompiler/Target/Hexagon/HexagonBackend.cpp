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
// LLVM-codegen policy for the Hexagon target. Reuses the host llc path
// (HostBackend); only the final shared-object link goes through the Hexagon
// linker. TargetMachine creation is not overridden: the host builds it (it owns
// the LLVM target registry). The host's PluginBackend dispatcher obtains this
// object through M_KGEN_getTargetBackend.
//
//===----------------------------------------------------------------------===//

#include "HexagonBackend.h"

#include "Mojo/Compiler/Compiler.h"
#include "Mojo/Compiler/Target/TargetBackend.h"
#include "Mojo/ToolCommon/HexagonTarget.h"

#include "Target/Host/HostBackend.h"

#include "mlir/IR/Location.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Path.h"
#include "llvm/TargetParser/Triple.h"

namespace M::KGEN {
namespace {

class HexagonBackend final : public HostBackend {
public:
  llvm::StringRef name() const override { return "hexagon"; }
  bool matches(const llvm::Triple &triple) const override {
    return isHexagonTriple(triple);
  }

  ErrorOr<BufferRef> emitObject(llvm::Module &module,
                                EmitContext &ctx) const override {
    WriteableBufferRef codeBuf = WriteableBuffer::get();
    if (ErrorOrSuccess error =
            ctx.runLlc(module, *codeBuf, /*createObjectFile=*/true)) {
      return Error(Twine(error.getError()) +
                   ", llc failed to codegen LLVM IR to object code");
    }

    llvm::StringRef name = "mojo-object";
    if (auto fileLoc = ctx.loc->findInstanceOf<mlir::FileLineColLoc>())
      name = llvm::sys::path::filename(fileLoc.getFilename());
    std::string moduleName = (name + llvm::Twine(ctx.moduleIdx)).str();

    return createHexagonSharedObject(BufferRef::take(codeBuf.release()),
                                     ctx.options, moduleName,
                                     ctx.linkerPath.str());
  }

  // Hexagon links the full bitcode library, not only the symbols referenced by
  // unresolved extern functions.
  bool onlyLinkExternFunctionsInBitcodeLibs(
      const CompilationOptions &) const override {
    return false;
  }

  bool isBaseTarget() const override { return false; }

  bool isOffload() const override { return true; }

  // The stdlib's `AddressSpace.shared`. Its GPU_SHARED `pop.global_alloc`s
  // lower to VTCM.
  std::optional<unsigned> sharedMemoryAddressSpace() const override {
    return 3;
  }

  // Referring to the same mutable global from multiple kernels normally
  // prevents the kernels from being split into separate modules, which can
  // cause issues.
  //
  // On Hexagon we use mutable global variable for barriers ("syncpoint"),
  // these can safely be duplicated into multiple modules as they're only used
  // for intra-kernel synchronization.
  //
  // Reporting the syncpoints as `isSharedMemoryGlobal` allows the compiler to
  // still split the modules.
  bool isSharedMemoryGlobal(const llvm::GlobalVariable &global) const override {
    return global.getName().contains("._aic_syncpoint") ||
           TargetBackend::isSharedMemoryGlobal(global);
  }
};

} // namespace
} // namespace M::KGEN

const M::KGEN::TargetBackend *M_KGEN_getTargetBackend() {
  static const M::KGEN::HexagonBackend instance;
  return &instance;
}
