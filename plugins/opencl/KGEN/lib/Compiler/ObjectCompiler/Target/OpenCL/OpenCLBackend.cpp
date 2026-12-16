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
// LLVM codegen policy for SPIR-V. Reuses the host `llc` path (HostBackend)
// with LLVM's in-tree SPIR-V backend, whose object output is already the
// binary module the OpenCL runtimes load, so nothing is linked. The host builds
// the TargetMachine, because it owns the LLVM target registry. The host's
// PluginBackend dispatcher obtains this object through
// `M_KGEN_getTargetBackend`.
//
//===----------------------------------------------------------------------===//

#include "KGEN/Compiler/Compiler.h"
#include "LLVM/Transforms/SPIRVAddressSpacePass.h"

#include "Mojo/Compiler/Target/TargetBackend.h"
#include "SPIRVInit.h"
#include "Target/Host/HostBackend.h"

#include "llvm/IR/Module.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/TargetParser/Triple.h"

namespace M::KGEN {
namespace {

class OpenCLBackend final : public HostBackend {
public:
  const TargetTraits *traits() const override {
    return M_KGEN_getTargetTraits();
  }

  bool isOffload() const override { return true; }

  // The SPIR-V object is the artifact `bundle_load` takes, so it is returned
  // as `llc` wrote it rather than linked into a shared object.
  ErrorOr<BufferRef> emitObject(llvm::Module &module,
                                EmitContext &ctx) const override {
    WriteableBufferRef codeBuf = WriteableBuffer::get();
    if (ErrorOrSuccess error =
            ctx.runLlc(module, *codeBuf, /*createObjectFile=*/true)) {
      return Error(Twine(error.getError()) +
                   ", llc failed to codegen LLVM IR to SPIR-V");
    }
    return BufferRef::take(codeBuf.release());
  }

  // The `#kgen.target` arch (`pocl-cpu`, `bmg-g21`) names an OpenCL device,
  // not an LLVM SPIR-V processor, which has none. Passed on, it makes LLVM
  // warn on every compile and builds one subtarget per function.
  CompilationOptions
  adjustOptionsForTargetMachine(const CompilationOptions &options,
                                llvm::StringRef) const override {
    CompilationOptions adjusted = options;
    adjusted.targetCpu = "";
    return adjusted;
  }

  void finalizeModuleForTarget(llvm::Module &module, llvm::TargetMachine &,
                               llvm::StringRef) const override {
    // The features string names the host-side target's features, which the
    // SPIR-V backend does not know either.
    for (llvm::Function &fn : module) {
      fn.removeFnAttr("target-cpu");
      fn.removeFnAttr("target-features");
    }
  }

  // Runs before every other pass at every optimization level, while each
  // address-space-0 pointer that is not an `alloca` is still generic by
  // construction (docs/spirv-address-spaces.md, "Where the pass runs").
  void addPipelineStartPasses(llvm::ModulePassManager &mpm,
                              const CompilationOptions &) const override {
    mpm.addPass(SPIRVAddressSpacePass());
  }

  void registerPipelinePasses(llvm::PassBuilder &passBuilder) const override {
    passBuilder.registerPipelineParsingCallback(
        [](llvm::StringRef name, llvm::ModulePassManager &mpm,
           llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) -> bool {
          if (name == "kgen-spirv-addrspace") {
            mpm.addPass(SPIRVAddressSpacePass());
            return true;
          }
          return false;
        });
  }

protected:
  std::optional<unsigned> sharedMemoryAddressSpace() const override {
    return 3; // SPIR-V Workgroup
  }

  bool isBaseTarget() const override { return false; }
};

} // namespace
} // namespace M::KGEN

const M::KGEN::TargetBackend *M_KGEN_getTargetBackend() {
  if (!M::KGEN::ensureSPIRVInitialized())
    return nullptr;
  static const M::KGEN::OpenCLBackend instance;
  return &instance;
}
