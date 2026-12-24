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

#include "Mojo/Compiler/Compiler.h"
#include "Mojo/ToolCommon/DragonflyPasses.h"
#include "Support/MDialect/MAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

#include <cstdlib>

using namespace M;
using namespace KGEN;
using namespace mlir::LLVM;

namespace M::KGEN {
#define GEN_PASS_DEF_HEXAGONATTACHSTACKATTRS
#include "Mojo/DragonflyPasses.h.inc"
} // namespace M::KGEN

namespace {

// Some Hexagon targets require specific function attributes
// for performance, in particular avoiding inlining and aligning
// the stack to 128 bytes.
struct HexagonAttachStackAttrsPass
    : KGEN::impl::HexagonAttachStackAttrsBase<HexagonAttachStackAttrsPass> {
  using HexagonAttachStackAttrsBase::HexagonAttachStackAttrsBase;
  void runOnOperation() override;
};

} // namespace

void HexagonAttachStackAttrsPass::runOnOperation() {
  LLVMFuncOp func = getOperation();

  // Declarations carry no body to align or block from inlining.
  if (func.isExternal())
    return;

  TargetInfoAttr target = lookupTargetInfo(func);
  if (!target || target.getTriple().getArch() != llvm::Triple::hexagon)
    return;

  // 128-byte function alignment is always safe on Hexagon: it tightens
  // NSP code-cache alignment for a small (~3%) ELF-size cost.
  func.setAlignment(uint64_t{128});

  // The `no_inline` half is opt-in via MODULAR_HEXAGON_NOINLINE.
  // Applying `no_inline` unconditionally to every non-external
  // LLVMFuncOp blocks LLVM's later inliner from inlining helpers
  // that KGEN's AutomaticInline kept around as definitions (e.g.
  // `setup_vtcm_buffers`, `nsp_dma_submit`), which breaks the QAIC
  // NPU dispatch path for HMX matmul + GPT-2 MHA kernels — they
  // fail at runtime with `QS_ERROR`. See
  // `Mojo/docs/passes/README_HexagonAttachStackAttrs.md` for the
  // bisection that produced this gate.
  if (std::getenv("MODULAR_HEXAGON_NOINLINE")) {
    if (func.getAlwaysInline())
      func.setAlwaysInline(false);
    func.setNoInline(true);
  }
}
