//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//
// MLIR-lowering policy for Vulkan compute (logical SPIR-V) targets. Thread
// ids, barriers and subgroup operations arrive as `llvm.spv.*` intrinsics from
// the Vulkan stdlib and MAX plugins, so the lowering only marks kernel entry
// points and records their workgroup size; the compiler plugin's backend
// (VulkanKernelABI) turns each marked function into a Vulkan compute entry
// point.
//
// Ported from adityaGoCT/modular's `adreno-spirv-target` prototype.
//
//===----------------------------------------------------------------------===//

#include "Mojo/Compiler/Compiler.h"

#include "KGENToLLVM/LLVMLoweringUtils.h"
#include "KGENToLLVM/Target/max_license/GPUCommon.h"
#include "Support/ErrorOr.h"
#include "Target/TargetLowering.h"
#include "VulkanTraits.h"
#include "SPIRVInit.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <string>
#include <utility>

using namespace mlir;

namespace M::KGEN {
namespace {

/// LLVM function attribute that marks a kernel entry point for VulkanBackend.
constexpr llvm::StringLiteral kVulkanKernelAttr = "mojo.spirv.kernel";

class VulkanLowering final : public TargetLowering {
public:
  const TargetTraits *traits() const override { return getVulkanTraits(); }

  // Aggregate kernel arguments, such as tensors holding a device pointer, are
  // passed by value rather than in memory: logical SPIR-V cannot load a
  // pointer from memory, while VulkanKernelABI gives each pointer field of a
  // by-value aggregate its own storage buffer. An aggregate too large to pass
  // in registers stays in memory, marked `byval`, and the ABI pass flattens it
  // the same way.
  bool isExportedKernel(mlir::Operation *func) const override {
    mlir::ArrayAttr passthrough =
        mlir::cast<mlir::LLVM::LLVMFuncOp>(func).getPassthroughAttr();
    return passthrough &&
           llvm::any_of(passthrough, [](mlir::Attribute attr) {
             auto pair = mlir::dyn_cast<mlir::ArrayAttr>(attr);
             auto name = pair && pair.size() == 2
                             ? mlir::dyn_cast<mlir::StringAttr>(pair[0])
                             : nullptr;
             return name && name.getValue() == kVulkanKernelAttr;
           });
  }

  llvm::StringRef getKernelByValArgAttrName() const override {
    return mlir::LLVM::LLVMDialect::getByValAttrName();
  }

  bool needsVerification() const override { return true; }

  mlir::LogicalResult verifyOp(mlir::Operation *op) const override {
    return verifyNoGPUHeapAllocation(op);
  }

  void markExportedKernel(mlir::Operation *func) const override {
    auto funcOp = mlir::cast<mlir::LLVM::LLVMFuncOp>(func);
    mlir::Builder b(funcOp.getContext());
    llvm::SmallVector<mlir::Attribute> passthrough;
    if (mlir::ArrayAttr existing = funcOp.getPassthroughAttr())
      passthrough.append(existing.begin(), existing.end());
    passthrough.push_back(b.getArrayAttr(
        {b.getStringAttr(kVulkanKernelAttr), b.getStringAttr("true")}));
    funcOp.setPassthroughAttr(b.getArrayAttr(passthrough));
  }

  // MAX's block-size metadata becomes `mojo.spirv.numthreads`, which the ABI
  // pass turns into the shader's LocalSize (unless the launch supplies a
  // dynamic workgroup size through specialization constants).
  mlir::LogicalResult
  mapFuncMetadata(mlir::Operation *func, mlir::NamedAttribute attr,
                  mlir::NamedAttrList &funcAttrs,
                  llvm::SmallVectorImpl<mlir::Attribute> &passthrough,
                  bool &handled) const override {
    handled = false;
    if (attr.getName() != "pop.spirv.max_work_group_size")
      return mlir::success();
    ErrorOr<std::pair<int64_t, int64_t>> valuesOr =
        getWorkGroupSizeRange(attr.getValue());
    if (valuesOr.isError())
      return mlir::emitError(func->getLoc(), "unsupported `")
             << attr.getName() << "`: " << valuesOr.takeError();
    mlir::Builder b(func->getContext());
    passthrough.push_back(
        b.getArrayAttr({b.getStringAttr("mojo.spirv.numthreads"),
                        b.getStringAttr(std::to_string(valuesOr->second))}));
    handled = true;
    return mlir::success();
  }

  bool isBaseTarget() const override { return false; }
};

} // namespace
} // namespace M::KGEN

const M::KGEN::TargetLowering *M_KGEN_getTargetLowering() {
  if (!M::KGEN::ensureSPIRVInitialized())
    return nullptr;
  static const M::KGEN::VulkanLowering instance;
  return &instance;
}
