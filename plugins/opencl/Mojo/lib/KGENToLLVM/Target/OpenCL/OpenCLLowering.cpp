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
// POP -> LLVM lowering policy for SPIR-V. Kernels carry the `spir_kernel`
// calling convention, which the SPIR-V backend turns into an `OpEntryPoint
// Kernel`; the collective OpenCL builtins (the work-group barrier and the
// sub-group broadcast) are convergent; and kernel arguments
// are limited to scalars, pointers, and structs, arrays and vectors of them
// passed by value. The host's PluginLowering dispatcher
// obtains this object through `M_KGEN_getTargetLowering`.
//
//===----------------------------------------------------------------------===//

#include "Mojo/Compiler/Compiler.h"

#include "KGENToLLVM/LLVMLoweringUtils.h"
#include "Mojo/POPDialect/POPOps.h"
#include "SPIRVInit.h"
#include "Target/TargetLowering.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/TargetParser/Triple.h"

#include <string>

namespace M::KGEN {
namespace {

namespace LLVM = mlir::LLVM;

/// OpenCL's vector sizes; Mojo SIMD widths are powers of two.
bool isOpenCLVectorLength(int64_t length) {
  return length == 2 || length == 3 || length == 4 || length == 8 ||
         length == 16;
}

/// A Bool is `i1`, which has no OpenCL kernel argument size: the SPIR-V
/// `OpTypeBool` it becomes cannot be bound from host bytes.
bool isBool(mlir::Type type) { return type.isInteger(1); }

bool isScalar(mlir::Type type) {
  return (mlir::isa<mlir::IntegerType>(type) && !isBool(type)) ||
         mlir::isa<mlir::FloatType>(type);
}

/// The Itanium-mangled OpenCL C builtins that are collective: every
/// work-item of the scope must reach the same dynamic instance of each call,
/// so the optimizer must not sink, hoist or duplicate them across divergent
/// control flow. Kernels and MAX hooks call them through `external_call`.
/// Every collective builtin a kernel or hook uses must be listed here.
constexpr llvm::StringLiteral kConvergentBuiltins[] = {
    // barrier(cl_mem_fence_flags) -> OpControlBarrier. MAX's `barrier_fn`.
    "_Z7barrierj",
    // sub_group_broadcast(uint, uint) -> OpGroupBroadcast, Subgroup scope.
    "_Z19sub_group_broadcastjj",
};

bool isConvergentBuiltin(llvm::StringRef name) {
  return llvm::is_contained(kConvergentBuiltins, name);
}

bool isConvergentBuiltinCall(mlir::Operation *op) {
  auto call = mlir::dyn_cast<POP::ExternalCallOp>(op);
  return call && isConvergentBuiltin(call.getCallee().getValue());
}

/// Lowers a collective builtin's `pop.external_call` to a call marked
/// `convergent`, on a declaration marked `convergent`. The generic
/// external-call lowering marks neither, and `InferFunctionAttrs` only marks
/// the Mojo callers. It runs ahead of the generic pattern (higher benefit).
/// The builtins take and return scalars, which the SPIR-V C ABI passes as
/// they are, so the signature is the converted operand and result types.
struct ConvertConvergentExternalCall
    : ConvertPOPToLLVMPattern<POP::ExternalCallOp> {
  ConvertConvergentExternalCall(mlir::LLVMTypeConverter &converter,
                                mlir::SymbolTable &symtab)
      : ConvertPOPToLLVMPattern(converter, /*benefit=*/2), symtab(symtab) {}

  mlir::LogicalResult matchAndRewrite(POP::ExternalCallOp op,
                                      POP::ExternalCallOpAdaptor adaptor,
                                      DirectRewriter &rewriter) const override {
    llvm::StringRef name = op.getCallee().getValue();
    if (!isConvergentBuiltin(name) || op->getNumResults() > 1)
      return mlir::failure();
    mlir::ValueRange operands = adaptor.getOperands();
    for (mlir::Value operand : operands)
      if (!isScalar(operand.getType()))
        return mlir::failure();

    mlir::MLIRContext *ctx = op.getContext();
    mlir::Type resultType = LLVM::LLVMVoidType::get(ctx);
    if (op->getNumResults() == 1) {
      resultType = convertType(op->getResult(0).getType());
      if (!resultType || !isScalar(resultType))
        return mlir::failure();
    }
    llvm::SmallVector<mlir::Type> paramTypes(operands.getTypes());
    auto signature = LLVM::LLVMFunctionType::get(resultType, paramTypes);
    auto func = symtab.lookup<LLVM::LLVMFuncOp>(name);
    if (func && func.getFunctionType() != signature)
      return mlir::emitError(op.getLoc(), "existing '")
             << name << "' declaration has a conflicting signature";
    if (!func) {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.clearInsertionPoint();
      func = LLVM::LLVMFuncOp::create(rewriter, mlir::UnknownLoc::get(ctx),
                                      name, signature);
      symtab.insert(func);
    }
    func.setConvergent(true);

    auto call = LLVM::CallOp::create(rewriter, op.getLoc(), func, operands);
    call.setConvergent(true);
    if (op->getNumResults() == 1)
      rewriter.replaceOp(op, call.getResults());
    else
      rewriter.eraseOp(op);
    return mlir::success();
  }

private:
  mlir::SymbolTable &symtab;
};

/// Returns why `type` cannot be an OpenCL kernel argument as the runtime binds
/// it, or an empty string when it can: a scalar, a pointer that the host
/// passes as a USM address, or a struct, array or vector of these that the
/// host passes as its bytes. The HAL copies a struct with its natural layout,
/// which is the layout OpenCL C gives an unpacked struct, so packed structs
/// are refused; so are empty ones, which the HAL does not pass at all.
std::string unsupportedKernelArgReason(mlir::Type type) {
  if (isBool(type))
    return "a Bool (i1), which has no OpenCL kernel argument size";
  if (isScalar(type) || mlir::isa<LLVM::LLVMPointerType>(type))
    return "";
  if (auto vector = mlir::dyn_cast<mlir::VectorType>(type)) {
    if (vector.isScalable() || vector.getRank() != 1)
      return "a scalable or multi-dimensional vector";
    if (isBool(vector.getElementType()))
      return "a vector of Bool (i1), which has no OpenCL kernel argument size";
    if (!isScalar(vector.getElementType()))
      return "a vector whose elements are not scalars";
    if (!isOpenCLVectorLength(vector.getNumElements()))
      return "a vector of " + std::to_string(vector.getNumElements()) +
             " elements; OpenCL vectors have 2, 3, 4, 8 or 16";
    return "";
  }
  if (auto array = mlir::dyn_cast<LLVM::LLVMArrayType>(type)) {
    if (array.getNumElements() == 0)
      return "an empty array";
    return unsupportedKernelArgReason(array.getElementType());
  }
  if (auto st = mlir::dyn_cast<LLVM::LLVMStructType>(type)) {
    if (st.isOpaque() || st.getBody().empty())
      return "an opaque or empty struct";
    if (st.isPacked())
      return "a packed struct, whose layout OpenCL C cannot express";
    for (mlir::Type member : st.getBody())
      if (std::string reason = unsupportedKernelArgReason(member);
          !reason.empty())
        return reason;
    return "";
  }
  return "a type that is not a scalar, pointer, struct, array or vector";
}

class OpenCLLowering final : public TargetLowering {
public:
  const TargetTraits *traits() const override {
    return M_KGEN_getTargetTraits();
  }

  void populateLowerGlobalPOPToLLVMPatterns(mlir::RewritePatternSet &patterns,
                                            mlir::LLVMTypeConverter &converter,
                                            mlir::SymbolTable &symtab,
                                            TargetInfoAttr) const override {
    patterns.insert<ConvertConvergentExternalCall>(converter, symtab);
  }

  // External calls are not intrinsics, so `InferFunctionAttrs` would not see
  // a collective builtin as convergent on its own.
  bool isConvergentOp(mlir::Operation *op) const override {
    return isConvergentBuiltinCall(op);
  }

  void markExportedKernel(mlir::Operation *func) const override {
    mlir::cast<LLVM::LLVMFuncOp>(func).setCConv(
        LLVM::cconv::CConv::SPIR_KERNEL);
  }

  bool isExportedKernel(mlir::Operation *func) const override {
    return mlir::cast<LLVM::LLVMFuncOp>(func).getCConv() ==
           LLVM::cconv::CConv::SPIR_KERNEL;
  }

  // An argument the host passes in memory gets this attribute, so the kernel
  // check below can reject it: the HAL hands the driver each argument's bytes,
  // and an OpenCL kernel takes an aggregate as an `OpTypeStruct` value, not
  // through a pointer.
  llvm::StringRef getKernelByValArgAttrName() const override {
    return LLVM::LLVMDialect::getByValAttrName();
  }

  // The verifier runs on each function right after KGEN -> LLVM lowering, so it
  // sees the kernel signature with its argument attributes and fails the
  // compile, unlike a diagnostic emitted from `markExportedKernel`.
  bool needsVerification() const override { return true; }

  mlir::LogicalResult verifyOp(mlir::Operation *op) const override {
    auto func = mlir::dyn_cast<LLVM::LLVMFuncOp>(op);
    if (!func || !isExportedKernel(func))
      return mlir::success();

    bool ok = true;
    llvm::ArrayRef<mlir::Type> params = func.getFunctionType().getParams();
    for (auto [index, type] : llvm::enumerate(params)) {
      bool inMemory =
          func.getArgAttr(index, LLVM::LLVMDialect::getByValAttrName()) ||
          func.getArgAttr(index, LLVM::LLVMDialect::getByRefAttrName());
      std::string reason = inMemory ? std::string("an aggregate passed in "
                                                  "memory")
                                    : unsupportedKernelArgReason(type);
      if (reason.empty())
        continue;
      mlir::Location loc = func.getBody().empty()
                               ? func.getLoc()
                               : func.getArgument(index).getLoc();
      mlir::InFlightDiagnostic diag = mlir::emitError(loc)
                                      << "OpenCL kernel '" << func.getName()
                                      << "' argument " << index;
      if (auto name = mlir::dyn_cast<mlir::NameLoc>(loc))
        diag << " ('" << name.getName().getValue() << "')";
      diag << " (" << type << ") is or holds " << reason
           << "; kernel arguments must be scalars, pointers, or unpacked "
              "structs, arrays or vectors of them passed by value";
      ok = false;
    }
    return mlir::success(ok);
  }

  bool isBaseTarget() const override { return false; }
};

} // namespace
} // namespace M::KGEN

const M::KGEN::TargetLowering *M_KGEN_getTargetLowering() {
  if (!M::KGEN::ensureSPIRVInitialized())
    return nullptr;
  static const M::KGEN::OpenCLLowering instance;
  return &instance;
}
