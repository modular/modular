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

#include "Target/Hexagon/HexagonLowering.h"

#include "KGENToLLVM/LLVMLoweringUtils.h"
#include "Mojo/POPDialect/POPAttrs.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Support/ErrorOr.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/IR/Attributes.h"

using namespace mlir;
using namespace M::KGEN;
using namespace M::KGEN::POP;
namespace LLVM = mlir::LLVM;

/// Name of the "alloc-family" attribute value used by KGEN-originated aligned
/// allocators. Kept in sync with the value used in the monorepo's
/// `ConvertPOPAlignedAlloc` / `ConvertPOPAlignedFree`.
static constexpr llvm::StringLiteral kAllocFamilyName = "malloc";

/// Lowers GPU_SHARED GlobalAllocOp on Hexagon to a call to
/// qshimGetBaseVtcmAddr() plus a precomputed byte offset into VTCM.
/// Registered with benefit 2 so it takes priority over ConvertPOPGlobalAlloc
/// (benefit 1), which handles all other address spaces and targets.
struct ConvertPOPGlobalSharedAllocHexagon
    : public ConvertPOPToLLVMPattern<GlobalAllocOp> {
  ConvertPOPGlobalSharedAllocHexagon(
      POPToLLVMTypeConverter &typeConverter, SymbolTable &symtab,
      DenseMap<Operation *, int64_t> hexagonVtcmOffsets)
      : ConvertPOPToLLVMPattern<GlobalAllocOp>(typeConverter,
                                               /*benefit=*/2),
        symtab(symtab), hexagonVtcmOffsets(std::move(hexagonVtcmOffsets)) {}

  LogicalResult matchAndRewrite(GlobalAllocOp op, GlobalAllocOpAdaptor adaptor,
                                M::DirectRewriter &b) const override {
    if (op.getMemoryType() != POP::GlobalAllocAddressSpace::GPU_SHARED)
      return failure();

    auto it = hexagonVtcmOffsets.find(op);
    assert(it != hexagonVtcmOffsets.end() && "missing VTCM offset for op");
    int64_t offset = it->second;

    // Declare qshimGetBaseVtcmAddr() if not already present.
    LLVM::LLVMFuncOp vtcmFunc = getOrCreateQShimGetBaseVtcmAddr(b);

    // Emit: %base = call ptr @qshimGetBaseVtcmAddr()
    b.setInsertionPoint(op);
    auto ptrType = LLVM::LLVMPointerType::get(getContext());
    Value basePtr =
        createLLVMCall(b, op.getLoc(), vtcmFunc, ValueRange{}).getResult();

    // Emit: %ptr = getelementptr i8, ptr %base, i64 <offset>
    Value offsetVal = LLVM::ConstantOp::create(b, op.getLoc(), b.getI64Type(),
                                               b.getI64IntegerAttr(offset));
    Value offsetPtr =
        LLVM::GEPOp::create(b, op.getLoc(), ptrType, b.getI8Type(), basePtr,
                            ArrayRef<LLVM::GEPArg>{offsetVal});

    // Addrspacecast if the result type uses a non-default address space.
    // On Hexagon this is a no-op (flat address space) but preserves the
    // MLIR type system's view of the allocation's address space.
    unsigned addrSpace = op.getType().getAddrSpaceOrZero();
    if (addrSpace != 0) {
      b.replaceOpWithNewOp<LLVM::AddrSpaceCastOp>(
          op, LLVM::LLVMPointerType::get(getContext(), addrSpace), offsetPtr);
    } else {
      b.replaceOp(op, offsetPtr);
    }
    return success();
  }

  static bool isEntryPoint(LLVM::LLVMFuncOp func, ModuleOp moduleOp) {
    // Entry points have external linkage.
    if (func.getLinkage() == LLVM::Linkage::External)
      return true;

    // The function may still be a kernel if it is only called from wrappers.
    auto uses = SymbolTable::getSymbolUses(func, moduleOp);
    if (!uses)
      return false;

    for (auto &use : *uses) {
      auto caller = use.getUser()->getParentOfType<LLVM::LLVMFuncOp>();
      if (!caller)
        return false;

      // If the any caller is not a wrapper, this is not just an entry point.
      if (!((caller.getName().contains("make_npu_wrapper") ||
             caller.getName().starts_with("__npuw")) &&
            caller.getLinkage() == LLVM::Linkage::External))
        return false;
    }

    return true;
  }

  /// Pre-compute a unique byte offset for each GPU_SHARED GlobalAllocOp in the
  /// module so to lay them out in VTCM. Offsets are computed per kernel entry
  /// point (externally-linked function or called by wrapper): each kernel owns
  /// the full VTCM space starting from offset 0 at runtime. Returns failure
  /// and emits an error if any allocation exceeds the device VTCM limit or if
  /// a VTCM allocation is found in a non-entry point function.
  static mlir::LogicalResult
  computeVtcmOffsets(ModuleOp theModule, POPToLLVMTypeConverter &typeConverter,
                     DenseMap<Operation *, int64_t> &offsets, StringRef arch) {
    // Pick VTCM size based on target
    int64_t maxVtcm;
    if (arch == "hexagonv68")
      maxVtcm = 8 * 1024 * 1024; // 8 MiB (hexagonv68)
    else if (arch == "hexagonv81")
      maxVtcm = 16 * 1024 * 1024; // 16 MiB (hexagonv81)
    else
      return M::Error("Unknown hexagon architecture, expecting v68 or v81");

    // Track the current VTCM offset independently for each kernel entry point.
    DenseMap<LLVM::LLVMFuncOp, int64_t> funcOffset;
    mlir::LogicalResult result = success();
    theModule.walk([&](GlobalAllocOp op) {
      if (op.getMemoryType() != POP::GlobalAllocAddressSpace::GPU_SHARED)
        return WalkResult::advance();

      auto func = op->getParentOfType<LLVM::LLVMFuncOp>();
      if (!isEntryPoint(func, theModule)) {
        op.emitError() << "VTCM (GPU_SHARED) allocation in "
                          "non-entry-point function '"
                       << func.getName()
                       << "'. Only allocate VTCM in the top level of kernels.";
        result = failure();
        return WalkResult::interrupt();
      }

      auto kgenPtrType = cast<PointerType>(op.getType());
      Type elementType =
          typeConverter.convertType(kgenPtrType.getElementType());
      unsigned alignment =
          getAlignment(&typeConverter, kgenPtrType, op.getAlignmentAttr());
      int64_t count = cast<IntegerAttr>(op.getCount()).getInt();
      int64_t allocSize = count * typeConverter.getTypeAllocSize(elementType);
      // Each kernel starts from offset 0; funcOffset[func] is 0 on first use.
      int64_t &currentOffset = funcOffset[func];
      // Align the start of this allocation to its required alignment.
      currentOffset = llvm::alignTo(currentOffset, alignment);
      if (currentOffset + allocSize > maxVtcm) {
        op.emitError() << "VTCM allocation of " << allocSize
                       << " bytes exceeds device limit of "
                       << maxVtcm / (1024 * 1024)
                       << " MiB (previously allocated VTCM: " << currentOffset
                       << " bytes)";
        result = failure();
        return WalkResult::interrupt();
      }
      offsets[op] = currentOffset;
      // Advance past this allocation (count elements × alloc size per element).
      currentOffset += allocSize;
      return WalkResult::advance();
    });
    return result;
  }

  /// Get or declare function to get VTCM base address
  LLVM::LLVMFuncOp
  getOrCreateQShimGetBaseVtcmAddr(mlir::RewriterBase &b) const {
    constexpr llvm::StringLiteral fnName = "qshimGetBaseVtcmAddr";
    auto name = b.getStringAttr(fnName);
    if (auto func = symtab.lookup<LLVM::LLVMFuncOp>(name))
      return func;
    OpBuilder::InsertionGuard guard(b);
    b.clearInsertionPoint();
    auto ptrType = LLVM::LLVMPointerType::get(b.getContext());
    auto func = LLVM::LLVMFuncOp::create(
        b, UnknownLoc::get(b.getContext()), name,
        LLVM::LLVMFunctionType::get(ptrType, {}), LLVM::Linkage::External);
    symtab.insert(func);
    return func;
  }

private:
  SymbolTable &symtab;
  DenseMap<Operation *, int64_t> hexagonVtcmOffsets;
};

/// Lowers `pop.aligned_alloc` on Hexagon to libc `memalign`. The default
/// `KGEN_CompilerRT_AlignedAlloc` callee is host-only, so on device kernels it
/// leaves an unresolved reference.
struct ConvertPOPAlignedAllocHexagon
    : public ConvertPOPToLLVMPattern<AlignedAllocOp> {
  ConvertPOPAlignedAllocHexagon(POPToLLVMTypeConverter &typeConverter,
                                SymbolTable &symtab)
      : ConvertPOPToLLVMPattern<AlignedAllocOp>(typeConverter, /*benefit=*/2),
        symtab(symtab) {}

  static constexpr llvm::StringLiteral kFnName = "memalign";

  LogicalResult matchAndRewrite(AlignedAllocOp op,
                                AlignedAllocOpAdaptor adaptor,
                                M::DirectRewriter &b) const override {
    auto func = symtab.lookup<LLVM::LLVMFuncOp>(kFnName);
    if (!func) {
      const mlir::LLVMTypeConverter &tc = *getTypeConverter();
      OpBuilder::InsertionGuard guard(b);
      b.clearInsertionPoint();

      auto fnSig =
          LLVM::LLVMFunctionType::get(LLVM::LLVMPointerType::get(getContext()),
                                      {tc.getIndexType(), tc.getIndexType()});

      SmallVector<Attribute> passthrough;
      func = LLVM::LLVMFuncOp::create(b, mlir::UnknownLoc::get(getContext()),
                                      kFnName, fnSig);

      func.setResultAttr(0, LLVM::LLVMDialect::getNoAliasAttrName(),
                         b.getUnitAttr());
      func.setArgAttr(0, LLVM::LLVMDialect::getAllocAlignAttrName(),
                      b.getUnitAttr());

      passthrough.push_back(b.getArrayAttr(
          {b.getStringAttr("allockind"),
           b.getStringAttr(Twine(static_cast<int64_t>(
               llvm::AllocFnKind::Alloc | llvm::AllocFnKind::Aligned |
               llvm::AllocFnKind::Uninitialized)))}));
      passthrough.push_back(b.getArrayAttr(
          {b.getStringAttr("allocsize"),
           b.getStringAttr(Twine(uint32_t(-1) | (uint64_t(1) << 32)))}));
      passthrough.push_back(
          b.getArrayAttr({b.getStringAttr("alloc-family"),
                          b.getStringAttr(kAllocFamilyName)}));

      func.setPassthroughAttr(attachTargetPassthroughAttrs(
          b, getTypeConverter()->getTarget(), b.getArrayAttr(passthrough)));
      symtab.insert(func);
    }

    LLVM::CallOp call =
        createLLVMCall(b, op.getLoc(), func, adaptor.getOperands());
    b.replaceOpWithNewOp<LLVM::BitcastOp>(op, convertType(op.getType()),
                                          call.getResult());
    return success();
  }

private:
  SymbolTable &symtab;
};

/// Lowers `pop.aligned_free` on Hexagon to libc `free`. Pairs with
/// `ConvertPOPAlignedAllocHexagon`; the default `KGEN_CompilerRT_AlignedFree`
/// is likewise host-only.
struct ConvertPOPAlignedFreeHexagon
    : public ConvertPOPToLLVMPattern<AlignedFreeOp> {
  ConvertPOPAlignedFreeHexagon(POPToLLVMTypeConverter &typeConverter,
                               SymbolTable &symtab)
      : ConvertPOPToLLVMPattern<AlignedFreeOp>(typeConverter, /*benefit=*/2),
        symtab(symtab) {}

  static constexpr llvm::StringLiteral kFnName = "free";

  LogicalResult matchAndRewrite(AlignedFreeOp op, AlignedFreeOpAdaptor adaptor,
                                M::DirectRewriter &b) const override {
    auto func = symtab.lookup<LLVM::LLVMFuncOp>(kFnName);
    if (!func) {
      OpBuilder::InsertionGuard guard(b);
      b.clearInsertionPoint();

      auto fnSig =
          LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(getContext()),
                                      LLVM::LLVMPointerType::get(getContext()));

      SmallVector<Attribute> passthrough;
      func = LLVM::LLVMFuncOp::create(b, mlir::UnknownLoc::get(getContext()),
                                      kFnName, fnSig);

      func.setArgAttr(0, LLVM::LLVMDialect::getAllocatedPointerAttrName(),
                      b.getUnitAttr());

      passthrough.push_back(b.getArrayAttr(
          {b.getStringAttr("allockind"),
           b.getStringAttr(
               Twine(static_cast<uint64_t>(llvm::AllocFnKind::Free)))}));
      passthrough.push_back(
          b.getArrayAttr({b.getStringAttr("alloc-family"),
                          b.getStringAttr(kAllocFamilyName)}));

      func.setPassthroughAttr(attachTargetPassthroughAttrs(
          b, getTypeConverter()->getTarget(), b.getArrayAttr(passthrough)));
      symtab.insert(func);
    }

    Value ptr = LLVM::BitcastOp::create(
        b, op.getLoc(), LLVM::LLVMPointerType::get(getContext()),
        adaptor.getPtr());
    LLVM::CallOp call = createLLVMCall(b, op.getLoc(), func, ptr);
    b.replaceOp(op, call);
    return success();
  }

private:
  SymbolTable &symtab;
};

namespace M::KGEN {

ErrorOrSuccess populateHexagonLowerGlobalPOPToLLVMPatterns(
    mlir::RewritePatternSet &patterns, mlir::LLVMTypeConverter &typeConverter,
    mlir::SymbolTable &symtab, M::TargetInfoAttr targetInfo) {
  auto &popTypeConverter = static_cast<POPToLLVMTypeConverter &>(typeConverter);
  auto theModule = cast<ModuleOp>(symtab.getOp());
  DenseMap<Operation *, int64_t> vtcmOffsets;
  if (failed(ConvertPOPGlobalSharedAllocHexagon::computeVtcmOffsets(
          theModule, popTypeConverter, vtcmOffsets, targetInfo.getArch())))
    return M::Error("VTCM allocations exceed device limit");
  patterns.insert<ConvertPOPGlobalSharedAllocHexagon>(popTypeConverter, symtab,
                                                      std::move(vtcmOffsets));

  // Override default `pop.aligned_alloc` / `pop.aligned_free` lowerings so
  // that `std.memory.alloc` targets libc `memalign` / `free` instead of
  // `KGEN_CompilerRT_AlignedAlloc` / `KGEN_CompilerRT_AlignedFree`.
  patterns.insert<ConvertPOPAlignedAllocHexagon, ConvertPOPAlignedFreeHexagon>(
      popTypeConverter, symtab);

  return success();
}
} // namespace M::KGEN
