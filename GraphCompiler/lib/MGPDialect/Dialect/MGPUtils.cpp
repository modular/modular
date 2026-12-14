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

#include "GraphCompiler/MGPDialect/Dialect/MGPUtils.h"

#include "GraphCompiler/MGPDialect/Dialect/MGPOps.h"
#include "GraphCompiler/MGPDialect/Dialect/MGPTypes.h"
#include "GraphCompiler/MOSHDialect/MOSHAttrs.h"
#include "MLRT/GraphRT/GRTDialect/GRTOps.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Support/AssertStream.h"
#include "Support/Compiler/MLIRDType.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"

using namespace M;
using namespace MGP;

namespace {
/// Name of attribute holding the 'temporary' #M.inout_sig.
constexpr StringRef kInOutSigAttribute = "tempInOutSig";
} // namespace

Value MGP::dimensionToIndex(OpBuilder &builder, Location loc, Value dim) {
  if (dim.getType().isIndex())
    return dim;

  // Shape dimensions are `!kgen.scalar<si64>`; `index.cast` only accepts
  // builtin integers or `index`, so lower through `si64` first.
  if (MOSH::ShapeAttr::isDimType(dim.getType())) {
    auto intTy = M::getEquivalentIntegerType(
        dim.getContext(),
        cast<KGEN::SIMDType>(dim.getType()).getResolvedDType().value());
    dim = builder.createOrFold<KGEN::POP::CastToBuiltinOp>(loc, intTy, dim);
  }

  return builder.createOrFold<mlir::index::CastSOp>(loc, builder.getIndexType(),
                                                    dim);
}

Value MGP::indexToDimension(OpBuilder &builder, Location loc, Value index) {
  if (MOSH::ShapeAttr::isDimType(index.getType()))
    return index;

  auto si64Ty = mlir::IntegerType::get(builder.getContext(), 64,
                                       mlir::IntegerType::Signed);
  Value asSi64 = builder.createOrFold<mlir::index::CastSOp>(loc, si64Ty, index);
  auto dimTy = MOSH::ShapeAttr::getDimType(builder.getContext());
  return builder.createOrFold<KGEN::POP::CastFromBuiltinOp>(loc, dimTy, asSi64);
}

TypedValue<MGP::ContextType> MGP::getContextForBlock(Block *block) {
  while (true) {
    for (Value arg : block->getArguments()) {
      if (isa<MGP::ContextType>(arg.getType()))
        return cast<TypedValue<MGP::ContextType>>(arg);
    }
    for (auto createOp : block->getOps<MGP::ContextCreateOp>()) {
      return createOp.getResult();
    }
    ASSERT_STREAM(!isa<ModelOp>(block->getParentOp()),
                  << "unable to locate an !mgp.context");
    block = block->getParentOp()->getBlock();
  }
  ASSERT_STREAM(false, << "unable to locate an !mgp.context");
}

void MGP::setInOutSignature(Operation *op, InOutSignatureAttr inOutSig) {
  ASSERT_STREAM(!isa<MGPInOutSemanticsOpInterface>(op),
                << "op already implements MGPInOutSemanticsOpInterface");
  ASSERT_STREAM(inOutSig.size() == op->getNumOperands(),
                << "mismatched operation and in/out signature arity");
  op->setAttr(kInOutSigAttribute, inOutSig);
}

InOutSignatureAttr::InOutSemantics
MGP::getInOutSemantics(OpOperand &opOperand) {
  Operation *op = opOperand.getOwner();

  if (auto inOutSemanticsOp = dyn_cast<MGPInOutSemanticsOpInterface>(op))
    return inOutSemanticsOp.getInOutSemantics(opOperand.getOperandNumber());

  // Ops without the interface may carry an #M.InOutSignature attribute.
  if (auto inOutAttr =
          op->getAttrOfType<InOutSignatureAttr>(kInOutSigAttribute)) {
    ASSERT_STREAM(inOutAttr.size() == op->getNumOperands(),
                  << "mismatched operation and in/out signature arity");
    return inOutAttr[opOperand.getOperandNumber()];
  }

  return InOutSignatureAttr::kIn;
}

bool MGP::isMutated(OpOperand &opOperand) {
  InOutSignatureAttr::InOutSemantics inOut = getInOutSemantics(opOperand);
  return inOut == InOutSignatureAttr::kOut || inOut == InOutSignatureAttr::kMut;
}

DeviceRefAttr MGP::graphInputDevice(Value v) {
  return llvm::TypeSwitch<Type, DeviceRefAttr>(v.getType())
      .Case<MGP::DeviceTensorType, MGP::DeviceBufferType>(
          [](auto type) { return type.getDevice(); })
      .Default(nullptr);
}

BufferPlan MGP::planBuffers(ArrayRef<int64_t> sizes,
                            ArrayRef<int64_t> alignments,
                            const llvm::SmallBitVector &canShare) {
  size_t n = sizes.size();
  int64_t maxAlignment = llvm::accumulate(
      alignments, int64_t{1},
      [](int64_t acc, int64_t alignment) { return std::max(acc, alignment); });

  struct Block {
    int64_t offset;
    int64_t size;
    // Allocations that can share with every allocation already in the block.
    llvm::SmallBitVector shareable;
  };
  SmallVector<Block> blocks;

  BufferPlan plan;
  plan.offsets.resize(n);
  for (size_t i : llvm::seq(n)) {
    llvm::SmallBitVector row(n);
    for (size_t j : llvm::seq(n))
      if (canShare.test(i * n + j))
        row.set(j);

    Block *best = nullptr;
    if (row.any()) {
      for (Block &block : blocks) {
        if (sizes[i] > block.size || (best && block.size >= best->size))
          continue;
        if (block.shareable.test(i))
          best = &block;
      }
    }

    if (best) {
      best->shareable &= row;
      plan.offsets[i] = best->offset;
      continue;
    }

    int64_t offset = llvm::alignTo(plan.highWatermark, maxAlignment);
    blocks.push_back({offset, sizes[i], std::move(row)});
    plan.offsets[i] = offset;
    plan.highWatermark = offset + sizes[i];
  }
  return plan;
}
