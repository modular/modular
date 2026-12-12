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

#include "GraphCompiler/MAPDialect/Dialect/MAPOpInterfaces.h"
#include "GraphCompiler/MAPDialect/Dialect/MAPOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/BitVector.h"

//===----------------------------------------------------------------------===//
// ODS-Generated Declarations
//===----------------------------------------------------------------------===//

#include "GraphCompiler/MAPDialect/Dialect/MAPOpInterfaces.cpp.inc"

#include "GraphCompiler/MAPDialect/Dialect/MAPTypes.h"

std::optional<llvm::SmallVector<int64_t>>
M::MAP::IndexTransformOpInterface::traceLoopDims(
    mlir::Value index, mlir::Value loopIdx, std::optional<int64_t> rowAxis) {
  if (index == loopIdx)
    return llvm::to_vector(llvm::seq<int64_t>(
        0, mlir::cast<IndexType>(index.getType()).getRank()));

  // A concat select's region reads at its index, moved along the select's
  // axis.
  if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(index); arg && rowAxis) {
    auto select = mlir::dyn_cast<ConcatSelectOp>(arg.getOwner()->getParentOp());
    if (!select)
      return std::nullopt;
    std::optional<llvm::SmallVector<int64_t>> dims =
        traceLoopDims(select.getIndex(), loopIdx, rowAxis);
    if (!dims || (*dims)[select.getSpec().getAxis()] != *rowAxis)
      return std::nullopt;
    return dims;
  }

  auto transform = index.getDefiningOp<IndexTransformOpInterface>();
  if (!transform)
    return std::nullopt;
  std::optional<llvm::SmallVector<int64_t>> outer =
      traceLoopDims(transform.getIndex(), loopIdx, rowAxis);
  if (!outer)
    return std::nullopt;
  return transform.mapLoopDims(*outer, rowAxis);
}

llvm::SetVector<mlir::Operation *>
M::MAP::RowwisePhaseOpInterface::collectOperationsComputing(
    mlir::Value value, mlir::Value stopAt) {
  llvm::SetVector<mlir::Operation *> operations;
  llvm::SmallVector<mlir::Value> worklist = {value};
  while (!worklist.empty()) {
    mlir::Value next = worklist.pop_back_val();
    mlir::Operation *definition = next.getDefiningOp();
    if (next != stopAt && definition &&
        getOperation()->isProperAncestor(definition) &&
        operations.insert(definition))
      llvm::append_range(worklist, definition->getOperands());
  }
  return operations;
}

mlir::Value M::MAP::RowwisePhaseOpInterface::cloneComputationAtIndex(
    mlir::OpBuilder &builder, mlir::Value value, mlir::Value from,
    mlir::Value index) {
  mlir::IRMapping mapping;
  mapping.map(from, index);
  llvm::SmallVector<mlir::Operation *> operations =
      collectOperationsComputing(value, from).takeVector();
  llvm::sort(operations, [](mlir::Operation *a, mlir::Operation *b) {
    return a->isBeforeInBlock(b);
  });
  for (mlir::Operation *operation : operations)
    builder.clone(*operation, mapping);
  return mapping.lookupOrDefault(value);
}

M::MAP::StructuredIterOpInterface
M::MAP::StructuredIterOpInterface::rebuildWithOutputs(
    llvm::ArrayRef<unsigned> kept, mlir::TypeRange extraTypes,
    mlir::RewriterBase &rewriter) {
  mlir::Operation *op = getOperation();
  auto kernel = mlir::cast<IterOpInterface>(op);
  mlir::Value oldChain = kernel.getOutputChain();
  llvm::SmallVector<mlir::Type> types;
  for (unsigned idx : kept)
    types.push_back(op->getResult(idx).getType());
  llvm::append_range(types, extraTypes);
  if (oldChain)
    types.push_back(oldChain.getType());

  // Block arguments: [inputs..., outputs..., index].
  mlir::Block &body = op->getRegion(0).front();
  unsigned numInputs = kernel.getInputs().size();
  unsigned numOutputs = kernel.getOutputBlockArgs().size();
  llvm::BitVector dropArgs(body.getNumArguments());
  for (unsigned idx = 0; idx < numOutputs; ++idx)
    if (!llvm::is_contained(kept, idx))
      dropArgs.set(numInputs + idx);
  body.eraseArguments(dropArgs);
  unsigned indexPosition = body.getNumArguments() - 1;
  for (mlir::Type type : extraTypes)
    body.insertArgument(indexPosition++, type, op->getLoc());

  rewriter.setInsertionPoint(op);
  mlir::Operation *newOp = mlir::Operation::create(
      op->getLoc(), op->getName(), types, op->getOperands(),
      op->getDiscardableAttrDictionary(), op->getPropertiesStorage(),
      op->getSuccessors(), op->getNumRegions());
  rewriter.insert(newOp);
  newOp->getRegion(0).takeBody(op->getRegion(0));
  for (auto [newIdx, oldIdx] : llvm::enumerate(kept))
    rewriter.replaceAllUsesWith(op->getResult(oldIdx),
                                newOp->getResult(newIdx));
  if (oldChain)
    rewriter.replaceAllUsesWith(oldChain, newOp->getResults().back());
  rewriter.eraseOp(op);
  return mlir::cast<StructuredIterOpInterface>(newOp);
}

M::MAP::StructuredIterOpInterface
M::MAP::StructuredIterOpInterface::dropUnreadOutputs(
    mlir::RewriterBase &rewriter) {
  mlir::Operation *op = getOperation();
  auto kernel = mlir::cast<IterOpInterface>(op);
  llvm::SmallVector<unsigned> kept;
  llvm::SmallVector<mlir::Operation *> deadStores;
  for (auto [idx, arg] : llvm::enumerate(kernel.getOutputBlockArgs())) {
    if (!op->getResult(idx).use_empty() ||
        !llvm::all_of(arg.getUsers(), llvm::IsaPred<StoreOp>)) {
      kept.push_back(idx);
      continue;
    }
    llvm::append_range(deadStores, arg.getUsers());
  }
  if (kept.size() == kernel.getOutputBlockArgs().size())
    return *this;
  for (mlir::Operation *store : deadStores)
    rewriter.eraseOp(store);
  return rebuildWithOutputs(kept, mlir::TypeRange{}, rewriter);
}
