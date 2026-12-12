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

#include "FrameEvaluation.h"
#include "FrameAnalysis.h"
#include "Mojo/CODialect/COOps.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/POPDialect/POPTypes.h"
#include "SuspendCrossings.h"
#include "llvm/ADT/SetVector.h"
#include <memory>

using namespace M;
using namespace KGEN;
using namespace POP;
using namespace CO;
using llvm::BitVector;

namespace {

/// The frame slot type that replaces a stack allocation: the element type for
/// a single element, an array for more.
Type allocationFrameType(StackAllocationOp stackAllocation) {
  int64_t count = cast<IntegerAttr>(stackAllocation.getCount()).getInt();
  if (count == 1)
    return stackAllocation.getType().getElementType();
  return POP::ArrayType::get(stackAllocation.getCount(),
                             stackAllocation.getType().getElementType());
}

/// Liveness analysis in two passes over the reachable blocks: a postorder
/// sweep that applies each block's transfer function, then back-edge
/// propagation through the loops the CFG closes.
///
/// Blocks unreachable from the entry keep an empty live-in set.
BitVector liveAnalysisTwoPass(const Analysis &analysis, bool isHot) {
  unsigned numValues = analysis.allValues.size();
  DenseMap<VirtualBlock, BitVector> liveIn;
  for (auto &[head, info] : analysis.cfg)
    liveIn.try_emplace(head, numValues);

  for (auto [index, block] : llvm::enumerate(analysis.postorder)) {
    BitVector successorJoin(numValues);
    // A successor later in the postorder is reached by a back edge.
    for (VirtualBlock successor : analysis.cfg.at(block).successors)
      if (analysis.postorderIndex.at(successor) < index)
        successorJoin |= liveIn.at(successor);
    liveIn.at(block) = transferFunctionOperands(analysis, block, numValues)(
        std::move(successorJoin));
  }

  propagateBackEdges(analysis, liveIn);

  BitVector frameValues(numValues);
  for (VirtualBlock resumeBlock : analysis.resumeBlocks)
    frameValues |= liveIn.at(resumeBlock);
  if (!isHot)
    frameValues |= liveIn.at(analysis.entryBlock);
  // An unmarked allocation has no lifetime markers to bound it, so keep it in
  // the frame unconditionally.
  // TODO(stumpOS): frame only the allocations a framed value derives from,
  // instead of every unmarked allocation, once that precise walk gets its own
  // review.
  for (StackAllocationOp allocation : analysis.unmarkedAllocations)
    frameValues.set(analysis.valueToIndex.at(allocation->getResult(0)));
  return frameValues;
}

/// Answers the frame queries from liveness and the suspend crossings.
class LiveFrame final : public FrameInterface {
public:
  LiveFrame(Analysis analysis, BitVector frameValues,
            SuspendCrossings crossings, bool isHot)
      : analysis(std::move(analysis)), frameValues(std::move(frameValues)),
        crossings(std::move(crossings)), isHot(isHot) {}

  bool isTracked(Operation *op) override {
    return analysis.opToVirtualBlock.contains(op);
  }

  bool crossesSuspend(OpOperand &use) override {
    if (!isHot && isFunctionArgument(use.get()))
      return true;
    return crossings.crosses(definingVirtualBlock(use.get()),
                             lookupVirtualBlock(use.getOwner()));
  }

  bool suspendBetween(Operation *from, Operation *to) override {
    VirtualBlock fromBlock = lookupVirtualBlock(from);
    VirtualBlock toBlock = lookupVirtualBlock(to);
    if (!crossings.isReachableFrom(fromBlock, toBlock))
      return true;
    return crossings.crosses(fromBlock, toBlock);
  }

  bool isAfterSuspend(Operation *op) override {
    return crossings.isAfterSuspend(lookupVirtualBlock(op));
  }

  ArrayRef<VirtualBlock> firstStateVirtualBlocks() override {
    return firstStateBlocks;
  }

  const DenseSet<CO::SuspendOp> &firstSuspends() override {
    return firstSuspendOps;
  }

  void registerClone(Operation *clone, Operation *original,
                     Operation *user) override {
    analysis.opToVirtualBlock[clone] = lookupVirtualBlock(user);
    clones.insert(clone);
    clonedOriginals.push_back(original);
  }

  /// Records the clones and assigns the frame slot of every non-argument
  /// framed value.
  void assignFrameSlots(FrameData &frameData) {
    for (Operation *clone : clones) {
      Value result = clone->getResult(0);
      analysis.valueToIndex[result] = analysis.allValues.size();
      analysis.allValues.push_back(result);
    }
    frameValues.resize(analysis.allValues.size());
    for (Operation *original : clonedOriginals)
      frameValues.reset(analysis.valueToIndex.at(original->getResult(0)));
    for (Operation *clone : clones)
      for (OpOperand &use : clone->getOpOperands())
        if (crossesSuspend(use))
          frameValues.set(analysis.valueToIndex.at(use.get()));

    // Function arguments get their slots after these.
    for (unsigned index : frameValues.set_bits()) {
      Value value = analysis.allValues[index];
      if (isFunctionArgument(value))
        continue;
      auto allocation = value.getDefiningOp<StackAllocationOp>();
      frameData.valueToIndexInFrame.insert(
          {value, frameData.frameTypes.size()});
      frameData.frameTypes.push_back(
          allocation ? allocationFrameType(allocation) : value.getType());
    }
  }
  /// Returns whether `value` is a tracked frame variable.
  bool isInFrame(Value value) const {
    auto index = analysis.valueToIndex.find(value);
    return index != analysis.valueToIndex.end() &&
           frameValues.test(index->second);
  }

  /// Whether the lowering erases `op` while rewriting the frame accesses.
  static bool erasedByLowering(Operation *op, const FrameData &frameData) {
    if (auto allocation = dyn_cast<StackAllocationOp>(op))
      return frameData.valueToIndexInFrame.contains(allocation.getResult());
    if (isa<StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(op)) {
      if (op->getNumOperands() == 0)
        return true;
      return llvm::all_of(op->getOperands(), [&](Value operand) {
        return frameData.valueToIndexInFrame.contains(operand);
      });
    }
    return false;
  }

  /// Records the virtual blocks the entry reaches without passing a suspend on
  /// any path.
  void collectFirstState(const FrameData &frameData) {
    for (auto &[head, info] : analysis.cfg) {
      if (isa<SuspendOp>(info.lastOp) &&
          crossings.isReachableWithoutSuspend(head))
        firstSuspendOps.insert(cast<SuspendOp>(info.lastOp));
      if (!crossings.isReachable(head) || crossings.isAfterSuspend(head))
        continue;
      firstStateBlocks.push_back(erasedByLowering(head, frameData) ? info.lastOp
                                                                   : head);
    }
    llvm::stable_sort(firstStateBlocks, [&](Operation *a, Operation *b) {
      return analysis.postorderIndex.at(lookupVirtualBlock(a)) >
             analysis.postorderIndex.at(lookupVirtualBlock(b));
    });
  }

private:
  VirtualBlock lookupVirtualBlock(Operation *op) const {
    auto it = analysis.opToVirtualBlock.find(op);
    assert(it != analysis.opToVirtualBlock.end() &&
           "op was removed from the function after frame analysis");
    return it->second;
  }

  VirtualBlock definingVirtualBlock(Value value) const {
    if (Operation *definingOp = value.getDefiningOp())
      return lookupVirtualBlock(definingOp);
    return analysis.blockToVirtualBlock.at(
        cast<BlockArgument>(value).getOwner());
  }

  static bool isFunctionArgument(Value value) {
    auto argument = dyn_cast<BlockArgument>(value);
    return argument && isa<FuncOp>(argument.getOwner()->getParentOp());
  }

  Analysis analysis;
  BitVector frameValues;
  SuspendCrossings crossings;
  bool isHot;
  llvm::SetVector<Operation *> clones;
  SmallVector<Operation *> clonedOriginals;
  SmallVector<Operation *> firstStateBlocks;
  DenseSet<CO::SuspendOp> firstSuspendOps;
};
} // namespace

void M::KGEN::evaluateFrameByLiveness(
    FrameData &frameData, FuncOp originalFunction, Value errorValue,
    Value resultValue, FrameStateTransform rematerializeFrameValues,
    bool isHot) {
  Analysis analysis = analyze(originalFunction);
  SuspendCrossings crossings(analysis);
  BitVector frameValues = liveAnalysisTwoPass(analysis, isHot);
  auto frame = std::make_unique<LiveFrame>(
      std::move(analysis), std::move(frameValues), std::move(crossings), isHot);
  rematerializeFrameValues(originalFunction, *frame);
  frame->assignFrameSlots(frameData);

  // Arguments go after every other value, in argument order. A hot start
  // frames only the arguments the resume reads; a cold start frames every
  // argument that is used at all.
  unsigned offset = frameData.frameTypes.size();
  unsigned numFrameArguments = 0;
  for (auto [index, functionArg] :
       llvm::enumerate(originalFunction.getRegion().front().getArguments())) {
    if (functionArg == errorValue || functionArg == resultValue)
      continue;
    if (!frame->isInFrame(functionArg) && (isHot || functionArg.use_empty()))
      continue;
    frameData.valueToIndexInFrame.insert(
        {functionArg, offset + numFrameArguments});
    frameData.frameTypes.push_back(functionArg.getType());
    frameData.argsInFrame.push_back(
        FrameData::ArgInFrame(index, offset + numFrameArguments));
    ++numFrameArguments;
  }

  frame->collectFirstState(frameData);
  frameData.frame = std::move(frame);
}
