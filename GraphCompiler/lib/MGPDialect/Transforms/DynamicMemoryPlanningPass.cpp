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

#include "GraphCompiler/MGPDialect/Transforms/MGPTransforms.h"

#include "GraphCompiler/MGPDialect/Dialect/MGPBufferLifetimeAnalysis.h"
#include "GraphCompiler/MGPDialect/Dialect/MGPOps.h"
#include "GraphCompiler/MGPDialect/Dialect/MGPUtils.h"
#include "GraphCompiler/MGPDialect/Transforms/Utils.h"
#include "GraphCompiler/MOGGDialect/MOGGOps.h"
#include "MLRT/GraphRT/GRTDialect/GRTControlFlowInterface.h"
#include "MLRT/GraphRT/MEFDialect/MEFTypes.h"
#include "Mojo/POPDialect/POPDialect.h"
#include "Support/AssertStream.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/Debug.h"
#include <numeric>

#define DEBUG_TYPE "mgp-dynamic-memory-planning"

using namespace mlir;

namespace M::MGP {

// Generate support code for DynamicMemoryPlanningPass
#define GEN_PASS_DEF_DYNAMICMEMORYPLANNINGPASS
#include "GraphCompiler/MGPDialect/Transforms/MGPTransforms.h.inc"

namespace {

struct AllocInfo {
  MGP::BufferAllocOp alloc;
  Value runtimeSize;
  uint64_t alignment;
  SmallVector<Operation *> uses;
};

/// Returns true if `v` is computable from block arguments by arithmetic and
/// tensor_spec ops alone, i.e. an allocation size that is not data-dependent.
/// A routine is trivial when it neither takes nor returns a buffer or tensor:
/// its body is isolated, so its scalar operands are its only access to device
/// data. Results are cached per producing op in `trivial`.
bool isTriviallyComputable(Value v, DenseMap<Operation *, bool> &trivial) {
  Operation *producer = v.getDefiningOp();

  if (!producer)
    return true;

  if (auto it = trivial.find(producer); it != trivial.end())
    return it->second;

  auto cacheResult = [&](bool result) -> bool {
    trivial[producer] = result;
    return result;
  };

  auto isBufferFreeRoutine = [](Operation *op) {
    if (!isa<MOGG::AsyncRoutineOp>(op))
      return false;
    auto isDeviceValue = [](Type type) {
      return isa<DeviceBufferType, DeviceTensorType>(type);
    };
    return llvm::none_of(op->getOperandTypes(), isDeviceValue) &&
           llvm::none_of(op->getResultTypes(), isDeviceValue);
  };

  bool isTrivialOp = producer->hasTrait<OpTrait::ConstantLike>() ||
                     isa<KGEN::POP::POPDialect, mlir::index::IndexDialect>(
                         *producer->getDialect()) ||
                     isa<TensorExtractTensorSpecOp, TensorSpecCreateOp,
                         BufferAllocOp, TensorSpecGetDimOp>(*producer) ||
                     isBufferFreeRoutine(producer);
  if (!isTrivialOp)
    return cacheResult(false);

  auto trivialOperands =
      llvm::all_of(producer->getOperands(), [&](Value operand) {
        return isTriviallyComputable(operand, trivial);
      });

  return cacheResult(trivialOperands);
}

/// Returns the blocks whose allocations are planned, each with the chain its
/// pool is allocated on: `execute`, then every branch block in it that no loop
/// encloses. Regions are isolated from above, so each block's pool takes the
/// block's own chain argument; a block without one is not planned.
SmallVector<std::pair<Block *, Value>> getBlocksToPlan(Block *execute) {
  SmallVector<std::pair<Block *, Value>> blocks;
  auto addBlock = [&](Block *block) {
    auto chainArg = llvm::find_if(block->getArguments(), [](Value arg) {
      return isa<MLRT::MEF::ChainType>(arg.getType());
    });
    if (chainArg != block->args_end())
      blocks.emplace_back(block, *chainArg);
  };
  addBlock(execute);
  execute->walk([&](MLRT::GRT::GRTControlFlowInterface cfOp) {
    // TODO(GEX-4661): Plan blocks in loops too, once planning a large block
    // no longer slows the Mojo compile.
    if (cfOp.getFlavor() == MLRT::GRT::kLoopLike || !isAtMostOnce(cfOp))
      return;
    for (Region &region : cfOp->getRegions())
      for (Block &block : region)
        addBlock(&block);
  });
  return blocks;
}

/// Moves a region block's pool allocation and its bulk slice before the
/// earliest use of the pool that takes an input chain, and gates the
/// allocation on that use's input chains.
void deferPool(OpBuilder &builder, const BufferBuilderContext &builderContext,
               const DependencyTree &tree, ArrayRef<AllocInfo> allocs,
               Operation *poolAlloc, Operation *bulkSlice) {
  Operation *first = nullptr;
  for (const AllocInfo &info : allocs)
    for (Operation *use : info.uses)
      if (!getInputChainOpOperands(use).empty() &&
          (!first || tree.getTopoIndex(use) < tree.getTopoIndex(first)))
        first = use;
  if (!first)
    return;

  // A chain computed from a pool buffer would gate the pool on itself.
  SetVector<Operation *> poolUsers;
  getForwardSlice(bulkSlice, &poolUsers);
  SmallVector<Value> chains;
  for (OpOperand *chain : getInputChainOpOperands(first)) {
    Operation *producer = chain->get().getDefiningOp();
    if (!producer || !poolUsers.contains(producer))
      chains.push_back(chain->get());
  }

  poolAlloc->moveBefore(first);
  bulkSlice->moveBefore(first);
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(poolAlloc);
  [[maybe_unused]] LogicalResult gated =
      alsoWaitForChains(builder, builderContext, poolAlloc, chains);
  ASSERT_STREAM(succeeded(gated), "a pool allocation takes an input chain");
}

} // end namespace

class DynamicMemoryPlanningPass
    : public impl::DynamicMemoryPlanningPassBase<DynamicMemoryPlanningPass> {
  using Base::Base;

  void runOnOperation() override {
    ModelOp modelOp = getOperation();
    ExecuteState execState(modelOp->getContext(), modelOp);
    BufferBuilderContext builderContext =
        TensorBufferDialectInterface::getAllBufferBuilders(modelOp);

    // A region block gets its own pools, so a region that runs every step
    // makes one allocation per device rather than one per buffer.
    SmallVector<BufferAllocOp> allocsToDelete;
    for (auto [block, chain] : getBlocksToPlan(execState.execute))
      planBlock(execState, builderContext, block, chain, allocsToDelete);

    for (BufferAllocOp alloc : allocsToDelete)
      alloc.erase();
  }

  /// Plans `block`'s allocations into one pool per device, allocated on
  /// `chain`.
  void planBlock(ExecuteState &execState, BufferBuilderContext &builderContext,
                 Block *block, Value chain,
                 SmallVectorImpl<BufferAllocOp> &allocsToDelete) {
    ModelOp modelOp = getOperation();

    auto getDeviceContext = [&modelOp](DeviceRefAttr dev,
                                       ArrayRef<BlockArgument> devices) {
      for (auto [deviceRefAttr, deviceContext] :
           llvm::zip_equal(modelOp.getDevices(), devices))
        if (deviceRefAttr == dev)
          return std::optional<Value>(deviceContext);
      return std::optional<Value>();
    };

    auto &analysis = getAnalysis<BufferLifetimeAnalysisPass>();
    OpBuilder &execBuilder = execState.builder;

    DependencyTree &tree = analysis.getDepTree(block);

    llvm::MapVector<DeviceRefAttr, SmallVector<AllocInfo>> deviceToAllocs;

    DenseMap<Operation *, bool> trivialVals;

    for (auto allocOp : block->getOps<MGP::BufferAllocOp>()) {
      // TODO(GEX-557): Plan CPU allocations too.
      if (allocOp.getDevice().getLabel() == kCPULabel)
        continue;

      ErrorOr<SmallVector<Operation *>> allocUses = getAllocUses(allocOp);

      if (allocUses.isError() || allocUses->empty())
        continue;

      if (!isTriviallyComputable(allocOp.getRuntimeSize(), trivialVals))
        continue;

      SmallVector<Operation *> uses;
      bool ineligibleAlloc = false;
      for (auto *use : allocUses.get()) {
        if (!tree.contains(use)) {
          ineligibleAlloc = true;
          break;
        }
        uses.push_back(use);
      }

      if (ineligibleAlloc)
        continue;

      // A slice keeps the whole pool alive, so a buffer that a region block
      // returns stays separate: in the pool, it would hold every buffer of the
      // block for as long as the enclosing block uses it.
      if (block != execState.execute &&
          llvm::is_contained(uses, block->getTerminator()))
        continue;

      SmallVector<AllocInfo> &allocs = deviceToAllocs[allocOp.getDevice()];
      allocs.push_back({allocOp, allocOp.getRuntimeSize(),
                        allocOp.getRawAlign(), std::move(uses)});
    }

    // At the block start, for readability.
    execBuilder.setInsertionPointToStart(block);

    DenseMap<Operation *, unsigned> blockIndex;
    for (auto [idx, op] : llvm::enumerate(*block))
      blockIndex[&op] = idx;

    for (auto &[device, allocs] : deviceToAllocs) {
      if (allocs.size() <= 1)
        continue;

      // Plan allocations in the order of their first uses. Multi-device models
      // typically have the same allocations replicated across each device, and
      // this ordering helps ensure each `mgp.buffer.plan` operation is
      // identical and can then be CSE'ed.
      DenseMap<Operation *, unsigned> firstUseIndex;
      for (const AllocInfo &info : allocs) {
        unsigned minIdx = std::numeric_limits<unsigned>::max();
        for (Operation *use : info.uses)
          minIdx = std::min(minIdx, blockIndex.at(use));
        firstUseIndex[info.alloc] = minIdx;
      }

      llvm::stable_sort(allocs, [&](const auto &a, const auto &b) {
        return firstUseIndex.at(a.alloc) < firstUseIndex.at(b.alloc);
      });

      SmallVector<int64_t> alignments;
      SmallVector<Value> runtimeSizes;

      // The pool is aligned to the LCM of all alignments.
      uint64_t totalAlignment = 1;
      for (const AllocInfo &a : allocs) {
        runtimeSizes.push_back(a.runtimeSize);
        alignments.push_back(static_cast<int64_t>(a.alignment));
        totalAlignment = std::lcm(totalAlignment, a.alignment);
      }

      // canShare[i][j] is set iff all uses of i run after all uses of j, or
      // vice versa.
      size_t n = allocs.size();
      llvm::SmallBitVector canShare(n * n);
      for (size_t i : llvm::seq(n)) {
        for (size_t j : llvm::seq(i + 1, n)) {
          if (tree.executesAfter(allocs[i].uses, allocs[j].uses) ||
              tree.executesAfter(allocs[j].uses, allocs[i].uses)) {
            canShare.set(i * n + j);
            canShare.set(j * n + i);
          }
        }
      }

      auto locations = llvm::map_to_vector(
          allocs, [](const AllocInfo &alloc) { return alloc.alloc->getLoc(); });

      auto loc = execBuilder.getFusedLoc(locations);
      MGPBufferBuilder &bufferBuilder = builderContext.getBufferBuilder(device);

      // A region is isolated from above, so its pool reuses the device
      // context its allocations take.
      std::optional<Value> deviceContext =
          block == execState.execute
              ? getDeviceContext(device, modelOp.getExecuteDevices())
              : std::optional<Value>(allocs.front().alloc.getDeviceContext());
      ASSERT_STREAM(deviceContext, "Could not find device context for device");

      auto bufferPlanOp = BufferPlanOp::create(execBuilder, loc, runtimeSizes,
                                               alignments, canShare);

      TypedValue<IndexType> poolSize = bufferPlanOp.getHighWatermark();

      Value alloc = bufferBuilder.bufferAlloc(
          execBuilder, loc, getContextForBlock(block), chain, poolSize,
          deviceContext.value(), totalAlignment);

      auto memPoolBuffer = cast<TypedValue<DeviceBufferType>>(alloc);

      // One bulk-slice op rather than N buffer.slice ops: sequence fusion can
      // duplicate each slice op independently (O(N) fan-out).
      SmallVector<Value> offsets(bufferPlanOp.getOffsets().begin(),
                                 bufferPlanOp.getOffsets().end());
      SmallVector<Value> sizes;
      for (const AllocInfo &a : allocs)
        sizes.push_back(a.runtimeSize);

      auto bulkSliceOp =
          BufferBulkSliceOp::create(execBuilder, loc, memPoolBuffer,
                                    deviceContext.value(), offsets, sizes);

      for (size_t i = 0; i < allocs.size(); ++i) {
        allocs[i].alloc->replaceAllUsesWith(
            ValueRange{bulkSliceOp.getOutBuffers()[i]});
        allocsToDelete.push_back(allocs[i].alloc);
      }

      // A branch starts as soon as its condition is ready, before its other
      // inputs are, so a pool on the branch's own chain would be allocated in
      // every branch at once.
      if (block != execState.execute)
        deferPool(execBuilder, builderContext, tree, allocs,
                  memPoolBuffer.getDefiningOp(), bulkSliceOp);
    }

    if (block != execState.execute) {
      [[maybe_unused]] bool sorted = sortTopologically(block);
      ASSERT_STREAM(sorted, "deferring a pool must not create a cycle");
    }
  }
};
} // namespace M::MGP
