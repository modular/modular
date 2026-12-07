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

#include "GraphCompiler/MGPDialect/Dialect/MGPOps.h"
#include "GraphCompiler/MGPDialect/Transforms/MGPTransforms.h"
#include "MLRT/GraphRT/GRTDialect/GRTOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/BitVector.h"

using namespace mlir;

namespace M::MGP {

#define GEN_PASS_DEF_SINKCACHEDREADSINTOCONTROLFLOWPASS
#include "GraphCompiler/MGPDialect/Transforms/MGPTransforms.h.inc"

namespace {

/// Returns the position of `value` among the inputs of `ifOp`, adding it as
/// an input of both branches if it is not one yet.
static unsigned getOrAddInput(MLRT::GRT::IfOp ifOp, Value value) {
  for (auto [index, input] : llvm::enumerate(ifOp.getInputs()))
    if (input == value)
      return index;
  ifOp.getInputsMutable().append(value);
  for (Region *region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()})
    region->front().addArgument(value.getType(), value.getLoc());
  return ifOp.getInputs().size() - 1;
}

/// Reads each cached buffer that `ifOp` takes as an input in the branches
/// that use it instead.
static void sinkCachedReads(MLRT::GRT::IfOp ifOp) {
  llvm::BitVector sunk(ifOp.getInputs().size());
  for (unsigned index = 0, e = ifOp.getInputs().size(); index < e; ++index) {
    auto read = ifOp.getInputs()[index].getDefiningOp<BufferGetCachedOp>();
    if (!read || read.getOptionalMemStorageHandle())
      continue;
    Operation *slot = read.getBBufferSlot().getDefiningOp();
    if (!slot || !slot->hasTrait<OpTrait::ConstantLike>())
      continue;
    unsigned chain = getOrAddInput(ifOp, read.getInChain());
    unsigned context = getOrAddInput(ifOp, read.getTheContext());
    for (Region *region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()}) {
      Block &block = region->front();
      BlockArgument arg = block.getArgument(index);
      if (arg.use_empty())
        continue;
      OpBuilder builder = OpBuilder::atBlockBegin(&block);
      IRMapping mapping;
      mapping.map(read.getInChain(), block.getArgument(chain));
      mapping.map(read.getTheContext(), block.getArgument(context));
      mapping.map(read.getBBufferSlot(), builder.clone(*slot)->getResult(0));
      arg.replaceAllUsesWith(builder.clone(*read, mapping)->getResult(0));
    }
    sunk.set(index);
  }
  if (sunk.none())
    return;
  sunk.resize(ifOp.getInputs().size());
  for (Region *region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()})
    region->front().eraseArguments(sunk);
  SmallVector<Operation *> reads;
  for (int index = sunk.size() - 1; index >= 0; --index) {
    if (!sunk.test(index))
      continue;
    reads.push_back(ifOp.getInputs()[index].getDefiningOp());
    ifOp.getInputsMutable().erase(index);
  }
  for (Operation *read : reads)
    if (read->use_empty())
      read->erase();
}

// TODO(GEX-4696): A grt.if takes a cached read as an input only because
// constant work moves out of its branches before it is cached. Caching that
// work from inside the branches would make this pass unnecessary.
struct SinkCachedReadsIntoControlFlowPass
    : public impl::SinkCachedReadsIntoControlFlowPassBase<
          SinkCachedReadsIntoControlFlowPass> {
  void runOnOperation() override {
    // Pre-order: a read that moves into a branch can then move into an if
    // nested in that branch.
    getOperation().getExecuteBlock()->walk<WalkOrder::PreOrder>(
        [](MLRT::GRT::IfOp ifOp) { sinkCachedReads(ifOp); });
  }
};

} // namespace
} // namespace M::MGP
