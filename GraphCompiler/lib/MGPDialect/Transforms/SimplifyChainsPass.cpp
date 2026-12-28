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

#include "GraphCompiler/MGPDialect/Dialect/MGPOps.h"
#include "GraphCompiler/MGPDialect/Transforms/AsyncDataflowDependencies.h"
#include "GraphCompiler/MGPDialect/Transforms/ReachabilityFilter.h"
#include "GraphCompiler/MGPDialect/Transforms/Utils.h"
#include "MLRT/GraphRT/GRTDialect/GRTChainInterface.h"
#include "MLRT/GraphRT/GRTDialect/GRTOps.h"
#include "MLRT/GraphRT/MEFDialect/MEFTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include "Support/Compiler/Threading.h"

#include <queue>

using namespace mlir;

#define DEBUG_TYPE "mgp-simplify-chains-pass"

namespace M::MGP {

// Generate support code for SimplifyChainsPass
#define GEN_PASS_DEF_SIMPLIFYCHAINSPASS
#include "GraphCompiler/MGPDialect/Transforms/MGPTransforms.h.inc"

namespace {

ValueRange getGatingAncestors(ReachabilityNode node) {
  auto op = llvm::dyn_cast<Operation *>(node);
  if (!op)
    return ValueRange{};

  if (auto cfOp = dyn_cast<MLRT::GRT::GRTControlFlowInterface>(op))
    // Only the extra strict operands are gating for control flow ops.
    return cfOp.getStrictExtraOperands();

  if (isa<MLRT::MEF::NonStrictInterface>(op))
    return ValueRange{};
  return op->getOperands();
}

void reportChainCycle(ArrayRef<Operation *> cycle) {
  emitCycleDiagnostic(cycle, "dataflow cycle in gating operands");
}

SmallVector<Value> accumulatePrimitiveChains(Value chain) {
  SmallVector<Value> result;

  std::queue<Value> stack;
  stack.push(chain);

  llvm::SmallDenseSet<Value> visited;

  // Look through grt.chain.create ops.
  while (!stack.empty()) {
    Value top = stack.front();
    stack.pop();

    if (!visited.insert(top).second)
      continue;

    if (auto chain = top.getDefiningOp<MLRT::GRT::ChainCreateOp>()) {
      for (auto input : chain.getInputChains())
        stack.push(input);

      continue;
    }

    result.push_back(top);
  }

  return result;
}

//===----------------------------------------------------------------------===//
// SimplifyChainsPass
//===----------------------------------------------------------------------===//

class SimplifyChainsPass
    : public impl::SimplifyChainsPassBase<SimplifyChainsPass> {
  using Base::Base;

  using Filter = ReachabilityFilter<4>;

  /// Eliminate inputs to `grt.chain.create` operations that are implied ready
  /// by other inputs. Given a chain create op:
  ///
  /// %X = grt.chain.create(%0, %1, %2)
  ///
  /// this walks the transitive gating inputs of the producers of %0, %1, and %2
  /// and deletes any of %0, %1, %2 reachable from another.
  static SmallVector<Value>
  eliminateImpliedByOperands(MLRT::GRT::ChainCreateOp chainCreate,
                             const Filter &filter) {
    llvm::SmallSetVector<Value, 16> needles;
    for (Value chain : chainCreate.getInputChains()) {
      for (Value primitive : accumulatePrimitiveChains(chain))
        needles.insert(primitive);
    }

    return eliminateImpliedValues(needles.getArrayRef(), filter,
                                  getGatingAncestors);
  }

  void runOnOperation() override {
    ModelOp modelOp = getOperation();

    SmallVector<MLRT::GRT::ChainCreateOp> chainCreates;

    modelOp.walk(
        [&](MLRT::GRT::ChainCreateOp op) { chainCreates.push_back(op); });

    using CacheT =
        SmallVector<std::pair<MLRT::GRT::ChainCreateOp, SmallVector<Value>>>;

    auto consolidate = [](CacheT &source, MutableArrayRef<CacheT> others) {
      for (CacheT &other : others)
        source.append(std::move(other));
    };

    ValueSetVector roots;
    for (MLRT::GRT::ChainCreateOp chainCreate : chainCreates)
      for (Value chain : chainCreate.getInputChains())
        for (Value primitive : accumulatePrimitiveChains(chain))
          roots.insert(primitive);

    FailureOr<Filter> filter = Filter::build(
        roots.getArrayRef(), getGatingAncestors, reportChainCycle);
    if (failed(filter))
      return signalPassFailure();
    auto func = [&](CacheT &cache, MLRT::GRT::ChainCreateOp op) {
      cache.emplace_back(op, eliminateImpliedByOperands(op, *filter));
      return success();
    };

    CacheT cache;
    cache.reserve(chainCreates.size());

    [[maybe_unused]] auto result = failableParallelForEach(
        &getContext(), chainCreates, func, cache, consolidate);

    ASSERT_STREAM(succeeded(result), "processing chain create ops failed");

    for (auto &[chainOp, values] : cache)
      chainOp.setInputChains(values);

    RewritePatternSet patterns(&getContext());
    MLRT::GRT::ChainCreateOp::getCanonicalizationPatterns(patterns,
                                                          &getContext());

    auto asOperations = llvm::to_vector_of<Operation *>(chainCreates);

    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
    (void)applyOpPatternsGreedily(asOperations, std::move(patterns), config);
  }
};

} // namespace

} // namespace M::MGP
