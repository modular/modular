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
#include "GraphCompiler/MGPDialect/Transforms/Utils.h"
#include "MLRT/GraphRT/GRTDialect/GRTChainInterface.h"
#include "MLRT/GraphRT/GRTDialect/GRTOps.h"
#include "MLRT/GraphRT/MEFDialect/MEFTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/PointerUnion.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include "Support/Compiler/Threading.h"

#include <array>
#include <limits>
#include <queue>
#include <vector>

using namespace mlir;

#define DEBUG_TYPE "mgp-simplify-chains-pass"

namespace M::MGP {

// Generate support code for SimplifyChainsPass
#define GEN_PASS_DEF_SIMPLIFYCHAINSPASS
#include "GraphCompiler/MGPDialect/Transforms/MGPTransforms.h.inc"

namespace {

ValueRange getGatingOperands(Operation *op) {
  if (!op)
    return ValueRange{};

  if (auto cfOp = dyn_cast<MLRT::GRT::GRTControlFlowInterface>(op))
    // Only the extra strict operands are gating for control flow ops.
    return cfOp.getStrictExtraOperands();

  if (isa<MLRT::MEF::NonStrictInterface>(op))
    return ValueRange{};
  return op->getOperands();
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
// ReachabilityFilter
//===----------------------------------------------------------------------===//

/// Rules out ancestry in the gating graph in constant time. Each node has a
/// position in several topological orders, and a node can be an ancestor of
/// another only if it comes first in all of them (FELINE, Veloso et al., EDBT
/// 2014, which uses two). The nodes are the producing ops, plus block
/// arguments, which have none.
///
/// Plot each node at (x, y), its indices in two of the orders. Both orders put
/// a node after its operands, so every edge goes up and to the right, and
/// every descendant of `u` lies in the quadrant above and to the right of it:
///
///     y
///     ^
///     |        a     :     d
///     |              :
///     |   . . . . . .u . . . . . .
///     |              :
///     |        b     :     c
///     +-------------------------------> x
///
/// Only `d` can be a descendant of `u`. Neither `a` nor `c` can be related to
/// `u`, and `b` can only be an ancestor of it. Each further order narrows the
/// region the same way. A node in it need not be a descendant, so the filter
/// can rule ancestry out but not confirm it.
template <unsigned NumOrders>
class ReachabilityFilter {
public:
  struct Position {
    std::array<unsigned, NumOrders> index = {};

    /// If node a reaches node b, then position(a) precedes position(b). This
    /// is a partial order.
    bool precedes(const Position &other) const {
      return llvm::all_of(llvm::seq(NumOrders), [&](unsigned order) {
        return index[order] < other.index[order];
      });
    }

    /// Returns true if this position has the same index as `other` in at
    /// least one order. Each order gives each node a unique index, so if
    /// `other` is the minimum of a set of positions, only a node that sets
    /// that minimum in some order returns true. Removing any other node from
    /// the set does not change its minimum.
    bool atBoundaryOf(const Position &other) const {
      return llvm::any_of(llvm::seq(NumOrders), [&](unsigned order) {
        return index[order] == other.index[order];
      });
    }

    /// The identity of `min`: no position comes after it in any order.
    static Position unbounded() {
      Position p;
      p.index.fill(std::numeric_limits<unsigned>::max());
      return p;
    }

    /// The componentwise minimum of `lhs` and `rhs`. This is the smallest
    /// position that bounds both.
    static Position min(const Position &lhs, const Position &rhs) {
      Position p;
      for (unsigned order : llvm::seq(NumOrders))
        p.index[order] = std::min(lhs.index[order], rhs.index[order]);
      return p;
    }
  };

  /// Indexes the gating graph above the input chains of `chainCreates`.
  /// Emits an error and fails if that graph has a cycle.
  static FailureOr<ReachabilityFilter>
  build(ArrayRef<MLRT::GRT::ChainCreateOp> chainCreates);

  unsigned getNodeId(Operation *op) const { return nodes.at(op); }

  unsigned getNodeId(Value v) const {
    if (auto arg = dyn_cast<BlockArgument>(v))
      return nodes.at(arg);
    return getNodeId(v.getDefiningOp());
  }

  Position getPosition(Value value) const {
    return positions[getNodeId(value)];
  }

  Position getPosition(Operation *op) const { return positions[nodes.at(op)]; }

  /// Returns false if no node at `from` can be an ancestor of a node at `to`.
  bool mayReach(Position from, Position to) const { return from.precedes(to); }

  /// Returns false if no node at `from` can be an ancestor of `to`.
  bool mayReach(Position from, Operation *to) const {
    return mayReach(from, getPosition(to));
  }

  /// Returns the componentwise minimum position of `values`. It precedes every
  /// position that one of `values` precedes, so `mayReach` from it is false
  /// for an op that none of `values` can reach.
  template <typename Range>
  Position getBounds(Range &&values) const {
    return llvm::accumulate(
        llvm::map_range(values, [&](Value v) { return getPosition(v); }),
        Position::unbounded(), Position::min);
  }

private:
  ReachabilityFilter() = default;

  void emitCycleError(ArrayRef<Operation *> producers,
                      llvm::function_ref<bool(unsigned)> isUnordered) const;

  using Key = llvm::PointerUnion<Operation *, BlockArgument>;

  llvm::DenseMap<Key, unsigned> nodes;
  std::vector<Position> positions;
};

template <unsigned NumOrders>
FailureOr<ReachabilityFilter<NumOrders>> ReachabilityFilter<NumOrders>::build(
    ArrayRef<MLRT::GRT::ChainCreateOp> chainCreates) {
  ReachabilityFilter filter;
  auto &nodes = filter.nodes;
  auto &positions = filter.positions;

  SmallVector<Operation *> producers;
  SmallVector<Operation *> worklist;
  auto addValue = [&](Value value) {
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      if (nodes.try_emplace(arg, producers.size()).second)
        producers.push_back(nullptr);
    } else {
      Operation *op = cast<OpResult>(value).getOwner();
      if (nodes.try_emplace(op, producers.size()).second) {
        producers.push_back(op);
        worklist.push_back(op);
      }
    }
  };

  for (auto chainCreate : chainCreates)
    for (Value chain : chainCreate.getInputChains())
      for (Value primitive : accumulatePrimitiveChains(chain))
        addValue(primitive);

  while (!worklist.empty()) {
    for (Value operand : getGatingOperands(worklist.pop_back_val()))
      addValue(operand);
  }

  size_t numNodes = producers.size();
  std::vector<SmallVector<unsigned>> users(numNodes);
  std::vector<unsigned> numPreds(numNodes, 0);
  for (auto [node, op] : llvm::enumerate(producers)) {
    llvm::SmallDenseSet<unsigned, 8> preds;
    for (Value operand : getGatingOperands(op)) {
      unsigned pred = filter.getNodeId(operand);
      if (preds.insert(pred).second) {
        users[pred].push_back(node);
        ++numPreds[node];
      }
    }
  }

  positions.resize(numNodes);

  // Sorts the nodes into `order`, or emits an error if they have a cycle.
  auto sortInto = [&](unsigned order) -> LogicalResult {
    // The first order takes the most recently readied node first, a
    // depth-first order. Each later order takes first the ready node that
    // comes latest in the earlier orders combined, so that pairs the earlier
    // orders agree on are as often as possible reversed.
    uint64_t pushes = 0;
    auto priority = [&](unsigned node) {
      if (order == 0)
        return std::make_pair(pushes++, node);
      ArrayRef<unsigned> earlier =
          ArrayRef(positions[node].index).take_front(order);
      return std::make_pair(llvm::sum_of(earlier, uint64_t{0}), node);
    };

    std::vector<unsigned> remainingPreds = numPreds;
    std::priority_queue<std::pair<uint64_t, unsigned>> ready;
    for (unsigned node : llvm::seq<unsigned>(numNodes))
      if (!remainingPreds[node])
        ready.push(priority(node));

    unsigned next = 0;
    while (!ready.empty()) {
      unsigned node = ready.top().second;
      ready.pop();
      positions[node].index[order] = next++;
      for (unsigned user : users[node])
        if (--remainingPreds[user] == 0)
          ready.push(priority(user));
    }

    // Nodes the sort could not order are on a cycle or downstream of one.
    if (next != numNodes) {
      filter.emitCycleError(
          producers, [&](unsigned node) { return remainingPreds[node] != 0; });
      return failure();
    }
    return success();
  };

  for (unsigned order : llvm::seq(NumOrders))
    if (failed(sortInto(order)))
      return failure();

  return filter;
}

/// Emits an error on one cycle among the nodes that `isUnordered`. Each such
/// node has a predecessor that is also unordered, so following those
/// predecessors from any of them must come back to a node already seen.
template <unsigned NumOrders>
void ReachabilityFilter<NumOrders>::emitCycleError(
    ArrayRef<Operation *> producers,
    llvm::function_ref<bool(unsigned)> isUnordered) const {
  auto getUnorderedPred = [&](unsigned node) {
    for (Value operand : getGatingOperands(producers[node])) {
      unsigned pred = getNodeId(operand);
      if (isUnordered(pred))
        return pred;
    }
    llvm_unreachable("an unordered node has an unordered predecessor");
  };

  SmallVector<unsigned> path;
  DenseMap<unsigned, unsigned> pathIndex;
  unsigned node =
      *llvm::find_if(llvm::seq<unsigned>(producers.size()), isUnordered);
  while (pathIndex.try_emplace(node, path.size()).second) {
    path.push_back(node);
    node = getUnorderedPred(node);
  }

  // The path runs against dataflow; the cycle starts at the repeated node.
  SmallVector<Operation *> cycle;
  for (unsigned member :
       llvm::reverse(ArrayRef(path).drop_front(pathIndex[node])))
    cycle.push_back(producers[member]);

  InFlightDiagnostic diag =
      cycle.front()->emitError("dataflow cycle in gating operands");
  for (Operation *op : llvm::drop_begin(cycle))
    diag.attachNote(op->getLoc()) << "cycle continues here";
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
  static SmallVector<Value, 16>
  eliminateImpliedByOperands(MLRT::GRT::ChainCreateOp chainCreate,
                             const Filter &filter) {
    llvm::SmallSetVector<Value, 16> needles;
    for (auto arg : chainCreate.getInputChains()) {
      for (auto needle : accumulatePrimitiveChains(arg))
        needles.insert(needle);
    }

    llvm::SmallDenseSet<Value, 16> unfound;
    unfound.insert_range(needles);

    // The walk does not expand an op that `bound` cannot reach, since no
    // unfound needle can be its ancestor.
    Filter::Position bound = filter.getBounds(unfound);

    llvm::SmallDenseSet<Value, 16> found;
    llvm::DenseSet<Operation *> visited;
    SmallVector<Operation *> worklist;

    auto visitOperands = [&](Operation *op) {
      for (Value operand : getGatingOperands(op)) {
        if (unfound.erase(operand)) {
          found.insert(operand);

          // Removing a needle changes the bound only if the needle sets the
          // bound in some order.
          Filter::Position removed = filter.getPosition(operand);
          if (removed.atBoundaryOf(bound))
            bound = filter.getBounds(unfound);
        }
        Operation *producer = operand.getDefiningOp();
        if (producer && filter.mayReach(bound, producer) &&
            visited.insert(producer).second)
          worklist.push_back(producer);
      }
    };

    for (Value needle : needles)
      visitOperands(needle.getDefiningOp());

    while (!unfound.empty() && !worklist.empty())
      visitOperands(worklist.pop_back_val());

    return llvm::filter_to_vector<16>(
        needles, [&](Value needle) { return !found.contains(needle); });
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

    FailureOr<Filter> filter = Filter::build(chainCreates);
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
