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

#ifndef GRAPHCOMPILER_MGPDIALECT_TRANSFORMS_REACHABILITYFILTER_H
#define GRAPHCOMPILER_MGPDIALECT_TRANSFORMS_REACHABILITYFILTER_H

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/PointerUnion.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include "Support/LLVMCompilerForwardDecls.h"
#include "Support/LLVMForwardDecls.h"
#include "Support/LogicalResult.h"

#include <algorithm>
#include <array>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace M::MGP {

/// A value's producer, or the block argument itself. Values produced by one op
/// share a node, so positions, sorts and worklists scale with producers rather
/// than SSA results.
using ReachabilityNode = llvm::PointerUnion<Operation *, BlockArgument>;

/// Returns the producer of `value`, or `value` itself for a block argument.
inline ReachabilityNode getReachabilityNode(Value value) {
  if (auto arg = dyn_cast<BlockArgument>(value))
    return arg;
  return cast<OpResult>(value).getOwner();
}

/// Returns the immediate ancestors of `node` as values. Expressing the result
/// as values keeps needle identity exact: two results of one op share a node,
/// but they are different needles. A block argument has no ancestors, and
/// `build` does not ask for them.
using GetAncestorsFn = llvm::function_ref<ValueRange(ReachabilityNode)>;

/// Reports one cycle. Members are in the order the search found them; the first
/// is the node the search returned to. A block argument has no ancestors, so it
/// never joins a cycle, which is why these are ops.
using ReportCycleFn = llvm::function_ref<void(ArrayRef<Operation *>)>;

/// Emits `message` on the first member of `cycle`, and a note on each of the
/// rest. A `ReportCycleFn` that only has to diagnose forwards to this.
inline void emitCycleDiagnostic(ArrayRef<Operation *> cycle,
                                const Twine &message) {
  InFlightDiagnostic diag = cycle.front()->emitError(message);
  for (Operation *op : llvm::drop_begin(cycle))
    diag.attachNote(op->getLoc()) << "cycle continues here";
}

/// Rules out ancestry in a directed graph in constant time. Each node has a
/// position in several topological orders, and a node can be an ancestor of
/// another only if it comes first in all of them (FELINE, Veloso et al., EDBT
/// 2014, which uses two). The graph is the transitive closure of `getAncestors`
/// over the roots passed to `build`.
///
/// Plot each node at (x, y), its indices in two of the orders. Both orders put
/// a node after its operands, so every edge goes up and to the right, and every
/// descendant of `u` lies in the quadrant above and to the right of it:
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

  /// Indexes every node reachable from `roots` through `getAncestors`. Fails
  /// after `reportCycle` diagnoses a cycle.
  static FailureOr<ReachabilityFilter> build(ValueRange roots,
                                             GetAncestorsFn getAncestors,
                                             ReportCycleFn reportCycle);

  /// `node` must have been reachable from the `build` roots.
  Position getPosition(ReachabilityNode node) const {
    return positions[nodes.at(node)];
  }

  Position getPosition(Value value) const {
    return getPosition(getReachabilityNode(value));
  }

  /// Returns false if no node at `from` can be an ancestor of `to`.
  bool mayReach(Position from, Position to) const { return from.precedes(to); }

  /// Returns false if no node at `from` can be an ancestor of `to`.
  bool mayReach(Position from, ReachabilityNode to) const {
    return mayReach(from, getPosition(to));
  }

  /// Returns false if no node at `from` can be an ancestor of `to`.
  bool mayReach(Position from, Value to) const {
    return mayReach(from, getPosition(to));
  }

  /// Returns the componentwise minimum position of `values`. It precedes every
  /// position that one of `values` precedes, so `mayReach` from it is false
  /// for a value that none of `values` can reach.
  template <typename Range>
  Position getBounds(Range &&values) const {
    return llvm::accumulate(
        llvm::map_range(values, [&](Value v) { return getPosition(v); }),
        Position::unbounded(), Position::min);
  }

private:
  ReachabilityFilter() = default;

  void emitCycleError(ArrayRef<ReachabilityNode> allNodes,
                      GetAncestorsFn getAncestors,
                      llvm::function_ref<bool(unsigned)> isUnordered,
                      ReportCycleFn reportCycle) const;

  llvm::DenseMap<ReachabilityNode, unsigned> nodes;
  std::vector<Position> positions;
};

/// Returns the members of `needles` that no other member transitively gates,
/// preserving `needles` order. Every removed member is a transitive ancestor of
/// a returned member, so the result gates the same values. `getAncestors` must
/// be the relation `filter` was built with, and every needle must be reachable
/// from the roots `filter` was built over.
template <unsigned NumOrders>
SmallVector<Value>
eliminateImpliedValues(ValueRange needles,
                       const ReachabilityFilter<NumOrders> &filter,
                       GetAncestorsFn getAncestors) {
  llvm::SmallSetVector<Value, 16> uniqueNeedles;
  uniqueNeedles.insert_range(needles);
  if (uniqueNeedles.size() < 2)
    return uniqueNeedles.takeVector();

  llvm::SmallDenseSet<Value> unfound;
  unfound.insert_range(uniqueNeedles);

  auto bound = filter.getBounds(unfound);
  llvm::DenseSet<ReachabilityNode> visited;
  SmallVector<ReachabilityNode> worklist;

  auto visitAncestors = [&](ReachabilityNode node) {
    for (Value ancestor : getAncestors(node)) {
      if (unfound.erase(ancestor)) {
        // Removing a needle changes the bound only if the needle sets the
        // bound in some order.
        auto removed = filter.getPosition(ancestor);
        if (removed.atBoundaryOf(bound))
          bound = filter.getBounds(unfound);
      }

      ReachabilityNode ancestorNode = getReachabilityNode(ancestor);
      if (llvm::isa<BlockArgument>(ancestorNode))
        continue;
      if (filter.mayReach(bound, ancestorNode) &&
          visited.insert(ancestorNode).second)
        worklist.push_back(ancestorNode);
    }
  };

  for (Value needle : uniqueNeedles)
    visitAncestors(getReachabilityNode(needle));

  while (!unfound.empty() && !worklist.empty())
    visitAncestors(worklist.pop_back_val());

  return llvm::filter_to_vector(uniqueNeedles,
                                [&](Value v) { return unfound.contains(v); });
}

template <unsigned NumOrders>
FailureOr<ReachabilityFilter<NumOrders>> ReachabilityFilter<NumOrders>::build(
    ValueRange roots, GetAncestorsFn getAncestors, ReportCycleFn reportCycle) {
  ReachabilityFilter filter;
  auto &nodes = filter.nodes;
  auto &positions = filter.positions;

  SmallVector<ReachabilityNode> allNodes;
  SmallVector<ReachabilityNode> worklist;
  auto addValue = [&](Value value) {
    ReachabilityNode node = getReachabilityNode(value);
    if (!nodes.try_emplace(node, allNodes.size()).second)
      return;
    allNodes.push_back(node);
    if (!llvm::isa<BlockArgument>(node))
      worklist.push_back(node);
  };

  for (Value root : roots)
    addValue(root);

  while (!worklist.empty()) {
    for (Value ancestor : getAncestors(worklist.pop_back_val()))
      addValue(ancestor);
  }

  size_t numNodes = allNodes.size();
  std::vector<SmallVector<unsigned>> users(numNodes);
  std::vector<unsigned> numPreds(numNodes, 0);
  for (auto [index, node] : llvm::enumerate(allNodes)) {
    if (llvm::isa<BlockArgument>(node))
      continue;
    llvm::SmallDenseSet<unsigned, 8> preds;
    for (Value ancestor : getAncestors(node)) {
      unsigned pred = nodes.at(getReachabilityNode(ancestor));
      if (preds.insert(pred).second) {
        users[pred].push_back(index);
        ++numPreds[index];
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
          allNodes, getAncestors,
          [&](unsigned node) { return remainingPreds[node] != 0; },
          reportCycle);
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
    ArrayRef<ReachabilityNode> allNodes, GetAncestorsFn getAncestors,
    llvm::function_ref<bool(unsigned)> isUnordered,
    ReportCycleFn reportCycle) const {
  auto getUnorderedPred = [&](unsigned node) {
    for (Value ancestor : getAncestors(allNodes[node])) {
      unsigned pred = nodes.at(getReachabilityNode(ancestor));
      if (isUnordered(pred))
        return pred;
    }
    llvm_unreachable("an unordered node has an unordered predecessor");
  };

  SmallVector<unsigned> path;
  DenseMap<unsigned, unsigned> pathIndex;
  unsigned node =
      *llvm::find_if(llvm::seq<unsigned>(allNodes.size()), isUnordered);
  while (pathIndex.try_emplace(node, path.size()).second) {
    path.push_back(node);
    node = getUnorderedPred(node);
  }

  // The path runs against dataflow; the cycle starts at the repeated node.
  SmallVector<Operation *> cycle;
  for (unsigned member :
       llvm::reverse(ArrayRef(path).drop_front(pathIndex[node])))
    cycle.push_back(llvm::cast<Operation *>(allNodes[member]));

  reportCycle(cycle);
}

} // namespace M::MGP

#endif // GRAPHCOMPILER_MGPDIALECT_TRANSFORMS_REACHABILITYFILTER_H
