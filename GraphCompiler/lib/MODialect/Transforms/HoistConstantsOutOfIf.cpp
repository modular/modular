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

#include "GraphCompiler/MODialect/Analysis/ParametricTopologyAnalysis.h"
#include "GraphCompiler/MODialect/MODialect.h"
#include "GraphCompiler/MODialect/MOOps.h"
#include "GraphCompiler/MODialect/MOTypes.h"
#include "GraphCompiler/MODialect/Transforms/MOTransforms.h"
#include "Mojo/KGENDialect/KGENOps.h"

#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#define DEBUG_TYPE "mo-hoist-constants-out-of-if"

using namespace mlir;
using namespace M;
using namespace M::MO;

namespace M::MO {
#define GEN_PASS_DEF_HOISTCONSTANTSOUTOFIF
#include "GraphCompiler/MODialect/Transforms/MOTransforms.h.inc"
} // namespace M::MO

namespace {

/// Returns true if the types or attributes of `op` refer to a parameter. The
/// parameter can be declared inside the branch, so the op cannot move.
static bool refersToParam(Operation *op) {
  bool found = false;
  auto visit = [&](KGEN::ParamDeclRefAttr) {
    found = true;
    return WalkResult::interrupt();
  };
  for (Type type : op->getResultTypes())
    type.walk(visit);
  op->getAttrDictionary().walk(visit);
  return found;
}

/// Returns true if a result of `op` has more elements than all its tensor
/// operands together, as a broadcast has.
static bool isExpanding(Operation *op) {
  std::optional<int64_t> operandSize;
  for (Value operand : op->getOperands())
    if (MO::TensorType type = dynCastFromTensorLike(operand.getType()))
      if (std::optional<int64_t> size = type.getNumElements())
        operandSize = operandSize.value_or(0) + *size;
  if (!operandSize)
    return false;
  return llvm::any_of(op->getResultTypes(), [&](Type type) {
    MO::TensorType tensor = dynCastFromTensorLike(type);
    if (!tensor)
      return false;
    std::optional<int64_t> size = tensor.getNumElements();
    return !size || *size > *operandSize;
  });
}

static bool canMove(Operation *op) {
  return op->getNumRegions() == 0 && !op->hasTrait<OpTrait::IsTerminator>() &&
         isMemoryEffectFree(op) && !refersToParam(op);
}

/// Returns true if a tensor result of `op` is on another device than a tensor
/// operand of it. The result is then a copy, which does not fuse into its
/// users.
static bool changesDevice(Operation *op) {
  auto deviceOf = [](Type type) -> DeviceRefAttr {
    auto withDevice = dyn_cast<MOHasDeviceTypeInterface>(type);
    return withDevice ? withDevice.getDeviceRef() : DeviceRefAttr();
  };
  return llvm::any_of(op->getResultTypes(), [&](Type resultType) {
    DeviceRefAttr resultDevice = deviceOf(resultType);
    return resultDevice &&
           llvm::any_of(op->getOperandTypes(), [&](Type operandType) {
             DeviceRefAttr operandDevice = deviceOf(operandType);
             return operandDevice && operandDevice != resultDevice;
           });
  });
}

/// Appends the ops of `block` and of the blocks nested in it to `order`, each
/// after the ops it depends on. A graph region allows a use before its
/// definition, so each block is sorted, and the ops in an op's regions come
/// just before that op, which sorts after every value they use.
static void appendInDependencyOrder(Block &block,
                                    ParametricTopologyAnalysis &topology,
                                    SmallVectorImpl<Operation *> &order) {
  SmallVector<Operation *> ops =
      llvm::map_to_vector(block, [](Operation &op) { return &op; });
  topology.computeTopologicalSorting(ops);
  for (Operation *op : ops) {
    for (Region &region : op->getRegions())
      for (Block &nested : region)
        appendInDependencyOrder(nested, topology, order);
    order.push_back(op);
  }
}

/// Removes from `constant` each op in a branch that computes from an expanding
/// op and has a user that stays in the branch. Such an op fuses into that
/// user, and keeping its result for every execution would cost more memory
/// than recomputing it. A copy to another device ends the expanded data: the
/// copy is made either way, so moving it saves the copy on every execution.
static void keepExpandedDataInBranches(ArrayRef<Operation *> order,
                                       DenseSet<Operation *> &constant) {
  DenseSet<Operation *> expanded;
  for (Operation *op : order) {
    if (!constant.contains(op))
      continue;
    bool readsExpanded = !changesDevice(op) &&
                         llvm::any_of(op->getOperands(), [&](Value operand) {
                           Operation *def = operand.getDefiningOp();
                           return def && expanded.contains(def);
                         });
    if (readsExpanded || (isExpanding(op) && op->getParentOfType<IfOp>()))
      expanded.insert(op);
  }

  // Users come later in `order`, so in reverse each op sees whether its users
  // stay.
  for (Operation *op : llvm::reverse(order))
    if (expanded.contains(op) &&
        llvm::any_of(op->getUsers(),
                     [&](Operation *user) { return !constant.contains(user); }))
      constant.erase(op);
}

/// Returns the movable ops in `order` whose results depend only on constants
/// and weights.
static DenseSet<Operation *> constantDerivedOps(ArrayRef<Operation *> order) {
  DenseSet<Operation *> constant;
  for (Operation *op : order) {
    if (!canMove(op))
      continue;
    // A chain created from nothing orders ops but carries no data.
    bool isSeed =
        isa<MO::ConstantLike>(op) ||
        (op->getNumOperands() == 0 &&
         llvm::all_of(op->getResultTypes(), llvm::IsaPred<ChainType>));
    bool hasConstantOperands =
        op->getNumOperands() > 0 &&
        llvm::all_of(op->getOperands(), [&](Value operand) {
          Operation *def = operand.getDefiningOp();
          return def && constant.contains(def);
        });
    if (isSeed || hasConstantOperands)
      constant.insert(op);
  }
  return constant;
}

/// Moves each op in `constant` that the blocks of `ifOp` compute in front of
/// `ifOp`. Equal ops from different blocks each move.
static void hoistConstantOps(IfOp ifOp, const DenseSet<Operation *> &constant,
                             const DenseMap<Operation *, unsigned> &position) {
  auto isReady = [&](Operation *op) {
    return llvm::none_of(op->getOperands(), [&](Value value) {
      return ifOp->isAncestor(value.getParentRegion()->getParentOp());
    });
  };

  SmallVector<Operation *> ops;
  for (Region &region : ifOp->getRegions())
    for (Operation &op : region.getOps())
      if (constant.contains(&op))
        ops.push_back(&op);
  llvm::sort(ops, [&](Operation *lhs, Operation *rhs) {
    return position.lookup(lhs) < position.lookup(rhs);
  });

  // In dependency order, the ops an op uses have moved by the time it is
  // reached, so each moved op follows the moved ops it uses.
  for (Operation *op : ops)
    if (isReady(op))
      op->moveBefore(ifOp);
}

// TODO(GEX-4696): A moved op is no longer in the block of its users, so a
// pattern that needs both in one block stops matching. Moving the work to init
// directly from the branches, later in the pipeline, would avoid this.
struct HoistConstantsOutOfIfPass
    : public M::MO::impl::HoistConstantsOutOfIfBase<HoistConstantsOutOfIfPass> {
  void runOnOperation() override {
    GraphOp graph = getOperation();

    // Post-order: an inner if moves its ops into the enclosing block first,
    // so the enclosing if moves them on. An if in a loop is skipped: in front
    // of it, the ops still run on every iteration and no longer fuse with
    // their users.
    SmallVector<IfOp> ifOps;
    graph.walk([&](IfOp ifOp) {
      if (!ifOp->getParentOfType<LoopLikeOpInterface>())
        ifOps.push_back(ifOp);
    });
    if (ifOps.empty())
      return;

    // Moving ops keeps the order valid, so it is computed once.
    ParametricTopologyAnalysis topology(graph);
    SmallVector<Operation *> order;
    appendInDependencyOrder(*graph.getBodyBlock(), topology, order);
    DenseMap<Operation *, unsigned> position;
    for (auto [index, op] : llvm::enumerate(order))
      position[op] = index;

    DenseSet<Operation *> constant = constantDerivedOps(order);
    keepExpandedDataInBranches(order, constant);
    for (IfOp ifOp : ifOps)
      hoistConstantOps(ifOp, constant, position);
  }
};

} // namespace
