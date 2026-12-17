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

#include "Mojo/HLCFDialect/Analysis/CFG.h"
#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/Interpreter/InterpreterAttrs.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/POPDialect/POPTypes.h"
#include "Mojo/POPDialect/POPUtils.h"
#include "Mojo/TransformUtils/ControlFlowUtils.h"
#include "Support/DebugInfoDialect/IR/DebugInfoOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/ScopedHashTable.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace M;
using namespace KGEN;
using namespace POP;

namespace M::KGEN {
#define GEN_PASS_DEF_MEM2REG
#include "Mojo/KGENPasses.h.inc"
} // namespace M::KGEN

namespace {
/// Statistics collected for this pass.
struct PassStats {
  unsigned numAllocsElided = 0;
  unsigned numLoadsElided = 0;
  unsigned numStoresElided = 0;
};

/// For each control-flow node, the promoted stack allocations that are stored
/// to somewhere inside it, in promotion order. Such an allocation is "variant"
/// across the node and has to be carried through its regions as an iteration
/// variable.
using NodeVariantMap = DenseMap<Operation *, SmallVector<StackAllocationOp>>;

/// What the single walk over an allocation's users established: which
/// allocations promote, and the control-flow nodes each one's stores reach
/// across. Keeping the nodes here is what saves walking every user a second
/// time to commit them.
struct Promotability {
  DenseSet<Operation *> promotable;
  DenseMap<Operation *, SmallVector<Operation *>> variantNodes;
};
} // namespace

/// Return the pointer element type of an allocation.
static Type getAllocType(StackAllocationOp alloc) {
  return alloc.getType().getElementType();
}

/// True when `cast` only reinterprets the pointee type, so its result reaches
/// the same bytes of the same memory as its operand. A cast that changes the
/// address space, or that leaves a pointer altogether, reaches other memory.
static bool isPointeeRetype(PointerBitcastOp cast) {
  auto input = dyn_cast<PointerType>(cast.getInput().getType());
  auto output = dyn_cast<PointerType>(cast.getOutput().getType());
  return input && output && input.getAddressSpace() == output.getAddressSpace();
}

/// Erase `copy`, and with it the bitcasts it was the last user of, so that
/// nothing addresses the allocation once promotion takes it away.
static void eraseCopy(POP::MemcpyOp copy) {
  Value dst = copy.getDst();
  Value src = copy.getSrc();
  copy.erase();
  for (Value ptr : {dst, src}) {
    auto cast = ptr.getDefiningOp<PointerBitcastOp>();
    if (cast && cast.getOutput().use_empty())
      cast.erase();
  }
}

/// The allocation that `ptr` addresses, through the bitcasts that only
/// reinterpret the pointee type, or null when `ptr` addresses something else.
static StackAllocationOp allocationBehind(Value ptr) {
  while (auto cast = ptr.getDefiningOp<PointerBitcastOp>()) {
    if (!isPointeeRetype(cast))
      return {};
    ptr = cast.getInput();
  }
  return ptr.getDefiningOp<StackAllocationOp>();
}

/// True when `ptr` addresses a parameter of an outermost function, through
/// the hops that stay inside the object the parameter points at. Such memory
/// sits in no allocation of this function, so a whole-aggregate access
/// against it addresses memory that this function does not own.
///
/// A nested region's entry block takes its arguments from inside the
/// function, and a nested function is called from inside the enclosing one,
/// which can hand it the address of a local allocation. Neither is a
/// parameter the caller supplied.
static bool addressesAnArgument(Value ptr) {
  while (Operation *def = ptr.getDefiningOp()) {
    if (auto cast = dyn_cast<PointerBitcastOp>(def)) {
      if (!isPointeeRetype(cast))
        return false;
      ptr = cast.getInput();
      continue;
    }
    if (auto cast = dyn_cast<POP::UnionBitcastOp>(def)) {
      ptr = cast.getValue();
      continue;
    }
    if (auto gep = dyn_cast<POP::ArrayGEPOp>(def)) {
      ptr = gep.getArray();
      continue;
    }
    if (auto gep = dyn_cast<StructGEPOp>(def)) {
      ptr = gep.getContainer();
      continue;
    }
    if (auto offset = dyn_cast<POP::OffsetOp>(def)) {
      ptr = offset.getPtr();
      continue;
    }
    return false;
  }
  auto arg = dyn_cast<BlockArgument>(ptr);
  if (!arg || !arg.getOwner()->isEntryBlock())
    return false;
  auto func = dyn_cast_or_null<mlir::FunctionOpInterface>(
      arg.getOwner()->getParentOp());
  return func && !func->getParentOfType<mlir::FunctionOpInterface>();
}

/// True when `copy` reads or writes exactly the whole of `alloc`, so promotion
/// can model it as the `pop.load` or `pop.store` it stands for. A shorter,
/// longer or parametric length addresses part of the allocation or runs past
/// it, and a copy whose operands are the same allocation would read and write
/// one binding at once.
static bool copiesWholeAllocation(POP::MemcpyOp copy, StackAllocationOp alloc) {
  if (POP::isVolatileAccess(copy) || copy.getDst() == copy.getSrc())
    return false;
  auto count = dyn_cast<IntegerAttr>(alloc.getCount());
  if (!count || count.getInt() != 1)
    return false;
  std::optional<int64_t> length = matchConstantIndex(copy.getLen());
  if (!length)
    return false;
  // Looked up per copy rather than per allocation: a copy user is rare and an
  // allocation is not. The size query reads the layout, and the REPL compiles
  // with none.
  TargetInfoAttr target = lookupTargetInfo(alloc);
  if (!target || target.getDataLayout().toString().empty())
    return false;
  // TODO(MOCO-5757): read this through the layout cache if it shows in a
  // compile time measurement. This is one query per allocation with a copy.
  std::optional<int64_t> size =
      DataLayoutInterface::getTypeStoreSize(target, getAllocType(alloc));
  return size && *size == *length;
}

/// Walk `alloc`'s users, collecting into `variantNodes` the control-flow
/// nodes its stores reach across, and into `otherAllocs` the allocation that
/// defines the other operand of every copy. Returns false on the first user
/// promotion cannot model, and judges each copy on its own shape. Whether
/// that other allocation promotes is settled afterwards, since the two
/// answers depend on each other.
static bool checkUsers(StackAllocationOp alloc,
                       llvm::SmallSetVector<Operation *, 8> &variantNodes,
                       SmallVectorImpl<StackAllocationOp> *otherAllocs) {
  SmallVector<Operation *> enclosingNodes;

  // Promotion leaves no whole-aggregate load or store against memory that
  // this function owns. So an aggregate allocation is modelled where the
  // other operand promotes with it, or where that operand addresses an
  // argument. A scalar allocation leaves no such access, since the copy then
  // stands for a load or a store of that scalar against the other operand's
  // address, whatever defines it.
  //
  // `allocSide` is the operand that addresses `alloc`: the allocation
  // itself, or a bitcast of it.
  auto checkCopy = [&](POP::MemcpyOp copy, Value allocSide) {
    if (!copiesWholeAllocation(copy, alloc))
      return false;
    Value other = copy.getSrc() == allocSide ? copy.getDst() : copy.getSrc();
    StackAllocationOp otherAlloc = allocationBehind(other);
    // A bitcast lets a copy join two allocations of different types that
    // hold the same number of bytes. Where both promote, the copy binds the
    // destination to the value of the source, which then has the wrong type.
    if (otherAlloc && getAllocType(otherAlloc) != getAllocType(alloc))
      return false;
    if (!otherAlloc && !addressesAnArgument(other) &&
        isa<StructType, POP::ArrayType, UntaggedUnionType>(getAllocType(alloc)))
      return false;
    if (otherAlloc && otherAllocs)
      otherAllocs->push_back(otherAlloc);
    if (copy.getSrc() == allocSide)
      return !userCrossesFunctionCFG(alloc, copy);
    enclosingNodes.clear();
    if (userCrossesFunctionCFG(alloc, copy, &enclosingNodes))
      return false;
    variantNodes.insert_range(enclosingNodes);
    return true;
  };

  for (Operation *user : alloc->getUsers()) {
    if (isa<StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(user))
      continue;
    if (auto load = dyn_cast<LoadOp>(user)) {
      if (userCrossesFunctionCFG(alloc, user) || POP::isVolatileAccess(load))
        return false;
      continue;
    }

    if (isa<DebugInfo::ValueOp>(user)) {
      if (userCrossesFunctionCFG(alloc, user))
        return false;
      continue;
    }

    if (auto copy = dyn_cast<POP::MemcpyOp>(user)) {
      if (!checkCopy(copy, alloc))
        return false;
      continue;
    }

    // A bitcast of the allocation reaches the same bytes under another
    // pointee type, and a copy moves bytes whatever that type says. A load or
    // a store through it reads a type the allocation does not hold, and
    // promotion holds one value of one type.
    if (auto cast = dyn_cast<PointerBitcastOp>(user)) {
      if (!isPointeeRetype(cast) || cast.getOutput().use_empty())
        return false;
      for (Operation *castUser : cast->getUsers()) {
        auto copy = dyn_cast<POP::MemcpyOp>(castUser);
        if (!copy || !checkCopy(copy, cast.getOutput()))
          return false;
      }
      continue;
    }

    auto store = dyn_cast<StoreOp>(user);
    if (!store || store.getArg() == alloc || POP::isVolatileAccess(store))
      return false;
    enclosingNodes.clear();
    if (userCrossesFunctionCFG(alloc, store, &enclosingNodes))
      return false;
    // Several stores can share an enclosing node; record each node once.
    variantNodes.insert_range(enclosingNodes);
  }

  return true;
}

/// Decide which allocations promote, for `root` as a whole.
///
/// One operand's answer depends on the other's. Recursion would accept an
/// operand on an assumption the other later contradicts, so each allocation
/// is judged on its own users first, then withdrawn once the allocation at
/// the other operand is rejected, until the set stops shrinking.
static Promotability buildPromotability(Operation *root) {
  Promotability result;
  // The allocations whose answer depends on each one, so a rejection reaches
  // them without rescanning everything.
  DenseMap<Operation *, SmallVector<Operation *>> dependents;
  SmallVector<Operation *> rejected;

  root->walk([&](StackAllocationOp alloc) {
    llvm::SmallSetVector<Operation *, 8> variantNodes;
    SmallVector<StackAllocationOp> allocOtherAllocs;
    // Only an allocation that promotes earns an entry: `canPromote` reads a
    // missing one as rejected, and most allocations are rejected, so storing
    // them all costs far more than the answers are worth.
    if (!checkUsers(alloc, variantNodes, &allocOtherAllocs)) {
      rejected.push_back(alloc);
      return;
    }
    result.promotable.insert(alloc);
    if (!variantNodes.empty())
      result.variantNodes[alloc] =
          SmallVector<Operation *>(variantNodes.begin(), variantNodes.end());
    for (StackAllocationOp other : allocOtherAllocs)
      dependents[other].push_back(alloc);
  });

  // An allocation rejected at the other operand cannot be modelled either, and
  // that travels: each rejection is pushed once.
  while (!rejected.empty()) {
    Operation *gone = rejected.pop_back_val();
    auto it = dependents.find(gone);
    if (it == dependents.end())
      continue;
    // The edges move out before the erase, which destroys the entry. Walking
    // them once is enough; the entry is gone either way.
    SmallVector<Operation *> edges = std::move(it->second);
    dependents.erase(it);
    for (Operation *dependent : edges) {
      if (!result.promotable.contains(dependent))
        continue;
      result.promotable.erase(dependent);
      result.variantNodes.erase(dependent);
      rejected.push_back(dependent);
    }
  }
  return result;
}

/// The walk to each store already visits exactly the nodes that store makes
/// the allocation variant across, so it records them; recomputing per node
/// would re-test every store against every node.
static bool canPromote(StackAllocationOp alloc, NodeVariantMap &nodeVariants,
                       const Promotability &promotability) {
  if (!promotability.promotable.contains(alloc))
    return false;
  auto nodes = promotability.variantNodes.find(alloc);
  if (nodes != promotability.variantNodes.end())
    for (Operation *node : nodes->second)
      nodeVariants[node].push_back(alloc);
  return true;
}

static ErrorOr<DebugInfo::DIExprAttr> mem2RegLeafConversion(Type irType) {
  auto ptrType = dyn_cast<PointerType>(irType);
  if (!ptrType)
    return Error("expected ir type to be a pointer type");

  Type elementType = ptrType.getElementType();
  auto newIrValue = DebugInfo::DIIRValueExprAttr::get(elementType);
  return DebugInfo::DIRefOfExprAttr::get(newIrValue, irType);
}

namespace {
/// Current state of a promoted stack allocation.
struct PromotedStackAlloc {
  /// The latest value that the alloc'd value has.
  Value currValue;
  /// The attributes that will be used to create DebugInfo ValueOps for the
  /// promoted StackAllocation. One alloc may be mapped to multiple source
  /// variables (each via a DebugInfo ValueOp) after inlining. This map allows
  /// tracking stores to them separately.
  struct DebugValue {
    DebugInfo::DILocalVariableAttr varInfo;
    DebugInfo::DIExprAttr conversionExpr;
  };
  DenseMap<DebugInfo::DISubprogramAttr, DebugValue> debugValues;

  /// The scope this binding belongs to. A binding inherited from an enclosing
  /// region has to be shadowed before it is mutated, rather than updated in
  /// place; see `PromotionState::forWrite`. This is purely an optimization, we
  /// could always insert a new binding, but that incurs additional allocations.
  llvm::ScopedHashTableScope<StackAllocationOp, PromotedStackAlloc> *owner =
      nullptr;

  /// Get the current value of this promoted stack allocation. If none exist
  /// yet, create an undef with the same type and return that.
  Value getCurrValueOrUndef(StackAllocationOp alloc, Operation *user) {
    if (LLVM_LIKELY(currValue))
      return currValue;
    // If the value is undefined, materialize an undef operation.
    OpBuilder builder(user);
    ParamConstantOp undefConst = ParamConstantOp::create(
        builder, user->getLoc(), UninitMemAttr::get(getAllocType(alloc)));
    // Create a DebugInfo ValueOp right after this undef.
    updateValue(undefConst, undefConst);
    return undefConst;
  }

  /// Register that a promoted StackAllocation needs DebugInfo.
  /// The caller pass in the existing DebugInfo ValueOp for the StackAllocation
  /// so that when future stores into this StackAllocation gets transformed, a
  /// DebugInfo ValueOp can be created at the previous store site.
  ErrorOrSuccess
  registerDebugValue(StackAllocationOp alloc, DebugInfo::ValueOp value,
                     DebugInfo::DIExprLeafReplacer &exprLeafReplacer) {
    ErrorOr<DebugInfo::DIExprAttr> newConversionExpr =
        exprLeafReplacer.apply(value.getConversionExprAttr());
    // Not enough source information available to track this transformation.
    // Cannot debug this local variable anymore.
    if (failed(newConversionExpr))
      return success();

    DebugInfo::DISubprogramAttr scope =
        extractPreInlineSubprogramScope(value->getLoc());
    if (!scope)
      return Error(
          "location of debug value does not contain a subprogram scope");
    debugValues[scope] = {value.getValueInfo(), newConversionExpr.get()};

    // Immediately create a ValueOp if currently not undef.
    if (currValue) {
      bool isUndef = false;
      if (auto cst = llvm::dyn_cast_if_present<ParamConstantOp>(
              currValue.getDefiningOp()))
        isUndef = isa<UninitMemAttr>(cst.getValue());

      if (!isUndef) {
        OpBuilder b(alloc->getContext());
        b.setInsertionPointAfter(value);
        DebugInfo::ValueOp::create(b, value->getLoc(), currValue,
                                   value.getValueInfo(),
                                   newConversionExpr.get());
      }
    }
    return success();
  }

  /// Update the current value of this promoted alloc.
  /// Also creates a new DebugInfo ValueOp with this new value if a DebugInfo
  /// ValueOp existed previously for this scope.
  void updateValue(Operation *mutator, Value newValue) {
    currValue = newValue;

    if (debugValues.empty())
      return;

    // Duplicate a DebugInfo::ValueOp for `newValue` if one existed before.
    // The new op is created after `op`.
    // Walk the series of inlined scopes of the mutator op from outermost caller
    // to innermost callee. For each scope where a variable is registered with
    // this value, create a DebugInfo::ValueOp for that variable.
    OpBuilder b(mutator->getContext());
    b.setInsertionPointAfter(mutator);

    // The current location corresponding to the depth of the walk.
    // Since the walk is from caller to callee, the CallSite tree created is
    // caller-side heavy.
    LocationAttr cumulativeLoc;
    // Update `cumulativeLoc` with a new callee location.
    auto appendCallee = [&cumulativeLoc](LocationAttr callee) {
      if (!cumulativeLoc) {
        cumulativeLoc = callee;
        return;
      }
      cumulativeLoc = mlir::CallSiteLoc::get(callee, cumulativeLoc);
    };

    DebugInfo::walkLocation(
        mutator->getLoc(), DebugInfo::LocWalkPolicy::CallerPriority,
        [&](Location loc) -> WalkResult {
          // Update the current cumulative location at each leaf location.
          if (isa<FileLineColLoc>(loc)) {
            appendCallee(loc);
          } else if (auto fused =
                         dyn_cast<mlir::FusedLocWith<DebugInfo::DIScopeAttr>>(
                             loc)) {
            appendCallee(loc);

            DebugInfo::DISubprogramAttr mutatorSubprogram =
                DebugInfo::getParentScopeOfType<DebugInfo::DISubprogramAttr>(
                    fused.getMetadata());
            if (auto it = debugValues.find(mutatorSubprogram);
                it != debugValues.end()) {
              DebugValue &dbgValue = it->second;
              DebugInfo::ValueOp::create(b, cumulativeLoc, newValue,
                                         dbgValue.varInfo,
                                         dbgValue.conversionExpr);
            }
            return WalkResult::skip();
          }
          return WalkResult::advance();
        });
  }

private:
  /// Get the innermost scope from a series of callsite locations.
  static DebugInfo::DISubprogramAttr
  extractPreInlineSubprogramScope(Location loc) {
    return DebugInfo::extractScopeFrom<DebugInfo::DISubprogramAttr>(
        loc, DebugInfo::LocWalkPolicy::CalleePriority);
  }
};
/// The promoted stack allocations visible at the current point of the walk,
/// along with their current values.
///
/// Each region opens a `Scope`, so a region inherits the values of the
/// allocations around it without copying them, and the bindings it adds
/// disappear when it closes.
class PromotionState {
  using Table = llvm::ScopedHashTable<StackAllocationOp, PromotedStackAlloc>;

public:
  /// Opens the state scope covering the walk of one region.
  ///
  /// The table cannot enumerate its keys, so the allocations promoted inside
  /// the region are also pushed onto a stack. Scopes close in reverse order of
  /// opening, which makes the entries above this scope's watermark exactly the
  /// allocations it promoted.
  class Scope {
  public:
    explicit Scope(PromotionState &state)
        : scope(state.table), state(state), watermark(state.promoted.size()) {}
    ~Scope() { state.promoted.truncate(watermark); }

    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;

    /// The allocations promoted within this scope.
    ArrayRef<StackAllocationOp> promotedAllocs() const {
      return ArrayRef<StackAllocationOp>(state.promoted).drop_front(watermark);
    }

  private:
    Table::ScopeTy scope;
    PromotionState &state;
    size_t watermark;
  };

  /// Return true if `alloc` has been promoted and is visible here.
  bool contains(StackAllocationOp alloc) const { return table.count(alloc); }

  /// Start tracking `alloc`, whose value is initially undefined.
  void promote(StackAllocationOp alloc) {
    insertOwned(alloc, PromotedStackAlloc());
    promoted.push_back(alloc);
  }

  /// Bind `alloc` to a value that only holds within the current scope, carrying
  /// over the debug values it has in the enclosing one.
  void bind(StackAllocationOp alloc, Value value) {
    PromotedStackAlloc bound;
    bound.currValue = value;
    bound.debugValues = find(alloc)->debugValues;
    insertOwned(alloc, bound);
  }

  /// Return the current value of `alloc`, materializing an undef if it does not
  /// have one yet.
  Value currValueOrUndef(StackAllocationOp alloc, Operation *user) {
    PromotedStackAlloc *entry = find(alloc);
    assert(entry && "expected the allocation to be promoted");
    // Reading an allocation that already has a value leaves the state alone, so
    // it does not need a binding of its own.
    if (LLVM_LIKELY(entry->currValue))
      return entry->currValue;
    return forWrite(alloc).getCurrValueOrUndef(alloc, user);
  }

  /// Return a binding of `alloc` that can be mutated, shadowing the one it was
  /// read from with a copy in the current scope.
  ///
  /// Mutations must not escape the region being walked: the undef constants and
  /// debug values they materialize are placed inside that region, so an
  /// enclosing region that picked them up would reference values that do not
  /// reach it. Shadowing leaves the enclosing region's value to be restored
  /// when the scope closes.
  PromotedStackAlloc &forWrite(StackAllocationOp alloc) {
    PromotedStackAlloc *entry = find(alloc);
    assert(entry && "expected the allocation to be promoted");
    // A binding this scope already owns can be mutated in place, which keeps
    // repeated writes to one allocation from each costing a binding.
    if (entry->owner == table.getCurScope())
      return *entry;
    return insertOwned(alloc, *entry);
  }

private:
  /// Return the innermost binding of `alloc`, or null if it is not promoted.
  PromotedStackAlloc *find(StackAllocationOp alloc) {
    Table::iterator it = table.begin(alloc);
    return it == table.end() ? nullptr : &*it;
  }

  /// Add a binding for `alloc` owned by the current scope, and return it.
  PromotedStackAlloc &insertOwned(StackAllocationOp alloc,
                                  PromotedStackAlloc value) {
    value.owner = table.getCurScope();
    table.insert(alloc, value);
    return *find(alloc);
  }

  Table table;
  SmallVector<StackAllocationOp> promoted;
};
} // namespace

static LogicalResult processRegion(
    Region &region, const HLCF::CFGAnalysis &cfg, PromotionState &state,
    DenseMap<HLCF::ControlFlowTerminator, ArrayRef<StackAllocationOp>>
        &termVariants,
    NodeVariantMap &nodeVariants, const Promotability &promotability,
    DebugInfo::DIExprLeafReplacer &exprLeafReplacer, PassStats &stats) {
  if (region.empty())
    return success();
  // This analysis only works on single-block regions.
  if (!llvm::hasSingleElement(region)) {
    return region.getParentOp()->emitError(
        "'mem-2-reg' can only be run on operations with all single block "
        "regions");
  }

  for (Operation &op : llvm::make_early_inc_range(region.front())) {
    if (auto alloc = dyn_cast<StackAllocationOp>(op)) {
      // If we can promote this stack allocation, initialize its state with an
      // undefined value.
      if (canPromote(alloc, nodeVariants, promotability))
        state.promote(alloc);
      continue;
    }
    if (auto load = dyn_cast<LoadOp>(op)) {
      if (POP::isVolatileAccess(load))
        continue;
      // If we can elide this load, replace the result of the load with the last
      // value of the stack allocation.
      if (auto alloc = load.getPtr().getDefiningOp<StackAllocationOp>()) {
        if (state.contains(alloc)) {
          load.replaceAllUsesWith(state.currValueOrUndef(alloc, load));
          load.erase();
          ++stats.numLoadsElided;
        }
      }
      continue;
    }
    if (auto value = dyn_cast<DebugInfo::ValueOp>(op)) {
      // Delete stale debuginfo for the old stack allocation op.
      if (auto alloc = value.getValue().getDefiningOp<StackAllocationOp>()) {
        if (state.contains(alloc)) {
          auto newValue = state.forWrite(alloc).registerDebugValue(
              alloc, value, exprLeafReplacer);
          if (failed(newValue))
            return value.emitError() << newValue.getError();
          value.erase();
        }
      }
      continue;
    }
    if (isa<StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(op)) {
      llvm::BitVector eraseIndices(op.getNumOperands());
      for (auto [idx, value] : llvm::enumerate(op.getOperands())) {
        if (state.contains(value.getDefiningOp<StackAllocationOp>()))
          eraseIndices.set(idx);
      }
      op.eraseOperands(eraseIndices);
      continue;
    }
    if (auto store = dyn_cast<StoreOp>(op)) {
      // If we can elide this store, capture the last written value and erase
      // the operation.
      if (auto alloc = store.getPtr().getDefiningOp<StackAllocationOp>()) {
        if (state.contains(alloc)) {
          state.forWrite(alloc).updateValue(store, store.getArg());
          store.erase();
          ++stats.numStoresElided;
        }
      }
      continue;
    }
    if (auto copy = dyn_cast<POP::MemcpyOp>(op)) {
      // `canPromote` accepted the copy as a whole-allocation access, so a
      // promoted operand is the load or the store it stands for. An operand
      // that was not promoted keeps its access.
      StackAllocationOp dstAlloc = allocationBehind(copy.getDst());
      StackAllocationOp srcAlloc = allocationBehind(copy.getSrc());
      bool dstPromoted = dstAlloc && state.contains(dstAlloc);
      bool srcPromoted = srcAlloc && state.contains(srcAlloc);
      if (!dstPromoted && !srcPromoted)
        continue;

      if (dstPromoted && srcPromoted) {
        state.forWrite(dstAlloc).updateValue(
            copy, state.currValueOrUndef(srcAlloc, copy));
        ++stats.numStoresElided;
        eraseCopy(copy);
        continue;
      }

      // `canPromote` accepts one operand alone for a scalar, and for an
      // aggregate whose other operand addresses an argument. That operand
      // keeps its memory.
      OpBuilder b(copy);
      Location loc = copy.getLoc();
      StackAllocationOp promoted = dstPromoted ? dstAlloc : srcAlloc;
      Value otherPtr = dstPromoted ? copy.getSrc() : copy.getDst();
      auto want = PointerType::get(
          getAllocType(promoted),
          cast<PointerType>(otherPtr.getType()).getAddressSpace());
      if (otherPtr.getType() != want)
        otherPtr = PointerBitcastOp::create(b, loc, want, otherPtr);
      if (dstPromoted) {
        state.forWrite(dstAlloc).updateValue(copy,
                                             LoadOp::create(b, loc, otherPtr));
      } else {
        StoreOp::create(b, loc, state.currValueOrUndef(srcAlloc, copy),
                        otherPtr);
      }
      ++stats.numStoresElided;
      eraseCopy(copy);
      continue;
    }
    if (auto term = dyn_cast<HLCF::ControlFlowTerminator>(op)) {
      // Look up the required variant values, if there are any.
      auto it = termVariants.find(term);
      if (it == termVariants.end() || it->second.empty())
        continue;
      // Bind the last values to the operands.
      SmallVector<Value> newOperands;
      for (StackAllocationOp alloc : it->second) {
        newOperands.push_back(state.currValueOrUndef(alloc, &op));
      }
      term.insertVariants(newOperands);
      continue;
    }

    // If this operation has regions, recurse into the regions.
    unsigned numRegions = op.getNumRegions();
    if (!numRegions)
      continue;

    auto node = dyn_cast<HLCF::ControlFlowNode>(op);
    if (!node) {
      // This is an unknown operation. Its regions share the current state, but
      // `canPromote` rejected any allocation used across an opaque boundary, so
      // only allocations defined inside them can be promoted there.
      for (Region &region : op.getRegions())
        if (failed(processRegion(region, cfg, state, termVariants, nodeVariants,
                                 promotability, exprLeafReplacer, stats)))
          return failure();
      continue;
    }

    // For control-flow operations, all current stack allocations are visible
    // within the regions. The variant ones were recorded when they were
    // promoted. Their values have to be carried through the regions using
    // iteration variables.
    //
    // The values move out of the map: `termVariants` holds a reference to them
    // across the recursion below, which inserts into `nodeVariants` and can
    // invalidate its storage. Dropping the entry also keeps this operation from
    // being found again once it is erased and its address is free to be reused.
    SmallVector<StackAllocationOp> variant;
    if (auto it = nodeVariants.find(&op); it != nodeVariants.end()) {
      variant = std::move(it->second);
      nodeVariants.erase(it);
    }

    // Map the required variant values to predecessor terminators of the end of
    // the operation and to each region.
    llvm::BitVector regionPreds(op.getNumRegions());
    llvm::BitVector parentPred(op.getNumRegions());
    if (!variant.empty()) {
      for (Operation *pred : cfg.predecessors.at({node, {}})) {
        if (auto term = dyn_cast<HLCF::ControlFlowTerminator>(pred))
          termVariants.try_emplace(term, variant);
      }

      for (Region &region : op.getRegions()) {
        ArrayRef<Operation *> preds =
            cfg.predecessors.at({node, region.getRegionNumber()});
        for (Operation *pred : preds) {
          if (auto term = dyn_cast<HLCF::ControlFlowTerminator>(pred)) {
            termVariants.try_emplace(term, variant);
            regionPreds.set(region.getRegionNumber());
          } else {
            assert(pred == &op);
            parentPred.set(region.getRegionNumber());
          }
        }
      }
    }

    // For each region with region predecessors (demarcated by a terminator)
    // and variant allocations, introduce block arguments.
    bool parentHasInit = false;
    for (Region &region : op.getRegions()) {
      // Determine if there are any region predecessors.
      bool hasRegionPreds =
          !variant.empty() && regionPreds[region.getRegionNumber()];

      // These operations mutate the node itself, so they run before the
      // region's scope opens: the initializer values are materialized in the
      // enclosing region and have to bind to its state, not the region's.
      SmallVector<Value> blockArgs;
      if (hasRegionPreds) {
        for (auto [i, alloc] : llvm::enumerate(variant)) {
          Type allocType = getAllocType(alloc);
          blockArgs.push_back(
              node.insertArgumentToRegion(op.getLoc(), allocType, i, region));
        }
        // If one of the predecessors is the parent operation, we need to
        // add initializer operands to it if this hasn't already been done.
        if (!parentHasInit && parentPred[region.getRegionNumber()]) {
          parentHasInit = true;
          SmallVector<Value> initOperands;
          for (StackAllocationOp alloc : variant) {
            initOperands.push_back(state.currValueOrUndef(alloc, &op));
          }

          node.insertVariants(initOperands);
        }
      }

      PromotionState::Scope regionScope(state);

      // Bind the block arguments to the values of the variant allocations.
      if (hasRegionPreds) {
        for (auto [alloc, blockArg] : llvm::zip(variant, blockArgs))
          state.bind(alloc, blockArg);
      }

      // Okay, now recurse into the region.
      if (failed(processRegion(region, cfg, state, termVariants, nodeVariants,
                               promotability, exprLeafReplacer, stats)))
        return failure();

      // Erase elided allocations in the nested region.
      for (StackAllocationOp alloc : regionScope.promotedAllocs()) {
        alloc.erase();
        ++stats.numAllocsElided;
      }
    }

    // After processing the regions, we need to add results to the operation
    // to merge the values of variant allocations, and then bind those as the
    // current values of those allocations.
    if (!variant.empty()) {
      if (!op.hasTrait<OpTrait::VariadicResults>()) {
        return op.emitOpError(
            "must have trailing variadic results to be used in 'mem-2-reg'");
      }
      SmallVector<Type> newTypes = llvm::to_vector(op.getResultTypes());
      for (StackAllocationOp alloc : variant)
        newTypes.push_back(getAllocType(alloc));
      Operation *newOp =
          Operation::create(op.getLoc(), op.getName(), newTypes,
                            op.getOperands(), op.getDiscardableAttrDictionary(),
                            op.getPropertiesStorage(), {}, op.getNumRegions());
      OpBuilder(&op).insert(newOp);
      for (unsigned i = 0, e = op.getNumRegions(); i != e; ++i)
        newOp->getRegion(i).takeBody(op.getRegion(i));
      unsigned iterStart = op.getNumResults();
      for (auto [i, alloc] : llvm::enumerate(variant)) {
        // Update currValue without creating a new debug value, since the
        // mutator inside the nested scope will have noted when the value was
        // updated.
        state.forWrite(alloc).currValue = newOp->getResult(iterStart + i);
      }
      op.replaceAllUsesWith(newOp->getResults().slice(0, iterStart));
      op.erase();
    }
  }

  return success();
}

namespace {
struct Mem2RegPass : public M::KGEN::impl::Mem2RegBase<Mem2RegPass> {
  void runOnOperation() override;
};
} // namespace

/// True if nothing ever reads `alloc`, so every write into it is dead.
///
/// A read is a load, a copy taking it as the source, or any operation this
/// pass does not model, which may read through the address it is handed.
/// Lifetime markers and debug values are neither.
static bool isNeverRead(StackAllocationOp alloc) {
  // An allocation holding only markers is the promotion path's business; this
  // rule is about a write with no reader.
  bool hasWrite = false;
  SmallVector<Value> worklist{alloc.getResult()};
  llvm::SmallPtrSet<Value, 8> seen{alloc.getResult()};
  while (!worklist.empty()) {
    Value ptr = worklist.pop_back_val();
    for (Operation *user : ptr.getUsers()) {
      if (isa<StackAllocLifetimeStartOp, StackAllocLifetimeEndOp,
              DebugInfo::ValueOp>(user))
        continue;
      if (isa<POP::ArrayGEPOp, StructGEPOp, POP::OffsetOp, PointerBitcastOp>(
              user)) {
        Value derived = user->getResult(0);
        if (seen.insert(derived).second)
          worklist.push_back(derived);
        continue;
      }
      if (auto store = dyn_cast<StoreOp>(user)) {
        // Writing through it is dead; storing the pointer hands it out.
        if (store.getArg() != ptr && !POP::isVolatileAccess(store)) {
          hasWrite = true;
          continue;
        }
        return false;
      }
      if (auto copy = dyn_cast<POP::MemcpyOp>(user)) {
        // Writing into it is dead; reading from it is a read. A copy whose
        // operands are the same pointer does both.
        if (copy.getDst() == ptr && copy.getSrc() != ptr &&
            !POP::isVolatileAccess(copy)) {
          hasWrite = true;
          continue;
        }
        return false;
      }
      return false;
    }
  }
  return hasWrite;
}

/// Erase allocations no operation reads, along with the writes into them.
/// Promotion already drops one whose users are only loads and stores; a
/// `pop.memcpy` writing into it is the same case, but stops `canPromote`.
static unsigned eraseUnreadAllocations(Operation *root) {
  SmallVector<StackAllocationOp> dead;
  root->walk([&](StackAllocationOp alloc) {
    if (isNeverRead(alloc))
      dead.push_back(alloc);
  });

  unsigned erased = 0;
  for (StackAllocationOp alloc : dead) {
    // An operation that takes the allocation twice appears once per use.
    llvm::SmallSetVector<Operation *, 8> users(
        alloc.getResult().getUsers().begin(),
        alloc.getResult().getUsers().end());
    // Erasing a derived pointer's users needs an order this flat walk does
    // not have, so the allocation stays and the memory stays dead.
    if (llvm::any_of(users, [](Operation *user) {
          return isa<POP::ArrayGEPOp, StructGEPOp, POP::OffsetOp,
                     PointerBitcastOp>(user);
        }))
      continue;
    for (Operation *user : users) {
      // A lifetime marker can name several allocations; drop this one's
      // operand rather than the marker that the others still need.
      if (isa<StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(user)) {
        llvm::BitVector drop(user->getNumOperands());
        for (auto [index, operand] : llvm::enumerate(user->getOperands()))
          if (operand == alloc.getResult())
            drop.set(index);
        user->eraseOperands(drop);
        if (user->getNumOperands() == 0)
          user->erase();
        continue;
      }
      user->erase();
    }
    alloc.erase();
    ++erased;
  }
  return erased;
}

void Mem2RegPass::runOnOperation() {
  auto &cfg = getAnalysis<HLCF::CFGAnalysis>();
  PassStats stats;
  PromotionState state;
  DenseMap<HLCF::ControlFlowTerminator, ArrayRef<StackAllocationOp>>
      termVariants;
  NodeVariantMap nodeVariants;
  Promotability promotability = buildPromotability(getOperation());
  for (Region &region : getOperation()->getRegions()) {
    // Reuse the same memory for the maps each time.
    termVariants.clear();
    nodeVariants.clear();
    DebugInfo::DIExprLeafReplacer exprLeafReplacer(mem2RegLeafConversion);
    // The scope has to close before the state is reused for the next region.
    PromotionState::Scope entryScope(state);
    if (failed(processRegion(region, cfg, state, termVariants, nodeVariants,
                             promotability, exprLeafReplacer, stats)))
      return signalPassFailure();
    // Erase elided allocations.
    for (StackAllocationOp alloc : entryScope.promotedAllocs()) {
      alloc.erase();
      ++stats.numAllocsElided;
    }
  }

  stats.numAllocsElided += eraseUnreadAllocations(getOperation());

  numAllocsElided = stats.numAllocsElided;
  numLoadsElided = stats.numLoadsElided;
  numStoresElided = stats.numStoresElided;

  // Control-flow is not modified.
  markAnalysesPreserved<HLCF::CFGAnalysis>();
}
