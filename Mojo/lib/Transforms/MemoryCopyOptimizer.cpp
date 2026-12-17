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

#include "Mojo/ToolCommon/KGENPasses.h"

#include "LayoutCache.h"
#include "MemoryLocation.h"

#include "Mojo/HLCFDialect/Analysis/CFG.h"
#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/HLCFDialect/HLCFUtils.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/POPDialect/POPTypes.h"
#include "Mojo/POPDialect/POPUtils.h"
#include "Mojo/ToolCommon/CLOptions.h"
#include "Support/DebugInfoDialect/IR/DebugInfoOps.h"
#include "Support/MDialect/MAttrs.h"
#include "Support/MDialect/MTypeInterfaces.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

using namespace M;
using namespace KGEN;
using namespace POP;

namespace M::KGEN {
#define GEN_PASS_DEF_MEMORYCOPYOPTIMIZER
#include "Mojo/KGENPasses.h.inc"
} // namespace M::KGEN

namespace {
struct CopySlice;
struct SinkableEnd;

class MemoryCopyOptimizerPass
    : public impl::MemoryCopyOptimizerBase<MemoryCopyOptimizerPass> {
public:
  using MemoryCopyOptimizerBase::MemoryCopyOptimizerBase;
  void runOnOperation() override;

private:
  /// The target, the escape answers and the layout answers of this run. The
  /// members below read all three, which is why they are members.
  TargetInfoAttr target;
  EscapeCache escapes;
  LayoutCache layout;

  /// The smallest copy the pass emits, from the option or the command line.
  unsigned minSize = 0;

  bool isTransparent(Operation *op, const Address &src, const Address &dst,
                     bool sourceOnly = false);
  bool isSubtreeTransparent(Operation *op, const Address &src,
                            const Address &dst, unsigned &budget,
                            bool sourceOnly = false);
  bool isRangeTransparent(Operation *first, Operation *last, const Address &src,
                          const Address &dst,
                          SmallVectorImpl<SinkableEnd> *sinkable = nullptr,
                          bool sourceOnly = false);
  std::optional<CopySlice> matchCopyPair(POP::StoreOp store);
  std::optional<CopySlice> matchCopyOp(POP::MemcpyOp copy);
  std::optional<CopySlice> matchWholeAggregateCopy(POP::StoreOp store);
};

/// True if `op` may be stepped over without changing what a copy between
/// `src` and `dst` moves.
///
/// The rewrite gathers every read and write at the last store, so an op it
/// steps over must neither write what is read nor read what is written. A
/// third allocation is distinct from both ranges, and a load outside the
/// destination is what lets a run span more than one pair.
///
/// With `sourceOnly` the copy stays where its store already was and writes
/// the whole destination there. Then only a write to the source disturbs it,
/// and an op may read either range or write the destination.
bool MemoryCopyOptimizerPass::isTransparent(Operation *op, const Address &src,
                                            const Address &dst,
                                            bool sourceOnly) {
  if (isa<DebugInfo::ValueOp>(op) || mlir::isMemoryEffectFree(op))
    return true;

  // A start brings storage into being and discards what it held. The copy is
  // written after it, so a start on the destination disturbs nothing, while
  // one on the source discards bytes the copy then reads.
  if (auto start = dyn_cast<StackAllocLifetimeStartOp>(op))
    return llvm::all_of(start->getOperands(), [&](Value value) {
      return areDistinctObjects(resolveAddress(value, target, layout), src,
                                escapes);
    });

  // An atomic access orders this thread's writes against another thread's,
  // including writes to objects this pass has no name for. Moving a copy
  // across one changes which of them the copy can read.
  if (hasAtomicOrdering(op))
    return false;

  // An operation this pass does not model still cannot reach an allocation
  // whose address has not escaped where that operation runs: a call, a
  // region, or anything else reaches it only through a pointer, and every
  // pointer to it is one the escape walk already saw. An escape ahead of `op`
  // ends that, because the code it hands the address to may run here and
  // write what this range reads. The explicit accesses below stay, because a
  // store through such a pointer is visible here and does disturb the range.
  const bool privateEnds = isPrivateStackAt(src, op, escapes) &&
                           (sourceOnly || isPrivateStackAt(dst, op, escapes));

  if (auto store = dyn_cast<POP::StoreOp>(op)) {
    Address addr = resolveAddress(store.getPtr(), target, layout);
    return areDistinctObjects(addr, src, escapes) &&
           (sourceOnly || areDistinctObjects(addr, dst, escapes));
  }

  if (auto load = dyn_cast<POP::LoadOp>(op)) {
    if (sourceOnly)
      return true;
    Address addr = resolveAddress(load.getPtr(), target, layout);
    return areDistinctObjects(addr, dst, escapes);
  }

  // A copy writes its destination and reads its source. The write has to
  // leave both ranges alone, and the read has to leave the destination alone:
  // the run's writes are gathered at its last one, so a read of the
  // destination in between would see bytes the copy has not written yet.
  if (auto copy = dyn_cast<POP::MemcpyOp>(op)) {
    Address written = resolveAddress(copy.getDst(), target, layout);
    if (!areDistinctObjects(written, src, escapes))
      return false;
    if (sourceOnly)
      return true;
    Address read = resolveAddress(copy.getSrc(), target, layout);
    return areDistinctObjects(written, dst, escapes) &&
           areDistinctObjects(read, dst, escapes);
  }

  // A new allocation is a new object, so it is neither range.
  if (isa<StackAllocationOp>(op))
    return true;

  // Ending an allocation's lifetime takes its storage away: before the copy
  // that is written at the end of this range, that leaves it reading or
  // writing storage that is gone.
  if (auto end = dyn_cast<StackAllocLifetimeEndOp>(op)) {
    for (Value value : end->getOperands()) {
      Address addr = resolveAddress(value, target, layout);
      if (!areDistinctObjects(addr, src, escapes) ||
          (!sourceOnly && !areDistinctObjects(addr, dst, escapes)))
        return false;
    }
    return true;
  }

  return privateEnds;
}

/// A budget keeps a large body from costing more to examine than the rewrite
/// it guards saves.
static constexpr unsigned kTransparencyBudget = 4096;

/// Whether any allocation `end` closes is started again between `end` and
/// `anchor`. Such a start begins a lifetime the sunk marker would close
/// instead of the one it was written for.
static bool lifetimeRestartsBefore(Operation *end, Operation *anchor) {
  llvm::SmallPtrSet<Value, 4> closed(llvm::from_range, end->getOperands());
  auto restarts = [&](Operation *op) {
    bool found = false;
    op->walk([&](StackAllocLifetimeStartOp start) {
      if (llvm::any_of(start->getOperands(),
                       [&](Value v) { return closed.contains(v); })) {
        found = true;
        return mlir::WalkResult::interrupt();
      }
      return mlir::WalkResult::advance();
    });
    return found;
  };
  // The anchor is examined too, not just the operations before it: the copy
  // is written inside it, so a restart in one of its regions still precedes
  // the read.
  for (Operation *op = end->getNextNode(); op; op = op->getNextNode()) {
    if (restarts(op))
      return true;
    if (op == anchor)
      break;
  }
  return false;
}

/// True if `op` and everything its regions run leave both ranges alone.
///
/// An operation's own opacity says nothing about the code inside it, and the
/// privacy argument does not either: a write through a pointer this pass
/// walked is private and still lands in the range.
bool MemoryCopyOptimizerPass::isSubtreeTransparent(Operation *op,
                                                   const Address &src,
                                                   const Address &dst,
                                                   unsigned &budget,
                                                   bool sourceOnly) {
  bool clean = true;
  op->walk([&](Operation *nested) {
    if (budget == 0 || !isTransparent(nested, src, dst, sourceOnly)) {
      clean = false;
      return mlir::WalkResult::interrupt();
    }
    --budget;
    return mlir::WalkResult::advance();
  });
  return clean;
}

/// True if control can leave `op` from inside one of its regions without
/// reaching the operation after `op`: an `hlcf.break`, `hlcf.continue` or
/// `hlcf.return` whose target sits outside `op`.
///
/// A run defers each write to its last writer. On such a path the last writer
/// never runs, so the deferred writes would be lost. The privacy of the two
/// ranges does not help: the function still reads the destination afterwards.
static bool exitsEarly(Operation *op) {
  if (op->getNumRegions() == 0)
    return false;
  bool exits = false;
  op->walk([&](Operation *nested) {
    if (nested == op || !nested->hasTrait<mlir::OpTrait::IsTerminator>())
      return mlir::WalkResult::advance();
    // A terminator this pass does not model can leave for anywhere.
    auto term = dyn_cast<HLCF::ControlFlowTerminator>(nested);
    Operation *target = term ? HLCF::getParentNode(term) : nullptr;
    if (target && (target == op || op->isProperAncestor(target)))
      return mlir::WalkResult::advance();
    exits = true;
    return mlir::WalkResult::interrupt();
  });
  return exits;
}

/// A lifetime end the walk stepped over, and the operation it has to move
/// past so the copy still finds the storage it reads.
struct SinkableEnd {
  Operation *marker;
  Operation *after;
};

/// True if nothing between `first` and `last` disturbs a copy between `src`
/// and `dst`.
///
/// Any lifetime end the walk stepped over is appended to `sinkable`; the
/// caller must move each one before it writes the copy, or the copy reads
/// storage the marker has already taken away.
bool MemoryCopyOptimizerPass::isRangeTransparent(
    Operation *first, Operation *last, const Address &src, const Address &dst,
    SmallVectorImpl<SinkableEnd> *sinkable, bool sourceOnly) {
  // The copy is written where `last` is, so it reads the source there rather
  // than where `first` read it. Everything that could run in between has to
  // leave both ranges alone.
  // A budget keeps a large body from costing more than the rewrite saves.
  unsigned budget = kTransparencyBudget;
  if (first->getBlock() == last->getBlock()) {
    for (Operation *op = first->getNextNode(); op != last;
         op = op->getNextNode())
      if (!op || !isSubtreeTransparent(op, src, dst, budget, sourceOnly))
        return false;
    return true;
  }

  // `last` may sit inside a region nested under `first`'s block, which is
  // where a whole-aggregate copy into a conditional lands. The enclosing
  // operation in that block anchors the walk.
  Operation *anchor = last;
  while (anchor && anchor->getBlock() != first->getBlock())
    anchor = anchor->getParentOp();
  // Not nested beneath `first`: a sibling or shallower region has no single
  // path from one to the other for this walk to cover.
  if (!anchor)
    return false;

  for (Operation *op = first->getNextNode(); op != anchor;
       op = op->getNextNode()) {
    if (!op)
      return false;
    if (isSubtreeTransparent(op, src, dst, budget, sourceOnly))
      continue;
    // A lifetime end only takes storage away early. Moving it past the
    // operation the copy is written inside keeps the storage for as long as
    // the copy reads it, and leaves the marker running exactly once -- but
    // only while that storage stays the same storage. A start between the two
    // positions begins a fresh, uninitialized lifetime, so sinking the end
    // past it would both end the wrong one and leave the copy reading what
    // the restart threw away.
    if (sinkable && isa<StackAllocLifetimeEndOp>(op) &&
        !lifetimeRestartsBefore(op, anchor)) {
      sinkable->push_back({op, anchor});
      continue;
    }
    return false;
  }

  // Inside the anchor every operation counts, not just the ones before
  // `last`: the region may run more than once, so an operation after `last`
  // precedes it on the next pass.
  bool clean = true;
  anchor->walk([&](Operation *op) {
    // The anchor is the region's own operation, not something that runs
    // before `last` inside it.
    if (op == last || op == anchor)
      return mlir::WalkResult::advance();
    if (budget == 0 || !isTransparent(op, src, dst, sourceOnly)) {
      clean = false;
      return mlir::WalkResult::interrupt();
    }
    --budget;
    return mlir::WalkResult::advance();
  });
  return clean;
}

/// One element of a copy: `size` bytes read at `src` and written at `dst`,
/// either by a `pop.load`/`pop.store` pair or by an existing `pop.memcpy`.
///
/// Stating the element as a byte range rather than as a shape of operations is
/// what lets a run mix the two, so `store`+`memcpy` and `memcpy`+`store` need
/// no cases of their own.
struct CopySlice {
  POP::LoadOp load;
  POP::StoreOp store;
  POP::MemcpyOp copy;
  Address src;
  Address dst;
  int64_t size = 0;
  /// Set when the slice stands on its own justification rather than on a
  /// neighbour's. A run reads every source at its last writer, which such a
  /// slice's own walk cleared only for its own position, so merging it would
  /// move a read past writes nothing cleared.
  bool standalone = false;

  /// The operation that writes the range, which is where a run is rewritten.
  Operation *writer() {
    return copy ? copy.getOperation() : store.getOperation();
  }
  Value srcPtr() { return copy ? copy.getSrc() : load.getPtr(); }
  Value dstPtr() { return copy ? copy.getDst() : store.getPtr(); }
};

/// Whether a `pop.load`/`pop.store` pair can become a copy at all.
/// `pop.memcpy` is unordered, unscoped and cached, and it produces no value,
/// so a pair that asks for more than that, or whose loaded value has a second
/// user, stays as it is. A `debuginfo.value` is such a user.
static bool pairIsCopyable(POP::LoadOp load, POP::StoreOp store) {
  return load.getResult().hasOneUse() && !POP::isVolatileAccess(load) &&
         !POP::isVolatileAccess(store) &&
         load.getOrdering() == AtomicOrdering::NOT_ATOMIC &&
         store.getOrdering() == AtomicOrdering::NOT_ATOMIC &&
         !mightBeNonTemporal(load.getIsNonTemporalAttr()) &&
         !mightBeNonTemporal(store.getIsNonTemporalAttr());
}

/// Match `store` and the load feeding it as a copy of one contiguous range.
/// Everything `pop.memcpy` cannot promise is rejected here.
std::optional<CopySlice>
MemoryCopyOptimizerPass::matchCopyPair(POP::StoreOp store) {
  auto load = store.getArg().getDefiningOp<POP::LoadOp>();
  if (!load)
    return std::nullopt;

  if (!pairIsCopyable(load, store))
    return std::nullopt;

  std::optional<int64_t> size =
      layout.getTypeStoreSize(target, store.getArg().getType());
  if (!size || *size <= 0)
    return std::nullopt;

  // `pop.memcpy` is a copy, not a move, so the two ranges must not overlap.
  // Only bases this pass can tell apart make that true.
  Address src = resolveAddress(load.getPtr(), target, layout);
  Address dst = resolveAddress(store.getPtr(), target, layout);
  if (!areDistinctObjects(src, dst, escapes))
    return std::nullopt;

  if (!isRangeTransparent(load, store, src, dst))
    return std::nullopt;

  return CopySlice{load,
                   store,
                   {},
                   src,
                   dst,
                   *size,
                   /*standalone=*/load->getBlock() != store->getBlock()};
}

/// Match an existing `pop.memcpy` as a run element, so adjacent copies merge
/// into one and a copy can continue a run of pairs.
///
/// A copy needs no transparency walk of its own: it reads and writes in a
/// single operation, so there is no gap between the two for anything to come
/// between.
std::optional<CopySlice>
MemoryCopyOptimizerPass::matchCopyOp(POP::MemcpyOp copy) {
  // The merged copy would be one unordered access where the attribute asks for
  // a fixed number of them.
  if (POP::isVolatileAccess(copy))
    return std::nullopt;

  std::optional<int64_t> size = matchConstantIndex(copy.getLen());
  if (!size || *size <= 0)
    return std::nullopt;

  Address src = resolveAddress(copy.getSrc(), target, layout);
  Address dst = resolveAddress(copy.getDst(), target, layout);
  if (!areDistinctObjects(src, dst, escapes))
    return std::nullopt;

  return CopySlice{{}, {}, copy, src, dst, *size};
}

/// Match a whole-aggregate `pop.load` feeding `store` as one copy.
///
/// Such a pair is one copy on its own, so it needs none of the slice lining up
/// `matchCopyPair` establishes. Overlap is ruled out by the allocation the
/// store writes into rather than by comparing two ranges, so an unresolved
/// source is still safe while that allocation's address has not escaped.
std::optional<CopySlice>
MemoryCopyOptimizerPass::matchWholeAggregateCopy(POP::StoreOp store) {
  auto load = store.getArg().getDefiningOp<POP::LoadOp>();
  if (!load)
    return std::nullopt;

  // Below the minimum the aggregate still has a register form, which beats a
  // memcpy instruction.
  Type aggregate = store.getArg().getType();
  if (!isa<POP::ArrayType, StructType>(aggregate))
    return std::nullopt;
  std::optional<int64_t> size = layout.getTypeStoreSize(target, aggregate);
  if (!size || *size < static_cast<int64_t>(minSize))
    return std::nullopt;

  if (!pairIsCopyable(load, store))
    return std::nullopt;

  // A copy is not a move, so the two ranges may not partially overlap. This
  // is the same question a run of element copies asks, and the answer does
  // not require an allocation at either operand. A global and an argument
  // are objects this pass can tell apart too.
  Address src = resolveAddress(load.getPtr(), target, layout);
  Address dst = resolveAddress(store.getPtr(), target, layout);
  if (!areDistinctObjects(src, dst, escapes))
    return std::nullopt;

  // Both ranges must still hold what the pair read and wrote. The copy is
  // written where the store is, so the walk covers everything that can run
  // between the two -- including a store inside a region under the load's
  // block.
  // Sinking here rather than at the rewrite: a match that got this far is
  // always flushed, and moving a lifetime end only ever extends a lifetime,
  // so the markers are correct whether or not the copy is written.
  SmallVector<SinkableEnd> sinkable;
  if (!isRangeTransparent(load, store, src, dst, &sinkable,
                          /*sourceOnly=*/true))
    return std::nullopt;
  for (const SinkableEnd &end : sinkable)
    end.marker->moveAfter(end.after);

  return CopySlice{load, store, {}, src, dst, *size, /*standalone=*/true};
}

/// A run of copy pairs covering one contiguous range at each operand.
struct CopyRun {
  SmallVector<CopySlice> slices;

  bool empty() const { return slices.empty(); }
  int64_t bytes() const {
    if (slices.empty())
      return 0;
    // A run of one covers exactly its own slice, whether or not the offset
    // into the object is known. `extend` keeps every longer run to offsets it
    // could compute.
    if (slices.size() == 1)
      return slices.front().size;
    return *slices.back().src.offset + slices.back().size -
           *slices.front().src.offset;
  }

  /// Extend the run with `slice` if it continues both ranges, else return
  /// false.
  bool extend(const CopySlice &slice) {
    if (slices.empty()) {
      slices.push_back(slice);
      return true;
    }
    const CopySlice &last = slices.back();
    if (slice.standalone || last.standalone)
      return false;
    if (!slice.src.sameObjectAs(last.src) || !slice.dst.sameObjectAs(last.dst))
      return false;
    // Contiguity is a claim about offsets, so a slice without them continues
    // nothing and starts a run of its own.
    if (!slice.src.offset || !slice.dst.offset || !last.src.offset ||
        !last.dst.offset)
      return false;
    if (*slice.src.offset != *last.src.offset + last.size ||
        *slice.dst.offset != *last.dst.offset + last.size)
      return false;
    slices.push_back(slice);
    return true;
  }
};

void MemoryCopyOptimizerPass::runOnOperation() {
  // The answers are keyed on this operation's allocations and types, so the
  // run starts with none of the previous one's.
  escapes.clear();
  layout = LayoutCache();

  // `getTypeStoreSize` asserts on an empty data layout rather than returning
  // nullopt, so every size this pass asks for needs the layout checked first.
  // The REPL compiles with no layout.
  target = lookupTargetInfo(getOperation());
  if (!target || target.getDataLayout().toString().empty())
    return;

  minSize = minMemcpySize;
  if (auto clOpt = KGENPassCLOptions::minMemcpySize())
    minSize = *clOpt;

  OpBuilder builder{getOperation()->getContext()};
  SmallVector<Operation *> toDelete;

  // The run is rewritten at its last store, where both ranges are complete.
  auto flush = [&](CopyRun &run) {
    if (run.empty())
      return;
    CopySlice &first = run.slices.front();
    // A lone copy is already the operation this rewrite would emit.
    if (run.slices.size() == 1 && first.copy) {
      run.slices.clear();
      return;
    }

    if (run.bytes() >= static_cast<int64_t>(minSize)) {
      Operation *lastWriter = run.slices.back().writer();
      builder.setInsertionPoint(lastWriter);
      auto indexTy = SIMDType::getScalarIndexType(&getContext());
      Value len = ParamConstantOp::create(
          builder, lastWriter->getLoc(),
          SIMDAttr::get(static_cast<uint64_t>(run.bytes()), indexTy));
      POP::MemcpyOp::create(builder, lastWriter->getLoc(), first.dstPtr(),
                            first.srcPtr(), len, /*isVolatile=*/false);
      for (CopySlice &slice : run.slices) {
        if (slice.copy) {
          toDelete.push_back(slice.copy);
          continue;
        }
        // The store uses the load, so the store must be erased first.
        toDelete.push_back(slice.store);
        toDelete.push_back(slice.load);
      }
      ++numMemcpys;
      numFoldedSlices += run.slices.size();
    }
    run.slices.clear();
  };

  getOperation()->walk([&](Block *block) {
    CopyRun run;
    // Shared across the block, so a body full of regions costs one budget
    // between them rather than one each. Exhausting it ends the run in
    // progress, which is the conservative answer.
    unsigned budget = kTransparencyBudget;
    for (Operation &op : *block) {
      std::optional<CopySlice> slice;
      if (auto store = dyn_cast<POP::StoreOp>(&op)) {
        slice = matchCopyPair(store);
        if (!slice)
          slice = matchWholeAggregateCopy(store);
      } else if (auto copy = dyn_cast<POP::MemcpyOp>(&op))
        slice = matchCopyOp(copy);

      if (slice) {
        if (run.extend(*slice))
          continue;
        // The slice starts a range of its own.
        flush(run);
        run.extend(*slice);
        continue;
      }
      // Everything the operation runs counts, not just the operation itself:
      // a region writing one of the ranges disturbs it exactly as a write
      // beside it would.
      if (!run.empty() && !exitsEarly(&op) &&
          isSubtreeTransparent(&op, run.slices.front().src,
                               run.slices.front().dst, budget)) {
        continue;
      }
      flush(run);
    }
    flush(run);
  });

  for (Operation *op : toDelete)
    op->erase();

  // Control flow is not modified.
  markAnalysesPreserved<HLCF::CFGAnalysis>();
}
} // namespace
