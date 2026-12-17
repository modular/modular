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

#include "MemoryLocation.h"

#include "LayoutCache.h"

#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/POPDialect/POPTypes.h"
#include "Mojo/POPDialect/POPUtils.h"
#include "Support/DebugInfoDialect/IR/DebugInfoOps.h"
#include "Support/MDialect/MTypeInterfaces.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

using namespace M;
using namespace KGEN;
using namespace POP;

namespace {
/// Whether `op` may hand a pointer operand to code the escape walk does not
/// reach: a result it computes, a region it runs, or the successor or parent
/// a terminator forwards to. `pop.select` is the plain case, and a pointer
/// carried out of an `hlcf.if` through its yield is the subtle one.
bool forwardsPointer(Operation *op) {
  if (op->getNumRegions() != 0 || op->hasTrait<mlir::OpTrait::IsTerminator>())
    return true;
  // Any result may carry the address onward and none of those hops are ones
  // this walk inverts: `kgen.struct.create` hides a pointer in an aggregate,
  // and `pop.pointer_to_index` hands it over as a number.
  return op->getNumResults() != 0;
}
} // namespace

namespace M::KGEN {

/// The operations through which `alloc`'s address reaches code this walk does
/// not follow. An empty list means the address never left the pointer graph
/// below.
///
/// The list is positional: code reached through one of these cannot address
/// the object before it runs.
static ArrayRef<Operation *> escapingUses(StackAllocationOp alloc,
                                          EscapeCache &cache) {
  // Asked once per aliasing query, of which there is one per operation a run
  // steps over, and the answer cannot change while the pass runs.
  auto [entry, inserted] = cache.try_emplace(alloc);
  if (!inserted)
    return entry->second;

  SmallVector<Value> worklist{alloc.getResult()};
  llvm::SmallPtrSet<Value, 8> seen{alloc.getResult()};
  while (!worklist.empty()) {
    Value ptr = worklist.pop_back_val();
    for (OpOperand &use : ptr.getUses()) {
      Operation *user = use.getOwner();
      // Reinterprets the pointee without moving the address. Every hop
      // followed here must be one `resolveAddress` can invert, or a store
      // through it resolves to no object and compares distinct from its own.
      if (isa<POP::ArrayGEPOp, StructGEPOp, POP::OffsetOp, PointerBitcastOp,
              POP::UnionBitcastOp>(user)) {
        Value derived = user->getResult(0);
        if (seen.insert(derived).second)
          worklist.push_back(derived);
        continue;
      }
      if (isa<POP::LoadOp, POP::MemcpyOp, StackAllocLifetimeStartOp,
              StackAllocLifetimeEndOp, DebugInfo::ValueOp>(user))
        continue;
      // A store through the pointer writes the object; a store of the pointer
      // itself puts the address somewhere this pass cannot follow.
      if (auto store = dyn_cast<POP::StoreOp>(user)) {
        if (store.getArg() != ptr)
          continue;
        entry->second.push_back(user);
        continue;
      }
      // Everything else lets the address out: a call, whose body this pass
      // does not see, an operation that may write memory without saying
      // where, or one that forwards the pointer past this walk. An operation
      // that merely reads the pointer, or computes a non-pointer value from
      // it, leaves the object alone.
      if (isa<mlir::CallOpInterface>(user) || !mlir::isMemoryEffectFree(user) ||
          forwardsPointer(user))
        entry->second.push_back(user);
    }
  }
  return entry->second;
}

/// Whether `op` sits in a region that runs more than once, where a later
/// operation precedes an earlier one on the next run, and position in the
/// block proves nothing about order.
static bool runsRepeatedly(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp())
    if (isa<HLCF::LoopOp, HLCF::ForOp, HLCF::ComptimeForOp>(parent))
      return true;
  return false;
}

/// The operation in `block` that encloses `op`, `op` itself when it is already
/// there, and null when `op` lies outside `block`. Two operations at different
/// depths are ordered against each other through this.
static Operation *enclosingIn(Operation *op, Block *block) {
  while (op && op->getBlock() != block)
    op = op->getParentOp();
  return op;
}

/// True if `alloc`'s address cannot have reached code this analysis does not
/// follow by the time `point` runs.
///
/// The ordering needs one block's straight run: a region that runs again puts
/// its later operations before `point`, and a branch gives no order at all.
static bool addressIsPrivateAt(StackAllocationOp alloc, Operation *point,
                               EscapeCache &cache) {
  ArrayRef<Operation *> escapes = escapingUses(alloc, cache);
  if (escapes.empty())
    return true;
  if (runsRepeatedly(point))
    return false;

  for (Operation *escape : escapes) {
    Operation *anchor = enclosingIn(escape, point->getBlock());
    if (!anchor || !point->isBeforeInBlock(anchor) || runsRepeatedly(escape))
      return false;
  }
  return true;
}

/// The byte offset a `kgen.struct.gep` chain reaches from the start of its
/// container. Each level of a compact gep adds its own field offset. Declines
/// a chain whose levels or indices the layout does not give.
static std::optional<int64_t> structGEPByteOffset(StructGEPOp gep,
                                                  TargetInfoAttr target,
                                                  LayoutCache &layout) {
  auto containerPtr = dyn_cast<PointerType>(gep.getContainer().getType());
  if (!containerPtr)
    return std::nullopt;
  FailureOr<StructIndexChain> chain = walkStructIndices(
      containerPtr.getElementType(), gep.getIndices().getValue());
  if (failed(chain))
    return std::nullopt;
  int64_t offset = 0;
  for (auto [level, index] : llvm::zip_equal(chain->levels, chain->indices)) {
    std::optional<SmallVector<int64_t>> offsets =
        layout.getAggregateElementOffsets(target, level);
    // The last entry is the struct's own size, so a field may not reach it.
    if (!offsets || index < 0 ||
        index + 1 >= static_cast<int64_t>(offsets->size()))
      return std::nullopt;
    offset += (*offsets)[index];
  }
  return offset;
}

/// True if `alloc`'s address reaches code this analysis does not follow,
/// anywhere in the function.
static bool addressEscapes(StackAllocationOp alloc, EscapeCache &cache) {
  return !escapingUses(alloc, cache).empty();
}

bool areDistinctObjects(const Address &a, const Address &b,
                        EscapeCache &cache) {
  // An allocation whose address never escaped cannot be what an unresolved
  // pointer points at: every name for it is one this pass just walked.
  if (!a || !b) {
    const Address &known = a ? a : b;
    const Address &other = a ? b : a;
    if (known.base != Base::Stack || other.base != Base::Unknown)
      return false;
    auto alloc = cast<StackAllocationOp>(known.op);
    if (!addressEscapes(alloc, cache))
      return true;
    // The allocation's address does reach memory somewhere. It still cannot
    // be what `other` points at if the allocation did not exist when that
    // pointer was produced: nothing held its address to be read back. Only a
    // straight run of operations proves that, since a region that runs again
    // could read on a later pass what an earlier one wrote.
    Operation *def = other.unresolvedDef;
    if (!def)
      return false;
    Operation *anchor = enclosingIn(alloc, def->getBlock());
    if (!anchor || !def->isBeforeInBlock(anchor))
      return false;
    // A region that runs again would let a later pass read what an earlier
    // one stored, so neither end may sit in one.
    return !runsRepeatedly(alloc) && !runsRepeatedly(def);
  }
  switch (a.base) {
  case Base::Stack:
    return (b.base == Base::Stack && a.op != b.op) || b.base == Base::Global ||
           b.base == Base::Argument;
  case Base::Global:
    return (b.base == Base::Global && a.sym != b.sym) || b.base == Base::Stack;
  case Base::Argument:
    return b.base == Base::Stack;
  case Base::Unknown:
    return false;
  }
  return false;
}

Address resolveAddress(Value ptr, TargetInfoAttr target, LayoutCache &layout) {
  // No object is known, so no offset into one is known either.
  auto unresolved = [](Value v) {
    Address addr;
    addr.offset = std::nullopt;
    addr.unresolvedDef = v ? v.getDefiningOp() : nullptr;
    return addr;
  };
  std::optional<int64_t> offset = 0;
  while (ptr) {
    if (auto alloc = ptr.getDefiningOp<StackAllocationOp>())
      return {Base::Stack, alloc, {}, offset, {}};
    if (auto global = ptr.getDefiningOp<GlobalAllocOp>())
      return {Base::Global, global, global.getNameAttr(), offset, {}};

    Operation *def = ptr.getDefiningOp();
    if (!def) {
      // No defining op. Only a parameter of an outermost function is a
      // pointer the caller supplied: a nested region's entry block takes its
      // arguments from inside the function, and a nested function is called
      // from inside the enclosing one, which can hand it the address of a
      // local allocation.
      auto arg = dyn_cast<BlockArgument>(ptr);
      if (arg && arg.getOwner()->isEntryBlock()) {
        auto func = dyn_cast_or_null<mlir::FunctionOpInterface>(
            arg.getOwner()->getParentOp());
        if (func && !func->getParentOfType<mlir::FunctionOpInterface>())
          return {Base::Argument, nullptr, {}, offset, arg};
      }
      return unresolved(ptr);
    }

    // A bitcast reinterprets the pointee without moving the address, and a
    // union's members all start where the union does.
    if (auto bitcast = dyn_cast<PointerBitcastOp>(def)) {
      ptr = bitcast.getInput();
      continue;
    }

    if (auto bitcast = dyn_cast<POP::UnionBitcastOp>(def)) {
      ptr = bitcast.getValue();
      continue;
    }

    // The escape walk follows the three hops below without counting an
    // escape, so each one has to keep its object. A store through a hop that
    // lost it resolves to no object and compares distinct from its own
    // allocation. Only the offset is lost.
    if (auto gep = dyn_cast<POP::ArrayGEPOp>(def)) {
      std::optional<int64_t> index = matchConstantIndex(gep.getIndex());
      std::optional<int64_t> stride;
      if (auto arrayPtr = dyn_cast<PointerType>(gep.getArray().getType()))
        if (auto arrayTy = dyn_cast<POP::ArrayType>(arrayPtr.getElementType()))
          stride = layout.getTypeAllocSize(target, arrayTy.getElementType());
      if (index && stride && offset)
        *offset += *index * *stride;
      else
        offset.reset();
      ptr = gep.getArray();
      continue;
    }

    if (auto gep = dyn_cast<StructGEPOp>(def)) {
      std::optional<int64_t> fieldOffset =
          structGEPByteOffset(gep, target, layout);
      if (fieldOffset && offset)
        *offset += *fieldOffset;
      else
        offset.reset();
      ptr = gep.getContainer();
      continue;
    }

    if (auto offsetOp = dyn_cast<POP::OffsetOp>(def)) {
      std::optional<int64_t> index = matchConstantIndex(offsetOp.getIndex());
      std::optional<int64_t> stride;
      if (auto ptrTy = dyn_cast<PointerType>(offsetOp.getPtr().getType()))
        stride = layout.getTypeAllocSize(target, ptrTy.getElementType());
      if (index && stride && offset)
        *offset += *index * *stride;
      else
        offset.reset();
      ptr = offsetOp.getPtr();
      continue;
    }

    return unresolved(ptr);
  }
  return unresolved(ptr);
}

bool hasAtomicOrdering(Operation *op) {
  return llvm::any_of(op->getAttrs(), [](NamedAttribute attr) {
    auto ordering = dyn_cast<POP::AtomicOrderingAttr>(attr.getValue());
    return ordering && ordering.getValue() != POP::AtomicOrdering::NOT_ATOMIC;
  });
}

bool isPrivateStackAt(const Address &addr, Operation *point,
                      EscapeCache &cache) {
  return addr.base == Base::Stack &&
         addressIsPrivateAt(cast<StackAllocationOp>(addr.op), point, cache);
}

bool mightBeNonTemporal(Attribute isNonTemporal) {
  auto boolAttr = dyn_cast<BoolAttr>(isNonTemporal);
  return !boolAttr || boolAttr.getValue();
}

/// Whether `op` itself may write the object, with the operations its regions
/// hold left to `mayWriteObject`.
static bool opWritesObject(Operation *op, const Address &addr,
                           TargetInfoAttr target, EscapeCache &cache,
                           LayoutCache &layout) {
  if (isa<DebugInfo::ValueOp>(op) || mlir::isMemoryEffectFree(op))
    return false;

  // A start brings storage into being and discards what it held, which is a
  // write of every byte. An end takes the storage away, which is the same for
  // a reader that comes after it.
  if (isa<StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(op))
    return llvm::any_of(op->getOperands(), [&](Value value) {
      return !areDistinctObjects(resolveAddress(value, target, layout), addr,
                                 cache);
    });

  // An atomic access orders this thread's writes against another thread's,
  // including writes to objects this analysis cannot resolve.
  if (hasAtomicOrdering(op))
    return true;

  if (auto store = dyn_cast<POP::StoreOp>(op))
    return !areDistinctObjects(resolveAddress(store.getPtr(), target, layout),
                               addr, cache);

  if (auto copy = dyn_cast<POP::MemcpyOp>(op))
    return !areDistinctObjects(resolveAddress(copy.getDst(), target, layout),
                               addr, cache);

  // A load reads, and a new allocation is a new object.
  if (isa<POP::LoadOp, POP::StackAllocationOp>(op))
    return false;

  // Anything else, a call included, reaches the object only through a pointer,
  // and every pointer to a private allocation is one the escape walk saw.
  return !isPrivateStackAt(addr, op, cache);
}

bool mayWriteObject(Operation *op, const Address &addr, TargetInfoAttr target,
                    EscapeCache &cache, LayoutCache &layout, unsigned &budget) {
  // An op runs the operations its regions hold. A store nested in one writes
  // the object, and the escape walk does not count a store's pointer operand
  // as an escape, so the privacy check alone would miss it.
  //
  // The walk is post-order, so it charges a nested operation before the op
  // that holds it.
  return op
      ->walk([&](Operation *nested) {
        if (budget == 0)
          return WalkResult::interrupt();
        --budget;
        return opWritesObject(nested, addr, target, cache, layout)
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      })
      .wasInterrupted();
}

} // namespace M::KGEN
