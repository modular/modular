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

#include "Mojo/HLCFDialect/Analysis/CFG.h"
#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/POPDialect/POPTypes.h"
#include "Mojo/POPDialect/POPUtils.h"
#include "Support/DebugInfoDialect/IR/DebugInfoOps.h"
#include "Support/MDialect/MAttrs.h"
#include "Support/MDialect/MTypeInterfaces.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/MathExtras.h"

using namespace M;
using namespace KGEN;
using namespace POP;

namespace M::KGEN {
#define GEN_PASS_DEF_SROA
#include "Mojo/KGENPasses.h.inc"
} // namespace M::KGEN

namespace {
bool isConstantIndex(Attribute index) { return isa<IntegerAttr>(index); }

class SROAPass : public impl::SROABase<SROAPass> {
public:
  using SROABase::SROABase;
  void runOnOperation() override;
};

/// The accesses that reach one allocation through an address computed in
/// bytes, each with the element it covers. It holds no entry when some access
/// in such a chain covers no element exactly.
struct ElementSlices {
  /// Each access, and the index of the element it starts and fills.
  SmallVector<std::pair<OpOperand *, unsigned>> accesses;

  /// The addressing operations that only those accesses read, each one after
  /// the operation that defines its operand. They have no user once the
  /// accesses move to the allocations of their elements.
  SmallVector<Operation *> addressing;

  bool isAddressing(Operation *op) const { return addressingSet.contains(op); }

  llvm::SmallPtrSet<Operation *, 8> addressingSet;
};

/// Base helper class using CRTP to wrap most of the common logic between the
/// array and struct replacers.
template <typename Derived, typename ContainerType>
struct Replacer {
  OpBuilder &builder;

  /// The allocation being replaced.
  StackAllocationOp alloc;

  /// The type of the non-scalar we are turning into scalars. I.E ArrayType /
  /// StructType.
  ContainerType containerTy;

  /// The maximum number of elements to decompose.
  uint32_t maxNumElements;

  /// The new scalar stack allocations we have created.
  SmallVector<Value> &newAllocas;

  /// The layout answers of this run of the pass.
  LayoutCache &layout;

  /// The byte-addressed accesses of the allocation, each with its element.
  ElementSlices slices;

  Replacer(OpBuilder &builder, StackAllocationOp alloc, ContainerType container,
           uint32_t maxNumElements, SmallVector<Value> &valueMemCache,
           LayoutCache &layout)
      : builder(builder), alloc(alloc), containerTy(container),
        maxNumElements(maxNumElements), newAllocas(valueMemCache),
        layout(layout) {}

  ~Replacer() { newAllocas.clear(); }

  Derived *getDerived() { return static_cast<Derived *>(this); }

  /// Run the main replacement loop, going through all the uses of the stack and
  /// swapping them out for scalar equivalents.
  bool run(SmallVectorImpl<Operation *> &toDelete) {
    Derived *derived = getDerived();

    // An address computed in bytes selects no element, so the allow-list that
    // reads the users declines it. The slices give the element of each such
    // access, and the allow-list skips the addressing they resolve.
    slices = derived->resolveSlices();

    // We check if we can perform the optimization first. The copies are
    // checked after, because establishing their byte ranges costs more than
    // the allow-list that rejects most allocations.
    if (!derived->canRun() || !derived->computePartitions() ||
        !derived->prepareCopies())
      return false;

    // Create a new allocation for each scalar in the container.
    builder.setInsertionPointAfter(alloc);
    derived->createScalarAllocs();

    // Move each byte-addressed access to the allocation of its element. Its
    // addressing then has no user, and the loop below must not meet it.
    for (auto [use, index] : slices.accesses) {
      Operation *user = use->getOwner();
      builder.setInsertionPoint(user);
      Value element = derived->elementAllocation(index);
      Type addressed = use->get().getType();
      if (element.getType() != addressed)
        element = PointerBitcastOp::create(builder, user->getLoc(), addressed,
                                           element);
      use->set(element);
    }
    for (Operation *op : llvm::reverse(slices.addressing))
      op->erase();

    // For each user of the allocation replace it with the scalar equivalent.
    for (Operation *user : llvm::make_early_inc_range(alloc->getUsers())) {
      builder.setInsertionPointAfter(user);
      derived->replaceUser(user, toDelete);
    }
    toDelete.push_back(alloc);

    return true;
  }

  // Handle the cases which are the same for both array and struct (load/store)
  // then delegate any remaining to the derived class.
  void replaceUser(Operation *user, SmallVectorImpl<Operation *> &toDelete) {
    Derived *derived = getDerived();

    if (auto store = dyn_cast<StoreOp>(user)) {
      auto operand = store.getArg();
      int64_t index = 0;

      // Decompose the store into a store into each alloca.
      for (Value newAlloc : newAllocas) {
        // Extract the sub element from the value we were about to store. Each
        // derived has its own way of extracting an element.
        Value extract = derived->createExtract(store.getLoc(), operand, index);

        // Store that into the subelement instead.
        StoreOp::create(builder, store.getLoc(), extract, newAlloc);
        ++index;

        // Stack of >1 stores are implicitly only a reference to the first
        // element so we can stop after the first store.
        if constexpr (std::is_same_v<ContainerType, POP::StackAllocationOp>)
          break;
      }
      toDelete.push_back(user);
    } else if (isa<StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(user)) {
      for (auto [idx, value] : llvm::enumerate(user->getOperands())) {
        if (value == alloc) {
          user->eraseOperand(idx);
          break;
        }
      }
      user->insertOperands(user->getNumOperands(), newAllocas);
    } else {
      derived->replaceUserImpl(user, toDelete);
      toDelete.push_back(user);
    }
  }
};

class SROALeafReplacer {
public:
  DebugInfo::DIExprParameterizedLeafReplacer<unsigned> direct;
  DebugInfo::DIExprParameterizedLeafReplacer<unsigned> indirect;

  SROALeafReplacer()
      : direct(directLeafConversion), indirect(indirectLeafConversion) {}

private:
  /// Element type of field/element `i` of an aggregate (struct or array).
  static ErrorOr<Type> aggregateElementType(Type aggregate, unsigned i) {
    if (auto structType = dyn_cast<StructType>(aggregate)) {
      auto elementTypes = structType.getElementTypes();
      if (!elementTypes)
        return Error("expected struct type to have resolved element types");
      return (*elementTypes)[i];
    }
    if (auto arrayType = dyn_cast<POP::ArrayType>(aggregate))
      return arrayType.getElementType();
    return Error("expected ir type to be a struct or array type");
  }

  /// Attempt to wrap leaves of the DI expression with AggregatesInto.
  /// Expects leaves to be a struct or array value.
  static ErrorOr<DebugInfo::DIExprAttr> directLeafConversion(Type irType,
                                                             unsigned i) {
    ErrorOr<Type> newFieldType = aggregateElementType(irType, i);
    if (newFieldType.isError())
      return newFieldType.takeError();

    // The leaf type is the field/element; wrap in an AggregatesInto expr to
    // reconstruct the aggregate.
    auto newIrValue = DebugInfo::DIIRValueExprAttr::get(newFieldType.get());
    auto aggregateExpr =
        DebugInfo::DIAggregatesIntoExprAttr::get(newIrValue, i, irType);

    return aggregateExpr;
  }

  /// Attempt to wrap leaves of the DI expression with AggregatesInto.
  /// Expects leaves to be a pointer to a struct or array.
  static ErrorOr<DebugInfo::DIExprAttr> indirectLeafConversion(Type irType,
                                                               unsigned i) {
    auto ptrType = dyn_cast<PointerType>(irType);
    if (!ptrType)
      return Error("expected ir type to be a pointer type");

    Type aggregate = ptrType.getElementType();
    ErrorOr<Type> fieldType = aggregateElementType(aggregate, i);
    if (fieldType.isError())
      return fieldType.takeError();

    // The scalar allocation keeps the address space the aggregate had, so the
    // pointer to it must too or the expression does not verify.
    auto newFieldType =
        PointerType::get(fieldType.get(), ptrType.getAddressSpace());
    auto newIrValue = DebugInfo::DIIRValueExprAttr::get(newFieldType);
    auto derefExpr =
        DebugInfo::DIDerefExprAttr::get(newIrValue, fieldType.get());
    auto aggregateExpr =
        DebugInfo::DIAggregatesIntoExprAttr::get(derefExpr, i, aggregate);
    auto refExpr = DebugInfo::DIRefOfExprAttr::get(aggregateExpr, irType);

    return refExpr;
  }
};

/// `target` when it holds a data layout to compute sizes with, or null.
///
/// The size queries abort on an empty data layout rather than declining. A
/// detached function carries no module to hold one, and the REPL compiles
/// with an empty one, so every size this file computes is guarded by this.
static TargetInfoAttr layoutFor(TargetInfoAttr target) {
  if (!target || target.getDataLayout().toString().empty())
    return {};
  return target;
}

static TargetInfoAttr layoutFor(StackAllocationOp alloc) {
  return layoutFor(lookupTargetInfo(alloc));
}

/// Decomposition rebinds a pointer derived from the aggregate onto the
/// allocation of the element it named, and that allocation holds the element
/// alone. A view of it may therefore read no wider, and claim no more
/// alignment, than the element itself:
///
///   %f = kgen.struct.gep %a[0] : <struct<(index, index)>>
///   pop.pointer.bitcast %f : <index> to <si32>            // fits
///   pop.pointer.bitcast %f : <index> to <simd<2, index>>  // reaches field 1
///
/// The width and the alignment decide this, not the kind of type. The
/// layout measures an aggregate on the same terms as a scalar, and SROA
/// declines any type the layout cannot measure.
///
/// A bitcast to one of a union's own members needs no comparison: the union
/// is as wide, and as aligned, as its widest member.
static bool canRebindPointer(Type input, Type result, TargetInfoAttr target,
                             LayoutCache &layout) {
  auto src = dyn_cast<PointerType>(input);
  auto dst = dyn_cast<PointerType>(result);
  if (!src || !dst || src.getAddressSpace() != dst.getAddressSpace())
    return false;
  Type from = src.getElementType();
  Type to = dst.getElementType();
  if (from == to)
    return true;
  if (auto unionType = dyn_cast<UntaggedUnionType>(from)) {
    auto members = dyn_cast<ParamListAttr>(unionType.getVariadic());
    return members && llvm::any_of(members.getValues(), [to](TypedAttr member) {
             return ParamType::get(member) == to;
           });
  }
  // Only the width comparison needs a layout.
  if (!layoutFor(target))
    return false;
  auto fromSize = layout.getTypeStoreSize(target, from);
  auto toSize = layout.getTypeStoreSize(target, to);
  auto fromAlign = layout.getTypeABIAlign(target, from);
  auto toAlign = layout.getTypeABIAlign(target, to);
  return fromSize && toSize && *toSize <= *fromSize && fromAlign && toAlign &&
         *toAlign <= *fromAlign;
}

static bool canRebindBitcast(PointerBitcastOp cast, TargetInfoAttr target,
                             LayoutCache &layout) {
  return canRebindPointer(cast.getInput().getType(), cast.getType(), target,
                          layout);
}

/// A rebound pointer must stay within the scalar allocation for its element.
///
/// `pop.memcpy` is accepted because `prepareCopiesForDecomposition` proves its
/// range separately. The addressing in `slices` is skipped, because each
/// access below it is already proved to cover one element.
static bool areAllDerivedUsersSafeToPromote(Value ptr, LayoutCache &layout,
                                            const ElementSlices &slices) {
  TargetInfoAttr target = lookupTargetInfo(ptr.getDefiningOp());
  SmallVector<Value> worklist{ptr};
  llvm::SmallPtrSet<Value, 8> seen{ptr};
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    for (OpOperand &use : current.getUses()) {
      Operation *user = use.getOwner();
      // An access reads or writes as many bytes as its value's type. The
      // verifier ties
      // that type to the pointee, so only IR an unchecked
      // `replaceAllUsesWith` left disagreeing arrives here wider than the
      // element -- `sroa-malformed-store.mlir` holds that shape. A copy
      // states its own length, checked by `prepareCopies`.
      auto isElementType = [&](Type type) {
        auto ptrTy = dyn_cast<PointerType>(current.getType());
        return ptrTy && ptrTy.getElementType() == type;
      };
      if (isa<POP::MemcpyOp, DebugInfo::ValueOp>(user) ||
          slices.isAddressing(user))
        continue;
      if (auto load = dyn_cast<POP::LoadOp>(user)) {
        if (!isElementType(load.getResult().getType()))
          return false;
        continue;
      }
      if (auto store = dyn_cast<POP::StoreOp>(user)) {
        // Storing the pointer itself puts the address where this walk cannot
        // follow it.
        if (store.getArg() == current)
          return false;
        if (!isElementType(store.getArg().getType()))
          return false;
        continue;
      }
      if (auto gep = dyn_cast<POP::ArrayGEPOp>(user)) {
        auto array = cast<PointerType>(gep.getArray().getType())
                         .getElementAs<POP::ArrayType>();
        auto count = array.getResolvedSize();
        auto index = matchConstantIndex(gep.getIndex());
        if (!count || !index || *index < 0 || *index >= *count)
          return false;
      }
      // A parametric index selects no field, and the verifier does not tie
      // the result type to one, so what it addresses is not established.
      if (auto gep = dyn_cast<StructGEPOp>(user))
        if (!llvm::all_of(gep.getIndices(), isConstantIndex))
          return false;
      if (auto cast = dyn_cast<PointerBitcastOp>(user))
        if (!canRebindBitcast(cast, target, layout))
          return false;
      if (isa<StructGEPOp, POP::ArrayGEPOp, PointerBitcastOp,
              POP::UnionBitcastOp>(user)) {
        Value derived = user->getResult(0);
        if (seen.insert(derived).second)
          worklist.push_back(derived);
        continue;
      }
      // A yield hands its operand out as a result of the owning operation, so
      // the pointer carries on from there. Terminators forwarding to a block
      // argument fall through to the rejection below.
      if (auto yield = dyn_cast<HLCF::YieldOp>(user)) {
        Operation *owner = yield->getParentOp();
        unsigned index = use.getOperandNumber();
        if (index >= owner->getNumResults())
          return false;
        Value result = owner->getResult(index);
        if (seen.insert(result).second)
          worklist.push_back(result);
        continue;
      }
      return false;
    }
  }
  return true;
}

/// The ABI alignment of `type`, declining when no data layout in scope says
/// what it is.
static std::optional<int64_t> abiAlignOf(TargetInfoAttr target, Type type,
                                         LayoutCache &layout) {
  if (!layoutFor(target))
    return std::nullopt;
  return layout.getTypeABIAlign(target, type);
}

/// Whether the alignment the scalars have to carry can be established. An
/// alignment still held as a parametric expression is not a number to take the
/// larger of, and it may resolve to more than the aggregate's own, so neither
/// value can stand in for what the elements were addressed through.
static bool canEstablishAlignment(StackAllocationOp alloc) {
  TypedAttr stated = alloc.getAlignmentAttr();
  return !stated || isa<IntegerAttr>(stated);
}

/// The alignment the whole allocation is lowered with, the larger of its type's
/// ABI alignment and the one it states, or nullopt when neither is a number.
static std::optional<int64_t> allocationAlignment(StackAllocationOp alloc,
                                                  LayoutCache &layout) {
  int64_t statedAlign = 0;
  if (auto attr = dyn_cast_if_present<IntegerAttr>(alloc.getAlignmentAttr()))
    statedAlign = attr.getInt();
  auto ptr = cast<PointerType>(alloc.getResult().getType());
  std::optional<int64_t> abi =
      abiAlignOf(lookupTargetInfo(alloc), ptr.getElementType(), layout);
  if (!abi && statedAlign <= 0)
    return std::nullopt;
  return std::max(abi.value_or(0), statedAlign);
}

/// The alignment an element `offset` bytes into the allocation is reached
/// through. An access to it can have been written against what the aggregate
/// around it provided rather than its own type, but only as far into the
/// allocation as the offset itself is aligned, which is the rule LLVM's SROA
/// keeps. An offset this cannot be told costs the element the allocation's
/// whole alignment, which over-aligns it rather than under-aligning it.
static TypedAttr elementAlignment(OpBuilder &builder, StackAllocationOp alloc,
                                  std::optional<int64_t> offset,
                                  LayoutCache &layout) {
  std::optional<int64_t> whole = allocationAlignment(alloc, layout);
  if (!whole)
    return alloc.getAlignmentAttr();
  int64_t align = *whole;
  if (offset && *offset > 0 && llvm::isPowerOf2_64(align)) {
    align = llvm::commonAlignment(llvm::Align(align),
                                  static_cast<uint64_t>(*offset))
                .value();
  }
  return builder.getIndexAttr(align);
}

/// The pointer `use` derives from the one it is an operand of, or a null value
/// when it derives none. Every hop `areAllDerivedUsersSafeToPromote` accepts
/// has to appear here, or a copy behind it is rebound without being proved.
static Value derivedPointer(OpOperand &use) {
  Operation *user = use.getOwner();
  if (isa<POP::ArrayGEPOp, StructGEPOp, POP::OffsetOp, PointerBitcastOp,
          POP::UnionBitcastOp>(user))
    return user->getResult(0);
  if (auto yield = dyn_cast<HLCF::YieldOp>(user)) {
    Operation *owner = yield->getParentOp();
    unsigned index = use.getOperandNumber();
    if (index < owner->getNumResults())
      return owner->getResult(index);
  }
  return {};
}

/// True if any `pop.memcpy` is reachable from `ptr`. Most allocations reach
/// none, and this costs far less than establishing a byte range.
static bool hasCopyUser(Value ptr) {
  SmallVector<Value> worklist{ptr};
  llvm::SmallPtrSet<Value, 8> seen{ptr};
  while (!worklist.empty())
    for (OpOperand &use : worklist.pop_back_val().getUses()) {
      if (isa<POP::MemcpyOp>(use.getOwner()))
        return true;
      Value derived = derivedPointer(use);
      if (derived && seen.insert(derived).second)
        worklist.push_back(derived);
    }
  return false;
}

/// The byte offset a `kgen.struct.gep` chain reaches from the start of its
/// container. A compact gep walks several levels, so each level contributes
/// its own field offset. Declines a chain whose levels or indices the layout
/// does not establish.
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

/// The half-open byte range `[begin, end)` of the allocation that one copy
/// addresses.
struct CopySlice {
  POP::MemcpyOp copy;
  /// Which end of the copy addresses this allocation.
  bool allocIsDest = false;
  int64_t begin = 0;
  int64_t end = 0;
};

/// Every `pop.memcpy` reachable from `base`, as a half-open byte range into
/// it, or nullopt when a copy's extent cannot be established.
///
/// Pointer arithmetic is followed so a copy behind a GEP is seen at the offset
/// it really addresses, rather than being missed because the GEP itself is a
/// user the allow-list accepts.
static std::optional<SmallVector<CopySlice>>
collectCopySlices(Value base, TargetInfoAttr target, LayoutCache &layout) {
  SmallVector<CopySlice> slices;
  SmallVector<std::pair<Value, int64_t>> worklist{{base, 0}};
  llvm::SmallPtrSet<Value, 8> seen{base};
  unsigned budget = 4096;

  while (!worklist.empty()) {
    if (budget-- == 0)
      return std::nullopt;
    auto [ptr, offset] = worklist.pop_back_val();
    for (OpOperand &use : ptr.getUses()) {
      Operation *user = use.getOwner();

      if (auto copy = dyn_cast<POP::MemcpyOp>(user)) {
        std::optional<int64_t> length = matchConstantIndex(copy.getLen());
        if (!length || *length < 0)
          return std::nullopt;
        // A copy may be reached through either operand. Operand zero is the
        // destination.
        slices.push_back(
            {copy, use.getOperandNumber() == 0, offset, offset + *length});
        continue;
      }

      if (isa<HLCF::YieldOp>(user)) {
        // The regions of one operation need not forward the same address, so
        // a copy behind a region result has no single offset into this
        // allocation. A result no copy is reached through asks nothing of
        // this walk, and the allow-list judges it on its own terms.
        Value result = derivedPointer(use);
        if (result && hasCopyUser(result))
          return std::nullopt;
        continue;
      }
      // Not a pointer this walk follows. Whether the allocation survives it
      // is the allow-list's question, not this one's.
      if (!isa<StructGEPOp, POP::ArrayGEPOp, POP::OffsetOp, PointerBitcastOp,
               POP::UnionBitcastOp>(user))
        continue;

      int64_t derivedOffset = offset;
      if (auto gep = dyn_cast<StructGEPOp>(user)) {
        std::optional<int64_t> fieldOffset =
            structGEPByteOffset(gep, target, layout);
        if (!fieldOffset)
          return std::nullopt;
        derivedOffset += *fieldOffset;
      } else if (auto gep = dyn_cast<POP::ArrayGEPOp>(user)) {
        std::optional<int64_t> index = matchConstantIndex(gep.getIndex());
        auto arrayTy = dyn_cast<POP::ArrayType>(
            cast<PointerType>(gep.getArray().getType()).getElementType());
        if (!index || !arrayTy)
          return std::nullopt;
        std::optional<int64_t> stride =
            layout.getTypeAllocSize(target, arrayTy.getElementType());
        if (!stride)
          return std::nullopt;
        derivedOffset += *index * *stride;
      } else if (auto offsetOp = dyn_cast<POP::OffsetOp>(user)) {
        std::optional<int64_t> index = matchConstantIndex(offsetOp.getIndex());
        auto ptrTy = dyn_cast<PointerType>(offsetOp.getPtr().getType());
        if (!index || !ptrTy)
          return std::nullopt;
        std::optional<int64_t> stride =
            layout.getTypeAllocSize(target, ptrTy.getElementType());
        if (!stride)
          return std::nullopt;
        derivedOffset += *index * *stride;
      }

      Value derived = user->getResult(0);
      if (seen.insert(derived).second)
        worklist.emplace_back(derived, derivedOffset);
    }
  }
  return slices;
}

/// The half-open byte range `[begin, end)` of the allocation that one access
/// covers. The access reaches the allocation through an address computed in
/// bytes.
struct AccessSlice {
  OpOperand *use;
  int64_t begin;
  int64_t end;
};

/// The bytes the access in `use` covers, or nullopt when it states no size
/// this pass can read. A pointer held as the value of a store is not an
/// address, so it has no size here.
static std::optional<int64_t>
accessByteSize(OpOperand &use, TargetInfoAttr target, LayoutCache &layout) {
  Operation *user = use.getOwner();
  if (auto load = dyn_cast<POP::LoadOp>(user))
    return layout.getTypeStoreSize(target, load.getResult().getType());
  if (auto store = dyn_cast<POP::StoreOp>(user)) {
    if (store.getArg() == use.get())
      return std::nullopt;
    return layout.getTypeStoreSize(target, store.getArg().getType());
  }
  if (auto copy = dyn_cast<POP::MemcpyOp>(user)) {
    std::optional<int64_t> length = matchConstantIndex(copy.getLen());
    if (!length || *length < 0)
      return std::nullopt;
    return *length;
  }
  return std::nullopt;
}

/// Every access `base` reaches once `pop.offset` or a bitcast has computed its
/// address in bytes, as a byte range into `base`. `chain` takes the pointer
/// operations the walk followed, each one after the operation that defines
/// its operand.
///
/// A chain of typed GEPs already selects the element it addresses, so an
/// access below one is left out and nothing about it changes.
///
/// Returns nullopt when a byte-addressed chain reaches a hop or an access this
/// cannot measure, so the caller resolves nothing rather than part of a chain.
static std::optional<SmallVector<AccessSlice>>
collectAccessSlices(Value base, TargetInfoAttr target,
                    SmallVectorImpl<Operation *> &chain, LayoutCache &layout) {
  SmallVector<AccessSlice> accesses;
  SmallVector<std::tuple<Value, int64_t, bool>> worklist;
  worklist.emplace_back(base, 0, false);
  // Two paths may reach one pointer. They have to agree, or the offset the
  // accesses below it are rewritten against is not the offset they address.
  llvm::SmallDenseMap<Value, std::pair<int64_t, bool>> seen;
  seen.try_emplace(base, 0, false);
  unsigned budget = 4096;

  while (!worklist.empty()) {
    if (budget-- == 0)
      return std::nullopt;
    auto [ptr, offset, inBytes] = worklist.pop_back_val();
    for (OpOperand &use : ptr.getUses()) {
      Operation *user = use.getOwner();

      if (isa<POP::LoadOp, POP::StoreOp, POP::MemcpyOp>(user)) {
        if (!inBytes)
          continue;
        std::optional<int64_t> size = accessByteSize(use, target, layout);
        if (!size)
          return std::nullopt;
        accesses.push_back({&use, offset, offset + *size});
        continue;
      }

      int64_t derivedOffset = offset;
      bool derivedInBytes = inBytes;
      std::optional<int64_t> step;
      if (auto gep = dyn_cast<StructGEPOp>(user)) {
        step = structGEPByteOffset(gep, target, layout);
      } else if (auto gep = dyn_cast<POP::ArrayGEPOp>(user)) {
        std::optional<int64_t> index = matchConstantIndex(gep.getIndex());
        auto arrayTy = dyn_cast<POP::ArrayType>(
            cast<PointerType>(gep.getArray().getType()).getElementType());
        if (index && arrayTy)
          if (std::optional<int64_t> stride =
                  layout.getTypeAllocSize(target, arrayTy.getElementType()))
            step = *index * *stride;
      } else if (auto offsetOp = dyn_cast<POP::OffsetOp>(user)) {
        std::optional<int64_t> index = matchConstantIndex(offsetOp.getIndex());
        auto ptrTy = dyn_cast<PointerType>(offsetOp.getPtr().getType());
        if (index && ptrTy)
          if (std::optional<int64_t> stride =
                  layout.getTypeAllocSize(target, ptrTy.getElementType()))
            step = *index * *stride;
        derivedInBytes = true;
      } else if (auto cast = dyn_cast<PointerBitcastOp>(user)) {
        // A bitcast retypes the address, so below one it no longer selects
        // an element by its type either. `pop.offset` is not the only way to
        // reach an element without selecting it.
        //
        // A cast that leaves the address space reaches memory the element's
        // own allocation does not hold, so the walk stops rather than resolve
        // an access to it.
        auto from = dyn_cast<PointerType>(cast.getInput().getType());
        auto to = dyn_cast<PointerType>(cast.getType());
        if (from && to && from.getAddressSpace() == to.getAddressSpace()) {
          step = 0;
          derivedInBytes = true;
        }
      } else if (isa<POP::UnionBitcastOp>(user)) {
        step = 0;
      }

      if (!step) {
        // The address carries on into something this walk cannot measure. It
        // selects no element, so an access below it resolves to none.
        if (inBytes || derivedInBytes)
          return std::nullopt;
        continue;
      }
      derivedOffset += *step;

      Value derived = user->getResult(0);
      auto [entry, inserted] =
          seen.try_emplace(derived, derivedOffset, derivedInBytes);
      if (!inserted) {
        if (entry->second != std::make_pair(derivedOffset, derivedInBytes))
          return std::nullopt;
        continue;
      }
      chain.push_back(user);
      worklist.emplace_back(derived, derivedOffset, derivedInBytes);
    }
  }
  return accesses;
}

/// Resolve to one element every access that reaches `alloc` through an address
/// computed in bytes. `elementOffsets` holds the byte offset of each element
/// of `elementTypes`, with the size of the allocation appended.
///
/// LLVM's SROA classifies a use by the offset it accumulates, not by the
/// operations that build the address. This does the same for an access whose
/// address the allow-list declines. It changes no IR, so an allocation that
/// stays whole keeps the addressing it has.
///
/// Every access has to start an element and cover it whole, through a pointer
/// that the allocation of the element can be rebound to. The result is empty
/// otherwise, and the allow-list then declines the addressing.
static ElementSlices resolveElementSlices(StackAllocationOp alloc,
                                          TargetInfoAttr target,
                                          ArrayRef<Type> elementTypes,
                                          ArrayRef<int64_t> elementOffsets,
                                          LayoutCache &layout) {
  if (elementOffsets.size() != elementTypes.size() + 1)
    return {};

  SmallVector<Operation *> chain;
  std::optional<SmallVector<AccessSlice>> accesses =
      collectAccessSlices(alloc.getResult(), target, chain, layout);
  if (!accesses || accesses->empty())
    return {};

  auto space = cast<PointerType>(alloc.getResult().getType()).getAddressSpace();
  ElementSlices slices;
  llvm::SmallPtrSet<OpOperand *, 8> resolved;
  for (const AccessSlice &access : *accesses) {
    std::optional<unsigned> index;
    for (auto [candidate, type] : llvm::enumerate(elementTypes)) {
      if (elementOffsets[candidate] != access.begin)
        continue;
      // An element whose size the layout does not establish matches no
      // access.
      std::optional<int64_t> size = layout.getTypeStoreSize(target, type);
      if (!size || *size <= 0 || access.begin + *size != access.end)
        continue;
      if (canRebindPointer(PointerType::get(type, space),
                           access.use->get().getType(), target, layout))
        index = candidate;
      break;
    }
    if (!index)
      return {};
    slices.accesses.emplace_back(access.use, *index);
    resolved.insert(access.use);
  }

  // A user is discovered after the operation that defines its operand, so the
  // reverse order settles each user first.
  for (Operation *op : llvm::reverse(chain)) {
    bool onlyResolvedUses = llvm::all_of(op->getUses(), [&](OpOperand &use) {
      return resolved.contains(&use) ||
             slices.addressingSet.contains(use.getOwner());
    });
    if (onlyResolvedUses)
      slices.addressingSet.insert(op);
  }
  for (Operation *op : chain)
    if (slices.addressingSet.contains(op))
      slices.addressing.push_back(op);
  return slices;
}

/// What the decomposition does with the copies that reach one allocation.
struct CopyPlan {
  /// A copy inside one element whose alloc-side operand is the allocation
  /// itself, with that element. No element access stands between the two for
  /// decomposition to rewrite, so the copy moves onto the element.
  SmallVector<std::pair<CopySlice, unsigned>> toRebind;

  /// A copy that covers the elements `[first, last)` whole, with that range.
  SmallVector<std::pair<CopySlice, std::pair<unsigned, unsigned>>> toSplit;
};

/// Decide what happens to every copy in `slices` under a decomposition whose
/// elements start at `elementStarts`, with the allocation's own size
/// appended, and hold `elementSizes` bytes of their own. It changes no IR.
/// Returns nullopt when some copy cannot stay inside one element or be split
/// at element boundaries, which is when the allocation has to stay whole.
static std::optional<CopyPlan> planCopies(ArrayRef<CopySlice> slices,
                                          Value allocPtr,
                                          ArrayRef<int64_t> elementStarts,
                                          ArrayRef<int64_t> elementSizes) {
  ArrayRef<int64_t> elementOffsets = elementStarts.drop_back();

  // The element a byte offset starts, or none when it starts part way in.
  auto elementAt = [&](int64_t offset) -> std::optional<unsigned> {
    for (auto [index, begin] : llvm::enumerate(elementOffsets))
      if (begin == offset)
        return index;
    return std::nullopt;
  };

  // A copy may only be split across an element that fills its whole slot: the
  // bytes in the gap after a shorter one have nowhere to go once the slot
  // becomes a scalar allocation of the element's own size.
  auto fillsSlot = [&](unsigned index) {
    return elementSizes[index] > 0 &&
           elementSizes[index] ==
               elementStarts[index + 1] - elementStarts[index];
  };

  CopyPlan plan;
  llvm::SmallPtrSet<Operation *, 8> seenCopies;
  for (const CopySlice &slice : slices) {
    // Both ends in this allocation: the two ranges move together under
    // decomposition and `pop.memcpy` may not overlap anyway.
    if (!seenCopies.insert(slice.copy).second)
      return std::nullopt;

    // Splitting one volatile copy into several changes the number and width
    // of the volatile accesses, which the attribute exists to pin down. A
    // parametric attribute may still resolve to volatile, and a missing one
    // says nothing.
    if (POP::isVolatileAccess(slice.copy))
      return std::nullopt;

    std::optional<unsigned> inside;
    for (auto [index, begin, size] :
         llvm::enumerate(elementOffsets, elementSizes))
      if (size > 0 && slice.begin >= begin && slice.end <= begin + size) {
        inside = index;
        break;
      }
    if (inside) {
      // `pop.memcpy` has no case in any `replaceUserImpl`, so `replaceUser`
      // erases it. An element access gets rewritten and the copy follows it;
      // the allocation's own result does not, and the copy would go with no
      // replacement. The allocation starts its first element, so the copy
      // sits at offset zero of the element it lands on.
      POP::MemcpyOp copy = slice.copy;
      Value allocSide = slice.allocIsDest ? copy.getDst() : copy.getSrc();
      if (allocSide == allocPtr)
        plan.toRebind.push_back({slice, *inside});
      continue;
    }

    std::optional<unsigned> first = elementAt(slice.begin);
    std::optional<unsigned> afterLast = elementAt(slice.end);
    if (!first)
      return std::nullopt;
    unsigned last = afterLast ? *afterLast : elementOffsets.size();
    if (last <= *first ||
        elementOffsets[last - 1] + elementSizes[last - 1] != slice.end)
      return std::nullopt;
    // Only the elements this copy is split across are asked to.
    for (unsigned index = *first; index < last; ++index)
      if (!fillsSlot(index))
        return std::nullopt;
    plan.toSplit.emplace_back(slice, std::make_pair(*first, last));
  }
  return plan;
}

/// Move the alloc-side operand of the copy in `slice` onto element `index`.
static void rebindCopy(
    OpBuilder &builder, const CopySlice &slice, unsigned index, Value allocPtr,
    llvm::function_ref<Value(OpBuilder &, Location, unsigned)> elementPointer) {
  POP::MemcpyOp copy = slice.copy;
  Location loc = copy.getLoc();
  builder.setInsertionPoint(copy);
  Type allocPtrTy = allocPtr.getType();
  Value rebound = elementPointer(builder, loc, index);
  if (rebound.getType() != allocPtrTy)
    rebound = PointerBitcastOp::create(builder, loc, allocPtrTy, rebound);
  copy.setOperand(slice.allocIsDest ? 0 : 1, rebound);
}

/// Replace the copy in `slice` with one copy per element of `[first, last)`.
static void splitCopy(
    OpBuilder &builder, const CopySlice &slice, unsigned first, unsigned last,
    ArrayRef<int64_t> elementOffsets, ArrayRef<int64_t> elementSizes,
    llvm::function_ref<Value(OpBuilder &, Location, unsigned)> elementPointer) {
  auto indexType = SIMDType::getScalarIndexType(builder.getContext());
  POP::MemcpyOp copy = slice.copy;
  Location loc = copy.getLoc();
  builder.setInsertionPoint(copy);
  Value other = slice.allocIsDest ? copy.getSrc() : copy.getDst();
  // The other operand keeps its own address space. Only the pointee changes.
  auto otherSpace = cast<PointerType>(other.getType()).getAddressSpace();
  auto byteType = PointerType::get(builder.getI8Type(), otherSpace);
  Value otherBytes = PointerBitcastOp::create(builder, loc, byteType, other);

  for (unsigned index = first; index < last; ++index) {
    Value element = elementPointer(builder, loc, index);
    // The other operand advances by the same distance into the copy.
    Value advanced = otherBytes;
    if (int64_t delta = elementOffsets[index] - slice.begin)
      advanced = POP::OffsetOp::create(
          builder, loc, otherBytes,
          ParamConstantOp::create(
              builder, loc,
              SIMDAttr::get(static_cast<uint64_t>(delta), indexType)));
    auto elementPointee = cast<PointerType>(element.getType()).getElementType();
    Value otherElement = PointerBitcastOp::create(
        builder, loc, PointerType::get(elementPointee, otherSpace), advanced);
    Value length = ParamConstantOp::create(
        builder, loc,
        SIMDAttr::get(static_cast<uint64_t>(elementSizes[index]), indexType));
    POP::MemcpyOp::create(builder, loc,
                          slice.allocIsDest ? element : otherElement,
                          slice.allocIsDest ? otherElement : element, length,
                          copy.getIsVolatile());
  }
  copy.erase();
}

/// Rewrite every copy reaching `allocPtr` so that each one stays inside a
/// single element of a decomposition whose elements start at `elementStarts`,
/// with the allocation's own size appended, and hold `elementSizes` bytes of
/// their own. Returns false when some copy cannot be expressed that way, which
/// is when the allocation has to stay whole.
///
/// `elementPointer` builds a pointer to one element of the allocation, which
/// each replacer does with its own kind of GEP.
static bool prepareCopiesForElements(
    OpBuilder &builder, Value allocPtr, TargetInfoAttr target,
    ArrayRef<int64_t> elementStarts, ArrayRef<int64_t> elementSizes,
    llvm::function_ref<Value(OpBuilder &, Location, unsigned)> elementPointer,
    LayoutCache &layout) {
  std::optional<SmallVector<CopySlice>> slices =
      collectCopySlices(allocPtr, target, layout);
  if (!slices)
    return false;

  // The plan is complete before any rewrite, so a copy that cannot be placed
  // does not leave the allocation half rewritten.
  std::optional<CopyPlan> plan =
      planCopies(*slices, allocPtr, elementStarts, elementSizes);
  if (!plan)
    return false;

  for (auto &[slice, index] : plan->toRebind)
    rebindCopy(builder, slice, index, allocPtr, elementPointer);
  for (auto &[slice, range] : plan->toSplit)
    splitCopy(builder, slice, range.first, range.second,
              elementStarts.drop_back(), elementSizes, elementPointer);
  return true;
}

/// Prepare every copy reaching `alloc` for a decomposition into
/// `elementTypes`, splitting the ones that cross an element boundary.
///
/// `elementOffsets` holds each element's byte offset with the allocation's own
/// size appended, so `elementOffsets[i + 1] - elementOffsets[i]` is element
/// `i`'s stride.
static bool prepareCopiesForDecomposition(
    OpBuilder &builder, StackAllocationOp alloc, TargetInfoAttr target,
    ArrayRef<Type> elementTypes, ArrayRef<int64_t> elementOffsets,
    llvm::function_ref<Value(OpBuilder &, Location, unsigned)> elementPointer,
    LayoutCache &layout) {
  if (elementOffsets.size() != elementTypes.size() + 1)
    return false;

  // A zero stands for an element whose size cannot be established, which only
  // matters to a copy that reaches it.
  SmallVector<int64_t> sizes;
  for (Type elem : elementTypes) {
    std::optional<int64_t> size = layout.getTypeStoreSize(target, elem);
    sizes.push_back(size.value_or(0) > 0 ? *size : 0);
  }

  return prepareCopiesForElements(builder, alloc.getResult(), target,
                                  elementOffsets, sizes, elementPointer,
                                  layout);
}

/// Group the elements into partitions, each of which becomes one allocation.
/// An addressed element is a partition of its own. A copy moves bytes and
/// splits at any boundary, so with `hasCopy` a run of elements that no access
/// addresses stays one partition. Without a copy each element stands alone,
/// because a run would hold elements in memory that each would otherwise get
/// an allocation of its own.
///
/// `partStart` takes the first element of each partition, with the element
/// count appended. `partOf` takes the partition of each element.
static void buildPartitions(ArrayRef<bool> addressed, bool hasCopy,
                            SmallVectorImpl<unsigned> &partStart,
                            SmallVectorImpl<unsigned> &partOf) {
  partStart.clear();
  partOf.assign(addressed.size(), 0);
  for (unsigned i = 0, e = addressed.size(); i < e; ++i) {
    if (i == 0 || !hasCopy || addressed[i] || addressed[i - 1])
      partStart.push_back(i);
    partOf[i] = partStart.size() - 1;
  }
  partStart.push_back(addressed.size());
}

/// The extra helper class for structures.
struct ReplaceStructs : public Replacer<ReplaceStructs, StructType> {
  using ContainerType = StructType;

  SROALeafReplacer &leafReplacer;

  ReplaceStructs(OpBuilder &builder, StackAllocationOp alloc,
                 ContainerType container, uint32_t maxNumElements,
                 SROALeafReplacer &leafReplacer,
                 SmallVector<Value> &valueMemCache, LayoutCache &layout)
      : Replacer(builder, alloc, container, maxNumElements, valueMemCache,
                 layout),
        leafReplacer(leafReplacer) {}

  /// Returns the alignment of each field allocation, or `std::nullopt` if it
  /// is not known yet. The struct has the alignment of its allocation and of
  /// its `@align` decorator. As in LLVM's SROA, each field keeps the part of
  /// that alignment that its offset preserves. A null entry gives the field the
  /// alignment of its type.
  std::optional<SmallVector<TypedAttr>> getFieldAlignments() {
    auto minAlign = dyn_cast<IntegerAttr>(containerTy.getMinAlignment());
    if (!minAlign)
      return std::nullopt;
    size_t numElements = containerTy.getElementTypes()->size();

    // `canRun` declined a parametric alignment, so the allocation states a
    // number here or states nothing.
    auto allocAlignInt =
        dyn_cast_if_present<IntegerAttr>(alloc.getAlignmentAttr());

    int64_t structAlign = minAlign.getInt();
    if (allocAlignInt)
      structAlign = std::max(structAlign, allocAlignInt.getInt());
    // The allocation is lowered to at least its type's ABI alignment, which a
    // struct carrying no `align` decorator states nowhere else, and an access
    // to a field can have been written against it.
    if (std::optional<int64_t> abi = abiAlignOf(
            lookupTargetInfo(alloc),
            cast<PointerType>(alloc.getResult().getType()).getElementType(),
            layout))
      structAlign = std::max(structAlign, *abi);

    SmallVector<TypedAttr> alignments(numElements);
    if (structAlign == 1)
      return alignments;

    // Without the field offsets, every field keeps the full alignment.
    std::optional<SmallVector<int64_t>> offsets;
    if (TargetInfoAttr target = lookupTargetInfo(alloc))
      offsets = layout.getAggregateElementOffsets(target, containerTy);
    for (size_t i = 0; i < numElements; ++i) {
      int64_t align =
          offsets ? llvm::MinAlign(structAlign, (*offsets)[i]) : structAlign;
      if (align > 1)
        alignments[i] = builder.getIndexAttr(align);
    }
    return alignments;
  }

  bool canRun() {
    if (!canEstablishAlignment(alloc))
      return false;

    if (!getFieldAlignments())
      return false;

    for (Operation *user : alloc->getUsers()) {
      if (slices.isAddressing(user))
        continue;

      if (POP::isVolatileAccess(user))
        return false;

      // If the user is something which actually expects the full structure like
      // a call then we cannot perform the optimization.
      if (!isa<StructGEPOp, POP::StoreOp, POP::LoadOp, POP::MemcpyOp,
               DebugInfo::ValueOp, StackAllocLifetimeStartOp,
               StackAllocLifetimeEndOp>(user))
        return false;

      // If the user is an unresolved index struct gep, we cannot yet perform
      // the optimization.
      if (auto gep = dyn_cast<StructGEPOp>(user)) {
        if (!llvm::all_of(gep.getIndices(), isConstantIndex))
          return false;

        if (!areAllDerivedUsersSafeToPromote(gep, layout, slices))
          return false;
      }

      if (auto store = dyn_cast<POP::StoreOp>(user)) {
        // If the user is the argument of the store, then we cannot elide.
        if (store.getArg() == alloc)
          return false;
        // `replaceAllUsesWith` does not type-check, so a store operand can
        // disagree with the pointer's element type; a non-struct value has no
        // fields to extract.
        if (store.getPtr() == alloc && store.getArg().getType() != containerTy)
          return false;
      }
    }
    return true;
  }

  /// The first field of each partition, with the field count appended, so
  /// partition `p` holds the fields `[partStart[p], partStart[p + 1])`.
  SmallVector<unsigned> partStart;

  /// The partition each field belongs to.
  SmallVector<unsigned> partOf;

  /// The type the allocation of each partition holds.
  SmallVector<Type> partTypes;

  unsigned numPartitions() const { return partStart.size() - 1; }

  unsigned partSize(unsigned p) const {
    return partStart[p + 1] - partStart[p];
  }

  /// The struct the fields `[first, last)` make, or none when that struct
  /// does not occupy the same bytes those fields occupy in the parent.
  std::optional<Type> subStructType(ArrayRef<Type> fields,
                                    ArrayRef<int64_t> offsets,
                                    TargetInfoAttr target, unsigned first,
                                    unsigned last) {
    ArrayRef<Type> run = fields.slice(first, last - first);
    auto sub = StructType::get(builder.getContext(), run,
                               containerTy.getIsMemoryOnly(), TypedAttr{});
    // A struct reduces each element to its layout half, so the one built
    // here holds the fields it was given only when the parent is a layout.
    std::optional<SmallVector<Type>> subFields = sub.getElementTypes();
    if (!subFields || ArrayRef<Type>(*subFields) != run)
      return std::nullopt;
    std::optional<SmallVector<int64_t>> subOffsets =
        layout.getAggregateElementOffsets(target, sub);
    if (!subOffsets)
      return std::nullopt;
    for (unsigned j = 0, e = last - first; j != e; ++j)
      if ((*subOffsets)[j] != offsets[first + j] - offsets[first])
        return std::nullopt;
    std::optional<int64_t> size = layout.getTypeStoreSize(target, sub);
    if (!size || *size != offsets[last] - offsets[first])
      return std::nullopt;
    return Type(sub);
  }

  /// Group the fields into the allocations the decomposition creates. An
  /// access that addresses one field pins a boundary on each side of it. A
  /// copy moves bytes and splits at any boundary, so it pins none, and a run
  /// of fields that no access addresses stays one allocation that takes one
  /// copy instead of one copy per field.
  ///
  /// Returns false when the whole struct stays one partition, which is the
  /// allocation it already has.
  bool computePartitions() {
    std::optional<SmallVector<Type>> fields = containerTy.getElementTypes();
    if (!fields)
      return false;
    unsigned numFields = fields->size();

    SmallVector<bool> addressed(numFields, false);
    for (Operation *user : alloc->getUsers()) {
      auto gep = dyn_cast<StructGEPOp>(user);
      if (!gep || slices.isAddressing(user))
        continue;
      auto index = dyn_cast<IntegerAttr>(gep.getIndices().getValue().front());
      if (!index || index.getInt() < 0 || index.getInt() >= numFields)
        return false;
      addressed[index.getInt()] = true;
    }
    for (auto [use, index] : slices.accesses)
      addressed[index] = true;

    // A run of fields shares one allocation so that one copy over them stays
    // one copy. With no copy, the run holds fields in memory that each would
    // otherwise get an allocation of its own.
    bool hasCopy = hasCopyUser(alloc.getResult());

    // Without a layout no copy is split anyway, so each field stands alone,
    // and nothing has to establish what bytes a run of them occupies.
    TargetInfoAttr target = layoutFor(alloc);
    std::optional<SmallVector<int64_t>> offsets;
    if (target)
      offsets = layout.getAggregateElementOffsets(target, containerTy);

    partStart.clear();
    partTypes.clear();
    partOf.assign(numFields, 0);
    for (unsigned first = 0; first < numFields;) {
      unsigned last = first + 1;
      if (hasCopy && offsets && !addressed[first])
        while (last < numFields && !addressed[last])
          ++last;

      std::optional<Type> type;
      if (last - first > 1)
        type = subStructType(*fields, *offsets, target, first, last);
      if (!type) {
        last = first + 1;
        type = (*fields)[first];
      }

      partStart.push_back(first);
      partTypes.push_back(*type);
      for (unsigned i = first; i < last; ++i)
        partOf[i] = partStart.size() - 1;
      first = last;
    }
    partStart.push_back(numFields);
    // A struct with no field owns no bytes and keeps no partition. The
    // decomposition still runs, which erases the allocation and its accesses.
    return numPartitions() > 1 || numFields <= 1;
  }

  /// A pointer to the first field of partition `p`, typed as the allocation
  /// that partition gets.
  Value partPointer(OpBuilder &b, Location loc, unsigned p,
                    ArrayRef<Type> fields) {
    auto space =
        cast<PointerType>(alloc.getResult().getType()).getAddressSpace();
    unsigned first = partStart[p];
    Value ptr =
        StructGEPOp::create(b, loc, PointerType::get(fields[first], space),
                            alloc.getResult(), b.getIndexAttr(first));
    if (partSize(p) == 1)
      return ptr;
    return PointerBitcastOp::create(b, loc,
                                    PointerType::get(partTypes[p], space), ptr);
  }

  /// The fields that the byte-addressed accesses cover.
  ElementSlices resolveSlices() {
    TargetInfoAttr target = layoutFor(alloc);
    if (!target)
      return {};
    std::optional<SmallVector<Type>> elementTypes =
        containerTy.getElementTypes();
    std::optional<SmallVector<int64_t>> offsets =
        layout.getAggregateElementOffsets(target, containerTy);
    if (!elementTypes || !offsets)
      return {};
    return resolveElementSlices(alloc, target, *elementTypes, *offsets, layout);
  }

  /// The allocation that replaces field `index`. An access addresses the
  /// field, so the field is a partition of its own.
  Value elementAllocation(unsigned index) { return newAllocas[partOf[index]]; }

  bool prepareCopies() {
    // Most allocations are reached by no copy at all and have nothing to
    // prepare. Establishing byte ranges costs more than this test.
    if (!hasCopyUser(alloc.getResult()))
      return true;
    TargetInfoAttr target = layoutFor(alloc);
    if (!target)
      return false;
    std::optional<SmallVector<Type>> elementTypes =
        containerTy.getElementTypes();
    std::optional<SmallVector<int64_t>> offsets =
        layout.getAggregateElementOffsets(target, containerTy);
    if (!elementTypes || !offsets)
      return false;
    SmallVector<int64_t> partOffsets;
    for (unsigned p = 0, e = numPartitions(); p < e; ++p)
      partOffsets.push_back((*offsets)[partStart[p]]);
    partOffsets.push_back(offsets->back());
    return prepareCopiesForDecomposition(
        builder, alloc, target, partTypes, partOffsets,
        [&](OpBuilder &b, Location loc, unsigned p) -> Value {
          // The partition pointer stays in the allocation's address space;
          // only `ArrayGEPOp` and `OffsetOp` infer that from the operand.
          return partPointer(b, loc, p, *elementTypes);
        },
        layout);
  }

  // Allocate the memory which should replace the main alloc, one per
  // partition.
  void createScalarAllocs() {
    auto addressSpace =
        cast<PointerType>(alloc.getResult().getType()).getAddressSpace();
    // A partition starts at its first field, and keeps the alignment that
    // field's offset preserves.
    SmallVector<TypedAttr> alignments = *getFieldAlignments();
    newAllocas.reserve(numPartitions());
    for (unsigned p = 0, e = numPartitions(); p < e; ++p) {
      auto asPtr = PointerType::get(partTypes[p], addressSpace);
      Value v = StackAllocationOp::create(builder, alloc.getLoc(), asPtr,
                                          /*count=*/1, alignments[partStart[p]],
                                          alloc.getMarkedLifetimes());
      newAllocas.push_back(v);
    }
  }

  /// Replace some of the struct specific things.
  void replaceUserImpl(Operation *user,
                       SmallVectorImpl<Operation *> &toDelete) {
    if (auto gep = dyn_cast<StructGEPOp>(user)) {
      ArrayRef<Attribute> indices = gep.getIndices().getValue();
      // A GEP of the input addresses its field, so the field is a partition
      // of its own and the allocation holds the field's own type. A GEP that
      // `partPointer` built for a partition of several fields is replaced by
      // the allocation of that partition. Its only user is the bitcast to
      // the type of the partition, which then casts the type to itself.
      unsigned part = partOf[cast<IntegerAttr>(indices.front()).getInt()];
      Value field = newAllocas[part];
      // The leading index picked the field this alloca replaces; the rest still
      // walk into it.
      if (indices.size() > 1) {
        field = StructGEPOp::create(builder, gep.getLoc(), gep.getType(), field,
                                    indices.drop_front());
      }
      gep.replaceAllUsesWith(field);
    } else if (auto load = dyn_cast<POP::LoadOp>(user)) {
      // One load per partition, and one field value per field, using the fact
      // that C++ will make value null by default.
      unsigned numFields = partOf.size();
      SmallVector<Value> loadedParts(newAllocas.size());
      SmallVector<Value> loadedVals(numFields);

      // The value of one field, read out of its partition's own load.
      auto getOrCreateLoad = [&](uint64_t index) {
        if (Value cached = loadedVals[index])
          return cached;
        unsigned part = partOf[index];
        Value loaded = loadedParts[part];
        if (!loaded) {
          loaded =
              POP::LoadOp::create(builder, load.getLoc(), newAllocas[part]);
          loadedParts[part] = loaded;
        }
        Value field = loaded;
        if (partSize(part) != 1)
          field = StructExtractOp::create(
              builder, load.getLoc(), loaded,
              builder.getIndexAttr(index - partStart[part]));
        loadedVals[index] = field;
        return field;
      };

      // Value of a loaded aggregate.
      Value loadedAgg;
      auto getOrCreateAggregateLoad = [&] {
        if (!loadedAgg) {
          for (unsigned i = 0; i != numFields; ++i)
            (void)getOrCreateLoad(i);
          loadedAgg = StructCreateOp::create(builder, load.getLoc(),
                                             load.getType(), loadedVals);
        }
        return loadedAgg;
      };

      // Replace the *user* of each load with the loaded scalar or for GEPs the
      // pointer itself.
      for (OpOperand &loadUser : llvm::make_early_inc_range(load->getUses())) {
        // Peephole `extract[i](load(%alloc))` -> `load(%newAlloc_i)`.
        if (auto extract = dyn_cast<StructExtractOp>(loadUser.getOwner())) {
          ArrayRef<Attribute> indices = extract.getIndices().getValue();
          if (auto indexAttr = dyn_cast<IntegerAttr>(indices.front())) {
            Value newVal = getOrCreateLoad(indexAttr.getInt());
            // The leading index picked the field this alloca replaces; the
            // rest still extract from it.
            if (indices.size() > 1) {
              newVal = StructExtractOp::create(builder, extract.getLoc(),
                                               extract.getType(), newVal,
                                               indices.drop_front());
            }
            extract.replaceAllUsesWith(newVal);
            toDelete.push_back(extract);
            continue;
          }
        } else if (auto value =
                       dyn_cast<DebugInfo::ValueOp>(loadUser.getOwner())) {
          OpBuilder b(value);
          DebugInfo::DILocalVariableAttr valueInfo = value.getValueInfo();
          DebugInfo::DIExprAttr conversionExpr = value.getConversionExprAttr();
          for (unsigned i = 0; i != numFields; ++i) {
            Value load = getOrCreateLoad(i);
            ErrorOr<DebugInfo::DIExprAttr> newConversionExpr =
                leafReplacer.direct.apply(conversionExpr, i);
            if (succeeded(newConversionExpr)) {
              DebugInfo::ValueOp::create(b, value.getLoc(), load, valueInfo,
                                         newConversionExpr.get());
            }
          }
          toDelete.push_back(value);
          continue;
        }
        // Replace any other value user with `create(load(%newAlloc_i), ...)`.
        loadUser.set(getOrCreateAggregateLoad());
      }
    } else if (auto value = dyn_cast<DebugInfo::ValueOp>(user)) {
      OpBuilder b(value);
      DebugInfo::DILocalVariableAttr valueInfo = value.getValueInfo();
      DebugInfo::DIExprAttr conversionExpr = value.getConversionExprAttr();
      for (auto [p, alloc] : llvm::enumerate(newAllocas)) {
        // A partition of several fields holds a struct, which the expression
        // has no field of its own to point at.
        if (partSize(p) != 1)
          continue;
        ErrorOr<DebugInfo::DIExprAttr> newConversionExpr =
            leafReplacer.indirect.apply(conversionExpr, partStart[p]);
        if (failed(newConversionExpr)) {
          // Not enough source information available to track this
          // transformation. Cannot debug this local variable anymore.
          continue;
        }
        DebugInfo::ValueOp::create(b, value.getLoc(), alloc, valueInfo,
                                   newConversionExpr.get());
      }
    }
  }

  /// Create the value one partition's allocation holds, out of the whole
  /// struct value `operand`.
  Value createExtract(Location loc, Value operand, int64_t p) {
    unsigned first = partStart[p];
    if (partSize(p) == 1)
      return StructExtractOp::create(builder, loc, operand,
                                     builder.getIndexAttr(first));
    SmallVector<Value> fields;
    for (unsigned i = first, e = partStart[p + 1]; i != e; ++i)
      fields.push_back(StructExtractOp::create(builder, loc, operand,
                                               builder.getIndexAttr(i)));
    return StructCreateOp::create(builder, loc, partTypes[p], fields);
  }
};

/// The extra helper class for arrays.
struct ReplaceArray : public Replacer<ReplaceArray, POP::ArrayType> {
  using ContainerType = POP::ArrayType;

  SROALeafReplacer &leafReplacer;

  ReplaceArray(OpBuilder &builder, StackAllocationOp alloc,
               ContainerType container, uint32_t maxNumElements,
               SROALeafReplacer &leafReplacer,
               SmallVector<Value> &valueMemCache, LayoutCache &layout)
      : Replacer(builder, alloc, container, maxNumElements, valueMemCache,
                 layout),
        leafReplacer(leafReplacer) {}

  bool canRun() {
    if (!canEstablishAlignment(alloc))
      return false;

    // If we don't know the size of the array there's nothing to do.
    if (!containerTy.getResolvedSize())
      return false;

    // Don't decompose big arrays.
    if (containerTy.getResolvedSize() > maxNumElements)
      return false;

    for (Operation *user : alloc->getUsers()) {
      if (slices.isAddressing(user))
        continue;

      if (POP::isVolatileAccess(user))
        return false;

      // If the user is something which actually expects the full structure like
      // a call then we cannot perform the optimization.
      if (!isa<POP::ArrayGEPOp, POP::StoreOp, POP::LoadOp, POP::MemcpyOp,
               DebugInfo::ValueOp, StackAllocLifetimeStartOp,
               StackAllocLifetimeEndOp>(user))
        return false;

      if (auto store = dyn_cast<POP::StoreOp>(user)) {
        // If the user is the argument of the store, then we cannot elide.
        if (store.getArg() == alloc)
          return false;
        // `replaceAllUsesWith` does not type-check, so a store operand can
        // disagree with the pointer's element type; a non-array value has no
        // elements to extract.
        if (store.getPtr() == alloc && store.getArg().getType() != containerTy)
          return false;
      }

      // We only support array GEPs of constant array indexing.
      if (auto gep = dyn_cast<POP::ArrayGEPOp>(user)) {
        std::optional<int64_t> index = matchConstantIndex(gep.getIndex());
        if (!index || *index < 0)
          return false;

        // Oddly this comes up. Guard against out of range accesses.
        if (*index >= *containerTy.getResolvedSize())
          return false;

        if (!areAllDerivedUsersSafeToPromote(gep, layout, slices))
          return false;
      }
    }

    return true;
  }

  /// The first element of each partition, with the element count appended, so
  /// partition `p` holds the elements `[partStart[p], partStart[p + 1])`.
  SmallVector<unsigned> partStart;

  /// The partition each element belongs to.
  SmallVector<unsigned> partOf;

  unsigned numPartitions() const { return partStart.size() - 1; }

  unsigned partSize(unsigned p) const {
    return partStart[p + 1] - partStart[p];
  }

  /// The type the allocation of partition `p` holds.
  Type partType(unsigned p) {
    Type elem = containerTy.getElementType();
    if (partSize(p) == 1)
      return elem;
    return POP::ArrayType::get(partSize(p), elem);
  }

  /// A pointer to the first element of partition `p`, typed as the allocation
  /// that partition gets.
  Value partPointer(OpBuilder &b, Location loc, unsigned p) {
    auto indexType = SIMDType::getScalarIndexType(b.getContext());
    Value at = ParamConstantOp::create(
        b, loc, SIMDAttr::get(static_cast<uint64_t>(partStart[p]), indexType));
    Value ptr = ArrayGEPOp::create(b, loc, alloc.getResult(), at);
    if (partSize(p) == 1)
      return ptr;
    auto space = cast<PointerType>(ptr.getType()).getAddressSpace();
    return PointerBitcastOp::create(b, loc,
                                    PointerType::get(partType(p), space), ptr);
  }

  /// Group the elements into the allocations the decomposition creates. An
  /// access that addresses one element pins a boundary on each side of it. A
  /// copy moves bytes and splits at any boundary, so it pins none, and a run
  /// of elements that no access addresses stays one allocation that takes one
  /// copy instead of one copy per element.
  ///
  /// Returns false when the whole array stays one partition, which is the
  /// allocation it already has.
  bool computePartitions() {
    int64_t numElems = *containerTy.getResolvedSize();
    if (numElems < 0)
      return false;

    SmallVector<bool> addressed(numElems, false);
    for (Operation *user : alloc->getUsers()) {
      auto gep = dyn_cast<POP::ArrayGEPOp>(user);
      if (!gep || slices.isAddressing(user))
        continue;
      std::optional<int64_t> index = matchConstantIndex(gep.getIndex());
      if (!index)
        return false;
      addressed[*index] = true;
    }
    for (auto [use, index] : slices.accesses)
      addressed[index] = true;

    buildPartitions(addressed, hasCopyUser(alloc.getResult()), partStart,
                    partOf);
    // An array of no element owns no bytes and keeps no partition. The
    // decomposition still runs, which erases the allocation and its accesses.
    return numPartitions() > 1 || numElems <= 1;
  }

  /// The elements that the byte-addressed accesses cover.
  ElementSlices resolveSlices() {
    TargetInfoAttr target = layoutFor(alloc);
    std::optional<int64_t> count = containerTy.getResolvedSize();
    // `canRun` declines a longer array, so its accesses need no element.
    if (!target || !count || *count < 0 || *count > maxNumElements)
      return {};
    std::optional<SmallVector<int64_t>> offsets =
        layout.getAggregateElementOffsets(target, containerTy);
    if (!offsets)
      return {};
    SmallVector<Type> elementTypes(*count, containerTy.getElementType());
    return resolveElementSlices(alloc, target, elementTypes, *offsets, layout);
  }

  /// The allocation that replaces element `index`. An access addresses the
  /// element, so the element is a partition of its own.
  Value elementAllocation(unsigned index) { return newAllocas[partOf[index]]; }

  bool prepareCopies() {
    if (!hasCopyUser(alloc.getResult()))
      return true;
    TargetInfoAttr target = layoutFor(alloc);
    if (!target)
      return false;
    std::optional<SmallVector<int64_t>> offsets =
        layout.getAggregateElementOffsets(target, containerTy);
    if (!offsets)
      return false;
    SmallVector<Type> partTypes;
    SmallVector<int64_t> partOffsets;
    for (unsigned p = 0, e = numPartitions(); p < e; ++p) {
      partTypes.push_back(partType(p));
      partOffsets.push_back((*offsets)[partStart[p]]);
    }
    partOffsets.push_back(offsets->back());
    return prepareCopiesForDecomposition(
        builder, alloc, target, partTypes, partOffsets,
        [&](OpBuilder &b, Location loc, unsigned p) -> Value {
          return partPointer(b, loc, p);
        },
        layout);
  }

  /// Allocate the stack allocations which replace the single array
  /// allocation, one per partition.
  void createScalarAllocs() {
    unsigned numParts = numPartitions();
    newAllocas.reserve(numParts);

    auto space =
        cast<PointerType>(alloc.getResult().getType()).getAddressSpace();
    std::optional<int64_t> stride;
    if (TargetInfoAttr target = layoutFor(alloc))
      stride = layout.getTypeAllocSize(target, containerTy.getElementType());
    for (unsigned p = 0; p < numParts; ++p) {
      std::optional<int64_t> offset;
      if (stride)
        offset = partStart[p] * *stride;
      Value v = StackAllocationOp::create(
          builder, alloc.getLoc(), PointerType::get(partType(p), space),
          /*count=*/1, elementAlignment(builder, alloc, offset, layout),
          alloc.getMarkedLifetimes());
      newAllocas.push_back(v);
    }
  }

  /// Create the value one partition's allocation holds, out of the whole
  /// array value `operand`.
  Value createExtract(mlir::Location loc, Value operand, int64_t p) {
    unsigned start = partStart[p];
    if (partSize(p) == 1)
      return POP::ArrayGetOp::create(builder, loc, operand,
                                     builder.getIndexAttr(start));
    SmallVector<Value> elements;
    for (unsigned i = start, e = partStart[p + 1]; i < e; ++i)
      elements.push_back(POP::ArrayGetOp::create(builder, loc, operand,
                                                 builder.getIndexAttr(i)));
    return POP::ArrayCreateOp::create(builder, loc, partType(p), elements);
  }

  /// Handle the array specific ops.
  void replaceUserImpl(Operation *user,
                       SmallVectorImpl<Operation *> &toDelete) {
    if (auto gep = dyn_cast<ArrayGEPOp>(user)) {
      // A GEP of the input addresses an element that is a partition of its
      // own. A GEP that `partPointer` built for a longer partition has the
      // bitcast to the type of the partition as its only user.
      std::optional<int64_t> index = matchConstantIndex(gep.getIndex());
      gep.replaceAllUsesWith(newAllocas[partOf[*index]]);
    } else if (auto load = dyn_cast<POP::LoadOp>(user)) {
      int64_t sizeOfArray = *containerTy.getResolvedSize();

      // One load per partition, and one element value per element, using the
      // fact that C++ will make value null by default.
      SmallVector<Value> loadedParts(newAllocas.size());
      SmallVector<Value> loadedVals(sizeOfArray);

      // The value of one element, read out of its partition's own load.
      auto getOrCreateLoad = [&](uint64_t index) {
        if (Value cached = loadedVals[index])
          return cached;
        unsigned p = partOf[index];
        Value part = loadedParts[p];
        if (!part) {
          part = POP::LoadOp::create(builder, load.getLoc(), newAllocas[p]);
          loadedParts[p] = part;
        }
        Value element = part;
        if (partSize(p) != 1)
          element = POP::ArrayGetOp::create(
              builder, load.getLoc(), part,
              builder.getIndexAttr(index - partStart[p]));
        loadedVals[index] = element;
        return element;
      };

      // Replace the *user* of each load with the loaded scalar or for GEPs the
      // pointer itself. We can't replace all users but we have several which
      // are easy cases to catch and help the compiler without requiring
      // canonicalize & cse to be run again before mem2reg / more sroa.
      for (Operation *loadUser : llvm::make_early_inc_range(load->getUsers())) {
        if (auto get = dyn_cast<POP::ArrayGetOp>(loadUser)) {
          auto attr = dyn_cast<IntegerAttr>(get.getIndex());
          if (!attr || attr.getInt() < 0 || attr.getInt() > sizeOfArray)
            continue;

          Value newVal = getOrCreateLoad(attr.getInt());
          get.replaceAllUsesWith(newVal);
          get->dropAllReferences();
          toDelete.push_back(get);
        } else if (auto gep = dyn_cast<POP::ArrayGEPOp>(loadUser)) {
          std::optional<int64_t> index = matchConstantIndex(gep.getIndex());
          if (!index || *index < 0)
            continue;

          // Oddly this comes up. Guard against out of range accesses.
          if (*index >= sizeOfArray)
            continue;

          // A partition of several elements holds an array, and this GEP
          // addresses one element of it.
          if (partSize(partOf[*index]) != 1)
            continue;

          gep.replaceAllUsesWith(newAllocas[partOf[*index]]);
          gep->dropAllReferences();
          toDelete.push_back(gep);
        }
      }

      // If there are any uses left materialize the array and use the
      // reconstituted array made up of each scalar aggregate inplace of the
      // load of the old one.
      if (!load.use_empty()) {
        // Load all the scalars.
        SmallVector<Value> allScalars;
        for (int64_t i = 0; i < sizeOfArray; ++i)
          allScalars.push_back(getOrCreateLoad(i));

        auto newArr = POP::ArrayCreateOp::create(builder, load.getLoc(),
                                                 load.getType(), allScalars);
        load.replaceAllUsesWith(newArr.getResult());
      }
    } else if (auto value = dyn_cast<DebugInfo::ValueOp>(user)) {
      // Re-express the debug-info value of the whole array as one per-element
      // value pointing at the corresponding scalar allocation.
      OpBuilder b(value);
      DebugInfo::DILocalVariableAttr valueInfo = value.getValueInfo();
      DebugInfo::DIExprAttr conversionExpr = value.getConversionExprAttr();
      for (auto [p, newAlloc] : llvm::enumerate(newAllocas)) {
        // A partition of several elements holds an array, which the
        // expression has no element of its own to point at.
        if (partSize(p) != 1)
          continue;
        ErrorOr<DebugInfo::DIExprAttr> newConversionExpr =
            leafReplacer.indirect.apply(conversionExpr, partStart[p]);
        if (failed(newConversionExpr)) {
          // Not enough source information to track this transformation; the
          // local variable is simply no longer debuggable.
          continue;
        }
        DebugInfo::ValueOp::create(b, value.getLoc(), newAlloc, valueInfo,
                                   newConversionExpr.get());
      }
    }
  }
};

/// In this case we treat the underlying stack allocation as the container
/// itself.
struct ReplaceStack : public Replacer<ReplaceStack, POP::StackAllocationOp> {
  using ContainerType = POP::StackAllocationOp;

  ReplaceStack(OpBuilder &builder, StackAllocationOp alloc,
               uint32_t maxNumElements, SmallVector<Value> &valueMemCache,
               LayoutCache &layout)
      : Replacer(builder, alloc, alloc, maxNumElements, valueMemCache, layout) {
  }

  /// True if `ptr` reaches the slot only through offset-zero bitcasts/GEPs and
  /// is used solely to load/store the slot's own element type -- a round-trip
  /// pun aliasing the slot. A different type or address-space change is not.
  bool isRoundTripAlias(Value ptr) {
    Type slotTy = alloc.getResult().getType();
    for (Operation *user : ptr.getUsers()) {
      if (auto store = dyn_cast<POP::StoreOp>(user)) {
        if (store.getArg() == ptr || ptr.getType() != slotTy)
          return false;
      } else if (isa<POP::LoadOp>(user)) {
        if (ptr.getType() != slotTy)
          return false;
      } else if (isa<PointerBitcastOp>(user)) {
        if (!isRoundTripAlias(user->getResult(0)))
          return false;
      } else if (auto gep = dyn_cast<StructGEPOp>(user)) {
        auto isZero = [](Attribute index) {
          auto intAttr = dyn_cast<IntegerAttr>(index);
          return intAttr && intAttr.getInt() == 0;
        };
        if (!llvm::all_of(gep.getIndices(), isZero) ||
            !isRoundTripAlias(gep.getResult()))
          return false;
      } else if (auto gep = dyn_cast<POP::ArrayGEPOp>(user)) {
        if (matchConstantIndex(gep.getIndex()) != 0 ||
            !isRoundTripAlias(gep.getResult()))
          return false;
      } else {
        return false;
      }
    }
    return true;
  }

  /// Point a validated round-trip chain's element-typed leaves at `target` and
  /// queue the dead bitcast/GEP ops for deletion, deepest first.
  void rewriteRoundTrip(Value ptr, Value target,
                        SmallVectorImpl<Operation *> &toDelete) {
    for (Operation *user : llvm::make_early_inc_range(ptr.getUsers())) {
      if (isa<PointerBitcastOp, StructGEPOp, POP::ArrayGEPOp>(user)) {
        rewriteRoundTrip(user->getResult(0), target, toDelete);
        toDelete.push_back(user);
      }
    }
    if (ptr.getType() == target.getType())
      ptr.replaceAllUsesWith(target);
  }

  /// Fold pointer-bitcast round-trip puns on the slot in place -- rewrite them
  /// to the allocation itself and delete the dead chains, without decomposing
  /// -- leaving the slot for mem2reg to promote. Returns whether it changed
  /// anything. Used for scalar slots, where there is nothing to split.
  bool foldRoundTrips(SmallVectorImpl<Operation *> &toDelete) {
    SmallVector<PointerBitcastOp> puns;
    for (Operation *user : alloc->getUsers()) {
      if (auto bitcast = dyn_cast<PointerBitcastOp>(user))
        if (isRoundTripAlias(bitcast.getResult()))
          puns.push_back(bitcast);
    }
    for (PointerBitcastOp bitcast : puns) {
      rewriteRoundTrip(bitcast.getResult(), alloc.getResult(), toDelete);
      toDelete.push_back(bitcast);
    }
    return !puns.empty();
  }

  bool canRun() {
    if (!canEstablishAlignment(alloc))
      return false;

    // A zero-element stack decomposes to no scalars, leaving users with
    // nothing to be rewritten onto.
    if (cast<IntegerAttr>(alloc.getCount()).getInt() == 0)
      return false;

    for (Operation *user : alloc->getUsers()) {
      if (POP::isVolatileAccess(user))
        return false;

      // Look through a pointer-bitcast round-trip pun.
      if (auto bitcast = dyn_cast<PointerBitcastOp>(user)) {
        if (!isRoundTripAlias(bitcast.getResult()))
          return false;
        continue;
      }

      if (!isa<POP::OffsetOp, POP::StoreOp, POP::LoadOp, POP::ArrayGEPOp,
               POP::MemcpyOp, StructGEPOp, StackAllocLifetimeStartOp,
               StackAllocLifetimeEndOp>(user))
        return false;

      // An access on the slot itself reaches its first element, so it is held
      // to the same width rule as one reached through `pop.offset`: the
      // allocation that element is given holds nothing else.
      Type elementTy =
          cast<PointerType>(alloc.getResult().getType()).getElementType();
      if (auto store = dyn_cast<POP::StoreOp>(user)) {
        // If the user is the argument of the store, then we cannot elide.
        if (store.getArg() == alloc || store.getArg().getType() != elementTy)
          return false;
      }
      if (auto load = dyn_cast<POP::LoadOp>(user))
        if (load.getResult().getType() != elementTy)
          return false;

      // A GEP addresses one element of the slot, which decomposition gives an
      // allocation of its own, so the GEP's users must stay inside it.
      if (isa<POP::ArrayGEPOp, StructGEPOp>(user)) {
        if (!areAllDerivedUsersSafeToPromote(user->getResult(0), layout,
                                             slices))
          return false;
      }

      // We only support offsets with constant terms.
      if (auto offset = dyn_cast<POP::OffsetOp>(user)) {
        std::optional<int64_t> index = matchConstantIndex(offset.getIndex());
        if (!index || *index < 0)
          return false;

        // Oddly this comes up. Guard against out of range accesses.
        if (*index >= cast<IntegerAttr>(alloc.getCount()).getInt())
          return false;

        // Offsets are aliases to the original stack allocation, not element
        // accesses. Require that all uses of the alias access the element.
        // We don't have to worry about handling constant offsets of constant
        // offsets, because they are canonicalized down to just one offset.
        // Same width rule as `areAllDerivedUsersSafeToPromote`.
        auto elementTy = cast<PointerType>(offset.getType()).getElementType();
        for (Operation *user : offset->getUsers()) {
          // If the user is the argument of the store, then we cannot elide.
          if (auto store = dyn_cast<POP::StoreOp>(user)) {
            if (store.getArg() == offset || POP::isVolatileAccess(store) ||
                store.getArg().getType() != elementTy)
              return false;
          } else if (auto load = dyn_cast<POP::LoadOp>(user)) {
            if (POP::isVolatileAccess(load) ||
                load.getResult().getType() != elementTy)
              return false;
          } else if (isa<POP::ArrayGEPOp, StructGEPOp>(user)) {
            if (!areAllDerivedUsersSafeToPromote(user->getResult(0), layout,
                                                 slices))
              return false;
          } else {
            return false;
          }
        }
      }
    }

    return true;
  }

  /// The first slot of each partition, with the slot count appended, so
  /// partition `p` holds the slots `[partStart[p], partStart[p + 1])`.
  SmallVector<unsigned> partStart;

  /// The partition each slot belongs to.
  SmallVector<unsigned> partOf;

  unsigned numPartitions() const { return partStart.size() - 1; }

  unsigned partSize(unsigned p) const {
    return partStart[p + 1] - partStart[p];
  }

  /// Group the slots into the allocations the decomposition creates. A
  /// `pop.offset` addresses its slot, and any other access on the allocation
  /// addresses slot zero. A run of slots that only copies reach stays one
  /// allocation of that many slots.
  ///
  /// Returns false when the whole stack stays one partition, which is the
  /// allocation it already has.
  bool computePartitions() {
    int64_t numElems = cast<IntegerAttr>(alloc.getCount()).getInt();

    SmallVector<bool> addressed(numElems, false);
    for (Operation *user : alloc->getUsers()) {
      if (auto offset = dyn_cast<POP::OffsetOp>(user))
        addressed[*matchConstantIndex(offset.getIndex())] = true;
      else if (!isa<POP::MemcpyOp, StackAllocLifetimeStartOp,
                    StackAllocLifetimeEndOp>(user))
        addressed[0] = true;
    }

    buildPartitions(addressed, hasCopyUser(alloc.getResult()), partStart,
                    partOf);
    return numPartitions() > 1;
  }

  /// The slots of this allocation are addressed with `pop.offset` already, so
  /// no byte-addressed access needs an element resolved for it.
  ElementSlices resolveSlices() { return {}; }

  Value elementAllocation(unsigned) { return {}; }

  bool prepareCopies() {
    if (!hasCopyUser(alloc.getResult()))
      return true;
    TargetInfoAttr target = layoutFor(alloc);
    if (!target)
      return false;
    Type elem = cast<PointerType>(alloc.getResult().getType()).getElementType();
    // No aggregate type describes this allocation, so the slots are laid out
    // from the pointee's own stride.
    std::optional<int64_t> stride = layout.getTypeAllocSize(target, elem);
    if (!stride)
      return false;
    // A zero stands for a slot whose size cannot be established, which only
    // matters to a copy that reaches it.
    int64_t slotSize = layout.getTypeStoreSize(target, elem).value_or(0);
    SmallVector<int64_t> partOffsets;
    SmallVector<int64_t> partSizes;
    for (unsigned p = 0, e = numPartitions(); p < e; ++p) {
      partOffsets.push_back(partStart[p] * *stride);
      // The last slot of a partition holds its own bytes and no padding.
      partSizes.push_back(slotSize > 0 ? (partSize(p) - 1) * *stride + slotSize
                                       : 0);
    }
    partOffsets.push_back(partStart.back() * *stride);
    return prepareCopiesForElements(
        builder, alloc.getResult(), target, partOffsets, partSizes,
        [&](OpBuilder &b, Location loc, unsigned p) -> Value {
          auto indexType = SIMDType::getScalarIndexType(b.getContext());
          Value at = ParamConstantOp::create(
              b, loc,
              SIMDAttr::get(static_cast<uint64_t>(partStart[p]), indexType));
          return POP::OffsetOp::create(b, loc, alloc.getResult(), at);
        },
        layout);
  }

  /// Allocate the stack allocations which replace the single stack
  /// allocation, one per partition.
  void createScalarAllocs() {
    unsigned numParts = numPartitions();
    newAllocas.reserve(numParts);

    auto ptr = cast<PointerType>(alloc.getResult().getType());
    std::optional<int64_t> stride;
    if (TargetInfoAttr target = layoutFor(alloc))
      stride = layout.getTypeAllocSize(target, ptr.getElementType());
    for (unsigned p = 0; p < numParts; ++p) {
      std::optional<int64_t> offset;
      if (stride)
        offset = partStart[p] * *stride;
      Value v = StackAllocationOp::create(
          builder, alloc.getLoc(), ptr, partSize(p),
          elementAlignment(builder, alloc, offset, layout),
          alloc.getMarkedLifetimes());
      newAllocas.push_back(v);
    }
  }

  /// An extraction of something being stored to stack of N is always just the
  /// operand itself.
  Value createExtract(mlir::Location loc, Value operand, int64_t index) {
    return operand;
  }

  void replaceUserImpl(Operation *user,
                       SmallVectorImpl<Operation *> &toDelete) {
    if (auto bitcast = dyn_cast<PointerBitcastOp>(user)) {
      rewriteRoundTrip(bitcast.getResult(), newAllocas[0], toDelete);
    } else if (auto offset = dyn_cast<OffsetOp>(user)) {
      std::optional<int64_t> index = matchConstantIndex(offset.getIndex());
      offset.replaceAllUsesWith(newAllocas[partOf[*index]]);
    } else if (auto gep = dyn_cast<ArrayGEPOp>(user)) {
      // An array GEP is implicitly on the first element so swap it for a GEP on
      // that allocation. We don't need to check the index because if it is
      // illegal in the new one then it was illegal on the old gep. The index
      // refers to the element in the array, the gep is always on the first
      // element of the stack.
      auto newGep = ArrayGEPOp::create(builder, gep.getLoc(), newAllocas[0],
                                       gep.getIndex());
      gep.replaceAllUsesWith(newGep.getResult());
    } else if (auto gep = dyn_cast<StructGEPOp>(user)) {
      // Ditto with struct geps, index is always legal.
      auto newGep =
          StructGEPOp::create(builder, gep.getLoc(), gep.getType(),
                              newAllocas[0], gep.getIndices().getValue());
      gep.replaceAllUsesWith(newGep.getResult());
    } else if (auto load = dyn_cast<LoadOp>(user)) {
      // A load from a stack allocation is implicitly the first element in the
      // stack.
      Value v = POP::LoadOp::create(builder, load.getLoc(), newAllocas[0]);
      load.replaceAllUsesWith(v);
    }
  }
};

} // namespace

void SROAPass::runOnOperation() {
  // Every access and every iteration below asks for the layout of the same
  // types, and a struct lays out its elements again on each query.
  LayoutCache layout;

  OpBuilder builder{getOperation()->getContext()};

  SROALeafReplacer leafReplacer;

  // The loop limit is an arbitrary value to provide an upperbound on compile
  // time. However from experimentation this pass does not take a significant
  // amount of time to run and is a net-positive on compile time.
  constexpr size_t loopLimit = 10;

  SmallVector<Operation *, 32> toDelete;

  // The algorithm is serial so each step can use the same buffer backing which
  // avoids repeated allocations and deallocations.
  SmallVector<Value> valueMemCache;

  size_t iters = 0;

  bool changed = true;
  numReplacedAllocs = 0;
  while (changed && iters < loopLimit) {
    changed = false;
    ++iters;
    toDelete.clear();

    // Splitting a copy erases it, and a copy written directly after its
    // allocation is the operation a walk holds as the next one to visit, so
    // the allocations are collected before any of them is decomposed.
    SmallVector<StackAllocationOp> allocs;
    getOperation()->walk(
        [&](StackAllocationOp alloc) { allocs.push_back(alloc); });

    for (StackAllocationOp alloc : allocs) {
      // Skip non singleton stack allocations.
      auto count = dyn_cast<IntegerAttr>(alloc.getCount());
      if (!count)
        continue;

      size_t numElems = count.getInt();

      // We won't try to decompose large stack allocations.
      if (numElems > maxNumElements)
        continue;

      // Stack allocation is always a pointer to something.
      auto ptrType = cast<PointerType>(alloc.getResult().getType());

      // We decompose structs if there is one element otherwise we decompose the
      // stack itself.
      if (numElems != 1) {
        // Replace stack of N with N stacks of 1.
        ReplaceStack replacer{builder, alloc, maxNumElements, valueMemCache,
                              layout};
        changed |= replacer.run(toDelete);
      } else if (auto structTy =
                     dyn_cast<StructType>(ptrType.getElementType())) {
        auto elementTypes = structTy.getElementTypes();
        if (!elementTypes)
          continue;
        ReplaceStructs replacer{builder,        alloc,        structTy,
                                maxNumElements, leafReplacer, valueMemCache,
                                layout};
        changed |= replacer.run(toDelete);
      } else if (auto arrayTy =
                     dyn_cast<POP::ArrayType>(ptrType.getElementType())) {
        ReplaceArray replacer{builder,        alloc,        arrayTy,
                              maxNumElements, leafReplacer, valueMemCache,
                              layout};
        changed |= replacer.run(toDelete);
      } else if (llvm::any_of(alloc->getUsers(), [](Operation *user) {
                   return isa<PointerBitcastOp>(user);
                 })) {
        // Scalar slot punned through a pointer-bitcast round-trip: fold the pun
        // to the slot in place (no decomposition) so mem2reg can promote it.
        ReplaceStack replacer{builder, alloc, maxNumElements, valueMemCache,
                              layout};
        changed |= replacer.foldRoundTrips(toDelete);
      }
    }

    // Delete the ops which are no longer used.
    numReplacedAllocs += toDelete.size();
    for (Operation *op : toDelete)
      op->erase();
  }

  // Control-flow is not modified.
  markAnalysesPreserved<HLCF::CFGAnalysis>();
}
