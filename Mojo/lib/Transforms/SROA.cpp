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
//
// Scalar replacement of aggregates.
//
// The pass replaces an aggregate `pop.stack_allocation` with one allocation
// per partition. Three kinds of allocation are aggregates here:
//   - `pop.stack_allocation 1 x struct<...>`, whose elements are the fields;
//   - `pop.stack_allocation 1 x array<N, T>`, whose elements are the N array
//     elements;
//   - `pop.stack_allocation N x T` with N above one, whose elements are the N
//     values of type `T`. `pop.offset` addresses one of them.
// A partition is one element that an access addresses, or a run of elements
// that only copies reach.
//
// Each allocation goes through two stages in `Replacer::run`. The analysis
// stage does not change IR, and each of its steps can decline. The
// transformation stage starts only when every analysis step accepted the
// allocation to be transformed, and it cannot decline.
//
// Analysis:
//   1. `collectAllocaSlices` walks every pointer based on the allocation
//      once and records each use in an `AllocaSlices` table. It declines the
//      allocation before the walk when `acceptsDirectUser` declines a direct
//      user.
//   2. `resolveSlices` finds the accesses behind an address computed in
//      bytes, and gives each one the element whose bytes it covers. From this
//      step on, the analysis reads the table and does not walk the IR again.
//   3. `classifyUses` gives every use of the allocation a `UseKind`.
//   4. `computePartitions` groups the elements into partitions.
//   5. `planCopyRewrites` decides for each `pop.memcpy` if it moves onto one
//      partition or splits at partition boundaries.
//
// Transformation:
//   1. `createScalarAllocs` creates one allocation per partition.
//   2. Each planned copy moves onto the new allocations.
//   3. Each byte-addressed access moves onto the allocation of its element.
//   4. `rewriteUse` rewrites each classified use of the old allocation.
//
// `SROAPass::runOnOperation` repeats both stages over all allocations until
// no allocation changes, because a new allocation can hold an aggregate that
// decomposes in turn.
//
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
/// bytes, each with the element it covers. It is empty when some access in
/// such a chain does not cover one element exactly.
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

/// One pointer based on an allocation: the allocation itself, the result of an
/// operation that computes an address from another such pointer, or the
/// result that an `hlcf.yield` hands such a pointer out as.
struct SlicePointer {
  /// The uses of the pointer, as a range of `AllocaSlices::uses`.
  unsigned firstUse = 0;
  unsigned numUses = 0;
  /// The operation that computes this pointer from another one: a GEP, a
  /// `pop.offset` or a bitcast. Null for the allocation and for a region
  /// result.
  Operation *addressOp = nullptr;
  /// The byte offset that `addressOp` adds, cached on first request. The
  /// layout query behind it is the costly part of the walk, and most
  /// allocations are declined before any step needs it. The inner value is
  /// nullopt when the offset is not a constant the layout establishes.
  mutable std::optional<std::optional<int64_t>> byteOffset;
};

/// One use of a pointer based on an allocation.
struct SliceUse {
  OpOperand *use;
  /// The pointer the user derives, as an index into `AllocaSlices::pointers`,
  /// or -1 when the user derives none.
  int derived = -1;
};

/// Every pointer based on one allocation and every use of each one. The
/// analysis steps read this table in place of the IR, so the users of an
/// allocation are walked once however many steps need them, and no step can
/// see a user that another step did not.
struct AllocaSlices {
  /// `pointers[0]` is the allocation.
  SmallVector<SlicePointer> pointers;
  SmallVector<SliceUse> uses;
  /// True if a `pop.memcpy` uses any of the pointers.
  bool hasCopy = false;

  /// `getAddressOpByteOffset` for the operation that defines `pointer`, with
  /// the answer cached. Zero for the allocation and for a region result.
  std::optional<int64_t> getAddressOpByteOffset(unsigned pointer,
                                                TargetInfoAttr target,
                                                LayoutCache &layout) const;

  ArrayRef<SliceUse> usesOf(unsigned pointer) const {
    const SlicePointer &p = pointers[pointer];
    return ArrayRef<SliceUse>(uses).slice(p.firstUse, p.numUses);
  }

  /// True if a `pop.memcpy` uses `pointer` or a pointer derived from it.
  bool reachesCopy(unsigned pointer) const {
    SmallVector<unsigned> worklist{pointer};
    llvm::SmallDenseSet<unsigned, 8> seen{pointer};
    while (!worklist.empty())
      for (const SliceUse &use : usesOf(worklist.pop_back_val())) {
        if (isa<POP::MemcpyOp>(use.use->getOwner()))
          return true;
        if (use.derived >= 0 && seen.insert(use.derived).second)
          worklist.push_back(use.derived);
      }
    return false;
  }
};

/// The half-open byte range `[begin, end)` of the allocation that one copy
/// addresses.
struct CopySlice {
  POP::MemcpyOp copy;
  /// Which end of the copy addresses this allocation.
  bool allocIsDest = false;
  int64_t begin = 0;
  int64_t end = 0;
};

/// The rewrite of each `pop.memcpy` that reaches one allocation. The analysis
/// fills the whole plan before the transformation starts, because one copy
/// that fits no partition has to keep the allocation whole, and a rewrite
/// that already ran could not be taken back.
struct CopyPlan {
  /// A copy inside one partition whose alloc-side operand is the allocation
  /// itself, with that partition. No element access stands between the two
  /// for the decomposition to rewrite, so the copy moves onto the allocation
  /// of the partition.
  SmallVector<std::pair<CopySlice, unsigned>> toRebind;

  /// A copy that covers the partitions `[first, last)` whole, with that
  /// range.
  SmallVector<std::pair<CopySlice, std::pair<unsigned, unsigned>>> toSplit;

  /// The byte offset of each partition, and the bytes each one holds.
  SmallVector<int64_t> offsets;
  SmallVector<int64_t> sizes;
};

/// The kind of one use of the allocation itself. The rewrite of a use
/// depends on its kind alone. An allocation is accepted only when every use
/// has a kind, so the transformation has a rewrite for every use it meets.
enum class UseKind {
  /// Byte addressing that the element slices resolve. The rewrite of those
  /// slices erases it.
  Addressing,
  /// A `pop.memcpy`. The copy plan rewrites it.
  Copy,
  /// An operation that computes an address inside element `element`.
  ElementAddress,
  /// A load or a store through the allocation pointer itself.
  Load,
  Store,
  /// A `pop.stack_alloc.lifetime.start` or `pop.stack_alloc.lifetime.end`.
  LifetimeMarker,
  /// A `debuginfo.value` that describes the allocation.
  DebugValue,
  /// A bitcast whose users read and write slot zero under its own type.
  RoundTrip,
};

/// One use of the allocation itself, and its kind.
struct AllocaUse {
  Operation *user;
  UseKind kind;
  /// The element that the user addresses. Zero for a kind with no element.
  unsigned element = 0;
};

static void rebindCopy(OpBuilder &builder, const CopySlice &slice,
                       Value partition, Value allocPtr);
static void splitCopy(OpBuilder &builder, const CopySlice &slice,
                      unsigned first, unsigned last, const CopyPlan &plan,
                      ArrayRef<Value> partitions);
static TargetInfoAttr layoutFor(StackAllocationOp alloc);
static std::optional<AllocaSlices>
collectAllocaSlices(StackAllocationOp alloc,
                    llvm::function_ref<bool(Operation *)> acceptsDirectUser);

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

  /// Every pointer based on the allocation and every use of each one. The
  /// analysis steps read this table, so they walk the IR once between them.
  AllocaSlices table;

  /// The byte-addressed accesses of the allocation, each with its element.
  ElementSlices slices;

  /// The rewrite of each copy that reaches the allocation. The transformation
  /// cannot decline, so the analysis has to place every copy first.
  CopyPlan copies;

  /// The kind of every use of the allocation itself. The transformation
  /// rewrites from this list and does not read a user from the IR.
  SmallVector<AllocaUse> uses;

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

    // Most declined allocations have a direct user that the replacer cannot
    // rewrite, so that check runs before the walk.
    std::optional<AllocaSlices> collected =
        collectAllocaSlices(alloc, Derived::acceptsDirectUser);
    if (!collected)
      return false;
    table = std::move(*collected);

    // An address computed in bytes selects no element, so the allow-list that
    // reads the users declines it. The slices give the element of each such
    // access, and the allow-list skips the addressing they resolve.
    slices = derived->resolveSlices();

    // We check if we can perform the optimization first. The copies are
    // checked after, because establishing their byte ranges costs more than
    // the allow-list that rejects most allocations. No step up to here
    // changes IR, and no step after here declines.
    if (!derived->classifyUses() || !derived->computePartitions() ||
        !derived->planCopyRewrites())
      return false;

    // Create a new allocation for each partition of the container.
    builder.setInsertionPointAfter(alloc);
    derived->createScalarAllocs();

    // Each planned copy goes directly onto the new allocations.
    for (auto &[slice, partition] : copies.toRebind)
      rebindCopy(builder, slice, newAllocas[partition], alloc.getResult());
    for (auto &[slice, range] : copies.toSplit)
      splitCopy(builder, slice, range.first, range.second, copies, newAllocas);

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

    // Every other use gets the rewrite of its kind.
    for (const AllocaUse &use : uses)
      rewriteUse(use, toDelete);
    toDelete.push_back(alloc);

    return true;
  }

  /// Rewrite one use of the allocation. A store and a lifetime marker get
  /// the same rewrite in every replacer, and the derived class has the rest.
  void rewriteUse(const AllocaUse &use,
                  SmallVectorImpl<Operation *> &toDelete) {
    Derived *derived = getDerived();
    Operation *user = use.user;
    switch (use.kind) {
    case UseKind::Addressing:
    case UseKind::Copy:
      // The element slices and the copy plan already rewrote these.
      return;
    case UseKind::Store: {
      builder.setInsertionPointAfter(user);
      auto store = cast<StoreOp>(user);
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
      return;
    }
    case UseKind::LifetimeMarker:
      for (auto [idx, value] : llvm::enumerate(user->getOperands())) {
        if (value == alloc) {
          user->eraseOperand(idx);
          break;
        }
      }
      user->insertOperands(user->getNumOperands(), newAllocas);
      return;
    case UseKind::ElementAddress:
    case UseKind::Load:
    case UseKind::DebugValue:
    case UseKind::RoundTrip:
      builder.setInsertionPointAfter(user);
      derived->rewriteUseImpl(use, toDelete);
      toDelete.push_back(user);
      return;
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
/// A bitcast to one of a union's own members is accepted without a
/// comparison: the union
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
/// `pop.memcpy` is accepted because `planCopyRewrites` proves its
/// range separately. The addressing in `slices` is skipped, because each
/// access below it is already proved to cover one element.
static bool areAllDerivedUsersSafeToPromote(const AllocaSlices &table,
                                            unsigned pointer,
                                            TargetInfoAttr target,
                                            LayoutCache &layout,
                                            const ElementSlices &slices) {
  SmallVector<unsigned> worklist{pointer};
  llvm::SmallDenseSet<unsigned, 8> seen{pointer};
  while (!worklist.empty()) {
    for (const SliceUse &entry : table.usesOf(worklist.pop_back_val())) {
      Value current = entry.use->get();
      Operation *user = entry.use->getOwner();
      // An access reads or writes as many bytes as its value's type. The
      // verifier ties
      // that type to the pointee, so only IR an unchecked
      // `replaceAllUsesWith` left disagreeing arrives here wider than the
      // element -- `sroa-malformed-store.mlir` holds that shape. A copy
      // states its own length, checked by `planCopyRewrites`.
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
        if (seen.insert(entry.derived).second)
          worklist.push_back(entry.derived);
        continue;
      }
      // A yield hands its operand out as a result of the owning operation, so
      // the pointer carries on from there. Terminators forwarding to a block
      // argument fall through to the rejection below.
      if (isa<HLCF::YieldOp>(user)) {
        // The table does not hold a result for an operand that the owner
        // does not hand out.
        if (entry.derived < 0)
          return false;
        if (seen.insert(entry.derived).second)
          worklist.push_back(entry.derived);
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
/// when it derives none. Every address operation that
/// `areAllDerivedUsersSafeToPromote` accepts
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

/// The byte offset that `addressOp` adds to its pointer operand: the field
/// offset of a GEP, or index times stride for an array GEP and a
/// `pop.offset`. A bitcast adds none. Returns nullopt for a non-constant
/// index, and when no layout gives the sizes.
static std::optional<int64_t> getAddressOpByteOffset(Operation *addressOp,
                                                     TargetInfoAttr target,
                                                     LayoutCache &layout) {
  if (isa<PointerBitcastOp, POP::UnionBitcastOp>(addressOp))
    return 0;
  if (!target)
    return std::nullopt;
  if (auto gep = dyn_cast<StructGEPOp>(addressOp))
    return structGEPByteOffset(gep, target, layout);
  std::optional<int64_t> index;
  Type element;
  if (auto gep = dyn_cast<POP::ArrayGEPOp>(addressOp)) {
    index = matchConstantIndex(gep.getIndex());
    if (auto arrayTy = dyn_cast<POP::ArrayType>(
            cast<PointerType>(gep.getArray().getType()).getElementType()))
      element = arrayTy.getElementType();
  } else if (auto offsetOp = dyn_cast<POP::OffsetOp>(addressOp)) {
    index = matchConstantIndex(offsetOp.getIndex());
    if (auto ptrTy = dyn_cast<PointerType>(offsetOp.getPtr().getType()))
      element = ptrTy.getElementType();
  }
  if (!index || !element)
    return std::nullopt;
  std::optional<int64_t> stride = layout.getTypeAllocSize(target, element);
  if (!stride)
    return std::nullopt;
  return *index * *stride;
}

std::optional<int64_t>
AllocaSlices::getAddressOpByteOffset(unsigned pointer, TargetInfoAttr target,
                                     LayoutCache &layout) const {
  const SlicePointer &p = pointers[pointer];
  if (!p.addressOp)
    return 0;
  if (!p.byteOffset)
    p.byteOffset = ::getAddressOpByteOffset(p.addressOp, target, layout);
  return *p.byteOffset;
}

/// Record every direct and indirect use of `alloc`. A direct use has the
/// allocation itself as operand. An indirect use has a pointer that address
/// operations compute from the allocation: a GEP, a `pop.offset`, a bitcast,
/// or the result that an `hlcf.yield` forwards such a pointer as.
///
/// The walk follows pointers only. A use that is no address operation, such
/// as a load, a store, a copy or a call, is recorded and not followed, so
/// what a call does with the pointer is not in the table.
///
/// Returns nullopt when `acceptsDirectUser` declines a direct user. Most
/// allocations have such a user, so this check runs before the walk and
/// saves it for them.
static std::optional<AllocaSlices>
collectAllocaSlices(StackAllocationOp alloc,
                    llvm::function_ref<bool(Operation *)> acceptsDirectUser) {
  for (Operation *user : alloc->getUsers())
    if (!acceptsDirectUser(user))
      return std::nullopt;

  AllocaSlices table;
  SmallVector<Value> values{alloc.getResult()};
  llvm::SmallDenseMap<Value, unsigned> indexOf;
  indexOf.try_emplace(alloc.getResult(), 0);
  table.pointers.emplace_back();

  // `values` grows in the body, so the bound is read on every iteration.
  for (unsigned current = 0; current != values.size(); ++current) {
    table.pointers[current].firstUse = table.uses.size();
    for (OpOperand &use : values[current].getUses()) {
      Operation *user = use.getOwner();
      table.hasCopy |= isa<POP::MemcpyOp>(user);
      SliceUse entry{&use};
      if (Value derived = derivedPointer(use)) {
        auto [it, inserted] = indexOf.try_emplace(derived, values.size());
        if (inserted) {
          values.push_back(derived);
          SlicePointer &pointer = table.pointers.emplace_back();
          if (!isa<HLCF::YieldOp>(user))
            pointer.addressOp = user;
        }
        entry.derived = it->second;
      }
      table.uses.push_back(entry);
    }
    table.pointers[current].numUses =
        table.uses.size() - table.pointers[current].firstUse;
  }
  return table;
}

/// A budget on the pointers that one reader visits.
static constexpr unsigned kSliceBudget = 4096;

/// Every `pop.memcpy` in `table`, as a half-open byte range into the
/// allocation, or nullopt when the extent of a copy is not established.
///
/// Pointer arithmetic is followed so a copy behind a GEP is seen at the offset
/// it really addresses, rather than being missed because the GEP itself is a
/// user the allow-list accepts.
static std::optional<SmallVector<CopySlice>>
collectCopySlices(const AllocaSlices &table, TargetInfoAttr target,
                  LayoutCache &layout) {
  SmallVector<CopySlice> slices;
  SmallVector<std::pair<unsigned, int64_t>> worklist{{0, 0}};
  unsigned budget = kSliceBudget;

  while (!worklist.empty()) {
    if (budget-- == 0)
      return std::nullopt;
    auto [pointer, offset] = worklist.pop_back_val();
    for (const SliceUse &entry : table.usesOf(pointer)) {
      Operation *user = entry.use->getOwner();

      if (auto copy = dyn_cast<POP::MemcpyOp>(user)) {
        std::optional<int64_t> length = matchConstantIndex(copy.getLen());
        if (!length || *length < 0)
          return std::nullopt;
        // A copy may be reached through either operand. Operand zero is the
        // destination.
        slices.push_back({copy, entry.use->getOperandNumber() == 0, offset,
                          offset + *length});
        continue;
      }

      if (isa<HLCF::YieldOp>(user)) {
        // The regions of one operation need not forward the same address, so
        // a copy behind a region result has no single offset into this
        // allocation. A result no copy is reached through asks nothing of
        // this walk, and the allow-list judges it on its own terms.
        if (entry.derived >= 0 && table.reachesCopy(entry.derived))
          return std::nullopt;
        continue;
      }
      // Not a pointer this reader follows. Whether the allocation survives it
      // is the allow-list's question, not this one's.
      if (entry.derived < 0)
        continue;

      std::optional<int64_t> added =
          table.getAddressOpByteOffset(entry.derived, target, layout);
      if (!added)
        return std::nullopt;
      worklist.emplace_back(entry.derived, offset + *added);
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

/// Every access in `table` behind an address that `pop.offset` or a bitcast
/// computed in bytes, as a byte range into the allocation. `chain` takes the
/// pointer operations the reader followed with the pointer each one defines,
/// each one after the operation that defines its operand.
///
/// A chain of typed GEPs already selects the element it addresses, so an
/// access below one is left out and nothing about it changes.
///
/// Returns nullopt when a byte-addressed chain reaches an operation or an
/// access this cannot measure, so the caller resolves nothing rather than part
/// of a chain.
static std::optional<SmallVector<AccessSlice>>
collectAccessSlices(const AllocaSlices &table, TargetInfoAttr target,
                    SmallVectorImpl<std::pair<Operation *, unsigned>> &chain,
                    LayoutCache &layout) {
  SmallVector<AccessSlice> accesses;
  SmallVector<std::tuple<unsigned, int64_t, bool>> worklist;
  worklist.emplace_back(0, 0, false);
  unsigned budget = kSliceBudget;

  while (!worklist.empty()) {
    if (budget-- == 0)
      return std::nullopt;
    auto [pointer, offset, inBytes] = worklist.pop_back_val();
    for (const SliceUse &entry : table.usesOf(pointer)) {
      Operation *user = entry.use->getOwner();

      if (isa<POP::LoadOp, POP::StoreOp, POP::MemcpyOp>(user)) {
        if (!inBytes)
          continue;
        std::optional<int64_t> size =
            accessByteSize(*entry.use, target, layout);
        if (!size)
          return std::nullopt;
        accesses.push_back({entry.use, offset, offset + *size});
        continue;
      }

      bool derivedInBytes = inBytes;
      std::optional<int64_t> added;
      if (isa<StructGEPOp, POP::ArrayGEPOp, POP::UnionBitcastOp>(user)) {
        added = table.getAddressOpByteOffset(entry.derived, target, layout);
      } else if (isa<POP::OffsetOp>(user)) {
        added = table.getAddressOpByteOffset(entry.derived, target, layout);
        derivedInBytes = true;
      } else if (auto cast = dyn_cast<PointerBitcastOp>(user)) {
        // A bitcast retypes the address, so below one it no longer selects
        // an element by its type either. `pop.offset` is not the only way to
        // reach an element without selecting it.
        //
        // A cast that leaves the address space reaches memory the element's
        // own allocation does not hold, so the reader stops rather than
        // resolve an access to it.
        auto from = dyn_cast<PointerType>(cast.getInput().getType());
        auto to = dyn_cast<PointerType>(cast.getType());
        if (from && to && from.getAddressSpace() == to.getAddressSpace()) {
          added = 0;
          derivedInBytes = true;
        }
      }

      if (!added) {
        // The address carries on into something this reader cannot measure.
        // It selects no element, so an access below it resolves to none.
        if (inBytes || derivedInBytes)
          return std::nullopt;
        continue;
      }

      chain.emplace_back(user, entry.derived);
      worklist.emplace_back(entry.derived, offset + *added, derivedInBytes);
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
/// address the allow-list declines. It does not change IR, so an allocation
/// that stays whole keeps the addressing it has.
///
/// Every access has to start an element and cover it whole, through a pointer
/// that the allocation of the element can be rebound to. The result is empty
/// otherwise, and the allow-list then declines the addressing.
static ElementSlices
resolveElementSlices(StackAllocationOp alloc, const AllocaSlices &table,
                     TargetInfoAttr target, ArrayRef<Type> elementTypes,
                     ArrayRef<int64_t> elementOffsets, LayoutCache &layout) {
  if (elementOffsets.size() != elementTypes.size() + 1)
    return {};

  SmallVector<std::pair<Operation *, unsigned>> chain;
  std::optional<SmallVector<AccessSlice>> accesses =
      collectAccessSlices(table, target, chain, layout);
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
  for (auto [op, pointer] : llvm::reverse(chain)) {
    bool onlyResolvedUses =
        llvm::all_of(table.usesOf(pointer), [&](const SliceUse &entry) {
          return resolved.contains(entry.use) ||
                 slices.addressingSet.contains(entry.use->getOwner());
        });
    if (onlyResolvedUses)
      slices.addressingSet.insert(op);
  }
  for (auto [op, pointer] : chain)
    if (slices.addressingSet.contains(op))
      slices.addressing.push_back(op);
  return slices;
}

/// Decide what happens to every copy in `slices` under a decomposition whose
/// elements start at `elementStarts`, with the allocation's own size
/// appended, and hold `elementSizes` bytes of their own. It does not change IR.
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
      // `rewriteUse` skips a copy, so the plan has to move it off the
      // allocation itself. An element access gets rewritten and the copy
      // follows it. The allocation's own result does not, and the copy would
      // keep a use of the allocation that the rewrite erases. The allocation
      // starts its first element, so the copy sits at offset zero of the
      // element it lands on.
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

/// Move the alloc-side operand of the copy in `slice` onto `partition`, the
/// allocation of the partition the copy lies in.
static void rebindCopy(OpBuilder &builder, const CopySlice &slice,
                       Value partition, Value allocPtr) {
  POP::MemcpyOp copy = slice.copy;
  builder.setInsertionPoint(copy);
  // Both operands of a copy have one pointer type, so the operand keeps the
  // type of the allocation it replaces.
  Type allocPtrTy = allocPtr.getType();
  if (partition.getType() != allocPtrTy)
    partition =
        PointerBitcastOp::create(builder, copy.getLoc(), allocPtrTy, partition);
  copy.setOperand(slice.allocIsDest ? 0 : 1, partition);
}

/// Replace the copy in `slice` with one copy per partition of `[first, last)`,
/// each onto the allocation of its partition.
static void splitCopy(OpBuilder &builder, const CopySlice &slice,
                      unsigned first, unsigned last, const CopyPlan &plan,
                      ArrayRef<Value> partitions) {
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
    Value element = partitions[index];
    // The other operand advances by the same distance into the copy.
    Value advanced = otherBytes;
    if (int64_t delta = plan.offsets[index] - slice.begin)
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
        SIMDAttr::get(static_cast<uint64_t>(plan.sizes[index]), indexType));
    POP::MemcpyOp::create(builder, loc,
                          slice.allocIsDest ? element : otherElement,
                          slice.allocIsDest ? otherElement : element, length,
                          copy.getIsVolatile());
  }
  copy.erase();
}

/// Plan every copy in `table` for a decomposition whose partitions start at
/// `starts`, with the allocation's own size appended, and hold `sizes` bytes
/// of their own. It does not change IR. Returns nullopt when some copy can
/// neither stay inside one partition nor be split at partition boundaries,
/// which is when the allocation has to stay whole.
static std::optional<CopyPlan>
planCopiesForPartitions(Value allocPtr, const AllocaSlices &table,
                        TargetInfoAttr target, ArrayRef<int64_t> starts,
                        ArrayRef<int64_t> sizes, LayoutCache &layout) {
  std::optional<SmallVector<CopySlice>> slices =
      collectCopySlices(table, target, layout);
  if (!slices)
    return std::nullopt;
  std::optional<CopyPlan> plan = planCopies(*slices, allocPtr, starts, sizes);
  if (!plan)
    return std::nullopt;
  plan->offsets.assign(starts.drop_back().begin(), starts.drop_back().end());
  plan->sizes.assign(sizes.begin(), sizes.end());
  return plan;
}

/// The same for partitions of the types `partTypes`.
///
/// `partOffsets` holds the byte offset of each partition with the allocation's
/// own size appended, so `partOffsets[i + 1] - partOffsets[i]` is the stride
/// of partition `i`.
static std::optional<CopyPlan>
planCopiesForPartitionTypes(StackAllocationOp alloc, const AllocaSlices &table,
                            TargetInfoAttr target, ArrayRef<Type> partTypes,
                            ArrayRef<int64_t> partOffsets,
                            LayoutCache &layout) {
  if (partOffsets.size() != partTypes.size() + 1)
    return std::nullopt;

  // A zero stands for a partition whose size cannot be established, which
  // only matters to a copy that reaches it.
  SmallVector<int64_t> sizes;
  for (Type type : partTypes) {
    std::optional<int64_t> size = layout.getTypeStoreSize(target, type);
    sizes.push_back(size.value_or(0) > 0 ? *size : 0);
  }
  return planCopiesForPartitions(alloc.getResult(), table, target, partOffsets,
                                 sizes, layout);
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

/// True if `user` computes an address from a pointer operand. The element
/// slices resolve such a user of a struct or an array allocation.
static bool isAddressOp(Operation *user) {
  return isa<StructGEPOp, POP::ArrayGEPOp, POP::OffsetOp, PointerBitcastOp,
             POP::UnionBitcastOp>(user);
}

/// The `UseKind` of a direct user that the struct and the array replacer
/// rewrite the same way, or nullopt for another user, such as a call that
/// expects the whole aggregate. The GEP of each replacer is not in this list.
static std::optional<UseKind> getAggregateUseKind(Operation *user) {
  if (isa<POP::StoreOp>(user))
    return UseKind::Store;
  if (isa<POP::LoadOp>(user))
    return UseKind::Load;
  if (isa<POP::MemcpyOp>(user))
    return UseKind::Copy;
  if (isa<DebugInfo::ValueOp>(user))
    return UseKind::DebugValue;
  if (isa<StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(user))
    return UseKind::LifetimeMarker;
  return std::nullopt;
}

/// The check of a direct user that the struct and the array replacer run
/// before the walk. It accepts every address operation, and `classifyUses`
/// later accepts one only when it is the GEP of the replacer or when the
/// element slices resolve it.
static bool acceptsAggregateDirectUser(Operation *user) {
  return getAggregateUseKind(user) || isAddressOp(user);
}

/// True if `store` writes a value of `containerTy` and does not store the
/// address of `alloc`. `replaceAllUsesWith` does not type-check, so the
/// operand of a store can disagree with the element type of the pointer, and
/// a value of another type has no elements to extract.
static bool storesContainerValue(POP::StoreOp store, Value alloc,
                                 Type containerTy) {
  if (store.getArg() == alloc)
    return false;
  return store.getPtr() != alloc || store.getArg().getType() == containerTy;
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

    // `classifyUses` declined a parametric alignment, so the allocation
    // carries an integer alignment here or does not carry one.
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

  static bool acceptsDirectUser(Operation *user) {
    return acceptsAggregateDirectUser(user);
  }

  /// Assign a `UseKind` to every use of the allocation. Returns false when some
  /// use has none, which is when the struct stays whole.
  bool classifyUses() {
    if (!canEstablishAlignment(alloc))
      return false;

    if (!getFieldAlignments())
      return false;

    std::optional<SmallVector<Type>> fields = containerTy.getElementTypes();
    if (!fields)
      return false;

    uses.clear();
    TargetInfoAttr target = lookupTargetInfo(alloc);
    for (const SliceUse &entry : table.usesOf(0)) {
      Operation *user = entry.use->getOwner();
      if (slices.isAddressing(user)) {
        uses.push_back({user, UseKind::Addressing});
        continue;
      }

      if (POP::isVolatileAccess(user))
        return false;

      if (auto gep = dyn_cast<StructGEPOp>(user)) {
        // An unresolved index does not select a field yet.
        if (!llvm::all_of(gep.getIndices(), isConstantIndex))
          return false;

        if (!areAllDerivedUsersSafeToPromote(table, entry.derived, target,
                                             layout, slices))
          return false;

        int64_t index =
            cast<IntegerAttr>(gep.getIndices().getValue().front()).getInt();
        if (index < 0 || index >= static_cast<int64_t>(fields->size()))
          return false;
        uses.push_back(
            {user, UseKind::ElementAddress, static_cast<unsigned>(index)});
        continue;
      }

      if (auto store = dyn_cast<POP::StoreOp>(user))
        if (!storesContainerValue(store, alloc.getResult(), containerTy))
          return false;

      std::optional<UseKind> kind = getAggregateUseKind(user);
      if (!kind)
        return false;
      uses.push_back({user, *kind});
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
    for (const AllocaUse &use : uses)
      if (use.kind == UseKind::ElementAddress)
        addressed[use.element] = true;
    for (auto [use, index] : slices.accesses)
      addressed[index] = true;

    // A run of fields shares one allocation so that one copy over them stays
    // one copy. With no copy, the run holds fields in memory that each would
    // otherwise get an allocation of its own.
    bool hasCopy = table.hasCopy;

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
    // A struct with no field does not own bytes and does not keep a
    // partition. The
    // decomposition still runs, which erases the allocation and its accesses.
    return numPartitions() > 1 || numFields <= 1;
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
    return resolveElementSlices(alloc, table, target, *elementTypes, *offsets,
                                layout);
  }

  /// The allocation that replaces field `index`. An access addresses the
  /// field, so the field is a partition of its own.
  Value elementAllocation(unsigned index) { return newAllocas[partOf[index]]; }

  bool planCopyRewrites() {
    // Most allocations are reached by no copy at all and have nothing to
    // plan.
    if (!table.hasCopy)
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
    std::optional<CopyPlan> plan = planCopiesForPartitionTypes(
        alloc, table, target, partTypes, partOffsets, layout);
    if (!plan)
      return false;
    copies = std::move(*plan);
    return true;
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
  void rewriteUseImpl(const AllocaUse &use,
                      SmallVectorImpl<Operation *> &toDelete) {
    Operation *user = use.user;
    if (use.kind == UseKind::ElementAddress) {
      auto gep = cast<StructGEPOp>(user);
      ArrayRef<Attribute> indices = gep.getIndices().getValue();
      // The leading index addresses the field, so the field is a partition
      // of its own and the allocation holds the field's own type.
      unsigned part = partOf[use.element];
      Value field = newAllocas[part];
      // The leading index picked the field this alloca replaces; the rest still
      // walk into it.
      if (indices.size() > 1) {
        field = StructGEPOp::create(builder, gep.getLoc(), gep.getType(), field,
                                    indices.drop_front());
      }
      gep.replaceAllUsesWith(field);
    } else if (use.kind == UseKind::Load) {
      auto load = cast<POP::LoadOp>(user);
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
    } else {
      auto value = cast<DebugInfo::ValueOp>(user);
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
    // The fold takes the field of a `kgen.struct.create` operand directly, so
    // a stored struct that was built here does not need an extract.
    auto field = [&](unsigned i) -> Value {
      return builder.createOrFold<StructExtractOp>(loc, operand,
                                                   builder.getIndexAttr(i));
    };
    unsigned first = partStart[p];
    if (partSize(p) == 1)
      return field(first);
    SmallVector<Value> fields;
    for (unsigned i = first, e = partStart[p + 1]; i != e; ++i)
      fields.push_back(field(i));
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

  static bool acceptsDirectUser(Operation *user) {
    return acceptsAggregateDirectUser(user);
  }

  /// Assign a `UseKind` to every use of the allocation. Returns false when some
  /// use has none, which is when the array stays whole.
  bool classifyUses() {
    if (!canEstablishAlignment(alloc))
      return false;

    // If we don't know the size of the array there's nothing to do.
    if (!containerTy.getResolvedSize())
      return false;

    // Don't decompose big arrays.
    if (containerTy.getResolvedSize() > maxNumElements)
      return false;

    uses.clear();
    TargetInfoAttr target = lookupTargetInfo(alloc);
    for (const SliceUse &entry : table.usesOf(0)) {
      Operation *user = entry.use->getOwner();
      if (slices.isAddressing(user)) {
        uses.push_back({user, UseKind::Addressing});
        continue;
      }

      if (POP::isVolatileAccess(user))
        return false;

      // We only support array GEPs of constant array indexing.
      if (auto gep = dyn_cast<POP::ArrayGEPOp>(user)) {
        std::optional<int64_t> index = matchConstantIndex(gep.getIndex());
        if (!index || *index < 0)
          return false;

        // Oddly this comes up. Guard against out of range accesses.
        if (*index >= *containerTy.getResolvedSize())
          return false;

        if (!areAllDerivedUsersSafeToPromote(table, entry.derived, target,
                                             layout, slices))
          return false;
        uses.push_back(
            {user, UseKind::ElementAddress, static_cast<unsigned>(*index)});
        continue;
      }

      if (auto store = dyn_cast<POP::StoreOp>(user))
        if (!storesContainerValue(store, alloc.getResult(), containerTy))
          return false;

      std::optional<UseKind> kind = getAggregateUseKind(user);
      if (!kind)
        return false;
      uses.push_back({user, *kind});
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
    for (const AllocaUse &use : uses)
      if (use.kind == UseKind::ElementAddress)
        addressed[use.element] = true;
    for (auto [use, index] : slices.accesses)
      addressed[index] = true;

    buildPartitions(addressed, table.hasCopy, partStart, partOf);
    // An array with no element does not own bytes and does not keep a
    // partition. The
    // decomposition still runs, which erases the allocation and its accesses.
    return numPartitions() > 1 || numElems <= 1;
  }

  /// The elements that the byte-addressed accesses cover.
  ElementSlices resolveSlices() {
    TargetInfoAttr target = layoutFor(alloc);
    std::optional<int64_t> count = containerTy.getResolvedSize();
    // `classifyUses` declines a longer array, so its accesses do not need an
    // element.
    if (!target || !count || *count < 0 || *count > maxNumElements)
      return {};
    std::optional<SmallVector<int64_t>> offsets =
        layout.getAggregateElementOffsets(target, containerTy);
    if (!offsets)
      return {};
    SmallVector<Type> elementTypes(*count, containerTy.getElementType());
    return resolveElementSlices(alloc, table, target, elementTypes, *offsets,
                                layout);
  }

  /// The allocation that replaces element `index`. An access addresses the
  /// element, so the element is a partition of its own.
  Value elementAllocation(unsigned index) { return newAllocas[partOf[index]]; }

  bool planCopyRewrites() {
    if (!table.hasCopy)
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
    std::optional<CopyPlan> plan = planCopiesForPartitionTypes(
        alloc, table, target, partTypes, partOffsets, layout);
    if (!plan)
      return false;
    copies = std::move(*plan);
    return true;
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
    // The fold takes the element of a `pop.array.create` operand directly, so
    // a stored array that was built here does not need a `pop.array.get`.
    auto element = [&](unsigned i) -> Value {
      return builder.createOrFold<POP::ArrayGetOp>(loc, operand,
                                                   builder.getIndexAttr(i));
    };
    unsigned start = partStart[p];
    if (partSize(p) == 1)
      return element(start);
    SmallVector<Value> elements;
    for (unsigned i = start, e = partStart[p + 1]; i < e; ++i)
      elements.push_back(element(i));
    return POP::ArrayCreateOp::create(builder, loc, partType(p), elements);
  }

  /// Handle the array specific ops.
  void rewriteUseImpl(const AllocaUse &use,
                      SmallVectorImpl<Operation *> &toDelete) {
    Operation *user = use.user;
    if (use.kind == UseKind::ElementAddress) {
      // The GEP addresses its element, so the element is a partition of its
      // own.
      cast<ArrayGEPOp>(user).replaceAllUsesWith(
          newAllocas[partOf[use.element]]);
    } else if (use.kind == UseKind::Load) {
      auto load = cast<POP::LoadOp>(user);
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
    } else {
      auto value = cast<DebugInfo::ValueOp>(user);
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
  bool isRoundTripAlias(unsigned pointer) {
    Type slotTy = alloc.getResult().getType();
    for (const SliceUse &entry : table.usesOf(pointer)) {
      Value ptr = entry.use->get();
      Operation *user = entry.use->getOwner();
      if (auto store = dyn_cast<POP::StoreOp>(user)) {
        if (store.getArg() == ptr || ptr.getType() != slotTy)
          return false;
      } else if (isa<POP::LoadOp>(user)) {
        if (ptr.getType() != slotTy)
          return false;
      } else if (isa<PointerBitcastOp>(user)) {
        if (!isRoundTripAlias(entry.derived))
          return false;
      } else if (auto gep = dyn_cast<StructGEPOp>(user)) {
        auto isZero = [](Attribute index) {
          auto intAttr = dyn_cast<IntegerAttr>(index);
          return intAttr && intAttr.getInt() == 0;
        };
        if (!llvm::all_of(gep.getIndices(), isZero) ||
            !isRoundTripAlias(entry.derived))
          return false;
      } else if (auto gep = dyn_cast<POP::ArrayGEPOp>(user)) {
        if (matchConstantIndex(gep.getIndex()) != 0 ||
            !isRoundTripAlias(entry.derived))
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
    table = *collectAllocaSlices(alloc, [](Operation *) { return true; });
    SmallVector<PointerBitcastOp> puns;
    for (const SliceUse &entry : table.usesOf(0)) {
      if (auto bitcast = dyn_cast<PointerBitcastOp>(entry.use->getOwner()))
        if (isRoundTripAlias(entry.derived))
          puns.push_back(bitcast);
    }
    for (PointerBitcastOp bitcast : puns) {
      rewriteRoundTrip(bitcast.getResult(), alloc.getResult(), toDelete);
      toDelete.push_back(bitcast);
    }
    return !puns.empty();
  }

  /// The direct users that `classifyUses` reads. It accepts a bitcast only
  /// when the bitcast is a round-trip pun, and each other op under the checks
  /// below.
  static bool acceptsDirectUser(Operation *user) {
    return isa<PointerBitcastOp, POP::OffsetOp, POP::StoreOp, POP::LoadOp,
               POP::ArrayGEPOp, POP::MemcpyOp, StructGEPOp,
               StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(user);
  }

  /// Assign a `UseKind` to every use of the allocation. Returns false when some
  /// use has none, which is when the stack stays whole.
  bool classifyUses() {
    if (!canEstablishAlignment(alloc))
      return false;

    // A zero-element stack decomposes to no scalars, leaving users with
    // nothing to be rewritten onto.
    if (cast<IntegerAttr>(alloc.getCount()).getInt() == 0)
      return false;

    uses.clear();
    TargetInfoAttr target = lookupTargetInfo(alloc);
    for (const SliceUse &entry : table.usesOf(0)) {
      Operation *user = entry.use->getOwner();
      if (POP::isVolatileAccess(user))
        return false;

      // Look through a pointer-bitcast round-trip pun.
      if (isa<PointerBitcastOp>(user)) {
        if (!isRoundTripAlias(entry.derived))
          return false;
        uses.push_back({user, UseKind::RoundTrip});
        continue;
      }

      if (!acceptsDirectUser(user))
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
        if (!areAllDerivedUsersSafeToPromote(table, entry.derived, target,
                                             layout, slices))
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
        for (const SliceUse &offsetEntry : table.usesOf(entry.derived)) {
          Operation *user = offsetEntry.use->getOwner();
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
            if (!areAllDerivedUsersSafeToPromote(table, offsetEntry.derived,
                                                 target, layout, slices))
              return false;
          } else {
            return false;
          }
        }
        uses.push_back(
            {user, UseKind::ElementAddress, static_cast<unsigned>(*index)});
      } else if (isa<POP::ArrayGEPOp, StructGEPOp>(user)) {
        // A GEP on the allocation pointer addresses slot zero.
        uses.push_back({user, UseKind::ElementAddress});
      } else if (isa<POP::StoreOp>(user)) {
        uses.push_back({user, UseKind::Store});
      } else if (isa<POP::LoadOp>(user)) {
        uses.push_back({user, UseKind::Load});
      } else if (isa<POP::MemcpyOp>(user)) {
        uses.push_back({user, UseKind::Copy});
      } else if (isa<StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(
                     user)) {
        uses.push_back({user, UseKind::LifetimeMarker});
      } else {
        return false;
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
    for (const AllocaUse &use : uses)
      if (use.kind != UseKind::Copy && use.kind != UseKind::LifetimeMarker)
        addressed[use.element] = true;

    buildPartitions(addressed, table.hasCopy, partStart, partOf);
    return numPartitions() > 1;
  }

  /// The slots of this allocation are addressed with `pop.offset` already, so
  /// no byte-addressed access needs an element resolved for it.
  ElementSlices resolveSlices() { return {}; }

  Value elementAllocation(unsigned) { return {}; }

  bool planCopyRewrites() {
    if (!table.hasCopy)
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
    std::optional<CopyPlan> plan = planCopiesForPartitions(
        alloc.getResult(), table, target, partOffsets, partSizes, layout);
    if (!plan)
      return false;
    copies = std::move(*plan);
    return true;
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

  void rewriteUseImpl(const AllocaUse &use,
                      SmallVectorImpl<Operation *> &toDelete) {
    Operation *user = use.user;
    if (use.kind == UseKind::RoundTrip) {
      rewriteRoundTrip(cast<PointerBitcastOp>(user).getResult(), newAllocas[0],
                       toDelete);
    } else if (auto offset = dyn_cast<OffsetOp>(user)) {
      offset.replaceAllUsesWith(newAllocas[partOf[use.element]]);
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
    } else {
      auto load = cast<LoadOp>(user);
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
