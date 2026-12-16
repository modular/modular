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

    // We check if we can perform the optimization first.
    if (!derived->canRun())
      return false;

    // Create a new allocation for each scalar in the container.
    builder.setInsertionPointAfter(alloc);
    derived->createScalarAllocs();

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
    // pointer naming it must too or the expression does not verify.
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
static bool canRebindBitcast(PointerBitcastOp cast, TargetInfoAttr target,
                             LayoutCache &layout) {
  auto src = dyn_cast<PointerType>(cast.getInput().getType());
  auto dst = dyn_cast<PointerType>(cast.getType());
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
  // Only the width comparison needs a layout, and a detached function carries
  // no module to hold one: `compileIfNecessary` optimizes a `func.clone()`.
  if (!target || target.getDataLayout().toString().empty())
    return false;
  auto fromSize = layout.getTypeStoreSize(target, from);
  auto toSize = layout.getTypeStoreSize(target, to);
  auto fromAlign = layout.getTypeABIAlign(target, from);
  auto toAlign = layout.getTypeABIAlign(target, to);
  return fromSize && toSize && *toSize <= *fromSize && fromAlign && toAlign &&
         *toAlign <= *fromAlign;
}

/// A rebound pointer must stay within the scalar allocation for its element.
static bool areAllDerivedUsersSafeToPromote(Value ptr, LayoutCache &layout) {
  TargetInfoAttr target = lookupTargetInfo(ptr.getDefiningOp());
  SmallVector<Value> worklist{ptr};
  llvm::SmallPtrSet<Value, 8> seen{ptr};
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    for (OpOperand &use : current.getUses()) {
      Operation *user = use.getOwner();
      // An access names as many bytes as its value's type. The verifier ties
      // that type to the pointee, so only IR an unchecked
      // `replaceAllUsesWith` left disagreeing arrives here wider than the
      // element -- `sroa-malformed-store.mlir` holds that shape.
      auto isElementType = [&](Type type) {
        auto ptrTy = dyn_cast<PointerType>(current.getType());
        return ptrTy && ptrTy.getElementType() == type;
      };
      if (isa<DebugInfo::ValueOp>(user))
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
      // A parametric index names no field, and the verifier does not tie the
      // result type to one, so what it points at is not established.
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

    TypedAttr allocAlign = alloc.getAlignmentAttr();
    auto allocAlignInt = dyn_cast_if_present<IntegerAttr>(allocAlign);
    if (allocAlign && !allocAlignInt) {
      // A parametric alignment cannot be reduced per offset, so every field
      // keeps it.
      if (minAlign.getInt() != 1)
        return std::nullopt;
      return SmallVector<TypedAttr>(numElements, allocAlign);
    }

    int64_t structAlign = minAlign.getInt();
    if (allocAlignInt)
      structAlign = std::max(structAlign, allocAlignInt.getInt());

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
    if (!getFieldAlignments())
      return false;

    for (Operation *user : alloc->getUsers()) {
      if (POP::isVolatileAccess(user))
        return false;

      // If the user is something which actually expects the full structure like
      // a call then we cannot perform the optimization.
      if (!isa<StructGEPOp, POP::StoreOp, POP::LoadOp, DebugInfo::ValueOp,
               StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(user))
        return false;

      // If the user is an unresolved index struct gep, we cannot yet perform
      // the optimization.
      if (auto gep = dyn_cast<StructGEPOp>(user)) {
        if (!llvm::all_of(gep.getIndices(), isConstantIndex))
          return false;

        if (!areAllDerivedUsersSafeToPromote(gep, layout))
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

  // Allocate the scalars which should replace the main alloc.
  void createScalarAllocs() {
    auto elementTypes = containerTy.getElementTypes();
    assert(elementTypes &&
           "expected struct type to have resolved element types");
    auto addressSpace =
        cast<PointerType>(alloc.getResult().getType()).getAddressSpace();
    SmallVector<TypedAttr> alignments = *getFieldAlignments();
    newAllocas.reserve(elementTypes->size());
    for (auto [elem, alignment] : llvm::zip_equal(*elementTypes, alignments)) {
      auto asPtr = PointerType::get(elem, addressSpace);
      Value v = StackAllocationOp::create(builder, alloc.getLoc(), asPtr,
                                          /*count=*/1, alignment,
                                          alloc.getMarkedLifetimes());
      newAllocas.push_back(v);
    }
  }

  /// Replace some of the struct specific things.
  void replaceUserImpl(Operation *user,
                       SmallVectorImpl<Operation *> &toDelete) {
    if (auto gep = dyn_cast<StructGEPOp>(user)) {
      ArrayRef<Attribute> indices = gep.getIndices().getValue();
      Value field = newAllocas[cast<IntegerAttr>(indices.front()).getInt()];
      // The leading index picked the field this alloca replaces; the rest still
      // walk into it.
      if (indices.size() > 1) {
        field = StructGEPOp::create(builder, gep.getLoc(), gep.getType(), field,
                                    indices.drop_front());
      }
      gep.replaceAllUsesWith(field);
    } else if (auto load = dyn_cast<POP::LoadOp>(user)) {
      // Store each load in its index in the array, using the fact that C++ will
      // make value null by default.
      SmallVector<Value> loadedVals(newAllocas.size());

      // Get the load for the given index in the aggregate or create a load to
      // the equivalent scalar.
      auto getOrCreateLoad = [&](uint64_t index) {
        Value newVal = loadedVals[index];
        if (!newVal) {
          newVal =
              POP::LoadOp::create(builder, load.getLoc(), newAllocas[index]);
          loadedVals[index] = newVal;
        }
        return newVal;
      };

      // Value of a loaded aggregate.
      Value loadedAgg;
      auto getOrCreateAggregateLoad = [&] {
        if (!loadedAgg) {
          for (unsigned i = 0, e = newAllocas.size(); i != e; ++i)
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
          for (auto [i, alloc] : llvm::enumerate(newAllocas)) {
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
      for (auto [i, alloc] : llvm::enumerate(newAllocas)) {
        ErrorOr<DebugInfo::DIExprAttr> newConversionExpr =
            leafReplacer.indirect.apply(conversionExpr, i);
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

  /// The extractor op for structures.
  Value createExtract(Location loc, Value operand, int64_t index) {
    return StructExtractOp::create(builder, loc, operand,
                                   builder.getIndexAttr(index));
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
    // If we don't know the size of the array there's nothing to do.
    if (!containerTy.getResolvedSize())
      return false;

    // Don't decompose big arrays.
    if (containerTy.getResolvedSize() > maxNumElements)
      return false;

    for (Operation *user : alloc->getUsers()) {
      if (POP::isVolatileAccess(user))
        return false;

      // If the user is something which actually expects the full structure like
      // a call then we cannot perform the optimization.
      if (!isa<POP::ArrayGEPOp, POP::StoreOp, POP::LoadOp, DebugInfo::ValueOp,
               StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(user))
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

        if (!areAllDerivedUsersSafeToPromote(gep, layout))
          return false;
      }
    }

    return true;
  }

  /// Allocate the scalar stack allocations which replace the single array
  /// allocation.
  void createScalarAllocs() {
    int64_t numElems = *containerTy.getResolvedSize();
    newAllocas.reserve(numElems);

    Type elem = containerTy.getElementType();
    auto asPtr = PointerType::get(
        elem, cast<PointerType>(alloc.getResult().getType()).getAddressSpace());
    for (int64_t i = 0; i < numElems; ++i) {
      Value v = StackAllocationOp::create(builder, alloc.getLoc(), asPtr,
                                          /*count=*/1, alloc.getAlignmentAttr(),
                                          alloc.getMarkedLifetimes());
      newAllocas.push_back(v);
    }
  }

  /// Create the array specific element extractor op.
  Value createExtract(mlir::Location loc, Value operand, int64_t index) {
    return POP::ArrayGetOp::create(builder, loc, operand,
                                   builder.getIndexAttr(index));
  }

  /// Handle the array specific ops.
  void replaceUserImpl(Operation *user,
                       SmallVectorImpl<Operation *> &toDelete) {
    if (auto gep = dyn_cast<ArrayGEPOp>(user)) {
      std::optional<int64_t> index = matchConstantIndex(gep.getIndex());
      gep.replaceAllUsesWith(newAllocas[*index]);
    } else if (auto load = dyn_cast<POP::LoadOp>(user)) {
      // Store each load in its index in the array, using the fact that C++ will
      // make value null by default.
      SmallVector<Value> loadedVals(newAllocas.size());

      // Get the load for the given index in the aggregate or create a load to
      // the equivalent scalar.
      auto getOrCreateLoad = [&](uint64_t index) {
        Value newVal = loadedVals[index];
        if (!newVal) {
          newVal =
              POP::LoadOp::create(builder, load.getLoc(), newAllocas[index]);
          loadedVals[index] = newVal;
        }
        return newVal;
      };

      int64_t sizeOfArray = *containerTy.getResolvedSize();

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

          gep.replaceAllUsesWith(newAllocas[*index]);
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
        for (size_t i = 0; i < newAllocas.size(); ++i)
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
      for (auto [i, newAlloc] : llvm::enumerate(newAllocas)) {
        ErrorOr<DebugInfo::DIExprAttr> newConversionExpr =
            leafReplacer.indirect.apply(conversionExpr, i);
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
               StructGEPOp, StackAllocLifetimeStartOp, StackAllocLifetimeEndOp>(
              user))
        return false;

      // An access on the slot itself names its first element, so it is held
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
        if (!areAllDerivedUsersSafeToPromote(user->getResult(0), layout))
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
            if (!areAllDerivedUsersSafeToPromote(user->getResult(0), layout))
              return false;
          } else {
            return false;
          }
        }
      }
    }

    return true;
  }

  /// Allocate the scalar stack allocations which replace the single array
  /// allocation.
  void createScalarAllocs() {
    // The allocation is the aggregate in this case.
    int64_t numElems = cast<IntegerAttr>(alloc.getCount()).getInt();
    newAllocas.reserve(numElems);

    auto ptr = cast<PointerType>(alloc.getResult().getType());
    for (int64_t i = 0; i < numElems; ++i) {
      Value v = StackAllocationOp::create(builder, alloc.getLoc(), ptr,
                                          /*count=*/1, alloc.getAlignmentAttr(),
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
      offset.replaceAllUsesWith(newAllocas[*index]);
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

    getOperation()->walk([&](StackAllocationOp alloc) {
      // Skip non singleton stack allocations.
      auto count = dyn_cast<IntegerAttr>(alloc.getCount());
      if (!count)
        return;

      size_t numElems = count.getInt();

      // We won't try to decompose large stack allocations.
      if (numElems > maxNumElements)
        return;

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
          return;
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
    });

    // Delete the ops which are no longer used.
    numReplacedAllocs += toDelete.size();
    for (Operation *op : toDelete)
      op->erase();
  }

  // Control-flow is not modified.
  markAnalysesPreserved<HLCF::CFGAnalysis>();
}
