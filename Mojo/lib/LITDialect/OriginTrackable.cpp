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
// This file defines logic that reasons about value and memory object origins:
// what an operation defines and consumes.
//
//===----------------------------------------------------------------------===//

#include "Mojo/LITDialect/OriginTrackable.h"
#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/ParameterEvaluator.h"
#include "Mojo/LITDialect/LITOps.h"
#include "Mojo/LITDialect/LITUtils.h"
#include "Mojo/LITDialect/SpecialFunctions.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Support/DebugInfoDialect/IR/DebugInfoOps.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace M;
using namespace KGEN;
using namespace LIT;

/// Return true if the specified MLIR type is obviously a trivial register type.
static bool isTypeObviouslyTrivial(Type type) {
  return isa<KGEN::NoneType, IntegerType, RefType>(type);
}

/// Collect interior origins defined by `userResultType` into
/// `interiorOriginsDefined`. Subtree origins (~a) are modeled as a synthetic
/// interior origin for the same analysis.
static void collectInteriorOriginsDefinedByType(
    Type userResultType, CachedOriginFinder &originFinder,
    SmallVectorImpl<InteriorOriginAttr> &interiorOriginsDefined) {
  for (TypedAttr origin : originFinder.findOriginsIn({userResultType})) {
    // Given a def of something with an "a.list["x"].second.field["y"].z"
    // origin, this reports the "x" and "y" interior origins.
    forEachInteriorOrigin(origin, [&](InteriorOriginAttr interior) {
      interiorOriginsDefined.push_back(interior);
    });
  }
}

bool LIT::typeMentionsInteriorOrigins(Type type,
                                      CachedOriginFinder &originFinder) {
  return llvm::any_of(originFinder.findOriginsIn({type}), [](TypedAttr origin) {
    bool mentions = false;
    forEachInteriorOrigin(origin, [&](InteriorOriginAttr) { mentions = true; });
    return mentions;
  });
}

// Strip sugar that does not affect whether two access paths overlap.
static TypedAttr normalizeAccessOrigin(TypedAttr origin) {
  auto result = OriginMutCastAttr::strip(getCanonicalAttr(origin));
  assert((!sugarIsa<AnyOriginAttr, OriginUnionAttr, OriginSubtreeAttr,
                    InteriorOriginAttr>(result) &&
          "unsupported origin in an access specification"));
  return result;
}

// Return whether `origin` is contained within `root`, accounting for
// projections. `isSpecialized` allows post-substitution unions and AnyOrigin.
static bool isOriginWithinImpl(TypedAttr origin, TypedAttr root,
                               bool isSpecialized) {
  if (isSpecialized) {
    origin = OriginType::stripMutCastAndRebind(origin);
    root = OriginType::stripMutCastAndRebind(root);
    // Substitution can materialize an interior origin even though access
    // specifications cannot spell one. Treat identical opaque origins as
    // equal, but do not reason about containment through them.
    if (origin == root)
      return true;
    if (auto unionAttr = sugarDynCast<OriginUnionAttr>(origin))
      return llvm::all_of(unionAttr.getOperands(), [&](TypedAttr element) {
        return isOriginWithinImpl(element, root, isSpecialized);
      });
    if (auto unionAttr = sugarDynCast<OriginUnionAttr>(root))
      return llvm::any_of(unionAttr.getOperands(), [&](TypedAttr element) {
        return isOriginWithinImpl(origin, element, isSpecialized);
      });
    if (sugarIsa<AnyOriginAttr, OriginSubtreeAttr, InteriorOriginAttr>(
            origin) ||
        sugarIsa<AnyOriginAttr, OriginSubtreeAttr, InteriorOriginAttr>(root))
      return false;
  } else {
    origin = normalizeAccessOrigin(origin);
    root = normalizeAccessOrigin(root);
  }
  if (origin == root)
    return true;

  // Walk from a projection toward its enclosing origin.
  if (TypedAttr base = OriginType::getProjectionBase(origin))
    return isOriginWithinImpl(base, root, isSpecialized);
  return false;
}

bool LIT::isUnspecializedOriginWithin(TypedAttr origin, TypedAttr root) {
  return isOriginWithinImpl(origin, root, /*isSpecialized=*/false);
}

// Return whether `origin` is contained in `root` after specialization.
//
// Source access specifications cannot name unions or AnyOrigin, but generic
// substitution can produce them. A union is contained only when each element
// is contained; a root union contains an origin when any element contains it.
bool LIT::isSpecializedOriginWithin(TypedAttr origin, TypedAttr root) {
  return isOriginWithinImpl(origin, root, /*isSpecialized=*/true);
}

ImplicitOriginRefAttr LIT::getImplicitAccessRoot(TypedAttr origin) {
  origin = OriginType::stripMutCastAndRebind(origin);
  while (TypedAttr base = OriginType::getProjectionBase(origin)) {
    origin = base;
    origin = OriginType::stripMutCastAndRebind(origin);
  }
  return dyn_cast<ImplicitOriginRefAttr>(origin);
}

/// Walk from the accessed storage to its root, keeping the projections in
/// leaf-to-root order. Mutability belongs to the access, not the path: an
/// immutable view of `x.field` still identifies the same storage.
OriginPath::OriginPath(TypedAttr origin) {
  while (true) {
    origin = OriginType::stripMutCastAndRebind(getCanonicalAttr(origin));
    if (auto field = dyn_cast<OriginFieldAttr>(origin)) {
      projections.push_back({Projection::Field, field.getField()});
      origin = field.getBase();
    } else if (auto element = dyn_cast<OriginElementAttr>(origin)) {
      projections.push_back(
          {Projection::Element, getCanonicalAttr(element.getIndex())});
      origin = element.getBase();
    } else if (auto interior = dyn_cast<InteriorOriginAttr>(origin)) {
      projections.push_back({Projection::Interior, interior.getUserName()});
      origin = interior.getBase();
    } else if (auto subtree = dyn_cast<OriginSubtreeAttr>(origin)) {
      // A subtree covers every descendant of its base, not just the
      // projections we have seen so far. For example, `x.field.subtree`
      // overlaps any access under `x.field` but leaves `x.other` alone.
      projections.clear();
      origin = subtree.getBase();
    } else {
      root = origin;
      return;
    }
  }
}

/// Compare paths under one root. The caller decides whether different roots
/// can alias. Stop when either path ends: access to `x.field` also covers
/// `x.field.member`, even though their paths have different lengths.
bool OriginPath::mayOverlap(const OriginPath &other, Comparison comparison,
                            TypedAttr *disjointIf) const {
  if (root != other.root)
    return false;

  TypedAttr disjoint;
  for (auto [a, b] : llvm::zip(llvm::reverse(projections),
                               llvm::reverse(other.projections))) {
    // Calls can distinguish `x["first"]` from `x["second"]`, but invalidation
    // must account for the shared owner. Stop comparing at that boundary.
    if (comparison == Comparison::Invalidation &&
        (a.kind != b.kind || a.kind == Projection::Interior))
      break;
    if (a.kind != b.kind)
      return false;
    if (a.value == b.value)
      continue;
    if (a.kind != Projection::Element ||
        (ParameterAttr::isSimpleConstant(a.value) &&
         ParameterAttr::isSimpleConstant(b.value)))
      return false;

    // t[i][j] and t[k][l] are disjoint when i != k OR j != l.
    if (disjointIf) {
      TypedAttr unequal = ParamOperatorAttr::getNE(a.value, b.value);
      disjoint = disjoint ? ParamOperatorAttr::get(POC::Or, disjoint, unequal)
                          : unequal;
    }
  }
  if (disjointIf)
    *disjointIf = disjoint;
  return true;
}

bool LIT::originsOverlap(
    TypedAttr lhs, TypedAttr rhs,
    llvm::function_ref<bool(TypedAttr, TypedAttr)> rootsMayOverlap) {
  OriginPath a(lhs), b(rhs);
  // When a projection has a union base, conservatively compare its members
  // without the outer projection.
  if (auto origins = dyn_cast<OriginUnionAttr>(a.getRoot()))
    return llvm::any_of(origins.getOperands(), [&](TypedAttr member) {
      return originsOverlap(member, rhs, rootsMayOverlap);
    });
  if (auto origins = dyn_cast<OriginUnionAttr>(b.getRoot()))
    return llvm::any_of(origins.getOperands(), [&](TypedAttr member) {
      return originsOverlap(lhs, member, rootsMayOverlap);
    });

  if (a.getRoot() != b.getRoot() || isa<AnyOriginAttr>(a.getRoot()))
    return !rootsMayOverlap || rootsMayOverlap(a.getRoot(), b.getRoot());
  return a.mayOverlap(b, OriginPath::Comparison::Invalidation);
}

//===----------------------------------------------------------------------===//
// EffectiveCallAccesses
//===----------------------------------------------------------------------===//

namespace {
struct OriginSubstitutor : IndexParameterReplacer<OriginSubstitutor> {
  Type tryReplace(Type, size_t) { return {}; }
  Attribute tryReplace(Attribute attr, size_t depth) {
    if (auto ref = dyn_cast<ImplicitOriginRefAttr>(attr);
        ref && ref.getDepth() == depth)
      return values[ref.getIndex()];
    return {};
  }
  ArrayRef<TypedAttr> values;
};

} // namespace

EffectiveCallAccesses::EffectiveCallAccesses(Operation &call,
                                             CachedOriginFinder &originFinder,
                                             FuncType formal) {
  FnTypeGeneratorType signature = getCalleeType(&call);
  ValueRange arguments = getCalleeArguments(&call);
  ArrayRef<TypedAttr> implicitOrigins = getCallImplicitOrigins(&call);
  refinedArgumentStorage.resize(signature.getNumArguments());

  OriginSubstitutor substitutor;
  substitutor.values = implicitOrigins;

  // Access metadata uses signature index references. Resolve them to the
  // caller origins supplied by this call.
  auto specializeOrigin = [&](TypedAttr origin) {
    return cast<TypedAttr>(substitutor.replace(Attribute(origin)));
  };

  auto accessSets = signature.getFnOriginMetadata().getAccessSets();
  NestedOriginAccess nestedOriginAccess =
      signature.getFnOriginMetadata().getNestedOriginAccess();

  // The bound type describes the aggregate effect. Exclusivity additionally
  // needs to know which argument supplied each grant before roots merged.
  SmallVector<llvm::SmallMapVector<TypedAttr, TypedAttr, 2>, 0> embedded;
  if (!accessSets.empty()) {
    ParameterEvaluator evaluator;
    if (formal) {
      auto symbol =
          FuncSymbolGenerator::dynCast(cast<CallOp>(call).getCallee());
      for (TypedAttr param : symbol.getFuncSymbol().getParamValues())
        evaluator.appendIndexBinding(param);
    }
    embedded.resize(arguments.size());
    auto record = [&](size_t index, TypedAttr origin, OriginAccessSetAttr set) {
      if (index >= arguments.size())
        return;
      // Merge paths within one argument, but keep distinct arguments
      // separate so that exclusivity checking can compare them.
      auto add = [&](TypedAttr grant) {
        auto root = getCanonicalAttr(OriginType::stripMutCastAndRebind(grant));
        auto &current = embedded[index][root];
        if (!current || OriginType::isMutableKnown(grant, true))
          current = grant;
      };
      if (set) {
        for (TypedAttr grant : set.getAccesses())
          add(grant);
      } else if (nestedOriginAccess != NestedOriginAccess::ReadNone) {
        if (nestedOriginAccess == NestedOriginAccess::ReadOnly)
          origin = OriginMutCastAttr::get(origin, false);
        add(origin);
      }
    };
    if (failed(visitBoundOriginAccesses(formal ? formal : signature.getBody(),
                                        formal ? &evaluator : nullptr, 0,
                                        record)))
      embedded.clear();
  }

  auto addAccess = [&](TypedAttr formalOrigin, TypedAttr origin,
                       size_t argumentIndex, Value value,
                       bool isArgumentOrigin) {
    processOriginUnionElts(origin, [&](TypedAttr element) {
      accesses.push_back(
          {formalOrigin, element, isArgumentOrigin, argumentIndex, value});
    });
  };

  // Derive the default storage and embedded-origin accesses for one operand
  // from its convention and value type.
  auto addValueAccesses = [&](Value value, size_t argumentIndex,
                              ArgConvention convention) {
    auto refType = dyn_cast<RefType>(value.getType());
    if (convention == ArgConvention::ByRefResult ||
        convention == ArgConvention::ByRefError) {
      assert(refType && "result argument must have reference type");
      addAccess(refType.getOrigin(), refType.getOrigin(), argumentIndex, value,
                /*isArgumentOrigin=*/true);
      return;
    }

    // The argument's storage and origins embedded in its value are orthogonal.
    // Model the storage directly before stripping its ABI reference wrapper.
    if (refType && hasAddress(convention)) {
      TypedAttr origin = refType.getOrigin();
      TypedAttr formalOrigin = origin;
      if (auto ref = dyn_cast<RefType>(signature.getArgument(argumentIndex)))
        formalOrigin = ref.getOrigin();
      if (convention == ArgConvention::Ref ||
          convention == ArgConvention::ImmMem ||
          convention == ArgConvention::PackImmMem ||
          convention == ArgConvention::PackMut)
        origin = OriginMutCastAttr::get(origin, false);
      refinedArgumentStorage[argumentIndex] =
          llvm::any_of(accessSets, [&](OriginAccessSetAttr set) {
            return isEqualCanon(set.getRoot(), formalOrigin);
          });
      if (!refinedArgumentStorage[argumentIndex])
        addAccess(formalOrigin, origin, argumentIndex, value,
                  /*isArgumentOrigin=*/true);
    }

    if (!embedded.empty() && !signature.isAnyVarArg(argumentIndex)) {
      for (auto [root, grant] : embedded[argumentIndex])
        addAccess(grant, specializeOrigin(grant), argumentIndex, value,
                  /*isArgumentOrigin=*/false);
      return;
    }
    Type nestedType = refType && hasAddress(convention)
                          ? refType.getElementType()
                          : value.getType();
    for (TypedAttr origin : originFinder.findOriginsIn(nestedType)) {
      if (nestedOriginAccess == NestedOriginAccess::ReadNone)
        continue;
      TypedAttr formalOrigin = origin;
      if ((isa<RefPackType>(value.getType()) &&
           convention != ArgConvention::Mut) ||
          nestedOriginAccess == NestedOriginAccess::ReadOnly)
        origin = OriginMutCastAttr::get(origin, false);
      addAccess(formalOrigin, origin, argumentIndex, value,
                /*isArgumentOrigin=*/false);
    }
  };

  // Collect defaults from fixed arguments and each decoded variadic element.
  // The variadic container itself is immutable storage owned by the call.
  for (auto [argumentIndex, argument] : llvm::enumerate(arguments)) {
    ArgConvention convention = signature.getArgConvention(argumentIndex);
    if (!signature.isPack(argumentIndex) &&
        !signature.isPosVarArg(argumentIndex)) {
      argument = RefImmutOp::stripRebinds(argument);
      addValueAccesses(argument, argumentIndex, convention);
      continue;
    }

    convention = signature.getVariadicConvention(argumentIndex);
    TypedAttr extraOrigin;
    for (Value element : OriginTrackable::decodeIndividualVariadicArguments(
             argument, extraOrigin))
      addValueAccesses(RefImmutOp::stripRebinds(element), argumentIndex,
                       convention);

    Value container = RefImmutOp::stripRebinds(argument);
    if (auto refType = dyn_cast<RefType>(container.getType()))
      addAccess(refType.getOrigin(),
                OriginMutCastAttr::get(refType.getOrigin(), false),
                argumentIndex, container, /*isArgumentOrigin=*/true);
  }

  // Storage is independent of embedded origins, even when both bind to
  // the same caller storage.
  for (auto [index, argument] : llvm::enumerate(arguments)) {
    if (!refinedArgumentStorage[index])
      continue;
    auto root = cast<RefType>(signature.getArgument(index)).getOrigin();
    for (auto set : accessSets)
      if (isEqualCanon(set.getRoot(), root))
        for (TypedAttr grant : set.getAccesses())
          addAccess(grant, specializeOrigin(grant), index, argument,
                    /*isArgumentOrigin=*/true);
  }
}

//===----------------------------------------------------------------------===//
// OriginTrackable
//===----------------------------------------------------------------------===//

OriginTrackable::OriginTrackable(Value v) {
  if (!v) // Null value isn't tracked.
    return;

  // VarDeclOp is uninit and ends that way.
  if (auto varDecl = v.getDefiningOp<VarDeclOp>()) {
    // Implicit temporaries get names like "*anonymous", don't print that!
    if (varDecl.getKind() == VarDeclKind::Synthesized)
      name = StringAttr::get(v.getContext(), "(expression temporary)");
    else
      name = varDecl.getNameAttr();
    isIndirect = true;
    startsUninit = true;
    endInitState = EndsUninit;

    // If this is a vardecl shadow of a register passable 'out' argument, then
    // the value is treated as if its whole-object bit is live on entry.  This
    // allows it to be fieldwise assigned.
    if (varDecl.getKind() == VarDeclKind::InitOutArg)
      isFullObjectLiveOnEntry = true;
    return;
  }

  if (v.getDefiningOp<LoadConsumeOp>() ||
      v.getDefiningOp<ParamMaterializeOp>()) {
    name = StringAttr::get(v.getContext(), "(anonymous value)");
    isIndirect = false;
    startsUninit = true;
    endInitState = EndsUninit;
    return;
  }

  // The lit.ref.from_pointer op takes an origin-tracked reference.  We
  // unconditionally model this as same liveness on entry to the function as on
  // exit, because some control flow paths may never execute the operation.
  //
  // When the op is executed to take ownership of the raw pointer,
  // CheckLifetimes will notice its actual effect: if it is init on entry and
  // uninit on exit, CheckLifetimes will ensure the value gets consumed or
  // destroyed.
  if (auto refFromPtr = v.getDefiningOp<RefFromPointerOp>()) {
    name = refFromPtr.getNameAttr();
    isIndirect = true;
    // The operation's start state describes the path where it executes. At
    // function boundaries this reference must have its end state, since some
    // paths may skip the operation entirely.
    bool isUninitAtFunctionBoundary = refFromPtr.getEndUninit();
    startsUninit = isUninitAtFunctionBoundary;
    endInitState = isUninitAtFunctionBoundary ? EndsUninit : EndsInit;
    return;
  }

  // __unsafe_assume_referent_lifetime takes a !lit.ref and returns one
  // with changed ownership settings.
  if (auto assume = v.getDefiningOp<RefAssumeReferentLifetimeOp>()) {
    name = assume.getNameAttr();
    isIndirect = true;
    // On paths that skip the op, the synthetic entry state satisfies the
    // normal return requirement without accessing the storage.
    startsUninit = assume.getMode() == ReferentLifetimeMode::TakeOwnership;
    switch (assume.getMode()) {
    case ReferentLifetimeMode::Initialize:
      endInitState = EndsInit;
      break;
    case ReferentLifetimeMode::InitializeOnSuccess:
      endInitState = InitOnNormal;
      break;
    case ReferentLifetimeMode::TakeOwnership:
      endInitState = EndsUninit;
      break;
    }
    return;
  }

  // This is a horrible hack for the REPL. :-(
  if (auto refFromPtr = v.getDefiningOp<RefFromPointerREPLOp>()) {
    name = refFromPtr.getNameAttr();
    isIndirect = true;
    startsUninit = true;
    endInitState = InitOnNormal;
    return;
  }

  /// Owned results of function calls are tracked as being initialized when
  /// defined but needing to be destroyed by the end of function.
  if (OpResult res = dyn_cast<OpResult>(v)) {
    // We have several different common cases, including:
    // 1) a trivial MLIR type that doesn't matter, or a register passable
    //    trivial type that we can track it for convenience.
    // 2) an non-trivial register passable (e.g. Arc) which we need to track
    //    as being defined by the call and needing to be consumed before the
    //    function exit.
    // 3) a ref-result type, which is tracked by origin tracking but isn't
    //    owned.  We don't (and can't) track this, but CheckLifetimes will
    //    notice the origin it contains.

    // If this is a ref result (#3) or a raw !lit.ref returned with
    // __mlir_type, we *can't* track it as an owned result, because this
    // doesn't own the value!
    if (isTypeObviouslyTrivial(v.getType()))
      return;

    if (isa<KGENCallOpInterface, LIT::CallIndirectOp>(res.getOwner())) {
      // Otherwise we tell CheckLifetimes to track it because it is either an
      // owned register result or it doesn't matter because it is trivial.
      name = StringAttr::get(v.getContext(), "(call result)");
      isIndirect = false;
      startsUninit = true;
      endInitState = EndsUninit;
      return;
    }

    // Structured regions can yield owned values.
    if (isa<HLCF::IfOp, HLCF::ComptimeIfOp, AccessScopeOp>(res.getOwner())) {
      name = StringAttr::get(v.getContext(), isa<AccessScopeOp>(res.getOwner())
                                                 ? "(access scope result)"
                                                 : "(if result)");
      isIndirect = false;
      startsUninit = true;
      endInitState = EndsUninit;
      return;
    }

    // Otherwise, some other unknown op result.
    return;
  }

  // If this is a function argument, check to see what ownership it has.
  auto bbArg = dyn_cast<BlockArgument>(v);
  if (!bbArg || !bbArg.getOwner())
    return;
  FnTypeGeneratorType signature;
  bool isInit = false;
  if (auto func = dyn_cast<FnOp>(bbArg.getOwner()->getParentOp())) {
    signature = func.getFuncTypeGenerator();
    isInit = func.getSpecialFunctionInfo().isInitializer();
  }
  if (!signature)
    return;

  unsigned argIdx = bbArg.getArgNumber();
  switch (signature.getArgConvention(argIdx)) {
  case ArgConvention::Unresolved:
    llvm_unreachable("unresolved convention in a resolved signature");
  case ArgConvention::ImmReg:
    // This is immutable so don't need to be tracked.
    return;

  case ArgConvention::ImmMem:
  case ArgConvention::Mut:
  case ArgConvention::MutRef:
  case ArgConvention::Ref:
  case ArgConvention::PackImmMem:
  case ArgConvention::PackMut:
    isIndirect = true;
    startsUninit = false;
    endInitState = EndsInit;
    break;

  case ArgConvention::DeinitReg:
  case ArgConvention::OwnedReg:
    isIndirect = false;
    startsUninit = false;
    endInitState = EndsUninit;
    break;
  case ArgConvention::OwnedMem:
  case ArgConvention::DeinitMem:
  case ArgConvention::PackOwnedMem:
    isIndirect = true;
    startsUninit = false;
    endInitState = EndsUninit;
    break;
  case ArgConvention::ByRefResult:
    isIndirect = true;
    startsUninit = true;
    endInitState = InitOnNormal;

    // Initializers allow member-wise initialization of 'self' to construct a
    // full value.
    if (isInit)
      isFullObjectLiveOnEntry = true;
    break;
  case ArgConvention::ByRefError:
    isIndirect = true;
    startsUninit = true;
    endInitState = InitOnError;
    break;
  }

  name = signature.getArgName(argIdx);
  if (name.empty()) {
    name = StringAttr::get(v.getContext(), "(positional-only argument # " +
                                               Twine(argIdx) + ")");
  }
}

/// This constructor checks to see if the value is trackable or a field of a
/// trackable.  If so it identifies the underlying object being referenced. If
/// not, this returns a null value.
Value OriginTrackable::findUnderlyingValueFromField(Value value) {
  // If there are any GEP operations into the struct, dig through them.
  bool hadGEP = false;

  while (true) {
    if (auto structGER = value.getDefiningOp<RefStructGEROp>()) {
      hadGEP = true;
      value = structGER.getContainer();
    } else if (auto unionCast = value.getDefiningOp<RefUnionCastOp>()) {
      // The cast aliases the whole union, so it is not a field projection.
      value = unionCast.getContainer();
    } else if (auto rebindOp = value.getDefiningOp<RebindOp>()) {
      value = rebindOp.getOperand();
    } else if (auto immut = value.getDefiningOp<RefImmutOp>()) {
      value = immut.getOperand();
    } else if (auto upcast = value.getDefiningOp<RefUpcastOp>()) {
      value = upcast.getOperand();
    } else {
      break;
    }
  }

  // Check if there is a base value.
  OriginTrackable result(value);
  // If we had a GEP of this value but it doesn't have indirect storage, then
  // we aren't actually tracking the pointers off this value field sensitively,
  // so we can't be confident about what is going on with it.
  if (!result || (hadGEP && !result.isIndirect))
    return Value();
  // Otherwise, use whatever we found.
  return value;
}

//===----------------------------------------------------------------------===//
// OperationValueEffects
//===----------------------------------------------------------------------===//

/// This is a helper for `OperationEffects::analyze` split out since calls are
/// so interesting.
void OperationEffects::analyzeCallOp(Operation &op) {
  isCall = !isa<CreateFuncPtrOp>(op);

  FuncType signature;
  OperandRange callArguments = op.getOperands();
  ArrayRef<ArgConvention> conventions;

  if (auto directCall = dyn_cast<KGENCallOpInterface>(op)) {
    // These all have the callee as a parameter, not operand.
    signature = directCall.getCalleeType().getBody();
    conventions = signature.getArgConventions().drop_back(
        signature.getNumAsyncReturnSlots());

    // CreateFuncPtrOp only references the callee and binds no arguments.
    if (isa<CreateFuncPtrOp>(op))
      conventions = {};

    assert(conventions.size() == op.getNumOperands());
  } else {
    // Otherwise must be a call indirect.
    signature = cast<LIT::CallIndirectOp>(op).getCallee().getType().getBody();
    conventions = signature.getArgConventions();

    // We use the callee value, and process the rest as operands.
    operands.push_back({op.getOperand(0), OperandEffect::regUse});
    assert(conventions.size() == op.getNumOperands() - 1);
    callArguments = callArguments.drop_front();
  }

  // EffectiveCallAccesses applies this decorator to argument accesses below.
  // Apply it separately to captures when adding them at the end.
  auto originMetadata = cast<FnOriginMetadataAttr>(signature.getMetadata());
  NestedOriginAccess nestedOriginAccess =
      originMetadata.getNestedOriginAccess();
  auto accessSets = originMetadata.getAccessSets();
  bool hasAccessRefinements = !accessSets.empty();

  // Translate conventions into their direct value effects. Access contracts
  // may later narrow borrowed memory effects.
  auto getOperandEffectForConvention =
      [&](ArgConvention conv) -> OperandEffect {
    switch (conv) {
    case ArgConvention::Unresolved:
      llvm_unreachable("unresolved convention in a resolved signature");
    case ArgConvention::DeinitReg:
    case ArgConvention::OwnedReg:
      return OperandEffect::regConsume;
    case ArgConvention::OwnedMem:
    case ArgConvention::DeinitMem:
    case ArgConvention::PackOwnedMem:
      return OperandEffect::memConsume;
    case ArgConvention::ImmReg:
      return OperandEffect::regUse;
    case ArgConvention::ImmMem:
    case ArgConvention::PackImmMem:
    case ArgConvention::PackMut:
      return OperandEffect::memLoad;
    case ArgConvention::Mut:
    case ArgConvention::MutRef:
      return OperandEffect::memMut;
    case ArgConvention::Ref:
      // The `ref` convention promises not to mutate the borrowed value,
      // regardless of the mutability of its origin.
      return OperandEffect::memLoad;
    case ArgConvention::ByRefError:
    case ArgConvention::ByRefResult:
      return OperandEffect::memStoreOwned;
    }
    llvm_unreachable("invalid input convention");
  };

  auto addArgument = [&](Value arg, ArgConvention conv,
                         bool forceOperandEffect = false,
                         bool skipOriginEffects = false) {
    auto effect = getOperandEffectForConvention(conv);

    // Refined access sets model borrowed memory precisely below. Ownership,
    // result storage, register passing, and variadic elements remain properties
    // of the argument convention.
    if (hasAccessRefinements && !forceOperandEffect &&
        (effect == OperandEffect::memLoad || effect == OperandEffect::memMut))
      return;
    operands.push_back({arg, effect});

    if (hasAccessRefinements || skipOriginEffects)
      return;

    // Result arguments are returned, not accessed, so they do not conflict
    // with the inputs.
    if (conv == ArgConvention::ByRefResult || conv == ArgConvention::ByRefError)
      return;

    // In addition to the direct storage effect, a callee may access origins
    // embedded in the argument type.
    Type argType = RefType::stripRefConvention(arg.getType(), conv);
    for (TypedAttr origin : originFinder.findOriginsIn({argType})) {
      if (nestedOriginAccess == NestedOriginAccess::ReadNone)
        continue;
      if (nestedOriginAccess == NestedOriginAccess::ReadOnly)
        origin = OriginMutCastAttr::get(origin, false);
      origins.push_back({origin, arg});
    }
  };

  // Find the actual result type of the call.  We can't pick this up from the
  // signature type with getUserResultType because that won't have implicit
  // origins substituted in.
  // TODO(remove implicit origins)!
  assert(op.getNumResults() == 1);
  Type userResultType = op.getResult(0).getType();

  for (auto [idx, arg, convention] :
       llvm::enumerate(callArguments, conventions)) {

    if (convention == ArgConvention::ByRefResult)
      userResultType = cast<RefType>(arg.getType()).getElementType();

    // If this is VariadicList/VariadicPack, dig out the original arguments so
    // we can model owned arguments correctly. This provides two benefits:
    //   1) given "direct" access information, it allows us to model 'owned'
    //      argument conventions which consume the operand, something origin
    //      accesses cannot model (because it requires field sensitivity).
    //   2) it allows us to reason about the varargs uses field-sensitively,
    //      e.g. you can pass `a.x` through varargs and `a.y` through a 'mut'
    //      without the compiler imagining a conflict on "a" just like other
    //      arguments.
    // TODO: It would be nice to handle more fine grain effects in a general way
    // on calls.  This is a hack.
    // TODO(field-sensitive origins): remove this hack.
    // TODO: This should be removed. This is disabled for packs passed by-ref
    // when they are owned.
    if ((signature.isPack(idx) || signature.isPosVarArg(idx)) &&
        // Thunks can directly forward pack arguments, but we don't need to
        // model them.
        !isa<BlockArgument>(arg)) {

      ArgConvention argConvention = signature.getVariadicConvention(idx);

      // Find all the references getting passed into the list/pack so we can
      // process them individually.
      TypedAttr extraOrigin;
      for (auto elt : OriginTrackable::decodeIndividualVariadicArguments(
               arg, extraOrigin)) {
        // Check for a plain reference first: canonicalizing its type walks
        // the origin union of every element, which is O(N^2) for N elements.
        auto refPackType = sugarDynCast<RefPackType>(elt.getType());
        if (!refPackType) {
          addArgument(elt, argConvention, /*forceOperandEffect=*/true);
          continue;
        }
        // An unpacked pack is a register value. Its accesses are the origins
        // in its type. The element convention of the callee decides if they
        // are mutated. A `mut` pack of the caller can go into a `read` pack.
        operands.push_back({elt, OperandEffect::regUse});
        if (!hasAccessRefinements &&
            nestedOriginAccess != NestedOriginAccess::ReadNone) {
          for (TypedAttr origin : originFinder.findOriginsIn({refPackType})) {
            if (nestedOriginAccess == NestedOriginAccess::ReadOnly ||
                argConvention != ArgConvention::Mut)
              origin = OriginMutCastAttr::get(origin, false);
            origins.push_back({origin, elt});
          }
        }
      }

      // This hack makes sure we extend the lifetime of the VarDecl containing
      // the variadic list. VariadicList itself should capture the origin.
      if (extraOrigin)
        origins.push_back({extraOrigin, arg});

      // Also add the list/pack itself so the VariadicList/VariadicPack
      // doesn't get destroyed too early.  We already handled all the
      // individual elements, so don't redundantly process them.  Doing so is
      // a problem for owned operands.
      addArgument(arg, convention, /*forceOperandEffect=*/true,
                  /*skipOriginEffects=*/true);
      continue;
    }

    addArgument(arg, convention);
  }

  // Access contracts refine borrowed argument storage and origins embedded in
  // argument types. A `none` access produces no entry, so it neither requires
  // initialized memory nor extends its lifetime.
  if (!isa<CreateFuncPtrOp>(op) && hasAccessRefinements) {
    EffectiveCallAccesses effectiveAccesses(op, originFinder);
    for (const EffectiveCallAccess &access : effectiveAccesses.getAccesses()) {
      auto effect = getOperandEffectForConvention(
          signature.getArgConvention(access.argumentIndex));

      // Variadic access specifications are not allowed. Preserve the decoded
      // element values above because they retain more direct provenance than
      // the canonical values used by EffectiveCallAccesses.
      if (access.isArgumentOrigin &&
          (signature.isPack(access.argumentIndex) ||
           signature.isPosVarArg(access.argumentIndex)))
        continue;

      // Consuming and result arguments model their storage through the
      // operand effect. Their nested origins are still ordinary call
      // accesses.
      if (access.isArgumentOrigin && (effect == OperandEffect::memConsume ||
                                      effect == OperandEffect::memStoreOwned))
        continue;

      // Preserve direct value provenance for a whole-argument access. This is
      // important for partially initialized values and variadic elements.
      // Projected origins use origin effects to retain their precision.
      bool isProjectedArgumentAccess = false;
      Attribute(access.formalOrigin).walk([&](OriginFieldAttr) {
        isProjectedArgumentAccess = true;
      });
      Attribute(access.formalOrigin).walk([&](OriginElementAttr) {
        isProjectedArgumentAccess = true;
      });
      if (access.isArgumentOrigin && !isProjectedArgumentAccess &&
          isa<RefType>(access.value.getType())) {
        auto directEffect = OriginType::isMutableKnown(access.origin, false)
                                ? OperandEffect::memLoad
                                : OperandEffect::memMut;
        if (llvm::none_of(operands, [&](const auto &entry) {
              return entry.first == access.value &&
                     entry.second == directEffect;
            }))
          operands.push_back({access.value, directEffect});
        continue;
      }
      origins.push_back({access.origin, access.value});
    }

    // Generic types do not always expose the enclosing reference origin to
    // origin discovery. Preserve their convention-derived storage access
    // unless an explicit access set replaced it, possibly with `none`.
    for (auto [argumentIndex, argument, convention] :
         llvm::enumerate(callArguments, conventions)) {
      if (effectiveAccesses.isArgumentStorageRefined(argumentIndex) ||
          signature.isPack(argumentIndex) ||
          signature.isPosVarArg(argumentIndex))
        continue;
      auto effect = getOperandEffectForConvention(convention);
      if (effect == OperandEffect::memLoad || effect == OperandEffect::memMut)
        addArgument(argument, convention, /*forceOperandEffect=*/true);
    }
  }

  // The callee may also access origins from its capture set.
  for (TypedAttr origin :
       originFinder.findOriginsIn({}, signature.getCaptureOrigins())) {
    if (nestedOriginAccess == NestedOriginAccess::ReadNone)
      continue;
    if (nestedOriginAccess == NestedOriginAccess::ReadOnly)
      origin = OriginMutCastAttr::get(origin, false);
    origins.push_back({origin, Value()});
  }

  // If the result is defining an owned register value, then we treat this as
  // a definition
  results.push_back(isTypeObviouslyTrivial(op.getResult(0).getType())
                        ? ResultEffect::ignore
                        : ResultEffect::regDefine);

  // If the result of this function is defining an interior origin, then we
  // need to mark the interior origins live.
  //
  // TODO: This marks every interior origin in the call's result type live,
  // including one a type parameter brings in. For example, `List.__getitem__`
  // returns `ref[Self._InteriorOrigin[origin_of(self)]] Self.T`; when `Self.T`
  // is a `Span` into another list, the call also marks that list's interior
  // origin live, though `__getitem__` does not define it. Recording which
  // interior origins the callee's declared result type names, instead of a
  // flag, would avoid that.
  if (signature.getDefinesInteriorOrigins())
    collectInteriorOriginsDefinedByType(userResultType, originFinder,
                                        interiorOriginsDefined);
}

/// This computes the effects that an operation has on any operands and result
/// values. This information is used by both phases of CheckLifetimes.
OverallOpValueEffect OperationEffects::analyze(Operation &op) {
  // Get ready to populate the new fields.
  operands.clear();
  results.clear();
  origins.clear();
  interiorOriginsDefined.clear();
  isCall = false;

  // Debuginfo ops may reference values that aren't fully initialized, so we
  // skip over them.  These indexing operations are handled specially.
  if (isa<RefStructGEROp, RefUnionCastOp, RebindOp, RefImmutOp>(op) ||
      llvm::isa_and_nonnull<DebugInfo::DebugInfoDialect>(op.getDialect())) {
    if (op.getNumResults() == 1)
      results.push_back(ResultEffect::ignore);
    return {};
  }

  /// When all of the operands of an instruction have an effect and they are
  /// in a fixed order, this helper can help specify them.
  auto setOperandEffects = [&](ArrayRef<OperandEffect> operandEffects) {
    assert(operandEffects.size() == op.getNumOperands() &&
           "operand count mismatch");
    for (auto [operand, effect] : llvm::zip(op.getOperands(), operandEffects))
      operands.push_back({operand, effect});
  };

  // RefStore consumes its operand and transfers it into the result.
  if (isa<RefStoreOp>(op)) {
    setOperandEffects(
        {OperandEffect::regConsume, OperandEffect::memStoreOwned});
    return {};
  }

  // Memcpy consumes its operand and transfers it into the result.
  if (isa<MemcpyOp>(op)) {
    setOperandEffects({OperandEffect::memLoad, OperandEffect::memStoreOwned});
    return {};
  }

  // MaterializeInto overwrites the memory using the (materialized) parameter
  // value.
  if (isa<MaterializeIntoOp>(op)) {
    setOperandEffects({OperandEffect::memStoreOwned});
    return {};
  }

  // A load is a use of whatever fields are being referenced.  If this is
  // the /last/ use of a value, emit a destructor of that value.  LoadOps
  // are used to model a /borrow/ of the underlying value, so they don't
  // define a new value.
  if (auto load = dyn_cast<RefLoadOp>(op)) {
    operands.push_back({load.getOperand(), OperandEffect::memLoad});
    results.push_back(ResultEffect::ignore);
    return {};
  }
  if (auto load = dyn_cast<LoadConsumeOp>(op)) {
    operands.push_back({load.getOperand(), OperandEffect::memConsume});
    results.push_back(ResultEffect::regDefine);
    return {};
  }

  if (auto use = dyn_cast<OwnershipUseOp>(op)) {
    auto operandEffect = isa<RefType>(op.getOperand(0).getType())
                             ? OperandEffect::memLoad
                             : OperandEffect::regUse;
    operands.push_back({use.getOperand(), operandEffect});
    return {};
  }

  // These ops consume their operands, struct.create and param.materialize
  // define a result.
  if (isa<ParamMaterializeOp>(op)) {
    for (Value o : op.getOperands())
      operands.push_back({o, OperandEffect::regConsume});
    results.push_back(ResultEffect::regDefine);
    return {};
  }

  // RefFromPointerOp creates a new origin tracked value.  The
  // 'startsUninit' field impacts the execution of the operation (now), not
  // its modeling at start of the function.  We have to assume its liveness
  // at start of function is the same as its liveness at end of function
  // because not all control flow paths will execute the operation.
  if (auto refFromPtr = dyn_cast<RefFromPointerOp>(op)) {
    // Ignore the pointer input.
    ResultEffect resultEffect;
    if (refFromPtr.getStartUninit()) {
      resultEffect = refFromPtr.getEndUninit()
                         ? ResultEffect::memDefineUninitToUninit
                         : ResultEffect::memDefineUninitToInit;
    } else {
      resultEffect = refFromPtr.getEndUninit()
                         ? ResultEffect::memDefineInitToUninit
                         : ResultEffect::memDefineInitToInit;
    }
    results.push_back(resultEffect);
    return {};
  }

  if (auto assume = dyn_cast<RefAssumeReferentLifetimeOp>(op)) {
    // The source supplies an address, not a read of the old pointee.
    results.push_back(assume.getMode() == ReferentLifetimeMode::TakeOwnership
                          ? ResultEffect::memDefineInitToUninit
                          : ResultEffect::memDefineUninitToInit);
    return {};
  }

  // If this is a call, investigate each of the operands along with the
  // argument convention effects.
  if (isa<LIT::CallIndirectOp, KGENCallOpInterface>(op)) {
    analyzeCallOp(op);
    return {};
  }
  // A return consumes all the live-out values from the function.
  if (isa<HLCF::ReturnOp, LIT::ErrorReturnOp, HLCF::UnreachableOp,
          HLCF::YieldOp, AccessYieldOp>(op)) {
    // We always consume the result register - even if it is often trivial.
    for (auto o : op.getOperands())
      operands.push_back({o, OperandEffect::regConsume});

    // Yield doesn't need any special processing, just handling of its operands.
    if (isa<HLCF::YieldOp, AccessYieldOp>(op))
      return {};

    return OverallOpValueEffect::terminatorOp;
  }

  if (auto mark = dyn_cast<OwnershipMarkInitializedOp>(op)) {
    operands.push_back({mark.getOperand(), OperandEffect::memStoreOwned});
    return {};
  }

  if (auto mark = dyn_cast<OwnershipMarkDestroyedOp>(op)) {
    operands.push_back({mark.getOperand(), OperandEffect::memMarkDestroyed});
    return {};
  }

  if (auto mark = dyn_cast<OwnershipMarkConsumedOp>(op)) {
    operands.push_back({mark.getOperand(), OperandEffect::memConsume});
    return {};
  }

  // Debuginfo ops may reference values that aren't fully initialized, so we
  // skip over them.  These indexing operations are handled specially.
  if (auto upcast = dyn_cast<RefUpcastOp>(op)) {
    results.push_back(ResultEffect::ignore);

    // RefUpcastOp can define a subtree origin.  If so, notice this and treat it
    // as a read of the source, which will validate that the source is alive.
    // Otherwise it is a noop.
    collectInteriorOriginsDefinedByType(upcast.getType(), originFinder,
                                        interiorOriginsDefined);
    if (!interiorOriginsDefined.empty())
      operands.push_back({upcast.getOperand(), OperandEffect::memLoad});
    return {};
  }

  // Local control flow ops.
  if (isa<HLCF::BreakOp, HLCF::ContinueOp, LIT::TryRaiseOp,
          HLCF::ComptimeForBreakOp, HLCF::ComptimeForContinueOp,
          HLCF::MatchNextOp>(op))
    return OverallOpValueEffect::localControlFlowOp;

  // Match complete exits the enclosing match (like yield) and may produce
  // match results via its operands.
  if (isa<HLCF::MatchCompleteOp>(op)) {
    for (Value o : op.getOperands())
      operands.push_back({o, OperandEffect::regConsume});
    return OverallOpValueEffect::localControlFlowOp;
  }

  // If-like operations (comptime if). Runtime if/else is HLCF::IfOp below.
  if (isa<HLCF::ComptimeIfOp>(op)) {
    // If-like ops can return owned results.
    for (auto opResult : op.getResults()) {
      auto resultEffect = isTypeObviouslyTrivial(opResult.getType())
                              ? ResultEffect::ignore
                              : ResultEffect::regDefine;
      results.push_back(resultEffect);
    }
    return OverallOpValueEffect::ifLikeOp;
  }

  if (isa<HLCF::IfOp>(op)) {
    // If-like ops can return owned results.
    for (auto opResult : op.getResults()) {
      auto resultEffect = isTypeObviouslyTrivial(opResult.getType())
                              ? ResultEffect::ignore
                              : ResultEffect::regDefine;
      results.push_back(resultEffect);
    }
    return OverallOpValueEffect::ifOp;
  }

  if (isa<HLCF::MatchOp>(op)) {
    for (auto opResult : op.getResults()) {
      auto resultEffect = isTypeObviouslyTrivial(opResult.getType())
                              ? ResultEffect::ignore
                              : ResultEffect::regDefine;
      results.push_back(resultEffect);
    }
    return OverallOpValueEffect::matchOp;
  }

  // lit.access.scope op just propagates a value from the yield to its result.
  if (isa<AccessScopeOp>(op)) {
    for (Value result : op.getResults())
      results.push_back(isTypeObviouslyTrivial(result.getType())
                            ? ResultEffect::ignore
                            : ResultEffect::regDefine);
    return OverallOpValueEffect::accessScopeOp;
  }

  /// This is HLCF::LoopOp.
  if (isa<HLCF::LoopOp, HLCF::ComptimeForOp>(op))
    return OverallOpValueEffect::loopOp;

  if (isa<LIT::TryOp>(op))
    return OverallOpValueEffect::tryOp;

  assert(!isa<HLCF::SwitchOp>(op) && "Only created by LowerSuspension Points");
  return OverallOpValueEffect::unknownOp;
}

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

/// Return the value that the single !lit.ref.store writes to the var decl.
/// Return null if the var decl does not have exactly one store. A temporary
/// variable that the parser makes has one store. A user variable can have
/// more stores, or it can get its value through an `out` argument.
static Value findSingleStoreToVarDecl(VarDeclOp varDecl) {
  Value foundValue;
  for (Operation *user : varDecl.getResult().getUsers()) {
    if (auto refStore = ::dyn_cast<RefStoreOp>(user)) {
      if (refStore.getDest() == varDecl.getResult()) {
        if (foundValue)
          return {};
        foundValue = refStore.getValue();
      }
    }
  }
  return foundValue;
}

/// Given an argument to a function that takes a VariadicList/VariadicPack
/// argument, look through the local constructor to the value that formed it.
/// Returns null when the argument is a forward of an already-constructed
/// container.
static Value findArgPassedToVariadicConstructor(Value val) {
  // Strip off sugar casts, mutability casts etc.
  val = RefImmutOp::stripRebinds(val);

  // This code grovels through the IR, looking for the standard pattern of:
  //
  //   %1 = lit.ref.pack.create(...)
  //   %anonymous2A_0 = lit.var.decl "anonymous*"
  //   lit.call VariadicPack::__init__(%anonymous2A_0, %1, ...)
  //   %4 = lit.load.consume / lit.ref.load %anonymous2A_0  <<= we are here.
  //
  // This happens because we're passing the VariadicPack to the callee, and
  // it has a memory-style init.
  Value loadOperand;

  // VariadicPack is a RegisterPassable type so it often is immediately
  // available.  However, it gets passed by-ref to function calls.
  // If the operand is already a reference to a pack, then use it.  Otherwise
  // we must have a register pack.  Figure out how it is formed.
  if (sugarIsa<RefType>(val.getType())) {
    loadOperand = RefImmutOp::stripRebinds(val);
  } else {
    if (auto load = val.getDefiningOp<RefLoadOp>())
      loadOperand = load.getOperand();
    else if (auto load = val.getDefiningOp<LoadConsumeOp>())
      loadOperand = load.getOperand();
    else
      return {};
  }
  loadOperand = RefImmutOp::stripRebinds(loadOperand);

  auto varDecl = loadOperand.getDefiningOp<VarDeclOp>();
  if (!varDecl)
    return {};

  auto storedValue = findSingleStoreToVarDecl(varDecl);
  if (!storedValue)
    return {};

  // Look through VariadicList/VariadicPack::__init__ so we can check the
  // individual arguments for exclusivity. Without this, `mutate_pack(x, x)`
  // would not be diagnosed as an aliasing violation.
  auto call = storedValue.getDefiningOp<LIT::CallOp>();
  if (!call)
    return {};
  auto callee = call.getDirectCallee();
  if (!callee || !callee.getLeafReference().strref().starts_with("__init__"))
    return {};

  // Make sure any change to the API forces this code to get updated.
  assert(call.getNumOperands() == 1 &&
         "VariadicList/VariadicPack ctor take a single argument");
  return RefImmutOp::stripRebinds(call.getOperand(0));
}

/// Return the immutable origin parameter of a VariadicPack or VariadicList.
static TypedAttr getVariadicContainerOrigin(Value value) {
  Type type = value.getType();
  if (auto refType = sugarDynCast<RefType>(type))
    type = refType.getElementType();

  auto structType = sugarDynCast<LIT::StructType>(type);
  if (!structType)
    return {};
  StringRef name = structType.getName().getValue();
  if (name != "VariadicPack" && name != "VariadicList")
    return {};
  assert(structType.getParamValues().size() > 1 &&
         isa<OriginType>(structType.getParamValues()[1].getType()) &&
         "expected a VariadicPack/VariadicList origin parameter");
  return OriginMutCastAttr::get(structType.getParamValues()[1], false);
}

/// Given the argument passed to a variadic argument, dig out the trackable
/// values passed to the VariadicList/VariadicPack constructor.  Each of these
/// may be used or consumed (by an owning variadic) so CheckLifetimes needs
/// understand the impact on the individual arguments.
///
/// This returns empty for forwarded containers, because there are no
/// individual values to track.
SmallVector<Value>
OriginTrackable::decodeIndividualVariadicArguments(Value callArgVal,
                                                   TypedAttr &extraOrigin) {
  Value ctorArg = findArgPassedToVariadicConstructor(callArgVal);

  SmallVector<Value> result;
  if (auto pack =
          ctorArg ? ctorArg.getDefiningOp<RefPackCreateOp>() : nullptr) {
    // Locally constructed VariadicPack. Each operand is an argument reference
    // rebound onto a common origin union. Strip the rebind so each keeps its
    // original origin.
    for (auto elt : pack.getOperands())
      result.push_back(RefImmutOp::stripRebinds(elt));
    return result;
  }

  if (auto concat =
          ctorArg ? ctorArg.getDefiningOp<RefPackConcatOp>() : nullptr) {
    // A call such as `f(a, *p, b)`. Each plain operand (`a`, `b`) is one
    // entry. An unpacked pack (`*p`) has no separate element values here, so
    // the `!lit.ref.pack` value is one entry. The checker treats it as an
    // access to the origin of `p`. The access is mutable if the callee takes a
    // `mut` pack. Thus, `f(*p, *p)` and `f(p[0], *p)` into a `mut` pack are
    // aliasing errors.
    for (Value segment : concat.getPacks()) {
      if (auto run = segment.getDefiningOp<RefPackCreateOp>()) {
        for (auto elt : run.getOperands())
          result.push_back(RefImmutOp::stripRebinds(elt));
      } else {
        result.push_back(RefImmutOp::stripRebinds(segment));
      }
    }
    return result;
  }

  Value listStorage = ctorArg;
  if (auto refLoad = ctorArg ? ctorArg.getDefiningOp<RefLoadOp>() : nullptr)
    listStorage = RefImmutOp::stripRebinds(refLoad.getOperand());

  if (auto varDecl =
          listStorage ? listStorage.getDefiningOp<VarDeclOp>() : nullptr) {
    Value stored = findSingleStoreToVarDecl(varDecl);
    if (auto arrayCreate =
            stored ? stored.getDefiningOp<POP::ArrayCreateOp>() : nullptr) {
      // Locally constructed VariadicList. The parser emits:
      //   %__passed_varargs__ = lit.var.decl: !lit.ref<array<4, eltref>>
      //   %arr = pop.array.create [%1, %2, %3]
      //   lit.ref.store %arr, %__passed_varargs__
      //   lit.call VariadicList::@"__init__"(%__passed_varargs__)
      // Keep the VarDecl alive across the call. VariadicList should capture
      // this origin itself; this is a workaround because the VarDecl does not
      // exist at ParamInf time. The callee reads the VarDecl but doesn't
      // mutate it.
      extraOrigin =
          OriginMutCastAttr::get(varDecl.getType().getOrigin(), false);
      for (auto value : arrayCreate.getOperands())
        result.push_back(value);
      return result;
    }
  }

  // Forwarded list/pack: constructed elsewhere (a function argument, a
  // returned pack, from_pointer_pack, an empty list, etc.). There are no
  // individual values to track; take the origin from the container type.
  extraOrigin = getVariadicContainerOrigin(callArgVal);
  assert(extraOrigin && "unknown variadic value source");
  return result;
}

//===----------------------------------------------------------------------===//
// CachedOriginFinder
//===----------------------------------------------------------------------===//

/// Unpack the specified value of OriginType into a set of referenced
/// origins. Returns true if any origins were found.
static bool handleOriginAttr(TypedAttr attr,
                             SmallVectorImpl<TypedAttr> &results) {
  bool foundAny = false;

  // Look through unions to find the values referenced.
  processOriginUnionElts(attr, [&](TypedAttr raw) {
    // FIXME(origins): This shouldn't happen; UncheckedCallEmission isn't
    // forming captures correctly for async functions with implicit origin
    // refs.
    //
    // ParamIndexRefAttr is only meaningful relative to an un-parameterized
    // generator scope.
    if (isa<ImplicitOriginRefAttr, ParamIndexRefAttr>(
            OriginMutCastAttr::strip(raw)))
      return;

    results.push_back(raw);
    foundAny = true;
  });
  return foundAny;
}

template <typename TypeOrAttr>
static bool scanForOrigins(TypeOrAttr typeOrAttr,
                           DenseSet<const void *> &typesAndAttrsWithoutOrigins,
                           DenseMap<const void *, bool> &visited,
                           SmallVectorImpl<TypedAttr> &results,
                           SmallVectorImpl<Type> *unresolvedTypes = nullptr) {
  const void *rawPtr = typeOrAttr.getAsOpaquePointer();

  // Ignore types we have already scanned.
  if (typesAndAttrsWithoutOrigins.contains(rawPtr))
    return false;
  if (auto it = visited.find(rawPtr); it != visited.end())
    return it->second;

  // If this has origin type, process it.
  bool handled = false;
  bool hasOrigin = false;
  if constexpr (std::is_base_of_v<Attribute, TypeOrAttr>) {
    if (auto typedAttr = dyn_cast<TypedAttr>(typeOrAttr)) {
      // A comptime callback's parameter indices are local to its generator.
      // As for a runtime function value, only its captures can carry origins.
      if (unresolvedTypes && isa<GeneratorAttr>(typedAttr) &&
          isa<FnTypeGeneratorType>(typedAttr.getType()))
        return scanForOrigins(typedAttr.getType(), typesAndAttrsWithoutOrigins,
                              visited, results, unresolvedTypes);

      if (isa<OriginType>(typedAttr.getType())) {
        if (unresolvedTypes) {
          // While rebinding a signature, index references still denote
          // distinct formal origins. Ordinary value analysis skips them.
          results.push_back(typedAttr);
          hasOrigin = true;
        } else {
          hasOrigin |= handleOriginAttr(typedAttr, results);
        }
        handled = true;
      }

      // Generic struct arguments can refer to a type parameter as a value
      // (rather than as a ParamType) before the concrete type is known.
      if (unresolvedTypes &&
          sugarIsa<TraitType, TypeType, NonStructTypeType>(
              typedAttr.getType()) &&
          sugarIsa<ParamDeclRefAttr, ParamIndexRefAttr>(typedAttr)) {
        unresolvedTypes->push_back(ParamType::get(typedAttr));
        hasOrigin = handled = true;
      }

      // If this is a parameter call or comptime load, only look at the result
      // type, not the completely arbitrary stuff that may be nested within it.
      // We don't care how the value was constructed, just whether the result
      // has origins.
      if (auto oper = dyn_cast<ParamOperatorAttr>(typedAttr)) {
        if (oper.getOpcode() == POC::ApplyResultSlot ||
            oper.getOpcode() == POC::Apply ||
            oper.getOpcode() == POC::LoadFromMem) {
          hasOrigin |=
              scanForOrigins(oper.getType(), typesAndAttrsWithoutOrigins,
                             visited, results, unresolvedTypes);
          handled = true;
        }
      }

      // Ignore sugar for the purpose of origin analysis, just look at the
      // canonical form. This is a compile time optimization.
      if (auto sugared = dyn_cast<SugarAttr>(typedAttr)) {
        hasOrigin |=
            scanForOrigins(sugared.getCanonical(), typesAndAttrsWithoutOrigins,
                           visited, results, unresolvedTypes);
        handled = true;
      }
    }

    // Ignore origin on a trait symbol (this can only happen for parametric
    // closures trait).
    if (isa<TraitSymbolAttr>(typeOrAttr))
      handled = true;
  }

  // Values of function types should only consider any origins in the capture
  // set, not recursively nested types in the arguments or parameters defined by
  // the signature.
  if constexpr (std::is_base_of_v<Type, TypeOrAttr>) {
    if (unresolvedTypes &&
        isa<ParamType, DeferredType, MLIRDeferredType>(typeOrAttr)) {
      unresolvedTypes->push_back(typeOrAttr);
      hasOrigin = handled = true;
    } else if (auto fnType = dyn_cast<FnTypeGeneratorType>(typeOrAttr)) {
      hasOrigin |= scanForOrigins(fnType.getCaptureOrigins(),
                                  typesAndAttrsWithoutOrigins, visited, results,
                                  unresolvedTypes);
      handled = true;
    }
  }

  if (!handled) {
    // Recursively check for any nested types, e.g. the input/outputs of a
    // function type, types like !kgen.scalar<ty> etc.
    typeOrAttr.walkImmediateSubElements(
        [&](Attribute attr) {
          hasOrigin |= scanForOrigins(attr, typesAndAttrsWithoutOrigins,
                                      visited, results, unresolvedTypes);
        },
        [&](Type type) {
          hasOrigin |= scanForOrigins(type, typesAndAttrsWithoutOrigins,
                                      visited, results, unresolvedTypes);
        });
  }

  // If we can prove that this subtree doesn't contain origins, then remember
  // this so we don't revisit this type/attribute in the future.
  if (!hasOrigin)
    typesAndAttrsWithoutOrigins.insert(rawPtr);
  else
    // We don't need to visit the same attribute more than once to find origin
    // references. This is required to prevent splatting the parameter
    // expression tree.
    visited.try_emplace(rawPtr, hasOrigin);
  return hasOrigin;
}

/// This method finds all the origins buried in the specified type,
/// returning them as a list.  This typically will return ParamRefAttr's or
/// ImmutCast(ParamRefAttr)'s if a mutable origin is accessed immutably.
SmallVector<TypedAttr>
CachedOriginFinder::findOriginsIn(ArrayRef<Type> types,
                                  ArrayRef<TypedAttr> captures) {
  SmallVector<TypedAttr> results;

  // Scan each type, accumulating the results; the set avoid revisiting nodes
  // that we know cannot have origins.
  DenseMap<const void *, bool> visited;
  for (Type type : types)
    scanForOrigins(getCanonicalType(type), typesAndAttrsWithoutOrigins, visited,
                   results);
  for (TypedAttr capture : captures)
    scanForOrigins(getCanonicalAttr(capture), typesAndAttrsWithoutOrigins,
                   visited, results);
  return results;
}

static SmallVector<TypedAttr>
findOriginSources(Type type, SmallVectorImpl<Type> &unresolvedTypes) {
  DenseSet<const void *> withoutOrigins;
  DenseMap<const void *, bool> visited;
  SmallVector<TypedAttr> origins;
  scanForOrigins(getCanonicalType(type), withoutOrigins, visited, origins,
                 &unresolvedTypes);
  return origins;
}

LogicalResult LIT::visitBoundOriginAccesses(
    FuncType formal, ParameterEvaluator *evaluator, size_t depth,
    llvm::function_ref<void(size_t, TypedAttr, OriginAccessSetAttr)> visit) {
  auto sets = cast<FnOriginMetadataAttr>(formal.getMetadata()).getAccessSets();
  auto bind = [&](auto value) {
    return evaluator ? evaluator->replaceAtDepth(value, depth) : value;
  };
  CachedOriginFinder finder;
  llvm::SmallPtrSet<Attribute, 4> emitted;
  for (auto [index, type, conv] :
       llvm::enumerate(formal.getArguments(), formal.getArgConventions())) {
    if (conv == ArgConvention::ByRefResult ||
        conv == ArgConvention::ByRefError || conv == ArgConvention::Unresolved)
      continue;

    SmallVector<Type> opaque;
    Type valueType = RefType::stripRefConvention(type, conv);
    auto origins = evaluator ? findOriginSources(valueType, opaque)
                             : finder.findOriginsIn(valueType);
    for (TypedAttr origin : origins) {
      auto it = llvm::find_if(sets, [&](OriginAccessSetAttr set) {
        return isSpecializedOriginWithin(origin, set.getRoot());
      });
      if (it != sets.end()) {
        // An explicit clause grants one access even if several arguments
        // carry the same formal origin.
        if (emitted.insert(*it).second) {
          auto bound = bind(*it);
          if (!bound)
            return failure();
          visit(index, bound.getRoot(), bound);
        }
        continue;
      }
      auto bound = bind(origin);
      if (!bound)
        return failure();
      // Choose the default before a parametric origin becomes mutable.
      visit(index,
            OriginType::isMutableKnown(origin, true)
                ? bound
                : OriginMutCastAttr::get(bound, false),
            {});
    }

    // Origins hidden in T are distinct from the visible formal roots,
    // even if substitution gives them the same value.
    for (Type source : opaque) {
      Type bound = bind(source);
      if (!bound)
        return failure();
      SmallVector<Type> stillOpaque;
      for (TypedAttr origin : findOriginSources(bound, stillOpaque))
        visit(index,
              OriginType::isMutableKnown(origin, true)
                  ? origin
                  : OriginMutCastAttr::get(origin, false),
              {});
    }
  }
  return success();
}
