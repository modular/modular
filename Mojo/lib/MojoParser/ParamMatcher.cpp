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

#include "ParamMatcher.h"
#include "ExprNodes.h"
#include "IREmitter.h"
#include "MojoUtils.h"
#include "OverloadSet.h"
#include "ParamBindings.h"
#include "Traits.h"

#include "Mojo/MojoParser/ASTDecl.h"
#include "Mojo/MojoParser/Constraints.h"
#include "Mojo/MojoParser/DeclResolver.h"
#include "Mojo/MojoParser/IRValues.h"
#include "Mojo/MojoParser/SharedState.h"

#include "Mojo/Interpreter/InterpreterAttrs.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENParameters.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/LITDialect/LITOps.h"
#include "Mojo/LITDialect/LITTypes.h"
#include "Mojo/LITDialect/LITUtils.h"
#include "Mojo/POPDialect/POPAttrs.h"

#include "llvm/Support/SaveAndRestore.h"

using namespace M;
using namespace M::KGEN;
using namespace M::KGEN::LIT;

#define DEBUG_TYPE "PARAMINF"

extern bool checkConventionsConvertible(ArgConvention expectedConv,
                                        ArgConvention actualConv);

//===----------------------------------------------------------------------===//
// InferenceFailure
//===----------------------------------------------------------------------===//

using FnMismatch = MatchFailure::FnTypeMismatch;

static StringRef nameOrEmpty(StringAttr name) {
  return name ? name.getValue() : StringRef();
}

/// Write "'name'" for a named argument, or its position otherwise.
static void addArgName(MojoInflightDiag &diag, size_t argIdx,
                       StringRef argName) {
  if (argName.empty())
    diag << "#" << argIdx;
  else
    diag << "'" << argName << "'";
}

static void addCount(MojoInflightDiag &diag, size_t count, StringRef noun) {
  diag << count << " " << noun << (count == 1 ? "" : "s");
}

static void addFnTypeMismatchReason(MojoInflightDiag &diag,
                                    const FnMismatch &mismatch) {
  diag << ", ";
  std::visit(
      Overloaded{
          [&](const FnMismatch::TooManyParams &d) {
            diag << "expected at most ";
            addCount(diag, d.expectedCount, "compile-time parameter");
            diag << ", found " << d.actualCount;
          },
          [&](const FnMismatch::UnmatchedParam &d) {
            if (d.isExpectedParam)
              diag << "function must declare compile-time parameter '" << d.name
                   << "'";
            else
              diag << "compile-time parameter '" << d.name
                   << "' has no match in the expected type";
          },
          [&](const FnMismatch::RefResultRequired &) {
            diag << "function must return a reference";
          },
          [&](const FnMismatch::RefResultNotCopyable &d) {
            diag << "reference result type " << d.resultType
                 << " must be copyable to return it as a value";
          },
          [&](const FnMismatch::EffectsDiffer &d) {
            SmallVector<StringRef, 4> rules;
            if (d.actual.isThrows() != d.expected.isThrows())
              rules.push_back(d.expected.isThrows() ? "must be 'raises'"
                                                    : "must not be 'raises'");
            if (d.actual.isCABI() != d.expected.isCABI())
              rules.push_back(d.expected.isCABI() ? "must be 'abi(\"C\")'"
                                                  : "must not be 'abi(\"C\")'");
            if (d.actual.isRefResult() != d.expected.isRefResult())
              rules.push_back(d.expected.isRefResult()
                                  ? "must return a reference"
                                  : "must not return a reference");
            diag << "function " << llvm::join(rules, " and ");
          },
          [&](const FnMismatch::NestedOriginAccessRequired &d) {
            switch (d.expected) {
            case NestedOriginAccess::ReadOnly:
            case NestedOriginAccess::UncheckedReadOnly:
              diag << "function may mutate nested origins";
              break;
            case NestedOriginAccess::ReadNone:
            case NestedOriginAccess::UncheckedReadNone:
              diag << "function may access nested origins";
              break;
            case NestedOriginAccess::Unrestricted:
              diag << "function may exceed the parametric nested-origin access "
                      "contract";
              break;
            }
          },
          [&](const FnMismatch::AccessesNotSubtype &d) {
            diag << "function may exceed the permitted accesses for argument ";
            addArgName(diag, d.argIdx, d.argName);
          },
          [&](const FnMismatch::KwargsDiffer &d) {
            diag << (d.actualHasKwargs
                         ? "function must not take a '**kwargs' argument"
                         : "function must take a '**kwargs' argument");
          },
          [&](const FnMismatch::ArgConventionsIncompatible &d) {
            diag << "argument ";
            addArgName(diag, d.argIdx, d.argName);
            StringRef actual = getUserSyntax(d.actual);
            StringRef expected = getUserSyntax(d.expected);
            // Some distinct conventions have the same spelling.
            if (actual == expected)
              diag << " has an incompatible '" << actual << "' convention";
            else
              diag << ": expected '" << expected << "' convention, found '"
                   << actual << "'";
          },
          [&](const FnMismatch::ArgCountsDiffer &d) {
            diag << "expected " << (d.expectedIsMinimum ? "at least " : "");
            addCount(diag, d.expectedCount, "argument");
            diag << ", found " << d.actualCount;
          },
          [&](const FnMismatch::KwOnlyArgNamesDiffer &d) {
            diag << "expected keyword-only argument '" << d.expectedName
                 << "', found '" << d.actualName << "'";
          },
          [&](const FnMismatch::VariadicKindDiffer &d) {
            diag << (d.isParam ? "compile-time parameter " : "argument ");
            addArgName(diag, d.idx, d.name);
            switch (d.expected) {
            case VariadicKind::None:
              diag << " must not be variadic";
              break;
            case VariadicKind::PosVarArg:
              diag << " must be variadic";
              break;
            case VariadicKind::PackVarArg:
              diag << " must be a variadic pack";
              break;
            case VariadicKind::KwVarArg:
              diag << " must be a '**' variadic";
              break;
            }
          },
          [&](const FnMismatch::VariadicElementTypeMismatch &d) {
            diag << "argument ";
            addArgName(diag, d.argIdx, d.argName);
            diag << " of type " << d.argType
                 << " does not match variadic element type " << d.elementType;
          },
      },
      mismatch.detail);
}

void MatchFailure::addExplanation(MojoInflightDiag &diag) const {
  SharedState *shared = diag.getSharedIfActive();
  if (!shared)
    return;

  if (isa<Unclassified>(info))
    return;

  if (isa<FnTypeMismatch>(info)) {
    addFnTypeMismatchReason(diag, cast<FnTypeMismatch>(info));
    return;
  }

  if (isa<DependsOnUnresolved>(info)) {
    auto details = cast<DependsOnUnresolved>(info);
    diag << ", it depends on an unresolved parameter "
         << ParamIndexRefAttr::get(/*depth*/ 0, details.paramIdx,
                                   UnresolvedType::get(shared->getContext()));
    return;
  }

  if (isa<UnboundButInferrable>(info)) {
    auto details = cast<UnboundButInferrable>(info);
    diag << ", it overwrites an explicitly unbound parameter '_' at #"
         << details.unboundParamIdx;
    return;
  }

  if (isa<ValueConflict>(info)) {
    auto failure = cast<ValueConflict>(info);
    diag << ", it inferred to two different values: " << failure.v1 << " and "
         << failure.v2;
    diag.attachNote(diag.getLastLoc())
        << "try `rebind` them to one type if they will be "
           "concretized to the same type";
    return;
  }

  auto failure = cast<TypeConflict>(info);
  if (sugarIsa<NonStructTypeType>(failure.paramType)) {
    if (auto anyStruct = sugarDynCast<StructMetaType>(failure.argParamType)) {
      diag << ", argument type " << ASTType(anyStruct.getType())
           << " is a user-defined struct type, so it is not "
              "a 'non_struct_type'";
      return;
    }
  }

  if (sugarIsa<TraitType>(failure.paramType)) {
    if (auto anyStruct = sugarDynCast<StructMetaType>(failure.argParamType)) {
      ASTType argType(anyStruct.getType());
      diag << ", argument type " << argType << " does not conform to trait "
           << failure.paramType;
      if (failure.upCastFailure)
        attachConstraintNotes(diag, *failure.upCastFailure);
      return;
    }
    if (sugarIsa<TraitType>(failure.argParamType)) {
      diag << ", argument type " << failure.argParamType
           << " is not a child trait of " << failure.paramType;
      return;
    }
  }
}

//===----------------------------------------------------------------------===//
// ParamMatcher
//===----------------------------------------------------------------------===//

// This macro is used to propagate the non-success codes.
#define PROP(EXPR)                                                             \
  do {                                                                         \
    if (failed(EXPR))                                                          \
      return failure();                                                        \
  } while (0)

ParamMatcher::ParamMatcher(const ExprNode *expr, InferenceState &state,
                           bool allowImplicitConversions)
    : expr(expr), state(state), shared(state.shared),
      allowImplicitConversions(allowImplicitConversions) {}

ParamMatcher::InvertibleScope::InvertibleScope(ParamMatcher &matcher)
    : matcher(matcher),
      inferredIdx(matcher.state.evaluator.getNumIndexBindings()),
      numImplicitConversions(matcher.state.numImplicitConversions) {
  // Keep track of which bindings are inferred at the start of the scope.
  for (unsigned i = 0, e = inferredIdx.size(); i != e; ++i)
    if (matcher.state.evaluator.getIndexBindings()[i])
      inferredIdx.set(i);
}

// If we find an error and want to try another possible way to match, we need to
// undo any falsely inferred parameters while running the experiment. Consider
// something like:
//
// @fieldwise_init
// struct NDBuffer[
//     mut: Bool,
//     //,
//     dtype: DType,
//     rank: Int,
//     origin: Origin[mut=mut],
//     ...
// ](TrivialRegisterPassable):
//   @implicit
//   def __init__(
//       out self,
//       # note that `other` here does NOT uses `Self.origin`
//       other: NDBuffer[Self.dtype, Self.rank, ...],
//   ):
//        pass
//
// In this case, we can should NOT infer `Self.origin` to `other.origin`.
// This could happens without the reset since we can successfully match
// `other` against `Self` all the way till we pass `origin`. At that point,
// although matcher returns failure, `origin` has been inferred, and the
// implicit convertibility is then tested against parameter inferred from a
// failed match.
void ParamMatcher::InvertibleScope::revert() {
  // Reset any inferred bindings that were not inferred when the scope was
  // created.
  for (unsigned i = 0, e = inferredIdx.size(); i != e; ++i)
    if (!inferredIdx[i])
      matcher.state.evaluator.overwriteIndexBinding(i, nullptr);
  matcher.state.numImplicitConversions = numImplicitConversions;
  matcher.failureReason.reset();
}

LogicalResult ParamMatcher::matchFunctionTypes(FnTypeGeneratorType actual,
                                               FnTypeGeneratorType expected,
                                               bool isPartiallyTypedActual) {
  assert(isPartiallyTypedActual || !actual.hasUnresolvedEntry());

  // FIXME: "actual" ends up with parameter names sometimes, not always index
  // references. If this happens we need to convert to make this work correctly.

  // See InferenceState::getParamIndexRefDepth's comments for what this
  // increment is for.
  auto depth = state.enterSignatureScope();

  if (isPartiallyTypedActual) {
    // We check whether the number of user declared parameter matches.
    auto isUserDeclaredParam = [](auto pog) {
      return !isHiddenGeneratorParam(pog.value().getPassingKind(),
                                     pog.value().getName());
    };

    auto userDeclaredActual = llvm::make_filter_range(
        llvm::enumerate(actual.getParamListAttrs().getPogs()),
        isUserDeclaredParam);
    auto userDeclaredExpected = llvm::make_filter_range(
        llvm::enumerate(expected.getParamListAttrs().getPogs()),
        isUserDeclaredParam);

    size_t actualNum = llvm::range_size(userDeclaredActual);
    size_t expectedNum = llvm::range_size(userDeclaredExpected);
    if (actualNum != expectedNum) {
      return error(
          FnMismatch{FnMismatch::TooManyParams{actualNum, expectedNum}});
    }
    for (auto [a, e] :
         llvm::zip_equal(userDeclaredActual, userDeclaredExpected)) {
      auto actualType = actual.getInputParamTypes()[a.index()];
      auto expectedType = expected.getInputParamTypes()[e.index()];

      // Reject `[T]` against `[*T]` (and the reverse) here.
      VariadicKind expectedKind = e.value().getVariadic();
      if (a.value().getVariadic() != expectedKind) {
        return error(FnMismatch{FnMismatch::VariadicKindDiffer{
            a.index(), nameOrEmpty(actual.getParamName(a.index())),
            /*isParam=*/true, expectedKind}});
      }

      // This and below (when handling non-partially typed sig) should both be
      // tightened up: we should probably ensure name are matched between kwOnly
      // parameters.
      if (!isa<UnresolvedType>(actualType) &&
          !isEqualCanon(actualType, expectedType)) {
        return error(FnMismatch{FnMismatch::UnmatchedParam{
            nameOrEmpty(expected.getParamName(e.index())),
            /*isExpectedParam=*/true}});
      }
    }
  } else {
    // Functions with different parameterization cannot be converted between
    // each other. If the types are equal but the passing conventions are
    // different, then the conversion is allowed.
    // TODO: Consider default parameter values and enable parameter inference to
    // reconcile differences. For now we do a hack to allow VariadicPack to
    // work, allowing inferred params only.
    size_t nextActualParamIdx = 0;

    if (expected.getInputParamTypes().size() <
        actual.getInputParamTypes().size())
      return error(FnMismatch{
          FnMismatch::TooManyParams{actual.getInputParamTypes().size(),
                                    expected.getInputParamTypes().size()}});
    for (auto [idx, pType] : llvm::enumerate(expected.getInputParamTypes())) {
      // Ran out of params or mismatch on types.
      if (nextActualParamIdx >= actual.getInputParamTypes().size() ||
          actual.getInputParamTypes()[nextActualParamIdx] != pType) {

        if (expected.getParamListAttrs().getPassingKind(idx) !=
                PassingKind::Inferred &&
            expected.getParamListAttrs().getPassingKind(idx) !=
                PassingKind::Implicit)
          return error(FnMismatch{FnMismatch::UnmatchedParam{
              nameOrEmpty(expected.getParamName(idx)),
              /*isExpectedParam=*/true}});

        continue;
      }
      ++nextActualParamIdx;
    }

    if (nextActualParamIdx != actual.getInputParamTypes().size())
      return error(FnMismatch{FnMismatch::UnmatchedParam{
          nameOrEmpty(actual.getParamName(nextActualParamIdx)),
          /*isExpectedParam=*/false}});
  }

  auto actualFnTp =
      cast<FuncType>(state.evaluator.getReboundType(actual.getBody()));
  auto expectedFnTp =
      cast<FuncType>(state.evaluator.getReboundType(expected.getBody()));

  // Past this point we don't want to look at actual/expected anymore. They
  // don't have the parameters bound right. Clear them to avoid errors in the
  // future.
  actual = {};
  expected = {};

  if (!allowImplicitConversions && !isPartiallyTypedActual) {
    // Allow signature types to be converted for free if they differ only in
    // argument names, parameter names, passing kinds, or implicit origins.
    // The must matches `IREmitter::canZeroCostConvert`
    if (actualFnTp.getNumArguments() != expectedFnTp.getNumArguments() ||
        actualFnTp.getArgConventions() != expectedFnTp.getArgConventions() ||
        actualFnTp.getFnEffects() != expectedFnTp.getFnEffects())
      return error(MatchFailure::Unclassified{});
  }

  auto matchPartialType = [&](Type actualTy, Type expectedTy) -> LogicalResult {
    if (isPartiallyTypedActual && isa<UnresolvedType>(actualTy))
      return success();
    return matchTypes(actualTy, expectedTy);
  };
  auto matchPartialConv = [&](size_t actualArgIdx, ArgConvention actualConv,
                              ArgConvention expectedConv) -> LogicalResult {
    bool matches = actualConv == ArgConvention::Unresolved ||
                   checkConventionsConvertible(expectedConv, actualConv);

    if (matches)
      return success();
    return error(FnMismatch{FnMismatch::ArgConventionsIncompatible{
        actualArgIdx, nameOrEmpty(actualFnTp.getArgName(actualArgIdx)),
        actualConv, expectedConv}});
  };

  auto actualEffects = actualFnTp.getFnEffects();
  auto expectedEffects = expectedFnTp.getFnEffects();

  // The function result types must be the same or implicitly convertible.
  ASTType actualResultType = actualFnTp.getUserResultType();
  ASTType expectedResultType = expectedFnTp.getUserResultType();

  // Otherwise, either we allow implicit conversion, or we already ensured
  // zeroCostConversion above.
  bool actualMightThrows =
      actualEffects.isThrows() || actualEffects.isUnresolved();
  ArrayRef<Type> actualArgTypes = actualFnTp.getArguments().drop_back(
      actualFnTp.hasMemoryOnlyResult() + actualMightThrows);
  ArrayRef<Type> expectedArgTypes = expectedFnTp.getArguments().drop_back(
      expectedFnTp.hasMemoryOnlyResult() + expectedFnTp.isThrows());

  auto findKwVarArgIndex =
      [](FuncType fnType, ArrayRef<Type> argTypes) -> std::optional<size_t> {
    if (!argTypes.empty() && fnType.isKwVarArg(argTypes.size() - 1))
      return argTypes.size() - 1;
    return std::nullopt;
  };
  std::optional<size_t> actualKwVarArgIndex =
      findKwVarArgIndex(actualFnTp, actualArgTypes);
  std::optional<size_t> expectedKwVarArgIndex =
      findKwVarArgIndex(expectedFnTp, expectedArgTypes);

  // A kwargs argument is always the last user argument. Keep it out of the
  // positional arity and variadic-pack matching below.
  size_t actualPositionalArgCount =
      actualKwVarArgIndex.value_or(actualArgTypes.size());
  size_t expectedPositionalArgCount =
      expectedKwVarArgIndex.value_or(expectedArgTypes.size());
  assert((!actualKwVarArgIndex ||
          *actualKwVarArgIndex + 1 == actualArgTypes.size()) &&
         "kwargs must be the last user argument");
  assert((!expectedKwVarArgIndex ||
          *expectedKwVarArgIndex + 1 == expectedArgTypes.size()) &&
         "kwargs must be the last user argument");

  if (!actualMightThrows && expectedEffects.isThrows())
    state.numImplicitConversions++;

  // If the actual function is not throwing, and the expected function is,
  // then we can infer the Error type to be Never.
  if (!actualMightThrows && expectedEffects.isThrows()) {
    InvertibleScope invertibleScope(*this);

    // Match the expected error type to Never, but allow this to fail: it may
    // already be some concrete type like Error and that is ok.
    ASTType neverType = shared.lookupBuiltinType(
        "Never", state.getDeclScope(), expr ? expr->getLoc() : llvm::SMLoc());
    if (failed(matchPartialType(neverType, expectedFnTp.getUserThrownType()))) {
      invertibleScope.revert();
    }
    actualEffects.setThrows(true);
  }

  // Error arguments are excluded from argument matching, so compare their
  // user-facing types explicitly when both functions throw.
  if (actualMightThrows && expectedFnTp.isThrows()) {
    // If throw type is unresolved, no need to match, just take it directly
    // from expected fn tp.
    if (!isa<UnresolvedType>(actualFnTp.getUserThrownType())) {
      PROP(matchTypes(actualFnTp.getUserThrownType(),
                      expectedFnTp.getUserThrownType()));
    } else if (state.hasReferences(expectedFnTp.getUserThrownType())) {
      // However, if the raising type it self is not concrete, we infer it from
      // `Error` when the lambda raise, or `Never` if the lambda does not.
      ASTType errType =
          shared.lookupBuiltinType(actualEffects.isThrows() ? "Error" : "Never",
                                   state.getDeclScope(), expr->getLoc());
      assert(errType);
      PROP(matchTypes(errType, expectedFnTp.getUserThrownType()));
    }
  }

  // If the actual result type returns a ref result and the expected returns
  // a value, then we can copy the value to the ref result.  Otherwise, the
  // ref-result-ness needs to line up.
  if (!actualEffects.isUnresolved() && // unresolved match all fn effects.
      actualFnTp.isRefResult() != expectedFnTp.isRefResult()) {
    // A function returning a value can't promote to a ref result.
    if (expectedFnTp.isRefResult())
      return error(FnMismatch{FnMismatch::RefResultRequired{}});
    // We can look through the reference to implicitly copy.
    actualResultType = actualResultType.getReferenceElementType();
    actualEffects.setRefResult(false);

    // If the result types mismatch then we need to do an implicit conversion to
    // succeed, that is checked below.  If they match, we have to do an implicit
    // copy.
    // TODO: Do this the right ParamMatcher way.
    if (isEqualCanon(actualResultType, expectedResultType) &&
        // EXPLICIT-COPY-REF-RETURN: Allow /explicit-only/ copyability here as a
        // hack to support __next__ in iterators to work where we want them to
        // be able to return ref but still conform to Iterator.  Remove this
        // when we have more strong origin support in traits.
        !actualResultType.isCopyable(expr->getLoc(), shared,
                                     /*isImplicit=*/false, state.declScope))
      return error(
          FnMismatch{FnMismatch::RefResultNotCopyable{actualResultType}});
  }

  if (actualEffects != expectedEffects && !actualEffects.isUnresolved())
    return error(
        FnMismatch{FnMismatch::EffectsDiffer{actualEffects, expectedEffects}});

  auto expectedOriginMetadata =
      cast<FnOriginMetadataAttr>(expectedFnTp.getMetadata());
  auto actualOriginMetadata =
      cast<FnOriginMetadataAttr>(actualFnTp.getMetadata());
  auto expectedExpr = expectedOriginMetadata.getNestedOriginAccessExpr();
  auto actualExpr = actualOriginMetadata.getNestedOriginAccessExpr();
  auto expectedNestedAccess = expectedOriginMetadata.getNestedOriginAccess();
  auto actualNestedAccess = actualOriginMetadata.getNestedOriginAccess();
  // An unknown expected mode may be as narrow as ReadNone. A matching
  // expression, or an implementation that never accesses nested origins,
  // satisfies that contract without knowing the specialization.
  if (expectedExpr && !isa<IntegerAttr>(getCanonicalAttr(expectedExpr)) &&
      actualNestedAccess != NestedOriginAccess::ReadNone &&
      (!actualExpr || !isEqualCanon(actualExpr, expectedExpr)))
    return error(FnMismatch{
        FnMismatch::NestedOriginAccessRequired{expectedNestedAccess}});
  if (static_cast<unsigned>(actualNestedAccess) <
      static_cast<unsigned>(expectedNestedAccess))
    return error(FnMismatch{
        FnMismatch::NestedOriginAccessRequired{expectedNestedAccess}});

  // TODO: how does this affect partial type match?
  PROP(matchParams(actualFnTp.getCaptureOrigins(),
                   expectedFnTp.getCaptureOrigins()));

  if (actualKwVarArgIndex.has_value() != expectedKwVarArgIndex.has_value())
    return error(
        FnMismatch{FnMismatch::KwargsDiffer{actualKwVarArgIndex.has_value()}});
  if (actualKwVarArgIndex) {
    size_t actualIndex = *actualKwVarArgIndex;
    size_t expectedIndex = *expectedKwVarArgIndex;
    ArgConvention actualConv = actualFnTp.getArgConvention(actualIndex);
    ArgConvention expectedConv = expectedFnTp.getArgConvention(expectedIndex);
    PROP(matchPartialConv(actualIndex, actualConv, expectedConv));

    if (!isa<UnresolvedType>(actualArgTypes[actualIndex])) {
      PROP(matchTypes(
          ASTType(actualArgTypes[actualIndex]).getKwargsDictRefValueType(),
          ASTType(expectedArgTypes[expectedIndex])
              .getKwargsDictRefValueType()));
    }
  }

  // Functions with an incompatible number of arguments cannot be converted
  // between each other. The number of arguments should be equal, unless the
  // expected function has a pack vararg and the actual function doesn't. In
  // that case, the actual arguments at the position of the pack go into the
  // pack, and the last actual arguments match the keyword-only arguments
  // following the pack.
  // TODO: Consider default argument values.
  std::optional<size_t> expectedPackIndex = expectedFnTp.findPackVarArgIndex();
  std::optional<size_t> actualPackIndex = actualFnTp.findPackVarArgIndex();
  // Collect into variadic only when implicit conversion is allowed.
  bool collectIntoVariadic =
      allowImplicitConversions && expectedPackIndex && !actualPackIndex;
  // The actual arguments in [packBegin, packEnd) go into the pack.
  size_t packBegin = actualPositionalArgCount;
  size_t packEnd = actualPositionalArgCount;
  if (collectIntoVariadic) {
    size_t numArgsAfterPack =
        expectedPositionalArgCount - *expectedPackIndex - 1;
    if (actualPositionalArgCount < *expectedPackIndex + numArgsAfterPack)
      return error(FnMismatch{FnMismatch::ArgCountsDiffer{
          actualPositionalArgCount, *expectedPackIndex + numArgsAfterPack,
          /*expectedIsMinimum=*/true}});
    packBegin = *expectedPackIndex;
    packEnd = actualPositionalArgCount - numArgsAfterPack;
  } else if (actualPositionalArgCount != expectedPositionalArgCount) {
    return error(FnMismatch{FnMismatch::ArgCountsDiffer{
        actualPositionalArgCount, expectedPositionalArgCount,
        /*expectedIsMinimum=*/false}});
  } else if (!isPartiallyTypedActual && actualPackIndex != expectedPackIndex) {
    // A partially typed actual has no pack convention on an untyped `*x`;
    // `matchArg` checks its variadic kind instead.
    return error(MatchFailure::Unclassified{});
  }

  auto matchPartialVAConv = [&](size_t aArgIdx,
                                size_t eArgIdx) -> LogicalResult {
    ASTType aType = actualArgTypes[aArgIdx];
    VariadicKind aVA = actualFnTp.getArgListAttrs().getVariadicKind(aArgIdx);
    VariadicKind eVA = expectedFnTp.getArgListAttrs().getVariadicKind(eArgIdx);
    // An untyped `*x` matches both `*x : *T` and `*x: Int`.
    bool isUntypedVA =
        aVA == VariadicKind::PosVarArg && isa<UnresolvedType>(aType);
    if (aVA != eVA && !(isUntypedVA && eVA == VariadicKind::PackVarArg))
      return error(FnMismatch{FnMismatch::VariadicKindDiffer{
          aArgIdx, nameOrEmpty(actualFnTp.getArgName(aArgIdx)),
          /*isParam=*/false, eVA}});

    ArgConvention actualConv = actualFnTp.getArgConvention(aArgIdx);
    ArgConvention expectedConv = expectedFnTp.getArgConvention(eArgIdx);
    if (aVA == VariadicKind::PosVarArg || aVA == VariadicKind::PackVarArg) {
      // If this is a variadic passing kind, the variadic kind has been checked
      // above, know check the element convention matches.
      actualConv = actualFnTp.getVariadicConvention(aArgIdx);
      expectedConv = expectedFnTp.getVariadicConvention(eArgIdx);
    }

    return matchPartialConv(aArgIdx, actualConv, expectedConv);
  };

  // Check an actual argument that the pack does not receive.
  auto matchArg = [&](size_t actualArgIndex,
                      size_t expectedArgIndex) -> LogicalResult {
    auto actualConv = actualFnTp.getArgConvention(actualArgIndex);
    ArgConvention expectedConv =
        expectedFnTp.getArgConvention(expectedArgIndex);
    ASTType actualAstType = actualArgTypes[actualArgIndex];
    ASTType expectedAstType = expectedArgTypes[expectedArgIndex];

    // An unresolved argument type cannot reject a variadic mismatch, so check
    // the variadic kind explicitly.
    if (isPartiallyTypedActual)
      PROP(matchPartialVAConv(actualArgIndex, expectedArgIndex));
    else
      PROP(matchPartialConv(actualArgIndex, actualConv, expectedConv));

    if (!isa<UnresolvedType>(actualAstType)) {
      Type expectedValueAstType =
          RefType::stripRefConvention(expectedAstType, expectedConv);
      Type actualValueAstType =
          RefType::stripRefConvention(actualAstType, actualConv);
      // Now check that the argument types line up.
      PROP(matchTypes(actualValueAstType, expectedValueAstType));
    }

    // A callable may promise fewer accesses than its expected type permits.
    // For example, `accesses(imm x)` satisfies an unrestricted `mut x`
    // contract, while an unrestricted callable cannot satisfy `imm x`.
    if (!areArgumentAccessesSubtype(actualFnTp, actualArgIndex, expectedFnTp,
                                    expectedArgIndex))
      return error(FnMismatch{FnMismatch::AccessesNotSubtype{
          actualArgIndex, nameOrEmpty(actualFnTp.getArgName(actualArgIndex))}});

    // If the argument has a required keyword, then the two must match names.
    if (actualFnTp.getArgListAttrs().getPassingKind(actualArgIndex) ==
            PassingKind::KwOnly ||
        expectedFnTp.getArgListAttrs().getPassingKind(expectedArgIndex) ==
            PassingKind::KwOnly) {
      if (actualFnTp.getArgName(actualArgIndex) !=
          expectedFnTp.getArgName(expectedArgIndex))
        return error(FnMismatch{FnMismatch::KwOnlyArgNamesDiffer{
            nameOrEmpty(actualFnTp.getArgName(actualArgIndex)),
            nameOrEmpty(expectedFnTp.getArgName(expectedArgIndex))}});
    }
    return success();
  };

  for (size_t actualArgIndex = 0; actualArgIndex != packBegin; ++actualArgIndex)
    PROP(matchArg(actualArgIndex, actualArgIndex));

  // If the expected def has a variadic arg, check all the actual args that will
  // go into it.
  if (collectIntoVariadic) {
    assert(!isPartiallyTypedActual &&
           "We don't handle variadic conversion when matching a partially "
           "typed actual signature");
    ArgConvention expectedConv =
        expectedFnTp.getVariadicConvention(*expectedPackIndex);

    // Get the variadic pack's element trait.
    ASTType expectedArgVariadicPackType =
        expectedFnTp.getIfVariadicListOrPack(*expectedPackIndex);
    RefPackType refPackType =
        expectedArgVariadicPackType.getVariadicPackInfo(shared);
    ASTType variadicElType = refPackType.getParamListElementType();

    TypedAttr variadic = refPackType.getVariadic();
    // As we do our checks, we'll also be calculating the actual kgen.variadic
    // parameter value.
    SmallVector<TypedAttr> elements;
    for (size_t actualArgIndex = packBegin; actualArgIndex != packEnd;
         ++actualArgIndex) {
      auto actualConv = actualFnTp.getArgConvention(actualArgIndex);
      ASTType actualAstType = actualArgTypes[actualArgIndex];

      PROP(matchPartialConv(actualArgIndex, actualConv, expectedConv));

      // The pack passes its elements by position.
      if (actualFnTp.getArgListAttrs().getPassingKind(actualArgIndex) ==
          PassingKind::KwOnly)
        return error(MatchFailure::Unclassified{});

      Type actualValueAstType =
          RefType::stripRefConvention(actualAstType, actualConv);

      // TODO: this seems quite similar to how we match variadic in general,
      // refactoring this out.
      IREmitter emitter(state.getDeclScope(), EC_TypeParamValue);
      InvertibleScope invertibleScope(*this);
      if (failed(matchTypes(ASTType(actualValueAstType).extractMetaType(),
                            variadicElType))) {
        invertibleScope.revert();
        return error(FnMismatch{FnMismatch::VariadicElementTypeMismatch{
            actualArgIndex, nameOrEmpty(actualFnTp.getArgName(actualArgIndex)),
            actualValueAstType, variadicElType}});
      }
      // If the argument types line up, emit the type value.
      PValue converted = emitter.emitPValue({PValue(actualValueAstType), expr},
                                            EC_TypeParamValue, variadicElType);
      assert(converted); // should have been checked by match types.
      elements.push_back(converted);
    }

    // Now assemble the kgen.variadic parameter value and match it against the
    // expected one.
    auto varType = ParamListType::get(variadicElType);
    PROP(matchParams(ParamListAttr::get(elements, varType), variadic));

    // Now that the Variadic has a value, infer the TypeList for the
    // VariadicPack as well.
    auto typeListParam =
        expectedArgVariadicPackType.getVariadicPackInfo().typeListStruct;
    auto typeListType = state.evaluator.getReboundType(typeListParam.getType());
    PROP(matchParams(LIT::getEmptyStructValue(typeListType), typeListParam));
  }

  // The expected arguments after the pack are keyword-only, so they match
  // according to their position and require that the keyword names to be equal.
  for (size_t actualArgIndex = packEnd;
       actualArgIndex != actualPositionalArgCount; ++actualArgIndex)
    PROP(matchArg(actualArgIndex, actualArgIndex - packEnd + packBegin + 1));

  // Match the result. When implicit conversions are allowed we allow them here.
  if (!isa<UnresolvedType>(actualResultType)) {
    InvertibleScope invertibleScope(*this);
    if (failed(matchTypes(actualResultType, expectedResultType))) {
      if (!allowImplicitConversions || isPartiallyTypedActual)
        return failure();

      // TODO: Do this the right ParamMatcher way.
      //
      // FIXME: we should not allow implicit conversion here, but we need it at
      // the moment largely to bridge origin mismatch, the conversion below is
      // the source of parser cycle to allow default implementation on __init__
      // for trait like `Defaultable`, we do this at the last step s.t. we can
      // filter out more candidates before testing result mismatch.
      if (!IREmitter::canImplicitlyConvertToType(
              {UnknownAttr::get(actualResultType), expr}, expectedResultType,
              state.declScope, shared.noAssumptions))
        return failure();
      invertibleScope.revert();
    }
  }

  // The function types are convertible.
  return success();
}

LogicalResult ParamMatcher::matchTypes(Type actualType, Type expectedType) {
  // Rebind expected type such that a dependent parameter is updated properly in
  // cases like:
  // ParamType[x, x + 1] and x is inferred.
  //
  // TODO: This does not support out-of-order dependencies: ParamType[x + 1, x],
  // we need a more sophisticated worklist to handle it properly.
  expectedType = state.evaluator.getReboundType(expectedType);

  // If the types trivially match then there is no inference to do.
  if (isEqualCanon(actualType, expectedType))
    return success();

  // Parameter type wrappers such as `downcast(T, Trait)` do not change the
  // runtime representation.  Accept those identity-preserving conversions here
  // before trying to infer through the parameter expression itself.
  if (sugarIsa<ParamType>(actualType) && sugarIsa<ParamType>(expectedType) &&
      IREmitter::canZeroCostConvert(actualType, expectedType, shared,
                                    state.declScope, shared.noAssumptions)
          .isTrue())
    return success();

  // If the expected type is a parameter ref, then we're binding the specified
  // type to an attribute parameter.
  if (auto expectedParamRef = dyn_cast<ParamType>(expectedType))
    return matchParams(PValue(actualType).get(), expectedParamRef.getParam());

  // Handle when both are metatypes.
  // For example, when we match a Tuple[Int, Bool] against a
  // T: type_of(Tuple[*ArgTypes]), this will infer that the ArgTypes variadic
  // is [Int, Bool].
  if (auto actualMetaType = dyn_cast<StructMetaType>(actualType)) {
    auto actualDRT = actualMetaType.getType();
    if (auto expectedMetaType = dyn_cast<StructMetaType>(expectedType)) {
      auto expectedDRT = expectedMetaType.getType();
      // Ignore if these are two fundamentally different symbols.
      if (actualDRT.getSymbol() != expectedDRT.getSymbol())
        return error(MatchFailure::Unclassified{});

      // Fail if the parameter lists fundamentally mismatch.
      assert(actualDRT.getParamValues().size() ==
                 expectedDRT.getParamValues().size() &&
             "two instances of same struct must have same length param lists");

      // Match up the parameter bindings.
      for (auto [actual, expected] : llvm::zip(actualDRT.getParamValues(),
                                               expectedDRT.getParamValues())) {
        PROP(matchParams(actual, expected));
      }
      return success();
    }
  }

  // Handle when both are StructTypes.
  if (auto actualDRT = dyn_cast<LIT::StructType>(actualType)) {
    if (auto expectedDRT = dyn_cast<LIT::StructType>(expectedType)) {
      // Ignore if these are two fundamentally different symbols.
      if (actualDRT.getSymbol() == expectedDRT.getSymbol()) {
        // Fail if the parameter lists fundamentally mismatch.
        assert(
            actualDRT.getParamValues().size() ==
                expectedDRT.getParamValues().size() &&
            "two instances of same struct must have same length param lists");

        // Match up the parameter bindings.
        for (auto [actual, expected] : llvm::zip(
                 actualDRT.getParamValues(), expectedDRT.getParamValues())) {
          PROP(matchParams(actual, expected));
        }
        return success();
      }
    }
  }

  // Handle various common POP types for convenience, starting with SIMDType.
  if (auto actual = dyn_cast<SIMDType>(actualType))
    if (auto expected = dyn_cast<SIMDType>(expectedType)) {
      PROP(matchParams(actual.getSize(), expected.getSize()));
      return matchParams(actual.getDType(), expected.getDType());
    }

  // POP::ArrayType.
  if (auto actual = dyn_cast<POP::ArrayType>(actualType))
    if (auto expected = dyn_cast<POP::ArrayType>(expectedType)) {
      PROP(matchParams(actual.getSize(), expected.getSize()));
      return matchTypes(actual.getElementType(), expected.getElementType());
    }

  // Handle RefType.
  if (auto actual = dyn_cast<RefType>(actualType))
    if (auto expected = dyn_cast<RefType>(expectedType)) {
      PROP(matchTypes(actual.getElementType(), expected.getElementType()));
      PROP(matchSingleEltStruct(actual.getOrigin(), expected.getOrigin()));
      return matchSingleEltStruct(actual.getAddressSpace(),
                                  expected.getAddressSpace());
    }

  // Handle OriginType.
  if (auto actual = dyn_cast<OriginType>(actualType))
    if (auto expected = dyn_cast<OriginType>(expectedType)) {
      // If the mutable bit is resolved, check for conversions from mut=true to
      // mut=false.
      if (!state.hasReferences(expectedType)) {
        if (!IREmitter::canZeroCostConvert(actualType, expectedType, shared,
                                           state.declScope,
                                           shared.noAssumptions)
                 .isTrue())
          return error(MatchFailure::Unclassified{});
        return success();
      }

      // Otherwise infer it.
      return matchSingleEltStruct(actual.isMutable(), expected.isMutable());
    }

  // Handle PointerType.
  if (auto actual = dyn_cast<PointerType>(actualType))
    if (auto expected = dyn_cast<PointerType>(expectedType)) {
      PROP(matchTypes(actual.getElementType(), expected.getElementType()));
      return matchSingleEltStruct(actual.getAddressSpace(),
                                  expected.getAddressSpace());
    }

  // Handle ParamListType.
  if (auto actual = dyn_cast<ParamListType>(actualType))
    if (auto expected = dyn_cast<ParamListType>(expectedType))
      return matchTypes(actual.getElementType(), expected.getElementType());

  // Handle RefPackType.
  if (auto actual = dyn_cast<RefPackType>(actualType))
    if (auto expected = dyn_cast<RefPackType>(expectedType)) {
      PROP(matchParams(actual.getVariadic(), expected.getVariadic()));
      PROP(matchSingleEltStruct(actual.getOrigin(), expected.getOrigin()));
      return matchParams(actual.getAddressSpace(), expected.getAddressSpace());
    }

  // Handle FuncTypeGeneratorType
  if (auto actual = dyn_cast<FnTypeGeneratorType>(actualType))
    if (auto expected = dyn_cast<FnTypeGeneratorType>(expectedType))
      return matchFunctionTypes(actual, expected);

  // Allowing match a FnLiteralType To a FuncType, but not vice versa.
  if (auto actual = dyn_cast<FnLiteralTypeGeneratorType>(actualType))
    if (auto expected = dyn_cast<FnTypeGeneratorType>(expectedType))
      return matchFunctionTypes(actual.getNonLiteralGeneratorType(), expected);

  // Handle GeneratorType
  if (auto actual = dyn_cast<GeneratorType>(actualType)) {
    if (auto expected = dyn_cast<GeneratorType>(expectedType)) {
      // See InferenceState::getParamIndexRefDepth's comments for what this
      // increment is for.
      auto depth = state.enterSignatureScope();

      if (isa<FuncType>(actual.getBody()) ||
          isa<FuncType>(expected.getBody())) {
        // success()ing two FnTypeGeneratorType should have been handled above
        assert(!isa<FuncType>(actual.getBody()) ||
               !isa<FuncType>(expected.getBody()));
        return error(MatchFailure::Unclassified{});
      }
      // This a simple type generator, match the input parameter types and body
      // type.
      ArrayRef<Type> actInputs = actual.getInputParamTypes();
      ArrayRef<Type> expInputs = expected.getInputParamTypes();
      if (actInputs.size() == expInputs.size()) {
        for (auto [ai, ei] : llvm::zip_equal(actInputs, expInputs))
          PROP(matchTypes(ai, ei));
        return matchTypes(actual.getBody(), expected.getBody());
      }
    }
  }

  // If the actual type is a reference to a parameter, it might be a local
  // parameter within a function.  The type checker will resolve this using the
  // metatype of the parameter, something like AnyStruct[someType].  This tells
  // us the actual type of the parameter.
  // TODO: Why isn't this a general solution?
  if (auto actualParamRef = dyn_cast<ParamType>(actualType)) {
    if (auto actualMetaType = ASTType(actualType).extractMetaType()) {
      if (auto meta = sugarDynCast<MetaType>(actualMetaType))
        return matchTypes(meta.getType(), expectedType);
    }
  }

  if (auto expectedTrait = dyn_cast<TraitType>(expectedType)) {
    if (auto expected = extractClosureSymbol(shared, expectedTrait)) {
      // We can infer from a parametric closure trait and a fn literal type.
      FnTypeGeneratorType fnSigActual = [&]() -> FnTypeGeneratorType {
        if (auto actual = extractClosureSymbol(
                shared, ASTType(actualType).getProvidedTrait(shared))) {
          return shared.getClosureFnSigWithoutSelf(actual);
        } else if (auto actual =
                       dyn_cast<FnLiteralTypeGeneratorMetaType>(actualType)) {
          return actual.getType().getNonLiteralGeneratorType();
        }
        return FnTypeGeneratorType();
      }();
      if (fnSigActual) {
        FnTypeGeneratorType fnSigExpected =
            shared.getClosureFnSigWithoutSelf(expected);
        // TODO: Be more specific about the matching failure!
        if (failed(matchFunctionTypes(fnSigActual, fnSigExpected)))
          return error(MatchFailure::Unclassified{});

        // The expected trait type might be refined.
        expectedType = state.evaluator.getReboundType(expectedType);
        // If at this point, we still can not infer a concrete closure trait,
        // then it is a hard error.
        if (auto paramIdx = state.findOneReference(expectedType))
          return error(MatchFailure::DependsOnUnresolved{*paramIdx});
      }
    }
  }

  // Handle meta type upcasting.
  // Assumptions needed: overload resolution for e.g.
  // repr[T: Writable](Tuple[*Ts]) inside a fn with `where AllWritable[*Ts]`.
  FailureOr<TriBool> typeUpCastable = IREmitter::canMetaTypeUpCastTo(
      shared, state.declScope.getLoc(), actualType, expectedType,
      &state.declScope);
  if (succeeded(typeUpCastable) && typeUpCastable->isTrue())
    return success();

  // Ok we have a failure, let's figure out why.

  // If the expected type has unresolved bindings that can't be inferred, then
  // we may have some other parameter that needs to be inferred before this
  // type can be matched.  Report that failure so the caller can decide what
  // to do about it.
  if (auto paramIdx = state.findOneReference(expectedType))
    return error(MatchFailure::DependsOnUnresolved{*paramIdx});

  // Otherwise we have a generalized mismatch.
  LLVM_DEBUG(llvm::errs() << "CANNOT INFER UNKNOWN TYPES:\n"; actualType.dump();
             expectedType.dump(); llvm::errs() << "\n");
  return error(MatchFailure::Unclassified{});
}

TypedAttr ParamMatcher::preAlignParam(TypedAttr attr) {
  // Look through type upcasts to the more derived type.
  attr = UpcastAttr::strip(attr);

  // If one or the other is a rebind, look through it if just processing sugar.
  auto actualOp = dyn_cast<ParamOperatorAttr>(attr);
  if (actualOp && actualOp.getOpcode() == POC::Rebind &&
      ASTType(actualOp.getType())
          .isEqualCanon(actualOp.getOperand(0).getType()))
    return preAlignParam(actualOp.getOperand(0));

  // TODO: we should move some of the fixableByUpcast logic here as well, such
  // that type-refinement, etc, handling can be reused.
  return attr;
}

LogicalResult ParamMatcher::matchParams(TypedAttr actualAttr,
                                        TypedAttr expectedAttr) {
  // Rebind expected attr such that a dependent parameter is updated properly in
  // cases like:
  // ParamType[x, x + 1] and x is inferred.
  //
  // TODO: This does not support out-of-order dependencies: ParamType[x + 1, x],
  // we need a more sophisticated worklist to handle it properly.
  expectedAttr = state.evaluator.getReboundAttribute(expectedAttr);

  // If the attrs trivial match then we're done and there is no inference to do.
  if (isEqualCanon(actualAttr, expectedAttr))
    return success();

  actualAttr = preAlignParam(actualAttr);
  expectedAttr = preAlignParam(expectedAttr);

  auto getTargetMetaTypeForTypeValue = [](Type targetMetaTp) -> Type {
    if (auto vaTp = sugarDynCast<ParamListType>(targetMetaTp))
      targetMetaTp = vaTp.getElementType();

    if (auto paramTp = sugarDynCast<ParamType>(targetMetaTp)) {
      // If the expected type is parameterized, we strip the meta type.
      // E.g.,
      //
      // def foo[
      //  elt_trait : type_of(AnyType & Foo),
      //  *elt : elt_trait
      // ] : ...
      //
      // foo() # we infer elt : !kgen.param_list<!AnyType & !Foo>
      auto metaType = paramTp.getParam().getType();
      return sugarCast<MetaType>(metaType).getType();
    };
    return targetMetaTp;
  };

  // Figure out how to realign the types of the actual/expected attrs.
  if (isEqualCanon(actualAttr.getType(), expectedAttr.getType())) {
    // If the types of both attributes are the same, no adjustment is needed.
  } else {
    InvertibleScope invertibleScope(*this);
    auto result = matchTypes(actualAttr.getType(), expectedAttr.getType());
    if (succeeded(result)) {
      // If they are different types but compatible then upcast actualAttr to
      // the expected type.
      IREmitter emitter(state.declScope, EC_TypeParamValue);

      // FIXME: We are running into problems because we have Actual values of
      // "FnTypeGeneratorType" that have named parameters in them, but expected
      // values that want index-based ones.  matchFunctionTypes should convert
      // the former to the latter and we should remove this redundant check for
      // implicit convertibility.

      auto expectedType = getCanonicalType(expectedAttr.getType());
      expectedAttr = state.evaluator.getReboundAttribute(expectedAttr);
      expectedType = state.evaluator.getReboundType(expectedType);
      if (IREmitter::canImplicitlyConvertToType(
              {actualAttr, expr}, expectedType, emitter.getDeclScope(),
              shared.noAssumptions)) {
        actualAttr = emitter.emitPValue({actualAttr, expr}, EC_TypeParamValue,
                                        expectedType);
        assert(actualAttr && "conversion is double checked");

        if (isEqualCanon(actualAttr, expectedAttr))
          return success();
      }
    } else {
      // Ok something failed, swallow the error and try the next option.
      invertibleScope.revert();

      // If this is a type expression, try align the type (if possible) before
      // concluding type inconvertibility. This turns things like:
      // #kgen.type<!Int> : !lit.trait<!AnyType> to
      // #kgen.type<!Int> : !lit.trait<!Copyable>
      // Then we can correctly check type value convertibility between
      // #kgen.type<!Int> : !lit.trait<!AnyType> and
      // #param.ref<....> : !lit.trait<!Copyable>
      bool fixableByUpCast = false;
      // Why the rejecting upcast failed; carried into TypeConflict below.
      std::optional<ConstraintResult> upCastFailure;
      if (LIT::isTypeExpr(actualAttr) ||
          LIT::isVariadicOfTypeExpr(actualAttr)) {
        auto targetMT = getTargetMetaTypeForTypeValue(expectedAttr.getType());
        ArrayRef<TypedAttr> toCheck(actualAttr);
        if (auto va = sugarDynCast<ParamListAttr>(actualAttr))
          toCheck = va.getValues();

        TypedAttr assumptions = isa<TraitType>(targetMT)
                                    ? state.declScope.getScopeAssumptions()
                                    : shared.noAssumptions;

        fixableByUpCast =
            !state.hasReferences(targetMT) &&
            llvm::all_of(toCheck, [&](TypedAttr typeExpr) {
              assert(LIT::isTypeExpr(typeExpr));
              // Try get the tightest possible metatype bound.
              Type tightestBound = ASTType(typeExpr).extractMetaType();
              if (!tightestBound) {
                // `struct __MLIRType` is the corner case here :(.
                tightestBound = typeExpr.getType();
              }
              FailureOr<ConstraintResult> upCastable =
                  IREmitter::canMetaTypeUpCastToWithDetails(
                      shared, state.declScope.getLoc(), tightestBound, targetMT,
                      &state.declScope, /*scopeDependent=*/nullptr);
              if (succeeded(upCastable) && upCastable->isYes())
                return true;
              if (succeeded(upCastable))
                upCastFailure = std::move(*upCastable);

              if (!isTriviallyTrueProposition(assumptions)) {
                if (auto targetTrait = dyn_cast<TraitType>(targetMT)) {
                  return (LIT::attrConformsToTraitUnderAssumptions(
                      typeExpr, targetTrait, shared, assumptions));
                }
              }
              return false;
            });

        if (fixableByUpCast) {
          SmallVector<TypedAttr> casted =
              llvm::map_to_vector(toCheck, [targetMT](TypedAttr toMap) {
                return UpcastAttr::get(targetMT, UpcastAttr::strip(toMap));
              });

          if (auto va = sugarDynCast<ParamListAttr>(actualAttr))
            actualAttr =
                ParamListAttr::get(casted, ParamListType::get(targetMT));
          else
            actualAttr = casted.front();

          auto matchFixed =
              matchTypes(actualAttr.getType(), expectedAttr.getType());
          // Fixable yet unable to match, propagate the error.
          if (failed(matchFixed))
            return failure();

          // If we found an exact match, we're done.
          if (isEqualCanon(actualAttr, expectedAttr))
            return success();
        }
      }

      if (!fixableByUpCast) {
        if (auto ire = dyn_cast<ParamIndexRefAttr>(expectedAttr)) {
          return error(MatchFailure::TypeConflict{
              ire.getIndex(), expectedAttr.getType(), actualAttr.getType(),
              /*upCastFailure=*/std::move(upCastFailure)});
        }
        return error(MatchFailure::Unclassified{});
      }
    }
  }

  // Match two casts if the target type aligns.
  auto actualCast = dyn_cast<CastFromBuiltinAttr>(actualAttr);
  auto expectedCast = dyn_cast<CastFromBuiltinAttr>(expectedAttr);
  if (actualCast && expectedCast &&
      isEqualCanon(actualCast.getType(), expectedCast.getType())) {
    return matchParams(actualCast.getArg(), expectedCast.getArg());
  }

  // If we are dealing with two type constants, we match their values.
  auto actualTypeConst = dyn_cast<TypeParamAttr>(actualAttr);
  auto expectedTypeConst = dyn_cast<TypeParamAttr>(expectedAttr);
  if (actualTypeConst && expectedTypeConst)
    return matchTypes(actualTypeConst.getMlirType(),
                      expectedTypeConst.getMlirType());

  // If both parameters are operator expressions, match them up lexically.
  auto actualOp = dyn_cast<ParamOperatorAttr>(actualAttr);
  auto expectedOp = dyn_cast<ParamOperatorAttr>(expectedAttr);
  if (actualOp && expectedOp &&
      actualOp.getOpcode() == expectedOp.getOpcode() &&
      actualOp.getNumOperands() == expectedOp.getNumOperands()) {
    for (auto [a, b] :
         llvm::zip(actualOp.getOperands(), expectedOp.getOperands())) {
      PROP(matchParams(a, b));
    }
    return success();
  }

  // If both parameters are GetWitnessAttrs, match up the insides.
  if (auto actualGetWitness = dyn_cast<GetWitnessAttr>(actualAttr)) {
    if (auto expectedGetWitness = dyn_cast<GetWitnessAttr>(expectedAttr)) {
      // The trait name and witness name are immediates, not parameters, so they
      // must match exactly.
      if (actualGetWitness.getTraitSymbol() ==
              expectedGetWitness.getTraitSymbol() &&
          actualGetWitness.getWitnessName() ==
              expectedGetWitness.getWitnessName()) {
        return matchParams(actualGetWitness.getTypeValue(),
                           expectedGetWitness.getTypeValue());
      }
    }
  }

  // If the expected value is the parameter declaration remember the binding!
  if (auto ire = dyn_cast<ParamIndexRefAttr>(expectedAttr)) {
    // Check if this ParamIndexRefAttr is referring to a param-decl in the
    // ParameterInferenceState's original scope. See
    // InferenceState::getParamIndexRefDepth's comments for more about this.
    if (ire.getDepth() == state.getParamIndexRefDepth()) {
      Type expectedType = expectedAttr.getType();

      expectedType = state.evaluator.getReboundType(expectedType);
      // If the types don't agree, attempt an implicit conversion between the
      // actual value and the expected type.
      if (!isEqualCanon(actualAttr.getType(), expectedType)) {
        // We can only see subtypes in type values, all other values must be
        // aligned perfectly.
        IREmitter emitter(state.declScope, EC_TypeParamValue);
        ASTExprAnd<CValue> toConvert = {actualAttr, expr};
        actualAttr =
            emitter.emitPValue(toConvert, EC_TypeParamValue, expectedType);
        // FIXME: Figure out why this is happening in invalid code.  Something
        // else not propagating failures aggressively?
        if (!actualAttr)
          return error(MatchFailure::Unclassified{});

        assert(actualAttr && "Already checked implicit convertibility");
        assert(isEqualCanon(actualAttr.getType(), expectedType));
      }

      size_t parameterIndex = ire.getIndex();
      assert(parameterIndex < state.evaluator.getNumIndexBindings() &&
             "out-of-bound parameter reference");

      TypedAttr inferredValue =
          state.evaluator.getIndexBindings()[parameterIndex];
      // If this is a new parameter we've inferred, huzzah, remember it.
      if (!inferredValue) {
        if (state.isExplicitlyUnbound(parameterIndex))
          return error(MatchFailure::UnboundButInferrable{parameterIndex});

        state.setInferredValue(parameterIndex, actualAttr);
        return success();
      }

      // If we saw this parameter before, make sure it is compatible with
      // (or more specific than) the other values we've inferred.
      if (!isEqualCanon(inferredValue, actualAttr)) {
        return error(MatchFailure::ValueConflict{parameterIndex, inferredValue,
                                                 actualAttr});
      }
      return success();
    }
    // This is not a free variable, they have to match perfectly, if we reach
    // this point, then the inference failed.
    if (ire.getDepth() < state.getParamIndexRefDepth())
      return error(MatchFailure::Unclassified{});
    // If this is some parameter other than the one we're inferring, assume it
    // will work out.
    return success();
  }

  if (auto actualVar = dyn_cast<ParamListAttr>(actualAttr)) {
    if (auto expectedVar = dyn_cast<ParamListAttr>(expectedAttr)) {
      if (actualVar.getValues().size() != expectedVar.getValues().size())
        return error(MatchFailure::Unclassified{});
      for (auto [act, exp] :
           llvm::zip(actualVar.getValues(), expectedVar.getValues())) {
        PROP(matchParams(act, exp));
      }
      return success();
    }
  }

  if (auto actual = dyn_cast<POP::ArrayAttr>(actualAttr)) {
    if (auto expected = dyn_cast<POP::ArrayAttr>(expectedAttr)) {
      if (actual.getValues().size() != expected.getValues().size())
        return error(MatchFailure::Unclassified{});
      for (auto [act, exp] :
           llvm::zip(actual.getValues(), expected.getValues())) {
        PROP(matchParams(act, exp));
      }
      return success();
    }
  }

  if (auto actualSym = FuncSymbolGenerator::dynCast(actualAttr)) {
    if (auto expectedSym = FuncSymbolGenerator::dynCast(expectedAttr)) {
      if (actualSym.getSymbol() != expectedSym.getSymbol() ||
          actualSym.getInputParamTypes() != expectedSym.getInputParamTypes())
        return error(MatchFailure::Unclassified{});
      FuncSymbolAttr actualFn = actualSym.getFuncSymbol();
      FuncSymbolAttr expectedFn = expectedSym.getFuncSymbol();
      // We are entering the generator body, increase the depth
      auto depth = state.enterSignatureScope();
      for (auto [act, exp] : llvm::zip_equal(actualFn.getParamValues(),
                                             expectedFn.getParamValues()))
        PROP(matchParams(act, exp));
      return success();
    }
  }

  if (auto actualBind = dyn_cast<BindParamsAttr>(actualAttr)) {
    if (auto expectedBind = dyn_cast<BindParamsAttr>(expectedAttr)) {
      ParamsBindingArrayAttr actualParams = actualBind.getParams();
      ParamsBindingArrayAttr expectedParams = expectedBind.getParams();
      if (actualParams.getBoundMask() == expectedParams.getBoundMask()) {
        PROP(matchParams(actualBind.getGenerator(),
                         expectedBind.getGenerator()));
        for (auto [act, exp] : llvm::zip(actualParams.getBoundValues(),
                                         expectedParams.getBoundValues())) {
          PROP(matchParams(act, exp));
        }
        // The discharged body constraints are derived from the generator and
        // parameter values, so once those match they must agree as well.
        assert(actualBind.getDischarged() == expectedBind.getDischarged() &&
               "bind_params matched but disagree on discharged constraints");
        return success();
      }
    }
  }

  // StoreToMem occurs in parameter expressions in types.
  if (auto actualStore = dyn_cast<StoreToMemAttr>(actualAttr)) {
    if (auto expectedStore = dyn_cast<StoreToMemAttr>(expectedAttr))
      return matchParams(actualStore.getValue(), expectedStore.getValue());
  }

  // StructExtractAttr can also line up.
  if (auto actualExtract = dyn_cast<LIT::StructExtractAttr>(actualAttr)) {
    if (auto expectedExtract = dyn_cast<LIT::StructExtractAttr>(expectedAttr)) {
      if (actualExtract.getField() == expectedExtract.getField())
        return matchParams(actualExtract.getStructValue(),
                           expectedExtract.getStructValue());
    }
  }

  // `param_list.get` projections line up when their indices match
  if (auto actualGet = dyn_cast<ParamListGetAttr>(actualAttr)) {
    if (auto expectedGet = dyn_cast<ParamListGetAttr>(expectedAttr)) {
      PROP(matchParams(actualGet.getIndex(), expectedGet.getIndex()));
      return matchParams(actualGet.getParamList(), expectedGet.getParamList());
    }
  }

  if (auto actualSet = dyn_cast<OriginSetAttr>(actualAttr)) {
    if (auto expectedSet = dyn_cast<OriginSetAttr>(expectedAttr)) {
      // HACK: To phase this in, permit implicitly downcasting to the empty set.
      // This will go away when the default capturing syntax is changed to the
      // any set.
      if (expectedSet.getOperands().empty())
        return success();
      if (actualSet.getOperands().size() != expectedSet.getOperands().size())
        return error(MatchFailure::Unclassified{});
      for (auto [actual, expected] : llvm::zip_equal(
               actualSet.getOperands(), expectedSet.getOperands())) {
        PROP(matchParams(actual, expected));
      }
      return success();
    }
  }

  // Check struct values fieldwise.
  if (auto actualStruct = dyn_cast<LITStructAttr>(actualAttr)) {
    if (auto expectedStruct = dyn_cast<LITStructAttr>(expectedAttr)) {
      if (actualStruct.getType() == expectedStruct.getType()) {
        assert(actualStruct.getValues().size() ==
                   expectedStruct.getValues().size() &&
               "struct of same types disagree on fields");
        for (auto [act, exp] :
             llvm::zip(actualStruct.getValues(), expectedStruct.getValues())) {
          assert(std::get<0>(act) == std::get<0>(exp) && "field name mismatch");
          PROP(matchParams(std::get<1>(act), std::get<1>(exp)));
        }
        return success();
      }
    }
  }

  if (auto actualTab = dyn_cast<ParamListTabulateAttr>(actualAttr)) {
    if (auto expectedTab = dyn_cast<ParamListTabulateAttr>(expectedAttr)) {
      PROP(matchParams(actualTab.getCount(), expectedTab.getCount()));
      PROP(matchParams(actualTab.getGenerator(), expectedTab.getGenerator()));
      return success();
    }
  }

  // We look through non-builtin-apply sugar always.  For builtin apply's, we
  // want to do inference on the sugar itself, because we want to treat x+y
  // as unequal to y+x unless canonically equal.
  auto actualSugar = dyn_cast<SugarAttr>(actualAttr);
  auto expectedSugar = dyn_cast<SugarAttr>(expectedAttr);
  if (actualSugar && expectedSugar &&
      expectedSugar.getKind() == SugarKind::AlwaysInlineBuiltin) {
    if (actualSugar.getCanonical() == expectedSugar.getCanonical())
      return success();
    return matchParams(actualSugar.getSugared(), expectedSugar.getSugared());
  }
  if (actualSugar)
    return matchParams(actualSugar.getExpanded(), expectedAttr);
  if (expectedSugar)
    return matchParams(actualAttr, expectedSugar.getExpanded());

  // If we are matching a type against a downcast (which is from some parametric
  // type) check to see if we can match the actual type against the downcasted
  // type. The actualAttr will have upcasts already stripped from it.
  if (auto down = dyn_cast<DowncastAttr>(expectedAttr)) {
    if (isEqualCanon(actualAttr.getType(), down.getType()))
      return matchParams(actualAttr, down.getInputTypeValue());
  }

  // Ok we have a failure, let's figure out why.

  // If the expected value has unresolved bindings that can't be inferred, then
  // we may have some other parameter that needs to be inferred before this
  // value can be matched.  Report that failure so the caller can decide what
  // to do about it.
  if (auto paramIdx = state.findOneReference(expectedAttr)) {
    assert(!isa<ParamIndexRefAttr>(expectedAttr) &&
           "should have inferred this above");
    return error(MatchFailure::DependsOnUnresolved{*paramIdx});
  }

  // Otherwise we have a generalized mismatch.
  LLVM_DEBUG(llvm::errs() << "CANNOT INFER UNKNOWN ATTRS:\n"; actualAttr.dump();
             expectedAttr.dump(); llvm::errs() << "\n");
  return error(MatchFailure::Unclassified{});
}

// Special Hack (tm) for matching mlir values for pointers and references to
// single-element structs.
//
// Things like pointers are defined like this:
//   struct YourPointer[type: ..., address_space: AddressSpace]:
//     def __init__(out self, ref [_] address: type):
//
// When inferring the "address_space" constructor from a !lit.ref that holds it.
// In the !lit.ref, we have (e.g. "3" or some parameter) as an index value.
// However, we need to realize a value for the address_space parameter,
// which is a struct of a struct of an index.
//
// This ends up looking like:
//   ActualAttr = 3 : index
//   Expected=#lit.struct.extract<:@Int #lit.struct.extract<:@AddressSpace
//          *(0,3), "_value">, "_mlir_value"> : index
//
// The "right" solution is to change pointer and reference to take an
// AddressSpace directly.  Until then we do a special hack for these things.
LogicalResult ParamMatcher::matchSingleEltStruct(TypedAttr actualOrig,
                                                 TypedAttr expectedOrig) {
  expectedOrig = state.evaluator.getReboundAttribute(expectedOrig);
  auto actual = ParamOperatorAttr::stripRebind(actualOrig);
  auto expected = ParamOperatorAttr::stripRebind(expectedOrig);

  if (actual == expected)
    return success();

  // If it is an extract from a known struct, then we know there is one field in
  // the struct - we can form a StructAttr around our actual value and recurse.
  if (auto expExtract = sugarDynCast<LIT::StructExtractAttr>(expected)) {
    // If these are two lined up extracts, look through them.
    if (auto actExtract = sugarDynCast<LIT::StructExtractAttr>(actual)) {
      if (expExtract.getField() == actExtract.getField())
        return matchSingleEltStruct(actExtract.getStructValue(),
                                    expExtract.getStructValue());
    }

    // See if we can infer anything from the types, this allows us to infer
    // 'is_mut' parameter from "origin<1>" and "origin<is_mut>".
    PROP(matchTypes(actual.getType(), expected.getType()));
    expExtract = cast<LIT::StructExtractAttr>(
        state.evaluator.getReboundAttribute(expExtract));

    // Ok, we have a struct that seems like it could line up.  See if we can
    // implicitly construct this from a value of this type.  If so, then we
    // assume it is a value-wise initializer that we can infer from.
    //
    // TODO: We could make this more strict by using a keyword argument for the
    // argument value instead of an implicit conv.
    auto expStruct = expExtract.getStructValue();
    // Figure out if the struct is something we can handle.
    auto expDRT = sugarCast<LIT::StructType>(expStruct.getType());

    // Conservatively only handle the types we know have a single field.  We
    // special case these ones to avoid name lookup in common cases.
    if (expDRT.getName().strref() != "AddressSpace" &&
        expDRT.getName().strref() != "SIMDLength" &&
        expDRT.getName().strref() != "Bool" &&
        expDRT.getName().strref() != "Int") {
      // For non-trivial types like Origin[IsMut], we may need to infer
      // parameters, so do a full conversion check.

      // Convert Origin[*(0, 0)] to Origin[?] so we can infer the parameter(s).
      auto nonParamDRT = ASTType(expDRT).extractAndRelinkParamRef(shared);
      CallOperands ctorOperands(CallSyntax::kImplicitConvert, expr,
                                EC_TypeParamValue, {{actual, expr}});
      FailureOr<CalleeResult> pValue = OverloadSet::canConstructType(
          nonParamDRT, ctorOperands, state.declScope);
      if (failed(pValue) || !pValue->isYes())
        return error(MatchFailure::Unclassified{});

      // If we succeeded, figure out what the concrete type being inferred would
      // be with any parameters bound.
      auto initSig = sugarCast<FnTypeGeneratorType>(pValue->getYes().getType());
      // The constructed type is the result of the initializer.
      assert(initSig.getNumArguments() != 0);
      expDRT = sugarCast<LIT::StructType>(initSig.getUserResultType());

      // Finally, perform any implicit conversion of the actual value to
      // whatever the 'value' would provide.
      auto argRVType = RefType::stripRefConvention(initSig.getArgument(0),
                                                   initSig.getArgConvention(0));

      if (actual.getType() != argRVType &&
          IREmitter::canZeroCostConvert(actual.getType(), argRVType, shared,
                                        state.declScope, shared.noAssumptions)
              .isTrue()) {
        actual = IREmitter::emitZeroCostConvert(actual, argRVType, shared);
      }
    }

    // Now that we know the actual type, we can infer against a wrapped struct,
    // which can then infer from nested items etc.
    std::tuple<StringAttr, TypedAttr> actualField(expExtract.getField(),
                                                  actual);
    auto wrappedActual = LITStructAttr::get(actualField, expDRT);
    return matchSingleEltStruct(wrappedActual, expStruct);
  }

  return matchParams(actualOrig, expectedOrig);
}
