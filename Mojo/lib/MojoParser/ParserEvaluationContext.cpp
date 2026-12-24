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

#include "ParserEvaluationContext.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/LITDialect/LITOps.h"
#include "Mojo/LITDialect/LITUtils.h"
#include "Mojo/MojoParser/ASTDecl.h"
#include "Mojo/MojoParser/DeclResolver.h"
#include "Mojo/MojoParser/SharedState.h"
#include "Traits.h"

using namespace M;
using namespace KGEN;
using namespace LIT;

//===----------------------------------------------------------------------===//
// Struct Reflection Helpers
//===----------------------------------------------------------------------===//

FailureOr<ResolvedStructHandle>
ParserEvaluationContext::resolveStructOp(TypedAttr typeValue,
                                         bool /*acceptAsync*/) {
  // Parser doesn't support async concretization, so acceptAsync is ignored -
  // we always return the generator.
  auto typeParam =
      sugarDynCast<TypeParamAttr>(KGEN::stripIdentityWrappers(typeValue));
  if (!typeParam)
    return failure();

  // Typically, this is a LIT struct type.
  if (auto resolvedType =
          sugarDynCast<LIT::StructType>(typeParam.getTypeValue())) {
    // Decls from a bytecode package are registered lazily, so the struct may
    // not have been seen yet: resolve it on demand rather than assuming that
    // whoever produced this type already forced it.
    ASTDecl *decl = shared.resolveAndGetTypeDecl(
        resolvedType.getSymbol(), shared.getTopLevelDecl().getLoc());
    assert(decl);
    auto *structDecl = cast<StructASTDecl>(decl);
    StructDeclOp structDeclOp = structDecl->getOp();

    if (failed(shared.declResolver->resolveBody(*structDecl,
                                                structDecl->getLoc())))
      return failure();

    // Return the decl. instance is null since this is not an IREvaluator
    // context.
    return ResolvedStructHandle{
        cast<StructDeclInterface>(structDeclOp.getOperation()),
        resolvedType.getParamValues(), structDecl,
        /*instance=*/nullptr};
  }
  return failure();
}

/// Read the marker set during field signature resolution. In `var x: Int =
/// f()`, the parser knows there is a default before it has resolved the call to
/// `f`.
FailureOr<bool>
ParserEvaluationContext::hasStructFieldDefault(ResolvedStructHandle resolved,
                                               size_t index) {
  auto fields = static_cast<StructASTDecl *>(resolved.handle)->getFieldDecls();
  if (index >= fields.size())
    return ParameterEvaluationContext::hasStructFieldDefault(resolved, index);
  return fields[index]->hasDefaultValue();
}

/// Resolve only the requested initializer and leave its struct parameters
/// unbound for the caller. Inferred defaults already have an IR value because
/// signature resolution needs it to determine the field type.
FailureOr<TypedAttr> ParserEvaluationContext::resolveStructFieldDefault(
    ResolvedStructHandle resolved, size_t index) {
  auto &decl = *static_cast<StructASTDecl *>(resolved.handle);
  auto fields = decl.getFieldDecls();
  if (index >= fields.size())
    return ParameterEvaluationContext::resolveStructFieldDefault(resolved,
                                                                 index);

  auto *field = fields[index];
  if (field->hasDefaultValue() && !field->getOp().getInitValueAttr() &&
      failed(shared.declResolver->resolveBody(*field, field->getLoc())))
    return failure();
  return field->getOp().getInitValueAttr();
}

FuncInterface
ParserEvaluationContext::resolveFunctionDecl(SymbolRefAttr symbol) {
  ASTDecl *decl = shared.declResolver->getDeclForFuncSymbol(symbol);
  if (auto *defDecl = dyn_cast_or_null<DefASTDecl>(decl))
    return defDecl->getOp();
  return nullptr;
}

Operation *ParserEvaluationContext::resolveConformanceForStruct(
    ResolvedStructHandle resolved, TraitSymbolAttr traitSymbol,
    StringAttr witnessName) {
  auto *astDecl = static_cast<ASTDecl *>(resolved.handle);

  // Typically, this is a StructDeclOp created by the parser.
  auto *structDecl = dyn_cast<StructASTDecl>(astDecl);
  if (!structDecl)
    return nullptr;
  ConformanceASTDecl *conformDecl = structDecl->lookupConformance(traitSymbol);
  if (!conformDecl ||
      failed(resolveConformanceMember(*conformDecl, witnessName)))
    return nullptr;
  return conformDecl->getOp();
}

void ParserEvaluationContext::withEvaluator(
    ArrayRef<ParamDeclAttr> paramDecls, ArrayRef<TypedAttr> paramValues,
    llvm::function_ref<void(ParameterEvaluator &)> callback) {
  ParameterEvaluator evaluator(paramDecls, paramValues);
  evaluator.setEvaluationContext(this);
  callback(evaluator);
}

FailureOr<TypedAttr> ParserEvaluationContext::evaluateContextSpecific(
    ContextuallyEvaluatedAttrInterface attr) {
  TypedAttr typedAttr = dyn_cast<TypedAttr>((Attribute)attr);

  // Handle TypeConformsToTraitAttr.
  if (auto conformsTo =
          sugarDynCastIfPresent<TypeConformsToTraitAttr>(typedAttr)) {
    auto traitDeclResolver = [&](SymbolRefAttr symbol) -> TraitDeclOp {
      ASTDecl &decl = shared.declResolver->getDeclForTypeSymbol(symbol);
      return cast<TraitASTDecl>(decl).getOp();
    };

    // Try LIT-specific trait type folding first, then fall back to the attr
    // folder for struct resolution.
    FailureOr<TypedAttr> result =
        simplifyConformsToAgainstTypeValue(conformsTo, traitDeclResolver);
    if (succeeded(result))
      return result;

    return conformsTo.evaluateWithContext(*this);
  }

  // For now, only fold IsSubTraitAttr in parser context, un-foldable parametric
  // trait will be erased after lowerLIT.
  // TODO: preserve trait symbols in KGEN.
  if (auto isRefinedTrait =
          sugarDynCastIfPresent<IsRefinedTypeAttr>(typedAttr)) {
    auto sourceType = ASTType(isRefinedTrait.getSourceType());
    if (auto targetTrait =
            sugarDynCast<TraitType>(ASTType(isRefinedTrait.getTargetType()))) {
      TriBool foldResult =
          sourceType.doesConformTo(targetTrait, shared, shared.noAssumptions);
      if (foldResult.isUnknown())
        return failure(); // un-foldable

      return TypedAttr(SIMDAttr::getScalarBool(isRefinedTrait.getContext(),
                                               foldResult.isTrue()));
    }
  }

  // Handle DowncastAttr.
  if (auto downcast = sugarDynCastIfPresent<DowncastAttr>(typedAttr)) {
    if (TypedAttr folded = LIT::foldDowncastToStructType(downcast))
      return folded;
    // If we are downcasting a more-refined trait to a less-refined trait, use
    // the more refined trait.
    if (TraitType toTrait = sugarDynCast<TraitType>(downcast.getType())) {
      auto fromType = ASTType(downcast.getInputTypeValue());
      bool fromImpliesTo =
          fromType.doesConformTo(toTrait, shared, shared.noAssumptions)
              .isTrue();
      if (fromImpliesTo)
        return UpcastAttr::get(downcast.getType(),
                               downcast.getInputTypeValue());
      // canonicalize downcast<:ft T, tt> into
      // upcast<:tt, downcast<:ft T, tt & ft>
      if (auto from = sugarDynCast<TraitType>(fromType.extractMetaType())) {
        SmallVector<TraitSymbolAttr> symbols(from.getSymbols());
        llvm::append_range(symbols, toTrait.getSymbols());
        sortAndDeduplicateTraitSymbols(symbols);

        auto allTraits = TraitType::get(from.getContext(), symbols, {});

        auto ret = UpcastAttr::get(
            downcast.getType(),
            DowncastAttr::get(allTraits, downcast.getInputTypeValue()));

        return ret;
      }
    }
  }

  // Otherwise, this is not something we can evaluate, which is ok, because
  // the parser won't be able to evaluate everything. The user is expected to
  // use rebind in these cases.
  return failure();
}
