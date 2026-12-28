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
// This file contains evaluation/folding implementations for KGEN attributes.
// These methods implement
// ContextuallyEvaluatedAttrInterface::evaluateWithContext.
//
//===----------------------------------------------------------------------===//

#include "Mojo/KGENDialect/FoldUtils.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENParameters.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/KGENDialect/ParameterEvaluator.h"
#include "Support/MDialect/MTypeInterfaces.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseSet.h"

using namespace M;
using namespace KGEN;

//===----------------------------------------------------------------------===//
// ParamListReduceAttr
//===----------------------------------------------------------------------===//

FailureOr<TypedAttr> ParamListReduceAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  auto paramList = sugarDynCast<ParamListAttr>(getParamList());
  auto reducer = sugarDynCast<GeneratorAttr>(getGenerator());

  if (!paramList || !reducer)
    return failure();

  // We have a concrete value for both the generator/variadic, then fold
  unsigned eltCnt = paramList.getValues().size();
  TypedAttr reducedVal = sugarCast<TypedAttr>(getBase());
  for (unsigned i = 0; i < eltCnt; ++i) {
    IntegerAttr vaIdx =
        IntegerAttr::get(IndexType::get(paramList.getContext()), i);
    GeneratorAttr spGen = reducer.getSpecializedGenerator(
        ParamsBindingArrayAttr::get(getContext(),
                                    {reducedVal, paramList, vaIdx}),
        &context);
    if (!spGen)
      return TypedAttr();
    // This should never happen, we should have verified VariadicMapAttr.
    assert(spGen.isFullyBound() && "invalid form of variadic map");
    reducedVal = spGen.getInstantiatedValue();
  }

  return {reducedVal};
}

//===----------------------------------------------------------------------===//
// ParamListTabulateAttr
//===----------------------------------------------------------------------===//

FailureOr<TypedAttr> ParamListTabulateAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  auto cntAttr = sugarDynCast<IntegerAttr>(getCount());
  auto genAttr = sugarDynCast<GeneratorAttr>(getGenerator());
  if (!cntAttr || !genAttr)
    return failure();

  int64_t n = cntAttr.getInt();
  if (n < 0)
    return failure();

  SmallVector<TypedAttr> values;
  values.reserve(n);
  for (int64_t i = 0; i < n; ++i) {
    IntegerAttr idxAttr = IntegerAttr::get(IndexType::get(getContext()), i);
    GeneratorAttr spGen = genAttr.getSpecializedGenerator(
        ParamsBindingArrayAttr::get(getContext(), {idxAttr}), &context);
    if (!spGen)
      return TypedAttr();
    if (!spGen.isFullyBound())
      return failure();
    values.push_back(sugarCast<TypedAttr>(spGen.getInstantiatedValue()));
  }
  return {ParamListAttr::get(values, getType())};
}

//===----------------------------------------------------------------------===//
// GetWitnessAttr
//===----------------------------------------------------------------------===//

FailureOr<TypedAttr>
GetWitnessAttr::evaluateWithContext(ParameterEvaluationContext &context) const {
  // Returns nullopt when `handle` has no matching conformance.
  auto simplifyFrom =
      [&](ResolvedStructHandle handle) -> std::optional<FailureOr<TypedAttr>> {
    Operation *conformanceOp = context.resolveConformanceForStruct(
        handle, getTraitSymbol(), getWitnessName());
    if (!conformanceOp)
      return std::nullopt;

    FailureOr<TypedAttr> result = failure();
    context.withEvaluator(handle.decl.getInputParams(), handle.paramValues,
                          [&](ParameterEvaluator &evaluator) {
                            result = simplify(
                                cast<ConformanceOp>(conformanceOp), &evaluator);
                          });
    if (failed(result))
      context.emitMaterializationError(
          "failed to locate witness entry '" + getWitnessName().getValue() +
          "' for trait '" + getTraitSymbol().getFlattenedName().getValue() +
          "'");
    return result;
  };

  // First, look for the requested conformance directly on the anchor type.
  FailureOr<ResolvedStructHandle> resolvedOr =
      context.resolveStructOp(getTypeValue(), /*acceptAsync=*/false);
  if (succeeded(resolvedOr)) {
    if (auto result = simplifyFrom(*resolvedOr))
      return *result;
  }

  // The anchor type does not itself carry the requested conformance, or is not
  // yet resolvable. Check the extension conformance table.
  if (auto extension =
          sugarDynCast<ExtensionAttr>(SugarAttr::strip(getTypeValue()))) {
    for (TypedAttr ext : extension.getExtensions()) {
      FailureOr<ResolvedStructHandle> extResolvedOr =
          context.resolveStructOp(ext, /*acceptAsync=*/false);
      if (failed(extResolvedOr))
        return failure();
      if (auto result = simplifyFrom(*extResolvedOr))
        return *result;
    }
  }

  // Neither the anchor nor any extension provided the conformance. If the
  // anchor was resolvable this is an error, unless a parent folds without
  // the witness: `and(get_witness<T, Tr, ...>, conforms_to(T, Tr))` is false
  // for a `T` that does not conform, whichever operand canonicalization
  // puts first.
  if (succeeded(resolvedOr))
    context.emitMaterializationError(
        "struct '" +
            SymbolTable::getSymbolName(resolvedOr->decl.getOperation())
                .getValue() +
            "' does not have witness table for trait '" +
            getTraitSymbol().getFlattenedName().getValue() + "'",
        MaterializationErrorKind::Unfolded);
  return failure();
}

//===----------------------------------------------------------------------===//
// ParamOperatorAttr
//===----------------------------------------------------------------------===//

/// Returns the message for a constant shift amount outside the bit width of
/// the shifted operand, if `op` is such a shift.
static std::optional<std::string>
getShiftOutOfRangeMessage(ParamOperatorAttr op, TargetInfoAttr target) {
  if (op.getOpcode() != POC::Shr && op.getOpcode() != POC::Shl)
    return std::nullopt;
  ArrayRef<TypedAttr> operands = op.getOperands();
  if (operands.size() != 2)
    return std::nullopt;
  auto lhsType = sugarDynCast<SIMDType>(operands[0].getType());
  auto rhs = sugarDynCast<SIMDAttr>(operands[1]);
  if (!lhsType || !rhs)
    return std::nullopt;
  std::optional<KGENDType> dtype = lhsType.getResolvedDType();
  if (!dtype)
    return std::nullopt;
  int64_t width = dtype->getWidthInBits(target);
  if (width <= 0)
    return std::nullopt;
  for (const DTypeValue &lane : rhs.getValues()) {
    const APSInt &amount = lane.getData();
    if (amount.isNegative() || amount.uge(width)) {
      SmallVector<char, 16> amountStr;
      amount.toString(amountStr);
      return "shift amount " + std::string(amountStr.data(), amountStr.size()) +
             " is outside the valid range 0.." + std::to_string(width - 1) +
             " for " + getTypeAsString(operands[0].getType()).str();
    }
  }
  return std::nullopt;
}

/// An operator whose operands are all constants and that still did not fold
/// never will.
static void diagnoseUnfoldedOperator(ParamOperatorAttr op,
                                     ParameterEvaluationContext &context) {
  if (!context.isMaterializationContext())
    return;
  // An operand that still evaluates with context is not yet a value, and
  // checking for that is cheaper than `isSimpleConstant`.
  ArrayRef<TypedAttr> operands = op.getOperands();
  if (llvm::any_of(operands, llvm::IsaPred<ContextuallyEvaluatedAttrInterface>))
    return;
  if (!llvm::all_of(operands, ParameterAttr::isSimpleConstant))
    return;
  if (std::optional<std::string> message =
          getShiftOutOfRangeMessage(op, context.getTargetInfo()))
    return context.emitMaterializationError(*message,
                                            MaterializationErrorKind::Unfolded);
  context.emitMaterializationError("could not simplify operator " +
                                       getParamAsString(op),
                                   MaterializationErrorKind::Unfolded);
}

// FIXME(MOCO-4110): The reason why we need to extend
// `ParamOperatorAttr::evaluateWithContext` here is because
// `ContextuallyEvaluatedAttrInterface` is **NOT** always created with a
// context. For things like `TypeConformsToTraitAttr` that canonicalizes to a
// `ParamOperatorAttr` without a context, it then needs to be further evaluated
// here.
//
// If we can make `EvalContext` mandatory for creating any
// `ContextuallyEvaluatedAttrInterface`, we could then delete the code below. At
// that time, every `ContextuallyEvaluatedAttrInterface` should be in
// canonicalized + fully-evaluated form UPON CONSTRUCTION, which eliminates the
// need for `evaluator.getReboundXXX`, and the attr evaluation can be
// implemented in a much more local way.
FailureOr<TypedAttr> ParamOperatorAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  bool changed = false;
  SmallVector<TypedAttr> operands(getOperands());
  for (auto [i, cur] : llvm::enumerate(operands)) {
    if (auto ctxEval = sugarDynCast<ContextuallyEvaluatedAttrInterface>(cur)) {
      FailureOr<TypedAttr> result = context.evaluateExpression(ctxEval);
      if (failed(result)) {
        operands[i] = cur;
        continue;
      }

      TypedAttr evaluated = *result;
      // Defer the entire evaluation
      if (!evaluated)
        return TypedAttr();

      changed |= (operands[i] != evaluated);
      operands[i] =
          ParamOperatorAttr::getRebind(evaluated, operands[i].getType());
    }
  }
  if (changed) {
    TypedAttr result = ParamOperatorAttr::get(getOpcode(), operands, getType());
    if (auto op = dyn_cast<ParamOperatorAttr>(result))
      diagnoseUnfoldedOperator(op, context);
    return result;
  }

  // Can not be further folded.
  diagnoseUnfoldedOperator(*this, context);
  return failure();
}

//===----------------------------------------------------------------------===//
// ParamIdenticalAttr
//===----------------------------------------------------------------------===//

/// An identity whose operands are all constants and that is still undecided
/// never will be. The caller has checked that the operands are constants.
static void diagnoseUndecidedIdentity(ParamIdenticalAttr attr,
                                      ParameterEvaluationContext &context) {
  if (!context.isMaterializationContext())
    return;
  ArrayRef<TypedAttr> operands = attr.getOperands();
  std::string operandList;
  llvm::raw_string_ostream os(operandList);
  llvm::interleave(
      operands.drop_back(), os,
      [&](TypedAttr operand) { os << getParamAsString(operand); }, ", ");
  os << " and " << getParamAsString(operands.back());
  context.emitMaterializationError("could not prove whether " + operandList +
                                       " are the same value",
                                   MaterializationErrorKind::Unfolded);
}

FailureOr<TypedAttr> ParamIdenticalAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  // `get()` decided everything that does not need a target, so the only thing
  // left to contribute here is the index bit width.
  TargetInfoAttr target = context.getTargetInfo();
  if (!target)
    return failure();

  // Given the index bit width, an operand's index-like leaves re-expressed at
  // that width are canonical for the value, so two operands denote the same
  // value exactly when that key is the same uniqued attribute and one pass
  // answers for the whole class.
  //
  // Only an operand that is fully evaluated and free of unknowns has a value
  // for a key to stand for; the rest sit out the partition. Two others can
  // still settle the class `false` around one, which is why this counts
  // distinct keys rather than requiring them all to match.
  DenseSet<Attribute> keys;
  bool sawResidual = false;
  bool allConstant = true;
  for (TypedAttr operand : getOperands()) {
    TypedAttr canonical = getCanonicalAttr(operand);
    PreparedConstant prepared(canonical, target);
    if (!ParameterAttr::isSimpleConstant(canonical)) {
      sawResidual = true;
      allConstant = false;
      continue;
    }
    if (prepared.hasUnknown()) {
      sawResidual = true;
      continue;
    }
    // One pair that cannot denote the same value settles the whole class, so
    // stop before keying the rest.
    keys.insert(prepared.getKey());
    if (keys.size() > 1)
      return TypedAttr(SIMDAttr::getScalarBool(getContext(), false));
  }

  // An operand with no key never collapses into another, so it leaves the class
  // residual however the rest of them compare.
  if (sawResidual) {
    if (allConstant)
      diagnoseUndecidedIdentity(*this, context);
    return failure();
  }

  assert(!keys.empty() && "an identity class holds at least two operands");
  return TypedAttr(SIMDAttr::getScalarBool(getContext(), true));
}

//===----------------------------------------------------------------------===//
// TypeTreeRecAttr
//===----------------------------------------------------------------------===//

/// Returns true if `value`, or an element of it if it is a pack, can be a type.
/// Only a metatype or a type that is itself a parameter can hold a type.
static bool mayHoldType(TypedAttr value) {
  Type type = SugarAttr::strip(value.getType());
  if (auto list = dyn_cast<ParamListType>(type))
    type = SugarAttr::strip(list.getElementType());
  if (isa<ParamType>(type))
    return true;
  auto paramType = dyn_cast<ParameterTypeInterface>(type);
  return paramType && paramType.isMetaType();
}

FailureOr<TypedAttr> TypeTreeRecAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  auto step = sugarDynCast<GeneratorAttr>(getStep());
  if (!step)
    return failure();

  FailureOr<ResolvedStructHandle> resolved =
      context.resolveStructOp(getNode(), /*acceptAsync=*/false);
  if (failed(resolved))
    return failure();
  if (!resolved->decl)
    return TypedAttr();

  SmallVector<TypedAttr> results;
  for (TypedAttr param : resolved->paramValues) {
    ArrayRef<TypedAttr> values = param;
    if (auto list = sugarDynCast<ParamListAttr>(param))
      values = list.getValues();
    for (TypedAttr value : values) {
      if (failed(context.resolveStructOp(value, /*acceptAsync=*/false))) {
        if (ParameterAttr::isSimpleConstant(value) || !mayHoldType(value))
          continue;
        return failure();
      }

      TypedAttr conforms = TypeConformsToTraitAttr::get(value, getTrait());
      if (auto expr = dyn_cast<ContextuallyEvaluatedAttrInterface>(conforms)) {
        FailureOr<TypedAttr> evaluated = context.evaluateExpression(expr);
        if (failed(evaluated) || !*evaluated)
          return evaluated;
        conforms = *evaluated;
      }
      if (isTriviallyFalseProposition(conforms))
        continue;
      if (!isTriviallyTrueProposition(conforms))
        return failure();

      auto childRec =
          cast<ContextuallyEvaluatedAttrInterface>(TypeTreeRecAttr::get(
              getContext(), getType(), getTrait(), step, value));
      FailureOr<TypedAttr> result = context.evaluateExpression(childRec);
      if (failed(result) || !*result)
        return result;
      results.push_back(*result);
    }
  }

  // A child's declared trait can be wider than the trait `step` accepts.
  Type nodeType = IndexDepthAdjuster(-1).replace(step.getInputParamTypes()[0]);
  TypedAttr node = UpcastAttr::get(nodeType, getNode());
  auto resultList = ParamListAttr::get(results, ParamListType::get(getType()));
  GeneratorAttr spGen = step.getSpecializedGenerator(
      ParamsBindingArrayAttr::get(getContext(), {node, resultList}), &context);
  // Null asks the caller to retry, or reports an error already emitted. Only a
  // materialization context can act on that.
  if (!spGen) {
    if (context.isMaterializationContext())
      return TypedAttr();
    return failure();
  }
  if (!spGen.isFullyBound())
    return failure();
  return spGen.getInstantiatedValue();
}

//===----------------------------------------------------------------------===//
// TypeConformsToTraitAttr
//===----------------------------------------------------------------------===//

FailureOr<TypedAttr> TypeConformsToTraitAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  FailureOr<ResolvedStructHandle> resolvedOr =
      context.resolveStructOp(getTypeValue(), /*acceptAsync=*/false);
  if (failed(resolvedOr)) {
    if (context.isMaterializationContext()) {
      if (auto typeParam = dyn_cast<TypeParamAttr>(getTypeValue());
          typeParam && !isa<TypeValueType>(typeParam.getTypeValue())) {
        // This is a non-struct type.
        //
        // FIXME: non-struct type is TRP, maybe we should resolve it to
        // `__MLIRType` instead?
        return TypedAttr(SIMDAttr::getScalarBool(getContext(), false));
      }
    }
    return failure();
  }

  ResolvedStructHandle resolved = *resolvedOr;
  FailureOr<TypedAttr> result = failure();
  context.withEvaluator(resolved.decl.getInputParams(), resolved.paramValues,
                        [&](ParameterEvaluator &evaluator) {
                          result = simplify(resolved.decl, evaluator);
                        });
  if (succeeded(result) && !*result)
    return result;
  auto doesConforms = [](FailureOr<TypedAttr> result) {
    return succeeded(result) && KGEN::isTriviallyTrueProposition(*result);
  };

  if (doesConforms(result))
    return result;

  if (auto extension =
          sugarDynCast<ExtensionAttr>(SugarAttr::strip(getTypeValue()))) {
    for (TypedAttr ext : extension.getExtensions()) {
      FailureOr<ResolvedStructHandle> extResolvedOr =
          context.resolveStructOp(ext, /*acceptAsync=*/false);
      if (failed(extResolvedOr))
        continue;
      FailureOr<TypedAttr> extResult = failure();
      context.withEvaluator(resolved.decl.getInputParams(),
                            resolved.paramValues,
                            [&](ParameterEvaluator &evaluator) {
                              extResult = simplify(resolved.decl, evaluator);
                            });
      // We just need one extension that provides the conformance (this should
      // mirror how GetWitnessAttr is folded).
      if (succeeded(extResult) && !*extResult)
        return extResult;
      if (doesConforms(extResult))
        return extResult;
    }
  }
  return result;
}

//===----------------------------------------------------------------------===//
// Struct Field Attr evaluateWithContext implementations
//===----------------------------------------------------------------------===//

/// Compute the byte offset of a field within a struct given its field types.
/// Returns failure if the field index is out of bounds or if size/alignment
/// cannot be determined for any field type.
static FailureOr<int64_t>
computeStructFieldOffset(ArrayRef<Type> fieldTypes, int64_t fieldIndex,
                         TargetInfoAttr target,
                         llvm::function_ref<void(const Twine &)> emitError) {
  if (fieldIndex < 0 || fieldIndex >= static_cast<int64_t>(fieldTypes.size())) {
    emitError("field index " + std::to_string(fieldIndex) +
              " is out of bounds for struct with " +
              std::to_string(fieldTypes.size()) + " fields");
    return failure();
  }

  int64_t offset = 0;
  for (int64_t i = 0; i < fieldIndex; ++i) {
    std::optional<int64_t> curFieldAlign =
        DataLayoutInterface::getTypeABIAlign(target, fieldTypes[i]);
    std::optional<int64_t> curFieldSize =
        DataLayoutInterface::getTypeAllocSize(target, fieldTypes[i]);
    if (!curFieldAlign || !curFieldSize) {
      emitError("could not determine size or alignment for field type");
      return failure();
    }
    offset = llvm::alignTo(offset, *curFieldAlign) + *curFieldSize;
  }

  // Align to the target field's alignment.
  std::optional<int64_t> fieldAlign =
      DataLayoutInterface::getTypeABIAlign(target, fieldTypes[fieldIndex]);
  if (!fieldAlign) {
    emitError("could not determine alignment for field type");
    return failure();
  }
  return llvm::alignTo(offset, *fieldAlign);
}

/// Extract field types from a struct, wrapping each in ParamType.
static SmallVector<Type>
getFieldTypesFromStruct(StructInstanceType structType) {
  SmallVector<Type> fieldTypes;
  for (StructDefFieldAttr field : structType.getFields())
    fieldTypes.push_back(ParamType::get(field.getTypeValue()));
  return fieldTypes;
}

/// Extract and rebind field types from a struct declaration using an evaluator.
/// Returns an empty vector for empty structs.
///
/// Returns std::nullopt when a field type is not ready yet. A null result from
/// `getReboundAttribute` is the async retry signal, so callers must forward it
/// as a null success rather than collapsing it into failure().
static std::optional<SmallVector<Type>>
rebindFieldTypes(StructDeclInterface decl, ParameterEvaluator &evaluator) {
  SmallVector<TypedAttr> fieldTypeAttrs;
  // MetaType does not really matter here, they will be striped later by
  // `ParamType::get(rebound)` anyway.
  decl.getFieldTypes(fieldTypeAttrs, TypeType::get(decl.getContext()));

  SmallVector<Type> fieldTypes;
  for (TypedAttr typeAttr : fieldTypeAttrs) {
    TypedAttr rebound = evaluator.getReboundAttribute(typeAttr);
    if (!rebound)
      return std::nullopt;
    fieldTypes.push_back(ParamType::get(rebound));
  }
  return fieldTypes;
}

FailureOr<TypedAttr> StructFieldTypesAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  if (auto typeParam = dyn_cast<TypeParamAttr>(getTypeValue())) {
    if (auto structType =
            sugarDynCast<KGEN::StructType>(typeParam.getTypeValue())) {
      auto elementTypes = structType.getElementTypes();
      if (!elementTypes)
        return failure();
      SmallVector<TypedAttr> resultAttrs;
      resultAttrs.reserve(elementTypes->size());
      Type resultElemType = getType().getElementType();
      for (Type fieldType : *elementTypes)
        resultAttrs.push_back(TypeParamAttr::get(fieldType, resultElemType));
      return cast<TypedAttr>(ParamListAttr::get(resultAttrs, getType()));
    }
  }

  FailureOr<ResolvedStructHandle> resolvedOr =
      context.resolveStructOp(getTypeValue(), /*acceptAsync=*/true);
  if (failed(resolvedOr)) {
    context.emitMaterializationError(
        "struct_field_types requires a struct type");
    return failure();
  }
  ResolvedStructHandle resolved = *resolvedOr;

  // If concrete instance is available, use its already-substituted field types.
  if (resolved.instance) {
    auto structType =
        cast<StructInstanceType>(resolved.instance.getValueDomainType());
    SmallVector<TypedAttr> resultAttrs;
    for (StructDefFieldAttr field : structType.getFields())
      resultAttrs.push_back(field.getTypeValue());
    return cast<TypedAttr>(ParamListAttr::get(resultAttrs, getType()));
  }

  // If the decl is null, we are in an async context and the struct instance is
  // not yet ready.
  if (!resolved.decl)
    return TypedAttr();

  // Otherwise, use generator types and rebind with param values.
  SmallVector<TypedAttr> fieldTypes;
  resolved.decl.getFieldTypes(fieldTypes, getType().getElementType());

  FailureOr<TypedAttr> result = failure();
  context.withEvaluator(
      resolved.decl.getInputParams(), resolved.paramValues,
      [&](ParameterEvaluator &evaluator) {
        SmallVector<TypedAttr> resultAttrs;
        for (TypedAttr fieldType : fieldTypes) {
          TypedAttr rebound = evaluator.getReboundAttribute(fieldType);
          if (!rebound) {
            result = TypedAttr();
            return;
          }
          resultAttrs.push_back(rebound);
        }
        result = cast<TypedAttr>(ParamListAttr::get(resultAttrs, getType()));
      });
  return result;
}

static FailureOr<ArrayAttr>
resolveAnnotationArray(ResolvedStructHandle resolved, TypedAttr fieldIdx,
                       ParameterEvaluationContext &context) {
  std::optional<int> idx = std::nullopt;
  if (fieldIdx) {
    if (auto concreteIdx = dyn_cast<SIMDAttr>(fieldIdx))
      idx = concreteIdx.getValues().front().getIntVal().getSExtValue();
    else
      return failure();
  }
  return resolved.decl.getAnnotations(idx);
}

/// Evaluates the `index`-th annotation of the struct (or of one of its fields)
/// and rebinds the part of it selected by `getPart`.
template <typename AttrT>
static FailureOr<TypedAttr>
evaluateAnnotationPart(AttrT attr, ParameterEvaluationContext &context) {
  static_assert(std::is_same_v<AttrT, GetAnnotationTypeAttr> ||
                std::is_same_v<AttrT, GetAnnotationValueAttr>);

  FailureOr<ResolvedStructHandle> resolvedOr =
      context.resolveStructOp(attr.getStructTypeValue(),
                              /*acceptAsync=*/false);
  if (failed(resolvedOr)) {
    context.emitMaterializationError(AttrT::getMnemonic() +
                                     " requires a struct type");
    return failure();
  }
  auto annotationsOr =
      resolveAnnotationArray(*resolvedOr, attr.getFieldIndex(), context);
  if (failed(annotationsOr))
    return failure();

  auto concreteIdx = dyn_cast<SIMDAttr>(attr.getIndex());
  if (!concreteIdx)
    return failure();
  size_t idx = concreteIdx.getValues().front().getIndexVal();
  if (idx >= annotationsOr->size())
    return failure();

  auto annotation = cast<AnnotationAttr>(annotationsOr->getValue()[idx]);
  FailureOr<TypedAttr> result = failure();
  context.withEvaluator(
      resolvedOr->decl.getInputParams(), resolvedOr->paramValues,
      [&](ParameterEvaluator &evaluator) {
        if constexpr (std::is_same_v<AttrT, GetAnnotationTypeAttr>)
          result = evaluator.getReboundAttribute(annotation.getTypeValue());
        else
          result = evaluator.getReboundAttribute(annotation.getValue());
      });
  return result;
}

FailureOr<TypedAttr> GetAnnotationTypeAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  return evaluateAnnotationPart(*this, context);
}

FailureOr<TypedAttr> GetAnnotationValueAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  return evaluateAnnotationPart(*this, context);
}

FailureOr<TypedAttr> GetNumAnnotationsAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  FailureOr<ResolvedStructHandle> resolvedOr =
      context.resolveStructOp(getStructTypeValue(), /*acceptAsync=*/false);
  if (failed(resolvedOr)) {
    context.emitMaterializationError(
        "get_annotation_num requires a struct type");
    return failure();
  }

  auto annotationsOr =
      resolveAnnotationArray(*resolvedOr, getFieldIndex(), context);
  if (failed(annotationsOr))
    return failure();

  return TypedAttr(
      SIMDAttr::getScalarIndex(getContext(), annotationsOr->size()));
}

FailureOr<TypedAttr> StructFieldNamesAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  FailureOr<ResolvedStructHandle> resolvedOr =
      context.resolveStructOp(getTypeValue(), /*acceptAsync=*/false);
  if (failed(resolvedOr)) {
    context.emitMaterializationError(
        "struct_field_names requires a struct type");
    return failure();
  }
  ResolvedStructHandle resolved = *resolvedOr;
  SmallVector<StringAttr> fieldNames;
  resolved.decl.getFieldNames(fieldNames);

  SmallVector<TypedAttr> resultAttrs;
  MLIRContext *ctx = getContext();
  for (StringAttr name : fieldNames)
    resultAttrs.push_back(
        StringAttr::get(name.getValue(), StringType::get(ctx)));

  return cast<TypedAttr>(ParamListAttr::get(resultAttrs, getType()));
}

//===----------------------------------------------------------------------===//
// Function Reflection Attrs
//===----------------------------------------------------------------------===//

namespace {
/// Resolve a function-valued `TypedAttr` to its defining op via the
/// evaluation context. Returns null if the value is not a direct function
/// reference (a `FuncSymbolGenerator`).
///
/// The returned `FuncInterface` op is `lit.fn` when resolved through the
/// parser or LIT symbol-table contexts, or `kgen.generator` when resolved
/// through the KGEN symbol-table or IR evaluator contexts. Reflection
/// attrs are evaluated during parsing or during elaboration, so the
/// post-elaboration `kgen.func` form is never the resolution target. Both
/// reachable ops also implement `DeclInterface`, so callers needing the
/// param list cast accordingly.
FuncInterface resolveFuncDecl(TypedAttr funcValue,
                              ParameterEvaluationContext &context) {
  // Mojo function values reach reflection as a `FuncSymbolGenerator`.
  // Closure literals are not yet supported.
  auto symbol = FuncSymbolGenerator::dynCast(funcValue);
  if (!symbol)
    return nullptr;
  return context.resolveFunctionDecl(symbol.getSymbol());
}
} // namespace

FailureOr<TypedAttr> GetFunctionParameterCountAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  FuncInterface func = resolveFuncDecl(getFunc(), context);
  if (!func) {
    context.emitMaterializationError(
        "get_function_parameter_count requires a concrete function value");
    return failure();
  }
  // Prefer the source-declared parameter list snapshot on `kgen.generator`
  // when available so reflection counts remain stable across transforms that
  // rewrite the live `inputParams` (e.g. `RemoveUnusedParams`). Falls back to
  // the live input params for `lit.fn` (pre-LowerLIT reflection) and for
  // generators that don't carry a snapshot.
  size_t count;
  if (auto gen = dyn_cast<GeneratorOp>(func.getOperation())) {
    if (PogListAttr snapshot = gen.getSourceParamListAttr()) {
      count = snapshot.size();
    } else {
      count = gen.getInputParams().size();
    }
  } else {
    count = cast<DeclInterface>(func.getOperation()).getInputParams().size();
  }
  return cast<TypedAttr>(IntegerAttr::get(IndexType::get(getContext()), count));
}

FailureOr<TypedAttr> GetFunctionParameterNamesAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  FuncInterface func = resolveFuncDecl(getFunc(), context);
  if (!func) {
    context.emitMaterializationError(
        "get_function_parameter_names requires a concrete function value");
    return failure();
  }
  MLIRContext *ctx = getContext();
  SmallVector<TypedAttr> resultAttrs;

  auto appendName = [&](StringAttr name) {
    resultAttrs.push_back(
        StringAttr::get(name.getValue(), StringType::get(ctx)));
  };

  // Prefer the source-declared parameter list snapshot on `kgen.generator`
  // when available; see the comment in `GetFunctionParameterCountAttr`.
  if (auto gen = dyn_cast<GeneratorOp>(func.getOperation())) {
    if (PogListAttr snapshot = gen.getSourceParamListAttr()) {
      resultAttrs.reserve(snapshot.size());
      for (PogMetadataAttr pog : snapshot.getPogs())
        appendName(pog.getName());
      return cast<TypedAttr>(ParamListAttr::get(resultAttrs, getType()));
    }
  }

  ArrayRef<ParamDeclAttr> params =
      cast<DeclInterface>(func.getOperation()).getInputParams();
  resultAttrs.reserve(params.size());
  for (ParamDeclAttr param : params)
    appendName(param.getName());
  return cast<TypedAttr>(ParamListAttr::get(resultAttrs, getType()));
}

FailureOr<TypedAttr> GetFunctionIsRaisingAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  FuncInterface func = resolveFuncDecl(getFunc(), context);
  if (!func) {
    context.emitMaterializationError(
        "get_function_is_raising requires a concrete function value");
    return failure();
  }
  return cast<TypedAttr>(BoolAttr::get(getContext(), func.isThrows()));
}

FailureOr<TypedAttr> StructFieldIndexByNameAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  auto fieldNameAttr = dyn_cast<StringAttr>(getFieldName());
  if (!fieldNameAttr)
    return failure();

  FailureOr<ResolvedStructHandle> resolvedOr =
      context.resolveStructOp(getTypeValue(), /*acceptAsync=*/false);
  if (failed(resolvedOr)) {
    context.emitMaterializationError(
        "struct_field_index_by_name requires a struct type");
    return failure();
  }
  ResolvedStructHandle resolved = *resolvedOr;
  auto index = resolved.decl.findFieldIndex(fieldNameAttr.getValue());
  if (!index) {
    context.emitMaterializationError(
        "struct '" +
        SymbolTable::getSymbolName(resolved.decl.getOperation()).getValue() +
        "' has no field named '" + fieldNameAttr.getValue() + "'");
    return failure();
  }
  return cast<TypedAttr>(Builder(getType().getContext()).getIndexAttr(*index));
}

FailureOr<TypedAttr> StructFieldTypeByNameAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  auto fieldNameAttr = dyn_cast<StringAttr>(getFieldName());
  if (!fieldNameAttr)
    return failure();

  FailureOr<ResolvedStructHandle> resolvedOr =
      context.resolveStructOp(getTypeValue(), /*acceptAsync=*/true);
  if (failed(resolvedOr)) {
    context.emitMaterializationError(
        "struct_field_type_by_name requires a struct type");
    return failure();
  }
  ResolvedStructHandle resolved = *resolvedOr;
  StringRef fieldName = fieldNameAttr.getValue();

  // If concrete instance is available, search its fields directly.
  if (resolved.instance) {
    auto structType =
        cast<StructInstanceType>(resolved.instance.getValueDomainType());
    for (StructDefFieldAttr field : structType.getFields())
      if (field.getName().getValue() == fieldName)
        return field.getTypeValue();
    context.emitMaterializationError(
        "struct '" +
        SymbolTable::getSymbolName(resolved.decl.getOperation()).getValue() +
        "' has no field named '" + fieldName + "'");
    return failure();
  }

  // If the decl is null, we are in an async context and the struct instance is
  // not yet ready.
  if (!resolved.decl)
    return TypedAttr();

  // Otherwise, use generator's field type and rebind.
  TypedAttr fieldType = resolved.decl.getFieldType(fieldName, getType());
  if (!fieldType) {
    context.emitMaterializationError(
        "struct '" +
        SymbolTable::getSymbolName(resolved.decl.getOperation()).getValue() +
        "' has no field named '" + fieldName + "'");
    return failure();
  }

  FailureOr<TypedAttr> result = failure();
  context.withEvaluator(resolved.decl.getInputParams(), resolved.paramValues,
                        [&](ParameterEvaluator &evaluator) {
                          result = evaluator.getReboundAttribute(fieldType);
                        });
  return result;
}

/// Resolve the field in declaration order. Both queries need the generator,
/// not a concrete layout: for `S[n]` with `var x = Self.n + 1`, the declaration
/// supplies the expression and `S[41]` supplies the binding for `n`.
template <typename AttrT>
static FailureOr<TypedAttr>
evaluateFieldDefault(AttrT attr, ParameterEvaluationContext &context) {
  auto index = dyn_cast<IntegerAttr>(attr.getFieldIndex());
  if (!index)
    return failure();
  int64_t fieldIndex = index.getInt();
  if (fieldIndex < 0) {
    context.emitMaterializationError("struct field index " + Twine(fieldIndex) +
                                     " is out of bounds");
    return failure();
  }

  auto resolved =
      context.resolveStructOp(attr.getTypeValue(), /*acceptAsync=*/false);
  if (failed(resolved)) {
    context.emitMaterializationError(AttrT::getMnemonic() +
                                     " requires a struct type");
    return failure();
  }

  if constexpr (std::is_same_v<AttrT, StructFieldHasDefaultAttr>) {
    auto present = context.hasStructFieldDefault(*resolved, fieldIndex);
    if (failed(present))
      return failure();
    return TypedAttr(BoolAttr::get(attr.getContext(), *present));
  } else {
    auto value = context.resolveStructFieldDefault(*resolved, fieldIndex);
    if (failed(value))
      return failure();
    if (!*value) {
      context.emitMaterializationError("struct field has no declared default");
      return failure();
    }

    TypedAttr rebound;
    context.withEvaluator(resolved->decl.getInputParams(),
                          resolved->paramValues,
                          [&](ParameterEvaluator &evaluator) {
                            rebound = evaluator.getReboundAttribute(*value);
                          });
    // A nested evaluation can request an async retry even though looking up
    // the struct declaration itself does not require one.
    if (!rebound)
      return TypedAttr();
    // For `var x: Int = 42`, the initializer can preserve the `Int` alias
    // while the reflected field type uses its underlying type.
    return ParamOperatorAttr::getRebind(rebound, attr.getType());
  }
}

/// Fold to an i1 based on the declaration, without resolving the initializer.
FailureOr<TypedAttr> StructFieldHasDefaultAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  return evaluateFieldDefault(*this, context);
}

/// Fold to the initializer bound to the queried struct's parameters.
FailureOr<TypedAttr> StructFieldDefaultAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  return evaluateFieldDefault(*this, context);
}

FailureOr<TypedAttr> StructFieldOffsetByIndexAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  // Return failure() without an error if parameters aren't resolved to
  // constants yet. The evaluation framework will retry later when more
  // information is available.
  auto fieldIndexAttr = dyn_cast<IntegerAttr>(getFieldIndex());
  if (!fieldIndexAttr)
    return failure();

  auto targetAttr = sugarDynCast<TargetParamAttr>(getTarget());
  if (!targetAttr)
    return failure();

  FailureOr<ResolvedStructHandle> resolvedOr =
      context.resolveStructOp(getTypeValue(), /*acceptAsync=*/true);
  if (failed(resolvedOr)) {
    context.emitMaterializationError(
        "struct_field_offset_by_index requires a struct type");
    return failure();
  }
  ResolvedStructHandle resolved = *resolvedOr;
  int64_t fieldIndex = fieldIndexAttr.getInt();
  TargetInfoAttr target = targetAttr.getTarget();
  MLIRContext *ctx = getType().getContext();

  auto emitError = [&context](const Twine &msg) {
    context.emitMaterializationError(msg);
  };

  // If concrete instance is available, use its field types directly.
  if (resolved.instance) {
    assert(resolved.decl && "instance requires valid decl");
    auto structType =
        cast<StructInstanceType>(resolved.instance.getValueDomainType());
    SmallVector<Type> fieldTypes = getFieldTypesFromStruct(structType);

    FailureOr<int64_t> offsetOr =
        computeStructFieldOffset(fieldTypes, fieldIndex, target, emitError);
    if (failed(offsetOr))
      return failure();
    return cast<TypedAttr>(Builder(ctx).getIndexAttr(*offsetOr));
  }

  // If the decl is null, we are in an async context and the struct instance is
  // not yet ready.
  if (!resolved.decl)
    return TypedAttr();

  // Otherwise, use generator's field types with rebinding.
  FailureOr<TypedAttr> result = failure();
  context.withEvaluator(
      resolved.decl.getInputParams(), resolved.paramValues,
      [&](ParameterEvaluator &evaluator) {
        std::optional<SmallVector<Type>> fieldTypesOpt =
            rebindFieldTypes(resolved.decl, evaluator);
        if (!fieldTypesOpt) {
          result = TypedAttr();
          return;
        }

        FailureOr<int64_t> offsetOr = computeStructFieldOffset(
            *fieldTypesOpt, fieldIndex, target, emitError);
        if (failed(offsetOr))
          return;
        result = cast<TypedAttr>(Builder(ctx).getIndexAttr(*offsetOr));
      });
  return result;
}

FailureOr<TypedAttr> StructFieldOffsetByNameAttr::evaluateWithContext(
    ParameterEvaluationContext &context) const {
  // Return failure() without an error if parameters aren't resolved to
  // constants yet.
  auto fieldNameAttr = dyn_cast<StringAttr>(getFieldName());
  if (!fieldNameAttr)
    return failure();

  auto targetAttr = sugarDynCast<TargetParamAttr>(getTarget());
  if (!targetAttr)
    return failure();

  FailureOr<ResolvedStructHandle> resolvedOr =
      context.resolveStructOp(getTypeValue(), /*acceptAsync=*/true);
  if (failed(resolvedOr)) {
    context.emitMaterializationError(
        "struct_field_offset_by_name requires a struct type");
    return failure();
  }
  ResolvedStructHandle resolved = *resolvedOr;
  StringRef fieldName = fieldNameAttr.getValue();
  TargetInfoAttr target = targetAttr.getTarget();
  MLIRContext *ctx = getType().getContext();

  auto emitError = [&context](const Twine &msg) {
    context.emitMaterializationError(msg);
  };

  // Helper to find field index by name and emit error if not found.
  auto findFieldIndexOrError =
      [&](auto fields, StringRef structName) -> std::optional<int64_t> {
    int64_t idx = 0;
    for (auto field : fields) {
      if (field.getName().getValue() == fieldName)
        return idx;
      ++idx;
    }
    context.emitMaterializationError(
        "struct '" + structName + "' has no field named '" + fieldName + "'");
    return std::nullopt;
  };

  // If concrete instance is available, use its fields directly.
  if (resolved.instance) {
    assert(resolved.decl && "instance requires valid decl");
    auto structType =
        cast<StructInstanceType>(resolved.instance.getValueDomainType());
    auto fields = structType.getFields();
    StringRef structName =
        SymbolTable::getSymbolName(resolved.decl.getOperation()).getValue();

    std::optional<int64_t> fieldIndexOpt =
        findFieldIndexOrError(fields, structName);
    if (!fieldIndexOpt)
      return failure();

    SmallVector<Type> fieldTypes = getFieldTypesFromStruct(structType);
    FailureOr<int64_t> offsetOr =
        computeStructFieldOffset(fieldTypes, *fieldIndexOpt, target, emitError);
    if (failed(offsetOr))
      return failure();
    return cast<TypedAttr>(Builder(ctx).getIndexAttr(*offsetOr));
  }

  // If the decl is null, we are in an async context and the struct instance is
  // not yet ready.
  if (!resolved.decl)
    return TypedAttr();

  // Find field index using the decl.
  std::optional<uint64_t> fieldIndexOpt =
      resolved.decl.findFieldIndex(fieldName);
  if (!fieldIndexOpt) {
    context.emitMaterializationError(
        "struct '" +
        SymbolTable::getSymbolName(resolved.decl.getOperation()).getValue() +
        "' has no field named '" + fieldName + "'");
    return failure();
  }
  int64_t fieldIndex = static_cast<int64_t>(*fieldIndexOpt);

  // Use generator's field types with rebinding.
  FailureOr<TypedAttr> result = failure();
  context.withEvaluator(
      resolved.decl.getInputParams(), resolved.paramValues,
      [&](ParameterEvaluator &evaluator) {
        std::optional<SmallVector<Type>> fieldTypesOpt =
            rebindFieldTypes(resolved.decl, evaluator);
        if (!fieldTypesOpt) {
          result = TypedAttr();
          return;
        }

        FailureOr<int64_t> offsetOr = computeStructFieldOffset(
            *fieldTypesOpt, fieldIndex, target, emitError);
        if (failed(offsetOr))
          return;
        result = cast<TypedAttr>(Builder(ctx).getIndexAttr(*offsetOr));
      });
  return result;
}
