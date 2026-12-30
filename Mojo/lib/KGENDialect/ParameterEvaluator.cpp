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

#include "Mojo/KGENDialect/ParameterEvaluator.h"
#include "Mojo/KGENDialect/CompilerCaches.h"
#include "Mojo/KGENDialect/KGENInterfaces.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENParameters.h"
#include "Mojo/KGENDialect/KGENTypes.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/Support/CompilerProfiling.h"
#include "Support/ErrorOr.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"

#include <algorithm>
#include <limits>
#include <optional>

using namespace M;
using namespace M::KGEN;

/// If `type` is a `!kgen.deferred_type`, attempt to concretize it by building
/// the resolved type string from the wrapped `AttrCtorDeferredAttr` and
/// parsing it as an MLIR type. Returns the concrete type on success, or
/// `type` unchanged if parameters are still unresolved.
static Type
tryConcretizeDeferredType(Type type,
                          ParameterEvaluationContext *evaluationContext) {
  auto deferredType = dyn_cast<MLIRDeferredType>(type);
  if (!deferredType)
    return type;
  auto attrCtor = dyn_cast<AttrCtorDeferredAttr>(deferredType.getAttr());
  if (!attrCtor)
    return type;

  // An escaping parameter reference (a param of an enclosing `def(...)`
  // signature) stays abstract until the callee is instantiated, so the type
  // can't be built yet -- leave it deferred and skip the doomed parse.
  if (EscapingReferenceFinder::check(type))
    return type;

  std::string typeStr;
  llvm::raw_string_ostream os(typeStr);
  for (Attribute str : attrCtor.getStrings()) {
    if (auto strAttr = dyn_cast<StringAttr>(str)) {
      os << strAttr.str();
      continue;
    }
    auto toStrAttr = dyn_cast<ToStringDeferredAttr>(str);
    if (!toStrAttr)
      llvm_unreachable("unexpected attribute type in AttrCtorDeferredAttr");

    // Strip sugar wrapping before printing to get the canonical value.
    Attribute val = SugarAttr::strip(toStrAttr.getAttr());
    bool elideType = toStrAttr.getNeedElideType() != nullptr;
    // Evaluate !kgen.string attrs (e.g. data_to_str) before printing.
    bool evaluatedToString = false;
    if (evaluationContext) {
      if (auto evalAttr = dyn_cast<ContextuallyEvaluatedAttrInterface>(val)) {
        FailureOr<TypedAttr> evaluated =
            evaluationContext->evaluateExpression(evalAttr);
        // A null success means the operand is not ready yet; print it
        // unevaluated so the parse fails and the type stays deferred.
        if (succeeded(evaluated) && *evaluated) {
          val = *evaluated;
          evaluatedToString = isa<StringAttr>(val);
        }
      }
    }
    if (evaluatedToString)
      os << cast<StringAttr>(val).str();
    else if (auto strAttr = dyn_cast<StringAttr>(val); strAttr && elideType)
      os << strAttr.str();
    else
      val.print(os, elideType);
  }

  MLIRContext *ctx = type.getContext();
  Type parsedType;
  {
    mlir::ScopedDiagnosticHandler suppress(ctx, [](Diagnostic &) {});
    parsedType = mlir::parseType(typeStr, ctx);
  }
  if (parsedType)
    return parsedType;
  // Parsing failed: parameters may still be unresolved. Report an error only
  // in a materialization context where all parameters must be concrete.
  if (evaluationContext && evaluationContext->isMaterializationContext())
    evaluationContext->emitMaterializationError(
        "invalid MLIR type in deferred_type: " + typeStr);
  return type;
}

//===----------------------------------------------------------------------===//
// Helper methods for inspecting possibly-parameterized attributes and types.
//===----------------------------------------------------------------------===//

/// Given a parameter expression, walk it and return any references to named
/// parameters.  This fails if an unknown parameter expression exists.
void KGEN::collectParameterReferences(
    Attribute attr, SmallVectorImpl<ParamDeclRefAttr> &results,
    bool &hasCtxEvalExpr, size_t &requiredSignatureDepth) {
  ParameterCollector::Analysis cache;
  ParameterCollector c(cache);
  c.collectUsesFromAttr(attr, results, hasCtxEvalExpr, requiredSignatureDepth);
}

/// Given a potentially-parameterized MLIR type, walk it and return any
/// references to named parameters.
void KGEN::collectParameterReferences(
    Type type, SmallVectorImpl<ParamDeclRefAttr> &results, bool &hasCtxEvalExpr,
    size_t &requiredSignatureDepth) {
  ParameterCollector::Analysis cache;
  ParameterCollector c(cache);
  c.collectUsesFromType(type, results, hasCtxEvalExpr, requiredSignatureDepth);
}

static bool isParameterizedTypeUncached(Type type) {
  SmallVector<ParamDeclRefAttr> paramDecls;
  bool hasCtxEvalExpr = false;
  size_t requiredSignatureDepth = 0;
  collectParameterReferences(type, paramDecls, hasCtxEvalExpr,
                             requiredSignatureDepth);
  return !paramDecls.empty() || hasCtxEvalExpr || requiredSignatureDepth != 0;
}

/// Return true if the specified type contains parameter references, e.g.
/// `!kgen.scalar<dt>` returns true, but `!kgen.scalar<f32>` returns false.
bool KGEN::isParameterizedType(Type type) {
  // The walk visits the whole type graph, and constant checks in parameter
  // comparators repeat it for the same type many times.
  return CompilerCaches::getOrCompute(
      type.getContext(), &CompilerCaches::parameterized,
      type.getAsOpaquePointer(),
      [&] { return isParameterizedTypeUncached(type); });
}

static bool isParameterizedAttrUncached(Attribute attr) {
  SmallVector<ParamDeclRefAttr> paramDecls;
  bool hasCtxEvalExpr = false;
  size_t requiredSignatureDepth = 0;
  collectParameterReferences(attr, paramDecls, hasCtxEvalExpr,
                             requiredSignatureDepth);
  return !paramDecls.empty() || hasCtxEvalExpr || requiredSignatureDepth != 0;
}

bool KGEN::isParameterizedAttr(Attribute attr) {
  if (ParameterAttr::isSimpleConstant(attr))
    return false;
  return CompilerCaches::getOrCompute(
      attr.getContext(), &CompilerCaches::parameterized,
      attr.getAsOpaquePointer(),
      [&] { return isParameterizedAttrUncached(attr); });
}

//===----------------------------------------------------------------------===//
// ParameterEvaluationContext
//===----------------------------------------------------------------------===//

ParameterEvaluationContext::~ParameterEvaluationContext() {}

/// The depth is a property of one call stack, not of the context; a single
/// context is shared by parallel workers.
static size_t &getFunctionInterpretationDepthStorage() {
  static thread_local size_t depth = 0;
  return depth;
}

size_t ParameterEvaluationContext::getFunctionInterpretationDepth() const {
  return getFunctionInterpretationDepthStorage();
}

ParameterEvaluationContext::FunctionInterpretationFrame::
    FunctionInterpretationFrame(ParameterEvaluationContext &context)
    : entered(context.getFunctionInterpretationDepth() <
              kMaxFunctionInterpretationDepth) {
  if (entered)
    ++getFunctionInterpretationDepthStorage();
}

ParameterEvaluationContext::FunctionInterpretationFrame::
    ~FunctionInterpretationFrame() {
  if (entered)
    --getFunctionInterpretationDepthStorage();
}

FailureOr<TypedAttr> ParameterEvaluationContext::evaluateContextSpecific(
    ContextuallyEvaluatedAttrInterface /*attr*/) {
  // Default implementation - no context-specific handling.
  return failure();
}

void ParameterEvaluationContext::emitMaterializationError(
    const Twine & /*message*/, MaterializationErrorKind /*kind*/) {
  // Base class does nothing - derived classes can override to emit diagnostics.
  // This is only meaningful in materialization contexts where the expression
  // will persist and be used. In non-materialization contexts (e.g.,
  // speculative partial-evaluation during lowering), ill-formed expressions
  // simply persist unevaluated.
}

bool ParameterEvaluationContext::isMaterializationContext() const {
  return false;
}

/// Read the default from the IR declaration. A null result means no default;
/// failure means the index did not name a field.
FailureOr<TypedAttr> ParameterEvaluationContext::resolveStructFieldDefault(
    ResolvedStructHandle resolved, size_t index) {
  auto result = resolved.decl.getFieldDefault(index);
  if (failed(result))
    emitMaterializationError("struct field index " + Twine(index) +
                             " is out of bounds");
  return result;
}

/// The IR is already resolved in the base context. Inspect it directly so
/// this query cannot dispatch to the parser's lazy initializer resolution.
FailureOr<bool>
ParameterEvaluationContext::hasStructFieldDefault(ResolvedStructHandle resolved,
                                                  size_t index) {
  auto result =
      ParameterEvaluationContext::resolveStructFieldDefault(resolved, index);
  if (failed(result))
    return failure();
  return static_cast<bool>(*result);
}

Operation *ParameterEvaluationContext::resolveConformanceForStruct(
    ResolvedStructHandle resolved, TraitSymbolAttr traitSymbol,
    StringAttr /*witnessName*/) {
  Operation *ret = nullptr;
  withEvaluator(resolved.decl.getInputParams(), resolved.paramValues,
                [&](ParameterEvaluator &evaluator) {
                  ret = resolved.decl.lookupConformance(evaluator, traitSymbol);
                });
  return ret;
}

FailureOr<TypedAttr> ParameterEvaluationContext::evaluateExpression(
    ContextuallyEvaluatedAttrInterface attr) {
  // First try context-specific evaluation (handles attrs that need special
  // treatment in specific contexts like parser vs elaborator).
  FailureOr<TypedAttr> contextResult = evaluateContextSpecific(attr);
  if (succeeded(contextResult))
    return contextResult;

  // Fall back to interface-based evaluation.
  return attr.evaluateWithContext(*this);
}

//===----------------------------------------------------------------------===//
// SymTabEvaluationContext
//===----------------------------------------------------------------------===//

FailureOr<ResolvedStructHandle>
SymTabEvaluationContext::resolveStructOp(TypedAttr typeValue,
                                         bool /*acceptAsync*/) {
  // SymTabEvaluationContext does not support async concretization, so
  // acceptAsync is ignored - we always return the generator.
  auto genRef = sugarDynCastIfPresent<TypeGeneratorRefAttr>(
      getTypeRefForTypeValueIfResolved(typeValue));
  if (!genRef)
    return failure();

  auto structDecl =
      symtab.lookupSymbolIn<StructGeneratorOp>(module, genRef.getSymbol());
  if (!structDecl)
    return failure();

  // Return the generator. instance is null since SymTabEvaluationContext
  // doesn't support async concretization.
  return ResolvedStructHandle{
      cast<StructDeclInterface>(structDecl.getOperation()),
      genRef.getParamValues(), nullptr,
      /*instance=*/nullptr};
}

void SymTabEvaluationContext::withEvaluator(
    ArrayRef<ParamDeclAttr> paramDecls, ArrayRef<TypedAttr> paramValues,
    llvm::function_ref<void(ParameterEvaluator &)> callback) {
  ParameterEvaluator evaluator(paramDecls, paramValues);
  evaluator.setEvaluationContext(this);
  callback(evaluator);
}

FuncInterface
SymTabEvaluationContext::resolveFunctionDecl(SymbolRefAttr symbol) {
  return symtab.lookupSymbolIn<GeneratorOp>(module, symbol);
}

FailureOr<TypedAttr> SymTabEvaluationContext::evaluateContextSpecific(
    ContextuallyEvaluatedAttrInterface attr) {
  TypedAttr typedAttr = dyn_cast<TypedAttr>((Attribute)attr);

  // Handle inlined apply operations.
  if (auto pocAttr = sugarDynCast<ParamOperatorAttr>(typedAttr))
    return inlineApply(pocAttr);

  return failure();
}

// A marked generator can reach an apply of itself, so expanding its inlined
// form terminates only once the `cond` guarding its base case folds, and that
// fold needs concrete parameters. While a parameter stays symbolic - as it is
// when rewriting the generator's own body - each level expands into
// `f[n - 1]`, `f[n - 2]`, ...: distinct applies that no cycle check catches,
// growing the parameter expression until the walk overflows the stack.
//
// An unmarked generator cannot reach itself, so its expansion descends an
// acyclic call graph and bottoms out on its own.
bool KGEN::canExpandInlinedForm(GeneratorOp generator,
                                ArrayRef<TypedAttr> paramValues) {
  if (!generator->hasAttr(kRecursiveInlinedFormAttrName))
    return true;

  // Only the parameters are inspected below, so an argument-taking generator
  // cannot be judged here: its arguments are bound from the apply's operands,
  // which would have to be constant too. `ApplyInliner` only marks
  // argument-less generators.
  if (generator.getFunctionType().getNumInputs() != 0)
    return false;

  // No parameters at all leaves nothing to distinguish one level from the
  // next, so the recursion has no way to reach its base case.
  return !paramValues.empty() && llvm::all_of(paramValues, [](TypedAttr value) {
    return ParameterAttr::isSimpleConstant(value);
  });
}

FailureOr<TypedAttr>
SymTabEvaluationContext::inlineApply(ParamOperatorAttr apply) {
  // if there is any generator that is marked to have an inlined form, we inline
  // it to reach the canonicalized form.
  if (apply.getOpcode() != POC::Apply &&
      apply.getOpcode() != POC::ApplyResultSlot)
    return failure();

  auto cst = FuncSymbolGenerator::dynCast(apply.getOperand(0));
  if (!cst)
    return failure();

  Operation *op =
      symtab.lookupSymbolIn(module, cst.getSymbol().getLeafReference());

  // TODO(MOCO-2656): At the moment, only generator will be annotated by
  //`ApplyInliner`, this can be generalized to handle indirect calls to
  //"always_inline("builtin")" (e.g., via trait method) function.
  if (auto func = dyn_cast_or_null<GeneratorOp>(op);
      func && func.getInlinedFormAttr()) {
    if (!canExpandInlinedForm(func, cst.getParamValues()))
      return failure();

    FunctionInterpretationFrame frame(*this);
    if (!frame)
      return failure();

    TypedAttr inlinedExpr = func.getInlinedFormAttr();
    // Drop the symbol to get the parameter binding;
    ArrayRef<TypedAttr> paramBinding = apply.getOperands().drop_front();

    // Rebind first
    ParameterEvaluator evaluator(func.getInputParams(), cst.getParamValues());
    evaluator.setEvaluationContext(this);
    inlinedExpr = cast<TypedAttr>(evaluator.getReboundAttribute(inlinedExpr));
    if (!paramBinding.empty()) {
      // If generator takes input, we need to further evaluate the inlined
      // expression with the parameter binding provided by the apply.
      inlinedExpr = cast<GeneratorAttr>(inlinedExpr)
                        .getSpecializedGenerator(
                            ParamsBindingArrayAttr::get(
                                inlinedExpr.getContext(), paramBinding),
                            this)
                        .getInstantiatedValue();
    }

    return inlinedExpr;
  }

  return failure();
}

//===----------------------------------------------------------------------===//
// ParameterEvaluator core implementation.
//===----------------------------------------------------------------------===//

ParameterEvaluator::ParameterEvaluator(ArrayRef<ParamDeclAttr> paramDecls,
                                       ArrayRef<TypedAttr> declBindings) {
  for (auto [decl, value] : llvm::zip(paramDecls, declBindings))
    setDeclBinding(decl, value);
}

ParameterEvaluator::ParameterEvaluator(ArrayRef<TypedAttr> declBindings) {
  for (TypedAttr param : declBindings)
    appendIndexBinding(param);
}

std::pair<IntegerAttr, bool> ParameterEvaluator::narrowCondOp(Attribute attr,
                                                              size_t depth) {
  if (auto op = dyn_cast<ParamOperatorAttr>(attr);
      op && op.getOpcode() == POC::Cond) {
    TypedAttr typedCond = op.getOperands().front();
    assert(isScalarOf<KGENDType::kBool>(typedCond.getType()));
    Attribute cond = replaceImpl(typedCond, depth);
    if (!cond)
      return {nullptr, true};
    return {
        dyn_cast<IntegerAttr>(CastToBuiltinAttr::get(cast<TypedAttr>(cond))),
        false};
  }
  return {nullptr, false};
}

static EvaluatorValueFacts getEvaluatorFacts(Attribute attr,
                                             CompilerCaches &caches);
static EvaluatorValueFacts getEvaluatorFacts(Type type, CompilerCaches &caches);

/// Merges the facts of the sub-elements of `value`, as seen from `value`.
template <typename T>
static EvaluatorValueFacts getSubElementFacts(T value, bool isParameterScope,
                                              CompilerCaches &caches) {
  EvaluatorValueFacts result;
  auto merge = [&](auto subElement) {
    EvaluatorValueFacts facts = getEvaluatorFacts(subElement, caches);
    result.isRewritable |= facts.isRewritable;
    result.hasContextualExpr |= facts.hasContextualExpr;
    if (facts.freeIndexDepth)
      result.freeIndexDepth =
          std::max(result.freeIndexDepth.value_or(0), *facts.freeIndexDepth);
  };
  value.walkImmediateSubElements([&](Attribute attr) { merge(attr); },
                                 [&](Type type) { merge(type); });
  if (isParameterScope && result.freeIndexDepth) {
    if (*result.freeIndexDepth == 0)
      result.freeIndexDepth.reset();
    else
      --*result.freeIndexDepth;
  }
  return result;
}

static EvaluatorValueFacts computeEvaluatorFacts(Attribute attr,
                                                 CompilerCaches &caches) {
  if (isa<ContextuallyEvaluatedAttrInterface>(attr))
    return {std::nullopt, /*isRewritable=*/true, /*hasContextualExpr=*/true};
  if (isa<MLIROpAttr>(attr))
    return {};
  EvaluatorValueFacts result =
      getSubElementFacts(attr, isa<ParameterScopeAttrInterface>(attr), caches);
  if (isa<ParamDeclRefAttr>(attr))
    result.isRewritable = true;
  if (auto indexRef = dyn_cast<ParamIndexRefAttr>(attr))
    result.freeIndexDepth = std::max(result.freeIndexDepth.value_or(0),
                                     static_cast<int32_t>(indexRef.getDepth()));
  return result;
}

static EvaluatorValueFacts computeEvaluatorFacts(Type type,
                                                 CompilerCaches &caches) {
  if (isa<MLIRDeferredType, ContextuallyEvaluatedTypeInterface>(type))
    return {std::nullopt, /*isRewritable=*/true, /*hasContextualExpr=*/true};
  return getSubElementFacts(type, isa<ParameterScopeTypeInterface>(type),
                            caches);
}

template <typename T>
static EvaluatorValueFacts getEvaluatorFactsImpl(T value,
                                                 CompilerCaches &caches) {
  const void *key = value.getAsOpaquePointer();
  if (std::optional<EvaluatorValueFacts> known =
          caches.evaluatorFacts.lookup(key))
    return *known;
  return caches.evaluatorFacts.insert(key,
                                      computeEvaluatorFacts(value, caches));
}

static EvaluatorValueFacts getEvaluatorFacts(Attribute attr,
                                             CompilerCaches &caches) {
  return getEvaluatorFactsImpl(attr, caches);
}

static EvaluatorValueFacts getEvaluatorFacts(Type type,
                                             CompilerCaches &caches) {
  return getEvaluatorFactsImpl(type, caches);
}

/// Returns true if an evaluator entering `value` at `depth` returns `value`
/// for all bindings. An index reference is rewritten only at its exact depth,
/// so all free references below `depth` are out of reach.
template <typename T>
static bool isEvaluatorFixedPoint(T value, size_t depth) {
  // Only cache owners get this path: without a cache the analysis repeats
  // the walk that it is meant to avoid.
  CompilerCaches *caches = CompilerCaches::get(value.getContext());
  if (!caches)
    return false;
  EvaluatorValueFacts facts = getEvaluatorFacts(value, *caches);
  return !facts.isRewritable &&
         (!facts.freeIndexDepth ||
          static_cast<size_t>(*facts.freeIndexDepth) < depth);
}

Attribute ParameterEvaluator::doReplace(Attribute attr, size_t depth) {
  if (isEvaluatorFixedPoint(attr, depth))
    return attr;

  if (isa<ParameterScopeAttrInterface>(attr))
    ++depth;

  // If a parameter got rebound to an index reference, we need to increase its
  // depth based on the current signature, per STCHDDDOS.
  // FIXME: Is there a better way around this? This previously manifested as
  // unintentional name shadowing problems, but walking here is inefficient.
  auto upbindValue = [&](TypedAttr value) -> TypedAttr {
    if (depth == 0)
      return value;
    IndexDepthAdjuster adjuster(/*adjustDepth=*/depth);
    return adjuster.replace(value);
  };

  // If this is a foldable parameter expression, do it.
  Attribute result = attr;
  if (auto declRef = dyn_cast<ParamDeclRefAttr>(attr)) {
    // If the referenced parameter is not bound, forward the reference.
    auto declRefType = doReplace(declRef.getType(), depth);
    // Forward nullptr from elaborator to signal a skipped node to avoid race
    // condition.
    if (!declRefType)
      return nullptr;
    if (auto it = declBindings.find(declRef.getName());
        it != declBindings.end()) {
      auto resultV = upbindValue(it->second);
      // If we are mapping between a sugared and non-sugared version of the
      // parameter, make sure to keep a consistent type.  This enables us to
      // substitute values into parameter expressions that have sugared and
      // canonical forms.
      if (resultV.getType() != declRefType &&
          isEqualCanon(resultV.getType(), declRefType))
        resultV = ParamOperatorAttr::getRebind(resultV, declRefType);
      result = resultV;
    } else {
      result = ParamDeclRefAttr::get(declRef.getName(), declRefType);
    }
  } else if (auto indexRef = dyn_cast<ParamIndexRefAttr>(attr);
             indexRef && indexRef.getDepth() == depth) {
    assert(indexRef.getIndex() < indexBindings.size() &&
           "parameter index out of range");
    auto indexRefType = doReplace(indexRef.getType(), depth);
    // Forward nullptr from elaborator to signal a skipped node to avoid race
    // condition.
    if (!indexRefType)
      return nullptr;
    TypedAttr resultV = indexBindings[indexRef.getIndex()];
    if (resultV) {
      resultV = cast<TypedAttr>(upbindValue(resultV));
      // If we are mapping between a sugared and non-sugared version of the
      // parameter, make sure to keep a consistent type.  This enables us to
      // substitute values into parameter expressions that have sugared and
      // canonical forms.
      if (resultV.getType() != indexRefType &&
          isEqualCanon(resultV.getType(), indexRefType))
        resultV = ParamOperatorAttr::getRebind(resultV, indexRefType);
    } else if (indexRefType == indexRef.getType()) {
      resultV = indexRef; // Reuse the IndexRef if the type matches.
    } else {              // Otherwise rebuild it.
      resultV = ParamIndexRefAttr::get(indexRef.getDepth(), indexRef.getIndex(),
                                       indexRefType);
    }
    result = resultV;
  } else if (isa<MLIROpAttr>(attr)) {
    // Expression functions and MLIR operation expressions are isolated from
    // above, so don't collect from them.
  } else if (auto [condVal, skip] = narrowCondOp(attr, depth);
             condVal || skip) {
    if (skip)
      return nullptr;
    // If condition is a constant rebind only one of the clauses.
    auto op = cast<ParamOperatorAttr>(attr);
    if (condVal.getValue().isZero())
      result = replaceImpl(op.getOperands()[2], depth);
    else
      result = replaceImpl(op.getOperands()[1], depth);
    if (!result)
      return nullptr;
  } else if (auto chain = dyn_cast<PropositionChainAttr>(attr)) {
    // Like `cond`, stop at a deciding operand and leave the rest unevaluated.
    SmallVector<TypedAttr> operands;
    for (TypedAttr operand : chain.getOperands()) {
      auto newOperand = cast_if_present<TypedAttr>(replaceImpl(operand, depth));
      if (!newOperand)
        return nullptr;
      if (PropositionChainAttr::isDecidingConstant(chain.getKind(), newOperand))
        return newOperand;
      operands.push_back(newOperand);
    }
    result = PropositionChainAttr::get(chain.getKind(), operands);
  } else if (auto bindParams = dyn_cast<BindParamsAttr>(attr)) {
    bool changed = false;
    // BindParamsAttr must always be re-created using an Evaluation Context.
    SmallVector<TypedAttr> newBoundValues;
    ParamsBindingArrayAttr params = bindParams.getParams();
    for (TypedAttr param : params.getBoundValues()) {
      auto newParam = replaceImpl(param, depth);
      if (!newParam)
        return nullptr;
      changed |= newParam != param;
      newBoundValues.push_back(cast<TypedAttr>(newParam));
    }

    Attribute newGenerator = replaceImpl(bindParams.getGenerator(), depth);
    if (!newGenerator)
      return nullptr;
    changed |= newGenerator != bindParams.getGenerator();

    Type newType = replaceImpl(bindParams.getType(), depth);
    if (!newType)
      return nullptr;
    changed |= newType != bindParams.getType();

    if (changed) {
      TypedAttr result = BindParamsAttr::get(
          bindParams.getContext(), cast<TypedAttr>(newGenerator),
          ParamsBindingArrayAttr::get(bindParams.getContext(),
                                      params.getBoundMask(), newBoundValues),
          bindParams.getDischarged(), newType, getEvaluationContext());
      if (!result)
        return nullptr;
      assert(isEqualCanon(result.getType(), newType) &&
             "inferred bind_params type must match rebound type");
      return result;
    }
    return bindParams;
  } else {
    SmallVector<Attribute, 16> newAttrs;
    SmallVector<Type, 16> newTypes;
    // Stop walking and propagate failures when they occur.
    bool changed = false;
    bool failed = false;
    attr.walkImmediateSubElements(
        [&](Attribute attr) {
          if (failed)
            return;
          Attribute newAttr = replaceImpl(attr, depth);
          if (!newAttr)
            failed = true;
          changed |= newAttr != attr;
          newAttrs.push_back(newAttr);
        },
        [&](Type type) {
          if (failed)
            return;
          Type newType = replaceImpl(type, depth);
          if (!newType)
            failed = true;
          changed |= newType != type;
          newTypes.push_back(newType);
        });
    if (failed)
      return nullptr;
    if (changed)
      result = attr.replaceImmediateSubElements(newAttrs, newTypes);
  }

  // If an evaluatable parameter persisted, try to simplify it with additional
  // context.
  if (evaluationContext) {
    if (auto attr = dyn_cast<ContextuallyEvaluatedAttrInterface>(result)) {
      FailureOr<TypedAttr> expr = evaluationContext->evaluateExpression(attr);
      if (succeeded(expr))
        result = *expr;
    }
  }
  return result;
}

Type ParameterEvaluator::doReplace(Type type, size_t depth) {
  if (isEvaluatorFixedPoint(type, depth))
    return type;

  Type result = type;

  if (isa<ParameterScopeTypeInterface>(type))
    ++depth;

  // Rebind types in aggregates that implement SubElementTypeInterface.
  SmallVector<Attribute, 16> newAttrs;
  SmallVector<Type, 16> newTypes;
  bool changed = false;
  // Stop walking and propagate failures when they occur.
  bool failed = false;
  type.walkImmediateSubElements(
      [&](Attribute attr) {
        if (failed)
          return;
        Attribute newAttr = replaceImpl(attr, depth);
        if (!newAttr)
          failed = true;
        changed |= newAttr != attr;
        newAttrs.push_back(newAttr);
      },
      [&](Type type) {
        if (failed)
          return;
        Type newType = replaceImpl(type, depth);
        if (!newType)
          failed = true;
        changed |= newType != type;
        newTypes.push_back(newType);
      });
  if (failed)
    return nullptr;
  if (changed && isa<FuncType>(type)) {
    auto metadata = cast<FnMetadataAttr>(newAttrs.front());
    if (auto dialectMetadata = metadata.getMetadata()) {
      auto rebound = dialectMetadata.rebindFuncMetadata(cast<FuncType>(type),
                                                        *this, depth);
      if (!rebound)
        return nullptr;
      if (rebound != dialectMetadata)
        newAttrs.front() = metadata.getWithMetadata(rebound);
    }
  }
  if (changed)
    result = type.replaceImmediateSubElements(newAttrs, newTypes);

  result = tryConcretizeDeferredType(result, evaluationContext);

  // If an evaluatable type persists, try to simplify it with additional
  // context. A type with an escaping parameter reference is still abstract, so
  // do not evaluate it until that parameter is bound.
  if (evaluationContext) {
    auto evalType = dyn_cast<ContextuallyEvaluatedTypeInterface>(result);
    if (evalType && !EscapingReferenceFinder::check(result)) {
      FailureOr<Type> foldedType =
          evalType.evaluateWithContext(*evaluationContext);
      if (succeeded(foldedType))
        result = *foldedType;
    }
  }
  return result;
}

//===----------------------------------------------------------------------===//
// ParameterEvaluator debugging support.
//===----------------------------------------------------------------------===/r

// Note: this dumps out in non-stable hash table order, only use for debugging
// purposes!
void ParameterEvaluator::dump() const {
  auto &os = llvm::errs();
  os << "ParameterEvaluator: \n";
  for (auto [name, value] : declBindings)
    os << "  " << name << " = " << value << "\n";
  for (auto [idx, value] : llvm::enumerate(indexBindings))
    os << "  *(0," << idx << ") = " << value << "\n";
}

//===----------------------------------------------------------------------===//
// Helper methods involving parameter evaluation.
//===----------------------------------------------------------------------===//

std::optional<PartiallySpecializedInputParams>
PartiallySpecializedInputParams::from(
    ArrayRef<Type> paramTypes, ParamsBindingArrayAttr paramBindings,
    ParameterEvaluationContext *evaluationContext,
    function_ref<InFlightDiagnostic()> emitErrorFn,
    const llvm::BitVector &dischargedBodyConstraints) {
  // Verify the number of input parameters.
  if (paramBindings.size() != paramTypes.size()) {
    assert(emitErrorFn && "unexpected invalid bindings");
    emitErrorFn() << "generator type expects " << paramTypes.size()
                  << " parameters but got bindings for "
                  << paramBindings.size();
    return std::nullopt;
  }

  PartiallySpecializedInputParams result;
  result.dischargedBodyConstraints = dischargedBodyConstraints;
  ParameterEvaluator &evaluator = result.evaluator;
  SmallVector<Type, 16> &unboundParamTypes = result.unboundParamTypes;
  llvm::BitVector &boundParams = result.boundParams;
  boundParams.resize(paramTypes.size());

  evaluator.setEvaluationContext(evaluationContext);
  // Every binding is written inside the specialized generator, the scope the
  // parameter types and the body live in.
  IndexDepthAdjuster addOneAdjuster(/*adjustDepth=*/1);

  auto remapType = [&](Type type) -> Type {
    return evaluator.getReboundType(type);
  };

  const TypedAttr *nextBoundValue = paramBindings.getBoundValues().begin();
  for (auto [paramNo, isBound, type] :
       llvm::enumerate(paramBindings.getBoundMask().asArrayRef(), paramTypes)) {
    // Bound parameters are allowed to refine the type of subsequent
    // parameters, e.g. in `<ty: type, fn: () -> !kgen.param<ty>>`, the
    // expected type of the second parameter will be refined when the first
    // parameter is bound.
    auto remappedDeclType = remapType(type);

    // Even if we're skipping a binding site, we still need to remap the decl.
    if (!isBound) {
      // An unbound parameter stays a parameter of the specialized generator:
      // bind it to that generator's own variable at its new index.
      //
      // NOTE: we don't do depth adjustment here because the conversion since we
      // view every unbound attr as quoted.
      auto value = ParamIndexRefAttr::get(
          /*depth=*/0, unboundParamTypes.size(), remappedDeclType);
      unboundParamTypes.push_back(remappedDeclType);
      evaluator.appendIndexBinding(value);
    } else {
      TypedAttr value = *nextBoundValue++;
      // The value comes from the caller, one scope out, and may refer to
      // outer-context indexed parameters. Increase depth by one when pushing
      // into the current scope.
      TypedAttr inScope = [&]() {
        // A quoted value already lives in the generator's own scope (e.g. an
        // in-scope parameter default). Its references to earlier parameters
        // are still numbered in the original generator's parameter space.
        if (auto quote = sugarDynCast<QuoteAttr>(value))
          return evaluator.getReboundAttribute(quote.getQuotedParam());
        return addOneAdjuster.replace(value);
      }();

      auto inScopeType = inScope.getType();
      if (inScopeType != remappedDeclType &&
          !isEqualCanon(inScopeType, remappedDeclType)) {
        if (!emitErrorFn)
          return {};
        // Report both types as the caller writes them.
        IndexDepthAdjuster toCallerScope(/*adjustDepth=*/-1);
        emitErrorFn() << "caller input parameter #" << paramNo << " has type "
                      << value.getType() << " but callee expected type "
                      << toCallerScope.replace(remappedDeclType);
        return {};
      }

      // Realign sugar if necessary.
      if (inScopeType != remappedDeclType)
        inScope = ParamOperatorAttr::getRebind(inScope, remappedDeclType);

      evaluator.appendIndexBinding(inScope);
      boundParams.set(paramNo);
    }
  }

  return result;
}
