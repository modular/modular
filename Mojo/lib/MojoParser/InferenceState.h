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
// Shared state for parameter inference implementations.
//
//===----------------------------------------------------------------------===//

#ifndef KGEN_MOJOPARSER_INFERENCESTATE_H
#define KGEN_MOJOPARSER_INFERENCESTATE_H

#include "DeferredTypingContext.h"
#include "Mojo/KGENDialect/KGENParameters.h"
#include "Mojo/KGENDialect/ParameterEvaluator.h"
#include "Mojo/MojoParser/CallOperands.h"
#include "Mojo/MojoParser/Constraints.h"
#include "Mojo/MojoParser/MojoDiags.h"
#include "llvm/Support/SaveAndRestore.h"

#include <cstddef>

namespace M::KGEN {
class GeneratorType;
} // namespace M::KGEN

namespace M::KGEN::LIT {

class ASTDecl;
class CallParamInf;
class ParamInf;
class ParamMatcher;
class SharedState;
class StructDeclOp;
class ParserEvaluationContext;

//===----------------------------------------------------------------------===//
// VerifiedParamBindings
//===----------------------------------------------------------------------===//

/// A set of parameter bindings that have been verified against a particular
/// Pog list signature by parameter inference. The verified-against-signature
/// invariant is what differentiates this from a raw `ParamsBindingArrayAttr`,
/// and is what makes the specialization helpers below well-defined.
///
/// A default-constructed (or null) value represents failed inference; users
/// should check the truthiness of the value before invoking any specialization
/// method.

using ParamToReEmit = std::pair<OperandNeedingReEmission, ASTExprAnd<AnyValue>>;
using ParamToReEmitList = std::vector<ParamToReEmit>;

class VerifiedParamBindings {
public:
  VerifiedParamBindings() = default;
  VerifiedParamBindings(const VerifiedParamBindings &) = delete;
  VerifiedParamBindings &operator=(const VerifiedParamBindings &) = delete;
  VerifiedParamBindings(VerifiedParamBindings &&) = default;
  VerifiedParamBindings &operator=(VerifiedParamBindings &&) = default;

  /// Truthiness reflects whether inference succeeded (i.e. the underlying
  /// `ParamsBindingArrayAttr` is non-null). Note that a successful inference
  /// can still produce zero bindings (for non-parametric callables); use
  /// `empty()` / `size()` to distinguish "no bindings to apply".
  explicit operator bool() const { return bool(bindings); }
  bool empty() const { return size() == 0; }
  size_t size() const { return bindings ? bindings.size() : 0; }

  /// Materialize the bindings, with one entry per parameter of the verified
  /// signature, or failure if emitting a deferred binding failed.
  FailureOr<ParamsBindingArrayAttr> materializeBinding() {
    // Null `bindings` with nothing to re-emit means "no bindings" (e.g. a
    // plain function reference), which is not a failure.
    if (failed(reEmitIfNecessary()))
      return failure();
    assert(paramsNeedReEmission.empty());
    return bindings;
  }

  /// Return one value per parameter, null where the parameter is unbound.
  SmallVector<TypedAttr> getDenseBindingArray() const {
    return bindings ? bindings.getDenseBindingArray()
                    : SmallVector<TypedAttr>{};
  }
  /// Mask for body constraints discharged by these bindings.
  const llvm::BitVector &getDischargedBodyConstraints() const {
    return dischargedBodyConstraints;
  }

  /// Specialize a struct declaration with the verified bindings. Emits any
  /// deferred bindings first; returns null if that fails.
  TypedAttr specializeStructType(StructDeclOp structOp);

  /// Specialize a generator value (handles `StructMetaType` specially as the
  /// previous `InferenceState::getSpecializedGenerator` did). Emits any
  /// deferred bindings first; returns null if that fails.
  TypedAttr specializeGenerator(TypedAttr generator);

  /// Specialize a generator type via the type-level
  /// `GeneratorType::getSpecializedGenerator` API.
  Type specializeGeneratorType(GeneratorType genType) const;

  void setBindings(ParamsBindingArrayAttr bindings) {
    this->bindings = bindings;
  }

private:
  VerifiedParamBindings(ParamsBindingArrayAttr bindings,
                        llvm::BitVector dischargedBodyConstraints,
                        ParserEvaluationContext &evaluationContext,
                        ASTDecl &declScope,
                        ParamToReEmitList &&paramsNeedReEmission)
      : bindings(bindings),
        dischargedBodyConstraints(std::move(dischargedBodyConstraints)),
        evaluationContext(&evaluationContext), declScope(&declScope),
        paramsNeedReEmission(std::move(paramsNeedReEmission)) {}

  ParamsBindingArrayAttr bindings;
  llvm::BitVector dischargedBodyConstraints;
  ParserEvaluationContext *evaluationContext = nullptr;

  ASTDecl *declScope = nullptr;
  ParamToReEmitList paramsNeedReEmission;

  /// Emit the deferred parameter bindings and replace their placeholders in
  /// `bindings`, set bindings to nullptr when failed
  LogicalResult reEmitIfNecessary();

  friend class CallParamInf;
  friend class ParamInf;
};

/// Holds an optional in-flight diagnostic that can be discarded (e.g. for
/// try-style inference). InferenceState uses this as its diagnostic sink.
class OptionalDiag {
public:
  OptionalDiag(SharedState &shared, SMLoc defaultLoc, bool discardError);

  // Allow moving
  OptionalDiag(OptionalDiag &&other) = default;
  OptionalDiag &operator=(OptionalDiag &&other) = default;

  // Don't allow copying
  OptionalDiag(const OptionalDiag &) = delete;
  OptionalDiag &operator=(const OptionalDiag &) = delete;

  ~OptionalDiag() {
    if (discardError && diag.has_value())
      diag->abandon();
  }

  void release() { discardError = false; }

  /// Whether the holder of this diagnostic intends to silently discard any
  /// emitted error (e.g. overload filtering paths set this to suppress
  /// noise). Code that *opts to* emit additional diagnostics outside the
  /// `getDiag` channel should consult this so the noise is not bypassed.
  bool isDiscarding() const { return discardError; }

  /// Callback that returns a MojoInflightDiag for the given location (or
  /// default). Invoking the callback records that an error was emitted.
  llvm::function_ref<MojoInflightDiag &(std::optional<SMLoc>)> getDiag();

  bool hasErrorEmitted() const { return diag.has_value(); }

  MojoInflightDiag &attachNote(SMLoc loc) & {
    diag->attachNote(loc);
    return *diag;
  }

  MojoInflightDiag &attachNote(ASTDecl &decl) & {
    diag->attachNote(decl);
    return *diag;
  }

  /// Take the emitted diagnostic if any.
  std::optional<MojoInflightDiag> takeMojoDiag() { return std::move(diag); }

private:
  bool discardError;
  std::optional<MojoInflightDiag> diag;
  std::function<MojoInflightDiag &(std::optional<SMLoc>)> getDiagClosure;
};

/// A ParameterEvaluator paired with the param-ref depth of the values handed
/// to it. Inference recurses past `ParameterScopeTypeInterface`s while matching
/// signatures, which moves the depth at which index references point back to
/// the inferred parameters, see PSTIAIRAID.
class DepthAwareEvaluator : public ParameterEvaluator {
public:
  explicit DepthAwareEvaluator(ParameterEvaluator evaluator)
      : ParameterEvaluator(std::move(evaluator)) {}

  size_t getDepth() const { return depth; }

  /// Enters one more signature scope for the lifetime of the returned object.
  llvm::SaveAndRestore<size_t> enterSignatureScope() {
    return llvm::SaveAndRestore<size_t>(depth, depth + 1);
  }

  /// Returns to the decl scope at depth 0 for the lifetime of the returned
  /// object.
  llvm::SaveAndRestore<size_t> enterDeclScope() {
    return llvm::SaveAndRestore<size_t>(depth, 0);
  }

  /// Rebinds a value found at the current depth. These hide the base class
  /// versions, which rebind at depth 0.
  Type getReboundType(Type type) { return replaceAtDepth(type, depth); }
  Attribute getReboundAttribute(Attribute attr) {
    return replaceAtDepth(attr, depth);
  }
  TypedAttr getReboundAttribute(TypedAttr attr) {
    return replaceAtDepth(attr, depth);
  }

private:
  size_t depth = 0;
};

class InferenceState {
public:
  InferenceState(ASTDecl &declScope, ArrayRef<Type> declaredParamTypes,
                 PogListAttr declaredParamPogs, SMLoc defaultLoc,
                 bool discardError, TypedAttr additionalAssumptions,
                 DeferredTypingContext *deferredTypingContext = nullptr);
  virtual ~InferenceState() = default;

  ASTDecl &getDeclScope() const { return declScope; }
  SharedState &getShared() const { return shared; }

  /// Return a diagnostic emitter for the given location (or default).
  MojoInflightDiag &getMojoDiag(std::optional<SMLoc> loc) {
    return diag.getDiag()(loc);
  }

  void setInferredValue(size_t paramIdx, TypedAttr paramVal,
                        bool isDefaulted = false);
  virtual bool isExplicitlyUnbound(size_t paramIdx) const = 0;

  /// Verify the body constraints declared on the signature against the
  /// current parameter bindings.
  LogicalResult
  checkBodyConstraints(ArrayRef<ConstraintAttr> extraConstraints = {});

  /// Unprovable constraints from body constraints. These are considered "soft"
  /// errors that won't fail inference by default. Users of InferenceState can
  /// choose to surface these errors at the appropriate time.
  /// Filled in by `checkBodyConstraints`.
  SmallVector<ConstraintAttr> bodyUnprovableConstraints;
  /// Mask of body constraints discharged by inference.
  /// Filled in by `checkBodyConstraints`.
  llvm::BitVector dischargedBodyConstraints;

  /// When non-null, body-constraint inconclusiveness at single-candidate
  /// binding sites is silently accepted and the unprovable body constraints
  /// are appended here for the caller to discharge later. This is a routing
  /// policy, similar to `discardError`, set once for the lifetime of an
  /// inference operation.
  DeferredTypingContext *deferredTypingContext;

  /// Facts that hold at the site driving this inference but are not reachable
  /// from `declScope`'s lexical assumptions. This is set once for the lifetime
  /// of an inference operation.
  TypedAttr additionalAssumptions;

  // Debug util.
  void dump() const;

  /// The number of implicit conversions required.  Normal implicit
  /// conversions count as 2 each, nonmaterializable value conversions count
  /// as 1.
  size_t numImplicitConversions = 0;

protected:
  friend class ParamMatcher;

  /// Returns how many signature types deep inference is inside parameter
  /// expressions, which determines which index references we match against.
  ///
  /// As we search for param-refs, recursively, we'll be recursing past
  /// `FnTypeGeneratorType`s (and other `ParameterScopeTimeInterface`s),
  /// which changes what param-ref depths we're watching for; the param-refs'
  /// depths would be greater (have to reach further outward so to speak, past
  /// more generator types) to reference param-decls in the
  /// ParameterInferenceState's original scope. The depth of `evaluator`
  /// tracks that number, see PSTIAIRAID.
  size_t getParamIndexRefDepth() const { return evaluator.getDepth(); }

  /// Enters one more signature scope for the lifetime of the returned object.
  llvm::SaveAndRestore<size_t> enterSignatureScope() {
    return evaluator.enterSignatureScope();
  }

  /// Returns the index of the first reference to a parameter being inferred,
  /// looking from the current param-ref depth.
  template <typename T>
  std::optional<size_t> findOneReference(T value) {
    return paramFinder.findOneReference(value, getParamIndexRefDepth());
  }
  template <typename T>
  bool hasReferences(T value) {
    return findOneReference(value).has_value();
  }

  ASTDecl &declScope;
  SharedState &shared;
  DepthAwareEvaluator evaluator;
  ArrayRef<Type> declaredParamTypes;
  PogListAttr declaredParamPogs;

private:
  ParamIndexRefAttrFinder paramFinder;

public:
  OptionalDiag diag;
};

} // namespace M::KGEN::LIT

#endif // KGEN_MOJOPARSER_INFERENCESTATE_H
