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

#include "Mojo/MojoParser/DeclResolver.h"

#include "ClosureEmitter.h"
#include "DLValues.h"
#include "ExprNodes.h"
#include "IREmitter.h"
#include "ModuleStore.h"
#include "Mojo/MojoParser/ASTDecl.h"
#include "Mojo/MojoParser/Constraints.h"
#include "Mojo/MojoParser/ModuleLoader.h"
#include "MojoUtils.h"
#include "ParamMatcher.h"
#include "ParserBase.h"
#include "ParserEvaluationContext.h"
#include "ParserProfiler.h"
#include "Signatures.h"
#include "SpecializeInf.h"
#include "StabilityMarkers.h"
#include "StructEmitter.h"
#include "Traits.h"

#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENParameters.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/KGENDialect/ParameterEvaluator.h"
#include "Mojo/LITDialect/LITOps.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/ToolCommon/CompilationOptions.h"
#include "Support/Compiler/OperationUtils.h"
#include "Support/Filesystem/Paths.h"

#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/LITDialect/LITUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/SourceMgr.h"

using namespace M;
using namespace KGEN;
using M::HLCF::ReturnOp;
using M::HLCF::UnreachableOp;
using namespace LIT;

/// If the given ASTDecl represents an extension, return the ASTDecl for its
/// target struct. If the given ASTDecl represents a struct, return the struct
/// itself. Returns nullptr if this is neither a struct nor an extension.
static StructASTDecl *getStructOrTargetStruct(ASTDecl &decl,
                                              DeclResolver &declResolver) {
  if (auto *extensionDecl = dyn_cast<ExtensionASTDecl>(&decl)) {
    auto targetStructRefMaybe = extensionDecl->getOp().getTargetStruct();
    if (targetStructRefMaybe)
      return &cast<StructASTDecl>(
          declResolver.getDeclForTypeSymbol(*targetStructRefMaybe));
  } else if (auto *structDecl = dyn_cast<StructASTDecl>(&decl)) {
    return structDecl;
  }
  return nullptr;
}

/// Parse an expression and immediately resolve it to a type.  This returns
/// failure on parse error.
static ParseResult parseType(ParserBase &p, ASTType &result, ASTDecl &declScope,
                             std::optional<size_t> stmtIndent,
                             TypeStrictness strictness) {
  ExprNode *expr = nullptr;
  if (p.parseExpression(expr, stmtIndent))
    return failure();

  IREmitter emitter(declScope, EC_Type);
  result = emitter.emitExprType(expr, strictness);
  if (!result)
    return failure();

  return success();
}

/// The witness name of a trait requirement: a method's mangled symbol (methods
/// overload) or an alias's declared name.
static StringAttr getWitnessName(Operation *traitMemberOp) {
  if (auto fnOp = dyn_cast<FnOp>(traitMemberOp))
    return fnOp.getSymNameAttr();
  return cast<AliasDeclOp>(traitMemberOp).getDeclName();
}

/// Resolve the witness of `structDecl`'s conformance that the trait's
/// `defaultedOp` stands in for.
static LogicalResult resolveDefaultedOpFromTrait(DeclResolver &resolver,
                                                 Operation *defaultedOp,
                                                 StructASTDecl &structDecl) {
  auto traitDeclOp = defaultedOp->getParentOfType<TraitDeclOp>();
  auto traitSymbol =
      TraitSymbolAttr::get(getFullyResolvedSymbolRef(traitDeclOp));
  ConformanceASTDecl *conformanceDecl =
      structDecl.lookupConformance(traitSymbol);
  assert(conformanceDecl && "expected a conformance for the trait");

  // Body resolving the conformance resolves the trait's members, which gives
  // the default its symbol and so its witness name.
  if (failed(resolver.resolveBody(*conformanceDecl, structDecl.getLoc())))
    return failure();
  return resolveConformanceMember(*conformanceDecl,
                                  getWitnessName(defaultedOp));
}
//===----------------------------------------------------------------------===//
// Decorator Support
//===----------------------------------------------------------------------===//

namespace {
/// Decorators attached to a declaration may be "signature" decorators or "body"
/// decorators.
///
/// - Signature decorators are applied during the resolution of the signature of
///   a declaration before it is name bound.
/// - Body decorators are applied after the body of the declaration is fully
///   resolved.
///
/// This is the base class for handling decorators on declarations. Signature
/// decorators are processed first and then leftover decorators are persisted
/// until body resolution is complete via the SharedState.
class Decorators : public SharedStateUser {
public:
  /// Create a class to handle decorators for a decl. If `signatureOnly` is set,
  /// the class will reject any decorator not processed during signature
  /// resolution.
  Decorators(ASTDecl &decl, bool signatureOnly = false)
      : SharedStateUser(decl.getShared()), decl(decl),
        signatureOnly(signatureOnly) {}

  /// Handle the `@deprecated` decorator for all decls.
  LogicalResult handleDeprecated(ExprNode *expr, ASTDecl &decl);

  /// Handle the `@unavailable` decorator for all decls.
  LogicalResult handleUnavailable(ExprNode *expr, ASTDecl &decl);

  /// Handle the `@stable` decorator for decls that implement
  /// StabilityDecoratorInterface.
  LogicalResult handleStable(ExprNode *expr, ASTDecl &decl);

  /// Handle the `@doc_hidden` decorator for decls that implement
  /// DocHiddenDecoratorInterface (AliasDeclOp and StructFieldOp).
  LogicalResult handleDocHidden(ExprNode *expr, ASTDecl &decl);

  /// Process signature decorators on the declaration using the provided
  /// functor. The functor should return success if the decorator was processed
  /// as a signature decorator. Any leftover decorators are emitted and deferred
  /// as body decorators.
  void applySignatureDecorators(
      ArrayRef<std::pair<ExprNode *, LexerCursor>> decoratorExprs,
      function_ref<LogicalResult(ExprNode *)> process = [](ExprNode *) {
        return failure();
      });

  /// Process body decorators on the declaration using the provided functor.
  /// The functor should return success if the decorator was processed as a
  /// body decorator. Any leftover decorators are emitted and set on the
  /// operation.
  void applyBodyDecorators(function_ref<LogicalResult(ExprNode *)> process);

  /// Process body decorators on a declaration that handles none of its own.
  /// Leftover decorators are emitted as expressions, so this rejects the ones
  /// the expression emitter cannot name.
  void applyBodyDecorators();

private:
  /// Validate compiler decorators that are allowed to propagate.
  LogicalResult validateCompilerDecorator(TypedAttr attr);

  /// Parse a message-or-use decorator and forward the resulting (reason,
  /// optional replacement) pair to `setter`. Centralizes the duplicated
  /// logic shared by `handleDeprecated` and `handleUnavailable`.
  ///
  /// `validateDecl` is an optional extra check applied after the
  /// `StabilityDecoratorInterface` check. It should emit its own error and
  /// return `failure()` if the decl kind is not allowed for this decorator;
  /// returning `success()` lets parsing continue. When unset, any decl that
  /// implements `StabilityDecoratorInterface` is accepted.
  LogicalResult handleMessageDecorator(
      ExprNode *expr, ASTDecl &decl, StringRef name,
      function_ref<void(StabilityDecoratorInterface itf, StringAttr reason,
                        StringAttr replacement)>
          setter,
      function_ref<LogicalResult(Operation *op)> validateDecl = {});

  /// The declaration this class is applying decorators to.
  ASTDecl &decl;
  /// Whether only signature decorators are allowed.
  bool signatureOnly;
};
} // namespace

LogicalResult Decorators::handleMessageDecorator(
    ExprNode *expr, ASTDecl &decl, StringRef name,
    function_ref<void(StabilityDecoratorInterface itf, StringAttr reason,
                      StringAttr replacement)>
        setter,
    function_ref<LogicalResult(Operation *op)> validateDecl) {
  // Detect bare `@<name>` and complain that a message must be explicitly
  // specified.
  if (auto declRef = dyn_cast<DeclRefNode>(expr);
      declRef && declRef->spelling == name) {
    std::string message = llvm::formatv(
        "@{0} requires a reason message or a replacement symbol (with "
        "'use')",
        name);
    std::string placeholder =
        llvm::formatv("(\"insert {0} message here\")", name);
    shared.emitError(expr->getLoc(), message) << FixIt::insertAfterToken(
        expr->getRange().getEnd(), placeholder, shared.diags);
    return success();
  }

  auto callNode = dyn_cast<CallNode>(expr);
  if (!callNode)
    return failure();
  auto declRef = dyn_cast<DeclRefNode>(callNode->callee);
  if (!declRef || declRef->spelling != name)
    return failure();

  // From here on, we've matched @<name> - all paths must return success().

  // Check that the decl's operation implements StabilityDecoratorInterface.
  Operation *op = decl.getIfOperation();
  auto stabilityInterface =
      op ? dyn_cast<StabilityDecoratorInterface>(op) : nullptr;
  if (!stabilityInterface) {
    shared.emitError(expr->getLoc())
        << "@" << name << " decorator is not supported on this declaration";
    return success();
  }

  // Apply the decorator-specific decl-kind restriction (if any). The
  // validator is expected to emit its own diagnostic on rejection.
  if (validateDecl && failed(validateDecl(op)))
    return success();

  if (callNode->operands.size() != 1) {
    shared.emitError(
        expr->getLoc(),
        llvm::formatv(
            "@{0} accepts either a reason message or a replacement symbol "
            "(with 'use')",
            name));
    return success();
  }

  auto &arg = callNode->operands.front();
  // Handle a positional string, or a `reason=` keyword argument.
  if (arg.isPositional() || (arg.isKeyword() && arg.name == "reason")) {
    auto strExpr = dyn_cast<StringLiteralNode>(arg.expr);
    if (!strExpr) {
      shared.emitError(arg.expr->getLoc(),
                       "'reason' argument must be a string literal");
      return success();
    }
    setter(stabilityInterface,
           StringAttr::get(getContext(), strExpr->getValue()),
           /*replacement=*/{});
    return success();
  }

  // Handle a `use=symbol` keyword argument.
  if (arg.isKeyword() && arg.name == "use") {
    auto target = dyn_cast<DeclRefNode>(arg.expr);
    if (!target) {
      shared.emitError(arg.expr->getLoc(), "'use' must reference a symbol");
      return success();
    }

    // A member of a struct, trait, or extension, such as a method or a
    // `comptime` member, names a sibling member: the fix-it rewrites only the
    // member name at the use site. Unqualified lookup skips type bodies, so
    // members look in the type itself. Other decls use unqualified lookup.
    ASTDecl *memberParent =
        dyn_cast_if_present<TypeScopeASTDecl>(decl.getParentDecl());
    ASTDecl *scope = memberParent ? memberParent : decl.getParentDecl();
    LookupResult lookup = shared.lookupAndResolveDecl(
        target->spelling, target->getLoc(), *scope,
        /*searchParentScopes=*/memberParent == nullptr);

    if (lookup.isErroneous())
      return success();

    if (lookup.getIfSuccess().empty()) {
      shared.emitError(target->getLoc(), "cannot reference unknown value '")
          << target->spelling << "'";
      return success();
    }

    std::string sourceName;
    if (auto sym = dyn_cast<mlir::SymbolOpInterface>(op)) {
      sourceName = sym.getName();
    } else if (auto fn = dyn_cast<FnOp>(op)) {
      sourceName = fn.getSourceName() ? fn.getSourceName()->str()
                                      : "<anonymous function>";
    } else if (auto alias = dyn_cast<AliasDeclOp>(op)) {
      sourceName = demangleParameterName(alias.getParamDecl().getName());
    } else {
      assert(false && "unhandled case");
      sourceName = "<unhandled case>";
    }

    auto reason = StringAttr::get(
        getContext(), llvm::formatv("'{0}' is {1}, use '{2}' instead",
                                    sourceName, name, target->spelling));
    auto replacement = StringAttr::get(getContext(), target->spelling);
    setter(stabilityInterface, reason, replacement);
    return success();
  }

  shared.emitError(
      expr->getLoc(),
      llvm::formatv("{0} must specify either a message or a symbol (with the "
                    "'use' argument)",
                    name));
  return success();
}

LogicalResult Decorators::handleDeprecated(ExprNode *expr, ASTDecl &decl) {
  return handleMessageDecorator(
      expr, decl, "deprecated",
      [](StabilityDecoratorInterface itf, StringAttr reason,
         StringAttr replacement) {
        itf.setDeprecationInfoAttr(
            DeprecationInfoAttr::get(reason, replacement));
      });
}

LogicalResult Decorators::handleUnavailable(ExprNode *expr, ASTDecl &decl) {
  return handleMessageDecorator(
      expr, decl, "unavailable",
      [](StabilityDecoratorInterface itf, StringAttr reason,
         StringAttr replacement) {
        itf.setUnavailableInfoAttr(
            UnavailableInfoAttr::get(reason, replacement));
      },
      // @unavailable is only allowed on functions and methods. Structs,
      // traits, comptime aliases, etc. are rejected.
      [&](Operation *op) -> LogicalResult {
        if (isa<FnOp>(op))
          return success();
        shared.emitError(
            expr->getLoc(),
            "@unavailable can only be applied to functions and methods");
        return failure();
      });
}

LogicalResult Decorators::handleStable(ExprNode *expr, ASTDecl &decl) {
  // Common logic applied once @stable has been matched on a supported decl.
  auto applyStable = [&](StringAttr sinceVersion = {}) -> LogicalResult {
    Operation *op = decl.getIfOperation();
    auto stabilityInterface =
        op ? dyn_cast<StabilityDecoratorInterface>(op) : nullptr;
    if (!stabilityInterface) {
      shared.emitError(
          expr->getLoc(),
          "@stable decorator is not supported on this declaration");
      return success();
    }
    // Check for @stable member in an unstable struct/trait - this is an error.
    if (checkStableMemberInUnstableParent(decl, expr->getLoc(), shared))
      return success(); // Handled (with error).
    stabilityInterface.setHasStableDecorator(true);
    if (sinceVersion)
      stabilityInterface.setStableSinceVersionAttr(sinceVersion);
    return success();
  };

  // Handle @stable(...) call form.
  if (auto callNode = dyn_cast<CallNode>(expr)) {
    auto callee = dyn_cast<DeclRefNode>(callNode->callee);
    if (!callee || callee->spelling != "stable")
      return failure(); // Not our decorator.

    // From here on, we've matched @stable(...) - all paths must return
    // success().

    if (callNode->operands.size() != 1) {
      shared.emitError(
          expr->getLoc(),
          "@stable accepts only one argument, either 'since' or 'recursive'");
      return success();
    }

    auto &arg = callNode->operands.front();
    if (!arg.isKeyword()) {
      shared.emitError(arg.expr->getLoc(),
                       "@stable requires a keyword argument ('since' or "
                       "'recursive'), not a positional argument");
      return success();
    }

    if (arg.name == "recursive") {
      auto *boolNode = dyn_cast<BoolLiteralNode>(arg.expr);
      if (!boolNode || !boolNode->value) {
        shared.emitError(arg.expr->getLoc(),
                         "'recursive' argument to @stable must be True");
        return success();
      }
      // recursive=True is only valid on import statements, and import
      // decorator handling is done eagerly in parseFromImportDecorators.
      shared.emitError(expr->getLoc(),
                       "@stable(recursive=True) is only valid on import "
                       "statements");
      return success();
    }

    if (arg.name != "since") {
      shared.emitError(arg.expr->getLoc(),
                       "@stable only accepts keyword arguments 'since' or "
                       "'recursive'");
      return success();
    }

    auto strExpr = dyn_cast<StringLiteralNode>(arg.expr);
    if (!strExpr) {
      shared.emitError(arg.expr->getLoc(),
                       "'since' argument must be a string literal");
      return success();
    }

    // Own the string to avoid a dangling StringRef (getValue() returns
    // std::string by value).
    std::string versionStr = strExpr->getValue();
    StringRef version = versionStr;
    // Validate relaxed semver: non-empty, starts with a digit, contains only
    // alphanumeric characters and dots (e.g. "1.0", "1.2.3", "2.0rc1").
    if (version.empty() || !llvm::isDigit(version.front()) ||
        !llvm::all_of(version,
                      [](char c) { return llvm::isAlnum(c) || c == '.'; })) {
      shared.emitError(arg.expr->getLoc(),
                       "'since' argument must be a valid version string "
                       "(e.g. \"1.0\", \"1.2.3\", \"2.0rc1\")");
      return success();
    }

    return applyStable(StringAttr::get(getContext(), version));
  }

  // Handle bare `@stable` decorator (no arguments).
  auto declRef = dyn_cast<DeclRefNode>(expr);
  if (!declRef || declRef->spelling != "stable")
    return failure(); // Not a @stable decorator, let other handlers try.

  // From here on, we've matched @stable - all paths must return success().
  return applyStable();
}

LogicalResult Decorators::handleDocHidden(ExprNode *expr, ASTDecl &decl) {
  // Only handle bare `@doc_hidden` (no arguments) on declaration types that
  // cannot use the full decorator resolution machinery (IREmitter) without
  // causing recursive scope lookup issues: AliasDeclOp and StructFieldOp.
  // For FnOp, StructDeclOp, etc., @doc_hidden is deferred to body processing.
  auto declRef = dyn_cast<DeclRefNode>(expr);
  if (!declRef || declRef->spelling != "doc_hidden")
    return failure(); // Not our decorator.

  if (auto *aliasDecl = dyn_cast<AliasASTDecl>(&decl)) {
    AliasDeclOp aliasOp = aliasDecl->getOp();
    aliasOp.setHasDocHiddenDecoratorAttr(UnitAttr::get(aliasOp.getContext()));
    return success();
  }
  if (auto *fieldDecl = dyn_cast<StructFieldASTDecl>(&decl)) {
    StructFieldOp fieldOp = fieldDecl->getOp();
    fieldOp.setIsDocHiddenAttr(UnitAttr::get(fieldOp.getContext()));
    return success();
  }
  // For other op types, fall through to body decorator processing.
  return failure();
}

void Decorators::applySignatureDecorators(
    ArrayRef<std::pair<ExprNode *, LexerCursor>> decoratorExprs,
    function_ref<LogicalResult(ExprNode *)> process) {
  // Process decorators in the order they are seen. Collect body decorators to
  // be deferred.
  SmallVector<ExprNode *> bodyDecorators;
  for (auto &[decorator, _] : decoratorExprs) {
    if (succeeded(handleDeprecated(decorator, decl)) ||
        succeeded(handleUnavailable(decorator, decl)) ||
        succeeded(handleStable(decorator, decl)) ||
        succeeded(handleDocHidden(decorator, decl)) ||
        succeeded(process(decorator)))
      continue;
    bodyDecorators.push_back(decorator);
  }

  if (!bodyDecorators.empty() && signatureOnly) {
    shared.emitError(bodyDecorators.front()->getLoc(),
                     "decorator on this statement is unsupported; remove, "
                     "replace, or correct the decorator")
        << SourceRange(bodyDecorators.front()->getRangeStart(),
                       bodyDecorators.back()->getRangeEnd());
    return;
  }

  // Check for mutual exclusivity between @deprecated, @stable, and
  // @unavailable. At most one of these may appear on a single declaration.
  if (auto stabilityInterface =
          dyn_cast_if_present<StabilityDecoratorInterface>(
              decl.getIfOperation())) {
    // Use the first decorator's location for the error message.
    SMLoc errorLoc = decoratorExprs.empty()
                         ? decl.getLoc()
                         : decoratorExprs.front().first->getLoc();
    if (stabilityInterface.isStable() && stabilityInterface.isDeprecated())
      shared.emitError(errorLoc,
                       "@deprecated and @stable cannot be used together");
    if (stabilityInterface.isUnavailable() && stabilityInterface.isDeprecated())
      shared.emitError(errorLoc,
                       "@unavailable and @deprecated cannot be used together");
    if (stabilityInterface.isUnavailable() && stabilityInterface.isStable())
      shared.emitError(errorLoc,
                       "@unavailable and @stable cannot be used together");
  }

  // Defer the rest of the decorators through the shared state.
  decl.setBodyDecorators(bodyDecorators);
}

//===----------------------------------------------------------------------===//
// Struct decorators
//
// `@__annotation(value, ...)` attaches comptime values to a struct or one of
// its fields. The values are evaluated here and stored, each paired with its
// type as a `#kgen.annotation`, in the decl's `annotations` attribute;
// `#kgen.get_annotation_value` reads one back by index, which the reflection
// library wraps as `reflect[T].annotation[index]`.
//===----------------------------------------------------------------------===//

namespace {
struct StructDecorators : public SharedStateUser {
  explicit StructDecorators(StructASTDecl &structDecl)
      : SharedStateUser(structDecl.getShared()), structOp(structDecl.getOp()),
        structDecl(structDecl) {}

  /// Return true if `decorator` is `@__annotation`, in either the bare or the
  /// called form. A declaration with nowhere to store annotations uses this to
  /// diagnose the decorator itself, rather than letting it reach the emitter
  /// as an unknown name.
  static bool isAnnotationDecorator(ExprNode *decorator);

  LogicalResult processBodyDecorator(ExprNode *decorator);

  /// Attach an `@__annotation` decorator's values to `fieldOp`, returning
  /// failure if `decorator` is some other decorator. A field's operands may
  /// name the struct's parameters, so they are emitted in the struct's scope.
  LogicalResult processFieldDecorator(ExprNode *decorator,
                                      StructFieldOp fieldOp);

private:
  void processFieldwiseInitDecorator(SMLoc loc, bool isImplicit);

  /// Process the @__transparent_wrapper body decorator on structs.
  void processTransparentWrapperDecorator(SMLoc decoratorLoc);

  /// Match `@__annotation(...)`, returning the call node, or null if
  /// `decorator` is some other decorator. The bare `@__annotation` form is
  /// diagnosed here.
  const CallNode *matchAnnotationDecorator(ExprNode *decorator);

  /// Evaluate the operands of an `@__annotation(...)` decorator in the
  /// struct's scope and prepend them to `op`'s annotations. Decorators reach
  /// us innermost-first, so prepending restores source order.
  template <typename OpTy>
  void applyAnnotationDecorator(const CallNode *callNode, OpTy op);

  StructDeclOp structOp;
  StructASTDecl &structDecl;
  bool hasFieldwiseInit = false;
};
} // namespace

static constexpr StringLiteral kAnnotationDecorator = "__annotation";

/// Return true if `decorator` is `@__address_space`, in either the bare or the
/// called form. It only applies to a `var` statement in a function body, which
/// the statement parser handles, so declarations diagnose it themselves rather
/// than letting it reach the emitter as an unknown name.
static bool isAddressSpaceDecorator(ExprNode *decorator) {
  const ExprNode *callee = decorator;
  if (auto callNode = dyn_cast<CallNode>(decorator))
    callee = callNode->callee;
  auto declRef = dyn_cast<DeclRefNode>(callee);
  return declRef && declRef->spelling == "__address_space";
}

bool StructDecorators::isAnnotationDecorator(ExprNode *decorator) {
  const ExprNode *callee = decorator;
  if (auto callNode = dyn_cast<CallNode>(decorator))
    callee = callNode->callee;
  auto declRef = dyn_cast<DeclRefNode>(callee);
  return declRef && declRef->spelling == kAnnotationDecorator;
}

const CallNode *
StructDecorators::matchAnnotationDecorator(ExprNode *decorator) {
  if (!isAnnotationDecorator(decorator))
    return nullptr;

  auto callNode = dyn_cast<CallNode>(decorator);
  if (!callNode) {
    emitError(decorator->getLoc(), "@__annotation requires at least one value")
        << decorator->getRange();
    return nullptr;
  }
  return callNode;
}

template <typename OpTy>
void StructDecorators::applyAnnotationDecorator(const CallNode *callNode,
                                                OpTy op) {
  if (callNode->operands.empty()) {
    emitError(callNode->getLoc(), "@__annotation requires at least one value")
        << callNode->getRange();
    return;
  }

  IREmitter emitter(structDecl, EC_Decorator);
  SmallVector<Attribute> annotations;
  for (const Operand &operand : callNode->operands) {
    if (!operand.isPositional()) {
      // `*args` and `**kwargs` are not keyword arguments, and expanding one
      // would mean splicing a comptime variadic into the annotation list.
      emitError(operand.expr->getLoc(),
                operand.isKeyword()
                    ? "@__annotation does not accept keyword arguments"
                    : "@__annotation does not accept unpacked arguments")
          << operand.expr->getRange();
      return;
    }
    PValue value = emitter.emitExprPValue(operand.expr, EC_Decorator);
    if (!value)
      return; // Error already emitted.

    // Store the materialized form.
    if (ASTType target = value.getType().getNonmaterializableTarget(shared)) {
      value = emitter.emitExprPValue(operand.expr, EC_Decorator, target);
      if (!value)
        return; // Error already emitted.
    }

    TypedAttr annotationValue = getCanonicalAttr(value.get());
    TraitType anyTypeTrait = emitter.shared.lookupBuiltinTraitType(
        "AnyType", operand.expr->getLoc());
    // Upcast to AnyType, this is shared metatype for all annotation attr.
    FailureOr<PValue> annotationType = emitter.emitTypeValueUpCastToTrait(
        {PValue(annotationValue.getType()), operand.expr}, anyTypeTrait);
    if (failed(annotationType)) {
      emitError(operand.expr->getLoc(),
                "@__annotation value must be a value, not a type")
          << operand.expr->getRange();
      return;
    }
    annotations.push_back(
        AnnotationAttr::get(annotationValue, *annotationType));
  }

  llvm::append_range(annotations, op.getAnnotations());
  op.setAnnotationsAttr(ArrayAttr::get(op.getContext(), annotations));
}

LogicalResult StructDecorators::processFieldDecorator(ExprNode *decorator,
                                                      StructFieldOp fieldOp) {
  if (!isAnnotationDecorator(decorator))
    return failure();
  if (const CallNode *annotation = matchAnnotationDecorator(decorator))
    applyAnnotationDecorator(annotation, fieldOp);
  return success();
}

// Helper function to extract symbol name from a TypedAttr
static std::optional<StringRef> extractDecoratorName(TypedAttr attr) {
  // Helper lambda to extract name from a symbol reference
  auto extractFromSymbolRef = [](SymbolRefAttr ref) -> StringRef {
    StringRef name = ref.getLeafReference().getValue();
    return name.substr(0, name.find_first_of("(["));
  };

  if (auto cst = FuncSymbolGenerator::dynCast(attr))
    return extractFromSymbolRef(cst.getSymbol());
  if (auto fnLiteral = dyn_cast<FnLiteralTypeGeneratorType>(attr.getType()))
    return extractFromSymbolRef(
        fnLiteral.getBody().getTargetLiteral().getSymbol());

  if (auto call = dyn_cast<ParamOperatorAttr>(attr)) {
    // Only process if it's an Apply operator with at least one operand
    if (call.getOpcode() != POC::Apply || call.getOperands().empty())
      return std::nullopt;

    if (auto firstOp = FuncSymbolGenerator::dynCast(call.getOperands().front()))
      return extractFromSymbolRef(firstOp.getSymbol());
  }

  return std::nullopt;
}

LogicalResult Decorators::validateCompilerDecorator(TypedAttr attr) {
  constexpr StringRef plainDre[] = {
      "doc_hidden",
      "lldb_formatter_wrapping_type",

      KGEN::kFnRegisterInternal,
      KGEN::kFnRegisterShapeFunction,
      "enforce_io_param",

      KGEN::kFnRegister,
      "elementwise",
      "mutable",
  };

  auto symbolName = extractDecoratorName(attr);
  if (!symbolName)
    return failure();

  if (auto call = dyn_cast<ParamOperatorAttr>(attr)) {
    return success(call.getOpcode() == POC::Apply &&
                   llvm::is_contained(plainDre, *symbolName) &&
                   call.getOperands().size() <= 6);
  }

  return success(llvm::is_contained(plainDre, *symbolName));
}

void Decorators::applyBodyDecorators() {
  applyBodyDecorators([&](ExprNode *decorator) -> LogicalResult {
    // Only structs and struct fields have somewhere to store annotations, and
    // they handle the decorator themselves. Letting it fall through to the
    // expression emitter would report "unknown declaration '__annotation'".
    if (!StructDecorators::isAnnotationDecorator(decorator))
      return failure();
    emitError(decorator->getLoc(),
              "@__annotation is only supported on structs and struct fields")
        << decorator->getRange();
    return success();
  });
}

void Decorators::applyBodyDecorators(
    function_ref<LogicalResult(ExprNode *)> process) {
  // Don't run decorators if the declaration is invalid.
  if (decl.isErroneous())
    return;

  SmallVector<ExprNode *> exprDecorators;
  for (auto decorator : decl.getBodyDecorators()) {
    if (isAddressSpaceDecorator(decorator)) {
      emitError(decorator->getLoc(),
                "@__address_space only applies to a 'var' in a function body")
          << decorator->getRange();
      continue;
    }
    if (failed(process(decorator)))
      exprDecorators.push_back(decorator);
  }

  // Emit the expressions and persist the resulting PValue into the IR.
  // TODO: Emit an attempt to call the decorator value.
  SmallVector<TypedAttr> decoPValues;
  decoPValues.reserve(exprDecorators.size());
  IREmitter emitter(decl, EC_Decorator);
  for (auto *decorator : exprDecorators) {
    if (PValue decoVal = emitter.emitExprPValue(decorator, EC_Decorator)) {
      // DecoVal wants the symbol constant attr.
      if (auto fnLit = dyn_cast<FnLiteralTypeGeneratorType>(decoVal.getType()))
        decoVal = PValue(fnLit.getFuncSymbolAttr());

      if (failed(validateCompilerDecorator(decoVal))) {
        emitError(decorator->getLoc(), "unsupported compiler decorator")
            << decorator->getRange();
      }
      decoPValues.push_back(decoVal);
    }
  }

  cast<ASTDeclInterface>(decl.getIfOperation())
      .setDecoratorsAttr(DecoratorsAttr::get(getContext(), decoPValues));
}

//===----------------------------------------------------------------------===//
// Function Decl implementation
//===----------------------------------------------------------------------===//

static constexpr const StringLiteral kMainSymbolName = "main";

/// Try to set the linkage name on a FnOp. If a different linkage name is
/// already set, emit an error and return true.
static bool trySetLinkageName(SMLoc loc, DefASTDecl &decl,
                              LinkageNameAttr linkageName) {
  auto fnOp = decl.getOp();

  if (auto existing = fnOp.getLinkageNameAttr()) {
    if (existing != linkageName) {
      decl.getShared().emitError(loc)
          << "function has conflicting linkage name from a previous @__name or "
             "@export decorator";
      return true;
    }
    return false; // same value; no conflict
  }
  fnOp.setLinkageNameAttr(linkageName);
  return false;
}

// Remove the whole decorator line, including its trailing newline and the
// indentation of the following line, so the declaration remains well-formed.
static FixIt getFixItToRemoveDecorator(const ExprNode *decorator) {
  const char *start = decorator->getRangeStart().getPointer();
  while (*start != '@')
    --start;
  const char *end = decorator->getRangeEnd().getPointer();
  while (*end != '\n' && *end != '\0')
    ++end;
  if (*end == '\n')
    ++end;
  while (*end == ' ' || *end == '\t')
    ++end;
  return FixIt(SourceRange::getByteLevel(SMLoc::getFromPointer(start),
                                         SMLoc::getFromPointer(end)),
               "");
}
namespace {
struct FnSigDecorators : public SharedStateUser {
  FnSigDecorators(DefASTDecl &decl, ASTDecl &sigDecl, SharedState &shared,
                  StringRef baseName, TypeCheckedFnSignature &tcSignature)
      : SharedStateUser(shared), decl(decl), sigDecl(sigDecl),
        funcOp(decl.getOp()), baseName(baseName), tcSignature(tcSignature) {}

  /// Apply a function signature decorator.
  LogicalResult applyOne(ExprNode *decorator);
  /// Finalize application of all signature decorators.
  void finalize();

  static LogicalResult checkAlwaysInlineBuiltin(FnOp funcBody,
                                                SharedState &shared);

private:
  void applyImplicitDecorator(SMLoc decoratorLoc, const CallNode *callNode);
  void applyExtern(SMLoc decoratorLoc, const CallNode *node);
  void applyExportLike(SMLoc loc, bool isExport, const CallNode *node,
                       IREmitter &emitter);
  void applyAlwaysInline(SMLoc decoratorLoc, const CallNode *node);
  void applyInline(SMLoc decoratorLoc, const CallNode *node);
  void applyUnsafeNestedOriginAccess(NestedOriginAccess access,
                                     ExprNode *decorator,
                                     const CallNode *callNode);

  /// Set the function's inline spec, diagnosing a second inline decorator that
  /// disagrees with the one already applied.
  void trySetInlineLevel(SMLoc loc, StringRef spelling, TypedAttr spec);
  void applyLLVMMetadata(SMLoc decoratorLoc, const CallNode *node);

  void applyArgumentless(StringRef spelling, const CallNode *callNode,
                         function_ref<void()> applyImpl);

  ArrayAttr getLLVMFnAttrArray(ArrayRef<Operand> operands);

  /// Register an LLVM arg metadata in the internal list to avoid churning mlir
  /// attributes as these arg metadata decorators are parsed. Must call finalize
  /// to actually apply metadata onto the function.
  void applyLLVMArgMetadata(SMLoc decoratorLoc, const CallNode *node);

  DefASTDecl &decl;
  ASTDecl &sigDecl;
  FnOp funcOp;
  StringRef baseName;
  TypeCheckedFnSignature &tcSignature;

  /// The working list of FnArgMetadata. Either empty, or initialized to a
  /// list with the same length as the total number of function arguments on
  /// first use.
  SmallVector<Attribute> fnArgAttributes;

  /// The working vector of the LLVMMetadata.
  SmallVector<Attribute> fnAttributes;

  /// The inline decorator already applied, empty until one is.
  StringRef inlineSpelling;
};
} // namespace

/// This function verifies @always_inline("builtin") functions after the body of
/// the function has been parsed.
LogicalResult FnSigDecorators::checkAlwaysInlineBuiltin(FnOp fnOp,
                                                        SharedState &shared) {
  // To see if this is foldable, synthesize a bunch of argument values that we
  // can cram into the function and see if it balks.
  SmallVector<TypedAttr> operands;

  // Figure out the callee.  We synthesize a bound reference to the callee
  // making up nonsense parameter bindings.
  ParameterEvaluator evaluator = shared.getParameterEvaluator();
  SmallVector<TypedAttr> params;
  for (auto paramDecl : fnOp.collectAllParams(/*implOrigins*/ false)) {
    params.push_back(
        UnknownAttr::get(evaluator.getReboundType(paramDecl.getType())));
    evaluator.setDeclBinding(paramDecl, params.back());
  }
  auto paramValueArray = ParamsBindingArrayAttr::get(fnOp.getContext(), params);
  operands.push_back(
      fnOp.getBoundReference(shared.getEvaluationContext(), paramValueArray));

  for (auto arg : fnOp.getBody()->getArguments())
    operands.push_back(
        UnknownAttr::get(evaluator.getReboundType(arg.getType())));

  if (shared.foldInlineBuiltinFunction(operands, fnOp.getLoc(), true))
    return success();
  return failure();
}

LogicalResult FnSigDecorators::applyOne(ExprNode *decorator) {
  const DeclRefNode *declRef = dyn_cast<DeclRefNode>(decorator);
  const CallNode *callNode = nullptr;
  if (!declRef) {
    callNode = dyn_cast<CallNode>(decorator);
    if (callNode)
      declRef = dyn_cast<DeclRefNode>(callNode->callee);

    if (!callNode || !declRef) {
      // Qualified decorator names like
      // @extensibility.register_shape_function(args) have an AttributeRefNode
      // callee. Fall through to applyBodyDecorators (same path as struct
      // decorators) where validateCompilerDecorator handles the whitelist
      // check.
      if (callNode && isa<AttributeRefNode>(callNode->callee))
        return failure();
      emitError(decorator->getLoc(), "invalid expression in decorator");
      decl.setErroneous();
      return failure();
    }
  }

  StringRef spelling = declRef->spelling;
  if (spelling == "export") {
    for (ParamDeclAttr paramDecl : tcSignature.paramList.paramDeclAttrs) {
      // Singleton values like origins are fine. They will be removed by
      // lowerlit before code generation.
      if (ASTType(paramDecl.getType()).isSingleton(shared))
        continue;

      emitError(decorator->getLoc(),
                "@export can not be applied on parametric functions");
      decl.setErroneous();
      return failure();
    }
    IREmitter emitter(sigDecl, EC_Decorator);
    applyExportLike(decorator->getLoc(), /*isExport=*/true, callNode, emitter);
  } else if (spelling == "__name") {
    IREmitter emitter(sigDecl, EC_Decorator);
    applyExportLike(decorator->getLoc(), /*isExport=*/false, callNode, emitter);
  } else if (spelling == "staticmethod") {
    applyArgumentless(spelling, callNode, [&]() {
      if (!decl.tryGetMethodParentDecl()) {
        emitError(declRef->getLoc(),
                  "only methods on structs may be declared static");
      }
    });
    // We set the staticmethod flag even on errors, since the user intention is
    // clear, and this will suppress errors about missing self arguments.
    funcOp.setIsStatic(true);
  } else if (spelling == "always_inline") {
    // Mojo 2.0: remove @always_inline
    applyAlwaysInline(decorator->getLoc(), callNode);
  } else if (spelling == "inline") {
    applyInline(decorator->getLoc(), callNode);
  } else if (spelling == "no_inline") {
    // Mojo 2.0: remove @no_inline
    applyArgumentless(spelling, callNode, [&]() {
      trySetInlineLevel(
          decorator->getLoc(), spelling,
          getInlineLevelAttr(funcOp.getContext(), InlineLevel::Never));
    });
  } else if (spelling == "__parameter" || spelling == "parameter") {
    emitError(declRef->getLoc(), "'@")
        << spelling
        << "' closures are no longer supported; remove the decorator and "
           "declare the captures in a capture list like '{var}' or '{mut x}'";
  } else if (spelling == "__unsafe_nested_origins_read_only") {
    applyUnsafeNestedOriginAccess(NestedOriginAccess::UncheckedReadOnly,
                                  decorator, callNode);
  } else if (spelling == "__unsafe_nested_origins_read_none") {
    applyUnsafeNestedOriginAccess(NestedOriginAccess::UncheckedReadNone,
                                  decorator, callNode);
  } else if (spelling == "__allow_legacy_custom_self_type") {
    applyArgumentless(spelling, callNode,
                      [&]() { tcSignature.allowCustomSelfType = true; });
  } else if (spelling == "__allow_legacy_any_origin_fields") {
    applyArgumentless(spelling, callNode,
                      [&]() { decl.setAllowLegacyAnyOriginCaptures(); });
  } else if (spelling == "implicit") {
    applyImplicitDecorator(decorator->getLoc(), callNode);
  } else if (spelling == "extern") {
    applyExtern(decorator->getLoc(), callNode);
  } else if (spelling == "__move_capture" || spelling == "__copy_capture") {
    emitError(declRef->getLoc(), "'@")
        << spelling
        << "' is no longer supported; list the captures in a capture list "
           "like '{var x}' instead";
  } else if (spelling == "__llvm_metadata") {
    applyLLVMMetadata(decorator->getLoc(), callNode);
  } else if (spelling == "__llvm_arg_metadata") {
    applyLLVMArgMetadata(decorator->getLoc(), callNode);
  } else {
    return failure();
  }

  return success();
}

void FnSigDecorators::applyImplicitDecorator(SMLoc decoratorLoc,
                                             const CallNode *callNode) {
  size_t numOperands = callNode ? callNode->operands.size() : 0;
  if (numOperands > 1) {
    emitError(callNode->getLoc())
        << "'@implicit' decorator takes 0 or 1 arguments, found "
        << numOperands;
    return;
  }

  ImplicitConversionKind conversionKind = ImplicitConversionKind::Implicit;
  if (numOperands == 1) {
    const Operand &operand = callNode->operands[0];

    auto *boolExpr = dyn_cast<BoolLiteralNode>(operand.expr);
    if (!boolExpr || !operand.isKeyword() || operand.name != "deprecated") {
      emitError(callNode->getLoc())
          << "'@implicit' may only have a keyword argument 'deprecated' with "
             "literal boolean value";
      return;
    }
    if (boolExpr->value)
      conversionKind = ImplicitConversionKind::Deprecated;
  }

  if (tcSignature.fnInfo.kind == SpecialFunctionKind::kCopyCtor ||
      tcSignature.fnInfo.kind == SpecialFunctionKind::kMoveCtor) {
    emitError(decoratorLoc)
        << "'@implicit' cannot be applied to copy or move initializers";
    return;
  }
  if (tcSignature.fnInfo.kind != SpecialFunctionKind::kInit) {
    emitError(decoratorLoc)
        << "'@implicit' may only be applied to '__init__' methods";
    return;
  }

  ArrayRef<ParsedArgument> args = tcSignature.argList.parsedArgs;

  // Drop any error and result slots, default arguments and variadics.
  // Things like `__init__(out x, x: T, y : T = 42).
  // Allow `__init__(out x, x: Int = 4)` which has a default.
  while (1) {
    if (args.empty())
      break;

    auto &lastArg = args.back();
    if (lastArg.convention == ParsedArgument::kConventionByRefResult) {
      args = args.drop_back();
      continue;
    }

    // Drop defaults and varargs so long as they aren't the last argument.
    if (args.size() > 1 && (lastArg.initExpr || // arg has a default.
                                                // vararg lists can be empty
                            lastArg.variadicKind != VariadicKind::None))
      args = args.drop_back();
    else
      break;
  }

  // We must have a positional argument to take the new value.
  if (args.size() != 1 ||
      (args[0].kwArgHandling != KWArgHandling::kPositionalOnly &&
       args[0].kwArgHandling != KWArgHandling::kPositionalOrKeyword)) {
    emitError(decl.getLoc()) << "'@implicit' initializers must accept a single "
                                "positional argument value";
    return;
  }
  funcOp.setImplicitConversion(conversionKind);
}

void FnSigDecorators::applyExtern(SMLoc decoratorLoc,
                                  const CallNode *callNode) {
  size_t numOperands = callNode ? callNode->operands.size() : 0;
  if (numOperands != 1) {
    emitError(decoratorLoc, "'@extern' requires 1 argument");
    return;
  }

  Operand operand = callNode->operands[0];
  auto strNode = dyn_cast<StringLiteralNode>(operand.expr);
  if (!strNode || !operand.isPositional()) {
    emitError(operand.getLoc(), "'@extern' requires a string literal argument");
    return;
  }

  if (!funcOp.getInputParams().empty()) {
    // TODO: Can this even happen?
    emitError(callNode->getLoc(),
              "'@extern' cannot be applied to a function with parameters");
    return;
  }

  std::string libName = strNode->getValue();
  auto ctx = funcOp->getContext();
  funcOp.setLinkageNameAttr(LinkageNameAttr::get(ctx, libName));

  if (isa_and_nonnull<TypeASTDecl>(decl.getParentDecl())) {
    emitError(callNode->getLoc(), "'@extern' cannot be applied to a method");
    return;
  }

  if (!tcSignature.argList.hasExplicitABI) {
    emitError(decoratorLoc,
              "'@extern' requires an explicit 'abi()' effect on the function");
  }

  funcOp.setExternal(true);
}

/// Apply `@export("linkageName")` or `@__name("linkageName")` to a declaration,
/// optionally mark it external, and register it with the shared state to ensure
/// no duplicate linkage names.
void FnSigDecorators::applyExportLike(SMLoc loc, bool isExport,
                                      const CallNode *node,
                                      IREmitter &emitter) {
  ArrayRef<Operand> operands;
  if (node)
    operands = node->operands;
  StringRef spelling = isExport ? "@export" : "@__name";
  if (!isExport && operands.empty()) {
    emitError(loc, spelling) << " must have at least 1 argument";
    return;
  }
  if (operands.size() > 2) {
    emitError(loc, spelling) << " requires at most 2 arguments";
    return;
  }
  SMLoc nodeLoc = node ? node->getLoc() : loc;

  // TODO: Consider extracting the operand-parsing loop below into a helper
  // (e.g. parseDecoratorArgs) that returns a struct {TypedAttr rawName,
  // std::optional<std::string> exportABI, TriBool mangle}, to
  // separate argument parsing from the semantic actions that follow.
  TypedAttr linkageName;
  std::optional<std::string> exportABI;
  for (const Operand &operand : operands) {
    auto strNode = dyn_cast<StringLiteralNode>(operand.expr);
    if (strNode && operand.isKeyword() && operand.name == "ABI") {
      exportABI = strNode->getValue();
      if (*exportABI != "C") {
        emitError(operand.getLoc(),
                  "only \"C\" ABI is supported at the moment");
        return;
      }
      shared.emitWarning(operand.getLoc())
          << "ABI=\"C\" is deprecated; use abi(\"C\") instead";
    } else if (strNode && operand.isPositional()) {
      if (linkageName) {
        emitError(nodeLoc, spelling) << " must have at most 1 name argument";
        return;
      }
      linkageName = StringAttr::get(strNode->getValue(),
                                    KGEN::StringType::get(decl.getContext()));
    } else if (operand.isPositional() && !isExport) { // Not @export for now
      auto paramEmitter = emitter.getParamEmitter(EC_Decorator);
      CValue linkageNameVal =
          paramEmitter.emitExprCValue(operand.expr, EC_Decorator);
      if (!linkageNameVal) {
        emitError(nodeLoc, spelling)
            << " requires a string specifying the linkage name of the symbol";
        return;
      }

      linkageName = paramEmitter.emitStringExprAsDataToStr(
          linkageNameVal, operand.expr, nodeLoc, EC_Decorator);
      if (!linkageName) {
        emitError(nodeLoc) << "failure to create linkage name";
        return;
      }
    } else {
      emitError(nodeLoc, spelling)
          << " requires a string specifying the name of the exported symbol";
      return;
    }
  }

  LinkageNameAttr wrappedName;
  if (linkageName)
    wrappedName = KGEN::LinkageNameAttr::get(linkageName, /*mangle=*/!isExport);

  // Handle the unique case of main. We implicitly export main, so this is
  // simply checking that the user didn't try to export it as something else.
  std::optional<StringRef> simpleLinkageName = baseName;
  if (wrappedName)
    if (auto strAttr = dyn_cast<StringAttr>(wrappedName.getName()))
      simpleLinkageName = strAttr.getValue();

  if (simpleLinkageName == kMainSymbolName) {
    if (baseName != kMainSymbolName)
      emitError(loc, "only 'main' can be exported as 'main'");
    if (!isa<DefASTDecl>(decl))
      emitError(loc, "exported 'main' must be a function");
    return;
  }
  if (baseName == kMainSymbolName) {
    emitError(loc, "'main' can only be exported as 'main'");
    return;
  }

  if (wrappedName) {
    if (trySetLinkageName(loc, decl, wrappedName))
      return;
  }
  if (!isExport)
    return;

  funcOp.setExported();

  if (exportABI.has_value()) {
    tcSignature.argList.effects.setCABI(true);

    // Validate the linkage name is a valid C identifier. We don't permit
    // non-literal identifiers for these functions.
    if (wrappedName && !simpleLinkageName) {
      emitError(loc) << " \"C\" ABI functions must have literal identifiers";
      return;
    }

    if (!isCIdentifier(*simpleLinkageName)) {
      emitError(loc, *simpleLinkageName) << " is not a valid C identifier";
      return;
    }

    if (tcSignature.argList.effects.isThrows()) {
      emitError(loc) << "'abi(\"C\")' function may not be marked 'raises'; "
                        "remove 'raises' or use 'abi(\"Mojo\")'";
      return;
    }
  } else if (!tcSignature.argList.hasExplicitABI) {
    emitWarning(loc, spelling)
        << " requires an explicit 'abi()' effect on the function";
  }

  // FIXME: This is an incomplete check as doesn't handle complex
  // non-literal expressions. Should we just defer it all until later?
  if (simpleLinkageName)
    getDeclResolver().registerAndCheckExport(*simpleLinkageName, loc);
}

void FnSigDecorators::trySetInlineLevel(SMLoc loc, StringRef spelling,
                                        TypedAttr spec) {
  if (!inlineSpelling.empty() && spec != funcOp.getInlineLevelAttr()) {
    emitError(loc) << "function has conflicting inline level from a previous '@"
                   << inlineSpelling << "' decorator";
    return;
  }
  inlineSpelling = spelling;
  funcOp.setInlineLevelAttr(spec);
}

// Mojo 2.0: remove @always_inline
void FnSigDecorators::applyAlwaysInline(SMLoc decoratorLoc,
                                        const CallNode *callNode) {
  StringRef spelling = "always_inline";
  size_t numOperands = callNode ? callNode->operands.size() : 0;
  if (numOperands == 0) {
    // `@always_inline` and `@always_inline()` are both allowed.
    trySetInlineLevel(
        decoratorLoc, spelling,
        getInlineLevelAttr(funcOp.getContext(), InlineLevel::Always));
    return;
  }

  if (numOperands > 1) {
    emitError(callNode->getLoc())
        << "'@always_inline' decorator takes 0 or 1 arguments, found "
        << numOperands;
    return;
  }

  const Operand &operand = callNode->operands[0];
  if (operand.isPositionalStringLiteral("nodebug")) {
    trySetInlineLevel(
        decoratorLoc, spelling,
        getInlineLevelAttr(funcOp.getContext(), InlineLevel::AlwaysNoDebug));
  } else if (operand.isPositionalStringLiteral("builtin")) {
    trySetInlineLevel(
        decoratorLoc, spelling,
        getInlineLevelAttr(funcOp.getContext(), InlineLevel::AlwaysBuiltin));
  } else {
    emitError(callNode->getLoc())
        << "'@always_inline' operand must be \"nodebug\" or \"builtin\"";
  }
}

/// The level `@inline` takes from `spec`: an error if `spec` folded to a value
/// the decorator does not accept, or nullopt while it still depends on a
/// parameter.
static ErrorOr<std::optional<InlineLevel>>
inlineDecoratorLevel(TypedAttr spec) {
  std::optional<int64_t> value = inlineLevelValueOf(spec);
  if (!value)
    return std::optional<InlineLevel>();
  // AlwaysBuiltin is excluded: it also needs the foldability checks
  // `@always_inline("builtin")` performs.
  if (std::optional<InlineLevel> level = inlineLevelOf(spec);
      level && *level != InlineLevel::AlwaysBuiltin)
    return level;
  return Error("'@inline' argument " + llvm::Twine(*value) +
               " is not an InlineLevel; use '.always', '.nodebug', '.never' or "
               "'.automatic'");
}

void FnSigDecorators::applyInline(SMLoc decoratorLoc,
                                  const CallNode *callNode) {
  size_t numOperands = callNode ? callNode->operands.size() : 0;
  if (numOperands != 1) {
    emitError(callNode ? callNode->getLoc() : decoratorLoc)
        << "'@inline' decorator takes exactly 1 argument, found "
        << numOperands;
    return;
  }

  const Operand &operand = callNode->operands[0];
  if (!operand.isPositional()) {
    emitError(operand.getLoc()) << "'@inline' argument must be positional";
    return;
  }

  // Strings were the old spelling; say so instead of failing in emitIndex.
  if (isa<StringLiteralNode>(operand.expr)) {
    emitError(operand.getLoc())
        << "'@inline' argument must be an InlineLevel, not a string; use "
           "'.always', '.nodebug', '.never' or '.automatic'";
    return;
  }

  // `InlineLevel` conforms to `Equatable`, whose own members carry this
  // decorator, so evaluating the argument as a value can need the decorator
  // being resolved. Map the shorthand by name to stay out of that cycle;
  // everything else falls through to the type checked path below.
  if (auto *shorthand = dyn_cast<InferredAttributeRefNode>(operand.expr)) {
    std::optional<InlineLevel> level =
        llvm::StringSwitch<std::optional<InlineLevel>>(shorthand->spelling)
            .Case("automatic", InlineLevel::Automatic)
            .Case("always", InlineLevel::Always)
            .Case("nodebug", InlineLevel::AlwaysNoDebug)
            .Case("never", InlineLevel::Never)
            .Default(std::nullopt);
    if (level) {
      trySetInlineLevel(decoratorLoc, "inline",
                        getInlineLevelAttr(funcOp.getContext(), *level));
      return;
    }
  }

  // The contextual type is what lets the argument be written as `.always`,
  // and makes anything else a type error at its own location.
  ASTType levelType =
      shared.lookupBuiltinType("InlineLevel", decl, operand.getLoc());
  if (levelType.isTypeCheckErrorType())
    return;

  IREmitter emitter(sigDecl, EC_Decorator);
  PValue pvalue = emitter.emitExprPValue(operand.expr, EC_Decorator, levelType);
  // `emitExprPValue` has already said why.
  if (!pvalue)
    return;

  // `InlineLevel` holds an `Int`, which is a SIMD scalar, so the level sits
  // two fields deep.
  SMLoc loc = operand.getLoc();
  TypedAttr boxed =
      ASTType::extractStructField(pvalue.get(), "_value", loc, shared);
  if (!boxed)
    return;
  // The first field read leaves a rebind wrapper, which the second one cannot
  // see through.
  TypedAttr level = ASTType::extractStructField(stripIdentityWrappers(boxed),
                                                "_mlir_value", loc, shared);
  if (!level)
    return;

  // Recording a known level as itself keeps two decorators that agree from
  // reading as a conflict.
  ErrorOr<std::optional<InlineLevel>> known = inlineDecoratorLevel(level);
  if (const char *rejection = known.getError()) {
    emitError(operand.getLoc()) << rejection;
    return;
  }
  if (*known) {
    trySetInlineLevel(decoratorLoc, "inline",
                      getInlineLevelAttr(funcOp.getContext(), **known));
    return;
  }
  trySetInlineLevel(decoratorLoc, "inline", level);
}

void FnSigDecorators::applyArgumentless(StringRef spelling,
                                        const CallNode *callNode,
                                        function_ref<void()> applyImpl) {
  if (!callNode)
    return applyImpl();
  emitError(callNode->getLoc()) << "'@" << spelling << "' cannot have arguments"
                                << FixIt::remove(callNode->getRange());
}

/// Record an unsafe nested-origin promise in the signature. The unchecked
/// mode distinguishes a trusted promise from one the body must prove.
void FnSigDecorators::applyUnsafeNestedOriginAccess(NestedOriginAccess access,
                                                    ExprNode *decorator,
                                                    const CallNode *callNode) {
  assert((access == NestedOriginAccess::UncheckedReadOnly ||
          access == NestedOriginAccess::UncheckedReadNone) &&
         "expected an unchecked nested-origin access promise");
  StringRef spelling = access == NestedOriginAccess::UncheckedReadOnly
                           ? "__unsafe_nested_origins_read_only"
                           : "__unsafe_nested_origins_read_none";
  applyArgumentless(spelling, callNode, [&]() {
    if (tcSignature.nestedOriginAccessExpr) {
      shared.emitError(decorator->getLoc(),
                       "nested-origin access mode was already specified");
      return;
    }
    // Keep the stricter promise if both legacy annotations appear. Their
    // unchecked enum values do not encode that ordering.
    if (static_cast<unsigned>(getEffectiveNestedOriginAccess(access)) >
        static_cast<unsigned>(
            getEffectiveNestedOriginAccess(tcSignature.nestedOriginAccess)))
      tcSignature.nestedOriginAccess = access;

    // Traits do not expose a concrete Self layout, so a conforming type may
    // have nested origins even when the trait signature does not show any.
    TypeScopeASTDecl *parent = decl.tryGetMethodParentDecl();
    if (!parent || isa<TraitASTDecl>(parent))
      return;

    // A type parameter can be bound to a type whose trait methods mutate
    // nested origins, even if the parameter's constraint mentions none.
    auto containsGenericType = [](Type type) {
      return getCanonicalType(type)
          .walk([](ParamDeclRefAttr ref) {
            return isa<TraitType, TypeType, NonStructTypeType>(ref.getType())
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          })
          .wasInterrupted();
    };
    bool hasGenericTypeArgument =
        llvm::any_of(tcSignature.argTypes, containsGenericType) ||
        llvm::any_of(tcSignature.paramList.paramDeclAttrs,
                     [&](ParamDeclAttr param) {
                       return containsGenericType(param.getType());
                     });
    if (hasGenericTypeArgument)
      return;

    // `argTypes` retains user-visible argument types without ABI reference
    // wrappers, so this finds origins nested in an argument but not the direct
    // origin of a `ref` argument.
    SmallVector<TypedAttr> origins =
        tcSignature.captureOrigins
            ? shared.cachedOriginFinder.findOriginsIn(
                  tcSignature.argTypes, tcSignature.captureOrigins)
            : shared.cachedOriginFinder.findOriginsIn(tcSignature.argTypes);
    if (!origins.empty())
      return;

    auto diag = emitWarning(decorator->getLoc())
                << (access == NestedOriginAccess::UncheckedReadOnly
                        ? "nested-origins read-only decorator"
                        : "nested-origins no-access decorator")
                << " has no effect because this method has no nested origins; "
                   "remove the decorator";
    diag.addFixIt(getFixItToRemoveDecorator(decorator));
  });
}

/// Return AliasDeclOp that corresponds to the value's name by looking at all
/// aliases within parent scopes up to FileModule. Return nullopt if not found.
/// Emit error if cannot resolve import op or declaration with the value.name is
/// not an alias.
static std::optional<AliasDeclOp> getLLVMMetadataNameAlias(SharedState &shared,
                                                           ASTDecl &funcDecl,
                                                           StringAttr name) {
  ASTDecl *parent = &funcDecl;
  // Analyze all parent scopes of the function in order to find closed
  // declaration with the value.name. Fully resolve that declaration if needed.
  do {
    parent = parent->getParentDecl();
    if (!parent)
      return {};

    ArrayRef<ASTDecl *> nameDecls = parent->lookupInCurrentScope(name);
    // Not interesting scope. Keep looking up for the declaration with
    // value.name.
    if (nameDecls.empty())
      continue;

    auto *importDecl = dyn_cast<ImportASTDecl>(nameDecls.back());
    if (importDecl && importDecl->isUnresolved()) {
      if (failed(shared.getDeclResolver().resolveBody(*nameDecls.back(),
                                                      funcDecl.getLoc()))) {
        shared.emitError(funcDecl.getLoc(), "cannot resolve comptime value '")
            << name << "' used in '@__llvm_metadata'";
        return {};
      }
    }
    if (auto *aliasDecl = dyn_cast<AliasASTDecl>(nameDecls.back()))
      return aliasDecl->getOp();

    shared.emitError(funcDecl.getLoc(), "name '")
        << name << "' cannot be used in '@__llvm_metadata'";
    return {};
  } while (!isa<FileModuleASTDecl>(parent));
  return {};
}

ArrayAttr FnSigDecorators::getLLVMFnAttrArray(ArrayRef<Operand> operands) {
  IREmitter emitter(sigDecl, EC_Decorator);
  SmallVector<Attribute> fnAttrs;
  for (Operand value : operands) {
    StringAttr fnAttrName;
    ExprNode *fnAttrValue;
    // Handle the case of only a metadata name, with no value associated.
    if (value.unpackStyle == ArgUnpackStyle::kPositional) {
      auto declRef = dyn_cast<DeclRefNode>(value.expr);
      if (!declRef) {
        emitError(value.getLoc(), "Expected function attribute name");
        continue;
      }
      fnAttrName = StringAttr::get(getContext(), declRef->spelling);
      fnAttrValue = nullptr;
    } else {
      if (!value.name) {
        emitError(value.getLoc(), "function attribute requires a name");
        continue;
      }
      fnAttrName = value.name;
      fnAttrValue = value.expr;
    }

    // It might be possible that name comes from alias, therefore need to
    // analyze all module's aliases to see if alias's value needs to be used.
    if (std::optional<AliasDeclOp> aliasOp =
            getLLVMMetadataNameAlias(shared, sigDecl, fnAttrName))
      fnAttrs.push_back(*aliasOp->getValue());
    else
      fnAttrs.push_back(fnAttrName);

    if (fnAttrValue) {
      if (PValue attr = emitter.emitExprPValue(value.expr, EC_Decorator))
        fnAttrs.push_back(attr);
    } else {
      // Store unit attr as value.
      fnAttrs.push_back(UnitAttr::get(getContext()));
    }
  }
  return ArrayAttr::get(getContext(), fnAttrs);
}

void FnSigDecorators::applyLLVMMetadata(SMLoc decoratorLoc,
                                        const CallNode *node) {
  size_t numOperands = node ? node->operands.size() : 0;
  if (numOperands == 0) {
    emitError(decoratorLoc, "'@__llvm_metadata' requires operands");
    return;
  }

  ArrayAttr fnAttrs = getLLVMFnAttrArray(node->operands);
  fnAttributes.append(fnAttrs.begin(), fnAttrs.end());
}

void FnSigDecorators::applyLLVMArgMetadata(SMLoc decoratorLoc,
                                           const CallNode *node) {
  size_t numOperands = node ? node->operands.size() : 0;
  if (numOperands == 0) {
    emitError(decoratorLoc, "'@__llvm_arg_metadata' requires operands");
    return;
  }

  Operand targetArg = node->operands[0];
  auto declRef = dyn_cast<DeclRefNode>(targetArg.expr);
  // We expect the first operand to be "positional", i.e. it should just be a
  // standalone name.
  if (targetArg.unpackStyle != ArgUnpackStyle::kPositional || !declRef) {
    emitError(
        targetArg.getLoc(),
        "First argument of '@__llvm_arg_metadata' must be an argument name");
    return;
  }

  // Ignore empty metadata list.
  if (numOperands == 1)
    return;

  // Find argument number corresponding to this arg name.
  int64_t argIdx = -1;
  for (auto [index, arg] : llvm::enumerate(tcSignature.argList.parsedArgs)) {
    if (arg.name.getValue() == declRef->spelling) {
      argIdx = index;
      break;
    }
  }

  if (argIdx < 0) {
    emitError(
        targetArg.getLoc(),
        "Function decorated by '@__llvm_arg_metadata' has no argument named '")
        << declRef->spelling << "'";
    return;
  }

  // First time setting arg metadata, initialize with array of empty attributes.
  if (fnArgAttributes.empty())
    fnArgAttributes.insert(fnArgAttributes.begin(),
                           tcSignature.argList.parsedArgs.size(),
                           ArrayAttr::get(getContext(), {}));

  fnArgAttributes[argIdx] = getLLVMFnAttrArray(node->operands.drop_front());
}

void FnSigDecorators::finalize() {
  if (funcOp.isExternal()) {
    if (inlineLevelOrAutomatic(funcOp.getInlineLevel()) != InlineLevel::Never &&
        inlineLevelOrAutomatic(funcOp.getInlineLevel()) !=
            InlineLevel::Automatic) {
      emitError(funcOp.getLoc(), "extern functions cannot be inlined");
      return;
    }
    funcOp.setInlineLevelAttr(
        getInlineLevelAttr(funcOp.getContext(), InlineLevel::Never));
  }

  // If we've an exported function with no explicit linkage name, set it now.
  if (funcOp.isExported() && !funcOp.getLinkageNameAttr()) {
    trySetLinkageName(decl.getLoc(), decl,
                      LinkageNameAttr::get(decl.getContext(), baseName));
  }

  if (!fnArgAttributes.empty())
    funcOp.setFnArgAttrsAttr(ArrayAttr::get(getContext(), fnArgAttributes));

  if (!fnAttributes.empty()) {
    // NOTE: @llvm_metadata are processed and added in reverse order
    funcOp.setFnAttrsAttr(ArrayAttr::get(getContext(), fnAttributes));
  }
}

std::pair<SmallVector<ParamDeclRefAttr>, FnTypeGeneratorType>
DeclResolver::createSelfContainedSignature(FnTypeGeneratorType original) {
  // Collect the subset of referenced parameters. Use a set vector to keep the
  // order deterministic.
  llvm::SmallSetVector<ParamDeclRefAttr, 4> capturedRefs;
  getCanonicalType(original).walk(
      [&](ParamDeclRefAttr ref) { capturedRefs.insert(ref); });

  SmallVector<ParamDeclRefAttr> captured = capturedRefs.takeVector();
  // Unbind the N capture parameters, creating a FuncType with N new input
  // parameters prepended.
  // TODO: what if we capture a variadic?
  auto unbound = FnTypeGeneratorType::prependParams(
      original, llvm::map_to_vector(captured, [](ParamDeclRefAttr ref) {
        return ParamDeclAttr::get(ref);
      }));
  return {std::move(captured), unbound};
}

static ClosureCopyability copyabilityOf(ArrayRef<Capture> captures,
                                        SharedState &shared, SMLoc loc,
                                        ASTDecl &scope) {
  ClosureCopyability result = ClosureCopyability::ImplicitlyCopyable;
  for (const Capture &capture : captures) {
    switch (capture.getCaptureConvention()) {
    case CaptureConvention::kConventionCopy:
    case CaptureConvention::kConventionTrivialCopy:
    case CaptureConvention::kConventionRef:
    case CaptureConvention::kConventionRead:
    case CaptureConvention::kConventionMut:
      continue;
    default: {
      ASTType type = capture.getValue().getRValueType();
      if (!type.isCopyable(loc, shared, /*isImplicit=*/false, scope))
        return ClosureCopyability::NotCopyable;
      if (result == ClosureCopyability::ImplicitlyCopyable &&
          !type.isCopyable(loc, shared, /*isImplicit=*/true, scope))
        result = ClosureCopyability::Copyable;
    }
    }
  }
  return result;
}

static SmallVector<ParamDeclRefAttr>
collectParamCaptures(FnOp nestedFn,
                     ArrayRef<ParamDeclRefAttr> bodyParamCaptures) {
  auto [capturedRefs, _] = DeclResolver::createSelfContainedSignature(
      nestedFn.getFuncTypeGenerator());
  SmallPtrSet<StringAttr, 8> seen;
  for (ParamDeclRefAttr ref : capturedRefs)
    seen.insert(ref.getName());
  for (ParamDeclRefAttr ref : bodyParamCaptures) {
    if (seen.insert(ref.getName()).second)
      capturedRefs.push_back(ref);
  }
  return capturedRefs;
}

static Location getClosureInstanceLoc(SharedState &shared,
                                      DefASTDecl &nestedFnDecl) {
  Location mlirLoc = shared.translateLocation(nestedFnDecl.getLoc());
  if (shared.diBuilder)
    mlirLoc = shared.diBuilder->createScopedLoc(mlirLoc);
  return mlirLoc;
}

static MLValue
emitClosureInstance(ArrayRef<Capture> captures, DefASTDecl &nestedFnDecl,
                    SharedState &shared,
                    ArrayRef<ParamDeclRefAttr> bodyParamCaptures) {
  FnOp nestedFn = nestedFnDecl.getOp();
  SMLoc loc = nestedFnDecl.getLoc();
  Location mlirLoc = getClosureInstanceLoc(shared, nestedFnDecl);
  assert(nestedFnDecl.getParentDecl() &&
         "closure instance must have a parent function");

  auto *moduleDecl = nestedFnDecl.getNearestDeclOfType<FileModuleASTDecl>();
  SmallVector<ParamDeclRefAttr> capturedRefs =
      collectParamCaptures(nestedFn, bodyParamCaptures);

  ClosureCopyability copyability =
      copyabilityOf(captures, shared, loc, nestedFnDecl);

  ClosureEmitter &emitter = shared.getClosureEmitter();
  Value closureInstance = emitter.emitClosure(
      *moduleDecl, nestedFnDecl, captures, mlirLoc, copyability, capturedRefs);
  if (!closureInstance)
    return {};
  return MLValue(closureInstance);
}

namespace {
/// The values and parameter references a (nested) function captures from its
/// enclosing scopes, as computed from its resolved body.
struct BodyCaptures {
  SmallVector<Capture> values;
  SmallVector<ParamDeclRefAttr> paramRefs;
};
} // namespace

/// Collect what a (nested) function captures from enclosing scopes: `values`
/// are the captured runtime values in scope and `paramRefs` are the parameter
/// references used from above (deduplicated across the sugared/canonical
/// versions of the same type). Before the body is parsed, this covers only the
/// capture list and the parameters its types reference.
static BodyCaptures collectBodyCaptures(SharedState &shared, DefASTDecl &decl,
                                        FnOp funcOp) {
  BodyCaptures result;

  // Find all parameter captures in the function body.
  // TODO: Use the SharedState cache?
  ParameterCollector::Analysis collectorCache;
  ParameterUseDefGraph graph(funcOp.getBodyRegion());
  graph.calculate(collectorCache);

  // Get captured parameters that cross with captured values.
  ParameterCollector collector(collectorCache);
  SmallVector<ParamDeclRefAttr> capturedUses;
  for (auto &[_, capture] : shared.getCaptureRangeInScope(decl)) {
    result.values.push_back(capture);
    bool unusedHasConstExpr = false;
    size_t unusedRequiredSignatureDepth = 0;
    collector.collectUsesFromType(capture.getValue().getType(), capturedUses,
                                  unusedHasConstExpr,
                                  unusedRequiredSignatureDepth);
  }
  for (ParamDeclRefAttr use : capturedUses)
    graph.usesFromAbove.insert(use);

  result.paramRefs = graph.usesFromAbove.takeVector();

  // Because our IR has type sugar, we can capture the same parameter from
  // the sugared and canonical version of the same type.  Remove one of the
  // versions from the captured uses.
  SmallPtrSet<StringAttr, 8> capturedParamNames;
  llvm::erase_if(result.paramRefs, [&](ParamDeclRefAttr use) {
    return !capturedParamNames.insert(use.getName()).second;
  });

  return result;
}

/// Construct the runtime value for a fully-resolved non-legacy nested-`def`
/// closure: promote a stateless closure to a top-level function, or otherwise
/// materialize a storage-struct instance.
static LogicalResult constructClosure(SharedState &shared, DefASTDecl &decl,
                                      FnOp funcOp, ArrayRef<Capture> captures,
                                      ArrayRef<ParamDeclRefAttr> paramCaptures,
                                      const ParsedCaptureList &captureSignature,
                                      FnTypeGeneratorType signature) {
  // abi("C") functions must be bare function pointers with no captured
  // state, even in closure form.
  if (signature.getFnEffects().isCABI() && !captures.empty()) {
    shared.emitError(funcOp.getLoc())
        << "a abi(\"C\") function cannot capture variables";
    return failure();
  }

  // Stateless nested defs (no runtime captures) are still promoted to thin
  // functions so they remain usable as parameter values (e.g.
  // `_reflection_write_to[f=call_write_to]`).
  if (captureSignature.parsedCaptures.empty() &&
      !captureSignature.captureAllByConvention) {
    shared.closureEmitter->promoteClosure(decl, paramCaptures);
    return success();
  }

  MLValue instance = emitClosureInstance(captures, decl, shared, paramCaptures);
  if (!instance)
    return failure();
  shared.declResolver->replaceDecl(decl, instance);
  return success();
}

// TODO(MOCO-5662): Support `{var}` captures and parametric closures.
static bool
capturesAreKnownBeforeBody(const ParsedCaptureList &captureSignature,
                           FnTypeGeneratorType signature) {
  return !captureSignature.parsedCaptures.empty() &&
         !captureSignature.captureAllByConvention &&
         signature.getInputParamTypes().empty() &&
         !signature.getFnEffects().isCABI();
}

/// Create the storage struct of `decl` from its explicit captures, parse the
/// body directly as the struct's `__call__` method, and replace `decl` with
/// the closure instance.
static LogicalResult resolveClosureIntoStorage(SharedState &shared,
                                               DefASTDecl &decl, Lexer &lexer) {
  FnOp funcOp = decl.getOp();
  BodyCaptures knownCaptures = collectBodyCaptures(shared, decl, funcOp);
  SmallVector<ParamDeclRefAttr> paramCaptures =
      collectParamCaptures(funcOp, knownCaptures.paramRefs);
  ClosureCopyability copyability =
      copyabilityOf(knownCaptures.values, shared, decl.getLoc(), decl);

  ClosureEmitter &closureEmitter = shared.getClosureEmitter();
  auto *moduleDecl = decl.getNearestDeclOfType<FileModuleASTDecl>();
  FailureOr<ClosureEmitter::PendingClosure> pending =
      closureEmitter.beginClosure(*moduleDecl, decl, knownCaptures.values,
                                  getClosureInstanceLoc(shared, decl),
                                  copyability, paramCaptures);
  if (failed(pending))
    return failure();

  {
    ParserProfiler::Scope profile(shared.getDeclResolver().getProfiler(), decl,
                                  ParserActivity::Body);
    if (failed(pending->getCallDecl().resolveBodyWithPrologue(
            lexer, [&](IREmitter &emitter) {
              pending->emitCaptureUnpacking(emitter);
            })))
      return failure();
  }
  decl.resolvedness = DeclResolvedness::body;

  Value instance = pending->finish();
  if (!instance)
    return failure();
  shared.declResolver->replaceDecl(decl, MLValue(instance));
  return success();
}

/// Make a copy or cast mutability if needed in the parent scope so that the
/// semantics of the closure body are upheld. For example, consider the
/// following:
///
/// def toy(read byCopy:String, prefix:String):
///   def myclosure(prefix: String) {var byCopy} -> String:
///      byCopy += "v2" // LINE A
///      return prefix
///   takeIt(myclosure, prefix)
///
/// Note the mutation on line A. If we do not make a copy in the parser, the
/// parser will complain that you cannot bind a read only value to the mutable
/// reference argument of __iadd__ because it will map the byCopy value on line
/// A to the byCopy value passed into the function with argument convention read
/// . The parser is wrong about this because the user expressed that he wants to
/// make a mutable copy of the immutable reference and mutate the copy. We
/// fulfill the user's request but not until after checklifetimes, where we emit
/// the copy and replace usages of the original value with that copy. I will
/// introduce an op to avoid the extra copy (MOCO 2291). Until then, we just
/// emit an extra copy/move.
static LogicalResult createCaptureValues(ParserBase &p, ASTDecl &sigDecl,
                                         ParsedCaptureList &captureSignature,
                                         DefASTDecl &decl) {
  FnOp funcOp = decl.getOp();
  IREmitter emitter(*decl.getParentDecl(), OpBuilder(funcOp));
  bool didFail = false;
  for (auto [name, capture, location] : captureSignature.parsedCaptures) {
    if (!ClosureEmitter::addCaptureValue(decl, location, name, capture, emitter,
                                         &sigDecl))
      didFail = true;
  }
  return didFail ? failure() : success();
}

/// Finalizes a fully type-checked function/closure signature onto `funcOp`:
/// writes the params / function-type / generator / mangled-symbol attributes.
/// `signature` refers to its implicit origins by index, and `functionType`
/// refers to them by name through `implicitOriginDecls`.
static void finalizeResolvedFnOp(SharedState &shared, FnOp funcOp,
                                 DefASTDecl &decl,
                                 FnTypeGeneratorType signature,
                                 FunctionType functionType,
                                 ArrayRef<ParamDeclAttr> paramDecls,
                                 ArrayRef<ParamDeclAttr> implicitOriginDecls,
                                 StringAttr resultName, StringAttr baseName) {
  OpBuilder builder = OpBuilder::atBlockEnd(funcOp.getBody());
  NamedAttrList attrs = funcOp->getAttrDictionary();
  assert(signature && "signature must be built");

  /// configure FnOp

  // The implicitOriginDecls don't affect the signature, but they do get
  // prepended onto the paramDecls list.
  ParamDeclArrayAttr paramsArrayAttr;
  if (implicitOriginDecls.empty()) {
    paramsArrayAttr = builder.getAttr<ParamDeclArrayAttr>(paramDecls);
  } else {
    SmallVector<ParamDeclAttr> mergedParams;
    llvm::append_range(mergedParams, paramDecls);
    llvm::append_range(mergedParams, implicitOriginDecls);
    paramsArrayAttr = builder.getAttr<ParamDeclArrayAttr>(mergedParams);
  }

  attrs.set(funcOp.getParamsAttrName(), paramsArrayAttr);
  attrs.set(funcOp.getFunctionTypeAttrName(), TypeAttr::get(functionType));
  attrs.set(funcOp.getFuncTypeGeneratorAttrName(), TypeAttr::get(signature));

  // Computing the full signature is costly and it is requested for every
  // overload evaluation of a call, so keep it on the op.
  FnTypeGeneratorType fullSignature =
      LIT::getFullSignature(funcOp->getParentOp(), signature);
  if (fullSignature != signature)
    attrs.set(funcOp.getResolvedFullSignatureAttrName(),
              TypeAttr::get(fullSignature));

  // Set the symbol to the mangled name and check for redefinition.
  attrs.set(funcOp.getSymNameAttrName(),
            shared.declResolver->getMangledName(baseName, *decl.getParentDecl(),
                                                signature));
  attrs.set(funcOp.getSourceNameAttrName(), baseName);

  // Set the result name binding if specified.
  if (resultName)
    attrs.set(funcOp.getNamedResultAttrName(), resultName);

  // Remove the temporary "sym_namex" attribute set by
  // DeclResolver::createUnresolvedFunction to keep the declaration out of
  // IR symbol lookup until its mangled name is known.
  attrs.erase("sym_namex");

  // Bulk update the attributes.
  funcOp->setAttrs(attrs.getDictionary(funcOp.getContext()));
}

/// Resolve a parsed `lambda` expr into an anonymous closure. The capture list
/// and return type may both be elided. An omitted capture list captures any
/// free variables the body uses by `imm`, so it is thin (no captured state)
/// when the body captures nothing. Without a contextual signature, the lambda
/// takes its tentative signature, which has the type of the body as the
/// omitted return type.
///
/// lambda    ::=  "lambda" [param_signature] ["(" [argument_list] ")"]
///                [effects] [capture_list] ["->" expression] ":" expression
AnyValue DeclResolver::resolveAnonymousClosure(LambdaUValue lambda,
                                               FnTypeGeneratorType ctxSig,
                                               bool requireThin,
                                               IREmitter &emitter) {
  // Check ctxSig is fully resolved if present
  assert(!ctxSig || !ctxSig.hasUnresolvedEntry());
  SMLoc lambdaLoc = lambda.getLoc();
  // The contextual signature may come straight from a user-written type, so
  // the lambda's own signature has not been checked against it yet.
  if (ctxSig) {
    SpecializeInf paramInf(emitter.getDeclScope(), lambda.getBodyExpr(),
                           /*no params to infer*/ {},
                           PogListAttr::get(ctxSig.getContext(), {}), lambdaLoc,
                           /*discardError=*/false);
    ParamMatcher matcher(lambda.getBodyExpr(), paramInf,
                         /*allowImplicitConversions=*/false);
    if (failed(matcher.matchFunctionTypes(lambda.getPartialSignature(), ctxSig,
                                          /*isPartiallyTypedActual=*/true))) {
      auto diag = emitter.emitError(lambdaLoc);
      diag << "cannot implicitly convert lambda expression to "
           << ASTType(ctxSig);
      matcher.failureReason->addExplanation(diag);
      return {};
    }
  }

  if (requireThin && !lambda.mightBeThin()) {
    auto diag = emitter.emitError(lambdaLoc);
    diag << "cannot implicitly convert lambda with captures to a thin function";
    if (ctxSig)
      diag << " " << ASTType(ctxSig);
    return {};
  }

  ArrayRef<LambdaUValue::Capture> captures = lambda.getCaptures();
  std::optional<CaptureConvention> captureAllByConvention =
      lambda.getCaptureAllByConvention();
  ASTDecl &parentScope = emitter.declScope;

  // A null `emitter.builder` is exactly a parameter context. A compile-time
  // lambda value cannot capture runtime vars, whatever type it converts to.
  // (Implicit captures are dealt with after body analysis.)
  bool insideParamContext = !emitter.builder;
  if (insideParamContext && (!captures.empty() || captureAllByConvention)) {
    emitter.emitErrorForDynamicValueInParameter(
        lambdaLoc, "cannot use a capturing lambda");
    return {};
  }
  OpBuilder paramBuilder(shared.getContext());
  if (insideParamContext) {
    // Anchor the synthetic def at the nearest enclosing declaration with an
    // operation. The param-list scope isn't an op, so walk up through it.
    Operation *anchor = nullptr;
    for (ASTDecl *cur = &parentScope; cur; cur = cur->getParentDecl()) {
      if ((anchor = cur->getIfOperation()))
        break;
    }
    if (!anchor) {
      emitter.emitErrorForDynamicValueInParameter(
          lambdaLoc, "cannot use a lambda expression");
      return {};
    }
    paramBuilder.setInsertionPoint(anchor);
  }
  OpBuilder &builder = insideParamContext ? paramBuilder : *emitter.builder;

  Location mlirLoc = shared.translateLocation(lambdaLoc);
  if (!ctxSig) {
    ctxSig = lambda.getTentativeSignature();
    if (!ctxSig) {
      emitter.emitError(lambdaLoc) << "lambda is not fully typed, add missing "
                                      "type annotations on arguments "
                                      "and parameters";
      return {};
    }
  }

  MLIRContext *ctx = builder.getContext();
  StringAttr emptyStr = StringAttr::get(ctx, "");
  // TODO: using this as the source name does not look good on error message.
  StringAttr baseName = StringAttr::get(
      ctx, ("`lambda_" + Twine(anonymousClosureCounter++)).str());
  FnOp funcOp = FnOp::create(builder, mlirLoc, emptyStr, baseName, ctxSig);
  {
    auto endBuilder = OpBuilder::atBlockEnd(funcOp.getBody());
    EndFnOp::create(endBuilder, funcOp.getLoc(), /*unresolved=*/true);
  }

  // The draft decl holds the param and arg decls until the closure decl
  // exists.
  ASTDecl &draftDecl =
      addFullyResolvedDecl(nullptr, StringAttr(), lambdaLoc, &parentScope);

  // Rebuild the name based function type
  SmallVector<ParamDeclAttr> paramDeclAttrs;
  SmallVector<ASTDecl *> paramDecls;
  ParamRefRemapper paramRemapper;
  const ParsedArgument *nextUserParam = lambda.getParams().begin();
  for (auto [idx, type, pog] : llvm::enumerate(
           ctxSig.getInputParamTypes(), ctxSig.getParamListAttrs().getPogs())) {
    assert(!isa<UnresolvedType>(type));
    const ParsedArgument *userParam =
        isHiddenGeneratorParam(pog.getPassingKind(), pog.getName())
            ? nullptr
            : nextUserParam++;
    StringAttr name =
        userParam ? draftDecl.mangleUserDefinedParamName(userParam->name)
                  : pog.getName();
    auto paramDeclAttr = ParamDeclAttr::get(name, paramRemapper.replace(type));
    paramDeclAttrs.push_back(paramDeclAttr);
    paramRemapper.appendParamDecl(paramDeclAttr);
    if (!userParam)
      continue;
    auto &paramDecl =
        addFullyResolvedDecl(PValue(ParamDeclRefAttr::get(paramDeclAttr)),
                             userParam->name, userParam->loc, &draftDecl);
    paramDecl.setArgOrParamNumber(static_cast<ssize_t>(idx),
                                  /*isParameter=*/true);
    paramDecls.push_back(&paramDecl);
  }
  assert(nextUserParam == lambda.getParams().end() &&
         "every user parameter is in the signature");

  SmallVector<ParamDeclAttr> originDecls(ctxSig.getNumImplicitOriginDecls());
  for (Type type : ctxSig.getArguments()) {
    auto refType = dyn_cast<RefType>(type);
    auto originRef = refType
                         ? dyn_cast<ImplicitOriginRefAttr>(refType.getOrigin())
                         : nullptr;
    if (!originRef || originRef.getDepth() != 0)
      continue;
    unsigned originIdx = originRef.getIndex();
    // each implicit origin should be unique
    assert(!originDecls[originIdx]);
    // The name does not matter here as long as they are unique.
    // TODO: kill implicit origin to get rid of the complexity.
    originDecls[originIdx] = ParamDeclAttr::get(
        StringAttr::get(ctx,
                        baseName.getValue() + "#origin#" + Twine(originIdx)),
        originRef.getType());
  }
  // Must find all the implicit decl, each implicit origin is the origin
  // of the reference type of the argument it was made for.
  assert(llvm::all_of(originDecls, [](ParamDeclAttr originDecl) {
    return static_cast<bool>(originDecl);
  }));

  FunctionType namedFunctionType = replaceIndexRefsWithNamedRefs(
      ctxSig.getBody().getValues(), paramDeclAttrs, originDecls);
  SmallVector<ASTDecl *> argDecls;

  const ParsedArgument *outArg =
      lambda.getResultArg().convention == ParsedArgument::kConventionOut
          ? &lambda.getResultArg()
          : nullptr;

  for (auto [idx, parsedArg] : llvm::enumerate(lambda.getArgs())) {
    // Use the name based repo.
    BlockArgument bbArg = funcOp.getBody()->addArgument(
        namedFunctionType.getInput(idx),
        shared.diags.translateLocation(parsedArg.loc));

    assert(ctxSig.getArgConvention(idx) != ArgConvention::Unresolved);
    auto &argDecl = addFullyResolvedDecl(
        getFunctionArgumentValue(bbArg, ctxSig.getArgConvention(idx)),
        parsedArg.name, parsedArg.loc, &draftDecl);
    argDecl.setArgOrParamNumber(static_cast<ssize_t>(idx),
                                /*isParameter=*/false);
    argDecls.push_back(&argDecl);
  }

  // The error and result slots follow the user arguments in the final
  // signature.
  auto numArgs = ctxSig.getArguments().size();
  if (ctxSig.getUserThrownType()) {
    funcOp.getBody()->addArgument(
        namedFunctionType.getInputs()[numArgs - 2],
        emitter.shared.diags.translateLocation(lambdaLoc));
  }
  if (ctxSig.hasMemoryOnlyResult()) {
    SMLoc loc = outArg ? outArg->loc : lambdaLoc;
    auto ret = funcOp.getBody()->addArgument(
        namedFunctionType.getInputs().back(),
        emitter.shared.diags.translateLocation(loc));
    if (outArg) {
      auto &argDecl = addFullyResolvedDecl(
          getFunctionArgumentValue(ret, ctxSig.getArgConvention(numArgs - 1)),
          outArg->name, outArg->loc, &draftDecl);
      argDecl.setArgOrParamNumber(static_cast<ssize_t>(numArgs - 1),
                                  /*isParameter=*/false);
      argDecls.push_back(&argDecl);
    }
  }

  // Now we have everything, create the actual ast decl for the function.
  auto &decl = cast<DefASTDecl>(addFullyResolvedDecl(
      funcOp.getOperation(), StringAttr(), lambdaLoc, &parentScope));
  // Move the param/arg decls from the signature scope into the closure decl so
  // the body resolves them as locals.
  decl.takeDecls(draftDecl);
  decl.setParamDecls(paramDecls);
  decl.setArgDecls(argDecls);
  // Set up captures before type-checking: emit copies/casts for named captures,
  // and record the default-all convention so free variables in the body are
  // captured rather than seen as unknown declarations.
  for (auto [name, capture, location] : captures) {
    IREmitter capEmitter(*decl.getParentDecl(), OpBuilder(funcOp),
                         emitter.getRaiseContext());
    if (!ClosureEmitter::addCaptureValue(decl, location, name, capture,
                                         capEmitter))
      return {};
  }
  if (captureAllByConvention)
    shared.setDefaultCaptureForScope(decl, *captureAllByConvention);
  else if (!lambda.hasExplicitCaptureList() && !requireThin)
    shared.setDefaultCaptureForScope(decl, CaptureConvention::kConventionRead);

  // 5. Write the signature attributes onto the FnOp (shared with
  //    resolveSignature via finalizeResolvedFnOp).
  finalizeResolvedFnOp(shared, funcOp, decl, ctxSig, namedFunctionType,
                       paramDeclAttrs, originDecls,
                       outArg ? outArg->name : nullptr, baseName);
  // NOTE: We don't need to register symbol as a nested function. The function
  // will either be moved or promote to a global function (if thin) when
  // emitting closures.

  shared.setLocationDebugScope(funcOp);
  // 6. Synthesize the `return EXPR` body. Push the closure's debug scope so the
  //    body's ops carry the closure subprogram (not the enclosing function's),
  //    then pop before the closure instance is materialized in the enclosing
  //    scope.
  Block &body = *funcOp.getBody();
  auto endFn = cast<EndFnOp>(body.front());
  {
    DebugInfo::DIBuilder::ScopeGuard diScopeGuard;
    if (shared.diBuilder) {
      diScopeGuard = shared.diBuilder->pushScopeGuard(funcOp.getLocScope());
      endFn->setLoc(shared.translateLocation(lambdaLoc));
    }
    endFn.setUnresolved(false);

    RaiseContext raiseContext(funcOp);
    IREmitter bodyEmitter(decl, OpBuilder(&body.front()), &raiseContext);
    ASTType userResultType = funcOp.getUserResultType();
    ExprDest resultDest(userResultType, EC_ReturnValue);
    if (ctxSig.hasMemoryOnlyResult())
      resultDest =
          ExprDest(MLValue(funcOp.getArguments().back()), EC_ReturnValue);
    const ExprNode *bodyExpr = lambda.getBodyExpr();
    AnyValue resultValue = bodyEmitter.emitExpr(bodyExpr, resultDest);
    if (!resultValue) {
      resultDest.resetForError(bodyEmitter);
      return {};
    }
    Value resultVal;
    if (!ctxSig.hasMemoryOnlyResult()) {
      resultVal = bodyEmitter.emitSRValue(
          {resultValue, bodyExpr}, EC_ReturnValue, funcOp.getMLIRResultType());
      if (!resultVal)
        return {};
    }
    // Scope the return location to the closure subprogram (the scope guard is
    // active here), matching the body ops emitted above.
    Location returnLoc = shared.translateLocation(lambdaLoc);
    if (shared.diBuilder)
      returnLoc = shared.diBuilder->createScopedLoc(returnLoc);
    bodyEmitter.emitNormalReturn(returnLoc, resultVal, /*emitEndFunc=*/false);
  }

  // 7. Collect captures over the resolved body and materialize the closure.
  BodyCaptures bodyCaptures = collectBodyCaptures(shared, decl, funcOp);

  // A captured runtime variable makes a parameter-context lambda dynamic, so
  // reject it.
  if (insideParamContext && !bodyCaptures.values.empty()) {
    // Same diagnostic as the explicit-capture reject above.
    emitter.emitErrorForDynamicValueInParameter(
        lambdaLoc, "cannot use a capturing lambda");
    return {};
  }

  // Fold a thin lambda to the promoted function's literal -- the value a named
  // `def` yields -- so it decays and rebinds like one. The singleton test is
  // the one a reference to a named `def` applies to itself, so the two agree.
  bool promoteToThin =
      requireThin || (bodyCaptures.values.empty() && captures.empty() &&
                      !captureAllByConvention);
  if (insideParamContext ||
      (promoteToThin &&
       llvm::all_of(ctxSig.getInputParamTypes(), [&](Type type) {
         return ASTType(type).isSingleton(shared);
       }))) {
    resolveAllWithin(decl);
    ClosureEmitter::PromotedClosure promoted =
        shared.closureEmitter->promoteClosure(decl, bodyCaptures.paramRefs);
    // Two folds, keyed on whether enclosing parameters were baked in. With
    // parameters (comptime _values_, not runtime captures -- e.g.
    // `comptime add[N: Int] = lambda (x: Int) {} -> Int: x + N`),
    // `promoteClosure` replaces the source binding with a bound func-literal
    // generator when enclosing parameters were baked in.
    if (promoted.valueDecl) {
      return AnyValue(promoted.valueDecl->getIfIRValue());
    }
    // With no parameters baked in, no such value is left, so build the promoted
    // function's own func-literal here -- the value a `def` reference yields.
    return AnyValue(
        PValue(funcOp.getFuncLiteralGenerator(shared.getEvaluationContext())));
  }

  // 8. The caller emits the closure value into the expression destination,
  //    which converts it to the expected closure-trait type at the use site.
  return AnyValue(emitClosureInstance(bodyCaptures.values, decl, shared,
                                      bodyCaptures.paramRefs));
}

/// funcdef   ::=  [decorators] "def" identifier [param_signature]
///                "(" [argument_list] ")" ["->" expression] ":" suite
LogicalResult DefASTDecl::resolveSignature(Lexer &lexer) {
  auto &resolver = shared.getDeclResolver();
  FnOp funcOp = getOp();
  ParserBase p(shared, lexer);
  auto decoratorExprs = p.parseDecorators(*this);
  assert(p.getToken().isAny(Token::kw_def, Token::kw_fn) &&
         "not a function definition?");
  // FIXME(26.5): Remove support for 'fn'.
  if (p.getToken().is(Token::kw_fn)) {
    shared.emitError(p.getToken().getLoc(),
                     "'fn' has been removed; use 'def' instead")
        << FixIt::replaceToken(p.getToken().getLoc(), "def");
  }

  p.consumeToken();

  StringAttr baseName;
  SMLoc identifierLoc;
  if (p.parseIdentifier(baseName, "expected function name", &identifierLoc,
                        /*forbidStartOfLine=*/false,
                        /*allowKeyword=*/true))
    return failure();

  ASTDecl *parentDecl = getParentDecl();
  // The function signature is a self-contained scope where the input and result
  // parameters of the function are visible by all types.  We must use a
  // temporary declaration here (with an empty name) because we don't want
  // references to the function itself to resolve to a fully-resolved decl, but
  // we need a fully-resolved decl for incremental lookups within the scope to
  // work out.
  ASTDecl &sigDecl = resolver.addFullyResolvedDecl(
      funcOp.getOperation(), StringAttr(), getLoc(), parentDecl);

  // If this is a struct method, inherit parameter defined in the struct so that
  // we reject
  //
  // struct S[param: Int]:
  //     def method[param: Int](self): pass
  if (auto *structDecl = dyn_cast<StructASTDecl>(parentDecl)) {
    StructDeclOp structOp = structDecl->getOp();
    for (auto pog : structOp.getSignature().getParamListAttrs().getPogs()) {
      StringRef paramName = pog.getName().getValue();
      ArrayRef<ASTDecl *> paramDecls =
          parentDecl->lookupInCurrentScope(paramName);
      // Must be autoparams, they aren't explicitly declared by the user so
      // can't be looked up by their names, nor should they lead to name
      // conflict.
      if (paramDecls.empty())
        continue;

      // If we found it, it must be a parameter declaration.
      assert(paramDecls.size() == 1 &&
             "expected exactly one parameter declaration");
      auto &paramDecl = cast<IRASTDecl>(*paramDecls.front());
      auto &copiedDecl = resolver.addFullyResolvedDecl(
          paramDecl.getIfIRValue(), StringAttr::get(getContext(), paramName),
          paramDecl.getLoc(), &sigDecl);
      copiedDecl.setArgOrParamNumber(paramDecl.getParamNumber(),
                                     /*isParameter=*/true);
    }
  }

  // Parse declared parameters and add them to the current scope.
  ParsedParamList parsedParamList;

  // Add the parameters to the symbol table, and resolve their types.  We
  // add all of these after generic signature parsing so types used in the
  // signature list resolve to enclosing scopes, and we add them before the
  // value signature list so the types and parameters can resolve to the bound
  // values.
  if (parsedParamList.parseParametersIfPresent(p, ArgListKind::kParamList))
    return failure();

  if (!parsedParamList.params.empty() && baseName == "__call__" &&
      isa<StructASTDecl>(parentDecl)) {

    bool hasOnlyInferredParams =
        llvm::all_of(parsedParamList.params, [](const ParsedArgument &param) {
          // TODO(MOCO-2928): This should ignore whether the parameter is
          //  variadic or not, and check only whether it's inferred or not.
          //  Checking for variadics as well is a proxy for signatures like:
          //    def foo[*Ts: AnyType](...)
          //  which _can't_ make `Ts` infer-only due to MOCO-2928, an overbroad
          //  check that `//` cannot come after any `*` token.
          return param.kwArgHandling == KWArgHandling::kInferred ||
                 param.variadicKind != VariadicKind::None;
        });

    auto getItems = parentDecl->lookupInCurrentScope("__getitem__");
    auto setItems = parentDecl->lookupInCurrentScope("__setitem__");
    auto getAttrs = parentDecl->lookupInCurrentScope("__getattr__");
    if (!hasOnlyInferredParams &&
        (!getItems.empty() || !setItems.empty() || !getAttrs.empty())) {
      auto diag = p.emitWarning(funcOp->getLoc())
                  << "parametric '__call__' method cannot be called directly "
                     "because '"
                  << *parentDecl->getUserNameIfOperation()
                  << "' defines '__getitem__', '__setitem__', or "
                     "'__getattr__'; consider using a different name for this "
                     "method";

      for (const auto &decl : getItems)
        diag.attachNote(decl->getLoc()) << "__getitem__ defined here";

      for (const auto &decl : setItems)
        diag.attachNote(decl->getLoc()) << "__setitem__ defined here";

      for (const auto &decl : getAttrs)
        diag.attachNote(decl->getLoc()) << "__getattr__ defined here";
    }
  }

  ParsedArgumentList fnSignature;
  // Parse the argument list next if present.
  if (fnSignature.parseArgumentListAndEffects(p, ArgListKind::kArgList))
    return failure();

  bool isClosure = funcOp->getParentOfType<FnOp>() != nullptr;
  fnSignature.isParsingClosure = isClosure;

  // Keep the provisional FnOp signature in sync with early effect decisions so
  // signature typechecking for nested defs classifies the current function
  // correctly before the final typed signature is available.
  {
    FnTypeGeneratorType provisionalSig = funcOp.getFuncTypeGenerator();
    funcOp.setFuncTypeGenerator(FnTypeGeneratorType::get(
        provisionalSig.getInputParamTypes(), provisionalSig.getValues(),
        provisionalSig.getArgConventions(), fnSignature.effects,
        provisionalSig.getFnOriginMetadata(),
        provisionalSig.getParamListAttrs(), provisionalSig.getArgListAttrs()));
  }

  // TODO: effects parsing must be moved after captures parsing.
  // Nested closures may have an optional `{...}` capture list.
  ParsedCaptureList captureSignature;
  if (isClosure && captureSignature.parseCaptureList(p))
    return failure();

  // Emit copies/casts for captures. Otherwise the incorrect lifetime rules will
  // be applied to the values in the closure.
  if (isClosure) {
    if (captureSignature.hasExplicitCaptureList &&
        failed(createCaptureValues(p, sigDecl, captureSignature, *this)))
      return failure();
    if (captureSignature.captureAllByConvention.has_value()) {
      shared.setDefaultCaptureForScope(
          *this, *captureSignature.captureAllByConvention);
    }
  }

  // Parse the result type if present.
  fnSignature.parseResultIfPresent(p);

  // Parse trailing body constraints if present.
  if (failed(parsedParamList.parseTrailingConstraintsIfPresent(
          p, getIndentation())))
    return failure();

  if (fnSignature.parseAccessesIfPresent(p))
    return failure();

  // Reject where clauses on trait methods. Users almost certainly expect
  // availability semantics (method absent when constraint fails), but `where`
  // gives callability (method exists, constraint checked at call site). To be
  // useful, the struct would also need a conditional conformance implying the
  // method's constraint, but nothing useful can be expressed in such a
  // constraint today.
  // See: https://www.notion.so/modularai/Conditional-Method-Availability for a
  // discussion on conditional availability vs. callability.
  if (!parsedParamList.bodyConstraints.empty() &&
      isa_and_nonnull<TraitASTDecl>(getParentDecl())) {
    shared.emitError(funcOp.getLoc())
        << "'where' clauses on trait methods are not supported";
    return failure();
  }

  std::optional<TypeCheckedParamList> paramListOrError =
      TypeCheckedParamList::create(parsedParamList, sigDecl);
  if (!paramListOrError.has_value())
    return failure();
  TypeCheckedParamList &paramList = *paramListOrError;

  // Emit the argument and result types.
  TypeCheckedFnSignature tcSignature(paramList, fnSignature,
                                     /*captureOrigins=*/nullptr, this,
                                     baseName);

  // If any of the arguments had an error or if the result type is a type check
  // error, then we won't allow forming a reference to this function.
  if (sugarIsa<TypeCheckErrorType>(tcSignature.resultType.mlirType) ||
      llvm::any_of(fnSignature.parsedArgs,
                   [](ParsedArgument &arg) { return arg.isErroneous; }))
    setErroneous();

  StructASTDecl *structDecl =
      getStructOrTargetStruct(*getParentDecl(), resolver);

  // Now that we have figured out the lexical structure, allow decorators to
  // take a crack at the signature.
  FnSigDecorators fnDecorators(*this, sigDecl, shared, baseName, tcSignature);
  Decorators(*this).applySignatureDecorators(
      decoratorExprs,
      [&](ExprNode *decorator) { return fnDecorators.applyOne(decorator); });
  fnDecorators.finalize();

  // Propagate errors and the parsed decls in the signature.
  takeDecls(sigDecl);
  setParamDecls(paramList.paramASTDecls);
  setArgDecls(tcSignature.argASTDecls);

  // Now that all the structural properties are determined, perform any
  // name-binding specific checks over the declaration.  This happens after
  // decorator processing because that is how defs work in Python.  This also
  // fills in any implicitly declared types.
  tcSignature.verifyFunctionNameBinding(*this, baseName);

  // Now that we've processed the signature, bail if we had a missing colon.
  if (p.parseToken(Token::colon, "expected ':' in function definition"))
    return failure();

  // Finally now that the full signature has been resolved, build our IR.
  // Handle argument effects, build the ASTDecls for the arguments, and write
  // the finalized signature attributes onto the FnOp (shared with the lambda
  // desugaring via finalizeResolvedFnOp).
  // The FunctionType keeps the named implicit origins; the signature refers to
  // them by index.
  FnTypeGeneratorType signature = tcSignature.getFnTypeGeneratorType();
  if (!signature)
    return failure();
  signature = signature.replaceImplicitOriginsWithIndexes(
      tcSignature.implicitOriginDecls);
  finalizeResolvedFnOp(shared, funcOp, *this, signature,
                       tcSignature.getFunctionType(), paramList.paramDeclAttrs,
                       tcSignature.implicitOriginDecls,
                       fnSignature.resultArg.name, baseName);

  // Check for API author error: stable function should return stable types.
  checkStableFunctionReturnType(*this, ASTType(signature.getUserResultType()),
                                shared);

  // Set the symbol and notice if we are redeclaring something.
  if (Operation *existing = resolver.finalizeFuncSignature(funcOp, *this)) {
    const char *errorMessage = nullptr;
    auto existingFunc = cast<FnOp>(existing);

    // We need to compare the (name erased) user result types, since memory-only
    // types may result in `!kgen.none` in the mlir signature result.
    auto resTy = ASTType(signature.getUserResultType());

    // Loop through the args and check if any are keyword-only while overloading
    // the name of the argument.
    bool overloadedKeywordArgName = false;
    auto existingArgs =
        existingFunc.getFuncTypeGenerator().getArgListAttrs().getPogs();
    for (auto [arg, existingArg] :
         llvm::zip(tcSignature.argList.parsedArgs, existingArgs)) {
      if ((arg.kwArgHandling == KWArgHandling::kKeywordOnly ||
           existingArg.getPassingKind() == PassingKind::KwOnly) &&
          arg.name != existingArg.getName()) {
        overloadedKeywordArgName = true;
        break;
      }
    }

    if (!overloadedKeywordArgName) {
      auto existingResTy =
          ASTType(existingFunc.getFuncTypeGenerator().getUserResultType());
      if (!resTy.isEqualCanon(existingResTy))
        errorMessage = ", cannot overload on return type";
      else if (!llvm::equal(
                   existingFunc.getFuncTypeGenerator().getArgConventions(),
                   signature.getArgConventions()))
        errorMessage = ", cannot overload on argument conventions";
      else
        errorMessage = " with identical signature";
    }

    // On redefinition this is an overload of the same name.
    if (errorMessage) {
      auto diag = p.emitError(funcOp.getLoc(), "redefinition of function ")
                  << baseName << errorMessage;
      diag.attachNote(existing->getLoc()) << "previous definition here";
      setErroneous();
    }
  }

  // If have a main function, def main(), export it automatically.
  if (!structDecl && baseName == kMainSymbolName)
    resolver.exportMain(*this);

  // Generate a debug subprogram for this function.
  shared.setLocationDebugScope(funcOp);
  for (auto [parsedArg, bbArg] :
       llvm::zip(fnSignature.parsedArgs, funcOp.getBody()->getArguments()))
    bbArg.setLoc(shared.diags.translateLocation(parsedArg.loc));

  auto notify = llvm::scope_exit(
      [&] { shared.notifyListenerOnFunctionDecl(*this, identifierLoc); });

  // Upon fully resolving a nonparametric closure, immediately materialize it as
  // a runtime value. It cannot be used as a parameter.
  if (!funcOp->getParentOfType<FnOp>())
    return success();

  if (shared.shouldEmitClosureStruct() &&
      capturesAreKnownBeforeBody(captureSignature, signature))
    return resolveClosureIntoStorage(shared, *this, lexer);

  // Fully resolve the body so we can swap the IR value of the decl. Later on,
  // we will need this to determine the capture signature.
  {
    ParserProfiler::Scope profile(resolver.getProfiler(), *this,
                                  ParserActivity::Body);
    if (failed(resolveBody(lexer)))
      return failure();
  }

  // Collect the captured values and parameter references from the resolved
  // body.
  BodyCaptures bodyCaptures = collectBodyCaptures(shared, *this, funcOp);
  SmallVector<Capture> &captures = bodyCaptures.values;
  SmallVector<ParamDeclRefAttr> &paramCaptures = bodyCaptures.paramRefs;

  return constructClosure(shared, *this, funcOp, captures, paramCaptures,
                          captureSignature, signature);
}

LogicalResult DefASTDecl::resolveSyntheticBody() {
  FnOp fn = getOp();
  if (!fn.isSynthetic())
    return success();

  // TODO: Sink this to when the body is actually resolved.
  resolvedness = DeclResolvedness::body;

  StructEmitter gen(cast<StructASTDecl>(*getParentDecl()));

  if (fn.getInheritedFrom())
    return gen.populateDefaultedTraitFunction(*this);

  switch (fn.getSpecialFunctionKind()) {
  case SpecialFunctionKind::kInit:
    // Handle the __init__ generated by @fieldwise_init.
    return gen.populateFieldwiseInit(*this);
  case SpecialFunctionKind::kMoveCtor:
    (void)gen.populateMoveCopy(*this, /*isMove*/ true);
    return success();
  case SpecialFunctionKind::kCopyCtor:
    (void)gen.populateMoveCopy(*this, /*isMove*/ false);
    return success();
  case SpecialFunctionKind::kNormal:
    if (gen.structDeclOp.isUnion())
      return gen.populateEnumCaseConstructor(*this);
    [[fallthrough]];
  default:
    llvm_unreachable("unknown synthetic function to synthesize");
  }
}

LogicalResult DefASTDecl::resolveBody(Lexer &lexer) {
  return resolveBodyWithPrologue(lexer, /*emitPrologue=*/{});
}

LogicalResult DefASTDecl::resolveBodyWithPrologue(
    Lexer &lexer, llvm::function_ref<void(IREmitter &)> emitPrologue) {
  auto &resolver = shared.getDeclResolver();
  FnOp funcOp = getOp();
  // TODO: Sink this to when the body is actually resolved.
  resolvedness = DeclResolvedness::body;

  Block &body = *funcOp.getBody();
  auto endFn = cast<EndFnOp>(body.front());

  // Push the debug scope for this function if necessary so that nested
  // operations have proper debug info.
  DebugInfo::DIBuilder::ScopeGuard diScopeGuard;
  if (shared.diBuilder) {
    diScopeGuard = shared.diBuilder->pushScopeGuard(funcOp.getLocScope());

    // Reset the location on the endfn to correct debug scope.
    endFn->setLoc(shared.translateLocation(getLoc()));
  }
  // About to parse the body.
  endFn.setUnresolved(false);

  // If this is an extern function or marked @unavailable, we only allow a
  // "..." as the body. If it's a trait method this must mean it's not
  // defaulted so we can early exit the function here as well.
  bool isUnavailableFn = funcOp.isUnavailable();
  if (isa_and_nonnull<TraitASTDecl>(getParentDecl()) || funcOp.isExternal() ||
      isUnavailableFn) {
    // Skip any docstring's that might be present.
    ParserBase p(shared, lexer);
    p.parseDocString(*this);

    // If we see an ellipsis, the function member is well formed: don't emit
    // arguments or any other setup logic.
    if (p.consumeIf(Token::dot_dot_dot)) {
      body.front().erase(); // Remove the lit.endfn op to replace it.
      auto builder = OpBuilder::atBlockEnd(&body);
      UnreachableOp::create(builder, funcOp.getLoc());
      // Body decorators (e.g. @doc_hidden) are deferred from signature
      // resolution and are normally applied after the body is parsed (see the
      // call near the end of this function). Functions with a "..." body
      // (@unavailable, and required trait methods) return early here
      // and would otherwise skip that step, silently dropping their body
      // decorators -- which makes a @doc_hidden @unavailable function appear
      // to require a doc string. Apply them here as well.
      Decorators(*this).applyBodyDecorators();
      return success();
    }

    // @unavailable functions must have exactly "..." as their body.
    if (isUnavailableFn) {
      InflightDiag diag = shared.emitError(
          p.getToken().getLoc(),
          "unexpected function body in @unavailable function declaration, "
          "use '...'");
      diag.attachNote(funcOp.getLoc())
          << "in '" << funcOp.getDeclName().getValue() << "', declared here";
      return failure();
    }

    // Otherwise, must be a trait method with default implementation.

    // If a defaulted trait method should return a value but 'pass' is used,
    // emit an error. The user likely meant to use '...', so suggest that.
    if (auto tok = p.getToken();
        funcOp.isDefaultedTraitFn() && tok.is(Token::kw_pass)) {
      if (!ASTType(funcOp.getUserResultType()).isNoneType()) {
        InflightDiag diag = shared.emitError(
            tok.getLoc(),
            "trait method with a return type must not use 'pass'; use '...' "
            "to declare the method as required");
        diag.attachNote(funcOp.getLoc())
            << "in '" << funcOp.getDeclName().getValue() << "', declared here";
        diag.addFixIt(FixIt::replaceToken(tok.getLoc(), "..."));
        return failure();
      }
    }
  }

  // An enum or union method whose body is only `...` is rejected. In a trait,
  // `...` marks a requirement and `pass` a default implementation; a struct
  // method still accepts `...` as `pass`, which is to be deprecated
  // (MOCO-5076), so enums and unions reject it from the start.
  StructASTDecl *structDecl =
      getStructOrTargetStruct(*getParentDecl(), resolver);
  if (structDecl && structDecl->getOp().isEnumOrUnion()) {
    LexerCursor bodyCursor = lexer.getCursor();
    ParserBase p(shared, lexer);
    StringRef docString;
    p.parseDocString(docString);
    SMLoc ellipsisLoc;
    if (p.consumeIf(Token::dot_dot_dot, &ellipsisLoc)) {
      while (p.consumeIf(Token::semi) || p.consumeIf(Token::dot_dot_dot)) {
      }
      if (isMatchingEndCursor(lexer.getCursor())) {
        shared.emitError(ellipsisLoc,
                         getEnumOrUnionNoun(structDecl->getOp()) +
                             " methods must have a body; '...' is reserved");
        return failure();
      }
    }
    bodyCursor.restore(lexer);
  }

  // Set up information about value arguments, emitting before the lit.endfn.
  IREmitter emitter(*this, OpBuilder(&body.front()));

  // Set up the body of the fn/def, creating declarations for the value
  // parameters and adding them to the symbol table.
  FnTypeGeneratorType funcSignature = funcOp.getFuncTypeGenerator();
  SmallVector<ASTDecl *, 2> argumentDecls;
  for (auto [argIdxX, bbArg, convention] :
       llvm::enumerate(funcOp.getBody()->getArguments(),
                       funcSignature.getArgConventions())) {
    size_t argIdx = argIdxX;
    if (isClosureStorageMethod() && argIdx == 0) {
      argumentDecls.push_back(getArgDecls().front());
      continue;
    }

    StringAttr argName = funcSignature.getArgName(argIdx);

    // Figure out which decl corresponds to this argument so we can finish it.
    ArrayRef<ASTDecl *> argDeclList = lookupInCurrentScope(argName);

    // Don't bind anonymous result slots, they don't have a decl.
    if (argDeclList.empty() && isResultSlot(convention))
      continue;

    assert(argDeclList.size() == 1 &&
           "Argument should be added by signature resolution");
    auto &argDecl = cast<IRASTDecl>(*argDeclList[0]);
    argumentDecls.push_back(&argDecl);

    // The argDecl is already set up with a basic representation when the
    // function signature was type checked.  Now that we have the body, this
    // function sets the argument decl to be fully resolved with the
    // correct IR representation.
    auto setDecl = [&](CValue value) {
      argDecl.setValue(std::move(value));
      shared.notifyListenerOnArgumentDecl(argDecl, argName, argDecl.getLoc());
    };

    // Emit type refinement rebind if the argument has a parametric type
    // with known trait constraints from where clauses.
    Value refinedArg = bbArg;
    if (emitter.builder) {
      Location loc = shared.translateLocation(getLoc());
      refinedArg =
          maybeEmitRefinementRebind(bbArg, *this, *emitter.builder, loc);
    }

    CValue argValue;
    if (convention == ArgConvention::ImmMem ||
        convention == ArgConvention::PackImmMem ||
        convention == ArgConvention::PackMut) {
      setDecl(MBValue(refinedArg)); // borrowed (possibly refined)
      continue;
    }
    if (convention == ArgConvention::ImmReg) {
      // The argument has no local destructor, but reading it must still
      // preserve the distinction between borrowing and transferring ownership.
      setDecl(SBValue(refinedArg));
      continue;
    }
    if (isOwnedRegisterArgument(convention)) {
      // An owned argument remains an addressable local after ownership moves
      // into the callee.
      Location loc = emitter.translateLocation(argDecl.getLoc());
      auto slot = emitter.emitVarDecl(argName, refinedArg.getType(), loc,
                                      VarDeclKind::Arg);
      if (!slot)
        return failure();
      RefStoreOp::create(*emitter.builder, loc, refinedArg, slot);
      setDecl(MLValue(slot));
      continue;
    }

    // Ref convention works with registers and def functions without any funny
    // business.
    setDecl(CValue::getMValueForRef(refinedArg));
  }

  // If we had a named result in a register, create a var decl to hold the
  // temporary and register it for name lookup.
  if (!funcSignature.hasMemoryOnlyResult() && funcOp.getNamedResultAttr()) {
    // Emit a VarDeclOp for the temporary within the function.  This makes it
    // assignable etc.
    // This also provides a user name for the argument.
    StringAttr resultName = funcOp.getNamedResultAttr();
    // If this is the 'out' argument of an initializer, we use a special
    // VarDeclKind so CheckLifetimes knows the whole object bit is live on
    // input.
    auto kind = funcOp.getSpecialFunctionInfo().isInitializer()
                    ? VarDeclKind::InitOutArg
                    : VarDeclKind::Arg;
    VarDeclOp varDecl = emitter.emitVarDecl(
        resultName, funcOp.getUserResultType(), funcOp.getLoc(), kind);
    auto &argDecl = cast<VarASTDecl>(resolver.addFullyResolvedDecl(
        varDecl.getOperation(), resultName, getLoc(), this));
    shared.notifyListenerOnArgumentDecl(argDecl, resultName, argDecl.getLoc());
  }
  setArgDecls(argumentDecls);
  if (emitPrologue)
    emitPrologue(emitter);

  // For initializers, we start the prologue of the function by materializing
  // any default field values, e.g.:
  // ```mojo
  // @fieldwise_init
  // struct Options:
  //     var retries = 3
  //     var name: String
  // ```
  // Generates lit.materialize_into of "3" into "self.retries".  This does not
  // happen for move or copy initializers, and does not happen if the
  // initializer is written as `def __init__(...) -> Self:`.
  if (structDecl &&
      funcOp.getSpecialFunctionKind() == SpecialFunctionKind::kInit &&
      // Ignore "-> Self" initializers because they return the whole result.
      (funcSignature.hasMemoryOnlyResult() || funcOp.getNamedResultAttr())) {
    // The result binding holds either the final block argument (possibly
    // refined) or the local slot for a named register result.
    StringAttr resultName = funcOp.getNamedResultAttr();
    if (funcSignature.hasMemoryOnlyResult())
      resultName = funcSignature.getArgName(body.getNumArguments() - 1);
    auto resultDecls = lookupInCurrentScope(resultName);
    assert(resultDecls.size() == 1 && "expected a unique result binding");
    MLValue initResult = resultDecls.front()->getIfIRValue().getIfMLValue();
    assert(initResult && "initializer result must be a mutable reference");
    StructDeclOp structOp = structDecl->getOp();
    auto selfType = sugarCast<StructType>(initResult.getRValueType());
    auto &evalCtx = shared.getEvaluationContext();
    ParameterEvaluator evaluator(structOp.getParams(),
                                 selfType.getParamValues());
    evaluator.setEvaluationContext(&evalCtx);
    for (StructFieldOp field : structOp.getFieldDecls()) {
      auto entries = structDecl->lookupInCurrentScope(field.getNameAttr());
      if (entries.size() != 1)
        continue;
      auto *fieldDecl = cast<StructFieldASTDecl>(entries.front());
      if (fieldDecl->isErroneous() || !fieldDecl->hasDefaultValue())
        continue;
      // Resolve the field if it has a default value but it isn't known yet.
      if (!field.getInitValueAttr() &&
          failed(resolver.resolveBody(*fieldDecl, fieldDecl->getLoc())))
        continue;
      if (TypedAttr init = field.getInitValueAttr()) {
        Location loc = emitter.translateLocation(getLoc());
        Value dest = RefStructGEROp::create(*emitter.builder, loc, initResult,
                                            field, &evalCtx);
        MaterializeIntoOp::create(*emitter.builder, loc,
                                  evaluator.getReboundAttribute(init), dest);
      }
    }
  }

  // With all the argument declarations set up, we can resolve the body of the
  // function.
  if (ParserBase(shared, lexer).parseSuite(*this))
    return failure();

  // If this decl or a parent is erroneous, return before emitting.  There is no
  // point to emitting after errors, and we might trip assertions because
  // erroneous decls don't respect invariants.
  if (isErroneous() || getParentDecl()->isErroneous())
    return success();

  // Determine whether we need an implicit return at the end of the function.
  // An implicit return is generated for functions that return None.
  bool needDefaultReturn = false;
  if (ASTType(funcOp.getUserResultType()).isNoneType() ||
      funcOp.getNamedResultAttr())
    needDefaultReturn = true;

  // We can elide the boilerplate if we can trivially the user already has a
  // return. This won't catch cases where an 'if' has two returns in the bodies
  // etc but is enough to avoid generating IR noise.
  if (emitter.builder->getInsertionPoint() != body.begin()) {
    if (isa<LIT::ReturnOp, LIT::RaiseOp>(
            std::prev(emitter.builder->getInsertionPoint())))
      needDefaultReturn = false;
  }

  // Emit a default "return None" if the function returns nothing.
  if (needDefaultReturn)
    emitter.emitNormalReturn(funcOp.getLoc(), Value(), /*emitEndFunc=*/false);

  // Now that the body of the function is parsed, run any body decorators.
  Decorators(*this).applyBodyDecorators();

  // If this function is @always_inline("builtin"), check that its body obeys
  // the right invariants.
  if (inlineLevelOrAutomatic(funcOp.getInlineLevel()) ==
      InlineLevel::AlwaysBuiltin) {
    if (failed(FnSigDecorators::checkAlwaysInlineBuiltin(funcOp, shared)))
      funcOp.setInlineLevelAttr(
          getInlineLevelAttr(funcOp.getContext(), InlineLevel::AlwaysNoDebug));
  }

  if (funcOp.isExternal()) {
    shared.emitError(getLoc(), "unexpected function body in extern function "
                               "declaration, use `...`");
    return success();
  }

  return success();
}

//===----------------------------------------------------------------------===//
// Module Decl implementation
//===----------------------------------------------------------------------===//

LogicalResult FileModuleASTDecl::resolveBody(Lexer &lexer) {
  resolvedness = DeclResolvedness::body;

  // Push a scope for the file of this module.
  DebugInfo::DIBuilder::ScopeGuard fileGuard;
  if (shared.diBuilder) {
    FileLineColLoc loc =
        shared.diags.translateLocation(lexer.getToken().getLoc());
    if (loc)
      fileGuard = shared.diBuilder->pushFile(loc.getFilename().getValue());
  }

  return ParserBase(shared, lexer).parseSuite(*this);
}

//===----------------------------------------------------------------------===//
// Package Decl implementation
//===----------------------------------------------------------------------===//

LogicalResult PackageASTDecl::resolveBody(Lexer &) { return resolvePackage(); }

LogicalResult PackageASTDecl::resolveSyntheticBody() {
  return resolvePackage();
}

FailureOr<ModuleASTDecl *> PackageASTDecl::resolveInitModule(SMLoc loc) {
  PackageOp packageOp = getOp();
  if (!shared.hasNestedModule(packageOp, "__init__"))
    return nullptr;
  ModuleASTDecl &initDecl = shared.importModule(
      SharedState::ImportPath({"__init__"}, /*relativeLevel=*/1), packageOp,
      loc);
  if (initDecl.isErroneous())
    return nullptr;

  // Avoid recursing when a statement in __init__ needs to look through its
  // containing package while __init__ is still being resolved.
  auto &resolver = shared.getDeclResolver();
  if (resolver.isAlreadyProcessing(initDecl))
    return nullptr;
  if (failed(resolver.resolveBody(initDecl, loc)))
    return failure();
  return &initDecl;
}

LogicalResult PackageASTDecl::resolvePackage() {
  auto &resolver = shared.getDeclResolver();
  PackageOp op = getOp();
  resolvedness = DeclResolvedness::body;

  // A source package corresponds to a directory. Its children (modules
  // and sub-packages) become decls, but the package's own importable scope
  // stays empty. This is because the package's public surface is its __init__,
  // which external lookups are redirected to. Children are unlisted decls, so a
  // file inside the package can't see a sibling via upward lexical lookup, and
  // a hidden submodule isn't reachable through component access. The children
  // are, however, navigable via ModuleState::nestedModules and are present in
  // the package IR; just not in declsInScope.

  ModuleLoader &loader = shared.getModuleLoader();
  ModuleState *state = loader.lookupState(this);

  // A package decl synthesized outside the loader has no state to read.
  if (!state || !state->spec)
    return shared.emitError(op.getLoc(), "unable to locate package directory");

  assert(state->spec->isSourcePackageLike() &&
         "source package without a source-package state");

  // A namespace is the union of plain directories across import roots, none
  // of which has an __init__, so its children are all it has. Its spec's path
  // records at most the first portion, which the namespace doesn't depend on:
  // the namespace a package is being precompiled into may have no directory
  // at all yet.
  if (!state->spec->isNamespace()) {
    // Grab the directory that this package is defined in.
    std::optional<std::string> directoryStr = state->sourcePath();
    if (!directoryStr) {
      return shared.emitError(op.getLoc(),
                              "unable to locate package directory");
    }

    std::error_code ec;
    std::filesystem::path directory(*directoryStr);
    if (!std::filesystem::is_directory(directory, ec) || ec) {
      return shared.emitError(op.getLoc(),
                              "unable to locate package directory");
    }

    // Resolve __init__ (the public surface) if present, inheriting its
    // docstring.
    if (std::filesystem::exists(directory / "__init__.mojo", ec) && !ec) {
      ModuleASTDecl &initModule = shared.importModule(
          SharedState::ImportPath({"__init__"}, /*relativeLevel=*/1), op,
          getLoc());
      if (!initModule.isErroneous()) {
        if (failed(resolver.resolveBody(initModule, getLoc())))
          return failure();
        if (auto docstring = initModule.getDocString())
          op.setDocStringAttr(docstring);
      }
    }
  }

  // Register a (deferred, unlisted) child decl for every sibling module and
  // sub-package.
  loader.registerSourcePackageChildren(*this);

  return success();
}

//===----------------------------------------------------------------------===//
// Alias Decl implementation
//===----------------------------------------------------------------------===//

/// alias_decl_stmt ::=
///   | "alias" identifier [param_signature] ":" expression
///                                          ("where" expression)*
///                                          ["=" expression]
///   | "alias" identifier [param_signature] ("where" expression)* "="
///   expression
LogicalResult AliasASTDecl::resolveSignature(Lexer &lexer) {
  auto &resolver = shared.getDeclResolver();
  AliasDeclOp aliasDeclOp = getOp();
  ParserBase p(shared, lexer);

  // Parse the decorators for alias declarations but only process them if they
  // are outside function bodies. This is because decorators inside function
  // bodies are not allowed, and this prevents redundant (and potentially
  // confusing) error messages.
  auto decoratorExprs = p.parseDecorators(*this);
  if (!isa<DefASTDecl>(getParentDecl())) {
    Decorators(*this, /*signatureOnly=*/true)
        .applySignatureDecorators(decoratorExprs);
  }

  // Parse the type if present. Accept 'comptime' keyword.
  if (!p.consumeIf(Token::kw_comptime)) {
    p.emitError(p.getToken().getLoc(),
                "internal error: checked by stmt parser");
    return failure();
  }

  SMLoc identifierLoc;
  if (p.parseIdentifier("internal error: checked by stmt parser",
                        &identifierLoc))
    return failure();

  // Parse the param signature if present.
  ParsedParamList parsedParams;
  if (parsedParams.parseParametersIfPresent(p, ArgListKind::kParamList))
    return failure();

  // Parse the alias body type as a raw expression (no IR emission yet).
  // Deferring emission lets us parse and emit any trailing 'where' clauses
  // first, so the type's emission sees the body constraints in scope.
  ExprNode *bodyTypeExpr = nullptr;
  if (p.consumeIf(Token::colon)) {
    if (p.parseExpression(bodyTypeExpr, getIndentation()))
      return failure();
  }

  // Parse trailing 'where' clauses if present.
  if (parsedParams.parseTrailingConstraintsIfPresent(p, getIndentation()))
    return failure();

  // The alias signature is a self-contained scope where the input parameters
  // of the alias are visible by all types.  We must use a temporary
  // declaration here (with an empty name) because we don't want references to
  // the alias itself to resolve to a fully-resolved decl, but we need a
  // fully-resolved decl for incremental lookups within the scope to work out.
  ASTDecl &sigDecl = resolver.addFullyResolvedDecl(
      aliasDeclOp.getOperation(), StringAttr(), getLoc(), getParentDecl());

  std::optional<TypeCheckedParamList> paramSignatureOrError =
      TypeCheckedParamList::create(parsedParams, sigDecl);
  if (!paramSignatureOrError.has_value())
    return failure();
  TypeCheckedParamList &paramSignature = *paramSignatureOrError;

  // Emit the trailing body constraints. This seeds `sigDecl`'s known
  // assumptions with them so any subsequent emission (including the alias
  // type below) can rely on them.
  paramSignature.emitBodyConstraints();

  // Now emit the alias body type (if any).
  ASTType type;
  if (bodyTypeExpr) {
    IREmitter emitter(sigDecl, EC_Type);
    type = emitter.emitExprType(bodyTypeExpr, TypeStrictness::kParametric);
    if (!type)
      return failure();
  }

  // Parse & emit the initializer if one exists. If one does not exist, check
  // for errors because the initializer can only be emitted in certain contexts.
  TypedAttr initValue;
  if (p.consumeIf(Token::equal)) {
    ExprNode *initExpr = nullptr;
    if (p.parseVarInitExpression(initExpr, getIndentation()))
      return failure();

    IREmitter emitter(sigDecl, EC_AliasValue);
    // Emit the value and convert to the expected type if we know it and it is
    // concrete enough to convert into.
    PValue rhsValue = emitter.emitExprPValue(initExpr, EC_AliasValue, type);
    if (!rhsValue)
      return failure();

    // If we had no declared body type (`alias x = 42`), or if it was parametric
    // in a way we couldn't use, infer the body type from the initializer.
    type = rhsValue.getType();
    initValue = rhsValue.get();
  } else {
    ASTDecl &parentDecl = *getParentDecl();
    if (!isa<TraitASTDecl>(parentDecl)) {
      // Disallow this, because it would create diamond inheritance problems.
      p.emitError(identifierLoc)
          << "only traits may contain a comptime member without an initializer";
      return failure();
    }

    if (!type) {
      p.emitError(identifierLoc)
          << "comptime value without an initializer must have a type";
      return failure();
    }
  }

  // If there are input parameters or constraints, the actual type of the alias
  // is a generator type. Parameterize the body type & initializer value with
  // the input parameters.
  bool needsGeneratorType = !paramSignature.paramDeclAttrs.empty() ||
                            !paramSignature.emittedBodyConstraints.empty();
  if (needsGeneratorType) {
    // The body type of the alias is a standalone type, so it needs to reference
    // its input parameters by index refs (IRAIDAI), not name refs. This
    // remapper handles converting the name refs to index refs.
    IndexRefRemapper remapper(paramSignature.paramDeclAttrs, {});

    SmallVector<Type> inputParamTypes;
    for (ParamDeclAttr param : paramSignature.paramDeclAttrs)
      inputParamTypes.push_back(remapper.replace(param.getType()));

    PogListAttr metadata = remapper.replace(paramSignature.getParamListAttr());
    type = GeneratorType::get(inputParamTypes, remapper.replace(type.mlirType),
                              metadata);

    // Wrap the initializer in a generator attr too.
    if (initValue) {
      TypedAttr remappedBody = remapper.replace(initValue);
      initValue = GeneratorAttr::get(inputParamTypes, remappedBody, metadata);
    }
  }

  NamedAttrList attrs = aliasDeclOp->getAttrDictionary();
  // Remember the value
  if (initValue)
    attrs.set(aliasDeclOp.getValueAttrName(), initValue);

  // Propagate signature errors and decls.
  takeDecls(sigDecl);

  // Update the type from UnresolvedType
  attrs.set(aliasDeclOp.getParamDeclAttrName(),
            ParamDeclAttr::get(aliasDeclOp.getName(), type));
  aliasDeclOp->setAttrs(attrs.getDictionary(getContext()));

  // Process the doc string of the alias.
  p.parseDocString(*this);

  shared.notifyListenerOnAliasDecl(*this, identifierLoc);
  return success();
}

LogicalResult AliasASTDecl::resolveBody(Lexer &) {
  // TODO: Sink this to when the body is actually resolved.
  resolvedness = DeclResolvedness::body;
  return success();
}

//===----------------------------------------------------------------------===//
// Struct Decl implementation
//===----------------------------------------------------------------------===//

struct ParsedTraitConstraint {
  TraitSymbolAttr traitSymbol;
  ConstraintAttr constraint;
  /// Whether this constraint was for an explicitly listed trait in the
  /// conformance list (vs propagated from an ancestor).
  bool isExplicit;
  /// Whether the entry this came from was spelled `not Trait`. See
  /// `ParsedConformanceEntry::isNegated`.
  bool isNegated;
};

/// A single entry in a parsed conformance list: a type expression naming a
/// parent trait, plus an optional `where` constraint expression for
/// conditional conformance. Used as the intermediate representation between
/// `parseOptionalConformanceListSyntax` (parsing) and `resolveConformanceList`
/// (type resolution + IR emission).
struct ParsedConformanceEntry {
  ExprNode *typeExpr = nullptr;
  SMLoc loc;
  std::optional<ParsedConstraint> constraint;
  /// Set for the `not Trait` spelling.
  bool isNegated = false;
};

/// An explicitly listed conformance: its constraint, plus whether the entry was
/// spelled `not Trait`.
struct ExplicitConformance {
  ConstraintAttr constraint;
  bool isNegated;
};

/// Verify that each explicitly listed derived trait's constraint implies its
/// explicitly listed ancestor's constraint. This enforces that whenever a
/// derived trait is available, its ancestors are also available.
///
/// Example -- rejected because `condA` does not imply `condB`:
///
///   trait Derived(Base): ...
///   struct S(Derived where condA, Base where condB): ...
///
/// Example -- rejected because unconditional `Derived` always requires `Base`,
/// so `Base` cannot be conditional:
///
///   struct S(Derived, Base where cond): ...
///
/// Example -- accepted because `condA and condB` implies `condB`:
///
///   struct S(Derived where condA and condB, Base where condB): ...
///
/// A failure against an ancestor opted out with `not` is reported as a
/// contradicted opt-out rather than as a constraint to strengthen, since the
/// user wrote no constraint to strengthen.
///
/// Returns failure if any implication errors were found.
static LogicalResult verifyDerivedAncestorImplication(
    const DenseMap<TraitSymbolAttr, ExplicitConformance> &explicitConstraints,
    SharedState &shared) {
  bool hasErrors = false;
  for (const auto &[symbol, conformance] : explicitConstraints) {
    ConstraintAttr constraint = conformance.constraint;
    TypedAttr prop = constraint.getProposition();

    ASTDecl &traitDecl =
        shared.declResolver->getDeclForTypeSymbol(symbol.getSymbol());
    auto *traitASTDecl = dyn_cast<TraitASTDecl>(&traitDecl);
    if (!traitASTDecl)
      continue;

    for (TraitSymbolAttr ancestor :
         traitASTDecl->getOp().getCanonicalTrait().getSymbols()) {
      if (ancestor == symbol)
        continue;

      auto it = explicitConstraints.find(ancestor);
      if (it == explicitConstraints.end())
        continue; // Not explicitly listed -- handled by propagation.

      ConstraintAttr ancestorConstraint = it->second.constraint;
      TypedAttr ancestorProp = ancestorConstraint.getProposition();

      if (isImplicationProven(ancestorProp, prop))
        continue;

      if (it->second.isNegated) {
        StringRef symbolName = symbol.getSymbol().getLeafReference();
        StringRef ancestorName = ancestor.getSymbol().getLeafReference();
        MojoInflightDiag diag = shared.emitError(constraint.getLoc());
        diag << "trait '" << symbolName << "' requires ancestor trait '"
             << ancestorName
             << "', which is opted out with 'not'; remove one "
                "of the entries";
        diag.attachNote(ancestorConstraint.getLoc()) << "opted out here";
      } else {
        shared.emitError(constraint.getLoc())
            << "constraint for " << symbol.getSymbol().getLeafReference()
            << " does not imply constraint for ancestor trait "
            << ancestor.getSymbol().getLeafReference()
            << "; strengthen the derived constraint by adding the ancestor's "
               "constraint with 'and'";
      }
      hasErrors = true;
    }
  }
  return failure(hasErrors);
}

/// Resolve propagated (non-explicit) ancestor constraints after all explicit
/// constraints have been collected. Applies three rules:
///   - Any unconditional path makes the ancestor unconditional.
///   - Single path or all paths agree: auto-propagate the constraint.
///   - Multiple paths disagree (diamond): require explicit listing.
///
/// Returns failure if any diamond errors were found.
static LogicalResult resolvePropagatedConstraints(
    const DenseMap<TraitSymbolAttr, SmallVector<ConstraintAttr, 2>> &propagated,
    DenseMap<TraitSymbolAttr, ConstraintAttr> &traitConstraints,
    SharedState &shared) {
  ConstraintAttr unconditional =
      getUnconditionalConstraint(shared.getContext());
  bool hasErrors = false;

  for (const auto &[symbol, paths] : propagated) {
    assert(!paths.empty() && "propagated constraint entry cannot be empty");

    // Any unconditional path makes the ancestor unconditional.
    bool hasUnconditionalPath = llvm::any_of(paths, [](ConstraintAttr c) {
      return isTriviallyTrueProposition(c.getProposition());
    });
    if (hasUnconditionalPath) {
      traitConstraints[symbol] = unconditional;
      continue;
    }

    // Single path or all paths carry the same constraint: auto-propagate.
    // Compare the logical forms so reordered chains agree, but propagate
    // the original order for short-circuit evaluation.
    TypedAttr firstProp = getCanonicalAttr(paths.front().getProposition());
    TypedAttr firstForm = PropositionChainAttr::getLogicalForm(firstProp);
    bool allSame = llvm::all_of(llvm::drop_begin(paths), [&](ConstraintAttr c) {
      return PropositionChainAttr::getLogicalForm(c.getProposition()) ==
             firstForm;
    });

    if (allSame) {
      // Carry the derived clause's message down to the propagated ancestor
      // constraint, so requiring the bare ancestor still surfaces it. The note
      // points at the originating `where` clause, so naming the derived trait
      // on an ancestor failure still gives the user the full picture. If paths
      // agree on the proposition but carry different messages, none is correct
      // for the merged result, so drop it.
      StringAttr message = paths.front().getMessage();
      bool allSameMessage = llvm::all_of(
          paths, [&](ConstraintAttr c) { return c.getMessage() == message; });
      traitConstraints[symbol] =
          ConstraintAttr::get(firstProp, paths.front().getLoc(),
                              allSameMessage ? message : StringAttr());
      continue;
    }

    // Diamond: multiple paths disagree -- require explicit listing.
    shared.emitError(paths.front().getLoc())
        << "ancestor trait " << symbol.getSymbol().getLeafReference()
        << " is reached via multiple inheritance paths with different "
           "constraints; it must be explicitly listed in the conformance "
           "list with the desired constraint";
    hasErrors = true;
  }
  return failure(hasErrors);
}

/// Build the trait constraint map from parsed constraints and explicit trait
/// information. Partitions constraints into explicit vs. propagated, verifies
/// derived->ancestor implication for explicit traits, and resolves propagated
/// constraints for ancestor traits.
///
/// Given a conformance list like:
///
///   trait Base: ...
///   trait Mid(Base): ...
///   trait Other(Base): ...
///   struct S(Mid where cond, Other where cond): ...
///
/// The parsed constraints contain both explicit entries (`Mid where cond`,
/// `Other where cond`) and propagated ancestors (`Base` via `Mid` with `cond`,
/// `Base` via `Other` with `cond`). This function:
///   1. Records explicit constraints and checks for duplicates.
///   2. Verifies derived->ancestor implication (see
///      `verifyDerivedAncestorImplication`).
///   3. Resolves propagated ancestors -- here `Base` is reached via two paths
///      that agree on `cond`, so it auto-propagates. If they disagreed (e.g.,
///      `Mid where condA, Other where condB`), an error requires the user to
///      explicitly list `Base` with the desired constraint.
///
/// `compilerInjectedTraits` contains canonical symbols for traits that the
/// compiler injects into every struct's parent list when the stdlib is
/// available (e.g., `AnyType`, `Deinitable`). These are treated
/// as unconditionally available and never require explicit listing. The set
/// may be empty when builtins are disabled (`--disable-builtins`).
///
/// Returns failure if any constraint errors were found.
static LogicalResult buildTraitConstraintsMap(
    ArrayRef<ParsedTraitConstraint> parsedConstraints,
    const DenseSet<TraitSymbolAttr> &explicitTraits,
    const DenseSet<TraitSymbolAttr> &compilerInjectedTraits,
    DenseMap<TraitSymbolAttr, ConstraintAttr> &traitConstraints,
    SharedState &shared) {
  ConstraintAttr unconditional =
      getUnconditionalConstraint(shared.getContext());
  DenseMap<TraitSymbolAttr, ExplicitConformance> explicitConstraints;
  DenseMap<TraitSymbolAttr, SmallVector<ConstraintAttr, 2>> propagated;
  bool hasErrors = false;

  // Partition parsed constraints into explicit and propagated.
  for (const auto &pc : parsedConstraints) {
    TypedAttr prop = pc.constraint.getProposition();

    if (pc.isExplicit) {
      auto newConstraint = ConstraintAttr::get(prop, pc.constraint.getLoc(),
                                               pc.constraint.getMessage());
      auto [it, inserted] = explicitConstraints.try_emplace(
          pc.traitSymbol, ExplicitConformance{newConstraint, pc.isNegated});
      const ExplicitConformance &prior = it->second;

      if (!inserted && (prior.isNegated || pc.isNegated)) {
        // Since an opt-out does not carry any conditions (yet), any trait that
        // is opted out must not appear in the conformance list again.
        StringRef traitName = pc.traitSymbol.getSymbol().getLeafReference();
        Location optOutLoc =
            pc.isNegated ? pc.constraint.getLoc() : prior.constraint.getLoc();
        Location otherLoc =
            pc.isNegated ? prior.constraint.getLoc() : pc.constraint.getLoc();
        if (prior.isNegated && pc.isNegated) {
          MojoInflightDiag diag = shared.emitError(optOutLoc);
          diag << "trait '" << traitName
               << "' must be opted out at most once; remove the duplicate "
                  "'not'";
          diag.attachNote(otherLoc) << "first opted out here";
        } else {
          MojoInflightDiag diag = shared.emitError(otherLoc);
          diag << "trait '" << traitName
               << "' must not be listed and also opted out with 'not'; "
                  "remove one of the entries";
          diag.attachNote(optOutLoc) << "opted out here";
        }
        hasErrors = true;
      } else if (!inserted && PropositionChainAttr::getLogicalForm(
                                  prior.constraint.getProposition()) !=
                                  PropositionChainAttr::getLogicalForm(prop)) {
        // Catches when a trait is listed twice under different conditions.
        StringRef traitName = pc.traitSymbol.getSymbol().getLeafReference();
        shared.emitError(pc.constraint.getLoc())
            << "trait '" << traitName
            << "' appears multiple times in the conformance list with "
               "different constraints";
        hasErrors = true;
      }
      continue;
    }

    // The explicit constraint takes precedence over any propagated one.
    if (explicitTraits.contains(pc.traitSymbol))
      continue;

    // Compiler-injected traits are always unconditionally available --
    // don't require explicit listing.
    if (compilerInjectedTraits.contains(pc.traitSymbol)) {
      traitConstraints.try_emplace(pc.traitSymbol, unconditional);
      continue;
    }

    // Store the whole constraint (proposition, location, and message) so the
    // derived clause's message can be carried down to the propagated ancestor.
    propagated[pc.traitSymbol].push_back(pc.constraint);
  }

  // Verify derived->ancestor implication for explicitly listed traits.
  // This operates on explicitConstraints only, before propagated entries are
  // resolved, so it cannot accidentally inspect propagated ancestors.
  if (failed(verifyDerivedAncestorImplication(explicitConstraints, shared)))
    hasErrors = true;

  // Merge explicit constraints into the output map (after verification).
  for (const auto &[symbol, conformance] : explicitConstraints)
    traitConstraints.try_emplace(symbol, conformance.constraint);

  // Resolve propagated constraints for non-explicit ancestor traits.
  if (failed(
          resolvePropagatedConstraints(propagated, traitConstraints, shared)))
    hasErrors = true;

  return failure(hasErrors);
}

//===----------------------------------------------------------------------===//
// Conformance list processing
//
// Conformance list processing happens in two phases:
//   1. `parseOptionalConformanceListSyntax` consumes the tokens of the
//      conformance list and stores each entry as a `ParsedConformanceEntry`
//      (type expression + optional `where` constraint expression). No types
//      are resolved and no IR is emitted in this phase.
//   2. `resolveConformanceList` walks the parsed entries, resolves each type
//      expression, emits any `where`-clause constraints, and populates the
//      caller's parent / constraint / lineage tables.
// Callers are expected to invoke them in order on the same `ASTDecl`.
//===----------------------------------------------------------------------===//

/// For a struct or trait declaration, parse an optional conformance list
/// without resolving the trait types or emitting constraints.
///
/// conformance_list ::= conformance ("," conformance)* [","]
/// conformance      ::= type_expression ["where" constraint]
///                    | "not" type_expression ["else" message]
///
/// Set `allowConformanceConstraints` to `false` for declarations that don't
/// support conditional conformance (traits and extensions). Both `where` and
/// `not` are conformance conditions, so both are rejected there.
static ParseResult parseOptionalConformanceListSyntax(
    ParserBase &p, SmallVectorImpl<ParsedConformanceEntry> &parsedConformances,
    std::optional<size_t> stmtIndent, bool allowConformanceConstraints) {
  if (!p.consumeIf(Token::l_paren) || p.consumeIf(Token::r_paren))
    return success();

  auto parseConformance = [&]() -> ParseResult {
    ParsedConformanceEntry conformance;
    conformance.loc = p.getToken().getLoc();

    // Try to consume any `not` before the type expression.
    if (p.consumeIf(Token::kw_not)) {
      if (!allowConformanceConstraints)
        return p.emitError(conformance.loc,
                           "'not' conformances are only supported on structs");
      // Catch a common typo / misconception: `not not Trait`.
      if (p.getToken().is(Token::kw_not))
        return p.emitError(p.getToken().getLoc(),
                           "'not' must not be repeated in a conformance "
                           "entry");
      conformance.isNegated = true;
      conformance.constraint.emplace();
      conformance.constraint->loc = conformance.loc;
    }

    if (p.parseExpression(conformance.typeExpr, stmtIndent))
      return failure();

    SMLoc whereLoc = p.getToken().getLoc();
    if (p.consumeIfSoftIdentifier("where")) {
      if (!allowConformanceConstraints) {
        return p.emitError(
            whereLoc,
            "'where' clauses in conformance lists are only supported on "
            "structs");
      }
      // `not Trait` syntax does not support a where clause (yet).
      if (conformance.isNegated) {
        return p.emitError(
            whereLoc, "'not' conformance does not support a 'where' clause");
      }
      ParsedConstraint constraint;
      constraint.loc = whereLoc;
      ExprNode *parsed;
      if (p.parseExpression(parsed, stmtIndent))
        return failure();
      // Only the `where (condition, "message")` version is handled here.
      // The `else` version is shared with the `not` case below.
      if (constraint.extractParenthesizedMessage(p, parsed))
        return failure();
      conformance.constraint = constraint;
    }

    // Read any "else" message that follows the conformance.
    SMLoc elseLoc = p.getToken().getLoc();
    if (p.getToken().is(Token::kw_else)) {
      if (!allowConformanceConstraints)
        return p.emitError(
            elseLoc, "conformance messages are only supported on structs");
      if (!conformance.constraint)
        return p.emitError(elseLoc, "a conformance message requires a 'where' "
                                    "clause or a 'not' conformance");
      StringRef what =
          conformance.isNegated ? "a 'not' conformance" : "a 'where' clause";
      if (conformance.constraint->parseElseMessage(p, stmtIndent, what))
        return failure();
    }

    parsedConformances.push_back(conformance);
    return success();
  };
  if (p.parseCommaSeparatedList(parseConformance, Token::r_paren) ||
      p.parseToken(Token::r_paren, "expected ')' for conformance list"))
    return failure();
  return success();
}

/// For a parsed conformance list, resolve parent trait types and emit
/// conformance-local constraints. `immediateParents` will be populated with
/// the smallest set of equivalent parent trait decls.
///
/// For struct declarations with parameters already in scope,
/// `traitConstraints` will be populated with a constraint entry for every
/// trait encountered (explicit and propagated ancestors). Entries from `where`
/// clauses carry the emitted constraint; entries without a `where` clause
/// carry the trivially-true (unconditional) constraint. Parameters must be in
/// scope in declScope for constraint emission to work correctly.
///
/// `explicitTraits` (if provided) will be populated with all traits that are
/// explicitly listed in the conformance list (regardless of whether they have
/// a where clause). This is used to give explicit constraints precedence over
/// propagated ones during constraint map building.
static ParseResult resolveConformanceList(
    ArrayRef<ParsedConformanceEntry> parsedConformances, ASTDecl &declScope,
    ASTDecl &decl, SharedState &shared,
    DenseSet<TraitSymbolAttr> &immediateParents,
    SmallVectorImpl<ParsedTraitConstraint> *traitConstraints = nullptr,
    DenseSet<TraitSymbolAttr> *explicitTraits = nullptr) {

  // Helper to emit an error for a non-trait type in a conformance list.
  auto emitNonTraitTypeInConformanceListError = [&](Type type, SMLoc loc) {
    bool isTrait = isa<TraitASTDecl>(decl);
    if (sugarIsa<LIT::StructType>(type)) {
      if (isTrait) {
        shared.emitError(loc)
            << "traits only refine other traits; remove the struct type "
               "from the refinement list";
      } else {
        shared.emitError(loc)
            << "structs only conform to traits or trait compositions; "
               "remove the struct type from the conformance list";
      }
    } else if (sugarIsa<ParamType>(type)) {
      if (isTrait)
        shared.emitError(loc)
            << "traits only refine other traits; remove the type parameter "
               "from the refinement list";
      else
        shared.emitError(loc)
            << "structs only conform to traits or trait compositions; "
               "remove the type parameter from the conformance list";
    } else {
      shared.emitError(loc)
          << "refinement and conformance lists may only contain traits";
    }
  };

  if (parsedConformances.empty())
    return success();

  DenseMap<TraitSymbolAttr, std::pair<TraitSymbolAttr, SMLoc>> *inheritedFrom =
      cast<TypeScopeASTDecl>(decl).getTraitConformanceLineage(
          /*createIfMissing=*/true);

  for (const ParsedConformanceEntry &conformance : parsedConformances) {
    IREmitter typeEmitter(declScope, EC_Type);
    ASTType type = typeEmitter.emitExprType(conformance.typeExpr,
                                            TypeStrictness::kParametric);
    if (!type)
      return failure();

    // Reject non-trait types in refinement and conformance lists.
    auto traitType = sugarDynCast<TraitType>(type);
    if (!traitType) {
      emitNonTraitTypeInConformanceListError(type, conformance.loc);
      declScope.setErroneous();
      continue;
    }

    // Emit optional where clause for conditional conformance.
    // Parameters must already be in scope in declScope for this to work.
    // Defaults to the trivially-true (unconditional) constraint with the
    // trait's source location (for diagnostic accuracy).
    ConstraintAttr constraint =
        traitConstraints
            ? ConstraintAttr::get(
                  SIMDAttr::getScalarBool(shared.getContext(), true),
                  shared.diags.translateLocation(conformance.loc),
                  /*message=*/StringAttr())
            : ConstraintAttr();
    if (traitConstraints && conformance.isNegated) {
      // For now, record a `not Trait` as `Trait where False`, carrying any
      // `else` reason as the constraint's message.
      constraint = ConstraintAttr::get(
          SIMDAttr::getScalarBool(shared.getContext(), false),
          shared.diags.translateLocation(conformance.loc),
          conformance.constraint->message);
    } else if (traitConstraints && conformance.constraint) {
      IREmitter constraintEmitter(declScope, EC_Requires);
      RValue prop = constraintEmitter.emitExprScalarBool(
          conformance.constraint->propExpr, EC_Requires);
      if (!prop) {
        constraintEmitter.emitError(conformance.loc,
                                    "failed to emit constraint expression");
        return failure();
      }
      PValue propVal = prop.getIfPValue();
      if (!propVal) {
        constraintEmitter.emitErrorForDynamicValueInParameter(conformance.loc);
        return failure();
      }
      constraint = ConstraintAttr::get(
          propVal, shared.diags.translateLocation(conformance.loc),
          conformance.constraint->message);
    }

    // If we want to extra information to detect conflict conditional
    // conformance constraints, set them now.
    if (explicitTraits || traitConstraints) {
      // We used the reduced set to detect conflict constraints.
      SmallVector<TraitSymbolAttr> reduced =
          reduceTraitCompositionSymbols(shared, traitType.getSymbols());
      if (explicitTraits)
        explicitTraits->insert_range(reduced);

      if (traitConstraints) {
        for (TraitSymbolAttr symbol : reduced) {
          traitConstraints->push_back(
              {symbol, constraint, /*isExplicit=*/true, conformance.isNegated});
        }
      }
    }

    // Successively flatten the parent list so we always have all the parents
    // available to check.
    // TODO: Encode an "inherited from" here, to make diagnostics nice.
    for (TraitSymbolAttr symbol : traitType.getSymbols()) {
      // If this symbol is already a parent, skip further processing.
      // Note: The explicit constraint was already recorded above.
      if (inheritedFrom->contains(symbol))
        continue;
      ASTDecl &traitDecl =
          shared.declResolver->getDeclForTypeSymbol(symbol.getSymbol());

      // Check for API author error: stable trait cannot inherit from unstable.
      // Only applies when `decl` is a trait (not a struct conforming to a
      // trait).
      if (isa<TraitASTDecl>(decl)) {
        // Need to sig resolve to get stable marker.
        if (failed(shared.declResolver->resolveSignature(traitDecl, SMLoc())))
          return failure();
        checkStableTraitInheritance(decl, traitDecl, declScope, shared);
      }

      TraitType canonicalParent =
          cast<TraitASTDecl>(traitDecl).getOp().getCanonicalTrait();

      auto paramEvaluator = populateTraitBindingEvaluator(symbol, shared);
      for (TraitSymbolAttr ancestor : canonicalParent.getSymbols()) {
        if (paramEvaluator)
          ancestor = paramEvaluator->replace(ancestor);
        // It is probably fine to relax `ancestor.isFullyResolved()` here, just
        // to catch any unexpected behavior before exposing parametric traits to
        // users. It is now impossible to inherit from a parametric trait.
        assert(ancestor.isFullyResolved() || ancestor == symbol);

        inheritedFrom->try_emplace(ancestor,
                                   std::make_pair(symbol, conformance.loc));

        // Any immediate parent that is actually a parent of this `symbol` is no
        // longer an immediate parent.
        immediateParents.erase(ancestor);

        // Propagate the constraint to ancestor traits (the immediate symbol
        // was already added above as an explicit entry).
        // Each path's constraint is collected; the final constraint map
        // builder checks that all paths to the same ancestor agree, or
        // requires explicit listing if they disagree (diamond case).
        if (traitConstraints && ancestor != symbol)
          traitConstraints->push_back({ancestor, constraint,
                                       /*isExplicit=*/false,
                                       conformance.isNegated});
      }
      // Insert this `symbol` as an immediate parent. This must happen after the
      // loop, because this symbol itself is part of `canonicalParent` too.
      immediateParents.insert(symbol);
    }
  }
  return success();
}

bool isTrivialRegisterPassable(CallNode *callNode) {
  if (auto declRef = dyn_cast<DeclRefNode>(callNode->callee)) {
    if (declRef->spelling == "register_passable" &&
        callNode->operands.size() == 1 &&
        callNode->operands[0].isPositionalStringLiteral("trivial")) {
      return true;
    }
  }
  return false;
}

/// Process the @align(N) decorator on structs.
/// Returns true if the decorator was handled (with or without errors),
/// false if not an align decorator.
static bool processAlignDecoratorHelper(ExprNode *alignExpr,
                                        StructDeclOp structOp,
                                        SharedState &shared, ASTDecl &decl) {
  // Emit the alignment expression as an index-typed value. This handles
  // both integer literals and parametric expressions.
  IREmitter emitter(decl, EC_Decorator);
  CValue alignCValue = emitter.emitIndex(alignExpr, EC_Decorator);
  if (!alignCValue) {
    // Error already emitted by IREmitter.
    return true;
  }

  PValue alignPValue = alignCValue.getIfPValue();
  if (!alignPValue) {
    shared.emitError(alignExpr->getLoc(),
                     "@align requires a compile-time value");
    return true;
  }

  TypedAttr alignAttr = alignPValue.get();

  // If this resolved to an immediate integer value (which is expected to be the
  // common case), validate it early for faster feedback.
  if (auto intAttr = dyn_cast<IntegerAttr>(alignAttr)) {
    int64_t alignVal = intAttr.getInt();

    // Validate: must be positive power of 2
    if (alignVal <= 0 || !llvm::isPowerOf2_64(alignVal)) {
      shared.emitError(alignExpr->getLoc(),
                       "@align value must be a positive power of 2");
      return true;
    }

    // Validate: must not exceed reasonable upper bound (2^29 bytes = 512MB).
    // This matches common compiler limits and avoids overflow issues.
    constexpr int64_t kMaxAlignment = 1LL << 29;
    if (alignVal > kMaxAlignment) {
      shared.emitError(alignExpr->getLoc(),
                       "@align value exceeds maximum alignment (2^29)");
      return true;
    }
  }

  structOp.setMinAlignmentAttr(alignAttr);
  return true;
}

/// Process a decorator that is resolved at the signature phase of resolution
/// and return success, otherwise failure if it is handled later.
/// `sigDecl` is the fully-resolved signature scope with struct parameters.
static LogicalResult processStructSignatureDecorator(ExprNode *decorator,
                                                     StructDeclOp structOp,
                                                     SharedState &shared,
                                                     ASTDecl &sigDecl) {
  ASTDecl *parentDecl = sigDecl.getParentDecl();

  if (auto declRef = dyn_cast<DeclRefNode>(decorator)) {
    if (declRef->spelling == "register_passable") {
      shared.emitError(decorator->getLoc(),
                       "decorator @register_passable is removed, conform to "
                       "RegisterPassable trait instead");

      return failure();
    }
    // @align without parentheses is an error
    if (declRef->spelling == "align") {
      shared.emitError(decorator->getLoc(),
                       "@align requires exactly one argument");
      return success();
    }
    // We don't process @explicit_destroy here, we do it in resolveSignature.
  }

  // `x()` forms.
  if (auto callNode = dyn_cast<CallNode>(decorator)) {
    if (auto declRef = dyn_cast<DeclRefNode>(callNode->callee)) {
      if (isTrivialRegisterPassable(callNode)) {
        shared.emitError(decorator->getLoc(),
                         "decorator @register_passable(\"trivial\") is removed,"
                         " conform to TrivialRegisterPassable trait instead");
        return failure();
      }

      // @__nonmaterializable(TargetType)
      if (declRef->spelling == "__nonmaterializable" &&
          callNode->operands.size() == 1) {
        if (auto drn = dyn_cast<DeclRefNode>(callNode->operands[0].expr)) {
          IREmitter emitter(*parentDecl, EC_Type);
          if (ASTType t =
                  emitter.emitExprType(drn, TypeStrictness::kConcrete)) {
            structOp.setNonmaterializableTargetAttr(TypeAttr::get(t.mlirType));
            return success();
          }
        }
      }

      // @align(N) - specify minimum alignment for the struct
      if (declRef->spelling == "align") {
        if (callNode->operands.size() != 1) {
          shared.emitError(decorator->getLoc(),
                           "@align requires exactly one argument");
          return success();
        }
        processAlignDecoratorHelper(callNode->operands[0].expr, structOp,
                                    shared, sigDecl);
        return success();
      }
    }
  }
  // Not handled in signature phase.
  return failure();
}

/// Silence internal verifier errors when constructing types from the parser. We
/// don't want to show these to the user.
static auto silenceErrors(MLIRContext *ctx) {
  return [ctx] {
    InFlightDiagnostic diag = mlir::emitError(UnknownLoc::get(ctx));
    diag.abandon();
    return diag;
  };
}

/// Emits the diagnostic for a bare `@explicit_destroy` decorator, which now
/// requires a string message argument, with a note suggesting the removal
/// path. The caller marks the decl erroneous and returns failure. Shared by
/// `struct` and `trait` resolution.
static void emitExplicitDestroyRequiresArgError(SharedState &shared,
                                                SMLoc decoratorLoc,
                                                const ASTDecl &decl) {
  auto diag = shared.emitError(decoratorLoc)
              << "@explicit_destroy requires an argument: "
                 "`@explicit_destroy(\"...\")`";
  if (isa<TraitASTDecl>(decl)) {
    diag.attachNote(decl)
        << "Use a `not Deinitable` conformance on struct declarations instead. "
           "`@explicit_destroy` on traits is deprecated.";
  } else {
    diag.attachNote(decl)
        << "Use a `not Deinitable` conformance to opt out of implicit "
           "deletion. `@explicit_destroy` is deprecated.";
  }
}

/// Validates that an `@explicit_destroy(...)` call has exactly one string
/// literal argument, storing its value in `message`. Emits a diagnostic and
/// returns failure for the wrong-arity and non-string-literal forms. Shared by
/// `struct` and `trait` resolution.
static LogicalResult parseExplicitDestroyMessage(SharedState &shared,
                                                 CallNode *callNode,
                                                 std::string &message) {
  if (callNode->operands.size() != 1) {
    shared.emitError(callNode->getLoc())
        << "expected exactly one argument: `@explicit_destroy(\"...\")`";
    return failure();
  }
  auto *strExpr = dyn_cast<StringLiteralNode>(callNode->operands.front().expr);
  if (!strExpr) {
    shared.emitError(callNode->operands.front().expr->getLoc())
        << "expected a string literal argument: `@explicit_destroy(\"...\")`";
    return failure();
  }
  message = strExpr->getValue();
  return success();
}

/// Returns a fix-it that deletes an `@explicit_destroy(...)` decorator, which
/// is always on its own line, along with the indentation of the line after it
/// so that line takes over the decorator's indentation.
static FixIt removeExplicitDestroyDecorator(const CallNode *call) {
  const char *start = call->getRangeStart().getPointer();
  while (*start != '@')
    --start;
  const char *end = call->rparenLoc.getPointer() + 1;
  while (*end != '\n' && *end != '\0')
    ++end;
  if (*end == '\n')
    ++end;
  while (*end == ' ' || *end == '\t')
    ++end;
  return FixIt(SourceRange::getByteLevel(SMLoc::getFromPointer(start),
                                         SMLoc::getFromPointer(end)),
               "");
}

/// Returns the source text of an `@explicit_destroy(...)` message argument,
/// parenthesized when it spans lines so it can follow an `else`.
static std::string getExplicitDestroyMessageSource(const CallNode *call) {
  const char *start = call->operands.front().expr->getRangeStart().getPointer();
  StringRef text(start, call->rparenLoc.getPointer() - start);
  text = text.rtrim().rtrim(',').rtrim();
  if (text.contains('\n'))
    return ("(" + text + ")").str();
  return text.str();
}

/// Returns the conformance list entry written as `Deinitable`, if any.
static const ParsedConformanceEntry *
findDeinitableEntry(ArrayRef<ParsedConformanceEntry> entries) {
  for (const ParsedConformanceEntry &entry : entries)
    if (auto *ref = dyn_cast<DeclRefNode>(entry.typeExpr);
        ref && ref->spelling == "Deinitable")
      return &entry;
  return nullptr;
}

/// Warns that `@explicit_destroy("...")` on a struct is deprecated, with a note
/// on the struct's `Deinitable` conformance, and a fix-it that moves the
/// message there.
static void
emitExplicitDestroyDeprecation(SharedState &shared, const CallNode *call,
                               StringRef message,
                               ConstraintAttr declaredDeinitable,
                               const ParsedConformanceEntry *deinitableEntry) {
  std::string shown = message.size() > 40
                          ? (message.take_front(37) + "...").str()
                          : message.str();
  auto diag = shared.emitWarning(call->getLoc())
              << "'@explicit_destroy' is deprecated; use an 'else' message on "
                 "the 'Deinitable' conformance";
  // Only `@explicit_destroy("")` gets here alongside a conformance message,
  // since two non-empty messages are an error.
  if (declaredDeinitable.getMessage()) {
    diag.attachNote(declaredDeinitable.getLoc())
        << "conformance already gives a message; remove '@explicit_destroy'";
    diag.addFixIt(removeExplicitDestroyDecorator(call));
    return;
  }
  diag.attachNote(declaredDeinitable.getLoc())
      << "add 'else \"" << shown << "\"' to this conformance";
  // A qualified spelling such as `std.Deinitable` is not matched, so it gets
  // the note without a fix-it.
  if (!deinitableEntry)
    return;
  const ExprNode *last =
      deinitableEntry->constraint && deinitableEntry->constraint->propExpr
          ? deinitableEntry->constraint->propExpr
          : deinitableEntry->typeExpr;
  diag.addFixIt(removeExplicitDestroyDecorator(call));
  diag.addFixIt(FixIt::insertAfterToken(
      last->getRangeEnd(), " else " + getExplicitDestroyMessageSource(call),
      shared.diags));
}

/// structdef ::=
///   [decorators] ("struct" | "enum" | "__enum" | "union" | "__union")
///                identifier
///                [param_signature] ["(" conformance_list ")"]
///                ("where" expression)* ":" suite
///
LogicalResult StructASTDecl::resolveSignature(Lexer &lexer) {
  auto &resolver = shared.getDeclResolver();
  StructDeclOp structOp = getOp();
  ParserBase p(shared, lexer);
  auto decoratorExprs = p.parseDecorators(*this);

  // The struct signature is a self-contained scope where the input and result
  // parameters of the function are visible by all types.  We must use a
  // temporary declaration here (with an empty name) because we don't want
  // references to the function itself to resolve to a fully-resolved decl, but
  // we need a fully-resolved decl for incremental lookups within the scope to
  // work out.
  ASTDecl &sigDecl = resolver.addFullyResolvedDecl(
      structOp.getOperation(), StringAttr(), getLoc(), getParentDecl());

  ParsedParamList parsedParams;
  SMLoc identifierLoc;
  SmallVector<ParsedConformanceEntry> parsedConformances;
  SmallVector<ParsedTraitConstraint> parsedConstraints;

  // The signature is re-parsed from source, which may spell the enum and
  // union keywords either way; the deprecation warning is the stmt parser's
  // to emit.
  Token::Kind keyword =
      structOp.isUnion()
          ? (p.getToken().is(Token::kw_union) ? Token::kw_union
                                              : Token::kw___union)
      : structOp.isEnum() ? (p.getToken().is(Token::kw_enum) ? Token::kw_enum
                                                             : Token::kw___enum)
                          : Token::kw_struct;
  if (p.parseToken(keyword, "internal error: checked by stmt parser") ||
      p.parseIdentifier("internal error: checked by stmt parser",
                        &identifierLoc) ||
      parsedParams.parseParametersIfPresent(p, ArgListKind::kParamList))
    return failure();
  // The location to insert a conformance list to a struct that has none (for
  // generating fix-its).
  SMLoc conformanceListLoc = p.getToken().getLoc();
  bool hasConformanceParens = p.getToken().is(Token::l_paren);
  if (parseOptionalConformanceListSyntax(
          p, parsedConformances, sigDecl.getIndentation(),
          /*allowConformanceConstraints=*/true) ||
      parsedParams.parseTrailingConstraintsIfPresent(
          p, sigDecl.getIndentation()) ||
      p.parseToken(Token::colon, structOp.isEnum()
                                     ? "expected ':' in enum definition"
                                 : structOp.isUnion()
                                     ? "expected ':' in union definition"
                                     : "expected ':' in struct definition") ||
      isErroneous())
    return failure();

  // Type-check parameters before resolving the conformance list so parameter
  // declarations are in scope for conformance-list constraint emission.
  std::optional<TypeCheckedParamList> paramSignatureOrError =
      TypeCheckedParamList::create(parsedParams, sigDecl);
  if (!paramSignatureOrError.has_value())
    return failure();
  TypeCheckedParamList &paramSignature = *paramSignatureOrError;

  DenseSet<TraitSymbolAttr> explicitTraits;
  {
    DenseSet<TraitSymbolAttr> immediateParents; // unused.
    if (resolveConformanceList(parsedConformances, sigDecl, *this, shared,
                               immediateParents, &parsedConstraints,
                               &explicitTraits))
      return failure();
  }

  paramSignature.emitBodyConstraints();

  // Look up traits the compiler unconditionally injects into every struct.
  // These lookups are reused below both for constraint building (to skip
  // propagated constraints) and for the actual injection into parentTraits,
  // so the trait names are stated only once here.
  ASTDecl *anyTypeDecl = shared.lookupBuiltinTrait("AnyType", getLoc());
  ASTDecl *implicitDelDecl = shared.lookupBuiltinTrait("Deinitable", getLoc());
  ASTDecl *movableDecl = shared.lookupBuiltinTrait("Movable", getLoc());

  DenseSet<TraitSymbolAttr> compilerInjectedTraits;
  if (anyTypeDecl)
    compilerInjectedTraits.insert(
        TraitSymbolAttr::get(anyTypeDecl->getSymbolRef()));
  if (implicitDelDecl)
    compilerInjectedTraits.insert(
        TraitSymbolAttr::get(implicitDelDecl->getSymbolRef()));
  if (movableDecl)
    compilerInjectedTraits.insert(
        TraitSymbolAttr::get(movableDecl->getSymbolRef()));
  SmallVector<TraitSymbolAttr> enumValueTraits;
  if (structOp.isEnum()) {
    // The traits the enum opts out of with `not` or makes conditional with
    // `where`.
    DenseSet<TraitSymbolAttr> conditionalTraits;
    for (const ParsedTraitConstraint &constraint : parsedConstraints)
      if (constraint.isExplicit &&
          !isTriviallyTrueConstraint(constraint.constraint))
        conditionalTraits.insert(constraint.traitSymbol);
    // An enum conforms to each of these traits unless it opts out of the trait
    // or a trait it refines, or makes one of them conditional. So
    // `not Deinitable` drops only TrivialRegisterPassable, and `not Copyable`
    // also drops ImplicitlyCopyable.
    for (StringRef name :
         {"Copyable", "ImplicitlyCopyable", "RegisterPassable", "Equatable",
          "Hashable", "TrivialRegisterPassable"}) {
      TraitType trait = shared.lookupBuiltinTraitType(name, getLoc());
      if (!trait)
        return failure();
      if (llvm::any_of(trait.getSymbols(), [&](TraitSymbolAttr symbol) {
            return conditionalTraits.contains(symbol);
          }))
        continue;
      for (TraitSymbolAttr symbol : trait.getSymbols()) {
        if (!llvm::is_contained(enumValueTraits, symbol))
          enumValueTraits.push_back(symbol);
        compilerInjectedTraits.insert(symbol);
      }
    }
  }
  // Build the final constraint map from the parsed constraints.
  DenseMap<TraitSymbolAttr, ConstraintAttr> traitConstraints;
  if (failed(buildTraitConstraintsMap(parsedConstraints, explicitTraits,
                                      compilerInjectedTraits, traitConstraints,
                                      shared)))
    setErroneous();

  auto paramsArrayAttr =
      ParamDeclArrayAttr::get(getContext(), paramSignature.paramDeclAttrs);
  auto sig = TypeSignatureType::remapToSignature(
      silenceErrors(resolver.getContext()), paramsArrayAttr,
      paramSignature.getParamListAttr());
  assert(sig && "could not remap signature");
  structOp.setParamsAttr(paramsArrayAttr);
  structOp.setSignature(sig);

  SmallVector<TraitSymbolAttr> traitConformed;
  if (auto *inheritedFrom = getTraitConformanceLineage())
    for (auto [symbol, _] : *inheritedFrom)
      traitConformed.push_back(symbol);

  // Make every nominal struct type inherit from `AnyType`.
  if (anyTypeDecl)
    traitConformed.push_back(TraitSymbolAttr::get(anyTypeDecl->getSymbolRef()));

  // Make every nominal struct type inherit from `Deinitable` and
  // `Movable`. May be overridden / narrowed by explicit conditional `where`
  // conformance.
  if (implicitDelDecl)
    traitConformed.push_back(
        TraitSymbolAttr::get(implicitDelDecl->getSymbolRef()));
  if (movableDecl)
    traitConformed.push_back(TraitSymbolAttr::get(movableDecl->getSymbolRef()));
  llvm::append_range(traitConformed, enumValueTraits);

  // An enum conforms to `__Enum`, which refines `EnumLike` with defaults that
  // read `__enum_storage`; body resolution adds that field. A union conforms to
  // `__Union`, whose defaults read `__union_storage`.
  if (structOp.isEnumOrUnion()) {
    StringRef supportTrait = structOp.isEnum() ? "__Enum" : "__Union";
    ASTDecl *supportDecl =
        lookupEnumSupportDecl(shared, supportTrait, getLoc());
    auto *traitDecl = dyn_cast_if_present<TraitASTDecl>(supportDecl);
    if (supportDecl && !traitDecl)
      shared.emitError(getLoc()) << "internal error: '" << supportTrait
                                 << "' in 'std.builtin._enum' must be a trait";
    if (!traitDecl) {
      setErroneous();
      return failure();
    }
    traitConformed.push_back(TraitSymbolAttr::get(traitDecl->getSymbolRef()));
  }

  // Compute the struct's self type.
  setSelfType(computeSelfType());

  // Structs are memory-only unless they opt-in to being passed in registers.
  structOp.setConvention(TypeConvention::MemoryOnly);

  // Now that we have the basic struct set up, process signature decorators.
  Decorators(*this).applySignatureDecorators(
      decoratorExprs, [&](ExprNode *decorator) {
        return processStructSignatureDecorator(decorator, structOp, shared,
                                               sigDecl);
      });

  // Propagate signature errors and decls.
  takeDecls(sigDecl);
  setParamDecls(paramSignature.paramASTDecls);

  // Capture the location of the `@explicit_destroy` decorator for more
  // accurate diagnostics later.
  std::optional<std::tuple<std::string, SMLoc>> linearTypeErrorMsg;
  const CallNode *explicitDestroyDecoratorNode = nullptr;
  for (auto decoratorExpr : decoratorExprs) {
    if (auto *callNode = dyn_cast<CallNode>(decoratorExpr.first)) {
      if (auto declRef = dyn_cast<DeclRefNode>(callNode->callee)) {
        if (declRef->spelling == "explicit_destroy") {
          std::string message;
          if (failed(parseExplicitDestroyMessage(shared, callNode, message)))
            return failure();
          linearTypeErrorMsg =
              std::make_tuple(std::move(message), callNode->getLoc());
          explicitDestroyDecoratorNode = callNode;
        }
      }
    }
  }
  bool hasDecoratorMessage =
      linearTypeErrorMsg && !std::get<0>(*linearTypeErrorMsg).empty();
  if (hasDecoratorMessage) {
    structOp.setLinearTypeErrorMsg(
        std::make_optional(llvm::StringRef(std::get<0>(*linearTypeErrorMsg))));
  }

  // The message on a `Deinitable` conformance explains why the struct cannot
  // be deleted implicitly.
  std::optional<ConstraintAttr> declaredDeinitable;
  if (implicitDelDecl) {
    auto it = traitConstraints.find(
        TraitSymbolAttr::get(implicitDelDecl->getSymbolRef()));
    if (it != traitConstraints.end())
      declaredDeinitable = it->second;
  }
  if (StringAttr reason = declaredDeinitable ? declaredDeinitable->getMessage()
                                             : StringAttr()) {
    if (hasDecoratorMessage) {
      MojoInflightDiag diag =
          shared.emitError(std::get<1>(*linearTypeErrorMsg));
      diag << "@explicit_destroy and the 'Deinitable' opt-out both give a "
              "message; remove '@explicit_destroy'";
      diag.attachNote(declaredDeinitable->getLoc())
          << "opt-out message written here";
      setErroneous();
      return failure();
    }
    structOp.setLinearTypeErrorMsg(reason.getValue());
  }

  // Build canonical trait with constraints for conditional conformance.
  SmallVector<ConstraintAttr> constraintsArray =
      canonicalizeTraitSymbolsAndConstraints(shared, traitConformed,
                                             traitConstraints);
  if (failed(checkAtMostOneClosureTrait(shared, traitConformed, identifierLoc)))
    setErroneous();
  structOp.setCanonicalTrait(
      TraitType::get(getContext(), traitConformed, constraintsArray));

  // Always generate SourceName for structs (even on non-debug builds).
  structOp.setSourceNameAttr(shared.getSourceName(structOp));

  if (std::optional<ConstraintAttr> deinitableConstraint =
          getOp().getConformanceCondition("Deinitable")) {
    if (isTriviallyTrueConstraint(*deinitableConstraint)) {
      // Unconditional Deinitable cannot be combined with
      // @explicit_destroy.
      if (linearTypeErrorMsg) {
        auto diag = shared.emitError(std::get<1>(*linearTypeErrorMsg))
                    << "@explicit_destroy is not valid on `struct` with "
                       "unconditional conformance to `Deinitable`";
        diag.attachNote(getLoc()) << "Add a `not Deinitable` conformance or "
                                     "remove `@explicit_destroy`";
        // Teach the user to move the message onto a `not Deinitable` entry.
        std::string optOut =
            "not Deinitable else " +
            getExplicitDestroyMessageSource(explicitDestroyDecoratorNode);
        if (!findDeinitableEntry(parsedConformances)) {
          if (!parsedConformances.empty()) {
            diag.addFixIt(
                removeExplicitDestroyDecorator(explicitDestroyDecoratorNode));
            diag.addFixIt(FixIt::insertBeforeToken(
                parsedConformances.front().loc, optOut + ", "));
          } else if (!hasConformanceParens) {
            // Insert right after the previous token, not before the `:` or
            // `where` that follows, to avoid leaving a space before `(`.
            const char *insertAt = conformanceListLoc.getPointer();
            while (llvm::isSpace(insertAt[-1]))
              --insertAt;
            SMLoc loc = SMLoc::getFromPointer(insertAt);
            diag.addFixIt(
                removeExplicitDestroyDecorator(explicitDestroyDecoratorNode));
            diag.addFixIt(
                FixIt(SourceRange::getByteLevel(loc, loc), "(" + optOut + ")"));
          }
        }
        setErroneous();
        return failure();
      }
    }
  }

  // Reaching here with the decorator means the struct explicitly mentions
  // `Deinitable` in its conformance list.
  if (explicitDestroyDecoratorNode && declaredDeinitable)
    emitExplicitDestroyDeprecation(
        shared, explicitDestroyDecoratorNode, std::get<0>(*linearTypeErrorMsg),
        *declaredDeinitable, findDeinitableEntry(parsedConformances));

  // Make the decl as signature resolved before we check rp conformance.
  resolvedness = DeclResolvedness::signature;

  // Only set the convention for unconditional RP conformance. Conditional RP
  // leaves the struct as MemoryOnly at declaration time; the parametric
  // isMemoryOnly bit resolves per-instantiation during lowering.
  if (std::optional<ConstraintAttr> rpConstraint =
          getOp().getConformanceCondition("RegisterPassable")) {
    if (isTriviallyTrueConstraint(*rpConstraint)) {
      structOp.setConvention(TypeConvention::RegisterPassable);
    } else {
      structOp.setRegisterPassableConstraintAttr(*rpConstraint);
    }
  }

  // TrivialRegisterPassable conforms to RegisterPassable, so should set this
  // after setting RegisterPassable.
  if (std::optional<ConstraintAttr> trpConstraint =
          getOp().getConformanceCondition("TrivialRegisterPassable")) {
    // Check for unsupported conditional conformance to TrivialRegisterPassable.
    if (!isTriviallyTrueConstraint(*trpConstraint)) {
      shared.emitError(trpConstraint->getLoc())
          << "conditional conformance to 'TrivialRegisterPassable' is "
             "not supported";
      setErroneous();
      return failure();
    }
    structOp.setConvention(TypeConvention::RegisterPassableTrivial);
  }

  shared.notifyListenerOnStructDecl(*this, identifierLoc);
  return success();
}

/// Find the copy or move initializer, resolving only plausible overloads.
///
/// Struct body resolution calls this when deciding whether to synthesize copy
/// and move initializers. Leave unrelated member signatures unresolved so the
/// struct body does not force work that only a later use needs.
static FnOp lookupSpecialInit(StructASTDecl &structDecl,
                              SpecialFunctionKind specialKind) {
  auto &shared = structDecl.getShared();
  for (ASTDecl *candidate : structDecl.lookupInCurrentScope("__init__")) {
    auto *defDecl = dyn_cast<DefASTDecl>(candidate);
    if (!defDecl || !defDecl->mayBeSpecialInitializer())
      continue;

    // Resolving an unrelated overload here can trigger a false cycle if its
    // signature depends on a member of the struct whose body is being resolved.
    if (failed(shared.getDeclResolver().resolveSignature(*defDecl,
                                                         defDecl->getLoc())))
      continue;
    FnOp func = defDecl->getOp();

    // Found it.
    if (func.getSpecialFunctionKind() == specialKind)
      return func;
  }
  return {};
}

/// Find a handwritten initializer that conflicts with `fieldwise`, the
/// declaration added by `@fieldwise_init`. Return null if none matches, or
/// failure if a candidate's signature cannot be resolved.
static FnOp findFieldwiseInit(DefASTDecl &fieldwise, StructASTDecl &structDecl,
                              ArrayRef<StructFieldASTDecl *> fields,
                              size_t keywordOnlyStart) {
  auto &shared = structDecl.getShared();
  // We use resolveTarget=false to avoid resolving the signature of the
  // @fieldwise_init initializer, which is already being resolved.
  LookupResult lookup = shared.lookupAndResolveDecl(
      "__init__", fieldwise.getLoc(), structDecl, /*searchParentScopes=*/false,
      /*resolveTarget=*/false);
  if (lookup.isErroneous())
    return {};

  // Resolving a candidate can modify the scope's declaration table.
  for (ASTDecl *declaration : lookup.getIfSuccess()) {
    auto *defDecl = dyn_cast<DefASTDecl>(declaration);
    if (!defDecl || defDecl == &fieldwise)
      continue;
    FnOp op = defDecl->getOp();
    // Inherited defaults are fallback implementations, not explicit inits.
    if (op.isDefaultedTraitFn() || op.getInheritedFrom())
      continue;
    if (failed(shared.getDeclResolver().resolveSignature(*defDecl,
                                                         fieldwise.getLoc())))
      return {};
    auto func = defDecl->getOp();
    auto signature = func.getFuncTypeGenerator();
    ArrayRef<Type> inputTypes = signature.getArguments();
    ArrayRef<ArgConvention> convs = signature.getArgConventions();
    // Ignore the result slot and error result.
    while (!convs.empty() && isResultSlot(convs.back())) {
      inputTypes = inputTypes.drop_back();
      convs = convs.drop_back();
    }
    if (inputTypes.size() != fields.size())
      continue;
    // Skip any kind of var-args.
    if (signature.getBody().getArgListAttrs().hasAnyVarArg())
      continue;

    // Compare the arguments in field order. Keyword-only arguments must
    // also match by name. Unwrap references used to pass borrowed or owned
    // arguments before comparing canonical value types.
    bool isMatch = true;
    for (auto [idx, type, conv, fieldDecl] :
         llvm::enumerate(inputTypes, convs, fields)) {
      StructFieldOp field = fieldDecl->getOp();
      bool isKeywordOnly = signature.getArgListAttrs().getPassingKind(idx) ==
                           PassingKind::KwOnly;
      if (isKeywordOnly != (idx >= keywordOnlyStart) ||
          (isKeywordOnly && signature.getArgName(idx) != field.getNameAttr()) ||
          conv == ArgConvention::Mut) {
        isMatch = false;
        break;
      }
      ASTType argType = RefType::stripRefConvention(type, conv);
      if (!argType.isEqualCanon(field.getType())) {
        isMatch = false;
        break;
      }
    }
    if (isMatch)
      return func;
  }
  return {};
}

/// Finalize the signature of the initializer declared by `@fieldwise_init`.
/// Determine the keyword-only boundary and check implicit conversion
/// constraints and handwritten conflicts before evaluating defaults and
/// publishing the signature. Body resolution emits the field stores later.
static LogicalResult resolveFieldwiseInitSignature(DefASTDecl &decl) {
  auto &structDecl = cast<StructASTDecl>(*decl.getParentDecl());
  auto &shared = decl.getShared();
  SMLoc decoratorLoc = decl.getLoc();
  auto fields = structDecl.getFieldDecls();
  // Positional defaults are valid only at the end of the positional list.
  // If a required field follows a default, put the entire suffix starting
  // at the first default after `*` so the arguments stay in field order.
  size_t firstDefault = fields.size();
  size_t keywordOnlyStart = fields.size();
  for (auto [idx, fieldDecl] : llvm::enumerate(fields)) {
    if (fieldDecl->isErroneous())
      return failure();
    if (fieldDecl->hasDefaultValue())
      firstDefault = std::min(firstDefault, idx);
    else
      keywordOnlyStart = firstDefault;
  }

  if (decl.getOp().isImplicitConversion()) {
    if (fields.size() != 1) {
      return shared.emitError(
          decoratorLoc,
          "@fieldwise_init(\"implicit\") is only valid on structs "
          "with a single field");
    }
  }

  // Don't add one if we already have one.
  if (FnOp init =
          findFieldwiseInit(decl, structDecl, fields, keywordOnlyStart)) {
    auto diag = shared.emitError(decoratorLoc, "'")
                << structDecl.getOp().getSymName()
                << "' has an explicitly declared fieldwise initializer";
    diag.attachNote(init->getLoc()) << "initializer declared here";
    return failure();
  }

  return StructEmitter(structDecl)
      .synthesizeFieldwiseInitSignature(decl, fields, keywordOnlyStart);
}

void StructDecorators::processFieldwiseInitDecorator(SMLoc loc,
                                                     bool isImplicit) {
  if (hasFieldwiseInit) {
    emitError(loc, "duplicate '@fieldwise_init' decorator");
    return;
  }
  hasFieldwiseInit = true;
  if (structOp.isEnumOrUnion()) {
    emitError(loc, structOp.isUnion()
                       ? "'@fieldwise_init' cannot be applied to a union"
                       : "'@fieldwise_init' cannot be applied to an enum");
    return;
  }
  StructEmitter(structDecl).declareFieldwiseInitializer(loc, isImplicit);
}

void StructDecorators::processTransparentWrapperDecorator(SMLoc decoratorLoc) {
  auto fieldsRange = structOp.getFieldDecls();
  if (std::distance(fieldsRange.begin(), fieldsRange.end()) != 1) {
    emitError(decoratorLoc, "@__transparent_wrapper is only valid on structs "
                            "with a single field");
    return;
  }
  if (structOp.getMinAlignmentAttr()) {
    emitError(decoratorLoc,
              "@__transparent_wrapper is not valid on a struct with @align");
    return;
  }
  // The memory-only flag of a struct does not stay on its field type, so a
  // memory-only struct must stay a struct.
  if (!structOp.isRegisterPassable()) {
    emitError(decoratorLoc,
              "@__transparent_wrapper is only valid on structs that "
              "unconditionally conform to 'RegisterPassable'");
    return;
  }
  structOp.setTransparentWrapper(true);
}

LogicalResult StructDecorators::processBodyDecorator(ExprNode *decorator) {
  if (auto declRef = dyn_cast<DeclRefNode>(decorator)) {
    if (declRef->spelling == "fieldwise_init") {
      processFieldwiseInitDecorator(decorator->getRangeStart(),
                                    /*isImplicit=*/false);
      return success();
    }
    if (declRef->spelling == "explicit_destroy") {
      emitExplicitDestroyRequiresArgError(shared, declRef->getLoc(),
                                          structDecl);
      structDecl.setErroneous();
      return failure();
    }
    if (declRef->spelling == "__transparent_wrapper") {
      processTransparentWrapperDecorator(decorator->getRangeStart());
      return success();
    }
  }
  if (isAnnotationDecorator(decorator)) {
    if (const CallNode *annotation = matchAnnotationDecorator(decorator))
      applyAnnotationDecorator(annotation, structOp);
    return success();
  }
  if (auto callNode = dyn_cast<CallNode>(decorator)) {
    if (auto declRef = dyn_cast<DeclRefNode>(callNode->callee)) {
      if (declRef->spelling == "explicit_destroy")
        return success();

      if (declRef->spelling == "fieldwise_init") {
        if (callNode->operands.size() != 1 ||
            !isa<StringLiteralNode>(callNode->operands.front().expr) ||
            cast<StringLiteralNode>(callNode->operands.front().expr)
                    ->getValue() != "implicit")
          emitError(decorator->getRangeStart(),
                    "@fieldwise_init only allows an \"implicit\" argument");
        processFieldwiseInitDecorator(decorator->getRangeStart(),
                                      /*isImplicit=*/true);
        return success();
      }
    }
  }
  return failure();
}

/// Check the field requirements of a register-passable struct.
static void
checkRegisterPassableFields(StructASTDecl &structDecl,
                            ArrayRef<StructFieldASTDecl *> structFields) {
  StructDeclOp structOp = structDecl.getOp();
  SharedState &shared = structDecl.getShared();
  // A union has one field, its `__UnionStorage`. That struct conforms to
  // RegisterPassable when every payload type does, but it cannot conform to
  // TrivialRegisterPassable, because that conformance cannot be conditional.
  // So for a TrivialRegisterPassable union, the check below asks only that the
  // field is RegisterPassable. `EnumCaseASTDecl::resolveSignature` checks each
  // payload type against TrivialRegisterPassable instead.
  bool requiresTrivial =
      !structOp.isUnion() &&
      structOp.getConformanceCondition("TrivialRegisterPassable");
  for (StructFieldASTDecl *fieldDecl : structFields) {
    StructFieldOp fieldOp = fieldDecl->getOp();
    ASTType fieldType = fieldOp.getType();

    // Register-passable structs may only contain register-passable stored
    // values.
    // TODO(traits): We need to type constrain mlirtype parameters to being
    // register-only types to support things like this correctly:
    //  struct P[T: mlirtype]:
    //    var storage : T
    SMLoc loc = fieldDecl->getLoc();
    bool conforms = fieldType.isRegisterPassable(loc, shared);

    // If we are checking for TrivialRegisterPassable, make sure all the fields
    // conform or are raw MLIR types.
    if (requiresTrivial && fieldType.getDecl(shared))
      conforms &= fieldType.provenConformsToBuiltinTrait(
          "TrivialRegisterPassable", loc, shared,
          structDecl.getScopeAssumptions());
    if (!conforms) {
      StringRef requiredTrait =
          requiresTrivial ? "TrivialRegisterPassable" : "RegisterPassable";

      auto diag = shared.emitError(structOp.getLoc())
                  << "all members of '" << requiredTrait
                  << "' struct must themselves be '" << requiredTrait << "'";
      diag.attachNote(fieldDecl->getLoc())
          << fieldOp.getNameAttr() << " declared with type " << fieldType;

      // We cannot support IRGen'ing references to this type, since it will
      // break invariant about being register passable without being composed
      // of such types.
      structDecl.setErroneous();
      return;
    }
  }
}

LogicalResult EnumCaseASTDecl::resolveAndCheckRedefinition(
    EnumCaseASTDecl *previousDefinition) {
  EnumCaseOp caseOp = getOp();
  if (previousDefinition) {
    auto diag = shared.emitError(getLoc())
                << "invalid redefinition of '" << caseOp.getName() << "'";
    diag.attachNote(previousDefinition->getLoc()) << "previous definition here";
  }
  // A case whose name is taken, by an earlier case or by a member, does not
  // declare a case.
  if (previousDefinition ||
      failed(checkEnumCaseName(getEnumDecl(), caseOp.getName(), getLoc()))) {
    caseOp.erase();
    setErroneous();
    resolvedness = DeclResolvedness::body;
    shared.getDeclResolver().eraseDecl(*this);
    return failure();
  }
  return shared.getDeclResolver().resolveSignature(*this, getLoc());
}

/// Returns the traits each payload type of a non-trivial union must conform to
/// when the union does: Deinitable, Movable, Copyable and ImplicitlyCopyable,
/// as for a struct's field. A hand-written deinitializer, move constructor or
/// copy constructor removes the requirement for the traits it implements, so
/// call it before the union's special members are synthesized.
static SmallVector<StringRef, 4>
getTraitsRequiredOfUnionPayloads(StructASTDecl &unionDecl) {
  SmallVector<StringRef, 4> traits;
  StructDeclOp unionOp = unionDecl.getOp();
  if (!unionOp.isUnion() ||
      unionOp.getConformanceCondition("TrivialRegisterPassable"))
    return traits;
  SharedState &shared = unionDecl.getShared();
  if (!shared.typeHasMember(unionDecl, "__deinit__", unionDecl.getLoc()))
    traits.push_back("Deinitable");
  if (!lookupSpecialInit(unionDecl, SpecialFunctionKind::kMoveCtor))
    traits.push_back("Movable");
  if (!lookupSpecialInit(unionDecl, SpecialFunctionKind::kCopyCtor))
    traits.append({"Copyable", "ImplicitlyCopyable"});
  return traits;
}

/// Checks that each payload type of a union conforms to each of
/// `traitsRequiredOfPayloads` that the union conforms to. Call it after the
/// union's conformance tables exist: a payload type can contain the union, as
/// `ArcPointer[Self]` does, and its conformance then depends on the union's.
static LogicalResult
checkUnionPayloadConformances(StructASTDecl &unionDecl,
                              ArrayRef<EnumCaseASTDecl *> caseDecls,
                              ArrayRef<StringRef> traitsRequiredOfPayloads) {
  SharedState &shared = unionDecl.getShared();
  StructDeclOp unionOp = unionDecl.getOp();
  SmallVector<std::pair<StringRef, TypedAttr>, 4> payloadRequirements;
  for (StringRef traitName : traitsRequiredOfPayloads) {
    std::optional<ConstraintAttr> whereClauseForTrait =
        unionOp.getConformanceCondition(traitName);
    if (!whereClauseForTrait)
      continue;
    TypedAttr assumptions = unionDecl.getScopeAssumptions();
    if (!isTriviallyTrueConstraint(*whereClauseForTrait))
      assumptions = conjoinAssumptions(
          assumptions, buildAssumptions(ArrayRef(*whereClauseForTrait),
                                        unionDecl.getContext()));
    payloadRequirements.push_back({traitName, assumptions});
  }

  bool hasBadPayload = false;
  for (EnumCaseASTDecl *caseDecl : caseDecls) {
    if (caseDecl->isErroneous())
      continue;
    EnumCaseOp caseOp = caseDecl->getOp();
    ArrayAttr payloadTypes = caseOp.getPayloadTypesAttr();
    if (!payloadTypes)
      continue;
    for (Type payloadType : payloadTypes.getAsValueRange<TypeAttr>()) {
      ASTType type(payloadType);
      for (auto &[traitName, assumptions] : payloadRequirements) {
        if (type.conformsToBuiltinTrait(traitName, caseDecl->getLoc(), shared,
                                        assumptions)
                .first.isTrue())
          continue;
        shared.emitError(caseDecl->getLoc())
            << "case '" << caseOp.getName() << "' has non-'" << traitName
            << "' payload type " << type;
        hasBadPayload = true;
        break;
      }
    }
  }
  return failure(hasBadPayload);
}

LogicalResult StructASTDecl::resolveBody(Lexer &lexer) {
  auto &resolver = shared.getDeclResolver();
  StructDeclOp structOp = getOp();
  // If the type lacks the triviality flag of a special function, synthesize it
  // to unresolved.
  auto synthesizeTrivialFlagIfNeeded = [&](SpecialFunctionKind kind) {
    StringRef flagName = SpecialFunctionInfo::getIsTrivialFlagName(kind);
    if (!shared.typeHasMember(*this, flagName, getLoc()))
      StructEmitter(*this).synthesizeUnresolvedAlias(flagName);
  };

  // Push the debug scope for this struct if necessary so that nested operations
  // have proper debug info.
  DebugInfo::DIBuilder::ScopeGuard diScopeGuard;
  if (shared.diBuilder)
    diScopeGuard = shared.diBuilder->pushScopeGuard(structOp.getLocScope());

  // Parse the body of the struct, which will give us all the methods and
  // fields, but without resolving their signatures or bodies.
  size_t firstBodyDecl = resolver.parsedDeclList.size();
  if (ParserBase(shared, lexer).parseSuite(*this))
    return failure();

  // An enum's or union's cases are unlisted, so collect them from the decls
  // the body created.
  SmallVector<EnumCaseASTDecl *> caseDecls;
  if (structOp.isEnumOrUnion())
    for (ASTDecl *decl :
         ArrayRef(resolver.parsedDeclList).drop_front(firstBodyDecl))
      if (decl->getParentDecl() == this)
        if (auto *caseDecl = dyn_cast<EnumCaseASTDecl>(decl))
          caseDecls.push_back(caseDecl);

  // At this point, we have to mark the struct as body resolved... for very
  // unfortunate reasons. The issue is that we need nested declarations (e.g.
  // struct fields) to be able to do unqualified name lookups from within the
  // struct body:
  //
  //    struct S:
  //       var x : Int  # Must look up 'Int', it isn't a param of 'S'.
  //
  // To support this, we mark the struct as body resolved at this point, even
  // though we don't even know what all the decls are within it - we're about to
  // synthesize new members etc, which means it definitely isn't body resolved
  // here.  This is a phase ordering and a modeling problem with ASTDecl - we
  // could add a new resolvedness level for this (between signature and body
  // resolved indicating that we can name lookup through it?).
  resolvedness = DeclResolvedness::body;

  // This collects all the resolved struct fields. Now that the body is
  // parsed we can check the declared fields for extra invariants.
  bool hasBadMember = false;
  SmallVector<StructFieldASTDecl *> structFields;

  // Resolve an enum's or union's cases first: synthesis adds the only field,
  // `__enum_storage` for an enum or `__union_storage` for a union, so the loop
  // below finds it as it finds a struct's declared fields and collects it into
  // `structFields`.
  llvm::SmallDenseMap<StringAttr, EnumCaseASTDecl *, 8> firstCaseByName;
  for (EnumCaseASTDecl *caseDecl : caseDecls) {
    auto [previous, inserted] =
        firstCaseByName.try_emplace(caseDecl->getOp().getNameAttr(), caseDecl);
    if (failed(caseDecl->resolveAndCheckRedefinition(
            inserted ? nullptr : previous->second)))
      hasBadMember = true;
  }
  SmallVector<StringRef, 4> traitsRequiredOfPayloads =
      getTraitsRequiredOfUnionPayloads(*this);
  if (structOp.isEnumOrUnion() &&
      failed(StructEmitter(*this).synthesizeEnumMembers()))
    hasBadMember = true;

  // Synthesize the special members before resolving any field: a field type
  // can reach back into this struct and expect to find them.

  // Determine if there is an explicit conformance to Deinitable.
  std::optional<ConstraintAttr> deinitableConstraint =
      getOp().getConformanceCondition("Deinitable");
  DefASTDecl *synthesizedDtorDecl = nullptr;
  if (deinitableConstraint) {
    // Synthesize an empty __deinit__ when the type conforms to
    // Deinitable
    // ([mojo-lang] Accept '__deinit__' as the canonical destructor spelling)
    // Deinitable but has no explicit destructor. Its fields are checked once
    // they are resolved, below.
    if (!shared.typeHasMember(*this, "__deinit__", getLoc()))
      synthesizedDtorDecl =
          StructEmitter(*this).synthesizeEmptyDtorStub(*deinitableConstraint);

    // If the structure conforms to "Deinitable", we populate the
    // trivial flag.
    synthesizeTrivialFlagIfNeeded(SpecialFunctionKind::kDeinit);
  }

  // If the struct conforms to well-known traits but doesn't have explicit
  // implementations of the corresponding methods, add signatures for them.
  // These can all be synthesized without resolving the members.
  SmallVector<FnOp, 3> synthesizedSpecialFns;
  if (synthesizedDtorDecl)
    synthesizedSpecialFns.push_back(synthesizedDtorDecl->getOp());

  if (std::optional<ConstraintAttr> movableConstraint =
          getOp().getConformanceCondition("Movable")) {
    FnOp moveFn = lookupSpecialInit(*this, SpecialFunctionKind::kMoveCtor);
    if (!moveFn) {
      moveFn = StructEmitter(*this).synthesizeEmptyMoveOrCopyInit(
          /*isMove=*/true, *movableConstraint);
      synthesizedSpecialFns.push_back(moveFn);
    }
    if (moveFn) {
      synthesizeTrivialFlagIfNeeded(SpecialFunctionKind::kMoveCtor);
      structOp.setMoveInitAttr(
          moveFn.getBoundSymbolRef(shared.getEvaluationContext()));
    }
  }
  if (std::optional<ConstraintAttr> copyableConstraint =
          getOp().getConformanceCondition("Copyable")) {
    FnOp copyFn = lookupSpecialInit(*this, SpecialFunctionKind::kCopyCtor);
    if (!copyFn) {
      copyFn = StructEmitter(*this).synthesizeEmptyMoveOrCopyInit(
          /*isMove=*/false, *copyableConstraint);
      synthesizedSpecialFns.push_back(copyFn);
    }
    if (copyFn) {
      synthesizeTrivialFlagIfNeeded(SpecialFunctionKind::kCopyCtor);
      structOp.setCopyInitAttr(
          copyFn.getBoundSymbolRef(shared.getEvaluationContext()));
    }
  }

  // Iterate over all the parsed decls.  in general these won't be signature
  // resolved, and we don't want to resolve functions.  We do need to resolve
  // struct fields signatures to understand their type.
  for (std::pair<StringAttr, TinyPtrVector<ASTDecl *>> decls :
       getDeclsInScope()) {
    for (ASTDecl *decl : decls.second) {
      if (auto *fieldDecl = dyn_cast<StructFieldASTDecl>(decl)) {
        if (failed(resolver.resolveSignature(*decl, decl->getLoc()))) {
          hasBadMember = true;
          continue;
        }
        structFields.push_back(fieldDecl);
      }
    }
  }

  // If the struct is RegisterPassable, check invariants imposed by it before
  // checking other decorators.  This ensures that we reject invalid
  // RegisterPassable types before processing them.
  if (structOp.isRegisterPassable())
    checkRegisterPassableFields(*this, structFields);

  // With a bad member, body resolution ends here: for a struct with body
  // decorators, which assume a valid body; for an enum or union, whose
  // synthesis was skipped or failed. The declaration is marked erroneous, so
  // its uses report nothing further.
  if (hasBadMember &&
      (structOp.isEnumOrUnion() || !getBodyDecorators().empty())) {
    setErroneous();
    return failure();
  }

  if (isErroneous())
    return success();

  // Emit empty conformance tables.
  ImplicitLocOpBuilder b = ImplicitLocOpBuilder::atBlockEnd(
      structOp.getLoc(), &structOp.getFields().front());
  TraitType canonicalTrait = structOp.getCanonicalTrait();
  ArrayRef<TraitSymbolAttr> symbols = canonicalTrait.getSymbols();
  // Constraints array is either empty (all unconditional) or parallel with
  // symbols.
  ArrayRef<ConstraintAttr> constraints = canonicalTrait.getConstraints();
  bool hasConstraints = !constraints.empty();
  ArrayRef<ConstraintAttr> bodyConstraints =
      structOp.getSignature().getParamListAttrs().getBodyConstraints();
  IndexRefRemapper remapper(structOp.getParamsAttr());
  for (auto [i, parent] : llvm::enumerate(symbols)) {
    // A conformance whose condition the struct's own where-clause precludes is
    // an opt-out.
    if (hasConstraints && !bodyConstraints.empty() &&
        isPropositionPrecluded(
            remapper.replace(constraints[i].getProposition()),
            buildAssumptions(bodyConstraints, structOp.getContext())))
      continue;

    TraitSymbolAttr traitSymbol = parent;
    StringAttr name = traitSymbol.getFlattenedName();
    auto &parentDecl =
        cast<TraitASTDecl>(resolver.getDeclForTypeSymbol(parent.getSymbol()));
    TraitSymbolArrayAttr immediateParents =
        parentDecl.getOp().getImmediateParentsAttr();
    // Use 3-arg builder for unconditional conformance, 4-arg for conditional.
    ConformanceOp witnessTable =
        hasConstraints
            ? ConformanceOp::create(b, traitSymbol, immediateParents,
                                    constraints[i])
            : ConformanceOp::create(b, traitSymbol, immediateParents);
    witnessTable.getBody().push_back(new Block());
    auto &decl = cast<ConformanceASTDecl>(
        resolver.addDecl(witnessTable, getLoc(), name, this, {}, {}, -1));
    decl.resolvedness = DeclResolvedness::signature;
    // Conformances are always created as signature-resolved because there's no
    // less-resolved state for it (see CALROC for more).

    // Make sure the trait decl has been body resolved so we can check if
    // any methods provide implementations.
    if (failed(resolver.resolveBody(parentDecl, parentDecl.getLoc()))) {
      setErroneous();
      return failure();
    }

    auto isDefaulted = [](auto nestedOp) {
      if constexpr (std::is_same_v<FnOp, decltype(nestedOp)>)
        return nestedOp.isDefaultedTraitFn();
      else if constexpr (std::is_same_v<AliasDeclOp, decltype(nestedOp)>)
        return nestedOp.isDefaultedAssociatedAlias();
      return false;
    };

    auto insertDefaultDecl = [&](auto newOp, StringAttr childName,
                                 ASTDecl *childDecl) -> LogicalResult {
      if (!isDefaulted(newOp))
        return success();

      if constexpr (std::is_same_v<AliasDeclOp, decltype(newOp)>) {
        // Since we do not allow alias to be overloaded, we can at
        // most insert one defaulted alias per name into the
        // struct (if there is no user-provided one already) or it
        // will lead to redefinition error. If there are multiple
        // defaulted alias with the same name, raise an error.
        for (ASTDecl *existingDecl : lookupInCurrentScope(childName)) {
          auto *existingAliasDecl = dyn_cast<AliasASTDecl>(existingDecl);
          if (existingAliasDecl &&
              existingAliasDecl->getOp().isDefaultedAssociatedAlias()) {
            AliasDeclOp existingAlias = existingAliasDecl->getOp();

            SymbolRefAttr currentTraitRef = getFullyResolvedSymbolRef(
                existingAlias->getParentOfType<TraitDeclOp>());

            StringRef currentTraitName = currentTraitRef.getLeafReference();
            StringRef otherTraitName =
                childDecl->getParentDecl()->getSymbolRef().getLeafReference();

            // There are multiple default associated aliases with
            // the same name. Raise an error.
            auto diag = shared.emitError(getLoc())
                        << "trait member '"
                        << existingAlias.getDeclName().getValue()
                        << "' has conflicting default implementations in "
                        << otherTraitName << " and " << currentTraitName
                        << "; you must implement it manually";

            diag.attachNote(existingDecl->getLoc())
                << "original default implementation from trait "
                << currentTraitName << " here";

            diag.attachNote(newOp.getLoc())
                << "conflicting implementation from trait " << otherTraitName
                << " here";

            setErroneous();
            return failure();
          }
          // This is a user provided alias, which shadows the
          // default value.
          return success();
        }
      }

      // Register the inherited default in the struct's scope now, but let
      // its AST declaration share the operation owned by the trait. A
      // function stub with an `inheritedFrom` reference would need the trait
      // method's mangled symbol, which is not available until its signature
      // is resolved. Forcing that here can introduce a resolution cycle.
      //
      // When the struct member's signature is needed, resolve the conformance
      // and its witness to create the struct's own operation.
      auto &decl = resolver.addDecl(newOp, childDecl->getLoc(), childName, this,
                                    LexerCursor(), LexerCursor(), -1);
      decl.resolvedness = DeclResolvedness::unparsed;
      return success();
    };

    StructEmitter emitter(*this);
    SmallVector<std::pair<FnOp, ASTDecl *>> nonEmptyTraitFns;
    for (auto &[childName, childDecls] : parentDecl.getDeclsInScope()) {
      for (ASTDecl *childDecl : childDecls) {
        LogicalResult result = success();
        if (auto *fnDecl = dyn_cast<DefASTDecl>(childDecl)) {
          result = insertDefaultDecl(fnDecl->getOp(), childName, childDecl);
        } else if (auto *aliasDecl = dyn_cast<AliasASTDecl>(childDecl)) {
          result = insertDefaultDecl(aliasDecl->getOp(), childName, childDecl);
        }
        if (failed(result))
          return failure();
      }
    }
  }

  // We inject synthesized copy/move ctors and destructor before resolving the
  // fields within the struct (because doing so can refer back to them).
  // However, we can't know the accesses() effects of those methods until after
  // we know the types of the fields.  In particular, if all the fields have no
  // nested origin access, then we can infer that for the synthesized member as
  // well.  This is similar to the "is trivial" bits but more limited, and part
  // of the function signature, not a lazily resolved property of an alias.
  //
  // At this point we know the types of the fields, so we can refine the
  // signatures using the access contracts of the fields' lifecycle methods.
  if (!hasBadMember) {
    StructEmitter emitter(*this);
    for (FnOp fn : synthesizedSpecialFns)
      if (fn)
        emitter.refineSynthesizedLifecycleAccess(
            *resolver.getDeclForFuncSymbol(getFullyResolvedSymbolRef(fn)));
  }

  // Decorator expressions can look up the fieldwise initializer, whose typed
  // defaults may need Self's conformances.
  StructDecorators structDecorators(*this);
  Decorators(*this).applyBodyDecorators([&](ExprNode *decorator) {
    return structDecorators.processBodyDecorator(decorator);
  });

  if (isErroneous())
    return success();

  // An enum stores only its discriminant, and an enum or union without cases
  // stores only an empty untagged union, so lowering replaces it with that
  // storage. The conditions are those of `@__transparent_wrapper`.
  bool storesOnlyItsStorage =
      structOp.isEnum() ||
      (structOp.isUnion() && structOp.getFields().getOps<EnumCaseOp>().empty());
  if (storesOnlyItsStorage && structOp.isRegisterPassable() &&
      !structOp.getMinAlignmentAttr())
    structOp.setTransparentWrapper(true);

  // Check the fields and payloads after the conformance tables exist: a field
  // or payload type can contain this struct, as `List[Self]` does, or another
  // struct being resolved, and its conformances then depend on theirs.
  resolver.runOnceNoStructIsResolving(
      [this, caseDecls = std::move(caseDecls),
       traitsRequiredOfPayloads = std::move(traitsRequiredOfPayloads),
       synthesizedDtorDecl, deinitableConstraint] {
        if (isErroneous())
          return;
        // A bad payload leaves the union's synthesized members unusable. The
        // union is not marked erroneous: its conformance tables exist by now,
        // and checks against an erroneous union report more errors.
        if (failed(checkUnionPayloadConformances(*this, caseDecls,
                                                 traitsRequiredOfPayloads)))
          return;
        if (synthesizedDtorDecl)
          StructEmitter(*this).diagnoseNonDeinitableFields(
              *synthesizedDtorDecl, *deinitableConstraint);
      });

  return success();
}

//===----------------------------------------------------------------------===//
// StructFieldDecl implementation
//===----------------------------------------------------------------------===//

/// Parse a field default after `=`. Without a declared type, convert the value
/// to the same materialization target used for an inferred local variable.
static PValue parseFieldDefault(ParserBase &p, StructFieldASTDecl &field,
                                ASTType type = {}) {
  ExprNode *expr = nullptr;
  if (p.parseVarInitExpression(expr, field.getIndentation()))
    return {};

  IREmitter emitter(field.getStructDecl(), EC_FieldInitValue);
  PValue init = emitter.emitExprPValue(expr, EC_FieldInitValue, type);
  if (!init)
    return {};
  // If there was no specified type, the type will be the materializable target
  // of the initializer.
  if (!type)
    if (ASTType target =
            init.getType().getNonmaterializableTarget(emitter.shared))
      init = emitter.emitPValue({init, expr}, EC_FieldInitValue, target);
  // Reject the type if it is not materializable (eg because it returns to a
  // comptime only origin).
  if (!init ||
      failed(emitter.checkMaterializableValue({init, expr}, EC_FieldInitValue)))
    return {};
  return init;
}

/// A stored field requires a type, a default, or both.
LogicalResult StructFieldASTDecl::resolveSignature(Lexer &lexer) {
  StructFieldOp fieldOp = getOp();
  ParserBase p(shared, lexer);
  auto decoratorExprs = p.parseDecorators(*this);

  ASTType type;
  SMLoc identifierLoc;
  p.consumeToken(); // let or var.
  if (p.parseIdentifier("internal error: checked by stmt parser",
                        &identifierLoc))
    return failure();

  TypedAttr initValue;
  if (p.consumeIf(Token::colon)) {
    if (parseType(p, type, getStructDecl(), getIndentation(),
                  TypeStrictness::kConcrete))
      return failure();
    hasDefault = p.getToken().is(Token::equal);
  } else if (p.consumeIf(Token::equal)) {
    // Signature resolving a field that has a default value but not explicitly
    // written type requires us to type check the default value to get its type.
    hasDefault = true;
    // The inferred type is needed before checking the struct's layout and
    // synthesizing members, so resolve this default as part of the signature.
    PValue init = parseFieldDefault(p, *this);
    if (!init)
      return failure();
    type = init.getType();
    initValue = init.get();
  } else {
    p.emitError(identifierLoc,
                "struct field declaration must have a type or an initializer");
    return failure();
  }

  if (sugarIsa<TraitType>(type)) {
    shared.emitError(getLoc())
        << "struct fields do not support trait types; " << type
        << " is a trait, use a concrete type or "
           "compile-time generic";
    return failure();
  }

  fieldOp.setType(type);
  if (initValue)
    fieldOp.setInitValueAttr(initValue);

  // Process field decorators syntactically to avoid recursive scope lookups
  // that can arise when using the IR emitter from within a struct's scope.
  // Currently only @doc_hidden and @__allow_legacy_any_origin_fields are
  // supported on struct fields, plus @__annotation, whose operands are
  // arbitrary comptime expressions. Those are emitted in the struct's scope,
  // which is already name-lookup ready: resolveBody(StructDeclOp) marks it
  // before resolving any field.
  StructDecorators structDecorators(getStructDecl());
  for (auto &[decorator, _] : decoratorExprs) {
    if (auto *declRef = dyn_cast<DeclRefNode>(decorator)) {
      if (declRef->spelling == "doc_hidden") {
        fieldOp.setIsDocHiddenAttr(UnitAttr::get(fieldOp.getContext()));
        continue;
      }
      if (declRef->spelling == "__allow_legacy_any_origin_fields") {
        fieldOp.setAllowLegacyAnyOriginAttr(
            UnitAttr::get(fieldOp.getContext()));
        continue;
      }
    }
    if (isAddressSpaceDecorator(decorator)) {
      shared.emitError(decorator->getLoc(),
                       "struct fields can't have an address space; put "
                       "@__address_space on the 'var' that holds the struct")
          << SourceRange(decorator->getRangeStart(), decorator->getRangeEnd());
      continue;
    }
    if (succeeded(structDecorators.processFieldDecorator(decorator, fieldOp)))
      continue;
    shared.emitError(decorator->getLoc(),
                     "decorators not supported on this statement")
        << SourceRange(decorator->getRangeStart(), decorator->getRangeEnd());
  }

  shared.notifyListenerOnStructFieldDecl(*this, identifierLoc);
  return success();
}

LogicalResult StructFieldASTDecl::resolveBody(Lexer &lexer) {
  StructFieldOp op = getOp();

  // If the field has a default value and a type, the type will have been parsed
  // during signature resolution, but the default value is not.
  if (hasDefault && !op.getInitValueAttr()) {
    ParserBase p(shared, lexer);
    p.consumeToken(Token::equal);
    PValue init = parseFieldDefault(p, *this, op.getType());
    if (!init) {
      setErroneous();
      return failure();
    }
    op.setInitValueAttr(init.get());
  }

  // Perform additional semantic analysis of the fields. Erasing an AnyOrigin is
  // not allowed because Mojo won't know that the enclosing struct contains it,
  // and therefore won't do lifetime extension.
  //
  // Fields explicitly annotated with @__allow_legacy_any_origin_fields opt out
  // of this check: the author takes responsibility for keeping the referenced
  // memory alive, since the enclosing struct will not extend its lifetime.
  if (op.getAllowLegacyAnyOrigin())
    return success();

  ASTType fieldType = op.getType();
  if (typeHasAnyOrigin(shared, fieldType)) {
    auto diag = shared.emitError(getLoc())
                << "struct fields cannot expose AnyOrigin in their type; "
                << op.getNameAttr().getValue() << " has type " << fieldType;
    diag.attachNote(*this)
        << "consider parameterizing enclosing struct with an Origin";
    diag.attachNote(op.getLoc())
        << "alternatively, use UnsafeUntrackedOrigin if "
           "lifetime is managed explicitly";
    return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// EnumCaseDecl implementation
//===----------------------------------------------------------------------===//

/// union_case ::= "case" identifier
///                "(" [expression ("," expression)* [","]] ")"
/// enum_case ::= "case" identifier
///
/// Every other spelling after `case` is reserved and rejected.
LogicalResult EnumCaseASTDecl::resolveSignature(Lexer &lexer) {
  EnumCaseOp caseOp = getOp();
  StructDeclOp enumOp = getEnumDecl().getOp();
  ParserBase p(shared, lexer);
  size_t stmtIndent = getIndentation();

  // A malformed case declares no case.
  auto removeCase = [&] {
    caseOp.erase();
    setErroneous();
    resolvedness = DeclResolvedness::body;
    shared.getDeclResolver().eraseDecl(*this);
    return failure();
  };
  auto rejectCase = [&](SMLoc loc) {
    p.emitError(loc) << getMalformedCaseMessage(enumOp);
    return removeCase();
  };

  SMLoc nameLoc;
  if (p.parseToken(Token::kw_case, "internal error: checked by stmt parser") ||
      p.parseIdentifier("internal error: checked by stmt parser", &nameLoc))
    return removeCase();

  auto isAtEndOfCase = [&] {
    return p.getToken().isAny(Token::semi, Token::eof) ||
           !p.isTokenInCurrentStatement(stmtIndent);
  };

  if (enumOp.isEnum() && p.getToken().is(Token::l_paren)) {
    p.emitError(p.getToken().getLoc())
        << "enum case '" << caseOp.getName()
        << "' must not have a payload; declare '"
        << enumOp.getDeclName().getValue() << "' with 'union'";
    return removeCase();
  }
  // A union case is a constructor, so it is declared with the parentheses of
  // its argument list even when that is empty.
  if (enumOp.isUnion() && p.getToken().isNot(Token::l_paren)) {
    if (!isAtEndOfCase())
      return rejectCase(p.getToken().getLoc());
    p.emitError(nameLoc) << "union case '" << caseOp.getName()
                         << "' must have parentheses; add '()' for a case "
                            "without a payload"
                         << FixIt::insertAfterToken(nameLoc, "()",
                                                    shared.diags);
    return removeCase();
  }

  SmallVector<ExprNode *, 2> payload;
  if (p.consumeIf(Token::l_paren)) {
    auto parsePayloadType = [&]() -> ParseResult {
      ExprNode *typeExpr = nullptr;
      if (p.parseExpression(typeExpr))
        return failure();
      if (p.getToken().isAny(Token::colon, Token::equal)) {
        p.emitError(typeExpr->getLoc())
            << "labeled payloads in union cases are not supported; use "
               "positional types, e.g. 'case C(T, U)'"
            << typeExpr->getRange();
        return failure();
      }
      payload.push_back(typeExpr);
      return success();
    };
    if (p.getToken().isNot(Token::r_paren) &&
        p.parseCommaSeparatedList(parsePayloadType, {Token::r_paren}))
      return removeCase();
    if (!p.consumeIf(Token::r_paren))
      return rejectCase(p.getTokenLocOrEndOfPreviousLineIfOnNewLine());
  }

  // Reject extraneous tokens after the case.
  if (!isAtEndOfCase())
    return rejectCase(p.getToken().getLoc());

  StructASTDecl &enumDecl = getEnumDecl();

  // Struct synthesis generates the following members for every enum and union,
  // and the copy initializer's triviality flag for a `Copyable` one, but only
  // when no member of that name exists yet. A case's member is generated first,
  // so a case of that name would silently stand in for the generated member;
  // reject it.
  StringRef caseName = caseOp.getName();
  SmallVector<StringRef, 5> structMemberNames = {
      "__init__", "__deinit__",
      SpecialFunctionInfo::getIsTrivialFlagName(SpecialFunctionKind::kDeinit),
      SpecialFunctionInfo::getIsTrivialFlagName(
          SpecialFunctionKind::kMoveCtor)};
  if (enumDecl.getOp().getConformanceCondition("Copyable"))
    structMemberNames.push_back(SpecialFunctionInfo::getIsTrivialFlagName(
        SpecialFunctionKind::kCopyCtor));
  if (llvm::is_contained(structMemberNames,
                         SpecialFunctionInfo::getCanonicalSpelling(caseName))) {
    shared.emitError(getLoc())
        << "invalid redefinition of '" << caseName << "'";
    return failure();
  }
  // A case named like a special method that takes `self` is rejected: the
  // case's member is a static method or a `comptime` value, not an instance
  // method.
  const SpecialFunctionInfo &specialInfo =
      SpecialFunctionInfo::get(SpecialFunctionInfo::lookupKind(caseName));
  if (specialInfo.isInstMethod() && !specialInfo.isImplicitlyStatic()) {
    shared.emitError(getLoc())
        << "case '" << caseName
        << "' must not use the name of a special method that takes 'self'; "
           "rename the case";
    return failure();
  }

  if (enumOp.isEnum()) {
    caseOp.setPayloadTypesAttr(ArrayAttr::get(getContext(), {}));
    return success();
  }

  // A trivial union is copied bit for bit and never destroyed, so each payload
  // type must be TrivialRegisterPassable. A non-trivial union's payload types
  // are checked against its lifecycle traits by
  // `checkUnionPayloadConformances`, once the union's conformance tables exist.
  bool isTrivial = enumDecl.getOp()
                       .getConformanceCondition("TrivialRegisterPassable")
                       .has_value();

  // A RegisterPassable union is passed in registers, payload included, so each
  // payload type must be RegisterPassable too.
  std::optional<TypedAttr> registerPassableAssumptions;
  if (!isTrivial)
    if (std::optional<ConstraintAttr> whereClause =
            enumDecl.getOp().getConformanceCondition("RegisterPassable")) {
      TypedAttr assumptions = enumDecl.getScopeAssumptions();
      if (!isTriviallyTrueConstraint(*whereClause))
        assumptions = conjoinAssumptions(
            assumptions,
            buildAssumptions(ArrayRef(*whereClause), enumDecl.getContext()));
      registerPassableAssumptions = assumptions;
    }

  TraitType movableTrait =
      shared.lookupBuiltinTraitType("Movable", enumDecl.getLoc());
  // Checks whether `asked` conforms to `trait`. Unlike
  // `conformsToBuiltinTrait`, it also answers for a type that is not a struct.
  auto checkBinding = [&](ExprNode *typeExpr, ASTType type, ASTType asked,
                          TraitType trait,
                          StringRef traitName) -> LogicalResult {
    TypedAttr askedValue = TypeParamAttr::get(asked, asked.extractMetaType());
    IREmitter::ImplicitConversionResult result =
        trait ? IREmitter::classifyImplicitConversionWithDetails(
                    {askedValue, typeExpr}, trait, enumDecl,
                    shared.noAssumptions, /*deferralCtx=*/nullptr)
              : IREmitter::ImplicitConversionResult::no({});
    if (result.isYes())
      return success();
    auto diag = shared.emitError(typeExpr->getLoc())
                << "case '" << caseName << "' has ";
    if (asked.mlirType == type.mlirType)
      diag << "non-'" << traitName << "' payload type " << type;
    else
      diag << "payload type " << type << ", which materializes to non-'"
           << traitName << "' type " << asked;
    diag << typeExpr->getRange();
    if (result.isNo())
      std::move(result).getNo().addExplanation(diag);
    else
      attachConstraintNotes(diag, result.getUnknown(), "unproven");
    return failure();
  };

  SmallVector<Type> payloadTypes;
  for (ExprNode *typeExpr : payload) {
    IREmitter emitter(enumDecl, EC_Type);
    ASTType type = emitter.emitExprType(typeExpr, TypeStrictness::kConcrete);
    if (!type)
      return failure();
    if (sugarIsa<TraitType>(type)) {
      shared.emitError(typeExpr->getLoc())
          << getEnumOrUnionNoun(enumOp)
          << " case payloads do not support trait types; " << type
          << " is a trait, use a concrete type or compile-time generic";
      return failure();
    }
    // A union cannot contain itself by value.
    if (type.getDecl(shared) == &enumDecl) {
      shared.emitError(typeExpr->getLoc())
          << "case '" << caseName << "' has recursive payload type " << type
          << typeExpr->getRange();
      return failure();
    }
    // The storage is declared with this type, not with its nonmaterializable
    // target. No value of such a type can be stored, because `__enum_init`
    // materializes its argument to the target.
    if (isTrivial) {
      TraitType trivialTrait = shared.lookupBuiltinTraitType(
          "TrivialRegisterPassable", enumDecl.getLoc());
      if (failed(checkBinding(typeExpr, type, type, trivialTrait,
                              "TrivialRegisterPassable")))
        return failure();
    } else if (registerPassableAssumptions &&
               !type.conformsToBuiltinTrait("RegisterPassable",
                                            typeExpr->getLoc(), shared,
                                            *registerPassableAssumptions)
                    .first.isTrue()) {
      shared.emitError(typeExpr->getLoc())
          << "case '" << caseName
          << "' has non-'RegisterPassable' payload type " << type
          << typeExpr->getRange();
      return failure();
    }
    // The case's constructor moves the payload into the union, so a payload
    // type must be Movable even in a union that is not. The constructor passes
    // the payload to `__enum_init`, whose `*Ts: Movable` pack takes a
    // nonmaterializable argument as its target type, so check the target type.
    ASTType eltType = type;
    if (ASTType target = type.getNonmaterializableTarget(shared))
      eltType = target;
    if (failed(checkBinding(typeExpr, type, eltType, movableTrait, "Movable")))
      return failure();
    payloadTypes.push_back(type);
  }
  caseOp.setPayloadTypesAttr(
      OpBuilder(caseOp.getContext()).getTypeArrayAttr(payloadTypes));
  return success();
}

LogicalResult EnumCaseASTDecl::resolveBody(Lexer &) { return success(); }

//===----------------------------------------------------------------------===//
// Trait Decl implementation
//===----------------------------------------------------------------------===//
LogicalResult
DeclResolver::addSelfTypeToTrait(TraitDeclOp traitOp, TraitASTDecl &decl,
                                 SmallVector<TraitSymbolAttr> &parentTraits,
                                 DenseSet<TraitSymbolAttr> &immediateParents,
                                 ArrayRef<ParamDeclAttr> parameters,
                                 ArrayRef<PassingKind> passingKinds) {
  assert(parameters.size() == passingKinds.size());

  MLIRContext *ctx = getContext();
  SmallVector<TypedAttr> declRefs =
      llvm::map_to_vector(parameters, [&](ParamDeclAttr decl) -> TypedAttr {
        return ParamDeclRefAttr::get(decl);
      });

  // Can not use bindReference since we are constructing the trait.
  TraitSymbolAttr selfTrait =
      TraitSymbolAttr::get(getFullyResolvedSymbolRef(traitOp), declRefs);
  // Add the trait itself to its canonical trait list.
  parentTraits.push_back(selfTrait);
  TraitType canonTrait = getCanonicalTrait(parentTraits);
  traitOp.setCanonicalTrait(canonTrait);

  // Set up the parameter decl array by appending `_Self` to the end.
  SmallVector<ParamDeclAttr> traitParams(parameters);
  auto selfDecl = ParamDeclAttr::get(decl.mangleParamName("_Self"), canonTrait);
  traitParams.push_back(selfDecl);
  auto paramArray = ParamDeclArrayAttr::get(ctx, traitParams);

  // Set up the pog list too.
  SmallVector<PassingKind> traitParamsPassingKinds(passingKinds);
  traitParamsPassingKinds.push_back(PassingKind::Implicit);
  SmallVector<StringAttr> names = llvm::map_to_vector(
      parameters, [&](ParamDeclAttr decl) { return decl.getName(); });
  names.push_back(StringAttr::get(ctx, "_Self"));
  auto paramListAttr = PogListAttr::get(ctx, names, traitParamsPassingKinds);

  auto sig = TypeSignatureType::remapToSignature(silenceErrors(ctx), paramArray,
                                                 paramListAttr);
  if (!sig)
    return failure();
  traitOp.setParams(paramArray);
  traitOp.setSignature(sig);

  // Add the immediate parents to the trait.
  SmallVector<TraitSymbolAttr> immediateParentsVec(immediateParents.begin(),
                                                   immediateParents.end());
  sortAndDeduplicateTraitSymbols(immediateParentsVec);
  traitOp.setImmediateParents(
      TraitSymbolArrayAttr::get(ctx, immediateParentsVec));

  decl.setSelfType(TraitASTDecl::computeSelfType(traitOp));
  return success();
}

LogicalResult TraitASTDecl::resolveSignature(Lexer &lexer) {
  auto &resolver = shared.getDeclResolver();
  TraitDeclOp traitOp = getOp();
  ParserBase p(shared, lexer);
  auto decoratorExprs = p.parseDecorators(*this);
  Decorators(*this).applySignatureDecorators(decoratorExprs,
                                             [&](ExprNode *decorator) {
                                               // No trait decorators supported.
                                               return failure();
                                             });

  // TODO(MOCO-1468): Pull this out into a common helper.
  ArrayRef<ExprNode *> bodyDecorators = getBodyDecorators();
  for (auto decorator : bodyDecorators) {
    if (auto declRef = dyn_cast<DeclRefNode>(decorator)) {
      if (declRef->spelling == "explicit_destroy") {
        continue;
      }
    }
    if (auto callNode = dyn_cast<CallNode>(decorator)) {
      if (auto declRef = dyn_cast<DeclRefNode>(callNode->callee)) {
        if (declRef->spelling == "explicit_destroy") {
          continue;
        }
      }
    }
    shared.emitError(bodyDecorators.front()->getLoc(),
                     "unrecognized body decorators ")
        << SourceRange(bodyDecorators.front()->getRangeStart(),
                       bodyDecorators.back()->getRangeEnd());
  }

  SMLoc identifierLoc;
  if (p.parseToken(Token::kw_trait, "internal error: checked by stmt parser") ||
      p.parseIdentifier("internal error: checked by trait parser",
                        &identifierLoc))
    return failure();

  if (p.consumeIf(Token::l_square)) {
    // If the current token is on a new line, report the error on the end of
    // the previous line, this is probably where the punctuation was omitted.
    auto diagLoc = p.getTokenLocOrEndOfPreviousLineIfOnNewLine();
    // Report the error.
    shared.emitError(diagLoc,
                     "trait declarations do not support parameters; remove "
                     "the parameter list");
    return failure();
  }

  // Map from each symbol to the first symbol that explicitly inherits from it.
  DenseSet<TraitSymbolAttr> immediateParents;
  SmallVector<ParsedConformanceEntry> parsedConformances;
  if (parseOptionalConformanceListSyntax(
          p, parsedConformances, getParentDecl()->getIndentation(),
          /*allowConformanceConstraints=*/false) ||
      resolveConformanceList(parsedConformances, *getParentDecl(), *this,
                             shared, immediateParents))
    return failure();
  SmallVector<TraitSymbolAttr> parentTraits;
  if (auto *inheritedFrom = getTraitConformanceLineage()) {
    for (auto [symbol, _] : *inheritedFrom)
      parentTraits.push_back(symbol);
  }

  if (p.parseToken(Token::colon, "expected ':' in trait definition"))
    return failure();

  // Make every trait inherit from `AnyType`, except itself.
  if (parentTraits.empty() && traitOp.getSymName() != "AnyType") {
    if (ASTDecl *anyTypeDecl = shared.lookupBuiltinTrait("AnyType", getLoc())) {
      parentTraits.push_back(TraitSymbolAttr::get(anyTypeDecl->getSymbolRef()));
      // No need to add AnyType to immediateParents, since it
      // has an empty requirements table.
    }
  }

  auto conformsToTrait = [&](StringRef traitName) {
    return traitOp.getSymName() == traitName ||
           llvm::any_of(parentTraits, [&](TraitSymbolAttr symbol) {
             return symbol.getSymbol().getLeafReference().getValue() ==
                    traitName;
           });
  };

  if (conformsToTrait("RegisterPassable"))
    traitOp.setConvention(TypeConvention::RegisterPassable);

  // TrivialRegisterPassable conforms to RegisterPassable, so should set this
  // after setting RegisterPassable.
  if (conformsToTrait("TrivialRegisterPassable"))
    traitOp.setConvention(TypeConvention::RegisterPassableTrivial);

  // Check if the trait conforms to Deinitable by checking the
  // parent traits list. We can't use doesNominalTypeConformTo or
  // lookupBuiltinTrait here because they would trigger signature resolution
  // and cause a cycle when resolving base traits like AnyType.
  bool conformsToDeinitable = conformsToTrait("Deinitable");

  // Parse @explicit_destroy decorator if present. It requires a string message
  // argument; the bare and empty-argument forms are errors, mirroring the
  // handling on `struct`.
  std::optional<std::string> linearTypeErrorMsg;
  std::optional<SMLoc> explicitDestroyDecoratorLoc;
  for (auto decoratorExpr : decoratorExprs) {
    if (auto *declRefNode = dyn_cast<DeclRefNode>(decoratorExpr.first)) {
      if (declRefNode->spelling == "explicit_destroy") {
        emitExplicitDestroyRequiresArgError(shared, declRefNode->getLoc(),
                                            *this);
        setErroneous();
        return failure();
      }
    } else if (auto *callNode = dyn_cast<CallNode>(decoratorExpr.first)) {
      if (auto declRef = dyn_cast<DeclRefNode>(callNode->callee)) {
        if (declRef->spelling == "explicit_destroy") {
          std::string message;
          if (failed(parseExplicitDestroyMessage(shared, callNode, message)))
            return failure();
          linearTypeErrorMsg = std::move(message);
          explicitDestroyDecoratorLoc = callNode->getLoc();
        }
      }
    }
  }

  // Validate @explicit_destroy usage and set error message for linear traits.
  if (conformsToDeinitable) {
    if (linearTypeErrorMsg) {
      shared.emitError(getLoc(),
                       "@explicit_destroy cannot be used on a trait that "
                       "conforms to Deinitable");
      return failure();
    }
  } else {
    // Trait does not conform to Deinitable, so it is a linear type.
    if (explicitDestroyDecoratorLoc) {
      shared.emitWarning(*explicitDestroyDecoratorLoc)
          << "'@explicit_destroy' on a trait is deprecated; only structs "
             "support custom destruction messages right now";
    }
    // Set a default error message if @explicit_destroy wasn't used.
    if (!linearTypeErrorMsg) {
      linearTypeErrorMsg = "unhandled explicitly destroyed type '" +
                           traitOp.getDeclName().str() + "'";
    }
    traitOp.setLinearTypeErrorMsg(
        std::make_optional(llvm::StringRef(*linearTypeErrorMsg)));
  }

  // Insert the implicit trait parameter:
  // - _Self: a value of this trait type - the struct conforming to this trait.
  if (failed(resolver.addSelfTypeToTrait(traitOp, *this, parentTraits,
                                         immediateParents)))
    return failure();

  shared.notifyListenerOnTraitDecl(*this, identifierLoc);

  return success();
}

LogicalResult TraitASTDecl::resolveBody(Lexer &lexer) {
  TraitDeclOp traitOp = getOp();
  // TODO: Sink this to when the body is actually resolved.
  resolvedness = DeclResolvedness::body;

  // Push the debug scope for this trait if necessary so that nested operations
  // have proper debug info.
  DebugInfo::DIBuilder::ScopeGuard diScopeGuard;
  if (shared.diBuilder)
    diScopeGuard = shared.diBuilder->pushScopeGuard(traitOp.getLocScope());

  if (ParserBase(shared, lexer).parseSuite(*this))
    return failure();

  // Delegate error detection to the union type.
  return shared.getDeclResolver().resolve(
      *ASTType(traitOp.getCanonicalTrait()).getDecl(shared),
      DeclResolvedness::signature, getLoc());
}

LogicalResult DefASTDecl::resolveSyntheticSignature() {
  FnOp fn = getOp();
  // Handle synthesized @fieldwise_init initializer.
  if (fn.isSynthetic() &&
      fn.getSpecialFunctionKind() == SpecialFunctionKind::kInit)
    return resolveFieldwiseInitSignature(*this);

  // The AST declaration belongs to the struct, but the operation still belongs
  // to the trait that supplies the default implementation.
  auto &resolver = shared.getDeclResolver();
  assert(isa<TraitDeclOp>(fn->getParentOp()) &&
         "Expected synthetic function decl's parent to be a trait");

  auto &structDecl = cast<StructASTDecl>(*getParentDecl());
  assert(fn.isDefaultedTraitFn() &&
         "Expected trait -> struct default method inheritance");

  createIRSignatureDecls(resolver);

  // TODO(MOCO-4712): this can be further simplified too.
  return resolveDefaultedOpFromTrait(resolver, fn, structDecl);
}

/// Handles signature resolving an alias declaration inherited by a conforming
/// struct. The passed in ASTDecl is a child of that struct, while the
/// alias.decl op it contains belongs to the trait it is inherited from.
LogicalResult AliasASTDecl::resolveSyntheticSignature() {
  auto &resolver = shared.getDeclResolver();
  AliasDeclOp inheritedAliasOp = getOp();
  auto &structDecl = cast<StructASTDecl>(*getParentDecl());

  // Triviality flag aliases are synthesized when a struct inherits from a trait
  // that declares them, and take their value from the struct's fields rather
  // than from the trait. Matching by name is a bit gross, but we don't have
  // general synthesized decls so it should be robust.
  SpecialFunctionKind spFn = SpecialFunctionInfo::lookupIsTrivialFlagKind(
      inheritedAliasOp.getDeclName());
  if (spFn != SpecialFunctionKind::kNormal) {
    TypedAttr isTrivial =
        StructEmitter(structDecl).populateSpecialFnIsTrivial(spFn);

    if (isTrivial) {
      inheritedAliasOp.setParamDeclAttr(ParamDeclAttr::get(
          inheritedAliasOp.getParamDecl().getName(), isTrivial.getType()));
      inheritedAliasOp.setValueAttr(isTrivial);
    } else {
      // Something went wrong while resolving fields.
      setErroneous();
    }
    resolvedness = DeclResolvedness::body;
    return success();
  }

  // The comptime member of an enum case is synthesized (synthesizeEnumMembers),
  // hence resolves here, but it is not a trait's default: its value is the
  // case's `__enum_init` call.
  if (!inheritedAliasOp.isDefaultedAssociatedAlias() &&
      structDecl.getOp().isEnum())
    return StructEmitter(structDecl).resolveEnumCaseAlias(*this);

  assert(inheritedAliasOp.isDefaultedAssociatedAlias() &&
         "Expected trait -> struct default associated alias");

  // TODO(MOCO-4712): this can be further simplified too.
  return resolveDefaultedOpFromTrait(resolver, inheritedAliasOp, structDecl);
}

//===----------------------------------------------------------------------===//
// Extension implementation
//===----------------------------------------------------------------------===//

LogicalResult ExtensionASTDecl::resolveSignature(Lexer &lexer) {
  auto &resolver = shared.getDeclResolver();
  ExtensionDeclOp extensionDeclOp = getOp();
  ParserBase p(shared, lexer);

  SMLoc identifierLoc;
  StringAttr structNameAttr;
  if (p.parseToken(Token::kw___extension,
                   "internal error: checked by stmt parser") ||
      p.parseIdentifier(structNameAttr,
                        "internal error: checked by extension parser",
                        &identifierLoc))
    return failure();

  ASTDecl *parentDecl = getParentDecl();
  assert(parentDecl && "Extension has no parent decl");

  // Look up all declarations with the same name. We need to look up ALL because
  // if we just look for the first, we'll find the extension itself, which has
  // the same name.
  // Note we aren't resolving the struct here, just finding it.
  // TODO(MOCO-522): Arcana references about how the extension has a unique
  // generated name, but is known to the parent ASTDecl (and therefore to the
  // rest of the world) as the struct's name.
  // TODO(MOCO-522): Consider requiring the extension to import the exact struct
  // rather than being able to import an intermediate extension. If we have that
  // restriction, then we can:
  // - Make the struct (e.g. Spaceship) known by two names:
  //   - "Spaceship" (as before)
  //   - "struct:Spaceship"
  //   The latter would let us do a single lookupAndResolveDecl here instead of
  //   the more expensive lookupAllDeclsWithName.
  // TODO(MOCO-522): Consider modifying the import system to automatically
  // import a target struct when we import an extension.
  // TODO(MOCO-522): Update the conflict test and simplify this to
  // lookupAndResolveDecl call, now that we've upgraded extension names.
  StringRef structName = structNameAttr.getValue();
  LookupAllResult lookupResult = shared.lookupAllDeclsWithName(
      structName, identifierLoc, *parentDecl, /*resolve=*/false);
  ArrayRef<ASTDecl *> foundDecls = lookupResult.getIfSuccess();
  // Find the actual struct declaration among all the found declarations.
  StructASTDecl *structAstDecl = nullptr;
  for (ASTDecl *decl : foundDecls) {
    if (auto *foundStructDecl = dyn_cast<StructASTDecl>(decl)) {
      structAstDecl = foundStructDecl;
      break;
    }
  }
  if (!structAstDecl) {
    return shared.emitError(identifierLoc, "can't find a struct named '")
           << structName << "'";
  }
  if (failed(resolver.resolve(*structAstDecl, DeclResolvedness::signature,
                              identifierLoc))) {
    return failure();
  }

  SymbolRefAttr targetStructAttr = structAstDecl->getSymbolRef();
  extensionDeclOp.setTargetStructAttr(targetStructAttr);

  // Extension methods use the target struct's self type.
  setSelfType(structAstDecl->computeSelfType());

  // Use the parent scope to resolve the traits in the conformance list.
  // TODO(MOCO-522): This might need to change once we have parametric traits,
  // we might want to resolve from the extension's scope at that point.
  DenseSet<TraitSymbolAttr> immediateParents;
  SmallVector<ParsedConformanceEntry> parsedConformances;
  if (failed(parseOptionalConformanceListSyntax(
          p, parsedConformances, parentDecl->getIndentation(),
          /*allowConformanceConstraints=*/false)) ||
      failed(resolveConformanceList(parsedConformances, *parentDecl, *this,
                                    shared, immediateParents)))
    return failure();

  // Store the immediate parent traits in the extension
  SmallVector<TraitSymbolAttr> immediateParentsVec(immediateParents.begin(),
                                                   immediateParents.end());
  sortAndDeduplicateTraitSymbols(immediateParentsVec);
  extensionDeclOp.setImmediateParents(
      TraitSymbolArrayAttr::get(getContext(), immediateParentsVec));

  // Compute canonicalTrait for the extension (flattened trait hierarchy)
  if (!immediateParentsVec.empty()) {
    SmallVector<TraitSymbolAttr> canonicalSymbols(immediateParentsVec);
    TraitType canonicalTrait = resolver.getCanonicalTrait(canonicalSymbols);
    extensionDeclOp.setCanonicalTrait(canonicalTrait);
  }

  shared.notifyListenerOnTraitDecl(*this, identifierLoc);

  if (p.consumeIf(Token::l_square)) {
    // If the current token is on a new line, report the error on the end of
    // the previous line, this is probably where the punctuation was omitted.
    auto diagLoc = p.getTokenLocOrEndOfPreviousLineIfOnNewLine();
    // Report the error.
    auto diag = shared.emitError(
        diagLoc, "cannot specify parameter declarations on extensions");

    diag.attachNote(structAstDecl->getLoc())
        << "extension already assumes these parameter declarations";
    return failure();
  }

  if (p.parseToken(Token::colon, "expected ':' in extension definition"))
    return failure();

  return success();
}

LogicalResult ExtensionASTDecl::resolveBody(Lexer &lexer) {
  auto &resolver = shared.getDeclResolver();
  ExtensionDeclOp extensionDeclOp = getOp();
  SymbolRefAttr structSymbolRef = extensionDeclOp.getTargetStruct().value();

  ASTDecl &structAstDecl = resolver.getDeclForTypeSymbol(structSymbolRef);
  StructDeclOp structDeclOp = cast<StructASTDecl>(structAstDecl).getOp();

  // Copy struct param decls into the extension, so extension methods and
  // aliases can reference the struct's param decls.
  for (auto [paramIndex, param] : llvm::enumerate(structDeclOp.getParams())) {
    StringAttr demangledName =
        StringAttr::get(getContext(), demangleParameterName(param.getName()));
    auto &paramDecl = resolver.addFullyResolvedDecl(
        PValue(ParamDeclRefAttr::get(param)), demangledName, getLoc(), this);
    paramDecl.setArgOrParamNumber(static_cast<ssize_t>(paramIndex),
                                  /*isParameter=*/true);
  }
  // Set extension's parameters to match target struct. This is to make it so
  // the verifier can see the param-decls and be aware of them when it's
  // verifying their param-refs.
  // TODO(MOCO-522): Definitely need arcana docs here.
  // TODO(MOCO-522): Possibly-related problem: there might be parts of the
  // compiler that assume a method is contained by a *struct* specifically, and
  // that could cause problems when the method introduces its own param decls,
  // see https://github.com/modularml/modular/pull/69012.
  if (!structDeclOp.getParams().empty()) {
    extensionDeclOp.setParamsAttr(structDeclOp.getParamsAttr());
    extensionDeclOp.setSignature(structDeclOp.getSignature());
  }

  // Push the struct's debug scope for this extension if necessary so that
  // nested operations have proper debug info.
  DebugInfo::DIBuilder::ScopeGuard diScopeGuard;
  if (shared.diBuilder)
    diScopeGuard = shared.diBuilder->pushScopeGuard(structDeclOp.getLocScope());

  if (ParserBase(shared, lexer).parseSuite(*this))
    return failure();

  // The conflict check below and the verification of the extension's
  // conformances need the struct's members, so resolve the struct. Resolving it
  // looks up its members, which resolves its extensions, including this one.
  // Mark this extension resolved first, as structs do once their members are
  // parsed, so that those lookups see its members rather than a cycle.
  resolvedness = DeclResolvedness::body;
  if (failed(resolver.resolveBody(structAstDecl, getLoc())))
    return failure();

  // Now check for conflicts; things in the extension shouldn't already be in
  // the struct, unless they're both methods because overloading is fine.
  if (!getDeclsInScope().empty() && !structAstDecl.getDeclsInScope().empty()) {
    for (auto &[declName, extensionMemberDecls] : getDeclsInScope()) {
      ASTDecl *firstExtensionMemberDecl = extensionMemberDecls.front();

      // Skip parameter declarations, they are intentionally inherited from the
      // struct, the extension has an ASTDecl for every param declaration from
      // the target struct. If this is a ParamDeclRefAttr, skip it.
      if (CValue cval = firstExtensionMemberDecl->getIfIRValue())
        if (PValue pval = cval.getIfPValue())
          if (isa<ParamDeclRefAttr>(pval.get()))
            continue;

      bool isExtensionMethod = isa<DefASTDecl>(firstExtensionMemberDecl);
      ArrayRef<ASTDecl *> structMemberDecls =
          structAstDecl.lookupInCurrentScope(declName);
      if (structMemberDecls.empty()) {
        // If there's nothing in the struct with this name, no conflict, done.
        continue;
      }
      ASTDecl *firstStructMemberDecl = structMemberDecls.front();
      bool isStructMethod = isa<DefASTDecl>(firstStructMemberDecl);

      if (isExtensionMethod && isStructMethod) {
        // Method overloading is okay, done.
        continue;
      }

      // Show an error for each conflicting member in the extension decl, and
      // mark it erroneous.
      for (ASTDecl *extensionMemberDecl : extensionMemberDecls) {
        auto diag = shared.emitError(extensionMemberDecl->getLoc(),
                                     "invalid redefinition of ")
                    << declName;
        diag.attachNote(firstStructMemberDecl->getLoc())
            << "extension " << (isExtensionMethod ? "method" : "declaration")
            << " conflicts with struct "
            << (isStructMethod ? "method" : "declaration");
        extensionMemberDecl->setErroneous();
      }
      return failure();
    }
  }

  // Generate conformance tables for the extension's traits that the struct
  // doesn't already have. Use set difference to avoid duplicate conformances
  // between struct and extension. Extensions might have no canonical trait.
  //
  // TODO: Propagate constraints to ConformanceOp for extension conditional
  // conformance. Currently only struct decls support conditional conformance.
  if (extensionDeclOp.getCanonicalTrait()) {
    Block *extensionBody = extensionDeclOp.getBody();
    ImplicitLocOpBuilder b = ImplicitLocOpBuilder::atBlockEnd(
        extensionDeclOp.getLoc(), extensionBody);

    // Get the target struct's existing conformances
    SmallVector<TraitSymbolAttr> structConformances(
        structDeclOp.getCanonicalTrait().getSymbols().begin(),
        structDeclOp.getCanonicalTrait().getSymbols().end());

    // Compute set difference: extension traits - struct traits
    SmallVector<TraitSymbolAttr> extensionOnlyTraits;
    for (TraitSymbolAttr extensionTrait :
         extensionDeclOp.getCanonicalTrait()->getSymbols()) {
      if (!llvm::is_contained(structConformances, extensionTrait))
        extensionOnlyTraits.push_back(extensionTrait);
    }

    // Create conformances only for extension-specific traits
    for (TraitSymbolAttr traitSymbol : extensionOnlyTraits) {
      StringAttr name = traitSymbol.getFlattenedName();
      auto &parentDecl = cast<TraitASTDecl>(
          resolver.getDeclForTypeSymbol(traitSymbol.getSymbol()));
      TraitSymbolArrayAttr immediateParents =
          parentDecl.getOp().getImmediateParentsAttr();
      ConformanceOp witnessTable =
          ConformanceOp::create(b, traitSymbol, immediateParents);
      witnessTable.getBody().push_back(new Block());
      auto &decl = cast<ConformanceASTDecl>(
          resolver.addDecl(witnessTable, getLoc(), name, this, {}, {}, -1));
      decl.resolvedness = DeclResolvedness::signature;
      // Conformances are always created as signature-resolved because there's
      // no less-resolved state for it (see CALROC for more).

      // Extension conformances register their members like struct ones do,
      // when the ConformanceOp body is resolved. The trait body will be
      // resolved there.
    }
  }

  return success();
}

//===----------------------------------------------------------------------===//
// UnresolvedImport Decl implementation
//===----------------------------------------------------------------------===//

LogicalResult ImportASTDecl::resolveSignature(Lexer &) {
  return resolveSignature(/*resolveTarget=*/true);
}

LogicalResult ImportASTDecl::resolveSignature(bool resolveTarget) {
  UnresolvedImportOp op = getIfUnresolvedOp();
  if (!op)
    return success();

  PackageOp packageOp = op->getParentOfType<PackageOp>();

  // Grab the location of the import name if present.
  SMLoc importNameLoc =
      shared.diags.convertLocToSMLoc(op.getImportNameLocAttr());
  if (!importNameLoc.isValid())
    importNameLoc = getLoc();

  // Check that we are importing a specific decl within the module.
  auto declName = op.getDeclNameAttr();
  assert(declName && "Whole-package imports should be resolved by now");

  SMLoc declNameLoc = shared.diags.convertLocToSMLoc(op.getDeclNameLocAttr());
  if (!declNameLoc.isValid())
    declNameLoc = getLoc();

  return shared.getDeclResolver().importDeclFromModule(
      *getParentDecl(), packageOp, op.getModulePathAttr(), declName,
      op.getImportNameAttr(), getLoc(), declNameLoc, importNameLoc,
      resolveTarget);
}

LogicalResult ImportASTDecl::resolveSyntheticSignature() {
  return resolveSignature(/*resolveTarget=*/true);
}

LogicalResult ImportASTDecl::resolveBody(Lexer &) { return success(); }

LogicalResult ImportASTDecl::resolveSyntheticBody() { return success(); }

//===----------------------------------------------------------------------===//
// Trait Composition Decl implementation
//===----------------------------------------------------------------------===//

LogicalResult WitnessASTDecl::resolveSignature(Lexer &) {
  return resolveSyntheticSignature();
}

LogicalResult WitnessASTDecl::resolveSyntheticSignature() {
  auto &resolver = shared.getDeclResolver();
  if (auto *firstAliasDecl = dyn_cast<AliasASTDecl>(getDecls().front())) {
    AliasDeclOp firstAlias = firstAliasDecl->getOp();
    Type mergedType;
    ASTDecl *mergedTypeDecl = nullptr;

    DenseSet<TraitType> traitTypesToMerge;
    for (ASTDecl *curDecl : getDecls()) {
      if (failed(resolver.resolve(*curDecl, DeclResolvedness::signature,
                                  curDecl->getLoc())))
        return failure();

      AliasDeclOp alias = cast<AliasASTDecl>(curDecl)->getOp();
      Type aliasType = alias.getType();
      std::optional<ParameterEvaluator> evaluatorOpt =
          populateTraitBindingEvaluator(traitSymbol, shared);
      if (evaluatorOpt) {
        assert(shared.isUniversalParametricClosureTrait(traitSymbol));
        aliasType = cast<FnTypeGeneratorType>(evaluatorOpt->replace(aliasType));
      }

      if (!mergedType) {
        mergedType = aliasType;
        mergedTypeDecl = curDecl;
        if (isa<TraitType>(mergedType))
          traitTypesToMerge.insert(cast<TraitType>(mergedType));
        continue;
      }

      if (ASTType(aliasType).isEqualCanon(mergedType))
        continue;

      if (isa<TraitType>(mergedType) && isa<TraitType>(aliasType)) {
        traitTypesToMerge.insert(cast<TraitType>(aliasType));
        continue;
      }

      // We can only merge two trait types.
      auto diag = shared.emitError(mergedTypeDecl->getLoc(),
                                   "invalid redefinition of '")
                  << alias.getDeclName().getValue() << "': cannot convert "
                  << ASTType(mergedType)
                  << " to the other trait's member's type "
                  << ASTType(aliasType);
      diag.attachNote(curDecl->getLoc())
          << "the other trait's member defined here";
      return failure();
    }
    if (traitTypesToMerge.size() > 1) {
      SmallVector<TraitSymbolAttr> mergedTraitSymbols;
      for (TraitType traitType : traitTypesToMerge)
        mergedTraitSymbols.append(traitType.getSymbols().begin(),
                                  traitType.getSymbols().end());
      sortAndDeduplicateTraitSymbols(mergedTraitSymbols);
      mergedType = TraitType::get(getContext(), mergedTraitSymbols);
    }

    // The merged entry is keyed by whichever trait the first alias came from;
    // all of them agree on the name, and conformance checking re-verifies the
    // merged bound against each.
    WitnessASTDecl::ResolvedType resolved;
    resolved.witnessName = firstAlias.getDeclName();
    resolved.witnessType = mergedType;
    storage = resolved;
    return success();
  }

  ASTDecl &onlyWitness = *getDecls().front();
  if (failed(resolver.resolve(onlyWitness, DeclResolvedness::signature,
                              onlyWitness.getLoc())))
    return failure();

  auto fnOp = cast<DefASTDecl>(onlyWitness).getOp();

  WitnessASTDecl::ResolvedType resolved;
  resolved.witnessName = fnOp.getSymNameAttr();
  resolved.witnessType = fnOp.getFullSignature();
  resolved.implicitConversion = fnOp.getImplicitConversion();
  resolved.isStaticMethod = fnOp.getIsStatic();
  storage = resolved;
  return success();
}

LogicalResult WitnessASTDecl::resolveBody(Lexer &) {
  return resolveSyntheticBody();
}

LogicalResult WitnessASTDecl::resolveSyntheticBody() {
  // We don't need to resolve the body of a witness, only need the type.
  assert(getWitnessEntry().witnessType && "Witness type should be resolved");
  resolvedness = DeclResolvedness::body;
  return success();
}

ParseResult DeclResolver::resolveSignature(TraitType traitType,
                                           ASTDecl &traitDecl) {
  // There is no signature to resolve for a trait composition.
  return success();
}

ParseResult DeclResolver::resolveBody(TraitType traitType, ASTDecl &traitDecl) {
  // TODO: Sink this to when the body is actually resolved.
  traitDecl.resolvedness = DeclResolvedness::body;

  // Synthetic Trait Composition ASTDecl (STCASTD):
  // A trait composition decl is modeled as an "anonymous child trait" that
  // inherits from each trait in the composition. The differences are that:
  // - There is no physical TraitDeclOp in the IR for the trait composition.
  //   The ASTDecl's irValue is a TraitType (instead of a TraitDeclOp).
  DenseMap<StringAttr, std::pair<TraitSymbolAttr, SmallVector<ASTDecl *>>>
      aliases;

  // Collect all fn decl for error detection.
  SmallVector<std::pair<StringAttr, ASTDecl *>> fnDecls;

  for (TraitSymbolAttr symbol : traitType.getSymbols()) {
    // FIXME: we need to handle trait type with constraints correctly here...
    // The constraints need to be preserved on the incorporated decls.
    ASTDecl &parentDecl = getDeclForTypeSymbol(symbol.getSymbol());
    if (failed(resolveBody(parentDecl, traitDecl.getLoc())))
      return failure();

    // Inherit members from the parent.
    for (auto &[name, decls] : parentDecl.getDeclsInScope()) {
      for (ASTDecl *decl : decls) {
        auto *fnDecl = dyn_cast<DefASTDecl>(decl);
        bool isFunction = fnDecl;
        if (!isFunction && !isa<AliasASTDecl>(decl)) {
          // If the decl is not a function or alias, it is an error.
          return emitError(parentDecl.getLoc(), "unexpected decl in trait")
                     .attachNote(decl->getLoc())
                 << " declared here";
        }
        if (isFunction) {
          attachDeclToTraitCompositionDecl(&traitDecl, symbol,
                                           SmallVector<ASTDecl *>{decl}, name);
          fnDecls.push_back(std::make_pair(name, decl));
        } else {
          auto &witnessForAndDecls = aliases[name];
          witnessForAndDecls.second.push_back(decl);
          // It doesn't not really matter which trait symbol we picked for a
          // mergeable trait alias decls.
          witnessForAndDecls.first = symbol;
        }
      }
    }
  }

  for (auto [name, fnDecl] : fnDecls) {
    if (auto it = aliases.find(name); it != aliases.end()) {
      auto diag = shared.emitError(fnDecl->getLoc())
                  << "invalid redefinition of " << name;
      diag.attachNote(it->second.second.front()->getLoc())
          << "conflicting comptime alias declared here";
      traitDecl.setErroneous();
      return failure();
    }
  }

  for (auto &[name, decls] : aliases)
    attachDeclToTraitCompositionDecl(&traitDecl, decls.first,
                                     std::move(decls.second), name);

  return success();
}

//===----------------------------------------------------------------------===//
// WitnessTable Decl implementation
//===----------------------------------------------------------------------===//

StructASTDecl &ConformanceASTDecl::getStructDecl() const {
  StructASTDecl *structDecl =
      getStructOrTargetStruct(*getParentDecl(), shared.getDeclResolver());
  assert(structDecl &&
         "ConformanceOps are only created inside structs or extensions");
  return *structDecl;
}

TraitASTDecl &ConformanceASTDecl::getTraitDecl() const {
  return cast<TraitASTDecl>(shared.getDeclResolver().getDeclForTypeSymbol(
      getOp().getTraitSymbolAttr().getSymbol()));
}

ConformanceASTDecl *
StructASTDecl::lookupConformance(TraitSymbolAttr traitSymbol) const {
  ArrayRef<ASTDecl *> decls =
      lookupInCurrentScope(traitSymbol.getFlattenedName());
  if (decls.empty())
    return nullptr;
  // TODO: we might need to allow multiple conformance ops for parametric
  // traits, and we need to filter it here.
  assert(decls.size() == 1 && "expected exactly one conformance");
  return &cast<ConformanceASTDecl>(*decls.front());
}

LogicalResult ConformanceASTDecl::resolveBody(Lexer &) {
  return resolveConformance();
}

LogicalResult ConformanceASTDecl::resolveSyntheticBody() {
  return resolveConformance();
}

LogicalResult ConformanceASTDecl::resolveConformance() {
  ConformanceOp op = getOp();
  auto &resolver = shared.getDeclResolver();
  StructASTDecl &structDecl = getStructDecl();
  auto structDeclOp = structDecl.getOp();

  if (ConstraintAttr constraint = op.getConstraintAttr())
    if (!isTriviallyTrueConstraint(constraint))
      insertKnownAssumptions({constraint});

  // Find extensions that target this struct and implement this trait.
  // This implements a form of the orphan rule: extensions can be defined either
  // in the same file as the struct or in the same file as the trait. This
  // ensures that extensions/conformances are local to either the struct or the
  // trait, preventing conflicting implementations across different files.
  // TODO(MOCO-522): Turn this into arcana docs!
  TraitASTDecl &traitDecl = getTraitDecl();
  TraitSymbolAttr traitSymbol = op.getTraitSymbolAttr();
  llvm::SmallPtrSet<ASTDecl *, 4> uniqueExtensions;
  if (auto *structFileScope =
          structDecl.getNearestDeclOfType<FileModuleASTDecl>())
    structFileScope->findExtensionsInScopeForStruct(
        structDecl.getSymbolRef(), uniqueExtensions, traitSymbol);
  if (auto *traitFileScope =
          traitDecl.getNearestDeclOfType<FileModuleASTDecl>())
    traitFileScope->findExtensionsInScopeForStruct(
        structDecl.getSymbolRef(), uniqueExtensions, traitSymbol);
  relevantExtensions.assign(uniqueExtensions.begin(), uniqueExtensions.end());

  // Make sure to fully resolve the trait first.
  if (failed(resolver.resolveBody(traitDecl, getLoc())))
    return failure();

  if (traitDecl.getOp().isRegisterPassable() &&
      !structDeclOp.isRegisterPassable()) {
    // Non-RP structs may conditionally conform to RP traits only when the
    // conformance constraint implies the struct's RegisterPassable constraint.
    // This guarantees that whenever the conformance is active, the struct is
    // actually register-passable. Extension conformances skip the ancestor
    // implication check in `StructASTDecl::resolveSignature`, so this is
    // their only guard.
    ConstraintAttr rpConstraint =
        structDeclOp.getRegisterPassableConstraintAttr();
    bool conformanceImpliesRP =
        rpConstraint && op.getConstraintAttr() &&
        isImplicationProven(rpConstraint.getProposition(),
                            op.getConstraintAttr().getProposition());
    if (!conformanceImpliesRP) {
      shared.emitError(structDecl.getLoc(),
                       "a struct must be register passable in order to "
                       "inherit from a register passable trait");
      return failure();
    }
  }

  for (auto &[name, decls] : traitDecl.getDeclsInScope()) {
    for (ASTDecl *decl : decls) {
      if (failed(resolver.resolveSignature(*decl, decl->getLoc())))
        return failure();
      if (isa<DefASTDecl, AliasASTDecl>(decl))
        resolver.createConformanceMemberDecl(
            *this, *decl, getWitnessName(decl->getIfOperation()));
    }
  }
  return success();
}

LogicalResult ConformanceWitnessASTDecl::resolveSyntheticBody() {
  return verifyConformanceMember(*this);
}
