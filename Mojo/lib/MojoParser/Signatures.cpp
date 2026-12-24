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
// This contains logic for parsing and type checking and IR building of function
// signatures.  This is used both for fn/def declarations, but also for function
// type syntax.
//
//===----------------------------------------------------------------------===//

#include "Signatures.h"
#include "ClosureEmitter.h"
#include "ExprNodes.h"
#include "IREmitter.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/MojoParser/ASTType.h"
#include "MojoUtils.h"
#include "OverloadSet.h"
#include "ParamInf.h"
#include "ParserBase.h"
#include "ParserEvaluationContext.h"
#include "Traits.h"

#include "Mojo/MojoParser/ASTDecl.h"
#include "Mojo/MojoParser/Constraints.h"
#include "Mojo/MojoParser/DeclResolver.h"

#include "Mojo/LITDialect/LITOps.h"
#include "Mojo/LITDialect/LITUtils.h"
#include "Mojo/LITDialect/OriginTrackable.h"

#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENParameters.h"
#include "Mojo/KGENDialect/KGENPogUtils.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"

using namespace M;
using namespace KGEN;
using namespace LIT;

TypedAttr ASTType::extractStructField(TypedAttr value, StringRef fieldName,
                                      SMLoc loc, SharedState &shared) {
  ASTDecl *typeDecl = ASTType(value.getType()).getDecl(shared);
  if (!typeDecl || !sugarIsa<LIT::StructType>(value.getType()))
    return {};

  // Look up the field in the type.
  LookupResult lookup =
      shared.lookupAndResolveDecl(fieldName, loc, *typeDecl,
                                  /*searchParentScopes=*/false);
  if (lookup.getIfSuccess().size() != 1)
    return {};
  auto lookupResult = lookup.getIfSuccess()[0];
  if (!lookupResult)
    return {};
  auto *fieldDecl = dyn_cast<StructFieldASTDecl>(lookupResult);
  if (!fieldDecl)
    return {};

  return LIT::StructExtractAttr::get(value, fieldDecl->getOp());
}

TypedAttr ASTType::extractAddressSpace(TypedAttr value, SMLoc loc,
                                       SharedState &shared) {
  if (value.getType().isIndex())
    return value;

  // `AddressSpace` holds the index two fields deep.
  auto extractInt = extractStructField(value, "_value", loc, shared);
  if (!extractInt)
    return {};
  auto extractIndex =
      extractStructField(extractInt, "_mlir_value", loc, shared);
  if (!extractIndex || !extractIndex.getType().isIndex())
    return {};
  return extractIndex;
}

TypedAttr ASTType::getAddressSpaceForDisplay(TypedAttr addrSpace) {
  // FIXME: when StructExtractAttr::get folds the extracts on the constant, it
  // keeps the sugar by applying the same extracts to that sugared form, which
  // drops the member name and would print as simply 'AddressSpace'. Fall back
  // to the canonical index instead.
  addrSpace = getCanonicalAttr(addrSpace);
  auto index = dyn_cast<LIT::StructExtractAttr>(addrSpace);
  if (!index || index.getField() != "_mlir_value")
    return addrSpace;
  auto value = dyn_cast<LIT::StructExtractAttr>(index.getStructValue());
  if (!value || value.getField() != "_value")
    return addrSpace;
  return value.getStructValue();
}

/// Given an expression that can be used in `origin_of` or a ref expression,
/// analyze it to determine which origin it represents.  If it doesn't work,
/// emit an error and return null.
TypedAttr IREmitter::extractOriginOf(const ExprNode *expr, CValue value) {
  // Check for !lit.origin and Origin struct.
  if (auto pv = value.getIfPValue()) {
    if (TypedAttr result = ASTType::extractOriginOf(pv.get()))
      return result;
  }

  if (Value ref = emitRefValue({value, expr}, EC_Origin))
    return cast<RefType>(ref.getType()).getOrigin();
  return {};
}

enum class RefSpecifierKind { kRefArgument, kOutArgument, kRefResult };

/// Process the origin expression in a `ref [...] T` or 'out [...] T' reference
/// specifier. This returns the result !lit.ref type.
static RefType processRefOriginSpecifier(const ExprNode *origExpr, ASTType type,
                                         StringRef valueName,
                                         TypeCheckedParamList &paramList,
                                         RefSpecifierKind refKind) {
  SharedState &shared = paramList.shared;

  // For errors, return "RefType(TypeCheckErrorType)" to maintain the invariant
  // that all "ref" values have RefType, but their RValue type is an error.
  auto hadError = [&]() -> RefType {
    return RefType::getAnyOrigin(shared.getTypeCheckErrorType(),
                                 /*isMut*/ true);
  };

  // Propagate already diagnosed errors.
  if (isa<TypeCheckErrorType>(type))
    return hadError();

  IREmitter emitter(paramList.declScope, EC_Origin);

  // If the origin expression is syntactically a multi-element tuple, then
  // take it apart.
  ArrayRef<const ExprNode *> originExprElts;
  if (auto *tuple = dyn_cast_if_present<TupleNode>(origExpr))
    originExprElts = tuple->exprs;
  else if (origExpr)
    originExprElts = origExpr;

  // Emit the origin expression if it is a normal expression.
  TypedAttr origin;
  TypedAttr addrSpace;
  for (const ExprNode *expr : originExprElts) {
    // Ignore _'s.
    if (expr->kind == ExprNode::kDiscardLiteral)
      continue;

    // The origin expression may be any of:
    //   1) an MValue, which we take the origin from.
    //   2) a value of !lit.origin or Origin[Mut] type.
    //  In the former case, we want to evaluate the expression without
    // evaluating it, because it may involve complex nested expressions and we
    // may be in a PValue expression.
    TypedAttr thisOrigin;
    bool isError = false;
    emitter.emitExpressionWithoutEvaluatingIt(
        expr, EC_Origin,
        [&](CValue result, IREmitter &emitter, Block &exprBlock) {
          // Check to see if it is an address space first.
          if (auto pv = result.getIfPValue()) {
            if (auto as = ASTType::extractAddressSpace(pv.get(), expr->getLoc(),
                                                       shared)) {
              if (addrSpace) {
                emitter.emitError(expr->getLoc())
                    << "address space must be specified once; remove duplicate "
                       "address space specifications"
                    << expr->getRange();
              }
              addrSpace = as;
              return;
            }
          }
          // Otherwise it must be a !lit.origin and Origin struct.
          thisOrigin = emitter.extractOriginOf(expr, result);
          isError = !thisOrigin || failed(emitter.checkRootOriginsOutliveBlock(
                                       thisOrigin, exprBlock, expr));
        });

    if (isError)
      return hadError();

    // If we found an origin, add it to our set.
    if (!thisOrigin)
      continue;
    if (!origin)
      origin = thisOrigin;
    else
      origin = OriginUnionAttr::get(origin.getContext(), {origin, thisOrigin});
  }

  // If no origin is specified, then it is inferred from the callsite. Add two
  // parameters to this function: one for the mutability of type Bool and one
  // for the origin.
  if (!origin) {
    auto addParam = [&](const Twine &name, Type type) -> TypedAttr {
      auto paramDecl =
          ParamDeclAttr::get(paramList.declScope.mangleParamName(name), type);
      paramList.names.push_back(paramDecl.getName());
      paramList.passingKinds.push_back(PassingKind::Implicit);
      paramList.paramDeclAttrs.push_back(paramDecl);
      paramList.locations.push_back(origExpr ? origExpr->getLoc() : SMLoc());
      paramList.variadicKinds.push_back(VariadicKind::None);
      paramList.defaults.push_back(TypedAttr());
      return ParamDeclRefAttr::get(paramDecl);
    };

    TypedAttr isMut;
    switch (refKind) {
    case RefSpecifierKind::kRefArgument:
      // "ref [_] arg" infers mutability from the argument.
      isMut = addParam(valueName + "_is_mut",
                       SIMDType::get(shared.getContext(), 1, KGENDType::kBool));
      break;
    case RefSpecifierKind::kOutArgument:
      // "out [_] arg" infers the origin but is always mutable.
      isMut = SIMDAttr::getScalarBool(shared.getContext(), true);
      break;
    case RefSpecifierKind::kRefResult:
      emitter.emitError(origExpr->getLoc())
          << "cannot infer origin for a function result"
          << origExpr->getRange();
      return hadError();
    }
    origin = addParam(valueName + "_is_origin", OriginType::get(isMut));
  }
  if (!origin)
    return hadError();

  if (!isa<OriginType>(origin.getType())) {
    emitter.emitError(origExpr->getLoc())
        << "result reference origin has unexpected type "
        << ASTType(origin.getType()) << origExpr->getRange();
    return hadError();
  }

  if (!addrSpace)
    addrSpace = IntegerAttr::get(IndexType::get(shared.getContext()), 0);

  return RefType::get(type, origin, addrSpace);
}

//===----------------------------------------------------------------------===//
// Argument and Parameter List Parsing
//===----------------------------------------------------------------------===//

ParseResult ParsedArgument::parse(ParserBase &p, KWArgMarkerInfo &markerInfo,
                                  ArgListKind kind) {
  loc = p.getToken().getLoc();
  cursor = p.getLexer().getCursor();

  auto handleContextualArgConvention = [&](StringRef str,
                                           PAArgConvention conv) {
    // Handle "out: Foo" as a name if we're in a parameter list, because
    // they don't get argument conventions.
    if (kind != ArgListKind::kFnTypeParamList &&
        kind != ArgListKind::kParamList) {
      convention = conv;
    } else {
      // Otherwise, the "out" is the argument name.
      name = StringAttr::get(p.getContext(), str);
    }
  };

  // Any var/read/imm/mut/ref keyword sets convention.
  if (p.consumeIf(Token::kw_var)) {
    convention = kConventionVar;
  } else if (p.consumeIf(Token::kw_ref)) {
    (void)p.parseRefSpecifier(refOriginExpr);
    convention = kConventionRef;
  } else if (p.consumeIfSoftIdentifier("out")) {
    handleContextualArgConvention("out", kConventionOut);
    if (convention == kConventionOut)
      (void)p.parseRefSpecifier(refOriginExpr);
  } else if (p.consumeIfSoftIdentifier("mut")) {
    handleContextualArgConvention("mut", kConventionMut);
  } else if (p.consumeIfSoftIdentifier("imm")) {
    handleContextualArgConvention("imm", kConventionImm);
  } else if (p.consumeIfSoftIdentifier("read")) {
    handleContextualArgConvention("read", kConventionImm);
    if (convention == kConventionImm)
      p.emitError(loc, "'read' was removed; use 'imm'")
          << FixIt::replaceToken(loc, "imm");
  } else if (p.consumeIfSoftIdentifier("deinit")) {
    handleContextualArgConvention("deinit", kConventionDeinit);
    if (convention == kConventionDeinit && kind != ArgListKind::kArgList) {
      p.emitError(loc,
                  "function types do not support 'deinit'; replace with 'var'")
          << FixIt::replaceToken(loc, "var");
      convention = kConventionVar;
    }
  }

  while (p.getToken().isAny(Token::kw_var, Token::kw_ref)) {
    p.emitTokenError("argument already has a convention specified");
    p.consumeToken();
  }

  markerInfo = KWArgMarkerInfo::kNotMarker;

  // The first token of an argument may be a standalone '*', '/', or '//'
  // marker, and the '*' may also be part of a varargs specification.  Check for
  // these first.
  if (p.consumeIf(Token::slash)) {
    markerInfo = KWArgMarkerInfo::kSlash;
    return success();
  }
  if (p.getToken().isAny(Token::slash_slash)) {
    if (kind != ArgListKind::kParamList &&
        kind != ArgListKind::kFnTypeParamList) {
      p.emitTokenError("'//' is reserved for parameter lists; it marks the end "
                       "of 'infer-only' parameter listings");
    }
    p.consumeToken();
    markerInfo = KWArgMarkerInfo::kSlashSlash;
    return success();
  }
  if (p.consumeIf(Token::star)) {
    if (p.getToken().isAny(Token::comma, Token::r_paren, Token::r_square)) {
      markerInfo = KWArgMarkerInfo::kStar;
      return success();
    }
    variadicKind = VariadicKind::PosVarArg;
  } else if (p.consumeIf(Token::star_star)) {
    variadicKind = VariadicKind::KwVarArg;
    kwArgHandling = KWArgHandling::kKeywordOnly;
  }

  // Reject attempts to make variadic output arguments.
  if (variadicKind != VariadicKind::None && convention == kConventionOut) {
    p.emitError(loc, "'out' convention must not be variadic");
    isErroneous = true;
    variadicKind = VariadicKind::None;
  }

  // Parse the argument name if present.
  if (name) {
    // If we already parsed a name due to lookahead, then we are done.
  } else if (kind == ArgListKind::kFnTypeArgList ||
             kind == ArgListKind::kFnTypeParamList) {
    // When parsing a function type, the name is optional.
    StringAttr maybeArgName;
    if (succeeded(p.parseOptionalIdentifier(maybeArgName, Token::colon)))
      name = maybeArgName;
  } else {
    StringRef argOrParam =
        kind == ArgListKind::kParamList || kind == ArgListKind::kFnTypeParamList
            ? "parameter"
            : "argument";
    if (p.parseIdentifier(name, "expected " + argOrParam + " name", &loc)) {
      // TODO: Scan ahead for better recovery.
      return failure();
    }
  }

  // Parse an optional type annotation: `":" ["*"] expression`. Omit the colon
  // if a name was not specified.  Bare lambda arg lists do not allow types.
  if (kind != ArgListKind::kBareLambdaArgList) {
    if (p.consumeIf(Token::colon) || !name) {
      SMLoc starLoc = p.getToken().getLoc();
      if (p.consumeIf(Token::star)) {
        if (variadicKind != VariadicKind::PosVarArg) {
          MojoInflightDiag diag = p.emitError(
              starLoc,
              "variadic unpacking with '*' requires a variadic argument");
          if (name) {
            diag.attachNote(loc)
                << "'" << name.getValue() << "' is not a variadic argument";
          }
          return failure();
        }

        if (kind == ArgListKind::kParamList ||
            kind == ArgListKind::kFnTypeParamList) {
          p.emitError(starLoc, "parameters must not be variadic packs");
          return failure();
        }

        variadicKind = VariadicKind::PackVarArg;
      }
      ExprNode *typeExprNode;
      if (p.parseStarredItem(typeExprNode))
        return failure();
      typeExpr = typeExprNode;
    }
  }

  // Set the name to empty string if it wasn't specified.
  if (!name)
    name = StringAttr::get(p.getContext());

  // Parse optional where clauses.
  while (p.getToken().isIdentifier() && p.getToken().getSpelling() == "where") {
    SMLoc whereLoc = p.consumeIdentifier().getLoc();
    if (kind == ArgListKind::kArgList || kind == ArgListKind::kFnTypeArgList) {
      p.emitError(loc,
                  "'where' clauses must be used with parameters and cannot "
                  "be used with arguments");
      return failure();
    }
    if (kind == ArgListKind::kParamList ||
        kind == ArgListKind::kFnTypeParamList) {
      auto diag = p.emitError(
          whereLoc,
          "'where' clauses inside parameter lists are no longer supported");
      if (kind == ArgListKind::kFnTypeParamList) {
        diag.attachNote(whereLoc)
            << "use a trailing 'where' clause after the result type of a "
               "'thin' function type instead";
      } else {
        diag.attachNote(whereLoc)
            << "use a trailing 'where' clause after the signature instead";
      }
    }
    // Parse the constraint for error recovery, then discard it: we already
    // diagnosed it above, and parameter-list `where` clauses are no longer
    // representable. A `where (cond, "msg")` message parses as a single
    // parenthesized expression; an `else "msg"` message needs discarding of
    // its own so the rest of the parameter list still parses.
    ExprNode *discarded = nullptr;
    if (p.parseExpression(discarded))
      return failure();
    if (p.consumeIf(Token::kw_else) && p.parseExpression(discarded))
      return failure();
  }

  // Parse an optional default argument value: `"=" expression`.
  SMLoc equalLoc;
  if (p.consumeIf(Token::equal, &equalLoc)) {
    if (p.parseExpression(initExpr))
      return failure();

    if (convention == kConventionMut || convention == kConventionOut) {
      p.emitError(equalLoc)
          << (convention == kConventionOut ? "'out'" : "'mut'")
          << " arguments must not have defaults" << initExpr->getRange();
      initExpr = nullptr;
    }

    // Default args and varargs don't mix.
    if (variadicKind != VariadicKind::None) {
      p.emitError(equalLoc, "variadic arguments must not have defaults")
          << initExpr->getRange();
      initExpr = nullptr;
    }
  }

  return success();
}

PassingKind ParsedArgument::getKWArgHandlingAsPassingKind() const {
  // Result slots are not handled through normal call argument resolution.
  if (isResultSlot(kgenConvention))
    return PassingKind::Implicit;

  switch (kwArgHandling) {
  case KWArgHandling::kInferred:
    return PassingKind::Inferred;
  case KWArgHandling::kPositionalOnly:
    return PassingKind::PosOnly;
  case KWArgHandling::kKeywordOnly:
    return PassingKind::KwOnly;
  case KWArgHandling::kPositionalOrKeyword:
    return PassingKind::PosOrKw;
  }
  llvm_unreachable("unhandled KWArgHandling");
}

/// This method handles the function argument list for a Python function.
/// Python has some pretty interesting rules where standalone '*' and '/'
/// markers (when used in place of an argument) actually change the
/// interpretation of other argument definitions by specifying how they behave
/// w.r.t. keyword arguments.  We check these here so the client doesn't
/// have to deal with them.
///
/// This classification logic is described here:
///   https://peps.python.org/pep-0570/#how-to-teach-this
///
/// 'resultArg' is non-null for argument lists, and allows handling of 'out'
/// arguments.
static ParseResult
parseArgOrParamList(ParserBase &p, SmallVectorImpl<ParsedArgument> &parsedArgs,
                    ParsedArgument *resultArg, ArgListKind kind) {
  // Figure out where to stop scanning.
  SmallVector<Token::Kind, 2> stopTokens;
  switch (kind) {
  case ArgListKind::kParamList:
  case ArgListKind::kFnTypeParamList:
    stopTokens.append({Token::r_square, Token::minus_greater});
    break;
  case ArgListKind::kFnTypeArgList:
  case ArgListKind::kArgList:
    stopTokens.push_back(Token::r_paren);
    break;
  case ArgListKind::kBareLambdaArgList:
    // Stop at `:`(body expr), `->` (ret type) and `{` (captures). We currently
    // support parsing expression like `lambda {} -> None`, just extend the same
    // pattern to bare arg list as well (but should we?).
    stopTokens.append({Token::colon, Token::minus_greater, Token::l_brace});
    break;
  }

  // As we parse all of the arguments and the keyword arguments and markers, we
  // resolve the markers and check the invariants.  Python's parameter grammar
  // embeds checking for `/` and `*` into it, but we do this ad-hoc for
  // simplicity, according to the following rules:
  //
  //   1) Only one '/' and '*' marker may exist in the parameter list.
  //   2) They are specified in that order.
  //   3) `/` cannot be first, and '*' cannot be last in the list.
  //
  // See this for more information:
  // https://peps.python.org/pep-0570/#how-to-teach-this
  bool hasSlashSlashMarker = false, hasSlashMarker = false,
       hasStarMarker = false;
  auto defaultKWArgHandling = KWArgHandling::kPositionalOrKeyword;

  StringRef argOrParam =
      kind == ArgListKind::kParamList || kind == ArgListKind::kFnTypeParamList
          ? "parameter"
          : "argument";

  // This is invoked when we see a '//' marker.
  auto handleSlashSlashMarker = [&](SMLoc loc) {
    if (hasSlashSlashMarker) {
      p.emitError(loc, "cannot have two '//' markers in the same ")
          << argOrParam << " list";
      return;
    }
    if (hasSlashMarker) {
      p.emitError(loc, "cannot specify '//' marker after '/' marker in ")
          << argOrParam << " list";
      return;
    }
    if (hasStarMarker) {
      p.emitError(loc, "cannot specify '//' marker after '*' marker in ")
          << argOrParam << " list";
      return;
    }
    if (parsedArgs.empty()) {
      p.emitError(loc, "'//' marker cannot be used at the start of the ")
          << argOrParam << " list";
    }

    // Ok, process it by changing all parameter we've seen to be inferred only.
    // The remaining ones will stay kPositionalOrKeyword.
    for (ParsedArgument &arg : parsedArgs) {
      arg.kwArgHandling = KWArgHandling::kInferred;
    }

    hasSlashSlashMarker = true;
  };

  // This is invoked when we see a '/' marker.
  auto handleSlashMarker = [&](SMLoc loc) {
    if (hasSlashMarker) {
      p.emitError(loc, "cannot have two '/' markers in the same ")
          << argOrParam << " list";
      return;
    }
    if (hasStarMarker) {
      p.emitError(loc, "cannot specify '/' marker after '*' marker in ")
          << argOrParam << " list";
      return;
    }
    if (parsedArgs.empty()) {
      p.emitError(loc, "'/' marker cannot be used at the start of the ")
          << argOrParam << " list";
    }

    // Ok, process it by changing all arguments we've seen that aren't inferred
    // to be positional only. The remaining ones will stay kPositionalOrKeyword.
    for (ParsedArgument &arg : parsedArgs)
      if (arg.kwArgHandling != KWArgHandling::kInferred)
        arg.kwArgHandling = KWArgHandling::kPositionalOnly;
    hasSlashMarker = true;
  };

  // This is invoked when we see a '*' marker or '*arg' argument.
  auto handleStarMarker = [&](SMLoc loc, bool isMarker) -> ParseResult {
    if (hasStarMarker) {
      return p.emitError(loc, "cannot have two '*' markers in the same ")
             << argOrParam << " list";
    }

    // Diagnose '*' marker at end of argument list for completeness.
    if (p.getToken().isAny(stopTokens) && isMarker) {
      p.emitError(loc, "'*' marker is not allowed at end of ")
          << argOrParam << " list";
    }

    // From now on, any parsed arguments are keyword only.
    defaultKWArgHandling = KWArgHandling::kKeywordOnly;
    hasStarMarker = true;

    return success();
  };

  // This parses either an argument or a keyword argument specifier.
  bool foundName = false;
  bool foundKwargs = false;
  auto parseArgument = [&]() -> ParseResult {
    auto marker = KWArgMarkerInfo::kNotMarker;
    ParsedArgument arg;
    arg.kwArgHandling = defaultKWArgHandling;
    if (arg.parse(p, marker, kind))
      return failure();

    // If we have a **arg then it must be the last argument.
    if (foundKwargs) {
      return p.emitError(arg.loc, "'**' marker must be at end of ")
             << argOrParam << " list";
    }

    // If this argument is just a marker, process it.
    if (marker == KWArgMarkerInfo::kSlashSlash) {
      handleSlashSlashMarker(arg.loc);
      return success();
    }
    if (marker == KWArgMarkerInfo::kSlash) {
      handleSlashMarker(arg.loc);
      return success();
    }
    if (marker == KWArgMarkerInfo::kStar)
      return handleStarMarker(arg.loc, /*isMarker=*/true);

    if (arg.name.empty()) {
      if (foundName)
        return p.emitError(arg.loc, "unnamed ")
               << argOrParam << " cannot follow named " << argOrParam;

      if (hasSlashMarker || hasStarMarker)
        return p.emitError(arg.loc, "unnamed ")
               << argOrParam << " cannot follow '/' or '*'";
    } else {
      foundName = true;
    }

    // Otherwise, if this is a varargs marker, handle it as a marker and an
    // argument.
    if (arg.variadicKind == VariadicKind::PosVarArg ||
        arg.variadicKind == VariadicKind::PackVarArg)
      if (failed(handleStarMarker(arg.loc, /*isMarker=*/false)))
        return failure();

    if (arg.variadicKind == VariadicKind::KwVarArg) {
      foundKwargs = true;

      if (kind == ArgListKind::kParamList ||
          kind == ArgListKind::kFnTypeParamList) {
        return p.emitError(arg.loc,
                           "variadic keyword parameters not supported yet");
      }
      if (arg.convention != ParsedArgument::kConventionUnspec &&
          arg.convention != ParsedArgument::kConventionVar) {
        return p.emitError(
            arg.loc,
            "non-owned variadic keyword arguments are not supported yet");
      }
      if (arg.convention == ParsedArgument::kConventionUnspec) {
        // With no convention written, the argument starts at its '**' token,
        // so the cursor captured at argument start points at it.
        SMLoc starStarLoc = arg.cursor.getToken().getLoc();
        p.emitError(starStarLoc,
                    "variadic keyword arguments only support the 'var' "
                    "convention; add 'var' before '**'")
            << FixIt::insertBeforeToken(starStarLoc, "var ");
        arg.convention = ParsedArgument::kConventionVar;
      }
    }

    // If this argument is an "out" argument, process it as a result.
    if (arg.convention == ParsedArgument::kConventionOut) {
      if (!resultArg)
        return p.emitError(arg.loc, "parameters cannot be 'out'");
      if (resultArg->convention == ParsedArgument::kConventionOut)
        return p.emitError(arg.loc,
                           "function may not have multiple 'out' arguments");
      *resultArg = arg;
      return success();
    }

    // Otherwise just remember the argument.
    parsedArgs.push_back(arg);
    return success();
  };

  // Parse a list of arguments and keyword argument specifiers.  Each argument
  // will leave its `kwargHandling` default initialized.
  if (p.parseCommaSeparatedList(parseArgument, stopTokens))
    return failure();

  // We allow specifying signatures with only positional-only arguments if all
  // the argument names are omitted, i.e. `def(Int, Int) -> Int` is the same as
  // `def(Int, Int, /) -> Int`.
  bool allUnnamedPosOnly = !foundName && !hasSlashMarker && !hasStarMarker;
  for (ParsedArgument &arg : parsedArgs) {
    if (!arg.name.empty() ||
        arg.kwArgHandling == KWArgHandling::kPositionalOnly ||
        arg.kwArgHandling == KWArgHandling::kInferred ||
        arg.variadicKind != VariadicKind::None)
      continue;
    if (!allUnnamedPosOnly)
      return p.emitError(arg.loc, "unnamed ")
             << argOrParam << " must be positional-only";
    arg.kwArgHandling = KWArgHandling::kPositionalOnly;
  }

  return success();
}

//===----------------------------------------------------------------------===//
// Parameter signature implementation
//===----------------------------------------------------------------------===//

/// Helper to emit a consistent error message when a required argument or
/// parameter follows a optional one.
static MojoInflightDiag emitOptionalAfterRequired(IREmitter &emitter,
                                                  const ParsedArgument &arg,
                                                  StringRef argOrParam) {
  std::string kindStr = arg.kwArgHandling == KWArgHandling::kKeywordOnly
                            ? "keyword-only"
                            : "positional";
  return emitter.emitError(arg.loc, "required ")
         << kindStr << " " << argOrParam << " follows optional " << kindStr
         << " " << argOrParam << "; change the ordering";
}

/// Helper to emit a default argument/parameter value. Variadic and pack
/// arguments/parameters get a placeholder default iff there are already
/// defaults in the given array of default (i.e. only if a variadic comes after
/// an optional argument/parameter).
/// The default value is returned if available, otherwise a null PValue is
/// returned.
static PValue emitDefault(ArrayRef<ParsedArgument> args, unsigned argIdx,
                          ASTType type, SmallVectorImpl<TypedAttr> &defaults,
                          IREmitter &emitter, ExprContext exprContext) {
  const ParsedArgument &arg = args[argIdx];
  if (const ExprNode *initExpr = arg.initExpr) {
    // If the type is parametric, then we have to be careful about emitting the
    // initializer - we can't check to see if the argument satisfies type
    // conversions until it is used.  However, our IR representation cannot
    // support representing UValues.  If the default value is one, we try to
    // emit it as the parametric argument type anyway.  This resolves more {}'s.
    SmallVector<ParamDeclRefAttr> paramUses;
    emitter.shared.collectParamRefsInType(type, paramUses);

    if (paramUses.empty()) {
      if (auto value = emitter.emitExprPValue(initExpr, exprContext, type))
        return value;
    } else if (auto irValue = emitter.emitExpr(initExpr, exprContext);
               irValue && !isa<UnresolvedType>(type)) {
      // TODO: We don't allow a default expression on a arg/param unresolved
      // type at the moment, we might be able to extend Mojo to support it
      // later if desired.
      //
      // Emit in two stages to handle UValues.
      auto cv = irValue.getIfCValue();
      if (!cv) {
        // If we have a uvalue, we need to emit the UValue as the contextual
        // type to resolve things like {}.
        if (auto lambda = irValue.getIfLambda()) {
          auto ctxSig = sugarDynCast<FnTypeGeneratorType>(type);
          if (!ctxSig) {
            if (auto trait = dyn_cast<TraitType>(type.extractMetaType())) {
              if (auto expected = extractClosureSymbol(emitter.shared, trait)) {
                ctxSig = emitter.shared.getClosureFnSigWithoutSelf(expected);
              }
            }
          }
          // At this point, if we still don't have the contextual type.
          // It has to be thin in order to be emitted as a default PValue.
          cv = lambda.emitAsCValue(emitter, ctxSig, true);
        } else {
          cv = emitter.emitExprCValue(initExpr, exprContext, type);
        }
      }

      if (cv) {
        if (auto value = emitter.emitPValue({cv, initExpr}, exprContext))
          return value;
      }
    }
    arg.isErroneous = true;
    return UnknownAttr::get(type);
  }

  auto hasAnyPosDefaults = [&]() -> bool {
    return llvm::any_of(llvm::zip(args, defaults), [](auto pair) {
      // Default value on inferred parameters is allowed, since inferred
      // parameters can only be overwritten by keywords, so it does not leads to
      // ambiguity.
      return std::get<0>(pair).kwArgHandling != KWArgHandling::kInferred &&
             std::get<1>(pair) != TypedAttr();
    });
  };

  // If we have a variadic argument, we add a placeholder default value so
  // that invariants about default values always correspond to the trailing
  // arguments. This allows us the have default values before a variadic.
  if (arg.variadicKind != VariadicKind::None && hasAnyPosDefaults())
    return UnknownAttr::get(mlir::NoneType::get(type.mlirType.getContext()));

  // Diagnose an invalid missing default argument: if we have any positional
  // defaults, then we require all the rest to have defaults until the
  // keyword-only section.
  // We allow any keyword-only/inferred parameter to have defaults: They
  // can not cause any ambiguity since they all need to be specified by name.
  if (arg.kwArgHandling != KWArgHandling::kKeywordOnly &&
      arg.kwArgHandling != KWArgHandling::kInferred &&
      arg.kgenConvention != ArgConvention::ByRefResult &&
      arg.kgenConvention != ArgConvention::ByRefError && hasAnyPosDefaults()) {
    MojoInflightDiag diag = emitOptionalAfterRequired(
        emitter, arg,
        exprContext == EC_DefaultParam ? "parameter" : "argument");
    if (arg.typeExpr)
      diag << arg.typeExpr->getRange();
    arg.isErroneous = true;
    return UnknownAttr::get(type);
  }

  // No default value for this argument.
  return PValue();
}

/// Returns true if `type` is spelled with an alias that signatures keep.
/// `Scalar` is excluded since keeping it would rebind every scalar argument at
/// every method call and its sugar is special cased in the printer.
static bool isKeptAlias(ASTType type, LIT::StructType structType) {
  auto paramType = dyn_cast<ParamType>(type.mlirType);
  auto aliasSugar = dyn_cast_if_present<SugarAttr>(
      paramType ? paramType.getParam() : nullptr);
  return aliasSugar && aliasSugar.getAliasDeclRef() &&
         !isScalarSIMDType(structType);
}

/// Checks that an implicit parameter of type `paramType`, about to be prepended
/// as an inferred parameter, only depends on parameters that are inferred
/// themselves: implicit parameters declared before it (`siblingNames`),
/// inferred parameters declared earlier in the same list (`earlierParams`), or
/// parameters of an enclosing declaration. Consider something like:
///   struct T1[mut: Bool, value: TakesBool[mut]]: ...
///   struct T2[m: Bool, n: T1[m, _]]:
/// it would be incorrect to transform this into:
///   struct T2[IMP: TakesBool[m], //, m: Bool, n: T1[m, _]]:
/// because IMP would use m before it is declared. Diagnoses at `loc` and
/// returns failure on a bad dependency.
static LogicalResult
checkPrependedParamDeps(Type paramType, ArrayRef<StringAttr> siblingNames,
                        ArrayRef<ParamDeclAttr> earlierParams,
                        ArrayRef<PassingKind> earlierPassingKinds,
                        ASTDecl &declScope, SMLoc loc) {
  SharedState &shared = declScope.getShared();
  auto isDeclaredParam = [](ASTDecl *scope, ParamDeclRefAttr paramRef) -> bool {
    auto userName = StringAttr::get(
        scope->getContext(), KGEN::demangleParameterName(paramRef.getName()));
    if (ArrayRef<ASTDecl *> decls = scope->lookup(userName); !decls.empty()) {
      for (auto decl : decls)
        if (CValue cv = decl->getIfIRValue())
          return cv.getIfPValue() && isEqualCanon(cv.getIfPValue(), paramRef);
    }
    return false;
  };

  bool hadFailure = false;
  SmallVector<ParamDeclRefAttr> paramUses;
  shared.collectParamRefsInType(paramType, paramUses);
  // A type can reference the same parameter more than once; check each once.
  llvm::SmallDenseSet<StringAttr, 4> checkedNames;
  // This is O(n^2) but the N's are small.
  for (ParamDeclRefAttr paramUse : paramUses) {
    if (!checkedNames.insert(paramUse.getName()).second)
      continue;
    // Check to see if it is an earlier part of the type for this argument.
    std::optional<PassingKind> passingKind;
    if (llvm::is_contained(siblingNames, paramUse.getName()))
      passingKind = PassingKind::Inferred;
    // Otherwise, it must be something part of the enclosing param list.
    if (!passingKind.has_value()) {
      // Make sure to iterate over the decls (not the user-facing names)
      // because those don't get mangled when params shadow.
      for (auto [decl, kind] :
           llvm::zip_equal(earlierParams, earlierPassingKinds)) {
        if (paramUse.getName() == decl.getName()) {
          passingKind = kind;
          break;
        }
      }
    }
    // If we didn't find it, check to see if it is on the enclosing struct.
    if (!passingKind.has_value()) {
      // We can not reuse ASTDecl::lookupParamReference here, as the parent
      // decl might not have been fully resolved yet. E.g.,
      // def [T : AnyType, F : def [Param[T, _]]() ]()
      // when auto parameterized `[Param[T, _]`, `T` has not been put into
      // the parameter list of the holding function yet.
      //
      // Any parameters from it are fine.
      if (isDeclaredParam(&declScope, paramUse))
        passingKind = PassingKind::Inferred;
    }

    if (!passingKind.has_value()) {
      shared.emitError(loc, "INTERNAL ERROR: inferred parameter of type ")
          << paramType << " depends on unresolved parameter "
          << paramUse.getName() << "; please file a compiler bug";
      hadFailure = true;
    } else if (*passingKind != PassingKind::Inferred) {
      // It is common to hit this with variadic packs.
      auto diag = shared.emitError(loc);
      if (auto paramListType = dyn_cast<ParamListType>(paramType)) {
        diag << "element type parameter " << paramListType.getElementType()
             << " must be an 'inferred' parameter";
        // The message doesn't name the offending parameter, so one is enough.
        return failure();
      } else {
        diag << "inferred parameter of type " << paramType
             << " cannot depend on non-inferred parameter "
             << paramUse.getName();
      }
      hadFailure = true;
    }
  }
  return failure(hadFailure);
}

TypeCheckedParamList::DeferredTypingScope::DeferredTypingScope(
    TypeCheckedParamList &paramList, IREmitter *emitter, StringAttr argName,
    bool append)
    : paramList(paramList), emitter(emitter), append(append) {
  if (argName)
    context.implicitParams.emplace(paramList.declScope, /*prefix=*/argName);
  if (emitter) {
    assert(!emitter->deferredTypingContext &&
           "an emitter is in one deferred typing scope at a time");
    emitter->deferredTypingContext = &context;
  }
}

TypeCheckedParamList::DeferredTypingScope::~DeferredTypingScope() {
  if (emitter)
    emitter->deferredTypingContext = nullptr;
  SmallVector<ImplicitParamManager::PendingParam> pending;
  if (context.implicitParams)
    pending = context.implicitParams->takePending();
  if (pending.empty()) {
    llvm::append_range(paramList.deferredConstraints,
                       context.deferredConstraints);
    return;
  }

  // Deferred constraints this type raised on its own holes are auto-propagated
  // onto this signature as necessary without needing the user to specify.
  // TODO(MOCO-5245): This is a very rough categorization. We should either make
  // the categorization more granular (by splitting top-level conjunctions) or
  // find a better way to auto-propagate constraints.
  llvm::SmallDenseSet<StringAttr, 4> pendingNames;
  for (const ImplicitParamManager::PendingParam &param : pending)
    pendingNames.insert(param.decl.getName());
  auto refersToPending = [&](const DeferredConstraint &deferral) {
    return deferral.constraint.getProposition()
        .walk([&](ParamDeclRefAttr ref) {
          return pendingNames.contains(ref.getName()) ? WalkResult::interrupt()
                                                      : WalkResult::advance();
        })
        .wasInterrupted();
  };
  for (const DeferredConstraint &deferral : context.deferredConstraints) {
    if (refersToPending(deferral)) {
      paramList.emittedBodyConstraints.push_back(deferral.constraint);
      paramList.declScope.insertKnownAssumptions({deferral.constraint});
    } else {
      paramList.deferredConstraints.push_back(deferral);
    }
  }

  if (!append) {
    // Only this argument's own implicit parameters can precede each one.
    SmallVector<StringAttr> siblingNames;
    for (const ImplicitParamManager::PendingParam &param : pending) {
      if (failed(checkPrependedParamDeps(
              param.decl.getType(), siblingNames, paramList.paramDeclAttrs,
              paramList.passingKinds, paramList.declScope, param.loc)))
        paramList.hadImplicitParamErrors = true;
      siblingNames.push_back(param.decl.getName());
    }
  }
  auto decls = llvm::map_range(
      pending, [](const ImplicitParamManager::PendingParam &param) {
        return param.decl;
      });

  size_t insertPt;
  if (append) {
    insertPt = paramList.paramDeclAttrs.size();
  } else {
    insertPt = 0;
    while (insertPt < paramList.paramDeclAttrs.size() &&
           paramList.passingKinds[insertPt] == PassingKind::Inferred)
      ++insertPt;
  }

  auto insertN = [&](auto &dst, auto value) {
    dst.insert(dst.begin() + insertPt, pending.size(), value);
  };
  paramList.paramDeclAttrs.insert(paramList.paramDeclAttrs.begin() + insertPt,
                                  decls.begin(), decls.end());
  auto declNames =
      llvm::map_range(decls, [](ParamDeclAttr decl) { return decl.getName(); });
  paramList.names.insert(paramList.names.begin() + insertPt, declNames.begin(),
                         declNames.end());
  insertN(paramList.passingKinds,
          append ? PassingKind::Implicit : PassingKind::Inferred);
  // Auto-parameterized parameters are never variadic: the variadic-ness of
  // `*xs: SomeType` is carried by the user's own parameter. Any parameters
  // synthesized for holes on the element type are not themselves variadic.
  // Even if the element type's hole was declared variadic, the
  // auto-parameterized version is not.
  insertN(paramList.variadicKinds, VariadicKind::None);
  insertN(paramList.defaults, TypedAttr());
  insertN(paramList.locations, SMLoc());
}

/// Given a type that potentially has all of its parameters unbound, implicitly
/// add the parameter declarations to the function parameters. For example, a
/// struct type can be partially bound. This function implicitly adds a
/// parameter declaration to the function for each unbound struct parameter and
/// binds the struct type to reference those parameters.
///
/// For function types, if the capture origin set parameter is unbound, an
/// implicit parameter for it is added, and a function type of the capture
/// origin set parameter bound to it is returned.
///
/// Parameters can be either added to the end of the parameter as `Implicit`
/// passing-kind parameters if `append` is set (this is used for unbound
/// arguments), or added to the beginning of the parameter list as `Inferred`
/// passing-kind parameters (this is used for unbound parameters).
///
/// If `bindUnboundGeneratorTypes` is set, then we're in a context (like
/// arguments) where we need a concrete type.  This should be false for
/// parameter lists, because they can take unbound (e.g.) function types whose
/// parameters are bound in the body of the declaration.
///
/// On failure, this returns null.
static ASTType addImplicitTypeParams(StringAttr argName, ASTType type,
                                     TypeCheckedParamList &paramList,
                                     bool append, SMLoc loc,
                                     bool bindUnboundGeneratorTypes = true) {
  if (!type) // Propagate an error.
    return {};

  auto &shared = paramList.shared;
  TypeCheckedParamList::DeferredTypingScope deferredTypingScope(
      paramList, /*emitter=*/nullptr, argName, append);
  DeferredTypingContext &deferredTypingContext =
      deferredTypingScope.getContext();

  // The parameter decl references that will be used to fully bind the type,
  // plus a parameter evaluator we use to progressively refine the type.
  SmallVector<TypedAttr> paramValues;
  ParameterEvaluator evaluator = shared.getParameterEvaluator();

  // Re-attach an auto-parameterized generator's trailing `where` (body)
  // constraints to the enclosing parameter list (rebinding their index refs to
  // the just-declared parameters) so they are still checked once the
  // generator's parameters are inferred; must be called after those parameters
  // are declared.
  auto propagateBodyConstraints = [&](PogListAttr srcParamList) {
    for (ConstraintAttr bodyConstraint : srcParamList.getBodyConstraints()) {
      TypedAttr remappedProp =
          evaluator.getReboundAttribute(bodyConstraint.getProposition());
      auto remapped = ConstraintAttr::get(remappedProp, bodyConstraint.getLoc(),
                                          bodyConstraint.getMessage());
      paramList.emittedBodyConstraints.push_back(remapped);
      paramList.declScope.insertKnownAssumptions({remapped});
    }
  };

  // This functor adds a single parameter to the parameter list.
  auto declareAndAddParam = [&](Type type, StringRef name) {
    ParamDeclAttr paramDecl = deferredTypingContext.declareImplicitParam(
        evaluator.getReboundType(type), name, loc);
    paramValues.push_back(ParamDeclRefAttr::get(paramDecl));
    evaluator.appendIndexBinding(paramValues.back());
  };

  // First check for a function type.
  // FIXME: We need an AnyFunction metatype.
  if (auto sig = sugarDynCast<FnTypeGeneratorType>(type)) {
    TypedAttr origins = sig.getCaptureOrigins();
    if (!isa<GeneratorAttr>(origins))
      return type;
    declareAndAddParam(cast<GeneratorType>(origins.getType()).getBody(),
                       "__origins__");
    return sig.getWithCaptureOrigins(paramValues.back());
  }

  // Auto-parameterize generator typed values.
  if (auto paramType = sugarDynCast<ParamType>(type)) {
    if (auto genType =
            dyn_cast<GeneratorType>(paramType.getParam().getType())) {
      PogListAttr genParamList = genType.getParamListAttrs();
      ArrayRef<PogMetadataAttr> pogs = genParamList.getPogs();
      for (auto [idx, type] : llvm::enumerate(genType.getInputParamTypes()))
        declareAndAddParam(type, pogs[idx].getName());
      propagateBodyConstraints(genParamList);
      TypedAttr generator = paramType.getParam();
      // The generator's trailing constraints were re-attached to the enclosing
      // parameter list above, so they'll be guaranteed to be satisfied under
      // this context. Discharge them all.
      llvm::BitVector dischargedMask(genParamList.getBodyConstraints().size(),
                                     true);
      DenseBoolArrayAttr discharged =
          KGEN::getDenseBoolArrayAttr(generator.getContext(), dischargedMask);
      return BindParamsAttr::get(generator.getContext(), generator, paramValues,
                                 discharged, &shared.getEvaluationContext());
    }
  }

  // A struct type or struct metatype has all of its parameters bound, so no
  // parameter is added. Drop the sugar it is spelled with, except an alias that
  // signatures keep.
  if (auto metatype =
          sugarDynCastIfPresent<StructMetaType>(type.extractMetaType())) {
    if (isKeptAlias(type, metatype.getType()))
      return type;
    return metatype.getType();
  }
  if (auto metatype = sugarDynCast<StructMetaType>(type))
    return metatype;

  if (auto gen = sugarDynCast<GeneratorType>(type)) {
    // Always auto-param a `type_of(ParamStruct[_])` expression, this is to
    // support `def __merge_with__[other_type: type_of(ParamStruct[_])]`.
    //
    // TODO: does it worth for us to bend the language for that specific
    // (rare) use cases?
    // TODO: we should have a syntactical way to opt-out/in
    // auto-parameterization instead of relying on implicit rules.
    bool bindUnbound = bindUnboundGeneratorTypes ||
                       sugarIsa<LIT::StructMetaType>(gen.getBody());

    if (bindUnbound) {
      PogListAttr genParamList = gen.getParamListAttrs();
      ArrayRef<PogMetadataAttr> pogs = genParamList.getPogs();
      for (auto [idx, type] : llvm::enumerate(gen.getInputParamTypes()))
        declareAndAddParam(type, pogs[idx].getName());
      propagateBodyConstraints(genParamList);
      return gen
          .getSpecializedGenerator(
              ParamsBindingArrayAttr::get(gen.getContext(), paramValues),
              &shared.getEvaluationContext(), shared.translateLocation(loc))
          .getInstantiatedBody();
    }
  }

  return type;
}

// If this argument is a homogenous variadic parameter like "*args: SomeType"
// then the process it into a ParameterList or TypeList.
static ASTType typeCheckVariadicParams(ASTType elementType, ParsedArgument &arg,
                                       IREmitter &emitter,
                                       TypeCheckedParamList &tcParamList) {
  assert(arg.variadicKind == VariadicKind::PosVarArg &&
         "this applies to variadic arguments");

  if (isa<UnresolvedType>(elementType)) {
    assert(tcParamList.partial);
    return elementType;
  }

  // Any _'s in the argument type get autoparameterized before we form something
  // around it.
  elementType = addImplicitTypeParams(arg.name, elementType, tcParamList,
                                      /*append=*/true, arg.loc);
  if (!elementType)
    return {};

  // Form a ParameterList/TypeList type.
  ASTType listType;
  auto elementMetaType = elementType.extractMetaType();

  bool isValueList = sugarIsa<StructMetaType>(elementMetaType) ||
                     sugarIsa<NonStructTypeType>(elementMetaType) ||
                     sugarIsa<TraitType>(elementMetaType);
  if (isValueList)
    listType = emitter.shared.lookupBuiltinType("ParameterList",
                                                emitter.declScope, arg.loc);
  else
    listType = emitter.shared.lookupBuiltinType("TypeList", emitter.declScope,
                                                arg.loc);

  if (isa<TypeCheckErrorType>(listType))
    return listType; // Sanity check the returned VariadicList declaration.
  ASTDecl *listDecl = listType.getDecl(emitter.shared);

  // We expect:
  //   ParameterList[T: AnyType, //, values: KGENParamListType[T]](
  if (!listDecl) {
    emitter.emitError(arg.loc, "malformed ParameterList");
    return {};
  }
  auto *structDecl = dyn_cast<StructASTDecl>(listDecl);
  StructDeclOp structDeclOp = structDecl ? structDecl->getOp() : nullptr;
  if (!structDeclOp || structDeclOp.getParams().size() != 2) {
    emitter.emitError(arg.loc, "malformed ParameterList");
    return {};
  }

  // The element type parameter is infer-only, so it binds by keyword. Take
  // the keywords from the declaration so the library owns the names.
  auto paramName = [&](unsigned idx) {
    return StringAttr::get(
        emitter.getContext(),
        demangleParameterName(structDeclOp.getParams()[idx].getName()));
  };
  ParamBindings bindings(emitter.declScope, arg.typeExpr);
  bindings.add(arg.typeExpr, PValue(elementType), paramName(0));
  bindings.addUnprovided(arg.typeExpr, paramName(1));

  ASTType result = specializeStruct(bindings, structDeclOp, listDecl);
  if (!result)
    return {};

  // Add the !kgen.param_list parameter to the parameter list.  It is possible
  // the element type is a non-inferred parameter, so "append" this.
  return addImplicitTypeParams(arg.name, result, tcParamList,
                               /*append=*/false, arg.loc);
}

TypeCheckedParamList::TypeCheckedParamList(ASTDecl &declScope, bool partial)
    : declScope(declScope), shared(declScope.getShared()), partial(partial) {}

std::optional<TypeCheckedParamList>
TypeCheckedParamList::create(ParsedParamList &parsedParams, ASTDecl &declScope,
                             bool partial) {
  TypeCheckedParamList result(declScope, partial);
  result.stagedBodyConstraints = std::move(parsedParams.bodyConstraints);

  // Resolve each of the parameter declarations.
  IREmitter emitter(declScope, EC_Type);
  bool hasErrors = false;

  IndexRefRemapper remapper(ArrayRef<ParamDeclAttr>{});
  for (auto [argIdx, arg] : llvm::enumerate(parsedParams.params)) {
    // Check for things supported in arguments that are not supported in
    // parameters.
    ASTType type;
    if (arg.typeExpr) {
      // Holes in a variadic element type are appended, matching
      // `typeCheckVariadicParams`.
      bool append = arg.variadicKind == VariadicKind::PosVarArg;
      [[maybe_unused]] size_t numParams = result.paramDeclAttrs.size();
      {
        DeferredTypingScope deferredTypingScope(result, &emitter, arg.name,
                                                append);
        type = emitter.emitExprType(arg.typeExpr, TypeStrictness::kIncomplete);
        assert(result.paramDeclAttrs.size() == numParams &&
               "parameter list changed under a deferred typing scope");
      }
    } else if (partial) {
      // TODO: handle variadic parameters in a partial signature.
      type = UnresolvedType::get(declScope.getContext());
    } else {
      emitter.emitError(arg.loc, "parameters must always have a type");
      arg.isErroneous = true;
      hasErrors = true;
    }
    if (!type) {
      type = emitter.shared.getTypeCheckErrorType();
      arg.variadicKind = VariadicKind::None;
      hasErrors = true;
    }

    // We type check variadicKind and may need to change it, so copy it.
    auto variadicKind = arg.variadicKind;
    assert(variadicKind != VariadicKind::PackVarArg &&
           "parameters may not be variadic packs");

    // Variadics turn into ParameterList or TypeList.
    if (variadicKind == VariadicKind::PosVarArg) {
      type = typeCheckVariadicParams(type, arg, emitter, result);
      if (!type)
        arg.variadicKind = VariadicKind::None;
    }

    type = addImplicitTypeParams(arg.name, type, result,
                                 /*append=*/false, arg.loc,
                                 /*bindUnboundGeneratorTypes=*/false);
    if (!type) {
      type = emitter.shared.getTypeCheckErrorType();
      hasErrors = true;
    }

    // Emit default parameter values if present. An error would have been
    // emitted if failed.
    PValue defaultVal;
    defaultVal = emitDefault(parsedParams.params, argIdx, type, result.defaults,
                             emitter, EC_DefaultParam);
    result.defaults.push_back(defaultVal);

    // TODO: Parameter decls should support conventions at some point.
    if (arg.convention != ParsedArgument::kConventionUnspec) {
      emitter.emitError(arg.loc, "parameters must always be passed by-value");
      hasErrors = true;
    }

    // Bind the parsed type expression so references from other parameters
    // can be resolved. The parameter names in ParamDeclAttr are mangled with
    // the location so that parameter names in mojo are unique in the IR.
    auto newDecl = ParamDeclAttr::get(
        declScope.mangleUserDefinedParamName(arg.name), type);
    result.paramDeclAttrs.push_back(newDecl);
    result.locations.push_back(arg.loc);

    // The unmangled names are also collected to aid keyword parameter binding.
    result.passingKinds.push_back(arg.getKWArgHandlingAsPassingKind());
    result.names.push_back(arg.name);
    result.variadicKinds.push_back(variadicKind);

    auto &resolvedDecl = emitter.getDeclResolver().addFullyResolvedDecl(
        PValue(ParamDeclRefAttr::get(newDecl)), arg.name, arg.loc, &declScope);
    resolvedDecl.setArgOrParamNumber(static_cast<ssize_t>(argIdx),
                                     /*isParameter=*/true);
    result.paramASTDecls.push_back(&resolvedDecl);
    emitter.shared.notifyListenerOnParameterDecl(resolvedDecl, arg.loc);
    remapper.appendParamDecl(newDecl);
  }

  if (hasErrors || result.hadImplicitParamErrors)
    return std::nullopt;
  return result;
}

void TypeCheckedParamList::emitBodyConstraints() {
  SharedState &shared = declScope.getShared();
  IREmitter constraintEmitter(declScope, EC_Requires);
  for (const ParsedConstraint &constraint : stagedBodyConstraints) {
    RValue prop =
        constraintEmitter.emitExprScalarBool(constraint.propExpr, EC_Requires);
    if (!prop) {
      constraintEmitter.emitError(constraint.loc,
                                  "failed to emit constraint expression");
      continue;
    }

    PValue propVal = prop.getIfPValue();
    if (!propVal) {
      constraintEmitter.emitErrorForDynamicValueInParameter(constraint.loc);
      continue;
    }

    // Translate location without any DebugInfo scope since this metadata is
    // purely frontend use and never ends up in DWARF.
    auto bodyConstraint = ConstraintAttr::get(
        propVal, shared.diags.translateLocation(constraint.loc),
        constraint.message);
    emittedBodyConstraints.push_back(bodyConstraint);

    // Insert the constraint into the param-list's declScope immediately
    // so that subsequent constraint expressions can reference it.
    declScope.insertKnownAssumptions({bodyConstraint});
  }

  // Now that all body constraints have been emitted and added as known
  // assumptions on `declScope`, try to discharge each body constraint that
  // was deferred while emitting parameter declaration types and the function
  // signature. A deferred constraint is "discharged" if the body constraints
  // (together with the rest of the scope's known assumptions) now imply it;
  // otherwise we surface a hard error pointing at the original binding site.
  for (const DeferredConstraint &deferral : deferredConstraints) {
    SmallVector<ConstraintAttr> stillUnprovable;
    std::optional<MojoInflightDiag> violationDiag;
    auto getDiag = [&](std::optional<SMLoc> loc) -> MojoInflightDiag & {
      violationDiag = shared.emitError(loc ? *loc : deferral.deferralLoc);
      return *violationDiag;
    };
    TriBool result = LIT::canDischargeConstraintsInScope(
        declScope, /*paramListAttr=*/PogListAttr(), {deferral.constraint},
        /*origConstraints=*/{}, getDiag, &stillUnprovable,
        /*evaluator=*/nullptr, shared.noAssumptions);
    if (result.isTrue())
      continue;

    if (result.isUnknown()) {
      MojoInflightDiag diag = shared.emitError(deferral.deferralLoc)
                              << "invalid bindings in signature: lacking "
                                 "evidence to prove correctness";
      for (ConstraintAttr unprovable : stillUnprovable) {
        LIT::emitConstraintInconclusive(shared.getDeclResolver(), diag,
                                        unprovable);
        // Point the user at the signature they're defining.
        diag.attachNote(declScope.getLoc())
            << "add a trailing 'where' clause that requires "
            << unprovable.getProposition();
      }
    }
    // For `Violated`, `getDiag` was invoked and
    // `canDischargeConstraintsInScope` populated `violationDiag` with a
    // "violated constraint" message plus per-constraint notes. It will commit
    // when `violationDiag` goes out of scope.
  }
}

PogListAttr TypeCheckedParamList::getParamListAttr() const {
  // In a parameter list, any variadic list is claimed to be ImmMem.
  std::optional<ArgConvention> origVariadicConvention;
  for (auto var : variadicKinds) {
    if (var != VariadicKind::None)
      origVariadicConvention = ArgConvention::ImmMem;
  }

  return PogListAttr::get(shared.getContext(), names, passingKinds,
                          variadicKinds, defaults, origVariadicConvention,
                          emittedBodyConstraints);
}

//===----------------------------------------------------------------------===//
// ParsedConstraint Implementation
//===----------------------------------------------------------------------===//

ParseResult ParsedConstraint::parse(ParserBase &p,
                                    std::optional<size_t> stmtIndent) {
  loc = p.getToken().getLoc();

  // Parse the constraint expression into a local; the two message spellings
  // below split it into the final `propExpr` (the condition) and `message`.
  ExprNode *parsed;
  if (p.parseExpression(parsed, stmtIndent))
    return failure();

  // A message is written either `where (condition, "message")` -- which the
  // expression parser produces as a parenthesized two-element tuple -- or
  // `where condition else "message"`, whose `else` is left for us to consume.
  if (extractParenthesizedMessage(p, parsed))
    return failure();
  return parseElseMessage(p, stmtIndent);
}

ParseResult ParsedConstraint::extractParenthesizedMessage(ParserBase &p,
                                                          ExprNode *parsed) {
  // A message clause has the shape `where (condition, "message")`. The
  // expression parser produces a ParenNode wrapping a two-element TupleNode
  // for this. Anything else (a bare condition, or a parenthesized condition
  // like `where (a and b)`) is the condition itself.
  auto *paren = dyn_cast<ParenNode>(parsed);
  if (!paren) {
    propExpr = parsed;
    return success();
  }
  auto *tuple = dyn_cast<TupleNode>(paren->subExpr);
  if (!tuple) {
    propExpr = parsed;
    return success();
  }

  // A tuple with the wrong arity can only be a mistyped message clause: a
  // condition is a scalar bool, never a tuple, so `where (a, b, c)` is not a
  // valid condition either. Give a targeted diagnostic instead of letting it
  // fall through to a generic "not scalar<bool>" error.
  if (tuple->exprs.size() != 2)
    return p.emitError(tuple->getLoc(),
                       "a 'where' clause takes a condition and an optional "
                       "message: 'where (condition, \"message\")'");

  // The second element is the message. For now only string literals are
  // supported: a `where` message must be available in the parser, but a
  // non-literal expression would need comptime evaluation that the parser
  // cannot perform. Reject non-literal messages with a targeted diagnostic.
  ExprNode *msgExpr = tuple->exprs[1];
  auto *strLit = dyn_cast<StringLiteralNode>(msgExpr);
  if (!strLit)
    return p.emitError(msgExpr->getLoc(),
                       "the message in a 'where' clause must be a string "
                       "literal");

  // `getValue()` already handles adjacent string-literal concatenation.
  message = StringAttr::get(p.getContext(), strLit->getValue());
  propExpr = tuple->exprs[0];
  return success();
}

ParseResult ParsedConstraint::parseElseMessage(ParserBase &p,
                                               std::optional<size_t> stmtIndent,
                                               StringRef what) {
  // Watch out for an `else` dedented onto its own line.
  SMLoc elseLoc = p.getToken().getLoc();
  if (!p.isTokenInCurrentStatement(stmtIndent) || !p.consumeIf(Token::kw_else))
    return success();

  if (message)
    return p.emitError(elseLoc, "a 'where' clause takes at most one message: "
                                "prefer 'where condition else \"message\"'");

  // A clause terminator right after `else` means the message was left out;
  // catch common mistakes rather than letting the expression parser report the
  // terminator as an unexpected token.
  if (p.getToken().isAny(Token::colon, Token::comma, Token::equal,
                         Token::r_paren, Token::r_square))
    return p.emitError(p.getToken().getLoc(),
                       "expected a string literal message after 'else'");

  ExprNode *msgExpr;
  if (p.parseExpression(msgExpr, stmtIndent))
    return failure();

  // Parentheses around the message let it wrap across lines, the way the
  // parenthesized form's message wraps inside the condition's parentheses.
  while (auto *paren = dyn_cast_if_present<ParenNode>(msgExpr))
    msgExpr = paren->subExpr;

  // Only string literals, for the same reason as the parenthesized form: a
  // non-literal expression would need comptime evaluation that the parser
  // cannot perform.
  auto *strLit = dyn_cast_if_present<StringLiteralNode>(msgExpr);
  if (!strLit)
    return p.emitError(msgExpr ? msgExpr->getLoc() : elseLoc,
                       "the message in " + what + " must be a string literal");

  message = StringAttr::get(p.getContext(), strLit->getValue());
  return success();
}

//===----------------------------------------------------------------------===//
// ParsedParamList Implementation
//===----------------------------------------------------------------------===//

/// param_signature    ::= "[" param_list ("->" param_result_types)? "]"
/// param_list   ::= argument_list | "(" ")"
/// param_result_types ::= expression ("," expression)*
ParseResult ParsedParamList::parseParametersIfPresent(ParserBase &p,
                                                      ArgListKind kind) {
  // Check to see if a parameter signature exists at all.
  if (!p.consumeIf(Token::l_square) || p.consumeIf(Token::r_square))
    return success();

  // Parse an actual parameter list.
  if (parseArgOrParamList(p, params, /*resultArg=*/nullptr, kind))
    return failure();

  return p.parseToken(Token::r_square, "expected ']' for parameter list");
}

ParseResult ParsedParamList::parseTrailingConstraintsIfPresent(
    ParserBase &p, std::optional<size_t> stmtIndent) {
  // Watch out for a dedented `where` clause on a new line.
  while (p.isTokenInCurrentStatement(stmtIndent) &&
         p.consumeIfSoftIdentifier("where")) {
    ParsedConstraint constraint;
    if (constraint.parse(p, stmtIndent))
      return failure();

    bodyConstraints.push_back(constraint);
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Capture Signature Parsing
//===----------------------------------------------------------------------===//

// capture_list ::= "{" capture_item ("," capture_item)* [","] "}" | "{}"
// capture_item ::= capture_convention [identifier^] | identifier | identifier^
ParseResult ParsedCaptureList::parseCaptureList(ParserBase &p) {
  if (!p.consumeIf(Token::l_brace))
    return success();
  hasExplicitCaptureList = true;
  auto parseConvention = [&]() -> CaptureConvention {
    SMLoc convLoc = p.getToken().getLoc();
    if (p.consumeIf(Token::kw_var)) {
      if (p.consumeIf(Token::caret))
        return CaptureConvention::kConventionMove;
      else
        return CaptureConvention::kConventionCopy;
    } else if (p.consumeIfSoftIdentifier("mut")) {
      return CaptureConvention::kConventionMut;
    } else if (p.consumeIfSoftIdentifier("imm")) {
      return CaptureConvention::kConventionRead;
    } else if (p.consumeIfSoftIdentifier("read")) {
      p.emitError(convLoc, "'read' was removed; use 'imm'")
          << FixIt::replaceToken(convLoc, "imm");
      return CaptureConvention::kConventionRead;
    } else if (p.consumeIf(Token::kw_ref)) {
      return CaptureConvention::kConventionRef;
    }

    return CaptureConvention::kConventionUnspecified;
  };

  auto isDuplicateCapture = [&](StringRef name) {
    return llvm::any_of(parsedCaptures, [&](const auto &existing) {
      return std::get<0>(existing) == name;
    });
  };

  auto parseArgument = [&]() -> ParseResult {
    SMLoc captureLocation = p.getToken().getLoc();
    CaptureConvention parsedConvention = parseConvention();
    StringAttr nameValue;
    if (succeeded(p.parseOptionalIdentifier(nameValue))) {
      if (isDuplicateCapture(nameValue.getValue())) {
        return p.emitError(captureLocation, "duplicate capture of '")
               << nameValue.getValue() << "'; remove the duplicate entry";
      }
      if (p.getToken().is(Token::comma) || p.getToken().is(Token::r_brace)) {
        CaptureConvention convention = [parsedConvention]() {
          if (parsedConvention == CaptureConvention::kConventionUnspecified)
            return CaptureConvention::kConventionRead;
          return parsedConvention;
        }();

        parsedCaptures.push_back(
            {nameValue.getValue(), convention, captureLocation});
        return success();
      }
      // consume '^'
      if (p.consumeIf(Token::caret)) {
        // This has to be either `{var x^}` or a `{x^}`
        if (parsedConvention != CaptureConvention::kConventionCopy &&
            parsedConvention != CaptureConvention::kConventionUnspecified) {
          p.emitError(captureLocation,
                      "'^' requires 'var' convention; write 'var x^' to move "
                      "a capture");
          return failure();
        }
        // Refines the convention to move.
        parsedCaptures.push_back({nameValue.getValue(),
                                  CaptureConvention::kConventionMove,
                                  captureLocation});
        return success();
      }
      return p.emitError(captureLocation,
                         "capture lists expect references to variables");
    }

    // We parsed a convention but there is no identifier after it, then it must
    // be a default capture.
    if (parsedConvention != CaptureConvention::kConventionUnspecified) {
      if (captureAllByConvention.has_value()) {
        auto diag = p.emitError(captureLocation,
                                "default capture convention was already "
                                "specified; remove the duplicate");
        diag.attachNote(captureLocation)
            << "a capture convention (like 'mut' or 'var') before the "
               "capture list sets the default for all captured variables";
        return failure();
      }

      captureAllByConvention = parsedConvention;
      return success();
    }

    return p.emitError(captureLocation, "expected a capture convention "
                                        "(like 'mut' or 'var')");
  };

  if (!p.consumeIf(Token::r_brace)) {
    do {
      // Enable trailing commas
      if (p.consumeIf(Token::r_brace))
        return success();
      if (parseArgument())
        return failure();
    } while (p.consumeIf(Token::comma));
    if (p.parseToken(Token::r_brace, "expected '}' in capture list"))
      return failure();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Function Signature Parsing
//===----------------------------------------------------------------------===//

/// Parse an argument list, including the parentheses around them.  This also
/// parses 'raises' and other effects.
ParseResult ParsedArgumentList::parseArgumentListAndEffects(ParserBase &p,
                                                            ArgListKind kind) {

  // If this is a bare lambda argument list, it won't be parenthesized and won't
  // have effects.
  if (kind == ArgListKind::kBareLambdaArgList)
    return parseArgOrParamList(p, parsedArgs, &resultArg, kind);

  if (p.parseToken(Token::l_paren, "expected '(' for argument list"))
    return failure();

  if (!p.consumeIf(Token::r_paren)) {
    if (parseArgOrParamList(p, parsedArgs, &resultArg, kind) ||
        p.parseToken(Token::r_paren, "expected ')' in argument list"))
      return failure();
  }

  auto isEffectKeywordOrWhere = [&](StringRef spelling) {
    return spelling == "raises" || spelling == "capturing" ||
           spelling == "escaping" || spelling == "thin" ||
           spelling == "register_passable" || spelling == "abi" ||
           spelling == "where" || spelling == "__accesses";
  };

  // If the client supports function effects, parse them as well.
  // Parse other function effects.
  while (true) {
    bool isKeywordSelfConvention =
        p.getToken().isAny(Token::kw_var, Token::kw_ref);
    if ((!p.getToken().isIdentifier() && !isKeywordSelfConvention) ||
        (isKeywordSelfConvention && p.getToken().isStartOfLine()))
      break;

    SMLoc loc = p.getToken().getLoc();
    StringRef spelling = p.getTokenSpelling();

    auto handleEffect = [&](auto hasFn, auto setFn) {
      if ((effects.*hasFn)())
        p.emitError(loc, "function effect '")
            << spelling << "' was already specified; remove the duplicate";
      (effects.*setFn)(true);
    };

    // A `self` convention belongs to a function type, which is the only place
    // it selects the closure trait. A definition infers it from its captures,
    // and a `thin` function type has no `self` argument.
    if (auto convention = argConventionForName(spelling);
        convention || isKeywordSelfConvention) {
      if (kind == ArgListKind::kFnTypeArgList && !isThin) {
        if (!convention)
          p.emitError(loc, "a closure's `self` convention is 'imm', 'mut' or "
                           "'deinit'; '")
              << spelling << "' is not supported for closures";
        else if (closureConvention)
          p.emitError(loc, "closure convention was already specified; remove "
                           "the duplicate");
        else {
          closureConvention = *convention;
          closureConventionLoc = loc;
        }
      } else if (isThin) {
        p.emitError(loc, "a `thin` function type has no `self` argument, so "
                         "it has no closure convention");
      } else {
        p.emitError(loc, "a `self` convention can only be written on a "
                         "function type; remove '")
            << spelling << "' from the definition";
      }
      // `var` and `ref` are keywords, so the token is not always an
      // identifier.
      p.consumeToken();
      continue;
    }

    if (!isEffectKeywordOrWhere(spelling)) {
      // If this isn't a known effect, then it could be an error like a missing
      // colon at the end of a function declaration.  If so, emit a nice error
      // and recover cleanly.
      if (p.getToken().isStartOfLine() && kind == ArgListKind::kArgList) {
        // Otherwise maybe it was misspelled, just eat it.
        p.emitError(p.getTokenLocOrEndOfPreviousLineIfOnNewLine(),
                    "missing ':' at end of function signature");
        return failure();
      }

      // Otherwise maybe it was misspelled, just eat it.
      p.emitError(loc, "unknown function effect '")
          << spelling << "', expected 'raises' or 'thin'";
    } else if (spelling == "raises") {
      handleEffect(&FnEffects::isThrows, &FnEffects::setThrows);
      p.consumeIdentifier();

      // Parse a thrown type if specified.  Signatures can exist in function
      // declarations but also in function types like "def () raises X", so
      // we have to be careful about parsing the thing after 'raises' as a
      // thrown type when it isn't.  The thrown type is any primary
      // expression (a dotted name, `Self.AssocType`, a parenthesized union,
      // etc.), so the guard should mirror the set of tokens that
      // `parsePrimaryExpr` itself accepts.  Two exceptions:
      //   - Another effect keyword (`capturing`, `where`, ...) means there
      //     is no thrown type — the outer loop handles the next effect.
      //   - A closure `self` convention (`imm`, `mut`, ...) is the same: the
      //     outer loop consumes it as the type's convention, not a thrown type.
      //   - `{` starts a `raises {captures}` capture list, parsed later by
      //     `parseCaptureList`; it must not be consumed here as a set
      //     literal thrown type.
      StringRef nextSpelling = p.getTokenSpelling();
      Token::Kind nextKind = p.getToken().getKind();
      if (!isEffectKeywordOrWhere(nextSpelling) &&
          !argConventionForName(nextSpelling) &&
          !p.getToken().isStartOfLine() && nextKind != Token::l_brace &&
          ParserBase::isPrimaryExprStart(nextKind)) {
        (void)p.parseExpression(thrownTypeExpr, /*stmtIndent=*/std::nullopt,
                                ParserBase::Precedence::kPrimary);
      }
      continue; // Don't consume the identifier again.

    } else if (spelling == "capturing") {
      p.emitError(loc, "the 'capturing' function effect is no longer "
                       "supported; use a closure capture list like '{var}' or "
                       "'{mut x}' instead");
      return failure();
    } else if (spelling == "escaping") {
      p.emitError(loc, "the 'escaping' function effect is no longer supported");
      return failure();
    } else if (spelling == "thin") {
      if (kind != ArgListKind::kFnTypeArgList) {
        p.emitError(loc, "function effect 'thin' must only be used on function "
                         "types");
      } else if (isThin) {
        p.emitError(loc, "function effect 'thin' was already specified; remove "
                         "the duplicate");
      }
      isThin = true;
    } else if (spelling == "register_passable") {
      p.emitWarning(loc)
          << "the 'register_passable' function effect is no longer supported; "
             "use trait constraints like "
             "'RegisterPassable & def(...) -> ...' instead";
      p.consumeIdentifier();
      continue;
    } else if (spelling == "abi") {
      p.consumeIdentifier(); // consume 'abi'
      if (p.parseToken(Token::l_paren, "expected '(' after 'abi'"))
        return failure();
      ExprNode *convExpr = nullptr;
      if (p.parseExpression(convExpr) ||
          p.parseToken(Token::r_paren, "expected ')' after 'abi' operand"))
        return failure();
      if (hasExplicitABI)
        p.emitError(
            loc, "'abi()' effect was already specified; remove the duplicate");
      hasExplicitABI = true;

      abiExpr = convExpr;
      continue; // tokens already consumed; skip bottom p.consumeIdentifier()
    } else {
      assert((spelling == "where" || spelling == "__accesses") &&
             "isEffectKeywordOrWhere unknown keyword");
      break;
    }

    // `var` and `ref` reach here as keywords, not identifiers.
    p.consumeToken();
  }

  if (isThin && closureConvention) {
    p.emitError(closureConventionLoc,
                "a `thin` function type has no `self` argument, so it has no "
                "closure convention");
    closureConvention.reset();
  }

  return success();
}

/// Parse the result specifier starting with a `->` if present.
void ParsedArgumentList::parseResultIfPresent(
    ParserBase &p, std::optional<size_t> stmtIndent) {
  SMLoc arrowLoc;
  if (!p.consumeIf(Token::minus_greater, &arrowLoc)) {
    // Make sure the result arg has a location of the end of the argument if not
    // specified by an 'out' argument, so that synthesized results (none etc)
    // have a location.
    if (!resultArg.loc.isValid())
      resultArg.loc = p.getToken().getLoc();
    return;
  }

  // We may have already parsed an 'out' argument.  If so, this will be an error
  // and we may want to undo things.
  auto oldResultArg = resultArg;
  resultArg.loc = p.getToken().getLoc();

  // Parse a result reference if present.
  bool isRefResult = false;
  if (p.consumeIf(Token::kw_ref)) {
    if (succeeded(p.parseRefSpecifier(resultArg.refOriginExpr))) {
      if (resultArg.refOriginExpr) {
        isRefResult = true;
      } else {
        p.emitError(resultArg.loc, "'ref' result requires an origin specifier");
      }
    }
  }

  // Parse the result type expression.
  // If this result parsing fails, then we just continue on as if none was
  // specified.
  (void)p.parseExpression(resultArg.typeExpr, stmtIndent);

  // If we already had a result, emit an error but keep parsing.
  if (resultArg.convention == ParsedArgument::kConventionOut) {
    auto diag = p.emitError(resultArg.loc)
                << "functions must not declare both an 'out' argument "
                   "and a return type";
    // It is common to include -> None on initializers, provide a helpful
    // message.
    if (resultArg.typeExpr &&
        resultArg.typeExpr->kind == ExprNode::kNoneLiteral) {
      diag << "; remove the '-> None' to fix it";
      diag.addFixIt(FixIt::remove(
          SourceRange(arrowLoc, resultArg.typeExpr->getRangeEnd())));
      resultArg = oldResultArg;
    }
  }

  // Indicate a present result by setting its convention to 'out' or 'ref'.
  resultArg.convention = isRefResult ? ParsedArgument::kConventionRef
                                     : ParsedArgument::kConventionOut;
}

/// Parses the experimental `__accesses(...)` clause for later resolution.
ParseResult ParsedArgumentList::parseAccessesIfPresent(ParserBase &p) {
  while (p.getToken().isIdentifier() && p.getTokenSpelling() == "__accesses") {
    SMLoc loc = p.getToken().getLoc();
    p.consumeIdentifier();
    if (p.parseToken(Token::l_paren, "expected '(' after '__accesses'"))
      return failure();

    bool alreadySpecified =
        nestedOriginAccess != NestedOriginAccess::Unrestricted ||
        !refinedAccesses.empty();

    // The legacy string form carries the same unchecked promise as the
    // unsafe decorators, even though it uses the __accesses spelling.
    if (p.getToken().is(Token::string)) {
      StringRef spelling = p.getTokenSpelling();
      p.consumeToken();
      if (p.parseToken(Token::r_paren, "expected ')' after access-set string"))
        return failure();

      std::string access = Lexer::getStringLiteralValue(spelling);
      if (access != "__unsafe_nested_origins_read_only" &&
          access != "__unsafe_nested_origins_read_none") {
        p.emitError(loc, "unsupported experimental access set ") << spelling;
        continue;
      }

      if (alreadySpecified) {
        p.emitError(loc, "'__accesses' clause was already specified");
        continue;
      }
      nestedOriginAccess = access == "__unsafe_nested_origins_read_only"
                               ? NestedOriginAccess::UncheckedReadOnly
                               : NestedOriginAccess::UncheckedReadNone;
      continue;
    }

    if (alreadySpecified)
      p.emitError(loc, "'__accesses' clause was already specified");

    if (p.consumeIf(Token::r_paren))
      return p.emitError(loc,
                         "'__accesses' requires at least one access specifier");

    while (true) {
      SMLoc specifierLoc = p.getToken().getLoc();
      ParsedOriginAccess::Kind accessKind;
      if (p.consumeIfSoftIdentifier("none"))
        accessKind = ParsedOriginAccess::None;
      else if (p.consumeIfSoftIdentifier("imm"))
        accessKind = ParsedOriginAccess::Immutable;
      else if (p.consumeIfSoftIdentifier("mut"))
        accessKind = ParsedOriginAccess::Mutable;
      else if (p.consumeIfSoftIdentifier("nested_origins")) {
        accessKind = ParsedOriginAccess::NestedOrigins;
        if (p.parseToken(Token::equal, "expected '=' after 'nested_origins'"))
          return failure();
      } else
        return p.emitError(specifierLoc,
                           "expected 'none', 'imm', 'mut', or 'nested_origins' "
                           "access specifier");

      ExprNode *originExpr = nullptr;
      if (p.parseExpression(originExpr, /*stmtIndent=*/std::nullopt,
                            accessKind == ParsedOriginAccess::NestedOrigins
                                ? ParserBase::Precedence::kExpression
                                : ParserBase::Precedence::kPrimary))
        return failure();
      // Parse repeated clauses for recovery, but only resolve the first one.
      if (!alreadySpecified)
        refinedAccesses.push_back({accessKind, originExpr, specifierLoc});

      if (p.consumeIf(Token::r_paren))
        break;
      if (p.parseToken(Token::comma,
                       "expected ',' or ')' after access specifier"))
        return failure();
      if (p.consumeIf(Token::r_paren))
        break;
    }
  }
  return success();
}

/// This function creates a new anonymous origin decl for the specified
/// argument, and wraps the type with a RefType using that origin.
static Type makeImplicitRefTypeForArg(const ParsedArgument &arg, size_t idx,
                                      Type type, bool isMutable,
                                      TypeCheckedFnSignature &tcSignature) {
  if (isa<UnresolvedType>(type))
    return type;

  ASTDecl &declScope = tcSignature.paramList.declScope;

  StringAttr originName;
  if (arg.name) {
    originName = declScope.mangleParamName(arg.name.strref());
  } else { // Used by function types, for example.
    originName =
        declScope.mangleParamName(Twine(llvm::utostr(idx)) + "_unnamed");
  }

  auto originDecl = ParamDeclAttr::get(
      originName, OriginType::get(originName.getContext(), isMutable));

  // Tell the signature about the new origin decl.
  tcSignature.implicitOriginDecls.push_back(originDecl);

  return RefType::get(type,
                      ParamDeclRefAttr::get(originName, originDecl.getType()));
}

// If this argument is a pack vararg like "*args: *Ts" then the argument
// expression is "Ts", and the star before it was syntactically parsed.
// This expression must be a PValue of variadic metatype.  We need to
// process it into a VariadicPack.
static ASTType typeCheckVariadicPack(ParsedArgument &arg, size_t argIdx,
                                     IREmitter &emitter,
                                     TypeCheckedFnSignature &tcSignature) {
  assert(arg.variadicKind == VariadicKind::PackVarArg &&
         "this applies to pack arguments");

  PValue param;
  {
    TypeCheckedParamList::DeferredTypingScope deferredTypingScope(
        tcSignature.paramList, &emitter, arg.name, /*append=*/true);
    param = emitter.emitExprPValue(arg.typeExpr, EC_Type);
  }
  if (!param) // Error emitting the expression is already diagnosed.
    return {};

  /// Check for autoparameterization of the type list.
  auto paramType = param.getRValueType();
  paramType = addImplicitTypeParams(arg.name, paramType, tcSignature.paramList,
                                    /*append=*/true, arg.loc);
  if (!paramType.isEqualCanon(param.getRValueType())) {
    // If the type list is autoparameterized, rebuild the value so it binds with
    // the new parameter type correctly.
    param = PValue(LIT::getEmptyStructValue(paramType));
  }

  // Make sure the param value is a variadic list of types.
  auto elementType = paramType.getParameterListInfo().elementType;
  if (!elementType) {
    emitter.emitError(arg.typeExpr->getLoc(),
                      "pack argument type list must reference a variadic list")
        << arg.typeExpr->getRange();
    return {};
  }

  // Form a VariadicPack type.  Note that we cannot use ParamBindings to do this
  // as we have no way to "splat" the type list into the variadic list :-(.
  ASTType variadicPackType = emitter.shared.lookupBuiltinType(
      "VariadicPack", emitter.declScope, arg.loc);
  if (isa<TypeCheckErrorType>(variadicPackType))
    return {}; // Sanity check the returned VariadicPack declaration.
  ASTDecl *packDecl = variadicPackType.getDecl(emitter.shared);

  // We expect:
  // VariadicPack[
  //   elt_is_mutable: Bool, _mlir_origin: !lit.origin, origin: Origin[mut],
  //   element_trait: type_of(AnyType), //, is_owned: Bool, *element_types:
  //   element_type]
  if (!packDecl) {
    emitter.emitError(arg.loc, "malformed VariadicPack");
    return {};
  }
  auto *packStructDecl = dyn_cast<StructASTDecl>(packDecl);
  StructDeclOp packStruct = packStructDecl ? packStructDecl->getOp() : nullptr;
  if (!packStruct || packStruct.getParams().size() != 7) {
    emitter.emitError(arg.loc, "malformed VariadicPack");
    return {};
  }

  ParamBindings bindings(emitter.declScope, arg.typeExpr);
  // The reference is immutable when borrowing, mutable otherwise.
  bool isMutable = arg.convention != ParsedArgument::kConventionImm &&
                   arg.convention != ParsedArgument::kConventionUnspec;
  bindings.add(arg.typeExpr,
               SIMDAttr::getScalarBool(emitter.getContext(), isMutable),
               StringAttr::get(emitter.getContext(), "elt_is_mutable"));
  bindings.addUnprovided(arg.typeExpr,
                         StringAttr::get(emitter.getContext(), "origin"));
  bindings.add(arg.typeExpr, PValue(elementType),
               StringAttr::get(emitter.getContext(), "element_trait"));

  bool isOwned = arg.convention == ParsedArgument::kConventionVar;
  bindings.add(arg.typeExpr,
               SIMDAttr::getScalarBool(emitter.getContext(), isOwned));

  // Splat in the list of types.
  bindings.add(arg.typeExpr,
               UnpackedAttr::get(param, /*kwOnly=*/false, elementType));

  return specializeStruct(bindings, packStruct, packDecl);
}

// If this argument is a homogenous vararg like "*args: SomeType" then the
// process it into a VariadicList.
static ASTType typeCheckVariadicList(ParsedArgument &arg, IREmitter &emitter,
                                     TypeCheckedFnSignature &tcSignature) {
  assert(arg.variadicKind == VariadicKind::PosVarArg &&
         "this applies to variadic list arguments");

  ASTType elementType;
  {
    TypeCheckedParamList::DeferredTypingScope deferredTypingScope(
        tcSignature.paramList, &emitter, arg.name, /*append=*/true);
    elementType =
        emitter.emitExprType(arg.typeExpr, TypeStrictness::kIncomplete);
  }
  if (!elementType) // Error emitting the expression is already diagnosed.
    return {};

  // Any _'s in the argument type get autoparameterized before we form the
  // VariadicList around it.
  elementType =
      addImplicitTypeParams(arg.name, elementType, tcSignature.paramList,
                            /*append=*/true, arg.loc);

  // Form a VariadicList type.
  ASTType variadicListType = emitter.shared.lookupBuiltinType(
      "VariadicList", emitter.declScope, arg.loc);
  if (isa<TypeCheckErrorType>(variadicListType))
    return {}; // Sanity check the returned VariadicList declaration.
  ASTDecl *listDecl = variadicListType.getDecl(emitter.shared);

  // We expect:
  // VariadicList[elt_is_mutable: Bool, mlir_origin, origin: Origin,
  //              element_type: AnyType, is_owned: Bool]
  if (!listDecl) {
    emitter.emitError(arg.loc, "malformed VariadicList");
    return {};
  }
  auto *structDecl = dyn_cast<StructASTDecl>(listDecl);
  StructDeclOp structDeclOp = structDecl ? structDecl->getOp() : nullptr;
  if (!structDeclOp || structDeclOp.getParams().size() != 5) {
    emitter.emitError(arg.loc, "malformed VariadicList");
    return {};
  }

  ParamBindings bindings(emitter.declScope, arg.typeExpr);
  // The reference is immutable when borrowing, mutable otherwise.
  bool isMutable = arg.convention != ParsedArgument::kConventionImm &&
                   arg.convention != ParsedArgument::kConventionUnspec;
  // See typeCheckVariadicPack above for why we use scalar<bool> instead of i1.
  bindings.add(arg.typeExpr,
               SIMDAttr::getScalarBool(emitter.getContext(), isMutable),
               StringAttr::get(emitter.getContext(), "elt_is_mutable"));

  bindings.addUnprovided(arg.typeExpr,
                         StringAttr::get(emitter.getContext(), "origin"));
  bindings.add(arg.typeExpr, PValue(elementType));

  bool isVar = arg.convention == ParsedArgument::kConventionVar;
  bindings.add(arg.typeExpr,
               SIMDAttr::getScalarBool(emitter.getContext(), isVar));

  return specializeStruct(bindings, structDeclOp, listDecl);
}

/// Type check each argument in turn, resolving their type and default
/// initializer value.  Arguments in Mojo can refer to previous arguments in
/// their type+default value expressions as PValues, so we need to ensure that
/// they are emitted and have declarations registered in the scope so that later
/// lookups can find them.
static void typeCheckOneArgument(size_t idx, DefASTDecl *fnDecl,
                                 TypeCheckedFnSignature &tcSignature) {
  ParsedArgument &arg = tcSignature.argList.parsedArgs[idx];

  ASTDecl &declScope = tcSignature.paramList.declScope;
  SharedState &shared = declScope.getShared();
  IREmitter typeEmitter(declScope, EC_Type);

  FnOp fnOp; // Null if type checking a function type.
  if (fnDecl)
    fnOp = fnDecl->getOp();

  // True if this is a static method.
  // FIXME: This is completely wrong, @static_method decorator hasn't been
  // applied yet.
  //
  // It isn't clear if this is actually that bad, maybe we should just say that
  // first arguments in methods default to Self it they don't have type.  This
  // could be true for static methods as well.
  bool isStaticMethod = tcSignature.selfType && fnOp.getIsStatic();

  // Start by computing the declared type of the argument.
  ASTType type;
  if (arg.typeExpr) {
    if (arg.variadicKind == VariadicKind::PackVarArg) {
      // Ts in "*args: *Ts" is a reference to a variadic list of types, but
      // needs to be type checked to an instance of VariadicPack.
      // TODO: handle partially typed signature.
      type = typeCheckVariadicPack(arg, idx, typeEmitter, tcSignature);
    } else if (arg.variadicKind == VariadicKind::PosVarArg) {
      // "*args: Int" is an instance of VariadicList.
      type = typeCheckVariadicList(arg, typeEmitter, tcSignature);
    } else {
      // Emit the argument type. Allow argument types to be "automatically"
      // parameterized: if the type is fully unbound, its parameters are
      // appended to the function parameters.
      TypeCheckedParamList::DeferredTypingScope deferredTypingScope(
          tcSignature.paramList, &typeEmitter, arg.name, /*append=*/true);
      type =
          typeEmitter.emitExprType(arg.typeExpr, TypeStrictness::kIncomplete);
    }

    // If the type couldn't be emitted, mark this argument erroneous (so uses
    // within the body of the function don't trigger secondary errors) and
    // mark the function erroneous so calls to it won't resolve.  Put in a
    // placeholder type so we can continue type checking.
    if (!type) {
      type = shared.getTypeCheckErrorType();
      arg.isErroneous = true;
      arg.variadicKind = VariadicKind::None; // Don't break invariants.
    }
    type = addImplicitTypeParams(arg.name, type, tcSignature.paramList,
                                 /*append=*/true, arg.loc);
  } else if (idx == 0 && tcSignature.selfType &&
             // FIXME: This is incorrect, the @static_method decorators haven't
             // been applied yet.
             !isStaticMethod) {
    // If this is the 'self' argument in a struct, default the type to Self.
    type = tcSignature.selfType;

    // This can't be variadic.
    if (arg.variadicKind != VariadicKind::None) {
      shared.emitError(arg.loc)
          << "'self' argument must not be variadic; remove '*' before 'self'";
      arg.variadicKind = VariadicKind::None;
      arg.isErroneous = true;
    }

  } else {
    // Otherwise, this is an error.
    if (!tcSignature.partial) {
      shared.emitError(arg.loc, "argument type must be specified")
          << SourceRange(arg.loc, arg.loc);
      type = shared.getTypeCheckErrorType();
      arg.variadicKind = VariadicKind::None;
      arg.isErroneous = true;
    } else {
      type = LIT::UnresolvedType::get(declScope.getContext());
    }
  }
  assert(type && "must have an argument type");
  tcSignature.argTypes.push_back(type);

  // Reject function types with unbound parameters that cannot be bound at a
  // call site. Singleton parameters (e.g. origins, including those implied by
  // a variadic pack) are fine: they are removed before elaboration.
  if (auto fType = sugarDynCast<FnTypeGeneratorType>(type)) {
    for (Type paramType : fType.getInputParamTypes()) {
      if (ASTType(paramType).isSingleton(shared))
        continue;
      arg.isErroneous = true;
      auto diag = shared.emitError(arg.typeExpr->getLoc(),
                                   "parametric functions must not be used as "
                                   "arguments; pass as a parameter instead");
      diag.attachNote(arg.typeExpr->getLoc())
          << "alternatively, bind its type parameters to create a concrete "
             "function";
      break;
    }
  }

  // Type check 'deinit' arguments.
  if (arg.convention == ParsedArgument::kConventionDeinit) {
    if (arg.isErroneous) {
      arg.convention = ParsedArgument::kConventionVar;
    } else if (!tcSignature.selfType) {
      shared.emitError(
          arg.loc,
          "'deinit' convention is only valid on struct method arguments");
      arg.convention = ParsedArgument::kConventionVar;
    } else if (type.getDecl(shared) != tcSignature.selfType.getDecl(shared)) {
      shared.emitError(
          arg.loc, "'deinit' must only be applied to arguments of Self type");
      arg.convention = ParsedArgument::kConventionVar;
    } else if (arg.variadicKind != VariadicKind::None) {
      shared.emitError(arg.loc, "'deinit' arguments must not be variadic");
      arg.convention = ParsedArgument::kConventionVar;
    } else if (tcSignature.fnInfo.kind == SpecialFunctionKind::kInit &&
               tcSignature.argList.parsedArgs.size() == 1) {
      // A lone Self-typed 'deinit' argument gives an initializer
      // move-constructor shape, but only the keyword-only name 'move' is
      // recognized as one (see TypeCheckedFnSignature's constructor); any
      // other spelling is silently shadowed by the synthesized default move
      // constructor. This most commonly bites code written before the
      // argument was renamed from 'take' to 'move'.
      shared.emitWarning(arg.loc, "'deinit' argument '")
          << arg.name.strref()
          << "' does not define a move constructor; declare it as '"
          << SpecialFunctionInfo::get(SpecialFunctionKind::kMoveCtor).name
          << "'";
    }
  }

  // If no convention was explicitly specified, default to 'imm'.
  if (arg.convention == ParsedArgument::kConventionUnspec) {
    // This invariant comes from the parser; other paths, such as a future user
    // IR-rewrite, could violate it, so hard-fail rather than assume it holds.
    if (arg.variadicKind == VariadicKind::KwVarArg)
      llvm::report_fatal_error("kwargs argument has no convention");
    if (!isa<UnresolvedType>(type))
      arg.convention = ParsedArgument::kConventionImm;
  }

  // Emit default argument values if present. An error would have been emitted
  // if failed.
  PValue defaultVal;
  {
    TypeCheckedParamList::DeferredTypingScope deferredTypingScope(
        tcSignature.paramList, &typeEmitter);
    // TODO: for the MVP, don't allow default.
    defaultVal =
        emitDefault(tcSignature.argList.parsedArgs, idx, type,
                    tcSignature.defaults, typeEmitter, EC_DefaultArgument);
  }
  tcSignature.defaults.push_back(defaultVal);

  // Now that we have the declared type and default value sorted, apply the
  // argument convention to compute the full type for the argument.
  switch (arg.convention) {
  case ParsedArgument::kConventionUnspec:
    if (tcSignature.partial) {
      // The convention is also unresolved if we are dealing with a unresolved
      // type.
      assert(isa<UnresolvedType>(type));
      arg.kgenConvention = ArgConvention::Unresolved;
      break;
    } else {
      llvm_unreachable("should be resolved by now");
    }
  case ParsedArgument::kConventionByRefResult:
    llvm_unreachable("shouldn't occur in an argument list");
  case ParsedArgument::kConventionVar:
    arg.kgenConvention = ArgConvention::OwnedMem;
    if (arg.variadicKind == VariadicKind::None &&
        type.getRegisterPassability(arg.loc, shared) !=
            TypeConvention::MemoryOnly)
      arg.kgenConvention = ArgConvention::OwnedReg;
    break;
  case ParsedArgument::kConventionDeinit:
    arg.kgenConvention = ArgConvention::DeinitMem;
    if (type.getRegisterPassability(arg.loc, shared) ==
        TypeConvention::RegisterPassable)
      arg.kgenConvention = ArgConvention::DeinitReg;
    break;
  case ParsedArgument::kConventionRef: {
    if (arg.variadicKind != VariadicKind::None) {
      // There should be no reason this isn't supportable.
      shared.emitError(
          arg.loc, "TODO: variadic isn't supported with 'ref' convention yet");
      arg.variadicKind = VariadicKind::None;
    }
    auto refType = processRefOriginSpecifier(arg.refOriginExpr, type, arg.name,
                                             tcSignature.paramList,
                                             RefSpecifierKind::kRefArgument);
    type = refType;
    if (refType.isMutableKnown(true))
      arg.kgenConvention = ArgConvention::MutRef;
    else
      arg.kgenConvention = ArgConvention::Ref;

    if (isa<TypeCheckErrorType>(type.getReferenceElementType()))
      arg.isErroneous = true;
    break;
  }
  case ParsedArgument::kConventionImm: {
    arg.kgenConvention = ArgConvention::ImmMem;
    // A register borrow does not copy ownership. It only needs source storage
    // through the call if destroying the source could invalidate the value.
    if (arg.variadicKind == VariadicKind::None &&
        type.getRegisterPassability(arg.loc, shared) !=
            TypeConvention::MemoryOnly &&
        type.isSpecialFunctionTrivial(arg.loc, SpecialFunctionKind::kDeinit,
                                      shared, tcSignature.paramList.declScope)
            .isTrue())
      arg.kgenConvention = ArgConvention::ImmReg;
    break;
  }
  case ParsedArgument::kConventionMut:
    arg.kgenConvention = ArgConvention::Mut;
    break;

  case ParsedArgument::kConventionOut:
    llvm_unreachable("Should remove this");
    break;
  }

  // For variadics, we figure out the declared arg convention and adjust passed
  // convention.
  if (arg.variadicKind == VariadicKind::PackVarArg ||
      arg.variadicKind == VariadicKind::PosVarArg) {
    // Remember the original declared convention, forcing to memory convention.
    // The VariadicPack itself is passed as borrowed except for owned
    // convention: this allows the callee to consume the pack.
    switch (arg.convention) {
    case ParsedArgument::kConventionRef:
    case ParsedArgument::kConventionByRefResult:
    case ParsedArgument::kConventionOut:
    case ParsedArgument::kConventionDeinit:
      llvm_unreachable("not a variadic arg convention");
    case ParsedArgument::kConventionUnspec:
      arg.variadicArgConvention = ArgConvention::Unresolved;
      arg.kgenConvention = ArgConvention::Unresolved;
      break;
    case ParsedArgument::kConventionVar:
      arg.variadicArgConvention = ArgConvention::OwnedMem;
      arg.kgenConvention = ArgConvention::OwnedMem;
      break;
    case ParsedArgument::kConventionImm:
      arg.variadicArgConvention = ArgConvention::ImmMem;
      arg.kgenConvention = ArgConvention::ImmMem;
      break;
    case ParsedArgument::kConventionMut:
      arg.variadicArgConvention = ArgConvention::Mut;
      arg.kgenConvention = ArgConvention::ImmMem;
      break;
    }
    // The convention of a pack also holds the convention of its elements.
    if (arg.variadicKind == VariadicKind::PackVarArg)
      arg.kgenConvention = getPackConvention(arg.variadicArgConvention);
  }

  // Values passed by memory need an associated origin parameter, and need to
  // be passed by reference. For now, we don't use reference types in **kwargs.
  Type fullType;
  if (arg.variadicKind != VariadicKind::KwVarArg &&
      arg.kgenConvention != ArgConvention::Unresolved &&
      hasImplicitOrigin(arg.kgenConvention)) {
    bool isMutable = arg.kgenConvention != ArgConvention::ImmMem &&
                     arg.kgenConvention != ArgConvention::PackImmMem &&
                     arg.kgenConvention != ArgConvention::PackMut;
    fullType =
        makeImplicitRefTypeForArg(arg, idx, type, isMutable, tcSignature);
  } else {
    fullType = type;
  }

  // More special cases for kwVarArg's.
  if (arg.variadicKind == VariadicKind::KwVarArg) {
    // We build StringDict[ValType].
    if (tcSignature.partial && !arg.typeExpr) {
      fullType = UnresolvedType::get(shared.getContext());
    } else {
      ASTType dictType =
          shared.getStandardCollectionType(arg.loc, "StringDict");

      auto dictGen = StructTypeGenerator::dynCast(dictType);
      ArrayRef<Type> dictParamTypes =
          dictGen ? dictGen.getInputParamTypes() : ArrayRef<Type>();
      if (dictParamTypes.size() != 1) {
        shared.emitError(arg.loc)
            << "internal compiler error: StringDict type has unexpected "
               "parameter signature; please file a bug";
        arg.isErroneous = true;
      }

      // If anything is wrong with the argument, we terminate before emitting a
      // type for the variadic keyword arguments.
      if (arg.isErroneous)
        return;

      auto collectionElement = cast<TraitType>(dictParamTypes[0]);
      SyntheticNode typeExpr(arg.loc);
      auto typeExprToUse = arg.typeExpr ? arg.typeExpr : &typeExpr;
      auto binding = typeEmitter.emitPValue({fullType, typeExprToUse}, EC_Type,
                                            collectionElement);
      if (!binding) {
        arg.isErroneous = true;
        return;
      }
      fullType =
          dictGen.bindAll({binding.get()}, &shared.getEvaluationContext());

      // StringDict is memory only and since only the callee can access it,
      // we pass it as owned.
      arg.kgenConvention = ArgConvention::OwnedMem;
      fullType = makeImplicitRefTypeForArg(arg, idx, fullType,
                                           /*isMutable*/ true, tcSignature);
    }
  }
  tcSignature.fullArgTypes.push_back(fullType);

  // Add the declaration for the argument, now that is has been resolved. Use
  // a placeholder value to allow the value to be referenced, but in function
  // body resolution, it will be replaced with the actual function argument
  // SSA value.
  //
  // Names are always present for function bodies, but can be missing in
  // function types. Keep an anonymous declaration for the latter so the
  // function-type owner's argument list remains aligned with its signature.
  if (arg.name.empty()) {
    if (!fnDecl && arg.kgenConvention != ArgConvention::ByRefError &&
        arg.kgenConvention != ArgConvention::ByRefResult) {
      auto &decl = typeEmitter.getDeclResolver().addFullyResolvedDecl(
          CValue(), StringAttr(), arg.loc, &typeEmitter.declScope);
      decl.setArgOrParamNumber(static_cast<ssize_t>(idx),
                               /*isParameter=*/false);
      tcSignature.argASTDecls.push_back(&decl);
    }
    return;
  }

  // Create the block argument that will eventually represent this function
  // argument.  If we're generating this argument for a function, put it into
  // its entry block. Otherwise it is a function type: We allocate the argument
  // into a holding block owned by SharedState so it isn't leaked.
  Block &blockOwningArg =
      fnDecl ? *fnOp.getBody() : shared.getArgumentOwningBlock();
  BlockArgument bbArg =
      blockOwningArg.addArgument(fullType, shared.translateLocation(arg.loc));

  // Having a dedicated UValue for a unresolved arguments makes more logical
  // sense, but just use a SRValue to wrapped the SSA value for simplicity.
  CValue irValue = isa<UnresolvedType>(fullType)
                       ? SRValue(bbArg)
                       : getFunctionArgumentValue(bbArg, arg.kgenConvention);

  auto &decl = typeEmitter.getDeclResolver().addFullyResolvedDecl(
      irValue, arg.name, arg.loc, &typeEmitter.declScope);
  decl.setArgOrParamNumber(static_cast<ssize_t>(idx),
                           /*isParameter=*/false);
  tcSignature.argASTDecls.push_back(&decl);

  // If we don't have a function decl, notify the listener immediately (function
  // arguments will be notified when they are fully resolved later).
  if (!fnDecl)
    shared.notifyListenerOnArgumentDecl(decl, arg.name, arg.loc);
}

/// Type check the result type for the function.  `resultTypeExpr` will be
/// non-null if explicitly specified in source code, and the `resultLoc` will
/// always be valid point for end of the argument list.
static void typeCheckResult(ParsedArgument resultArg, DefASTDecl *fnDecl,
                            TypeCheckedFnSignature &tcSignature) {
  ASTDecl &declScope = tcSignature.paramList.declScope;
  SharedState &shared = tcSignature.paramList.shared;

  // Determine the result type based on what was explicitly written or what
  // the right implicit result type is.
  ASTType resultType;
  if (resultArg.typeExpr &&
      resultArg.typeExpr->kind == ExprNode::kNoneLiteral) {
    // If the result type is a `None` literal, then convert it to NoneType.
    resultType = shared.getNoneType();
  } else if (resultArg.typeExpr) {
    IREmitter typeEmitter(declScope, EC_Type);
    TypeCheckedParamList::DeferredTypingScope deferredTypingScope(
        tcSignature.paramList, &typeEmitter);
    resultType =
        typeEmitter.emitExprType(resultArg.typeExpr, TypeStrictness::kConcrete);

    // If the resultType is a generated type, ensure that it is convertible to a
    // concrete type as we do not allow runtime generators, and we do not
    // auto-parameterize on result type.
    if (auto paramType = sugarDynCastIfPresent<ParamType>(resultType)) {
      if (auto genType =
              sugarDynCast<GeneratorType>(paramType.getParam().getType())) {
        if (!genType.getInputParamTypes().empty()) {
          shared.emitError(resultArg.typeExpr->getLoc())
              << "result type cannot be parametric";
          resultType = shared.getTypeCheckErrorType();
        } else {
          // If the generator type has no input parameters, we're good as long
          // as any constraints on the generator can be discharged by the
          // function's constraints.
          for (ConstraintAttr c : genType.getBodyConstraints())
            deferredTypingScope.getContext().addInconclusive(
                c, resultArg.typeExpr->getLoc());
          llvm::BitVector discharged(genType.getBodyConstraints().size(), true);
          // Record the type as the discharged body type.
          resultType = BindParamsAttr::get(
              shared.getContext(), paramType.getParam(), ArrayRef<TypedAttr>(),
              /*discharged=*/
              getDenseBoolArrayAttr(shared.getContext(), discharged),
              &shared.getEvaluationContext());
        }
      }
    }

    // On error, a diagnostic will be emitted, but we don't want to kill the
    // entire function definition.  We won't be able to correctly type check any
    // calls to this function though.
    if (!resultType)
      resultType = shared.getTypeCheckErrorType();
  } else if (tcSignature.fnInfo.isInitializer() &&
             resultArg.convention == ParsedArgument::kConventionOut) {
    // If this is an initializer with an 'out self' argument, infer Self.
    resultType = tcSignature.selfType;
  } else {
    // If the result type wasn't specified, we default to "None".
    if (tcSignature.partial)
      resultType = LIT::UnresolvedType::get(shared.getContext());
    else
      resultType = shared.getNoneType();
  }

  // If a result origin is specified with `ref [life] Ty`, then form a ref
  // result.
  if (resultArg.convention == ParsedArgument::kConventionRef) {
    resultType = processRefOriginSpecifier(
        resultArg.refOriginExpr, resultType,
        // TODO: Use the name of the return slot if present.
        "__result__", tcSignature.paramList, RefSpecifierKind::kRefResult);
    tcSignature.argList.effects.setRefResult(isa<RefType>(resultType));
  }

  // Remember the user-declared result type.
  tcSignature.resultType = resultType;
  tcSignature.definesInteriorOrigins =
      typeMentionsInteriorOrigins(resultType, shared.cachedOriginFinder);

  // Process any origins in the result type.
  if (auto resultOrigins =
          shared.cachedOriginFinder.findOriginsIn({resultType});
      !resultOrigins.empty()) {

    // Check to see if the result type has any embedded origins that refer to
    // in-memory argument origins of generic type, e.g.:
    //
    //     def get[T: AnyType](a: T) -> Pointer[T, origin_of(a)]:
    //        return Pointer(a)
    //
    // These origins are not allowed to be returned from the function, because
    // when instantiated with a register-passable type, argument convention
    // lowering will turn them into:
    //
    //     def get[T: AnyType](borrow_in_reg a: T)
    //                             -> Pointer[T, origin_of(tmp)]:
    //        var tmp = a
    //        return Reference(tmp)
    //
    // Note that we're now returning a reference to something that doesn't
    // outlast the function!
    SmallDenseMap<TypedAttr, size_t, 8> possiblyRegisterPassableOrigins;
    for (auto [idx, parsedArg, fullType] : llvm::enumerate(
             tcSignature.argList.parsedArgs, tcSignature.fullArgTypes)) {

      // Only look at mut, read, owned arguments.  RegisterPassable args
      // won't have a origin, and `ref` args are not lowered by-reg.
      if (!hasAddress(parsedArg.kgenConvention) ||
          parsedArg.kgenConvention == ArgConvention::Ref ||
          parsedArg.kgenConvention == ArgConvention::MutRef)
        continue;

      // An untyped argument of a partially typed lambda has no origin yet.
      if (isa<UnresolvedType>(fullType))
        continue;

      // The argument is only a potential problem if it is generic that might
      // expand to a RegisterPassable type.
      auto refType = cast<RefType>(fullType);
      if (!ASTType(refType.getElementType())
               .mightBeRegisterPassable(parsedArg.loc, shared))
        continue;

      // Ok, this origin is a problem.
      possiblyRegisterPassableOrigins[refType.getOrigin()] = idx;
    }

    // Now that we know all the problematic origins, check to see if any of
    // them are referenced.
    for (TypedAttr origin : resultOrigins) {
      // Don't allow mutability dropping to interfere.
      origin = OriginMutCastAttr::strip(origin);
      if (!possiblyRegisterPassableOrigins.count(origin))
        continue;

      // Oops, found a problem, report it and indicate the argument at fault.
      assert(resultArg.typeExpr && "implicit result types can't have origins");
      size_t argIdx = possiblyRegisterPassableOrigins[origin];
      const ParsedArgument &badArg = tcSignature.argList.parsedArgs[argIdx];
      auto diag = shared.emitError(resultArg.typeExpr->getLoc());
      diag << "cannot return " << badArg.name << "s origin, because it ";
      ASTType argType =
          ASTType(tcSignature.fullArgTypes[argIdx]).getReferenceElementType();
      if (argType.isRegisterPassable(badArg.loc, shared))
        diag << "has RegisterPassable type " << argType;
      else
        diag << "might expand to a RegisterPassable type";
      // A 'ref' argument only replaces a borrow; owned arguments get no hint.
      if (badArg.convention == ParsedArgument::kConventionMut)
        diag << "; use a 'ref' argument with a MutOrigin instead";
      else if (badArg.convention == ParsedArgument::kConventionImm)
        diag << "; use a 'ref' argument with an ImmOrigin instead";
      diag << resultArg.typeExpr->getRange()
           << SourceRange(badArg.loc, badArg.loc);
      break;
    }
  }

  // Now that we have the user's result type, compute the full type of the
  // result, which can can be different when memory only, when throwing, etc.
  ASTType fullResultType = resultType;
  bool useResultSlot = !resultType.isRegisterPassable(resultArg.loc, shared);

  if (tcSignature.partial && tcSignature.argList.effects == FnEffects()) {
    // TODO: set to a unresolved effect to match any effect in the contextual
    // type.
    tcSignature.argList.effects.setUnresolved();
  }

  bool mightThrows = tcSignature.argList.effects.isThrows() ||
                     tcSignature.argList.effects.isUnresolved();
  // If this function throws, add a result slot for the error that may be
  // raised.
  if (mightThrows) {
    ASTType errorType;
    if (tcSignature.argList.thrownTypeExpr) {
      IREmitter typeEmitter(declScope, EC_Type);
      TypeCheckedParamList::DeferredTypingScope deferredTypingScope(
          tcSignature.paramList, &typeEmitter);
      errorType = typeEmitter.emitExprType(tcSignature.argList.thrownTypeExpr,
                                           TypeStrictness::kConcrete);
    }
    if (!errorType) {
      if (tcSignature.partial) {
        errorType = LIT::UnresolvedType::get(shared.getContext());
      } else {
        errorType = shared.lookupBuiltinType(
            "Error", tcSignature.paramList.declScope, resultArg.loc);
      }
    }

    // Synthesize a ByRefError argument for the error.
    ParsedArgument errArg;
    errArg.loc = resultArg.loc;
    errArg.name = StringAttr::get(shared.getContext(), "__error__");
    errArg.convention = ParsedArgument::kConventionByRefResult;
    errArg.kgenConvention = ArgConvention::ByRefError;
    errArg.kwArgHandling = KWArgHandling::kKeywordOnly;
    errArg.typeExpr = tcSignature.argList.thrownTypeExpr;
    tcSignature.argList.parsedArgs.push_back(errArg);
    tcSignature.argTypes.push_back(errorType);
    tcSignature.defaults.push_back(TypedAttr());

    Type refType = makeImplicitRefTypeForArg(errArg, 0, errorType,
                                             /*isMutable*/ true, tcSignature);
    tcSignature.fullArgTypes.push_back(refType);

    // If this is for a lit.fn declaration (as opposed to a function type),
    // add a block argument for this.
    if (fnDecl) {
      Block &body = *fnDecl->getOp().getBody();
      (void)body.addArgument(refType, shared.translateLocation(resultArg.loc));
    }

    // The ABI result type is an scalar<bool> indicating the error state.
    fullResultType = SIMDType::getScalarBoolType(shared.getContext());
    // The result value is always returned through memory.
    useResultSlot = true;
  }

  // "out" arguments with specified origins or address spaces use a result slot.
  if (resultArg.refOriginExpr &&
      resultArg.convention == ParsedArgument::kConventionOut)
    useResultSlot = true;

  // If it is memory-only, pass it indirectly as the last argument to the
  // function by-reference.
  if (useResultSlot) {
    // Synthesize a ByRefResult argument for the result.
    if (!resultArg.name)
      resultArg.name = StringAttr::get(shared.getContext(), "__result__");

    // Compute the RefType for this new argument with an implicit origin or
    // from the specified ref specification if present.
    Type refType;
    if (resultArg.refOriginExpr &&
        resultArg.convention == ParsedArgument::kConventionOut) {
      refType = processRefOriginSpecifier(
          resultArg.refOriginExpr, resultType, resultArg.name.strref(),
          tcSignature.paramList, RefSpecifierKind::kOutArgument);
    } else {
      refType = makeImplicitRefTypeForArg(resultArg, 0, resultType,
                                          /*isMutable*/ true, tcSignature);
    }

    resultArg.convention = ParsedArgument::kConventionByRefResult;
    resultArg.kgenConvention = ArgConvention::ByRefResult;
    resultArg.kwArgHandling = KWArgHandling::kKeywordOnly;
    tcSignature.argList.parsedArgs.push_back(resultArg);
    tcSignature.argTypes.push_back(resultType);
    tcSignature.defaults.push_back(TypedAttr());
    tcSignature.fullArgTypes.push_back(refType);

    // If this is for a lit.fn declaration (as opposed to a function type),
    // add a block argument for this.  We don't register this for name lookup
    // though, we don't want it to conflict with user identifiers, and it is
    // never looked up directly.
    if (fnDecl) {
      Block &body = *fnDecl->getOp().getBody();
      auto bbArg =
          body.addArgument(refType, shared.translateLocation(resultArg.loc));

      // Add a decl so this will be found by name lookup within the body.
      auto &resultDecl = shared.getDeclResolver().addFullyResolvedDecl(
          MLValue(bbArg), resultArg.name, resultArg.loc, &declScope);
      resultDecl.setArgOrParamNumber(
          static_cast<ssize_t>(tcSignature.argList.parsedArgs.size() - 1),
          /*isParameter=*/false);
      tcSignature.argASTDecls.push_back(&resultDecl);
    }

    // We know the ABI register result will be None now, which is trivial.
    if (!mightThrows)
      fullResultType = shared.getNoneType();
  }

  tcSignature.fullResultType = fullResultType;
}

// Return the declaration or `Self` expression at the root of a parenthesized
// field or element path.
static const ExprNode *getAccessPathRoot(const ExprNode *expr) {
  while (true) {
    if (auto *attr = dyn_cast<AttributeRefNode>(expr))
      expr = attr->base;
    else if (auto *subscript = dyn_cast<SubscriptNode>(expr))
      expr = subscript->base;
    else if (auto *paren = dyn_cast<ParenNode>(expr))
      expr = paren->subExpr;
    else
      break;
  }
  return isa<DeclRefNode>(expr) || expr->kind == ExprNode::kSelfLiteral
             ? expr
             : nullptr;
}

namespace {
/// Mirrors the `_value` of each `CallingConvention` in the standard library.
enum class CallingConvention : int64_t { Mojo = 0, C = 1 };
} // namespace

void TypeCheckedFnSignature::resolveABIExpr(IREmitter &typeEmitter) {
  SharedState &shared = paramList.shared;
  const ExprNode *expr = argList.abiExpr;
  SMLoc loc = expr->getLoc();

  // The contextual type is what lets the operand be written as `.c`, and
  // converts the "C" and "Mojo" string literals.
  ASTType convType =
      shared.lookupBuiltinType("CallingConvention", paramList.declScope, loc);
  if (convType.isTypeCheckErrorType())
    return;

  TypeCheckedParamList::DeferredTypingScope deferredTypingScope(paramList,
                                                                &typeEmitter);
  PValue pvalue = typeEmitter.emitExprPValue(expr, EC_ABI, convType);
  if (!pvalue)
    return;

  // `CallingConvention` holds an `Int`, which is a SIMD scalar, so the value
  // sits two fields deep. The first read leaves a rebind wrapper.
  TypedAttr boxed =
      ASTType::extractStructField(pvalue.get(), "_value", loc, shared);
  if (!boxed)
    return;
  TypedAttr value = ASTType::extractStructField(stripIdentityWrappers(boxed),
                                                "_mlir_value", loc, shared);
  if (!value)
    return;

  // The convention is part of the function type, so it must be known here.
  std::optional<int64_t> conv;
  if (auto simd = sugarDynCastIfPresent<SIMDAttr>(value);
      simd && simd.getValues().size() == 1 &&
      simd.getValues().front().getDType().isIntLike())
    conv = simd.getValues().front().getIntVal().getExtValue();
  if (!conv) {
    shared.emitError(loc)
        << "'abi()' operand must fold to a concrete CallingConvention; the "
           "calling convention is part of the function type and cannot "
           "depend on a parameter";
    return;
  }

  switch (static_cast<CallingConvention>(*conv)) {
  case CallingConvention::Mojo:
    return;
  case CallingConvention::C:
    argList.effects.setCABI(true);
    // A "C" ABI function cannot propagate a Mojo error across the C boundary.
    if (argList.effects.isThrows())
      shared.emitError(loc)
          << "'abi(\"C\")' function may not be marked 'raises'; remove "
             "'raises' or use 'abi(\"Mojo\")'";
    return;
  }
  shared.emitError(loc) << "'abi()' operand " << std::to_string(*conv)
                        << " is not a CallingConvention; use '.c' or '.mojo'";
}

/// Type check the source access specifications in `argList.refinedAccesses`
/// and produce the nested-origin mode and validated `accessSets` IR. Resolves
/// each path to an origin and checks for inaccessible origins, overlapping and
/// redundant rules, and expansions of the default access.
void TypeCheckedFnSignature::checkAccessesSpec() {
  if (partial || argList.refinedAccesses.empty())
    return;

  SharedState &shared = paramList.shared;
  IREmitter emitter(paramList.declScope, EC_Origin);
  struct AccessSet {
    TypedAttr root;
    SmallVector<TypedAttr> accesses;
    SmallVector<TypedAttr> specifiedOrigins;
    SmallVector<SMLoc> locations;
  };
  SmallVector<AccessSet> sets;

  for (const ParsedOriginAccess &parsed : argList.refinedAccesses) {
    if (parsed.kind == ParsedOriginAccess::NestedOrigins) {
      if (nestedOriginAccessExpr ||
          nestedOriginAccess != NestedOriginAccess::Unrestricted) {
        shared.emitError(parsed.loc,
                         "nested-origin access mode was already specified");
        continue;
      }
      // Lower the enum to the i32 that origin metadata expects.
      // _mlir_access_mode preserves references to associated comptimes as
      // parameter expressions so they can be resolved after specialization.
      ASTType mode = shared.lookupBuiltinType("NestedOriginAccess",
                                              paramList.declScope, parsed.loc);
      if (mode.isTypeCheckErrorType())
        continue;
      PValue value = emitter.emitExprPValue(parsed.originExpr, EC_Origin, mode);
      if (!value)
        continue;
      SyntheticNode receiver(parsed.loc, value);
      AttributeRefNode method(&receiver, parsed.loc, "_mlir_access_mode");
      CallNode call(&method, parsed.loc, {}, parsed.loc);
      if (PValue raw = emitter.emitExprPValue(&call, EC_Origin)) {
        if (!raw.get().getType().isSignlessInteger(32))
          shared.emitError(parsed.loc,
                           "nested-origin access mode must lower to i32");
        else
          nestedOriginAccessExpr = raw.get();
      }
      continue;
    }

    // Verify that it is syntactically valid so we can reject invalid cases with
    // a good error message.
    const ExprNode *pathRoot = getAccessPathRoot(parsed.originExpr);
    if (!pathRoot) {
      shared.emitError(parsed.originExpr->getLoc(),
                       "access origin must be a name, field, or element path");
      continue;
    }
    // Result slots are not in the expression scope, so reject an `out`
    // argument here before resolving its name. `Self` is a type expression,
    // so `Self.origin` does not refer to an out `self` result slot.
    if (auto *declRef = dyn_cast<DeclRefNode>(pathRoot))
      if (argList.resultArg.convention == ParsedArgument::kConventionOut &&
          argList.resultArg.name &&
          argList.resultArg.name.strref() == declRef->spelling) {
        shared.emitError(
            parsed.loc,
            "'out' arguments cannot have refined access specifications");
        continue;
      }

    // An owned register argument has no signature storage origin. Diagnose
    // direct refinements of its storage before trying to resolve that origin.
    // Paths through the value can still refer to embedded origins.
    if (auto *declRef = dyn_cast<DeclRefNode>(parsed.originExpr))
      if (llvm::any_of(argList.parsedArgs, [&](const ParsedArgument &arg) {
            return arg.name && arg.name.strref() == declRef->spelling &&
                   arg.kgenConvention == ArgConvention::OwnedReg;
          })) {
        shared.emitError(parsed.loc,
                         "'var' arguments are always mutable and cannot have "
                         "refined access specifications");
        continue;
      }

    TypedAttr origin;
    // An access path may name a value field, an explicit origin parameter, or
    // another expression that resolves to an origin.
    emitter.emitExpressionWithoutEvaluatingIt(
        parsed.originExpr, EC_Origin,
        [&](CValue result, IREmitter &emitter, Block &) {
          origin = emitter.extractOriginOf(parsed.originExpr, result);
        });
    if (!origin) {
      shared.emitError(parsed.originExpr->getLoc(),
                       "access path does not resolve to an origin");
      continue;
    }
    if (sugarIsa<AnyOriginAttr, OriginUnionAttr, OriginSubtreeAttr,
                 InteriorOriginAttr>(origin)) {
      shared.emitError(parsed.originExpr->getLoc(),
                       "access specifications may not use AnyOrigin, origin "
                       "unions, subtree origins, or interior origins");
      continue;
    }

    TypedAttr root = OriginMutCastAttr::strip(origin);
    while (TypedAttr base = OriginType::getProjectionBase(root)) {
      root = base;
      root = OriginMutCastAttr::strip(root);
    }

    // Only an argument's outer reference denotes its storage. Origins inside
    // the argument's value are independent function parameters, even when the
    // source path starts with an argument expression such as `self.origin`.
    SmallVector<size_t> storageArguments;
    for (auto [index, argType] : llvm::enumerate(fullArgTypes))
      if (auto refType = dyn_cast<RefType>(argType);
          refType && isEqualCanon(refType.getOrigin(), root))
        storageArguments.push_back(index);

    auto argumentContainsOrigin = [&](Type argType) {
      SmallVector<TypedAttr> argumentOrigins =
          shared.cachedOriginFinder.findOriginsIn({argType});
      return llvm::any_of(argumentOrigins, [&](TypedAttr argumentOrigin) {
        return isUnspecializedOriginWithin(origin, argumentOrigin);
      });
    };
    if (llvm::none_of(fullArgTypes, argumentContainsOrigin)) {
      shared.emitError(parsed.originExpr->getLoc(),
                       "access origin is not reachable through any argument");
      continue;
    }

    bool invalidStorageArgument = false;
    for (size_t argumentIndex : storageArguments) {
      auto &argument = argList.parsedArgs[argumentIndex];
      if (argument.convention == ParsedArgument::kConventionVar) {
        shared.emitError(parsed.loc,
                         "'var' arguments are always mutable and cannot have "
                         "refined access specifications");
        invalidStorageArgument = true;
      } else if (argument.convention ==
                 ParsedArgument::kConventionByRefResult) {
        shared.emitError(
            parsed.loc,
            "'out' arguments cannot have refined access specifications");
        invalidStorageArgument = true;
      } else if (argument.variadicKind != VariadicKind::None) {
        shared.emitError(parsed.loc,
                         "variadic arguments and packs cannot have refined "
                         "access specifications");
        invalidStorageArgument = true;
      }
      if (invalidStorageArgument)
        break;
    }
    if (invalidStorageArgument)
      continue;

    // A storage refinement may only narrow every argument that uses that
    // origin directly. Embedded origins are independent of their containers'
    // argument conventions.
    bool expandsDefault =
        parsed.kind == ParsedOriginAccess::Mutable &&
        llvm::any_of(storageArguments, [&](size_t argumentIndex) {
          auto defaultAccess = getDefaultArgumentAccess(
              argList.parsedArgs[argumentIndex].kgenConvention);
          return defaultAccess && !*defaultAccess;
        });
    if (expandsDefault) {
      shared.emitError(
          parsed.loc,
          "access specification may not expand the argument's default access");
      continue;
    }

    // Field projections share one replacement root. Explicit origin
    // parameters naturally remain their own roots, even when several
    // arguments carry them.
    auto setIt = llvm::find_if(sets, [&](const AccessSet &set) {
      return isEqualCanon(set.root, root);
    });
    if (setIt == sets.end()) {
      sets.push_back({root, {}, {}, {}});
      setIt = std::prev(sets.end());
    }

    // A rule for an enclosing or enclosed origin would give one access two
    // potentially conflicting specifications.
    auto overlap = llvm::find_if(setIt->specifiedOrigins, [&](TypedAttr other) {
      return originsOverlap(origin, other);
    });
    if (overlap != setIt->specifiedOrigins.end()) {
      size_t previousIndex = overlap - setIt->specifiedOrigins.begin();
      auto diag = shared.emitError(parsed.originExpr->getLoc(),
                                   "overlapping origin access specifications");
      diag.attachNote(setIt->locations[previousIndex])
          << "previous access specification is here";
      continue;
    }

    if (!storageArguments.empty() && isEqualCanon(root, origin)) {
      bool specifiesMutable = parsed.kind == ParsedOriginAccess::Mutable;
      if (parsed.kind != ParsedOriginAccess::None &&
          llvm::all_of(storageArguments, [&](size_t argumentIndex) {
            auto defaultAccess = getDefaultArgumentAccess(
                argList.parsedArgs[argumentIndex].kgenConvention);
            return defaultAccess && *defaultAccess == specifiesMutable;
          }))
        shared.emitWarning(
            parsed.loc,
            "access specification is redundant with the argument's default "
            "access");
    }

    setIt->specifiedOrigins.push_back(origin);
    setIt->locations.push_back(parsed.loc);
    if (parsed.kind == ParsedOriginAccess::Mutable)
      setIt->accesses.push_back(origin);
    else if (parsed.kind == ParsedOriginAccess::Immutable)
      setIt->accesses.push_back(OriginMutCastAttr::get(origin, false));
  }

  for (const AccessSet &set : sets)
    accessSets.push_back(
        OriginAccessSetAttr::get(shared.getContext(), set.root, set.accesses));
}

/// Emit the argument types, default values, and result type and determine
/// the argument conventions.
///
/// 'fnDecl' will be null when this is a function type, which doesn't have a
/// declaration.
TypeCheckedFnSignature::TypeCheckedFnSignature(TypeCheckedParamList &paramList,
                                               ParsedArgumentList &argList,
                                               const ExprNode *originExpr,
                                               DefASTDecl *fnDecl,
                                               StringAttr baseName,
                                               bool partial)
    : partial(partial), paramList(paramList), argList(argList),
      nestedOriginAccess(argList.nestedOriginAccess) {

  if (baseName) { // Function pointer types don't have a name.
    fnInfo =
        SpecialFunctionInfo::get(SpecialFunctionInfo::lookupKind(baseName));

    // Recognize copy and move constructors by their keyword arg.
    if (fnInfo.kind == SpecialFunctionKind::kInit &&
        argList.parsedArgs.size() == 1 &&
        argList.parsedArgs[0].kwArgHandling == KWArgHandling::kKeywordOnly) {
      if (argList.parsedArgs[0].name.strref() == "move")
        fnInfo = SpecialFunctionInfo::get(SpecialFunctionKind::kMoveCtor);
      else if (argList.parsedArgs[0].name.strref() == "copy")
        fnInfo = SpecialFunctionInfo::get(SpecialFunctionKind::kCopyCtor);
    }
  }
  SharedState &shared = paramList.shared;
  IREmitter typeEmitter(paramList.declScope, EC_Type);

  // If this definition is a struct/class member, compute the self type.
  if (fnDecl) {
    if (TypeScopeASTDecl *parent = fnDecl->tryGetMethodParentDecl()) {
      // The parent decl must be fully resolved in order to resolve any of its
      // members.
      assert(parent->resolvedness == DeclResolvedness::body);
      selfType = parent->getSelfType();
    }
  }

  // If this is a well-known function like `__init__`, perform early semantic
  // checks and clarify what special function it really is.
  // This logic happens before type checking, so we need to be very careful
  // to only process it if defined correctly.  We let downstream checks diagnose
  // the errors.
  auto checkInitializer = [&]() -> LogicalResult {
    if (!selfType) {
      fnDecl->setErroneous();
      shared.emitError(fnDecl->getLoc(), "'")
          << fnInfo.name << "' must be a method";
      return failure();
    }

    // Initializers without an out argument or a -> Self result are incorrect.
    if (!argList.resultArg.name &&
        (!argList.resultArg.typeExpr || // Allow "no ->" and "-> None"
         argList.resultArg.typeExpr->kind == ExprNode::kNoneLiteral)) {
      shared.emitError(
          fnDecl->getLoc(),
          "__init__ method must return Self type with 'out' argument");
      return failure();
    }

    // RegisterPassable values are movable by passing the register around, so
    // they can't define a move ctor.
    if (fnInfo.kind == SpecialFunctionKind::kMoveCtor &&
        selfType.isRegisterPassable(fnDecl->getLoc(), shared)) {
      shared.emitError(fnDecl->getLoc())
          << "'RegisterPassable' types must not declare explicit move "
             "constructors; values of these types have no identity, and "
             "the compiler can freely move them between registers";
      return failure();
    }

    // TrivialRegisterPassable guarantees a compiler-synthesized copy.
    if (fnInfo.kind == SpecialFunctionKind::kCopyCtor &&
        selfType.provenConformsToBuiltinTrait("TrivialRegisterPassable",
                                              fnDecl->getLoc(), shared,
                                              shared.noAssumptions)) {
      shared.emitError(fnDecl->getLoc())
          << "trivial types must not declare explicit copy constructors; "
             "they are trivially copyable";
      return failure();
    }

    return success();
  };

  // Check initializers for validity.
  if (fnInfo.isInitializer()) {
    if (failed(checkInitializer())) {
      fnDecl->setErroneous();
      fnInfo = SpecialFunctionInfo();
    }
  }

  // __new__ and __init__ are implicitly static.
  if (fnInfo.flags & SpecialFunctionInfo::kImplicitlyStaticMethod)
    fnDecl->getOp().setIsStatic(true);

  if (fnInfo.isInstMethod() && !selfType) {
    shared.emitError(fnDecl->getLoc())
        << "'" << baseName.getValue()
        << "' must be a method, not a global function";
    fnDecl->setErroneous();
    fnInfo = SpecialFunctionInfo();
  }

  // TrivialRegisterPassable guarantees a compiler-synthesized destructor.
  if (fnInfo.kind == SpecialFunctionKind::kDeinit &&
      selfType.provenConformsToBuiltinTrait("TrivialRegisterPassable",
                                            fnDecl->getLoc(), shared,
                                            shared.noAssumptions)) {
    fnDecl->setErroneous();
    auto diag =
        shared.emitError(fnDecl->getLoc(), "trivial types must not declare '");
    diag << baseName.getValue() << "' methods; they are trivially destroyable";
    diag.attachNote(*fnDecl)
        << "trivial types have no identity; the compiler destroys them "
           "automatically with no observable effect";
    fnInfo = SpecialFunctionInfo();
  }

  if (argList.abiExpr)
    resolveABIExpr(typeEmitter);

  // Resolve all argument types, generating type check error types for any types
  // that could not be correctly resolved.
  for (size_t i = 0, e = argList.parsedArgs.size(); i != e; ++i)
    typeCheckOneArgument(i, fnDecl, *this);

  // Compute the result type.
  typeCheckResult(argList.resultArg, fnDecl, *this);

  // Type check any "accesses(imm arg)" specifications.
  checkAccessesSpec();

  // If a capture origin set was specified, emit it. It will be added to the
  // signature type later.
  if (originExpr) {
    // Special rule for `[_]` when specifying the capture origin set: the
    // set is a generator and will be autoparameterized.
    auto setType = OriginSetType::get(shared.getContext());
    if (originExpr->kind == ExprNode::kDiscardLiteral) {
      captureOrigins =
          GeneratorAttr::get({setType}, ParamIndexRefAttr::get(0, setType));
    } else {
      TypeCheckedParamList::DeferredTypingScope deferredTypingScope(
          paramList, &typeEmitter);
      captureOrigins =
          typeEmitter.emitExprPValue(originExpr, EC_Origin, setType);
    }
  }

  // Type check & emit the constraints.
  paramList.emitBodyConstraints();
}

/// This performs any special checks over the declaration based on its name
/// and whether it is a method.  This happens after decorator processing
/// because that is how defs work in Python.
///
/// If this function detects a problem, it marks the decl as erroneous and
/// resets fnInfo.
void TypeCheckedFnSignature::verifyFunctionNameBinding(DefASTDecl &decl,
                                                       StringAttr &name) {
  FnOp funcOp = decl.getOp();

  MutableArrayRef<ParsedArgument> parsedArgs = argList.parsedArgs;
  ArrayRef<Type> argTypes = this->argTypes;
  auto &shared = paramList.shared;

  // '__del__' is a deprecated spelling of the destructor; canonicalize it to
  // '__deinit__' here so every downstream consumer of the function's name
  // (the AST and the MLIR it lowers to) only ever sees the canonical form.
  if (fnInfo.kind == SpecialFunctionKind::kDeinit &&
      name.getValue() == "__del__") {
    shared.emitWarning(decl.getLoc(),
                       "'__del__' is deprecated; use '__deinit__'")
        << FixIt::replaceToken(decl.getLoc(), "__deinit__");
    name = StringAttr::get(shared.getContext(), "__deinit__");
  }

  // On any semantic error we mark the declaration erroneous - so references to
  // it don't type check, and we clear our special function information.  This
  // reduces cascade errors.
  auto emitErrorLoc = [&](SMLoc loc,
                          const Twine &message = Twine()) -> MojoInflightDiag {
    fnInfo = SpecialFunctionInfo();
    decl.setErroneous();
    return shared.emitError(loc, message);
  };
  auto emitError = [&](const Twine &message = Twine()) -> MojoInflightDiag {
    fnInfo = SpecialFunctionInfo();
    decl.setErroneous();
    return shared.emitError(funcOp.getLoc(), message);
  };

  // If the argument list has a mut result or mut error, ignore it for type
  // checking purposes.
  while (!parsedArgs.empty() && parsedArgs.back().convention ==
                                    ParsedArgument::kConventionByRefResult) {
    parsedArgs = parsedArgs.drop_back();
    argTypes = argTypes.drop_back();
  }

  // If this definition is a struct/class member, compute the self type.
  ASTType selfType;
  constexpr size_t kSelfArgNo = 0;
  if (ASTDecl *parent = decl.getParentDecl();
      parent && isa<TypeASTDecl>(parent)) {
    // The parent decl must be fully resolved in order to resolve any of its
    // members.
    assert(parent->resolvedness == DeclResolvedness::body);
    selfType = cast<TypeASTDecl>(parent)->getSelfType();
  }

  // Check any special function information.

  // A self result declared with a specialization of Self (e.g.
  // `out self: S[Int]`) is typed as Self, with a body constraint that each of
  // Self's parameters is identical to the declared one.
  auto constrainSelfToDeclaredType = [&](ASTType declaredType,
                                         const ParsedArgument &selfArg) {
    if (selfArg.isErroneous || selfType.isEqualCanon(declaredType) ||
        selfType.getDecl(shared) != declaredType.getDecl(shared))
      return declaredType;

    TypedAttr prop = SIMDAttr::getScalarBool(shared.getContext(), true);
    for (auto [l, r] : llvm::zip_equal(declaredType.getParamBindings(),
                                       selfType.getParamBindings()))
      prop =
          ParamOperatorAttr::get(POC::And, prop, ParamIdenticalAttr::get(l, r));

    std::string constraintMsg;
    llvm::raw_string_ostream os(constraintMsg);
    os << "Self type '";
    selfType.print(os, {&shared});
    os << "' is not identical to the declared type '";
    declaredType.print(os, {&shared});
    os << "'";
    os.flush();

    paramList.emittedBodyConstraints.push_back(ConstraintAttr::get(
        prop, shared.diags.translateLocation(selfArg.loc),
        StringAttr::get(shared.getContext(), constraintMsg)));
    return selfType;
  };

  // Check that the 'self' argument/result of a method was specified correctly.
  if (selfType) {
    if (fnInfo.flags & SpecialFunctionInfo::kSelfResult) {
      // __new__ and __init__ require a Self result type, or a specialization
      // thereof.
      checkSelfArgument(decl, resultType, argList.resultArg,
                        /*isSelfResult*/ true);
      resultType = constrainSelfToDeclaredType(resultType, argList.resultArg);
    } else if (funcOp.getIsStatic()) {
      // Static methods don't have a self argument.
    } else if (argTypes.empty()) {
      emitError("self argument must be present in instance method");
    } else {
      // Normal methods require a self argument.
      checkSelfArgument(decl, argTypes[kSelfArgNo], parsedArgs[kSelfArgNo],
                        /*isSelfResult*/ false);
      this->argTypes[kSelfArgNo] = constrainSelfToDeclaredType(
          argTypes[kSelfArgNo], parsedArgs[kSelfArgNo]);
    }
  }

  // Verify the argument count lines up.
  if (fnInfo.kind != SpecialFunctionKind::kNormal) {
    size_t numActualArgs = parsedArgs.size();
    size_t numMin = fnInfo.minNumArguments;
    ssize_t numMax = fnInfo.maxNumArguments;
    if (numMin == size_t(numMax) && numActualArgs != numMin) {
      emitError() << name << " requires " << numMin << " operand"
                  << plural(numMin);
    } else if (numActualArgs < numMin) {
      emitError() << name << " requires at least " << numMin << " operand"
                  << plural(numMin);
    } else if (numMax != -1 && numActualArgs > size_t(numMax)) {
      emitError() << name << " requires at most " << size_t(numMax)
                  << " operand" << plural(numMax);
    }
  }

  // Check other invariants based on method flags.
  if (fnInfo.isInstMethod()) {
    if (!selfType) {
      emitError() << name << " must be a method";
    } else if (funcOp.getIsStatic()) {
      if (!(fnInfo.flags & SpecialFunctionInfo::kImplicitlyStaticMethod))
        emitError("special method must not be a static method; remove the "
                  "static method decorator");
    }
  }

  // Get the user-declared result type, which might be a memory-only type.
  ASTType declaredResultType = resultType;

  // If the function is required to return None, verify that.
  if (fnInfo.hasNoneResult() && !declaredResultType.isNoneType())
    emitError() << name << " result type must be elided (or None)";

  // Reject special functions declared as throwing when that is invalid.
  if (argList.effects.isThrows() &&
      fnInfo.flags & SpecialFunctionInfo::kCannotRaise) {
    const char *fnName;
    if (fnInfo.kind == SpecialFunctionKind::kCopyCtor)
      fnName = "copy constructor";
    else if (fnInfo.kind == SpecialFunctionKind::kMoveCtor)
      fnName = "move constructor";
    else {
      assert(fnInfo.kind == SpecialFunctionKind::kDeinit);
      fnName = "destructor";
    }

    emitError() << fnName
                << " must not declare 'raises'; remove the 'raises' keyword";
  }

  // Shared logic to diagnose the 'self' argument of __del__ and __moveinit__.
  auto diagnoseSelfForDelAndMoveInit = [&](const char *argName) {
    // This method is going to consume the passed value.
    if (parsedArgs[kSelfArgNo].convention != ParsedArgument::kConventionVar &&
        parsedArgs[kSelfArgNo].convention !=
            ParsedArgument::kConventionDeinit) {
      emitErrorLoc(parsedArgs[kSelfArgNo].loc, "'")
          << argName << "' argument must be passed as 'deinit'";
      parsedArgs[kSelfArgNo].convention = ParsedArgument::kConventionDeinit;
    }
  };

  // Diagnose common errors and handle other special cases.
  switch (fnInfo.kind) {
  default:
    break;
  case SpecialFunctionKind::kNew:
    emitError("'__new__' is not supported on structs; use '__init__' instead");
    break;
  case SpecialFunctionKind::kMLIRI1:
    if (!declaredResultType.mlirType.isSignlessInteger(1))
      emitError() << name << " result type must be __mlir_type.i1";
    break;
  case SpecialFunctionKind::kCopyCtor: {
    assert(parsedArgs.size() == 1 && "arg count already checked above");
    if (parsedArgs[kSelfArgNo].convention == ParsedArgument::kConventionImm) {
      // ok.
    } else if (parsedArgs[kSelfArgNo].convention ==
               ParsedArgument::kConventionRef) {
      // Allow ref if the origin is immutable or flexible.
      if (cast<RefType>(fullArgTypes[kSelfArgNo]).isMutableKnown(true)) {
        emitErrorLoc(
            parsedArgs[kSelfArgNo].loc,
            "existing value argument must be passed as an immutable 'ref'");
      }
    } else {
      emitErrorLoc(parsedArgs[kSelfArgNo].loc,
                   "existing value argument must be passed as 'imm'");
    }
    break;
  }
  case SpecialFunctionKind::kMoveCtor: {
    assert(parsedArgs.size() == 1 && "arg count already checked above");
    diagnoseSelfForDelAndMoveInit("move");
    break;
  }
  case SpecialFunctionKind::kDeinit:
    assert(parsedArgs.size() == 1 && "arg count already checked above");
    diagnoseSelfForDelAndMoveInit("self");
    break;
  }

  // If we have a special function kind and didn't have any errors with it,
  // remember which kind it is.
  if (fnInfo.kind != SpecialFunctionKind::kNormal)
    funcOp.setSpecialFnKind(uint8_t(fnInfo.kind));
}

/// In a method with a self argument, check to make sure it has the correct
/// type and invariants. "isSelfResult" is true for initializers that return
/// Self, they don't take it as an input argument.
void TypeCheckedFnSignature::checkSelfArgument(ASTDecl &decl,
                                               ASTType selfArgType,
                                               const ParsedArgument &selfArg,
                                               bool isSelfResult) const {
  auto &shared = paramList.shared;

  // Don't check broken args, because we don't want redundant diagnostics.
  if (selfArg.isErroneous)
    return;
  // It ok if it exactly matches.
  if (selfType.isEqualCanon(selfArgType))
    return;

  // If an error was already diagnosed with the type, disable follow-ons.
  if (isa<TypeCheckErrorType>(selfArgType)) {
    selfArg.isErroneous = true;
    return;
  }

  auto emitErrorLoc = [&](SMLoc loc) -> MojoInflightDiag {
    decl.setErroneous();
    return shared.emitError(loc);
  };

  if (!isSelfResult && !allowCustomSelfType) {
    emitErrorLoc(selfArg.loc)
        << "'self' argument must have type 'Self'; use a 'where' clause "
           "to constrain the 'Self' type instead";
    return;
  }

  // It is ok if the self type has different parameters than the
  // declaration, this is a form of conditional conformance.
  if (selfType.getDecl(shared) != selfArgType.getDecl(shared)) {
    // Otherwise, this is an unrecognized self type. If this is a trait,
    // the explicit self type is very hard to specify in mojo, so we
    // suggest to use 'Self' instead.
    auto diag = emitErrorLoc(selfArg.loc) << "'self' argument must have type ";
    if (decl.getParentDecl() && isa<TraitASTDecl>(decl.getParentDecl()))
      diag << "'Self' in trait method declaration";
    else
      diag << selfType;
    diag << ", but actually has type " << selfArgType;
    if (selfArg.typeExpr)
      diag << selfArg.typeExpr->getRange();
    selfArg.isErroneous = true;
    return;
  }

  // We are done with normal methods here.
  if (!isSelfResult)
    return;

  // If this is an init with a specialized result that has different
  // parameters than Self, then the declared parameter cannot be used - such
  // a thing would cause cycles in parameter inference that cannot solve:
  //   struct Cyclic[a: Int]: def __init__(out self: Cyclic[Self.a + 1]): ...
  // or that can lead to complicated cases like:
  //   struct Weird[T: AnyType]: def __init__(a: T, out self: Weird[Int]):
  // if you can compute the result type, you don't need to also use it some
  // other way.
  ArrayRef<TypedAttr> selfParams = selfType.getParamBindings();
  ArrayRef<TypedAttr> selfResultParams = selfArgType.getParamBindings();
  assert(selfParams.size() == selfResultParams.size() &&
         "self params and result params must match");
  SmallDenseMap<ParamDeclRefAttr, TypedAttr, 2> disabledParams;
  for (auto [selfParam, resultParam] :
       llvm::zip(selfParams, selfResultParams)) {
    // Don't disable the parameter if it is the same as the result, e.g.
    // disable 'x' but not 'y' here:
    //   struct T[x: Int, y: Int]:
    //     def __init__(out self: T[1, y]): ...
    if (selfParam != resultParam)
      disabledParams[cast<ParamDeclRefAttr>(selfParam)] = resultParam;
  }

  // If any parameters are disabled, scan the parameter and argument list
  // to make sure they didn't appear there.
  if (disabledParams.empty())
    return;

  bool hadError = false;
  SmallVector<ParamDeclRefAttr> paramUses;
  auto checkDecl = [&](Type argType, SMLoc loc, const ExprNode *expr) {
    paramUses.clear();
    shared.collectParamRefsInType(argType, paramUses);
    for (ParamDeclRefAttr use : paramUses) {
      if (!disabledParams.count(use))
        continue;
      auto diag = emitErrorLoc(loc)
                  << "cannot use Self parameter " << use
                  << " in constructor whose result defines it to "
                  << disabledParams[use];
      if (expr)
        diag << expr->getRange();
      selfArg.isErroneous = true;
      hadError = true;
      return;
    }
  };

  // Check the parameters.
  for (auto [param, paramDeclAttr, paramLoc] :
       llvm::zip(paramList.paramDeclAttrs, paramList.paramDeclAttrs,
                 paramList.locations)) {
    checkDecl(paramDeclAttr.getType(), paramLoc, nullptr);
    if (hadError)
      return;
  }

  // Check the arguments.
  for (auto [arg, argType] : llvm::zip(argList.parsedArgs, argTypes)) {
    checkDecl(argType, arg.loc, arg.typeExpr);
    if (hadError)
      return;
  }
}

FunctionType TypeCheckedFnSignature::getFunctionType() const {
  return FunctionType::get(fullResultType.mlirType.getContext(), fullArgTypes,
                           {fullResultType.mlirType});
}

/// Form a LIT signature packaging up all the stuff we need to know about this
/// type checked function.
FnTypeGeneratorType TypeCheckedFnSignature::getFnTypeGeneratorType() const {
  MLIRContext *ctx = paramList.shared.getContext();

  size_t numArgs = argList.parsedArgs.size();
  SmallVector<PogMetadataAttr> argPogs;
  argPogs.reserve(numArgs);
  SmallVector<ArgConvention> argConventions;
  argConventions.reserve(numArgs);

  ArgConvention argVariadicOrigConvention = ArgConvention::ByRefError;
  [[maybe_unused]] int numVariadics = 0;
  for (auto [idx, arg] : llvm::enumerate(argList.parsedArgs)) {
    if (arg.variadicKind == VariadicKind::PosVarArg ||
        arg.variadicKind == VariadicKind::PackVarArg)
      ++numVariadics;
    // The convention of a pack argument holds its element convention.
    if (arg.variadicKind == VariadicKind::PosVarArg)
      argVariadicOrigConvention = arg.variadicArgConvention;

    argPogs.emplace_back(
        PogMetadataAttr::get(arg.name, arg.getKWArgHandlingAsPassingKind(),
                             arg.variadicKind, defaults[idx]));
    argConventions.push_back(arg.kgenConvention);
  }
  assert(numVariadics <= 1 && "There can be at most one variadic argument");

  PogListAttr paramListAttr = paramList.getParamListAttr();
  auto argListAttrs = PogListAttr::get(ctx, argPogs, /*bodyConstraints=*/{},
                                       argVariadicOrigConvention);
  auto metadata = FnOriginMetadataAttr::get(
      ctx, implicitOriginDecls.size(),
      getOriginsAccessibleByParams(paramListAttr, paramList.paramDeclAttrs,
                                   paramList.shared, captureOrigins),
      definesInteriorOrigins,
      nestedOriginAccessExpr
          ? nestedOriginAccessExpr
          : getNestedOriginAccessConstant(ctx, nestedOriginAccess),
      accessSets);

  /// We shouldn't have internal verifier errors here, but if we do, try to
  /// emit them at some location of merit because something snuck through
  /// semantic analysis.  We should treat these as bugs in the parser.
  auto emitError = [&] {
    // Find some loc to use.
    Location loc = UnknownLoc::get(ctx);
    if (!argList.parsedArgs.empty())
      loc = paramList.shared.translateLocation(argList.parsedArgs[0].loc);
    else if (!paramList.locations.empty())
      loc = paramList.shared.translateLocation(paramList.locations.back());
    return mlir::emitError(loc);
  };

  FunctionType functionType = getFunctionType();
  return FuncTypeGeneratorType::remapToFuncTypeGenerator(
      paramList.paramDeclAttrs, functionType, argConventions, argList.effects,
      metadata, paramListAttr, emitError, argListAttrs);
}
