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
// This file implements basic statement parsing.
//
//===----------------------------------------------------------------------===//

#include "ExprNodes.h"
#include "ExprPatterns.h"
#include "IREmitter.h"
#include "Mojo/MojoParser/ASTDecl.h"
#include "Mojo/MojoParser/Constraints.h"
#include "Mojo/MojoParser/DeclResolver.h"
#include "Mojo/MojoParser/Lexer.h"
#include "MojoUtils.h"
#include "OverloadSet.h"
#include "ParserBase.h"
#include "Support/Compiler/OperationUtils.h"

#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENUtils.h"
#include "Mojo/LITDialect/LITAttrs.h"
#include "Mojo/LITDialect/LITOps.h"
#include "Mojo/LITDialect/OriginTrackable.h"
#include "Mojo/LITDialect/SpecialFunctions.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/POPDialect/POPTypes.h"
#include "Mojo/ToolCommon/CompilationOptions.h"

#include "Mojo/MojoParser/ASTType.h"
#include "Support/Compiler/OperationUtils.h"
#include "Support/DebugInfoDialect/IR/DIBuilder.h"
#include "Support/DebugInfoDialect/IR/DebugInfoOps.h"
#include "mlir/Dialect/Index/IR/IndexAttrs.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/SourceMgr.h"
#include <filesystem>
#include <limits>

using namespace M::KGEN::LIT;
using namespace M::KGEN;
using M::HLCF::ReturnOp;
using M::HLCF::UnreachableOp;
using namespace M;

//===----------------------------------------------------------------------===//
// Doc String support logic
//===----------------------------------------------------------------------===//

/// Parse the doc string and get its spelling into the specified string if
/// present, otherwise leave it empty.
void ParserBase::parseDocString(StringRef &docString) {
  // We don't want to treat things like "foo".print() as a doc string, so
  // consume any string toke and check to see if the next token is on a new
  // line.
  auto beforeStringCursor = LexerCursor(lexer);
  StringRef tokSpelling = getTokenSpelling();
  if (!consumeIf(Token::string))
    return; // Obviously no doc string.

  if (getToken().isStartOfLine())
    docString = tokSpelling;
  else // Start of another expression.
    beforeStringCursor.restore(lexer);
}

void ParserBase::parseDocString(ASTDecl &decl) {
  // The doc string is simply a follow-on string literal.
  StringRef docString;
  parseDocString(docString);
  if (docString.empty())
    return;
  if (auto astDeclOp =
          dyn_cast_or_null<ASTDeclInterface>(decl.getIfOperation())) {
    Location loc = shared.diags.translateLocation(
        lexer.getStringLiteralStartLoc(docString));

    astDeclOp.setDocStringAttr(DocStringAttr::get(
        StringAttr::get(getContext(), lexer.getStringLiteralValue(docString)),
        dyn_cast<FileLineColLoc>(loc)));
  }
}

//===----------------------------------------------------------------------===//
// Decorator support logic
//===----------------------------------------------------------------------===//

/// Return true if this token is the start of a statement that should not exist
/// on the same line as a @decorator specification. This is used to improve
/// error recovery.
static bool isStatementThatMightHaveDecorators(Token::Kind tokenKind) {
  switch (tokenKind) {
  case Token::kw_if:
  case Token::kw_for:
  case Token::kw_while:
  case Token::kw_try:
  case Token::kw_with:
  case Token::kw_match:
  case Token::kw___match:
  case Token::kw_guard:
  case Token::kw___async:
  case Token::kw_def:
  case Token::kw_fn:
  case Token::kw_struct:
  case Token::kw_enum:
  case Token::kw___enum:
  case Token::kw_union:
  case Token::kw___union:
  case Token::kw_class:
  case Token::kw_from:
  case Token::kw_import:
  case Token::kw_pass:
  case Token::kw_var:
  case Token::kw_comptime:
  case Token::kw___mlir_region:
  case Token::kw_return:
  case Token::kw_raise:
  case Token::kw_continue:
  case Token::kw_break:
    return true;
  default:
    return false;
  }
}

SmallVector<std::pair<ExprNode *, LexerCursor>>
ParserBase::parseDecorators(ASTDecl &decl) {
  return parseDecorators(decl.getIndentation());
}

/// Parse any decorators that may be present for a statement at the specified
/// indentation level.  Note that this must be kept in sync with the logic in
/// parseStmt which skips over things until the right indentation level.
SmallVector<std::pair<ExprNode *, LexerCursor>>
ParserBase::parseDecorators(ssize_t indentation) {
  SmallVector<std::pair<ExprNode *, LexerCursor>> result;

  auto stopOnStatement = [&]() -> bool {
    return isStatementThatMightHaveDecorators(getToken().getKind());
  };

  llvm::SMLoc atLoc;
  while (consumeIf(Token::at, &atLoc)) {
    if (getToken().isStartOfLine()) {
      emitError(atLoc,
                "found stray '@'; '@' must be followed by a decorator name");
      skipUntilIndentation(indentation, /*stopOnSemicolon=*/false,
                           stopOnStatement);
      continue;
    }

    ExprNode *decoratorExpr;
    LexerCursor cursor = lexer.getCursor();
    if (parseExpression(decoratorExpr, shared.persistentAllocator,
                        indentation)) {
      skipUntilIndentation(indentation, /*stopOnSemicolon=*/false,
                           stopOnStatement);
      break;
    }
    result.push_back({decoratorExpr, cursor});

    if (!getToken().isStartOfLine() ||
        ssize_t(getToken().getIndentation().value()) > indentation) {
      emitTokenError("unexpected tokens after decorator, each need to be on "
                     "their own line");
      skipUntilIndentation(indentation, /*stopOnSemicolon=*/false,
                           stopOnStatement);
    }
  }
  // Decorators are applied to a decl starting from the one closest to it, so
  // reverse the vector.
  std::reverse(result.begin(), result.end());
  return result;
}

static void initializeBuilderForFunctions(ASTDecl &curDeclScope,
                                          OpBuilder &builder) {
  // Special logic for functions.
  if (auto *defDecl = dyn_cast<DefASTDecl>(&curDeclScope)) {
    auto funcOp = defDecl->getOp();
    // The default of inserting at the end of the function isn't right,
    // because it will have an lit.endfn: insert before that instead.
    assert(isa<EndFnOp>(funcOp.getBody()->back()) &&
           "expected lit.endfn at the end of a function body");
    builder.setInsertionPoint(&funcOp.getBody()->back());
  }
}

//===----------------------------------------------------------------------===//
// StmtParser
//===----------------------------------------------------------------------===//

/// This class either holds generated `LIT::LoopOp` or an error kind (not error
/// message) indicating where the error occurred, which helps to either keep
/// running parser to get more errors or stop parsing.
struct LoopResult {
  enum class ErrorKind {
    none,
    inLoopBody,
    inLoopStmt,
  };

  LoopResult(LIT::LoopOp loopOp) : loopOp(loopOp) {
    assert(loopOp && "expected non-nullptr `LIT:ForOp`");
  }

  LoopResult(ErrorKind kind) : error(kind) {
    assert(error != ErrorKind::none && "expected error kind to be set");
  }

  explicit operator bool() const { return loopOp != nullptr; }
  bool hasErrorInLoopBody() const {
    assert(!loopOp && "`LIT::ForOp` was successfully parsed");
    return error == ErrorKind::inLoopBody;
  }

  LIT::LoopOp getLoopOp() const {
    assert(loopOp && "expected non-nullptr `LIT:ForOp`");
    return loopOp;
  }

private:
  LIT::LoopOp loopOp = nullptr;
  ErrorKind error = ErrorKind::none;
};

/// This class provides the implementation details of the concrete Lightning
/// grammar.
namespace {
/// Decorators accepted on a `from ... import ...` statement.
struct FromImportDecorators {
  bool hasStableOverride = false;
  bool docInline = false;
};

static OpBuilder getScopeEndBuilder(ASTDecl &decl) {
  if (auto *functionDecl = dyn_cast<DefASTDecl>(&decl))
    return OpBuilder::atBlockEnd(functionDecl->getOp().getBody());
  return cast<OpASTDecl>(decl).getDeclEndBuilder();
}

/// A condition that is either a Boolean expression or a pattern tested against
/// a subject expression.
///
/// A semicolon-separated conditional list consists of these clauses.
struct ConditionalClause {
  ExprNode *conditionExpr = nullptr;
  ExprNode *patternExpr = nullptr;

  bool isPatternMatch() const { return patternExpr; }
};

struct StmtParser : public ParserBase {
  StmtParser(Lexer &lexer, ASTDecl &curDeclScope,
             RaiseContext *raiseContext = nullptr)
      : ParserBase(curDeclScope.getShared(), lexer), parentDecl(curDeclScope),
        curDeclScope(&curDeclScope), builder(getScopeEndBuilder(curDeclScope)),
        curRaiseContext(raiseContext) {
    initializeBuilderForFunctions(curDeclScope, builder);
  }
  StmtParser(Lexer &lexer, IREmitter &emitter)
      : ParserBase(emitter.shared, lexer), parentDecl(emitter.getDeclScope()),
        curDeclScope(&emitter.getDeclScope()),
        builder(emitter.builder ? emitter.builder.value()
                                : getScopeEndBuilder(*curDeclScope)),
        curRaiseContext(emitter.getRaiseContext()) {
    if (!emitter.builder)
      initializeBuilderForFunctions(emitter.getDeclScope(), builder);
  }

  ASTDecl &getDeclScope() const { return *curDeclScope; }

  ASTDecl &getParentDecl() { return parentDecl; }
  OpBuilder &getBuilder() { return builder; }

  /// Push a debug info lexical block to represent a local variable scope.
  void pushLocalScope(DebugInfo::DIBuilder::ScopeGuard &scopeGuard);

  // Expression emission.

  RaiseContext *getRaiseContext() { return curRaiseContext; }

  IREmitter getEmitter() {
    return IREmitter(*curDeclScope, builder, getRaiseContext());
  }

  /// Get an expression emitter for a parameter expression.
  IREmitter getParamEmitter(ExprContext context) {
    return IREmitter(*curDeclScope, context, nullptr, getRaiseContext());
  }

  ParseResult parseSuite(ssize_t curIndent);
  void pushChildScope(DebugInfo::DIBuilder::ScopeGuard &scopeGuard,
                      llvm::SaveAndRestore<ASTDecl *> &keepDecl);
  /// Parse a "suite" body pushed under a local scope so any vardecls inside of
  /// it are popped at the end.
  ParseResult parseLocalScopeSuite(ssize_t curIndent);
  ParseResult parseStmt(bool onlySimpleStmt, bool &parsedCompound,
                        size_t stmtIndent);

  // Compound statements.
  ParseResult parseIfStmt(LexerCursor startCursor, size_t curIndent);
  ParseResult parseIf(Location ifLoc, LexerCursor startCursor, size_t curIndent,
                      bool isComptime);
  ParseResult parseConditionalClause(ConditionalClause &clause,
                                     size_t curIndent);
  /// Parse a semicolon-separated list of conditional clauses. Their
  /// expressions are emitted later, after earlier pattern bindings enter
  /// scope, so later clauses can refer to those bindings.
  ParseResult
  parseConditionalClauseList(SmallVectorImpl<ConditionalClause> &clauses,
                             size_t curIndent);
  /// Emit a compile-time condition from conditional clauses after
  /// materializing the bindings from preceding pattern clauses.
  FailureOr<TypedAttr>
  emitComptimeConditionalClauses(ArrayRef<ConditionalClause> clauses,
                                 SmallVectorImpl<PatternBoundName> &bindings,
                                 Location location, StringRef statementName);
  ParseResult parseGuardStmt(size_t curIndent, bool isComptime = false);
  ParseResult parseWhileStmt(size_t curIndent);
  ParseResult parseMatchStmt(size_t curIndent, bool isComptime);

  /// `comptime guard` parses its continuation into the successful branch. This
  /// stack records guards opened by the current and nested suites so each suite
  /// can terminate its own continuation when it reaches its closing dedent.
  SmallVector<HLCF::ComptimeIfOp> openComptimeGuards;

  /// Emit a non-empty list of match case entries as one `hlcf.match`. Each
  /// entry's command list is tested in its own case region; the match else is
  /// a no-op fallthrough. `emissionState` is shared across the cases so path
  /// projections are memoized for the whole match. `matchBuilder` owns
  /// residual command lists and recomputes their local coverage.
  void emitCases(ArrayRef<MatchCaseEntry> caseEntries,
                 PatternMatchBuilder &matchBuilder,
                 PatternEmitState &emissionState, bool inMatchCase);

  enum class PatternBindingMode {
    Borrow,
    Consume,
  };

  /// Stabilize a pattern subject without discarding ownership or reference
  /// mutability. Lazy lvalues become borrowed values so their getter runs once,
  /// while register rvalues get owned storage for field projections.
  CValue preparePatternSubject(CValue subject, ExprNode *subjectExpr);

  /// Compute the values used to initialize a pattern's bindings. Consuming
  /// patterns transfer children out of owned aggregate subjects; borrowing
  /// patterns preserve the subject so a failed guard can try a later case.
  LogicalResult preparePatternBindingValues(IREmitter &emitter,
                                            PatternEmitState &emissionState,
                                            ArrayRef<PatternBoundName> bindings,
                                            PatternBindingMode mode,
                                            SmallVectorImpl<CValue> &values);

  /// Prepare and install a pattern's bindings in the current declaration
  /// scope. Guard statements use `preparePatternBindingValues` directly
  /// because their bindings initialize slots outside the match region.
  LogicalResult materializePatternBindings(PatternEmitState &emissionState,
                                           ArrayRef<PatternBoundName> bindings,
                                           PatternBindingMode mode);

  /// Materialize a pattern binding, reusing an existing declaration for
  /// Or-patterns and otherwise leaving a name binding unresolved for
  /// IREmitter::emitResult to install directly.
  LogicalResult emitPatternBinding(IREmitter &emitter,
                                   const PatternBoundName &binding,
                                   CValue value);

  /// Emit a cluster of cases that share a leading pattern test. When
  /// `inMatchCase` is true, emission is already inside an `hlcf.match` case
  /// region; otherwise a fresh match (or equivalent CF) may be created.
  /// `matchBuilder` owns residual command lists and coverage state;
  /// `emissionState` is the match-wide path memo and emitter.
  void emitCaseCluster(ArrayRef<MatchCaseEntry> caseEntries,
                       PatternMatchBuilder &matchBuilder,
                       PatternEmitState &emissionState, bool inMatchCase);

  /// Emit `comptime match` as an `hlcf.comptime.if` elif chain: each case's
  /// pattern tests (and optional guard, AND'd in) become a PValue bool
  /// condition; bodies fill then/else regions. Pattern bindings are installed
  /// as PValues before the guard is evaluated and remain visible in the body.
  /// Unreachable arms are still parsed for diagnostics then sealed with
  /// `hlcf.unreachable`; a concluding match seals an empty else the same way.
  void emitComptimeCases(ArrayRef<MatchCaseEntry> caseEntries,
                         PatternEmitState &emissionState, size_t curIndent);

  // This emits the pattern for a 'for' loop, calling the specified 'bodyFn'
  // closure on success when in the scope of the loop, and the specified
  // 'errorFn' if there is a semantic error with the sequence expression or
  // target.
  // Return a struct with parsed ForOp or error kind to either abort parsing of
  // the parent suite or keep parsing it to get more errors.
  LoopResult emitForStmt(SMLoc forLoc, ExprNode *targetExpr, ExprNode *seqExpr,
                         std::function<LogicalResult()> bodyFn,
                         std::function<void()> errorFn = {});

  ParseResult parseForStmt(LexerCursor startCursor, size_t curIndent);
  ParseResult parseComptimeFor(size_t curIndent, SMLoc forLoc,
                               ExprNode *targetExpr, ExprNode *seqExpr);
  ParseResult parseTryStmt(size_t curIndent);
  ParseResult parseWithStmt(size_t curIndent);
  ParseResult parseSingleWithStmt(size_t curIndent, SMLoc smLoc, Location loc);
  TryOp emitErrorForwardingHandlers(TryOp tryOp, RaiseContext &tryContext,
                                    SMLoc sourceLoc);
  ParseResult
  handleRaisingFinallyRegion(TryOp tryOp, SMLoc loc,
                             function_ref<ParseResult()> populateFinallyBody);

  // Comptime statements.
  // Handles 'comptime <keyword>' statements and 'comptime' variable decls.
  ParseResult parseComptimeCompoundStmt(LexerCursor startCursor,
                                        size_t curIndent, bool hadDecorators);
  // Parses 'comptime if' after 'comptime' has been consumed.
  ParseResult parseComptimeIfStmt(LexerCursor startCursor, size_t curIndent);
  // Parses 'comptime for' after 'comptime' has been consumed.
  ParseResult parseComptimeForStmt(LexerCursor startCursor, size_t curIndent);

  // Helper to parse 'for <target> in <seq>:' syntax.
  ParseResult parseForTargetAndSequence(size_t curIndent, SMLoc &forLoc,
                                        ExprNode *&targetExpr,
                                        ExprNode *&seqExpr);
  // Parses 'comptime assert' after keywords are consumed.
  ParseResult parseComptimeAssertStmtBody(LexerCursor startCursor,
                                          size_t curIndent, SMLoc kwLoc);
  ParseResult parseReturnStmt(size_t returnIndent);
  ParseResult parseRaiseStmt(size_t raiseIndent);
  ParseResult parseAssertStmt(size_t assertIndent);
  ParseResult parseBreakOrContinueStmt(Token::Kind kind, StringRef name,
                                       StringRef opName);

  // Declarations.
  ParseResult parseFromImportStmt(FromImportDecorators decorators);
  ParseResult parseImportStmt();
  /// Emit an error and return failure if the current scope is not a valid
  /// location for an import statement. Imports are permitted at module scope
  /// (FileModuleOp) and at function scope (FnOp), including inside comptime
  /// control-flow (HLCF::ComptimeIfOp, HLCF::ComptimeForOp) which is
  /// transparent to this check. Runtime control-flow bodies (HLCF::IfOp,
  /// LIT::LoopOp, etc.) are rejected. \p kwLoc should be the location of the
  /// leading `from` or `import` keyword so the diagnostic caret lands on the
  /// keyword.
  ParseResult checkImportScope(SMLoc kwLoc);
  ParseResult parseImportModuleName(SharedState::ImportPath &parsedName,
                                    bool allowRelativeImport);
  ParseResult parseDefFnStmt(LexerCursor startCursor, size_t curIndent,
                             bool mayHaveImplicitDecorator);
  ParseResult parseStructStmt(LexerCursor startCursor, size_t curIndent);
  ParseResult parseEnumCaseStmt(size_t stmtIndent);
  ParseResult parseTraitStmt(LexerCursor startCursor, size_t curIndent);
  ParseResult parseExtensionStmt(LexerCursor startCursor, size_t curIndent);
  ParseResult parseClassStmt(LexerCursor startCursor, size_t curIndent);
  ParseResult parseVarStmt(LexerCursor startCursor, size_t stmtIndent);
  // Parse an alias/comptime declaration. The keyword ('alias' or 'comptime')
  // must be consumed before calling this, and its location passed as kwLoc.
  ParseResult parseAliasDeclStmtBody(LexerCursor startCursor, size_t stmtIndent,
                                     SMLoc kwLoc);
  ParseResult parseMLIRRegionStmt(LexerCursor startCursor, size_t curIndent);

  // Helper invoked during parseDefFnStmt, meant to mark defaulted trait method
  // (first token in the function body is not '...').
  void maybeMarkDefaultedTraitMethod(FnOp fnOp);

  /// Check if we're inside a struct or trait body (where control flow
  /// statements are not allowed). Returns true if we are, false otherwise.
  bool isInTypeBody() const;

  /// Check if we're at module/file scope (where control flow statements are
  /// not allowed). Returns true if we are, false otherwise.
  bool isInModuleScope() const;

  /// Emit an error for a control flow statement that must be contained in a
  /// function. \p stmtName is the name of the statement (e.g., "if", "for",
  /// "comptime if"). \p loc is the location for the diagnostic.
  void emitControlFlowNotInFunctionError(SMLoc loc, StringRef stmtName);

private:
  /// This is parent declaration / scope that we're parsing into.
  ASTDecl &parentDecl;
  /// This is the current declaration / scope.
  ASTDecl *curDeclScope;

  /// This is the builder that we are constructing IR into.
  OpBuilder builder;

  /// The innermost source-level construct accepting raised errors, or null if
  /// in a non-raising context.
  RaiseContext *curRaiseContext = nullptr;

  /// The error bound by the enclosing except clause, when parsing one. This is
  /// used by "raise;" to reraise the current error.
  VarDeclOp caughtErrorVarDecl;
};
} // namespace

void StmtParser::pushLocalScope(DebugInfo::DIBuilder::ScopeGuard &scopeGuard) {
  SMLoc curLoc = getToken().getLoc();
  FileLineColLoc loc = shared.diags.translateLocation(curLoc);
  scopeGuard = shared.diBuilder->pushNestedLexicalBlock(
      shared.diBuilder->createFile(loc.getFilename()), loc.getLine(),
      loc.getColumn());
}

bool StmtParser::isInTypeBody() const {
  return isa<TypeScopeASTDecl>(parentDecl);
}

bool StmtParser::isInModuleScope() const {
  return isa<FileModuleASTDecl>(parentDecl);
}

void StmtParser::emitControlFlowNotInFunctionError(SMLoc loc,
                                                   StringRef stmtName) {
  emitError(loc) << "'" << stmtName << "' must be contained in a function";
}

/// Stabilize a pattern subject without discarding ownership or reference
/// mutability. Lazy lvalues become borrowed values so their getter runs once,
/// while register rvalues get owned storage for field projections.
CValue StmtParser::preparePatternSubject(CValue subject,
                                         ExprNode *subjectExpr) {
  if (subject.getIfDLValue()) {
    subject = getEmitter().emitBValue({subject, subjectExpr}, EC_MatchSubject);
    if (!subject)
      return {};
  }

  if (subject.getIfSRValue())
    subject = getEmitter().emitMRValue({subject, subjectExpr}, EC_MatchSubject);
  return subject;
}

/// Compute the values used to initialize a pattern's bindings. Consuming
/// patterns transfer children out of owned aggregate subjects; borrowing
/// patterns preserve the subject so a failed guard can try a later case.
LogicalResult StmtParser::preparePatternBindingValues(
    IREmitter &emitter, PatternEmitState &emissionState,
    ArrayRef<PatternBoundName> bindings, PatternBindingMode mode,
    SmallVectorImpl<CValue> &values) {
  if (mode == PatternBindingMode::Consume) {
    if (failed(
            emissionState.getConsumedBindingValues(emitter, bindings, values)))
      return failure();
  } else {
    values.clear();
    for (const PatternBoundName &binding : bindings)
      values.push_back(binding.value);
  }

  if (mode == PatternBindingMode::Borrow) {
    for (auto [binding, value] : llvm::zip(bindings, values)) {
      if (binding.bindingKind != PatternDeclKind::kVar || !value.getIfRValue())
        continue;
      DeclRefNode nameNode(binding.name);
      BValue borrowed =
          emitter.emitBValue({value, &nameNode}, EC_VarInitMatchBinding);
      if (!borrowed)
        return failure();
      value = borrowed;
    }
  }
  return success();
}

/// Prepare and install a pattern's bindings in the current declaration scope.
LogicalResult
StmtParser::materializePatternBindings(PatternEmitState &emissionState,
                                       ArrayRef<PatternBoundName> bindings,
                                       PatternBindingMode mode) {
  IREmitter emitter = getEmitter();
  SmallVector<CValue, 4> values;
  if (failed(preparePatternBindingValues(emitter, emissionState, bindings, mode,
                                         values)))
    return failure();
  for (auto [binding, value] : llvm::zip(bindings, values))
    if (failed(emitPatternBinding(emitter, binding, value)))
      return failure();
  return success();
}

LogicalResult StmtParser::emitPatternBinding(IREmitter &emitter,
                                             const PatternBoundName &binding,
                                             CValue value) {
  DeclRefNode nameNode(binding.name);
  ExprDest dest(EC_VarInitMatchBinding);
  PatternDecl decl{binding.bindingKind, /*isExplicit=*/false};
  if (binding.declaration) {
    ExprDest declDest(LValueInitializerType{value.getRValueType()},
                      EC_VarInitMatchBinding);
    declDest.setPatternDecl(decl);
    LValue bindingLV = emitter.emitExprLValue(&nameNode, declDest);
    if (!bindingLV)
      return failure();
    dest = ExprDest(bindingLV, EC_VarInitMatchBinding);
  } else {
    dest = ExprDest(&nameNode, EC_VarInitMatchBinding);
    dest.setPatternDecl(decl);
  }
  return success(
      static_cast<bool>(emitter.emitCResult(value, &nameNode, dest)));
}

/// Parse a suite, which is either a series of comma separated simple_stmt's on
/// one line, or an indented block of statements. curIndent is the containing
/// statement's indentation level.
///
/// suite     ::=  [stmt_list NEWLINE] | NEWLINE INDENT statement+ DEDENT
/// statement ::=  stmt_list NEWLINE | compound_stmt
/// stmt_list ::=  simple_stmt (";" simple_stmt)* [";"]
ParseResult StmtParser::parseSuite(ssize_t curIndent) {
  size_t openGuardDepth = openComptimeGuards.size();
  auto closeComptimeGuards = llvm::scope_exit([&] {
    while (openComptimeGuards.size() > openGuardDepth) {
      HLCF::ComptimeIfOp guard = openComptimeGuards.pop_back_val();
      if (!builder.getInsertionBlock()->mightHaveTerminator())
        HLCF::ComptimeYieldOp::create(builder, guard.getLoc());
      builder.setInsertionPointAfter(guard);
    }
  });

  // Ignore empty body at end of file: a `pass` is not required.
  if (getToken().is(Token::eof))
    return success();

  /// This function parses a stmt_list, and if simpleStmtOnly is false, it
  /// also allows a compound statement.
  auto parseStmtListOrCompound = [&](bool stmtListOnly,
                                     size_t stmtIndent) -> ParseResult {
    do {
      bool parsedCompound = false;
      if (parseStmt(/*onlySimpleStmt=*/stmtListOnly, parsedCompound,
                    stmtIndent))
        return failure();

      // If we parsed a compound statement, then we don't allow trailing
      // semicolons after it.
      if (parsedCompound)
        return success();

      // Otherwise, we parsed a simple statement, which means no more compound
      // statements are allowed.
      stmtListOnly = true;

      // Continue if we see a semicolon that isn't at the end of the line.
    } while (consumeIf(Token::semi) && !getToken().isStartOfLine());
    return success();
  };

  // If this suite is on the same line as the enclosing entity, just parse a
  // single stmt_list.
  if (!getToken().isStartOfLine())
    return parseStmtListOrCompound(
        /*stmtListOnly=*/true,
        /*stmtIndent=*/std::numeric_limits<size_t>::max());

  ssize_t indent = getToken().getIndentation().value();

  // If there is a newline, then parse a list of statements which can be either
  // a statement list or a compound_stmt.  Parse all the statements that are
  // more nested than this suite, and reject it if there are none.
  if (indent <= curIndent) {
    emitError(getTokenLocOrEndOfPreviousLineIfOnNewLine())
        << "body must not be empty; use 'pass' or check that the lines below "
           "are indented";
    return success();
  }

  // The first statement sets the expected indentation level for the whole body.
  auto bodyIndent = indent;
  SMLoc bodyIndentLoc = getToken().getLoc();
  while (getToken().isNot(Token::eof)) {
    if (!getToken().isStartOfLine())
      return emitTokenError("statements must start at the beginning of a line");

    indent = getToken().getIndentation().value();

    // If the indentation is less than we expect, then the suite is done.
    if (indent <= curIndent)
      break;

    // Diagnose cases where the indentation is too great.
    if (indent != bodyIndent) {
      emitError(getToken().getLoc()) << "statement indentation must match the "
                                        "rest of the block; adjust to align";
    } else {
      bodyIndentLoc = getToken().getLoc();
    }

    if (parseStmtListOrCompound(/*stmtListOnly=*/false, indent))
      return failure();
  }
  return success();
}

void StmtParser::pushChildScope(DebugInfo::DIBuilder::ScopeGuard &scopeGuard,
                                llvm::SaveAndRestore<ASTDecl *> &keepDecl) {
  // If we are generating debug info, push a local scope
  if (shared.diBuilder)
    pushLocalScope(scopeGuard);

  // Push a new local variable scope.
  SMLoc loc;
  (void)getLocation(loc);
  curDeclScope = &getDeclResolver().addFullyResolvedDecl(nullptr, StringAttr(),
                                                         loc, curDeclScope);
}

/// Shadow each type parameter that a `conforms_to(T, Trait)` component of
/// `assumptions` refines with its downcasted type value in `scope`.
static void shadowRefinedTypeParams(ArrayRef<ConstraintAttr> assumptions,
                                    ASTDecl &scope) {
  SmallVector<ParamDeclRefAttr, 2> paramRefs;
  for (ConstraintAttr assumption : assumptions) {
    LIT::forEachConformsToInProposition(
        assumption.getProposition(), [&](TypeConformsToTraitAttr conformsTo) {
          TypedAttr typeValue = getCanonicalAttr(conformsTo.getTypeValue());
          if (ParamDeclRefAttr paramRef = LIT::extractParamDeclRef(typeValue);
              paramRef && !llvm::is_contained(paramRefs, paramRef))
            paramRefs.push_back(paramRef);
        });
  }

  for (ParamDeclRefAttr paramRef : paramRefs) {
    auto name = StringAttr::get(
        scope.getContext(),
        demangleParameterName(paramRef.getName(), /*forUser=*/true));
    ArrayRef<ASTDecl *> found = scope.lookup(name);
    if (found.size() != 1)
      continue;
    auto *irDecl = dyn_cast<IRASTDecl>(found.front());
    if (!irDecl)
      continue;
    TypedAttr typeValue = irDecl->getIfIRValue().getIfPValue().get();
    // Ensure the decl is not an unrelated declaration that shares the same
    // name.
    if (LIT::extractParamDeclRef(typeValue) != paramRef)
      continue;
    TypedAttr refined = maybeRefineTypeValueWithAssumptions(typeValue, scope);
    if (refined == typeValue)
      continue;
    // Keep the parameter's own location so tooling still points at it.
    scope.getShared().getDeclResolver().addFullyResolvedDecl(
        PValue(refined), name, irDecl->getLoc(), &scope);
  }
}

/// Parse a "suite" body pushed under a local scope so any vardecls inside of
/// it are popped at the end.
ParseResult StmtParser::parseLocalScopeSuite(ssize_t curIndent) {
  DebugInfo::DIBuilder::ScopeGuard scopeGuard;
  llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
  // Push a new local variable scope for the subsequent suite.
  pushChildScope(scopeGuard, keepDecl);

  // Forward to the normal suite parse method.
  return parseSuite(curIndent);
}

/// Emit a warning when an expression is emitted at statement context, and it
/// returns an unused result.
static void diagnoseIgnoredResult(const ExprNode *expr, CValue value,
                                  SharedState &shared) {
  ASTType valueType = value.getRValueType();

  // Return true if the specified type can be implicitly ignored.
  // TODO(MOCO-32):
  //  Should have a better way to say that it is safe to
  //  implicitly ignore a value of a type (e.g. a type decorator)
  auto isImplicitlyIgnorableType = [&](ASTType type) -> bool {
    if (type.isNoneType() || sugarIsa<NeverType, TypeCheckErrorType>(type))
      return true;

    // Allow object/PythonObject to be ignored.  This should really be
    // implemented with a decorator on the type, not hard coded here.
    auto declRef = sugarDynCast<LIT::StructType>(type.mlirType);
    if (!declRef || !declRef.getParamValues().empty())
      return false;

    // object is implicitly returned by 'def's, PythonObject is pervasive in
    // interop.
    StringRef name = declRef.getName().getValue();
    return name == "object" || name == "PythonObject" || name == "NoneType";
  };

  if (isImplicitlyIgnorableType(valueType) ||
      // The `x = y` operation returns a borrowed version of its operand but its
      // result can be ignored.  "var x: T" patterns can also be ignored.
      expr->kind == ExprNode::kAssign || expr->kind == ExprNode::kTypePattern)
    return;

  // If this type is a function with no formal arguments and an ignorable type,
  // we emit a warning with a fix it hint suggesting that it get called.
  // TODO: This is incorrect for default arguments and varargs.
  if (auto sig = FnOrFnLiteralTypeGeneratorType::tryGet(valueType)) {
    // Get the result type without any error handling in the way.
    Type resultType = sig->getUserResultType();
    if ((sig->getNumArguments() ==
         ((size_t)sig->hasMemoryOnlyResult() + (size_t)sig->isThrows())) &&
        isImplicitlyIgnorableType(resultType)) {
      shared.emitWarning(expr->getLoc())
          << "function is not called; add '()' after name" << expr->getRange()
          << FixIt::insertAfterToken(expr->getRange().getEnd(), "()",
                                     shared.diags);
      return;
    }
  }

  // If the expression returned an unawaited value, then the expression should
  // be awaited. Check for an '__await__' function.
  // TODO: This should be handled with linear types.
  if (shared.typeHasMember(valueType, "__await__", expr->getLoc())) {
    shared.emitWarning(expr->getLoc())
        << valueType << " value is not awaited; use '__await' to get its result"
        << expr->getRange()
        << FixIt::insertBeforeToken(expr->getRangeStart(), "__await ");
    return;
  }

  // Otherwise emit a warning, and suggest assigning to _.
  auto startLoc = expr->getRange().getStart();
  shared.emitWarning(expr->getLoc())
      << valueType << " value is unused; assign to '_' to discard the result"
      << expr->getRange() << FixIt::insertBeforeToken(startLoc, "_ = ");
}

/// When `onlySimpleStmt` is true, this parses the simple_stmt production,
/// otherwise it parses the broader `statement` production that includes
/// compound statements.  This sets `parsedCompound` to true if
/// `onlySimpleStmt` was false and we parsed a compound stmt.
///
/// statement ::= compound_stmt | simple_stmt
///
/// compound_stmt ::= if_stmt
///                 | while_stmt
///                 | for_stmt
///                 | try_stmt
///                 | with_stmt
///                 | match_stmt [TODO]
///                 | funcdef
///                 | structdef
///                 | classdef [TODO]
///                 | async_with_stmt [TODO]
///                 | async_for_stmt [TODO]
///                 | async_funcdef [TODO]
///
/// simple_stmt ::= expression_stmt
///               | assert_stmt [TODO]
///               | alias_decl_stmt
///               | var_decl_stmt
///               | assignment_stmt
///               | augmented_assignment_stmt
///               | annotated_assignment_stmt [TODO]
///               | pass_stmt
///               | del_stmt [TODO]
///               | return_stmt
///               | disable_del_stmt
///               | yield_stmt [TODO]
///               | raise_stmt [TODO]
///               | break_stmt [TODO]
///               | comptime_stmt
///               | continue_stmt [TODO]
///               | import_stmt
///               | future_stmt [TODO]
///               | global_stmt [TODO]
///               | nonlocal_stmtParseResult [TODO]
///
// Forward declaration — defined below after parseFromImportStmt.
static FromImportDecorators parseFromImportDecorators(SharedState &shared,
                                                      LexerCursor startCursor,
                                                      size_t stmtIndent);

static constexpr StringLiteral kAddressSpaceDecorator = "__address_space";

/// Attach an `@__address_space` operand to the 'var' pattern of a statement
/// declaring a single name: `var x = e`, `var x: T = e` or `var x: T`.
/// Diagnoses any other statement shape.
static void attachVarAddressSpace(SharedState &shared, ExprNode *stmt,
                                  ExprNode *addressSpace) {
  ExprNode *pattern = stmt;
  if (auto *assign = dyn_cast<BinOpNode>(pattern);
      assign && assign->kind == ExprNode::kAssign)
    pattern = assign->lhs;
  // A statement-level `var x: T` parses as `(var x): T`.
  if (auto *typed = dyn_cast<BinOpNode>(pattern);
      typed && typed->kind == ExprNode::kTypePattern)
    pattern = typed->lhs;

  auto *varPattern = dyn_cast<UnaryOpNode>(pattern);
  if (varPattern && varPattern->kind == ExprNode::kVarPat &&
      isa<DeclRefNode>(varPattern->subExpr)) {
    varPattern->addressSpace = addressSpace;
    return;
  }

  shared.emitError(stmt->getLoc(),
                   "@__address_space only applies to a 'var' that declares a "
                   "single name")
      << stmt->getRange();
}

/// Re-lex the decorators before a 'var' statement in a function body
static void parseVarStmtDecorators(SharedState &shared, LexerCursor startCursor,
                                   size_t stmtIndent, ExprNode *stmt,
                                   function_ref<void()> rejectUnsupported) {
  Lexer decorLexer(shared.diags, startCursor);
  ParserBase decorParser(shared, decorLexer);
  auto decorators = decorParser.parseDecorators((ssize_t)stmtIndent);
  ExprNode *addressSpace = nullptr;
  bool allSupported = true;
  // Walk in source order so a duplicate is reported where it is written.
  for (auto [expr, cursor] : llvm::reverse(decorators)) {
    auto *call = dyn_cast<CallNode>(expr);
    auto *declRef = dyn_cast<DeclRefNode>(call ? call->callee : expr);
    if (!declRef || declRef->spelling != kAddressSpaceDecorator) {
      allSupported = false;
      continue;
    }
    if (!call || call->operands.size() != 1 ||
        !call->operands.front().isPositional()) {
      shared.emitError(expr->getLoc(),
                       "@__address_space takes a single positional "
                       "'AddressSpace' argument")
          << expr->getRange();
      continue;
    }
    if (addressSpace) {
      shared.emitError(expr->getLoc(), "@__address_space is specified more "
                                       "than once; remove the duplicate")
          << expr->getRange();
      continue;
    }
    addressSpace = call->operands.front().expr;
  }
  if (!allSupported)
    rejectUnsupported();
  if (addressSpace)
    attachVarAddressSpace(shared, stmt, addressSpace);
}

ParseResult StmtParser::parseStmt(bool onlySimpleStmt, bool &parsedCompound,
                                  size_t stmtIndent) {
  // Generate pretty stack traces if a crash happens in this scope.
  CrashReporter crashReporter(getToken().getLoc(), "parsing statement", shared);

  // This is the cursor for the start of the declaration, that will be used in
  // the signature resolution phase.
  LexerCursor startCursor = getLexer().getCursor();

  // This lambda is used to generate an error when a compound statement is used
  // in a scenario that expects simple statements.
  auto rejectSimpleStmt = [&]() {
    parsedCompound = true; // Tell the caller that we parsed a compound stmt.
    if (!onlySimpleStmt)
      return;
    emitTokenError() << "'" << getToken().getSpelling()
                     << "' statement must be on its own line";
  };

  // Check if we're in a non-function scope (type body or module scope) where
  // control flow statements are not allowed. Emits an error and recovers.
  auto rejectInNonFunctionScope = [&]() -> bool {
    if (!isInTypeBody() && !isInModuleScope())
      return false;
    emitControlFlowNotInFunctionError(getToken().getLoc(),
                                      getToken().getSpelling());
    // Consume the keyword token first so skipUntilIndentation makes progress.
    consumeToken();
    skipUntilIndentation(stmtIndent);
    return true;
  };

  // Skip over any decorators that are present.  These will be reparsed during
  // signature resolution phase of a declaration.
  bool mayHaveImplicitDecorator = false;
  while (consumeIf(Token::at)) {
    // Leave unfamiliar decorator syntax for signature resolution. Only rule
    // out `@implicit` when the decorator starts with a different name.
    mayHaveImplicitDecorator |= !getToken().isIdentifier() ||
                                getTokenSpelling().trim('`') == "implicit";
    auto stopOnStatement = [&]() -> bool {
      return isStatementThatMightHaveDecorators(getToken().getKind());
    };

    skipUntilIndentation(stmtIndent, /*stopOnSemicolon=*/false,
                         stopOnStatement);

    // If the next token isn't indented, but is the start of a statement, then
    // these decorators are incorrectly on the same line as the statement.
    // Reject with a specific error message and ignore the whole thing.
    if (!getToken().isStartOfLine() && stopOnStatement()) {
      emitError(startCursor.getToken().getLoc())
          << "decorators must be on their own line; add a newline after the "
             "decorator";
      // Skip the body of the statement entirely.
      skipUntilIndentation(stmtIndent);
      return success();
    }

    // If the next token is for a less indented declaration, then this is a
    // floating decorator not necessarily attached to it.  Ignore the
    // decorators and let the outer level of the parser keep finding stuff.
    // This leads to better error recovery.
    if (getToken().isStartOfLine() &&
        getToken().getIndentation().value() < stmtIndent) {
      emitError(startCursor.getToken().getLoc())
          << "decorator must be followed by a definition on the next line; "
             "remove any blank lines between them";
      return success();
    }
  }

  // This emits an error message if we parsed a decorator, because this
  // statement doesn't support them.
  bool hadDecorators = (startCursor != getLexer().getCursor());
  auto rejectDecorator = [&, stmtTok = getToken()](bool inFunctionBody = false,
                                                   bool printToken = true) {
    if (!hadDecorators)
      return;
    auto diag = emitError(stmtTok.getLoc());
    if (printToken)
      diag << "'" << stmtTok.getSpelling() << "' ";
    diag << "statement " << (inFunctionBody ? "in function body " : "")
         << "does not support decorators; remove the decorator";
  };

  // The stmtAllocator is an area of memory that statements can use for scratch
  // allocations, e.g. the temporary expression parse trees they need.  We
  // deallocate this memory when we're done parsing the statement using RAII.
  auto statementCheckpoint = shared.stmtAllocator.checkpoint();

  switch (getToken().getKind()) {
    //===------------------------------------------------------------------===//
    // Compound statements.
    //===------------------------------------------------------------------===//
  case Token::kw_if:
    rejectDecorator();  // Decorators not allowed.
    rejectSimpleStmt(); // Not a simple_stmt.
    if (rejectInNonFunctionScope())
      return success();
    return parseIfStmt(startCursor, stmtIndent);
  case Token::kw_for:
    rejectDecorator();  // Decorators not allowed.
    rejectSimpleStmt(); // Not a simple_stmt.
    if (rejectInNonFunctionScope())
      return success();
    return parseForStmt(startCursor, stmtIndent);
  case Token::kw_while:
    rejectDecorator();  // Decorators not allowed.
    rejectSimpleStmt(); // Not a simple_stmt.
    if (rejectInNonFunctionScope())
      return success();
    return parseWhileStmt(stmtIndent);
  case Token::kw_match:
  case Token::kw___match:
    rejectDecorator();  // Decorators not allowed.
    rejectSimpleStmt(); // Not a simple_stmt.
    if (rejectInNonFunctionScope())
      return success();
    return parseMatchStmt(stmtIndent, /*isComptime=*/false);
  case Token::kw_guard:
    rejectDecorator();  // Decorators not allowed.
    rejectSimpleStmt(); // Not a simple_stmt.
    if (rejectInNonFunctionScope())
      return success();
    return parseGuardStmt(stmtIndent);
  case Token::kw_try:
    rejectDecorator(); // Decorators not allowed.
    rejectSimpleStmt();
    if (rejectInNonFunctionScope())
      return success();
    return parseTryStmt(stmtIndent);
  case Token::kw_with:
    rejectDecorator(); // Decorators not allowed.
    rejectSimpleStmt();
    if (rejectInNonFunctionScope())
      return success();
    return parseWithStmt(stmtIndent);
  case Token::kw___async:
  case Token::kw_def:
  case Token::kw_fn:
    rejectSimpleStmt(); // Not a simple_stmt.
    return parseDefFnStmt(startCursor, stmtIndent, mayHaveImplicitDecorator);
  case Token::kw_struct:
  case Token::kw_enum:
  case Token::kw___enum:
  case Token::kw_union:
  case Token::kw___union:
    rejectSimpleStmt(); // Not a simple_stmt.
    return parseStructStmt(startCursor, stmtIndent);
  case Token::kw_trait:
    rejectSimpleStmt(); // Not a simple_stmt.
    return parseTraitStmt(startCursor, stmtIndent);
  case Token::kw___extension:
    rejectSimpleStmt(); // Not a simple_stmt.
    return parseExtensionStmt(startCursor, stmtIndent);
  case Token::kw_class:
    rejectSimpleStmt(); // Not a simple_stmt.
    return parseClassStmt(startCursor, stmtIndent);
    //===------------------------------------------------------------------===//
    // Simple statements.
    //===------------------------------------------------------------------===//
  case Token::kw_from: {
    FromImportDecorators decorators =
        hadDecorators
            ? parseFromImportDecorators(shared, startCursor, stmtIndent)
            : FromImportDecorators{};
    return parseFromImportStmt(decorators);
  }
  case Token::kw_import:
    rejectDecorator(); // Decorators not allowed.
    return parseImportStmt();
  case Token::kw_case:
    if (auto *structDecl = dyn_cast<StructASTDecl>(&getParentDecl());
        !structDecl || !structDecl->getOp().isEnumOrUnion())
      break;
    rejectDecorator(); // Decorators not allowed.
    return parseEnumCaseStmt(stmtIndent);
  case Token::kw_pass:
  case Token::dot_dot_dot:
    // pass_stmt ::= "pass"
    consumeToken();
    return success();
  case Token::kw_var:
    // In function bodies, we parse 'var' as expressions, part of the pattern
    // grammar.  TODO: extend this to other contexts.
    if (isa<DefASTDecl>(getParentDecl()))
      break;
    return parseVarStmt(startCursor, stmtIndent);
  case Token::kw_comptime:
    return parseComptimeCompoundStmt(startCursor, stmtIndent, hadDecorators);
  case Token::kw___mlir_region:
    rejectDecorator();
    rejectSimpleStmt();
    return parseMLIRRegionStmt(startCursor, stmtIndent);
  case Token::kw_return:
    rejectDecorator(); // Decorators not allowed.
    return parseReturnStmt(stmtIndent);
  case Token::kw_raise:
    rejectDecorator(); // Decorators not allowed.
    return parseRaiseStmt(stmtIndent);
  case Token::kw_assert:
    rejectDecorator(); // Decorators not allowed.
    return parseAssertStmt(stmtIndent);
  case Token::kw_continue:
    rejectDecorator(); // Decorators not allowed.
    return parseBreakOrContinueStmt(Token::kw_continue, "continue",
                                    LIT::ContinueOp::getOperationName());
  case Token::kw_break:
    rejectDecorator(); // Decorators not allowed.
    return parseBreakOrContinueStmt(Token::kw_break, "break",
                                    LIT::BreakOp::getOperationName());
  default:
    break;
  }

  // Parse a single expression, an assignment stmt, or augmented assignment
  // statement.
  ExprNode *expr = nullptr;
  bool isVarStatement = getToken().is(Token::kw_var);
  if (parseSimpleStmtExprs(expr, stmtIndent))
    return failure();
  if (isVarStatement && hadDecorators) {
    parseVarStmtDecorators(shared, startCursor, stmtIndent, expr,
                           [&] { rejectDecorator(/*inFunctionBody=*/true); });
  } else {
    rejectDecorator(/*inFunctionBody=*/false, /*printToken=*/false);
  }

  // We cannot emit general statements unless we're in a function body.
  auto *otherParent = dyn_cast<OtherOpASTDecl>(&getParentDecl());
  if (!isa<DefASTDecl>(getParentDecl()) &&
      !(otherParent && otherParent->isUnboundRegion())) {
    // TODO: Top level expressions will be supported in the future.
    if (isa<FileModuleASTDecl>(parentDecl)) {
      emitError(startCursor.getToken().getLoc())
          << "expressions must not appear at file scope; move this into a "
             "function body";
    } else if (isa<StructASTDecl>(parentDecl)) {
      emitError(startCursor.getToken().getLoc())
          << "bare expressions must not appear within structs; use 'var' for a "
             "field or move this into a method body";
    } else if (isa<TraitASTDecl>(parentDecl)) {
      emitError(startCursor.getToken().getLoc())
          << "bare expressions must not appear within traits; use 'comptime' "
             "for an associated type or move this into a method body";
    } else if (isa<ExtensionASTDecl>(parentDecl)) {
      emitError(startCursor.getToken().getLoc())
          << "bare expressions must not appear within extensions; move this "
             "into a method body";
    } else {
      // fallback: unknown parent declaration type
      emitError(expr->getLoc(),
                "bare expression must not appear here; move this into a "
                "function body")
          << expr->getRange();
    }
    return success();
  }

  // Emit the expression and ignore the results.  If it is an assignment
  // statement, it will return None.  Other expressions can return whatever they
  // will naturally return.
  auto emitter = getEmitter();
  // Result is ignored, so we don't care where it goes.
  CValue result = emitter.emitExprCValue(expr, EC_TopLevelStmt);
  if (!result)
    return success();

  // Emit a warning if the result is a value we should warn when unused.
  diagnoseIgnoredResult(expr, result, shared);
  return success();
}

//===----------------------------------------------------------------------===//
// Simple statements.
//===----------------------------------------------------------------------===//

/// Handles statements starting with the 'comptime' keyword.
///
/// 'comptime' can introduce either:
///   1. Compound statements like 'comptime assert expr [, msg]'
///   2. Variable declarations like 'comptime x = 4'
///
/// This function consumes 'comptime', checks what follows, and dispatches
/// accordingly. It is extensible for future 'comptime <keyword>' statements.
///
/// The hadDecorators parameter indicates whether decorators were parsed before
/// the 'comptime' keyword (used for decorator rejection since we can't use the
/// standard rejectDecorator lambda after consuming tokens).
ParseResult StmtParser::parseComptimeCompoundStmt(LexerCursor startCursor,
                                                  size_t curIndent,
                                                  bool hadDecorators) {
  SMLoc kwLoc = consumeToken(Token::kw_comptime).getLoc();

  auto rejectDecorator = [&](bool inFunctionBody = false,
                             bool isCompoundStmt = true) {
    if (!hadDecorators)
      return;

    auto diag = emitTokenError();
    diag << "'comptime";
    if (isCompoundStmt)
      diag << " " << getToken().getSpelling();
    diag << "' statement " << (inFunctionBody ? "in function body " : "")
         << "does not support decorators; remove the decorator";
  };

  // Check if we're in a non-function scope (type body or module scope) where
  // comptime control flow statements are not allowed. Emits an error and
  // recovers.
  auto rejectInNonFunctionScope = [&](StringRef stmtKind) -> bool {
    if (!isInTypeBody() && !isInModuleScope())
      return false;
    std::string stmtName = ("comptime " + stmtKind).str();
    emitControlFlowNotInFunctionError(kwLoc, stmtName);
    // Consume the keyword token first so skipUntilIndentation makes progress.
    consumeToken();
    skipUntilIndentation(curIndent);
    return true;
  };

  // Dispatch based on the current keyword (after 'comptime').
  switch (getToken().getKind()) {
  case Token::kw_assert:
    rejectDecorator();
    consumeToken(Token::kw_assert);
    return parseComptimeAssertStmtBody(startCursor, curIndent, kwLoc);
  case Token::kw_if:
    rejectDecorator();
    if (rejectInNonFunctionScope("if"))
      return success();
    return parseComptimeIfStmt(startCursor, curIndent);
  case Token::kw_for:
    rejectDecorator();
    if (rejectInNonFunctionScope("for"))
      return success();
    return parseComptimeForStmt(startCursor, curIndent);
  case Token::kw_match:
  case Token::kw___match:
    rejectDecorator();
    if (rejectInNonFunctionScope("match"))
      return success();
    return parseMatchStmt(curIndent, /*isComptime=*/true);
  case Token::kw_guard:
    rejectDecorator();
    if (rejectInNonFunctionScope("guard"))
      return success();
    return parseGuardStmt(curIndent, /*isComptime=*/true);
  default:
    break;
  }

  // Reject statement and declaration keywords with a clear
  // "cannot be used with" error.
  // Other keywords like 'True' or 'or' pass through to the alias parser
  // which reports "identifier expected" (likely typos, not semantic errors).
  if (getToken().isStatementKeyword() || getToken().isDeclKeyword()) {
    return emitTokenError() << "'comptime' cannot be used with '"
                            << getToken().getSpelling() << "'",
           failure();
  }

  // This is a comptime variable declaration (e.g., 'comptime x = 4').
  // Decorators on aliases are not allowed inside function bodies.
  if (isa<DefASTDecl>(getParentDecl()))
    rejectDecorator(/*inFunctionBody=*/true, /*isCompoundStmt=*/false);
  return parseAliasDeclStmtBody(startCursor, curIndent, kwLoc);
}

/// if_stmt ::=  "if" assignment_expression ":" suite
///             ("elif" assignment_expression ":" suite)*
///             ["else" ":" suite]
ParseResult StmtParser::parseIfStmt(LexerCursor startCursor, size_t curIndent) {
  Location ifLoc = translateLocation(getToken().getLoc());
  if (parseToken(Token::kw_if, "expected 'if' token after decorators"))
    return failure();
  return parseIf(ifLoc, startCursor, curIndent, /*isComptime=*/false);
}

/// Parses 'comptime if <condition>:' after 'comptime' has been consumed.
/// Delegates to parseIf for the actual IR generation.
ParseResult StmtParser::parseComptimeIfStmt(LexerCursor startCursor,
                                            size_t curIndent) {
  Location ifLoc = translateLocation(getToken().getLoc());
  consumeToken(Token::kw_if);
  return parseIf(ifLoc, startCursor, curIndent, /*isComptime=*/true);
}

/// Helper to parse 'for <target> in <seq>:' syntax, used by both regular
/// and comptime for statements. Returns the parsed target and sequence exprs.
ParseResult StmtParser::parseForTargetAndSequence(size_t curIndent,
                                                  SMLoc &forLoc,
                                                  ExprNode *&targetExpr,
                                                  ExprNode *&seqExpr) {
  forLoc = consumeToken(Token::kw_for).getLoc();

  // parse [target_list] in [starred_list]
  // for now, we expect target_list to be an identifier
  // the [starred_list] needs to be a sequence with a __iter__ method.
  if (parseTargetListExpr(targetExpr, curIndent) ||
      parseToken(Token::kw_in, "expected 'in' after target identifier"))
    return failure();

  if (parseExpression(seqExpr) ||
      parseToken(Token::colon, "expected ':' after expression"))
    return failure();

  return success();
}

/// Parses 'comptime for <target> in <seq>:' after 'comptime' has been consumed.
/// Delegates to parseComptimeFor for the actual IR generation.
ParseResult StmtParser::parseComptimeForStmt(LexerCursor startCursor,
                                             size_t curIndent) {
  SMLoc forLoc;
  ExprNode *targetExpr = nullptr;
  ExprNode *seqExpr = nullptr;
  if (parseForTargetAndSequence(curIndent, forLoc, targetExpr, seqExpr))
    return failure();

  llvm::SaveAndRestore builderSaver(builder);
  return parseComptimeFor(curIndent, forLoc, targetExpr, seqExpr);
}

/// Parses a comptime assert statement after the keywords have been consumed.
///
/// Grammar:
///   comptime_assert_stmt ::= "comptime" "assert" expression ["," message]
///                          | "__comptime_assert" expression ["," message]
///
/// The caller must consume the keyword(s) before calling this function:
///   - For 'comptime assert': both 'comptime' and 'assert' are consumed
///   - For '__comptime_assert': the single keyword is consumed
///
/// kwLoc is the location of the first keyword, used for error reporting.
ParseResult StmtParser::parseComptimeAssertStmtBody(LexerCursor startCursor,
                                                    size_t curIndent,
                                                    SMLoc kwLoc) {
  ExprNode *expr = nullptr;
  if (parseExpression(expr, curIndent))
    return failure();

  ExprNode *messageExpr = nullptr;
  if (consumeIf(Token::comma))
    if (parseExpression(messageExpr, curIndent))
      return failure();

  // Ok, now that we parsed all the tokens for this statement, do semantic
  // analysis. First ensure we're in a function. This may be relaxed later.
  if (!isa<DefASTDecl>(getParentDecl())) {
    emitError(kwLoc, "'comptime assert' must be inside a function; move this "
                     "into a function body");
    return success();
  }

  IREmitter emitter = getParamEmitter(EC_ComptimeAssert);
  RValue prop = emitter.emitExprScalarBool(expr, EC_ComptimeAssert);
  if (!prop)
    return failure();
  PValue propVal = prop.getIfPValue();
  if (!propVal) {
    emitter.emitErrorForDynamicValueInParameter(expr->getLoc());
    return failure();
  }

  TypedAttr message;
  if (messageExpr) {
    IREmitter paramEmitter = emitter.getParamEmitter(EC_ComptimeAssert);
    CValue messageVal =
        paramEmitter.emitExprCValue(messageExpr, EC_ComptimeAssert);
    message = paramEmitter.emitStringExprAsDataToStr(messageVal, messageExpr,
                                                     kwLoc, EC_ComptimeAssert);
    if (!message)
      return failure();
  } else {
    message = StringAttr::get({}, KGEN::StringType::get(builder.getContext()));
  }

  // If the condition is always True, the assertion is redundant and adds no
  // useful constraint, so skip emitting IR entirely.
  if (auto simdAttr = sugarDynCast<SIMDAttr>(propVal.get());
      simdAttr && simdAttr.getAsBool())
    return success();

  Location loc = translateLocation(kwLoc);
  auto assertOp =
      KGEN::ParamAssertOp::create(builder, loc, propVal.get(), message);

  // All subsequent statements implicitly belong to a new, nested parameter
  // scope. This scope completely takes over as the new `curDeclScope` and the
  // old scope is not restored.
  curDeclScope = &getDeclResolver().addFullyResolvedDecl(assertOp, StringAttr(),
                                                         kwLoc, curDeclScope);
  // Inject this assumption into the newly created context.
  // Convert `x and y` to `x & y` so we get better canonicalization.
  TypedAttr deShortCircuitCond = LIT::deShortCircuitCond(propVal.get());
  // This constraint is an assumption (a premise the scope now knows to hold),
  // not a checked constraint, so it carries no failure message: an assumption
  // is never the subject of a violation diagnostic. The assert's own message
  // lives on the `ParamAssertOp` above and surfaces if the assert fails.
  ConstraintAttr assumption =
      ConstraintAttr::get(deShortCircuitCond, loc, /*message=*/StringAttr());
  curDeclScope->insertKnownAssumptions(assumption);
  shadowRefinedTypeParams(assumption, *curDeclScope);
  return success();
}

/// return_stmt ::= "return" [expression_list]
ParseResult StmtParser::parseReturnStmt(size_t returnIndent) {
  auto loc = consumeToken(Token::kw_return).getLoc();

  // If there is an expression list present, parse it.
  ExprNode *operandExpr = nullptr;
  if (isTokenInCurrentStatement(returnIndent)) {
    if (parseExpressionList(operandExpr, returnIndent))
      return failure();
  }

  // Ok, now that we parsed all the tokens for this statement, do semantic
  // analysis.  First ensure we're in a function.
  auto *defDecl = dyn_cast<DefASTDecl>(&getParentDecl());
  if (!defDecl) {
    emitError(
        loc,
        "'return' must be inside a function; move this into a function body");
    return success();
  }

  auto emitter = getEmitter();
  auto func = defDecl->getOp();
  FnTypeGeneratorType declSig = func.getFuncTypeGenerator();

  // Next check the forms: We may or may not have a result expression.  If the
  // result expression is missing and we have a named result slot, just emit a
  // normal return with no value, assuming it has already been assigned.
  if (!operandExpr && func.getNamedResultAttr()) {
    emitter.emitNormalReturn(translateLocation(loc), /*resultVal*/ {},
                             /*emitEndFunc=*/false);
    return success();
  }

  // Otherwise, we treat a missing result as "None", which can implicitly
  // convert to whatever the expected type is.  This also keeps the logic below
  // unified.
  SimpleLiteralNode noneExpr(ExprNode::kNoneLiteral, loc);
  if (!operandExpr)
    operandExpr = &noneExpr;

  // Materialize the expression values into IR.
  AnyValue resultValue;

  // Figure out where to emit the value. If the result is memory-only, return
  // into the result slot, otherwise just ensure the right SRValue type.
  ASTType userResultType = func.getUserResultType();
  ExprDest resultDest(userResultType, EC_ReturnValue);

  if (declSig.hasMemoryOnlyResult())
    resultDest = ExprDest(MLValue(func.getArguments().back()), EC_ReturnValue);

  if (!declSig.isRefResult()) {
    // Convert the returned value to the returned type of the function.
    resultValue = emitter.emitExpr(operandExpr, resultDest);
    if (!resultValue) {
      resultDest.resetForError(emitter);
      return {};
    }
  } else {
    // When returning a reference, emit it as an MValue then coerce.
    auto resultCValue = emitter.emitExprCValue(
        operandExpr, EC_ReturnValue, userResultType.getReferenceElementType());
    if (!resultCValue) {
      resultDest.resetForError(emitter);
      return {};
    }

    Value refValue =
        emitter.emitRefValue({resultCValue, operandExpr}, EC_ReturnValue);
    if (!refValue) {
      resultDest.resetForError(emitter);
      return {};
    }
    RefType argType = sugarCast<RefType>(refValue.getType());

    // We already checked the element type, check the origin and address
    // space.
    // TODO: Move this to general implicit conversion diagnostics.
    if (!userResultType.isEqualCanon(argType)) {
      if (!emitter
               .canZeroCostConvert(argType, userResultType,
                                   emitter.shared.noAssumptions)
               .isTrue()) {
        auto expectedRefType = sugarCast<RefType>(userResultType);
        auto diag = emitter.emitError(operandExpr->getLoc())
                    << "cannot return reference with incompatible ";
        if (argType.getOrigin() != expectedRefType.getOrigin()) {
          // See if the origins agree with mutability stripped.  If not,
          // complain about the base to avoid the mutcast in the diagnostic.
          auto argO = OriginMutCastAttr::strip(argType.getOrigin());
          auto expO = OriginMutCastAttr::strip(expectedRefType.getOrigin());
          if (argO != expO) {
            diag << "origin: '" << ASTType::getOriginAsString(argO, &shared)
                 << "' vs '" << ASTType::getOriginAsString(expO, &shared)
                 << "'";
          } else {
            diag << "origin mutability: " << argType.isMutable() << " vs "
                 << expectedRefType.isMutable();
          }
        } else {
          assert(argType.getAddressSpace() !=
                     expectedRefType.getAddressSpace() &&
                 "Only origin and address space can disagree given the "
                 "element types agree");
          diag << "address space: " << argType.getAddressSpace() << " vs "
               << expectedRefType.getAddressSpace();
        }
        resultDest.resetForError(emitter);
        return {};
      }
    }

    // We're returning the reference itself, so switch to SRValue and emit to
    // the ExprDest. This does implicit conversions to the expected type (e.g.
    // to a more general origin).
    resultValue =
        emitter.emitRValue({SRValue(refValue), operandExpr}, resultDest);
    if (!resultValue) {
      resultDest.resetForError(emitter);
      return success();
    }
  }

  // Check for a common error of explicitly returning the name from a named
  // result function.  This will turn into an exclusivity error downstream
  // (reading and writing to the same result slot), so we want to reject it in
  // the parser for better QoI.  Otherwise we get "use of uninit value".
  //
  // We do this syntactically because we have to emit the input expression
  // directly into the result slot (e.g. we could be calling a function that
  // returns a non-copyable type) and doing so with this pattern will create a
  // copy+move into and out of a temporary.
  if (auto resultName = func.getNamedResultAttr()) {
    if (auto dre = dyn_cast<DeclRefNode>(operandExpr->getWithoutParens()))
      if (dre->spelling == resultName.strref()) {
        auto diag = emitter.emitError(loc);
        diag << "'out' argument cannot be returned by name; remove the return "
                "statement entirely or change it to just 'return'";
        diag.attachNote(operandExpr->getLoc())
            << "remove the expression if the return slot is already "
               "initialized"
            << FixIt::remove(operandExpr->getRange());
        return success();
      }
  }

  // If the result is supposed to be an SRValue, ensure we promote to a
  // register we can return.
  Value resultVal;
  if (!declSig.hasMemoryOnlyResult()) {
    resultVal = emitter.emitSRValue({resultValue, operandExpr}, EC_ReturnValue,
                                    func.getMLIRResultType());
    if (!resultVal)
      return {};
  }

  // Finally emit the normal result value, handling things like throwing results
  // and None logic.
  emitter.emitNormalReturn(translateLocation(loc), resultVal,
                           /*emitEndFunc=*/false);
  return success();
}

/// Inject a call to a special method that the debugger stops at when
/// supporting exception/error breakpoints.
static LogicalResult injectDebuggerRaiseHookCall(SharedState &shared,
                                                 IREmitter &emitter,
                                                 ASTDecl &declContext,
                                                 llvm::SMLoc loc,
                                                 const ExprNode *node) {
  ArrayRef<ASTDecl *> raiseHookFns =
      shared.getBuiltinFunction(declContext, {"std", "builtin", "error"},
                                "__mojo_debugger_raise_hook", loc);
  if (raiseHookFns.empty())
    return failure();

  ParamBindings bindings(declContext, node);
  OverloadSet call("__mojo_debugger_raise_hook", raiseHookFns,
                   std::move(bindings), CallSyntax::kDirectCall);
  call.emitCall(CallOperands{CallSyntax::kDirectCall, node, EC_RaiseValue, {}},
                emitter);

  // Emit a LineTableLocOp after the call to ensure the instruction after the
  // call has the correct debug location. This is needed for ARM where StepOut()
  // lands on the return address (the instruction after the call), and without
  // this the debugger would report the wrong line number for inlined functions.
  if (emitter.builder && shared.diBuilder) {
    Location scopedLoc =
        shared.diBuilder->createScopedLoc(shared.diags.translateLocation(loc));
    DebugInfo::LineTableLocOp::create(*emitter.builder, scopedLoc);
  }

  return success();
}

ParseResult StmtParser::parseRaiseStmt(size_t raiseIndent) {
  llvm::SMRange loc = consumeToken(Token::kw_raise).getLocRange();

  ExprNode *errorExpr = nullptr;
  // If there is an error expression, parse it.
  if (isTokenInCurrentStatement(raiseIndent) &&
      parseExpression(errorExpr, raiseIndent))
    return failure();

  // TODO: Support "from" exception chaining.

  // Ok, we are syntactically sound.  Check to see if we're in a try block, and
  // (if so) whether we are in the 'except' portion to allow "raise;" to
  // re-raise the current exception.  Python's notion of a current exception is
  // fully dynamic, but Mojo only supports 'raise' with no expression in
  // the 'except' block of a 'try'.
  //
  //    # This is valid Python but not Mojo.
  //    def foo(): raise   # Rethrow any currently-being-handled exception
  //    try:
  //      print(1/0)
  //    except Exception as exc:
  //      print("hello")
  //      foo()   # rethrows the caught exception
  //

  // Find the nearest error slot if the parser is in a context that can raise.
  auto emitter = getEmitter();
  auto *raiseContext = emitter.getRaiseContext();
  if (!raiseContext) {
    emitError(loc.Start, "'raise' requires a surrounding 'try' block or the "
                         "enclosing function to declare 'raises'")
        << loc;
    return success();
  }

  MLValue errSlot = raiseContext->getOrCreateErrorSlot(
      emitter, UnresolvedType::get(getContext()), translateLocation(loc.Start));

  ExprDest dest(errSlot, EC_RaiseValue);
  // If the contextual caught type is unresolved, then we're the first raise
  // in a try block.  Resolve the error type to whatever type we are raising.
  bool inferringErrorType = isa<UnresolvedType>(errSlot.getRValueType());
  if (inferringErrorType) {
    auto errorVar = cast<VarDeclOp>(errSlot.getDefiningOp());
    dest = ExprDest(errorVar, EC_RaiseValue);
  }

  SyntheticNode synthNode(loc.Start);
  const ExprNode *sourceExpr = errorExpr ? errorExpr : &synthNode;
  if (errorExpr) {
    // If we had an error, emit it.
    emitter.emitExpr(errorExpr, dest);
  } else {
    // A bare raise uses the error caught by the enclosing except clause. This
    // isn't correct Python semantics; see the caveat above.
    if (!caughtErrorVarDecl) {
      emitError(loc.Start, "a bare 'raise' can only re-raise an error in an "
                           "'except' block; raise an explicit error value "
                           "instead")
          << loc;
      dest.resetForError(emitter);
      return success();
    }

    // Re-raise the contextual exception.
    emitter.emitResult(MRValue(caughtErrorVarDecl), &synthNode, dest);
  }

  errSlot = raiseContext->coalesceErrorSlot(emitter, errSlot, sourceExpr);

  // If we are in a debug build, we inject a call to a stop hook for the
  // debugger right before a RaiseOp.
  if (shared.options.debugLevel !=
      CompilationOptions::DebugInfoLevel::kNoDebug) {
    if (failed(injectDebuggerRaiseHookCall(shared, emitter, getParentDecl(),
                                           loc.Start, sourceExpr)))
      return failure();
  }

  auto raiseOp = LIT::RaiseOp::create(builder, translateLocation(loc.Start));
  raiseContext->recordRaiseSite(errSlot, raiseOp, /*sourceOperation=*/nullptr,
                                loc.Start);
  return success();
}

/// assert_stmt ::= "assert" expression ["," expression]
///
/// Desugars into a call to debug_assert(cond, msg).
ParseResult StmtParser::parseAssertStmt(size_t assertIndent) {
  SMLoc kwLoc = consumeToken(Token::kw_assert).getLoc();

  // Must be inside a function body.
  if (!isa<DefASTDecl>(getParentDecl())) {
    emitError(
        kwLoc,
        "'assert' must be inside a function; move this into a function body");
    return success();
  }

  // Parse the condition expression.
  ExprNode *condExpr = nullptr;
  if (parseExpression(condExpr, assertIndent))
    return failure();

  // Parse optional message expression.
  ExprNode *messageExpr = nullptr;
  if (consumeIf(Token::comma))
    if (parseExpression(messageExpr, assertIndent))
      return failure();

  // Look up the debug_assert function from the standard library.
  ArrayRef<ASTDecl *> debugAssertFns = shared.getBuiltinFunction(
      getDeclScope(), {"std", "builtin", "debug_assert"}, "debug_assert",
      kwLoc);
  if (debugAssertFns.empty())
    return success(); // Error already emitted.

  // Emit the condition expression as an AnyValue.
  auto emitter = getEmitter();
  AnyValue condVal = emitter.emitExpr(condExpr, EC_TopLevelStmt);
  if (!condVal)
    return success();

  // Build the call operands: debug_assert(cond[, msg]).
  CallOperands operands(CallSyntax::kDirectCall, condExpr, EC_TopLevelStmt);
  operands.add({condVal, condExpr});
  if (messageExpr) {
    AnyValue msgVal = emitter.emitExpr(messageExpr, EC_TopLevelStmt);
    if (!msgVal)
      return success();
    operands.add({msgVal, messageExpr});
  }

  // Create the overload set and emit the call.
  ParamBindings bindings(getDeclScope(), condExpr);
  OverloadSet call("debug_assert", debugAssertFns, std::move(bindings),
                   CallSyntax::kDirectCall);
  call.emitCall(std::move(operands), emitter);
  return success();
}

/// break_stmt ::= "break"
/// continue_stmt ::= "continue"
ParseResult StmtParser::parseBreakOrContinueStmt(Token::Kind kind,
                                                 StringRef name,
                                                 StringRef opName) {
  llvm::SMLoc loc = consumeToken(kind).getLoc();

  // We diagnose break/continue that are not in a loop in LowerSemanticCF.

  // Split the block at the insertion point. Any subsequent statements are dead
  // code. Let region DCE handle it.
  OperationState state(translateLocation(loc), opName);
  builder.create(state);
  return success();
}

//===----------------------------------------------------------------------===//
// Compound statements.
//===----------------------------------------------------------------------===//

/// conditional_clause ::= "case" pattern "=" assignment_expression |
///                        assignment_expression
ParseResult StmtParser::parseConditionalClause(ConditionalClause &clause,
                                               size_t curIndent) {
  if (consumeIf(Token::kw_case)) {
    if (parseExpressionList(clause.patternExpr, curIndent,
                            /*terminators=*/{Token::equal},
                            Precedence::kAsPat) ||
        parseToken(Token::equal, "expected '=' after conditional pattern") ||
        parseExpression(clause.conditionExpr, curIndent,
                        Precedence::kAssignExpr))
      return failure();
    return success();
  }

  return parseExpression(clause.conditionExpr, curIndent,
                         Precedence::kAssignExpr);
}

/// conditional_clause_list ::= conditional_clause
///                             (";" conditional_clause)*
///
/// Parsing only constructs expression trees. Emission is deferred because a
/// later clause can refer to bindings introduced by an earlier pattern clause.
ParseResult StmtParser::parseConditionalClauseList(
    SmallVectorImpl<ConditionalClause> &clauses, size_t curIndent) {
  SMLoc semicolonLoc;
  do {
    ConditionalClause clause;
    if (failed(parseConditionalClause(clause, curIndent)))
      return failure();
    clauses.push_back(clause);
  } while (consumeIf(Token::semi, &semicolonLoc));
  if (semicolonLoc.isValid()) {
    emitWarning(semicolonLoc)
        << "semicolon-separated clauses in 'if' and 'guard' statements are "
           "deprecated";
  }
  return success();
}

/// Emit a compile-time condition from conditional clauses. Each clause is
/// emitted after bindings from preceding pattern clauses enter scope, then the
/// results are combined with compile-time logical-and.
FailureOr<TypedAttr> StmtParser::emitComptimeConditionalClauses(
    ArrayRef<ConditionalClause> clauses,
    SmallVectorImpl<PatternBoundName> &bindings, Location location,
    StringRef statementName) {
  DebugInfo::DIBuilder::ScopeGuard scopeGuard;
  llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
  pushChildScope(scopeGuard, keepDecl);

  TypedAttr combined =
      SIMDAttr::getScalarBool(builder.getContext(), /*value=*/true);
  IREmitter bindingEmitter = getParamEmitter(EC_ComptimeIfCondition);
  for (const ConditionalClause &clause : clauses) {
    FailureOr<TypedAttr> condition = [&]() -> FailureOr<TypedAttr> {
      if (!clause.isPatternMatch()) {
        RValue conditionValue = bindingEmitter.emitExprScalarBool(
            clause.conditionExpr, EC_ComptimeIfCondition);
        if (!conditionValue)
          return failure();
        if (PValue pvalue = conditionValue.getIfPValue())
          return pvalue.get();

        emitError(clause.conditionExpr->getLoc())
            << "'" << statementName
            << "' condition must be evaluable at compile-time"
            << clause.conditionExpr->getRange();
        return failure();
      }

      PValue subject =
          bindingEmitter.emitExprPValue(clause.conditionExpr, EC_MatchSubject);
      if (!subject)
        return failure();
      PatternMatchBuilder matchBuilder(*curDeclScope, EC_Type);
      const PatternPath *rootPath =
          matchBuilder.getRootPath(subject.getRValueType());
      if (failed(checkEnumCaseNamesReadable(matchBuilder, rootPath,
                                            clause.conditionExpr->getLoc())))
        return failure();
      SmallVector<const PatternCommand *, 8> commands;
      if (failed(clause.patternExpr->buildCheckList(matchBuilder, subject,
                                                    rootPath, commands)))
        return failure();
      PatternEmitState emissionState{
          *curDeclScope, getRaiseContext(),
          subject,       rootPath,
          location,      DenseMap<const PatternPath *, CValue>()};
      size_t bindingStart = bindings.size();
      FailureOr<TypedAttr> result =
          emissionState.emitComptimeCondition(commands, bindings);
      if (failed(result))
        return failure();
      for (const PatternBoundName &binding :
           llvm::drop_begin(bindings, bindingStart)) {
        PValue value = binding.value.getIfPValue();
        if (!value) {
          emitError(binding.expr ? binding.expr->getLoc()
                                 : clause.conditionExpr->getLoc())
              << "binding '" << binding.name << "' in '" << statementName
              << "' must be a compile-time value";
          return failure();
        }
        DeclRefNode nameNode(binding.name);
        if (failed(bindingEmitter.emitDestructuringPValue(value, &nameNode)))
          return failure();
      }
      return *result;
    }();
    if (failed(condition))
      return failure();
    combined = ParamOperatorAttr::getLogicalAnd(combined, *condition);
  }
  return combined;
}

/// guard_stmt ::= "guard" conditional_clause (";" conditional_clause)*
///                "else" ":" suite
///
/// Pattern declarations are emitted before the match so successful bindings
/// remain visible in the continuation. The failure path ends in a fallthrough
/// assertion because a guard's `else` suite must exit its enclosing scope.
ParseResult StmtParser::parseGuardStmt(size_t curIndent, bool isComptime) {
  SMLoc guardLoc = consumeToken(Token::kw_guard).getLoc();

  SmallVector<ConditionalClause, 2> clauses;
  if (failed(parseConditionalClauseList(clauses, curIndent)))
    return failure();
  if (parseToken(Token::kw_else, "expected 'else' after guard condition") ||
      parseToken(Token::colon, "expected ':' after guard else"))
    return failure();

  LexerCursor elseCursor = getLexer().getCursor();
  skipUntilIndentation(curIndent);
  LexerCursor afterCursor = getLexer().getCursor();

  if (isComptime) {
    Location guardLocation = translateLocation(guardLoc);
    SmallVector<PatternBoundName, 4> bindings;
    FailureOr<TypedAttr> condition = emitComptimeConditionalClauses(
        clauses, bindings, guardLocation, "comptime guard");
    if (failed(condition))
      return failure();

    auto comptimeIfOp = HLCF::ComptimeIfOp::create(builder, guardLocation,
                                                   TypeRange{}, *condition);
    Block *thenBlock = builder.createBlock(&comptimeIfOp.getThenRegion());
    Block *elseBlock = builder.createBlock(&comptimeIfOp.getElseRegion());
    builder.setInsertionPointToStart(elseBlock);
    elseCursor.restore(getLexer());
    {
      DebugInfo::DIBuilder::ScopeGuard scopeGuard;
      llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
      pushChildScope(scopeGuard, keepDecl);
      ConstraintAttr elseAssumption = LIT::buildBranchAssumption(
          *condition, /*invertCondition=*/true, guardLocation);
      curDeclScope->insertKnownAssumptions(elseAssumption);
      shadowRefinedTypeParams(elseAssumption, *curDeclScope);
      if (failed(parseSuite(curIndent)))
        return failure();
    }
    if (!builder.getInsertionBlock()->mightHaveTerminator()) {
      auto unreachable = HLCF::UnreachableOp::create(builder, guardLocation);
      unreachable.setFallthroughErrorAttr(
          builder.getStringAttr("guard 'else' block must not fall through"));
    }

    builder.setInsertionPointToStart(thenBlock);
    curDeclScope = &getDeclResolver().addFullyResolvedDecl(
        nullptr, StringAttr(), guardLoc, curDeclScope);
    IREmitter bindingEmitter = getParamEmitter(EC_MatchSubject);
    for (const PatternBoundName &binding : bindings) {
      PValue value = binding.value.getIfPValue();
      if (!value) {
        emitError(binding.expr ? binding.expr->getLoc() : guardLoc)
            << "binding '" << binding.name
            << "' in 'comptime guard' must be a compile-time value";
        return failure();
      }
      DeclRefNode nameNode(binding.name);
      if (failed(bindingEmitter.emitDestructuringPValue(value, &nameNode)))
        return failure();
    }
    ConstraintAttr thenAssumption = LIT::buildBranchAssumption(
        *condition, /*invertCondition=*/false, guardLocation);
    curDeclScope->insertKnownAssumptions(thenAssumption);
    shadowRefinedTypeParams(thenAssumption, *curDeclScope);
    openComptimeGuards.push_back(comptimeIfOp);
    afterCursor.restore(getLexer());
    return success();
  }

  SmallVector<PatternBoundName, 4> continuationBindings;
  Location guardLocation = translateLocation(guardLoc);
  // Route every failed clause to one shared else region. Duplicating the suite
  // into each failure path would make one copy appear dead when, for example,
  // a Boolean clause precedes an irrefutable pattern.
  auto guardMatch = HLCF::MatchOp::create(builder, guardLocation, TypeRange(),
                                          /*caseRegionsCount=*/1);
  Operation *bindingInsertionAnchor = guardMatch;
  Block &guardCaseBlock = guardMatch.getCaseRegions().front().emplaceBlock();
  Block &guardElseBlock = guardMatch.getElseRegion().emplaceBlock();
  builder.setInsertionPointToStart(&guardCaseBlock);

  auto installBindings = [&](ArrayRef<PatternBoundName> bindings) {
    for (const PatternBoundName &binding : bindings) {
      CValue resultBinding;
      if (MLValue value = binding.value.getIfMLValue()) {
        resultBinding = value;
      } else {
        Value reference = RefLoadOp::create(builder, guardLocation,
                                            binding.value.getIfRLValue());
        resultBinding = CValue::getMValueForRef(reference);
      }
      StringAttr name = StringAttr::get(builder.getContext(), binding.name);
      SMLoc bindingLoc = binding.expr ? binding.expr->getLoc() : guardLoc;
      ASTDecl &declaration = shared.getDeclResolver().addFullyResolvedDecl(
          resultBinding, name, bindingLoc, curDeclScope);
      shared.notifyListenerOnVariableDecl(declaration, bindingLoc);
    }
  };

  auto emitClauseChain = [&](auto &self, size_t clauseIndex) -> ParseResult {
    if (clauseIndex == clauses.size())
      return success();

    const ConditionalClause &currentClause = clauses[clauseIndex];
    if (!currentClause.isPatternMatch()) {
      RValue condition = getEmitter().emitExprScalarBool(
          currentClause.conditionExpr, EC_BoolCondition);
      if (!condition)
        return failure();
      SRValue conditionValue = getEmitter().emitSRValue(
          {condition, currentClause.conditionExpr}, EC_BoolCondition);
      if (!conditionValue)
        return failure();

      auto ifOp = HLCF::IfOp::create(builder, guardLocation, TypeRange{},
                                     Value(conditionValue));
      if (!bindingInsertionAnchor)
        bindingInsertionAnchor = ifOp;
      Block &thenBlock = ifOp.getThenRegion().emplaceBlock();
      Block &elseBlock = ifOp.getElseRegion().emplaceBlock();
      builder.setInsertionPointToStart(&thenBlock);
      if (failed(self(self, clauseIndex + 1)))
        return failure();
      HLCF::YieldOp::create(builder, guardLocation);
      builder.setInsertionPointToStart(&elseBlock);
      HLCF::MatchNextOp::create(builder, guardLocation);
      builder.setInsertionPointAfter(ifOp);
      return success();
    }

    CValue subject = getEmitter().emitExprCValue(currentClause.conditionExpr,
                                                 EC_MatchSubject);
    if (!subject)
      return failure();
    subject = preparePatternSubject(subject, currentClause.conditionExpr);
    if (!subject)
      return failure();
    // Keep existing memory value categories intact: `ref` bindings need the
    // mutability of an MLValue, while `var` bindings may consume an MRValue.
    // Register subjects need stable storage when a binding can escape from the
    // clause into the guard continuation.
    if (bindingInsertionAnchor && !subject.isMValue()) {
      IREmitter subjectEmitter = getEmitter();
      MRValue subjectMRValue = subjectEmitter.emitMRValue(
          {subject, currentClause.conditionExpr}, EC_MatchSubject);
      if (!subjectMRValue)
        return failure();
      subject = subjectMRValue;
      if (subjectEmitter.builder)
        builder = *subjectEmitter.builder;
    }

    PatternMatchBuilder matchBuilder(*curDeclScope, EC_Type);
    const PatternPath *rootPath =
        matchBuilder.getRootPath(subject.getRValueType());
    if (failed(checkEnumCaseNamesReadable(
            matchBuilder, rootPath, currentClause.conditionExpr->getLoc())))
      return failure();
    SmallVector<const PatternCommand *, 8> commands;
    if (failed(currentClause.patternExpr->buildCheckList(matchBuilder, subject,
                                                         rootPath, commands)))
      return failure();

    PatternEmitState emissionState{
        *curDeclScope, getRaiseContext(),
        subject,       rootPath,
        guardLocation, DenseMap<const PatternPath *, CValue>()};
    auto matchOp = HLCF::MatchOp::create(builder, guardLocation, TypeRange(),
                                         /*caseRegionsCount=*/1);
    if (!bindingInsertionAnchor)
      bindingInsertionAnchor = matchOp;

    // A later clause is emitted in the preceding clause's match region, but
    // its temporary subject can back a binding that survives the whole guard.
    // Hoist its storage with the binding declarations so lifetime cleanup and
    // the continuation both remain in a region it dominates.
    if (Value subjectReference = subject.getMValueReference())
      if (Value underlying =
              OriginTrackable::findUnderlyingValueFromField(subjectReference))
        if (auto varDecl = underlying.getDefiningOp<VarDeclOp>();
            varDecl && varDecl.isSynthetic() &&
            varDecl->getBlock() != bindingInsertionAnchor->getBlock())
          varDecl->moveBefore(bindingInsertionAnchor);

    Block &caseBlock = matchOp.getCaseRegions().front().emplaceBlock();
    Block &elseBlock = matchOp.getElseRegion().emplaceBlock();

    builder.setInsertionPointToStart(&caseBlock);
    SmallVector<PatternBoundName> bindings;
    if (failed(emissionState.emitCommands(builder, commands, bindings)))
      return failure();

    IREmitter caseEmitter = getEmitter();
    SmallVector<CValue, 4> bindingValues;
    if (failed(preparePatternBindingValues(caseEmitter, emissionState, bindings,
                                           PatternBindingMode::Consume,
                                           bindingValues)))
      return failure();
    if (caseEmitter.builder)
      builder = *caseEmitter.builder;

    IREmitter declarationEmitter = getEmitter();
    declarationEmitter.builder->setInsertionPoint(bindingInsertionAnchor);
    SmallVector<PatternBoundName, 4> declaredBindings;
    for (const PatternBoundName &binding : bindings) {
      ASTType declarationType = binding.value.getRValueType();
      declarationType = ASTType(
          maybeRefineTypeWithAssumptions(declarationType, *curDeclScope));
      bool isRefOrBind = binding.bindingKind == PatternDeclKind::kRef ||
                         binding.bindingKind == PatternDeclKind::kBind;
      VarDeclKind declarationKind;
      switch (binding.bindingKind) {
      case PatternDeclKind::kRef:
        declarationKind = VarDeclKind::Ref;
        break;
      case PatternDeclKind::kVar:
        declarationKind = VarDeclKind::Var;
        break;
      case PatternDeclKind::kBind:
        declarationKind = VarDeclKind::Bind;
        break;
      case PatternDeclKind::kNone:
        llvm_unreachable("pattern binding must have a declaration kind");
      }
      if (isRefOrBind) {
        declarationType =
            binding.value.isMValue()
                ? binding.value.getMValueType().getWithElement(declarationType)
                : RefType::getAnyOrigin(declarationType,
                                        /*isMut=*/true);
      }
      VarDeclOp declaration = declarationEmitter.emitVarDecl(
          binding.name, declarationType, guardLocation, declarationKind);
      if (!declaration)
        return failure();
      CValue slot = isRefOrBind ? CValue(RLValue(declaration))
                                : CValue(MLValue(declaration));
      declaredBindings.push_back({binding.name, slot, binding.bindingKind,
                                  binding.path, binding.expr, declaration});
    }
    continuationBindings.append(declaredBindings);

    builder.setInsertionPointToEnd(&caseBlock);
    IREmitter bindingInitEmitter = getEmitter();
    for (auto [bindingIndex, binding] : llvm::enumerate(bindings)) {
      SMLoc bindingLoc = binding.expr ? binding.expr->getLoc() : guardLoc;
      SyntheticNode bindingExpr(bindingLoc);
      CValue bindingValue = bindingValues[bindingIndex];
      const PatternBoundName &declaredBinding = declaredBindings[bindingIndex];
      LValue destination = declaredBinding.value.getIfMLValue()
                               ? LValue(declaredBinding.value.getIfMLValue())
                               : LValue(declaredBinding.value.getIfRLValue());
      ExprDest destinationExpr(destination, EC_VarInitMatchBinding);
      if (bindingValue.isMValue() &&
          sugarIsa<RefType>(declaredBinding.value.getRValueType())) {
        Value reference = bindingInitEmitter.emitRebindOpIfNeeded(
            bindingValue.getMValueReference(),
            declaredBinding.value.getRValueType(), bindingLoc);
        bindingValue = CValue::getMValueForRef(reference);
      }
      if (!bindingInitEmitter.emitCResult(bindingValue, &bindingExpr,
                                          destinationExpr))
        return failure();
    }
    if (bindingInitEmitter.builder)
      builder = *bindingInitEmitter.builder;

    {
      DebugInfo::DIBuilder::ScopeGuard scopeGuard;
      llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
      pushChildScope(scopeGuard, keepDecl);
      installBindings(declaredBindings);
      if (failed(self(self, clauseIndex + 1)))
        return failure();
    }
    HLCF::MatchCompleteOp::create(builder, guardLocation);

    builder.setInsertionPointToStart(&elseBlock);
    HLCF::MatchNextOp::create(builder, guardLocation);
    builder.setInsertionPointAfter(matchOp);
    return success();
  };

  if (failed(emitClauseChain(emitClauseChain, 0)))
    return failure();
  HLCF::MatchCompleteOp::create(builder, guardLocation);

  builder.setInsertionPointToStart(&guardElseBlock);
  elseCursor.restore(getLexer());
  if (failed(parseLocalScopeSuite(curIndent)))
    return failure();
  if (!builder.getInsertionBlock()->mightHaveTerminator()) {
    auto unreachable = HLCF::UnreachableOp::create(builder, guardLocation);
    unreachable.setFallthroughErrorAttr(
        builder.getStringAttr("guard 'else' block must not fall through"));
  }

  builder.setInsertionPointAfter(guardMatch);
  installBindings(continuationBindings);
  afterCursor.restore(getLexer());
  return success();
}

/// while_stmt ::=  "while" ("case" pattern "=" assignment_expression |
///                           assignment_expression) ":" suite
///                 ["else" ":" suite]
ParseResult StmtParser::parseWhileStmt(size_t curIndent) {
  Location whileLoc = translateLocation(consumeToken(Token::kw_while).getLoc());

  ExprNode *patternExpr = nullptr;
  ExprNode *condExp = nullptr;
  if (consumeIf(Token::kw_case)) {
    if (parseExpressionList(patternExpr, curIndent,
                            /*terminators=*/{Token::equal}, Precedence::kAsPat))
      return failure();
    if (parseToken(Token::equal, "expected '=' after conditional pattern") ||
        parseExpression(condExp, curIndent, Precedence::kAssignExpr))
      return failure();
  } else if (parseExpression(condExp, curIndent, Precedence::kAssignExpr)) {
    return failure();
  }

  if (parseToken(Token::colon, "expected ':' after 'while' condition"))
    return failure();

  // We will be moving the builder into sub-regions that are created, make sure
  // we end up after it when this is done.
  llvm::SaveAndRestore builderSaver(builder);

  // Create the LoopOp
  auto loopOp = LIT::LoopOp::create(builder, whileLoc);
  Block *bodyBlock = builder.createBlock(&loopOp.getBodyRegion());
  Block *elseBlock = builder.createBlock(&loopOp.getElseRegion());

  // Create the body region.
  builder.setInsertionPointToStart(bodyBlock);

  if (patternExpr) {
    CValue subject = getEmitter().emitExprCValue(condExp, EC_MatchSubject);
    if (!subject)
      return success();
    subject = preparePatternSubject(subject, condExp);
    if (!subject)
      return success();

    PatternMatchBuilder matchBuilder(*curDeclScope, EC_Type);
    const PatternPath *rootPath =
        matchBuilder.getRootPath(subject.getRValueType());
    if (failed(checkEnumCaseNamesReadable(matchBuilder, rootPath,
                                          condExp->getLoc())))
      return failure();
    SmallVector<const PatternCommand *, 8> commands;
    if (failed(patternExpr->buildCheckList(matchBuilder, subject, rootPath,
                                           commands)))
      return failure();

    PatternEmitState emissionState{
        *curDeclScope, getRaiseContext(),
        subject,       rootPath,
        whileLoc,      DenseMap<const PatternPath *, CValue>()};
    auto matchOp = HLCF::MatchOp::create(builder, whileLoc, TypeRange(),
                                         /*caseRegionsCount=*/1);
    Block &caseBlock = matchOp.getCaseRegions().front().emplaceBlock();
    Block &matchElseBlock = matchOp.getElseRegion().emplaceBlock();

    builder.setInsertionPointToStart(&caseBlock);
    SmallVector<PatternBoundName> bindings;
    if (failed(emissionState.emitCommands(builder, commands, bindings)))
      return success();

    {
      DebugInfo::DIBuilder::ScopeGuard scopeGuard;
      llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
      pushChildScope(scopeGuard, keepDecl);

      if (failed(materializePatternBindings(emissionState, bindings,
                                            PatternBindingMode::Consume)))
        return success();

      if (failed(parseSuite(curIndent)))
        return failure();
    }
    HLCF::MatchCompleteOp::create(builder, whileLoc);

    builder.setInsertionPointToStart(&matchElseBlock);
    LoopBreakElseOp::create(builder, whileLoc);
    builder.setInsertionPointAfter(matchOp);
  } else {
    // Emit the condition expression into an if/break pattern:
    // if <cond>:
    //   hlcf.yield
    // else:
    //   lit.loop.break.else  // Jump to the 'else' block.
    auto emitter = getEmitter();
    RValue condRVal = emitter.emitExprScalarBool(condExp, EC_BoolCondition);
    Value condVal =
        emitter.emitSRValue({AnyValue(condRVal), condExp}, EC_BoolCondition);
    if (!condVal)
      return success(); // IRGen error already emitted; parse succeeded!

    HLCF::IfOp condIf = HLCF::IfOp::create(
        *emitter.builder, whileLoc, TypeRange{}, condVal,
        [&]() -> LogicalResult {
          HLCF::YieldOp::create(*emitter.builder, whileLoc);
          return success();
        },
        [&]() -> LogicalResult {
          LoopBreakElseOp::create(*emitter.builder, whileLoc);
          return success();
        });
    if (!condIf)
      return success();
    builder.setInsertionPointAfter(condIf);

    if (failed(parseLocalScopeSuite(curIndent)))
      return failure();
  }
  LIT::LoopContinueOp::create(builder, whileLoc);

  // Create the else region.
  builder.setInsertionPointToStart(elseBlock);
  // The 'else' block is executed only when the condition check fails.
  if (isTokenInCurrentStatement(curIndent, /*allowSameIndent=*/true) &&
      consumeIf(Token::kw_else)) {
    if (parseToken(Token::colon, "expected ':' after else") ||
        parseLocalScopeSuite(curIndent))
      return failure();
  }
  LIT::LoopYieldOp::create(builder, whileLoc);
  return success();
}

/// Return the end of the last `case` body of a match whose following token
/// starts at `next`. Backs up over whitespace and over comment lines indented
/// at or left of `caseIndent`: those introduce whatever follows the match
/// rather than close its last body, so arms appended here land before them.
static const char *findEndOfLastCase(const char *next, const char *lowerBound,
                                     size_t caseIndent) {
  const char *end = next;
  while (true) {
    while (end > lowerBound && llvm::isSpace(end[-1]))
      --end;
    const char *lineStart = end;
    while (lineStart > lowerBound && lineStart[-1] != '\n')
      --lineStart;
    const char *firstNonSpace = lineStart;
    while (firstNonSpace < end && llvm::isSpace(*firstNonSpace))
      ++firstNonSpace;
    if (firstNonSpace == end || *firstNonSpace != '#' ||
        size_t(firstNonSpace - lineStart) > caseIndent)
      return end;
    end = lineStart;
  }
}

/// match_stmt ::=  "match" expression_list ":" NEWLINE
///                 case_block+
/// case_block  ::= "case" pattern ["as" name] ["if" expression] ":" suite
///
/// The subject and case pattern are expression_lists so `match a, b:` /
/// `case True, False:` form tuples without requiring parentheses.  Case
/// patterns stop before `if`/`as` so guards and `as` bindings stay statement
/// suffixes rather than ternary/`as`-pattern operators.
///
ParseResult StmtParser::parseMatchStmt(size_t curIndent, bool isComptime) {
  Token matchToken = consumeToken();
  assert((matchToken.is(Token::kw_match) || matchToken.is(Token::kw___match)) &&
         "expected match keyword");
  SMLoc matchLoc = matchToken.getLoc();
  if (matchToken.is(Token::kw___match)) {
    shared.emitWarning(matchLoc, "'__match' is deprecated; use 'match'")
        << FixIt::replaceToken(matchLoc, "match");
  }

  // Parse the match subject as an expression_list (commas form a tuple).
  ExprNode *subjectExpr = nullptr;
  if (parseExpressionList(subjectExpr, curIndent, Token::colon))
    return failure();
  SMLoc colonEndLoc = getToken().getEndLoc();
  if (parseToken(Token::colon, "expected ':' after match subject"))
    return failure();

  Location matchLocation = translateLocation(matchLoc);

  // Evaluate the subject once; match IR will consume this later.
  // Comptime match requires a PValue subject; dynamic match borrows as BValue.
  CValue subject;
  if (isComptime) {
    PValue subjectPV = getParamEmitter(EC_MatchSubject)
                           .emitExprPValue(subjectExpr, EC_MatchSubject);
    subject = subjectPV;
  } else {
    subject = getEmitter().emitExprCValue(subjectExpr, EC_MatchSubject);
  }
  if (!subject) {
    // If we failed to emit the subject expression, skip over the body of the
    // match statement entirely. We do this by skipping any same-indent `case`
    // blocks that belong to this match, then stop at the next
    // same-or-less-indented token (this also covers Python-style cases
    // indented under the match).
    while (isTokenInCurrentStatement(curIndent, /*allowSameIndent=*/true) &&
           getToken().is(Token::kw_case)) {
      size_t caseIndent = getToken().getIndentation().value_or(curIndent);
      consumeToken(Token::kw_case);
      skipUntilIndentation(caseIndent);
    }
    skipUntilIndentation(curIndent);
    return success();
  }

  subject = preparePatternSubject(subject, subjectExpr);
  if (!subject)
    return failure();

  // Shared path uniquing across all cases. Command lists are built while
  // parsing each case so a later step can optimize/emit them as a group.
  PatternMatchBuilder checkListBuilder(*curDeclScope, EC_Type);
  const PatternPath *rootPath =
      checkListBuilder.getRootPath(subject.getRValueType());
  if (failed(checkEnumCaseNamesReadable(checkListBuilder, rootPath,
                                        subjectExpr->getLoc())))
    return failure();

  // Parse one or more case blocks. Cases may share the match indent (Mojo
  // style) or be indented beneath it (Python style).  We parse each of the
  // patterns and lower them to command lists before emitting the IR so we can
  // optimize the pattern tests and allocate the MatchOp once.
  SmallVector<MatchCaseEntry, 4> caseEntries;
  bool hadError = false;
  while (isTokenInCurrentStatement(curIndent, /*allowSameIndent=*/true) &&
         getToken().is(Token::kw_case)) {
    size_t caseIndent = getToken().getIndentation().value_or(curIndent);
    consumeToken(Token::kw_case);

    // Parse the case pattern as an expression_list. Stop before `if` so a
    // trailing match guard is not absorbed as a ternary `x if y else z`.
    ExprNode *patternExpr = nullptr;
    if (parseExpressionList(patternExpr, caseIndent,
                            /*terminators=*/{Token::colon, Token::kw_if},
                            Precedence::kAsPat)) {
      skipUntilIndentation(caseIndent);
      hadError = true;
      continue;
    }

    // Optional match guard: `case <pattern> if <cond>:`.
    ExprNode *guardExpr = nullptr;
    if (consumeIf(Token::kw_if)) {
      if (parseExpression(guardExpr, caseIndent, Precedence::kAssignExpr)) {
        skipUntilIndentation(caseIndent);
        hadError = true;
        continue;
      }
    }
    if (parseToken(Token::colon, "expected ':' after case pattern")) {
      skipUntilIndentation(caseIndent);
      hadError = true;
      continue;
    }

    // Lower the pattern to a command list (type/pattern errors only; no IR).
    SmallVector<const PatternCommand *, 8> commands;
    if (failed(patternExpr->buildCheckList(checkListBuilder, subject, rootPath,
                                           commands))) {
      skipUntilIndentation(caseIndent);
      hadError = true;
      continue;
    }

    // Okay, we successfully parsed a case block. Remember it for later. A
    // same-line body (`case x: pass`) has no indentation of its own, so it
    // counts as one level below `case`.
    size_t bodyIndent = getToken().getIndentation().value_or(caseIndent + 4);
    caseEntries.push_back({patternExpr, guardExpr, getLexer().getCursor(),
                           caseIndent, bodyIndent,
                           checkListBuilder.internCommandList(commands)});
    skipUntilIndentation(caseIndent);
  }

  if (caseEntries.empty()) {
    // Pattern-type failures still count as a case being present; only diagnose
    // a missing case when no `case` header parsed successfully.
    if (!hadError) {
      emitError(matchLoc) << "'match' statement must have at least one "
                             "'case' block";
      if (shared.parserListener) {
        SmallVector<std::string, 4> patterns;
        checkListBuilder.spellSubjectPatterns(rootPath, matchLoc, patterns);
        if (!patterns.empty())
          shared.notifyListenerOnMatchMissingCases(
              llvm::SMRange(matchLoc, colonEndLoc), colonEndLoc,
              PatternMatchBuilder::formatCaseArms(patterns, curIndent,
                                                  curIndent + 4));
      }
    }
    return success();
  }

  // Now that we have all the cases together, diagnose whether enum cases are
  // exhaustively covering the subject.  While here, diagnose unreachable cases,
  // and mark them as such.  Arms for any missing values go right after the
  // last case body.
  SMLoc casesEndLoc = SMLoc::getFromPointer(
      findEndOfLastCase(getToken().getLoc().getPointer(), matchLoc.getPointer(),
                        caseEntries.back().caseIndent));
  std::string missingArms =
      checkListBuilder.checkCaseExhaustivityAndUnreachability(
          caseEntries, rootPath, matchLoc, shared.parserListener != nullptr);
  if (!missingArms.empty())
    shared.notifyListenerOnMatchMissingCases(
        llvm::SMRange(matchLoc, colonEndLoc), casesEndLoc, missingArms);

  auto afterCaseCursor = getLexer().getCursor();

  // Given we have the pile of patterns collected together as command lists, we
  // can add emission optimizations to improve the order various sub-patterns
  // are emitted.  For now, we simply emit each linearly.
  PatternEmitState emissionState{
      *curDeclScope, getRaiseContext(),
      subject,       rootPath,
      matchLocation, DenseMap<const PatternPath *, CValue>()};
  if (isComptime)
    emitComptimeCases(caseEntries, emissionState, curIndent);
  else
    emitCases(caseEntries, checkListBuilder, emissionState,
              /*inMatchCase=*/false);

  afterCaseCursor.restore(getLexer());
  return success();
}

/// Emit `comptime match` as a flat `hlcf.comptime.if` / elif / else chain.
/// Each tested case contributes one condition attribute; a trailing
/// always-matching case (`_` / bare binding) becomes the else arm. Pattern
/// bindings are PValues installed before any guard runs and kept for the body;
/// guards are AND'd into the case condition. Unreachable arms still parse their
/// bodies for diagnostics, then become `hlcf.unreachable`; a concluding match
/// seals the else the same way.
void StmtParser::emitComptimeCases(ArrayRef<MatchCaseEntry> caseEntries,
                                   PatternEmitState &emissionState,
                                   size_t curIndent) {
  assert(!caseEntries.empty() && "emitComptimeCases requires a non-empty list");
  llvm::SaveAndRestore builderSaver(builder);

  bool matchIsConcluding =
      llvm::any_of(caseEntries, [](const MatchCaseEntry &entry) {
        return entry.isConcluding;
      });

  // Install pattern bindings as PValues in `curDeclScope` (caller opens the
  // scope). Guards and the case body both resolve names against this scope.
  auto installBindings = [&](ArrayRef<PatternBoundName> bindings,
                             SMLoc diagLoc) -> LogicalResult {
    IREmitter emitter = getParamEmitter(EC_MatchSubject);
    for (const PatternBoundName &bn : bindings) {
      PValue pv = bn.value.getIfPValue();
      if (!pv) {
        emitError(diagLoc) << "variable binding '" << bn.name
                           << "' in 'comptime match' must be a compile-time "
                              "value";
        return failure();
      }
      DeclRefNode nameNode(bn.name);
      if (failed(emitter.emitDestructuringPValue(pv, &nameNode)))
        return failure();
    }
    return success();
  };

  // Evaluate `guard` with `bindings` visible, returning `patternCond and
  // guard`.
  auto andGuard =
      [&](TypedAttr patternCond, const MatchCaseEntry &entry,
          ArrayRef<PatternBoundName> bindings) -> FailureOr<TypedAttr> {
    if (!entry.guardExpr)
      return patternCond;
    DebugInfo::DIBuilder::ScopeGuard scopeGuard;
    llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
    pushChildScope(scopeGuard, keepDecl);
    if (failed(installBindings(bindings, entry.patternExpr->getLoc())))
      return failure();
    RValue guardRVal =
        getParamEmitter(EC_ComptimeIfCondition)
            .emitExprScalarBool(entry.guardExpr, EC_ComptimeIfCondition);
    if (!guardRVal)
      return failure();
    PValue guardPV = guardRVal.getIfPValue();
    if (!guardPV) {
      emitError(entry.guardExpr->getLoc(),
                "case guard in 'comptime match' must be evaluable at "
                "compile-time")
          << entry.guardExpr->getRange();
      return failure();
    }
    // Bind-only / `_` patterns contribute literal true; the guard alone is
    // the case condition.
    TypedAttr trueAttr =
        SIMDAttr::getScalarBool(patternCond.getContext(), true);
    if (patternCond == trueAttr)
      return TypedAttr(guardPV);
    return ParamOperatorAttr::getLogicalAnd(patternCond, guardPV);
  };

  auto replaceBlockWithUnreachable = [&](Location loc) {
    Block *block = builder.getInsertionBlock();
    block->clear();
    builder.setInsertionPointToStart(block);
    HLCF::UnreachableOp::create(builder, loc);
  };

  auto emitInlineBody = [&](const MatchCaseEntry &entry,
                            ArrayRef<PatternBoundName> bindings,
                            ArrayRef<ConstraintAttr> assumptions = {}) {
    DebugInfo::DIBuilder::ScopeGuard scopeGuard;
    llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
    pushChildScope(scopeGuard, keepDecl);
    if (failed(installBindings(bindings, entry.patternExpr->getLoc())))
      return;
    curDeclScope->insertKnownAssumptions(assumptions);
    entry.caseCursor.restore(getLexer());
    (void)parseSuite(entry.caseIndent);
  };

  // Single always-matching case (typically `case _:` / `case x:`): emit the
  // body inline with no comptime.if.
  if (caseEntries.size() == 1 && (caseEntries.front().commandList.empty() ||
                                  caseEntries.front().alwaysMatches())) {
    const MatchCaseEntry &entry = caseEntries.front();
    SmallVector<PatternBoundName, 4> bindings;
    if (failed(
            emissionState.emitComptimeCondition(entry.commandList, bindings)))
      return;
    emitInlineBody(entry, bindings);
    return;
  }

  struct Arm {
    TypedAttr cond;
    const MatchCaseEntry *entry;
    SmallVector<PatternBoundName, 4> bindings;
    bool isUnreachable = false;
  };
  SmallVector<Arm, 4> arms;
  const MatchCaseEntry *elseEntry = nullptr;
  SmallVector<PatternBoundName, 4> elseBindings;
  TypedAttr falseAttr = SIMDAttr::getScalarBool(getContext(), false);

  for (const MatchCaseEntry &entry : caseEntries) {
    SmallVector<PatternBoundName, 4> bindings;
    FailureOr<TypedAttr> cond =
        emissionState.emitComptimeCondition(entry.commandList, bindings);
    if (failed(cond))
      return;

    // Past a catch-all: remaining cases are unreachable. Keep parsing their
    // bodies for diagnostics via a `false` elif arm (never taken), then seal
    // with `hlcf.unreachable`.
    if (elseEntry) {
      if (failed(andGuard(*cond, entry, bindings)))
        return;
      arms.push_back({falseAttr, &entry, std::move(bindings),
                      /*isUnreachable=*/true});
      continue;
    }

    // Irrefutable pattern with no guard: else arm (may itself be unreachable
    // after prior cases covered the subject).
    if (entry.alwaysMatches()) {
      elseEntry = &entry;
      elseBindings = std::move(bindings);
      continue;
    }

    FailureOr<TypedAttr> withGuard = andGuard(*cond, entry, bindings);
    if (failed(withGuard))
      return;

    // Unreachable tested arms use a false condition so they cannot steal
    // control from a later else; the body is still parsed for diagnostics.
    if (entry.isUnreachable)
      arms.push_back({falseAttr, &entry, std::move(bindings),
                      /*isUnreachable=*/true});
    else
      arms.push_back({*withGuard, &entry, std::move(bindings),
                      /*isUnreachable=*/false});
  }

  // No tested arms: only a live else (unreachable-after-else cases always
  // produce false arms above).
  if (arms.empty()) {
    if (elseEntry)
      emitInlineBody(*elseEntry, elseBindings);
    return;
  }

  SmallVector<Attribute, 4> conds;
  conds.reserve(arms.size());
  for (const Arm &arm : arms)
    conds.push_back(arm.cond);

  auto comptimeIfOp =
      HLCF::ComptimeIfOp::create(builder, emissionState.matchLocation,
                                 TypeRange{}, builder.getArrayAttr(conds));

  auto emitArmBody = [&](Region &region, const Arm &arm,
                         ArrayRef<ConstraintAttr> assumptions) {
    builder.createBlock(&region);
    DebugInfo::DIBuilder::ScopeGuard scopeGuard;
    llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
    pushChildScope(scopeGuard, keepDecl);
    if (failed(installBindings(arm.bindings, arm.entry->patternExpr->getLoc())))
      return;
    curDeclScope->insertKnownAssumptions(assumptions);
    arm.entry->caseCursor.restore(getLexer());
    (void)parseSuite(arm.entry->caseIndent);
    auto caseLoc = translateLocation(arm.entry->patternExpr->getLoc());
    // Unreachable arms: keep the body only long enough to diagnose, then seal.
    if (arm.isUnreachable)
      replaceBlockWithUnreachable(caseLoc);
    else
      HLCF::ComptimeYieldOp::create(builder, caseLoc);
  };

  SmallVector<ConstraintAttr, 4> falseAssumptions;
  auto thenRegions = comptimeIfOp.getThenRegions();
  for (auto [idx, arm] : llvm::enumerate(arms)) {
    SmallVector<ConstraintAttr, 4> thenAssumptions(falseAssumptions);
    // False-conditioned unreachable arms do not contribute branch assumptions.
    if (!arm.isUnreachable) {
      thenAssumptions.push_back(LIT::buildBranchAssumption(
          arm.cond, /*invertCondition=*/false, emissionState.matchLocation));
    }
    emitArmBody(thenRegions[idx], arm, thenAssumptions);
    if (!arm.isUnreachable) {
      falseAssumptions.push_back(LIT::buildBranchAssumption(
          arm.cond, /*invertCondition=*/true, emissionState.matchLocation));
    }
  }

  builder.createBlock(&comptimeIfOp.getElseRegion());
  if (elseEntry) {
    emitInlineBody(*elseEntry, elseBindings, falseAssumptions);
    if (elseEntry->isUnreachable) {
      replaceBlockWithUnreachable(
          translateLocation(elseEntry->patternExpr->getLoc()));
    } else {
      HLCF::ComptimeYieldOp::create(builder, emissionState.matchLocation);
    }
  } else if (matchIsConcluding) {
    // Prior cases cover every subject value — nothing can reach the else.
    HLCF::UnreachableOp::create(builder, emissionState.matchLocation);
  } else {
    HLCF::ComptimeYieldOp::create(builder, emissionState.matchLocation);
  }
}

/// Return whether clustering should be skipped for a leading command.
static bool shouldSkipClustering(const PatternCommand *command) {
  if (command->kind != PatternCommand::Kind::Equal)
    return command->kind != PatternCommand::Kind::EnumTag;

  // Non-literal value patterns (`.float16`, `Self.HOST`, `{}`) are equality
  // tests with no literal spelling.
  // Clustering requires a stable sort key, so emit each as its own case.
  // Preserve case order: -0 and 0 compare equal.
  const ExprNode *exp = command->expr;
  return exp->getLiteralSpelling().empty() || exp->kind == ExprNode::kNeg;
}

/// Determine if some number of the specified cases can be emitted as a cluster
/// - this is possible when they share a common leading test, and that test can
/// be expressed as a logical "switch" statement.  This includes tests against
/// enum tags and literals. This returns 1 if no clusters are possible - this
/// will put the first case into its own unambiguous match case.
static size_t findClusterSize(ArrayRef<MatchCaseEntry> caseEntries) {
  ArrayRef<const PatternCommand *> firstCaseCommands =
      caseEntries.front().commandList;
  if (firstCaseCommands.empty())
    return 1;

  const PatternCommand *firstCommand = firstCaseCommands.front();
  if (shouldSkipClustering(firstCommand))
    return 1;

  // Great, now we check to see how big of a cluster we can make.  Absorb as
  // many cases as we can that share the same leading test. A trailing `_` (or
  // other always-matching case) is included only while every prior case is
  // fully decided by that leading test.
  size_t clusterSize = 0;
  bool allClusterEntriesExclusive = true;
  while (!caseEntries.empty()) {
    const MatchCaseEntry &currentCase = caseEntries.front();
    // If all the previous cases were unambiguously exclusive with each other,
    // we can cluster a trailing always-matching case (e.g. `_`) into this
    // "switch" as the unnamed else arm. We want "case True; case _" to know
    // that the `_` is the False case. Only one such arm is absorbed.
    if (allClusterEntriesExclusive &&
        // FIXME: This isn't really right. We want to catch all of the things
        // that DO NOT depend on the path that we're testing.  We want them to
        // all fit into an ELSE clause. This is conservative though.
        currentCase.alwaysMatches(/*skipFirstCommand=*/false)) {
      ++clusterSize;
      break;
    }
    // Otherwise, we have an _ pattern or something similar that isn't
    // exclusive with the previous patterns.
    if (currentCase.commandList.empty())
      break;
    const PatternCommand *nextCommand = currentCase.commandList.front();
    if (nextCommand->kind != firstCommand->kind ||
        nextCommand->path != firstCommand->path ||
        shouldSkipClustering(nextCommand))
      break;

    // The cases we find are only exclusive if subsequent matches don't exist.
    // For example, "case True, 4" isn't exhaustively covering "True".
    allClusterEntriesExclusive &=
        currentCase.alwaysMatches(/*skipFirstCommand=*/true);

    ++clusterSize;
    caseEntries = caseEntries.drop_front();
  }

  return clusterSize;
}

namespace {
/// Sort key for cases in one match cluster: either a literal spelling or an
/// enum discriminant index. Within a cluster every case shares the same command
/// kind, so these are never mixed.
struct SpellingOrEnumCase {
  StringRef spelling;
  size_t enumCaseIndex;

  SpellingOrEnumCase(StringRef spelling)
      : spelling(spelling), enumCaseIndex(0) {}
  SpellingOrEnumCase(size_t enumCaseIndex)
      : spelling(), enumCaseIndex(enumCaseIndex) {}

  static SpellingOrEnumCase getLeadingTest(const MatchCaseEntry &entry) {
    const PatternCommand *cmd = entry.commandList.front();
    if (cmd->kind == PatternCommand::EnumTag)
      return SpellingOrEnumCase(cmd->enumCaseIndex);
    StringRef spelling = cmd->expr->getLiteralSpelling();
    assert(!spelling.empty() && "Unrecognized literal shape");
    return SpellingOrEnumCase(spelling);
  }

  bool operator==(const SpellingOrEnumCase &other) const {
    return enumCaseIndex == other.enumCaseIndex && spelling == other.spelling;
  }
  bool operator<(const SpellingOrEnumCase &other) const {
    if (enumCaseIndex != other.enumCaseIndex)
      return enumCaseIndex < other.enumCaseIndex;
    return spelling < other.spelling;
  }
};
} // namespace

/// Emit a cluster of cases that share a leading pattern test. When
/// `inMatchCase` is true, emission is already inside an `hlcf.match` case
/// region; otherwise a fresh match (or equivalent CF) may be created.
/// `emissionState` is the match-wide path memo and emitter.
///
/// If "inMatchCase" is true, this designates success by invoking
/// hlcf.match.complete, and failure with hlcf.match.next, and is guaranteed to
/// produce a terminator. Otherwise, all scenarios fall through and no
/// terminator is added.
void StmtParser::emitCaseCluster(ArrayRef<MatchCaseEntry> caseEntries,
                                 PatternMatchBuilder &matchBuilder,
                                 PatternEmitState &emissionState,
                                 bool inMatchCase) {
  assert(caseEntries.size() > 1 &&
         "emitCaseCluster requires at least two cases");

  bool matchIsConcluding =
      llvm::any_of(caseEntries, [](const MatchCaseEntry &entry) {
        return entry.isConcluding;
      });

  // A trailing wildcard, or a constructor that locally completes coverage, is
  // the exclusive complement of the tested leading values. Emit it as the
  // else arm instead of redundantly testing the final constructor.
  ArrayRef<MatchCaseEntry> trailingComplement;
  bool dropComplementTest = false;
  ArrayRef<MatchCaseEntry> testedEntries = caseEntries;
  if (caseEntries.back().alwaysMatches(/*skipFirstCommand=*/false)) {
    trailingComplement = caseEntries.take_back();
    testedEntries = caseEntries.drop_back();
    assert(
        llvm::all_of(testedEntries,
                     [](const MatchCaseEntry &e) {
                       return e.alwaysMatches(/*skipFirstCommand=*/true);
                     }) &&
        "trailing catch-all requires tested cases with no residual patterns");
  } else if (caseEntries.back().isConcluding) {
    SpellingOrEnumCase complementTest =
        SpellingOrEnumCase::getLeadingTest(caseEntries.back());
    size_t complementStart = caseEntries.size() - 1;
    while (complementStart != 0 &&
           SpellingOrEnumCase::getLeadingTest(
               caseEntries[complementStart - 1]) == complementTest)
      --complementStart;

    // Only fold a contiguous trailing cluster. A repeated earlier test would
    // also belong in the complement arm and requires general regrouping.
    bool testOccursEarlier = llvm::any_of(
        caseEntries.take_front(complementStart),
        [&](const MatchCaseEntry &entry) {
          return SpellingOrEnumCase::getLeadingTest(entry) == complementTest;
        });
    if (!testOccursEarlier && complementStart != 0) {
      trailingComplement = caseEntries.drop_front(complementStart);
      testedEntries = caseEntries.take_front(complementStart);
      dropComplementTest = true;
    }
  }
  assert(!testedEntries.empty() &&
         "cluster must contain at least one tested case");

  // This is either an enum tag test or a literal equality test.  Either way,
  // materialize the subject expression, and if this is an enum test,
  // materialize the tag value.
  IREmitter testEmitter(*curDeclScope, builder, getRaiseContext());
  const PatternCommand *command = testedEntries.front().commandList.front();
  auto value = emissionState.emitTestableValue(testEmitter, command);
  if (!value)
    return;
  if (testEmitter.builder)
    builder = *testEmitter.builder;

  // We have some collection of cases that share a leading test.  We may have
  // multiple entries for the same cluster, and they may not be next to each
  // other, for example:
  //   case .none, 4: body1
  //   case .some(x), 9: body2
  //   case .none, 5: body3
  //
  // If we have exclusive entries, it is safe to reorder to test the tag once:
  //   case .none, _:
  //     case _, 4: body1
  //     case _, 5: body3
  //   case .some(x), 9: body2
  SmallVector<std::pair<SpellingOrEnumCase, MatchCaseEntry>, 8> orderedCases;
  orderedCases.reserve(testedEntries.size());
  for (const MatchCaseEntry &entry : testedEntries)
    orderedCases.emplace_back(SpellingOrEnumCase::getLeadingTest(entry), entry);
  llvm::stable_sort(orderedCases, [](const auto &a, const auto &b) {
    return a.first < b.first;
  });

  size_t numClusters = 1;
  for (size_t i = 1, e = orderedCases.size(); i != e; ++i)
    if (orderedCases[i].first != orderedCases[i - 1].first)
      ++numClusters;

  // Emit an elif tree that tests each leading value once (`numClusters` arms).

  // `__eq__` of the shared subject or discriminant against this case's expected
  // value, as an i1 for `hlcf.if`.
  auto emitEqCond = [&](const PatternCommand *command) -> SRValue {
    IREmitter emitter(*curDeclScope, builder, getRaiseContext());
    RValue matchesR = emissionState.emitTestForValue(emitter, command, value);
    SRValue matches = emitter.emitSRValue({AnyValue(matchesR), command->expr},
                                          EC_BoolCondition);
    if (emitter.builder)
      builder = *emitter.builder;
    return matches;
  };

  Value firstCond = emitEqCond(orderedCases.front().second.commandList.front());
  if (!firstCond)
    return;

  Location loc = emissionState.matchLocation;
  assert(numClusters >= 1 && "cluster must have at least one leading value");
  HLCF::IfOp ifOp = HLCF::IfOp::create(builder, loc, TypeRange(), firstCond,
                                       (numClusters - 1) * 2);

  // One then-region per distinct leading value. The first condition is the
  // elif operand; each later value adds a cond region and a then region.
  size_t arm = 0;
  for (size_t i = 0, e = orderedCases.size(); i != e; ++arm) {
    size_t groupEnd = i + 1;
    while (groupEnd != e &&
           orderedCases[groupEnd].first == orderedCases[i].first)
      ++groupEnd;

    const MatchCaseEntry &groupFront = orderedCases[i].second;

    // Later arms emit their condition into an elif cond region.
    if (arm != 0) {
      builder.setInsertionPointToStart(
          &ifOp.getElifRegions()[(arm - 1) * 2].emplaceBlock());
      SRValue cond = emitEqCond(groupFront.commandList.front());
      if (!cond)
        return;

      auto condLoc = translateLocation(groupFront.patternExpr->getLoc());
      HLCF::IfElifCondYieldOp::create(builder, condLoc, cond, ValueRange());
    }

    // The first body goes in the "then" region; later bodies are elif then
    // regions.
    if (arm == 0) {
      builder.setInsertionPointToStart(&ifOp.getThenRegion().emplaceBlock());
    } else {
      builder.setInsertionPointToStart(
          &ifOp.getElifRegions()[(arm - 1) * 2 + 1].emplaceBlock());
    }

    // Emit the residual commands for every case that shares this leading
    // value (the leading test is already handled by this elif arm).
    SmallVector<MatchCaseEntry, 4> residuals;
    for (size_t j = i; j != groupEnd; ++j) {
      MatchCaseEntry subCaseEntry = orderedCases[j].second;
      subCaseEntry.commandList =
          matchBuilder.internResidualCommandList(subCaseEntry.commandList);
      residuals.push_back(subCaseEntry);
    }

    matchBuilder.markResidualConcludingCase(
        residuals, emissionState.rootPath,
        orderedCases[i].second.patternExpr->getLoc());

    auto caseEmissionState = emissionState;
    emitCases(residuals, matchBuilder, caseEmissionState,
              /*inMatchCase*/ inMatchCase);

    // Emit cases will emit a terminator if inMatchCase is true but unreachable
    // arm may already have terminated this block with `hlcf.unreachable`. Only
    // insert the yield if needed.
    if (!builder.getInsertionBlock()->mightHaveTerminator())
      HLCF::YieldOp::create(builder, loc);

    i = groupEnd;
  }
  assert(arm == numClusters && "arm count must match numClusters");

  // Else is the trailing `_` (exclusive complement) when present; otherwise
  // fall through / match.next — or unreachable when coverage already concluded.
  builder.setInsertionPointToStart(&ifOp.getElseRegion().emplaceBlock());
  if (!trailingComplement.empty()) {
    SmallVector<MatchCaseEntry, 4> complementCases;
    complementCases.reserve(trailingComplement.size());
    for (MatchCaseEntry complement : trailingComplement) {
      if (dropComplementTest)
        complement.commandList =
            matchBuilder.internResidualCommandList(complement.commandList);
      complementCases.push_back(complement);
    }
    matchBuilder.markResidualConcludingCase(
        complementCases, emissionState.rootPath,
        trailingComplement.front().patternExpr->getLoc());
    auto caseEmissionState = emissionState;
    emitCases(complementCases, matchBuilder, caseEmissionState,
              /*inMatchCase*/ inMatchCase);
    if (!builder.getInsertionBlock()->mightHaveTerminator())
      HLCF::YieldOp::create(builder, loc);
  } else if (matchIsConcluding) {
    HLCF::UnreachableOp::create(builder, loc);
  } else {
    HLCF::YieldOp::create(builder, loc);
  }
  builder.setInsertionPointAfter(ifOp);
  // Elif is not a terminator: even when every arm MatchCompletes (including a
  // trailing catch-all else), the enclosing match case still needs one —
  // unless this cluster already concluded the subject.
  if (inMatchCase) {
    if (matchIsConcluding)
      HLCF::UnreachableOp::create(builder, loc);
    else
      HLCF::MatchNextOp::create(builder, loc);
  }
}

/// Emit a non-empty list of match case entries as a nested tree of matches,
/// e.g. using `hlcf.match`. Each entry's command list is tested in its own case
/// region; the match else is a no-op fallthrough. `emissionState` is shared
/// across the cases so path projections are memoized for the whole match.
///
/// If "inMatchCase" is true, this designates success by invoking
/// hlcf.match.complete, and failure with hlcf.match.next, and is guaranteed to
/// produce a terminator. Otherwise, all scenarios fall through and no
/// terminator is added.
void StmtParser::emitCases(ArrayRef<MatchCaseEntry> caseEntries,
                           PatternMatchBuilder &matchBuilder,
                           PatternEmitState &emissionState, bool inMatchCase) {
  assert(!caseEntries.empty() && "emitCases requires a non-empty list");

  // If any case completes subject coverage, the match has no live fallthrough.
  bool matchIsConcluding =
      llvm::any_of(caseEntries, [](const MatchCaseEntry &entry) {
        return entry.isConcluding;
      });

  // This emits a case body at the current insertion point, handling the case
  // guard (if present).  Any bindings must be installed and any preconditions
  // checked.  If `inMatchCase` is true, we are emitting the body of a match
  // case, otherwise we are emitting at top level.  If `needsScope` is true,
  // open a fresh child scope for the body (and any pattern bindings already
  // installed by the caller should set this false so they stay visible).
  //
  // Unreachable cases still parse/emit their body so errors inside it are
  // diagnosed, then the region is replaced with `hlcf.match.next`.
  auto emitCaseBody = [&](const MatchCaseEntry &caseEntry, bool inMatchCase,
                          bool needsScope = true) {
    Region *caseRegion = builder.getInsertionBlock()->getParent();

    DebugInfo::DIBuilder::ScopeGuard scopeGuard;
    llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
    if (needsScope)
      pushChildScope(scopeGuard, keepDecl);

    auto emitBody = [&]() {
      // Change the parser cursor to the start of the case body so we can parse
      // the right text. Use parseSuite (not parseLocalScopeSuite) so the body
      // shares the case scope above — pattern bindings remain visible.
      caseEntry.caseCursor.restore(getLexer());
      (void)parseSuite(caseEntry.caseIndent);
    };

    // If a guard is present: `if guard { yield } else { match.next }` so
    // a failing guard advances to the next case and a passing one
    // continues into the case body below.
    bool bodyEmittedIntoGuardThen = false;
    if (caseEntry.guardExpr) {
      auto guardLoc = translateLocation(caseEntry.guardExpr->getLoc());
      IREmitter emitter = getEmitter();
      LIT::AccessScopeOp accessScope;
      // The next case can reuse tests of the subject if this guard fails.
      // Keep those tests valid without restricting the selected case body.
      if (auto refType =
              dyn_cast<RefType>(emissionState.rootSubject.getType())) {
        TypedAttr origin = refType.getOrigin();
        Type boolType =
            SIMDType::get(builder.getContext(), 1, KGENDType::kBool);
        accessScope =
            LIT::AccessScopeOp::create(builder, guardLoc, TypeRange{boolType},
                                       ArrayRef<TypedAttr>{origin});
        emitter.builder->setInsertionPointToStart(
            &accessScope.getBody().emplaceBlock());
      }
      RValue guardRVal =
          emitter.emitExprScalarBool(caseEntry.guardExpr, EC_BoolCondition);
      Value guardVal = emitter.emitSRValue(
          {AnyValue(guardRVal), caseEntry.guardExpr}, EC_BoolCondition);
      if (accessScope) {
        if (guardVal) {
          LIT::AccessYieldOp::create(*emitter.builder, guardLoc,
                                     ValueRange{guardVal});
          guardVal = accessScope.getResult(0);
        } else {
          accessScope.erase();
        }
      }
      if (guardVal) {
        HLCF::IfOp::create(
            builder, guardLoc, TypeRange{}, guardVal,
            [&]() -> LogicalResult {
              // If at the top level, emit the body into the "then" block.
              if (!inMatchCase)
                emitBody();
              HLCF::YieldOp::create(builder, guardLoc);
              return success();
            },
            [&]() -> LogicalResult {
              // Failure in a match case does a hlcf.match.next, but failure at
              // top-level just falls through.
              if (inMatchCase)
                HLCF::MatchNextOp::create(builder, guardLoc);
              else
                HLCF::YieldOp::create(builder, guardLoc);
              return success();
            });
      }
      // At top level the body was emitted into the guard's then block.
      bodyEmittedIntoGuardThen = !inMatchCase;
    }

    if (!bodyEmittedIntoGuardThen) {
      emitBody();

      // Signal completion if in a match case.
      if (inMatchCase) {
        auto caseLoc = translateLocation(caseEntry.patternExpr->getLoc());
        HLCF::MatchCompleteOp::create(builder, caseLoc);
      }
    }

    // A covered case never matches. In a match, values that miss earlier cases
    // still reach it, so pass them on; at top level, earlier cases cover every
    // value.
    if (caseEntry.isUnreachable) {
      auto caseLoc = translateLocation(caseEntry.patternExpr->getLoc());
      LIT::markRegionUnreachable(caseRegion, caseLoc, getRaiseContext());
      if (inMatchCase) {
        Operation *unreachable = caseRegion->front().getTerminator();
        OpBuilder nextBuilder(unreachable);
        HLCF::MatchNextOp::create(nextBuilder, caseLoc);
        unreachable->erase();
      }
    }
  };

  // Or-patterns materialize aggregate bindings while emitting commands, before
  // the guarded binding can borrow its value.
  auto borrowSubjectForGuard =
      [&](PatternEmitState &caseEmissionState,
          const MatchCaseEntry &caseEntry) -> LogicalResult {
    // Nothing to do if there is no guard or the subject is already not an
    // RValue.
    if (!caseEntry.guardExpr || !caseEmissionState.rootSubject.getIfRValue())
      return success();
    // Or-patterns materialize their shared bindings while emitting commands,
    // before normal binding materialization has a chance to borrow them.
    if (!llvm::any_of(caseEntry.commandList, [](const PatternCommand *command) {
          return command->kind == PatternCommand::Or &&
                 command->hasVarBinding();
        }))
      return success();

    // Otherwise, we need to borrow the subject for the guard.
    BValue subjectBVal = getEmitter().emitBValue(
        {caseEmissionState.rootSubject, caseEntry.patternExpr},
        EC_MatchSubject);
    if (!subjectBVal)
      return failure();
    caseEmissionState.rootSubject = subjectBVal;
    caseEmissionState.pathValues.clear();
    return success();
  };

  // Bindings are visible to the guard, but a rejected guard must leave the
  // subject intact for subsequent cases, even when this cluster has one case.
  auto getBindingMode = [](const MatchCaseEntry &entry) {
    return entry.guardExpr ? PatternBindingMode::Borrow
                           : PatternBindingMode::Consume;
  };

  // A single case with no pattern tests needs no match operation. Emit any
  // bindings and its body directly into the enclosing block.
  if (caseEntries.size() == 1 &&
      llvm::all_of(caseEntries.front().commandList,
                   [](const PatternCommand *command) {
                     return command->kind == PatternCommand::Bind;
                   })) {
    const MatchCaseEntry &caseEntry = caseEntries.front();
    SmallVector<PatternBoundName> bindings;
    if (failed(emissionState.emitCommands(builder, caseEntry.commandList,
                                          bindings)))
      return;

    DebugInfo::DIBuilder::ScopeGuard scopeGuard;
    llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
    pushChildScope(scopeGuard, keepDecl);
    if (failed(materializePatternBindings(emissionState, bindings,
                                          getBindingMode(caseEntry))))
      return;

    emitCaseBody(caseEntry, inMatchCase, /*needsScope=*/false);
    return;
  }

  // Given a non-empty block of cases, check to see if any of them cluster by
  // the first command in the command list.  For example the first two
  // cases in cluster here:  "case (4, _); case (5, _); case (_, 4):". Divide
  // the cases up into clusters.
  SmallVector<size_t, 4> clusterSizes;
  {
    auto tmpCaseEntries = caseEntries;
    while (!tmpCaseEntries.empty()) {
      size_t clusterSize = findClusterSize(tmpCaseEntries);
      clusterSizes.push_back(clusterSize);
      tmpCaseEntries = tmpCaseEntries.drop_front(clusterSize);
    }
  }

  // If all of the cases are a cluster, emit them together.
  if (caseEntries.size() > 1 && clusterSizes.size() == 1) {
    emitCaseCluster(caseEntries, matchBuilder, emissionState,
                    /*inMatchCase*/ inMatchCase);
    return;
  }

  // Emit as one `hlcf.match` where each match case is a cluster that needs to
  // be tested. Each match case tests its patterns (and optional guard), runs
  // the body on success via `hlcf.match.complete`, or advances with
  // `hlcf.match.next` on failure.
  auto matchOp =
      HLCF::MatchOp::create(builder, emissionState.matchLocation, TypeRange(),
                            /*caseRegionsCount=*/clusterSizes.size());
  matchOp.getElseRegion().emplaceBlock();

  for (auto [matchCaseIdx, clusterSize] : llvm::enumerate(clusterSizes)) {
    auto &region = matchOp.getCaseRegions()[matchCaseIdx];
    builder.setInsertionPointToStart(&region.emplaceBlock());

    // Code in this case can reuse state within itself, but not across cases.
    PatternEmitState caseEmissionState = emissionState;

    // We are going to handle some cluster of cases.
    ArrayRef<MatchCaseEntry> thisCluster = caseEntries.take_front(clusterSize);
    caseEntries = caseEntries.drop_front(clusterSize);

    // If the cluster has more than one entry, emit the cluster together to
    // share case guards and diagnose situations with overlapping or
    // non-exhaustive clusters.
    if (thisCluster.size() > 1) {
      emitCaseCluster(thisCluster, matchBuilder, caseEmissionState,
                      /*inMatchCase*/ true);
      continue;
    }

    auto &caseEntry = thisCluster.front();
    SmallVector<PatternBoundName> bindings;
    if (failed(borrowSubjectForGuard(caseEmissionState, caseEntry)))
      continue;
    if (failed(caseEmissionState.emitCommands(builder, caseEntry.commandList,
                                              bindings)))
      continue;

    DebugInfo::DIBuilder::ScopeGuard scopeGuard;
    llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
    pushChildScope(scopeGuard, keepDecl);

    // On failure, treat like a pattern emission error so later cases/statements
    // still parse (recovery), rather than aborting the whole match.
    if (failed(materializePatternBindings(caseEmissionState, bindings,
                                          getBindingMode(caseEntry))))
      continue;

    // Emit the pattern guard and body of the case. Scope already opened above
    // so pattern bindings remain visible in the body.
    emitCaseBody(caseEntry, /*inMatchCase*/ true, /*needsScope=*/false);
  }

  // Failure advances the enclosing match or falls through at top level.
  // Exhaustive matches cannot reach the else region.
  builder.setInsertionPointToStart(&matchOp.getElseRegion().front());
  if (matchIsConcluding)
    HLCF::UnreachableOp::create(builder, emissionState.matchLocation);
  else if (inMatchCase)
    HLCF::MatchNextOp::create(builder, emissionState.matchLocation);
  else
    HLCF::YieldOp::create(builder, emissionState.matchLocation);
  builder.setInsertionPointAfter(matchOp);

  // A successful nested match completes the enclosing case.
  if (inMatchCase)
    HLCF::MatchCompleteOp::create(builder, emissionState.matchLocation);
}

/// for_stmt ::=  "for" target_list "in" starred_list ":" suite
///              ["else" ":" suite]
ParseResult StmtParser::parseForStmt(LexerCursor startCursor,
                                     size_t curIndent) {
  SMLoc forLoc;
  ExprNode *targetExpr = nullptr;
  ExprNode *seqExpr = nullptr;
  if (parseForTargetAndSequence(curIndent, forLoc, targetExpr, seqExpr))
    return failure();

  // We will be moving the builder into sub-regions that are created, make sure
  // we end up after it when this is done.
  llvm::SaveAndRestore builderSaver(builder);

  // Otherwise, this is a dynamic for stmt.
  auto forStmt = emitForStmt(
      forLoc, targetExpr, seqExpr,
      [&]() -> LogicalResult { return parseSuite(curIndent); },
      [&]() { skipUntilIndentation(curIndent); });

  if (!forStmt) {
    // If the error happened in the loop body, we stop parsing completely.
    // If the error happened in the for statement, report it and keep gathering
    // more errors from the parent suite
    return failure(forStmt.hasErrorInLoopBody());
  }

  LIT::LoopOp loopOp = forStmt.getLoopOp();

  // The 'else' block is executed only when the condition check fails.
  if (isTokenInCurrentStatement(curIndent, /*allowSameIndent=*/true) &&
      consumeIf(Token::kw_else)) {
    builder.setInsertionPointToStart(&loopOp.getElseRegion().front());
    if (parseToken(Token::colon, "expected ':' after else") ||
        parseLocalScopeSuite(curIndent))
      return failure();
  }

  return success();
}

// This emits the pattern for a 'for' loop, calling the specified 'bodyFn'
// closure on success when in the scope of the loop, and the specified
// 'errorFn' if there is a semantic error with the sequence expression or
// target.
// Return a struct with parsed ForOp or error kind to either abort parsing of
// the parent suite or keep parsing it to get more errors.
LoopResult StmtParser::emitForStmt(SMLoc forLoc, ExprNode *targetExpr,
                                   ExprNode *seqExpr,
                                   std::function<LogicalResult()> bodyFn,
                                   std::function<void()> errorFn) {
  // We will be moving the builder into sub-regions that are created, make sure
  // we end up after it when this is done.
  llvm::SaveAndRestore builderSaver(builder);

  Location forLocation = translateLocation(forLoc);

  // If there is a failure before we parse the for loop body, we still want to
  // call the parser on it so that it builds an ASTDecl node and adds the for
  // loop VarDecl to the lookup path.  Otherwise, we will get spurious “use of
  // unknown declaration” errors on it besides whatever error is raised while
  // processing the loop header.
  auto skipBodyOnFailure = llvm::scope_exit([&]() {
    if (errorFn)
      errorFn();
  });

  // We desugar
  //
  //   for e in iterable:
  //     <BODY>
  //
  // into:
  //   var $ITER = iterable.__iter__()
  //   while True:
  //       ref e / var e
  //       try:
  //           e = $ITER.__next__()
  //       except:
  //           break
  //       <BODY>
  //
  // or:
  //   var $ITER = iterable.__iter__()
  //   while $ITER.__has_next__():
  //       ref e = $ITER.__next__()
  //       <BODY>
  auto prefixEmitter = getEmitter();

  // Emit the expression for the iterable.
  ASTExprAnd<AnyValue> loadedSeq = {
      prefixEmitter.emitExpr(seqExpr, EC_ForIterator), seqExpr};
  if (!loadedSeq.ir)
    return LoopResult(LoopResult::ErrorKind::inLoopStmt);

  // Get an iterator into the iterable by emitting a call to `__iter__`.
  VarDeclOp iterVar =
      prefixEmitter.emitVarDecl("$ITER", UnresolvedType::get(getContext()),
                                forLocation, VarDeclKind::Synthesized);
  ExprDest rangeDest(iterVar, EC_ForIterator);
  if (!prefixEmitter.emitNamedMethodCall(
          "__iter__", CallOperands(CallSyntax::kMethodCall, seqExpr,
                                   std::move(rangeDest), {{loadedSeq}})))
    return LoopResult(LoopResult::ErrorKind::inLoopStmt);

  // Emit the call to __next__.  Start by checking that the iterator provides
  // __next__ so we generate a nicer error message than "next not found".
  ASTType iterType = iterVar.getType().getElementType();
  if (!shared.typeHasMember(iterType, "__next__", seqExpr->getLoc())) {
    auto diag = emitError(seqExpr->getLoc());
    diag << iterType
         << " does not conform to 'Iterable'; add conformance to use in a "
            "'for' loop"
         << seqExpr->getRange();
    diag.attachNote(seqExpr->getLoc())
        << "to conform to 'Iterable', add it to the struct declaration: "
           "'struct Foo(Iterable):'";
    return LoopResult(LoopResult::ErrorKind::inLoopStmt);
  }

  // Create the LoopOp, and give it a noop 'else' region.
  auto loopOp = LIT::LoopOp::create(builder, forLocation);
  (void)builder.createBlock(&loopOp.getElseRegion());
  LIT::LoopYieldOp::create(builder, forLocation);

  // Create the body. Add Target element to the continue block by calling next
  // method. Emit the result into an implicitly declared variable at the current
  // scope.
  builder.createBlock(&loopOp.getBodyRegion());

  // Push a new local variable scope for the subsequent body.
  DebugInfo::DIBuilder::ScopeGuard scopeGuard;
  llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
  pushChildScope(scopeGuard, keepDecl);
  {
    // A throwing __next__ terminates the loop through its error path.
    RaiseContext loopRaiseContext = RaiseContext::getForLoopIteratorContext();
    llvm::SaveAndRestore raiseContextSaver(curRaiseContext, &loopRaiseContext);
    auto loopEmitter = getEmitter();

    // The target for the __next call  will synthesize the VarDeclOp from the
    // inferred result type, which will be in scope for the body that we will
    // parse.
    ExprDest indvarDest(targetExpr, EC_ForIterator);
    // Lexically scope the indvarDest as a 'bind' pattern like an 'imm' arg.
    indvarDest.setPatternDecl({PatternDeclKind::kBind, /*isExplicit=*/false});

    if (!loopEmitter.emitNamedMethodCall(
            "__next__", CallOperands(CallSyntax::kMethodCall, seqExpr,
                                     std::move(indvarDest),
                                     {{MLValue(iterVar), seqExpr}}))) {
      return LoopResult(LoopResult::ErrorKind::inLoopStmt);
    }
    builder = *loopEmitter.builder;
  }

  // We're parsing the body at this point, tell the caller not to skip it.
  skipBodyOnFailure.release();

  // Parse the body of the for loop, using the callback.
  if (failed(bodyFn()))
    return LoopResult(LoopResult::ErrorKind::inLoopBody);
  LIT::LoopContinueOp::create(builder, forLocation);
  return LoopResult(loopOp);
}

// FIXME: This needs to parse this as a target expression and then handle it
// like a destructuring pattern.
static StringAttr decodeTarget(ExprNode *targetExpr, SharedState &shared) {
  StringRef name;
  if (targetExpr->kind == ExprNode::kDiscardLiteral)
    name = "_";
  else if (auto dre = dyn_cast<DeclRefNode>(targetExpr))
    name = dre->spelling;
  else {
    shared.emitError(
        targetExpr->getLoc(),
        "'for' loop variables must be identifiers; use a valid name");
    return {};
  }
  return StringAttr::get(shared.getContext(), name);
}

ParseResult StmtParser::parseComptimeFor(size_t curIndent, SMLoc forLoc,
                                         ExprNode *targetExpr,
                                         ExprNode *seqExpr) {
  Location forLocation = translateLocation(forLoc);
  ASTDecl &scope = getParentDecl();

  // All expressions we need are emitted into the param domain.
  IREmitter emitter = getParamEmitter(EC_ForIterator);

  // On any semantic failure, skip the body for better error recovery.
  auto skipBodyOnFailure =
      llvm::scope_exit([&]() { skipUntilIndentation(curIndent); });

  // For loops generally desugar into:
  //   var it = iterable.__iter__()
  //   while True:
  //       var e =
  //          try:
  //              yield it.__next__()  # Throws StopIteration if no more
  //              elements.
  //          except StopIteration:
  //              lit.loop.break.else
  //       <BODY>
  // We capture the "it" expression as a PValue and the "__next__" callees so we
  // can iterate the value in the elaborator.  However, the elaborator struggles
  // with 'mut' arguments and exceptions, so we use paramfor_has_next,
  // paramfor_next_iter, and paramfor_next_value functions to 'functional'ize.
  //
  // Parameter for loops are desugared into:
  //   hlcf.comptime.for 'it', initial=iterable.__iter__(),
  //      has_next=..., get_next=... {
  //       comptime if it.has_next():
  //         # Logically: alias e = it.__next__()
  //         alias e = paramfor_next_value(it)
  //         <BODY>
  //       else:
  //          comptime.for.else
  //
  // The elaborator instantiates the body of the loop N times with different
  // versions of the iterator.

  // Emit the sequence and call __iter__ on it.
  AnyValue seqValue = emitter.emitExprCValue(seqExpr, EC_ComptimeForSeq);
  if (!seqValue)
    return failure();
  PValue initialIterVal = emitter.emitPValue(
      {emitter.emitNamedMethodCall(
           "__iter__", CallOperands(CallSyntax::kMethodCall, seqExpr,
                                    EC_ForIterator, {{seqValue, seqExpr}})),
       seqExpr},
      EC_ForIterator);
  if (!initialIterVal)
    return failure();

  ASTType iterType = initialIterVal.getRValueType();

  // Resolve the paramfor_next_iter(iterator) and paramfor_next_value(iterator)
  // functions.
  auto getMutFnWrapper = [&](StringRef name) -> PValue {
    // Bind the sequence initial value to the parameter for iterator generator.
    // Start by looking up the builtin generator.
    ArrayRef<ASTDecl *> paramForImpl = shared.getBuiltinFunction(
        scope, {"std", "builtin", "_stubs"}, name, forLoc);
    if (paramForImpl.empty())
      return {};

    // Resolve the overload with the sequence's type. This succeeds if the
    // iterator type is currently supported.
    ParamBindings bindings(scope, seqExpr);
    bindings.add(seqExpr, PValue(iterType));
    // We use paramfor_next_iter as a wrapper because the elaborator doesn't
    // have a strong enough memory model to handle "mut" arguments to next.
    OverloadSet call(name, paramForImpl, std::move(bindings),
                     CallSyntax::kDirectCall);
    PValue literal = call.getDirectSymbol(/*expectedType=*/{},
                                          emitter.deferredTypingContext);
    // Must resolved to a function literal. Extract the literal target.
    return sugarCast<FnLiteralTypeGeneratorType>(literal.getType())
        .getFuncSymbolAttr();
  };

  PValue hasNext = getMutFnWrapper("paramfor_has_next");
  if (!hasNext)
    return failure();
  PValue getNextIter = getMutFnWrapper("paramfor_next_iter");
  if (!getNextIter)
    return failure();
  PValue getNextValue = getMutFnWrapper("paramfor_next_value");
  if (!getNextValue)
    return failure();

  // Build the iterator value parameter.
  auto iterDecl = ParamDeclAttr::get(scope.mangleParamName("iter"), iterType);

  // Create the loop and parse the body into it.
  auto paramFor = HLCF::ComptimeForOp::create(
      builder, forLocation, initialIterVal, hasNext, getNextIter, iterDecl);

  builder.createBlock(&paramFor.getBody());

  // The entry to the body should be a check for the end of sequence:
  //  comptime if !iter.has_next(). Emit the condition as a parameter
  // expression.
  auto iterValue = PValue(ParamDeclRefAttr::get(iterDecl));
  CValue hasNextRes = emitter.emitIndirectCall(
      hasNext, CallOperands(CallSyntax::kMethodCall, seqExpr, EC_ForIterator,
                            {{iterValue, seqExpr}}));
  auto hasNextBool =
      emitter.emitScalarBool({hasNextRes, seqExpr}, EC_ForIterator);
  if (!hasNextBool)
    return failure();
  assert(hasNextBool.getIfPValue() && "expected PValue in param context");

  // Then binds the induction variable and runs the suite; else exits the loop
  // when the iterator is exhausted.
  auto comptimeIf = HLCF::ComptimeIfOp::create(
      builder, forLocation, TypeRange{}, hasNextBool.getIfPValue(),
      [&]() -> LogicalResult {
        // Extract the next element and bind it to the target.
        auto nextValue = emitter.emitIndirectCall(
            getNextValue, CallOperands(CallSyntax::kDirectCall, seqExpr,
                                       EC_ForIterator, {{iterValue, seqExpr}}));
        if (!nextValue)
          return failure();
        assert(nextValue.getIfPValue() && "expected PValue in param context");

        // Everything resolved, so we'll be able to parse the body, don't skip
        // it.
        skipBodyOnFailure.release();

        // Create a scope for the induction variable bindings.
        DebugInfo::DIBuilder::ScopeGuard scopeGuard;
        llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
        pushChildScope(scopeGuard, keepDecl);

        IREmitter thenEmitter = getParamEmitter(EC_ForIterator);
        if (failed(thenEmitter.emitDestructuringPValue(nextValue.getIfPValue(),
                                                       targetExpr)))
          return failure();

        if (parseSuite(curIndent))
          return failure();
        HLCF::ComptimeForContinueOp::create(builder, forLocation);
        return success();
      },
      [&]() -> LogicalResult {
        HLCF::ComptimeForGotoElseOp::create(builder, forLocation);
        return success();
      });
  if (!comptimeIf)
    return failure();
  // We always continue or goto-else from the arms of the comptime.if.
  UnreachableOp::create(builder, forLocation);

  // Parse the else region if present.
  builder.createBlock(&paramFor.getElseRegion());
  // The 'else' block is executed only when the condition check fails.
  if (isTokenInCurrentStatement(curIndent, /*allowSameIndent=*/true) &&
      consumeIf(Token::kw_else)) {
    if (parseToken(Token::colon, "expected ':' after else") ||
        parseLocalScopeSuite(curIndent))
      return failure();
  }
  HLCF::ComptimeYieldOp::create(builder, forLocation);

  // Advance the insertion point.
  builder.setInsertionPointAfter(paramFor);
  return success();
}

/// Finish a try with synthetic handlers that forward errors without merging
/// their types. For example, given distinct error types E0 and E1:
///
/// ```
/// try:
///     try:
///         if failed:
///             raise E0()
///         raise E1()
///     finally:
///         cleanup()
/// except E0:
///     recover_e0()
/// except E1:
///     recover_e1()
/// ```
///
/// The inner try gets one synthetic handler for each error slot. Its E0
/// handler forwards E0 and its E1 handler forwards E1, with cleanup running
/// before either error reaches the outer try. A single catch-all handler
/// would require a common type and could erase the distinction the outer
/// handlers rely on. The same forwarding is used for the synthetic try
/// around a raising finally clause.
///
/// If the body cannot raise, its synthetic handler is unreachable. It must
/// not introduce a default Error that the surrounding context would then
/// have to handle or convert.
TryOp StmtParser::emitErrorForwardingHandlers(TryOp tryOp,
                                              RaiseContext &tryContext,
                                              SMLoc sourceLoc) {
  auto emitter = getEmitter();
  auto slots = tryContext.selectForwardingHandlers(emitter);
  Location loc = tryOp.getLoc();

  // The number of forwarding handlers is only known after emitting the body.
  // Keep the original operation when its single handler region is enough.
  if (slots.size() > 1) {
    builder.setInsertionPoint(tryOp);
    auto replacement = TryOp::create(builder, loc, TypeRange{}, StringAttr{},
                                     tryOp.getSuppressWarnings(), slots.size());
    replacement.getTryRegion().takeBody(tryOp.getTryRegion());
    replacement.getElseRegion().takeBody(tryOp.getElseRegion());
    replacement.getFinallyRegion().takeBody(tryOp.getFinallyRegion());
    tryOp.erase();
    tryOp = replacement;
  }

  if (slots.empty()) {
    builder.createBlock(&tryOp.getExceptRegion());
    UnreachableOp::create(builder, loc);
  } else {
    auto &outerContext = *getRaiseContext();
    for (auto [index, slot] : llvm::enumerate(slots)) {
      builder.createBlock(&tryOp.getExceptRegion(index));
      auto handlerEmitter = getEmitter();
      MLValue outerSlot = outerContext.getOrCreateErrorSlot(
          handlerEmitter, slot.getRValueType(), loc);
      SyntheticNode source(sourceLoc);
      ExprDest dest(outerSlot, EC_RaiseValue);
      (void)handlerEmitter.emitResult(MRValue(slot), &source, dest);
      auto raiseOp = RaiseOp::create(builder, loc);
      outerContext.recordRaiseSite(outerSlot, raiseOp, tryOp, sourceLoc);
      TryYieldOp::create(builder, loc);
    }
  }
  builder.setInsertionPointAfter(tryOp);
  return tryOp;
}

/// The finally block executes whenever control flow leaves any of the other
/// regions of a `try`, whether through a yield, return, or raise. Its overall
/// control flow effect takes precedence over how control flow left the other
/// `try` regions originally.
///
/// This is conceptually implemented by branching before said exits to the
/// finally region, and when yielding from the finally region, branch back to
/// where control was before.
///
/// However, this means that the finally region can conditionally overwrite an
/// error slot and then choose not to raise, causing this issue:
///
/// ```
/// def raising_finally():
///     try:
///         raise Error() # initializes %__error__, then branch to 'finally'
///     finally:
///         # conservatively destroy %__error__ before the raising call
///         might_raise()
///         # if the call didn't raise, branch back to where we were in 'try',
///         # but now we have an error return with an uninitialized %__error__!
/// ```
///
/// Thus, the error slot in the finally region cannot alias the one used in the
/// other regions, because it might conditionally overwrite it while it still
/// needs to be used. Fix this by rewriting the above into:
///
/// ```
/// def raising_finally():
///     try:
///         raise Error()
///     finally:
///         try:
///             might_raise()
///         except:
///             raise
/// ```
ParseResult StmtParser::handleRaisingFinallyRegion(
    TryOp tryOp, SMLoc loc, function_ref<ParseResult()> populateFinallyBody) {
  if (tryOp.hasTrivialFinally())
    return success();

  // Without an outer error slot, there is no pending error to clobber.
  auto emitter = getEmitter();
  RaiseContext *raiseContext = emitter.getRaiseContext();
  if (!raiseContext)
    return populateFinallyBody();
  MLValue errSlot = raiseContext->getErrorSlot();
  if (!errSlot)
    return populateFinallyBody();

  // Isolate errors from the finally body until one actually escapes it.
  auto nestedTry =
      TryOp::create(builder, tryOp.getLoc(), /*suppressWarnings=*/true);

  // The wrapper has no cleanup or success-only work of its own.
  builder.createBlock(&nestedTry.getElseRegion());
  TryYieldOp::create(builder, tryOp.getLoc());
  builder.createBlock(&nestedTry.getFinallyRegion());
  TryYieldOp::create(builder, tryOp.getLoc());

  // Give the finally body its own error storage, then restore the enclosing
  // context so the synthetic handlers can forward errors to it.
  Block *tryBlock = builder.createBlock(&nestedTry.getTryRegion());
  RaiseContext nestedRaiseContext(nestedTry);
  {
    llvm::SaveAndRestore contextSaver(curRaiseContext, &nestedRaiseContext);
    if (populateFinallyBody())
      return failure();
  }
  builder.setInsertionPointToEnd(tryBlock);
  TryYieldOp::create(builder, tryOp.getLoc());

  // Forward each error type separately to the enclosing context. A raise
  // from finally supersedes the pending exit; normal completion leaves it
  // intact.
  emitErrorForwardingHandlers(nestedTry, nestedRaiseContext, loc);
  return success();
}

/// try_stmt ::= "try" ":" suite "except"
///              [expression "as" identifier | "as" identifier | expression]
///              ":" suite ["else" suite]
ParseResult StmtParser::parseTryStmt(size_t curIndent) {
  Token tryToken = consumeToken(Token::kw_try);
  SMLoc smLoc = tryToken.getLoc();
  Location loc = translateLocation(smLoc);

  if (parseToken(Token::colon, "expected ':' after 'try'"))
    return failure();

  // The initial scan records each handler location and header cursor, then
  // skips its suite. The final list routes raises in source order so that
  // `raise FirstError()` selects the first handler accepting `FirstError`.
  struct ExceptClause {
    SMLoc loc;
    LexerCursor headerCursor;
  };
  SmallVector<ExceptClause, 2> exceptClauses;

  // Record each handler before parsing the try body so lit.try has the right
  // number of regions. Their headers and bodies are parsed after the try body
  // has been emitted.
  LexerCursor afterHandlers;
  {
    Lexer subLexer(shared.diags, lexer.getCursor());
    ParserBase subParser(shared, subLexer);
    // Skip over the body of the try suite.
    size_t tryIndent = tryToken.getIndentation().value_or(curIndent);
    subParser.skipUntilIndentation(tryIndent);
    // Parse each 'except' region.
    SMLoc exceptLoc;
    while (subParser.getToken().getIndentation() == tryIndent &&
           subParser.consumeIf(Token::kw_except, &exceptLoc)) {
      ExceptClause clause;
      clause.loc = exceptLoc;
      clause.headerCursor = subParser.getLexer().getCursor();
      exceptClauses.push_back(clause);
      subParser.skipUntilIndentation(tryIndent);
    }
    afterHandlers = subParser.getLexer().getCursor();
  }

  // Restore the builder to its current insertion point after parsing.
  llvm::SaveAndRestore builderSaver(builder);

  // Create the lit.try operation.  It requires at least one except region, even
  // for try-finally.
  size_t numExceptRegions = exceptClauses.empty() ? 1 : exceptClauses.size();
  auto tryOp = TryOp::create(builder, loc, TypeRange{}, StringAttr{},
                             /*suppressWarnings=*/false, numExceptRegions);

  // Parse the body of the try suite. This will record information about all the
  // raising operations into tryContext.
  RaiseContext tryContext(tryOp);
  builder.createBlock(&tryOp.getTryRegion());
  {
    // We generally install a new RaiseContext for the try body, routing errors
    // through it before they are handled or propagated.
    //
    // However, a try-finally without an outer error destination cannot accept
    // raising operations: its synthetic except region is unreachable. As such,
    // we can't install a new RaiseContext for this 'try': doing so would cause
    // us to fail to diagnose invalid raises in the try/finally.
    RaiseContext *newRaiseContext = nullptr;
    if (getRaiseContext() || !exceptClauses.empty())
      newRaiseContext = &tryContext;
    llvm::SaveAndRestore contextSaver(curRaiseContext, newRaiseContext);
    if (parseLocalScopeSuite(curIndent))
      return failure();
  }
  TryYieldOp::create(builder, translateLocation(getToken().getLoc()));

  // This lambda handles construction of the finally region, sharing logic
  // between try/finally and try/except/finally.
  auto emitFinally = [&](bool hasFinally) -> ParseResult {
    builder.createBlock(&tryOp.getFinallyRegion());
    if (hasFinally) {
      if (handleRaisingFinallyRegion(tryOp, smLoc, [&] {
            if (parseToken(Token::colon, "expected ':' after 'finally'") ||
                parseLocalScopeSuite(curIndent))
              return failure();
            return mlir::success();
          }))
        return failure();
    }
    TryYieldOp::create(builder, loc);
    return success();
  };

  // If there are no except regions, this must be a try-finally block.
  if (exceptClauses.empty()) {
    SMLoc finallyLoc;
    if (!consumeIf(Token::kw_finally, &finallyLoc))
      return emitTokenError("expected 'except' or 'finally' block");
    tryOp = emitErrorForwardingHandlers(tryOp, tryContext, finallyLoc);

    // Stub the else region.
    builder.createBlock(&tryOp.getElseRegion());
    TryYieldOp::create(builder, loc);
    return emitFinally(/*hasFinally=*/true);
  }

  // We have a try/except with at least one except region and possibly a finally
  // and else block. Process each except clause, partition statically known
  // raised types in source order. Each raise branches directly to its selected
  // lit.try except region.
  for (auto [index, clause] : llvm::enumerate(exceptClauses)) {
    clause.headerCursor.restore(getLexer());

    // Accept `except:`, `except as binding:`, `except identifier:`, and
    // `except type as binding:`. Keep `__as` as a deprecated spelling while
    // parsing both forms through the same path.
    auto consumeExceptAs = [&]() {
      if (consumeIf(Token::kw_as))
        return true;
      SMLoc deprecatedLoc;
      if (!consumeIf(Token::kw___as, &deprecatedLoc))
        return false;
      shared.emitWarning(deprecatedLoc, "'__as' is deprecated; use 'as'")
          << FixIt::replaceToken(deprecatedLoc, "as");
      return true;
    };
    ExprNode *errorValueBinding = nullptr;
    ASTType requiredErrorType; // Null for a catch-all handler.
    if (consumeExceptAs()) {
      if (parseTargetListExpr(errorValueBinding, curIndent))
        return failure();
    } else if (getToken().isNot(Token::colon)) {
      ExprNode *typeOrBinding = nullptr;
      if (parseTargetListExpr(typeOrBinding, curIndent))
        return failure();

      // An explicit 'except a as b' binding makes 'a' unambiguously a type.
      if (consumeExceptAs()) {
        if (parseTargetListExpr(errorValueBinding, curIndent))
          return failure();
        requiredErrorType =
            getEmitter().emitExprType(typeOrBinding, TypeStrictness::kConcrete);
        if (!requiredErrorType)
          return failure();
      } else if (auto *declRef =
                     dyn_cast<DeclRefNode>(typeOrBinding->getWithoutParens())) {
        // Treat a bare name as a type only when it resolves unambiguously to a
        // struct declaration. Otherwise preserve the legacy binding spelling.
        // TODO: deprecate and remove "except e:" support.
        auto lookup = shared.lookupAndResolveDecl(
            declRef->spelling, declRef->getLoc(), *curDeclScope,
            /*searchParentScopes=*/true);
        if (lookup.isSuccess() && lookup.getIfSuccess().size() == 1)
          if (auto *structDecl =
                  dyn_cast<StructASTDecl>(lookup.getIfSuccess().front()))
            requiredErrorType = structDecl->getOp().bindReference(nullptr);
        if (!requiredErrorType)
          errorValueBinding = typeOrBinding;
      } else {
        // A non-name can only be a legacy binding without an explicit `__as`.
        errorValueBinding = typeOrBinding;
      }
    }
    if (parseToken(Token::colon, "expected ':' after 'except'"))
      return failure();

    // Find or create the error slot for this clause - it will either be of the
    // declared type, or it will be of the union of all raised types in the body
    // that aren't handled yet.  tryContext will reroute the raises in the try
    // body to this except handler.
    auto emitter = getEmitter();
    MLValue errorSlot;
    bool isReachable;
    if (requiredErrorType) {
      std::tie(errorSlot, isReachable) =
          tryContext.finalizeErrorSlotsForHandler(emitter, requiredErrorType,
                                                  index);
    } else {
      isReachable = !tryContext.getPendingErrorTypes().empty();
      errorSlot = tryContext.finalizeErrorSlots(
          emitter, /*requiredErrorType=*/{}, /*isSlotRequired=*/true);
      tryContext.selectCatchAllHandler(index);
    }
    VarDeclOp errorDecl = cast<VarDeclOp>(errorSlot.getDefiningOp());
    if (errorValueBinding)
      errorDecl->setLoc(translateLocation(errorValueBinding->getLoc()));
    if (!isReachable && (requiredErrorType || exceptClauses.size() > 1))
      emitWarning(clause.loc, "unreachable 'except' clause");

    // Now that we have the error slot set up, we can parse the except body.
    builder.createBlock(&tryOp.getExceptRegion(index));
    DebugInfo::DIBuilder::ScopeGuard scopeGuard;
    llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
    pushChildScope(scopeGuard, keepDecl);
    if (errorValueBinding) {
      if (StringAttr errorName = decodeTarget(errorValueBinding, shared)) {
        errorDecl.setName(errorName);
        errorDecl.setKind(VarDeclKind::Var);
        auto &decl = cast<VarASTDecl>(getDeclResolver().addFullyResolvedDecl(
            errorDecl.getOperation(), errorDecl.getNameAttr(),
            errorValueBinding->getLoc(), curDeclScope));
        getEmitter().shared.notifyListenerOnVariableDecl(
            decl, errorValueBinding->getLoc());
      }
    }

    // When parsing the except body, remember that this is the current
    // errorDecl. This allows "raise;" to reraise it.
    llvm::SaveAndRestore errorSaver(caughtErrorVarDecl, errorDecl);
    if (parseSuite(curIndent))
      return failure();
    TryYieldOp::create(builder, translateLocation(getToken().getLoc()));
  }
  afterHandlers.restore(getLexer());

  // Diagnose uncaught error types.
  SmallVector<ASTType> unhandledTypes = tryContext.getPendingErrorTypes();
  if (!unhandledTypes.empty()) {
    auto diag = emitError(smLoc) << "unhandled error types in try body: "
                                 << unhandledTypes.front();
    for (ASTType type : llvm::drop_begin(unhandledTypes))
      diag << ", " << type;
  }

  // Parse the else suite if present. Otherwise, leave it as empty.
  builder.createBlock(&tryOp.getElseRegion());
  if (isTokenInCurrentStatement(curIndent, /*allowSameIndent=*/true) &&
      consumeIf(Token::kw_else)) {
    if (parseToken(Token::colon, "expected ':' after 'else'") ||
        parseLocalScopeSuite(curIndent))
      return failure();
  }
  TryYieldOp::create(builder, translateLocation(getToken().getLoc()));

  bool hasFinally =
      isTokenInCurrentStatement(curIndent, /*allowSameIndent=*/true) &&
      consumeIf(Token::kw_finally);
  return emitFinally(hasFinally);
}

/// with_stmt ::=
///    "with" ( "(" with_stmt_contents ","? ")" | with_stmt_contents ) ":" suite
/// with_stmt_contents ::=  with_item ("," with_item)*
/// with_item          ::=  expression ["as" target]
ParseResult StmtParser::parseWithStmt(size_t curIndent) {
  SMLoc smLoc = consumeToken(Token::kw_with).getLoc();
  Location loc = shared.translateLocation(smLoc);

  return parseSingleWithStmt(curIndent, smLoc, loc);
}

/// Parses a single clause in the `with` statement, and possibly the body as
/// well.
/// This could recurse if there are multiple clauses in the `with` statement,
/// like:
///     with MyClass() as a, MyClass() as b:
///         ...
/// In that case, it interprets it as multiple nested "single" with statements,
/// like:
///     with MyClass() as a:
///         with MyClass() as b:
///             ...
/// This function handles just the `MyClass() as a`, then for everything
/// afterward it either recurses (for other clauses) or calls out to
/// `parseLocalScopeSuite` (for the body).
ParseResult StmtParser::parseSingleWithStmt(size_t curIndent, SMLoc smLoc,
                                            Location loc) {
  // With statements are just sugar for other constructs.  We desugar this:
  //     with EXPRESSION as TARGET:
  //       SUITE
  // Into:
  //     ref/var contextMgr = EXPRESSION
  //     TARGET = contextMgr.__enter__()
  //     exc = False
  //     try {
  //       SUITE
  //     } except(errorVal : Error) {
  //       exc = True
  //       excValue = errorVal^
  //     } finally {
  //       if exc {
  //         if not contextMgr.__exit__(excValue) { raise excValue^ }
  //       } else {
  //         contextMgr.__exit__()
  //       }
  //     }
  // We elide the try and except logic when in a context that doesn't support
  // raising an error (like a non-raising fn).

  // Parse and emit the context mgr.
  ExprNode *contextExp = nullptr;
  if (parseExpression(contextExp))
    return failure();

  // For an RValue we want to create a new variable, otherwise we want to
  // reuse the original borrowed variable instead of creating new bindings.
  CValue contextCVal =
      getEmitter().emitExprCValue(contextExp, EC_WithContextMgr);
  if (!contextCVal)
    return failure();

  ASTType contextRVType = contextCVal.getRValueType();

  VarDeclOp contextMgrDecl;
  if (!contextCVal.isMValue() || contextCVal.getIfRValue()) {
    MRValue owned =
        getEmitter().emitMRValue({contextCVal, contextExp}, EC_WithContextMgr);
    if (!owned)
      return failure();

    contextMgrDecl = owned.getDefiningOp<VarDeclOp>();
    if (!contextMgrDecl || !contextMgrDecl.isSynthetic()) {
      contextMgrDecl = getEmitter().emitVarDecl(
          "$CONTEXTMGR", contextRVType,
          shared.translateLocation(contextExp->getLoc()),
          VarDeclKind::Synthesized);
      ExprDest contextMgrDest(MLValue(contextMgrDecl), EC_WithContextMgr);
      if (!getEmitter().emitRValue({owned, contextExp}, contextMgrDest))
        return failure();
    }
  }

  AnyValue contextVal = contextMgrDecl ? AnyValue(MLValue(contextMgrDecl))
                                       : AnyValue(contextCVal);

  // Determine if the context manager has an __exit__ method.  If not, that is
  // fine, we silently just don't call it.  This mode of supporting context
  // managers with just an __enter__ method is useful for strong Mojo types
  // working with context managers even if they don't need them, e.g. we want
  // file descriptors to support both of these patterns:
  //
  //    with open("foo.txt", "r") as f:
  //        print(f.read())
  //
  // and:
  //    f = open("foo.txt", "r")
  //    print(f.read())
  //
  // The latter works because of Mojo's strong early-destruction guarantees and
  // lack of frame-objects-capturing-variables problems, but the former is more
  // familiar to Pythonistas.
  bool hasExitMethod =
      shared.typeHasMember(contextRVType, "__exit__", contextExp->getLoc());

  // Determine whether we're in a region that is allowed to raise.  If so,
  // generate logic to deal with it.
  bool inExceptRegion = getRaiseContext();

  // If this has a 'as TARGET' specifier, parse the name into targetName,
  // otherwise targetName will be null.
  ExprNode *targetExpr = nullptr;
  if (consumeIf(Token::kw_as)) {
    if (parseExpression(targetExpr, curIndent, Precedence::kVarRefPat))
      return failure();
  }

  // If there is an explicit target specified, use it.
  ExprDest enterDest(EC_WithContextMgr);
  if (targetExpr) {
    // Initialize the target expression with the result of the __enter__ call.
    enterDest = ExprDest(targetExpr, EC_WithContextMgr);
    enterDest.setPatternDecl({PatternDeclKind::kVar, /*isExplicit=*/false});
  }

  // Interrogate the caller to see what convention the first argument to the
  // __enter__ method is.  Be careful about invalid cases - the errors will get
  // diagnosed when emitting the method call.
  CallOperands enterOperands(CallSyntax::kMethodCall, contextExp,
                             std::move(enterDest));
  enterOperands.addSelf({contextVal, contextExp});
  auto enterEmitter = getEmitter();
  if (PValue enterMethod = OverloadSet::lookupAndResolve(
          contextRVType, "__enter__", enterOperands, enterEmitter)) {
    // If the with statement owns the context manager and there is no exit
    // method, we can pass the argument as an RValue so the enter method can
    // consume the value... unless __enter__ takes self 'mut'.
    auto sig = FnOrFnLiteralTypeGeneratorType::tryGet(enterMethod.getType());
    if (sig.has_value() && !sig->getArgConventions().empty()) {
      auto firstArgConvention = sig->getArgConventions()[0];
      bool ownedSelf = firstArgConvention == ArgConvention::OwnedReg ||
                       firstArgConvention == ArgConvention::OwnedMem ||
                       isDeinitArgument(firstArgConvention);

      // One error that people hit is defining a context manager with both an
      // owned enter method and an exit method.  This will generate a terrible
      // error message in CheckLifetimes, so cut that off here.
      if (ownedSelf && hasExitMethod) {
        auto diag =
            emitError(contextExp->getLoc(), "context manager of type ")
            << contextRVType
            << " defines a consuming __enter__ method as well as an __exit__ "
               "method; either remove 'var' from its '__enter__' method or "
               "remove the '__exit__' method"
            << contextExp->getRange();
        if (ASTDecl *contextDecl = contextRVType.getDecl(shared))
          diag.attachNote(contextDecl->getLoc())
              << contextRVType << " declared here";
      }

      if (contextMgrDecl &&
          (ownedSelf ||
           (firstArgConvention != ArgConvention::Mut && !hasExitMethod)))
        enterOperands[0].ir = MRValue(contextMgrDecl);
    }
  }

  DebugInfo::DIBuilder::ScopeGuard scopeGuard;
  llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
  pushChildScope(scopeGuard, keepDecl);

  // Emit the call to __enter__ and (if 'as TARGET' was specified), bind to
  // result to a named TARGET vardecl, inferring its type.
  CValue enterResult =
      getEmitter().emitNamedMethodCall("__enter__", std::move(enterOperands));

  // Restore the builder to its current insertion point after parsing.
  llvm::SaveAndRestore builderSaver(builder);
  auto tryOp = TryOp::create(builder, loc, /*suppressWarnings=*/true);
  // Stub the 'except' and 'else' regions.
  builder.createBlock(&tryOp.getExceptRegion());

  // If the body of this try can't throw, mark the except region so expressions
  // in it know that.
  if (!inExceptRegion)
    UnreachableOp::create(builder, loc);
  builder.createBlock(&tryOp.getElseRegion());
  TryYieldOp::create(builder, loc);
  builder.createBlock(&tryOp.getTryRegion());

  // Check to see if we have to emit a conditional finally because there is an
  // __exit__ method that accepts an error.  We emit:
  //
  //   ref/var contextMgr = EXPRESSION
  //   TARGET = contextMgr.__enter__()
  //   exc = False
  //   var excValue: ErrorType
  //   try:
  //     try:
  //       SUITE
  //     except e:
  //       exc = True
  //       excValue = e^
  //   finally:
  //     if exc:
  //       if not contextMgr.__exit__(excValue):
  //         raise excValue^
  //     else:
  //       contextMgr.__exit__()
  //
  // Unlike PEP343, both __exit__ calls are in the finally region so that
  // __exit__ may take 'var self'.  If the context manager has no __exit__
  // taking an error, then we know the exit is unconditional.
  Value excVar;
  VarDeclOp excValueDecl;
  TryOp nestedTryOp;
  VarDeclOp nestedErrDecl;
  PValue conditionalExit;
  ASTType exitErrorType;
  if (inExceptRegion && hasExitMethod) {
    CallOperands exitCallOperands(CallSyntax::kMethodCall, contextExp,
                                  EC_WithExitResult);
    exitCallOperands.addSelf({contextVal, contextExp});
    // We allow any error type for this lookup so we use
    // NameLookupArgWildcardType.
    auto wildcardType = NameLookupArgWildcardType::get(shared.getContext());
    // TODO: We will ultimately pass the Error value in as an MValue, so we
    // could work harder to work with overloads that expect a ref or mut
    // argument.
    exitCallOperands.add({PValue(UnknownAttr::get(wildcardType)), contextExp});

    IREmitter exitEmitter = getEmitter();
    conditionalExit = OverloadSet::lookupAndResolve(
        contextRVType, "__exit__", exitCallOperands, exitEmitter);

    if (conditionalExit) {
      auto sigType =
          FnOrFnLiteralTypeGeneratorType::get(conditionalExit.getType());
      assert(sigType.getNumArguments() >= 2 &&
             "expected a receiver and an error");
      auto argType = RefType::stripRefConvention(sigType.getArgument(1),
                                                 sigType.getArgConvention(1));
      // A concrete parameter constrains the error passed to __exit__. A
      // wildcard parameter is inferred from the errors in the body.
      if (!sugarIsa<NameLookupArgWildcardType>(argType))
        exitErrorType = argType;

      // Insert the flag ahead of our try.
      OpBuilder::InsertPoint ip = builder.saveInsertionPoint();
      builder.setInsertionPoint(tryOp);

      auto boolType = SIMDType::getScalarBoolType(builder.getContext());
      excVar = getEmitter().emitVarDecl("__with_exc__", boolType, loc,
                                        VarDeclKind::Synthesized);

      auto falseValue = SIMDAttr::getScalarBool(builder.getContext(), false);
      auto falseParam = ParamConstantOp::create(builder, loc, falseValue);
      RefStoreOp::create(builder, loc, falseParam, excVar);

      builder.restoreInsertionPoint(ip);

      if (exitErrorType)
        nestedErrDecl = getEmitter().emitVarDecl(
            "__inner_error__", exitErrorType, loc, VarDeclKind::Synthesized);

      // Generate the nested try. Stub the 'else' and 'finally' regions.
      nestedTryOp = TryOp::create(builder, loc, /*suppressWarnings=*/true);
      TryYieldOp::create(builder, loc);
      builder.createBlock(&nestedTryOp.getElseRegion());
      TryYieldOp::create(builder, loc);
      builder.createBlock(&nestedTryOp.getFinallyRegion());
      TryYieldOp::create(builder, loc);
      builder.createBlock(&nestedTryOp.getTryRegion());
    }
  }

  // A `with` in a non-raising scope uses its try only for cleanup. Its
  // unreachable except region must not make `raise` valid in the body.
  TryOp withRaiseOp = nestedTryOp ? nestedTryOp : tryOp;
  RaiseContext withRaiseContext = nestedErrDecl
                                      ? RaiseContext(withRaiseOp, nestedErrDecl)
                                      : RaiseContext(withRaiseOp);
  {
    llvm::SaveAndRestore contextSaver(
        curRaiseContext, inExceptRegion ? &withRaiseContext : curRaiseContext);
    if (consumeIf(Token::comma)) {
      // We get here if the `with` statement had multiple clauses, like:
      //     with MyClass() as a, MyClass() as b:
      //         ...
      // so recurse to handle them and interpret it as:
      //     with MyClass() as a:
      //         with MyClass() as b:
      //             ...
      // The base case of this recursion call will also handle parsing the body
      // suite for us, so our current call doesn't have to worry about that.
      if (parseSingleWithStmt(curIndent, smLoc, loc))
        return success();
      TryYieldOp::create(builder, loc);
    } else if (consumeIf(Token::colon)) {
      if (parseLocalScopeSuite(curIndent))
        return failure();
      TryYieldOp::create(builder, loc);
    } else {
      auto message = "expected ':' or ',' after 'with' expression";
      auto diagLoc = getTokenLocOrEndOfPreviousLineIfOnNewLine();
      // Report the error.
      auto diag = emitError(diagLoc, message);
      return failure();
    }
  }

  auto emitter = getEmitter();
  MLValue withErrorSlot = withRaiseContext.finalizeErrorSlots(
      emitter, exitErrorType, /*isSlotRequired=*/nestedTryOp);

  VarDeclOp errDecl;
  if (withErrorSlot) {
    if (nestedTryOp)
      nestedErrDecl = cast<VarDeclOp>(withErrorSlot.getDefiningOp());
    else
      errDecl = cast<VarDeclOp>(withErrorSlot.getDefiningOp());
  }

  if (nestedTryOp && !excValueDecl) {
    OpBuilder::InsertPoint bodyIP = builder.saveInsertionPoint();
    builder.setInsertionPoint(tryOp);
    excValueDecl = getEmitter().emitVarDecl(
        "__with_exc_value__", nestedErrDecl.getType().getElementType(), loc,
        VarDeclKind::Synthesized);
    OwnershipMarkInitializedOp::create(builder, loc, excValueDecl);
    builder.restoreInsertionPoint(bodyIP);
  }

  // This emits the call to the 'contextMgr.__exit__()' methods on the
  // context managers in the normal path.  If the type has no __exit__ method,
  // then we extend the result of the __enter__ method with this pattern:
  //
  //   TARGET = contextMgr.__enter__()
  //   try:
  //     SUITE
  //   finally:
  //     lit.ownership.use(TARGET)
  //
  // Each __exit__ call is the last use of the context manager on its path.  The
  // exit method may take any of "ref", "mut", or "var".  If it is "var", we
  // pass in an RValue for it so it can consume the context manager.
  auto getExitSelf = [&](PValue exitMethod) -> AnyValue {
    if (!contextMgrDecl || !exitMethod)
      return contextVal;
    auto signature =
        FnOrFnLiteralTypeGeneratorType::tryGet(exitMethod.getType());
    if (signature.has_value() && !signature->getArgConventions().empty() &&
        signature->getArgConventions()[0] != ArgConvention::Mut)
      return MRValue(contextMgrDecl);
    return contextVal;
  };

  auto emitNormalExitLogic = [&]() {
    // If the target value has no __exit__ method, we need it to be
    // live all the way across the suite, so add an extra use so it isn't
    // destroyed early.
    if (!hasExitMethod) {
      // We don't care about extending PValues if one ever happened.
      if (auto targetBV = getEmitter().emitBValue(
              {enterResult, contextExp}, ExprContext::EC_WithContextMgr)) {
        if (Value ptrOrScalar = enterResult.getMlirValue())
          OwnershipUseOp::create(builder, loc, ptrOrScalar);
      }
      return;
    }

    auto exitEmitter = getEmitter();
    CallOperands operands(CallSyntax::kMethodCall, contextExp,
                          EC_WithExitResult);
    operands.addSelf({contextVal, contextExp});
    AnyValue exitSelf = getExitSelf(OverloadSet::lookupAndResolve(
        contextRVType, "__exit__", operands, exitEmitter));

    // Ok, emit the call the __exit__.
    (void)getEmitter().emitNamedMethodCall(
        "__exit__", CallOperands(CallSyntax::kMethodCall, contextExp,
                                 EC_WithExitResult, {{exitSelf, contextExp}}));
  };

  // If the body of this try can throw, then the "except" block in it needs to
  // catch the current exception and then re-raise it.
  auto emitExceptBody = [&]() {
    builder.setInsertionPointToStart(&tryOp.getExceptRegion().front());
    if (inExceptRegion) {
      // If nothing in the except region raised, the error vardecl will still be
      // unresolved, just mark the except region as unreachable to silence
      // downstream warnings.
      if (!errDecl) {
        UnreachableOp::create(builder, loc);
      } else {
        auto emitter = getEmitter();
        MLValue errSlot = emitter.getRaiseContext()->getOrCreateErrorSlot(
            emitter, ASTType(errDecl.getType().getElementType()), loc);
        ExprDest dest(errSlot, EC_RaiseValue);
        getEmitter().emitResult(MRValue(errDecl), contextExp, dest);
        auto raiseOp = LIT::RaiseOp::create(builder, loc);
        emitter.getRaiseContext()->recordRaiseSite(
            errSlot, raiseOp, /*sourceOperation=*/tryOp, smLoc);
        TryYieldOp::create(builder, loc);
      }
    } else {
      // We already emitted the unreachable if this was not reachable.
      assert(isa<UnreachableOp>(builder.getInsertionBlock()->front()));
    }
  };

  // If we're in a non-raising region (or have no __exit__ method), then we have
  // a simple pattern to emit:
  //   ref/var contextMgr = EXPRESSION
  //   TARGET = contextMgr.__enter__()
  //   try:
  //     SUITE
  //   finally:
  //     contextMgr.__exit__()
  if (!inExceptRegion || !hasExitMethod) {
    emitExceptBody();
    builder.createBlock(&tryOp.getFinallyRegion());
    emitNormalExitLogic();
    TryYieldOp::create(builder, loc);
    return success();
  }

  // Handle the case when we have a nested try due to an __exit__ method that
  // takes an error.  Its except region only records the error, the __exit__
  // calls happen in the finally region:
  //  except(%__inner_error__ : Error) {
  //    __with_exc__ = True
  //    __with_exc_value__ = %__inner_error__^
  //  }
  if (nestedTryOp) {
    builder.createBlock(&nestedTryOp.getExceptRegion());

    RefStoreOp::create(
        builder, loc,
        ParamConstantOp::create(
            builder, loc, SIMDAttr::getScalarBool(builder.getContext(), true)),
        excVar);

    // Drop the placeholder initialization before moving the real error in.
    OwnershipMarkConsumedOp::create(builder, loc, excValueDecl);
    ExprDest stashDest(MLValue(excValueDecl), EC_RaiseValue);
    getEmitter().emitResult(MRValue(nestedErrDecl), contextExp, stashDest);
    TryYieldOp::create(builder, loc);
  }

  // Now that we have seen the body of the try, we can have inferred the thrown
  // type, so we can emit the rethrow logic in except {}
  emitExceptBody();

  // Emit the call to __exit__ that takes the stashed error, re-raising the
  // error if it returns false.
  auto emitErrorExitLogic = [&]() {
    // TODO: this isn't using the same convention that Python does.  We support
    // overloading though and this is going to be way better for anything real
    // that wants to implement this. We can support both styles when we need to.
    CallOperands exitOperandList(CallSyntax::kMethodCall, contextExp,
                                 EC_WithExitResult,
                                 {{getExitSelf(conditionalExit), contextExp},
                                  {MBValue(excValueDecl), contextExp}});
    auto emitter = getEmitter();
    CValue exitResult =
        emitter.emitNamedMethodCall("__exit__", std::move(exitOperandList));
    RValue exitI1RVal =
        emitter.emitScalarBool({exitResult, contextExp}, EC_WithExitResult);
    SRValue exitI1Val =
        emitter.emitSRValue({exitI1RVal, contextExp}, EC_WithExitResult);
    // On failure a diagnostic was emitted; keep the IR well formed.
    if (!exitI1Val)
      return;

    HLCF::IfOp stopRethrowIf = HLCF::IfOp::create(
        *emitter.builder, loc, TypeRange{}, exitI1Val,
        [&]() -> LogicalResult {
          // On true, nothing is to be done.
          HLCF::YieldOp::create(*emitter.builder, loc);
          return success();
        },
        [&]() -> LogicalResult {
          // On false, we re-raise the error. Sync the statement builder so
          // getEmitter() emits into this else region.
          builder = *emitter.builder;
          auto raiseEmitter = getEmitter();
          MLValue raiseSlot =
              raiseEmitter.getRaiseContext()->getOrCreateErrorSlot(
                  raiseEmitter,
                  ASTType(excValueDecl.getType().getElementType()), loc);
          ExprDest dest(raiseSlot, EC_RaiseValue);
          raiseEmitter.emitResult(MRValue(excValueDecl), contextExp, dest);
          auto raiseOp = LIT::RaiseOp::create(builder, loc);
          raiseEmitter.getRaiseContext()->recordRaiseSite(
              raiseSlot, raiseOp, /*sourceOperation=*/nullptr, smLoc);
          HLCF::YieldOp::create(builder, loc);
          return success();
        });
    if (stopRethrowIf)
      builder.setInsertionPointAfter(stopRethrowIf);
  };

  // Emit the conditional call to __exit__.
  builder.createBlock(&tryOp.getFinallyRegion());
  (void)handleRaisingFinallyRegion(tryOp, smLoc, [&]() -> ParseResult {
    if (!nestedTryOp) {
      emitNormalExitLogic();
      return success();
    }

    Value excFlag = RefLoadOp::create(builder, loc, excVar);
    auto emitter = getEmitter();
    HLCF::IfOp excIf = HLCF::IfOp::create(
        *emitter.builder, loc, TypeRange{}, excFlag,
        [&]() -> LogicalResult {
          builder = *emitter.builder;
          emitErrorExitLogic();
          HLCF::YieldOp::create(builder, loc);
          return success();
        },
        [&]() -> LogicalResult {
          builder = *emitter.builder;
          // No error was stashed on this path, drop the placeholder.
          OwnershipMarkConsumedOp::create(builder, loc, excValueDecl);
          emitNormalExitLogic();
          HLCF::YieldOp::create(builder, loc);
          return success();
        });
    if (!excIf)
      return failure();
    builder.setInsertionPointAfter(excIf);
    return success();
  });

  TryYieldOp::create(builder, loc);
  return success();
}

ParseResult StmtParser::parseIf(Location ifLoc, LexerCursor startCursor,
                                size_t curIndent, bool isComptime) {
  // Collect all arms first, then re-parse their suites into the selected
  // runtime or compile-time control-flow operation.
  llvm::SaveAndRestore builderSaver(builder);

  struct ArmEntry {
    SmallVector<ConditionalClause, 2> clauses;
    LexerCursor bodyCursor;
    Location keywordLoc;
    SmallVector<PatternBoundName, 4> patternBindings;
    bool isFinalClause = true;
    size_t failureIndex = 0;
  };

  SmallVector<ArmEntry, 4> arms;

  auto parseArm = [&](Location keywordLoc, StringRef keyword) -> ParseResult {
    SmallVector<ConditionalClause, 2> clauses;
    if (failed(parseConditionalClauseList(clauses, curIndent)))
      return failure();

    if (parseToken(Token::colon,
                   "expected ':' after '" + keyword + "' condition"))
      return failure();
    arms.push_back(
        {std::move(clauses), getLexer().getCursor(), keywordLoc, {}, true, 0});
    skipUntilIndentation(curIndent);
    return success();
  };

  if (failed(parseArm(ifLoc, "if")))
    return failure();

  while (getToken().is(Token::kw_elif) &&
         isTokenInCurrentStatement(curIndent, /*allowSameIndent=*/true)) {
    Location elifLoc = translateLocation(consumeToken(Token::kw_elif).getLoc());
    if (failed(parseArm(elifLoc, "elif")))
      return failure();
  }

  std::optional<LexerCursor> elseBodyCursor;
  if (isTokenInCurrentStatement(curIndent, /*allowSameIndent=*/true) &&
      consumeIf(Token::kw_else)) {
    if (parseToken(Token::colon, "expected ':' after else"))
      return failure();
    elseBodyCursor = getLexer().getCursor();
    skipUntilIndentation(curIndent);
  }
  auto afterCursor = getLexer().getCursor();

  if (isComptime) {
    SmallVector<Attribute, 4> conds;
    conds.reserve(arms.size());
    for (ArmEntry &arm : arms) {
      FailureOr<TypedAttr> attr = emitComptimeConditionalClauses(
          arm.clauses, arm.patternBindings, arm.keywordLoc, "comptime if");
      if (failed(attr))
        return failure();
      conds.push_back(*attr);
    }

    auto comptimeIfOp = HLCF::ComptimeIfOp::create(builder, ifLoc, TypeRange{},
                                                   builder.getArrayAttr(conds));

    auto parseComptimeIfRegion = [&](ArrayRef<ConstraintAttr> assumptions,
                                     ArrayRef<PatternBoundName> bindings,
                                     SMLoc bindingLoc) -> ParseResult {
      DebugInfo::DIBuilder::ScopeGuard scopeGuard;
      llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
      pushChildScope(scopeGuard, keepDecl);
      IREmitter emitter = getParamEmitter(EC_MatchSubject);
      for (const PatternBoundName &binding : bindings) {
        PValue value = binding.value.getIfPValue();
        if (!value) {
          emitError(bindingLoc)
              << "binding '" << binding.name
              << "' in 'comptime if case' must be a compile-time value";
          return failure();
        }
        DeclRefNode nameNode(binding.name);
        if (failed(emitter.emitDestructuringPValue(value, &nameNode)))
          return failure();
      }
      curDeclScope->insertKnownAssumptions(assumptions);
      shadowRefinedTypeParams(assumptions, *curDeclScope);
      return parseSuite(curIndent);
    };

    auto emitArmBody =
        [&](Region &thenRegion, const ArmEntry &entry,
            ArrayRef<ConstraintAttr> assumptions) -> ParseResult {
      builder.createBlock(&thenRegion);
      entry.bodyCursor.restore(getLexer());
      SMLoc bindingLoc =
          entry.patternBindings.empty() || !entry.patternBindings.front().expr
              ? SMLoc()
              : entry.patternBindings.front().expr->getLoc();
      if (failed(parseComptimeIfRegion(assumptions, entry.patternBindings,
                                       bindingLoc)))
        return failure();
      HLCF::ComptimeYieldOp::create(builder, entry.keywordLoc);
      return success();
    };

    SmallVector<ConstraintAttr, 4> falseAssumptions;
    auto thenRegions = comptimeIfOp.getThenRegions();
    for (auto [idx, entry] : llvm::enumerate(arms)) {
      TypedAttr cond = cast<TypedAttr>(conds[idx]);
      SmallVector<ConstraintAttr, 4> thenAssumptions(falseAssumptions);
      thenAssumptions.push_back(LIT::buildBranchAssumption(
          cond, /*invertCondition=*/false, entry.keywordLoc));
      if (failed(emitArmBody(thenRegions[idx], entry, thenAssumptions)))
        return failure();
      falseAssumptions.push_back(LIT::buildBranchAssumption(
          cond, /*invertCondition=*/true, entry.keywordLoc));
    }

    builder.createBlock(&comptimeIfOp.getElseRegion());
    if (elseBodyCursor) {
      elseBodyCursor->restore(getLexer());
      if (failed(parseComptimeIfRegion(falseAssumptions, {}, SMLoc())))
        return failure();
    }
    HLCF::ComptimeYieldOp::create(builder, ifLoc);

    afterCursor.restore(getLexer());
    return success();
  }

  bool hasPatternCondition = llvm::any_of(arms, [](const ArmEntry &arm) {
    return llvm::any_of(arm.clauses, [](const ConditionalClause &clause) {
      return clause.isPatternMatch();
    });
  });
  bool hasMultipleClauses = llvm::any_of(
      arms, [](const ArmEntry &arm) { return arm.clauses.size() > 1; });
  if (hasPatternCondition || hasMultipleClauses) {
    // Use one shared failure region for the whole clause chain. This avoids
    // cloning an else suite into a locally unreachable pattern failure when
    // an earlier Boolean clause can still select it.
    auto conditionalMatch = HLCF::MatchOp::create(builder, ifLoc, TypeRange(),
                                                  /*caseRegionsCount=*/1);
    Block &conditionalCaseBlock =
        conditionalMatch.getCaseRegions().front().emplaceBlock();
    Block &conditionalElseBlock =
        conditionalMatch.getElseRegion().emplaceBlock();
    builder.setInsertionPointToStart(&conditionalCaseBlock);

    SmallVector<ArmEntry, 8> clauseArms;
    for (const ArmEntry &arm : arms) {
      size_t failureIndex = clauseArms.size() + arm.clauses.size();
      for (auto [index, clause] : llvm::enumerate(arm.clauses)) {
        clauseArms.push_back({{clause},
                              arm.bodyCursor,
                              arm.keywordLoc,
                              {},
                              index == arm.clauses.size() - 1,
                              failureIndex});
      }
    }
    auto emitBody = [&](const ArmEntry &entry) -> ParseResult {
      entry.bodyCursor.restore(getLexer());
      if (failed(parseLocalScopeSuite(curIndent)))
        return failure();
      return success();
    };

    auto emitArmChain = [&](auto &self, size_t armIndex) -> ParseResult {
      if (armIndex == clauseArms.size()) {
        HLCF::MatchNextOp::create(builder, ifLoc);
        return success();
      }

      const ArmEntry &arm = clauseArms[armIndex];
      const ConditionalClause &clause = arm.clauses.front();
      if (!clause.isPatternMatch()) {
        FailureOr<Value> condition = [&]() -> FailureOr<Value> {
          auto emitter = getEmitter();
          RValue conditionRValue = emitter.emitExprScalarBool(
              clause.conditionExpr, EC_BoolCondition);
          if (!conditionRValue)
            return failure();
          SRValue conditionValue = emitter.emitSRValue(
              {conditionRValue, clause.conditionExpr}, EC_BoolCondition);
          if (!conditionValue)
            return failure();
          return Value(conditionValue);
        }();
        if (failed(condition))
          return failure();

        HLCF::IfOp ifOp = HLCF::IfOp::create(builder, arm.keywordLoc,
                                             TypeRange(), *condition);
        Block &thenBlock = ifOp.getThenRegion().emplaceBlock();
        Block &elseBlock = ifOp.getElseRegion().emplaceBlock();

        builder.setInsertionPointToStart(&thenBlock);
        if (arm.isFinalClause ? failed(emitBody(arm))
                              : failed(self(self, armIndex + 1)))
          return failure();
        HLCF::YieldOp::create(builder, arm.keywordLoc);

        builder.setInsertionPointToStart(&elseBlock);
        if (failed(self(self, arm.failureIndex)))
          return failure();
        if (!builder.getInsertionBlock()->mightHaveTerminator())
          HLCF::YieldOp::create(builder, arm.keywordLoc);
        builder.setInsertionPointAfter(ifOp);
        return success();
      }

      CValue subject =
          getEmitter().emitExprCValue(clause.conditionExpr, EC_MatchSubject);
      if (!subject)
        return failure();
      subject = preparePatternSubject(subject, clause.conditionExpr);
      if (!subject)
        return failure();

      PatternMatchBuilder matchBuilder(*curDeclScope, EC_Type);
      const PatternPath *rootPath =
          matchBuilder.getRootPath(subject.getRValueType());
      if (failed(checkEnumCaseNamesReadable(matchBuilder, rootPath,
                                            clause.conditionExpr->getLoc())))
        return failure();
      SmallVector<const PatternCommand *, 8> commands;
      if (failed(clause.patternExpr->buildCheckList(matchBuilder, subject,
                                                    rootPath, commands)))
        return failure();

      PatternEmitState emissionState{
          *curDeclScope,  getRaiseContext(),
          subject,        rootPath,
          arm.keywordLoc, DenseMap<const PatternPath *, CValue>()};
      auto matchOp = HLCF::MatchOp::create(builder, arm.keywordLoc, TypeRange(),
                                           /*caseRegionsCount=*/1);
      Region &caseRegion = matchOp.getCaseRegions().front();
      Block &caseBlock = caseRegion.emplaceBlock();
      Block &matchElseBlock = matchOp.getElseRegion().emplaceBlock();

      builder.setInsertionPointToStart(&caseBlock);
      SmallVector<PatternBoundName> bindings;
      if (failed(emissionState.emitCommands(builder, commands, bindings)))
        return failure();
      {
        DebugInfo::DIBuilder::ScopeGuard scopeGuard;
        llvm::SaveAndRestore<ASTDecl *> keepDecl(curDeclScope);
        pushChildScope(scopeGuard, keepDecl);
        if (failed(materializePatternBindings(emissionState, bindings,
                                              PatternBindingMode::Consume)) ||
            (arm.isFinalClause ? failed(emitBody(arm))
                               : failed(self(self, armIndex + 1))))
          return failure();
      }
      HLCF::MatchCompleteOp::create(builder, arm.keywordLoc);

      builder.setInsertionPointToStart(&matchElseBlock);
      if (failed(self(self, arm.failureIndex)))
        return failure();
      if (!builder.getInsertionBlock()->mightHaveTerminator())
        HLCF::YieldOp::create(builder, arm.keywordLoc);
      builder.setInsertionPointAfter(matchOp);
      return success();
    };

    if (failed(emitArmChain(emitArmChain, 0)))
      return failure();
    HLCF::MatchCompleteOp::create(builder, ifLoc);

    builder.setInsertionPointToStart(&conditionalElseBlock);
    if (elseBodyCursor) {
      elseBodyCursor->restore(getLexer());
      if (failed(parseLocalScopeSuite(curIndent)))
        return failure();
    }
    if (!builder.getInsertionBlock()->mightHaveTerminator())
      HLCF::YieldOp::create(builder, ifLoc);

    builder.setInsertionPointAfter(conditionalMatch);
    afterCursor.restore(getLexer());
    return success();
  }

  // The simple Boolean-only path uses the existing compact `hlcf.if` form.

  struct DeadCodeInfo {
    /// The value of the constant condition.
    bool conditionValue;

    /// The location of the constant condition expression.
    Location location;

    /// Index into elifRegions of the condition region, or ~0u for the first
    /// (operand) condition.
    size_t elifCondIndex;
  };

  // Unreachable-arm metadata collected while emitting conditions; processed
  // after the full if is built so we can mark regions dead.
  SmallVector<DeadCodeInfo> ifOpsWithDeadCode;

  // Emit a previously-parsed condition at the current insertion point. The
  // first `if` condition is emitted before the elif; later `elif` conditions
  // stay in their regions.
  auto emitConditionExpr = [&](ExprNode *condExp,
                               size_t elifCondIndex) -> FailureOr<Value> {
    auto emitter = getEmitter();

    RValue condI1RVal = emitter.emitExprScalarBool(condExp, EC_BoolCondition);
    if (!condI1RVal)
      return failure();
    if (PValue condI1PVal = condI1RVal.getIfPValue();
        auto asBoolAttr = sugarDynCastIfPresent<SIMDAttr>(condI1PVal.get())) {
      ifOpsWithDeadCode.push_back({asBoolAttr.getAsBool(),
                                   condExp->getLocation(emitter),
                                   elifCondIndex});
    }
    SRValue condRVal =
        emitter.emitSRValue({condI1RVal, condExp}, EC_BoolCondition);
    if (!condRVal)
      return failure();
    return Value(condRVal);
  };

  auto emitArmBody = [&](Block &bodyBlock,
                         const ArmEntry &entry) -> ParseResult {
    builder.setInsertionPointToStart(&bodyBlock);
    entry.bodyCursor.restore(getLexer());
    if (failed(parseLocalScopeSuite(curIndent)))
      return failure();
    HLCF::YieldOp::create(builder, entry.keywordLoc);
    return success();
  };

  // First condition is evaluated in the parent and becomes the elif operand.
  FailureOr<Value> firstCond =
      emitConditionExpr(arms.front().clauses.front().conditionExpr,
                        /*elifCondIndex=*/~0u);
  if (failed(firstCond))
    return failure();

  size_t numExtraRegions = arms.size() > 1 ? (arms.size() - 1) * 2 : 0;
  HLCF::IfOp ifOp = HLCF::IfOp::create(builder, ifLoc, TypeRange(), *firstCond,
                                       numExtraRegions);
  ifOp.getThenRegion().emplaceBlock();
  ifOp.getElseRegion().emplaceBlock();
  for (Region &region : ifOp.getElifRegions())
    region.emplaceBlock();

  if (failed(emitArmBody(ifOp.getThenRegion().front(), arms.front())))
    return failure();

  // Subsequent conditions stay in their regions so they are only evaluated
  // when earlier arms fail.
  for (auto [idx, entry] :
       llvm::enumerate(ArrayRef<ArmEntry>(arms).drop_front())) {
    size_t condRegionIndex = idx * 2;
    builder.setInsertionPointToStart(
        &ifOp.getElifRegions()[condRegionIndex].front());
    FailureOr<Value> elifCond =
        emitConditionExpr(entry.clauses.front().conditionExpr, condRegionIndex);
    if (failed(elifCond))
      return failure();
    HLCF::IfElifCondYieldOp::create(builder, entry.keywordLoc, *elifCond,
                                    /*no extra values*/ ValueRange());

    if (failed(emitArmBody(ifOp.getElifRegions()[condRegionIndex + 1].front(),
                           entry)))
      return failure();
  }

  builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
  if (elseBodyCursor) {
    elseBodyCursor->restore(getLexer());
    if (failed(parseLocalScopeSuite(curIndent)))
      return failure();
  }
  HLCF::YieldOp::create(builder, ifLoc);

  // Process dead code.  Go backward to avoid needing to erase an already erased
  // region.
  if (!ifOpsWithDeadCode.empty()) {
    for (auto [condition, condExprLoc, elifCondIndex] :
         llvm::reverse(ifOpsWithDeadCode)) {
      shared.emitWarning(condExprLoc)
          << "'if' condition always evaluates to '"
          << (condition ? "True" : "False")
          << (condition ? "'; 'else' branch is unreachable"
                        : "'; 'if' branch is unreachable");
      if (elifCondIndex == ~0u) {
        // First (operand) condition.
        if (condition) {
          markRegionUnreachable(&ifOp.getElseRegion(), ifLoc,
                                getRaiseContext());
          for (auto &region : ifOp.getElifRegions())
            markRegionUnreachable(&region, ifLoc, getRaiseContext());
        } else {
          markRegionUnreachable(&ifOp.getThenRegion(), ifLoc,
                                getRaiseContext());
        }
      } else if (condition) {
        // Additional arm is true: else and later pairs are unreachable.
        markRegionUnreachable(&ifOp.getElseRegion(), ifLoc, getRaiseContext());
        for (auto &region : ifOp.getElifRegions().slice(elifCondIndex + 2))
          markRegionUnreachable(&region, ifLoc, getRaiseContext());
      } else {
        // Additional arm is false: its then is unreachable.
        markRegionUnreachable(&ifOp.getElifRegions()[elifCondIndex + 1], ifLoc,
                              getRaiseContext());
      }
    }
  }

  afterCursor.restore(getLexer());
  return success();
}

/// Validates that an import statement appears at a permitted scope: either
/// directly at module scope (FileModuleOp) or at function scope (FnOp).
/// Within a function, comptime control-flow ops (HLCF::ComptimeIfOp,
/// HLCF::ComptimeForOp) are transparent — the check walks through them. Any
/// other intervening op (e.g. HLCF::IfOp, LIT::LoopOp) indicates runtime
/// control flow and is rejected. Struct, trait, and extension bodies are also
/// rejected.
ParseResult StmtParser::checkImportScope(SMLoc kwLoc) {
  // Module scope is always valid.
  if (isa<FileModuleASTDecl>(getParentDecl()))
    return success();
  // Within a function, walk up the region chain from the current insertion
  // point to the FnOp. Comptime control-flow ops (HLCF::ComptimeIfOp,
  // HLCF::ComptimeForOp) are transparent — we continue walking through them.
  // Any other op in between (HLCF::IfOp, LIT::LoopOp, etc.) is runtime control
  // flow and the import is rejected.
  if (isa<DefASTDecl>(getParentDecl())) {
    Block *block = builder.getInsertionBlock();
    while (block) {
      Operation *op = block->getParentOp();
      if (!op)
        break;
      if (isa<FnOp>(op))
        return success();
      if (isa<HLCF::ComptimeIfOp, HLCF::ComptimeForOp>(op)) {
        block = op->getBlock();
        continue;
      }
      break; // runtime control-flow op
    }
  }
  emitError(kwLoc) << "'import' statements must be at module or function "
                      "scope; move this to a valid location";
  return failure();
}

// TODO: Single-source this validation with Decorators::handleStable() in
// DeclResolution.cpp. The logic is split because import decorator processing
// must happen eagerly at parse time.

/// Validate decorators written before a 'from ... import' statement.
///
/// Re-lexes from startCursor (which points before the leading '@') so that
/// errors are emitted eagerly even when the import is never referenced
/// (resolveSignature is lazy).
///
/// Returns the decorators that were present.
static FromImportDecorators parseFromImportDecorators(SharedState &shared,
                                                      LexerCursor startCursor,
                                                      size_t stmtIndent) {
  FromImportDecorators result;
  Lexer decorLexer(shared.diags, startCursor);
  ParserBase decorParser(shared, decorLexer);
  for (auto [expr, cursor] : decorParser.parseDecorators((ssize_t)stmtIndent)) {
    if (auto *callNode = dyn_cast<CallNode>(expr)) {
      auto *callee = dyn_cast<DeclRefNode>(callNode->callee);
      if (callee && callee->spelling == "stable") {
        if (callNode->operands.size() == 1 &&
            callNode->operands.front().isKeyword() &&
            callNode->operands.front().name == "recursive") {
          auto *boolNode =
              dyn_cast<BoolLiteralNode>(callNode->operands.front().expr);
          if (boolNode && boolNode->value) {
            result.hasStableOverride = true;
            continue; // Valid decorator — proceed.
          }
          shared.emitError(callNode->operands.front().expr->getLoc(),
                           "'recursive' argument to @stable must be True");
          continue;
        }
        shared.emitError(
            expr->getLoc(),
            "@stable on import requires 'recursive=True' argument");
        continue;
      }
    }
    if (auto *declRef = dyn_cast<DeclRefNode>(expr)) {
      if (declRef->spelling == "stable") {
        shared.emitError(
            expr->getLoc(),
            "@stable on import requires 'recursive=True' argument");
        continue;
      }
      if (declRef->spelling == "__doc_inline") {
        result.docInline = true;
        continue;
      }
    }
    shared.emitError(expr->getLoc(),
                     "'from' statement supports only the @stable and "
                     "@__doc_inline decorators; remove the decorator");
  }
  return result;
}

/// import_stmt     ::=  "from" relative_module "import" identifier
///                        ["as" identifier] ("," identifier ["as" identifier])*
///                      | "from" relative_module "import" "(" identifier
///                        ["as" identifier] ("," identifier ["as" identifier])*
///                        [","] ")"
///                      | "from" relative_module "import" "*"
/// module          ::=  (identifier ".")* identifier
/// relative_module ::=  "."* module | "."+
ParseResult StmtParser::parseFromImportStmt(FromImportDecorators decorators) {
  SMLoc kwLoc = getToken().getLoc();
  consumeToken(Token::kw_from);

  if (failed(checkImportScope(kwLoc)))
    return failure();

  SMLoc importLoc = getToken().getLoc();
  SharedState::ImportPath modulePath;
  if (parseImportModuleName(modulePath, /*allowRelativeImport=*/true))
    return failure();
  auto nextTok = getToken();
  if (parseToken(Token::kw_import, "expected 'import' after module name") ||
      rejectTokenAtStartOfLine(nextTok, "'import' statement"))
    return failure();

  auto moduleAttr = modulePath.toAttr(getContext());

  // Check for a wildcard import.
  nextTok = getToken();
  if (consumeIf(Token::star)) {
    if (rejectTokenAtStartOfLine(nextTok, "wildcard import"))
      return failure();
    if (decorators.hasStableOverride)
      emitError(importLoc, "@stable(recursive=True) is not supported on "
                           "wildcard imports");
    if (decorators.docInline)
      emitError(importLoc,
                "@__doc_inline is not supported on wildcard imports");
    LIT::UnresolvedWildcardImportOp::create(
        builder, translateLocation(importLoc), moduleAttr);
    getParentDecl().addUnresolvedWildcardImport(
        UnresolvedWildcardImport{moduleAttr, importLoc});
    return success();
  }

  // A functor used to signal to any parser listener that we're importing a decl
  // from the module. If we do emit any notifications, keep track of the
  // currently resolved parent module/package so that the listener can have
  // context for the import.
  ASTDecl *currentResolvedModule = nullptr;
  auto notifyListenerOfImport = [&]() {
    if (!shared.parserListener)
      return;
    SMLoc loc = getToken().getLoc();
    shared.notifyListenerOnMemberLookup(loc, [&]() -> ASTDecl & {
      // Resolve the module if we haven't yet.
      if (!currentResolvedModule) {
        ASTDecl *curModuleDecl = curDeclScope;
        while (curModuleDecl && !isa<FileModuleASTDecl>(curModuleDecl))
          curModuleDecl = curModuleDecl->getParentDecl();

        currentResolvedModule = &shared.importModule(
            modulePath,
            curModuleDecl ? cast<FileModuleASTDecl>(curModuleDecl)
                                ->getOp()
                                ->getParentOfType<PackageOp>()
                          : PackageOp(),
            importLoc);
      }
      return *currentResolvedModule;
    });
  };

  // Parse the set of constructs to import.
  nextTok = getToken();
  bool isTupleImport = consumeIf(Token::l_paren);

  if (isTupleImport &&
      rejectTokenAtStartOfLine(nextTok, "beginning of tuple import"))
    return failure();

  do {
    // Parse the next construct to import.
    SMLoc importSourceNameLoc = getToken().getLoc();
    StringRef importSourceName = getTokenSpelling();
    nextTok = getToken();
    bool missingIdentifier =
        failed(parseIdentifier("expected construct name to import"));
    notifyListenerOfImport();

    // If there was no identifier, then we're done.
    if (missingIdentifier)
      return failure();
    if (!isTupleImport &&
        rejectTokenAtStartOfLine(nextTok, "construct name to import"))
      return failure();
    StringRef importDestName = importSourceName;
    SMLoc importDestLoc = importSourceNameLoc;
    nextTok = getToken();
    if (consumeIf(Token::kw_as)) {
      if (rejectTokenAtStartOfLine(nextTok, "'as' keyword"))
        return failure();
      importDestName = getTokenSpelling();
      importDestLoc = getToken().getLoc();
      nextTok = getToken();
      if (parseIdentifier("expected name to import '" + importSourceName +
                          "' as"))
        return failure();
      if (rejectTokenAtStartOfLine(nextTok, "bound import name"))
        return failure();
    }

    // Create an unresolved decl for this import.
    StringAttr importDestNameAttr = builder.getStringAttr(importDestName);
    auto importDecl = LIT::UnresolvedImportOp::create(
        builder, translateLocation(importLoc), moduleAttr, importDestNameAttr,
        builder.getStringAttr(importSourceName),
        translateLocation(importDestLoc),
        translateLocation(importSourceNameLoc));
    getDeclResolver().addDecl(importDecl, importLoc, importDestNameAttr,
                              curDeclScope, getLexer().getCursor(),
                              getLexer().getCursor(), /*indentation=*/-1);

    if (decorators.hasStableOverride) {
      if (importSourceName != importDestName) {
        // Renamed imports (from mod import X as Y) are unsupported: tracking
        // 'Y' would miss member accesses if code uses 'X', and vice versa.
        shared.emitError(importDestLoc,
                         "@stable(recursive=True) is not supported on renamed "
                         "imports ('import ... as ...')");
      } else {
        // Record the import name in the parent scope for use-site warning
        // suppression. We do this here rather than in resolveSignature because
        // UnresolvedImportOp does not carry the @stable decorator attribute.
        curDeclScope->addRecursivelyStableName(importDestNameAttr);
      }
    }

    if (decorators.docInline) {
      if (importSourceName != importDestName) {
        // Doc generation documents the target's own declaration, which carries
        // the source name, so a rename would publish the wrong one.
        shared.emitError(importDestLoc,
                         "@__doc_inline is not supported on renamed imports "
                         "('import ... as ...')");
      } else {
        curDeclScope->addDocInlineName(importDestNameAttr);
      }
    }

    // Check for more elements to import.
    nextTok = getToken();
    if (!consumeIf(Token::comma))
      break;
    if (rejectTokenAtStartOfLine(nextTok, "comma"))
      return failure();
    // For tuple imports, there may optionally be a trailing comma at the end of
    // the list.
    if (isTupleImport && getToken().is(Token::r_paren))
      break;
  } while (true);

  // Check for the end of the tuple import.
  if (isTupleImport &&
      parseToken(Token::r_paren, "expected ')' after import list"))
    return failure();
  return success();
}

/// Build a chain of nested ImportOps for the module path
/// \p modulePath (e.g. `a.b.c`) into \p dest's scope, reusing existing
/// ImportOps at shared prefixes. This is the resolved form of a plain
/// `import a.b.c`; it is built eagerly at parse time so the bound name `a`
/// (and `a.b`, `a.b.c`) are resolvable before any reference to them.
static void buildImportChain(ParserBase &p, ASTDecl &dest, OpBuilder builder,
                             const SharedState::ImportPath &modulePath,
                             mlir::Location loc) {
  assert(modulePath.relativeLevel == 0 && "import chains are absolute");
  ASTDecl *scope = &dest;
  ArrayRef<StringRef> components = modulePath.components;
  for (size_t i = 0, e = components.size(); i != e; ++i) {
    auto segName = StringAttr::get(p.getContext(), components[i]);

    // Reuse the ImportOp already bound at this scope; otherwise create a new
    // one.
    ASTDecl *node = nullptr;
    for (ASTDecl *d : scope->lookupInCurrentScope(segName)) {
      auto *importDecl = dyn_cast<ImportASTDecl>(d);
      if (importDecl && importDecl->isResolved()) {
        node = d;
        break;
      }
    }
    if (!node) {
      node = &p.getDeclResolver().createImportOp(
          *scope, builder, segName,
          ImportPathAttr::get(p.getContext(), /*relativeLevel=*/0,
                              components.take_front(i + 1)),
          loc);
    }

    // Descend so the next segment is gated as a child of this node.
    scope = node;
    builder = cast<ImportASTDecl>(scope)->getDeclEndBuilder();
  }

  p.shared.notifyListenerOnModuleImport(*scope, modulePath,
                                        p.shared.diags.convertLocToSMLoc(loc));
}

/// import_stmt ::=  "import" module ["as" identifier]
///                  ("," module ["as" identifier])*
/// module      ::=  (identifier ".")* identifier
ParseResult StmtParser::parseImportStmt() {
  SMLoc kwLoc = getToken().getLoc();
  consumeToken(Token::kw_import);

  if (failed(checkImportScope(kwLoc)))
    return failure();

  // Parse the next module to import.
  auto nextTok = getToken();
  do {
    if (nextTok.is(Token::comma) && rejectTokenAtStartOfLine(nextTok, "comma"))
      return failure();
    SMLoc importLoc = getToken().getLoc();
    SharedState::ImportPath modulePath;
    if (parseImportModuleName(modulePath, /*allowRelativeImport=*/false))
      return failure();

    auto moduleAttr = modulePath.toAttr(getContext());

    // Check for a name binding. 'import a.b.c as z' is a *leaf binding*: the
    // name 'z' binds the resolved (leaf) module directly, rather than 'import
    // a.b.c' which binds each module along the dotted path.
    std::optional<StringRef> boundModuleName;
    SMLoc boundNameLoc;
    nextTok = getToken();
    if (consumeIf(Token::kw_as)) {
      if (rejectTokenAtStartOfLine(nextTok, "'as' keyword"))
        return failure();
      boundModuleName = getTokenSpelling();
      boundNameLoc = getToken().getLoc();
      nextTok = getToken();
      if (parseIdentifier("expected name to bind import"))
        return failure();
      if (rejectTokenAtStartOfLine(nextTok, "bound import name"))
        return failure();
    }

    // Absolute `import`s are built into nested ImportOps at parse time, with no
    // UnresolvedImportOp placeholder. Resolve the target module first so a
    // missing module is reported eagerly (this locates the module file; it does
    // not parse its body). This one call records the dep edges for both
    // binding forms below.
    ModuleASTDecl &module = shared.importModule(
        modulePath, /*currentPackage=*/nullptr, importLoc, curDeclScope);

    if (!boundModuleName.has_value()) {
      // 'import a.b.c' binds the chain 'a' -> 'a.b' -> 'a.b.c' under the
      // first segment 'a'.
      buildImportChain(*this, *curDeclScope, builder, modulePath,
                       translateLocation(importLoc));
      continue;
    }

    // 'import a.b.c as z' binds a single gate 'z' -> 'a.b.c'; the names 'a'
    // and 'a.b' are not bound.
    getDeclResolver().createImportOp(*curDeclScope, builder,
                                     builder.getStringAttr(*boundModuleName),
                                     moduleAttr, translateLocation(importLoc));
    shared.notifyListenerOnModuleImport(module, modulePath, importLoc);
    // Index the bound alias name (`z` in `import a.b.c as z`) as a
    // reference to the imported module so hover/semantic tokens resolve it.
    if (boundNameLoc.isValid())
      shared.notifyListenerOnRef(&module, *boundModuleName, boundNameLoc);
    nextTok = getToken();
  } while (consumeIf(Token::comma));

  return success();
}

/// Parse a module name for use in an import statement.
/// module          ::=  (identifier ".")* identifier
/// relative_module ::=  "."* module | "."+
///
/// Relative forms are only allowed if allowRelativeImport is 'true'.
ParseResult
StmtParser::parseImportModuleName(SharedState::ImportPath &parsedName,
                                  bool allowRelativeImport) {
  // A functor used to signal to any parser listener that we're importing a
  // module.
  auto notifyListenerOfImport = [&]() {
    if (!shared.parserListener)
      return;
    SMLoc loc = getToken().getLoc();

    // If there isn't a module name, this is a top-level import.
    if (parsedName.components.empty() && parsedName.relativeLevel == 0)
      return shared.notifyListenerOnImport(loc);

    // Otherwise, this is importing from within a package.
    shared.notifyListenerOnImport(loc, [&]() -> ASTDecl & {
      auto *packageDecl = curDeclScope->getNearestDeclOfType<PackageASTDecl>();
      PackageOp curOp = packageDecl ? packageDecl->getOp() : nullptr;
      return shared.importModule(parsedName, curOp, loc);
    });
  };

  if (rejectTokenAtStartOfLine("module path"))
    return failure();

  // Cache whether we're parsing a relative import so we can emit a good
  // diagnostic if we're in a context where they're not permitted.
  SMLoc relativeErrorLoc = getToken().getLoc();
  bool parsedRelativeImport =
      getToken().is(Token::dot) || getToken().is(Token::dot_dot_dot);

  // Parse the relative '.' indicators that resolve to a parent package.
  while (true) {
    auto nextTok = getToken();
    if (consumeIf(Token::dot))
      parsedName.relativeLevel += 1;
    else if (consumeIf(Token::dot_dot_dot))
      parsedName.relativeLevel += 3;
    else
      break;
    if (rejectTokenAtStartOfLine(nextTok, "module path"))
      return failure();
  }

  // If we have a non-relative module name, or we require one, try to parse it.
  if (parsedName.relativeLevel == 0 || getToken().isIdentifier()) {
    // Parse the first module name.
    StringRef rootModuleName = getTokenSpelling();
    bool missingIdentifier = failed(parseIdentifier(
        "expected module name", /*loc=*/nullptr, /*forbidStartOfLine=*/true));
    notifyListenerOfImport();

    // If there was no identifier, then we're done.
    if (missingIdentifier)
      return failure();

    parsedName.components.push_back(rootModuleName);

    // Parse nested module names.
    auto nextTok = getToken();
    while (consumeIf(Token::dot)) {
      notifyListenerOfImport();

      if (rejectTokenAtStartOfLine(nextTok, "module path"))
        return failure();
      nextTok = getToken();

      parsedName.components.push_back(getTokenSpelling());
      if (parseIdentifier("expected module name"))
        return failure();

      if (rejectTokenAtStartOfLine(nextTok, "module path"))
        return failure();
      nextTok = getToken();
    }
  } else {
    notifyListenerOfImport();
  }

  if (parsedRelativeImport && !allowRelativeImport) {
    auto diag = emitError(relativeErrorLoc)
                << "relative imports must use 'from'";
    // If the user has provided a module name, emit a more helpful diagnostic
    // pointing them towards "from [.]+ import foo". If they've just written
    // "import [.]+" we can't point them towards valid syntax from here.
    auto moduleName = llvm::join(parsedName.components, ".");
    if (!moduleName.empty()) {
      diag << "; did you mean 'from "
           << std::string(parsedName.relativeLevel, '.') << " import "
           << moduleName << "'?";
    }
    return failure();
  }

  return success();
}

//===----------------------------------------------------------------------===//
// Definition statements
//===----------------------------------------------------------------------===//

/// Scan an initializer's argument list so copy and move synthesis can skip
/// unrelated signatures during struct body resolution. This only needs to rule
/// out definite non-candidates; leave ambiguous or malformed headers to normal
/// signature resolution.
static bool scanOrdinaryInitializer(ParserBase &p, size_t indent) {
  bool sawSpecialName = false;
  auto skipGroup = [&](Token::Kind closing, bool checkNames) {
    SmallVector<Token::Kind> closers{closing};
    p.consumeToken();
    while (p.getToken().isNot(Token::eof)) {
      Token token = p.consumeToken();
      switch (token.getKind()) {
      case Token::l_paren:
        closers.push_back(Token::r_paren);
        break;
      case Token::l_square:
        closers.push_back(Token::r_square);
        break;
      case Token::l_brace:
        closers.push_back(Token::r_brace);
        break;
      case Token::r_paren:
      case Token::r_square:
      case Token::r_brace:
        if (closers.pop_back_val() != token.getKind())
          return false;
        if (closers.empty())
          return true;
        break;
      default:
        if (checkNames && closers.size() == 1) {
          StringRef spelling = token.getSpelling().trim('`');
          sawSpecialName |= spelling == "copy" || spelling == "move";
        }
        break;
      }
    }
    return false;
  };

  if (p.getToken().is(Token::l_square) &&
      !skipGroup(Token::r_square, /*checkNames=*/false))
    return false;
  if (auto tokIndent = p.getToken().getIndentation();
      tokIndent && *tokIndent <= indent)
    return false;
  return p.getToken().is(Token::l_paren) &&
         skipGroup(Token::r_paren, /*checkNames=*/true) && !sawSpecialName;
}

ParseResult StmtParser::parseDefFnStmt(LexerCursor startCursor,
                                       size_t curIndent,
                                       bool mayHaveImplicitDecorator) {
  warnIfUnprefixedAsyncSpelling(getToken());
  if (consumeIf(Token::kw___async) && rejectTokenAtStartOfLine("'def' keyword"))
    return failure();
  consumeToken(); // Consume either 'def' or 'fn'.

  SMLoc loc;
  StringAttr baseName;
  // Reject a hard keyword as a free-function name
  bool nameIsKeyword = getToken().isKeyword();
  if (parseIdentifier(baseName, "expected function name", &loc,
                      /*forbidStartOfLine=*/true,
                      /*allowKeyword=*/true))
    return failure();

  // Canonicalize deprecated special-function spellings (e.g. '__del__') to
  // their canonical form as early as possible.
  if (StringRef canonical =
          SpecialFunctionInfo::getCanonicalSpelling(baseName.getValue());
      canonical != baseName.getValue())
    baseName = StringAttr::get(getContext(), canonical);

  if (nameIsKeyword && !isInTypeBody()) {
    emitError(loc) << "'" << baseName.getValue()
                   << "' cannot be used as a function name in this context";
  }

  // The parameter/argument list must begin on the same line as the function
  // name. Otherwise the decl-extent scan below (skipUntilIndentation) stops at
  // the start-of-line bracket and truncates the declaration, which surfaces as
  // a confusing internal error during signature resolution.
  if (getToken().is(Token::l_square) &&
      rejectTokenAtStartOfLine("parameter list"))
    return failure();
  if (getToken().is(Token::l_paren) &&
      rejectTokenAtStartOfLine("argument list"))
    return failure();

  // Create a op function with an empty signature so we have an IR construct to
  // work with.

  // Before resolution, we treat the function as having type ()->Error,
  // because parse or other errors forming the signature won't update the
  // representation.  This makes sure that the error case doesn't break
  // invariants (that functions always have a single result).
  MLIRContext *ctx = builder.getContext();
  auto errorType = builder.getType<TypeCheckErrorType>();
  auto valueTypes = FunctionType::get(ctx, ArrayRef<Type>(), {errorType});
  size_t numInputs = valueTypes.getNumInputs();
  SmallVector<PogMetadataAttr> argPogs(
      numInputs,
      PogMetadataAttr::get(StringAttr::get(ctx), PassingKind::PosOnly));
  auto pogList = PogListAttr::get(ctx, argPogs);
  auto metadata = FnOriginMetadataAttr::get(
      ctx, /*numImplicitOriginDecls=*/0, OriginSetAttr::get(ctx, {}),
      /*definesInteriorOrigins=*/false, NestedOriginAccess::Unrestricted);
  auto funcSig = FuncType::get(valueTypes, metadata, pogList);
  FnTypeGeneratorType signatureType = GeneratorType::get(
      /*inputParamTypes=*/{}, funcSig, PogListAttr::get(ctx));

  // Chain to the 'build' method below.
  auto emptyStr = StringAttr::get(ctx, "");
  auto fnOp = FnOp::create(builder, translateLocation(loc), emptyStr, emptyStr,
                           signatureType);

  // NOTE: We set an attribute named 'sym_namex' here instead of setting
  // 'sym_name' because we don't /know/ the symbol name on construction and need
  // to set it during signature resolution phase of the parser.
  //
  // Unfortunately, we cannot set it to null because that causes the SymbolTable
  // logic to be extremely cranky and breaks other MLIR invariants.
  //
  // We also cannot completely omit the symbol, because ODS is doing some clever
  // stuff to speed up attribute lookup.  That clever stuff requires that a slot
  // is filled in the attr dict, so we set this thing and remove it when the
  // real name is set.
  fnOp->removeAttr("sym_name");
  fnOp->setAttr("sym_namex", emptyStr /*StringArrayAttr::get(ctx, {})*/);
  fnOp.setSourceNameAttr(baseName);

  // Mark this function with an attribute if it's trait method with a non-empty
  // body.
  if (isa<TraitASTDecl>(curDeclScope))
    maybeMarkDefaultedTraitMethod(fnOp);

  // Record whether the header rules out a copy or move initializer.
  bool ordinaryInitializer =
      baseName == "__init__" && scanOrdinaryInitializer(*this, curIndent);

  // Skip the body of this definition: go to a token at the start of the next
  // line at the same indent level (or less) as the current definition.
  skipUntilIndentation(curIndent);
  ASTDecl &funcDecl =
      getDeclResolver().addDecl(fnOp, loc, baseName, curDeclScope, startCursor,
                                getLexer().getCursor(), curIndent);
  if (ordinaryInitializer)
    cast<DefASTDecl>(funcDecl).markOrdinaryInitializer();

  // If this is a non-@implicit initializer, mark it as explicit. This allows
  // overload resolution to avoid resolving the signature when checking for
  // implicit convertibility.
  if (baseName == "__init__" && !mayHaveImplicitDecorator)
    cast<DefASTDecl>(funcDecl).markExplicitInitializer();

  // Add an EndFnOp to the end of the body. This makes the function able to
  // verify clean, even if we don't body or signature resolve it.  We may end up
  // removing this when resolving the body.
  auto builder = OpBuilder::atBlockEnd(fnOp.getBody());
  EndFnOp::create(builder, fnOp.getLoc(), /*unresolved=*/true);

  // If this is a nested function, parse its body right now so captures can be
  // resolved correctly.
  if (curDeclScope->getNearestDeclOfType<DefASTDecl>())
    (void)getDeclResolver().resolveBody(funcDecl, loc);
  return success();
}

void StmtParser::maybeMarkDefaultedTraitMethod(FnOp fnOp) {
  // Save the current lexer state so we can restore it after inspection.
  LexerCursor savedCursor = getLexer().getCursor();

  // Skip tokens that compose a function signature. This is used as a helper
  // for determining whether a trait method provides an implementation or not.
  //
  // The actual implementation is exceedingly straightforward and will just
  // consume tokens up to and including the first ':' token as long as it's not
  // nested inside of any parens or square brackets.
  //
  // While this does technically allow syntactically invalid forms like:
  // def foo()[]:, def []()foo:, def foo[](): and others we don't care for the
  // purposes of marking a trait method as defaulted or not since later parsing
  // of the signature will result in a parser failure anyways and the simple
  // logic that is provided is capable of handling valid syntactic forms.
  auto skipSignature = [&]() {
    size_t parenDepth = 0;
    size_t squareDepth = 0;
    while (true) {
      switch (getToken().getKind()) {
      case Token::eof:
        return; // Unterminated signature – bail out gracefully.
      case Token::l_paren:
        ++parenDepth;
        consumeToken();
        break;
      case Token::r_paren:
        if (parenDepth)
          --parenDepth;
        consumeToken();
        break;
      case Token::l_square:
        ++squareDepth;
        consumeToken();
        break;
      case Token::r_square:
        if (squareDepth)
          --squareDepth;
        consumeToken();
        break;
      case Token::colon:
        if (parenDepth == 0 && squareDepth == 0) {
          consumeToken(Token::colon); // Eat the terminating ':'
          return;                     // Positioned at first token of the body.
        }
        consumeToken();
        break;
      default:
        consumeToken();
        break;
      }
    }
  };

  skipSignature();

  // Consume the doc string if present.
  StringRef docString;
  parseDocString(docString);

  // Mark the function as defaulted unless its body is explicitly empty.
  if (!getToken().is(Token::dot_dot_dot))
    fnOp.setDefaultedTraitFn(true);

  // Restore lexer state so normal parsing can continue unharmed.
  savedCursor.restore(getLexer());
}

/// var_decl_stmt ::= "var" identifier ":" expression ["=" expression]
///                 | "var" identifier "=" expression
ParseResult StmtParser::parseVarStmt(LexerCursor startCursor,
                                     size_t stmtIndent) {
  assert(!isa<DefASTDecl>(getParentDecl()) &&
         "var decls in functions are processed as expression statements");

  // Global var decls are allowed to have decorators, but nothing else.
  bool hasDecorators = startCursor != getLexer().getCursor();
  auto rejectDecorator = [&, declTok = getToken()]() {
    if (!hasDecorators)
      return;
    emitError(declTok.getLoc())
        << "'" << declTok.getSpelling()
        << "' statement does not support decorators; remove the decorator";
  };

  auto smLoc = consumeToken().getLoc();
  auto loc = translateLocation(smLoc);
  SMLoc identifierLoc;
  StringAttr name;
  if (parseIdentifier(name, "expected name for 'var' declaration",
                      &identifierLoc, /*forbidStartOfLine=*/true))
    return failure();

  if (isa<TraitASTDecl>(getParentDecl())) {
    rejectDecorator();
    emitError(loc, "traits do not support 'var' fields; use 'comptime' to "
                   "declare associated types");
    skipUntilIndentation(stmtIndent, /*stopOnSemicolon=*/true);
    return success();
  }

  if (auto *structDecl = dyn_cast<StructASTDecl>(&getParentDecl());
      structDecl && structDecl->getOp().isEnumOrUnion()) {
    rejectDecorator();
    emitError(loc, structDecl->getOp().isEnum()
                       ? "enums do not support 'var' fields; use 'union' to "
                         "store case payloads"
                       : "unions do not support 'var' fields; store state in "
                         "a case payload");
    skipUntilIndentation(stmtIndent, /*stopOnSemicolon=*/true);
    StringRef ignoredDocString;
    parseDocString(ignoredDocString);
    return success();
  }

  auto unresolvedType = UnresolvedType::get(getContext());
  // If we're in a struct, then this is a field declaration.
  Operation *declOp;
  if (isa<StructASTDecl>(getParentDecl())) {
    declOp = StructFieldOp::create(builder, loc, name, unresolvedType);

    // Skip the body of this definition: go to a token the starts a line at the
    // same indent level (or less) as the current definition.
    skipUntilIndentation(stmtIndent, /*stopOnSemicolon=*/true);
  } else {
    emitError(loc, "global variables are not supported; move this into "
                   "a function body or use 'comptime' to declare a constant");
    skipUntilIndentation(stmtIndent, /*stopOnSemicolon=*/true);
    return success();
  }

  // Remember that we parsed this declaration so we can finish type checking it
  // when it gets referenced.
  // If the declaration is in a function body, we delay adding it until after
  // resolving the RHS, so that the RHS can reference any identifiers that the
  // decl is shadowing.
  ASTDecl &decl =
      getDeclResolver().addDecl(declOp, smLoc, name, curDeclScope, startCursor,
                                getLexer().getCursor(), stmtIndent);

  auto *varDecl = dyn_cast<VarASTDecl>(&decl);
  if (!varDecl) {
    // Parse docstrings for struct fields here.
    parseDocString(decl);
    return success();
  }
  VarDeclOp varOp = varDecl->getOp();

  // Local variable declarations inside functions are lexically resolved, so
  // fully resolve the decl now. If an error occurs, skip the declaration and
  // keep parsing to emit as many diagnostics as possible.
  auto declParseError = [&] {
    decl.setErroneous();
    skipUntilIndentation(stmtIndent, /*stopOnSemicolon=*/true);
    return success();
  };

  // Parse the type if present.
  ASTType parsedType;
  IREmitter emitter = getEmitter();
  if (consumeIf(Token::colon)) {
    ExprNode *typeExpr = nullptr;
    if (parseExpression(typeExpr, stmtIndent))
      return declParseError();
    parsedType = emitter.emitExprType(typeExpr, TypeStrictness::kConcrete);
    if (!parsedType)
      return declParseError();
  }

  // Parse the initializer if present.
  ExprNode *initExpr = nullptr;
  if (consumeIf(Token::equal)) {
    if (parseVarInitExpression(initExpr, stmtIndent))
      return declParseError();
  }

  // Now that parsing succeeded, we do IR emission and semantic processing.

  // Handle the initializer if present.
  if (initExpr) {
    // If we have a type, then emit directly into the LValue.  Otherwise emit
    // into the varOp to infer its type.
    ExprDest dest(EC_VarInit);
    ExprContext exprContext = EC_VarInit;
    if (parsedType) {
      varOp.changeElementType(parsedType);
      dest = ExprDest(MLValue(varOp), exprContext);
    } else {
      // If we don't, we emit into the varOp itself, because this will infer the
      // type of the varOp from the initializer expression.
      dest = ExprDest(varOp, exprContext);
    }

    if (!emitter.emitExpr(initExpr, dest))
      return declParseError();

    assert(!isa<UnresolvedType>(varOp.getType().getElementType()) &&
           "RValue emission should have inferred var type");

  } else if (parsedType) {
    varOp.changeElementType(parsedType);
  } else {
    // If there was neither a type or initializer, reject the var.
    emitError(varOp.getLoc(),
              "declaration must have either a type or an initializer");
    return declParseError();
  }

  // Now mark the decl as fully resolved.
  decl.resolvedness = DeclResolvedness::body;

  shared.notifyListenerOnVariableDecl(decl, identifierLoc);
  return success();
}

// Parse the targets for an alias declaration stmt, if this is a single target
// alias declaration (either a parametric alias or a single identifier), return
// the name for the target, else return a ExprNode* for the target expression.
static ParseResult
parseAliasDeclTargetsExpr(ParserBase &p,
                          SmartVariant<StringRef, ExprNode *> &result,
                          size_t stmtIndent) {

  if (p.getLexer().getToken().isIdentifier()) {
    if (p.rejectTokenAtStartOfLine("identifier"))
      return failure();
    LexerCursor cursor(p.getLexer());
    result = p.consumeIdentifier().getSpelling();
    // One of the cases below:
    // 1. alias P[a: Int, //, ..]
    // 2. alias P = ...
    // 3. alias P : Bool ...
    // 4. alias P where ... = ...  ('where' is a soft keyword)
    Token nextTok = p.getLexer().getToken();
    if (nextTok.is(Token::l_square) || nextTok.is(Token::equal) ||
        nextTok.is(Token::colon) ||
        (nextTok.isIdentifier() && nextTok.getSpelling() == "where"))
      return success();

    // Not a parametric alias, restored the consumed token and parse a target
    // list as usual.
    cursor.restore(p.getLexer());
  }

  ExprNode *targetList;
  LogicalResult ret = p.parseTargetListExpr(targetList, stmtIndent);
  result = targetList;
  return ret;
}

ParseResult StmtParser::parseAliasDeclStmtBody(LexerCursor startCursor,
                                               size_t stmtIndent, SMLoc kwLoc) {
  // The 'alias' or 'comptime' keyword was already consumed by the caller.
  Location loc = translateLocation(kwLoc);

  SmartVariant<StringRef, ExprNode *> parseResult;
  if (failed(parseAliasDeclTargetsExpr(*this, parseResult, stmtIndent)))
    return failure();

  if (auto targetExpr = dyn_cast<ExprNode *>(parseResult)) {
    if (!consumeIf(Token::equal)) {
      emitError(kwLoc, "expected '=' after comptime declaration");
      return failure();
    }

    // Reject the stmt if it is in a struct/trait, resolving them eagerly can
    // easily lead to parser cycles.
    if (isa<StructASTDecl, TraitASTDecl>(parentDecl)) {
      emitError(kwLoc,
                isa<StructASTDecl>(parentDecl)
                    ? "'comptime' constants inside structs must be declared "
                      "separately; break this into individual declarations"
                    : "a trait's associated types must be declared separately; "
                      "break this into individual declarations");
      return failure();
    }

    // Parser the initializer pvalue and destructuring it eagerly.
    ExprNode *initExpr;
    if (parseVarInitExpression(initExpr, stmtIndent))
      return failure();
    IREmitter emitter = getParamEmitter(EC_AliasValue);
    PValue initPVal = emitter.emitExprPValue(initExpr, EC_AliasValue);
    if (!initPVal)
      return failure();

    return emitter.emitDestructuringPValue(initPVal, targetExpr);
  };

  // Else, do lazy resolution for a single target alias declaration.
  StringAttr name = builder.getStringAttr(cast<StringRef>(parseResult));

  // Before parsing the rest of the alias, the type is unresolved and value is
  // UnresolvedAliasValueAttr.
  auto type = UnresolvedType::get(getContext());

  // TODO(fixme): currently, we cannot rely on looking up name collisions of
  // aliases because of things like this:
  // def foo():
  //     def bar():
  //         alias z = __mlir_attr.`0: index`
  //     alias z = __mlir_attr.`1: index`
  // So we treat them as implicitly declared to force a mangling. We could
  // probably fix this when parameters stop being non-lexical.
  StringAttr mangledName = parentDecl.mangleParamName(name.strref());
  auto decl = ParamDeclAttr::get(mangledName, type);
  auto declOp = AliasDeclOp::create(builder, loc, decl);

  // Skip the body of this definition: go to a token the starts a line at the
  // same indent level (or less) as the current definition.
  bool isDefaultedAlias = false;
  llvm::unique_function<bool()> defaultAliasDetector = {};
  if (isa<TraitASTDecl>(curDeclScope)) {
    defaultAliasDetector = [&]() -> bool {
      // if we found one `=`
      if (getToken().is(Token::equal))
        isDefaultedAlias = true;
      // Keep parsing.
      return false;
    };
  }
  skipUntilIndentation(stmtIndent, /*stopOnSemicolon=*/true,
                       std::move(defaultAliasDetector));
  declOp.setDefaultedAssociatedAlias(isDefaultedAlias);
  // Skip the trailing docstring if it has one. We treat these as part of the
  // alias decl.
  (void)consumeIf(Token::string);

  // Remember that we parsed this declaration so we can finish type checking it
  // when it gets referenced.
  getDeclResolver().addDecl(declOp, kwLoc, name, curDeclScope, startCursor,
                            getLexer().getCursor(), stmtIndent);
  return success();
}

/// Parse a `struct`, an `enum` or a `union` declaration. Union and enum
/// cases declare the state of their struct.
ParseResult StmtParser::parseStructStmt(LexerCursor startCursor,
                                        size_t curIndent) {
  Token::Kind keyword = getToken().getKind();
  bool isEnum = keyword == Token::kw_enum || keyword == Token::kw___enum;
  bool isUnion = keyword == Token::kw_union || keyword == Token::kw___union;
  StringRef kind = isUnion ? "union" : isEnum ? "enum" : "struct";

  // We don't support non-top level structs (yet?).
  bool nestFailure = false;
  if (isa<StructASTDecl>(getParentDecl())) {
    emitTokenError("nested " + kind + " not supported here");
    nestFailure = true;
  } else if (isa<TraitASTDecl>(getParentDecl())) {
    emitTokenError("nested " + kind + " in a trait not supported here");
    nestFailure = true;
  } else if (isa<DefASTDecl>(getParentDecl())) {
    emitTokenError(kind + " inside a function not supported here");
    nestFailure = true;
  }
  if (keyword == Token::kw___enum) {
    SMLoc enumLoc = getToken().getLoc();
    shared.emitWarning(enumLoc, "'__enum' is deprecated; use 'enum'")
        << FixIt::replaceToken(enumLoc, "enum");
  }
  if (keyword == Token::kw___union) {
    SMLoc unionLoc = getToken().getLoc();
    shared.emitWarning(unionLoc, "'__union' is deprecated; use 'union'")
        << FixIt::replaceToken(unionLoc, "union");
  }
  consumeToken(keyword);

  SMLoc smLoc;
  StringAttr nameAttr;
  if (parseIdentifier(nameAttr, "expected " + kind + " name", &smLoc,
                      /*forbidStartOfLine=*/true)) {
    return failure();
  }

  // The parameter list must begin on the same line as the struct name;
  // otherwise the decl-extent scan below truncates the declaration at the
  // start-of-line bracket, surfacing as a confusing internal error during
  // signature resolution.
  if (getToken().is(Token::l_square) &&
      rejectTokenAtStartOfLine("parameter list"))
    return failure();

  auto loc = translateLocation(smLoc);

  auto newStruct = StructDeclOp::create(builder, loc, nameAttr);
  newStruct.setIsEnum(isEnum);
  newStruct.setIsUnion(isUnion);

  // Skip the body of this definition: go to a token the starts a line at the
  // same indent level (or less) as the current definition.
  skipUntilIndentation(curIndent);

  if (nestFailure) {
    getDeclResolver().addErroneousDecl(nameAttr.getValue(), smLoc,
                                       curDeclScope);
  } else {
    // Remember that we parsed this declaration so we can finish type checking
    // it when it gets referenced.
    getDeclResolver().addDecl(newStruct, smLoc, nameAttr, curDeclScope,
                              startCursor, getLexer().getCursor(), curIndent);
  }
  return success();
}

/// enum_case  ::= "case" identifier
/// union_case ::= "case" identifier "(" [type_list] ")"
/// type_list  ::= expression ("," expression)* [","]
///
/// As for a field, only the name is parsed here: the rest of the line is parsed
/// when the enum or union resolves its cases, so that a payload can name any
/// member.
ParseResult StmtParser::parseEnumCaseStmt(size_t stmtIndent) {
  LexerCursor caseCursor = getLexer().getCursor();
  consumeToken(Token::kw_case);

  if (!getToken().isIdentifier() || getToken().isStartOfLine()) {
    emitError(getTokenLocOrEndOfPreviousLineIfOnNewLine())
        << getMalformedCaseMessage(
               cast<StructASTDecl>(getParentDecl()).getOp());
    skipUntilIndentation(stmtIndent, /*stopOnSemicolon=*/true);
    StringRef ignoredDocString;
    parseDocString(ignoredDocString);
    return success();
  }

  StringAttr name;
  SMLoc nameLoc;
  if (parseIdentifier(name, "internal error: checked above", &nameLoc))
    return failure();
  skipUntilIndentation(stmtIndent, /*stopOnSemicolon=*/true);

  auto caseOp = EnumCaseOp::create(builder, translateLocation(nameLoc), name,
                                   /*payloadTypes=*/nullptr,
                                   /*docString=*/nullptr);
  // The decl is unlisted: a case is not itself a member but is used to
  // generate the member of its name (a `comptime` value or a static
  // constructor), which is the one that name lookup finds.
  (void)getDeclResolver().addDecl(caseOp.getOperation(), nameLoc, StringAttr(),
                                  curDeclScope, caseCursor,
                                  getLexer().getCursor(), stmtIndent);
  // A case op is not an `ASTDeclInterface`, so set its doc string here.
  StringRef docString;
  parseDocString(docString);
  if (!docString.empty()) {
    Location loc = shared.diags.translateLocation(
        lexer.getStringLiteralStartLoc(docString));
    caseOp.setDocStringAttr(DocStringAttr::get(
        StringAttr::get(getContext(), lexer.getStringLiteralValue(docString)),
        dyn_cast<FileLineColLoc>(loc)));
  }
  return success();
}

ParseResult StmtParser::parseTraitStmt(LexerCursor startCursor,
                                       size_t curIndent) {
  // We don't support non-top level traits (yet?).
  if (!isa<FileModuleASTDecl>(getParentDecl()))
    emitTokenError("nested trait not supported here");

  consumeToken(Token::kw_trait);

  SMLoc smLoc;
  StringAttr nameAttr;
  if (parseIdentifier(nameAttr, "expected trait name", &smLoc,
                      /*forbidStartOfLine=*/true))
    return failure();
  auto loc = translateLocation(smLoc);

  auto newTrait = TraitDeclOp::create(builder, loc, nameAttr);

  // Skip the body of this definition: go to a token the starts a line at the
  // same indent level (or less) as the current definition.
  skipUntilIndentation(curIndent);

  // Remember that we parsed this declaration so we can finish type checking it
  // when it gets referenced.
  getDeclResolver().addDecl(newTrait, smLoc, nameAttr, curDeclScope,
                            startCursor, getLexer().getCursor(), curIndent);
  return success();
}

ParseResult StmtParser::parseExtensionStmt(LexerCursor startCursor,
                                           size_t curIndent) {
  // We don't support non-top level extensions. One day this might be useful
  // to enable the user to mimic implicit trait conformance. But this is not
  // that day.
  bool nestFailure = false;
  if (isa<StructASTDecl>(getParentDecl())) {
    emitTokenError("nested extension not supported here");
    nestFailure = true;
  } else if (isa<TraitASTDecl>(getParentDecl())) {
    emitTokenError("nested extension in a trait not supported here");
    nestFailure = true;
  } else if (isa<DefASTDecl>(getParentDecl())) {
    emitTokenError("extension inside a function not supported here");
    nestFailure = true;
  }
  consumeToken(Token::kw___extension);

  SMLoc nameSMLoc;
  // Unprefixed/unsuffixed name. `extension Spaceship`'s base name is Spaceship.
  StringAttr targetStructNameAttr;
  if (parseIdentifier(targetStructNameAttr, "expected extension name",
                      &nameSMLoc, /*forbidStartOfLine=*/true))
    return failure();

  auto loc = translateLocation(nameSMLoc);

  StringAttr nameAttr =
      shared.getExtensionName(targetStructNameAttr.getValue());

  // Note that this is using the unique name, not the base name.
  // Further below, we'll still add it to the parent ASTDecl with the base name.
  // This is different than other constructs, where the ASTDecl knows them by
  // their true name.
  // TODO(MOCO-522): This is arcana, reference some central docs here and
  // everywhere else this comes into play
  auto extensionDeclOp =
      ExtensionDeclOp::create(builder, loc, nameAttr, targetStructNameAttr);

  // Skip the body of this definition: go to a token the starts a line at the
  // same indent level (or less) as the current definition.
  skipUntilIndentation(curIndent);

  if (nestFailure) {
    getDeclResolver().addErroneousDecl(targetStructNameAttr.getValue(),
                                       nameSMLoc, curDeclScope);
  } else {
    // The parent ASTDecl knows this ExtensionDeclOp by the name e.g.
    // "extension:MyStruct". This might not be unique; there can be multiple
    // extensions for the same struct.
    // TODO(MOCO-522): This is arcana, reference some central docs here and
    // everywhere else this comes into play
    ASTDecl &decl = getDeclResolver().addDecl(
        extensionDeclOp, nameSMLoc, nameAttr, curDeclScope, startCursor,
        getLexer().getCursor(), curIndent);
    getDeclResolver().registerExtensionDecl(decl);
  }
  return success();
}

ParseResult StmtParser::parseClassStmt(LexerCursor startCursor,
                                       size_t curIndent) {
  emitTokenError("classes are not supported yet");
  consumeToken(Token::kw_class).getLoc();

  // Skip the body of this definition: go to a token the starts a line at the
  // same indent level (or less) as the current definition.
  skipUntilIndentation(curIndent);
  return success();
}

/// An MLIR region declaration defines a single block region body as a suite
/// with the declaration arguments corresponding to the region arguments. It is
/// used to define regions for MLIR operations.
///
/// region_stmt ::= "__mlir_region" identifier "(" [argument_list] ")" ":" suite
ParseResult StmtParser::parseMLIRRegionStmt(LexerCursor startCursor,
                                            size_t curIndent) {
  SMLoc loc = consumeToken(Token::kw___mlir_region).getLoc();

  // We will be moving the builder into the contained region, so save it here.
  llvm::SaveAndRestore builderSaver(builder);

  // Resolve the signature and the body immediately.
  StringAttr identifier;
  if (parseIdentifier(identifier, "expected a region name") ||
      parseToken(Token::l_paren, "expected '(' for parameter list"))
    return failure();

  // Create the decl corresponding to the region declaration.
  auto op = UnboundRegionOp::create(builder, translateLocation(loc));
  ASTDecl &decl =
      getDeclResolver().addDecl(op, loc, identifier, curDeclScope, startCursor,
                                getLexer().getCursor(), curIndent);
  decl.resolvedness = DeclResolvedness::body;

  // Parse the argument list if present.
  struct RegionArgument {
    StringAttr name;
    SMLoc loc;
  };
  SmallVector<RegionArgument> args;
  SmallVector<Type> argTypes;
  SmallVector<Location> argLocs;
  if (!consumeIf(Token::r_paren)) {
    // Parse simple argument: MLIR operations don't have input conventions.
    auto parseArg = [&]() -> ParseResult {
      RegionArgument &arg = args.emplace_back();
      ExprNode *typeExpr;
      if (getLocation(arg.loc) ||
          parseIdentifier(arg.name, "expected an identifier") ||
          parseToken(Token::colon, "expected ':' after region argument") ||
          parseExpression(typeExpr))
        return failure();
      ASTType type =
          getEmitter().emitExprType(typeExpr, TypeStrictness::kConcrete);
      if (!type)
        return failure();
      argTypes.push_back(type);
      argLocs.push_back(translateLocation(arg.loc));
      return success();
    };
    if (parseCommaSeparatedList(parseArg, Token::r_paren))
      return failure();
    consumeToken(Token::r_paren);
  }

  builder.createBlock(&op.getRegion());
  for (auto [regionArg, parsedArg] :
       llvm::zip(op.getRegion().addArguments(argTypes, argLocs), args)) {
    // Add the declaration for the argument within the region declaration.
    getDeclResolver().addFullyResolvedDecl(SRValue(regionArg), parsedArg.name,
                                           parsedArg.loc, &decl);
  }

  if (parseToken(Token::colon, "expected ':' after region argument list"))
    return failure();
  StmtParser parser(lexer, decl, getRaiseContext());
  return parser.parseLocalScopeSuite(curIndent);
}

//===----------------------------------------------------------------------===//
// List/Dict/Set Comprehensions
//===----------------------------------------------------------------------===//

static LogicalResult emitIfClause(StmtParser &stmtEmitter,
                                  const ComprehensionClause &clause,
                                  std::function<LogicalResult()> callback) {
  auto location = stmtEmitter.translateLocation(clause.kwLoc);
  auto emitter = stmtEmitter.getEmitter();

  RValue condI1RVal = emitter.emitExprScalarBool(clause.expr, EC_BoolCondition);
  if (!condI1RVal)
    return failure();
  SRValue condRVal =
      emitter.emitSRValue({condI1RVal, clause.expr}, EC_BoolCondition);
  if (!condRVal)
    return failure();

  return success((bool)HLCF::IfOp::create(
      *emitter.builder, location, TypeRange(), condRVal,
      [&]() -> LogicalResult {
        llvm::SaveAndRestore builderSaver(stmtEmitter.getBuilder());
        stmtEmitter.getBuilder().setInsertionPointToStart(
            emitter.builder->getInsertionBlock());
        if (failed(callback()))
          return failure();
        HLCF::YieldOp::create(*emitter.builder, location);
        return success();
      },
      [&]() -> LogicalResult {
        HLCF::YieldOp::create(*emitter.builder, location);
        return success();
      }));
}

/// Emit the clauses for a comprehension expression, then call the callback.
static LogicalResult
emitComprehensionsAnd(StmtParser &stmtEmitter,
                      ArrayRef<ComprehensionClause> clauses,
                      std::function<LogicalResult()> callback) {
  // If we ran out of clauses, then we're bottomed out at the callback.  Invoke
  // it and be done.
  if (clauses.empty())
    return callback();

  auto clause = clauses.front();
  switch (clause.kind) {
  case ComprehensionClause::kFor: {
    // Emit the for statement with a body the processes the rest of the clauses.
    auto forStmt = stmtEmitter.emitForStmt(
        clause.kwLoc, clause.forPattern, clause.expr, [&]() -> LogicalResult {
          return emitComprehensionsAnd(stmtEmitter, clauses.drop_front(),
                                       callback);
        });
    return success((bool)forStmt);
  }
  case ComprehensionClause::kIf:
    return emitIfClause(stmtEmitter, clause, [&]() -> LogicalResult {
      return emitComprehensionsAnd(stmtEmitter, clauses.drop_front(), callback);
    });
  }
  llvm_unreachable("unhandled comprehension clause kind");
}

/// Emit a comprehension expression into the specified emitter.  If a
/// contextual type is known, 'expectedType' is non-null.
static AnyValue emitComprehension(const ComprehensionNode *node, ExprDest &dest,
                                  IREmitter &emitter) {
  auto &shared = emitter.shared;
  auto loc = node->getLoc();
  auto location = shared.translateLocation(loc);

  // Comprehensions are more like a statement then they are an expression.
  // we can't emit them into PValue contexts until we have generalized PValue
  // support ala:
  // https://www.notion.so/modularai/Generalized-PValue-Support-62c85f77f13c4d9bad30e398f04ce1a9
  if (!emitter.builder) {
    emitter.emitError(loc,
                      "list comprehension must execute in runtime contexts; "
                      "remove 'comptime' and move this into a function body")
        << node->getRange();
    return {};
  }

  // The general structure we emit for '[x*x for x in range(10) if x != 4]' is:
  //   var result = Collection()
  //   for x in range(10):
  //     if x != 4:
  //       result.append(x*x)
  //   "return" result
  //
  // The `Collection` is a type that implements `__init__` and `append`. It can
  // be inferred from context, but otherwise defaults to List[T] (where T is the
  // element type of x*x).  This is a bit awkward because we cannot know the
  // type of 'result' until we emit all the other stuff.
  const char *emptyString = ""; // make sure we have a nul on this.
  Lexer lexer(shared.diags, emptyString, emptyString);
  StmtParser stmtEmitter(lexer, emitter);

  // We're going to emit a bunch of stuff below but need a cursor to know where
  // to put the temporary for the collection and the constructor call.  Emit a
  // temporary operation so we can find it later.
  auto cursor = LIT::ReturnOp::create(stmtEmitter.getBuilder(), location,
                                      ArrayRef<Value>());
  IREmitter cursorEmitter(emitter.declScope, OpBuilder(cursor),
                          emitter.getRaiseContext());
  DebugInfo::DIBuilder cursorDIBuilder(emitter.getContext());
  if (shared.diBuilder)
    cursorDIBuilder = shared.diBuilder->copy();

  // Start out the result collection with an inferred type if it isn't known.
  auto inferCollectionType = [&](ASTType eltType, ASTType valType) -> ASTType {
    // Use the contextual type if it is known.
    if (auto expectedType = dest.getExpectedTypeIfSpecified())
      return expectedType;

    // Otherwise default to List[T], Set[T] or Dict[K, V].
    ASTType defaultType;
    if (node->kind == ExprNode::kListComprehension)
      defaultType = shared.getStandardCollectionType(loc, "List");
    else if (node->kind == ExprNode::kSetComprehension)
      defaultType = shared.getStandardCollectionType(loc, "Set");
    else if (node->kind == ExprNode::kDictComprehension)
      defaultType = shared.getStandardCollectionType(loc, "Dict");
    else
      llvm_unreachable("unhandled comprehension kind");
    if (!defaultType)
      return {};

    // Form T[eltType] syntactically and emit it.
    SyntheticNode collTypeExpr(loc, PValue(defaultType));
    SyntheticNode eltTypeExpr(loc, PValue(eltType));
    SyntheticNode valTypeExpr(loc, PValue(valType));
    Operand subscriptOperand[] = {
        {&eltTypeExpr, loc, ArgUnpackStyle::kPositional},
        {&valTypeExpr, loc, ArgUnpackStyle::kPositional}};
    SubscriptNode subscript(&collTypeExpr, loc,
                            node->kind == ExprNode::kDictComprehension
                                ? ArrayRef<Operand>(subscriptOperand)
                                : ArrayRef<Operand>(subscriptOperand[0]),
                            loc);
    return stmtEmitter.getParamEmitter(EC_CollectionCompElt)
        .emitExprType(&subscript, TypeStrictness::kConcrete);
  };

  // Dummy node with the correct location.
  SyntheticNode exprNode(loc);
  MLValue collectionMLValue;

  // This emits the body of the comprehension in the context of the clauses.
  auto emitBody = [&]() -> LogicalResult {
    auto emitter = stmtEmitter.getEmitter();
    auto elementExpr = emitter.emitExprCValue(node->expr, EC_CollectionCompElt);
    if (!elementExpr)
      return failure();

    CValue valueExpr;
    ASTType valueType;
    if (node->kind == ExprNode::kDictComprehension) {
      valueExpr = emitter.emitExprCValue(node->valueExpr, EC_CollectionCompElt);
      if (!valueExpr)
        return failure();
      valueType = valueExpr.getRValueType();
    }

    // If we had no expected type, then assign the default collection type now.
    auto collectionType =
        inferCollectionType(elementExpr.getRValueType(), valueType);
    if (!collectionType)
      return failure();

    // Now that we know the collection type, we can materialize the temporary
    // with the right type (which might also reuse an existing buffer). Note
    // that this uses cursorEmitter so the temp gets emitted to the right spot.
    {
      // Make sure any synthesized declarations have the right debug info scope
      // from the cursor position.
      std::unique_ptr<DebugInfo::DIBuilder> newDIBuilder;
      if (shared.diBuilder)
        newDIBuilder = std::make_unique<DebugInfo::DIBuilder>(cursorDIBuilder);

      llvm::SaveAndRestore keep(shared.diBuilder, std::move(newDIBuilder));
      collectionMLValue =
          dest.getMLValueForResult(loc, collectionType, cursorEmitter);
    }

    // Okay we know the collection has a type, emit the insertion method call.
    // Use dict.__setitem__(key, value) for dict comprehensions.
    if (node->kind == ExprNode::kDictComprehension) {
      CallOperands operands(CallSyntax::kMethodCall, &exprNode,
                            EC_CollectionCompElt,
                            {{collectionMLValue, &exprNode},
                             {elementExpr, &exprNode},
                             {valueExpr, &exprNode}});
      operands.hasSelfOperand = true;
      emitter.emitNamedMethodCall("__setitem__", std::move(operands));
    } else {
      // Use list.append(elt) or set.add(elt) for list and set comprehensions.
      CallOperands operands(
          CallSyntax::kMethodCall, &exprNode, EC_CollectionCompElt,
          {{collectionMLValue, &exprNode}, {elementExpr, &exprNode}});
      operands.hasSelfOperand = true;
      const char *name =
          node->kind == ExprNode::kListComprehension ? "append" : "add";
      emitter.emitNamedMethodCall(name, std::move(operands));
    }

    return success();
  };

  if (failed(emitComprehensionsAnd(stmtEmitter, node->clauses, emitBody)))
    return {};

  // Leave the caller's IREmitter at the right place to continue emitting.
  emitter.builder = stmtEmitter.getBuilder();

  // Now that we know we have the collection type, emit the call to the
  // initializer at the cursor.
  ExprDest ctorDest(collectionMLValue, EC_CollectionCompElt);
  cursorEmitter.emitConstructorCall(
      collectionMLValue.getRValueType(),
      CallOperands(CallSyntax::kTypeCall, &exprNode, std::move(ctorDest)));

  // Finally, we can nuke the cursor.
  cursor->erase();

  // Success! Return ownership of the result expression.
  return MRValue(collectionMLValue);
}

AnyValue ComprehensionNode::emitIR(ExprDest &dest, IREmitter &emitter) const {
  // emitComprehension is defined in the statement emission file.
  AnyValue result = emitComprehension(this, dest, emitter);
  return emitter.emitResult(result, this, dest);
}

//===----------------------------------------------------------------------===//
// Entry point to this file
//===----------------------------------------------------------------------===//

/// Parse a 'suite' production into the declaration specified by `ASTDecl`.
/// This is the main entrypoint to this file.
ParseResult ParserBase::parseSuite(ASTDecl &containingDecl) {
  // If the context is a raising function, then use it as the raiseContext for
  // the StmtParser.
  auto fn = dyn_cast<DefASTDecl>(&containingDecl);
  RaiseContext raiseContext(fn ? fn->getOp() : FnOp());
  StmtParser parser(lexer, containingDecl,
                    fn && fn->getOp().isThrows() ? &raiseContext : nullptr);

  // Parse the docstring if present.
  parser.parseDocString(containingDecl);

  // Parse the remaining body of the declaration.
  return parser.parseSuite(containingDecl.getIndentation());
}
