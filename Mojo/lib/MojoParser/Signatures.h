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
// This contains logic for parsing and type checking and IR building of
// signatures for structs, functions, and function types.
//
//===----------------------------------------------------------------------===//

#ifndef KGEN_MOJOPARSER_SIGNATURES_H
#define KGEN_MOJOPARSER_SIGNATURES_H

#include "DeferredTypingContext.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/LITDialect/LITAttrs.h"
#include "Mojo/LITDialect/SpecialFunctions.h"
#include "Mojo/MojoParser/ASTType.h"
#include "Mojo/MojoParser/Lexer.h"

#include <optional>

namespace mlir {
class raw_indented_ostream;
} // namespace mlir

namespace M::KGEN::LIT {
class ASTDecl;
class ASTType;
class DefASTDecl;
class IREmitter;
class ExprNode;
class FnTypeGeneratorType;
class ParserBase;

//===----------------------------------------------------------------------===//
// Argument and Parameter List Parsing
//===----------------------------------------------------------------------===//

/// This specifies the handling of keyword arguments in a list.
enum class KWArgHandling {
  kInferred,            //< before a standalone '//'
  kPositionalOnly,      //< before a standalone '/'
  kPositionalOrKeyword, //< before a standalone '*'
  kKeywordOnly          //< after a standalone '*'
};

enum class KWArgMarkerInfo {
  kNotMarker,  //< This is a normal argument.
  kSlashSlash, //< This argument is a standalone '//' marker.
  kSlash,      //< This argument is a standalone '/' marker.
  kStar,       //< This argument is a standalone '*' marker.
};

enum class ArgListKind {
  kParamList,         //< parameter list like `[x: Int, y: Int]`
  kArgList,           //< argument list like `(x: Int, y: Int)`
  kFnTypeArgList,     //< def type, like `def (Int, y: Float)`
  kFnTypeParamList,   //< def type, like `def [Int, y: Float](x: Int)`
  kBareLambdaArgList, //< argument list like `lambda x, y: x+y`
};

enum class CaptureConvention : uint8_t {
  kConventionMove = 0,
  kConventionMut = 1,
  kConventionCopy = 2,
  kConventionRead = 3,
  kConventionRef = 4,
  kConventionTrivialCopy = 5,
  kConventionUnspecified = 6
};

/// Note that this type may be stored in bump pointer allocated state, so it
/// cannot have a destructor!
struct ParsedConstraint {
  SMLoc loc;
  /// The condition. Null when the condition is implied rather than written,
  /// as it is for a `not Trait` conformance entry: the clause exists only to
  /// carry its `message`.
  ExprNode *propExpr = nullptr;
  /// Optional user-provided failure message, from either the
  /// `where (condition, "message")` or the `where condition else "message"`
  /// form. Null if no message was written.
  StringAttr message;

  /// Parse a `where` clause's condition and its optional message.
  ParseResult parse(ParserBase &p, std::optional<size_t> stmtIndent);

  /// Split the already-parsed `where` expression into `propExpr` (the
  /// condition) and `message`. `parsed` carries a message when it has the
  /// shape `(condition, "message")` -- a parenthesized two-element tuple whose
  /// second element is a string literal; any other expression is the bare
  /// condition. A tuple whose second element is not a string literal is a
  /// targeted error (only string-literal messages are supported).
  ///
  /// The other spelling, `where condition else "message"`, is left to
  /// `parseElseMessage`: the `else` suffix is shared with the `not Trait`
  /// conformance opt-out, so the two are parsed separately.
  ParseResult extractParenthesizedMessage(ParserBase &p, ExprNode *parsed);

  /// Consume an optional `else "message"` suffix into `message`. An already
  /// set `message` means a parenthesized message was written too, which is an
  /// error. `what` names the construct carrying the message, for diagnostics.
  ParseResult parseElseMessage(ParserBase &p, std::optional<size_t> stmtIndent,
                               StringRef what = "a 'where' clause");

  /// Print the constraint for debugging.
  void print(mlir::raw_indented_ostream &os) const;
  LLVM_DUMP_METHOD void dump() const;
};

/// Parsing support for a function argument and parameter:
///
/// argument_list      ::= argument ("," argument)*
/// argument           ::= "/" | "*"
/// argument           ::= [argument_convention] [argument_variadic] identifier
///                        [argument_type] ["=" expression]
/// argument_convention ::= "var" | "imm" | "mut" | "out" | "deinit"
/// argument_variadic  ::= "*" | "**"
/// argument_type      ::= ":" star_expression
///
/// Note that this  type is stored in a bump pointer allocated ExprNode, so
/// it cannot have a destructor!
struct ParsedArgument {
  SMLoc loc;
  LexerCursor cursor;
  // Specify argument passing convention, e.g. owned/mut etc.
  enum PAArgConvention {
    kConventionUnspec = 0,      // Nothing specified
    kConventionMut = 1,         // mut x
    kConventionVar = 2,         // var x
    kConventionImm = 3,         // imm x
    kConventionRef = 4,         // ref [origin, addrspace] x
    kConventionOut = 5,         // out [addrspace] x
    kConventionDeinit = 6,      // deinit self
    kConventionByRefResult = 7, // No syntax: result slot
  } convention = kConventionUnspec;

  // After type checking, this will hold the KGEN convention to use.
  ArgConvention kgenConvention = ArgConvention(128);

  // if there is a variadic argument, the convention of the variadic argument
  // will be stored here.
  ArgConvention variadicArgConvention = ArgConvention(128);

  VariadicKind variadicKind = VariadicKind::None;
  StringAttr name;
  ExprNode *typeExpr = nullptr;
  ExprNode *initExpr = nullptr;
  // If this is a ref convention, this specifies the origin expression.
  ExprNode *refOriginExpr = nullptr;

  /// This gets set to true when there is a /diagnosed/ error that should
  /// prevent subsequent references to this argument.
  mutable bool isErroneous = false;

  KWArgHandling kwArgHandling = KWArgHandling::kPositionalOrKeyword;

  ParseResult parse(ParserBase &p, KWArgMarkerInfo &markerInfo,
                    ArgListKind kind);

  /// Map KWArgHandling to the PassingKind enum of the LIT dialect.
  PassingKind getKWArgHandlingAsPassingKind() const;

  /// Print the argument for debugging.
  void print(mlir::raw_indented_ostream &os) const;
  LLVM_DUMP_METHOD void dump() const;
};

//===----------------------------------------------------------------------===//
// ParsedParamList
//===----------------------------------------------------------------------===//

/// This is all the state built up when parsing the parameter signature for a
/// parameterized declaration, (e.g. a function or struct).
class ParsedParamList {
public:
  /// The full ParsedArgument for each parameter.
  SmallVector<ParsedArgument> params;

  /// Trailing constraints specified with 'where' clauses after the signature.
  SmallVector<ParsedConstraint> bodyConstraints;

  /// Parse a parameter signature if present.
  ///
  /// param_signature    ::= "[" param_list ("->" param_result_types)? "]"
  /// param_list   ::= argument_list | "(" ")"
  /// param_result_types ::= expression ("," expression)*
  ParseResult parseParametersIfPresent(ParserBase &p, ArgListKind kind);

  /// Parse trailing constraints if present.
  ///
  /// constraint_clauses ::= ("where" constraint)*
  /// constraint         ::= expression ["else" message]
  ///                      | "(" expression "," message ")"
  /// message            ::= string_literal+ | "(" string_literal+ ")"
  ParseResult
  parseTrailingConstraintsIfPresent(ParserBase &p,
                                    std::optional<size_t> stmtIndent);
};

/// This contains the result state from type checking a parameter signature.
class TypeCheckedParamList {
private:
  /// Private constructor - use the static create method instead.
  TypeCheckedParamList(ASTDecl &declScope, bool partial);

  /// Set when an implicit parameter can't be prepended to the list because of
  /// what its type depends on.
  bool hadImplicitParamErrors = false;

public:
  /// This is the declaration that we do name lookup against.
  ASTDecl &declScope;
  SharedState &shared;

  /// If set, a parameter without a type gets `!lit.unresolved` instead of
  /// an error, so the type can be inferred from context later.
  bool partial;

  /// Type check each of the parameters from 'parsedParams' into their
  /// decomposed representation. Returns nullopt if type checking fails.
  static std::optional<TypeCheckedParamList>
  create(ParsedParamList &parsedParams, ASTDecl &declScope,
         bool partial = false);

  /// Emit the trailing `where` clauses parsed into `emittedBodyConstraints`.
  /// This cannot be performed at `create` because the body constraints may
  /// reference function arguments (in the case of a function trailing
  /// constraint), which requires the function signature be parsed and its
  /// arguments already registered in `declScope`.
  void emitBodyConstraints();

  /// Get an PogListAttr for this parameter list.
  PogListAttr getParamListAttr() const;

  /// Owns the `DeferredTypingContext` for one emission into this list, and
  /// installs it on `emitter` (if any) while alive. If `argName` is set, holes
  /// may be declared as implicit parameters, named after it. When the scope
  /// ends, they are added to the list: appended as `Implicit` parameters if
  /// `append` is set, otherwise prepended as `Inferred` parameters after any
  /// existing infer-only parameters. Deferred constraints on them are added to
  /// the body constraints, and all other deferred constraints to
  /// `deferredConstraints`.
  class DeferredTypingScope {
  public:
    DeferredTypingScope(TypeCheckedParamList &paramList, IREmitter *emitter,
                        StringAttr argName = {}, bool append = false);
    DeferredTypingScope(const DeferredTypingScope &) = delete;
    DeferredTypingScope &operator=(const DeferredTypingScope &) = delete;
    ~DeferredTypingScope();

    DeferredTypingContext &getContext() { return context; }

  private:
    TypeCheckedParamList &paramList;
    IREmitter *emitter;
    bool append;
    DeferredTypingContext context;
  };

  // These are the results of type checking 'params' in typeCheck.
  /// One ParamDeclAttr for each parameter being declared.
  SmallVector<ParamDeclAttr> paramDeclAttrs;
  SmallVector<ASTDecl *> paramASTDecls;
  SmallVector<StringAttr> names;
  SmallVector<PassingKind> passingKinds;
  SmallVector<VariadicKind> variadicKinds;
  SmallVector<SMLoc> locations;

  /// Default values for params.
  SmallVector<TypedAttr> defaults;

  /// Unprovable constraints deferred while emitting the signature, which the
  /// trailing `where` clauses must imply.
  SmallVector<DeferredConstraint> deferredConstraints;

  /// Constraints emitted for the body of the generator.
  SmallVector<ConstraintAttr> emittedBodyConstraints;

  /// Un-emitted body constraints that will be processed later during
  /// `emitBodyConstraints`.
  SmallVector<ParsedConstraint> stagedBodyConstraints;
};

//===----------------------------------------------------------------------===//
// ParsedArgumentList
//===----------------------------------------------------------------------===//

/// One source-level entry in an experimental `__accesses(...)` clause.
struct ParsedOriginAccess {
  enum Kind { None, Immutable, Mutable, NestedOrigins };
  Kind kind;
  ExprNode *originExpr;
  SMLoc loc;
};

/// This is all the state built up when parsing a function signature.
class ParsedArgumentList {
public:
  /// Any arguments specified.
  SmallVector<ParsedArgument> parsedArgs;
  /// The result specifier if present. This is usually something like "Int" for
  /// () -> Int.  It can also be "out [o] Int" with convention=kConventionOut,
  /// and can also be "() -> ref [o] Int" with kConventionRef.
  ParsedArgument resultArg;
  FnEffects effects;

  /// Tracks the Mojo-only `thin` effect on function types.
  bool isThin = false;

  /// True if an explicit `abi(...)` effect was written on this function.
  /// Distinguishes `abi("Mojo")` (no-op on the type, but explicit) from the
  /// absence of any abi annotation.
  bool hasExplicitABI = false;
  /// The `abi(...)` operand. `TypeCheckedFnSignature` folds it to a
  /// `CallingConvention`.
  ExprNode *abiExpr = nullptr;
  ExprNode *thrownTypeExpr = nullptr;
  /// The unchecked access promise for origins nested in argument values.
  NestedOriginAccess nestedOriginAccess = NestedOriginAccess::Unrestricted;
  /// Explicit origin accesses that replace an argument's default access set.
  SmallVector<ParsedOriginAccess> refinedAccesses;

  /// Parse an argument list, including the parentheses around them. This also
  /// parses 'raises' and other effects.
  ParseResult parseArgumentListAndEffects(ParserBase &p, ArgListKind kind);

  /// Parse the result specifier starting with a `->` if present.
  void parseResultIfPresent(ParserBase &p,
                            std::optional<size_t> stmtIndent = std::nullopt);

  /// Parses the experimental `__accesses(...)` clause and records its access
  /// promise for later function type construction.
  ParseResult parseAccessesIfPresent(ParserBase &p);

  /// Returns true when a function type should be interpreted as a closure
  /// trait rather than a thin function pointer or legacy capturing function.
  bool isParsingClosure = false;
  bool isClosureTrait() const { return isParsingClosure; }

  /// The `self` convention named after the signature, if any.
  std::optional<KGEN::ArgConvention> closureConvention;
  /// Where `closureConvention` was spelled.
  llvm::SMLoc closureConventionLoc;
};

/// This is all the state built up when parsing a capture signature.
class ParsedCaptureList {
public:
  /// Any arguments specified.
  SmallVector<std::tuple<StringRef, CaptureConvention, SMLoc>> parsedCaptures;

  /// True if a `{...}` capture list was written explicitly.
  bool hasExplicitCaptureList = false;

  /// default capture convention, if exists.
  std::optional<CaptureConvention> captureAllByConvention;

  /// Parse a capture list
  ParseResult parseCaptureList(ParserBase &p);

  /// Parse the result specifier starting with a `->` if present.
  void parseResultIfPresent(ParserBase &p,
                            std::optional<size_t> stmtIndent = std::nullopt);
};

/// This contains the result state from type checking a parameter signature.
class TypeCheckedFnSignature {
public:
  /// Emit the argument types, default values, and result type and determine
  /// the argument conventions.
  ///
  /// 'fnDecl' will be null when this is a function type, whose declarations
  /// are owned by `paramList.declScope`.
  TypeCheckedFnSignature(TypeCheckedParamList &paramList,
                         ParsedArgumentList &argList,
                         const ExprNode *originExpr, DefASTDecl *fnDecl,
                         StringAttr baseName, bool partial = false);

  bool partial;
  TypeCheckedParamList &paramList;
  ParsedArgumentList &argList;

  /// This indicates whether the function is a special function like __init__.
  SpecialFunctionInfo fnInfo;

  /// For methods, this is the default type of Self.  For global functions this
  /// is null.
  ASTType selfType;

  /// Whether `@__allow_legacy_custom_self_type` was specified.
  bool allowCustomSelfType = false;

  // This is the type checked declared argument type, e.g. "String" or "Int".
  SmallVector<Type> argTypes;
  /// Default values for args.
  SmallVector<TypedAttr> defaults;
  ASTType resultType;

  /// This is the type checked argument types with argument conventions and
  /// origins applied, e.g. "!lit.ref<String>" or "!kgen.param_list<Int>"
  SmallVector<Type> fullArgTypes;
  /// Argument declarations created while type-checking a function signature.
  SmallVector<ASTDecl *> argASTDecls;
  SmallVector<ParamDeclAttr> implicitOriginDecls;

  /// This is the result type + variant for throwing functions.  This is what
  /// finally gets treated as the ABI for the function.
  ASTType fullResultType;

  /// This is an optional origin set parameter, representing the origins of
  /// the function captures.
  TypedAttr captureOrigins;
  /// The unchecked access promise for origins nested in argument values.
  NestedOriginAccess nestedOriginAccess = NestedOriginAccess::Unrestricted;
  TypedAttr nestedOriginAccessExpr;
  /// Whether the function has an explicitly declared return type containing an
  /// interior origin, so calls establish those interior origins.
  bool definesInteriorOrigins = false;
  /// Resolved replacement access sets, grouped by their canonical root.
  SmallVector<OriginAccessSetAttr> accessSets;

  /// This performs any special checks over the declaration based on its name
  /// and whether it is a method.  This happens after decorator processing
  /// because that is how defs work in Python.
  ///
  /// If this function detects a problem, it marks the decl as erroneous and
  /// resets fnInfo. `name` is updated in place to the canonical spelling of
  /// the function's name (e.g. a deprecated '__del__' becomes '__deinit__'),
  /// so the caller's downstream use of the name (mangling, the symbol and
  /// source-name attributes) always sees the canonical form.
  void verifyFunctionNameBinding(DefASTDecl &decl, StringAttr &name);

  /// Folds `argList.abiExpr` to a `CallingConvention` and records it in
  /// `argList.effects`.
  void resolveABIExpr(IREmitter &typeEmitter);

  /// In a method with a self argument, check to make sure it has the correct
  /// type and invariants. "isSelfResult" is true for initializers that return
  /// Self, they don't take it as an input argument.
  void checkSelfArgument(ASTDecl &decl, ASTType selfArgType,
                         const ParsedArgument &selfArg,
                         bool isSelfResult) const;

  /// Return a FunctionType with the specified argTypes and resultType.
  FunctionType getFunctionType() const;

  /// Form a LIT signature packaging up all the stuff we need to know about this
  /// type checked function.
  FnTypeGeneratorType getFnTypeGeneratorType() const;

private:
  void checkAccessesSpec();
};

} // namespace M::KGEN::LIT

#endif // KGEN_MOJOPARSER_SIGNATURES_H
