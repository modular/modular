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
// Closure Emission.
//
//===----------------------------------------------------------------------===//

#ifndef KGEN_MOJOPARSER_CLOSUREEMITTER_H
#define KGEN_MOJOPARSER_CLOSUREEMITTER_H

#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENTypes.h"
#include "Mojo/LITDialect/LITOps.h"
#include "Mojo/MojoParser/SharedState.h"
#include "StructEmitter.h"
#include "Support/DebugInfoDialect/IR/DIBuilder.h"

#include <cstdint>

namespace M::KGEN::LIT {
class OpASTDecl;
class TraitASTDecl;
enum class CaptureConvention : uint8_t;

// Naming schemes used for emitting closure related-struct.
inline constexpr llvm::StringLiteral kClosurePrefix = "closure$";
inline constexpr llvm::StringLiteral kClosureInflatedPrefix = "inflated$";
inline constexpr llvm::StringLiteral kClosureExtensionPrefix = "extension$";
inline constexpr llvm::StringLiteral kClosureDeviceTypeSuffix =
    "::__device_type";

/// The copy traits a `{var^}` closure conforms to, from the weakest of its
/// captures.
enum class ClosureCopyability : uint8_t {
  NotCopyable,
  Copyable,
  ImplicitlyCopyable,
};

class ClosureEmitter : public FunctionEmitter {
public:
  ClosureEmitter(SharedState &shared);

  /// Return true if \p type provably conforms to \p traitDecl.
  static bool provenConformsToTrait(ASTType type, TraitASTDecl &traitDecl,
                                    SharedState &shared,
                                    TypedAttr callerAssumptions);

  struct PromotedClosureSelfArg {
    Type type;
    ArgConvention convention;
  };

  struct PromotedClosure {
    DefASTDecl *functionDecl;
    ASTDecl *valueDecl;
  };

  /// Move `nestedFnDecl` into `storageStructDecl` as a method and wire its
  /// captured values to the storage struct fields. Returns the method decl.
  DefASTDecl *
  liftClosureIntoMethod(DefASTDecl &nestedFnDecl,
                        StructASTDecl &storageStructDecl,
                        PromotedClosureSelfArg selfArg,
                        ArrayRef<StructDefFieldAttr> concreteFieldDecls,
                        ArrayRef<Value> concreteFieldCaptures,
                        ArrayRef<CaptureConvention> captureConventions,
                        ArrayRef<Type> selfBoundFieldTypes, Location location);

  /// Promote a closure decl into `targetParent`. nullptr → nearest
  /// FileModuleASTDecl (thin/stateless promotions).
  PromotedClosure
  promoteClosure(DefASTDecl &nestedFnDecl,
                 ArrayRef<ParamDeclAttr> prependedParams = {},
                 std::optional<PromotedClosureSelfArg> selfArg = std::nullopt,
                 OpASTDecl *targetParent = nullptr);

  /// Adapter overload for callsites that currently hold ParamDeclRefAttr.
  PromotedClosure
  promoteClosure(DefASTDecl &nestedFnDecl,
                 ArrayRef<ParamDeclRefAttr> prependedParamRefs,
                 std::optional<PromotedClosureSelfArg> selfArg = std::nullopt,
                 OpASTDecl *targetParent = nullptr);

  Value emitClosure(ModuleASTDecl &moduleDecl, DefASTDecl &nestedFnDecl,
                    ArrayRef<Capture> captures, Location location,
                    ClosureCopyability copyability,
                    ArrayRef<ParamDeclRefAttr> paramCaptures);
  static ASTDecl *addCaptureValue(SharedState &shared, DefASTDecl &closure,
                                  StringRef name, SMLoc location);

  static ASTDecl *addCaptureValue(DefASTDecl &closure, SMLoc location,
                                  StringRef name, CaptureConvention capture,
                                  IREmitter &emitter,
                                  ASTDecl *signatureDecl = nullptr);
  LIT::StructType getInflatedClosureForFnSymbol(IREmitter &emitter, SMLoc loc,
                                                PValue fnPValue);
  bool isInflatedClosureForFnSymbol(PValue fnSymbol, LIT::StructType wrapper);

  /// Extend a source closure type constrained by one closure trait to a
  /// structurally compatible target closure trait, without changing the
  /// source's physical type, the function assume that the compatibility between
  /// `srcClosureInst` and `tgtClosureInst` are tested. Returns the extension
  /// struct type value, with the parameters the bridging thunk captured bound
  /// to the values they hold at the conversion site.
  PValue createParamClosureExtensionType(IREmitter &emitter,
                                         ASTExprAnd<CValue> srcTypeVal,
                                         TraitSymbolAttr srcClosureInst,
                                         TraitSymbolAttr tgtClosureInst);

  /// One parent trait that a synthesized closure conforms to, named by symbol.
  struct ClosureParent {
    /// Resolves \p symbol's requirement up front; \p traitFnName is
    /// empty for marker traits, which have none.
    ClosureParent(SharedState &shared, TraitSymbolAttr symbol,
                  StringRef traitFnName, ClosureMethod closureMethod);

    ClosureParent(TraitSymbolAttr symbol, FnTypeGeneratorType traitFnSig,
                  StringAttr witnessName, ClosureMethod closureMethod)
        : symbol(symbol), closureMethod(closureMethod),
          witnessName(witnessName), signature(traitFnSig) {}

    TraitSymbolAttr getSymbol() const { return symbol; }
    StringAttr getWitnessName() const { return witnessName; }

    SymbolRefAttr getSymbolRef() const { return symbol.getSymbol(); }
    StringAttr getFlattenedName() const { return symbol.getFlattenedName(); }

    bool isEmpty() const { return closureMethod == ClosureMethod::NONE; }
    ClosureMethod getClosureMethod() const { return closureMethod; }

    TraitASTDecl &getTrait(SharedState &shared) const;

    FnTypeGeneratorType getSignature() const { return signature; }

    InlineLevel getInlineLevel() const { return inlineLevel; }

  private:
    /// Symbol of the parent trait; its declaration is looked up from this.
    TraitSymbolAttr symbol;
    /// closure method tag corresponding to the method this parent represents.
    ClosureMethod closureMethod;
    /// The name used for building conformance table.
    StringAttr witnessName;
    /// The requirement function signature, null for marker trait.
    FnTypeGeneratorType signature;
    /// The requirement's inline level, which the synthesized witness inherits.
    InlineLevel inlineLevel = InlineLevel::Automatic;
  };

  /// Bundles the IR artifacts produced by liftClosure.
  struct Closure {
    StructASTDecl *structDecl;   ///< The closure storage struct.
    ASTDecl *promotedCallMethod; ///< The storage struct's `__call__` method.
    TypedAttr typeAttr;          ///< Bound closure storage struct type.
  };

  /// A closure whose storage struct has its fields, but whose methods and
  /// instance are not emitted yet.
  class PendingClosure {
  public:
    /// The storage struct's `__call__` method, whose body is parsed in the
    /// scope of the enclosing function.
    DefASTDecl &getCallDecl() const { return *callDecl; }

    /// Bind each capture name in the closure's body to its field in `self`.
    void emitCaptureUnpacking(IREmitter &emitter);

    /// Move the parsed body into the storage struct as `__call__`, synthesize
    /// the rest of the struct, and instantiate it in the enclosing function.
    Value finish();

  private:
    friend class ClosureEmitter;

    PendingClosure(ClosureEmitter &emitter, DefASTDecl &nestedFnDecl,
                   Location location, Block *insertBlock,
                   Operation *insertBefore)
        : emitter(emitter), nestedFnDecl(nestedFnDecl), location(location),
          insertBlock(insertBlock), insertBefore(insertBefore) {}

    ClosureEmitter &emitter;
    DefASTDecl &nestedFnDecl;
    DefASTDecl *callDecl = nullptr;
    Location location;
    /// Where the closure instance is emitted in the enclosing function.
    Block *insertBlock;
    Operation *insertBefore;

    /// One entry per capture, in field order.
    SmallVector<Value> captureValues;
    SmallVector<CValue> constructorArgs;
    SmallVector<CaptureConvention> captureConventions;
    SmallVector<StructDefFieldAttr> fieldDecls;
    SmallVector<Type> selfBoundFieldTypes;
    SmallVector<Type> deviceCaptureFieldTypes;
    bool capturesEncodable = true;

    SmallVector<ParamDeclAttr> structParams;
    /// The value of each of `structParams` in the enclosing function.
    SmallVector<TypedAttr> structParamBindings;

    TypeConvention convention = TypeConvention::RegisterPassableTrivial;
    SmallVector<ClosureParent> parents;
    SymbolRefAttr parentSymbolRef;
    StringAttr name;

    StructASTDecl *structDecl = nullptr;
    KGEN::StructType kgenStructType;
    TraitType traitType;
    PromotedClosureSelfArg selfArg;
  };

  /// Create the storage struct of `nestedFnDecl` and make the function, whose
  /// body is not parsed yet, a method of it.
  FailureOr<PendingClosure>
  beginClosure(ModuleASTDecl &moduleDecl, DefASTDecl &nestedFnDecl,
               ArrayRef<Capture> captures, Location location,
               ClosureCopyability copyability,
               ArrayRef<ParamDeclRefAttr> paramCaptures);

private:
  MLIRContext *ctx;

  // Cached attributes and types.
  StringAttr selfName, copyName;

  /// Move the function of `nestedFnDecl` to the end of `targetParent`, and
  /// prepend `prependedParams` and, if set, `selfArg` to its signature.
  void moveIntoParent(DefASTDecl &nestedFnDecl,
                      ArrayRef<ParamDeclAttr> prependedParams,
                      std::optional<PromotedClosureSelfArg> selfArg,
                      OpASTDecl &targetParent);

  DefASTDecl &createCallDecl(DefASTDecl &nestedFnDecl,
                             StringAttr nestedSymbolPath);

  /// Augment a synthesized struct with trivial lifecycle traits.
  void addTrivialClosureLifecycle(StructASTDecl &structDecl,
                                  const ClosureParent &callParent);

  /// Compute the storage struct of `nestedFnDecl` from its captures and create
  /// it with its fields.
  FailureOr<PendingClosure>
  createPendingClosure(ModuleASTDecl &moduleDecl, DefASTDecl &nestedFnDecl,
                       ArrayRef<Capture> captures, Location location,
                       ClosureCopyability copyability,
                       ArrayRef<ParamDeclRefAttr> paramCaptures);

  /// Compute the fields, parameters, and parent traits of the storage struct
  /// of `nestedFnDecl` from its captures.
  LogicalResult computeClosureLayout(PendingClosure &closure,
                                     DefASTDecl &nestedFnDecl,
                                     ArrayRef<Capture> captures,
                                     ClosureCopyability copyability,
                                     ArrayRef<ParamDeclRefAttr> paramCaptures);

  /// Create the storage struct and its fields.
  void createClosureStorage(PendingClosure &closure, ModuleASTDecl &moduleDecl,
                            SMLoc smLoc);

  /// Synthesize the initializer, lifecycle methods, and witness tables of a
  /// storage struct whose `__call__` method is `callDecl`.
  Closure finishClosureStorage(const PendingClosure &closure,
                               DefASTDecl &callDecl, SMLoc smLoc);

  /// Instantiate the storage struct of `closure` in the enclosing function.
  Value emitClosureInstance(const PendingClosure &closure);

  /// Given the signature of a trait function, specialize it and add it to the
  /// struct as \p fnName.
  /// Returns
  /// (a) the new FnOp,
  /// (b) the parameters of the function minus the origins and remapped to
  /// reference struct parameters instead of indices
  /// (c) the result of the function, remapped to reference the struct
  /// parameters instead of indices.
  std::tuple<FnOp, ArrayRef<ParamDeclAttr>, Type>
  pushBackTraitFunctionImpl(FnTypeGeneratorType traitFnSignature,
                            StructASTDecl &structDecl, bool synthetic,
                            StringAttr fnName, SpecialFunctionKind specialFnID,
                            InlineLevel inlineLevel);
  struct DevicePassablePopulators {
    llvm::function_ref<FailureOr<FuncSymbolGenerator>(FnOp)> isConvertible;
    llvm::function_ref<FailureOr<FuncSymbolGenerator>(FnOp)> isEncodable;
    llvm::function_ref<FailureOr<FuncSymbolGenerator>(FnOp)> toDeviceType;
    llvm::function_ref<FailureOr<FuncSymbolGenerator>(FnOp)> typeName;
    llvm::function_ref<TypedAttr()> deviceType;
  };
  /// Add DevicePassable conformance using callbacks that populate each
  /// interface member and return its witness.
  void
  addConformanceToDevicePassable(StructASTDecl &structDecl,
                                 const DevicePassablePopulators &populators);
  /// Add DevicePassable conformance to closure storage (__storage), whose
  /// device_type reflects the device representations of its captures.
  void
  addStorageConformanceToDevicePassable(StructASTDecl &structDecl,
                                        ArrayRef<Type> deviceCaptureFieldTypes,
                                        StringRef name);

  /// Look up a prelude trait used as a closure parent.
  ClosureParent getBuiltinParent(StringRef traitName, StringRef traitFnName,
                                 ClosureMethod closureMethod);

  /// We need to lazily resolve this builtin traits, since at the time closure
  /// emitter is constructed, they are not registered.
  ClosureParent getAnyParent() {
    if (anyParent.has_value())
      return *anyParent;
    return getBuiltinParent("AnyType", "", ClosureMethod::NONE);
  }
  ClosureParent getMoveParent() {
    if (moveParent.has_value())
      return *moveParent;
    return getBuiltinParent("Movable", "__init__", ClosureMethod::MOVE);
  }
  ClosureParent getDeinitableParent() {
    if (deinitableParent.has_value())
      return *deinitableParent;
    return getBuiltinParent("Deinitable", "__deinit__", ClosureMethod::DEL);
  }
  ClosureParent getRegisterPassableParent() {
    if (registerPassableParent.has_value())
      return *registerPassableParent;
    return getBuiltinParent("RegisterPassable", "", ClosureMethod::NONE);
  }
  ClosureParent getTrivialRegisterTypeParent() {
    if (trivialRegisterTypeParent.has_value())
      return *trivialRegisterTypeParent;
    return getBuiltinParent("TrivialRegisterPassable", "", ClosureMethod::NONE);
  }
  ClosureParent getCopyParent() {
    if (copyParent.has_value())
      return *copyParent;
    return getBuiltinParent("Copyable", "__init__", ClosureMethod::COPY);
  }
  ClosureParent getImplicitlyCopyableParent() {
    if (implicitlyCopyableParent.has_value())
      return *implicitlyCopyableParent;
    return getBuiltinParent("ImplicitlyCopyable", "", ClosureMethod::NONE);
  }

  /// AnyType is the base metatype for all types.
  std::optional<ClosureParent> anyParent;
  /// Movable trait is a parent of all closures.
  std::optional<ClosureParent> moveParent;
  /// Deinitable trait is a parent of all closures.
  std::optional<ClosureParent> deinitableParent;
  /// RegisterPassable marks the type as register passable.
  std::optional<ClosureParent> registerPassableParent;
  /// TrivialRegisterPassable marks the state as trivially register passable.
  std::optional<ClosureParent> trivialRegisterTypeParent;
  /// Copy trait is a parent of some closures.
  std::optional<ClosureParent> copyParent;
  /// ImplicitlyCopyable trait is a parent of some closures. It has no defining
  /// methods.
  std::optional<ClosureParent> implicitlyCopyableParent;
};

} // namespace M::KGEN::LIT

#endif // KGEN_MOJOPARSER_CLOSUREEMITTER_H
